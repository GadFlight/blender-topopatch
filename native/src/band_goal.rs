// SPDX-License-Identifier: CC0-1.0
//! Flat and Dome for an annulus. Heights taper to the two independently fixed rims.
use crate::region_context::{RegionContext, untangle::LayoutBoundary};
use crate::{Point, budget::Budget, errors::Error, work_queue::Expanded};
use nalgebra::{Matrix3, Vector3};
use std::collections::BTreeSet;

pub(crate) fn shape(
    layout: &Expanded,
    rings: &[Vec<usize>],
    ctx: &RegionContext,
    source_rows: &[usize],
    selected: &[usize],
    goal: &str,
    budget: &Budget,
) -> Result<(Expanded, f64), Error> {
    if goal == "ORIGINAL" {
        return Ok((layout.clone(), 1.));
    }
    let points = &layout.input.1;
    if !matches!(goal, "FLAT" | "DOME")
        || rings.len() < 2
        || rings
            .iter()
            .any(|r| r.len() < 3 || r.iter().any(|&v| v >= points.len()))
    {
        return Err(Error::Invalid("Invalid annular shape input"));
    }
    let vec = |p: Point| Vector3::from(p.map(f64::from));
    let fixed: BTreeSet<_> = rings.iter().flatten().copied().collect();
    let center = fixed.iter().map(|&i| vec(points[i])).sum::<Vector3<f64>>() / fixed.len() as f64;
    let eig = fixed
        .iter()
        .map(|&i| {
            let d = vec(points[i]) - center;
            d * d.transpose()
        })
        .sum::<Matrix3<f64>>()
        .symmetric_eigen();
    let axis = (0..3)
        .min_by(|&i, &j| eig.eigenvalues[i].total_cmp(&eig.eigenvalues[j]))
        .unwrap();
    let normal = eig.eigenvectors.column(axis).into_owned();
    let segments = rings
        .iter()
        .map(|r| {
            r.iter()
                .zip(r.iter().cycle().skip(1))
                .map(|(&a, &b)| {
                    let a = vec(points[a]);
                    let d = vec(points[b]) - a;
                    (a, d, d.norm_squared())
                })
                .collect::<Vec<_>>()
        })
        .collect::<Vec<_>>();
    // A linear blend accommodates rims at different elevations. The parabolic
    // term is zero on both joins and reaches its source-fitted height midway.
    let profile = |p: Vector3<f64>| -> Result<(f64, f64), Error> {
        let mut heights = vec![0.; rings.len()];
        let mut distances = vec![0.; rings.len()];
        for (j, ring) in segments.iter().enumerate() {
            let mut best = f64::INFINITY;
            for (i, &(a, d, denom)) in ring.iter().enumerate() {
                if i % 256 == 0 {
                    budget.check()?;
                }
                let q = if denom > 0. {
                    a + d * ((p - a).dot(&d) / denom).clamp(0., 1.)
                } else {
                    a
                };
                let distance = (p - q).norm_squared();
                if distance < best {
                    best = distance;
                    heights[j] = (q - center).dot(&normal);
                }
            }
            distances[j] = best.sqrt();
        }
        if rings.len() > 2 {
            let nearest = distances
                .iter()
                .copied()
                .fold(f64::INFINITY, f64::min)
                .max(1e-30);
            let weights: Vec<_> = distances.iter().map(|d| nearest / d.max(1e-30)).collect();
            let total: f64 = weights.iter().sum();
            let base = weights.iter().zip(heights).map(|(w, h)| w * h).sum::<f64>() / total;
            let spread = 1. - weights.iter().map(|w| (w / total).powi(2)).sum::<f64>();
            return Ok((
                base,
                spread * weights.len() as f64 / (weights.len() - 1) as f64,
            ));
        }
        let t = distances[0] / (distances[0] + distances[1]).max(f64::MIN_POSITIVE);
        Ok((heights[0] * (1. - t) + heights[1] * t, 4. * t * (1. - t)))
    };
    let mut height = 0.;
    if goal == "DOME" {
        let mut weight = 0.;
        for (p, area) in samples(ctx, selected, budget)? {
            let p = vec(p);
            let (base, w) = profile(p)?;
            height += area * w * ((p - center).dot(&normal) - base);
            weight += area * w * w;
        }
        if weight > 0. {
            height /= weight;
        }
    }
    let mut target = points.clone();
    for (i, &p) in points.iter().enumerate() {
        if fixed.contains(&i) {
            continue;
        }
        let p = vec(p);
        let (base, w) = profile(p)?;
        target[i] = (p + normal * (base + height * w - (p - center).dot(&normal)))
            .map(|x| x as f32)
            .into();
    }
    fit_positions(layout, target, ctx, source_rows, selected, budget)
}

/// Move an independently generated layout toward its goal while preserving both
/// its joins and the contact baseline of the selected source faces.
pub(crate) fn fit_positions(
    layout: &Expanded,
    target: Vec<Point>,
    ctx: &RegionContext,
    source_rows: &[usize],
    selected: &[usize],
    budget: &Budget,
) -> Result<(Expanded, f64), Error> {
    let (boundary, points, faces) = layout.input.as_ref();
    let replaced = selected.iter().copied().collect();
    let baseline = std::sync::OnceLock::new();
    let exterior = LayoutBoundary {
        source: ctx,
        rim: source_rows,
        replaced: &replaced,
        baseline: &baseline,
    };
    for k in 0..=16 {
        budget.check()?;
        let t = if k == 16 { 0. } else { 0.5f32.powi(k) };
        let trial = if k == 0 {
            target.clone()
        } else {
            points
                .iter()
                .zip(&target)
                .map(|(p, q)| std::array::from_fn(|j| p[j] + t * (q[j] - p[j])))
                .collect()
        };
        let (_, cycles) =
            crate::validation::checked_faces_owned(&trial, faces.clone(), None, budget)?;
        if let Some(cycles) = cycles
            && crate::band_intersection::valid(&trial, &cycles, budget)?
            && exterior.clear(&trial, &cycles, budget)?
        {
            return Ok((layout.remapped(*boundary, trial, cycles), f64::from(t)));
        }
    }
    Err(Error::Solve(
        "Every tested placement folded a face or crossed the surrounding mesh.",
        0,
    ))
}

fn samples(
    ctx: &crate::region_context::RegionContext,
    faces: &[usize],
    budget: &Budget,
) -> Result<Vec<(Point, f64)>, Error> {
    let mut result = Vec::new();
    for &f in faces {
        budget.check()?;
        let q: Vec<_> = ctx
            .corners(f)
            .iter()
            .map(|&v| ctx.point(v as usize))
            .collect();
        result.push((
            crate::vector::mean(q.iter().copied()),
            crate::validation::mathutils_area(&q),
        ));
    }
    Ok(result)
}

pub(crate) fn local_rings(rings: &[Vec<usize>]) -> Vec<Vec<usize>> {
    let mut start = 0;
    rings
        .iter()
        .map(|r| {
            let end = start + r.len();
            let local = (start..end).collect();
            start = end;
            local
        })
        .collect()
}
