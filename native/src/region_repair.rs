//! Gradient sweeps over a retained region, with optional retained orbit projection.
use super::{Moved, Region};
use crate::orbits::{self, Failure, Orbits};
use crate::vector::{cross, mathutils_dot as dot, mathutils_length as length, sub};
use crate::{Point, budget::Budget, errors::Error};
use std::collections::HashSet;

pub(super) struct Reflection<'a> {
    pub orbits: &'a Orbits,
    /// Region row / orbit row pairs in source vertex order, matching Python's sweep order.
    pub mapping: &'a [(usize, usize)],
    pub tolerance: f64,
    /// Implicit boundary counterparts are projected for checks, but only proposals are written.
    pub boundary: Option<&'a [usize]>,
}

impl Reflection<'_> {
    pub(super) fn project(
        &self,
        points: &mut [Point],
        moved: &[bool],
    ) -> (Vec<usize>, Option<Failure>) {
        let mut positions = vec![None; self.orbits.len()];
        let mut inverse = vec![None; self.orbits.len()];
        for &(row, orbit) in self.mapping {
            positions[orbit] = Some(points[row].map(f64::from));
            inverse[orbit] = Some(row);
        }
        let order: Vec<_> = self
            .mapping
            .iter()
            .filter(|(row, _)| moved[*row])
            .map(|&(_, orbit)| orbit)
            .collect();
        if let Some(boundary) = self.boundary {
            self.orbits.complete_boundary(&mut positions, boundary);
        }
        let projected = orbits::project(self.orbits, &mut positions, &order, false, self.tolerance);
        if projected.failure.is_some() {
            return (Vec::new(), projected.failure);
        }
        for (orbit, point) in projected.assignments {
            if let Some(row) = inverse[orbit] {
                points[row] = point.map(|v| v as f32);
            } else {
                assert!(self.boundary.is_some(), "complete projected repair orbit");
            }
        }
        (
            projected
                .changed
                .into_iter()
                .filter_map(|orbit| inverse[orbit])
                .collect(),
            None,
        )
    }
}

fn triangles(corners: &[usize], points: &[Point], source: &[[usize; 3]]) -> Vec<[usize; 3]> {
    if corners.len() != 4 {
        return source.to_vec();
    }
    let [a, b, c, d] = std::array::from_fn(|i| corners[i]);
    if dot(
        cross(sub(points[b], points[a]), sub(points[c], points[a])),
        cross(sub(points[d], points[a]), sub(points[c], points[a])),
    ) > 0.
    {
        vec![[a, b, d], [b, c, d]]
    } else {
        vec![[a, b, c], [a, c, d]]
    }
}

fn folded(
    region: &Region,
    face: usize,
    triangles: &[[usize; 3]],
    points: &[Point],
    fixed: &[bool],
) -> bool {
    triangles.iter().any(|&[a, b, c]| {
        let normal = cross(sub(points[b], points[a]), sub(points[c], points[a]));
        let signed = dot(region.normals[face], normal);
        if fixed[a] && fixed[b] && fixed[c] {
            signed <= 0. && length(normal) > 0.04 * region.areas[face]
        } else {
            signed
                < dot(
                    region.normals[face],
                    cross(
                        sub(region.base[b], region.base[a]),
                        sub(region.base[c], region.base[a]),
                    ),
                )
                .abs()
                    * 0.02
        }
    })
}

pub(super) fn run(
    region: &Region,
    rows: &[usize],
    moved: &[Moved],
    fixed: &[bool],
    seconds: Option<f64>,
) -> Result<(bool, Vec<Moved>), Error> {
    let budget = Budget::start(seconds);
    budget.check()?;
    let mut points = region.proposed(moved)?;
    let mut active = vec![false; points.len()];
    for &(v, _) in moved {
        active[v] = true;
    }
    let valid = run_owned(
        region,
        rows,
        &mut points,
        &active,
        fixed,
        budget.remaining(),
    )?;
    Ok((valid, moved.iter().map(|&(v, _)| (v, points[v])).collect()))
}

pub(super) fn run_owned(
    region: &Region,
    rows: &[usize],
    points: &mut [Point],
    active: &[bool],
    fixed: &[bool],
    seconds: Option<f64>,
) -> Result<bool, Error> {
    Ok(run_projected(region, rows, points, active, fixed, None, false, seconds)?.0)
}

#[allow(clippy::too_many_arguments)]
pub(super) fn run_reflected(
    region: &Region,
    rows: &[usize],
    moved: &[Moved],
    fixed: &[bool],
    reflection: Reflection<'_>,
    seconds: Option<f64>,
) -> Result<(bool, Vec<Moved>, Option<Failure>), Error> {
    let budget = Budget::start(seconds);
    budget.check()?;
    let mut points = region.proposed(moved)?;
    let mut active = vec![false; points.len()];
    for &(v, _) in moved {
        active[v] = true;
    }
    let mut region_rows = HashSet::new();
    let mut orbit_rows = HashSet::new();
    if !reflection.tolerance.is_finite()
        || reflection.mapping.iter().any(|&(row, orbit)| {
            row >= points.len()
                || !active[row]
                || !reflection.orbits.registered(orbit)
                || !region_rows.insert(row)
                || !orbit_rows.insert(orbit)
        })
        || moved.iter().any(|(row, _)| !region_rows.contains(row))
        || !reflection.orbits.complete_rows(&orbit_rows)
    {
        return Err(Error::Invalid("Invalid reflected repair mapping"));
    }
    let (valid, failure) = run_projected(
        region,
        rows,
        &mut points,
        &active,
        fixed,
        Some(&reflection),
        false,
        budget.remaining(),
    )?;
    Ok((
        valid,
        moved.iter().map(|&(v, _)| (v, points[v])).collect(),
        failure,
    ))
}

#[allow(clippy::too_many_arguments)]
pub(super) fn run_projected(
    region: &Region,
    rows: &[usize],
    points: &mut [Point],
    active: &[bool],
    fixed: &[bool],
    reflection: Option<&Reflection<'_>>,
    intrinsic: bool,
    seconds: Option<f64>,
) -> Result<(bool, Option<Failure>), Error> {
    let budget = Budget::start(seconds);
    budget.check()?;
    let mut incident = vec![Vec::new(); points.len()];
    let mut source_triangles = Vec::with_capacity(rows.len());
    for (i, &f) in rows.iter().enumerate() {
        budget.check()?;
        let corners = &region.corners[f];
        for &v in corners {
            incident[v].push(i);
        }
        let source: Vec<_> = corners.iter().map(|&v| region.base[v]).collect();
        source_triangles.push(
            crate::tessellation::polygon_checked(&source, &|| budget.check())?
                .into_iter()
                .map(|t| t.map(|i| corners[i]))
                .collect::<Vec<_>>(),
        );
    }
    let mut scratch = crate::validation::PolygonCheck::default();
    let mut polygon = Vec::new();
    let mut dirty = vec![true; rows.len()];
    let intrinsic_normal =
        |polygon: &[Point], corners: &[usize], points: &[Point], triangles: &[[usize; 3]]| {
            if !intrinsic {
                return None;
            }
            let normal = crate::validation::polygon_normal(polygon);
            let invalid = triangles.iter().any(|&[a, b, c]| {
                dot(
                    normal,
                    cross(sub(points[b], points[a]), sub(points[c], points[a])),
                ) <= 0.
            });
            debug_assert_eq!(polygon.len(), corners.len());
            invalid.then_some(normal)
        };
    let mut valid = false;
    for _ in 0..128 {
        budget.check()?;
        let mut changed = false;
        let mut moved = reflection.map(|_| vec![false; points.len()]);
        for (i, &f) in rows.iter().enumerate() {
            if !dirty[i] {
                continue;
            }
            dirty[i] = false;
            polygon.clear();
            polygon.extend(region.corners[f].iter().map(|&v| points[v]));
            let current = triangles(&region.corners[f], points, &source_triangles[i]);
            let folded_normal = intrinsic_normal(&polygon, &region.corners[f], points, &current);
            if folded_normal.is_none()
                && crate::validation::canonical_polygon(
                    &polygon,
                    region.normals[f],
                    region.areas[f],
                    &mut scratch,
                    &|| budget.check(),
                )?
                && !folded(region, f, &current, points, fixed)
            {
                continue;
            }
            dirty[i] = true;
            let normal = folded_normal.unwrap_or(region.normals[f]);
            for [a, b, c] in current {
                budget.check()?;
                let minimum = dot(
                    normal,
                    cross(
                        sub(region.base[b], region.base[a]),
                        sub(region.base[c], region.base[a]),
                    ),
                )
                .abs()
                    * 0.25;
                let area = dot(
                    normal,
                    cross(sub(points[b], points[a]), sub(points[c], points[a])),
                );
                if area >= minimum {
                    continue;
                }
                let gb = cross(sub(points[c], points[a]), normal);
                let gc = cross(normal, sub(points[b], points[a]));
                let gradients = [std::array::from_fn(|k| -(gb[k] + gc[k])), gb, gc];
                let denominator: f64 = [a, b, c]
                    .iter()
                    .zip(&gradients)
                    .filter(|(v, _)| active[**v] && !fixed[**v])
                    .map(|(_, g)| {
                        g.iter()
                            .rev()
                            .map(|&x| f64::from(x) * f64::from(x))
                            .sum::<f64>()
                    })
                    .sum();
                if denominator <= 1e-30 {
                    continue;
                }
                let scale = ((minimum - area) / denominator) as f32;
                for (v, g) in [a, b, c].into_iter().zip(gradients) {
                    if active[v] && !fixed[v] {
                        for k in 0..3 {
                            points[v][k] += scale * g[k];
                        }
                        for &other in &incident[v] {
                            dirty[other] = true;
                        }
                        if let Some(moved) = &mut moved {
                            moved[v] = true;
                        }
                    }
                }
                changed = true;
            }
        }
        if let (Some(reflection), Some(moved)) = (reflection, moved)
            && moved.iter().any(|&on| on)
        {
            let (mirrored, failure) = reflection.project(points, &moved);
            if failure.is_some() {
                return Ok((false, failure));
            }
            for v in mirrored {
                for &other in &incident[v] {
                    dirty[other] = true;
                }
            }
        }
        for (i, &f) in rows.iter().enumerate() {
            if !dirty[i] {
                continue;
            }
            budget.check()?;
            polygon.clear();
            polygon.extend(region.corners[f].iter().map(|&v| points[v]));
            let current = triangles(&region.corners[f], points, &source_triangles[i]);
            dirty[i] = intrinsic_normal(&polygon, &region.corners[f], points, &current).is_some()
                || !crate::validation::canonical_polygon(
                    &polygon,
                    region.normals[f],
                    region.areas[f],
                    &mut scratch,
                    &|| budget.check(),
                )?
                || folded(region, f, &current, points, fixed);
        }
        if !dirty.iter().any(|&on| on) {
            valid = true;
            break;
        }
        if !changed {
            break;
        }
    }
    Ok((valid, None))
}
