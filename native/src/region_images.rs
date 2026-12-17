// SPDX-License-Identifier: CC0-1.0
//! Complete mirrored region and visible-rim resolution without Python topology tables.
use super::{Problem, RegionContext};
use crate::{budget::Budget, errors::Error};
use std::collections::{BTreeMap, BTreeSet, HashMap};
pub(crate) type Image = (Vec<usize>, Vec<usize>, u8, bool);

fn missing_mirror_detail(
    ctx: &RegionContext,
    row: usize,
    axis: usize,
    budget: &Budget,
) -> Option<String> {
    let mut target = ctx.point(row).map(f64::from);
    target[axis] = -target[axis];
    let tolerance = crate::reflection::MIRROR_DISTANCE;
    let (mut nearest, mut distance, mut close) = (0, f64::INFINITY, 0);
    for other in 0..ctx.flags.hidden_vertices.len() {
        if other % 1024 == 0 && budget.expired() {
            return None;
        }
        let delta = crate::vector::sub(ctx.point(other).map(f64::from), target);
        let squared = crate::vector::dot(delta, delta);
        if squared < distance {
            nearest = other;
            distance = squared;
        }
        close += usize::from(squared <= tolerance * tolerance);
    }
    let hidden = if ctx.flags.hidden_vertices[nearest] != 0 {
        " (hidden)"
    } else {
        ""
    };
    Some(format!(
        "For unmatched vertex {row}, the nearest vertex to its reflected position is {nearest}{hidden}, {:.6e} mesh units away. There are {close} candidates within the geometric comparison distance of {tolerance:.6e} mesh units.",
        distance.sqrt()
    ))
}
pub(super) fn separate_patches(regions: &[(Vec<usize>, Vec<usize>)]) -> Problem {
    let mut counts: Vec<_> = regions.iter().map(|(_, faces)| faces.len()).collect();
    counts.sort_unstable_by(|a, b| b.cmp(a));
    let sizes = counts
        .iter()
        .map(usize::to_string)
        .collect::<Vec<_>>()
        .join(", ");
    Problem::SeparatePatches(format!(
        "Select one patch at a time. The selection contains {} separate patches ({sizes} faces). Select Largest Patch keeps the largest connected selection.",
        counts.len()
    ))
}

pub(crate) fn rim_targets(
    ctx: &RegionContext,
    images: Vec<(Vec<usize>, u8)>,
) -> Result<Vec<(usize, crate::Point)>, Error> {
    let Some((ring, _)) = images.first() else {
        return Err(Error::Invalid("Missing source rim images"));
    };
    let canonical: BTreeSet<_> = ring.iter().copied().collect();
    if images.iter().any(|(rows, mask)| {
        *mask > 7
            || rows.len() != ring.len()
            || rows.iter().any(|&v| v >= ctx.flags.hidden_vertices.len())
    }) {
        return Err(Error::Invalid("Invalid source rim images"));
    }
    let reflect = |mut p: crate::Point, mask: u8| {
        for (axis, value) in p.iter_mut().enumerate() {
            if mask & (1 << axis) != 0 {
                *value = -*value;
            }
        }
        p
    };
    // Preserve image order and Vector's float32 accumulation and reciprocal.
    let twins: Vec<_> = images
        .iter()
        .filter(|(_, mask)| *mask != 0)
        .map(|(rows, mask)| {
            let mut rows = rows.clone();
            if !mask.count_ones().is_multiple_of(2) {
                rows.reverse();
            }
            (*mask, rows)
        })
        .collect();
    let mut targets = BTreeMap::new();
    for (i, &v) in ring.iter().enumerate() {
        let mut sum = ctx.point(v);
        let mut count = 1;
        for (mask, rows) in &twins {
            if canonical.contains(&rows[i]) {
                let other = reflect(ctx.point(rows[i]), *mask);
                for axis in 0..3 {
                    sum[axis] += other[axis];
                }
                count += 1;
            }
        }
        let inverse = 1. / count as f32;
        targets.insert(v, sum.map(|value| value * inverse));
    }
    for (mask, rows) in twins {
        for (&v, other) in ring.iter().zip(rows) {
            if !canonical.contains(&other) {
                targets.insert(other, reflect(targets[&v], mask));
            }
        }
    }
    Ok(targets.into_iter().collect())
}

pub(crate) fn validate(
    ctx: &RegionContext,
    maps: &[(usize, Vec<i32>)],
    budget: &Budget,
) -> Result<(), Problem> {
    crate::source_constraints::validate_maps(maps, ctx.flags.hidden_vertices.len(), budget)?;
    Ok(())
}

/// Canonical corner cycle, independent of starting corner and winding.
fn cycle_key(vertices: &[usize]) -> Vec<usize> {
    let Some(start) = (0..vertices.len()).min_by_key(|&i| vertices[i]) else {
        return Vec::new();
    };
    let n = vertices.len();
    let forward: Vec<_> = (0..n).map(|i| vertices[(start + i) % n]).collect();
    let reverse: Vec<_> = (0..n).map(|i| vertices[(start + n - i) % n]).collect();
    forward.min(reverse)
}

/// The unique face with the mapped cycle. Duplicate cycles are ambiguous.
pub(super) fn matching_face(ctx: &RegionContext, vertices: &[usize]) -> Option<usize> {
    let first = *vertices.first()?;
    let key = cycle_key(vertices);
    let mut matches = ctx
        .mesh
        .vertex_face_rows(first)
        .iter()
        .map(|&f| f as usize)
        .filter(|&f| {
            let corners: Vec<_> = ctx.corners(f).iter().map(|&v| v as usize).collect();
            cycle_key(&corners) == key
        });
    let face = matches.next()?;
    matches.next().is_none().then_some(face)
}

pub(crate) fn resolve(
    ctx: &RegionContext,
    regions: Vec<(Vec<usize>, Vec<usize>)>,
    maps: &[(usize, Vec<i32>)],
    budget: &Budget,
) -> Result<Vec<Image>, Problem> {
    resolve_regions(ctx, regions, maps, budget, false)
}

pub(crate) fn replacement(
    ctx: &RegionContext,
    regions: Vec<(Vec<usize>, Vec<usize>)>,
    maps: &[(usize, Vec<i32>)],
    budget: &Budget,
) -> Result<Vec<Image>, Problem> {
    resolve_regions(ctx, regions, maps, budget, true)
}

fn resolve_regions(
    ctx: &RegionContext,
    regions: Vec<(Vec<usize>, Vec<usize>)>,
    maps: &[(usize, Vec<i32>)],
    budget: &Budget,
    replacement: bool,
) -> Result<Vec<Image>, Problem> {
    ctx.prepare(budget)?;
    let count = ctx.flags.hidden_vertices.len();
    if regions.is_empty()
        || regions.iter().any(|(r, f)| {
            r.len() < 3
                || r.iter().any(|&v| v >= count)
                || f.iter().any(|&f| f >= ctx.flags.hidden_faces.len())
        })
    {
        return Err(Error::Invalid("Invalid mirrored source regions").into());
    }
    let (ring, faces) = &regions[0];
    let mut rows: BTreeSet<_> = ring.iter().copied().collect();
    for &f in faces.iter().filter(|_| !replacement) {
        budget.check()?;
        rows.extend(ctx.corners(f).iter().map(|&v| v as usize));
    }
    let members: Vec<_> = rows.into_iter().collect();
    let mut masks = BTreeMap::from([(0u8, members.clone())]);
    for (axis, map) in maps {
        for (mask, previous) in masks.clone() {
            budget.check()?;
            let missing: Vec<_> = previous.iter().copied().filter(|&v| map[v] < 0).collect();
            if !missing.is_empty() {
                let detail = missing_mirror_detail(ctx, missing[0], *axis, budget);
                let axis = ["X", "Y", "Z"][*axis];
                let location = if replacement { "patch border" } else { "patch" };
                let subject = if missing.len() == 1 {
                    "One vertex has".to_string()
                } else {
                    format!("{} vertices have", missing.len())
                };
                return Err(Problem::Refused(
                    format!(
                        "{subject} no {axis}-axis mirror match on the {location}. Show Problem Vertices marks the affected selection. Enable Ignore Symmetry to use only the selected patch."
                    ),
                    Some(missing),
                    detail,
                ));
            }
            masks.insert(
                mask | (1 << axis),
                previous.iter().map(|&v| map[v] as usize).collect(),
            );
        }
    }
    for (&mask, image) in &masks {
        for (axis, map) in maps {
            budget.check()?;
            if let Some((&v, _)) = image
                .iter()
                .zip(&masks[&(mask ^ (1 << axis))])
                .find(|&(&v, &other)| map[v] != other as i32)
            {
                let name = ["X", "Y", "Z"][*axis];
                return Err(Problem::SymmetryEvidence(
                    format!(
                        "The enabled mirror axes disagree on the {name}-axis match for vertex {v}. Show Problem Vertices marks it."
                    ),
                    vec![v],
                ));
            }
        }
    }
    let mut result = Vec::new();
    let mut occupied = BTreeSet::new();
    let mut resolved: BTreeMap<BTreeSet<usize>, BTreeSet<usize>> = BTreeMap::new();
    for (mask, image) in masks {
        budget.check()?;
        let mapping: HashMap<_, _> = members.iter().copied().zip(image).collect();
        let mut rim: Vec<_> = ring.iter().map(|v| mapping[v]).collect();
        if !mask.count_ones().is_multiple_of(2) {
            rim.reverse();
        }
        let mut copied = BTreeSet::new();
        let selected_region = regions
            .iter()
            .find(|(other, _)| cycle_key(other) == cycle_key(&rim));
        if replacement && let Some((_, footprint)) = selected_region {
            copied.extend(footprint);
        }
        for &face in faces.iter().filter(|_| !replacement) {
            budget.check()?;
            let mut vertices: Vec<_> = ctx
                .corners(face)
                .iter()
                .map(|&v| mapping[&(v as usize)])
                .collect();
            let Some(face) = matching_face(ctx, &vertices) else {
                vertices.sort_unstable();
                vertices.dedup();
                return Err(Problem::SymmetryEvidence(
                    "The reflected corners do not identify a single matching face. Show Problem Vertices marks those corners.".into(),
                    vertices,
                ));
            };
            copied.insert(face);
        }
        let mut barriers = BTreeSet::new();
        for i in 0..rim.len() {
            budget.check()?;
            let (a, b) = (rim[i], rim[(i + 1) % rim.len()]);
            let mut matches = ctx
                .mesh
                .vertex_edge_rows(a)
                .iter()
                .copied()
                .map(|e| e as usize)
                .filter(|&e| ctx.ends(e).contains(&b))
                .peekable();
            let exists = matches.peek().is_some();
            if let Some(edge) = matches.find(|&e| ctx.flags.hidden_edges[e] == 0) {
                barriers.insert(edge);
            } else {
                let message = if exists {
                    "An edge on the mirrored border is hidden. Reveal it with Alt+H."
                } else {
                    "Two consecutive vertices on the mirrored border have no edge between them."
                };
                return Err(Problem::SymmetryEvidence(
                    format!("{message} Show Problem Vertices marks the two vertices."),
                    vec![a.min(b), a.max(b)],
                ));
            }
        }
        if replacement && selected_region.is_none() && ctx.flags.has_hidden {
            let hidden: Vec<_> = rim
                .iter()
                .copied()
                .filter(|&v| {
                    ctx.mesh
                        .vertex_face_rows(v)
                        .iter()
                        .any(|&f| ctx.flags.hidden_faces[f as usize] != 0)
                })
                .collect();
            if !hidden.is_empty() {
                return Err(Problem::vertices(
                    "The mirrored border touches hidden geometry. Reveal it with Alt+H and try again.",
                    hidden,
                ));
            }
        }
        if replacement
            && selected_region.is_none()
            && faces.is_empty()
            && barriers.iter().any(|&e| ctx.linked(e).len() > 1)
        {
            return Err(Problem::Symmetry(
                "The reflected opening has a filled border.",
            ));
        }
        if replacement && selected_region.is_none() && !faces.is_empty() {
            let first_edge = |r: &[usize]| {
                ctx.mesh
                    .vertex_edge_rows(r[0])
                    .iter()
                    .copied()
                    .find(|&e| ctx.ends(e as usize).contains(&r[1]))
                    .map(|e| e as usize)
            };
            let error = || {
                Problem::Symmetry("The mirrored border does not identify a matching patch side.")
            };
            let seed = first_edge(&rim).ok_or_else(error)?;
            let source_edge = first_edge(ring).ok_or_else(error)?;
            let source_faces: BTreeSet<_> = faces.iter().copied().collect();
            if !ctx
                .linked(source_edge)
                .iter()
                .any(|&f| source_faces.contains(&(f as usize)))
            {
                return Err(error());
            }
            let winding = ctx.winds_with(ring, &source_faces, source_edge);
            let mut sides = super::selection::Floods::new(ctx, seed);
            copied = loop {
                let side = sides.next(ctx, &barriers, budget)?.ok_or_else(error)?;
                if ctx.winds_with(&rim, &side, seed) == winding
                    && super::selection::closed(ctx, &side, &barriers, false, budget)?.as_ref()
                        == Some(&barriers)
                {
                    break side;
                }
            };
        }
        if mapping.values().any(|&v| ctx.flags.hidden_vertices[v] != 0)
            || copied.iter().any(|&f| {
                ctx.flags.hidden_faces[f] != 0
                    || replacement
                        && ctx.flags.has_hidden
                        && ctx
                            .corners(f)
                            .iter()
                            .any(|&v| ctx.flags.hidden_vertices[v as usize] != 0)
                    || ctx
                        .face_edges(f)
                        .iter()
                        .any(|&e| ctx.flags.hidden_edges[e as usize] != 0)
            })
        {
            return Err(Problem::Symmetry(
                "A mirrored patch contains hidden geometry. Reveal it with Alt+H and try again.",
            ));
        }
        ctx.require_visible(mapping.values().copied(), budget)?;
        if replacement && ctx.flags.has_hidden {
            ctx.require_visible(
                copied
                    .iter()
                    .flat_map(|&f| ctx.corners(f))
                    .map(|&v| v as usize),
                budget,
            )?;
        }
        let key: BTreeSet<_> = rim.iter().copied().collect();
        if let Some(previous) = resolved.get(&key) {
            if previous != &copied {
                return Err(Problem::Symmetry(
                    "Mirrored boundaries enclose incompatible regions.",
                ));
            }
        } else {
            if !occupied.is_disjoint(&copied) {
                let (other_rim, other_faces) = resolved
                    .iter()
                    .find(|(_, other)| !other.is_disjoint(&copied))
                    .expect("occupied faces belong to a resolved image");
                let shared = other_faces.intersection(&copied).count();
                let a = other_faces.len() - shared;
                let b = copied.len() - shared;
                return Err(Problem::SymmetryEvidence(
                    format!(
                        "The selected patch overlaps its mirror but their boundaries differ. They share {shared} faces, with {a} and {b} faces outside the overlap. Show Problem Vertices selects the differing border vertices. Select a patch that mirrors onto itself or enable Ignore Symmetry."
                    ),
                    key.symmetric_difference(other_rim).copied().collect(),
                ));
            }
            occupied.extend(&copied);
            resolved.insert(key, copied.clone());
        }
        let selected = copied.iter().any(|&f| ctx.flags.selected_faces[f] != 0)
            || rim.iter().all(|&v| ctx.flags.selected_vertices[v] != 0);
        result.push((rim, copied.into_iter().collect(), mask, selected));
    }
    if regions.iter().any(|(r, f)| {
        resolved.get(&r.iter().copied().collect()) != Some(&f.iter().copied().collect())
    }) {
        return Err(separate_patches(&regions));
    }
    Ok(result)
}
