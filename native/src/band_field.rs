// SPDX-License-Identifier: CC0-1.0
//! The 3D surface field of a protected band between its two fixed borders.
use crate::{
    Point, budget::Budget, errors::Error, mesh_input::MeshInput, surface_field::SurfaceField,
};
use std::collections::{BTreeSet, HashMap, VecDeque};

/// Follow existing edges on the mirror plane from `a` to `b`, with each vertex's share
/// of the path length.
fn seam(
    points: &[Point],
    neighbors: &[BTreeSet<usize>],
    axis: usize,
    a: usize,
    b: usize,
    budget: &Budget,
) -> Result<Vec<(usize, f64)>, Error> {
    let mut previous = vec![None; points.len()];
    let mut seen = vec![false; points.len()];
    seen[a] = true;
    let mut pending = VecDeque::from([a]);
    while !seen[b]
        && let Some(v) = pending.pop_front()
    {
        budget.check()?;
        for &other in &neighbors[v] {
            if points[other][axis].abs() <= (crate::reflection::MIRROR_DISTANCE as f32)
                && !seen[other]
            {
                seen[other] = true;
                previous[other] = Some(v);
                pending.push_back(other);
            }
        }
    }
    if !seen[b] {
        return Err(Error::Solve(
            "The protected band needs an existing edge seam on the symmetry plane. Source faces are not split.",
            0,
        ));
    }
    let mut path = vec![b];
    while let Some(parent) = previous[*path.last().unwrap()] {
        path.push(parent);
    }
    path.reverse();
    let mut lengths = vec![0.];
    for pair in path.windows(2) {
        lengths.push(
            lengths.last().unwrap()
                + crate::vector::mathutils_length(crate::vector::sub(
                    points[pair[1]],
                    points[pair[0]],
                )),
        );
    }
    let total = *lengths.last().unwrap();
    if total == 0. {
        return Err(Error::Solve("The protected band seam has zero length.", 0));
    }
    Ok(path
        .into_iter()
        .zip(lengths)
        .map(|(v, distance)| (v, distance / total))
        .collect())
}

/// `lower` and `upper` index `rim`. With `axis`, the field covers the half band on the
/// positive side, between its two seams on that mirror plane; otherwise it runs around
/// the closed band, and `cut` spaces its rows by arc length from one edge path.
#[allow(clippy::too_many_arguments)]
pub(crate) fn prepare(
    mesh: &MeshInput,
    faces: &[usize],
    lower: &[usize],
    upper: &[usize],
    rim: &[usize],
    axis: Option<usize>,
    cut: bool,
    budget: &Budget,
) -> Result<SurfaceField, Error> {
    budget.check()?;
    let corners = |f: usize| mesh.topology.face_vertices(f);
    let selected: Vec<_> = faces
        .iter()
        .copied()
        .filter(|&f| {
            axis.is_none_or(|axis| {
                corners(f).iter().all(|&v| {
                    mesh.positions[v as usize * 3 + axis]
                        >= -(crate::reflection::MIRROR_DISTANCE as f32)
                })
            })
        })
        .collect();
    let vertices: BTreeSet<_> = selected
        .iter()
        .flat_map(|&f| corners(f).iter().map(|&v| v as usize))
        .collect();
    let rows: Vec<_> = vertices.into_iter().collect();
    let indices: HashMap<_, _> = rows.iter().enumerate().map(|(i, &v)| (v, i)).collect();
    let points: Vec<Point> = rows.iter().map(|&v| mesh.point(v)).collect();
    let polygons: Vec<Vec<_>> = selected
        .iter()
        .map(|&f| corners(f).iter().map(|&v| indices[&(v as usize)]).collect())
        .collect();
    let match_rows = |ring: &[usize]| -> Result<Vec<usize>, Error> {
        ring.iter()
            .map(|&v| {
                indices.get(&rim[v]).copied().ok_or(Error::Solve(
                    "Topopatch could not trace the fixed border through the selected band faces.",
                    0,
                ))
            })
            .collect()
    };
    let bottom = match_rows(lower)?;
    let top = match_rows(upper)?;
    let Some(axis) = axis else {
        return SurfaceField::closed(points, &polygons, &bottom, &top, cut, budget);
    };
    let mut neighbors = vec![BTreeSet::new(); points.len()];
    for face in &polygons {
        for (i, &a) in face.iter().enumerate() {
            let b = face[(i + 1) % face.len()];
            neighbors[a].insert(b);
            neighbors[b].insert(a);
        }
    }
    let left = seam(&points, &neighbors, axis, bottom[0], top[0], budget)?;
    let right = seam(
        &points,
        &neighbors,
        axis,
        *bottom.last().unwrap(),
        *top.last().unwrap(),
        budget,
    )?;
    SurfaceField::open(
        points,
        &polygons,
        &bottom,
        &top,
        [&left, &right],
        &[axis],
        false,
        budget,
    )
}

#[cfg(test)]
#[path = "../../tests/native_band_field.rs"]
mod tests;
