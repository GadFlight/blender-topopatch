// SPDX-FileCopyrightText: 2023 Blender Authors
// SPDX-License-Identifier: GPL-2.0-or-later
// Adapted for Topopatch by GadFlight, 2026. See the Blender attribution below.
//! Point queries using the same split and equal-distance rules as Blender's KDTree.
use crate::{Point, errors::Error, mesh_input::read, vector::sub};
use pyo3::{buffer::PyBuffer, prelude::*};
use rayon::prelude::*;

/// Compare only the chosen donor for each output face. Coincident centroids
/// alone do not establish that a face still has its original corners.
#[pyfunction]
pub(crate) fn matching_faces(
    py: Python<'_>,
    donors: PyBuffer<f32>,
    donor_offsets: PyBuffer<i32>,
    points: PyBuffer<f32>,
    offsets: PyBuffer<i32>,
    rows: PyBuffer<i32>,
) -> PyResult<Vec<bool>> {
    let donors = read(py, donors, 3)?;
    let points = read(py, points, 3)?;
    let donor_offsets = read(py, donor_offsets, 1)?;
    let offsets = read(py, offsets, 1)?;
    let rows = read(py, rows, 1)?;
    let valid = |o: &[i32], n: usize| {
        o.first() == Some(&0)
            && o.last().is_some_and(|&v| v as usize == n / 3)
            && o.windows(2).all(|w| i64::from(w[1]) - i64::from(w[0]) >= 3)
    };
    if !valid(&donor_offsets, donors.len())
        || !valid(&offsets, points.len())
        || rows.len() + 1 != offsets.len()
        || rows
            .iter()
            .any(|&r| r < 0 || r as usize >= donor_offsets.len() - 1)
    {
        return Err(Error::Invalid("Invalid face correspondence rows").into());
    }
    Ok(py.detach(|| {
        rows.par_iter()
            .enumerate()
            .map(|(i, &row)| {
                let r = row as usize;
                let old = &donors[3 * donor_offsets[r] as usize..3 * donor_offsets[r + 1] as usize];
                let new = &points[3 * offsets[i] as usize..3 * offsets[i + 1] as usize];
                if old.len() != new.len() {
                    return false;
                }
                let n = old.len() / 3;
                old.as_chunks::<3>().0.iter().enumerate().any(|(start, p)| {
                    p[..] == new[..3]
                        && [false, true].into_iter().any(|reverse| {
                            new.as_chunks::<3>().0.iter().enumerate().all(|(j, q)| {
                                let k = (start + if reverse { n - j } else { j }) % n;
                                q[..] == old[3 * k..3 * k + 3]
                            })
                        })
                })
            })
            .collect()
    }))
}

pub(crate) struct Samples {
    point: Point,
    index: usize,
    axis: usize,
    children: [Option<Box<Samples>>; 2],
}
impl Samples {
    pub(crate) fn build(mut rows: Vec<(usize, Point)>, depth: usize) -> Option<Box<Self>> {
        if rows.is_empty() {
            return None;
        }
        let axis = depth % 3;
        let middle = rows.len() / 2;
        // Match Blender's median partition and traversal: equal samples at a closed
        // seam must retain the same station, rather than acquire an arbitrary tie.
        // Adapted from BLI_kdtree.hh (Blender Authors, GPL-2.0-or-later).
        let mut left = 0;
        let mut right = rows.len() - 1;
        // Strictly increasing coordinates are already in the exact partition order.
        if rows.windows(2).all(|w| w[0].1[axis] < w[1].1[axis]) {
            right = left;
        }
        while right > left {
            let coordinate = rows[right].1[axis];
            let mut i = left;
            let mut j = right - 1;
            loop {
                while rows[i].1[axis] < coordinate {
                    i += 1;
                }
                while rows[j].1[axis] > coordinate && j > left {
                    j -= 1;
                }
                if i >= j {
                    break;
                }
                rows.swap(i, j);
                i += 1;
                j -= 1;
            }
            rows.swap(i, right);
            if i >= middle {
                right = i.saturating_sub(1);
            }
            if i <= middle {
                left = i + 1;
            }
        }
        let right = rows.split_off(middle + 1);
        let (index, point) = rows.pop().unwrap();
        Some(Box::new(Self {
            point,
            index,
            axis,
            children: [Self::build(rows, depth + 1), Self::build(right, depth + 1)],
        }))
    }
    pub(crate) fn nearest(&self, point: Point, best: &mut (f32, usize)) {
        let delta = point[self.axis] - self.point[self.axis];
        let side = usize::from(delta > 0.);
        let crossing = delta * delta < best.0;
        if crossing {
            let difference = sub(point, self.point);
            let squared = crate::vector::dot(difference, difference);
            if squared < best.0 {
                *best = (squared, self.index);
            }
        }
        if let Some(child) = &self.children[side] {
            child.nearest(point, best);
        }
        if delta * delta < best.0
            && let Some(child) = &self.children[1 - side]
        {
            child.nearest(point, best);
        }
    }
}

#[pyfunction]
pub(crate) fn nearest_rows(
    py: Python<'_>,
    source: PyBuffer<f32>,
    queries: PyBuffer<f32>,
) -> PyResult<Vec<usize>> {
    let source = read(py, source, 3)?;
    let queries = read(py, queries, 3)?;
    if source.is_empty() || source.iter().chain(&queries).any(|x| !x.is_finite()) {
        return Err(Error::Invalid(
            "Nearest-face provenance requires finite coordinates and donor faces",
        )
        .into());
    }
    Ok(py.detach(|| {
        let tree = Samples::build(
            source
                .as_chunks::<3>()
                .0
                .iter()
                .enumerate()
                .map(|(i, p)| (i, *p))
                .collect(),
            0,
        )
        .unwrap();
        queries
            .par_chunks_exact(3)
            .map(|p| {
                let mut best = (f32::MAX, 0);
                tree.nearest([p[0], p[1], p[2]], &mut best);
                best.1
            })
            .collect()
    }))
}
