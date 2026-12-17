// SPDX-License-Identifier: CC0-1.0

pub(crate) struct Samples {
    nodes: Vec<Node>,
}

struct Node {
    id: usize,
    point: [f32; 3],
    bounds: Bounds,
}

#[derive(Clone, Copy)]
struct Bounds {
    min: [f32; 3],
    max: [f32; 3],
    min_id: usize,
}

impl Samples {
    pub(crate) fn new(rows: Vec<(usize, [f32; 3])>) -> Option<Self> {
        if rows.is_empty() {
            return None;
        }
        let mut nodes: Vec<_> = rows
            .into_iter()
            .map(|(id, point)| Node {
                id,
                point,
                bounds: Bounds {
                    min: point,
                    max: point,
                    min_id: id,
                },
            })
            .collect();
        build(&mut nodes);
        Some(Self { nodes })
    }

    pub(crate) fn closest(&self, query: [f32; 3]) -> (f64, usize) {
        let mut best = (f64::INFINITY, usize::MAX);
        search(&self.nodes, query.map(f64::from), &mut best);
        best
    }
}

fn build(nodes: &mut [Node]) {
    if nodes.len() <= 1 {
        return;
    }
    let mut bounds = nodes[0].bounds;
    for node in &nodes[1..] {
        for axis in 0..3 {
            bounds.min[axis] = bounds.min[axis].min(node.point[axis]);
            bounds.max[axis] = bounds.max[axis].max(node.point[axis]);
        }
        bounds.min_id = bounds.min_id.min(node.id);
    }
    let extent: [f64; 3] =
        std::array::from_fn(|axis| f64::from(bounds.max[axis]) - f64::from(bounds.min[axis]));
    let mut axis = 0;
    for candidate in 1..3 {
        if extent[candidate] > extent[axis] {
            axis = candidate;
        }
    }
    let (left, root, right) = nodes.select_nth_unstable_by(nodes.len() / 2, |a, b| {
        a.point[axis]
            .total_cmp(&b.point[axis])
            .then_with(|| a.id.cmp(&b.id))
    });
    root.bounds = bounds;
    build(left);
    build(right);
}

fn squared([x, y, z]: [f64; 3]) -> f64 {
    x * x + y * y + z * z
}

fn lower_key(nodes: &[Node], query: [f64; 3]) -> (f64, usize) {
    let Some(root) = nodes.get(nodes.len() / 2) else {
        return (f64::INFINITY, usize::MAX);
    };
    let bounds = root.bounds;
    let delta = std::array::from_fn(|axis| {
        let coordinate = query[axis];
        coordinate - coordinate.clamp(f64::from(bounds.min[axis]), f64::from(bounds.max[axis]))
    });
    // The smallest ID bounds the entire subtree when its distance ties the best.
    (squared(delta), bounds.min_id)
}

fn search(nodes: &[Node], query: [f64; 3], best: &mut (f64, usize)) {
    let (left, root_and_right) = nodes.split_at(nodes.len() / 2);
    let (root, right) = root_and_right
        .split_first()
        .expect("nonempty sample subtree");
    let delta = std::array::from_fn(|axis| query[axis] - f64::from(root.point[axis]));
    let candidate = (squared(delta), root.id);
    if candidate < *best {
        *best = candidate;
    }
    let left_key = lower_key(left, query);
    let right_key = lower_key(right, query);
    let (near, near_key, far, far_key) = if left_key <= right_key {
        (left, left_key, right, right_key)
    } else {
        (right, right_key, left, left_key)
    };
    if near_key < *best {
        search(near, query, best);
    }
    if far_key < *best {
        search(far, query, best);
    }
}

use crate::{errors::Error, mesh_input::read};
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
        let rows = source
            .as_chunks::<3>()
            .0
            .iter()
            .copied()
            .enumerate()
            .collect();
        let index = Samples::new(rows).expect("donors validated above");
        queries
            .as_chunks::<3>()
            .0
            .par_iter()
            .map(|&point| index.closest(point).1)
            .collect()
    }))
}
