// SPDX-License-Identifier: CC0-1.0
//! Python entry points over the point index.
use crate::py_errors::PyResult;
use crate::{errors::Error, mesh_input::read};
use pyo3::{buffer::PyBuffer, prelude::*};
use rayon::prelude::*;
pub use topopatch_mesh::point_index::*;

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
        let index = Samples::new(source.as_chunks::<3>().0).expect("donors validated above");
        queries
            .as_chunks::<3>()
            .0
            .par_iter()
            .map(|&point| index.closest(point).id)
            .collect()
    }))
}
