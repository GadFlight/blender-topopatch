// SPDX-License-Identifier: CC0-1.0
//! A positive sculpt face-set identifier when the increasing sequence is exhausted.
use crate::py_errors::PyResult;
use pyo3::{buffer::PyBuffer, prelude::*};
use std::collections::BTreeSet;

#[pyfunction]
pub(crate) fn free_face_set(py: Python<'_>, values: PyBuffer<i32>) -> PyResult<Option<u32>> {
    let values = crate::mesh_input::read(py, values, 1)?;
    Ok(py.detach(|| {
        // With N faces, a free positive identifier must occur within the first N+1
        // identifiers, unless the representable range is full.
        let limit = values.len().saturating_add(1).min(i32::MAX as usize) as u32;
        let used: BTreeSet<_> = values
            .into_iter()
            .map(i32::unsigned_abs)
            .filter(|id| (1..=limit).contains(id))
            .collect();
        (1..=limit)
            .zip(used.into_iter().chain(std::iter::once(0)))
            .find_map(|(candidate, id)| (candidate != id).then_some(candidate))
    }))
}
