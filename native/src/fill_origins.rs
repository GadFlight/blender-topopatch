// SPDX-License-Identifier: CC0-1.0
//! Report generator provenance carried by the published layouts.
use crate::work_queue::PyExpanded;
use pyo3::prelude::*;

#[pyfunction]
pub(crate) fn fill_origins(layouts: Vec<PyRef<'_, PyExpanded>>) -> Vec<&'static str> {
    layouts
        .iter()
        .flat_map(|layout| layout.0.origins.iter().copied())
        .collect()
}
