// SPDX-License-Identifier: CC0-1.0
//! Python entry point for whole-mesh reflection maps.
use crate::py_errors::PyResult;
use pyo3::prelude::*;
use pyo3::types::PyBytes;
pub use topopatch_mesh::reflection::*;

/// Whole captured graph, including loose edges. Each mask has its own success or
/// mismatch, while coordinate conversion, spatial index and row sets are shared.
#[pyfunction]
pub fn mesh_reflection_maps(
    py: Python<'_>,
    mesh: &crate::mesh_input::PyMeshInput,
    masks: Vec<u8>,
    tolerance: f64,
    seconds: Option<f64>,
) -> PyResult<Vec<Option<Py<PyBytes>>>> {
    let result = py.detach(|| mesh_maps(mesh, masks, tolerance, seconds))?;
    Ok(result
        .into_iter()
        .map(|bytes| bytes.map(|bytes| PyBytes::new(py, &bytes).unbind()))
        .collect())
}
