// SPDX-License-Identifier: CC0-1.0
//! Python's view of a completed fill's measured flow and cell quality.
use pyo3::prelude::*;
pub use topopatch_search::result_quality::*;

/// `Quality` as Python reads it.
#[pyclass(
    name = "Quality",
    frozen,
    eq,
    skip_from_py_object,
    module = "_analysis"
)]
#[derive(Clone, PartialEq)]
pub struct PyQuality(pub Quality);

impl From<Quality> for PyQuality {
    fn from(value: Quality) -> Self {
        Self(value)
    }
}

#[pymethods]
impl PyQuality {
    #[getter]
    fn worst_cell(&self) -> f64 {
        self.0.worst_cell
    }
    #[getter]
    fn considered(&self) -> usize {
        self.0.considered
    }
    #[getter]
    fn exits(&self) -> usize {
        self.0.exits
    }
    #[getter]
    fn helical(&self) -> usize {
        self.0.helical
    }
    #[getter]
    fn poles(&self) -> usize {
        self.0.poles
    }
    #[getter]
    fn mean_cell(&self) -> f64 {
        self.0.mean_cell
    }
    #[getter]
    fn path_cost(&self) -> f64 {
        self.0.path_cost
    }
    #[getter]
    fn shape_cost(&self) -> f64 {
        self.0.shape_cost
    }
    #[getter]
    fn faces(&self) -> usize {
        self.0.faces
    }
    #[getter]
    fn spread(&self) -> f64 {
        self.0.spread
    }
}
