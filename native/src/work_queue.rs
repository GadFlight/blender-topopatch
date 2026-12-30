// SPDX-License-Identifier: CC0-1.0
//! The retained expansion as Python holds it.
use crate::Point;
use crate::py_errors::PyResult;
use pyo3::exceptions::PyIndexError;
use pyo3::prelude::*;
pub use topopatch_search::work_queue::*;

/// A full-resolution expansion retained for validation, publication or another fit.
/// Python can reject a projection without exporting and uploading this input again.
#[pyclass(name = "Expanded", frozen, skip_from_py_object)]
#[derive(Clone)]
pub struct PyExpanded(pub Expanded);

impl From<Expanded> for PyExpanded {
    fn from(expanded: Expanded) -> Self {
        Self(expanded)
    }
}

#[pymethods]
impl PyExpanded {
    #[getter]
    fn triangle_count(&self) -> usize {
        self.0
            .input
            .faces
            .iter()
            .filter(|face| face.len() == 3)
            .count()
    }
    #[getter]
    fn valid(&self) -> bool {
        self.0.valid()
    }

    #[pyo3(signature=(index=0))]
    fn geometry(&self, index: usize) -> PyResult<ExpansionGeometry> {
        if index != 0 {
            return Err(PyIndexError::new_err("Unknown expansion geometry").into());
        }
        Ok(ExpansionGeometry {
            points: self.0.input.points.clone(),
            faces: self.0.input.faces.clone(),
        })
    }
}

/// An expansion's coordinates and faces, exported for publication.
#[pyclass(frozen, get_all, skip_from_py_object, module = "_analysis")]
pub(crate) struct ExpansionGeometry {
    points: Vec<Point>,
    faces: Vec<Vec<usize>>,
}
