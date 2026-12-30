// SPDX-License-Identifier: CC0-1.0
//! Python classes and functions over the foundation types: positions, the operation's
//! surface settings and refinement policy, the result digest and the candidate audit.
use crate::py_errors::PyResult;
use crate::{Point, Position, candidate_archive, candidate_audit};
use pyo3::exceptions::PyRuntimeError;
use pyo3::prelude::*;
use pyo3::types::PyBytes;

/// A vertex and the position it has or should take.
#[pyclass(
    name = "Position",
    frozen,
    get_all,
    from_py_object,
    module = "_analysis"
)]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PyPosition {
    vertex: usize,
    point: Point,
}

#[pymethods]
impl PyPosition {
    #[new]
    fn new(vertex: usize, point: Point) -> Self {
        Self { vertex, point }
    }
}

impl From<Position> for PyPosition {
    fn from(Position { vertex, point }: Position) -> Self {
        Self { vertex, point }
    }
}

impl From<PyPosition> for Position {
    fn from(PyPosition { vertex, point }: PyPosition) -> Self {
        Self { vertex, point }
    }
}

/// `positions` as Python objects.
pub fn to_python(positions: &[Position]) -> Vec<PyPosition> {
    positions.iter().copied().map(Into::into).collect()
}

/// Positions Python passed.
pub fn from_python(positions: Vec<PyPosition>) -> Vec<Position> {
    positions.into_iter().map(Into::into).collect()
}

/// The Surface Fit Target, its scoring weight, the fold allowance and whether the gap is
/// measured exactly, with whether the user asked for an Inset's central fan. They travel
/// together into every budget of an operation.
#[pyclass(
    name = "SurfaceSettings",
    frozen,
    eq,
    get_all,
    skip_from_py_object,
    module = "_analysis"
)]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SurfaceSettings {
    target: f64,
    weight: f64,
    allow_folds: bool,
    exact_gap: bool,
    fan_requested: bool,
    least_stretch: bool,
}

#[pymethods]
impl SurfaceSettings {
    #[new]
    #[pyo3(signature = (*, target, weight, allow_folds, exact_gap, fan_requested, least_stretch))]
    fn new(
        target: f64,
        weight: f64,
        allow_folds: bool,
        exact_gap: bool,
        fan_requested: bool,
        least_stretch: bool,
    ) -> Self {
        Self {
            target,
            weight,
            allow_folds,
            exact_gap,
            fan_requested,
            least_stretch,
        }
    }
}

/// Set the acceptance target, scoring weight, fold allowance, gap measurement, fan request
/// and way of polishing for the operation (`budget::set_surface_fit`), returning the previous settings.
#[pyfunction]
#[pyo3(signature=(target, weight, allow_folds=false, exact_gap=false, fan_requested=false, least_stretch=false))]
pub fn set_surface_fit(
    target: f64,
    weight: f64,
    allow_folds: bool,
    exact_gap: bool,
    fan_requested: bool,
    least_stretch: bool,
) -> PyResult<SurfaceSettings> {
    let crate::budget::SurfaceSettings {
        target,
        weight,
        allow_folds,
        exact_gap,
        fan_requested,
        least_stretch,
    } = crate::budget::set_surface_fit(crate::budget::SurfaceSettings {
        target,
        weight,
        allow_folds,
        exact_gap,
        fan_requested,
        least_stretch,
    })?;
    Ok(SurfaceSettings {
        target,
        weight,
        allow_folds,
        exact_gap,
        fan_requested,
        least_stretch,
    })
}

/// Score fills with the default weights but for `changed`, by name, returning the previous
/// weights (`fill_score::Weights`).
#[pyfunction]
pub fn set_score_weights(
    changed: std::collections::BTreeMap<String, f64>,
) -> PyResult<std::collections::BTreeMap<&'static str, f64>> {
    let mut weights = crate::fill_score::Weights::DEFAULT;
    for (name, value) in changed {
        weights.set(&name, value)?;
    }
    Ok(crate::fill_score::set_weights(weights).named())
}

/// Start the operator's refinement clock `elapsed` seconds ago (`budget::set_fill_elapsed`).
#[pyfunction]
#[pyo3(signature=(elapsed, first_valid=false))]
pub fn set_fill_elapsed(elapsed: Option<f64>, first_valid: bool) -> PyResult<()> {
    Ok(crate::budget::set_fill_elapsed(elapsed, first_valid)?)
}

/// The result cache's input identity (`digest`).
#[pyclass(module = "_analysis")]
pub struct Digest(blake3::Hasher);

#[pymethods]
impl Digest {
    #[new]
    #[pyo3(signature = (data=b"".as_slice()))]
    fn new(py: Python<'_>, data: &[u8]) -> Self {
        let mut digest = Self(blake3::Hasher::new());
        digest.update(py, data);
        digest
    }

    fn update(&mut self, py: Python<'_>, data: &[u8]) {
        let hasher = &mut self.0;
        py.detach(|| crate::digest::feed(hasher, data));
    }

    fn digest<'py>(&self, py: Python<'py>) -> Bound<'py, PyBytes> {
        PyBytes::new(py, self.0.finalize().as_bytes())
    }
}

/// The candidate archive being written (`candidate_archive::CandidateArchive`).
#[pyclass(name = "CandidateArchive", frozen, from_py_object)]
#[derive(Clone)]
pub struct CandidateArchive(pub candidate_archive::CandidateArchive);

#[pymethods]
impl CandidateArchive {
    /// The compressed archive, waiting for the writer if necessary.
    fn data<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyBytes>> {
        match py.detach(|| self.0.wait()) {
            Ok(data) => Ok(PyBytes::new(py, data)),
            Err(error) => Err(PyRuntimeError::new_err(format!(
                "Could not encode the candidate archive: {error}"
            ))
            .into()),
        }
    }
    /// The bytes it occupies, zero while it is still being written.
    pub fn stored_bytes(&self) -> usize {
        self.0.stored_bytes()
    }
}

/// Retain only the scored ancestors of a published fill across adjustments.
#[pyclass(name = "Evidence", frozen, from_py_object, module = "_analysis")]
#[derive(Clone, Default)]
pub struct Evidence(pub candidate_audit::Evidence);

#[pymethods]
impl Evidence {
    fn include(&self) {
        self.0.include();
    }
}

#[pyfunction]
pub fn start_candidates() -> PyResult<()> {
    candidate_audit::start_candidates()
        .map_err(|error| PyRuntimeError::new_err(error.message()).into())
}

/// A cache hit returns the original archive without starting another writer.
#[pyfunction]
pub fn discard_candidates() {
    candidate_audit::discard_candidates();
}

#[pyfunction]
pub fn finish_candidates(
    first: String,
    first_decisions: String,
    offset: usize,
) -> PyResult<CandidateArchive> {
    let archive = candidate_audit::finish_candidates(first, first_decisions, offset)
        .map_err(|error| PyRuntimeError::new_err(error.message()))?;
    Ok(CandidateArchive(archive.map_err(PyErr::from)?))
}

/// Positions Python passed in a request field (`#[pyo3(from_py_with)]`).
pub fn extract_positions(positions: &Bound<'_, PyAny>) -> pyo3::PyResult<Vec<Position>> {
    Ok(from_python(positions.extract()?))
}

/// The retained evidence Python passed in a request field, if any.
pub fn extract_evidence(
    evidence: &Bound<'_, PyAny>,
) -> pyo3::PyResult<Option<candidate_audit::Evidence>> {
    Ok(evidence
        .extract::<Option<Evidence>>()?
        .map(|evidence| evidence.0))
}
