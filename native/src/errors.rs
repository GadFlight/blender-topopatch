//! Typed numerical, cancellation and invariant failures shared by native entry points.
use pyo3::IntoPyObjectExt;
use pyo3::exceptions::{PyTimeoutError, PyValueError};
use pyo3::prelude::*;
use std::fmt;

pyo3::create_exception!(_analysis, SolveError, PyValueError);
// An invariant failure of the engine itself (a cancelled or disconnected queue, a worker
// panic, a correspondence mismatch escaping its handler). A `ValueError` so that the
// operators' existing ladder reports it as an internal error instead of a traceback; not a
// `SolveError`, which consumers may treat as one candidate's numerical failure.
pyo3::create_exception!(_analysis, EngineError, PyValueError);
pyo3::create_exception!(_analysis, ReflectionError, PyValueError);

#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) enum Error {
    Timeout,
    Cancelled,
    Mismatch,
    Reflection,
    /// A numerical refusal with its `reason` bits; 0 when Python needs only the message.
    Solve(&'static str, u8),
    Invalid(&'static str),
    Panicked,
    Disconnected,
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Self::Timeout => "Native search deadline expired",
            Self::Cancelled => "Native queue cancelled",
            Self::Mismatch => "Reflection correspondence mismatch",
            Self::Reflection => "The surroundings contain missing or conflicting mirror matches.",
            Self::Solve(message, _) | Self::Invalid(message) => message,
            Self::Panicked => "Native queue worker panicked",
            Self::Disconnected => "Native queue disconnected",
        })
    }
}

impl From<Error> for PyErr {
    fn from(error: Error) -> Self {
        match error {
            Error::Timeout => PyTimeoutError::new_err(error.to_string()),
            Error::Solve(message, 0) => SolveError::new_err(message),
            Error::Solve(message, bits) => {
                Python::attach(|py| tagged(py, SolveError::new_err(message), bits))
            }
            Error::Reflection => ReflectionError::new_err(error.to_string()),
            Error::Invalid(message) => PyValueError::new_err(message),
            Error::Cancelled | Error::Mismatch | Error::Panicked | Error::Disconnected => {
                EngineError::new_err(error.to_string())
            }
        }
    }
}

type Face = (Vec<crate::Point>, crate::Point, f64);

/// Refusals whose kind Python acts on. Producers attach the corresponding bit alongside these
/// messages; the bits travel in `Failure::reasons`, so no consumer reads message text.
pub(crate) mod reason {
    pub(crate) const RELAX_INTERSECTION: u8 = 1;
    pub(crate) const SURFACE_MISS: u8 = 2;
    pub(crate) const SURFACE_SPAN: u8 = 4;
    pub(crate) const SEAM_CROSSING: u8 = 8;
    /// The message is a heading followed by each layout's own reason.
    pub(crate) const LISTS_LAYOUTS: u8 = 16;

    pub(crate) const RELAX_INTERSECTS: &str = "The relaxed patch intersects itself.";
    pub(crate) const DENSITY_MISSES: &str =
        "The density fallback misses the selected surface at its fitted spacing.";
    pub(crate) const SPANS_TOO_FAR: &str =
        "The generated faces span too far from the selected surface at this row spacing.";
    pub(crate) const CROSSES_SEAM: &str = "An inset face crosses a protected mirror plane.";
}
/// What the engine knows about a failure beyond its message, carried by the exception.
///
/// Scalars are plain fields. Structured values are stored as Python objects but written
/// only through the typed setters below, so their shapes are fixed here, in one place,
/// and `analysis_engine.NativeFailureDetails` can declare them without validating them.
#[pyclass(module = "_analysis", get_all)]
#[derive(Default)]
pub(crate) struct Failure {
    pub(crate) symmetry: bool,
    pub(crate) symmetry_mismatch: bool,
    pub(crate) projection_started: bool,
    pub(crate) path_fit: bool,
    pub(crate) spline_fit: bool,
    pub(crate) conformed: usize,
    pub(crate) source_reflection_vertex: Option<usize>,
    pub(crate) reflection_source: Option<usize>,
    pub(crate) region_number: Option<usize>,
    pub(crate) projection_status: Option<(usize, usize)>,
    /// `reason` bits: this refusal's own, or of every refusal an aggregate lists.
    pub(crate) reasons: u8,
    vertices: Option<Py<PyAny>>,
    constraint_rows: Option<Py<PyAny>>,
    projection_failure: Option<Py<PyAny>>,
    repair_outcome: Option<Py<PyAny>>,
    repair_owner: Option<Py<PyAny>>,
    constraint_face: Option<Py<PyAny>>,
    pinned_face: Option<Py<PyAny>>,
    conform_face: Option<Py<PyAny>>,
    band_steps: Option<Py<PyAny>>,
    repair_phase: Option<Py<PyAny>>,
}

fn object<'py, T: IntoPyObjectExt<'py>>(py: Python<'py>, value: T) -> PyResult<Option<Py<PyAny>>> {
    Ok(Some(value.into_bound_py_any(py)?.unbind()))
}

impl Failure {
    pub(crate) fn vertices(&mut self, py: Python<'_>, rows: Vec<usize>) -> PyResult<()> {
        self.vertices = object(py, rows)?;
        Ok(())
    }
    pub(crate) fn constraint_rows(&mut self, py: Python<'_>, rows: Vec<i32>) -> PyResult<()> {
        self.constraint_rows = object(py, rows)?;
        Ok(())
    }
    /// The orbit projection's failure code, its vertices and the offending distance.
    pub(crate) fn projection_failure(
        &mut self,
        py: Python<'_>,
        failure: crate::orbits::Failure,
    ) -> PyResult<()> {
        self.projection_failure = object(py, failure)?;
        Ok(())
    }
    /// An incomplete repair: layers, worst stretch, outcome, junctions and stretch limit,
    /// with the plan that owns the partial result.
    pub(crate) fn repair(
        &mut self,
        py: Python<'_>,
        outcome: (usize, f64, &str, Vec<usize>, f64),
        owner: crate::region::plan::RepairPlan,
    ) -> PyResult<()> {
        self.repair_outcome = object(py, outcome)?;
        self.repair_owner = object(py, Py::new(py, owner)?)?;
        Ok(())
    }
    /// A face the constraints damage: polygon, reference normal and reference area.
    pub(crate) fn constraint_face(&mut self, py: Python<'_>, face: Face) -> PyResult<()> {
        self.constraint_face = object(py, face)?;
        Ok(())
    }
    /// An invalid fixed face: whether it is inside the patch, then its `Face`.
    pub(crate) fn pinned_face(
        &mut self,
        py: Python<'_>,
        face: (bool, Vec<crate::Point>, crate::Point, f64),
    ) -> PyResult<()> {
        self.pinned_face = object(py, face)?;
        Ok(())
    }
    /// A neighboring face damaged by exact mirrored-rim placement: its vertices, then its `Face`.
    pub(crate) fn conform_face(
        &mut self,
        py: Python<'_>,
        face: (Vec<usize>, Vec<crate::Point>, crate::Point, f64),
    ) -> PyResult<()> {
        self.conform_face = object(py, face)?;
        Ok(())
    }
    /// Each attempted band relaxation step with the face that refused it, if any.
    pub(crate) fn band_steps(
        &mut self,
        py: Python<'_>,
        steps: Vec<(f64, Option<Face>)>,
    ) -> PyResult<()> {
        self.band_steps = object(py, steps)?;
        Ok(())
    }
    /// The composed phase a failed repair ran on, with the vertices it excluded.
    pub(crate) fn repair_phase(
        &mut self,
        py: Python<'_>,
        phase: crate::mesh_input::Composition,
        excluded: std::collections::HashSet<usize>,
    ) -> PyResult<()> {
        self.repair_phase = object(py, (phase, excluded))?;
        Ok(())
    }
}

/// The attribute under which an exception instance carries its `Failure`. Only this module
/// reads or writes it; Python reaches the payload through `failure_details`.
const PAYLOAD: &str = "_topopatch_failure";

/// The exception's `Failure`, created on first use.
pub(crate) fn failure<'py>(py: Python<'py>, error: &PyErr) -> PyResult<PyRefMut<'py, Failure>> {
    let value = error.value(py);
    let payload = match value.getattr(PAYLOAD) {
        Ok(existing) => existing.cast_into::<Failure>()?,
        Err(_) => {
            let created = Bound::new(py, Failure::default())?;
            value.setattr(PAYLOAD, &created)?;
            created
        }
    };
    Ok(payload.borrow_mut())
}

/// The reason bits attached by the producer.
pub(crate) fn reasons(py: Python<'_>, error: &PyErr) -> u8 {
    let value = error.value(py);
    value
        .getattr(PAYLOAD)
        .ok()
        .and_then(|payload| payload.cast_into::<Failure>().ok())
        .map_or(0, |payload| payload.borrow().reasons)
}

/// `error` carrying `bits` beside its own reasons, for a refusal that reports others.
pub(crate) fn tagged(py: Python<'_>, error: PyErr, bits: u8) -> PyErr {
    if bits != 0 {
        failure(py, &error).expect("exception attributes").reasons |= bits;
    }
    error
}

/// The details the engine attached to `error`, or `None` for an exception it did not annotate.
#[pyfunction]
pub(crate) fn failure_details(error: &Bound<'_, PyAny>) -> PyResult<Option<Py<Failure>>> {
    let payload = error
        .getattr(PAYLOAD)
        .ok()
        .and_then(|payload| payload.cast_into::<Failure>().ok());
    Ok(payload.map(Bound::unbind))
}

/// The typed exception for a failed queue admission, tagged with that admission's `job_id`.
pub(crate) fn failed_job(py: Python<'_>, id: usize, error: Error) -> PyErr {
    let failure = PyErr::from(error);
    // Setting an attribute on a freshly created exception instance cannot fail.
    failure
        .value(py)
        .setattr("job_id", id)
        .expect("exception attributes");
    failure
}

#[cfg(test)]
#[path = "../../tests/native_errors.rs"]
mod tests;
