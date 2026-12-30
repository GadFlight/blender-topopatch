// SPDX-License-Identifier: CC0-1.0
//! The Python exceptions engine failures are raised as, and the `Failure` details they carry.
use crate::errors::{BandStep, Details, Error, Fault, FaultKind, PinnedFace, ProjectionMisses};
use pyo3::IntoPyObjectExt;
use pyo3::exceptions::{PyTimeoutError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::PyString;

pyo3::create_exception!(_analysis, SolveError, PyValueError);
// An invariant failure of the engine itself (a cancelled or disconnected queue, a worker
// panic, a correspondence mismatch escaping its handler). A `ValueError` so that the
// operators' existing ladder reports it as an internal error instead of a traceback; not a
// `SolveError`, which consumers may treat as one candidate's numerical failure.
pyo3::create_exception!(_analysis, EngineError, PyValueError);
pyo3::create_exception!(_analysis, ReflectionError, PyValueError);

/// An exception on its way to Python. Binding code returns it so that `?` raises engine
/// faults as well as Python errors; PyO3 converts it to the exception it holds.
pub struct Raise(PyErr);

/// The result of binding code: [`Raise`] in place of PyO3's `PyErr`, so engine faults
/// propagate with `?`. Binding modules import it over `pyo3::prelude::PyResult`.
pub type PyResult<T> = Result<T, Raise>;

impl From<PyErr> for Raise {
    fn from(error: PyErr) -> Self {
        Self(error)
    }
}

impl From<Raise> for PyErr {
    fn from(raise: Raise) -> Self {
        raise.0
    }
}

impl From<Error> for Raise {
    fn from(error: Error) -> Self {
        Fault::from(error).into()
    }
}

impl From<crate::region_context::Problem> for Raise {
    fn from(problem: crate::region_context::Problem) -> Self {
        Fault::from(problem).into()
    }
}

impl From<Fault> for Raise {
    fn from(fault: Fault) -> Self {
        let Fault {
            kind,
            message,
            details,
        } = fault;
        let error = match kind {
            FaultKind::Solve => SolveError::new_err(message.into_owned()),
            FaultKind::Invalid => PyValueError::new_err(message.into_owned()),
            FaultKind::Timeout => PyTimeoutError::new_err(message.into_owned()),
            FaultKind::Engine => EngineError::new_err(message.into_owned()),
            FaultKind::Reflection => ReflectionError::new_err(message.into_owned()),
        };
        let Some(details) = details else {
            return Self(error);
        };
        Python::attach(|py| {
            let attached = Failure::read(py, *details)
                .and_then(|failure| Bound::new(py, failure))
                .and_then(|failure| error.value(py).setattr(PAYLOAD, failure));
            Self(match attached {
                Ok(()) => error,
                Err(failed) => failed,
            })
        })
    }
}

/// Show Python's garbage collector the objects a result holds. An exception raised from a
/// result refers back to it: its traceback keeps the frames whose locals hold the result.
/// Without this the collector cannot follow that loop, and neither is ever freed.
macro_rules! traversed {
    ($class:ty: $($field:ident),+) => {
        #[pyo3::pymethods]
        impl $class {
            fn __traverse__(
                &self,
                visit: pyo3::PyVisit<'_>,
            ) -> Result<(), pyo3::PyTraverseError> {
                $(visit.call(&self.$field)?;)+
                Ok(())
            }
        }
    };
}
pub(crate) use traversed;

/// `fault` as the Python exception it raises.
pub fn exception(fault: impl Into<Raise>) -> PyErr {
    fault.into().0
}

/// An incomplete repair (Python's `RepairFailure`): how its growth ended, the stretch
/// limit it grew against, and the plan that owns the partial result. Carried by
/// `Details::repair`.
pub(crate) struct IncompleteRepair {
    pub(crate) growth: crate::region::plan::Growth,
    pub(crate) limit: f64,
    pub(crate) owner: crate::region::plan::RepairPlan,
}

impl IncompleteRepair {
    /// Attach this repair to `details`.
    pub(crate) fn attach(self, details: &mut Details) {
        details.repair = Some(Box::new(self));
    }
}

/// How many projected points missed the source surface and how many landed outside it.
#[pyclass(
    name = "ProjectionMisses",
    frozen,
    get_all,
    skip_from_py_object,
    module = "_analysis"
)]
#[derive(Clone, Copy)]
pub struct PyProjectionMisses {
    missed: usize,
    outside: usize,
}

impl From<ProjectionMisses> for PyProjectionMisses {
    fn from(ProjectionMisses { missed, outside }: ProjectionMisses) -> Self {
        Self { missed, outside }
    }
}

/// An invalid fixed face: whether it is inside the patch and why its check fails.
#[pyclass(
    name = "PinnedFace",
    frozen,
    get_all,
    skip_from_py_object,
    module = "_analysis"
)]
#[derive(Clone)]
pub struct PyPinnedFace {
    inside: bool,
    reason: String,
}

impl From<PinnedFace> for PyPinnedFace {
    fn from(PinnedFace { inside, reason }: PinnedFace) -> Self {
        Self { inside, reason }
    }
}

/// One attempted band relaxation step: its fraction of the full step and the reason of the
/// face that refused it, `None` when the relaxed band folds.
#[pyclass(
    name = "BandStep",
    frozen,
    get_all,
    skip_from_py_object,
    module = "_analysis"
)]
#[derive(Clone)]
pub struct PyBandStep {
    fraction: f64,
    refusal: Option<String>,
}

impl From<BandStep> for PyBandStep {
    fn from(BandStep { fraction, refusal }: BandStep) -> Self {
        Self { fraction, refusal }
    }
}

/// Why an orbit projection failed, as Python names it (`symmetry.ProjectionKind`).
#[derive(Clone, Copy)]
pub struct OrbitFailureKind(crate::orbits::FailureKind);

impl<'py> IntoPyObject<'py> for OrbitFailureKind {
    type Target = PyString;
    type Output = Bound<'py, PyString>;
    type Error = std::convert::Infallible;

    fn into_pyobject(self, py: Python<'py>) -> Result<Self::Output, Self::Error> {
        Ok(PyString::intern(py, self.0.name()))
    }
}

/// A failed orbit projection: why, the orbit's rows and the measured distance behind it.
#[pyclass(
    name = "Failure",
    frozen,
    get_all,
    skip_from_py_object,
    module = "_analysis"
)]
#[derive(Clone)]
pub struct OrbitFailure {
    kind: OrbitFailureKind,
    rows: Vec<usize>,
    distance: f64,
}

impl From<crate::orbits::Failure> for OrbitFailure {
    fn from(
        crate::orbits::Failure {
            kind,
            rows,
            distance,
        }: crate::orbits::Failure,
    ) -> Self {
        Self {
            kind: OrbitFailureKind(kind),
            rows,
            distance,
        }
    }
}

/// An incomplete repair: how its growth ended, the stretch limit it grew against, and the
/// plan that owns the partial result.
#[pyclass(frozen, get_all, module = "_analysis")]
pub(crate) struct RepairFailure {
    pub(crate) layers: usize,
    pub(crate) worst: f64,
    pub(crate) kind: &'static str,
    pub(crate) junctions: Vec<usize>,
    pub(crate) limit: f64,
    pub(crate) owner: Py<crate::region::plan::RepairPlan>,
}

/// What the engine knows about a failure beyond its message, carried by the exception.
///
/// Built only from `Details` (`Failure::read`), so the shapes of its structured values are
/// fixed here, in one place, and `analysis_engine.NativeFailureDetails` can declare them
/// without validating them.
#[pyclass(module = "_analysis", get_all)]
pub struct Failure {
    symmetry: bool,
    symmetry_mismatch: bool,
    projection_started: bool,
    path_fit: bool,
    spline_fit: bool,
    conformed: usize,
    source_reflection_vertex: Option<usize>,
    region_number: Option<usize>,
    projection_status: Option<PyProjectionMisses>,
    /// `reason` bits: this refusal's own, or of every refusal an aggregate lists.
    reasons: u8,
    diagnostic: Option<String>,
    vertices: Option<Py<PyAny>>,
    constraint_rows: Option<Py<PyAny>>,
    projection_failure: Option<OrbitFailure>,
    repair: Option<Py<RepairFailure>>,
    constraint_face: Option<String>,
    pinned_face: Option<PyPinnedFace>,
    band_steps: Option<Vec<PyBandStep>>,
}

impl Failure {
    /// `details` as Python reads them: lists for vertex rows, objects for the repair.
    fn read(py: Python<'_>, details: Details) -> pyo3::PyResult<Self> {
        let Details {
            symmetry,
            symmetry_mismatch,
            projection_started,
            path_fit,
            spline_fit,
            conformed,
            source_reflection_vertex,
            region_number,
            projection_status,
            reasons,
            diagnostic,
            vertices,
            constraint_rows,
            projection_failure,
            repair,
            constraint_face,
            pinned_face,
            band_steps,
        } = details;
        let repair = repair
            .map(|repair| {
                let IncompleteRepair {
                    growth,
                    limit,
                    owner,
                } = *repair
                    .downcast::<IncompleteRepair>()
                    .expect("Details::repair holds an IncompleteRepair");
                Py::new(
                    py,
                    RepairFailure {
                        layers: growth.layers,
                        worst: growth.worst,
                        kind: growth.outcome.name(),
                        junctions: growth.junctions,
                        limit,
                        owner: Py::new(py, owner)?,
                    },
                )
            })
            .transpose()?;
        Ok(Self {
            symmetry,
            symmetry_mismatch,
            projection_started,
            path_fit,
            spline_fit,
            conformed,
            source_reflection_vertex,
            region_number,
            projection_status: projection_status.map(Into::into),
            reasons,
            diagnostic,
            vertices: vertices.map(|rows| rows.into_py_any(py)).transpose()?,
            constraint_rows: constraint_rows
                .map(|rows| rows.into_py_any(py))
                .transpose()?,
            projection_failure: projection_failure.map(Into::into),
            repair,
            constraint_face,
            pinned_face: pinned_face.map(Into::into),
            band_steps: band_steps.map(|steps| steps.into_iter().map(Into::into).collect()),
        })
    }
}

/// The attribute under which an exception instance carries its `Failure`. Only this module
/// reads or writes it; Python reaches the payload through `failure_details`.
const PAYLOAD: &str = "_topopatch_failure";

/// The details the engine attached to `error`, or `None` for an exception it did not annotate.
#[pyfunction]
pub fn failure_details(error: &Bound<'_, PyAny>) -> PyResult<Option<Py<Failure>>> {
    let payload = error
        .getattr(PAYLOAD)
        .ok()
        .and_then(|payload| payload.cast_into::<Failure>().ok());
    Ok(payload.map(Bound::unbind))
}
