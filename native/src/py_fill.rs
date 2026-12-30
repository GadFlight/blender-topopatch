// SPDX-License-Identifier: CC0-1.0
//! Python's view of the fill records: Density measurements and requests, the Density
//! walk's browser and interruption check, and the finished disk and band records.
use crate::band_recovery::{BandChoices, BandFill};
use crate::density_inset::{
    DensityBrowser, DensityRecovery, DensityRequest, FaceCounts, FaceSizes, Halt, PhysicalFit,
    SizeChange, WalkRequest,
};
use crate::fill_options::{Coarseness, Level, Loops};
use crate::recovery_disk::{FitStatus, Record};
use crate::region_context::finished::PySurfaceFit;
use crate::region_context::untangle::Reach;
use crate::work_queue::PyExpanded;
use pyo3::{IntoPyObjectExt, exceptions::PyValueError, prelude::*};
use std::collections::BTreeMap;

/// The repair of crossing source faces a request permits (`batch_rebuild.Repair.reach`).
pub(crate) fn repair(value: &Bound<'_, PyAny>) -> PyResult<Option<Reach>> {
    match value.extract::<Option<&str>>()? {
        None => Ok(None),
        Some("INSIDE") => Ok(Some(Reach::Inside)),
        Some("AROUND") => Ok(Some(Reach::Around)),
        Some(_) => Err(PyValueError::new_err("Invalid repair")),
    }
}

/// How Python names Simple Fill's level (`fill_settings.Simple.SIMPLE`).
const SIMPLE: &str = "SIMPLE";

/// A fill's level as Python reads it: `SIMPLE`, or its spacing.
pub(crate) fn level_object(py: Python<'_>, level: Level) -> pyo3::PyResult<Bound<'_, PyAny>> {
    match level {
        Level::Simple => SIMPLE.into_bound_py_any(py),
        Level::Spacing(spacing) => spacing.into_bound_py_any(py),
    }
}

/// The Density walk's interval state, held by Python between steps.
#[pyclass(name = "DensityBrowser")]
#[derive(Default)]
pub(crate) struct PyDensityBrowser(pub DensityBrowser);

#[pymethods]
impl PyDensityBrowser {
    #[new]
    fn new() -> Self {
        Self::default()
    }
}

/// The attribute records Python passes in, read by name as the plain records' fields.
mod input {
    use crate::density_inset::{Direction, Scan};
    use pyo3::{exceptions::PyValueError, prelude::*};

    fn direction(value: &Bound<'_, PyAny>) -> PyResult<Direction> {
        match value.extract::<&str>()? {
            "LOOSER" => Ok(Direction::Looser),
            "DENSER" => Ok(Direction::Denser),
            _ => Err(PyValueError::new_err("Invalid density direction")),
        }
    }

    fn scan(value: &Bound<'_, PyAny>) -> PyResult<Scan> {
        match value.extract::<&str>()? {
            "EXACT" => Ok(Scan::Exact),
            _ => direction(value).map(Scan::Step),
        }
    }

    #[derive(FromPyObject)]
    pub(super) struct FaceSizes {
        pub median: f64,
        pub tail: f64,
    }

    #[derive(FromPyObject)]
    pub(super) struct SizeChange {
        pub before: FaceSizes,
        pub after: FaceSizes,
    }

    #[derive(FromPyObject)]
    pub(super) struct FaceCounts {
        pub original: usize,
        pub made: usize,
    }

    #[derive(FromPyObject)]
    pub(super) struct DensityRequest {
        pub factor: f64,
        #[pyo3(from_py_with = scan)]
        pub scan: Scan,
    }

    #[derive(FromPyObject)]
    pub(super) struct WalkRequest {
        pub station: f64,
        #[pyo3(from_py_with = direction)]
        pub direction: Direction,
        pub known: Option<f64>,
    }

    #[derive(FromPyObject)]
    pub(super) struct DensityRecovery {
        pub original: i64,
        pub offset: i64,
    }
}

fn face_sizes(input::FaceSizes { median, tail }: input::FaceSizes) -> FaceSizes {
    FaceSizes { median, tail }
}

fn size_change(input::SizeChange { before, after }: input::SizeChange) -> SizeChange {
    SizeChange {
        before: face_sizes(before),
        after: face_sizes(after),
    }
}

/// A loop count field: `fill_settings.AUTOMATIC` or a count.
pub(crate) fn loops(value: &Bound<'_, PyAny>) -> pyo3::PyResult<Loops> {
    match value.extract::<&str>() {
        Ok("AUTOMATIC") => Ok(Loops::Automatic),
        Ok(_) => Err(PyValueError::new_err("Invalid loop count")),
        Err(_) => value.extract().map(Loops::Count),
    }
}

/// A coarseness field: `Simple.SIMPLE`, a spacing, or `Automatic` with its coarsest spacing.
pub(crate) fn coarseness(value: &Bound<'_, PyAny>) -> pyo3::PyResult<Coarseness> {
    if let Ok(coarsest) = value.getattr("coarsest") {
        return Ok(Coarseness::Automatic {
            coarsest: coarsest.extract()?,
        });
    }
    if let Ok(name) = value.extract::<&str>() {
        return match name {
            SIMPLE => Ok(Coarseness::Level(Level::Simple)),
            _ => Err(PyValueError::new_err("Invalid coarseness")),
        };
    }
    match value.extract::<usize>()? {
        0 => Err(PyValueError::new_err("Invalid coarseness")),
        spacing => Ok(Coarseness::Level(Level::Spacing(spacing))),
    }
}

/// A Density request field, or `None`.
pub(crate) fn density_request(value: &Bound<'_, PyAny>) -> pyo3::PyResult<Option<DensityRequest>> {
    Ok(value
        .extract::<Option<input::DensityRequest>>()?
        .map(|input::DensityRequest { factor, scan }| DensityRequest { factor, scan }))
}

/// A Denser or Looser step field, or `None`.
pub(crate) fn walk_request(value: &Bound<'_, PyAny>) -> pyo3::PyResult<Option<WalkRequest>> {
    Ok(value.extract::<Option<input::WalkRequest>>()?.map(
        |input::WalkRequest {
             station,
             direction,
             known,
         }| WalkRequest {
            station,
            direction,
            known,
        },
    ))
}

/// A recorded Density recovery field, or `None`.
pub(crate) fn density_recovery(
    value: &Bound<'_, PyAny>,
) -> pyo3::PyResult<Option<DensityRecovery>> {
    Ok(value
        .extract::<Option<input::DensityRecovery>>()?
        .map(|input::DensityRecovery { original, offset }| DensityRecovery { original, offset }))
}

/// Each fill's face counts.
pub(crate) fn face_counts(value: &Bound<'_, PyAny>) -> pyo3::PyResult<Vec<FaceCounts>> {
    Ok(value
        .extract::<Vec<input::FaceCounts>>()?
        .into_iter()
        .map(|input::FaceCounts { original, made }| FaceCounts { original, made })
        .collect())
}

/// Each fill's face sizes before and after.
pub(crate) fn size_changes(value: &Bound<'_, PyAny>) -> pyo3::PyResult<Vec<SizeChange>> {
    Ok(value
        .extract::<Vec<input::SizeChange>>()?
        .into_iter()
        .map(size_change)
        .collect())
}
/// The binding's interruption check: Python's signal handlers, run where a Density walk
/// checks, keeping the exception one raised so the binding raises that same exception.
#[derive(Default)]
pub(crate) struct SignalCheck {
    pub(crate) raised: Option<PyErr>,
}

impl SignalCheck {
    pub(crate) fn interrupted(&mut self) -> bool {
        match Python::attach(|py| py.check_signals()) {
            Ok(()) => false,
            Err(error) => {
                self.raised = Some(error);
                true
            }
        }
    }

    /// The exception that interrupted the walk.
    fn take(&mut self) -> PyErr {
        self.raised
            .take()
            .expect("an interrupted walk kept the exception that interrupted it")
    }

    /// The exception Python receives for `halt`: its failure, or the exception that
    /// interrupted the walk.
    pub(crate) fn error(&mut self, halt: Halt) -> PyErr {
        match halt {
            Halt::Failed(fault) => crate::py_errors::exception(fault),
            Halt::Interrupted => self.take(),
        }
    }

    /// `error` as Python's exception object.
    pub(crate) fn exception(&mut self, py: Python<'_>, halt: Halt) -> Py<PyAny> {
        self.error(halt).into_value(py).into_any()
    }
}

/// `FaceSizes` as Python reads it.
#[pyclass(name = "FaceSizes", frozen, skip_from_py_object, module = "_analysis")]
#[derive(Clone, Copy)]
pub(crate) struct PyFaceSizes(pub FaceSizes);

impl From<FaceSizes> for PyFaceSizes {
    fn from(value: FaceSizes) -> Self {
        Self(value)
    }
}

#[pymethods]
impl PyFaceSizes {
    #[getter]
    fn median(&self) -> f64 {
        self.0.median
    }
    #[getter]
    fn tail(&self) -> f64 {
        self.0.tail
    }
}

/// `SizeChange` as Python reads it.
#[pyclass(name = "SizeChange", frozen, skip_from_py_object, module = "_analysis")]
#[derive(Clone, Copy)]
pub(crate) struct PySizeChange(pub SizeChange);

impl From<SizeChange> for PySizeChange {
    fn from(value: SizeChange) -> Self {
        Self(value)
    }
}

#[pymethods]
impl PySizeChange {
    #[getter]
    fn before(&self) -> PyFaceSizes {
        self.0.before.into()
    }
    #[getter]
    fn after(&self) -> PyFaceSizes {
        self.0.after.into()
    }
}

/// `FaceCounts` as Python reads it.
#[pyclass(name = "FaceCounts", frozen, skip_from_py_object, module = "_analysis")]
#[derive(Clone, Copy)]
pub(crate) struct PyFaceCounts(pub FaceCounts);

impl From<FaceCounts> for PyFaceCounts {
    fn from(value: FaceCounts) -> Self {
        Self(value)
    }
}

#[pymethods]
impl PyFaceCounts {
    #[getter]
    fn original(&self) -> usize {
        self.0.original
    }
    #[getter]
    fn made(&self) -> usize {
        self.0.made
    }
}

/// `PhysicalFit` as Python reads it.
#[pyclass(
    name = "PhysicalFit",
    frozen,
    eq,
    skip_from_py_object,
    module = "_analysis"
)]
#[derive(Clone, Copy, PartialEq)]
pub(crate) struct PyPhysicalFit(pub PhysicalFit);

impl From<PhysicalFit> for PyPhysicalFit {
    fn from(value: PhysicalFit) -> Self {
        Self(value)
    }
}

#[pymethods]
impl PyPhysicalFit {
    #[getter]
    fn ratio(&self) -> f64 {
        self.0.ratio
    }
    #[getter]
    fn error(&self) -> f64 {
        self.0.error
    }
}

/// `FitStatus` as Python reads it.
#[pyclass(name = "FitStatus", frozen, skip_from_py_object, module = "_analysis")]
#[derive(Clone)]
pub(crate) struct PyFitStatus(pub FitStatus);

impl From<FitStatus> for PyFitStatus {
    fn from(value: FitStatus) -> Self {
        Self(value)
    }
}

#[pymethods]
impl PyFitStatus {
    #[getter]
    fn surface(&self) -> PySurfaceFit {
        self.0.surface.into()
    }
    #[getter]
    fn level<'py>(&self, py: Python<'py>) -> pyo3::PyResult<Option<Bound<'py, PyAny>>> {
        self.0
            .level
            .map(|level| level_object(py, level))
            .transpose()
    }
    #[getter]
    fn limited(&self) -> bool {
        self.0.limited
    }
    #[getter]
    fn loops(&self) -> Option<usize> {
        self.0.loops
    }
}

/// `Record` as Python reads it.
#[pyclass(name = "Record", skip_from_py_object, module = "_analysis")]
#[derive(Clone)]
pub(crate) struct PyRecord(pub Record);

impl From<Record> for PyRecord {
    fn from(value: Record) -> Self {
        Self(value)
    }
}

#[pymethods]
impl PyRecord {
    #[getter]
    fn ring(&self) -> Vec<usize> {
        self.0.ring.clone()
    }
    #[getter]
    fn faces(&self) -> Vec<usize> {
        self.0.faces.clone()
    }
    #[getter]
    fn edges(&self) -> Vec<usize> {
        self.0.edges.clone()
    }
    #[getter]
    fn vertices(&self) -> Vec<usize> {
        self.0.vertices.clone()
    }
    #[getter]
    fn counts(&self) -> BTreeMap<usize, usize> {
        self.0.counts.clone()
    }
    #[getter]
    fn layout(&self) -> PyExpanded {
        self.0.layout.clone().into()
    }
    #[getter]
    fn selected(&self) -> bool {
        self.0.selected
    }
}

/// `BandChoices` as Python reads it.
#[pyclass(
    name = "BandChoices",
    frozen,
    skip_from_py_object,
    module = "_analysis"
)]
#[derive(Clone)]
pub(crate) struct PyBandChoices(pub BandChoices);

impl From<BandChoices> for PyBandChoices {
    fn from(value: BandChoices) -> Self {
        Self(value)
    }
}

#[pymethods]
impl PyBandChoices {
    #[getter]
    fn rows(&self) -> Option<usize> {
        self.0.rows
    }
    #[getter]
    fn slots(&self) -> Option<Vec<i32>> {
        self.0.slots.clone()
    }
    #[getter]
    fn spacing(&self) -> usize {
        self.0.spacing
    }
}

/// `BandFill` as Python reads it.
#[pyclass(name = "BandFill", frozen, module = "_analysis")]

pub(crate) struct PyBandFill(pub BandFill);

impl From<BandFill> for PyBandFill {
    fn from(value: BandFill) -> Self {
        Self(value)
    }
}

#[pymethods]
impl PyBandFill {
    #[getter]
    fn composition(&self) -> crate::mesh_input::PyComposition {
        self.0.composition.share().into()
    }
    #[getter]
    fn moved(&self) -> Vec<crate::py_base::PyPosition> {
        crate::py_base::to_python(&self.0.moved)
    }
    #[getter]
    fn records(&self) -> Vec<PyRecord> {
        self.0.records.iter().cloned().map(PyRecord).collect()
    }
    #[getter]
    fn sizes(&self) -> Option<PySizeChange> {
        self.0.sizes.map(PySizeChange)
    }
    #[getter]
    fn limited(&self) -> bool {
        self.0.limited
    }
    #[getter]
    fn choices(&self) -> PyBandChoices {
        self.0.choices.clone().into()
    }
    #[getter]
    fn surface(&self) -> PySurfaceFit {
        self.0.surface.into()
    }
}
