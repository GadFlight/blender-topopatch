// SPDX-License-Identifier: CC0-1.0
//! One Polygon request as Python captured it: the polygon outline its selected corners
//! route, its shaped sides and exterior repair, then the request's fill on the prepared
//! phase, whose surface moved with the sides. Python Code Only makes the same decisions in
//! `polygon.shape` and `polygon.rebuild_polygon`.
use super::{RegionContext, fill, polygon::PolygonInput};
use crate::py_errors::PyResult;
use crate::{
    budget::Budget,
    density_inset::{DensityBrowser, Interruption},
    errors::Fault,
    polygon_shape::PolygonShape,
    py_fill::SignalCheck,
    source_constraints::{MapsInput, SourceConstraints},
};
use pyo3::prelude::*;

/// The operator's Polygon request, as `polygon.polygon_request` writes it.
#[derive(FromPyObject)]
#[pyo3(from_item_all)]
pub(crate) struct PolygonRequest {
    /// Angle Regularity and Equal Sides.
    pub angles: f64,
    pub equal: f64,
    pub goal: String,
    /// Whether the mirror maps constrain the polygon.
    pub constrained: bool,
    /// The outline retained from an earlier request on the same source, reused when it
    /// still matches the source and its maps.
    pub outline: Option<Py<PolygonInput>>,
    /// The request's fill (`RegionContext.fill`'s request), planned on the prepared phase.
    pub fill: fill::FillRequest,
}

/// The outline a Polygon request used: the retained one, or one it built.
pub(crate) enum Outline {
    Retained,
    Built(Box<PolygonInput>),
}

/// A Polygon request's outline, shape and fill. `failure` is what ended the stage named
/// by `stage`, which Python raises where it reports that stage. The fill is `filled`,
/// planned on the prepared phase `prepared` with the mirror maps `prepared_maps` bound
/// to it.
#[derive(Default)]
pub(crate) struct Polygoned {
    pub outline: Option<Outline>,
    pub shape: Option<PolygonShape>,
    pub stage: String,
    pub failure: Option<Fault>,
    pub prepared: Option<RegionContext>,
    pub prepared_maps: Option<SourceConstraints>,
    pub filled: Option<fill::Fill>,
}

/// `Polygoned` as Python receives it: its failure an exception, and the prepared phase as
/// its context, mesh, positions and flags.
#[pyclass(name = "Polygoned", frozen, get_all, module = "_analysis")]
pub(crate) struct PolygonResult {
    pub outline: Option<Py<PolygonInput>>,
    pub shape: Option<Py<PolygonShape>>,
    pub stage: String,
    pub failure: Option<Py<PyAny>>,
    pub prepared: Option<Py<PyAny>>,
    pub prepared_maps: Option<Py<SourceConstraints>>,
    pub filled: Option<Py<fill::Filled>>,
}

crate::py_errors::traversed!(PolygonResult: failure, filled);

impl Polygoned {
    /// This request's outcome as Python receives it. `retained` is the outline the
    /// request offered for reuse; `signals` holds the exception that interrupted its
    /// fill's Density walk, when one did.
    pub(crate) fn into_python(
        self,
        py: Python<'_>,
        retained: Option<Py<PolygonInput>>,
        signals: &mut SignalCheck,
    ) -> PyResult<PolygonResult> {
        let outline = match self.outline {
            None => None,
            Some(Outline::Retained) => retained,
            Some(Outline::Built(outline)) => Some(Py::new(py, *outline)?),
        };
        Ok(PolygonResult {
            outline,
            shape: self.shape.map(|shape| Py::new(py, shape)).transpose()?,
            stage: self.stage,
            failure: self
                .failure
                .map(|fault| super::recovery::exception(py, fault)),
            prepared: self
                .prepared
                .map(|phase| -> PyResult<_> {
                    Ok(Py::new(py, super::PyRegionContext(phase))?.into_any())
                })
                .transpose()?,
            prepared_maps: self
                .prepared_maps
                .map(|maps| Py::new(py, maps))
                .transpose()?,
            filled: self
                .filled
                .map(|filled| -> PyResult<_> { Ok(Py::new(py, filled.into_python(py, signals)?)?) })
                .transpose()?,
        })
    }
}

pub(crate) const PREPARING: &str = "preparing and shaping the polygon";

/// A Polygon request: `retained` is the request's retained outline, `maps` the
/// source's mirror maps; its fill takes `material_slots`, `browser` and `interrupted`
/// (`fill::fill`).
#[allow(clippy::too_many_arguments)]
pub(crate) fn polygon(
    ctx: &RegionContext,
    interrupted: &mut Interruption<'_>,
    request: PolygonRequest,
    retained: Option<&PolygonInput>,
    select_mode: crate::region_context::route::SelectMode,
    maps: MapsInput,
    material_slots: Option<&[i32]>,
    browser: Option<&mut DensityBrowser>,
    started: std::time::Instant,
    seconds: Option<f64>,
) -> Result<Polygoned, Fault> {
    if !crate::budget::valid_seconds(seconds) {
        return Err(crate::errors::Error::Invalid("Invalid Polygon request").into());
    }
    let budget = Budget::since(started, seconds);
    let ended = |outline: Option<Outline>, error: Fault| Polygoned {
        outline,
        stage: PREPARING.into(),
        failure: Some(error),
        ..Polygoned::default()
    };
    let source_maps = maps.validated_for(ctx, &budget)?;
    let built =
        match retained.filter(|owner| owner.reusable(ctx, request.constrained, &source_maps)) {
            Some(_) => None,
            None => {
                let maps = if request.constrained {
                    source_maps.clone()
                } else {
                    Default::default()
                };
                match PolygonInput::new(ctx, maps, request.constrained, false, &budget) {
                    Ok(input) => Some(input),
                    Err(problem) => return Ok(ended(None, problem.into())),
                }
            }
        };
    let outline = built
        .as_ref()
        .or(retained)
        .expect("a Polygon request builds an outline unless it reuses one");
    let shaped = match crate::polygon_shape::shape(
        outline,
        request.angles,
        request.equal,
        &request.goal,
        budget.remaining(),
    ) {
        Ok(shaped) => shaped,
        Err(error) => {
            let outline = built.map_or(Outline::Retained, |built| Outline::Built(Box::new(built)));
            return Ok(ended(Some(outline), error));
        }
    };
    let prepared = shaped.prepared_phase(select_mode.vertices, select_mode.edges)?;
    // The mirror maps bound to the prepared phase, as the source's were. Python keeps
    // them for the published fill (`batch_rebuild.polygon_resolution`).
    let phase_maps = SourceConstraints::from_owned(&prepared, source_maps, &budget)?;
    let mut fill_request = request.fill;
    fill_request.prepared = true;
    let filled = fill::fill(
        &prepared,
        interrupted,
        fill_request,
        select_mode,
        MapsInput::of(&phase_maps),
        material_slots,
        browser,
        std::time::Instant::now(),
        budget.remaining(),
    )?;
    Ok(Polygoned {
        outline: Some(built.map_or(Outline::Retained, |built| Outline::Built(Box::new(built)))),
        shape: Some(shaped),
        prepared: Some(prepared),
        prepared_maps: Some(phase_maps),
        filled: Some(filled),
        ..Polygoned::default()
    })
}
