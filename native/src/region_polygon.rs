// SPDX-License-Identifier: CC0-1.0
//! One Polygon request as Python captured it: the polygon outline its selected corners
//! route, its shaped sides and exterior repair, then the request's fill on the prepared
//! phase, guided by the shaped surface. Python Code Only makes the same decisions in
//! `polygon.shape` and `polygon.rebuild_polygon`.
use super::{RegionContext, fill, polygon::PolygonInput};
use crate::{budget::Budget, polygon_shape::PolygonShape, source_constraints::SourceConstraints};
use pyo3::{IntoPyObjectExt, prelude::*};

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

/// A Polygon request's outline, shape and fill. `failure` is the exception that ended the
/// stage named by `stage`, which Python raises where it reports that stage. The fill is
/// `filled`, planned on the prepared phase `prepared` (context, mesh, positions and flags)
/// with the mirror maps `prepared_maps` bound to it.
#[pyclass(frozen, get_all, module = "_analysis")]
#[derive(Default)]
pub(crate) struct Polygoned {
    pub outline: Option<Py<PolygonInput>>,
    pub shape: Option<Py<PolygonShape>>,
    pub stage: String,
    pub failure: Option<Py<PyAny>>,
    pub prepared: Option<Py<PyAny>>,
    pub prepared_maps: Option<Py<SourceConstraints>>,
    pub filled: Option<Py<fill::Filled>>,
}

pub(crate) const PREPARING: &str = "preparing and shaping the polygon";

#[allow(clippy::too_many_arguments)]
pub(crate) fn polygon(
    ctx: &RegionContext,
    py: Python<'_>,
    request: PolygonRequest,
    select_mode: (bool, bool, bool),
    maps: &Bound<'_, PyAny>,
    material_slots: Option<Bound<'_, PyAny>>,
    browser: Option<PyRefMut<'_, crate::density_inset::DensityBrowser>>,
    seconds: Option<f64>,
) -> PyResult<Polygoned> {
    if !crate::budget::valid_seconds(seconds) {
        return Err(crate::errors::Error::Invalid("Invalid Polygon request").into());
    }
    let budget = Budget::start(seconds);
    let ended = |outline: Option<Py<PolygonInput>>, error: PyErr| Polygoned {
        outline,
        stage: PREPARING.into(),
        failure: Some(error.into_value(py).into_any()),
        ..Polygoned::default()
    };
    let source_maps = crate::source_constraints::read_maps(
        py,
        maps,
        &ctx.mesh.topology,
        ctx.flags.hidden_vertices.len(),
        &budget,
    )?;
    let outline = match request
        .outline
        .filter(|owner| owner.get().reusable(ctx, request.constrained, &source_maps))
    {
        Some(owner) => owner,
        None => {
            let maps = if request.constrained {
                source_maps.clone()
            } else {
                Default::default()
            };
            match py.detach(|| PolygonInput::new(ctx, maps, request.constrained, &budget)) {
                Ok(input) => Py::new(py, input)?,
                Err(problem) => return Ok(ended(None, problem.exception(py))),
            }
        }
    };
    let shaped = match crate::polygon_shape::shape(
        outline.get(),
        py,
        request.angles,
        request.equal,
        &request.goal,
        budget.remaining(),
    ) {
        Ok(shaped) => shaped,
        Err(error) => return Ok(ended(Some(outline), error)),
    };
    let prepared = py
        .detach(|| shaped.prepared_phase(select_mode.0, select_mode.1))?
        .into_bound_py_any(py)?;
    let phase = prepared.get_item(0)?;
    let phase = phase.cast::<RegionContext>()?.borrow();
    let context: &RegionContext = &phase;
    // The mirror maps bound to the prepared phase, as the source's were. Python keeps
    // them for the published fill (`batch_rebuild.polygon_resolution`).
    let phase_maps = Py::new(
        py,
        py.detach(|| SourceConstraints::from_owned(context, source_maps, &budget))?,
    )?;
    let mut fill_request = request.fill;
    fill_request.prepared = true;
    fill_request.guide = shaped.guide();
    let filled = fill::fill(
        context,
        py,
        fill_request,
        select_mode,
        phase_maps.bind(py).as_any(),
        material_slots,
        browser,
        budget.remaining(),
    )?;
    drop(phase);
    Ok(Polygoned {
        outline: Some(outline),
        shape: Some(Py::new(py, shaped)?),
        prepared: Some(prepared.unbind()),
        prepared_maps: Some(phase_maps),
        filled: Some(Py::new(py, filled)?),
        ..Polygoned::default()
    })
}
