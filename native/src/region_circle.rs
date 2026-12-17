// SPDX-License-Identifier: CC0-1.0
//! One Circle request as Python captured it: the circle patch the selection resolves to,
//! then its coordinate shape, its Concentric replacement, or its Smooth preparation
//! followed by the request's fill. Python Code Only makes the same decisions in
//! `exact_patch.selected_patch`, `batch_circle_shape.plan`, `batch_circle_replace.plan`
//! and `circle_operator.adaptive_circle`.
use super::{Problem, RegionContext, fill, finished, images, paths, route, selection};
use crate::{
    budget::Budget,
    circle_coordinates::CircleCoordinates,
    circle_finish::CircleFinished,
    circle_patch::CirclePatch,
    errors::{Error, SolveError},
    source_constraints::SourceConstraints,
};
use pyo3::{IntoPyObjectExt, prelude::*};

/// The operator's Circle request, as `exact_patch.circle_request` writes it.
#[derive(FromPyObject)]
#[pyo3(from_item_all)]
pub(crate) struct CircleRequest {
    /// SMOOTH, CIRCULARIZE, a replaced interior (CONCENTRIC, CONCENTRIC_GRID or GRID) or
    /// FILL.
    pub interior: String,
    pub goal: String,
    /// Whether the mirror maps constrain the circle.
    pub constrained: bool,
    /// Match mirrored selections by their borders (a replaced interior).
    pub replacement: bool,
    pub relax: bool,
    pub layers: usize,
    pub tangent: bool,
    pub exact: bool,
    pub allow_tris: bool,
    /// The fill of a FILL request (`RegionContext.fill`'s request), planned on the
    /// prepared circle.
    pub fill: Option<fill::FillRequest>,
    /// What the operator asks of a replaced interior it publishes (`batch_rebuild.Finishing`);
    /// a FILL request carries it in its fill.
    pub finish: Option<finished::FinishRequest>,
}

/// A Circle request's patch and the outcome of its stage. `failure` is the exception that
/// ended the stage named by `stage`, which Python raises where it reports that stage. A
/// FILL request's fill is `filled`, planned on the prepared phase `prepared` (context,
/// mesh, positions and flags) after `coordinates` prepared the circle. A replaced interior
/// is `finished`, and `finish` is its finishing stage when the request asked for one.
#[pyclass(frozen, get_all, module = "_analysis")]
#[derive(Default)]
pub(crate) struct Circled {
    pub patch: Option<Py<CirclePatch>>,
    pub stage: String,
    pub failure: Option<Py<PyAny>>,
    pub coordinates: Option<Py<CircleCoordinates>>,
    pub finished: Option<Py<CircleFinished>>,
    pub finish: Option<Py<finished::Finish>>,
    pub prepared: Option<Py<PyAny>>,
    /// The mirror maps bound to `prepared`.
    pub prepared_maps: Option<Py<SourceConstraints>>,
    pub filled: Option<Py<fill::Filled>>,
}

pub(crate) const SELECTING: &str = "finding selected patches";
pub(crate) const ROUTING: &str = "routing the circle boundary";
pub(crate) const MATCHING: &str = "matching mirrored regions";
pub(crate) const MEASURING: &str = "preparing the selected circle patch";
pub(crate) const SHAPING: &str = "shaping the circle";
pub(crate) const REPLACING: &str = "finishing the circle";
pub(crate) const CHECKING: &str = "checking the prepared circle";

fn ended(py: Python<'_>, patch: Option<Py<CirclePatch>>, stage: &str, error: PyErr) -> Circled {
    Circled {
        patch,
        stage: stage.into(),
        failure: Some(error.into_value(py).into_any()),
        ..Circled::default()
    }
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn circle(
    ctx: &RegionContext,
    py: Python<'_>,
    request: CircleRequest,
    select_mode: (bool, bool, bool),
    maps: &Bound<'_, PyAny>,
    material_slots: Option<Bound<'_, PyAny>>,
    browser: Option<PyRefMut<'_, crate::density_inset::DensityBrowser>>,
    seconds: Option<f64>,
) -> PyResult<Circled> {
    let interior = request.interior.as_str();
    if !crate::budget::valid_seconds(seconds)
        || !matches!(
            interior,
            "SMOOTH" | "CIRCULARIZE" | "CONCENTRIC" | "CONCENTRIC_GRID" | "GRID" | "FILL"
        )
        || request.fill.is_some() != (interior == "FILL")
    {
        return Err(Error::Invalid("Invalid TopoCircle request").into());
    }
    let budget = Budget::start(seconds);
    let patch = match resolve(ctx, py, &request, maps, &budget) {
        Ok(patch) => Py::new(py, patch)?,
        Err((stage, error)) => return Ok(ended(py, None, stage, error)),
    };
    let owned = patch.get();
    let (center, area) = (owned.center, owned.area);
    let shape = |smooth: bool, relax: bool, layers: usize, tangent: bool, exact: bool| {
        crate::circle_coordinates::plan(
            ctx,
            py,
            owned,
            &request.goal,
            smooth,
            maps,
            request.constrained,
            center,
            area,
            relax,
            layers,
            tangent,
            budget.remaining(),
            exact,
        )
    };
    match interior {
        "SMOOTH" | "CIRCULARIZE" => {
            match shape(
                interior == "SMOOTH",
                request.relax,
                request.layers,
                request.tangent,
                request.exact,
            ) {
                Ok(coordinates) => Ok(Circled {
                    coordinates: Some(Py::new(py, coordinates)?),
                    patch: Some(patch),
                    ..Circled::default()
                }),
                Err(error) => {
                    let error = footprint(ctx, py, &request, owned, maps, error, &budget)?;
                    Ok(ended(py, Some(patch), SHAPING, error))
                }
            }
        }
        "CONCENTRIC" | "CONCENTRIC_GRID" | "GRID" => match crate::circle_replace::plan(
            ctx,
            py,
            owned,
            interior,
            &request.goal,
            maps,
            request.constrained,
            request.layers,
            request.relax,
            request.allow_tris,
            center,
            area,
            budget.remaining(),
        ) {
            Ok(replaced) => {
                let finish = match &request.finish {
                    Some(asked) => match py.detach(|| replaced.finish(ctx, asked, &budget)) {
                        Ok(finish) => Some(Py::new(py, finish)?),
                        Err(problem) => {
                            return Ok(ended(py, Some(patch), REPLACING, problem.exception(py)));
                        }
                    },
                    None => None,
                };
                Ok(Circled {
                    finished: Some(Py::new(py, replaced)?),
                    finish,
                    patch: Some(patch),
                    ..Circled::default()
                })
            }
            Err(error) => Ok(ended(py, Some(patch), REPLACING, error)),
        },
        _ => {
            // Smooth Circle prepares the boundary and interior; the fill then sees that
            // completed surface as its source, without a second exact-area constraint.
            let coordinates = match shape(true, false, 0, request.goal != "FLAT", false) {
                Ok(coordinates) => coordinates,
                Err(error) => return Ok(ended(py, Some(patch), SHAPING, error)),
            };
            match py.detach(|| coordinates.preserves_area(&budget)) {
                Ok(true) => {}
                Ok(false) => {
                    let error = SolveError::new_err(
                        "The prepared circle does not preserve the requested area.",
                    );
                    return Ok(ended(py, Some(patch), CHECKING, error));
                }
                Err(error) => return Ok(ended(py, Some(patch), CHECKING, error.into())),
            }
            let prepared = py
                .detach(|| coordinates.prepared_phase(select_mode.0, select_mode.1))?
                .into_bound_py_any(py)?;
            let phase = prepared.get_item(0)?;
            let phase = phase.cast::<RegionContext>()?.borrow();
            // The mirror maps bound to the prepared phase, as the source's were. Python
            // keeps them for the published fill (`batch_rebuild.circle_resolution`).
            let owned = crate::source_constraints::read_maps(
                py,
                maps,
                &ctx.mesh.topology,
                ctx.flags.hidden_vertices.len(),
                &budget,
            )?;
            let context: &RegionContext = &phase;
            let phase_maps = Py::new(
                py,
                py.detach(|| SourceConstraints::from_owned(context, owned, &budget))?,
            )?;
            let mut fill_request = request.fill.expect("a FILL request carries its fill");
            fill_request.prepared = true;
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
            Ok(Circled {
                patch: Some(patch),
                coordinates: Some(Py::new(py, coordinates)?),
                prepared: Some(prepared.unbind()),
                prepared_maps: Some(phase_maps),
                filled: Some(Py::new(py, filled)?),
                ..Circled::default()
            })
        }
    }
}

/// The circle patch the selection resolves to (`exact_patch.selected_patch`): the
/// selected regions, else, with no visible face selected, the selected outline routed
/// through existing edges; mirrored components must be complete images of the first.
fn resolve(
    ctx: &RegionContext,
    py: Python<'_>,
    request: &CircleRequest,
    maps: &Bound<'_, PyAny>,
    budget: &Budget,
) -> Result<CirclePatch, (&'static str, PyErr)> {
    let selected = py.detach(|| selection::selected(ctx, false, false, true, budget));
    let regions = match selected {
        Ok(regions) => regions,
        Err(problem) if route::refusal(&problem) && !visible_faces(ctx) => {
            match py.detach(|| paths::circles(ctx, budget)) {
                Ok(regions) => regions,
                Err(problem) => return Err((ROUTING, problem.exception(py))),
            }
        }
        Err(problem) => return Err((SELECTING, problem.exception(py))),
    };
    let Some((ring, faces)) = regions.first().cloned() else {
        return Err((
            ROUTING,
            Problem::message("Select a filled surface patch or its closed boundary.").exception(py),
        ));
    };
    if regions.len() > 1 {
        let maps = crate::source_constraints::read_maps(
            py,
            maps,
            &ctx.mesh.topology,
            ctx.flags.hidden_vertices.len(),
            budget,
        )
        .map_err(|error| (MATCHING, error))?;
        let matched = if maps.is_empty() {
            Err(images::separate_patches(&regions))
        } else {
            py.detach(|| {
                if request.replacement {
                    images::replacement(ctx, regions, &maps, budget)
                } else {
                    images::resolve(ctx, regions, &maps, budget)
                }
            })
            .map(drop)
        };
        matched.map_err(|problem| (MATCHING, problem.exception(py)))?;
    }
    measure(ctx, py, ring, faces, budget)
}

fn visible_faces(ctx: &RegionContext) -> bool {
    ctx.flags
        .selected_faces
        .iter()
        .zip(ctx.flags.hidden_faces.iter())
        .any(|(&selected, &hidden)| selected != 0 && hidden == 0)
}

fn measure(
    ctx: &RegionContext,
    py: Python<'_>,
    ring: Vec<usize>,
    faces: Vec<usize>,
    budget: &Budget,
) -> Result<CirclePatch, (&'static str, PyErr)> {
    py.detach(|| crate::circle_patch::prepare(&ctx.mesh, ring, faces, budget))
        .map_err(|error| (MEASURING, error.into()))
}

/// A coordinate Circle whose mirrored positions conflict (`circle_operator.reshape_circle`):
/// when the patch's own mirrored footprint is what disagrees, that refusal replaces the
/// conflict. A time limit or another refusal of the footprint keeps the conflict.
#[allow(clippy::too_many_arguments)]
fn footprint(
    ctx: &RegionContext,
    py: Python<'_>,
    request: &CircleRequest,
    patch: &CirclePatch,
    maps: &Bound<'_, PyAny>,
    error: PyErr,
    budget: &Budget,
) -> PyResult<PyErr> {
    let value = error.value(py);
    let mismatch = !value.is_instance_of::<crate::errors::ReflectionError>()
        && match crate::errors::failure_details(value.as_any())? {
            Some(details) => details.bind(py).borrow().mirrored_disagreement(py)?,
            None => false,
        };
    if !request.constrained || !mismatch {
        return Ok(error);
    }
    let maps = crate::source_constraints::read_maps(
        py,
        maps,
        &ctx.mesh.topology,
        ctx.flags.hidden_vertices.len(),
        budget,
    )?;
    let region = vec![(patch.ring.clone(), patch.faces.clone())];
    let Err(problem) = py.detach(|| images::resolve(ctx, region, &maps, budget)) else {
        return Ok(error);
    };
    // Python raises a symmetry refusal of the footprint and keeps the conflict for a time
    // limit or any other refusal; anything else propagates.
    let kept = route::refusal(&problem) || matches!(problem, Problem::Calculation(Error::Timeout));
    let found = problem.exception(py);
    let value = found.value(py);
    let symmetry = value.is_instance_of::<crate::errors::ReflectionError>()
        || value.is_instance_of::<SolveError>()
            && crate::errors::failure_details(value.as_any())?
                .is_some_and(|details| details.bind(py).borrow().symmetry);
    Ok(if symmetry || !kept { found } else { error })
}
