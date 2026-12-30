// SPDX-License-Identifier: CC0-1.0
//! One Circle request as Python captured it: the circle patch the selection resolves to,
//! then its coordinate shape, or its surface moved onto the circle and the request's fill
//! of that surface. Python Code Only makes the same decisions in
//! `exact_patch.selected_patch`, `batch_circle_shape.plan` and
//! `circle_operator.filled_circle`.
use super::{Problem, RegionContext, fill, images, paths, route, selection};
use crate::py_errors::PyResult;
use crate::{
    budget::Budget,
    circle_coordinates::CircleCoordinates,
    circle_patch::CirclePatch,
    density_inset::{DensityBrowser, Interruption},
    errors::{Error, Fault},
    py_fill::SignalCheck,
    source_constraints::{MapsInput, SourceConstraints},
};
use pyo3::prelude::*;
/// The operator's Circle request, as `exact_patch.circle_request` writes it.
#[derive(FromPyObject)]
#[pyo3(from_item_all)]
pub(crate) struct CircleRequest {
    /// SMOOTH, CIRCULARIZE or FILL.
    pub interior: String,
    pub goal: String,
    /// Whether the mirror maps constrain the circle.
    pub constrained: bool,
    /// Match mirrored selections by their borders (a FILL request).
    pub replacement: bool,
    pub relax: bool,
    pub layers: usize,
    pub tangent: bool,
    /// The fill of a FILL request (`RegionContext.fill`'s request), planned on the
    /// prepared circle.
    pub fill: Option<fill::FillRequest>,
}

/// A Circle request's patch and the outcome of its stage. `failure` is what ended the
/// stage named by `stage`, which Python raises where it reports that stage. A FILL
/// request's fill is `filled`, planned on the prepared phase `prepared` after
/// `coordinates` prepared the circle.
#[derive(Default)]
pub(crate) struct Circled {
    pub patch: Option<CirclePatch>,
    pub stage: String,
    pub failure: Option<Fault>,
    pub coordinates: Option<CircleCoordinates>,
    pub prepared: Option<RegionContext>,
    /// The mirror maps bound to `prepared`.
    pub prepared_maps: Option<SourceConstraints>,
    pub filled: Option<fill::Fill>,
}

/// `Circled` as Python receives it: its failure an exception, and the prepared phase as
/// its context, mesh, positions and flags.
#[pyclass(name = "Circled", frozen, get_all, module = "_analysis")]
pub(crate) struct CircleResult {
    pub patch: Option<Py<CirclePatch>>,
    pub stage: String,
    pub failure: Option<Py<PyAny>>,
    pub coordinates: Option<Py<CircleCoordinates>>,
    pub prepared: Option<Py<PyAny>>,
    pub prepared_maps: Option<Py<SourceConstraints>>,
    pub filled: Option<Py<fill::Filled>>,
}

crate::py_errors::traversed!(CircleResult: failure, filled);

impl Circled {
    /// This request's outcome as Python receives it. `signals` holds the exception that
    /// interrupted its fill's Density walk, when one did.
    pub(crate) fn into_python(
        self,
        py: Python<'_>,
        signals: &mut SignalCheck,
    ) -> PyResult<CircleResult> {
        Ok(CircleResult {
            patch: self.patch.map(|patch| Py::new(py, patch)).transpose()?,
            stage: self.stage,
            failure: self
                .failure
                .map(|fault| super::recovery::exception(py, fault)),
            coordinates: self
                .coordinates
                .map(|coordinates| Py::new(py, coordinates))
                .transpose()?,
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

pub(crate) const SELECTING: &str = "finding selected patches";
pub(crate) const ROUTING: &str = "routing the circle boundary";
pub(crate) const MATCHING: &str = "matching mirrored regions";
pub(crate) const MEASURING: &str = "preparing the selected circle patch";
pub(crate) const SHAPING: &str = "shaping the circle";

/// The stage that ended a Circle request and why.
struct Ended {
    stage: &'static str,
    error: Fault,
}

fn ended(patch: Option<CirclePatch>, stage: &str, error: Fault) -> Circled {
    Circled {
        patch,
        stage: stage.into(),
        failure: Some(error),
        ..Circled::default()
    }
}

/// A Circle request. `maps` are the source's mirror maps; a FILL request's fill takes
/// `material_slots`, `browser` and `interrupted` (`fill::fill`).
#[allow(clippy::too_many_arguments)]
pub(crate) fn circle(
    ctx: &RegionContext,
    interrupted: &mut Interruption<'_>,
    request: CircleRequest,
    select_mode: crate::region_context::route::SelectMode,
    maps: MapsInput,
    material_slots: Option<&[i32]>,
    browser: Option<&mut DensityBrowser>,
    started: std::time::Instant,
    seconds: Option<f64>,
) -> Result<Circled, Fault> {
    let interior = request.interior.as_str();
    if !crate::budget::valid_seconds(seconds)
        || !matches!(interior, "SMOOTH" | "CIRCULARIZE" | "FILL")
        || request.fill.is_some() != (interior == "FILL")
    {
        return Err(Error::Invalid("Invalid TopoCircle request").into());
    }
    let budget = Budget::since(started, seconds);
    let patch = match resolve(ctx, &request, &maps, &budget) {
        Ok(patch) => patch,
        Err(Ended { stage, error }) => return Ok(ended(None, stage, error)),
    };
    let (center, area) = (patch.center, patch.area);
    let shape = |smooth: bool, relax: bool, layers: usize, tangent: bool, filling: bool| {
        crate::circle_coordinates::plan(
            ctx,
            &patch,
            &request.goal,
            smooth,
            maps.clone(),
            request.constrained,
            center,
            area,
            relax,
            layers,
            tangent,
            budget.remaining(),
            filling,
        )
    };
    match interior {
        "SMOOTH" | "CIRCULARIZE" => {
            match shape(
                interior == "SMOOTH",
                request.relax,
                request.layers,
                request.tangent,
                false,
            ) {
                Ok(coordinates) => Ok(Circled {
                    coordinates: Some(coordinates),
                    patch: Some(patch),
                    ..Circled::default()
                }),
                Err(error) => {
                    let error = footprint(ctx, &request, &patch, &maps, error, &budget)?;
                    Ok(ended(Some(patch), SHAPING, error))
                }
            }
        }
        _ => {
            // The surface moves with its border onto a circle of the patch's area; the fill then
            // sees that completed surface as its source, without a second area constraint.
            let coordinates = match shape(true, false, 0, request.goal != "FLAT", true) {
                Ok(coordinates) => coordinates,
                Err(error) => return Ok(ended(Some(patch), SHAPING, error)),
            };
            let prepared = coordinates.prepared_phase(select_mode.vertices, select_mode.edges)?;
            // The mirror maps bound to the prepared phase, as the source's were. Python
            // keeps them for the published fill (`batch_rebuild.circle_resolution`).
            let owned = maps.validated_for(ctx, &budget)?;
            let phase_maps = SourceConstraints::from_owned(&prepared, owned, &budget)?;
            let mut fill_request = request.fill.expect("a FILL request carries its fill");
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
            Ok(Circled {
                patch: Some(patch),
                coordinates: Some(coordinates),
                prepared: Some(prepared),
                prepared_maps: Some(phase_maps),
                filled: Some(filled),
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
    request: &CircleRequest,
    maps: &MapsInput,
    budget: &Budget,
) -> Result<CirclePatch, Ended> {
    let ended = |stage: &'static str| {
        move |error: Problem| Ended {
            stage,
            error: error.into(),
        }
    };
    let selected = if request.replacement {
        selection::selected(ctx, false, false, true, budget)
    } else {
        selection::coordinate_circle(ctx, budget)
    };
    let regions = match selected {
        Ok(regions) => regions,
        Err(problem) if route::refusal(&problem) && !visible_faces(ctx) => {
            paths::circles(ctx, budget).map_err(ended(ROUTING))?
        }
        Err(problem) => return Err(ended(SELECTING)(problem)),
    };
    let Some(crate::region_context::route::Region { ring, faces }) = regions.first().cloned()
    else {
        return Err(ended(ROUTING)(Problem::message(
            "Select a filled surface patch or its closed boundary.",
        )));
    };
    if regions.len() > 1 {
        let maps = maps
            .clone()
            .validated_for(ctx, budget)
            .map_err(|error| ended(MATCHING)(error.into()))?;
        let matched = if maps.is_empty() {
            Err(images::separate_patches(
                ctx,
                &regions,
                &std::collections::BTreeSet::new(),
            ))
        } else if request.replacement {
            images::replacement(ctx, regions, &maps, budget).map(drop)
        } else {
            images::resolve(ctx, regions, &maps, budget).map(drop)
        };
        matched.map_err(ended(MATCHING))?;
    }
    crate::circle_patch::prepare(&ctx.mesh, ring, faces, budget).map_err(|error| Ended {
        stage: MEASURING,
        error: error.into(),
    })
}

fn visible_faces(ctx: &RegionContext) -> bool {
    ctx.flags
        .selected
        .faces
        .iter()
        .zip(ctx.flags.hidden.faces.iter())
        .any(|(&selected, &hidden)| selected != 0 && hidden == 0)
}

/// A coordinate Circle whose mirrored positions conflict (`circle_operator.reshape_circle`):
/// when the patch's own mirrored footprint is what disagrees, that refusal replaces the
/// conflict. A time limit or another refusal of the footprint keeps the conflict.
fn footprint(
    ctx: &RegionContext,
    request: &CircleRequest,
    patch: &CirclePatch,
    maps: &MapsInput,
    error: Fault,
    budget: &Budget,
) -> Result<Fault, Fault> {
    let mismatch = !error.is_reflection()
        && error
            .details
            .as_ref()
            .is_some_and(|details| details.mirrored_disagreement());
    if !request.constrained || !mismatch {
        return Ok(error);
    }
    let maps = maps.clone().validated_for(ctx, budget)?;
    let region = vec![crate::region_context::route::Region {
        ring: patch.ring.clone(),
        faces: patch.faces.clone(),
    }];
    let Err(problem) = images::resolve(ctx, region, &maps, budget) else {
        return Ok(error);
    };
    // Python raises a symmetry refusal of the footprint and keeps the conflict for a time
    // limit or any other refusal; anything else propagates.
    let kept = route::refusal(&problem) || matches!(problem, Problem::Calculation(Error::Timeout));
    let found = Fault::from(problem);
    let symmetry = found.is_reflection()
        || found.is_solve()
            && found
                .details
                .as_ref()
                .is_some_and(|details| details.symmetry);
    Ok(if symmetry || !kept { found } else { error })
}
