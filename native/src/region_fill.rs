// SPDX-License-Identifier: CC0-1.0
//! One fill request as Python captured it: its route, then the stage that route resolves
//! to. Python Code Only makes the same decisions in `batch_rebuild.rebuild`.
use super::finished::{Finish, FinishRequest};
use super::{Problem, RegionContext, recovery::disk, route};
use crate::Position;
use crate::density_inset::{DensityBrowser, DensityRequest, Halt, ImageCounts, Interruption, Scan};
use crate::fill_options::{Coarseness, Loops};
use crate::py_errors::PyResult;
use crate::source_constraints::{MapsInput, SourceConstraints};
use crate::{
    budget::Budget,
    errors::{Error, Fault},
};
use pyo3::{IntoPyObjectExt, prelude::*};
use std::collections::{BTreeMap, BTreeSet};

/// The operator's request and the status it starts from, as `batch_rebuild.fill_request`
/// writes it.
#[derive(Clone, FromPyObject)]
#[pyo3(from_item_all)]
pub(crate) struct FillRequest {
    pub mode: String,
    pub goal: String,
    pub cleanse_border: bool,
    pub allow_boundary_adaptation: bool,
    pub allow_hidden_border: bool,
    /// Allow Material Boundary Changes: plan a refused request again without material borders.
    pub material_changes: bool,
    /// Rim positions prepared as explicit coordinates.
    #[pyo3(from_py_with = crate::py_base::extract_positions)]
    pub initial: Vec<Position>,
    pub prepared: bool,
    pub layers: usize,
    pub relax_boundary: bool,
    pub tangent_surroundings: Option<bool>,
    pub allow_tris: bool,
    pub seam_axes: Vec<usize>,
    #[pyo3(from_py_with = crate::py_fill::loops)]
    pub loops: Loops,
    #[pyo3(from_py_with = crate::py_fill::coarseness)]
    pub coarseness: Coarseness,
    #[pyo3(from_py_with = crate::py_fill::density_request)]
    pub density: Option<crate::density_inset::DensityRequest>,
    pub inset: bool,
    pub density_area: Option<f64>,
    pub density_floor: f64,
    #[pyo3(from_py_with = crate::py_fill::density_recovery)]
    pub density_recovery: Option<crate::density_inset::DensityRecovery>,
    pub hidden_border_used: bool,
    /// Development recording of band relaxation steps.
    pub recording: bool,
    #[pyo3(from_py_with = crate::py_fill::walk_request)]
    pub walk: Option<crate::density_inset::WalkRequest>,
    /// Measure a Density request against the faces around the selection, so the requested
    /// density matches its surroundings. Without it the request multiplies the faces replaced.
    pub density_reference: bool,
    /// Repair crossing source faces before planning the fill, and measure the Density
    /// reference on the source as selected.
    #[pyo3(from_py_with = crate::py_fill::repair)]
    pub repair: Option<super::untangle::Reach>,
    /// What the operator asks of the fill it publishes; without it the fill is not
    /// finished here.
    pub finish: Option<super::finished::FinishRequest>,
}

/// The Density a measured request searched for: its face-count target, the unit face area
/// and the conversion from count ratios to displayed Density.
#[pyclass(frozen, get_all, skip_from_py_object, module = "_analysis")]
#[derive(Clone, Copy)]
pub(crate) struct SearchedDensity {
    pub target: f64,
    pub unit_area: f64,
    pub scale: f64,
}

/// One plan's outcome, and whether Python may report it as a refusal.
struct Attempted {
    filled: Planned,
    refusable: bool,
}

/// A stage's outcome, whether Python may report it as a refusal, and the finishing stage
/// of the fill it publishes.
struct Staged {
    filled: Planned,
    refusable: bool,
    finish: Option<Finish>,
}

/// A Density request measured against its surroundings (`Filled.reference`): the
/// station scale, the reference face area, the requested station and the target the
/// fill searched for.
#[derive(Clone, Copy)]
struct Reference {
    scale: f64,
    area: f64,
    station: f64,
    factor: f64,
}

/// `density_policy.count_target`: the face-count target for `station` on `count` faces
/// at `scale`, snapped to a whole count when that count displays as the same station.
fn count_target(station: f64, scale: f64, count: usize, numeric: bool) -> f64 {
    let target = station / scale;
    if count == 0 {
        return target;
    }
    // Python's `round` takes the even neighbour of a tie.
    let snapped = (target * count as f64).round_ties_even().max(1.) / count as f64;
    if numeric || (snapped * scale) as f32 == station as f32 {
        snapped
    } else {
        target
    }
}

impl FillRequest {
    fn validate(&self) -> Result<(), Error> {
        if !matches!(
            self.mode.as_str(),
            "RELAX" | "GRID" | "ADAPTIVE" | "CONCENTRIC" | "CONCENTRIC_GRID"
        ) || !matches!(self.goal.as_str(), "ORIGINAL" | "FLAT" | "DOME")
            || self.seam_axes.iter().any(|&axis| axis >= 3)
            || self
                .density
                .is_some_and(|density| !density.factor.is_finite() || density.factor <= 0.)
            || self
                .walk
                .is_some_and(|walk| !walk.station.is_finite() || walk.station <= 0.)
            || !self.density_floor.is_finite()
        {
            return Err(Error::Invalid("Invalid fill request"));
        }
        Ok(())
    }

    /// Whether surroundings follow the surface: the explicit choice, else a shaped goal.
    fn tangent(&self) -> bool {
        self.tangent_surroundings.unwrap_or(self.goal != "FLAT")
    }

    /// The disk fill this request asks for.
    fn disk(&self) -> disk::DiskRequest {
        disk::DiskRequest {
            mode: self.mode.clone(),
            loops: self.loops,
            coarseness: self.coarseness,
            axes: self.seam_axes.clone(),
            layers: self.layers,
            move_boundary: self.relax_boundary,
            tangent: self.tangent(),
            density: self.density,
            inset: self.inset,
            cleanse: self.cleanse_border,
            adapt: self.allow_boundary_adaptation,
            prepared: self.prepared,
            moved_rim: !self.initial.is_empty(),
            allow_tris: self.allow_tris,
            density_area: self.density_area,
            hidden_join: self.hidden_border_used,
            floor: self.density_floor,
            walk: self.walk,
        }
    }

    /// The target a band fill searches for a Density factor
    /// (`ProjectionStatus.density_search_target`).
    fn search_target(
        &self,
        factor: f64,
        scan: crate::density_inset::Scan,
        images: Option<crate::density_inset::ImageCounts>,
    ) -> f64 {
        let (original, offset, denominator) = match (self.density_recovery, images) {
            (None, None) => return factor,
            (None, Some(images)) => (images.total as i64, 0, images.repeated as f64),
            (Some(recovery), images) => (
                recovery.original,
                recovery.offset,
                images.map_or((recovery.original - recovery.offset) as f64, |images| {
                    images.repeated as f64
                }),
            ),
        };
        let count = crate::density_inset::target_count(original.max(0) as usize, factor, scan);
        ((count - offset as f64) / denominator).max(1e-12)
    }
}

/// A request's resolved route and the outcome of the stage it resolved to: the band
/// fill or step, the band or region relaxation, or the disk fill. `failure` is what
/// ended that stage; Python raises it where it reports that stage. With the route's goal
/// refusal neither is set. Without a route, `failure` is the failure that ended route
/// resolution.
///
/// With Allow Material Boundary Changes, a request that keeps material borders and is
/// refused is planned again without them: `unconstrained` is that second outcome, which
/// Python publishes when it reports the first as a refusal.
///
/// `density` is the Density factor the fill searched for and its unit face area when
/// the request was measured against its surroundings. `finish` is the finishing stage
/// of the published fill (`region_finish.rs`).
#[derive(Default)]
pub(crate) struct Planned {
    route: Option<route::Route>,
    band_relaxation: Option<crate::region_relax::Completed<crate::band_relax::BandRelaxed>>,
    regions_relaxation: Option<crate::region_relax::Completed<crate::region_relax::Relaxed>>,
    band_fill: Option<crate::band_recovery::BandFill>,
    band_browsed: Option<super::recovery::BandBrowsed>,
    disk_fill: Option<disk::DiskFilled>,
    failure: Option<Halt>,
    unconstrained: Option<Box<Planned>>,
    density: Option<SearchedDensity>,
    finish: Option<Finish>,
    /// The source a Flat or Dome request was planned on.
    shaped: Option<crate::goal_surface::Shaped>,
}

/// A fill request's outcome (`Planned`) with what Repair Intersections did first: the
/// source vertices it moved before the fill was planned, or why it left the source as it
/// was, in which case the fill went ahead anyway.
pub(crate) struct Fill {
    planned: Planned,
    repaired: Vec<Position>,
    unrepaired: Option<Fault>,
}

/// `Fill` as Python receives it: its outcome and every nested outcome carry the repair.
#[pyclass(frozen, get_all, module = "_analysis")]
pub(crate) struct Filled {
    pub route: Option<Py<route::Routed>>,
    pub band_relaxation: Option<Py<PyAny>>,
    pub regions_relaxation: Option<Py<PyAny>>,
    pub band_fill: Option<Py<PyAny>>,
    pub band_browsed: Option<Py<PyAny>>,
    pub disk_fill: Option<Py<PyAny>>,
    pub failure: Option<Py<PyAny>>,
    pub unconstrained: Option<Py<Filled>>,
    /// Count target, unit face area and conversion from count ratios to displayed Density.
    pub density: Option<SearchedDensity>,
    pub finish: Option<Py<super::finished::Finish>>,
    /// Where a Flat or Dome goal put source vertices before the fill was planned on them.
    pub shaped: Vec<crate::py_base::PyPosition>,
    /// The source with those positions, and the surface they lie on.
    pub shaped_source: Option<Py<PyAny>>,
    /// The crossing source vertices moved apart before the fill was planned.
    pub repaired: Vec<crate::py_base::PyPosition>,
    /// Why Repair Intersections left the source as it was; the fill went ahead anyway.
    pub unrepaired: Option<Py<PyAny>>,
}

crate::py_errors::traversed!(Filled: route, band_relaxation, regions_relaxation, band_fill, band_browsed, disk_fill, failure, unconstrained, unrepaired);

impl Fill {
    /// This fill as Python receives it. `signals` holds the exception that interrupted a
    /// Density walk, when one did: it is the interrupted stage's exception.
    pub(crate) fn into_python(
        self,
        py: Python<'_>,
        signals: &mut crate::py_fill::SignalCheck,
    ) -> PyResult<Filled> {
        // One exception object, shared by this outcome and the unconstrained one.
        let unrepaired = self
            .unrepaired
            .map(|fault| super::recovery::exception(py, fault));
        self.planned
            .into_python(py, signals, &self.repaired, unrepaired.as_ref())
    }
}

impl Planned {
    fn into_python(
        self,
        py: Python<'_>,
        signals: &mut crate::py_fill::SignalCheck,
        repaired: &[Position],
        unrepaired: Option<&Py<PyAny>>,
    ) -> PyResult<Filled> {
        let unconstrained = self
            .unconstrained
            .map(|planned| -> PyResult<_> {
                Ok(Py::new(
                    py,
                    planned.into_python(py, signals, repaired, unrepaired)?,
                )?)
            })
            .transpose()?;
        Ok(Filled {
            route: self
                .route
                .map(|route| route.into_pyobject(py).map(Bound::unbind))
                .transpose()?,
            band_relaxation: self
                .band_relaxation
                .map(|relaxed| relaxed.into_py_any(py))
                .transpose()?,
            regions_relaxation: self
                .regions_relaxation
                .map(|relaxed| relaxed.into_py_any(py))
                .transpose()?,
            band_fill: self
                .band_fill
                .map(|fill| crate::py_fill::PyBandFill(fill).into_py_any(py))
                .transpose()?,
            band_browsed: self
                .band_browsed
                .map(|browsed| browsed.map(crate::py_fill::PyBandFill).into_py_any(py))
                .transpose()?,
            disk_fill: self
                .disk_fill
                .map(|fill| -> PyResult<_> {
                    Ok(fill.into_python(py, signals)?.into_any().unbind())
                })
                .transpose()?,
            failure: self.failure.map(|halt| signals.exception(py, halt)),
            unconstrained,
            density: self.density,
            finish: self.finish.map(|finish| Py::new(py, finish)).transpose()?,
            shaped: self
                .shaped
                .as_ref()
                .map_or_else(Vec::new, |shaped| crate::py_base::to_python(&shaped.moved)),
            shaped_source: self
                .shaped
                .map(|shaped| super::PyRegionContext(shaped.context).into_py_any(py))
                .transpose()?,
            repaired: crate::py_base::to_python(repaired),
            unrepaired: unrepaired.map(|error| error.clone_ref(py)),
        })
    }
}

const EMPTY_BRIDGE: &str = "An empty bridge has no original face count for Density. Choose Adaptive Fill and adjust Coarseness.";

/// Resolve the route of `request` and run the stage it resolves to; with Allow Material
/// Boundary Changes, plan a refused request again without its material borders
/// (`patch_plan.rebuild` under Python Code Only). `material_slots` are the mesh's face
/// slots when the fill keeps material borders; `browser` carries a Density walk's
/// scored intervals between steps, whose walk asks `interrupted` once per interval.
#[allow(clippy::too_many_arguments)]
pub(crate) fn fill(
    ctx: &RegionContext,
    interrupted: &mut Interruption<'_>,
    request: FillRequest,
    select_mode: crate::region_context::route::SelectMode,
    maps: MapsInput,
    material_slots: Option<&[i32]>,
    browser: Option<&mut DensityBrowser>,
    started: std::time::Instant,
    seconds: Option<f64>,
) -> Result<Fill, Fault> {
    request.validate()?;
    if !crate::budget::valid_seconds(seconds)
        || request.walk.is_some() != browser.is_some()
        || material_slots.is_some_and(|slots| slots.len() != ctx.flags.hidden.faces.len())
    {
        return Err(Error::Invalid("Invalid fill request").into());
    }
    let budget = Budget::since(started, seconds);
    let Repair {
        moved,
        refusal,
        source,
    } = match request.repair {
        Some(reach) => repair(ctx, &maps, reach, &budget)?,
        None => Repair::default(),
    };
    // Repair Intersections with a Relax without surroundings publishes the repair alone
    // (`plan_patch` under Python Code Only).
    if !moved.is_empty()
        && request.repair == Some(super::untangle::Reach::Around)
        && request.mode == "RELAX"
        && request.layers == 0
        && !request.relax_boundary
    {
        return Ok(Fill {
            planned: Planned::default(),
            repaired: moved,
            unrepaired: None,
        });
    }
    let (work, work_maps) = match &source {
        Some(RepairedSource { context, maps }) => (context, maps.clone()),
        None => (ctx, maps),
    };
    let filled = planned(
        work,
        ctx,
        interrupted,
        request.clone(),
        select_mode,
        &work_maps,
        material_slots,
        browser,
        &budget,
    );
    let planned = match filled {
        Ok(planned) => planned,
        // A refused plan still reports the repair it was planned on.
        Err(error) if request.repair.is_some() && error.is_refusal() => Planned {
            failure: Some(error.into()),
            ..Planned::default()
        },
        Err(error) => return Err(error),
    };
    Ok(Fill {
        planned,
        repaired: moved,
        unrepaired: refusal,
    })
}

/// `fill` on `ctx`, the repaired source when a repair moved it; `measured`
/// is the source as the user selected it, which the Density reference is measured on.
#[allow(clippy::too_many_arguments)]
fn planned(
    ctx: &RegionContext,
    measured: &RegionContext,
    interrupted: &mut Interruption<'_>,
    request: FillRequest,
    select_mode: crate::region_context::route::SelectMode,
    maps: &MapsInput,
    material_slots: Option<&[i32]>,
    browser: Option<&mut DensityBrowser>,
    budget: &Budget,
) -> Result<Planned, Fault> {
    let retry = request.material_changes && material_slots.is_some();
    let strict = attempt(
        ctx,
        measured,
        &mut *interrupted,
        request.clone(),
        select_mode,
        maps,
        material_slots,
        browser,
        budget,
    );
    if !retry {
        return strict.map(|attempted| attempted.filled);
    }
    let strict = match strict {
        Ok(Attempted {
            filled,
            refusable: false,
        }) => return Ok(filled),
        Ok(Attempted { filled, .. }) => filled,
        Err(error) if error.is_refusal() => Planned {
            failure: Some(error.into()),
            ..Planned::default()
        },
        Err(error) => return Err(error),
    };
    // The second plan starts a Density walk afresh, as a new request would.
    let mut fresh = request.walk.map(|_| DensityBrowser::default());
    let unconstrained = match attempt(
        ctx,
        measured,
        interrupted,
        request,
        select_mode,
        maps,
        None,
        fresh.as_mut(),
        budget,
    ) {
        Ok(attempted) => attempted.filled,
        Err(error) => Planned {
            failure: Some(error.into()),
            ..Planned::default()
        },
    };
    Ok(Planned {
        unconstrained: Some(Box::new(unconstrained)),
        ..strict
    })
}

/// The most of a request's time that a repair inside the patch may take. It is made whether
/// or not the user asked, so it must leave planning its time.
/// Python Code Only uses patch_operator.INSIDE_REPAIR_SHARE.
const INSIDE_REPAIR_SHARE: f64 = 0.2;

/// The repair before the fill (`plan_patch` under Python Code Only): the moved
/// source vertices, or the refusal that left the source as it was, and the repaired
/// source with its mirror constraints.
#[derive(Default)]
struct Repair {
    moved: Vec<Position>,
    refusal: Option<Fault>,
    source: Option<RepairedSource>,
}

/// The repaired source and the mirror maps bound to it.
struct RepairedSource {
    context: RegionContext,
    maps: MapsInput,
}

fn repair(
    ctx: &RegionContext,
    maps: &MapsInput,
    reach: super::untangle::Reach,
    outer: &Budget,
) -> Result<Repair, Fault> {
    let inside = reach == super::untangle::Reach::Inside;
    let budget = &if inside {
        outer.fraction(INSIDE_REPAIR_SHARE)
    } else {
        outer.clone()
    };
    // The repair inside the patch is optional: running out of its share must not end the fill.
    let members = repair_members(ctx, outer)?;
    if members.is_empty() {
        return Ok(Repair::default());
    }
    // A repair-only Relax returns before routing, which normally validates the maps.
    let owned = maps.clone().validated_for(ctx, outer)?;
    let repaired = (|| -> Result<Vec<Position>, Fault> {
        let moved = super::report(super::untangle::smooth(ctx, &members, reach, budget))?;
        if owned.is_empty() || moved.is_empty() {
            return Ok(moved);
        }
        let owner = SourceConstraints::from_owned(ctx, owned.clone(), budget)?;
        // The complete reflected repair, refused if it still crosses or collapses a face.
        let moved = owner.project_owned(moved, true, true, budget.remaining())?;
        if !moved.is_empty() && !super::report(super::untangle::validate(ctx, &moved, budget))? {
            return Err(Problem::vertices(
                "The mirrored repair still intersects or collapses a face.",
                moved.iter().map(|p| p.vertex),
            )
            .into());
        }
        Ok(moved)
    })();
    match repaired {
        Ok(moved) if moved.is_empty() => Ok(Repair::default()),
        Ok(moved) => {
            let repaired = ctx.with_mesh(&ctx.mesh.updated(&moved)?)?;
            let maps = if owned.is_empty() {
                maps.clone()
            } else {
                MapsInput::of(&SourceConstraints::from_owned(&repaired, owned, outer)?)
            };
            Ok(Repair {
                moved,
                refusal: None,
                source: Some(RepairedSource {
                    context: repaired,
                    maps,
                }),
            })
        }
        // Planning reports the crossing that a repair inside the patch could not clear.
        Err(error) if inside && !outer.expired() && (error.is_refusal() || budget.expired()) => {
            Ok(Repair::default())
        }
        // The allowance permits a repair; its refusal must not cost a fill that planning
        // can make from the selection as it is.
        Err(error) if error.is_refusal() => Ok(Repair {
            refusal: Some(error),
            ..Repair::default()
        }),
        Err(error) => Err(error),
    }
}

/// The faces Repair Intersections may move: those a selected closed edge loop encloses
/// (bands, else regions with holes), or the selected faces.
fn repair_members(ctx: &RegionContext, budget: &Budget) -> Result<Vec<usize>, Problem> {
    let selected = || {
        (0..ctx.flags.selected.faces.len())
            .filter(|&f| ctx.flags.selected.faces[f] != 0)
            .collect()
    };
    if !route::edges_close_selection(ctx) {
        return Ok(selected());
    }
    let faces: BTreeSet<usize> = match super::bands::selected(ctx, budget, true) {
        Ok(super::bands::BandSelection {
            bands: Some(bands), ..
        }) => bands
            .iter()
            .flat_map(|crate::region_context::route::Band { faces, .. }| faces.iter().copied())
            .collect(),
        Ok(super::bands::BandSelection { bands: None, .. }) => {
            match super::selection::selected(ctx, true, false, true, budget) {
                Ok(resolved) => resolved
                    .iter()
                    .flat_map(|crate::region_context::route::Region { faces, .. }| {
                        faces.iter().copied()
                    })
                    .collect(),
                Err(problem) if route::refusal(&problem) => return Ok(selected()),
                Err(problem) => return Err(problem),
            }
        }
        Err(problem) if route::refusal(&problem) => return Ok(selected()),
        Err(problem) => return Err(problem),
    };
    Ok(faces.into_iter().collect())
}

/// Whether Python reports `halt` as a refusal (`geometry.CircleRetry`) rather than a
/// time limit, an internal failure or an interruption.
fn refusal(halt: &Halt) -> bool {
    matches!(halt, Halt::Failed(fault) if fault.is_refusal())
}

/// One plan of `request`: its route and stage, and whether Python may report the
/// outcome as a refusal.
#[allow(clippy::too_many_arguments)]
fn attempt(
    ctx: &RegionContext,
    measured: &RegionContext,
    interrupted: &mut Interruption<'_>,
    mut request: FillRequest,
    select_mode: crate::region_context::route::SelectMode,
    maps: &MapsInput,
    material_slots: Option<&[i32]>,
    browser: Option<&mut DensityBrowser>,
    budget: &Budget,
) -> Result<Attempted, Fault> {
    let requested_goal = request.goal.clone();
    let found = super::route(
        ctx,
        route::Request {
            mode: &request.mode,
            goal: &request.goal,
            select_mode,
            cleanse: request.cleanse_border,
            hidden_border: request.allow_hidden_border,
            prepared: request.prepared,
            surroundings: request.layers > 0 || request.relax_boundary,
        },
        maps,
        budget.remaining(),
    )?;
    // A taken border permits no further border changes.
    if found.cleansed.is_some() || found.hidden_join {
        request.cleanse_border = false;
        request.allow_boundary_adaptation = false;
    }
    request.hidden_border_used |= found.hidden_join;
    if let Some(refused) = &found.refusal {
        let refusable = refused.is_refusal();
        return Ok(Attempted {
            filled: Planned {
                route: Some(found),
                ..Planned::default()
            },
            refusable,
        });
    }
    let reference = if request.density_reference {
        reference(measured, &mut request, &found, &requested_goal, budget)?
    } else {
        None
    };
    let shaped = match goal_source(ctx, &mut request, &found, maps, budget) {
        Ok(shaped) => shaped,
        Err(fault) => {
            let refusable = fault.is_refusal();
            return Ok(Attempted {
                filled: Planned {
                    route: Some(found),
                    failure: Some(fault.into()),
                    ..Planned::default()
                },
                refusable,
            });
        }
    };
    let outcome = stage(
        shaped.as_ref().map_or(ctx, |shaped| &shaped.context),
        interrupted,
        &request,
        &found,
        maps,
        material_slots,
        browser,
        budget,
        reference,
    );
    let Staged {
        filled: outcome,
        refusable,
        finish,
    } = match outcome {
        Ok(result) => result,
        Err(halt) => Staged {
            refusable: refusal(&halt),
            filled: Planned {
                failure: Some(halt),
                ..Planned::default()
            },
            finish: None,
        },
    };
    Ok(Attempted {
        filled: Planned {
            route: Some(found),
            density: reference.map(|r| SearchedDensity {
                target: r.factor,
                unit_area: r.area / r.scale,
                scale: r.scale,
            }),
            finish,
            shaped,
            ..outcome
        },
        refusable,
    })
}

/// The source a Flat or Dome request is planned on: its patches moved onto the shape. The
/// request then follows that surface as it would any other.
fn goal_source(
    ctx: &RegionContext,
    request: &mut FillRequest,
    found: &route::Route,
    maps: &MapsInput,
    budget: &Budget,
) -> Result<Option<crate::goal_surface::Shaped>, Fault> {
    if request.goal == "ORIGINAL" {
        return Ok(None);
    }
    let patches: Vec<_> = if found.kind == "BAND" {
        found
            .bands
            .iter()
            .map(|band| crate::goal_surface::Patch {
                rims: band.rims.clone(),
                faces: band.faces.clone(),
            })
            .collect()
    } else {
        let regions = found.footprints();
        if crate::region_conform::goal_facts(ctx, &regions, false, budget)?.missing {
            return Err(Problem::message(crate::region_conform::OPEN_HOLE).into());
        }
        regions
            .into_iter()
            .map(|region| crate::goal_surface::Patch {
                rims: vec![region.ring],
                faces: region.faces.into_iter().collect(),
            })
            .collect()
    };
    let shaped = crate::goal_surface::shape(
        ctx,
        &patches,
        &request.goal,
        &request.initial,
        maps.clone().validated_for(ctx, budget)?,
        budget,
    )?;
    request.tangent_surroundings = Some(request.tangent());
    request.goal = "ORIGINAL".into();
    Ok(Some(shaped))
}

/// Measure a Density request against the faces around the selection
/// (`patch_operator.PatchOperation.plan_patch` under Python Code Only): the station
/// scales by the surroundings' face area, and the request, its step and the known
/// station take the face-count target that scale gives.
fn reference(
    ctx: &RegionContext,
    request: &mut FillRequest,
    found: &route::Route,
    goal: &str,
    budget: &Budget,
) -> Result<Option<Reference>, Error> {
    let Some(DensityRequest {
        factor: station,
        scan,
    }) = request.density
    else {
        return Ok(None);
    };
    let (active, rims): (BTreeSet<usize>, Vec<&[usize]>) = match found.kind.as_str() {
        "BAND" => (
            found
                .bands
                .iter()
                .flat_map(|band| band.faces.iter().copied())
                .collect(),
            found
                .bands
                .iter()
                .flat_map(|band| band.rims.iter().map(Vec::as_slice))
                .collect(),
        ),
        "RELAX" | "ROUTED" => return Ok(None),
        _ => (
            found
                .images
                .iter()
                .flat_map(|image| image.faces.iter().copied())
                .collect(),
            found
                .images
                .iter()
                .map(|image| image.ring.as_slice())
                .collect(),
        ),
    };
    // The ends of a flat band can face each other, so only a patch has an area inside its rim.
    let flat = goal == "FLAT" && found.kind != "BAND";
    let Some(crate::region_context::SurroundingDensity {
        area: source,
        reference: area,
    }) = ctx.surrounding_density(active.clone(), &rims, flat, budget)?
    else {
        return Ok(None);
    };
    let count = active.len();
    let scale = area * count as f64 / source;
    let factor = count_target(station, scale, count, scan == Scan::Exact);
    request.density = Some(DensityRequest { factor, scan });
    request.density_area = Some(area / scale);
    if let Some(walk) = &mut request.walk {
        walk.station = factor;
        walk.known = walk
            .known
            .map(|known| count_target(known, scale, count, false));
    }
    Ok(Some(Reference {
        scale,
        area,
        station,
        factor,
    }))
}

/// Run the stage `found` resolves to (`batch_rebuild.rebuild`'s branches), with whether
/// Python may report its outcome as a refusal.
#[allow(clippy::too_many_arguments)]
fn stage(
    ctx: &RegionContext,
    interrupted: &mut Interruption<'_>,
    request: &FillRequest,
    found: &route::Route,
    maps: &MapsInput,
    slots: Option<&[i32]>,
    browser: Option<&mut DensityBrowser>,
    budget: &Budget,
    reference: Option<Reference>,
) -> Result<Staged, Halt> {
    let finishing = request.finish.as_ref().map(|finish| Finishes {
        request: finish,
        reference,
        scan: request.density.map_or(Scan::Exact, |density| density.scan),
        inset: request.inset,
    });
    let regions = || -> Vec<crate::region_context::RegionFaces> {
        found
            .regions
            .iter()
            .map(|crate::region_context::route::Region { ring, faces }| {
                crate::region_context::RegionFaces {
                    ring: ring.clone(),
                    faces: faces.iter().copied().collect(),
                }
            })
            .collect()
    };
    let relaxed = |relaxed| Staged {
        filled: Planned {
            regions_relaxation: Some(relaxed),
            ..Planned::default()
        },
        refusable: false,
        finish: None,
    };
    match found.kind.as_str() {
        // The band and its surroundings relax in one call.
        "BAND" if request.mode == "RELAX" => {
            let relaxed = super::relax_band_complete(
                ctx,
                found.bands.clone(),
                maps,
                request.initial.clone(),
                request.recording,
                request.layers,
                request.relax_boundary,
                request.tangent(),
                budget.remaining(),
            )?;
            Ok(Staged {
                filled: Planned {
                    band_relaxation: Some(relaxed),
                    ..Planned::default()
                },
                refusable: false,
                finish: None,
            })
        }
        "BAND" => band(
            ctx,
            interrupted,
            request,
            found,
            maps,
            slots,
            browser,
            budget,
            finishing.as_ref(),
        )
        .map_err(|halt| crossed_band(ctx, found, budget, halt)),
        // A face-stepped outline: its regions follow existing edges, not the selection.
        "ROUTED" => Ok(relaxed(untangled(
            ctx,
            &found.regions,
            budget,
            super::relax_complete(
                ctx,
                regions(),
                Vec::new(),
                maps,
                request.layers,
                request.relax_boundary,
                request.tangent(),
                budget.remaining(),
                true,
            ),
        )?)),
        "RELAX" => Ok(relaxed(untangled(
            ctx,
            &found.regions,
            budget,
            super::relax_complete(
                ctx,
                regions(),
                request.initial.clone(),
                maps,
                request.layers,
                request.relax_boundary,
                request.tangent(),
                budget.remaining(),
                false,
            ),
        )?)),
        _ => {
            let mut filled = super::fill_disk(
                ctx,
                interrupted,
                found.regions.clone(),
                found.images.clone(),
                maps,
                slots.map(<[i32]>::to_vec),
                request.disk(),
                browser,
                budget.remaining(),
            )?;
            let refused = disk_refused(&filled);
            let finish = match &finishing {
                Some(finishing) => super::recovery::disk::finish(
                    ctx,
                    &mut filled,
                    budget,
                    |source, phase, moved, records, surface, allowances, counts, sizes| {
                        finishing.run(
                            source, phase, moved, records, surface, allowances, counts, sizes,
                            budget,
                        )
                    },
                )?,
                None => None,
            };
            Ok(Staged {
                filled: Planned {
                    disk_fill: Some(filled),
                    ..Planned::default()
                },
                refusable: refused,
                finish,
            })
        }
    }
}
/// The finishing stage a request asks for, with what its route and Density
/// measurement decided (`region_finish.rs`).
struct Finishes<'a> {
    request: &'a FinishRequest,
    reference: Option<Reference>,
    scan: crate::density_inset::Scan,
    inset: bool,
}

/// One record of a composed fill to finish: its donor faces, the material slots of its
/// created faces and whether it is the user's copy.
pub(crate) struct FinishRecord {
    pub donors: BTreeSet<usize>,
    pub slots: Option<Vec<i32>>,
    pub selected: bool,
}

impl Finishes<'_> {
    /// Finish the fill composed on `phase` from `source`. `counts` are its original and
    /// created face counts and `sizes` its face sizes before and after, for Density.
    #[allow(clippy::too_many_arguments)]
    fn run(
        &self,
        source: &RegionContext,
        phase: &RegionContext,
        moved: Vec<crate::Position>,
        records: Vec<FinishRecord>,
        surface: super::finished::SurfaceFit,
        allowances: usize,
        counts: Option<crate::density_inset::FaceCounts>,
        sizes: Option<crate::density_inset::SizeChange>,
        budget: &Budget,
    ) -> Result<Finish, super::Problem> {
        let density = self.reference.map(|reference| {
            // `ProjectionStatus.fitted_density` before the reference is recorded.
            let target = match counts {
                Some(counts) if self.inset && counts.original > 0 && self.scan != Scan::Exact => {
                    counts.made as f64 / counts.original as f64 * reference.scale
                }
                _ => reference.station,
            };
            super::finished::DensityCheck {
                reference: super::finished::DensityReference {
                    scale: reference.scale,
                    target,
                    area: reference.area,
                },
                counts: counts.into_iter().collect(),
                sizes: sizes.into_iter().collect(),
            }
        });
        super::finished::finish(
            super::finished::Finishing {
                source,
                phase,
                moved,
                records,
                surface,
                allowances,
                density,
            },
            self.request,
            budget,
        )
    }
}

/// Whether Python may report a disk fill as a refusal (`batch_rebuild.engine_disk`): a
/// refused stage, a search with no winner that was not cut short, or a Density step
/// that found no stop before its time ran out.
fn disk_refused(filled: &super::recovery::disk::DiskFilled) -> bool {
    use super::recovery::disk::{Outcome, StageFailure};
    if let Outcome::Failed(StageFailure { error, .. }) = &filled.outcome {
        return matches!(error, crate::density_inset::Halt::Failed(error) if error.is_refusal());
    }
    if let Outcome::Browsed(step) = &filled.outcome {
        return step.chosen.is_none() && !step.bounded && !step.expired;
    }
    filled.solved().is_some_and(|solved| {
        let (winner, limited, refused) = (&solved.winner, solved.limited, solved.refusal());
        winner.is_none()
            && match refused {
                Some(error) => {
                    error.is_reflection() || error.is_solve() && !(limited && filled.changes)
                }
                None => !limited,
            }
    })
}

/// A region relaxation, or, when it could not untangle the surface, the evidence for
/// that refusal: the first region whose faces already intersect each other or an
/// unselected face names their corners. Otherwise the relaxation's own refusal stands.
fn untangled<T>(
    ctx: &RegionContext,
    regions: &[crate::region_context::route::Region],
    budget: &Budget,
    relaxed: Result<T, Fault>,
) -> Result<T, Fault> {
    let error = match relaxed {
        Err(error) if error.reasons() & crate::errors::reason::RELAX_INTERSECTION != 0 => error,
        relaxed => return relaxed,
    };
    for crate::region_context::route::Region { faces, .. } in regions {
        let members: BTreeSet<usize> = faces.iter().copied().collect();
        let found = crate::region_context::untangle::crossing_evidence(
            ctx,
            &members,
            "Relax Patch could not untangle the surface.",
            budget,
        )?;
        if let Some(problem) = found {
            return Err(problem.into());
        }
    }
    Err(error)
}

/// A band's refusal, or the faces of the band that already intersect in the input, when any
/// do: those are the reason to report and repair, as for a disk (`region_disk::crossing_refusal`).
fn crossed_band(ctx: &RegionContext, found: &route::Route, budget: &Budget, halt: Halt) -> Halt {
    if !matches!(&halt, Halt::Failed(fault) if fault.is_refusal() && !fault.is_reflection()) {
        return halt;
    }
    for band in &found.bands {
        let members: BTreeSet<usize> = band.faces.iter().copied().collect();
        // An expired check leaves the established refusal.
        if let Ok(Some(problem)) =
            crate::region_context::untangle::crossing_evidence(ctx, &members, "", budget)
        {
            return problem.into();
        }
    }
    halt
}

/// Fill the first band and its distinct mirrored copies, or take one Density step on it.
#[allow(clippy::too_many_arguments)]
fn band(
    ctx: &RegionContext,
    interrupted: &mut Interruption<'_>,
    request: &FillRequest,
    found: &route::Route,
    maps: &MapsInput,
    slots: Option<&[i32]>,
    browser: Option<&mut DensityBrowser>,
    budget: &Budget,
    finishing: Option<&Finishes<'_>>,
) -> Result<Staged, Halt> {
    let crate::region_context::route::Band { rims: rings, faces } = found
        .bands
        .first()
        .ok_or(Error::Invalid("A band route has no band"))?;
    if faces.is_empty() && request.density.is_some() {
        return Err(Problem::message(EMPTY_BRIDGE).into());
    }
    let rim: Vec<usize> = rings.iter().flatten().copied().collect();
    let own: BTreeSet<usize> = rim.iter().copied().collect();
    let siblings: BTreeMap<BTreeSet<usize>, &Vec<usize>> = found
        .bands
        .iter()
        .map(
            |crate::region_context::route::Band { rims: rings, faces }| {
                (rings.iter().flatten().copied().collect(), faces)
            },
        )
        .collect();
    let mut seen = vec![own.clone()];
    let mut copies = Vec::new();
    let mut masks = Vec::new();
    for crate::region_context::route::ReflectedRim {
        mask,
        images: mapping,
    } in &found.reflected
    {
        let target: BTreeSet<usize> = mapping.values().copied().collect();
        if target == own {
            masks.push(*mask);
        }
        if seen.contains(&target) {
            continue;
        }
        let mirrored = rings
            .iter()
            .map(|ring| {
                ring.iter()
                    .map(|v| mapping.get(v).copied())
                    .collect::<Option<Vec<_>>>()
            })
            .collect::<Option<Vec<_>>>()
            .ok_or(Error::Invalid("A reflected band rim has no vertex map"))?;
        let region = siblings
            .get(&target)
            .ok_or(Error::Invalid("A reflected band has no copy"))?;
        let mut region = (*region).clone();
        region.sort_unstable();
        copies.push(route::BandCopy {
            mask: *mask,
            rims: mirrored,
            faces: region,
        });
        seen.push(target);
    }
    let mut sorted = faces.clone();
    sorted.sort_unstable();
    let band = route::Band {
        rims: rings.clone(),
        faces: sorted,
    };
    let style = route::StyleRequest {
        mode: request.mode.clone(),
        loops: request.loops,
        slots: slots.map(<[i32]>::to_vec),
    };
    // The Density image counts of the band and its copies (`set_density_images`).
    let images = request.density.and_then(|_| {
        let counts: Vec<usize> = found
            .bands
            .iter()
            .map(|crate::region_context::route::Band { faces, .. }| faces.len())
            .collect();
        let total: usize = counts.iter().sum();
        let repeated = faces.len() * counts.len();
        (repeated != 0 && total != repeated).then_some(ImageCounts { total, repeated })
    });
    if let (Some(browser), Some(walk)) = (browser, request.walk) {
        let mut browsed = super::browse_band(
            ctx,
            interrupted,
            browser,
            band,
            copies,
            request.initial.clone(),
            masks,
            request.seam_axes.clone(),
            request.allow_tris,
            request.layers,
            request.relax_boundary,
            request.tangent(),
            maps,
            walk,
            crate::band_recovery::DensityFloor {
                fixed_border: !request.cleanse_border && !request.allow_boundary_adaptation,
                floor: request.density_floor,
            },
            images,
            request.density_area,
            style,
            budget.remaining(),
        )?;
        let refused = browsed.chosen.is_none() && !browsed.bounded && !browsed.expired;
        let finish = match (finishing, browsed.chosen.as_mut()) {
            (Some(finishing), Some(chosen)) => {
                Some(finish_band(ctx, &mut chosen.fill, finishing, budget)?)
            }
            _ => None,
        };
        return Ok(Staged {
            filled: Planned {
                band_browsed: Some(browsed),
                ..Planned::default()
            },
            refusable: refused,
            finish,
        });
    }
    let (scan, density, coarseness, measure) = match request.density {
        Some(DensityRequest { factor, scan }) => (
            scan,
            crate::fill_options::FaceTarget::source(request.search_target(factor, scan, images)),
            Coarseness::Level(crate::fill_options::Level::Spacing(1)),
            Some(crate::band_recovery::DensityMeasure {
                fine_end: request.inset && factor < 1.,
            }),
        ),
        None => (
            Scan::Exact,
            crate::fill_options::FaceTarget::BORDER,
            request.coarseness,
            None,
        ),
    };
    let mut filled = super::fill_band(
        ctx,
        band,
        copies,
        request.initial.clone(),
        masks,
        density,
        coarseness,
        request.seam_axes.clone(),
        request.allow_tris,
        request.inset,
        scan,
        request.layers,
        request.relax_boundary,
        request.tangent(),
        maps,
        measure,
        style,
        budget.remaining(),
    )?;
    let finish = finishing
        .map(|finishing| finish_band(ctx, &mut filled, finishing, budget))
        .transpose()?;
    Ok(Staged {
        filled: Planned {
            band_fill: Some(filled),
            ..Planned::default()
        },
        refusable: false,
        finish,
    })
}

/// Finish a band fill and publish the positions the finish gave it with its own.
fn finish_band(
    ctx: &RegionContext,
    filled: &mut crate::band_recovery::BandFill,
    finishing: &Finishes<'_>,
    budget: &Budget,
) -> Result<Finish, Problem> {
    let phase = filled.composition.context_ref();
    let created = phase
        .origin
        .as_ref()
        .map_or(0, |origin| origin.created.iter().map(Vec::len).sum());
    let records: Vec<FinishRecord> = filled
        .records
        .iter()
        .map(|record| FinishRecord {
            donors: record.faces.iter().copied().collect(),
            slots: filled.choices.slots.clone(),
            selected: record.selected,
        })
        .collect();
    let original: usize = filled.records.iter().map(|record| record.faces.len()).sum();
    let (sizes, surface) = (filled.sizes, filled.surface);
    let moved = filled.moved.clone();
    let mut finish = finishing.run(
        ctx,
        phase,
        moved,
        records,
        surface,
        0,
        Some(crate::density_inset::FaceCounts {
            original,
            made: created,
        }),
        sizes,
        budget,
    )?;
    filled.moved.extend(finish.moved.iter().copied());
    finish.record(
        phase,
        &filled.moved,
        crate::candidate_audit::Evidence(
            crate::recovery_disk::record_parents(&filled.records).collect(),
        ),
        filled.choices.slots.as_deref().unwrap_or_default(),
        budget,
    );
    Ok(finish)
}
