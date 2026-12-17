// SPDX-License-Identifier: CC0-1.0
//! One fill request as Python captured it: its route, then the stage that route resolves
//! to. Python Code Only makes the same decisions in `batch_rebuild.rebuild`.
use super::finished::{Finish, FinishRequest};
use super::{Problem, RegionContext, recovery::disk, route};
use crate::{Point, budget::Budget, errors::Error, surface_projector::SurfaceProjector};
use pyo3::{IntoPyObjectExt, prelude::*};
use std::collections::{BTreeMap, BTreeSet};

/// The operator's request and the status it starts from, as `batch_rebuild.fill_request`
/// writes it.
#[derive(Clone, FromPyObject)]
#[pyo3(from_item_all)]
pub(crate) struct FillRequest {
    pub mode: String,
    pub goal: String,
    pub flat_fallback: bool,
    /// Only Polygon's own shaping sets a projection guide; Python never sends one.
    #[pyo3(default, from_py_with = no_guide)]
    pub guide: Option<SurfaceProjector>,
    pub cleanse_border: bool,
    pub allow_boundary_adaptation: bool,
    pub allow_hidden_border: bool,
    /// Allow Material Boundary Changes: plan a refused request again without material borders.
    pub material_changes: bool,
    /// Rim positions prepared as explicit coordinates.
    pub initial: Vec<(usize, Point)>,
    pub prepared: bool,
    pub layers: usize,
    pub relax_boundary: bool,
    pub tangent_surroundings: Option<bool>,
    pub finish_relax: bool,
    pub allow_tris: bool,
    pub seam_axes: Vec<usize>,
    pub loops: Option<usize>,
    pub coarse_spacing: usize,
    pub coarse_auto: bool,
    pub guided: bool,
    /// The Density factor and scan.
    pub density: Option<(f64, i32)>,
    pub inset: bool,
    pub density_area: Option<f64>,
    pub density_floor: f64,
    /// The source count and offset a previous fill recorded for Density.
    pub density_recovery: Option<(i64, i64)>,
    pub hidden_border_used: bool,
    /// Development recording of band relaxation steps.
    pub recording: bool,
    /// A Denser or Looser step: station, scan and the known station.
    pub walk: Option<(f64, i32, Option<f64>)>,
    /// Measure a Density request against the faces around the selection, so the
    /// requested density matches its surroundings (Topopatch on Original Surface).
    pub density_reference: bool,
    /// Repair Intersections: repair crossing source faces before planning the fill, and
    /// measure the Density reference on the source as selected.
    pub repair_intersections: bool,
    /// What the operator asks of the fill it publishes; without it the fill is not
    /// finished here.
    pub finish: Option<super::finished::FinishRequest>,
}

/// Python never sends a projection guide; `FillRequest` takes none from it.
fn no_guide(_: &Bound<'_, PyAny>) -> PyResult<Option<SurfaceProjector>> {
    Err(pyo3::exceptions::PyValueError::new_err(
        "A fill request cannot carry a projection guide",
    ))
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
            || self.density.is_some_and(|(factor, scan)| {
                !factor.is_finite() || factor <= 0. || !(-1..=1).contains(&scan)
            })
            || self.walk.is_some_and(|(station, scan, _)| {
                !station.is_finite() || station <= 0. || !matches!(scan, -1 | 1)
            })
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
            goal: self.goal.clone(),
            flat_fallback: self.flat_fallback,
            relax: self.finish_relax,
            coarse_spacing: self.coarse_spacing,
            automatic: self.coarse_auto,
            guided: self.guided,
            axes: self.seam_axes.clone(),
            layers: self.layers,
            move_boundary: self.relax_boundary,
            tangent: self.tangent_surroundings,
            density: self.density,
            inset: self.inset,
            cleanse: self.cleanse_border,
            adapt: self.allow_boundary_adaptation,
            prepared: self.prepared,
            moved_rim: !self.initial.is_empty(),
            allow_tris: self.allow_tris,
            guide: self.guide.clone(),
            density_area: self.density_area,
            hidden_join: self.hidden_border_used,
            floor: self.density_floor,
            walk: self.walk,
        }
    }

    /// The target a band fill searches for a Density factor
    /// (`ProjectionStatus.density_search_target`).
    fn search_target(&self, factor: f64, scan: i32, images: Option<(usize, usize)>) -> f64 {
        let (original, offset, denominator) = match (self.density_recovery, images) {
            (None, None) => return factor,
            (None, Some((total, repeated))) => (total as i64, 0, repeated as f64),
            (Some((original, offset)), images) => (
                original,
                offset,
                images.map_or((original - offset) as f64, |(_, repeated)| repeated as f64),
            ),
        };
        let count = crate::density_inset::target_count(original.max(0) as usize, factor, scan);
        ((count - offset as f64) / denominator).max(1e-12)
    }
}

/// A request's resolved route and the outcome of the stage it resolved to: the band
/// fill or step, the band or region relaxation, or the disk fill. `failure` is the
/// exception that ended that stage; Python raises it where it reports that stage. With
/// the route's goal refusal neither is set. Without a route, `failure` is the exception
/// that ended route resolution.
///
/// With Allow Material Boundary Changes, a request that keeps material borders and is
/// refused is planned again without them: `unconstrained` is that second outcome, which
/// Python publishes when it reports the first as a refusal.
///
/// `density` is the Density factor the fill searched for and its unit face area when
/// the request was measured against its surroundings. `finish` is the finishing stage
/// of the published fill (`region_finish.rs`).
#[pyclass(frozen, get_all, module = "_analysis")]
#[derive(Default)]
pub(crate) struct Filled {
    pub route: Option<Py<route::Route>>,
    pub band_relaxation: Option<Py<PyAny>>,
    pub regions_relaxation: Option<Py<PyAny>>,
    pub band_fill: Option<Py<PyAny>>,
    pub band_browsed: Option<Py<PyAny>>,
    pub disk_fill: Option<Py<PyAny>>,
    pub failure: Option<Py<PyAny>>,
    pub unconstrained: Option<Py<Filled>>,
    /// Count target, unit face area and conversion from count ratios to displayed Density.
    pub density: Option<(f64, f64, f64)>,
    pub finish: Option<Py<super::finished::Finish>>,
    /// The source vertices Repair Intersections moved before the fill was planned.
    pub repaired: Vec<(usize, Point)>,
    /// Why Repair Intersections left the source as it was; the fill went ahead anyway.
    pub unrepaired: Option<Py<PyAny>>,
}

const EMPTY_BRIDGE: &str = "An empty bridge has no original face count for Density. Choose Adaptive Fill and adjust Coarseness.";

/// Resolve the route of `request` and run the stage it resolves to; with Allow Material
/// Boundary Changes, plan a refused request again without its material borders
/// (`patch_plan.rebuild` under Python Code Only).
#[allow(clippy::too_many_arguments)]
pub(crate) fn fill(
    ctx: &RegionContext,
    py: Python<'_>,
    request: FillRequest,
    select_mode: (bool, bool, bool),
    maps: &Bound<'_, PyAny>,
    material_slots: Option<Bound<'_, PyAny>>,
    browser: Option<PyRefMut<'_, crate::density_inset::DensityBrowser>>,
    seconds: Option<f64>,
) -> PyResult<Filled> {
    request.validate()?;
    if !crate::budget::valid_seconds(seconds) || request.walk.is_some() != browser.is_some() {
        return Err(Error::Invalid("Invalid fill request").into());
    }
    let budget = Budget::start(seconds);
    let repair = if request.repair_intersections {
        repair(ctx, py, maps, &budget)?
    } else {
        Repair::default()
    };
    // Relax without surroundings publishes the repair alone (`plan_patch` under Python
    // Code Only).
    if !repair.moved.is_empty()
        && request.mode == "RELAX"
        && request.layers == 0
        && !request.relax_boundary
    {
        return Ok(Filled {
            repaired: repair.moved,
            ..Filled::default()
        });
    }
    let (work, work_maps) = match &repair.source {
        Some((repaired, maps)) => (repaired, maps.bind(py).clone()),
        None => (ctx, maps.clone()),
    };
    let stamp = |filled: Filled| Filled {
        repaired: repair.moved.clone(),
        unrepaired: repair.refusal.as_ref().map(|error| error.clone_ref(py)),
        ..filled
    };
    let filled = planned(
        work,
        ctx,
        py,
        request.clone(),
        select_mode,
        &work_maps,
        material_slots,
        browser,
        &budget,
        &stamp,
    );
    if !request.repair_intersections {
        return filled;
    }
    // A refused plan still reports the repair it was planned on.
    match filled {
        Err(error) if refusal(py, error.value(py).as_any()) => Ok(stamp(Filled {
            failure: Some(error.into_value(py).into_any()),
            ..Filled::default()
        })),
        filled => filled,
    }
}

/// `fill` on `ctx`, the repaired source when Repair Intersections moved it; `measured`
/// is the source as the user selected it, which the Density reference is measured on.
#[allow(clippy::too_many_arguments)]
fn planned(
    ctx: &RegionContext,
    measured: &RegionContext,
    py: Python<'_>,
    request: FillRequest,
    select_mode: (bool, bool, bool),
    maps: &Bound<'_, PyAny>,
    material_slots: Option<Bound<'_, PyAny>>,
    browser: Option<PyRefMut<'_, crate::density_inset::DensityBrowser>>,
    budget: &Budget,
    stamp: &dyn Fn(Filled) -> Filled,
) -> PyResult<Filled> {
    let retry = request.material_changes && material_slots.is_some();
    let strict = attempt(
        ctx,
        measured,
        py,
        request.clone(),
        select_mode,
        maps,
        material_slots,
        browser,
        budget,
    );
    if !retry {
        return strict.map(|(filled, _)| stamp(filled));
    }
    let strict = match strict {
        Ok((filled, false)) => return Ok(stamp(filled)),
        Ok((filled, true)) => filled,
        Err(error) if refusal(py, error.value(py).as_any()) => Filled {
            failure: Some(error.into_value(py).into_any()),
            ..Filled::default()
        },
        Err(error) => return Err(error),
    };
    // The second plan starts a Density walk afresh, as a new request would.
    let fresh = request
        .walk
        .map(|_| Bound::new(py, crate::density_inset::DensityBrowser::default()))
        .transpose()?;
    let unconstrained = match attempt(
        ctx,
        measured,
        py,
        request,
        select_mode,
        maps,
        None,
        fresh.as_ref().map(Bound::borrow_mut),
        budget,
    ) {
        Ok((filled, _)) => filled,
        Err(error) => Filled {
            failure: Some(error.into_value(py).into_any()),
            ..Filled::default()
        },
    };
    Ok(stamp(Filled {
        unconstrained: Some(Py::new(py, stamp(unconstrained))?),
        ..strict
    }))
}

/// Repair Intersections before the fill (`plan_patch` under Python Code Only): the moved
/// source vertices, or the refusal that left the source as it was, and the repaired
/// source with its mirror constraints.
#[derive(Default)]
struct Repair {
    moved: Vec<(usize, Point)>,
    refusal: Option<Py<PyAny>>,
    source: Option<(RegionContext, Py<PyAny>)>,
}

fn repair(
    ctx: &RegionContext,
    py: Python<'_>,
    maps: &Bound<'_, PyAny>,
    budget: &Budget,
) -> PyResult<Repair> {
    let members = py
        .detach(|| repair_members(ctx, budget))
        .map_err(|problem| problem.exception(py))?;
    if members.is_empty() {
        return Ok(Repair::default());
    }
    // A repair-only Relax returns before routing, which normally validates the maps.
    let owned = crate::source_constraints::read_maps(
        py,
        maps,
        &ctx.mesh.topology,
        ctx.flags.hidden_vertices.len(),
        budget,
    )?;
    let repaired = (|| -> PyResult<Vec<(usize, Point)>> {
        let moved = super::report(
            py,
            py.detach(|| super::untangle::smooth(ctx, &members, budget)),
        )?;
        if owned.is_empty() || moved.is_empty() {
            return Ok(moved);
        }
        let owner = py.detach(|| {
            crate::source_constraints::SourceConstraints::from_owned(ctx, owned.clone(), budget)
        })?;
        // The complete reflected repair, refused if it still crosses or collapses a face.
        let moved = owner.project(py, moved, true, true, budget.remaining())?;
        if !moved.is_empty()
            && !super::report(
                py,
                py.detach(|| super::untangle::validate(ctx, &moved, budget)),
            )?
        {
            return Err(Problem::vertices(
                "The mirrored repair still intersects or collapses a face.",
                moved.iter().map(|&(v, _)| v),
            )
            .exception(py));
        }
        Ok(moved)
    })();
    match repaired {
        Ok(moved) if moved.is_empty() => Ok(Repair::default()),
        Ok(moved) => {
            let repaired = ctx.with_mesh(&ctx.mesh.updated(&moved)?)?;
            let maps = if owned.is_empty() {
                maps.clone().unbind()
            } else {
                Py::new(
                    py,
                    py.detach(|| {
                        crate::source_constraints::SourceConstraints::from_owned(
                            &repaired, owned, budget,
                        )
                    })?,
                )?
                .into_any()
            };
            Ok(Repair {
                moved,
                refusal: None,
                source: Some((repaired, maps)),
            })
        }
        // The allowance permits a repair; its refusal must not cost a fill that planning
        // can make from the selection as it is.
        Err(error) if refusal(py, error.value(py).as_any()) => Ok(Repair {
            refusal: Some(error.into_value(py).into_any()),
            ..Repair::default()
        }),
        Err(error) => Err(error),
    }
}

/// The faces Repair Intersections may move: those a selected closed edge loop encloses
/// (bands, else regions with holes), or the selected faces.
fn repair_members(ctx: &RegionContext, budget: &Budget) -> Result<Vec<usize>, Problem> {
    let selected = || {
        (0..ctx.flags.selected_faces.len())
            .filter(|&f| ctx.flags.selected_faces[f] != 0)
            .collect()
    };
    if !route::edges_close_selection(ctx) {
        return Ok(selected());
    }
    let faces: BTreeSet<usize> = match super::bands::selected(ctx, budget, true) {
        Ok((Some(bands), _)) => bands
            .iter()
            .flat_map(|(_, faces)| faces.iter().copied())
            .collect(),
        Ok((None, _)) => match super::selection::selected(ctx, true, false, true, budget) {
            Ok(resolved) => resolved
                .iter()
                .flat_map(|(_, faces)| faces.iter().copied())
                .collect(),
            Err(problem) if route::refusal(&problem) => return Ok(selected()),
            Err(problem) => return Err(problem),
        },
        Err(problem) if route::refusal(&problem) => return Ok(selected()),
        Err(problem) => return Err(problem),
    };
    Ok(faces.into_iter().collect())
}
/// Whether Python reports `error` as a refusal (`geometry.CircleRetry`) rather than a
/// time limit or an internal failure.
fn refusal(_py: Python<'_>, error: &Bound<'_, PyAny>) -> bool {
    error.is_instance_of::<crate::errors::SolveError>()
        || error.is_instance_of::<crate::errors::ReflectionError>()
}

/// One plan of `request`: its route and stage, and whether Python may report the
/// outcome as a refusal.
#[allow(clippy::too_many_arguments)]
fn attempt(
    ctx: &RegionContext,
    measured: &RegionContext,
    py: Python<'_>,
    mut request: FillRequest,
    select_mode: (bool, bool, bool),
    maps: &Bound<'_, PyAny>,
    material_slots: Option<Bound<'_, PyAny>>,
    browser: Option<PyRefMut<'_, crate::density_inset::DensityBrowser>>,
    budget: &Budget,
) -> PyResult<(Filled, bool)> {
    let slots =
        |slots: &Option<Bound<'_, PyAny>>| -> PyResult<Option<pyo3::buffer::PyBuffer<i32>>> {
            slots.as_ref().map(pyo3::buffer::PyBuffer::get).transpose()
        };
    let requested_goal = request.goal.clone();
    let found = ctx.route(
        py,
        &request.mode,
        &request.goal,
        request.flat_fallback,
        select_mode,
        (
            request.guide.is_some(),
            request.cleanse_border,
            request.allow_hidden_border,
            request.prepared,
            request.layers,
            request.relax_boundary,
            request.density.is_some(),
        ),
        maps,
        slots(&material_slots)?,
        budget.remaining(),
    )?;
    // The route's decisions: a taken border permits no further border changes, a Flat
    // fallback drops material curves and a decided goal replaces the requested one.
    if found.cleansed.is_some() || found.hidden_join {
        request.cleanse_border = false;
        request.allow_boundary_adaptation = false;
    }
    request.hidden_border_used |= found.hidden_join;
    let material_slots = if found.drop_materials {
        None
    } else {
        material_slots
    };
    if let Some(refused) = &found.refusal {
        let refused = refusal(py, refused.bind(py));
        return Ok((
            Filled {
                route: Some(Py::new(py, found)?),
                ..Filled::default()
            },
            refused,
        ));
    }
    if let Some(goal) = &found.goal {
        request.goal = goal.0.clone();
    }
    let reference = if request.density_reference && requested_goal == "ORIGINAL" {
        reference(measured, py, &mut request, &found, budget)?
    } else {
        None
    };
    let outcome = stage(
        ctx,
        py,
        &request,
        &requested_goal,
        &found,
        maps,
        slots(&material_slots)?,
        browser,
        budget,
        reference,
    );
    let (outcome, refused, finish) = match outcome {
        Ok(result) => result,
        Err(error) => {
            let refused = refusal(py, error.value(py).as_any());
            (
                Filled {
                    failure: Some(error.into_value(py).into_any()),
                    ..Filled::default()
                },
                refused,
                None,
            )
        }
    };
    Ok((
        Filled {
            route: Some(Py::new(py, found)?),
            density: reference.map(|r| (r.factor, r.area / r.scale, r.scale)),
            finish: finish.map(|finish| Py::new(py, finish)).transpose()?,
            ..outcome
        },
        refused,
    ))
}

/// Measure a Density request against the faces around the selection
/// (`patch_operator.PatchOperation.plan_patch` under Python Code Only): the station
/// scales by the surroundings' face area, and the request, its step and the known
/// station take the face-count target that scale gives.
fn reference(
    ctx: &RegionContext,
    py: Python<'_>,
    request: &mut FillRequest,
    found: &route::Route,
    budget: &Budget,
) -> PyResult<Option<Reference>> {
    let Some((station, scan)) = request.density else {
        return Ok(None);
    };
    let active: BTreeSet<usize> = match found.kind.as_str() {
        "BAND" => found
            .bands
            .iter()
            .flat_map(|band| band.1.iter().copied())
            .collect(),
        "RELAX" | "ROUTED" => return Ok(None),
        _ => found
            .images
            .iter()
            .flat_map(|image| image.1.iter().copied())
            .collect(),
    };
    let Some((source, area)) = py.detach(|| ctx.surrounding_density(active.clone(), budget))?
    else {
        return Ok(None);
    };
    let count = active.len();
    let scale = area * count as f64 / source;
    let factor = count_target(station, scale, count, scan == 0);
    request.density = Some((factor, scan));
    request.density_area = Some(area / scale);
    if let Some(walk) = &mut request.walk {
        walk.0 = factor;
        walk.2 = walk.2.map(|known| count_target(known, scale, count, false));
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
    py: Python<'_>,
    request: &FillRequest,
    requested_goal: &str,
    found: &route::Route,
    maps: &Bound<'_, PyAny>,
    slots: Option<pyo3::buffer::PyBuffer<i32>>,
    browser: Option<PyRefMut<'_, crate::density_inset::DensityBrowser>>,
    budget: &Budget,
    reference: Option<Reference>,
) -> PyResult<(Filled, bool, Option<Finish>)> {
    let finishing = request.finish.as_ref().map(|finish| Finishes {
        request: finish,
        reference,
        original_disabled: found.goal.as_ref().is_some_and(|goal| goal.4),
        scan: request.density.map_or(0, |density| density.1),
        inset: request.inset,
    });
    let regions = || -> Vec<(Vec<usize>, BTreeSet<usize>)> {
        found
            .regions
            .iter()
            .map(|(ring, faces)| (ring.clone(), faces.iter().copied().collect()))
            .collect()
    };
    match found.kind.as_str() {
        // The band and its surroundings relax in one call.
        "BAND" if request.mode == "RELAX" => ctx
            .relax_band_complete(
                py,
                found.bands.clone(),
                maps,
                request.initial.clone(),
                requested_goal,
                request.recording,
                request.layers,
                request.relax_boundary,
                requested_goal != "FLAT",
                budget.remaining(),
            )?
            .into_py_any(py)
            .map(|relaxed| {
                (
                    Filled {
                        band_relaxation: Some(relaxed),
                        ..Filled::default()
                    },
                    false,
                    None,
                )
            }),
        "BAND" => band(
            ctx,
            py,
            request,
            found,
            maps,
            slots,
            browser,
            budget,
            finishing.as_ref(),
        ),
        // A face-stepped outline: its regions follow existing edges, not the selection.
        "ROUTED" => untangled(
            ctx,
            py,
            &found.regions,
            budget,
            ctx.relax_complete(
                py,
                regions(),
                Vec::new(),
                maps,
                requested_goal,
                None,
                request.layers,
                request.relax_boundary,
                request.tangent(),
                budget.remaining(),
                true,
            ),
        )?
        .into_py_any(py)
        .map(|relaxed| {
            (
                Filled {
                    regions_relaxation: Some(relaxed),
                    ..Filled::default()
                },
                false,
                None,
            )
        }),
        "RELAX" => untangled(
            ctx,
            py,
            &found.regions,
            budget,
            ctx.relax_complete(
                py,
                regions(),
                request.initial.clone(),
                maps,
                &request.goal,
                request.guide.as_ref(),
                request.layers,
                request.relax_boundary,
                request.tangent(),
                budget.remaining(),
                false,
            ),
        )?
        .into_py_any(py)
        .map(|relaxed| {
            (
                Filled {
                    regions_relaxation: Some(relaxed),
                    ..Filled::default()
                },
                false,
                None,
            )
        }),
        _ => {
            let mut filled = ctx.fill_disk(
                py,
                found.regions.clone(),
                found.images.clone(),
                maps,
                slots,
                request.disk(),
                browser,
                budget.remaining(),
            )?;
            let refused = disk_refused(py, &filled);
            let finish = match &finishing {
                Some(finishing) => super::recovery::disk::finish(
                    ctx,
                    py,
                    &mut filled,
                    budget,
                    |source, phase, moved, records, surface, disabled, counts, sizes| {
                        finishing.run(
                            source, phase, moved, records, surface, disabled, counts, sizes, budget,
                        )
                    },
                )?,
                None => None,
            };
            Ok((
                Filled {
                    disk_fill: Some(filled.into_py_any(py)?),
                    ..Filled::default()
                },
                refused,
                finish,
            ))
        }
    }
}

/// The finishing stage a request asks for, with what its route and Density
/// measurement decided (`region_finish.rs`).
struct Finishes<'a> {
    request: &'a FinishRequest,
    reference: Option<Reference>,
    original_disabled: bool,
    scan: i32,
    inset: bool,
}

/// One record of a composed fill to finish: its donor faces, the material slots of its
/// created faces and whether it is the user's copy.
pub(crate) type FinishRecord = (BTreeSet<usize>, Option<Vec<i32>>, bool);

impl Finishes<'_> {
    /// Finish the fill composed on `phase` from `source`. `counts` are its original and
    /// created face counts and `sizes` its face sizes before and after, for Density.
    #[allow(clippy::too_many_arguments)]
    fn run(
        &self,
        source: &RegionContext,
        phase: &RegionContext,
        moved: Vec<(usize, crate::Point)>,
        records: Vec<FinishRecord>,
        surface: (Option<(f64, f64)>, bool),
        disabled: bool,
        counts: Option<(usize, usize)>,
        sizes: Option<((f64, f64), (f64, f64))>,
        budget: &Budget,
    ) -> Result<Finish, super::Problem> {
        let density = self.reference.map(|reference| {
            // `ProjectionStatus.fitted_density` before the reference is recorded.
            let target = match counts {
                Some((original, made)) if self.inset && original > 0 && self.scan != 0 => {
                    made as f64 / original as f64 * reference.scale
                }
                _ => reference.station,
            };
            super::finished::DensityCheck {
                reference: (reference.scale, target, reference.area),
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
                original_disabled: self.original_disabled || disabled,
                surface,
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
fn disk_refused(py: Python<'_>, filled: &super::recovery::disk::DiskFilled) -> bool {
    if let Some((_, error)) = &filled.6 {
        return refusal(py, error.bind(py));
    }
    if let Some((chosen, bounded, _, _, _, _, expired, _)) = &filled.5 {
        return chosen.is_none() && !bounded && !expired;
    }
    filled.4.as_ref().is_some_and(|solved| {
        let (winner, limited, refused) = (&solved.0, solved.1, &solved.3);
        winner.is_none()
            && match refused {
                Some(error) => {
                    let error = error.bind(py);
                    error.is_instance_of::<crate::errors::ReflectionError>()
                        || error.is_instance_of::<crate::errors::SolveError>()
                            && !(limited && filled.3)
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
    py: Python<'_>,
    regions: &[(Vec<usize>, Vec<usize>)],
    budget: &Budget,
    relaxed: PyResult<T>,
) -> PyResult<T> {
    let error = match relaxed {
        Err(error)
            if crate::errors::reasons(py, &error) & crate::errors::reason::RELAX_INTERSECTION
                != 0 =>
        {
            error
        }
        relaxed => return relaxed,
    };
    for (_, faces) in regions {
        let members: BTreeSet<usize> = faces.iter().copied().collect();
        let found = py.detach(|| {
            crate::region_context::untangle::crossing_evidence(
                ctx,
                &members,
                "Relax Patch could not untangle the surface.",
                budget,
            )
        })?;
        if let Some(problem) = found {
            return Err(problem.exception(py));
        }
    }
    Err(error)
}

/// Fill the first band and its distinct mirrored copies, or take one Density step on it.
#[allow(clippy::too_many_arguments)]
fn band(
    ctx: &RegionContext,
    py: Python<'_>,
    request: &FillRequest,
    found: &route::Route,
    maps: &Bound<'_, PyAny>,
    slots: Option<pyo3::buffer::PyBuffer<i32>>,
    browser: Option<PyRefMut<'_, crate::density_inset::DensityBrowser>>,
    budget: &Budget,
    finishing: Option<&Finishes<'_>>,
) -> PyResult<(Filled, bool, Option<Finish>)> {
    let (rings, faces) = found
        .bands
        .first()
        .ok_or(Error::Invalid("A band route has no band"))?;
    if faces.is_empty() && request.density.is_some() {
        return Err(super::Problem::message(EMPTY_BRIDGE).exception(py));
    }
    let rim: Vec<usize> = rings.iter().flatten().copied().collect();
    let own: BTreeSet<usize> = rim.iter().copied().collect();
    let siblings: BTreeMap<BTreeSet<usize>, &Vec<usize>> = found
        .bands
        .iter()
        .map(|(rings, faces)| (rings.iter().flatten().copied().collect(), faces))
        .collect();
    let mut seen = vec![own.clone()];
    let mut copies = Vec::new();
    let mut masks = Vec::new();
    for (mask, pairs) in &found.reflected {
        let mapping: BTreeMap<usize, usize> = pairs.iter().copied().collect();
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
        copies.push((*mask, mirrored, region));
        seen.push(target);
    }
    let mut sorted = faces.clone();
    sorted.sort_unstable();
    let band = (rings.clone(), sorted);
    let style = (request.mode.clone(), request.loops, slots);
    // The Density image counts of the band and its copies (`set_density_images`).
    let images = request.density.and_then(|_| {
        let counts: Vec<usize> = found.bands.iter().map(|(_, faces)| faces.len()).collect();
        let total: usize = counts.iter().sum();
        let repeated = faces.len() * counts.len();
        (repeated != 0 && total != repeated).then_some((total, repeated))
    });
    if let (Some(browser), Some(walk)) = (browser, request.walk) {
        let browsed = ctx.browse_band(
            py,
            browser,
            band,
            copies,
            request.initial.clone(),
            masks,
            &request.goal,
            request.seam_axes.clone(),
            request.allow_tris,
            request.finish_relax,
            request.layers,
            request.relax_boundary,
            request.tangent(),
            maps,
            walk,
            (
                !request.cleanse_border && !request.allow_boundary_adaptation,
                request.density_floor,
            ),
            images,
            style,
            budget.remaining(),
        )?;
        let mut browsed = browsed;
        let (stopless, bounded, expired) = (browsed.0.is_none(), browsed.1, browsed.6);
        let finish = match (finishing, browsed.0.as_mut()) {
            (Some(finishing), Some((_, filled))) => {
                Some(finish_band(ctx, py, filled, finishing, budget)?)
            }
            _ => None,
        };
        return Ok((
            Filled {
                band_browsed: Some(browsed.into_py_any(py)?),
                ..Filled::default()
            },
            stopless && !bounded && !expired,
            finish,
        ));
    }
    let (scan, density, measure) = match request.density {
        Some((factor, scan)) => (
            scan,
            request.search_target(factor, scan, images),
            Some((request.inset && factor < 1., factor)),
        ),
        None if request.coarse_auto => (0, 1., None),
        None => (0, 1. / request.coarse_spacing.max(1) as f64, None),
    };
    let mut filled = ctx.fill_band(
        py,
        band,
        copies,
        request.initial.clone(),
        masks,
        density,
        &request.goal,
        request.seam_axes.clone(),
        request.allow_tris,
        request.inset,
        scan,
        request.finish_relax,
        request.layers,
        request.relax_boundary,
        request.tangent(),
        maps,
        measure,
        style,
        budget.remaining(),
    )?;
    let finish = finishing
        .map(|finishing| finish_band(ctx, py, &mut filled, finishing, budget))
        .transpose()?;
    Ok((
        Filled {
            band_fill: Some(filled.into_py_any(py)?),
            ..Filled::default()
        },
        false,
        finish,
    ))
}

/// Finish a band fill and publish the positions Relax Interior gave it with its own.
fn finish_band(
    ctx: &RegionContext,
    py: Python<'_>,
    filled: &mut crate::disk_input::recovery::BandFill,
    finishing: &Finishes<'_>,
    budget: &Budget,
) -> PyResult<Finish> {
    let phase = &filled.0.6;
    let created = phase
        .origin
        .as_ref()
        .map_or(0, |origin| origin.created.iter().map(Vec::len).sum());
    let records: Vec<FinishRecord> = filled
        .2
        .iter()
        .map(|record| {
            (
                record.1.iter().copied().collect(),
                filled.6.1.clone(),
                record.7,
            )
        })
        .collect();
    let original: usize = filled.2.iter().map(|record| record.1.len()).sum();
    let sizes = filled.3;
    let moved = filled.1.clone();
    let mut finish = py
        .detach(|| {
            finishing.run(
                ctx,
                phase,
                moved,
                records,
                (None, false),
                false,
                Some((original, created)),
                sizes,
                budget,
            )
        })
        .map_err(|problem| problem.exception(py))?;
    filled.1.extend(finish.moved.iter().copied());
    finish.record(
        phase,
        &filled.1,
        crate::candidate_audit::Evidence(
            crate::candidate_audit::Journal::parents(&filled.2).collect(),
        ),
        filled.6.1.as_deref().unwrap_or_default(),
        budget,
    );
    Ok(finish)
}
