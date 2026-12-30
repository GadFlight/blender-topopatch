// SPDX-License-Identifier: CC0-1.0
//! A disk fill after its route: the mirror images it may be planned from, tried in their
//! canonical order, each with its whole regions selected, its material check and its border
//! search; or one Density step from its selected image. Python Code Only runs the same
//! decisions in `batch_rebuild.rebuild` and `batch_rebuild.fill_disk`.
use super::{Attempt, Browsed, RecoverySearch, Refusal, Solved, browse, mixed_faces};
use crate::fill_options::{Coarseness, Loops};
use crate::py_errors::PyResult;
use crate::{
    budget::Budget,
    density_inset::{DensityBrowser, Halt, Interruption},
    errors::{Error, Fault},
    py_fill::SignalCheck,
    region_context::{Prepared, Problem, RegionContext, images},
    source_constraints::Maps,
};
use pyo3::prelude::*;
use std::collections::BTreeSet;

/// How a disk is filled once its route is resolved: the interior style, its finishing,
/// the Density request and the border changes the route still permits.
pub(crate) struct DiskRequest {
    pub mode: String,
    pub loops: Loops,
    pub coarseness: Coarseness,
    pub axes: Vec<usize>,
    pub layers: usize,
    pub move_boundary: bool,
    pub tangent: bool,
    /// The Density factor and scan.
    pub density: Option<crate::density_inset::DensityRequest>,
    pub inset: bool,
    pub cleanse: bool,
    pub adapt: bool,
    /// A prepared rim (Circle, Polygon) has no source of its own to compare with.
    pub prepared: bool,
    /// Shape preparation already moved the rim.
    pub moved_rim: bool,
    pub allow_tris: bool,
    pub density_area: Option<f64>,
    pub hidden_join: bool,
    /// The Density floor the status already holds.
    pub floor: f64,
    /// A Denser or Looser step from this station, scan and known station.
    pub walk: Option<crate::density_inset::WalkRequest>,
}

/// The images a disk was planned from, the whole-region selection it was planned on when
/// that differs from the user's, the unselected faces its regions took in, whether border
/// changes were searched, and its outcome.
pub(crate) struct DiskFilled {
    pub images: Vec<images::Image>,
    pub selection: Option<Prepared>,
    pub absorbed: Option<Absorbed>,
    pub changes: bool,
    pub outcome: Outcome,
}

/// How a disk fill ended: its search, its Density step, or the stage and exception that
/// ended it.
pub(crate) enum Outcome {
    Solved(Solved),
    Browsed(Browsed),
    Failed(StageFailure),
}

/// The stage that ended a disk fill and why.
pub(crate) struct StageFailure {
    pub stage: &'static str,
    pub error: Halt,
}

/// `StageFailure` as Python receives it, with its exception.
#[pyclass(name = "StageFailure", frozen, get_all, module = "_analysis")]
pub(crate) struct FailedStage {
    pub stage: &'static str,
    pub error: Py<PyAny>,
}

crate::py_errors::traversed!(FailedStage: error);

/// The selected faces a disk's regions took in that the user had not selected, of all the
/// faces they select.
#[pyclass(frozen, get_all, skip_from_py_object, module = "_analysis")]
#[derive(Clone, Copy)]
pub(crate) struct Absorbed {
    pub taken: usize,
    pub selected: usize,
}

/// A disk fill as Python receives it (`DiskFilled`): exactly one of `solved`, `browsed` and
/// `failure` is set.
#[pyclass(frozen, get_all, module = "_analysis")]
pub(crate) struct DiskFill {
    pub images: Vec<Py<crate::region_context::PyImage>>,
    pub selection: Option<Py<crate::region_context::PyRegionContext>>,
    pub absorbed: Option<Absorbed>,
    pub changes: bool,
    pub solved: Option<Py<super::SolvedSearch>>,
    pub browsed: Option<Py<super::DensityStep>>,
    pub failure: Option<Py<FailedStage>>,
}

crate::py_errors::traversed!(DiskFill: solved, browsed, failure);

impl DiskFilled {
    /// This fill as Python receives it. `interruption` holds the exception that
    /// interrupted a Density step's walk, when one did: it is the stage's exception.
    pub(crate) fn into_python<'py>(
        self,
        py: Python<'py>,
        interruption: &mut SignalCheck,
    ) -> PyResult<Bound<'py, DiskFill>> {
        let (mut solved, mut browsed, mut failure) = (None, None, None);
        match self.outcome {
            Outcome::Solved(search) => solved = Some(search.into_pyobject(py)?.unbind()),
            Outcome::Browsed(step) => browsed = Some(step.into_pyobject(py)?.unbind()),
            Outcome::Failed(StageFailure { stage, error }) => {
                let error = interruption.exception(py, error);
                failure = Some(Py::new(py, FailedStage { stage, error })?);
            }
        }
        Ok(Bound::new(
            py,
            DiskFill {
                images: self
                    .images
                    .into_iter()
                    .map(|image| Py::new(py, crate::region_context::PyImage(image)))
                    .collect::<pyo3::PyResult<_>>()?,
                selection: self
                    .selection
                    .map(|ctx| Py::new(py, crate::region_context::PyRegionContext(ctx)))
                    .transpose()?,
                absorbed: self.absorbed,
                changes: self.changes,
                solved,
                browsed,
                failure,
            },
        )?)
    }
}

impl DiskFilled {
    pub(crate) fn solved(&self) -> Option<&Solved> {
        match &self.outcome {
            Outcome::Solved(solved) => Some(solved),
            _ => None,
        }
    }
}

const MOVED_RIM: &str = "This fill can preserve the material boundaries only with the original patch border positions. The border has already moved during shape preparation.";

/// Fill a disk resolved to `regions` and their `images`.
///
/// A disk on one side of a mirror plane, whose reflection lies exactly on another
/// selected image, is planned from a fixed image: the one on the positive side of every
/// mirror axis comes first, so the result does not depend on which one the user selected.
/// Corner-order triangulation and relaxation are not mirror-exact either, so the other
/// images follow in turn when it is refused. When every image is refused, the selected
/// image's refusal is reported. A Density step plans each of its targets the same way
/// (`browse`), whose walk asks `interrupted` once per density interval.
#[allow(clippy::too_many_arguments)]
pub(crate) fn fill(
    ctx: &RegionContext,
    interrupted: &mut Interruption<'_>,
    regions: Vec<crate::region_context::route::Region>,
    images: Vec<images::Image>,
    maps: Maps,
    slots: Option<Vec<i32>>,
    request: &DiskRequest,
    browser: Option<&mut DensityBrowser>,
    budget: &Budget,
) -> Result<DiskFilled, Fault> {
    if images.is_empty() {
        return Err(Error::Invalid("A disk fill has no image").into());
    }
    let others = mirrored_primaries(ctx, &images);
    let order = if others.is_empty() {
        vec![0]
    } else {
        canonical_order(ctx, &images, others)
    };
    if let (Some(browser), Some(walk)) = (browser, request.walk) {
        return step(
            ctx,
            interrupted,
            &regions,
            &images,
            order,
            &maps,
            &slots,
            request,
            browser,
            walk,
            budget,
        );
    }
    if order.len() == 1 {
        let filled = match plan(ctx, regions, images, &slots, request)? {
            Ok(planned) => search(ctx, planned, &maps, &slots, request, budget),
            Err(refused) => refused,
        };
        return crossing_refusal(ctx, filled, budget);
    }
    let mut first = None;
    for index in order {
        let Some(ImagePlan { regions, images }) =
            image_plan(ctx, index, &regions, &images, &maps, budget)?
        else {
            continue;
        };
        let filled = match plan(ctx, regions, images, &slots, request)? {
            Ok(planned) => search(ctx, planned, &maps, &slots, request, budget),
            Err(refused) => refused,
        };
        let next = match &filled.outcome {
            Outcome::Solved(solved) => next_image(Ok(solved), index == 0, filled.changes, budget),
            Outcome::Failed(StageFailure {
                error: Halt::Failed(error),
                ..
            }) => next_error(error, index == 0),
            // Only a Density step is interrupted, and it is never one of these images.
            Outcome::Failed(_) | Outcome::Browsed(_) => Next::Take,
        };
        match next {
            Next::Take => return crossing_refusal(ctx, filled, budget),
            Next::Keep => first = Some(filled),
            Next::Skip => (),
        }
    }
    let filled = first.expect("the selected image is always attempted");
    crossing_refusal(ctx, filled, budget)
}

/// A disk search's refusal, or the intersections already in the selected faces when there are
/// any: those are the reason to report and repair. A reflection refusal stands, and an expired check leaves the
/// established refusal.
fn crossing_refusal(
    ctx: &RegionContext,
    mut filled: DiskFilled,
    budget: &Budget,
) -> Result<DiskFilled, Fault> {
    let region = &filled.images[0].faces;
    let Outcome::Solved(solved) = &mut filled.outcome else {
        return Ok(filled);
    };
    let reflected = solved.refusal().is_none_or(Fault::is_reflection);
    if solved.winner.is_some() || reflected {
        return Ok(filled);
    }
    let members: BTreeSet<usize> = region.iter().copied().collect();
    let context = filled.selection.as_ref().unwrap_or(ctx);
    match crate::region_context::untangle::crossing_evidence(context, &members, "", budget) {
        // The evidence is a finding about the source, whether or not the search finished.
        Ok(Some(problem)) => {
            solved.refusal = Some(Refusal::Own(problem.into()));
            solved.limited = false;
        }
        Ok(None) | Err(Error::Timeout) => (),
        Err(error) => return Err(error.into()),
    }
    Ok(filled)
}

/// The finishing stage of a disk fill's winner, the fill of the stop a Density step
/// settled on included (`region_finish.rs`). `run` finishes the fill composed on a phase
/// from a source; the positions the finish gave it are published with its own.
#[allow(clippy::type_complexity)]
pub(crate) fn finish(
    ctx: &RegionContext,
    filled: &mut DiskFilled,
    budget: &Budget,
    run: impl Fn(
        &RegionContext,
        &RegionContext,
        Vec<crate::Position>,
        Vec<crate::region_context::fill::FinishRecord>,
        crate::region_context::finished::SurfaceFit,
        usize,
        Option<crate::density_inset::FaceCounts>,
        Option<crate::density_inset::SizeChange>,
    ) -> Result<crate::region_context::finished::Finish, Problem>,
) -> Result<Option<crate::region_context::finished::Finish>, Fault> {
    let selection = &filled.selection;
    let solved = match &mut filled.outcome {
        Outcome::Solved(solved) => solved,
        Outcome::Browsed(step) => match step.chosen.as_mut() {
            Some(chosen) => &mut chosen.fill,
            None => return Ok(None),
        },
        Outcome::Failed(_) => return Ok(None),
    };
    let slots = solved
        .materials
        .as_ref()
        .map(|materials| materials.slots.clone());
    let Some(winner) = solved.winner.as_mut() else {
        return Ok(None);
    };
    let source = winner
        .prepared
        .as_ref()
        .or(selection.as_ref())
        .unwrap_or(ctx);
    let records = winner
        .records
        .iter()
        .map(|record| crate::region_context::fill::FinishRecord {
            donors: record.faces.iter().copied().collect(),
            slots: slots.clone(),
            selected: record.selected,
        })
        .collect();
    let density = winner.density;
    let mut finish = run(
        source,
        winner.composition.context_ref(),
        winner.moved.clone(),
        records,
        winner.status.surface,
        winner.footprint.added + winner.footprint.preserved,
        density.map(|density| density.counts),
        density.map(|density| density.sizes),
    )?;
    winner.moved.extend(finish.moved.iter().copied());
    finish.record(
        winner.composition.context_ref(),
        &winner.moved,
        crate::candidate_audit::Evidence(
            crate::recovery_disk::record_parents(&winner.records).collect(),
        ),
        slots.as_deref().unwrap_or_default(),
        budget,
    );
    Ok(Some(finish))
}

/// The selected regions and their mirror images when a disk plans from one image.
struct ImagePlan {
    regions: Vec<crate::region_context::route::Region>,
    images: Vec<images::Image>,
}

/// The regions and images of the disk planned from `images[index]`, or none when that
/// image's footprint is refused or time-limited.
#[allow(clippy::too_many_arguments)]
fn image_plan(
    ctx: &RegionContext,
    index: usize,
    regions: &[crate::region_context::route::Region],
    images: &[images::Image],
    maps: &Maps,
    budget: &Budget,
) -> Result<Option<ImagePlan>, Problem> {
    if index == 0 {
        return Ok(Some(ImagePlan {
            regions: regions.to_vec(),
            images: images.to_vec(),
        }));
    }
    let image = &images[index];
    let rim: BTreeSet<usize> = image.ring.iter().copied().collect();
    let swapped: Vec<_> = std::iter::once(crate::region_context::route::Region {
        ring: image.ring.clone(),
        faces: image.faces.clone(),
    })
    .chain(
        regions
            .iter()
            .filter(|crate::region_context::route::Region { ring, .. }| {
                ring.iter().copied().collect::<BTreeSet<_>>() != rim
            })
            .cloned(),
    )
    .collect();
    match images::replacement(ctx, swapped.clone(), maps, budget) {
        Ok(found) => Ok(Some(ImagePlan {
            regions: swapped,
            images: found,
        })),
        Err(problem) if retried(&problem) => Ok(None),
        Err(problem) => Err(problem),
    }
}

/// One Denser or Looser step whose every target plans from the disk's images in `order`.
#[allow(clippy::too_many_arguments)]
fn step(
    ctx: &RegionContext,
    interrupted: &mut Interruption<'_>,
    regions: &[crate::region_context::route::Region],
    images: &[images::Image],
    order: Vec<usize>,
    maps: &Maps,
    slots: &Option<Vec<i32>>,
    request: &DiskRequest,
    browser: &mut DensityBrowser,
    crate::density_inset::WalkRequest {
        station,
        direction,
        known,
    }: crate::density_inset::WalkRequest,
    budget: &Budget,
) -> Result<DiskFilled, Fault> {
    /// A planned image footprint; `selected` marks the selection's own image.
    struct ImagePlanned {
        selected: bool,
        planned: Planned,
    }
    let mut plans: Vec<ImagePlanned> = Vec::new();
    for index in order {
        let Some(ImagePlan { regions, images }) =
            image_plan(ctx, index, regions, images, maps, budget)?
        else {
            continue;
        };
        match plan(ctx, regions, images, slots, request)? {
            Ok(planned) => plans.push(ImagePlanned {
                selected: index == 0,
                planned,
            }),
            Err(refused) if index == 0 => return Ok(refused),
            Err(_) => (),
        }
    }
    let selected = plans
        .iter()
        .position(|plan| plan.selected)
        .expect("the selected image is always planned");
    let first = &plans[0].planned;
    let region = &first.images[0].faces;
    // The quad bound holds only while every trial keeps the selected border.
    let groups: BTreeSet<BTreeSet<usize>> = first
        .images
        .iter()
        .map(|image| image.faces.iter().copied().collect())
        .collect();
    let floor = if region.is_empty() {
        request.floor
    } else {
        (first.images[0].ring.len() / 2).saturating_sub(1) as f64 * groups.len() as f64
            / groups.iter().map(|faces| faces.len()).sum::<usize>() as f64
    };
    let changes = first.changes;
    let attempts: Vec<Attempt<'_>> = plans
        .iter()
        .map(|ImagePlanned { selected, planned }| Attempt {
            context: planned.context(ctx),
            faces: planned.images[0].faces.iter().copied().collect(),
            regions: planned.regions.clone(),
            selected: *selected,
        })
        .collect();
    let walked = browse(
        plans[selected].planned.context(ctx),
        interrupted,
        browser,
        &attempts,
        maps.clone(),
        slots.clone(),
        crate::density_inset::WalkRequest {
            station,
            direction,
            known,
        },
        crate::band_recovery::DensityFloor {
            fixed_border: !request.cleanse && !request.adapt,
            floor,
        },
        budget.remaining(),
        request.plan(),
        super::FillFinish {
            axes: request.axes.clone(),
            layers: request.layers,
            move_boundary: request.move_boundary,
            tangent: request.tangent,
            changes,
            allow_tris: request.allow_tris,
        },
        request.adapt,
        request.density_area.filter(|_| request.inset),
        request.hidden_join,
    );
    drop(attempts);
    Ok(match walked {
        Ok(walk) => {
            let index = walk
                .chosen
                .as_ref()
                .map_or(selected, |chosen| chosen.fill.attempt);
            let browsed = walk.map(|attempted| attempted.solved);
            plans
                .swap_remove(index)
                .planned
                .filled(Outcome::Browsed(browsed))
        }
        Err(error) => plans
            .swap_remove(selected)
            .planned
            .filled(Outcome::Failed(StageFailure {
                stage: "searching for another usable density",
                error,
            })),
    })
}

/// Whether Python sees `problem` as a refusal or a time limit, after which another image
/// may still be tried, rather than an internal failure.
fn retried(problem: &Problem) -> bool {
    !matches!(
        problem,
        Problem::Calculation(
            crate::errors::Error::Cancelled
                | crate::errors::Error::Mismatch
                | crate::errors::Error::Panicked
                | crate::errors::Error::Disconnected
                | crate::errors::Error::Invalid(_)
        )
    )
}

/// A failure Python reports as an internal error rather than a refusal or time limit.
fn internal(error: &Fault) -> bool {
    !(error.is_refusal() || error.is_timeout())
}

/// What one image's search means for the images after it.
pub(crate) enum Next {
    /// A fill, a time limit or an internal failure: it is the outcome.
    Take,
    /// The selected image's refusal: reported if no later image fills.
    Keep,
    /// Another image's refusal or time limit: the next image is tried.
    Skip,
}

/// How a search from one image ends the order (`batch_rebuild.publish_solved`): the
/// selected image's refusal lets the other images try and its time limit does not;
/// another image's refusal or time limit moves on.
pub(crate) fn next_image(
    searched: Result<&Solved, &Fault>,
    selected: bool,
    changes: bool,
    budget: &Budget,
) -> Next {
    let solved = match searched {
        Ok(solved) => solved,
        Err(error) => return next_error(error, selected),
    };
    if solved.winner.is_some() {
        return Next::Take;
    }
    let (limited, refusal) = (solved.limited, solved.refusal());
    if !selected {
        return if refusal.is_some_and(internal) {
            Next::Take
        } else {
            Next::Skip
        };
    }
    let refused = match refusal {
        Some(error) => error.is_reflection() || error.is_solve() && !(limited && changes),
        None => !limited && !budget.expired(),
    };
    if refused { Next::Keep } else { Next::Take }
}

/// How a failure that ended one image's attempt ends the order.
fn next_error(error: &Fault, selected: bool) -> Next {
    match (selected, error.is_refusal(), internal(error)) {
        (true, true, _) => Next::Keep,
        (true, false, _) | (false, _, true) => Next::Take,
        (false, _, false) => Next::Skip,
    }
}

/// A disk planned from `images[0]` before its search: its regions, the whole-region
/// selection it is planned on when that differs from the user's, the unselected faces
/// its regions took in with their count, and whether border changes are searched.
struct Planned {
    regions: Vec<crate::region_context::route::Region>,
    images: Vec<images::Image>,
    selection: Option<Prepared>,
    absorbed: Option<Absorbed>,
    changes: bool,
}

impl Planned {
    fn context<'a>(&'a self, ctx: &'a RegionContext) -> &'a RegionContext {
        self.selection.as_ref().map_or(ctx, |prepared| prepared)
    }

    fn filled(self, outcome: Outcome) -> DiskFilled {
        DiskFilled {
            images: self.images,
            selection: self.selection,
            absorbed: self.absorbed,
            changes: self.changes,
            outcome,
        }
    }
}

/// Prepare the disk planned from `images[0]`: refuse a moved rim that must keep material
/// borders and select its whole regions.
fn plan(
    ctx: &RegionContext,
    regions: Vec<crate::region_context::route::Region>,
    images: Vec<images::Image>,
    slots: &Option<Vec<i32>>,
    request: &DiskRequest,
) -> Result<Result<Planned, DiskFilled>, Error> {
    let region = &images[0].faces;
    let mixed = slots.as_ref().is_some_and(|slots| {
        images
            .iter()
            .any(|image| mixed_faces(slots, image.faces.iter().copied()))
    });
    let changes = request.cleanse
        && !region.is_empty()
        && !request.prepared
        && (request.density.is_none() || request.inset);
    if mixed && request.moved_rim {
        return Ok(Err(DiskFilled {
            images,
            selection: None,
            absorbed: None,
            changes,
            outcome: Outcome::Failed(StageFailure {
                stage: "preparing the fill search",
                error: Halt::from(Problem::message(MOVED_RIM)),
            }),
        }));
    }
    // The search plans every region face as selected; a mirrored copy stays unselected,
    // as it was. A border given as an edge loop has no selected face, and then the first
    // region is the one it encloses.
    let chosen = &ctx.flags.selected.faces;
    let selected: BTreeSet<usize> = images
        .iter()
        .filter(|image| image.selected)
        .flat_map(|image| image.faces.iter().copied())
        .collect();
    let taken = selected.iter().filter(|&&f| chosen[f] == 0).count();
    let absorbed = (0 < taken && taken < selected.len()).then_some(Absorbed {
        taken,
        selected: selected.len(),
    });
    let mut picked: Vec<&images::Image> = images
        .iter()
        .filter(|image| image.faces.iter().any(|&f| chosen[f] != 0))
        .collect();
    if picked.is_empty() {
        picked.push(&images[0]);
    }
    let whole: BTreeSet<usize> = picked
        .iter()
        .flat_map(|image| image.faces.iter().copied())
        .collect();
    let selection = if whole.iter().all(|&f| chosen[f] != 0) {
        None
    } else {
        let faces: Vec<i32> = whole.iter().map(|&f| f as i32).collect();
        Some(ctx.prepared_owned(&[], &faces, false, false)?)
    };
    Ok(Ok(Planned {
        regions,
        images,
        selection,
        absorbed,
        changes,
    }))
}

/// Search the borders of a planned disk.
fn search(
    ctx: &RegionContext,
    planned: Planned,
    maps: &Maps,
    slots: &Option<Vec<i32>>,
    request: &DiskRequest,
    budget: &Budget,
) -> DiskFilled {
    let created = RecoverySearch::new(
        planned.context(ctx),
        planned.images[0].faces.iter().copied().collect(),
        planned.regions.clone(),
        maps.clone(),
        Budget::start(budget.remaining()),
        true,
        slots.clone(),
        request.hidden_join,
    );
    let mut search = match created {
        Ok(search) => search,
        Err(problem) => {
            return planned.filled(Outcome::Failed(StageFailure {
                stage: "preparing the fill search",
                error: problem.into(),
            }));
        }
    };
    let super::FillPlan {
        mode,
        loops,
        coarseness,
    } = request.plan();
    let solved = search.solve(
        mode,
        loops,
        coarseness,
        request.axes.clone(),
        request.layers,
        request.move_boundary,
        request.tangent,
        request.density,
        true,
        planned.changes,
        request.allow_tris,
        // Alt Density compares rectangular and banded layouts instead of inset rings.
        request.density.is_some() && !request.inset,
        request.adapt,
        request.density_area,
    );
    match solved {
        Ok(solved) => planned.filled(Outcome::Solved(solved)),
        Err(error) => planned.filled(Outcome::Failed(StageFailure {
            stage: "searching for a fill",
            error: error.into(),
        })),
    }
}

impl DiskRequest {
    /// How each disk is planned.
    fn plan(&self) -> super::FillPlan {
        super::FillPlan {
            mode: self.mode.clone(),
            loops: self.loops,
            coarseness: self.coarseness,
        }
    }
}
/// The images of a disk that can be planned from in place of the first, by index.
///
/// A patch that straddles the plane maps onto itself and has none. Only a rim that already
/// lies on the selected rim's reflection qualifies: otherwise the selected rim is the one
/// copies conform to, and a plan from another image would move it instead.
fn mirrored_primaries(ctx: &RegionContext, images: &[images::Image]) -> Vec<usize> {
    let first = &images[0];
    let own: BTreeSet<usize> = first.faces.iter().copied().collect();
    let mut seen = vec![first.ring.iter().copied().collect::<BTreeSet<_>>()];
    let mut found = Vec::new();
    for (
        index,
        crate::region_context::images::Image {
            ring, faces, mask, ..
        },
    ) in images.iter().enumerate().skip(1)
    {
        let key: BTreeSet<usize> = ring.iter().copied().collect();
        if seen.contains(&key) || faces.iter().any(|f| own.contains(f)) {
            continue;
        }
        seen.push(key);
        let mut rim = ring.clone();
        if mask.count_ones() % 2 == 1 {
            rim.reverse();
        }
        let reflects = rim.len() == first.ring.len()
            && first.ring.iter().zip(&rim).all(|(&a, &b)| {
                let (a, b) = (ctx.point(a), ctx.point(b));
                (0..3).all(|axis| {
                    let mut p = f64::from(a[axis]);
                    if mask & (1 << axis) != 0 {
                        p = -p;
                    }
                    (p - f64::from(b[axis])).abs() <= crate::reflection::MIRROR_DISTANCE
                })
            });
        if reflects {
            found.push(index);
        }
    }
    found
}

/// The selected image and `others`, the one on the positive side of every mirror axis
/// first. The choice depends only on geometry, never on which image is selected.
fn canonical_order(
    ctx: &RegionContext,
    images: &[images::Image],
    others: Vec<usize>,
) -> Vec<usize> {
    let candidates: Vec<usize> = std::iter::once(0).chain(others).collect();
    let axes: Vec<usize> = (0..3)
        .filter(|&axis| {
            candidates
                .iter()
                .any(|&i| images[i].mask & (1 << axis) != 0)
        })
        .collect();
    let side = |index: usize| -> Vec<bool> {
        let ring = &images[index].ring;
        axes.iter()
            .map(|&axis| {
                let sum: f64 = ring.iter().map(|&v| f64::from(ctx.point(v)[axis])).sum();
                sum / ring.len() as f64 > crate::reflection::MIRROR_DISTANCE
            })
            .collect()
    };
    let mut best = 0;
    let mut best_side = side(candidates[0]);
    for (position, &index) in candidates.iter().enumerate().skip(1) {
        let candidate = side(index);
        if candidate > best_side {
            best = position;
            best_side = candidate;
        }
    }
    let first = candidates[best];
    std::iter::once(first)
        .chain(candidates.into_iter().filter(|&index| index != first))
        .collect()
}
