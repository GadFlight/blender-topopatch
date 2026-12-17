// SPDX-License-Identifier: CC0-1.0
//! A disk fill after its route: the mirror images it may be planned from, tried in their
//! canonical order, each with its whole regions selected, its material check and its border
//! search; or one Density step from its selected image. Python Code Only runs the same
//! decisions in `batch_rebuild.rebuild` and `batch_rebuild.fill_disk`.
use super::{Attempt, Browsed, RecoverySearch, Solved, browse, mixed_faces};
use crate::{
    budget::Budget,
    density_inset::DensityBrowser,
    region_context::{Prepared, Problem, RegionContext, images},
    source_constraints::Maps,
    surface_projector::SurfaceProjector,
};
use pyo3::prelude::*;
use std::collections::BTreeSet;

/// How a disk is filled once its route is resolved: the interior style, its finishing,
/// the Density request and the border changes the route still permits.
pub(crate) struct DiskRequest {
    pub mode: String,
    pub loops: Option<usize>,
    pub goal: String,
    pub flat_fallback: bool,
    /// Relax Interior.
    pub relax: bool,
    /// The coarseness as requested; Grid at 0 keeps its smoothed winner.
    pub coarse_spacing: usize,
    pub automatic: bool,
    pub guided: bool,
    pub axes: Vec<usize>,
    pub layers: usize,
    pub move_boundary: bool,
    pub tangent: Option<bool>,
    /// The Density factor and scan.
    pub density: Option<(f64, i32)>,
    pub inset: bool,
    pub cleanse: bool,
    pub adapt: bool,
    /// A prepared rim (Circle, Polygon) has no source of its own to compare with.
    pub prepared: bool,
    /// Shape preparation already moved the rim.
    pub moved_rim: bool,
    pub allow_tris: bool,
    pub guide: Option<SurfaceProjector>,
    pub density_area: Option<f64>,
    pub hidden_join: bool,
    /// The Density floor the status already holds, kept for an opening.
    pub floor: f64,
    /// A Denser or Looser step from this station, scan and known station.
    pub walk: Option<(f64, i32, Option<f64>)>,
}

/// The images a disk was planned from, the whole-region selection it was planned on when
/// that differs from the user's, the unselected faces its regions took in with their
/// count, whether border changes were searched, and its outcome: the search, the Density
/// step, or the stage and exception that ended it.
pub(crate) type DiskFilled = (
    Vec<images::Image>,
    Option<Prepared>,
    Option<(usize, usize)>,
    bool,
    Option<Solved>,
    Option<Browsed>,
    Option<(&'static str, Py<PyAny>)>,
);

const MOVED_RIM: &str = "This fill can preserve the material boundaries only with the original patch border positions. The border has already moved during shape preparation.";

/// Fill a disk resolved to `regions` and their `images`.
///
/// A disk on one side of a mirror plane, whose reflection lies exactly on another
/// selected image, is planned from a fixed image: the one on the positive side of every
/// mirror axis comes first, so the result does not depend on which one the user selected.
/// Corner-order triangulation and relaxation are not mirror-exact either, so the other
/// images follow in turn when it is refused. When every image is refused, the selected
/// image's refusal is reported. A Density step plans each of its targets the same way
/// (`browse`).
#[allow(clippy::too_many_arguments)]
pub(crate) fn fill(
    ctx: &RegionContext,
    py: Python<'_>,
    regions: Vec<(Vec<usize>, Vec<usize>)>,
    images: Vec<images::Image>,
    maps: Maps,
    slots: Option<Vec<i32>>,
    request: &DiskRequest,
    browser: Option<&mut DensityBrowser>,
    budget: &Budget,
) -> PyResult<DiskFilled> {
    if images.is_empty() {
        return Err(crate::errors::Error::Invalid("A disk fill has no image").into());
    }
    let others = mirrored_primaries(ctx, &images);
    let order = if others.is_empty() {
        vec![0]
    } else {
        canonical_order(ctx, &images, others)
    };
    if let (Some(browser), Some(walk)) = (browser, request.walk) {
        return step(
            ctx, py, &regions, &images, order, &maps, &slots, request, browser, walk, budget,
        );
    }
    if order.len() == 1 {
        let filled = match plan(ctx, py, regions, images, &slots, request)? {
            Ok(planned) => search(ctx, py, planned, &maps, &slots, request, budget),
            Err(refused) => refused,
        };
        return crossing_refusal(ctx, py, filled, request, budget);
    }
    let mut first = None;
    for index in order {
        let Some((regions, images)) = image_plan(ctx, py, index, &regions, &images, &maps, budget)?
        else {
            continue;
        };
        let filled = match plan(ctx, py, regions, images, &slots, request)? {
            Ok(planned) => search(ctx, py, planned, &maps, &slots, request, budget),
            Err(refused) => refused,
        };
        let next = match (&filled.4, &filled.6) {
            (Some(solved), _) => next_image(py, Ok(solved), index == 0, filled.3, budget),
            (None, Some((_, error))) => next_error(py, error, index == 0),
            (None, None) => Next::Take,
        };
        match next {
            Next::Take => return crossing_refusal(ctx, py, filled, request, budget),
            Next::Keep => first = Some(filled),
            Next::Skip => (),
        }
    }
    let filled = first.expect("the selected image is always attempted");
    crossing_refusal(ctx, py, filled, request, budget)
}

/// A disk search's refusal, or, for a fill that follows the selected surface, the
/// intersections it inherits from that surface when present: those are the reason to
/// report and repair. A reflection refusal stands, and an expired check leaves the
/// established refusal.
fn crossing_refusal(
    ctx: &RegionContext,
    py: Python<'_>,
    mut filled: DiskFilled,
    request: &DiskRequest,
    budget: &Budget,
) -> PyResult<DiskFilled> {
    let region = &filled.0[0].1;
    let Some(solved) = filled.4.as_mut() else {
        return Ok(filled);
    };
    let reflected = solved.3.as_ref().is_none_or(|error| {
        error
            .bind(py)
            .is_instance_of::<crate::errors::ReflectionError>()
    });
    if solved.0.is_some() || reflected || request.goal != "ORIGINAL" || region.is_empty() {
        return Ok(filled);
    }
    let members: BTreeSet<usize> = region.iter().copied().collect();
    let context = filled.1.as_ref().map_or(ctx, |prepared| &prepared.0);
    match py.detach(|| {
        crate::region_context::untangle::crossing_evidence(context, &members, "", budget)
    }) {
        // The evidence is a finding about the source, whether or not the search finished.
        Ok(Some(problem)) => {
            solved.3 = Some(problem.exception(py).into_value(py).into_any());
            solved.1 = false;
        }
        Ok(None) | Err(crate::errors::Error::Timeout) => (),
        Err(error) => return Err(error.into()),
    }
    Ok(filled)
}

/// The finishing stage of a disk fill's winner, the fill of the stop a Density step
/// settled on included (`region_finish.rs`). `run` finishes the fill composed on a phase
/// from a source; the positions Relax Interior gave it are published with its own.
#[allow(clippy::type_complexity)]
pub(crate) fn finish(
    ctx: &RegionContext,
    py: Python<'_>,
    filled: &mut DiskFilled,
    budget: &Budget,
    run: impl Fn(
        &RegionContext,
        &RegionContext,
        Vec<(usize, crate::Point)>,
        Vec<crate::region_context::fill::FinishRecord>,
        (Option<(f64, f64)>, bool),
        bool,
        Option<(usize, usize)>,
        Option<((f64, f64), (f64, f64))>,
    ) -> Result<crate::region_context::finished::Finish, Problem>
    + Sync,
) -> PyResult<Option<crate::region_context::finished::Finish>> {
    let (_, selection, _, _, solved, browsed, _) = filled;
    let solved = match (solved.as_mut(), browsed.as_mut()) {
        (Some(solved), _) => solved,
        (None, Some(browsed)) => match browsed.0.as_mut() {
            Some((_, solved)) => solved,
            None => return Ok(None),
        },
        (None, None) => return Ok(None),
    };
    let slots = solved.5.as_ref().map(|materials| materials.0.clone());
    let Some(winner) = solved.0.as_mut() else {
        return Ok(None);
    };
    let source = winner
        .0
        .0
        .as_ref()
        .map(|(prepared, _)| &prepared.0)
        .or(selection.as_ref().map(|prepared| &prepared.0))
        .unwrap_or(ctx);
    let records = winner
        .3
        .iter()
        .map(|record| (record.1.iter().copied().collect(), slots.clone(), record.7))
        .collect();
    let fit = &winner.5;
    let sizes = winner.6;
    let mut finish = py
        .detach(|| {
            run(
                source,
                &winner.1.6,
                winner.2.clone(),
                records,
                (fit.10, fit.11),
                winner.4.4,
                sizes.map(|sizes| (sizes.2, sizes.3)),
                sizes.map(|sizes| (sizes.0, sizes.1)),
            )
        })
        .map_err(|problem| problem.exception(py))?;
    winner.2.extend(finish.moved.iter().copied());
    finish.record(
        &winner.1.6,
        &winner.2,
        crate::candidate_audit::Evidence(
            crate::candidate_audit::Journal::parents(&winner.3).collect(),
        ),
        slots.as_deref().unwrap_or_default(),
        budget,
    );
    Ok(Some(finish))
}

/// The regions and images of the disk planned from `images[index]`, or none when that
/// image's footprint is refused or time-limited.
#[allow(clippy::too_many_arguments, clippy::type_complexity)]
fn image_plan(
    ctx: &RegionContext,
    py: Python<'_>,
    index: usize,
    regions: &[(Vec<usize>, Vec<usize>)],
    images: &[images::Image],
    maps: &Maps,
    budget: &Budget,
) -> PyResult<Option<(Vec<(Vec<usize>, Vec<usize>)>, Vec<images::Image>)>> {
    if index == 0 {
        return Ok(Some((regions.to_vec(), images.to_vec())));
    }
    let image = &images[index];
    let rim: BTreeSet<usize> = image.0.iter().copied().collect();
    let swapped: Vec<_> = std::iter::once((image.0.clone(), image.1.clone()))
        .chain(
            regions
                .iter()
                .filter(|(ring, _)| ring.iter().copied().collect::<BTreeSet<_>>() != rim)
                .cloned(),
        )
        .collect();
    match py.detach(|| images::replacement(ctx, swapped.clone(), maps, budget)) {
        Ok(found) => Ok(Some((swapped, found))),
        Err(problem) if retried(&problem) => Ok(None),
        Err(problem) => Err(problem.exception(py)),
    }
}

/// One Denser or Looser step whose every target plans from the disk's images in `order`.
#[allow(clippy::too_many_arguments)]
fn step(
    ctx: &RegionContext,
    py: Python<'_>,
    regions: &[(Vec<usize>, Vec<usize>)],
    images: &[images::Image],
    order: Vec<usize>,
    maps: &Maps,
    slots: &Option<Vec<i32>>,
    request: &DiskRequest,
    browser: &mut DensityBrowser,
    (station, scan, known): (f64, i32, Option<f64>),
    budget: &Budget,
) -> PyResult<DiskFilled> {
    let mut plans: Vec<(bool, Planned)> = Vec::new();
    for index in order {
        let Some((regions, images)) = image_plan(ctx, py, index, regions, images, maps, budget)?
        else {
            continue;
        };
        match plan(ctx, py, regions, images, slots, request)? {
            Ok(planned) => plans.push((index == 0, planned)),
            Err(refused) if index == 0 => return Ok(refused),
            Err(_) => (),
        }
    }
    let selected = plans
        .iter()
        .position(|(selected, _)| *selected)
        .expect("the selected image is always planned");
    let first = &plans[0].1;
    let region = &first.images[0].1;
    // The quad bound holds only while every trial keeps the selected border.
    let groups: BTreeSet<BTreeSet<usize>> = first
        .images
        .iter()
        .map(|image| image.1.iter().copied().collect())
        .collect();
    let floor = if region.is_empty() {
        request.floor
    } else {
        (first.images[0].0.len() / 2).saturating_sub(1) as f64 * groups.len() as f64
            / groups.iter().map(|faces| faces.len()).sum::<usize>() as f64
    };
    let changes = first.changes;
    let attempts: Vec<Attempt<'_>> = plans
        .iter()
        .map(|(selected, planned)| Attempt {
            context: planned.context(ctx),
            faces: planned.images[0].1.iter().copied().collect(),
            regions: planned.regions.clone(),
            selected: *selected,
        })
        .collect();
    let walked = browse(
        plans[selected].1.context(ctx),
        py,
        browser,
        &attempts,
        maps.clone(),
        slots.clone(),
        (station, scan, known),
        (!request.cleanse && !request.adapt, floor),
        budget.remaining(),
        request.plan(),
        (
            request.axes.clone(),
            request.layers,
            request.move_boundary,
            request.tangent,
            changes,
            false,
            request.allow_tris,
        ),
        request.adapt,
        request.guide.clone(),
        request.density_area,
        request.hidden_join,
    );
    drop(attempts);
    Ok(match walked {
        Ok((chosen, bounded, tried, refusals, limited, minimum, expired, rejected)) => {
            let (index, chosen) = match chosen {
                Some((target, (solved, index))) => (index, Some((target, solved))),
                None => (selected, None),
            };
            let browsed = (
                chosen, bounded, tried, refusals, limited, minimum, expired, rejected,
            );
            plans.swap_remove(index).1.filled(None, Some(browsed), None)
        }
        Err(error) => plans.swap_remove(selected).1.filled(
            None,
            None,
            Some((
                "searching for another usable density",
                error.into_value(py).into_any(),
            )),
        ),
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

/// An exception Python reports as an internal error rather than a refusal or time limit.
fn internal(py: Python<'_>, error: &Py<PyAny>) -> bool {
    let error = error.bind(py);
    !(error.is_instance_of::<crate::errors::SolveError>()
        || error.is_instance_of::<crate::errors::ReflectionError>()
        || error.is_instance_of::<pyo3::exceptions::PyTimeoutError>())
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
    py: Python<'_>,
    searched: Result<&Solved, &PyErr>,
    selected: bool,
    changes: bool,
    budget: &Budget,
) -> Next {
    let solved = match searched {
        Ok(solved) => solved,
        Err(error) => {
            return next_error(py, &error.value(py).clone().into_any().unbind(), selected);
        }
    };
    if solved.0.is_some() {
        return Next::Take;
    }
    let (limited, refusal) = (solved.1, &solved.3);
    if !selected {
        return if refusal.as_ref().is_some_and(|error| internal(py, error)) {
            Next::Take
        } else {
            Next::Skip
        };
    }
    let refused = match refusal {
        Some(error) => {
            let error = error.bind(py);
            error.is_instance_of::<crate::errors::ReflectionError>()
                || error.is_instance_of::<crate::errors::SolveError>() && !(limited && changes)
        }
        None => !limited && !budget.expired(),
    };
    if refused { Next::Keep } else { Next::Take }
}

/// How an exception that ended one image's attempt ends the order.
fn next_error(py: Python<'_>, error: &Py<PyAny>, selected: bool) -> Next {
    let bound = error.bind(py);
    let refused = bound.is_instance_of::<crate::errors::SolveError>()
        || bound.is_instance_of::<crate::errors::ReflectionError>();
    match (selected, refused, internal(py, error)) {
        (true, true, _) => Next::Keep,
        (true, false, _) | (false, _, true) => Next::Take,
        (false, _, false) => Next::Skip,
    }
}

/// A disk planned from `images[0]` before its search: its regions, the whole-region
/// selection it is planned on when that differs from the user's, the unselected faces
/// its regions took in with their count, and whether border changes are searched.
struct Planned {
    regions: Vec<(Vec<usize>, Vec<usize>)>,
    images: Vec<images::Image>,
    selection: Option<Prepared>,
    absorbed: Option<(usize, usize)>,
    changes: bool,
}

impl Planned {
    fn context<'a>(&'a self, ctx: &'a RegionContext) -> &'a RegionContext {
        self.selection.as_ref().map_or(ctx, |prepared| &prepared.0)
    }

    fn filled(
        self,
        solved: Option<Solved>,
        browsed: Option<Browsed>,
        failure: Option<(&'static str, Py<PyAny>)>,
    ) -> DiskFilled {
        (
            self.images,
            self.selection,
            self.absorbed,
            self.changes,
            solved,
            browsed,
            failure,
        )
    }
}

/// Prepare the disk planned from `images[0]`: refuse a moved rim that must keep material
/// borders and select its whole regions.
fn plan(
    ctx: &RegionContext,
    py: Python<'_>,
    regions: Vec<(Vec<usize>, Vec<usize>)>,
    images: Vec<images::Image>,
    slots: &Option<Vec<i32>>,
    request: &DiskRequest,
) -> PyResult<Result<Planned, DiskFilled>> {
    let region = &images[0].1;
    let mixed = slots.as_ref().is_some_and(|slots| {
        images
            .iter()
            .any(|image| mixed_faces(slots, image.1.iter().copied()))
    });
    let changes = request.cleanse
        && !region.is_empty()
        && !mixed
        && !request.prepared
        && (request.density.is_none() || request.inset);
    if mixed && request.moved_rim {
        let error = Problem::message(MOVED_RIM).exception(py).into_value(py);
        return Ok(Err((
            images,
            None,
            None,
            changes,
            None,
            None,
            Some(("preparing the fill search", error.into_any())),
        )));
    }
    // The search plans every region face as selected; a mirrored copy stays unselected,
    // as it was. A border given as an edge loop has no selected face, and then the first
    // region is the one it encloses.
    let chosen = &ctx.flags.selected_faces;
    let selected: BTreeSet<usize> = images
        .iter()
        .filter(|image| image.3)
        .flat_map(|image| image.1.iter().copied())
        .collect();
    let taken = selected.iter().filter(|&&f| chosen[f] == 0).count();
    let absorbed = (0 < taken && taken < selected.len()).then_some((taken, selected.len()));
    let mut picked: Vec<&images::Image> = images
        .iter()
        .filter(|image| image.1.iter().any(|&f| chosen[f] != 0))
        .collect();
    if picked.is_empty() {
        picked.push(&images[0]);
    }
    let whole: BTreeSet<usize> = picked
        .iter()
        .flat_map(|image| image.1.iter().copied())
        .collect();
    let selection = if whole.iter().all(|&f| chosen[f] != 0) {
        None
    } else {
        let faces: Vec<i32> = whole.iter().map(|&f| f as i32).collect();
        Some(py.detach(|| ctx.prepared_owned(&[], &faces, false, false))?)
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
    py: Python<'_>,
    planned: Planned,
    maps: &Maps,
    slots: &Option<Vec<i32>>,
    request: &DiskRequest,
    budget: &Budget,
) -> DiskFilled {
    let created = py.detach(|| {
        RecoverySearch::new(
            planned.context(ctx),
            planned.images[0].1.iter().copied().collect(),
            planned.regions.clone(),
            maps.clone(),
            Budget::start(budget.remaining()),
            true,
            slots.clone(),
            request.hidden_join,
        )
    });
    let mut search = match created {
        Ok(search) => search,
        Err(problem) => {
            let error = problem.exception(py).into_value(py).into_any();
            return planned.filled(None, None, Some(("preparing the fill search", error)));
        }
    };
    // An unmirrored manual coarseness or Simple Fill on Original Surface compares its
    // layouts as fitted, so smoothing cannot change which one wins.
    let relax_winner = request.relax
        && request.goal == "ORIGINAL"
        && request.density.is_none()
        && !request.automatic
        && maps.is_empty()
        && request.axes.is_empty()
        && (request.mode == "ADAPTIVE" || request.mode == "GRID" && request.coarse_spacing == 0)
        && !request.prepared;
    let (mode, loops, goal, flat_fallback, relax, spacing, automatic, guided) = request.plan();
    let solved = search.solve(
        py,
        mode,
        loops,
        goal,
        flat_fallback,
        false,
        relax,
        spacing,
        automatic,
        guided,
        request.axes.clone(),
        request.layers,
        request.move_boundary,
        request.tangent,
        request.density,
        request.guide.clone(),
        true,
        planned.changes,
        relax_winner,
        request.allow_tris,
        // Alt Density compares rectangular and banded layouts instead of inset rings.
        request.density.is_some() && !request.inset,
        request.adapt,
        request.density_area,
    );
    match solved {
        Ok(solved) => planned.filled(Some(solved), None, None),
        Err(error) => planned.filled(
            None,
            None,
            Some(("searching for a fill", error.into_value(py).into_any())),
        ),
    }
}

impl DiskRequest {
    /// How each disk is planned (`FillPlan`).
    fn plan(&self) -> super::FillPlan {
        (
            self.mode.clone(),
            self.loops,
            self.goal.clone(),
            self.flat_fallback,
            self.relax,
            self.coarse_spacing.max(1),
            self.automatic,
            self.guided,
        )
    }
}
/// The images of a disk that can be planned from in place of the first, by index.
///
/// A patch that straddles the plane maps onto itself and has none. Only a rim that already
/// lies on the selected rim's reflection qualifies: otherwise the selected rim is the one
/// copies conform to, and a plan from another image would move it instead.
fn mirrored_primaries(ctx: &RegionContext, images: &[images::Image]) -> Vec<usize> {
    let first = &images[0];
    let own: BTreeSet<usize> = first.1.iter().copied().collect();
    let mut seen = vec![first.0.iter().copied().collect::<BTreeSet<_>>()];
    let mut found = Vec::new();
    for (index, (ring, faces, mask, _)) in images.iter().enumerate().skip(1) {
        let key: BTreeSet<usize> = ring.iter().copied().collect();
        if seen.contains(&key) || faces.iter().any(|f| own.contains(f)) {
            continue;
        }
        seen.push(key);
        let mut rim = ring.clone();
        if mask.count_ones() % 2 == 1 {
            rim.reverse();
        }
        let reflects = rim.len() == first.0.len()
            && first.0.iter().zip(&rim).all(|(&a, &b)| {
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
        .filter(|&axis| candidates.iter().any(|&i| images[i].2 & (1 << axis) != 0))
        .collect();
    let side = |index: usize| -> Vec<bool> {
        let ring = &images[index].0;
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
