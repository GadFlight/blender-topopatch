// SPDX-License-Identifier: CC0-1.0
//! Finishing a disk with several materials: the material contest's fills, finished and
//! ranked against each other.
use crate::candidate_audit::LevelOutcome;
use crate::candidate_audit::Part;
use crate::disk_input::{DiskInput, SurfaceFit};
use crate::errors::Fault;
use crate::fill_options::{Coarseness, Level};
use crate::material_disk::MaterialContest;
use crate::recovery_disk::*;
use crate::surface_rows;
use crate::{budget::Budget, errors::Error, work_queue::Expanded};
use crate::{
    density_inset::{DensityRequest, PhysicalFit, Scan},
    region_images::Image,
};
use std::collections::BTreeSet;
use std::collections::HashMap;

/// A target face area and how the created faces match it.
#[derive(Clone, Copy)]
struct Spacing {
    area: f64,
    fit: PhysicalFit,
}

/// A finished material fill with each created face's material slot.
struct SlottedFill {
    finished: Finished,
    slots: Vec<i32>,
}

/// A finished material fill, each created face's material slot and the coarseness levels
/// its fitted parts used.
pub struct MaterialFill {
    pub finished: Finished,
    pub slots: Vec<i32>,
    pub used: crate::material_disk::Used,
}

/// Fill a disk holding several materials through the material contest and finish it.
#[allow(clippy::too_many_arguments)]
pub fn finish_materials(
    disk: &DiskInput,
    images: &[Image],
    maps: &crate::source_constraints::Maps,
    slots: Vec<i32>,
    options: &Options,
    allow_tris: bool,
    retry_density: bool,
    density_area: Option<f64>,
    score: Score<'_>,
    budget: &Budget,
) -> Result<MaterialFill, FitFailure> {
    let generate = |variant: &Options, trial: &Budget| {
        fit_materials(
            disk,
            images,
            maps,
            slots.clone(),
            variant,
            allow_tris,
            score,
            trial,
        )
    };
    type Fit = Result<MaterialFill, FitFailure>;
    let first = crate::budget::first_found();
    let target = options
        .density
        .map(|_| disk.faces.len() as f64 * options.trial_factor);
    let rank = |fit: &mut MaterialFill| -> Result<_, FitFailure> {
        let finished = &fit.finished;
        let rank = crate::fill_score::Rank::measured(
            crate::fill_score::Request::density(target),
            crate::fill_score::Measures {
                faces: finished.records[0].layout.input.faces.len(),
                ..score(finished)?.measures(
                    finished.status.surface.rank(),
                    finished.status.surface.source_gap(),
                    0,
                )
            },
            budget,
        );
        // A fit retry must not displace an admissible stop with a fill
        // outside the interval just because that fill costs less.
        // Different material domains can absorb very different numbers of
        // tiny quads. Compare the actual area distribution of completed joins.
        let spacing = if let Some((
            DensityRequest {
                factor,
                scan: Scan::Exact,
            },
            area,
        )) = options.density.zip(density_area)
            && options.inset
            && options.walk.is_none()
            && factor > 0.
        {
            let phase = &finished.phase;
            let moved: HashMap<_, _> = finished.moved.iter().copied().collect();
            let faces = phase.origin.as_ref().unwrap().created.iter().flatten();
            crate::density_inset::physical_fit(
                phase,
                faces.map(|&f| f as usize),
                area / factor,
                &|v| moved.get(&v).copied().unwrap_or_else(|| phase.point(v)),
                &budget.publication(),
            )?
            .map(|fit| Spacing {
                area: area / factor,
                fit,
            })
        } else {
            None
        };
        let mut evidence = crate::candidate_audit::Score::ranked(rank);
        if let Some(Spacing { area, fit }) = spacing {
            evidence = evidence
                .term("target_area", area)
                .term("area_ratio", fit.ratio)
                .term("area_deviation", fit.error);
        }
        // As in the concentration check, less than half of the physical
        // target is a miss. Keep such a seed as a reserve, so an unfinished
        // tighter-fit retry cannot beat a completed join on pole count alone.
        if let Some(Spacing { fit, .. }) = spacing {
            let outside = f64::from(fit.ratio < 0.5);
            evidence = evidence
                .term("minimum_ratio", 0.5)
                .ordered(rank.material_key(Part::new("below_minimum", outside)));
        }
        if let Some(walk) = options.walk {
            let [lo, hi] = walk.bounds;
            let ratio =
                finished.records[0].layout.input.faces.len() as f64 / disk.faces.len() as f64;
            let outside = f64::from(!(lo <= ratio && ratio < hi));
            evidence = evidence
                .term("lower", lo)
                .term("upper", hi)
                .term("ratio", ratio)
                .ordered(rank.material_key(Part::new("outside_interval", outside)));
        }
        // The audit key is the comparison key, so the record shows exactly what was compared.
        let key = evidence.key.clone();
        let link = finished.evidence("material recovery", evidence, budget, &fit.slots);
        let record = &mut fit.finished.records[0];
        record.layout.candidate = Some(link);
        Ok(key)
    };
    let tighten = |best: &mut MaterialFill, variant: &Options, trial: &Budget| {
        // A coarse domain can pass in isolation yet miss the smaller face width
        // of the joined fill. Rebuild all domains under a tighter local limit,
        // then measure the completed geometry against the original request.
        let status = &best.finished.status;
        let Some(&measured) = status.surface.measured() else {
            return Ok(());
        };
        let gap = measured.source_gap;
        // Finishing may refuse a fold as it refuses a miss, so neither one is a settled fill.
        let failed = measured.folded || status.surface.miss().is_some();
        // The walk refines the existing join directly. Retry its topology
        // only when the original surface or interval constraint failed.
        let count = best.finished.records[0].layout.input.faces.len();
        let ratio = count as f64 / disk.faces.len() as f64;
        let in_range = options.walk.is_some_and(|walk| walk.contains(ratio));
        let explore = !in_range
            && trial.surface_cost(gap)
                > crate::fill_score::GAP_WORTH_CLOSING * score(&best.finished)?.cost();
        if failed || explore {
            let attained =
                crate::row_source::RowSource::shared(disk, trial)?.fill_widths(gap, count);
            let mut tighter = if !failed {
                crate::budget::refined_budget(trial.clone(), score(&best.finished)?.worst_cell)
            } else if measured.folded {
                // Leave finishing the time to repair the fold if the retry cannot replace it.
                trial.fraction(crate::budget::SEARCH_SHARE)
            } else {
                trial.clone()
            };
            tighter.retry_surface(attained.min(trial.surface_tolerance) / std::f64::consts::SQRT_2);
            let mut other =
                crate::budget::with_surface_fit(&tighter, || generate(variant, &tighter))?;
            measure_surface_fit(disk, &mut other.finished, trial)?;
            if rank(&mut other)? < rank(best)? {
                *best = other;
            }
        }
        Ok(())
    };
    let run = |variant: &Options, trial: &Budget| -> Fit {
        let mut best = generate(variant, trial)?;
        if first || variant.mode != "ADAPTIVE" || trial.expired() {
            return Ok(best);
        }
        // The finished fill stands when no tighter one could be made or compared.
        let tightened: Result<(), FitFailure> = tighten(&mut best, variant, trial);
        match tightened {
            Err(error) if error.skip_candidate() => {
                best.finished.status.limited |= error.timed_out();
            }
            other => other?,
        }
        Ok(best)
    };
    let variant_job = |variant: Options| {
        let run = &run;
        Box::new(move |trial: &Budget| run(&variant, trial)) as crate::budget::Job<'_, Fit>
    };
    // Automatic compares the coarseness levels of a mixed-material disk as it does those of
    // a disk with one material (`recovery_disk::compare`).
    let levels = if options.mode == "ADAPTIVE" && options.density.is_none() {
        options.automatic_levels(disk.ring.len())
    } else {
        Vec::new()
    };
    if levels.len() > 1 {
        struct LevelFill {
            cost: crate::fill_score::LevelCost,
            fit: MaterialFill,
        }
        type Level = Result<LevelFill, FitFailure>;
        let jobs = levels
            .into_iter()
            .map(|variant| {
                let run = &run;
                Box::new(move |trial: &Budget| {
                    let spacing = variant.coarseness.row_spacing();
                    let mut fit = run(&variant, trial)
                        .inspect_err(|error| trial.journal.level(spacing, error.outcome()))?;
                    if fit.finished.status.surface == SurfaceFit::Unmeasured && !first {
                        measure_surface_fit(disk, &mut fit.finished, trial)?;
                    }
                    let surface = &fit.finished.status.surface;
                    let cost = crate::fill_score::Rank::measured(
                        Default::default(),
                        score(&fit.finished)?.measures(surface.rank(), surface.source_gap(), 0),
                        trial,
                    )
                    .level();
                    trial
                        .journal
                        .level(spacing, LevelOutcome::Fitted(Some(cost)));
                    Ok(LevelFill { cost, fit })
                }) as crate::budget::Job<'_, Level>
            })
            .collect();
        let fills = crate::budget::compete(budget, jobs, |level: &Level| {
            level
                .as_ref()
                .is_ok_and(|level| level.fit.finished.status.clean())
        });
        let mut best: Option<LevelFill> = None;
        let mut refusal = None;
        let mut timed_out = false;
        for level in fills {
            match level {
                // Ties go to the finer level, listed later.
                Ok(level) => {
                    if best.as_ref().is_none_or(|old| level.cost <= old.cost) {
                        best = Some(level);
                    }
                }
                Err(error) if error.skip_candidate() => {
                    timed_out |= error.timed_out();
                    refusal = Some(error);
                }
                Err(error) => return Err(error),
            }
        }
        let Some(LevelFill { mut fit, .. }) = best else {
            return Err(refusal.expect("every level returns a fill or a failure"));
        };
        fit.finished.status.limited |= timed_out && budget.expired();
        return Ok(fit);
    }
    let finer: Vec<_> = if options.mode == "ADAPTIVE"
        && options.density.is_none()
        && !options.coarseness.automatic()
        && options.coarseness.row_spacing() > 1
        && !crate::budget::first_found()
    {
        options.finer_levels(disk.ring.len()).collect()
    } else {
        Vec::new()
    };
    if !finer.is_empty() {
        // The requested spacing and the finer ones are fitted together. The requested
        // one ends the others once it settles the choice: a clean fit, or a failure
        // other than a deadline.
        /// The fits of one spacing job and the refinement window its result opens.
        struct Spacings {
            window: Option<f64>,
            fits: Vec<Fit>,
        }
        let own = options.clone();
        let run = &run;
        let requested: crate::budget::Job<'_, Spacings> = Box::new(move |trial: &Budget| {
            let fit = run(&own, trial);
            let settled = match &fit {
                Ok(fit) => fit.finished.status.clean(),
                Err(error) => !error.timed_out(),
            };
            Spacings {
                window: settled.then_some(0.),
                fits: vec![fit],
            }
        });
        let jobs: Vec<_> = finer
            .into_iter()
            .map(|level| {
                variant_job(Options {
                    coarseness: Coarseness::Level(level),
                    inset_grid_fallback: false,
                    ..options.clone()
                })
            })
            .collect();
        let others: crate::budget::Job<'_, Spacings> = Box::new(move |trial: &Budget| {
            let fits = crate::budget::together_in_window(
                trial,
                jobs,
                |fit: &Fit| fit.as_ref().is_ok_and(|fit| fit.finished.status.clean()),
                |_| Some(0.05),
            );
            Spacings { window: None, fits }
        });
        let mut fits =
            crate::budget::in_order(budget, vec![requested, others], |spacings| spacings.window)
                .into_iter()
                .flat_map(|spacings| spacings.fits);
        let requested = fits.next().expect("the requested spacing is fitted first");
        let mut fits: Vec<_> = fits.collect();
        let mut limited = false;
        let mut best = match requested {
            Ok(fit) => fit,
            Err(error) => {
                // A deadline on the requested spacing keeps a finer fit that finished.
                let ready = fits
                    .iter()
                    .position(Result::is_ok)
                    .filter(|_| error.timed_out());
                let Some(Ok(fit)) = ready.map(|index| fits.remove(index)) else {
                    return Err(error);
                };
                limited = true;
                fit
            }
        };
        // Spacings the requested fit ended early are not candidates.
        if limited || !best.finished.status.clean() {
            for fit in fits {
                match fit {
                    Ok(fit)
                        if fit.finished.status.surface.rank()
                            < best.finished.status.surface.rank() =>
                    {
                        best = fit
                    }
                    Ok(_) => (),
                    Err(error) if error.skip_candidate() => (),
                    Err(error) => return Err(error),
                }
            }
        }
        best.finished.status.limited |= limited;
        return Ok(best);
    }
    if !retry_density
        || !options.inset
        || !options
            .density
            .is_some_and(|DensityRequest { scan, .. }| scan == Scan::Exact)
    {
        return run(options, budget);
    }
    // Nearby counts are proposals for the same request. Only an admissible
    // result opens the refinement window, and completion order never breaks ties.
    // A completed trial must already own its score when a sibling
    // shortens the search window. Never measure the winner after expiry.
    /// A material fill and its audit key, which is also its comparison key.
    struct RatedFill {
        rating: crate::candidate_audit::Key,
        fit: MaterialFill,
    }
    type Rated = Result<RatedFill, FitFailure>;
    let jobs = [1., 1.1, 1. / 1.1, 1.25, 1. / 1.25]
        .into_iter()
        .map(|scale| {
            let variant = Options {
                trial_factor: options.trial_factor * scale,
                ..options.clone()
            };
            let (run, rank) = (&run, &rank);
            Box::new(move |trial: &Budget| {
                let mut fit = run(&variant, trial)?;
                if fit.finished.status.surface == SurfaceFit::Unmeasured && !first {
                    measure_surface_fit(disk, &mut fit.finished, &trial.publication())?;
                }
                Ok(RatedFill {
                    rating: rank(&mut fit)?,
                    fit,
                })
            }) as crate::budget::Job<'_, Rated>
        })
        .collect();
    let mut best = None;
    let mut failure = None;
    let results = {
        if first {
            crate::budget::in_order(budget, jobs, |fit| fit.is_ok().then_some(0.))
        } else {
            crate::budget::together(budget, jobs, |fit| {
                fit.as_ref()
                    .is_ok_and(|rated| rated.fit.finished.status.clean())
            })
        }
    };
    for result in results {
        match result {
            Ok(rated) => {
                // First Found cancels later scales on success. A later
                // scale that beat cancellation must not displace that same
                // success. All joins within each scale compete on cost.
                if best
                    .as_ref()
                    .is_none_or(|old: &RatedFill| !first && rated.rating < old.rating)
                {
                    best = Some(rated);
                }
            }
            Err(error) if error.skip_candidate() => {
                failure.get_or_insert(error);
            }
            Err(error) => return Err(error),
        }
    }
    best.map(|rated| rated.fit)
        .ok_or_else(|| failure.expect("the nominal count was attempted"))
}

#[allow(clippy::too_many_arguments)]
fn fit_materials(
    disk: &DiskInput,
    images: &[Image],
    maps: &crate::source_constraints::Maps,
    slots: Vec<i32>,
    options: &Options,
    allow_tris: bool,
    score: Score<'_>,
    budget: &Budget,
) -> Result<MaterialFill, FitFailure> {
    let members: BTreeSet<_> = disk.ring.iter().copied().collect();
    let masks: Vec<_> = images
        .iter()
        .filter_map(
            |Image {
                 ring: r, mask: m, ..
             }| (*m != 0 && r.iter().all(|v| members.contains(v))).then_some(*m),
        )
        .collect();
    let density = options.density.is_some();
    let finish_joined = |layout: Expanded, status: FitStatus| -> Result<Finished, FitFailure> {
        Ok(finish_geometry(
            disk.clone(),
            images.to_vec(),
            maps.clone(),
            options,
            &members,
            layout,
            status,
            budget,
        )?)
    };
    // Surface rows that carry the face slots come first: a disk and an adjacent band of
    // another material share their interface vertices by identity. Only when they have
    // no such layout does the material contest refill the domains.
    let spacing = options.coarseness.row_spacing();
    let factor = options.density.map(|_| options.trial_factor);
    let rows = if options.mode == "ADAPTIVE" {
        match surface_rows::build(disk, &slots, &masks, &options.axes, factor, spacing, budget) {
            Ok(rows) => rows,
            Err(Error::Solve { .. } | Error::Reflection) => None,
            Err(error) => return Err(error.into()),
        }
    } else {
        None
    };
    let checked =
        |layout: Expanded, labels: Vec<i32>, status: FitStatus| -> Result<_, FitFailure> {
            let mut finished = (|| -> Result<_, FitFailure> {
                let mut finished = finish_joined(layout, status.clone())?;
                // Like finishing itself, measuring the finished fill outlasts the search: a
                // deadline here would discard it.
                measure_surface_fit(disk, &mut finished, &budget.publication())?;
                Ok(finished)
            })()?;
            let missed = finished.status.surface.miss().is_some();
            // Finishing clears a fold by widening the gap, which only the fit below can close.
            let folded = finished
                .status
                .surface
                .measured()
                .is_some_and(|fit| fit.folded);
            let gap = finished
                .status
                .surface
                .measured()
                .map_or(0., |fit| fit.source_gap);
            let refine = options.walk.is_some()
                && options.mode == "ADAPTIVE"
                && !missed
                && gap > 16. * f64::from(f32::EPSILON)
                && budget.surface_cost(gap) > 0.;
            if (missed || folded || refine) && !crate::budget::first_found() {
                // The corrected fill when it ranks better. A passing walk probe can improve
                // placement without regenerating its join, so the same connectivity competes.
                let corrected = || -> Result<Option<SlottedFill>, FitFailure> {
                    let mut coverage = budget.clone();
                    if refine {
                        let attained = crate::row_source::RowSource::shared(disk, budget)?
                            .fill_widths(gap, labels.len());
                        coverage.retry_surface(attained / std::f64::consts::SQRT_2);
                    }
                    let Some(crate::work_queue::SlottedLayout { layout, slots }) =
                        surface_rows::fit_material_coverage(
                            disk,
                            &finished.records[0].layout,
                            &labels,
                            &masks,
                            &options.axes,
                            !refine && density && options.inset,
                            &coverage,
                        )?
                    else {
                        return Ok(None);
                    };
                    let mut result = finish_joined(layout, status)?;
                    measure_surface_fit(disk, &mut result, budget)?;
                    let assess = |fill: &Finished, labels: &[i32]| -> Result<_, FitFailure> {
                        let rank = crate::fill_score::Rank::measured(
                            crate::fill_score::Request::density(
                                factor.map(|f| f * disk.faces.len() as f64),
                            ),
                            crate::fill_score::Measures {
                                faces: labels.len(),
                                ..score(fill)?.measures(
                                    fill.status.surface.rank(),
                                    fill.status.surface.source_gap(),
                                    0,
                                )
                            },
                            budget,
                        );
                        let evidence = crate::candidate_audit::Score::ranked(rank)
                            .term("coverage_limit", coverage.surface_tolerance);
                        Ok(RankedLink {
                            rank,
                            link: fill.evidence("material coverage", evidence, budget, labels),
                        })
                    };
                    let RankedLink {
                        rank: before,
                        link: original,
                    } = assess(&finished, &labels)?;
                    finished.records[0].layout.candidate = Some(original.clone());
                    result.records[0].layout.candidate = Some(original);
                    let RankedLink { rank: after, link } = assess(&result, &slots)?;
                    result.records[0].layout.candidate = Some(link);
                    if crate::budget::tracing() {
                        eprintln!(
                            "material coverage measured {:?} before {:?}",
                            result.status.surface, finished.status.surface
                        );
                    }
                    Ok((after < before).then_some(SlottedFill {
                        finished: result,
                        slots,
                    }))
                };
                match corrected() {
                    Ok(Some(better)) => return Ok(better),
                    Ok(None) => (),
                    Err(error) if error.skip_candidate() => {
                        finished.status.limited |= error.timed_out();
                        if crate::budget::tracing() {
                            eprintln!("material coverage refused {:?}", Fault::from(error));
                        }
                    }
                    Err(error) => return Err(error),
                }
            }
            Ok(SlottedFill {
                finished,
                slots: labels,
            })
        };
    if let Some(crate::work_queue::SlottedLayout {
        layout,
        slots: labels,
    }) = rows
    {
        let status = FitStatus {
            level: (!density).then_some(Level::Spacing(spacing)),
            ..Default::default()
        };
        match checked(layout, labels, status) {
            Ok(SlottedFill { finished, slots }) => {
                return Ok(MaterialFill {
                    finished,
                    slots,
                    used: Vec::new(),
                });
            }
            Err(error) if error.skip_candidate() && !error.timed_out() => (),
            Err(error) => return Err(error),
        }
    }
    let fit = crate::material_disk::Options {
        fit: options.clone(),
    };
    let crate::material_disk::Chosen {
        fill:
            crate::work_queue::SlottedLayout {
                layout,
                slots: materials,
            },
        limited,
        used,
    } = disk.contest(
        slots,
        masks.clone(),
        maps,
        Some(disk.faces.iter().copied().collect()),
        &fit,
        budget,
        allow_tris,
    )?;
    let status = FitStatus {
        limited,
        ..Default::default()
    };
    let SlottedFill { finished, slots } = checked(layout, materials, status)?;
    Ok(MaterialFill {
        finished,
        slots,
        used,
    })
}
