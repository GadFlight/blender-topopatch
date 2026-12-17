// SPDX-License-Identifier: CC0-1.0
//! Coarse source rotation, bounded admission and rejected-completion bookkeeping.
//! Only usable owned candidates and operation summaries cross the Python boundary.
use crate::adaptive::Input;
use crate::work_queue::{Expanded, Fitted, LayoutQueue};
use crate::{Point, errors::Error};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use std::collections::{BTreeMap, BTreeSet, VecDeque};
use std::sync::Arc;
use std::time::Instant;

/// The even coarse rim size for a full rim sampled at this spacing.
fn coarse_count(count: usize, spacing: usize) -> usize {
    let coarse = count.div_ceil(spacing).max(4);
    (coarse + coarse % 2).min(count)
}

fn constructed_sources(
    boundary: &[Point],
    spacing: usize,
    masks: &[u8],
    tolerance: f64,
    end: Option<Instant>,
) -> Result<Vec<(Vec<usize>, crate::layout::Spec)>, Error> {
    let count = boundary.len();
    if spacing < 2 || count < 4 || !count.is_multiple_of(2) {
        return Err(Error::Invalid("Invalid constructive coarse request"));
    }
    if masks.len() > 1 {
        return Ok(Vec::new());
    }
    let seconds = || end.map(|end| end.saturating_duration_since(Instant::now()).as_secs_f64());
    let points = boundary
        .iter()
        .map(|p| p.map(f64::from))
        .collect::<Vec<_>>();
    let Some(maps) = crate::reflection::maps(
        &points,
        &[(0..count).collect()],
        masks,
        tolerance,
        seconds(),
    )?
    else {
        return Ok(Vec::new());
    };
    let fixed: Vec<_> = maps.first().map_or_else(Vec::new, |map| {
        map.iter()
            .enumerate()
            .filter_map(|(i, &v)| (i == v).then_some(i))
            .collect()
    });
    if !masks.is_empty() && fixed.len() != 2 {
        return Ok(Vec::new());
    }
    let coarse = coarse_count(count, spacing);
    let uniform = (0..coarse)
        .map(|i| boundary[i * count / coarse])
        .collect::<Vec<_>>();
    let check = || crate::coarse::check(end);
    let mut specs = crate::partition::Specs::new(&uniform, false, Some(64), &check)?;
    let seams = if masks.is_empty() {
        vec![None]
    } else {
        (0..coarse / 2).map(Some).collect()
    };
    let mut seen = BTreeSet::new();
    let mut result = Vec::new();
    while let Some(spec) = specs.next() {
        check()?;
        let layout = crate::layout::generate(&spec, coarse, check)?;
        let faces = layout
            .4
            .iter()
            .map(|face| {
                face.iter()
                    .map(|&v| if v < coarse { (v + spec.3) % coarse } else { v })
                    .collect()
            })
            .collect::<Vec<_>>();
        for &seam in &seams {
            check()?;
            let Some(spans) = crate::coarse::balanced_counts(&faces, coarse, count, seam, end)?
            else {
                continue;
            };
            let offset = seam.map_or(0, |seam| {
                (fixed[0] + count - spans[..seam].iter().sum::<usize>()) % count
            });
            let mut position = offset;
            let starts = spans
                .iter()
                .map(|&span| {
                    let value = position;
                    position = (position + span) % count;
                    value
                })
                .collect::<Vec<_>>();
            if seen.insert((starts.clone(), spec.clone())) {
                result.push((starts, spec.clone()));
            }
            if result.len() == 256 {
                return Ok(result);
            }
        }
    }
    Ok(result)
}

struct Source {
    context: Option<usize>,
    spacing: usize,
    examined: usize,
    status: &'static str,
    exhausted: bool,
    rank: Vec<f64>,
}

type Delivery = (usize, usize, Expanded, bool);
type GoalScored = (usize, usize, Expanded, crate::flow::LayoutAssessment, usize);

/// One coarse level's result: the selected fill and its level.
pub(crate) type LevelOutcome = PyResult<Option<(crate::full_search::Selected, usize)>>;

/// The boundary, ranking context and symmetry every coarse queue of one search reads.
pub(crate) struct Shared {
    boundary: Arc<Vec<Point>>,
    normal: Point,
    outside: Arc<crate::flow::OutsideContext>,
    masks: Vec<u8>,
    tolerance: f64,
}

/// Jobs that fit the coarse levels from `start` down to two, coarsest first, for the
/// caller to run together with the full-resolution search.
///
/// Auto runs levels with the same coarse rim in one job, coarsest first: a finer one runs
/// only when the coarser one's outcome depended on its spacing, since otherwise it would
/// repeat it exactly. A manual level also builds its layouts constructively, together
/// with the ordinary queue, which is preferred.
#[allow(clippy::too_many_arguments)]
pub(crate) fn level_jobs<'a>(
    py: Python<'_>,
    boundary: &crate::search_boundary::SearchBoundary,
    normal: Point,
    masks: Vec<u8>,
    start: usize,
    automatic: bool,
    goal: Option<&'a crate::goal_projection::GoalProjection>,
    budget: &crate::budget::Budget,
) -> PyResult<Vec<crate::budget::Job<'a, LevelOutcome>>> {
    let count = boundary.ring.len();
    let mut context = CoarseQueue::from_shared(
        py,
        boundary.ring.clone(),
        normal,
        boundary.flow.clone(),
        Vec::new(),
        masks,
        crate::reflection::MIRROR_DISTANCE,
        budget.remaining(),
        false,
        None,
    )?;
    let shared = context.shared();
    context.close(py);
    let shared = Arc::new(shared?);
    let mut groups: Vec<((usize, usize), Vec<usize>)> = Vec::new();
    for level in (2..=start.min(count.div_ceil(4).max(2))).rev() {
        let key = (coarse_count(count, level), level.min(4));
        match groups
            .iter_mut()
            .find(|(other, _)| automatic && *other == key)
        {
            Some((_, levels)) => levels.push(level),
            None => groups.push((key, vec![level])),
        }
    }
    // One level's queue, ordinary or constructive: its choice and whether the queue's
    // outcome is independent of coarse spacing.
    let evaluate = move |py: Python<'_>,
                         shared: &Shared,
                         level: usize,
                         constructed: bool,
                         budget: &crate::budget::Budget| {
        let mut queue = if constructed {
            CoarseQueue::constructive(py, shared, level, budget.remaining())?
        } else {
            CoarseQueue::ordinary(py, shared, vec![level], budget.remaining(), false, None)?
        };
        let choice = (|| -> PyResult<_> {
            let result = if let Some(goal) = goal {
                queue.take_goal_scored(py, goal)?
            } else {
                queue.take_scored(py)?.map(|(s, l, c, r)| (s, l, c, r, 0))
            };
            Ok(result.map(|(_, level, patch, rank, missed)| {
                ((patch, rank, "coarse fill", false, missed), level)
            }))
        })();
        queue.close(py);
        choice.map(|choice| (choice, queue.spacing_independent()))
    };
    let jobs = groups
        .into_iter()
        .map(|(_, levels)| {
            let shared = shared.clone();
            Box::new(move |budget: &crate::budget::Budget| -> LevelOutcome {
                Python::attach(|py| {
                    if automatic {
                        let mut best: Option<(crate::full_search::Selected, usize)> = None;
                        for level in levels {
                            let (choice, independent) =
                                evaluate(py, &shared, level, false, budget)?;
                            // Levels run coarsest first; ties go to the finer one.
                            if let Some(choice) = choice
                                && best
                                    .as_ref()
                                    .is_none_or(|old| wins(&choice.0, &old.0, true))
                            {
                                best = Some(choice);
                            }
                            if independent {
                                break;
                            }
                        }
                        return Ok(best);
                    }
                    let level = levels[0];
                    let jobs: Vec<crate::budget::Job<'_, _>> = vec![
                        Box::new(|budget| {
                            Python::attach(|py| evaluate(py, &shared, level, false, budget))
                        }),
                        Box::new(|budget| {
                            Python::attach(|py| evaluate(py, &shared, level, true, budget))
                        }),
                    ];
                    let first = crate::budget::current_refinement().1;
                    let results = crate::budget::compete(py, budget, jobs, |result| {
                        matches!(result, Ok((Some(_), _)))
                    });
                    let mut timeout = None;
                    let mut chosen: Option<(crate::full_search::Selected, usize)> = None;
                    for result in results {
                        match result {
                            Ok((Some(choice), _))
                                if chosen
                                    .as_ref()
                                    .is_none_or(|old| !first && wins(&choice.0, &old.0, false)) =>
                            {
                                chosen = Some(choice)
                            }
                            Ok(_) => (),
                            Err(e) if e.is_instance_of::<pyo3::exceptions::PyTimeoutError>(py) => {
                                timeout = Some(e);
                            }
                            Err(e) => return Err(e),
                        }
                    }
                    match (chosen, timeout) {
                        (Some(mut choice), timeout) => {
                            choice.0.3 |= timeout.is_some() && budget.expired();
                            Ok(Some(choice))
                        }
                        (None, Some(e)) => Err(e),
                        (None, None) => Ok(None),
                    }
                })
            }) as crate::budget::Job<'a, LevelOutcome>
        })
        .collect();
    Ok(jobs)
}

/// Whether `a`, found after `b`, replaces it: it fits the goal with fewer missed points,
/// or as many and a better layout rank, or ties when `ties` is set.
pub(crate) fn wins(
    a: &crate::full_search::Selected,
    b: &crate::full_search::Selected,
    ties: bool,
) -> bool {
    let order = a.4.cmp(&b.4).then_with(|| {
        crate::preview_plan::compare(
            crate::preview_plan::layout_rank(a.1),
            crate::preview_plan::layout_rank(b.1),
        )
    });
    order.is_lt() || ties && order.is_eq()
}

pub(crate) struct CoarseQueue {
    queue: LayoutQueue,
    full: usize,
    sources: Vec<Source>,
    order: VecDeque<usize>,
    pending: BTreeMap<usize, (usize, bool)>,
    ready: BTreeMap<usize, Result<Fitted, Error>>,
    finished: BTreeSet<usize>,
    window: usize,
    completed: usize,
    delivered: Option<(usize, bool, Arc<Input>)>,
    closed: bool,
    masks: Vec<u8>,
    tolerance: f64,
}

impl CoarseQueue {
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn from_shared(
        py: Python<'_>,
        boundary: Arc<Vec<Point>>,
        normal: Point,
        outside: Arc<crate::flow::OutsideContext>,
        levels: Vec<usize>,
        masks: Vec<u8>,
        tolerance: f64,
        seconds: Option<f64>,
        regular_only: bool,
        spec_limit: Option<usize>,
    ) -> PyResult<Self> {
        if boundary.len() < 4
            || !boundary.len().is_multiple_of(2)
            || levels.iter().any(|&v| v < 2)
            || boundary
                .iter()
                .flatten()
                .chain(normal.iter())
                .any(|v| !v.is_finite())
        {
            return Err(Error::Invalid("Invalid coarse search levels/boundary").into());
        }
        let mut queue = LayoutQueue::new(seconds, 64, true, true, masks.clone(), tolerance)?;
        py.detach(|| {
            outside.validate_candidate(
                &(
                    boundary.iter().map(|p| p.map(f64::from)).collect(),
                    Vec::new(),
                ),
                &|| queue.check(),
            )
        })?;
        let full = queue.add_shared_context(boundary, normal, outside);
        Self::from_queue(
            py,
            queue,
            full,
            levels,
            masks,
            tolerance,
            regular_only,
            spec_limit,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn from_queue(
        py: Python<'_>,
        mut queue: LayoutQueue,
        full: usize,
        levels: Vec<usize>,
        masks: Vec<u8>,
        tolerance: f64,
        regular_only: bool,
        spec_limit: Option<usize>,
    ) -> PyResult<Self> {
        if levels.iter().any(|&level| level < 2) {
            return Err(Error::Invalid("Invalid coarse search levels").into());
        }
        let (boundary, _, _) = queue.shared_context(full)?;
        let mut sources = Vec::new();
        let mut order = VecDeque::new();
        for spacing in levels {
            let count = boundary.len();
            let coarse = coarse_count(count, spacing);
            for phase in 0..spacing.min(4) {
                queue.check()?;
                let starts: Vec<_> = (0..coarse)
                    .map(|i| (phase + i * count / coarse) % count)
                    .collect();
                let ring: Vec<_> = starts.iter().map(|&i| boundary[i].map(f64::from)).collect();
                let maps = if masks.is_empty() {
                    Some(Vec::new())
                } else {
                    py.detach(|| {
                        crate::reflection::maps(
                            &ring,
                            &[(0..coarse).collect()],
                            &masks,
                            tolerance,
                            queue.remaining(),
                        )
                    })?
                };
                let symmetric = maps.is_some();
                let context = if let Some(maps) = maps {
                    let context = queue.add_coarse_context(
                        py,
                        full,
                        starts,
                        spacing,
                        regular_only,
                        spec_limit,
                    )?;
                    queue.screen_rotations(context, maps);
                    Some(context)
                } else {
                    None
                };
                if context.is_some() {
                    order.push_back(sources.len());
                }
                sources.push(Source {
                    context,
                    spacing,
                    examined: 0,
                    status: if symmetric {
                        "pending"
                    } else {
                        "coarse_boundary_asymmetry"
                    },
                    rank: Vec::new(),
                    exhausted: false,
                });
            }
        }
        Ok(Self {
            queue,
            full,
            sources,
            order,
            pending: BTreeMap::new(),
            ready: BTreeMap::new(),
            finished: BTreeSet::new(),
            window: 8,
            completed: 0,
            delivered: None,
            closed: false,
            masks,
            tolerance,
        })
    }

    fn shared(&self) -> PyResult<Shared> {
        let (boundary, normal, outside) = self.queue.shared_context(self.full)?;
        Ok(Shared {
            boundary,
            normal,
            outside,
            masks: self.masks.clone(),
            tolerance: self.tolerance,
        })
    }

    /// A queue sampling the coarse rims of `levels`.
    fn ordinary(
        py: Python<'_>,
        shared: &Shared,
        levels: Vec<usize>,
        seconds: Option<f64>,
        regular_only: bool,
        spec_limit: Option<usize>,
    ) -> PyResult<Self> {
        let mut queue = LayoutQueue::new(
            seconds,
            64,
            true,
            true,
            shared.masks.clone(),
            shared.tolerance,
        )?;
        let full = queue.add_shared_context(
            shared.boundary.clone(),
            shared.normal,
            shared.outside.clone(),
        );
        Self::from_queue(
            py,
            queue,
            full,
            levels,
            shared.masks.clone(),
            shared.tolerance,
            regular_only,
            spec_limit,
        )
    }

    /// A queue of the layouts constructed for one coarse spacing.
    fn constructive(
        py: Python<'_>,
        shared: &Shared,
        spacing: usize,
        seconds: Option<f64>,
    ) -> PyResult<Self> {
        let mut queue = LayoutQueue::new(
            seconds,
            64,
            true,
            true,
            shared.masks.clone(),
            shared.tolerance,
        )?;
        let full = queue.add_shared_context(
            shared.boundary.clone(),
            shared.normal,
            shared.outside.clone(),
        );
        let end = crate::budget::deadline(
            Instant::now(),
            queue.remaining(),
            "Invalid constructive deadline",
        )?;
        let plans = py.detach(|| {
            constructed_sources(
                &shared.boundary,
                spacing,
                &shared.masks,
                shared.tolerance,
                end,
            )
        })?;
        let mut sources = Vec::new();
        for (starts, spec) in plans {
            queue.check()?;
            let context = queue.add_constructed_context(full, starts, spacing, spec)?;
            sources.push(Source {
                context: Some(context),
                spacing,
                examined: 0,
                status: "pending",
                exhausted: false,
                rank: Vec::new(),
            });
        }
        let order = (0..sources.len()).collect();
        Ok(Self {
            queue,
            full,
            sources,
            order,
            pending: BTreeMap::new(),
            ready: BTreeMap::new(),
            finished: BTreeSet::new(),
            window: 8,
            completed: 0,
            delivered: None,
            closed: false,
            masks: shared.masks.clone(),
            tolerance: shared.tolerance,
        })
    }

    fn widen(&mut self) {
        self.window = 64.min(self.window * 2);
    }

    fn admit(&mut self) -> PyResult<()> {
        while self.pending.len() < self.window {
            self.queue.check()?;
            // Finer levels are fallback, not competitors racing unfinished coarser work.
            let active = self
                .order
                .iter()
                .copied()
                .chain(self.pending.values().map(|&(index, _)| index))
                .map(|index| self.sources[index].spacing)
                .filter(|spacing| !self.finished.contains(spacing))
                .max();
            let Some(spacing) = active else {
                break;
            };
            let Some(position) = self
                .order
                .iter()
                .position(|&index| self.sources[index].spacing == spacing)
            else {
                break;
            };
            let index = self.order.remove(position).unwrap();
            let context = self.sources[index]
                .context
                .ok_or(Error::Invalid("Missing coarse context"))?;
            let reused = self.sources[..index]
                .iter()
                .enumerate()
                .any(|(previous, source)| {
                    source.exhausted
                        && source.rank.is_empty()
                        && !self.pending.values().any(|&(row, _)| row == previous)
                        && source
                            .context
                            .is_some_and(|old| self.queue.equivalent_coarse_contexts(old, context))
                });
            if reused {
                self.sources[index].exhausted = true;
                self.sources[index].status = "equivalent_failure";
                continue;
            }
            let source = &mut self.sources[index];
            if let Some(job) = self.queue.submit_coarse(context)? {
                self.pending.insert(job, (index, false));
                self.order.push_back(index);
            } else {
                source.status = "exhausted";
                source.exhausted = true;
            }
        }
        Ok(())
    }

    fn refine(&mut self, source: usize, candidate: &Expanded) -> PyResult<()> {
        let job = self.queue.submit_expansion(self.full, candidate)?;
        self.pending.insert(job, (source, true));
        self.sources[source].status = "fine_fit_queued";
        Ok(())
    }

    fn take_scored(
        &mut self,
        py: Python<'_>,
    ) -> PyResult<Option<(usize, usize, Expanded, crate::flow::LayoutAssessment)>> {
        let Some((source, spacing, candidate, _)) = self.take_ready(py)? else {
            return Ok(None);
        };
        let rank = self.queue.rank(py, &candidate)?;
        Ok(Some((source, spacing, candidate, rank)))
    }
}

impl CoarseQueue {
    fn take_goal_scored(
        &mut self,
        py: Python<'_>,
        goal: &crate::goal_projection::GoalProjection,
    ) -> PyResult<Option<GoalScored>> {
        loop {
            let Some((source, spacing, candidate, _)) = self.take_ready(py)? else {
                return Ok(None);
            };
            let projected = py.detach(|| {
                goal.mapped(
                    &candidate,
                    &crate::budget::Budget::start(self.queue.remaining()),
                )
            })?;
            let Some((physical, missed)) = projected else {
                self.reject(&candidate)?;
                continue;
            };
            let rank = self.queue.rank(py, &physical)?;
            return Ok(Some((source, spacing, candidate, rank, missed)));
        }
    }

    fn take_ready(&mut self, py: Python<'_>) -> PyResult<Option<Delivery>> {
        if self.closed {
            return Err(PyValueError::new_err("Closed coarse queue"));
        }
        if self.delivered.is_some() {
            return Err(PyValueError::new_err(
                "Previous coarse candidate needs acceptance or rejection",
            ));
        }
        loop {
            // Admission generates and screens layouts: it needs no Python, and the
            // coarse workers beside this queue do.
            py.detach(|| self.admit())?;
            if self.pending.is_empty() {
                return Ok(None);
            }
            // Fitting is parallel; selection follows stable submission order.
            let job = *self.pending.keys().next().unwrap();
            let result = loop {
                if let Some(result) = self.ready.remove(&job) {
                    break result;
                }
                let (completed, result) = self.queue.completed(py)?;
                self.ready.insert(completed, result);
            };
            let (index, refined) = self
                .pending
                .remove(&job)
                .ok_or(Error::Invalid("Unknown coarse completion"))?;
            self.completed += 1;
            if self.finished.contains(&self.sources[index].spacing) {
                continue;
            }
            if !refined {
                self.sources[index].examined += 1;
            }
            let fitted = match result {
                Ok(fitted) => fitted,
                Err(Error::Solve(..)) => {
                    self.sources[index].status = if refined {
                        "fine_fit_failed"
                    } else {
                        "coarse_fit_failed"
                    };
                    self.widen();
                    continue;
                }
                Err(error) => return Err(crate::errors::failed_job(py, job, error)),
            };
            let candidate = if refined {
                self.queue.accepted_fit(self.full, &fitted)?
            } else {
                self.queue.expand(
                    py,
                    self.sources[index]
                        .context
                        .ok_or(Error::Invalid("Missing coarse source context"))?,
                    &fitted,
                )?
            };
            let Some(candidate) = candidate else {
                self.sources[index].status = if refined {
                    "fine_fit_failed"
                } else {
                    "expansion_failed"
                };
                self.widen();
                continue;
            };
            if !candidate.valid() {
                self.refine(index, &candidate)?;
                continue;
            }
            self.delivered = Some((index, refined, candidate.input.clone()));
            return Ok(Some((
                index,
                self.sources[index].spacing,
                candidate,
                refined,
            )));
        }
    }

    fn reject(&mut self, candidate: &Expanded) -> PyResult<()> {
        if self.closed {
            return Err(PyValueError::new_err("Closed coarse queue"));
        }
        let (index, refined, input) = self
            .delivered
            .as_ref()
            .ok_or(Error::Invalid("No delivered coarse candidate"))?;
        if !Arc::ptr_eq(input, &candidate.input) {
            return Err(PyValueError::new_err(
                "Rejection does not match delivered candidate",
            ));
        }
        let (index, refined) = (*index, *refined);
        self.delivered = None;
        if refined {
            self.sources[index].status = "fine_fit_failed";
            self.widen();
        } else {
            self.refine(index, candidate)?;
        }
        Ok(())
    }

    fn close(&mut self, py: Python<'_>) {
        self.closed = true;
        self.queue.close(py);
        self.ready.clear();
    }
    fn spacing_independent(&self) -> bool {
        self.queue.coarse_spacing_independent()
    }
}

#[cfg(test)]
#[path = "../../tests/constructive_coarse.rs"]
mod constructed_tests;
