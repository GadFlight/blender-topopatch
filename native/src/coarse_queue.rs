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
    phase: usize,
    examined: usize,
    status: &'static str,
    exhausted: bool,
    rank: Vec<f64>,
}

type Delivery = (usize, usize, Expanded, bool);
type GoalScored = (usize, usize, Expanded, crate::flow::LayoutAssessment, usize);
type Summary = (usize, usize, &'static str, usize, Vec<f64>);

pub(crate) type CoarseChoice = (Expanded, crate::flow::LayoutAssessment, usize, usize, bool);

#[allow(clippy::too_many_arguments)]
pub(crate) fn choose_levels(
    py: Python<'_>,
    boundary: &crate::search_boundary::SearchBoundary,
    normal: Point,
    masks: Vec<u8>,
    start: usize,
    automatic: bool,
    chart: Option<&crate::surface_coordinates::Chart>,
    strength: f32,
    goal: Option<&crate::goal_projection::GoalProjection>,
    budget: &crate::budget::Budget,
) -> PyResult<Option<CoarseChoice>> {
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
    let mut best: Option<CoarseChoice> = None;
    let mut failed = BTreeSet::new();
    let result = (|| -> PyResult<()> {
        for level in (2..=start.min(count.div_ceil(4).max(2))).rev() {
            let refinement;
            let budget = if let Some(choice) = &best {
                refinement = crate::budget::refined_budget(budget.clone(), choice.1.1.1);
                &refinement
            } else {
                budget
            };
            budget.check()?;
            let limit = best.as_ref().map(|_| if level == 2 { 4 } else { 1024 });
            let key = (coarse_count(count, level), level.min(4), limit);
            if automatic && failed.contains(&key) {
                continue;
            }
            let context = &context;
            // One level's queue: ordinary, or constructive. The choice and whether the
            // queue's outcome is independent of coarse spacing.
            let evaluate = |py: Python<'_>, constructed: bool, budget: &crate::budget::Budget| {
                let mut queue = if constructed {
                    context.for_constructive(py, level, budget.remaining())?
                } else {
                    context.for_levels(py, vec![level], budget.remaining(), false, limit)?
                };
                let choice = (|| -> PyResult<_> {
                    if let Some(chart) = chart {
                        queue.set_mapping(chart.clone(), strength)?;
                    }
                    let result = if let Some(goal) = goal {
                        queue.take_goal_scored(py, goal)?
                    } else {
                        queue.take_scored(py)?.map(|(s, l, c, r)| (s, l, c, r, 0))
                    };
                    Ok(result
                        .map(|(_, level, patch, rank, missed)| (patch, rank, level, missed, false)))
                })();
                queue.close(py);
                choice.map(|choice| (choice, queue.spacing_independent()))
            };
            // Manual coarseness also builds the level constructively; both queues run
            // together with the whole deadline and the ordinary one is preferred.
            let results = if automatic {
                vec![evaluate(py, false, budget)]
            } else {
                let jobs: Vec<crate::budget::Job<'_, _>> = vec![
                    Box::new(|budget| Python::attach(|py| evaluate(py, false, budget))),
                    Box::new(|budget| Python::attach(|py| evaluate(py, true, budget))),
                ];
                crate::budget::together(py, budget, jobs, |result| {
                    matches!(result, Ok((Some(_), _)))
                })
            };
            let mut deferred = None;
            for result in results {
                let (choice, independent) = match result {
                    Ok((choice, independent)) => (Ok(choice), independent),
                    Err(e) => (Err(e), false),
                };
                match choice {
                    Ok(Some(candidate)) => {
                        let improves = best.as_ref().is_none_or(|old| {
                            candidate
                                .3
                                .cmp(&old.3)
                                .then_with(|| {
                                    crate::preview_plan::compare(
                                        crate::preview_plan::layout_rank(candidate.1),
                                        crate::preview_plan::layout_rank(old.1),
                                    )
                                })
                                .is_lt()
                        });
                        if improves && (automatic || best.is_none()) {
                            best = Some(candidate);
                        }
                    }
                    Ok(None) if automatic && independent => {
                        failed.insert(key);
                    }
                    Ok(None) => (),
                    Err(e)
                        if !automatic
                            && e.is_instance_of::<pyo3::exceptions::PyTimeoutError>(py) =>
                    {
                        deferred = Some(e);
                    }
                    Err(e) => return Err(e),
                }
            }
            if !automatic && let Some(choice) = &mut best {
                choice.4 |= deferred.is_some();
                return Ok(());
            }
            if let Some(e) = deferred {
                return Err(e);
            }
        }
        Ok(())
    })();
    context.close(py);
    if let Err(e) = result {
        if let Some(candidate) = best.as_mut()
            && e.is_instance_of::<pyo3::exceptions::PyTimeoutError>(py)
        {
            candidate.4 = true;
        } else {
            return Err(e);
        }
    }
    Ok(best)
}

#[pyclass]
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
    mapping: Option<(crate::surface_coordinates::Chart, f32)>,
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
                    phase,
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
            mapping: None,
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
}

#[pymethods]
impl CoarseQueue {
    #[new]
    #[allow(clippy::too_many_arguments)]
    #[pyo3(signature=(boundary, normal, outside, levels, masks=Vec::new(), tolerance=1e-5,
                       seconds=None, regular_only=false, spec_limit=None))]
    fn new(
        py: Python<'_>,
        boundary: Vec<Point>,
        normal: Point,
        outside: crate::flow::OutsideInput,
        levels: Vec<usize>,
        masks: Vec<u8>,
        tolerance: f64,
        seconds: Option<f64>,
        regular_only: bool,
        spec_limit: Option<usize>,
    ) -> PyResult<Self> {
        if boundary.len() < 4
            || !boundary.len().is_multiple_of(2)
            || levels.iter().any(|&level| level < 2)
        {
            return Err(PyValueError::new_err(
                "Invalid coarse search levels/boundary",
            ));
        }
        let mut queue = LayoutQueue::new(seconds, 64, true, true, masks.clone(), tolerance)?;
        let full = queue.add_context(boundary.clone(), normal)?;
        queue.set_ranking(py, full, outside)?;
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

    fn for_levels(
        &self,
        py: Python<'_>,
        levels: Vec<usize>,
        seconds: Option<f64>,
        regular_only: bool,
        spec_limit: Option<usize>,
    ) -> PyResult<Self> {
        let (boundary, normal, outside) = self.queue.shared_context(self.full)?;
        let mut queue =
            LayoutQueue::new(seconds, 64, true, true, self.masks.clone(), self.tolerance)?;
        let full = queue.add_shared_context(boundary, normal, outside);
        Self::from_queue(
            py,
            queue,
            full,
            levels,
            self.masks.clone(),
            self.tolerance,
            regular_only,
            spec_limit,
        )
    }

    fn for_constructive(
        &self,
        py: Python<'_>,
        spacing: usize,
        seconds: Option<f64>,
    ) -> PyResult<Self> {
        let (boundary, normal, outside) = self.queue.shared_context(self.full)?;
        let mut queue =
            LayoutQueue::new(seconds, 64, true, true, self.masks.clone(), self.tolerance)?;
        let full = queue.add_shared_context(boundary.clone(), normal, outside);
        let end = crate::budget::deadline(
            Instant::now(),
            queue.remaining(),
            "Invalid constructive deadline",
        )?;
        let plans = py
            .detach(|| constructed_sources(&boundary, spacing, &self.masks, self.tolerance, end))?;
        let mut sources = Vec::new();
        for (phase, (starts, spec)) in plans.into_iter().enumerate() {
            queue.check()?;
            let context = queue.add_constructed_context(full, starts, spacing, spec)?;
            sources.push(Source {
                context: Some(context),
                spacing,
                phase,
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
            masks: self.masks.clone(),
            tolerance: self.tolerance,
            mapping: None,
        })
    }

    fn set_mapping(
        &mut self,
        chart: crate::surface_coordinates::Chart,
        strength: f32,
    ) -> PyResult<()> {
        let (ring, _, _) = self.queue.shared_context(self.full)?;
        if !strength.is_finite() || strength < 0. || !chart.matches_boundary(&ring) {
            return Err(Error::Invalid("Invalid coarse source mapping").into());
        }
        self.mapping = Some((chart, strength));
        Ok(())
    }

    fn take_scored(
        &mut self,
        py: Python<'_>,
    ) -> PyResult<Option<(usize, usize, Expanded, crate::flow::LayoutAssessment)>> {
        loop {
            let Some((source, spacing, candidate, _)) = self.take_ready(py)? else {
                return Ok(None);
            };
            let mapped = if let Some((chart, strength)) = &self.mapping {
                py.detach(|| {
                    chart.project_checked(
                        &candidate.input.1,
                        &candidate.input.2,
                        *strength,
                        &crate::budget::Budget::start(self.queue.remaining()),
                    )
                })?
                .map(|(points, faces)| Expanded::mapped(candidate.input.0, points, faces))
            } else {
                Some(candidate.clone())
            };
            let Some(mapped) = mapped else {
                self.reject(&candidate)?;
                continue;
            };
            let rank = self.queue.rank(py, &mapped)?;
            return Ok(Some((source, spacing, candidate, rank)));
        }
    }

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
            self.admit()?;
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

    fn accept(&mut self, index: usize, rank: Vec<f64>, finish_level: bool) -> PyResult<()> {
        if self.closed {
            return Err(PyValueError::new_err("Closed coarse queue"));
        }
        if self
            .delivered
            .as_ref()
            .is_none_or(|(source, _, _)| *source != index)
        {
            return Err(PyValueError::new_err(
                "Acceptance does not match delivered candidate",
            ));
        }
        self.delivered = None;
        self.sources[index].status = "valid";
        self.sources[index].rank = rank;
        if finish_level {
            self.finished.insert(self.sources[index].spacing);
        }
        Ok(())
    }

    fn rank(
        &self,
        py: Python<'_>,
        candidate: &Expanded,
    ) -> PyResult<crate::flow::LayoutAssessment> {
        self.queue.rank(py, candidate)
    }
    fn summary(&self) -> Vec<Summary> {
        self.sources
            .iter()
            .map(|s| (s.spacing, s.phase, s.status, s.examined, s.rank.clone()))
            .collect()
    }
    fn close(&mut self, py: Python<'_>) {
        self.closed = true;
        self.queue.close(py);
        self.ready.clear();
    }
    #[getter]
    fn spacing_independent(&self) -> bool {
        self.queue.coarse_spacing_independent()
    }
    #[getter]
    fn completed(&self) -> usize {
        self.completed
    }
    #[getter]
    fn capacity(&self) -> usize {
        64
    }
    #[getter]
    fn workers_used(&self) -> usize {
        self.queue.stats().0
    }
    #[getter]
    fn generated(&self) -> usize {
        self.queue.stats().1
    }
    #[getter]
    fn fitted(&self) -> usize {
        self.queue.stats().2
    }
    #[getter]
    fn active_jobs(&self) -> usize {
        self.queue.stats().3
    }
}

#[cfg(test)]
#[path = "../../tests/coarse_queue.rs"]
mod tests;

#[cfg(test)]
#[path = "../../tests/constructive_coarse.rs"]
mod constructed_tests;
