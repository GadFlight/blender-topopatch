// SPDX-License-Identifier: CC0-1.0
//! Retain a virtual remainder's geometry, fan facts and exterior through its search.
use crate::{
    Point, adaptive::FullResolutionQueue, errors::Error, neighborhood::BoundaryRows,
    preview_plan::FullPlan,
};
use pyo3::prelude::*;
use std::sync::Arc;

pub(crate) struct SearchBoundary {
    pub(crate) ring: Arc<Vec<Point>>,
    pub(crate) flow: Arc<crate::flow::OutsideContext>,
    counts: Vec<usize>,
    valences: Vec<usize>,
    pub(crate) eligible: bool,
    pub(crate) open_rim: bool,
    pub(crate) chords: Vec<(usize, usize)>,
}
impl SearchBoundary {
    /// Choose the Adaptive layout of this boundary.
    ///
    /// The coarse levels from `start` down to two and the full-resolution search run
    /// together, in that preference order. Auto keeps the fill with the fewest points
    /// off the goal and then the best layout rank, ties going to the coarser level, under
    /// the operator's search effort. A manual coarseness keeps the first level, in that
    /// order, that has a fill.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn adaptive_layout(
        &self,
        py: Python<'_>,
        normal: Point,
        masks: Vec<u8>,
        start: usize,
        automatic: bool,
        seconds: Option<f64>,
        goal: Option<crate::goal_projection::GoalProjection>,
    ) -> PyResult<Option<(crate::full_search::Selected, usize)>> {
        if !crate::budget::valid_seconds(seconds) {
            return Err(Error::Invalid("Invalid adaptive search input").into());
        }
        let budget = crate::budget::Budget::start(seconds);
        let tolerance = crate::reflection::MIRROR_DISTANCE;
        let mut jobs = if start > 1 {
            crate::coarse_queue::level_jobs(
                py,
                self,
                normal,
                masks.clone(),
                start,
                automatic,
                goal.as_ref(),
                &budget,
            )?
        } else {
            Vec::new()
        };
        // A ring of twelve or more also tries three-sided layouts, alongside the full
        // search, which they replace only with a better fill.
        let full_resolution =
            |budget: &crate::budget::Budget| -> crate::coarse_queue::LevelOutcome {
                Python::attach(|py| {
                    let full_search = |budget: &crate::budget::Budget| {
                        Python::attach(|py| {
                            self.search(
                                py,
                                normal,
                                masks.clone(),
                                tolerance,
                                budget.remaining(),
                                false,
                                goal.clone(),
                            )
                        })
                    };
                    let three_sided = |budget: &crate::budget::Budget| {
                        Python::attach(|py| {
                            self.three_sided(
                                py,
                                normal,
                                masks.clone(),
                                tolerance,
                                budget.remaining(),
                                goal.as_ref(),
                            )
                        })
                    };
                    if self.ring.len() < 12 {
                        return Ok(full_search(budget)?.map(|selected| (selected, 1)));
                    }
                    let jobs: Vec<crate::budget::Job<'_, _>> =
                        vec![Box::new(full_search), Box::new(three_sided)];
                    let results = crate::budget::together(py, budget, jobs, |result| {
                        matches!(result, Ok(Some(_)))
                    });
                    self.best_of(
                        py,
                        ["Main layout search", "Three-sided layout search"]
                            .into_iter()
                            .zip(
                                results
                                    .into_iter()
                                    .map(|result| result.map(|s| s.map(|s| (s, 1)))),
                            ),
                        false,
                        budget,
                    )
                })
            };
        jobs.push(Box::new(full_resolution));
        let results = if automatic {
            crate::budget::compete(
                py,
                &budget,
                jobs,
                |result| matches!(result, Ok(Some((selected, _))) if selected.4 == 0),
            )
        } else {
            crate::budget::in_order(py, &budget, jobs, |result| {
                matches!(result, Ok(Some(_))).then_some(0.)
            })
        };
        let families = std::iter::repeat_n("Coarse layout search", results.len() - 1)
            .chain(["Full-resolution layout search"]);
        // A manual coarseness keeps the first level with a fill, even if a later one
        // finished before it was cut short. Auto's ties go to the finer level.
        let decided = results
            .iter()
            .position(|result| !automatic && matches!(result, Ok(Some(_))))
            .map_or(results.len(), |first| first + 1);
        self.best_of(py, families.zip(results).take(decided), automatic, &budget)
    }

    /// The best of several searches' fills, ties going to the later search when
    /// `later_wins_ties` and otherwise to the earlier, marked limited when a search ran out
    /// of time. With no fill, the timeout or the searches' refusals, combined.
    fn best_of<'a>(
        &self,
        py: Python<'_>,
        results: impl IntoIterator<Item = (&'a str, crate::coarse_queue::LevelOutcome)>,
        later_wins_ties: bool,
        budget: &crate::budget::Budget,
    ) -> crate::coarse_queue::LevelOutcome {
        let mut best: Option<(crate::full_search::Selected, usize)> = None;
        let mut timeout = None;
        let mut refusals = Vec::new();
        for (family, result) in results {
            match result {
                Ok(Some(candidate)) => {
                    if best.as_ref().is_none_or(|(old, _)| {
                        crate::coarse_queue::wins(&candidate.0, old, later_wins_ties)
                    }) {
                        let limited = best.as_ref().is_some_and(|(old, _)| old.3);
                        best = Some(candidate);
                        best.as_mut().unwrap().0.3 |= limited;
                    } else if let Some((incumbent, _)) = &mut best {
                        incumbent.3 |= candidate.0.3;
                    }
                }
                Ok(None) => (),
                Err(e) if e.is_instance_of::<pyo3::exceptions::PyTimeoutError>(py) => {
                    timeout = Some(e);
                }
                Err(e) if e.is_instance_of::<crate::errors::SolveError>(py) => {
                    refusals.push((family, e));
                }
                Err(e) => return Err(e),
            }
        }
        if let Some((candidate, _)) = &mut best {
            // A search ended by the comparison window was not needed; one ended by the
            // deadline was.
            candidate.3 |= timeout.is_some() && budget.expired();
            return Ok(best);
        }
        let Some(error) =
            timeout.or_else(|| refusals.first().map(|(_, error)| error.clone_ref(py)))
        else {
            return Ok(None);
        };
        let mut bits = crate::errors::reasons(py, &error);
        let mut details: Vec<_> = crate::errors::diagnostic(py, &error).into_iter().collect();
        for (family, refusal) in refusals {
            bits |= crate::errors::reasons(py, &refusal);
            details.push(format!(
                "{family} reported the following. {}",
                refusal.value(py).str()?
            ));
            if let Some(detail) = crate::errors::diagnostic(py, &refusal)
                && !details.contains(&detail)
            {
                details.push(detail);
            }
        }
        if !details.is_empty() {
            let mut failure = crate::errors::failure(py, &error)?;
            failure.reasons = bits;
            failure.diagnostic = Some(details.join("\n"));
        }
        Err(error)
    }
    pub(crate) fn outside(&self) -> &crate::flow::OutsideContext {
        &self.flow
    }
    pub(crate) fn points(&self) -> &[Point] {
        &self.ring
    }
    pub(crate) fn new(rows: BoundaryRows) -> Self {
        let (points, counts, valences, eligible, open_rim, chords, outside, faces, ports) = rows;
        Self {
            ring: Arc::new(
                points
                    .into_iter()
                    .map(|(x, y, z)| [x as f32, y as f32, z as f32])
                    .collect(),
            ),
            flow: Arc::new(crate::flow::OutsideContext::new((
                outside
                    .into_iter()
                    .map(|(v, (x, y, z))| (v, [x, y, z]))
                    .collect(),
                faces,
                ports.into_iter().map(|(a, b)| (a as i64, b)).collect(),
            ))),
            counts,
            valences,
            eligible,
            open_rim,
            chords,
        }
    }
    pub(crate) fn counts(&self) -> Vec<i32> {
        self.counts.iter().map(|&v| v as i32).collect()
    }
}

impl SearchBoundary {
    fn three_sided(
        &self,
        py: Python<'_>,
        normal: Point,
        masks: Vec<u8>,
        tolerance: f64,
        seconds: Option<f64>,
        goal: Option<&crate::goal_projection::GoalProjection>,
    ) -> PyResult<Option<crate::full_search::Selected>> {
        if !crate::budget::valid_seconds(seconds) {
            return Err(Error::Invalid("Invalid three-sided candidate budget").into());
        }
        py.detach(|| {
            crate::three_sided::run(
                self,
                normal,
                &masks,
                tolerance,
                goal,
                &crate::budget::Budget::start(seconds),
            )
        })
        .map_err(Into::into)
    }
    pub(crate) fn guided(
        &self,
        py: Python<'_>,
        source: &crate::work_queue::Expanded,
        normal: Point,
        masks: Vec<u8>,
        goal: Option<&crate::goal_projection::GoalProjection>,
        seconds: Option<f64>,
    ) -> PyResult<crate::explore::guided::ResultRows> {
        py.detach(|| crate::explore::guided::run(source, self, normal, masks, goal, seconds))
            .map_err(Into::into)
    }

    #[allow(clippy::too_many_arguments)]
    fn search(
        &self,
        py: Python<'_>,
        normal: Point,
        masks: Vec<u8>,
        tolerance: f64,
        seconds: Option<f64>,
        initial_only: bool,
        goal: Option<crate::goal_projection::GoalProjection>,
    ) -> PyResult<Option<crate::full_search::Selected>> {
        crate::full_search::run(
            self,
            py,
            normal,
            masks,
            tolerance,
            seconds,
            initial_only,
            goal,
        )
    }
    pub(crate) fn queue(
        &self,
        py: Python<'_>,
        normal: Point,
        seconds: Option<f64>,
        masks: Vec<u8>,
        tolerance: f64,
    ) -> PyResult<FullResolutionQueue> {
        FullResolutionQueue::from_shared(
            py,
            self.ring.clone(),
            normal,
            self.flow.clone(),
            seconds,
            64,
            true,
            true,
            masks,
            tolerance,
        )
    }
    pub(crate) fn plan(&self, py: Python<'_>, queue: &FullResolutionQueue) -> PyResult<FullPlan> {
        if !Arc::ptr_eq(&self.ring, &queue.source().ring)
            || !Arc::ptr_eq(&self.flow, &queue.source().flow)
        {
            return Err(Error::Invalid("Boundary facts do not belong to this search queue").into());
        }
        queue.prepare_plan(py, self.valences.clone())
    }
}
