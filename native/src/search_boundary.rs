//! Retain a virtual remainder's geometry, fan facts and exterior through its search.
use crate::{
    Point, adaptive::FullResolutionQueue, errors::Error, neighborhood::BoundaryRows,
    preview_plan::FullPlan, surface_coordinates::Chart,
};
use pyo3::prelude::*;
use std::sync::Arc;

#[pyclass(frozen)]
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
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn adaptive_layout(
        &self,
        py: Python<'_>,
        normal: Point,
        masks: Vec<u8>,
        start: usize,
        automatic: bool,
        seconds: Option<f64>,
        chart: Option<Chart>,
        strength: f32,
        goal: Option<crate::goal_projection::GoalProjection>,
    ) -> PyResult<Option<(crate::full_search::Selected, usize)>> {
        if !crate::budget::valid_seconds(seconds) || chart.is_some() && goal.is_some() {
            return Err(Error::Invalid("Invalid adaptive search input").into());
        }
        let budget = crate::budget::Budget::start(seconds);
        let mut best = None;
        if start > 1
            && let Some((patch, rank, level, missed, limited)) = crate::coarse_queue::choose_levels(
                py,
                self,
                normal,
                masks.clone(),
                start,
                automatic,
                chart.as_ref(),
                strength,
                goal.as_ref(),
                &budget,
            )?
        {
            best = Some(((patch, rank, "coarse fill", limited, missed), level));
            if !automatic || limited {
                return Ok(best);
            }
        }
        let budget = match &best {
            Some((c, _)) => crate::budget::refined_budget(budget, c.1.1.1),
            None => budget,
        };
        let tolerance = crate::reflection::MIRROR_DISTANCE;
        // A ring of twelve or more also tries three-sided layouts. They run alongside the
        // full search with the whole deadline and get the refinement window once it has a
        // layout.
        let has_best = best.is_some();
        let (full_search, three_sided) = (
            |py: Python<'_>, budget: &crate::budget::Budget| {
                self.search(
                    py,
                    normal,
                    masks.clone(),
                    tolerance,
                    budget.remaining(),
                    has_best,
                    chart.clone(),
                    strength,
                    goal.clone(),
                )
            },
            |py: Python<'_>, budget: &crate::budget::Budget| {
                self.three_sided(
                    py,
                    normal,
                    masks.clone(),
                    tolerance,
                    budget.remaining(),
                    chart.as_ref(),
                    strength,
                    goal.as_ref(),
                )
            },
        );
        let (full, extra) = if self.ring.len() >= 12 {
            let jobs: Vec<crate::budget::Job<'_, _>> = vec![
                Box::new(|budget| (true, Python::attach(|py| full_search(py, budget)))),
                Box::new(|budget| (false, Python::attach(|py| three_sided(py, budget)))),
            ];
            let mut results = crate::budget::together(py, &budget, jobs, |(full, result)| {
                *full && matches!(result, Ok(Some(_)))
            })
            .into_iter();
            let full = results.next().map(|(_, result)| result);
            let extra = results.next().map(|(_, result)| result);
            (full.expect("the full search ran"), extra)
        } else {
            (full_search(py, &budget), None)
        };
        let better = |a: &crate::full_search::Selected, b: &crate::full_search::Selected| {
            a.4.cmp(&b.4)
                .then_with(|| {
                    crate::preview_plan::compare(
                        crate::preview_plan::layout_rank(a.1),
                        crate::preview_plan::layout_rank(b.1),
                    )
                })
                .is_lt()
        };
        let mut timeout = None;
        let mut refusal = None;
        for result in std::iter::once(full).chain(extra) {
            match result {
                Ok(Some(candidate)) => {
                    if let Some((incumbent, _)) = &mut best
                        && !better(&candidate, incumbent)
                    {
                        incumbent.3 |= candidate.3;
                    } else {
                        let mut candidate = candidate;
                        candidate.3 |= best.as_ref().is_some_and(|(old, _)| old.3);
                        best = Some((candidate, 1));
                    }
                }
                Ok(None) => (),
                Err(e) if e.is_instance_of::<pyo3::exceptions::PyTimeoutError>(py) => {
                    timeout = Some(e);
                }
                Err(e) if e.is_instance_of::<crate::errors::SolveError>(py) => {
                    let _ = refusal.get_or_insert(e);
                }
                Err(e) => return Err(e),
            }
        }
        if let Some((candidate, _)) = &mut best {
            candidate.3 |= timeout.is_some();
        } else if let Some(error) = timeout.or(refusal) {
            return Err(error);
        }
        Ok(best)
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
    fn matches(&self, plan: &FullPlan) -> PyResult<()> {
        if !Arc::ptr_eq(&self.ring, &plan.source.ring)
            || !Arc::ptr_eq(&self.flow, &plan.source.flow)
        {
            return Err(Error::Invalid("Boundary facts do not belong to this search plan").into());
        }
        Ok(())
    }
}

#[pyfunction]
pub(crate) fn retained_boundary(
    py: Python<'_>,
    graph: crate::neighborhood::BoundaryInput,
    ring: Vec<usize>,
    seconds: Option<f64>,
) -> PyResult<SearchBoundary> {
    crate::neighborhood::adaptive_boundary(py, graph, ring, seconds, None).map(SearchBoundary::new)
}
#[pymethods]
impl SearchBoundary {
    #[allow(clippy::too_many_arguments)]
    #[pyo3(signature=(normal,masks,tolerance,seconds,chart=None,strength=1.,goal=None))]
    fn three_sided(
        &self,
        py: Python<'_>,
        normal: Point,
        masks: Vec<u8>,
        tolerance: f64,
        seconds: Option<f64>,
        chart: Option<&Chart>,
        strength: f32,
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
                chart,
                strength,
                goal,
                &crate::budget::Budget::start(seconds),
            )
        })
        .map_err(Into::into)
    }
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn guided(
        &self,
        py: Python<'_>,
        source: &crate::work_queue::Expanded,
        normal: Point,
        masks: Vec<u8>,
        chart: Option<&Chart>,
        strength: f32,
        goal: Option<&crate::goal_projection::GoalProjection>,
        seconds: Option<f64>,
    ) -> PyResult<crate::explore::guided::ResultRows> {
        py.detach(|| {
            crate::explore::guided::run(source, self, normal, masks, chart, strength, goal, seconds)
        })
        .map_err(Into::into)
    }
    #[allow(clippy::too_many_arguments)]
    fn coarse_queue(
        &self,
        py: Python<'_>,
        normal: Point,
        levels: Vec<usize>,
        masks: Vec<u8>,
        tolerance: f64,
        seconds: Option<f64>,
        regular_only: bool,
        spec_limit: Option<usize>,
    ) -> PyResult<crate::coarse_queue::CoarseQueue> {
        crate::coarse_queue::CoarseQueue::from_shared(
            py,
            self.ring.clone(),
            normal,
            self.flow.clone(),
            levels,
            masks,
            tolerance,
            seconds,
            regular_only,
            spec_limit,
        )
    }

    #[pyo3(signature=(normal,masks,tolerance,seconds,initial_only,chart=None,strength=1.,goal=None))]
    #[allow(clippy::too_many_arguments)]
    fn search(
        &self,
        py: Python<'_>,
        normal: Point,
        masks: Vec<u8>,
        tolerance: f64,
        seconds: Option<f64>,
        initial_only: bool,
        chart: Option<Chart>,
        strength: f32,
        goal: Option<crate::goal_projection::GoalProjection>,
    ) -> PyResult<Option<crate::full_search::Selected>> {
        crate::full_search::run(
            self,
            py,
            normal,
            masks,
            tolerance,
            chart,
            strength,
            seconds,
            initial_only,
            goal,
        )
    }
    #[getter]
    fn count(&self) -> usize {
        self.ring.len()
    }
    fn export(&self) -> BoundaryRows {
        (
            self.ring
                .iter()
                .map(|p| (f64::from(p[0]), f64::from(p[1]), f64::from(p[2])))
                .collect(),
            self.counts.clone(),
            self.valences.clone(),
            self.eligible,
            self.open_rim,
            self.chords.clone(),
            self.flow
                .0
                .iter()
                .map(|(&v, &[x, y, z])| (v, (x, y, z)))
                .collect(),
            self.flow.1.clone(),
            self.flow.2.iter().map(|&(a, b)| (a as usize, b)).collect(),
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
    pub(crate) fn clipped(
        &self,
        py: Python<'_>,
        plan: &FullPlan,
        seconds: Option<f64>,
    ) -> PyResult<Option<crate::adaptive::PreviewPortfolio>> {
        self.matches(plan)?;
        plan.clipped(
            py,
            self.counts(),
            self.eligible,
            self.open_rim,
            self.chords.clone(),
            seconds,
        )
    }
    pub(crate) fn poles(
        &self,
        py: Python<'_>,
        plan: &FullPlan,
        seconds: Option<f64>,
    ) -> PyResult<crate::adaptive::PreviewPortfolio> {
        self.matches(plan)?;
        plan.poles(
            py,
            self.counts(),
            self.eligible,
            self.chords.clone(),
            seconds,
        )
    }
    pub(crate) fn with_mapping(
        &self,
        py: Python<'_>,
        chart: &Chart,
        strength: f32,
        seconds: Option<f64>,
    ) -> PyResult<Option<Chart>> {
        chart.with_boundary(py, self.ring.to_vec(), strength, seconds)
    }
}
