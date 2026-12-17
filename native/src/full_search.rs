// SPDX-License-Identifier: CC0-1.0
//! Complete full-resolution family selection over retained boundary data.
#[cfg(test)]
#[path = "../../tests/owned_search.rs"]
mod tests;
use crate::{
    Point,
    adaptive::PreviewPortfolio,
    budget::Budget,
    errors::Error,
    flow::LayoutAssessment,
    preview_plan::{FullPlan, compare, flow_rank, layout_rank},
    search_boundary::SearchBoundary,
    work_queue::Expanded,
};
use pyo3::{exceptions::PyTimeoutError, prelude::*};
use std::{cmp::Ordering, collections::BTreeSet};

pub(crate) type Selected = (Expanded, LayoutAssessment, &'static str, bool, usize);
struct Preview {
    index: usize,
    rank: LayoutAssessment,
    label: &'static str,
    attempted: bool,
}
struct Search {
    previews: Vec<Preview>,
    best: Option<Selected>,
    goal: Option<crate::goal_projection::GoalProjection>,
    outside: std::sync::Arc<crate::flow::OutsideContext>,
}
impl Search {
    fn keep(
        &mut self,
        candidate: Expanded,
        rank: LayoutAssessment,
        label: &'static str,
        missed: usize,
    ) {
        if self.best.as_ref().is_none_or(|(_, old, _, _, old_missed)| {
            missed < *old_missed
                || missed == *old_missed
                    && compare(layout_rank(rank), layout_rank(*old)) == Ordering::Less
        }) {
            self.best = Some((candidate, rank, label, false, missed));
        }
    }
    /// Keep `candidate` if it improves the selection. With a goal the physical layout is
    /// ranked instead, so `rank`, the working layout's, is only read without one.
    fn assess(
        &mut self,
        py: Python<'_>,
        mut candidate: Expanded,
        rank: impl FnOnce(Python<'_>) -> PyResult<LayoutAssessment>,
        label: &'static str,
        budget: &Budget,
    ) -> PyResult<bool> {
        if let Some(goal) = &self.goal {
            let Some((physical, missed)) = py.detach(|| goal.mapped(&candidate, budget))? else {
                return Ok(false);
            };
            let rank = py.detach(|| {
                crate::flow::rank_input(&physical.input, &self.outside, &|| budget.check())
            })?;
            candidate.candidate = Some(budget.journal.record(
                label,
                physical.input.clone(),
                &[],
                crate::candidate_audit::Score::layout(budget, rank, missed),
                candidate.candidate.take(),
            ));
            self.keep(candidate, rank, label, missed);
        } else {
            let rank = rank(py)?;
            let rated = candidate.assessed(
                budget,
                label,
                crate::candidate_audit::Score::layout(budget, rank, 0),
                &[],
            );
            self.keep(rated, rank, label, 0);
        }
        if self
            .best
            .as_ref()
            .is_some_and(|b| crate::budget::refinement_finished(b.1.1.1))
        {
            return Err(Error::Timeout.into());
        }
        Ok(true)
    }
    fn add(&mut self, portfolio: &PreviewPortfolio) {
        for (index, rank, regular, attempted, _fit) in portfolio.rows() {
            let label =
                portfolio
                    .label(index)
                    .unwrap_or(if regular { "grid" } else { "transitions" });
            self.previews.push(Preview {
                index,
                rank,
                label,
                attempted,
            });
        }
    }
    fn finalists(&self, ranked: &[usize]) -> Vec<usize> {
        let mut result: Vec<_> = ranked.iter().copied().take(12).collect();
        let mut flow: Vec<_> = (0..self.previews.len()).collect();
        flow.sort_by(|&a, &b| {
            compare(
                flow_rank(self.previews[a].rank),
                flow_rank(self.previews[b].rank),
            )
        });
        for i in flow.into_iter().take(12) {
            if !result.contains(&i) {
                result.push(i);
            }
        }
        for label in ["grid", "clipped grid", "pole grid"] {
            if let Some(&i) = ranked.iter().find(|&&i| self.previews[i].label == label)
                && !result.contains(&i)
            {
                result.push(i);
            }
        }
        for &i in ranked {
            if self.previews[i].label == "sector fan" && !result.contains(&i) {
                result.push(i);
            }
        }
        result
    }
    fn fit(
        &mut self,
        py: Python<'_>,
        portfolio: &PreviewPortfolio,
        indices: &[usize],
        symmetry: (&[u8], f64),
        budget: &Budget,
        stop_on_fit: bool,
    ) -> PyResult<()> {
        let mut inputs = Vec::new();
        for &i in indices {
            let preview = &mut self.previews[i];
            if !preview.attempted {
                inputs.push((i, portfolio.input(preview.index)?));
                preview.attempted = true;
            }
        }
        if inputs.is_empty() {
            return Ok(());
        }
        let mut fits =
            portfolio.shared_fits(inputs, budget.remaining(), symmetry.0.to_vec(), symmetry.1)?;
        let result = (|| -> PyResult<()> {
            while let Some((index, mut candidate, rank)) = fits.take_ready(py)? {
                candidate.candidate = Some(portfolio.evidence(self.previews[index].index));
                if self.assess(
                    py,
                    candidate,
                    |_| Ok(rank),
                    self.previews[index].label,
                    budget,
                )? && stop_on_fit
                {
                    break;
                }
            }
            Ok(())
        })();
        fits.close(py);
        result
    }
    fn deferred(
        &mut self,
        py: Python<'_>,
        plan: &FullPlan,
        rectangles: bool,
        masks: &[u8],
        tolerance: f64,
        budget: &Budget,
    ) -> PyResult<()> {
        let mut work = if rectangles {
            plan.grid_queue(budget.remaining(), masks.to_vec(), tolerance)?
        } else {
            plan.deferred_queue(budget.remaining(), masks.to_vec(), tolerance)?
        };
        let mut found = false;
        let result: PyResult<()> = (|| {
            while let Some(candidate) = work.take_ready(py, !found)? {
                let input = candidate.input.clone();
                let rank = |py: Python<'_>| {
                    py.detach(|| {
                        crate::flow::rank_input(&input, &plan.source.flow, &|| budget.check())
                    })
                    .map_err(Into::into)
                };
                found |= self.assess(
                    py,
                    candidate,
                    rank,
                    if rectangles {
                        "grid"
                    } else {
                        "deferred partition"
                    },
                    budget,
                )?;
            }
            Ok(())
        })();
        work.close(py);
        result
    }
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn run(
    boundary: &SearchBoundary,
    py: Python<'_>,
    normal: Point,
    masks: Vec<u8>,
    tolerance: f64,
    seconds: Option<f64>,
    initial_only: bool,
    goal: Option<crate::goal_projection::GoalProjection>,
) -> PyResult<Option<Selected>> {
    if !crate::budget::valid_seconds(seconds) {
        return Err(Error::Invalid("Invalid full search budget").into());
    }
    let budget = Budget::start(seconds);
    let mut queue = boundary.queue(py, normal, budget.remaining(), masks.clone(), tolerance)?;
    let mut search = Search {
        previews: Vec::new(),
        best: None,
        goal,
        outside: boundary.flow.clone(),
    };
    let result: PyResult<()> = (|| {
        let plan = boundary.plan(py, &queue)?;
        let portfolio =
            queue.run_plan_observed(py, &plan, Some(boundary), &mut |label, candidate, rank| {
                search
                    .assess(py, candidate.clone(), |_| Ok(rank), label, &budget)
                    .map(|_| ())
            })?;
        let limited = portfolio.limited();
        search.add(&portfolio);
        if limited {
            return Err(Error::Timeout.into());
        }
        let mut ranked: Vec<_> = (0..search.previews.len()).collect();
        ranked.sort_by(|&a, &b| {
            compare(
                layout_rank(search.previews[a].rank),
                layout_rank(search.previews[b].rank),
            )
        });
        let finalists = search.finalists(&ranked);
        search.fit(
            py,
            &portfolio,
            &finalists,
            (&masks, tolerance),
            &budget,
            false,
        )?;
        if search.best.is_none() && initial_only {
            return Ok(());
        }
        if search.best.is_none() {
            let chosen: BTreeSet<_> = finalists.into_iter().collect();
            let deferred: Vec<_> = ranked.into_iter().filter(|i| !chosen.contains(i)).collect();
            search.fit(
                py,
                &portfolio,
                &deferred,
                (&masks, tolerance),
                &budget,
                true,
            )?;
        }
        if search.best.is_none() {
            search.deferred(py, &plan, false, &masks, tolerance, &budget)?;
        }
        if search.best.is_none() {
            search.deferred(py, &plan, true, &masks, tolerance, &budget)?;
        }
        Ok::<_, PyErr>(())
    })();
    queue.close(py);
    match result {
        Ok(()) => Ok(search.best),
        Err(error) if error.is_instance_of::<PyTimeoutError>(py) && search.best.is_some() => {
            if let Some(best) = &mut search.best {
                best.3 = true;
            }
            Ok(search.best)
        }
        Err(error) => Err(error),
    }
}
