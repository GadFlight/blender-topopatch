// SPDX-License-Identifier: CC0-1.0
//! Budgeted mixed placement probes and complete candidate selection without Python geometry.
use crate::{
    Point,
    budget::Budget,
    errors::Error,
    full_search::Selected,
    mixed_positions::EarPositions,
    preview_plan::{compare, layout_rank},
    search_boundary::SearchBoundary,
};
use pyo3::{exceptions::PyTimeoutError, prelude::*};
use std::cmp::Ordering;
#[derive(Clone, Copy)]
struct Placement {
    index: usize,
    added: Option<Point>,
}

struct Mixed<'a> {
    source: &'a mut EarPositions,
    exterior: crate::region_context::untangle::LayoutBoundary<'a>,
    boundary: SearchBoundary,
    goal: Option<crate::goal_projection::GoalProjection>,
    best: Option<Selected>,
    limited: bool,
    probed: usize,
    skipped: usize,
}
/// One placement's checked layout and whether its search was limited.
type Found = (Selected, bool);

impl Mixed<'_> {
    /// Search one placement with `local`, without changing the shared search state.
    fn evaluate(
        &self,
        py: Python<'_>,
        position: Placement,
        local: &Budget,
        initial: bool,
    ) -> PyResult<Option<Found>> {
        local.check()?;
        let boundary = self.source.capture_retained(
            py,
            position.index,
            position.added.is_some(),
            local.remaining(),
        )?;
        let Some((core, _, _, limited, _)) = crate::full_search::run(
            &boundary,
            py,
            self.source.normal,
            self.source.masks.clone(),
            self.source.mirror_distance,
            local.remaining(),
            initial,
            None,
        )?
        else {
            return Ok(None);
        };
        let budget = local;
        let Some(candidate) = py.detach(|| {
            crate::mixed_layout::assemble(
                self.boundary.points(),
                &core,
                position.index,
                position.added,
                self.source.normal,
                &self.source.masks,
                self.source.mirror_distance,
                budget,
            )
        })?
        else {
            return Ok(None);
        };
        let (physical, missed) = if let Some(goal) = &self.goal {
            let Some(mapped) = py.detach(|| goal.mapped(&candidate, budget))? else {
                return Ok(None);
            };
            mapped
        } else {
            (candidate.clone(), 0)
        };
        // An ear can cross a retained face even when its core is valid. Keep
        // the other placements eligible until the complete patch can join.
        if !py.detach(|| {
            self.exterior
                .clear(&physical.input.1, &physical.input.2, budget)
        })? {
            return Ok(None);
        }
        let outside = self.boundary.outside();
        let rank = py.detach(|| {
            crate::flow::rank_polygon_input(&physical.input, &candidate.input, outside, &|| {
                budget.check()
            })
        })?;
        let mut candidate = candidate;
        candidate.candidate = Some(budget.journal.record(
            "one triangle",
            physical.input.clone(),
            &[],
            crate::candidate_audit::Score::layout(budget, rank, missed),
            candidate.candidate.take(),
        ));
        Ok(Some((
            (candidate, rank, "one triangle", false, missed),
            limited,
        )))
    }

    /// Search every placement concurrently, each with the whole remaining budget, and keep
    /// the best in placement order: fewer missed projections, then the layout rank, the
    /// earlier placement winning a tie. Once a placement has a layout, the others get the
    /// refinement window. Returns how many placements ran out of time.
    fn search(
        &mut self,
        py: Python<'_>,
        placements: &[Placement],
        initial: bool,
    ) -> PyResult<usize> {
        let found = crate::budget::concurrently(
            py,
            &self.source.budget,
            placements.to_vec(),
            |py, position, budget| self.evaluate(py, position, budget, initial),
            |found| matches!(found, Ok(Some(_))),
        );
        let mut expired = 0;
        for result in found {
            let found = match result {
                Ok(found) => found,
                Err(error) if error.is_instance_of::<PyTimeoutError>(py) => {
                    expired += 1;
                    continue;
                }
                // A refused placement leaves the others competing.
                Err(error) if error.is_instance_of::<crate::errors::SolveError>(py) => continue,
                Err(error) => return Err(error),
            };
            let Some((candidate, limited)) = found else {
                continue;
            };
            self.limited |= limited;
            if self.best.as_ref().is_none_or(|(_, old, _, _, old_missed)| {
                candidate.4 < *old_missed
                    || candidate.4 == *old_missed
                        && compare(layout_rank(candidate.1), layout_rank(*old)) == Ordering::Less
            }) {
                self.best = Some(candidate);
            }
        }
        Ok(expired)
    }
}

pub(crate) fn run(
    source: &mut EarPositions,
    py: Python<'_>,
    goal: Option<crate::goal_projection::GoalProjection>,
    exterior: crate::region_context::untangle::LayoutBoundary<'_>,
) -> PyResult<Option<(Selected, usize, usize, usize)>> {
    if source.ring.len() < 5 || source.ring.len().is_multiple_of(2) {
        return Err(Error::Invalid("Invalid retained mixed search input").into());
    }
    source.budget.check()?;
    let graph = &source.graph;
    let root = py.detach(|| {
        crate::neighborhood::graph_boundary(graph, &source.ring, source.budget.remaining())
    })?;
    let mut mixed = Mixed {
        source,
        exterior,
        boundary: SearchBoundary::new(root),
        goal,
        best: None,
        limited: false,
        probed: 0,
        skipped: 0,
    };
    let mut placements = Vec::new();
    let result = (|| {
        while let Some((index, point, _, _)) = mixed.source.next_reconstruction(py)? {
            placements.push(Placement {
                index,
                added: Some(point),
            });
        }
        while let Some(index) = mixed.source.next_ear(py)? {
            placements.push(Placement { index, added: None });
        }
        // Every placement is first probed with the initial search; only when none yields
        // a layout does each get the complete search.
        mixed.probed = placements.len();
        mixed.skipped = mixed.search(py, &placements, true)?;
        if mixed.best.is_none() {
            mixed.limited = false;
            if mixed.search(py, &placements, false)? > 0 {
                mixed.limited = true;
            }
        } else if mixed.skipped > 0 {
            mixed.limited = true;
        }
        mixed.source.budget.check()?;
        Ok::<_, PyErr>(())
    })();
    match result {
        Err(error) if error.is_instance_of::<PyTimeoutError>(py) && mixed.best.is_some() => {
            mixed.limited = true
        }
        Err(error) => return Err(error),
        Ok(()) => (),
    }
    if let Some(best) = &mut mixed.best {
        best.3 = mixed.limited;
    }
    Ok(mixed
        .best
        .map(|best| (best, placements.len(), mixed.probed, mixed.skipped)))
}
