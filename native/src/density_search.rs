// SPDX-License-Identifier: CC0-1.0
//! Density source area, projection, ranking and incumbent retention stay native.
use super::DensityPlan;
use crate::{Point, budget::Budget, errors::Error, work_queue::Expanded};
use pyo3::{exceptions::PyTimeoutError, prelude::*};

#[allow(clippy::too_many_arguments)]
pub(crate) fn run(
    plan: &DensityPlan,
    outside: &crate::flow::OutsideContext,
    py: Python<'_>,
    normal: Point,
    masks: Vec<u8>,
    tolerance: f64,
    reference: usize,
    factor: f64,
    target: usize,
    goal: Option<&crate::goal_projection::GoalProjection>,
    source: Option<&crate::disk_input::RowSource>,
    seconds: Option<f64>,
) -> PyResult<(Expanded, bool)> {
    if !crate::budget::valid_seconds(seconds)
        || reference == 0
        || target == 0
        || !factor.is_finite()
        || factor <= 0.
    {
        return Err(Error::Invalid("Invalid retained density search").into());
    }
    let budget = Budget::start(seconds);
    let mapped = |candidate: &Expanded| -> PyResult<Option<Expanded>> {
        budget.check()?;
        if let Some(goal) = goal {
            py.detach(|| goal.mapped(candidate, &budget))
                .map(|result| result.map(|(candidate, _)| candidate))
                .map_err(Into::into)
        } else {
            Ok(Some(candidate.clone()))
        }
    };
    let mut best: Option<((f64, f64, usize, usize), Expanded)> = None;
    let mut limited = false;
    'passes: for near in [true, false] {
        let mut queue = match plan.queue(
            normal,
            masks.clone(),
            tolerance,
            budget.remaining(),
            near,
            Some((reference, factor)),
        ) {
            Ok(queue) => queue,
            Err(error) if error.is_instance_of::<PyTimeoutError>(py) && best.is_some() => {
                limited = true;
                break;
            }
            Err(error) => return Err(error),
        };
        if let Some(((miss, _, _, _), _)) = &best {
            queue.limit_error(crate::fill_score::max_error(*miss));
        }
        let outcome = (|| -> PyResult<()> {
            while let Some((index, mut candidate)) = queue.take_ready(py)? {
                let count = candidate.input.2.len();
                if (factor < 1. && count > reference) || (factor > 1. && count < reference) {
                    continue;
                }
                let error = crate::fill_score::density_miss(count as f64, target as f64);
                if best
                    .as_ref()
                    .is_some_and(|((old, _, _, _), _)| error > *old)
                {
                    continue;
                }
                let Some(physical) = mapped(&candidate)? else {
                    continue;
                };
                let assessed = py.detach(|| {
                    let (flow, _) =
                        crate::flow::rank_input(&physical.input, outside, &|| budget.check())?;
                    crate::disk_input::RowSource::weighted(
                        source,
                        &physical,
                        reference,
                        &flow,
                        &budget,
                        "density grid",
                        target as f64,
                        error,
                        0.,
                    )
                })?;
                let rank = (error, assessed.key()[1], count, index);
                candidate.candidate = assessed.candidate;
                if best.as_ref().is_none_or(|(old, _)| rank < *old) {
                    queue.limit_error(crate::fill_score::max_error(rank.0));
                    best = Some((rank, candidate));
                }
                if crate::budget::refinement_finished(1.) {
                    limited = true;
                    break;
                }
            }
            Ok(())
        })();
        queue.close(py);
        if limited {
            break 'passes;
        }
        if let Err(error) = outcome {
            if error.is_instance_of::<PyTimeoutError>(py) && best.is_some() {
                limited = true;
                break;
            }
            return Err(error);
        }
    }
    best.map(|(_,candidate)|(candidate,limited)).ok_or_else(||Error::Solve("No valid fill was found at this Density. Try a different Density or use Adaptive Fill.", 0).into())
}
