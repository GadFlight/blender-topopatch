//! Density source area, projection, ranking and incumbent retention stay native.
use super::DensityPlan;
use crate::{Point, budget::Budget, errors::Error, work_queue::Expanded};
use pyo3::{exceptions::PyTimeoutError, prelude::*};

fn measure(candidate: &Expanded) -> Result<(f64, f64, f64, f64, f64), Error> {
    let points: Vec<_> = candidate.input.1.iter().map(|p| p.map(f64::from)).collect();
    let faces: Result<Vec<[usize; 4]>, _> = candidate
        .input
        .2
        .iter()
        .map(|f| f.as_slice().try_into())
        .collect();
    crate::density_quality::measure(
        &points,
        &faces.map_err(|_| Error::Invalid("Density requires quads"))?,
        None,
    )
    .map_err(Error::Invalid)
}
#[allow(clippy::too_many_arguments)]
pub(crate) fn run(
    plan: &DensityPlan,
    py: Python<'_>,
    normal: Point,
    masks: Vec<u8>,
    tolerance: f64,
    reference: usize,
    factor: f64,
    target: usize,
    source: Option<Expanded>,
    goal: Option<&crate::goal_projection::GoalProjection>,
    chart: Option<&crate::surface_coordinates::Chart>,
    strength: f64,
    seconds: Option<f64>,
) -> PyResult<(Expanded, bool)> {
    if !crate::budget::valid_seconds(seconds)
        || reference == 0
        || target == 0
        || !factor.is_finite()
        || factor <= 0.
        || !strength.is_finite()
        || strength < 0.
        || goal.is_some() && chart.is_some()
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
        } else if let Some(chart) = chart {
            chart.project_expansion(py, candidate, strength as f32, budget.remaining())
        } else {
            Ok(Some(candidate.clone()))
        }
    };
    let mut best: Option<((f64, usize, usize), Expanded)> = None;
    let mut limited = false;
    'passes: for near in [true, false] {
        let original = if !near {
            None
        } else {
            source.as_ref().map(|source| source.input.as_ref().clone())
        };
        let mut queue = match plan.queue(
            normal,
            masks.clone(),
            tolerance,
            budget.remaining(),
            near,
            original,
            Some((reference, factor)),
        ) {
            Ok(queue) => queue,
            Err(error) if error.is_instance_of::<PyTimeoutError>(py) && best.is_some() => {
                limited = true;
                break;
            }
            Err(error) => return Err(error),
        };
        if let Some(((cost, _, _), _)) = &best {
            queue.limit_error(cost + 1e-12);
        }
        let outcome = (|| -> PyResult<()> {
            while let Some((index, candidate)) = queue.take_ready(py)? {
                let count = candidate.input.2.len();
                if (factor < 1. && count > reference) || (factor > 1. && count < reference) {
                    continue;
                }
                let Some(physical) = mapped(&candidate)? else {
                    continue;
                };
                let (_, size, shape, tail, transition) = py.detach(|| measure(&physical))?;
                budget.check()?;
                let cost = 3. * size + shape + tail + 0.5 * transition;
                let error = (count as f64 / target as f64).ln().abs();
                let rank = (error + 0.20 * cost / (4. + cost), count, index);
                if best.as_ref().is_none_or(|(old, _)| rank < *old) {
                    queue.limit_error(rank.0 + 1e-12);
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
