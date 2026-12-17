// SPDX-License-Identifier: CC0-1.0
//! Retained source spacing with tangent-plane displacement.
use crate::vector::{add, scale};
use crate::vector::{mathutils_dot as dot, mathutils_length as length, sub};
use crate::{
    Point,
    adaptive::Input,
    budget::Budget,
    errors::Error,
    flow::{LayoutAssessment, OutsideContext},
    work_queue::Expanded,
};
use std::{collections::BTreeSet, sync::Arc};
type Improved = Option<(Expanded, LayoutAssessment, usize, usize)>;
#[allow(clippy::too_many_arguments)]
pub(crate) fn polish_projector(
    guide: &crate::surface_projector::SurfaceProjector,
    input: Arc<Input>,
    outside: &OutsideContext,
    boundary: &[Point],
    normal: Point,
    strength: f32,
    masks: &[u8],
    tolerance: f64,
    seconds: Option<f64>,
    admits: impl Fn(&Expanded) -> bool,
) -> Result<Improved, Error> {
    if !crate::budget::valid_seconds(seconds) || boundary.len() != input.0 {
        return Err(Error::Invalid("Invalid projected surface spacing input"));
    }
    run(
        input,
        outside,
        seconds,
        |input, budget| {
            guide
                .completed_expansion(
                    &Expanded::retained(input.clone()),
                    boundary,
                    strength,
                    masks,
                    tolerance,
                    false,
                    budget,
                )
                .map(|result| result.filter(|(candidate, ..)| admits(candidate)))
        },
        |_point, delta| Ok(Some(sub(delta, scale(normal, dot(delta, normal))))),
    )
}

pub(crate) fn run(
    input: Arc<Input>,
    outside: &OutsideContext,
    seconds: Option<f64>,
    project: impl Fn(&Arc<Input>, &Budget) -> Result<Option<(Expanded, usize, usize)>, Error>,
    step: impl Fn(Point, Point) -> Result<Option<Point>, Error>,
) -> Result<Improved, Error> {
    let budget = Budget::start(seconds);
    let mut incumbent = None;
    let result = (|| {
        budget.check()?;
        let Some((mut physical, mut missed, mut outside_hits)) = project(&input, &budget)? else {
            return Ok(());
        };
        let mut score = crate::flow::rank_input(&physical.input, outside, &|| budget.check())?;
        let mut raw = input;
        let mut accepted = 0;
        let mut neighbors = vec![BTreeSet::new(); raw.1.len()];
        for f in &raw.2 {
            budget.check()?;
            for i in 0..f.len() {
                let (a, b) = (f[i], f[(i + 1) % f.len()]);
                neighbors[a].insert(b);
                neighbors[b].insert(a);
            }
        }
        for _ in 0..4 {
            budget.check()?;
            let previous_physical = physical.input.clone();
            let positions = &previous_physical.1;
            let mut shifts = vec![[0.; 3]; raw.1.len()];
            let mut limits = vec![0.; raw.1.len()];
            for i in raw.0..raw.1.len() {
                budget.check()?;
                let mut total = 0.;
                let mut sum = [0.; 3];
                let mut minimum = f64::INFINITY;
                for &j in &neighbors[i] {
                    let weight = length(sub(positions[j], positions[i]));
                    total += weight;
                    sum = add(sum, scale(positions[j], weight));
                    minimum = minimum.min(weight);
                }
                if total > 0. {
                    let delta = sub(scale(sum, 1. / total), positions[i]);
                    if let Some(step) = step(raw.1[i], delta)? {
                        shifts[i] = step;
                    }
                    limits[i] = (minimum * 0.5).powi(2);
                }
            }
            let previous = accepted;
            // Fractions in one iteration share the displacement field from its initial result.
            let base = raw.clone();
            for fraction in [0.5, 0.25, 0.1] {
                budget.check()?;
                let points = base
                    .1
                    .iter()
                    .enumerate()
                    .map(|(i, &p)| {
                        if i < base.0 {
                            p
                        } else {
                            add(p, scale(shifts[i], fraction))
                        }
                    })
                    .collect();
                let candidate: Arc<Input> = Arc::new((base.0, points, base.2.clone()));
                let Some((mapped, new_missed, new_outside)) = project(&candidate, &budget)? else {
                    continue;
                };
                if new_missed > missed || new_outside > outside_hits {
                    continue;
                }
                if (candidate.0..candidate.1.len()).any(|i| {
                    dot(
                        sub(mapped.input.1[i], positions[i]),
                        sub(mapped.input.1[i], positions[i]),
                    ) > limits[i]
                }) {
                    continue;
                }
                let rank = crate::flow::rank_input(&mapped.input, outside, &|| budget.check())?;
                let old = crate::preview_plan::layout_rank(score)[0];
                if crate::preview_plan::layout_rank(rank)[0] >= old - 1e-5 * old.abs().max(1.) {
                    continue;
                }
                budget.check()?;
                accepted += 1;
                raw = candidate;
                physical = mapped;
                score = rank;
                missed = new_missed;
                outside_hits = new_outside;
                incumbent = Some((Expanded::retained(raw.clone()), score, accepted, missed));
            }
            if accepted == previous {
                break;
            }
        }
        Ok::<_, Error>(())
    })();
    match result {
        Ok(()) | Err(Error::Timeout) => Ok(incumbent),
        Err(error) => Err(error),
    }
}
