//! Bounded three-corner layouts with a degree-three interior pole.
use crate::{
    Point,
    adaptive::Input,
    budget::Budget,
    errors::Error,
    full_search::Selected,
    preview_plan::{compare, layout_rank},
    search_boundary::SearchBoundary,
    surface_coordinates::Chart,
    work_queue::Expanded,
};
use std::cmp::Ordering;

fn widths(count: usize, corners: [usize; 3]) -> Option<[usize; 3]> {
    let [a, b, c] = [
        corners[1] - corners[0],
        corners[2] - corners[1],
        count - corners[2] + corners[0],
    ];
    if !count.is_multiple_of(2) || a + b <= c || b + c <= a || a + c <= b {
        return None;
    }
    Some([(a + b - c) / 2, (b + c - a) / 2, (a + c - b) / 2])
}

pub(crate) fn corners(
    ring: &[Point],
    normal: Point,
    budget: &Budget,
) -> Result<Vec<[usize; 3]>, Error> {
    budget.check()?;
    let count = ring.len();
    if count < 12 || !count.is_multiple_of(2) {
        return Ok(Vec::new());
    }
    let mut turns = Vec::with_capacity(count);
    for i in 0..count {
        if i % 256 == 0 {
            budget.check()?;
        }
        let u: [f64; 3] = std::array::from_fn(|k| {
            f64::from(ring[i][k]) - f64::from(ring[(i + count - 1) % count][k])
        });
        let v: [f64; 3] =
            std::array::from_fn(|k| f64::from(ring[(i + 1) % count][k]) - f64::from(ring[i][k]));
        let cross = [
            u[1] * v[2] - u[2] * v[1],
            u[2] * v[0] - u[0] * v[2],
            u[0] * v[1] - u[1] * v[0],
        ];
        turns.push(
            (cross
                .iter()
                .zip(normal)
                .map(|(a, b)| a * f64::from(b))
                .sum::<f64>())
            .atan2(u.iter().zip(v).map(|(a, b)| a * b).sum::<f64>()),
        );
    }
    let scores: Vec<f64> = (0..count)
        .map(|i| (0..7).map(|j| turns[(i + count + j - 3) % count]).sum())
        .collect();
    let mut ranked: Vec<_> = (0..count).collect();
    ranked.sort_by(|&a, &b| scores[b].total_cmp(&scores[a]).then(a.cmp(&b)));
    ranked.truncate(12);
    ranked.sort_unstable();
    let mut result = Vec::new();
    let mut cells = 0;
    for a in 0..ranked.len() {
        for b in a + 1..ranked.len() {
            for c in b + 1..ranked.len() {
                budget.check()?;
                let triple = [ranked[a], ranked[b], ranked[c]];
                let Some([x, y, z]) = widths(count, triple) else {
                    continue;
                };
                let size = x * y + y * z + z * x;
                if result.len() == 64 || cells + size > 65536 {
                    return Ok(result);
                }
                cells += size;
                result.push(triple);
            }
        }
    }
    Ok(result)
}

/// A layout whose solve fails is skipped: this family is optional beside a valid fill.
fn solved<T>(result: Result<T, Error>) -> Result<Option<T>, Error> {
    match result {
        Ok(value) => Ok(Some(value)),
        Err(Error::Solve(..)) => Ok(None),
        Err(error) => Err(error),
    }
}

/// Quad faces and the total vertex count of one layout.
type Topology = (Vec<Vec<usize>>, usize);

pub(crate) fn topology(
    count: usize,
    corners: [usize; 3],
    budget: &Budget,
) -> Result<Option<Topology>, Error> {
    budget.check()?;
    let Some([x, y, z]) = widths(count, corners) else {
        return Ok(None);
    };
    let mut total = count + 1;
    let mut spoke = |start: usize, edges: usize| {
        let mut row = vec![start % count];
        row.extend(total..total + edges - 1);
        total += edges - 1;
        row.push(count);
        row
    };
    let first = spoke(corners[0] + x, y);
    let second = spoke(corners[1] + y, z);
    let third = spoke(corners[2] + z, x);
    let mut faces = Vec::new();
    for (corner, width, height, right, top) in [
        (corners[0], x, y, &first, &third),
        (corners[1], y, z, &second, &first),
        (corners[2], z, x, &third, &second),
    ] {
        let mut previous: Vec<_> = (0..=width).map(|i| (corner + i) % count).collect();
        for (j, &last) in right.iter().enumerate().take(height).skip(1) {
            budget.check()?;
            let mut row = vec![(corner + count - j) % count];
            row.extend(total..total + width - 1);
            total += width - 1;
            row.push(last);
            for i in 0..width {
                faces.push(vec![previous[i], previous[i + 1], row[i + 1], row[i]]);
            }
            previous = row;
        }
        for i in 0..width {
            faces.push(vec![previous[i], previous[i + 1], top[i + 1], top[i]]);
        }
    }
    Ok(Some((faces, total)))
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn run(
    source: &SearchBoundary,
    normal: Point,
    masks: &[u8],
    tolerance: f64,
    chart: Option<&Chart>,
    strength: f32,
    goal: Option<&crate::goal_projection::GoalProjection>,
    budget: &Budget,
) -> Result<Option<Selected>, Error> {
    if chart.is_some() && goal.is_some()
        || !strength.is_finite()
        || strength < 0.
        || !tolerance.is_finite()
        || tolerance < 0.
        || normal.iter().any(|v| !v.is_finite())
    {
        return Err(Error::Invalid("Invalid three-sided candidate input"));
    }
    if chart.is_some_and(|chart| !chart.matches_boundary(source.points())) {
        return Err(Error::Invalid("Three-sided mapping has a foreign boundary"));
    }
    let mut best: Option<Selected> = None;
    let result = (|| {
        let ring = source.points();
        let count = ring.len();
        let centre = std::array::from_fn(|k| {
            (ring.iter().map(|p| f64::from(p[k])).sum::<f64>() / count as f64) as f32
        });
        for triple in corners(ring, normal, budget)? {
            if best
                .as_ref()
                .is_some_and(|b| crate::budget::refinement_finished((b.1.1).1))
            {
                return Err(Error::Timeout);
            }
            budget.check()?;
            let Some((faces, total)) = topology(count, triple, budget)? else {
                continue;
            };
            let mut points = ring.to_vec();
            points.resize(total, centre);
            let input: Input = (count, points, faces);
            let Some(mut trials) = solved(crate::adaptive::FitTrials::new(
                &input,
                normal,
                budget.remaining(),
                &|| budget.check(),
            ))?
            else {
                continue;
            };
            let mut fitted = None;
            while let Some(points) = solved(trials.next(&|| budget.check()))?.flatten() {
                if crate::validation::trial_checks_owned(&points, &input.2, normal, &|| {
                    budget.check()
                })? != Some(true)
                {
                    continue;
                }
                let raw = Expanded::mapped(count, points, input.2.clone());
                if raw.reflection_maps(masks, tolerance, budget)?.is_some() {
                    fitted = Some(raw);
                    break;
                }
            }
            let Some(raw) = fitted else {
                continue;
            };
            let (physical, missed) = if let Some(chart) = chart {
                let Some((points, faces)) =
                    solved(chart.project_checked(&raw.input.1, &raw.input.2, strength, budget))?
                        .flatten()
                else {
                    continue;
                };
                (Expanded::mapped(count, points, faces), 0)
            } else if let Some(goal) = goal {
                let Some(mapped) = solved(goal.mapped(&raw, budget))?.flatten() else {
                    continue;
                };
                mapped
            } else {
                (raw.clone(), 0)
            };
            let rank =
                crate::flow::rank_input(&physical.input, source.outside(), &|| budget.check())?;
            if best.as_ref().is_none_or(|(_, old, _, _, old_missed)| {
                missed < *old_missed
                    || missed == *old_missed
                        && compare(layout_rank(rank), layout_rank(*old)) == Ordering::Less
            }) {
                best = Some((raw, rank, "three-sided fill", false, missed));
            }
        }
        Ok(())
    })();
    match result {
        Ok(()) => Ok(best),
        Err(Error::Timeout) => {
            if let Some(best) = &mut best {
                best.3 = true;
            }
            Ok(best)
        }
        Err(error) => Err(error),
    }
}

#[cfg(test)]
#[path = "../../tests/three_sided.rs"]
mod tests;
