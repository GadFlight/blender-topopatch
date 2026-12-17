// SPDX-License-Identifier: CC0-1.0
//! Simple Fill's first valid uniform relaxation, preserving its twelve fixed backtracking steps.
use crate::vector::{mathutils_length as length, sub};
use crate::{Point, adaptive::Input, budget::Budget, errors::Error};
pub(crate) fn area(points: &[Point], face: &[usize]) -> f64 {
    let mut vector = [0f32; 3];
    for i in 0..face.len() {
        let (a, b) = (points[face[i]], points[face[(i + 1) % face.len()]]);
        for (axis, value) in vector.iter_mut().enumerate() {
            let (j, k) = ((axis + 1) % 3, (axis + 2) % 3);
            *value +=
                ((f64::from(a[j]) - f64::from(b[j])) * (f64::from(a[k]) + f64::from(b[k]))) as f32;
        }
    }
    length(vector) * 0.5
}
pub(crate) fn relaxed(input: &Input, normal: Point, budget: &Budget) -> Result<Vec<Point>, Error> {
    if input.1.len() == input.0 {
        return Ok(input.1.clone());
    }
    let scale = input.1[..input.0]
        .iter()
        .map(|&p| length(sub(p, input.1[0])))
        .fold(0., f64::max);
    let target =
        crate::adaptive::diffuse_target(input, Some(scale * 1e-7), budget.remaining(), &|| {
            budget.check()
        })?;
    let areas: Vec<_> = input.2.iter().map(|f| area(&input.1, f)).collect();
    let mut proposed = input.1.clone();
    for attempt in 0..12 {
        budget.check()?;
        let fraction = 0.5f32.powi(attempt);
        for i in input.0..input.1.len() {
            proposed[i] =
                std::array::from_fn(|k| input.1[i][k] + (target[i][k] - input.1[i][k]) * fraction);
        }
        if crate::validation::canonical_indexed(&proposed, &input.2, normal, &areas, &|| {
            budget.check()
        })? {
            return Ok(proposed);
        }
    }
    Ok(input.1.clone())
}

pub(crate) fn grid(
    points: &[Point],
    order: &[usize],
    width: usize,
    budget: &Budget,
) -> Result<Input, Error> {
    if !order.len().is_multiple_of(2)
        || width == 0
        || width >= order.len() / 2
        || order.iter().any(|&v| v >= points.len())
    {
        return Err(Error::Invalid(
            "A grid requires an even rim and positive side dimensions",
        ));
    }
    let height = order.len() / 2 - width;
    let mut coordinates = points.to_vec();
    let ordered: Vec<_> = order.iter().map(|&v| points[v]).collect();
    let mut rows = vec![0; (width + 1) * (height + 1)];
    let at = |i, j| j * (width + 1) + i;
    for i in 0..=width {
        rows[at(i, 0)] = order[i];
        rows[at(i, height)] = order[2 * width + height - i];
    }
    for j in 0..=height {
        rows[at(0, j)] = order[(order.len() - j) % order.len()];
        rows[at(width, j)] = order[width + j];
    }
    for j in 1..height {
        budget.check()?;
        for i in 1..width {
            rows[at(i, j)] = coordinates.len();
            coordinates.push(crate::rim_quality::position(&ordered, width, i, j));
        }
    }
    let mut faces = Vec::with_capacity(width * height);
    for j in 0..height {
        budget.check()?;
        for i in 0..width {
            faces.push(vec![
                rows[at(i, j)],
                rows[at(i + 1, j)],
                rows[at(i + 1, j + 1)],
                rows[at(i, j + 1)],
            ]);
        }
    }
    Ok((points.len(), coordinates, faces))
}
