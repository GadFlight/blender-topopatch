//! Uniform cell-size and corner-shape metrics on an already projected quad layout.
use crate::vector::{cross, dot, sub};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use std::collections::HashMap;

use crate::Point64;
type Metrics = (f64, f64, f64, f64, f64);

fn length(a: Point64) -> f64 {
    dot(a, a).sqrt()
}

pub(crate) fn measure(
    points: &[Point64],
    faces: &[[usize; 4]],
    target: Option<f64>,
) -> Result<Metrics, &'static str> {
    if target.is_some_and(|value| !value.is_finite() || value <= 0.)
        || faces.is_empty()
        || points.iter().flatten().any(|x| !x.is_finite())
        || faces.iter().flatten().any(|&v| v >= points.len())
    {
        return Err("Invalid uniform-density coordinates, faces or target area");
    }
    let mut total = 0.0;
    let mut shape_sum = 0.0;
    let mut cells = Vec::with_capacity(faces.len());
    for face in faces {
        let mut area = 0.;
        let mut shape = 0.0_f64;
        for i in 0..4 {
            let origin = points[face[i]];
            let u = sub(points[face[(i + 3) % 4]], origin);
            let v = sub(points[face[(i + 1) % 4]], origin);
            let corner = length(cross(u, v));
            // Mean of both diagonal triangulation areas: independent of cycle origin.
            area += corner * 0.25;
            let condition = ((dot(u, u) + dot(v, v)) / (2.0 * corner).max(1e-300)).max(1.0);
            shape = shape.max(condition.ln());
        }
        total += area;
        shape_sum += shape * shape;
        cells.push((area, shape));
    }
    let target = target.unwrap_or(total / faces.len() as f64);
    if !target.is_finite() || target <= 0. {
        return Err("Uniform density requires positive measurable cell area");
    }
    let errors: Vec<_> = cells
        .iter()
        .map(|(area, _)| (area / target).max(1e-300).ln())
        .collect();
    let size_sum: f64 = errors.iter().map(|error| error * error).sum();
    let mut combined: Vec<_> = cells
        .iter()
        .zip(&errors)
        .map(|((_, shape), error)| (error * error + shape * shape).sqrt())
        .collect();
    let mut previous = HashMap::new();
    let mut jump_sum = 0.0;
    let mut jump_count = 0;
    for (row, face) in faces.iter().enumerate() {
        for i in 0..4 {
            let a = face[i];
            let b = face[(i + 1) % 4];
            if let Some(old) = previous.insert((a.min(b), a.max(b)), row) {
                jump_sum += (errors[row] - errors[old]).powi(2);
                jump_count += 1;
            }
        }
    }
    combined.sort_unstable_by(f64::total_cmp);
    let count = combined.len().div_ceil(20);
    let tail = combined[combined.len() - count..].iter().sum::<f64>() / count as f64;
    Ok((
        total,
        (size_sum / faces.len() as f64).sqrt(),
        (shape_sum / faces.len() as f64).sqrt(),
        tail,
        if jump_count == 0 {
            0.0
        } else {
            (jump_sum / jump_count as f64).sqrt()
        },
    ))
}

#[pyfunction(signature = (points, faces, target_area=None))]
pub fn density_quality(
    py: Python<'_>,
    points: Vec<Point64>,
    faces: Vec<[usize; 4]>,
    target_area: Option<f64>,
) -> PyResult<Metrics> {
    py.detach(|| measure(&points, &faces, target_area).map_err(PyValueError::new_err))
}

#[cfg(test)]
#[path = "../../tests/native_density_quality.rs"]
mod tests;
