//! Conservative parallel screening of proposed polygons. A `true` result only means
//! "check this one"; borderline polygons still go through Blender/Python checks.
use crate::Point;
use crate::vector::{cross, dot, orient, plane_basis, sub};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use rayon::prelude::*;

#[cfg(test)]
#[path = "../../tests/native_screening.rs"]
mod indexed_tests;

pub(crate) fn suspect(normal: Point, original_area: f64, points: &[Point]) -> bool {
    // Large n-gons use Python's bounded sweep and cooperative deadline checks.
    if points.len() < 3
        || points.len() > 16
        || original_area <= 0.0
        || !original_area.is_finite()
        || normal
            .iter()
            .chain(points.iter().flatten())
            .any(|x| !x.is_finite())
    {
        return true;
    }
    let Some((u, v)) = plane_basis(normal) else {
        return true;
    };
    // At most 16 points (checked above), so the rows fit fixed stack buffers.
    let mut offset_rows = [[0.0f32; 3]; 16];
    let mut projected_rows = [[0.0f64; 2]; 16];
    for (i, &point) in points.iter().enumerate() {
        let offset = sub(point, points[0]);
        offset_rows[i] = offset;
        projected_rows[i] = [f64::from(dot(offset, u)), f64::from(dot(offset, v))];
    }
    let offsets = &offset_rows[..points.len()];
    let projected = &projected_rows[..points.len()];
    let scale = offsets
        .iter()
        .flatten()
        .map(|x| f64::from(x.abs()))
        .fold(0.0, f64::max);
    // Leave float32-sensitive decisions to the canonical Blender mathutils implementation.
    let epsilon = scale * scale * 1e-5;
    let count = points.len();
    let area: f64 = (0..count)
        .map(|i| f64::from(dot(normal, cross(offsets[i], offsets[(i + 1) % count]))) / 2.0)
        .sum();
    if !area.is_finite() || area <= original_area * 0.02 + epsilon {
        return true;
    }
    for i in 0..count {
        let a = projected[i];
        let b = projected[(i + 1) % count];
        if (a[0] - b[0]).powi(2) + (a[1] - b[1]).powi(2) <= epsilon {
            return true;
        }
        for j in (i + 2)..count {
            if i == 0 && j == count - 1 {
                continue;
            }
            let c = projected[j];
            let d = projected[(j + 1) % count];
            let ab = [orient(a, b, c), orient(a, b, d)];
            let cd = [orient(c, d, a), orient(c, d, b)];
            let separated = |s: [f64; 2]| {
                (s[0] > epsilon && s[1] > epsilon) || (s[0] < -epsilon && s[1] < -epsilon)
            };
            if !separated(ab) && !separated(cd) {
                return true;
            }
        }
    }
    false
}

#[pyfunction]
pub(crate) fn suspect_faces(
    py: Python<'_>,
    normals: Vec<Point>,
    areas: Vec<f64>,
    polygons: Vec<Vec<Point>>,
) -> PyResult<Vec<usize>> {
    if normals.len() != areas.len() || normals.len() != polygons.len() {
        return Err(PyValueError::new_err(
            "Normals, areas and polygons must have equal lengths",
        ));
    }
    Ok(py.detach(move || {
        let check = |i: usize| suspect(normals[i], areas[i], &polygons[i]);
        if polygons.len() >= 512 {
            (0..polygons.len())
                .into_par_iter()
                .filter(|&i| check(i))
                .collect()
        } else {
            (0..polygons.len()).filter(|&i| check(i)).collect()
        }
    }))
}

#[pyfunction]
pub(crate) fn suspect_indexed(
    py: Python<'_>,
    normal: Point,
    areas: Vec<f64>,
    points: Vec<Point>,
    faces: Vec<Vec<usize>>,
) -> PyResult<Vec<usize>> {
    if areas.len() != faces.len() || faces.iter().flatten().any(|&i| i >= points.len()) {
        return Err(PyValueError::new_err("Invalid indexed screening input"));
    }
    Ok(py.detach(move || {
        let check = |i: usize| indexed(normal, areas[i], &points, &faces[i]);
        if faces.len() >= 512 {
            (0..faces.len())
                .into_par_iter()
                .filter(|&i| check(i))
                .collect()
        } else {
            (0..faces.len()).filter(|&i| check(i)).collect()
        }
    }))
}

fn indexed(normal: Point, area: f64, points: &[Point], face: &[usize]) -> bool {
    if face.len() < 3 || face.len() > 16 {
        return true;
    }
    let mut polygon = [[0.; 3]; 16];
    for (point, &vertex) in polygon.iter_mut().zip(face) {
        *point = points[vertex];
    }
    suspect(normal, area, &polygon[..face.len()])
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn valid_crossed_reversed_and_squeezed() {
        let square = [[0., 0., 0.], [1., 0., 0.], [1., 1., 0.], [0., 1., 0.]];
        assert!(!suspect([0., 0., 1.], 1., &square));
        assert!(suspect([0., 0., -1.], 1., &square));
        assert!(suspect([0., 0., 1.], 100., &square));
        assert!(suspect(
            [0., 0., 1.],
            1.,
            &[square[0], square[2], square[1], square[3]]
        ));
    }
}
