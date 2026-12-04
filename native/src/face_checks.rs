//! Intrinsic face checks shared by deformation limiting and final publication.
use crate::vector::{cross, dot};
use crate::{Point, budget::Budget, errors::Error, mesh_input::read};
use pyo3::{buffer::PyBuffer, prelude::*};
use rayon::prelude::*;

pub(crate) fn valid(points: &[Point]) -> bool {
    if points.len() < 3 || points.iter().flatten().any(|p| !p.is_finite()) {
        return false;
    }
    // Subtract in f64 before Newell accumulation: world-coordinate cancellation must
    // not change the sign between relaxation and publication.
    let origin = points[0].map(f64::from);
    let mut stack = [[0.; 3]; 4];
    let mut storage = Vec::new();
    let local = if points.len() <= 4 {
        &mut stack[..points.len()]
    } else {
        storage.resize(points.len(), [0.; 3]);
        storage.as_mut_slice()
    };
    for (row, p) in local.iter_mut().zip(points) {
        *row = std::array::from_fn(|i| f64::from(p[i]) - origin[i]);
    }
    let mut normal = [0.; 3];
    for i in 0..local.len() {
        let n = cross(local[i], local[(i + 1) % local.len()]);
        for axis in 0..3 {
            normal[axis] += n[axis];
        }
    }
    let squared = dot(normal, normal);
    if !squared.is_finite() || squared <= 0. {
        return false;
    }
    // Eight float32 ulps of the face area protect Blender's normal and diagonal
    // calculations from a near-zero triangle changing sign after publication.
    let margin = squared * 8. * f64::from(f32::EPSILON);
    let triangle_valid = |[a, b, c]: [usize; 3]| {
        let ab = std::array::from_fn(|i| local[b][i] - local[a][i]);
        let ac = std::array::from_fn(|i| local[c][i] - local[a][i]);
        let signed = dot(cross(ab, ac), normal);
        if signed > margin {
            return true;
        }
        if signed <= 0. {
            return false;
        }
        // A Boolean intersection can leave a short but well-resolved edge. Its
        // triangle occupies little of the quad even at a healthy opening angle.
        // Verify winding from all three float32 origins before accepting it.
        let bc = crate::vector::sub(local[c], local[b]);
        let lengths = [dot(ab, ab), dot(bc, bc), dot(ac, ac)];
        let shortest = lengths.into_iter().fold(f64::INFINITY, f64::min);
        let longest = lengths.into_iter().fold(0., f64::max);
        shortest < longest * f64::from(f32::EPSILON).powi(2)
            && [[a, b, c], [b, c, a], [c, a, b]]
                .into_iter()
                .all(|[i, j, k]| {
                    let n = cross(
                        crate::vector::sub(points[j], points[i]),
                        crate::vector::sub(points[k], points[i]),
                    )
                    .map(f64::from);
                    dot(n, normal) > 0.5 * signed
                })
    };
    match points.len() {
        3 => triangle_valid([0, 1, 2]),
        4 => quad_triangles(points).into_iter().all(triangle_valid),
        _ => {
            let triangles = triangles(points);
            triangles.len() == points.len() - 2 && triangles.into_iter().all(triangle_valid)
        }
    }
}

pub(crate) fn valid_indexed(points: &[Point], face: &[usize]) -> bool {
    if face.len() <= 4 {
        let mut polygon = [[0.; 3]; 4];
        for (row, &i) in polygon.iter_mut().zip(face) {
            *row = points[i];
        }
        valid(&polygon[..face.len()])
    } else {
        valid(&face.iter().map(|&i| points[i]).collect::<Vec<_>>())
    }
}

fn quad_triangles(points: &[Point]) -> [[usize; 3]; 2] {
    let [a, b, c, d] = [points[0], points[1], points[2], points[3]];
    if crate::vector::dot(
        crate::vector::cross(crate::vector::sub(b, a), crate::vector::sub(c, a)),
        crate::vector::cross(crate::vector::sub(d, a), crate::vector::sub(c, a)),
    ) > 0.
    {
        [[0, 1, 3], [1, 2, 3]]
    } else {
        [[0, 1, 2], [0, 2, 3]]
    }
}

pub(crate) fn triangles(points: &[Point]) -> Vec<[usize; 3]> {
    if points.len() == 3 {
        vec![[0, 1, 2]]
    } else if points.len() == 4 {
        quad_triangles(points).to_vec()
    } else {
        crate::tessellation::polygon(points)
    }
}

#[pyfunction]
pub(crate) fn intrinsic_faces(
    py: Python<'_>,
    points: PyBuffer<f32>,
    offsets: PyBuffer<i32>,
    seconds: Option<f64>,
) -> PyResult<Vec<usize>> {
    let points = read(py, points, 3)?;
    let offsets = read(py, offsets, 1)?;
    if !crate::budget::valid_seconds(seconds)
        || offsets.first() != Some(&0)
        || offsets.last().copied() != Some((points.len() / 3) as i32)
        || offsets
            .windows(2)
            .any(|w| w[0] < 0 || i64::from(w[1]) - i64::from(w[0]) < 3)
    {
        return Err(Error::Invalid("Invalid intrinsic face rows").into());
    }
    py.detach(|| {
        let budget = Budget::start(seconds);
        budget.check()?;
        let check = |(i, w): (usize, &[i32])| -> Result<Option<usize>, Error> {
            budget.check()?;
            let polygon: &[Point] = points[w[0] as usize * 3..w[1] as usize * 3]
                .as_chunks::<3>()
                .0;
            Ok((!valid(polygon)).then_some(i))
        };
        let rows: Vec<_> = if offsets.len() > 512 {
            offsets
                .par_windows(2)
                .enumerate()
                .map(check)
                .collect::<Result<Vec<_>, _>>()?
        } else {
            offsets
                .windows(2)
                .enumerate()
                .map(check)
                .collect::<Result<Vec<_>, _>>()?
        };
        Ok(rows.into_iter().flatten().collect())
    })
    .map_err(|error: Error| error.into())
}

#[cfg(test)]
#[path = "../../tests/face_checks.rs"]
mod tests;
