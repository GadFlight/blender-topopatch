// SPDX-License-Identifier: CC0-1.0
//! Intrinsic face checks shared by deformation limiting and final publication.
use crate::vector::{cross, dot};
use crate::{Point, errors::Error};

pub(crate) const FITTED_FACE_FAILURE: &str = "A face in this proposed fill could not be split into stable, consistently oriented triangles after fitting to the surface.";
pub(crate) const ROWS_FACE_FAILURE: &str = "The row layout search could not fit a valid fill to this surface. A proposed face folded over or collapsed during fitting. Try Inset Grid, a broader selection, or filling the selection in parts.";
pub(crate) const INSET_FACE_FAILURE: &str = "The inset layout search could not fit a valid fill to this surface. A proposed face folded over or collapsed during fitting. Try another Interior or fill the selection in parts.";
pub(crate) const ADAPTIVE_FACE_FAILURE: &str = "The row and Inset Grid searches could not fit a valid fill to this surface. Each encountered a face that folded over or collapsed during fitting. Try a broader selection or fill the selection in parts.";

/// Name the search that reported a fitted face failure.
pub(crate) fn summarize(error: Error, summary: &'static str) -> Error {
    match error {
        Error::Solve(message, 0) if message == FITTED_FACE_FAILURE => Error::Solve(summary, 0),
        error => error,
    }
}

/// A face no wider than this fraction of its longest edge has collapsed: its corners
/// differ only by float32 rounding, so its consistent orientation means nothing.
const COLLAPSED_WIDTH: f64 = 16. * f32::EPSILON as f64;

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
    let longest = (0..local.len())
        .map(|i| {
            let edge = crate::vector::sub(local[(i + 1) % local.len()], local[i]);
            dot(edge, edge)
        })
        .fold(0., f64::max);
    if !squared.is_finite() || squared <= (longest * COLLAPSED_WIDTH).powi(2) {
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

/// Use the other diagonal when the first pair of oriented normals diverges by over 90°.
pub(crate) fn quad_triangles(points: &[Point]) -> [[usize; 3]; 2] {
    let [x, y, z] = points[0];
    let [ab, ac, ad] =
        [points[1], points[2], points[3]].map(|[px, py, pz]| [px - x, py - y, pz - z]);
    let [ax, ay, az] = cross(ab, ac);
    let [bx, by, bz] = cross(ac, ad);
    if ax * bx + ay * by + az * bz < 0.0 {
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

#[cfg(test)]
#[path = "../../tests/face_checks.rs"]
mod tests;
