// SPDX-License-Identifier: CC0-1.0
//! Small fixed-size vector helpers shared by the f32 and f64 engines.
//!
//! Generic arithmetic keeps the caller's precision and evaluates components in a fixed
//! order (`dot` is `(x + y) + z`). Helpers with mixed precision document their conversions.
//! The explicitly named mathutils helpers preserve Blender's different rounding contract.
use std::ops::{Add, Mul, Sub};

/// A polygon mesh: vertex positions and faces as vertex-index rows.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct PolygonMesh {
    pub points: Vec<crate::Point>,
    pub faces: Vec<Vec<usize>>,
}

pub fn add<T: Copy + Add<Output = T>>(a: [T; 3], b: [T; 3]) -> [T; 3] {
    std::array::from_fn(|axis| a[axis] + b[axis])
}

/// Round the factor to f32 before multiplying, rather than rounding an f64 product.
pub fn scale(a: [f32; 3], factor: f64) -> [f32; 3] {
    let factor = factor as f32;
    a.map(|v| v * factor)
}

/// Sum in caller order using f32, then multiply by the f32 reciprocal of the f64 count.
/// An empty input retains the arithmetic result (NaN in every component).
pub fn mean(points: impl ExactSizeIterator<Item = [f32; 3]>) -> [f32; 3] {
    let count = points.len() as f64;
    scale(points.fold([0.; 3], add), 1. / count)
}

/// Blend top/bottom/left/right samples, subtracting corners in 00, 10, 01, 11 order.
/// The fixed addition order and f32 factors preserve Adaptive and Rim coordinates.
pub fn coons(
    [top, bottom, left, right]: [[f32; 3]; 4],
    [p00, p10, p01, p11]: [[f32; 3]; 4],
    u: f64,
    v: f64,
) -> [f32; 3] {
    let corners = add(
        add(
            add(scale(p00, (1. - u) * (1. - v)), scale(p10, u * (1. - v))),
            scale(p01, (1. - u) * v),
        ),
        scale(p11, u * v),
    );
    sub(
        add(
            add(
                add(scale(top, 1. - v), scale(bottom, v)),
                scale(left, 1. - u),
            ),
            scale(right, u),
        ),
        corners,
    )
}

pub fn sub<T: Copy + Sub<Output = T>>(a: [T; 3], b: [T; 3]) -> [T; 3] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

pub fn dot<T: Copy + Add<Output = T> + Mul<Output = T>>(a: [T; 3], b: [T; 3]) -> T {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

/// mathutils.Vector.dot multiplies in f32 and accumulates in f64, last component first.
pub fn mathutils_dot(a: [f32; 3], b: [f32; 3]) -> f64 {
    (0..3).rev().map(|i| f64::from(a[i] * b[i])).sum()
}

pub fn mathutils_length(a: [f32; 3]) -> f64 {
    mathutils_dot(a, a).sqrt()
}

/// normalize_vn sums squared components in double, rounds the length to float,
/// then multiplies by a float reciprocal (unlike Vector.dot above).
pub fn mathutils_normalized(a: [f32; 3]) -> [f32; 3] {
    let squared: f64 = a.iter().rev().map(|&v| f64::from(v).powi(2)).sum();
    let inverse = if squared > 1e-35 {
        1. / squared.sqrt() as f32
    } else {
        0.
    };
    a.map(|v| v * inverse)
}

pub fn cross<T: Copy + Sub<Output = T> + Mul<Output = T>>(a: [T; 3], b: [T; 3]) -> [T; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

/// Python's built-in `sum` over floats, which compensates for rounding (Neumaier).
/// Ports of Python code that summed floats use this to keep the same result.
pub fn python_sum(values: impl IntoIterator<Item = f64>) -> f64 {
    let (mut total, mut correction) = (0f64, 0f64);
    for value in values {
        let next = total + value;
        correction += if total.abs() >= value.abs() {
            (total - next) + value
        } else {
            (value - next) + total
        };
        total = next;
    }
    // A non-finite correction comes from overflow or a non-finite input. Preserve
    // the ordinary sum's infinity/NaN, as Python does, instead of adding that correction.
    if correction != 0. && correction.is_finite() {
        total + correction
    } else {
        total
    }
}
/// Twice the signed area of the 2D triangle `abc`; positive when counter-clockwise.
pub fn orient(a: [f64; 2], b: [f64; 2], c: [f64; 2]) -> f64 {
    (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])
}

pub fn distance(a: [f64; 3], b: [f64; 3]) -> f64 {
    (0..3).map(|k| (a[k] - b[k]).powi(2)).sum::<f64>().sqrt()
}

/// An orthonormal in-plane basis for f32 screening, or `None` for a zero normal.
pub fn plane_basis(normal: [f32; 3]) -> Option<([f32; 3], [f32; 3])> {
    let axis = (0..3)
        .min_by(|&a, &b| normal[a].abs().total_cmp(&normal[b].abs()))
        .unwrap();
    let mut seed = [0.0; 3];
    seed[axis] = 1.0;
    let basis = cross(normal, seed);
    let length = dot(basis, basis).sqrt();
    if length == 0.0 {
        return None;
    }
    let u = basis.map(|value| value / length);
    let v = cross(normal, u);
    Some((u, v))
}

/// An orthonormal basis of the plane across `normal`, in double precision
/// (`surface_folds.plane_basis`), or `None` for a zero normal.
pub fn plane_basis_f64(normal: [f64; 3]) -> Option<([f64; 3], [f64; 3])> {
    let axis = (0..3)
        .min_by(|&a, &b| normal[a].abs().total_cmp(&normal[b].abs()))
        .unwrap();
    let mut seed = [0.0; 3];
    seed[axis] = 1.0;
    let u = cross(normal, seed);
    let length = dot(u, u).sqrt();
    if length == 0.0 {
        return None;
    }
    let u = u.map(|value| value / length);
    let v = cross(normal, u);
    let length = dot(v, v).sqrt();
    Some((u, v.map(|value| value / length)))
}

/// A total order for `sort_by`/`min_by` that keeps signed zeros equal (unlike `total_cmp`, which
/// would change Python-compatible tie-breaking) and sorts NaN after every number.
pub fn nan_last_cmp<T: PartialOrd + Copy>(a: T, b: T) -> std::cmp::Ordering {
    #[allow(clippy::eq_op)]
    let (nan_a, nan_b) = (a != a, b != b);
    match (nan_a, nan_b) {
        (false, false) => a.partial_cmp(&b).unwrap_or(std::cmp::Ordering::Equal),
        _ => nan_a.cmp(&nan_b),
    }
}

/// Lexicographic `nan_last_cmp` over coordinates, so a NaN cannot panic a sort.
pub fn point_cmp<T: PartialOrd + Copy, const N: usize>(
    a: &[T; N],
    b: &[T; N],
) -> std::cmp::Ordering {
    a.iter()
        .zip(b)
        .map(|(&x, &y)| nan_last_cmp(x, y))
        .find(|order| order.is_ne())
        .unwrap_or(std::cmp::Ordering::Equal)
}

/// Undirected edge key with the smaller vertex first.
pub fn edge(a: usize, b: usize) -> (usize, usize) {
    (a.min(b), a.max(b))
}
