// SPDX-License-Identifier: CC0-1.0
//! Intrinsic face checks shared by deformation limiting and final publication.
use crate::vector::{cross, dot};
use crate::{Point, errors::Error};

pub const FITTED_FACE_FAILURE: &str = "A face in this proposed fill could not be split into stable, consistently oriented triangles after fitting to the surface.";
pub const ROWS_FACE_FAILURE: &str = "The row layout search could not fit a valid fill to this surface. A proposed face folded over or collapsed during fitting. Try Inset Grid, a broader selection, or filling the selection in parts.";
pub const INSET_FACE_FAILURE: &str = "The inset layout search could not fit a valid fill to this surface. A proposed face folded over or collapsed during fitting. Try another Interior or fill the selection in parts.";
pub const FITTED_FACES_CROSS: &str = "Two faces of the proposed fill intersect after fitting to the surface. Try another Interior or a broader selection.";
pub const FOLDED_FILL: &str = "The best fill found folds sharply where the surface is smooth. Enable Whatever Works to accept a folded fill, or try another Interior or a broader selection.";
pub const ADAPTIVE_FACE_FAILURE: &str = "The row and Inset Grid searches could not fit a valid fill to this surface. Each encountered a face that folded over or collapsed during fitting. Try a broader selection or fill the selection in parts.";

/// Name the search that reported a fitted face failure.
pub fn summarize(error: Error, summary: &'static str) -> Error {
    match error {
        Error::Solve {
            message,
            reasons: 0,
        } if message == FITTED_FACE_FAILURE => Error::Solve {
            message: summary,
            reasons: 0,
        },
        error => error,
    }
}

/// A face no wider than this fraction of its longest edge has collapsed: its corners
/// differ only by float32 rounding, so its consistent orientation means nothing.
const COLLAPSED_WIDTH: f64 = 16. * f32::EPSILON as f64;

/// Whether a face has no area beyond rounding, so its shape says nothing.
pub fn collapsed(points: &[Point]) -> bool {
    let Some(&first) = points.first() else {
        return true;
    };
    let origin = first.map(f64::from);
    let local: Vec<[f64; 3]> = points
        .iter()
        .map(|p| std::array::from_fn(|i| f64::from(p[i]) - origin[i]))
        .collect();
    let mut normal = [0.; 3];
    let mut longest = 0f64;
    for (i, &a) in local.iter().enumerate() {
        let b = local[(i + 1) % local.len()];
        let (n, edge) = (cross(a, b), crate::vector::sub(b, a));
        normal = std::array::from_fn(|k| normal[k] + n[k]);
        longest = longest.max(dot(edge, edge));
    }
    dot(normal, normal) <= (longest * COLLAPSED_WIDTH).powi(2)
}

pub fn valid(points: &[Point]) -> bool {
    valid_checked(points, &|| Ok(())).expect("infallible polygon check")
}

pub fn valid_checked(
    points: &[Point],
    check: &dyn Fn() -> Result<(), Error>,
) -> Result<bool, Error> {
    if points.len() < 3 || points.iter().flatten().any(|p| !p.is_finite()) {
        return Ok(false);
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
        return Ok(false);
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
    let Some(shown) = shown_checked(points, check)? else {
        return Ok(false);
    };
    Ok(!any_checked(shown, check, &|triangle| {
        !triangle_valid(triangle)
    })?)
}

/// Poll during the lazy scan as well as during diagonal setup. A convex n-gon
/// yields n choose 3 triangles even after the diagonal table has been built.
pub fn any_checked(
    triangles: impl Iterator<Item = [usize; 3]>,
    check: &dyn Fn() -> Result<(), Error>,
    predicate: &dyn Fn([usize; 3]) -> bool,
) -> Result<bool, Error> {
    for (i, triangle) in triangles.enumerate() {
        if i % 64 == 63 {
            check()?;
        }
        if predicate(triangle) {
            return Ok(true);
        }
    }
    Ok(false)
}

/// Every triangle the polygon can show faces `normal` with positive area, as Python's
/// `geometry_core.triangles_forward` decides.
pub fn forward(points: &[Point], normal: Point) -> bool {
    shown_triangles(points).is_some_and(|mut shown| {
        shown.all(|[a, b, c]| {
            crate::vector::mathutils_dot(
                cross(
                    crate::vector::sub(points[b], points[a]),
                    crate::vector::sub(points[c], points[a]),
                ),
                normal,
            ) > 0.
        })
    })
}

/// Every triangle this polygon can show, whichever program splits it.
///
/// A triangle or quad has one split: the quad's follows publication. A larger polygon
/// is split differently by different programs, so judge all of their choices: every
/// triangle whose sides are edges or diagonals inside the polygon, seen flat along its
/// own Newell normal, and every triangle of the published split (`triangles`). On a
/// warped polygon that split projects along another axis and can use a diagonal that
/// lies outside the Newell outline, so it is judged too. Corners in a straight line
/// give no triangle. `None` means no split exists, because the outline crosses itself
/// or has no area when seen flat.
///
/// Orientation, folding and validity checks use this; measuring a surface needs one
/// split that covers the polygon once, which `triangles` provides.
pub fn shown_triangles(
    points: &[Point],
) -> Option<impl Iterator<Item = [usize; 3]> + Clone + use<>> {
    shown_checked(points, &|| Ok(())).expect("infallible polygon check")
}

pub fn shown_checked(
    points: &[Point],
    check: &dyn Fn() -> Result<(), Error>,
) -> Result<Option<impl Iterator<Item = [usize; 3]> + Clone + use<>>, Error> {
    use rayon::iter::Either;
    let n = points.len();
    match n {
        0..=2 => return Ok(None),
        3 => return Ok(Some(Either::Left(vec![[0, 1, 2]].into_iter()))),
        4 => {
            return Ok(Some(Either::Left(
                quad_triangles(points).to_vec().into_iter(),
            )));
        }
        _ => {}
    }
    if points.iter().flatten().any(|p| !p.is_finite()) {
        return Ok(None);
    }
    let origin = points[0].map(f64::from);
    let local: Vec<[f64; 3]> = points
        .iter()
        .map(|p| std::array::from_fn(|i| f64::from(p[i]) - origin[i]))
        .collect();
    let mut normal = [0.; 3];
    for i in 0..n {
        let c = cross(local[i], local[(i + 1) % n]);
        for axis in 0..3 {
            normal[axis] += c[axis];
        }
    }
    let length = dot(normal, normal).sqrt();
    if !length.is_finite() || length == 0. {
        return Ok(None);
    }
    let w = normal.map(|v| v / length);
    // Any axis not parallel to the normal gives a basis whose outline winds positively.
    let seed = if w[0].abs() < 0.9 {
        [1., 0., 0.]
    } else {
        [0., 1., 0.]
    };
    let u = {
        let c = cross(seed, w);
        let l = dot(c, c).sqrt();
        c.map(|v| v / l)
    };
    let v = cross(w, u);
    let flat: Vec<[f64; 2]> = local.iter().map(|&p| [dot(p, u), dot(p, v)]).collect();
    let orient = |a: [f64; 2], b: [f64; 2], c: [f64; 2]| {
        (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])
    };
    let between = |a: [f64; 2], b: [f64; 2], p: [f64; 2]| {
        a[0].min(b[0]) <= p[0]
            && p[0] <= a[0].max(b[0])
            && a[1].min(b[1]) <= p[1]
            && p[1] <= a[1].max(b[1])
    };
    // Closed segments: touching counts, because it also leaves no room for a split.
    let meet = |a: [f64; 2], b: [f64; 2], c: [f64; 2], d: [f64; 2]| {
        let [d1, d2, d3, d4] = [
            orient(c, d, a),
            orient(c, d, b),
            orient(a, b, c),
            orient(a, b, d),
        ];
        (d1 * d2 < 0. && d3 * d4 < 0.)
            || (d1 == 0. && between(c, d, a))
            || (d2 == 0. && between(c, d, b))
            || (d3 == 0. && between(a, b, c))
            || (d4 == 0. && between(a, b, d))
    };
    let edge = |i: usize| (flat[i], flat[(i + 1) % n]);
    for i in 0..n {
        check()?;
        for j in i + 2..n {
            if i == 0 && j == n - 1 {
                continue;
            }
            let ((a, b), (c, d)) = (edge(i), edge(j));
            if meet(a, b, c, d) {
                return Ok(None);
            }
        }
    }
    // A diagonal is inside when it leaves both ends into the polygon and touches no
    // edge away from them.
    let opens = |a: usize, b: usize| {
        let [previous, here, next, there] =
            [flat[(a + n - 1) % n], flat[a], flat[(a + 1) % n], flat[b]];
        if orient(previous, here, next) >= 0. {
            orient(here, there, previous) > 0. && orient(there, here, next) > 0.
        } else {
            !(orient(here, there, next) >= 0. && orient(there, here, previous) >= 0.)
        }
    };
    let mut usable = vec![vec![false; n]; n];
    for i in 0..n {
        usable[i][(i + 1) % n] = true;
        usable[(i + 1) % n][i] = true;
    }
    for i in 0..n {
        check()?;
        for j in i + 2..n {
            if i == 0 && j == n - 1 {
                continue;
            }
            if j % 32 == 0 {
                check()?;
            }
            let inside = opens(i, j)
                && opens(j, i)
                && (0..n).all(|e| {
                    let f = (e + 1) % n;
                    e == i || e == j || f == i || f == j || {
                        let (c, d) = edge(e);
                        !meet(flat[i], flat[j], c, d)
                    }
                });
            usable[i][j] = inside;
            usable[j][i] = inside;
        }
    }
    let longest = (0..n)
        .map(|i| {
            let e = crate::vector::sub(local[(i + 1) % n], local[i]);
            dot(e, e)
        })
        .fold(0., f64::max);
    let spans = move |[i, j, k]: [usize; 3]| {
        let c = cross(
            crate::vector::sub(local[j], local[i]),
            crate::vector::sub(local[k], local[i]),
        );
        dot(c, c) > (longest * COLLAPSED_WIDTH).powi(2)
    };
    // A convex n-gon can show n choose 3 triangles. Keep only the diagonal table.
    let mut extra = Vec::new();
    for mut triangle in crate::tessellation::polygon_checked(points, check)? {
        let first = (0..3).min_by_key(|&c| triangle[c]).unwrap();
        triangle.rotate_left(first);
        let [i, j, k] = triangle;
        if !(j < k && usable[i][j] && usable[j][k] && usable[i][k]) && spans(triangle) {
            extra.push(triangle);
        }
    }
    let mut pairs = (0..n).flat_map(move |i| (i + 1..n).map(move |j| (i, j)));
    let mut remaining = 0..0;
    let mut pair = (0usize, 0usize);
    let mut triples = std::iter::from_fn(move || {
        loop {
            let (i, j) = pair;
            if let Some(k) = remaining.find(|&k| usable[j][k] && usable[i][k] && spans([i, j, k])) {
                return Some([i, j, k]);
            }
            pair = pairs.find(|&(i, j)| usable[i][j])?;
            remaining = pair.1 + 1..n;
        }
    })
    .peekable();
    if triples.peek().is_none() {
        return Ok(None);
    }
    Ok(Some(Either::Right(triples.chain(extra))))
}

pub fn valid_indexed(points: &[Point], face: &[usize]) -> bool {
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
pub fn quad_triangles(points: &[Point]) -> [[usize; 3]; 2] {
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

pub fn triangles(points: &[Point]) -> Vec<[usize; 3]> {
    if points.len() == 3 {
        vec![[0, 1, 2]]
    } else if points.len() == 4 {
        quad_triangles(points).to_vec()
    } else {
        crate::tessellation::polygon(points)
    }
}
