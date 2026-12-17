// SPDX-License-Identifier: CC0-1.0
//! Candidate polygon validation and conservative screening on owned coordinates.
use crate::budget::Budget;
use crate::vector::{cross, dot, mathutils_dot, mathutils_normalized, orient, sub};
use crate::{Point, Point64, errors::Error};
use rayon::prelude::*;

pub(crate) type QuadChecks = Option<(bool, Vec<(usize, f64)>)>;

/// Exact f32 publication diagonals and canonical polygon checks. Screening avoids
/// the normal-plane construction for ordinary quads; uncertain quads stay native too.
pub(crate) fn quad_checks_owned(
    points: &[Point],
    faces: &[Vec<usize>],
    normal: Point,
    check: &dyn Fn() -> Result<(), Error>,
) -> Result<QuadChecks, Error> {
    if faces.iter().any(|face| face.len() != 4) {
        return Ok(None);
    }
    check()?;
    if points
        .iter()
        .flatten()
        .chain(normal.iter())
        .any(|v| !v.is_finite())
    {
        return Ok(Some((false, Vec::new())));
    }
    for (index, face) in faces.iter().enumerate() {
        if index % 64 == 0 {
            check()?;
        }
        let [a, b, c, d] = [
            points[face[0]],
            points[face[1]],
            points[face[2]],
            points[face[3]],
        ];
        let ac_first = cross(sub(b, a), sub(c, a));
        let ac_second = cross(sub(c, a), sub(d, a));
        let bd_first = cross(sub(b, a), sub(d, a));
        let bd_second = cross(sub(c, b), sub(d, b));
        let positive = |first: Point, second: Point, goal: Point| {
            dot(first, goal) > 0. && dot(second, goal) > 0.
        };
        let flip = dot(ac_first, ac_second.map(|v| -v)) > 0.;
        if !(if flip {
            positive(bd_first, bd_second, normal)
        } else {
            positive(ac_first, ac_second, normal)
        }) {
            return Ok(Some((false, Vec::new())));
        }
        let mut local = cross(sub(a, c), sub(b, d));
        let squared = dot(local, local);
        let inverse = if squared > 1e-35 {
            1. / squared.sqrt()
        } else {
            0.
        };
        local = local.map(|v| v * inverse);
        if !positive(ac_first, ac_second, local) && !positive(bd_first, bd_second, local) {
            return Ok(Some((false, Vec::new())));
        }
        let polygon = [a, b, c, d];
        let mut newell = [0.0f32; 3];
        for row in 0..4 {
            let (first, second) = (polygon[row], polygon[(row + 1) % 4]);
            for (axis, value) in newell.iter_mut().enumerate() {
                let (i, j) = ((axis + 1) % 3, (axis + 2) % 3);
                *value += (first[i] - second[i]) * (first[j] + second[j]);
            }
        }
        let area = f64::from(dot(newell, newell).sqrt() * 0.5);
        if crate::screening::suspect(normal, area, &polygon)
            && !canonical_valid(&polygon, normal, area)
        {
            return Ok(Some((false, Vec::new())));
        }
    }
    Ok(Some((true, Vec::new())))
}

fn canonical_valid<const N: usize>(points: &[Point; N], normal: Point, original_area: f64) -> bool {
    if original_area == 0. || mathutils_dot(normal, normal) == 0. {
        return false;
    }
    let axis = (0..3)
        .min_by(|&a, &b| normal[a].abs().total_cmp(&normal[b].abs()))
        .unwrap();
    let mut seed = [0.; 3];
    seed[axis] = 1.;
    let u = mathutils_normalized(cross(normal, seed));
    let v = cross(normal, u);
    let offsets = points.map(|p| sub(p, points[0]));
    let flat = offsets.map(|p| [mathutils_dot(p, u), mathutils_dot(p, v)]);
    for i in 0..N {
        let (a, b) = (flat[i], flat[(i + 1) % N]);
        if a == b {
            return false;
        }
        for j in i + 2..N {
            if i == 0 && j == N - 1 {
                continue;
            }
            let (c, d) = (flat[j], flat[(j + 1) % N]);
            if crossed(a, b, c, d) {
                return false;
            }
        }
    }
    let area = (0..N)
        .map(|i| mathutils_dot(normal, cross(offsets[i], offsets[(i + 1) % N])))
        .sum::<f64>()
        / 2.;
    area > 0. && area >= original_area * 0.02
}

pub(crate) fn canonical_indexed(
    points: &[Point],
    faces: &[Vec<usize>],
    normal: Point,
    areas: &[f64],
    check: &dyn Fn() -> Result<(), Error>,
) -> Result<bool, Error> {
    let mut polygon = [[0.; 3]; 4];
    let mut large = Vec::new();
    let mut checks = PolygonCheck::default();
    for (face, &area) in faces.iter().zip(areas) {
        check()?;
        let valid = match face.len() {
            3 => {
                for i in 0..3 {
                    polygon[i] = points[face[i]];
                }
                canonical_valid(&[polygon[0], polygon[1], polygon[2]], normal, area)
            }
            4 => {
                for i in 0..4 {
                    polygon[i] = points[face[i]];
                }
                canonical_valid(&polygon, normal, area)
            }
            _ => {
                large.clear();
                large.extend(face.iter().map(|&i| points[i]));
                checks.canonical(&large, normal, area, check)?
            }
        };
        if !valid {
            return Ok(false);
        }
    }
    Ok(true)
}

fn newell(points: &[Point], start_last: bool) -> Point {
    let mut normal = [0.; 3];
    let count = points.len();
    for i in 0..count {
        let i = if start_last {
            (i + count - 1) % count
        } else {
            i
        };
        let (a, b) = (points[i], points[(i + 1) % count]);
        for (axis, value) in normal.iter_mut().enumerate() {
            let (j, k) = ((axis + 1) % 3, (axis + 2) % 3);
            *value += (a[j] - b[j]) * (a[k] + b[k]);
        }
    }
    normal
}

pub(crate) fn polygon_normal(points: &[Point]) -> Point {
    let normal = newell(points, true);
    let squared = dot(normal, normal);
    let inverse = if squared > 1e-35 {
        1. / squared.sqrt()
    } else {
        0.
    };
    normal.map(|v| v * inverse)
}

pub(crate) fn mathutils_area(points: &[Point]) -> f64 {
    // geometry_core.area evaluates Python scalar differences/products in f64,
    // constructs an f32 Vector for each term, then accumulates those f32 vectors.
    let mut normal = [0.; 3];
    for i in 0..points.len() {
        let (a, b) = (
            points[i].map(f64::from),
            points[(i + 1) % points.len()].map(f64::from),
        );
        for (axis, value) in normal.iter_mut().enumerate() {
            let (j, k) = ((axis + 1) % 3, (axis + 2) % 3);
            *value += ((a[j] - b[j]) * (a[k] + b[k])) as f32;
        }
    }
    mathutils_dot(normal, normal).sqrt() * 0.5
}

fn mixed_face_valid(points: &[Point], normal: Point) -> bool {
    let area_vector = newell(points, false);
    let area = f64::from(dot(area_vector, area_vector).sqrt() * 0.5);
    if crate::screening::suspect(normal, area, points) {
        let valid = match points {
            [a, b, c] => canonical_valid(&[*a, *b, *c], normal, area),
            [a, b, c, d] => canonical_valid(&[*a, *b, *c, *d], normal, area),
            _ => unreachable!("mixed trial validation only accepts triangles and quads"),
        };
        if !valid {
            return false;
        }
    }
    small_triangles_valid(points, normal, true)
}

fn small_triangles_valid(points: &[Point], normal: Point, alternate: bool) -> bool {
    // mathutils.geometry.normal calls normal_poly_v3, whose Newell sum starts at
    // the closing edge. This differs from the all-quad bulk path's diagonal normal.
    let local = newell(points, true);
    let squared = dot(local, local);
    let inverse = if squared > 1e-35 {
        1. / squared.sqrt()
    } else {
        0.
    };
    let local = local.map(|v| v * inverse);
    let [a, b, c] = [points[0], points[1], points[2]];
    let ac_first = cross(sub(b, a), sub(c, a));
    if points.len() == 3 {
        return mathutils_dot(ac_first, normal) > 0. && mathutils_dot(ac_first, local) > 0.;
    }
    let d = points[3];
    let ac_second = cross(sub(c, a), sub(d, a));
    let bd_first = cross(sub(b, a), sub(d, a));
    let bd_second = cross(sub(c, b), sub(d, b));
    let flip = mathutils_dot(ac_first, cross(sub(d, a), sub(c, a))) > 0.;
    let selected = if flip {
        [bd_first, bd_second]
    } else {
        [ac_first, ac_second]
    };
    if selected
        .iter()
        .any(|&cross| mathutils_dot(cross, normal) <= 0.)
    {
        return false;
    }
    if selected
        .iter()
        .all(|&cross| mathutils_dot(cross, local) > 0.)
    {
        return true;
    }
    alternate
        && ((mathutils_dot(ac_first, local) > 0. && mathutils_dot(ac_second, local) > 0.)
            || (mathutils_dot(bd_second, local) > 0.
                && mathutils_dot(cross(sub(d, b), sub(a, b)), local) > 0.))
}

#[derive(Default)]
pub(crate) struct PolygonCheck {
    offsets: Vec<Point>,
    flat: Vec<[f64; 2]>,
    order: Vec<usize>,
    active: Vec<usize>,
}

fn on_segment(a: [f64; 2], b: [f64; 2], p: [f64; 2]) -> bool {
    orient(a, b, p) == 0.
        && a[0].min(b[0]) <= p[0]
        && p[0] <= a[0].max(b[0])
        && a[1].min(b[1]) <= p[1]
        && p[1] <= a[1].max(b[1])
}

pub(crate) fn crossed(a: [f64; 2], b: [f64; 2], c: [f64; 2], d: [f64; 2]) -> bool {
    (orient(a, b, c) * orient(a, b, d) < 0. && orient(c, d, a) * orient(c, d, b) < 0.)
        || on_segment(a, b, c)
        || on_segment(a, b, d)
        || on_segment(c, d, a)
        || on_segment(c, d, b)
}

/// `PolygonCheck::failure`'s reason for a face squeezed below 2% of its original area.
pub(crate) const SQUEEZED_FACE: &str =
    "The proposed face would have less than 2% of its original area when viewed head-on.";

/// Why `proposed` damages a face of `original_area` along `normal`, as Python Code Only
/// words it (`geometry.polygon_failure`), including the remaining percentage of a
/// squeezed face; `None` when the face is valid.
pub(crate) fn face_damage(
    proposed: &[Point],
    normal: Point,
    original_area: f64,
    check: &dyn Fn() -> Result<(), Error>,
) -> Result<Option<String>, Error> {
    let Some(reason) = PolygonCheck::default().failure(proposed, normal, original_area, check)?
    else {
        return Ok(None);
    };
    if reason != SQUEEZED_FACE {
        return Ok(Some(reason.to_owned()));
    }
    let origin = proposed[0];
    let normal = normal.map(f64::from);
    let area = (0..proposed.len())
        .map(|i| {
            let (a, b) = (
                sub(proposed[i], origin).map(f64::from),
                sub(proposed[(i + 1) % proposed.len()], origin).map(f64::from),
            );
            normal[0] * (a[1] * b[2] - a[2] * b[1])
                + normal[1] * (a[2] * b[0] - a[0] * b[2])
                + normal[2] * (a[0] * b[1] - a[1] * b[0])
        })
        .sum::<f64>()
        / 2.;
    Ok(Some(format!(
        "The proposed face would have {}% of its original area when viewed head-on. The minimum is 2%.",
        general(100. * area / original_area)
    )))
}

/// `value` to three significant digits, as Python's `format(value, '.3g')` writes it.
pub(crate) fn general(value: f64) -> String {
    general_digits(value, 3)
}

/// `value` as Python's `format(value, f'.{digits}g')` writes it.
pub(crate) fn general_digits(value: f64, digits: usize) -> String {
    let digits = digits.max(1);
    if value == 0. || !value.is_finite() {
        return format!("{value}");
    }
    let scientific = format!("{value:.*e}", digits - 1);
    let (mantissa, exponent) = scientific
        .split_once('e')
        .expect("scientific notation has an exponent");
    let exponent: i32 = exponent.parse().expect("an integer exponent");
    let trim = |text: &str| -> String {
        if text.contains('.') {
            text.trim_end_matches('0').trim_end_matches('.').to_owned()
        } else {
            text.to_owned()
        }
    };
    if (-4..digits as i32).contains(&exponent) {
        trim(&format!(
            "{value:.*}",
            (digits as i32 - 1 - exponent) as usize
        ))
    } else {
        let sign = if exponent < 0 { '-' } else { '+' };
        format!("{}e{sign}{:02}", trim(mantissa), exponent.abs())
    }
}

pub(crate) fn canonical_polygon(
    points: &[Point],
    normal: Point,
    area: f64,
    scratch: &mut PolygonCheck,
    check: &dyn Fn() -> Result<(), Error>,
) -> Result<bool, Error> {
    match points {
        [a, b, c] => Ok(canonical_valid(&[*a, *b, *c], normal, area)),
        [a, b, c, d] => Ok(canonical_valid(&[*a, *b, *c, *d], normal, area)),
        _ => scratch.canonical(points, normal, area, check),
    }
}

impl PolygonCheck {
    fn canonical(
        &mut self,
        points: &[Point],
        normal: Point,
        original_area: f64,
        check: &dyn Fn() -> Result<(), Error>,
    ) -> Result<bool, Error> {
        Ok(self
            .failure(points, normal, original_area, check)?
            .is_none())
    }

    pub(crate) fn failure(
        &mut self,
        points: &[Point],
        normal: Point,
        original_area: f64,
        check: &dyn Fn() -> Result<(), Error>,
    ) -> Result<Option<&'static str>, Error> {
        if original_area == 0. || mathutils_dot(normal, normal) == 0. {
            return Ok(Some("The affected patch contains a face with no area."));
        }
        let axis = (0..3)
            .min_by(|&a, &b| normal[a].abs().total_cmp(&normal[b].abs()))
            .unwrap();
        let mut seed = [0.; 3];
        seed[axis] = 1.;
        let u = mathutils_normalized(cross(normal, seed));
        let v = cross(normal, u);
        self.offsets.clear();
        self.flat.clear();
        self.order.clear();
        self.active.clear();
        for (i, &p) in points.iter().enumerate() {
            if i % 256 == 0 {
                check()?;
            }
            let p = sub(p, points[0]);
            self.offsets.push(p);
            self.flat.push([mathutils_dot(p, u), mathutils_dot(p, v)]);
            self.order.push(i);
        }
        let flat = &self.flat;
        let count = points.len();
        self.order.sort_by(|&a, &b| {
            flat[a][0]
                .min(flat[(a + 1) % count][0])
                .total_cmp(&flat[b][0].min(flat[(b + 1) % count][0]))
                .then(a.cmp(&b))
        });
        for (step, &i) in self.order.iter().enumerate() {
            if step % 256 == 0 {
                check()?;
            }
            let (a, b) = (flat[i], flat[(i + 1) % count]);
            if a == b {
                return Ok(Some("The current layout would collapse an edge."));
            }
            self.active
                .retain(|&j| flat[j][0].max(flat[(j + 1) % count][0]) >= a[0].min(b[0]));
            for (pair, &j) in self.active.iter().enumerate() {
                if pair % 256 == 0 {
                    check()?;
                }
                if i.abs_diff(j) == 1 || i.abs_diff(j) == count - 1 {
                    continue;
                }
                let (c, d) = (flat[j], flat[(j + 1) % count]);
                if c[1].max(d[1]) < a[1].min(b[1]) || a[1].max(b[1]) < c[1].min(d[1]) {
                    continue;
                }
                if crossed(a, b, c, d) {
                    return Ok(Some(
                        "Two edges of the same face cross or touch when viewed head-on.",
                    ));
                }
            }
            self.active.push(i);
        }
        let mut area = 0.;
        for i in 0..count {
            if i % 256 == 0 {
                check()?;
            }
            area += mathutils_dot(
                normal,
                cross(self.offsets[i], self.offsets[(i + 1) % count]),
            );
        }
        let area = area / 2.;
        Ok(if area == 0. {
            Some("The current layout would collapse a face.")
        } else if area < 0. {
            Some("The current layout would turn a face inside out.")
        } else if area >= original_area * 0.02 {
            None
        } else {
            Some(SQUEEZED_FACE)
        })
    }

    fn valid(
        &mut self,
        points: &[Point],
        normal: Point,
        check: &dyn Fn() -> Result<(), Error>,
    ) -> Result<bool, Error> {
        let area_vector = newell(points, false);
        let area = f64::from(dot(area_vector, area_vector).sqrt() * 0.5);
        if crate::screening::suspect(normal, area, points)
            && !self.canonical(points, normal, area, check)?
        {
            return Ok(false);
        }
        polygon_triangles_valid(points, normal, check)
    }
}

fn polygon_triangles_valid(
    points: &[Point],
    normal: Point,
    check: &dyn Fn() -> Result<(), Error>,
) -> Result<bool, Error> {
    let local = newell(points, true);
    let squared = dot(local, local);
    let inverse = if squared > 1e-35 {
        1. / squared.sqrt()
    } else {
        0.
    };
    let local = local.map(|v| v * inverse);
    let triangles = crate::tessellation::polygon_checked(points, check)?;
    for (step, [a, b, c]) in triangles.into_iter().enumerate() {
        if step % 256 == 0 {
            check()?;
        }
        let cross = cross(sub(points[b], points[a]), sub(points[c], points[a]));
        if !(mathutils_dot(cross, normal) > 0. && mathutils_dot(cross, local) > 0.) {
            return Ok(false);
        }
    }
    Ok(true)
}

/// Complete coordinate-only candidate validation, retaining canonical arithmetic and
/// Blender-compatible tessellation for triangles, quads and general polygons.
pub(crate) fn trial_checks_owned(
    points: &[Point],
    faces: &[Vec<usize>],
    normal: Point,
    check: &dyn Fn() -> Result<(), Error>,
) -> Result<Option<bool>, Error> {
    check()?;
    if faces.iter().all(|f| f.len() == 4) {
        return quad_checks_owned(points, faces, normal, check).map(|r| r.map(|(valid, _)| valid));
    }
    if points
        .iter()
        .flatten()
        .chain(normal.iter())
        .any(|v| !v.is_finite())
    {
        return Ok(Some(false));
    }
    let mut polygon = [[0.; 3]; 4];
    let mut large = Vec::new();
    let mut checks = PolygonCheck::default();
    for (index, face) in faces.iter().enumerate() {
        if index % 64 == 0 {
            check()?;
        }
        let valid = if face.len() <= 4 {
            for (point, &v) in polygon.iter_mut().zip(face) {
                *point = points[v];
            }
            mixed_face_valid(&polygon[..face.len()], normal)
        } else {
            large.clear();
            large.extend(face.iter().map(|&i| points[i]));
            checks.valid(&large, normal, check)?
        };
        if !valid {
            return Ok(Some(false));
        }
    }
    Ok(Some(true))
}

#[cfg(test)]
#[path = "../../tests/native_quad_validation.rs"]
mod quad_tests;

type FaceCycles = (bool, Option<Vec<Vec<usize>>>);

pub(crate) fn checked_faces_owned(
    points: &[Point],
    mut faces: Vec<Vec<usize>>,
    normal: Option<Point>,
    budget: &Budget,
) -> Result<FaceCycles, Error> {
    budget.check()?;
    for face in &mut faces {
        budget.check()?;
        if !crate::face_checks::valid_indexed(points, face) {
            if face.len() != 4 {
                return Ok((true, None));
            }
            face.rotate_left(1);
            if !crate::face_checks::valid_indexed(points, face) {
                return Ok((true, None));
            }
        }
    }
    if let Some(normal) = normal {
        if normal.iter().any(|v| !v.is_finite()) {
            return Ok((true, None));
        }
        let mut polygon = [[0.; 3]; 4];
        let mut large = Vec::new();
        let mut checks = PolygonCheck::default();
        for face in &mut faces {
            budget.check()?;
            if face.len() > 4 {
                large.clear();
                large.extend(face.iter().map(|&i| points[i]));
                if !checks.canonical(&large, normal, mathutils_area(&large), &|| budget.check())?
                    || !polygon_triangles_valid(&large, normal, &|| budget.check())?
                {
                    return Ok((true, None));
                }
                continue;
            }
            let mut accepted = false;
            for _ in 0..if face.len() == 4 { 2 } else { 1 } {
                for (row, &i) in polygon.iter_mut().zip(face.iter()) {
                    *row = points[i];
                }
                let polygon = &polygon[..face.len()];
                let area = mathutils_area(polygon);
                let valid = match polygon {
                    [a, b, c] => canonical_valid(&[*a, *b, *c], normal, area),
                    [a, b, c, d] => canonical_valid(&[*a, *b, *c, *d], normal, area),
                    _ => unreachable!("checked goal polygons have three or four corners"),
                };
                if valid && small_triangles_valid(polygon, normal, false) {
                    accepted = true;
                    break;
                }
                face.rotate_left(1);
            }
            if !accepted {
                return Ok((true, None));
            }
        }
    }
    Ok((true, Some(faces)))
}

fn face_possible(points: &[Point], face: &[usize], normal: Point) -> bool {
    // General n-gons retain Blender's full polygon/tessellation route.
    if face.len() != 3 && face.len() != 4 {
        return true;
    }
    // Triangles and quads only (checked above): fixed stack rows, no per-face allocation.
    let mut rows: [Point64; 4] = [[0.; 3]; 4];
    for (row, &i) in rows.iter_mut().zip(face) {
        *row = points[i].map(f64::from);
    }
    let p = &rows[..face.len()];
    let n = normal.map(f64::from);
    let norm = dot(n, n).sqrt();
    if norm == 0.0 {
        return true;
    }
    let n = n.map(|v| v / norm);
    let scale = p
        .iter()
        .map(|&v| dot(sub(v, p[0]), sub(v, p[0])))
        .fold(0.0, f64::max);
    let eps = scale * 2e-6;
    if !eps.is_finite() {
        return true;
    }
    let axis = (0..3)
        .min_by(|&a, &b| n[a].abs().total_cmp(&n[b].abs()))
        .unwrap();
    let mut seed = [0.; 3];
    seed[axis] = 1.;
    let u = cross(n, seed);
    let length = dot(u, u).sqrt();
    let u = u.map(|v| v / length);
    let v = cross(n, u);
    let mut flat_rows = [[0.; 2]; 4];
    for (row, &point) in flat_rows.iter_mut().zip(p) {
        *row = [dot(sub(point, p[0]), u), dot(sub(point, p[0]), v)];
    }
    let flat = &flat_rows[..p.len()];
    let mut area_vector = [0.; 3];
    for i in 0..p.len() {
        let a = sub(p[i], p[0]);
        let b = sub(p[(i + 1) % p.len()], p[0]);
        let c = cross(a, b);
        for k in 0..3 {
            area_vector[k] += c[k];
        }
        for j in i + 2..p.len() {
            if i == 0 && j == p.len() - 1 {
                continue;
            }
            let (a, b, c, d) = (
                flat[i],
                flat[(i + 1) % p.len()],
                flat[j],
                flat[(j + 1) % p.len()],
            );
            let opposite = |x: f64, y: f64| (x > eps && y < -eps) || (x < -eps && y > eps);
            if opposite(orient(a, b, c), orient(a, b, d))
                && opposite(orient(c, d, a), orient(c, d, b))
            {
                return false;
            }
        }
    }
    let projected = dot(n, area_vector) * norm;
    let area = dot(area_vector, area_vector).sqrt();
    if projected < area * 0.02 - eps * norm {
        return false;
    }
    let triangle = |a: usize, b: usize, c: usize| dot(cross(sub(p[b], p[a]), sub(p[c], p[a])), n);
    if p.len() == 3 {
        return triangle(0, 1, 2) >= -eps;
    }
    // Blender's quad diagonal switch; near the switch defer to Blender instead of
    // letting a small arithmetic difference discard a potentially usable candidate.
    let ca = cross(sub(p[1], p[0]), sub(p[2], p[0]));
    let cb = cross(sub(p[3], p[0]), sub(p[2], p[0]));
    let switch = dot(ca, cb);
    if switch.abs() <= scale * scale * 2e-6 {
        return true;
    }
    let triangles = if switch > 0.0 {
        [(0, 1, 3), (1, 2, 3)]
    } else {
        [(0, 1, 2), (0, 2, 3)]
    };
    triangles
        .into_iter()
        .all(|(a, b, c)| triangle(a, b, c) >= -eps)
}
pub(crate) fn possible(
    points: &[Point],
    faces: &[Vec<usize>],
    normal: Point,
    check: &(dyn Fn() -> Result<(), Error> + Sync),
    parallel: bool,
) -> Result<bool, Error> {
    check()?;
    if points
        .iter()
        .flatten()
        .chain(normal.iter())
        .any(|v| !v.is_finite())
    {
        return Ok(false);
    }
    let chunk = |faces: &[Vec<usize>]| -> Result<bool, Error> {
        check()?;
        Ok(faces.iter().all(|face| face_possible(points, face, normal)))
    };
    if parallel && faces.len() >= 512 {
        // Stop every chunk at the first invalid face or failure. When both occur near an
        // expiring deadline, whichever chunk stops first decides, as scheduling allows.
        enum Stop {
            Invalid,
            Failed(Error),
        }
        let stopped = faces
            .par_chunks(64)
            .try_for_each(|faces| match chunk(faces) {
                Ok(true) => Ok(()),
                Ok(false) => Err(Stop::Invalid),
                Err(error) => Err(Stop::Failed(error)),
            });
        match stopped {
            Ok(()) => Ok(true),
            Err(Stop::Invalid) => Ok(false),
            Err(Stop::Failed(error)) => Err(error),
        }
    } else {
        for faces in faces.chunks(64) {
            if !chunk(faces)? {
                return Ok(false);
            }
        }
        Ok(true)
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn general_matches_python_three_digit_format() {
        for (value, text) in [
            (1.23456, "1.23"),
            (1.5, "1.5"),
            (0.0123456, "0.0123"),
            (0.000123, "0.000123"),
            (0.0000123, "1.23e-05"),
            (99.96, "100"),
            (1234., "1.23e+03"),
            (-0.5, "-0.5"),
            (0., "0"),
        ] {
            assert_eq!(general(value), text, "{value}");
        }
        for (value, digits, text) in [
            (0.012345678, 4, "0.01235"),
            (12345.6, 4, "1.235e+04"),
            (1234.4, 4, "1234"),
            (2.5, 2, "2.5"),
            (99.6, 2, "1e+02"),
            (0.25, 2, "0.25"),
        ] {
            assert_eq!(general_digits(value, digits), text, "{value} {digits}");
        }
    }
    #[test]
    fn valid_crossed_reversed_and_borderline() {
        let square = [[0., 0., 0.], [1., 0., 0.], [1., 1., 0.], [0., 1., 0.]];
        assert!(face_possible(&square, &[0, 1, 2, 3], [0., 0., 1.]));
        assert!(!face_possible(&square, &[0, 2, 1, 3], [0., 0., 1.]));
        assert!(!face_possible(&square, &[3, 2, 1, 0], [0., 0., 1.]));
        let thin = [[0., 0., 0.], [1., 0., 0.], [1., 1e-9, 0.], [0., 1e-9, 0.]];
        assert!(face_possible(&thin, &[0, 1, 2, 3], [0., 0., 1.]));
        assert_eq!(
            possible(
                &square,
                &[vec![0, 1, 2, 3]],
                [0., 0., 1.],
                &|| Err(Error::Timeout),
                false
            ),
            Err(Error::Timeout)
        );
    }
}
