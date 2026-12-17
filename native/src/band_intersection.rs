// SPDX-License-Identifier: CC0-1.0
//! Sweep tessellated band faces for nonlocal intersections before publication.
use crate::{
    Point,
    budget::Budget,
    errors::Error,
    vector::{cross, dot, sub},
};
type Triangle = [[f64; 3]; 3];
pub(crate) type Contact = [f64; 2];

/// Length of a transverse crossing and area of coplanar overlap.
fn contact(a: Triangle, b: Triangle) -> Contact {
    let origin = a[0];
    let a = a.map(|p| sub(p, origin));
    let b = b.map(|p| sub(p, origin));
    let normal = |t: Triangle| cross(sub(t[1], t[0]), sub(t[2], t[0]));
    let (na, nb) = (normal(a), normal(b));
    let axis = cross(na, nb);
    let length = dot(axis, axis).sqrt();
    let interpolate = |p: [f64; 3], q: [f64; 3], d: f64, e: f64| {
        let t = d / (d - e);
        std::array::from_fn(|k| p[k] + t * (q[k] - p[k]))
    };
    if length > 1e-12 * (dot(na, na) * dot(nb, nb)).sqrt() {
        let unit = axis.map(|v| v / length);
        let span = |t: Triangle, other: Triangle, n| {
            let distances = t.map(|p| dot(sub(p, other[0]), n));
            let (mut lo, mut hi) = (f64::INFINITY, f64::NEG_INFINITY);
            let mut add = |p| {
                let v = dot(p, unit);
                lo = lo.min(v);
                hi = hi.max(v);
            };
            for i in 0..3 {
                let j = (i + 1) % 3;
                let (d, e) = (distances[i], distances[j]);
                if d == 0. {
                    add(t[i]);
                } else if d * e < 0. {
                    add(interpolate(t[i], t[j], d, e));
                }
            }
            (lo, hi)
        };
        let (lo, hi) = span(a, b, nb);
        let (other_lo, other_hi) = span(b, a, na);
        return [(hi.min(other_hi) - lo.max(other_lo)).max(0.), 0.];
    }
    // Clip the coplanar triangle by the edge half-planes of the other triangle.
    let mut polygon = b.to_vec();
    for i in 0..3 {
        let p = a[i];
        let side = cross(na, sub(a[(i + 1) % 3], p));
        let mut clipped = Vec::with_capacity(polygon.len() + 1);
        for (&u, &v) in polygon.iter().zip(polygon.iter().cycle().skip(1)) {
            let (d, e) = (dot(sub(u, p), side), dot(sub(v, p), side));
            if d >= 0. {
                clipped.push(u);
            }
            if d * e < 0. {
                clipped.push(interpolate(u, v, d, e));
            }
        }
        polygon = clipped;
    }
    let area = polygon
        .windows(2)
        .skip(1)
        .map(|edge| {
            let n = cross(sub(edge[0], polygon[0]), sub(edge[1], polygon[0]));
            dot(n, n).sqrt() * 0.5
        })
        .sum();
    [0., area]
}
fn intersects(a: Triangle, b: Triangle) -> bool {
    let edges = |t: Triangle| [sub(t[1], t[0]), sub(t[2], t[1]), sub(t[0], t[2])];
    let (ea, eb) = (edges(a), edges(b));
    let (na, nb) = (cross(ea[0], ea[1]), cross(eb[0], eb[1]));
    let separated = |axis| {
        let bounds = |tri: Triangle| {
            let values = tri.map(|p| dot(sub(p, a[0]), axis));
            (
                values.into_iter().fold(f64::INFINITY, f64::min),
                values.into_iter().fold(f64::NEG_INFINITY, f64::max),
            )
        };
        let (la, ha) = bounds(a);
        let (lb, hb) = bounds(b);
        ha < lb || hb < la
    };
    !separated(na)
        && !separated(nb)
        && !ea
            .iter()
            .any(|&e| separated(cross(e, na)) || eb.iter().any(|&f| separated(cross(e, f))))
        && !eb.iter().any(|&e| separated(cross(e, nb)))
}
pub(crate) fn valid(
    points: &[Point],
    faces: &[Vec<usize>],
    budget: &Budget,
) -> Result<bool, Error> {
    visit(points, faces, budget, |_, _| true, |_, _| false)
}

/// Return false when the visitor stops the sweep at a crossing.
pub(crate) fn visit(
    points: &[Point],
    faces: &[Vec<usize>],
    budget: &Budget,
    eligible: impl Fn(usize, usize) -> bool,
    mut crossing: impl FnMut(usize, usize) -> bool,
) -> Result<bool, Error> {
    visit_triangles(points, faces, budget, eligible, |a, b, _, _| crossing(a, b))
}

pub(crate) fn visit_contacts(
    points: &[Point],
    faces: &[Vec<usize>],
    budget: &Budget,
    eligible: impl Fn(usize, usize) -> bool,
    mut crossing: impl FnMut(usize, usize, Contact),
) -> Result<(), Error> {
    visit_triangles(points, faces, budget, eligible, |a, b, tri, other| {
        crossing(a, b, contact(tri, other));
        true
    })
    .map(|_| ())
}

fn visit_triangles(
    points: &[Point],
    faces: &[Vec<usize>],
    budget: &Budget,
    eligible: impl Fn(usize, usize) -> bool,
    mut crossing: impl FnMut(usize, usize, Triangle, Triangle) -> bool,
) -> Result<bool, Error> {
    let mut triangles = Vec::new();
    for (index, face) in faces.iter().enumerate() {
        budget.check()?;
        let polygon: Vec<_> = face.iter().map(|&i| points[i]).collect();
        for tri in crate::tessellation::polygon_checked(&polygon, &|| budget.check())? {
            let ids = tri.map(|i| face[i]);
            let p = ids.map(|i| points[i].map(f64::from));
            let lo = std::array::from_fn::<_, 3, _>(|i| {
                p.iter().map(|v| v[i]).fold(f64::INFINITY, f64::min)
            });
            let hi = std::array::from_fn::<_, 3, _>(|i| {
                p.iter().map(|v| v[i]).fold(f64::NEG_INFINITY, f64::max)
            });
            triangles.push((lo, hi, index, ids, p));
        }
    }
    let axis = (0..3)
        .max_by(|&i, &j| {
            let span = |k: usize| {
                triangles
                    .iter()
                    .map(|r| r.1[k])
                    .fold(f64::NEG_INFINITY, f64::max)
                    - triangles
                        .iter()
                        .map(|r| r.0[k])
                        .fold(f64::INFINITY, f64::min)
            };
            span(i).total_cmp(&span(j))
        })
        .unwrap();
    triangles.sort_by(|a, b| a.0[axis].total_cmp(&b.0[axis]));
    for (i, (lo, hi, face, ids, a)) in triangles.iter().enumerate() {
        budget.check()?;
        for (offset, (blo, bhi, other, bids, b)) in triangles[i + 1..].iter().enumerate() {
            if offset % 64 == 63 {
                budget.check()?;
            }
            if blo[axis] > hi[axis] {
                break;
            }
            if face == other
                || !eligible(*face, *other)
                || (0..3).any(|k| lo[k] > bhi[k] || blo[k] > hi[k])
            {
                continue;
            }
            let shrink = |t: Triangle| {
                t.map(|p| {
                    std::array::from_fn(|j| {
                        p[j] + 1e-7 * ((t[0][j] + t[1][j] + t[2][j]) / 3. - p[j])
                    })
                })
            };
            let shared = ids.iter().any(|v| bids.contains(v));
            let (a, b) = if shared {
                (shrink(*a), shrink(*b))
            } else {
                (*a, *b)
            };
            if intersects(a, b) && !crossing(*face, *other, a, b) {
                return Ok(false);
            }
        }
    }
    Ok(true)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Triangles sharing a corner touch there; one that passes through the other beyond
    /// that corner crosses it.
    #[test]
    fn shared_corner_contact() {
        let points = [
            [0., 0., 0.],
            [2., 0., 0.],
            [0., 2., 0.],
            [1., 0.5, -1.],
            [1., 0.5, 1.],
        ];
        let budget = Budget::start(None);
        assert!(valid(&points, &[vec![0, 1, 2], vec![0, 1, 4]], &budget).unwrap());
        assert!(!valid(&points, &[vec![0, 1, 2], vec![0, 3, 4]], &budget).unwrap());
    }
}
