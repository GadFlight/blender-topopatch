// SPDX-License-Identifier: CC0-1.0
//! Sweep tessellated band faces for nonlocal intersections before publication.
use crate::{
    Point,
    budget::Budget,
    errors::Error,
    vector::{cross, dot, sub},
};
type Triangle = [[f64; 3]; 3];
/// How much two triangles meet: the length of a transverse crossing and the area of a
/// coplanar overlap.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Contact {
    pub crossing: f64,
    pub overlap: f64,
}
impl std::ops::AddAssign for Contact {
    fn add_assign(&mut self, other: Self) {
        self.crossing += other.crossing;
        self.overlap += other.overlap;
    }
}

/// A tessellated face triangle with its bounds, face and corner rows, for the sweep.
struct Swept {
    lo: [f64; 3],
    hi: [f64; 3],
    face: usize,
    ids: [usize; 3],
    corners: Triangle,
}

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
        return Contact {
            crossing: (hi.min(other_hi) - lo.max(other_lo)).max(0.),
            overlap: 0.,
        };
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
    Contact {
        crossing: 0.,
        overlap: area,
    }
}
/// The corner opposite the longest edge of a triangle no thicker than the rounding of its
/// stored coordinates.
fn flat_corner(t: Triangle) -> Option<usize> {
    let edges: [f64; 3] = std::array::from_fn(|i| {
        let edge = sub(t[(i + 2) % 3], t[(i + 1) % 3]);
        dot(edge, edge)
    });
    let normal = cross(sub(t[1], t[0]), sub(t[2], t[0]));
    let corner = (0..3).max_by(|&i, &j| edges[i].total_cmp(&edges[j]))?;
    let reach = t.iter().flatten().fold(0f64, |a, &b| a.max(b.abs()));
    let rounding = 4. * f64::from(f32::EPSILON) * reach;
    (dot(normal, normal) <= edges[corner] * rounding * rounding).then_some(corner)
}
/// Split a face through a corner that lies on a straight run of edges. The usual diagonal can
/// leave a flat triangle there. Which way that one folds is rounding, and the triangle beside it
/// then meets the next face's corner halfway along an edge, so either would count as crossing.
fn resplit(polygon: &[Point], triangles: &mut [[usize; 3]]) {
    for i in 0..triangles.len() {
        let row = triangles[i];
        let Some(k) = flat_corner(row.map(|v| polygon[v].map(f64::from))) else {
            continue;
        };
        let (corner, a, b) = (row[k], row[(k + 1) % 3], row[(k + 2) % 3]);
        let beside = triangles
            .iter()
            .position(|t| t.contains(&a) && t.contains(&b) && !t.contains(&corner));
        if let Some(j) = beside
            && let Some(&far) = triangles[j].iter().find(|&&v| v != a && v != b)
        {
            triangles[i] = [corner, a, far];
            triangles[j] = [corner, far, b];
        }
    }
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
pub fn valid(points: &[Point], faces: &[Vec<usize>], budget: &Budget) -> Result<bool, Error> {
    visit(points, faces, budget, &|_, _| true, &mut |_, _| false)
}

/// Return false when the visitor stops the sweep at a crossing.
pub fn visit(
    points: &[Point],
    faces: &[Vec<usize>],
    budget: &Budget,
    eligible: &dyn Fn(usize, usize) -> bool,
    crossing: &mut dyn FnMut(usize, usize) -> bool,
) -> Result<bool, Error> {
    visit_triangles(points, faces, budget, eligible, &mut |a, b, _, _| {
        crossing(a, b)
    })
}

pub fn visit_contacts(
    points: &[Point],
    faces: &[Vec<usize>],
    budget: &Budget,
    eligible: &dyn Fn(usize, usize) -> bool,
    crossing: &mut dyn FnMut(usize, usize, Contact),
) -> Result<(), Error> {
    visit_triangles(points, faces, budget, eligible, &mut |a, b, tri, other| {
        crossing(a, b, contact(tri, other));
        true
    })
    .map(|_| ())
}

fn visit_triangles(
    points: &[Point],
    faces: &[Vec<usize>],
    budget: &Budget,
    eligible: &dyn Fn(usize, usize) -> bool,
    crossing: &mut dyn FnMut(usize, usize, Triangle, Triangle) -> bool,
) -> Result<bool, Error> {
    let mut triangles = Vec::new();
    for (index, face) in faces.iter().enumerate() {
        budget.check()?;
        let polygon: Vec<_> = face.iter().map(|&i| points[i]).collect();
        let mut split = crate::tessellation::polygon_checked(&polygon, &|| budget.check())?;
        resplit(&polygon, &mut split);
        for tri in split {
            let ids = tri.map(|i| face[i]);
            let p = ids.map(|i| points[i].map(f64::from));
            let lo = std::array::from_fn::<_, 3, _>(|i| {
                p.iter().map(|v| v[i]).fold(f64::INFINITY, f64::min)
            });
            let hi = std::array::from_fn::<_, 3, _>(|i| {
                p.iter().map(|v| v[i]).fold(f64::NEG_INFINITY, f64::max)
            });
            triangles.push(Swept {
                lo,
                hi,
                face: index,
                ids,
                corners: p,
            });
        }
    }
    let axis = (0..3)
        .max_by(|&i, &j| {
            let span = |k: usize| {
                triangles
                    .iter()
                    .map(|r| r.hi[k])
                    .fold(f64::NEG_INFINITY, f64::max)
                    - triangles
                        .iter()
                        .map(|r| r.lo[k])
                        .fold(f64::INFINITY, f64::min)
            };
            span(i).total_cmp(&span(j))
        })
        .unwrap();
    triangles.sort_by(|a, b| a.lo[axis].total_cmp(&b.lo[axis]));
    for (
        i,
        Swept {
            lo,
            hi,
            face,
            ids,
            corners: a,
        },
    ) in triangles.iter().enumerate()
    {
        budget.check()?;
        for (
            offset,
            Swept {
                lo: blo,
                hi: bhi,
                face: other,
                ids: bids,
                corners: b,
            },
        ) in triangles[i + 1..].iter().enumerate()
        {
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
