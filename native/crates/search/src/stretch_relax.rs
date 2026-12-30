// SPDX-License-Identifier: CC0-1.0
//! Fixed-rim smoothing that minimizes the fill's total stretch on an immutable surface.
//!
//! The total is every face's area times its squared stretch, summed over face corners. A corner
//! with arms `u` and `v` spans `open = u × v · n`, and its stretch is
//! `(|u|² + |v|² − 2 cos θ u·v) / (2 sin θ open)`, where `θ` is the corner of a regular face with
//! as many sides: 1 in a square, larger for uneven arms and for sharp or flat corners. The total
//! grows without bound as a corner closes, so a step that lowers it cannot turn a face over or
//! shrink an edge to nothing. All vertices are solved for together.
use crate::{
    Point,
    budget::Budget,
    errors::Error,
    physical_relax::{Refusal, Start, normal, settled, surface},
    vector::{cross, dot},
    work_queue::Expanded,
};
use rayon::prelude::*;
use std::collections::BTreeSet;
use std::f64::consts::PI;

type Vector = [f64; 3];

const ROUNDS: usize = 40;
/// A round that lowers the total by less than this share of it is the last.
const SETTLED: f64 = 1e-5;
/// The solve for a step ends at this share of its first squared residual, or after `SOLVES`.
const RESIDUAL: f64 = 1e-4;
const SOLVES: usize = 200;
/// How often a step is shortened. Vertices that still block it after `STUBBORN` sit it out.
const ATTEMPTS: usize = 14;
const STUBBORN: usize = 10;

/// One corner of a face that has a vertex to move.
struct Corner {
    at: usize,
    next: usize,
    previous: usize,
    face: usize,
    /// Scales the corner so that a regular face's corners add up to its area.
    weight: f64,
    twice_cosine: f64,
}

/// The corner's arms, the area they span and the squared length that area is judged by.
struct Shape {
    u: Vector,
    v: Vector,
    open: f64,
    size: f64,
}

/// The total around the current points, to second order without the curvature that could make
/// it concave.
struct Model {
    total: f64,
    gradient: Vec<Vector>,
    bends: Vec<Bend>,
    diagonal: Vec<f64>,
}

/// One corner's part of the second-order term.
struct Bend {
    along: f64,
    across: f64,
    u: Vector,
    v: Vector,
}

fn add(a: Vector, b: Vector, scale: f64) -> Vector {
    std::array::from_fn(|k| a[k] + scale * b[k])
}

fn unit(a: Vector) -> Vector {
    let length = dot(a, a).sqrt().max(1e-300);
    a.map(|x| x / length)
}

fn corners(faces: &[Vec<usize>], blocked: &[bool]) -> Vec<Corner> {
    let mut found = Vec::new();
    for (index, face) in faces.iter().enumerate() {
        let sides = face.len() as f64;
        let angle = PI * (1. - 2. / sides);
        let areas = 4. * angle.sin() * (PI / sides).tan();
        for i in 0..face.len() {
            let (at, next) = (face[i], face[(i + 1) % face.len()]);
            let previous = face[(i + face.len() - 1) % face.len()];
            if !(blocked[at] && blocked[next] && blocked[previous]) {
                found.push(Corner {
                    at,
                    next,
                    previous,
                    face: index,
                    weight: 1. / (4. * angle.sin().powi(2) * areas),
                    twice_cosine: 2. * angle.cos(),
                });
            }
        }
    }
    found
}

fn shape(points: &[Point], corner: &Corner, normals: &[Vector]) -> Shape {
    let at = points[corner.at].map(f64::from);
    let u = add(points[corner.next].map(f64::from), at, -1.);
    let v = add(points[corner.previous].map(f64::from), at, -1.);
    Shape {
        u,
        v,
        open: dot(cross(u, v), normals[corner.face]),
        size: dot(u, u) + dot(v, v) - corner.twice_cosine * dot(u, v),
    }
}

/// The area a corner is charged for. One that starts closed has `slack`, which keeps its charge
/// finite and pushes it open; every other corner is charged for its own area.
fn charged(open: f64, slack: f64) -> f64 {
    if slack > 0. {
        (open + (open * open + slack * slack).sqrt()) / 2.
    } else {
        open
    }
}

fn model(
    corners: &[Corner],
    shapes: &[Shape],
    slacks: &[f64],
    normals: &[Vector],
    count: usize,
) -> Model {
    let mut result = Model {
        total: 0.,
        gradient: vec![[0.; 3]; count],
        bends: Vec::with_capacity(corners.len()),
        diagonal: vec![0.; count],
    };
    for ((corner, shape), &slack) in corners.iter().zip(shapes).zip(slacks) {
        let Shape { u, v, open, size } = *shape;
        let n = normals[corner.face];
        let area = charged(open, slack);
        let follows = if slack > 0. {
            (1. + open / (open * open + slack * slack).sqrt()) / 2.
        } else {
            1.
        };
        let ratio = size / area;
        result.total += corner.weight * size * ratio;
        let along = 2. * corner.weight * ratio;
        let across = 2. * corner.weight / area;
        let grown = [
            add(u.map(|x| 2. * x), v, -corner.twice_cosine),
            add(v.map(|x| 2. * x), u, -corner.twice_cosine),
        ];
        let opened = [cross(v, n), cross(n, u)].map(|d| d.map(|x| x * follows));
        let pull: [Vector; 2] = std::array::from_fn(|i| {
            add(
                grown[i].map(|x| along * x),
                opened[i],
                -corner.weight * ratio * ratio,
            )
        });
        let [bu, bv]: [Vector; 2] = std::array::from_fn(|i| add(grown[i], opened[i], -ratio));
        for (v, d, scale) in [
            (corner.next, pull[0], 1.),
            (corner.previous, pull[1], 1.),
            (corner.at, add(pull[0], pull[1], 1.), -1.),
        ] {
            result.gradient[v] = add(result.gradient[v], d, scale);
        }
        let both = add(bu, bv, 1.);
        result.diagonal[corner.next] += 2. * along + across * dot(bu, bu) / 2.;
        result.diagonal[corner.previous] += 2. * along + across * dot(bv, bv) / 2.;
        result.diagonal[corner.at] +=
            along * (4. - 2. * corner.twice_cosine) + across * dot(both, both) / 2.;
        result.bends.push(Bend {
            along,
            across,
            u: bu,
            v: bv,
        });
    }
    result
}

/// The step to the model's lowest point, by conjugate gradients. `tangent` keeps moves on the
/// surface and fixed vertices in place.
fn step(
    corners: &[Corner],
    model: &Model,
    tangent: &dyn Fn(&mut [Vector]),
    budget: &Budget,
) -> Result<Vec<Vector>, Error> {
    let count = model.gradient.len();
    let scale: Vec<f64> = model.diagonal.iter().map(|d| 1. / d.max(1e-300)).collect();
    let mut step = vec![[0.; 3]; count];
    let mut left: Vec<Vector> = model.gradient.iter().map(|g| g.map(|x| -x)).collect();
    tangent(&mut left);
    let mut toward: Vec<Vector> = left
        .iter()
        .zip(&scale)
        .map(|(r, s)| r.map(|x| x * s))
        .collect();
    let total =
        |a: &[Vector], b: &[Vector]| -> f64 { a.iter().zip(b).map(|(&a, &b)| dot(a, b)).sum() };
    let mut size = total(&left, &toward);
    let first = size;
    let mut bent = vec![[0.; 3]; count];
    for _ in 0..SOLVES {
        if size <= RESIDUAL * first {
            break;
        }
        budget.check()?;
        bent.fill([0.; 3]);
        for (corner, bend) in corners.iter().zip(&model.bends) {
            let at = toward[corner.at];
            let u = add(toward[corner.next], at, -1.);
            let v = add(toward[corner.previous], at, -1.);
            let shared = bend.across * (dot(bend.u, u) + dot(bend.v, v));
            let du: Vector = std::array::from_fn(|k| {
                bend.along * (2. * u[k] - corner.twice_cosine * v[k]) + shared * bend.u[k]
            });
            let dv: Vector = std::array::from_fn(|k| {
                bend.along * (2. * v[k] - corner.twice_cosine * u[k]) + shared * bend.v[k]
            });
            bent[corner.next] = add(bent[corner.next], du, 1.);
            bent[corner.previous] = add(bent[corner.previous], dv, 1.);
            bent[corner.at] = add(bent[corner.at], add(du, dv, 1.), -1.);
        }
        tangent(&mut bent);
        let curve = total(&toward, &bent);
        if curve <= 0. {
            break;
        }
        let length = size / curve;
        for i in 0..count {
            step[i] = add(step[i], toward[i], length);
            left[i] = add(left[i], bent[i], -length);
        }
        let next: f64 = left.iter().zip(&scale).map(|(&r, s)| dot(r, r) * s).sum();
        for i in 0..count {
            toward[i] = add(left[i].map(|x| x * scale[i]), toward[i], next / size);
        }
        size = next;
    }
    Ok(step)
}

/// The same contract as `physical_relax::smooth_mapped`.
#[allow(clippy::too_many_arguments)]
pub fn smooth_mapped(
    candidate: &Expanded,
    masks: &[u8],
    maps: &[Vec<usize>],
    spatial_tolerance: Option<f64>,
    fixed: &[usize],
    budget: &Budget,
    guide: Option<&crate::surface_projector::TriangleDistance>,
) -> Result<Result<Expanded, Refusal>, Error> {
    let start = match Start::new(candidate, maps, fixed, budget)? {
        Ok(start) => start,
        Err(refusal) => return Ok(Err(refusal)),
    };
    let (source, faces, blocked) = (start.source, start.faces, &start.blocked);
    let owned = if guide.is_none() {
        surface(source, faces, budget)?
    } else {
        None
    };
    let Some(surface) = guide.or(owned.as_ref()) else {
        return Ok(Err(Refusal::NoSurface));
    };
    let corners = corners(faces, blocked);
    let moving: Vec<usize> = (0..source.len()).filter(|&v| !blocked[v]).collect();
    let mut points = source.clone();
    let mut earlier: Vec<Vec<Point>> = Vec::new();
    for round in 0..ROUNDS {
        if corners.is_empty() {
            break;
        }
        budget.check()?;
        let normals: Vec<Vector> = faces.iter().map(|face| normal(&points, face)).collect();
        let mut outward = vec![[0.; 3]; points.len()];
        for (face, &n) in faces.iter().zip(&normals) {
            for &v in face {
                outward[v] = add(outward[v], n, 1.);
            }
        }
        let outward: Vec<Vector> = outward.into_iter().map(unit).collect();
        let normals: Vec<Vector> = normals.into_iter().map(unit).collect();
        let shapes: Vec<Shape> = corners
            .iter()
            .map(|c| shape(&points, c, &normals))
            .collect();
        let typical = shapes.iter().map(|s| s.open.abs()).sum::<f64>() / shapes.len() as f64;
        let slacks: Vec<f64> = shapes
            .iter()
            .map(|s| {
                if s.open > 0. {
                    0.
                } else {
                    1e-3 * typical - s.open
                }
            })
            .collect();
        let model = model(&corners, &shapes, &slacks, &normals, points.len());
        let tangent = |moves: &mut [Vector]| {
            for ((d, &n), &blocked) in moves.iter_mut().zip(&outward).zip(blocked) {
                *d = if blocked {
                    [0.; 3]
                } else {
                    add(*d, n, -dot(*d, n))
                };
            }
        };
        let step = step(&corners, &model, &tangent, budget)?;
        let mut shares = vec![1.; points.len()];
        let mut lowered = None;
        for attempt in 0..ATTEMPTS {
            budget.check()?;
            let project = |&v: &usize| {
                if shares[v] == 0. {
                    return Ok(points[v]);
                }
                let query = add(points[v].map(f64::from), step[v], shares[v]);
                surface.project_step(query.map(|x| x as f32), budget)
            };
            let projected = if moving.len() < 1024 || rayon::current_num_threads() == 1 {
                moving
                    .iter()
                    .map(project)
                    .collect::<Result<Vec<_>, Error>>()?
            } else {
                moving
                    .par_iter()
                    .with_min_len(256)
                    .map(project)
                    .collect::<Result<Vec<_>, Error>>()?
            };
            let mut proposed = points.clone();
            for (&v, point) in moving.iter().zip(projected) {
                proposed[v] = point;
            }
            crate::physical_relax::pair_mirrors(&mut proposed, masks, maps, &moving);
            // Vertices move together, often past several faces, so slowing only those around a
            // closed corner would leave the others to run into them.
            let mut held = BTreeSet::new();
            let mut total = 0.;
            for (corner, &slack) in corners.iter().zip(&slacks) {
                let shape = shape(&proposed, corner, &normals);
                if slack == 0. && shape.open <= 0. {
                    held.extend([corner.at, corner.next, corner.previous]);
                } else {
                    total += corner.weight * shape.size * shape.size / charged(shape.open, slack);
                }
            }
            if !held.is_empty() && attempt < STUBBORN {
                shares.iter_mut().for_each(|share| *share *= 0.5);
                continue;
            }
            // The total does not see folds or invalid faces: slow only what makes them.
            for (index, face) in faces.iter().enumerate() {
                if face.iter().any(|&v| proposed[v] != points[v])
                    && (!crate::face_checks::valid_indexed(&proposed, face)
                        || start.folds(&points, &proposed, index))
                {
                    held.extend(face.iter().copied());
                }
            }
            if held.is_empty() {
                if total < model.total {
                    lowered = Some((proposed, total));
                    break;
                }
                shares.iter_mut().for_each(|share| *share *= 0.5);
                continue;
            }
            for map in maps {
                held.extend(held.iter().map(|&v| map[v]).collect::<Vec<_>>());
            }
            for v in held {
                shares[v] = if attempt < STUBBORN {
                    shares[v] * 0.5
                } else {
                    0.
                };
            }
        }
        let Some((proposed, total)) = lowered else {
            break;
        };
        if let Some(tolerance) = spatial_tolerance
            && !masks.is_empty()
            && !crate::reflection::same_spatial_maps(&proposed, masks, maps, tolerance, budget)?
        {
            break;
        }
        // Keep actual surface fits for rollback, as averaging does.
        let previous = std::mem::replace(&mut points, proposed);
        if matches!(round, 1 | 4) {
            earlier.push(previous);
        }
        if model.total - total < SETTLED * model.total {
            break;
        }
    }
    settled(candidate, points, &earlier, budget)
}
