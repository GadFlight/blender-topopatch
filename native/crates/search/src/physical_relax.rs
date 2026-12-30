// SPDX-License-Identifier: CC0-1.0
//! Local completed-surface smoothing, with an immutable nearest-surface constraint.
use crate::{Point, budget::Budget, errors::Error, work_queue::Expanded};
use rayon::prelude::*;
use std::collections::{BTreeSet, HashMap};

#[derive(Debug)]
pub enum Refusal {
    NoMirrorMatch,
    InvalidFace(usize),
    NoSurface,
    Intersection([usize; 2]),
}

/// Every source face on its published diagonal, the surface that fits are measured against.
/// Skipping a folded face would leave a hole that pulls the fill away from that surface.
pub fn surface(
    points: &[Point],
    faces: &[Vec<usize>],
    budget: &Budget,
) -> Result<Option<crate::surface_projector::TriangleDistance>, Error> {
    let mut triangles = Vec::new();
    for face in faces {
        budget.check()?;
        let polygon: Vec<_> = face.iter().map(|&i| points[i]).collect();
        triangles.extend(
            crate::tessellation::polygon_checked(&polygon, &|| budget.check())?
                .into_iter()
                .map(|tri| tri.map(|i| polygon[i])),
        );
    }
    if triangles.is_empty() {
        return Ok(None);
    }
    crate::surface_projector::TriangleDistance::new(triangles, budget).map(Some)
}

pub use crate::region_context::untangle::normal;

/// Corners sharper or flatter than this many degrees are opened after averaging.
const OPEN: f64 = 25.;
/// Corners past this many degrees may not get worse.
const WORST: f64 = 5.;
/// The share of a vertex's previous move that its next averaging step carries on, unless it
/// overshot. Averaging
/// alone needs rounds in proportion to the square of the rings between two fixed curves.
const CARRY: f64 = 0.8;
/// How far an averaging step goes toward the average of the neighbors.
const STEP: f64 = 0.5;

/// How close one corner is to straight or pinched, and what its vertex allows.
struct Corner {
    /// The squared cosine, which detects both even on equal-length edges.
    pinch: f64,
    bound: f64,
    sharp: bool,
}

/// Every corner of a face. `even` is each vertex's angle divided evenly among its faces: a
/// vertex where many faces meet cannot give them all open corners.
fn corners(points: &[Point], face: &[usize], even: &[f64]) -> impl Iterator<Item = Corner> {
    let n = (face.len() == 4).then(|| normal(points, face));
    (0..face.len()).map(move |i| {
        let p = points[face[i]];
        let a = points[face[(i + face.len() - 1) % face.len()]];
        let b = points[face[(i + 1) % face.len()]];
        let (mut dot, mut aa, mut bb) = (0., 0., 0.);
        for k in 0..3 {
            let u = f64::from(a[k]) - f64::from(p[k]);
            let v = f64::from(b[k]) - f64::from(p[k]);
            dot += u * v;
            aa += u * u;
            bb += v * v;
        }
        let scale = (aa * bb).max(f64::MIN_POSITIVE);
        // Past 180 degrees, the squared cosine alone starts improving again.
        let reflex = n.is_some_and(|n| {
            let u: [f64; 3] = std::array::from_fn(|k| f64::from(p[k]) - f64::from(a[k]));
            let v: [f64; 3] = std::array::from_fn(|k| f64::from(b[k]) - f64::from(p[k]));
            (0..3)
                .map(|k| {
                    let (i, j) = ((k + 1) % 3, (k + 2) % 3);
                    (u[i] * v[j] - u[j] * v[i]) * n[k]
                })
                .sum::<f64>()
                < 0.
        });
        let worst = if dot > 0. {
            WORST.to_radians().min(0.1 * even[face[i]])
        } else {
            WORST.to_radians()
        };
        Corner {
            pinch: if reflex {
                2. + dot / scale.sqrt()
            } else {
                dot * dot / scale
            },
            bound: worst.cos().powi(2),
            sharp: dot > 0. && !reflex,
        }
    })
}

/// The squared ratio of a face's longest edge to its shortest.
fn edge_ratio(points: &[Point], face: &[usize]) -> f64 {
    let lengths = face
        .iter()
        .zip(face.iter().cycle().skip(1))
        .map(|(&a, &b)| {
            (0..3)
                .map(|k| (f64::from(points[a][k]) - f64::from(points[b][k])).powi(2))
                .sum::<f64>()
        });
    let (shortest, longest) = lengths.fold((f64::INFINITY, 0_f64), |(low, high), length| {
        (low.min(length), high.max(length))
    });
    longest / shortest.max(1e-300)
}

/// How thin the thinnest face is, as a squared edge ratio. A sharp corner counts as the ratio of
/// a right triangle that has it, so a fill of even edges and sharp corners has room to open them.
fn thinnest(points: &[Point], faces: &[Vec<usize>], even: &[f64]) -> f64 {
    faces
        .iter()
        .flat_map(|face| {
            corners(points, face, even)
                .filter(|corner| corner.sharp)
                .map(|corner| corner.pinch / (1. - corner.pinch).max(1e-12))
                .chain([edge_ratio(points, face)])
        })
        .fold(0., f64::max)
}

/// Whether a move leaves a corner of `face` past its bound and worse than it was, its edges more
/// uneven than both `thinnest` and before, or a quad folded across its own diagonal.
fn damaged(before: &[Point], after: &[Point], face: &[usize], even: &[f64], thinnest: f64) -> bool {
    edge_ratio(after, face) > thinnest.max(edge_ratio(before, face)) * (1. + 1e-7)
        || corners(after, face, even)
            .zip(corners(before, face, even))
            .any(|(new, old)| new.pinch > new.bound.max(old.pinch) * (1. + 1e-7))
        || (face.len() == 4 && bend(after, face) < bend(before, face).min(0.) - 1e-9)
}

/// The cosine between the two triangles a quad is published as.
fn bend(points: &[Point], face: &[usize]) -> f64 {
    let quad: [Point; 4] = std::array::from_fn(|i| points[face[i]]);
    let [one, two] = crate::face_checks::quad_triangles(&quad)
        .map(|triangle| normal(points, &triangle.map(|i| face[i])));
    cosine(one, two)
}

fn cosine(a: [f64; 3], b: [f64; 3]) -> f64 {
    let dot = crate::vector::dot;
    dot(a, b) / (dot(a, a) * dot(b, b)).sqrt().max(1e-300)
}

/// An edge two faces share, as each face's index and the corner that starts the edge in it.
struct Join {
    sides: [Side; 2],
}

#[derive(Clone, Copy)]
struct Side {
    face: usize,
    corner: usize,
}

/// Every edge that two faces traverse in opposite directions.
fn shared_edges(faces: &[Vec<usize>]) -> Vec<Join> {
    let mut open = HashMap::new();
    let mut joins = Vec::new();
    for (index, face) in faces.iter().enumerate() {
        for (corner, (&a, &b)) in face.iter().zip(face.iter().cycle().skip(1)).enumerate() {
            let side = Side {
                face: index,
                corner,
            };
            if let Some(other) = open.remove(&(b, a)) {
                joins.push(Join {
                    sides: [other, side],
                });
            } else {
                open.insert((a, b), side);
            }
        }
    }
    joins
}

/// The normal of the published triangle that holds one edge of a face.
fn side_normal(points: &[Point], face: &[usize], corner: usize) -> [f64; 3] {
    let following = (corner + 1) % face.len();
    let holds = |t: &[usize; 3]| (0..3).any(|i| t[i] == corner && t[(i + 1) % 3] == following);
    let triangle = if face.len() == 4 {
        crate::face_checks::quad_triangles(&[
            points[face[0]],
            points[face[1]],
            points[face[2]],
            points[face[3]],
        ])
        .into_iter()
        .find(holds)
    } else {
        let polygon: Vec<_> = face.iter().map(|&v| points[v]).collect();
        crate::face_checks::triangles(&polygon)
            .into_iter()
            .find(holds)
    };
    triangle.map_or([0.; 3], |t| normal(points, &t.map(|i| face[i])))
}

/// The cosine between the two published triangles at a shared edge.
fn join_cosine(points: &[Point], faces: &[Vec<usize>], join: &Join) -> f64 {
    let [one, two] = join
        .sides
        .map(|side| side_normal(points, &faces[side.face], side.corner));
    cosine(one, two)
}

// Descent of the angular error of corners sharper or flatter than `OPEN`, or sharper than
// half their even share of a crowded vertex. The two incident edge derivatives and their opposite sum move only vertices of affected faces.
fn correct_corners(
    points: &[Point],
    faces: &[Vec<usize>],
    blocked: &[bool],
    even: &[f64],
) -> Option<Vec<[f64; 3]>> {
    let mut delta = vec![[0.; 3]; points.len()];
    for face in faces {
        for i in 0..face.len() {
            let a = face[(i + face.len() - 1) % face.len()];
            let o = face[i];
            let b = face[(i + 1) % face.len()];
            let u: [f64; 3] =
                std::array::from_fn(|k| f64::from(points[a][k]) - f64::from(points[o][k]));
            let v: [f64; 3] =
                std::array::from_fn(|k| f64::from(points[b][k]) - f64::from(points[o][k]));
            let dot = |a: [f64; 3], b: [f64; 3]| a.iter().zip(b).map(|(x, y)| x * y).sum::<f64>();
            let aa = dot(u, u);
            let bb = dot(v, v);
            let ab = dot(u, v);
            let aim = if ab > 0. {
                OPEN.to_radians().min(0.5 * even[o])
            } else {
                OPEN.to_radians()
            };
            if ab * ab <= aim.cos().powi(2) * aa * bb || aa.min(bb) <= 0. {
                continue;
            }
            let la = aa.sqrt();
            let lb = bb.sqrt();
            let c = (ab / (la * lb)).clamp(-1., 1.);
            // A pinned short edge cannot respond to the correction. Scale by the
            // length of the moving arm when only one endpoint is free.
            let scale = if blocked[o] && blocked[a] {
                3. * bb
            } else if blocked[o] && blocked[b] {
                3. * aa
            } else {
                aa.min(bb)
            };
            let weight =
                0.3 * c.signum() * (aim - c.abs().acos()) * scale / (1. - c * c).max(1e-12).sqrt();
            for k in 0..3 {
                let ga = weight * (v[k] / lb - c * u[k] / la) / la;
                let gb = weight * (u[k] / la - c * v[k] / lb) / lb;
                delta[a][k] -= ga;
                delta[b][k] -= gb;
                delta[o][k] += ga + gb;
            }
        }
    }
    delta
        .iter()
        .enumerate()
        .any(|(i, d)| !blocked[i] && d.iter().any(|v| *v != 0.))
        .then_some(delta)
}

impl Refusal {
    pub fn reason(&self) -> u8 {
        if matches!(self, Self::Intersection(_)) {
            crate::errors::reason::RELAX_INTERSECTION
        } else {
            0
        }
    }
    pub fn error(&self) -> Error {
        Error::Solve {
            message: self.message(),
            reasons: self.reason(),
        }
    }
    pub fn message(&self) -> &'static str {
        match self {
            Self::NoMirrorMatch => {
                "The patch has no matching layout across the enabled mirror axes."
            }
            Self::InvalidFace(_) => {
                "A starting face could not be split into stable, consistently oriented triangles."
            }
            Self::NoSurface => "The patch has no surface triangles to guide relaxation.",
            Self::Intersection(_) => crate::errors::reason::RELAX_INTERSECTS,
        }
    }
}

/// The source surface a relaxation follows.
pub type GuideMesh = crate::vector::PolygonMesh;

pub fn guide(
    mesh: &GuideMesh,
    budget: &Budget,
) -> Result<crate::surface_projector::TriangleDistance, Error> {
    if mesh.points.iter().flatten().any(|x| !x.is_finite())
        || mesh
            .faces
            .iter()
            .any(|f| f.len() < 3 || f.iter().any(|&v| v >= mesh.points.len()))
    {
        return Err(Error::Invalid("Invalid relaxation guide"));
    }
    surface(&mesh.points, &mesh.faces, budget)?.ok_or(Error::Invalid("Empty relaxation guide"))
}

/// Average for a search, whatever the user chose for polishing.
pub fn run_guided(
    candidate: &Expanded,
    masks: &[u8],
    tolerance: f64,
    fixed: &[usize],
    budget: &Budget,
    guide: Option<&crate::surface_projector::TriangleDistance>,
) -> Result<Result<Expanded, Refusal>, Error> {
    let Some(Matched { maps, tolerance }) = matched(candidate, masks, tolerance, budget)? else {
        return Ok(Err(Refusal::NoMirrorMatch));
    };
    smooth_mapped(
        candidate,
        masks,
        &maps,
        Some(tolerance),
        fixed,
        budget,
        guide,
    )
}

struct Matched {
    maps: std::sync::Arc<Vec<Vec<usize>>>,
    tolerance: f64,
}

/// The mirror partners within `tolerance`, or else the exact ones.
fn matched(
    candidate: &Expanded,
    masks: &[u8],
    tolerance: f64,
    budget: &Budget,
) -> Result<Option<Matched>, Error> {
    budget.check()?;
    for tolerance in [tolerance, 0.] {
        if let Some(maps) = candidate.reflection_maps(masks, tolerance, budget)? {
            return Ok(Some(Matched { maps, tolerance }));
        }
    }
    Ok(None)
}

/// Captured band partners follow face incidence. Only spatially matched
/// layouts need to repeat the proximity check when positions change.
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
    let Start {
        count,
        source,
        faces,
        blocked,
        neighbors,
        incident,
        joins,
        face_joins,
    } = match Start::new(candidate, maps, fixed, budget)? {
        Ok(start) => start,
        Err(refusal) => return Ok(Err(refusal)),
    };
    let owned_surface = if guide.is_none() {
        surface(source, faces, budget)?
    } else {
        None
    };
    let Some(surface) = guide.or(owned_surface.as_ref()) else {
        return Ok(Err(Refusal::NoSurface));
    };
    let normals: Vec<_> = faces.iter().map(|face| normal(source, face)).collect();
    // The rim's vertices turn less than a full circle inside the patch, so nothing is known
    // about their even share.
    let even: Vec<_> = neighbors
        .iter()
        .enumerate()
        .map(|(v, row)| {
            if v < count {
                std::f64::consts::TAU
            } else {
                std::f64::consts::TAU / row.len().max(1) as f64
            }
        })
        .collect();
    let thinnest = thinnest(source, faces, &even);
    let mut points = source.clone();
    let mut previous = source.clone();
    let mut earlier: Vec<Vec<Point>> = Vec::new();
    let mut moving_rows = Vec::new();
    for correction in [false, true] {
        for step in 0..if correction { 48 } else { 30 } {
            // A join may turn past a right angle only as far as it already does.
            let join_limits: Vec<_> = joins
                .iter()
                .map(|join| join_cosine(&points, faces, join).min(0.) - 1e-9)
                .collect();
            let mut proposed = points.clone();
            let mut offsets: Vec<[f64; 3]> = if correction {
                let Some(delta) = correct_corners(&points, faces, &blocked, &even) else {
                    break;
                };
                delta
            } else {
                neighbors
                    .iter()
                    .enumerate()
                    .map(|(i, row)| {
                        let pull: [f64; 3] = std::array::from_fn(|k| {
                            row.iter().map(|&v| f64::from(points[v][k])).sum::<f64>()
                                / row.len().max(1) as f64
                                - f64::from(points[i][k])
                        });
                        let last: [f64; 3] = std::array::from_fn(|k| {
                            f64::from(points[i][k]) - f64::from(previous[i][k])
                        });
                        // A move against the average has overshot it. Fading the carry out by
                        // direction keeps rounding from deciding whether there is any.
                        let dot = crate::vector::dot;
                        let lengths = (dot(pull, pull) * dot(last, last)).sqrt();
                        let carry =
                            CARRY / STEP * (dot(pull, last) / lengths.max(1e-300)).clamp(0., 1.);
                        std::array::from_fn(|k| pull[k] + carry * last[k])
                    })
                    .collect()
            };
            // A normal displacement at a crease has several equally near surface
            // projections. Use its tangent component to avoid drifting to one side.
            let mut vertex_normals = vec![[0.; 3]; points.len()];
            for face in faces {
                let n = normal(&points, face);
                for &v in face {
                    for (axis, value) in vertex_normals[v].iter_mut().zip(n) {
                        *axis += value;
                    }
                }
            }
            for (d, n) in offsets.iter_mut().zip(vertex_normals) {
                let nn = crate::vector::dot(n, n);
                if nn > 0. {
                    let factor = crate::vector::dot(*d, n) / nn;
                    for k in 0..3 {
                        d[k] -= factor * n[k];
                    }
                }
            }
            let mut moving: BTreeSet<_> = (count..points.len())
                .filter(|&v| !blocked[v] && offsets[v].iter().any(|x| *x != 0.))
                .collect();
            for map in maps {
                moving.extend(moving.iter().map(|&v| map[v]).collect::<Vec<_>>());
            }
            let min_step = if correction { 0.001 } else { 0.03125 };
            let mut fractions = vec![if correction { 1. } else { STEP }; points.len()];
            loop {
                budget.check()?;
                let project = |v: usize| {
                    if fractions[v] < min_step {
                        Ok(points[v])
                    } else {
                        let query = std::array::from_fn(|k| {
                            (f64::from(points[v][k]) + fractions[v] * offsets[v][k]) as f32
                        });
                        surface.project_step(query, budget)
                    }
                };
                if moving.len() < 1024 || rayon::current_num_threads() == 1 {
                    for &v in &moving {
                        proposed[v] = project(v)?;
                    }
                } else {
                    moving_rows.clear();
                    moving_rows.extend(moving.iter().copied());
                    let projected = moving_rows
                        .par_iter()
                        .with_min_len(256)
                        .map(|&v| project(v))
                        .collect::<Result<Vec<_>, Error>>()?;
                    for (&v, point) in moving_rows.iter().zip(projected) {
                        proposed[v] = point;
                    }
                }
                pair_mirrors(
                    &mut proposed,
                    masks,
                    maps,
                    moving.iter().filter(|&&v| fractions[v] >= min_step),
                );
                // Only faces touching this retry can have become invalid.
                let touched: BTreeSet<_> = moving
                    .iter()
                    .flat_map(|&v| incident[v].iter().copied())
                    .collect();
                moving.clear();
                let turned: BTreeSet<_> = touched
                    .iter()
                    .flat_map(|&f| face_joins[f].iter().copied())
                    .filter(|&j| join_cosine(&proposed, faces, &joins[j]) < join_limits[j])
                    .flat_map(|j| joins[j].sides.map(|side| side.face))
                    .collect();
                for f in touched.union(&turned).copied() {
                    let (face, n) = (&faces[f], &normals[f]);
                    let new = normal(&proposed, face);
                    if turned.contains(&f)
                        || !crate::face_checks::valid_indexed(&proposed, face)
                        || (0..3).map(|k| n[k] * new[k]).sum::<f64>() <= 0.
                        || damaged(&points, &proposed, face, &even, thinnest)
                    {
                        moving.extend(face.iter().copied().filter(|&v| proposed[v] != points[v]));
                    }
                }
                if moving.is_empty() {
                    break;
                }
                for map in maps {
                    moving.extend(moving.iter().map(|&v| map[v]).collect::<Vec<_>>());
                }
                for &v in &moving {
                    fractions[v] *= 0.5;
                }
            }
            if points == proposed {
                break;
            }
            if let Some(tolerance) = spatial_tolerance
                && !masks.is_empty()
                && !crate::reflection::same_spatial_maps(&proposed, masks, maps, tolerance, budget)?
            {
                break;
            }
            // Keep actual surface fits for rollback. Interpolating between fits
            // can leave the surface even when both endpoints lie on it.
            previous = std::mem::replace(&mut points, proposed);
            if step == 1 || (correction && matches!(step, 0 | 3)) {
                earlier.push(previous.clone());
            }
        }
    }
    settled(candidate, points, &earlier, budget)
}

/// A fill ready to relax: what stays in place, and which faces meet at each vertex and edge.
pub(crate) struct Start<'a> {
    pub count: usize,
    pub source: &'a Vec<Point>,
    pub faces: &'a Vec<Vec<usize>>,
    pub blocked: Vec<bool>,
    pub neighbors: Vec<BTreeSet<usize>>,
    pub incident: Vec<Vec<usize>>,
    joins: Vec<Join>,
    face_joins: Vec<Vec<usize>>,
}

impl<'a> Start<'a> {
    pub fn new(
        candidate: &'a Expanded,
        maps: &[Vec<usize>],
        fixed: &[usize],
        budget: &Budget,
    ) -> Result<Result<Self, Refusal>, Error> {
        let crate::adaptive::Input {
            boundary: count,
            points: source,
            faces,
        } = candidate.input.as_ref();
        let mut blocked = vec![false; source.len()];
        blocked[..*count].fill(true);
        for &i in fixed {
            blocked[i] = true;
        }
        for map in maps {
            for i in 0..blocked.len() {
                if blocked[i] {
                    blocked[map[i]] = true;
                }
            }
        }
        let mut neighbors = vec![BTreeSet::new(); source.len()];
        let mut incident = vec![Vec::new(); source.len()];
        for (index, face) in faces.iter().enumerate() {
            budget.check()?;
            if !crate::face_checks::valid_indexed(source, face) {
                return Ok(Err(Refusal::InvalidFace(index)));
            }
            for (&a, &b) in face.iter().zip(face.iter().cycle().skip(1)) {
                neighbors[a].insert(b);
                neighbors[b].insert(a);
                incident[a].push(index);
            }
        }
        let joins = shared_edges(faces);
        let mut face_joins = vec![Vec::new(); faces.len()];
        for (index, join) in joins.iter().enumerate() {
            for side in join.sides {
                face_joins[side.face].push(index);
            }
        }
        Ok(Ok(Self {
            count: *count,
            source,
            faces,
            blocked,
            neighbors,
            incident,
            joins,
            face_joins,
        }))
    }

    /// Whether a move turns a join of `face`, or its own diagonal, past a right angle and
    /// farther than it already was.
    pub fn folds(&self, before: &[Point], after: &[Point], face: usize) -> bool {
        let farther = |old: f64, new: f64| new < old.min(0.) - 1e-9;
        let corners = &self.faces[face];
        corners.len() == 4 && farther(bend(before, corners), bend(after, corners))
            || self.face_joins[face].iter().any(|&j| {
                let join = &self.joins[j];
                farther(
                    join_cosine(before, self.faces, join),
                    join_cosine(after, self.faces, join),
                )
            })
    }
}

/// Average each moved vertex with its mirror partner's reflection.
pub(crate) fn pair_mirrors<'a>(
    points: &mut [Point],
    masks: &[u8],
    maps: &[Vec<usize>],
    moved: impl IntoIterator<Item = &'a usize, IntoIter: Clone>,
) {
    let moved = moved.into_iter();
    for (&mask, map) in masks.iter().zip(maps) {
        let signs: [f32; 3] = std::array::from_fn(|k| if mask & (1 << k) == 0 { 1. } else { -1. });
        for &i in moved.clone() {
            let j = map[i];
            if j >= i {
                let paired: Point =
                    std::array::from_fn(|k| (points[i][k] + signs[k] * points[j][k]) * 0.5);
                points[i] = paired;
                points[j] = std::array::from_fn(|k| paired[k] * signs[k]);
            }
        }
    }
}

/// The last of `points` and then `earlier` whose faces do not cross, or the crossing the
/// source has.
pub(crate) fn settled(
    candidate: &Expanded,
    points: Vec<Point>,
    earlier: &[Vec<Point>],
    budget: &Budget,
) -> Result<Result<Expanded, Refusal>, Error> {
    let crate::adaptive::Input {
        boundary: count,
        points: source,
        faces,
    } = candidate.input.as_ref();
    if !crate::band_intersection::valid(&points, faces, budget)? {
        for earlier in earlier.iter().rev() {
            if crate::band_intersection::valid(earlier, faces, budget)? {
                return Ok(Ok(candidate.remapped(
                    *count,
                    earlier.clone(),
                    faces.clone(),
                )));
            }
        }
        let mut pair = None;
        crate::band_intersection::visit(source, faces, budget, &|_, _| true, &mut |a, b| {
            pair = Some([a, b]);
            false
        })?;
        return Ok(match pair {
            Some(pair) => Err(Refusal::Intersection(pair)),
            None => Ok(candidate.remapped(*count, source.clone(), faces.clone())),
        });
    }
    Ok(Ok(candidate.remapped(*count, points, faces.clone())))
}

/// Relax as the user chose in the preferences. Searches call [`run_guided`] instead, so the
/// choice cannot change which fill they find.
#[allow(clippy::too_many_arguments)]
pub fn polish_mapped(
    candidate: &Expanded,
    masks: &[u8],
    maps: &[Vec<usize>],
    spatial_tolerance: Option<f64>,
    fixed: &[usize],
    budget: &Budget,
    guide: Option<&crate::surface_projector::TriangleDistance>,
) -> Result<Result<Expanded, Refusal>, Error> {
    let smooth = if budget.least_stretch {
        crate::stretch_relax::smooth_mapped
    } else {
        smooth_mapped
    };
    smooth(
        candidate,
        masks,
        maps,
        spatial_tolerance,
        fixed,
        budget,
        guide,
    )
}

/// A plain layout ready to be smoothed, once or with ever more points held.
pub struct PlainLayout {
    candidate: Expanded,
    guide: Option<crate::surface_projector::TriangleDistance>,
}

impl PlainLayout {
    /// The first `boundary` points stay fixed. `source_surface` holds the faces the layout
    /// replaces, where it is to follow them.
    pub fn new(
        boundary: usize,
        points: Vec<Point>,
        faces: Vec<Vec<usize>>,
        source_surface: Option<&GuideMesh>,
        budget: &Budget,
    ) -> Result<Self, Error> {
        Ok(Self {
            guide: source_surface
                .filter(|_| !faces.is_empty())
                .map(|s| guide(s, budget))
                .transpose()?,
            candidate: Expanded::mapped(boundary, points, faces),
        })
    }

    /// The smoothed points, with the `fixed` ones held as well.
    pub fn smooth(
        &self,
        masks: &[u8],
        partners: Option<&[Vec<usize>]>,
        fixed: &[usize],
        budget: &Budget,
    ) -> Result<Result<Vec<Point>, Refusal>, Error> {
        let Self { candidate, guide } = self;
        if candidate.input.faces.is_empty() {
            return Ok(Err(Refusal::NoSurface));
        }
        let guide = guide.as_ref();
        let found;
        let (maps, tolerance) = if let Some(rows) = partners {
            (rows, None)
        } else {
            let distance = crate::reflection::MIRROR_DISTANCE;
            let Some(matched) = matched(candidate, masks, distance, budget)? else {
                return Ok(Err(Refusal::NoMirrorMatch));
            };
            found = matched.maps;
            (&found[..], Some(matched.tolerance))
        };
        let result = polish_mapped(candidate, masks, maps, tolerance, fixed, budget, guide)?;
        Ok(result.map(|smoothed| smoothed.input.points.clone()))
    }
}
