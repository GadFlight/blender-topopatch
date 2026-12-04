//! Local completed-surface smoothing, with an immutable nearest-surface constraint.
use crate::{Point, budget::Budget, errors::Error, work_queue::Expanded};
use pyo3::prelude::*;
use rayon::prelude::*;
use std::collections::BTreeSet;

pub(crate) fn surface(
    points: &[Point],
    faces: &[Vec<usize>],
    budget: &Budget,
) -> Result<Option<crate::surface_projector::TriangleDistance>, Error> {
    let mut triangles = Vec::new();
    for face in faces {
        budget.check()?;
        if !crate::face_checks::valid_indexed(points, face) {
            continue;
        }
        let polygon: Vec<_> = face.iter().map(|&i| points[i]).collect();
        triangles.extend(
            crate::tessellation::polyfill_checked(&polygon, &|| budget.check())?
                .into_iter()
                .map(|tri| tri.map(|i| polygon[i])),
        );
    }
    if triangles.is_empty() {
        return Ok(None);
    }
    crate::surface_projector::TriangleDistance::new(triangles, budget).map(Some)
}

pub(crate) fn normal(points: &[Point], face: &[usize]) -> [f64; 3] {
    let origin = points[face[0]].map(f64::from);
    let mut result = [0.; 3];
    for i in 0..face.len() {
        let a = points[face[i]].map(f64::from);
        let b = points[face[(i + 1) % face.len()]].map(f64::from);
        let a: [f64; 3] = std::array::from_fn(|k| a[k] - origin[k]);
        let b: [f64; 3] = std::array::from_fn(|k| b[k] - origin[k]);
        for k in 0..3 {
            result[k] += a[(k + 1) % 3] * b[(k + 2) % 3] - a[(k + 2) % 3] * b[(k + 1) % 3];
        }
    }
    result
}

// Squared longest-to-shortest edge ratio, avoiding a square root per trial face.
fn aspect(points: &[Point], face: &[usize]) -> f64 {
    let mut min = f64::INFINITY;
    let mut max = 0f64;
    for (&a, &b) in face.iter().zip(face.iter().cycle().skip(1)) {
        let length = (0..3)
            .map(|k| (f64::from(points[a][k]) - f64::from(points[b][k])).powi(2))
            .sum::<f64>();
        min = min.min(length);
        max = max.max(length);
    }
    max / min
}

// Maximum squared cosine detects nearly straight and pinched corners even on equal-length edges.
fn corner_extreme(points: &[Point], face: &[usize]) -> f64 {
    let mut worst = 0f64;
    for i in 0..face.len() {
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
        worst = worst.max(dot * dot / (aa * bb).max(f64::MIN_POSITIVE));
    }
    worst
}

// Descent of the angular error outside [25,155] degrees. The two incident
// edge derivatives and their opposite sum move only vertices of affected faces.
fn correct_corners(
    points: &[Point],
    faces: &[Vec<usize>],
    blocked: &[bool],
    limit: f64,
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
            if ab * ab <= limit * aa * bb || aa.min(bb) <= 0. {
                continue;
            }
            let la = aa.sqrt();
            let lb = bb.sqrt();
            let c = (ab / (la * lb)).clamp(-1., 1.);
            let weight = 0.3 * c.signum() * (25f64.to_radians() - c.abs().acos()) * aa.min(bb)
                / (1. - c * c).max(1e-12).sqrt();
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

#[derive(Debug)]
pub(crate) enum Refusal {
    NoMirrorMatch,
    InvalidFace(usize),
    NoSurface,
    Intersection,
}

impl Refusal {
    pub(crate) fn reason(&self) -> u8 {
        if matches!(self, Self::Intersection) {
            crate::errors::reason::RELAX_INTERSECTION
        } else {
            0
        }
    }
    pub(crate) fn error(&self) -> Error {
        Error::Solve(self.message(), self.reason())
    }
    pub(crate) fn message(&self) -> &'static str {
        match self {
            Self::NoMirrorMatch => {
                "The patch has no matching layout across the enabled mirror axes."
            }
            Self::InvalidFace(_) => "A face in the patch is already invalid before relaxation.",
            Self::NoSurface => "The patch has no surface triangles to guide relaxation.",
            Self::Intersection => crate::errors::reason::RELAX_INTERSECTS,
        }
    }
}

pub(crate) fn run(
    candidate: &Expanded,
    masks: &[u8],
    tolerance: f64,
    fixed: &[usize],
    budget: &Budget,
) -> Result<Result<Expanded, Refusal>, Error> {
    run_guided(candidate, masks, tolerance, fixed, budget, None)
}

pub(crate) type GuideMesh = (Vec<Point>, Vec<Vec<usize>>);

pub(crate) fn guide(
    mesh: &GuideMesh,
    budget: &Budget,
) -> Result<crate::surface_projector::TriangleDistance, Error> {
    if mesh.0.iter().flatten().any(|x| !x.is_finite())
        || mesh
            .1
            .iter()
            .any(|f| f.len() < 3 || f.iter().any(|&v| v >= mesh.0.len()))
    {
        return Err(Error::Invalid("Invalid relaxation guide"));
    }
    surface(&mesh.0, &mesh.1, budget)?.ok_or(Error::Invalid("Empty relaxation guide"))
}

pub(crate) fn run_guided(
    candidate: &Expanded,
    masks: &[u8],
    tolerance: f64,
    fixed: &[usize],
    budget: &Budget,
    guide: Option<&crate::surface_projector::TriangleDistance>,
) -> Result<Result<Expanded, Refusal>, Error> {
    smooth_passes(candidate, masks, tolerance, fixed, budget, guide, false)
}

pub(crate) fn smooth_passes(
    candidate: &Expanded,
    masks: &[u8],
    tolerance: f64,
    fixed: &[usize],
    budget: &Budget,
    guide: Option<&crate::surface_projector::TriangleDistance>,
    corners_only: bool,
) -> Result<Result<Expanded, Refusal>, Error> {
    budget.check()?;
    let (count, source, faces) = candidate.input.as_ref();
    let (maps, tolerance) = match candidate.reflection_maps(masks, tolerance, budget)? {
        Some(maps) => (maps, tolerance),
        None => match candidate.reflection_maps(masks, 0., budget)? {
            Some(maps) => (maps, 0.),
            None => return Ok(Err(Refusal::NoMirrorMatch)),
        },
    };
    let mut blocked = vec![false; source.len()];
    blocked[..*count].fill(true);
    for &i in fixed {
        blocked[i] = true;
    }
    for map in maps.iter() {
        for i in 0..blocked.len() {
            if blocked[i] {
                blocked[map[i]] = true;
            }
        }
    }
    let mut neighbors = vec![BTreeSet::new(); source.len()];
    for (index, face) in faces.iter().enumerate() {
        budget.check()?;
        if !crate::face_checks::valid_indexed(source, face) {
            return Ok(Err(Refusal::InvalidFace(index)));
        }
        for i in 0..face.len() {
            let (a, b) = (face[i], face[(i + 1) % face.len()]);
            neighbors[a].insert(b);
            neighbors[b].insert(a);
        }
    }
    let owned_surface = if guide.is_none() {
        surface(source, faces, budget)?
    } else {
        None
    };
    let Some(surface) = guide.or(owned_surface.as_ref()) else {
        return Ok(Err(Refusal::NoSurface));
    };
    let normals: Vec<_> = faces.iter().map(|face| normal(source, face)).collect();
    let quality: Vec<_> = faces
        .iter()
        .zip(&normals)
        .map(|(f, n)| (aspect(source, f), n.iter().map(|x| x * x).sum::<f64>()))
        .collect();
    let percentile = |axis: fn(&(f64, f64)) -> f64, p: f64| {
        let mut values: Vec<_> = quality.iter().map(axis).collect();
        values.sort_by(f64::total_cmp);
        values[((values.len() - 1) as f64 * p).round() as usize]
    };
    // Preserve the starting tail of face shapes while allowing typical faces
    // to exchange area. Faces already beyond either bound may improve.
    let aspect_limit = percentile(|q| q.0, 0.9);
    let area_floor = percentile(|q| q.1, 0.15);
    let max_corner: Vec<_> = faces
        .iter()
        .map(|face| {
            corner_extreme(source, face).max(25f64.to_radians().cos().powi(2)) * (1. + 1e-7)
        })
        .collect();
    let mut incident = vec![Vec::new(); source.len()];
    for (index, face) in faces.iter().enumerate() {
        for &v in face {
            incident[v].push(index);
        }
    }
    let mut points = source.clone();
    let mut earlier = Vec::new();
    let mut moving_rows = Vec::new();
    for correction in [false, true] {
        if corners_only && !correction {
            continue;
        }
        for step in 0..if correction { 48 } else { 30 } {
            let angle_limits: Vec<_> = if correction {
                faces
                    .iter()
                    .map(|f| {
                        corner_extreme(&points, f).max(5f64.to_radians().cos().powi(2))
                            * (1. + 1e-7)
                    })
                    .collect()
            } else {
                Vec::new()
            };
            let mut proposed = points.clone();
            let mut offsets: Vec<[f64; 3]> = if correction {
                let Some(delta) =
                    correct_corners(&points, faces, &blocked, 25f64.to_radians().cos().powi(2))
                else {
                    break;
                };
                delta
            } else {
                neighbors
                    .iter()
                    .enumerate()
                    .map(|(i, row)| {
                        std::array::from_fn(|k| {
                            row.iter().map(|&v| f64::from(points[v][k])).sum::<f64>()
                                / row.len().max(1) as f64
                                - f64::from(points[i][k])
                        })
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
            let mut moving: BTreeSet<_> = (*count..points.len())
                .filter(|&v| !blocked[v] && offsets[v].iter().any(|x| *x != 0.))
                .collect();
            for map in maps.iter() {
                moving.extend(moving.iter().map(|&v| map[v]).collect::<Vec<_>>());
            }
            let min_step = if correction { 0.001 } else { 0.03125 };
            let mut fractions = vec![if correction { 1. } else { 0.5 }; points.len()];
            loop {
                budget.check()?;
                let project = |v: usize| {
                    if fractions[v] < min_step {
                        Ok(points[v])
                    } else {
                        let query = std::array::from_fn(|k| {
                            (f64::from(points[v][k]) + fractions[v] * offsets[v][k]) as f32
                        });
                        surface.nearest(query, budget).map(|hit| hit.0)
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
                for (&mask, map) in masks.iter().zip(maps.iter()) {
                    for &i in &moving {
                        let j = map[i];
                        if j < i || fractions[i] < min_step {
                            continue;
                        }
                        let signs: [f32; 3] =
                            std::array::from_fn(|k| if mask & (1 << k) == 0 { 1. } else { -1. });
                        let values: Point = std::array::from_fn(|k| {
                            (proposed[i][k] + signs[k] * proposed[j][k]) * 0.5
                        });
                        proposed[i] = values;
                        proposed[j] = std::array::from_fn(|k| values[k] * signs[k]);
                    }
                }
                // Only faces touching this retry can have become invalid.
                let touched: BTreeSet<_> = moving
                    .iter()
                    .flat_map(|&v| incident[v].iter().copied())
                    .collect();
                moving.clear();
                for f in touched {
                    let (face, n, q) = (&faces[f], &normals[f], &quality[f]);
                    let new = normal(&proposed, face);
                    if !crate::face_checks::valid_indexed(&proposed, face)
                        || (0..3).map(|k| n[k] * new[k]).sum::<f64>() <= 0.
                        || (correction && corner_extreme(&proposed, face) > angle_limits[f])
                        || (!correction
                            && new.iter().map(|x| x * x).sum::<f64>()
                                < q.1.min(area_floor) * (1. - 1e-6))
                        || (!correction && corner_extreme(&proposed, face) > max_corner[f])
                        || aspect(&proposed, face) > q.0.max(aspect_limit) * (1. + 1e-6)
                    {
                        moving.extend(face.iter().copied().filter(|&v| proposed[v] != points[v]));
                    }
                }
                if moving.is_empty() {
                    break;
                }
                for map in maps.iter() {
                    moving.extend(moving.iter().map(|&v| map[v]).collect::<Vec<_>>());
                }
                for &v in &moving {
                    fractions[v] *= 0.5;
                }
            }
            if points == proposed {
                break;
            }
            if !masks.is_empty()
                && !crate::reflection::same_spatial_maps(
                    &proposed, masks, &maps, tolerance, budget,
                )?
            {
                break;
            }
            // Keep actual surface fits for rollback. Interpolating between fits
            // can leave the surface even when both endpoints lie on it.
            if step == 1 || (correction && step == 0) {
                earlier.push(std::mem::replace(&mut points, proposed));
            } else {
                points = proposed;
            }
        }
    }
    if !crate::band_intersection::valid(&points, faces, budget)? {
        for candidate in earlier.iter().rev().chain(std::iter::once(source)) {
            if crate::band_intersection::valid(candidate, faces, budget)? {
                return Ok(Ok(Expanded::mapped(
                    *count,
                    candidate.clone(),
                    faces.clone(),
                )));
            }
        }
        return Ok(Err(Refusal::Intersection));
    }
    Ok(Ok(Expanded::mapped(*count, points, faces.clone())))
}

/// Smoothed points, or the refusal's message with the invalid face it names and its
/// `errors::reason` bits.
type Smoothed = (Option<Vec<Point>>, &'static str, Option<usize>, u8);

/// `run` for a layout Python holds as plain geometry rather than a retained candidate.
#[pyfunction(signature=(boundary,points,faces,masks,tolerance,fixed,seconds,source_surface=None))]
#[allow(clippy::too_many_arguments)]
pub(crate) fn smooth_patch(
    py: Python<'_>,
    boundary: usize,
    points: Vec<Point>,
    faces: Vec<Vec<usize>>,
    masks: Vec<u8>,
    tolerance: f64,
    fixed: Vec<usize>,
    seconds: Option<f64>,
    source_surface: Option<GuideMesh>,
) -> PyResult<Smoothed> {
    if !crate::budget::valid_seconds(seconds)
        || !tolerance.is_finite()
        || tolerance < 0.
        || boundary > points.len()
        || points.iter().flatten().any(|v| !v.is_finite())
        || faces
            .iter()
            .any(|face| face.len() < 3 || face.iter().any(|&v| v >= points.len()))
        || fixed.iter().any(|&v| v >= points.len())
        || masks.iter().any(|&mask| !(1..=7).contains(&mask))
        || masks.iter().copied().collect::<BTreeSet<_>>().len() != masks.len()
    {
        return Err(Error::Invalid("Invalid surface smoothing input").into());
    }
    if faces.is_empty() {
        return Ok((None, Refusal::NoSurface.message(), None, 0));
    }
    let candidate = Expanded::mapped(boundary, points, faces);
    let budget = Budget::start(seconds);
    let result = py.detach(|| {
        let guide = source_surface
            .as_ref()
            .map(|s| guide(s, &budget))
            .transpose()?;
        run_guided(
            &candidate,
            &masks,
            tolerance,
            &fixed,
            &budget,
            guide.as_ref(),
        )
    })?;
    Ok(match result {
        Ok(smoothed) => (Some(smoothed.input.1.clone()), "", None, 0),
        Err(refusal) => {
            let face = match refusal {
                Refusal::InvalidFace(face) => Some(face),
                Refusal::NoMirrorMatch | Refusal::NoSurface | Refusal::Intersection => None,
            };
            (None, refusal.message(), face, refusal.reason())
        }
    })
}

#[cfg(test)]
#[path = "../../tests/physical_relax.rs"]
mod tests;
