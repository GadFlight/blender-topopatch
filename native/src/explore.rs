// SPDX-License-Identifier: CC0-1.0
//! Compound rotation planning and shape fitting without Python callbacks.
//! The Python quad_search and quad_fit modules remain the independent references.
use crate::errors::Error;
use crate::vector::{cross, dot, sub};
use std::collections::{BTreeMap, BTreeSet};
use std::time::Instant;
#[path = "guided_owned.rs"]
pub(crate) mod guided;

use crate::Point64;
type Quad = [usize; 4];
type Edge = [usize; 2];
type Reflections = Vec<(Vec<usize>, Point64)>;

fn edge(a: usize, b: usize) -> Edge {
    [a.min(b), a.max(b)]
}
fn expired(deadline: Option<Instant>) -> bool {
    deadline.is_some_and(|end| Instant::now() >= end)
}

fn check_total(deadline: Option<Instant>) -> Result<(), Error> {
    if expired(deadline) {
        Err(Error::Timeout)
    } else {
        Ok(())
    }
}

#[derive(Clone)]
struct Edit {
    faces: [usize; 2],
    removed: Edge,
    inserted: Edge,
    quads: [Quad; 2],
}

fn rotations(faces: &[Quad], deadline: Option<Instant>) -> Result<Vec<Edit>, Error> {
    let mut incident = BTreeMap::<Edge, Vec<usize>>::new();
    let mut ordered = Vec::new();
    for (index, face) in faces.iter().enumerate() {
        if index % 256 == 0 {
            check_total(deadline)?;
        }
        for i in 0..4 {
            let key = edge(face[i], face[(i + 1) % 4]);
            if !incident.contains_key(&key) {
                ordered.push(key);
            }
            incident.entry(key).or_default().push(index);
        }
    }
    let mut result = Vec::new();
    for key in ordered {
        check_total(deadline)?;
        let indices = &incident[&key];
        if indices.len() != 2 {
            continue;
        }
        let mut outline = BTreeMap::new();
        for &index in indices {
            for i in 0..4 {
                let (a, b) = (faces[index][i], faces[index][(i + 1) % 4]);
                if edge(a, b) != key {
                    outline.insert(a, b);
                }
            }
        }
        if outline.len() != 6 {
            continue;
        }
        let mut cycle = vec![*outline.first_key_value().unwrap().0];
        for _ in 0..5 {
            let Some(&next) = outline.get(cycle.last().unwrap()) else {
                break;
            };
            cycle.push(next);
        }
        if cycle.len() != 6
            || cycle.iter().collect::<BTreeSet<_>>().len() != 6
            || outline.get(&cycle[5]) != Some(&cycle[0])
        {
            continue;
        }
        for offset in 0..3 {
            let [a, b, c, d, e, f] = std::array::from_fn(|i| cycle[(offset + i) % 6]);
            let inserted = edge(a, d);
            if incident.contains_key(&inserted) {
                continue;
            }
            result.push(Edit {
                faces: [indices[0], indices[1]],
                removed: key,
                inserted,
                quads: [[a, b, c, d], [d, e, f, a]],
            });
        }
    }
    Ok(result)
}

struct Objective {
    normal: Point64,
    scale: f64,
    regularization: f64,
}
impl Objective {
    fn new(points: &[Point64], faces: &[Quad]) -> Self {
        let mut normal = [0.; 3];
        for f in faces {
            let n = cross(
                sub(points[f[1]], points[f[0]]),
                sub(points[f[3]], points[f[0]]),
            );
            for i in 0..3 {
                normal[i] += n[i];
            }
        }
        let length = dot(normal, normal).sqrt();
        if length > 0. {
            for n in &mut normal {
                *n /= length;
            }
        }
        let scale = points
            .iter()
            .map(|&p| {
                let d = sub(p, points[0]);
                dot(d, d).sqrt()
            })
            .fold(0., f64::max);
        Self {
            normal,
            scale,
            regularization: 0.,
        }
    }
    fn cost(&self, points: &[Point64], faces: &[Quad]) -> f64 {
        let (mut total, mut maximum) = (0., 0_f64);
        for face in faces {
            for i in 0..4 {
                let u = sub(points[face[(i + 1) % 4]], points[face[i]]);
                let v = sub(points[face[(i + 3) % 4]], points[face[i]]);
                let condition = self.condition(u, v);
                total += condition;
                maximum = maximum.max(condition);
            }
        }
        total / (4 * faces.len()) as f64 + 0.1 * maximum
    }

    fn condition(&self, u: Point64, v: Point64) -> f64 {
        let mut area = dot(cross(u, v), self.normal);
        if self.regularization == 0. {
            if area <= self.scale * self.scale * 1e-12 {
                return f64::INFINITY;
            }
        } else {
            let square = self.regularization * self.regularization;
            let root = (area * area + 4. * square).sqrt();
            area = if area >= 0. {
                0.5 * (area + root)
            } else {
                2. * square / (root - area)
            };
        }
        (dot(u, u) + dot(v, v)) / (2. * area)
    }

    fn fixed_corner(&self, points: &[Point64], faces: &[Quad], boundary: usize) -> bool {
        faces.iter().any(|face| {
            (0..4).any(|i| {
                let (a, b, c) = (face[(i + 3) % 4], face[i], face[(i + 1) % 4]);
                a < boundary
                    && b < boundary
                    && c < boundary
                    && dot(
                        cross(sub(points[c], points[b]), sub(points[a], points[b])),
                        self.normal,
                    ) <= self.scale * self.scale * 1e-12
            })
        })
    }
}

pub(crate) fn shape_checked<E>(
    points: &[Point64],
    faces: &[Quad],
    check: &impl Fn() -> Result<(), E>,
) -> Result<[f64; 3], E> {
    shape_faces(points, faces.iter().map(|f| f.as_slice()), check)
}
pub(crate) fn polygon_shape_checked<E>(
    points: &[Point64],
    faces: &[Vec<usize>],
    check: &impl Fn() -> Result<(), E>,
) -> Result<[f64; 3], E> {
    shape_faces(points, faces.iter().map(|f| f.as_slice()), check)
}
pub(crate) fn distorted_face(mesh: &crate::mesh_input::MeshInput, face: usize) -> bool {
    let vertices = mesh.topology.face_vertices(face);
    let point = |i: usize| mesh.point(vertices[i] as usize).map(f64::from);
    (0..vertices.len()).any(|i| {
        let center = point(i);
        let u = sub(point((i + vertices.len() - 1) % vertices.len()), center);
        let v = sub(point((i + 1) % vertices.len()), center);
        let squared = dot(u, u) + dot(v, v);
        // Corner condition above five, including a collapsed corner.
        squared == 0. || squared > 10. * dot(cross(u, v), cross(u, v)).sqrt()
    })
}

pub(crate) fn face_shape(points: &[Point64], face: &[usize]) -> (f64, f64, f64) {
    let mut sine = 1_f64;
    let (mut condition, mut area) = (0_f64, 0.);
    for i in 0..face.len() {
        let u = sub(
            points[face[(i + face.len() - 1) % face.len()]],
            points[face[i]],
        );
        let v = sub(points[face[(i + 1) % face.len()]], points[face[i]]);
        let (uu, vv, uv) = (dot(u, u), dot(v, v), dot(u, v));
        let cross = (uu * vv - uv * uv).max(0.).sqrt();
        let squared = uu + vv;
        condition = condition.max(if squared > 0. {
            (squared / (2. * cross).max(squared * 1e-15)).max(1.)
        } else {
            1e15
        });
        let product = (uu * vv).sqrt();
        sine = sine.min(if product > 0. { cross / product } else { 0. });
        area += cross / face.len() as f64;
    }
    (condition, area, sine)
}

fn shape_faces<'a, E>(
    points: &[Point64],
    faces: impl Iterator<Item = &'a [usize]>,
    check: &impl Fn() -> Result<(), E>,
) -> Result<[f64; 3], E> {
    check()?;
    let (mut weighted, mut area_sum, mut worst, mut sine) = (0., 0., 1_f64, 1_f64);
    for (index, face) in faces.enumerate() {
        if index % 256 == 0 {
            check()?;
        }
        let (condition, area, face_sine) = face_shape(points, face);
        sine = sine.min(face_sine);
        weighted += area * condition;
        area_sum += area;
        worst = worst.max(condition);
    }
    check()?;
    Ok([
        if area_sum > 0. {
            weighted / area_sum
        } else {
            worst
        },
        worst,
        sine,
    ])
}

struct Candidate {
    points: Vec<Point64>,
    faces: Vec<Quad>,
}

/// The fixed inputs of one candidate's descent.
struct Fit<'a> {
    objective: &'a Objective,
    faces: &'a [Quad],
    boundary: usize,
    reflections: &'a Reflections,
}

enum Step {
    Accepted(Vec<Point64>, f64),
    Rejected,
    Stopped,
}

impl Fit<'_> {
    /// Gradient descent over the interior vertices; returns the final status and the
    /// number of accepted steps.
    fn descend(
        &self,
        points: &mut Vec<Point64>,
        mut current: f64,
        steps: usize,
        stop: &impl Fn() -> bool,
    ) -> (&'static str, usize) {
        let mut iterations = 0;
        for _ in 0..steps {
            if stop() {
                return ("time_limit", iterations);
            }
            let Some(mut gradient) = self.gradient(points, stop) else {
                return ("time_limit", iterations);
            };
            let maximum = gradient
                .iter()
                .map(|&g| dot(g, g))
                .fold(0., f64::max)
                .sqrt();
            if gradient.iter().flatten().any(|v| !v.is_finite()) {
                return ("nonfinite_gradient", iterations);
            }
            if maximum * self.objective.scale < 1e-8 {
                return ("converged", iterations);
            }
            for g in &mut gradient {
                for v in g {
                    *v *= self.objective.scale * 0.05 / maximum;
                }
            }
            match self.line_search(points, &gradient, current, stop) {
                Step::Accepted(proposed, value) => {
                    *points = proposed;
                    current = value;
                    iterations += 1;
                }
                Step::Rejected => return ("no_descent_step", iterations),
                Step::Stopped => return ("time_limit", iterations),
            }
        }
        ("step_limit", iterations)
    }

    /// Differentiate the corner objective; tied maxima share their subgradient.
    fn gradient(&self, points: &[Point64], stop: &impl Fn() -> bool) -> Option<Vec<Point64>> {
        let objective = self.objective;
        let mut corners = Vec::with_capacity(4 * self.faces.len());
        let mut maximum = 0_f64;
        for face in self.faces {
            if stop() {
                return None;
            }
            for i in 0..4 {
                let ids = [face[i], face[(i + 1) % 4], face[(i + 3) % 4]];
                let u = sub(points[ids[1]], points[ids[0]]);
                let v = sub(points[ids[2]], points[ids[0]]);
                let area = dot(cross(u, v), objective.normal);
                let root = (area * area + 4. * objective.regularization.powi(2)).sqrt();
                let denominator = if objective.regularization == 0. {
                    area
                } else if area >= 0. {
                    0.5 * (area + root)
                } else {
                    2. * objective.regularization.powi(2) / (root - area)
                };
                let value = objective.condition(u, v);
                let factor = value
                    / if objective.regularization == 0. {
                        area
                    } else {
                        root
                    };
                let (du_area, dv_area) = (cross(v, objective.normal), cross(objective.normal, u));
                let du: Point64 = std::array::from_fn(|a| u[a] / denominator - factor * du_area[a]);
                let dv: Point64 = std::array::from_fn(|a| v[a] / denominator - factor * dv_area[a]);
                corners.push((ids, value, du, dv));
                maximum = maximum.max(value);
            }
        }
        let tied = |value: f64| (value - maximum).abs() <= maximum.abs() * 1e-12;
        let ties = corners.iter().filter(|c| tied(c.1)).count();
        let mean = 1. / corners.len() as f64;
        let mut gradient = vec![[0.; 3]; points.len()];
        for (index, (ids, value, du, dv)) in corners.into_iter().enumerate() {
            if index % 256 == 0 && stop() {
                return None;
            }
            let weight = mean + if tied(value) { 0.1 / ties as f64 } else { 0. };
            for axis in 0..3 {
                gradient[ids[0]][axis] -= weight * (du[axis] + dv[axis]);
                gradient[ids[1]][axis] += weight * du[axis];
                gradient[ids[2]][axis] += weight * dv[axis];
            }
        }
        gradient[..self.boundary].fill([0.; 3]);
        for g in &mut gradient {
            let along = dot(*g, objective.normal);
            for (axis, value) in g.iter_mut().enumerate() {
                *value -= along * objective.normal[axis];
            }
        }
        Some(gradient)
    }

    /// Halves the scaled step up to 20 times. Each proposal is averaged with its
    /// reflections and keeps the rim fixed; the first one lowering the cost is accepted.
    fn line_search(
        &self,
        points: &[Point64],
        gradient: &[Point64],
        current: f64,
        stop: &impl Fn() -> bool,
    ) -> Step {
        for backtrack in 0..20 {
            if stop() {
                return Step::Stopped;
            }
            let fraction = 0.5_f64.powi(backtrack);
            let mut proposed: Vec<Point64> = points
                .iter()
                .zip(gradient)
                .map(|(p, g)| std::array::from_fn(|i| p[i] - g[i] * fraction))
                .collect();
            for (mapping, signs) in self.reflections {
                proposed = proposed
                    .iter()
                    .enumerate()
                    .map(|(i, p)| {
                        std::array::from_fn(|axis| {
                            (p[axis] + proposed[mapping[i]][axis] * signs[axis]) * 0.5
                        })
                    })
                    .collect();
            }
            proposed[..self.boundary].copy_from_slice(&points[..self.boundary]);
            let value = self.objective.cost(&proposed, self.faces);
            if value < current - 1e-9 {
                return Step::Accepted(proposed, value);
            }
        }
        Step::Rejected
    }
}

fn fit_points(
    boundary: usize,
    source: &[Point64],
    faces: &[Quad],
    reflections: &Reflections,
    steps: usize,
    stop: &impl Fn() -> bool,
) -> (Vec<Point64>, &'static str, usize) {
    let mut points = source.to_vec();
    let mut objective = Objective::new(source, faces);
    let mut current = objective.cost(&points, faces);
    // A fixed concave corner cannot satisfy the positive-corner objective. Keep
    // the original proposal available for ordinary geometric validation/ranking.
    let fixed_corner =
        !current.is_finite() && steps > 0 && objective.fixed_corner(source, faces, boundary);
    if !current.is_finite() && steps > 0 && !fixed_corner {
        objective.regularization = (objective.scale * objective.scale * 1e-5).max(1e-24);
        current = objective.cost(&points, faces);
    }
    let (mut status, iterations) = if !current.is_finite() {
        let status = if fixed_corner {
            "fixed_corner"
        } else {
            "objective_blocked"
        };
        (status, 0)
    } else {
        let fit = Fit {
            objective: &objective,
            faces,
            boundary,
            reflections,
        };
        fit.descend(&mut points, current, steps, stop)
    };
    if objective.regularization > 0. {
        objective.regularization = 0.;
        if !objective.cost(&points, faces).is_finite() {
            if status != "time_limit" {
                status = "untangle_limit";
            }
            points = source.to_vec();
        }
    }
    (points, status, iterations)
}

fn evaluate(
    boundary: usize,
    source: &[Point64],
    faces: Vec<Quad>,
    reflections: &Reflections,
    steps: usize,
    stop: &impl Fn() -> bool,
) -> Candidate {
    let points = fit_points(boundary, source, &faces, reflections, steps, stop).0;
    Candidate { points, faces }
}

fn compound_groups(
    edits: &[Edit],
    symmetry: &Reflections,
    deadline: Option<Instant>,
) -> Result<Vec<Vec<usize>>, Error> {
    let lookup: BTreeMap<_, _> = edits
        .iter()
        .enumerate()
        .map(|(i, e)| ((e.removed, e.inserted), i))
        .collect();
    let mut seen = BTreeSet::new();
    let mut groups = Vec::new();
    for index in 0..edits.len() {
        check_total(deadline)?;
        let mut pending = vec![index];
        let mut orbit = BTreeSet::from([index]);
        let mut complete = true;
        let mut cursor = 0;
        while cursor < pending.len() && complete {
            check_total(deadline)?;
            let edit = &edits[pending[cursor]];
            cursor += 1;
            for (mapping, _) in symmetry {
                let removed = edge(mapping[edit.removed[0]], mapping[edit.removed[1]]);
                let inserted = edge(mapping[edit.inserted[0]], mapping[edit.inserted[1]]);
                let Some(&other) = lookup.get(&(removed, inserted)) else {
                    complete = false;
                    break;
                };
                if orbit.insert(other) {
                    pending.push(other);
                }
            }
        }
        let group: Vec<_> = orbit.into_iter().collect();
        if !complete || !seen.insert(group.clone()) {
            continue;
        }
        let mut touched = BTreeSet::new();
        let mut inserted = BTreeSet::new();
        if group.iter().all(|&i| {
            edits[i].faces.iter().all(|&f| touched.insert(f)) && inserted.insert(edits[i].inserted)
        }) {
            groups.push(group);
        }
    }
    Ok(groups)
}

fn budget_deadline(seconds: Option<f64>) -> Result<Option<Instant>, Error> {
    crate::budget::deadline(Instant::now(), seconds, "Rotation budget is out of range")
}

/// One immutable source and rotation orbit index, reused across parallel windows.
/// Overlapping reflected edits are deliberately outside this disjoint move family.
struct RotationSource {
    boundary: usize,
    points: Vec<Point64>,
    faces: Vec<Quad>,
    symmetry: Reflections,
    edits: Vec<Edit>,
    groups: Vec<Vec<usize>>,
}

impl RotationSource {
    fn new(
        boundary: usize,
        points: Vec<Point64>,
        faces: Vec<Quad>,
        masks: &[u8],
        seconds: Option<f64>,
    ) -> Result<Self, Error> {
        let deadline = budget_deadline(seconds)?;
        check_total(deadline)?;
        if boundary < 3
            || boundary > points.len()
            || faces.is_empty()
            || masks.iter().any(|m| *m > 7)
            || points.iter().flatten().any(|v| !v.is_finite())
            || faces.iter().any(|f| {
                f.iter().any(|v| *v >= points.len()) || f.iter().collect::<BTreeSet<_>>().len() != 4
            })
        {
            return Err(Error::Invalid("Invalid compound rotation source"));
        }
        let polygons: Vec<_> = faces.iter().map(|f| f.to_vec()).collect();
        let maps = crate::reflection::maps(
            &points,
            &polygons,
            masks,
            crate::reflection::MIRROR_DISTANCE,
            deadline.map(|d| d.saturating_duration_since(Instant::now()).as_secs_f64()),
        )?;
        let valid = maps.as_ref().is_some_and(|maps| {
            maps.iter().all(|m| {
                (0..points.len()).all(|i| m[m[i]] == i && (i < boundary) == (m[i] < boundary))
            })
        });
        let symmetry: Reflections = maps
            .unwrap_or_default()
            .into_iter()
            .zip(masks)
            .map(|(mapping, mask)| {
                (
                    mapping,
                    std::array::from_fn(|axis| if mask & (1 << axis) != 0 { -1. } else { 1. }),
                )
            })
            .collect();
        let edits = if valid {
            rotations(&faces, deadline)?
        } else {
            Vec::new()
        };
        let groups = compound_groups(&edits, &symmetry, deadline)?;
        check_total(deadline)?;
        Ok(Self {
            boundary,
            points,
            faces,
            symmetry,
            edits,
            groups,
        })
    }

    fn fit(&self, steps: usize, seconds: Option<f64>) -> Result<Vec<Point64>, Error> {
        let deadline = budget_deadline(seconds)?;
        check_total(deadline)?;
        let points = fit_points(
            self.boundary,
            &self.points,
            &self.faces,
            &self.symmetry,
            steps,
            &|| expired(deadline),
        )
        .0;
        check_total(deadline)?;
        Ok(points)
    }

    fn evaluate(&self, index: usize, steps: usize, stop: &impl Fn() -> bool) -> Candidate {
        self.compose(&[index], steps, stop)
    }

    /// The moves of `order` that can be applied together, kept in that priority order.
    ///
    /// A move joins when none of its faces is already rewritten and none of its inserted
    /// edges is already inserted. Each move was indexed against the unchanged source, so
    /// those two conditions keep every rewritten quad pair and every new edge distinct.
    fn select(&self, order: &[usize]) -> Vec<usize> {
        let mut faces = BTreeSet::new();
        let mut inserted = BTreeSet::new();
        let mut chosen = Vec::new();
        for &index in order {
            let group = &self.groups[index];
            if group.iter().all(|&row| {
                let edit = &self.edits[row];
                edit.faces.iter().all(|face| !faces.contains(face))
                    && !inserted.contains(&edit.inserted)
            }) {
                for &row in group {
                    faces.extend(self.edits[row].faces);
                    inserted.insert(self.edits[row].inserted);
                }
                chosen.push(index);
            }
        }
        chosen
    }

    /// Apply every listed move to the source and fit the result once.
    ///
    /// The caller supplies a nonempty list that `select` would keep whole.
    fn compose(&self, chosen: &[usize], steps: usize, stop: &impl Fn() -> bool) -> Candidate {
        let mut changed = self.faces.clone();
        for &index in chosen {
            for &row in &self.groups[index] {
                let edit = &self.edits[row];
                for i in 0..2 {
                    changed[edit.faces[i]] = edit.quads[i];
                }
            }
        }
        evaluate(
            self.boundary,
            &self.points,
            changed,
            &self.symmetry,
            steps,
            stop,
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn descent_improves_interior_and_keeps_rim() {
        // An off-center interior vertex must improve; boundary points remain exact.
        let source = vec![
            [0., 0., 0.],
            [1., 0., 0.],
            [2., 0., 0.],
            [2., 1., 0.],
            [2., 2., 0.],
            [1., 2., 0.],
            [0., 2., 0.],
            [0., 1., 0.],
            [1.4, 0.7, 0.],
        ];
        let faces = vec![[0, 1, 8, 7], [1, 2, 3, 8], [8, 3, 4, 5], [7, 8, 5, 6]];
        let fitted = evaluate(8, &source, faces, &Vec::new(), 100, &|| false);
        assert_eq!(&fitted.points[..8], &source[..8]);
        let distance = |p: Point64| (p[0] - 1.).hypot(p[1] - 1.);
        assert!(distance(fitted.points[8]) < distance(source[8]) * 0.1);
    }

    #[test]
    fn analytic_gradient_matches_central_difference() {
        let faces = vec![[0, 1, 2, 3]];
        for scale in [1e-5, 1., 1e5] {
            for regularized in [false, true] {
                let mut points = vec![[0., 0., 0.], [2., 0.1, 0.], [1.7, 1.3, 0.], [-0.2, 0.8, 0.]];
                for p in &mut points {
                    for v in p {
                        *v *= scale;
                    }
                }
                let mut objective = Objective::new(&points, &faces);
                if regularized {
                    objective.regularization = scale * scale * 0.1;
                    points[2][1] = -scale;
                }
                let fit = Fit {
                    objective: &objective,
                    faces: &faces,
                    boundary: 0,
                    reflections: &Vec::new(),
                };
                let actual = fit.gradient(&points, &|| false).unwrap();
                let epsilon = scale * 1e-6;
                for vertex in 0..points.len() {
                    for axis in 0..3 {
                        let original = points[vertex][axis];
                        points[vertex][axis] = original + epsilon;
                        let above = objective.cost(&points, &faces);
                        points[vertex][axis] = original - epsilon;
                        let below = objective.cost(&points, &faces);
                        points[vertex][axis] = original;
                        let expected = (above - below) / (2. * epsilon);
                        assert!((actual[vertex][axis] - expected).abs() * scale < 1e-5);
                    }
                }
            }
        }
    }
}
