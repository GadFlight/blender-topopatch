// SPDX-License-Identifier: CC0-1.0
//! Retained bidirectional surface projection, with a lazy visible-whole-source fallback.
use crate::vector::{mathutils_dot as dot, mathutils_length as length, sub};
use crate::{
    Point,
    budget::Budget,
    errors::Error,
    mesh_input::{MeshInput, Topology, read},
};
use pyo3::{buffer::PyBuffer, prelude::*};
use rayon::prelude::*;
use std::sync::{Arc, Mutex};

impl SurfaceProjector {
    pub(crate) fn distance(&self) -> f64 {
        f64::from(self.distance)
    }
}

#[cfg(test)]
#[path = "../../tests/native_triangle_distance.rs"]
mod distance_tests;

enum Faces {
    Mesh(Arc<Topology>),
    Packed(Vec<i32>, Vec<i32>),
}
impl Faces {
    fn vertices(&self, face: usize) -> &[i32] {
        match self {
            Self::Mesh(topology) => topology.face_vertices(face),
            Self::Packed(offsets, corners) => {
                &corners[offsets[face] as usize..offsets[face + 1] as usize]
            }
        }
    }

    fn arrays(&self) -> (&[i32], &[i32]) {
        match self {
            Self::Mesh(t) => (&t.offsets, &t.corners),
            Self::Packed(a, b) => (a, b),
        }
    }
}
struct Source {
    points: Arc<Vec<f32>>,
    faces: Faces,
    hidden: Vec<bool>,
}
impl Source {
    fn point(&self, v: usize) -> Point {
        self.points[v * 3..v * 3 + 3].try_into().unwrap()
    }
    fn triangles(
        &self,
        faces: impl Iterator<Item = usize>,
        budget: &Budget,
    ) -> Result<Vec<[usize; 3]>, Error> {
        let mut result = Vec::new();
        for f in faces {
            budget.check()?;
            if self.hidden[f] {
                continue;
            }
            let rows = self.faces.vertices(f);
            let points: Vec<_> = rows.iter().map(|&v| self.point(v as usize)).collect();
            result.extend(
                crate::tessellation::polygon_checked(&points, &|| budget.check())?
                    .into_iter()
                    .map(|tri| tri.map(|i| rows[i] as usize)),
            );
        }
        Ok(result)
    }
}
struct Node {
    min: Point,
    max: Point,
    range: std::ops::Range<usize>,
    children: Option<(usize, usize)>,
}
struct Tree {
    triangles: Vec<[usize; 3]>,
    nodes: Vec<Node>,
}

/// Retained triangle distance queries for noncircular Dome border guides.
pub(crate) struct TriangleDistance {
    source: Source,
    tree: Tree,
}

/// Closest donor-face positions for Blender's vertex and corner interpolation.
#[pyfunction]
pub(crate) fn attribute_samples(
    py: Python<'_>,
    points: PyBuffer<f32>,
    offsets: PyBuffer<i32>,
    corners: PyBuffer<i32>,
    queries: PyBuffer<f32>,
    preferred: PyBuffer<i32>,
    selected: Option<Vec<usize>>,
) -> PyResult<(Vec<usize>, Vec<Point>)> {
    let points = read(py, points, 3)?;
    let offsets = read(py, offsets, 1)?;
    let corners = read(py, corners, 1)?;
    let queries = read(py, queries, 3)?;
    let preferred = read(py, preferred, 1)?;
    let points = points.as_chunks::<3>().0;
    let queries = queries.as_chunks::<3>().0;
    if offsets.len() < 2
        || offsets.first() != Some(&0)
        || offsets.last().copied() != i32::try_from(corners.len()).ok()
        || offsets
            .windows(2)
            .any(|w| i64::from(w[1]) - i64::from(w[0]) < 3)
        || corners.iter().any(|&v| v < 0 || v as usize >= points.len())
        || queries.iter().flatten().any(|v| !v.is_finite())
        || preferred.len() != queries.len()
        || preferred
            .iter()
            .any(|&f| f < 0 || f as usize >= offsets.len() - 1)
        || selected
            .as_ref()
            .is_some_and(|rows| rows.iter().any(|&f| f >= offsets.len() - 1))
    {
        return Err(Error::Invalid("Invalid attribute surface input").into());
    }
    py.detach(|| -> Result<_, Error> {
        let budget = Budget::start(None);
        let mut triangles = Vec::new();
        let mut owners = Vec::new();
        let mut ranges = vec![0..0; offsets.len() - 1];
        for face in selected.unwrap_or_else(|| (0..offsets.len() - 1).collect()) {
            let start = triangles.len();
            let polygon: Vec<_> = corners[offsets[face] as usize..offsets[face + 1] as usize]
                .iter()
                .map(|&v| points[v as usize])
                .collect();
            for tri in crate::tessellation::polyfill_checked(&polygon, &|| Ok(()))? {
                triangles.push(tri.map(|v| polygon[v]));
                owners.push(face);
            }
            ranges[face] = start..triangles.len();
        }
        let tree = TriangleDistance::new(triangles, &budget)?;
        let hits = queries
            .par_iter()
            .zip(&preferred)
            .map(|(&point, &preferred)| {
                let (mut sample, triangle, mut distance) = tree.nearest(point, &budget)?;
                let mut face = owners[triangle[0] / 3];
                let preferred = preferred as usize;
                let tolerance = f64::from(point.iter().map(|p| p.abs()).fold(0., f32::max))
                    * f64::from(8. * f32::EPSILON);
                if preferred != face {
                    // At shared edges preserve the existing centroid preference.
                    let best = ranges[preferred]
                        .clone()
                        .map(|index| {
                            let tri = std::array::from_fn(|v| tree.source.point(3 * index + v));
                            let hit = closest_triangle(point, tri);
                            let delta = sub(hit, point);
                            (hit, f64::from(crate::vector::dot(delta, delta).sqrt()))
                        })
                        .min_by(|a, b| a.1.total_cmp(&b.1));
                    if let Some((hit, gap)) = best
                        && gap <= distance + tolerance
                    {
                        sample = hit;
                        distance = gap;
                        face = preferred;
                    }
                }
                Ok((face, if distance <= tolerance { point } else { sample }))
            })
            .collect::<Result<Vec<_>, Error>>()?;
        Ok(hits.into_iter().unzip())
    })
    .map_err(Into::into)
}

/// The nearest point, its triangle, the distance and every triangle as near.
type Tied = (Point, [usize; 3], f64, Vec<[usize; 3]>);

/// Relative distance within which nearest surface points tie (`NEAR_TIE` in Python).
const NEAR_TIE: f64 = 1e-6;
/// Tied points must be separate minima: no nearer point within this fraction of the
/// distance (`NEAR_SEPARATION` in Python).
const NEAR_SEPARATION: f64 = 1e-2;
/// Coordinates of tied points within this fraction of the distance compare equal
/// (`NEAR_NOISE` in Python).
const NEAR_NOISE: f64 = 1e-4;

impl TriangleDistance {
    pub(crate) fn new(triangles: Vec<[Point; 3]>, budget: &Budget) -> Result<Self, Error> {
        if triangles.is_empty()
            || triangles.len() > i32::MAX as usize / 3
            || triangles.iter().flatten().flatten().any(|v| !v.is_finite())
        {
            return Err(Error::Invalid("Invalid triangle distance source"));
        }
        let count = triangles.len();
        let points = triangles.into_iter().flatten().flatten().collect();
        let source = Source {
            points: Arc::new(points),
            faces: Faces::Packed(
                (0..=count).map(|i| (3 * i) as i32).collect(),
                (0..3 * count).map(|i| i as i32).collect(),
            ),
            hidden: vec![false; count],
        };
        let tree = Tree::build(
            &source,
            (0..count).map(|i| [3 * i, 3 * i + 1, 3 * i + 2]).collect(),
            budget,
        )?;
        Ok(Self { source, tree })
    }
    pub(crate) fn from_mesh(
        mesh: &MeshInput,
        faces: Vec<usize>,
        budget: &Budget,
    ) -> Result<Self, Error> {
        if faces.iter().any(|&f| f >= mesh.topology.offsets.len() - 1) {
            return Err(Error::Invalid("Invalid nearest surface faces"));
        }
        let source = Source {
            points: mesh.positions.clone(),
            faces: Faces::Mesh(mesh.topology.clone()),
            hidden: vec![false; mesh.topology.offsets.len() - 1],
        };
        let mut triangles = Vec::new();
        for face in faces {
            budget.check()?;
            let rows = source.faces.vertices(face);
            let points: Vec<_> = rows.iter().map(|&v| source.point(v as usize)).collect();
            triangles.extend(
                crate::tessellation::polyfill_checked(&points, &|| budget.check())?
                    .into_iter()
                    .map(|triangle| triangle.map(|i| rows[i] as usize)),
            );
        }
        if triangles.is_empty() {
            return Err(Error::Invalid("Empty nearest surface"));
        }
        let tree = Tree::build(&source, triangles, budget)?;
        Ok(Self { source, tree })
    }
    pub(crate) fn distance(&self, point: Point, budget: &Budget) -> Result<f64, Error> {
        self.closest(point, budget, false)
            .map(|(_, _, distance)| distance)
    }
    /// First hit on a section ray, using the same triangulation as nearest-surface fitting.
    pub(crate) fn ray_point(
        &self,
        origin: Point,
        direction: Point,
        reach: f32,
        budget: &Budget,
        stack: &mut Vec<(usize, f32)>,
    ) -> Result<Option<Point>, Error> {
        budget.check()?;
        Ok(self
            .tree
            .ray(&self.source, origin, direction, reach, budget, stack)?
            .map(|d| std::array::from_fn(|k| origin[k] + direction[k] * d)))
    }
    /// The nearest surface point, its triangle and distance, or the largest separate point
    /// as near.
    ///
    /// Below a curved or creased surface several separate points can be equally near, and
    /// each spatial tree picks a different one. Candidates are the triangles' closest points
    /// within `NEAR_TIE` of the nearest distance that are the nearest within
    /// `NEAR_SEPARATION` of the distance around them; points beside one minimum are not
    /// ties. Of those this takes the largest x, then y, then z, coordinates within
    /// `NEAR_NOISE` of the distance counting as equal, as Python's `surface_nearest.nearest_point` does.
    pub(crate) fn nearest(
        &self,
        point: Point,
        budget: &Budget,
    ) -> Result<(Point, [usize; 3], f64), Error> {
        self.nearest_tied(point, budget)
            .map(|(hit, face, distance, _)| (hit, face, distance))
    }
    pub(crate) fn nearest_normal(&self, point: Point, budget: &Budget) -> Result<Point, Error> {
        self.normal_and_gap(point, budget).map(|(normal, _)| normal)
    }

    pub(crate) fn normal_and_gap(
        &self,
        point: Point,
        budget: &Budget,
    ) -> Result<(Point, f64), Error> {
        let (_, triangle, gap) = self.nearest(point, budget)?;
        let [a, b, c] = triangle.map(|v| self.source.point(v));
        Ok((
            crate::vector::cross(crate::vector::sub(b, a), crate::vector::sub(c, a)),
            gap,
        ))
    }

    /// The nearest distance alone, which every tied point shares.
    pub(crate) fn gap(&self, point: Point, budget: &Budget) -> Result<f64, Error> {
        self.closest(point, budget, true)
            .map(|(_, _, distance)| distance)
    }
    /// `nearest`, with every triangle whose closest point lies within `NEAR_TIE` of the
    /// nearest distance (`surface_nearest.nearest_tied` in Python).
    pub(crate) fn nearest_tied(&self, point: Point, budget: &Budget) -> Result<Tied, Error> {
        // Blender BVH compares squared distances in float32. Dome's distance-only
        // caller above retains its established mathutils accumulation contract.
        self.tied_with_margin(point, budget, 0.)
    }

    /// A nearly tangent smoothing step can land on the bisector of a crease.
    /// One coordinate ulp can exceed the relative tolerance of its tiny gap.
    pub(crate) fn project_step(&self, point: Point, budget: &Budget) -> Result<Point, Error> {
        let margin = point.into_iter().map(f32::abs).fold(0., f32::max) * f32::EPSILON;
        self.tied_with_margin(point, budget, f64::from(margin))
            .map(|v| v.0)
    }

    fn tied_with_margin(&self, point: Point, budget: &Budget, margin: f64) -> Result<Tied, Error> {
        let mut near = Vec::new();
        let (mut hit, mut face, distance) =
            self.closest_with(point, budget, true, Some(&mut near), margin)?;
        // Mirror-image minima differ by rounding in the coordinates that should be equal.
        let noise = distance * NEAR_NOISE;
        let larger = |a: Point, b: Point| {
            a.iter()
                .zip(b)
                .map(|(&x, y)| f64::from(x) - f64::from(y))
                .find(|difference| difference.abs() > noise)
                .is_some_and(|difference| difference > 0.)
        };
        let radius = distance * NEAR_SEPARATION;
        for &(spot, gap, triangle) in &near {
            if larger(spot, hit)
                && !near
                    .iter()
                    .any(|&(other, closer, _)| closer < gap && length(sub(other, spot)) <= radius)
            {
                hit = spot;
                face = triangle;
            }
        }
        let tied = near.into_iter().map(|(_, _, triangle)| triangle).collect();
        Ok((hit, face, distance, tied))
    }
    fn closest(
        &self,
        point: Point,
        budget: &Budget,
        rounded: bool,
    ) -> Result<(Point, [usize; 3], f64), Error> {
        self.closest_with(point, budget, rounded, None, 0.)
    }
    /// `closest`, also gathering into `ties` every triangle's closest point within
    /// `NEAR_TIE` of the nearest distance, with its squared distance, in the same walk:
    /// it only stops pruning nodes that lie within that margin of the best so far.
    fn closest_with(
        &self,
        point: Point,
        budget: &Budget,
        rounded: bool,
        mut ties: Option<&mut Vec<(Point, f64, [usize; 3])>>,
        margin: f64,
    ) -> Result<(Point, [usize; 3], f64), Error> {
        let slack = if ties.is_some() {
            (1. + NEAR_TIE) * (1. + NEAR_TIE)
        } else {
            1.
        };
        thread_local! {
            // Nodes still to visit, with the lower bound computed when they were pushed.
            static STACK: std::cell::RefCell<Vec<(usize, f64)>> =
                const { std::cell::RefCell::new(Vec::new()) };
        }
        let limit = |squared: f64| {
            if margin == 0. {
                squared * slack
            } else {
                let gap = squared.sqrt();
                (gap + (gap * NEAR_TIE).max(margin.min(gap * 1e-3))).powi(2)
            }
        };
        let mut best = f64::INFINITY;
        let mut threshold = f64::INFINITY;
        let mut hit = [0.; 3];
        let mut face = [0; 3];
        let mut best_leaf = 0;
        let lower_bound = |index: usize| {
            let node = &self.tree.nodes[index];
            let offsets: Point = std::array::from_fn(|a| {
                (node.min[a] - point[a]).max(0.).max(point[a] - node.max[a])
            });
            if rounded {
                f64::from(crate::vector::dot(offsets, offsets))
            } else {
                offsets.iter().map(|&v| f64::from(v).powi(2)).sum()
            }
        };
        STACK.with_borrow_mut(|stack| {
            stack.clear();
            stack.push((0, lower_bound(0)));
            let mut visits = 0usize;
            while let Some((index, lower)) = stack.pop() {
                if visits.is_multiple_of(256) {
                    budget.check()?;
                }
                visits += 1;
                if lower > threshold {
                    continue;
                }
                let node = &self.tree.nodes[index];
                if let Some((a, b)) = node.children {
                    // Visit the nearer child first; ties retain the previous right-first order.
                    let (a, b) = ((a, lower_bound(a)), (b, lower_bound(b)));
                    stack.extend(if a.1 < b.1 { [b, a] } else { [a, b] });
                    continue;
                }
                for triangle in &self.tree.triangles[node.range.clone()] {
                    let nearest = closest_triangle(point, triangle.map(|v| self.source.point(v)));
                    let offset = sub(nearest, point);
                    let distance = if rounded {
                        f64::from(crate::vector::dot(offset, offset))
                    } else {
                        dot(offset, offset)
                    };
                    // Nodes are stored left-first. The former right-first walk preferred the
                    // higher leaf index on distance ties, then the first triangle in that leaf.
                    if let Some(ties) = ties.as_deref_mut()
                        && distance <= threshold
                    {
                        ties.push((nearest, distance, *triangle));
                    }
                    if distance < best || distance == best && best.is_finite() && index > best_leaf
                    {
                        best = distance;
                        threshold = limit(best);
                        best_leaf = index;
                        hit = nearest;
                        face = *triangle;
                    }
                }
            }
            Ok::<_, Error>(())
        })?;
        if let Some(ties) = ties {
            ties.retain(|tie| tie.1 <= threshold);
        }
        Ok((
            hit,
            face,
            if rounded {
                f64::from((best as f32).sqrt())
            } else {
                best.sqrt()
            },
        ))
    }
}

pub(crate) fn closest_triangle(p: Point, [a, b, c]: [Point; 3]) -> Point {
    use crate::vector::dot;
    let add_scaled = |a: Point, b: Point, t: f32| std::array::from_fn(|i| a[i] + b[i] * t);
    let (ab, ac, ap) = (sub(b, a), sub(c, a), sub(p, a));
    let cross = crate::vector::cross(ab, ac);
    if dot(cross, cross) == 0. {
        return [(a, b), (b, c), (c, a)]
            .map(|(a, b)| {
                let edge = sub(b, a);
                let square = dot(edge, edge);
                add_scaled(
                    a,
                    edge,
                    if square > 0. {
                        (dot(sub(p, a), edge) / square).clamp(0., 1.)
                    } else {
                        0.
                    },
                )
            })
            .into_iter()
            .min_by(|&a, &b| dot(sub(p, a), sub(p, a)).total_cmp(&dot(sub(p, b), sub(p, b))))
            .unwrap();
    }
    let (d1, d2) = (dot(ab, ap), dot(ac, ap));
    if d1 <= 0. && d2 <= 0. {
        return a;
    }
    let bp = sub(p, b);
    let (d3, d4) = (dot(ab, bp), dot(ac, bp));
    if d3 >= 0. && d4 <= d3 {
        return b;
    }
    let vc = d1 * d4 - d3 * d2;
    if vc <= 0. && d1 >= 0. && d3 <= 0. {
        return add_scaled(a, ab, d1 / (d1 - d3));
    }
    let cp = sub(p, c);
    let (d5, d6) = (dot(ab, cp), dot(ac, cp));
    if d6 >= 0. && d5 <= d6 {
        return c;
    }
    let vb = d5 * d2 - d1 * d6;
    if vb <= 0. && d2 >= 0. && d6 <= 0. {
        return add_scaled(a, ac, d2 / (d2 - d6));
    }
    let va = d3 * d6 - d5 * d4;
    if va <= 0. && d4 - d3 >= 0. && d5 - d6 >= 0. {
        return add_scaled(b, sub(c, b), (d4 - d3) / ((d4 - d3) + (d5 - d6)));
    }
    let inverse = 1. / (va + vb + vc);
    add_scaled(add_scaled(a, ab, vb * inverse), ac, vc * inverse)
}
impl Tree {
    fn build(source: &Source, triangles: Vec<[usize; 3]>, budget: &Budget) -> Result<Self, Error> {
        let mut tree = Self {
            triangles,
            nodes: Vec::new(),
        };
        if !tree.triangles.is_empty() {
            tree.branch(source, 0, tree.triangles.len(), budget)?;
        }
        Ok(tree)
    }
    fn branch(
        &mut self,
        source: &Source,
        start: usize,
        end: usize,
        budget: &Budget,
    ) -> Result<usize, Error> {
        budget.check()?;
        let mut min = [f32::INFINITY; 3];
        let mut max = [f32::NEG_INFINITY; 3];
        for (i, tri) in self.triangles[start..end].iter().enumerate() {
            if i % 256 == 0 {
                budget.check()?
            }
            for &v in tri {
                let p = source.point(v);
                for k in 0..3 {
                    min[k] = min[k].min(p[k]);
                    max[k] = max[k].max(p[k]);
                }
            }
        }
        // Blender inflates every primitive bound by at least FLT_EPSILON, even
        // when callers request zero epsilon. Near-parallel rays need that margin.
        for axis in 0..3 {
            min[axis] -= f32::EPSILON;
            max[axis] += f32::EPSILON;
        }
        let row = self.nodes.len();
        self.nodes.push(Node {
            min,
            max,
            range: start..end,
            children: None,
        });
        if end - start > 8 {
            let axis = (0..3)
                .max_by(|&a, &b| (max[a] - min[a]).total_cmp(&(max[b] - min[b])))
                .unwrap();
            let middle = (start + end) / 2;
            self.triangles[start..end].select_nth_unstable_by(middle - start, |a, b| {
                let center =
                    |tri: &[usize; 3]| tri.iter().map(|&v| source.point(v)[axis]).sum::<f32>();
                center(a).total_cmp(&center(b)).then(a.cmp(b))
            });
            let a = self.branch(source, start, middle, budget)?;
            let b = self.branch(source, middle, end, budget)?;
            self.nodes[row].children = Some((a, b));
        }
        Ok(row)
    }
    fn ray(
        &self,
        source: &Source,
        origin: Point,
        direction: Point,
        reach: f32,
        budget: &Budget,
        stack: &mut Vec<(usize, f32)>,
    ) -> Result<Option<f32>, Error> {
        if self.nodes.is_empty() {
            return Ok(None);
        }
        // Blender's BVH uses a finite inverse for parallel rays. Preserve its
        // exact-boundary convention as well as its triangle intersection math.
        let inverse: Point = std::array::from_fn(|k| {
            if direction[k].abs() < f32::EPSILON {
                f32::MAX
            } else {
                1. / direction[k]
            }
        });
        // The slab interval's entry distance, or None when the ray misses the box
        // whatever the best hit. A node is skipped when that entry lies beyond the best hit.
        let entry = |row: usize| {
            let node = &self.nodes[row];
            let mut near = 0f32;
            let mut far = f32::INFINITY;
            for k in 0..3 {
                let a = (node.min[k] - origin[k]) * inverse[k];
                let b = (node.max[k] - origin[k]) * inverse[k];
                near = near.max(a.min(b));
                far = far.min(a.max(b));
            }
            (far >= near).then_some(near)
        };
        stack.clear();
        let mut best = reach;
        stack.extend(entry(0).map(|near| (0, near)));
        let mut found = false;
        let mut visits = 0;
        while let Some((row, near)) = stack.pop() {
            visits += 1;
            if visits % 256 == 0 {
                budget.check()?
            }
            if best < near {
                continue;
            }
            let node = &self.nodes[row];
            if let Some((a, b)) = node.children {
                // The nearer child is visited first, so the best hit shrinks sooner. The
                // result is the least distance found, whatever the order.
                let (a, b) = (
                    entry(a).map(|near| (a, near)),
                    entry(b).map(|near| (b, near)),
                );
                let (first, second) = match (a, b) {
                    (Some(x), Some(y)) if y.1 < x.1 => (Some(y), Some(x)),
                    pair => pair,
                };
                stack.extend(second.into_iter().chain(first));
                continue;
            }
            for tri in &self.triangles[node.range.clone()] {
                if let Some(t) = ray_triangle(origin, direction, tri.map(|v| source.point(v)))
                    && t < best
                {
                    best = t;
                    found = true;
                }
            }
        }
        Ok(found.then_some(best))
    }
    fn hit(
        &self,
        source: &Source,
        origin: Point,
        normal: Point,
        reach: f32,
        budget: &Budget,
        stack: &mut Vec<(usize, f32)>,
    ) -> Result<Option<Point>, Error> {
        let positive = self.ray(source, origin, normal, reach, budget, stack)?;
        // The negative hit is chosen only when strictly nearer than the positive one.
        let negative = self.ray(
            source,
            origin,
            normal.map(|v| -v),
            positive.unwrap_or(reach),
            budget,
            stack,
        )?;
        let offset = match (positive, negative) {
            (Some(a), Some(b)) => {
                if a <= b {
                    a
                } else {
                    -b
                }
            }
            (Some(a), None) => a,
            (None, Some(b)) => -b,
            (None, None) => return Ok(None),
        };
        Ok(Some(std::array::from_fn(|i| {
            origin[i] + normal[i] * offset
        })))
    }
}
fn ray_triangle(origin: Point, d: Point, tri: [Point; 3]) -> Option<f32> {
    // Match Blender's watertight f32 ray/triangle arithmetic, including edge hits.
    let kz = (0..3)
        .max_by(|&a, &b| d[a].abs().total_cmp(&d[b].abs()))
        .unwrap();
    let (mut kx, mut ky) = ((kz + 1) % 3, (kz + 2) % 3);
    if d[kz] < 0. {
        std::mem::swap(&mut kx, &mut ky)
    }
    let inv = 1. / d[kz];
    let (sx, sy) = (d[kx] * inv, d[ky] * inv);
    let [a, b, c] = tri.map(|p| sub(p, origin));
    let shear = |p: Point| (p[kx] - sx * p[kz], p[ky] - sy * p[kz]);
    let ((ax, ay), (bx, by), (cx, cy)) = (shear(a), shear(b), shear(c));
    let (u, v, w) = (cx * by - cy * bx, ax * cy - ay * cx, bx * ay - by * ax);
    if (u < 0. || v < 0. || w < 0.) && (u > 0. || v > 0. || w > 0.) {
        return None;
    }
    let det = u + v + w;
    if det == 0. || !det.is_finite() {
        return None;
    }
    let t = (u * a[kz] + v * b[kz] + w * c[kz]) * inv;
    if t.is_sign_negative() != det.is_sign_negative() && t != 0. {
        return None;
    }
    Some(t * (1. / det))
}
#[derive(Clone)]
pub(crate) struct SurfaceProjector(Arc<ProjectorData>);
type Projection = (Vec<Point>, usize, usize);
impl std::ops::Deref for SurfaceProjector {
    type Target = ProjectorData;
    fn deref(&self) -> &Self::Target {
        &self.0
    }
}
pub(crate) struct ProjectorData {
    source: Source,
    local: Tree,
    whole: Mutex<Option<Arc<Tree>>>,
    pub(crate) normal: Point,
    distance: f32,
    /// The projection factor is 1: no proposal is out of reach by request.
    full_reach: bool,
    local_only: bool,
}
impl SurfaceProjector {
    pub(crate) fn full_reach(&self) -> bool {
        self.full_reach
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn mapped_expansion(
        &self,
        candidate: &crate::work_queue::Expanded,
        boundary: &[Point],
        strength: f32,
        masks: &[u8],
        tolerance: f64,
        partial: bool,
        budget: &Budget,
    ) -> Result<Option<(crate::work_queue::Expanded, usize)>, Error> {
        self.completed_expansion(
            candidate, boundary, strength, masks, tolerance, partial, budget,
        )
        .map(|result| result.map(|(candidate, missed, _)| (candidate, missed)))
    }
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn completed_expansion(
        &self,
        candidate: &crate::work_queue::Expanded,
        boundary: &[Point],
        strength: f32,
        masks: &[u8],
        tolerance: f64,
        partial: bool,
        budget: &Budget,
    ) -> Result<Option<(crate::work_queue::Expanded, usize, usize)>, Error> {
        self.completed_detailed(
            candidate, boundary, strength, masks, tolerance, partial, budget,
        )
        .map(|result| result.map(|(candidate, missed, outside, _)| (candidate, missed, outside)))
    }
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn completed_detailed(
        &self,
        candidate: &crate::work_queue::Expanded,
        boundary: &[Point],
        strength: f32,
        masks: &[u8],
        tolerance: f64,
        partial: bool,
        budget: &Budget,
    ) -> Result<Option<(crate::work_queue::Expanded, usize, usize, f32)>, Error> {
        let input = &candidate.input;
        if input.0 != boundary.len()
            || !strength.is_finite()
            || boundary.iter().flatten().any(|v| !v.is_finite())
        {
            return Err(Error::Invalid("Invalid projected candidate boundary"));
        }
        let (inside, missed, outside) =
            self.project_checked(&input.1[input.0..], strength, budget)?;
        projected_patch_detailed(
            candidate,
            boundary,
            inside,
            self.normal,
            masks,
            tolerance,
            partial,
            missed,
            budget,
        )
        .map(|result| {
            result.map(|(candidate, missed, fraction)| (candidate, missed, outside, fraction))
        })
    }
    #[allow(clippy::too_many_arguments)]
    fn prepare(
        points: Arc<Vec<f32>>,
        faces: Faces,
        hidden_vertices: Vec<u8>,
        hidden_faces: Vec<u8>,
        region: Vec<usize>,
        boundary: Vec<Point>,
        normal: Point,
        factor: f64,
        local_only: bool,
        seconds: Option<f64>,
    ) -> Result<Self, Error> {
        let (offsets, corners) = faces.arrays();
        if !points.len().is_multiple_of(3)
            || offsets.is_empty()
            || offsets[0] != 0
            || *offsets.last().unwrap() as usize != corners.len()
            || offsets.windows(2).any(|w| w[1] - w[0] < 3)
            || corners
                .iter()
                .any(|&v| v < 0 || v as usize >= points.len() / 3)
            || hidden_faces.len() + 1 != offsets.len()
            || hidden_vertices.len() != points.len() / 3
            || region.iter().any(|&f| f >= hidden_faces.len())
            || boundary.len() < 3
            || !factor.is_finite()
            || factor < 0.
            || !crate::budget::valid_seconds(seconds)
            || points
                .iter()
                .chain(boundary.iter().flatten())
                .chain(normal.iter())
                .any(|v| !v.is_finite())
            || length(normal) == 0.
        {
            return Err(Error::Invalid("Invalid surface projector input"));
        }
        let budget = Budget::start(seconds);
        budget.check()?;
        let hidden = (0..hidden_faces.len())
            .map(|f| {
                hidden_faces[f] != 0
                    || faces
                        .vertices(f)
                        .iter()
                        .any(|&v| hidden_vertices[v as usize] != 0)
            })
            .collect();
        let source = Source {
            points,
            faces,
            hidden,
        };
        let center = boundary
            .iter()
            .fold([0.; 3], |a, p| std::array::from_fn(|i| a[i] + p[i]))
            .map(|v| v / boundary.len() as f32);
        let mut depth = 0f64;
        for &f in &region {
            budget.check()?;
            for &v in source.faces.vertices(f) {
                depth = depth.max(dot(sub(source.point(v as usize), center), normal).abs());
            }
        }
        let distance = ((depth + length(sub(boundary[0], center)) * 0.05) * factor) as f32;
        if !distance.is_finite() {
            return Err(Error::Invalid("Nonfinite projection reach"));
        }
        let local = Tree::build(
            &source,
            source.triangles(region.into_iter(), &budget)?,
            &budget,
        )?;
        Ok(Self(Arc::new(ProjectorData {
            source,
            local,
            whole: Mutex::new(None),
            normal: crate::vector::mathutils_normalized(normal),
            distance,
            full_reach: factor == 1.,
            local_only,
        })))
    }
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn from_mesh(
        mesh: &MeshInput,
        hidden_vertices: Vec<u8>,
        hidden_faces: Vec<u8>,
        region: Vec<usize>,
        boundary: Vec<Point>,
        normal: Point,
        factor: f64,
        local_only: bool,
        seconds: Option<f64>,
    ) -> Result<Self, Error> {
        Self::prepare(
            mesh.positions.clone(),
            Faces::Mesh(mesh.topology.clone()),
            hidden_vertices,
            hidden_faces,
            region,
            boundary,
            normal,
            factor,
            local_only,
            seconds,
        )
    }
    pub(crate) fn project_checked(
        &self,
        points: &[Point],
        strength: f32,
        budget: &Budget,
    ) -> Result<(Vec<Point>, usize, usize), Error> {
        self.project_with_miss(points, strength, budget)
            .map(|(projection, _)| projection)
    }

    pub(crate) fn project_with_miss(
        &self,
        points: &[Point],
        strength: f32,
        budget: &Budget,
    ) -> Result<(Projection, Option<Point>), Error> {
        budget.check()?;
        if strength == 0. {
            return Ok(((points.to_vec(), 0, 0), None));
        }
        if self.distance == 0. {
            return Ok(((points.to_vec(), points.len(), 0), None));
        }
        let hits: Result<Vec<_>, Error> = points
            .par_iter()
            .map_init(
                || Vec::with_capacity(64),
                |stack, &p| {
                    budget.check()?;
                    self.local
                        .hit(&self.source, p, self.normal, self.distance, budget, stack)
                },
            )
            .collect();
        let mut hits = hits?;
        let mut outside = 0;
        if !self.local_only && hits.iter().any(Option::is_none) {
            let whole = {
                let mut whole = self.whole.lock().map_err(|_| Error::Panicked)?;
                if whole.is_none() {
                    let faces = self.source.hidden.len();
                    *whole = Some(Arc::new(Tree::build(
                        &self.source,
                        self.source.triangles(0..faces, budget)?,
                        budget,
                    )?));
                }
                whole.as_ref().unwrap().clone()
            };
            let count: Result<usize, Error> = hits
                .par_iter_mut()
                .zip(points)
                .map_init(
                    || Vec::with_capacity(64),
                    |stack, (hit, &p)| {
                        budget.check()?;
                        if hit.is_some() {
                            return Ok(0);
                        }
                        *hit = whole.hit(
                            &self.source,
                            p,
                            self.normal,
                            self.distance,
                            budget,
                            stack,
                        )?;
                        Ok(usize::from(hit.is_some()))
                    },
                )
                .sum();
            outside = count?;
        }
        let mut missed = 0;
        let mut example = None;
        let fitted = points
            .iter()
            .zip(hits)
            .map(|(&p, hit)| match hit {
                Some(h) => std::array::from_fn(|i| p[i] + (h[i] - p[i]) * strength),
                None => {
                    missed += 1;
                    example.get_or_insert(p);
                    p
                }
            })
            .collect();
        Ok(((fitted, missed, outside), example))
    }
}

/// Restore fixed points, reflect movable rows and validate one complete projected candidate.
#[allow(clippy::too_many_arguments)]
pub(crate) fn projected_patch_detailed(
    candidate: &crate::work_queue::Expanded,
    boundary: &[Point],
    inside: Vec<Point>,
    normal: Point,
    masks: &[u8],
    tolerance: f64,
    partial: bool,
    missed: usize,
    budget: &Budget,
) -> Result<Option<(crate::work_queue::Expanded, usize, f32)>, Error> {
    let input = &candidate.input;
    let Some(mut points) = projected_points(candidate, boundary, inside, masks, tolerance, budget)?
    else {
        return Ok(None);
    };
    let (_, mut checked) =
        crate::validation::checked_faces_owned(&points, input.2.clone(), Some(normal), budget)?;
    let mut fraction = 1.;
    if checked.is_none() && partial {
        let mut base = input.1.clone();
        base[..input.0].copy_from_slice(boundary);
        if let Some((blended, cycles, accepted)) =
            crate::concentric::blend(&base, &points, input.0, &input.2, normal, true, &|| {
                budget.check()
            })?
        {
            points = blended;
            fraction = accepted;
            (_, checked) =
                crate::validation::checked_faces_owned(&points, cycles, Some(normal), budget)?;
        }
        if checked.is_none() {
            // The general bounded path also checks a conservatively rejected base exactly.
            points = base;
            fraction = 0.;
            (_, checked) = crate::validation::checked_faces_owned(
                &points,
                input.2.clone(),
                Some(normal),
                budget,
            )?;
        }
    }
    let Some(faces) = checked else {
        return Ok(None);
    };
    let result = candidate.remapped(input.0, points, faces);
    // Later finishing reads these maps again through the result's cache.
    if !masks.is_empty() && result.reflection_maps(masks, tolerance, budget)?.is_none() {
        return Ok(None);
    }
    Ok(Some((result, missed, fraction)))
}

/// Internal relaxation target; face validity is checked after bounded backtracking.
fn projected_points(
    candidate: &crate::work_queue::Expanded,
    boundary: &[Point],
    inside: Vec<Point>,
    masks: &[u8],
    tolerance: f64,
    budget: &Budget,
) -> Result<Option<Vec<Point>>, Error> {
    let input = &candidate.input;
    let mut points = boundary.to_vec();
    points.extend(inside);
    let raw: Vec<_> = if masks.is_empty() {
        Vec::new()
    } else {
        input.1.iter().map(|p| p.map(f64::from)).collect()
    };
    let Some(maps) = candidate.reflection_maps(masks, tolerance, budget)? else {
        return Ok(None);
    };
    let mut visited = vec![false; points.len()];
    for i in input.0..points.len() {
        budget.check()?;
        if visited[i] {
            continue;
        }
        let mut orbit = vec![i];
        orbit.extend(maps.iter().map(|m| m[i]));
        if orbit.iter().any(|&v| v < input.0) {
            return Err(Error::Solve(
                "Surface projection would mix fixed and movable mirrored vertices.",
                0,
            ));
        }
        let representative = *orbit
            .iter()
            .min_by(|&&a, &&b| crate::vector::point_cmp(&raw[a], &raw[b]))
            .unwrap();
        let mut position = points[representative];
        for (&mask, mapping) in masks.iter().zip(maps.iter()) {
            if mapping[representative] == representative {
                for (axis, p) in position.iter_mut().enumerate() {
                    if mask & (1 << axis) != 0 {
                        *p = 0.;
                    }
                }
            }
        }
        points[representative] = position;
        visited[representative] = true;
        for (&mask, mapping) in masks.iter().zip(maps.iter()) {
            let v = mapping[representative];
            points[v] = std::array::from_fn(|axis| {
                if mask & (1 << axis) != 0 {
                    -position[axis]
                } else {
                    position[axis]
                }
            });
            visited[v] = true;
        }
    }
    Ok(Some(points))
}
