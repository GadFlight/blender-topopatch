// SPDX-License-Identifier: CC0-1.0
//! Retained bidirectional surface projection, with a lazy visible-whole-source fallback.
use crate::vector::{mathutils_dot as dot, mathutils_length as length, sub};
use crate::{
    Point,
    budget::Budget,
    errors::Error,
    mesh_input::{MeshInput, Topology},
};
use rayon::prelude::*;
use std::collections::HashMap;
use std::sync::{Arc, Mutex, OnceLock};

/// A tree node waiting to be visited, with the bound computed when it was pushed.
#[derive(Clone, Copy)]
pub struct NodeVisit<B> {
    node: usize,
    bound: B,
}

/// The nearest surface point to a query, its triangle and the distance to it.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Nearest {
    pub point: Point,
    pub triangle: [usize; 3],
    pub distance: f64,
}

/// The nearest surface point with every triangle whose closest point is as near.
#[derive(Clone, Debug, PartialEq)]
pub struct Tied {
    pub nearest: Nearest,
    pub tied: Vec<[usize; 3]>,
}

/// One triangle's closest point gathered by a search, with its squared distance.
#[derive(Clone, Copy)]
struct Candidate {
    point: Point,
    squared: f64,
    triangle: [usize; 3],
}

/// The best alignment of a normal with a nearest triangle, and the distance to them.
#[derive(Clone, Copy, Debug)]
pub struct AlignedGap {
    pub alignment: f64,
    pub gap: f64,
}

/// How far beyond the nearest distance [`TriangleDistance::closest_with`] gathers points.
#[derive(Clone, Copy)]
enum Reach {
    /// Within `NEAR_TIE`.
    Tie,
    /// Within `NEAR_TIE`, or the given margin when it is larger, capped at a thousandth.
    Step(f64),
    /// Within `NEAR_TIE` and `NEAR_NOISE`, plus the given absolute floor.
    Feature(f64),
    /// None: the walk ends at the first triangle no farther than this.
    Beyond(f64),
}

/// A measured point: its distance to the surface and the nearest triangle.
#[derive(Clone, Copy)]
struct Measured {
    distance: f64,
    triangle: [usize; 3],
}

#[derive(Clone)]
pub struct SurfaceProjector(Arc<ProjectorData>);

impl SurfaceProjector {
    pub fn distance(&self) -> f64 {
        f64::from(self.distance)
    }
}

#[derive(Clone)]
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

    fn arrays(&self) -> FaceArrays<'_> {
        match self {
            Self::Mesh(t) => FaceArrays {
                offsets: &t.offsets,
                corners: &t.corners,
            },
            Self::Packed(offsets, corners) => FaceArrays { offsets, corners },
        }
    }
}
/// Packed polygon rows: each face's start in `corners`, then every face's vertices.
struct FaceArrays<'a> {
    offsets: &'a [i32],
    corners: &'a [i32],
}
/// The traversal stack a ray query reuses between calls.
pub type RayStack = Vec<NodeVisit<f32>>;
#[derive(Clone)]
pub struct Source {
    points: Arc<Vec<f32>>,
    faces: Faces,
    hidden: Vec<bool>,
}
impl Source {
    pub fn point(&self, v: usize) -> Point {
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
pub struct Node {
    min: Point,
    max: Point,
    pub range: std::ops::Range<usize>,
    pub children: Option<(usize, usize)>,
}
pub struct Tree {
    pub triangles: Vec<[usize; 3]>,
    pub nodes: Vec<Node>,
}

/// Retained triangle distance queries for noncircular Dome border guides.
pub struct TriangleDistance {
    pub source: Source,
    pub tree: Tree,
}

/// A chosen closest point and the triangle it lies on.
struct Chosen {
    point: Point,
    triangle: [usize; 3],
}

/// Relative distance within which nearest surface points tie (`NEAR_TIE` in Python).
const NEAR_TIE: f64 = 1e-6;
/// Tied points must be separate minima: no nearer point within this fraction of the
/// distance (`NEAR_SEPARATION` in Python).
const NEAR_SEPARATION: f64 = 1e-2;
/// Coordinates of tied points within this fraction of the distance compare equal
/// (`NEAR_NOISE` in Python).
const NEAR_NOISE: f64 = 1e-4;

/// The squared form of `NEAR_TIE`.
const TIE_SLACK: f64 = (1. + NEAR_TIE) * (1. + NEAR_TIE);
/// Closest points within this fraction of the query's largest coordinate, plus `NEAR_NOISE`
/// of the distance, lie on one feature (`FEATURE_FLOOR` in Python). The absolute part keeps
/// a query on the surface itself, at distance 0, from missing the triangles beside it.
const FEATURE_FLOOR: f64 = 1. / (1 << 20) as f64;

/// Of the tied closest points `near`, the largest separate minimum by x, then y, then z, and
/// its triangle. Mirror-image minima differ by rounding in the coordinates that should be
/// equal, so coordinates within `NEAR_NOISE` of `distance` compare equal.
fn choose(near: &[Candidate], distance: f64) -> Chosen {
    let Some(&Candidate {
        point: mut hit,
        triangle: mut face,
        ..
    }) = near.iter().min_by(|a, b| a.squared.total_cmp(&b.squared))
    else {
        return Chosen {
            point: [0.; 3],
            triangle: [0; 3],
        };
    };
    let noise = distance * NEAR_NOISE;
    let larger = |a: Point, b: Point| {
        a.iter()
            .zip(b)
            .map(|(&x, y)| f64::from(x) - f64::from(y))
            .find(|difference| difference.abs() > noise)
            .is_some_and(|difference| difference > 0.)
    };
    let radius = distance * NEAR_SEPARATION;
    for &Candidate {
        point: spot,
        squared: gap,
        triangle,
    } in near
    {
        if larger(spot, hit)
            && !near
                .iter()
                .any(|other| other.squared < gap && length(sub(other.point, spot)) <= radius)
        {
            hit = spot;
            face = triangle;
        }
    }
    Chosen {
        point: hit,
        triangle: face,
    }
}

/// [`TriangleDistance::farthest`] stops refining a triangle once its upper bound lies within
/// this fraction of the worst gap found (`GAP_RELATIVE` in Python),
const GAP_RELATIVE: f64 = 1e-2;
/// or within this fraction of the triangle's longest edge (`GAP_ABSOLUTE` in Python),
const GAP_ABSOLUTE: f64 = 1e-2;
/// or after this many halvings, when the bound itself counts (`GAP_DEPTH` in Python).
const GAP_DEPTH: u32 = 7;

/// A piece of a triangle still to refine: its corners, their and its centroid's
/// measurements, and how many halvings produced it.
struct Piece {
    triangle: [Point; 3],
    measured: [Measured; 4],
    depth: u32,
}

fn centroid(triangle: [Point; 3]) -> Point {
    crate::vector::mean(triangle.into_iter())
}

/// The distance from `point` to `triangle`, rounded as `TriangleDistance::gap` rounds it.
fn rounded_distance(point: Point, triangle: [Point; 3]) -> f64 {
    let offset = sub(closest_triangle(point, triangle), point);
    f64::from(crate::vector::dot(offset, offset).sqrt())
}

impl TriangleDistance {
    pub fn new(triangles: Vec<[Point; 3]>, budget: &Budget) -> Result<Self, Error> {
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
    pub fn from_mesh(mesh: &MeshInput, faces: Vec<usize>, budget: &Budget) -> Result<Self, Error> {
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
                crate::tessellation::polygon_checked(&points, &|| budget.check())?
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
    pub fn distance(&self, point: Point, budget: &Budget) -> Result<f64, Error> {
        self.closest(point, budget, false)
            .map(|nearest| nearest.distance)
    }
    /// First hit on a section ray, using the same triangulation as nearest-surface fitting.
    pub fn ray_point(
        &self,
        origin: Point,
        direction: Point,
        reach: f32,
        budget: &Budget,
        stack: &mut RayStack,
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
    pub fn nearest(&self, point: Point, budget: &Budget) -> Result<Nearest, Error> {
        self.nearest_tied(point, budget).map(|tied| tied.nearest)
    }
    /// The unit normal of the surface feature nearest `point` (`surface_nearest.nearest_normal`
    /// in Python): of its triangle when the nearest point lies inside one, and otherwise the
    /// mean of the triangles sharing the edge or corner it lies on. Which of those a query
    /// returns is arbitrary, but the feature itself is not.
    pub fn nearest_normal(&self, point: Point, budget: &Budget) -> Result<Point, Error> {
        let floor = f64::from(point.into_iter().map(f32::abs).fold(0., f32::max)) * FEATURE_FLOOR;
        let mut near = Vec::new();
        let distance = self
            .closest_with(point, budget, true, Some(&mut near), Reach::Feature(floor))?
            .distance;
        let least = near
            .iter()
            .map(|tie| tie.squared)
            .fold(f64::INFINITY, f64::min);
        let ties: Vec<_> = near
            .iter()
            .copied()
            .filter(|tie| tie.squared <= least * TIE_SLACK)
            .collect();
        let Chosen {
            point: hit,
            triangle: face,
        } = choose(&ties, distance);
        let radius = floor + distance * NEAR_NOISE;
        let unit = |triangle| crate::vector::mathutils_normalized(self.normal(triangle));
        let sum = near
            .iter()
            .filter(|tie| length(sub(tie.point, hit)) <= radius)
            .map(|tie| unit(tie.triangle))
            .fold([0.; 3], crate::vector::add);
        let mean = crate::vector::mathutils_normalized(sum);
        // Opposite flanks of a knife edge cancel; the nearest triangle still faces somewhere.
        Ok(if mean == [0.; 3] { unit(face) } else { mean })
    }

    fn normal(&self, triangle: [usize; 3]) -> Point {
        let [a, b, c] = triangle.map(|v| self.source.point(v));
        crate::vector::cross(crate::vector::sub(b, a), crate::vector::sub(c, a))
    }

    /// The best alignment of the unit `normal` with a nearest triangle, and the distance to
    /// them (`surface_nearest.aligned_gap` in Python). A point beside a crease is nearest to
    /// an edge or corner several triangles share; which of them a query returns is arbitrary,
    /// and a face there may follow either flank.
    pub fn aligned_gap(
        &self,
        point: Point,
        normal: Point,
        budget: &Budget,
    ) -> Result<AlignedGap, Error> {
        let Tied {
            nearest:
                Nearest {
                    triangle,
                    distance: gap,
                    ..
                },
            tied,
        } = self.nearest_tied(point, budget)?;
        let alignment = std::iter::once(triangle)
            .chain(tied)
            .map(|t| {
                crate::vector::mathutils_dot(
                    normal,
                    crate::vector::mathutils_normalized(self.normal(t)),
                )
            })
            .fold(f64::NEG_INFINITY, f64::max);
        Ok(AlignedGap { alignment, gap })
    }

    /// The nearest distance alone, which every tied point shares.
    pub fn gap(&self, point: Point, budget: &Budget) -> Result<f64, Error> {
        self.closest(point, budget, true)
            .map(|nearest| nearest.distance)
    }
    /// The nearest triangle to `point`, or any triangle within `floor` of it. A search for the
    /// worst gap only needs the exact distance of points farther than the worst so far.
    pub fn beyond(&self, point: Point, floor: f64, budget: &Budget) -> Result<Nearest, Error> {
        self.closest_with(point, budget, true, None, Reach::Beyond(floor))
    }
    /// The greater of `floor` and the largest `gap` of `points`.
    pub fn worst_gap(&self, points: &[Point], floor: f64, budget: &Budget) -> Result<f64, Error> {
        let mut worst = floor;
        let mut last: Option<[usize; 3]> = None;
        for (i, &p) in points.iter().enumerate() {
            if i % 256 == 0 {
                budget.check()?;
            }
            // Neighboring points are often near one triangle.
            if let Some(triangle) = last {
                let offset = sub(
                    closest_triangle(p, triangle.map(|v| self.source.point(v))),
                    p,
                );
                if f64::from(crate::vector::dot(offset, offset).sqrt()) <= worst {
                    continue;
                }
            }
            let near = self.beyond(p, worst, budget)?;
            worst = worst.max(near.distance);
            last = Some(near.triangle);
        }
        Ok(worst)
    }
    /// `nearest`, with every triangle whose closest point lies within `NEAR_TIE` of the
    /// nearest distance (`surface_nearest.nearest_tied` in Python).
    pub fn nearest_tied(&self, point: Point, budget: &Budget) -> Result<Tied, Error> {
        // Blender BVH compares squared distances in float32. Dome's distance-only
        // caller above retains its established mathutils accumulation contract.
        self.tied_with(point, budget, Reach::Tie)
    }

    /// A nearly tangent smoothing step can land on the bisector of a crease.
    /// One coordinate ulp can exceed the relative tolerance of its tiny gap.
    pub fn project_step(&self, point: Point, budget: &Budget) -> Result<Point, Error> {
        let margin = point.into_iter().map(f32::abs).fold(0., f32::max) * f32::EPSILON;
        self.tied_with(point, budget, Reach::Step(f64::from(margin)))
            .map(|tied| tied.nearest.point)
    }

    fn tied_with(&self, point: Point, budget: &Budget, reach: Reach) -> Result<Tied, Error> {
        let mut near = Vec::new();
        let distance = self
            .closest_with(point, budget, true, Some(&mut near), reach)?
            .distance;
        let Chosen {
            point: hit,
            triangle: face,
        } = choose(&near, distance);
        let tied = near.into_iter().map(|tie| tie.triangle).collect();
        Ok(Tied {
            nearest: Nearest {
                point: hit,
                triangle: face,
                distance,
            },
            tied,
        })
    }
    /// The largest distance from any point of `triangles` to this surface: the one-sided
    /// Hausdorff distance, not just the distance at sampled points (`surface.farthest`).
    ///
    /// The distance to one triangle is convex, so over a triangle of `triangles` it peaks at
    /// a corner. The distance to the whole surface is the least of those and can peak
    /// inside, where the nearest triangle changes. Each triangle is therefore bounded from
    /// below by its measured corners and centroid and from above by its farthest corner from
    /// any one triangle nearest those points, and halved until the bounds agree within
    /// `GAP_RELATIVE` or `GAP_ABSOLUTE`. Triangles whose upper bound cannot exceed the worst
    /// gap already measured are never divided.
    pub fn farthest(&self, triangles: &[[Point; 3]], budget: &Budget) -> Result<f64, Error> {
        let measure = |point: Point| -> Result<Measured, Error> {
            self.closest(point, budget, true).map(|nearest| Measured {
                distance: nearest.distance,
                triangle: nearest.triangle,
            })
        };
        let corners = triangles
            .par_iter()
            .with_min_len(64)
            .map(|triangle| {
                Ok([
                    measure(triangle[0])?,
                    measure(triangle[1])?,
                    measure(triangle[2])?,
                    measure(centroid(*triangle))?,
                ])
            })
            .collect::<Result<Vec<_>, Error>>()?;
        let floor = corners
            .iter()
            .flatten()
            .fold(0_f64, |a, c| a.max(c.distance));
        triangles
            .par_iter()
            .zip(corners)
            .with_min_len(64)
            .map(|(&triangle, corners)| self.refine(triangle, corners, floor, &measure, budget))
            .try_reduce(|| floor, |a, b| Ok(a.max(b)))
    }

    /// The worst gap over one triangle, starting from the worst gap measured anywhere. A
    /// piece still undecided after `GAP_DEPTH` halvings counts its upper bound.
    fn refine(
        &self,
        root: [Point; 3],
        corners: [Measured; 4],
        floor: f64,
        measure: &dyn Fn(Point) -> Result<Measured, Error>,
        budget: &Budget,
    ) -> Result<f64, Error> {
        let edge = (0..3)
            .map(|i| length(sub(root[i], root[(i + 1) % 3])))
            .fold(0_f64, f64::max);
        let absolute = GAP_ABSOLUTE * edge;
        let mut best = floor;
        let mut stack = vec![Piece {
            triangle: root,
            measured: corners,
            depth: 0,
        }];
        let mut visits = 0usize;
        while let Some(Piece {
            triangle,
            measured: corners,
            depth,
        }) = stack.pop()
        {
            if visits.is_multiple_of(64) {
                budget.check()?;
            }
            visits += 1;
            let upper = corners
                .iter()
                .map(|measured| {
                    let face = measured.triangle.map(|v| self.source.point(v));
                    triangle
                        .iter()
                        .map(|&p| rounded_distance(p, face))
                        .fold(0_f64, f64::max)
                })
                .fold(f64::INFINITY, f64::min);
            if upper <= best * (1. + GAP_RELATIVE) || upper - best <= absolute {
                continue;
            }
            if depth == GAP_DEPTH {
                best = best.max(upper);
                continue;
            }
            let [a, b, c] = triangle;
            let half =
                |p: Point, q: Point| -> Point { std::array::from_fn(|i| (p[i] + q[i]) * 0.5) };
            let (ab, bc, ca) = (half(a, b), half(b, c), half(c, a));
            let [x, y, z, _] = corners;
            let [p, q, r] = [measure(ab)?, measure(bc)?, measure(ca)?];
            for (piece, [u, v, w]) in [
                ([a, ab, ca], [x, p, r]),
                ([ab, b, bc], [p, y, q]),
                ([ca, bc, c], [r, q, z]),
                ([ab, bc, ca], [p, q, r]),
            ] {
                let center = measure(centroid(piece))?;
                best = [u, v, w, center]
                    .iter()
                    .fold(best, |m, c| m.max(c.distance));
                stack.push(Piece {
                    triangle: piece,
                    measured: [u, v, w, center],
                    depth: depth + 1,
                });
            }
        }
        Ok(best)
    }

    pub fn closest(&self, point: Point, budget: &Budget, rounded: bool) -> Result<Nearest, Error> {
        self.closest_with(point, budget, rounded, None, Reach::Tie)
    }
    /// `closest`, also gathering into `ties` every triangle's closest point within `reach`
    /// of the nearest distance, with its squared distance, in the same walk: it only stops
    /// pruning nodes that lie within that margin of the best so far.
    fn closest_with(
        &self,
        point: Point,
        budget: &Budget,
        rounded: bool,
        mut ties: Option<&mut Vec<Candidate>>,
        reach: Reach,
    ) -> Result<Nearest, Error> {
        let slack = if ties.is_some() { TIE_SLACK } else { 1. };
        thread_local! {
            // Nodes still to visit, with the lower bound computed when they were pushed.
            static STACK: std::cell::RefCell<Vec<NodeVisit<f64>>> =
                const { std::cell::RefCell::new(Vec::new()) };
        }
        let limit = |squared: f64| match reach {
            Reach::Tie | Reach::Beyond(_) => squared * slack,
            Reach::Step(margin) => {
                let gap = squared.sqrt();
                (gap + (gap * NEAR_TIE).max(margin.min(gap * 1e-3))).powi(2)
            }
            Reach::Feature(floor) => {
                let gap = squared.sqrt();
                (gap * (1. + NEAR_TIE + NEAR_NOISE) + floor).powi(2)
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
            let visit = |node| NodeVisit {
                node,
                bound: lower_bound(node),
            };
            stack.push(visit(0));
            let mut visits = 0usize;
            while let Some(NodeVisit {
                node: index,
                bound: lower,
            }) = stack.pop()
            {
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
                    let (a, b) = (visit(a), visit(b));
                    stack.extend(if a.bound < b.bound { [b, a] } else { [a, b] });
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
                        ties.push(Candidate {
                            point: nearest,
                            squared: distance,
                            triangle: *triangle,
                        });
                    }
                    if distance < best || distance == best && best.is_finite() && index > best_leaf
                    {
                        best = distance;
                        threshold = limit(best);
                        best_leaf = index;
                        hit = nearest;
                        face = *triangle;
                        if let Reach::Beyond(floor) = reach
                            && f64::from((best as f32).sqrt()) <= floor
                        {
                            return Ok(());
                        }
                    }
                }
            }
            Ok::<_, Error>(())
        })?;
        if let Some(ties) = ties {
            ties.retain(|tie| tie.squared <= threshold);
        }
        Ok(Nearest {
            point: hit,
            triangle: face,
            distance: if rounded {
                f64::from((best as f32).sqrt())
            } else {
                best.sqrt()
            },
        })
    }
}

pub fn closest_triangle(p: Point, [a, b, c]: [Point; 3]) -> Point {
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
        stack: &mut RayStack,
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
        let visit = |node: usize| entry(node).map(|bound| NodeVisit { node, bound });
        stack.extend(visit(0));
        let mut found = false;
        let mut visits = 0;
        while let Some(NodeVisit {
            node: row,
            bound: near,
        }) = stack.pop()
        {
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
                let (a, b) = (visit(a), visit(b));
                let (first, second) = match (a, b) {
                    (Some(x), Some(y)) if y.bound < x.bound => (Some(y), Some(x)),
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
    pub fn hit(
        &self,
        source: &Source,
        origin: Point,
        normal: Point,
        reach: f32,
        budget: &Budget,
        stack: &mut RayStack,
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
/// Projected points, how many found no surface within reach, how many reached it only
/// through the whole visible source, and the first point that missed.
pub struct Projection {
    pub points: Vec<Point>,
    pub missed: usize,
    pub outside: usize,
}
impl std::ops::Deref for SurfaceProjector {
    type Target = ProjectorData;
    fn deref(&self) -> &Self::Target {
        &self.0
    }
}
/// A surface for nearest-point queries, and where it ends.
struct NearSurface {
    distance: TriangleDistance,
    /// The open edges at each vertex that has some, by their other end.
    open: HashMap<usize, Vec<usize>>,
}

impl NearSurface {
    fn new(source: Source, triangles: Vec<[usize; 3]>, budget: &Budget) -> Result<Self, Error> {
        let mut uses: HashMap<(usize, usize), usize> = HashMap::new();
        for &[a, b, c] in &triangles {
            for edge in [[a, b], [b, c], [c, a]] {
                *uses
                    .entry(crate::vector::edge(edge[0], edge[1]))
                    .or_default() += 1;
            }
        }
        let mut open: HashMap<usize, Vec<usize>> = HashMap::new();
        for ((a, b), _) in uses.into_iter().filter(|&(_, count)| count == 1) {
            open.entry(a).or_default().push(b);
            open.entry(b).or_default().push(a);
        }
        let tree = Tree::build(&source, triangles, budget)?;
        Ok(Self {
            distance: TriangleDistance { source, tree },
            open,
        })
    }

    /// Whether `nearest` lies within `rounding` of an edge where the surface ends.
    fn ends_at(&self, nearest: &Nearest, rounding: f64) -> bool {
        let point = |v: usize| self.distance.source.point(v);
        nearest.triangle.iter().any(|a| {
            self.open.get(a).is_some_and(|ends| {
                ends.iter().any(|&b| {
                    let edge = [point(*a), point(b), point(b)];
                    rounded_distance(nearest.point, edge) <= rounding
                })
            })
        })
    }
}

/// How many times nearer than a ray's hit the surface may be before the hit is taken for
/// something behind a wall: that of a slope of 75 degrees (`surface.STEEP` in Python).
const STEEP: f64 = 4.;
/// The part of a projector's reach within which a point is on the surface
/// (`surface.ON_SURFACE` in Python).
const ON_SURFACE: f64 = 1e-4;

pub struct ProjectorData {
    source: Source,
    local: Tree,
    whole: Mutex<Option<Arc<Tree>>>,
    /// Nearest-point queries over the surface `follow` keeps to, built on first use.
    near: OnceLock<NearSurface>,
    pub normal: Point,
    distance: f32,
    local_only: bool,
}
impl SurfaceProjector {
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
        let FaceArrays { offsets, corners } = faces.arrays();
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
            near: OnceLock::new(),
            normal: crate::vector::mathutils_normalized(normal),
            distance,
            local_only,
        })))
    }
    #[allow(clippy::too_many_arguments)]
    pub fn from_mesh(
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
    /// Return points that started on the surface and moved a little back to it.
    ///
    /// Each returns along the projection direction, so a circle stays one as seen that way. That
    /// ray misses a wall it runs along and lands on whatever lies behind, so where some of the
    /// surface is over [`STEEP`] times nearer than the hit, the point takes its nearest place
    /// there. A point past an open edge stays where it is and counts as missed.
    pub fn follow(&self, points: &[Point], budget: &Budget) -> Result<Projection, Error> {
        let seen = self.project_checked(points, 1., budget)?;
        if self.near.get().is_none() {
            let faces = self.source.hidden.len();
            let triangles = if self.local_only {
                self.local.triangles.clone()
            } else {
                self.source.triangles(0..faces, budget)?
            };
            let near = NearSurface::new(self.source.clone(), triangles, budget)?;
            let _ = self.near.set(near);
        }
        let near = self.near.get().expect("nearest surface");
        let reach = f64::from(self.distance);
        let rounding = reach * ON_SURFACE;
        let placed = points
            .par_iter()
            .zip(&seen.points)
            .map(|(&p, &hit)| -> Result<(Point, bool), Error> {
                let along = length(sub(hit, p));
                let nearest = near.distance.nearest(p, budget)?;
                let gap = nearest.distance;
                let stayed = along <= rounding && gap > rounding;
                if !stayed && along <= STEEP * gap + rounding {
                    return Ok((hit, false));
                }
                Ok(
                    if gap > reach || gap > rounding && near.ends_at(&nearest, rounding) {
                        (p, true)
                    } else {
                        (nearest.point, false)
                    },
                )
            })
            .collect::<Result<Vec<_>, _>>()?;
        Ok(Projection {
            missed: placed.iter().filter(|(_, missed)| *missed).count(),
            outside: seen.outside,
            points: placed.into_iter().map(|(p, _)| p).collect(),
        })
    }

    pub fn project_checked(
        &self,
        points: &[Point],
        strength: f32,
        budget: &Budget,
    ) -> Result<Projection, Error> {
        budget.check()?;
        if strength == 0. {
            return Ok(Projection {
                points: points.to_vec(),
                missed: 0,
                outside: 0,
            });
        }
        if self.distance == 0. {
            return Ok(Projection {
                points: points.to_vec(),
                missed: points.len(),
                outside: 0,
            });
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
        let fitted = points
            .iter()
            .zip(hits)
            .map(|(&p, hit)| match hit {
                Some(h) => std::array::from_fn(|i| p[i] + (h[i] - p[i]) * strength),
                None => {
                    missed += 1;
                    p
                }
            })
            .collect();
        Ok(Projection {
            points: fitted,
            missed,
            outside,
        })
    }
}
