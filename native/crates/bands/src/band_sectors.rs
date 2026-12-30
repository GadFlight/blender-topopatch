// SPDX-License-Identifier: CC0-1.0
//! Divide a band surface into disks using temporary curves on the source.
use super::band_cuts::{Borders, Half};
use crate::{
    Point,
    budget::Budget,
    errors::{Error, Fault},
    mesh_input::MeshInput,
    region_context::RegionContext,
    surface_projector::TriangleDistance,
    vector::{cross, edge, mathutils_dot, mathutils_length, sub},
    work_queue::{Expanded, SlottedLayout},
};
use rayon::prelude::*;
use std::{
    cmp::Ordering,
    collections::{BTreeMap, BTreeSet, BinaryHeap, HashMap, HashSet, VecDeque},
};

pub(super) type Edge = (usize, usize);
/// The cut counts that compete: each cut set splits the band into that many disks.
pub const CUT_COUNTS: [usize; 2] = [3, 2];

/// A triangle sharing `edge` with another.
#[derive(Clone, Copy)]
struct FaceLink {
    edge: Edge,
    triangle: usize,
}

/// A boundary edge from one point to `point`, and its length.
#[derive(Clone, Copy)]
pub(super) struct Step {
    pub(super) point: usize,
    pub(super) length: f64,
}

/// A route edge's subdivided length bits and its index. Ordering takes the longest
/// length first, then the earliest edge, in declaration order.
#[derive(PartialEq, Eq, PartialOrd, Ord)]
struct Longest {
    length: u64,
    edge: std::cmp::Reverse<usize>,
}

/// A face whose condition exceeds the repair threshold.
#[derive(Clone, Copy)]
struct Defect {
    condition: f64,
    face: usize,
}

pub(super) fn length(a: Point, b: Point) -> f64 {
    mathutils_length(sub(a, b))
}

pub fn edges(face: &[usize]) -> impl Iterator<Item = Edge> + '_ {
    face.iter()
        .copied()
        .zip(face.iter().copied().cycle().skip(1))
        .map(|(a, b)| edge(a, b))
}

fn midpoint(a: Point, b: Point) -> Point {
    std::array::from_fn(|k| (a[k] + b[k]) * 0.5)
}

/// The band's surface in even triangles, whatever faces it was cut into. Its first points are
/// the rims'.
pub struct Surface {
    pub(super) points: Vec<Point>,
    rims: Vec<Vec<usize>>,
    /// The fixed border row of each point that has one.
    rows: Vec<Option<usize>>,
    fixed: BTreeSet<Edge>,
    pub(super) on_border: Vec<bool>,
    /// The surface's borders when it has more than two or lies on one side of mirror planes.
    borders: Option<Borders>,
    /// Whether the surface was cut at mirror planes.
    half: bool,
    /// How far from each mirror plane the surface was cut: not at all, or by half a row of
    /// faces where fixed edges cross the plane.
    planes: [Option<f32>; 3],
    original: Vec<Vec<usize>>,
    pub(super) triangles: Vec<[usize; 3]>,
    /// The original face each triangle is part of.
    parents: Vec<usize>,
    /// The point halfway along each edge that was split.
    splits: HashMap<Edge, usize>,
    face_neighbors: Vec<Vec<FaceLink>>,
    pub(super) neighbors: Vec<Vec<Step>>,
    normal_axis: usize,
}

/// A guide cell's polygon and the sector it belongs to.
struct Cell {
    face: Vec<usize>,
    slot: i32,
}

/// The temporary surface divided along the cuts, with each face's sector.
pub struct Guide {
    pub context: std::sync::Arc<RegionContext>,
    pub slots: Vec<i32>,
    /// The guide's closed borders: the fixed ones, or on half a surface those of the half.
    pub loops: Vec<Vec<usize>>,
    /// The fixed border row of each guide point that has one.
    pub rows: Vec<Option<usize>>,
}

/// A shortest path between two rim stations and its length.
struct Path {
    route: Vec<usize>,
    length: f64,
}

/// A set of straight station joins and their summed length.
struct Join {
    length: f64,
    ends: Vec<Edge>,
}

/// A cut set's station joins and the score of their surface paths; lower is better.
pub struct Ranked {
    pub(super) score: f64,
    pub(super) ends: Vec<Edge>,
}

/// A rotated edge between `face`'s neighbor `other` and it, as two replacement quads.
struct Rotation {
    other: usize,
    first: Vec<usize>,
    second: Vec<usize>,
}

/// Cut sets filled at once. Each fills the thread pool with its own searches.
const CUTS_AT_ONCE: usize = 4;

/// A cut set to fill, and whether its sectors get surface rows rather than inset grids.
struct CutJob {
    /// The cut set and kind of fill, shared by its quick and full jobs.
    set: usize,
    /// Each sector takes its first good fill.
    quick: bool,
    rows: bool,
}

/// A sector fill and its rating.
struct Graded {
    rated: crate::disk_input::Rated,
    layout: Expanded,
}

/// The fill of a material band, whether its search was time-limited, and its cost beside
/// the fills of other coarseness levels.
pub struct MaterialBandFill {
    pub fill: SlottedLayout,
    pub limited: bool,
    pub cost: crate::fill_score::LevelCost,
}

/// Fits material fills to a sector guide surface: the guide, its rims, each guide face's
/// slot, whether rows aim at the face target rather than inset grids, that target and the
/// budget. Material fills build bands themselves, so a band takes its material fitter from
/// the caller instead of depending on it.
pub type SectorMaterials = fn(
    &RegionContext,
    Vec<Vec<usize>>,
    Vec<i32>,
    bool,
    crate::fill_options::FaceTarget,
    &Budget,
) -> Result<MaterialBandFill, Fault>;

/// The sector search's best fill, if any, and whether the deadline limited it.
pub struct Contender {
    pub fit: Option<super::Banded>,
    pub stopped: bool,
}

impl Surface {
    /// The surface of `faces` between `rings`, or its part on the positive side of the mirror
    /// planes across `axes`, or why that part has no usable borders.
    pub fn new(
        mesh: &MeshInput,
        rings: &[Vec<usize>],
        faces: &[usize],
        axes: &[usize],
        budget: &Budget,
    ) -> Result<Result<Self, &'static str>, Error> {
        let rim: Vec<_> = rings.iter().flatten().copied().collect();
        let rim_set: BTreeSet<_> = rim.iter().copied().collect();
        let interior: BTreeSet<_> = faces
            .iter()
            .flat_map(|&f| mesh.topology.face_vertices(f))
            .map(|&v| v as usize)
            .filter(|v| !rim_set.contains(v))
            .collect();
        let vertices: Vec<_> = rim.into_iter().chain(interior).collect();
        let lookup: HashMap<_, _> = vertices
            .iter()
            .copied()
            .enumerate()
            .map(|(i, v)| (v, i))
            .collect();
        let mut points: Vec<_> = vertices.iter().map(|&v| mesh.point(v)).collect();
        let mut rows: Vec<_> = (0..points.len())
            .map(|v| (v < rim_set.len()).then_some(v))
            .collect();
        let mut original: Vec<Vec<_>> = faces
            .iter()
            .map(|&f| {
                mesh.topology
                    .face_vertices(f)
                    .iter()
                    .map(|&v| lookup[&(v as usize)])
                    .collect()
            })
            .collect();
        let mut rims = Vec::<Vec<usize>>::new();
        let mut owner = Vec::new();
        for (i, ring) in rings.iter().enumerate() {
            rims.push((owner.len()..owner.len() + ring.len()).collect());
            owner.resize(owner.len() + ring.len(), i);
        }
        let mut fixed: BTreeSet<_> = rims.iter().flat_map(|rim| edges(rim)).collect();
        let mut coarse = Vec::new();
        let mut owners = Vec::new();
        for (f, face) in original.iter().enumerate() {
            budget.check()?;
            let coords: Vec<_> = face.iter().map(|&v| points[v]).collect();
            coarse.extend(
                crate::face_checks::triangles(&coords)
                    .into_iter()
                    .map(|tri| tri.map(|i| face[i])),
            );
            owners.resize(coarse.len(), f);
        }
        let mut planes = [None; 3];
        for &axis in axes {
            let half = Half {
                points,
                rows,
                triangles: coarse,
                fixed,
            };
            let Some((half, plane)) = half.clip(axis) else {
                return Ok(Err(
                    "Only some borders have an edge across the mirror plane.",
                ));
            };
            planes[axis] = Some(plane);
            Half {
                points,
                rows,
                triangles: coarse,
                fixed,
            } = half;
        }
        if !axes.is_empty() {
            // The old faces end where the planes cut them.
            original = coarse.iter().map(|tri| tri.to_vec()).collect();
            owners = (0..coarse.len()).collect();
        }
        // Cuts follow the triangles' edges, so the triangles must not depend on the old faces.
        // They need less detail than rows do.
        let fine = crate::row_mesh::refine(points, &coarse, &fixed, 2., budget)?;
        let splits = fine.splits();
        let joined = fine.joined();
        for face in &mut original {
            for v in &mut *face {
                *v = joined.get(v).copied().unwrap_or(*v);
            }
            face.dedup();
            if face.len() > 1 && face.first() == face.last() {
                face.pop();
            }
        }
        let triangles = fine.triangles;
        let parents: Vec<_> = fine.parents.iter().map(|&t| owners[t]).collect();
        let points = fine.points;
        rows.resize(points.len(), None);
        let borders = if rings.len() != 2 || !axes.is_empty() {
            let Some(borders) = Borders::trace(&points, &triangles, &fixed, &rows, &owner, &planes)
            else {
                return Ok(Err("The region does not lie between closed borders."));
            };
            Some(borders)
        } else {
            None
        };
        let mut on_border: Vec<_> = rows.iter().map(Option::is_some).collect();
        if let Some(borders) = &borders {
            for &v in borders.loops.iter().flatten() {
                on_border[v] = true;
            }
        }
        let mut owners = HashMap::new();
        let mut face_neighbors = vec![Vec::new(); triangles.len()];
        let mut neighbors = vec![Vec::new(); points.len()];
        for (f, triangle) in triangles.iter().enumerate() {
            budget.check()?;
            for e @ (a, b) in edges(triangle) {
                if let Some(g) = owners.insert(e, f) {
                    face_neighbors[f].push(FaceLink {
                        edge: e,
                        triangle: g,
                    });
                    face_neighbors[g].push(FaceLink {
                        edge: e,
                        triangle: f,
                    });
                } else {
                    let d = length(points[a], points[b]);
                    neighbors[a].push(Step {
                        point: b,
                        length: d,
                    });
                    neighbors[b].push(Step {
                        point: a,
                        length: d,
                    });
                }
            }
        }
        let span = |k: usize| {
            let low = points.iter().map(|p| p[k]).fold(f32::INFINITY, f32::min);
            let high = points
                .iter()
                .map(|p| p[k])
                .fold(f32::NEG_INFINITY, f32::max);
            high - low
        };
        let normal_axis = (0..3).min_by(|&a, &b| span(a).total_cmp(&span(b))).unwrap();
        Ok(Ok(Self {
            points,
            rims,
            rows,
            fixed,
            on_border,
            borders,
            half: !axes.is_empty(),
            planes,
            original,
            triangles,
            parents,
            splits,
            face_neighbors,
            neighbors,
            normal_axis,
        }))
    }

    /// The cut sets to fill, each a set of paths.
    fn cut_sets(&self, budget: &Budget) -> Result<Vec<Vec<Vec<usize>>>, Error> {
        match &self.borders {
            Some(borders) => super::band_cuts::cut_sets(self, borders, budget),
            None => self.routes(&CUT_COUNTS, budget),
        }
    }

    pub(super) fn path(
        &self,
        start: usize,
        end: usize,
        budget: &Budget,
    ) -> Result<Vec<usize>, Error> {
        /// A point waiting in the search and its path cost. The heap pops the lowest cost,
        /// then the lowest point.
        #[derive(PartialEq)]
        struct Node {
            distance: f64,
            point: usize,
        }
        impl Eq for Node {}
        impl Ord for Node {
            fn cmp(&self, other: &Self) -> Ordering {
                other
                    .distance
                    .total_cmp(&self.distance)
                    .then_with(|| other.point.cmp(&self.point))
            }
        }
        impl PartialOrd for Node {
            fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
                Some(self.cmp(other))
            }
        }
        let mut axis = [0.; 3];
        axis[self.normal_axis] = 1.;
        let span = sub(self.points[end], self.points[start]);
        let normal = cross(span, axis);
        let denom = (mathutils_length(normal) * mathutils_length(span) * 0.15).max(1e-16);
        let proximity: Vec<_> = self
            .points
            .iter()
            .map(|&p| mathutils_dot(sub(p, self.points[start]), normal).abs() / denom)
            .collect();
        let mut previous = vec![usize::MAX; self.points.len()];
        let mut distances = vec![f64::INFINITY; self.points.len()];
        let mut frontier = BinaryHeap::from([Node {
            distance: 0.,
            point: start,
        }]);
        distances[start] = 0.;
        while let Some(Node { distance, point: v }) = frontier.pop() {
            budget.check()?;
            if v == end {
                let mut route = vec![end];
                while *route.last().unwrap() != start {
                    route.push(previous[*route.last().unwrap()]);
                }
                route.reverse();
                return Ok(route);
            }
            if distance > distances[v] {
                continue;
            }
            for &Step {
                point: w,
                length: step,
            } in &self.neighbors[v]
            {
                // A cut touches the rims only at its ends.
                if w != end && self.on_border[w] {
                    continue;
                }
                let cost = distance + step * (1. + 4. * (proximity[v] + proximity[w]));
                if cost < distances[w] {
                    distances[w] = cost;
                    previous[w] = v;
                    frontier.push(Node {
                        distance: cost,
                        point: w,
                    });
                }
            }
        }
        Ok(Vec::new())
    }

    /// Append the points refinement put on an edge, in order from `a` to `b`.
    fn along(&self, a: usize, b: usize, row: &mut Vec<usize>) {
        if let Some(&made) = self.splits.get(&edge(a, b)) {
            self.along(a, made, row);
            row.push(made);
            self.along(made, b, row);
        }
    }

    /// Each triangle's piece when `routes` leave only disks.
    pub(super) fn label(
        &self,
        routes: &[Vec<usize>],
        budget: &Budget,
    ) -> Result<Option<Vec<i32>>, Error> {
        let joins: HashSet<_> = routes
            .iter()
            .flat_map(|path| path.windows(2).map(|w| edge(w[0], w[1])))
            .collect();
        let mut slots: Vec<Option<i32>> = vec![None; self.triangles.len()];
        let mut slot = 0;
        for first in 0..slots.len() {
            if slots[first].is_some() {
                continue;
            }
            slots[first] = Some(slot);
            // A disk has one more vertex and face than it has edges.
            let (mut corners, mut sides, mut faces) =
                (HashSet::<usize>::new(), HashSet::<Edge>::new(), 0);
            let mut pending = VecDeque::from([first]);
            while let Some(f) = pending.pop_front() {
                budget.check()?;
                corners.extend(self.triangles[f].iter().copied());
                sides.extend(edges(&self.triangles[f]));
                faces += 1;
                for &FaceLink {
                    edge: e,
                    triangle: g,
                } in &self.face_neighbors[f]
                {
                    if slots[g].is_none() && !joins.contains(&e) {
                        slots[g] = Some(slot);
                        pending.push_back(g);
                    }
                }
            }
            if corners.len() + faces != sides.len() + 1 {
                return Ok(None);
            }
            slot += 1;
        }
        // A cut with one piece on both sides divides nothing.
        let slit = self.face_neighbors.iter().enumerate().any(|(f, links)| {
            links
                .iter()
                .any(|link| joins.contains(&link.edge) && slots[f] == slots[link.triangle])
        });
        Ok(if slit {
            None
        } else {
            slots.into_iter().collect()
        })
    }

    /// The runs whose points the guide spaces evenly: the cuts, and the borders along mirror
    /// planes between the places where cuts end.
    fn spaced_runs(&self, routes: &[Vec<usize>]) -> Vec<Vec<usize>> {
        let ends: HashSet<_> = routes
            .iter()
            .flat_map(|route| [route[0], route[route.len() - 1]])
            .collect();
        let mut runs = routes.to_vec();
        for seam in self.borders.iter().flat_map(|borders| &borders.seams) {
            let mut run = vec![seam[0]];
            for (i, &v) in seam.iter().enumerate().skip(1) {
                run.push(v);
                if ends.contains(&v) || i + 1 == seam.len() {
                    runs.push(std::mem::replace(&mut run, vec![v]));
                }
            }
        }
        runs
    }

    pub fn guide(
        &self,
        routes: &[Vec<usize>],
        width: f64,
        sources: &crate::layout_checks::ResampledSources,
        budget: &Budget,
    ) -> Result<Option<Guide>, Error> {
        let Some(slots) = self.label(routes, budget)? else {
            return Ok(None);
        };
        let mut labels = vec![None; self.original.len()];
        let mut divides = vec![false; self.original.len()];
        for (&parent, &slot) in self.parents.iter().zip(&slots) {
            divides[parent] |= self.half || labels[parent].is_some_and(|old| old != slot);
            labels[parent] = Some(slot);
        }
        let mut cells: Vec<_> = self
            .triangles
            .iter()
            .zip(&self.parents)
            .zip(slots)
            .filter(|&((_, &parent), _)| divides[parent])
            .map(|((face, _), slot)| Cell {
                face: face.to_vec(),
                slot,
            })
            .collect();
        let used: HashSet<_> = cells
            .iter()
            .flat_map(|cell| cell.face.iter().copied())
            .collect();
        for (i, face) in self.original.iter().enumerate() {
            // A face without area has no triangles.
            let Some(slot) = labels[i].filter(|_| !divides[i]) else {
                continue;
            };
            let mut row = Vec::new();
            for (&a, &b) in face.iter().zip(face.iter().cycle().skip(1)) {
                row.push(a);
                self.along(a, b, &mut row);
            }
            row.retain(|v| used.contains(v) || face.contains(v));
            cells.push(Cell { face: row, slot });
        }
        let mut points = self.points.clone();
        let mut merge = HashMap::new();
        // Points added along a route edge, in order from its first to its second vertex.
        let mut added = HashMap::<Edge, Vec<usize>>::new();
        for route in &self.spaced_runs(routes) {
            let arc = arc_lengths(&self.points, route);
            let extent = *arc.last().unwrap();
            // Two borders of very different counts need rows between them; a gap between nearby
            // borders may hold only one.
            let least = if self.borders.is_none() { 3 } else { 1 };
            let wanted = ((extent / width).round() as usize).max(least);
            if wanted > 65_536 {
                return Ok(None);
            }
            if wanted > route.len() - 1 {
                // The route has fewer vertices than the spacing needs: keep them all and
                // split its longest edges, so the cut's sampling follows the density.
                let mut parts = vec![1; route.len() - 1];
                // Nonnegative lengths sort by their bits. Earlier edges win ties.
                let priority = |i: usize, count: usize| {
                    let length = (arc[i + 1] - arc[i]) / count as f64;
                    Longest {
                        length: length.to_bits(),
                        edge: std::cmp::Reverse(i),
                    }
                };
                let mut longest =
                    BinaryHeap::from((0..parts.len()).map(|i| priority(i, 1)).collect::<Vec<_>>());
                for _ in parts.len()..wanted {
                    budget.check()?;
                    let mut top = longest.peek_mut().unwrap();
                    let std::cmp::Reverse(i) = top.edge;
                    parts[i] += 1;
                    *top = priority(i, parts[i]);
                }
                for (w, &count) in route.windows(2).zip(&parts) {
                    budget.check()?;
                    let (a, b) = (points[w[0]], points[w[1]]);
                    let inner: Vec<_> = (1..count)
                        .map(|k| {
                            let t = k as f64 / count as f64;
                            points.push(std::array::from_fn(|i| {
                                (f64::from(a[i]) * (1. - t) + f64::from(b[i]) * t) as f32
                            }));
                            points.len() - 1
                        })
                        .collect();
                    if !inner.is_empty() {
                        added.insert((w[0], w[1]), inner);
                    }
                }
                continue;
            }
            let steps = wanted;
            let mut keep = vec![0];
            keep.extend(
                (1..steps).map(|i| closest_station(&arc, extent * i as f64 / steps as f64, false)),
            );
            keep.push(route.len() - 1);
            keep.sort_unstable();
            keep.dedup();
            let stations: Vec<_> = keep.iter().map(|&k| arc[k]).collect();
            for (i, &v) in route.iter().enumerate() {
                merge.insert(v, route[keep[closest_station(&stations, arc[i], false)]]);
            }
        }
        let merged = |row: &mut Vec<usize>| {
            let mut seen = HashSet::new();
            for v in row.iter_mut() {
                if let Some(&replacement) = merge.get(v) {
                    *v = replacement;
                }
            }
            row.retain(|&v| seen.insert(v));
        };
        let extended = |row: &mut Vec<usize>| {
            if !added.is_empty() {
                let mut split = Vec::with_capacity(row.len());
                for (i, &v) in row.iter().enumerate() {
                    split.push(v);
                    let w = row[(i + 1) % row.len()];
                    if let Some(inner) = added.get(&(v, w)) {
                        split.extend(inner.iter().copied());
                    } else if let Some(inner) = added.get(&(w, v)) {
                        split.extend(inner.iter().rev().copied());
                    }
                }
                *row = split;
            }
        };
        cells.retain_mut(|Cell { face, .. }| {
            merged(face);
            // Points added to a cell that merged into an edge would use that edge twice.
            let area = face.len() >= 3;
            if area {
                extended(face);
            }
            area
        });
        let mut loops = if self.half {
            let borders = self.borders.as_ref().expect("half a surface has borders");
            borders.loops.clone()
        } else {
            self.rims.clone()
        };
        for row in &mut loops {
            merged(row);
            extended(row);
        }
        if !even_borders(&mut points, &mut cells, &mut loops, &self.fixed) {
            return Ok(None);
        }
        let mut rows = self.rows.clone();
        rows.resize(points.len(), None);
        let (polygons, slots): (Vec<_>, Vec<_>) =
            cells.into_iter().map(|cell| (cell.face, cell.slot)).unzip();
        let border = loops.iter().map(Vec::len).sum();
        Ok(Some(Guide {
            context: sources.source(border, points, polygons, budget)?,
            slots,
            loops,
            rows,
        }))
    }

    /// The sampled cut sets for each count in `counts`, in that order. Cut counts share
    /// station pairs, so each pair's shortest path is found once for all of them.
    pub fn routes(&self, counts: &[usize], budget: &Budget) -> Result<Vec<Vec<Vec<usize>>>, Error> {
        let joins: Vec<_> = counts.iter().map(|&cuts| self.joins(cuts)).collect();
        let pairs: BTreeSet<_> = joins
            .iter()
            .flatten()
            .flat_map(|join| join.ends.iter().copied())
            .collect();
        let paths: HashMap<_, _> = pairs
            .into_par_iter()
            .map(|(a, b)| {
                let route = self.path(a, b, budget)?;
                let length = route
                    .windows(2)
                    .map(|w| length(self.points[w[0]], self.points[w[1]]))
                    .sum::<f64>();
                Ok(((a, b), Path { route, length }))
            })
            .collect::<Result<_, Error>>()?;
        Ok(joins
            .into_iter()
            .flat_map(|joins| Self::sampled(joins, &paths))
            .collect())
    }

    /// The 900 shortest straight station joins for `cuts` cuts, with their lengths.
    fn joins(&self, cuts: usize) -> Vec<Join> {
        let stations = [&self.rims[0], &self.rims[1]].map(|rim| {
            let mut closed = rim.clone();
            closed.push(rim[0]);
            let mut arc = arc_lengths(&self.points, &closed);
            let total = arc.pop().unwrap();
            arc.iter_mut().for_each(|d| *d /= total);
            arc
        });
        let choose = |side: usize, offset: f64, sense: f64, warp: f64| {
            (0..cuts)
                .map(|i| {
                    let t = (offset
                        + sense * (i as f64 / cuts as f64 + if i == 2 { warp } else { 0. }))
                    .rem_euclid(1.);
                    self.rims[side][closest_station(&stations[side], t, true)]
                })
                .collect::<Vec<_>>()
        };
        let outer_side = usize::from(self.rims[1].len() > self.rims[0].len());
        let inner_side = 1 - outer_side;
        let warps: &[f64] = if cuts == 2 {
            &[0.]
        } else {
            &[0., -0.08, 0.08, -0.13, 0.13]
        };
        let mut joins = HashSet::new();
        for phase in 0..12 {
            let outer = choose(
                outer_side,
                phase as f64 / 36.,
                1.,
                (1. / 36. - phase as f64 / 180.).min(0.),
            );
            for phase in 0..self.rims[inner_side].len().min(32) {
                let offset = phase as f64 / self.rims[inner_side].len().min(32) as f64;
                for sense in [-1., 1.] {
                    for &warp in warps {
                        let inner = choose(inner_side, offset, sense, warp);
                        joins.insert(
                            outer
                                .iter()
                                .copied()
                                .zip(inner)
                                .collect::<Vec<(usize, usize)>>(),
                        );
                    }
                }
            }
        }
        let mut joins: Vec<_> = joins
            .into_iter()
            .map(|ends: Vec<Edge>| Join {
                length: ends
                    .iter()
                    .map(|&(a, b)| length(self.points[a], self.points[b]))
                    .sum::<f64>(),
                ends,
            })
            .collect();
        joins.sort_unstable_by(|a, b| {
            a.length
                .total_cmp(&b.length)
                .then_with(|| a.ends.cmp(&b.ends))
        });
        joins.truncate(900);
        joins
    }

    /// About 42 cut sets sampled evenly from `joins` ranked by their paths' lengths.
    fn sampled(joins: Vec<Join>, paths: &HashMap<Edge, Path>) -> Vec<Vec<Vec<usize>>> {
        let mut routes: Vec<_> = joins
            .into_iter()
            .filter_map(|Join { ends, .. }| {
                let records: Vec<_> = ends.iter().map(|end| &paths[end]).collect();
                let mut used = HashSet::new();
                if records.iter().any(|path| {
                    path.route.is_empty() || path.route.iter().any(|&v| !used.insert(v))
                }) {
                    return None;
                }
                let lengths = records.iter().map(|r| r.length);
                let score = lengths.clone().sum::<f64>() + 0.35 * lengths.fold(0., f64::max);
                Some(Ranked { score, ends })
            })
            .collect();
        let paths_for = |ends: Vec<Edge>| {
            ends.into_iter()
                .map(|end| paths[&end].route.clone())
                .collect()
        };
        routes.sort_unstable_by(|a, b| {
            a.score.total_cmp(&b.score).then_with(|| {
                a.ends
                    .iter()
                    .map(|end| &paths[end].route)
                    .cmp(b.ends.iter().map(|end| &paths[end].route))
            })
        });
        let step = (routes.len() / 42).max(1);
        routes
            .into_iter()
            .step_by(step)
            .map(|ranked| paths_for(ranked.ends))
            .collect()
    }
}

pub(super) fn arc_lengths(points: &[Point], rows: &[usize]) -> Vec<f64> {
    let mut distance = 0.;
    std::iter::once(0.)
        .chain(rows.windows(2).map(|w| {
            distance += length(points[w[0]], points[w[1]]);
            distance
        }))
        .collect()
}

/// How far apart two stations are, as a share of a row that may close on itself.
pub(super) fn station_gap(a: f64, b: f64, cyclic: bool) -> f64 {
    let miss = (a - b).abs();
    if cyclic { miss.min(1. - miss) } else { miss }
}

pub(super) fn closest_station(stations: &[f64], target: f64, cyclic: bool) -> usize {
    let distance = |station: f64| station_gap(target, station, cyclic);
    (0..stations.len())
        .min_by(|&a, &b| distance(stations[a]).total_cmp(&distance(stations[b])))
        .unwrap()
}

/// Give every piece an even border by splitting edges between pieces, or edges along a mirror
/// plane, which belong to one piece. `loops` keep the points their borders gain.
fn even_borders(
    points: &mut Vec<Point>,
    cells: &mut [Cell],
    loops: &mut [Vec<usize>],
    fixed: &BTreeSet<Edge>,
) -> bool {
    let pieces = cells
        .iter()
        .map(|cell| cell.slot as usize + 1)
        .max()
        .unwrap_or(0);
    loop {
        let mut owners = HashMap::<_, Vec<_>>::new();
        for (i, cell) in cells.iter().enumerate() {
            for e in edges(&cell.face) {
                owners.entry(e).or_default().push(i);
            }
        }
        if owners.values().any(|rows| rows.len() > 2) {
            return false;
        }
        // The longest edge between each two pieces, and between a piece and a plane.
        let longer = |a: Edge, b: Edge| {
            length(points[a.0], points[a.1])
                .total_cmp(&length(points[b.0], points[b.1]))
                .then_with(|| a.cmp(&b))
        };
        let mut parity = vec![false; pieces];
        let mut shared = BTreeMap::<(usize, usize), Edge>::new();
        let mut open = BTreeMap::<usize, Edge>::new();
        for (&e, rows) in &owners {
            match *rows.as_slice() {
                [i] => {
                    let piece = cells[i].slot as usize;
                    parity[piece] ^= true;
                    if !fixed.contains(&e) {
                        let old = open.entry(piece).or_insert(e);
                        *old = std::cmp::max_by(*old, e, |&a, &b| longer(a, b));
                    }
                }
                [i, j] if cells[i].slot != cells[j].slot => {
                    let (p, q) = (cells[i].slot as usize, cells[j].slot as usize);
                    parity[p] ^= true;
                    parity[q] ^= true;
                    let old = shared.entry(edge(p, q)).or_insert(e);
                    *old = std::cmp::max_by(*old, e, |&a, &b| longer(a, b));
                }
                _ => (),
            }
        }
        let Some(first) = parity.iter().position(|&odd| odd) else {
            return true;
        };
        let joint = shared
            .iter()
            .filter(|&(&(p, q), _)| parity[p] && parity[q])
            .map(|(_, &e)| e)
            .max_by(|&a, &b| longer(a, b));
        let split = if let Some(e) = joint {
            vec![e]
        } else {
            // Splitting an edge on every step of the way to another odd piece or to a plane
            // changes only the two ends.
            let mut from = BTreeMap::from([(first, first)]);
            let mut pending = VecDeque::from([first]);
            let mut found = None;
            while let Some(p) = pending.pop_front() {
                if let Some(&e) = open.get(&p) {
                    found = Some((p, Some(e)));
                    break;
                }
                if p != first && parity[p] {
                    found = Some((p, None));
                    break;
                }
                for &(a, b) in shared.keys() {
                    let q = if a == p {
                        b
                    } else if b == p {
                        a
                    } else {
                        continue;
                    };
                    if let std::collections::btree_map::Entry::Vacant(entry) = from.entry(q) {
                        entry.insert(p);
                        pending.push_back(q);
                    }
                }
            }
            let Some((mut p, last)) = found else {
                return false;
            };
            let mut split: Vec<_> = last.into_iter().collect();
            while p != first {
                split.push(shared[&edge(p, from[&p])]);
                p = from[&p];
            }
            split
        };
        for (a, b) in split {
            let v = points.len();
            points.push(midpoint(points[a], points[b]));
            for &i in &owners[&(a, b)] {
                let row = &mut cells[i].face;
                let j = edges(row).position(|e| e == (a, b)).unwrap();
                row.insert(j + 1, v);
            }
            for ring in &mut *loops {
                let found = edges(ring).position(|e| e == (a, b));
                if let Some(j) = found {
                    ring.insert(j + 1, v);
                }
            }
        }
    }
}

fn condition(points: &[Point], face: &[usize]) -> f64 {
    (0..face.len())
        .map(|i| {
            let p = points[face[i]];
            let a = sub(points[face[(i + face.len() - 1) % face.len()]], p);
            let b = sub(points[face[(i + 1) % face.len()]], p);
            (mathutils_dot(a, a) + mathutils_dot(b, b))
                / (2. * mathutils_length(cross(a, b))).max(1e-30)
        })
        .fold(1., f64::max)
}

/// A vertex and where it moves.
struct MovedVertex {
    vertex: usize,
    position: Point,
}

fn improve_corners(
    layout: &mut crate::adaptive::Input,
    source: &TriangleDistance,
    budget: &Budget,
) -> Result<(), Error> {
    let crate::adaptive::Input {
        boundary: rim,
        points,
        faces,
    } = layout;
    let defects = |faces: &[Vec<usize>], points: &[Point]| {
        faces
            .iter()
            .enumerate()
            .map(|(face, f)| Defect {
                condition: condition(points, f),
                face,
            })
            .filter(|defect| defect.condition > 100.)
            .collect::<Vec<_>>()
    };
    let mut order = defects(faces, points);
    order.sort_by(|a, b| b.condition.total_cmp(&a.condition));
    for Defect { face: i, .. } in order {
        budget.check()?;
        let face = &faces[i];
        let mut grade = condition(points, face);
        let mut best = None;
        for (k, (a, b)) in edges(face).enumerate() {
            if let Some((j, other)) = faces
                .iter()
                .enumerate()
                .find(|&(j, f)| j != i && edges(f).any(|e| e == (a, b)))
                && let Some(choices) =
                    crate::region_context::untangle::quad_edge_rotations(face, other, k)
            {
                for [u, v] in choices {
                    // The rotated edge must be new, or it would join more than two faces.
                    let joined = edge(u[0], u[3]);
                    if faces.iter().any(|f| edges(f).any(|e| e == joined)) {
                        continue;
                    }
                    let cost = condition(points, &u).max(condition(points, &v));
                    if cost < grade
                        && [u.as_slice(), v.as_slice()]
                            .into_iter()
                            .all(|f| crate::face_checks::valid_indexed(points, f))
                    {
                        grade = cost;
                        best = Some(Rotation {
                            other: j,
                            first: u,
                            second: v,
                        });
                    }
                }
            }
        }
        if let Some(Rotation {
            other,
            first,
            second,
        }) = best
        {
            faces[i] = first;
            faces[other] = second;
        }
    }
    for _ in 0..6 {
        budget.check()?;
        let Some(Defect {
            condition: defect,
            face: index,
        }) = defects(faces, points)
            .into_iter()
            .max_by(|a, b| a.condition.total_cmp(&b.condition))
        else {
            break;
        };
        let mut grade = defect;
        let mut best = None;
        for &v in faces[index].iter().filter(|&&v| v >= *rim) {
            let touched: Vec<_> = faces.iter().filter(|face| face.contains(&v)).collect();
            let neighbors: BTreeSet<_> = touched
                .iter()
                .flat_map(|face| edges(face))
                .filter_map(|(a, b)| {
                    if a == v {
                        Some(b)
                    } else if b == v {
                        Some(a)
                    } else {
                        None
                    }
                })
                .collect();
            let original = points[v];
            let center = crate::vector::mean(neighbors.iter().map(|&w| points[w]));
            let targets: Vec<_> = std::iter::once(center)
                .chain(neighbors.iter().map(|&w| midpoint(points[w], center)))
                .collect();
            for target in targets {
                for move_by in [0.7, 0.35, 0.15] {
                    let position =
                        std::array::from_fn(|k| original[k] + (target[k] - original[k]) * move_by);
                    points[v] = source.nearest(position, budget)?.point;
                    let cost = touched
                        .iter()
                        .map(|f| condition(points, f))
                        .fold(1., f64::max);
                    if cost < grade
                        && touched
                            .iter()
                            .all(|f| crate::face_checks::valid_indexed(points, f))
                    {
                        grade = cost;
                        best = Some(MovedVertex {
                            vertex: v,
                            position: points[v],
                        });
                    }
                }
            }
            points[v] = original;
        }
        let Some(MovedVertex { vertex, position }) = best else {
            break;
        };
        points[vertex] = position;
    }
    Ok(())
}

/// The band a sector search fills.
pub struct SectorBand<'a> {
    pub ctx: &'a RegionContext,
    pub rings: &'a [Vec<usize>],
    pub faces: &'a [usize],
    /// The surface the cuts follow, its mirror seam exactly on the plane, and its faces.
    pub surface: &'a MeshInput,
    pub surface_faces: &'a [usize],
    /// The border edges as the new faces run along them.
    pub winding: &'a [Edge],
    pub mirrors: &'a super::RimMaps,
    /// Rows kept beside every border.
    pub collars: usize,
}

/// A layout whose boundary rows are the band's fixed borders, from one whose boundary is that
/// of `guide`, reflected across `axes`. Points on a seam become interior. Seams off
/// their plane get a row of faces between the two sides.
fn whole(
    input: crate::adaptive::Input,
    guide: &[Option<usize>],
    borders: &[Point],
    winding: &[Edge],
    mirrors: &super::RimMaps,
    axes: &[usize],
    planes: [Option<f32>; 3],
) -> crate::adaptive::Input {
    let mut points = borders.to_vec();
    let mut on_seam = vec![[false; 3]; points.len()];
    let place: Vec<_> = input
        .points
        .iter()
        .enumerate()
        .map(|(i, &p)| {
            guide.get(i).copied().flatten().unwrap_or_else(|| {
                points.push(p);
                on_seam.push(std::array::from_fn(|k| {
                    i < input.boundary && planes[k] == Some(p[k])
                }));
                points.len() - 1
            })
        })
        .collect();
    let mut faces: Vec<Vec<usize>> = input
        .faces
        .iter()
        .map(|face| face.iter().map(|&v| place[v]).collect())
        .collect();
    let border: BTreeSet<_> = winding.iter().map(|&(a, b)| edge(a, b)).collect();
    for &axis in axes {
        let across = planes[axis] != Some(0.);
        let mut row = Vec::new();
        if across {
            for &(a, b) in winding {
                // The end of a crossing edge on this side starts a seam.
                for (v, w) in [(a, b), (b, a)] {
                    if borders[v][axis] > 0. && borders[w][axis] < 0. {
                        on_seam[v][axis] = true;
                    }
                }
            }
            row = seam_edges(&faces, &border, |v| on_seam[v][axis]);
            spread_seam(&mut points, &row, axis, |v| v < borders.len());
        }
        let partners = mirrors
            .iter()
            .find(|mirror| mirror.mask == 1 << axis)
            .map(|mirror| &mirror.partners)
            .expect("each axis has a mirror");
        let mut image: HashMap<_, _> = partners.iter().copied().enumerate().collect();
        for f in 0..faces.len() {
            let mirrored = crate::reflection::reversed_winding(&faces[f])
                .map(|&v| {
                    *image.entry(v).or_insert_with(|| {
                        if on_seam[v][axis] && !across {
                            return v;
                        }
                        let mut p = points[v];
                        p[axis] = -p[axis];
                        points.push(p);
                        on_seam.push(on_seam[v]);
                        points.len() - 1
                    })
                })
                .collect();
            faces.push(mirrored);
        }
        faces.extend(
            row.into_iter()
                .map(|(a, b)| vec![b, a, image[&a], image[&b]]),
        );
    }
    crate::adaptive::Input {
        boundary: borders.len(),
        points,
        faces,
    }
}

/// The edges only one face uses between points on the seam, as that face runs along them.
fn seam_edges(
    faces: &[Vec<usize>],
    border: &BTreeSet<Edge>,
    on_seam: impl Fn(usize) -> bool,
) -> Vec<Edge> {
    let directed = |face: &Vec<usize>| -> Vec<Edge> {
        face.iter()
            .copied()
            .zip(face.iter().copied().cycle().skip(1))
            .collect()
    };
    let used: HashSet<_> = faces.iter().flat_map(directed).collect();
    faces
        .iter()
        .flat_map(directed)
        .filter(|&(a, b)| {
            on_seam(a) && on_seam(b) && !used.contains(&(b, a)) && !border.contains(&edge(a, b))
        })
        .collect()
}

/// Move the seams' points off the plane, as far as the border points at their ends are.
fn spread_seam(points: &mut [Point], row: &[Edge], axis: usize, fixed: impl Fn(usize) -> bool) {
    let next: HashMap<_, _> = row.iter().copied().collect();
    let ends: HashSet<_> = row.iter().map(|&(_, b)| b).collect();
    let mut starts: Vec<_> = row
        .iter()
        .map(|&(a, _)| a)
        .filter(|a| !ends.contains(a) || fixed(*a))
        .collect();
    starts.sort_unstable();
    for start in starts {
        let mut run = vec![start];
        while let Some(&v) = next.get(&run[run.len() - 1]) {
            run.push(v);
            if fixed(v) {
                break;
            }
        }
        let arc = arc_lengths(points, &run);
        let (first, last) = (run[0], run[run.len() - 1]);
        // A seam that turns onto another plane has a border point at one end only.
        let from = points[if fixed(first) { first } else { last }][axis];
        let to = points[if fixed(last) { last } else { first }][axis];
        for (&v, at) in run.iter().zip(&arc).filter(|&(&v, _)| !fixed(v)) {
            points[v][axis] = from + (to - from) * (at / arc[arc.len() - 1]) as f32;
        }
    }
}

/// `input` with `count` rows added along its borders, inside its first cells.
fn collared(
    input: crate::adaptive::Input,
    winding: &[Edge],
    count: usize,
) -> crate::adaptive::Input {
    let crate::adaptive::Input {
        boundary,
        mut points,
        mut faces,
    } = input;
    let border: BTreeSet<_> = winding.iter().map(|&(a, b)| edge(a, b)).collect();
    let mut inward = vec![BTreeSet::new(); boundary];
    let mut across = vec![0; boundary];
    for face in &faces {
        for (i, &v) in face.iter().enumerate().filter(|&(_, &v)| v < boundary) {
            across[v] = face[(i + 2) % face.len()];
            for w in [
                face[(i + 1) % face.len()],
                face[(i + face.len() - 1) % face.len()],
            ] {
                if !border.contains(&edge(v, w)) {
                    inward[v].insert(w);
                }
            }
        }
    }
    let first = points.len();
    for row in 1..=count {
        let depth = row as f32 / (count + 1) as f32;
        for v in 0..boundary {
            // A border point inside one face alone has only that face's far corner ahead.
            let target = if inward[v].is_empty() {
                points[across[v]]
            } else {
                crate::vector::mean(inward[v].iter().map(|&w| points[w]))
            };
            let p = points[v];
            points.push(std::array::from_fn(|k| p[k] + (target[k] - p[k]) * depth));
        }
    }
    let at = |row: usize, v: usize| {
        if row == 0 {
            v
        } else {
            first + (row - 1) * boundary + v
        }
    };
    for v in faces.iter_mut().flatten().filter(|v| **v < boundary) {
        *v = at(count, *v);
    }
    for row in 0..count {
        faces.extend(
            winding
                .iter()
                .map(|&(a, b)| vec![at(row, a), at(row, b), at(row + 1, b), at(row + 1, a)]),
        );
    }
    crate::adaptive::Input {
        boundary,
        points,
        faces,
    }
}

/// The best fill of `band` made by cutting it into disks and filling each.
#[allow(clippy::too_many_arguments)]
pub fn contender(
    band: &SectorBand<'_>,
    density: crate::fill_options::FaceTarget,
    wanted: f64,
    request: crate::fill_score::Request,
    scan: crate::density_inset::Scan,
    seam: &crate::work_queue::Seam,
    source: &TriangleDistance,
    scoring: Option<&crate::disk_input::RowSource>,
    exterior: crate::region_context::untangle::LayoutBoundary<'_>,
    outside: &crate::flow::OutsideContext,
    materials: SectorMaterials,
    budget: &Budget,
) -> Result<Contender, Fault> {
    let &SectorBand {
        ctx,
        rings,
        faces,
        winding,
        mirrors,
        collars,
        ..
    } = band;
    // With no cut set to fill, the audit records why.
    let none = |reason: &str| {
        budget.journal.refusal(
            "refused band sectors",
            [crate::candidate_audit::Part::new("cuts", 0.)],
            vec![crate::candidate_audit::Refusal {
                reason: reason.into(),
                trials: 1,
            }],
        );
        Ok(Contender {
            fit: None,
            stopped: false,
        })
    };
    // The sector surface numbers each rim separately, so the rims cannot share a vertex.
    let distinct: BTreeSet<_> = rings.iter().flatten().collect();
    if distinct.len() != rings.iter().map(Vec::len).sum::<usize>() {
        return none("Two borders share a vertex.");
    }
    // One side of each mirror plane is filled and then reflected.
    let axes: Vec<_> = (0..3)
        .filter(|&axis| mirrors.iter().any(|mirror| mirror.mask == 1 << axis))
        .collect();
    /// The sector surface, its candidate cut sets and the selected faces' area.
    struct Prepared {
        surface: Surface,
        routes: Vec<Vec<Vec<usize>>>,
        area: f64,
    }
    let prepared = (|| {
        let surface = match Surface::new(band.surface, rings, band.surface_faces, &axes, budget)? {
            Ok(surface) => surface,
            Err(reason) => return Ok(Err(reason)),
        };
        let routes = surface.cut_sets(budget)?;
        let area = faces
            .iter()
            .map(|&f| {
                f64::from(crate::density_inset::newell_area(
                    ctx.corners(f).iter().map(|&v| ctx.point(v as usize)),
                ))
            })
            .sum::<f64>();
        Ok::<_, Error>(Ok(Prepared {
            surface,
            routes,
            area,
        }))
    })()?;
    let Prepared {
        surface,
        routes,
        area,
    } = match prepared {
        Ok(prepared) if prepared.routes.is_empty() => {
            return none("No cuts between the borders leave only disks.");
        }
        Ok(prepared) => prepared,
        Err(reason) => return none(reason),
    };
    let borders: Vec<_> = rings.iter().flatten().map(|&v| ctx.point(v)).collect();
    let maps: Vec<_> = mirrors.iter().map(|mirror| mirror.mask).collect();
    // Toward a count, the rows beside the borders take their faces from the sectors' share.
    let counted = density.reference == crate::fill_options::Reference::Source;
    let inner = if counted {
        (wanted - (collars * borders.len()) as f64).max(borders.len() as f64 / 2.)
    } else {
        wanted
    };
    let width = (area / inner).sqrt();
    // Between two borders of very different counts, faces widen toward the longer one.
    let spacing = if surface.borders.is_some() {
        width
    } else {
        width * 1.25
    };
    let source_fit = crate::disk_input::RowSource::for_faces(ctx, exterior.replaced, budget)?;
    let trace = crate::budget::tracing();
    // The least cost any unfolded set has reached. A set whose cost must exceed it cannot
    // be chosen, so its remaining checks are skipped.
    let reached = std::sync::atomic::AtomicU64::new(f64::INFINITY.to_bits());
    let limited = std::sync::atomic::AtomicBool::new(false);
    let found_one = std::sync::Once::new();
    let beaten =
        |bound: f64| bound > f64::from_bits(reached.load(std::sync::atomic::Ordering::Relaxed));
    // Each cut set's guide surface, shared by its quick and full jobs of both kinds, or none
    // where the cuts do not divide the band. The jobs run on coordinator threads, so waiting for
    // another job's guide never holds a pool thread.
    let guides: Vec<_> = routes
        .iter()
        .map(|_| std::sync::Mutex::new(None::<Option<std::sync::Arc<Guide>>>))
        .collect();
    // Row counts and coarseness levels often cut a band alike.
    let sources = &ctx.row_cache.of::<crate::disk_input::RowCache>().resampled;
    let guide_of = |place: usize, budget: &Budget| -> Result<_, Error> {
        let mut held = guides[place].lock().unwrap();
        if let Some(guide) = &*held {
            return Ok(guide.clone());
        }
        let guide = surface
            .guide(&routes[place], spacing, sources, budget)?
            .map(std::sync::Arc::new);
        Ok(held.insert(guide).clone())
    };
    // A set that passed every check but ran out of time before it was scored.
    let unscored = std::sync::Mutex::new(None::<Expanded>);
    // Each cut set's sectors are filled with inset grids or with surface rows aimed at the
    // Density count. Along a short concave stretch of rim an inset grid fans its rows into
    // slivers that fold; rows follow the stretch.
    let fit_with = |place: usize,
                    rows: bool,
                    refinement: crate::budget::Refinement,
                    budget: &Budget|
     -> Result<Option<Graded>, Fault> {
        budget.check()?;
        let pieces = routes[place].len();
        // A refused cut set produces no candidate, so the audit records why.
        // A joined band that fails a check is described by its count, narrowest corner and gap.
        let tested = std::cell::Cell::new([0f64; 3]);
        let refused = |reason: String| {
            let [faces, corner, gap] = tested.get();
            budget.journal.refusal(
                "refused band sectors",
                [
                    crate::candidate_audit::Part::new("cuts", pieces as f64),
                    crate::candidate_audit::Part::new("rows", f64::from(rows)),
                    crate::candidate_audit::Part::new("faces", faces),
                    crate::candidate_audit::Part::new("corner", corner),
                    crate::candidate_audit::Part::new("gap", gap),
                ],
                vec![crate::candidate_audit::Refusal { reason, trials: 1 }],
            );
            Ok(None)
        };
        let Some(guide) = guide_of(place, budget)? else {
            return refused("The cuts do not divide the band into one piece each.".into());
        };
        let Guide {
            context,
            slots,
            loops,
            rows: guide_rows,
        } = &*guide;
        // The guide has its own faces, so a count is shared among those.
        let asked = if counted {
            crate::fill_options::FaceTarget::source(
                inner / f64::from(1 << axes.len()) / slots.len() as f64,
            )
        } else {
            density
        };
        let boundary: Vec<_> = loops.iter().flatten().map(|&v| guide_rows[v]).collect();
        let fitted = crate::budget::with_refinement(refinement, || {
            materials(context, loops.clone(), slots.clone(), rows, asked, budget)
        });
        let layout = match fitted {
            Ok(MaterialBandFill {
                fill,
                limited: stopped,
                ..
            }) => {
                if stopped {
                    limited.store(true, std::sync::atomic::Ordering::Relaxed);
                }
                fill.layout
            }
            Err(error) if error.is_refusal() => {
                return refused(error.to_string());
            }
            Err(error) => return Err(error),
        };
        let measured = (|| -> Result<Result<Graded, &'static str>, Error> {
            let mut input = layout.input.as_ref().clone();
            improve_corners(&mut input, source, budget)?;
            let mut input = whole(
                input,
                &boundary,
                &borders,
                winding,
                mirrors,
                &axes,
                surface.planes,
            );
            if collars > 0 || surface.planes.iter().flatten().any(|&plane| plane != 0.) {
                if collars > 0 {
                    input = collared(input, winding, collars);
                }
                let layout = Expanded::mapped(input.boundary, input.points, input.faces);
                let partners = super::layout_maps(mirrors, &layout, budget)?;
                let smoothed = crate::physical_relax::smooth_mapped(
                    &layout,
                    &maps,
                    &partners,
                    None,
                    &[],
                    budget,
                    Some(source),
                )?;
                input = smoothed.unwrap_or(layout).input.as_ref().clone();
            }
            let count = input.faces.len() as f64;
            if crate::density_inset::density_distance(
                count * density.factor / wanted,
                density.factor,
                scan,
            )
            .is_none()
            {
                return Ok(Err("Its face count moves against the requested direction."));
            }
            // The other parts of the score are never negative.
            if beaten(crate::fill_score::density_cost(
                request
                    .faces
                    .map_or(0., |faces| crate::fill_score::density_miss(count, faces)),
            )) {
                return Ok(Err("A better set was already found."));
            }
            let c = input
                .faces
                .iter()
                .map(|f| condition(&input.points, f))
                .fold(1., f64::max);
            tested.set([count, c, 0.]);
            if c > 125. {
                return Ok(Err("A face corner is too narrow."));
            }
            if !seam.admits(&mirrors.seated(&input.points), &input.faces) {
                return Ok(Err("A face crosses the mirror plane."));
            }
            if !crate::band_intersection::valid(&input.points, &input.faces, budget)? {
                return Ok(Err("The band intersects itself between its fixed rims."));
            }
            if !exterior.clear(&input.points, &input.faces, budget)? {
                return Ok(Err("The band intersects a face outside the selection."));
            }
            let layout = Expanded::mapped(input.boundary, input.points, input.faces);
            let gap = crate::disk_input::layout_gap(&layout, &source_fit, budget)?
                / (area / count).sqrt();
            tested.set([count, c, gap]);
            if gap > budget.surface_tolerance {
                return Ok(Err("The band does not cover its source surface."));
            }
            let rated = (|| {
                let mut rated = crate::disk_input::RowSource::rated_against(
                    scoring, &layout, outside, request, budget,
                )?;
                // A band scored against its source was already checked for folds on it.
                if scoring.is_none() {
                    rated.rank.fit.folded = !source_fit.unfolded(
                        usize::MAX,
                        &layout.input.points,
                        &layout.input.faces,
                        budget,
                    )?;
                }
                Ok(rated)
            })();
            if matches!(rated, Err(Error::Timeout)) {
                unscored.lock().unwrap().get_or_insert(layout.clone());
            }
            let rated = rated?;
            let rank = rated.rank;
            found_one.call_once(|| {
                if let Some(left) = budget.remaining() {
                    budget.shorten_search(left * crate::budget::SEARCH_SHARE);
                }
            });
            if rank.clean() {
                reached.fetch_min(rank.cost.to_bits(), std::sync::atomic::Ordering::Relaxed);
            }
            let score = rated
                .score()
                .term("cuts", pieces as f64)
                .term("rows", f64::from(rows));
            let layout = layout.assessed(budget, "band sector fit", score, &[]);
            if trace {
                eprintln!("sector fit cuts={pieces} rows={rows} condition={c:.1} rank={rank:?}");
            }
            Ok(Ok(Graded { rated, layout }))
        })();
        match measured {
            Ok(Ok(graded)) => Ok(Some(graded)),
            Ok(Err(reason)) => refused(reason.into()),
            // One cut set's failure leaves the others in play.
            Err(error @ Error::Solve { .. }) => refused(error.to_string()),
            Err(error) => Err(error.into()),
        }
    };
    // The cut sets are what compete here. A sector first takes its first good fill, so that more
    // sets finish in the time there is. Those that do not join then compare all of their sector
    // fills. An exhaustive search does so from the start.
    let refinement = crate::budget::current_refinement();
    let staged = refinement.started.is_some() && !refinement.first_found;
    let joined: Vec<_> = (0..2 * routes.len())
        .map(|_| std::sync::atomic::AtomicBool::new(false))
        .collect();
    let fit =
        |CutJob { set, quick, rows }: CutJob, budget: &Budget| -> Result<Option<Graded>, Fault> {
            if joined[set].load(std::sync::atomic::Ordering::Relaxed) {
                return Ok(None);
            }
            let refinement = crate::budget::Refinement {
                first_found: quick || refinement.first_found,
                ..refinement
            };
            let graded = fit_with(set / 2, rows, refinement, budget)?;
            joined[set].fetch_or(graded.is_some(), std::sync::atomic::Ordering::Relaxed);
            Ok(graded)
        };
    let mut best: Option<Graded> = None;
    let jobs = [true, false]
        .into_iter()
        .filter(|&quick| staged || !quick)
        .flat_map(|quick| {
            (0..joined.len()).map(move |set| CutJob {
                set,
                quick,
                rows: set % 2 == 1,
            })
        })
        .collect();
    let found = crate::budget::concurrently_in(
        CUTS_AT_ONCE,
        budget,
        jobs,
        fit,
        // A fill far from the requested count does not cut short the search for a nearer one.
        |r| matches!(r, Ok(Some(Graded { rated, .. })) if rated.rank.clean() && rated.rank.near_count()),
    );
    for result in found {
        match result {
            Ok(Some(graded))
                if best
                    .as_ref()
                    .is_none_or(|old| graded.rated.rank < old.rated.rank) =>
            {
                best = Some(graded);
            }
            Ok(_) => (),
            Err(error) if error.is_timeout() => {
                limited.store(true, std::sync::atomic::Ordering::Relaxed);
            }
            Err(error) => return Err(error),
        }
    }
    let fit = match best {
        Some(Graded { rated, layout }) => Some(super::Banded {
            layout,
            rated: Some(rated),
        }),
        None => unscored.into_inner().unwrap().map(|layout| super::Banded {
            layout,
            rated: None,
        }),
    };
    Ok(Contender {
        fit,
        stopped: limited.into_inner(),
    })
}
