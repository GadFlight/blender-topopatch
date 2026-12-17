// SPDX-License-Identifier: CC0-1.0
//! Divide an uneven annular surface into disks using temporary curves on the source.
use crate::{
    Point,
    budget::Budget,
    errors::{Error, SolveError},
    mesh_input::MeshInput,
    region_context::RegionContext,
    surface_projector::TriangleDistance,
    vector::{cross, edge, mathutils_dot, mathutils_length, sub},
    work_queue::Expanded,
};
use pyo3::prelude::*;
use rayon::prelude::*;
use std::{
    cmp::Ordering,
    collections::{BTreeSet, BinaryHeap, HashMap, HashSet, VecDeque},
    sync::Arc,
};

type Edge = (usize, usize);
/// The cut counts that compete: each cut set splits the band into that many disks.
const CUT_COUNTS: [usize; 2] = [3, 2];

fn length(a: Point, b: Point) -> f64 {
    mathutils_length(sub(a, b))
}

fn edges(face: &[usize]) -> impl Iterator<Item = Edge> + '_ {
    face.iter()
        .copied()
        .zip(face.iter().copied().cycle().skip(1))
        .map(|(a, b)| edge(a, b))
}

fn midpoint(a: Point, b: Point) -> Point {
    std::array::from_fn(|k| (a[k] + b[k]) * 0.5)
}

struct Surface {
    points: Vec<Point>,
    rims: [Vec<usize>; 2],
    original: Vec<Vec<usize>>,
    triangles: Vec<[usize; 3]>,
    parents: Vec<usize>,
    midpoints: HashMap<Edge, usize>,
    original_count: usize,
    face_neighbors: Vec<Vec<(Edge, usize)>>,
    neighbors: Vec<Vec<(usize, f64)>>,
    normal_axis: usize,
}

impl Surface {
    fn new(
        mesh: &MeshInput,
        rings: &[Vec<usize>],
        faces: &[usize],
        budget: &Budget,
    ) -> Result<Self, Error> {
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
        let original_count = points.len();
        let original: Vec<Vec<_>> = faces
            .iter()
            .map(|&f| {
                mesh.topology
                    .face_vertices(f)
                    .iter()
                    .map(|&v| lookup[&(v as usize)])
                    .collect()
            })
            .collect();
        let rims = [
            (0..rings[0].len()).collect(),
            (rings[0].len()..rim_set.len()).collect(),
        ];
        let border: HashSet<_> = rims
            .iter()
            .flat_map(|rim: &Vec<usize>| edges(rim))
            .collect();
        let mut triangles = Vec::new();
        let mut parents = Vec::new();
        let mut midpoints = HashMap::new();
        for (f, face) in original.iter().enumerate() {
            budget.check()?;
            let coords: Vec<_> = face.iter().map(|&v| points[v]).collect();
            for tri in crate::face_checks::triangles(&coords) {
                let mut t = tri.map(|i| face[i]);
                let mut mids = std::array::from_fn::<_, 3, _>(|i| {
                    let (a, b) = edge(t[i], t[(i + 1) % 3]);
                    (!border.contains(&(a, b))).then(|| {
                        *midpoints.entry((a, b)).or_insert_with(|| {
                            let next = points.len();
                            points.push(midpoint(points[a], points[b]));
                            next
                        })
                    })
                });
                let before = triangles.len();
                if let Some(first) = mids.iter().position(Option::is_none) {
                    t.rotate_left(first);
                    mids.rotate_left(first);
                    let [a, b, c] = t;
                    match (mids[1], mids[2]) {
                        (Some(n), Some(o)) => triangles.extend([[a, b, n], [a, n, o], [o, n, c]]),
                        (Some(n), None) => triangles.extend([[a, b, n], [a, n, c]]),
                        (None, Some(o)) => triangles.extend([[a, b, o], [o, b, c]]),
                        (None, None) => triangles.push(t),
                    }
                } else {
                    let [a, b, c] = t;
                    let [m, n, o] = mids.map(Option::unwrap);
                    triangles.extend([[a, m, o], [m, b, n], [o, n, c], [m, n, o]]);
                }
                parents.extend(std::iter::repeat_n(f, triangles.len() - before));
            }
        }
        let mut owners = HashMap::new();
        let mut face_neighbors = vec![Vec::new(); triangles.len()];
        let mut neighbors = vec![Vec::new(); points.len()];
        for (f, triangle) in triangles.iter().enumerate() {
            budget.check()?;
            for e @ (a, b) in edges(triangle) {
                if let Some(g) = owners.insert(e, f) {
                    face_neighbors[f].push((e, g));
                    face_neighbors[g].push((e, f));
                } else {
                    let d = length(points[a], points[b]);
                    neighbors[a].push((b, d));
                    neighbors[b].push((a, d));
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
        Ok(Self {
            points,
            rims,
            original,
            triangles,
            parents,
            midpoints,
            original_count,
            face_neighbors,
            neighbors,
            normal_axis,
        })
    }

    fn path(&self, start: usize, end: usize, budget: &Budget) -> Result<Vec<usize>, Error> {
        #[derive(PartialEq)]
        struct Node(f64, usize);
        impl Eq for Node {}
        impl Ord for Node {
            fn cmp(&self, other: &Self) -> Ordering {
                other
                    .0
                    .total_cmp(&self.0)
                    .then_with(|| other.1.cmp(&self.1))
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
        let mut frontier = BinaryHeap::from([Node(0., start)]);
        distances[start] = 0.;
        while let Some(Node(distance, v)) = frontier.pop() {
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
            for &(w, step) in &self.neighbors[v] {
                // The original interior rows serve only as samples of the surface.
                if w != end && w < self.original_count {
                    continue;
                }
                let cost = distance + step * (1. + 4. * (proximity[v] + proximity[w]));
                if cost < distances[w] {
                    distances[w] = cost;
                    previous[w] = v;
                    frontier.push(Node(cost, w));
                }
            }
        }
        Ok(Vec::new())
    }

    fn label(&self, routes: &[Vec<usize>], budget: &Budget) -> Result<Option<Vec<i32>>, Error> {
        let joins: HashSet<_> = routes
            .iter()
            .flat_map(|path| path.windows(2).map(|w| edge(w[0], w[1])))
            .collect();
        let mut slots = vec![-1; self.triangles.len()];
        let mut slot = 0;
        for first in 0..slots.len() {
            if slots[first] != -1 {
                continue;
            }
            if slot == routes.len() as i32 {
                return Ok(None);
            }
            slots[first] = slot;
            let mut pending = VecDeque::from([first]);
            while let Some(f) = pending.pop_front() {
                budget.check()?;
                for &(e, g) in &self.face_neighbors[f] {
                    if slots[g] == -1 && !joins.contains(&e) {
                        slots[g] = slot;
                        pending.push_back(g);
                    }
                }
            }
            slot += 1;
        }
        Ok((slot == routes.len() as i32).then_some(slots))
    }

    fn guide(
        &self,
        routes: &[Vec<usize>],
        width: f64,
        budget: &Budget,
    ) -> Result<Option<(RegionContext, Vec<i32>)>, Error> {
        let Some(slots) = self.label(routes, budget)? else {
            return Ok(None);
        };
        let mut labels = vec![None; self.original.len()];
        let mut divides = vec![false; self.original.len()];
        for (&parent, &slot) in self.parents.iter().zip(&slots) {
            divides[parent] |= labels[parent].is_some_and(|old| old != slot);
            labels[parent] = Some(slot);
        }
        let mut cells: Vec<_> = self
            .triangles
            .iter()
            .zip(&self.parents)
            .zip(slots)
            .filter(|&((_, &parent), _)| divides[parent])
            .map(|((face, _), slot)| (face.to_vec(), slot))
            .collect();
        let used: HashSet<_> = cells.iter().flat_map(|(f, _)| f.iter().copied()).collect();
        for (i, face) in self.original.iter().enumerate() {
            if divides[i] {
                continue;
            }
            let mut row = Vec::new();
            for (&a, &b) in face.iter().zip(face.iter().cycle().skip(1)) {
                row.push(a);
                if let Some(&mid) = self
                    .midpoints
                    .get(&edge(a, b))
                    .filter(|mid| used.contains(mid))
                {
                    row.push(mid);
                }
            }
            cells.push((row, labels[i].unwrap()));
        }
        let mut points = self.points.clone();
        let mut merge = HashMap::new();
        // Points added along a route edge, in order from its first to its second vertex.
        let mut added = HashMap::<Edge, Vec<usize>>::new();
        for route in routes {
            let arc = arc_lengths(&self.points, route);
            let extent = *arc.last().unwrap();
            let wanted = ((extent / width).round() as usize).max(3);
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
                    (length.to_bits(), std::cmp::Reverse(i))
                };
                let mut longest =
                    BinaryHeap::from((0..parts.len()).map(|i| priority(i, 1)).collect::<Vec<_>>());
                for _ in parts.len()..wanted {
                    budget.check()?;
                    let mut top = longest.peek_mut().unwrap();
                    let std::cmp::Reverse(i) = top.1;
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
        cells.retain_mut(|(row, _)| {
            let mut seen = HashSet::new();
            for v in row.iter_mut() {
                if let Some(&replacement) = merge.get(v) {
                    *v = replacement;
                }
            }
            row.retain(|&v| seen.insert(v));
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
            row.len() >= 3
        });
        if !even_borders(&mut points, &mut cells) {
            return Ok(None);
        }
        let (polygons, slots): (Vec<_>, Vec<_>) = cells.into_iter().unzip();
        let mesh = crate::splice::from_patch(points, polygons)?;
        let n = slots.len();
        let flags = vec![
            vec![0; mesh.positions.len() / 3],
            vec![0; mesh.topology.edges.len() / 2],
            vec![0; n],
            vec![0; mesh.positions.len() / 3],
            vec![0; mesh.topology.edges.len() / 2],
            vec![1; n],
        ];
        Ok(Some((RegionContext::new(&mesh, flags, budget)?, slots)))
    }

    /// The sampled cut sets for each count in `counts`, in that order. Cut counts share
    /// station pairs, so each pair's shortest path is found once for all of them.
    fn routes(&self, counts: &[usize], budget: &Budget) -> Result<Vec<Vec<Vec<usize>>>, Error> {
        let joins: Vec<_> = counts.iter().map(|&cuts| self.joins(cuts)).collect();
        let pairs: BTreeSet<_> = joins
            .iter()
            .flatten()
            .flat_map(|(_, ends)| ends.iter().copied())
            .collect();
        let paths: HashMap<_, _> = pairs
            .into_par_iter()
            .map(|(a, b)| {
                let path = self.path(a, b, budget)?;
                let length = path
                    .windows(2)
                    .map(|w| length(self.points[w[0]], self.points[w[1]]))
                    .sum::<f64>();
                Ok(((a, b), (path, length)))
            })
            .collect::<Result<_, Error>>()?;
        Ok(joins
            .into_iter()
            .flat_map(|joins| Self::sampled(joins, &paths))
            .collect())
    }

    /// The 900 shortest straight station joins for `cuts` cuts, with their lengths.
    fn joins(&self, cuts: usize) -> Vec<(f64, Vec<Edge>)> {
        let stations = self.rims.each_ref().map(|rim| {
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
            .map(|ends| {
                (
                    ends.iter()
                        .map(|&(a, b)| length(self.points[a], self.points[b]))
                        .sum::<f64>(),
                    ends,
                )
            })
            .collect();
        joins.sort_unstable_by(|a, b| a.0.total_cmp(&b.0).then_with(|| a.1.cmp(&b.1)));
        joins.truncate(900);
        joins
    }

    /// About 42 cut sets sampled evenly from `joins` ranked by their paths' lengths.
    #[allow(clippy::type_complexity)]
    fn sampled(
        joins: Vec<(f64, Vec<Edge>)>,
        paths: &HashMap<Edge, (Vec<usize>, f64)>,
    ) -> Vec<Vec<Vec<usize>>> {
        let mut routes: Vec<_> = joins
            .into_iter()
            .filter_map(|(_, ends)| {
                let records: Vec<_> = ends.iter().map(|end| &paths[end]).collect();
                let mut used = HashSet::new();
                if records
                    .iter()
                    .any(|(path, _)| path.is_empty() || path.iter().any(|&v| !used.insert(v)))
                {
                    return None;
                }
                let lengths = records.iter().map(|r| r.1);
                let score = lengths.clone().sum::<f64>() + 0.35 * lengths.fold(0., f64::max);
                Some((score, ends))
            })
            .collect();
        let paths_for =
            |ends: Vec<Edge>| ends.into_iter().map(|end| paths[&end].0.clone()).collect();
        routes.sort_unstable_by(|a, b| {
            a.0.total_cmp(&b.0).then_with(|| {
                a.1.iter()
                    .map(|end| &paths[end].0)
                    .cmp(b.1.iter().map(|end| &paths[end].0))
            })
        });
        let step = (routes.len() / 42).max(1);
        routes
            .into_iter()
            .step_by(step)
            .map(|(_, ends)| paths_for(ends))
            .collect()
    }
}

fn arc_lengths(points: &[Point], rows: &[usize]) -> Vec<f64> {
    let mut distance = 0.;
    std::iter::once(0.)
        .chain(rows.windows(2).map(|w| {
            distance += length(points[w[0]], points[w[1]]);
            distance
        }))
        .collect()
}

fn closest_station(stations: &[f64], target: f64, cyclic: bool) -> usize {
    let distance = |station: f64| {
        let miss = (target - station).abs();
        if cyclic { miss.min(1. - miss) } else { miss }
    };
    (0..stations.len())
        .min_by(|&a, &b| distance(stations[a]).total_cmp(&distance(stations[b])))
        .unwrap()
}

fn even_borders(points: &mut Vec<Point>, cells: &mut [(Vec<usize>, i32)]) -> bool {
    let mut owners = HashMap::<_, Vec<_>>::new();
    for (i, (face, _)) in cells.iter().enumerate() {
        for e in edges(face) {
            owners.entry(e).or_default().push(i);
        }
    }
    let pieces = cells
        .iter()
        .map(|(_, slot)| *slot as usize + 1)
        .max()
        .unwrap_or(0);
    let mut parity = vec![false; pieces];
    for pair in owners.values() {
        match *pair.as_slice() {
            [i] => parity[cells[i].1 as usize] ^= true,
            [i, j] if cells[i].1 != cells[j].1 => {
                parity[cells[i].1 as usize] ^= true;
                parity[cells[j].1 as usize] ^= true;
            }
            [_, _] => (),
            _ => return false,
        }
    }
    if parity.iter().all(|&odd| !odd) {
        return true;
    }
    let joint = owners
        .iter()
        .filter(|&(_, rows)| match rows.as_slice() {
            &[i, j] => {
                cells[i].1 != cells[j].1
                    && parity[cells[i].1 as usize]
                    && parity[cells[j].1 as usize]
            }
            _ => false,
        })
        .max_by(|&(&(a, b), _), &(&(c, d), _)| {
            length(points[a], points[b])
                .total_cmp(&length(points[c], points[d]))
                .then_with(|| (a, b).cmp(&(c, d)))
        });
    let Some((&(a, b), rows)) = joint else {
        return false;
    };
    let v = points.len();
    points.push(midpoint(points[a], points[b]));
    for &i in rows {
        let row = &mut cells[i].0;
        let j = edges(row).position(|e| e == (a, b)).unwrap();
        row.insert(j + 1, v);
    }
    true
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

fn improve_corners(
    layout: &mut crate::adaptive::Input,
    source: &TriangleDistance,
    budget: &Budget,
) -> Result<(), Error> {
    let (rim, points, faces) = layout;
    let mut order: Vec<_> = faces
        .iter()
        .enumerate()
        .map(|(i, f)| (condition(points, f), i))
        .filter(|&(defect, _)| defect > 100.)
        .collect();
    order.sort_unstable_by(|a, b| b.0.total_cmp(&a.0));
    for (_, i) in order {
        budget.check()?;
        let face = &faces[i];
        let mut grade = condition(points, face);
        let mut best = None;
        for (k, (a, b)) in edges(face).enumerate() {
            if let Some((j, other)) = faces
                .iter()
                .enumerate()
                .find(|&(j, f)| j != i && edges(f).any(|e| e == (a, b)))
                && let Some(choices) = crate::band_build::quad_edge_rotations(face, other, k)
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
                        best = Some((j, u, v));
                    }
                }
            }
        }
        if let Some((j, u, v)) = best {
            faces[i] = u;
            faces[j] = v;
        }
    }
    for _ in 0..6 {
        budget.check()?;
        let Some((defect, index)) = faces
            .iter()
            .enumerate()
            .map(|(i, f)| (condition(points, f), i))
            .filter(|&(q, _)| q > 100.)
            .max_by(|a, b| a.0.total_cmp(&b.0))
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
                    points[v] = source.nearest(position, budget)?.0;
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
                        best = Some((v, points[v]));
                    }
                }
            }
            points[v] = original;
        }
        let Some((v, position)) = best else {
            break;
        };
        points[v] = position;
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
pub(super) fn contender(
    py: Python<'_>,
    ctx: &RegionContext,
    rings: &[Vec<usize>],
    faces: &[usize],
    density: f64,
    scan: i32,
    seam: &crate::work_queue::Seam,
    source: &TriangleDistance,
    exterior: crate::region_context::untangle::LayoutBoundary<'_>,
    flow_context: &crate::flow::OutsideInput,
    budget: &Budget,
) -> PyResult<(Option<Expanded>, bool)> {
    // The sector surface numbers each rim separately, so the rims cannot share a vertex.
    let distinct: BTreeSet<_> = rings.iter().flatten().collect();
    if distinct.len() != rings.iter().map(Vec::len).sum::<usize>() {
        return Ok((None, false));
    }
    let (surface, routes, area) = py.detach(|| {
        let surface = Surface::new(&ctx.mesh, rings, faces, budget)?;
        let routes = surface.routes(&CUT_COUNTS, budget)?;
        let area = faces
            .iter()
            .map(|&f| {
                f64::from(crate::density_inset::newell_area(
                    ctx.corners(f).iter().map(|&v| ctx.point(v as usize)),
                ))
            })
            .sum::<f64>();
        Ok::<_, Error>((surface, routes, area))
    })?;
    let wanted = faces.len() as f64 * density;
    let width = (area / wanted).sqrt();
    let source_fit =
        py.detach(|| crate::disk_input::RowSource::for_faces(ctx, exterior.replaced, budget))?;
    let trace = std::env::var_os("TOPOPATCH_TRACE_FILL_WORKFLOW").is_some();
    // The least grade any set has reached. A set whose grade must exceed it cannot be
    // chosen, so its remaining checks are skipped.
    let reached = std::sync::atomic::AtomicU64::new(f64::INFINITY.to_bits());
    let limited = std::sync::atomic::AtomicBool::new(false);
    let beaten =
        |bound: f64| bound > f64::from_bits(reached.load(std::sync::atomic::Ordering::Relaxed));
    let fit = |py: Python<'_>,
               routes: Vec<Vec<usize>>,
               budget: &Budget|
     -> PyResult<Option<(f64, Expanded)>> {
        budget.check()?;
        let pieces = routes.len();
        let Some((guide, slots)) = py.detach(|| surface.guide(&routes, width * 1.25, budget))?
        else {
            return Ok(None);
        };
        let fitted = crate::disk_input::fit_band_materials(
            &guide,
            py,
            surface.rims.to_vec(),
            (0..slots.len()).collect(),
            slots,
            "CONCENTRIC_GRID".into(),
            None,
            density,
            false,
            false,
            Vec::new(),
            Vec::new(),
            Arc::default(),
            budget,
        );
        let layout = match fitted {
            Ok((layout, _, stopped)) => {
                if stopped {
                    limited.store(true, std::sync::atomic::Ordering::Relaxed);
                }
                layout
            }
            Err(error)
                if error.is_instance_of::<SolveError>(py)
                    || error.is_instance_of::<crate::errors::ReflectionError>(py) =>
            {
                return Ok(None);
            }
            Err(error) => return Err(error),
        };
        let measured = py.detach(|| -> Result<_, Error> {
            let Some(distance) = crate::density_inset::density_distance(
                layout.input.2.len() as f64 / faces.len() as f64,
                density,
                scan,
            ) else {
                return Ok(None);
            };
            // The grade's other terms are a condition of at least 1 and a nonnegative path.
            if beaten(0.25 * distance) {
                return Ok(None);
            }
            let mut input = layout.input.as_ref().clone();
            improve_corners(&mut input, source, budget)?;
            let c = input
                .2
                .iter()
                .map(|f| condition(&input.1, f))
                .fold(1., f64::max);
            if c > 125.
                || beaten(0.25 * distance + c.log10() * 0.1)
                || !seam.admits(&input.1, &input.2)
                || !crate::band_intersection::valid(&input.1, &input.2, budget)?
                || !exterior.clear(&input.1, &input.2, budget)?
            {
                return Ok(None);
            }
            let layout = Expanded::mapped(input.0, input.1, input.2);
            if !crate::disk_input::row_layout_covers(&layout, &source_fit, area, budget)? {
                return Ok(None);
            }
            let geometry = (
                layout.input.1.iter().map(|p| p.map(f64::from)).collect(),
                layout.input.2.clone(),
            );
            let (outside, outside_faces, ports) = flow_context;
            let flow = crate::flow::evaluate(&geometry, outside, outside_faces, ports, &|| {
                budget.check()
            })?;
            let path = flow.path_cost + 2. * flow.poles as f64 / geometry.0.len() as f64;
            let grade = 0.25 * distance + c.log10() * 0.1 + path;
            reached.fetch_min(grade.to_bits(), std::sync::atomic::Ordering::Relaxed);
            if trace {
                eprintln!(
                    "sector fit cuts={} faces={} poles={} path={:.3} distance={distance:.3} condition={c:.1} grade={grade:.4}",
                    pieces,
                    geometry.1.len(),
                    flow.poles,
                    flow.path_cost
                );
            }
            Ok(Some((grade, layout)))
        });
        measured.map_err(Into::into)
    };
    let mut best: Option<(f64, Expanded)> = None;
    let found = crate::budget::concurrently(py, budget, routes, fit, |r| {
        r.as_ref().is_ok_and(Option::is_some)
    });
    for result in found {
        match result {
            Ok(Some((grade, layout))) if best.as_ref().is_none_or(|(old, _)| grade < *old) => {
                best = Some((grade, layout));
            }
            Ok(_) => (),
            Err(error) if error.is_instance_of::<pyo3::exceptions::PyTimeoutError>(py) => {
                limited.store(true, std::sync::atomic::Ordering::Relaxed);
            }
            Err(error) => return Err(error),
        }
    }
    Ok((best.map(|(_, layout)| layout), limited.into_inner()))
}

#[cfg(test)]
#[path = "../../tests/native_band_sectors.rs"]
mod tests;
