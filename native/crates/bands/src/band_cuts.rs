// SPDX-License-Identifier: CC0-1.0
//! Cut sets for a band surface with any number of borders, or for the half of it on one side
//! of its mirror planes.
//!
//! Each border but the longest sends cuts to the nearest other border, evenly spaced or from its
//! wide corners. The cut sets that leave only disks are ranked by the corners they leave and
//! their length.
use super::band_sectors::{
    Edge, Ranked, Surface, arc_lengths, closest_station, edges, length, station_gap,
};
use crate::{
    Point,
    budget::Budget,
    errors::Error,
    vector::{edge, mathutils_dot, mathutils_length, sub},
};
use std::collections::{BTreeMap, BTreeSet, BinaryHeap, HashMap, HashSet};

/// The evenly spaced cuts each closed border sends out.
const SPOKES: [usize; 3] = [2, 3, 4];
/// A border corner wider than this, in degrees, sends out a cut in the sets that start there.
const WIDE: f64 = 240.;
/// Starting positions tried around a border, as shares of the gap between its cuts.
const PHASES: usize = 6;
/// The borders a cut set may start from.
const STARTS: usize = 3;
/// The nearest places on other borders a cut may end.
const ENDS: usize = 4;
/// The best cut sets that are filled.
const KEPT: usize = 32;
/// A cut set's length counts this much beside its corners.
const LENGTH_WEIGHT: f64 = 0.5;

/// A part of the surface on one side of a mirror plane.
pub struct Half {
    pub points: Vec<Point>,
    /// The fixed border row of each point that has one.
    pub rows: Vec<Option<usize>>,
    pub triangles: Vec<[usize; 3]>,
    pub fixed: BTreeSet<Edge>,
}

impl Half {
    /// The part beyond the mirror plane across `axis`, and how far from the plane it starts.
    /// That is on the plane, unless fixed edges cross it: then the part starts at their nearest
    /// end, which leaves room for a row of faces across the plane. None when only some of the
    /// seams have that room.
    pub fn clip(self, axis: usize) -> Option<(Self, f32)> {
        let tolerance = crate::reflection::MIRROR_DISTANCE as f32;
        let ends: BTreeSet<_> = self.fixed.iter().flat_map(|&(a, b)| [a, b]).collect();
        let at = |v: usize| self.points[v][axis];
        let across = self
            .fixed
            .iter()
            .any(|&(a, b)| at(a).min(at(b)) < -tolerance && at(a).max(at(b)) > tolerance);
        if across && ends.iter().any(|&v| at(v).abs() <= tolerance) {
            return None;
        }
        let plane = if across {
            ends.iter()
                .map(|&v| at(v))
                .filter(|&x| x > 0.)
                .fold(f32::INFINITY, f32::min)
        } else {
            0.
        };
        let side: Vec<i8> = self
            .points
            .iter()
            .map(|p| p[axis] - plane)
            .map(|x| i8::from(x > tolerance) - i8::from(x < -tolerance))
            .collect();
        let mut half = Self {
            points: Vec::new(),
            rows: Vec::new(),
            triangles: Vec::new(),
            fixed: BTreeSet::new(),
        };
        let mut kept = HashMap::new();
        let mut cuts = HashMap::new();
        for tri in &self.triangles {
            if tri.iter().all(|&v| side[v] <= 0) {
                continue;
            }
            let mut polygon = Vec::with_capacity(4);
            for k in 0..3 {
                let (a, b) = (tri[k], tri[(k + 1) % 3]);
                if side[a] >= 0 {
                    polygon.push(*kept.entry(a).or_insert_with(|| {
                        let mut p = self.points[a];
                        if side[a] == 0 {
                            p[axis] = plane;
                        }
                        half.points.push(p);
                        half.rows.push(self.rows[a]);
                        half.points.len() - 1
                    }));
                }
                if side[a] * side[b] < 0 && !self.fixed.contains(&edge(a, b)) {
                    polygon.push(*cuts.entry(edge(a, b)).or_insert_with(|| {
                        let (a, b) = edge(a, b);
                        let (p, q) = (self.points[a], self.points[b]);
                        let t = (p[axis] - plane) / (p[axis] - q[axis]);
                        let mut cut: Point = std::array::from_fn(|i| p[i] + (q[i] - p[i]) * t);
                        cut[axis] = plane;
                        half.points.push(cut);
                        half.rows.push(None);
                        half.points.len() - 1
                    }));
                }
            }
            half.triangles
                .extend((2..polygon.len()).map(|k| [polygon[0], polygon[k - 1], polygon[k]]));
        }
        half.fixed = self
            .fixed
            .iter()
            .filter_map(|(a, b)| Some(edge(*kept.get(a)?, *kept.get(b)?)))
            .collect();
        Some((half, plane))
    }
}

/// Part of one fixed border: all of it, or a run that ends on mirror planes.
struct Arc {
    points: Vec<usize>,
    closed: bool,
    ring: usize,
    /// Each point's share of the length from the first one.
    at: Vec<f64>,
    length: f64,
    /// The seams this run ends on.
    beside: Vec<usize>,
}

/// The borders of the surface: runs of fixed borders, and the seams along mirror planes.
pub struct Borders {
    /// Every closed border of the surface, in order.
    pub loops: Vec<Vec<usize>>,
    /// The runs along mirror planes, from one fixed border to the next.
    pub seams: Vec<Vec<usize>>,
    arcs: Vec<Arc>,
}

/// Where a border point lies.
#[derive(Clone, Copy, PartialEq)]
enum Spot {
    Arc(usize),
    Seam(usize),
    /// The end of an open run, where no cut may end.
    Corner,
}

/// How one cut set is laid out.
struct Spread {
    /// The cuts a closed border sends out, or none for one from each wide corner.
    spokes: Option<usize>,
    start: usize,
    phase: f64,
    /// Whether cuts move to the nearby border point with the widest corner.
    corners: bool,
}

impl Borders {
    /// Trace the open edges of `triangles`, or none when they do not form closed borders that
    /// use every fixed edge. `rings` gives the ring of each fixed row.
    pub fn trace(
        points: &[Point],
        triangles: &[[usize; 3]],
        fixed: &BTreeSet<Edge>,
        rows: &[Option<usize>],
        rings: &[usize],
        planes: &[Option<f32>; 3],
    ) -> Option<Self> {
        let mut uses = BTreeMap::<Edge, usize>::new();
        for e in triangles.iter().flat_map(|t| edges(t)) {
            *uses.entry(e).or_default() += 1;
        }
        let mut beside = BTreeMap::<usize, Vec<usize>>::new();
        for (&(a, b), _) in uses.iter().filter(|&(_, &n)| n == 1) {
            beside.entry(a).or_default().push(b);
            beside.entry(b).or_default().push(a);
        }
        if beside.values().any(|ends| ends.len() != 2)
            || fixed.iter().any(|e| uses.get(e) != Some(&1))
        {
            return None;
        }
        let mut found = Self {
            loops: Vec::new(),
            seams: Vec::new(),
            arcs: Vec::new(),
        };
        let mut seen = HashSet::new();
        for &first in beside.keys() {
            if !seen.insert(first) {
                continue;
            }
            let mut ring = vec![first];
            let mut next = beside[&first][0];
            while next != first {
                seen.insert(next);
                let last = ring[ring.len() - 1];
                ring.push(next);
                let ends = &beside[&next];
                next = if ends[0] == last { ends[1] } else { ends[0] };
            }
            found.split(points, &ring, fixed, rows, rings, planes)?;
            found.loops.push(ring);
        }
        Some(found)
    }

    /// Divide one closed border into its fixed runs and its seams.
    fn split(
        &mut self,
        points: &[Point],
        ring: &[usize],
        fixed: &BTreeSet<Edge>,
        rows: &[Option<usize>],
        rings: &[usize],
        planes: &[Option<f32>; 3],
    ) -> Option<()> {
        let n = ring.len();
        let held = |i: usize| fixed.contains(&edge(ring[i % n], ring[(i + 1) % n]));
        // The mirror planes an edge lies on. A seam turns where two planes meet.
        let along = |i: usize| {
            let ends = [ring[i % n], ring[(i + 1) % n]];
            (0..3)
                .filter(|&axis| {
                    planes[axis].is_some_and(|plane| {
                        ends.iter()
                            .all(|&v| points[v][axis] == plane || rows[v].is_some())
                    })
                })
                .fold(0u8, |mask, axis| mask | 1 << axis)
        };
        let source = |v: usize| rows[v].map(|row| rings[row]);
        // The run starts are the points where a fixed edge meets a seam edge.
        let Some(start) = (0..n).find(|&i| held(i) != held(i + n - 1)) else {
            // A border along the plane alone has no end to start from.
            if !held(0) {
                return None;
            }
            let closed: Vec<_> = ring.iter().copied().chain([ring[0]]).collect();
            let mut at = arc_lengths(points, &closed);
            let length = at.pop()?;
            at.iter_mut().for_each(|d| *d /= length);
            self.arcs.push(Arc {
                points: ring.to_vec(),
                closed: true,
                ring: source(ring[0])?,
                at,
                length,
                beside: Vec::new(),
            });
            return Some(());
        };
        let (first_arc, first_seam) = (self.arcs.len(), self.seams.len());
        let mut i = start;
        while i < start + n {
            let mut run = vec![ring[i % n]];
            let kind = held(i);
            let mut plane = along(i);
            // An open edge that is neither fixed nor on a plane belongs to no border.
            if !kind && plane == 0 {
                return None;
            }
            while i < start + n && held(i) == kind && (kind || plane & along(i) != 0) {
                plane &= along(i);
                i += 1;
                run.push(ring[i % n]);
            }
            if kind {
                let mut at = arc_lengths(points, &run);
                let length = *at.last()?;
                at.iter_mut().for_each(|d| *d /= length);
                self.arcs.push(Arc {
                    ring: source(run[0])?,
                    points: run,
                    closed: false,
                    at,
                    length,
                    beside: Vec::new(),
                });
            } else {
                self.seams.push(run);
            }
        }
        for arc in &mut self.arcs[first_arc..] {
            let ends = [arc.points[0], arc.points[arc.points.len() - 1]];
            arc.beside = (first_seam..self.seams.len())
                .filter(|&s| {
                    let seam = &self.seams[s];
                    ends.contains(&seam[0]) || ends.contains(&seam[seam.len() - 1])
                })
                .collect();
        }
        Some(())
    }
}

/// The surface's corner angles, for the corners a cut leaves.
struct Corners<'a> {
    surface: &'a Surface,
    touching: HashMap<usize, Vec<usize>>,
}

impl<'a> Corners<'a> {
    fn new(surface: &'a Surface) -> Self {
        let mut touching = HashMap::<_, Vec<_>>::new();
        for (t, tri) in surface.triangles.iter().enumerate() {
            for &v in tri.iter().filter(|&&v| surface.on_border[v]) {
                touching.entry(v).or_default().push(t);
            }
        }
        Self { surface, touching }
    }

    /// The angle of triangle `t` at `v`, in degrees.
    fn angle(&self, t: usize, v: usize) -> f64 {
        let tri = self.surface.triangles[t];
        let k = (0..3).find(|&k| tri[k] == v).unwrap();
        let p = self.surface.points[v];
        let a = sub(self.surface.points[tri[(k + 1) % 3]], p);
        let b = sub(self.surface.points[tri[(k + 2) % 3]], p);
        let size = (mathutils_length(a) * mathutils_length(b)).max(1e-30);
        (mathutils_dot(a, b) / size)
            .clamp(-1., 1.)
            .acos()
            .to_degrees()
    }

    fn total(&self, v: usize) -> f64 {
        self.touching[&v].iter().map(|&t| self.angle(t, v)).sum()
    }

    /// The angle at `v` on one side of its edge to `w`.
    fn beside(&self, v: usize, w: usize) -> f64 {
        let around = &self.touching[&v];
        let mut toward = w;
        let mut used = HashSet::new();
        let mut total = 0.;
        while let Some(&t) = around
            .iter()
            .find(|&&t| !used.contains(&t) && self.surface.triangles[t].contains(&toward))
        {
            used.insert(t);
            total += self.angle(t, v);
            toward = *self.surface.triangles[t]
                .iter()
                .find(|&&x| x != v && x != toward)
                .unwrap();
        }
        total
    }

    /// What a corner costs a quad fill: how far it is from square or straight, and more where
    /// it turns past straight.
    fn cost(angle: f64) -> f64 {
        let square = 90. * (angle / 90.).round().max(1.);
        (angle - square).abs() / 90. + ((angle - 180.) / 90.).max(0.)
    }

    /// What ending a cut from `w` at `v` adds to the corners' cost.
    fn added(&self, v: usize, w: usize) -> f64 {
        let (total, part) = (self.total(v), self.beside(v, w));
        Self::cost(part) + Self::cost(total - part) - Self::cost(total)
    }
}

/// The cuts found so far, shared between the cut sets.
struct Search<'a> {
    surface: &'a Surface,
    borders: &'a Borders,
    spots: HashMap<usize, Spot>,
    corners: Corners<'a>,
    ends: HashMap<usize, Vec<usize>>,
    paths: HashMap<Edge, Vec<usize>>,
    budget: &'a Budget,
}

impl Search<'_> {
    /// The nearest border points a cut from `start` on `arc` may end at, nearest first.
    fn ends(&mut self, start: usize, arc: usize) -> Result<Vec<usize>, Error> {
        if let Some(found) = self.ends.get(&start) {
            return Ok(found.clone());
        }
        /// A point waiting in the search. The heap pops the nearest, then the lowest point.
        #[derive(PartialEq, Eq, PartialOrd, Ord)]
        struct Node {
            distance: std::cmp::Reverse<u64>,
            point: std::cmp::Reverse<usize>,
        }
        let node = |distance: f64, point| Node {
            distance: std::cmp::Reverse(distance.to_bits()),
            point: std::cmp::Reverse(point),
        };
        let allowed = |v: usize| match self.spots[&v] {
            Spot::Arc(a) => a != arc,
            Spot::Seam(s) => !self.borders.arcs[arc].beside.contains(&s),
            Spot::Corner => false,
        };
        let mut distances = HashMap::from([(start, 0.)]);
        let mut frontier = BinaryHeap::from([node(0., start)]);
        let mut found = Vec::new();
        while let Some(Node { distance, point }) = frontier.pop() {
            self.budget.check()?;
            let (distance, v) = (f64::from_bits(distance.0), point.0);
            if distance > distances[&v] {
                continue;
            }
            if v != start && self.surface.on_border[v] {
                found.push(v);
                if found.len() == ENDS {
                    break;
                }
                continue;
            }
            for step in &self.surface.neighbors[v] {
                let w = step.point;
                if self.surface.on_border[w] && !allowed(w) {
                    continue;
                }
                let next = distance + step.length;
                if distances.get(&w).is_none_or(|&old| next < old) {
                    distances.insert(w, next);
                    frontier.push(node(next, w));
                }
            }
        }
        self.ends.insert(start, found.clone());
        Ok(found)
    }

    fn path(&mut self, ends: Edge) -> Result<&Vec<usize>, Error> {
        if !self.paths.contains_key(&ends) {
            let path = self.surface.path(ends.0, ends.1, self.budget)?;
            self.paths.insert(ends, path);
        }
        Ok(&self.paths[&ends])
    }

    /// The point of `arc` at share `t`, or the widest corner within `reach` of it.
    fn station(&self, arc: &Arc, t: f64, reach: f64) -> usize {
        let nearest = closest_station(&arc.at, t, arc.closed);
        let gap = |i: usize| station_gap(arc.at[i], t, arc.closed);
        (0..arc.points.len())
            .filter(|&i| i == nearest || gap(i) <= reach)
            .filter(|&i| arc.closed || (i > 0 && i + 1 < arc.points.len()))
            .min_by(|&a, &b| {
                // Whole degrees, so that rounding does not choose between equal corners.
                let wide = |i: usize| -self.corners.total(arc.points[i]).round();
                wide(a)
                    .total_cmp(&wide(b))
                    .then_with(|| gap(a).total_cmp(&gap(b)))
                    .then_with(|| a.cmp(&b))
            })
            .unwrap_or(nearest)
    }

    /// The cuts `spread` describes, or none when one of them finds no free way.
    fn cuts(&mut self, spread: &Spread, emitters: &[usize]) -> Result<Option<Vec<Edge>>, Error> {
        let borders = self.borders;
        let mut used = HashSet::new();
        let mut cuts = Vec::new();
        // The places cuts already end on each border.
        let mut taken = vec![Vec::<f64>::new(); borders.arcs.len()];
        let mut waiting: Vec<_> = emitters
            .iter()
            .copied()
            .filter(|&a| borders.arcs[a].closed)
            .collect();
        if !waiting.is_empty() {
            let start = spread.start % waiting.len();
            waiting.rotate_left(start);
        }
        waiting.extend(
            emitters
                .iter()
                .copied()
                .filter(|&a| !borders.arcs[a].closed),
        );
        while !waiting.is_empty() {
            // Borders that cuts already reach come before the others.
            let next = waiting
                .iter()
                .position(|&a| borders.arcs[a].closed && !taken[a].is_empty())
                .unwrap_or(0);
            let index = waiting.remove(next);
            let arc = &borders.arcs[index];
            // The rows to start from, and how near another cut may already end.
            let (stations, near) = if let Some(spokes) = spread.spokes {
                let shares: Vec<f64> = if arc.closed {
                    let offset = taken[index]
                        .first()
                        .copied()
                        .unwrap_or(spread.phase / spokes as f64);
                    (0..spokes)
                        .map(|j| (offset + j as f64 / spokes as f64).rem_euclid(1.))
                        .collect()
                } else {
                    // A run between mirror planes already has a cut along each of them.
                    (1..spokes - 1)
                        .map(|j| j as f64 / (spokes - 1) as f64)
                        .collect()
                };
                let near = 0.5 / spokes as f64;
                let reach = if spread.corners { near } else { 0. };
                let rows: Vec<_> = shares
                    .into_iter()
                    .map(|t| self.station(arc, t, reach))
                    .collect();
                (rows, near)
            } else {
                let inside = if arc.closed {
                    0..arc.points.len()
                } else {
                    1..arc.points.len() - 1
                };
                let rows = inside
                    .filter(|&i| self.corners.total(arc.points[i]) > WIDE)
                    .collect();
                (rows, 1e-9)
            };
            for row in stations {
                let (v, t) = (arc.points[row], arc.at[row]);
                let gap = |other: f64| station_gap(other, t, arc.closed);
                if taken[index].iter().any(|&other| gap(other) < near) {
                    continue;
                }
                let mut made = false;
                for end in self.ends(v, index)? {
                    if used.contains(&end) || used.contains(&v) {
                        continue;
                    }
                    let path = self.path((v, end))?;
                    if path.is_empty() || path.iter().any(|w| used.contains(w)) {
                        continue;
                    }
                    used.extend(path.iter().copied());
                    cuts.push((v, end));
                    taken[index].push(t);
                    if let Spot::Arc(a) = self.spots[&end] {
                        let other = &borders.arcs[a];
                        let row = other.points.iter().position(|&w| w == end).unwrap();
                        taken[a].push(other.at[row]);
                    }
                    made = true;
                    break;
                }
                if !made {
                    return Ok(None);
                }
            }
        }
        Ok(Some(cuts))
    }

    fn score(&mut self, cuts: &[Edge], unit: f64) -> Result<f64, Error> {
        let (mut corners, mut total, mut longest) = (0., 0., 0f64);
        for &ends in cuts {
            let path = self.path(ends)?.clone();
            let extent: f64 = path
                .windows(2)
                .map(|w| length(self.surface.points[w[0]], self.surface.points[w[1]]))
                .sum();
            total += extent;
            longest = longest.max(extent);
            corners += self.corners.added(path[0], path[1])
                + self
                    .corners
                    .added(path[path.len() - 1], path[path.len() - 2]);
        }
        Ok(corners + LENGTH_WEIGHT * (total + 0.35 * longest) / unit)
    }
}

/// The cut sets to fill, best first. A surface that is one disk also stands without cuts.
pub fn cut_sets(
    surface: &Surface,
    borders: &Borders,
    budget: &Budget,
) -> Result<Vec<Vec<Vec<usize>>>, Error> {
    let mut spots = HashMap::new();
    for (i, seam) in borders.seams.iter().enumerate() {
        spots.extend(seam.iter().map(|&v| (v, Spot::Seam(i))));
    }
    for (i, arc) in borders.arcs.iter().enumerate() {
        spots.extend(arc.points.iter().map(|&v| (v, Spot::Arc(i))));
    }
    for seam in &borders.seams {
        spots.insert(seam[0], Spot::Corner);
        spots.insert(seam[seam.len() - 1], Spot::Corner);
    }
    // The longest border receives cuts and sends none.
    let mut lengths = BTreeMap::<usize, f64>::new();
    for arc in &borders.arcs {
        *lengths.entry(arc.ring).or_default() += arc.length;
    }
    let outer = lengths
        .iter()
        .max_by(|a, b| a.1.total_cmp(b.1).then_with(|| b.0.cmp(a.0)))
        .map(|(&ring, _)| ring);
    let emitters: Vec<_> = (0..borders.arcs.len())
        .filter(|&a| Some(borders.arcs[a].ring) != outer)
        .collect();
    let closed = emitters.iter().filter(|&&a| borders.arcs[a].closed).count();
    let unit = lengths.values().copied().fold(0., f64::max) / 4.;
    let mut search = Search {
        surface,
        borders,
        spots,
        corners: Corners::new(surface),
        ends: HashMap::new(),
        paths: HashMap::new(),
        budget,
    };
    let mut seen = HashSet::new();
    let mut ranked = Vec::new();
    for spokes in std::iter::once(None).chain(SPOKES.map(Some)) {
        for corners in [true, false] {
            if spokes.is_none() && !corners {
                continue;
            }
            for start in 0..closed.clamp(1, STARTS) {
                for phase in 0..if closed > 0 && spokes.is_some() {
                    PHASES
                } else {
                    1
                } {
                    let spread = Spread {
                        spokes,
                        start,
                        phase: phase as f64 / PHASES as f64,
                        corners,
                    };
                    let Some(ends) = search.cuts(&spread, &emitters)? else {
                        continue;
                    };
                    let mut key: Vec<_> = ends.iter().map(|&(a, b)| edge(a, b)).collect();
                    key.sort_unstable();
                    if seen.insert(key) {
                        let score = search.score(&ends, unit)?;
                        ranked.push(Ranked { score, ends });
                    }
                }
            }
        }
    }
    // The sort is stable, so equal scores keep the order they were laid out in.
    ranked.sort_by(|a, b| a.score.total_cmp(&b.score));
    let mut sets = Vec::new();
    for Ranked { ends, .. } in ranked {
        let routes: Vec<_> = ends.iter().map(|end| search.paths[end].clone()).collect();
        if surface.label(&routes, budget)?.is_some() {
            sets.push(routes);
            if sets.len() == KEPT {
                break;
            }
        }
    }
    Ok(sets)
}
