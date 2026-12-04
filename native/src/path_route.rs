//! Existing-edge routes: retained source corridor, nearest samples, search and stations.
use crate::point_index::Samples;
use crate::region_context::report;
use crate::{
    Point,
    budget::Budget,
    errors::Error,
    region_context::{Problem, RegionContext},
    vector::{mathutils_dot, sub},
};
use pyo3::prelude::*;
use std::{
    cmp::Ordering,
    collections::{BTreeSet, BinaryHeap, HashMap, HashSet},
};

#[pyclass(frozen)]
pub(crate) struct PathContext {
    corridor: Corridor,
    guide: Vec<usize>,
}
impl PathContext {
    pub(crate) fn new(
        source: &RegionContext,
        guide: Vec<usize>,
        budget: &Budget,
    ) -> Result<Self, Problem> {
        if guide.len() < 2
            || guide
                .iter()
                .any(|&v| v >= source.flags.hidden_vertices.len())
        {
            return Err(Error::Invalid("Invalid path guide").into());
        }
        Ok(Self {
            corridor: Corridor::new(source, &guide, budget)?,
            guide,
        })
    }
}
#[pymethods]
impl PathContext {
    fn route(
        &self,
        py: Python<'_>,
        curve: Vec<Point>,
        seconds: Option<f64>,
    ) -> PyResult<PathResult> {
        if !crate::budget::valid_seconds(seconds) {
            return Err(Error::Invalid("Invalid path budget").into());
        }
        let chain = report(
            py,
            py.detach(|| route(&self.corridor, &self.guide, &curve, &Budget::start(seconds))),
        )?;
        Ok(PathResult {
            source: self.corridor.source.shared(),
            guide: self.guide.clone(),
            chain,
        })
    }
}
#[pyclass(frozen)]
pub(crate) struct PathResult {
    source: RegionContext,
    guide: Vec<usize>,
    chain: Vec<usize>,
}
#[pymethods]
impl PathResult {
    #[getter]
    fn vertices(&self) -> Vec<usize> {
        self.chain.clone()
    }
    fn stations(&self, py: Python<'_>, seconds: Option<f64>) -> PyResult<Vec<f64>> {
        if !crate::budget::valid_seconds(seconds) {
            return Err(Error::Invalid("Invalid path budget").into());
        }
        report(
            py,
            py.detach(|| {
                fractions(
                    &self.source,
                    &self.guide,
                    &self.chain,
                    &Budget::start(seconds),
                )
            }),
        )
    }
}

fn length(a: Point, b: Point) -> f64 {
    mathutils_dot(sub(a, b), sub(a, b)).sqrt()
}
struct Corridor {
    source: RegionContext,
    rows: BTreeSet<usize>,
    faces: Vec<usize>,
    hidden: HashSet<usize>,
    junctions: HashSet<usize>,
}
impl Corridor {
    fn new(source: &RegionContext, guide: &[usize], budget: &Budget) -> Result<Self, Problem> {
        source.prepare(budget)?;
        let mut rows: BTreeSet<_> = guide.iter().copied().collect();
        let mut touched = BTreeSet::new();
        for &v in guide {
            for &f in source.mesh.topology.vertex_faces().at(v) {
                touched.insert(f as usize);
            }
        }
        for f in touched {
            budget.check()?;
            if source.flags.hidden_faces[f] == 0 {
                rows.extend(source.corners(f).iter().map(|&v| v as usize));
            }
        }
        let mut faces = BTreeSet::new();
        let mut hidden = HashSet::new();
        let mut junctions = HashSet::new();
        for &v in &rows {
            budget.check()?;
            if source.flags.hidden_vertices[v] != 0 {
                hidden.insert(v);
            }
            for &f in source.mesh.topology.vertex_faces().at(v) {
                let f = f as usize;
                faces.insert(f);
                if source.flags.hidden_faces[f] != 0 {
                    hidden.insert(v);
                }
            }
            for &e in source.mesh.topology.vertex_edges().at(v) {
                if source.linked(e as usize).len() > 2 {
                    junctions.insert(v);
                }
            }
        }
        Ok(Self {
            source: source.shared(),
            rows,
            faces: faces.into_iter().collect(),
            hidden,
            junctions,
        })
    }
    fn unreachable(&self, start: usize, goal: usize) -> Problem {
        let mut blockers = Vec::new();
        if !self.hidden.is_empty() {
            blockers.push("hidden geometry");
        }
        if !self.junctions.is_empty() {
            blockers.push("edges shared by more than two faces");
        }
        let detail = if blockers.is_empty() {
            "No existing edge chain follows the curve closely enough between them. ".to_string()
        } else {
            format!("The corridor contains {}. ", blockers.join(", "))
        };
        Problem::vertices(
            &format!(
                "This face-stepped path has no usable route along visible edges between two of its vertices; Show Problem Vertices selects them. {detail}No geometry was changed."
            ),
            BTreeSet::from([start, goal]),
        )
    }
    #[allow(clippy::too_many_arguments)]
    fn search(
        &self,
        start: usize,
        goal: usize,
        allowed: &BTreeSet<usize>,
        gap: &HashMap<usize, f64>,
        station: &HashMap<usize, f64>,
        limit: f64,
        cyclic: bool,
        budget: &Budget,
    ) -> Result<Vec<usize>, Problem> {
        let reversed = point_order(self.source.point(start), self.source.point(goal)).is_gt();
        let (start, goal) = if reversed {
            (goal, start)
        } else {
            (start, goal)
        };
        let mut best = HashMap::from([(start, 0.)]);
        let mut previous = HashMap::new();
        let mut heap = BinaryHeap::from([Visit(0., self.source.point(start), start)]);
        while let Some(Visit(cost, _, v)) = heap.pop() {
            budget.check()?;
            if v == goal {
                break;
            }
            if cost > best[&v] {
                continue;
            }
            for &e in self.source.mesh.topology.vertex_edges().at(v) {
                let e = e as usize;
                if self.source.flags.hidden_edges[e] != 0 {
                    continue;
                }
                let ends = self.source.ends(e);
                let other = if ends[0] == v { ends[1] } else { ends[0] };
                if !allowed.contains(&other) {
                    continue;
                }
                let jump = (station[&other] - station[&v]).abs();
                if (if cyclic { jump.min(1. - jump) } else { jump }) > limit {
                    continue;
                }
                let delta = sub(self.source.point(ends[1]), self.source.point(ends[0]));
                // BMEdge.calc_length rounds its accumulated length in float32.
                let length =
                    (delta[0] * delta[0] + delta[1] * delta[1] + delta[2] * delta[2]).sqrt();
                let total = cost + gap[&other] + 0.1 * f64::from(length);
                if total < *best.get(&other).unwrap_or(&f64::INFINITY) {
                    best.insert(other, total);
                    previous.insert(other, v);
                    heap.push(Visit(total, self.source.point(other), other));
                }
            }
        }
        if !previous.contains_key(&goal) {
            return Err(self.unreachable(start, goal));
        }
        let mut route = vec![goal];
        while *route.last().unwrap() != start {
            route.push(previous[route.last().unwrap()]);
        }
        if !reversed {
            route.reverse();
        }
        Ok(route)
    }
    fn check_faces(&self, chain: &[usize], closed: bool, budget: &Budget) -> Result<(), Problem> {
        let count = chain.len() - usize::from(closed);
        let positions: HashMap<_, _> = chain[..count]
            .iter()
            .enumerate()
            .map(|(i, &v)| (v, i))
            .collect();
        let mut flattened = BTreeSet::new();
        for &f in &self.faces {
            budget.check()?;
            let corners = self.source.corners(f);
            let mut ordered: Vec<_> = corners
                .iter()
                .filter_map(|&v| positions.get(&(v as usize)).copied())
                .collect();
            if ordered.len() != corners.len() {
                continue;
            }
            ordered.sort_unstable();
            let mut contiguous = ordered
                .windows(2)
                .filter(|pair| pair[1] - pair[0] == 1)
                .count();
            if closed && ordered[0] + count - ordered.last().unwrap() == 1 {
                contiguous += 1;
            }
            if contiguous >= ordered.len() - 1 {
                flattened.extend(corners.iter().map(|&v| v as usize));
            }
        }
        if !flattened.is_empty() {
            return Err(Problem::vertices(
                "The edge chain chosen along this curve runs around every corner of a face, which would flatten that face onto the path. Show Problem Vertices selects its corners; select a path that does not wrap it, or use Topopatch or Relax Patch when the outline needs new edges.",
                flattened,
            ));
        }
        Ok(())
    }
}
// Prefer the same point on a cost tie after mesh rows are renumbered.
fn point_order(a: Point, b: Point) -> Ordering {
    let normalized = |value: f32| if value == 0. { 0. } else { value };
    a.into_iter()
        .zip(b)
        .map(|(x, y)| normalized(x).total_cmp(&normalized(y)))
        .find(|order| *order != Ordering::Equal)
        .unwrap_or(Ordering::Equal)
}

struct Visit(f64, Point, usize);
impl PartialEq for Visit {
    fn eq(&self, other: &Self) -> bool {
        self.cmp(other) == Ordering::Equal
    }
}
impl Eq for Visit {}
impl Ord for Visit {
    fn cmp(&self, other: &Self) -> Ordering {
        other
            .0
            .total_cmp(&self.0)
            .then_with(|| point_order(other.1, self.1))
            .then(other.2.cmp(&self.2))
    }
}
impl PartialOrd for Visit {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

pub(crate) fn stepped(
    source: &RegionContext,
    guide: &[usize],
    budget: &Budget,
) -> Result<bool, Error> {
    if guide
        .iter()
        .any(|&v| v >= source.flags.hidden_vertices.len())
    {
        return Err(Error::Invalid("Invalid path guide"));
    }
    source.prepare(budget)?;
    for pair in guide.windows(2) {
        budget.check()?;
        if !source
            .mesh
            .topology
            .vertex_edges()
            .at(pair[0])
            .iter()
            .any(|&e| source.ends(e as usize).contains(&pair[1]))
        {
            return Ok(true);
        }
    }
    Ok(false)
}
pub(crate) fn routed(
    source: &RegionContext,
    guide: &[usize],
    curve: &[Point],
    budget: &Budget,
) -> Result<Vec<usize>, Problem> {
    route(&Corridor::new(source, guide, budget)?, guide, curve, budget)
}

fn route(
    corridor: &Corridor,
    guide: &[usize],
    curve: &[Point],
    budget: &Budget,
) -> Result<Vec<usize>, Problem> {
    let source = &corridor.source;
    if guide.len() < 2
        || curve.len() < 2
        || guide
            .iter()
            .any(|&v| v >= source.flags.hidden_vertices.len())
        || curve.iter().flatten().any(|x| !x.is_finite())
    {
        return Err(Error::Invalid("Invalid path route input").into());
    }
    let closed = guide[0] == *guide.last().unwrap();
    let ends = [guide[0], *guide.last().unwrap()];
    let allowed: BTreeSet<_> = corridor
        .rows
        .iter()
        .copied()
        .filter(|v| {
            ends.contains(v) || !(corridor.hidden.contains(v) || corridor.junctions.contains(v))
        })
        .collect();
    let tree = Samples::build(curve.iter().copied().enumerate().collect(), 0).unwrap();
    let mut gap = HashMap::new();
    let mut station = HashMap::new();
    for &v in &allowed {
        budget.check()?;
        let mut best = (f32::MAX, 0);
        tree.nearest(source.point(v), &mut best);
        gap.insert(v, f64::from(best.0.sqrt()));
        station.insert(v, best.1 as f64 / (curve.len() - 1) as f64);
    }
    let guides: Vec<_> = guide.iter().filter_map(|v| station.get(v)).collect();
    let widest = guides
        .windows(2)
        .map(|p| {
            let step = (p[1] - p[0]).abs();
            if closed { step.min(1. - step) } else { step }
        })
        .fold(0., f64::max);
    let limit = 0.05f64.max(3. / guide.len() as f64).max(1.5 * widest);
    let chain = if !closed {
        corridor.search(
            ends[0], ends[1], &allowed, &gap, &station, limit, false, budget,
        )?
    } else {
        let usable: Vec<_> = guide[..guide.len() - 1]
            .iter()
            .copied()
            .filter(|v| allowed.contains(v))
            .collect();
        let start = *usable
            .iter()
            .min_by(|a, b| gap[a].total_cmp(&gap[b]).then(a.cmp(b)))
            .ok_or_else(|| corridor.unreachable(ends[0], ends[1]))?;
        let offsets: HashMap<_, _> = allowed
            .iter()
            .map(|&v| (v, (station[&v] - station[&start]).rem_euclid(1.)))
            .collect();
        let middle = *usable
            .iter()
            .min_by(|a, b| {
                let rank = |v: &usize| ((offsets[v] - 0.5).abs() * 10.).round_ties_even() / 10.;
                rank(a)
                    .total_cmp(&rank(b))
                    .then(gap[a].total_cmp(&gap[b]))
                    .then(a.cmp(b))
            })
            .unwrap();
        let mut first: BTreeSet<_> = allowed
            .iter()
            .copied()
            .filter(|v| offsets[v] <= 0.65)
            .collect();
        first.extend([start, middle]);
        let outward =
            corridor.search(start, middle, &first, &gap, &offsets, limit, true, budget)?;
        let mut second: BTreeSet<_> = allowed
            .iter()
            .copied()
            .filter(|v| offsets[v] >= 0.35 || offsets[v] <= 0.05)
            .collect();
        for v in &outward[1..outward.len() - 1] {
            second.remove(v);
        }
        second.extend([middle, start]);
        let homeward =
            corridor.search(middle, start, &second, &gap, &offsets, limit, true, budget)?;
        let mut chain: Vec<_> = outward
            .into_iter()
            .chain(homeward[1..homeward.len() - 1].iter().copied())
            .collect();
        let first = (0..chain.len())
            .min_by(|&a, &b| {
                station[&chain[a]]
                    .total_cmp(&station[&chain[b]])
                    .then(chain[a].cmp(&chain[b]))
            })
            .unwrap();
        chain.rotate_left(first);
        chain.push(chain[0]);
        chain
    };
    corridor.check_faces(&chain, closed, budget)?;
    Ok(chain)
}
pub(crate) fn fractions(
    source: &RegionContext,
    guide: &[usize],
    route: &[usize],
    budget: &Budget,
) -> Result<Vec<f64>, Problem> {
    let closed = guide[0] == *guide.last().unwrap();
    let mut lengths = vec![0.];
    for pair in guide.windows(2) {
        lengths
            .push(lengths.last().unwrap() + length(source.point(pair[1]), source.point(pair[0])));
    }
    let total = *lengths.last().unwrap();
    if total == 0. {
        return Err(Error::Invalid("Collapsed path guide").into());
    }
    let mut stations: HashMap<_, _> = guide
        .iter()
        .copied()
        .zip(lengths.iter().map(|x| x / total))
        .collect();
    stations.insert(guide[0], 0.);
    let count = route.len() - usize::from(closed);
    let mut anchors: Vec<_> = route[..count]
        .iter()
        .enumerate()
        .filter_map(|(i, v)| stations.get(v).map(|&s| (i as isize, s)))
        .collect();
    if closed {
        let mut offset = 0.;
        let mut previous = f64::NEG_INFINITY;
        for (_, value) in &mut anchors {
            if *value + offset <= previous {
                offset += 1.;
            }
            *value += offset;
            previous = *value;
        }
        let first = anchors[0];
        let last = *anchors.last().unwrap();
        anchors.insert(0, (last.0 - count as isize, last.1 - 1.));
        anchors.push((first.0 + count as isize, first.1 + 1.));
    }
    if anchors.windows(2).any(|p| p[1].1 <= p[0].1) {
        return Err(Problem::vertices(
            "The existing edge route reverses the selected guide. Select a path with a consistent route through these faces.",
            route.iter().copied().collect::<BTreeSet<_>>(),
        ));
    }
    let mut fractions = vec![0.; route.len()];
    for pair in anchors.windows(2) {
        budget.check()?;
        let (a, start) = pair[0];
        let (b, end) = pair[1];
        let distances: Vec<_> = (a..b)
            .map(|i| {
                length(
                    source.point(route[(i + 1).rem_euclid(count as isize) as usize]),
                    source.point(route[i.rem_euclid(count as isize) as usize]),
                )
            })
            .collect();
        let minimum = 0.02 * distances.iter().sum::<f64>() / distances.len() as f64;
        let minimum = if minimum == 0. { 1. } else { minimum };
        let mut spans = vec![0.];
        for d in distances {
            spans.push(spans.last().unwrap() + d.max(minimum));
        }
        let total = *spans.last().unwrap();
        for i in a.max(0)..=b.min(route.len() as isize - 1) {
            fractions[i as usize] = start + (end - start) * spans[(i - a) as usize] / total;
        }
    }
    Ok(fractions)
}
