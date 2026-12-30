// SPDX-License-Identifier: CC0-1.0
//! Stations on a 3D surface, located by following level curves across its triangles.
//!
//! Two fields are solved on the refined, smoothed copy of the selected surface (`row_mesh`):
//! one rises from the lower rail to the upper rail and the other runs along them. A station is
//! found by tracing the level curve of the first field from triangle to triangle and
//! walking that 3D curve to the wanted position along it. No flattened copy of the surface
//! exists and no point is looked up in a plane.
//!
//! Around a closed band the second field counts turns. It is solved as a value that gains one
//! turn across a seam, so it depends on how the seam winds around the band but not on its place.
//!
//! Where the second field does not increase along a row (the two fields fold over one
//! another there), stations are spaced by arc length between the rails' own spacing.
use crate::row_mesh::{Edge, Ground, normal, span};
use crate::{Point, Point64, budget::Budget, errors::Error, vector::edge};
use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::sync::{Arc, Mutex};

const TRACE: Error = Error::Solve {
    message: "A generated row could not be followed across the selected surface.",
    reasons: 0,
};

/// How far back the second field may step along a row, in columns of the border with the most.
const LEVELED: f64 = 0.1;

/// One fixed border of the field: its vertices in order of increasing position along.
struct Rail {
    points: Vec<Point>,
    /// Normalized arc length on the simplified surface at each vertex; a closed rail
    /// has one more entry for the return to its start.
    arc: Vec<f64>,
    closed: bool,
}

/// A vertex on an open field's left or right side, at its height in [0, 1]. On a mirror plane it
/// has none: rows cross the plane squarely where the surface puts them.
#[derive(Clone, Copy, Debug)]
pub struct SideStation {
    pub vertex: usize,
    pub height: Option<f64>,
}

impl Rail {
    fn new(vertices: &[usize], points: &[Point], measure: &[Point], closed: bool) -> Self {
        let count = vertices.len() + usize::from(closed);
        let at = |i: usize| vertices[i % vertices.len()];
        let mut arc = vec![0.];
        for i in 1..count {
            arc.push(arc[i - 1] + span(measure[at(i - 1)], measure[at(i)]));
        }
        let total = arc[count - 1].max(f64::MIN_POSITIVE);
        arc.iter_mut().for_each(|a| *a /= total);
        Self {
            points: (0..count).map(|i| points[at(i)]).collect(),
            arc,
            closed,
        }
    }
    /// Segment and fraction for a position along in [0, 1].
    fn locate(&self, along: f64) -> Station {
        let spans = self.points.len() - 1;
        let along = if self.closed {
            along.rem_euclid(1.)
        } else {
            along.clamp(0., 1.)
        };
        let row = along * spans as f64;
        let i = (row.floor() as usize).min(spans - 1);
        Station {
            segment: i,
            fraction: row - i as f64,
        }
    }
    fn arc_at(&self, along: f64) -> f64 {
        let Station {
            segment: i,
            fraction: t,
        } = self.locate(along);
        self.arc[i] + (self.arc[i + 1] - self.arc[i]) * t
    }
    fn point_at(&self, along: f64) -> Point {
        let Station {
            segment: i,
            fraction: t,
        } = self.locate(along);
        lerp(self.points[i], self.points[i + 1], t)
    }
}

/// A position along a polyline: the segment it falls in and the fraction along it.
struct Station {
    segment: usize,
    fraction: f64,
}

/// One traced level curve. A closed row repeats its first point at the end.
struct Row {
    points: Vec<Point>,
    arc: Vec<f64>,
    along: Vec<f64>,
    increasing: bool,
}

impl Row {
    fn at(&self, values: &[f64], target: f64) -> Point {
        let last = values.len() - 1;
        let target = target.clamp(values[0], values[last]);
        let i = values.partition_point(|&x| x < target).clamp(1, last);
        let span = values[i] - values[i - 1];
        let t = if span > 0. {
            (target - values[i - 1]) / span
        } else {
            0.
        };
        lerp(self.points[i - 1], self.points[i], t)
    }
}

pub struct SurfaceField {
    ground: Arc<Ground>,
    level: Vec<f64>,
    /// The second field. Open: zero on the left side and one on the right. Closed: turns
    /// around the band, from zero where the rails start.
    along: Vec<f64>,
    /// Of a closed field, how much `along` gains over the edges that cross where a turn ends.
    gains: Option<Arc<HashMap<Edge, i32>>>,
    rails: [Rail; 2],
    buckets: Vec<Vec<u32>>,
    /// The second field folds along some row, so every row is spaced by arc length.
    pub folded: bool,
    rows: Mutex<HashMap<u64, Arc<Row>>>,
}
fn lerp(a: Point, b: Point, t: f64) -> Point {
    std::array::from_fn(|k| (f64::from(a[k]) + (f64::from(b[k]) - f64::from(a[k])) * t) as f32)
}

fn halfway(a: Point64, b: Point64) -> Point64 {
    [(a[0] + b[0]) / 2., (a[1] + b[1]) / 2., 0.]
}

/// Halfway between two turns, the short way around.
fn around(a: Point64, b: Point64) -> Point64 {
    let turn = (a[0] + b[0] + (a[0] - b[0]).round()) / 2.;
    [turn.rem_euclid(1.), (a[1] + b[1]) / 2., 0.]
}
impl SurfaceField {
    /// A field between two open rails. `lower` and `upper` run from the left side to
    /// the right; `sides` give the left and right borders with their heights in [0, 1].
    pub fn open(
        ground: Arc<Ground>,
        lower: &[usize],
        upper: &[usize],
        sides: [&[SideStation]; 2],
        budget: &Budget,
    ) -> Result<Self, Error> {
        if lower.len() < 2 || upper.len() < 2 {
            return Err(Error::Invalid("A surface field needs two rails"));
        }
        let mut fixed = BTreeMap::new();
        for (side, rows) in sides.into_iter().enumerate() {
            for station in rows {
                let height = station.height.unwrap_or(0.);
                fixed.insert(station.vertex, [side as f64, height, 0.]);
            }
        }
        for (height, rail) in [lower, upper].into_iter().enumerate() {
            for (i, &v) in rail.iter().enumerate() {
                fixed.insert(v, [i as f64 / (rail.len() - 1) as f64, height as f64, 0.]);
            }
        }
        let free = sides.into_iter().flatten().any(|s| s.height.is_none());
        let rails = free.then(|| {
            let mut rails = fixed.clone();
            rails.retain(|v, _| lower.contains(v) || upper.contains(v));
            rails
        });
        let fixed = ground.mesh.spread(fixed, halfway);
        let mut values = ground.solve(&fixed, budget)?;
        if let Some(rails) = rails {
            let heights = ground.solve(&ground.mesh.spread(rails, halfway), budget)?;
            for (value, height) in values.iter_mut().zip(heights) {
                value[1] = height[1];
            }
        }
        Self::build(ground, lower, upper, &values, None, budget)
    }

    /// A field around a closed band between two rings whose first vertices correspond.
    pub fn closed(
        ground: Arc<Ground>,
        lower: &[usize],
        upper: &[usize],
        budget: &Budget,
    ) -> Result<Self, Error> {
        if lower.len() < 3 || upper.len() < 3 {
            return Err(Error::Invalid("A closed surface field needs two rings"));
        }
        let mut fixed = BTreeMap::new();
        for (height, ring) in [lower, upper].into_iter().enumerate() {
            for (i, &v) in ring.iter().enumerate() {
                fixed.insert(v, [i as f64 / ring.len() as f64, height as f64, 0.]);
            }
        }
        let fixed = ground.mesh.spread(fixed, around);
        let turns = ground.solve_turns(&fixed, lower[0], upper[0], budget)?;
        let gains = Some(turns.gains);
        Self::build(ground, lower, upper, &turns.values, gains, budget)
    }

    fn build(
        ground: Arc<Ground>,
        lower: &[usize],
        upper: &[usize],
        values: &[Point64],
        gains: Option<Arc<HashMap<Edge, i32>>>,
        budget: &Budget,
    ) -> Result<Self, Error> {
        let level: Vec<_> = values.iter().map(|p| p[1]).collect();
        let along = values.iter().map(|p| p[0]).collect();
        let triangles = &ground.mesh.triangles;
        let size = ((triangles.len() as f64).sqrt() as usize).clamp(16, 1024);
        let mut buckets = vec![Vec::new(); size];
        let bucket = |x: f64| ((x * size as f64).floor().max(0.) as usize).min(size - 1);
        for (i, tri) in triangles.iter().enumerate() {
            let heights = tri.map(|v| level[v]);
            let lo = heights.iter().copied().fold(f64::INFINITY, f64::min);
            let hi = heights.iter().copied().fold(f64::NEG_INFINITY, f64::max);
            if lo < hi {
                for cell in &mut buckets[bucket(lo)..=bucket(hi)] {
                    cell.push(i as u32);
                }
            }
        }
        let rails = [lower, upper]
            .map(|rail| Rail::new(rail, &ground.mesh.points, &ground.measure, gains.is_some()));
        let mut field = Self {
            ground,
            level,
            along,
            gains,
            rails,
            buckets,
            folded: false,
            rows: Mutex::default(),
        };
        // A fold anywhere changes the spacing rule for every row, so neighbouring rows
        // never mix the two rules.
        for k in 1..16 {
            match field.row(k as f64 / 16., budget) {
                Ok(row) => field.folded |= !row.increasing,
                Err(Error::Solve { .. }) => (),
                Err(error) => return Err(error),
            }
        }
        Ok(field)
    }

    /// The mean surface distance from the lower border to each of `steps + 1` even
    /// heights, as a fraction of the whole. Between two level curves it grows by the
    /// area they enclose over their length.
    pub fn travel(&self, steps: usize, budget: &Budget) -> Result<Vec<f64>, Error> {
        let mut travel = Vec::with_capacity(steps + 1);
        travel.push(0.);
        let size = self.buckets.len();
        for step in 0..steps {
            budget.check()?;
            let height = (step as f64 + 0.5) / steps as f64;
            let (mut growth, mut length) = (0., 0.);
            for &t in &self.buckets[((height * size as f64) as usize).min(size - 1)] {
                let mut tri = self.ground.mesh.triangles[t as usize];
                tri.sort_by(|&a, &b| self.level[a].total_cmp(&self.level[b]));
                let [low, middle, high] = tri.map(|v| self.level[v]);
                if height <= low || height >= high {
                    continue;
                }
                let n = normal(&self.ground.measure, tri);
                let [a, b, c] = tri.map(|v| self.ground.measure[v]);
                let crossing = lerp(a, c, (height - low) / (high - low));
                let (other, share) = if height < middle {
                    let share = (height - low) / (middle - low);
                    (lerp(a, b, share), share)
                } else {
                    let share = (high - height) / (high - middle);
                    (lerp(c, b, share), share)
                };
                length += span(crossing, other);
                growth += n[0].hypot(n[1]).hypot(n[2]) / (high - low) * share;
            }
            let step = if length > 0. { growth / length } else { 0. };
            travel.push(travel[travel.len() - 1] + step);
        }
        let total = travel[steps];
        if total > 0. {
            travel.iter_mut().for_each(|t| *t /= total);
        }
        Ok(travel)
    }

    fn row(&self, height: f64, budget: &Budget) -> Result<Arc<Row>, Error> {
        let key = height.to_bits();
        if let Some(row) = self.rows.lock().unwrap().get(&key) {
            return Ok(row.clone());
        }
        let row = Arc::new(self.trace(height, budget)?);
        self.rows.lock().unwrap().insert(key, row.clone());
        Ok(row)
    }

    fn trace(&self, height: f64, budget: &Budget) -> Result<Row, Error> {
        let below = |v: usize| self.level[v] < height;
        let size = self.buckets.len();
        let cell = ((height * size as f64).floor().max(0.) as usize).min(size - 1);
        let mut next = HashMap::<Edge, Edge>::new();
        let mut entered = BTreeSet::new();
        for &t in &self.buckets[cell] {
            let tri = self.ground.mesh.triangles[t as usize];
            let (mut rising, mut falling) = (None, None);
            for i in 0..3 {
                let (a, b) = (tri[i], tri[(i + 1) % 3]);
                match (below(a), below(b)) {
                    (true, false) => rising = Some(edge(a, b)),
                    (false, true) => falling = Some(edge(a, b)),
                    _ => (),
                }
            }
            let (Some(rising), Some(falling)) = (rising, falling) else {
                continue;
            };
            if next.insert(falling, rising).is_some() || !entered.insert(rising) {
                return Err(TRACE);
            }
        }
        budget.check()?;
        let closed = self.gains.is_some();
        let start = if closed {
            next.keys().min().copied()
        } else {
            let mut starts = next.keys().filter(|key| !entered.contains(key));
            let start = starts.next().copied();
            if starts.next().is_some() {
                return Err(TRACE);
            }
            start
        };
        let mut keys = vec![start.ok_or(TRACE)?];
        while let Some(&key) = next.get(keys.last().unwrap()) {
            if key == keys[0] {
                break;
            }
            keys.push(key);
            if keys.len() > next.len() + 1 {
                return Err(TRACE);
            }
        }
        if keys.len() != next.len() + usize::from(!closed) {
            return Err(TRACE);
        }
        let weight = |(a, b): Edge| (height - self.level[a]) / (self.level[b] - self.level[a]);
        let value = |key: Edge| {
            let gain = self
                .gains
                .as_ref()
                .and_then(|gains| gains.get(&key))
                .map_or(0., |&gain| f64::from(gain));
            self.along[key.0] + (self.along[key.1] + gain - self.along[key.0]) * weight(key)
        };
        if !closed {
            if value(keys[0]) > value(keys[keys.len() - 1]) {
                keys.reverse();
            }
            let along = keys.iter().map(|&key| value(key)).collect();
            return Ok(self.finish(&keys, along, weight));
        }
        let turn = |key: Edge| value(key).rem_euclid(1.);
        // The turns made by each point of the row, from its first point's back to it.
        let unwound = |keys: &[Edge]| {
            let mut turns = vec![turn(keys[0])];
            for &key in keys[1..].iter().chain([&keys[0]]) {
                let turn = turn(key);
                turns.push(turn + (turns[turns.len() - 1] - turn).round());
            }
            turns
        };
        let turns = unwound(&keys);
        if turns[turns.len() - 1] < turns[0] {
            keys.reverse();
        }
        // Start just after the row passes the start of a turn.
        let first = (0..keys.len())
            .min_by(|&i, &j| turn(keys[i]).total_cmp(&turn(keys[j])))
            .ok_or(TRACE)?;
        keys.rotate_left(first);
        let turns = unwound(&keys);
        keys.push(keys[0]);
        Ok(self.finish(&keys, turns, weight))
    }
    fn finish(&self, keys: &[Edge], along: Vec<f64>, weight: impl Fn(Edge) -> f64) -> Row {
        let place = |source: &[Point], key: Edge| lerp(source[key.0], source[key.1], weight(key));
        let working: Vec<_> = keys
            .iter()
            .map(|&key| place(&self.ground.measure, key))
            .collect();
        let mut arc = vec![0.];
        for pair in working.windows(2) {
            arc.push(arc.last().unwrap() + span(pair[0], pair[1]));
        }
        let total = arc.last().unwrap().max(f64::MIN_POSITIVE);
        arc.iter_mut().for_each(|a| *a /= total);
        // The weights come from the intrinsic triangulation and the row crosses the surface's own
        // triangles, so the field can step back a little between two crossings. Only a step that
        // a column would notice is a fold; smaller ones are leveled.
        let columns = self.rails.iter().map(|rail| rail.points.len() - 1).max();
        let slack = LEVELED / columns.unwrap_or(1) as f64;
        let mut top = f64::NEG_INFINITY;
        let increasing = along.iter().all(|&x| {
            top = top.max(x);
            x >= top - slack
        });
        let mut along = along;
        if increasing {
            for i in 1..along.len() {
                along[i] = along[i].max(along[i - 1]);
            }
        }
        Row {
            points: keys
                .iter()
                .map(|&key| place(&self.ground.mesh.points, key))
                .collect(),
            arc,
            increasing,
            along,
        }
    }

    /// The source point at `along` in [0, 1] on the row at `height` in [0, 1]. `spaced` asks
    /// for rows spaced by arc length.
    pub fn place(
        &self,
        along: f64,
        height: f64,
        spaced: bool,
        budget: &Budget,
    ) -> Result<Point, Error> {
        if height <= 0. {
            return Ok(self.rails[0].point_at(along));
        }
        if height >= 1. {
            return Ok(self.rails[1].point_at(along));
        }
        let row = self.row(height, budget)?;
        let closed = self.gains.is_some();
        if row.increasing && !self.folded && !spaced {
            let target = if closed { along.rem_euclid(1.) } else { along };
            let turn = f64::from(u8::from(closed && target < row.along[0]));
            return Ok(row.at(&row.along, target + turn));
        }
        let [lower, upper] = &self.rails;
        let (a, mut b) = (lower.arc_at(along), upper.arc_at(along));
        if closed {
            // Blend the two rings' positions the short way around.
            b += (a - b).round();
        }
        let mut reach = a + (b - a) * height;
        if closed {
            reach = (reach + row.turn_start().ok_or(TRACE)?).rem_euclid(1.);
        }
        Ok(row.at(&row.arc, reach))
    }
}

impl Row {
    /// How far along a closed row its turn starts.
    fn turn_start(&self) -> Option<f64> {
        let i = (1..self.along.len()).rfind(|&i| self.along[i - 1] < 1. && self.along[i] >= 1.)?;
        let (a, b) = (self.along[i - 1], self.along[i]);
        let (start, end) = (self.arc[i - 1], self.arc[i]);
        Some(start + (end - start) * (1. - a) / (b - a))
    }
}
