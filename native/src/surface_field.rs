// SPDX-License-Identifier: CC0-1.0
//! Stations on a 3D surface, located by following level curves across its triangles.
//!
//! Two fields are solved on the simplified copy of the selected triangles: one rises
//! from the lower rail to the upper rail and the other runs along them. A station is
//! found by tracing the level curve of the first field from triangle to triangle and
//! walking that 3D curve to the wanted position along it. Each traced point lies on a
//! source edge, so it transfers to the source with the same edge weight. No flattened
//! copy of the surface exists and no point is looked up in a plane.
//!
//! Where the second field does not increase along a row (the two fields fold over one
//! another there), stations are spaced by arc length between the rails' own spacing.
use crate::{Point, Point64, budget::Budget, errors::Error, vector::edge};
use std::collections::{BTreeMap, BTreeSet, BinaryHeap, HashMap};
use std::sync::{Arc, Mutex};

type Edge = (usize, usize);

const TRACE: Error = Error::Solve(
    "A generated row could not be followed across the selected surface.",
    0,
);

/// One fixed border of the field: its vertices in order of increasing position along.
struct Rail {
    points: Vec<Point>,
    /// Normalized arc length on the simplified surface at each vertex; a closed rail
    /// has one more entry for the return to its start.
    arc: Vec<f64>,
    closed: bool,
}

impl Rail {
    fn new(vertices: &[usize], points: &[Point], measure: &[Point], closed: bool) -> Self {
        let count = vertices.len() + usize::from(closed);
        let at = |i: usize| vertices[i % vertices.len()];
        let mut arc = vec![0.];
        for i in 1..count {
            arc.push(arc[i - 1] + distance(measure[at(i - 1)], measure[at(i)]));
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
    fn locate(&self, along: f64) -> (usize, f64) {
        let spans = self.points.len() - 1;
        let along = if self.closed {
            along.rem_euclid(1.)
        } else {
            along.clamp(0., 1.)
        };
        let row = along * spans as f64;
        let i = (row.floor() as usize).min(spans - 1);
        (i, row - i as f64)
    }
    fn arc_at(&self, along: f64) -> f64 {
        let (i, t) = self.locate(along);
        self.arc[i] + (self.arc[i + 1] - self.arc[i]) * t
    }
    fn point_at(&self, along: f64) -> Point {
        let (i, t) = self.locate(along);
        lerp(self.points[i], self.points[i + 1], t)
    }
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

enum Along {
    /// The second field, zero on the left side and one on the right.
    Open(Vec<f64>),
    /// A direction field around a closed band. With `cut`, rows start where they cross
    /// that edge path between the rails and are spaced by arc length alone.
    Closed {
        direction: Vec<[f64; 2]>,
        reversed: bool,
        cut: Option<HashMap<Edge, usize>>,
    },
}

pub(crate) struct SurfaceField {
    points: Vec<Point>,
    measure: Vec<Point>,
    triangles: Vec<[usize; 3]>,
    level: Vec<f64>,
    along: Along,
    rails: [Rail; 2],
    buckets: Vec<Vec<u32>>,
    /// Rows are spaced by arc length because the second field folds along some row.
    spaced: bool,
    rows: Mutex<HashMap<u64, Arc<Row>>>,
}

fn distance(a: Point, b: Point) -> f64 {
    (0..3)
        .map(|k| (f64::from(a[k]) - f64::from(b[k])).powi(2))
        .sum::<f64>()
        .sqrt()
}

fn lerp(a: Point, b: Point, t: f64) -> Point {
    std::array::from_fn(|k| (f64::from(a[k]) + (f64::from(b[k]) - f64::from(a[k])) * t) as f32)
}

/// Newell's area-weighted normal of a polygon.
fn newell(face: &[usize], points: &[Point]) -> Point64 {
    let mut n = [0.; 3];
    for (i, &a) in face.iter().enumerate() {
        let (p, q) = (
            points[a].map(f64::from),
            points[face[(i + 1) % face.len()]].map(f64::from),
        );
        n[0] += (p[1] - q[1]) * (p[2] + q[2]);
        n[1] += (p[2] - q[2]) * (p[0] + q[0]);
        n[2] += (p[0] - q[0]) * (p[1] + q[1]);
    }
    n
}

fn unit(n: Point64) -> Point64 {
    let length = (n[0] * n[0] + n[1] * n[1] + n[2] * n[2]).sqrt();
    if length > 0. {
        n.map(|x| x / length)
    } else {
        n
    }
}

/// The selected faces with their small bumps smoothed away. Fixed borders, sharp
/// edges and mirror seams keep their positions, and every face keeps its
/// correspondence with the source. Whole faces are used, so the result does not
/// depend on how each one is split into triangles.
fn simplified(
    points: &[Point],
    polygons: &[Vec<usize>],
    fixed: &BTreeSet<usize>,
    axes: &[usize],
    budget: &Budget,
) -> Result<Option<Vec<Point>>, Error> {
    let mut held = vec![false; points.len()];
    for &v in fixed {
        held[v] = true;
    }
    let mut neighbors = vec![BTreeSet::new(); points.len()];
    let mut normals = HashMap::<Edge, Point64>::new();
    let mut directions = vec![[0.; 3]; points.len()];
    for face in polygons {
        budget.check()?;
        let area = newell(face, points);
        let n = unit(area);
        for (i, &a) in face.iter().enumerate() {
            let b = face[(i + 1) % face.len()];
            if let Some(other) = normals.insert(edge(a, b), n)
                && n[0] * other[0] + n[1] * other[1] + n[2] * other[2] < 0.8
            {
                held[a] = true;
                held[b] = true;
            }
            if axes
                .iter()
                .any(|&k| f64::from(points[a][k]).abs() <= crate::reflection::MIRROR_DISTANCE)
            {
                held[a] = true;
            }
            neighbors[a].insert(b);
            neighbors[b].insert(a);
            for k in 0..3 {
                directions[a][k] += area[k];
            }
        }
    }
    // Move each vertex only along its normal. Sliding it within the surface would
    // change the distances the fields and the row spacing are measured with.
    let mut current: Vec<Point64> = points.iter().map(|p| p.map(f64::from)).collect();
    for _ in 0..2 {
        budget.check()?;
        let mut next = current.clone();
        for (v, adjacent) in neighbors.iter().enumerate() {
            if !held[v] && !adjacent.is_empty() {
                let n = unit(directions[v]);
                let mut lift = 0.;
                for &w in adjacent {
                    for k in 0..3 {
                        lift += n[k] * (current[w][k] - current[v][k]);
                    }
                }
                lift *= 0.5 / adjacent.len() as f64;
                next[v] = std::array::from_fn(|k| current[v][k] + n[k] * lift);
            }
        }
        current = next;
    }
    let current: Vec<Point> = current.iter().map(|p| p.map(|x| x as f32)).collect();
    let mut seen = std::collections::HashSet::new();
    for (v, adjacent) in neighbors.iter().enumerate() {
        if !adjacent.is_empty() && !seen.insert(current[v].map(f32::to_bits)) {
            return Ok(None);
        }
    }
    Ok(Some(current))
}
/// Solve every component of `fixed` over the polygon edges, weighted by inverse edge
/// length on `measure`, or by its square with `squared`.
fn solve(
    count: usize,
    polygons: &[Vec<usize>],
    measure: &[Point],
    fixed: &BTreeMap<usize, Point64>,
    squared: bool,
    budget: &Budget,
) -> Result<Option<Vec<Point64>>, Error> {
    let mut neighbors = vec![BTreeSet::new(); count];
    for face in polygons {
        for (i, &a) in face.iter().enumerate() {
            let b = face[(i + 1) % face.len()];
            neighbors[a].insert(b);
            neighbors[b].insert(a);
        }
    }
    let moving: Vec<_> = (0..count)
        .filter(|v| !fixed.contains_key(v) && !neighbors[*v].is_empty())
        .collect();
    let mut rows = vec![usize::MAX; count];
    for (i, &v) in moving.iter().enumerate() {
        rows[v] = i;
    }
    let (mut diagonal, mut adjacent, mut rhs) = (Vec::new(), Vec::new(), Vec::new());
    for &v in &moving {
        budget.check()?;
        let (mut sum, mut interior, mut value) = (0., Vec::new(), [0.; 3]);
        for &w in &neighbors[v] {
            let length = distance(measure[v], measure[w]);
            if length == 0. {
                return Ok(None);
            }
            let weight = if squared { length * length } else { length }.recip();
            sum += weight;
            if let Some(known) = fixed.get(&w) {
                for k in 0..3 {
                    value[k] += weight * known[k];
                }
            } else {
                interior.push((rows[w], weight));
            }
        }
        diagonal.push(sum);
        adjacent.push(interior);
        rhs.push(value);
    }
    let mut values = vec![[0.; 3]; count];
    for (&v, &p) in fixed {
        values[v] = p;
    }
    if !moving.is_empty() {
        let solved = crate::diffusion::solve_checked(
            &diagonal,
            &adjacent,
            &rhs,
            1e-9,
            budget.remaining(),
            &|| budget.check(),
        )?;
        for (&v, p) in moving.iter().zip(solved) {
            values[v] = p;
        }
    }
    Ok(Some(values))
}

/// Where diagonals 0-2 and 1-3 of a quad pass nearest each other, as the fraction along
/// each.
fn nearest_on_diagonals(q: [Point64; 4]) -> (f64, f64) {
    let sub = |a: Point64, b: Point64| [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
    let dot = |a: Point64, b: Point64| a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
    let (d1, d2, r) = (sub(q[2], q[0]), sub(q[3], q[1]), sub(q[0], q[1]));
    let (a, e, b, c, f) = (
        dot(d1, d1),
        dot(d2, d2),
        dot(d1, d2),
        dot(d1, r),
        dot(d2, r),
    );
    let denominator = a * e - b * b;
    if a <= 0. || e <= 0. || denominator <= 1e-12 * a * e {
        return (0.5, 0.5);
    }
    let s = ((b * f - c * e) / denominator).clamp(0., 1.);
    let t = ((b * s + f) / e).clamp(0., 1.);
    (((b * t - c) / a).clamp(0., 1.), t)
}
/// The shortest edge path between the first vertices of the two rails.
fn cut_path(
    polygons: &[Vec<usize>],
    measure: &[Point],
    lower: &[usize],
    upper: &[usize],
    budget: &Budget,
) -> Result<HashMap<Edge, usize>, Error> {
    let mut neighbors = vec![BTreeSet::new(); measure.len()];
    for face in polygons {
        for (i, &a) in face.iter().enumerate() {
            let b = face[(i + 1) % face.len()];
            neighbors[a].insert(b);
            neighbors[b].insert(a);
        }
    }
    let (first, last) = (lower[0], upper[0]);
    let mut blocked = vec![false; measure.len()];
    for &v in lower.iter().chain(upper) {
        blocked[v] = v != first && v != last;
    }
    let mut cost = vec![f64::INFINITY; measure.len()];
    let mut parent = vec![usize::MAX; measure.len()];
    let mut heap = BinaryHeap::from([std::cmp::Reverse((0u64, first))]);
    cost[first] = 0.;
    while let Some(std::cmp::Reverse((bits, v))) = heap.pop() {
        budget.check()?;
        if v == last {
            break;
        }
        if f64::from_bits(bits) > cost[v] {
            continue;
        }
        for &w in &neighbors[v] {
            let next = cost[v] + distance(measure[v], measure[w]);
            if !blocked[w] && next < cost[w] {
                cost[w] = next;
                parent[w] = v;
                heap.push(std::cmp::Reverse((next.to_bits(), w)));
            }
        }
    }
    if parent[last] == usize::MAX {
        return Err(Error::Solve(
            "This layout could not connect its two chosen border vertices through the band without following either border.",
            0,
        ));
    }
    let mut path = vec![last];
    while *path.last().unwrap() != first {
        path.push(parent[*path.last().unwrap()]);
    }
    path.reverse();
    Ok(path
        .windows(2)
        .enumerate()
        .map(|(i, pair)| (edge(pair[0], pair[1]), i))
        .collect())
}

impl SurfaceField {
    /// A field between two open rails. `lower` and `upper` run from the left side to
    /// the right; `sides` give the left and right borders with their heights in [0, 1].
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn open(
        points: Vec<Point>,
        polygons: &[Vec<usize>],
        lower: &[usize],
        upper: &[usize],
        sides: [&[(usize, f64)]; 2],
        axes: &[usize],
        squared: bool,
        budget: &Budget,
    ) -> Result<Self, Error> {
        if lower.len() < 2 || upper.len() < 2 {
            return Err(Error::Invalid("A surface field needs two rails"));
        }
        let mut fixed = BTreeMap::new();
        for (side, rows) in sides.into_iter().enumerate() {
            for &(v, height) in rows {
                fixed.insert(v, [side as f64, height, 0.]);
            }
        }
        for (height, rail) in [lower, upper].into_iter().enumerate() {
            for (i, &v) in rail.iter().enumerate() {
                fixed.insert(v, [i as f64 / (rail.len() - 1) as f64, height as f64, 0.]);
            }
        }
        Self::build(
            points, polygons, lower, upper, fixed, None, axes, squared, budget,
        )
    }

    /// A field around a closed band between two rings whose first vertices correspond.
    /// With `cut`, rows are spaced by arc length from the shortest edge path between
    /// those two vertices, without the direction field.
    pub(crate) fn closed(
        points: Vec<Point>,
        polygons: &[Vec<usize>],
        lower: &[usize],
        upper: &[usize],
        cut: bool,
        budget: &Budget,
    ) -> Result<Self, Error> {
        if lower.len() < 3 || upper.len() < 3 {
            return Err(Error::Invalid("A closed surface field needs two rings"));
        }
        let mut fixed = BTreeMap::new();
        for (height, ring) in [lower, upper].into_iter().enumerate() {
            for (i, &v) in ring.iter().enumerate() {
                let (s, c) = (i as f64 / ring.len() as f64 * std::f64::consts::TAU).sin_cos();
                fixed.insert(v, [c, s, height as f64]);
            }
        }
        Self::build(
            points,
            polygons,
            lower,
            upper,
            fixed,
            Some(cut),
            &[],
            false,
            budget,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn build(
        points: Vec<Point>,
        polygons: &[Vec<usize>],
        lower: &[usize],
        upper: &[usize],
        fixed: BTreeMap<usize, Point64>,
        closed: Option<bool>,
        axes: &[usize],
        squared: bool,
        budget: &Budget,
    ) -> Result<Self, Error> {
        let mut points = points;
        let held = fixed.keys().copied().collect();
        let smoothed = simplified(&points, polygons, &held, axes, budget)?;
        let mut measure = smoothed.unwrap_or_else(|| points.clone());
        let mut values = solve(points.len(), polygons, &measure, &fixed, squared, budget)?;
        if values.is_none() {
            measure = points.clone();
            values = solve(points.len(), polygons, &measure, &fixed, squared, budget)?;
        }
        let values = values.ok_or(Error::Solve(
            "Two connected source vertices have identical positions.",
            0,
        ))?;
        // Rows followed across a quad diagonal
        // would differ between mirrored faces, whose diagonals need not correspond. A
        // quad's centre is where its diagonals meet, or nearly meet when it is warped.
        // It takes its position from the diagonal of the source tessellation, so the fan
        // lies exactly on the source triangles, and its field values from both.
        let mut values = values;
        let mut triangles = Vec::new();
        for face in polygons {
            if let [a, b, c] = face[..] {
                triangles.push([a, b, c]);
                continue;
            }
            let coords: Vec<_> = face.iter().map(|&v| points[v]).collect();
            let split = crate::tessellation::polygon_checked(&coords, &|| budget.check())?;
            let corner = |i: usize| points[face[i]].map(f64::from);
            let (s, t) = if face.len() == 4 {
                nearest_on_diagonals([corner(0), corner(1), corner(2), corner(3)])
            } else {
                (0., 0.)
            };
            if !(s > 0. && s < 1. && t > 0. && t < 1.) {
                // A centre fan can bridge empty space in a concave source face.
                triangles.extend(split.into_iter().map(|tri| tri.map(|i| face[i])));
                continue;
            }
            let weights = [(1. - s) / 2., (1. - t) / 2., s / 2., t / 2.];
            let first = split.iter().all(|tri| tri.contains(&0) && tri.contains(&2));
            let position = if first {
                [1. - s, 0., s, 0.]
            } else {
                [0., 1. - t, 0., t]
            };
            let mix = |source: &[Point]| {
                let mut sum = [0.; 3];
                for (&v, w) in face.iter().zip(&position) {
                    (0..3).for_each(|k| sum[k] += f64::from(source[v][k]) * w);
                }
                sum.map(|x| x as f32)
            };
            let (physical, working) = (mix(&points), mix(&measure));
            let centre = points.len();
            points.push(physical);
            measure.push(working);
            let mut value = [0.; 3];
            for (&v, w) in face.iter().zip(&weights) {
                (0..3).for_each(|k| value[k] += values[v][k] * w);
            }
            values.push(value);
            for (i, &a) in face.iter().enumerate() {
                triangles.push([a, face[(i + 1) % face.len()], centre]);
            }
        }
        budget.check()?;
        let (level, along) = if let Some(cut) = closed {
            let mut direction = Vec::with_capacity(values.len());
            for p in &values {
                let r = p[0].hypot(p[1]);
                // Only vertices of the selected faces carry a direction.
                direction.push(if r > 0. {
                    [p[0] / r, p[1] / r]
                } else {
                    [0.; 2]
                });
            }
            if !cut
                && polygons
                    .iter()
                    .flatten()
                    .any(|&v| values[v][0].hypot(values[v][1]) < 1e-8)
            {
                return Err(Error::Solve(
                    "This layout could not trace consistent rows between the two fixed borders.",
                    0,
                ));
            }
            // A row runs with the faces' winding along its lower side.
            let forward = polygons.iter().find_map(|face| {
                (0..face.len()).find_map(|i| {
                    let (a, b) = (face[i], face[(i + 1) % face.len()]);
                    let at = lower.iter().position(|&v| v == a)?;
                    if lower[(at + 1) % lower.len()] == b {
                        Some(true)
                    } else if lower[(at + lower.len() - 1) % lower.len()] == b {
                        Some(false)
                    } else {
                        None
                    }
                })
            });
            let cut = cut
                .then(|| cut_path(polygons, &measure, lower, upper, budget))
                .transpose()?;
            (
                values.iter().map(|p| p[2]).collect(),
                Along::Closed {
                    direction,
                    reversed: forward == Some(false),
                    cut,
                },
            )
        } else {
            (
                values.iter().map(|p| p[1]).collect::<Vec<_>>(),
                Along::Open(values.iter().map(|p| p[0]).collect()),
            )
        };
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
        let rails = [lower, upper].map(|rail| Rail::new(rail, &points, &measure, closed.is_some()));
        let mut field = Self {
            points,
            measure,
            triangles,
            level,
            along,
            rails,
            buckets,
            spaced: false,
            rows: Mutex::default(),
        };
        // A fold anywhere changes the spacing rule for every row, so neighbouring rows
        // never mix the two rules.
        for k in 1..16 {
            match field.row(k as f64 / 16., budget) {
                Ok(row) => field.spaced |= !row.increasing,
                Err(Error::Solve(..)) => (),
                Err(error) => return Err(error),
            }
        }
        Ok(field)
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
            let tri = self.triangles[t as usize];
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
        let closed = matches!(self.along, Along::Closed { .. });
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
        match &self.along {
            Along::Open(field) => {
                let value = |key: Edge| field[key.0] + (field[key.1] - field[key.0]) * weight(key);
                if value(keys[0]) > value(*keys.last().unwrap()) {
                    keys.reverse();
                }
                let along = keys.iter().map(|&key| value(key)).collect();
                Ok(self.finish(&keys, along, weight))
            }
            Along::Closed {
                direction,
                reversed,
                cut,
            } => {
                if *reversed {
                    keys.reverse();
                }
                let turn = |key: Edge| {
                    let t = weight(key);
                    let (p, q) = (direction[key.0], direction[key.1]);
                    let (x, y) = (p[0] + (q[0] - p[0]) * t, p[1] + (q[1] - p[1]) * t);
                    (y.atan2(x) / std::f64::consts::TAU).rem_euclid(1.)
                };
                let first = if let Some(cut) = cut {
                    (0..keys.len())
                        .filter(|&i| cut.contains_key(&keys[i]))
                        .min_by_key(|&i| cut[&keys[i]])
                        .ok_or(TRACE)?
                } else {
                    // Start just after the direction passes through zero.
                    let turns: Vec<_> = keys.iter().map(|&key| turn(key)).collect();
                    (0..keys.len())
                        .min_by(|&i, &j| turns[i].total_cmp(&turns[j]))
                        .unwrap()
                };
                keys.rotate_left(first);
                keys.push(keys[0]);
                let mut along = Vec::<f64>::with_capacity(keys.len());
                for (i, &key) in keys.iter().enumerate() {
                    let value = turn(key);
                    along.push(match along.last() {
                        _ if i + 1 == keys.len() => value + 1.,
                        Some(&previous) => {
                            // Unwrap toward the previous point; a fold shows as a decrease.
                            value + (previous - value).round()
                        }
                        None => value,
                    });
                }
                let mut row = self.finish(&keys, along, weight);
                row.increasing &= cut.is_none();
                Ok(row)
            }
        }
    }

    fn finish(&self, keys: &[Edge], along: Vec<f64>, weight: impl Fn(Edge) -> f64) -> Row {
        let place = |source: &[Point], key: Edge| lerp(source[key.0], source[key.1], weight(key));
        let working: Vec<_> = keys.iter().map(|&key| place(&self.measure, key)).collect();
        let mut arc = vec![0.];
        for pair in working.windows(2) {
            arc.push(arc.last().unwrap() + distance(pair[0], pair[1]));
        }
        let total = arc.last().unwrap().max(f64::MIN_POSITIVE);
        arc.iter_mut().for_each(|a| *a /= total);
        // The solver leaves the field uncertain well below this step. Where a row passes
        // close to a vertex, two neighbouring crossings can swap within that uncertainty.
        let increasing = along.windows(2).all(|pair| pair[1] >= pair[0] - 1e-6);
        let mut along = along;
        if increasing {
            for i in 1..along.len() {
                along[i] = along[i].max(along[i - 1]);
            }
        }
        Row {
            points: keys.iter().map(|&key| place(&self.points, key)).collect(),
            arc,
            increasing,
            along,
        }
    }

    /// The source point at `along` in [0, 1] on the row at `height` in [0, 1].
    pub(crate) fn place(&self, along: f64, height: f64, budget: &Budget) -> Result<Point, Error> {
        if height <= 0. {
            return Ok(self.rails[0].point_at(along));
        }
        if height >= 1. {
            return Ok(self.rails[1].point_at(along));
        }
        let row = self.row(height, budget)?;
        let (target, closed) = match &self.along {
            Along::Open(_) => (along, false),
            Along::Closed { .. } => {
                // The direction halfway between the two rings' stations, as their
                // chord blend gives it.
                let station = |rail: &Rail| {
                    let spans = (rail.points.len() - 1) as f64;
                    let row = along.rem_euclid(1.) * spans;
                    let (i, t) = (row.floor(), row - row.floor());
                    let at = |k: f64| (k / spans * std::f64::consts::TAU).sin_cos();
                    let ((s0, c0), (s1, c1)) = (at(i), at(i + 1.));
                    [c0 + (c1 - c0) * t, s0 + (s1 - s0) * t]
                };
                let (p, q) = (station(&self.rails[0]), station(&self.rails[1]));
                let x = p[0] * (1. - height) + 2. * q[0] * height;
                let y = p[1] * (1. - height) + 2. * q[1] * height;
                ((y.atan2(x) / std::f64::consts::TAU).rem_euclid(1.), true)
            }
        };
        if row.increasing && !self.spaced {
            let target = if closed && target < row.along[0] {
                target + 1.
            } else {
                target
            };
            return Ok(row.at(&row.along, target));
        }
        let [lower, upper] = &self.rails;
        let (a, mut b) = (lower.arc_at(along), upper.arc_at(along));
        if closed {
            // Blend the two rings' positions the short way around.
            b += (a - b).round();
        }
        let mut distance = a + (b - a) * height;
        if closed {
            // A row found through the direction field starts where that field is zero.
            distance = (distance - row.arc_at_start(&self.along)).rem_euclid(1.);
        }
        Ok(row.at(&row.arc, distance))
    }
}

impl Row {
    /// How far around its ring a closed row starts, for arc-length spacing.
    fn arc_at_start(&self, along: &Along) -> f64 {
        match along {
            Along::Closed { cut: None, .. } => self.along[0],
            _ => 0.,
        }
    }
}

#[cfg(test)]
#[path = "../../tests/native_surface_field.rs"]
mod tests;
