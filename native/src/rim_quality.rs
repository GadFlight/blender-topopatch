//! Sampled rectangular layout scoring; coordinates and exterior directions share one frame.
use crate::vector::{add, coons, scale};
use crate::vector::{
    cross, mathutils_dot as dot, mathutils_length as length, mathutils_normalized as normalized,
    sub,
};
use crate::{Point, budget::Budget, errors::Error, surface_coordinates::Chart};
use pyo3::prelude::*;
use std::collections::{BTreeSet, HashMap};
use std::f64::consts::PI;

type Pair = (usize, usize);
type Neighbor = (Point, bool);
type RankedRim = (f64, f64, usize, usize);
type GridChoice = (crate::work_queue::Expanded, f64, usize, usize);

pub(crate) struct Composition {
    pub(crate) boundary: usize,
    pub(crate) points: Vec<Point>,
    pub(crate) faces: Vec<Vec<usize>>,
    pub(crate) core: Vec<usize>,
    pub(crate) order: Vec<usize>,
    pub(crate) prefix: Vec<Vec<usize>>,
}
impl Composition {
    fn core_layout(&self, input: &crate::adaptive::Input) -> crate::adaptive::Input {
        let mut rows = self.order.clone();
        rows.extend(self.core.len()..self.core.len() + input.1.len() - input.0);
        let mut points: Vec<_> = self.core.iter().map(|&v| self.points[v]).collect();
        points.extend_from_slice(&input.1[input.0..]);
        let mut faces = self.prefix.clone();
        faces.extend(
            input
                .2
                .iter()
                .map(|face| face.iter().map(|&v| rows[v]).collect()),
        );
        (self.core.len(), points, faces)
    }
    pub(crate) fn combined(&self, input: &crate::adaptive::Input) -> crate::adaptive::Input {
        let inner;
        let input = if self.prefix.is_empty() {
            input
        } else {
            inner = self.core_layout(input);
            &inner
        };
        let mut rows = self.core.clone();
        rows.extend(self.points.len()..self.points.len() + input.1.len() - input.0);
        let mut points = self.points.clone();
        points.extend_from_slice(&input.1[input.0..]);
        let mut faces = self.faces.clone();
        faces.extend(
            input
                .2
                .iter()
                .map(|face| face.iter().map(|&v| rows[v]).collect()),
        );
        (self.boundary, points, faces)
    }
}
fn address(index: usize, w: usize, h: usize) -> Pair {
    if index <= w {
        (index, 0)
    } else if index <= w + h {
        (w, index - w)
    } else if index <= 2 * w + h {
        (2 * w + h - index, h)
    } else {
        (0, 2 * (w + h) - index)
    }
}
fn continues(a: usize, b: usize, start: usize, w: usize, n: usize) -> bool {
    let h = n / 2 - w;
    let (a, b) = (
        address((a + n - start) % n, w, h),
        address((b + n - start) % n, w, h),
    );
    (a.0 == b.0 && a.0 > 0 && a.0 < w && a.1.min(b.1) == 0 && a.1.max(b.1) == h)
        || (a.1 == b.1 && a.1 > 0 && a.1 < h && a.0.min(b.0) == 0 && a.0.max(b.0) == w)
}
pub(crate) fn position(p: &[Point], w: usize, i: usize, j: usize) -> Point {
    let (n, h) = (p.len(), p.len() / 2 - w);
    if j == 0 {
        return p[i];
    }
    if i == w {
        return p[w + j];
    }
    if j == h {
        return p[2 * w + h - i];
    }
    if i == 0 {
        return p[(n - j) % n];
    }
    let (u, v) = (i as f64 / w as f64, j as f64 / h as f64);
    coons(
        [p[i], p[2 * w + h - i], p[(n - j) % n], p[w + j]],
        [p[0], p[w], p[n - h], p[w + h]],
        u,
        v,
    )
}
#[pyclass]
pub(crate) struct RimQueue {
    pub(crate) points: std::sync::Arc<Vec<Point>>,
    outside: Vec<Vec<Point>>,
    normal: Point,
    candidates: Vec<RankedRim>,
    cursor: usize,
    budget: Budget,
    triangle: Option<(Vec<Point>, Vec<usize>, [usize; 3])>,
    goal: Option<crate::goal_projection::GoalProjection>,
    chart: Option<Chart>,
    strength: f32,
    relax: bool,
    hints: Vec<Pair>,
    pub(crate) composition: Option<std::sync::Arc<Composition>>,
    /// For a rim without a chart: its layouts are physical, so the queue applies the rule.
    /// A chart maps working coordinates and applies its own.
    pub(crate) seam: crate::work_queue::Seam,
}

#[cfg(test)]
#[path = "../../tests/rim_prefilter.rs"]
mod prefilter_tests;

impl RimQueue {
    fn next_partitions(&mut self, maps: Option<&[Vec<usize>]>) -> Result<Vec<Pair>, Error> {
        // Keep the original batch boundaries and ordering. Only omit geometry work
        // for partitions that Density would discard after ranking this same batch.
        let end = (self.cursor + 32).min(self.candidates.len());
        let mut ranked = Vec::new();
        let n = self.points.len();
        for i in self.cursor..end {
            self.budget.check()?;
            let (_, structural, start, width) = self.candidates[i];
            if maps.is_some_and(|maps| {
                !crate::density_plan::DensityPlan::compatible_partition(
                    width,
                    n / 2 - width,
                    start,
                    maps,
                    n,
                )
            }) {
                continue;
            }
            if self.relax || self.preview_valid(start, width)? {
                ranked.push((structural + self.geometry(start, width)?, start, width));
            }
        }
        self.cursor = end;
        ranked.sort_by(|a, b| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1)).then(a.2.cmp(&b.2)));
        Ok(ranked.into_iter().map(|(_, s, w)| (s, w)).collect())
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn select_circle(
        &mut self,
        py: Python<'_>,
        graph: &crate::virtual_graph::Graph,
        ring: Vec<usize>,
        masks: Vec<u8>,
        tolerance: f64,
        circular: bool,
        width: Option<usize>,
    ) -> PyResult<(bool, Option<crate::work_queue::Expanded>)> {
        crate::virtual_graph::validate(graph)?;
        if ring.len() < 3 || ring.iter().any(|&v| v >= graph.points.len()) {
            return Err(Error::Invalid("Invalid circular-grid source boundary").into());
        }
        let full: Vec<Point> = ring
            .iter()
            .map(|&v| {
                let p = graph.points[v];
                [p.0 as f32, p.1 as f32, p.2 as f32]
            })
            .collect();
        if self.chart.as_ref().is_some_and(|chart| {
            !chart.matches_boundary(if self.composition.is_some() {
                self.source_boundary()
            } else {
                &full
            })
        }) {
            return Ok((false, None));
        }
        let order: Vec<_> = (0..ring.len())
            .filter(|&i| ring.len().is_multiple_of(2) || i != 1)
            .collect();
        if self.points.len() != order.len()
            || order
                .iter()
                .zip(self.points.iter())
                .any(|(&i, &p)| full[i] != p)
        {
            return Err(Error::Invalid("Circular-grid ranking belongs to another boundary").into());
        }
        let mut fixed_width = width;
        loop {
            let batch = if width.is_some() {
                let Some(w) = fixed_width.take() else { break };
                vec![(0, w)]
            } else {
                self.next(py)?
            };
            if batch.is_empty() {
                break;
            }
            for (start, w) in batch {
                self.budget.check()?;
                let rolled: Vec<_> = (0..order.len())
                    .map(|i| order[(start + i) % order.len()])
                    .collect();
                let mut input =
                    py.detach(|| crate::simple_grid::grid(&full, &rolled, w, &self.budget))?;
                if !ring.len().is_multiple_of(2) {
                    input.2.insert(0, vec![0, 1, 2]);
                }
                let symmetric = |points: &[Point]| -> Result<bool, Error> {
                    if masks.is_empty() {
                        return Ok(true);
                    }
                    let points: Vec<_> = points.iter().map(|p| p.map(f64::from)).collect();
                    crate::reflection::maps(
                        &points,
                        &input.2,
                        &masks,
                        tolerance,
                        self.budget.remaining(),
                    )
                    .map(|maps| maps.is_some())
                };
                if !py.detach(|| symmetric(&input.1))? {
                    continue;
                }
                let points = if circular {
                    crate::inner::circularize(
                        py,
                        (*graph).clone(),
                        ring.clone(),
                        input.1.clone(),
                        input.2.clone(),
                        self.budget.remaining(),
                    )?
                } else {
                    input.1.clone()
                };
                if !py.detach(|| symmetric(&points))? {
                    continue;
                }
                input.1 = points;
                input = self.combined(input);
                if self.chart.is_none() && !self.seam.admits(&input.1, &input.2) {
                    continue;
                }
                if let Some(chart) = &self.chart {
                    let mapped = py.detach(|| {
                        chart.project_checked(&input.1, &input.2, self.strength, &self.budget)
                    })?;
                    if mapped.is_none() {
                        continue;
                    }
                }
                let result = crate::work_queue::Expanded::retained(std::sync::Arc::new(input));
                if let Some(goal) = &self.goal
                    && py.detach(|| goal.mapped(&result, &self.budget))?.is_none()
                {
                    continue;
                }
                return Ok((true, Some(result)));
            }
        }
        Ok((true, None))
    }

    fn source_boundary(&self) -> &[Point] {
        self.composition.as_ref().map_or_else(
            || {
                self.triangle
                    .as_ref()
                    .map_or(self.points.as_slice(), |(rim, _, _)| rim.as_slice())
            },
            |outer| &outer.points[..outer.boundary],
        )
    }
    fn combined(&self, input: crate::adaptive::Input) -> crate::adaptive::Input {
        match &self.composition {
            Some(outer) => outer.combined(&input),
            None => input,
        }
    }
    fn quality(&self, input: &crate::adaptive::Input) -> Result<Option<f64>, Error> {
        if let Some(chart) = &self.chart {
            let composed;
            let input = if let Some(outer) = &self.composition {
                composed = outer.combined(input);
                &composed
            } else {
                input
            };
            let Some((physical, faces)) =
                chart.project_checked(&input.1, &input.2, self.strength, &self.budget)?
            else {
                return Ok(None);
            };
            layout_quality(&physical, &faces, input.0, &|| self.budget.check()).map(Some)
        } else {
            if !self.seam.axes().is_empty() || self.goal.is_some() {
                let composed;
                let complete = if let Some(outer) = &self.composition {
                    composed = outer.combined(input);
                    &composed
                } else {
                    input
                };
                if let Some(goal) = &self.goal {
                    let candidate = crate::work_queue::Expanded::retained(std::sync::Arc::new(
                        complete.clone(),
                    ));
                    if goal.mapped(&candidate, &self.budget)?.is_none() {
                        return Ok(None);
                    }
                }
                if !self.seam.admits(&complete.1, &complete.2) {
                    return Ok(None);
                }
            }
            let inner;
            let input = if let Some(outer) = &self.composition
                && !outer.prefix.is_empty()
            {
                inner = outer.core_layout(input);
                &inner
            } else {
                input
            };
            layout_quality(&input.1, &input.2, input.0, &|| self.budget.check()).map(Some)
        }
    }
    fn sample(&self, p: Point) -> Result<Option<(Point, Point)>, Error> {
        if let Some(chart) = &self.chart {
            chart.metric_sample(p, self.strength)
        } else {
            Ok(Some((p, self.normal)))
        }
    }
    fn geometry(&self, start: usize, w: usize) -> Result<f64, Error> {
        let (n, h) = (self.points.len(), self.points.len() / 2 - w);
        let ring: Vec<_> = (0..n).map(|i| self.points[(start + i) % n]).collect();
        let mut cache = HashMap::new();
        let mut sample = |i, j| -> Result<Option<(Point, Point)>, Error> {
            if let Some(&p) = cache.get(&(i, j)) {
                return Ok(p);
            }
            self.budget.check()?;
            let p = self.sample(position(&ring, w, i, j))?;
            cache.insert((i, j), p);
            Ok(p)
        };
        let mut turns = Vec::new();
        let mut distortion = Vec::new();
        let mut samples: BTreeSet<_> = (0..n)
            .step_by((n / 32).max(1))
            .map(|i| (i + n - start) % n)
            .collect();
        samples.extend([0, w, w + h, 2 * w + h]);
        for index in samples {
            let (i, j) = address(index, w, h);
            let corner = (i == 0 || i == w) && (j == 0 || j == h);
            let (ni, nj) = if j == 0 || j == h {
                (i, if j == 0 { 1 } else { h - 1 })
            } else {
                (if i == 0 { 1 } else { w - 1 }, j)
            };
            let (Some((vertex, normal)), Some((inner, _))) = (sample(i, j)?, sample(ni, nj)?)
            else {
                return Ok(f64::INFINITY);
            };
            let inside = sub(inner, vertex);
            let inside = sub(inside, scale(normal, dot(inside, normal)));
            for &outside in &self.outside[(start + index) % n] {
                let outside = sub(outside, scale(normal, dot(outside, normal)));
                if corner {
                    turns.push(PI)
                } else if length(inside) > 0. && length(outside) > 0. {
                    turns.push(
                        (-dot(normalized(inside), normalized(outside)))
                            .clamp(-1., 1.)
                            .acos(),
                    );
                    distortion.push((length(inside) / length(outside)).ln().abs());
                }
            }
        }
        for fu in [0.1, 0.5, 0.9] {
            for fv in [0.1, 0.5, 0.9] {
                let (i, j) = (
                    ((fu * w as f64) as usize).min(w - 1),
                    ((fv * h as f64) as usize).min(h - 1),
                );
                let (Some((origin, normal)), Some((u, _)), Some((v, _))) =
                    (sample(i, j)?, sample(i + 1, j)?, sample(i, j + 1)?)
                else {
                    return Ok(f64::INFINITY);
                };
                let (u, v) = (sub(u, origin), sub(v, origin));
                if length(u).min(length(v)) == 0. || dot(cross(u, v), normal) <= 0. {
                    distortion.push(100.)
                } else {
                    distortion.push(
                        (length(u) / length(v)).ln().abs()
                            + dot(normalized(u), normalized(v)).abs(),
                    )
                }
            }
        }
        let worst_turn = turns.iter().copied().fold(0., f64::max) / (PI / 18.);
        let mean_turn = turns.iter().sum::<f64>() / turns.len().max(1) as f64 / (PI / 18.);
        Ok(0.25 * worst_turn.round_ties_even() / 9.
            + mean_turn.round_ties_even() / 9.
            + 2. * distortion.iter().copied().fold(0., f64::max)
            + distortion.iter().sum::<f64>() / distortion.len().max(1) as f64)
    }
    fn preview_valid(&self, start: usize, w: usize) -> Result<bool, Error> {
        let (n, h) = (self.points.len(), self.points.len() / 2 - w);
        let ring: Vec<_> = (0..n).map(|i| self.points[(start + i) % n]).collect();
        let mut cells = BTreeSet::new();
        for i in 0..w {
            cells.extend([(i, 0), (i, h - 1)]);
        }
        for j in 0..h {
            cells.extend([(0, j), (w - 1, j)]);
        }
        for u in [0.1, 0.5, 0.9] {
            for v in [0.1, 0.5, 0.9] {
                cells.insert((
                    ((u * w as f64) as usize).min(w - 1),
                    ((v * h as f64) as usize).min(h - 1),
                ));
            }
        }
        let axis = normalized(sub(ring[1], ring[0]));
        let other = cross(self.normal, axis);
        let mut cache = HashMap::new();
        for (i, j) in cells {
            self.budget.check()?;
            let mut quad = Vec::with_capacity(4);
            for key in [(i, j), (i + 1, j), (i + 1, j + 1), (i, j + 1)] {
                quad.push(*cache.entry(key).or_insert_with(|| {
                    let p = sub(position(&ring, w, key.0, key.1), ring[0]);
                    [dot(p, axis), dot(p, other)]
                }));
            }
            let [a, b, c, d] = [quad[0], quad[1], quad[2], quad[3]];
            let area = [(a, b), (b, c), (c, d), (d, a)]
                .iter()
                .map(|(p, q)| p[0] * q[1] - p[1] * q[0])
                .sum::<f64>();
            if area <= 0.
                || crate::validation::crossed(a, b, c, d)
                || crate::validation::crossed(b, c, d, a)
            {
                return Ok(false);
            }
        }
        Ok(true)
    }
}
#[pymethods]
impl RimQueue {
    #[new]
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn new(
        py: Python<'_>,
        points: Vec<Point>,
        neighbors: Vec<Vec<Neighbor>>,
        degrees: Vec<usize>,
        open: Vec<bool>,
        hints: Vec<Pair>,
        chart: Option<Chart>,
        strength: f32,
        seconds: Option<f64>,
        relax: bool,
    ) -> PyResult<Self> {
        let n = points.len();
        if n < 4
            || !n.is_multiple_of(2)
            || neighbors.len() != n
            || degrees.len() != n
            || open.len() != n
            || points.iter().flatten().any(|v| !v.is_finite())
            || neighbors
                .iter()
                .flatten()
                .any(|(p, _)| p.iter().any(|v| !v.is_finite()))
            || hints.iter().any(|&(a, b)| a >= n || b >= n)
            || !crate::budget::valid_seconds(seconds)
            || !strength.is_finite()
            || strength < 0.
        {
            return Err(Error::Invalid("Invalid rectangular ranking input").into());
        }
        let budget = Budget::start(seconds);
        py.detach(|| {
            budget.check()?;
            let center = crate::vector::mean(points.iter().copied());
            let normal = normalized(
                (0..n)
                    .map(|i| cross(sub(points[i], center), sub(points[(i + 1) % n], center)))
                    .fold([0.; 3], add),
            );
            let mut result = Self {
                points: std::sync::Arc::new(points),
                outside: Vec::new(),
                normal,
                candidates: Vec::new(),
                cursor: 0,
                budget: budget.clone(),
                chart,
                strength,
                relax,
                hints: hints.clone(),
                triangle: None,
                goal: None,
                composition: None,
                seam: crate::work_queue::Seam::default(),
            };
            for (i, row) in neighbors.into_iter().enumerate() {
                budget.check()?;
                let origin = result
                    .sample(result.points[i])?
                    .ok_or(Error::Invalid("Rim outside source chart"))?
                    .0;
                let mut outside = Vec::new();
                for (p, working) in row {
                    let point = if working {
                        result
                            .sample(p)?
                            .ok_or(Error::Invalid("Exterior outside source chart"))?
                            .0
                    } else {
                        p
                    };
                    outside.push(sub(point, origin));
                }
                result.outside.push(outside);
            }
            let area = (0..n)
                .map(|i| {
                    dot(
                        cross(
                            sub(result.points[i], center),
                            sub(result.points[(i + 1) % n], center),
                        ),
                        normal,
                    )
                })
                .sum::<f64>()
                .abs()
                / 2.;
            let mut lengths: Vec<_> = (0..n)
                .map(|i| length(sub(result.points[i], result.points[(i + 1) % n])))
                .collect();
            lengths.sort_by(f64::total_cmp);
            let spacing = (lengths[n / 2 - 1] + lengths[n / 2]) / 2.;
            let half = n / 2;
            let target = (area / (spacing * spacing).max(1e-20))
                .clamp(1., ((half / 2) * (half - half / 2)).max(1) as f64);
            let mut base = 0.;
            let mut delta = Vec::new();
            let mut corner = Vec::new();
            for i in 0..n {
                let vertex = result.points[i];
                let previous = result.points[(i + n - 1) % n];
                let next = result.points[(i + 1) % n];
                let angle = dot(
                    normalized(sub(previous, vertex)),
                    normalized(sub(next, vertex)),
                );
                // Straight runs read float noise as tiny signed turns; count them as convex so
                // both engines classify them alike.
                let convex = dot(cross(sub(vertex, previous), sub(next, vertex)), normal)
                    > -1e-3 * length(sub(vertex, previous)) * length(sub(next, vertex));
                let expected = if open[i] {
                    if convex && angle > -0.5 { 2. } else { 3. }
                } else {
                    4.
                };
                let degree = degrees[i] as f64;
                base += (degree + 1. - expected).powi(2);
                delta.push((degree - expected).powi(2) - (degree + 1. - expected).powi(2));
                corner.push(angle.abs() + if convex { 0. } else { 1. });
            }
            for w in 1..=half / 2 {
                budget.check()?;
                let h = half - w;
                let density = (w as f64 * h as f64 / target).ln().abs();
                for start in 0..if w == h { w } else { half } {
                    let corners = [
                        start,
                        (start + w) % n,
                        (start + half) % n,
                        (start + half + w) % n,
                    ];
                    let poles = base + corners.iter().map(|&i| delta[i]).sum::<f64>();
                    let continuity = 2.
                        * hints
                            .iter()
                            .filter(|&&(a, b)| !continues(a, b, start, w, n))
                            .count() as f64
                        / hints.len().max(1) as f64;
                    let structural = 2. * poles / n as f64 + continuity + 4. * density;
                    let rough = structural + 0.15 * corners.iter().map(|&i| corner[i]).sum::<f64>();
                    result.candidates.push((rough, structural, start, w));
                }
            }
            result.candidates.sort_by(|a, b| {
                a.0.total_cmp(&b.0)
                    .then(a.1.total_cmp(&b.1))
                    .then(a.2.cmp(&b.2))
                    .then(a.3.cmp(&b.3))
            });
            Ok::<_, Error>(result)
        })
        .map_err(PyErr::from)
    }
    #[allow(clippy::too_many_arguments)]
    fn circle_grid_retained(
        &mut self,
        py: Python<'_>,
        graph: &crate::graph_context::GraphContext,
        ring: Vec<usize>,
        masks: Vec<u8>,
        tolerance: f64,
        circular: bool,
        width: Option<usize>,
    ) -> PyResult<(bool, Option<crate::work_queue::Expanded>)> {
        self.select_circle(py, &graph.graph, ring, masks, tolerance, circular, width)
    }
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn circle_grid(
        &mut self,
        py: Python<'_>,
        graph: crate::virtual_graph::Graph,
        ring: Vec<usize>,
        masks: Vec<u8>,
        tolerance: f64,
        circular: bool,
        width: Option<usize>,
    ) -> PyResult<(bool, Option<crate::work_queue::Expanded>)> {
        self.select_circle(py, &graph, ring, masks, tolerance, circular, width)
    }
    /// The first 32 chart-ranked partitions, preceded on a low-density source by
    /// rectangles closest to its face count that continue every symmetric edge pair.
    pub(crate) fn loop_partitions(
        &mut self,
        py: Python<'_>,
        reference: Option<usize>,
    ) -> PyResult<Vec<Pair>> {
        let n = self.points.len();
        let mut pairs = Vec::new();
        while pairs.len() < 32 && !self.done() {
            pairs.extend(self.next(py)?);
        }
        pairs.truncate(32);
        if let Some(cells) = reference.filter(|v| *v > 0 && *v <= n) {
            let half = n / 2;
            if let Some(width) = (1..half).min_by_key(|&w| (w * (half - w)).abs_diff(cells)) {
                let mut preferred: Vec<_> = (0..n)
                    .filter(|&i| {
                        self.hints
                            .iter()
                            .all(|&(a, b)| continues(a, b, i, width, n))
                    })
                    .map(|i| (i, width))
                    .collect();
                let mut seen: BTreeSet<_> = preferred.iter().copied().collect();
                preferred.extend(pairs.into_iter().filter(|p| seen.insert(*p)));
                return Ok(preferred);
            }
        }
        Ok(pairs)
    }
    /// The queue ranks the even remainder. Fit, validate and score the full odd disk,
    /// including its fixed triangle, for every grid partition.
    fn set_triangle(&mut self, rim: Vec<Point>, corner: usize) -> PyResult<()> {
        let n = rim.len();
        if n != self.points.len() + 1
            || n < 5
            || n.is_multiple_of(2)
            || corner >= n
            || rim.iter().flatten().any(|v| !v.is_finite())
        {
            return Err(Error::Invalid("Invalid odd grid boundary").into());
        }
        let order: Vec<_> = (0..n)
            .map(|i| (corner + n - 1 + i) % n)
            .filter(|&i| i != corner)
            .collect();
        if !order
            .iter()
            .zip(self.points.iter())
            .all(|(&i, p)| rim[i] == *p)
        {
            return Err(Error::Invalid("Triangle does not match the ranked grid boundary").into());
        }
        self.triangle = Some((rim, order, [(corner + n - 1) % n, corner, (corner + 1) % n]));
        Ok(())
    }
    fn set_goal(&mut self, goal: crate::goal_projection::GoalProjection) {
        self.goal = Some(goal);
    }
    /// Join every grid this queue builds to fixed outer rings before it is mapped, ranked
    /// and returned. `core` lists the rings' innermost vertices in this queue's rim order.
    fn compose(
        &mut self,
        boundary: usize,
        points: Vec<Point>,
        faces: Vec<Vec<usize>>,
        core: Vec<usize>,
    ) -> PyResult<()> {
        let rim = self
            .triangle
            .as_ref()
            .map_or(self.points.as_slice(), |(rim, _, _)| rim);
        if boundary > points.len()
            || core.len() != rim.len()
            || core
                .iter()
                .zip(rim.iter())
                .any(|(&v, rim)| points.get(v) != Some(rim))
            || points.iter().flatten().any(|v| !v.is_finite())
            || faces
                .iter()
                .any(|face| face.len() < 3 || face.iter().any(|&v| v >= points.len()))
        {
            return Err(Error::Invalid("Outer rings do not end on this grid rim").into());
        }
        self.composition = Some(std::sync::Arc::new(Composition {
            boundary,
            points,
            faces,
            order: (0..core.len()).collect(),
            core,
            prefix: Vec::new(),
        }));
        Ok(())
    }
    #[pyo3(signature=(normal,masks,tolerance,fans=None))]
    pub(crate) fn best_grid(
        &mut self,
        py: Python<'_>,
        normal: Point,
        masks: Vec<u8>,
        tolerance: f64,
        fans: Option<crate::clipped_grid::FanEvidence>,
    ) -> PyResult<(bool, Option<GridChoice>)> {
        if self
            .chart
            .as_ref()
            .is_some_and(|chart| !chart.matches_boundary(self.source_boundary()))
        {
            return Ok((false, None));
        }
        if normal.iter().any(|v| !v.is_finite()) {
            return Err(Error::Invalid("Invalid grid normal").into());
        }
        let budget = self.budget.clone();
        let clipped = if let Some((counts, eligible, open_rim, chords)) = fans {
            if counts.len() != self.points.len() {
                return Err(Error::Invalid("Clipped grid fan count differs from the rim").into());
            }
            py.detach(|| crate::clipped_grid::infer(&counts, eligible, open_rim, &chords, &budget))?
        } else {
            None
        };
        let composition = self.composition.clone();
        let boundary = self.points.len();
        let symmetric = |points: &[Point], faces: &[Vec<usize>]| -> Result<bool, Error> {
            if masks.is_empty() {
                return Ok(true);
            }
            let inner;
            let (points, faces) = if let Some(outer) = &composition
                && !outer.prefix.is_empty()
            {
                inner = outer.core_layout(&(boundary, points.to_vec(), faces.to_vec()));
                (inner.1.as_slice(), inner.2.as_slice())
            } else {
                (points, faces)
            };
            let points: Vec<_> = points.iter().map(|p| p.map(f64::from)).collect();
            crate::reflection::maps(&points, faces, &masks, tolerance, budget.remaining())
                .map(|v| v.is_some())
        };
        // Keep the two historical search passes and their attempt limits.
        let mut best: Option<(f64, usize, usize, crate::work_queue::Expanded)> = None;
        // Repeated results cannot beat the improving incumbent, but still consume attempt slots.
        let mut fitted = BTreeSet::new();
        'passes: for repair in [false, true] {
            self.cursor = 0;
            self.relax = repair;
            let mut attempted = 0;
            'candidates: while !self.done() {
                let batch = self.next(py)?;
                for (start, width) in batch {
                    self.budget.check()?;
                    let result = if fitted.insert((start, width)) {
                        py.detach(
                            || -> Result<Option<(crate::work_queue::Expanded, f64)>, Error> {
                                let mut input = if let Some((rim, order, triangle)) = &self.triangle
                                {
                                    let rolled: Vec<_> = order
                                        .iter()
                                        .cycle()
                                        .skip(start)
                                        .take(order.len())
                                        .copied()
                                        .collect();
                                    let mut layout =
                                        crate::simple_grid::grid(rim, &rolled, width, &budget)?;
                                    layout.2.insert(0, triangle.to_vec());
                                    layout
                                } else {
                                    let spec =
                                        (width, self.points.len() / 2 - width, Vec::new(), start);
                                    let layout =
                                        crate::layout::generate(&spec, self.points.len(), || {
                                            budget.check()
                                        })?;
                                    crate::adaptive::position(&self.points, &layout)
                                };
                                if !symmetric(&input.1, &input.2)? {
                                    return Ok(None);
                                }
                                input.1 =
                                    crate::simple_grid::relaxed(&input, normal, &self.budget)?;
                                let areas: Vec<_> = input
                                    .2
                                    .iter()
                                    .map(|f| crate::simple_grid::area(&input.1, f))
                                    .collect();
                                if !symmetric(&input.1, &input.2)?
                                    || !crate::validation::canonical_indexed(
                                        &input.1,
                                        &input.2,
                                        normal,
                                        &areas,
                                        &|| self.budget.check(),
                                    )?
                                {
                                    return Ok(None);
                                }
                                let Some(score) = self.quality(&input)? else {
                                    return Ok(None);
                                };
                                let continuity = 2.
                                    * self
                                        .hints
                                        .iter()
                                        .filter(|&&(a, b)| {
                                            !continues(a, b, start, width, self.points.len())
                                        })
                                        .count() as f64
                                    / self.hints.len().max(1) as f64;
                                Ok(Some((
                                    crate::work_queue::Expanded::retained(std::sync::Arc::new(
                                        input,
                                    )),
                                    score + continuity,
                                )))
                            },
                        )?
                    } else {
                        None
                    };
                    if let Some((candidate, score)) = result
                        && best
                            .as_ref()
                            .is_none_or(|(old, s, w, _)| (score, start, width) < (*old, *s, *w))
                    {
                        best = Some((score, start, width, candidate));
                    }
                    if best.is_some() && crate::budget::refinement_finished(1.) {
                        break 'passes;
                    }
                    if best.is_some() || repair {
                        attempted += 1
                    }
                    if attempted == if repair { 32 } else { 8 }
                        || best.as_ref().is_some_and(|(score, _, _, _)| *score < 1e-5)
                    {
                        break 'candidates;
                    }
                }
            }
            let half = self.points.len() / 2;
            if best
                .as_ref()
                .is_some_and(|(_, _, w, _)| 2 * *w * (half - *w) >= (half / 2) * (half - half / 2))
            {
                break;
            }
        }
        if let Some(clipped) =
            clipped.filter(|_| best.is_none() || !crate::budget::refinement_finished(1.))
        {
            let chosen = py.detach(
                || -> Result<Option<(crate::work_queue::Expanded, f64)>, Error> {
                    let mut input = clipped.position(&self.points, &budget)?;
                    input.1 = crate::simple_grid::relaxed(&input, normal, &budget)?;
                    let areas: Vec<_> = input
                        .2
                        .iter()
                        .map(|f| crate::simple_grid::area(&input.1, f))
                        .collect();
                    if !symmetric(&input.1, &input.2)?
                        || !crate::validation::canonical_indexed(
                            &input.1,
                            &input.2,
                            normal,
                            &areas,
                            &|| budget.check(),
                        )?
                    {
                        return Ok(None);
                    }
                    let Some(score) = self.quality(&input)? else {
                        return Ok(None);
                    };
                    let score = score + clipped.continuity(&self.hints, &budget)?;
                    Ok(Some((
                        crate::work_queue::Expanded::retained(std::sync::Arc::new(input)),
                        score,
                    )))
                },
            )?;
            if let Some((candidate, score)) = chosen
                && best.as_ref().is_none_or(|(old, _, _, _)| score <= *old)
            {
                best = Some((score, 0, 0, candidate));
            }
        }
        Ok((
            true,
            best.map(|(score, start, width, candidate)| {
                let candidate = if self.composition.is_some() {
                    crate::work_queue::Expanded::retained(std::sync::Arc::new(
                        self.combined(candidate.input.as_ref().clone()),
                    ))
                } else {
                    candidate
                };
                (candidate, score, start, width)
            }),
        ))
    }

    pub(crate) fn density_plan(
        &mut self,
        py: Python<'_>,
        target: usize,
        masks: Vec<u8>,
        tolerance: f64,
    ) -> PyResult<crate::density_plan::DensityPlan> {
        let points: Vec<_> = self.points.iter().map(|p| p.map(f64::from)).collect();
        let maps = py
            .detach(|| {
                crate::reflection::maps(&points, &[], &masks, tolerance, self.budget.remaining())
            })?
            .ok_or(Error::Solve(
                "Density needs a boundary matching the enabled symmetry.",
                0,
            ))?;
        let mut partitions = Vec::new();
        while partitions.len() < 12 && !self.done() {
            for (start, w) in py.detach(|| self.next_partitions(Some(&maps)))? {
                partitions.push((start, w));
                if partitions.len() == 12 {
                    break;
                }
            }
        }
        py.detach(|| {
            crate::density_plan::DensityPlan::prepare(
                self.points.clone(),
                partitions,
                target,
                &maps,
                &|| self.budget.check(),
            )
        })
        .map_err(Into::into)
    }

    /// Structural order breaks ties between alignments at the requested face count.
    pub(crate) fn density_partitions(&self, target: f64, limit: usize) -> Vec<Pair> {
        let mut ranked: Vec<_> = self
            .candidates
            .iter()
            .enumerate()
            .map(|(index, &(_, _, start, width))| {
                let count = width * (self.points.len() / 2 - width);
                ((count as f64 - target).abs(), index, (start, width))
            })
            .collect();
        ranked.sort_by(|a, b| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1)));
        ranked.into_iter().take(limit).map(|r| r.2).collect()
    }

    pub(crate) fn next(&mut self, py: Python<'_>) -> PyResult<Vec<Pair>> {
        py.detach(|| self.next_partitions(None))
            .map_err(PyErr::from)
    }
    pub(crate) fn done(&self) -> bool {
        self.cursor == self.candidates.len()
    }
}
/// Simple Fill's area/density and edge distortion preference, shared with source mapping.
pub(crate) fn layout_quality(
    points: &[Point],
    faces: &[Vec<usize>],
    boundary: usize,
    check: &dyn Fn() -> Result<(), Error>,
) -> Result<f64, Error> {
    check()?;
    if boundary < 3
        || boundary > points.len()
        || faces.is_empty()
        || points.iter().flatten().any(|v| !v.is_finite())
        || faces
            .iter()
            .any(|f| f.len() < 3 || f.iter().any(|&v| v >= points.len()))
    {
        return Err(Error::Invalid("Invalid layout quality input"));
    }
    let mut lengths: Vec<_> = (0..boundary)
        .map(|i| length(sub(points[i], points[(i + 1) % boundary])))
        .collect();
    lengths.sort_by(f64::total_cmp);
    let spacing = if boundary.is_multiple_of(2) {
        (lengths[boundary / 2 - 1] + lengths[boundary / 2]) / 2.
    } else {
        lengths[boundary / 2]
    };
    let (mut area, mut total, mut worst) = (0., 0., 0f64);
    let (mut angle_error, mut corners) = (0f64, 0usize);
    for face in faces {
        check()?;
        if face.len() == 4 {
            for i in 0..4 {
                let point = points[face[i]];
                let u: [f64; 3] = std::array::from_fn(|k| {
                    f64::from(points[face[(i + 3) % 4]][k]) - f64::from(point[k])
                });
                let v: [f64; 3] = std::array::from_fn(|k| {
                    f64::from(points[face[(i + 1) % 4]][k]) - f64::from(point[k])
                });
                let dot = |a: [f64; 3], b: [f64; 3]| (0..3).map(|k| a[k] * b[k]).sum::<f64>();
                angle_error += (dot(u, v).powi(2) / (dot(u, u) * dot(v, v)).max(1e-40)).min(1.);
                corners += 1;
            }
        }
        let mut vector = [0f32; 3];
        let mut min = f64::INFINITY;
        let mut max = 0f64;
        for i in 0..face.len() {
            let (a, b) = (points[face[i]], points[face[(i + 1) % face.len()]]);
            let edge = length(sub(a, b));
            min = min.min(edge);
            max = max.max(edge);
            for (axis, value) in vector.iter_mut().enumerate() {
                let (j, k) = ((axis + 1) % 3, (axis + 2) % 3);
                *value += ((f64::from(a[j]) - f64::from(b[j]))
                    * (f64::from(a[k]) + f64::from(b[k]))) as f32;
            }
        }
        area += length(vector) * 0.5;
        let distortion = (max / min.max(1e-20)).ln();
        total += distortion;
        worst = worst.max(distortion);
    }
    let half = boundary / 2;
    let target = (area / (spacing * spacing).max(1e-20))
        .min(((half / 2) * (half - half / 2)) as f64)
        .max(1.);
    Ok(4. * (faces.len() as f64 / target).ln().abs()
        + 2. * worst
        + total / faces.len() as f64
        + 0.05 * angle_error / corners.max(1) as f64)
}

#[pyfunction]
pub(crate) fn score_layout(
    py: Python<'_>,
    points: pyo3::buffer::PyBuffer<f32>,
    faces: Vec<Vec<usize>>,
    boundary: usize,
    seconds: Option<f64>,
) -> PyResult<f64> {
    if !crate::budget::valid_seconds(seconds) {
        return Err(Error::Invalid("Invalid layout quality budget").into());
    }
    let budget = Budget::start(seconds);
    let storage = crate::mesh_input::read(py, points, 3)?;
    let (points, _) = storage.as_chunks::<3>();
    py.detach(|| layout_quality(points, &faces, boundary, &|| budget.check()))
        .map_err(Into::into)
}
