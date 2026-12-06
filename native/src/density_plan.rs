//! Density schedules and bounded fitting consume a retained rim instead of Python geometry.
use crate::{
    Point,
    errors::Error,
    layout::{Spec, Transition},
    work_queue::{Expanded, LayoutQueue},
};
use pyo3::prelude::*;
use std::{
    collections::{BTreeMap, BTreeSet},
    sync::Arc,
};
#[path = "density_band.rs"]
pub(crate) mod band;
pub(crate) use topopatch_geometry as minimum;
#[path = "density_search.rs"]
mod search;
pub(crate) use search::run;

#[cfg(test)]
#[path = "../../tests/density_prefit.rs"]
mod prefit_tests;
type Partition = (usize, usize);

/// Tile an orthogonal unit-step contour using only its boundary coordinates.
pub(crate) fn lattice_fill(
    rim: &[Point],
    normal: Point,
    budget: &crate::budget::Budget,
) -> Result<Option<Expanded>, Error> {
    use crate::vector::{cross, dot, mathutils_normalized, sub};
    if rim.len() < 4 {
        return Ok(None);
    }
    let u = sub(rim[1], rim[0]);
    let scale = dot(u, u);
    if scale <= 0. {
        return Ok(None);
    }
    let v = mathutils_normalized(cross(normal, u)).map(|a| a * scale.sqrt());
    let point =
        |x: i32, y: i32| std::array::from_fn(|i| rim[0][i] + u[i] * x as f32 + v[i] * y as f32);
    let mut keys = Vec::with_capacity(rim.len());
    let mut ids = BTreeMap::new();
    for (i, &p) in rim.iter().enumerate() {
        let d = sub(p, rim[0]);
        let x = (dot(d, u) / scale).round_ties_even();
        let y = (dot(d, v) / scale).round_ties_even();
        if x.abs() > 65536. || y.abs() > 65536. {
            return Ok(None);
        }
        let key = (x as i32, y as i32);
        let gap = sub(p, point(key.0, key.1));
        if dot(gap, gap) > scale * 1e-8 || ids.insert(key, i).is_some() {
            return Ok(None);
        }
        keys.push(key);
    }
    let mut crossings = BTreeMap::<i32, Vec<i32>>::new();
    let mut signed = 0i64;
    for (&(x, y), &(a, b)) in keys.iter().zip(keys.iter().cycle().skip(1)) {
        if (x - a).abs() + (y - b).abs() != 1 {
            return Ok(None);
        }
        if y != b {
            crossings.entry(y.min(b)).or_default().push(x);
        }
        signed += i64::from(x) * i64::from(b) - i64::from(a) * i64::from(y);
    }
    let mut points = rim.to_vec();
    let mut faces = Vec::new();
    for (y, mut xs) in crossings {
        budget.check()?;
        xs.sort_unstable();
        if !xs.len().is_multiple_of(2) {
            return Ok(None);
        }
        for pair in xs.as_chunks::<2>().0 {
            if faces.len() + (pair[1] - pair[0]) as usize > 65536 {
                return Ok(None);
            }
            for x in pair[0]..pair[1] {
                let mut face = Vec::with_capacity(4);
                for key in [(x, y), (x + 1, y), (x + 1, y + 1), (x, y + 1)] {
                    face.push(*ids.entry(key).or_insert_with(|| {
                        points.push(point(key.0, key.1));
                        points.len() - 1
                    }));
                }
                if signed < 0 {
                    face.reverse();
                }
                faces.push(face);
            }
        }
    }
    Ok((!faces.is_empty()).then(|| Expanded::mapped(rim.len(), points, faces)))
}

/// The quads of a minimum-face fill using only these rim vertices, or None when the rim
/// is odd, longer than 100 vertices or has no convex subdivision.
#[pyfunction]
pub(crate) fn minimum_quads(
    py: Python<'_>,
    ring: Vec<Point>,
    normal: Point,
    seconds: Option<f64>,
) -> PyResult<Option<Vec<Vec<usize>>>> {
    if !crate::budget::valid_seconds(seconds)
        || ring.iter().flatten().chain(&normal).any(|v| !v.is_finite())
    {
        return Err(Error::Invalid("Invalid fixed-rim quadrangulation input").into());
    }
    let budget = crate::budget::Budget::start(seconds);
    py.detach(|| minimum::faces(&ring, normal, || budget.check()))
        .map_err(Into::into)
}
#[derive(Clone)]
struct Candidate {
    rows: Spec,
    band: Option<[usize; 3]>,
    count: usize,
}
type Choice = (f64, Candidate);

fn cells(width: usize, height: usize, edits: &[Transition]) -> Result<usize, Error> {
    let mut count = width
        .checked_mul(height)
        .ok_or(Error::Invalid("Invalid Density topology count"))? as i128;
    for &(row, change, _, span) in edits {
        let following = height
            .checked_sub(row)
            .and_then(|n| n.checked_sub(1))
            .ok_or(Error::Invalid("Invalid Density transition row"))?;
        count +=
            i128::from(change) * following as i128 + i128::from(change.max(0)) + span as i128 - 2;
    }
    usize::try_from(count)
        .ok()
        .filter(|&count| count > 0)
        .ok_or(Error::Invalid("Invalid Density topology count"))
}

fn direction_allowed(count: usize, reference: usize, factor: f64) -> bool {
    !((factor < 1. && count > reference) || (factor > 1. && count < reference))
}
fn schedule(
    w: usize,
    h: usize,
    direction: i32,
    steps: usize,
    padding: usize,
    phase: usize,
) -> Option<Vec<Transition>> {
    let mut current = w as i32;
    let mut result = Vec::new();
    for number in 0..2 * steps {
        let (row, sign) = if number < steps {
            (padding + number, direction)
        } else {
            (h - padding - steps + number - steps, -direction)
        };
        let wide = current + (2 * sign).max(0);
        if wide < 3 {
            return None;
        }
        let index = if number < steps {
            number
        } else {
            2 * steps - 1 - number
        };
        let fraction = match phase {
            0..=2 => phase as f64 / 2.,
            3 => (index % 2) as f64,
            4 => (index as f64 + 0.5) / steps as f64,
            _ => (index as f64 * 0.618 + 0.25) % 1.,
        };
        result.push((
            row,
            2 * sign,
            ((wide - 3) as f64 * fraction).round_ties_even() as usize,
            3,
        ));
        current += 2 * sign;
    }
    Some(result)
}
fn compatible(
    w: usize,
    h: usize,
    start: usize,
    edits: &[Transition],
    maps: &[Vec<usize>],
    n: usize,
) -> bool {
    let corners = [
        start,
        (start + w) % n,
        (start + w + h) % n,
        (start + 2 * w + h) % n,
    ];
    let keys: BTreeSet<_> = edits.iter().copied().collect();
    for map in maps {
        let mut permutation = [0; 4];
        for i in 0..4 {
            let Some(index) = corners.iter().position(|&c| c == map[corners[i]]) else {
                return false;
            };
            permutation[i] = index;
        }
        let (horizontal, vertical) = match permutation {
            [0, 1, 2, 3] => continue,
            [1, 0, 3, 2] => (true, false),
            [3, 2, 1, 0] => (false, true),
            [2, 3, 0, 1] => (true, true),
            _ => {
                if !edits.is_empty() || w != h {
                    return false;
                } else {
                    continue;
                }
            }
        };
        let mut current = w as i32;
        for band in edits.chunk_by(|a, b| a.0 == b.0) {
            let following = current + band.iter().map(|t| t.1).sum::<i32>();
            let wide = current.max(following) as usize;
            for &(row, change, start, span) in band {
                let reflected = (
                    if vertical { h - 1 - row } else { row },
                    if vertical { -change } else { change },
                    if horizontal {
                        wide - span - start
                    } else {
                        start
                    },
                    span,
                );
                if !keys.contains(&reflected) {
                    return false;
                }
            }
            current = following;
        }
    }
    true
}
#[pyclass(frozen)]
pub(crate) struct DensityPlan {
    points: Arc<Vec<Point>>,
    target: usize,
    near: Vec<Candidate>,
    far: Vec<Candidate>,
}
impl DensityPlan {
    pub(crate) fn compatible_partition(
        w: usize,
        h: usize,
        start: usize,
        maps: &[Vec<usize>],
        n: usize,
    ) -> bool {
        compatible(w, h, start, &[], maps, n)
    }
    pub(crate) fn prepare(
        points: Arc<Vec<Point>>,
        partitions: Vec<Partition>,
        target: usize,
        maps: &[Vec<usize>],
        check: &dyn Fn() -> Result<(), Error>,
    ) -> Result<Self, Error> {
        if target == 0 {
            return Err(Error::Invalid("Density target must be positive"));
        }
        let n = points.len();
        let mut choices: Vec<Choice> = Vec::new();
        let mut seen = BTreeSet::new();
        let mut seen_regular = BTreeSet::new();
        for (start, w) in partitions {
            let h = n / 2 - w;
            for (w, h, offset) in [(w, h, start), (h, w, (start + w) % n)] {
                if seen_regular.insert(crate::partition::regular_key(w, h, offset)) {
                    choices.push((
                        (w as f64 * h as f64 / target as f64).ln().abs(),
                        Candidate {
                            rows: (w, h, Vec::new(), offset),
                            band: None,
                            count: w * h,
                        },
                    ));
                    for x in BTreeSet::from([0, w / 4, w / 2]) {
                        for y in BTreeSet::from([0, h / 4, h / 2]) {
                            let (mut nx, mut ny, mut xp, mut yp, mut bands) = (w, h, x, y, 0);
                            for layers in 1.. {
                                bands += 2 * (nx + ny + xp + yp);
                                nx += 2 * xp;
                                ny += 2 * yp;
                                let count = nx * ny + bands;
                                if count > 65536 {
                                    break;
                                }
                                choices.push((
                                    (count as f64 / target as f64).ln().abs(),
                                    Candidate {
                                        rows: (w, h, Vec::new(), offset),
                                        band: Some([x, y, layers]),
                                        count,
                                    },
                                ));
                                xp = nx / 2;
                                yp = ny / 2;
                                if xp == 0 && yp == 0 {
                                    break;
                                }
                            }
                        }
                    }
                }
                let mut offer = |edits: Vec<Transition>| -> Result<(), Error> {
                    if !seen.insert((w, h, edits.clone(), offset))
                        || !compatible(w, h, offset, &edits, maps, n)
                    {
                        return Ok(());
                    }
                    let faces = cells(w, h, &edits)?;
                    choices.push((
                        (faces as f64 / target as f64).ln().abs(),
                        Candidate {
                            rows: (w, h, edits, offset),
                            band: None,
                            count: faces,
                        },
                    ));
                    Ok(())
                };
                for direction in [-1_i32, 1] {
                    let max = 12
                        .min(h / 2)
                        .min(if direction < 0 { (w - 1) / 2 } else { h / 2 });
                    for steps in 1..=max {
                        for padding in 0..=3.min((h - 2 * steps) / 2) {
                            for phase in 0..6 {
                                check()?;
                                let Some(edits) = schedule(w, h, direction, steps, padding, phase)
                                else {
                                    continue;
                                };
                                offer(edits)?;
                            }
                        }
                    }
                    let wide = w + (4 * direction).max(0) as usize;
                    if h >= 2 && wide >= 7 {
                        for (top, bottom) in
                            BTreeSet::from([(0, h - 1), (h / 3, (h / 3 + 1).max(2 * h / 3))])
                        {
                            for inset in BTreeSet::from([0, (wide - 7) / 2]) {
                                check()?;
                                let edits = [(top, 2 * direction), (bottom, -2 * direction)]
                                    .into_iter()
                                    .flat_map(|(row, change)| {
                                        crate::partition::separated(wide, row, change, inset)
                                    })
                                    .collect();
                                offer(edits)?;
                            }
                        }
                    }
                }
            }
        }
        choices.sort_by(|a, b| a.0.total_cmp(&b.0));
        // Limits apply within each face count, independent of the requested target.
        let mut per_partition = BTreeMap::new();
        let mut per_count = BTreeMap::new();
        let mut selected = Vec::new();
        for (_, spec) in choices {
            let count = spec.count;
            let total = per_count.entry(count).or_insert(0);
            let partition = per_partition
                .entry((count, spec.rows.0, spec.rows.1, spec.rows.3))
                .or_insert(0);
            if *total < 96 && *partition < 16 {
                *total += 1;
                *partition += 1;
                selected.push(spec);
            }
        }
        let far = selected.split_off(96.min(selected.len()));
        Ok(Self {
            points,
            target,
            near: selected,
            far,
        })
    }
}
#[pymethods]
impl DensityPlan {
    #[allow(clippy::too_many_arguments)]
    #[pyo3(signature=(normal,masks,tolerance,reference,factor,target,source,goal,chart,strength,seconds))]
    fn search(
        &self,
        py: Python<'_>,
        normal: Point,
        masks: Vec<u8>,
        tolerance: f64,
        reference: usize,
        factor: f64,
        target: usize,
        source: Option<&Bound<'_, PyAny>>,
        goal: Option<&crate::goal_projection::GoalProjection>,
        chart: Option<&crate::surface_coordinates::Chart>,
        strength: f64,
        seconds: Option<f64>,
    ) -> PyResult<(Expanded, bool)> {
        let source = source.map(Expanded::from_python).transpose()?;
        search::run(
            self, py, normal, masks, tolerance, reference, factor, target, source, goal, chart,
            strength, seconds,
        )
    }
    #[pyo3(signature = (normal,masks,tolerance,seconds,near,source,direction=None))]
    #[allow(clippy::too_many_arguments)]
    fn queue(
        &self,
        normal: Point,
        masks: Vec<u8>,
        tolerance: f64,
        seconds: Option<f64>,
        near: bool,
        source: Option<(usize, Vec<Point>, Vec<Vec<usize>>)>,
        direction: Option<(usize, f64)>,
    ) -> PyResult<DensityQueue> {
        if direction.is_some_and(|(reference, factor)| {
            reference == 0 || !factor.is_finite() || factor <= 0.
        }) {
            return Err(Error::Invalid("Invalid Density count direction").into());
        }
        let mut queue = LayoutQueue::new(seconds, 16, true, true, masks, tolerance)?;
        let context = queue.add_boundary(self.points.clone(), normal)?;
        let specs = if near {
            self.near.clone()
        } else {
            self.far.clone()
        };
        let minimum_count = self.points.len() / 2 - 1;
        let try_minimum = self.points.len() <= 100
            && near == (self.target == minimum_count)
            && direction.is_none_or(|(reference, factor)| {
                direction_allowed(minimum_count, reference, factor)
            });
        Ok(DensityQueue {
            queue,
            context,
            specs: specs.into_iter(),
            target: self.target,
            max_error: f64::INFINITY,
            source,
            try_minimum,
            normal,
            index: 0,
            pending: BTreeMap::new(),
            direction,
        })
    }
    #[getter]
    fn counts(&self) -> (usize, usize) {
        (self.near.len(), self.far.len())
    }
}
#[pyclass]
pub(crate) struct DensityQueue {
    queue: LayoutQueue,
    context: usize,
    specs: std::vec::IntoIter<Candidate>,
    target: usize,
    max_error: f64,
    source: Option<crate::adaptive::Input>,
    try_minimum: bool,
    normal: Point,
    index: usize,
    pending: BTreeMap<usize, (usize, usize)>,
    direction: Option<(usize, f64)>,
}
#[pymethods]
impl DensityQueue {
    pub(crate) fn limit_error(&mut self, error: f64) {
        self.max_error = self.max_error.min(error);
    }
    fn take_ready(&mut self, py: Python<'_>) -> PyResult<Option<(usize, Expanded)>> {
        loop {
            let mut pending_faces: usize = self.pending.values().map(|(_, faces)| faces).sum();
            if std::mem::take(&mut self.try_minimum) {
                let ring = self.queue.boundary(self.context)?;
                let count = ring.len() / 2 - 1;
                if (count as f64 / self.target as f64).ln().abs() <= self.max_error
                    && let Some(faces) = minimum::faces(ring, self.normal, || self.queue.check())?
                {
                    let job = self.queue.submit_fit(self.context, ring.to_vec(), faces)?;
                    self.pending.insert(job, (self.specs.len() + 2, count));
                    pending_faces += count;
                }
            }
            if let Some((boundary, points, faces)) = self.source.take() {
                if boundary != self.queue.boundary(self.context)?.len() {
                    return Err(Error::Invalid("Foreign Density source boundary").into());
                }
                if self.direction.is_none_or(|(reference, factor)| {
                    direction_allowed(faces.len(), reference, factor)
                }) {
                    let count = faces.len();
                    pending_faces += count;
                    let job = self.queue.submit_fit(self.context, points, faces)?;
                    self.pending.insert(job, (self.index, count));
                }
                self.index += 1;
            }
            while self.pending.len() < 16 {
                if !self.pending.is_empty()
                    && self
                        .specs
                        .as_slice()
                        .first()
                        .is_some_and(|s| pending_faces + s.count > 65536)
                {
                    break;
                }
                let Some(spec) = self.specs.next() else { break };
                let count = spec.count;
                if (count as f64 / self.target as f64).ln().abs() > self.max_error {
                    self.specs = Vec::new().into_iter();
                    break;
                }
                self.queue.check()?;
                let index = self.index;
                self.index += 1;
                if let Some((reference, factor)) = self.direction
                    && !direction_allowed(count, reference, factor)
                {
                    continue;
                }
                pending_faces += count;
                let job = if let Some(pairs) = spec.band {
                    let layout = band::layout(&spec.rows, pairs, || self.queue.check())?;
                    let (_, points, faces) =
                        crate::adaptive::position(self.queue.boundary(self.context)?, &layout);
                    self.queue.submit_fit(self.context, points, faces)?
                } else {
                    self.queue.submit_layout(self.context, spec.rows)?
                };
                self.pending.insert(job, (index, count));
            }
            if self.pending.is_empty() {
                return Ok(None);
            }
            let (job, result) = self.queue.completed(py)?;
            let (index, _) = self
                .pending
                .remove(&job)
                .ok_or(Error::Invalid("Unknown density completion"))?;
            let fit = match result {
                Ok(fit) => fit,
                Err(Error::Solve(..)) => continue,
                Err(error) => return Err(crate::errors::failed_job(py, job, error)),
            };
            if let Some(candidate) = self.queue.accepted_fit(self.context, &fit)? {
                return Ok(Some((index, candidate)));
            }
        }
    }
    #[pyo3(signature = (candidate, target=None))]
    fn quality(
        &self,
        py: Python<'_>,
        candidate: &Expanded,
        target: Option<f64>,
    ) -> PyResult<(f64, f64, f64, f64, f64)> {
        py.detach(|| {
            self.queue.check()?;
            let points: Vec<_> = candidate.input.1.iter().map(|p| p.map(f64::from)).collect();
            let faces: Result<Vec<[usize; 4]>, _> = candidate
                .input
                .2
                .iter()
                .map(|f| f.as_slice().try_into())
                .collect();
            let faces = faces.map_err(|_| Error::Invalid("Density requires quads"))?;
            let result =
                crate::density_quality::measure(&points, &faces, target).map_err(Error::Invalid)?;
            self.queue.check()?;
            Ok::<_, Error>(result)
        })
        .map_err(Into::into)
    }
    fn close(&mut self, py: Python<'_>) {
        self.queue.close(py)
    }
    #[getter]
    fn active_jobs(&self) -> usize {
        self.queue.stats().3
    }
}
