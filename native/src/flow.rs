//! Reference-compatible incoming-flow tracing and geometric ranking, batched across candidates.
//!
//! This is a parity port of `adaptive_topology.evaluate`; keep the walk and the summation
//! order in step with the Python reference.
use crate::budget::{Budget, valid_seconds};
use crate::errors::Error;
use crate::vector::distance;
use pyo3::exceptions::{PyTimeoutError, PyValueError};
use pyo3::prelude::*;
use rayon::prelude::*;
use std::collections::{BTreeMap, BTreeSet};

use crate::Point64;
type Port = (i64, i64);
pub(crate) type OutsideInput = (BTreeMap<i64, Point64>, Vec<Vec<i64>>, Vec<Port>);
/// Immutable exterior facts shared by every candidate in a retained search.
pub(crate) struct OutsideContext {
    input: OutsideInput,
    prepared: std::sync::OnceLock<(AdjacencySeed, usize)>,
}
impl std::ops::Deref for OutsideContext {
    type Target = OutsideInput;
    fn deref(&self) -> &Self::Target {
        &self.input
    }
}
impl OutsideContext {
    pub(crate) fn new(input: OutsideInput) -> Self {
        Self {
            input,
            prepared: std::sync::OnceLock::new(),
        }
    }
    fn prepared(
        &self,
        check: &impl Fn() -> Result<(), Error>,
    ) -> Result<&(AdjacencySeed, usize), Error> {
        check()?;
        if let Some(value) = self.prepared.get() {
            return Ok(value);
        }
        let (outside, faces, ports) = &self.input;
        for point in outside.values() {
            check()?;
            if point.iter().any(|v| !v.is_finite()) {
                return Err(Error::Invalid("Invalid adaptive ranking input"));
            }
        }
        let mut required = 0;
        let mut vertex = |v: i64| -> Result<(), Error> {
            if !outside.contains_key(&v) {
                if v < 0 {
                    return Err(Error::Invalid("Invalid adaptive ranking input"));
                }
                required = required.max(v as usize + 1);
            }
            Ok(())
        };
        for face in faces {
            check()?;
            if face.len() < 3 {
                return Err(Error::Invalid("Invalid adaptive ranking input"));
            }
            for &v in face {
                vertex(v)?;
            }
        }
        for &(a, b) in ports {
            check()?;
            vertex(a)?;
            vertex(b)?;
        }
        let seed = AdjacencySeed::new(faces, check)?;
        // A cancelled attempt is never cached. Concurrent first users may prepare the same
        // immutable exterior; only a completed result is published to subsequent calls.
        let _ = self.prepared.set((seed, required));
        Ok(self.prepared.get().unwrap())
    }
    pub(crate) fn validate_candidate(
        &self,
        geometry: &Geometry,
        check: &impl Fn() -> Result<(), Error>,
    ) -> Result<(), Error> {
        let (_, required) = self.prepared(check)?;
        if geometry.0.len() < *required {
            return Err(Error::Invalid("Invalid adaptive ranking input"));
        }
        for (i, p) in geometry.0.iter().enumerate() {
            if i % 256 == 0 {
                check()?;
            }
            if p.iter().any(|v| !v.is_finite()) {
                return Err(Error::Invalid("Invalid adaptive ranking input"));
            }
        }
        for (i, f) in geometry.1.iter().enumerate() {
            if i % 256 == 0 {
                check()?;
            }
            if f.len() < 3 || f.iter().any(|&v| v >= geometry.0.len()) {
                return Err(Error::Invalid("Invalid adaptive ranking input"));
            }
        }
        check()
    }
    pub(crate) fn rank(
        &self,
        geometry: &Geometry,
        check: &(impl Fn() -> Result<(), Error> + Sync),
    ) -> Result<LayoutAssessment, Error> {
        self.validate_candidate(geometry, check)?;
        rank_prepared(
            geometry,
            &self.0,
            &self.1,
            &self.2,
            Some(&self.prepared(check)?.0),
            check,
        )
    }
}

pub(crate) type Geometry = (Vec<Point64>, Vec<Vec<usize>>);
type ScoreRows = (usize, usize, f64, f64, f64, f64, usize, f64, f64);
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct Score {
    pub(crate) considered: usize,
    pub(crate) exits: usize,
    pub(crate) worst_bend: f64,
    pub(crate) mean_bend: f64,
    pub(crate) mean_winding: f64,
    pub(crate) worst_winding: f64,
    pub(crate) poles: usize,
    pub(crate) length_quality: f64,
    pub(crate) path_cost: f64,
}
impl Score {
    fn rows(self) -> ScoreRows {
        (
            self.considered,
            self.exits,
            self.worst_bend,
            self.mean_bend,
            self.mean_winding,
            self.worst_winding,
            self.poles,
            self.length_quality,
            self.path_cost,
        )
    }
}
impl<'py> IntoPyObject<'py> for Score {
    type Target = <ScoreRows as IntoPyObject<'py>>::Target;
    type Output = <ScoreRows as IntoPyObject<'py>>::Output;
    type Error = <ScoreRows as IntoPyObject<'py>>::Error;
    fn into_pyobject(self, py: Python<'py>) -> Result<Self::Output, Self::Error> {
        self.rows().into_pyobject(py)
    }
}

/// The ranking entry points' budget, validated with their shared message.
fn ranking_budget(seconds: Option<f64>) -> PyResult<Budget> {
    if !valid_seconds(seconds) {
        return Err(PyValueError::new_err("Invalid ranking budget"));
    }
    Ok(Budget::start(seconds))
}

fn ranking_error(message: Error) -> PyErr {
    if message == Error::Timeout {
        PyTimeoutError::new_err("Adaptive ranking calculation limit reached")
    } else {
        PyErr::from(message)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn square_without_external_ports() {
        let square = (
            vec![[0., 0., 0.], [1., 0., 0.], [1., 1., 0.], [0., 1., 0.]],
            vec![vec![0, 1, 2, 3]],
        );
        assert_eq!(
            evaluate(&square, &BTreeMap::new(), &[], &[], &|| Ok(()))
                .unwrap()
                .rows(),
            (0, 0, 0., 0., 0., 0., 4, 0., 0.)
        );
    }

    #[test]
    fn column_through_a_grid_is_one_clean_flow() {
        // A 2x2 patch (rim 0..7, center 8) with one quad above and one below the middle column.
        let patch = (
            vec![
                [0., 0., 0.],
                [1., 0., 0.],
                [2., 0., 0.],
                [2., 1., 0.],
                [2., 2., 0.],
                [1., 2., 0.],
                [0., 2., 0.],
                [0., 1., 0.],
                [1., 1., 0.],
            ],
            vec![
                vec![0, 1, 8, 7],
                vec![1, 2, 3, 8],
                vec![8, 3, 4, 5],
                vec![7, 8, 5, 6],
            ],
        );
        let outside = BTreeMap::from([
            (-1, [0., -1., 0.]),
            (-2, [1., -1., 0.]),
            (-3, [2., -1., 0.]),
            (-4, [0., 3., 0.]),
            (-5, [1., 3., 0.]),
            (-6, [2., 3., 0.]),
        ]);
        let faces = vec![
            vec![-1, -2, 1, 0],
            vec![-2, -3, 2, 1],
            vec![6, 5, -5, -4],
            vec![5, 4, -6, -5],
        ];
        let ports = vec![(1, -2), (5, -5)];
        let score = evaluate(&patch, &outside, &faces, &ports, &|| Ok(())).unwrap();
        assert_eq!((score.considered, score.exits, score.poles), (2, 2, 6));
        assert!(score.worst_bend.abs() < 1e-12 && score.mean_winding.abs() < 1e-12);
    }

    #[test]
    fn interruption_inside_indexing_and_shape() {
        use std::sync::atomic::{AtomicUsize, Ordering};
        let calls = AtomicUsize::new(0);
        let check = || {
            if calls.fetch_add(1, Ordering::Relaxed) >= 8 {
                Err(Error::Timeout)
            } else {
                Ok(())
            }
        };
        let input = (vec![[0., 0., 0.]; 4], vec![vec![0, 1, 2, 3]; 1000]);
        assert_eq!(
            evaluate(&input, &BTreeMap::new(), &[], &[], &check),
            Err(Error::Timeout)
        );
        assert_eq!(calls.load(Ordering::Relaxed), 9);
        calls.store(0, Ordering::Relaxed);
        let faces = vec![[0, 1, 2, 3]; 3000];
        assert_eq!(
            crate::explore::shape_checked(&input.0, &faces, &check),
            Err(Error::Timeout)
        );
        assert_eq!(calls.load(Ordering::Relaxed), 9);
    }
}

fn bend(a: Point64, b: Point64, c: Point64) -> f64 {
    let u: Point64 = std::array::from_fn(|k| b[k] - a[k]);
    let v: Point64 = std::array::from_fn(|k| c[k] - b[k]);
    let scale =
        (u.iter().map(|x| x * x).sum::<f64>() * v.iter().map(|x| x * x).sum::<f64>()).sqrt();
    if scale == 0.0 {
        2.0
    } else {
        1.0 - ((0..3).map(|k| u[k] * v[k]).sum::<f64>() / scale).clamp(-1.0, 1.0)
    }
}

pub(crate) fn evaluate(
    input: &Geometry,
    outside: &BTreeMap<i64, Point64>,
    faces: &[Vec<i64>],
    ports: &[Port],
    check: &(impl Fn() -> Result<(), Error> + Sync),
) -> Result<Score, Error> {
    evaluate_prepared(input, outside, faces, ports, None, check)
}
fn evaluate_prepared(
    input: &Geometry,
    outside: &BTreeMap<i64, Point64>,
    faces: &[Vec<i64>],
    ports: &[Port],
    seed: Option<&AdjacencySeed>,
    check: &(impl Fn() -> Result<(), Error> + Sync),
) -> Result<Score, Error> {
    check()?;
    let (points, polygons) = input;
    // Candidate rows already own these coordinates; avoid copying them into a tree.
    let point = |vertex: i64| {
        if vertex >= 0 && (vertex as usize) < points.len() {
            points[vertex as usize]
        } else {
            outside[&vertex]
        }
    };
    let adjacency = match seed {
        Some(seed) => seed.with_candidate(points.len(), polygons, check)?,
        None => AdjacencySeed::new(faces, check)?.with_candidate(points.len(), polygons, check)?,
    };
    let flows = adjacency.flows(ports, &point, check)?;
    let ratios = length_ratios(points, polygons, check)?;
    let mut poles = 0;
    for i in 0..points.len() {
        if i % 256 == 0 {
            check()?;
        }
        poles += usize::from(adjacency.regular[i].is_none());
    }
    check()?;
    let Flows {
        considered,
        left: left_count,
        turns,
        windings,
        losses,
    } = flows;
    Ok(Score {
        considered,
        exits: left_count,
        worst_bend: turns.iter().copied().fold(0.0, f64::max),
        mean_bend: turns.iter().sum::<f64>() / turns.len().max(1) as f64,
        mean_winding: windings.iter().sum::<f64>() / windings.len().max(1) as f64,
        worst_winding: windings.iter().copied().fold(0.0, f64::max),
        poles,
        length_quality: 2.0 * ratios.iter().copied().fold(0.0, f64::max)
            + ratios.iter().sum::<f64>() / ratios.len().max(1) as f64,
        path_cost: losses.iter().sum::<f64>() / losses.len().max(1) as f64
            + 0.25 * losses.iter().copied().fold(0.0, f64::max),
    })
}

/// Vertex adjacency over the outside faces and the candidate's own faces.
struct Adjacency {
    /// Only a four-quad fan can continue a flow; every other vertex is a terminus.
    regular: Vec<Option<RegularFan>>,
    outside: BTreeMap<i64, RegularFan>,
}
struct RegularFan {
    neighbors: [i64; 4],
    corners: [(i64, i64); 4],
}
#[derive(Clone, Default)]
struct Fan {
    corners: [(i64, i64); 4],
    count: usize,
    nonquad: bool,
}
impl Fan {
    fn add(&mut self, previous: i64, next: i64, quad: bool) {
        if self.count < 4 {
            self.corners[self.count] = (previous, next);
        }
        self.count += 1;
        self.nonquad |= !quad;
    }
    fn regular(self) -> Option<RegularFan> {
        if self.count != 4 || self.nonquad {
            return None;
        }
        let mut ordered = [0; 8];
        for (i, &(a, b)) in self.corners.iter().enumerate() {
            ordered[2 * i] = a;
            ordered[2 * i + 1] = b;
        }
        ordered.sort_unstable();
        let mut neighbors = [0; 4];
        let mut count = 0;
        for (i, &v) in ordered.iter().enumerate() {
            if i == 0 || ordered[i - 1] != v {
                if count == 4 {
                    return None;
                }
                neighbors[count] = v;
                count += 1;
            }
        }
        (count == 4).then_some(RegularFan {
            neighbors,
            corners: self.corners,
        })
    }
}

/// Per-port flow statistics accumulated in port order.
#[derive(Default)]
struct Flows {
    considered: usize,
    left: usize,
    turns: Vec<f64>,
    windings: Vec<f64>,
    losses: Vec<f64>,
}

#[derive(Clone, Default)]
struct AdjacencySeed {
    fans: BTreeMap<i64, Fan>,
}
impl AdjacencySeed {
    fn add(&mut self, face: &[i64], check: &impl Fn() -> Result<(), Error>) -> Result<(), Error> {
        for (i, &v) in face.iter().enumerate() {
            if i % 256 == 0 {
                check()?;
            }
            self.fans.entry(v).or_default().add(
                face[(i + face.len() - 1) % face.len()],
                face[(i + 1) % face.len()],
                face.len() == 4,
            );
        }
        Ok(())
    }
    fn new(faces: &[Vec<i64>], check: &impl Fn() -> Result<(), Error>) -> Result<Self, Error> {
        let mut seed = Self::default();
        for face in faces {
            seed.add(face, check)?;
        }
        Ok(seed)
    }
    fn with_candidate(
        &self,
        count: usize,
        polygons: &[Vec<usize>],
        check: &impl Fn() -> Result<(), Error>,
    ) -> Result<Adjacency, Error> {
        check()?;
        let mut fans = vec![Fan::default(); count];
        let mut outside = BTreeMap::new();
        for (index, (&v, fan)) in self.fans.iter().enumerate() {
            if index % 256 == 0 {
                check()?;
            }
            if v >= 0 && (v as usize) < count {
                fans[v as usize] = fan.clone();
            } else if let Some(regular) = fan.clone().regular() {
                outside.insert(v, regular);
            }
        }
        for face in polygons {
            check()?;
            for (i, &v) in face.iter().enumerate() {
                if i % 256 == 0 {
                    check()?;
                }
                fans[v].add(
                    face[(i + face.len() - 1) % face.len()] as i64,
                    face[(i + 1) % face.len()] as i64,
                    face.len() == 4,
                );
            }
        }
        let mut regular = Vec::with_capacity(count);
        for (index, fan) in fans.into_iter().enumerate() {
            if index % 256 == 0 {
                check()?;
            }
            regular.push(fan.regular());
        }
        Ok(Adjacency { regular, outside })
    }
}
impl Adjacency {
    fn regular(&self, vertex: i64) -> Option<&RegularFan> {
        if vertex >= 0 && (vertex as usize) < self.regular.len() {
            self.regular[vertex as usize].as_ref()
        } else {
            self.outside.get(&vertex)
        }
    }
    fn flows(
        &self,
        ports: &[Port],
        point: &impl Fn(i64) -> Point64,
        check: &impl Fn() -> Result<(), Error>,
    ) -> Result<Flows, Error> {
        let mut exits = BTreeMap::new();
        for (index, port) in ports.iter().enumerate() {
            if index % 256 == 0 {
                check()?;
            }
            exits.insert((port.0, port.1), index);
        }
        let mut flows = Flows::default();
        for (index, port) in ports.iter().enumerate() {
            check()?;
            if let Some((path, left)) = self.trace(&exits, index, *port, check)? {
                flows.record(&path, left, point, check)?;
            }
        }
        Ok(flows)
    }

    /// Follows the straight flow entering through `port`. Returns its path and whether it
    /// left the patch other than through its own port, or `None` for a corner hop.
    fn trace(
        &self,
        exits: &BTreeMap<Port, usize>,
        index: usize,
        port: Port,
        check: &impl Fn() -> Result<(), Error>,
    ) -> Result<Option<(Vec<i64>, bool)>, Error> {
        let (mut previous, mut current) = (port.1, port.0);
        let mut path = vec![previous, current];
        let mut visited = BTreeSet::new();
        let mut left = false;
        while let Some(fan) = self.regular(current) {
            if path.len() % 256 == 0 {
                check()?;
            }
            if !visited.insert((previous, current)) {
                break; // A cycle inside the patch: the flow never leaves.
            }
            // Neighbor order matches the former ordered sets. A corner pair excludes
            // precisely the two adjacent directions around the incoming edge.
            let mut choices = fan.neighbors.iter().copied().filter(|&v| {
                v != previous
                    && !fan
                        .corners
                        .iter()
                        .any(|&(a, b)| (a == previous && b == v) || (b == previous && a == v))
            });
            let Some(next) = choices.next() else {
                break;
            };
            if choices.next().is_some() {
                break;
            }
            path.push(next);
            if let Some(&endpoint) = exits.get(&(current, next)) {
                // An outside-only hop at a convex rim corner never entered the fill.
                if path.len() <= 3 {
                    return Ok(None);
                } else if endpoint != index {
                    left = true;
                }
                break;
            }
            if next < 0 {
                left = true;
                break;
            }
            previous = current;
            current = next;
        }
        Ok(Some((path, left)))
    }
}

impl Flows {
    fn record(
        &mut self,
        path: &[i64],
        left: bool,
        point: &impl Fn(i64) -> Point64,
        check: &impl Fn() -> Result<(), Error>,
    ) -> Result<(), Error> {
        self.considered += 1;
        if left {
            self.left += 1;
        }
        let mut bends = Vec::with_capacity(path.len().saturating_sub(2));
        for (i, p) in path.windows(3).enumerate() {
            if i % 256 == 0 {
                check()?;
            }
            bends.push(bend(point(p[0]), point(p[1]), point(p[2])));
        }
        self.turns.extend(bends.iter().copied());
        let winding = bends
            .iter()
            .map(|&b| (1.0 - b).clamp(-1.0, 1.0).acos())
            .sum::<f64>()
            / std::f64::consts::PI;
        self.windings.push(winding);
        let turning = bends.iter().sum::<f64>() / bends.len().max(1) as f64
            + 0.25 * bends.iter().copied().fold(0.0, f64::max)
            + 0.5 * (winding - 0.5).max(0.0);
        self.losses
            .push(if left { turning / (1.0 + turning) } else { 1.0 });
        Ok(())
    }
}

/// A seam move changes cell conditions and turns along existing paths, but leaves
/// the path routing fixed. Reduce contributions in the original face and port order.
pub(crate) struct SeamScore {
    faces: Vec<(f64, f64, f64)>,
    paths: Vec<(Vec<i64>, f64)>,
}

impl SeamScore {
    pub(crate) fn new(ctx: &OutsideContext, g: &Geometry, budget: &Budget) -> Result<Self, Error> {
        let check = || budget.check();
        let adjacency = ctx
            .prepared(&check)?
            .0
            .with_candidate(g.0.len(), &g.1, &check)?;
        let exits = ctx.2.iter().enumerate().map(|(i, &p)| (p, i)).collect();
        let point = |v: i64| {
            if (v as usize) < g.0.len() {
                g.0[v as usize]
            } else {
                ctx.0[&v]
            }
        };
        let mut paths = Vec::new();
        for (i, &port) in ctx.2.iter().enumerate() {
            check()?;
            if let Some((path, left)) = adjacency.trace(&exits, i, port, &check)? {
                let mut flow = Flows::default();
                flow.record(&path, left, &point, &check)?;
                paths.push((if left { path } else { Vec::new() }, flow.losses[0]));
            }
        }
        let mut faces = Vec::with_capacity(g.1.len());
        for face in &g.1 {
            check()?;
            faces.push(crate::explore::face_shape(&g.0, face));
        }
        Ok(Self { faces, paths })
    }

    pub(crate) fn cost(
        &self,
        ctx: &OutsideContext,
        g: &Geometry,
        source: &[Point64],
        budget: &Budget,
    ) -> Result<f64, Error> {
        let mut weighted = 0.;
        let mut areas = 0.;
        let mut worst = 1_f64;
        for (i, (face, &base)) in g.1.iter().zip(&self.faces).enumerate() {
            if i % 256 == 0 {
                budget.check()?;
            }
            let (condition, area, _) = if face.iter().any(|&v| g.0[v] != source[v]) {
                crate::explore::face_shape(&g.0, face)
            } else {
                base
            };
            weighted += condition * area;
            areas += area;
            worst = worst.max(condition);
        }
        let mut total = 0.;
        let mut peak = 0_f64;
        for (path, base) in &self.paths {
            budget.check()?;
            let loss = if path
                .iter()
                .any(|&v| (v as usize) < g.0.len() && g.0[v as usize] != source[v as usize])
            {
                let mut flow = Flows::default();
                flow.record(
                    path,
                    true,
                    &|v| {
                        if (v as usize) < g.0.len() {
                            g.0[v as usize]
                        } else {
                            ctx.0[&v]
                        }
                    },
                    &|| budget.check(),
                )?;
                flow.losses[0]
            } else {
                *base
            };
            total += loss;
            peak = peak.max(loss);
        }
        Ok(layout_cost(
            if areas > 0. { weighted / areas } else { worst },
            worst,
            total / self.paths.len().max(1) as f64 + 0.25 * peak,
        ))
    }
}

/// Log ratio of each candidate face's longest edge to its shortest.
fn length_ratios(
    points: &[Point64],
    polygons: &[Vec<usize>],
    check: &impl Fn() -> Result<(), Error>,
) -> Result<Vec<f64>, Error> {
    let mut ratios = Vec::new();
    for (index, face) in polygons.iter().enumerate() {
        if index % 256 == 0 {
            check()?;
        }
        let lengths: Vec<_> = (0..face.len())
            .map(|i| distance(points[face[i]], points[face[(i + 1) % face.len()]]))
            .collect();
        let largest = lengths.iter().copied().fold(0.0, f64::max);
        let smallest = lengths
            .iter()
            .copied()
            .fold(f64::INFINITY, f64::min)
            .max(1e-15);
        ratios.push((largest / smallest).ln());
    }
    Ok(ratios)
}

pub(crate) fn validate(
    inputs: &[Geometry],
    outside: &BTreeMap<i64, Point64>,
    faces: &[Vec<i64>],
    ports: &[Port],
    check: &(impl Fn() -> Result<(), Error> + Sync),
) -> Result<(), Error> {
    check()?;
    for (index, point) in outside.values().enumerate() {
        if index % 256 == 0 {
            check()?;
        }
        if point.iter().any(|x| !x.is_finite()) {
            return Err(Error::Invalid("Invalid adaptive ranking input"));
        }
    }
    for (points, polygons) in inputs {
        check()?;
        let known = |i: i64| (i >= 0 && (i as usize) < points.len()) || outside.contains_key(&i);
        for (index, point) in points.iter().enumerate() {
            if index % 256 == 0 {
                check()?;
            }
            if point.iter().any(|x| !x.is_finite()) {
                return Err(Error::Invalid("Invalid adaptive ranking input"));
            }
        }
        for (index, face) in polygons.iter().enumerate() {
            if index % 256 == 0 {
                check()?;
            }
            if face.len() < 3 || face.iter().any(|&i| i >= points.len()) {
                return Err(Error::Invalid("Invalid adaptive ranking input"));
            }
        }
        for (index, face) in faces.iter().enumerate() {
            if index % 256 == 0 {
                check()?;
            }
            if face.len() < 3 || face.iter().any(|&i| !known(i)) {
                return Err(Error::Invalid("Invalid adaptive ranking input"));
            }
        }
        for (index, port) in ports.iter().enumerate() {
            if index % 256 == 0 {
                check()?;
            }
            if !known(port.0) || !known(port.1) {
                return Err(Error::Invalid("Invalid adaptive ranking input"));
            }
        }
    }
    check()
}

#[pyfunction]
#[pyo3(signature = (inputs, outside, faces, ports, seconds=None))]
pub fn score_candidates(
    py: Python<'_>,
    inputs: Vec<Geometry>,
    outside: BTreeMap<i64, Point64>,
    faces: Vec<Vec<i64>>,
    ports: Vec<Port>,
    seconds: Option<f64>,
) -> PyResult<Vec<Score>> {
    let budget = ranking_budget(seconds)?;
    py.detach(move || {
        let check = || budget.check();
        validate(&inputs, &outside, &faces, &ports, &check)?;
        let score = |p: &Geometry| evaluate(p, &outside, &faces, &ports, &check);
        if inputs.len() <= 1 {
            // Avoid queueing a lone ranking behind the shared pool's in-flight queue jobs.
            inputs.iter().map(score).collect::<Result<Vec<_>, _>>()
        } else {
            inputs.par_iter().map(score).collect::<Result<Vec<_>, _>>()
        }
    })
    .map_err(ranking_error)
}

pub(crate) type LayoutAssessment = (Score, (f64, f64, f64));

pub(crate) fn layout_cost(mean_cell: f64, worst_cell: f64, path_cost: f64) -> f64 {
    // Shape outweighs bounded flow loss; keep search and completed acceptance aligned.
    2. * mean_cell.max(1.).ln() + 0.5 * worst_cell.max(1.).ln() + path_cost
}

pub(crate) fn unknown_rank(ports: usize) -> LayoutAssessment {
    (
        Score {
            considered: ports,
            exits: 0,
            worst_bend: f64::INFINITY,
            mean_bend: f64::INFINITY,
            mean_winding: f64::INFINITY,
            worst_winding: f64::INFINITY,
            poles: usize::MAX,
            length_quality: f64::INFINITY,
            path_cost: f64::INFINITY,
        },
        (f64::INFINITY, f64::INFINITY, f64::INFINITY),
    )
}

pub(crate) fn rank_input(
    input: &crate::adaptive::Input,
    outside: &OutsideContext,
    check: &(impl Fn() -> Result<(), Error> + Sync),
) -> Result<LayoutAssessment, Error> {
    let geometry = (
        input.1.iter().map(|p| p.map(f64::from)).collect(),
        input.2.clone(),
    );
    outside.rank(&geometry, check)
}

pub(crate) fn rank_polygon_input(
    input: &crate::adaptive::Input,
    working: &crate::adaptive::Input,
    outside: &OutsideContext,
    check: &(impl Fn() -> Result<(), Error> + Sync),
) -> Result<LayoutAssessment, Error> {
    let geometry = (
        input.1.iter().map(|p| p.map(f64::from)).collect(),
        input.2.clone(),
    );
    outside.validate_candidate(&geometry, check)?;
    let working_points: Vec<_> = working.1.iter().map(|p| p.map(f64::from)).collect();
    let [mean, worst, sine] =
        crate::explore::polygon_shape_checked(&working_points, &working.2, check)?;
    Ok((
        evaluate_prepared(
            &geometry,
            &outside.0,
            &outside.1,
            &outside.2,
            Some(&outside.prepared(check)?.0),
            check,
        )?,
        (mean, worst, sine),
    ))
}

/// Shared per-candidate ranking; callers validate owned input before scheduling it.
pub(crate) fn rank_one(
    p: &Geometry,
    outside: &BTreeMap<i64, Point64>,
    faces: &[Vec<i64>],
    ports: &[Port],
    check: &(impl Fn() -> Result<(), Error> + Sync),
) -> Result<LayoutAssessment, Error> {
    rank_prepared(p, outside, faces, ports, None, check)
}
fn rank_prepared(
    p: &Geometry,
    outside: &BTreeMap<i64, Point64>,
    faces: &[Vec<i64>],
    ports: &[Port],
    seed: Option<&AdjacencySeed>,
    check: &(impl Fn() -> Result<(), Error> + Sync),
) -> Result<LayoutAssessment, Error> {
    let mut quads = Vec::with_capacity(p.1.len());
    for (i, f) in p.1.iter().enumerate() {
        if i % 256 == 0 {
            check()?;
        }
        if f.len() != 4 {
            return Err(Error::Invalid("Guided shape ranking requires quads"));
        }
        quads.push([f[0], f[1], f[2], f[3]]);
    }
    let [mean, worst, sine] = crate::explore::shape_checked(&p.0, &quads, &check)?;
    Ok((
        evaluate_prepared(p, outside, faces, ports, seed, check)?,
        (mean, worst, sine),
    ))
}

#[pyfunction]
#[pyo3(signature = (inputs, outside, faces, ports, seconds=None))]
pub fn rank_quad_candidates(
    py: Python<'_>,
    inputs: Vec<Geometry>,
    outside: BTreeMap<i64, Point64>,
    faces: Vec<Vec<i64>>,
    ports: Vec<Port>,
    seconds: Option<f64>,
) -> PyResult<Vec<LayoutAssessment>> {
    let budget = ranking_budget(seconds)?;
    py.detach(move || {
        let check = || budget.check();
        validate(&inputs, &outside, &faces, &ports, &check)?;
        let rank = |p: &Geometry| rank_one(p, &outside, &faces, &ports, &check);
        if inputs.len() <= 1 {
            // Guided search ranks one candidate at a time while queue jobs occupy the pool.
            inputs.iter().map(rank).collect::<Result<Vec<_>, _>>()
        } else {
            inputs.par_iter().map(rank).collect::<Result<Vec<_>, _>>()
        }
    })
    .map_err(ranking_error)
}

#[cfg(test)]
#[path = "../../tests/native_flow.rs"]
mod cache_tests;
