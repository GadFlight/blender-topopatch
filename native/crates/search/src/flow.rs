// SPDX-License-Identifier: CC0-1.0
//! Reference-compatible incoming-flow tracing and geometric ranking, batched across candidates.
//!
//! This is a parity port of `adaptive_topology.evaluate`; keep the walk and the summation
//! order in step with the Python reference.
use crate::budget::Budget;
use crate::candidate_audit::Part;
use crate::errors::Error;
use std::collections::{BTreeMap, BTreeSet};

use crate::Point64;
/// A vertex a flow can pass through: one of the fill's own points, rim first, or one of the
/// surroundings' numbered vertices. `u32` keeps it at eight bytes, because ranking walks
/// millions of them.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum FlowVertex {
    Outside(u32),
    Inside(u32),
}
impl FlowVertex {
    pub fn outside(number: usize) -> Self {
        Self::Outside(number as u32)
    }
    pub fn inside(row: usize) -> Self {
        Self::Inside(row as u32)
    }
    /// Its position: a fill point or a surrounding one, which must exist.
    fn point(self, fill: &[Point64], outside: &BTreeMap<u32, Point64>) -> Point64 {
        match self {
            Self::Inside(row) => fill[row as usize],
            Self::Outside(number) => outside[&number],
        }
    }
    /// Whether the fill has the point, or the surroundings the numbered vertex.
    fn known(self, fill: usize, outside: &BTreeMap<u32, Point64>) -> bool {
        match self {
            Self::Inside(row) => (row as usize) < fill,
            Self::Outside(number) => outside.contains_key(&number),
        }
    }
}
/// A rim-to-exterior edge where flow enters: its rim vertex and the exterior vertex it
/// reaches (`adaptive_topology.Port`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub struct Port {
    pub vertex: FlowVertex,
    pub neighbor: FlowVertex,
}
/// The faces just outside the fill with their numbered vertices' positions, and the ports,
/// rim-to-exterior edges, where flow enters.
#[derive(Clone, Debug, Default)]
pub struct OutsideInput {
    pub outside: BTreeMap<u32, Point64>,
    pub faces: Vec<Vec<FlowVertex>>,
    pub ports: Vec<Port>,
    /// The port by which the flow leaving through each port comes back to the fill, in port
    /// order (`flow_returns`). Empty when unknown.
    pub returns: Vec<Option<usize>>,
}

/// The exterior's adjacency, and how many fill points a candidate needs to reach it.
pub struct Prepared {
    seed: AdjacencySeed,
    required: usize,
}
/// Immutable exterior facts shared by every candidate in a retained search.
pub struct OutsideContext {
    input: OutsideInput,
    pub prepared: std::sync::OnceLock<Prepared>,
    ranked: crate::known::Known<Ranked, Score>,
}
/// A layout ranked with the scoring weights in these bits, which the user can change.
#[derive(PartialEq, Eq, Hash)]
struct Ranked {
    geometry: crate::known::Geometry,
    weights: Vec<u64>,
}
/// A candidate in double precision, as the flow walk ranks it.
#[derive(Clone, Debug, PartialEq)]
pub struct Geometry {
    pub points: Vec<Point64>,
    pub faces: Vec<Vec<usize>>,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Score {
    pub considered: usize,
    pub exits: usize,
    /// `fill_score::Routing::helical`.
    pub helical: usize,
    pub poles: usize,
    pub path_cost: f64,
    pub cells: crate::fill_score::Cells,
}

#[derive(Clone, Default)]
pub struct Fan {
    pub corners: [Option<(FlowVertex, FlowVertex)>; 4],
    pub count: usize,
    pub nonquad: bool,
}

/// Per-port flow statistics accumulated in port order.
#[derive(Default)]
struct Flows {
    considered: usize,
    left: usize,
    losses: Vec<f64>,
    /// The port each port's flow leaves by.
    through: Vec<Option<usize>>,
}

#[derive(Clone, Default)]
pub struct AdjacencySeed {
    fans: BTreeMap<FlowVertex, Fan>,
}

impl std::ops::Deref for OutsideContext {
    type Target = OutsideInput;
    fn deref(&self) -> &Self::Target {
        &self.input
    }
}
impl OutsideContext {
    pub fn new(input: OutsideInput) -> Self {
        Self {
            input,
            prepared: std::sync::OnceLock::new(),
            ranked: Default::default(),
        }
    }
    fn prepared(&self, check: &dyn Fn() -> Result<(), Error>) -> Result<&Prepared, Error> {
        check()?;
        if let Some(value) = self.prepared.get() {
            return Ok(value);
        }
        let OutsideInput {
            outside,
            faces,
            ports,
            returns,
        } = &self.input;
        for point in outside.values() {
            check()?;
            if point.iter().any(|v| !v.is_finite()) {
                return Err(Error::Invalid("Invalid adaptive ranking input"));
            }
        }
        let mut required = 0;
        let mut vertex = |v: FlowVertex| -> Result<(), Error> {
            match v {
                FlowVertex::Inside(row) => required = required.max(row as usize + 1),
                FlowVertex::Outside(_) if v.known(0, outside) => (),
                FlowVertex::Outside(_) => {
                    return Err(Error::Invalid("Invalid adaptive ranking input"));
                }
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
        for &Port {
            vertex: a,
            neighbor: b,
        } in ports
        {
            check()?;
            vertex(a)?;
            vertex(b)?;
        }
        if !(returns.is_empty() || returns.len() == ports.len())
            || returns.iter().flatten().any(|&port| port >= ports.len())
        {
            return Err(Error::Invalid("Invalid adaptive ranking input"));
        }
        let seed = AdjacencySeed::new(faces, check)?;
        // A cancelled attempt is never cached. Concurrent first users may prepare the same
        // immutable exterior; only a completed result is published to subsequent calls.
        let _ = self.prepared.set(Prepared { seed, required });
        Ok(self.prepared.get().unwrap())
    }
    pub fn validate_candidate(
        &self,
        geometry: &Geometry,
        check: &dyn Fn() -> Result<(), Error>,
    ) -> Result<(), Error> {
        let required = self.prepared(check)?.required;
        if geometry.points.len() < required {
            return Err(Error::Invalid("Invalid adaptive ranking input"));
        }
        for (i, p) in geometry.points.iter().enumerate() {
            if i % 256 == 0 {
                check()?;
            }
            if p.iter().any(|v| !v.is_finite()) {
                return Err(Error::Invalid("Invalid adaptive ranking input"));
            }
        }
        for (i, f) in geometry.faces.iter().enumerate() {
            if i % 256 == 0 {
                check()?;
            }
            if f.len() < 3 || f.iter().any(|&v| v >= geometry.points.len()) {
                return Err(Error::Invalid("Invalid adaptive ranking input"));
            }
        }
        check()
    }
    pub fn rank(
        &self,
        geometry: &Geometry,
        check: &(dyn Fn() -> Result<(), Error> + Sync),
    ) -> Result<Score, Error> {
        self.validate_candidate(geometry, check)?;
        evaluate_prepared(
            geometry,
            &self.input,
            Some(&self.prepared(check)?.seed),
            check,
        )
    }
    /// [`Self::rank`] for a layout in single precision, walked once for equal layouts.
    pub fn rank_layout(
        &self,
        layout: &std::sync::Arc<crate::adaptive::Input>,
        check: &(dyn Fn() -> Result<(), Error> + Sync),
    ) -> Result<Score, Error> {
        let key = Ranked {
            geometry: crate::known::Geometry(layout.clone()),
            weights: crate::fill_score::weights().bits(),
        };
        self.ranked.result(key, layout.faces.len(), || {
            let geometry = Geometry {
                points: layout.points.iter().map(|p| p.map(f64::from)).collect(),
                faces: layout.faces.clone(),
            };
            self.rank(&geometry, check)
        })
    }
}

impl Score {
    /// The part of the fill's cost that its layout and face shapes decide. `free` triangles
    /// cost nothing (`fill_score::free_triangles`).
    pub fn cost(&self, free: usize) -> f64 {
        crate::fill_score::cost(
            self.path_cost,
            crate::fill_score::Routing {
                considered: self.considered,
                exits: self.exits,
                helical: self.helical,
                poles: self.poles,
            },
            self.cells.cost,
        ) + crate::fill_score::triangle_cost(self.cells.triangles, free)
    }
}

/// Candidate-audit scores built from a flow measurement.
pub trait FlowTerms: Sized {
    /// These terms followed by `flow`'s path, exit, pole and cell terms.
    fn flow(self, flow: &Score) -> Self;
}

impl FlowTerms for crate::candidate_audit::Score {
    fn flow(self, flow: &Score) -> Self {
        self.extend([
            Part::new("path", flow.path_cost),
            Part::new("considered", flow.considered as f64),
            Part::new("exits", flow.exits as f64),
            Part::new("helical", flow.helical as f64),
            Part::new("poles", flow.poles as f64),
            Part::new("cells", flow.cells.cost),
            Part::new("triangles", flow.cells.triangles as f64),
        ])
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

pub fn evaluate(
    input: &Geometry,
    outside: &OutsideInput,
    check: &(dyn Fn() -> Result<(), Error> + Sync),
) -> Result<Score, Error> {
    evaluate_prepared(input, outside, None, check)
}
fn evaluate_prepared(
    input: &Geometry,
    OutsideInput {
        outside,
        faces,
        ports,
        returns,
    }: &OutsideInput,
    seed: Option<&AdjacencySeed>,
    check: &(dyn Fn() -> Result<(), Error> + Sync),
) -> Result<Score, Error> {
    check()?;
    let Geometry {
        points,
        faces: polygons,
    } = input;
    // Candidate rows already own these coordinates; avoid copying them into a tree.
    let point = |vertex: FlowVertex| vertex.point(points, outside);
    let adjacency = match seed {
        Some(seed) => seed.with_candidate(points.len(), polygons, check)?,
        None => AdjacencySeed::new(faces, check)?.with_candidate(points.len(), polygons, check)?,
    };
    let flows = adjacency.flows(ports, &point, check)?;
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
        losses,
        through,
    } = flows;
    Ok(Score {
        helical: helical(ports, &through, returns),
        cells: crate::fill_score::cells(points, polygons, check)?,
        considered,
        exits: left_count,
        poles,
        path_cost: losses.iter().sum::<f64>() / losses.len().max(1) as f64
            + 0.25 * losses.iter().copied().fold(0.0, f64::max),
    })
}

/// Vertex adjacency over the outside faces and the candidate's own faces.
pub struct Adjacency {
    /// Only a four-quad fan can continue a flow; every other vertex is a terminus.
    regular: Vec<Option<RegularFan>>,
    outside: BTreeMap<u32, RegularFan>,
}
pub struct RegularFan {
    pub neighbors: [FlowVertex; 4],
    corners: [(FlowVertex, FlowVertex); 4],
}
impl Fan {
    fn add(&mut self, previous: FlowVertex, next: FlowVertex, quad: bool) {
        if self.count < 4 {
            self.corners[self.count] = Some((previous, next));
        }
        self.count += 1;
        self.nonquad |= !quad;
    }
    pub fn regular(self) -> Option<RegularFan> {
        if self.count != 4 || self.nonquad {
            return None;
        }
        let [Some(a), Some(b), Some(c), Some(d)] = self.corners else {
            return None;
        };
        let mut ordered = [a.0, a.1, b.0, b.1, c.0, c.1, d.0, d.1];
        ordered.sort_unstable();
        let mut neighbors = [ordered[0]; 4];
        let mut count = 1;
        for pair in ordered.windows(2) {
            if pair[0] != pair[1] {
                if count == 4 {
                    return None;
                }
                neighbors[count] = pair[1];
                count += 1;
            }
        }
        (count == 4).then_some(RegularFan {
            neighbors,
            corners: [a, b, c, d],
        })
    }
}

impl AdjacencySeed {
    fn add(
        &mut self,
        face: &[FlowVertex],
        check: &dyn Fn() -> Result<(), Error>,
    ) -> Result<(), Error> {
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
    pub fn new(
        faces: &[Vec<FlowVertex>],
        check: &dyn Fn() -> Result<(), Error>,
    ) -> Result<Self, Error> {
        let mut seed = Self::default();
        for face in faces {
            seed.add(face, check)?;
        }
        Ok(seed)
    }
    pub fn with_candidate(
        &self,
        count: usize,
        polygons: &[Vec<usize>],
        check: &dyn Fn() -> Result<(), Error>,
    ) -> Result<Adjacency, Error> {
        check()?;
        let mut fans = vec![Fan::default(); count];
        let mut outside = BTreeMap::new();
        for (index, (&v, fan)) in self.fans.iter().enumerate() {
            if index % 256 == 0 {
                check()?;
            }
            match v {
                FlowVertex::Inside(row) => fans[row as usize] = fan.clone(),
                FlowVertex::Outside(number) => {
                    if let Some(regular) = fan.clone().regular() {
                        outside.insert(number, regular);
                    }
                }
            }
        }
        for face in polygons {
            check()?;
            for (i, &v) in face.iter().enumerate() {
                if i % 256 == 0 {
                    check()?;
                }
                fans[v].add(
                    FlowVertex::inside(face[(i + face.len() - 1) % face.len()]),
                    FlowVertex::inside(face[(i + 1) % face.len()]),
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
    pub fn regular(&self, vertex: FlowVertex) -> Option<&RegularFan> {
        match vertex {
            FlowVertex::Inside(row) => self.regular[row as usize].as_ref(),
            FlowVertex::Outside(number) => self.outside.get(&number),
        }
    }
    fn flows(
        &self,
        ports: &[Port],
        point: &dyn Fn(FlowVertex) -> Point64,
        check: &dyn Fn() -> Result<(), Error>,
    ) -> Result<Flows, Error> {
        let mut exits = BTreeMap::new();
        for (index, port) in ports.iter().enumerate() {
            if index % 256 == 0 {
                check()?;
            }
            exits.insert(*port, index);
        }
        let mut flows = Flows::default();
        for (index, port) in ports.iter().enumerate() {
            check()?;
            let traced = self.trace(&exits, index, *port, check)?;
            flows.through.push(traced.as_ref().and_then(|t| t.exit));
            if let Some(Traced { path, left, .. }) = traced {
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
        check: &dyn Fn() -> Result<(), Error>,
    ) -> Result<Option<Traced>, Error> {
        let (mut previous, mut current) = (port.neighbor, port.vertex);
        let mut path = vec![previous, current];
        let mut visited = BTreeSet::new();
        let mut left = false;
        let mut exit_port = None;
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
            let exit = Port {
                vertex: current,
                neighbor: next,
            };
            if let Some(&endpoint) = exits.get(&exit) {
                // An outside-only hop at a convex rim corner never entered the fill.
                if path.len() <= 3 {
                    return Ok(None);
                } else if endpoint != index {
                    left = true;
                    exit_port = Some(endpoint);
                }
                break;
            }
            if matches!(next, FlowVertex::Outside(_)) {
                left = true;
                break;
            }
            previous = current;
            current = next;
        }
        Ok(Some(Traced {
            path,
            left,
            exit: exit_port,
        }))
    }
}

/// A traced flow, whether it left the patch other than through its own port, and by which port.
struct Traced {
    path: Vec<FlowVertex>,
    left: bool,
    exit: Option<usize>,
}

/// How many flows wind around the mesh like a screw thread: they leave the patch, come back
/// through another port and run beside themselves in the same direction. `through` names the
/// port each port's flow leaves by, and `returns` the port it then comes back by.
///
/// Which way two passes run follows from the order of their ends around the border. Passes that
/// cross, such as those of a loop over two sides of a box, and passes in opposite directions,
/// such as those over the end of a limb, are no thread.
///
/// A flow through a corner of the patch, which has two ports, can be stopped but not closed. A
/// patch too short to close any flow counts none, since stopping them all would only add poles.
fn helical(ports: &[Port], through: &[Option<usize>], returns: &[Option<usize>]) -> usize {
    let at = |port: usize| match ports[port].vertex {
        FlowVertex::Inside(row) => Some(row as usize),
        FlowVertex::Outside(_) => None,
    };
    let length = 1 + (0..ports.len()).filter_map(at).max().unwrap_or(0);
    let mut leaving = vec![0usize; length];
    for row in (0..ports.len()).filter_map(at) {
        leaving[row] += 1;
    }
    let inner = |port: usize| at(port).is_some_and(|row| leaving[row] == 1);
    let closable = |(port, back): (usize, &Option<usize>)| {
        back.is_some_and(|back| back != port && inner(port) && inner(back))
    };
    if !returns.iter().enumerate().any(closable) {
        return 0;
    }
    (0..returns.len())
        .filter(|&enter| {
            let beside = || {
                let leave = through[enter]?;
                let again = returns[leave].filter(|&port| port != enter)?;
                let last = through[again]?;
                let start = at(enter)?;
                let [leave, again, last] = [at(leave)?, at(again)?, at(last)?]
                    .map(|place| (place + length - start) % length);
                Some(
                    again != 0
                        && last != leave
                        && if again < leave {
                            again < last && last < leave
                        } else {
                            leave < last && last < again
                        },
                )
            };
            beside().unwrap_or(false)
        })
        .count()
}

impl Flows {
    fn record(
        &mut self,
        path: &[FlowVertex],
        left: bool,
        point: &dyn Fn(FlowVertex) -> Point64,
        check: &dyn Fn() -> Result<(), Error>,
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
        let winding = bends
            .iter()
            .map(|&b| (1.0 - b).clamp(-1.0, 1.0).acos())
            .sum::<f64>()
            / std::f64::consts::PI;
        let turning = bends.iter().sum::<f64>() / bends.len().max(1) as f64
            + 0.25 * bends.iter().copied().fold(0.0, f64::max)
            + 0.5 * (winding - 0.5).max(0.0);
        self.losses
            .push(if left { turning / (1.0 + turning) } else { 1.0 });
        Ok(())
    }
}

/// What a fill with moved seam vertices measures (`fill_score::Measures`).
pub struct MovedQuality {
    pub cost: f64,
    pub spread: f64,
}

/// A seam move changes cell conditions and turns along existing paths, but leaves
/// the path routing fixed. Reduce contributions in the original face and port order.
pub struct SeamScore {
    faces: Vec<crate::fill_score::CellCost>,
    neighbors: Vec<[usize; 2]>,
    topology: f64,
    paths: Vec<SeamPath>,
}

/// A port's traced path (empty unless the flow left the patch) and its original loss.
struct SeamPath {
    path: Vec<FlowVertex>,
    loss: f64,
}

impl SeamScore {
    pub fn new(
        ctx: &OutsideContext,
        g: &Geometry,
        free: usize,
        budget: &Budget,
    ) -> Result<Self, Error> {
        let check = || budget.check();
        let adjacency =
            ctx.prepared(&check)?
                .seed
                .with_candidate(g.points.len(), &g.faces, &check)?;
        let ends = ctx.ports.iter().enumerate().map(|(i, &p)| (p, i)).collect();
        let point = |v: FlowVertex| v.point(&g.points, &ctx.outside);
        let mut paths = Vec::new();
        let mut through = Vec::with_capacity(ctx.ports.len());
        for (i, &port) in ctx.ports.iter().enumerate() {
            check()?;
            let traced = adjacency.trace(&ends, i, port, &check)?;
            through.push(traced.as_ref().and_then(|t| t.exit));
            if let Some(Traced { path, left, .. }) = traced {
                let mut flow = Flows::default();
                flow.record(&path, left, &point, &check)?;
                paths.push(SeamPath {
                    path: if left { path } else { Vec::new() },
                    loss: flow.losses[0],
                });
            }
        }
        let weights = crate::fill_score::weights();
        let mut faces = Vec::with_capacity(g.faces.len());
        for face in &g.faces {
            check()?;
            faces.push(crate::fill_score::cell(&weights, &g.points, face));
        }
        let poles = adjacency.regular.iter().filter(|v| v.is_none()).count();
        let exits = paths.iter().filter(|p| !p.path.is_empty()).count();
        let routing = crate::fill_score::Routing {
            considered: paths.len(),
            exits,
            helical: helical(&ctx.ports, &through, &ctx.returns),
            poles,
        };
        let topology = crate::fill_score::cost(0., routing, 0.)
            + crate::fill_score::triangle_cost(
                g.faces.iter().filter(|f| f.len() == 3).count(),
                free,
            );
        Ok(Self {
            neighbors: crate::fill_score::neighbors(&g.faces),
            faces,
            paths,
            topology,
        })
    }

    pub fn cost(
        &self,
        ctx: &OutsideContext,
        g: &Geometry,
        source: &[Point64],
        budget: &Budget,
    ) -> Result<MovedQuality, Error> {
        let weights = crate::fill_score::weights();
        let mut values = Vec::with_capacity(self.faces.len());
        for (i, (face, &base)) in g.faces.iter().zip(&self.faces).enumerate() {
            if i % 256 == 0 {
                budget.check()?;
            }
            values.push(if face.iter().any(|&v| g.points[v] != source[v]) {
                crate::fill_score::cell(&weights, &g.points, face)
            } else {
                base
            });
        }
        let mut total = 0.;
        let mut peak = 0_f64;
        for SeamPath { path, loss: base } in &self.paths {
            budget.check()?;
            let loss = if path.iter().any(|&v| match v {
                FlowVertex::Inside(row) => g.points[row as usize] != source[row as usize],
                FlowVertex::Outside(_) => false,
            }) {
                let mut flow = Flows::default();
                flow.record(path, true, &|v| v.point(&g.points, &ctx.outside), &|| {
                    budget.check()
                })?;
                flow.losses[0]
            } else {
                *base
            };
            total += loss;
            peak = peak.max(loss);
        }
        let cells = crate::fill_score::distribution(&weights, &values, &self.neighbors);
        Ok(MovedQuality {
            cost: self.topology
                + weights.bends * (total / self.paths.len().max(1) as f64 + 0.25 * peak)
                + cells.cost,
            spread: cells.spread,
        })
    }
}

pub fn validate(
    inputs: &[Geometry],
    outside: &BTreeMap<u32, Point64>,
    faces: &[Vec<FlowVertex>],
    ports: &[Port],
    check: &(dyn Fn() -> Result<(), Error> + Sync),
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
    for Geometry {
        points,
        faces: polygons,
    } in inputs
    {
        check()?;
        let known = |v: FlowVertex| v.known(points.len(), outside);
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
            if !known(port.vertex) || !known(port.neighbor) {
                return Err(Error::Invalid("Invalid adaptive ranking input"));
            }
        }
    }
    check()
}
