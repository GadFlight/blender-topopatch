// SPDX-License-Identifier: CC0-1.0
//! Shared row counts and crossing directions for adjacent material domains.
use crate::{
    Point64,
    budget::Budget,
    errors::Error,
    material_crossings::{self, Layout},
    material_domains::{domain_loops, edges},
    seam_crossings::{stations, unit},
    vector::{distance, dot, edge, sub},
};
use std::collections::{BTreeMap, BTreeSet};

/// One shared material curve to resample: its vertices, the stations it takes, and
/// whether it is a closed loop.
pub struct PlannedPath {
    pub vertices: Vec<usize>,
    pub stations: usize,
    pub closed: bool,
}

pub struct Plan {
    pub paths: Vec<PlannedPath>,
    pub coordinated: bool,
    /// Nested regions whose two borders still get different counts.
    pub mismatches: usize,
    pub width: f64,
    pub island: bool,
}

#[derive(Clone, Copy)]
enum Side {
    Fixed(usize),
    Interface(usize),
}

/// The two borders of a material region that surrounds another.
struct NestedRegion {
    outer: Side,
    inner: Side,
}

impl NestedRegion {
    /// Whether both borders get the same number of vertices when each curve takes `counts`.
    fn matches(&self, counts: &[usize]) -> bool {
        let size = |side| match side {
            Side::Fixed(n) => n,
            Side::Interface(i) => counts[i],
        };
        matches!((self.outer, self.inner), (Side::Fixed(_), Side::Fixed(_)))
            || size(self.outer) == size(self.inner)
    }
}

/// Assembly renumbers vertices but retains the working mesh's f32 border coordinates.
#[derive(Default)]
pub struct Crossings(BTreeMap<[u32; 3], Point64>);

/// Split a domain loop at interface endpoints and corners of the fixed rim.
/// A bend of 45 degrees is halfway between a straight run and a right angle.
fn sides(
    ring: &[usize],
    points: &[Point64],
    owners: &BTreeMap<(usize, usize), usize>,
) -> Vec<Side> {
    let n = ring.len();
    let mut cuts = Vec::new();
    for i in 0..n {
        let (a, b, c) = (ring[(i + n - 1) % n], ring[i], ring[(i + 1) % n]);
        let before = owners.get(&edge(a, b));
        let after = owners.get(&edge(b, c));
        if before != after
            || after.is_none()
                && dot(
                    unit(sub(points[b], points[a])),
                    unit(sub(points[c], points[b])),
                ) < std::f64::consts::FRAC_1_SQRT_2
        {
            cuts.push(i);
        }
    }
    if cuts.is_empty() {
        cuts.push(0);
    }
    cuts.push(cuts[0] + n);
    cuts.windows(2)
        .map(|w| {
            let i = w[0];
            owners
                .get(&edge(ring[i], ring[(i + 1) % n]))
                .map_or(Side::Fixed(w[1] - i), |&k| Side::Interface(k))
        })
        .collect()
}

/// Which curve each edge of a domain loop runs along, when it is the same one throughout.
fn whole(ring: &[usize], owners: &BTreeMap<(usize, usize), usize>) -> Option<Side> {
    let mut ids = edges(ring).map(|(u, v)| owners.get(&edge(u, v)).copied());
    let first = ids.next()?;
    ids.all(|x| x == first)
        .then(|| first.map_or(Side::Fixed(ring.len()), Side::Interface))
}

/// How many nested material regions have different vertex counts on their two borders. A
/// region between two fixed rims is left out: no fill can change either count. The Inset
/// modes carry every ring's vertices from border to border, so they admit only a fill with
/// no more of these than the best plan leaves (`material_flow.mismatches` in Python).
pub fn mismatches(layout: &Layout, rim: usize, budget: &Budget) -> Result<usize, Error> {
    let Some(material_crossings::Arcs { paths, .. }) = material_crossings::trace(
        &layout.points,
        &layout.faces,
        &layout.labels,
        rim,
        false,
        budget,
    )?
    else {
        return Ok(0);
    };
    let mut owners = BTreeMap::new();
    for (i, path) in paths.values().enumerate() {
        for w in path.windows(2) {
            owners.insert(edge(w[0], w[1]), i);
        }
    }
    let regions = domain_loops(&layout.faces, &layout.labels, budget)?;
    Ok(regions
        .iter()
        .filter(|region| {
            let [a, b] = region.loops.as_slice() else {
                return false;
            };
            a.len() != b.len()
                && matches!(
                    (whole(a, &owners), whole(b, &owners)),
                    (Some(Side::Interface(_)), Some(_)) | (Some(_), Some(Side::Interface(_)))
                )
        })
        .count())
}

/// The fewest mismatches any coordinated plan leaves. Only a chain of regions between two
/// fixed rims of different counts leaves one.
pub fn unavoidable(plans: &[Plan]) -> usize {
    plans
        .iter()
        .filter(|plan| plan.coordinated)
        .map(|plan| plan.mismatches)
        .min()
        .unwrap_or(0)
}

/// A band carries every row from one loop to the other. On a four-sided
/// disk the same constraint applies to each opposite pair independently.
/// A branch separates count constraints but keeps shared endpoints fixed.
pub fn plans(
    source: &Layout,
    rim: usize,
    width: f64,
    spacing: bool,
    budget: &Budget,
) -> Result<Vec<Plan>, Error> {
    let Layout {
        points,
        faces,
        labels,
    } = source;
    let Some(material_crossings::Arcs { paths: arcs, .. }) =
        material_crossings::trace(points, faces, labels, rim, false, budget)?
    else {
        return Ok(vec![]);
    };
    if arcs.is_empty() || !width.is_finite() || width <= 0. {
        return Ok(vec![]);
    }
    let closed: Vec<_> = arcs.keys().map(|key| key.closed()).collect();
    let paths: Vec<_> = arcs.into_values().collect();
    let mut owners = BTreeMap::new();
    let mut ideal = Vec::new();
    for (i, path) in paths.iter().enumerate() {
        let mut length = 0.;
        for w in path.windows(2) {
            budget.check()?;
            owners.insert(edge(w[0], w[1]), i);
            length += distance(points[w[0]], points[w[1]]);
        }
        ideal.push(length / width);
    }
    let mut links = vec![Vec::new(); paths.len()];
    let mut fixed = vec![Vec::new(); paths.len()];
    let mut couple = |a, b| match (a, b) {
        (Side::Interface(i), Side::Interface(j)) => {
            links[i].push(j);
            links[j].push(i);
        }
        (Side::Fixed(n), Side::Interface(i)) | (Side::Interface(i), Side::Fixed(n)) => {
            fixed[i].push(n)
        }
        _ => (),
    };
    let mut island = false;
    let mut nested = Vec::new();
    for crate::material_domains::DomainLoops { loops, .. } in domain_loops(faces, labels, budget)? {
        budget.check()?;
        match loops.as_slice() {
            [a, b] => {
                if let (Some(x), Some(y)) = (whole(a, &owners), whole(b, &owners)) {
                    nested.push(NestedRegion { outer: x, inner: y });
                    couple(x, y)
                }
            }
            [ring] => {
                island |= ring.iter().all(|&v| v >= rim);
                if let [a, b, c, d] = sides(ring, points, &owners).as_slice() {
                    couple(*a, *c);
                    couple(*b, *d)
                }
            }
            _ => (),
        }
    }
    let mut seen = vec![false; paths.len()];
    let mut low = vec![0; paths.len()];
    let mut high = low.clone();
    for start in 0..paths.len() {
        if seen[start] {
            continue;
        }
        let mut group = vec![start];
        seen[start] = true;
        let mut anchors = BTreeSet::new();
        let mut pos = 0;
        while pos < group.len() {
            budget.check()?;
            let i = group[pos];
            pos += 1;
            anchors.extend(fixed[i].iter().copied());
            for &j in &links[i] {
                if !seen[j] {
                    group.push(j);
                    seen[j] = true;
                }
            }
        }
        let mean = group.iter().map(|&i| ideal[i]).sum::<f64>() / group.len() as f64;
        let closed = closed[start];
        let mut n = (mean.round() as usize).clamp(if closed { 4 } else { 1 }, 65537);
        if closed {
            n += n % 2;
        }
        for &i in &group {
            low[i] = anchors.first().copied().unwrap_or(n);
            high[i] = anchors.last().copied().unwrap_or(n);
        }
    }
    let mut choices = vec![low];
    if high != choices[0] {
        choices.push(high)
    }
    let mut plans: Vec<_> = choices
        .into_iter()
        .map(|counts| Plan {
            mismatches: nested
                .iter()
                .filter(|region| !region.matches(&counts))
                .count(),
            paths: paths
                .iter()
                .cloned()
                .zip(counts)
                .enumerate()
                .map(|(i, (vertices, stations))| PlannedPath {
                    vertices,
                    stations,
                    closed: closed[i],
                })
                .collect(),
            coordinated: true,
            width,
            island,
        })
        .collect();
    if spacing && closed.contains(&true) {
        for share in [1., 1.2, 0.85] {
            let paths = paths
                .iter()
                .enumerate()
                .filter(|(i, _)| closed[*i])
                .map(|(i, p)| PlannedPath {
                    vertices: p.clone(),
                    stations: (ideal[i] / share).round() as usize,
                    closed: true,
                })
                .collect();
            plans.push(Plan {
                paths,
                coordinated: false,
                mismatches: 0,
                width,
                island,
            });
        }
    }
    Ok(plans)
}

fn key(p: Point64) -> [u32; 3] {
    p.map(|x| (x as f32).to_bits())
}

impl Crossings {
    pub fn schedule(&mut self, path: &[usize], points: &[Point64]) {
        let mut stations = path.to_vec();
        if path.first() == path.last() {
            stations.insert(0, path[path.len() - 2]);
        }
        for triple in stations.windows(3) {
            let [a, b, c] = [triple[0], triple[1], triple[2]];
            self.0
                .entry(key(points[b]))
                .and_modify(|t| *t = [0.; 3])
                .or_insert_with(|| unit(sub(points[c], points[a])));
        }
    }
}

/// The moves asked of one vertex: their sum and how many there are.
#[derive(Default)]
struct Shift {
    delta: Point64,
    count: usize,
}

/// A neighbor to move toward, and how far it lies in the wanted direction.
struct Toward {
    span: f64,
    vertex: usize,
}

/// A regular station expects a perpendicular crossing on each side, measured
/// in that side's tangent plane. Opposite signed skews cancel across a crease.
/// Move only generated neighbors, along their own row edges, never the seam.
pub fn align(
    crossings: &Crossings,
    layout: &Layout,
    rim: usize,
    budget: &Budget,
) -> Result<Option<Layout>, Error> {
    let Layout {
        points,
        faces,
        labels,
    } = layout;
    let stations = stations(points.len(), faces, labels, rim, budget)?;
    let mut shifts = BTreeMap::<usize, Shift>::new();
    for station in &stations.regular {
        budget.check()?;
        let v = station.vertex;
        let Some(&t) = crossings.0.get(&key(points[v])) else {
            continue;
        };
        let mismatch = station.skew(points, t) * 0.5;
        if mismatch.abs() < 1e-6 {
            continue;
        }
        for u in station.across {
            if u < rim || stations.shared[u] {
                continue;
            }
            let Some(Toward { span, vertex: w }) = stations.incident[u]
                .iter()
                .copied()
                .filter(|&w| w != v)
                .map(|w| Toward {
                    span: -mismatch.signum() * dot(t, sub(points[w], points[u])),
                    vertex: w,
                })
                .max_by(|a, b| a.span.total_cmp(&b.span))
            else {
                continue;
            };
            if span <= 1e-12 {
                continue;
            }
            let step = (mismatch.abs() * distance(points[u], points[v]) / span).min(0.35);
            let shift = shifts.entry(u).or_default();
            for (k, value) in shift.delta.iter_mut().enumerate() {
                *value += step * (points[w][k] - points[u][k]);
            }
            shift.count += 1;
        }
    }
    if shifts.is_empty() {
        return Ok(None);
    }
    let mut adjusted = layout.clone();
    for (u, Shift { delta, count }) in shifts {
        adjusted.points[u] = std::array::from_fn(|k| points[u][k] + delta[k] / count as f64);
    }
    Ok(Some(adjusted))
}
