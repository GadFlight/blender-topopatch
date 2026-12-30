// SPDX-License-Identifier: CC0-1.0
//! Transfer independently spaced transverse rows through contours on the measured surface.
use super::{
    Budget, DiskInput, Error, Expanded, Point, RowSource, SlottedLayout, TriangleDistance, area,
    cap, covers, cross, dot, fit_rows, inset, layout_gap, length, mix, perimeter, sub, verified,
};
use crate::fill_options::Loops;
use crate::row_mesh;
use rayon::prelude::*;
use std::collections::BTreeMap;
use std::collections::BTreeSet;
use std::collections::HashMap;

use crate::vector::PolygonMesh;

type Edge = (usize, usize);

/// Where a contour walk starts: the lowest crossed edge by its endpoint coordinate bits,
/// then by the edge. The derived order compares the fields in declaration order.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
struct WalkStart {
    low: [u32; 3],
    high: [u32; 3],
    edge: Edge,
}

/// An inset requested of the transverse rows: a grid core rather than a fan, and the
/// concentric loop count when one is fixed.
#[derive(Clone, Copy)]
pub struct RowInset {
    pub grid: bool,
    pub loops: Loops,
}

/// A transverse-row fill and its number of rows.
pub struct RowFill {
    pub fill: SlottedLayout,
    pub rows: usize,
}

pub struct SectionTriangle {
    pub ids: [usize; 3],
    pub points: [Point; 3],
    pub heights: [f64; 3],
    pub low: f64,
    pub high: f64,
}

/// The corrections pulling one vertex toward the source: their sum, later their mean,
/// and how many there were.
#[derive(Clone, Copy, Default)]
struct Pull {
    delta: Point,
    count: usize,
}

/// Face counts of a transverse layout with a given station count: the rows, the core cap
/// and the reducing collar.
#[derive(Clone, Copy)]
struct Counts {
    rows: usize,
    core: usize,
    collar: usize,
}

/// One transverse layout to try: its station count, row count and rim phase.
#[derive(Clone, Copy, PartialEq)]
struct Choice {
    width: usize,
    rows: usize,
    phase: usize,
}

/// A transverse alternative in search order; the derived order compares the count error,
/// then the change of station count, phase, station count and row count.
#[derive(PartialEq, PartialOrd)]
struct Alternative {
    count_error: f64,
    width_change: usize,
    phase: usize,
    width: usize,
    rows: usize,
}

pub fn section(tris: &[SectionTriangle], level: f64) -> Option<Vec<Point>> {
    let mut links = HashMap::<Edge, Vec<Edge>>::new();
    let mut coords = HashMap::new();
    let mut first = None;
    for tri in tris.iter().filter(|t| t.low < level && t.high >= level) {
        let mut ends = Vec::with_capacity(2);
        for i in 0..3 {
            let j = (i + 1) % 3;
            let [a, b] = [tri.heights[i], tri.heights[j]];
            if (a < level) == (b < level) {
                continue;
            }
            let p = tri.points[i];
            let q = tri.points[j];
            let [u, v] = [p, q].map(|s| s.map(f32::to_bits));
            // Coordinates order the walk. Only shared mesh edges connect it.
            let (a_id, b_id) = (tri.ids[i], tri.ids[j]);
            let key = (a_id.min(b_id), a_id.max(b_id));
            let rank = WalkStart {
                low: u.min(v),
                high: u.max(v),
                edge: key,
            };
            first = Some(first.map_or(rank, |old| std::cmp::min(old, rank)));
            coords
                .entry(key)
                .or_insert_with(|| mix(p, q, (level - a) / (b - a)));
            ends.push(key);
        }
        let [a, b] = ends[..] else { return None };
        links.entry(a).or_default().push(b);
        links.entry(b).or_default().push(a);
    }
    let start = first?.edge;
    let mut current = start;
    let mut previous = None;
    let mut path = Vec::new();
    loop {
        path.push(coords[&current]);
        let neighbors = &links[&current];
        if neighbors.len() != 2 {
            return None;
        }
        let next = if Some(neighbors[0]) == previous {
            neighbors[1]
        } else {
            neighbors[0]
        };
        previous = Some(current);
        current = next;
        if current == start {
            break;
        }
        if path.len() >= links.len() {
            return None;
        }
    }
    (path.len() == links.len()).then_some(path)
}

fn stations(
    path: &[Point],
    fractions: &[f64],
    previous: &[Point],
    mirror_axis: Option<usize>,
    axes: &[usize],
    budget: &Budget,
) -> Result<Option<Vec<Point>>, Error> {
    let mut arc = vec![0.];
    for i in 0..path.len() {
        arc.push(arc[i] + length(path[i], path[(i + 1) % path.len()]));
    }
    let total = arc[path.len()];
    if total <= 0. {
        return Ok(None);
    }
    let at = |s: f64| {
        let x = s.rem_euclid(1.) * total;
        let i = arc
            .partition_point(|&a| a <= x)
            .saturating_sub(1)
            .min(path.len() - 1);
        mix(
            path[i],
            path[(i + 1) % path.len()],
            (x - arc[i]) / (arc[i + 1] - arc[i]).max(f64::MIN_POSITIVE),
        )
    };
    let n = fractions.len();
    if let [axis] = axes {
        let axis = *axis;
        let seam: Vec<_> = previous
            .iter()
            .enumerate()
            .filter_map(|(i, p)| {
                (f64::from(p[axis]).abs() <= crate::reflection::MIRROR_DISTANCE).then_some(i)
            })
            .collect();
        let crossings: Vec<_> = (0..path.len())
            .filter_map(|i| {
                let a = f64::from(path[i][axis]);
                let b = f64::from(path[(i + 1) % path.len()][axis]);
                ((a < 0.) != (b < 0.))
                    .then(|| (arc[i] + (arc[i + 1] - arc[i]) * a / (a - b)) / total)
            })
            .collect();
        if let ([first, second], [a, b]) = (seam.as_slice(), crossings.as_slice()) {
            /// A candidate row and its squared distance from the previous row.
            struct Placement {
                cost: f64,
                row: Vec<Point>,
            }
            let mut best: Option<Placement> = None;
            for (start, end) in [(*a, *b), (*b, *a)] {
                for sign in [1., -1.] {
                    let first_arc = ((end - start) * sign).rem_euclid(1.);
                    let split = fractions[*second] - fractions[*first];
                    let mut row: Vec<_> = fractions
                        .iter()
                        .map(|s| {
                            let t = (s - fractions[*first]).rem_euclid(1.);
                            let offset = if t <= split {
                                t / split * first_arc
                            } else {
                                first_arc + (t - split) / (1. - split) * (1. - first_arc)
                            };
                            at(start + sign * offset)
                        })
                        .collect();
                    row[*first][axis] = 0.;
                    row[*second][axis] = 0.;
                    let cost: f64 = row
                        .iter()
                        .zip(previous)
                        .map(|(&p, &q)| {
                            let d = sub(p, q);
                            f64::from(dot(d, d))
                        })
                        .sum();
                    if best.as_ref().is_none_or(|old| cost < old.cost) {
                        best = Some(Placement { cost, row });
                    }
                }
            }
            return Ok(best.map(|best| best.row));
        }
    }
    // The squared station distances are nonnegative. Start at the closest
    // anchor and abandon a phase as soon as it cannot beat the best total.
    /// A station phase and its first station's squared distance from the anchor.
    struct Phase {
        distance: f32,
        index: usize,
    }
    let mut phases = (0..n)
        .map(|i| {
            let delta = sub(at(i as f64 / n as f64), previous[0]);
            Phase {
                distance: dot(delta, delta),
                index: i,
            }
        })
        .collect::<Vec<_>>();
    phases.sort_by(|a, b| {
        a.distance
            .total_cmp(&b.distance)
            .then(a.index.cmp(&b.index))
    });
    if mirror_axis.is_some() {
        return Ok(None);
    }
    let cost = |offset: f64, sign: f64, limit: f64| {
        let mut total = 0.;
        for (&s, &p) in fractions.iter().zip(previous) {
            let d = sub(at(offset + sign * s), p);
            total += f64::from(dot(d, d));
            if total > limit {
                break;
            }
        }
        total
    };
    let mut best = f64::INFINITY;
    let mut best_order = usize::MAX;
    let mut offset = 0.;
    let mut sign = 1.;
    for &Phase { index: i, .. } in &phases {
        budget.check()?;
        let phase = i as f64 / n as f64;
        for (orientation, direction) in [(0, 1.), (1, -1.)] {
            let order = orientation * n + i;
            let value = cost(phase, direction, best);
            if value < best || (value == best && order < best_order) {
                best = value;
                best_order = order;
                offset = phase;
                sign = direction;
            }
        }
    }
    let mut step = 0.5 / n as f64;
    for _ in 0..8 {
        let lo = offset - step;
        let hi = offset + step;
        let lower = cost(lo, sign, best);
        if lower <= best {
            offset = lo;
            best = lower;
        }
        let upper = cost(hi, sign, best);
        if upper < best {
            offset = hi;
            best = upper;
        }
        step *= 0.5;
    }
    Ok(Some(
        fractions.iter().map(|&s| at(offset + sign * s)).collect(),
    ))
}

/// Fill a sweep whose width changes along its length. Each measured contour
/// owns its own stations and the two neighboring contours are stitched in 3D.
fn variable_rows(
    rim: &[Point],
    sections: &[SectionTriangle],
    level: &dyn Fn(f64) -> f64,
    source: &RowSource,
    target: f64,
    rows: usize,
    budget: &Budget,
) -> Result<Option<PolygonMesh>, Error> {
    let width = (source.area / target).sqrt();
    let mut points = rim.to_vec();
    let mut faces = Vec::new();
    let mut outer = (0..rim.len()).collect::<Vec<_>>();
    for k in 1..=rows {
        budget.check()?;
        let Some(path) = section(sections, level(k as f64 / (rows + 1) as f64)) else {
            return Ok(None);
        };
        let size = ((perimeter(&path) / width / 2.).round() as usize * 2).clamp(
            outer.len().div_ceil(3).next_multiple_of(2).max(4),
            outer.len() * 2,
        );
        let fractions: Vec<_> = (0..size).map(|i| i as f64 / size as f64).collect();
        let previous: Vec<_> = outer.iter().map(|&i| points[i]).collect();
        let mut arc = vec![0.];
        for i in 0..previous.len() {
            arc.push(arc[i] + length(previous[i], previous[(i + 1) % previous.len()]));
        }
        let anchors: Vec<_> = fractions
            .iter()
            .map(|&t| {
                let d = t * arc[previous.len()];
                let i = arc
                    .partition_point(|&s| s <= d)
                    .saturating_sub(1)
                    .min(previous.len() - 1);
                mix(
                    previous[i],
                    previous[(i + 1) % previous.len()],
                    (d - arc[i]) / (arc[i + 1] - arc[i]).max(f64::MIN_POSITIVE),
                )
            })
            .collect();
        let Some(row) = stations(&path, &fractions, &anchors, None, &[], budget)? else {
            return Ok(None);
        };
        let left = previous
            .iter()
            .map(|p| p.map(f64::from))
            .collect::<Vec<_>>();
        let right = row
            .iter()
            .rev()
            .map(|p| p.map(f64::from))
            .collect::<Vec<_>>();
        let Some(strip) = crate::material_contours::bridge_contours(&left, &right, budget)? else {
            return Ok(None);
        };
        let start = points.len();
        points.extend(row);
        faces.extend(strip.into_iter().map(|f| {
            f.into_iter()
                .map(|i| {
                    if i < outer.len() {
                        outer[i]
                    } else {
                        start + size - 1 - (i - outer.len())
                    }
                })
                .collect::<Vec<_>>()
        }));
        if faces.len() >= 65536 {
            return Ok(None);
        }
        outer = (start..start + size).collect();
    }
    let before_cap = points.len();
    // Only a patch without mirrors reaches a variable sweep.
    let width = inset::corners(&outer.iter().map(|&i| points[i]).collect::<Vec<_>>(), &[]).width;
    cap(&outer, width, &mut points, &mut faces, None, &mut |_, _| {
        budget.check()
    })?;
    for p in &mut points[before_cap..] {
        *p = source.guide.nearest(*p, budget)?.point;
    }
    Ok(Some(PolygonMesh { points, faces }))
}

/// Separate isolated contacts by moving only nearby generated vertices. Choose
/// the smallest valid displacement and keep the selected rim pinned.
fn separate_rows(
    points: &[Point],
    faces: &[Vec<usize>],
    boundary: usize,
    width: f64,
    budget: &Budget,
) -> Result<Option<Vec<Point>>, Error> {
    use crate::vector::{add, scale};
    let contacts = |coords: &[Point]| {
        let mut pairs = BTreeSet::new();
        crate::band_intersection::visit(coords, faces, budget, &|_, _| true, &mut |a, b| {
            pairs.insert((a.min(b), a.max(b)));
            pairs.len() <= 8
        })?;
        Ok::<_, Error>(pairs)
    };
    let mut coords = points.to_vec();
    let mut pairs = contacts(&coords)?;
    if pairs.is_empty() || pairs.len() > 8 {
        return Ok(None);
    }
    /// A displacement that separates contacts: its squared length, the moved coordinates
    /// and the contacts that remain.
    struct Separation {
        cost: f64,
        coords: Vec<Point>,
        remaining: BTreeSet<(usize, usize)>,
    }
    while let Some(&(a, b)) = pairs.first() {
        let mut best: Option<Separation> = None;
        for (moving, fixed) in [(a, b), (b, a)] {
            let wall = &faces[fixed];
            let origin = crate::vector::mean(wall.iter().map(|&v| coords[v]));
            let normal = crate::vector::mathutils_normalized(
                crate::physical_relax::normal(&coords, wall).map(|x| x as f32),
            );
            for direction in [-1., 1.] {
                let support = wall
                    .iter()
                    .map(|&v| direction * f64::from(dot(sub(coords[v], origin), normal)))
                    .fold(f64::NEG_INFINITY, f64::max);
                let mut trial = coords.clone();
                let mut cost = 0.;
                let mut possible = true;
                for &v in &faces[moving] {
                    let signed = direction * f64::from(dot(sub(coords[v], origin), normal));
                    let step = (support + width * 0.005 - signed).max(0.);
                    if step == 0. {
                        continue;
                    }
                    if v < boundary || step > width * 0.35 {
                        possible = false;
                        break;
                    }
                    trial[v] = add(trial[v], scale(normal, direction * step));
                    cost += step * step;
                }
                if !possible
                    || cost == 0.
                    || best.as_ref().is_some_and(|old| cost >= old.cost)
                    || faces
                        .iter()
                        .any(|f| !crate::face_checks::valid_indexed(&trial, f))
                {
                    continue;
                }
                let remaining = contacts(&trial)?;
                if remaining.len() < pairs.len() {
                    best = Some(Separation {
                        cost,
                        coords: trial,
                        remaining,
                    });
                }
            }
        }
        let Some(Separation {
            coords: trial,
            remaining,
            ..
        }) = best
        else {
            return Ok(None);
        };
        coords = trial;
        pairs = remaining;
    }
    Ok(Some(coords))
}

// One refused construction leaves the measured surface available for another.
// Cancellation, expiry and invalid input still belong to the whole search.
fn optional_fit<T>(attempt: Result<Option<T>, Error>) -> Result<Option<T>, Error> {
    match attempt {
        Err(Error::Solve { .. }) => Ok(None),
        other => other,
    }
}

fn adjacent_vertices(count: usize, faces: &[Vec<usize>]) -> Vec<BTreeSet<usize>> {
    let mut neighbors = vec![BTreeSet::new(); count];
    for f in faces {
        for (&i, &j) in f.iter().zip(f.iter().cycle().skip(1)) {
            neighbors[i].insert(j);
            neighbors[j].insert(i);
        }
    }
    neighbors
}

fn settle_cells(
    points: &mut [Point],
    faces: &[Vec<usize>],
    boundary: usize,
    budget: &Budget,
) -> Result<bool, Error> {
    let neighbors = adjacent_vertices(points.len(), faces);
    for _ in 0..12 {
        budget.check()?;
        let mut changed = BTreeSet::new();
        for f in faces {
            if !crate::face_checks::valid_indexed(points, f) {
                changed.extend(f.iter().copied().filter(|&v| v >= boundary));
            }
        }
        if changed.is_empty() {
            return Ok(true);
        }
        let next: Vec<_> = changed
            .iter()
            .map(|&i| {
                let mean = crate::vector::mean(neighbors[i].iter().map(|&j| points[j]));
                (i, mix(points[i], mean, 0.45))
            })
            .collect();
        for (i, p) in next {
            points[i] = p;
        }
    }
    Ok(faces
        .iter()
        .all(|f| crate::face_checks::valid_indexed(points, f)))
}

pub fn fit_coverage(
    points: &mut [Point],
    faces: &[Vec<usize>],
    boundary: usize,
    source: &RowSource,
    preserve_cells: bool,
    budget: &Budget,
) -> Result<bool, Error> {
    use crate::vector::{add, scale};
    let neighbors = adjacent_vertices(points.len(), faces);
    let incident = preserve_cells.then(|| {
        let mut incident = vec![Vec::new(); points.len()];
        for (i, face) in faces.iter().enumerate() {
            for &v in face {
                incident[v].push(i);
            }
        }
        incident
    });
    let limit = budget.surface_tolerance * (source.area / faces.len() as f64).sqrt();
    // Nothing this near needs a correction, so its exact distance is never measured.
    let near = limit * 0.96;
    let mut best_gap = f64::INFINITY;
    let mut best = None;
    let trace = crate::budget::tracing();
    for iteration in 0..40 {
        budget.check()?;
        let mut ids = Vec::with_capacity(2 * faces.len());
        for f in faces {
            let xyz: Vec<_> = f.iter().map(|&i| points[i]).collect();
            ids.extend(
                crate::face_checks::triangles(&xyz)
                    .into_iter()
                    .map(|tri| tri.map(|j| f[j])),
            );
        }
        let triangles: Vec<_> = ids.iter().map(|t| t.map(|i| points[i])).collect();
        let guide = TriangleDistance::new(triangles.clone(), budget)?;
        let mut moves = vec![Pull::default(); points.len()];
        let mut worst = 0f64;
        let mut pinned_gap = 0f64;
        let mut correct = |corners: &[usize], from: Point, to: Point, distance: f64| {
            worst = worst.max(distance);
            if trace && corners.iter().all(|&v| v < boundary) {
                pinned_gap = pinned_gap.max(distance);
            }
            let delta = scale(sub(to, from), 1. - limit * 0.92 / distance);
            for &i in corners.iter().filter(|&&i| i >= boundary) {
                moves[i].delta = add(moves[i].delta, delta);
                moves[i].count += 1;
            }
        };
        // A sample nearest an edge or corner shared by several triangles corrects the one
        // whose corners sum largest in x, then y, then z, so no spatial tree's tie order
        // picks it.
        let corner_sum = |t: &[usize; 3]| {
            ids[t[0] / 3].iter().fold([0f64; 3], |sum, &v| {
                std::array::from_fn(|k| sum[k] + f64::from(points[v][k]))
            })
        };
        for &sample in source.samples(budget)? {
            if guide.beyond(sample, near, budget)?.distance <= near {
                continue;
            }
            let crate::surface_projector::Tied {
                nearest:
                    crate::surface_projector::Nearest {
                        point: hit,
                        distance: d,
                        ..
                    },
                tied,
            } = guide.nearest_tied(sample, budget)?;
            let chosen = tied
                .iter()
                .max_by(|a, b| {
                    let (a, b) = (corner_sum(a), corner_sum(b));
                    a.iter()
                        .zip(&b)
                        .map(|(x, y)| x.total_cmp(y))
                        .find(|order| order.is_ne())
                        .unwrap_or(std::cmp::Ordering::Equal)
                })
                .expect("the nearest triangle is always tied with itself");
            let corners = ids[chosen[0] / 3];
            // An edge or corner hit only constrains the vertices supporting
            // it. The opposite corner depends on a noisy triangle tie.
            use crate::vector::{cross, dot};
            let areas = corners.map(|v| sub(points[v], hit));
            let weights = [0, 1, 2].map(|i| {
                let a = cross(areas[(i + 1) % 3], areas[(i + 2) % 3]);
                dot(a, a)
            });
            let threshold = weights.into_iter().fold(0f32, f32::max) * 1e-8;
            let support: Vec<_> = (0..3)
                .filter(|&i| weights[i] > threshold)
                .map(|i| corners[i])
                .collect();
            correct(&support, hit, sample, d);
        }
        for (i, &p) in points.iter().enumerate() {
            if source.guide.beyond(p, near, budget)?.distance > near {
                let nearest = source.guide.nearest(p, budget)?;
                correct(&[i], p, nearest.point, nearest.distance);
            }
        }
        for (t, corners) in triangles.iter().zip(&ids) {
            let p = crate::vector::mean(t.iter().copied());
            if source.guide.beyond(p, near, budget)?.distance > near {
                let nearest = source.guide.nearest(p, budget)?;
                correct(corners, p, nearest.point, nearest.distance);
            }
        }
        if trace && (iteration == 0 || iteration == 39) {
            eprintln!(
                "coverage fit {iteration} gap={worst:.6e} pinned={pinned_gap:.6e} target={limit:.6e}"
            );
        }
        if worst <= limit {
            return Ok(true);
        }
        if worst < best_gap {
            best_gap = worst;
            if iteration > 0 {
                best = Some(points.to_vec());
            }
        }
        if moves.iter().all(|pull| pull.count == 0) {
            break;
        }
        for pull in &mut moves {
            if pull.count > 0 {
                pull.delta = scale(pull.delta, 1. / pull.count as f64);
            }
        }
        // Spread corrections across adjacent rows to keep isolated pulls from folding a cell.
        for _ in 0..3 {
            let mut next = Vec::new();
            for i in boundary..points.len() {
                if moves[i].count != 0 {
                    continue;
                }
                let mut sum = [0.; 3];
                let mut count = 0;
                for &j in &neighbors[i] {
                    if moves[j].count != 0 {
                        sum = add(sum, moves[j].delta);
                        count += 1;
                    }
                }
                if count > 0 {
                    next.push((i, scale(sum, 0.7 / count as f64)));
                }
            }
            for (i, p) in next {
                moves[i] = Pull { delta: p, count: 1 };
            }
        }
        for (v, Pull { delta, count }) in moves.into_iter().enumerate().skip(boundary) {
            if count == 0 {
                continue;
            }
            let p = points[v];
            points[v] = add(p, scale(delta, 0.2));
            if let Some(incident) = &incident {
                for step in [0.1, 0.05, 0.] {
                    if incident[v]
                        .iter()
                        .all(|&i| crate::face_checks::valid_indexed(points, &faces[i]))
                    {
                        break;
                    }
                    points[v] = add(p, scale(delta, step));
                }
            }
        }
    }
    if let Some(best) = best {
        points.copy_from_slice(&best);
        Ok(true)
    } else {
        Ok(false)
    }
}

#[allow(clippy::too_many_arguments)]
pub fn build(
    disk: &DiskInput,
    slot: i32,
    masks: &[u8],
    axes: &[usize],
    factor: Option<f64>,
    spacing: usize,
    inset_request: Option<RowInset>,
    reflected_only: bool,
    budget: &Budget,
) -> Result<Option<RowFill>, Error> {
    let physical = RowSource::shared(disk, budget)?;
    let rim: Vec<_> = disk.ring.iter().map(|&v| disk.source.point(v)).collect();
    let mut mirrors = Vec::new();
    for &mask in masks.iter().filter(|m| m.count_ones() == 1) {
        if let Some(pairs) = reflected_disk::correspondence(disk, mask, budget)? {
            mirrors.push(Mirror {
                axis: mask.trailing_zeros() as usize,
                correspondence: pairs,
            });
        }
    }
    if let Some(Mirror {
        axis,
        correspondence,
    }) = mirrors.first()
        && masks.iter().all(|m| {
            m & !mirrors
                .iter()
                .fold(0u8, |bits, mirror| bits | (1 << mirror.axis))
                == 0
        })
    {
        if let Some(result) = optional_fit(meridians::build(
            disk,
            &physical,
            &rim,
            &correspondence.rim,
            *axis,
            &mirrors[1..],
            slot,
            masks,
            axes,
            factor,
            spacing,
            inset_request,
            budget,
        ))? {
            return Ok(Some(result));
        }
        let reflected = || {
            let axis = *axis;
            if let Some(reflected_disk::SymmetricSurface {
                mut surface,
                mut border,
            }) =
                reflected_disk::symmetric_surface(&physical, &rim, correspondence, axis, budget)?
            {
                for mirror in &mirrors[1..] {
                    let Some(next) = reflected_disk::symmetric_surface(
                        &surface,
                        &border,
                        &mirror.correspondence,
                        mirror.axis,
                        budget,
                    )?
                    else {
                        return Ok(None);
                    };
                    reflected_disk::SymmetricSurface { surface, border } = next;
                }
                let result = plan(
                    &surface,
                    &border,
                    &disk.ring,
                    disk.faces.len() as f64,
                    slot,
                    masks,
                    &[axis],
                    factor,
                    spacing,
                    inset_request,
                    Some(axis),
                    &mirrors,
                    Some(disk),
                    budget,
                )?;
                if let Some(RowFill { fill, rows }) = result {
                    let mut points = fill.layout.input.points.clone();
                    points[..rim.len()].copy_from_slice(&rim);
                    let fill = verified(
                        rim.len(),
                        points,
                        fill.layout.input.faces.clone(),
                        fill.slots,
                        masks,
                        axes,
                        &[],
                        physical.area,
                        &physical,
                        budget,
                    )?;
                    return Ok(Some(RowFill { fill, rows }));
                }
            }
            Ok(None)
        };
        if let Some(result) = optional_fit(reflected())? {
            return Ok(Some(result));
        }
    }
    if reflected_only {
        return Ok(None);
    }
    plan(
        &physical,
        &rim,
        &disk.ring,
        disk.faces.len() as f64,
        slot,
        masks,
        axes,
        factor,
        spacing,
        inset_request,
        None,
        &[],
        Some(disk),
        budget,
    )
}

#[path = "meridian_rows.rs"]
pub mod meridians;
pub use meridians::profile;

#[path = "reflected_disk.rs"]
pub mod reflected_disk;

/// A single-axis reflection of the disk: its coordinate axis and the rim correspondence.
pub struct Mirror {
    pub axis: usize,
    pub correspondence: reflected_disk::Correspondence,
}

/// A further reflection's axis and its vertex map over a generated layout.
struct MirrorMap {
    axis: usize,
    map: Vec<usize>,
}

/// The replaced surface refined, with heights from its rim to its deepest point.
pub struct Dome {
    pole: row_mesh::Pole,
    /// The surface rows are placed on.
    source: RowSource,
    /// Its triangles before smoothing.
    unsmoothed: Vec<[Point; 3]>,
}

/// What a dome depends on besides its source.
#[derive(PartialEq)]
pub struct DomeKey {
    rim: Vec<Point>,
    ids: Vec<usize>,
    /// The mirror planes the deepest point lies on.
    pole_axes: Vec<usize>,
    /// The mirror planes smoothing keeps, or none for the surface as it is.
    smoothed: Option<Vec<usize>>,
}

pub type Domes = std::sync::Mutex<Vec<(DomeKey, Option<std::sync::Arc<Dome>>)>>;

impl Dome {
    /// The dome over `rim`, or none when the surface has no usable deepest point.
    fn shared(
        physical: &RowSource,
        rim: &[Point],
        rim_ids: &[usize],
        pole_axes: &[usize],
        smoothed: Option<&[usize]>,
        budget: &Budget,
    ) -> Result<Option<std::sync::Arc<Self>>, Error> {
        let key = DomeKey {
            rim: rim.to_vec(),
            ids: rim_ids.to_vec(),
            pole_axes: pole_axes.to_vec(),
            smoothed: smoothed.map(<[_]>::to_vec),
        };
        super::retained(&physical.domes, key, || {
            let dome = Self::new(physical, rim, rim_ids, pole_axes, smoothed, budget);
            Ok(optional_fit(dome)?.map(std::sync::Arc::new))
        })
    }

    fn new(
        physical: &RowSource,
        rim: &[Point],
        rim_ids: &[usize],
        pole_axes: &[usize],
        smoothed: Option<&[usize]>,
        budget: &Budget,
    ) -> Result<Option<Self>, Error> {
        // The rim's vertices come first, in ring order.
        let mut local: HashMap<_, _> = rim_ids.iter().enumerate().map(|(i, &v)| (v, i)).collect();
        let mut placed = rim.to_vec();
        let inner: BTreeMap<_, _> = physical
            .ids
            .iter()
            .flatten()
            .zip(physical.triangles.iter().flatten())
            .filter(|(v, _)| !local.contains_key(v))
            .collect();
        for (&v, &p) in inner {
            local.insert(v, placed.len());
            placed.push(p);
        }
        let triangles: Vec<_> = physical
            .ids
            .iter()
            .map(|tri| tri.map(|v| local[&v]))
            .collect();
        let mesh = row_mesh::refine(placed, &triangles, &BTreeSet::new(), 1., budget)?;
        let held: BTreeSet<_> = mesh
            .spread((0..rim.len()).map(|v| (v, ())).collect(), |(), ()| ())
            .into_keys()
            .collect();
        let measure = match smoothed {
            Some(axes) => row_mesh::smoothed(&mesh, held.iter().copied(), axes, budget)?,
            None => mesh.points.clone(),
        };
        let Some(pole) = row_mesh::pole(&mesh, &measure, &held, pole_axes, budget)? else {
            return Ok(None);
        };
        let corners = |points: &[Point]| -> Vec<_> {
            let corners = pole.triangles.iter();
            corners.map(|tri| tri.map(|v| points[v])).collect()
        };
        Ok(Some(Self {
            source: RowSource::indexed(corners(&pole.points), pole.triangles.clone(), budget)?,
            unsmoothed: corners(&pole.physical),
            pole,
        }))
    }
}

#[allow(clippy::too_many_arguments)]
pub fn plan(
    physical: &RowSource,
    rim: &[Point],
    rim_ids: &[usize],
    source_count: f64,
    slot: i32,
    masks: &[u8],
    axes: &[usize],
    factor: Option<f64>,
    spacing: usize,
    inset_request: Option<RowInset>,
    mirror_axis: Option<usize>,
    mirrors: &[Mirror],
    exterior: Option<&DiskInput>,
    budget: &Budget,
) -> Result<Option<RowFill>, Error> {
    let folded = crate::circle_relax::border_plane(rim).is_some_and(|plane| {
        let normal = plane.normal;
        let mut forward = false;
        let mut backward = false;
        physical.triangles.iter().any(|&[a, b, c]| {
            let face = cross(sub(b, a), sub(c, a));
            let projected = dot(face, normal);
            let epsilon = 1e-6 * dot(face, face).sqrt();
            forward |= projected > epsilon;
            backward |= projected < -epsilon;
            forward && backward
        })
    });
    let pole_axes: Vec<_> = mirrors.iter().map(|mirror| mirror.axis).collect();
    // Rows are placed on the dome's surface. With `transfer`, each point then moves to the same
    // place on the surface before smoothing.
    let run = |transfer: bool| -> Result<Option<RowFill>, Error> {
        let Some(dome) = Dome::shared(
            physical,
            rim,
            rim_ids,
            &pole_axes,
            transfer.then_some(axes),
            budget,
        )?
        else {
            return Ok(None);
        };
        let Dome {
            pole,
            source,
            unsmoothed,
        } = &*dome;
        let tip_point = pole.points[pole.tip];
        let n = rim.len();
        let circ = perimeter(rim);
        let target = factor.map_or_else(
            || physical.area / (spacing as f64 * circ / n as f64).powi(2),
            |f| f * source_count,
        );
        let boundary = n;
        let ideal = circ / (source.area / target).sqrt();
        // A free station count can give the quad cap a single vertex at the tip.
        // A transition connects at most three outer edges to each inner edge.
        let reduced =
            ((ideal / 8.).round() as usize * 8).clamp(n.div_ceil(3).next_multiple_of(8).min(n), n);
        let n = if mirror_axis.is_none()
            && inset_request.is_none()
            && target < (n / 4 * (n / 2 - n / 4) + 4 * n) as f64
        {
            reduced
        } else {
            n
        };
        let fan = inset_request.is_some_and(|inset| !inset.grid);
        if !target.is_finite() || target <= 0. || target > 65536. {
            return Ok(None);
        }
        let min_width = if n < boundary {
            4.max(2 * boundary.div_ceil(6)).max(n.saturating_sub(8))
        } else {
            n
        };
        let min_core = if fan {
            min_width
        } else {
            min_width / 4 * (min_width / 2 - min_width / 4)
        };
        let target = if mirror_axis.is_some() && factor.is_none() {
            target.max(min_core as f64)
        } else {
            target
        };
        if (inset_request.is_none() && min_core as f64 > target) || min_core > 65536 {
            return Ok(None);
        }
        let mut tris = Vec::new();
        // Intersecting a linear field with a triangle gives a quadratic area
        // fraction. Centroid-only quantiles collapse rows on regularly sampled tubes.
        const BINS: usize = 2048;
        let mut cdf = vec![0.; BINS + 1];
        let mut completed = vec![0.; BINS + 1];
        for (&points, &ids) in source.triangles.iter().zip(&source.ids) {
            budget.check()?;
            let h = ids.map(|v| pole.heights[v]);
            let low = h.into_iter().fold(f64::INFINITY, f64::min);
            let high = h.into_iter().fold(0., f64::max);
            tris.push(SectionTriangle {
                ids,
                points,
                heights: h,
                low,
                high,
            });
            let mut sorted = h;
            sorted.sort_by(f64::total_cmp);
            let [lo, mid, hi] = sorted;
            let area = area(&[points]);
            let end = (hi * BINS as f64).ceil().clamp(0., BINS as f64) as usize;
            completed[end] += area;
            let begin = (lo * BINS as f64).ceil().clamp(0., end as f64) as usize;
            for (i, value) in cdf.iter_mut().enumerate().take(end).skip(begin) {
                let x = i as f64 / BINS as f64;
                let frac = if x <= lo {
                    0.
                } else if x < mid {
                    (x - lo).powi(2) / ((mid - lo) * (hi - lo))
                } else {
                    1. - (hi - x).powi(2) / ((hi - mid) * (hi - lo))
                };
                *value += frac * area;
            }
        }
        let mut sum = 0.;
        for (v, amount) in cdf.iter_mut().zip(completed) {
            sum += amount;
            *v += sum;
        }
        let level = |a: f64| {
            let i = cdf.partition_point(|&v| v < a).clamp(1, BINS);
            ((i - 1) as f64 + (a - cdf[i - 1]) / (cdf[i] - cdf[i - 1]).max(f64::MIN_POSITIVE))
                / BINS as f64
        };
        let counts = |n: usize| {
            let collar = if n < boundary { (n + boundary) / 2 } else { 0 };
            let core = if fan { n } else { n / 4 * (n / 2 - n / 4) };
            let rows = inset_request
                .and_then(|inset| inset.loops.count())
                .unwrap_or_else(|| {
                    ((target - (core + collar) as f64) / n as f64)
                        .round()
                        .max(1.) as usize
                });
            Counts { rows, core, collar }
        };
        let place = |n: usize,
                     rows: usize,
                     phase: usize,
                     sweep: f64|
         -> Result<Option<RowFill>, Error> {
            budget.check()?;
            let Counts { core, collar, .. } = counts(n);
            if rows.saturating_mul(n).saturating_add(core + collar) > 65536
                || (inset_request.is_none() && core as f64 > target)
            {
                return Ok(None);
            }
            let mut points = rim.to_vec();
            points.rotate_left(phase);
            let mut faces = Vec::new();
            let total = rows * n + core + collar;
            let mut outer_frac = vec![0.; boundary];
            for i in 1..boundary {
                outer_frac[i] = outer_frac[i - 1] + length(points[i - 1], points[i]) / circ;
            }
            let mut fractions = outer_frac.clone();
            if collar > 0 {
                let reductions = (boundary - n) / 2;
                let outer: Vec<_> = (0..=n).map(|i| i + 2 * (i * reductions / n)).collect();
                fractions = (0..n).map(|i| outer_frac[outer[i]]).collect();
                let prev: Vec<_> = outer[..n].iter().map(|&i| points[i]).collect();
                let Some(path) = section(&tris, level(sum * collar as f64 / total as f64)) else {
                    return Ok(None);
                };
                let Some(row) = stations(&path, &fractions, &prev, mirror_axis, axes, budget)?
                else {
                    return Ok(None);
                };
                points.extend(row);
                for i in 0..n {
                    let (mut a, b) = (outer[i], outer[i + 1]);
                    if b - a == 3 {
                        faces.push(vec![a, a + 1, a + 2, boundary + i]);
                        a += 2;
                    }
                    faces.push(vec![a, b % boundary, boundary + (i + 1) % n, boundary + i]);
                }
            }
            for i in 1..=rows {
                budget.check()?;
                let mut a = sum * (collar + i * n) as f64 / total as f64;
                if fan {
                    // At a pole, equal radial spacing encloses quadratically less area.
                    let taper = (n / 4).min(rows);
                    if i > rows - taper {
                        let left = (rows + 1 - i) as f64;
                        a = sum
                            * (1. - n as f64 * left * left / ((taper + 1) as f64 * total as f64));
                    }
                }
                let Some(path) = section(&tris, level(sum * (a / sum).powf(sweep))) else {
                    if crate::budget::tracing() {
                        eprintln!("transverse section failed {i}/{rows}");
                    }
                    return Ok(None);
                };
                let start = points.len();
                let Some(row) = stations(
                    &path,
                    &fractions,
                    &points[start - n..],
                    mirror_axis,
                    axes,
                    budget,
                )?
                else {
                    return Ok(None);
                };
                points.extend(row);
                for j in 0..n {
                    let k = (j + 1) % n;
                    faces.push(vec![start - n + j, start - n + k, start + k, start + j]);
                }
            }
            let last = (points.len() - n..points.len()).collect::<Vec<_>>();
            let row_faces = faces.len();
            let mut reflection_pairs = Vec::new();
            if let Some(axis) = mirror_axis {
                let seam = (0..boundary).find(|&j| points[j][axis] == 0.).unwrap();
                for base in (boundary..points.len()).step_by(n) {
                    for i in 0..n {
                        let j = (2 * seam + n - i) % n;
                        if i <= j {
                            reflection_pairs.push((base + i, base + j));
                        }
                    }
                }
            }
            if fan {
                let tip = tip_point;
                let end = points.len();
                points.push(tip);
                if mirror_axis.is_some() {
                    reflection_pairs.push((end, end));
                }
                for i in 0..n {
                    faces.push(vec![last[i], last[(i + 1) % n], end]);
                }
            } else {
                let w = if axes.len() == 1 && n.is_multiple_of(4) {
                    (2 * (n / 8)).max(2)
                } else {
                    n / 4
                };
                let h = n / 2 - w;
                let cap_axis = axes.first().copied().filter(|&axis| {
                    axes.len() == 1
                        && w.is_multiple_of(2)
                        && f64::from(points[last[w / 2]][axis]).abs()
                            <= crate::reflection::MIRROR_DISTANCE
                });
                let grid = cap(&last, w, &mut points, &mut faces, None, &mut |_, _| Ok(()))?;
                if let Some(axis) = mirror_axis {
                    if cap_axis != Some(axis) {
                        return Ok(None);
                    }
                    for y in 1..h {
                        for x in 1..=w / 2 {
                            reflection_pairs
                                .push((grid[y * (w + 1) + x], grid[y * (w + 1) + w - x]));
                        }
                    }
                }
                let mut previous = last;
                let mut previous_frac = fractions;
                let mut inset = 1;
                while 2 * inset < w && 2 * inset < h {
                    let (x, y) = (w - 2 * inset, h - 2 * inset);
                    let ids: Vec<_> = (0..x)
                        .map(|k| (k, 0))
                        .chain((0..y).map(|k| (x, k)))
                        .chain((0..x).map(|k| (x - k, y)))
                        .chain((0..y).map(|k| (0, y - k)))
                        .map(|(i, j)| grid[(j + inset) * (w + 1) + i + inset])
                        .collect();
                    let sample: Vec<_> = (0..ids.len())
                        .map(|k| k as f64 / ids.len() as f64)
                        .collect();
                    let mut guide: Vec<_> = sample
                        .iter()
                        .map(|&t| {
                            let idx = previous_frac.partition_point(|&a| a <= t).saturating_sub(1);
                            let next = (idx + 1) % previous.len();
                            let hi = if next == 0 { 1. } else { previous_frac[next] };
                            mix(
                                points[previous[idx]],
                                points[previous[next]],
                                (t - previous_frac[idx]) / (hi - previous_frac[idx]),
                            )
                        })
                        .collect();
                    if let Some(axis) = cap_axis {
                        guide[x / 2][axis] = 0.;
                        guide[x + y + x / 2][axis] = 0.;
                    }
                    let a = sum * (1. - (x * y) as f64 / total as f64);
                    let Some(path) = section(&tris, level(a)) else {
                        return Ok(None);
                    };
                    let Some(row) = stations(&path, &sample, &guide, mirror_axis, axes, budget)?
                    else {
                        return Ok(None);
                    };
                    for (&id, p) in ids.iter().zip(row) {
                        points[id] = p;
                    }
                    previous = ids;
                    previous_frac = sample;
                    inset += 1;
                }
                if w >= 2 * inset && h >= 2 * inset {
                    for j in inset..=h - inset {
                        for i in inset..=w - inset {
                            let p = mix(
                                points[grid[j * (w + 1) + inset - 1]],
                                points[grid[j * (w + 1) + w - inset + 1]],
                                (i - inset + 1) as f64 / (w - 2 * inset + 2) as f64,
                            );
                            points[grid[j * (w + 1) + i]] = source.guide.nearest(p, budget)?.point;
                        }
                    }
                }
                if w.is_multiple_of(2) && h.is_multiple_of(2) {
                    let tip = tip_point;
                    points[grid[(h / 2) * (w + 1) + w / 2]] = tip;
                }
            }
            if phase > 0 {
                points[..boundary].rotate_right(phase);
                for v in faces.iter_mut().flatten().filter(|v| **v < boundary) {
                    *v = (*v + phase) % boundary;
                }
            }
            let labels = vec![slot; faces.len()];
            let trace_invalid = |stage: &str, points: &[Point]| {
                if !crate::budget::tracing() {
                    return;
                }
                if let Some((index, face)) = faces
                    .iter()
                    .enumerate()
                    .find(|(_, face)| !crate::face_checks::valid_indexed(points, face))
                {
                    let part = if index < row_faces { "strip" } else { "cap" };
                    let vertices: Vec<_> = face.iter().map(|&v| points[v]).collect();
                    eprintln!(
                        "transverse {stage}: first invalid {part} face {index}/{row_faces}, phase={phase}, simplified={transfer}, points={vertices:?}"
                    );
                }
            };
            trace_invalid("before source transfer", &points);
            if transfer {
                for p in &mut points[boundary..] {
                    let crate::surface_projector::Nearest {
                        point: hit,
                        triangle: ids,
                        ..
                    } = source.guide.nearest(*p, budget)?;
                    let idx = ids[0] / 3;
                    let [a, b, c] = source.triangles[idx];
                    let n = cross(sub(b, a), sub(c, a));
                    let denom = dot(n, n);
                    if denom <= 0. {
                        return Ok(None);
                    }
                    let u = dot(cross(sub(hit, a), sub(c, a)), n) / denom;
                    let v = dot(cross(sub(b, a), sub(hit, a)), n) / denom;
                    let [a, b, c] = unsmoothed[idx];
                    *p = std::array::from_fn(|i| a[i] + u * (b[i] - a[i]) + v * (c[i] - a[i]));
                }
                trace_invalid("after source transfer", &points);
            }
            let mut validate = budget.clone();
            validate.prefer_closer_rows = false;
            let mut extra_pairs = Vec::new();
            for mirror in mirrors.iter().skip(1) {
                let map = match crate::reflection::extend_map(
                    &mirror.correspondence.rim,
                    points.len(),
                    &faces,
                    Some(budget),
                ) {
                    Ok(Some(map)) => map,
                    Err(Error::Timeout) => return Err(Error::Timeout),
                    _ => return Ok(None),
                };
                extra_pairs.push(MirrorMap {
                    axis: mirror.axis,
                    map,
                });
            }
            let check = |mut pts: Vec<Point>| {
                if let Some(axis) = mirror_axis {
                    for &(i, j) in &reflection_pairs {
                        if i == j {
                            pts[i][axis] = 0.;
                        } else {
                            let mut q = pts[i];
                            q[axis] = -q[axis];
                            pts[j] = q;
                        }
                    }
                }

                for &MirrorMap { axis, ref map } in &extra_pairs {
                    for (i, &j) in map.iter().enumerate().skip(boundary) {
                        if i == j {
                            pts[i][axis] = 0.;
                        } else if i < j {
                            let mut p = pts[i];
                            p[axis] = -p[axis];
                            pts[j] = p;
                        }
                    }
                }
                // Intersection separation and coverage fitting can still move the first row.
                fit_rows(
                    boundary,
                    pts,
                    faces.clone(),
                    labels.clone(),
                    masks,
                    axes,
                    &[],
                    physical.area,
                    physical,
                    &validate,
                )
            };
            let result = if folded || mirror_axis.is_some() {
                let mut first = check(points.clone());
                if matches!(first, Err(Error::Solve { reasons: 0, .. }))
                    && faces
                        .iter()
                        .any(|f| !crate::face_checks::valid_indexed(&points, f))
                    && settle_cells(&mut points, &faces, boundary, budget)?
                {
                    first = check(points.clone());
                }
                if folded
                    && masks.is_empty()
                    && phase == 0
                    && matches!(
                        first,
                        Err(Error::Solve {
                            message: crate::face_checks::FITTED_FACES_CROSS,
                            reasons: 0
                        })
                    )
                    && let Some(refined) = separate_rows(
                        &points,
                        &faces,
                        boundary,
                        (physical.area / faces.len() as f64).sqrt(),
                        budget,
                    )?
                {
                    first = check(refined);
                }
                if let Ok(SlottedLayout {
                    layout: original, ..
                }) = &first
                    && !covers(original, physical, physical.area, budget)?
                {
                    let before = points.clone();
                    if fit_coverage(&mut points, &faces, boundary, physical, false, budget)? {
                        // An aggressive correction can fold a cell. Keep the largest
                        // validated step toward the improved placement.
                        for fraction in [1., 0.75, 0.5, 0.25, 0.125] {
                            let trial = before
                                .iter()
                                .zip(&points)
                                .map(|(&p, &q)| mix(p, q, fraction))
                                .collect();
                            match check(trial) {
                                Ok(candidate)
                                    if layout_gap(&candidate.layout, physical, budget)?
                                        < layout_gap(original, physical, budget)? =>
                                {
                                    first = Ok(candidate);
                                    break;
                                }
                                Ok(_) | Err(Error::Solve { .. }) => (),
                                Err(e) => return Err(e),
                            }
                        }
                    }
                }
                if budget.prefer_closer_rows
                    && let Ok(SlottedLayout { layout, .. }) = &first
                    && !covers(layout, physical, physical.area, budget)?
                {
                    return Ok(None);
                }
                first
            } else {
                verified(
                    boundary,
                    points,
                    faces,
                    labels,
                    masks,
                    axes,
                    &[],
                    physical.area,
                    physical,
                    budget,
                )
            };
            match result {
                Ok(SlottedLayout {
                    mut layout,
                    slots: labels,
                }) => {
                    if folded
                        && let Some(disk) = exterior
                        && !crate::region_context::untangle::layout_clear(
                            &disk.source,
                            &disk.ring,
                            &disk.faces,
                            &layout.input.points,
                            &layout.input.faces,
                            budget,
                        )?
                    {
                        if phase != 0 || budget.project_rows {
                            return Ok(None);
                        }
                        let probe = budget.fraction(0.15);
                        let repair = || -> Result<Option<Expanded>, Error> {
                            let mut points: Vec<_> = layout
                                .input
                                .points
                                .iter()
                                .map(|p| p.map(f64::from))
                                .collect();
                            let mut cells = layout.input.faces.clone();
                            let Some(maps) = crate::reflection::generated_maps(
                                boundary,
                                &points,
                                &cells,
                                masks,
                                crate::reflection::MIRROR_DISTANCE,
                                probe.remaining(),
                            )?
                            else {
                                return Ok(None);
                            };
                            let baseline = std::sync::OnceLock::new();
                            let join = crate::region_context::untangle::LayoutBoundary {
                                source: &disk.source,
                                rim: &disk.ring,
                                replaced: &disk.faces,
                                baseline: &baseline,
                            };
                            if !join.join(
                                &mut points,
                                &mut cells,
                                &labels,
                                masks,
                                &maps,
                                &probe,
                                crate::disk_input::fitted_face_width,
                            )? {
                                return Ok(None);
                            }
                            let coords: Vec<_> =
                                points.iter().map(|p| p.map(|x| x as f32)).collect();
                            let fitted = Expanded::mapped(boundary, coords, cells);
                            if !covers(&fitted, physical, physical.area, &probe)? {
                                return Ok(None);
                            }
                            Ok(Some(fitted))
                        };
                        match repair() {
                            Ok(Some(fitted)) => layout = fitted,
                            Ok(None) | Err(Error::Timeout) | Err(Error::Solve { .. }) => {
                                return Ok(None);
                            }
                            Err(error) => return Err(error),
                        }
                    }
                    if (folded || mirror_axis.is_some())
                        && !physical.follows_bends(
                            boundary,
                            &layout.input.points,
                            &layout.input.faces,
                            budget,
                        )?
                    {
                        return Ok(None);
                    }
                    Ok(Some(RowFill {
                        fill: SlottedLayout {
                            layout,
                            slots: labels,
                        },
                        rows,
                    }))
                }
                Err(error @ Error::Solve { .. }) => {
                    if crate::budget::tracing() {
                        eprintln!(
                            "transverse {rows} rows, stations={n}, phase={phase}, simplified={transfer}: {error:?}"
                        );
                    }
                    Ok(None)
                }
                Err(error) => Err(error),
            }
        };
        // Changing the spacing of the contours keeps the user's ring count.
        // This matters for a fan on a folded surface: a chord to the tip or
        // the rim can cut through the bend even when the contour itself fits.
        let fit = |width, count, phase| {
            let first = place(width, count, phase, 1.)?;
            if first.is_some() || !fan || count == 0 {
                return Ok(first);
            }
            for sweep in [2., 0.5, 4., 0.25, 8.] {
                if let Some(layout) = place(width, count, phase, sweep)? {
                    return Ok(Some(layout));
                }
            }
            Ok(None)
        };
        // A deadline ends optional improvement, but completed candidates remain usable.
        let search = |choices: &[Choice], incumbent: Option<_>| {
            use std::sync::atomic::{AtomicBool, Ordering};
            let timed_out = AtomicBool::new(false);
            let result = choices
                .par_iter()
                .find_map_first(
                    |choice| match fit(choice.width, choice.rows, choice.phase) {
                        Err(Error::Timeout) => {
                            timed_out.store(true, Ordering::Relaxed);
                            None
                        }
                        outcome => outcome.transpose(),
                    },
                )
                .transpose()?
                .or(incumbent);
            if result.is_none() && timed_out.load(Ordering::Relaxed) {
                Err(Error::Timeout)
            } else {
                Ok(result)
            }
        };
        let Counts { rows, core, collar } = counts(n);
        let initial_phase = if let [axis] = axes
            && n == boundary
            && n.is_multiple_of(4)
        {
            let width = (2 * (n / 8)).max(2);
            rim.iter()
                .position(|p| f64::from(p[*axis]).abs() <= crate::reflection::MIRROR_DISTANCE)
                .map_or(0, |i| (i + n - width / 2) % n)
        } else {
            0
        };
        let first = fit(n, rows, initial_phase)?;
        if first.is_none() && folded && !transfer && inset_request.is_none() && masks.is_empty() {
            let probe = budget.fraction(0.25);
            let try_variable = || {
                for count in [rows, rows + rows / 2, 2 * rows] {
                    let Some(PolygonMesh { points, faces }) = variable_rows(
                        rim,
                        &tris,
                        &|fraction| level(sum * fraction),
                        source,
                        target,
                        count,
                        &probe,
                    )?
                    else {
                        continue;
                    };
                    let labels = vec![slot; faces.len()];
                    match verified(
                        boundary,
                        points,
                        faces,
                        labels,
                        masks,
                        axes,
                        &[],
                        physical.area,
                        physical,
                        &probe,
                    ) {
                        Ok(fill)
                            if (fill.layout.input.faces.len() as f64 - target).abs()
                                < target * 0.5
                                && exterior.map_or(Ok(true), |disk| {
                                    crate::region_context::untangle::layout_clear(
                                        &disk.source,
                                        &disk.ring,
                                        &disk.faces,
                                        &fill.layout.input.points,
                                        &fill.layout.input.faces,
                                        &probe,
                                    )
                                })? =>
                        {
                            return Ok(Some(RowFill { fill, rows: count }));
                        }
                        Ok(_) | Err(Error::Solve { .. }) => (),
                        Err(error) => return Err(error),
                    }
                }
                Ok(None)
            };
            match try_variable() {
                Ok(Some(layout)) => return Ok(Some(layout)),
                Ok(None) | Err(Error::Timeout) => (),
                Err(error) => return Err(error),
            }
        }
        if (folded || mirror_axis.is_some()) && first.is_none() && collar == 0 {
            // The ring count sets the surface spacing. Changing the cap's corner
            // positions also changes which chords cross a tight fold.
            let mut alternatives = Vec::new();
            let fixed = inset_request
                .and_then(|inset| inset.loops.count())
                .is_some();
            let phases = if fan { 1 } else { (n / 4).min(4) };
            for count in [rows, rows + 1, rows.saturating_sub(1), rows + 2] {
                if fixed && count != rows || count == 0 && rows != 0 {
                    continue;
                }
                for phase in 0..phases {
                    let choice = Choice {
                        width: n,
                        rows: count,
                        phase,
                    };
                    if (count, phase) != (rows, initial_phase) && !alternatives.contains(&choice) {
                        alternatives.push(choice);
                    }
                }
            }
            return search(&alternatives, None);
        }
        let initial_error = ((rows * n + core + collar) as f64 - target).abs();
        if collar == 0 || (first.is_some() && initial_error <= n as f64 * 0.5) {
            return Ok(first);
        }
        // The requested area fixes the initial count. A coarse chord through a
        // bend can need extra rows to pass the physical coverage check.
        let initial_rows = rows;
        let phases = boundary.min(8);
        let mut alternatives = Vec::new();
        for width in (min_width..=n.saturating_add(8).min(boundary - 2)).step_by(2) {
            let Counts { rows, core, collar } = counts(width);
            for count in rows..=rows + ((target * 0.3 / width as f64).ceil() as usize) {
                let err = ((width * count + core + collar) as f64 - target).abs();
                for phase in 0..phases {
                    if (width, count, phase) != (n, initial_rows, initial_phase) {
                        if first.is_some() && err >= initial_error {
                            continue;
                        }
                        alternatives.push(Alternative {
                            count_error: err,
                            width_change: width.abs_diff(n),
                            phase,
                            width,
                            rows: count,
                        });
                    }
                }
            }
        }
        alternatives.sort_by(|a, b| a.partial_cmp(b).unwrap());
        let choices: Vec<_> = alternatives
            .into_iter()
            .map(|alternative| Choice {
                width: alternative.width,
                rows: alternative.rows,
                phase: alternative.phase,
            })
            .collect();
        search(&choices, first)
    };
    if (folded || mirror_axis.is_some())
        && let Some(result) = optional_fit(run(true))?
    {
        return Ok(Some(result));
    }
    run(false)
}
