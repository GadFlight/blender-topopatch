// SPDX-License-Identifier: CC0-1.0
//! Connected material domains and joint, fixed-rim seam placement.
use crate::Point64;
use crate::budget::{Budget, valid_seconds};
use crate::errors::Error;
use crate::flow::{Geometry, OutsideContext, OutsideInput};
use crate::region_context::untangle::LayoutBoundary;
use crate::vector::{cross, distance, dot, sub};
use pyo3::prelude::*;
use std::collections::BTreeMap;

type Edge = (usize, usize);
type Piece = (Vec<usize>, Vec<Point64>, Vec<Vec<usize>>);
/// Join one alternative per material domain into a whole-disk layout for each choice.
/// A domain uses its proposal when the choice names it and its source faces otherwise.
/// Border vertices are shared by source index; `positions` holds each one's coordinates.
pub(crate) fn material_assemble(
    py: Python<'_>,
    ring: Vec<usize>,
    positions: BTreeMap<usize, Point64>,
    pieces: Vec<(Piece, Piece, i32)>,
    choices: Vec<Vec<usize>>,
) -> PyResult<Vec<Labeled>> {
    py.detach(|| {
        let invalid = || Error::Invalid("Invalid material assembly input");
        for (original, proposal, _) in &pieces {
            for (boundary, points, faces) in [original, proposal] {
                if boundary.len() > points.len()
                    || boundary.iter().any(|v| !positions.contains_key(v))
                    || faces.iter().flatten().any(|&v| v >= points.len())
                {
                    return Err(invalid());
                }
            }
        }
        if ring.iter().any(|v| !positions.contains_key(v)) {
            return Err(invalid());
        }
        let mut layouts = Vec::with_capacity(choices.len());
        for choice in &choices {
            let mut ids: BTreeMap<usize, usize> =
                ring.iter().enumerate().map(|(i, &v)| (v, i)).collect();
            let mut points: Vec<Point64> = ring.iter().map(|v| positions[v]).collect();
            let mut polygons = Vec::new();
            let mut slots = Vec::new();
            for (i, (original, proposal, slot)) in pieces.iter().enumerate() {
                let (boundary, patch, faces) = if choice.contains(&i) {
                    proposal
                } else {
                    original
                };
                let mut local = Vec::with_capacity(patch.len());
                for (j, &p) in patch.iter().enumerate() {
                    local.push(match boundary.get(j) {
                        Some(&key) => *ids.entry(key).or_insert_with(|| {
                            points.push(positions[&key]);
                            points.len() - 1
                        }),
                        None => {
                            points.push(p);
                            points.len() - 1
                        }
                    });
                }
                polygons.extend(
                    faces
                        .iter()
                        .map(|f| f.iter().map(|&v| local[v]).collect::<Vec<_>>()),
                );
                slots.extend(std::iter::repeat_n(*slot, faces.len()));
            }
            layouts.push((points, polygons, slots));
        }
        Ok(layouts)
    })
    .map_err(|e: Error| e.into())
}

fn flat_cell(q: [Point64; 4]) -> bool {
    let n = cross(sub(q[1], q[0]), sub(q[2], q[0]));
    dot(n, sub(q[3], q[0])).abs() <= crate::reflection::MIRROR_DISTANCE * dot(n, n).sqrt()
        && (0..4).all(|k| {
            dot(
                n,
                cross(
                    sub(q[(k + 1) % 4], q[k]),
                    sub(q[(k + 2) % 4], q[(k + 1) % 4]),
                ),
            ) > 0.
        })
}

/// The first of the `missing` faces that no surface of `faces` in its slot covers, if any.
/// A convex planar quad represents the same surface with either diagonal.
pub(crate) fn material_diagonals(
    faces: Vec<(Vec<usize>, i32)>,
    missing: Vec<(Vec<usize>, i32)>,
    point: impl Fn(usize) -> Point64,
) -> Option<usize> {
    let flat = |a, b, c, d| {
        let mut quad = [[0.; 3]; 4];
        for (p, v) in quad.iter_mut().zip([a, b, c, d]) {
            *p = point(v);
        }
        flat_cell(quad)
    };
    let triangles = |face: &[usize]| -> Vec<[usize; 3]> {
        match *face {
            [a, b, c] => vec![[a, b, c]],
            [a, b, c, d] if flat(a, b, c, d) => vec![[a, b, c], [a, c, d]],
            _ => Vec::new(),
        }
    };
    let mut thirds = BTreeMap::<(usize, usize, i32), Vec<usize>>::new();
    for (face, slot) in faces {
        for tri in triangles(&face) {
            for i in 0..3 {
                let (a, b, c) = (tri[i], tri[(i + 1) % 3], tri[(i + 2) % 3]);
                thirds
                    .entry((a.min(b), a.max(b), slot))
                    .or_default()
                    .push(c);
            }
        }
    }
    for (index, (face, slot)) in missing.into_iter().enumerate() {
        let parts = triangles(&face);
        if parts.is_empty() {
            return Some(index);
        }
        for tri in parts {
            let mut covered = false;
            for i in 0..3 {
                let (a, b, c) = (tri[i], tri[(i + 1) % 3], tri[(i + 2) % 3]);
                let Some(ab) = thirds.get(&(a.min(b), a.max(b), slot)) else {
                    continue;
                };
                if ab.contains(&c) {
                    covered = true;
                    break;
                }
                let Some(bc) = thirds.get(&(b.min(c), b.max(c), slot)) else {
                    continue;
                };
                for &d in ab {
                    if !tri.contains(&d) && bc.contains(&d) && flat(a, b, c, d) {
                        covered = true;
                        break;
                    }
                }
                if covered {
                    break;
                }
            }
            if !covered {
                return Some(index);
            }
        }
    }
    None
}
pub(crate) fn edges(face: &[usize]) -> impl Iterator<Item = Edge> + '_ {
    face.iter()
        .copied()
        .zip(face.iter().copied().cycle().skip(1))
        .take(face.len())
}

type Domains = Vec<(Vec<usize>, Vec<usize>)>;

pub(crate) fn connected_domains(
    faces: &[Vec<usize>],
    labels: &[i32],
    budget: &Budget,
) -> Result<Domains, Error> {
    Ok(domain_loops(faces, labels, budget)?
        .into_iter()
        .map(|(members, mut loops)| {
            let rim = if loops.len() == 1 {
                loops.pop().unwrap()
            } else {
                Vec::new()
            };
            (members, rim)
        })
        .collect())
}

type DomainLoops = (Vec<usize>, Vec<Vec<usize>>);

pub(crate) fn domain_loops(
    faces: &[Vec<usize>],
    labels: &[i32],
    budget: &Budget,
) -> Result<Vec<DomainLoops>, Error> {
    budget.check()?;
    if faces.len() != labels.len() {
        return Err(Error::Invalid("Invalid material domain input"));
    }
    let mut owners = BTreeMap::<Edge, Vec<usize>>::new();
    for (i, f) in faces.iter().enumerate() {
        budget.check()?;
        if f.len() < 3 {
            return Err(Error::Invalid("Invalid material domain input"));
        }
        for (a, b) in edges(f) {
            owners.entry((a.min(b), a.max(b))).or_default().push(i);
        }
    }
    let mut seen = vec![false; faces.len()];
    let mut out = Vec::new();
    for first in 0..faces.len() {
        if seen[first] {
            continue;
        }
        seen[first] = true;
        let mut todo = vec![first];
        let mut members = Vec::new();
        let mut next = BTreeMap::new();
        let mut simple = true;
        while let Some(i) = todo.pop() {
            budget.check()?;
            members.push(i);
            for (a, b) in edges(&faces[i]) {
                let side = &owners[&(a.min(b), a.max(b))];
                if let [j, k] = side[..] {
                    let j = if j == i { k } else { j };
                    if labels[i] == labels[j] {
                        if !seen[j] {
                            seen[j] = true;
                            todo.push(j);
                        }
                        continue;
                    }
                }
                simple &= next.insert(a, b).is_none();
            }
        }
        let mut loops = Vec::new();
        while let Some(&start) = next.keys().next() {
            let mut ring = Vec::new();
            let mut v = start;
            while let Some(w) = next.remove(&v) {
                budget.check()?;
                ring.push(v);
                v = w;
            }
            simple &= v == start && ring.len() >= 3;
            loops.push(ring);
        }
        if !simple {
            loops.clear();
        }
        members.sort_unstable();
        out.push((members, loops));
    }
    Ok(out)
}

type Labeled = crate::material_crossings::Layout;
use crate::candidate_audit::{Link, Score as AuditScore};
pub(crate) use crate::fill_score::Rank as LayoutRank;
type Admitted = (usize, Geometry, bool, LayoutRank, Link);

#[allow(clippy::too_many_arguments)]
pub(crate) fn admitted_layout(
    py: Python<'_>,
    boundary: usize,
    layouts: Vec<Labeled>,
    parents: Vec<Vec<Link>>,
    outside: OutsideInput,
    seconds: Option<f64>,
    masks: Vec<u8>,
    tolerance: f64,
    target: Option<f64>,
    guide: Option<crate::physical_relax::GuideMesh>,
    fitted: Vec<usize>,
    exterior: LayoutBoundary<'_>,
    interval: Option<[f64; 2]>,
    seam_width: Option<f64>,
) -> PyResult<Admitted> {
    if !valid_seconds(seconds) {
        return Err(Error::Invalid("Invalid material time limit").into());
    }
    py.detach(move || -> Result<_, Error> {
        let budget = Budget::start(seconds);
        let ctx = OutsideContext::new(outside);
        let mut best = None;
        let source = crate::disk_input::RowSource::for_faces(exterior.source, exterior.replaced, &budget)?;
        let rating = |g: &Geometry, cost: f64, budget: &Budget| {
            let points = g.0.iter().map(|p| p.map(|x| x as f32)).collect::<Vec<_>>();
            source.rank(&points, &g.1, exterior.replaced.len(), target, cost, budget)
        };
        let record=|g:&Geometry,labels:&[i32],rank:LayoutRank,stage,inputs:Vec<Link>,flow:Option<crate::flow::Score>|{
            let input=crate::candidate_audit::Geometry::Precise(std::sync::Arc::new((boundary,g.0.clone(),g.1.clone())));
            let mut score=AuditScore::ranked(rank);
            if let Some(flow)=flow {score=score.flow(&flow);}
            if let Some([lo,hi])=interval {score=score.term("lower",lo).term("upper",hi);}
            budget.journal.record(stage,input,labels,score,inputs)
        };
        let score = |g: &Geometry, budget: &Budget| -> Result<_, Error> {
            let check = || budget.check();
            ctx.validate_candidate(g,&check)?;
            let flow=crate::flow::evaluate(g,&ctx.0,&ctx.1,&ctx.2,&check)?;
            Ok((rating(g, flow.cost(Default::default()), budget)?,flow))
        };
        let valid = |g: &Geometry, check_exterior: bool, budget: &Budget| {
            budget.check()?;
            let points: Vec<_> = g.0.iter().map(|p| p.map(|v| v as f32)).collect();
            for f in &g.1 {
                budget.check()?;
                let polygon: Vec<_> = f.iter().map(|&v| points[v]).collect();
                if !crate::face_checks::valid(&polygon) {
                    return Ok(false);
                }
            }
            // The initial join has already checked contacts. Edits invalidate that check.
            Ok(!check_exterior || (crate::band_intersection::valid(&points, &g.1, budget)?
                && exterior.clear(&points, &g.1, budget)?))
        };
        let trace = std::env::var_os("TOPOPATCH_TRACE_FILL_WORKFLOW").is_some();
        let mut longest_trial = 0.0_f64;
        let mut ranking_limited = false;
        let mut ordered = Vec::with_capacity(layouts.len());
        for (i, layout) in layouts.into_iter().enumerate() {
            if layout.1.len() != layout.2.len()
                || boundary > layout.0.len()
                || layout.1.is_empty()
                || layout.1.iter().flatten().any(|&v| v >= layout.0.len())
            {
                return Err(Error::Invalid("Invalid material layout"));
            }
            if let Some(maps) = crate::reflection::generated_maps(
                boundary, &layout.0,
                &layout.1,
                &masks,
                tolerance,
                budget.remaining(),
            )? {
                ordered.push((i, layout, maps));
            }
        }
        if ordered.is_empty() && !masks.is_empty() {
            return Err(Error::Reflection);
        }
        let count_error = |count: usize| target.map_or(0., |n| (count as f64/n).ln().abs());
        let mut ranked = Vec::with_capacity(ordered.len());
        for (i, layout, maps) in ordered {
            let error = count_error(layout.1.len());
            let mut seam = 0.;
            if let (Some(width), Some(target)) = (seam_width, target)
                && let Some((arcs, _)) = crate::material_crossings::arcs(
                    &layout.0, &layout.1, &layout.2, boundary, &budget,
                )?
            {
                let closed: Vec<_> = arcs.iter().filter(|(key, _)| key.2 == usize::MAX).collect();
                if !closed.is_empty() {
                    let seam_error = closed
                        .iter()
                        .map(|(_, p)| {
                            let perimeter = p
                                .windows(2)
                                .map(|w| distance(layout.0[w[0]], layout.0[w[1]]))
                                .sum::<f64>();
                            ((p.len() - 1) as f64 * width / perimeter.max(1e-12))
                                .ln()
                                .abs()
                        })
                        .sum::<f64>()
                        / closed.len() as f64;
                    let mut incidence = vec![0usize; layout.0.len()];
                    for f in &layout.1 {
                        for &v in f {
                            incidence[v] += 1;
                        }
                    }
                    let turns = incidence[boundary..]
                        .iter()
                        .map(|&n| n.abs_diff(4))
                        .sum::<usize>();
                    seam = seam_error + turns as f64 / layout.1.len() as f64;
                    if trace {eprintln!("material candidate {i} faces={} seam_counts={:?} target={target:.1} width={width:.5} turns={turns} error={error:.3}",layout.1.len(),closed.iter().map(|(_,p)|p.len()-1).collect::<Vec<_>>());}
                }
            }
            ranked.push((error, seam, i, layout, maps));
        }
        ranked.sort_by(|a, b| a.0.total_cmp(&b.0));
        let guide = guide.as_ref().map(|mesh| crate::physical_relax::guide(mesh, &budget)).transpose()?;
        let improve = |g: &mut Geometry, labels: &[i32], cost: &mut LayoutRank, link:&mut Link| -> Result<(), Error> {
            if let Some(surface) = &guide {
                let raw = crate::work_queue::Expanded::mapped(
                    boundary,
                    g.0.iter().map(|p| p.map(|x| x as f32)).collect(),
                    g.1.clone(),
                );
                let fixed = crate::disk_input::recovery::seam_vertices(&g.1, labels);
                let mut groups = BTreeMap::<i32, std::collections::BTreeSet<usize>>::new();
                for (face, &slot) in g.1.iter().zip(labels) {
                    budget.check()?;
                    groups.entry(slot).or_default().extend(
                        face.iter()
                            .copied()
                            .filter(|&v| v >= boundary && fixed.binary_search(&v).is_err()),
                    );
                }
                for corners_only in [true, false] {
                    let Ok(relaxed) = crate::physical_relax::smooth_passes(
                        &raw,
                        &masks,
                        tolerance,
                        &fixed,
                        &budget,
                        Some(surface),
                        corners_only,
                    )?
                    else {
                        continue;
                    };
                    for vertices in groups.values() {
                        let mut trial = g.clone();
                        for &i in vertices {
                            trial.0[i] = relaxed.input.1[i].map(f64::from);
                        }
                        let (value,flow) = score(&trial, &budget)?;
                        let evidence=record(&trial,labels,value,"material smoothing",vec![link.clone()],Some(flow));
                        if value < *cost && valid(&trial, true, &budget)? {
                            *link=evidence;
                            *g = trial;
                            *cost = value;
                        }
                    }
                }
            }
            Ok(())
        };
        // Keep directional misses available as reserves, but never let one
        // displace a fitting candidate inside the interval being searched.
        let key = |rank: LayoutRank, g: &Geometry| {
            let ratio = g.1.len() as f64 / exterior.replaced.len() as f64;
            let outside = interval.is_some_and(|[lo,hi]| !(lo<=ratio && ratio<hi));
            let excess = if crate::budget::current_refinement().1 { 0. } else { rank.excess };
            (excess, outside, rank.cost)
        };
        let mut crossed_join = false;
        for (_, seam, i, (points, faces, labels), maps) in ranked {
            // Leave time for another validation and the final mirror check.
            if best.is_some() && budget.remaining().is_some_and(|s| s < 3. * longest_trial) {
                ranking_limited = true;
                break;
            }
            let started = std::time::Instant::now();
            let mut g: Geometry = (points, faces);
            let assessment = (|| {
                if !exterior.join(&mut g.0, &mut g.1, &labels, &masks, &maps, &budget)?
                {
                    crossed_join = true;
                    if trace {
                        eprintln!("material layout {i} still crossed after joining");
                    }
                    return Ok(None);
                }
                if !valid(&g, false, &budget)? {
                    if trace {
                        eprintln!("material layout {i} refused after joining");
                    }
                    return Ok(None);
                }
                let (mut rank,flow) = score(&g, &budget)?;
                // Compare the best valid placement of each joined topology.
                let mut link=record(&g,&labels,rank,"material join",parents[i].clone(),Some(flow));
                match improve(&mut g, &labels, &mut rank,&mut link) {
                    Ok(()) | Err(Error::Solve(..)) => (),
                    Err(Error::Timeout) => ranking_limited = true,
                    Err(e) => return Err(e),
                }
                if seam!=0. {
                    rank=rank.adjusted(seam);
                    link=record(&g,&labels,rank,"seam spacing",vec![link],None);
                }
                if trace {
                    eprintln!("material scored {i} faces={} rank={rank:?}", g.1.len());
                }
                let order=key(rank,&g);
                link=budget.journal.rescore(&link,"material comparison",
                    AuditScore::ranked(rank).ordered([order.0,f64::from(order.1),order.2]));
                if best.as_ref().is_some_and(|(old, _, other, _, _, _)| order >= key(*old,other)) {
                    return Ok(None);
                }
                Ok(Some((rank, maps, link)))
            })();
            match assessment {
                Ok(Some((rank, maps, link))) => {
                    best = Some((rank, i, g, labels, maps,link));
                    // All generated density alternatives compete, even under First Found.
                    if crate::budget::current_refinement().1 && target.is_none() {
                        break;
                    }
                }
                // One alternative that cannot be scored leaves the others competing.
                Ok(None) | Err(Error::Solve(..)) => (),
                Err(Error::Timeout) if best.is_some() => {
                    ranking_limited = true;
                    break;
                }
                Err(e) => return Err(e),
            }
            longest_trial = longest_trial.max(started.elapsed().as_secs_f64());
        }
        let (mut cost, index, mut g, labels, maps,mut link) = best.ok_or(Error::Solve(
            if crossed_join {
                "No joined material fill passed the geometry checks. An attempted fill crossed itself or intersected faces outside the patch."
            } else {
                "The tested fills could not be joined along the material boundaries."
            },
            0,
        ))?;
        if ranking_limited {
            return Ok((index, g, true, cost,link));
        }
        if fitted.contains(&index) || target.is_some() {
            return Ok((index, g, false, cost,link));
        }
        // Leave time for the caller to validate and publish this feasible layout.
        let budget = Budget::start(
            seconds
                .zip(budget.remaining())
                .map(|(total, left)| left - (2. * (total - left)).min(left * 0.5)),
        );
        let setup = || -> Result<_, Error> {
            let mut owners = BTreeMap::<Edge, Vec<i32>>::new();
            let mut incident = vec![Vec::new(); g.0.len()];
            for (f, poly) in g.1.iter().enumerate() {
                budget.check()?;
                for (a, b) in edges(poly) {
                    owners
                        .entry((a.min(b), a.max(b)))
                        .or_default()
                        .push(labels[f]);
                    incident[a].push(f);
                }
            }
            let mut seam = BTreeMap::<usize, Vec<usize>>::new();
            for ((a, b), ls) in owners {
                budget.check()?;
                if ls.len() == 2 && ls[0] != ls[1] {
                    seam.entry(a).or_default().push(b);
                    seam.entry(b).or_default().push(a);
                }
            }
            Ok((incident, seam))
        };
        let (incident, seam) = match setup() {
            Ok(value) => value,
            Err(Error::Timeout) => return Ok((index, g, true, cost,link)),
            Err(e) => return Err(e),
        };
        let source = g.0.clone();
        let position_order =
            |a: usize, b: usize| crate::vector::point_cmp(&source[a], &source[b]).then(a.cmp(&b));
        let mut winner = g.0.clone();
        let refined = (|| -> Result<(), Error> {
            let mut arcs = Vec::new();
            for (&v, neighbors) in &seam {
                budget.check()?;
                if maps.iter().any(|map| position_order(map[v], v).is_lt())
                    || v < boundary
                    || neighbors.len() != 2
                    || incident[v].len() != 4
                {
                    continue;
                }
                let mut ends = [neighbors[0], neighbors[1]];
                ends.sort_by(|a, b| position_order(*a, *b));
                let [a, b] = ends;
                let left = distance(source[v], source[a]);
                let right = distance(source[v], source[b]);
                let imbalance = (left - right).abs() / (left + right).max(1e-15);
                arcs.push((imbalance, v, a, b));
            }
            arcs.sort_by(|a, b| b.0.total_cmp(&a.0).then_with(|| position_order(a.1, b.1)));
            // Compare the complete joined geometry. Retain two partial proposals in
            // each direction, and always include unchanged seam placement.
            let seam_score = (!arcs.is_empty())
                .then(|| crate::flow::SeamScore::new(&ctx, &g, &budget))
                .transpose()?;
            let base_cost = cost;
            let base_link=link.clone();
            for reverse in [false, true].into_iter().filter(|_| !arcs.is_empty()) {
                let mut beam = vec![(base_cost, source.clone(),base_link.clone())];
                let mut attempts = 0;
                for step in 0..arcs.len() {
                    budget.check()?;
                    let (_, v, a, b) = arcs[if reverse { arcs.len() - 1 - step } else { step }];
                    let mut choices = beam.clone();
                    for (_, current,parent) in &beam {
                        for target in [a, b] {
                            if attempts >= 48 {
                                break;
                            }
                            let orbit: BTreeMap<_, _> = std::iter::once((v, target))
                                .chain(maps.iter().map(|map| (map[v], map[target])))
                                .collect();
                            if orbit.get(&v) != Some(&target)
                                || maps
                                    .iter()
                                    .any(|map| orbit.get(&map[v]) != Some(&map[target]))
                            {
                                continue;
                            }
                            g.0.clone_from(current);
                            let mut safe = true;
                            let mut fraction = 0.25_f64;
                            for (&vertex, &toward) in &orbit {
                                let Some(ns) = seam.get(&vertex) else {
                                    safe = false;
                                    break;
                                };
                                if vertex < boundary
                                    || ns.len() != 2
                                    || incident[vertex].len() != 4
                                    || !ns.contains(&toward)
                                    || ns
                                        .iter()
                                        .any(|n| orbit.contains_key(n) || current[*n] != source[*n])
                                {
                                    safe = false;
                                    break;
                                }
                                let other = if ns[0] == toward { ns[1] } else { ns[0] };
                                let base = source[vertex];
                                let direction = sub(source[toward], base);
                                let prev = sub(base, source[other]);
                                let l = distance(base, source[other]);
                                let len = distance(base, source[toward]);
                                if l.min(len) <= 1e-15 {
                                    safe = false;
                                    break;
                                }
                                // Match the old corner to the new chord at its proportional
                                // arc length. Linear interpolation bounds both subsegments.
                                let kink =
                                    distance(direction.map(|v| v / len), prev.map(|v| v / l));
                                if kink > 0. {
                                    fraction = fraction.min(0.01 * (l + len) / (len * kink));
                                }
                            }
                            if !safe {
                                continue;
                            }
                            for (&vertex, &toward) in &orbit {
                                g.0[vertex] = std::array::from_fn(|k| {
                                    source[vertex][k]
                                        + fraction * (source[toward][k] - source[vertex][k])
                                });
                            }
                            attempts += 1;
                            if !orbit.keys().flat_map(|v| &incident[*v]).all(|&f| {
                                let poly = &g.1[f];
                                (0..poly.len()).all(|j| {
                                    let n = |coords: &[Point64]| {
                                        let c = coords[poly[j]];
                                        cross(
                                            sub(coords[poly[(j + 1) % poly.len()]], c),
                                            sub(coords[poly[(j + poly.len() - 1) % poly.len()]], c),
                                        )
                                    };
                                    dot(n(&source), n(&g.0)) > 0.
                                })
                            }) {
                                continue;
                            }
                            let value = seam_score
                                .as_ref()
                                .unwrap()
                                .cost(&ctx, &g, &source, &budget)?;
                            let value = rating(&g, value, &budget)?;
                            let evidence=record(&g,&labels,value,"seam movement",vec![parent.clone()],None);
                            if choices
                                .iter()
                                .filter(|candidate| candidate.0 <= value)
                                .take(2)
                                .count()
                                == 2
                            {
                                continue;
                            }
                            if !valid(&g, true, &budget)? {
                                continue;
                            }
                            if value < cost {
                                cost = value;
                                link=evidence.clone();
                                winner.clone_from(&g.0);
                            }
                            choices.push((value, g.0.clone(),evidence));
                        }
                    }
                    choices.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap_or(std::cmp::Ordering::Equal));
                    choices.truncate(2);
                    beam = choices;
                    if attempts >= 48 {
                        break;
                    }
                }
            }

            Ok(())
        })();
        let limited = match refined {
            Ok(()) => false,
            Err(Error::Timeout) => true,
            Err(e) => return Err(e),
        };
        Ok((index, (winner, g.1), limited || ranking_limited, cost,link))
    })
    .map_err(Into::into)
}

pub(crate) fn material_reflect(
    mut points: Vec<Point64>,
    mut faces: Vec<Vec<usize>>,
    mask: u8,
) -> Geometry {
    for point in &mut points {
        for (axis, value) in point.iter_mut().enumerate() {
            if mask & (1 << axis) != 0 {
                *value = -*value;
            }
        }
    }
    if mask.count_ones() % 2 == 1 {
        for face in &mut faces {
            if let Some(tail) = face.get_mut(1..) {
                tail.reverse();
            }
        }
    }
    (points, faces)
}
