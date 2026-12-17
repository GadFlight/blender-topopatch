// SPDX-License-Identifier: CC0-1.0
//! Bounded enclosure races and selected source regions over one retained context.
use super::{Problem, RegionContext, boundary};
use crate::{
    budget::Budget,
    vector::{cross, mathutils_dot, sub},
};
use std::collections::{BTreeMap, BTreeSet, HashMap, VecDeque};
type Region = (Vec<usize>, BTreeSet<usize>);
type Enclosure = (BTreeSet<usize>, BTreeSet<usize>);
pub(super) type Resolved = Vec<(Vec<usize>, Vec<usize>)>;

pub(super) fn smallest(
    ctx: &RegionContext,
    edge: usize,
    barriers: &BTreeSet<usize>,
    budget: &Budget,
) -> Result<Option<Enclosure>, Problem> {
    ctx.prepare(budget)?;
    let seeds: Vec<_> = ctx
        .linked(edge)
        .iter()
        .filter(|&&f| ctx.flags.hidden_faces[f as usize] == 0)
        .map(|&f| f as usize)
        .collect();
    let mut queues: Vec<_> = seeds.iter().map(|&f| VecDeque::from([f])).collect();
    let mut visited: Vec<_> = seeds.iter().map(|&f| BTreeSet::from([f])).collect();
    let mut best = None;
    let mut score = None;
    while queues.iter().any(|q| !q.is_empty()) {
        budget.check()?;
        for (queue, faces) in queues.iter_mut().zip(&mut visited) {
            let Some(f) = queue.pop_front() else { continue };
            if score.is_some_and(|(count, _)| faces.len() > count) {
                queue.clear();
                continue;
            }
            for &e in ctx.face_edges(f) {
                if barriers.contains(&(e as usize)) || ctx.flags.hidden_edges[e as usize] != 0 {
                    continue;
                }
                for &other in ctx.linked(e as usize) {
                    let other = other as usize;
                    if ctx.flags.hidden_faces[other] == 0 && faces.insert(other) {
                        queue.push_back(other);
                    }
                }
            }
            if queue.is_empty() {
                let candidate = (faces.len(), *faces.first().unwrap());
                if let Some(boundary) = closed(ctx, faces, barriers, false, budget)?
                    && score.is_none_or(|old| candidate < old)
                {
                    best = Some((faces.clone(), boundary));
                    score = Some(candidate);
                }
            }
        }
    }
    Ok(best)
}

pub(super) fn closed(
    ctx: &RegionContext,
    faces: &BTreeSet<usize>,
    barriers: &BTreeSet<usize>,
    allow_hidden: bool,
    budget: &Budget,
) -> Result<Option<BTreeSet<usize>>, Problem> {
    if faces.is_empty() {
        return Ok(None);
    }
    let mut counts = BTreeMap::new();
    for &f in faces {
        budget.check()?;
        for &e in ctx.face_edges(f) {
            *counts.entry(e as usize).or_insert(0usize) += 1;
        }
    }
    if counts.keys().any(|&e| {
        ctx.linked(e).len() > 2
            || !allow_hidden
                && ctx
                    .linked(e)
                    .iter()
                    .any(|&f| ctx.flags.hidden_faces[f as usize] != 0)
    }) {
        return Ok(None);
    }
    let boundary: BTreeSet<_> = counts
        .into_iter()
        .filter_map(|(e, n)| (ctx.linked(e).len() == 1 || n < ctx.linked(e).len()).then_some(e))
        .collect();
    if boundary.is_empty()
        || !boundary.is_subset(barriers)
        || boundary.iter().any(|&e| ctx.flags.hidden_edges[e] != 0)
    {
        return Ok(None);
    }
    let mut neighbors: BTreeMap<usize, Vec<usize>> = BTreeMap::new();
    for &e in &boundary {
        let [a, b] = ctx.ends(e);
        neighbors.entry(a).or_default().push(b);
        neighbors.entry(b).or_default().push(a);
    }
    if neighbors.values().any(|n| n.len() != 2) {
        return Ok(None);
    }
    let mut reached = BTreeSet::new();
    let mut pending = vec![*neighbors.keys().next().unwrap()];
    while let Some(v) = pending.pop() {
        budget.check()?;
        if reached.insert(v) {
            pending.extend(&neighbors[&v]);
        }
    }
    Ok((reached.len() == neighbors.len()).then_some(boundary))
}
pub(super) struct Floods {
    queues: Vec<VecDeque<usize>>,
    visited: Vec<BTreeSet<usize>>,
    claimed: HashMap<usize, usize>,
    side: usize,
    ended: bool,
}
impl Floods {
    pub(super) fn new(ctx: &RegionContext, edge: usize) -> Self {
        let mut seeds: Vec<_> = ctx
            .linked(edge)
            .iter()
            .filter(|&&f| ctx.flags.hidden_faces[f as usize] == 0)
            .map(|&f| f as usize)
            .collect();
        seeds.sort_unstable();
        Self {
            queues: seeds.iter().map(|&f| VecDeque::from([f])).collect(),
            visited: seeds.iter().map(|&f| BTreeSet::from([f])).collect(),
            claimed: seeds.iter().enumerate().map(|(s, &f)| (f, s)).collect(),
            side: 0,
            ended: false,
        }
    }
    pub(super) fn next(
        &mut self,
        ctx: &RegionContext,
        barriers: &BTreeSet<usize>,
        budget: &Budget,
    ) -> Result<Option<BTreeSet<usize>>, Problem> {
        if self.queues.is_empty() {
            return Ok(None);
        }
        while !self.ended && self.queues.iter().any(|q| !q.is_empty()) {
            budget.check()?;
            let side = self.side;
            self.side = (side + 1) % self.queues.len();
            let Some(f) = self.queues[side].pop_front() else {
                continue;
            };
            for &e in ctx.face_edges(f) {
                let e = e as usize;
                if barriers.contains(&e) || ctx.flags.hidden_edges[e] != 0 {
                    continue;
                }
                for &other in ctx.linked(e) {
                    let other = other as usize;
                    if ctx.flags.hidden_faces[other] != 0 || self.visited[side].contains(&other) {
                        continue;
                    }
                    if *self.claimed.entry(other).or_insert(side) != side {
                        self.ended = true;
                        return Ok(None);
                    }
                    self.visited[side].insert(other);
                    self.queues[side].push_back(other);
                }
            }
            if self.queues[side].is_empty() {
                return Ok(Some(self.visited[side].clone()));
            }
        }
        Ok(None)
    }
}
#[allow(clippy::too_many_arguments)]
pub(super) fn enclosed(
    ctx: &RegionContext,
    edge: usize,
    barriers: &BTreeSet<usize>,
    holes: bool,
    hidden: bool,
    raise_rejection: bool,
    expand: bool,
    budget: &Budget,
) -> Result<Option<Enclosure>, Problem> {
    let mut rejection = None;
    let mut floods = Floods::new(ctx, edge);
    while let Some(mut faces) = floods.next(ctx, barriers, budget)? {
        if let Some(boundary) = closed(ctx, &faces, barriers, hidden, budget)? {
            return Ok(Some((faces, boundary)));
        }
        if holes {
            match boundary::resolve(
                ctx,
                &mut faces,
                true,
                expand,
                hidden,
                Some(barriers),
                budget,
            ) {
                Ok(ring) => {
                    let boundary = ctx.ring_edges(&ring, &ctx.facts(&faces, budget)?.edges);
                    if boundary.is_subset(barriers) {
                        return Ok(Some((faces, boundary)));
                    }
                }
                Err(Problem::Calculation(error)) => return Err(error.into()),
                Err(problem) => {
                    if rejection.is_none() {
                        rejection = Some(problem);
                    }
                }
            }
        }
    }
    if raise_rejection && let Some(problem) = rejection {
        return Err(problem);
    }
    Ok(None)
}
pub(super) fn edge_components(
    ctx: &RegionContext,
    edges: BTreeSet<usize>,
    budget: &Budget,
) -> Result<Vec<BTreeSet<usize>>, Problem> {
    let mut neighbors: BTreeMap<usize, Vec<usize>> = BTreeMap::new();
    for &e in &edges {
        for v in ctx.ends(e) {
            neighbors.entry(v).or_default().push(e);
        }
    }
    let mut pending = edges;
    let mut result = Vec::new();
    while let Some(&seed) = pending.first() {
        let mut reached = BTreeSet::from([seed]);
        let mut stack = vec![seed];
        pending.remove(&seed);
        while let Some(e) = stack.pop() {
            budget.check()?;
            for v in ctx.ends(e) {
                for &other in &neighbors[&v] {
                    if pending.remove(&other) {
                        reached.insert(other);
                        stack.push(other);
                    }
                }
            }
        }
        result.push(reached);
    }
    Ok(result)
}
pub(super) fn open_rim(
    ctx: &RegionContext,
    edges: &BTreeSet<usize>,
    budget: &Budget,
) -> Result<Option<Region>, Problem> {
    if edges.iter().any(|&e| {
        !(1..=2).contains(&ctx.linked(e).len())
            || ctx
                .linked(e)
                .iter()
                .any(|&f| ctx.flags.hidden_faces[f as usize] != 0)
    }) {
        return Ok(None);
    }
    let mut neighbors: BTreeMap<usize, Vec<usize>> = BTreeMap::new();
    let mut lookup = BTreeMap::new();
    for &e in edges {
        let [a, b] = ctx.ends(e);
        neighbors.entry(a).or_default().push(b);
        neighbors.entry(b).or_default().push(a);
        lookup.insert(crate::vector::edge(a, b), e);
    }
    // Duplicate or self-loop edges give a vertex two equal neighbours.
    if neighbors.is_empty() || neighbors.values().any(|n| n.len() != 2 || n[0] == n[1]) {
        return Ok(None);
    }
    let start = *neighbors.keys().next().unwrap();
    let mut ring = vec![start];
    let (mut previous, mut current) = (start, *neighbors[&start].iter().min().unwrap());
    while current != start {
        budget.check()?;
        ring.push(current);
        let next = *neighbors[&current]
            .iter()
            .find(|&&v| v != previous)
            .unwrap();
        previous = current;
        current = next;
    }
    if ring.len() != edges.len() {
        return Ok(None);
    }
    let normal = boundary::area(ctx, &ring);
    let center =
        |f: usize| crate::vector::mean(ctx.corners(f).iter().map(|&v| ctx.point(v as usize)));
    let vote = |a: usize, b: usize, f: usize| {
        mathutils_dot(
            cross(
                sub(ctx.point(b), ctx.point(a)),
                sub(center(f), ctx.point(a)),
            ),
            normal,
        )
    };
    let first = lookup[&crate::vector::edge(ring[0], ring[1])];
    if edges.iter().all(|&e| ctx.linked(e).len() == 1) {
        // The missing side is determined by mesh winding even on a folded rim.
        let outside = edges
            .iter()
            .flat_map(|&e| ctx.linked(e).iter().map(|&f| f as usize))
            .collect();
        if ctx.winds_with(&ring, &outside, first) {
            ring[1..].reverse();
        }
        return Ok(Some((ring, BTreeSet::new())));
    }
    let (mut inside, mut outside) = (BTreeSet::new(), BTreeSet::new());
    let mut missing = false;
    for i in 0..ring.len() {
        budget.check()?;
        let (a, b) = (ring[i], ring[(i + 1) % ring.len()]);
        let linked = ctx.linked(lookup[&crate::vector::edge(a, b)]);
        let mut inward = Vec::new();
        let mut outward = Vec::new();
        for &f in linked {
            let f = f as usize;
            let value = vote(a, b, f);
            if value > 0. {
                inward.push(f);
            } else if value < 0. {
                outward.push(f);
            }
        }
        if outward.len() != 1 || inward.len() + outward.len() != linked.len() {
            return Ok(None);
        }
        missing |= inward.is_empty();
        inside.extend(inward);
        outside.extend(outward);
    }
    if !missing {
        return Ok(None);
    }
    let mut reaches_outside = !inside.is_disjoint(&outside);
    let mut pending: Vec<_> = inside.iter().copied().collect();
    while let Some(f) = pending.pop() {
        budget.check()?;
        if ctx.flags.hidden_faces[f] != 0
            || ctx
                .corners(f)
                .iter()
                .any(|&v| ctx.flags.hidden_vertices[v as usize] != 0)
            || ctx
                .face_edges(f)
                .iter()
                .any(|&e| ctx.flags.hidden_edges[e as usize] != 0)
        {
            return Err(Problem::vertices(
                "Following the selected border reached hidden geometry. Show Problem Vertices marks the affected face corners. Reveal the faces with Alt+H if you want to include them.",
                ctx.corners(f).iter().map(|&v| v as usize),
            ));
        }
        let junctions: BTreeSet<_> = ctx
            .face_edges(f)
            .iter()
            .map(|&e| e as usize)
            .filter(|&e| ctx.linked(e).len() > 2)
            .flat_map(|e| ctx.ends(e))
            .collect();
        if !junctions.is_empty() {
            return Err(Problem::vertices(
                "More than two faces meet at an edge beyond the selected border. Show Problem Vertices marks the edge ends. Select the faces you want to replace.",
                junctions,
            ));
        }
        for &e in ctx.face_edges(f) {
            if !edges.contains(&(e as usize)) {
                for &other in ctx.linked(e as usize) {
                    if inside.insert(other as usize) {
                        reaches_outside |= outside.contains(&(other as usize));
                        pending.push(other as usize);
                    }
                }
            }
        }
        if reaches_outside {
            return Err(Problem::message(
                "Following the selected border reached faces on both sides. Select the faces you want to replace.",
            ));
        }
    }
    if ctx.winds_with(&ring, &outside, first) {
        ring[1..].reverse();
    }
    Ok(Some((ring, inside)))
}

pub(super) fn selected(
    ctx: &RegionContext,
    holes: bool,
    hidden: bool,
    expand: bool,
    budget: &Budget,
) -> Result<Resolved, Problem> {
    ctx.prepare(budget)?;
    let edges = (0..ctx.flags.hidden_edges.len())
        .filter(|&e| {
            ctx.flags.selected_edges[e] != 0
                && ctx.flags.hidden_edges[e] == 0
                && ctx
                    .ends(e)
                    .iter()
                    .all(|&v| ctx.flags.hidden_vertices[v] == 0)
        })
        .collect();
    let mut regions = Vec::new();
    for component in edge_components(ctx, edges, budget)? {
        budget.check()?;
        let linked: BTreeSet<_> = component
            .iter()
            .flat_map(|&e| ctx.linked(e).iter().map(|&f| f as usize))
            .collect();
        if linked.is_empty() {
            continue;
        }
        let mut faces: BTreeSet<_> = linked
            .into_iter()
            .filter(|&f| ctx.flags.selected_faces[f] != 0 && ctx.flags.hidden_faces[f] == 0)
            .collect();
        if !faces.is_empty() {
            let facts = ctx.facts(&faces, budget)?;
            if let Some(&edge) = component.difference(&facts.edges).next()
                && let Some((extra, _)) =
                    enclosed(ctx, edge, &component, holes, hidden, false, expand, budget)?
            {
                faces.extend(extra);
            }
        }
        if faces.is_empty() {
            if !hidden {
                ctx.require_visible(component.iter().flat_map(|&e| ctx.ends(e)), budget)?;
            }
            if holes && let Some(region) = open_rim(ctx, &component, budget)? {
                regions.push(region);
                continue;
            }
            let enclosed = enclosed(
                ctx,
                *component.first().unwrap(),
                &component,
                holes,
                hidden,
                true,
                expand,
                budget,
            )?;
            let Some((interior, boundary)) = enclosed.filter(|(_, b)| *b == component) else {
                return Err(Problem::message(
                    "The selected border does not identify one enclosed repair area: it is open or branches, or the faces inside it meet hidden geometry or an edge shared by more than two faces. Select the faces to repair, or complete the border around them.",
                ));
            };
            let _ = boundary;
            faces = interior;
        }
        for mut component_faces in ctx.components(&faces, budget)? {
            let ring = boundary::resolve(
                ctx,
                &mut component_faces,
                holes,
                expand,
                hidden,
                Some(&component),
                budget,
            )?;
            regions.push((ring, component_faces));
        }
    }
    if regions.is_empty() {
        return Err(Problem::message(
            "Select the faces to use or select the edges of a closed border.",
        ));
    }
    let mut merged: Vec<Region> = Vec::new();
    for (mut ring, mut faces) in regions {
        let mut overlapping = merged.iter().any(|(_, f)| !f.is_disjoint(&faces));
        if overlapping && !holes {
            return Err(Problem::message(
                "The selected borders enclose overlapping or nested patches. Rebuilding them separately would replace the same faces twice. Select their faces as one area if they should be repaired together.",
            ));
        }
        while overlapping {
            let mut kept = Vec::new();
            for (r, f) in merged {
                if !f.is_disjoint(&faces) {
                    faces.extend(f);
                } else {
                    kept.push((r, f));
                }
            }
            merged = kept;
            ring = boundary::resolve(ctx, &mut faces, true, expand, hidden, None, budget)?;
            overlapping = merged.iter().any(|(_, f)| !f.is_disjoint(&faces));
        }
        merged.push((ring, faces));
    }
    Ok(merged
        .into_iter()
        .map(|(r, f)| (r, f.into_iter().collect()))
        .collect())
}
