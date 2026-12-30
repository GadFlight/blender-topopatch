// SPDX-License-Identifier: CC0-1.0
//! Bounded enclosure races and selected source regions over one retained context.
use crate::region_context::{Problem, RegionContext, RegionFaces, boundary};
use crate::{
    budget::Budget,
    vector::{cross, mathutils_dot, sub},
};
use std::collections::{BTreeMap, BTreeSet, HashMap, VecDeque};
/// Faces enclosed by barrier edges and the border edges that close them.
pub struct Enclosure {
    pub faces: BTreeSet<usize>,
    pub boundary: BTreeSet<usize>,
}
pub type Resolved = Vec<crate::region_context::route::Region>;

/// The order of enclosures in `smallest`, by field order: fewer faces, then the lower
/// first face.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
struct Smallest {
    count: usize,
    first: usize,
}

pub fn smallest(
    ctx: &RegionContext,
    edge: usize,
    barriers: &BTreeSet<usize>,
    budget: &Budget,
) -> Result<Option<Enclosure>, Problem> {
    ctx.prepare(budget)?;
    let seeds: Vec<_> = ctx
        .linked(edge)
        .iter()
        .filter(|&&f| ctx.flags.hidden.faces[f as usize] == 0)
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
            if score.is_some_and(|score: Smallest| faces.len() > score.count) {
                queue.clear();
                continue;
            }
            for &e in ctx.face_edges(f) {
                if barriers.contains(&(e as usize)) || ctx.flags.hidden.edges[e as usize] != 0 {
                    continue;
                }
                for &other in ctx.linked(e as usize) {
                    let other = other as usize;
                    if ctx.flags.hidden.faces[other] == 0 && faces.insert(other) {
                        queue.push_back(other);
                    }
                }
            }
            if queue.is_empty() {
                let candidate = Smallest {
                    count: faces.len(),
                    first: *faces.first().unwrap(),
                };
                if let Some(boundary) = closed(ctx, faces, barriers, false, budget)?
                    && score.is_none_or(|old| candidate < old)
                {
                    best = Some(Enclosure {
                        faces: faces.clone(),
                        boundary,
                    });
                    score = Some(candidate);
                }
            }
        }
    }
    Ok(best)
}

pub fn closed(
    ctx: &RegionContext,
    faces: &BTreeSet<usize>,
    barriers: &BTreeSet<usize>,
    allow_hidden: bool,
    budget: &Budget,
) -> Result<Option<BTreeSet<usize>>, Problem> {
    let Some(boundary) = border(ctx, faces, barriers, allow_hidden, budget)? else {
        return Ok(None);
    };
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

/// The border edges of `faces`, when they are visible and all belong to `barriers`.
pub fn border(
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
                    .any(|&f| ctx.flags.hidden.faces[f as usize] != 0)
    }) {
        return Ok(None);
    }
    let boundary: BTreeSet<_> = counts
        .into_iter()
        .filter_map(|(e, n)| (ctx.linked(e).len() == 1 || n < ctx.linked(e).len()).then_some(e))
        .collect();
    if boundary.is_empty()
        || !boundary.is_subset(barriers)
        || boundary.iter().any(|&e| ctx.flags.hidden.edges[e] != 0)
    {
        return Ok(None);
    }
    Ok(Some(boundary))
}
pub struct Floods {
    queues: Vec<VecDeque<usize>>,
    visited: Vec<BTreeSet<usize>>,
    claimed: HashMap<usize, usize>,
    side: usize,
    ended: bool,
}
impl Floods {
    pub fn new(ctx: &RegionContext, edge: usize) -> Self {
        let mut seeds: Vec<_> = ctx
            .linked(edge)
            .iter()
            .filter(|&&f| ctx.flags.hidden.faces[f as usize] == 0)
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
    pub fn next(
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
                if barriers.contains(&e) || ctx.flags.hidden.edges[e] != 0 {
                    continue;
                }
                for &other in ctx.linked(e) {
                    let other = other as usize;
                    if ctx.flags.hidden.faces[other] != 0 || self.visited[side].contains(&other) {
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
/// The smaller set of faces with `rim` on its border and nothing beyond its other borders, even
/// when stray faces keep it from being a patch.
pub fn within(
    ctx: &RegionContext,
    rim: &BTreeSet<usize>,
    budget: &Budget,
) -> Result<Option<BTreeSet<usize>>, Problem> {
    let Some(&edge) = rim.first() else {
        return Ok(None);
    };
    let mut floods = Floods::new(ctx, edge);
    while let Some(faces) = floods.next(ctx, rim, budget)? {
        let boundary = ctx.facts(&faces, budget)?.boundary;
        if rim.is_subset(&boundary) && boundary.difference(rim).all(|&e| ctx.linked(e).len() == 1) {
            return Ok(Some(faces));
        }
    }
    Ok(None)
}
#[allow(clippy::too_many_arguments)]
pub fn enclosed(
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
            return Ok(Some(Enclosure { faces, boundary }));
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
                        return Ok(Some(Enclosure { faces, boundary }));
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
pub fn edge_components(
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
    Ok(crate::region_context::groups(edges, budget, |e, reach| {
        for v in ctx.ends(e) {
            neighbors[&v].iter().copied().for_each(&mut *reach);
        }
    })?)
}
pub fn open_rim(
    ctx: &RegionContext,
    edges: &BTreeSet<usize>,
    budget: &Budget,
) -> Result<Option<RegionFaces>, Problem> {
    if edges.iter().any(|&e| {
        !(1..=2).contains(&ctx.linked(e).len())
            || ctx
                .linked(e)
                .iter()
                .any(|&f| ctx.flags.hidden.faces[f as usize] != 0)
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
    if edges.iter().all(|&e| ctx.linked(e).len() == 1) {
        // The missing side is determined by mesh winding even on a folded rim.
        let outside = edges
            .iter()
            .flat_map(|&e| ctx.linked(e).iter().map(|&f| f as usize))
            .collect();
        if ctx.winds_with(&ring, &outside) {
            ring[1..].reverse();
        }
        return Ok(Some(RegionFaces {
            ring,
            faces: BTreeSet::new(),
        }));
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
        if ctx.flags.hidden.faces[f] != 0
            || ctx
                .corners(f)
                .iter()
                .any(|&v| ctx.flags.hidden.vertices[v as usize] != 0)
            || ctx
                .face_edges(f)
                .iter()
                .any(|&e| ctx.flags.hidden.edges[e as usize] != 0)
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
    if ctx.winds_with(&ring, &outside) {
        ring[1..].reverse();
    }
    Ok(Some(RegionFaces {
        ring,
        faces: inside,
    }))
}

/// A coordinate circle can include an omitted disk made entirely of
/// vertices it already owns. Leave the selection and all faces unchanged.
fn include_caps(
    ctx: &RegionContext,
    faces: &mut BTreeSet<usize>,
    budget: &Budget,
) -> Result<(), Problem> {
    let boundary = ctx.facts(faces, budget)?.boundary;
    let rings = boundary::trace(&ctx.mesh.topology, &boundary).rings;
    if rings.len() < 2 {
        return Ok(());
    }
    let mut additions = BTreeSet::new();
    let mut remaining = rings.len();
    for ring in rings {
        budget.check()?;
        let vertices: BTreeSet<_> = ring.into_iter().collect();
        let mut cap = BTreeSet::new();
        for &v in &vertices {
            budget.check()?;
            for &f in ctx.mesh.vertex_face_rows(v) {
                let f = f as usize;
                if !faces.contains(&f)
                    && ctx.flags.selected.faces[f] == 0
                    && ctx
                        .corners(f)
                        .iter()
                        .all(|&i| vertices.contains(&(i as usize)))
                {
                    cap.insert(f);
                }
            }
        }
        if cap.is_empty() {
            continue;
        }
        let facts = ctx.facts(&cap, budget)?;
        if facts.vertices == vertices
            && facts.boundary.len() == vertices.len()
            && facts.boundary.is_subset(&boundary)
            && vertices.len() + cap.len() == facts.edges.len() + 1
            && facts.edges.iter().all(|&e| ctx.linked(e).len() == 2)
            && ctx.components(&cap, budget)?.len() == 1
        {
            additions.extend(cap);
            remaining -= 1;
        }
    }
    if remaining == 1 {
        faces.extend(additions);
    }
    Ok(())
}

/// The faces of the largest patch a fill resolves from the selection, or none when it
/// resolves to one patch or is refused for another reason
/// (`batch_region_input.largest_region`).
pub fn largest_region(ctx: &RegionContext, budget: &Budget) -> Result<Vec<usize>, Problem> {
    let resolved = (|| -> Result<Vec<BTreeSet<usize>>, Problem> {
        Ok(
            match crate::region_bands::selected(ctx, budget, true)?.bands {
                Some(bands) => bands
                    .into_iter()
                    .map(|band| band.faces.into_iter().collect())
                    .collect(),
                None => selected(ctx, true, false, true, budget)?
                    .into_iter()
                    .map(|region| region.faces.into_iter().collect())
                    .collect(),
            },
        )
    })();
    let mut patches = match resolved {
        Ok(patches) => patches,
        // Bands beside single-border patches: the selected faces already separate them.
        Err(Problem::SeparatePatches { .. }) => {
            let faces = (0..ctx.flags.selected.faces.len())
                .filter(|&f| ctx.flags.selected.faces[f] != 0 && ctx.flags.hidden.faces[f] == 0)
                .collect();
            ctx.components(&faces, budget)?
        }
        Err(problem) if problem.is_solve() => return Ok(Vec::new()),
        Err(problem) => return Err(problem),
    };
    if patches.len() < 2 {
        return Ok(Vec::new());
    }
    Ok(crate::region_context::largest_patch(&patches)
        .map(|i| patches.swap_remove(i).into_iter().collect())
        .unwrap_or_default())
}

pub fn selected(
    ctx: &RegionContext,
    holes: bool,
    hidden: bool,
    expand: bool,
    budget: &Budget,
) -> Result<Resolved, Problem> {
    resolve(ctx, holes, hidden, expand, false, budget)
}

pub fn coordinate_circle(ctx: &RegionContext, budget: &Budget) -> Result<Resolved, Problem> {
    resolve(ctx, false, false, true, true, budget)
}

fn resolve(
    ctx: &RegionContext,
    holes: bool,
    hidden: bool,
    expand: bool,
    coordinate_circle: bool,
    budget: &Budget,
) -> Result<Resolved, Problem> {
    ctx.prepare(budget)?;
    let edges = (0..ctx.flags.hidden.edges.len())
        .filter(|&e| {
            ctx.flags.selected.edges[e] != 0
                && ctx.flags.hidden.edges[e] == 0
                && ctx
                    .ends(e)
                    .iter()
                    .all(|&v| ctx.flags.hidden.vertices[v] == 0)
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
            .filter(|&f| ctx.flags.selected.faces[f] != 0 && ctx.flags.hidden.faces[f] == 0)
            .collect();
        if !faces.is_empty() {
            let facts = ctx.facts(&faces, budget)?;
            if let Some(&edge) = component.difference(&facts.edges).next()
                && let Some(extra) =
                    enclosed(ctx, edge, &component, holes, hidden, false, expand, budget)?
            {
                faces.extend(extra.faces);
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
            let Some(Enclosure {
                faces: interior, ..
            }) = enclosed.filter(|enclosure| enclosure.boundary == component)
            else {
                return Err(Problem::message(
                    "The selected border does not identify one enclosed repair area: it is open or branches, or the faces inside it meet hidden geometry or an edge shared by more than two faces. Select the faces to repair, or complete the border around them.",
                ));
            };
            faces = interior;
        }
        for mut component_faces in ctx.components(&faces, budget)? {
            if coordinate_circle
                && component_faces
                    .iter()
                    .all(|&f| ctx.flags.selected.faces[f] != 0)
            {
                include_caps(ctx, &mut component_faces, budget)?;
            }
            let ring = boundary::resolve(
                ctx,
                &mut component_faces,
                holes,
                expand,
                hidden,
                Some(&component),
                budget,
            )?;
            regions.push(RegionFaces {
                ring,
                faces: component_faces,
            });
        }
    }
    if regions.is_empty() {
        return Err(Problem::message(
            "Select the faces to use or select the edges of a closed border.",
        ));
    }
    let mut merged: Vec<RegionFaces> = Vec::new();
    for RegionFaces {
        mut ring,
        mut faces,
    } in regions
    {
        let mut overlapping = merged
            .iter()
            .any(|region| !region.faces.is_disjoint(&faces));
        if overlapping && !holes {
            return Err(Problem::message(
                "The selected borders enclose overlapping or nested patches. Rebuilding them separately would replace the same faces twice. Select their faces as one area if they should be repaired together.",
            ));
        }
        while overlapping {
            let mut kept = Vec::new();
            for region in merged {
                if !region.faces.is_disjoint(&faces) {
                    faces.extend(region.faces);
                } else {
                    kept.push(region);
                }
            }
            merged = kept;
            ring = boundary::resolve(ctx, &mut faces, true, expand, hidden, None, budget)?;
            overlapping = merged
                .iter()
                .any(|region| !region.faces.is_disjoint(&faces));
        }
        merged.push(RegionFaces { ring, faces });
    }
    Ok(merged
        .into_iter()
        .map(
            |RegionFaces { ring, faces }| crate::region_context::route::Region {
                ring,
                faces: faces.into_iter().collect(),
            },
        )
        .collect())
}
