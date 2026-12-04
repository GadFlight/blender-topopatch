//! Source annuli, explicit two-border bands and vertex fans.
use super::{Problem, RegionContext, boundary, selection};
use crate::budget::Budget;
use std::collections::{BTreeMap, BTreeSet, VecDeque};
pub(super) type Bands = Vec<(Vec<Vec<usize>>, Vec<usize>)>;

pub(crate) fn manifold(
    ctx: &RegionContext,
    vertices: BTreeSet<usize>,
    budget: &Budget,
) -> Result<bool, Problem> {
    ctx.prepare(budget)?;
    for v in vertices {
        budget.check()?;
        let edges = ctx.mesh.vertex_edge_rows(v);
        let counts: Vec<_> = edges
            .iter()
            .map(|&e| ctx.linked(e as usize).len())
            .collect();
        let boundary = counts.iter().filter(|&&n| n == 1).count();
        if counts.iter().any(|&n| !(1..=2).contains(&n)) || boundary != 0 && boundary != 2 {
            return Ok(false);
        }
        let mut faces: BTreeSet<_> = ctx
            .mesh
            .vertex_face_rows(v)
            .iter()
            .map(|&f| f as usize)
            .collect();
        let Some(seed) = faces.pop_first() else {
            return Ok(false);
        };
        let mut neighbors: BTreeMap<usize, Vec<usize>> = BTreeMap::new();
        for &e in edges {
            if let &[a, b] = ctx.linked(e as usize) {
                neighbors.entry(a as usize).or_default().push(b as usize);
                neighbors.entry(b as usize).or_default().push(a as usize);
            }
        }
        let mut pending = vec![seed];
        while let Some(f) = pending.pop() {
            budget.check()?;
            if let Some(ns) = neighbors.get(&f) {
                for &other in ns {
                    if faces.remove(&other) {
                        pending.push(other);
                    }
                }
            }
        }
        if !faces.is_empty() {
            return Ok(false);
        }
    }
    Ok(true)
}
fn between(
    ctx: &RegionContext,
    barriers: BTreeSet<usize>,
    budget: &Budget,
) -> Result<BTreeSet<usize>, Problem> {
    let mut neighbors = BTreeMap::new();
    for &e in &barriers {
        for v in ctx.ends(e) {
            *neighbors.entry(v).or_insert(0usize) += 1;
        }
    }
    if neighbors.is_empty() || neighbors.values().any(|&n| n != 2) {
        return Ok(BTreeSet::new());
    }
    if selection::edge_components(ctx, barriers.clone(), budget)?.len() != 2 {
        return Ok(BTreeSet::new());
    }
    ctx.require_visible(neighbors.keys().copied(), budget)?;
    let seed = *barriers.first().unwrap();
    let seeds: Vec<_> = ctx
        .linked(seed)
        .iter()
        .filter(|&&f| ctx.flags.hidden_faces[f as usize] == 0)
        .map(|&f| f as usize)
        .collect();
    let mut queues: Vec<_> = seeds.iter().map(|&f| VecDeque::from([f])).collect();
    let mut visited: Vec<_> = seeds.iter().map(|&f| BTreeSet::from([f])).collect();
    while queues.iter().any(|q| !q.is_empty()) {
        for (queue, faces) in queues.iter_mut().zip(&mut visited) {
            let Some(f) = queue.pop_front() else {
                continue;
            };
            budget.check()?;
            for &e in ctx.face_edges(f) {
                let e = e as usize;
                if barriers.contains(&e) || ctx.flags.hidden_edges[e] != 0 {
                    continue;
                }
                for &other in ctx.linked(e) {
                    let other = other as usize;
                    if ctx.flags.hidden_faces[other] == 0 && faces.insert(other) {
                        queue.push_back(other);
                    }
                }
            }
            if queue.is_empty() {
                let boundary = ctx.facts(faces, budget)?.boundary;
                if boundary == barriers {
                    return Ok(faces.clone());
                }
            }
        }
    }
    Ok(BTreeSet::new())
}

pub(super) fn reflected(
    ctx: &RegionContext,
    rings: Vec<Vec<usize>>,
    empty: bool,
    budget: &Budget,
) -> Result<Option<Vec<usize>>, Problem> {
    ctx.prepare(budget)?;
    let mut barriers = BTreeSet::new();
    for ring in &rings {
        if ring.len() < 3 || ring.iter().any(|&v| v >= ctx.flags.hidden_vertices.len()) {
            return Err(crate::errors::Error::Invalid("Invalid reflected band rows").into());
        }
        ctx.require_visible(ring.iter().copied(), budget)?;
        for (&a, &b) in ring.iter().zip(ring.iter().cycle().skip(1)) {
            budget.check()?;
            let mut edges = ctx
                .mesh
                .vertex_edge_rows(a)
                .iter()
                .map(|&e| e as usize)
                .filter(|&e| ctx.flags.hidden_edges[e] == 0 && ctx.ends(e).contains(&b));
            let Some(edge) = edges.next() else {
                return Ok(None);
            };
            if edges.next().is_some() || !barriers.insert(edge) {
                return Ok(None);
            }
        }
    }
    if empty {
        return Ok(barriers
            .iter()
            .all(|&e| ctx.linked(e).len() <= 1)
            .then(Vec::new));
    }
    let faces = between(ctx, barriers, budget)?;
    Ok((!faces.is_empty()).then(|| faces.into_iter().collect()))
}

pub(super) fn selected(ctx: &RegionContext, budget: &Budget) -> Result<Option<Bands>, Problem> {
    ctx.prepare(budget)?;
    let mut faces: BTreeSet<_> = (0..ctx.flags.hidden_faces.len())
        .filter(|&f| ctx.flags.selected_faces[f] != 0 && ctx.flags.hidden_faces[f] == 0)
        .collect();
    if faces.is_empty() {
        let barriers = (0..ctx.flags.hidden_edges.len())
            .filter(|&e| {
                ctx.flags.selected_edges[e] != 0
                    && ctx.flags.hidden_edges[e] == 0
                    && ctx
                        .ends(e)
                        .iter()
                        .all(|&v| ctx.flags.hidden_vertices[v] == 0)
            })
            .collect();
        faces = between(ctx, barriers, budget)?;
    }
    let mut result = Vec::new();
    for faces in ctx.components(&faces, budget)? {
        let facts = ctx.facts(&faces, budget)?;
        if facts.vertices.len() as isize - facts.edges.len() as isize + faces.len() as isize != 0
            || facts.edges.iter().any(|&e| {
                (ctx.linked(e).len() != 2
                    && !(facts.boundary.contains(&e) && ctx.linked(e).len() == 1))
                    || ctx.flags.hidden_edges[e] != 0
            })
            || facts
                .vertices
                .iter()
                .any(|&v| ctx.flags.hidden_vertices[v] != 0)
        {
            return Ok(None);
        }
        let (rings, branches) = boundary::trace(&ctx.mesh.topology, &facts.boundary);
        if !branches.is_empty() || rings.len() != 2 {
            return Ok(None);
        }
        ctx.require_visible(facts.vertices.iter().copied(), budget)?;
        if !manifold(ctx, facts.vertices, budget)? {
            return Ok(None);
        }
        result.push((rings, faces.into_iter().collect()));
    }
    Ok((!result.is_empty()).then_some(result))
}

pub(super) fn open_rims(
    ctx: &RegionContext,
    budget: &Budget,
) -> Result<Option<Vec<Vec<usize>>>, Problem> {
    ctx.prepare(budget)?;
    let edges: BTreeSet<_> = (0..ctx.flags.selected_edges.len())
        .filter(|&e| ctx.flags.selected_edges[e] != 0)
        .collect();
    if edges.len() < 6
        || edges
            .iter()
            .any(|&e| ctx.flags.hidden_edges[e] != 0 || ctx.linked(e).len() > 1)
    {
        return Ok(None);
    }
    let (rings, branches) = boundary::trace(&ctx.mesh.topology, &edges);
    if rings.len() != 2 || !branches.is_empty() {
        return Ok(None);
    }
    ctx.require_visible(rings.iter().flatten().copied(), budget)?;
    Ok(Some(rings))
}
