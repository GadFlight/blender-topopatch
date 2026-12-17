// SPDX-License-Identifier: CC0-1.0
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
    Ok(broken_fan(ctx, vertices, budget)?.is_none())
}

fn broken_fan(
    ctx: &RegionContext,
    vertices: BTreeSet<usize>,
    budget: &Budget,
) -> Result<Option<usize>, Problem> {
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
            return Ok(Some(v));
        }
        let mut faces: BTreeSet<_> = ctx
            .mesh
            .vertex_face_rows(v)
            .iter()
            .map(|&f| f as usize)
            .collect();
        let Some(seed) = faces.pop_first() else {
            return Ok(Some(v));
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
            return Ok(Some(v));
        }
    }
    Ok(None)
}
fn between(
    ctx: &RegionContext,
    barriers: BTreeSet<usize>,
    budget: &Budget,
    multiple: bool,
) -> Result<(BTreeSet<usize>, usize), Problem> {
    let mut neighbors = BTreeMap::new();
    for &e in &barriers {
        for v in ctx.ends(e) {
            *neighbors.entry(v).or_insert(0usize) += 1;
        }
    }
    if neighbors.is_empty() || neighbors.values().any(|&n| n != 2) {
        return Ok((BTreeSet::new(), 0));
    }
    let count = selection::edge_components(ctx, barriers.clone(), budget)?.len();
    if count < 2 || (!multiple && count != 2) {
        return Ok((BTreeSet::new(), 0));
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
                    return Ok((faces.clone(), count));
                }
            }
        }
    }
    Ok((BTreeSet::new(), count))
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
    let (faces, _) = between(ctx, barriers, budget, rings.len() > 2)?;
    Ok((!faces.is_empty()).then(|| faces.into_iter().collect()))
}

pub(super) fn selected(
    ctx: &RegionContext,
    budget: &Budget,
    multiple: bool,
) -> Result<(Option<Bands>, String), Problem> {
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
        let (between_faces, border_count) = between(ctx, barriers, budget, multiple)?;
        if between_faces.is_empty() && border_count != 0 {
            return Ok((
                None,
                format!(
                    "No connected set of visible faces had exactly the {border_count} selected loops as its border."
                ),
            ));
        }
        faces = between_faces;
    }
    let mut result = Vec::new();
    let mut disk_sizes = Vec::new();
    for faces in ctx.components(&faces, budget)? {
        let facts = ctx.facts(&faces, budget)?;
        let chi = facts.vertices.len() as isize - facts.edges.len() as isize + faces.len() as isize;
        if multiple && chi == 1 {
            disk_sizes.push(faces.len());
            continue;
        }
        if chi > 0 || (!multiple && chi != 0) {
            return Ok((None, String::new()));
        }
        if facts.edges.iter().any(|&e| ctx.flags.hidden_edges[e] != 0)
            || facts
                .vertices
                .iter()
                .any(|&v| ctx.flags.hidden_vertices[v] != 0)
        {
            return Ok((
                None,
                "The selected band contains hidden edges or vertices.".into(),
            ));
        }
        let invalid = facts
            .edges
            .iter()
            .filter(|&&e| {
                let count = ctx.linked(e).len();
                count != 2 && !(facts.boundary.contains(&e) && count == 1)
            })
            .count();
        if invalid != 0 {
            let affected = if invalid == 1 {
                "One edge has".to_owned()
            } else {
                format!("{invalid} edges have")
            };
            return Ok((
                None,
                format!(
                    "{affected} unexpected face connections in the selected band. Interior edges need two faces and border edges need one or two."
                ),
            ));
        }
        let (rings, branches) = boundary::trace(&ctx.mesh.topology, &facts.boundary);
        if !branches.is_empty() {
            return Ok((
                None,
                format!(
                    "The band border opens or branches at {} vertices. Each border needs a closed loop.",
                    branches.len()
                ),
            ));
        }
        if rings.len() as isize != 2 - chi {
            return Ok((
                None,
                format!(
                    "The selected band has {} closed borders. Its face connections would require {} for a surface without handles.",
                    rings.len(),
                    2 - chi
                ),
            ));
        }
        ctx.require_visible(facts.vertices.iter().copied(), budget)?;
        if let Some(vertex) = broken_fan(ctx, facts.vertices, budget)? {
            return Ok((
                None,
                format!(
                    "The faces and edges meeting at vertex {vertex} do not form one continuous surface around that point."
                ),
            ));
        }
        result.push((rings, faces.into_iter().collect()));
    }
    if !disk_sizes.is_empty() && !result.is_empty() {
        disk_sizes.extend(
            result
                .iter()
                .map(|(_, fs): &(Vec<Vec<usize>>, Vec<usize>)| fs.len()),
        );
        disk_sizes.sort_unstable_by(|a, b| b.cmp(a));
        let counts = disk_sizes
            .iter()
            .map(usize::to_string)
            .collect::<Vec<_>>()
            .join(", ");
        return Err(Problem::SeparatePatches(format!(
            "Select one patch at a time. The selection includes separate single-border and multi-border regions ({counts} faces). Select Largest Patch keeps the largest connected selection."
        )));
    }
    Ok(((!result.is_empty()).then_some(result), String::new()))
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
