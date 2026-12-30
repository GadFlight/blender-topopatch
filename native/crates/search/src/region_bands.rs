// SPDX-License-Identifier: CC0-1.0
//! Source annuli, explicit two-border bands and vertex fans.
use crate::budget::Budget;
use crate::region_context::{Problem, RegionContext, boundary};
use crate::region_selection as selection;
use std::collections::{BTreeMap, BTreeSet, VecDeque};
pub type Bands = Vec<crate::region_context::route::Band>;

/// The `vertices` whose faces do not form one fan with zero or two border edges.
pub fn broken_fans(
    ctx: &RegionContext,
    vertices: impl IntoIterator<Item = usize>,
    budget: &Budget,
) -> Result<Vec<usize>, Problem> {
    let mut broken = Vec::new();
    for v in vertices {
        broken.extend(broken_fan(ctx, BTreeSet::from([v]), budget)?);
    }
    Ok(broken)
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
/// Faces whose border is exactly the barrier loops, and how many barrier loops there are.
struct Between {
    /// Empty when no connected face set has exactly the barriers as its border.
    faces: BTreeSet<usize>,
    /// Zero when the barriers do not form at least the required number of closed loops.
    loops: usize,
}

/// Selected bands, or the reason none were found (empty when there is nothing to explain).
pub struct BandSelection {
    pub bands: Option<Bands>,
    pub detail: String,
}

impl BandSelection {
    fn refused(detail: impl Into<String>) -> Self {
        Self {
            bands: None,
            detail: detail.into(),
        }
    }
}

fn between(
    ctx: &RegionContext,
    barriers: BTreeSet<usize>,
    budget: &Budget,
    multiple: bool,
) -> Result<Between, Problem> {
    let none = |loops| Between {
        faces: BTreeSet::new(),
        loops,
    };
    let mut neighbors = BTreeMap::new();
    for &e in &barriers {
        for v in ctx.ends(e) {
            *neighbors.entry(v).or_insert(0usize) += 1;
        }
    }
    if neighbors.is_empty() || neighbors.values().any(|&n| n != 2) {
        return Ok(none(0));
    }
    let count = selection::edge_components(ctx, barriers.clone(), budget)?.len();
    if count < 2 || (!multiple && count != 2) {
        return Ok(none(0));
    }
    ctx.require_visible(neighbors.keys().copied(), budget)?;
    let seed = *barriers.first().unwrap();
    let seeds: Vec<_> = ctx
        .linked(seed)
        .iter()
        .filter(|&&f| ctx.flags.hidden.faces[f as usize] == 0)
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
                if barriers.contains(&e) || ctx.flags.hidden.edges[e] != 0 {
                    continue;
                }
                for &other in ctx.linked(e) {
                    let other = other as usize;
                    if ctx.flags.hidden.faces[other] == 0 && faces.insert(other) {
                        queue.push_back(other);
                    }
                }
            }
            if queue.is_empty() {
                let boundary = ctx.facts(faces, budget)?.boundary;
                if boundary == barriers {
                    return Ok(Between {
                        faces: faces.clone(),
                        loops: count,
                    });
                }
            }
        }
    }
    Ok(none(count))
}

pub fn reflected(
    ctx: &RegionContext,
    rings: Vec<Vec<usize>>,
    empty: bool,
    budget: &Budget,
) -> Result<Option<Vec<usize>>, Problem> {
    ctx.prepare(budget)?;
    let mut barriers = BTreeSet::new();
    for ring in &rings {
        if ring.len() < 3 || ring.iter().any(|&v| v >= ctx.flags.hidden.vertices.len()) {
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
                .filter(|&e| ctx.flags.hidden.edges[e] == 0 && ctx.ends(e).contains(&b));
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
    let faces = between(ctx, barriers, budget, rings.len() > 2)?.faces;
    Ok((!faces.is_empty()).then(|| faces.into_iter().collect()))
}

pub fn selected(
    ctx: &RegionContext,
    budget: &Budget,
    multiple: bool,
) -> Result<BandSelection, Problem> {
    ctx.prepare(budget)?;
    let mut faces: BTreeSet<_> = (0..ctx.flags.hidden.faces.len())
        .filter(|&f| ctx.flags.selected.faces[f] != 0 && ctx.flags.hidden.faces[f] == 0)
        .collect();
    if faces.is_empty() {
        let barriers = (0..ctx.flags.hidden.edges.len())
            .filter(|&e| {
                ctx.flags.selected.edges[e] != 0
                    && ctx.flags.hidden.edges[e] == 0
                    && ctx
                        .ends(e)
                        .iter()
                        .all(|&v| ctx.flags.hidden.vertices[v] == 0)
            })
            .collect();
        let Between {
            faces: between_faces,
            loops: border_count,
        } = between(ctx, barriers, budget, multiple)?;
        if between_faces.is_empty() && border_count != 0 {
            return Ok(BandSelection::refused(format!(
                "No connected set of visible faces had exactly the {border_count} selected loops as its border."
            )));
        }
        faces = between_faces;
    }
    let mut result = Vec::new();
    let mut disks = Vec::new();
    for faces in ctx.components(&faces, budget)? {
        let facts = ctx.facts(&faces, budget)?;
        let chi = facts.vertices.len() as isize - facts.edges.len() as isize + faces.len() as isize;
        if multiple && chi == 1 {
            disks.push(faces);
            continue;
        }
        if chi > 0 || (!multiple && chi != 0) {
            return Ok(BandSelection::refused(String::new()));
        }
        if facts.edges.iter().any(|&e| ctx.flags.hidden.edges[e] != 0)
            || facts
                .vertices
                .iter()
                .any(|&v| ctx.flags.hidden.vertices[v] != 0)
        {
            return Ok(BandSelection::refused(
                "The selected band contains hidden edges or vertices.",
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
            return Ok(BandSelection::refused(format!(
                "{affected} unexpected face connections in the selected band. Interior edges need two faces and border edges need one or two."
            )));
        }
        let boundary::BorderTrace { rings, branches } =
            boundary::trace(&ctx.mesh.topology, &facts.boundary);
        if !branches.is_empty() {
            return Ok(BandSelection::refused(format!(
                "The band border opens or branches at {} vertices. Each border needs a closed loop.",
                branches.len()
            )));
        }
        if rings.len() as isize != 2 - chi {
            return Ok(BandSelection::refused(format!(
                "The selected band has {} closed borders. Its face connections would require {} for a surface without handles.",
                rings.len(),
                2 - chi
            )));
        }
        ctx.require_visible(facts.vertices.iter().copied(), budget)?;
        if let Some(vertex) = broken_fan(ctx, facts.vertices, budget)? {
            return Ok(BandSelection::refused(format!(
                "The faces and edges meeting at vertex {vertex} do not form one continuous surface around that point."
            )));
        }
        result.push(crate::region_context::route::Band {
            rims: rings,
            faces: faces.into_iter().collect(),
        });
    }
    if !disks.is_empty() && !result.is_empty() {
        disks.extend(
            result
                .iter()
                .map(|band| band.faces.iter().copied().collect()),
        );
        let mut sizes: Vec<_> = disks.iter().map(BTreeSet::len).collect();
        sizes.sort_unstable_by(|a, b| b.cmp(a));
        let counts = sizes
            .iter()
            .map(usize::to_string)
            .collect::<Vec<_>>()
            .join(", ");
        return Err(Problem::separate_patches(
            format!(
                "Select one patch at a time. The selection includes separate single-border and multi-border regions ({counts} faces). Select Largest Patch keeps the largest connected selection."
            ),
            ctx.smaller_patches(&disks),
        ));
    }
    Ok(BandSelection {
        bands: (!result.is_empty()).then_some(result),
        detail: String::new(),
    })
}

pub fn open_rims(ctx: &RegionContext, budget: &Budget) -> Result<Option<Vec<Vec<usize>>>, Problem> {
    ctx.prepare(budget)?;
    let edges: BTreeSet<_> = (0..ctx.flags.selected.edges.len())
        .filter(|&e| ctx.flags.selected.edges[e] != 0)
        .collect();
    if edges.len() < 6
        || edges
            .iter()
            .any(|&e| ctx.flags.hidden.edges[e] != 0 || ctx.linked(e).len() > 1)
    {
        return Ok(None);
    }
    let boundary::BorderTrace { rings, branches } = boundary::trace(&ctx.mesh.topology, &edges);
    if rings.len() != 2 || !branches.is_empty() {
        return Ok(None);
    }
    ctx.require_visible(rings.iter().flatten().copied(), budget)?;
    Ok(Some(rings))
}
