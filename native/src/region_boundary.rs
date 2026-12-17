// SPDX-License-Identifier: CC0-1.0
//! Complete source-boundary resolution, hole containment and bounded junction expansion.
use super::{Problem, RegionContext};
use crate::{
    Point,
    budget::Budget,
    vector::{cross, mathutils_dot, sub},
};
use std::collections::{BTreeMap, BTreeSet};

pub(crate) fn trace(
    topology: &crate::mesh_input::Topology,
    boundary: &BTreeSet<usize>,
) -> (Vec<Vec<usize>>, BTreeSet<usize>) {
    let mut neighbors: BTreeMap<usize, Vec<usize>> = BTreeMap::new();
    for &e in boundary {
        let [a, b] = topology.ends(e);
        neighbors.entry(a).or_default().push(b);
        neighbors.entry(b).or_default().push(a);
    }
    let branches: BTreeSet<_> = neighbors
        .iter()
        // Duplicate or self-loop edges give a vertex two equal neighbours.
        .filter_map(|(&v, n)| (n.len() != 2 || n[0] == n[1]).then_some(v))
        .collect();
    if !branches.is_empty() {
        return (Vec::new(), branches);
    }
    let mut pending: BTreeSet<_> = neighbors.keys().copied().collect();
    let mut rings = Vec::new();
    while let Some(&start) = pending.first() {
        let mut ring = vec![start];
        let (mut previous, mut current) = (start, *neighbors[&start].iter().min().unwrap());
        while current != start {
            ring.push(current);
            let next = *neighbors[&current]
                .iter()
                .find(|&&v| v != previous)
                .unwrap();
            previous = current;
            current = next;
        }
        for v in &ring {
            pending.remove(v);
        }
        rings.push(ring);
    }
    (rings, branches)
}
pub(super) fn area(ctx: &RegionContext, ring: &[usize]) -> Point {
    let origin = ctx.point(ring[0]);
    let mut total = [0f32; 3];
    for i in 0..ring.len() {
        let n = cross(
            sub(ctx.point(ring[i]), origin),
            sub(ctx.point(ring[(i + 1) % ring.len()]), origin),
        );
        for a in 0..3 {
            total[a] += n[a];
        }
    }
    total
}
fn axes(ctx: &RegionContext, ring: &[usize]) -> Option<[usize; 2]> {
    let normal = area(ctx, ring);
    if mathutils_dot(normal, normal) == 0. {
        return None;
    }
    let dropped = (0..3)
        .max_by(|&a, &b| normal[a].abs().total_cmp(&normal[b].abs()).then(b.cmp(&a)))
        .unwrap();
    let mut axes = (0..3).filter(|&a| a != dropped);
    Some([axes.next().unwrap(), axes.next().unwrap()])
}
fn inside(
    ctx: &RegionContext,
    ring: &[usize],
    outer: &[usize],
    axes: [usize; 2],
    budget: &Budget,
) -> Result<bool, Problem> {
    for &v in ring {
        budget.check()?;
        let p = ctx.point(v).map(f64::from);
        let (x, y) = (p[axes[0]], p[axes[1]]);
        let mut count = 0usize;
        for i in 0..outer.len() {
            if i % 256 == 0 {
                budget.check()?;
            }
            let (a, b) = (
                ctx.point(outer[i]).map(f64::from),
                ctx.point(outer[(i + 1) % outer.len()]).map(f64::from),
            );
            if (a[axes[1]] > y) != (b[axes[1]] > y)
                && x < a[axes[0]]
                    + (b[axes[0]] - a[axes[0]]) * (y - a[axes[1]]) / (b[axes[1]] - a[axes[1]])
            {
                count += 1;
            }
        }
        if count.is_multiple_of(2) {
            return Ok(false);
        }
    }
    Ok(true)
}
fn largest(ctx: &RegionContext, rings: &[Vec<usize>]) -> usize {
    (0..rings.len())
        .map(|i| {
            let normal = area(ctx, &rings[i]);
            (i, mathutils_dot(normal, normal))
        })
        .max_by(|(a, a_area), (b, b_area)| a_area.total_cmp(b_area).then(b.cmp(a)))
        .unwrap()
        .0
}
fn outer(
    ctx: &RegionContext,
    rings: &[Vec<usize>],
    boundary: &BTreeSet<usize>,
    chosen: usize,
    budget: &Budget,
) -> Result<Vec<usize>, Problem> {
    let ring = &rings[chosen];
    let Some(axes) = axes(ctx, ring) else {
        return Err(Problem::vertices(
            "Topopatch could not find a stable viewing direction to check which openings lie inside the outer border. Show Problem Vertices highlights that border.",
            ring.iter().copied(),
        ));
    };
    let vertices: BTreeSet<_> = ring.iter().copied().collect();
    for (i, hole) in rings.iter().enumerate() {
        budget.check()?;
        if i == chosen {
            continue;
        }
        let inner: BTreeSet<_> = hole.iter().copied().collect();
        if boundary
            .iter()
            .any(|&e| ctx.ends(e).iter().any(|v| inner.contains(v)) && ctx.linked(e).len() != 1)
        {
            return Err(Problem::vertices(
                "This opening borders existing unselected faces. Show Problem Vertices highlights its border. To replace those faces too, include them in the selection.",
                inner,
            ));
        }
        if hole.iter().any(|v| vertices.contains(v)) {
            return Err(Problem::message(
                "A missing-face opening meets the outer border at the same vertex. There is no unambiguous way to join a replacement at that point.",
            ));
        }
        if !inside(ctx, hole, ring, axes, budget)? {
            return Err(Problem::vertices(
                "In the projected view used to check the patch, an opening falls outside the apparent outer border. This can happen on curved surfaces. Show Problem Vertices highlights the opening.",
                inner,
            ));
        }
    }
    Ok(ring.clone())
}
fn expanded(
    ctx: &RegionContext,
    faces: &mut BTreeSet<usize>,
    touching: BTreeSet<usize>,
    budget: &Budget,
) -> Result<Option<Vec<usize>>, Problem> {
    let added: BTreeSet<_> = touching.difference(faces).copied().collect();
    if added.is_empty() || added.len() > 8 {
        return Ok(None);
    }
    let mut candidate = faces.union(&added).copied().collect();
    match resolve(ctx, &mut candidate, true, false, false, None, budget) {
        Ok(ring) => {
            let boundary = ctx.facts(&candidate, budget)?.boundary;
            if trace(&ctx.mesh.topology, &boundary).0.len() == 1 {
                *faces = candidate;
                return Ok(Some(ring));
            }
        }
        Err(Problem::Calculation(error)) => return Err(error.into()),
        Err(_) => (),
    }
    Ok(None)
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn resolve(
    ctx: &RegionContext,
    faces: &mut BTreeSet<usize>,
    allow_holes: bool,
    expand: bool,
    allow_hidden: bool,
    outer_edges: Option<&BTreeSet<usize>>,
    budget: &Budget,
) -> Result<Vec<usize>, Problem> {
    ctx.prepare(budget)?;
    if faces.is_empty() {
        return Err(Problem::message(
            "There are no source faces from which to derive a patch border.",
        ));
    }
    let facts = ctx.facts(faces, budget)?;
    if faces.iter().any(|&f| ctx.flags.hidden_faces[f] != 0)
        || facts
            .vertices
            .iter()
            .any(|&v| ctx.flags.hidden_vertices[v] != 0)
        || facts.edges.iter().any(|&e| ctx.flags.hidden_edges[e] != 0)
    {
        return Err(Problem::message(
            "Hidden geometry touches this repair area. Topopatch will not change faces you cannot see. Reveal them with Alt+H if they should be repaired too.",
        ));
    }
    let junction_edges: Vec<_> = facts
        .edges
        .iter()
        .filter(|&&e| {
            ctx.linked(e).len() > 2
                && (!allow_holes
                    || ctx
                        .linked(e)
                        .iter()
                        .any(|&f| !faces.contains(&(f as usize))))
        })
        .copied()
        .collect();
    if !junction_edges.is_empty() {
        if allow_holes
            && expand
            && let Some(ring) = expanded(
                ctx,
                faces,
                junction_edges
                    .iter()
                    .flat_map(|&e| ctx.linked(e).iter().map(|&f| f as usize))
                    .collect(),
                budget,
            )?
        {
            return Ok(ring);
        }
        let mut message="Non-manifold geometry touches this patch: more than two faces meet along an edge; Show Problem Vertices selects their ends. ".to_string();
        if allow_holes && expand {
            message.push_str("Topopatch tried including their neighboring faces but could not find a safe outer border. ");
        }
        message.push_str("Inspect the selected junctions for stray attached faces, overlapping sheets or duplicate faces.");
        return Err(Problem::vertices(
            &message,
            junction_edges.iter().flat_map(|&e| ctx.ends(e)),
        ));
    }
    if ctx.components(faces, budget)?.first() != Some(faces) {
        return Err(Problem::SeparatePatches(
            "The selected faces form separate patches. This command needs one connected area or matching copies under the enabled mesh symmetry axes.".into(),
        ));
    }
    let boundary = facts.boundary;
    if boundary.is_empty() {
        return Err(Problem::message(
            "The selection covers a whole closed surface, so there is no outside border for a local patch to attach to. Topopatch does not rebuild whole objects.",
        ));
    }
    if !allow_hidden {
        let hidden_join: BTreeSet<_> = boundary
            .iter()
            .copied()
            .filter(|&e| {
                ctx.linked(e)
                    .iter()
                    .any(|&f| ctx.flags.hidden_faces[f as usize] != 0)
            })
            .flat_map(|e| ctx.ends(e))
            .collect();
        if !hidden_join.is_empty() {
            return Err(Problem::vertices(
                "The patch border touches hidden faces. Show Problem Vertices highlights the join. Reveal the neighboring faces with Alt+H to inspect it.",
                hidden_join,
            ));
        }
        ctx.require_visible(facts.vertices.iter().copied(), budget)?;
    }
    let (rings, branches) = trace(&ctx.mesh.topology, &boundary);
    if !branches.is_empty() {
        if allow_holes
            && expand
            && let Some(ring) = expanded(
                ctx,
                faces,
                branches
                    .iter()
                    .flat_map(|&v| ctx.mesh.vertex_face_rows(v).iter().map(|&f| f as usize))
                    .collect(),
                budget,
            )?
        {
            return Ok(ring);
        }
        let mut message="The selection meets itself at single vertices (Show Problem Vertices selects them), so there is no single outside border to attach a new patch to. ".to_string();
        if allow_holes && expand {
            message.push_str("Including nearby faces did not resolve that connection. ");
        }
        message.push_str("Inspect those vertices for separate surface sheets joined at one point.");
        return Err(Problem::vertices(&message, branches));
    }
    if rings.len() > 1 && !allow_holes {
        return Err(Problem::message(&format!(
            "This operation needs one closed border. The selected patch has {}. Select a filled patch with one border.",
            rings.len()
        )));
    }
    let (hinted, candidate, constrained_inner) = if rings.len() == 1 {
        (None, 0, BTreeSet::new())
    } else {
        let bordered: Vec<_> = rings
            .iter()
            .enumerate()
            .filter_map(|(i, r)| {
                ctx.ring_edges(r, &boundary)
                    .iter()
                    .any(|&e| ctx.linked(e).len() != 1)
                    .then_some(i)
            })
            .collect();
        let hinted = if bordered.len() == 1
            && outer_edges
                .is_none_or(|e| ctx.ring_edges(&rings[bordered[0]], &boundary).is_subset(e))
        {
            Some(bordered[0])
        } else {
            None
        };
        let candidate = hinted.unwrap_or_else(|| largest(ctx, &rings));
        let inner: BTreeSet<_> = rings
            .iter()
            .enumerate()
            .filter(|(i, _)| *i != candidate)
            .flat_map(|(_, r)| r.iter().copied())
            .collect();
        let constrained_inner = boundary
            .iter()
            .copied()
            .filter(|&e| ctx.linked(e).len() == 2 && ctx.ends(e).iter().all(|v| inner.contains(v)))
            .flat_map(|e| ctx.ends(e))
            .collect();
        (hinted, candidate, constrained_inner)
    };
    if allow_holes && !constrained_inner.is_empty() {
        return Err(Problem::vertices(
            &format!(
                "The selected patch has {} borders. Some inner borders meet adjoining unselected faces that a fill would need to keep. Show Problem Vertices highlights those joins.",
                rings.len()
            ),
            constrained_inner,
        ));
    }
    if facts.vertices.len() as isize - facts.edges.len() as isize + faces.len() as isize
        != 2 - rings.len() as isize
    {
        return Err(Problem::vertices(
            "The connections inside the selected patch prevent rebuilding it as one patch with open holes. Show Problem Vertices highlights its borders.",
            rings.iter().flatten().copied(),
        ));
    }
    let mut ring = if rings.len() == 1 {
        rings[0].clone()
    } else if let Some(hint) = hinted {
        match outer(ctx, &rings, &boundary, hint, budget) {
            Ok(ring) => ring,
            Err(Problem::Calculation(error)) => return Err(error.into()),
            Err(_) => {
                let mut contained = false;
                for (i, other) in rings.iter().enumerate() {
                    if i != hint
                        && let Some(axes) = axes(ctx, other)
                        && inside(ctx, &rings[hint], other, axes, budget)?
                    {
                        contained = true;
                        break;
                    }
                }
                if contained {
                    outer(ctx, &rings, &boundary, largest(ctx, &rings), budget)?
                } else {
                    rings[hint].clone()
                }
            }
        }
    } else {
        outer(ctx, &rings, &boundary, candidate, budget)?
    };
    let edge = *boundary
        .iter()
        .find(|&&e| {
            let [a, b] = ctx.ends(e);
            crate::vector::edge(a, b) == crate::vector::edge(ring[0], ring[1])
        })
        .unwrap();
    if !ctx.winds_with(&ring, faces, edge) {
        ring[1..].reverse();
    }
    Ok(ring)
}
