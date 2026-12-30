// SPDX-License-Identifier: CC0-1.0
//! Complete source-boundary resolution, hole containment and bounded junction expansion.
use super::{Problem, RegionContext};
use crate::{
    Point,
    budget::Budget,
    vector::{cross, mathutils_dot, sub},
};
use std::collections::{BTreeMap, BTreeSet};

/// Closed vertex loops of a boundary edge set, or the vertices where it opens or branches.
pub struct BorderTrace {
    /// Ordered vertex rings; empty when any branch exists.
    pub rings: Vec<Vec<usize>>,
    /// Vertices without exactly two distinct boundary neighbours.
    pub branches: BTreeSet<usize>,
}

pub fn trace(topology: &crate::mesh_input::Topology, boundary: &BTreeSet<usize>) -> BorderTrace {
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
        return BorderTrace {
            rings: Vec::new(),
            branches,
        };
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
    BorderTrace { rings, branches }
}
/// The closed loops of `boundary`, telling them apart where two of them share a corner.
///
/// `trace` cannot follow a corner with four border edges. There the faces around the corner
/// form two groups, and each opening lies between one group and the other. `outside` is a rim
/// whose far side counts as such a group; the edges of `boundary` without a face of `faces`
/// lie on it. `None` when a corner has more groups, or faces that wind differently.
pub fn loops(
    ctx: &RegionContext,
    faces: &BTreeSet<usize>,
    boundary: &BTreeSet<usize>,
    outside: &[usize],
) -> Option<Vec<Vec<usize>>> {
    let mut neighbors: BTreeMap<usize, Vec<usize>> = BTreeMap::new();
    for &e in boundary {
        let [a, b] = ctx.ends(e);
        neighbors.entry(a).or_default().push(b);
        neighbors.entry(b).or_default().push(a);
    }
    let count = outside.len();
    let places: BTreeMap<_, _> = outside.iter().enumerate().map(|(i, &v)| (v, i)).collect();
    // Whether the surface beside the edge from `v` to `w` runs in that direction.
    let along = |v: usize, w: usize| {
        let beside = ctx.mesh.vertex_face_rows(v).iter().map(|&f| f as usize);
        for f in beside.filter(|f| faces.contains(f)) {
            for runs in [true, false] {
                let (a, b) = if runs { (v, w) } else { (w, v) };
                if ctx.runs_along(f, a, b) {
                    return Some(runs);
                }
            }
        }
        let i = *places.get(&v)?;
        // The far side of the rim runs against it.
        if outside[(i + 1) % count] == w {
            Some(false)
        } else {
            (outside[(i + count - 1) % count] == w).then_some(true)
        }
    };
    // The vertices joined to `u` through the group of faces around `v` that holds it.
    let group = |u: usize, v: usize| {
        let mut links: Vec<[usize; 2]> = ctx
            .mesh
            .vertex_face_rows(v)
            .iter()
            .map(|&f| f as usize)
            .filter(|f| faces.contains(f))
            .filter_map(|f| {
                let corners = ctx.corners(f);
                let n = corners.len();
                let i = corners.iter().position(|&c| c as usize == v)?;
                Some([corners[(i + n - 1) % n], corners[(i + 1) % n]].map(|c| c as usize))
            })
            .collect();
        if let Some(&i) = places.get(&v) {
            links.push([outside[(i + count - 1) % count], outside[(i + 1) % count]]);
        }
        let mut reached = BTreeSet::from([u]);
        loop {
            let before = reached.len();
            for [a, b] in &links {
                if reached.contains(a) || reached.contains(b) {
                    reached.extend([*a, *b]);
                }
            }
            if reached.len() == before {
                return reached;
            }
        }
    };
    let following = |u: usize, v: usize| {
        let around = &neighbors[&v];
        if let &[a, b] = around.as_slice() {
            return (a != b).then_some(if a == u { b } else { a });
        }
        let (own, runs) = (group(u, v), along(v, u)?);
        let mut found = around
            .iter()
            .copied()
            .filter(|&w| !own.contains(&w) && along(v, w) == Some(!runs));
        let next = found.next()?;
        found.next().is_none().then_some(next)
    };
    let mut pending: BTreeSet<(usize, usize)> = neighbors
        .iter()
        .flat_map(|(&a, around)| around.iter().map(move |&b| crate::vector::edge(a, b)))
        .collect();
    let mut rings = Vec::new();
    while let Some(&(start, second)) = pending.first() {
        let mut ring = Vec::new();
        let (mut u, mut v) = (start, second);
        loop {
            if !pending.remove(&crate::vector::edge(u, v)) {
                return None;
            }
            ring.push(u);
            (u, v) = (v, following(u, v)?);
            if (u, v) == (start, second) {
                break;
            }
        }
        if ring.iter().collect::<BTreeSet<_>>().len() != ring.len() {
            return None;
        }
        rings.push(ring);
    }
    Some(rings)
}
pub fn area(ctx: &RegionContext, ring: &[usize]) -> Point {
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
        if ctx
            .ring_edges(hole, boundary)
            .iter()
            .any(|&e| ctx.linked(e).len() != 1)
        {
            return Err(Problem::vertices(
                "This opening borders existing unselected faces. Show Problem Vertices highlights its border. To replace those faces too, include them in the selection.",
                inner,
            ));
        }
        // An opening can touch the outer border at a corner.
        let apart: Vec<_> = inner.difference(&vertices).copied().collect();
        if !inside(ctx, &apart, ring, axes, budget)? {
            return Err(Problem::vertices(
                "In the projected view used to check the patch, an opening falls outside the apparent outer border. This can happen on curved surfaces. Show Problem Vertices highlights the opening.",
                inner,
            ));
        }
    }
    Ok(ring.clone())
}
/// The summed edge lengths of a closed ring.
pub fn length(ctx: &RegionContext, ring: &[usize]) -> f64 {
    (0..ring.len())
        .map(|i| {
            let edge = sub(
                ctx.point(ring[i]).map(f64::from),
                ctx.point(ring[(i + 1) % ring.len()]).map(f64::from),
            );
            edge.iter().map(|d| d * d).sum::<f64>().sqrt()
        })
        .sum()
}
/// The outer rim of `faces` when nothing lies beyond any of `rings`; otherwise as `outer`.
///
/// Then only the shape tells an opening from the end of a tube. An opening is less than half as
/// long as the outer rim, or lies inside it in a sheet that is seen mostly from the front.
fn open_outer(
    ctx: &RegionContext,
    rings: &[Vec<usize>],
    boundary: &BTreeSet<usize>,
    faces: &BTreeSet<usize>,
    candidate: usize,
    budget: &Budget,
) -> Result<Vec<usize>, Problem> {
    if boundary.iter().any(|&e| ctx.linked(e).len() != 1) {
        return outer(ctx, rings, boundary, candidate, budget);
    }
    let lengths: Vec<_> = rings.iter().map(|ring| length(ctx, ring)).collect();
    let longest = (0..rings.len())
        .max_by(|&a, &b| lengths[a].total_cmp(&lengths[b]).then(b.cmp(&a)))
        .expect("a patch has a border");
    if (0..rings.len()).all(|i| i == longest || 2. * lengths[i] < lengths[longest]) {
        return Ok(rings[longest].clone());
    }
    let normal = area(ctx, &rings[candidate]).map(f64::from);
    let (mut facing, mut total) = (0f64, 0f64);
    for &f in faces {
        budget.check()?;
        let corners: Vec<_> = ctx.corners(f).iter().map(|&v| v as usize).collect();
        let cell = area(ctx, &corners).map(f64::from);
        facing += (0..3).map(|a| cell[a] * normal[a]).sum::<f64>().abs();
        total += cell.iter().map(|c| c * c).sum::<f64>().sqrt();
    }
    let size = normal.iter().map(|c| c * c).sum::<f64>().sqrt();
    if 2. * facing < total * size {
        return Err(Problem::vertices(
            "The selected faces have several open borders of similar length, so none of them is clearly the outside of the patch. Show Problem Vertices highlights them.",
            rings.iter().flatten().copied(),
        ));
    }
    outer(ctx, rings, boundary, candidate, budget)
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
            if trace(&ctx.mesh.topology, &boundary).rings.len() == 1 {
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
pub fn resolve(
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
    if faces.iter().any(|&f| ctx.flags.hidden.faces[f] != 0)
        || facts
            .vertices
            .iter()
            .any(|&v| ctx.flags.hidden.vertices[v] != 0)
        || facts.edges.iter().any(|&e| ctx.flags.hidden.edges[e] != 0)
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
    let patches = ctx.components(faces, budget)?;
    if patches.len() != 1 {
        return Err(Problem::separate_patches(
            "The selected faces form separate patches. This command needs one connected area or matching copies under the enabled mesh symmetry axes.",
            ctx.smaller_patches(&patches),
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
                    .any(|&f| ctx.flags.hidden.faces[f as usize] != 0)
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
    let BorderTrace {
        mut rings,
        mut branches,
    } = trace(&ctx.mesh.topology, &boundary);
    if !branches.is_empty()
        && allow_holes
        && let Some(found) = loops(ctx, faces, &boundary, &[])
    {
        // Openings that touch each other or the outer border are still separate openings.
        let bordered = |r: &&Vec<usize>| {
            let edges = ctx.ring_edges(r, &boundary);
            edges.iter().any(|&e| ctx.linked(e).len() != 1)
        };
        if found.iter().filter(bordered).count() <= 1 {
            (rings, branches) = (found, BTreeSet::new());
        }
    }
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
    /// The ring chosen as the outer border, whether the source's own border singled it out,
    /// and the inner-border vertices that meet adjoining unselected faces.
    struct OuterChoice {
        hinted: Option<usize>,
        candidate: usize,
        constrained_inner: BTreeSet<usize>,
    }
    let OuterChoice {
        hinted,
        candidate,
        constrained_inner,
    } = if rings.len() == 1 {
        OuterChoice {
            hinted: None,
            candidate: 0,
            constrained_inner: BTreeSet::new(),
        }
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
        if !allow_holes {
            return Err(Problem::vertices(
                &format!(
                    "This operation needs one closed border. The selected patch has {}. Show Problem Vertices highlights the extra borders.",
                    rings.len()
                ),
                inner,
            ));
        }
        let constrained_inner = rings
            .iter()
            .enumerate()
            .filter(|(i, _)| *i != candidate)
            .flat_map(|(_, r)| ctx.ring_edges(r, &boundary))
            .filter(|&e| ctx.linked(e).len() == 2)
            .flat_map(|e| ctx.ends(e))
            .collect();
        OuterChoice {
            hinted,
            candidate,
            constrained_inner,
        }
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
    let euler = facts.vertices.len() as isize - facts.edges.len() as isize + faces.len() as isize;
    let junctions: BTreeSet<_> = facts
        .edges
        .iter()
        .copied()
        .filter(|&e| ctx.linked(e).len() > 2)
        .collect();
    if allow_holes && !junctions.is_empty() {
        return Err(Problem::vertices(
            "More than two faces meet along edges inside the selection. Show Problem Vertices marks their ends. Check for attached sheets or overlapping faces.",
            junctions.iter().flat_map(|&e| ctx.ends(e)),
        ));
    }
    let disk = 2 - rings.len() as isize;
    // A handle inside the patch has fewer connections than a disk. A fill replaces it.
    if euler > disk || !allow_holes && euler != disk {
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
        open_outer(ctx, &rings, &boundary, faces, candidate, budget)?
    };
    if !ctx.winds_with(&ring, faces) {
        ring[1..].reverse();
    }
    Ok(ring)
}
