// SPDX-License-Identifier: CC0-1.0
//! Selected guide ordering and routed closed regions over the immutable source graph.
use super::{Problem, RegionContext, boundary, selection};
use crate::{
    budget::Budget,
    vector::{mathutils_length, sub},
};
use std::collections::{BTreeMap, BTreeSet};
pub type Graph = BTreeMap<usize, BTreeSet<usize>>;
type Regions = selection::Resolved;
struct Selected {
    vertices: BTreeSet<usize>,
    pub edges: BTreeSet<usize>,
    pub faces: BTreeSet<usize>,
    neighbors: Graph,
    complete: bool,
}
fn selected(ctx: &RegionContext, budget: &Budget) -> Result<Selected, Problem> {
    ctx.prepare(budget)?;
    let vertices: BTreeSet<_> = (0..ctx.flags.hidden.vertices.len())
        .filter(|&v| ctx.flags.selected.vertices[v] != 0 && ctx.flags.hidden.vertices[v] == 0)
        .collect();
    let edges: BTreeSet<_> = (0..ctx.flags.hidden.edges.len())
        .filter(|&e| {
            ctx.flags.selected.edges[e] != 0
                && ctx.flags.hidden.edges[e] == 0
                && ctx.ends(e).iter().all(|v| vertices.contains(v))
        })
        .collect();
    let faces = (0..ctx.flags.hidden.faces.len())
        .filter(|&f| ctx.flags.selected.faces[f] != 0 && ctx.flags.hidden.faces[f] == 0)
        .collect();
    let mut neighbors: Graph = vertices.iter().map(|&v| (v, BTreeSet::new())).collect();
    for &e in &edges {
        let [a, b] = ctx.ends(e);
        neighbors.get_mut(&a).unwrap().insert(b);
        neighbors.get_mut(&b).unwrap().insert(a);
    }
    let ends = neighbors.values().filter(|n| n.len() == 1).count();
    let complete = (edges.len() + 1 == vertices.len()
        && ends == 2
        && neighbors.values().all(|n| (1..=2).contains(&n.len())))
        || neighbors.values().all(|n| n.len() == 2);
    if !complete {
        let touched: BTreeSet<_> = vertices
            .iter()
            .flat_map(|&v| {
                ctx.mesh
                    .topology
                    .vertex_faces()
                    .at(v)
                    .iter()
                    .map(|&f| f as usize)
            })
            .collect();
        for f in touched {
            budget.check()?;
            if ctx.flags.hidden.faces[f] != 0 {
                continue;
            }
            let corners: Vec<_> = ctx
                .corners(f)
                .iter()
                .map(|&v| v as usize)
                .filter(|v| vertices.contains(v))
                .collect();
            if corners.len() == 2 {
                neighbors.get_mut(&corners[0]).unwrap().insert(corners[1]);
                neighbors.get_mut(&corners[1]).unwrap().insert(corners[0]);
            }
        }
    }
    Ok(Selected {
        vertices,
        edges,
        faces,
        neighbors,
        complete,
    })
}
fn components(graph: &Graph, budget: &Budget) -> Result<Vec<BTreeSet<usize>>, Problem> {
    let members = graph.keys().copied().collect();
    Ok(crate::region_context::groups(
        members,
        budget,
        |v, reach| graph[&v].iter().copied().for_each(reach),
    )?)
}
fn face_neighbors(
    ctx: &RegionContext,
    vertices: &BTreeSet<usize>,
    budget: &Budget,
) -> Result<Graph, Problem> {
    let mut graph: Graph = vertices.iter().map(|&v| (v, BTreeSet::new())).collect();
    let faces: BTreeSet<_> = vertices
        .iter()
        .flat_map(|&v| {
            ctx.mesh
                .topology
                .vertex_faces()
                .at(v)
                .iter()
                .map(|&f| f as usize)
        })
        .collect();
    for f in faces {
        budget.check()?;
        let rows: Vec<_> = ctx
            .corners(f)
            .iter()
            .map(|&v| v as usize)
            .filter(|v| vertices.contains(v))
            .collect();
        for i in 0..rows.len() {
            for &other in &rows[i + 1..] {
                graph.get_mut(&rows[i]).unwrap().insert(other);
                graph.get_mut(&other).unwrap().insert(rows[i]);
            }
        }
    }
    Ok(graph)
}
fn canonical(mut cycle: Vec<usize>) -> Vec<usize> {
    let first = cycle.iter().enumerate().min_by_key(|&(_, v)| v).unwrap().0;
    cycle.rotate_left(first);
    if cycle[1] > *cycle.last().unwrap() {
        cycle[1..].reverse();
    }
    cycle.push(cycle[0]);
    cycle
}
fn simple(
    vertices: &BTreeSet<usize>,
    graph: &Graph,
    budget: &Budget,
) -> Result<Vec<usize>, Problem> {
    budget.check()?;
    let ends: Vec<_> = graph
        .iter()
        .filter_map(|(&v, n)| (n.len() == 1).then_some(v))
        .collect();
    let closed = ends.is_empty();
    if !closed && ends.len() != 2 {
        return Err(Problem::message(
            "The selection contains separate paths. Select one path or closed loop.",
        ));
    }
    let mut chain = vec![if closed {
        *vertices.first().unwrap()
    } else {
        ends[0]
    }];
    let mut previous = None;
    while let Some(&next) = graph[chain.last().unwrap()]
        .iter()
        .find(|&&v| Some(v) != previous)
    {
        budget.check()?;
        previous = chain.last().copied();
        chain.push(next);
        if next == chain[0] {
            break;
        }
        if chain.len() > vertices.len() {
            return Err(Problem::message(
                "The selection includes another disconnected loop or path.",
            ));
        }
    }
    if chain.len() != vertices.len() + usize::from(closed) {
        return Err(Problem::message(
            "The selection includes another disconnected loop or path.",
        ));
    }
    Ok(chain)
}
pub fn closed(
    vertices: &BTreeSet<usize>,
    graph: &Graph,
    budget: &Budget,
) -> Result<Vec<usize>, Problem> {
    budget.check()?;
    if vertices.len() >= 3 && graph.values().all(|neighbors| neighbors.len() == 2) {
        let mut cycle = simple(vertices, graph, budget)?;
        cycle.pop();
        return Ok(cycle);
    }
    let start = *vertices
        .iter()
        .min_by_key(|&&v| (graph[&v].len(), v))
        .unwrap();
    let mut rest = vertices.clone();
    rest.remove(&start);
    let mut pending = vec![Partial {
        path: vec![start],
        remaining: rest,
    }];
    let mut found = None;
    let mut trials = 0;
    while let Some(Partial { path, remaining }) = pending.pop() {
        budget.check()?;
        trials += 1;
        if trials > 10000 {
            return Err(Problem::message(
                "The face-stepped border has too many possible connections. Select a clearer closed outline or the faces to replace.",
            ));
        }
        if remaining.is_empty() {
            if graph[path.last().unwrap()].contains(&start)
                && path.len() > 1
                && path[1] < *path.last().unwrap()
            {
                if found.is_some() {
                    return Err(Problem::message(
                        "The selected corners define more than one closed outline. Select the intended border edges or the faces to replace.",
                    ));
                }
                found = Some(path);
            }
            continue;
        }
        for &v in graph[path.last().unwrap()].intersection(&remaining) {
            let mut rest = remaining.clone();
            rest.remove(&v);
            let mut allowed = rest.clone();
            allowed.extend([v, start]);
            if rest
                .iter()
                .all(|v| graph[v].intersection(&allowed).count() >= 2)
            {
                let mut path = path.clone();
                path.push(v);
                pending.push(Partial {
                    path,
                    remaining: rest,
                });
            }
        }
    }
    found.ok_or_else(||Problem::message("The selected corners do not define a closed face-stepped outline through every selected vertex. Complete the border or select its faces."))
}
/// A route under construction and the selected vertices it has yet to visit.
struct Partial {
    path: Vec<usize>,
    remaining: BTreeSet<usize>,
}

fn covering(
    start: usize,
    vertices: &BTreeSet<usize>,
    graph: &Graph,
    budget: &Budget,
) -> Result<Vec<Vec<usize>>, Problem> {
    let mut remaining = vertices.clone();
    remaining.remove(&start);
    let mut pending = vec![Partial {
        path: vec![start],
        remaining,
    }];
    let mut routes = Vec::new();
    let mut branches = 0;
    let mut steps = 0;
    while let Some(Partial { path, remaining }) = pending.pop() {
        steps += 1;
        if steps % 64 == 0 {
            budget.check()?;
        }
        if remaining.is_empty() {
            routes.push(path);
            continue;
        }
        let mut extended: usize = 0;
        for &v in graph[path.last().unwrap()].intersection(&remaining) {
            let mut rest = remaining.clone();
            rest.remove(&v);
            let mut allowed = rest.clone();
            allowed.insert(v);
            if rest
                .iter()
                .all(|v| graph[v].intersection(&allowed).count() >= 1)
                && rest
                    .iter()
                    .filter(|v| graph[v].intersection(&allowed).count() == 1)
                    .count()
                    <= 1
            {
                let mut path = path.clone();
                path.push(v);
                pending.push(Partial {
                    path,
                    remaining: rest,
                });
                extended += 1;
            }
        }
        branches += extended.saturating_sub(1);
        if branches > 10000 || steps > 10000 + 2 * vertices.len() {
            return Err(Problem::message(
                "The selected path has too many possible connections. Select a clearer path along edges or across single faces.",
            ));
        }
    }
    Ok(routes)
}
fn filled_boundary(
    ctx: &RegionContext,
    chosen: &Selected,
    budget: &Budget,
) -> Result<Vec<usize>, Problem> {
    let facts = ctx.facts(&chosen.faces, budget)?;
    if chosen.vertices != facts.vertices || !chosen.edges.is_subset(&facts.edges) {
        let extra: BTreeSet<_> = chosen
            .vertices
            .difference(&facts.vertices)
            .copied()
            .chain(
                chosen
                    .edges
                    .difference(&facts.edges)
                    .flat_map(|&e| ctx.ends(e)),
            )
            .collect();
        if !extra.is_empty() {
            return Err(Problem::vertices(
                "The selection includes edges or vertices outside the selected faces. Show Problem Vertices highlights them. Select just the faces or just the path to smooth.",
                extra,
            ));
        }
        return Err(Problem::message(
            "Some corners of the selected faces are deselected. Select the faces again or select a path to smooth.",
        ));
    }
    if facts
        .vertices
        .iter()
        .any(|&v| ctx.flags.hidden.vertices[v] != 0)
        || facts.edges.iter().any(|&e| ctx.flags.hidden.edges[e] != 0)
    {
        return Err(Problem::message(
            "Hidden geometry touches this repair area. Topopatch will not change faces you cannot see. Reveal them with Alt+H if they should be repaired too.",
        ));
    }
    let bad: BTreeSet<_> = facts
        .edges
        .iter()
        .filter(|&&e| ctx.linked(e).len() > 2)
        .flat_map(|&e| ctx.ends(e))
        .collect();
    if !bad.is_empty() {
        return Err(Problem::vertices(
            "Non-manifold geometry touches this patch: more than two faces meet along an edge; Show Problem Vertices selects their ends. Inspect the selected junctions for stray attached faces, overlapping sheets or duplicate faces.",
            bad,
        ));
    }
    let patches = ctx.components(&chosen.faces, budget)?;
    if patches.len() != 1 {
        return Err(Problem::separate_patches(
            "The selected faces form separate patches. This command needs one connected area or matching copies under the enabled mesh symmetry axes.",
            ctx.smaller_patches(&patches),
        ));
    }
    if facts.boundary.is_empty() {
        return Err(Problem::message(
            "The selection covers a whole closed surface, so there is no outside border for a local patch to attach to. Topopatch does not rebuild whole objects.",
        ));
    }
    let hidden: BTreeSet<_> = facts
        .boundary
        .iter()
        .copied()
        .filter(|&e| {
            ctx.linked(e)
                .iter()
                .any(|&f| ctx.flags.hidden.faces[f as usize] != 0)
        })
        .flat_map(|e| ctx.ends(e))
        .collect();
    if !hidden.is_empty() {
        return Err(Problem::vertices(
            "The selected border touches hidden faces. Show Problem Vertices highlights the contact. Reveal the neighboring faces with Alt+H.",
            hidden,
        ));
    }
    ctx.require_visible(facts.vertices.iter().copied(), budget)?;
    let mut graph = Graph::new();
    for &e in &facts.boundary {
        let [a, b] = ctx.ends(e);
        graph.entry(a).or_default().insert(b);
        graph.entry(b).or_default().insert(a);
    }
    let branches: BTreeSet<_> = graph
        .iter()
        .filter_map(|(&v, n)| (n.len() != 2).then_some(v))
        .collect();
    if !branches.is_empty() {
        return Err(Problem::vertices(
            "The selection meets itself at single vertices (Show Problem Vertices selects them), so there is no single outside border to attach a new patch to. Inspect those vertices for separate surface sheets joined at one point.",
            branches,
        ));
    }
    if components(&graph, budget)?.len() != 1 {
        return Err(Problem::message(
            "The selected patch has more than one border. Select the specific loop you want to smooth.",
        ));
    }
    if facts.vertices.len() as isize - facts.edges.len() as isize + chosen.faces.len() as isize != 1
    {
        return Err(Problem::vertices(
            "The selected faces have internal connections that prevent smoothing them as one patch. Select the border edges directly, or inspect the selected faces for a handle or surfaces joined at a point.",
            facts.vertices,
        ));
    }
    simple(&graph.keys().copied().collect(), &graph, budget)
}
pub(super) fn path(
    ctx: &RegionContext,
    budget: &Budget,
) -> Result<super::smoothed::PathGuide, Problem> {
    let chosen = selected(ctx, budget)?;
    let vertices = &chosen.vertices;
    let graph = &chosen.neighbors;
    if vertices.len() < 2 {
        return Err(Problem::message(
            "Select a vertex path or loop, following edges or stepping across faces.",
        ));
    }
    if !chosen.faces.is_empty() && graph.values().any(|n| n.len() > 2) {
        return filled_boundary(ctx, &chosen, budget).map(|chain| super::smoothed::PathGuide {
            chain,
            boundary: true,
        });
    }
    let isolated: BTreeSet<_> = graph
        .iter()
        .filter_map(|(&v, n)| n.is_empty().then_some(v))
        .collect();
    if !isolated.is_empty() {
        let count = isolated.len();
        let noun = if count == 1 {
            "vertex is"
        } else {
            "vertices are"
        };
        return Err(Problem::vertices(
            &format!(
                "{count} selected {noun} isolated. Connect the path or deselect stray vertices. Use Show Problem Vertices and Frame Selected to find them."
            ),
            isolated,
        ));
    }
    let mut paths = components(graph, budget)?;
    if paths.len() > 1 {
        paths.sort_by_key(|path| (std::cmp::Reverse(path.len()), path.first().copied()));
        let sizes = paths
            .iter()
            .map(|path| path.len().to_string())
            .collect::<Vec<_>>()
            .join(", ");
        return Err(Problem::vertices(
            &format!(
                "The selection contains {} separate paths or loops ({sizes} vertices). Select one path or loop. Show Problem Vertices highlights the other paths.",
                paths.len()
            ),
            vertices.difference(&paths[0]).copied(),
        ));
    }
    let junctions: BTreeSet<_> = graph
        .iter()
        .filter_map(|(&v, n)| (n.len() > 2).then_some(v))
        .collect();
    let chain = if junctions.is_empty() {
        simple(vertices, graph, budget)?
    } else {
        let ends: Vec<_> = graph
            .iter()
            .filter_map(|(&v, n)| (n.len() == 1).then_some(v))
            .collect();
        let routes = if !ends.is_empty() && ends.len() <= 2 {
            covering(ends[0], vertices, graph, budget)?
        } else {
            Vec::new()
        };
        if let Some(route) = routes.into_iter().min_by(|a, b| {
            let length = |route: &Vec<usize>| {
                route
                    .windows(2)
                    .map(|p| mathutils_length(sub(ctx.point(p[1]), ctx.point(p[0]))))
                    .sum::<f64>()
            };
            length(a).total_cmp(&length(b)).then(a.cmp(b))
        }) {
            route
        } else {
            let graph = face_neighbors(ctx, vertices, budget)?;
            match closed(vertices, &graph, budget) {
                Ok(chain) => canonical(chain),
                Err(Problem::Calculation(error)) => return Err(error.into()),
                Err(_) => {
                    return Err(Problem::vertices(
                        "The selection branches, and Topopatch could not find one path through it. Show Problem Vertices highlights the junctions. Select only the path you want to smooth.",
                        junctions,
                    ));
                }
            }
        }
    };
    let stepped = !chosen.complete && crate::path_route::stepped(ctx, &chain, budget)?;
    let checked = if stepped {
        vec![chain[0], *chain.last().unwrap()]
    } else {
        chain.clone()
    };
    let hidden: BTreeSet<_> = checked
        .iter()
        .copied()
        .filter(|&v| {
            ctx.mesh
                .topology
                .vertex_faces()
                .at(v)
                .iter()
                .any(|&f| ctx.flags.hidden.faces[f as usize] != 0)
        })
        .collect();
    if !hidden.is_empty() {
        return Err(Problem::vertices(
            "Moving this path would also move corners of hidden faces. Show Problem Vertices highlights the contact. Reveal the neighboring faces with Alt+H.",
            hidden,
        ));
    }
    ctx.require_visible(checked.iter().copied(), budget)?;
    let bad: BTreeSet<_> = checked
        .iter()
        .flat_map(|&v| ctx.mesh.topology.vertex_edges().at(v).iter().copied())
        .filter(|&e| ctx.linked(e as usize).len() > 2)
        .flat_map(|e| ctx.ends(e as usize))
        .collect();
    if !bad.is_empty() {
        return Err(Problem::vertices(
            "More than two faces share an edge next to the path. Show Problem Vertices highlights the ends of those edges. Inspect them for stray or overlapping faces before smoothing.",
            bad,
        ));
    }
    Ok(super::smoothed::PathGuide {
        chain,
        boundary: false,
    })
}
pub(super) fn circles(ctx: &RegionContext, budget: &Budget) -> Result<Regions, Problem> {
    let chosen = selected(ctx, budget)?;
    resolve_circles(ctx, &chosen, budget)
}
fn resolve_circles(
    ctx: &RegionContext,
    chosen: &Selected,
    budget: &Budget,
) -> Result<Regions, Problem> {
    let mut result = Vec::new();
    for vertices in components(&chosen.neighbors, budget)? {
        budget.check()?;
        if vertices.len() < 3 {
            return Err(Problem::message(
                "Select a filled patch or a closed boundary with at least three points.",
            ));
        }
        let graph = face_neighbors(ctx, &vertices, budget)?;
        let guide = canonical(closed(&vertices, &graph, budget)?);
        let points: Vec<_> = guide.iter().map(|&v| ctx.point(v)).collect();
        let mut route = crate::path_route::routed(ctx, &guide, &points, budget)?;
        if route.len() < 4 || route[0] != *route.last().unwrap() {
            return Err(Problem::message(
                "The circle needs one closed existing-edge boundary.",
            ));
        }
        route.pop();
        let incident: BTreeSet<_> = route
            .iter()
            .flat_map(|&v| {
                ctx.mesh
                    .topology
                    .vertex_edges()
                    .at(v)
                    .iter()
                    .map(|&e| e as usize)
            })
            .collect();
        let barriers = ctx.ring_edges(&route, &incident);
        if barriers.len() != route.len() {
            return Err(Problem::message(
                "The circle boundary has no unique route along existing edges.",
            ));
        }
        let Some(selection::Enclosure {
            faces,
            boundary: border,
        }) = selection::smallest(ctx, *barriers.first().unwrap(), &barriers, budget)?
        else {
            return Err(Problem::message(
                "The routed circle boundary does not enclose one visible filled patch.",
            ));
        };
        if border != barriers {
            return Err(Problem::message(
                "The routed circle boundary does not enclose one visible filled patch.",
            ));
        }
        result.push(crate::region_context::route::Region {
            ring: route,
            faces: faces.into_iter().collect(),
        });
    }
    if result.is_empty() {
        return Err(Problem::message(
            "Select a filled surface patch or its closed boundary.",
        ));
    }
    Ok(result)
}
pub(super) fn stepped_regions(
    ctx: &RegionContext,
    maps: &[crate::region_context::AxisMap],
    budget: &Budget,
) -> Result<Regions, Problem> {
    let chosen = selected(ctx, budget)?;
    let faces: BTreeSet<_> = chosen
        .vertices
        .iter()
        .flat_map(|&v| {
            ctx.mesh
                .topology
                .vertex_faces()
                .at(v)
                .iter()
                .map(|&f| f as usize)
        })
        .collect();
    for f in faces {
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
            return Err(Problem::message(
                "Hidden geometry touches the selected path. Reveal the neighboring faces with Alt+H.",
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
                "More than two faces meet at an edge next to the selected path. Show Problem Vertices selects its ends.",
                junctions,
            ));
        }
    }
    super::images::validate(ctx, maps, budget)?;
    for &root in &chosen.vertices {
        budget.check()?;
        crate::source_reflection::mapped_orbit(root, maps)
            .map_err(|error| Problem::Symmetry(error.surroundings_message()))?;
    }
    let mut result = resolve_circles(ctx, &chosen, budget)?;
    for crate::region_context::route::Region { ring, faces } in &mut result {
        *ring = boundary::resolve(
            ctx,
            &mut faces.iter().copied().collect(),
            true,
            true,
            false,
            None,
            budget,
        )?;
    }
    Ok(result)
}
