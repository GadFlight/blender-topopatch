// SPDX-License-Identifier: CC0-1.0
//! Completed disk quality from retained topology; unsupported border cases keep the general path.
use crate::{budget::Budget, errors::Error, mesh_input::MeshInput};

pub(crate) struct Flags<'a> {
    pub vertices: &'a [u8],
    pub edges: &'a [u8],
    pub faces: &'a [u8],
}

use std::collections::{BTreeSet, HashMap, HashSet};

pub(crate) type QualityRows = (f64, f64, usize, usize, usize, f64, f64, f64, f64, f64, f64);

#[derive(Clone, Copy, Debug)]
pub(crate) struct Quality {
    pub worst_cell: f64,
    pub worst_bend: f64,
    pub considered: usize,
    pub exits: usize,
    pub poles: usize,
    pub mean_cell: f64,
    pub mean_bend: f64,
    pub mean_winding: f64,
    pub worst_winding: f64,
    pub path_cost: f64,
    pub shape_cost: f64,
}

impl Quality {
    pub(crate) fn cost(self) -> f64 {
        crate::fill_score::cost(
            self.path_cost,
            self.considered,
            self.exits,
            self.poles,
            self.shape_cost,
        )
    }

    pub(crate) fn placement(
        self,
        gap: f64,
        budget: &crate::budget::Budget,
    ) -> crate::fill_score::Rank {
        crate::fill_score::Rank::measured(0., None, 0, self.cost(), gap, budget)
    }

    pub(crate) fn improved_cost(cost: f64, previous: Option<f64>) -> Option<f64> {
        (cost.is_finite() && previous.is_none_or(|old| cost < old - 1e-5 * old.abs().max(1.)))
            .then_some(cost)
    }

    pub(crate) fn rows(self) -> QualityRows {
        (
            self.worst_cell,
            self.worst_bend,
            self.considered,
            self.exits,
            self.poles,
            self.mean_cell,
            self.mean_bend,
            self.mean_winding,
            self.worst_winding,
            self.path_cost,
            self.shape_cost,
        )
    }
}

#[cfg(test)]
#[path = "../../tests/native_result_quality.rs"]
mod tests;

fn outside(
    graph: crate::virtual_graph::Graph,
    rims: &[Vec<usize>],
    indices: &HashMap<usize, usize>,
    band: bool,
    budget: &Budget,
) -> Result<crate::flow::OutsideInput, Error> {
    let count = rims.iter().map(Vec::len).sum::<usize>();
    if !band {
        let rows = crate::neighborhood::boundary(
            &(
                graph.points,
                graph.faces,
                graph.hidden,
                graph.face_keys,
                graph.edges,
                graph.edge_keys,
                graph.disk,
            ),
            &(0..count).collect::<Vec<_>>(),
            budget.remaining(),
        )?;
        return Ok((
            rows.6
                .into_iter()
                .map(|(v, p)| (v, [p.0, p.1, p.2]))
                .collect(),
            rows.7,
            rows.8.into_iter().map(|(a, b)| (a as i64, b)).collect(),
        ));
    }
    let barriers: HashSet<_> = rims
        .iter()
        .flat_map(|rim| {
            (0..rim.len())
                .map(|i| crate::vector::edge(indices[&rim[i]], indices[&rim[(i + 1) % rim.len()]]))
        })
        .collect();
    let keys: HashMap<_, _> = graph
        .edges
        .iter()
        .zip(&graph.edge_keys)
        .map(|(&(a, b), &key)| (crate::vector::edge(a, b), key))
        .collect();
    let mut starts = Vec::new();
    for v in 0..count {
        budget.check()?;
        for &other in &graph.disk[v] {
            let edge = crate::vector::edge(v, other);
            if !barriers.contains(&edge) {
                starts.push((v, other, keys[&edge]));
            }
        }
    }
    starts.sort_unstable_by_key(|&(v, _, key)| (v, key));
    let local = |v: usize| {
        if v < count {
            v as i64
        } else {
            count as i64 - v as i64 - 1
        }
    };
    Ok((
        graph
            .points
            .iter()
            .enumerate()
            .filter(|(v, _)| *v >= count)
            .map(|(v, p)| (local(v), [p.0, p.1, p.2]))
            .collect(),
        graph
            .faces
            .into_iter()
            .filter(|f| f.iter().any(|&v| v < count))
            .map(|f| f.into_iter().map(local).collect())
            .collect(),
        starts
            .into_iter()
            .map(|(v, other, _)| (local(v), local(other)))
            .collect(),
    ))
}

fn boundary(
    mesh: &MeshInput,
    faces: &[usize],
    flags: &Flags<'_>,
    budget: &Budget,
) -> Result<Option<Vec<usize>>, Error> {
    let t = &mesh.topology;
    let mut vertices = HashSet::new();
    let mut uses = HashMap::<usize, usize>::new();
    for &f in faces {
        budget.check()?;
        if flags.faces[f] != 0 {
            return Ok(None);
        }
        vertices.extend(t.face_vertices(f).iter().map(|&v| v as usize));
        for &e in t.face_edges(f) {
            *uses.entry(e as usize).or_default() += 1;
        }
    }
    if vertices.len() + faces.len() != uses.len() + 1
        || vertices.iter().any(|&v| flags.vertices[v] != 0)
        || uses
            .keys()
            .any(|&e| flags.edges[e] != 0 || t.edge_faces().at(e).len() > 2)
    {
        return Ok(None);
    }
    let mut neighbors: HashMap<usize, Vec<usize>> = HashMap::new();
    for (&e, &count) in &uses {
        if count != 1 {
            continue;
        }
        if t.edge_faces()
            .at(e)
            .iter()
            .any(|&f| flags.faces[f as usize] != 0)
        {
            return Ok(None);
        }
        let [a, b] = t.ends(e);
        neighbors.entry(a).or_default().push(b);
        neighbors.entry(b).or_default().push(a);
    }
    // Duplicate or self-loop edges give a vertex two equal neighbours.
    if neighbors.len() < 3
        || neighbors
            .values()
            .any(|row| row.len() != 2 || row[0] == row[1])
    {
        return Ok(None);
    }
    let start = *neighbors.keys().min().unwrap();
    let mut ring = vec![start];
    let mut seen = HashSet::from([start]);
    let (mut previous, mut current) = (start, *neighbors[&start].iter().min().unwrap());
    while current != start {
        budget.check()?;
        if !seen.insert(current) {
            return Ok(None);
        }
        ring.push(current);
        let next = *neighbors[&current]
            .iter()
            .find(|&&v| v != previous)
            .unwrap();
        previous = current;
        current = next;
    }
    if ring.len() != neighbors.len() {
        return Ok(None);
    }
    let source_faces: HashSet<_> = faces.iter().copied().collect();
    let first_edge = *uses
        .keys()
        .find(|&&e| {
            let [a, b] = t.ends(e);
            (a == ring[0] && b == ring[1]) || (a == ring[1] && b == ring[0])
        })
        .unwrap();
    let f = *t
        .edge_faces()
        .at(first_edge)
        .iter()
        .filter(|&&f| source_faces.contains(&(f as usize)))
        .min()
        .unwrap() as usize;
    let corners = t.face_vertices(f);
    let row = corners.iter().position(|&v| v as usize == ring[0]).unwrap();
    if corners[(row + 1) % corners.len()] as usize != ring[1] {
        ring[1..].reverse();
    }
    Ok(Some(ring))
}

pub(crate) fn measure(
    mesh: &MeshInput,
    selected: Vec<usize>,
    flags: &Flags<'_>,
    seconds: Option<f64>,
) -> Result<Option<Quality>, Error> {
    let t = &mesh.topology;
    if !crate::budget::valid_seconds(seconds)
        || selected.is_empty()
        || selected.iter().any(|&f| f >= t.offsets.len() - 1)
        || flags.vertices.len() != mesh.positions.len() / 3
        || flags.edges.len() != t.edges.len() / 2
        || flags.faces.len() != t.offsets.len() - 1
    {
        return Err(Error::Invalid(
            "No valid completed patch is available for quality comparison",
        ));
    }
    let budget = Budget::start(seconds);
    mesh.prepare_neighborhood(&|| budget.check())?;
    t.prepare_edge_faces(&|| budget.check())?;
    let mut remaining: BTreeSet<_> = selected.into_iter().collect();
    let mut components = Vec::new();
    while let Some(seed) = remaining.pop_first() {
        let mut pending = vec![seed];
        let mut faces = vec![seed];
        let mut min_edge = usize::MAX;
        while let Some(f) = pending.pop() {
            budget.check()?;
            for &e in t.face_edges(f) {
                min_edge = min_edge.min(e as usize);
                for &other in t.edge_faces().at(e as usize) {
                    if remaining.remove(&(other as usize)) {
                        faces.push(other as usize);
                        pending.push(other as usize);
                    }
                }
            }
        }
        faces.sort_unstable();
        components.push((min_edge, faces));
    }
    components.sort_by_key(|c| c.0);
    let mut regions = Vec::new();
    for (_, faces) in components {
        let Some(ring) = boundary(mesh, &faces, flags, &budget)? else {
            return Ok(None);
        };
        regions.push((vec![ring], faces));
    }
    score(mesh, regions, flags, false, &budget).map(Some)
}

/// Gather paths in the retained exterior of the replacement's fixed rims.
pub(crate) fn replacement_exterior(
    mesh: &MeshInput,
    rims: &[Vec<usize>],
    faces: &[usize],
    face_flags: &[u8],
    band: bool,
    budget: &Budget,
) -> Result<crate::flow::OutsideInput, Error> {
    let t = &mesh.topology;
    let ring: Vec<_> = rims.iter().flatten().copied().collect();
    let indices = ring.iter().enumerate().map(|(i, &v)| (v, i)).collect();
    let included: HashSet<_> = faces.iter().copied().collect();
    let edges: HashSet<_> = faces
        .iter()
        .flat_map(|&f| t.face_edges(f).iter().map(|&e| e as usize))
        .collect();
    let removed_edges: HashSet<_> = edges
        .into_iter()
        .filter(|&e| {
            t.edge_faces()
                .at(e)
                .iter()
                .all(|&f| included.contains(&(f as usize)))
        })
        .map(|e| e as i64)
        .collect();
    let rows = crate::neighborhood::build(mesh, &ring, face_flags, budget.remaining())?;
    let graph = crate::virtual_graph::prepared(
        crate::virtual_graph::Graph::captured(rows),
        ring.len(),
        (
            included.iter().map(|&f| f as i64).collect(),
            removed_edges,
            HashSet::new(),
        ),
        HashMap::new(),
    )?;
    outside(graph, rims, &indices, band, budget)
}

pub(crate) fn score(
    mesh: &MeshInput,
    regions: Vec<(Vec<Vec<usize>>, Vec<usize>)>,
    flags: &Flags<'_>,
    band: bool,
    budget: &Budget,
) -> Result<Quality, Error> {
    let t = &mesh.topology;
    let mut scores = Vec::new();
    for (rims, faces) in regions {
        let ring: Vec<_> = rims.iter().flatten().copied().collect();
        let mut vertices = ring.clone();
        let rim: HashSet<_> = ring.iter().copied().collect();
        let interior: BTreeSet<_> = faces
            .iter()
            .flat_map(|&f| t.face_vertices(f).iter().map(|&v| v as usize))
            .filter(|v| !rim.contains(v))
            .collect();
        vertices.extend(interior);
        let indices: HashMap<_, _> = vertices.iter().enumerate().map(|(i, &v)| (v, i)).collect();
        let points = vertices
            .iter()
            .map(|&v| mesh.point(v).map(f64::from))
            .collect();
        let polygons = faces
            .iter()
            .map(|&f| {
                t.face_vertices(f)
                    .iter()
                    .map(|&v| indices[&(v as usize)])
                    .collect()
            })
            .collect();
        let input = (points, polygons);
        let (outside, outside_faces, ports) =
            replacement_exterior(mesh, &rims, &faces, flags.faces, band, budget)?;
        crate::flow::validate(
            std::slice::from_ref(&input),
            &outside,
            &outside_faces,
            &ports,
            &|| budget.check(),
        )?;
        let flow =
            crate::flow::evaluate(&input, &outside, &outside_faces, &ports, &|| budget.check())?;
        let shape = crate::explore::polygon_shape_checked(&input.0, &input.1, &|| budget.check())?;
        scores.push((flow, shape));
    }
    let considered = scores.iter().map(|(f, _)| f.considered).sum::<usize>();
    let count = scores.len() as f64;
    let triangles = scores.iter().map(|(f, _)| f.cells.triangles).sum();
    Ok(Quality {
        shape_cost: scores.iter().map(|(f, _)| f.cells.cost).sum::<f64>() / count
            + crate::fill_score::Goal::default().penalty(triangles),
        worst_cell: scores.iter().map(|(_, s)| s[1]).fold(0., f64::max),
        worst_bend: scores.iter().map(|(f, _)| f.worst_bend).fold(0., f64::max),
        considered,
        exits: scores.iter().map(|(f, _)| f.exits).sum(),
        poles: scores.iter().map(|(f, _)| f.poles).sum(),
        mean_cell: scores.iter().map(|(_, s)| s[0]).sum::<f64>() / count,
        mean_bend: scores.iter().map(|(f, _)| f.mean_bend).sum::<f64>() / count,
        mean_winding: scores.iter().map(|(f, _)| f.mean_winding).sum::<f64>() / count,
        worst_winding: scores
            .iter()
            .map(|(f, _)| f.worst_winding)
            .fold(0., f64::max),
        path_cost: scores
            .iter()
            .map(|(f, _)| f.considered as f64 * f.path_cost)
            .sum::<f64>()
            / considered.max(1) as f64,
    })
}
