// SPDX-License-Identifier: CC0-1.0
//! Completed disk quality from retained topology; unsupported border cases keep the general path.
use crate::flow::FlowVertex;
use crate::{budget::Budget, errors::Error, mesh_input::MeshInput};

pub struct Flags<'a> {
    pub vertices: &'a [u8],
    pub edges: &'a [u8],
    pub faces: &'a [u8],
}

use std::collections::{BTreeSet, HashMap, HashSet};

/// A completed fill's measured flow and cell quality (`result_quality.ResultQuality`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Quality {
    pub worst_cell: f64,
    pub considered: usize,
    pub exits: usize,
    /// `fill_score::Routing::helical`.
    pub helical: usize,
    pub poles: usize,
    pub mean_cell: f64,
    pub path_cost: f64,
    pub shape_cost: f64,
    pub faces: usize,
    /// `fill_score::Cells::spread`, averaged over the regions by their face counts.
    pub spread: f64,
}

impl Quality {
    pub fn cost(self) -> f64 {
        crate::fill_score::cost(
            self.path_cost,
            crate::fill_score::Routing {
                considered: self.considered,
                exits: self.exits,
                helical: self.helical,
                poles: self.poles,
            },
            self.shape_cost,
        )
    }

    /// The measurements of a completed fill. Its layout search already chose between seam
    /// crossings and cell depths; completed fills of one request differ in other ways.
    pub fn measures(
        self,
        fit: crate::fill_score::Fit,
        gap: Option<f64>,
        allowances: usize,
    ) -> crate::fill_score::Measures {
        crate::fill_score::Measures {
            fit,
            faces: self.faces,
            quality: self.cost(),
            spread: self.spread,
            shallow: 0.,
            seam: 0.,
            allowances,
            gap,
        }
    }

    pub fn improved_cost(cost: f64, previous: Option<f64>) -> Option<f64> {
        (cost.is_finite() && previous.is_none_or(|old| cost < old - 1e-5 * old.abs().max(1.)))
            .then_some(cost)
    }
}

fn outside(
    graph: crate::virtual_graph::Graph,
    rims: &[Vec<usize>],
    indices: &HashMap<usize, usize>,
    band: bool,
    budget: &Budget,
) -> Result<crate::flow::OutsideInput, Error> {
    let count = rims.iter().map(Vec::len).sum::<usize>();
    if !band {
        let rows = crate::neighborhood::graph_boundary(
            &graph,
            &(0..count).collect::<Vec<_>>(),
            budget.remaining(),
        )?;
        return Ok(crate::flow::OutsideInput {
            outside: rows
                .outside_points
                .into_iter()
                .map(|o| (o.number as u32, [o.point.0, o.point.1, o.point.2]))
                .collect(),
            faces: rows.outside_faces,
            ports: rows
                .ports
                .into_iter()
                .map(|port| crate::flow::Port {
                    vertex: FlowVertex::inside(port.ring_index),
                    neighbor: port.neighbor,
                })
                .collect(),
            returns: rows.returns,
        });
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
    /// A port from a rim vertex to an outside neighbour, with its source edge key.
    struct Start {
        vertex: usize,
        other: usize,
        key: crate::row_case::Provenance,
    }
    let mut starts = Vec::new();
    for v in 0..count {
        budget.check()?;
        for &other in &graph.disk[v] {
            let edge = crate::vector::edge(v, other);
            if !barriers.contains(&edge) {
                starts.push(Start {
                    vertex: v,
                    other,
                    key: keys[&edge],
                });
            }
        }
    }
    starts.sort_unstable_by_key(|start| (start.vertex, start.key));
    let local = |v: usize| {
        if v < count {
            FlowVertex::inside(v)
        } else {
            FlowVertex::outside(v - count)
        }
    };
    Ok(crate::flow::OutsideInput {
        outside: graph
            .points
            .iter()
            .enumerate()
            .skip(count)
            .map(|(v, p)| ((v - count) as u32, [p.0, p.1, p.2]))
            .collect(),
        faces: graph
            .faces
            .into_iter()
            .filter(|f| f.iter().any(|&v| v < count))
            .map(|f| f.into_iter().map(local).collect())
            .collect(),
        ports: starts
            .into_iter()
            .map(|start| crate::flow::Port {
                vertex: local(start.vertex),
                neighbor: local(start.other),
            })
            .collect(),
        // The order around the border that tells a screw thread needs a single border.
        returns: Vec::new(),
    })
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

/// A connected group of selected faces, ordered by its lowest edge.
struct Component {
    min_edge: usize,
    faces: Vec<usize>,
}

pub fn measure(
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
        components.push(Component { min_edge, faces });
    }
    components.sort_by_key(|c| c.min_edge);
    let mut regions = Vec::new();
    for Component { faces, .. } in components {
        let Some(ring) = boundary(mesh, &faces, flags, &budget)? else {
            return Ok(None);
        };
        regions.push(crate::region_context::route::Band {
            rims: vec![ring],
            faces,
        });
    }
    score(mesh, regions, flags, false, &budget).map(Some)
}

/// Gather paths in the retained exterior of the replacement's fixed rims.
fn replacement_exterior(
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
        .collect();
    let graph = crate::virtual_graph::prepared(
        crate::neighborhood::build(mesh, &ring, face_flags, None, budget.remaining())?,
        ring.len(),
        crate::virtual_graph::Removed {
            faces: included,
            edges: removed_edges,
            vertices: HashSet::new(),
        },
        HashMap::new(),
    )?;
    outside(graph, rims, &indices, band, budget)
}

pub fn score(
    mesh: &MeshInput,
    regions: Vec<crate::region_context::route::Band>,
    flags: &Flags<'_>,
    band: bool,
    budget: &Budget,
) -> Result<Quality, Error> {
    let t = &mesh.topology;
    /// One region's edge flow and corner shape.
    struct Measured {
        flow: crate::flow::Score,
        shape: crate::explore::Shape,
    }
    let mut scores = Vec::new();
    let mut triangles = 0;
    for crate::region_context::route::Band { rims, faces } in regions {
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
        let input = crate::flow::Geometry {
            points,
            faces: polygons,
        };
        let outside = replacement_exterior(mesh, &rims, &faces, flags.faces, band, budget)?;
        crate::flow::validate(
            std::slice::from_ref(&input),
            &outside.outside,
            &outside.faces,
            &outside.ports,
            &|| budget.check(),
        )?;
        let flow = crate::flow::evaluate(&input, &outside, &|| budget.check())?;
        let shape =
            crate::explore::polygon_shape_checked(&input.points, &input.faces, &|| budget.check())?;
        // Only a region with one border can end in a central fan.
        let free = if rims.len() == 1 {
            crate::fill_score::free_triangles(budget, ring.len())
        } else {
            0
        };
        triangles += flow.cells.triangles.saturating_sub(free);
        scores.push(Measured { flow, shape });
    }
    let considered = scores.iter().map(|s| s.flow.considered).sum::<usize>();
    let count = scores.len() as f64;
    let faces = scores.iter().map(|s| s.flow.cells.faces).sum::<usize>();
    Ok(Quality {
        faces,
        spread: scores
            .iter()
            .map(|s| s.flow.cells.faces as f64 * s.flow.cells.spread)
            .sum::<f64>()
            / faces.max(1) as f64,
        shape_cost: scores.iter().map(|s| s.flow.cells.cost).sum::<f64>() / count
            + crate::fill_score::triangle_cost(triangles, 0),
        worst_cell: scores.iter().map(|s| s.shape.worst).fold(0., f64::max),
        considered,
        exits: scores.iter().map(|s| s.flow.exits).sum(),
        helical: scores.iter().map(|s| s.flow.helical).sum(),
        poles: scores.iter().map(|s| s.flow.poles).sum(),
        mean_cell: scores.iter().map(|s| s.shape.mean).sum::<f64>() / count,
        path_cost: scores
            .iter()
            .map(|s| s.flow.considered as f64 * s.flow.path_cost)
            .sum::<f64>()
            / considered.max(1) as f64,
    })
}
