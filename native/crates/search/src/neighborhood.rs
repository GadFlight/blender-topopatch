// SPDX-License-Identifier: CC0-1.0
//! Adaptive one-ring acquisition from retained BTR input; stable source row ordering.
use crate::budget::{Budget, valid_seconds};
use crate::flow::FlowVertex;
use crate::row_case::Provenance;
use crate::vector::edge;
use crate::virtual_graph::{FlowEdge, Graph};
use crate::{PointTuple64, errors::Error, mesh_input::MeshInput};
use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};

/// A vertex off the ring, numbered in first-use order, and its position.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct OutsidePoint {
    pub number: usize,
    pub point: PointTuple64,
}

/// A non-rim edge leaving the ring: its ring position and the vertex it reaches.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Port {
    pub ring_index: usize,
    /// Usually `Outside`; a ring vertex when the edge crosses the ring as a chord.
    pub neighbor: FlowVertex,
}

/// What a fill sees of a ring's surroundings in a graph.
#[derive(Clone, Debug, PartialEq)]
pub struct BoundaryRows {
    /// The ring's positions.
    pub points: Vec<PointTuple64>,
    /// How many faces touch each ring vertex.
    pub counts: Vec<usize>,
    /// Each ring vertex's edge count.
    pub valences: Vec<usize>,
    /// Whether every ring vertex has one to three visible quads in a simple fan.
    pub eligible: bool,
    /// Whether every rim edge has exactly one face.
    pub open: bool,
    /// Ring-position pairs joined by a non-rim edge, sorted.
    pub chords: Vec<(usize, usize)>,
    pub outside_points: Vec<OutsidePoint>,
    /// The fan faces, in ring positions (`Inside`) and numbered outside vertices.
    pub outside_faces: Vec<Vec<FlowVertex>>,
    pub ports: Vec<Port>,
    /// The port each port's flow comes back by (`flow::OutsideInput::returns`).
    pub returns: Vec<Option<usize>>,
}

/// A ring vertex's disk neighbor and the key of the edge joining them.
#[derive(Clone, Copy)]
struct Link {
    other: usize,
    key: Provenance,
}

/// The ring's one-ring neighborhood as a graph keyed by source face, edge and vertex rows.
/// No flow is followed through the `replaced` faces, which are planned together with the ring's.
pub fn build(
    mesh: &MeshInput,
    ring: &[usize],
    hidden: &[u8],
    replaced: Option<&BTreeSet<usize>>,
    seconds: Option<f64>,
) -> Result<Graph, Error> {
    let source = &mesh.topology;
    if hidden.len() + 1 != source.offsets.len()
        || ring.iter().any(|&v| v >= mesh.positions.len() / 3)
        || ring.iter().copied().collect::<HashSet<_>>().len() != ring.len()
        || !valid_seconds(seconds)
    {
        return Err(Error::Invalid("Invalid adaptive neighborhood input"));
    }
    let budget = Budget::start(seconds);
    let check = || budget.check();
    check()?;
    if !ring.is_empty() {
        mesh.prepare_neighborhood(&check)?;
    }
    let mut faces = BTreeSet::new();
    let mut edges = BTreeSet::new();
    for &v in ring {
        check()?;
        faces.extend(mesh.vertex_face_rows(v).iter().map(|&r| r as usize));
        edges.extend(mesh.vertex_edge_rows(v).iter().map(|&r| r as usize));
    }
    let faces: Vec<usize> = faces.into_iter().collect();
    for &face in &faces {
        check()?;
        edges.extend(source.face_edges(face).iter().map(|&e| e as usize));
    }
    let edges: Vec<usize> = edges.into_iter().collect();
    let mut vertices = Vec::new();
    let mut rows = HashMap::new();
    let mut add = |v| {
        rows.entry(v).or_insert_with(|| {
            vertices.push(v);
            vertices.len() - 1
        });
    };
    for &v in ring {
        add(v);
    }
    for &face in &faces {
        check()?;
        for &v in source.face_vertices(face) {
            add(v as usize);
        }
    }
    for &edge in &edges {
        check()?;
        let [a, b] = source.ends(edge);
        add(a);
        add(b);
    }
    let mut disk = Vec::with_capacity(vertices.len());
    let mut points = Vec::with_capacity(vertices.len());
    for &v in &vertices {
        check()?;
        let point = &mesh.positions[v * 3..v * 3 + 3];
        points.push((
            f64::from(point[0]),
            f64::from(point[1]),
            f64::from(point[2]),
        ));
        disk.push(
            mesh.vertex_edge_rows(v)
                .iter()
                .filter_map(|&edge| {
                    let edge = edge as usize;
                    if edges.binary_search(&edge).is_err() {
                        return None;
                    }
                    let [a, b] = source.ends(edge);
                    Some(rows[&if a == v { b } else { a }])
                })
                .collect(),
        );
    }
    let mut polygons = Vec::with_capacity(faces.len());
    for &face in &faces {
        check()?;
        polygons.push(
            source
                .face_vertices(face)
                .iter()
                .map(|&v| rows[&(v as usize)])
                .collect(),
        );
    }
    let pairs = edges
        .iter()
        .map(|&e| source.ends(e).map(|v| rows[&v]).into())
        .collect();
    let border: HashSet<usize> = ring.iter().copied().collect();
    let blocked =
        |f: usize| hidden[f] != 0 || replaced.is_some_and(|together| together.contains(&f));
    let mut returns = BTreeMap::new();
    for &vertex in ring {
        for neighbor in mesh.vertex_neighbors(vertex) {
            let start = FlowEdge { vertex, neighbor };
            if let Some(end) = crate::flow_returns::returned(
                mesh,
                &|v| border.contains(&v),
                &blocked,
                start,
                &check,
            )? {
                returns.insert(start, end);
            }
        }
    }
    let visibility = faces.iter().map(|&f| hidden[f] != 0).collect();
    check()?;
    Ok(Graph {
        points,
        faces: polygons,
        hidden: visibility,
        face_keys: faces.into_iter().map(Provenance::Source).collect(),
        edges: pairs,
        edge_keys: edges.into_iter().map(Provenance::Source).collect(),
        disk,
        vertex_keys: vertices.into_iter().map(Provenance::Source).collect(),
        returns: std::sync::Arc::new(returns),
    })
}

/// The boundary of `ring` in `graph`; created elements have no graph key.
pub fn graph_boundary(
    graph: &Graph,
    ring: &[usize],
    seconds: Option<f64>,
) -> Result<BoundaryRows, Error> {
    let indices = validate(graph, ring, seconds)?;
    let Graph {
        points,
        faces: polygons,
        hidden,
        ..
    } = graph;
    let budget = Budget::start(seconds);
    let check = || budget.check();
    check()?;
    let fans = Fans::new(graph, &indices, ring.len(), &check)?;
    let linked = linked(graph, ring, &check)?;
    let rim: HashSet<_> = ring
        .iter()
        .zip(ring.iter().cycle().skip(1))
        .map(|(&a, &b)| edge(a, b))
        .collect();
    let counts: Vec<_> = fans.incident.iter().map(Vec::len).collect();
    let valences = linked.iter().map(Vec::len).collect();
    let eligible = ring.iter().enumerate().all(|(i, &v)| {
        (1..=3).contains(&counts[i])
            && linked[i].len() == counts[i] + 1
            && fans.incident[i]
                .iter()
                .all(|&f| polygons[f].len() == 4 && !hidden[f])
            && linked[i].iter().all(|link| {
                (1..=2).contains(
                    &fans
                        .edge_faces
                        .get(&edge(v, link.other))
                        .copied()
                        .unwrap_or(0),
                )
            })
    });
    let open = rim.iter().all(|e| fans.edge_faces.get(e) == Some(&1));
    let chords = chords(ring, &indices, &linked, &rim);
    let Outside {
        points: outside_points,
        faces: outside_faces,
        ports,
        returns,
    } = outside(graph, ring, &indices, &fans.faces, &linked, &rim, &check)?;
    check()?;
    Ok(BoundaryRows {
        points: ring.iter().map(|&v| points[v]).collect(),
        counts,
        valences,
        eligible,
        open,
        chords,
        outside_points,
        outside_faces,
        ports,
        returns,
    })
}

/// Ring-position pairs joined by a non-rim edge, sorted.
fn chords(
    ring: &[usize],
    indices: &HashMap<usize, usize>,
    linked: &[Vec<Link>],
    rim: &HashSet<(usize, usize)>,
) -> Vec<(usize, usize)> {
    let mut chords = BTreeSet::new();
    for (i, &v) in ring.iter().enumerate() {
        for &Link { other, .. } in &linked[i] {
            if let Some(&j) = indices.get(&other)
                && !rim.contains(&edge(v, other))
            {
                chords.insert(edge(i, j));
            }
        }
    }
    chords.into_iter().collect()
}

/// Validates the graph rows and returns each ring vertex's position in the ring.
fn validate(
    graph: &Graph,
    ring: &[usize],
    seconds: Option<f64>,
) -> Result<HashMap<usize, usize>, Error> {
    let Graph {
        points,
        faces: polygons,
        hidden,
        face_keys,
        edges: pairs,
        edge_keys,
        disk,
        ..
    } = graph;
    let vertices = points.len();
    if polygons.len() != hidden.len()
        || polygons.len() != face_keys.len()
        || pairs.len() != edge_keys.len()
        || disk.len() != vertices
        || ring.iter().any(|&v| v >= vertices)
        || polygons.iter().flatten().any(|&v| v >= vertices)
        || pairs.iter().any(|&(a, b)| a >= vertices || b >= vertices)
        || disk.iter().flatten().any(|&v| v >= vertices)
        || !valid_seconds(seconds)
    {
        return Err(Error::Invalid("Invalid adaptive boundary input"));
    }
    let indices: HashMap<_, _> = ring.iter().enumerate().map(|(i, &v)| (v, i)).collect();
    if indices.len() != ring.len() {
        return Err(Error::Invalid("Repeated adaptive boundary vertex"));
    }
    Ok(indices)
}

/// The faces touching the ring, ordered by face key, with each ring vertex's incident
/// faces and the number of those faces using each edge.
struct Fans {
    faces: Vec<usize>,
    incident: Vec<Vec<usize>>,
    edge_faces: HashMap<(usize, usize), usize>,
}

impl Fans {
    fn new(
        graph: &Graph,
        indices: &HashMap<usize, usize>,
        count: usize,
        check: &dyn Fn() -> Result<(), Error>,
    ) -> Result<Self, Error> {
        let Graph {
            faces: polygons,
            face_keys,
            ..
        } = graph;
        let mut faces: Vec<_> = polygons
            .iter()
            .enumerate()
            .filter_map(|(i, f)| f.iter().any(|v| indices.contains_key(v)).then_some(i))
            .collect();
        // Stable sorting preserves face insertion order when several faces have no key.
        faces.sort_by_key(|&i| face_keys[i]);
        let mut incident = vec![Vec::new(); count];
        let mut edge_faces = HashMap::new();
        for &i in &faces {
            check()?;
            let face = &polygons[i];
            for v in face {
                if let Some(&row) = indices.get(v) {
                    incident[row].push(i);
                }
            }
            for (&a, &b) in face.iter().zip(face.iter().cycle().skip(1)) {
                *edge_faces.entry(edge(a, b)).or_insert(0usize) += 1;
            }
        }
        Ok(Self {
            faces,
            incident,
            edge_faces,
        })
    }
}

/// Each ring vertex's disk neighbors paired with their connecting edge keys.
fn linked(
    graph: &Graph,
    ring: &[usize],
    check: &dyn Fn() -> Result<(), Error>,
) -> Result<Vec<Vec<Link>>, Error> {
    let Graph {
        edges: pairs,
        edge_keys,
        disk,
        ..
    } = graph;
    let keys: HashMap<_, _> = pairs
        .iter()
        .zip(edge_keys)
        .map(|(&(a, b), &key)| (edge(a, b), key))
        .collect();
    let mut linked = Vec::with_capacity(ring.len());
    for &v in ring {
        check()?;
        linked.push(
            disk[v]
                .iter()
                .map(|&other| {
                    keys.get(&edge(v, other))
                        .copied()
                        .map(|key| Link { other, key })
                        .ok_or(Error::Invalid("Disk row has no captured edge"))
                })
                .collect::<Result<Vec<_>, _>>()?,
        );
    }
    Ok(linked)
}

/// The ring's surroundings, with vertices off the ring numbered in first-use order.
struct Outside {
    points: Vec<OutsidePoint>,
    faces: Vec<Vec<FlowVertex>>,
    ports: Vec<Port>,
    returns: Vec<Option<usize>>,
}

/// A non-rim edge leaving a ring vertex, with the edge's key.
struct Start {
    ring_vertex: usize,
    other: usize,
    key: Provenance,
}

/// Numbers the vertices off the ring in first-use order, then returns
/// their points, the fan faces and the sorted ports in that numbering.
fn outside(
    graph: &Graph,
    ring: &[usize],
    indices: &HashMap<usize, usize>,
    faces: &[usize],
    linked: &[Vec<Link>],
    rim: &HashSet<(usize, usize)>,
    check: &dyn Fn() -> Result<(), Error>,
) -> Result<Outside, Error> {
    let Graph {
        points,
        faces: polygons,
        ..
    } = graph;
    let mut ids: HashMap<_, _> = indices
        .iter()
        .map(|(&v, &i)| (v, FlowVertex::inside(i)))
        .collect();
    let mut outside_points = Vec::new();
    let mut add = |v| {
        ids.entry(v).or_insert_with(|| {
            let number = outside_points.len();
            outside_points.push(OutsidePoint {
                number,
                point: points[v],
            });
            FlowVertex::outside(number)
        });
    };
    for &i in faces {
        check()?;
        for &v in &polygons[i] {
            add(v);
        }
    }
    let mut starts = Vec::new();
    for (i, &v) in ring.iter().enumerate() {
        check()?;
        for &Link { other, key } in &linked[i] {
            if !rim.contains(&edge(v, other)) {
                starts.push(Start {
                    ring_vertex: v,
                    other,
                    key,
                });
            }
        }
    }
    // Assign outside point IDs before sorting ports, matching the stored disk order.
    for start in &starts {
        add(start.other);
    }
    starts.sort_by_key(|start| (indices[&start.ring_vertex], start.key));
    let outside_faces = faces
        .iter()
        .map(|&f| polygons[f].iter().map(|v| ids[v]).collect())
        .collect();
    let source = |v: usize| graph.vertex_keys.get(v).and_then(|key| key.source());
    let edges: Vec<_> = starts
        .iter()
        .map(|start| {
            Some(FlowEdge {
                vertex: source(start.ring_vertex)?,
                neighbor: source(start.other)?,
            })
        })
        .collect();
    let numbers: HashMap<_, _> = edges
        .iter()
        .enumerate()
        .filter_map(|(i, edge)| edge.map(|FlowEdge { vertex, neighbor }| ((vertex, neighbor), i)))
        .collect();
    let returns = edges
        .iter()
        .map(|edge| {
            let end = graph.returns.get(edge.as_ref()?)?;
            numbers.get(&(end.vertex, end.neighbor)).copied()
        })
        .collect();
    let ports = starts
        .iter()
        .map(|start| Port {
            ring_index: indices[&start.ring_vertex],
            neighbor: ids[&start.other],
        })
        .collect();
    Ok(Outside {
        points: outside_points,
        faces: outside_faces,
        ports,
        returns,
    })
}
