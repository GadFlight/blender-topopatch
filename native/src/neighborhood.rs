//! Adaptive one-ring acquisition from retained BTR input; stable source row ordering.
use crate::budget::{Budget, valid_seconds};
use crate::vector::edge;
use crate::{errors::Error, mesh_input::MeshInput};
use std::collections::{BTreeSet, HashMap, HashSet};

pub(crate) type GraphRows = (
    Vec<(f32, f32, f32)>,
    Vec<Vec<usize>>,
    Vec<bool>,
    Vec<usize>,
    Vec<(usize, usize)>,
    Vec<usize>,
    Vec<Vec<usize>>,
    Vec<usize>,
);

pub(crate) fn build(
    mesh: &MeshInput,
    ring: &[usize],
    hidden: &[u8],
    seconds: Option<f64>,
) -> Result<GraphRows, Error> {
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
        points.push((point[0], point[1], point[2]));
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
    let visibility = faces.iter().map(|&f| hidden[f] != 0).collect();
    check()?;
    Ok((
        points, polygons, visibility, faces, pairs, edges, disk, vertices,
    ))
}

// Virtual points retain double precision; their keys may legitimately be -1.
pub(crate) type BoundaryInput = (
    Vec<(f64, f64, f64)>,
    Vec<Vec<usize>>,
    Vec<bool>,
    Vec<i64>,
    Vec<(usize, usize)>,
    Vec<i64>,
    Vec<Vec<usize>>,
);
pub(crate) type BoundaryRows = (
    Vec<(f64, f64, f64)>,
    Vec<usize>,
    Vec<usize>,
    bool,
    bool,
    Vec<(usize, usize)>,
    Vec<(i64, (f64, f64, f64))>,
    Vec<Vec<i64>>,
    Vec<(usize, i64)>,
);

type BoundaryView<'a> = (
    &'a [(f64, f64, f64)],
    &'a [Vec<usize>],
    &'a [bool],
    &'a [i64],
    &'a [(usize, usize)],
    &'a [i64],
    &'a [Vec<usize>],
);

pub(crate) fn boundary(
    graph: &BoundaryInput,
    ring: &[usize],
    seconds: Option<f64>,
) -> Result<BoundaryRows, Error> {
    boundary_view(
        (
            &graph.0, &graph.1, &graph.2, &graph.3, &graph.4, &graph.5, &graph.6,
        ),
        ring,
        seconds,
    )
}

pub(crate) fn graph_boundary(
    graph: &crate::virtual_graph::Graph,
    ring: &[usize],
    seconds: Option<f64>,
) -> Result<BoundaryRows, Error> {
    boundary_view(
        (
            &graph.points,
            &graph.faces,
            &graph.hidden,
            &graph.face_keys,
            &graph.edges,
            &graph.edge_keys,
            &graph.disk,
        ),
        ring,
        seconds,
    )
}

fn boundary_view(
    graph: BoundaryView<'_>,
    ring: &[usize],
    seconds: Option<f64>,
) -> Result<BoundaryRows, Error> {
    let indices = validate(graph, ring, seconds)?;
    let (points, polygons, hidden, ..) = graph;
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
            && linked[i].iter().all(|&(other, _)| {
                (1..=2).contains(&fans.edge_faces.get(&edge(v, other)).copied().unwrap_or(0))
            })
    });
    let open = rim.iter().all(|e| fans.edge_faces.get(e) == Some(&1));
    let chords = chords(ring, &indices, &linked, &rim);
    let (outside_points, outside_faces, ports) =
        outside(graph, ring, &indices, &fans.faces, &linked, &rim, &check)?;
    check()?;
    Ok((
        ring.iter().map(|&v| points[v]).collect(),
        counts,
        valences,
        eligible,
        open,
        chords,
        outside_points,
        outside_faces,
        ports,
    ))
}

/// Ring-position pairs joined by a non-rim edge, sorted.
fn chords(
    ring: &[usize],
    indices: &HashMap<usize, usize>,
    linked: &[Vec<(usize, i64)>],
    rim: &HashSet<(usize, usize)>,
) -> Vec<(usize, usize)> {
    let mut chords = BTreeSet::new();
    for (i, &v) in ring.iter().enumerate() {
        for &(other, _) in &linked[i] {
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
    graph: BoundaryView<'_>,
    ring: &[usize],
    seconds: Option<f64>,
) -> Result<HashMap<usize, usize>, Error> {
    let (points, polygons, hidden, face_keys, pairs, edge_keys, disk) = graph;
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
        graph: BoundaryView<'_>,
        indices: &HashMap<usize, usize>,
        count: usize,
        check: &impl Fn() -> Result<(), Error>,
    ) -> Result<Self, Error> {
        let (_, polygons, _, face_keys, ..) = graph;
        let mut faces: Vec<_> = polygons
            .iter()
            .enumerate()
            .filter_map(|(i, f)| f.iter().any(|v| indices.contains_key(v)).then_some(i))
            .collect();
        // Stable sorting preserves face insertion order when several virtual faces have key -1.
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
    graph: BoundaryView<'_>,
    ring: &[usize],
    check: &impl Fn() -> Result<(), Error>,
) -> Result<Vec<Vec<(usize, i64)>>, Error> {
    let (_, _, _, _, pairs, edge_keys, disk) = graph;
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
                        .map(|key| (other, key))
                        .ok_or(Error::Invalid("Disk row has no captured edge"))
                })
                .collect::<Result<Vec<_>, _>>()?,
        );
    }
    Ok(linked)
}

type Outside = (
    Vec<(i64, (f64, f64, f64))>,
    Vec<Vec<i64>>,
    Vec<(usize, i64)>,
);

/// Numbers the vertices off the ring -1, -2, ... in first-use order, then returns
/// their points, the fan faces and the sorted ports in that numbering.
fn outside(
    graph: BoundaryView<'_>,
    ring: &[usize],
    indices: &HashMap<usize, usize>,
    faces: &[usize],
    linked: &[Vec<(usize, i64)>],
    rim: &HashSet<(usize, usize)>,
    check: &impl Fn() -> Result<(), Error>,
) -> Result<Outside, Error> {
    let (points, polygons, ..) = graph;
    let count = ring.len();
    let mut outside_indices: HashMap<_, _> = indices.iter().map(|(&v, &i)| (v, i as i64)).collect();
    let mut outside_points = Vec::new();
    let mut add = |v| {
        if !outside_indices.contains_key(&v) {
            let id = count as i64 - outside_indices.len() as i64 - 1;
            outside_indices.insert(v, id);
            outside_points.push((id, points[v]));
        }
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
        for &(other, key) in &linked[i] {
            if !rim.contains(&edge(v, other)) {
                starts.push((v, other, key));
            }
        }
    }
    // Assign outside point IDs before sorting ports, matching the stored disk order.
    for &(_, other, _) in &starts {
        add(other);
    }
    starts.sort_by_key(|&(v, _, key)| (indices[&v], key));
    let outside_faces = faces
        .iter()
        .map(|&f| polygons[f].iter().map(|v| outside_indices[v]).collect())
        .collect();
    let ports = starts
        .iter()
        .map(|&(v, other, _)| (indices[&v], outside_indices[&other]))
        .collect();
    Ok((outside_points, outside_faces, ports))
}

#[pyo3::pyfunction]
#[pyo3(signature=(graph, ring, seconds, physical=None))]
pub fn adaptive_boundary(
    py: pyo3::Python<'_>,
    mut graph: BoundaryInput,
    ring: Vec<usize>,
    seconds: Option<f64>,
    physical: Option<HashMap<usize, (f64, f64, f64)>>,
) -> pyo3::PyResult<BoundaryRows> {
    py.detach(|| {
        if let Some(physical) = physical {
            if physical.iter().any(|(&v, p)| {
                v >= graph.0.len() || !p.0.is_finite() || !p.1.is_finite() || !p.2.is_finite()
            }) || ring.iter().any(|&v| v >= graph.0.len())
            {
                return Err(Error::Invalid("Invalid physical adaptive rows"));
            }
            let working = ring.iter().map(|&v| graph.0[v]).collect();
            for (v, point) in physical {
                graph.0[v] = point;
            }
            let mut result = boundary(&graph, &ring, seconds)?;
            result.0 = working;
            Ok(result)
        } else {
            boundary(&graph, &ring, seconds)
        }
    })
    .map_err(pyo3::PyErr::from)
}
