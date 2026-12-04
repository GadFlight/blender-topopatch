//! Stable virtual graph transformations, without Blender geometry or native handles.
use crate::PointTuple64;
use crate::errors::Error;
use crate::vector::edge;
use pyo3::prelude::*;
use std::collections::{HashMap, HashSet};

type Edge = (usize, usize);
type GraphRows = (
    Vec<PointTuple64>,
    Vec<Vec<usize>>,
    Vec<bool>,
    Vec<i64>,
    Vec<Edge>,
    Vec<i64>,
    Vec<Vec<usize>>,
    Vec<i64>,
);

#[derive(Clone, Debug)]
pub(crate) struct Graph {
    pub(crate) points: Vec<PointTuple64>,
    pub(crate) faces: Vec<Vec<usize>>,
    pub(crate) hidden: Vec<bool>,
    pub(crate) face_keys: Vec<i64>,
    pub(crate) edges: Vec<Edge>,
    pub(crate) edge_keys: Vec<i64>,
    pub(crate) disk: Vec<Vec<usize>>,
    pub(crate) vertex_keys: Vec<i64>,
}

impl Graph {
    pub(crate) fn captured(rows: crate::neighborhood::GraphRows) -> Self {
        let (points, faces, hidden, face_keys, edges, edge_keys, disk, vertex_keys) = rows;
        Self {
            points: points
                .into_iter()
                .map(|(x, y, z)| (x as f64, y as f64, z as f64))
                .collect(),
            faces,
            hidden,
            face_keys: face_keys.into_iter().map(|v| v as i64).collect(),
            edges,
            edge_keys: edge_keys.into_iter().map(|v| v as i64).collect(),
            disk,
            vertex_keys: vertex_keys.into_iter().map(|v| v as i64).collect(),
        }
    }
}

impl From<GraphRows> for Graph {
    fn from(rows: GraphRows) -> Self {
        let (points, faces, hidden, face_keys, edges, edge_keys, disk, vertex_keys) = rows;
        Self {
            points,
            faces,
            hidden,
            face_keys,
            edges,
            edge_keys,
            disk,
            vertex_keys,
        }
    }
}

// Keep the Python tuple contract at the boundary; Rust callers use named fields.
impl<'a, 'py> FromPyObject<'a, 'py> for Graph {
    type Error = PyErr;
    fn extract(obj: Borrowed<'a, 'py, PyAny>) -> PyResult<Self> {
        GraphRows::extract(obj).map(Self::from)
    }
}

impl<'py> IntoPyObject<'py> for Graph {
    type Target = <GraphRows as IntoPyObject<'py>>::Target;
    type Output = <GraphRows as IntoPyObject<'py>>::Output;
    type Error = <GraphRows as IntoPyObject<'py>>::Error;
    fn into_pyobject(self, py: Python<'py>) -> Result<Self::Output, Self::Error> {
        (
            self.points,
            self.faces,
            self.hidden,
            self.face_keys,
            self.edges,
            self.edge_keys,
            self.disk,
            self.vertex_keys,
        )
            .into_pyobject(py)
    }
}

type Removed = (HashSet<i64>, HashSet<i64>, HashSet<i64>);

pub(crate) fn appended(
    mut graph: Graph,
    ring: &[usize],
    points: &[PointTuple64],
    faces: &[Vec<usize>],
    budget: &crate::budget::Budget,
) -> Result<(Graph, Vec<usize>), Error> {
    budget.check()?;
    validate(&graph)?;
    if ring.len() < 3
        || ring.len() > points.len()
        || ring.iter().any(|&v| v >= graph.points.len())
        || ring.iter().collect::<HashSet<_>>().len() != ring.len()
        || graph.disk.len() != graph.points.len()
        || graph.vertex_keys.len() != graph.points.len()
        || points
            .iter()
            .any(|p| !p.0.is_finite() || !p.1.is_finite() || !p.2.is_finite())
        || faces.iter().any(|f| {
            f.len() < 3
                || f.iter().any(|&v| v >= points.len())
                || f.iter().collect::<HashSet<_>>().len() != f.len()
        })
    {
        return Err(Error::Invalid("Invalid appended graph layout"));
    }
    let mut rows = ring.to_vec();
    rows.extend(graph.points.len()..graph.points.len() + points.len() - ring.len());
    graph.points.extend_from_slice(&points[ring.len()..]);
    graph.disk.resize_with(graph.points.len(), Vec::new);
    graph.vertex_keys.resize(graph.points.len(), -1);
    let mut existing: HashSet<_> = graph.edges.iter().map(|&(a, b)| edge(a, b)).collect();
    for face in faces {
        budget.check()?;
        let corners: Vec<_> = face.iter().map(|&v| rows[v]).collect();
        for i in 0..corners.len() {
            let (a, b) = (corners[(i + corners.len() - 1) % corners.len()], corners[i]);
            if existing.insert(edge(a, b)) {
                graph.edges.push((a, b));
                graph.edge_keys.push(-1);
                graph.disk[a].push(b);
                graph.disk[b].push(a);
            }
        }
        graph.faces.push(corners);
        graph.hidden.push(false);
        graph.face_keys.push(-1);
    }
    Ok((graph, rows))
}

pub(crate) fn validate(graph: &Graph) -> Result<(), Error> {
    let Graph {
        points,
        faces,
        hidden,
        face_keys,
        edges,
        edge_keys,
        disk,
        vertex_keys,
    } = graph;
    if faces.len() != hidden.len()
        || faces.len() != face_keys.len()
        || edges.len() != edge_keys.len()
        || disk.len() > points.len()
        || vertex_keys.len() > points.len()
        || faces
            .iter()
            .flatten()
            .chain(disk.iter().flatten())
            .any(|&v| v >= points.len())
        || edges
            .iter()
            .any(|&(a, b)| a >= points.len() || b >= points.len())
    {
        return Err(Error::Invalid("Invalid virtual graph rows"));
    }
    Ok(())
}

pub(crate) fn prepared(
    graph: Graph,
    count: usize,
    removed: Removed,
    positions: HashMap<i64, PointTuple64>,
) -> Result<Graph, Error> {
    validate(&graph)?;
    let Graph {
        points,
        faces,
        hidden,
        face_keys,
        edges,
        edge_keys,
        disk,
        vertex_keys,
    } = graph;
    if count > points.len() || vertex_keys.len() != points.len() || disk.len() != points.len() {
        return Err(Error::Invalid("Incomplete prepared graph rows"));
    }
    let (removed_faces, removed_edges, removed_vertices) = removed;
    let kept_faces: Vec<_> = (0..faces.len())
        .filter(|&i| !removed_faces.contains(&face_keys[i]))
        .collect();
    let kept_edges: Vec<_> = (0..edges.len())
        .filter(|&i| !removed_edges.contains(&edge_keys[i]))
        .collect();
    let removed_pairs: HashSet<_> = edges
        .iter()
        .zip(&edge_keys)
        .filter_map(|(&(a, b), key)| removed_edges.contains(key).then_some(edge(a, b)))
        .collect();
    for &i in &kept_faces {
        let face = &faces[i];
        if (0..face.len())
            .any(|j| removed_pairs.contains(&edge(face[j], face[(j + 1) % face.len()])))
        {
            return Err(Error::Solve(
                "Edges inside this patch also belong to faces outside it. Replacing them would remove part of the other surface.",
                0,
            ));
        }
    }
    let mut rows = vec![usize::MAX; points.len()];
    let mut ordered = Vec::new();
    let mut add = |v: usize| {
        if rows[v] == usize::MAX {
            rows[v] = ordered.len();
            ordered.push(v);
        }
    };
    for v in 0..count {
        add(v);
    }
    for &i in &kept_faces {
        for &v in &faces[i] {
            add(v);
        }
    }
    for &i in &kept_edges {
        let (a, b) = edges[i];
        add(a);
        add(b);
    }
    if ordered
        .iter()
        .any(|&v| removed_vertices.contains(&vertex_keys[v]))
    {
        return Err(Error::Invalid(
            "A removed patch vertex still has exterior attachments",
        ));
    }
    let pairs: HashSet<_> = kept_edges
        .iter()
        .map(|&i| edge(edges[i].0, edges[i].1))
        .collect();
    Ok(Graph {
        points: ordered
            .iter()
            .map(|&v| positions.get(&vertex_keys[v]).copied().unwrap_or(points[v]))
            .collect(),
        faces: kept_faces
            .iter()
            .map(|&i| faces[i].iter().map(|&v| rows[v]).collect())
            .collect(),
        hidden: kept_faces.iter().map(|&i| hidden[i]).collect(),
        face_keys: kept_faces.iter().map(|&i| face_keys[i]).collect(),
        edges: kept_edges
            .iter()
            .map(|&i| (rows[edges[i].0], rows[edges[i].1]))
            .collect(),
        edge_keys: kept_edges.iter().map(|&i| edge_keys[i]).collect(),
        disk: ordered
            .iter()
            .map(|&v| {
                disk[v]
                    .iter()
                    .filter_map(|&other| pairs.contains(&edge(v, other)).then_some(rows[other]))
                    .collect()
            })
            .collect(),
        vertex_keys: ordered.iter().map(|&v| vertex_keys[v]).collect(),
    })
}

pub(crate) fn with_face(
    mut graph: Graph,
    face: Vec<usize>,
    remove_face: Option<usize>,
    remove_edge: Option<HashSet<usize>>,
) -> Result<Graph, Error> {
    validate(&graph)?;
    if face.iter().any(|&v| v >= graph.points.len())
        || remove_edge.as_ref().is_some_and(|e| e.len() != 2)
    {
        return Err(Error::Invalid("Invalid virtual face or edge"));
    }
    let Graph {
        points,
        faces,
        hidden,
        face_keys,
        edges,
        edge_keys,
        disk,
        vertex_keys,
    } = &mut graph;
    let removed = remove_edge.map(|e| {
        let mut e = e.into_iter();
        edge(e.next().unwrap(), e.next().unwrap())
    });
    if let Some(i) = remove_face.filter(|&i| i < faces.len()) {
        faces.remove(i);
        hidden.remove(i);
        face_keys.remove(i);
    }
    let kept: Vec<_> = edges
        .iter()
        .zip(edge_keys.iter())
        .filter(|(e, _)| Some(edge(e.0, e.1)) != removed)
        .map(|(&e, &key)| (e, key))
        .collect();
    *edges = kept.iter().map(|&(e, _)| e).collect();
    *edge_keys = kept.iter().map(|&(_, key)| key).collect();
    let mut existing: HashSet<_> = edges.iter().map(|&(a, b)| edge(a, b)).collect();
    for (i, row) in disk.iter_mut().enumerate() {
        row.retain(|&other| Some(edge(i, other)) != removed);
    }
    disk.resize_with(points.len(), Vec::new);
    for i in 0..face.len() {
        let (a, b) = (face[(i + face.len() - 1) % face.len()], face[i]);
        if existing.insert(edge(a, b)) {
            edges.push((a, b));
            edge_keys.push(-1);
            disk[a].push(b);
            disk[b].push(a);
        }
    }
    faces.push(face);
    hidden.push(false);
    face_keys.push(-1);
    vertex_keys.resize(points.len(), -1);
    Ok(graph)
}

#[pyfunction]
pub fn graph_prepared(
    py: Python<'_>,
    graph: Graph,
    count: usize,
    removed: Removed,
    positions: HashMap<i64, PointTuple64>,
) -> PyResult<Graph> {
    py.detach(|| prepared(graph, count, removed, positions).map_err(PyErr::from))
}

#[pyfunction]
pub fn graph_with_face(
    py: Python<'_>,
    graph: Graph,
    face: Vec<usize>,
    remove_face: Option<usize>,
    remove_edge: Option<HashSet<usize>>,
) -> PyResult<Graph> {
    py.detach(|| with_face(graph, face, remove_face, remove_edge).map_err(PyErr::from))
}

#[cfg(test)]
#[path = "../../tests/native_virtual_graph.rs"]
mod tests;
