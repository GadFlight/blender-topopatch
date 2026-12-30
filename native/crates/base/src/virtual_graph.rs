// SPDX-License-Identifier: CC0-1.0
//! Stable virtual graph transformations, without Blender geometry or native handles.
use crate::PointTuple64;
use crate::errors::Error;
use crate::row_case::Provenance;
use crate::vector::edge;
use std::collections::{BTreeMap, HashMap, HashSet};
use std::sync::Arc;

type Edge = (usize, usize);

/// The source row of a captured element, which must not be a created one.
pub fn captured(key: Provenance) -> Result<usize, Error> {
    key.source()
        .ok_or(Error::Invalid("A created graph element has no source row"))
}

/// A border edge of a patch in source rows, named from the patch: a flow leaves or enters it by
/// the edge from its border `vertex` to the outside `neighbor`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub struct FlowEdge {
    pub vertex: usize,
    pub neighbor: usize,
}

/// A neighborhood graph: positions, faces with visibility and source keys, edges with
/// source keys, each vertex's disk neighbors and source vertex keys.
#[derive(Clone, Debug, PartialEq)]
pub struct Graph {
    pub points: Vec<PointTuple64>,
    pub faces: Vec<Vec<usize>>,
    pub hidden: Vec<bool>,
    pub face_keys: Vec<Provenance>,
    pub edges: Vec<Edge>,
    pub edge_keys: Vec<Provenance>,
    pub disk: Vec<Vec<usize>>,
    pub vertex_keys: Vec<Provenance>,
    /// Where each flow that leaves the ring comes back to it (`flow_returns::returned`).
    pub returns: Arc<BTreeMap<FlowEdge, FlowEdge>>,
}

/// Source keys of the faces, edges and vertices a replacement removes.
pub struct Removed {
    pub faces: HashSet<usize>,
    pub edges: HashSet<usize>,
    pub vertices: HashSet<usize>,
}

pub fn validate(graph: &Graph) -> Result<(), Error> {
    let Graph {
        points,
        faces,
        hidden,
        face_keys,
        edges,
        edge_keys,
        disk,
        vertex_keys,
        ..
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

pub fn prepared(
    graph: Graph,
    count: usize,
    removed: Removed,
    positions: HashMap<usize, PointTuple64>,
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
        returns,
    } = graph;
    if count > points.len() || vertex_keys.len() != points.len() || disk.len() != points.len() {
        return Err(Error::Invalid("Incomplete prepared graph rows"));
    }
    let Removed {
        faces: removed_faces,
        edges: removed_edges,
        vertices: removed_vertices,
    } = removed;
    let kept_faces: Vec<_> = (0..faces.len())
        .filter(|&i| {
            face_keys[i]
                .source()
                .is_none_or(|key| !removed_faces.contains(&key))
        })
        .collect();
    let kept_edges: Vec<_> = (0..edges.len())
        .filter(|&i| {
            edge_keys[i]
                .source()
                .is_none_or(|key| !removed_edges.contains(&key))
        })
        .collect();
    let removed_pairs: HashSet<_> = edges
        .iter()
        .zip(&edge_keys)
        .filter_map(|(&(a, b), key)| removed_edges.contains(&key.source()?).then_some(edge(a, b)))
        .collect();
    for &i in &kept_faces {
        let face = &faces[i];
        if (0..face.len())
            .any(|j| removed_pairs.contains(&edge(face[j], face[(j + 1) % face.len()])))
        {
            return Err(Error::Solve {
                message: "Edges inside this patch also belong to faces outside it. Replacing them would remove part of the other surface.",
                reasons: 0,
            });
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
    if ordered.iter().any(|&v| {
        vertex_keys[v]
            .source()
            .is_some_and(|key| removed_vertices.contains(&key))
    }) {
        return Err(Error::Solve {
            message: "A removed patch vertex still has exterior attachments",
            reasons: 0,
        });
    }
    let pairs: HashSet<_> = kept_edges
        .iter()
        .map(|&i| edge(edges[i].0, edges[i].1))
        .collect();
    Ok(Graph {
        points: ordered
            .iter()
            .map(|&v| {
                vertex_keys[v]
                    .source()
                    .and_then(|key| positions.get(&key).copied())
                    .unwrap_or(points[v])
            })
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
        returns,
    })
}
