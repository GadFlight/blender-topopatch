// SPDX-License-Identifier: CC0-1.0
//! Shared source eligibility and bounded repair-neighborhood queries; no Python incidence arrays.
use crate::{
    budget::Budget,
    errors::Error,
    mesh_input::{MeshInput, Topology},
};
use std::{
    collections::{BTreeSet, HashSet},
    sync::Arc,
};

#[derive(Clone)]
pub(crate) struct RepairContext {
    topology: Arc<Topology>,
    movable: Arc<Vec<u8>>,
    junctions: Arc<Vec<u8>>,
    hidden_edges: Arc<Vec<u8>>,
    pub(crate) hidden: Arc<Vec<bool>>,
    pub(crate) open_rim: Arc<Vec<bool>>,
}
impl RepairContext {
    pub(crate) fn belongs_to(&self, mesh: &MeshInput) -> bool {
        Arc::ptr_eq(&self.topology, &mesh.topology)
    }

    pub(crate) fn is_movable(&self, vertex: usize) -> bool {
        self.movable[vertex] != 0
    }
    pub(crate) fn geometry_hidden(&self, vertex: usize) -> bool {
        self.hidden[vertex]
            || self
                .topology
                .vertex_edges()
                .at(vertex)
                .iter()
                .any(|&e| self.hidden_edges[e as usize] != 0)
    }

    pub(crate) fn next_layer(
        &self,
        frontier: &[usize],
        reached: &HashSet<usize>,
        budget: &Budget,
    ) -> Result<Vec<usize>, Error> {
        let mut candidates = BTreeSet::new();
        for &v in frontier {
            budget.check()?;
            for &e in self.topology.vertex_edges().at(v) {
                if self.hidden_edges[e as usize] != 0 {
                    continue;
                }
                let ends = &self.topology.edges[2 * e as usize..2 * e as usize + 2];
                let other = if ends[0] as usize == v {
                    ends[1]
                } else {
                    ends[0]
                } as usize;
                if self.is_movable(other) && !reached.contains(&other) {
                    candidates.insert(other);
                }
            }
        }
        Ok(candidates.into_iter().collect())
    }

    pub(crate) fn junction_rows(
        &self,
        vertices: &[usize],
        budget: &Budget,
    ) -> Result<Vec<usize>, Error> {
        let mut candidates = BTreeSet::new();
        for &v in vertices {
            budget.check()?;
            for &e in self.topology.vertex_edges().at(v) {
                if self.junctions[e as usize] != 0 {
                    candidates.extend(
                        self.topology.edges[2 * e as usize..2 * e as usize + 2]
                            .iter()
                            .map(|&v| v as usize),
                    );
                }
            }
        }
        Ok(candidates.into_iter().collect())
    }

    pub(crate) fn from_shared(
        mesh: &MeshInput,
        vertices: &[u8],
        edges: Arc<Vec<u8>>,
        faces: &[u8],
        seconds: Option<f64>,
    ) -> Result<Self, Error> {
        if !crate::budget::valid_seconds(seconds)
            || vertices.len() != mesh.positions.len() / 3
            || edges.len() != mesh.topology.edges.len() / 2
            || faces.len() != mesh.topology.offsets.len() - 1
        {
            return Err(Error::Invalid("Invalid repair source flags"));
        }
        let budget = Budget::start(seconds);
        mesh.prepare_neighborhood(&|| budget.check())?;
        let t = &mesh.topology;
        t.prepare_edge_faces(&|| budget.check())?;
        let mut movable: Vec<_> = vertices.iter().map(|&on| u8::from(on == 0)).collect();
        for (f, &hidden) in faces.iter().enumerate() {
            if f % 1024 == 0 {
                budget.check()?;
            }
            if hidden != 0 {
                for &v in t.face_vertices(f) {
                    movable[v as usize] = 0;
                }
            }
        }
        let hidden = movable.iter().map(|&on| on == 0).collect();
        let mut open_rim = vec![false; movable.len()];
        let mut junctions = vec![0; edges.len()];
        for (e, ends) in t.edges.as_chunks::<2>().0.iter().enumerate() {
            if e % 1024 == 0 {
                budget.check()?;
            }
            let uses = t.edge_faces().at(e).len();
            junctions[e] = u8::from(uses > 2);
            if uses < 2 {
                for &v in ends {
                    movable[v as usize] = 0;
                    open_rim[v as usize] = true;
                }
            }
        }
        Ok(Self {
            topology: t.clone(),
            movable: Arc::new(movable),
            junctions: Arc::new(junctions),
            hidden_edges: edges,
            hidden: Arc::new(hidden),
            open_rim: Arc::new(open_rim),
        })
    }
}
