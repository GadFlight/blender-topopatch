// SPDX-License-Identifier: CC0-1.0
//! Owned bulk input and lazy graph incidence; no Blender objects survive upload.
use crate::errors::Error;
use std::sync::{Arc, OnceLock};

#[derive(Clone)]
pub struct MeshInput {
    pub positions: Arc<Vec<f32>>,
    pub topology: Arc<Topology>,
}

pub struct Topology {
    pub vertices: usize,
    pub edges: Vec<i32>,
    pub offsets: Vec<i32>,
    pub corners: Vec<i32>,
    pub corner_edges: Vec<i32>,
    pub vertex_edges: OnceLock<Incidence>,
    pub vertex_faces: OnceLock<Incidence>,
    pub edge_faces: OnceLock<Incidence>,
}

pub struct Incidence {
    pub offsets: Arc<Vec<i32>>,
    pub edges: Arc<Vec<i32>>,
}

/// A composed phase for Python: its mesh as named buffers, its visibility and selection
/// columns by attribute name, the row maps to its source and the rows each edit created.
pub struct Composition {
    pub context: crate::region_context::RegionContext,
}
impl Composition {
    pub fn origin(&self) -> Result<&crate::region_context::Origin, Error> {
        self.context
            .origin
            .as_ref()
            .ok_or(Error::Invalid("Composed phase lost its source maps"))
    }
    pub fn context_ref(&self) -> &crate::region_context::RegionContext {
        &self.context
    }
    /// The same composition, sharing its buffers.
    pub fn share(&self) -> Self {
        Self {
            context: self.context.shared(),
        }
    }
}

pub fn composed_context(
    result: crate::splice::Composed,
) -> Result<crate::region_context::RegionContext, Error> {
    let mut context = crate::region_context::RegionContext::new(
        &result.mesh,
        result.flags,
        &crate::budget::Budget::start(None),
    )?;
    let maps = result.maps;
    context.origin = Some(crate::region_context::Origin {
        source: result.source,
        faces: maps.face_rows,
        originals: maps.originals,
        vertices: maps.vertex_rows,
        created: Arc::new(result.faces),
        created_vertices: Arc::new(result.vertices),
        rings: Arc::new(result.rings),
        band_maps: None,
    });
    Ok(context)
}
pub fn shared_composition(
    context: &crate::region_context::RegionContext,
) -> Result<Composition, Error> {
    if context.origin.is_none() {
        return Err(Error::Invalid("Composed phase lost its source maps"));
    }
    Ok(Composition {
        context: context.shared(),
    })
}
impl MeshInput {
    pub fn updated(&self, updates: &[crate::Position]) -> Result<Self, Error> {
        if updates.iter().any(|p| !p.fits(self.positions.len() / 3)) {
            return Err(Error::Invalid("Invalid sparse coordinate update"));
        }
        let mut changed = None;
        for &crate::Position {
            vertex: v,
            point: p,
        } in updates
        {
            let current = changed.as_ref().unwrap_or(self.positions.as_ref());
            if (0..3).any(|a| current[3 * v + a].to_bits() != p[a].to_bits()) {
                let points = changed.get_or_insert_with(|| self.positions.as_ref().clone());
                points[3 * v..3 * v + 3].copy_from_slice(&p);
            }
        }
        Ok(Self {
            positions: changed
                .map(Arc::new)
                .unwrap_or_else(|| self.positions.clone()),
            topology: self.topology.clone(),
        })
    }
    /// The number of vertices, edges and faces.
    pub fn counts(&self) -> crate::domains::Domains<usize> {
        crate::domains::Domains {
            vertices: self.positions.len() / 3,
            edges: self.topology.edges.len() / 2,
            faces: self.topology.offsets.len() - 1,
        }
    }
}
impl Incidence {
    pub fn build(vertices: usize, edges: &[i32]) -> Self {
        Self::from_rows(vertices, edges, (0..edges.len()).map(|i| i / 2))
    }

    /// For tables `Topology::validate` has bounded to i32 sizes; without a deadline nothing
    /// else can fail.
    pub fn from_rows(vertices: usize, owners: &[i32], rows: impl Iterator<Item = usize>) -> Self {
        Self::try_from_rows(vertices, owners, rows, &|| Ok(()))
            .expect("validated topology fits i32 incidence and has no deadline")
    }

    pub fn try_from_rows(
        vertices: usize,
        owners: &[i32],
        rows: impl Iterator<Item = usize>,
        check: &dyn Fn() -> Result<(), Error>,
    ) -> Result<Self, Error> {
        if vertices > i32::MAX as usize || owners.len() > i32::MAX as usize {
            return Err(Error::Invalid("Incidence exceeds i32 capacity"));
        }
        let mut offsets = vec![0i32; vertices + 1];
        for (i, &vertex) in owners.iter().enumerate() {
            if i % 4096 == 0 {
                check()?;
            }
            offsets[vertex as usize + 1] += 1;
        }
        for vertex in 0..vertices {
            if vertex % 4096 == 0 {
                check()?;
            }
            offsets[vertex + 1] += offsets[vertex];
        }
        let mut cursor = offsets[..vertices].to_vec();
        let mut packed = vec![0; owners.len()];
        for (i, (&vertex, row)) in owners.iter().zip(rows).enumerate() {
            if i % 4096 == 0 {
                check()?;
            }
            let vertex = vertex as usize;
            packed[cursor[vertex] as usize] = i32::try_from(row)
                .map_err(|_| Error::Invalid("Incidence row exceeds i32 capacity"))?;
            cursor[vertex] += 1;
        }
        check()?;
        Ok(Self {
            offsets: Arc::new(offsets),
            edges: Arc::new(packed),
        })
    }

    pub fn at(&self, row: usize) -> &[i32] {
        &self.edges[self.offsets[row] as usize..self.offsets[row + 1] as usize]
    }
}

/// Packed polygon rows: offsets start at 0, end at the corner count, every polygon has at
/// least three corners, and every corner indexes one of `vertices` rows.
pub fn valid_polygons(offsets: &[i32], corners: &[i32], vertices: usize) -> bool {
    offsets.first() == Some(&0)
        && offsets.last().copied().map(i64::from) == Some(corners.len() as i64)
        && offsets
            .windows(2)
            .all(|pair| pair[0] >= 0 && i64::from(pair[1]) - i64::from(pair[0]) >= 3)
        && corners.iter().all(|&v| v >= 0 && (v as usize) < vertices)
}

/// Blender's displayed polygon area: half the float32 Newell normal's length.
/// `corners` index vertex rows of `positions` and form one polygon in winding order.
pub fn displayed_area(positions: &[f32], corners: &[i32]) -> f32 {
    displayed_area_by(corners, |row| {
        let start = row * 3;
        [positions[start], positions[start + 1], positions[start + 2]]
    })
}

pub fn displayed_area_by(corners: &[i32], point: impl Fn(usize) -> crate::Point) -> f32 {
    newell_area(corners.iter().map(|&row| point(row as usize)))
}

/// Half the float32 Newell normal's length for a polygon given by its corner points.
pub fn newell_area(mut points: impl Iterator<Item = crate::Point>) -> f32 {
    let Some(first) = points.next() else {
        return 0.;
    };
    let mut sums = [0f32; 3];
    let mut a = first;
    for b in points.chain(std::iter::once(first)) {
        for (k, sum) in sums.iter_mut().enumerate() {
            let (u, v) = ((k + 1) % 3, (k + 2) % 3);
            *sum += (a[u] - b[u]) * (a[v] + b[v]);
        }
        a = b;
    }
    ((sums[0] * sums[0] + sums[1] * sums[1]) + sums[2] * sums[2]).sqrt() * 0.5
}

impl MeshInput {
    pub fn from_owned(
        positions: Vec<f32>,
        edges: Vec<i32>,
        offsets: Vec<i32>,
        corners: Vec<i32>,
        corner_edges: Vec<i32>,
    ) -> Result<Self, Error> {
        Self::from_composed(positions, edges, offsets, corners, corner_edges, 0)
    }

    /// Owned tables whose faces before `first_new_face` were carried from a validated mesh
    /// through order-preserving row maps, so only later faces need the corner/edge check.
    /// Every table still gets its range and offset checks.
    pub fn from_composed(
        positions: Vec<f32>,
        edges: Vec<i32>,
        offsets: Vec<i32>,
        corners: Vec<i32>,
        corner_edges: Vec<i32>,
        first_new_face: usize,
    ) -> Result<Self, Error> {
        if !positions.len().is_multiple_of(3) {
            return Err(Error::Invalid("Invalid owned position rows"));
        }
        let topology = Topology {
            vertices: positions.len() / 3,
            edges,
            offsets,
            corners,
            corner_edges,
            vertex_edges: OnceLock::new(),
            vertex_faces: OnceLock::new(),
            edge_faces: OnceLock::new(),
        };
        topology.validate(first_new_face)?;
        Ok(Self {
            positions: Arc::new(positions),
            topology: Arc::new(topology),
        })
    }
}
impl Topology {
    /// The two vertices of edge `e`.
    pub fn ends(&self, e: usize) -> [usize; 2] {
        [self.edges[2 * e] as usize, self.edges[2 * e + 1] as usize]
    }
    /// Last source edge joining the pair, including duplicate or self edges.
    pub fn edge_between(&self, a: usize, b: usize) -> Option<usize> {
        if a >= self.vertices || b >= self.vertices {
            return None;
        }
        let incidence = self.vertex_edges();
        let (a_edges, b_edges) = (incidence.at(a), incidence.at(b));
        let edges = if a_edges.len() <= b_edges.len() {
            a_edges
        } else {
            b_edges
        };
        edges.iter().rev().find_map(|&edge| {
            let edge = edge as usize;
            let ends = self.ends(edge);
            (ends == [a, b] || ends == [b, a]).then_some(edge)
        })
    }
    pub fn face_range(&self, face: usize) -> std::ops::Range<usize> {
        self.offsets[face] as usize..self.offsets[face + 1] as usize
    }
    pub fn face_vertices(&self, face: usize) -> &[i32] {
        &self.corners[self.face_range(face)]
    }
    pub fn face_edges(&self, face: usize) -> &[i32] {
        &self.corner_edges[self.face_range(face)]
    }

    pub fn prepare_edge_faces(&self, check: &dyn Fn() -> Result<(), Error>) -> Result<(), Error> {
        if self.edge_faces.get().is_none() {
            let rows = Incidence::try_from_rows(
                self.edges.len() / 2,
                &self.corner_edges,
                self.corner_faces(),
                check,
            )?;
            let _ = self.edge_faces.set(rows);
        }
        check()
    }
    pub fn edge_faces(&self) -> &Incidence {
        self.edge_faces.get_or_init(|| {
            Incidence::from_rows(
                self.edges.len() / 2,
                &self.corner_edges,
                self.corner_faces(),
            )
        })
    }
}
impl Topology {
    /// The owning face of each corner, in corner order.
    pub fn corner_faces(&self) -> impl Iterator<Item = usize> + '_ {
        self.offsets
            .windows(2)
            .enumerate()
            .flat_map(|(f, w)| std::iter::repeat_n(f, (w[1] - w[0]) as usize))
    }

    /// Lazily built vertex-to-edge rows in source edge order, shared by every consumer.
    pub fn vertex_edges(&self) -> &Incidence {
        self.vertex_edges
            .get_or_init(|| Incidence::build(self.vertices, &self.edges))
    }

    /// Lazily built vertex-to-face rows in corner order, shared by every consumer.
    pub fn vertex_faces(&self) -> &Incidence {
        self.vertex_faces
            .get_or_init(|| Incidence::from_rows(self.vertices, &self.corners, self.corner_faces()))
    }

    fn validate(&self, first_checked_face: usize) -> Result<(), Error> {
        let vertices = self.vertices;
        let edges = self.edges.len() / 2;
        if vertices > i32::MAX as usize
            || self.edges.len() > i32::MAX as usize
            || !valid_polygons(&self.offsets, &self.corners, vertices)
            || self.corners.len() != self.corner_edges.len()
            || self.edges.iter().any(|&v| v < 0 || v as usize >= vertices)
            || self
                .corner_edges
                .iter()
                .any(|&e| e < 0 || e as usize >= edges)
        {
            return Err(Error::Invalid("Invalid mesh offsets or element rows"));
        }
        for face in self.offsets.windows(2).skip(first_checked_face) {
            let start = face[0] as usize;
            let end = face[1] as usize;
            for corner in start..end {
                let a = self.corners[corner];
                let b = self.corners[if corner + 1 == end { start } else { corner + 1 }];
                let edge = self.corner_edges[corner] as usize * 2;
                if !((self.edges[edge] == a && self.edges[edge + 1] == b)
                    || (self.edges[edge] == b && self.edges[edge + 1] == a))
                {
                    return Err(Error::Invalid(
                        "Corner edge does not join consecutive face vertices",
                    ));
                }
            }
        }
        Ok(())
    }
}

impl MeshInput {
    pub fn prepare_neighborhood(&self, check: &dyn Fn() -> Result<(), Error>) -> Result<(), Error> {
        let source = &self.topology;
        // Publish complete indices only. A cancelled face index must not poison later reuse.
        self.prepare_vertex_edges(check)?;
        if source.vertex_faces.get().is_none() {
            let index = Incidence::try_from_rows(
                source.vertices,
                &source.corners,
                source.corner_faces(),
                check,
            )?;
            let _ = source.vertex_faces.set(index);
        }
        check()
    }

    /// Build the vertex-edge index under a deadline unless it is already cached.
    pub fn prepare_vertex_edges(&self, check: &dyn Fn() -> Result<(), Error>) -> Result<(), Error> {
        let source = &self.topology;
        if source.vertex_edges.get().is_none() {
            let index = Incidence::try_from_rows(
                source.vertices,
                &source.edges,
                (0..source.edges.len()).map(|i| i / 2),
                check,
            )?;
            let _ = source.vertex_edges.set(index);
        }
        Ok(())
    }

    /// The other endpoint of each incident edge, in source edge order.
    pub fn vertex_neighbors(&self, vertex: usize) -> impl Iterator<Item = usize> + '_ {
        let edges = &self.topology.edges;
        self.vertex_edge_rows(vertex).iter().map(move |&edge| {
            let (a, b) = (edges[edge as usize * 2], edges[edge as usize * 2 + 1]);
            (if a as usize == vertex { b } else { a }) as usize
        })
    }

    /// One captured vertex position. Panics when `v` is not a captured row.
    pub fn point(&self, v: usize) -> crate::Point {
        std::array::from_fn(|axis| self.positions[3 * v + axis])
    }

    /// Captured coordinates widened to f64, one row per vertex.
    pub fn points_f64(&self) -> Vec<[f64; 3]> {
        self.positions
            .as_chunks::<3>()
            .0
            .iter()
            .map(|p| p.map(f64::from))
            .collect()
    }

    pub fn vertex_edge_rows(&self, vertex: usize) -> &[i32] {
        self.topology.vertex_edges().at(vertex)
    }

    pub fn vertex_face_rows(&self, vertex: usize) -> &[i32] {
        self.topology.vertex_faces().at(vertex)
    }

    pub fn points(&self, rows: &[usize]) -> Result<Vec<crate::Point>, Error> {
        rows.iter()
            .map(|&row| {
                if row >= self.positions.len() / 3 {
                    return Err(Error::Invalid("Vertex row outside captured mesh"));
                }
                let start = row * 3;
                Ok([
                    self.positions[start],
                    self.positions[start + 1],
                    self.positions[start + 2],
                ])
            })
            .collect()
    }
}
