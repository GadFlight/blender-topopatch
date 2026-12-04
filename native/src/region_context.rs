//! Immutable source flags and incidence shared by selection, boundary and recovery resolution.
use crate::{
    Point,
    budget::Budget,
    errors::{Error, SolveError},
    mesh_input::MeshInput,
    vector::{cross, mathutils_dot, mean, sub},
};
use pyo3::prelude::*;
use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};
use std::sync::{Arc, Mutex};
#[path = "region_adapt.rs"]
pub(crate) mod adapt;
#[path = "region_bands.rs"]
pub(crate) mod bands;
#[path = "region_boundary.rs"]
pub(crate) mod boundary;
#[path = "region_images.rs"]
pub(crate) mod images;
#[path = "path_selection.rs"]
mod paths;
#[path = "polygon_route.rs"]
pub(crate) mod polygon;
#[path = "region_quality.rs"]
pub(crate) mod quality;
#[path = "region_recovery.rs"]
pub(crate) mod recovery;
#[path = "region_selection.rs"]
mod selection;
#[path = "selection_mirror.rs"]
mod selection_mirror;
#[cfg(test)]
#[path = "../../tests/native_source_context.rs"]
mod tests;
#[path = "region_untangle.rs"]
pub(crate) mod untangle;

#[derive(Clone)]
pub(crate) enum Problem {
    Calculation(Error),
    Refused(String, Option<Vec<usize>>),
    Symmetry(&'static str),
    SymmetryMismatch(&'static str),
    Projection(crate::orbits::Failure),
    PathFit(String, Vec<usize>),
    /// The spline solve itself failed; Python raises its typed spline refusal.
    SplineFit(&'static str),
    SourceReflection(usize),
    ConformFace((Vec<usize>, Vec<Point>, Point, f64)),
}
impl From<Error> for Problem {
    fn from(error: Error) -> Self {
        Self::Calculation(error)
    }
}
impl Problem {
    pub(crate) fn message(message: &str) -> Self {
        Self::Refused(message.into(), None)
    }
    pub(crate) fn vertices(message: &str, vertices: impl IntoIterator<Item = usize>) -> Self {
        Self::Refused(message.into(), Some(vertices.into_iter().collect()))
    }
}
pub(crate) fn report<T>(py: Python<'_>, result: Result<T, Problem>) -> PyResult<T> {
    result.map_err(|error| error.exception(py))
}
impl Problem {
    pub(crate) fn is_solve(&self) -> bool {
        match self {
            Self::Calculation(error) => matches!(error, Error::Solve(..)),
            Self::SourceReflection(_) => false,
            _ => true,
        }
    }
    pub(crate) fn exception(self, py: Python<'_>) -> PyErr {
        match self {
            Problem::Calculation(error) => error.into(),
            Problem::Refused(message, vertices) => {
                let error = SolveError::new_err(message);
                if let Some(vertices) = vertices {
                    crate::errors::failure(py, &error)
                        .expect("exception attributes")
                        .vertices(py, vertices)
                        .expect("exception attributes");
                }
                error
            }
            Problem::Symmetry(message) => {
                let error = SolveError::new_err(message);
                crate::errors::failure(py, &error)
                    .expect("exception attributes")
                    .symmetry = true;
                error
            }
            Problem::Projection(failure) => crate::circle_finish::projection(py, failure),
            Problem::SymmetryMismatch(message) => {
                let error = SolveError::new_err(message);
                crate::errors::failure(py, &error)
                    .expect("exception attributes")
                    .symmetry_mismatch = true;
                error
            }
            Problem::PathFit(message, vertices) => {
                let error = SolveError::new_err(message);
                crate::errors::failure(py, &error)
                    .expect("exception attributes")
                    .vertices(py, vertices)
                    .expect("exception attributes");
                crate::errors::failure(py, &error)
                    .expect("exception attributes")
                    .path_fit = true;
                error
            }
            Problem::SplineFit(message) => {
                let error = SolveError::new_err(message);
                crate::errors::failure(py, &error)
                    .expect("exception attributes")
                    .spline_fit = true;
                error
            }
            Problem::ConformFace(face) => {
                let error =
                    SolveError::new_err("Exact mirrored-rim placement damages a neighboring face");
                crate::errors::failure(py, &error)
                    .expect("exception attributes")
                    .conform_face(py, face)
                    .expect("exception attributes");
                error
            }
            Problem::SourceReflection(vertex) => {
                let error = PyErr::from(Error::Reflection);
                crate::errors::failure(py, &error)
                    .expect("exception attributes")
                    .source_reflection_vertex = Some(vertex);
                error
            }
        }
    }
}

pub(crate) const HIDDEN_CONTACT: &str =
    "Hidden geometry touches this operation. Reveal it with Alt+H and try again.";

pub(crate) struct RegionFlags {
    has_hidden: bool,
    pub(crate) hidden_vertices: std::sync::Arc<Vec<u8>>,
    pub(crate) hidden_edges: std::sync::Arc<Vec<u8>>,
    pub(crate) hidden_faces: std::sync::Arc<Vec<u8>>,
    pub(crate) selected_vertices: std::sync::Arc<Vec<u8>>,
    pub(crate) selected_edges: std::sync::Arc<Vec<u8>>,
    pub(crate) selected_faces: std::sync::Arc<Vec<u8>>,
}

impl RegionFlags {
    // Region APIs group visibility first, then selection, in vertex/edge/face order.
    pub(crate) fn columns(&self) -> [&std::sync::Arc<Vec<u8>>; 6] {
        [
            &self.hidden_vertices,
            &self.hidden_edges,
            &self.hidden_faces,
            &self.selected_vertices,
            &self.selected_edges,
            &self.selected_faces,
        ]
    }

    // Mesh composition interleaves visibility and selection for each domain.
    pub(crate) fn mesh_columns(&self) -> [&std::sync::Arc<Vec<u8>>; 6] {
        [
            &self.hidden_vertices,
            &self.selected_vertices,
            &self.hidden_edges,
            &self.selected_edges,
            &self.hidden_faces,
            &self.selected_faces,
        ]
    }
}

#[pyclass(frozen)]
pub(crate) struct RegionContext {
    pub(crate) mesh: MeshInput,
    pub(crate) flags: std::sync::Arc<RegionFlags>,
    pub(crate) origin: Option<Origin>,
    repair_cache: std::sync::Arc<std::sync::OnceLock<crate::repair_topology::RepairContext>>,
    outward_cache: Arc<Mutex<Option<Arc<OutwardMembership>>>>,
    /// Surface-row preparation, shared while the coordinates are unchanged.
    pub(crate) row_cache: Arc<crate::disk_input::RowCache>,
    contact_blocks: Arc<std::sync::OnceLock<untangle::ContactBlocks>>,
}
struct OutwardMembership {
    maps: crate::source_constraints::Maps,
    rim: Vec<usize>,
    interior: HashSet<usize>,
}

#[derive(Clone)]
pub(crate) struct Origin {
    pub source: std::sync::Arc<crate::mesh_input::Topology>,
    pub faces: std::sync::Arc<Vec<i32>>,
    pub created: std::sync::Arc<Vec<Vec<i32>>>,
    pub originals: std::sync::Arc<Vec<i32>>,
    pub vertices: std::sync::Arc<Vec<i32>>,
    pub created_vertices: std::sync::Arc<Vec<Vec<i32>>>,
    pub rings: std::sync::Arc<Vec<Vec<usize>>>,
}
pub(crate) struct Facts {
    pub vertices: BTreeSet<usize>,
    pub edges: BTreeSet<usize>,
    pub boundary: BTreeSet<usize>,
}
pub(crate) type Prepared = (
    RegionContext,
    MeshInput,
    crate::mesh_input::MeshBuffer,
    Vec<crate::mesh_input::MeshBuffer>,
);
impl RegionContext {
    pub(crate) fn prepared_owned(
        &self,
        updates: &[(usize, Point)],
        faces: &[i32],
        vertex_mode: bool,
        edge_mode: bool,
    ) -> Result<Prepared, Error> {
        if faces
            .iter()
            .any(|&f| f < 0 || f as usize >= self.flags.hidden_faces.len())
        {
            return Err(Error::Invalid("Invalid prepared selection faces"));
        }
        let mesh = self.mesh.updated(updates)?;
        let mut selected_faces = vec![0u8; self.flags.hidden_faces.len()];
        for &f in faces {
            selected_faces[f as usize] = u8::from(self.flags.hidden_faces[f as usize] == 0);
        }
        let mut vertices = vec![0u8; self.flags.hidden_vertices.len()];
        let mut edges = vec![0u8; self.flags.hidden_edges.len()];
        for (f, &selected) in selected_faces.iter().enumerate() {
            if selected == 0 {
                continue;
            }
            for &v in self.corners(f) {
                vertices[v as usize] = u8::from(self.flags.hidden_vertices[v as usize] == 0);
            }
            for &e in self.face_edges(f) {
                edges[e as usize] = u8::from(self.flags.hidden_edges[e as usize] == 0);
            }
        }
        if vertex_mode {
            for (e, selected) in edges.iter_mut().enumerate() {
                let [a, b] = self.ends(e);
                *selected = u8::from(
                    vertices[a] != 0 && vertices[b] != 0 && self.flags.hidden_edges[e] == 0,
                );
            }
        }
        if vertex_mode || edge_mode {
            for (f, selected) in selected_faces.iter_mut().enumerate() {
                *selected = u8::from(
                    self.flags.hidden_faces[f] == 0
                        && self.face_edges(f).iter().all(|&e| edges[e as usize] != 0),
                );
            }
        }
        let flags = RegionFlags {
            has_hidden: self.flags.has_hidden,
            hidden_vertices: self.flags.hidden_vertices.clone(),
            hidden_edges: self.flags.hidden_edges.clone(),
            hidden_faces: self.flags.hidden_faces.clone(),
            selected_vertices: std::sync::Arc::new(vertices),
            selected_edges: std::sync::Arc::new(edges),
            selected_faces: std::sync::Arc::new(selected_faces),
        };
        let views = flags
            .columns()
            .into_iter()
            .map(|values| crate::mesh_input::MeshBuffer::flags(values.clone()))
            .collect();
        let mut context = self.with_mesh(&mesh)?;
        context.flags = std::sync::Arc::new(flags);
        let positions = crate::mesh_input::MeshBuffer::positions(mesh.positions.clone());
        Ok((context, mesh, positions, views))
    }
    fn outward_membership(
        &self,
        maps: &crate::source_constraints::Maps,
        budget: &Budget,
    ) -> Result<Arc<OutwardMembership>, Problem> {
        budget.check()?;
        let lock = || {
            self.outward_cache
                .lock()
                .map_err(|_| Error::Invalid("Outward cache unavailable"))
        };
        if let Some(cached) = lock()?.as_ref()
            && (Arc::ptr_eq(&cached.maps, maps) || cached.maps == *maps)
        {
            return Ok(cached.clone());
        }
        let mut rim = BTreeSet::new();
        let regions = match bands::selected(self, budget)? {
            Some(bands) => bands
                .into_iter()
                .map(|(rings, faces)| {
                    rim.extend(rings.iter().flatten().copied());
                    let first = rings.into_iter().next().expect("a band has rims");
                    (first, faces)
                })
                .collect(),
            None => selection::selected(self, true, false, budget)?,
        };
        if rim.is_empty() {
            rim.extend(regions.iter().flat_map(|(ring, _)| ring.iter().copied()));
        }
        let mut interior = HashSet::new();
        for face in regions.iter().flat_map(|(_, faces)| faces) {
            budget.check()?;
            interior.extend(
                self.corners(*face)
                    .iter()
                    .map(|&row| row as usize)
                    .filter(|row| !rim.contains(row)),
            );
        }
        if maps.is_empty() {
            if regions.len() > 1 {
                return Err(Problem::Symmetry(images::COPIES));
            }
        } else {
            images::resolve(self, regions, maps, budget)?;
        }
        let membership = Arc::new(OutwardMembership {
            maps: maps.clone(),
            rim: rim.into_iter().collect(),
            interior,
        });
        *lock()? = Some(membership.clone());
        Ok(membership)
    }

    pub(crate) fn eligibility(
        &self,
        budget: &Budget,
    ) -> Result<crate::repair_topology::RepairContext, Error> {
        budget.check()?;
        if self.repair_cache.get().is_none() {
            let value = crate::repair_topology::RepairContext::from_shared(
                &self.mesh,
                &self.flags.hidden_vertices,
                self.flags.hidden_edges.clone(),
                &self.flags.hidden_faces,
                budget.remaining(),
            )?;
            let _ = self.repair_cache.set(value);
        }
        Ok(self.repair_cache.get().unwrap().clone())
    }
    pub(crate) fn check_interior_attachments(
        &self,
        vertices: impl Iterator<Item = usize> + Clone,
        contains_face: impl Fn(usize) -> bool,
    ) -> Result<(), Problem> {
        let attached = self.vertices_with_external_faces(vertices.clone(), contains_face);
        if !attached.is_empty() {
            return Err(Problem::vertices(
                "Vertices inside this patch also connect to faces outside it. Removing them would tear the other surface. The connected faces need to be included in the repair or detached at those shared vertices.",
                attached,
            ));
        }
        let wires = self.vertices_with_wire_edges(vertices);
        if !wires.is_empty() {
            return Err(Problem::vertices(
                "Loose edges with no faces attach inside this patch. Replacing their attachment vertices would delete those edges too. Show Problem Vertices selects their attachment points so you can decide whether those edges should remain.",
                wires,
            ));
        }
        Ok(())
    }
    pub(crate) fn vertices_with_external_faces(
        &self,
        vertices: impl Iterator<Item = usize>,
        contains_face: impl Fn(usize) -> bool,
    ) -> Vec<usize> {
        vertices
            .filter(|&v| {
                self.mesh
                    .vertex_face_rows(v)
                    .iter()
                    .any(|&f| !contains_face(f as usize))
            })
            .collect()
    }
    pub(crate) fn vertices_with_wire_edges(
        &self,
        vertices: impl Iterator<Item = usize>,
    ) -> Vec<usize> {
        vertices
            .filter(|&v| {
                self.mesh
                    .topology
                    .vertex_edges()
                    .at(v)
                    .iter()
                    .any(|&e| self.linked(e as usize).is_empty())
            })
            .collect()
    }
    pub(crate) fn check_inferred_rim(
        &self,
        ring: &[usize],
        contains_face: impl Fn(usize) -> bool,
        point: impl Fn(usize) -> Point,
        normal: Point,
        budget: &Budget,
    ) -> Result<(), Problem> {
        for i in 0..ring.len() {
            budget.check()?;
            let a = ring[i];
            let b = ring[(i + 1) % ring.len()];
            for &e in self.mesh.topology.vertex_edges().at(a) {
                if !self.ends(e as usize).contains(&b) {
                    continue;
                }
                for &f in self.linked(e as usize) {
                    let f = f as usize;
                    if !contains_face(f) {
                        continue;
                    }
                    let mean = mean(self.corners(f).iter().map(|&v| point(v as usize)));
                    if mathutils_dot(cross(sub(point(b), point(a)), sub(mean, point(a))), normal)
                        >= 0.
                    {
                        return Ok(());
                    }
                }
            }
        }
        Err(Problem::message(
            "The detected faces lie outside the selected rim. The surrounding mesh was not replaced; select the intended patch faces.",
        ))
    }
    pub(crate) fn with_mesh(&self, mesh: &MeshInput) -> Result<Self, Error> {
        if !std::sync::Arc::ptr_eq(&self.mesh.topology, &mesh.topology) {
            return Err(Error::Invalid("Region coordinate phase changed topology"));
        }
        Ok(Self {
            mesh: MeshInput {
                positions: mesh.positions.clone(),
                topology: mesh.topology.clone(),
            },
            flags: self.flags.clone(),
            origin: self.origin.clone(),
            repair_cache: self.repair_cache.clone(),
            outward_cache: Arc::default(),
            row_cache: if Arc::ptr_eq(&self.mesh.positions, &mesh.positions) {
                self.row_cache.clone()
            } else {
                Arc::default()
            },
            contact_blocks: if Arc::ptr_eq(&self.mesh.positions, &mesh.positions) {
                self.contact_blocks.clone()
            } else {
                Arc::default()
            },
        })
    }
    pub(crate) fn shared(&self) -> Self {
        Self {
            mesh: MeshInput {
                positions: self.mesh.positions.clone(),
                topology: self.mesh.topology.clone(),
            },
            flags: self.flags.clone(),
            origin: self.origin.clone(),
            repair_cache: self.repair_cache.clone(),
            outward_cache: self.outward_cache.clone(),
            row_cache: self.row_cache.clone(),
            contact_blocks: self.contact_blocks.clone(),
        }
    }
    pub(crate) fn new(
        mesh: &MeshInput,
        flags: Vec<Vec<u8>>,
        budget: &Budget,
    ) -> Result<Self, Error> {
        let counts = [
            mesh.positions.len() / 3,
            mesh.topology.edges.len() / 2,
            mesh.topology.offsets.len() - 1,
        ];
        if flags.len() != 6
            || flags
                .iter()
                .enumerate()
                .any(|(i, f)| f.len() != counts[i % 3] || f.iter().any(|&v| v > 1))
        {
            return Err(Error::Invalid("Invalid region source flags"));
        }
        budget.check()?;
        let [
            hidden_vertices,
            hidden_edges,
            hidden_faces,
            selected_vertices,
            selected_edges,
            selected_faces,
        ]: [Vec<u8>; 6] = flags
            .try_into()
            .map_err(|_| Error::Invalid("Invalid region source flags"))?;
        let flags = RegionFlags {
            has_hidden: hidden_vertices.contains(&1)
                || hidden_edges.contains(&1)
                || hidden_faces.contains(&1),
            hidden_vertices: std::sync::Arc::new(hidden_vertices),
            hidden_edges: std::sync::Arc::new(hidden_edges),
            hidden_faces: std::sync::Arc::new(hidden_faces),
            selected_vertices: std::sync::Arc::new(selected_vertices),
            selected_edges: std::sync::Arc::new(selected_edges),
            selected_faces: std::sync::Arc::new(selected_faces),
        };
        Ok(Self {
            mesh: MeshInput {
                positions: mesh.positions.clone(),
                topology: mesh.topology.clone(),
            },
            flags: std::sync::Arc::new(flags),
            origin: None,
            repair_cache: std::sync::Arc::new(std::sync::OnceLock::new()),
            outward_cache: Arc::default(),
            row_cache: Arc::default(),
            contact_blocks: Arc::default(),
        })
    }
    pub(crate) fn point(&self, v: usize) -> Point {
        self.mesh.point(v)
    }
    pub(crate) fn prepare(&self, budget: &Budget) -> Result<(), Error> {
        budget.check()?;
        self.mesh.prepare_neighborhood(&|| budget.check())?;
        self.mesh.topology.prepare_edge_faces(&|| budget.check())
    }
    pub(crate) fn corners(&self, f: usize) -> &[i32] {
        self.mesh.topology.face_vertices(f)
    }

    pub(crate) fn require_visible(
        &self,
        vertices: impl IntoIterator<Item = usize>,
        budget: &Budget,
    ) -> Result<(), Problem> {
        if !self.flags.has_hidden {
            return Ok(());
        }
        self.prepare(budget)?;
        for v in vertices {
            budget.check()?;
            if self.flags.hidden_vertices[v] != 0
                || self
                    .mesh
                    .vertex_edge_rows(v)
                    .iter()
                    .any(|&e| self.flags.hidden_edges[e as usize] != 0)
                || self
                    .mesh
                    .vertex_face_rows(v)
                    .iter()
                    .any(|&f| self.flags.hidden_faces[f as usize] != 0)
            {
                return Err(Problem::message(HIDDEN_CONTACT));
            }
        }
        Ok(())
    }
    pub(crate) fn face_edges(&self, f: usize) -> &[i32] {
        self.mesh.topology.face_edges(f)
    }
    pub(crate) fn ends(&self, e: usize) -> [usize; 2] {
        self.mesh.topology.ends(e)
    }
    pub(crate) fn linked(&self, e: usize) -> &[i32] {
        self.mesh.topology.edge_faces().at(e)
    }
    pub(crate) fn facts(&self, faces: &BTreeSet<usize>, budget: &Budget) -> Result<Facts, Problem> {
        let mut counts = BTreeMap::new();
        for &f in faces {
            budget.check()?;
            for &e in self.face_edges(f) {
                *counts.entry(e as usize).or_insert(0usize) += 1;
            }
        }
        let edges: BTreeSet<_> = counts.keys().copied().collect();
        Ok(Facts {
            vertices: edges.iter().flat_map(|&e| self.ends(e)).collect(),
            boundary: counts
                .into_iter()
                .filter_map(|(e, n)| (n == 1).then_some(e))
                .collect(),
            edges,
        })
    }
    pub(crate) fn components(
        &self,
        faces: &BTreeSet<usize>,
        budget: &Budget,
    ) -> Result<Vec<BTreeSet<usize>>, Problem> {
        let mut pending = faces.clone();
        let mut result = Vec::new();
        while let Some(&seed) = pending.first() {
            let mut reached = BTreeSet::from([seed]);
            let mut stack = vec![seed];
            pending.remove(&seed);
            while let Some(f) = stack.pop() {
                budget.check()?;
                for &e in self.face_edges(f) {
                    for &other in self.linked(e as usize) {
                        let other = other as usize;
                        if pending.remove(&other) {
                            reached.insert(other);
                            stack.push(other);
                        }
                    }
                }
            }
            result.push(reached);
        }
        Ok(result)
    }
    pub(crate) fn ring_edges(&self, ring: &[usize], edges: &BTreeSet<usize>) -> BTreeSet<usize> {
        let pairs: HashSet<_> = (0..ring.len())
            .map(|i| crate::vector::edge(ring[i], ring[(i + 1) % ring.len()]))
            .collect();
        edges
            .iter()
            .copied()
            .filter(|&e| {
                let [a, b] = self.ends(e);
                pairs.contains(&crate::vector::edge(a, b))
            })
            .collect()
    }
    pub(crate) fn winds_with(&self, ring: &[usize], faces: &BTreeSet<usize>, edge: usize) -> bool {
        let f = self
            .linked(edge)
            .iter()
            .map(|&f| f as usize)
            .filter(|f| faces.contains(f))
            .min()
            .unwrap();
        let corners = self.corners(f);
        let i = corners.iter().position(|&v| v as usize == ring[0]).unwrap();
        corners[(i + 1) % corners.len()] as usize == ring[1]
    }
}

#[pymethods]
impl RegionContext {
    fn source_constraints(
        &self,
        py: Python<'_>,
        maps: &Bound<'_, PyAny>,
        seconds: Option<f64>,
    ) -> PyResult<crate::source_constraints::SourceConstraints> {
        if !crate::budget::valid_seconds(seconds) {
            return Err(Error::Invalid("Invalid source constraint budget").into());
        }
        let budget = Budget::start(seconds);
        let maps = crate::source_constraints::read_maps(
            py,
            maps,
            &self.mesh.topology,
            self.flags.hidden_vertices.len(),
            &budget,
        )?;
        crate::source_constraints::SourceConstraints::from_owned(self, maps, &budget)
            .map_err(Into::into)
    }
    fn density_reference(
        &self,
        py: Python<'_>,
        faces: BTreeSet<usize>,
        seconds: Option<f64>,
    ) -> PyResult<Option<(f64, f64)>> {
        if faces.iter().any(|&f| f >= self.flags.hidden_faces.len()) {
            return Err(Error::Invalid("Invalid face row for Density").into());
        }
        let budget = Budget::checked(seconds)?;
        py.detach(|| {
            self.mesh.topology.prepare_edge_faces(&|| budget.check())?;
            let area = |f| {
                f64::from(crate::mesh_input::displayed_area_by(self.corners(f), |v| {
                    self.point(v)
                }))
            };
            let mut source = 0.;
            for &f in &faces {
                budget.check()?;
                source += area(f);
            }
            let mut seen = faces.clone();
            let mut frontier = faces;
            let (mut total, mut weight) = (0., 0.);
            for ring_weight in [2., 1.] {
                let mut next = BTreeSet::new();
                for f in frontier {
                    budget.check()?;
                    for &edge in self.face_edges(f) {
                        if self.flags.hidden_edges[edge as usize] != 0 {
                            continue;
                        }
                        for &neighbor in self.linked(edge as usize) {
                            let neighbor = neighbor as usize;
                            if self.flags.hidden_faces[neighbor] == 0 && seen.insert(neighbor) {
                                next.insert(neighbor);
                            }
                        }
                    }
                }
                let (mut area_sum, mut log_sum) = (0., 0.);
                for &f in &next {
                    budget.check()?;
                    let a = area(f);
                    if a > 0. && a.is_finite() {
                        area_sum += a;
                        log_sum += a * a.ln();
                    }
                }
                if area_sum > 0. {
                    total += ring_weight * log_sum / area_sum;
                    weight += ring_weight;
                }
                frontier = next;
            }
            Ok((source > 0. && source.is_finite() && weight > 0.)
                .then(|| (source, (total / weight).exp())))
        })
        .map_err(|e: Error| e.into())
    }

    #[pyo3(signature=(faces,target_area,seconds=None))]
    fn density_fit_error(
        &self,
        py: Python<'_>,
        faces: BTreeSet<usize>,
        target_area: f64,
        seconds: Option<f64>,
    ) -> PyResult<Option<(f64, f64)>> {
        let budget = Budget::checked(seconds)?;
        if target_area <= 0.
            || !target_area.is_finite()
            || faces.iter().any(|&f| f >= self.flags.hidden_faces.len())
        {
            return Err(Error::Invalid("Invalid face row or area for Density").into());
        }
        Ok(py.detach(|| {
            crate::density_inset::physical_fit(self, faces, target_area, |v| self.point(v), &budget)
        })?)
    }

    fn largest_patch(&self, py: Python<'_>, domain: usize) -> PyResult<Vec<usize>> {
        let Some((hidden, selected)) = self
            .flags
            .mesh_columns()
            .as_chunks::<2>()
            .0
            .get(domain)
            .map(|[hidden, selected]| (*hidden, *selected))
        else {
            return Err(Error::Invalid("Invalid mesh selection domain").into());
        };
        report(
            py,
            py.detach(|| {
                let budget = Budget::start(None);
                let mut rows: BTreeSet<_> = selected
                    .iter()
                    .zip(hidden.iter())
                    .enumerate()
                    .filter_map(|(i, (&selected, &hidden))| {
                        (selected != 0 && hidden == 0).then_some(i)
                    })
                    .collect();
                let groups = match domain {
                    2 => self.components(&rows, &budget)?,
                    1 => selection::edge_components(self, rows, &budget)?,
                    _ => {
                        let edges = self
                            .flags
                            .hidden_edges
                            .iter()
                            .enumerate()
                            .filter_map(|(edge, &hidden)| {
                                (hidden == 0 && self.ends(edge).iter().all(|v| rows.contains(v)))
                                    .then_some(edge)
                            })
                            .collect();
                        let mut groups = Vec::new();
                        for edges in selection::edge_components(self, edges, &budget)? {
                            let vertices: BTreeSet<_> =
                                edges.into_iter().flat_map(|e| self.ends(e)).collect();
                            for v in &vertices {
                                rows.remove(v);
                            }
                            groups.push(vertices);
                        }
                        groups.extend(rows.into_iter().map(|v| BTreeSet::from([v])));
                        groups
                    }
                };
                Ok(groups
                    .into_iter()
                    .min_by_key(|group| (std::cmp::Reverse(group.len()), group.first().copied()))
                    .unwrap_or_default()
                    .into_iter()
                    .collect())
            }),
        )
    }

    fn mirror_selection(
        &self,
        py: Python<'_>,
        maps: &Bound<'_, PyAny>,
        mode: [bool; 3],
    ) -> PyResult<selection_mirror::Plan> {
        let budget = Budget::start(None);
        self.prepare(&budget)?;
        let maps = crate::source_constraints::read_maps(
            py,
            maps,
            &self.mesh.topology,
            self.flags.hidden_vertices.len(),
            &budget,
        )?;
        report(
            py,
            py.detach(|| selection_mirror::selection(self, &maps, mode)),
        )
    }

    fn density_sizes(
        &self,
        py: Python<'_>,
        faces: Vec<usize>,
        points: Vec<(usize, Point)>,
        fine_end: bool,
    ) -> PyResult<(f64, f64)> {
        py.detach(|| {
            crate::density_inset::region_sizes(
                self,
                &faces,
                &points.into_iter().collect(),
                fine_end,
            )
        })
        .map_err(Into::into)
    }

    fn grid_quality(
        &self,
        py: Python<'_>,
        components: Vec<(Vec<usize>, Vec<usize>)>,
    ) -> PyResult<f64> {
        py.detach(|| quality::grid_quality(self, components))
            .map_err(Into::into)
    }

    fn material_images(
        &self,
        py: Python<'_>,
        faces: Vec<usize>,
        maps: &Bound<'_, PyAny>,
    ) -> PyResult<(Vec<usize>, Vec<usize>)> {
        let budget = Budget::start(None);
        self.prepare(&budget)?;
        let maps = crate::source_constraints::read_maps(
            py,
            maps,
            &self.mesh.topology,
            self.flags.hidden_vertices.len(),
            &budget,
        )?;
        report(
            py,
            py.detach(|| selection_mirror::materials(self, faces, &maps, &budget)),
        )
    }

    fn material_border_faces(
        &self,
        py: Python<'_>,
        faces: BTreeSet<usize>,
    ) -> PyResult<Vec<usize>> {
        let budget = Budget::start(None);
        self.prepare(&budget)?;
        if faces
            .iter()
            .any(|&face| face >= self.flags.hidden_faces.len())
        {
            return Err(Error::Invalid("Invalid material face row").into());
        }
        report(
            py,
            py.detach(|| {
                let facts = self.facts(&faces, &budget)?;
                let border: BTreeSet<_> = facts
                    .boundary
                    .into_iter()
                    .flat_map(|edge| self.linked(edge).iter().map(|&face| face as usize))
                    .filter(|face| faces.contains(face))
                    .collect();
                Ok(border.into_iter().collect())
            }),
        )
    }

    /// The exterior fan around a replaced disk, in the form `material_layout` ranks against.
    fn material_outside(
        &self,
        py: Python<'_>,
        ring: Vec<usize>,
        faces: Vec<usize>,
        seconds: Option<f64>,
    ) -> PyResult<crate::flow::OutsideInput> {
        if !crate::budget::valid_seconds(seconds) {
            return Err(Error::Invalid("Invalid material exterior budget").into());
        }
        let budget = Budget::start(seconds);
        self.prepare(&budget)?;
        py.detach(|| crate::material_source::outside(self, &ring, &faces, &budget))
            .map_err(Into::into)
    }

    /// Material correspondence of `region` with its `image` under `mask`: a kind (0 matched,
    /// 1 unmapped corner, 2 no reflected face, 3 differing slots), the vertices to show, the
    /// two slots of kind 3, and for kind 0 the reflected faces needing a surface check.
    #[allow(clippy::too_many_arguments, clippy::type_complexity)]
    fn material_mirror(
        &self,
        py: Python<'_>,
        region: Vec<usize>,
        image: Vec<usize>,
        slots: pyo3::buffer::PyBuffer<i32>,
        maps: &Bound<'_, PyAny>,
        mask: u8,
        seconds: Option<f64>,
    ) -> PyResult<(
        u8,
        Vec<usize>,
        i32,
        i32,
        Vec<(Vec<usize>, i32)>,
        Vec<Vec<usize>>,
    )> {
        use crate::material_source::Mismatch;
        if !crate::budget::valid_seconds(seconds) {
            return Err(Error::Invalid("Invalid material mirror budget").into());
        }
        let budget = Budget::start(seconds);
        let slots = crate::mesh_input::read(py, slots, 1)?;
        let maps = crate::source_constraints::read_maps(
            py,
            maps,
            &self.mesh.topology,
            self.flags.hidden_vertices.len(),
            &budget,
        )?;
        let found = py.detach(|| {
            crate::material_source::mirror(self, &region, &image, &slots, &maps, mask, &budget)
        })?;
        Ok(match found {
            Ok((missing, shown)) => (0, Vec::new(), 0, 0, missing, shown),
            Err(Mismatch::Unmapped(vertices)) => (1, vertices, 0, 0, Vec::new(), Vec::new()),
            Err(Mismatch::NoFace(vertices)) => (2, vertices, 0, 0, Vec::new(), Vec::new()),
            Err(Mismatch::Slots(vertices, own, other)) => {
                (3, vertices, own, other, Vec::new(), Vec::new())
            }
        })
    }

    fn selected_path(&self, py: Python<'_>, seconds: Option<f64>) -> PyResult<(Vec<usize>, bool)> {
        if !crate::budget::valid_seconds(seconds) {
            return Err(Error::Invalid("Invalid selected path budget").into());
        }
        report(py, py.detach(|| paths::path(self, &Budget::start(seconds))))
    }
    fn prepare_polygon(
        &self,
        py: Python<'_>,
        maps: &Bound<'_, PyAny>,
        seconds: Option<f64>,
    ) -> PyResult<polygon::PolygonInput> {
        if !crate::budget::valid_seconds(seconds) {
            return Err(Error::Invalid("Invalid Polygon preparation budget").into());
        }
        let budget = Budget::start(seconds);
        let constrained = !maps.is_none();
        let maps = if constrained {
            crate::source_constraints::read_maps(
                py,
                maps,
                &self.mesh.topology,
                self.flags.hidden_vertices.len(),
                &budget,
            )?
        } else {
            Default::default()
        };
        report(
            py,
            py.detach(|| polygon::PolygonInput::new(self, maps, constrained, &budget)),
        )
    }
    fn prepare_path(
        &self,
        py: Python<'_>,
        chain: Vec<usize>,
        controls: usize,
        even: bool,
        maps: &Bound<'_, PyAny>,
        seconds: Option<f64>,
    ) -> PyResult<crate::path_spline::PathShape> {
        if !crate::budget::valid_seconds(seconds) {
            return Err(Error::Invalid("Invalid fitted path budget").into());
        }
        let budget = Budget::start(seconds);
        let mut reflection = if maps.is_none() {
            None
        } else {
            let maps = crate::source_constraints::read_maps(
                py,
                maps,
                &self.mesh.topology,
                self.flags.hidden_vertices.len(),
                &budget,
            )?;
            let eligibility = self.eligibility(&budget)?;
            Some(crate::source_reflection::SourceReflection::from_validated(
                maps,
                eligibility.hidden,
                eligibility.open_rim,
                crate::reflection::MIRROR_DISTANCE,
            ))
        };
        let result = report(
            py,
            py.detach(|| {
                crate::path_spline::PathShape::prepare(
                    self,
                    chain,
                    controls,
                    even,
                    reflection.as_mut(),
                    &budget,
                )
            }),
        );
        result.inspect_err(|error| {
            if let Some(v) = reflection.as_ref().and_then(|state| state.failed) {
                crate::errors::failure(py, error)
                    .expect("exception attributes")
                    .source_reflection_vertex = Some(v);
            }
        })
    }
    #[allow(clippy::too_many_arguments)]
    fn fit_path(
        &self,
        py: Python<'_>,
        chain: Vec<usize>,
        controls: usize,
        even: bool,
        maps: &Bound<'_, PyAny>,
        surrounding: usize,
        seconds: Option<f64>,
    ) -> PyResult<(crate::path_finish::PathFinished, Option<usize>)> {
        if !crate::budget::valid_seconds(seconds) {
            return Err(Error::Invalid("Invalid fitted path budget").into());
        }
        let budget = Budget::start(seconds);
        let fit = |count| {
            let shape =
                self.prepare_path(py, chain.clone(), count, even, maps, budget.remaining())?;
            crate::path_finish::complete(&shape, py, surrounding, budget.remaining())
        };
        let original = match fit(controls) {
            Ok(path) => return Ok((path, None)),
            Err(error) if error.is_instance_of::<SolveError>(py) => error,
            Err(error) => return Err(error),
        };
        let details = crate::errors::failure(py, &original)?;
        let closed = chain.first() == chain.last();
        let maximum = chain.len().saturating_sub(if closed { 1 } else { 2 });
        let (retries, exhausted) = if details.spline_fit {
            let minimum = std::cmp::max(controls.saturating_sub(3), if closed { 3 } else { 1 });
            ((minimum..controls).rev().collect::<Vec<_>>(), false)
        } else if details.path_fit && controls != 0 {
            (
                (controls.saturating_add(1)..=maximum.min(controls.saturating_add(3))).collect(),
                controls >= maximum,
            )
        } else {
            return Err(original);
        };
        drop(details);
        for &count in &retries {
            match fit(count) {
                Ok(path) => return Ok((path, Some(count))),
                Err(error)
                    if error.is_instance_of::<SolveError>(py)
                        || error.is_instance_of::<crate::errors::ReflectionError>(py) => {}
                Err(error) => return Err(error),
            }
        }
        if !retries.is_empty() || exhausted {
            let value = original.value(py);
            let message = value.str()?.to_string();
            let extra = if exhausted {
                format!("This path already uses its maximum of {maximum} Control Points.")
            } else {
                let tried = retries
                    .iter()
                    .map(usize::to_string)
                    .collect::<Vec<_>>()
                    .join(", ");
                format!("Also tried Control Points {tried}.")
            };
            value.setattr("args", (format!("{message} {extra}"),))?;
        }
        Err(original)
    }
    fn circle_regions(
        &self,
        py: Python<'_>,
        seconds: Option<f64>,
    ) -> PyResult<Vec<(Vec<usize>, Vec<usize>)>> {
        if !crate::budget::valid_seconds(seconds) {
            return Err(Error::Invalid("Invalid circle routing budget").into());
        }
        report(
            py,
            py.detach(|| paths::circles(self, &Budget::start(seconds))),
        )
    }
    fn stepped_regions(
        &self,
        py: Python<'_>,
        maps: &Bound<'_, PyAny>,
        seconds: Option<f64>,
    ) -> PyResult<Vec<(Vec<usize>, Vec<usize>)>> {
        if !crate::budget::valid_seconds(seconds) {
            return Err(Error::Invalid("Invalid face step budget").into());
        }
        let budget = Budget::start(seconds);
        let maps = crate::source_constraints::read_maps(
            py,
            maps,
            &self.mesh.topology,
            self.flags.hidden_vertices.len(),
            &budget,
        )?;
        report(
            py,
            py.detach(|| paths::stepped_regions(self, &maps, &budget)),
        )
    }

    #[allow(clippy::too_many_arguments)]
    #[pyo3(signature=(ring, faces, positions, masks, goal, direct, selected, seconds,
                      concave_chart=true, seam_axes=Vec::new(), rows=None, material_parent=false, inset=None, defer_rows=false, charted=None))]
    fn prepare_disk(
        &self,
        py: Python<'_>,
        ring: Vec<usize>,
        faces: HashSet<usize>,
        positions: Vec<(usize, Point)>,
        masks: Vec<u8>,
        goal: &str,
        direct: bool,
        selected: Option<HashSet<usize>>,
        seconds: Option<f64>,
        concave_chart: bool,
        seam_axes: Vec<usize>,
        rows: Option<(Vec<i32>, Option<f64>, usize, bool)>,
        material_parent: bool,
        inset: Option<(bool, Option<usize>, bool, bool)>,
        defer_rows: bool,
        charted: Option<bool>,
    ) -> PyResult<crate::disk_input::DiskInput> {
        report(
            py,
            py.detach(|| {
                crate::disk_input::prepare_owned(
                    self,
                    ring,
                    faces,
                    positions,
                    masks,
                    goal,
                    direct,
                    selected,
                    seconds,
                    Some(concave_chart),
                    &seam_axes,
                    rows,
                    material_parent,
                    inset,
                    defer_rows,
                    charted,
                )
            }),
        )
    }

    fn path_stepped(
        &self,
        py: Python<'_>,
        guide: Vec<usize>,
        seconds: Option<f64>,
    ) -> PyResult<bool> {
        if !crate::budget::valid_seconds(seconds) {
            return Err(Error::Invalid("Invalid path budget").into());
        }
        py.detach(|| crate::path_route::stepped(self, &guide, &Budget::start(seconds)))
            .map_err(Into::into)
    }

    fn path_context(
        &self,
        py: Python<'_>,
        guide: Vec<usize>,
        seconds: Option<f64>,
    ) -> PyResult<crate::path_route::PathContext> {
        if !crate::budget::valid_seconds(seconds) {
            return Err(Error::Invalid("Invalid path budget").into());
        }
        report(
            py,
            py.detach(|| crate::path_route::PathContext::new(self, guide, &Budget::start(seconds))),
        )
    }

    fn region_graph(
        &self,
        py: Python<'_>,
        mut ring: Vec<usize>,
        mut faces: Vec<usize>,
        positions: HashMap<usize, Point>,
        seconds: Option<f64>,
    ) -> PyResult<crate::graph_context::GraphContext> {
        if !crate::budget::valid_seconds(seconds)
            || ring.iter().any(|&v| v >= self.flags.hidden_vertices.len())
            || faces.iter().any(|&f| f >= self.flags.hidden_faces.len())
            || positions.iter().any(|(&v, p)| {
                v >= self.flags.hidden_vertices.len() || p.iter().any(|x| !x.is_finite())
            })
        {
            return Err(Error::Invalid("Invalid source region graph").into());
        }
        py.detach(|| {
            let budget = Budget::start(seconds);
            budget.check()?;
            faces.sort_unstable();
            faces.dedup();
            let mut seen: HashSet<_> = ring.iter().copied().collect();
            if seen.len() != ring.len() {
                return Err(Error::Invalid("Repeated region graph boundary"));
            }
            for f in faces {
                budget.check()?;
                for &v in self.corners(f) {
                    if seen.insert(v as usize) {
                        ring.push(v as usize);
                    }
                }
            }
            let rows = crate::neighborhood::build(
                &self.mesh,
                &ring,
                &self.flags.hidden_faces,
                budget.remaining(),
            )?;
            let graph = crate::graph_context::GraphContext::captured(rows);
            let mut graph =
                std::sync::Arc::try_unwrap(graph.graph).expect("fresh graph has one owner");
            for (p, &v) in graph.points.iter_mut().zip(&graph.vertex_keys) {
                if v >= 0
                    && let Some(point) = positions.get(&(v as usize))
                {
                    *p = (
                        f64::from(point[0]),
                        f64::from(point[1]),
                        f64::from(point[2]),
                    );
                }
            }
            Ok(crate::graph_context::GraphContext {
                graph: std::sync::Arc::new(graph),
            })
        })
        .map_err(Into::into)
    }

    #[allow(clippy::too_many_arguments)]
    fn build_band(
        &self,
        py: Python<'_>,
        rings: Vec<Vec<usize>>,
        faces: Vec<usize>,
        initial: Vec<(usize, Point)>,
        masks: Vec<u8>,
        density: f64,
        allow_tris: bool,
        count_target: bool,
        scan: i32,
        copy: Option<(u8, crate::adaptive::Input)>,
        seconds: Option<f64>,
    ) -> PyResult<crate::band_build::BandPlan> {
        crate::band_build::prepare(
            self,
            py,
            rings,
            faces,
            initial,
            masks,
            density,
            allow_tris,
            count_target,
            scan,
            copy,
            seconds,
        )
    }
    /// Fill a two-rim strip and its mirrored copies as one finished result.
    #[expect(clippy::too_many_arguments, reason = "Python operator boundary")]
    fn fill_band(
        &self,
        py: Python<'_>,
        band: (Vec<Vec<usize>>, Vec<usize>),
        copies: Vec<(u8, Vec<Vec<usize>>, Vec<usize>)>,
        initial: Vec<(usize, Point)>,
        masks: Vec<u8>,
        density: f64,
        allow_tris: bool,
        count_target: bool,
        scan: i32,
        relax: bool,
        layers: usize,
        tangent: bool,
        maps: &Bound<'_, PyAny>,
        measure: Option<(bool, f64)>,
        seconds: Option<f64>,
    ) -> PyResult<crate::disk_input::recovery::BandFill> {
        if !crate::budget::valid_seconds(seconds) {
            return Err(Error::Invalid("Invalid band fill budget").into());
        }
        let budget = Budget::start(seconds);
        let maps = crate::source_constraints::read_maps(
            py,
            maps,
            &self.mesh.topology,
            self.flags.hidden_vertices.len(),
            &budget,
        )?;
        crate::disk_input::recovery::fill_band(
            self,
            py,
            band,
            copies,
            initial,
            masks,
            density,
            allow_tris,
            count_target,
            scan,
            relax,
            layers,
            tangent,
            maps,
            measure,
            &budget,
        )
    }
    /// One Denser or Looser step on a two-rim strip, searched wholly in the engine.
    #[expect(clippy::too_many_arguments, reason = "Python operator boundary")]
    fn browse_band(
        &self,
        py: Python<'_>,
        mut browser: PyRefMut<'_, crate::density_inset::DensityBrowser>,
        band: (Vec<Vec<usize>>, Vec<usize>),
        copies: Vec<(u8, Vec<Vec<usize>>, Vec<usize>)>,
        initial: Vec<(usize, Point)>,
        masks: Vec<u8>,
        allow_tris: bool,
        relax: bool,
        layers: usize,
        tangent: bool,
        maps: &Bound<'_, PyAny>,
        walk: (f64, i32, Option<f64>),
        bound: (bool, f64),
        images: Option<(usize, usize)>,
        seconds: Option<f64>,
    ) -> PyResult<recovery::BandBrowsed> {
        if !crate::budget::valid_seconds(seconds)
            || !walk.0.is_finite()
            || walk.0 <= 0.
            || !matches!(walk.1, -1 | 1)
            || !bound.1.is_finite()
        {
            return Err(Error::Invalid("Invalid band walk request").into());
        }
        let maps = crate::source_constraints::read_maps(
            py,
            maps,
            &self.mesh.topology,
            self.flags.hidden_vertices.len(),
            &Budget::start(seconds),
        )?;
        recovery::browse_band(
            self,
            py,
            &mut browser,
            band,
            copies,
            initial,
            masks,
            allow_tris,
            relax,
            layers,
            tangent,
            maps,
            walk,
            bound,
            images,
            seconds,
        )
    }
    fn relax_band(
        &self,
        py: Python<'_>,
        bands: Vec<(Vec<Vec<usize>>, Vec<usize>)>,
        maps: &Bound<'_, PyAny>,
        initial: Vec<(usize, Point)>,
        debug: bool,
        seconds: Option<f64>,
    ) -> PyResult<crate::band_relax::BandRelaxed> {
        crate::band_relax::source(self, py, bands, maps, initial, debug, seconds)
    }
    /// Relax a two-rim band between its fixed rims, then its surroundings, as one result.
    ///
    /// The band's own refusal is raised; a refusal of the surroundings comes back beside
    /// the result.
    #[expect(clippy::too_many_arguments, reason = "Python operator boundary")]
    fn relax_band_complete(
        &self,
        py: Python<'_>,
        bands: Vec<(Vec<Vec<usize>>, Vec<usize>)>,
        maps: &Bound<'_, PyAny>,
        initial: Vec<(usize, Point)>,
        debug: bool,
        layers: usize,
        move_boundary: bool,
        tangent: bool,
        seconds: Option<f64>,
    ) -> PyResult<crate::band_relax::Completed> {
        let budget = Budget::start(seconds);
        let relaxed = crate::band_relax::source(self, py, bands, maps, initial, debug, seconds)?;
        let maps = crate::source_constraints::read_maps(
            py,
            maps,
            &self.mesh.topology,
            self.flags.hidden_vertices.len(),
            &budget,
        )?;
        let coordinates = relaxed.positions();
        let finished = py.detach(|| {
            crate::disk_input::recovery::surroundings(
                self,
                &relaxed.rim,
                &relaxed.faces,
                &coordinates,
                maps,
                layers,
                move_boundary,
                tangent,
                &budget,
            )
        });
        Ok(match finished {
            Ok((moved, failure)) => (relaxed, moved, failure, None),
            Err(problem) => (
                relaxed,
                Vec::new(),
                None,
                Some(problem.exception(py).into_value(py).into_any()),
            ),
        })
    }

    #[allow(clippy::too_many_arguments)]
    #[pyo3(signature=(source,rims,replaced,faces,layers,move_boundary,maps,tangent,replacement,seconds,original_surface=false))]
    fn finish_surroundings(
        &self,
        py: Python<'_>,
        source: &RegionContext,
        rims: Vec<usize>,
        replaced: BTreeSet<usize>,
        faces: Vec<usize>,
        layers: usize,
        move_boundary: bool,
        maps: &Bound<'_, PyAny>,
        tangent: bool,
        replacement: bool,
        seconds: Option<f64>,
        original_surface: bool,
    ) -> PyResult<crate::local_relaxation::border::Finished> {
        if !crate::budget::valid_seconds(seconds) {
            return Err(Error::Invalid("Invalid completed surrounding budget").into());
        }
        let budget = Budget::start(seconds);
        let maps = crate::source_constraints::read_maps(
            py,
            maps,
            &source.mesh.topology,
            source.flags.hidden_vertices.len(),
            &budget,
        )?;
        crate::local_relaxation::border::finish(
            self,
            source,
            py,
            rims,
            replaced,
            faces,
            layers,
            move_boundary,
            maps,
            tangent,
            replacement,
            original_surface,
            &budget,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn refinish_fill(
        &self,
        py: Python<'_>,
        source: &RegionContext,
        layers: usize,
        move_boundary: bool,
        maps: &Bound<'_, PyAny>,
        tangent: bool,
        original_surface: bool,
        refresh: bool,
        settle: bool,
        seconds: Option<f64>,
    ) -> PyResult<Option<crate::local_relaxation::border::Refinished>> {
        let budget = Budget::checked(seconds)?;
        let maps = crate::source_constraints::read_maps(
            py,
            maps,
            &source.mesh.topology,
            source.flags.hidden_vertices.len(),
            &budget,
        )?;
        report(
            py,
            py.detach(|| {
                crate::local_relaxation::border::refinish(
                    self,
                    source,
                    layers,
                    move_boundary,
                    maps,
                    tangent,
                    original_surface,
                    refresh,
                    settle,
                    &budget,
                )
            }),
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn circle_replace(
        &self,
        py: Python<'_>,
        patch: &crate::circle_patch::CirclePatch,
        mode: &str,
        goal: &str,
        maps: &Bound<'_, PyAny>,
        constrained: bool,
        layers: usize,
        relax: bool,
        allow_tris: bool,
        center: Point,
        target: f64,
        seconds: Option<f64>,
    ) -> PyResult<crate::circle_finish::CircleFinished> {
        crate::circle_replace::plan(
            self,
            py,
            patch,
            mode,
            goal,
            maps,
            constrained,
            layers,
            relax,
            allow_tris,
            center,
            target,
            seconds,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn circle_coordinates(
        &self,
        py: Python<'_>,
        patch: &crate::circle_patch::CirclePatch,
        goal: &str,
        smooth: bool,
        maps: &Bound<'_, PyAny>,
        constrained: bool,
        center: Point,
        target: f64,
        relax: bool,
        surrounding_layers: usize,
        tangent: bool,
        seconds: Option<f64>,
    ) -> PyResult<crate::circle_coordinates::CircleCoordinates> {
        crate::circle_coordinates::plan(
            self,
            py,
            patch,
            goal,
            smooth,
            maps,
            constrained,
            center,
            target,
            relax,
            surrounding_layers,
            tangent,
            seconds,
        )
    }

    fn repair_context(
        &self,
        py: Python<'_>,
        seconds: Option<f64>,
    ) -> PyResult<crate::repair_topology::RepairContext> {
        if !crate::budget::valid_seconds(seconds) {
            return Err(Error::Invalid("Invalid repair source budget").into());
        }
        py.detach(|| self.eligibility(&Budget::start(seconds)))
            .map_err(Into::into)
    }
    #[allow(clippy::too_many_arguments)]
    fn border_ring(
        &self,
        py: Python<'_>,
        context: &crate::repair_topology::RepairContext,
        ring: BTreeSet<usize>,
        interior: std::collections::HashSet<usize>,
        layers: usize,
        move_boundary: bool,
        maps: &Bound<'_, PyAny>,
        originals: Option<pyo3::buffer::PyBuffer<i32>>,
        nearby: Option<BTreeSet<usize>>,
        preserved: BTreeSet<usize>,
        seconds: Option<f64>,
    ) -> PyResult<crate::local_relaxation::border::Captured> {
        if !crate::budget::valid_seconds(seconds) {
            return Err(Error::Invalid("Invalid surrounding path budget").into());
        }
        let budget = Budget::start(seconds);
        let maps =
            crate::source_constraints::border_maps(py, maps, self, originals.is_some(), &budget)?;
        let originals = originals
            .map(|b| crate::source_constraints::originals(py, b, self))
            .transpose()?;
        report(
            py,
            py.detach(|| {
                crate::local_relaxation::border::from_ring(
                    self,
                    context,
                    ring,
                    interior,
                    layers,
                    move_boundary,
                    maps,
                    originals,
                    nearby,
                    preserved,
                    &budget,
                )
            }),
        )
    }

    fn developed_layout(
        &self,
        py: Python<'_>,
        ring: Vec<usize>,
        faces: BTreeSet<usize>,
        seconds: Option<f64>,
    ) -> PyResult<crate::disk_input::Developed> {
        let budget = Budget::checked(seconds)?;
        py.detach(|| crate::disk_input::Developed::new(self, ring, faces, &budget))
            .map_err(Into::into)
    }
    fn single_sheet(
        &self,
        py: Python<'_>,
        ring: Vec<usize>,
        faces: BTreeSet<usize>,
        seconds: Option<f64>,
    ) -> PyResult<bool> {
        let budget = Budget::checked(seconds)?;
        report(
            py,
            py.detach(|| {
                crate::disk_input::single_sheet(self, ring, faces, &budget).map_err(Problem::from)
            }),
        )
    }
    fn fit_connectivity(
        &self,
        py: Python<'_>,
        ring: Vec<usize>,
        members: BTreeSet<usize>,
        faces: Vec<Vec<usize>>,
        points: Vec<Point>,
        seconds: Option<f64>,
    ) -> PyResult<crate::work_queue::Expanded> {
        let budget = Budget::checked(seconds)?;
        report(
            py,
            py.detach(|| {
                crate::disk_input::fit_connectivity(self, ring, members, faces, points, &budget)
                    .map_err(Problem::from)
            }),
        )
    }
    fn valid_repair(
        &self,
        py: Python<'_>,
        moved: Vec<(usize, Point)>,
        seconds: Option<f64>,
    ) -> PyResult<bool> {
        let budget = Budget::checked(seconds)?;
        report(py, py.detach(|| untangle::validate(self, &moved, &budget)))
    }
    fn exterior_contacts(
        &self,
        py: Python<'_>,
        faces: BTreeSet<usize>,
        seconds: Option<f64>,
    ) -> PyResult<untangle::Contacts> {
        let budget = Budget::checked(seconds)?;
        if faces
            .last()
            .is_some_and(|&f| f >= self.flags.hidden_faces.len())
        {
            return Err(Error::Invalid("Invalid exterior crossing face").into());
        }
        py.detach(|| untangle::exterior_contacts(self, &faces, &[], &budget))
            .map_err(Into::into)
    }
    fn repair_intersections(
        &self,
        py: Python<'_>,
        members: Vec<usize>,
        seconds: Option<f64>,
    ) -> PyResult<Vec<(usize, Point)>> {
        let budget = Budget::checked(seconds)?;
        report(py, py.detach(|| untangle::smooth(self, &members, &budget)))
    }
    fn crossing_vertices(
        &self,
        py: Python<'_>,
        members: Vec<usize>,
        seconds: Option<f64>,
    ) -> PyResult<Vec<usize>> {
        let budget = Budget::checked(seconds)?;
        report(
            py,
            py.detach(|| {
                let mut vertices = Vec::new();
                let mut indices = std::collections::HashMap::new();
                let mut faces = Vec::new();
                for f in members {
                    budget.check()?;
                    if f >= self.flags.hidden_faces.len() {
                        return Err(Error::Invalid("Invalid intersection face").into());
                    }
                    faces.push(
                        self.corners(f)
                            .iter()
                            .map(|&v| {
                                *indices.entry(v).or_insert_with(|| {
                                    vertices.push(v as usize);
                                    vertices.len() - 1
                                })
                            })
                            .collect::<Vec<_>>(),
                    );
                }
                let points = vertices.iter().map(|&v| self.point(v)).collect::<Vec<_>>();
                let mut found = BTreeSet::new();
                crate::band_intersection::visit(
                    &points,
                    &faces,
                    &budget,
                    |_, _| true,
                    |a, b| {
                        found.extend(faces[a].iter().chain(&faces[b]).map(|&v| vertices[v]));
                        true
                    },
                )?;
                Ok(found.into_iter().collect())
            }),
        )
    }
    fn eligible_source_quads(
        &self,
        py: Python<'_>,
        faces: Vec<usize>,
        seconds: Option<f64>,
    ) -> PyResult<bool> {
        let budget = Budget::checked(seconds)?;
        report(
            py,
            py.detach(|| quality::eligible_quads(self, faces, true, &budget)),
        )
    }
    fn quality(
        &self,
        py: Python<'_>,
        faces: Vec<usize>,
        seconds: Option<f64>,
    ) -> PyResult<crate::result_quality::QualityRows> {
        report(
            py,
            py.detach(|| quality::measure(self, faces, seconds).map(|q| q.rows())),
        )
    }
    fn compose_owned(
        &self,
        py: Python<'_>,
        edits: Vec<crate::splice::InputEdit>,
        coordinates: Vec<(usize, Point)>,
    ) -> PyResult<crate::mesh_input::Composition> {
        let edits = crate::splice::read_edits(py, edits)?;
        let result = py.detach(|| {
            crate::splice::compose_shared(
                &self.mesh,
                edits,
                coordinates,
                self.flags
                    .mesh_columns()
                    .into_iter()
                    .map(|values| values.as_slice())
                    .collect(),
            )
        })?;
        crate::mesh_input::composition(result)
    }
    fn repositioned(&self, mesh: &MeshInput) -> PyResult<Self> {
        self.with_mesh(mesh).map_err(Into::into)
    }
    fn maps_source(
        &self,
        owner: &crate::source_constraints::SourceConstraints,
        original: bool,
    ) -> bool {
        crate::source_constraints::belongs_to(owner, self, original)
    }
    fn geometric_constraints(
        &self,
        py: Python<'_>,
        axes: Vec<usize>,
        tolerance: f64,
        seconds: Option<f64>,
    ) -> PyResult<crate::source_constraints::SourceConstraints> {
        if !crate::budget::valid_seconds(seconds) {
            return Err(Error::Invalid("Invalid correspondence budget").into());
        }
        let budget = Budget::start(seconds);
        py.detach(|| {
            if axes
                .iter()
                .enumerate()
                .any(|(i, axis)| axes[..i].contains(axis))
            {
                return Err(Error::Invalid("Invalid source correspondence columns"));
            }
            let rows = crate::geometric::maps(&self.mesh, &axes, tolerance, budget.remaining())?;
            let maps = std::sync::Arc::new(axes.into_iter().zip(rows).collect());
            crate::source_constraints::SourceConstraints::from_owned(self, maps, &budget)
        })
        .map_err(Into::into)
    }
    #[pyo3(signature=(regions,seconds,inspect_area=true))]
    fn goal_facts(
        &self,
        py: Python<'_>,
        regions: Vec<(Vec<usize>, BTreeSet<usize>)>,
        seconds: Option<f64>,
        inspect_area: bool,
    ) -> PyResult<(bool, BTreeSet<usize>, usize, usize)> {
        if !crate::budget::valid_seconds(seconds) {
            return Err(Error::Invalid("Invalid goal budget").into());
        }
        py.detach(|| {
            crate::region_conform::goal_facts(self, &regions, inspect_area, &Budget::start(seconds))
        })
        .map_err(Into::into)
    }
    fn validate_coordinates(
        &self,
        py: Python<'_>,
        positions: Vec<(usize, Point)>,
        seconds: Option<f64>,
    ) -> PyResult<(BTreeSet<usize>, bool)> {
        if !crate::budget::valid_seconds(seconds) {
            return Err(Error::Invalid("Invalid validation budget").into());
        }
        py.detach(|| crate::region_conform::validate(self, &positions, &Budget::start(seconds)))
            .map_err(Into::into)
    }
    /// Relax regions inside their fixed rims, then their surroundings, as one result.
    ///
    /// Returns the interior relaxation, the surrounding vertices that moved, a projection
    /// failure of the surroundings, and any other refusal of the surroundings. The
    /// interior's own refusal is raised.
    #[allow(clippy::too_many_arguments)]
    #[pyo3(signature = (regions, initial, maps, goal, surface, layers, move_boundary, tangent, seconds, routed=false))]
    fn relax_complete(
        &self,
        py: Python<'_>,
        regions: Vec<(Vec<usize>, BTreeSet<usize>)>,
        initial: Vec<(usize, Point)>,
        maps: &Bound<'_, PyAny>,
        goal: &str,
        surface: Option<&crate::surface_projector::SurfaceProjector>,
        layers: usize,
        move_boundary: bool,
        tangent: bool,
        seconds: Option<f64>,
        routed: bool,
    ) -> PyResult<crate::region_relax::Completed> {
        if !crate::budget::valid_seconds(seconds) {
            return Err(Error::Invalid("Invalid region relaxation budget").into());
        }
        let budget = Budget::start(seconds);
        let maps = crate::source_constraints::read_maps(
            py,
            maps,
            &self.mesh.topology,
            self.flags.hidden_vertices.len(),
            &budget,
        )?;
        let ring: Vec<_> = regions
            .iter()
            .flat_map(|(ring, _)| ring.iter().copied())
            .collect();
        let faces: Vec<_> = regions
            .iter()
            .flat_map(|(_, faces)| faces.iter().copied())
            .collect::<BTreeSet<_>>()
            .into_iter()
            .collect();
        // Face-stepped regions share one routed outline and take no prepared positions.
        let relaxed = if routed {
            crate::region_relax::routed(
                self,
                py,
                regions,
                maps.clone(),
                true,
                goal,
                budget.remaining(),
            )?
        } else {
            crate::region_relax::run(
                self,
                py,
                regions,
                initial,
                maps.clone(),
                true,
                goal,
                surface,
                budget.remaining(),
            )?
        };
        // The source already holds prepared rim positions: only the relaxation moves vertices.
        let coordinates = relaxed.coordinates.clone();
        let finished = py.detach(|| {
            crate::disk_input::recovery::surroundings(
                self,
                &ring,
                &faces,
                &coordinates,
                maps,
                layers,
                move_boundary,
                tangent,
                &budget,
            )
        });
        Ok(match finished {
            Ok((moved, failure)) => (relaxed, moved, failure, None),
            Err(problem) => (
                relaxed,
                Vec::new(),
                None,
                Some(problem.exception(py).into_value(py).into_any()),
            ),
        })
    }
    #[allow(clippy::too_many_arguments)]
    fn relax_regions(
        &self,
        py: Python<'_>,
        regions: Vec<(Vec<usize>, BTreeSet<usize>)>,
        initial: Vec<(usize, Point)>,
        maps: &Bound<'_, PyAny>,
        goal: &str,
        surface: Option<&crate::surface_projector::SurfaceProjector>,
        seconds: Option<f64>,
    ) -> PyResult<crate::region_relax::Relaxed> {
        if !crate::budget::valid_seconds(seconds) {
            return Err(Error::Invalid("Invalid region relaxation budget").into());
        }
        let constrained = !maps.is_none();
        let budget = Budget::start(seconds);
        let maps = if constrained {
            crate::source_constraints::read_maps(
                py,
                maps,
                &self.mesh.topology,
                self.flags.hidden_vertices.len(),
                &budget,
            )?
        } else {
            Default::default()
        };
        crate::region_relax::run(
            self,
            py,
            regions,
            initial,
            maps,
            constrained,
            goal,
            surface,
            budget.remaining(),
        )
    }
    fn relax_routed(
        &self,
        py: Python<'_>,
        regions: Vec<(Vec<usize>, BTreeSet<usize>)>,
        maps: &Bound<'_, PyAny>,
        goal: &str,
        seconds: Option<f64>,
    ) -> PyResult<crate::region_relax::Relaxed> {
        if !crate::budget::valid_seconds(seconds) {
            return Err(Error::Invalid("Invalid face-stepped Relax budget").into());
        }
        let budget = Budget::start(seconds);
        let constrained = !maps.is_none();
        let maps = if constrained {
            crate::source_constraints::read_maps(
                py,
                maps,
                &self.mesh.topology,
                self.flags.hidden_vertices.len(),
                &budget,
            )?
        } else {
            Default::default()
        };
        crate::region_relax::routed(
            self,
            py,
            regions,
            maps,
            constrained,
            goal,
            budget.remaining(),
        )
    }
    fn prepared(
        &self,
        py: Python<'_>,
        updates: Vec<(usize, Point)>,
        faces: pyo3::buffer::PyBuffer<i32>,
        vertex_mode: bool,
        edge_mode: bool,
    ) -> PyResult<Prepared> {
        let faces = crate::mesh_input::read(py, faces, 1)?;
        py.detach(|| self.prepared_owned(&updates, &faces, vertex_mode, edge_mode))
            .map_err(Into::into)
    }
    #[allow(clippy::too_many_arguments)]
    fn border(
        &self,
        py: Python<'_>,
        context: &crate::repair_topology::RepairContext,
        faces: Vec<usize>,
        layers: usize,
        move_boundary: bool,
        maps: &Bound<'_, PyAny>,
        originals: Option<pyo3::buffer::PyBuffer<i32>>,
        preserved: Option<BTreeSet<usize>>,
        seconds: Option<f64>,
    ) -> PyResult<crate::local_relaxation::border::Captured> {
        if !crate::budget::valid_seconds(seconds) {
            return Err(Error::Invalid("Invalid completed boundary budget").into());
        }
        let budget = Budget::start(seconds);
        let maps =
            crate::source_constraints::border_maps(py, maps, self, originals.is_some(), &budget)?;
        let originals = originals
            .map(|b| crate::source_constraints::originals(py, b, self))
            .transpose()?;
        report(
            py,
            py.detach(|| {
                crate::local_relaxation::border::capture(
                    self,
                    context,
                    faces,
                    layers,
                    move_boundary,
                    maps,
                    originals,
                    preserved,
                    &budget,
                )
            }),
        )
    }
    fn smallest(
        &self,
        py: Python<'_>,
        edge: usize,
        barriers: BTreeSet<usize>,
        seconds: Option<f64>,
    ) -> PyResult<Option<(BTreeSet<usize>, BTreeSet<usize>)>> {
        if !crate::budget::valid_seconds(seconds)
            || edge >= self.flags.hidden_edges.len()
            || barriers.iter().any(|&e| e >= self.flags.hidden_edges.len())
        {
            return Err(Error::Invalid("Invalid enclosure barriers").into());
        }
        report(
            py,
            py.detach(|| selection::smallest(self, edge, &barriers, &Budget::start(seconds))),
        )
    }
    #[allow(clippy::too_many_arguments)]
    #[pyo3(signature = (faces, regions, maps, seconds, original, material_slots=None))]
    fn recovery(
        &self,
        py: Python<'_>,
        faces: BTreeSet<usize>,
        regions: Vec<(Vec<usize>, Vec<usize>)>,
        maps: &Bound<'_, PyAny>,
        seconds: Option<f64>,
        original: bool,
        material_slots: Option<pyo3::buffer::PyBuffer<i32>>,
    ) -> PyResult<recovery::RecoverySearch> {
        let slots = material_slots
            .map(|buf| crate::mesh_input::read(py, buf, 1))
            .transpose()?;
        if slots
            .as_ref()
            .is_some_and(|s| s.len() != self.flags.hidden_faces.len())
        {
            return Err(Error::Invalid("Invalid recovery face material count").into());
        }
        if !crate::budget::valid_seconds(seconds) {
            return Err(Error::Invalid("Invalid recovery source budget").into());
        }
        let budget = Budget::start(seconds);
        let maps = crate::source_constraints::read_maps(
            py,
            maps,
            &self.mesh.topology,
            self.flags.hidden_vertices.len(),
            &budget,
        )?;
        report(
            py,
            py.detach(|| {
                recovery::RecoverySearch::new(self, faces, regions, maps, budget, original, slots)
            }),
        )
    }
    /// One Denser or Looser step of a fill, searched wholly in the engine
    /// (`recovery::browse`). `browser` carries the scored intervals between steps.
    #[allow(clippy::too_many_arguments)]
    #[pyo3(signature = (browser, faces, regions, maps, material_slots, walk, bound, seconds, plan, finish, compare_at_one, adapt=false, guide=None, density_area=None))]
    fn browse_fill(
        &self,
        py: Python<'_>,
        mut browser: PyRefMut<'_, crate::density_inset::DensityBrowser>,
        faces: BTreeSet<usize>,
        regions: Vec<(Vec<usize>, Vec<usize>)>,
        maps: &Bound<'_, PyAny>,
        material_slots: Option<pyo3::buffer::PyBuffer<i32>>,
        walk: (f64, i32, Option<f64>),
        bound: (bool, f64),
        seconds: Option<f64>,
        plan: recovery::FillPlan,
        finish: recovery::FillFinish,
        compare_at_one: bool,
        adapt: bool,
        guide: Option<crate::surface_projector::SurfaceProjector>,
        density_area: Option<f64>,
    ) -> PyResult<recovery::Browsed> {
        let slots = material_slots
            .map(|buf| crate::mesh_input::read(py, buf, 1))
            .transpose()?;
        if slots
            .as_ref()
            .is_some_and(|s| s.len() != self.flags.hidden_faces.len())
            || !crate::budget::valid_seconds(seconds)
            || !walk.0.is_finite()
            || walk.0 <= 0.
            || !matches!(walk.1, -1 | 1)
            || !bound.1.is_finite()
        {
            return Err(Error::Invalid("Invalid density browse request").into());
        }
        let maps = crate::source_constraints::read_maps(
            py,
            maps,
            &self.mesh.topology,
            self.flags.hidden_vertices.len(),
            &Budget::start(seconds),
        )?;
        recovery::browse(
            self,
            py,
            &mut browser,
            faces,
            regions,
            maps,
            slots,
            walk,
            bound,
            seconds,
            plan,
            finish,
            compare_at_one,
            adapt,
            guide,
            density_area,
        )
    }
    fn relax_outward(
        &self,
        py: Python<'_>,
        layers: usize,
        move_boundary: bool,
        maps: &Bound<'_, PyAny>,
        seconds: Option<f64>,
    ) -> PyResult<(
        crate::mesh_input::IndexBuffer,
        crate::mesh_input::MeshBuffer,
    )> {
        if !crate::budget::valid_seconds(seconds) {
            return Err(Error::Invalid("Invalid outward relaxation budget").into());
        }
        let budget = Budget::start(seconds);
        let maps = crate::source_constraints::read_maps(
            py,
            maps,
            &self.mesh.topology,
            self.flags.hidden_vertices.len(),
            &budget,
        )?;
        let membership = report(py, py.detach(|| self.outward_membership(&maps, &budget)))?;
        if move_boundary
            && !report(
                py,
                py.detach(|| {
                    bands::manifold(self, membership.rim.iter().copied().collect(), &budget)
                }),
            )?
        {
            return Err(SolveError::new_err(
                "The boundary touches nonmanifold geometry. Keep Relax Boundary off, or repair those connections first.",
            ));
        }
        let moved = py.detach(|| {
            let context = self.eligibility(&budget)?;
            crate::local_relaxation::outward::plan(
                &self.mesh,
                &context,
                &membership.rim,
                &membership.interior,
                layers,
                move_boundary,
                maps,
                budget.remaining(),
            )
        })?;
        let rows = crate::mesh_input::IndexBuffer::owned(
            moved.iter().map(|(row, _)| *row as i32).collect(),
        );
        let points = crate::mesh_input::MeshBuffer::positions(std::sync::Arc::new(
            moved.into_iter().flat_map(|(_, point)| point).collect(),
        ));
        Ok((rows, points))
    }

    fn open_band_rims(
        &self,
        py: Python<'_>,
        seconds: Option<f64>,
    ) -> PyResult<Option<Vec<Vec<usize>>>> {
        if !crate::budget::valid_seconds(seconds) {
            return Err(Error::Invalid("Invalid bridge budget").into());
        }
        report(
            py,
            py.detach(|| bands::open_rims(self, &Budget::start(seconds))),
        )
    }
    fn bands(&self, py: Python<'_>, seconds: Option<f64>) -> PyResult<Option<bands::Bands>> {
        if !crate::budget::valid_seconds(seconds) {
            return Err(Error::Invalid("Invalid band resolution budget").into());
        }
        report(
            py,
            py.detach(|| bands::selected(self, &Budget::start(seconds))),
        )
    }
    fn reflected_band(
        &self,
        py: Python<'_>,
        rings: Vec<Vec<usize>>,
        empty: bool,
        seconds: Option<f64>,
    ) -> PyResult<Option<Vec<usize>>> {
        report(
            py,
            py.detach(|| bands::reflected(self, rings, empty, &Budget::start(seconds))),
        )
    }
    fn manifold(
        &self,
        py: Python<'_>,
        vertices: Vec<usize>,
        seconds: Option<f64>,
    ) -> PyResult<bool> {
        if !crate::budget::valid_seconds(seconds)
            || vertices
                .iter()
                .any(|&v| v >= self.flags.hidden_vertices.len())
        {
            return Err(Error::Invalid("Invalid vertex fan input").into());
        }
        report(
            py,
            py.detach(|| {
                bands::manifold(
                    self,
                    vertices.into_iter().collect(),
                    &Budget::start(seconds),
                )
            }),
        )
    }
    #[pyo3(signature = (regions, maps, seconds, replacement=false))]
    fn images(
        &self,
        py: Python<'_>,
        regions: Vec<(Vec<usize>, Vec<usize>)>,
        maps: &Bound<'_, PyAny>,
        seconds: Option<f64>,
        replacement: bool,
    ) -> PyResult<Vec<images::Image>> {
        if !crate::budget::valid_seconds(seconds) {
            return Err(Error::Invalid("Invalid mirrored-region budget").into());
        }
        let budget = Budget::start(seconds);
        let maps = crate::source_constraints::read_maps(
            py,
            maps,
            &self.mesh.topology,
            self.flags.hidden_vertices.len(),
            &budget,
        )?;
        report(
            py,
            py.detach(|| {
                if replacement {
                    images::replacement(self, regions, &maps, &budget)
                } else {
                    images::resolve(self, regions, &maps, &budget)
                }
            }),
        )
    }
    fn selected(
        &self,
        py: Python<'_>,
        allow_holes: bool,
        allow_hidden_border: bool,
        seconds: Option<f64>,
    ) -> PyResult<selection::Resolved> {
        if !crate::budget::valid_seconds(seconds) {
            return Err(Error::Invalid("Invalid region selection budget").into());
        }
        report(
            py,
            py.detach(|| {
                selection::selected(
                    self,
                    allow_holes,
                    allow_hidden_border,
                    &Budget::start(seconds),
                )
            }),
        )
    }
    #[allow(clippy::too_many_arguments)]
    fn boundary(
        &self,
        py: Python<'_>,
        mut faces: BTreeSet<usize>,
        allow_holes: bool,
        expand: bool,
        allow_hidden_border: bool,
        outer_edges: Option<BTreeSet<usize>>,
        seconds: Option<f64>,
    ) -> PyResult<(Vec<usize>, Vec<usize>)> {
        if !crate::budget::valid_seconds(seconds)
            || faces.iter().any(|&f| f >= self.flags.hidden_faces.len())
            || outer_edges
                .as_ref()
                .is_some_and(|e| e.iter().any(|&v| v >= self.flags.hidden_edges.len()))
        {
            return Err(Error::Invalid("Invalid source boundary input").into());
        }
        report(
            py,
            py.detach(|| {
                let ring = boundary::resolve(
                    self,
                    &mut faces,
                    allow_holes,
                    expand,
                    allow_hidden_border,
                    outer_edges.as_ref(),
                    &Budget::start(seconds),
                )?;
                Ok((ring, faces.into_iter().collect()))
            }),
        )
    }
}
