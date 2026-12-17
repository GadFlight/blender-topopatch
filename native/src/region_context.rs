// SPDX-License-Identifier: CC0-1.0
//! Immutable source flags and incidence shared by selection, boundary and recovery resolution.
use crate::{
    Point,
    budget::Budget,
    errors::{Error, SolveError},
    mesh_input::MeshInput,
    vector::{cross, mathutils_dot, mean, sub},
};
use pyo3::prelude::*;
use std::collections::{BTreeMap, BTreeSet, HashSet};
use std::sync::{Arc, Mutex};
#[path = "region_adapt.rs"]
pub(crate) mod adapt;
#[path = "region_bands.rs"]
pub(crate) mod bands;
#[path = "region_boundary.rs"]
pub(crate) mod boundary;
#[path = "region_circle.rs"]
pub(crate) mod circle;
#[path = "region_fill.rs"]
pub(crate) mod fill;
#[path = "region_finish.rs"]
pub(crate) mod finished;
#[path = "region_images.rs"]
pub(crate) mod images;
#[path = "path_selection.rs"]
mod paths;
#[path = "polygon_route.rs"]
pub(crate) mod polygon;
#[path = "region_polygon.rs"]
pub(crate) mod polygon_fill;
#[path = "region_quality.rs"]
pub(crate) mod quality;
#[path = "region_recovery.rs"]
pub(crate) mod recovery;
#[path = "region_route.rs"]
pub(crate) mod route;
#[path = "region_selection.rs"]
mod selection;
#[path = "selection_mirror.rs"]
mod selection_mirror;
#[path = "region_path.rs"]
pub(crate) mod smoothed;
#[cfg(test)]
#[path = "../../tests/native_source_context.rs"]
mod tests;
#[path = "region_untangle.rs"]
pub(crate) mod untangle;

#[derive(Clone)]
pub(crate) enum Problem {
    Calculation(Error),
    Refused(String, Option<Vec<usize>>, Option<String>),
    Symmetry(&'static str),
    SymmetryEvidence(String, Vec<usize>),
    SeparatePatches(String),
    SymmetryMismatch(&'static str),
    Projection(crate::orbits::Failure),
    PathFit(String, Vec<usize>),
    /// The spline solve itself failed; Python raises its typed spline refusal.
    SplineFit(&'static str),
    SourceReflection(usize),
}
impl From<Error> for Problem {
    fn from(error: Error) -> Self {
        Self::Calculation(error)
    }
}
impl Problem {
    pub(crate) fn message(message: &str) -> Self {
        Self::Refused(message.into(), None, None)
    }
    pub(crate) fn vertices(message: &str, vertices: impl IntoIterator<Item = usize>) -> Self {
        Self::Refused(message.into(), Some(vertices.into_iter().collect()), None)
    }
}
pub(crate) fn report<T>(py: Python<'_>, result: Result<T, Problem>) -> PyResult<T> {
    result.map_err(|error| error.exception(py))
}

/// A band and each of its distinct mirrored copies: mask, rims and faces.
type BandCopies = [(u8, Vec<Vec<usize>>, Vec<usize>)];

/// A band fill's style from the operator's mode, explicit loop count and the mesh's face
/// slots when the fill keeps material borders. Bands whose faces carry several slots join
/// their material domains, after their reflected images are checked to match
/// (`material_source::check_images`); the style then holds one slot per band face.
fn band_style(
    ctx: &RegionContext,
    (mode, loops, slots): (String, Option<usize>, Option<Vec<i32>>),
    band: &(Vec<Vec<usize>>, Vec<usize>),
    copies: &BandCopies,
    maps: &[(usize, Vec<i32>)],
    budget: &Budget,
) -> Result<crate::disk_input::recovery::BandStyle, Problem> {
    let face_count = ctx.flags.hidden_faces.len();
    if slots
        .as_ref()
        .is_some_and(|slots| slots.len() != face_count)
        || std::iter::once(&band.1)
            .chain(copies.iter().map(|copy| &copy.2))
            .flatten()
            .any(|&f| f >= face_count)
    {
        return Err(Error::Invalid("Invalid band material slots").into());
    }
    let mixed = |faces: &[usize]| {
        slots.as_ref().is_some_and(|slots| {
            faces
                .first()
                .is_some_and(|&first| faces.iter().any(|&f| slots[f] != slots[first]))
        })
    };
    let slots = match slots {
        Some(slots) if mixed(&band.1) || copies.iter().any(|copy| mixed(&copy.2)) => slots,
        _ => {
            return Ok(crate::disk_input::recovery::BandStyle {
                mode,
                loops,
                slots: None,
            });
        }
    };
    let rim: Vec<usize> = band.0.iter().flatten().copied().collect();
    let own: BTreeSet<usize> = rim.iter().copied().collect();
    let mut images = vec![(band.1.as_slice(), 0)];
    for (mask, pairs) in route::reflections(&rim, maps, budget)? {
        let target: BTreeSet<usize> = pairs.iter().map(|&(_, other)| other).collect();
        let faces = if target == own {
            &band.1
        } else {
            &copies
                .iter()
                .find(|copy| copy.1.iter().flatten().copied().collect::<BTreeSet<_>>() == target)
                .ok_or(Error::Invalid("A reflected band has no copy"))?
                .2
        };
        images.push((faces.as_slice(), mask));
    }
    crate::material_source::check_images(ctx, &images, &slots, maps, budget)?;
    Ok(crate::disk_input::recovery::BandStyle {
        mode,
        loops,
        slots: Some(band.1.iter().map(|&f| slots[f]).collect()),
    })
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
            Problem::Refused(message, vertices, diagnostic) => {
                let error = SolveError::new_err(message);
                if let Some(vertices) = vertices {
                    crate::errors::failure(py, &error)
                        .expect("exception attributes")
                        .vertices(py, vertices)
                        .expect("exception attributes");
                }
                if diagnostic.is_some() {
                    crate::errors::failure(py, &error)
                        .expect("exception attributes")
                        .diagnostic = diagnostic;
                }
                error
            }
            Problem::SeparatePatches(message) => crate::errors::tagged(
                py,
                SolveError::new_err(message),
                crate::errors::reason::SEPARATE_PATCHES,
            ),
            Problem::Symmetry(message) => {
                let error = SolveError::new_err(message);
                crate::errors::failure(py, &error)
                    .expect("exception attributes")
                    .symmetry = true;
                error
            }
            Problem::SymmetryEvidence(message, vertices) => {
                let error = SolveError::new_err(message);
                let mut failure = crate::errors::failure(py, &error).expect("exception attributes");
                failure.symmetry = true;
                failure
                    .vertices(py, vertices)
                    .expect("exception attributes");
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
    contact_replacements: Option<Arc<BTreeSet<usize>>>,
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
    /// `band_style` with the mesh's face slots read from Python.
    fn read_style(
        &self,
        py: Python<'_>,
        (mode, loops, slots): (String, Option<usize>, Option<pyo3::buffer::PyBuffer<i32>>),
        band: &(Vec<Vec<usize>>, Vec<usize>),
        copies: &BandCopies,
        maps: &[(usize, Vec<i32>)],
        budget: &Budget,
    ) -> PyResult<crate::disk_input::recovery::BandStyle> {
        let slots = slots
            .map(|buffer| crate::mesh_input::read(py, buffer, 1))
            .transpose()?;
        report(
            py,
            py.detach(|| band_style(self, (mode, loops, slots), band, copies, maps, budget)),
        )
    }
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
        let (bands, _) = bands::selected(self, budget, true)?;
        let regions = match bands {
            Some(bands) => bands
                .into_iter()
                .map(|(rings, faces)| {
                    rim.extend(rings.iter().flatten().copied());
                    let first = rings.into_iter().next().expect("a band has rims");
                    (first, faces)
                })
                .collect(),
            None => selection::selected(self, true, false, false, budget)?,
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
                return Err(images::separate_patches(&regions));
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
            contact_replacements: self.contact_replacements.clone(),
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
            contact_replacements: self.contact_replacements.clone(),
        }
    }
    pub(crate) fn replacing_together(&self, faces: &BTreeSet<usize>) -> Self {
        let mut scoped = self.shared();
        scoped.contact_replacements = Some(Arc::new(faces.clone()));
        scoped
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
            contact_replacements: None,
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

    /// Diagnostics can select a face only when every corner still has a source row.
    pub(crate) fn source_face_corners(&self, face: usize) -> Vec<usize> {
        self.corners(face)
            .iter()
            .map(|&row| {
                let row = row as usize;
                match &self.origin {
                    Some(origin) => usize::try_from(origin.originals[row]).ok(),
                    None => Some(row),
                }
            })
            .collect::<Option<Vec<_>>>()
            .unwrap_or_default()
    }
    pub(crate) fn linked(&self, e: usize) -> &[i32] {
        self.mesh.topology.edge_faces().at(e)
    }
    /// The area of `faces` and the reference face area of the first two visible rings of
    /// faces around them (`density_policy.reference`).
    pub(crate) fn surrounding_density(
        &self,
        faces: BTreeSet<usize>,
        budget: &Budget,
    ) -> Result<Option<(f64, f64)>, Error> {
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
        py.detach(|| crate::source_constraints::SourceConstraints::from_owned(self, maps, &budget))
            .map_err(Into::into)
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
        py.detach(|| self.prepare(&budget))?;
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

    /// A Patch to Material request in one call (`selection_mirror::material_patch`): the
    /// faces to assign and, given the mesh's face slots, the slot at the patch border.
    #[pyo3(signature = (maps, slots, slot_count, seconds))]
    fn material_patch(
        &self,
        py: Python<'_>,
        maps: &Bound<'_, PyAny>,
        slots: Option<pyo3::buffer::PyBuffer<i32>>,
        slot_count: usize,
        seconds: Option<f64>,
    ) -> PyResult<selection_mirror::MaterialPatch> {
        let budget = Budget::checked(seconds)?;
        let maps = crate::source_constraints::read_maps(
            py,
            maps,
            &self.mesh.topology,
            self.flags.hidden_vertices.len(),
            &budget,
        )?;
        let slots = slots
            .map(|buffer| crate::mesh_input::read(py, buffer, 1))
            .transpose()?;
        if slots
            .as_ref()
            .is_some_and(|slots| slots.len() != self.flags.hidden_faces.len())
        {
            return Err(Error::Invalid("Invalid material face slots").into());
        }
        let found = py.detach(|| {
            selection_mirror::material_patch(
                self,
                &maps,
                slots.as_deref().map(|slots| (slots, slot_count)),
                &budget,
            )
        });
        Ok(match found {
            Ok(patch) => patch,
            Err(problem) => selection_mirror::MaterialPatch {
                failure: Some(problem.exception(py).into_value(py).into_any()),
                ..selection_mirror::MaterialPatch::default()
            },
        })
    }

    /// A Smooth Path request in one call (`region_path.rs`): the selected path unless
    /// `guide` retains it, the Control Points it starts from or is clamped to, and the
    /// fitted, repaired path.
    #[allow(clippy::too_many_arguments)]
    fn smooth_path(
        &self,
        py: Python<'_>,
        guide: Option<(Vec<usize>, bool)>,
        controls: Option<usize>,
        even: bool,
        maps: &Bound<'_, PyAny>,
        surrounding: usize,
        seconds: Option<f64>,
    ) -> PyResult<smoothed::SmoothedPath> {
        smoothed::smooth_path(self, py, guide, controls, even, maps, surrounding, seconds)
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
        retained: Option<finished::Retained>,
    ) -> PyResult<
        Option<(
            crate::local_relaxation::border::Refinished,
            Option<finished::Finish>,
        )>,
    > {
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
                let Some((mut moved, refreshed)) = crate::local_relaxation::border::refinish(
                    self,
                    source,
                    layers,
                    move_boundary,
                    maps,
                    tangent,
                    original_surface,
                    refresh,
                    settle,
                    retained.as_ref().map(|r| r.donors.as_slice()),
                    &budget,
                )?
                else {
                    return Ok(None);
                };
                let finish = if let Some(mut retained) = retained {
                    // The previous measurement describes a different placement. A
                    // successful sweep was checked above. With no accepted movement,
                    // measure the fixed rim itself, which can also miss the target.
                    let checked = move_boundary && original_surface;
                    if checked {
                        let miss = if moved.is_empty() || refreshed.is_some() {
                            crate::local_relaxation::border::boundary_miss(
                                self,
                                source,
                                &retained.donors,
                                &moved,
                                &budget,
                            )?
                        } else {
                            None
                        };
                        retained.surface = (miss, false);
                    }
                    let surface = retained.surface;
                    let mut result = retained.finish(source, self, moved.clone(), &budget)?;
                    if checked && !result.surface_measured {
                        result.surface_measured = true;
                        result.surface_gap = surface.0;
                    }
                    Some(result)
                } else {
                    None
                };
                if let Some(finish) = &finish {
                    moved.extend(finish.moved.iter().copied());
                }
                Ok(Some(((moved, refreshed), finish)))
            }),
        )
    }

    /// Finish a retained fill whose surroundings stay as published: this phase holds
    /// its final positions (Relax Interior turned on for Adjust Last Operation).
    fn finish_fill(
        &self,
        py: Python<'_>,
        source: &RegionContext,
        retained: finished::Retained,
        seconds: Option<f64>,
    ) -> PyResult<finished::Finish> {
        let budget = Budget::checked(seconds)?;
        report(
            py,
            py.detach(|| retained.finish(source, self, Vec::new(), &budget)),
        )
    }

    /// A Circle request in one call (`region_circle.rs`): its patch, then its coordinate
    /// shape, Concentric replacement, or Smooth preparation and fill.
    #[allow(clippy::too_many_arguments)]
    fn circle(
        &self,
        py: Python<'_>,
        request: circle::CircleRequest,
        select_mode: (bool, bool, bool),
        maps: &Bound<'_, PyAny>,
        material_slots: Option<Bound<'_, PyAny>>,
        browser: Option<PyRefMut<'_, crate::density_inset::DensityBrowser>>,
        seconds: Option<f64>,
    ) -> PyResult<circle::Circled> {
        circle::circle(
            self,
            py,
            request,
            select_mode,
            maps,
            material_slots,
            browser,
            seconds,
        )
    }

    /// A Polygon request in one call (`region_polygon.rs`): its outline, shape and fill.
    #[allow(clippy::too_many_arguments)]
    fn polygon(
        &self,
        py: Python<'_>,
        request: polygon_fill::PolygonRequest,
        select_mode: (bool, bool, bool),
        maps: &Bound<'_, PyAny>,
        material_slots: Option<Bound<'_, PyAny>>,
        browser: Option<PyRefMut<'_, crate::density_inset::DensityBrowser>>,
        seconds: Option<f64>,
    ) -> PyResult<polygon_fill::Polygoned> {
        polygon_fill::polygon(
            self,
            py,
            request,
            select_mode,
            maps,
            material_slots,
            browser,
            seconds,
        )
    }

    fn repositioned(&self, mesh: &MeshInput) -> PyResult<Self> {
        self.with_mesh(mesh).map_err(Into::into)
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
    /// A fill request in one call: its route, then the band fill or Density step, the
    /// band or region relaxation, or the disk fill it resolves to (`fill::fill`).
    #[allow(clippy::too_many_arguments)]
    fn fill(
        &self,
        py: Python<'_>,
        request: fill::FillRequest,
        select_mode: (bool, bool, bool),
        maps: &Bound<'_, PyAny>,
        material_slots: Option<Bound<'_, PyAny>>,
        browser: Option<PyRefMut<'_, crate::density_inset::DensityBrowser>>,
        seconds: Option<f64>,
    ) -> PyResult<fill::Filled> {
        fill::fill(
            self,
            py,
            request,
            select_mode,
            maps,
            material_slots,
            browser,
            seconds,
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
}

/// The fill stages `region_fill` dispatches to after its route (`region_fill::fill`).
impl RegionContext {
    /// Fill a two-rim strip and its mirrored copies as one finished result.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn fill_band(
        &self,
        py: Python<'_>,
        band: (Vec<Vec<usize>>, Vec<usize>),
        copies: Vec<(u8, Vec<Vec<usize>>, Vec<usize>)>,
        initial: Vec<(usize, Point)>,
        masks: Vec<u8>,
        density: f64,
        goal: &str,
        axes: Vec<usize>,
        allow_tris: bool,
        count_target: bool,
        scan: i32,
        relax: bool,
        layers: usize,
        move_boundary: bool,
        tangent: bool,
        maps: &Bound<'_, PyAny>,
        measure: Option<(bool, f64)>,
        style: (String, Option<usize>, Option<pyo3::buffer::PyBuffer<i32>>),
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
        let style = self.read_style(py, style, &band, &copies, &maps, &budget)?;
        crate::disk_input::recovery::fill_band(
            self,
            py,
            band,
            copies,
            initial,
            masks,
            density,
            goal,
            axes,
            allow_tris,
            count_target,
            scan,
            relax,
            layers,
            move_boundary,
            tangent,
            maps,
            measure,
            &style,
            &budget,
        )
    }
    /// One Denser or Looser step on a two-rim strip, searched wholly in the engine.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn browse_band(
        &self,
        py: Python<'_>,
        mut browser: PyRefMut<'_, crate::density_inset::DensityBrowser>,
        band: (Vec<Vec<usize>>, Vec<usize>),
        copies: Vec<(u8, Vec<Vec<usize>>, Vec<usize>)>,
        initial: Vec<(usize, Point)>,
        masks: Vec<u8>,
        goal: &str,
        axes: Vec<usize>,
        allow_tris: bool,
        relax: bool,
        layers: usize,
        move_boundary: bool,
        tangent: bool,
        maps: &Bound<'_, PyAny>,
        walk: (f64, i32, Option<f64>),
        bound: (bool, f64),
        images: Option<(usize, usize)>,
        style: (String, Option<usize>, Option<pyo3::buffer::PyBuffer<i32>>),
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
        let budget = Budget::start(seconds);
        let maps = crate::source_constraints::read_maps(
            py,
            maps,
            &self.mesh.topology,
            self.flags.hidden_vertices.len(),
            &budget,
        )?;
        let style = self.read_style(py, style, &band, &copies, &maps, &budget)?;
        recovery::browse_band(
            self,
            py,
            &mut browser,
            band,
            copies,
            initial,
            masks,
            goal,
            axes,
            allow_tris,
            relax,
            layers,
            move_boundary,
            tangent,
            maps,
            walk,
            bound,
            images,
            &style,
            seconds,
        )
    }
    /// Relax a two-rim band between its fixed rims, then its surroundings, as one result.
    ///
    /// The band's own refusal is raised; a refusal of the surroundings comes back beside
    /// the result.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn relax_band_complete(
        &self,
        py: Python<'_>,
        bands: Vec<(Vec<Vec<usize>>, Vec<usize>)>,
        maps: &Bound<'_, PyAny>,
        initial: Vec<(usize, Point)>,
        goal: &str,
        debug: bool,
        layers: usize,
        move_boundary: bool,
        tangent: bool,
        seconds: Option<f64>,
    ) -> PyResult<crate::band_relax::Completed> {
        let budget = Budget::start(seconds);
        let relaxed =
            crate::band_relax::source(self, py, bands, maps, initial, goal, debug, seconds)?;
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

    /// Relax regions inside their fixed rims, then their surroundings, as one result.
    ///
    /// Returns the interior relaxation, the surrounding vertices that moved, a projection
    /// failure of the surroundings, and any other refusal of the surroundings. The
    /// interior's own refusal is raised. A `routed` (face-stepped) result is also checked
    /// against the original polygons it reshapes; its refusal is returned as the last.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn relax_complete(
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
            Ok((moved, None)) if routed => {
                // A face-stepped outline keeps its original polygons: refuse a relaxation
                // that would fold or collapse one, as a refusal of the surroundings.
                let positions: Vec<_> = coordinates.iter().chain(&moved).copied().collect();
                let (bad, damaged) =
                    py.detach(|| crate::region_conform::validate(self, &positions, &budget))?;
                let refused = if !bad.is_empty() {
                    Some(Problem::vertices(
                        "This deformation would fold or collapse an existing face while keeping the original topology. No cuts or movement were applied. Try a gentler shape or a replacement operation.",
                        bad,
                    ))
                } else if damaged {
                    Some(Problem::message(
                        "The original faces cannot safely represent this deformation without changing topology. No cuts or movement were applied. Try a gentler shape or a replacement operation.",
                    ))
                } else {
                    None
                };
                (
                    relaxed,
                    moved,
                    None,
                    refused.map(|p| p.exception(py).into_value(py).into_any()),
                )
            }
            Ok((moved, failure)) => (relaxed, moved, failure, None),
            Err(problem) => (
                relaxed,
                Vec::new(),
                None,
                Some(problem.exception(py).into_value(py).into_any()),
            ),
        })
    }
    /// Fill a disk resolved to `regions` and their `images`: its mirror images in their
    /// canonical order, or one Denser or Looser step (`disk::fill`). `browser` carries
    /// a Density walk's scored intervals between steps.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn fill_disk(
        &self,
        py: Python<'_>,
        regions: Vec<(Vec<usize>, Vec<usize>)>,
        images: Vec<images::Image>,
        maps: &Bound<'_, PyAny>,
        material_slots: Option<pyo3::buffer::PyBuffer<i32>>,
        request: recovery::disk::DiskRequest,
        mut browser: Option<PyRefMut<'_, crate::density_inset::DensityBrowser>>,
        seconds: Option<f64>,
    ) -> PyResult<recovery::disk::DiskFilled> {
        let slots = material_slots
            .map(|buffer| crate::mesh_input::read(py, buffer, 1))
            .transpose()?;
        let faces = self.flags.hidden_faces.len();
        if !crate::budget::valid_seconds(seconds)
            || slots.as_ref().is_some_and(|slots| slots.len() != faces)
            || images
                .iter()
                .flat_map(|image| &image.1)
                .any(|&f| f >= faces)
            || request.walk.is_some() != browser.is_some()
        {
            return Err(Error::Invalid("Invalid disk fill request").into());
        }
        let budget = Budget::start(seconds);
        let maps = crate::source_constraints::read_maps(
            py,
            maps,
            &self.mesh.topology,
            self.flags.hidden_vertices.len(),
            &budget,
        )?;
        recovery::disk::fill(
            self,
            py,
            regions,
            images,
            maps,
            slots,
            &request,
            browser.as_deref_mut(),
            &budget,
        )
    }
    /// A fill request's route, resolved in one call (`route::resolve`): `options` are the
    /// guide, Cleanse Border, hidden-border allowance, prepared rim, surrounding layers,
    /// Relax Boundary and a Density request.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn route(
        &self,
        py: Python<'_>,
        mode: &str,
        goal: &str,
        flat_fallback: bool,
        select_mode: (bool, bool, bool),
        options: (bool, bool, bool, bool, usize, bool, bool),
        maps: &Bound<'_, PyAny>,
        material_slots: Option<pyo3::buffer::PyBuffer<i32>>,
        seconds: Option<f64>,
    ) -> PyResult<route::Route> {
        let (guide, cleanse, hidden_border, prepared, layers, relax_boundary, density) = options;
        let slots = material_slots
            .map(|buf| crate::mesh_input::read(py, buf, 1))
            .transpose()?;
        if slots
            .as_ref()
            .is_some_and(|s| s.len() != self.flags.hidden_faces.len())
            || !crate::budget::valid_seconds(seconds)
            || !matches!(
                mode,
                "RELAX" | "GRID" | "ADAPTIVE" | "CONCENTRIC" | "CONCENTRIC_GRID"
            )
            || !matches!(goal, "ORIGINAL" | "FLAT" | "DOME")
        {
            return Err(Error::Invalid("Invalid fill route request").into());
        }
        let budget = Budget::start(seconds);
        let maps = crate::source_constraints::read_maps(
            py,
            maps,
            &self.mesh.topology,
            self.flags.hidden_vertices.len(),
            &budget,
        )?;
        let request = route::Request {
            mode,
            goal,
            flat_fallback,
            select_mode,
            guide,
            cleanse,
            hidden_border,
            prepared,
            surroundings: layers > 0 || relax_boundary,
            density,
        };
        let mut detail = None;
        let resolved = py.detach(|| {
            route::resolve(
                self,
                &request,
                &maps,
                slots.as_deref(),
                &budget,
                &mut detail,
            )
        });
        match resolved {
            Ok((mut found, refused)) => {
                found.refusal = refused.map(|p| p.exception(py).into_value(py).into_any());
                Ok(found)
            }
            Err(problem) => {
                let error = problem.exception(py);
                // A selection that no route accepts also reports why it was not a band.
                if let Some(detail) = detail.filter(|d| !d.is_empty()) {
                    let mut failure = crate::errors::failure(py, &error)?;
                    failure.diagnostic = Some(match failure.diagnostic.take() {
                        Some(own) if !own.is_empty() => format!("{own}\n{detail}"),
                        _ => detail,
                    });
                }
                Err(error)
            }
        }
    }
}
