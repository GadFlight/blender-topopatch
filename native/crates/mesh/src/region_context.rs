// SPDX-License-Identifier: CC0-1.0
//! The captured source a region operation reads: its mesh, visibility and selection
//! flags, row maps to its source and the refusals region resolution reports.
use crate::Position;
use crate::{
    Point,
    budget::Budget,
    domains::{Domains, FlagColumns},
    errors::{Error, Fault},
    mesh_input::MeshInput,
    row_case::{Fate, Mirrored, Provenance, RowCase},
    vector::{cross, mathutils_dot, mean, sub},
};
use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};
use std::sync::{Arc, Mutex, OnceLock};
#[path = "region_boundary.rs"]
pub mod boundary;
#[path = "region_route.rs"]
pub mod route;
#[path = "contacts.rs"]
pub mod untangle;

/// The area of some faces and the reference face area around them.
#[derive(Clone, Copy, Debug)]
pub struct SurroundingDensity {
    pub area: f64,
    pub reference: f64,
}

/// A region of the source: its ordered rim and its face set.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct RegionFaces {
    pub ring: Vec<usize>,
    pub faces: BTreeSet<usize>,
}

#[derive(Clone)]
pub enum Problem {
    Calculation(Error),
    /// A refusal with the vertices it concerns and an optional diagnostic.
    Refused {
        message: String,
        vertices: Option<Vec<usize>>,
        diagnostic: Option<String>,
    },
    Symmetry(&'static str),
    /// A symmetry refusal with the vertices that show it.
    SymmetryEvidence {
        message: String,
        vertices: Vec<usize>,
    },
    /// Independent patches, with the vertices of those that are not the largest.
    SeparatePatches {
        message: String,
        vertices: Vec<usize>,
    },
    SymmetryMismatch(&'static str),
    Projection(crate::orbits::Failure),
    /// A path that cannot be fitted, with the vertices it would damage.
    PathFit {
        message: String,
        vertices: Vec<usize>,
    },
    /// The spline solve itself failed; Python raises its typed spline refusal.
    SplineFit(&'static str),
    SourceReflection(usize),
}
/// A cache a later stage keeps for one coordinate phase (the surface rows' preparation),
/// made on first use. Its owner is above this crate, so it is held by type; every phase
/// holds the same type.
#[derive(Default)]
pub struct PhaseCache {
    rows: std::sync::OnceLock<Box<dyn std::any::Any + Send + Sync>>,
    /// The source's own exterior contacts around each replaced face set, which every
    /// candidate layout for that set is compared with.
    baselines: Mutex<Vec<(Vec<usize>, ContactBaseline)>>,
}

#[derive(Clone)]
pub struct Origin {
    pub source: std::sync::Arc<crate::mesh_input::Topology>,
    /// What became of each source face.
    pub faces: KeptRows,
    pub created: std::sync::Arc<Vec<Vec<i32>>>,
    /// Where each phase vertex comes from.
    pub originals: SourceRows,
    /// What became of each source vertex.
    pub vertices: KeptRows,
    pub created_vertices: std::sync::Arc<Vec<Vec<i32>>>,
    pub rings: std::sync::Arc<Vec<Vec<usize>>>,
    /// Source partners of fixed band vertices, retained across position-only adjustments.
    pub band_maps: Option<crate::source_constraints::Maps>,
}

/// The answer `C` gives for every row of one mesh about another. Python shares the int32
/// buffer without copying; the reserved value it stores for a row without a counterpart is
/// private to this type and its Python counterpart (`batch_arrays.RowMap`).
#[derive(Debug, PartialEq)]
pub struct RowMap<C>(
    std::sync::Arc<Vec<i32>>,
    std::marker::PhantomData<fn() -> C>,
);
impl<C> Clone for RowMap<C> {
    fn clone(&self) -> Self {
        Self(self.0.clone(), std::marker::PhantomData)
    }
}
/// Each composed row's origin in the source.
pub type SourceRows = RowMap<Provenance>;
/// Each source row's place in the composed mesh.
pub type KeptRows = RowMap<Fate>;
/// Each vertex's partner across one mirror axis.
pub type MirrorRows = RowMap<Mirrored>;

/// One enabled mirror axis (0, 1 or 2) with each source vertex's partner row across it.
#[derive(Clone, Debug, PartialEq)]
pub struct AxisMap {
    pub axis: usize,
    pub map: MirrorRows,
}

impl From<Error> for Problem {
    fn from(error: Error) -> Self {
        Self::Calculation(error)
    }
}
impl Problem {
    pub fn message(message: &str) -> Self {
        Self::Refused {
            message: message.into(),
            vertices: None,
            diagnostic: None,
        }
    }
    pub fn vertices(message: &str, vertices: impl IntoIterator<Item = usize>) -> Self {
        Self::Refused {
            message: message.into(),
            vertices: Some(vertices.into_iter().collect()),
            diagnostic: None,
        }
    }
    pub fn separate_patches(message: impl Into<String>, vertices: Vec<usize>) -> Self {
        Self::SeparatePatches {
            message: message.into(),
            vertices,
        }
    }
}
pub fn report<T>(result: Result<T, Problem>) -> Result<T, Fault> {
    result.map_err(Fault::from)
}

impl Problem {
    pub fn is_solve(&self) -> bool {
        match self {
            Self::Calculation(error) => matches!(error, Error::Solve { .. }),
            Self::SourceReflection(_) => false,
            _ => true,
        }
    }
}
impl From<Problem> for Fault {
    fn from(problem: Problem) -> Self {
        match problem {
            Problem::Calculation(error) => error.into(),
            Problem::Refused {
                message,
                vertices,
                diagnostic,
            } => {
                let mut fault = Fault::solve(message);
                if let Some(vertices) = vertices {
                    fault.details().vertices = Some(vertices);
                }
                if diagnostic.is_some() {
                    fault.details().diagnostic = diagnostic;
                }
                fault
            }
            Problem::SeparatePatches { message, vertices } => {
                let mut fault =
                    Fault::solve(message).tagged(crate::errors::reason::SEPARATE_PATCHES);
                if !vertices.is_empty() {
                    fault.details().vertices = Some(vertices);
                }
                fault
            }
            Problem::Symmetry(message) => {
                let mut fault = Fault::solve(message);
                fault.details().symmetry = true;
                fault
            }
            Problem::SymmetryEvidence { message, vertices } => {
                let mut fault = Fault::solve(message);
                let details = fault.details();
                details.symmetry = true;
                details.vertices = Some(vertices);
                fault
            }
            Problem::Projection(failure) => projection(failure),
            Problem::SymmetryMismatch(message) => {
                let mut fault = Fault::solve(message);
                fault.details().symmetry_mismatch = true;
                fault
            }
            Problem::PathFit { message, vertices } => {
                let mut fault = Fault::solve(message);
                let details = fault.details();
                details.vertices = Some(vertices);
                details.path_fit = true;
                fault
            }
            Problem::SplineFit(message) => {
                let mut fault = Fault::solve(message);
                fault.details().spline_fit = true;
                fault
            }
            Problem::SourceReflection(vertex) => {
                let mut fault = Fault::from(Error::Reflection);
                fault.details().source_reflection_vertex = Some(vertex);
                fault
            }
        }
    }
}

pub const HIDDEN_CONTACT: &str =
    "Hidden geometry touches this operation. Reveal it with Alt+H and try again.";

/// The patch with the most faces; the lowest first face breaks a tie.
pub fn largest_patch(patches: &[BTreeSet<usize>]) -> Option<usize> {
    (0..patches.len()).min_by_key(|&i| {
        (
            std::cmp::Reverse(patches[i].len()),
            patches[i].first().copied(),
        )
    })
}

pub struct RegionFlags {
    pub has_hidden: bool,
    pub hidden: Domains<std::sync::Arc<Vec<u8>>>,
    pub selected: Domains<std::sync::Arc<Vec<u8>>>,
}

impl RegionFlags {
    pub fn columns(&self) -> FlagColumns<&std::sync::Arc<Vec<u8>>> {
        FlagColumns {
            hidden: self.hidden.as_ref(),
            selected: self.selected.as_ref(),
        }
    }
    /// Borrowed views of every column.
    pub fn slices(&self) -> FlagColumns<&[u8]> {
        self.columns().map(|values| values.as_slice())
    }
}

/// A patch's surface in triangles finer than its faces, for a surface that has moved and that
/// its few old vertices no longer describe. Faces outside the patch are unchanged.
pub struct FineSurface {
    topology: Arc<crate::mesh_input::Topology>,
    /// The coordinates of the vertices numbered after the mesh's own.
    added: Vec<f32>,
    /// Where each mesh face's rows start in `topology`, then the row count.
    rows: Vec<usize>,
}

/// The surface some faces describe, as a mesh and the face rows that cover it. Mesh vertices
/// keep their numbers.
pub struct SurfaceMesh {
    pub mesh: MeshInput,
    pub faces: Vec<usize>,
}

impl SurfaceMesh {
    pub fn corners(&self, face: usize) -> &[i32] {
        self.mesh.topology.face_vertices(face)
    }
}

impl FineSurface {
    /// `triangles` replace the faces they are listed under. Their corners number the mesh's
    /// vertices, then `added`.
    pub fn new(
        mesh: &MeshInput,
        triangles: &BTreeMap<usize, Vec<[usize; 3]>>,
        added: &[Point],
    ) -> Self {
        let mut offsets = vec![0];
        let mut corners = Vec::new();
        let mut rows = vec![0];
        for face in 0..mesh.counts().faces {
            if let Some(finer) = triangles.get(&face) {
                for triangle in finer {
                    corners.extend(triangle.map(|v| v as i32));
                    offsets.push(corners.len() as i32);
                }
            } else {
                corners.extend(mesh.topology.face_vertices(face));
                offsets.push(corners.len() as i32);
            }
            rows.push(offsets.len() - 1);
        }
        Self {
            topology: Arc::new(crate::mesh_input::Topology {
                vertices: mesh.counts().vertices + added.len(),
                edges: Vec::new(),
                offsets,
                corners,
                corner_edges: Vec::new(),
                vertex_edges: OnceLock::new(),
                vertex_faces: OnceLock::new(),
                edge_faces: OnceLock::new(),
            }),
            added: added.iter().flatten().copied().collect(),
            rows,
        }
    }
}

pub struct RegionContext {
    pub mesh: MeshInput,
    pub flags: std::sync::Arc<RegionFlags>,
    pub origin: Option<Origin>,
    pub repair_cache: std::sync::Arc<std::sync::OnceLock<crate::repair_topology::RepairContext>>,
    pub outward_cache: Arc<Mutex<Option<Arc<OutwardMembership>>>>,
    /// Surface-row preparation, shared while the coordinates are unchanged.
    pub row_cache: Arc<PhaseCache>,
    pub contact_blocks: Arc<std::sync::OnceLock<untangle::ContactBlocks>>,
    pub contact_replacements: Option<Arc<BTreeSet<usize>>>,
    /// The coordinates from before Circle or Polygon moved the patch and its surroundings.
    /// Only crossings the mesh had there were the user's.
    pub unmoved: Option<Arc<Vec<f32>>>,
    pub fine: Option<Arc<FineSurface>>,
    /// The coordinates of the mesh `surface` returns, shared while they are unchanged.
    pub fine_positions: Arc<OnceLock<Arc<Vec<f32>>>>,
}
/// The bands or selected regions an outward relaxation moves around, with their rim and
/// interior vertices, for the maps they were resolved with.
pub struct OutwardMembership {
    pub maps: crate::source_constraints::Maps,
    pub rim: Vec<usize>,
    pub interior: HashSet<usize>,
}

pub type ContactBaseline = Arc<std::sync::OnceLock<untangle::Contacts>>;

impl PhaseCache {
    /// The cache, made empty on first use.
    pub fn of<T: Default + Send + Sync + 'static>(&self) -> &T {
        self.rows
            .get_or_init(|| Box::<T>::default())
            .downcast_ref()
            .expect("a phase cache holds one type")
    }
    /// The shared exterior-contact baseline for layouts replacing `replaced`, measured
    /// when first needed.
    pub fn contact_baseline(&self, replaced: &BTreeSet<usize>) -> ContactBaseline {
        retained(&self.baselines, replaced.iter().copied().collect(), || {
            Ok(ContactBaseline::default())
        })
        .expect("an empty baseline is always made")
    }
}

/// Recovery offers many candidate regions; keep only the most recent few.
const RETAINED: usize = 8;

/// The value cached under key, made and kept with the most recent few when missing.
pub fn retained<K: PartialEq, V: Clone>(
    store: &Mutex<Vec<(K, V)>>,
    key: K,
    make: impl FnOnce() -> Result<V, Error>,
) -> Result<V, Error> {
    if let Some((_, value)) = store.lock().unwrap().iter().find(|(k, _)| *k == key) {
        return Ok(value.clone());
    }
    // An interrupted computation is not stored, so a later budget can complete it.
    let value = make()?;
    let mut store = store.lock().unwrap();
    if store.len() == RETAINED {
        store.remove(0);
    }
    store.push((key, value.clone()));
    Ok(value)
}

/// Test fixtures spell an axis's rows as Python does.
impl AxisMap {
    pub fn of(axis: usize, rows: Vec<i32>) -> Self {
        Self {
            axis,
            map: rows.into(),
        }
    }
}
/// Test fixtures spell rows as Python does.
impl<C: RowCase> From<Vec<i32>> for RowMap<C> {
    fn from(rows: Vec<i32>) -> Self {
        Self::new(std::sync::Arc::new(rows))
    }
}
/// A rim or surrounding vertex the fill keeps always has a row on both sides.
pub const KEPT_ROW: &str = "A kept vertex has no row in the fill";
/// What the shared buffer holds for a row without a counterpart.
const ABSENT: i32 = -1;
fn stored(case: impl RowCase) -> i32 {
    case.row().map_or(ABSENT, |row| row as i32)
}
fn read<C: RowCase>(stored: i32) -> C {
    C::from_row(usize::try_from(stored).ok())
}
impl<C: RowCase> RowMap<C> {
    pub fn new(rows: std::sync::Arc<Vec<i32>>) -> Self {
        Self(rows, std::marker::PhantomData)
    }
    pub fn from_cases(cases: impl IntoIterator<Item = C>) -> Self {
        Self::new(std::sync::Arc::new(cases.into_iter().map(stored).collect()))
    }
    /// A map in which every row names itself.
    pub fn identity(count: usize) -> Self {
        Self::from_cases((0..count).map(|row| C::from_row(Some(row))))
    }
    pub fn is_empty(&self) -> bool {
        self.0.is_empty()
    }
    /// The rows that name one of `targets`.
    pub fn naming<'a>(
        &'a self,
        targets: &'a std::collections::BTreeSet<usize>,
    ) -> impl Iterator<Item = usize> + 'a {
        self.iter()
            .enumerate()
            .filter_map(|(row, case)| targets.contains(&case.row()?).then_some(row))
    }
    /// Answer `case` at `row`, copying the rows if another map shares them.
    pub fn set(&mut self, row: usize, case: C) {
        std::sync::Arc::make_mut(&mut self.0)[row] = stored(case);
    }
    /// The answer for `row`, which must exist.
    pub fn get(&self, row: usize) -> C {
        read(self.0[row])
    }
    pub fn len(&self) -> usize {
        self.0.len()
    }
    /// The answer for `row`, or `None` when the map has no such row.
    pub fn at(&self, row: usize) -> Option<C> {
        self.0.get(row).map(|&stored| read(stored))
    }
    pub fn iter(&self) -> impl Iterator<Item = C> + '_ {
        self.0.iter().map(|&stored| read(stored))
    }
    /// Whether every stored row is valid for a mesh of `targets` rows.
    pub fn names_within(&self, targets: usize) -> bool {
        Self::chunk_within(&self.0, targets)
    }
    /// Whether every one of these stored rows is valid for a mesh of `targets` rows.
    pub fn chunk_within(chunk: &[i32], targets: usize) -> bool {
        chunk
            .iter()
            .all(|&v| v == ABSENT || usize::try_from(v).is_ok_and(|v| v < targets))
    }
    /// The shared buffer, for Python and for identity checks.
    pub fn buffer(&self) -> &std::sync::Arc<Vec<i32>> {
        &self.0
    }
}
impl KeptRows {
    /// Where each row lands when only the rows `keep` marks survive, in order.
    pub fn compacted(keep: &[bool]) -> Self {
        let mut kept = 0..;
        Self::from_cases(keep.iter().map(|&on| {
            if on {
                Fate::Kept(kept.next().unwrap())
            } else {
                Fate::Removed
            }
        }))
    }
    /// The source rows the fill removed.
    pub fn removed(&self) -> impl Iterator<Item = usize> + '_ {
        self.iter()
            .enumerate()
            .filter_map(|(row, fate)| (fate == Fate::Removed).then_some(row))
    }
}
pub struct Facts {
    pub vertices: BTreeSet<usize>,
    pub edges: BTreeSet<usize>,
    pub boundary: BTreeSet<usize>,
}
/// A phase whose selection and positions were prepared for a fill; it carries its mesh.
pub type Prepared = RegionContext;
impl RegionContext {
    pub fn prepared_owned(
        &self,
        updates: &[Position],
        faces: &[i32],
        vertex_mode: bool,
        edge_mode: bool,
    ) -> Result<Prepared, Error> {
        if faces
            .iter()
            .any(|&f| f < 0 || f as usize >= self.flags.hidden.faces.len())
        {
            return Err(Error::Invalid("Invalid prepared selection faces"));
        }
        let mesh = self.mesh.updated(updates)?;
        let mut selected_faces = vec![0u8; self.flags.hidden.faces.len()];
        for &f in faces {
            selected_faces[f as usize] = u8::from(self.flags.hidden.faces[f as usize] == 0);
        }
        let mut vertices = vec![0u8; self.flags.hidden.vertices.len()];
        let mut edges = vec![0u8; self.flags.hidden.edges.len()];
        for (f, &selected) in selected_faces.iter().enumerate() {
            if selected == 0 {
                continue;
            }
            for &v in self.corners(f) {
                vertices[v as usize] = u8::from(self.flags.hidden.vertices[v as usize] == 0);
            }
            for &e in self.face_edges(f) {
                edges[e as usize] = u8::from(self.flags.hidden.edges[e as usize] == 0);
            }
        }
        if vertex_mode {
            for (e, selected) in edges.iter_mut().enumerate() {
                let [a, b] = self.ends(e);
                *selected = u8::from(
                    vertices[a] != 0 && vertices[b] != 0 && self.flags.hidden.edges[e] == 0,
                );
            }
        }
        if vertex_mode || edge_mode {
            for (f, selected) in selected_faces.iter_mut().enumerate() {
                *selected = u8::from(
                    self.flags.hidden.faces[f] == 0
                        && self.face_edges(f).iter().all(|&e| edges[e as usize] != 0),
                );
            }
        }
        let flags = RegionFlags {
            has_hidden: self.flags.has_hidden,
            hidden: self.flags.hidden.clone(),
            selected: Domains {
                vertices,
                edges,
                faces: selected_faces,
            }
            .map(std::sync::Arc::new),
        };
        let mut context = self.with_mesh(&mesh)?;
        context.flags = std::sync::Arc::new(flags);
        Ok(context)
    }

    pub fn eligibility(
        &self,
        budget: &Budget,
    ) -> Result<crate::repair_topology::RepairContext, Error> {
        budget.check()?;
        if self.repair_cache.get().is_none() {
            let value = crate::repair_topology::RepairContext::from_shared(
                &self.mesh,
                &self.flags.hidden.vertices,
                self.flags.hidden.edges.clone(),
                &self.flags.hidden.faces,
                budget.remaining(),
            )?;
            let _ = self.repair_cache.set(value);
        }
        Ok(self.repair_cache.get().unwrap().clone())
    }
    pub fn check_interior_attachments(
        &self,
        vertices: impl Iterator<Item = usize> + Clone,
        contains_face: &dyn Fn(usize) -> bool,
    ) -> Result<(), Problem> {
        let attached = self.vertices_with_external_faces(vertices.clone(), contains_face);
        if !attached.is_empty() {
            return Err(Problem::vertices(
                "Vertices inside this patch also connect to faces outside it. Removing them would tear the other surface. Show Problem Vertices selects them. Delete the attached faces, or select those faces and use Mesh > Split > Selection to detach them.",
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
    pub fn vertices_with_external_faces(
        &self,
        vertices: impl Iterator<Item = usize>,
        contains_face: &dyn Fn(usize) -> bool,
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
    pub fn vertices_with_wire_edges(&self, vertices: impl Iterator<Item = usize>) -> Vec<usize> {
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
    pub fn check_inferred_rim(
        &self,
        ring: &[usize],
        contains_face: &dyn Fn(usize) -> bool,
        point: &dyn Fn(usize) -> Point,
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
    pub fn with_mesh(&self, mesh: &MeshInput) -> Result<Self, Error> {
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
            fine_positions: if Arc::ptr_eq(&self.mesh.positions, &mesh.positions) {
                self.fine_positions.clone()
            } else {
                Arc::default()
            },
            contact_blocks: if Arc::ptr_eq(&self.mesh.positions, &mesh.positions) {
                self.contact_blocks.clone()
            } else {
                Arc::default()
            },
            contact_replacements: self.contact_replacements.clone(),
            unmoved: self.unmoved.clone(),
            fine: self.fine.clone(),
        })
    }
    pub fn shared(&self) -> Self {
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
            fine_positions: self.fine_positions.clone(),
            contact_blocks: self.contact_blocks.clone(),
            contact_replacements: self.contact_replacements.clone(),
            unmoved: self.unmoved.clone(),
            fine: self.fine.clone(),
        }
    }
    pub fn replacing_together(&self, faces: &BTreeSet<usize>) -> Self {
        let mut scoped = self.shared();
        scoped.contact_replacements = Some(Arc::new(faces.clone()));
        scoped
    }
    pub fn new(
        mesh: &MeshInput,
        flags: FlagColumns<Vec<u8>>,
        budget: &Budget,
    ) -> Result<Self, Error> {
        let counts = mesh.counts();
        let valid = |values: &Domains<Vec<u8>>| {
            values
                .as_ref()
                .combine(counts, |f, count| {
                    f.len() == count && f.iter().all(|&v| v <= 1)
                })
                .all(|&ok| ok)
        };
        if !valid(&flags.hidden) || !valid(&flags.selected) {
            return Err(Error::Invalid("Invalid region source flags"));
        }
        budget.check()?;
        let FlagColumns { hidden, selected } = flags;
        let flags = RegionFlags {
            has_hidden: !hidden.all(|values| !values.contains(&1)),
            hidden: hidden.map(std::sync::Arc::new),
            selected: selected.map(std::sync::Arc::new),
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
            unmoved: None,
            fine: None,
            fine_positions: Arc::default(),
        })
    }
    pub fn point(&self, v: usize) -> Point {
        self.mesh.point(v)
    }
    /// The same phase, knowing where its vertices were in `source` before a shape moved them.
    pub fn moved_from(mut self, source: &Self) -> Self {
        self.unmoved = Some(source.mesh.positions.clone());
        self
    }
    /// The same phase with a patch's surface described by finer triangles than its faces.
    pub fn with_fine(mut self, fine: FineSurface) -> Self {
        self.fine = Some(Arc::new(fine));
        self.row_cache = Arc::default();
        self.fine_positions = Arc::default();
        self
    }
    /// The same phase, with its last `covers` faces standing in for holes. Their surface
    /// continues the faces around them.
    pub fn with_covers(self, covers: usize) -> Self {
        let lids = crate::hole_lids::lids(&self.mesh, covers);
        if lids.triangles.is_empty() {
            return self;
        }
        let fine = FineSurface::new(&self.mesh, &lids.triangles, &lids.added);
        self.with_fine(fine)
    }
    /// The surface `faces` describe. A fill reads its patch's shape here, not from the faces.
    pub fn surface(&self, faces: impl IntoIterator<Item = usize>) -> SurfaceMesh {
        let Some(fine) = &self.fine else {
            return SurfaceMesh {
                mesh: self.mesh.clone(),
                faces: faces.into_iter().collect(),
            };
        };
        let positions = self.fine_positions.get_or_init(|| {
            Arc::new([self.mesh.positions.as_slice(), fine.added.as_slice()].concat())
        });
        SurfaceMesh {
            mesh: MeshInput {
                positions: positions.clone(),
                topology: fine.topology.clone(),
            },
            faces: faces
                .into_iter()
                .flat_map(|f| fine.rows[f]..fine.rows[f + 1])
                .collect(),
        }
    }
    /// Which vertices and faces of the mesh `surface` returns are hidden.
    pub fn surface_hidden(&self) -> crate::domains::Domains<Vec<u8>> {
        let hidden = &self.flags.hidden;
        let mut vertices = hidden.vertices.as_ref().clone();
        let faces = match &self.fine {
            None => hidden.faces.as_ref().clone(),
            Some(fine) => {
                vertices.resize(vertices.len() + fine.added.len() / 3, 0);
                hidden
                    .faces
                    .iter()
                    .zip(fine.rows.windows(2))
                    .flat_map(|(&flag, rows)| std::iter::repeat_n(flag, rows[1] - rows[0]))
                    .collect()
            }
        };
        crate::domains::Domains {
            vertices,
            edges: Vec::new(),
            faces,
        }
    }
    pub fn prepare(&self, budget: &Budget) -> Result<(), Error> {
        budget.check()?;
        self.mesh.prepare_neighborhood(&|| budget.check())?;
        self.mesh.topology.prepare_edge_faces(&|| budget.check())
    }
    pub fn corners(&self, f: usize) -> &[i32] {
        self.mesh.topology.face_vertices(f)
    }

    pub fn require_visible(
        &self,
        vertices: impl IntoIterator<Item = usize>,
        budget: &Budget,
    ) -> Result<(), Problem> {
        if !self.flags.has_hidden {
            return Ok(());
        }
        self.prepare(budget)?;
        let mut contacts = BTreeSet::new();
        for v in vertices {
            budget.check()?;
            if self.flags.hidden.vertices[v] != 0
                || self
                    .mesh
                    .vertex_edge_rows(v)
                    .iter()
                    .any(|&e| self.flags.hidden.edges[e as usize] != 0)
                || self
                    .mesh
                    .vertex_face_rows(v)
                    .iter()
                    .any(|&f| self.flags.hidden.faces[f as usize] != 0)
            {
                contacts.insert(v);
            }
        }
        if contacts.is_empty() {
            Ok(())
        } else {
            Err(self.hidden_contact(contacts))
        }
    }
    /// The refusal of a move or replacement at `contacts`, naming those the user can see.
    pub fn hidden_contact(&self, contacts: impl IntoIterator<Item = usize>) -> Problem {
        let mut visible: Vec<_> = contacts
            .into_iter()
            .filter(|&v| self.flags.hidden.vertices[v] == 0)
            .collect();
        visible.sort_unstable();
        if visible.is_empty() {
            Problem::message(HIDDEN_CONTACT)
        } else {
            Problem::vertices(HIDDEN_CONTACT, visible)
        }
    }
    /// The vertices of every patch but the largest; the lowest first face breaks a tie.
    pub fn smaller_patches(&self, patches: &[BTreeSet<usize>]) -> Vec<usize> {
        let largest = largest_patch(patches);
        self.corners_of(
            patches
                .iter()
                .enumerate()
                .filter(|&(i, _)| Some(i) != largest)
                .flat_map(|(_, faces)| faces.iter().copied()),
        )
    }
    /// The distinct vertices of `faces`, in row order.
    pub fn corners_of(&self, faces: impl Iterator<Item = usize>) -> Vec<usize> {
        faces
            .flat_map(|f| self.corners(f))
            .map(|&v| v as usize)
            .collect::<BTreeSet<_>>()
            .into_iter()
            .collect()
    }
    pub fn face_edges(&self, f: usize) -> &[i32] {
        self.mesh.topology.face_edges(f)
    }
    pub fn ends(&self, e: usize) -> [usize; 2] {
        self.mesh.topology.ends(e)
    }

    /// Diagnostics can select a face only when every corner still has a source row.
    pub fn source_face_corners(&self, face: usize) -> Vec<usize> {
        self.corners(face)
            .iter()
            .map(|&row| {
                let row = row as usize;
                match &self.origin {
                    Some(origin) => origin.originals.get(row).source(),
                    None => Some(row),
                }
            })
            .collect::<Option<Vec<_>>>()
            .unwrap_or_default()
    }
    pub fn linked(&self, e: usize) -> &[i32] {
        self.mesh.topology.edge_faces().at(e)
    }
    /// The area a fill of `faces` covers, and the reference face area of the first two visible
    /// rings of faces around them (`density_policy.reference`). With nothing around them, the
    /// edges of their border `rims` give the size. A `flat` fill covers the area inside its rims.
    pub fn surrounding_density(
        &self,
        faces: BTreeSet<usize>,
        rims: &[&[usize]],
        flat: bool,
        budget: &Budget,
    ) -> Result<Option<SurroundingDensity>, Error> {
        self.mesh.topology.prepare_edge_faces(&|| budget.check())?;
        let area = |f| {
            f64::from(crate::mesh_input::displayed_area_by(self.corners(f), |v| {
                self.point(v)
            }))
        };
        let mut source = 0.;
        let surface = self.surface(faces.iter().copied());
        for &f in &surface.faces {
            budget.check()?;
            source += f64::from(crate::mesh_input::displayed_area_by(
                surface.corners(f),
                |v| surface.mesh.point(v),
            ));
        }
        if flat {
            let inside: f64 = rims.iter().map(|rim| self.enclosed_area(rim)).sum();
            if inside > 0. {
                source = inside;
            }
        }
        let mut seen = faces.clone();
        let mut frontier = faces;
        let (mut total, mut weight) = (0., 0.);
        for ring_weight in [2., 1.] {
            let mut next = BTreeSet::new();
            for f in frontier {
                budget.check()?;
                for &edge in self.face_edges(f) {
                    if self.flags.hidden.edges[edge as usize] != 0 {
                        continue;
                    }
                    for &neighbor in self.linked(edge as usize) {
                        let neighbor = neighbor as usize;
                        if self.flags.hidden.faces[neighbor] == 0 && seen.insert(neighbor) {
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
        if weight == 0. {
            for rim in rims {
                for (&a, &b) in rim.iter().zip(rim.iter().cycle().skip(1)) {
                    let [a, b] = [a, b].map(|v| self.point(v).map(f64::from));
                    let square = (0..3).map(|k| (b[k] - a[k]) * (b[k] - a[k])).sum::<f64>();
                    if square > 0. {
                        total += square.sqrt() * square.ln();
                        weight += square.sqrt();
                    }
                }
            }
        }
        Ok(
            (source > 0. && source.is_finite() && weight > 0.).then(|| SurroundingDensity {
                area: source,
                reference: (total / weight).exp(),
            }),
        )
    }
    /// The area of the flat patch inside `rim`, seen along its normal.
    fn enclosed_area(&self, rim: &[usize]) -> f64 {
        let origin = self.point(rim[0]).map(f64::from);
        let corner = |v: usize| {
            let p = self.point(v).map(f64::from);
            [p[0] - origin[0], p[1] - origin[1], p[2] - origin[2]]
        };
        let mut normal = [0f64; 3];
        for (&a, &b) in rim.iter().zip(rim.iter().cycle().skip(1)) {
            let (a, b) = (corner(a), corner(b));
            normal[0] += a[1] * b[2] - a[2] * b[1];
            normal[1] += a[2] * b[0] - a[0] * b[2];
            normal[2] += a[0] * b[1] - a[1] * b[0];
        }
        0.5 * (normal[0] * normal[0] + normal[1] * normal[1] + normal[2] * normal[2]).sqrt()
    }
    pub fn facts(&self, faces: &BTreeSet<usize>, budget: &Budget) -> Result<Facts, Problem> {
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
    pub fn components(
        &self,
        faces: &BTreeSet<usize>,
        budget: &Budget,
    ) -> Result<Vec<BTreeSet<usize>>, Problem> {
        Ok(groups(faces.clone(), budget, |f, reach| {
            for &e in self.face_edges(f) {
                for &other in self.linked(e as usize) {
                    reach(other as usize);
                }
            }
        })?)
    }
    pub fn ring_edges(&self, ring: &[usize], edges: &BTreeSet<usize>) -> BTreeSet<usize> {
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
    /// Whether most of `faces` along `ring` run in its direction. One inconsistent normal
    /// must not turn a whole border.
    pub fn winds_with(&self, ring: &[usize], faces: &BTreeSet<usize>) -> bool {
        settled(
            ring.iter()
                .zip(ring.iter().cycle().skip(1))
                .flat_map(|(&a, &b)| {
                    self.mesh
                        .vertex_edge_rows(a)
                        .iter()
                        .map(|&e| e as usize)
                        .filter(move |&e| self.ends(e).contains(&b))
                        .flat_map(|e| self.linked(e))
                        .map(|&f| f as usize)
                        .filter(|f| faces.contains(f))
                        .map(move |f| self.runs_along(f, a, b))
                }),
        )
    }
    /// Record the fill this composed phase created, with `moves` applied, as a candidate.
    pub fn record_placement(
        &self,
        journal: &crate::candidate_audit::Journal,
        moves: &[Position],
        stage: &'static str,
        score: crate::candidate_audit::Score,
        labels: &[i32],
        parents: impl IntoIterator<Item = crate::candidate_audit::Link>,
    ) -> crate::candidate_audit::Link {
        let origin = self
            .origin
            .as_ref()
            .expect("A composed fill has face correspondence");
        let geometry = self.fill_geometry(moves, &mut origin.created.iter().flatten().copied());
        let faces = &geometry.faces;
        let repeated;
        let labels: &[i32] = if labels.len() == faces.len() {
            labels
        } else if !labels.is_empty() && origin.created.iter().all(|c| c.len() == labels.len()) {
            repeated = labels.repeat(origin.created.len());
            &repeated
        } else {
            &[]
        };
        journal.record(stage, geometry, labels, score, parents)
    }

    /// The `created` faces as a fill, its points numbered in first use, with `moves`
    /// applied.
    pub fn fill_geometry(
        &self,
        moves: &[Position],
        created: &mut dyn Iterator<Item = i32>,
    ) -> Arc<crate::fill::Input> {
        let mut ids = HashMap::new();
        let mut points = Vec::new();
        let moved: HashMap<_, _> = moves.iter().copied().collect();
        let faces = created
            .map(|f| {
                self.corners(f as usize)
                    .iter()
                    .map(|&v| {
                        let v = v as usize;
                        *ids.entry(v).or_insert_with(|| {
                            points.push(moved.get(&v).copied().unwrap_or_else(|| self.point(v)));
                            points.len() - 1
                        })
                    })
                    .collect()
            })
            .collect();
        Arc::new(crate::fill::Input {
            boundary: 0,
            points,
            faces,
        })
    }

    /// Whether the face cycle goes from `a` straight to `b`.
    pub fn runs_along(&self, face: usize, a: usize, b: usize) -> bool {
        let corners = self.corners(face);
        corners
            .iter()
            .zip(corners.iter().cycle().skip(1))
            .any(|(&x, &y)| x as usize == a && y as usize == b)
    }
}

/// The connected groups of `pending`, the lowest first. `near` passes on everything next to a
/// member; what is not pending is ignored.
pub fn groups(
    mut pending: BTreeSet<usize>,
    budget: &Budget,
    near: impl Fn(usize, &mut dyn FnMut(usize)),
) -> Result<Vec<BTreeSet<usize>>, Error> {
    let mut result = Vec::new();
    while let Some(seed) = pending.pop_first() {
        let mut reached = BTreeSet::from([seed]);
        let mut stack = vec![seed];
        while let Some(member) = stack.pop() {
            budget.check()?;
            near(member, &mut |other| {
                if pending.remove(&other) {
                    reached.insert(other);
                    stack.push(other);
                }
            });
        }
        result.push(reached);
    }
    Ok(result)
}

/// The direction most votes agree on. The first vote breaks a tie; no votes keep it as is.
pub fn settled(votes: impl Iterator<Item = bool>) -> bool {
    let (mut first, mut balance) = (None, 0i64);
    for vote in votes {
        first.get_or_insert(vote);
        balance += if vote { 1 } else { -1 };
    }
    balance > 0 || balance == 0 && first.unwrap_or(true)
}

/// A failed orbit projection as the refusal Python raises.
pub fn projection(failure: crate::orbits::Failure) -> Fault {
    let mut fault = Fault::solve("Retained TopoCircle reflection failed");
    fault.details().projection_failure = Some(failure);
    fault
}
