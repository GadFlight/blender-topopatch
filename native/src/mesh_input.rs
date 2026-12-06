//! Owned bulk input and lazy graph incidence; no Blender objects survive upload.
use crate::errors::Error;
use pyo3::buffer::{Element, PyBuffer};
use pyo3::exceptions::{PyBufferError, PyValueError};
use pyo3::ffi;
use pyo3::prelude::*;
use pyo3::types::PyBytes;
use std::ffi::c_int;
use std::sync::{Arc, OnceLock};

pub(crate) fn read<T: Element>(
    py: Python<'_>,
    buffer: PyBuffer<T>,
    width: usize,
) -> PyResult<Vec<T>> {
    let shape = buffer.shape();
    if !buffer.is_c_contiguous()
        || (width == 1 && shape.len() != 1)
        || (width > 1 && (shape.len() != 2 || shape[1] != width))
    {
        return Err(PyValueError::new_err("Unexpected buffer shape or strides"));
    }
    buffer.to_vec(py)
}

#[pyclass(frozen)]
pub struct MeshInput {
    pub(crate) positions: Arc<Vec<f32>>,
    pub(crate) topology: Arc<Topology>,
}

pub(crate) struct Topology {
    vertices: usize,
    pub(crate) edges: Vec<i32>,
    pub(crate) offsets: Vec<i32>,
    pub(crate) corners: Vec<i32>,
    pub(crate) corner_edges: Vec<i32>,
    vertex_edges: OnceLock<Incidence>,
    vertex_faces: OnceLock<Incidence>,
    edge_faces: OnceLock<Incidence>,
}

pub(crate) struct Incidence {
    offsets: Arc<Vec<i32>>,
    edges: Arc<Vec<i32>>,
}

/// An immutable allocation shared by Rust topology and Python array views.
#[pyclass(frozen)]
pub(crate) struct IndexBuffer {
    values: IndexValues,
}
enum IndexValues {
    Owned(Arc<Vec<i32>>),
    Correspondence(crate::source_constraints::Maps, usize),
}

impl IndexBuffer {
    pub(crate) fn owned(values: Vec<i32>) -> Self {
        Self::shared(Arc::new(values))
    }
    pub(crate) fn shared(values: Arc<Vec<i32>>) -> Self {
        Self {
            values: IndexValues::Owned(values),
        }
    }
    pub(crate) fn correspondence(values: crate::source_constraints::Maps, column: usize) -> Self {
        Self {
            values: IndexValues::Correspondence(values, column),
        }
    }
    fn slice(&self) -> &[i32] {
        match &self.values {
            IndexValues::Owned(values) => values,
            IndexValues::Correspondence(values, column) => &values[*column].1,
        }
    }
}

pub(crate) type Composition = (
    MeshInput,
    Vec<MeshBuffer>,
    Vec<MeshBuffer>,
    Vec<IndexBuffer>,
    Vec<Vec<i32>>,
    Vec<Vec<i32>>,
    crate::region_context::RegionContext,
);

pub(crate) fn composed_context(
    result: crate::splice::Composed,
) -> Result<crate::region_context::RegionContext, Error> {
    let mut flags: Vec<_> = result.flags.into_iter().map(Some).collect();
    let mut context = crate::region_context::RegionContext::new(
        &result.mesh,
        [0, 2, 4, 1, 3, 5]
            .into_iter()
            .map(|i| flags[i].take().unwrap())
            .collect(),
        &crate::budget::Budget::start(None),
    )?;
    let maps: Vec<_> = result.maps.into_iter().map(Arc::new).collect();
    context.origin = Some(crate::region_context::Origin {
        source: result.source,
        faces: maps[2].clone(),
        originals: maps[0].clone(),
        vertices: maps[1].clone(),
        created: Arc::new(result.faces),
        created_vertices: Arc::new(result.vertices),
        rings: Arc::new(result.rings),
    });
    Ok(context)
}
pub(crate) fn shared_composition(
    context: &crate::region_context::RegionContext,
) -> PyResult<Composition> {
    let origin = context
        .origin
        .as_ref()
        .ok_or(Error::Invalid("Composed phase lost its source maps"))?;
    let mesh = MeshInput {
        positions: context.mesh.positions.clone(),
        topology: context.mesh.topology.clone(),
    };
    let buffers = mesh.shared_buffers();
    let flags = context
        .flags
        .mesh_columns()
        .into_iter()
        .map(|values| MeshBuffer::flags(values.clone()))
        .collect();
    let maps = [
        origin.originals.clone(),
        origin.vertices.clone(),
        origin.faces.clone(),
    ]
    .into_iter()
    .map(IndexBuffer::shared)
    .collect();
    Ok((
        mesh,
        buffers,
        flags,
        maps,
        origin.created_vertices.as_ref().clone(),
        origin.created.as_ref().clone(),
        context.shared(),
    ))
}
pub(crate) fn composition(result: crate::splice::Composed) -> PyResult<Composition> {
    shared_composition(&composed_context(result)?)
}

enum MeshStorage {
    Positions(Arc<Vec<f32>>),
    Topology(Arc<Topology>, usize),
    Flags(Arc<Vec<u8>>),
}

/// A read-only view retains the completed phase, without copying its arrays for Python.
#[pyclass(frozen)]
pub(crate) struct MeshBuffer {
    owner: MeshStorage,
}
impl MeshBuffer {
    pub(crate) fn positions(values: Arc<Vec<f32>>) -> Self {
        Self {
            owner: MeshStorage::Positions(values),
        }
    }
    pub(crate) fn flags(values: Arc<Vec<u8>>) -> Self {
        Self {
            owner: MeshStorage::Flags(values),
        }
    }
}

#[pymethods]
impl MeshBuffer {
    unsafe fn __getbuffer__(
        slf: Bound<'_, Self>,
        view: *mut ffi::Py_buffer,
        flags: c_int,
    ) -> PyResult<()> {
        if view.is_null() {
            return Err(PyBufferError::new_err("Buffer view is null"));
        }
        let (pointer, count, width) = match &slf.get().owner {
            MeshStorage::Positions(values) => (values.as_ptr().cast::<u8>(), values.len(), 4),
            MeshStorage::Flags(values) => (values.as_ptr(), values.len(), 1),
            MeshStorage::Topology(owner, table) => {
                let values = match table {
                    0 => &owner.edges,
                    1 => &owner.offsets,
                    2 => &owner.corners,
                    _ => &owner.corner_edges,
                };
                (values.as_ptr().cast::<u8>(), values.len(), 4)
            }
        };
        let length = count
            .checked_mul(width)
            .and_then(|n| isize::try_from(n).ok())
            .ok_or_else(|| PyBufferError::new_err("Mesh buffer exceeds addressable memory"))?;
        // SAFETY: each Arc owns immutable storage that cannot reallocate. FillInfo
        // retains this Python owner until release and marks the view read-only.
        let result = unsafe {
            ffi::PyBuffer_FillInfo(
                view,
                slf.as_ptr(),
                pointer.cast_mut().cast(),
                length,
                1,
                flags,
            )
        };
        if result < 0 {
            Err(PyErr::fetch(slf.py()))
        } else {
            Ok(())
        }
    }
}

impl MeshInput {
    pub(crate) fn updated(&self, updates: &[(usize, crate::Point)]) -> Result<Self, Error> {
        if updates
            .iter()
            .any(|(v, p)| *v >= self.positions.len() / 3 || p.iter().any(|x| !x.is_finite()))
        {
            return Err(Error::Invalid("Invalid sparse coordinate update"));
        }
        let mut changed = None;
        for &(v, p) in updates {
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
    pub(crate) fn shared_buffers(&self) -> Vec<MeshBuffer> {
        std::iter::once(MeshBuffer {
            owner: MeshStorage::Positions(self.positions.clone()),
        })
        .chain((0..4).map(|i| MeshBuffer {
            owner: MeshStorage::Topology(self.topology.clone(), i),
        }))
        .collect()
    }
}
#[pymethods]
impl IndexBuffer {
    unsafe fn __getbuffer__(
        slf: Bound<'_, Self>,
        view: *mut ffi::Py_buffer,
        flags: c_int,
    ) -> PyResult<()> {
        if view.is_null() {
            return Err(PyBufferError::new_err("Buffer view is null"));
        }
        let values = slf.get().slice();
        let length = isize::try_from(std::mem::size_of_val(values))
            .map_err(|_| PyBufferError::new_err("Index buffer exceeds addressable memory"))?;
        // SAFETY: the immutable Vec never reallocates. FillInfo retains slf until buffer
        // release, so its Arc keeps this allocation alive even after MeshInput is dropped.
        // Expose raw bytes (format "B"); NumPy reinterprets them as native-endian i32.
        let result = unsafe {
            ffi::PyBuffer_FillInfo(
                view,
                slf.as_ptr(),
                values.as_ptr().cast_mut().cast(),
                length,
                1,
                flags,
            )
        };
        if result < 0 {
            Err(PyErr::fetch(slf.py()))
        } else {
            Ok(())
        }
    }
}

impl Incidence {
    fn build(vertices: usize, edges: &[i32]) -> Self {
        Self::from_rows(vertices, edges, (0..edges.len()).map(|i| i / 2))
    }

    /// For tables `Topology::validate` has bounded to i32 sizes; without a deadline nothing
    /// else can fail.
    pub(crate) fn from_rows(
        vertices: usize,
        owners: &[i32],
        rows: impl Iterator<Item = usize>,
    ) -> Self {
        Self::try_from_rows(vertices, owners, rows, &|| Ok(()))
            .expect("validated topology fits i32 incidence and has no deadline")
    }

    pub(crate) fn try_from_rows(
        vertices: usize,
        owners: &[i32],
        rows: impl Iterator<Item = usize>,
        check: &impl Fn() -> Result<(), Error>,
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

    pub(crate) fn at(&self, row: usize) -> &[i32] {
        &self.edges[self.offsets[row] as usize..self.offsets[row + 1] as usize]
    }

    fn buffers(&self) -> (IndexBuffer, IndexBuffer) {
        (
            IndexBuffer::shared(Arc::clone(&self.offsets)),
            IndexBuffer::shared(Arc::clone(&self.edges)),
        )
    }
}

/// Packed polygon rows: offsets start at 0, end at the corner count, every polygon has at
/// least three corners, and every corner indexes one of `vertices` rows.
pub(crate) fn valid_polygons(offsets: &[i32], corners: &[i32], vertices: usize) -> bool {
    offsets.first() == Some(&0)
        && offsets.last().copied().map(i64::from) == Some(corners.len() as i64)
        && offsets
            .windows(2)
            .all(|pair| pair[0] >= 0 && i64::from(pair[1]) - i64::from(pair[0]) >= 3)
        && corners.iter().all(|&v| v >= 0 && (v as usize) < vertices)
}

/// Blender's displayed polygon area: half the float32 Newell normal's length.
/// `corners` index vertex rows of `positions` and form one polygon in winding order.
pub(crate) fn displayed_area(positions: &[f32], corners: &[i32]) -> f32 {
    displayed_area_by(corners, |row| {
        let start = row * 3;
        [positions[start], positions[start + 1], positions[start + 2]]
    })
}

pub(crate) fn displayed_area_by(corners: &[i32], point: impl Fn(usize) -> crate::Point) -> f32 {
    newell_area(corners.iter().map(|&row| point(row as usize)))
}

/// Half the float32 Newell normal's length for a polygon given by its corner points.
pub(crate) fn newell_area(mut points: impl Iterator<Item = crate::Point>) -> f32 {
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
    pub(crate) fn from_owned(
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
    pub(crate) fn from_composed(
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
#[pymethods]
impl MeshInput {
    fn local_mirror_pairs(
        &self,
        py: Python<'_>,
        mapping: PyBuffer<i32>,
        candidates: Vec<usize>,
        seconds: Option<f64>,
    ) -> PyResult<Vec<usize>> {
        let mapping = read(py, mapping, 1)?;
        let n = self.topology.vertices;
        if mapping.len() != n
            || candidates
                .iter()
                .any(|&v| v >= n || mapping[v] < 0 || mapping[v] as usize >= n)
        {
            return Err(Error::Invalid("Invalid local mirror candidates").into());
        }
        let budget = crate::budget::Budget::checked(seconds)?;
        py.detach(|| -> Result<_, Error> {
            self.prepare_neighborhood(&|| budget.check())?;
            let star = |v: usize, reflect: bool| {
                let mapped = |i: i32| if reflect { mapping[i as usize] } else { i };
                let mut rows = Vec::new();
                for &e in self.vertex_edge_rows(v) {
                    let ends = &self.topology.edges[2 * e as usize..][..2];
                    rows.push(vec![mapped(if ends[0] == v as i32 {
                        ends[1]
                    } else {
                        ends[0]
                    })]);
                }
                for &f in self.vertex_face_rows(v) {
                    let face = self.topology.face_vertices(f as usize);
                    let k = face.iter().position(|&i| i == v as i32).unwrap();
                    rows.push(
                        (0..face.len())
                            .map(|i| {
                                mapped(
                                    face[(k + if reflect { face.len() - i } else { i })
                                        % face.len()],
                                )
                            })
                            .collect(),
                    );
                }
                rows.sort_unstable();
                rows
            };
            let mut matches = Vec::new();
            for v in candidates {
                budget.check()?;
                let other = mapping[v] as usize;
                if mapping[other] == v as i32 && star(v, true) == star(other, false) {
                    matches.push(v);
                }
            }
            Ok(matches)
        })
        .map_err(Into::into)
    }

    fn region_context(
        &self,
        py: Python<'_>,
        flags: Vec<PyBuffer<u8>>,
        seconds: Option<f64>,
    ) -> PyResult<crate::region_context::RegionContext> {
        if !crate::budget::valid_seconds(seconds) {
            return Err(Error::Invalid("Invalid region capture budget").into());
        }
        let flags = flags
            .into_iter()
            .map(|f| read(py, f, 1))
            .collect::<PyResult<Vec<_>>>()?;
        py.detach(|| {
            crate::region_context::RegionContext::new(
                self,
                flags,
                &crate::budget::Budget::start(seconds),
            )
        })
        .map_err(Into::into)
    }
    #[allow(clippy::too_many_arguments)]
    fn relax_outward(
        &self,
        py: Python<'_>,
        context: &crate::repair_topology::RepairContext,
        ring: Vec<usize>,
        interior: std::collections::HashSet<usize>,
        layers: usize,
        move_boundary: bool,
        maps: &Bound<'_, PyAny>,
        seconds: Option<f64>,
    ) -> PyResult<Vec<(usize, crate::Point)>> {
        if !crate::budget::valid_seconds(seconds) {
            return Err(Error::Invalid("Invalid outward relaxation budget").into());
        }
        let maps = crate::source_constraints::read_maps(
            py,
            maps,
            &self.topology,
            self.positions.len() / 3,
            &crate::budget::Budget::start(seconds),
        )?;
        py.detach(|| {
            crate::local_relaxation::outward::plan(
                self,
                context,
                &ring,
                &interior,
                layers,
                move_boundary,
                maps,
                seconds,
            )
        })
    }
    fn local_relaxation(
        &self,
        py: Python<'_>,
        moving: Vec<usize>,
        extras: Vec<usize>,
        neighbors: Option<std::collections::HashMap<usize, Vec<usize>>>,
        seconds: Option<f64>,
    ) -> PyResult<crate::local_relaxation::LocalRelaxation> {
        if !crate::budget::valid_seconds(seconds) {
            return Err(Error::Invalid("Invalid source relaxation capture budget").into());
        }
        py.detach(|| {
            crate::local_relaxation::LocalRelaxation::from_source(
                self,
                moving,
                extras,
                neighbors,
                &crate::budget::Budget::start(seconds),
            )
        })
        .map_err(Into::into)
    }

    #[new]
    fn new(
        py: Python<'_>,
        positions: PyBuffer<f32>,
        edges: PyBuffer<i32>,
        offsets: PyBuffer<i32>,
        corners: PyBuffer<i32>,
        corner_edges: PyBuffer<i32>,
    ) -> PyResult<Self> {
        Self::from_owned(
            read(py, positions, 3)?,
            read(py, edges, 2)?,
            read(py, offsets, 1)?,
            read(py, corners, 1)?,
            read(py, corner_edges, 1)?,
        )
        .map_err(Into::into)
    }

    /// New coordinates share immutable topology and its already constructed incidence.
    fn with_updates(
        &self,
        py: Python<'_>,
        updates: Vec<(usize, crate::Point)>,
    ) -> PyResult<(Self, MeshBuffer)> {
        let mesh = py.detach(|| self.updated(&updates))?;
        let buffer = MeshBuffer {
            owner: MeshStorage::Positions(mesh.positions.clone()),
        };
        Ok((mesh, buffer))
    }

    /// New coordinates share immutable topology and its already constructed incidence.
    fn with_positions(&self, py: Python<'_>, positions: PyBuffer<f32>) -> PyResult<Self> {
        let positions = read(py, positions, 3)?;
        if positions.len() != self.positions.len() {
            return Err(PyValueError::new_err("Position count changed topology"));
        }
        Ok(Self {
            positions: Arc::new(positions),
            topology: Arc::clone(&self.topology),
        })
    }

    /// Adaptive graph assembly shares this capture and its lazy incidence tables.
    fn adaptive_context(
        &self,
        py: Python<'_>,
        ring: Vec<usize>,
        hidden: PyBuffer<u8>,
        seconds: Option<f64>,
    ) -> PyResult<crate::graph_context::GraphContext> {
        let hidden = read(py, hidden, 1)?;
        py.detach(|| {
            crate::neighborhood::build(self, &ring, &hidden, seconds)
                .map(crate::graph_context::GraphContext::captured)
                .map_err(Into::into)
        })
    }

    /// Both vertex tables share the caches used by adaptive graph acquisition.
    fn incident_vertex_buffers(&self, py: Python<'_>) -> PyResult<Vec<IndexBuffer>> {
        py.detach(|| {
            self.prepare_neighborhood(&|| Ok(()))?;
            let source = &self.topology;
            let (edge_offsets, edges) = source.vertex_edges.get().unwrap().buffers();
            let (face_offsets, faces) = source.vertex_faces.get().unwrap().buffers();
            Ok(vec![edge_offsets, edges, face_offsets, faces])
        })
    }

    #[allow(clippy::too_many_arguments)]
    fn surface_projector(
        &self,
        py: Python<'_>,
        hidden_vertices: PyBuffer<u8>,
        hidden_faces: PyBuffer<u8>,
        region: Vec<usize>,
        boundary: Vec<crate::Point>,
        normal: crate::Point,
        factor: f64,
        local_only: bool,
        seconds: Option<f64>,
    ) -> PyResult<crate::surface_projector::SurfaceProjector> {
        let (hv, hf) = (read(py, hidden_vertices, 1)?, read(py, hidden_faces, 1)?);
        py.detach(|| {
            crate::surface_projector::SurfaceProjector::from_mesh(
                self, hv, hf, region, boundary, normal, factor, local_only, seconds,
            )
        })
        .map_err(Into::into)
    }

    #[allow(clippy::too_many_arguments)]
    fn inner_targets(
        &self,
        py: Python<'_>,
        faces: Vec<usize>,
        ring: Vec<usize>,
        fixed: Vec<(usize, crate::Point)>,
        hidden_vertices: PyBuffer<u8>,
        hidden_edges: PyBuffer<u8>,
        hidden_faces: PyBuffer<u8>,
        seconds: Option<f64>,
    ) -> PyResult<(Vec<(usize, crate::Point)>, usize)> {
        let (vertices, edges, faces_hidden) = (
            read(py, hidden_vertices, 1)?,
            read(py, hidden_edges, 1)?,
            read(py, hidden_faces, 1)?,
        );
        let flags = crate::inner::Flags {
            vertices: &vertices,
            edges: &edges,
            faces: &faces_hidden,
        };
        crate::inner::targets(self, py, flags, faces, ring, fixed, true, seconds, None)
    }

    /// Ordinary source correspondence over retained topology and positions.
    #[allow(clippy::too_many_arguments)]
    #[pyo3(signature=(ring, faces, normal, masks, moved, seconds, concave_chart=true))]
    fn surface_coordinates(
        &self,
        py: Python<'_>,
        ring: Vec<usize>,
        faces: Vec<usize>,
        normal: crate::Point,
        masks: Vec<u8>,
        moved: std::collections::HashMap<usize, crate::Point>,
        seconds: Option<f64>,
        concave_chart: bool,
    ) -> PyResult<Option<crate::surface_coordinates::Chart>> {
        py.detach(|| {
            crate::surface_coordinates::prepare(
                self,
                &ring,
                &faces,
                normal,
                &masks,
                &moved,
                concave_chart,
                seconds,
            )
        })
        .map_err(Into::into)
    }

    /// Whole-face alternatives over retained topology; no vertex coordinates cross this call.
    fn boundary_variants(
        &self,
        py: Python<'_>,
        faces: Vec<usize>,
        hidden: PyBuffer<u8>,
        seconds: Option<f64>,
    ) -> PyResult<Vec<Vec<usize>>> {
        let hidden = read(py, hidden, 1)?;
        if !crate::budget::valid_seconds(seconds) {
            return Err(Error::Invalid("Invalid boundary recovery budget").into());
        }
        let budget = crate::budget::Budget::start(seconds);
        py.detach(|| {
            crate::border_recovery::variants(&self.topology, &faces, &hidden, &budget)
                .map(|rows| rows.into_iter().collect())
                .map_err(Into::into)
        })
    }

    fn border_recoveries(
        &self,
        py: Python<'_>,
        faces: Vec<usize>,
        hidden: PyBuffer<u8>,
        seconds: Option<f64>,
        singles_first: bool,
        original: bool,
    ) -> PyResult<crate::border_recovery::BorderRecoveries> {
        let hidden = read(py, hidden, 1)?;
        py.detach(|| {
            crate::border_recovery::BorderRecoveries::new(
                &self.topology,
                faces,
                &hidden,
                seconds,
                singles_first,
                original,
            )
            .map_err(Into::into)
        })
    }

    /// Face traversal needs only edge-to-face rows, not full vertex neighborhoods.
    fn incident_face_buffers(&self, py: Python<'_>) -> (IndexBuffer, IndexBuffer) {
        py.detach(|| {
            let source = &self.topology;
            source.edge_faces().buffers()
        })
    }

    /// One connected face fan, no wire or overfull edges; boundary fans are allowed.
    fn manifold_flags<'py>(&self, py: Python<'py>) -> Bound<'py, PyBytes> {
        let flags = py.detach(|| self.topology.manifold_flags());
        PyBytes::new(py, &flags)
    }

    /// Displayed polygon area and independently triangulated surface area/centroid.
    fn measure_surface(
        &self,
        py: Python<'_>,
        mut faces: Vec<usize>,
        seconds: Option<f64>,
    ) -> PyResult<(f64, f64, (f64, f64, f64))> {
        if faces.is_empty()
            || faces.iter().any(|&f| f >= self.topology.offsets.len() - 1)
            || !crate::budget::valid_seconds(seconds)
        {
            return Err(PyValueError::new_err("Invalid surface measurement rows"));
        }
        faces.sort_unstable();
        faces.dedup();
        py.detach(|| {
            let budget = crate::budget::Budget::start(seconds);
            budget.check()?;
            crate::mesh_measure::surface(self, &faces, &budget)
        })
        .map_err(Into::into)
    }

    fn circle_patch(
        &self,
        py: Python<'_>,
        ring: Vec<usize>,
        faces: Vec<usize>,
        seconds: Option<f64>,
    ) -> PyResult<crate::circle_patch::CirclePatch> {
        if !crate::budget::valid_seconds(seconds) {
            return Err(PyValueError::new_err("Invalid Exact Circle budget"));
        }
        py.detach(|| {
            crate::circle_patch::prepare(self, ring, faces, &crate::budget::Budget::start(seconds))
        })
        .map_err(Into::into)
    }
}

impl Topology {
    /// The two vertices of edge `e`.
    pub(crate) fn ends(&self, e: usize) -> [usize; 2] {
        [self.edges[2 * e] as usize, self.edges[2 * e + 1] as usize]
    }
    /// Last source edge joining the pair, including duplicate or self edges.
    pub(crate) fn edge_between(&self, a: usize, b: usize) -> Option<usize> {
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
    pub(crate) fn face_range(&self, face: usize) -> std::ops::Range<usize> {
        self.offsets[face] as usize..self.offsets[face + 1] as usize
    }
    pub(crate) fn face_vertices(&self, face: usize) -> &[i32] {
        &self.corners[self.face_range(face)]
    }
    pub(crate) fn face_edges(&self, face: usize) -> &[i32] {
        &self.corner_edges[self.face_range(face)]
    }

    pub(crate) fn prepare_edge_faces(
        &self,
        check: &impl Fn() -> Result<(), Error>,
    ) -> Result<(), Error> {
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
    pub(crate) fn edge_faces(&self) -> &Incidence {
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
    fn manifold_flags(&self) -> Vec<u8> {
        // Each edge endpoint is a node. Face corners join the two incident nodes;
        // disconnected fans at a shared vertex consequently retain distinct roots.
        fn root(parent: &mut [usize], mut node: usize) -> usize {
            while parent[node] != node {
                parent[node] = parent[parent[node]];
                node = parent[node];
            }
            node
        }
        let mut parent: Vec<usize> = (0..self.edges.len()).collect();
        let mut users = vec![0usize; self.edges.len() / 2];
        for face in self.offsets.windows(2) {
            let start = face[0] as usize;
            let end = face[1] as usize;
            for corner in start..end {
                let vertex = self.corners[corner];
                let edge = self.corner_edges[corner] as usize;
                let previous =
                    self.corner_edges[if corner == start { end - 1 } else { corner - 1 }] as usize;
                users[edge] += 1;
                let a = edge * 2 + usize::from(self.edges[edge * 2] != vertex);
                let b = previous * 2 + usize::from(self.edges[previous * 2] != vertex);
                let a = root(&mut parent, a);
                let b = root(&mut parent, b);
                parent[a] = b;
            }
        }
        let mut flags = vec![1; self.vertices];
        let mut boundaries = vec![0u8; self.vertices];
        let mut roots = vec![None; self.vertices];
        for (node, &vertex) in self.edges.iter().enumerate() {
            let vertex = vertex as usize;
            let count = users[node / 2];
            if count == 0 || count > 2 {
                flags[vertex] = 0;
            }
            if count == 1 {
                boundaries[vertex] = boundaries[vertex].saturating_add(1);
                if boundaries[vertex] > 2 {
                    flags[vertex] = 0;
                }
            }
            let component = root(&mut parent, node);
            match roots[vertex] {
                None => roots[vertex] = Some(component),
                Some(previous) if previous != component => flags[vertex] = 0,
                _ => {}
            }
        }
        for (vertex, component) in roots.iter().enumerate() {
            if component.is_none() {
                flags[vertex] = 0;
            }
        }
        flags
    }

    /// The owning face of each corner, in corner order.
    pub(crate) fn corner_faces(&self) -> impl Iterator<Item = usize> + '_ {
        self.offsets
            .windows(2)
            .enumerate()
            .flat_map(|(f, w)| std::iter::repeat_n(f, (w[1] - w[0]) as usize))
    }

    /// Lazily built vertex-to-edge rows in source edge order, shared by every consumer.
    pub(crate) fn vertex_edges(&self) -> &Incidence {
        self.vertex_edges
            .get_or_init(|| Incidence::build(self.vertices, &self.edges))
    }

    /// Lazily built vertex-to-face rows in corner order, shared by every consumer.
    pub(crate) fn vertex_faces(&self) -> &Incidence {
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

#[pyfunction]
pub fn selected_rows(
    py: Python<'_>,
    selected: PyBuffer<u8>,
    hidden: PyBuffer<u8>,
) -> PyResult<Vec<usize>> {
    let selected = read(py, selected, 1)?;
    let hidden = read(py, hidden, 1)?;
    if selected.len() != hidden.len() {
        return Err(PyValueError::new_err(
            "Selection and visibility sizes differ",
        ));
    }
    Ok(py.detach(|| {
        selected
            .iter()
            .zip(&hidden)
            .enumerate()
            .filter_map(|(row, (&select, &hide))| (select != 0 && hide == 0).then_some(row))
            .collect()
    }))
}

impl MeshInput {
    pub(crate) fn prepare_neighborhood(
        &self,
        check: &impl Fn() -> Result<(), Error>,
    ) -> Result<(), Error> {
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
    pub(crate) fn prepare_vertex_edges(
        &self,
        check: &impl Fn() -> Result<(), Error>,
    ) -> Result<(), Error> {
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
    pub(crate) fn vertex_neighbors(&self, vertex: usize) -> impl Iterator<Item = usize> + '_ {
        let edges = &self.topology.edges;
        self.vertex_edge_rows(vertex).iter().map(move |&edge| {
            let (a, b) = (edges[edge as usize * 2], edges[edge as usize * 2 + 1]);
            (if a as usize == vertex { b } else { a }) as usize
        })
    }

    /// One captured vertex position. Panics when `v` is not a captured row.
    pub(crate) fn point(&self, v: usize) -> crate::Point {
        std::array::from_fn(|axis| self.positions[3 * v + axis])
    }

    /// Captured coordinates widened to f64, one row per vertex.
    pub(crate) fn points_f64(&self) -> Vec<[f64; 3]> {
        self.positions
            .as_chunks::<3>()
            .0
            .iter()
            .map(|p| p.map(f64::from))
            .collect()
    }

    pub(crate) fn vertex_edge_rows(&self, vertex: usize) -> &[i32] {
        self.topology.vertex_edges().at(vertex)
    }

    pub(crate) fn vertex_face_rows(&self, vertex: usize) -> &[i32] {
        self.topology.vertex_faces().at(vertex)
    }

    pub(crate) fn points(&self, rows: &[usize]) -> PyResult<Vec<crate::Point>> {
        rows.iter()
            .map(|&row| {
                if row >= self.positions.len() / 3 {
                    return Err(PyValueError::new_err("Vertex row outside captured mesh"));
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

#[cfg(test)]
mod tests {
    use super::{Incidence, MeshInput};

    #[test]
    fn composed_tables_check_corner_edges_only_from_the_first_new_face() {
        // Two triangles over four vertices; the first face's corner edges are deliberately
        // inconsistent, as a carried face never is.
        let positions = vec![0.; 12];
        let edges = vec![0, 1, 1, 2, 2, 0, 2, 3, 3, 0];
        let offsets = vec![0, 3, 6];
        let corners = vec![0, 1, 2, 0, 2, 3];
        let bad_first = [1, 0, 2, 2, 3, 4];
        let good = [0, 1, 2, 2, 3, 4];
        let compose = |corner_edges: &[i32], first: usize| {
            MeshInput::from_composed(
                positions.clone(),
                edges.clone(),
                offsets.clone(),
                corners.clone(),
                corner_edges.to_vec(),
                first,
            )
        };
        assert!(compose(&good, 0).is_ok());
        assert!(compose(&bad_first, 0).is_err());
        assert!(compose(&bad_first, 1).is_ok());
        let bad_second = [0, 1, 2, 3, 2, 4];
        assert!(compose(&bad_second, 1).is_err());
        // Range checks still cover carried faces.
        assert!(compose(&[0, 1, 9, 2, 3, 4], 2).is_err());
    }

    #[test]
    fn packed_incidence_keeps_source_order_and_isolated_vertices() {
        let incidence = Incidence::build(5, &[0, 2, 1, 2, 0, 3, 2, 3]);
        assert_eq!(incidence.at(0), &[0, 2]);
        assert_eq!(incidence.at(1), &[1]);
        assert_eq!(incidence.at(2), &[0, 1, 3]);
        assert_eq!(incidence.at(3), &[2, 3]);
        assert!(incidence.at(4).is_empty());
        let empty = Incidence::build(0, &[]);
        assert_eq!(empty.offsets.as_slice(), &[0]);
        assert!(empty.edges.is_empty());
    }
}

#[cfg(test)]
#[path = "../../tests/neighborhood.rs"]
mod neighborhood_tests;
