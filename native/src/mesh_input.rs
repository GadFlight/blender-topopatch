// SPDX-License-Identifier: CC0-1.0
//! Python views of the owned mesh: buffers without copies, the mesh class and the
//! composed phase.
use crate::errors::Error;
use crate::py_errors::PyResult;
use crate::row_case::Mirrored;
use pyo3::buffer::{Element, PyBuffer};
use pyo3::exceptions::{PyBufferError, PyValueError};
use pyo3::ffi;
use pyo3::prelude::*;
use std::ffi::c_int;
use std::sync::Arc;
pub use topopatch_mesh::mesh_input::*;

pub fn read<T: Element>(
    py: Python<'_>,
    buffer: PyBuffer<T>,
    width: usize,
) -> pyo3::PyResult<Vec<T>> {
    let shape = buffer.shape();
    if !buffer.is_c_contiguous()
        || (width == 1 && shape.len() != 1)
        || (width > 1 && (shape.len() != 2 || shape[1] != width))
    {
        return Err(PyValueError::new_err("Unexpected buffer shape or strides"));
    }
    buffer.to_vec(py)
}

/// An immutable allocation shared by Rust topology and Python array views.
#[pyclass(frozen)]
pub(crate) struct IndexBuffer {
    values: IndexValues,
}
enum IndexValues {
    Owned(Arc<Vec<i32>>),
    /// The row map of the `column`th symmetry axis in `maps`.
    Correspondence {
        maps: crate::source_constraints::Maps,
        column: usize,
    },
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
            values: IndexValues::Correspondence {
                maps: values,
                column,
            },
        }
    }
    fn slice(&self) -> &[i32] {
        match &self.values {
            IndexValues::Owned(values) => values,
            IndexValues::Correspondence { maps, column } => maps[*column].map.buffer(),
        }
    }
}

/// A composed phase for Python: its mesh as named buffers, its visibility and selection
/// columns by attribute name, the row maps to its source and the rows each edit created.
#[pyclass(name = "Composition", frozen, module = "_analysis")]
pub struct PyComposition(pub Composition);

impl From<Composition> for PyComposition {
    fn from(composition: Composition) -> Self {
        Self(composition)
    }
}

impl std::ops::Deref for PyComposition {
    type Target = Composition;
    fn deref(&self) -> &Composition {
        &self.0
    }
}

#[pymethods]
impl PyComposition {
    #[getter]
    fn context(&self) -> crate::region_context::PyRegionContext {
        self.context.shared().into()
    }
    #[getter]
    fn mesh(&self) -> PyMeshInput {
        PyMeshInput(self.context.mesh.clone())
    }
    #[getter]
    fn positions(&self) -> MeshBuffer {
        MeshBuffer::positions(self.context.mesh.positions.clone())
    }
    #[getter]
    fn edges(&self) -> MeshBuffer {
        column(&self.context.mesh, TopologyColumn::Edges)
    }
    #[getter]
    fn face_offsets(&self) -> MeshBuffer {
        column(&self.context.mesh, TopologyColumn::Offsets)
    }
    #[getter]
    fn corner_vertices(&self) -> MeshBuffer {
        column(&self.context.mesh, TopologyColumn::Corners)
    }
    #[getter]
    fn corner_edges(&self) -> MeshBuffer {
        column(&self.context.mesh, TopologyColumn::CornerEdges)
    }
    #[getter]
    fn flags(&self) -> std::collections::HashMap<&'static str, MeshBuffer> {
        crate::region_context::flag_views(&self.context.flags)
    }
    /// Each composed vertex's source vertex, as `batch_arrays.SourceRows` reads it.
    #[getter]
    fn originals(&self) -> PyResult<IndexBuffer> {
        Ok(IndexBuffer::shared(
            self.origin()?.originals.buffer().clone(),
        ))
    }
    /// Each source vertex's composed vertex, as `batch_arrays.KeptRows` reads it.
    #[getter]
    fn vertex_rows(&self) -> PyResult<IndexBuffer> {
        Ok(IndexBuffer::shared(
            self.origin()?.vertices.buffer().clone(),
        ))
    }
    /// Each source face's composed face, as `batch_arrays.KeptRows` reads it.
    #[getter]
    fn face_rows(&self) -> PyResult<IndexBuffer> {
        Ok(IndexBuffer::shared(self.origin()?.faces.buffer().clone()))
    }
    /// The vertices each edit created.
    #[getter]
    fn created_vertices(&self) -> PyResult<Vec<Vec<i32>>> {
        Ok(self.origin()?.created_vertices.as_ref().clone())
    }
    /// The faces each edit created.
    #[getter]
    fn created_faces(&self) -> PyResult<Vec<Vec<i32>>> {
        Ok(self.origin()?.created.as_ref().clone())
    }
}

#[derive(Clone, Copy)]
enum TopologyColumn {
    Edges,
    Offsets,
    Corners,
    CornerEdges,
}
enum MeshStorage {
    Positions(Arc<Vec<f32>>),
    /// One index column of shared topology.
    Topology {
        topology: Arc<Topology>,
        column: TopologyColumn,
    },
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
    ) -> pyo3::PyResult<()> {
        if view.is_null() {
            return Err(PyBufferError::new_err("Buffer view is null"));
        }
        let (pointer, count, width) = match &slf.get().owner {
            MeshStorage::Positions(values) => (values.as_ptr().cast::<u8>(), values.len(), 4),
            MeshStorage::Flags(values) => (values.as_ptr(), values.len(), 1),
            MeshStorage::Topology { topology, column } => {
                let values = match column {
                    TopologyColumn::Edges => &topology.edges,
                    TopologyColumn::Offsets => &topology.offsets,
                    TopologyColumn::Corners => &topology.corners,
                    TopologyColumn::CornerEdges => &topology.corner_edges,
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

/// A view of one index column of mesh's topology.
fn column(mesh: &MeshInput, column: TopologyColumn) -> MeshBuffer {
    MeshBuffer {
        owner: MeshStorage::Topology {
            topology: mesh.topology.clone(),
            column,
        },
    }
}

#[pymethods]
impl IndexBuffer {
    unsafe fn __getbuffer__(
        slf: Bound<'_, Self>,
        view: *mut ffi::Py_buffer,
        flags: c_int,
    ) -> pyo3::PyResult<()> {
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

/// The owned mesh as Python holds it.
#[pyclass(name = "MeshInput", frozen)]
pub struct PyMeshInput(pub MeshInput);

impl std::ops::Deref for PyMeshInput {
    type Target = MeshInput;
    fn deref(&self) -> &MeshInput {
        &self.0
    }
}

#[pymethods]
impl PyMeshInput {
    fn local_mirror_pairs(
        &self,
        py: Python<'_>,
        mapping: PyBuffer<i32>,
        candidates: Vec<usize>,
        seconds: Option<f64>,
    ) -> PyResult<Vec<usize>> {
        let mapping = crate::region_context::MirrorRows::from(read(py, mapping, 1)?);
        let n = self.topology.vertices;
        if mapping.len() != n
            || !mapping.names_within(n)
            || candidates
                .iter()
                .any(|&v| mapping.at(v).and_then(Mirrored::partner).is_none())
        {
            return Err(Error::Invalid("Invalid local mirror candidates").into());
        }
        let budget = crate::budget::Budget::checked(seconds)?;
        py.detach(|| -> Result<_, Error> {
            self.prepare_neighborhood(&|| budget.check())?;
            let star = |v: usize, reflect: bool| {
                let mapped = |i: i32| {
                    if reflect {
                        mapping.get(i as usize)
                    } else {
                        Mirrored::Partner(i as usize)
                    }
                };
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
                if let Mirrored::Partner(other) = mapping.get(v)
                    && mapping.get(other) == Mirrored::Partner(v)
                    && star(v, true) == star(other, false)
                {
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
        flags: std::collections::HashMap<String, PyBuffer<u8>>,
        covers: usize,
        seconds: Option<f64>,
    ) -> PyResult<crate::region_context::PyRegionContext> {
        if !crate::budget::valid_seconds(seconds) {
            return Err(Error::Invalid("Invalid region capture budget").into());
        }
        if covers > self.counts().faces {
            return Err(Error::Invalid("Invalid hole cover count").into());
        }
        let mut flags = flags;
        let flags = crate::domains::FlagColumns::by_name(|name| -> PyResult<Vec<u8>> {
            let buffer = flags
                .remove(name)
                .ok_or(Error::Invalid("Missing region source flags"))?;
            Ok(read(py, buffer, 1)?)
        })?;
        let context = py.detach(|| {
            crate::region_context::RegionContext::new(
                self,
                flags,
                &crate::budget::Budget::start(seconds),
            )
            .map(|context| context.with_covers(covers))
        })?;
        Ok(context.into())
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
        let positions = read(py, positions, 3)?;
        let edges = read(py, edges, 2)?;
        let offsets = read(py, offsets, 1)?;
        let corners = read(py, corners, 1)?;
        let corner_edges = read(py, corner_edges, 1)?;
        // Validation is pure; other engine threads may be waiting for Python.
        let mesh =
            py.detach(|| MeshInput::from_owned(positions, edges, offsets, corners, corner_edges))?;
        Ok(Self(mesh))
    }

    /// New coordinates share immutable topology and its already constructed incidence.
    fn with_updates(
        &self,
        py: Python<'_>,
        updates: Vec<crate::py_base::PyPosition>,
    ) -> PyResult<UpdatedMesh> {
        let updates = crate::py_base::from_python(updates);
        let mesh = py.detach(|| self.updated(&updates))?;
        let positions = Py::new(
            py,
            MeshBuffer {
                owner: MeshStorage::Positions(mesh.positions.clone()),
            },
        )?;
        Ok(UpdatedMesh {
            mesh: Py::new(py, Self(mesh))?,
            positions,
        })
    }
}

/// A mesh with updated coordinates and a read-only view of its flat positions.
#[pyclass(frozen, get_all, skip_from_py_object, module = "_analysis")]
pub(crate) struct UpdatedMesh {
    mesh: Py<PyMeshInput>,
    positions: Py<MeshBuffer>,
}
