// SPDX-License-Identifier: CC0-1.0
//! Immutable source flags and incidence shared by selection, boundary and recovery resolution.
use crate::Position;
use crate::py_errors::PyResult;
use crate::{
    budget::Budget,
    domains::Domain,
    errors::{Error, Fault},
    source_constraints::MapsInput,
};
use pyo3::prelude::*;
use std::collections::{BTreeSet, HashMap, HashSet};
use std::sync::Arc;
use topopatch_mesh::crossings;
pub use topopatch_mesh::region_context::*;
pub use topopatch_search::region_adapt as adapt;
pub use topopatch_search::region_bands as bands;
#[path = "region_circle.rs"]
pub(crate) mod circle;
#[path = "region_fill.rs"]
pub(crate) mod fill;
#[path = "region_finish.rs"]
pub mod finished;
pub use topopatch_search::region_images as images;
#[path = "path_selection.rs"]
pub mod paths;
#[path = "polygon_route.rs"]
pub(crate) mod polygon;
#[path = "region_polygon.rs"]
pub(crate) mod polygon_fill;
pub use topopatch_search::region_quality as quality;
#[path = "region_recovery.rs"]
pub mod recovery;
#[path = "region_route.rs"]
pub mod route;
pub use topopatch_search::region_selection as selection;
pub use topopatch_search::stray_faces as strays;
#[path = "selection_mirror.rs"]
mod selection_mirror;
#[path = "region_path.rs"]
pub(crate) mod smoothed;
#[path = "region_untangle.rs"]
pub mod untangle;

/// A retained fill's surroundings relaxed again (`refinish_fill`): the vertices that
/// moved, and the fill's new finish when it was finished again.
#[pyclass(frozen, get_all, skip_from_py_object, module = "_analysis")]
pub(crate) struct Refinish {
    pub moved: Vec<crate::py_base::PyPosition>,
    pub finish: Option<Py<finished::Finish>>,
}

/// A band fill's style from the operator's mode, explicit loop count and the mesh's face
/// slots when the fill keeps material borders. Bands whose faces carry several slots join
/// their material domains, after their reflected images are checked to match
/// (`material_source::check_images`); the style then holds one slot per band face.
fn band_style(
    ctx: &RegionContext,
    route::StyleRequest { mode, loops, slots }: route::StyleRequest<Vec<i32>>,
    band: &route::Band,
    copies: &[route::BandCopy],
    maps: &[crate::region_context::AxisMap],
    budget: &Budget,
) -> Result<crate::band_recovery::BandStyle, Problem> {
    let face_count = ctx.flags.hidden.faces.len();
    if slots
        .as_ref()
        .is_some_and(|slots| slots.len() != face_count)
        || std::iter::once(&band.faces)
            .chain(copies.iter().map(|copy| &copy.faces))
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
        Some(slots) if mixed(&band.faces) || copies.iter().any(|copy| mixed(&copy.faces)) => slots,
        _ => {
            return Ok(crate::band_recovery::BandStyle {
                mode,
                loops,
                slots: None,
            });
        }
    };
    let rim: Vec<usize> = band.rims.iter().flatten().copied().collect();
    let own: BTreeSet<usize> = rim.iter().copied().collect();
    use crate::material_source::MirroredFaces;
    let mut images = vec![MirroredFaces {
        faces: band.faces.as_slice(),
        mask: 0,
    }];
    for route::ReflectedRim {
        mask,
        images: mapping,
    } in route::reflections(&rim, maps, budget)?
    {
        let target: BTreeSet<usize> = mapping.into_values().collect();
        let faces = if target == own {
            &band.faces
        } else {
            &copies
                .iter()
                .find(|copy| copy.rims.iter().flatten().copied().collect::<BTreeSet<_>>() == target)
                .ok_or(Error::Invalid("A reflected band has no copy"))?
                .faces
        };
        images.push(MirroredFaces {
            faces: faces.as_slice(),
            mask,
        });
    }
    crate::material_source::check_images(ctx, &images, &slots, maps, budget)?;
    Ok(crate::band_recovery::BandStyle {
        mode,
        loops,
        slots: Some(band.faces.iter().map(|&f| slots[f]).collect()),
    })
}
/// Python views of every column of `flags`, by attribute name.
pub(crate) fn flag_views(
    flags: &RegionFlags,
) -> HashMap<&'static str, crate::mesh_input::MeshBuffer> {
    flags
        .columns()
        .named()
        .into_iter()
        .map(|(name, values)| (name, crate::mesh_input::MeshBuffer::flags(values.clone())))
        .collect()
}

/// The bands or selected regions of `ctx` with their rim and interior vertices, cached
/// while the maps are unchanged.
fn outward_membership(
    ctx: &RegionContext,
    maps: &crate::source_constraints::Maps,
    budget: &Budget,
) -> Result<Arc<OutwardMembership>, Problem> {
    budget.check()?;
    let lock = || {
        ctx.outward_cache
            .lock()
            .map_err(|_| Error::Invalid("Outward cache unavailable"))
    };
    if let Some(cached) = lock()?.as_ref()
        && (Arc::ptr_eq(&cached.maps, maps) || cached.maps == *maps)
    {
        return Ok(cached.clone());
    }
    let mut rim = BTreeSet::new();
    let bands = bands::selected(ctx, budget, true)?.bands;
    let regions = match bands {
        Some(bands) => bands
            .into_iter()
            .map(
                |crate::region_context::route::Band { rims: rings, faces }| {
                    rim.extend(rings.iter().flatten().copied());
                    let ring = rings.into_iter().next().expect("a band has rims");
                    crate::region_context::route::Region { ring, faces }
                },
            )
            .collect(),
        None => selection::selected(ctx, true, false, false, budget)?,
    };
    if rim.is_empty() {
        rim.extend(
            regions
                .iter()
                .flat_map(|crate::region_context::route::Region { ring, .. }| ring.iter().copied()),
        );
    }
    let mut interior = HashSet::new();
    for face in regions
        .iter()
        .flat_map(|crate::region_context::route::Region { faces, .. }| faces)
    {
        budget.check()?;
        interior.extend(
            ctx.corners(*face)
                .iter()
                .map(|&row| row as usize)
                .filter(|row| !rim.contains(row)),
        );
    }
    if maps.is_empty() {
        if regions.len() > 1 {
            return Err(images::separate_patches(ctx, &regions, &BTreeSet::new()));
        }
    } else {
        images::resolve(ctx, regions, maps, budget)?;
    }
    let membership = Arc::new(OutwardMembership {
        maps: maps.clone(),
        rim: rim.into_iter().collect(),
        interior,
    });
    *lock()? = Some(membership.clone());
    Ok(membership)
}

/// The mesh's face slots as Python passes them: an int32 buffer, if any.
fn read_slots(py: Python<'_>, slots: Option<Bound<'_, PyAny>>) -> pyo3::PyResult<Option<Vec<i32>>> {
    slots
        .map(|slots| crate::mesh_input::read(py, pyo3::buffer::PyBuffer::get(&slots)?, 1))
        .transpose()
}

/// The captured source as Python holds it.
#[pyclass(name = "RegionContext", frozen)]
pub struct PyRegionContext(pub RegionContext);

impl From<RegionContext> for PyRegionContext {
    fn from(context: RegionContext) -> Self {
        Self(context)
    }
}

impl std::ops::Deref for PyRegionContext {
    type Target = RegionContext;
    fn deref(&self) -> &RegionContext {
        &self.0
    }
}

#[pymethods]
impl PyRegionContext {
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
        let maps = MapsInput::read(py, maps)?;
        py.detach(|| {
            let maps = maps.validated_for(self, &budget)?;
            crate::source_constraints::SourceConstraints::from_owned(self, maps, &budget)
        })
        .map_err(Into::into)
    }
    /// The mesh.
    #[getter]
    fn mesh(&self) -> crate::mesh_input::PyMeshInput {
        crate::mesh_input::PyMeshInput(self.mesh.clone())
    }
    #[getter]
    fn positions(&self) -> crate::mesh_input::MeshBuffer {
        crate::mesh_input::MeshBuffer::positions(self.mesh.positions.clone())
    }
    #[getter]
    fn flags(&self) -> HashMap<&'static str, crate::mesh_input::MeshBuffer> {
        flag_views(&self.flags)
    }
    fn largest_patch(&self, py: Python<'_>, domain: &str) -> PyResult<Vec<usize>> {
        let domain =
            Domain::named(domain).ok_or(Error::Invalid("Invalid mesh selection domain"))?;
        let (hidden, selected) = (
            self.flags.hidden.get(domain),
            self.flags.selected.get(domain),
        );
        Ok(report(py.detach(|| {
            let budget = Budget::start(None);
            let mut rows: BTreeSet<_> = selected
                .iter()
                .zip(hidden.iter())
                .enumerate()
                .filter_map(|(i, (&selected, &hidden))| (selected != 0 && hidden == 0).then_some(i))
                .collect();
            let groups = match domain {
                Domain::Faces => self.components(&rows, &budget)?,
                Domain::Edges => selection::edge_components(self, rows, &budget)?,
                Domain::Vertices => {
                    let edges = self
                        .flags
                        .hidden
                        .edges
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
        }))?)
    }

    /// The faces of the largest patch a fill resolves from this selection, when it resolves
    /// to more than one. A border can enclose patches that share its connected edges.
    fn largest_region(&self, py: Python<'_>) -> PyResult<Vec<usize>> {
        Ok(report(py.detach(|| {
            selection::largest_region(self, &Budget::start(None))
        }))?)
    }

    /// The rims of the holes inside the selected patch, or the outline of the selected
    /// `polygon` corners, and its mirror images.
    fn hole_rims(
        &self,
        py: Python<'_>,
        maps: &Bound<'_, PyAny>,
        cleanse: bool,
        polygon: bool,
        seconds: Option<f64>,
    ) -> PyResult<Vec<Vec<usize>>> {
        let budget = Budget::start(seconds);
        py.detach(|| self.prepare(&budget))?;
        let maps = MapsInput::read(py, maps)?;
        Ok(report(py.detach(|| {
            let maps = maps.validated_for(self, &budget)?;
            if polygon {
                polygon::PolygonInput::hole_rims(self, maps, &budget)
            } else {
                images::hole_rims(self, &maps, cleanse, &budget)
            }
        }))?)
    }

    /// The stray faces of the selected patch, or of the outline of the selected `polygon`
    /// corners, and of its mirror images.
    fn stray_faces(
        &self,
        py: Python<'_>,
        maps: &Bound<'_, PyAny>,
        polygon: bool,
        seconds: Option<f64>,
    ) -> PyResult<Vec<usize>> {
        let budget = Budget::start(seconds);
        py.detach(|| self.prepare(&budget))?;
        let maps = MapsInput::read(py, maps)?;
        Ok(report(py.detach(|| {
            let maps = maps.validated_for(self, &budget)?;
            let faces = if polygon {
                polygon::PolygonInput::selected_faces(self, maps.clone(), &budget)?
            } else {
                strays::selected_faces(self, &budget)?
            };
            strays::find(self, faces, &maps, &budget)
        }))?)
    }

    fn mirror_selection(
        &self,
        py: Python<'_>,
        maps: &Bound<'_, PyAny>,
        mode: crate::region_context::route::SelectMode,
    ) -> PyResult<selection_mirror::Plan> {
        let budget = Budget::start(None);
        py.detach(|| self.prepare(&budget))?;
        let maps = MapsInput::read(py, maps)?;
        Ok(report(py.detach(|| {
            let maps = maps.validated_for(self, &budget)?;
            selection_mirror::selection(self, &maps, mode)
        }))?)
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
        let maps = MapsInput::read(py, maps)?;
        let maps = py.detach(|| maps.validated_for(self, &budget))?;
        let slots = slots
            .map(|buffer| crate::mesh_input::read(py, buffer, 1))
            .transpose()?;
        if slots
            .as_ref()
            .is_some_and(|slots| slots.len() != self.flags.hidden.faces.len())
        {
            return Err(Error::Invalid("Invalid material face slots").into());
        }
        let found = py.detach(|| {
            selection_mirror::material_patch(
                self,
                &maps,
                slots.as_deref().map(|slots| selection_mirror::FaceSlots {
                    slots,
                    count: slot_count,
                }),
                &budget,
            )
        });
        Ok(match found {
            Ok(patch) => patch.into(),
            Err(problem) => selection_mirror::MaterialPatch {
                failure: Some(recovery::exception(py, problem.into())),
                ..selection_mirror::MaterialPatch::default()
            },
        })
    }

    /// A Smooth Path request in one call (`region_path.rs`): the selected path unless
    /// `guide` retains it, the Control Points it starts from or is clamped to, and the
    /// fitted, repaired path.
    #[allow(clippy::too_many_arguments)]
    fn smooth_path<'py>(
        &self,
        py: Python<'py>,
        guide: Option<smoothed::PathGuide>,
        controls: Option<usize>,
        even: bool,
        maps: &Bound<'py, PyAny>,
        surrounding: usize,
        seconds: Option<f64>,
    ) -> PyResult<Bound<'py, smoothed::PathSmoothing>> {
        // Reading the maps counts against the call's budget.
        let started = std::time::Instant::now();
        let maps = if maps.is_none() {
            None
        } else {
            Some(MapsInput::read(py, maps)?)
        };
        Ok(py
            .detach(|| {
                smoothed::smooth_path(
                    self,
                    guide,
                    controls,
                    even,
                    maps.as_ref(),
                    surrounding,
                    started,
                    seconds,
                )
            })?
            .into_pyobject(py)?)
    }

    #[allow(clippy::too_many_arguments)]
    fn refinish_fill(
        &self,
        py: Python<'_>,
        source: &PyRegionContext,
        layers: usize,
        move_boundary: bool,
        maps: &Bound<'_, PyAny>,
        tangent: bool,
        seconds: Option<f64>,
        retained: Option<finished::Retained>,
    ) -> PyResult<Option<Refinish>> {
        /// The refinished moves and the retained phase's finish, before Python wraps it.
        struct Detached {
            moved: Vec<Position>,
            finish: Option<finished::Finish>,
        }
        let budget = Budget::checked(seconds)?;
        let maps = MapsInput::read(py, maps)?;
        let refinished = report(py.detach(|| {
            let maps = maps.validated_for(source, &budget)?;
            let Some(mut moved) = crate::local_relaxation::border::refinish(
                self,
                source,
                layers,
                move_boundary,
                maps,
                tangent,
                retained.as_ref().map(|r| r.donors.as_slice()),
                &budget,
            )?
            else {
                return Ok(None);
            };
            let finish = retained
                .map(|retained| retained.finish(source, self, moved.clone(), &budget))
                .transpose()?;
            if let Some(finish) = &finish {
                moved.extend(finish.moved.iter().copied());
            }
            Ok(Some(Detached { moved, finish }))
        }))?;
        refinished
            .map(|Detached { moved, finish }| {
                Ok(Refinish {
                    moved: crate::py_base::to_python(&moved),
                    finish: finish.map(|f| Py::new(py, f)).transpose()?,
                })
            })
            .transpose()
    }

    /// Finish a retained fill whose surroundings stay as published: this phase holds
    /// its final positions (Relax Interior turned on for Adjust Last Operation).
    fn finish_fill(
        &self,
        py: Python<'_>,
        source: &PyRegionContext,
        retained: finished::Retained,
        seconds: Option<f64>,
    ) -> PyResult<finished::Finish> {
        let budget = Budget::checked(seconds)?;
        Ok(report(py.detach(|| {
            retained.finish(source, self, Vec::new(), &budget)
        }))?)
    }

    /// A Circle request in one call (`region_circle.rs`): its patch, then its coordinate
    /// shape, Concentric replacement, or Smooth preparation and fill.
    #[allow(clippy::too_many_arguments)]
    fn circle(
        &self,
        py: Python<'_>,
        request: circle::CircleRequest,
        select_mode: crate::region_context::route::SelectMode,
        maps: &Bound<'_, PyAny>,
        material_slots: Option<Bound<'_, PyAny>>,
        mut browser: Option<PyRefMut<'_, crate::py_fill::PyDensityBrowser>>,
        seconds: Option<f64>,
    ) -> PyResult<circle::CircleResult> {
        // Reading the maps counts against the call's budget.
        let started = std::time::Instant::now();
        let maps = MapsInput::read(py, maps)?;
        let slots = read_slots(py, material_slots)?;
        let mut signals = crate::py_fill::SignalCheck::default();
        let browser = browser.as_deref_mut().map(|browser| &mut browser.0);
        let circled = py.detach(|| {
            circle::circle(
                self,
                &mut || signals.interrupted(),
                request,
                select_mode,
                maps,
                slots.as_deref(),
                browser,
                started,
                seconds,
            )
        })?;
        circled.into_python(py, &mut signals)
    }

    /// A Polygon request in one call (`region_polygon.rs`): its outline, shape and fill.
    #[allow(clippy::too_many_arguments)]
    fn polygon(
        &self,
        py: Python<'_>,
        mut request: polygon_fill::PolygonRequest,
        select_mode: crate::region_context::route::SelectMode,
        maps: &Bound<'_, PyAny>,
        material_slots: Option<Bound<'_, PyAny>>,
        mut browser: Option<PyRefMut<'_, crate::py_fill::PyDensityBrowser>>,
        seconds: Option<f64>,
    ) -> PyResult<polygon_fill::PolygonResult> {
        // Reading the maps counts against the call's budget.
        let started = std::time::Instant::now();
        let maps = MapsInput::read(py, maps)?;
        let slots = read_slots(py, material_slots)?;
        let retained = request.outline.take();
        let mut signals = crate::py_fill::SignalCheck::default();
        let browser = browser.as_deref_mut().map(|browser| &mut browser.0);
        let polygoned = py.detach(|| {
            polygon_fill::polygon(
                self,
                &mut || signals.interrupted(),
                request,
                retained.as_ref().map(Py::get),
                select_mode,
                maps,
                slots.as_deref(),
                browser,
                started,
                seconds,
            )
        })?;
        polygoned.into_python(py, retained, &mut signals)
    }

    fn repositioned(&self, mesh: &crate::mesh_input::PyMeshInput) -> PyResult<Self> {
        Ok(self.with_mesh(mesh)?.into())
    }
    fn restore_symmetry(
        &self,
        py: Python<'_>,
        maps: &Bound<'_, PyAny>,
        seconds: Option<f64>,
    ) -> PyResult<Option<crate::source_constraints::SourceConstraints>> {
        let budget = Budget::checked(seconds)?;
        let maps = MapsInput::read(py, maps)?;
        py.detach(|| {
            let maps = maps.validated_for(self, &budget)?;
            crate::geometric::restore(self, maps, &budget)?
                .map(|rows| {
                    crate::source_constraints::SourceConstraints::from_owned(self, rows, &budget)
                })
                .transpose()
        })
        .map_err(Into::into)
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
            let maps = std::sync::Arc::new(
                axes.into_iter()
                    .zip(rows)
                    .map(|(axis, map)| AxisMap { axis, map })
                    .collect(),
            );
            crate::source_constraints::SourceConstraints::from_owned(self, maps, &budget)
        })
        .map_err(Into::into)
    }
    fn prepared(
        &self,
        py: Python<'_>,
        updates: Vec<crate::py_base::PyPosition>,
        faces: pyo3::buffer::PyBuffer<i32>,
        vertex_mode: bool,
        edge_mode: bool,
    ) -> PyResult<PyRegionContext> {
        let faces = crate::mesh_input::read(py, faces, 1)?;
        let updates = crate::py_base::from_python(updates);
        let prepared =
            py.detach(|| self.prepared_owned(&updates, &faces, vertex_mode, edge_mode))?;
        Ok(prepared.into())
    }
    /// A fill request in one call: its route, then the band fill or Density step, the
    /// band or region relaxation, or the disk fill it resolves to (`fill::fill`).
    #[allow(clippy::too_many_arguments)]
    fn fill(
        &self,
        py: Python<'_>,
        request: fill::FillRequest,
        select_mode: crate::region_context::route::SelectMode,
        maps: &Bound<'_, PyAny>,
        material_slots: Option<Bound<'_, PyAny>>,
        mut browser: Option<PyRefMut<'_, crate::py_fill::PyDensityBrowser>>,
        seconds: Option<f64>,
    ) -> PyResult<fill::Filled> {
        // Reading the maps counts against the call's budget.
        let started = std::time::Instant::now();
        let maps = MapsInput::read(py, maps)?;
        let slots = read_slots(py, material_slots)?;
        let mut signals = crate::py_fill::SignalCheck::default();
        let browser = browser.as_deref_mut().map(|browser| &mut browser.0);
        let filled = py.detach(|| {
            fill::fill(
                self,
                &mut || signals.interrupted(),
                request,
                select_mode,
                maps,
                slots.as_deref(),
                browser,
                started,
                seconds,
            )
        })?;
        filled.into_python(py, &mut signals)
    }
    fn relax_outward(
        &self,
        py: Python<'_>,
        layers: usize,
        move_boundary: bool,
        maps: &Bound<'_, PyAny>,
        seconds: Option<f64>,
    ) -> PyResult<OutwardMoves> {
        if !crate::budget::valid_seconds(seconds) {
            return Err(Error::Invalid("Invalid outward relaxation budget").into());
        }
        let budget = Budget::start(seconds);
        let maps = MapsInput::read(py, maps)?;
        let maps = py.detach(|| maps.validated_for(self, &budget))?;
        let membership = report(py.detach(|| outward_membership(self, &maps, &budget)))?;
        if move_boundary {
            let broken = report(
                py.detach(|| bands::broken_fans(self, membership.rim.iter().copied(), &budget)),
            )?;
            if !broken.is_empty() {
                return Err(Fault::from(Problem::vertices(
                    "The boundary touches nonmanifold geometry. Keep Relax Boundary off, or repair those connections first.",
                    broken,
                ))
                .into());
            }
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
        let rows =
            crate::mesh_input::IndexBuffer::owned(moved.iter().map(|p| p.vertex as i32).collect());
        let points = crate::mesh_input::MeshBuffer::positions(std::sync::Arc::new(
            moved.into_iter().flat_map(|p| p.point).collect(),
        ));
        Ok(OutwardMoves {
            rows: Py::new(py, rows)?,
            positions: Py::new(py, points)?,
        })
    }
}

/// The vertices Relax Outward moved, as buffers: their rows and their new positions.
#[pyclass(frozen, get_all, skip_from_py_object, module = "_analysis")]
pub(crate) struct OutwardMoves {
    pub rows: Py<crate::mesh_input::IndexBuffer>,
    pub positions: Py<crate::mesh_input::MeshBuffer>,
}

/// Fill a two-rim strip and its mirrored copies as one finished result.
#[allow(clippy::too_many_arguments)]
pub(crate) fn fill_band(
    ctx: &RegionContext,
    band: route::Band,
    copies: Vec<route::BandCopy>,
    initial: Vec<Position>,
    masks: Vec<u8>,
    density: crate::fill_options::FaceTarget,
    coarseness: crate::fill_options::Coarseness,
    axes: Vec<usize>,
    allow_tris: bool,
    count_target: bool,
    scan: crate::density_inset::Scan,
    layers: usize,
    move_boundary: bool,
    tangent: bool,
    maps: &MapsInput,
    measure: Option<crate::band_recovery::DensityMeasure>,
    style: route::StyleRequest<Vec<i32>>,
    seconds: Option<f64>,
) -> Result<crate::band_recovery::BandFill, Fault> {
    if !crate::budget::valid_seconds(seconds) {
        return Err(Error::Invalid("Invalid band fill budget").into());
    }
    let budget = Budget::start(seconds);
    let maps = maps.clone().validated_for(ctx, &budget)?;
    let style = report(band_style(ctx, style, &band, &copies, &maps, &budget))?;
    crate::band_recovery::fill_band(
        ctx,
        band,
        copies,
        initial,
        masks,
        density,
        coarseness,
        axes,
        allow_tris,
        count_target,
        scan,
        layers,
        move_boundary,
        tangent,
        maps,
        measure,
        &style,
        &budget,
    )
}
/// One Denser or Looser step on a two-rim strip, searched wholly in the engine; its
/// walk asks `interrupted` once per density interval.
#[allow(clippy::too_many_arguments)]
pub(crate) fn browse_band(
    ctx: &RegionContext,
    interrupted: &mut crate::density_inset::Interruption<'_>,
    browser: &mut crate::density_inset::DensityBrowser,
    band: route::Band,
    copies: Vec<route::BandCopy>,
    initial: Vec<Position>,
    masks: Vec<u8>,
    axes: Vec<usize>,
    allow_tris: bool,
    layers: usize,
    move_boundary: bool,
    tangent: bool,
    maps: &MapsInput,
    walk: crate::density_inset::WalkRequest,
    bound: crate::band_recovery::DensityFloor,
    images: Option<crate::density_inset::ImageCounts>,
    density_area: Option<f64>,
    style: route::StyleRequest<Vec<i32>>,
    seconds: Option<f64>,
) -> Result<recovery::BandBrowsed, crate::density_inset::Halt> {
    if !crate::budget::valid_seconds(seconds)
        || !walk.station.is_finite()
        || walk.station <= 0.
        || !bound.floor.is_finite()
    {
        return Err(Error::Invalid("Invalid band walk request").into());
    }
    let budget = Budget::start(seconds);
    let maps = maps.clone().validated_for(ctx, &budget)?;
    let style = band_style(ctx, style, &band, &copies, &maps, &budget)?;
    recovery::browse_band(
        ctx,
        interrupted,
        browser,
        band,
        copies,
        initial,
        masks,
        axes,
        allow_tris,
        layers,
        move_boundary,
        tangent,
        maps,
        walk,
        bound,
        images,
        density_area,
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
    ctx: &RegionContext,
    bands: Vec<crate::region_context::route::Band>,
    maps: &MapsInput,
    initial: Vec<Position>,
    debug: bool,
    layers: usize,
    move_boundary: bool,
    tangent: bool,
    seconds: Option<f64>,
) -> Result<crate::band_relax::Completed, Fault> {
    let budget = Budget::start(seconds);
    let relaxed = crate::band_relax::source(ctx, bands, maps.clone(), initial, debug, seconds)?;
    let maps = maps.clone().validated_for(ctx, &budget)?;
    let coordinates = relaxed.positions();
    crossings::refuse(ctx, &coordinates, &BTreeSet::new(), &budget)?;
    let finished = crate::band_recovery::surroundings(
        ctx,
        &relaxed.rim,
        &relaxed.faces,
        &coordinates,
        maps,
        layers,
        move_boundary,
        tangent,
        &budget,
    );
    Ok(crate::region_relax::Completed::of(relaxed, finished))
}

/// Relax regions inside their fixed rims, then their surroundings, as one result.
///
/// Returns the interior relaxation, the surrounding vertices that moved, a projection
/// failure of the surroundings, and any other refusal of the surroundings. The
/// interior's own refusal is raised. A `routed` (face-stepped) result is also checked
/// against the original polygons it reshapes; its refusal is returned as the last.
#[allow(clippy::too_many_arguments)]
pub(crate) fn relax_complete(
    ctx: &RegionContext,
    regions: Vec<RegionFaces>,
    initial: Vec<Position>,
    maps: &MapsInput,
    layers: usize,
    move_boundary: bool,
    tangent: bool,
    seconds: Option<f64>,
    routed: bool,
) -> Result<crate::region_relax::Completed<crate::region_relax::Relaxed>, Fault> {
    if !crate::budget::valid_seconds(seconds) {
        return Err(Error::Invalid("Invalid region relaxation budget").into());
    }
    let budget = Budget::start(seconds);
    let maps = maps.clone().validated_for(ctx, &budget)?;
    let ring: Vec<_> = regions
        .iter()
        .flat_map(|region| region.ring.iter().copied())
        .collect();
    let faces: Vec<_> = regions
        .iter()
        .flat_map(|region| region.faces.iter().copied())
        .collect::<BTreeSet<_>>()
        .into_iter()
        .collect();
    // Face-stepped regions share one routed outline and take no prepared positions.
    let relaxed = if routed {
        crate::region_relax::routed(ctx, regions, maps.clone(), true, budget.remaining())?
    } else {
        crate::region_relax::run(
            ctx,
            regions,
            initial,
            maps.clone(),
            true,
            budget.remaining(),
        )?
    };
    // The source already holds prepared rim positions: only the relaxation moves vertices.
    let coordinates = relaxed.coordinates.clone();
    crossings::refuse(ctx, &coordinates, &BTreeSet::new(), &budget)?;
    let finished = crate::band_recovery::surroundings(
        ctx,
        &ring,
        &faces,
        &coordinates,
        maps,
        layers,
        move_boundary,
        tangent,
        &budget,
    );
    Ok(match finished {
        Ok(crate::local_relaxation::border::Finished {
            moved,
            failure: None,
        }) if routed => {
            // A face-stepped outline keeps its original polygons: refuse a relaxation
            // that would fold or collapse one, as a refusal of the surroundings.
            let positions: Vec<_> = coordinates.iter().chain(&moved).copied().collect();
            let crate::region_conform::Deformation {
                bad,
                folded: damaged,
            } = crate::region_conform::validate(ctx, &positions, &budget)?;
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
            crate::region_relax::Completed {
                relaxed,
                moved,
                failure: None,
                refusal: refused.map(Fault::from),
            }
        }
        finished => crate::region_relax::Completed::of(relaxed, finished),
    })
}
/// Fill a disk resolved to `regions` and their `images`: its mirror images in their
/// canonical order, or one Denser or Looser step (`disk::fill`). `browser` carries
/// a Density walk's scored intervals between steps, and its walk asks `interrupted`
/// once per density interval.
#[allow(clippy::too_many_arguments)]
pub(crate) fn fill_disk(
    ctx: &RegionContext,
    interrupted: &mut crate::density_inset::Interruption<'_>,
    regions: Vec<crate::region_context::route::Region>,
    images: Vec<images::Image>,
    maps: &MapsInput,
    slots: Option<Vec<i32>>,
    request: recovery::disk::DiskRequest,
    browser: Option<&mut crate::density_inset::DensityBrowser>,
    seconds: Option<f64>,
) -> Result<recovery::disk::DiskFilled, Fault> {
    let faces = ctx.flags.hidden.faces.len();
    if !crate::budget::valid_seconds(seconds)
        || slots.as_ref().is_some_and(|slots| slots.len() != faces)
        || images
            .iter()
            .flat_map(|image| &image.faces)
            .any(|&f| f >= faces)
        || request.walk.is_some() != browser.is_some()
    {
        return Err(Error::Invalid("Invalid disk fill request").into());
    }
    let budget = Budget::start(seconds);
    let maps = maps.clone().validated_for(ctx, &budget)?;
    recovery::disk::fill(
        ctx,
        interrupted,
        regions,
        images,
        maps,
        slots,
        &request,
        browser,
        &budget,
    )
}
/// A fill request's route, resolved in one call (`route::resolve`): `options` are the
/// guide, Cleanse Border, hidden-border allowance, prepared rim, surrounding layers,
/// Relax Boundary and a Density request.
pub(crate) fn route(
    ctx: &RegionContext,
    request: route::Request<'_>,
    maps: &MapsInput,
    seconds: Option<f64>,
) -> Result<route::Route, Fault> {
    if !crate::budget::valid_seconds(seconds)
        || !matches!(
            request.mode,
            "RELAX" | "GRID" | "ADAPTIVE" | "CONCENTRIC" | "CONCENTRIC_GRID"
        )
        || !matches!(request.goal, "ORIGINAL" | "FLAT" | "DOME")
    {
        return Err(Error::Invalid("Invalid fill route request").into());
    }
    let budget = Budget::start(seconds);
    let maps = maps.clone().validated_for(ctx, &budget)?;
    let mut detail = None;
    match route::resolve(ctx, &request, &maps, &budget, &mut detail) {
        Ok(route::Resolved { mut route, refused }) => {
            route.refusal = refused.map(Fault::from);
            Ok(route)
        }
        Err(problem) => {
            let mut error = Fault::from(problem);
            // A selection that no route accepts also reports why it was not a band.
            if let Some(detail) = detail.filter(|d| !d.is_empty()) {
                let failure = error.details();
                failure.diagnostic = Some(match failure.diagnostic.take() {
                    Some(own) if !own.is_empty() => format!("{own}\n{detail}"),
                    _ => detail,
                });
            }
            Err(error)
        }
    }
}

/// `images::Image` as Python reads it.
#[pyclass(name = "Image", frozen, skip_from_py_object, module = "_analysis")]
#[derive(Clone)]
pub struct PyImage(pub images::Image);

impl From<images::Image> for PyImage {
    fn from(value: images::Image) -> Self {
        Self(value)
    }
}

#[pymethods]
impl PyImage {
    #[getter]
    fn ring(&self) -> Vec<usize> {
        self.0.ring.clone()
    }
    #[getter]
    fn faces(&self) -> Vec<usize> {
        self.0.faces.clone()
    }
    #[getter]
    fn mask(&self) -> u8 {
        self.0.mask
    }
    #[getter]
    fn selected(&self) -> bool {
        self.0.selected
    }
}
