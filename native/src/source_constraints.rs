// SPDX-License-Identifier: CC0-1.0
//! A source phase owns immutable correspondence maps and cached complete source orbits.
use crate::Position;
use crate::orbits::Member;
use crate::py_errors::PyResult;
use crate::{
    Point,
    budget::Budget,
    errors::{Error, Fault},
    goal_surface::{Image, Patch},
    region_context::RegionContext,
    source_reflection::SourceReflection,
    vector::{mathutils_length, sub},
};
use pyo3::prelude::*;
use std::{
    collections::{BTreeSet, HashMap},
    sync::{Arc, Mutex},
};
pub use topopatch_mesh::source_constraints::*;

impl SourceConstraints {
    pub(crate) fn boundary_masks(
        &self,
        ring: Vec<usize>,
        seconds: Option<f64>,
    ) -> Result<Vec<u8>, Fault> {
        self.rows(ring.iter().copied())?;
        let budget = Self::budget(seconds)?;
        if ring.is_empty() {
            return Err(Error::Invalid("Empty constraint border").into());
        }
        self.compute(|state| {
            let members: BTreeSet<_> = ring.iter().copied().collect();
            let images: Result<Vec<HashMap<_, _>>, _> = ring
                .iter()
                .map(|&v| {
                    state.orbit(v, &budget).map(|rows| {
                        rows.into_iter()
                            .map(|Member { row: v, mask: m }| (m, v))
                            .collect()
                    })
                })
                .collect();
            let images = images?;
            let masks: Vec<_> = state
                .orbit(ring[0], &budget)?
                .into_iter()
                .map(|o| o.mask)
                .filter(|&mask| {
                    mask != 0
                        && images
                            .iter()
                            .map(|image| image[&mask])
                            .collect::<BTreeSet<_>>()
                            == members
                })
                .collect();
            Ok(masks)
        })
    }

    pub(crate) fn check_ring(
        &self,
        ring: Vec<usize>,
        masks: Vec<u8>,
        initial: HashMap<usize, Point>,
        seconds: Option<f64>,
    ) -> Result<(), Fault> {
        let budget = Self::budget(seconds)?;
        Ok(self.check_ring_owned(ring, masks, initial, &budget)?)
    }

    pub(crate) fn invariants(
        &self,
        ring: Vec<usize>,
        faces: Vec<usize>,
        seconds: Option<f64>,
    ) -> Result<crate::area_fit::Correspondence, Fault> {
        self.rows(ring.iter().copied())?;
        if ring.is_empty()
            || faces
                .iter()
                .any(|&f| f >= self.source.flags.hidden.faces.len())
        {
            return Err(Error::Invalid("Invalid constraint region").into());
        }
        let budget = Self::budget(seconds)?;
        self.compute(|state| {
            let selected =
                crate::circle_coordinates::invariants(&self.source, &ring, &faces, state, &budget)?;
            let mut by_mask: HashMap<_, _> =
                selected.into_iter().map(|map| (map.mask, map)).collect();
            Ok(state
                .orbit(ring[0], &budget)?
                .into_iter()
                .filter_map(|Member { mask: m, .. }| by_mask.remove(&m))
                .collect())
        })
    }

    pub(crate) fn protected(
        &self,
        vertices: Vec<usize>,
        seconds: Option<f64>,
    ) -> Result<Vec<usize>, Fault> {
        self.rows(vertices.iter().copied())?;
        let budget = Self::budget(seconds)?;
        let eligibility = self.source.eligibility(&budget)?;
        self.compute(|state| {
            let mut protected = Vec::new();
            for v in vertices {
                if state
                    .orbit(v, &budget)?
                    .iter()
                    .any(|&Member { row: v, .. }| eligibility.geometry_hidden(v))
                {
                    protected.push(v);
                }
            }
            Ok(protected)
        })
    }

    pub(crate) fn ring_positions(
        &self,
        ring: Vec<usize>,
        initial: HashMap<usize, Point>,
        seconds: Option<f64>,
    ) -> Result<Vec<Position>, Fault> {
        self.rows(ring.iter().copied().chain(initial.keys().copied()))?;
        let budget = Self::budget(seconds)?;
        if ring.is_empty() || initial.values().flatten().any(|v| !v.is_finite()) {
            return Err(Error::Invalid("Invalid constrained border positions").into());
        }
        self.compute(|state| {
            let members: BTreeSet<_> = ring.iter().copied().collect();
            let images: Result<Vec<HashMap<_, _>>, _> = ring
                .iter()
                .map(|&v| {
                    state.orbit(v, &budget).map(|rows| {
                        rows.into_iter()
                            .map(|Member { row: v, mask: m }| (m, v))
                            .collect()
                    })
                })
                .collect();
            let images = images?;
            let mut masks: Vec<_> = images[0]
                .keys()
                .copied()
                .filter(|mask| images.iter().all(|image| members.contains(&image[mask])))
                .collect();
            masks.sort_unstable();
            Ok(ring
                .into_iter()
                .zip(images)
                .map(|(v, image)| {
                    let point = std::array::from_fn(|axis| {
                        (exact_sum(masks.iter().map(|&mask| {
                            let other = image[&mask];
                            let p = initial
                                .get(&other)
                                .copied()
                                .unwrap_or_else(|| self.source.point(other));
                            f64::from(p[axis]) * if mask & (1 << axis) != 0 { -1. } else { 1. }
                        })) / masks.len() as f64) as f32
                    });
                    Position::new(v, point)
                })
                .collect())
        })
    }
}
/// One captured mirror axis with a shared view of its partner rows, for Python.
#[pyclass(frozen, get_all, module = "_analysis")]
pub(crate) struct MapView {
    axis: usize,
    rows: Py<crate::mesh_input::IndexBuffer>,
}
/// Python's `batch_arrays.AxisRows`: one mirror axis with its raw int32 partner rows.
#[derive(FromPyObject)]
struct AxisRows {
    axis: usize,
    rows: pyo3::buffer::PyBuffer<i32>,
}
/// Source maps as Python passes them: a correspondence owner's maps with the source they
/// belong to, or raw partner rows, not yet checked against the source they are used with.
#[derive(Clone)]
pub(crate) enum MapsInput {
    Owner {
        maps: Maps,
        topology: Arc<crate::mesh_input::Topology>,
        count: usize,
    },
    Rows(Vec<crate::region_context::AxisMap>),
}
impl MapsInput {
    /// Python's maps argument: a `SourceConstraints` owner, else a list of `AxisRows`.
    pub(crate) fn read(py: Python<'_>, value: &Bound<'_, PyAny>) -> PyResult<Self> {
        if let Ok(owner) = value.extract::<PyRef<'_, SourceConstraints>>() {
            return Ok(Self::of(&owner));
        }
        let buffers = value.extract::<Vec<AxisRows>>()?;
        let mut maps = Vec::new();
        for AxisRows { axis, rows } in buffers {
            let rows = crate::mesh_input::read(py, rows, 1)?;
            maps.push(crate::region_context::AxisMap {
                axis,
                map: crate::region_context::MirrorRows::new(Arc::new(rows)),
            });
        }
        Ok(Self::Rows(maps))
    }
    /// The maps `owner` holds, with the source they belong to.
    pub(crate) fn of(owner: &SourceConstraints) -> Self {
        Self::Owner {
            maps: owner.maps.clone(),
            topology: owner.source.mesh.topology.clone(),
            count: owner.source.flags.hidden.vertices.len(),
        }
    }
    /// The maps, checked against `source`.
    pub(crate) fn validated_for(
        self,
        source: &RegionContext,
        budget: &Budget,
    ) -> Result<Maps, Error> {
        self.validated(
            &source.mesh.topology,
            source.flags.hidden.vertices.len(),
            budget,
        )
    }
    /// The maps, checked against the source of `count` vertices with `topology`.
    pub(crate) fn validated(
        self,
        topology: &Arc<crate::mesh_input::Topology>,
        count: usize,
        budget: &Budget,
    ) -> Result<Maps, Error> {
        budget.check()?;
        match self {
            Self::Owner {
                maps,
                topology: owner,
                count: owned,
            } => {
                if !Arc::ptr_eq(topology, &owner) || owned != count {
                    return Err(Error::Invalid(
                        "Correspondence owner belongs to another source topology",
                    ));
                }
                Ok(maps)
            }
            Self::Rows(maps) => {
                validate_maps(&maps, count, budget)?;
                Ok(Arc::new(maps))
            }
        }
    }
}
#[pyclass(frozen)]
pub struct SourceConstraints {
    pub(crate) source: RegionContext,
    pub(crate) maps: Maps,
    state: Mutex<SourceReflection>,
}
impl SourceConstraints {
    /// An odd rim made even by taking in the smallest adjacent face orbit.
    pub(crate) fn adapt(
        &self,
        ring: Vec<usize>,
        faces: BTreeSet<usize>,
        masks: &[u8],
        budget: &Budget,
    ) -> Result<crate::region_context::RegionFaces, crate::region_context::Problem> {
        let mut state = self
            .state
            .lock()
            .map_err(|_| Error::Invalid("Poisoned source constraints"))?;
        crate::region_context::adapt::adapt(&self.source, ring, faces, &mut state, masks, budget)
    }
    pub(crate) fn related_rings(
        &self,
        rings: &BTreeSet<BTreeSet<usize>>,
        first: &[usize],
        budget: &Budget,
    ) -> Result<bool, Fault> {
        self.compute(|state| {
            let orbits = first
                .iter()
                .map(|&v| state.orbit(v, budget))
                .collect::<Result<Vec<_>, _>>()?;
            let related: BTreeSet<BTreeSet<_>> = orbits[0]
                .iter()
                .map(|&Member { mask, .. }| {
                    orbits
                        .iter()
                        .map(|orbit| {
                            orbit
                                .iter()
                                .find(|o| o.mask == mask)
                                .expect("complete source orbit")
                                .row
                        })
                        .collect()
                })
                .collect();
            Ok(rings.is_subset(&related))
        })
    }
    fn map_views(&self, py: Python<'_>) -> PyResult<Vec<MapView>> {
        self.maps
            .iter()
            .enumerate()
            .map(|(column, entry)| {
                Ok(MapView {
                    axis: entry.axis,
                    rows: Py::new(
                        py,
                        crate::mesh_input::IndexBuffer::correspondence(self.maps.clone(), column),
                    )?,
                })
            })
            .collect()
    }
    pub(crate) fn from_owned(
        ctx: &RegionContext,
        maps: Maps,
        budget: &Budget,
    ) -> Result<Self, Error> {
        let eligibility = ctx.eligibility(budget)?;
        let state = SourceReflection::from_validated(
            maps.clone(),
            eligibility.hidden,
            eligibility.open_rim,
            crate::reflection::MIRROR_DISTANCE,
        );
        Ok(Self {
            source: ctx.shared(),
            maps,
            state: Mutex::new(state),
        })
    }
    fn rows(&self, rows: impl IntoIterator<Item = usize>) -> Result<(), Error> {
        if rows
            .into_iter()
            .any(|v| v >= self.source.flags.hidden.vertices.len())
        {
            return Err(Error::Invalid("Constraint row outside source"));
        }
        Ok(())
    }
    fn compute<T>(
        &self,
        f: impl FnOnce(&mut SourceReflection) -> Result<T, Error>,
    ) -> Result<T, Fault> {
        let mut state = self
            .state
            .lock()
            .map_err(|_| Error::Invalid("Source constraint state was poisoned"))?;
        state.failed = None;
        let result = f(&mut state);
        let failed = state.failed;
        drop(state);
        result.map_err(|error| {
            let reflected = matches!(error, Error::Reflection);
            let mut fault = Fault::from(error);
            if reflected && let Some(root) = failed {
                fault.details().source_reflection_vertex = Some(root);
            }
            fault
        })
    }
    /// How the patch at `index` mirrors an earlier one, if it does.
    pub(crate) fn image(
        &self,
        patches: &[Patch],
        index: usize,
        budget: &Budget,
    ) -> Result<Option<Image>, Fault> {
        self.compute(|state| Image::find(&self.source, state, patches, index, budget))
    }
    /// The vertex `v` reflects to under `mask`, by the captured pairs.
    fn partner(&self, mut v: usize, mask: u8) -> Option<usize> {
        for crate::region_context::AxisMap { axis, map } in self.maps.iter() {
            if mask & (1 << axis) != 0 {
                v = map.at(v)?.partner()?;
            }
        }
        Some(v)
    }
    /// Exact mirrored positions for the vertices inside a self-mirrored region where its
    /// materials meet. The new fill keeps those curves, so they need the rim's treatment.
    fn interface_targets(
        &self,
        ring: &[usize],
        faces: &[usize],
        slots: &[i32],
        masks: &[u8],
    ) -> Vec<Position> {
        let rim: BTreeSet<_> = ring.iter().copied().collect();
        let mut found = std::collections::BTreeMap::<usize, BTreeSet<i32>>::new();
        for &f in faces {
            for &v in self.source.corners(f) {
                found.entry(v as usize).or_default().insert(slots[f]);
            }
        }
        found
            .into_iter()
            .filter(|(v, slots)| slots.len() > 1 && !rim.contains(v))
            .filter_map(|(v, _)| {
                let mut sum = self.source.point(v);
                for &mask in masks {
                    let other = self.source.point(self.partner(v, mask)?);
                    for axis in 0..3 {
                        let sign = if mask & (1 << axis) != 0 { -1. } else { 1. };
                        sum[axis] += sign * other[axis];
                    }
                }
                let inverse = 1. / (masks.len() + 1) as f32;
                Some(Position::new(v, sum.map(|x| x * inverse)))
            })
            .collect()
    }
    /// Place the rim, and with `slots` the curves between materials inside it, on their
    /// exact mirrored positions. The reported count covers the rim.
    pub(crate) fn conform_owned(
        &self,
        images: &[crate::region_context::images::Image],
        ring: Vec<usize>,
        masks: Vec<u8>,
        slots: Option<&[i32]>,
        budget: &Budget,
    ) -> Result<crate::region_conform::ConformedRim, crate::region_context::Problem> {
        use crate::region_conform::{ConformedRim, RimPhase};
        let replaced = images
            .iter()
            .flat_map(|image| image.faces.iter().copied())
            .collect();
        let curves = match (slots, images.first()) {
            (Some(slots), Some(first)) if !masks.is_empty() => {
                self.interface_targets(&ring, &first.faces, slots, &masks)
            }
            _ => Vec::new(),
        };
        let inside: BTreeSet<_> = curves.iter().map(|p| p.vertex).collect();
        let mut targets = crate::region_context::images::rim_targets(&self.source, images)?;
        targets.extend(curves);
        let moved = crate::region_conform::run_owned(&self.source, targets, &replaced, budget)?;
        if moved.is_empty() {
            if !masks.is_empty() {
                self.check_ring_owned(ring, masks, HashMap::new(), budget)?;
            }
            return Ok(ConformedRim {
                prepared: None,
                phase: RimPhase { moved, aligned: 0 },
            });
        }
        let aligned = moved
            .iter()
            .filter(
                |&&Position {
                     vertex: v,
                     point: p,
                 }| {
                    !inside.contains(&v) && crate::region_conform::aligned(&self.source, v, p)
                },
            )
            .count();
        let mesh = self.source.mesh.updated(&moved)?;
        let context = self.source.with_mesh(&mesh)?;
        if !masks.is_empty() {
            Self::from_owned(&context, self.maps.clone(), budget)?.check_ring_owned(
                ring,
                masks,
                HashMap::new(),
                budget,
            )?;
        }
        Ok(ConformedRim {
            prepared: Some(context),
            phase: RimPhase { moved, aligned },
        })
    }
    pub(crate) fn check_ring_owned(
        &self,
        ring: Vec<usize>,
        masks: Vec<u8>,
        initial: HashMap<usize, Point>,
        budget: &Budget,
    ) -> Result<(), crate::region_context::Problem> {
        self.rows(ring.iter().copied().chain(initial.keys().copied()))?;
        if masks.iter().any(|&m| !(1..=7).contains(&m))
            || initial.values().flatten().any(|v| !v.is_finite())
        {
            return Err(Error::Invalid("Invalid fixed mirrored border").into());
        }
        let points: Vec<_> = ring
            .iter()
            .map(|&v| {
                initial
                    .get(&v)
                    .copied()
                    .unwrap_or_else(|| self.source.point(v))
                    .map(f64::from)
            })
            .collect();
        let tree =
            crate::geometric::Node::build(&mut (0..points.len()).collect::<Vec<_>>(), &points, 0);
        /// The first border vertex whose reflection under `mask` lands on no border vertex.
        struct Unmatched {
            vertex: usize,
            mask: u8,
            target: [f64; 3],
        }
        /// The border vertex nearest a reflected target, by squared distance.
        struct Nearest {
            vertex: usize,
            squared: f64,
        }
        let mut bad = BTreeSet::new();
        let mut example = None;
        for mask in masks {
            for (i, &v) in ring.iter().enumerate() {
                budget.check()?;
                let target = std::array::from_fn(|a| {
                    points[i][a] * if mask & (1 << a) != 0 { -1. } else { 1. }
                });
                let mut found = Vec::new();
                if let Some(tree) = &tree {
                    tree.within(
                        &points,
                        target,
                        crate::reflection::MIRROR_DISTANCE * 1.000001,
                        &mut found,
                    );
                }
                if !found.into_iter().any(|row| {
                    let delta = std::array::from_fn(|a| points[row][a] as f32 - target[a] as f32);
                    crate::vector::dot(delta, delta)
                        <= (crate::reflection::MIRROR_DISTANCE as f32).powi(2)
                }) {
                    bad.insert(v);
                    example.get_or_insert(Unmatched {
                        vertex: v,
                        mask,
                        target,
                    });
                }
            }
        }
        if let Some(Unmatched {
            vertex,
            mask,
            target,
        }) = example
        {
            let subject = if bad.len() == 1 {
                "One vertex has".to_owned()
            } else {
                format!("{} vertices have", bad.len())
            };
            let measure = || {
                let mut nearest = Nearest {
                    vertex: 0,
                    squared: f64::INFINITY,
                };
                for (i, &point) in points.iter().enumerate() {
                    if i % 1024 == 0 && budget.expired() {
                        return None;
                    }
                    let delta = crate::vector::sub(point, target);
                    let squared = crate::vector::dot(delta, delta);
                    if squared < nearest.squared {
                        nearest = Nearest {
                            vertex: ring[i],
                            squared,
                        };
                    }
                }
                let axes = ["X", "Y", "Z"]
                    .into_iter()
                    .enumerate()
                    .filter_map(|(axis, name)| (mask & (1 << axis) != 0).then_some(name))
                    .collect::<Vec<_>>()
                    .join(" and ");
                Some(format!(
                    "After reflection across {axes}, vertex {vertex} is {:.6e} mesh units from the nearest border vertex {}. The allowed gap is {:.6e} mesh units.",
                    nearest.squared.sqrt(),
                    nearest.vertex,
                    crate::reflection::MIRROR_DISTANCE
                ))
            };
            return Err(crate::region_context::Problem::Refused {
                message: format!(
                    "{subject} no matching reflected position on the fixed borders. Show Problem Vertices marks where the borders differ. Align the borders or enable Ignore Symmetry."
                ),
                vertices: Some(bad.into_iter().collect()),
                diagnostic: measure(),
            });
        }
        Ok(())
    }
    fn budget(seconds: Option<f64>) -> Result<Budget, Error> {
        if !crate::budget::valid_seconds(seconds) {
            return Err(Error::Invalid("Invalid source constraint budget"));
        }
        let budget = Budget::start(seconds);
        budget.check()?;
        Ok(budget)
    }
}
#[pymethods]
impl SourceConstraints {
    fn maps_view(&self, py: Python<'_>) -> PyResult<Vec<MapView>> {
        self.map_views(py)
    }
    fn project(
        &self,
        py: Python<'_>,
        positions: Vec<crate::py_base::PyPosition>,
        strict: bool,
        checked: bool,
        seconds: Option<f64>,
    ) -> PyResult<Vec<crate::py_base::PyPosition>> {
        let positions = crate::py_base::from_python(positions);
        let projected = py.detach(|| self.project_owned(positions, strict, checked, seconds))?;
        Ok(crate::py_base::to_python(&projected))
    }
}
impl SourceConstraints {
    pub(crate) fn project_owned(
        &self,
        mut positions: Vec<Position>,
        strict: bool,
        checked: bool,
        seconds: Option<f64>,
    ) -> Result<Vec<Position>, Fault> {
        self.rows(positions.iter().map(|p| p.vertex))?;
        let budget = Self::budget(seconds)?;
        if positions
            .iter()
            .flat_map(|p| p.point)
            .any(|v| !v.is_finite())
        {
            return Err(Error::Invalid("Invalid constraint proposal").into());
        }
        if checked && self.maps.is_empty() {
            return Ok(positions);
        }
        if checked {
            positions
                .retain(|p| mathutils_length(sub(p.point, self.source.point(p.vertex))) > 1e-10);
        }
        crate::circle_finish::source_projection(
            &self.source,
            self.maps.clone(),
            &mut positions,
            strict,
            &budget,
        )?;
        if checked
            && !positions.is_empty()
            && let Some(corners) = self.damaged_face(&positions, &budget)?
        {
            let mut fault = Fault::solve(
                "The complete symmetric deformation would cross or collapse an existing face. Enable Ignore Symmetry to move only the selected side.",
            );
            fault.details().constraint_rows = Some(corners);
            return Err(fault);
        }
        Ok(positions)
    }
    /// The corners of the first source face that `positions` leave invalid.
    fn damaged_face(
        &self,
        positions: &[Position],
        budget: &Budget,
    ) -> Result<Option<Vec<i32>>, Error> {
        let lookup: HashMap<_, _> = positions.iter().copied().collect();
        let faces: BTreeSet<_> = lookup
            .keys()
            .flat_map(|&v| {
                self.source
                    .mesh
                    .topology
                    .vertex_faces()
                    .at(v)
                    .iter()
                    .map(|&f| f as usize)
            })
            .collect();
        for f in faces {
            budget.check()?;
            let corners = self.source.corners(f);
            let points: Vec<_> = corners
                .iter()
                .map(|&v| {
                    lookup
                        .get(&(v as usize))
                        .copied()
                        .unwrap_or_else(|| self.source.point(v as usize))
                })
                .collect();
            if !crate::face_checks::valid(&points) {
                return Ok(Some(corners.to_vec()));
            }
        }
        Ok(None)
    }
}
