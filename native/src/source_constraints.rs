//! A source phase owns immutable correspondence maps and cached complete source orbits.
use crate::{
    Point,
    budget::Budget,
    errors::Error,
    region_context::{RegionContext, report},
    source_reflection::SourceReflection,
    vector::{mathutils_length, sub},
};
use pyo3::prelude::*;
use std::{
    collections::{BTreeSet, HashMap},
    sync::{Arc, Mutex},
};
#[cfg(test)]
#[path = "../../tests/native_source_constraints.rs"]
mod tests;
pub(crate) type Maps = Arc<Vec<(usize, Vec<i32>)>>;

/// Ordinary source maps share one domain; -1 denotes an unmatched source vertex.
/// Border capture's empty positional columns have a separate validation contract.
pub(crate) fn validate_maps(
    maps: &[(usize, Vec<i32>)],
    count: usize,
    budget: &Budget,
) -> Result<(), Error> {
    budget.check()?;
    let mut axes = [false; 3];
    for (axis, map) in maps {
        if *axis > 2 || axes[*axis] || map.len() != count {
            return Err(Error::Invalid("Invalid source correspondence columns"));
        }
        axes[*axis] = true;
        for chunk in map.chunks(1024) {
            budget.check()?;
            if chunk
                .iter()
                .any(|&v| v < -1 || v >= 0 && v as usize >= count)
            {
                return Err(Error::Invalid("Invalid source correspondence columns"));
            }
        }
    }
    Ok(())
}
pub(crate) fn belongs_to(owner: &SourceConstraints, ctx: &RegionContext, original: bool) -> bool {
    let (topology, count) = if original {
        let Some(origin) = &ctx.origin else {
            return false;
        };
        (&origin.source, origin.vertices.len())
    } else {
        (&ctx.mesh.topology, ctx.flags.hidden_vertices.len())
    };
    Arc::ptr_eq(topology, &owner.source.mesh.topology)
        && count == owner.source.flags.hidden_vertices.len()
}
pub(crate) fn border_maps(
    py: Python<'_>,
    value: &Bound<'_, PyAny>,
    ctx: &RegionContext,
    original: bool,
    budget: &Budget,
) -> PyResult<Maps> {
    budget.check()?;
    if let Ok(owner) = value.extract::<PyRef<'_, SourceConstraints>>() {
        if !belongs_to(&owner, ctx, original) {
            return Err(Error::Invalid("Border maps belong to another source topology").into());
        }
        return Ok(owner.maps.clone());
    }
    // Raw acquisition also carries the empty-column positional sentinel. Its
    // domain is validated by the border capture against supplied phase metadata.
    let buffers = value.extract::<Vec<(usize, pyo3::buffer::PyBuffer<i32>)>>()?;
    buffers
        .into_iter()
        .map(|(axis, buffer)| {
            budget.check()?;
            Ok((axis, crate::mesh_input::read(py, buffer, 1)?))
        })
        .collect::<PyResult<Vec<_>>>()
        .map(Arc::new)
}
pub(crate) fn originals(
    py: Python<'_>,
    buffer: pyo3::buffer::PyBuffer<i32>,
    ctx: &RegionContext,
) -> PyResult<Arc<Vec<i32>>> {
    if let Some(origin) = &ctx.origin
        && buffer.is_c_contiguous()
        && buffer.shape() == [origin.originals.len()]
        && buffer.buf_ptr().cast_const().cast::<i32>() == origin.originals.as_ptr()
    {
        return Ok(origin.originals.clone());
    }
    crate::mesh_input::read(py, buffer, 1).map(Arc::new)
}
pub(crate) fn vertices(
    py: Python<'_>,
    buffer: pyo3::buffer::PyBuffer<i32>,
    ctx: &RegionContext,
) -> PyResult<Arc<Vec<i32>>> {
    if let Some(origin) = &ctx.origin
        && buffer.is_c_contiguous()
        && buffer.shape() == [origin.vertices.len()]
        && buffer.buf_ptr().cast_const().cast::<i32>() == origin.vertices.as_ptr()
    {
        return Ok(origin.vertices.clone());
    }
    crate::mesh_input::read(py, buffer, 1).map(Arc::new)
}
pub(crate) fn read_maps(
    py: Python<'_>,
    value: &Bound<'_, PyAny>,
    topology: &Arc<crate::mesh_input::Topology>,
    count: usize,
    budget: &Budget,
) -> PyResult<Maps> {
    budget.check()?;
    if let Ok(owner) = value.extract::<PyRef<'_, SourceConstraints>>() {
        if !Arc::ptr_eq(topology, &owner.source.mesh.topology)
            || owner.source.flags.hidden_vertices.len() != count
        {
            return Err(
                Error::Invalid("Correspondence owner belongs to another source topology").into(),
            );
        }
        return Ok(owner.maps.clone());
    }
    let buffers = value.extract::<Vec<(usize, pyo3::buffer::PyBuffer<i32>)>>()?;
    let mut maps = Vec::new();
    for (axis, buffer) in buffers {
        budget.check()?;
        let rows = crate::mesh_input::read(py, buffer, 1)?;
        maps.push((axis, rows));
    }
    validate_maps(&maps, count, budget)?;
    Ok(Arc::new(maps))
}
#[pyclass(frozen)]
pub(crate) struct SourceConstraints {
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
    ) -> Result<(Vec<usize>, BTreeSet<usize>), crate::region_context::Problem> {
        let mut state = self
            .state
            .lock()
            .map_err(|_| Error::Invalid("Poisoned source constraints"))?;
        crate::region_context::adapt::adapt(
            &self.source,
            ring,
            faces,
            &mut state,
            masks,
            false,
            budget,
        )
    }
    pub(crate) fn related_rings(
        &self,
        py: Python<'_>,
        rings: &BTreeSet<BTreeSet<usize>>,
        first: &[usize],
        budget: &Budget,
    ) -> PyResult<bool> {
        self.compute(py, |state| {
            let orbits = first
                .iter()
                .map(|&v| state.orbit(v, budget))
                .collect::<Result<Vec<_>, _>>()?;
            let related: BTreeSet<BTreeSet<_>> = orbits[0]
                .iter()
                .map(|&(_, mask)| {
                    orbits
                        .iter()
                        .map(|orbit| {
                            orbit
                                .iter()
                                .find(|(_, m)| *m == mask)
                                .expect("complete source orbit")
                                .0
                        })
                        .collect()
                })
                .collect();
            Ok(rings.is_subset(&related))
        })
    }
    fn map_buffers(&self) -> Vec<(usize, crate::mesh_input::IndexBuffer)> {
        self.maps
            .iter()
            .enumerate()
            .map(|(column, (axis, _))| {
                (
                    *axis,
                    crate::mesh_input::IndexBuffer::correspondence(self.maps.clone(), column),
                )
            })
            .collect()
    }
    fn phase_owned(
        &self,
        py: Python<'_>,
        phase: &RegionContext,
        originals: pyo3::buffer::PyBuffer<i32>,
        vertices: pyo3::buffer::PyBuffer<i32>,
        seconds: Option<f64>,
    ) -> PyResult<Option<Self>> {
        let budget = Self::budget(seconds)?;
        let Some(origin) = phase.origin.as_ref() else {
            return Ok(None);
        };
        if !Arc::ptr_eq(&origin.source, &self.source.mesh.topology) {
            return Err(
                Error::Invalid("Constraint phase belongs to another source topology").into(),
            );
        }
        // The Phase record is authoritative. Normal publication views share these
        // allocations; explicitly supplied metadata is acquired once instead.
        let acquire =
            |buffer: pyo3::buffer::PyBuffer<i32>, expected: &[i32]| -> PyResult<Option<Vec<i32>>> {
                if buffer.is_c_contiguous()
                    && buffer.shape() == [expected.len()]
                    && buffer.buf_ptr().cast_const().cast::<i32>() == expected.as_ptr()
                {
                    Ok(None)
                } else {
                    crate::mesh_input::read(py, buffer, 1).map(Some)
                }
            };
        let originals = acquire(originals, &origin.originals)?;
        let vertices = acquire(vertices, &origin.vertices)?;
        let originals = originals.as_deref().unwrap_or(&origin.originals);
        let vertices = vertices.as_deref().unwrap_or(&origin.vertices);
        if originals.len() != phase.flags.hidden_vertices.len()
            || vertices.len() != self.source.flags.hidden_vertices.len()
            || originals
                .iter()
                .any(|&v| v < -1 || v >= vertices.len() as i32)
            || vertices
                .iter()
                .any(|&v| v < -1 || v >= originals.len() as i32)
        {
            return Err(Error::Invalid("Invalid supplied phase correspondence rows").into());
        }
        let maps = py.detach(|| {
            self.maps
                .iter()
                .map(|(axis, map)| {
                    budget.check()?;
                    let values = originals
                        .iter()
                        .map(|&old| {
                            if old < 0 {
                                return -1;
                            }
                            let other = map[old as usize];
                            if other < 0 {
                                -1
                            } else {
                                vertices[other as usize]
                            }
                        })
                        .collect();
                    Ok((*axis, values))
                })
                .collect::<Result<Vec<_>, Error>>()
        })?;
        Self::new(phase, py, maps, &budget).map(Some)
    }
    pub(crate) fn new(
        ctx: &RegionContext,
        py: Python<'_>,
        maps: Vec<(usize, Vec<i32>)>,
        budget: &Budget,
    ) -> PyResult<Self> {
        report(
            py,
            crate::region_context::images::validate(ctx, &maps, budget),
        )?;
        let maps = Arc::new(maps);
        Self::from_owned(ctx, maps, budget).map_err(Into::into)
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
            .any(|v| v >= self.source.flags.hidden_vertices.len())
        {
            return Err(Error::Invalid("Constraint row outside source"));
        }
        Ok(())
    }
    fn compute<T: Send>(
        &self,
        py: Python<'_>,
        f: impl FnOnce(&mut SourceReflection) -> Result<T, Error> + Send,
    ) -> PyResult<T> {
        let (result, failed) = py.detach(|| {
            let mut state = match self.state.lock() {
                Ok(state) => state,
                Err(_) => {
                    return (
                        Err(Error::Invalid("Source constraint state was poisoned")),
                        None,
                    );
                }
            };
            state.failed = None;
            let result = f(&mut state);
            (result, state.failed)
        });
        result.map_err(|error| {
            let reflected = matches!(error, Error::Reflection);
            let error = PyErr::from(error);
            if reflected && let Some(root) = failed {
                crate::errors::failure(py, &error)
                    .expect("exception attributes")
                    .source_reflection_vertex = Some(root);
            }
            error
        })
    }
    pub(crate) fn conform_owned(
        &self,
        images: Vec<(Vec<usize>, Vec<usize>, u8)>,
        ring: Vec<usize>,
        masks: Vec<u8>,
        budget: &Budget,
    ) -> Result<
        (
            Option<(crate::region_context::Prepared, Self)>,
            crate::region_conform::RimPhase,
        ),
        crate::region_context::Problem,
    > {
        let replaced = images
            .iter()
            .flat_map(|(_, faces, _)| faces.iter().copied())
            .collect();
        let targets = crate::region_context::images::rim_targets(
            &self.source,
            images
                .into_iter()
                .map(|(ring, _, mask)| (ring, mask))
                .collect(),
        )?;
        let moved = crate::region_conform::run_owned(&self.source, targets, &replaced, budget)?;
        if moved.is_empty() {
            if !masks.is_empty() {
                self.check_ring_owned(ring, masks, HashMap::new(), budget)?;
            }
            return Ok((None, crate::region_conform::RimPhase { moved }));
        }
        let mesh = self.source.mesh.updated(&moved)?;
        let context = self.source.with_mesh(&mesh)?;
        let owner = Self::from_owned(&context, self.maps.clone(), budget)?;
        if !masks.is_empty() {
            owner.check_ring_owned(ring, masks, HashMap::new(), budget)?;
        }
        let points = crate::mesh_input::MeshBuffer::positions(mesh.positions.clone());
        let flags = context
            .flags
            .columns()
            .into_iter()
            .map(|values| crate::mesh_input::MeshBuffer::flags(values.clone()))
            .collect();
        Ok((
            Some(((context, mesh, points, flags), owner)),
            crate::region_conform::RimPhase { moved },
        ))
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
        let mut bad = BTreeSet::new();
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
                }
            }
        }
        if !bad.is_empty() {
            return Err(crate::region_context::Problem::vertices(
                "Fixed mirrored boundaries do not agree in position: the problem vertices are not within tolerance of their mirror images, so no symmetric fill can attach to them. Move them into place or disable mesh symmetry.",
                bad,
            ));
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
fn exact_sum(values: impl IntoIterator<Item = f64>) -> f64 {
    let mut partials: Vec<f64> = Vec::new();
    for mut x in values {
        let mut count = 0;
        for i in 0..partials.len() {
            let mut y = partials[i];
            if x.abs() < y.abs() {
                std::mem::swap(&mut x, &mut y);
            }
            let high = x + y;
            let low = y - (high - x);
            if low != 0. {
                partials[count] = low;
                count += 1;
            }
            x = high;
        }
        partials.truncate(count);
        partials.push(x);
    }
    let mut high = partials.pop().unwrap_or(0.);
    let mut low = 0.;
    while let Some(value) = partials.pop() {
        let previous = high;
        high = previous + value;
        low = value - (high - previous);
        if low != 0. {
            break;
        }
    }
    if let Some(&next) = partials.last()
        && ((low > 0. && next > 0.) || (low < 0. && next < 0.))
    {
        let correction = low * 2.;
        let rounded = high + correction;
        if rounded - high == correction {
            high = rounded;
        }
    }
    if high == 0. { 0. } else { high }
}
#[pymethods]
impl SourceConstraints {
    pub(crate) fn conform_images(
        &self,
        py: Python<'_>,
        images: Vec<(Vec<usize>, Vec<usize>, u8)>,
        ring: Vec<usize>,
        masks: Vec<u8>,
        seconds: Option<f64>,
    ) -> PyResult<(
        Option<(crate::region_context::Prepared, Self)>,
        crate::region_conform::RimPhase,
    )> {
        let budget = Self::budget(seconds)?;
        report(
            py,
            py.detach(|| self.conform_owned(images, ring, masks, &budget)),
        )
    }
    fn maps_view(&self) -> Vec<(usize, crate::mesh_input::IndexBuffer)> {
        self.map_buffers()
    }
    fn adapt_boundary(
        &self,
        py: Python<'_>,
        ring: Vec<usize>,
        faces: BTreeSet<usize>,
        masks: Vec<u8>,
        cleanse: bool,
        seconds: Option<f64>,
    ) -> PyResult<(Vec<usize>, BTreeSet<usize>)> {
        let budget = Self::budget(seconds)?;
        report(
            py,
            py.detach(|| {
                let mut state = self
                    .state
                    .lock()
                    .map_err(|_| Error::Invalid("Poisoned source constraints"))?;
                crate::region_context::adapt::adapt(
                    &self.source,
                    ring,
                    faces,
                    &mut state,
                    &masks,
                    cleanse,
                    &budget,
                )
            }),
        )
    }
    fn phase(
        &self,
        py: Python<'_>,
        phase: &RegionContext,
        originals: pyo3::buffer::PyBuffer<i32>,
        vertices: pyo3::buffer::PyBuffer<i32>,
        seconds: Option<f64>,
    ) -> PyResult<Option<Self>> {
        self.phase_owned(py, phase, originals, vertices, seconds)
    }
    fn orbit(
        &self,
        py: Python<'_>,
        row: usize,
        seconds: Option<f64>,
    ) -> PyResult<Vec<(usize, u8)>> {
        self.rows([row])?;
        let budget = Self::budget(seconds)?;
        self.compute(py, |state| state.orbit(row, &budget))
    }
    pub(crate) fn invariants(
        &self,
        py: Python<'_>,
        ring: Vec<usize>,
        faces: Vec<usize>,
        seconds: Option<f64>,
    ) -> PyResult<crate::area_fit::Correspondence> {
        self.rows(ring.iter().copied())?;
        if ring.is_empty()
            || faces
                .iter()
                .any(|&f| f >= self.source.flags.hidden_faces.len())
        {
            return Err(Error::Invalid("Invalid constraint region").into());
        }
        let budget = Self::budget(seconds)?;
        self.compute(py, |state| {
            let selected =
                crate::circle_coordinates::invariants(&self.source, &ring, &faces, state, &budget)?;
            let mut by_mask: HashMap<_, _> = selected.into_iter().collect();
            Ok(state
                .orbit(ring[0], &budget)?
                .into_iter()
                .filter_map(|(_, m)| by_mask.remove(&m).map(|rows| (m, rows)))
                .collect())
        })
    }
    pub(crate) fn protected(
        &self,
        py: Python<'_>,
        vertices: Vec<usize>,
        seconds: Option<f64>,
    ) -> PyResult<Vec<usize>> {
        self.rows(vertices.iter().copied())?;
        let budget = Self::budget(seconds)?;
        let eligibility = self.source.eligibility(&budget)?;
        self.compute(py, |state| {
            let mut protected = Vec::new();
            for v in vertices {
                if state
                    .orbit(v, &budget)?
                    .iter()
                    .any(|&(v, _)| eligibility.geometry_hidden(v))
                {
                    protected.push(v);
                }
            }
            Ok(protected)
        })
    }
    pub(crate) fn boundary_masks(
        &self,
        py: Python<'_>,
        ring: Vec<usize>,
        seconds: Option<f64>,
    ) -> PyResult<Vec<u8>> {
        self.rows(ring.iter().copied())?;
        let budget = Self::budget(seconds)?;
        if ring.is_empty() {
            return Err(Error::Invalid("Empty constraint border").into());
        }
        self.compute(py, |state| {
            let members: BTreeSet<_> = ring.iter().copied().collect();
            let images: Result<Vec<HashMap<_, _>>, _> = ring
                .iter()
                .map(|&v| {
                    state
                        .orbit(v, &budget)
                        .map(|rows| rows.into_iter().map(|(v, m)| (m, v)).collect())
                })
                .collect();
            let images = images?;
            let masks: Vec<_> = state
                .orbit(ring[0], &budget)?
                .into_iter()
                .map(|(_, m)| m)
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
    pub(crate) fn ring_positions(
        &self,
        py: Python<'_>,
        ring: Vec<usize>,
        initial: HashMap<usize, Point>,
        seconds: Option<f64>,
    ) -> PyResult<Vec<(usize, Point)>> {
        self.rows(ring.iter().copied().chain(initial.keys().copied()))?;
        let budget = Self::budget(seconds)?;
        if ring.is_empty() || initial.values().flatten().any(|v| !v.is_finite()) {
            return Err(Error::Invalid("Invalid constrained border positions").into());
        }
        self.compute(py, |state| {
            let members: BTreeSet<_> = ring.iter().copied().collect();
            let images: Result<Vec<HashMap<_, _>>, _> = ring
                .iter()
                .map(|&v| {
                    state
                        .orbit(v, &budget)
                        .map(|rows| rows.into_iter().map(|(v, m)| (m, v)).collect())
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
                    (v, point)
                })
                .collect())
        })
    }
    pub(crate) fn check_ring(
        &self,
        py: Python<'_>,
        ring: Vec<usize>,
        masks: Vec<u8>,
        initial: HashMap<usize, Point>,
        seconds: Option<f64>,
    ) -> PyResult<()> {
        let budget = Self::budget(seconds)?;
        report(
            py,
            py.detach(|| self.check_ring_owned(ring, masks, initial, &budget)),
        )
    }
    pub(crate) fn project(
        &self,
        py: Python<'_>,
        mut positions: Vec<(usize, Point)>,
        strict: bool,
        checked: bool,
        seconds: Option<f64>,
    ) -> PyResult<Vec<(usize, Point)>> {
        self.rows(positions.iter().map(|p| p.0))?;
        let budget = Self::budget(seconds)?;
        if positions.iter().flat_map(|p| p.1).any(|v| !v.is_finite()) {
            return Err(Error::Invalid("Invalid constraint proposal").into());
        }
        if checked && self.maps.is_empty() {
            return Ok(positions);
        }
        if checked {
            positions.retain(|&(v, p)| mathutils_length(sub(p, self.source.point(v))) > 1e-10);
        }
        crate::circle_finish::source_projection(
            &self.source,
            py,
            self.maps.clone(),
            &mut positions,
            strict,
            &budget,
        )?;
        if checked && !positions.is_empty() {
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
                    let error = crate::errors::SolveError::new_err(
                        "The complete symmetric deformation would cross or collapse an existing face.",
                    );
                    crate::errors::failure(py, &error)?.constraint_rows(py, corners.to_vec())?;
                    return Err(error);
                }
            }
        }
        Ok(positions)
    }
}
