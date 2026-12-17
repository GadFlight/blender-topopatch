// SPDX-License-Identifier: CC0-1.0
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

impl SourceConstraints {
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
        let eligibility = py.detach(|| self.source.eligibility(&budget))?;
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
}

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
    py.detach(|| validate_maps(&maps, count, budget))?;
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
                    example.get_or_insert((v, mask, target));
                }
            }
        }
        if let Some((vertex, mask, target)) = example {
            let subject = if bad.len() == 1 {
                "One vertex has".to_owned()
            } else {
                format!("{} vertices have", bad.len())
            };
            let measure = || {
                let mut nearest = (0, f64::INFINITY);
                for (i, &point) in points.iter().enumerate() {
                    if i % 1024 == 0 && budget.expired() {
                        return None;
                    }
                    let delta = crate::vector::sub(point, target);
                    let squared = crate::vector::dot(delta, delta);
                    if squared < nearest.1 {
                        nearest = (ring[i], squared);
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
                    nearest.1.sqrt(),
                    nearest.0,
                    crate::reflection::MIRROR_DISTANCE
                ))
            };
            return Err(crate::region_context::Problem::Refused(
                format!(
                    "{subject} no matching reflected position on the fixed borders. Show Problem Vertices marks where the borders differ. Align the borders or enable Ignore Symmetry."
                ),
                Some(bad.into_iter().collect()),
                measure(),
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
    fn maps_view(&self) -> Vec<(usize, crate::mesh_input::IndexBuffer)> {
        self.map_buffers()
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
            py.detach(|| {
                positions.retain(|&(v, p)| mathutils_length(sub(p, self.source.point(v))) > 1e-10)
            });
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
            // Concurrent searches may be waiting for Python: hold it only to build the error.
            let invalid = py.detach(|| -> Result<Option<Vec<i32>>, Error> {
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
            })?;
            if let Some(corners) = invalid {
                let error = crate::errors::SolveError::new_err(
                    "The complete symmetric deformation would cross or collapse an existing face.",
                );
                crate::errors::failure(py, &error)?.constraint_rows(py, corners)?;
                return Err(error);
            }
        }
        Ok(positions)
    }
}
