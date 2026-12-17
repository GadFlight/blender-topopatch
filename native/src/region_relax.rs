// SPDX-License-Identifier: CC0-1.0
//! Fixed-rim region relaxation owns symmetry preparation and all intermediate coordinates.
use crate::{
    Point,
    budget::Budget,
    errors::{Error, SolveError},
    region_context::RegionContext,
    source_constraints::{Maps, SourceConstraints},
};
use pyo3::prelude::*;
use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};

#[cfg(test)]
#[path = "../../tests/native_region_relax.rs"]
mod tests;

#[pyclass(frozen)]
pub(crate) struct Relaxed {
    pub(crate) coordinates: Vec<(usize, Point)>,
    #[pyo3(get)]
    pub(crate) missed: usize,
    #[pyo3(get)]
    pub(crate) outside: usize,
    #[pyo3(get)]
    pub(crate) started: bool,
    #[pyo3(get)]
    pub(crate) conformed: usize,
}
#[pymethods]
impl Relaxed {
    fn positions(&self) -> Vec<(usize, Point)> {
        self.coordinates.clone()
    }
}
impl Relaxed {
    fn add_projection_to(&self, failure: &mut crate::errors::Failure) {
        let (missed, outside) = failure.projection_status.unwrap_or_default();
        failure.projection_status = Some((self.missed + missed, self.outside + outside));
        failure.projection_started |= self.started;
    }
}
/// Relaxed regions with their surroundings: the interior relaxation, the surrounding
/// vertices that moved, a projection failure of the surroundings, and any other refusal
/// of the surroundings.
pub(crate) type Completed = (
    Relaxed,
    Vec<(usize, Point)>,
    Option<crate::orbits::Failure>,
    Option<Py<PyAny>>,
);
#[allow(clippy::too_many_arguments)]
pub(crate) fn routed(
    source: &RegionContext,
    py: Python<'_>,
    regions: Vec<(Vec<usize>, BTreeSet<usize>)>,
    maps: Maps,
    constrained: bool,
    goal: &str,
    seconds: Option<f64>,
) -> PyResult<Relaxed> {
    if !crate::budget::valid_seconds(seconds)
        || !matches!(goal, "FLAT" | "ORIGINAL" | "DOME")
        || regions.iter().any(|(ring, faces)| {
            ring.len() < 3
                || ring
                    .iter()
                    .any(|&v| v >= source.flags.hidden_vertices.len())
                || ring.iter().copied().collect::<HashSet<_>>().len() != ring.len()
                || faces.iter().any(|&f| f >= source.flags.hidden_faces.len())
        })
    {
        return Err(Error::Invalid("Invalid face-stepped relaxation input").into());
    }
    let budget = Budget::start(seconds);
    // Concurrent searches may be waiting for Python: hold it only to build errors.
    let constraints = py.detach(|| {
        source.prepare(&budget)?;
        SourceConstraints::from_owned(source, maps, &budget)
    })?;
    let rings: BTreeSet<BTreeSet<_>> = regions
        .iter()
        .map(|(ring, _)| ring.iter().copied().collect())
        .collect();
    if rings.len() > 1
        && (!constrained || !constraints.related_rings(py, &rings, &regions[0].0, &budget)?)
    {
        return Err(Error::Solve(
            "Select one connected patch, or mirrored copies of it.",
            crate::errors::reason::SEPARATE_PATCHES,
        )
        .into());
    }
    let mut coordinates = BTreeMap::new();
    let mut result = Relaxed {
        coordinates: Vec::new(),
        missed: 0,
        outside: 0,
        started: false,
        conformed: 0,
    };
    for (number, (ring, faces)) in regions.into_iter().enumerate() {
        let finished = (|| {
            budget.check()?;
            let vertices: BTreeSet<_> = py.detach(|| {
                faces
                    .iter()
                    .flat_map(|&f| source.corners(f))
                    .map(|&v| v as usize)
                    .collect()
            });
            let masks = if constrained {
                constraints.boundary_masks(py, ring.clone(), budget.remaining())?
            } else {
                Vec::new()
            };
            let protected: HashSet<usize> = if constrained {
                constraints
                    .protected(py, vertices.into_iter().collect(), budget.remaining())?
                    .into_iter()
                    .collect()
            } else {
                py.detach(|| {
                    let flags = source.eligibility(&budget)?;
                    Ok::<_, Error>(
                        vertices
                            .into_iter()
                            .filter(|&v| flags.geometry_hidden(v))
                            .collect(),
                    )
                })?
            };
            if !protected.is_empty() {
                return Err(SolveError::new_err(crate::region_context::HIDDEN_CONTACT));
            }
            if !faces.is_empty() && goal == "ORIGINAL" {
                return crate::disk_input::smooth_region(
                    source, py, &ring, &faces, &masks, &protected, &budget,
                );
            }
            let disk = crate::disk_input::prepare_routed(
                source,
                py,
                ring,
                faces.into_iter().collect(),
                masks.clone(),
                budget.remaining(),
            )?;
            disk.relax_routed(py, goal, &masks, protected, &budget)
        })();
        match finished {
            Ok(finished) => {
                coordinates.extend(finished.coordinates);
                result.missed += finished.missed;
                result.outside += finished.outside;
                result.started |= finished.started;
            }
            Err(error) => {
                let mut details = crate::errors::failure(py, &error)?;
                details.region_number = Some(number + 1);
                if error.is_instance_of::<SolveError>(py) {
                    result.add_projection_to(&mut details);
                }
                return Err(error);
            }
        }
    }
    result.coordinates = coordinates.into_iter().collect();
    Ok(result)
}
#[allow(clippy::too_many_arguments)]
pub(crate) fn run(
    source: &RegionContext,
    py: Python<'_>,
    regions: Vec<(Vec<usize>, BTreeSet<usize>)>,
    initial: Vec<(usize, Point)>,
    maps: Maps,
    constrained: bool,
    goal: &str,
    surface: Option<&crate::surface_projector::SurfaceProjector>,
    seconds: Option<f64>,
) -> PyResult<Relaxed> {
    if !crate::budget::valid_seconds(seconds)
        || initial.iter().any(|(v, p)| {
            *v >= source.flags.hidden_vertices.len() || p.iter().any(|v| !v.is_finite())
        })
    {
        return Err(Error::Invalid("Invalid fixed-rim relaxation options").into());
    }
    if regions.iter().any(|(ring, faces)| {
        ring.len() < 3
            || ring
                .iter()
                .any(|&v| v >= source.flags.hidden_vertices.len())
            || ring.iter().copied().collect::<HashSet<_>>().len() != ring.len()
            || faces.iter().any(|&f| f >= source.flags.hidden_faces.len())
    }) {
        return Err(Error::Invalid("Invalid fixed-rim relaxation regions").into());
    }
    let budget = Budget::start(seconds);
    let constraints = py.detach(|| SourceConstraints::from_owned(source, maps, &budget))?;
    let mut initial: HashMap<_, _> = initial.into_iter().collect();
    let mut coordinates = BTreeMap::new();
    let mut result = Relaxed {
        coordinates: Vec::new(),
        missed: 0,
        outside: 0,
        started: false,
        conformed: 0,
    };
    for (number, (ring, faces)) in regions.into_iter().enumerate() {
        let completed = (|| {
            budget.check()?;
            let correspondence = if constrained {
                constraints.invariants(
                    py,
                    ring.clone(),
                    faces.iter().copied().collect(),
                    budget.remaining(),
                )?
            } else {
                Vec::new()
            };
            let masks: Vec<_> = correspondence.iter().map(|(m, _)| *m).collect();
            let targets = if masks.is_empty() {
                Vec::new()
            } else {
                constraints.ring_positions(py, ring.clone(), initial.clone(), budget.remaining())?
            };
            let moved = crate::region_conform::run(source, py, targets, &faces, &budget)?;
            result.conformed += moved.len();
            initial.extend(moved.iter().copied());
            coordinates.extend(moved);
            if constrained {
                constraints.check_ring(
                    py,
                    ring.clone(),
                    masks.clone(),
                    initial.clone(),
                    budget.remaining(),
                )?;
            }
            let vertices: BTreeSet<_> = py.detach(|| {
                source.prepare(&budget)?;
                Ok::<_, Error>(
                    faces
                        .iter()
                        .flat_map(|&f| source.corners(f))
                        .map(|&v| v as usize)
                        .collect(),
                )
            })?;
            let protected: HashSet<_> = if constrained {
                constraints
                    .protected(py, vertices.into_iter().collect(), budget.remaining())?
                    .into_iter()
                    .collect()
            } else {
                py.detach(|| {
                    let flags = source.eligibility(&budget)?;
                    Ok::<_, Error>(
                        vertices
                            .into_iter()
                            .filter(|&v| flags.geometry_hidden(v))
                            .collect(),
                    )
                })?
            };
            if !protected.is_empty() {
                return Err(SolveError::new_err(crate::region_context::HIDDEN_CONTACT));
            }
            let prepare = || {
                crate::disk_input::prepare(
                    source,
                    py,
                    ring.clone(),
                    faces.iter().copied().collect(),
                    initial.iter().map(|(&v, &p)| (v, p)).collect(),
                    masks.clone(),
                    goal,
                    false,
                    None,
                    budget.remaining(),
                    &[],
                )
            };
            let finished = if !faces.is_empty()
                && goal == "ORIGINAL"
                && surface.is_none_or(|s| s.full_reach())
            {
                let context = py.detach(|| {
                    let moved: Vec<_> = initial.iter().map(|(&v, &p)| (v, p)).collect();
                    source.with_mesh(&source.mesh.updated(&moved)?)
                })?;
                crate::disk_input::smooth_region(
                    &context, py, &ring, &faces, &masks, &protected, &budget,
                )?
            } else {
                prepare()?.relax_prepared(py, goal, &masks, protected, surface, &budget)?
            };
            initial.extend(finished.coordinates.iter().copied());
            coordinates.extend(finished.coordinates);
            result.missed += finished.missed;
            result.outside += finished.outside;
            result.started |= finished.started;
            Ok::<_, PyErr>(())
        })();
        if let Err(error) = completed {
            let mut details = crate::errors::failure(py, &error)?;
            details.region_number = Some(number + 1);
            result.add_projection_to(&mut details);
            details.conformed = result.conformed;
            return Err(error);
        }
    }
    result.coordinates = coordinates.into_iter().collect();
    Ok(result)
}
