// SPDX-License-Identifier: CC0-1.0
//! Fixed-rim region relaxation owns symmetry preparation and all intermediate coordinates.
use crate::Position;
use crate::{
    budget::Budget,
    errors::{Error, Fault},
    goal_surface::{Patch, across},
    region_context::{Problem, RegionContext, RegionFaces},
    source_constraints::{Maps, SourceConstraints},
};
use pyo3::prelude::*;
use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};

#[pyclass(frozen)]
pub struct Relaxed {
    pub coordinates: Vec<Position>,
    #[pyo3(get)]
    pub conformed: usize,
}
#[pymethods]
impl Relaxed {
    fn positions(&self) -> Vec<crate::py_base::PyPosition> {
        crate::py_base::to_python(&self.coordinates)
    }
}
/// A relaxation with its surroundings: the interior relaxation, the surrounding vertices
/// that moved, a projection failure of the surroundings, and any other refusal of them.
pub(crate) struct Completed<R> {
    pub relaxed: R,
    pub moved: Vec<Position>,
    pub failure: Option<crate::orbits::Failure>,
    pub refusal: Option<Fault>,
}

impl<R> Completed<R> {
    /// The relaxation with its surroundings, or with their refusal.
    pub(crate) fn of(
        relaxed: R,
        surroundings: Result<
            crate::local_relaxation::border::Finished,
            crate::region_context::Problem,
        >,
    ) -> Self {
        match surroundings {
            Ok(crate::local_relaxation::border::Finished { moved, failure }) => Self {
                relaxed,
                moved,
                failure,
                refusal: None,
            },
            Err(problem) => Self {
                relaxed,
                moved: Vec::new(),
                failure: None,
                refusal: Some(problem.into()),
            },
        }
    }
}

/// `Completed` as Python reads it.
#[pyclass(frozen, get_all, module = "_analysis")]
pub(crate) struct Relaxation {
    pub relaxed: Py<PyAny>,
    pub moved: Vec<crate::py_base::PyPosition>,
    pub failure: Option<crate::py_errors::OrbitFailure>,
    pub refusal: Option<Py<PyAny>>,
}

crate::py_errors::traversed!(Relaxation: relaxed, refusal);

impl<'py, R> IntoPyObject<'py> for Completed<R>
where
    R: IntoPyObject<'py>,
    PyErr: From<R::Error>,
{
    type Target = Relaxation;
    type Output = Bound<'py, Relaxation>;
    type Error = PyErr;

    fn into_pyobject(self, py: Python<'py>) -> pyo3::PyResult<Self::Output> {
        use pyo3::BoundObject;
        let relaxed = self.relaxed.into_pyobject(py)?.into_any().unbind();
        Bound::new(
            py,
            Relaxation {
                relaxed,
                moved: crate::py_base::to_python(&self.moved),
                failure: self.failure.map(Into::into),
                refusal: self
                    .refusal
                    .map(|fault| crate::region_context::recovery::exception(py, fault)),
            },
        )
    }
}
/// Where smoothing moved each finished region's vertices. A region that mirrors an earlier
/// one takes that one's result, reflected: smoothing it on its own splits its quads
/// differently and leaves the two sides apart.
struct Smoothed {
    patches: Vec<Patch>,
    finished: Vec<Vec<Position>>,
}

impl Smoothed {
    fn new(regions: &[RegionFaces]) -> Self {
        let patches = regions
            .iter()
            .map(|region| Patch {
                rims: vec![region.ring.clone()],
                faces: region.faces.iter().copied().collect(),
            })
            .collect();
        Self {
            patches,
            finished: Vec::new(),
        }
    }
    /// The next region's result: mirrored when `constraints` relates it to an earlier one,
    /// otherwise from `smooth`.
    fn next(
        &mut self,
        constraints: Option<&SourceConstraints>,
        budget: &Budget,
        smooth: impl FnOnce() -> Result<Vec<Position>, Fault>,
    ) -> Result<&[Position], Fault> {
        let index = self.finished.len();
        let image = match constraints {
            Some(constraints) => constraints.image(&self.patches, index, budget)?,
            None => None,
        };
        let finished = match image {
            Some(image) => self.finished[image.earlier]
                .iter()
                .map(|p| Position::new(image.rows[&p.vertex], across(p.point, image.mask)))
                .collect(),
            None => smooth()?,
        };
        self.finished.push(finished);
        Ok(&self.finished[index])
    }
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn routed(
    source: &RegionContext,
    regions: Vec<RegionFaces>,
    maps: Maps,
    constrained: bool,
    seconds: Option<f64>,
) -> Result<Relaxed, Fault> {
    if !crate::budget::valid_seconds(seconds)
        || regions.iter().any(|RegionFaces { ring, faces }| {
            ring.len() < 3
                || ring
                    .iter()
                    .any(|&v| v >= source.flags.hidden.vertices.len())
                || ring.iter().copied().collect::<HashSet<_>>().len() != ring.len()
                || faces.iter().any(|&f| f >= source.flags.hidden.faces.len())
        })
    {
        return Err(Error::Invalid("Invalid face-stepped relaxation input").into());
    }
    let budget = Budget::start(seconds);
    source.prepare(&budget)?;
    let constraints = SourceConstraints::from_owned(source, maps, &budget)?;
    let rings: BTreeSet<BTreeSet<_>> = regions
        .iter()
        .map(|region| region.ring.iter().copied().collect())
        .collect();
    if rings.len() > 1
        && (!constrained || !constraints.related_rings(&rings, &regions[0].ring, &budget)?)
    {
        let patches: Vec<_> = regions.iter().map(|region| region.faces.clone()).collect();
        return Err(Problem::separate_patches(
            "Select one connected patch, or mirrored copies of it.",
            source.smaller_patches(&patches),
        )
        .into());
    }
    let mut coordinates = BTreeMap::new();
    let mut result = Relaxed {
        coordinates: Vec::new(),
        conformed: 0,
    };
    let mut smoothed = Smoothed::new(&regions);
    for (number, RegionFaces { ring, faces }) in regions.into_iter().enumerate() {
        let finished = (|| -> Result<(), Fault> {
            budget.check()?;
            let vertices: BTreeSet<_> = faces
                .iter()
                .flat_map(|&f| source.corners(f))
                .map(|&v| v as usize)
                .collect();
            let masks = if constrained {
                constraints.boundary_masks(ring.clone(), budget.remaining())?
            } else {
                Vec::new()
            };
            let protected: HashSet<usize> = if constrained {
                constraints
                    .protected(vertices.into_iter().collect(), budget.remaining())?
                    .into_iter()
                    .collect()
            } else {
                let flags = source.eligibility(&budget)?;
                vertices
                    .into_iter()
                    .filter(|&v| flags.geometry_hidden(v))
                    .collect()
            };
            if !protected.is_empty() {
                return Err(source.hidden_contact(protected).into());
            }
            let pairs = if constrained {
                constraints.invariants(
                    ring.clone(),
                    faces.iter().copied().collect(),
                    budget.remaining(),
                )?
            } else {
                Vec::new()
            };
            // The border matches its mirror, but the faces inside do not.
            if pairs.len() != masks.len() {
                return Err(crate::physical_relax::Refusal::NoMirrorMatch.error().into());
            }
            let moved = smoothed.next(constrained.then_some(&constraints), &budget, || {
                crate::disk_input::smooth_region(source, &ring, &faces, &pairs, &protected, &budget)
                    .map(|relaxed| relaxed.coordinates)
            })?;
            coordinates.extend(moved.iter().copied());
            Ok(())
        })();
        if let Err(mut error) = finished {
            error.details().region_number = Some(number + 1);
            return Err(error);
        }
    }
    result.coordinates = coordinates
        .into_iter()
        .map(|(v, p)| Position::new(v, p))
        .collect();
    Ok(result)
}
#[allow(clippy::too_many_arguments)]
pub(crate) fn run(
    source: &RegionContext,
    regions: Vec<RegionFaces>,
    initial: Vec<Position>,
    maps: Maps,
    constrained: bool,
    seconds: Option<f64>,
) -> Result<Relaxed, Fault> {
    if !crate::budget::valid_seconds(seconds)
        || initial
            .iter()
            .any(|p| !p.fits(source.flags.hidden.vertices.len()))
    {
        return Err(Error::Invalid("Invalid fixed-rim relaxation options").into());
    }
    if regions.iter().any(|RegionFaces { ring, faces }| {
        ring.len() < 3
            || ring
                .iter()
                .any(|&v| v >= source.flags.hidden.vertices.len())
            || ring.iter().copied().collect::<HashSet<_>>().len() != ring.len()
            || faces.iter().any(|&f| f >= source.flags.hidden.faces.len())
    }) {
        return Err(Error::Invalid("Invalid fixed-rim relaxation regions").into());
    }
    let budget = Budget::start(seconds);
    let constraints = SourceConstraints::from_owned(source, maps, &budget)?;
    let mut initial: HashMap<_, _> = initial.into_iter().collect();
    let mut coordinates = BTreeMap::new();
    let mut result = Relaxed {
        coordinates: Vec::new(),
        conformed: 0,
    };
    let mut smoothed = Smoothed::new(&regions);
    for (number, RegionFaces { ring, faces }) in regions.into_iter().enumerate() {
        let completed = (|| -> Result<(), Fault> {
            budget.check()?;
            let correspondence = if constrained {
                constraints.invariants(
                    ring.clone(),
                    faces.iter().copied().collect(),
                    budget.remaining(),
                )?
            } else {
                Vec::new()
            };
            let masks: Vec<_> = correspondence.iter().map(|map| map.mask).collect();
            let targets = if masks.is_empty() {
                Vec::new()
            } else {
                constraints.ring_positions(ring.clone(), initial.clone(), budget.remaining())?
            };
            let moved = crate::region_context::report(crate::region_conform::run_owned(
                source, targets, &faces, &budget,
            ))?;
            result.conformed += moved
                .iter()
                .filter(|p| crate::region_conform::aligned(source, p.vertex, p.point))
                .count();
            initial.extend(moved.iter().copied());
            coordinates.extend(moved);
            if constrained {
                constraints.check_ring(
                    ring.clone(),
                    masks.clone(),
                    initial.clone(),
                    budget.remaining(),
                )?;
            }
            source.prepare(&budget)?;
            let vertices: BTreeSet<_> = faces
                .iter()
                .flat_map(|&f| source.corners(f))
                .map(|&v| v as usize)
                .collect();
            let protected: HashSet<_> = if constrained {
                constraints
                    .protected(vertices.into_iter().collect(), budget.remaining())?
                    .into_iter()
                    .collect()
            } else {
                let flags = source.eligibility(&budget)?;
                vertices
                    .into_iter()
                    .filter(|&v| flags.geometry_hidden(v))
                    .collect()
            };
            if !protected.is_empty() {
                return Err(source.hidden_contact(protected).into());
            }
            let finished = smoothed.next(constrained.then_some(&constraints), &budget, || {
                let moved: Vec<_> = initial.iter().map(|(&v, &p)| Position::new(v, p)).collect();
                let context = source.with_mesh(&source.mesh.updated(&moved)?)?;
                crate::disk_input::smooth_region(
                    &context,
                    &ring,
                    &faces,
                    &correspondence,
                    &protected,
                    &budget,
                )
                .map(|relaxed| relaxed.coordinates)
            })?;
            initial.extend(finished.iter().copied());
            coordinates.extend(finished.iter().copied());
            Ok(())
        })();
        if let Err(mut error) = completed {
            let details = error.details();
            details.region_number = Some(number + 1);
            details.conformed = result.conformed;
            return Err(error);
        }
    }
    result.coordinates = coordinates
        .into_iter()
        .map(|(v, p)| Position::new(v, p))
        .collect();
    Ok(result)
}
