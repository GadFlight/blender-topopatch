// SPDX-License-Identifier: CC0-1.0
//! Keep fitted Path targets, fixed-face checks and surrounding repair in the same owner.
use crate::Position;
use crate::orbits::Member;
use crate::py_errors::PyResult;
use crate::{
    Point,
    budget::Budget,
    errors::{Error, Fault},
    path_spline::PathShape,
    region::plan::RepairPlan,
    region_context::Problem,
    vector::{mathutils_length, python_sum, sub},
};
use pyo3::prelude::*;
use std::collections::{BTreeSet, HashMap, HashSet};
use topopatch_mesh::crossings;

/// A completed Path fit, its surrounding repair, and the refusal that skipped smoothing.
pub(crate) struct PathCompletion {
    source: crate::region_context::RegionContext,
    maps: crate::source_constraints::Maps,
    positions: Vec<Position>,
    chain: Vec<usize>,
    damaged: bool,
    worst: f64,
    smoothing_folded: bool,
    smoothing_error: Option<Fault>,
}

/// `PathCompletion` as Python reads it.
#[pyclass(frozen)]
pub(crate) struct PathFinished {
    completed: PathCompletion,
    /// The smoothing refusal's exception, made once so every read returns the same object.
    smoothing_error: Option<Py<PyAny>>,
}

impl<'py> IntoPyObject<'py> for PathCompletion {
    type Target = PathFinished;
    type Output = Bound<'py, PathFinished>;
    type Error = PyErr;

    fn into_pyobject(mut self, py: Python<'py>) -> pyo3::PyResult<Self::Output> {
        let smoothing_error = self
            .smoothing_error
            .take()
            .map(|fault| crate::py_errors::exception(fault).into_value(py).into_any());
        Bound::new(
            py,
            PathFinished {
                completed: self,
                smoothing_error,
            },
        )
    }
}
/// A fitted path checked for publication: its projected positions and its original edges.
#[pyclass(frozen, get_all, skip_from_py_object, module = "_analysis")]
pub(crate) struct CheckedPath {
    pub positions: Vec<crate::py_base::PyPosition>,
    pub edges: Vec<usize>,
}

/// A fitted path's targets prepared for the surrounding repair.
struct Prepared {
    lookup: HashMap<usize, Point>,
    pinned: BTreeSet<usize>,
    initial: usize,
    limit: f64,
    repair: RepairPlan,
    diffusion: crate::diffusion::Diffusion,
}

#[pymethods]
impl PathFinished {
    fn checked(&self, py: Python<'_>, seconds: Option<f64>) -> PyResult<CheckedPath> {
        Ok(py.detach(|| self.completed.checked(seconds))?)
    }
    #[getter]
    fn chain(&self) -> Vec<usize> {
        self.completed.chain.clone()
    }
    #[getter]
    fn damaged(&self) -> bool {
        self.completed.damaged
    }
    #[getter]
    fn worst(&self) -> f64 {
        self.completed.worst
    }
    #[getter]
    fn smoothing_folded(&self) -> bool {
        self.completed.smoothing_folded
    }
    fn positions(&self) -> Vec<crate::py_base::PyPosition> {
        crate::py_base::to_python(&self.completed.positions)
    }
    fn smoothing_error(&self, py: Python<'_>) -> Option<Py<PyAny>> {
        self.smoothing_error
            .as_ref()
            .map(|error| error.clone_ref(py))
    }

    /// See `py_errors::traversed`.
    fn __traverse__(&self, visit: pyo3::PyVisit<'_>) -> Result<(), pyo3::PyTraverseError> {
        visit.call(&self.smoothing_error)
    }
}

impl PathCompletion {
    fn checked(&self, seconds: Option<f64>) -> Result<CheckedPath, Fault> {
        if !crate::budget::valid_seconds(seconds) {
            return Err(Error::Invalid("Invalid Path publication budget").into());
        }
        let budget = Budget::start(seconds);
        let constraints = crate::source_constraints::SourceConstraints::from_owned(
            &self.source,
            self.maps.clone(),
            &budget,
        )?;
        let positions =
            constraints.project_owned(self.positions.clone(), false, true, budget.remaining())?;
        let eligibility = self.source.eligibility(&budget)?;
        let mut reflection = crate::source_reflection::SourceReflection::from_validated(
            self.maps.clone(),
            eligibility.hidden,
            eligibility.open_rim,
            crate::reflection::MIRROR_DISTANCE,
        );
        let paths = (|| {
            let images = self
                .chain
                .iter()
                .map(|&v| reflection.orbit(v, &budget))
                .collect::<Result<Vec<_>, _>>()?;
            let mut original = Vec::with_capacity(self.chain.len().saturating_sub(1));
            for &Member { mask, .. } in &images[0] {
                let path: Vec<_> = images
                    .iter()
                    .map(|orbit| orbit.iter().find(|o| o.mask == mask).unwrap().row)
                    .collect();
                for pair in path.windows(2) {
                    let Some(&edge) = self
                        .source
                        .mesh
                        .vertex_edge_rows(pair[0])
                        .iter()
                        .find(|&&e| self.source.ends(e as usize).contains(&pair[1]))
                    else {
                        return Err(Problem::message(
                            "A mirrored path is missing a corresponding edge.",
                        ));
                    };
                    if mask == 0 {
                        original.push(edge as usize);
                    }
                }
            }
            Ok(original)
        })();
        let edges = paths.map_err(|problem| {
            let mut error = Fault::from(problem);
            if let Some(v) = reflection.failed {
                error.details().source_reflection_vertex = Some(v);
            }
            error
        })?;
        crossings::refuse(&self.source, &positions, &BTreeSet::new(), &budget)?;
        Ok(CheckedPath {
            positions: crate::py_base::to_python(&positions),
            edges,
        })
    }
}

pub(crate) fn complete(
    shape: &PathShape,
    surrounding: usize,
    seconds: Option<f64>,
) -> Result<PathCompletion, Fault> {
    if !crate::budget::valid_seconds(seconds) {
        return Err(Error::Invalid("Invalid fitted Path completion budget").into());
    }
    let budget = Budget::start(seconds);
    let source = &shape.source;
    source.prepare(&budget)?;
    let eligibility = source.eligibility(&budget)?;
    let mut seen = HashSet::new();
    let mut targets: Vec<_> = shape
        .chain
        .iter()
        .copied()
        .zip(shape.goals.iter().copied())
        .filter(|(v, _)| seen.insert(*v))
        .map(|(vertex, point)| Position { vertex, point })
        .collect();
    if shape.constrained {
        crate::circle_finish::source_projection(
            source,
            shape.maps.clone(),
            &mut targets,
            true,
            &budget,
        )?;
    }
    let prepared = (|| -> Result<_, Fault> {
        let lookup: HashMap<_, _> = targets.iter().copied().collect();
        let pinned: BTreeSet<_> = targets
            .iter()
            .flat_map(|p| source.mesh.vertex_face_rows(p.vertex))
            .map(|&f| f as usize)
            .filter(|&f| {
                source
                    .corners(f)
                    .iter()
                    .all(|&v| lookup.contains_key(&(v as usize)))
            })
            .collect();
        let mut problem = BTreeSet::new();
        let mut scratch = crate::validation::PolygonCheck::default();
        for &f in &pinned {
            budget.check()?;
            let original: Vec<_> = source
                .corners(f)
                .iter()
                .map(|&v| source.point(v as usize))
                .collect();
            let proposed: Vec<_> = source
                .corners(f)
                .iter()
                .map(|&v| lookup[&(v as usize)])
                .collect();
            if !crate::validation::canonical_polygon(
                &proposed,
                crate::validation::polygon_normal(&original),
                crate::validation::mathutils_area(&original),
                &mut scratch,
                &|| budget.check(),
            )? {
                problem.extend(source.corners(f).iter().map(|&v| v as usize));
            }
        }
        if !problem.is_empty() {
            return Ok(Err(problem));
        }
        let scale = python_sum(
            shape
                .original
                .windows(2)
                .map(|p| mathutils_length(sub(p[1], p[0]))),
        );
        let goal_length = python_sum(
            shape
                .goals
                .windows(2)
                .map(|p| mathutils_length(sub(p[1], p[0]))),
        );
        // Relax Outward spreads the change over as many rings as the path moves across. Without
        // it nothing around the path moves until a face there would fail.
        let spread = shape
            .chain
            .iter()
            .map(|&v| {
                let edges = source.mesh.vertex_edge_rows(v);
                let length = python_sum(edges.iter().map(|&e| {
                    let [a, b] = source.ends(e as usize);
                    mathutils_length(sub(source.point(b), source.point(a)))
                })) / edges.len() as f64;
                mathutils_length(sub(lookup[&v], source.point(v))) / length.max(scale * 1e-7)
            })
            .fold(0f64, f64::max)
            .ceil() as usize;
        let initial = if surrounding > 0 { spread } else { 0 };
        let limit = 3. * (goal_length / scale).max(1.);
        let mut repair = RepairPlan::new(&source.mesh);
        if !shape.maps.is_empty() {
            repair.source_owned(shape.maps.clone(), &eligibility)?;
        }
        let diffusion = crate::diffusion::Diffusion::new(&source.mesh, scale * 1e-7)?;
        Ok(Ok(Prepared {
            lookup,
            pinned,
            initial,
            limit,
            repair,
            diffusion,
        }))
    })()?;
    let Prepared {
        lookup,
        pinned,
        initial,
        limit,
        mut repair,
        mut diffusion,
    } = match prepared {
        Ok(prepared) => prepared,
        Err(problem) => {
            return Err(Fault::from(Problem::PathFit { message: "The chosen path moves every vertex of a face onto a line or an overlapping curve. That would destroy the face. Show Problem Vertices selects its corners; use Topopatch on this area when its faces need replacing.".into(), vertices: problem.into_iter().collect() }));
        }
    };
    let frontier: BTreeSet<_> = shape.chain.iter().copied().collect();
    let growth = repair.grow(
        &mut diffusion,
        &eligibility,
        targets,
        frontier.iter().copied().collect(),
        Vec::new(),
        pinned.into_iter().collect(),
        limit,
        "SOURCE",
        initial,
        true,
        budget.remaining(),
    )?;
    if growth.outcome != crate::region::plan::Outcome::Complete {
        let mut error = Fault::solve("Retained Path transition did not complete");
        crate::py_errors::IncompleteRepair {
            growth,
            limit,
            owner: repair,
        }
        .attach(error.details());
        return Err(error);
    }
    let mut positions = repair.trial_positions()?;
    budget.check()?;
    let mut smoothing_folded = false;
    let mut smoothing_error = None;
    if surrounding > 0 {
        let smooth = (|| {
            let crate::local_relaxation::border::Captured {
                mut owner,
                ring: rim,
                nearby,
                preserved,
            } = (|| -> Result<_, Problem> {
                let current = source.with_mesh(&source.mesh.updated(&positions)?)?;
                let flags = current.eligibility(&budget)?;
                crate::local_relaxation::border::from_ring(
                    &current,
                    &flags,
                    frontier.clone(),
                    HashSet::new(),
                    surrounding + growth.layers,
                    false,
                    shape.maps.clone(),
                    None,
                    None,
                    BTreeSet::new(),
                    &budget,
                )
            })()?;
            let tolerance = owner.source_tolerance(rim, budget.remaining())?;
            let crate::local_relaxation::border::Finished { moved, failure } = owner.run_source(
                tolerance,
                true,
                nearby,
                preserved.into_iter().collect(),
                budget.remaining(),
            )?;
            if let Some(failure) = failure {
                return Err(crate::region_context::projection(failure));
            }
            let mut smoothed = positions.clone();
            crate::circle_finish::merge(&mut smoothed, moved);
            smoothed
                .retain(|p| source.point(p.vertex) != p.point || lookup.contains_key(&p.vertex));
            let fixed: Vec<_> = lookup.keys().copied().collect();
            let valid =
                crate::region::Region::source_valid(&source.mesh, &smoothed, &fixed, &budget)?;
            Ok::<_, Fault>(valid.then_some(smoothed))
        })();
        match smooth {
            Ok(Some(smoothed)) => positions = smoothed,
            Ok(None) => smoothing_folded = true,
            Err(error) if error.is_refusal() || error.is_timeout() => {
                smoothing_error = Some(error);
            }
            Err(error) => return Err(error),
        }
    }
    Ok(PathCompletion {
        source: source.shared(),
        maps: shape.maps.clone(),
        positions,
        chain: shape.chain.clone(),
        damaged: shape.damaged,
        worst: growth.worst,
        smoothing_folded,
        smoothing_error,
    })
}
