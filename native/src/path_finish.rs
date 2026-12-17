// SPDX-License-Identifier: CC0-1.0
//! Keep fitted Path targets, fixed-face checks and surrounding repair in the same owner.
use crate::{
    Point,
    budget::Budget,
    errors::{Error, ReflectionError, SolveError},
    path_spline::PathShape,
    region::plan::RepairPlan,
    region_context::{Problem, report},
    vector::{mathutils_length, python_sum, sub},
};
use pyo3::exceptions::PyTimeoutError;
use pyo3::prelude::*;
use std::collections::{BTreeSet, HashMap, HashSet};

#[pyclass(frozen)]
pub(crate) struct PathFinished {
    source: crate::region_context::RegionContext,
    maps: crate::source_constraints::Maps,
    positions: Vec<(usize, Point)>,
    #[pyo3(get)]
    pub chain: Vec<usize>,
    #[pyo3(get)]
    pub damaged: bool,
    #[pyo3(get)]
    pub worst: f64,
    #[pyo3(get)]
    pub smoothing_folded: bool,
    smoothing_error: Option<PyErr>,
}
type CheckedPath = (Vec<(usize, Point)>, Vec<usize>);

#[pymethods]
impl PathFinished {
    fn checked(&self, py: Python<'_>, seconds: Option<f64>) -> PyResult<CheckedPath> {
        if !crate::budget::valid_seconds(seconds) {
            return Err(Error::Invalid("Invalid Path publication budget").into());
        }
        let budget = Budget::start(seconds);
        let constraints = py.detach(|| {
            crate::source_constraints::SourceConstraints::from_owned(
                &self.source,
                self.maps.clone(),
                &budget,
            )
        })?;
        let positions =
            constraints.project(py, self.positions.clone(), false, true, budget.remaining())?;
        let eligibility = py.detach(|| self.source.eligibility(&budget))?;
        let mut reflection = crate::source_reflection::SourceReflection::from_validated(
            self.maps.clone(),
            eligibility.hidden,
            eligibility.open_rim,
            crate::reflection::MIRROR_DISTANCE,
        );
        let paths = py.detach(|| {
            let images = self
                .chain
                .iter()
                .map(|&v| reflection.orbit(v, &budget))
                .collect::<Result<Vec<_>, _>>()?;
            let mut original = Vec::with_capacity(self.chain.len().saturating_sub(1));
            for &(_, mask) in &images[0] {
                let path: Vec<_> = images
                    .iter()
                    .map(|orbit| orbit.iter().find(|(_, m)| *m == mask).unwrap().0)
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
        });
        let edges = report(py, paths).inspect_err(|error| {
            if let Some(v) = reflection.failed {
                crate::errors::failure(py, error)
                    .expect("exception attributes")
                    .source_reflection_vertex = Some(v);
            }
        })?;
        Ok((positions, edges))
    }
    fn positions(&self) -> Vec<(usize, Point)> {
        self.positions.clone()
    }
    fn smoothing_error(&self, py: Python<'_>) -> Option<Py<PyAny>> {
        self.smoothing_error
            .as_ref()
            .map(|error| error.value(py).clone().into_any().unbind())
    }
}
pub(crate) fn complete(
    shape: &PathShape,
    py: Python<'_>,
    surrounding: usize,
    seconds: Option<f64>,
) -> PyResult<PathFinished> {
    if !crate::budget::valid_seconds(seconds) {
        return Err(Error::Invalid("Invalid fitted Path completion budget").into());
    }
    let budget = Budget::start(seconds);
    let source = &shape.source;
    // Concurrent searches may be waiting for Python: hold it only to build errors.
    let eligibility = py.detach(|| {
        source.prepare(&budget)?;
        source.eligibility(&budget)
    })?;
    let mut seen = HashSet::new();
    let mut targets: Vec<_> = shape
        .chain
        .iter()
        .copied()
        .zip(shape.goals.iter().copied())
        .filter(|(v, _)| seen.insert(*v))
        .collect();
    if shape.constrained {
        crate::circle_finish::source_projection(
            source,
            py,
            shape.maps.clone(),
            &mut targets,
            true,
            &budget,
        )?;
    }
    let prepared = py.detach(|| -> PyResult<_> {
        let lookup: HashMap<_, _> = targets.iter().copied().collect();
        let pinned: BTreeSet<_> = targets
            .iter()
            .flat_map(|&(v, _)| source.mesh.vertex_face_rows(v))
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
        let initial = shape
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
        let limit = 3. * (goal_length / scale).max(1.);
        let mut repair = RepairPlan::new(&source.mesh);
        if !shape.maps.is_empty() {
            repair.source_owned(shape.maps.clone(), &eligibility)?;
        }
        let diffusion = crate::diffusion::Diffusion::new(&source.mesh, scale * 1e-7)?;
        Ok(Ok((lookup, pinned, initial, limit, repair, diffusion)))
    })?;
    let (lookup, pinned, initial, limit, mut repair, mut diffusion) = match prepared {
        Ok(prepared) => prepared,
        Err(problem) => {
            return report(py,Err(Problem::PathFit("The chosen path moves every vertex of a face onto a line or an overlapping curve. That would destroy the face. Show Problem Vertices selects its corners; use Topopatch on this area when its faces need replacing.".into(),problem.into_iter().collect())));
        }
    };
    let frontier: BTreeSet<_> = shape.chain.iter().copied().collect();
    let (layers, worst, outcome, junctions) = repair.grow(
        py,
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
    if outcome != "complete" {
        let error = SolveError::new_err("Retained Path transition did not complete");
        crate::errors::failure(py, &error)?.repair(
            py,
            (layers, worst, outcome, junctions, limit),
            repair,
        )?;
        return Err(error);
    }
    let mut positions = repair.geometry()?;
    budget.check()?;
    let mut smoothing_folded = false;
    let mut smoothing_error = None;
    if surrounding > 0 {
        let smooth = (|| {
            let (mut owner, rim, nearby, preserved) = report(
                py,
                py.detach(|| -> Result<_, Problem> {
                    let current = source.with_mesh(&source.mesh.updated(&positions)?)?;
                    let flags = current.eligibility(&budget)?;
                    let (owner, rim, _, nearby, preserved) =
                        crate::local_relaxation::border::from_ring(
                            &current,
                            &flags,
                            frontier.clone(),
                            HashSet::new(),
                            surrounding + layers,
                            false,
                            shape.maps.clone(),
                            None,
                            None,
                            BTreeSet::new(),
                            &budget,
                        )?;
                    Ok((owner, rim, nearby, preserved))
                }),
            )?;
            let tolerance = owner.source_tolerance(py, rim, budget.remaining())?;
            let (moved, failure) = owner.run_source(
                py,
                tolerance,
                true,
                nearby,
                preserved.into_iter().collect(),
                budget.remaining(),
            )?;
            if let Some(failure) = failure {
                return Err(crate::circle_finish::projection(py, failure));
            }
            let smoothed = py.detach(|| {
                let mut smoothed = positions.clone();
                crate::circle_finish::merge(&mut smoothed, moved);
                smoothed.retain(|&(v, p)| source.point(v) != p || lookup.contains_key(&v));
                smoothed
            });
            let valid = crate::region::Region::source_valid(
                py,
                &source.mesh,
                &smoothed,
                &lookup.keys().copied().collect::<Vec<_>>(),
                &budget,
            )?;
            Ok::<_, PyErr>(valid.then_some(smoothed))
        })();
        match smooth {
            Ok(Some(smoothed)) => positions = smoothed,
            Ok(None) => smoothing_folded = true,
            Err(error)
                if error.is_instance_of::<SolveError>(py)
                    || error.is_instance_of::<ReflectionError>(py)
                    || error.is_instance_of::<PyTimeoutError>(py) =>
            {
                smoothing_error = Some(error);
            }
            Err(error) => return Err(error),
        }
    }
    Ok(PathFinished {
        source: source.shared(),
        maps: shape.maps.clone(),
        positions,
        chain: shape.chain.clone(),
        damaged: shape.damaged,
        worst,
        smoothing_folded,
        smoothing_error,
    })
}
