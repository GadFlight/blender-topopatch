// SPDX-License-Identifier: CC0-1.0
//! Own an unmirrored growing-repair neighborhood, proposals, checks and gradient repair.
use super::{Region, repair, suspects, worst_stretch};
use crate::orbits::Failure;
use crate::repair_topology::RepairContext;
use crate::source_reflection::SourceReflection;
use crate::vector::sub;
use crate::{Point, budget::Budget, diffusion::Diffusion, errors::Error, mesh_input::MeshInput};
use pyo3::prelude::*;
use std::collections::{BTreeSet, HashMap, HashSet};

type Moves = Vec<(usize, Point)>;
type Diagnostic = (usize, Vec<Point>, Point, f64);
struct Trial {
    positions: Vec<Point>,
    active: Vec<bool>,
    fixed: Vec<bool>,
    export: Vec<(usize, usize)>,
    faces: Vec<(usize, usize)>,
    worst: f64,
    diagnostic: Option<Diagnostic>,
    edges: Vec<(usize, usize, f64)>,
    validation_faces: Vec<usize>,
    target_fixed: Vec<bool>,
}

#[pyclass]
pub(crate) struct RepairPlan {
    mesh: MeshInput,
    region: Region,
    faces: HashMap<usize, usize>,
    trial: Option<Trial>,
    reflection: Option<SourceReflection>,
    projection_failure: Option<Failure>,
}

impl RepairPlan {
    pub(crate) fn source_owned(
        &mut self,
        maps: impl Into<crate::source_constraints::Maps>,
        context: &RepairContext,
    ) -> PyResult<()> {
        if !context.belongs_to(&self.mesh) {
            return Err(Error::Invalid("Reflection flags do not belong to the repair mesh").into());
        }
        self.reflection = Some(SourceReflection::new(
            maps,
            context.hidden.clone(),
            context.open_rim.clone(),
            crate::reflection::MIRROR_DISTANCE,
            self.mesh.positions.len() / 3,
        )?);
        Ok(())
    }
    pub(crate) fn phase_owned(
        &mut self,
        maps: impl Into<crate::source_constraints::Maps>,
        context: &RepairContext,
        active: Vec<u8>,
        boundary: HashSet<usize>,
    ) -> PyResult<()> {
        if !context.belongs_to(&self.mesh) || active.len() != self.mesh.positions.len() / 3 {
            return Err(Error::Invalid("Invalid retained phase repair correspondence").into());
        }
        let mut reflection = SourceReflection::new(
            maps,
            context.hidden.clone(),
            context.open_rim.clone(),
            crate::reflection::MIRROR_DISTANCE,
            self.mesh.positions.len() / 3,
        )?;
        reflection.phase = Some(crate::source_reflection::PhaseDomain {
            active,
            boundary,
            projected: HashSet::new(),
        });
        self.reflection = Some(reflection);
        Ok(())
    }
    #[allow(clippy::too_many_arguments)]
    fn solve(
        &mut self,
        py: Python<'_>,
        diffusion: &mut Diffusion,
        movable: Vec<usize>,
        targets: Moves,
        protected: Vec<usize>,
        excluded: Vec<usize>,
        seconds: Option<f64>,
    ) -> PyResult<f64> {
        self.trial = None;
        let count = self.mesh.positions.len() / 3;
        if !crate::budget::valid_seconds(seconds)
            || !diffusion.belongs_to(&self.mesh)
            || movable
                .iter()
                .chain(&protected)
                .chain(targets.iter().map(|(v, _)| v))
                .any(|&v| v >= count)
            || excluded
                .iter()
                .any(|&f| f >= self.mesh.topology.offsets.len() - 1)
            || targets
                .iter()
                .any(|(_, p)| p.iter().any(|x| !x.is_finite()))
        {
            return Err(Error::Invalid("Invalid retained repair solve").into());
        }
        let budget = Budget::start(seconds);
        let mesh = &self.mesh;
        let point = |v: usize| mesh.point(v);
        // Concurrent searches may be waiting for Python: hold it only for Python-facing steps.
        let (fixed, target_ids, faces) = py.detach(|| {
            let mut fixed: Moves = protected
                .into_iter()
                .collect::<BTreeSet<_>>()
                .into_iter()
                .map(|v| (v, point(v)))
                .collect();
            let mut indices: HashMap<_, _> = fixed
                .iter()
                .enumerate()
                .map(|(i, (v, _))| (*v, i))
                .collect();
            let target_ids: Vec<_> = targets.iter().map(|&(v, _)| v).collect();
            for (v, p) in targets {
                if let Some(&row) = indices.get(&v) {
                    fixed[row].1 = p;
                } else {
                    indices.insert(v, fixed.len());
                    fixed.push((v, p));
                }
            }
            self.mesh.prepare_neighborhood(&|| budget.check())?;
            let mut faces = BTreeSet::new();
            for v in fixed.iter().map(|(v, _)| v).chain(&movable) {
                budget.check()?;
                faces.extend(self.mesh.vertex_face_rows(*v).iter().map(|&f| f as usize));
            }
            Ok::<_, Error>((fixed, target_ids, faces.into_iter().collect::<Vec<_>>()))
        })?;
        let excluded: HashSet<_> = excluded.into_iter().collect();
        let missing: Vec<_> = faces
            .iter()
            .copied()
            .filter(|f| !self.faces.contains_key(f))
            .collect();
        let (start, _) =
            self.region
                .add_source_faces(py, &self.mesh, missing.clone(), budget.remaining())?;
        self.faces
            .extend(missing.into_iter().enumerate().map(|(i, f)| (f, start + i)));
        for &v in fixed.iter().map(|(v, _)| v).chain(&movable) {
            if !self.region.source_rows.contains_key(&v) {
                let row = self.region.base.len();
                self.region.source_rows.insert(v, row);
                self.region.base.push(point(v));
            }
        }
        diffusion.add_source_rows(movable.clone())?;
        let displacements = fixed.iter().map(|&(v, p)| (v, sub(p, point(v)))).collect();
        let displacement =
            if let Some(reflection) = self.reflection.as_mut().filter(|r| r.phase.is_none()) {
                let groups = reflection.groups(&movable, &budget)?;
                diffusion.solve_reflected(
                    py,
                    movable.clone(),
                    displacements,
                    groups,
                    budget.remaining(),
                )?
            } else {
                diffusion.solve(py, movable.clone(), displacements, budget.remaining())?
            };
        let (positions, active, pinned, target_fixed, export, edges, validation_faces, worst) = py
            .detach(|| -> PyResult<_> {
                let mut positions = self.region.base.clone();
                let mut active = vec![false; positions.len()];
                let mut pinned = active.clone();
                let mut target_fixed = active.clone();
                for v in target_ids {
                    target_fixed[self.region.source_rows[&v]] = true;
                }
                let mut export = Vec::new();
                for (v, p) in fixed {
                    let row = self.region.source_rows[&v];
                    positions[row] = p;
                    active[row] = true;
                    pinned[row] = true;
                    export.push((v, row));
                }
                for (v, delta) in movable.into_iter().zip(displacement) {
                    let row = self.region.source_rows[&v];
                    let base = point(v);
                    positions[row] = std::array::from_fn(|a| base[a] + delta[a] as f32);
                    if positions[row].iter().any(|x| !x.is_finite()) {
                        return Err(Error::Invalid("A moved vertex position is not finite").into());
                    }
                    active[row] = true;
                    export.push((v, row));
                }
                let active_faces: Vec<_> = faces
                    .iter()
                    .filter(|f| !excluded.contains(f))
                    .map(|f| self.faces[f])
                    .collect();
                let validation_faces: Vec<_> = faces.iter().map(|f| self.faces[f]).collect();
                let edges = self.region.active_edges(&active_faces);
                if let Some(reflection) = &mut self.reflection {
                    let sources: Vec<_> = export.iter().map(|&(v, _)| v).collect();
                    reflection.register(&sources, &self.mesh, &budget)?;
                    let mapping: Vec<_> = export
                        .iter()
                        .filter_map(|&(v, row)| {
                            reflection.projection_row(v).map(|orbit| (row, orbit))
                        })
                        .collect();
                    let boundary = reflection.boundary_rows();
                    let (_, failure) = repair::Reflection {
                        orbits: &reflection.orbits,
                        mapping: &mapping,
                        tolerance: reflection.tolerance,
                        boundary: boundary.as_deref(),
                    }
                    .project(&mut positions, &active);
                    self.projection_failure = failure.map(|(code, rows, distance)| {
                        (
                            code,
                            rows.into_iter()
                                .map(|row| reflection.sources[row])
                                .collect(),
                            distance,
                        )
                    });
                }
                budget.check()?;
                let worst = worst_stretch(&positions, &pinned, &edges);
                Ok((
                    positions,
                    active,
                    pinned,
                    target_fixed,
                    export,
                    edges,
                    validation_faces,
                    worst,
                ))
            })?;
        self.trial = Some(Trial {
            positions,
            active,
            fixed: pinned,
            export,
            faces: faces
                .into_iter()
                .filter(|f| !excluded.contains(f))
                .map(|f| (f, self.faces[&f]))
                .collect(),
            worst,
            diagnostic: None,
            edges,
            validation_faces,
            target_fixed,
        });
        Ok(worst)
    }

    fn failure(&mut self, py: Python<'_>, seconds: Option<f64>) -> PyResult<bool> {
        if !crate::budget::valid_seconds(seconds) {
            return Err(Error::Invalid("Invalid retained repair budget").into());
        }
        let trial = self
            .trial
            .as_mut()
            .ok_or(Error::Invalid("No retained repair proposal"))?;
        trial.diagnostic = None;
        py.detach(|| {
            let budget = Budget::start(seconds);
            budget.check()?;
            let rows: Vec<_> = trial.faces.iter().map(|&(_, f)| f).collect();
            let suspects: HashSet<_> = suspects(&self.region, &rows, &trial.positions)
                .into_iter()
                .collect();
            let mut scratch = crate::validation::PolygonCheck::default();
            for &(source, f) in &trial.faces {
                if !suspects.contains(&f) {
                    continue;
                }
                budget.check()?;
                let polygon: Vec<_> = self.region.corners[f]
                    .iter()
                    .map(|&v| trial.positions[v])
                    .collect();
                if !crate::validation::canonical_polygon(
                    &polygon,
                    self.region.normals[f],
                    self.region.areas[f],
                    &mut scratch,
                    &|| budget.check(),
                )? {
                    trial.diagnostic = Some((
                        source,
                        polygon,
                        self.region.normals[f],
                        self.region.areas[f],
                    ));
                    return Ok(true);
                }
            }
            Ok::<_, Error>(false)
        })
        .map_err(Into::into)
    }

    fn repair(&mut self, py: Python<'_>, intrinsic: bool, seconds: Option<f64>) -> PyResult<bool> {
        if !crate::budget::valid_seconds(seconds) {
            return Err(Error::Invalid("Invalid retained repair budget").into());
        }
        let trial = self
            .trial
            .as_mut()
            .ok_or(Error::Invalid("No retained repair proposal"))?;
        py.detach(|| {
            let rows: Vec<_> = trial.faces.iter().map(|&(_, f)| f).collect();
            let valid = if let Some(reflection) = &self.reflection {
                let mapping: Vec<_> = trial
                    .export
                    .iter()
                    .filter_map(|&(v, row)| reflection.projection_row(v).map(|orbit| (row, orbit)))
                    .collect();
                let boundary = reflection.boundary_rows();
                let (valid, failure) = repair::run_projected(
                    &self.region,
                    &rows,
                    &mut trial.positions,
                    &trial.active,
                    &trial.fixed,
                    Some(&repair::Reflection {
                        orbits: &reflection.orbits,
                        mapping: &mapping,
                        tolerance: reflection.tolerance,
                        boundary: boundary.as_deref(),
                    }),
                    intrinsic,
                    seconds,
                )?;
                self.projection_failure = failure.map(|(code, rows, distance)| {
                    (
                        code,
                        rows.into_iter()
                            .map(|row| reflection.sources[row])
                            .collect(),
                        distance,
                    )
                });
                valid
            } else {
                repair::run_projected(
                    &self.region,
                    &rows,
                    &mut trial.positions,
                    &trial.active,
                    &trial.fixed,
                    None,
                    intrinsic,
                    seconds,
                )?
                .0
            };
            if valid {
                trial.worst = worst_stretch(&trial.positions, &trial.fixed, &trial.edges);
            }
            Ok::<_, Error>(valid)
        })
        .map_err(Into::into)
    }

    fn valid(
        &self,
        py: Python<'_>,
        exterior: bool,
        intrinsic: bool,
        seconds: Option<f64>,
    ) -> PyResult<bool> {
        if !crate::budget::valid_seconds(seconds) {
            return Err(Error::Invalid("Invalid retained repair budget").into());
        }
        let trial = self.trial_ref()?;
        let rows = if exterior {
            trial.faces.iter().map(|&(_, f)| f).collect()
        } else {
            trial.validation_faces.clone()
        };
        py.detach(|| {
            self.region.valid_points(
                &rows,
                &trial.positions,
                &trial.target_fixed,
                intrinsic,
                seconds,
            )
        })
        .map_err(Into::into)
    }

    fn trial_ref(&self) -> Result<&Trial, Error> {
        self.trial
            .as_ref()
            .ok_or(Error::Invalid("No retained repair proposal"))
    }
}

#[pymethods]
impl RepairPlan {
    fn reflection_failure(&self) -> Option<Failure> {
        self.projection_failure.clone()
    }

    pub(crate) fn geometry(&self) -> PyResult<Moves> {
        let trial = self.trial_ref()?;
        Ok(trial
            .export
            .iter()
            .map(|&(source, row)| (source, trial.positions[row]))
            .collect())
    }

    /// Why the face a failed repair left invalid fails its check
    /// (`validation::face_damage`), when the repair recorded one.
    fn failed_face(&self) -> PyResult<Option<String>> {
        let Some((_, polygon, normal, area)) = &self.trial_ref()?.diagnostic else {
            return Ok(None);
        };
        Ok(Some(
            crate::validation::face_damage(polygon, *normal, *area, &|| Ok(()))?.ok_or(
                Error::Invalid("Native repair disagreed with its diagnostic predicate"),
            )?,
        ))
    }
}

impl RepairPlan {
    pub(crate) fn new(mesh: &MeshInput) -> Self {
        Self {
            mesh: MeshInput {
                positions: mesh.positions.clone(),
                topology: mesh.topology.clone(),
            },
            region: Region::new(),
            faces: HashMap::new(),
            trial: None,
            reflection: None,
            projection_failure: None,
        }
    }
}

impl RepairPlan {
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn grow(
        &mut self,
        py: Python<'_>,
        diffusion: &mut Diffusion,
        context: &RepairContext,
        targets: Moves,
        mut frontier: Vec<usize>,
        protected: Vec<usize>,
        excluded: Vec<usize>,
        stretch_limit: f64,
        validation: &str,
        initial_layers: usize,
        tolerate_stretch: bool,
        seconds: Option<f64>,
    ) -> PyResult<(usize, f64, &'static str, Vec<usize>)> {
        self.trial = None;
        self.projection_failure = None;
        let count = self.mesh.positions.len() / 3;
        if !crate::budget::valid_seconds(seconds)
            || !diffusion.belongs_to(&self.mesh)
            || !context.belongs_to(&self.mesh)
            || !stretch_limit.is_finite()
            || stretch_limit <= 0.
            || !matches!(validation, "NONE" | "SOURCE" | "EXTERIOR" | "INTRINSIC")
            || targets
                .iter()
                .map(|(v, _)| v)
                .chain(&frontier)
                .chain(&protected)
                .any(|&v| v >= count)
            || excluded
                .iter()
                .any(|&f| f >= self.mesh.topology.offsets.len() - 1)
            || targets
                .iter()
                .any(|(_, p)| p.iter().any(|x| !x.is_finite()))
        {
            return Err(Error::Invalid("Invalid growing repair input").into());
        }
        let budget = Budget::start(seconds);
        budget.check()?;
        // Concurrent searches may be waiting for Python: reflection expansion, layer
        // growth and the movable split run detached.
        let prepared = py.detach(|| -> PyResult<_> {
            let target_rows: HashSet<_> = targets.iter().map(|(v, _)| *v).collect();
            if let Some(reflection) = self.reflection.as_mut().filter(|r| r.phase.is_none()) {
                let roots: Vec<_> = target_rows.iter().copied().collect();
                if reflection.expand(&roots, &budget)? != target_rows {
                    return Ok(None);
                }
            }
            let protected: HashSet<_> =
                if let Some(reflection) = self.reflection.as_mut().filter(|r| r.phase.is_none()) {
                    frontier = reflection.expand(&frontier, &budget)?.into_iter().collect();
                    reflection.expand(&protected, &budget)?
                } else {
                    protected.into_iter().collect()
                };
            let mut vertices = target_rows.clone();
            let mut layers = 0;
            frontier.sort_unstable();
            frontier.dedup();
            for _ in 0..initial_layers {
                frontier = context.next_layer(&frontier, &vertices, &budget)?;
                if frontier.is_empty() {
                    break;
                }
                vertices.extend(&frontier);
                layers += 1;
            }
            Ok(Some((target_rows, protected, vertices, layers)))
        })?;
        let Some((target_rows, protected, mut vertices, mut layers)) = prepared else {
            return Ok((0, 0., "partial_reflection", Vec::new()));
        };
        let mut unchecked: Vec<_> = vertices.iter().copied().collect();
        let mut previous: Option<(f64, usize)> = None;
        let mut stalled = false;
        let mut pinned = HashSet::new();
        enum Step {
            Junctions(Vec<usize>),
            Partial,
            Ready(Vec<usize>, Vec<usize>),
        }
        loop {
            let step = py.detach(|| -> PyResult<_> {
                budget.check()?;
                let junctions = context.junction_rows(&unchecked, &budget)?;
                if !junctions.is_empty() {
                    return Ok(Step::Junctions(junctions));
                }
                if let Some(reflection) = self.reflection.as_mut().filter(|r| r.phase.is_none()) {
                    for &v in &unchecked {
                        if target_rows.contains(&v) {
                            continue;
                        }
                        let orbit = reflection.orbit(v, &budget)?;
                        if orbit.iter().any(|&(v, _)| !context.is_movable(v)) {
                            pinned.extend(orbit.iter().map(|&(v, _)| v));
                        }
                    }
                }
                unchecked.clear();
                let mut fixed: Vec<_> = vertices
                    .iter()
                    .copied()
                    .filter(|v| protected.contains(v) || pinned.contains(v))
                    .collect();
                fixed.sort_unstable();
                let mut movable: Vec<_> = vertices
                    .iter()
                    .copied()
                    .filter(|v| {
                        !protected.contains(v)
                            && !pinned.contains(v)
                            && !target_rows.contains(v)
                            && context.is_movable(*v)
                    })
                    .collect();
                movable.sort_unstable();
                if let Some(reflection) = self.reflection.as_mut().filter(|r| r.phase.is_none()) {
                    let active: HashSet<_> = movable
                        .iter()
                        .chain(&fixed)
                        .chain(&target_rows)
                        .copied()
                        .collect();
                    let rows: Vec<_> = active.iter().copied().collect();
                    if reflection.expand(&rows, &budget)? != active {
                        return Ok(Step::Partial);
                    }
                }
                Ok(Step::Ready(fixed, movable))
            })?;
            let (fixed, movable) = match step {
                Step::Junctions(junctions) => {
                    return Ok((layers, 0., "nonmanifold", junctions));
                }
                Step::Partial => return Ok((layers, 0., "partial_reflection", Vec::new())),
                Step::Ready(fixed, movable) => (fixed, movable),
            };
            let mut worst = self.solve(
                py,
                diffusion,
                movable,
                targets.clone(),
                fixed,
                excluded.clone(),
                budget.remaining(),
            )?;
            if self.projection_failure.is_some() {
                return Ok((layers, worst, "projection", Vec::new()));
            }
            if worst > stretch_limit && previous.is_some_and(|(last, _)| last - worst < last * 0.01)
            {
                stalled = true;
            }
            if stalled && (!tolerate_stretch || worst > 2. * stretch_limit) {
                return Ok((layers, worst, "stretch", Vec::new()));
            }
            let tolerated = stalled && tolerate_stretch;
            let stretch_exceeded = worst > stretch_limit && !tolerated;
            let mut reason = "stalled";
            if !stretch_exceeded {
                let failed = self.failure(py, budget.remaining())?;
                let intrinsic = validation == "INTRINSIC";
                let needs_repair =
                    failed || (intrinsic && !self.valid(py, false, true, budget.remaining())?);
                let repaired = !needs_repair || self.repair(py, intrinsic, budget.remaining())?;
                if self.projection_failure.is_some() {
                    return Ok((layers, worst, "projection", Vec::new()));
                }
                if repaired {
                    worst = self.trial_ref()?.worst;
                    let ceiling = if tolerated {
                        2. * stretch_limit
                    } else {
                        stretch_limit
                    };
                    let validated = worst > ceiling
                        || validation == "NONE"
                        || self.valid(
                            py,
                            validation == "EXTERIOR",
                            validation == "INTRINSIC",
                            budget.remaining(),
                        )?;
                    if worst > ceiling {
                        reason = "repair_stretch";
                    } else if !validated {
                        reason = "validation";
                    } else {
                        return Ok((
                            layers,
                            if worst > stretch_limit { worst } else { 0. },
                            "complete",
                            Vec::new(),
                        ));
                    }
                } else {
                    reason = "repair";
                }
            }
            let mut growth = 1;
            if stretch_exceeded {
                if let Some((last, previous_layers)) = previous
                    && last > worst
                {
                    let per_layer = (last - worst) / (layers - previous_layers) as f64;
                    growth = ((worst - stretch_limit) / per_layer).ceil().clamp(1., 32.) as usize;
                }
                previous = Some((worst, layers));
            }
            let mut added = false;
            for _ in 0..growth {
                frontier = py.detach(|| context.next_layer(&frontier, &vertices, &budget))?;
                if frontier.is_empty() {
                    break;
                }
                vertices.extend(&frontier);
                unchecked.extend(&frontier);
                layers += 1;
                added = true;
            }
            if frontier.is_empty() && !added {
                return Ok((
                    layers,
                    worst,
                    if stretch_exceeded { "stretch" } else { reason },
                    Vec::new(),
                ));
            }
        }
    }

    pub(crate) fn reflection_source(&self) -> Option<usize> {
        self.reflection
            .as_ref()
            .and_then(|reflection| reflection.failed)
    }
}
