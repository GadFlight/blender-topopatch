// SPDX-License-Identifier: CC0-1.0
//! Own an unmirrored growing-repair neighborhood, proposals, checks and gradient repair.
use super::{Region, repair, suspects, worst_stretch};
use crate::Position;
use crate::orbits::Failure;
use crate::orbits::Member;
use crate::py_errors::PyResult;
use crate::repair_topology::RepairContext;
use crate::source_reflection::SourceReflection;
use crate::vector::sub;
use crate::{
    Point,
    budget::Budget,
    diffusion::Diffusion,
    errors::{Error, Fault},
    mesh_input::MeshInput,
};
use pyo3::prelude::*;
use std::collections::{BTreeSet, HashMap, HashSet};

/// How a growing repair ended. Python reads it as its name (`NativeRepairFailure.kind`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Outcome {
    Complete,
    PartialReflection,
    Nonmanifold,
    Projection,
    Stretch,
    Stalled,
    RepairStretch,
    Validation,
    Repair,
}

impl Outcome {
    pub(crate) fn name(self) -> &'static str {
        match self {
            Self::Complete => "complete",
            Self::PartialReflection => "partial_reflection",
            Self::Nonmanifold => "nonmanifold",
            Self::Projection => "projection",
            Self::Stretch => "stretch",
            Self::Stalled => "stalled",
            Self::RepairStretch => "repair_stretch",
            Self::Validation => "validation",
            Self::Repair => "repair",
        }
    }
}

/// A growing repair's result: the layers it grew, its worst edge stretch (0 when that is
/// within the limit), how it ended, and the junction vertices a non-manifold end names.
pub(crate) struct Growth {
    pub(crate) layers: usize,
    pub(crate) worst: f64,
    pub(crate) outcome: Outcome,
    pub(crate) junctions: Vec<usize>,
}

impl Growth {
    fn ended(layers: usize, worst: f64, outcome: Outcome) -> Self {
        Self {
            layers,
            worst,
            outcome,
            junctions: Vec::new(),
        }
    }
}
/// A source element and its row in the repair region.
#[derive(Clone, Copy)]
struct SourceRow {
    source: usize,
    row: usize,
}

struct Trial {
    positions: Vec<Point>,
    active: Vec<bool>,
    fixed: Vec<bool>,
    /// Source vertices with their region rows.
    export: Vec<SourceRow>,
    /// Source faces with their region rows.
    faces: Vec<SourceRow>,
    worst: f64,
    /// The face a failed repair left invalid, as its check reads it.
    diagnostic: Option<crate::errors::CheckedFace>,
    edges: Vec<super::RestEdge>,
    validation_faces: Vec<usize>,
    target_fixed: Vec<bool>,
}

/// A solve's fixed vertices with their positions, the vertices with targets, and the
/// source faces around the fixed and movable vertices.
struct Anchored {
    fixed: Vec<Position>,
    target_ids: Vec<usize>,
    faces: Vec<usize>,
}

/// A solved proposal before it is retained as the trial.
struct Proposal {
    positions: Vec<Point>,
    active: Vec<bool>,
    pinned: Vec<bool>,
    target_fixed: Vec<bool>,
    export: Vec<SourceRow>,
    edges: Vec<super::RestEdge>,
    validation_faces: Vec<usize>,
    worst: f64,
}

/// A growing repair's starting state: the target vertices, the protected vertices, the
/// vertices taken in and the layers grown.
struct Seeded {
    target_rows: HashSet<usize>,
    protected: HashSet<usize>,
    vertices: HashSet<usize>,
    layers: usize,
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
        maps: crate::source_constraints::Maps,
        context: &RepairContext,
    ) -> Result<(), Fault> {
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
    #[allow(clippy::too_many_arguments)]
    fn solve(
        &mut self,
        diffusion: &mut Diffusion,
        movable: Vec<usize>,
        targets: Vec<Position>,
        protected: Vec<usize>,
        excluded: Vec<usize>,
        seconds: Option<f64>,
    ) -> Result<f64, Fault> {
        self.trial = None;
        let count = self.mesh.positions.len() / 3;
        if !crate::budget::valid_seconds(seconds)
            || !diffusion.belongs_to(&self.mesh)
            || movable
                .iter()
                .chain(&protected)
                .chain(targets.iter().map(|p| &p.vertex))
                .any(|&v| v >= count)
            || excluded
                .iter()
                .any(|&f| f >= self.mesh.topology.offsets.len() - 1)
            || targets
                .iter()
                .any(|p| p.point.iter().any(|x| !x.is_finite()))
        {
            return Err(Error::Invalid("Invalid retained repair solve").into());
        }
        let budget = Budget::start(seconds);
        let mesh = &self.mesh;
        let point = |v: usize| mesh.point(v);
        let Anchored {
            fixed,
            target_ids,
            faces,
        } = {
            let mut fixed: Vec<Position> = protected
                .into_iter()
                .collect::<BTreeSet<_>>()
                .into_iter()
                .map(|v| Position::new(v, point(v)))
                .collect();
            let mut indices: HashMap<_, _> = fixed
                .iter()
                .enumerate()
                .map(|(i, p)| (p.vertex, i))
                .collect();
            let target_ids: Vec<_> = targets.iter().map(|p| p.vertex).collect();
            for target in targets {
                if let Some(&row) = indices.get(&target.vertex) {
                    fixed[row].point = target.point;
                } else {
                    indices.insert(target.vertex, fixed.len());
                    fixed.push(target);
                }
            }
            self.mesh.prepare_neighborhood(&|| budget.check())?;
            let mut faces = BTreeSet::new();
            for v in fixed.iter().map(|p| &p.vertex).chain(&movable) {
                budget.check()?;
                faces.extend(self.mesh.vertex_face_rows(*v).iter().map(|&f| f as usize));
            }
            Anchored {
                fixed,
                target_ids,
                faces: faces.into_iter().collect(),
            }
        };
        let excluded: HashSet<_> = excluded.into_iter().collect();
        let missing: Vec<_> = faces
            .iter()
            .copied()
            .filter(|f| !self.faces.contains_key(f))
            .collect();
        let start =
            self.region
                .add_source_faces(&self.mesh, missing.clone(), budget.remaining())?;
        self.faces
            .extend(missing.into_iter().enumerate().map(|(i, f)| (f, start + i)));
        for &v in fixed.iter().map(|p| &p.vertex).chain(&movable) {
            if !self.region.source_rows.contains_key(&v) {
                let row = self.region.base.len();
                self.region.source_rows.insert(v, row);
                self.region.base.push(point(v));
            }
        }
        diffusion.add_source_rows(movable.clone())?;
        let displacements = fixed
            .iter()
            .map(|p| Position::new(p.vertex, sub(p.point, point(p.vertex))))
            .collect();
        let displacement = if let Some(reflection) = self.reflection.as_mut() {
            let groups = reflection.groups(&movable, &budget)?;
            diffusion.solve_reflected(movable.clone(), displacements, groups, budget.remaining())?
        } else {
            diffusion.solve(movable.clone(), displacements, budget.remaining())?
        };
        let Proposal {
            positions,
            active,
            pinned,
            target_fixed,
            export,
            edges,
            validation_faces,
            worst,
        } = {
            let mut positions = self.region.base.clone();
            let mut active = vec![false; positions.len()];
            let mut pinned = active.clone();
            let mut target_fixed = active.clone();
            for v in target_ids {
                target_fixed[self.region.source_rows[&v]] = true;
            }
            let mut export = Vec::new();
            for Position {
                vertex: v,
                point: p,
            } in fixed
            {
                let row = self.region.source_rows[&v];
                positions[row] = p;
                active[row] = true;
                pinned[row] = true;
                export.push(SourceRow { source: v, row });
            }
            for (v, delta) in movable.into_iter().zip(displacement) {
                let row = self.region.source_rows[&v];
                let base = point(v);
                positions[row] = std::array::from_fn(|a| base[a] + delta[a] as f32);
                if positions[row].iter().any(|x| !x.is_finite()) {
                    return Err(Error::Invalid("A moved vertex position is not finite").into());
                }
                active[row] = true;
                export.push(SourceRow { source: v, row });
            }
            let active_faces: Vec<_> = faces
                .iter()
                .filter(|f| !excluded.contains(f))
                .map(|f| self.faces[f])
                .collect();
            let validation_faces: Vec<_> = faces.iter().map(|f| self.faces[f]).collect();
            let edges = self.region.active_edges(&active_faces);
            if let Some(reflection) = &mut self.reflection {
                let sources: Vec<_> = export.iter().map(|exported| exported.source).collect();
                reflection.register(&sources, &self.mesh, &budget)?;
                let mapping: Vec<_> = export
                    .iter()
                    .filter_map(|&SourceRow { source, row }| {
                        reflection
                            .projection_row(source)
                            .map(|orbit| repair::OrbitRow { row, orbit })
                    })
                    .collect();
                let projected = repair::Reflection {
                    orbits: &reflection.orbits,
                    mapping: &mapping,
                    tolerance: reflection.tolerance,
                }
                .project(&mut positions, &active);
                self.projection_failure = projected
                    .err()
                    .map(|failure| failure.mapped(|row| reflection.sources[row]));
            }
            budget.check()?;
            let worst = worst_stretch(&positions, &pinned, &edges);
            Proposal {
                positions,
                active,
                pinned,
                target_fixed,
                export,
                edges,
                validation_faces,
                worst,
            }
        };
        self.trial = Some(Trial {
            positions,
            active,
            fixed: pinned,
            export,
            faces: faces
                .into_iter()
                .filter(|f| !excluded.contains(f))
                .map(|f| SourceRow {
                    source: f,
                    row: self.faces[&f],
                })
                .collect(),
            worst,
            diagnostic: None,
            edges,
            validation_faces,
            target_fixed,
        });
        Ok(worst)
    }

    fn failure(&mut self, seconds: Option<f64>) -> Result<bool, Fault> {
        if !crate::budget::valid_seconds(seconds) {
            return Err(Error::Invalid("Invalid retained repair budget").into());
        }
        let trial = self
            .trial
            .as_mut()
            .ok_or(Error::Invalid("No retained repair proposal"))?;
        trial.diagnostic = None;
        let budget = Budget::start(seconds);
        budget.check()?;
        let rows: Vec<_> = trial.faces.iter().map(|face| face.row).collect();
        let suspects: HashSet<_> = suspects(&self.region, &rows, &trial.positions)
            .into_iter()
            .collect();
        let mut scratch = crate::validation::PolygonCheck::default();
        for &SourceRow { row: f, .. } in &trial.faces {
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
                trial.diagnostic = Some(crate::errors::CheckedFace {
                    points: polygon,
                    normal: self.region.normals[f],
                    area: self.region.areas[f],
                });
                return Ok(true);
            }
        }
        Ok(false)
    }

    fn repair(&mut self, intrinsic: bool, seconds: Option<f64>) -> Result<bool, Fault> {
        if !crate::budget::valid_seconds(seconds) {
            return Err(Error::Invalid("Invalid retained repair budget").into());
        }
        let trial = self
            .trial
            .as_mut()
            .ok_or(Error::Invalid("No retained repair proposal"))?;
        let rows: Vec<_> = trial.faces.iter().map(|face| face.row).collect();
        let valid = if let Some(reflection) = &self.reflection {
            let mapping: Vec<_> = trial
                .export
                .iter()
                .filter_map(|&SourceRow { source, row }| {
                    reflection
                        .projection_row(source)
                        .map(|orbit| repair::OrbitRow { row, orbit })
                })
                .collect();
            let swept = repair::run_projected(
                &self.region,
                &rows,
                &mut trial.positions,
                &trial.active,
                &trial.fixed,
                Some(&repair::Reflection {
                    orbits: &reflection.orbits,
                    mapping: &mapping,
                    tolerance: reflection.tolerance,
                }),
                intrinsic,
                seconds,
            )?;
            let valid = matches!(swept, repair::Swept::Valid);
            if let repair::Swept::Projection(failure) = swept {
                self.projection_failure = Some(failure.mapped(|row| reflection.sources[row]));
            }
            valid
        } else {
            matches!(
                repair::run_projected(
                    &self.region,
                    &rows,
                    &mut trial.positions,
                    &trial.active,
                    &trial.fixed,
                    None,
                    intrinsic,
                    seconds,
                )?,
                repair::Swept::Valid
            )
        };
        if valid {
            trial.worst = worst_stretch(&trial.positions, &trial.fixed, &trial.edges);
        }
        Ok(valid)
    }

    fn valid(&self, exterior: bool, intrinsic: bool, seconds: Option<f64>) -> Result<bool, Error> {
        if !crate::budget::valid_seconds(seconds) {
            return Err(Error::Invalid("Invalid retained repair budget"));
        }
        let trial = self.trial_ref()?;
        let rows = if exterior {
            trial.faces.iter().map(|face| face.row).collect()
        } else {
            trial.validation_faces.clone()
        };
        self.region.valid_points(
            &rows,
            &trial.positions,
            &trial.target_fixed,
            intrinsic,
            seconds,
        )
    }

    /// The retained proposal's source vertices with their positions.
    pub(crate) fn trial_positions(&self) -> Result<Vec<Position>, Error> {
        let trial = self.trial_ref()?;
        Ok(trial
            .export
            .iter()
            .map(|&SourceRow { source, row }| Position::new(source, trial.positions[row]))
            .collect())
    }

    fn trial_ref(&self) -> Result<&Trial, Error> {
        self.trial
            .as_ref()
            .ok_or(Error::Invalid("No retained repair proposal"))
    }
}

#[pymethods]
impl RepairPlan {
    fn reflection_failure(&self) -> Option<crate::py_errors::OrbitFailure> {
        self.projection_failure.clone().map(Into::into)
    }

    fn geometry(&self) -> PyResult<Vec<crate::py_base::PyPosition>> {
        Ok(crate::py_base::to_python(&self.trial_positions()?))
    }

    /// Why the face a failed repair left invalid fails its check
    /// (`validation::face_damage`), when the repair recorded one.
    fn failed_face(&self) -> PyResult<Option<String>> {
        let Some(crate::errors::CheckedFace {
            points,
            normal,
            area,
        }) = &self.trial_ref()?.diagnostic
        else {
            return Ok(None);
        };
        Ok(Some(
            crate::validation::face_damage(points, *normal, *area, &|| Ok(()))?.ok_or(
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
        diffusion: &mut Diffusion,
        context: &RepairContext,
        targets: Vec<Position>,
        mut frontier: Vec<usize>,
        protected: Vec<usize>,
        excluded: Vec<usize>,
        stretch_limit: f64,
        validation: &str,
        initial_layers: usize,
        tolerate_stretch: bool,
        seconds: Option<f64>,
    ) -> Result<Growth, Fault> {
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
                .map(|p| &p.vertex)
                .chain(&frontier)
                .chain(&protected)
                .any(|&v| v >= count)
            || excluded
                .iter()
                .any(|&f| f >= self.mesh.topology.offsets.len() - 1)
            || targets
                .iter()
                .any(|p| p.point.iter().any(|x| !x.is_finite()))
        {
            return Err(Error::Invalid("Invalid growing repair input").into());
        }
        let budget = Budget::start(seconds);
        budget.check()?;
        let prepared = 'prepared: {
            let target_rows: HashSet<_> = targets.iter().map(|p| p.vertex).collect();
            if let Some(reflection) = self.reflection.as_mut() {
                let roots: Vec<_> = target_rows.iter().copied().collect();
                if reflection.expand(&roots, &budget)? != target_rows {
                    break 'prepared None;
                }
            }
            let protected: HashSet<_> = if let Some(reflection) = self.reflection.as_mut() {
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
            Some(Seeded {
                target_rows,
                protected,
                vertices,
                layers,
            })
        };
        let Some(Seeded {
            target_rows,
            protected,
            mut vertices,
            mut layers,
        }) = prepared
        else {
            return Ok(Growth::ended(0, 0., Outcome::PartialReflection));
        };
        let mut unchecked: Vec<_> = vertices.iter().copied().collect();
        /// The worst stretch at the last layer count that exceeded the limit.
        #[derive(Clone, Copy)]
        struct Previous {
            worst: f64,
            layers: usize,
        }
        let mut previous: Option<Previous> = None;
        let mut stalled = false;
        let mut pinned = HashSet::new();
        enum Step {
            Junctions(Vec<usize>),
            Partial,
            Ready {
                fixed: Vec<usize>,
                movable: Vec<usize>,
            },
        }
        loop {
            let step = 'step: {
                budget.check()?;
                let junctions = context.junction_rows(&unchecked, &budget)?;
                if !junctions.is_empty() {
                    break 'step Step::Junctions(junctions);
                }
                if let Some(reflection) = self.reflection.as_mut() {
                    for &v in &unchecked {
                        if target_rows.contains(&v) {
                            continue;
                        }
                        let orbit = reflection.orbit(v, &budget)?;
                        if orbit
                            .iter()
                            .any(|&Member { row: v, .. }| !context.is_movable(v))
                        {
                            pinned.extend(orbit.iter().map(|&Member { row: v, .. }| v));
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
                if let Some(reflection) = self.reflection.as_mut() {
                    let active: HashSet<_> = movable
                        .iter()
                        .chain(&fixed)
                        .chain(&target_rows)
                        .copied()
                        .collect();
                    let rows: Vec<_> = active.iter().copied().collect();
                    if reflection.expand(&rows, &budget)? != active {
                        break 'step Step::Partial;
                    }
                }
                Step::Ready { fixed, movable }
            };
            let Step::Ready { fixed, movable } = step else {
                return Ok(match step {
                    Step::Junctions(junctions) => Growth {
                        layers,
                        worst: 0.,
                        outcome: Outcome::Nonmanifold,
                        junctions,
                    },
                    _ => Growth::ended(layers, 0., Outcome::PartialReflection),
                });
            };
            let mut worst = self.solve(
                diffusion,
                movable,
                targets.clone(),
                fixed,
                excluded.clone(),
                budget.remaining(),
            )?;
            if self.projection_failure.is_some() {
                return Ok(Growth::ended(layers, worst, Outcome::Projection));
            }
            if worst > stretch_limit
                && previous.is_some_and(|p: Previous| p.worst - worst < p.worst * 0.01)
            {
                stalled = true;
            }
            if stalled && (!tolerate_stretch || worst > 2. * stretch_limit) {
                return Ok(Growth::ended(layers, worst, Outcome::Stretch));
            }
            let tolerated = stalled && tolerate_stretch;
            let stretch_exceeded = worst > stretch_limit && !tolerated;
            let mut reason = Outcome::Stalled;
            if !stretch_exceeded {
                let failed = self.failure(budget.remaining())?;
                let intrinsic = validation == "INTRINSIC";
                let needs_repair =
                    failed || (intrinsic && !self.valid(false, true, budget.remaining())?);
                let repaired = !needs_repair || self.repair(intrinsic, budget.remaining())?;
                if self.projection_failure.is_some() {
                    return Ok(Growth::ended(layers, worst, Outcome::Projection));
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
                            validation == "EXTERIOR",
                            validation == "INTRINSIC",
                            budget.remaining(),
                        )?;
                    if worst > ceiling {
                        reason = Outcome::RepairStretch;
                    } else if !validated {
                        reason = Outcome::Validation;
                    } else {
                        return Ok(Growth::ended(
                            layers,
                            if worst > stretch_limit { worst } else { 0. },
                            Outcome::Complete,
                        ));
                    }
                } else {
                    reason = Outcome::Repair;
                }
            }
            let mut growth = 1;
            if stretch_exceeded {
                if let Some(last) = previous
                    && last.worst > worst
                {
                    let per_layer = (last.worst - worst) / (layers - last.layers) as f64;
                    growth = ((worst - stretch_limit) / per_layer).ceil().clamp(1., 32.) as usize;
                }
                previous = Some(Previous { worst, layers });
            }
            let mut added = false;
            for _ in 0..growth {
                frontier = context.next_layer(&frontier, &vertices, &budget)?;
                if frontier.is_empty() {
                    break;
                }
                vertices.extend(&frontier);
                unchecked.extend(&frontier);
                layers += 1;
                added = true;
            }
            if frontier.is_empty() && !added {
                return Ok(Growth::ended(
                    layers,
                    worst,
                    if stretch_exceeded {
                        Outcome::Stretch
                    } else {
                        reason
                    },
                ));
            }
        }
    }
}
