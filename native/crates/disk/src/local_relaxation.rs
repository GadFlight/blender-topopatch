// SPDX-License-Identifier: CC0-1.0
//! Retained surrounding sweeps, per-row backtracking and original-phase validation.
use crate::Position;
use crate::orbits::Member;
use crate::{
    Point,
    budget::Budget,
    errors::Error,
    orbits::{self, Orbits},
    vector::{cross, dot, sub},
};
use std::collections::{BTreeSet, HashMap, HashSet};
use topopatch_mesh::crossings;
#[path = "local_relaxation_border.rs"]
pub mod border;
#[path = "local_relaxation_outward.rs"]
pub mod outward;
#[path = "local_relaxation_source.rs"]
pub mod source;

pub struct Polygons {
    faces: Vec<Vec<usize>>,
}
/// One face's unit normal and area, the baseline its final check compares with.
#[derive(Clone, Copy)]
struct FaceFrame {
    normal: Point,
    area: f32,
}
/// A moving vertex's local index and its row in the reference table.
#[derive(Clone, Copy)]
pub struct ReferenceRow {
    local: usize,
    row: usize,
}

impl Polygons {
    fn geometry(&self, points: &[Point], budget: &Budget) -> Result<Vec<FaceFrame>, Error> {
        self.faces
            .iter()
            .map(|face| {
                budget.check()?;
                let origin = points[face[0]];
                let mut normal = [0f32; 3];
                for i in 0..face.len() {
                    let term = cross(
                        sub(points[face[i]], origin),
                        sub(points[face[(i + 1) % face.len()]], origin),
                    );
                    for a in 0..3 {
                        normal[a] += term[a];
                    }
                }
                let size = dot(normal, normal).sqrt();
                Ok(FaceFrame {
                    normal: normal.map(|v| v / size.max(f32::MIN_POSITIVE)),
                    area: size * 0.5,
                })
            })
            .collect()
    }
    fn normals(
        &self,
        points: &[Point],
        moving: &[usize],
        budget: &Budget,
    ) -> Result<Vec<Point>, Error> {
        let geometry = self.geometry(points, budget)?;
        let mut normals = vec![[0f32; 3]; points.len()];
        for (face, FaceFrame { normal, .. }) in self.faces.iter().zip(geometry) {
            budget.check()?;
            for i in 0..face.len() {
                let v = face[i];
                let before = sub(points[face[(i + face.len() - 1) % face.len()]], points[v]);
                let after = sub(points[face[(i + 1) % face.len()]], points[v]);
                let product = cross(after, before);
                let angle = dot(product, product).sqrt().atan2(dot(before, after));
                for (a, &n) in normal.iter().enumerate() {
                    normals[v][a] += n * angle;
                }
            }
        }
        Ok(moving
            .iter()
            .map(|&v| {
                let n = normals[v];
                let size = dot(n, n).sqrt().max(f32::MIN_POSITIVE);
                n.map(|p| p / size)
            })
            .collect())
    }
    /// Vertices of faces that fail their check: intrinsic validity when `baseline` is `None`,
    /// otherwise the canonical check against each face's baseline `geometry`.
    fn blocked(
        &self,
        points: &[Point],
        reference: &[Point],
        baseline: Option<&[FaceFrame]>,
        budget: &Budget,
    ) -> Result<HashSet<usize>, Error> {
        let mut bad = HashSet::new();
        let mut scratch = crate::validation::PolygonCheck::default();
        let mut polygon = Vec::new();
        for (i, face) in self.faces.iter().enumerate() {
            budget.check()?;
            // An unchanged pre-existing defect must not cancel valid moves elsewhere.
            // A changed face still has to pass the complete validity check.
            if face.iter().all(|&v| points[v] == reference[v]) {
                continue;
            }
            polygon.clear();
            polygon.extend(face.iter().map(|&v| points[v]));
            let valid = if let Some(geometry) = baseline {
                let FaceFrame { normal, area } = geometry[i];
                crate::validation::canonical_polygon(
                    &polygon,
                    normal,
                    f64::from(area),
                    &mut scratch,
                    &|| budget.check(),
                )?
            } else {
                crate::face_checks::valid(&polygon)
            };
            if !valid {
                bad.extend(face);
            }
        }
        Ok(bad)
    }
}

struct Reflection {
    orbits: Orbits,
    active: Option<HashSet<usize>>,
    boundary: Vec<usize>,
    groups: Vec<Vec<usize>>,
    all: bool,
    tolerance: f64,
}
pub struct Reference {
    table: Polygons,
    /// The table's geometry on `source`, which every final check compares with.
    geometry: Vec<FaceFrame>,
    source: Vec<Point>,
    points: Vec<Point>,
    /// Where each moving vertex lies in the reference table.
    mapping: Vec<ReferenceRow>,
    inverse: HashMap<usize, usize>,
}
pub enum Failure {
    Calculation(Error),
    Projection(orbits::Failure),
}
impl From<Error> for Failure {
    fn from(error: Error) -> Self {
        Self::Calculation(error)
    }
}

pub struct LocalRelaxation {
    source_mesh: Option<crate::mesh_input::MeshInput>,
    pub source_rows: Vec<usize>,
    pub source: Vec<Point>,
    moving: Vec<usize>,
    neighbors: Vec<Vec<usize>>,
    table: Polygons,
    reflection: Option<Reflection>,
    reference: Option<Reference>,
    /// For each moving vertex, the two boundary neighbours it may only slide between,
    /// when one side of the boundary has no vertex off the ring to balance the other.
    /// Empty when no vertex is constrained.
    slides: Vec<Option<(usize, usize)>>,
}
fn sweep_passes(tangent: bool) -> usize {
    if tangent { 30 } else { 20 }
}

impl LocalRelaxation {
    #[allow(clippy::too_many_arguments)]
    fn run_source_owned(
        &mut self,
        tolerance: f64,
        tangent: bool,
        nearby: &[usize],
        preserved: &HashSet<usize>,
        original: Option<&crate::surface_projector::TriangleDistance>,
        passes: usize,
        budget: &Budget,
    ) -> Result<border::Finished, Error> {
        let result = (|| {
            let points = self.run_owned(tolerance, tangent, original, passes, budget)?;
            source::check(self, &points, nearby, preserved, budget)?;
            Ok::<_, Failure>(
                self.moving
                    .iter()
                    .map(|&v| Position::new(self.source_rows[v], points[v]))
                    .collect(),
            )
        })();
        match result {
            Ok(points) => Ok(border::Finished {
                moved: points,
                failure: None,
            }),
            Err(Failure::Projection(failure)) => Ok(border::Finished {
                moved: Vec::new(),
                failure: Some(failure.mapped(|v| self.source_rows[v])),
            }),
            Err(Failure::Calculation(error)) => Err(error),
        }
    }

    pub fn normals_at(
        mesh: &crate::mesh_input::MeshInput,
        vertices: &[usize],
        budget: &Budget,
    ) -> Result<Vec<Point>, Error> {
        let owner = Self::from_source(mesh, vertices.to_vec(), Vec::new(), None, budget)?;
        owner.table.normals(&owner.source, &owner.moving, budget)
    }
    /// Restrict the given source vertices to slide between their two source boundary
    /// neighbours (see `slides`).
    pub fn set_slides(&mut self, slides: &HashMap<usize, (usize, usize)>) {
        let row = |v: usize| self.source_rows.binary_search(&v).ok();
        self.slides = self
            .moving
            .iter()
            .map(|&v| {
                let (a, b) = slides.get(&self.source_rows[v])?;
                Some((row(*a)?, row(*b)?))
            })
            .collect();
    }
    pub fn from_source(
        mesh: &crate::mesh_input::MeshInput,
        moving: Vec<usize>,
        extras: Vec<usize>,
        neighbors: Option<HashMap<usize, Vec<usize>>>,
        budget: &Budget,
    ) -> Result<Self, Error> {
        source::capture(mesh, moving, extras, neighbors, budget)
    }
    #[allow(clippy::too_many_arguments)]
    fn configure_reflection(
        &mut self,
        groups: Vec<Vec<Member>>,
        hidden: Vec<usize>,
        open_rim: Vec<usize>,
        active: Option<HashSet<usize>>,
        boundary: Vec<usize>,
        all: bool,
        tolerance: f64,
        base: Vec<Position>,
    ) -> Result<(), Error> {
        let count = self.source.len();
        if !tolerance.is_finite()
            || tolerance < 0.
            || hidden
                .iter()
                .chain(&open_rim)
                .chain(&boundary)
                .any(|&v| v >= count)
            || active
                .as_ref()
                .is_some_and(|a| a.iter().any(|&v| v >= count))
        {
            return Err(Error::Invalid("Invalid local relaxation reflection"));
        }
        if base.iter().any(|p| !p.fits(count)) {
            return Err(Error::Invalid("Invalid reflection reference positions"));
        }
        let mut reference = self.source.clone();
        for p in base {
            reference[p.vertex] = p.point;
        }
        let mut orbits = Orbits::new();
        let flags = |rows: &[usize]| {
            let set: HashSet<_> = rows.iter().copied().collect();
            (0..count).map(|v| set.contains(&v)).collect()
        };
        orbits.add_vertices(
            reference.iter().map(|p| p.map(f64::from)).collect(),
            flags(&hidden),
            flags(&open_rim),
        )?;
        orbits.add_orbits(groups.clone())?;
        if self
            .moving
            .iter()
            .filter(|v| active.as_ref().is_none_or(|a| a.contains(v)))
            .any(|&v| !orbits.registered(v))
        {
            return Err(Error::Invalid("Missing local relaxation orbit"));
        }
        let mut members: Vec<Vec<usize>> = (0..count).map(|v| vec![v]).collect();
        for group in groups {
            let rows: Vec<_> = group.iter().map(|m| m.row).collect();
            for member in &group {
                members[member.row] = rows.clone();
            }
        }
        self.reflection = Some(Reflection {
            orbits,
            active,
            boundary,
            groups: members,
            all,
            tolerance,
        });
        Ok(())
    }
    fn project(
        &self,
        points: &mut [Point],
        only: &[usize],
        surface: Option<&crate::surface_projector::TriangleDistance>,
        budget: &Budget,
    ) -> Result<(), Failure> {
        budget.check()?;
        if let Some(surface) = surface {
            for &v in only {
                points[v] = surface.nearest(points[v], budget)?.point;
            }
        }
        let Some(reflection) = &self.reflection else {
            return Ok(());
        };
        let mut positions = vec![None; points.len()];
        for &v in &self.moving {
            if reflection
                .active
                .as_ref()
                .is_none_or(|active| active.contains(&v))
            {
                positions[v] = Some(points[v].map(f64::from));
            }
        }
        let proposed: HashSet<_> = self
            .moving
            .iter()
            .copied()
            .filter(|&v| positions[v].is_some())
            .collect();
        reflection
            .orbits
            .complete_boundary(&mut positions, &reflection.boundary);
        let order: Vec<_> = (if reflection.all { &self.moving } else { only })
            .iter()
            .copied()
            .filter(|&v| positions[v].is_some())
            .collect();
        let result = orbits::project(
            &reflection.orbits,
            &mut positions,
            &order,
            false,
            reflection.tolerance,
        );
        if let Some(failure) = result.failure {
            return Err(Failure::Projection(failure));
        }
        for assignment in result.assignments {
            if reflection.active.is_none() || proposed.contains(&assignment.row) {
                points[assignment.row] = assignment.point.map(|v| v as f32);
            }
        }
        budget.check()?;
        Ok(())
    }
    fn final_blocks(&mut self, points: &[Point], budget: &Budget) -> Result<HashSet<usize>, Error> {
        let mut bad = self.table.blocked(points, &self.source, None, budget)?;
        if let Some(reference) = &mut self.reference {
            for &ReferenceRow { local, row } in &reference.mapping {
                reference.points[row] = points[local];
            }
            bad.extend(
                reference
                    .table
                    .blocked(
                        &reference.points,
                        &reference.source,
                        Some(&reference.geometry),
                        budget,
                    )?
                    .into_iter()
                    .filter_map(|v| reference.inverse.get(&v).copied()),
            );
        }
        if let Some(mesh) = &self.source_mesh {
            let moved: Vec<_> = self
                .moving
                .iter()
                .map(|&v| Position::new(self.source_rows[v], points[v]))
                .collect();
            let found = crossings::started(mesh, None, &moved, &BTreeSet::new(), budget)?;
            bad.extend(
                crossings::vertices(mesh, &found)
                    .iter()
                    .filter_map(|v| self.source_rows.binary_search(v).ok()),
            );
        }
        Ok(bad)
    }
    fn limit(
        &mut self,
        mut proposal: Vec<Point>,
        baseline: &[Point],
        final_check: bool,
        surface: Option<&crate::surface_projector::TriangleDistance>,
        budget: &Budget,
    ) -> Result<Vec<Point>, Failure> {
        let original: Vec<_> = self.moving.iter().map(|&v| proposal[v]).collect();
        let mut attempts = vec![0u8; self.moving.len()];
        // The baseline is fixed for every backtracking pass.
        let geometry = self.table.geometry(baseline, budget)?;
        loop {
            budget.check()?;
            let mut bad = self
                .table
                .blocked(&proposal, baseline, Some(&geometry), budget)?;
            if final_check {
                bad.extend(self.final_blocks(&proposal, budget)?);
            }
            if bad.is_empty() {
                return Ok(proposal);
            }
            if let Some(reflection) = &self.reflection {
                let mut expanded = bad.clone();
                for &v in &bad {
                    expanded.extend(&reflection.groups[v]);
                }
                bad = expanded;
            }
            let rows: Vec<_> = self
                .moving
                .iter()
                .enumerate()
                .filter(|&(_, v)| bad.contains(v) && proposal[*v] != baseline[*v])
                .map(|(i, _)| i)
                .collect();
            if rows.is_empty() || rows.iter().all(|&i| attempts[i] >= 14) {
                return Ok(baseline.to_vec());
            }
            let mut changed = Vec::with_capacity(rows.len());
            for i in rows {
                attempts[i] += 1;
                let fraction = if attempts[i] < 14 {
                    0.5f32.powi(i32::from(attempts[i]))
                } else {
                    0.
                };
                let v = self.moving[i];
                proposal[v] = std::array::from_fn(|a| {
                    baseline[v][a] + (original[i][a] - baseline[v][a]) * fraction
                });
                changed.push(v);
            }
            self.project(&mut proposal, &changed, surface, budget)?;
        }
    }
    pub fn run_owned(
        &mut self,
        tolerance: f64,
        tangent: bool,
        original: Option<&crate::surface_projector::TriangleDistance>,
        passes: usize,
        budget: &Budget,
    ) -> Result<Vec<Point>, Failure> {
        budget.check()?;
        let mut positions = self.source.clone();
        let completed = if tangent && original.is_none() {
            crate::physical_relax::surface(&self.source, &self.table.faces, budget)?
        } else {
            None
        };
        let surface = original.or(completed.as_ref());
        if tangent && surface.is_none() {
            return Ok(positions);
        }
        for _ in 0..passes {
            budget.check()?;
            let mut proposal = positions.clone();
            for (index, (&v, neighbors)) in self.moving.iter().zip(&self.neighbors).enumerate() {
                budget.check()?;
                let mut sum = [0f32; 3];
                for &n in neighbors {
                    for a in 0..3 {
                        sum[a] += positions[n][a];
                    }
                }
                let delta = if neighbors.is_empty() {
                    [0.; 3]
                } else {
                    std::array::from_fn(|a| {
                        (f64::from(sum[a]) / neighbors.len() as f64 - f64::from(positions[v][a]))
                            as f32
                    })
                };
                // A boundary vertex balanced on one side only moves along the boundary.
                let delta = match self.slides.get(index).copied().flatten() {
                    Some((a, b)) => {
                        let along = sub(positions[b], positions[a]);
                        let length = dot(along, along);
                        if length > 0. {
                            along.map(|x| x * (dot(delta, along) / length))
                        } else {
                            [0.; 3]
                        }
                    }
                    None => delta,
                };
                for (a, &d) in delta.iter().enumerate() {
                    proposal[v][a] += if tangent { 0.5 * d } else { 0.8 * d };
                }
            }
            self.project(&mut proposal, &self.moving, surface, budget)?;
            proposal = self.limit(proposal, &positions, false, surface, budget)?;
            let movement = self
                .moving
                .iter()
                .map(|&v| {
                    let d = sub(proposal[v], positions[v]);
                    dot(d, d).sqrt()
                })
                .fold(0f32, f32::max);
            positions = proposal;
            if f64::from(movement) <= tolerance {
                break;
            }
        }
        if !self.final_blocks(&positions, budget)?.is_empty() {
            positions = self.limit(positions, &self.source.clone(), true, surface, budget)?;
        }
        Ok(positions)
    }
}

impl LocalRelaxation {
    pub fn run_source(
        &mut self,
        tolerance: f64,
        tangent: bool,
        nearby: Vec<usize>,
        preserved: HashSet<usize>,
        seconds: Option<f64>,
    ) -> Result<border::Finished, Error> {
        if !crate::budget::valid_seconds(seconds) || !tolerance.is_finite() || tolerance < 0. {
            return Err(Error::Invalid("Invalid source relaxation budget/tolerance"));
        }
        self.run_source_owned(
            tolerance,
            tangent,
            &nearby,
            &preserved,
            None,
            sweep_passes(tangent),
            &Budget::start(seconds),
        )
    }

    pub fn set_source_reference(
        &mut self,
        mesh: &crate::mesh_input::MeshInput,
        complete: Vec<Position>,
        seconds: Option<f64>,
    ) -> Result<(), Error> {
        if !crate::budget::valid_seconds(seconds) {
            return Err(Error::Invalid("Invalid reference capture budget"));
        }
        source::reference(self, mesh, complete, &Budget::start(seconds))
    }

    #[allow(clippy::too_many_arguments)]
    pub fn set_source_reflection(
        &mut self,
        groups: Vec<Vec<Member>>,
        hidden: Vec<usize>,
        open_rim: Vec<usize>,
        active: Option<HashSet<usize>>,
        boundary: Vec<usize>,
        tolerance: f64,
        base: Vec<Position>,
    ) -> Result<(), Error> {
        let rows: HashMap<_, _> = self
            .source_rows
            .iter()
            .enumerate()
            .map(|(i, &v)| (v, i))
            .collect();
        let row = |v: &usize| {
            rows.get(v).copied().ok_or(Error::Invalid(
                "Reflection row is outside the captured surroundings",
            ))
        };
        let groups = groups
            .into_iter()
            .map(|g| {
                g.into_iter()
                    .map(|m| {
                        Ok(Member {
                            row: row(&m.row)?,
                            mask: m.mask,
                        })
                    })
                    .collect::<Result<Vec<_>, Error>>()
            })
            .collect::<Result<Vec<_>, Error>>()?;
        let hidden = hidden.iter().map(row).collect::<Result<Vec<_>, _>>()?;
        let open = open_rim.iter().map(row).collect::<Result<Vec<_>, _>>()?;
        let active = active.map(|a| a.iter().filter_map(|v| rows.get(v).copied()).collect());
        let boundary = boundary
            .iter()
            .filter_map(|v| rows.get(v).copied())
            .collect();
        let base = base
            .into_iter()
            .map(|p| Ok(Position::new(row(&p.vertex)?, p.point)))
            .collect::<Result<Vec<_>, Error>>()?;
        self.configure_reflection(
            groups, hidden, open, active, boundary, false, tolerance, base,
        )
    }

    pub fn source_tolerance(&self, ring: Vec<usize>, seconds: Option<f64>) -> Result<f64, Error> {
        if !crate::budget::valid_seconds(seconds) {
            return Err(Error::Invalid("Invalid surroundings tolerance budget"));
        }
        source::tolerance(self, &ring, &Budget::start(seconds))
    }
}
