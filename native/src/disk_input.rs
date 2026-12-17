// SPDX-License-Identifier: CC0-1.0
//! Ordinary disk source preparation, intent checks and retained graph ownership.
use crate::{
    Point,
    budget::Budget,
    errors::Error,
    region_context::{Problem, RegionContext, report},
    vector::{cross, mathutils_dot, sub},
    work_queue::Expanded,
};
use pyo3::prelude::*;
use std::{
    collections::{BTreeSet, HashMap, HashSet},
    sync::Arc,
};
#[path = "material_disk.rs"]
mod material;
#[path = "recovery_disk.rs"]
pub(crate) mod recovery;
#[path = "disk_relax.rs"]
mod relaxation;
#[path = "surface_rows.rs"]
mod surface_rows;
pub(crate) use material::{Used as MaterialUse, fit_band_materials};
pub(crate) use surface_rows::{
    RowCache, RowSource, composed_fit_excess, covers as row_layout_covers, fitted_face_width,
};

#[derive(Clone)]
pub(crate) struct DiskInput {
    size_baseline: [std::sync::OnceLock<(f64, f64)>; 2],
    source: std::sync::Arc<RegionContext>,
    ring: Vec<usize>,
    faces: BTreeSet<usize>,
    vertices: BTreeSet<usize>,
    edges: BTreeSet<usize>,
    barriers: BTreeSet<usize>,
    complete_rim: bool,
    interior: BTreeSet<usize>,
    donors: Vec<usize>,
    donor_vertices: Vec<usize>,
    center: Point,
    normal: Point,
    rows: Option<(Expanded, Vec<i32>)>,
    row_probe: Option<(Option<f64>, usize, bool)>,
    /// Ring count of the fitted inset, including the one automatic Loops settled on.
    fitted_loops: Option<usize>,
    direct: Option<Expanded>,
}
type DomeParameters = (Point, Point, f64, f64, Vec<Point>);
impl DiskInput {
    /// Dome center, axis, mean flat-rim radius, seed height and rim outline.
    ///
    /// The seed is the source vertex nearest the axis, the first of `rows` on a tie, and
    /// `missing` is the refusal when `rows` is empty. A circular flat rim needs no outline,
    /// so it is returned empty.
    fn dome_parameters(
        &self,
        rows: impl Iterator<Item = usize>,
        flat: &[Point],
        missing: &'static str,
    ) -> Result<DomeParameters, Error> {
        let seed = rows
            .min_by(|&a, &b| {
                let rank = |v| {
                    let p = cross(sub(self.source.point(v), self.center), self.normal);
                    mathutils_dot(p, p)
                };
                rank(a).total_cmp(&rank(b))
            })
            .ok_or(Error::Invalid(missing))?;
        let radii: Vec<_> = flat
            .iter()
            .map(|&p| {
                let p = sub(p, self.center);
                mathutils_dot(p, p)
            })
            .collect();
        let largest = radii.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        let smallest = radii.iter().copied().fold(f64::INFINITY, f64::min);
        let rim = if largest - smallest < largest * 0.00002 {
            Vec::new()
        } else {
            flat.to_vec()
        };
        Ok((
            self.center,
            self.normal,
            // Python's float `sum` is compensated; match it as `relax_routed` does.
            crate::vector::python_sum(radii.iter().copied()) / radii.len() as f64,
            mathutils_dot(sub(self.source.point(seed), self.center), self.normal),
            rim,
        ))
    }
}
impl DiskInput {
    fn goal_owned(
        &self,
        mut goal: String,
        factor: f64,
        allow_flat: bool,
        seconds: Option<f64>,
    ) -> Result<DiskGoal, Problem> {
        if !crate::budget::valid_seconds(seconds)
            || !factor.is_finite()
            || factor < 0.
            || !matches!(goal.as_str(), "FLAT" | "ORIGINAL" | "DOME")
        {
            return Err(Error::Invalid("Invalid disk goal").into());
        }
        let budget = Budget::start(seconds);
        budget.check()?;
        let mut folded = false;
        if goal == "ORIGINAL" {
            let mut bad = BTreeSet::new();
            let mut invalid = false;
            for &f in &self.donors {
                budget.check()?;
                let corners = self.source.corners(f);
                let origin = self.source.point(corners[0] as usize);
                let mut normal = [0f32; 3];
                for i in 0..corners.len() {
                    let term = cross(
                        sub(self.source.point(corners[i] as usize), origin),
                        sub(
                            self.source.point(corners[(i + 1) % corners.len()] as usize),
                            origin,
                        ),
                    );
                    for axis in 0..3 {
                        normal[axis] += term[axis];
                    }
                }
                if crate::vector::dot(normal, normal).sqrt() * 0.5 == 0. {
                    invalid = true;
                    if self.faces.contains(&f) {
                        bad.extend(corners.iter().map(|&v| v as usize));
                    }
                }
            }
            if invalid {
                if allow_flat {
                    goal = "FLAT".into();
                    folded = true;
                } else {
                    return Err(Problem::vertices(
                        "Some original faces have zero area. These faces cannot guide the replacement surface. Show Problem Vertices selects their vertices. A replacement Interior with Goal Shape Flat can rebuild them while keeping the rim.",
                        bad,
                    ));
                }
            }
        }
        let flat: Vec<_> = self
            .ring
            .iter()
            .map(|&v| {
                let p = self.source.point(v);
                let height = mathutils_dot(sub(p, self.center), self.normal) as f32;
                sub(p, self.normal.map(|n| n * height))
            })
            .collect();
        let surface = if goal == "ORIGINAL" {
            Some(crate::surface_projector::SurfaceProjector::from_mesh(
                &self.source.mesh,
                self.source.flags.hidden_vertices.as_ref().clone(),
                self.source.flags.hidden_faces.as_ref().clone(),
                self.donors.clone(),
                flat.clone(),
                self.normal,
                factor,
                true,
                budget.remaining(),
            )?)
        } else {
            None
        };
        let parameters = if goal == "DOME" {
            Some(self.dome_parameters(
                self.donor_vertices.iter().copied(),
                &flat,
                "Dome has no source vertices",
            )?)
        } else {
            None
        };
        let dome = if let Some((center, normal, radius, height, rim)) = &parameters {
            Some(crate::dome::DomeProjector::prepare(
                *center,
                *normal,
                *radius,
                *height,
                rim.clone(),
                budget.remaining(),
            )?)
        } else {
            None
        };
        Ok(DiskGoal {
            flat,
            surface,
            dome,
            folded,
        })
    }
    pub(crate) fn relax_routed(
        &self,
        py: Python<'_>,
        goal: &str,
        masks: &[u8],
        mut protected: HashSet<usize>,
        budget: &Budget,
    ) -> PyResult<relaxation::Relaxed> {
        let eligibility = py.detach(|| self.source.eligibility(budget))?;
        protected.extend(
            self.vertices
                .iter()
                .copied()
                .filter(|&v| eligibility.open_rim[v]),
        );
        let flat: Vec<_> = self
            .ring
            .iter()
            .map(|&v| {
                let p = self.source.point(v);
                let height = mathutils_dot(sub(p, self.center), self.normal) as f32;
                sub(p, self.normal.map(|n| n * height))
            })
            .collect();
        let surface = if goal == "ORIGINAL" {
            Some(py.detach(|| {
                crate::surface_projector::SurfaceProjector::from_mesh(
                    &self.source.mesh,
                    self.source.flags.hidden_vertices.as_ref().clone(),
                    self.source.flags.hidden_faces.as_ref().clone(),
                    self.faces.iter().copied().collect(),
                    flat.clone(),
                    self.normal,
                    1.,
                    true,
                    budget.remaining(),
                )
            })?)
        } else {
            None
        };
        let dome = if goal == "DOME" {
            // Face-stepped Relax chooses ties in captured ring/interior row order,
            // and retains its original source-guide contract.
            let (center, normal, radius, height, rim) = self.dome_parameters(
                self.ring.iter().chain(&self.interior).copied(),
                &flat,
                "Routed Dome has no source vertices",
            )?;
            Some(crate::dome::DomeProjector::new(
                py,
                center,
                normal,
                radius,
                height,
                rim,
                budget.remaining(),
            )?)
        } else {
            None
        };
        relaxation::run(
            self,
            py,
            surface.as_ref(),
            dome.as_ref(),
            masks,
            Some(protected),
            budget,
        )
    }
    pub(crate) fn relax_prepared(
        &self,
        py: Python<'_>,
        goal: &str,
        masks: &[u8],
        protected: HashSet<usize>,
        surface: Option<&crate::surface_projector::SurfaceProjector>,
        budget: &Budget,
    ) -> PyResult<relaxation::Relaxed> {
        if surface.is_some() {
            return relaxation::run(self, py, surface, None, masks, Some(protected), budget);
        }
        let guide = self.goal(py, goal.into(), 1., false, budget.remaining())?;
        relaxation::run(
            self,
            py,
            guide.surface.as_ref(),
            guide.dome.as_ref(),
            masks,
            Some(protected),
            budget,
        )
    }
}
pub(crate) struct DiskGoal {
    flat: Vec<Point>,
    surface: Option<crate::surface_projector::SurfaceProjector>,
    dome: Option<crate::dome::DomeProjector>,
    folded: bool,
}
impl DiskGoal {
    fn changes_boundary(&self, input: &DiskInput) -> bool {
        self.flat
            .iter()
            .zip(&input.ring)
            .any(|(p, &v)| *p != input.source.point(v))
    }
}
#[allow(clippy::too_many_arguments)]
fn check(
    source: &RegionContext,
    ring: &[usize],
    faces: &BTreeSet<usize>,
    interior: &BTreeSet<usize>,
    normal: Point,
    goal: &str,
    selected: Option<&HashSet<usize>>,
    budget: &Budget,
) -> Result<(), Problem> {
    let chosen = faces
        .iter()
        .all(|&f| selected.map_or(source.flags.selected_faces[f] != 0, |s| s.contains(&f)));
    if !faces.is_empty() && !chosen {
        source.check_inferred_rim(
            ring,
            |f| faces.contains(&f),
            |v| source.point(v),
            normal,
            budget,
        )?;
    }
    if faces.is_empty() && goal == "DOME" {
        return Err(Problem::message(
            "This rim surrounds an empty hole, so there is no original center height for Dome. Choose Flat to fill it.",
        ));
    }
    source.check_interior_attachments(interior.iter().copied(), |f| faces.contains(&f))
}
/// Physical relaxation moves vertices on the selected 3D faces. Only inferred
/// selections need a rim normal, to distinguish the inside from the outside.
pub(crate) fn smooth_region(
    source: &RegionContext,
    py: Python<'_>,
    ring: &[usize],
    faces: &BTreeSet<usize>,
    masks: &[u8],
    protected: &HashSet<usize>,
    budget: &Budget,
) -> PyResult<relaxation::Relaxed> {
    // Concurrent searches may be waiting for Python: hold it only to build errors.
    let facts = report(py, py.detach(|| source.facts(faces, budget)))?;
    let boundary: BTreeSet<_> = ring.iter().copied().collect();
    let interior = facts.vertices.difference(&boundary).copied().collect();
    let normal = if faces.iter().all(|&f| source.flags.selected_faces[f] != 0) {
        [0.; 3]
    } else {
        let border: Vec<_> = ring.iter().map(|&v| source.point(v)).collect();
        report(py, crate::circle_relax::raw_plane(&border, ring))?.1
    };
    report(
        py,
        py.detach(|| {
            check(
                source, ring, faces, &interior, normal, "ORIGINAL", None, budget,
            )
        }),
    )?;
    let (rows, points, polygons, fixed) = py.detach(|| -> Result<_, Error> {
        let rows: Vec<_> = ring.iter().chain(&interior).copied().collect();
        let local: HashMap<_, _> = rows.iter().enumerate().map(|(i, &v)| (v, i)).collect();
        let points = rows.iter().map(|&v| source.point(v)).collect();
        let polygons = faces
            .iter()
            .map(|&f| {
                source
                    .corners(f)
                    .iter()
                    .map(|&v| local[&(v as usize)])
                    .collect()
            })
            .collect();
        let flags = source.eligibility(budget)?;
        let fixed: Vec<_> = rows
            .iter()
            .enumerate()
            .filter_map(|(i, &v)| {
                (i < ring.len() || protected.contains(&v) || flags.hidden[v] || flags.open_rim[v])
                    .then_some(i)
            })
            .collect();
        Ok((rows, points, polygons, fixed))
    })?;
    relaxation::smooth(
        py,
        ring.len(),
        rows,
        points,
        polygons,
        &fixed,
        masks,
        true,
        budget,
    )
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn prepare(
    ctx: &RegionContext,
    py: Python<'_>,
    ring: Vec<usize>,
    faces: HashSet<usize>,
    positions: Vec<(usize, Point)>,
    masks: Vec<u8>,
    goal: &str,
    direct_allowed: bool,
    selected: Option<HashSet<usize>>,
    seconds: Option<f64>,
    seam_axes: &[usize],
) -> PyResult<DiskInput> {
    prepare_with_rows(
        ctx,
        py,
        ring,
        faces,
        positions,
        masks,
        goal,
        direct_allowed,
        selected,
        seconds,
        true,
        seam_axes,
        None,
    )
}
pub(crate) fn prepare_routed(
    ctx: &RegionContext,
    py: Python<'_>,
    ring: Vec<usize>,
    faces: HashSet<usize>,
    masks: Vec<u8>,
    seconds: Option<f64>,
) -> PyResult<DiskInput> {
    prepare_with_rows(
        ctx,
        py,
        ring,
        faces,
        Vec::new(),
        masks,
        "ORIGINAL",
        false,
        None,
        seconds,
        false,
        &[],
        None,
    )
}
/// `intent` is false when the caller skips the source intent check.
#[allow(clippy::too_many_arguments)]
pub(crate) fn prepare_with_rows(
    ctx: &RegionContext,
    py: Python<'_>,
    ring: Vec<usize>,
    faces: HashSet<usize>,
    positions: Vec<(usize, Point)>,
    masks: Vec<u8>,
    goal: &str,
    direct_allowed: bool,
    selected: Option<HashSet<usize>>,
    seconds: Option<f64>,
    intent: bool,
    seam_axes: &[usize],
    rows: Option<(Vec<i32>, Option<f64>, usize, bool)>,
) -> PyResult<DiskInput> {
    report(
        py,
        py.detach(|| {
            prepare_owned(
                ctx,
                ring,
                faces,
                positions,
                masks,
                goal,
                direct_allowed,
                selected,
                seconds,
                intent,
                seam_axes,
                rows,
                false,
                None,
                false,
            )
        }),
    )
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn prepare_owned(
    ctx: &RegionContext,
    ring: Vec<usize>,
    faces: HashSet<usize>,
    positions: Vec<(usize, Point)>,
    masks: Vec<u8>,
    goal: &str,
    direct_allowed: bool,
    selected: Option<HashSet<usize>>,
    seconds: Option<f64>,
    intent: bool,
    seam_axes: &[usize],
    rows: Option<(Vec<i32>, Option<f64>, usize, bool)>,
    material_parent: bool,
    inset: Option<(bool, Option<usize>, bool, bool)>,
    defer_rows: bool,
) -> Result<DiskInput, Problem> {
    if !crate::budget::valid_seconds(seconds)
        || ring.len() < 3
        || ring.iter().any(|&v| v >= ctx.flags.hidden_vertices.len())
        || ring.iter().copied().collect::<HashSet<_>>().len() != ring.len()
        || faces.iter().any(|&f| f >= ctx.flags.hidden_faces.len())
        || selected
            .as_ref()
            .is_some_and(|s| s.iter().any(|&f| f >= ctx.flags.hidden_faces.len()))
        || !matches!(goal, "FLAT" | "ORIGINAL" | "DOME")
        || masks.iter().any(|&m| !(1..=7).contains(&m))
        || masks.iter().copied().collect::<HashSet<_>>().len() != masks.len()
        || seam_axes.iter().any(|&axis| axis >= 3)
    {
        return Err(Error::Invalid("Invalid disk source input").into());
    }
    let budget = Budget::start(seconds);
    let source = ctx.with_mesh(&ctx.mesh.updated(&positions)?)?;
    source.prepare(&budget)?;
    let faces: BTreeSet<_> = faces.into_iter().collect();
    let facts = source.facts(&faces, &budget)?;
    let interior: BTreeSet<_> = facts
        .vertices
        .difference(&ring.iter().copied().collect())
        .copied()
        .collect();
    let border: Vec<_> = ring.iter().map(|&v| source.point(v)).collect();
    let (center, normal) = if inset.is_some()
        && faces.iter().all(|&f| {
            selected
                .as_ref()
                .map_or(source.flags.selected_faces[f] != 0, |selection| {
                    selection.contains(&f)
                })
        }) {
        (crate::vector::mean(border.iter().copied()), [0.; 3])
    } else {
        crate::circle_relax::raw_plane(&border, &ring)?
    };
    if intent && !faces.is_empty() && goal == "ORIGINAL" {
        check(
            &source,
            &ring,
            &faces,
            &interior,
            normal,
            goal,
            selected.as_ref(),
            &budget,
        )?;
    }
    let mut direct = None;
    // A single quad needs no surface samples. Validate it first.
    if direct_allowed && goal == "ORIGINAL" && ring.len() == 4 && !faces.is_empty() {
        let (_, cycles) = crate::validation::checked_faces_owned(
            &border,
            vec![vec![0, 1, 2, 3]],
            Some(normal),
            &budget,
        )?;
        if let Some(cycles) = cycles
            && crate::work_queue::preserves_seam(
                &border,
                &cycles,
                seam_axes,
                crate::reflection::MIRROR_DISTANCE,
            )
        {
            let candidate = Expanded::mapped(4, border.clone(), cycles);
            match crate::circle_construction::correspondence(&candidate, &masks, &budget, false) {
                Ok(_) => direct = Some(candidate),
                Err(Error::Solve(..)) => (),
                Err(error) => return Err(error.into()),
            }
        }
    }
    let mut barriers = BTreeSet::new();
    for i in 0..ring.len() {
        for &e in source.mesh.topology.vertex_edges().at(ring[i]) {
            if source
                .ends(e as usize)
                .contains(&ring[(i + 1) % ring.len()])
            {
                barriers.insert(e as usize);
            }
        }
    }
    let donors: Vec<_> = if faces.is_empty() {
        barriers
            .iter()
            .flat_map(|&e| source.linked(e).iter().map(|&f| f as usize))
            .collect::<BTreeSet<_>>()
            .into_iter()
            .collect()
    } else {
        faces.iter().copied().collect()
    };
    let donor_vertices = donors
        .iter()
        .flat_map(|&f| source.corners(f).iter().map(|&v| v as usize))
        .collect::<BTreeSet<_>>()
        .into_iter()
        .collect();
    let mut disk = DiskInput {
        size_baseline: Default::default(),
        source: std::sync::Arc::new(source),
        ring,
        faces,
        vertices: facts.vertices,
        edges: facts.edges,
        complete_rim: barriers == facts.boundary && barriers.len() == border.len(),
        barriers,
        interior,
        donors,
        donor_vertices,
        center,
        normal,
        rows: None,
        row_probe: None,
        fitted_loops: None,
        direct,
    };
    if defer_rows {
        return Ok(disk);
    }
    // The refusal below reports the row planner's own failure. A caller that asked it
    // for nothing (a supplied guide, relaxation of existing faces) decides for itself.
    let asked = rows.is_some() || inset.is_some();
    if let Some((grid, loops, relax, tris)) = inset {
        let (layout, count) =
            surface_rows::inset(&disk, grid, loops, &masks, seam_axes, relax, tris, &budget)?;
        disk.rows = Some((layout, Vec::new()));
        disk.fitted_loops = Some(count);
        return Ok(disk);
    }
    if let Some((slots, factor, spacing, relax)) = rows {
        if (!slots.is_empty() && slots.len() != disk.faces.len())
            || factor.is_some_and(|v| !v.is_finite() || v <= 0.)
            || spacing == 0
        {
            return Err(Error::Invalid("Invalid surface row request").into());
        }
        if !disk.faces.is_empty() && disk.direct.is_none() && goal == "ORIGINAL" {
            disk.row_probe = Some((factor, spacing, relax));
            disk.rows = surface_rows::build(
                &disk, &slots, &masks, seam_axes, factor, spacing, relax, &budget,
            )?;
            if disk.rows.is_some() {
                return Ok(disk);
            }
        }
    }
    if asked
        && intent
        && !material_parent
        && !disk.faces.is_empty()
        && goal == "ORIGINAL"
        && disk.direct.is_none()
    {
        return Err(Error::Solve("The 3D planner could not fit this Original Surface patch. Please report this as a bug.", 0).into());
    }
    if !material_parent {
        disk.normal =
            crate::circle_relax::accepted_normal(&border, normal, &disk.ring, &masks, &budget)?;
    }
    check(
        &disk.source,
        &disk.ring,
        &disk.faces,
        &disk.interior,
        disk.normal,
        goal,
        selected.as_ref(),
        &budget,
    )?;
    Ok(disk)
}
impl DiskInput {
    fn projection(
        &self,
        goal: &DiskGoal,
        strength: f64,
        masks: Vec<u8>,
        partial: bool,
    ) -> Result<crate::goal_projection::GoalProjection, Error> {
        crate::goal_projection::GoalProjection::new(
            self.ring.iter().map(|&v| self.source.point(v)).collect(),
            strength,
            masks,
            crate::reflection::MIRROR_DISTANCE,
            partial,
            goal.surface.clone(),
            goal.dome.clone(),
            if goal.surface.is_none() && goal.dome.is_none() {
                Some(self.normal)
            } else {
                None
            },
        )
    }
    fn construction_graph(
        &self,
        py: Python<'_>,
        goal: &DiskGoal,
        seconds: Option<f64>,
    ) -> PyResult<crate::graph_context::GraphContext> {
        // An external surface guide still needs the physical rim for construction.
        // Only Flat and the base of a Dome have a generated planar target.
        let positions = if goal.surface.is_some() {
            HashMap::new()
        } else {
            self.ring
                .iter()
                .zip(&goal.flat)
                .map(|(&v, p)| (v as i64, (p[0] as f64, p[1] as f64, p[2] as f64)))
                .collect()
        };
        self.graph(py, positions, seconds)
    }
    fn goal(
        &self,
        py: Python<'_>,
        goal: String,
        factor: f64,
        allow_flat: bool,
        seconds: Option<f64>,
    ) -> PyResult<DiskGoal> {
        report(
            py,
            py.detach(|| self.goal_owned(goal, factor, allow_flat, seconds)),
        )
    }
    fn source_record(&self) -> (crate::circle_finish::SourceRecord, Vec<usize>, Vec<usize>) {
        (
            (
                self.faces.iter().copied().collect(),
                self.edges.difference(&self.barriers).copied().collect(),
                self.interior.iter().copied().collect(),
                self.vertices.iter().copied().collect(),
                self.barriers
                    .iter()
                    .map(|&e| {
                        (
                            e,
                            1 + self
                                .source
                                .linked(e)
                                .iter()
                                .filter(|&&f| !self.faces.contains(&(f as usize)))
                                .count(),
                        )
                    })
                    .collect(),
            ),
            self.donors.clone(),
            self.donor_vertices.clone(),
        )
    }
    fn graph(
        &self,
        py: Python<'_>,
        positions: HashMap<i64, (f64, f64, f64)>,
        seconds: Option<f64>,
    ) -> PyResult<crate::graph_context::GraphContext> {
        if !crate::budget::valid_seconds(seconds) {
            return Err(Error::Invalid("Invalid disk graph budget").into());
        }
        py.detach(|| {
            let budget = Budget::start(seconds);
            let rows = crate::neighborhood::build(
                &self.source.mesh,
                &self.ring,
                &self.source.flags.hidden_faces,
                budget.remaining(),
            )?;
            let graph = crate::graph_context::GraphContext::captured(rows);
            let removed = (
                self.faces.iter().map(|&v| v as i64).collect(),
                self.edges
                    .difference(&self.barriers)
                    .map(|&v| v as i64)
                    .collect(),
                self.interior.iter().map(|&v| v as i64).collect(),
            );
            let graph = crate::virtual_graph::prepared(
                Arc::try_unwrap(graph.graph).expect("fresh graph"),
                self.ring.len(),
                removed,
                positions,
            )?;
            Ok(crate::graph_context::GraphContext {
                graph: Arc::new(graph),
            })
        })
        .map_err(|e: Error| e.into())
    }
}
