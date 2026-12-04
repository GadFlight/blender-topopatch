//! Ordinary disk source preparation, intent checks and retained chart/graph ownership.
use crate::{
    Point,
    budget::Budget,
    errors::Error,
    region_context::{Problem, RegionContext, report},
    surface_coordinates::Chart,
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
pub(crate) use material::Used as MaterialUse;
pub(crate) use surface_rows::{
    Developed, RowCache, covers_region, fit_connectivity, fitted_face_width, single_sheet,
};

#[pyclass(frozen, skip_from_py_object)]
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
    chart: Option<Chart>,
    rows: Option<(Expanded, Vec<i32>)>,
    row_probe: Option<(Option<f64>, usize, bool)>,
    /// Ring count of the fitted inset, including the one automatic Loops settled on.
    fitted_loops: Option<usize>,
    direct: Option<Expanded>,
    /// The border is concave but stayed planar because no chart was requested for it.
    pub(crate) planar_concave: bool,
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
            parameters,
            folded,
        })
    }
    fn construction_positions(
        &self,
        goal: Option<&DiskGoal>,
        protected: &HashSet<usize>,
    ) -> HashMap<i64, (f64, f64, f64)> {
        let mut positions: HashMap<_, _> = goal.map_or_else(HashMap::new, |goal| {
            self.ring
                .iter()
                .zip(&goal.flat)
                .map(|(&v, p)| (v as i64, (p[0] as f64, p[1] as f64, p[2] as f64)))
                .collect()
        });
        if self.chart.is_none() {
            positions.extend(protected.iter().map(|&v| {
                let p = self.source.point(v);
                let height = mathutils_dot(sub(p, self.center), self.normal) as f32;
                let p = sub(p, self.normal.map(|n| n * height));
                (v as i64, (p[0] as f64, p[1] as f64, p[2] as f64))
            }));
        }
        if let Some(chart) = &self.chart {
            positions.extend(chart.working_positions());
        }
        positions
    }
    pub(crate) fn relax_routed(
        &self,
        py: Python<'_>,
        goal: &str,
        masks: &[u8],
        mut protected: HashSet<usize>,
        budget: &Budget,
    ) -> PyResult<relaxation::Relaxed> {
        let eligibility = self.source.eligibility(budget)?;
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
            // and retains its original source-guide contract without a disk chart.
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
        if self.chart.is_some() || surface.is_some() {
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
#[pyclass(frozen)]
pub(crate) struct DiskGoal {
    flat: Vec<Point>,
    surface: Option<crate::surface_projector::SurfaceProjector>,
    dome: Option<crate::dome::DomeProjector>,
    parameters: Option<DomeParameters>,
    #[pyo3(get)]
    folded: bool,
}
#[pymethods]
impl DiskGoal {
    fn changes_boundary(&self, input: &DiskInput) -> bool {
        self.flat
            .iter()
            .zip(&input.ring)
            .any(|(p, &v)| *p != input.source.point(v))
    }
    fn flat(&self) -> Vec<Point> {
        self.flat.clone()
    }
    fn surface(&self) -> Option<crate::surface_projector::SurfaceProjector> {
        self.surface.clone()
    }
    fn dome(&self) -> Option<crate::dome::DomeProjector> {
        self.dome.clone()
    }
    fn parameters(&self) -> Option<DomeParameters> {
        self.parameters.clone()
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
    let facts = report(py, source.facts(faces, budget))?;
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
        check(
            source, ring, faces, &interior, normal, "ORIGINAL", None, budget,
        ),
    )?;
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
    concave_chart: bool,
    seconds: Option<f64>,
    seam_axes: &[usize],
) -> PyResult<DiskInput> {
    prepare_with_chart(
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
        Some(concave_chart),
        seam_axes,
        None,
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
    prepare_with_chart(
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
        None,
        &[],
        None,
        None,
    )
}
/// `chart` is `None` when the caller skips the source intent check. `charted` builds the
/// disk chart of a surface that wraps, for layouts planned in chart coordinates; its
/// value says whether a concave forward-facing border also gets that chart (see
/// `surface_coordinates::prepare`).
#[allow(clippy::too_many_arguments)]
pub(crate) fn prepare_with_chart(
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
    chart: Option<bool>,
    seam_axes: &[usize],
    rows: Option<(Vec<i32>, Option<f64>, usize, bool)>,
    charted: Option<bool>,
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
                chart,
                seam_axes,
                rows,
                false,
                None,
                false,
                charted,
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
    chart: Option<bool>,
    seam_axes: &[usize],
    rows: Option<(Vec<i32>, Option<f64>, usize, bool)>,
    material_parent: bool,
    inset: Option<(bool, Option<usize>, bool, bool)>,
    defer_rows: bool,
    charted: Option<bool>,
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
    if chart.is_some() && !faces.is_empty() && goal == "ORIGINAL" {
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
    // A single quad needs no surface samples. Validate it before preparing a chart.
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
        chart: None,
        rows: None,
        row_probe: None,
        fitted_loops: None,
        direct,
        planar_concave: false,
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
        && chart.is_some()
        && !material_parent
        && !disk.faces.is_empty()
        && goal == "ORIGINAL"
        && disk.direct.is_none()
    {
        return Err(Error::Solve("The 3D planner could not fit this Original Surface patch. Please report this as a bug.", 0).into());
    }
    if let Some(concave_chart) = charted
        && !disk.faces.is_empty()
        && goal == "ORIGINAL"
        && disk.direct.is_none()
    {
        disk.chart = crate::surface_coordinates::prepare(
            &disk.source.mesh,
            &disk.ring,
            &disk.faces.iter().copied().collect::<Vec<_>>(),
            normal,
            &masks,
            &HashMap::new(),
            concave_chart,
            budget.remaining(),
        )?;
        disk.planar_concave = disk.chart.is_none()
            && !concave_chart
            && crate::surface_coordinates::concave_border(
                &|v| disk.source.point(v),
                &disk.ring,
                normal,
            );
    }
    if disk.chart.is_none() && !material_parent {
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
#[pymethods]
impl DiskInput {
    fn fit_odd_density(
        &self,
        py: Python<'_>,
        masks: Vec<u8>,
        axes: Vec<usize>,
        wanted: f64,
        relax: bool,
        seconds: Option<f64>,
    ) -> PyResult<(Expanded, bool)> {
        let budget = Budget::checked(seconds)?;
        if !wanted.is_finite()
            || wanted <= 0.
            || self.ring.len().is_multiple_of(2)
            || !self.complete_rim
            || self.faces.is_empty()
            || masks.iter().any(|m| !(1..=7).contains(m))
            || axes.iter().any(|&a| a > 2)
        {
            return Err(Error::Invalid("Invalid odd-rim Density request").into());
        }
        py.detach(|| {
            surface_rows::odd_inset(self, None, &masks, &axes, relax, &budget, Some(wanted))
        })
        .map(|(layout, _, limited)| (layout, limited))
        .map_err(Into::into)
    }

    fn fit_surface_rows(
        &self,
        py: Python<'_>,
        slots: Vec<i32>,
        masks: Vec<u8>,
        axes: Vec<usize>,
        options: (Option<f64>, usize, bool),
        seconds: Option<f64>,
    ) -> PyResult<Self> {
        let (factor, spacing, relax) = options;
        if spacing == 0
            || factor.is_some_and(|v| !v.is_finite() || v <= 0.)
            || (!slots.is_empty() && slots.len() != self.faces.len())
            || masks.iter().any(|v| !(1..=7).contains(v))
            || axes.iter().any(|&a| a > 2)
            || !crate::budget::valid_seconds(seconds)
        {
            return Err(Error::Invalid("Invalid surface row request").into());
        }
        py.detach(|| {
            let budget=Budget::start(seconds);
            budget.check()?;
            let mut disk=self.clone();
            if disk.direct.is_none() {
                disk.row_probe=Some(options);
                disk.rows=surface_rows::build(&disk,&slots,&masks,&axes,factor,spacing,relax,&budget)?;
                if disk.rows.is_none() {return Err(Error::Solve("The 3D planner could not fit this Original Surface patch. Please report this as a bug.", 0));}
            }
            Ok(disk)
        }).map_err(Into::into)
    }
    #[allow(clippy::too_many_arguments, clippy::type_complexity)]
    /// Choose the fill of this disk across its material domains.
    ///
    /// `density` is the requested factor, the factor its search targets and the browse
    /// direction; without it each disk is an Adaptive fill at `spacing`, or at the
    /// automatic coarseness. `relax` smooths each fitted disk and `joint_relax` the joined
    /// fill. Returns the layout, its material slots, whether the search was limited and
    /// what the chosen fill used.
    #[pyo3(signature=(slots,masks,maps,selected,axes,relax,joint_relax,spacing,automatic,guided,density,seconds,allow_tris))]
    fn material_contest(
        &self,
        py: Python<'_>,
        slots: Vec<i32>,
        masks: Vec<u8>,
        maps: &Bound<'_, PyAny>,
        selected: Option<HashSet<usize>>,
        axes: Vec<usize>,
        relax: bool,
        joint_relax: bool,
        spacing: usize,
        automatic: bool,
        guided: bool,
        density: Option<(f64, f64, i32)>,
        seconds: Option<f64>,
        allow_tris: bool,
    ) -> PyResult<material::Chosen> {
        if density.is_some_and(|(factor, target, scan)| {
            !factor.is_finite()
                || factor <= 0.
                || !target.is_finite()
                || target <= 0.
                || !(-1..=1).contains(&scan)
        }) || !crate::budget::valid_seconds(seconds)
        {
            return Err(Error::Invalid("Invalid material fill request").into());
        }
        let options = material::Options {
            fit: recovery::Options {
                mode: "ADAPTIVE".into(),
                loops: None,
                goal: "ORIGINAL".into(),
                guide: None,
                flat_fallback: false,
                partial: false,
                relax,
                spacing,
                automatic,
                guided,
                axes,
                layers: 0,
                move_boundary: false,
                tangent: None,
                density: density.map(|(factor, _, scan)| (factor, scan)),
                trial_factor: density.map_or(1., |(_, target, _)| target),
                density_footprint: None,
                relax_winner: false,
                inset: true,
                allow_tris,
            },
            joint_relax,
        };
        let budget = Budget::start(seconds);
        let maps = crate::source_constraints::read_maps(
            py,
            maps,
            &self.source.mesh.topology,
            self.source.flags.hidden_vertices.len(),
            &budget,
        )?;
        self.contest(
            py, slots, masks, &maps, selected, &options, &budget, allow_tris,
        )
    }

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
    #[pyo3(signature=(goal,protected,seconds))]
    fn construction_graph(
        &self,
        py: Python<'_>,
        goal: Option<&DiskGoal>,
        protected: HashSet<usize>,
        seconds: Option<f64>,
    ) -> PyResult<crate::graph_context::GraphContext> {
        if protected
            .iter()
            .any(|&v| v >= self.source.flags.hidden_vertices.len())
        {
            return Err(Error::Invalid("Invalid protected source rows").into());
        }
        self.graph(py, self.construction_positions(goal, &protected), seconds)
    }
    #[pyo3(signature=(goal,protected,seconds))]
    fn construction_density(
        &self,
        goal: Option<&DiskGoal>,
        protected: HashSet<usize>,
        seconds: Option<f64>,
    ) -> PyResult<Expanded> {
        if protected
            .iter()
            .any(|&v| v >= self.source.flags.hidden_vertices.len())
        {
            return Err(Error::Invalid("Invalid protected source rows").into());
        }
        self.density_source(self.construction_positions(goal, &protected), seconds)
    }
    fn density_source(
        &self,
        mut flat: HashMap<i64, (f64, f64, f64)>,
        seconds: Option<f64>,
    ) -> PyResult<Expanded> {
        if !crate::budget::valid_seconds(seconds) {
            return Err(Error::Invalid("Invalid Density source budget").into());
        }
        let budget = Budget::start(seconds);
        budget.check()?;
        if let Some(chart) = &self.chart {
            flat.extend(chart.working_positions());
        }
        let rows: Vec<_> = self.ring.iter().chain(&self.interior).copied().collect();
        let indices: HashMap<_, _> = rows.iter().enumerate().map(|(i, &v)| (v, i)).collect();
        let points = rows
            .iter()
            .map(|&v| {
                flat.get(&(v as i64))
                    .map(|&(x, y, z)| [x as f32, y as f32, z as f32])
                    .unwrap_or_else(|| self.source.point(v))
            })
            .collect();
        let faces = self
            .faces
            .iter()
            .map(|&f| {
                self.source
                    .corners(f)
                    .iter()
                    .map(|&v| indices[&(v as usize)])
                    .collect()
            })
            .collect();
        Ok(Expanded::mapped(self.ring.len(), points, faces))
    }
    #[pyo3(signature=(surface,dome,masks,protected,seconds))]
    fn relax(
        &self,
        py: Python<'_>,
        surface: Option<&crate::surface_projector::SurfaceProjector>,
        dome: Option<&crate::dome::DomeProjector>,
        masks: Vec<u8>,
        protected: Option<HashSet<usize>>,
        seconds: Option<f64>,
    ) -> PyResult<relaxation::Relaxed> {
        if !crate::budget::valid_seconds(seconds) {
            return Err(Error::Invalid("Invalid disk relaxation budget").into());
        }
        relaxation::run(
            self,
            py,
            surface,
            dome,
            &masks,
            protected,
            &Budget::start(seconds),
        )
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
    fn frame(&self) -> (Point, Point) {
        (self.center, self.normal)
    }
    fn boundary(&self) -> Vec<Point> {
        self.ring.iter().map(|&v| self.source.point(v)).collect()
    }
    fn chart(&self) -> Option<Chart> {
        self.chart.clone()
    }
    fn fitted_loops(&self) -> Option<usize> {
        self.fitted_loops
    }
    /// Diagnostic entry to the source-quad step-down. Production reaches it only after
    /// every ring layout was refused, which few inputs do.
    #[allow(clippy::too_many_arguments)]
    fn step_down_rows(
        &self,
        py: Python<'_>,
        slots: Vec<i32>,
        masks: Vec<u8>,
        axes: Vec<usize>,
        wanted: f64,
        relax: bool,
        seconds: Option<f64>,
    ) -> PyResult<Option<(Expanded, Vec<i32>)>> {
        if !wanted.is_finite()
            || (!slots.is_empty() && slots.len() != self.faces.len())
            || masks.iter().any(|v| !(1..=7).contains(v))
            || axes.iter().any(|&a| a > 2)
            || !crate::budget::valid_seconds(seconds)
        {
            return Err(Error::Invalid("Invalid step-down request").into());
        }
        py.detach(|| {
            let budget = Budget::start(seconds);
            budget.check()?;
            surface_rows::coarsen_source_quads(
                self, &slots, &masks, &axes, relax, wanted, true, &budget,
            )
        })
        .map_err(|error: Error| error.into())
    }
    /// Whether requesting the chart would have charted this concave forward-facing border.
    #[pyo3(name = "planar_concave")]
    fn kept_planar_concave(&self) -> bool {
        self.planar_concave
    }
    fn prepared_rows(&self) -> Option<(Expanded, Vec<i32>)> {
        self.rows.clone()
    }
    fn direct(&self) -> Option<Expanded> {
        self.direct.clone()
    }
    fn all_quads(&self) -> bool {
        self.faces
            .iter()
            .all(|&f| self.source.corners(f).len() == 4)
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
        mut positions: HashMap<i64, (f64, f64, f64)>,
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
            if let Some(chart) = &self.chart {
                positions.extend(chart.working_positions());
            }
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
