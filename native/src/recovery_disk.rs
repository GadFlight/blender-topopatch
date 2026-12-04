use super::*;
use crate::{reflection::MIRROR_DISTANCE, region_context::images::Image};

#[derive(Clone)]
pub(crate) struct Options {
    pub mode: String,
    pub loops: Option<usize>,
    pub goal: String,
    pub guide: Option<crate::surface_projector::SurfaceProjector>,
    pub flat_fallback: bool,
    pub partial: bool,
    pub relax: bool,
    pub spacing: usize,
    pub automatic: bool,
    pub guided: bool,
    pub axes: Vec<usize>,
    pub layers: usize,
    pub move_boundary: bool,
    pub tangent: Option<bool>,
    pub density: Option<(f64, i32)>,
    /// The original face count and its untouched faces minus the added border faces.
    pub density_footprint: Option<(usize, isize)>,
    /// The Density factor this disk's own faces must reach for the selection to meet its
    /// target count after a border change.
    pub trial_factor: f64,
    /// Relax Interior smooths only the layout that won, so the layouts compete as fitted.
    pub relax_winner: bool,
    /// A Density request matches the source's face sizes with inset rings (Adaptive
    /// Density); otherwise it compares rectangular and banded layouts (Alt Density).
    pub inset: bool,
    /// An odd rim may take one triangle.
    pub allow_tris: bool,
}

impl Options {
    fn density_counts(&self, replaced: usize, created: usize) -> (f64, f64) {
        let (original, offset) = self.density_footprint.unwrap_or((replaced, 0));
        (original as f64, created as f64 + offset as f64)
    }

    pub(crate) fn odd_density(&self, goal: &str, count: usize) -> bool {
        self.density.is_some()
            && self.inset
            && self.allow_tris
            && goal == "ORIGINAL"
            && self.guide.is_none()
            && !count.is_multiple_of(2)
    }

    /// Density factor, spacing and smoothing for physical surface rows, when `goal` admits them.
    pub(crate) fn row_request(&self, goal: &str) -> Option<(Option<f64>, usize, bool)> {
        (goal == "ORIGINAL" && self.mode == "ADAPTIVE" && self.guide.is_none()).then(|| {
            (
                self.density.map(|_| self.trial_factor),
                self.spacing.max(1),
                self.relax,
            )
        })
    }
}

#[derive(Default, Clone)]
pub(crate) struct FitStatus {
    pub folded: bool,
    pub missed: usize,
    pub outside: usize,
    pub fraction: f32,
    pub started: bool,
    pub level: Option<usize>,
    pub limited: bool,
    pub alternate: bool,
    /// Relax Interior was refused and the checked, unsmoothed layout stands.
    pub unrelaxed: bool,
    /// Ring count of a fitted inset, including the one automatic Loops settled on.
    pub loops: Option<usize>,
}

/// Why this request cannot fill a border of `count` edges, when the count is odd.
///
/// A quad interior needs an even border, unless that planner can place one triangle.
pub(crate) fn odd_refusal(count: usize, goal: &str, options: &Options) -> Option<String> {
    if count.is_multiple_of(2) {
        return None;
    }
    if options.density.is_some() {
        if options.odd_density(goal, count) {
            return None;
        }
        return Some(
            "This density mode needs an even boundary. Use Adaptive Fill for odd boundaries."
                .into(),
        );
    }
    match options.mode.as_str() {
        _ if options.allow_tris => None,
        "ADAPTIVE" => Some(format!(
            "This boundary has {count} edges. Adaptive Fill needs an even boundary for an all-quad fill. Choose Tris in Allowances or select an even boundary."
        )),
        "GRID" | "CONCENTRIC_GRID" => Some(
            "An odd boundary needs one triangle. Choose Tris in Allowances or select an even boundary."
                .into(),
        ),
        _ => None,
    }
}

pub(crate) enum FitFailure {
    Native(Problem),
    Search(PyErr),
}
impl From<Problem> for FitFailure {
    fn from(problem: Problem) -> Self {
        Self::Native(problem)
    }
}
impl From<Error> for FitFailure {
    fn from(error: Error) -> Self {
        Self::Native(error.into())
    }
}
impl From<PyErr> for FitFailure {
    fn from(error: PyErr) -> Self {
        Self::Search(error)
    }
}
impl FitFailure {
    /// The refusal text, for diagnostics.
    pub(crate) fn describe(&self, py: Python<'_>) -> String {
        match self {
            Self::Native(problem) => problem.clone().exception(py).to_string(),
            Self::Search(error) => error.to_string(),
        }
    }
    pub(crate) fn exception(self, py: Python<'_>) -> PyErr {
        match self {
            Self::Native(problem) => problem.exception(py),
            Self::Search(error) => error,
        }
    }
    pub(super) fn refused(&self, py: Python<'_>) -> bool {
        match self {
            Self::Native(problem) => problem.is_solve(),
            Self::Search(error) => error.is_instance_of::<crate::errors::SolveError>(py),
        }
    }
    pub(crate) fn timed_out(&self, py: Python<'_>) -> bool {
        match self {
            Self::Native(problem) => matches!(problem, Problem::Calculation(Error::Timeout)),
            Self::Search(error) => error.is_instance_of::<pyo3::exceptions::PyTimeoutError>(py),
        }
    }
    pub(crate) fn skip_candidate(&self, py: Python<'_>) -> bool {
        match self {
            Self::Native(Problem::Calculation(error)) => {
                matches!(error, Error::Solve(..) | Error::Reflection | Error::Timeout)
            }
            Self::Native(_) => true,
            Self::Search(error) => {
                error.is_instance_of::<crate::errors::SolveError>(py)
                    || error.is_instance_of::<crate::errors::ReflectionError>(py)
                    || error.is_instance_of::<pyo3::exceptions::PyTimeoutError>(py)
            }
        }
    }
}

type Fitted = (Expanded, Option<Expanded>, FitStatus);

enum FitTarget {
    Chart(Chart),
    Goal(Box<(DiskGoal, crate::goal_projection::GoalProjection)>),
}

impl DiskInput {
    fn fit_target(
        &self,
        goal_name: &str,
        options: &Options,
        masks: &[u8],
        budget: &Budget,
    ) -> Result<FitTarget, Problem> {
        if let Some(chart) = &self.chart {
            return Ok(FitTarget::Chart(
                chart.with_seam(options.axes.clone(), MIRROR_DISTANCE)?,
            ));
        }
        let name = if options.guide.is_some() {
            "FLAT"
        } else {
            goal_name
        };
        let mut goal =
            self.goal_owned(name.into(), 1., options.flat_fallback, budget.remaining())?;
        if let Some(guide) = &options.guide {
            goal.surface = Some(guide.clone());
        }
        let projection = self
            .projection(&goal, 1., masks.to_vec(), options.partial)?
            .with_seam(options.axes.clone(), MIRROR_DISTANCE)?;
        Ok(FitTarget::Goal(Box::new((goal, projection))))
    }

    fn prepared_fit(
        &self,
        goal_name: &str,
        options: &Options,
        masks: &[u8],
        budget: &Budget,
    ) -> Result<Option<Fitted>, Error> {
        let mut status = FitStatus {
            fraction: 1.,
            ..Default::default()
        };
        if let Some(direct) = &self.direct {
            return Ok(Some((direct.clone(), None, status)));
        }
        if options.odd_density(goal_name, self.ring.len())
            && self.complete_rim
            && !self.faces.is_empty()
        {
            let wanted = self.faces.len() as f64 * options.trial_factor;
            let (layout, _, limited) = surface_rows::odd_inset(
                self,
                None,
                masks,
                &options.axes,
                options.relax,
                budget,
                Some(wanted),
            )?;
            status.started = true;
            status.limited = limited;
            return Ok(Some((layout, None, status)));
        }
        let rows = match (&self.rows, options.row_request(goal_name)) {
            (Some((layout, _)), _) => Some(layout.clone()),
            // Preparation already tried exactly this request.
            (None, Some(request)) if self.row_probe != Some(request) => {
                let (factor, spacing, relax) = request;
                surface_rows::build(
                    self,
                    &[],
                    masks,
                    &options.axes,
                    factor,
                    spacing,
                    relax,
                    budget,
                )?
                .map(|(layout, _)| layout)
            }
            _ => None,
        };
        if let Some(layout) = rows {
            status.started = true;
            // Surface rows report the coarseness they used; an inset reports its rings.
            status.level = (options.mode == "ADAPTIVE" && options.density.is_none())
                .then_some(options.spacing.max(1));
            status.loops = self.fitted_loops;
            return Ok(Some((layout, None, status)));
        }
        Ok(None)
    }
    pub(super) fn fit(
        &self,
        py: Python<'_>,
        goal_name: &str,
        options: &Options,
        masks: &[u8],
        budget: &Budget,
        cache: Option<&mut crate::density_inset::InsetCache>,
    ) -> Result<Fitted, FitFailure> {
        if goal_name == "FLAT" && options.guide.is_none() {
            py.detach(|| {
                let points: Vec<_> = self.ring.iter().map(|&v| self.source.point(v)).collect();
                let (_, _, simple) = crate::goal_projection::flat_outline(&points, &self.ring, budget)?;
                if simple {
                    Ok(())
                } else {
                    Err(Problem::vertices(
                        "The fixed border crosses or collapses in its working plane. Flat needs a simple outline.",
                        self.ring.iter().copied(),
                    ))
                }
            })?;
        }
        if let Some(reason) = odd_refusal(self.ring.len(), goal_name, options) {
            return Err(FitFailure::Native(Problem::message(&reason)));
        }
        if let Some(result) = py.detach(|| self.prepared_fit(goal_name, options, masks, budget))? {
            return Ok(result);
        }
        let mut status = FitStatus {
            fraction: 1.,
            ..Default::default()
        };
        let target = py.detach(|| self.fit_target(goal_name, options, masks, budget))?;
        let (chart, goal, completion) = match &target {
            FitTarget::Chart(chart) => (Some(chart), None, None),
            FitTarget::Goal(pair) => (None, Some(&pair.0), Some(&pair.1)),
        };
        let active_surface = goal.and_then(|g| g.surface.as_ref());
        let projected = goal.is_some_and(|g| {
            g.surface.is_some()
                || g.dome.is_some()
                || g.changes_boundary(self)
                || !options.axes.is_empty()
        });
        let search_goal = completion.filter(|_| projected);
        let graph = self.construction_graph(py, goal, HashSet::new(), budget.remaining())?;
        let normal = if chart.is_some() {
            [0., 0., 1.]
        } else {
            self.normal
        };
        let working_masks = chart.as_ref().map_or_else(|| masks.to_vec(), |c| c.masks());
        let mut scored_relaxation = None;
        let mut surface = None;
        let candidate = if let Some((factor, scan)) = options.density {
            let ring: Vec<_> = (0..self.ring.len()).collect();
            let hints = graph.point_hints(ring.clone(), budget.remaining())?;
            let mut queue = graph.rim_queue(
                py,
                ring,
                None,
                hints,
                chart.cloned(),
                1.,
                budget.remaining(),
                !working_masks.is_empty(),
            )?;
            let source = if self.all_quads() {
                Some(self.construction_density(goal, HashSet::new(), budget.remaining())?)
            } else {
                None
            };
            if !options.inset {
                // Alt Density chooses among rectangular and banded layouts by face count
                // and fitted quality, not by matching the source's face sizes.
                let reference = self.faces.len();
                let target = ((reference as f64 * options.trial_factor)
                    .min(usize::MAX as f64)
                    .round() as usize)
                    .max(1)
                    .max((self.ring.len() / 2).saturating_sub(1));
                let plan =
                    queue.density_plan(py, target, working_masks.clone(), MIRROR_DISTANCE)?;
                let (candidate, limited) = crate::density_plan::run(
                    &plan,
                    py,
                    normal,
                    working_masks.clone(),
                    MIRROR_DISTANCE,
                    reference,
                    options.trial_factor,
                    target,
                    source,
                    search_goal,
                    chart,
                    1.,
                    budget.remaining(),
                )?;
                // Without a refinement window an unfinished comparison is not an answer.
                if limited && crate::budget::refinement_left(1.).is_none() {
                    return Err(Error::Timeout.into());
                }
                status.limited = limited;
                candidate
            } else {
                let rows: Vec<_> = self.faces.iter().copied().collect();
                let baseline = &self.size_baseline[usize::from(factor < 1.)];
                let sizes = if let Some(&saved) = baseline.get() {
                    saved
                } else {
                    let sizes = crate::density_inset::region_sizes(
                        &self.source,
                        &rows,
                        &HashMap::new(),
                        factor < 1.,
                    )?;
                    let _ = baseline.set(sizes);
                    sizes
                };
                if options.relax
                    && goal_name == "ORIGINAL"
                    && options.guide.is_none()
                    && !options.partial
                    && !goal.is_some_and(|g| g.folded)
                {
                    let keys: BTreeSet<_> = rows
                        .iter()
                        .flat_map(|&f| self.source.corners(f).iter().map(|&v| v as usize))
                        .collect();
                    let indices: HashMap<_, _> =
                        keys.iter().enumerate().map(|(i, &v)| (v, i)).collect();
                    surface = Some((
                        keys.into_iter().map(|v| self.source.point(v)).collect(),
                        rows.iter()
                            .map(|&f| {
                                self.source
                                    .corners(f)
                                    .iter()
                                    .map(|&v| indices[&(v as usize)])
                                    .collect()
                            })
                            .collect(),
                    ));
                }
                let (candidate, scored) = crate::density_inset::inset_owned(
                    py,
                    &mut queue,
                    source,
                    normal,
                    working_masks.clone(),
                    MIRROR_DISTANCE,
                    chart,
                    1.,
                    search_goal,
                    factor < 1.,
                    rows.len(),
                    options.trial_factor,
                    scan,
                    options.relax,
                    Some(sizes),
                    budget.remaining(),
                    surface.clone(),
                    cache,
                )?
                .ok_or(Error::Solve(
                    "No inset layout fits the requested density.",
                    0,
                ))?;
                scored_relaxation = scored;
                candidate
            }
        } else if self.ring.len() % 2 == 1 && matches!(options.mode.as_str(), "ADAPTIVE" | "GRID") {
            // One triangle leaves an even border for quads: compare every place for it.
            let ring: Vec<_> = (0..self.ring.len()).collect();
            if options.mode == "ADAPTIVE" {
                status.level = Some(1);
            }
            if ring.len() == 3 {
                let points = ring
                    .iter()
                    .map(|&i| {
                        let (x, y, z) = graph.graph.points[i];
                        [x as f32, y as f32, z as f32]
                    })
                    .collect();
                Expanded::mapped(3, points, vec![ring])
            } else {
                let mut ears = crate::mixed_positions::EarPositions::from_shared(
                    py,
                    graph.graph.clone(),
                    ring,
                    normal,
                    working_masks.clone(),
                    MIRROR_DISTANCE,
                    budget.remaining(),
                    None,
                )?;
                let ((candidate, _, _, limited, _), ..) = crate::mixed_search::run(
                    &mut ears,
                    py,
                    chart.cloned(),
                    1.,
                    None,
                    search_goal.cloned(),
                )?
                .ok_or(Error::Solve(
                    "No valid one-triangle placement was found for this boundary.",
                    0,
                ))?;
                status.limited = limited;
                candidate
            }
        } else if options.mode != "ADAPTIVE" {
            let ring: Vec<_> = (0..self.ring.len()).collect();
            let c = || chart.cloned();
            let axes = if chart.is_some() {
                Vec::new()
            } else {
                options.axes.clone()
            };
            let mixed = options.mode == "CONCENTRIC_GRID";
            let hints = graph.point_hints(ring.clone(), budget.remaining())?;
            let fixed = |loops: usize, reference: Option<usize>| -> PyResult<Option<Expanded>> {
                if loops.saturating_add(1).saturating_mul(ring.len()) > 65536 {
                    return Ok(None);
                }
                let mut queue = if mixed {
                    Some(graph.rim_queue(
                        py,
                        ring.clone(),
                        None,
                        hints.clone(),
                        c(),
                        1.,
                        budget.remaining(),
                        !working_masks.is_empty(),
                    )?)
                } else {
                    None
                };
                let points = ring
                    .iter()
                    .map(|&i| {
                        let (x, y, z) = graph.graph.points[i];
                        [x as f32, y as f32, z as f32]
                    })
                    .collect();
                let layout = crate::concentric_grid::loops_owned(
                    py,
                    points,
                    normal,
                    loops,
                    mixed,
                    queue.as_mut(),
                    reference,
                    working_masks.clone(),
                    MIRROR_DISTANCE,
                    chart,
                    1.,
                    axes.clone(),
                    budget.remaining(),
                    search_goal.filter(|_| !axes.is_empty()),
                )?;
                if layout.is_some() || !mixed || loops == 0 {
                    return Ok(layout);
                }
                Ok(crate::concentric_grid::select(
                    &graph,
                    py,
                    ring.clone(),
                    normal,
                    working_masks.clone(),
                    MIRROR_DISTANCE,
                    None,
                    hints.clone(),
                    c(),
                    1.,
                    budget.remaining(),
                    crate::work_queue::Seam::new(axes.clone(), MIRROR_DISTANCE)?,
                    Some(loops),
                )?
                .1)
            };
            let simple = || -> PyResult<Option<Expanded>> {
                Ok(graph
                    .simple_grid(
                        py,
                        ring.clone(),
                        normal,
                        working_masks.clone(),
                        None,
                        c(),
                        1.,
                        budget.remaining(),
                        axes.clone(),
                    )?
                    .1)
            };
            if options.mode == "GRID" {
                simple()?.ok_or(Error::Solve("No grid fits this border.", 0))?
            } else if let Some(loops) = options.loops {
                let selected = fixed(loops, Some(self.faces.len()))?;
                match selected {
                    Some(layout) => layout,
                    None if mixed && loops == 0 => {
                        simple()?.ok_or(Error::Solve("No grid fits this border.", 0))?
                    }
                    None => {
                        return Err(
                            Error::Solve("The requested concentric loops do not fit.", 0).into(),
                        );
                    }
                }
            } else {
                let low = mixed
                    && !self.faces.is_empty()
                    && self.faces.len() <= ring.len()
                    && self.all_quads();
                let selected = if mixed && !low {
                    match graph.concentric_grid(
                        py,
                        ring.clone(),
                        normal,
                        working_masks.clone(),
                        MIRROR_DISTANCE,
                        None,
                        hints.clone(),
                        c(),
                        1.,
                        budget.remaining(),
                        axes.clone(),
                    ) {
                        Ok((_, v)) => v,
                        Err(e) if e.is_instance_of::<crate::errors::SolveError>(py) => None,
                        Err(e) => return Err(e.into()),
                    }
                } else if mixed {
                    None
                } else {
                    graph.concentric(
                        py,
                        ring.clone(),
                        normal,
                        working_masks.clone(),
                        c(),
                        1.,
                        budget.remaining(),
                    )?
                };
                let selected = if selected.is_none() && mixed {
                    match fixed(1, if low { Some(self.faces.len()) } else { None }) {
                        Ok(v) => v,
                        Err(e) if e.is_instance_of::<crate::errors::SolveError>(py) => None,
                        Err(e) => return Err(e.into()),
                    }
                } else {
                    selected
                };
                if let Some(layout) = selected {
                    layout
                } else {
                    status.alternate = true;
                    simple()?.ok_or(Error::Solve("No tested layout fits this border.", 0))?
                }
            }
        } else {
            let boundary =
                graph.boundary(py, (0..self.ring.len()).collect(), budget.remaining())?;
            let spacing_seconds = if active_surface.is_some() {
                budget.remaining().map_or(0.1, |s| (s * 0.05).min(0.1))
            } else {
                0.
            };
            let search = Budget::start(budget.remaining().map(|s| (s - spacing_seconds).max(0.)));
            let ((mut candidate, _, _, limited, _), level) = boundary
                .adaptive_layout(
                    py,
                    normal,
                    working_masks.clone(),
                    options.spacing,
                    options.automatic,
                    search.remaining(),
                    chart.cloned(),
                    1.,
                    search_goal.cloned(),
                )?
                .ok_or(Error::Solve("No adaptive layout fits this border.", 0))?;
            status.level = Some(level);
            status.limited = limited;
            if options.guided && level == 1 {
                match boundary.guided(
                    py,
                    &candidate,
                    normal,
                    working_masks.clone(),
                    chart,
                    1.,
                    search_goal,
                    search.remaining(),
                ) {
                    Ok((chosen, _, limited, ..)) => {
                        status.limited |= limited;
                        if let Some((layout, _, _)) = chosen {
                            candidate = layout;
                        }
                    }
                    Err(e) if e.is_instance_of::<pyo3::exceptions::PyTimeoutError>(py) => {
                        status.limited = true
                    }
                    Err(e) => return Err(e.into()),
                }
            }
            if spacing_seconds > 0.
                && let Some(g) = search_goal
                && let Some((polished, ..)) = g.polish(
                    py,
                    &candidate,
                    &boundary,
                    Some(
                        budget
                            .remaining()
                            .unwrap_or(spacing_seconds)
                            .min(spacing_seconds),
                    ),
                )?
            {
                candidate = polished;
            }
            candidate
        };
        py.detach(|| {
            complete_candidate(
                &candidate,
                &target,
                options,
                masks,
                status,
                surface.as_ref(),
                scored_relaxation,
                budget,
            )
        })
        .map_err(Into::into)
    }
}

/// Fit one selected layout to the requested surface, then validate its relaxation.
#[allow(clippy::too_many_arguments)]
fn complete_candidate(
    candidate: &Expanded,
    target: &FitTarget,
    options: &Options,
    masks: &[u8],
    mut status: FitStatus,
    surface: Option<&crate::physical_relax::GuideMesh>,
    scored_relaxation: Option<(Expanded, Expanded)>,
    budget: &Budget,
) -> Result<Fitted, Error> {
    let stop = if options.mode == "ADAPTIVE" {
        None
    } else {
        budget.remaining()
    };
    let completion_budget = Budget::start(stop);
    let layout = match target {
        FitTarget::Chart(chart) => {
            status.started = true;
            chart
                .map_expansion(candidate, 1., &completion_budget)?
                .ok_or(Error::Solve("Mapped fill folds.", 0))?
        }
        FitTarget::Goal(pair) => {
            let (goal, projection) = pair.as_ref();
            let (layout, missed, outside, fraction) = projection
                .complete_owned(candidate, &completion_budget)?
                .ok_or(Error::Solve("Projected fill folds.", 0))?;
            status.missed = missed;
            status.outside = outside;
            status.fraction = fraction;
            status.folded = goal.folded;
            status.started = goal.surface.as_ref().is_some_and(|s| s.distance() > 0.);
            layout
        }
    };
    let relaxed = if let Some(guide_mesh) = surface {
        if let Some((scored, relaxed)) = scored_relaxation
            && scored.input == layout.input
        {
            Some(relaxed)
        } else {
            let guide = crate::physical_relax::guide(guide_mesh, budget)?;
            Some(
                crate::physical_relax::run_guided(
                    &layout,
                    masks,
                    MIRROR_DISTANCE,
                    &[],
                    budget,
                    Some(&guide),
                )?
                .map_err(|_| Error::Solve("Source relaxation folded a face.", 0))?,
            )
        }
    } else if options.relax {
        Some(
            crate::completed_relax::run_owned(
                &layout,
                masks,
                MIRROR_DISTANCE,
                &Budget::start(stop),
            )?
            .1
            .ok_or(Error::Solve("Relaxed fill folds.", 0))?,
        )
    } else {
        None
    };
    Ok((layout, relaxed, status))
}

pub(crate) type Record = (
    Vec<usize>,
    Vec<usize>,
    Vec<usize>,
    Vec<usize>,
    Vec<(usize, usize)>,
    Expanded,
    Option<Expanded>,
    bool,
);
pub(crate) struct Finished {
    pub records: Vec<Record>,
    pub status: FitStatus,
    pub phase: RegionContext,
    pub moved: Vec<(usize, Point)>,
}
pub(crate) fn finish(
    disk: DiskInput,
    py: Python<'_>,
    images: Vec<Image>,
    maps: crate::source_constraints::Maps,
    options: &Options,
    flat: bool,
    budget: &Budget,
) -> Result<Finished, FitFailure> {
    let members: BTreeSet<_> = disk.ring.iter().copied().collect();
    let masks: Vec<_> = images
        .iter()
        .filter_map(|(r, _, m, _)| (*m != 0 && r.iter().all(|v| members.contains(v))).then_some(*m))
        .collect();
    let goal = if flat { "FLAT" } else { &options.goal };
    let (layout, relaxed, status) = disk.fit(py, goal, options, &masks, budget, None)?;
    py.detach(|| {
        finish_geometry(
            disk, images, maps, options, goal, &members, layout, relaxed, status, budget,
        )
    })
    .map_err(Into::into)
}

#[allow(clippy::too_many_arguments)]
fn finish_geometry(
    disk: DiskInput,
    images: Vec<Image>,
    maps: crate::source_constraints::Maps,
    options: &Options,
    goal: &str,
    members: &BTreeSet<usize>,
    layout: Expanded,
    relaxed: Option<Expanded>,
    status: FitStatus,
    budget: &Budget,
) -> Result<Finished, Problem> {
    let stop = if options.mode == "ADAPTIVE" {
        Budget::start(None)
    } else {
        budget.clone()
    };
    // A fill planned from an unselected mirror image selects only the user's copy. When no
    // image carries a selection (a vertex-mode border), the planned image is the user's.
    let planned_selected =
        images.first().is_none_or(|image| image.3) || !images.iter().any(|image| image.3);
    let copies = crate::circle_finish::reflected_copies(
        &disk.source,
        relaxed.as_ref().unwrap_or(&layout),
        members,
        images,
        &HashMap::new(),
        &stop,
    )?;
    let ((faces, edges, inside, _, counts), _, _) = disk.source_record();
    let mut records = vec![(
        disk.ring,
        faces,
        edges,
        inside,
        counts,
        layout,
        relaxed,
        planned_selected,
    )];
    records.extend(copies.into_iter().map(|c| {
        (
            c.ring, c.faces, c.edges, c.vertices, c.counts, c.layout, None, c.selected,
        )
    }));
    let goal_tangent = options.tangent.unwrap_or(goal != "FLAT");
    let (phase, moved) = finish_records(
        &disk.source,
        &mut records,
        maps,
        options.layers,
        options.move_boundary,
        goal_tangent,
        goal == "ORIGINAL",
        &stop,
    )?;
    Ok(Finished {
        records,
        status,
        phase,
        moved,
    })
}

/// Splice finished records into the source mesh and relax their surroundings.
#[allow(clippy::too_many_arguments)]
fn finish_records(
    source: &RegionContext,
    records: &mut [Record],
    maps: crate::source_constraints::Maps,
    layers: usize,
    move_boundary: bool,
    tangent: bool,
    original_surface: bool,
    stop: &Budget,
) -> Result<(RegionContext, Vec<(usize, Point)>), Problem> {
    let compose = |records: &[Record]| -> Result<_, Problem> {
        let edits = records
            .iter()
            .map(
                |(ring, faces, edges, vertices, _, layout, relaxed, selected)| {
                    (
                        ring.clone(),
                        faces.clone(),
                        edges.clone(),
                        vertices.clone(),
                        relaxed.as_ref().unwrap_or(layout).input.as_ref().clone(),
                        *selected,
                    )
                },
            )
            .collect();
        let composed = crate::splice::compose_shared(
            &source.mesh,
            edits,
            Vec::new(),
            source
                .flags
                .mesh_columns()
                .into_iter()
                .map(|v| v.as_slice())
                .collect(),
        )?;
        let phase = crate::mesh_input::composed_context(composed)?;
        let created = phase
            .origin
            .as_ref()
            .unwrap()
            .created
            .iter()
            .flatten()
            .map(|&v| v as usize)
            .collect();
        let (moved, failure) = crate::local_relaxation::border::finish_owned(
            &phase,
            source,
            records.iter().flat_map(|r| r.0.iter().copied()).collect(),
            records.iter().flat_map(|r| r.1.iter().copied()).collect(),
            created,
            layers,
            move_boundary,
            maps.clone(),
            tangent,
            true,
            original_surface,
            stop,
        )?;
        if let Some(failure) = failure {
            return Err(Problem::Projection(failure));
        }
        Ok((phase, moved))
    };
    let (phase, moved) = compose(records)?;
    let origin = phase.origin.as_ref().unwrap();
    let created = origin
        .created
        .iter()
        .flatten()
        .map(|&f| f as usize)
        .collect();
    use crate::region_context::untangle::{exterior_contacts, worsened};
    let crossed = exterior_contacts(&phase, &created, &moved, stop)?;
    if crossed.is_empty() {
        return Ok((phase, moved));
    }
    let replaced = records.iter().flat_map(|r| r.1.iter().copied()).collect();
    let before = exterior_contacts(source, &replaced, &[], stop)?;
    let original_rows = origin.faces.clone();
    let mut turned = worsened(&before, &crossed, |f| original_rows[f] as usize);
    if turned.is_empty() {
        return Ok((phase, moved));
    }
    let refusal = || Problem::message("The replacement would cross an unselected face.");
    let masks: Vec<_> = maps.iter().map(|(axis, _)| 1u8 << axis).collect();
    if !crate::region_context::untangle::mirrored_faces(
        &phase,
        &created,
        &mut turned,
        &masks,
        stop,
    )? || turned.iter().any(|&f| phase.corners(f).len() != 4)
    {
        return Err(refusal());
    }
    // A cyclic rotation gives a nonplanar quad its other tessellation diagonal.
    // Recompose because publication and attribute transfer use the stored cycles.
    for (record, rows) in records.iter_mut().zip(origin.created.iter()) {
        let selected: Vec<_> = rows
            .iter()
            .enumerate()
            .filter_map(|(i, &row)| turned.contains(&(row as usize)).then_some(i))
            .collect();
        if selected.is_empty() {
            continue;
        }
        for layout in std::iter::once(&mut record.5).chain(record.6.iter_mut()) {
            let (n, points, mut faces) = layout.input.as_ref().clone();
            for &i in &selected {
                faces[i].rotate_left(1);
            }
            *layout = Expanded::mapped(n, points, faces);
        }
    }
    let (phase, moved) = compose(records)?;
    let crossed = exterior_contacts(&phase, &created, &moved, stop)?;
    if !worsened(&before, &crossed, |f| original_rows[f] as usize).is_empty() {
        return Err(refusal());
    }
    if !crate::region_context::untangle::check_changed_faces(
        &phase, &created, &turned, &moved, stop,
    )? {
        return Err(Problem::message(
            "The replacement intersects after fitting its border.",
        ));
    }
    Ok((phase, moved))
}

/// Relax the surroundings of faces that keep their topology, after `coordinates` moved
/// their vertices, and return every surrounding vertex that moved.
#[allow(clippy::too_many_arguments)]
pub(crate) fn relaxed_surroundings(
    source: &RegionContext,
    ring: &[usize],
    faces: &[usize],
    coordinates: &[(usize, Point)],
    maps: crate::source_constraints::Maps,
    layers: usize,
    move_boundary: bool,
    tangent: bool,
    budget: &Budget,
) -> Result<Vec<(usize, Point)>, Problem> {
    let (moved, failure) = surroundings(
        source,
        ring,
        faces,
        coordinates,
        maps,
        layers,
        move_boundary,
        tangent,
        budget,
    )?;
    match failure {
        Some(failure) => Err(Problem::Projection(failure)),
        None => Ok(moved),
    }
}

/// `relaxed_surroundings`, with a projection failure returned beside what moved.
#[allow(clippy::too_many_arguments)]
pub(crate) fn surroundings(
    source: &RegionContext,
    ring: &[usize],
    faces: &[usize],
    coordinates: &[(usize, Point)],
    maps: crate::source_constraints::Maps,
    layers: usize,
    move_boundary: bool,
    tangent: bool,
    budget: &Budget,
) -> Result<crate::local_relaxation::border::Finished, Problem> {
    let composed = crate::splice::compose_shared(
        &source.mesh,
        Vec::new(),
        coordinates.to_vec(),
        source
            .flags
            .mesh_columns()
            .into_iter()
            .map(|v| v.as_slice())
            .collect(),
    )?;
    let phase = crate::mesh_input::composed_context(composed)?;
    let origin = phase.origin.as_ref().unwrap();
    let rows = faces
        .iter()
        .filter_map(|&f| (origin.faces[f] >= 0).then_some(origin.faces[f] as usize))
        .collect();
    let (moved, failure) = crate::local_relaxation::border::finish_owned(
        &phase,
        source,
        ring.to_vec(),
        faces.iter().copied().collect(),
        rows,
        layers,
        move_boundary,
        maps,
        tangent,
        false,
        false,
        budget,
    )?;
    Ok((
        moved
            .into_iter()
            .map(|(row, point)| (origin.originals[row] as usize, point))
            .collect(),
        failure,
    ))
}

/// A finished two-rim fill: the spliced mesh, moved surroundings, its records, and for a
/// Density request the face sizes before and after, followed by the search limit.
pub(crate) type BandFill = (
    crate::mesh_input::Composition,
    Vec<(usize, Point)>,
    Vec<Record>,
    Option<((f64, f64), (f64, f64))>,
    bool,
);

/// Fill the strip between two fixed rims, with its mirrored copies, as one finished result.
///
/// The first band is planned; Relax Interior smooths it against the faces it replaces;
/// a strip that crosses itself is refused. Each mirrored band receives the reflected
/// layout. Both rims stay fixed while the surroundings relax.
#[allow(clippy::too_many_arguments)]
pub(crate) fn fill_band(
    source: &RegionContext,
    py: Python<'_>,
    band: (Vec<Vec<usize>>, Vec<usize>),
    copies: Vec<(u8, Vec<Vec<usize>>, Vec<usize>)>,
    initial: Vec<(usize, Point)>,
    masks: Vec<u8>,
    density: f64,
    allow_tris: bool,
    count_target: bool,
    scan: i32,
    relax: bool,
    layers: usize,
    tangent: bool,
    maps: crate::source_constraints::Maps,
    measure: Option<(bool, f64)>,
    budget: &Budget,
) -> PyResult<BandFill> {
    let (phase, moved, records, sizes, limited) = band_finished(
        source,
        py,
        band,
        copies,
        initial,
        masks,
        density,
        allow_tris,
        count_target,
        scan,
        relax,
        layers,
        tangent,
        maps,
        measure,
        budget,
    )?;
    Ok((
        crate::mesh_input::shared_composition(&phase)?,
        moved,
        records,
        sizes,
        limited,
    ))
}

/// A finished two-rim fill before it is exported: the spliced phase, moved surroundings,
/// records, Density sizes and the search limit.
pub(crate) type BandFinished = (
    RegionContext,
    Vec<(usize, Point)>,
    Vec<Record>,
    Option<((f64, f64), (f64, f64))>,
    bool,
);

#[allow(clippy::too_many_arguments)]
pub(crate) fn band_finished(
    source: &RegionContext,
    py: Python<'_>,
    band: (Vec<Vec<usize>>, Vec<usize>),
    copies: Vec<(u8, Vec<Vec<usize>>, Vec<usize>)>,
    initial: Vec<(usize, Point)>,
    masks: Vec<u8>,
    density: f64,
    allow_tris: bool,
    count_target: bool,
    scan: i32,
    relax: bool,
    layers: usize,
    tangent: bool,
    maps: crate::source_constraints::Maps,
    measure: Option<(bool, f64)>,
    budget: &Budget,
) -> PyResult<BandFinished> {
    let (rings, faces) = band;
    let plan = crate::band_build::prepare(
        source,
        py,
        rings,
        faces.clone(),
        initial.clone(),
        masks.clone(),
        density,
        allow_tris,
        count_target,
        scan,
        None,
        budget.remaining(),
    )?;
    let limited = plan.limited;
    let relaxed = if relax {
        let smoothed = py.detach(|| -> Result<_, Error> {
            let guide = if faces.is_empty() {
                None
            } else {
                let keys: BTreeSet<_> = faces
                    .iter()
                    .flat_map(|&f| source.corners(f).iter().map(|&v| v as usize))
                    .collect();
                let rows: HashMap<_, _> = keys.iter().enumerate().map(|(i, &v)| (v, i)).collect();
                let mesh = (
                    keys.iter().map(|&v| source.point(v)).collect(),
                    faces
                        .iter()
                        .map(|&f| {
                            source
                                .corners(f)
                                .iter()
                                .map(|&v| rows[&(v as usize)])
                                .collect()
                        })
                        .collect(),
                );
                Some(crate::physical_relax::guide(&mesh, budget)?)
            };
            crate::physical_relax::run_guided(
                &plan.layout,
                &masks,
                MIRROR_DISTANCE,
                &[],
                budget,
                guide.as_ref(),
            )
        })?;
        Some(smoothed.map_err(|refusal| refusal.error())?)
    } else {
        None
    };
    let layout = relaxed.as_ref().unwrap_or(&plan.layout).clone();
    let clear =
        py.detach(|| crate::band_intersection::valid(&layout.input.1, &layout.input.2, budget))?;
    if !clear {
        return Err(crate::errors::SolveError::new_err(
            "The band intersects itself between its fixed rims.",
        ));
    }
    let record =
        |plan: crate::band_build::BandPlan, relaxed: Option<Expanded>, selected| -> Record {
            let (ring, faces, edges, vertices, counts) = plan.record;
            (
                ring,
                faces,
                edges,
                vertices,
                counts,
                plan.layout,
                relaxed,
                selected,
            )
        };
    let mut records = vec![record(plan, relaxed, true)];
    for (mask, rings, faces) in copies {
        let selected = faces
            .iter()
            .any(|&f| source.flags.selected_faces.get(f).is_some_and(|&s| s != 0))
            || rings.iter().flatten().all(|&v| {
                source
                    .flags
                    .selected_vertices
                    .get(v)
                    .is_some_and(|&s| s != 0)
            });
        let copy = crate::band_build::prepare(
            source,
            py,
            rings,
            faces,
            initial.clone(),
            Vec::new(),
            density,
            allow_tris,
            count_target,
            scan,
            Some((mask, layout.input.as_ref().clone())),
            budget.remaining(),
        )?;
        records.push(record(copy, None, selected));
    }
    let (phase, moved) = report(
        py,
        py.detach(|| {
            finish_records(
                source,
                &mut records,
                maps,
                layers,
                false,
                tangent,
                true,
                budget,
            )
        }),
    )?;
    let sizes = measure
        .map(|(fine_end, _)| -> Result<_, Error> {
            let replaced: Vec<_> = records.iter().flat_map(|r| r.1.iter().copied()).collect();
            let created: Vec<_> = phase
                .origin
                .as_ref()
                .unwrap()
                .created
                .iter()
                .flatten()
                .map(|&f| f as usize)
                .collect();
            let finished;
            let scored = if moved.is_empty() {
                &phase
            } else {
                finished = phase.with_mesh(&phase.mesh.updated(&moved)?)?;
                &finished
            };
            Ok((
                crate::density_inset::region_sizes(source, &replaced, &HashMap::new(), fine_end)?,
                crate::density_inset::region_sizes(scored, &created, &HashMap::new(), fine_end)?,
            ))
        })
        .transpose()?;
    if let Some(((before, after), (_, factor))) = sizes.zip(measure)
        && let Some(reason) = crate::density_inset::coarsening(count_target, factor, before, after)
    {
        return Err(crate::errors::SolveError::new_err(reason));
    }
    Ok((phase, moved, records, sizes, limited))
}

/// How one ordinary Original Surface disk gets its layout.
#[derive(Clone, Copy, PartialEq, Debug)]
pub(crate) enum Family {
    /// Rows constructed directly on the selected 3D triangles.
    Rows,
    /// Flat connectivity planned in the rim plane and fitted to the surface.
    Plane,
    /// Flat connectivity planned on the developed outline and transferred.
    Developed,
    /// A layout planned in the disk chart or the working plane and mapped back.
    Planned,
    /// Area-prioritized insets in the source's own quads.
    FaceInsets,
}

const ROWS_REFUSED: &str =
    "The 3D planner could not fit this Original Surface patch. Please report this as a bug.";
const ASYMMETRIC: &str = "The fitted rim layout does not preserve mesh symmetry.";
/// Prefix of a refusal that lists the reason each layout family gave.
const NO_LAYOUT: &str = "No tested layout passed its checks. ";

/// The Flat layout a transfer family fits to the surface, planned on `ctx`'s coordinates.
#[allow(clippy::too_many_arguments)]
fn template(
    ctx: &RegionContext,
    py: Python<'_>,
    ring: &[usize],
    faces: &BTreeSet<usize>,
    masks: &[u8],
    options: &Options,
    budget: &Budget,
) -> Result<(Expanded, FitStatus), FitFailure> {
    let flat = super::prepare_owned(
        ctx,
        ring.to_vec(),
        faces.iter().copied().collect(),
        Vec::new(),
        masks.to_vec(),
        "FLAT",
        false,
        Some(faces.iter().copied().collect()),
        budget.remaining(),
        Some(false),
        &options.axes,
        None,
        false,
        None,
        false,
        None,
    )?;
    let (layout, _, status) = flat.fit(py, "FLAT", options, masks, budget, None)?;
    Ok((layout, status))
}

impl DiskInput {
    /// The selected faces as the guide mesh Relax Interior smooths a fitted layout on.
    fn source_surface(&self) -> crate::physical_relax::GuideMesh {
        let keys: BTreeSet<_> = self
            .faces
            .iter()
            .flat_map(|&f| self.source.corners(f).iter().map(|&v| v as usize))
            .collect();
        let indices: HashMap<_, _> = keys.iter().enumerate().map(|(i, &v)| (v, i)).collect();
        (
            keys.iter().map(|&v| self.source.point(v)).collect(),
            self.faces
                .iter()
                .map(|&f| {
                    self.source
                        .corners(f)
                        .iter()
                        .map(|&v| indices[&(v as usize)])
                        .collect()
                })
                .collect(),
        )
    }

    /// One family's layout for this disk, with its smoothed form when requested.
    #[allow(clippy::too_many_arguments)]
    fn family_layout(
        &self,
        py: Python<'_>,
        family: Family,
        level: Option<i32>,
        masks: &[u8],
        mirrors: &[(usize, &[i32])],
        options: &Options,
        budget: &Budget,
    ) -> Result<Fitted, FitFailure> {
        let unrelaxed = Options {
            relax: false,
            ..options.clone()
        };
        // A source comparison plans its templates at a stated coarseness: a level, or
        // the automatic choice for a negative one. Density does not apply to them.
        let unrelaxed = match level {
            Some(level) => Options {
                automatic: level < 0,
                spacing: usize::try_from(level).unwrap_or(AUTOMATIC_COARSE_START),
                density: None,
                ..unrelaxed
            },
            None => unrelaxed,
        };
        let (layout, mut status) = match family {
            // Simple Fill's rows are the grid inset on the source faces with no rings.
            Family::Rows if options.mode == "GRID" => {
                let (layout, loops) = py.detach(|| {
                    surface_rows::inset(
                        self,
                        true,
                        Some(0),
                        masks,
                        &options.axes,
                        options.relax,
                        options.allow_tris,
                        budget,
                    )
                })?;
                let status = FitStatus {
                    fraction: 1.,
                    started: true,
                    loops: Some(loops),
                    ..Default::default()
                };
                return Ok((layout, None, status));
            }
            Family::Rows => {
                let fitted = py
                    .detach(|| self.prepared_fit("ORIGINAL", options, masks, budget))?
                    .ok_or(Error::Solve(ROWS_REFUSED, 0))?;
                return Ok(fitted);
            }
            Family::FaceInsets => {
                let layout = py.detach(|| {
                    surface_rows::face_insets(
                        self,
                        masks,
                        &options.axes,
                        options.trial_factor,
                        options.relax,
                        budget,
                    )
                })?;
                let status = FitStatus {
                    fraction: 1.,
                    started: true,
                    ..Default::default()
                };
                return Ok((layout, None, status));
            }
            Family::Planned => {
                let trace = std::env::var_os("TOPOPATCH_TRACE_FILL_WORKFLOW").is_some();
                let mut concave_chart = false;
                return loop {
                    let started = trace.then(std::time::Instant::now);
                    let mut disk = super::prepare_owned(
                        &self.source,
                        self.ring.clone(),
                        self.faces.iter().copied().collect(),
                        Vec::new(),
                        masks.to_vec(),
                        "ORIGINAL",
                        false,
                        Some(self.faces.iter().copied().collect()),
                        budget.remaining(),
                        Some(false),
                        &options.axes,
                        None,
                        false,
                        None,
                        false,
                        Some(concave_chart),
                    )?;
                    // Surface rows are their own family; this one plans in working coordinates.
                    disk.row_probe = options.row_request("ORIGINAL");
                    trace_duration(started, "planned input");
                    let started = trace.then(std::time::Instant::now);
                    let fit = disk.fit(py, "ORIGINAL", options, masks, budget, None);
                    trace_duration(started, "planned fit");
                    match fit {
                        Err(e) if e.refused(py) && disk.planar_concave && !concave_chart => {
                            concave_chart = true
                        }
                        result => break result,
                    }
                };
            }
            Family::Plane => {
                let (flat, status) = template(
                    &self.source,
                    py,
                    &self.ring,
                    &self.faces,
                    masks,
                    &unrelaxed,
                    budget,
                )?;
                let layout = py.detach(|| {
                    fit_connectivity(
                        &self.source,
                        self.ring.clone(),
                        self.faces.clone(),
                        flat.input.2.clone(),
                        flat.input.1.clone(),
                        budget,
                    )
                })?;
                (layout, status)
            }
            Family::Developed => {
                let chart = py.detach(|| Developed::shared(self, budget))?;
                let (coordinates, axes) = py.detach(|| -> Result<_, Error> {
                    let raw = chart.chart(budget)?;
                    if !mirrors.is_empty()
                        && let Some(aligned) = chart.aligned_all(&raw, mirrors, budget)?
                    {
                        return Ok((aligned, mirrors.iter().map(|&(a, _)| a).collect()));
                    }
                    Ok((raw, Vec::new()))
                })?;
                let developed = self
                    .source
                    .with_mesh(&self.source.mesh.updated(&coordinates)?)?;
                // The chart supplies connectivity. An edge rotation scored on this
                // artificial plane can make the same cells miss the physical surface.
                let planning = Options {
                    guided: false,
                    axes: Vec::new(),
                    ..unrelaxed
                };
                let chart_masks = if axes.is_empty() { &[] } else { masks };
                let mut targets = vec![planning.trial_factor];
                if planning
                    .density
                    .is_some_and(|(f, scan)| f > 1. && scan == 0)
                    && planning.trial_factor > 1.
                {
                    targets.extend(
                        crate::density_inset::density_neighborhoods(planning.trial_factor, -1)?
                            .into_iter()
                            .map(|(_, anchor, _)| anchor)
                            .filter(|&f| f > 1. && f < planning.trial_factor)
                            .take(5),
                    );
                }
                let mut first = None;
                let mut result = None;
                for trial_factor in targets {
                    budget.check()?;
                    let planning = Options {
                        trial_factor,
                        ..planning.clone()
                    };
                    let trial = (|| {
                        // Charting can use up the comparison window. A Flat plan that
                        // inherited it would discard its provisional template.
                        let (flat, status) = crate::budget::with_fresh_refinement(|| {
                            template(
                                &developed,
                                py,
                                &self.ring,
                                &self.faces,
                                chart_masks,
                                &planning,
                                budget,
                            )
                        })?;
                        let layout = py.detach(|| {
                            chart.transfer(
                                flat.input.1.clone(),
                                flat.input.2.clone(),
                                &axes,
                                budget,
                            )
                        })?;
                        Ok::<_, FitFailure>((layout, status))
                    })();
                    match trial {
                        Ok((layout, status)) => {
                            let advances = layout.input.2.len() > self.faces.len();
                            if result.is_none() || advances {
                                result = Some((layout, status));
                            }
                            if advances {
                                break;
                            }
                        }
                        Err(e) if e.skip_candidate(py) => {
                            first.get_or_insert(e);
                        }
                        Err(e) => return Err(e),
                    }
                }
                result.ok_or_else(|| {
                    first.unwrap_or_else(|| {
                        Error::Solve("No developed layout fits the selected surface.", 0).into()
                    })
                })?
            }
        };
        py.detach(|| -> Result<Fitted, Error> {
            if !masks.is_empty()
                && matches!(
                    crate::circle_construction::correspondence(&layout, masks, budget, false),
                    Err(Error::Solve(..) | Error::Reflection)
                )
            {
                return Err(Error::Solve(ASYMMETRIC, 0));
            }
            if !crate::work_queue::preserves_seam(
                &layout.input.1,
                &layout.input.2,
                &options.axes,
                MIRROR_DISTANCE,
            ) {
                return Err(Error::Solve(ASYMMETRIC, 0));
            }
            status.started = true;
            if !options.relax {
                return Ok((layout, None, status));
            }
            // Relax Interior applies to a transferred layout as it does to surface rows.
            // A refused smoothing step keeps the checked, unsmoothed fit.
            let guide = crate::physical_relax::guide(&self.source_surface(), budget)?;
            let relaxed = crate::physical_relax::run_guided(
                &layout,
                masks,
                MIRROR_DISTANCE,
                &[],
                budget,
                Some(&guide),
            )?
            .ok();
            status.unrelaxed = relaxed.is_none();
            Ok((layout, relaxed, status))
        })
        .map_err(Into::into)
    }
}

/// Finish one family's layout for `disk` into a composed, border-finished phase.
fn trace_duration(start: Option<std::time::Instant>, stage: &str) {
    if let Some(start) = start {
        eprintln!(
            "fill {stage} elapsed_ms={:.3}",
            start.elapsed().as_secs_f64() * 1000.
        );
    }
}

#[allow(clippy::too_many_arguments)]
fn finish_family(
    disk: &DiskInput,
    py: Python<'_>,
    family: Family,
    level: Option<i32>,
    images: &[Image],
    maps: &crate::source_constraints::Maps,
    options: &Options,
    budget: &Budget,
) -> Result<Finished, FitFailure> {
    let members: BTreeSet<_> = disk.ring.iter().copied().collect();
    let masks: Vec<_> = images
        .iter()
        .filter_map(|(r, _, m, _)| (*m != 0 && r.iter().all(|v| members.contains(v))).then_some(*m))
        .collect();
    // A developed chart keeps a single mirror as a reflection of one chart axis.
    let axes: BTreeSet<usize> = masks
        .iter()
        .flat_map(|&m| (0..3usize).filter(move |a| m & (1 << a) != 0))
        .collect();
    // A developed chart can keep one or two perpendicular mirrors as reflections.
    let mut mirrors = Vec::new();
    if (1..=2).contains(&axes.len()) {
        for &axis in &axes {
            if let Some((_, map)) = maps.iter().find(|(a, _)| *a == axis) {
                mirrors.push((axis, &map[..]));
            }
        }
        if mirrors.len() != axes.len() {
            mirrors.clear();
        }
    }
    let (layout, relaxed, status) =
        disk.family_layout(py, family, level, &masks, &mirrors, options, budget)?;
    let started = (family == Family::Planned
        && std::env::var_os("TOPOPATCH_TRACE_FILL_WORKFLOW").is_some())
    .then(std::time::Instant::now);
    let result = py
        .detach(|| {
            finish_geometry(
                disk.clone(),
                images.to_vec(),
                maps.clone(),
                options,
                "ORIGINAL",
                &members,
                layout,
                relaxed,
                status,
                budget,
            )
        })
        .map_err(Into::into);
    trace_duration(started, "planned finish");
    result
}

/// Working-coordinate Density layouts have to cover the same physical surface as rows.
fn check_planned_coverage(
    disk: &DiskInput,
    finished: &Finished,
    budget: &Budget,
) -> Result<(), FitFailure> {
    let record = &finished.records[0];
    if !surface_rows::covers_disk(disk, record.6.as_ref().unwrap_or(&record.5), budget)? {
        return Err(Error::Solve(
            crate::errors::reason::DENSITY_MISSES,
            crate::errors::reason::SURFACE_MISS,
        )
        .into());
    }
    Ok(())
}

#[derive(Default)]
struct DensityDistribution {
    reversed: bool,
    concentrated: bool,
    uneven: bool,
    deviation: Option<f64>,
}

fn density_distribution(
    disk: &DiskInput,
    finished: &Finished,
    options: &Options,
    area: Option<f64>,
    budget: &Budget,
) -> Result<DensityDistribution, Error> {
    use crate::density_inset::{physical_fit, region_sizes, reversed_spacing};
    let Some((factor, scan)) = options.density else {
        return Ok(DensityDistribution::default());
    };
    if factor == 1. {
        return Ok(DensityDistribution::default());
    }
    let replaced: Vec<_> = finished
        .records
        .iter()
        .flat_map(|record| record.1.iter().copied())
        .collect();
    let created: Vec<_> = finished
        .phase
        .origin
        .as_ref()
        .unwrap()
        .created
        .iter()
        .flatten()
        .map(|&f| f as usize)
        .collect();
    let before = region_sizes(&disk.source, &replaced, &HashMap::new(), factor < 1.)?;
    let positions: HashMap<_, _> = finished.moved.iter().copied().collect();
    let after = region_sizes(&finished.phase, &created, &positions, factor < 1.)?;
    let (original, made) = options.density_counts(replaced.len(), created.len());
    let ratio = made / original;
    let physical = area
        .filter(|_| (scan == 0 || factor >= 1.5 || ratio >= 1.5) && original > 0.)
        .map(|area| {
            physical_fit(
                &finished.phase,
                created.iter().copied(),
                area / factor,
                |v| {
                    positions
                        .get(&v)
                        .copied()
                        .unwrap_or_else(|| finished.phase.point(v))
                },
                budget,
            )
        })
        .transpose()?
        .flatten();
    let uneven = factor >= 1.5 && physical.is_some_and(|(_, error)| error > 2.);
    let concentrated = ratio >= 1.5
        && physical.is_some_and(|(relative, error)| {
            relative < 0.5
                || (error > 2.
                    && before.0 > 0.
                    && after.0 > 0.
                    && before.0 / after.0 < ratio.sqrt())
        });
    Ok(DensityDistribution {
        reversed: reversed_spacing(factor, before, after),
        concentrated,
        uneven,
        deviation: physical.map(|(_, error)| error),
    })
}

/// Compare the layout families of one ordinary Original Surface disk and finish the best.
///
/// Surface rows are preferred for a Density request, a surface that is not a single
/// sheet under its rim plane, and a manual coarseness above one; a single sheet also
/// tries Flat connectivity. Every disk then tries the developed transfer. Numeric
/// Density with a surrounding reference compares physical spacing and count error.
/// Count and measured layout decide other comparisons. A manual coarseness is
/// defined by surface rows, so their count is the reference. The first success opens
/// the refinement window for the rest. When every fitted family refuses, planning in working
/// coordinates follows with a fresh window, because one the refusals used up would make
/// its search keep the first improvement over the source.
#[allow(clippy::too_many_arguments)]
pub(crate) fn contest(
    disk: &DiskInput,
    py: Python<'_>,
    images: &[Image],
    maps: &crate::source_constraints::Maps,
    options: &Options,
    density_area: Option<f64>,
    score: &mut dyn FnMut(&Finished) -> PyResult<crate::result_quality::Quality>,
    tried: &mut Vec<(Family, Option<usize>)>,
    budget: &Budget,
) -> Result<(Finished, Family), FitFailure> {
    if !(options.relax && options.relax_winner) {
        return compare(
            disk,
            py,
            images,
            maps,
            options,
            density_area,
            score,
            tried,
            budget,
        );
    }
    let fitted = Options {
        relax: false,
        ..options.clone()
    };
    let (mut finished, family) = compare(
        disk,
        py,
        images,
        maps,
        &fitted,
        density_area,
        score,
        tried,
        budget,
    )?;
    if finished.status.folded {
        return Ok((finished, family));
    }
    // A moved rim changes the cells Relax Interior was fitted against. Score the
    // completed patch so a worse interior cannot replace the checked fill.
    match smoothed(disk, py, images, maps, options, &finished, budget) {
        Ok(relaxed) => {
            if !options.move_boundary
                || score(&relaxed)?
                    .improved_cost(Some(score(&finished)?.cost()))
                    .is_some()
            {
                return Ok((relaxed, family));
            }
            finished.status.unrelaxed = true;
            Ok((finished, family))
        }
        Err(e) if e.skip_candidate(py) => {
            // An expired smoothing step is a time limit, not a refusal: report it as one.
            finished.status.limited |= e.timed_out(py);
            finished.status.unrelaxed = true;
            Ok((finished, family))
        }
        Err(e) => Err(e),
    }
}

/// Smooth a finished layout on the source faces and finish it again.
fn smoothed(
    disk: &DiskInput,
    py: Python<'_>,
    images: &[Image],
    maps: &crate::source_constraints::Maps,
    options: &Options,
    finished: &Finished,
    budget: &Budget,
) -> Result<Finished, FitFailure> {
    let members: BTreeSet<_> = disk.ring.iter().copied().collect();
    let masks: Vec<_> = images
        .iter()
        .filter_map(|(r, _, m, _)| (*m != 0 && r.iter().all(|v| members.contains(v))).then_some(*m))
        .collect();
    let layout = finished.records[0].5.clone();
    py.detach(|| {
        let guide = crate::physical_relax::guide(&disk.source_surface(), budget)?;
        let relaxed = crate::physical_relax::run_guided(
            &layout,
            &masks,
            MIRROR_DISTANCE,
            &[],
            budget,
            Some(&guide),
        )?
        .map_err(|_| Error::Solve("Source relaxation folded a face.", 0))?;
        let mut done = finish_geometry(
            disk.clone(),
            images.to_vec(),
            maps.clone(),
            options,
            "ORIGINAL",
            &members,
            layout,
            Some(relaxed),
            finished.status.clone(),
            budget,
        )?;
        if options.move_boundary && maps.is_empty() && done.records.len() == 1 {
            crate::local_relaxation::border::settle_interior(
                &done.phase,
                &guide,
                &mut done.moved,
                budget,
            )?;
        }
        Ok(done)
    })
    .map_err(|e: Problem| e.into())
}

#[allow(clippy::too_many_arguments)]
fn prepare_family(
    disk: &DiskInput,
    py: Python<'_>,
    family: Family,
    images: &[Image],
    maps: &crate::source_constraints::Maps,
    options: &Options,
    density_area: Option<f64>,
    attempt: &Budget,
    stop: &Budget,
) -> Result<(Finished, DensityDistribution), FitFailure> {
    let corrected = if family == Family::Developed
        && options.inset
        && let (Some((factor, 0)), Some(area)) = (options.density, density_area)
        && options.trial_factor > 1.
        && let Some((physical, _)) = py.detach(|| {
            crate::density_inset::physical_fit(
                &disk.source,
                disk.faces.iter().copied(),
                area / factor,
                |v| disk.source.point(v),
                attempt,
            )
        })? {
        // A template can only realize discrete counts. Use the gap in
        // measured spacing as well as the area-derived count estimate.
        Some(Options {
            trial_factor: (options.trial_factor / physical).sqrt(),
            ..options.clone()
        })
    } else {
        None
    };
    let finished = finish_family(
        disk,
        py,
        family,
        None,
        images,
        maps,
        corrected.as_ref().unwrap_or(options),
        attempt,
    )?;
    if options.density.is_some() {
        let replaced = finished.records.iter().map(|record| record.1.len()).sum();
        let made = finished
            .records
            .iter()
            .map(|record| record.5.input.2.len())
            .sum();
        if options.density_counts(replaced, made).1 <= 0. {
            return Err(Problem::message(
                "This repair would leave no positive face count relative to the original selection.",
            )
            .into());
        }
    }
    if family == Family::Planned && options.density.is_some() {
        let started = std::env::var_os("TOPOPATCH_TRACE_FILL_WORKFLOW")
            .is_some()
            .then(std::time::Instant::now);
        check_planned_coverage(disk, &finished, attempt)?;
        trace_duration(started, "planned coverage");
    }
    let spacing = if options.inset {
        py.detach(|| density_distribution(disk, &finished, options, density_area, stop))?
    } else {
        DensityDistribution::default()
    };
    if spacing.concentrated {
        return Err(Problem::message(
            "The fill would concentrate the extra faces in too little of the patch to achieve the requested density across it."
        ).into());
    }
    Ok((finished, spacing))
}

#[allow(clippy::too_many_arguments)]
fn compare(
    disk: &DiskInput,
    py: Python<'_>,
    images: &[Image],
    maps: &crate::source_constraints::Maps,
    options: &Options,
    density_area: Option<f64>,
    score: &mut dyn FnMut(&Finished) -> PyResult<crate::result_quality::Quality>,
    tried: &mut Vec<(Family, Option<usize>)>,
    budget: &Budget,
) -> Result<(Finished, Family), FitFailure> {
    let single =
        py.detach(|| single_sheet(&disk.source, disk.ring.clone(), disk.faces.clone(), budget))?;
    let manual = options.mode == "ADAPTIVE"
        && options.density.is_none()
        && !options.automatic
        && options.spacing > 1;
    let mut families = if (options.density.is_some() || manual) && single {
        vec![Family::Rows, Family::Plane]
    } else if single {
        vec![Family::Plane]
    } else {
        vec![Family::Rows]
    };
    families.push(Family::Developed);
    if options.inset && density_area.is_some() && options.trial_factor >= 1.5 && disk.all_quads() {
        families.push(Family::FaceInsets);
    }
    families.push(Family::Planned);
    let family_order = |family| match family {
        Family::Rows => 0,
        Family::Plane => 1,
        Family::Developed => 2,
        Family::FaceInsets => 3,
        Family::Planned => 5,
    };
    let made = |finished: &Finished| {
        finished
            .phase
            .origin
            .as_ref()
            .map_or(0, |o| o.created.iter().map(Vec::len).sum::<usize>())
    };
    let counts = |finished: &Finished, count: usize| {
        let replaced = finished.records.iter().map(|record| record.1.len()).sum();
        options.density_counts(replaced, count)
    };
    let progresses = |count: usize, finished: &Finished| {
        options.density.is_none_or(|(factor, _)| {
            let (original, logical) = counts(finished, count);
            let target = factor * original;
            factor == 1. || (logical - target).abs() < (original - target).abs()
        })
    };
    struct RankedFit {
        finished: Finished,
        family: Family,
        rank: (bool, f64, f64, bool),
        cost: f64,
    }
    let mut best: Option<RankedFit> = None;
    let mut row_count = None;
    // Keep refusal output stable across worker completion orders.
    let mut refusals: Vec<(usize, PyErr, String)> = Vec::new();
    let mut bits = 0;
    let mut stop = budget.clone();
    let worker_stop = budget.nested_stop();
    let mut pending: std::collections::VecDeque<_> = families.into_iter().collect();
    let trace = std::env::var_os("TOPOPATCH_TRACE_FILL_WORKFLOW").is_some();
    if trace {
        eprintln!("fill contest families={pending:?}");
    }
    #[cfg(test)]
    let fail_worker = fit_tests::FAIL_WORKER.get();
    std::thread::scope(|scope| {
        let (send, mut receive) = std::sync::mpsc::channel();
        let mut workers = crate::budget::PythonWorkers::new(py, &worker_stop);
        // Every family gets the whole remaining time; the refinement window, not a share
        // of the deadline, ends the families still running once one makes progress.
        let spawn = |family, attempt: Budget| {
            // Only Planned restarts the window.
            let refinement = if family == Family::Planned {
                crate::budget::fresh_refinement()
            } else {
                crate::budget::current_refinement()
            };
            let send = send.clone();
            let worker_stop = worker_stop.clone();
            let attempt = attempt.with_stop(&worker_stop);
            scope.spawn(move || {
                let start = std::time::Instant::now();
                let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                    #[cfg(test)]
                    if fail_worker == Some(family) {
                        return Err(Error::Panicked.into());
                    }
                    Python::attach(|py| {
                        crate::budget::with_search_stop(worker_stop, || {
                            crate::budget::with_surface_tolerance(attempt.surface_tolerance, || {
                                crate::budget::with_refinement(refinement, || {
                                    prepare_family(
                                        disk,
                                        py,
                                        family,
                                        images,
                                        maps,
                                        options,
                                        density_area,
                                        &attempt,
                                        &attempt,
                                    )
                                })
                            })
                        })
                    })
                }))
                .unwrap_or(Err(Error::Panicked.into()));
                if trace {
                    let reason = match &result {
                        Ok(_) => String::new(),
                        Err(error) => {
                            Python::attach(|py| format!(" reason={}", error.describe(py)))
                        }
                    };
                    eprintln!(
                        "fill family={family:?} checked={} elapsed_ms={:.3}{reason}",
                        result.is_ok(),
                        start.elapsed().as_secs_f64() * 1000.
                    );
                }
                let _ = send.send((family, result));
            })
        };
        // First attempts still running. A finished family is ranked only after every family
        // before it in the serial order, so which families compete does not depend on
        // which worker finished first.
        let mut in_flight: Vec<Family> = Vec::new();
        type Prepared = Result<(Finished, DensityDistribution), FitFailure>;
        let mut held: Vec<(Family, Prepared)> = Vec::new();
        // At most one family per Rayon thread runs at once; the coordinators wait for inner
        // Rayon jobs, so they run outside that pool. The serial switch is for experiments.
        let slots = if std::env::var_os("TOPOPATCH_SERIAL_FILL_WORKFLOW").is_some() {
            1
        } else {
            rayon::current_num_threads()
        };
        if let Some(preferred) = pending.pop_front() {
            let mut first = vec![preferred];
            if slots > 1 {
                pending.retain(|family| *family != Family::Developed);
                first.push(Family::Developed);
            }
            if slots >= 3 && single && pending.contains(&Family::Plane) {
                pending.retain(|family| *family != Family::Plane);
                first.push(Family::Plane);
            }
            for family in first {
                in_flight.push(family);
                workers.handles.push(spawn(family, stop.clone()));
            }
        }
        let mut running = workers.handles.len();
        let mut received_any = false;
        let result = (|| {
            let mut unfinished = false;
            let mut expired = None;
            loop {
                let has_progress = best.as_ref().is_some_and(|fit| {
                    !fit.rank.0 && progresses(made(&fit.finished), &fit.finished)
                });
                let can_start = !stop.expired();
                let released = held
                    .iter()
                    .enumerate()
                    .min_by_key(|(_, (family, ..))| family_order(*family))
                    .filter(|(_, (family, ..))| {
                        in_flight
                            .iter()
                            .copied()
                            // An unstarted family can take precedence only while it can run.
                            .chain(pending.iter().copied().filter(|_| can_start))
                            .all(|other| family_order(other) > family_order(*family))
                    })
                    .map(|(index, _)| index);
                // Rank an eligible completion before admitting more work, so earlier
                // progress can make a later family unnecessary before it starts.
                while released.is_none()
                    && (received_any || running == 0)
                    && running < slots
                    && can_start
                {
                    let Some(family) = pending.pop_front() else {
                        break;
                    };
                    if has_progress && matches!(family, Family::FaceInsets | Family::Planned) {
                        continue;
                    }
                    workers.handles.push(spawn(family, stop.clone()));
                    running += 1;
                    in_flight.push(family);
                }
                let (family, prepared) = if let Some(index) = released {
                    held.swap_remove(index)
                } else if running != 0 {
                    let (family, prepared) = py
                        .detach(|| {
                            let receiver = &mut receive;
                            receiver.recv()
                        })
                        .map_err(|_| Error::Disconnected)?;
                    running -= 1;
                    received_any = true;
                    if let Some(index) = in_flight.iter().position(|&f| f == family) {
                        in_flight.swap_remove(index);
                    }
                    held.push((family, prepared));
                    continue;
                } else {
                    break;
                };
                if has_progress && matches!(family, Family::FaceInsets | Family::Planned) {
                    continue;
                }
                let started = std::time::Instant::now();
                let result = prepared
                    .and_then(|(finished, spacing)| Ok((score(&finished)?, finished, spacing)));
                if trace {
                    eprintln!(
                        "fill comparison family={family:?} checked={} elapsed_ms={:.3}",
                        result.is_ok(),
                        started.elapsed().as_secs_f64() * 1000.
                    );
                }
                match result {
                    Ok((quality, finished, spacing)) => {
                        let count = made(&finished);
                        let density = options.density;
                        let (original, logical) = counts(&finished, count);
                        let target = density.map_or(0., |(factor, _)| factor * original);
                        let mut error = density.map_or(0., |_| (logical - target).abs());
                        if family == Family::Rows && manual {
                            row_count = Some(count);
                        }
                        if let Some(rows) = row_count {
                            error = (count as f64 - rows as f64).abs();
                        }
                        tried.push((family, Some(finished.records[0].5.input.2.len())));
                        let physical = density
                            .filter(|&(_, scan)| scan == 0)
                            .zip(spacing.deviation)
                            .map_or(0., |(_, deviation)| {
                                deviation.ln() + (logical / target).ln().abs()
                            });
                        let rank = (spacing.uneven, physical, error, spacing.reversed);
                        let cost = quality.cost();
                        if trace {
                            eprintln!(
                                "fill rank family={family:?} faces={count} rank={rank:?} cost={cost:.6}"
                            );
                        }
                        let wins = best.as_ref().is_none_or(|fit| {
                            rank < fit.rank
                                || rank == fit.rank
                                    && (quality.improved_cost(Some(fit.cost)).is_some()
                                        || cost == fit.cost
                                            && family_order(family) < family_order(fit.family))
                        });
                        if wins {
                            let advances = !spacing.uneven && progresses(count, &finished);
                            best = Some(RankedFit {
                                finished,
                                family,
                                rank,
                                cost,
                            });
                            if advances {
                                let window = crate::budget::refinement_window(quality.worst_cell);
                                let window = stop.remaining().map_or(window, |s| s.min(window));
                                stop = Budget::start(Some(window));
                                worker_stop.shorten(window);
                            }
                        }
                    }
                    Err(e) if e.timed_out(py) => {
                        // Families still running may yet finish within the time left.
                        tried.push((family, None));
                        expired = Some(e);
                    }
                    Err(e) if e.skip_candidate(py) => {
                        tried.push((family, None));
                        let error = e.exception(py);
                        bits |= crate::errors::reasons(py, &error);
                        let text = error.value(py).to_string();
                        refusals.push((family_order(family), error, text));
                    }
                    Err(e) if best.is_some() => {
                        if trace {
                            eprintln!(
                                "fill comparison stopped after a checked result: {}",
                                e.exception(py)
                            );
                        }
                        unfinished = true;
                        break;
                    }
                    Err(e) => return Err(e),
                }
            }
            if let Some(mut fit) = best {
                unfinished |= expired.is_some();
                fit.finished.status.limited |= unfinished;
                return Ok((fit.finished, fit.family));
            }
            if let Some(error) = expired {
                return Err(error);
            }
            // Surface rows are the last resort where they were not among the compared families,
            // and their refusal then stands alone.
            if !tried.iter().any(|(family, _)| *family == Family::Rows) {
                return match finish_family(
                    disk,
                    py,
                    Family::Rows,
                    None,
                    images,
                    maps,
                    options,
                    budget,
                ) {
                    Ok(finished) => {
                        tried.push((Family::Rows, Some(finished.records[0].5.input.2.len())));
                        Ok((finished, Family::Rows))
                    }
                    Err(e) => {
                        tried.push((Family::Rows, None));
                        Err(e)
                    }
                };
            }
            refusals.sort_by_key(|(order, _, _)| *order);
            let mut distinct = BTreeSet::new();
            refusals.retain(|(_, _, reason)| distinct.insert(reason.clone()));
            if refusals.len() == 1 {
                return Err(FitFailure::Search(crate::errors::tagged(
                    py,
                    refusals.remove(0).1,
                    bits,
                )));
            }
            let reasons: Vec<_> = refusals.iter().map(|(_, _, text)| text.as_str()).collect();
            let listed = bits | crate::errors::reason::LISTS_LAYOUTS;
            let refused =
                Problem::Refused(format!("{NO_LAYOUT}{}", reasons.join(" ")), None).exception(py);
            Err(FitFailure::Search(crate::errors::tagged(
                py, refused, listed,
            )))
        })();
        // A scoring error or expiry can leave another coordinator attached to Python.
        let joining = trace.then(std::time::Instant::now);
        drop(workers);
        trace_duration(joining, "family worker shutdown");
        result
    })
}

/// A finished mixed-material fill, its face slots and what it used.
type MaterialFill = (Finished, Vec<i32>, material::Used);

/// Fill a disk holding several materials through the material contest and finish it.
///
/// A Density request smooths each fitted disk; otherwise Relax Interior smooths the
/// joined fill against the source faces inside the contest's ranking.
#[allow(clippy::too_many_arguments)]
pub(crate) fn finish_materials(
    disk: &DiskInput,
    py: Python<'_>,
    images: &[Image],
    maps: &crate::source_constraints::Maps,
    slots: Vec<i32>,
    options: &Options,
    allow_tris: bool,
    budget: &Budget,
) -> Result<MaterialFill, FitFailure> {
    let members: BTreeSet<_> = disk.ring.iter().copied().collect();
    let masks: Vec<_> = images
        .iter()
        .filter_map(|(r, _, m, _)| (*m != 0 && r.iter().all(|v| members.contains(v))).then_some(*m))
        .collect();
    let density = options.density.is_some();
    let unrelaxed = Options {
        relax: false,
        ..options.clone()
    };
    // Surface rows that carry the face slots come first: a disk and an adjacent band of
    // another material share their interface vertices by identity. Only when they have
    // no such layout does the material contest refill the domains.
    let spacing = options.spacing.max(1);
    let factor = options.density.map(|_| options.trial_factor);
    let rows = if options.mode == "ADAPTIVE" {
        py.detach(|| {
            surface_rows::build(
                disk,
                &slots,
                &masks,
                &options.axes,
                factor,
                spacing,
                options.relax,
                budget,
            )
        })?
    } else {
        None
    };
    if let Some((layout, labels)) = rows {
        let status = FitStatus {
            fraction: 1.,
            started: true,
            level: (!density).then_some(spacing),
            ..Default::default()
        };
        let finished = py.detach(|| {
            finish_geometry(
                disk.clone(),
                images.to_vec(),
                maps.clone(),
                &unrelaxed,
                "ORIGINAL",
                &members,
                layout,
                None,
                status,
                budget,
            )
        })?;
        return Ok((finished, labels, (Vec::new(), true, None)));
    }
    // Adaptive and Simple Fill smooth the joined fill; an Inset smooths each domain.
    let joint_relax =
        options.relax && !density && matches!(options.mode.as_str(), "ADAPTIVE" | "GRID");
    let fit = material::Options {
        fit: Options {
            relax: options.relax && !joint_relax,
            ..options.clone()
        },
        joint_relax,
    };
    let (layout, materials, limited, used) = disk.contest(
        py,
        slots,
        masks,
        maps,
        Some(disk.faces.iter().copied().collect()),
        &fit,
        budget,
        allow_tris,
    )?;
    let status = FitStatus {
        fraction: 1.,
        started: true,
        limited,
        ..Default::default()
    };
    let finished = py.detach(|| {
        finish_geometry(
            disk.clone(),
            images.to_vec(),
            maps.clone(),
            &unrelaxed,
            "ORIGINAL",
            &members,
            layout,
            None,
            status,
            budget,
        )
    })?;
    Ok((finished, materials, used))
}

/// Faces as rotation-normalized corner coordinates, to tell two fills apart by geometry.
pub(crate) type GeometryKey = BTreeSet<Vec<[u32; 3]>>;

/// The outcome of comparing a valid all-quad source with generated replacements.
pub(crate) enum Compared {
    /// A replacement that measured better, with the number of distinct layouts compared.
    Filled(Box<Finished>, usize),
    /// No replacement measured better: the source stays, after this many comparisons,
    /// and the flag says whether the deadline cut the comparison short.
    Retained(usize, bool),
}

/// Highest level automatic coarseness tries, before rim capping.
const AUTOMATIC_COARSE_START: usize = 20;

/// Compare an eligible source with replacements at several coarseness levels.
///
/// A single sheet tries Flat connectivity and the developed transfer at each level, then
/// surface rows; any other surface tries rows first and the developed transfer at each
/// level. A trial that reproduces a fill already seen is skipped, a Density request keeps
/// only trials with the source's face count, and the first replacement that improves
/// the source opens the refinement window. The trials themselves run without one, so each search
/// returns its best layout.
#[allow(clippy::too_many_arguments)]
pub(crate) fn source_comparison(
    disk: &DiskInput,
    py: Python<'_>,
    images: &[Image],
    maps: &crate::source_constraints::Maps,
    options: &Options,
    source: (f64, GeometryKey),
    score: &mut dyn FnMut(&Finished) -> PyResult<(crate::result_quality::Quality, GeometryKey)>,
    tried: &mut Vec<(Family, Option<usize>)>,
    budget: &Budget,
) -> Result<Compared, FitFailure> {
    let single =
        py.detach(|| single_sheet(&disk.source, disk.ring.clone(), disk.faces.clone(), budget))?;
    let levels: &[i32] = &[4, 8, -1, 1, 2];
    let mut trials = Vec::new();
    if !single {
        trials.push((Family::Rows, None));
    }
    if options.density.is_some() {
        trials.push((Family::Planned, None));
    }
    for &level in levels {
        if single {
            trials.push((Family::Plane, Some(level)));
        }
        trials.push((Family::Developed, Some(level)));
    }
    if single {
        trials.push((Family::Rows, None));
    }
    let (mut best_cost, original) = source;
    let mut seen = vec![original];
    let mut best = None;
    let mut reproduced = false;
    let mut limited = false;
    let mut last_reason = String::new();
    let mut last_bits = 0;
    let mut stop = budget.clone();
    for (family, level) in trials {
        if stop.expired() {
            limited = true;
            break;
        }
        let fitted = crate::budget::without_refinement(|| {
            let finished = finish_family(disk, py, family, level, images, maps, options, &stop)?;
            if family == Family::Planned {
                check_planned_coverage(disk, &finished, &stop)?;
            }
            Ok::<_, FitFailure>(finished)
        });
        let finished = match fitted {
            Ok(finished) => finished,
            Err(e) if e.timed_out(py) => {
                limited = true;
                let error = e.exception(py);
                last_bits = crate::errors::reasons(py, &error);
                last_reason = error.value(py).to_string();
                continue;
            }
            Err(e) if e.skip_candidate(py) => {
                tried.push((family, None));
                let error = e.exception(py);
                last_bits = crate::errors::reasons(py, &error);
                last_reason = error.value(py).to_string();
                continue;
            }
            Err(e) => return Err(e),
        };
        let faces = finished.records[0].5.input.2.len();
        tried.push((family, Some(faces)));
        limited |= finished.status.limited;
        if options.density.is_some()
            && !finished
                .records
                .iter()
                .all(|r| r.5.input.2.len() == r.1.len())
        {
            continue;
        }
        let (quality, key) = score(&finished)?;
        if seen.contains(&key) {
            reproduced |= key == seen[0];
            continue;
        }
        let cost = quality.cost();
        if !cost.is_finite() {
            continue;
        }
        seen.push(key);
        if quality.improved_cost(Some(best_cost)).is_some() {
            if best.is_none() {
                let window = crate::budget::refinement_window(quality.worst_cell);
                stop = Budget::start(Some(budget.remaining().map_or(window, |s| s.min(window))));
            }
            best_cost = cost;
            best = Some(finished);
        }
    }
    let comparisons = seen.len() - 1;
    if let Some(mut finished) = best {
        finished.status.limited = limited;
        return Ok(Compared::Filled(Box::new(finished), comparisons));
    }
    if comparisons == 0 && !reproduced && options.density.is_none_or(|(factor, _)| factor != 1.) {
        let mut message = String::from(
            "Original mesh unchanged. No distinct replacement passed the checks for comparison.",
        );
        if limited {
            message.push_str(" Search was time-limited.");
        }
        if !last_reason.is_empty() {
            message.push(' ');
            message.push_str(&last_reason);
        }
        let refused = Problem::Refused(message, None).exception(py);
        return Err(FitFailure::Search(crate::errors::tagged(
            py, refused, last_bits,
        )));
    }
    Ok(Compared::Retained(comparisons, limited))
}

#[cfg(test)]
#[path = "../../tests/native_recovery_fit.rs"]
mod fit_tests;
