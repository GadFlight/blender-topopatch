// SPDX-License-Identifier: CC0-1.0
use super::*;
use crate::{reflection::MIRROR_DISTANCE, region_context::images::Image};

#[derive(Clone, Copy)]
pub(crate) struct Walk {
    pub origin: f64,
    pub scan: i32,
    pub bounds: [f64; 2],
}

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
    /// Achieved origin and direction of a walk, independent of each probe target.
    pub walk: Option<Walk>,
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
    /// Fit the inset grid once for the entire coarseness search.
    pub inset_grid_fallback: bool,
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
    pub(crate) fn row_spacing(&self) -> usize {
        // Auto configures a search ceiling. Surface rows directly set their density here.
        if self.automatic {
            1
        } else {
            self.spacing.max(1)
        }
    }
    fn finer_spacing(&self, rim: usize) -> impl Iterator<Item = usize> + use<> {
        (1..=self.spacing.saturating_sub(1).min(rim / 4)).rev()
    }
    pub(crate) fn row_request(&self, goal: &str) -> Option<(Option<f64>, usize, bool)> {
        (goal == "ORIGINAL" && self.mode == "ADAPTIVE" && self.guide.is_none()).then(|| {
            (
                self.density.map(|_| self.trial_factor),
                self.row_spacing(),
                self.relax,
            )
        })
    }
}

#[derive(Default, Clone)]
pub(crate) struct FitStatus {
    pub source_gap: f64,
    pub surface_gap: Option<(f64, f64)>,
    pub surface_unmeasured: bool,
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

impl FitStatus {
    pub(crate) fn fit_error(&self) -> f64 {
        if self.surface_unmeasured {
            return f64::INFINITY;
        }
        self.surface_gap
            .map_or(0., |(gap, target)| gap / target - 1.)
    }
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
        return Some(format!(
            "This density mode needs an even boundary. The border has {count} edges. Use Adaptive Density with Allow Tris, or select an even boundary."
        ));
    }
    match options.mode.as_str() {
        _ if options.allow_tris => None,
        "ADAPTIVE" => Some(format!(
            "This boundary has {count} edges. Adaptive Fill needs an even boundary for an all-quad fill. Choose Tris in Allowances or select an even boundary."
        )),
        "GRID" | "CONCENTRIC_GRID" => Some(format!(
            "The border has {count} edges. An all-quad fill needs an even count. Enable Allow Tris or select an even border."
        )),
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
    pub(crate) fn exception(self, py: Python<'_>) -> PyErr {
        match self {
            Self::Native(problem) => problem.exception(py),
            Self::Search(error) => error,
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

/// What an Adaptive row request produced: the rows' own answer, or the Inset Grid fill
/// and its ring count when every row layout was refused.
enum AdaptiveRows {
    Rows(Option<Expanded>),
    Grid(Expanded, usize),
}
type FitTarget = (DiskGoal, crate::goal_projection::GoalProjection);

impl DiskInput {
    fn fit_target(
        &self,
        goal_name: &str,
        options: &Options,
        masks: &[u8],
        budget: &Budget,
    ) -> Result<FitTarget, Problem> {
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
        Ok((goal, projection))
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
        if goal_name == "ORIGINAL"
            && self.rows.is_none()
            && options.guide.is_none()
            && matches!(options.mode.as_str(), "CONCENTRIC" | "CONCENTRIC_GRID")
            && let Some((layout, loops)) = surface_rows::transverse_inset(
                self,
                options.mode == "CONCENTRIC_GRID",
                options.loops,
                masks,
                &options.axes,
                options.relax,
                budget,
            )?
        {
            status.started = true;
            status.loops = Some(loops);
            return Ok(Some((layout, None, status)));
        }
        let odd_adaptive = options.density.is_none()
            && options.allow_tris
            && !self.ring.len().is_multiple_of(2)
            && options.row_request(goal_name).is_some();
        if (odd_adaptive || options.odd_density(goal_name, self.ring.len()))
            && self.complete_rim
            && !self.faces.is_empty()
        {
            let wanted = options
                .density
                .map(|_| self.faces.len() as f64 * options.trial_factor);
            let (layout, _, limited) = surface_rows::odd_inset(
                self,
                None,
                masks,
                &options.axes,
                options.relax,
                budget,
                wanted,
            )?;
            status.started = true;
            status.limited = limited;
            return Ok(Some((layout, None, status)));
        }
        let rows = match (&self.rows, options.row_request(goal_name)) {
            (Some((layout, _)), _) => Some(layout.clone()),
            // Preparation already tried exactly this request.
            (None, Some(request)) if self.row_probe != Some(request) => {
                match self.adaptive_rows(request, options, masks, budget)? {
                    AdaptiveRows::Rows(layout) => layout,
                    AdaptiveRows::Grid(layout, loops) => {
                        status.started = true;
                        status.loops = Some(loops);
                        return Ok(Some((layout, None, status)));
                    }
                }
            }
            _ => None,
        };
        if let Some(layout) = rows {
            status.started = true;
            // Surface rows report the coarseness they used; an inset reports its rings.
            status.level = (options.mode == "ADAPTIVE" && options.density.is_none())
                .then_some(options.row_spacing());
            status.loops = self.fitted_loops;
            return Ok(Some((layout, None, status)));
        }
        Ok(None)
    }

    /// The inset grid competes at Auto. Manual spacing keeps priority over a grid
    /// whose density is determined by its rim.
    fn adaptive_rows(
        &self,
        (factor, spacing, relax): (Option<f64>, usize, bool),
        options: &Options,
        masks: &[u8],
        budget: &Budget,
    ) -> Result<AdaptiveRows, Error> {
        let rows = |budget: &Budget| {
            let mut trial = budget.clone();
            trial.row_interval = options.walk.map(|walk| walk.bounds);
            trial.whole_grid = true;
            trial.grid_interval = trial.row_interval;
            surface_rows::build(
                self,
                &[],
                masks,
                &options.axes,
                factor,
                spacing,
                relax,
                &trial,
            )
            .map(|rows| rows.map(|(layout, _)| layout))
        };
        if !options.inset_grid_fallback
            || options.mode != "ADAPTIVE"
            || options.density.is_some()
            || factor.is_some()
        {
            return rows(budget).map(AdaptiveRows::Rows);
        }
        enum Outcome {
            Rows(Result<Option<Expanded>, Error>),
            Grid(Result<(Expanded, usize), Error>),
        }
        let compare = options.automatic && !crate::budget::current_refinement().1;
        let window = if compare {
            crate::budget::alternative_window()
        } else {
            Some(0.)
        };
        let results = crate::budget::in_order_pool(
            budget,
            vec![true, false],
            |first, budget| {
                if first {
                    Outcome::Rows(rows(budget))
                } else {
                    Outcome::Grid(surface_rows::inset(
                        self,
                        true,
                        None,
                        masks,
                        &options.axes,
                        relax,
                        options.allow_tris,
                        budget,
                    ))
                }
            },
            |outcome| match outcome {
                Outcome::Rows(Ok(Some(_))) => window,
                Outcome::Rows(_) | Outcome::Grid(_) => None,
            },
        );
        if std::env::var_os("TOPOPATCH_TRACE_FILL_WORKFLOW").is_some() {
            eprintln!(
                "adaptive rows spacing={spacing} relax={relax} rows_ok={} grid_ok={} left={:?}",
                matches!(results[0], Outcome::Rows(Ok(Some(_)))),
                matches!(results[1], Outcome::Grid(Ok(_))),
                budget.remaining()
            );
        }
        let mut results = results.into_iter();
        let (Some(Outcome::Rows(rows)), Some(Outcome::Grid(grid))) =
            (results.next(), results.next())
        else {
            unreachable!("in_order_pool returns one result per item, in order");
        };
        if compare && let (Ok(Some(row)), Ok((inset, loops))) = (&rows, &grid) {
            let choose = || -> Result<bool, Error> {
                let outside = crate::flow::OutsideContext::new(crate::material_source::outside(
                    &self.source,
                    &self.ring,
                    &self.faces.iter().copied().collect::<Vec<_>>(),
                    budget,
                )?);
                let source = surface_rows::RowSource::shared(self, budget)?;
                let rank = |fill: &Expanded| -> Result<(f64, f64), Error> {
                    let gap = surface_rows::layout_gap(fill, &source, budget)?;
                    let limit =
                        budget.surface_tolerance * (source.area / fill.input.2.len() as f64).sqrt();
                    let flow = crate::flow::rank_polygon_input(
                        &fill.input,
                        &fill.input,
                        &outside,
                        &|| budget.check(),
                    )?
                    .0;
                    let score = crate::candidate_audit::Score::physical(
                        budget,
                        None,
                        &flow,
                        gap / (source.area / self.faces.len() as f64).sqrt(),
                        0.,
                        vec![(gap / limit).max(1.)],
                    );
                    let candidate = fill.clone().assessed(budget, "adaptive rows", score, &[]);
                    Ok((candidate.key()[0], candidate.key()[1]))
                };
                Ok(rank(inset)? < rank(row)?)
            };
            match choose() {
                Ok(true) => {
                    return Ok(AdaptiveRows::Grid(
                        inset.clone().with_origin("adaptive inset grid"),
                        *loops,
                    ));
                }
                Ok(false) | Err(Error::Timeout | Error::Solve(..)) => (),
                Err(e) => return Err(e),
            }
        }
        match (rows, grid) {
            (Ok(None) | Err(Error::Solve(..) | Error::Timeout), Ok((layout, loops))) => Ok(
                AdaptiveRows::Grid(layout.with_origin("adaptive inset grid"), loops),
            ),
            // Both searches reported a fitted face failure.
            (Err(Error::Solve(rows, 0)), Err(Error::Solve(grid, 0)))
                if rows == crate::face_checks::ROWS_FACE_FAILURE
                    && grid == crate::face_checks::INSET_FACE_FAILURE =>
            {
                Err(Error::Solve(crate::face_checks::ADAPTIVE_FACE_FAILURE, 0))
            }
            (Ok(None) | Err(Error::Solve(..) | Error::Reflection), Err(Error::Timeout)) => {
                Err(Error::Timeout)
            }
            (rows, Ok(_) | Err(Error::Solve(..) | Error::Reflection | Error::Timeout)) => {
                rows.map(AdaptiveRows::Rows)
            }
            (_, Err(error)) => Err(error),
        }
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
        let (goal, completion) = &target;
        let active_surface = goal.surface.as_ref();
        let projected = goal.surface.is_some()
            || goal.dome.is_some()
            || goal.changes_boundary(self)
            || !options.axes.is_empty();
        let search_goal = projected.then_some(completion);
        let graph = self.construction_graph(py, goal, budget.remaining())?;
        let normal = self.normal;
        let mut scored_relaxation = None;
        let mut surface = None;
        let candidate = if let Some((factor, scan)) = options.density {
            let ring: Vec<_> = (0..self.ring.len()).collect();
            let hints = graph.point_hints(ring.clone(), budget.remaining())?;
            let mut queue =
                graph.rim_queue(py, ring, hints, budget.remaining(), !masks.is_empty())?;
            let outside = crate::flow::OutsideContext::new(crate::material_source::outside(
                &self.source,
                &self.ring,
                &self.faces.iter().copied().collect::<Vec<_>>(),
                budget,
            )?);
            let scoring_source = (goal_name == "ORIGINAL"
                && !goal.folded
                && options.guide.is_none()
                && budget.surface_cost(1.) > 0.)
                .then(|| py.detach(|| surface_rows::RowSource::shared(self, budget)))
                .transpose()?;
            if !options.inset {
                // Alt Density chooses among rectangular and banded layouts by face count
                // and fitted quality, not by matching the source's face sizes.
                let reference = self.faces.len();
                let target = ((reference as f64 * options.trial_factor)
                    .min(usize::MAX as f64)
                    .round() as usize)
                    .max(1)
                    .max((self.ring.len() / 2).saturating_sub(1));
                let plan = queue.density_plan(py, target, masks.to_vec(), MIRROR_DISTANCE)?;
                let (candidate, limited) = crate::density_plan::run(
                    &plan,
                    &outside,
                    py,
                    normal,
                    masks.to_vec(),
                    MIRROR_DISTANCE,
                    reference,
                    options.trial_factor,
                    target,
                    search_goal,
                    scoring_source.as_deref(),
                    budget.remaining(),
                )?;
                status.limited = limited;
                candidate
            } else {
                let rows: Vec<_> = self.faces.iter().copied().collect();
                let baseline = &self.size_baseline[usize::from(factor < 1.)];
                let sizes = if let Some(&saved) = baseline.get() {
                    saved
                } else {
                    let sizes = py.detach(|| {
                        crate::density_inset::region_sizes(
                            &self.source,
                            &rows,
                            &HashMap::new(),
                            factor < 1.,
                        )
                    })?;
                    let _ = baseline.set(sizes);
                    sizes
                };
                if options.relax
                    && goal_name == "ORIGINAL"
                    && options.guide.is_none()
                    && !options.partial
                    && !goal.folded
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
                    &outside,
                    &mut queue,
                    normal,
                    masks.to_vec(),
                    MIRROR_DISTANCE,
                    search_goal,
                    rows.len(),
                    options.trial_factor,
                    scan,
                    options.relax,
                    Some(sizes),
                    budget.remaining(),
                    surface.clone(),
                    scoring_source.as_deref(),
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
                    masks.to_vec(),
                    MIRROR_DISTANCE,
                    budget.remaining(),
                )?;
                let exterior = crate::region_context::untangle::LayoutBoundary {
                    source: &self.source,
                    rim: &self.ring,
                    replaced: &self.faces,
                    baseline: &self.source.row_cache.contact_baseline(&self.faces),
                };
                let ((candidate, _, _, limited, _), ..) =
                    crate::mixed_search::run(&mut ears, py, search_goal.cloned(), exterior)?
                        .ok_or(Error::Solve(
                            "No valid one-triangle placement was found for this boundary.",
                            0,
                        ))?;
                status.limited = limited;
                candidate
            }
        } else if options.mode != "ADAPTIVE" {
            let ring: Vec<_> = (0..self.ring.len()).collect();
            let axes = options.axes.clone();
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
                        hints.clone(),
                        budget.remaining(),
                        !masks.is_empty(),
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
                    masks.to_vec(),
                    MIRROR_DISTANCE,
                    axes.clone(),
                    budget.remaining(),
                    search_goal.filter(|_| !axes.is_empty()),
                )?;
                if layout.is_some() || !mixed || loops == 0 {
                    return Ok(layout);
                }
                crate::concentric_grid::select(
                    &graph,
                    py,
                    ring.clone(),
                    normal,
                    masks.to_vec(),
                    MIRROR_DISTANCE,
                    hints.clone(),
                    budget.remaining(),
                    crate::work_queue::Seam::new(axes.clone(), MIRROR_DISTANCE)?,
                    Some(loops),
                )
            };
            let simple = || -> PyResult<Option<Expanded>> {
                graph.simple_grid(
                    py,
                    ring.clone(),
                    normal,
                    masks.to_vec(),
                    budget.remaining(),
                    axes.clone(),
                )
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
                let selected = if mixed {
                    match graph.concentric_grid(
                        py,
                        ring.clone(),
                        normal,
                        masks.to_vec(),
                        MIRROR_DISTANCE,
                        hints.clone(),
                        budget.remaining(),
                        axes.clone(),
                    ) {
                        Ok(v) => v,
                        Err(e) if e.is_instance_of::<crate::errors::SolveError>(py) => None,
                        Err(e) => return Err(e.into()),
                    }
                } else {
                    graph.concentric(
                        py,
                        ring.clone(),
                        normal,
                        masks.to_vec(),
                        budget.remaining(),
                    )?
                };
                let selected = if selected.is_none() && mixed {
                    match fixed(1, None) {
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
                    masks.to_vec(),
                    options.spacing,
                    options.automatic,
                    search.remaining(),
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
                    masks.to_vec(),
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
    let (goal, projection) = target;
    let (layout, missed, outside, fraction) = projection
        .complete_owned(candidate, &completion_budget)?
        .ok_or(Error::Solve("Projected fill folds.", 0))?;
    status.missed = missed;
    status.outside = outside;
    status.fraction = fraction;
    status.folded = goal.folded;
    status.started = goal.surface.as_ref().is_some_and(|s| s.distance() > 0.);
    let relaxation = (|| {
        if let Some(guide_mesh) = surface {
            if let Some((scored, relaxed)) = scored_relaxation
                && scored.input == layout.input
            {
                return Ok(Some(relaxed));
            }
            let guide = crate::physical_relax::guide(guide_mesh, budget)?;
            let result = crate::physical_relax::run_guided(
                &layout,
                masks,
                MIRROR_DISTANCE,
                &[],
                budget,
                Some(&guide),
            )?;
            Ok(Some(result.map_err(|_| {
                Error::Solve("Source relaxation folded a face.", 0)
            })?))
        } else if options.relax {
            Ok(Some(
                crate::completed_relax::run_owned(
                    &layout,
                    masks,
                    MIRROR_DISTANCE,
                    &Budget::start(stop),
                )?
                .1
                .ok_or(Error::Solve("Relaxed fill folds.", 0))?,
            ))
        } else {
            Ok(None)
        }
    })();
    let relaxed = match relaxation {
        Ok(result) => result,
        Err(error @ (Error::Timeout | Error::Solve(..) | Error::Reflection)) => {
            status.unrelaxed = true;
            status.limited |= error == Error::Timeout;
            None
        }
        Err(error) => return Err(error),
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
impl Finished {
    pub(crate) fn evidence(
        &self,
        stage: &'static str,
        score: crate::candidate_audit::Score,
        budget: &Budget,
        labels: &[i32],
    ) -> crate::candidate_audit::Link {
        budget.journal.composition(
            &self.phase,
            &self.moved,
            &self.records,
            stage,
            score,
            labels,
        )
    }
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
        let mut finished = finish_geometry(
            disk.clone(),
            images,
            maps,
            options,
            goal,
            &members,
            layout,
            relaxed,
            status,
            budget,
        )?;
        if goal == "ORIGINAL" && options.guide.is_none() {
            measure_surface_fit(&disk, &mut finished, budget)?;
        }
        Ok(finished)
    })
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
    let compose = |records: &mut [Record]| -> Result<_, Problem> {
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
            &records
                .iter()
                .map(|r| r.1.iter().copied().collect())
                .collect::<Vec<_>>(),
            records,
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
    use crate::region_context::untangle::{exterior_contacts, worsened_pairs};
    let crossed = exterior_contacts(&phase, &created, &moved, stop)?;
    if crossed.is_empty() {
        return Ok((phase, moved));
    }
    let replaced = records.iter().flat_map(|r| r.1.iter().copied()).collect();
    let before = exterior_contacts(source, &replaced, &[], stop)?;
    let original_rows = origin.faces.clone();
    let crossings = |crossed: &crate::region_context::untangle::Contacts| {
        worsened_pairs(&before, crossed, |f| original_rows[f] as usize).collect::<Vec<_>>()
    };
    let pairs = crossings(&crossed);
    let mut turned: BTreeSet<_> = pairs.iter().map(|&(inside, _)| inside).collect();
    if turned.is_empty() {
        return Ok((phase, moved));
    }
    let refusal = |pairs: Vec<(usize, usize)>| {
        let vertices: BTreeSet<_> = pairs
            .into_iter()
            .filter_map(|(_, outside)| usize::try_from(original_rows[outside]).ok())
            .flat_map(|outside| source.corners(outside).iter().map(|&v| v as usize))
            .collect();
        if vertices.is_empty() {
            return Problem::message("The replacement would cross an unselected face.");
        }
        Problem::vertices(
            "The replacement would cross an unselected face. Show Problem Vertices selects the retained face corners.",
            vertices,
        )
    };
    let masks: Vec<_> = maps.iter().map(|(axis, _)| 1u8 << axis).collect();
    if !crate::region_context::untangle::mirrored_faces(
        &phase,
        &created,
        &mut turned,
        &masks,
        stop,
    )? || turned.iter().any(|&f| phase.corners(f).len() != 4)
    {
        return Err(refusal(pairs));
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
            *layout = layout.remapped(n, points, faces);
        }
    }
    let (phase, moved) = compose(records)?;
    let crossed = exterior_contacts(&phase, &created, &moved, stop)?;
    let pairs = crossings(&crossed);
    if !pairs.is_empty() {
        return Err(refusal(pairs));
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
        &[],
        &mut [],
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

/// A finished two-rim fill: the spliced mesh, moved surroundings, its records, for a
/// Density request the face sizes before and after, the search limit, the goal shaping
/// fraction and the layout's choices.
pub(crate) type BandFill = (
    crate::mesh_input::Composition,
    Vec<(usize, Point)>,
    Vec<Record>,
    Option<((f64, f64), (f64, f64))>,
    bool,
    f64,
    BandChoices,
);

/// Fill the strip between two fixed rims, with its mirrored copies, as one finished result.
///
/// The first band is planned in its `style`; Relax Interior smooths it against the faces
/// it replaces; a strip that crosses itself is refused. Each mirrored band receives the
/// reflected layout. Both rims stay fixed while the surroundings relax.
#[allow(clippy::too_many_arguments)]
pub(crate) fn fill_band(
    source: &RegionContext,
    py: Python<'_>,
    band: (Vec<Vec<usize>>, Vec<usize>),
    copies: Vec<(u8, Vec<Vec<usize>>, Vec<usize>)>,
    initial: Vec<(usize, Point)>,
    masks: Vec<u8>,
    density: f64,
    goal: &str,
    axes: Vec<usize>,
    allow_tris: bool,
    count_target: bool,
    scan: i32,
    relax: bool,
    layers: usize,
    move_boundary: bool,
    tangent: bool,
    maps: crate::source_constraints::Maps,
    measure: Option<(bool, f64)>,
    style: &BandStyle,
    budget: &Budget,
) -> PyResult<BandFill> {
    let (phase, moved, records, sizes, limited, shape_fraction, choices) = band_finished(
        source,
        py,
        band,
        copies,
        initial,
        masks,
        density,
        goal,
        axes,
        allow_tris,
        count_target,
        scan,
        true,
        relax,
        layers,
        move_boundary,
        tangent,
        maps,
        measure,
        style,
        budget,
    )?;
    Ok((
        crate::mesh_input::shared_composition(&phase)?,
        moved,
        records,
        sizes,
        limited,
        shape_fraction,
        choices,
    ))
}

/// A finished two-rim fill before it is exported: the spliced phase, moved surroundings,
/// records, Density sizes, the search limit, the goal shaping fraction and the layout's
/// choices.
pub(crate) type BandFinished = (
    RegionContext,
    Vec<(usize, Point)>,
    Vec<Record>,
    Option<((f64, f64), (f64, f64))>,
    bool,
    f64,
    BandChoices,
);

/// What a band fill decided beyond its geometry: the Concentric row count it fitted, and
/// the face slots every band copy takes when it keeps the material borders.
pub(crate) type BandChoices = (Option<usize>, Option<Vec<i32>>);

/// How a two-rim fill chooses its layout beyond the density target.
#[derive(Clone, Default)]
pub(crate) struct BandStyle {
    /// The interior mode: Concentric modes fill a band with collar rows.
    pub mode: String,
    /// An explicit Concentric loop count.
    pub loops: Option<usize>,
    /// The first band's face slots, in face order, when the fill keeps material borders.
    pub slots: Option<Vec<i32>>,
}

impl BandStyle {
    fn concentric(&self) -> bool {
        matches!(self.mode.as_str(), "CONCENTRIC" | "CONCENTRIC_GRID")
    }

    /// The rows a Concentric band is asked for: its loops plus one, or two collar rows on
    /// a band with more than two rims.
    fn collar_rows(&self, rims: usize) -> Option<usize> {
        (self.concentric() && (rims > 2 || self.loops.is_some()))
            .then(|| self.loops.map_or(2, |loops| loops + 1))
    }
}

/// Vertices on an edge whose two faces carry different slots.
pub(crate) fn seam_vertices(faces: &[Vec<usize>], slots: &[i32]) -> Vec<usize> {
    let mut owners: HashMap<(usize, usize), i32> = HashMap::new();
    let mut fixed = BTreeSet::new();
    for (face, &slot) in faces.iter().zip(slots) {
        for (&a, &b) in face.iter().zip(face.iter().cycle().skip(1)) {
            if *owners.entry((a.min(b), a.max(b))).or_insert(slot) != slot {
                fixed.extend([a, b]);
            }
        }
    }
    fixed.into_iter().collect()
}

/// The band layout for `style`: material domains joined across the band, or rows,
/// with a Concentric band retried without collar rows when no count was requested.
#[allow(clippy::too_many_arguments)]
fn band_plan(
    source: &RegionContext,
    py: Python<'_>,
    rings: &[Vec<usize>],
    faces: &[usize],
    initial: &[(usize, Point)],
    masks: &[u8],
    density: f64,
    allow_tris: bool,
    count_target: bool,
    scan: i32,
    axes: &[usize],
    widen: bool,
    style: &BandStyle,
    maps: &crate::source_constraints::Maps,
    budget: &Budget,
) -> PyResult<(crate::band_build::BandPlan, BandChoices)> {
    if let Some(slots) = &style.slots {
        let current = py.detach(|| source.with_mesh(&source.mesh.updated(initial)?))?;
        let mut ordered: Vec<_> = faces.iter().copied().zip(slots.iter().copied()).collect();
        ordered.sort_unstable();
        let (layout, materials, limited) = crate::disk_input::fit_band_materials(
            &current,
            py,
            rings.to_vec(),
            ordered.iter().map(|&(f, _)| f).collect(),
            ordered.iter().map(|&(_, s)| s).collect(),
            style.mode.clone(),
            style.loops.filter(|_| style.concentric()),
            density,
            allow_tris,
            count_target,
            masks.to_vec(),
            axes.to_vec(),
            maps.clone(),
            budget,
        )?;
        let record = report(
            py,
            py.detach(|| {
                crate::band_build::source_record(&current, rings, faces, &Budget::start(None))
            }),
        )?;
        let plan = crate::band_build::BandPlan {
            layout,
            record,
            limited,
            fitted_rows: None,
        };
        return Ok((plan, (None, Some(materials))));
    }
    let collar = style.collar_rows(rings.len());
    let prepare = |rows: Option<usize>| {
        crate::band_build::prepare(
            source,
            py,
            rings.to_vec(),
            faces.to_vec(),
            initial.to_vec(),
            masks.to_vec(),
            density,
            allow_tris,
            count_target,
            scan,
            None,
            axes.to_vec(),
            rows,
            rows.is_some(),
            widen,
            true,
            budget.remaining(),
        )
    };
    let Some(rows) = collar else {
        return Ok((prepare(None)?, (None, None)));
    };
    let plan = match prepare(Some(rows)) {
        Ok(plan) => plan,
        // Without a requested count, a band that cannot take collar rows uses plain rows.
        Err(error)
            if style.loops.is_none()
                && (error.is_instance_of::<crate::errors::SolveError>(py)
                    || error.is_instance_of::<crate::errors::ReflectionError>(py)) =>
        {
            prepare(None)?
        }
        Err(error) => return Err(error),
    };
    let fitted = plan.fitted_rows.unwrap_or(1);
    Ok((plan, (Some(fitted), None)))
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn band_finished(
    source: &RegionContext,
    py: Python<'_>,
    band: (Vec<Vec<usize>>, Vec<usize>),
    copies: Vec<(u8, Vec<Vec<usize>>, Vec<usize>)>,
    initial: Vec<(usize, Point)>,
    masks: Vec<u8>,
    density: f64,
    goal: &str,
    axes: Vec<usize>,
    allow_tris: bool,
    count_target: bool,
    scan: i32,
    widen: bool,
    relax: bool,
    layers: usize,
    move_boundary: bool,
    tangent: bool,
    maps: crate::source_constraints::Maps,
    measure: Option<(bool, f64)>,
    style: &BandStyle,
    budget: &Budget,
) -> PyResult<BandFinished> {
    let (rings, faces) = band;
    let rims = crate::band_goal::local_rings(&rings);
    let (mut plan, choices) = band_plan(
        source,
        py,
        &rings,
        &faces,
        &initial,
        &masks,
        density,
        allow_tris,
        count_target,
        scan,
        &axes,
        widen,
        style,
        &maps,
        budget,
    )?;
    // Relax Interior keeps the material interfaces where the layout put them.
    let fixed = choices
        .1
        .as_ref()
        .map_or_else(Vec::new, |slots| seam_vertices(&plan.layout.input.2, slots));
    let mut limited = plan.limited;
    let mut relaxed = if relax {
        let relax_stop = budget.fraction(0.5);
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
                Some(crate::physical_relax::guide(&mesh, &relax_stop)?)
            };
            crate::physical_relax::run_guided(
                &plan.layout,
                &masks,
                MIRROR_DISTANCE,
                &fixed,
                &relax_stop,
                guide.as_ref(),
            )
        });
        match smoothed {
            Ok(Ok(candidate)) => {
                let current = py.detach(|| source.with_mesh(&source.mesh.updated(&initial)?))?;
                let replaced = faces.iter().copied().collect();
                let baseline = std::sync::OnceLock::new();
                let exterior = crate::region_context::untangle::LayoutBoundary {
                    source: &current,
                    rim: &plan.record.0,
                    replaced: &replaced,
                    baseline: &baseline,
                };
                let (_, points, cycles) = candidate.input.as_ref();
                let clear = py.detach(|| -> Result<bool, Error> {
                    Ok(
                        crate::band_intersection::valid(points, cycles, &relax_stop)?
                            && exterior.clear(points, cycles, &relax_stop)?,
                    )
                });
                match clear {
                    Ok(true) => Some(candidate),
                    Ok(false) => None,
                    Err(Error::Timeout) => {
                        limited = true;
                        None
                    }
                    Err(e) => return Err(e.into()),
                }
            }
            Ok(Err(_)) => None,
            Err(Error::Timeout) => {
                limited = true;
                None
            }
            Err(e) => return Err(e.into()),
        }
    } else {
        None
    };
    // Search has returned a layout. As for an Adaptive disk (`finish_geometry`), its goal
    // shaping, checks, reflected copies and Surrounding Relaxation finish even if comparing
    // later offers used up the search time. Only an enclosing search's stop, when one
    // exists (a Density walk), still cancels them.
    let budget = &Budget::start(None);
    let mut shape_fraction = 1.;
    if goal != "ORIGINAL" {
        let fitted = relaxed.as_mut().unwrap_or(&mut plan.layout);
        (*fitted, shape_fraction) = py.detach(|| {
            let current = source.with_mesh(&source.mesh.updated(&initial)?)?;
            crate::band_goal::shape(
                fitted,
                &rims,
                &current,
                &plan.record.0,
                &faces,
                goal,
                budget,
            )
        })?;
    }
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
            axes.clone(),
            None,
            false,
            false,
            false,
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
                move_boundary,
                tangent,
                goal == "ORIGINAL",
                budget,
            )
        }),
    )?;
    let (phase_ref, moved_ref, records_ref) = (&phase, &moved, &records);
    let sizes = py.detach(|| {
        let (phase, moved, records) = (phase_ref, moved_ref, records_ref);
        measure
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
                    phase
                } else {
                    finished = phase.with_mesh(&phase.mesh.updated(moved)?)?;
                    &finished
                };
                Ok((
                    crate::density_inset::region_sizes(
                        source,
                        &replaced,
                        &HashMap::new(),
                        fine_end,
                    )?,
                    crate::density_inset::region_sizes(
                        scored,
                        &created,
                        &HashMap::new(),
                        fine_end,
                    )?,
                ))
            })
            .transpose()
    })?;
    if let Some(((before, after), (_, factor))) = sizes.zip(measure)
        && let Some(reason) = crate::density_inset::coarsening(count_target, factor, before, after)
    {
        return Err(crate::errors::SolveError::new_err(reason));
    }
    Ok((
        phase,
        moved,
        records,
        sizes,
        limited,
        shape_fraction,
        choices,
    ))
}

/// How one ordinary Original Surface disk gets its layout.
#[derive(Clone, Copy, PartialEq, Debug)]
pub(crate) enum Family {
    /// Rows constructed directly on the selected 3D triangles.
    Rows,
}

const ROWS_REFUSED: &str =
    "The search found no usable fill for this patch with Goal Shape set to Original Surface.";

#[allow(clippy::too_many_arguments)]
impl DiskInput {
    /// The selected faces as the guide mesh Relax Interior smooths a fitted layout on.
    pub(super) fn source_surface(&self) -> crate::physical_relax::GuideMesh {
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
}

#[allow(clippy::too_many_arguments)]
fn finish_family(
    disk: &DiskInput,
    py: Python<'_>,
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
    let (layout, relaxed, status) = if options.mode == "GRID" {
        let (layout, loops) = py.detach(|| {
            surface_rows::inset(
                disk,
                true,
                Some(0),
                &masks,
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
        (layout, None, status)
    } else {
        py.detach(|| disk.prepared_fit("ORIGINAL", options, &masks, budget))?
            .ok_or(Error::Solve(ROWS_REFUSED, 0))?
    };
    py.detach(|| {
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
    .map_err(Into::into)
}

fn concentrated_density(
    disk: &DiskInput,
    finished: &Finished,
    options: &Options,
    area: Option<f64>,
    budget: &Budget,
) -> Result<bool, Error> {
    use crate::density_inset::{physical_fit, region_sizes};
    let Some((factor, scan)) = options.density else {
        return Ok(false);
    };
    if factor == 1. {
        return Ok(false);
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
    let concentrated = ratio >= 1.5
        && physical.is_some_and(|(relative, error)| {
            relative < 0.5
                || (error > 2.
                    && before.0 > 0.
                    && after.0 > 0.
                    && before.0 / after.0 < ratio.sqrt())
        });
    Ok(concentrated)
}

/// Measures a fill as the border search measures its winner; alternatives call it on
/// the threads that fitted them.
pub(crate) type Score<'a> =
    &'a (dyn Fn(Python<'_>, &Finished) -> PyResult<crate::result_quality::Quality> + Sync);

/// Rebuild and validate an Original Surface disk using 3D rows.
#[allow(clippy::too_many_arguments)]
pub(crate) fn contest(
    disk: &DiskInput,
    py: Python<'_>,
    images: &[Image],
    maps: &crate::source_constraints::Maps,
    options: &Options,
    density_area: Option<f64>,
    score: Score<'_>,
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
        Ok(mut relaxed) => {
            let baseline = finished
                .status
                .surface_gap
                .map_or(0., |(gap, target)| gap - target);
            match py.detach(|| surface_rows::fit_excess(disk, &relaxed, budget)) {
                Ok((gap, target, source_gap)) if gap - target <= baseline => {
                    relaxed.status.source_gap = source_gap;
                    relaxed.status.surface_gap = (gap > target).then_some((gap, target));
                    relaxed.status.surface_unmeasured = false;
                }
                result @ (Ok(_) | Err(Error::Timeout)) => {
                    finished.status.limited |= result == Err(Error::Timeout);
                    finished.status.unrelaxed = true;
                    return Ok((finished, family));
                }
                Err(e) => return Err(e.into()),
            }
            if !options.move_boundary {
                return Ok((relaxed, family));
            }
            if !finished.status.surface_unmeasured {
                let rate = |fit: &mut Finished,
                            parent: Option<crate::candidate_audit::Link>|
                 -> PyResult<_> {
                    let q = score(py, fit)?;
                    let rank = q.placement(fit.status.source_gap, budget);
                    let evidence = crate::candidate_audit::Score::ranked(rank);
                    let record = &mut fit.records[0];
                    let layout = record.6.as_mut().unwrap_or(&mut record.5);
                    let link = budget.journal.placement(
                        &fit.phase,
                        &fit.moved,
                        "relaxation comparison",
                        evidence,
                        &[],
                        layout.candidate.clone().into_iter().chain(parent),
                    );
                    layout.candidate = Some(link.clone());
                    Ok((rank.cost, link))
                };
                let (old, parent) = rate(&mut finished, None)?;
                let (new, _) = rate(&mut relaxed, Some(parent))?;
                if crate::result_quality::Quality::improved_cost(new, Some(old)).is_some() {
                    return Ok((relaxed, family));
                }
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
    images: &[Image],
    maps: &crate::source_constraints::Maps,
    options: &Options,
    density_area: Option<f64>,
    attempt: &Budget,
    stop: &Budget,
) -> Result<Finished, FitFailure> {
    let mut finished = finish_family(disk, py, images, maps, options, attempt)?;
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
    let concentrated = options.inset
        && options.density.is_some_and(|(_, scan)| scan != 0)
        && py.detach(|| concentrated_density(disk, &finished, options, density_area, stop))?;
    py.detach(|| measure_surface_fit(disk, &mut finished, attempt))?;
    if concentrated {
        return Err(Problem::message(
            "The fill would concentrate the extra faces in too little of the patch to achieve the requested density across it."
        ).into());
    }
    Ok(finished)
}

fn measure_surface_fit(
    disk: &DiskInput,
    finished: &mut Finished,
    budget: &Budget,
) -> Result<(), Error> {
    match surface_rows::fit_excess(disk, finished, budget) {
        Ok((gap, target, source_gap)) => {
            finished.status.source_gap = source_gap;
            finished.status.surface_gap = (gap > target).then_some((gap, target));
            finished.status.surface_unmeasured = false;
        }
        Err(Error::Timeout) => {
            finished.status.limited = true;
            finished.status.surface_unmeasured = true;
        }
        Err(error) => return Err(error),
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn balance_density(
    disk: &DiskInput,
    images: &[Image],
    maps: &crate::source_constraints::Maps,
    options: &Options,
    target_area: f64,
    original: &mut Finished,
    budget: &Budget,
) -> Result<Option<Finished>, FitFailure> {
    let measure = |finished: &mut Finished| -> Result<Option<(f64, f64)>, Error> {
        let phase = &finished.phase;
        let moved: HashMap<_, _> = finished.moved.iter().copied().collect();
        let faces = phase.origin.as_ref().unwrap().created.iter().flatten();
        let value = crate::density_inset::physical_fit(
            phase,
            faces.map(|&f| f as usize),
            target_area,
            |v| moved.get(&v).copied().unwrap_or_else(|| phase.point(v)),
            budget,
        )?;
        if let Some((relative, deviation)) = value {
            let loss = relative.ln().abs() + deviation.ln();
            let score = crate::candidate_audit::Score::new(
                budget,
                None,
                vec![
                    ("target_area", target_area),
                    ("relative", relative),
                    ("deviation", deviation),
                    ("base", loss),
                    ("total", loss),
                ],
                [loss],
            );
            let link = finished.evidence("density balance", score, budget, &[]);
            if let Some(record) = finished.records.first_mut() {
                record.6.as_mut().unwrap_or(&mut record.5).candidate = Some(link);
            }
        }
        Ok(value)
    };
    let Some(start) = measure(original)? else {
        return Ok(None);
    };
    let trace = std::env::var_os("TOPOPATCH_TRACE_FILL_WORKFLOW").is_some();
    if trace {
        eprintln!(
            "physical density before balance {start:?} left={:?}",
            budget.remaining()
        );
    }
    // A near-target grid with modest spread need not trade path continuity
    // for more uniform cells. A good mean alone can hide extreme variation.
    if start.1 <= 1.25 || (start.0.ln().abs() <= 1.1f64.ln() && start.1 <= 1.25 * 1.1) {
        return Ok(None);
    }
    let members: BTreeSet<_> = disk.ring.iter().copied().collect();
    let masks: Vec<_> = images
        .iter()
        .filter_map(|(r, _, m, _)| (*m != 0 && r.iter().all(|v| members.contains(v))).then_some(*m))
        .collect();
    let record = &original.records[0];
    let balance = |layout: &Expanded, variant: &Options| -> Result<Option<Finished>, FitFailure> {
        let Some(balanced) =
            surface_rows::balance_area(disk, layout, &masks, &options.axes, 200, budget)?
        else {
            return Ok(None);
        };
        let mut fitted = finish_geometry(
            disk.clone(),
            images.to_vec(),
            maps.clone(),
            variant,
            "ORIGINAL",
            &members,
            balanced.with_origins_from(layout),
            None,
            original.status.clone(),
            budget,
        )?;
        measure_surface_fit(disk, &mut fitted, budget)?;
        Ok((fitted.status.fit_error() == 0.).then_some(fitted))
    };
    let rank = |(relative, deviation): (f64, f64)| relative.ln().abs() + deviation.ln();
    let mut best = balance(record.6.as_ref().unwrap_or(&record.5), options)?;
    let measured = match &mut best {
        Some(fit) => measure(fit)?.unwrap_or(start),
        None => start,
    };
    if trace {
        eprintln!(
            "physical density after balance {measured:?} left={:?}",
            budget.remaining()
        );
    }
    let mut best_measure = measured;
    let nominal = options.trial_factor;
    if (0.95..=1.05).contains(&nominal)
        && measured.0.ln().abs() > crate::fill_score::DENSITY_BAND.ln()
    {
        let nearby = nominal / measured.0.clamp(0.9, 1.1).sqrt();
        let expected = disk.faces.len() as f64;
        if (nearby - nominal).abs() * expected >= 1. {
            let variant = Options {
                trial_factor: nearby,
                ..options.clone()
            };
            let alternate = || -> Result<_, FitFailure> {
                let Some((layout, _)) = surface_rows::build(
                    disk,
                    &[],
                    &masks,
                    &options.axes,
                    Some(nearby),
                    options.row_spacing(),
                    false,
                    budget,
                )?
                else {
                    return Ok(None);
                };
                let Some(mut candidate) = balance(&layout, &variant)? else {
                    return Ok(None);
                };
                let measured = measure(&mut candidate)?.unwrap_or(start);
                Ok(Some((candidate, measured)))
            };
            // A timed-out or rejected attempt leaves the completed fit eligible.
            match alternate() {
                Ok(Some((candidate, measured))) if rank(measured) < rank(best_measure) => {
                    if trace {
                        eprintln!(
                            "physical density after a nearby layout {measured:?} left={:?}",
                            budget.remaining()
                        );
                    }
                    best = Some(candidate);
                    best_measure = measured;
                }
                Ok(_)
                | Err(FitFailure::Native(Problem::Calculation(
                    Error::Timeout | Error::Solve(..) | Error::Reflection,
                ))) => (),
                Err(error) => return Err(error),
            }
        }
    }
    Ok((rank(best_measure) < rank(start)).then_some(best).flatten())
}

#[allow(clippy::too_many_arguments)]
fn compare(
    disk: &DiskInput,
    py: Python<'_>,
    images: &[Image],
    maps: &crate::source_constraints::Maps,
    options: &Options,
    density_area: Option<f64>,
    score: Score<'_>,
    tried: &mut Vec<(Family, Option<usize>)>,
    budget: &Budget,
) -> Result<(Finished, Family), FitFailure> {
    let adaptive = options.density.is_none() && options.mode == "ADAPTIVE";
    // An odd rim with Allow Tris fills the same triangle and grid inset at every level.
    let same_at_every_level = options.allow_tris
        && !disk.ring.len().is_multiple_of(2)
        && options.row_request(&options.goal).is_some()
        && disk.complete_rim
        && !disk.faces.is_empty();
    // Alternatives from coarsest to finest. Auto fits every coarseness level and the
    // requested automatic fill last; a manual level falls back to finer levels.
    let variants: Vec<Options> = if !adaptive || disk.ring.len() <= 4 || same_at_every_level {
        vec![options.clone()]
    } else if options.automatic {
        (2..=options.spacing.min(disk.ring.len() / 4))
            .rev()
            .map(|spacing| Options {
                spacing,
                automatic: false,
                inset_grid_fallback: false,
                ..options.clone()
            })
            .chain([options.clone()])
            .collect()
    } else {
        std::iter::once(options.clone())
            .chain(
                options
                    .finer_spacing(disk.ring.len())
                    .map(|spacing| Options {
                        spacing,
                        inset_grid_fallback: false,
                        ..options.clone()
                    }),
            )
            .collect()
    };
    let requested = if options.automatic {
        variants.len() - 1
    } else {
        0
    };
    // Auto ranks the levels that meet the Surface Fit Target by layout quality, so each
    // such level is measured where it was fitted.
    let ranked = options.automatic && variants.len() > 1;
    type Level = Result<(Finished, Option<f64>), FitFailure>;
    let clean = |fit: &Level| {
        fit.as_ref()
            .is_ok_and(|(fit, _)| fit.status.fit_error() == 0.)
    };
    let fits: Vec<Level> = if variants.len() == 1 {
        vec![
            prepare_family(
                disk,
                py,
                images,
                maps,
                options,
                density_area,
                budget,
                budget,
            )
            .map(|fit| (fit, None)),
        ]
    } else {
        let jobs: Vec<crate::budget::Job<'_, Level>> = variants
            .into_iter()
            .map(|variant| {
                Box::new(move |trial: &Budget| {
                    Python::attach(|py| {
                        let fit = prepare_family(
                            disk,
                            py,
                            images,
                            maps,
                            &variant,
                            density_area,
                            trial,
                            trial,
                        )?;
                        let cost = (ranked && fit.status.fit_error() == 0.)
                            .then(|| {
                                score(py, &fit).map(|quality| {
                                    quality.cost() + trial.surface_cost(fit.status.source_gap)
                                })
                            })
                            .transpose()?;
                        Ok((fit, cost))
                    })
                }) as crate::budget::Job<'_, Level>
            })
            .collect();
        if options.automatic {
            crate::budget::compete(py, budget, jobs, clean)
        } else {
            // The requested level is preferred whenever it meets the target.
            crate::budget::in_order(py, budget, jobs, |fit| clean(fit).then_some(0.))
        }
    };
    // The fill that meets the Surface Fit Target with the best layout, otherwise the one
    // closest to it. Auto's ties go to the finer level, listed later; a manual level's to
    // the requested level, listed first.
    let mut chosen: Option<(Finished, (bool, f64, f64))> = None;
    let mut refusal = None;
    let mut timed_out = false;
    for (index, fit) in fits.into_iter().enumerate() {
        match fit {
            Ok((fit, cost)) => {
                let error = fit.status.fit_error();
                let key = (error > 0., error, cost.unwrap_or(0.));
                if chosen
                    .as_ref()
                    .is_none_or(|(_, old)| key < *old || options.automatic && key == *old)
                {
                    chosen = Some((fit, key));
                }
            }
            Err(error) if error.skip_candidate(py) => {
                timed_out |= error.timed_out(py);
                if index == requested || refusal.is_none() {
                    refusal = Some(error);
                }
            }
            Err(error) => return Err(error),
        }
    }
    let Some((mut finished, _)) = chosen else {
        tried.push((Family::Rows, None));
        return Err(refusal.expect("every alternative returns a fill or a failure"));
    };
    // A level ended by the refinement window was not needed; one ended by the deadline was.
    finished.status.limited |= timed_out && budget.expired();
    if !crate::budget::current_refinement().1
        && !budget.project_rows
        && options.inset
        && options
            .density_footprint
            .is_none_or(|(_, offset)| offset == 0)
        && finished.status.fit_error() == 0.
        && let Some(((factor, 0), area)) = options.density.zip(density_area)
    {
        let improved = py.detach(|| {
            balance_density(
                disk,
                images,
                maps,
                options,
                area / factor,
                &mut finished,
                budget,
            )
        });
        match improved {
            Ok(Some(fit)) => finished = fit,
            Ok(None) => (),
            Err(error) if error.skip_candidate(py) => (),
            Err(error) => return Err(error),
        }
    }
    score(py, &finished)?;
    tried.push((Family::Rows, Some(finished.records[0].5.input.2.len())));
    Ok((finished, Family::Rows))
}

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
    goal: &str,
    allow_tris: bool,
    retry_density: bool,
    density_area: Option<f64>,
    score: Score<'_>,
    budget: &Budget,
) -> Result<MaterialFill, FitFailure> {
    let generate = |py: Python<'_>, variant: &Options, trial: &Budget| {
        fit_materials(
            disk,
            py,
            images,
            maps,
            slots.clone(),
            variant,
            goal,
            allow_tris,
            score,
            trial,
        )
    };
    type Fit = Result<MaterialFill, FitFailure>;
    let first = crate::budget::current_refinement().1;
    let target = options
        .density
        .map(|_| disk.faces.len() as f64 * options.trial_factor);
    let rank = |py: Python<'_>, fit: &mut MaterialFill| -> Result<_, FitFailure> {
        let finished = &fit.0;
        let mut rank = crate::fill_score::Rank::measured(
            finished.status.fit_error(),
            target,
            finished.records[0].5.input.2.len(),
            score(py, finished)?.cost(),
            finished.status.source_gap,
            budget,
        );
        // A fit retry must not displace an admissible stop with a fill
        // outside the interval just because that fill costs less.
        // Different material domains can absorb very different numbers of
        // tiny quads. Compare the actual area distribution of completed joins.
        let spacing = if let Some(((factor, 0), area)) = options.density.zip(density_area)
            && options.inset
            && options.walk.is_none()
            && factor > 0.
        {
            let phase = &finished.phase;
            let moved: HashMap<_, _> = finished.moved.iter().copied().collect();
            let faces = phase.origin.as_ref().unwrap().created.iter().flatten();
            crate::density_inset::physical_fit(
                phase,
                faces.map(|&f| f as usize),
                area / factor,
                |v| moved.get(&v).copied().unwrap_or_else(|| phase.point(v)),
                budget,
            )?
            .map(|(ratio, deviation)| (area / factor, ratio, deviation))
        } else {
            None
        };
        if let Some((_, ratio, deviation)) = spacing {
            rank = rank.with_spacing(ratio, deviation);
        }
        let mut evidence = crate::candidate_audit::Score::ranked(rank);
        if let Some((area, ratio, deviation)) = spacing {
            evidence = evidence
                .term("target_area", area)
                .term("area_ratio", ratio)
                .term("area_deviation", deviation);
        }
        // As in the concentration check, less than half of the physical
        // target is a miss. Keep such a seed as a reserve, so an unfinished
        // tighter-fit retry cannot beat a completed join on pole count alone.
        let mut outside = 0.;
        if let Some((_, ratio, _)) = spacing {
            outside = f64::from(ratio < 0.5);
            evidence = evidence
                .term("minimum_ratio", 0.5)
                .ordered([rank.excess, outside, rank.cost])
                .tie(rank.density);
        }
        if let Some(walk) = options.walk {
            let [lo, hi] = walk.bounds;
            let ratio = finished.records[0].5.input.2.len() as f64 / disk.faces.len() as f64;
            outside = f64::from(!(lo <= ratio && ratio < hi));
            evidence = evidence
                .term("lower", lo)
                .term("upper", hi)
                .term("ratio", ratio)
                .ordered([rank.excess, outside, rank.cost])
                .tie(rank.density);
        }
        let key = [rank.excess, outside, rank.cost, rank.density];
        let link = finished.evidence("material recovery", evidence, budget, &fit.1);
        let record = &mut fit.0.records[0];
        record.6.as_mut().unwrap_or(&mut record.5).candidate = Some(link);
        Ok(key)
    };
    let run = |py: Python<'_>, variant: &Options, trial: &Budget| -> Fit {
        let mut best = generate(py, variant, trial)?;
        if first || variant.mode != "ADAPTIVE" || goal != "ORIGINAL" || trial.expired() {
            return Ok(best);
        }
        // A coarse domain can pass in isolation yet miss the smaller face width
        // of the joined fill. Rebuild all domains under a tighter local limit,
        // then measure the completed geometry against the original request.
        let status = &best.0.status;
        let gap = status.source_gap;
        // The walk refines the existing join directly. Retry its topology
        // only when the original surface or interval constraint failed.
        let count = best.0.records[0].5.input.2.len();
        let ratio = count as f64 / disk.faces.len() as f64;
        let in_range = options
            .walk
            .is_some_and(|w| w.bounds[0] <= ratio && ratio < w.bounds[1]);
        let explore =
            !in_range && gap > 16. * f64::from(f32::EPSILON) && trial.surface_cost(gap) > 0.;
        if !status.surface_unmeasured && (status.surface_gap.is_some() || explore) {
            let attained = gap * (count as f64 / disk.faces.len() as f64).sqrt();
            let mut tighter = if status.surface_gap.is_none() {
                crate::budget::refined_budget(trial.clone(), score(py, &best.0)?.worst_cell)
            } else {
                trial.clone()
            };
            tighter.retry_surface(attained.min(trial.surface_tolerance) / std::f64::consts::SQRT_2);
            let retry = crate::budget::with_surface_fit(tighter.surface_fit(), || {
                generate(py, variant, &tighter)
            });
            match retry {
                Ok(mut other) => {
                    py.detach(|| measure_surface_fit(disk, &mut other.0, trial))?;
                    if rank(py, &mut other)? < rank(py, &mut best)? {
                        best = other;
                    }
                }
                Err(error) if error.skip_candidate(py) => {
                    best.0.status.limited |= error.timed_out(py)
                }
                Err(error) => return Err(error),
            }
        }
        Ok(best)
    };
    let variant_job = |variant: Options| {
        let run = &run;
        Box::new(move |trial: &Budget| Python::attach(|py| run(py, &variant, trial)))
            as crate::budget::Job<'_, Fit>
    };
    let finer: Vec<_> = if options.mode == "ADAPTIVE"
        && goal == "ORIGINAL"
        && options.density.is_none()
        && !options.automatic
        && options.spacing > 1
        && !crate::budget::current_refinement().1
    {
        options.finer_spacing(disk.ring.len()).collect()
    } else {
        Vec::new()
    };
    if !finer.is_empty() {
        // The requested spacing and the finer ones are fitted together. The requested
        // one ends the others once it settles the choice: a clean fit, or a failure
        // other than a deadline.
        type Spacings = (Option<f64>, Vec<Fit>);
        let own = options.clone();
        let run = &run;
        let requested: crate::budget::Job<'_, Spacings> = Box::new(move |trial: &Budget| {
            Python::attach(|py| {
                let fit = run(py, &own, trial);
                let settled = match &fit {
                    Ok(fit) => fit.0.status.fit_error() == 0.,
                    Err(error) => !error.timed_out(py),
                };
                (settled.then_some(0.), vec![fit])
            })
        });
        let jobs: Vec<_> = finer
            .into_iter()
            .map(|spacing| {
                variant_job(Options {
                    spacing,
                    inset_grid_fallback: false,
                    ..options.clone()
                })
            })
            .collect();
        let others: crate::budget::Job<'_, Spacings> = Box::new(move |trial: &Budget| {
            let fits = Python::attach(|py| {
                crate::budget::together_in_window(
                    py,
                    trial,
                    jobs,
                    |fit: &Fit| fit.as_ref().is_ok_and(|fit| fit.0.status.fit_error() == 0.),
                    |_| Some(0.05),
                )
            });
            (None, fits)
        });
        let mut fits =
            crate::budget::in_order(py, budget, vec![requested, others], |(limit, _)| *limit)
                .into_iter()
                .flat_map(|(_, fits)| fits);
        let requested = fits.next().expect("the requested spacing is fitted first");
        let mut fits: Vec<_> = fits.collect();
        let mut limited = false;
        let mut best = match requested {
            Ok(fit) => fit,
            Err(error) => {
                // A deadline on the requested spacing keeps a finer fit that finished.
                let ready = fits
                    .iter()
                    .position(Result::is_ok)
                    .filter(|_| error.timed_out(py));
                let Some(Ok(fit)) = ready.map(|index| fits.remove(index)) else {
                    return Err(error);
                };
                limited = true;
                fit
            }
        };
        // Spacings the requested fit ended early are not candidates.
        if limited || best.0.status.fit_error() > 0. {
            for fit in fits {
                match fit {
                    Ok(fit) if fit.0.status.fit_error() < best.0.status.fit_error() => best = fit,
                    Ok(_) => (),
                    Err(error) if error.skip_candidate(py) => (),
                    Err(error) => return Err(error),
                }
            }
        }
        best.0.status.limited |= limited;
        return Ok(best);
    }
    if !retry_density || !options.inset || !options.density.is_some_and(|(_, scan)| scan == 0) {
        return run(py, options, budget);
    }
    // Nearby counts are proposals for the same request. Only an admissible
    // result opens the refinement window, and completion order never breaks ties.
    // A completed trial must already own its score when a sibling
    // shortens the search window. Never measure the winner after expiry.
    type Rated = Result<([f64; 4], MaterialFill), FitFailure>;
    let jobs = [1., 1.1, 1. / 1.1, 1.25, 1. / 1.25]
        .into_iter()
        .map(|scale| {
            let variant = Options {
                trial_factor: options.trial_factor * scale,
                ..options.clone()
            };
            let (run, rank) = (&run, &rank);
            Box::new(move |trial: &Budget| {
                Python::attach(|py| {
                    let mut fit = run(py, &variant, trial)?;
                    if fit.0.status.surface_unmeasured && !first {
                        py.detach(|| measure_surface_fit(disk, &mut fit.0, trial))?;
                    }
                    Ok((rank(py, &mut fit)?, fit))
                })
            }) as crate::budget::Job<'_, Rated>
        })
        .collect();
    let mut best = None;
    let mut failure = None;
    let results = if first {
        crate::budget::in_order(py, budget, jobs, |fit| fit.is_ok().then_some(0.))
    } else {
        crate::budget::together(py, budget, jobs, |fit| {
            fit.as_ref()
                .is_ok_and(|(_, f)| f.0.status.fit_error() == 0.)
        })
    };
    for result in results {
        match result {
            Ok((rating, fit)) => {
                // First Found cancels later scales on success. A later
                // scale that beat cancellation must not displace that same
                // success. All joins within each scale compete on cost.
                if best.as_ref().is_none_or(|(old, _)| !first && rating < *old) {
                    best = Some((rating, fit));
                }
            }
            Err(error) if error.skip_candidate(py) => {
                failure.get_or_insert(error);
            }
            Err(error) => return Err(error),
        }
    }
    best.map(|(_, fit)| fit)
        .ok_or_else(|| failure.expect("the nominal count was attempted"))
}

#[allow(clippy::too_many_arguments)]
fn fit_materials(
    disk: &DiskInput,
    py: Python<'_>,
    images: &[Image],
    maps: &crate::source_constraints::Maps,
    slots: Vec<i32>,
    options: &Options,
    goal: &str,
    allow_tris: bool,
    score: Score<'_>,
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
    let finish_joined = |layout: Expanded, mut status: FitStatus| -> Result<Finished, FitFailure> {
        let layout = if goal == "ORIGINAL" {
            layout
        } else {
            let (rim, points, _) = layout.input.as_ref();
            let mut target = points[..*rim].to_vec();
            let flat = points[*rim..]
                .iter()
                .map(|&p| {
                    let h = crate::vector::mathutils_dot(
                        crate::vector::sub(p, disk.center),
                        disk.normal,
                    ) as f32;
                    crate::vector::sub(p, disk.normal.map(|n| n * h))
                })
                .collect::<Vec<_>>();
            if goal == "DOME" {
                let prepared = disk.goal_owned("DOME".into(), 1., false, budget.remaining())?;
                target.extend(prepared.dome.unwrap().projected(&flat, 1., budget)?);
            } else {
                target.extend(flat);
            }
            let (shaped, used) = crate::band_goal::fit_positions(
                &layout,
                target,
                &disk.source,
                &disk.ring,
                &disk.faces.iter().copied().collect::<Vec<_>>(),
                budget,
            )?;
            status.fraction = used as f32;
            shaped
        };
        Ok(finish_geometry(
            disk.clone(),
            images.to_vec(),
            maps.clone(),
            &unrelaxed,
            goal,
            &members,
            layout,
            None,
            status,
            budget,
        )?)
    };
    // Surface rows that carry the face slots come first: a disk and an adjacent band of
    // another material share their interface vertices by identity. Only when they have
    // no such layout does the material contest refill the domains.
    let spacing = options.row_spacing();
    let factor = options.density.map(|_| options.trial_factor);
    let rows = if options.mode == "ADAPTIVE" {
        match py.detach(|| {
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
        }) {
            Ok(rows) => rows,
            Err(Error::Solve(..) | Error::Reflection) => None,
            Err(error) => return Err(error.into()),
        }
    } else {
        None
    };
    let checked =
        |layout: Expanded, labels: Vec<i32>, status: FitStatus| -> Result<_, FitFailure> {
            let mut finished = py.detach(|| -> Result<_, FitFailure> {
                let mut finished = finish_joined(layout, status.clone())?;
                // Flat and Dome leave the source surface by design: only Original
                // Surface has a Surface Fit Target (as `batch_rebuild.build_disk`).
                if goal == "ORIGINAL" {
                    measure_surface_fit(disk, &mut finished, budget)?;
                }
                Ok(finished)
            })?;
            let gap = finished.status.source_gap;
            let refine = options.walk.is_some()
                && options.mode == "ADAPTIVE"
                && !finished.status.surface_unmeasured
                && finished.status.surface_gap.is_none()
                && gap > 16. * f64::from(f32::EPSILON)
                && budget.surface_cost(gap) > 0.;
            if goal == "ORIGINAL"
                && (finished.status.surface_gap.is_some() || refine)
                && !crate::budget::current_refinement().1
            {
                let mut coverage = budget.clone();
                if refine {
                    let ratio = labels.len() as f64 / disk.faces.len() as f64;
                    coverage.retry_surface(gap * (ratio / 2.).sqrt());
                }
                let corrected = || -> Result<Option<(Finished, Vec<i32>)>, FitFailure> {
                    let Some((layout, slots)) = surface_rows::fit_material_coverage(
                        disk,
                        &finished.records[0].5,
                        &labels,
                        &masks,
                        &options.axes,
                        !refine && density && options.inset,
                        &coverage,
                    )?
                    else {
                        return Ok(None);
                    };
                    let mut result = finish_joined(layout, status)?;
                    measure_surface_fit(disk, &mut result, budget)?;
                    Ok(Some((result, slots)))
                };
                match py.detach(corrected) {
                    Ok(Some((mut result, slots))) => {
                        // A passing walk probe can improve placement without
                        // regenerating its join. Compare the same connectivity.
                        let assess = |fill: &Finished, labels: &[i32]| -> Result<_, FitFailure> {
                            let rank = crate::fill_score::Rank::measured(
                                fill.status.fit_error(),
                                factor.map(|f| f * disk.faces.len() as f64),
                                labels.len(),
                                score(py, fill)?.cost(),
                                fill.status.source_gap,
                                budget,
                            );
                            let evidence = crate::candidate_audit::Score::ranked(rank)
                                .term("coverage_limit", coverage.surface_tolerance);
                            Ok((
                                rank,
                                fill.evidence("material coverage", evidence, budget, labels),
                            ))
                        };
                        let (before, original) = assess(&finished, &labels)?;
                        finished.records[0].5.candidate = Some(original.clone());
                        result.records[0].5.candidate = Some(original);
                        let (after, corrected) = assess(&result, &slots)?;
                        result.records[0].5.candidate = Some(corrected);
                        if std::env::var_os("TOPOPATCH_TRACE_FILL_WORKFLOW").is_some() {
                            eprintln!(
                                "material coverage measured {:?} before {:?}",
                                result.status.surface_gap, finished.status.surface_gap
                            );
                        }
                        if after < before {
                            return Ok((result, slots));
                        }
                    }
                    Ok(_) => (),
                    Err(error) if error.skip_candidate(py) => {
                        finished.status.limited |= error.timed_out(py);
                        if std::env::var_os("TOPOPATCH_TRACE_FILL_WORKFLOW").is_some() {
                            // Formatting the exception runs Python, which may switch to a
                            // thread waiting for stderr: never format inside the print.
                            let message = error.exception(py).to_string();
                            eprintln!("material coverage refused {message}");
                        }
                    }
                    Err(error) => return Err(error),
                }
            }
            Ok((finished, labels))
        };
    if let Some((layout, labels)) = rows {
        let status = FitStatus {
            fraction: 1.,
            started: true,
            level: (!density).then_some(spacing),
            ..Default::default()
        };
        match checked(layout, labels, status) {
            Ok((finished, labels)) => return Ok((finished, labels, Vec::new())),
            Err(error) if error.skip_candidate(py) && !error.timed_out(py) => (),
            Err(error) => return Err(error),
        }
    }
    // Adaptive and Simple Fill smooth the joined fill; an Inset smooths each domain.
    let joint_relax =
        options.relax && !density && matches!(options.mode.as_str(), "ADAPTIVE" | "GRID");
    let fit = material::Options {
        fit: Options {
            relax: options.relax && !joint_relax,
            goal: "ORIGINAL".into(),
            ..options.clone()
        },
        joint_relax,
    };
    let (layout, materials, limited, used) = disk.contest(
        py,
        slots,
        masks.clone(),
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
    let (finished, materials) = checked(layout, materials, status)?;
    Ok((finished, materials, used))
}

#[cfg(test)]
#[path = "../../tests/native_recovery_fit.rs"]
mod fit_tests;
