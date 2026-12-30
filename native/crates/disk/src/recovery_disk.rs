// SPDX-License-Identifier: CC0-1.0
//! Fitting a prepared disk: fill options, the families that compete, finishing and the
//! candidate records of the fills a disk produced.
use crate::Position;
use crate::candidate_audit::LevelOutcome;
use crate::candidate_audit::Part;
use crate::disk_input::{ComposedFit, DiskInput, RowRequest, SurfaceFit, composed_fit_excess};
use crate::errors::Fault;
use crate::fill_options::{Coarseness, Level, Loops};
use crate::surface_rows;
use crate::{
    budget::Budget,
    errors::Error,
    region_context::{Problem, RegionContext},
    work_queue::Expanded,
};
use crate::{
    density_inset::{DensityRequest, PhysicalFit, Scan},
    region_images::Image,
};
use std::collections::BTreeSet;
use std::collections::HashMap;

// Types with derived impls stay above the functions. Other crates inline those impls, and
// an edit above them would recompile those crates' shared `Vec` code.

/// One fitted image: its rim, the source faces, edges and vertices it replaces, each
/// border edge's face count after publication, its layout, and whether the user
/// selected it.
#[derive(Clone)]
pub struct Record {
    pub ring: Vec<usize>,
    pub faces: Vec<usize>,
    pub edges: Vec<usize>,
    pub vertices: Vec<usize>,
    /// Border edge → the number of faces it must have after publication.
    pub counts: std::collections::BTreeMap<usize, usize>,
    pub layout: Expanded,
    pub selected: bool,
}

/// How one ordinary Original Surface disk gets its layout.
#[derive(Clone, Copy, PartialEq, Debug)]
pub enum Family {
    /// Rows constructed directly on the selected 3D triangles.
    Rows,
}

/// A layout family a search tried, with the face count of its fill when it fitted.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct TriedFamily {
    pub family: Family,
    pub faces: Option<usize>,
}

#[derive(Clone, Copy)]
pub struct Walk {
    pub origin: f64,
    pub direction: crate::density_inset::Direction,
    pub bounds: [f64; 2],
}

impl Walk {
    /// Whether a fill of `ratio` times the source's faces is within this step.
    pub fn contains(&self, ratio: f64) -> bool {
        self.bounds[0] <= ratio && ratio < self.bounds[1]
    }
}

#[derive(Clone)]
pub struct Options {
    pub mode: String,
    pub loops: Loops,
    pub coarseness: Coarseness,
    pub axes: Vec<usize>,
    pub layers: usize,
    pub move_boundary: bool,
    pub tangent: bool,
    pub density: Option<crate::density_inset::DensityRequest>,
    /// The original selection's faces a border change kept minus the border faces it added.
    pub border_offset: isize,
    /// Achieved origin and direction of a walk, independent of each probe target.
    pub walk: Option<Walk>,
    /// The Density factor this disk's own faces must reach for the selection to meet its
    /// target count after a border change.
    pub trial_factor: f64,
    /// What `trial_factor` multiplies: the source's faces for a Density request alone.
    pub reference: crate::fill_options::Reference,
    /// A Density request matches the source's face sizes with inset rings (Adaptive
    /// Density); otherwise it compares rectangular and banded layouts (Alt Density).
    pub inset: bool,
    /// An odd rim may take one triangle.
    pub allow_tris: bool,
    /// This fill stands for its whole request, so it may fall back to the inset grid and to
    /// other levels. A level compared beside others leaves both to that comparison.
    pub inset_grid_fallback: bool,
}

/// What fitting a fill reported: its surface fit and how the search that found it ran.
#[derive(Default, Clone)]
pub struct FitStatus {
    pub surface: crate::disk_input::SurfaceFit,
    pub level: Option<Level>,
    pub limited: bool,
    /// Ring count of a fitted inset, including the one automatic Loops settled on.
    pub loops: Option<usize>,
}

impl Options {
    /// The face count this fill aims for.
    pub fn target(&self) -> crate::fill_options::FaceTarget {
        crate::fill_options::FaceTarget {
            factor: self.trial_factor,
            reference: self.reference,
            spacing: 1,
            interval: None,
        }
    }

    /// The same request on a source resampled from `before` faces to `after`. Factors of the
    /// source's face count, the walk's among them, keep the counts they stand for.
    pub fn resampled(&self, before: usize, after: usize) -> Self {
        if self.reference == crate::fill_options::Reference::Border {
            return self.clone();
        }
        let scaled = |factor: f64| factor * before as f64 / after as f64;
        Self {
            trial_factor: scaled(self.trial_factor),
            walk: self.walk.map(|walk| Walk {
                origin: scaled(walk.origin),
                bounds: walk.bounds.map(scaled),
                ..walk
            }),
            ..self.clone()
        }
    }

    /// The selection's face count after a border change with `created` faces.
    pub fn created_count(&self, created: usize) -> f64 {
        created as f64 + self.border_offset as f64
    }

    pub fn odd_density(&self, count: usize) -> bool {
        self.density.is_some() && self.inset && self.allow_tris && !count.is_multiple_of(2)
    }

    /// The variants Automatic coarseness compares on a border of `rim` edges, coarsest
    /// first and the request itself last.
    pub fn automatic_levels(&self, rim: usize) -> Vec<Self> {
        self.coarseness
            .alternatives(rim)
            .into_iter()
            .map(|coarseness| Self {
                coarseness,
                inset_grid_fallback: self.inset_grid_fallback && coarseness == self.coarseness,
                ..self.clone()
            })
            .collect()
    }

    /// The levels finer than the requested one that a border of `rim` edges admits.
    pub fn finer_levels(&self, rim: usize) -> impl Iterator<Item = Level> + use<> {
        (1..=(self.coarseness.row_spacing() - 1).min(rim / 4))
            .rev()
            .map(Level::Spacing)
    }
    /// Density factor and spacing of the surface rows an Adaptive fill asks for.
    pub fn row_request(&self) -> Option<RowRequest> {
        (self.mode == "ADAPTIVE").then(|| RowRequest {
            factor: self.density.map(|_| self.trial_factor),
            spacing: self.coarseness.row_spacing(),
        })
    }
}

impl FitStatus {
    /// Within the Surface Fit Target and unfolded.
    pub fn clean(&self) -> bool {
        self.surface.rank().clean()
    }
}

/// Why this request cannot fill a border of `count` edges, when the count is odd.
///
/// A quad interior needs an even border, unless that planner can place one triangle.
pub fn odd_refusal(count: usize, options: &Options) -> Option<String> {
    if count.is_multiple_of(2) {
        return None;
    }
    if options.density.is_some() {
        if options.odd_density(count) {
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

pub enum FitFailure {
    Native(Problem),
    Search(Fault),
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
impl From<Fault> for FitFailure {
    fn from(error: Fault) -> Self {
        Self::Search(error)
    }
}
impl From<FitFailure> for Fault {
    fn from(failure: FitFailure) -> Self {
        match failure {
            FitFailure::Native(problem) => problem.into(),
            FitFailure::Search(error) => error,
        }
    }
}
impl FitFailure {
    /// How the audit records a coarseness level that ended in this failure.
    pub fn outcome(&self) -> LevelOutcome {
        if self.timed_out() {
            LevelOutcome::TimedOut
        } else {
            LevelOutcome::Refused
        }
    }
    pub fn timed_out(&self) -> bool {
        match self {
            Self::Native(problem) => matches!(problem, Problem::Calculation(Error::Timeout)),
            Self::Search(error) => error.is_timeout(),
        }
    }
    pub fn skip_candidate(&self) -> bool {
        match self {
            Self::Native(Problem::Calculation(error)) => {
                matches!(
                    error,
                    Error::Solve { .. } | Error::Reflection | Error::Timeout
                )
            }
            Self::Native(_) => true,
            Self::Search(error) => error.is_refusal() || error.is_timeout(),
        }
    }
}
/// A fitted disk layout and what fitting reported.
pub struct Fitted {
    pub layout: Expanded,
    pub status: FitStatus,
}

/// A fill's rank and the audit record it was logged under.
pub struct RankedLink {
    pub rank: crate::fill_score::Rank,
    pub link: crate::candidate_audit::Link,
}

/// What an Adaptive row request produced: the rows' own answer, or the Inset Grid fill
/// and its ring count when every row layout was refused.
pub enum AdaptiveRows {
    Rows(Option<Expanded>),
    Grid { layout: Expanded, loops: usize },
}

/// Fitting a prepared disk with the families its options allow.
pub trait DiskFitting {
    fn fit(&self, options: &Options, masks: &[u8], budget: &Budget) -> Result<Fitted, FitFailure>;
}

impl DiskFitting for DiskInput {
    fn fit(&self, options: &Options, masks: &[u8], budget: &Budget) -> Result<Fitted, FitFailure> {
        if let Some(reason) = odd_refusal(self.ring.len(), options) {
            return Err(FitFailure::Native(Problem::message(&reason)));
        }
        Ok(self
            .prepared_fit(options, masks, budget)?
            .ok_or(Error::Solve {
                message: "No layout on the patch's surface fits this border.",
                reasons: 0,
            })?)
    }
}

/// The steps of a disk fit.
trait FitSteps {
    fn prepared_fit(
        &self,
        options: &Options,
        masks: &[u8],
        budget: &Budget,
    ) -> Result<Option<Fitted>, Error>;
    /// The inset grid competes at Auto. Manual spacing keeps priority over a grid
    /// whose density is determined by its rim.
    fn adaptive_rows(
        &self,
        request: RowRequest,
        options: &Options,
        masks: &[u8],
        budget: &Budget,
    ) -> Result<AdaptiveRows, Error>;
}

impl FitSteps for DiskInput {
    fn prepared_fit(
        &self,
        options: &Options,
        masks: &[u8],
        budget: &Budget,
    ) -> Result<Option<Fitted>, Error> {
        let mut status = FitStatus::default();
        if let Some(direct) = &self.direct {
            return Ok(Some(Fitted {
                layout: direct.clone(),
                status,
            }));
        }
        if self.rows.is_none()
            && matches!(options.mode.as_str(), "CONCENTRIC" | "CONCENTRIC_GRID")
            && let Some(crate::row_source::Inset { layout, loops }) =
                crate::row_source::transverse_inset(
                    self,
                    options.mode == "CONCENTRIC_GRID",
                    options.loops,
                    masks,
                    &options.axes,
                    budget,
                )?
        {
            status.loops = Some(loops);
            return Ok(Some(Fitted { layout, status }));
        }
        let odd_adaptive = options.density.is_none()
            && options.allow_tris
            && !self.ring.len().is_multiple_of(2)
            && options.row_request().is_some();
        if (odd_adaptive || options.odd_density(self.ring.len()))
            && self.complete_rim
            && !self.faces.is_empty()
        {
            let wanted = options
                .density
                .map(|_| self.faces.len() as f64 * options.trial_factor);
            let crate::row_source::OddInset {
                inset: crate::row_source::Inset { layout, .. },
                limited,
            } = crate::row_source::odd_inset(
                self,
                Loops::Automatic,
                masks,
                &options.axes,
                budget,
                wanted,
            )?;
            status.limited = limited;
            return Ok(Some(Fitted { layout, status }));
        }
        let rows = match (&self.rows, options.row_request()) {
            (Some(layout), _) => Some(layout.clone()),
            // Preparation already tried exactly this request.
            (None, Some(request)) if self.row_probe != Some(request) => {
                match self.adaptive_rows(request, options, masks, budget)? {
                    AdaptiveRows::Rows(layout) => layout,
                    AdaptiveRows::Grid { layout, loops } => {
                        status.loops = Some(loops);
                        return Ok(Some(Fitted { layout, status }));
                    }
                }
            }
            _ => None,
        };
        if let Some(layout) = rows {
            // Surface rows report the coarseness they used; an inset reports its rings.
            status.level = (options.mode == "ADAPTIVE" && options.density.is_none())
                .then_some(Level::Spacing(options.coarseness.row_spacing()));
            status.loops = self.fitted_loops;
            return Ok(Some(Fitted { layout, status }));
        }
        Ok(None)
    }

    fn adaptive_rows(
        &self,
        RowRequest { factor, spacing }: RowRequest,
        options: &Options,
        masks: &[u8],
        budget: &Budget,
    ) -> Result<AdaptiveRows, Error> {
        let rows = |budget: &Budget| {
            let mut trial = budget.clone();
            trial.row_interval = options.walk.map(|walk| walk.bounds);
            trial.whole_grid = true;
            trial.grid_interval = trial.row_interval;
            surface_rows::build(self, &[], masks, &options.axes, factor, spacing, &trial)
                .map(|rows| rows.map(|rows| rows.layout))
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
            Grid(Result<crate::row_source::Inset, Error>),
        }
        let compare = options.coarseness.automatic() && !crate::budget::first_found();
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
                    Outcome::Grid(crate::row_source::inset(
                        self,
                        true,
                        Loops::Automatic,
                        masks,
                        &options.axes,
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
        if crate::budget::tracing() {
            eprintln!(
                "adaptive rows spacing={spacing} rows_ok={} grid_ok={} left={:?}",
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
        if compare
            && let (
                Ok(Some(row)),
                Ok(crate::row_source::Inset {
                    layout: inset,
                    loops,
                }),
            ) = (&rows, &grid)
        {
            let choose = || -> Result<bool, Error> {
                let outside = crate::row_source::outside_context(self, budget)?;
                let source = crate::row_source::RowSource::shared(self, budget)?;
                let rank = |fill: &Expanded| -> Result<crate::candidate_audit::Key, Error> {
                    let score = source
                        .rated(fill, &[], &outside, Default::default(), budget)?
                        .score();
                    let candidate = fill.clone().assessed(budget, "adaptive rows", score, &[]);
                    Ok(candidate.key().clone())
                };
                Ok(rank(inset)? < rank(row)?)
            };
            match choose() {
                Ok(true) => {
                    return Ok(AdaptiveRows::Grid {
                        layout: inset.clone().with_origin("adaptive inset grid"),
                        loops: *loops,
                    });
                }
                Ok(false) | Err(Error::Timeout | Error::Solve { .. }) => (),
                Err(e) => return Err(e),
            }
        }
        match (rows, grid) {
            (
                Ok(None) | Err(Error::Solve { .. } | Error::Timeout),
                Ok(crate::row_source::Inset { layout, loops }),
            ) => Ok(AdaptiveRows::Grid {
                layout: layout.with_origin("adaptive inset grid"),
                loops,
            }),
            // Both searches reported a fitted face failure.
            (
                Err(Error::Solve {
                    message: rows,
                    reasons: 0,
                }),
                Err(Error::Solve {
                    message: grid,
                    reasons: 0,
                }),
            ) if rows == crate::face_checks::ROWS_FACE_FAILURE
                && grid == crate::face_checks::INSET_FACE_FAILURE =>
            {
                Err(Error::Solve {
                    message: crate::face_checks::ADAPTIVE_FACE_FAILURE,
                    reasons: 0,
                })
            }
            (Ok(None) | Err(Error::Solve { .. } | Error::Reflection), Err(Error::Timeout)) => {
                Err(Error::Timeout)
            }
            (rows, Ok(_) | Err(Error::Solve { .. } | Error::Reflection | Error::Timeout)) => {
                rows.map(AdaptiveRows::Rows)
            }
            (_, Err(error)) => Err(error),
        }
    }
}

/// The recorded candidates of the layouts `records` published.
pub fn record_parents(records: &[Record]) -> impl Iterator<Item = crate::candidate_audit::Link> {
    records.iter().filter_map(|r| r.layout.candidate.clone())
}

/// Record the fill a composed `phase` created from `records`, with `moves` applied.
pub fn record_composition(
    journal: &crate::candidate_audit::Journal,
    phase: &RegionContext,
    moves: &[Position],
    records: &[Record],
    stage: &'static str,
    score: crate::candidate_audit::Score,
    labels: &[i32],
) -> crate::candidate_audit::Link {
    phase.record_placement(
        journal,
        moves,
        stage,
        score,
        labels,
        record_parents(records),
    )
}

pub struct Finished {
    pub records: Vec<Record>,
    pub status: FitStatus,
    pub phase: RegionContext,
    pub moved: Vec<Position>,
}
impl Finished {
    pub fn evidence(
        &self,
        stage: &'static str,
        score: crate::candidate_audit::Score,
        budget: &Budget,
        labels: &[i32],
    ) -> crate::candidate_audit::Link {
        record_composition(
            &budget.journal,
            &self.phase,
            &self.moved,
            &self.records,
            stage,
            score,
            labels,
        )
    }
}
pub fn finish(
    disk: DiskInput,
    images: Vec<Image>,
    maps: crate::source_constraints::Maps,
    options: &Options,
    budget: &Budget,
) -> Result<Finished, FitFailure> {
    let members: BTreeSet<_> = disk.ring.iter().copied().collect();
    let masks: Vec<_> = images
        .iter()
        .filter_map(
            |Image {
                 ring: r, mask: m, ..
             }| (*m != 0 && r.iter().all(|v| members.contains(v))).then_some(*m),
        )
        .collect();
    let Fitted { layout, status } = disk.fit(options, &masks, budget)?;
    let mut finished = finish_geometry(
        disk.clone(),
        images,
        maps,
        options,
        &members,
        layout,
        status,
        budget,
    )?;
    measure_surface_fit(&disk, &mut finished, budget)?;
    Ok(finished)
}

#[allow(clippy::too_many_arguments)]
pub fn finish_geometry(
    disk: DiskInput,
    images: Vec<Image>,
    maps: crate::source_constraints::Maps,
    options: &Options,
    members: &BTreeSet<usize>,
    layout: Expanded,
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
    let planned_selected = images.first().is_none_or(|image| image.selected)
        || !images.iter().any(|image| image.selected);
    let copies = crate::circle_copies::reflected_copies(
        &disk.source,
        &layout,
        members,
        images,
        &HashMap::new(),
        &stop,
    )?;
    let crate::circle_copies::SourceRecord {
        ring,
        faces,
        edges,
        vertices,
        counts,
    } = disk.source_record();
    let mut records = vec![Record {
        ring,
        faces,
        edges,
        vertices,
        counts,
        layout,
        selected: planned_selected,
    }];
    records.extend(copies.into_iter().map(|c| Record {
        ring: c.ring,
        faces: c.faces,
        edges: c.edges,
        vertices: c.vertices,
        counts: c.counts,
        layout: c.layout,
        selected: c.selected,
    }));
    let Spliced { phase, moved } = finish_records(
        &disk.source,
        &mut records,
        maps,
        options.layers,
        options.move_boundary,
        options.tangent,
        false,
        &stop,
    )?;
    Ok(Finished {
        records,
        status,
        phase,
        moved,
    })
}

/// Records spliced into the source mesh, and the surrounding vertices relaxation moved.
pub struct Spliced {
    pub phase: RegionContext,
    pub moved: Vec<Position>,
}

/// Splice finished records into the source mesh and relax their surroundings.
#[allow(clippy::too_many_arguments)]
pub fn finish_records(
    source: &RegionContext,
    records: &mut [Record],
    maps: crate::source_constraints::Maps,
    layers: usize,
    move_boundary: bool,
    tangent: bool,
    band: bool,
    stop: &Budget,
) -> Result<Spliced, Problem> {
    let compose = |records: &mut [Record]| -> Result<_, Problem> {
        let edits = records
            .iter()
            .map(
                |Record {
                     ring,
                     faces,
                     edges,
                     vertices,
                     layout,
                     selected,
                     ..
                 }| {
                    crate::splice::Edit {
                        ring: ring.clone(),
                        faces: faces.clone(),
                        edges: edges.clone(),
                        vertices: vertices.clone(),
                        fill: layout.input.as_ref().clone(),
                        selected: *selected,
                    }
                },
            )
            .collect();
        let composed =
            crate::splice::compose_shared(&source.mesh, edits, Vec::new(), source.flags.slices())?;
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
        let crate::local_relaxation::border::Finished { moved, failure } =
            crate::local_relaxation::border::finish_owned(
                &phase,
                source,
                records
                    .iter()
                    .flat_map(|r| r.ring.iter().copied())
                    .collect(),
                records
                    .iter()
                    .flat_map(|r| r.faces.iter().copied())
                    .collect(),
                created,
                layers,
                move_boundary,
                maps.clone(),
                tangent,
                true,
                &records
                    .iter()
                    .map(|r| r.faces.iter().copied().collect())
                    .collect::<Vec<_>>(),
                records,
                stop,
            )?;
        if let Some(failure) = failure {
            return Err(Problem::Projection(failure));
        }
        let replaced: Vec<_> = records.iter().map(|r| r.faces.clone()).collect();
        let made: Vec<Vec<usize>> = phase
            .origin
            .as_ref()
            .unwrap()
            .created
            .iter()
            .map(|rows| rows.iter().map(|&f| f as usize).collect())
            .collect();
        if crate::region_context::untangle::copies_cross(
            source, &replaced, &phase, &made, &moved, stop,
        )? {
            return Err(Problem::message(COPIES_CROSS));
        }
        Ok(Spliced { phase, moved })
    };
    let Spliced { phase, moved } = compose(records)?;
    let origin = phase.origin.as_ref().unwrap();
    let created = origin
        .created
        .iter()
        .flatten()
        .map(|&f| f as usize)
        .collect();
    use crate::region_context::untangle::{exterior_contacts, source_contacts, worsened_pairs};
    let crossed = exterior_contacts(&phase, &created, &moved, stop)?;
    if crossed.is_empty() {
        return Ok(Spliced { phase, moved });
    }
    let replaced = records
        .iter()
        .flat_map(|r| r.faces.iter().copied())
        .collect();
    let before = source_contacts(source, &replaced, stop)?;
    let face_rows = origin.faces.clone();
    let crossings = |crossed: &crate::region_context::untangle::Contacts| {
        worsened_pairs(&before, crossed, &|f| face_rows.get(f)).collect::<Vec<_>>()
    };
    let pairs = crossings(&crossed);
    let mut turned: BTreeSet<_> = pairs.iter().map(|pair| pair.inside).collect();
    if turned.is_empty() {
        return Ok(Spliced { phase, moved });
    }
    let refusal = |pairs: Vec<crate::region_context::untangle::FacePair>| {
        let crossed = pairs.into_iter().map(|pair| pair.outside).collect();
        let vertices: BTreeSet<_> = face_rows
            .naming(&crossed)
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
    if !crate::region_context::untangle::mirrored_faces(
        &phase,
        &created,
        &mut turned,
        &maps,
        band,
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
        {
            let layout = &mut record.layout;
            let crate::adaptive::Input {
                boundary: n,
                points,
                mut faces,
            } = layout.input.as_ref().clone();
            for &i in &selected {
                faces[i].rotate_left(1);
            }
            *layout = layout.remapped(n, points, faces);
        }
    }
    let Spliced { phase, moved } = compose(records)?;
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
    Ok(Spliced { phase, moved })
}

const COPIES_CROSS: &str =
    "The fill would cross its mirrored copy. Try a gentler shape or a different selection.";

pub const ROWS_REFUSED: &str =
    "The search found no usable fill for this patch with Goal Shape set to Original Surface.";

#[allow(clippy::too_many_arguments)]
pub fn finish_family(
    disk: &DiskInput,
    images: &[Image],
    maps: &crate::source_constraints::Maps,
    options: &Options,
    budget: &Budget,
) -> Result<Finished, FitFailure> {
    let members: BTreeSet<_> = disk.ring.iter().copied().collect();
    let masks: Vec<_> = images
        .iter()
        .filter_map(
            |Image {
                 ring: r, mask: m, ..
             }| (*m != 0 && r.iter().all(|v| members.contains(v))).then_some(*m),
        )
        .collect();
    let Fitted { layout, status } = if options.mode == "GRID" {
        let crate::row_source::Inset { layout, loops } = crate::row_source::inset(
            disk,
            true,
            Loops::Count(0),
            &masks,
            &options.axes,
            options.allow_tris,
            budget,
        )?;
        let status = FitStatus {
            loops: Some(loops),
            ..Default::default()
        };
        Fitted { layout, status }
    } else {
        disk.prepared_fit(options, &masks, budget)?
            .ok_or(Error::Solve {
                message: ROWS_REFUSED,
                reasons: 0,
            })?
    };
    finish_geometry(
        disk.clone(),
        images.to_vec(),
        maps.clone(),
        options,
        &members,
        layout,
        status,
        budget,
    )
    .map_err(Into::into)
}

/// Measures a fill as the border search measures its winner; alternatives call it on
/// the threads that fitted them.
pub type Score<'a> =
    &'a (dyn Fn(&Finished) -> Result<crate::result_quality::Quality, Fault> + Sync);

#[allow(clippy::too_many_arguments)]
pub fn prepare_family(
    disk: &DiskInput,
    images: &[Image],
    maps: &crate::source_constraints::Maps,
    options: &Options,
    attempt: &Budget,
) -> Result<Finished, FitFailure> {
    let mut finished = finish_family(disk, images, maps, options, attempt)?;
    if options.density.is_some() {
        let made = finished
            .records
            .iter()
            .map(|record| record.layout.input.faces.len())
            .sum();
        if options.created_count(made) <= 0. {
            return Err(Problem::message(
                "This repair would leave no positive face count relative to the original selection.",
            )
            .into());
        }
    }
    measure_surface_fit(disk, &mut finished, attempt)?;
    Ok(finished)
}

pub fn measure_surface_fit(
    disk: &DiskInput,
    finished: &mut Finished,
    budget: &Budget,
) -> Result<(), Error> {
    match fit_excess(disk, finished, budget) {
        Ok(fit) => finished.status.surface = SurfaceFit::Measured(fit),
        Err(Error::Timeout) => {
            finished.status.limited = true;
            finished.status.surface = SurfaceFit::Unmeasured;
        }
        Err(error) => return Err(error),
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
pub fn balance_density(
    disk: &DiskInput,
    images: &[Image],
    maps: &crate::source_constraints::Maps,
    options: &Options,
    target_area: f64,
    original: &mut Finished,
    budget: &Budget,
) -> Result<Option<Finished>, FitFailure> {
    let measure = |finished: &Finished| -> Result<Option<PhysicalFit>, Error> {
        let phase = &finished.phase;
        let moved: HashMap<_, _> = finished.moved.iter().copied().collect();
        let faces = phase.origin.as_ref().unwrap().created.iter().flatten();
        crate::density_inset::physical_fit(
            phase,
            faces.map(|&f| f as usize),
            target_area,
            &|v| moved.get(&v).copied().unwrap_or_else(|| phase.point(v)),
            budget,
        )
    };
    let Some(start) = measure(original)? else {
        return Ok(None);
    };
    let trace = crate::budget::tracing();
    if trace {
        eprintln!(
            "physical density before balance {start:?} left={:?}",
            budget.remaining()
        );
    }
    // A near-target grid with modest spread need not trade path continuity
    // for more uniform cells. A good mean alone can hide extreme variation.
    if start.error <= 1.25 || (start.ratio.ln().abs() <= 1.1f64.ln() && start.error <= 1.25 * 1.1) {
        return Ok(None);
    }
    let source = crate::row_source::RowSource::shared(disk, budget)?;
    let request =
        crate::fill_score::Request::density(Some(disk.faces.len() as f64 * options.trial_factor));
    let outside = crate::row_source::outside_context(disk, budget)?;
    // The one score of the fill inside the border, which every fill here keeps.
    let rank = |finished: &mut Finished,
                fit: PhysicalFit|
     -> Result<crate::fill_score::Rank, FitFailure> {
        let rated = source.rated(&finished.records[0].layout, &[], &outside, request, budget)?;
        let rank = rated.rank;
        let evidence = rated.score().extend([
            Part::new("target_area", target_area),
            Part::new("area_ratio", fit.ratio),
            Part::new("area_deviation", fit.error),
        ]);
        let link = finished.evidence("density balance", evidence, budget, &[]);
        if let Some(record) = finished.records.first_mut() {
            record.layout.candidate = Some(link);
        }
        Ok(rank)
    };
    let original_rank = rank(original, start)?;
    let members: BTreeSet<_> = disk.ring.iter().copied().collect();
    let masks: Vec<_> = images
        .iter()
        .filter_map(
            |Image {
                 ring: r, mask: m, ..
             }| (*m != 0 && r.iter().all(|v| members.contains(v))).then_some(*m),
        )
        .collect();
    let record = &original.records[0];
    let balance = |layout: &Expanded, variant: &Options| -> Result<Option<Finished>, FitFailure> {
        let Some(balanced) =
            crate::row_source::balance_area(disk, layout, &masks, &options.axes, 200, budget)?
        else {
            return Ok(None);
        };
        let mut fitted = finish_geometry(
            disk.clone(),
            images.to_vec(),
            maps.clone(),
            variant,
            &members,
            balanced.with_origins_from(layout),
            original.status.clone(),
            budget,
        )?;
        measure_surface_fit(disk, &mut fitted, budget)?;
        Ok((fitted.status.clean()).then_some(fitted))
    };
    let ranked = |mut fill: Finished| -> Result<Option<Balanced>, FitFailure> {
        let Some(measured) = measure(&fill)? else {
            return Ok(None);
        };
        let rank = rank(&mut fill, measured)?;
        Ok(Some(Balanced {
            fill,
            rank,
            measured,
        }))
    };
    let mut best = match balance(&record.layout, options)? {
        Some(fill) => ranked(fill)?,
        None => None,
    };
    let measured = best.as_ref().map_or(start, |best| best.measured);
    if trace {
        eprintln!(
            "physical density after balance {measured:?} left={:?}",
            budget.remaining()
        );
    }
    let nominal = options.trial_factor;
    if (0.95..=1.05).contains(&nominal)
        && measured.ratio.ln().abs() > crate::fill_score::DENSITY_BAND.ln()
    {
        let nearby = nominal / measured.ratio.clamp(0.9, 1.1).sqrt();
        let expected = disk.faces.len() as f64;
        if (nearby - nominal).abs() * expected >= 1. {
            let variant = Options {
                trial_factor: nearby,
                ..options.clone()
            };
            let alternate = || -> Result<_, FitFailure> {
                let Some(crate::work_queue::SlottedLayout { layout, .. }) = surface_rows::build(
                    disk,
                    &[],
                    &masks,
                    &options.axes,
                    Some(nearby),
                    options.coarseness.row_spacing(),
                    budget,
                )?
                else {
                    return Ok(None);
                };
                match balance(&layout, &variant)? {
                    Some(fill) => ranked(fill),
                    None => Ok(None),
                }
            };
            // A timed-out or rejected attempt leaves the completed fit eligible.
            match alternate() {
                Ok(Some(candidate))
                    if best.as_ref().is_none_or(|best| candidate.rank < best.rank) =>
                {
                    if trace {
                        eprintln!(
                            "physical density after a nearby layout {:?} left={:?}",
                            candidate.measured,
                            budget.remaining()
                        );
                    }
                    best = Some(candidate);
                }
                Ok(_)
                | Err(FitFailure::Native(Problem::Calculation(
                    Error::Timeout | Error::Solve { .. } | Error::Reflection,
                ))) => (),
                Err(error) => return Err(error),
            }
        }
    }
    Ok(best
        .filter(|best| best.rank < original_rank)
        .map(|best| best.fill))
}

/// A balanced fill with its score and measured physical density.
struct Balanced {
    fill: Finished,
    rank: crate::fill_score::Rank,
    measured: PhysicalFit,
}

/// Rebuild and validate an Original Surface disk using 3D rows.
#[allow(clippy::too_many_arguments)]
pub fn contest(
    disk: &DiskInput,
    images: &[Image],
    maps: &crate::source_constraints::Maps,
    options: &Options,
    density_area: Option<f64>,
    score: Score<'_>,
    tried: &mut Vec<TriedFamily>,
    budget: &Budget,
) -> Result<Finished, FitFailure> {
    let adaptive = options.density.is_none() && options.mode == "ADAPTIVE";
    // An odd rim with Allow Tris fills the same triangle and grid inset at every level.
    let same_at_every_level = options.allow_tris
        && !disk.ring.len().is_multiple_of(2)
        && options.row_request().is_some()
        && disk.complete_rim
        && !disk.faces.is_empty();
    // Alternatives from coarsest to finest. Auto fits every coarseness level and the
    // requested automatic fill last; a manual level falls back to finer levels.
    let variants: Vec<Options> = if !adaptive || disk.ring.len() <= 4 || same_at_every_level {
        vec![options.clone()]
    } else if options.coarseness.automatic() {
        options.automatic_levels(disk.ring.len())
    } else {
        std::iter::once(options.clone())
            .chain(options.finer_levels(disk.ring.len()).map(|level| Options {
                coarseness: Coarseness::Level(level),
                inset_grid_fallback: false,
                ..options.clone()
            }))
            .collect()
    };
    let requested = if options.coarseness.automatic() {
        variants.len() - 1
    } else {
        0
    };
    // Auto ranks the levels that meet the Surface Fit Target by layout quality, so each
    // such level is measured where it was fitted.
    let ranked = options.coarseness.automatic() && variants.len() > 1;
    /// One coarseness level's fill and, when ranked, its layout cost.
    struct LevelFit {
        fit: Finished,
        cost: Option<f64>,
    }
    impl LevelFit {
        fn key(&self) -> crate::fill_score::LevelCost {
            crate::fill_score::LevelCost {
                fit: self.fit.status.surface.rank(),
                cost: self.cost.unwrap_or(0.),
            }
        }
    }
    type LevelResult = Result<LevelFit, FitFailure>;
    let clean = |fit: &LevelResult| fit.as_ref().is_ok_and(|level| level.fit.status.clean());
    let fits: Vec<LevelResult> = if variants.len() == 1 {
        vec![
            prepare_family(disk, images, maps, options, budget)
                .map(|fit| LevelFit { fit, cost: None }),
        ]
    } else {
        let jobs: Vec<crate::budget::Job<'_, LevelResult>> = variants
            .into_iter()
            .map(|variant| {
                Box::new(move |trial: &Budget| {
                    let spacing = variant.coarseness.row_spacing();
                    let fit = prepare_family(disk, images, maps, &variant, trial)
                        .inspect_err(|error| trial.journal.level(spacing, error.outcome()))?;
                    let cost = (ranked && fit.status.clean())
                        .then(|| {
                            let surface = &fit.status.surface;
                            score(&fit).map(|quality| {
                                let measures =
                                    quality.measures(surface.rank(), surface.source_gap(), 0);
                                crate::fill_score::Rank::measured(
                                    Default::default(),
                                    measures,
                                    trial,
                                )
                                .cost
                            })
                        })
                        .transpose()?;
                    let level = LevelFit { fit, cost };
                    trial.journal.level(
                        spacing,
                        LevelOutcome::Fitted(level.cost.map(|_| level.key())),
                    );
                    Ok(level)
                }) as crate::budget::Job<'_, LevelResult>
            })
            .collect();
        if options.coarseness.automatic() {
            crate::budget::compete(budget, jobs, clean)
        } else {
            // The requested level is preferred whenever it meets the target.
            crate::budget::in_order(budget, jobs, |fit| clean(fit).then_some(0.))
        }
    };
    // The fill that meets the Surface Fit Target with the best layout, otherwise the one
    // closest to it. Auto's ties go to the finer level, listed later; a manual level's to
    // the requested level, listed first.
    let mut chosen: Option<LevelFit> = None;
    let mut refusal = None;
    let mut timed_out = false;
    for (index, fit) in fits.into_iter().enumerate() {
        match fit {
            Ok(level) => {
                let key = level.key();
                if chosen.as_ref().is_none_or(|old| {
                    let old = old.key();
                    key < old || options.coarseness.automatic() && key == old
                }) {
                    chosen = Some(level);
                }
            }
            Err(error) if error.skip_candidate() => {
                timed_out |= error.timed_out();
                if index == requested || refusal.is_none() {
                    refusal = Some(error);
                }
            }
            Err(error) => return Err(error),
        }
    }
    let Some(LevelFit {
        fit: mut finished, ..
    }) = chosen
    else {
        tried.push(TriedFamily {
            family: Family::Rows,
            faces: None,
        });
        return Err(refusal.expect("every alternative returns a fill or a failure"));
    };
    // A level ended by the refinement window was not needed; one ended by the deadline was.
    finished.status.limited |= timed_out && budget.expired();
    // Balancing moves every interior vertex, so it can also unfold a fill that otherwise
    // meets the Surface Fit Target.
    if !crate::budget::first_found()
        && !budget.project_rows
        && options.inset
        && options.border_offset == 0
        && finished.status.surface.rank().excess == 0.
        && let Some((
            DensityRequest {
                factor,
                scan: Scan::Exact,
            },
            area,
        )) = options.density.zip(density_area)
    {
        let improved = {
            balance_density(
                disk,
                images,
                maps,
                options,
                area / factor,
                &mut finished,
                budget,
            )
        };
        match improved {
            Ok(Some(fit)) => finished = fit,
            Ok(None) => (),
            Err(error) if error.skip_candidate() => (),
            Err(error) => return Err(error),
        }
    }
    score(&finished)?;
    tried.push(TriedFamily {
        family: Family::Rows,
        faces: Some(finished.records[0].layout.input.faces.len()),
    });
    Ok(finished)
}

/// Compare the finished surface on the same physical scale for every candidate.
pub fn fit_excess(
    disk: &DiskInput,
    finished: &Finished,
    budget: &Budget,
) -> Result<ComposedFit, Error> {
    let moved;
    let phase = if finished.moved.is_empty() {
        &finished.phase
    } else {
        moved = finished
            .phase
            .with_mesh(&finished.phase.mesh.updated(&finished.moved)?)?;
        &moved
    };
    composed_fit_excess(
        &disk.source,
        phase,
        finished
            .records
            .iter()
            .zip(finished.phase.origin.as_ref().unwrap().created.iter())
            .map(|(record, created)| crate::row_source::FitRegion {
                donors: record.faces.iter().copied().collect(),
                created: created.iter().map(|&f| f as usize).collect(),
            }),
        budget,
    )
}
