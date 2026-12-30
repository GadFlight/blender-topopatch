// SPDX-License-Identifier: CC0-1.0
//! Fill planning across connected material domains and the independent whole-disk challenger.
use crate::density_inset::{DensityRequest, Scan};
use crate::disk_input::DiskInput;
use crate::fill_options::{Coarseness, FaceTarget, Level, Loops, Reference};
use crate::material_crossings::Layout;
use crate::material_domains::domain_loops;
use crate::material_layout::{material_assemble, material_reflect};
use crate::recovery_disk::{self, DiskFitting};
use crate::region_context::Problem;
use crate::row_case::Mirrored;
use crate::surface_rows;
use crate::work_queue::SlottedLayout;
use crate::{
    budget::Budget,
    errors::{Error, Fault},
    region_context::RegionContext,
    work_queue::Expanded,
};
use std::collections::BTreeMap;
use std::collections::BTreeSet;
use std::collections::HashSet;

#[path = "material_resample.rs"]
mod resample;
use resample::EvenDomains;

use crate::material_layout::{DomainPieces, JoinOrder, Piece};
/// A domain a Density walk can fit again to another share: its piece, members, border and
/// the masks that fix the border.
struct Refittable {
    piece: usize,
    members: Vec<usize>,
    border: Vec<usize>,
    fixed: Vec<u8>,
}
/// A fitted disk, the coarseness it used and whether its search was time-limited.
struct DiskFit {
    layout: Expanded,
    level: Option<Level>,
    limited: bool,
}
/// A fitted band, or why it has none, with its audit record and whether its search was
/// time-limited.
struct BandFit {
    piece: Option<Piece>,
    origins: Vec<&'static str>,
    link: Option<crate::candidate_audit::Link>,
    level: Option<Level>,
    limited: bool,
    failure: Option<RegionFailure>,
}
/// The fit of one material domain.
enum DomainFit {
    Disk(Result<DiskFit, Fault>),
    Band(Result<BandFit, Fault>),
}
/// How the mirrors of a disk's border map it: onto itself, or onto other borders.
struct BorderMirrors {
    fixed: Vec<u8>,
    images: Vec<BorderImage>,
}
/// A reflected domain: the piece whose fit it copies, the mask that reflects it, the copy,
/// and the copied fit's origins and audit record.
struct ReflectedCopy {
    parent: usize,
    mask: u8,
    piece: Piece,
    origins: Vec<&'static str>,
    link: Option<crate::candidate_audit::Link>,
}
/// A domain's material slot and border vertices, which identify a reflected copy.
#[derive(PartialEq, Eq, PartialOrd, Ord)]
struct CopyKey {
    slot: i32,
    border: BTreeSet<usize>,
}
/// The piece a reflected piece copies and the mask that reflects it.
#[derive(Clone, Copy)]
struct Reflection {
    parent: usize,
    mask: u8,
}
/// A domain border's image under a mirror mask.
struct BorderImage {
    mask: u8,
    border: Vec<usize>,
}
/// A domain family's fitted face count and the share of the target it wanted.
#[derive(Default)]
struct Share {
    made: f64,
    wanted: f64,
}
/// Joined layouts offered from one family, and whether its search was time-limited.
pub struct Joined {
    pub inputs: Vec<JoinedInput>,
    pub limited: bool,
}

/// The chosen material fill, whether its search was limited and the coarseness levels it used.
#[derive(Clone)]
pub struct Chosen {
    pub fill: SlottedLayout,
    pub limited: bool,
    pub used: Used,
}

/// A joined fill kept for when the time runs out before the combined comparison.
pub struct Kept {
    pub chosen: Chosen,
    pub order: JoinOrder,
}

impl Kept {
    /// The fill to finish: the one the full comparison would rank first.
    pub fn best(accepted: Option<Self>, assembled: Option<Self>) -> Option<Chosen> {
        accepted
            .into_iter()
            .chain(assembled)
            .reduce(|first, second| {
                if second.order < first.order {
                    second
                } else {
                    first
                }
            })
            .map(|kept| kept.chosen)
    }
}

impl Joined {
    /// No layouts, after a search that did or did not run out of time.
    fn none(limited: bool) -> Self {
        Self {
            inputs: Vec::new(),
            limited,
        }
    }
}
type Produced = Result<Joined, Fault>;
/// The coarseness levels of the chosen fill's fitted parts.
pub type Used = Vec<Level>;
pub use crate::band_build::band_sectors::{MaterialBandFill, SectorMaterials};

type Links = Vec<crate::candidate_audit::Link>;
pub struct JoinedInput {
    layout: Layout,
    parents: Links,
    pub origins: Vec<&'static str>,
    pub levels: Used,
}

impl JoinedInput {
    pub fn generated(layout: Layout, origin: &'static str) -> Self {
        Self {
            layout,
            parents: Vec::new(),
            origins: vec![origin],
            levels: Vec::new(),
        }
    }
    pub fn refined(&self, layout: Layout) -> Self {
        Self {
            layout,
            parents: self.parents.clone(),
            origins: self.origins.clone(),
            levels: self.levels.clone(),
        }
    }
}

impl Prepared {
    fn generated(mut self) -> Vec<JoinedInput> {
        self.take_inputs(false)
    }

    fn take_inputs(&mut self, include_reference: bool) -> Vec<JoinedInput> {
        std::mem::take(&mut self.layouts)
            .into_iter()
            .zip(std::mem::take(&mut self.parents))
            .zip(std::mem::take(&mut self.origins))
            .zip(std::mem::take(&mut self.choices))
            .enumerate()
            .filter(|(i, (_, choice))| (include_reference && *i == 0) || !choice.is_empty())
            .map(|(_, (((layout, parents), origins), choice))| JoinedInput {
                layout,
                parents,
                origins,
                levels: choice.into_iter().filter_map(|i| self.levels[i]).collect(),
            })
            .collect()
    }
}

/// The refilled domains of one disk, assembled into whole layouts.
struct Prepared {
    /// The unchanged source, which is never offered, then each assembled fill.
    layouts: Vec<Layout>,
    /// The contests that chose each layout's generated pieces.
    origins: Vec<Vec<&'static str>>,
    parents: Vec<Vec<crate::candidate_audit::Link>>,
    /// The pieces each layout replaced.
    choices: Vec<Vec<usize>>,
    /// The coarseness each piece's fill used.
    levels: Vec<Option<Level>>,
    /// The first odd material border.
    odd: Option<DomainRefusal>,
    /// A domain fill was built, even one identical to its source faces.
    built: bool,
    missing_rim: Option<DomainRefusal>,
    region_failure: Option<RegionFailure>,
    limited: bool,
}

struct DomainRefusal {
    slot: i32,
    faces: usize,
    border: Vec<usize>,
}

/// A domain's refusal, kept as its parts: every report of it raises an equal fault.
struct RegionFailure {
    message: String,
    border: Vec<usize>,
    reasons: u8,
    diagnostic: Option<String>,
}

impl RegionFailure {
    fn fault(&self) -> Fault {
        let mut error = Fault::solve(self.message.clone());
        let evidence = error.details();
        evidence.reasons = self.reasons;
        evidence.vertices = Some(self.border.clone());
        evidence.diagnostic.clone_from(&self.diagnostic);
        error
    }
}

impl DomainRefusal {
    /// Record in the audit why this domain has no fill.
    fn record(&self, reason: &str, timed_out: bool, budget: &Budget) {
        use crate::candidate_audit::{Part, Refusal};
        budget.journal.refusal(
            "refused material domain",
            [
                Part::new("slot", f64::from(self.slot)),
                Part::new("faces", self.faces as f64),
                Part::new("border", self.border.len() as f64),
                Part::new("timed_out", f64::from(timed_out)),
            ],
            vec![Refusal {
                reason: reason.to_owned(),
                trials: 1,
            }],
        );
    }

    fn failure(&self, reason: &str, cause: Option<&Fault>) -> RegionFailure {
        let Self {
            slot,
            faces,
            border,
        } = self;
        let mut message = format!(
            "Material slot {slot} could not be rebuilt in a region of {faces} {}. {reason}",
            if *faces == 1 { "face" } else { "faces" }
        );
        if !border.is_empty() {
            message.push_str(" Show Problem Vertices marks the region's border.");
        }
        RegionFailure {
            message,
            border: border.clone(),
            reasons: crate::errors::reason::MATERIAL_DOMAIN | cause.map_or(0, Fault::reasons),
            diagnostic: cause.and_then(Fault::diagnostic),
        }
    }

    fn error(&self, reason: &str, cause: Option<&Fault>) -> Fault {
        self.failure(reason, cause).fault()
    }
}

pub struct Options {
    /// How one disk is fitted: Adaptive at a coarseness, or a Density inset.
    pub fit: recovery_disk::Options,
}

struct MaterialRegion<'a> {
    source: &'a RegionContext,
    ring: &'a [usize],
    faces: &'a BTreeSet<usize>,
}

impl MaterialRegion<'_> {
    /// Whether a material domain's layout follows a requested band row count. Without one,
    /// `prepare_materials` would rebuild the nominal layout. A mirror can still refuse the
    /// rows found here.
    fn follows_rows(
        &self,
        slots: &[i32],
        count: usize,
        inset: bool,
        budget: &Budget,
    ) -> Result<bool, Error> {
        let ids: Vec<_> = self.faces.iter().copied().collect();
        let rows: Vec<Vec<usize>> = ids
            .iter()
            .map(|&f| self.source.corners(f).iter().map(|&v| v as usize).collect())
            .collect();
        for domain in domain_loops(&rows, slots, budget)? {
            if let [first, second] = domain.loops.as_slice() {
                let faces = domain.members.iter().map(|&i| ids[i]).collect();
                if self
                    .contour_band(first, second, faces, count, inset, budget)?
                    .is_some()
                {
                    return Ok(true);
                }
            }
        }
        Ok(false)
    }

    /// `count` rows between a two-loop domain's rims, if the rims can take them.
    fn contour_band(
        &self,
        first: &[usize],
        second: &[usize],
        faces: Vec<usize>,
        count: usize,
        inset: bool,
        budget: &Budget,
    ) -> Result<Option<crate::material_contours::ContourMesh>, Error> {
        let positions = |ring: &[usize]| {
            ring.iter()
                .map(|&v| self.source.point(v).map(f64::from))
                .collect::<Vec<_>>()
        };
        let surface = self.source.surface(faces);
        let tree = crate::surface_projector::TriangleDistance::from_mesh(
            &surface.mesh,
            surface.faces,
            budget,
        )?;
        crate::material_contours::contour_rows(
            &positions(first),
            &positions(second),
            count,
            inset,
            &tree,
            budget,
        )
    }

    /// Fit one material band, whose rims are `loops`, on its 3D surface.
    #[allow(clippy::too_many_arguments)]
    fn material_band(
        &self,
        scoped: &RegionContext,
        slot: i32,
        loops: &[Vec<usize>],
        faces: Vec<usize>,
        masks: &[u8],
        maps: &crate::source_constraints::Maps,
        options: &Options,
        band_rows: Option<usize>,
        budget: &Budget,
    ) -> Result<BandFit, Fault> {
        let require_all = matches!(options.fit.mode.as_str(), "CONCENTRIC" | "CONCENTRIC_GRID");
        let border: Vec<usize> = loops.iter().flatten().copied().collect();
        let (mut proposal, mut link, mut level, mut failure) = (None, None, None, None);
        let mut origins = Vec::new();
        let mut limited = false;
        let boundary: BTreeSet<_> = border.iter().copied().collect();
        let fixed: Vec<_> = masks
            .iter()
            .copied()
            .filter(|&mask| {
                boundary.iter().all(|&v| {
                    let mut w = v;
                    for crate::region_context::AxisMap { axis, map } in maps.iter() {
                        if mask & (1 << axis) != 0 {
                            let Some(Mirrored::Partner(mapped)) = map.at(w) else {
                                return false;
                            };
                            w = mapped;
                        }
                    }
                    boundary.contains(&w)
                })
            })
            .collect();
        let full = crate::row_source::target_count(
            FaceTarget {
                factor: 1.,
                ..options.fit.target()
            },
            self.source,
            &faces.iter().copied().collect(),
            budget,
        )?;
        let requested = band_rows.or_else(|| {
            require_all.then(|| {
                options.fit.loops.count().map_or_else(
                    || (2. * full / border.len() as f64).round().max(1.) as usize,
                    |n| n.saturating_add(1),
                )
            })
        });
        let mirrors = crate::band_build::rim_maps(loops, &fixed, maps);
        let compact = (|| -> Result<_, Error> {
            let Some(count) = requested.filter(|_| loops.len() == 2) else {
                return Ok(None);
            };
            Ok(self
                .contour_band(
                    &loops[0],
                    &loops[1],
                    faces.clone(),
                    count,
                    options.fit.mode == "CONCENTRIC",
                    budget,
                )?
                .filter(|crate::material_contours::ContourMesh { points, quads }| {
                    let points: Vec<_> = points.iter().map(|p| p.map(|x| x as f32)).collect();
                    options.fit.axes.is_empty()
                        || crate::work_queue::preserves_seam(
                            &mirrors
                                .as_ref()
                                .map_or_else(|_| points.clone(), |maps| maps.seated(&points)),
                            quads,
                            &options.fit.axes,
                            crate::reflection::MIRROR_DISTANCE,
                        )
                }))
        })()?;
        // A row count estimated from the face count may be too low to follow the
        // surface. The band builder adds rows until it does, so such a contour band
        // is only its fallback.
        let estimated = band_rows.is_none()
            && options.fit.loops == Loops::Automatic
            && !crate::budget::first_found();
        let excess = match &compact {
            Some(crate::material_contours::ContourMesh { points, quads }) if estimated => {
                let points: Vec<_> = points.iter().map(|p| p.map(|x| x as f32)).collect();
                crate::disk_input::RowSource::for_faces(
                    self.source,
                    &faces.iter().copied().collect(),
                    budget,
                )?
                .excess(
                    &Expanded::mapped(border.len(), points, quads.clone()),
                    budget,
                )?
            }
            _ => 0.,
        };
        if let Some(crate::material_contours::ContourMesh { points, quads }) = &compact {
            // The join records its domains' generators as its parents. A compact
            // band exists only for a requested row count.
            link = requested.map(|rows| {
                let rows = crate::candidate_audit::Part::new("rows", rows as f64);
                budget.journal.record(
                    "material contours",
                    crate::candidate_audit::Geometry::Precise(std::sync::Arc::new(
                        crate::candidate_audit::PreciseGeometry {
                            boundary: border.len(),
                            points: points.clone(),
                            faces: quads.clone(),
                        },
                    )),
                    &vec![slot; quads.len()],
                    crate::candidate_audit::Score::new(
                        budget,
                        None,
                        [rows, crate::candidate_audit::Part::new("excess", excess)],
                        crate::candidate_audit::Key::new([rows]),
                    ),
                    [],
                )
            });
        }
        let (compact, mut fallback) = if excess > 0. {
            (None, compact)
        } else {
            (compact, None)
        };
        if let Some(crate::material_contours::ContourMesh { points, quads }) = compact {
            proposal = Some(Piece {
                boundary: border,
                points,
                faces: quads,
            });
        } else {
            let ring_count = if loops.len() > 2 {
                options.fit.loops.count().map(|n| n + 1)
            } else {
                options
                    .fit
                    .loops
                    .count()
                    .and_then(|n| require_all.then_some(n + 1))
            };
            let mirrors = mirrors?;
            match crate::band_build::prepare(
                scoped,
                loops.to_vec(),
                faces.clone(),
                Vec::new(),
                mirrors,
                // Coarseness spaces a band's rows as it does a disk's.
                if options.fit.density.is_some() {
                    options.fit.target()
                } else {
                    options
                        .fit
                        .target()
                        .spaced(options.fit.coarseness.row_spacing())
                },
                options.fit.allow_tris,
                options.fit.density.is_some(),
                Scan::Exact,
                None,
                options.fit.axes.clone(),
                ring_count,
                false,
                false,
                Some(sector_materials),
                true,
                // Several row counts give a band between two borders its fills, and the first of
                // them comes early. Cutting is the only way to fill a region with more borders.
                budget
                    .remaining()
                    .map(|s| if loops.len() > 2 { s } else { s * 0.25 }),
            ) {
                Ok(plan) => {
                    limited |= plan.limited;
                    proposal = Some(Piece {
                        boundary: border,
                        points: plan
                            .layout
                            .input
                            .points
                            .iter()
                            .map(|p| p.map(f64::from))
                            .collect(),
                        faces: plan.layout.input.faces.clone(),
                    });
                    link = plan.layout.candidate.clone();
                    origins = plan.layout.origins.clone();
                    level = (options.fit.mode == "ADAPTIVE" && options.fit.density.is_none())
                        .then_some(Level::Spacing(options.fit.coarseness.row_spacing()));
                }
                Err(e)
                    if (e.is_timeout() || e.is_solve())
                        && let Some(crate::material_contours::ContourMesh { points, quads }) =
                            fallback.take() =>
                {
                    limited |= e.is_timeout();
                    proposal = Some(Piece {
                        boundary: border,
                        points,
                        faces: quads,
                    });
                }
                Err(e) if e.is_timeout() || e.is_solve() => {
                    let refusal = DomainRefusal {
                        slot,
                        faces: faces.len(),
                        border: border.clone(),
                    };
                    refusal.record(&e.to_string(), e.is_timeout(), budget);
                    if e.is_timeout() {
                        limited = true;
                    } else {
                        failure = Some(refusal.failure(&e.to_string(), Some(&e)));
                    }
                }
                Err(e) => return Err(e),
            }
        }
        Ok(BandFit {
            piece: proposal,
            origins,
            link,
            level,
            limited,
            failure,
        })
    }

    /// Fit one material domain on its 3D surface.
    #[allow(clippy::too_many_arguments)]
    fn material_fit(
        &self,
        ring: &[usize],
        faces: &[usize],
        masks: &[u8],
        selected: &Option<HashSet<usize>>,
        options: &Options,
        budget: &Budget,
    ) -> Result<DiskFit, Fault> {
        let fit = &options.fit;
        if fit.mode != "ADAPTIVE" {
            // Simple Fill and the Inset modes fit their rows once, as on a whole disk.
            let grid = fit.mode != "CONCENTRIC";
            let loops = if fit.mode == "GRID" {
                Loops::Count(0)
            } else {
                fit.loops
            };
            let disk = crate::disk_prepare::prepare_owned(
                self.source,
                ring.to_vec(),
                faces.iter().copied().collect(),
                Vec::new(),
                masks.to_vec(),
                fit.mode == "GRID" && ring.len() == 4,
                selected.clone(),
                budget.remaining(),
                true,
                &fit.axes,
                None,
                false,
                Some(crate::disk_input::InsetRequest {
                    grid,
                    loops,
                    allow_tris: fit.allow_tris,
                }),
                false,
            )?;
            return match disk.fit(fit, masks, budget) {
                Ok(recovery_disk::Fitted { mut layout, status }) => {
                    if fit.mode == "CONCENTRIC_GRID"
                        && loops == Loops::Count(0)
                        && fit.density.is_some()
                    {
                        let target = fit.trial_factor * faces.len() as f64;
                        layout = crate::row_source::retarget_cap(
                            &disk, layout, target, masks, &fit.axes, budget,
                        )?;
                    }
                    Ok(DiskFit {
                        layout,
                        level: (fit.mode == "GRID").then_some(Level::Simple),
                        limited: status.limited,
                    })
                }
                Err(e) => Err(e.into()),
            };
        }
        let disk = crate::disk_prepare::prepare_owned(
            self.source,
            ring.to_vec(),
            faces.iter().copied().collect(),
            Vec::new(),
            masks.to_vec(),
            false,
            selected.clone(),
            budget.remaining(),
            true,
            &fit.axes,
            None,
            false,
            None,
            true,
        )?;
        let mut domain = budget.clone();
        domain.row_interval = fit.walk.map(|w| w.bounds).or(budget.row_interval);
        let spacing = fit.coarseness.row_spacing();
        let factor = fit.density.map(|_| fit.trial_factor);
        if fit.allow_tris && !ring.len().is_multiple_of(2) {
            let target = factor.map(|f| f * faces.len() as f64);
            let crate::row_source::OddInset {
                inset: crate::row_source::Inset { layout, .. },
                limited,
            } = crate::row_source::odd_inset(
                &disk,
                Loops::Automatic,
                masks,
                &fit.axes,
                budget,
                target,
            )?;
            return Ok(DiskFit {
                layout,
                level: fit.density.is_none().then_some(Level::Spacing(spacing)),
                limited,
            });
        }
        let rows = |budget: &Budget| {
            surface_rows::build(&disk, &[], masks, &fit.axes, factor, spacing, budget)
        };
        let level = fit.density.is_none().then_some(Level::Spacing(spacing));
        let unfitted = || {
            Error::Solve {
                message: "No tested layout fits this material region.",
                reasons: 0,
            }
            .into()
        };
        // An inset grid stands in for refused rows, as on a whole disk
        // (`recovery_disk::DiskFitting::adaptive_rows`). Toward a face count it starts from its cap.
        let loops = if factor.is_some() {
            Loops::Count(0)
        } else {
            Loops::Automatic
        };
        enum Outcome {
            Rows(Result<Option<SlottedLayout>, Error>),
            Grid(Result<crate::row_source::Inset, Error>),
        }
        let results = {
            crate::budget::in_order_pool(
                &domain,
                vec![true, false],
                |first, budget| {
                    if first {
                        Outcome::Rows(rows(budget))
                    } else {
                        Outcome::Grid(crate::row_source::inset(
                            &disk,
                            true,
                            loops,
                            masks,
                            &fit.axes,
                            fit.allow_tris,
                            budget,
                        ))
                    }
                },
                |outcome| matches!(outcome, Outcome::Rows(Ok(Some(_)))).then_some(0.),
            )
        };
        let mut results = results.into_iter();
        let (Some(Outcome::Rows(rows)), Some(Outcome::Grid(grid))) =
            (results.next(), results.next())
        else {
            unreachable!("in_order_pool returns one result per item, in order");
        };
        match (rows, grid) {
            (Ok(Some(SlottedLayout { layout, .. })), _) => Ok(DiskFit {
                layout,
                level,
                limited: false,
            }),
            (
                rows @ (Ok(None) | Err(Error::Solve { .. } | Error::Timeout)),
                Ok(crate::row_source::Inset { layout, .. }),
            ) => {
                let layout = match factor {
                    Some(factor) => crate::row_source::retarget_cap(
                        &disk,
                        layout,
                        factor * faces.len() as f64,
                        masks,
                        &fit.axes,
                        &domain,
                    )?,
                    None => layout,
                };
                Ok(DiskFit {
                    layout: layout.with_origin("adaptive inset grid"),
                    level: None,
                    limited: matches!(rows, Err(Error::Timeout)),
                })
            }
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
                }
                .into())
            }
            (Ok(None) | Err(Error::Solve { .. } | Error::Reflection), Err(Error::Timeout)) => {
                Err(Error::Timeout.into())
            }
            (Ok(None), _) => Err(unfitted()),
            (Err(error), _) => Err(error.into()),
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn prepare_materials(
        &self,
        slots: Vec<i32>,
        masks: Vec<u8>,
        maps: &crate::source_constraints::Maps,
        selected: Option<HashSet<usize>>,
        options: &Options,
        budget: &Budget,
        regular_islands: bool,
        band_rows: Option<usize>,
        source_only: bool,
    ) -> Result<Prepared, Fault> {
        // Every domain needs a fresh candidate before the combined fill can
        // publish. Another domain's old faces are temporary geometry here.
        // The assembled result is checked against the actual retained mesh.
        let scoped = self.source.replacing_together(self.faces);
        let domain_planner = MaterialRegion {
            source: &scoped,
            ring: self.ring,
            faces: self.faces,
        };
        let ids: Vec<_> = self.faces.iter().copied().collect();
        let rows: Vec<Vec<usize>> = ids
            .iter()
            .map(|&f| self.source.corners(f).iter().map(|&v| v as usize).collect())
            .collect();
        let point = |v: usize| self.source.point(v).map(f64::from);
        // A domain with an inadmissible source face must be rebuilt before a
        // separately valid proposal can change the density of another domain.
        let mut complete = true;

        let mut copies = BTreeMap::<CopyKey, ReflectedCopy>::new();
        // The reflections of disks without a fill.
        let mut unfilled = BTreeSet::<CopyKey>::new();
        let mut refittable: Vec<Refittable> = Vec::new();
        // Each piece's members, and the piece whose fit a reflected piece copies, with
        // the reflecting mask.
        let mut piece_members: Vec<Vec<usize>> = Vec::new();
        let mut reflections: Vec<Option<Reflection>> = Vec::new();
        let mut piece_origins = Vec::new();
        let mut piece_links = Vec::new();
        let mut pieces: Vec<DomainPieces> = Vec::new();
        let mut odd = None;
        let mut missing_rim = None;
        let mut region_failure = None;
        let mut levels = Vec::new();
        let mut built = false;
        let mut limited = false;

        // The Inset modes offer only the fill of every domain.
        let require_all = matches!(options.fit.mode.as_str(), "CONCENTRIC" | "CONCENTRIC_GRID");

        let areas: Vec<_> = if !source_only && options.fit.density.is_some() {
            rows.iter()
                .map(|r| {
                    f64::from(crate::mesh_input::newell_area(
                        r.iter().map(|&v| self.source.point(v)),
                    ))
                })
                .collect()
        } else {
            Vec::new()
        };
        let total_area = areas.iter().sum::<f64>();
        let domains = domain_loops(&rows, &slots, budget)?;
        let area_of = |members: &[usize]| members.iter().map(|&i| areas[i]).sum::<f64>();
        // A domain aiming for `wanted` faces.
        let wanted_options = |members: &[usize], wanted: f64| {
            let factor = wanted.max(1.) / members.len() as f64;
            Options {
                fit: recovery_disk::Options {
                    density: Some(DensityRequest {
                        factor,
                        scan: Scan::Exact,
                    }),
                    trial_factor: factor,
                    reference: Reference::Source,
                    border_offset: 0,
                    ..options.fit.clone()
                },
            }
        };
        // Each domain's share of the target, by area.
        let share = |members: &[usize]| {
            ids.len() as f64 * options.fit.trial_factor * area_of(members) / total_area
        };
        let domain_options =
            |members: &[usize]| (total_area > 0.).then(|| wanted_options(members, share(members)));
        let mirrors_of = |border: &[usize]| -> Result<BorderMirrors, Fault> {
            let own: BTreeSet<_> = border.iter().copied().collect();
            let mut mirrors = BorderMirrors {
                fixed: Vec::new(),
                images: Vec::new(),
            };
            for &mask in &masks {
                let mut image = border.to_vec();
                for crate::region_context::AxisMap { axis, map } in maps.iter() {
                    if mask & (1 << axis) != 0 {
                        for v in &mut image {
                            *v = map
                                .at(*v)
                                .and_then(Mirrored::partner)
                                .ok_or(Problem::SourceReflection(*v))?;
                        }
                    }
                }
                if image.iter().copied().collect::<BTreeSet<_>>() == own {
                    mirrors.fixed.push(mask);
                } else {
                    mirrors.images.push(BorderImage {
                        mask,
                        border: image,
                    });
                }
            }
            Ok(mirrors)
        };
        let is_gridded = |border: &[usize]| {
            regular_islands && !require_all && border.iter().all(|v| !self.ring.contains(v))
        };
        let is_band = |loops: &[Vec<usize>]| loops.len() >= 2;
        // The domains are independent, so they are fitted together. Their joins are still
        // checked and compared afterwards, which needs part of the time.
        let mut fits = BTreeMap::new();
        if !source_only {
            /// A domain to fit, with the mirrors that map its border onto itself.
            struct Request<'a> {
                domain: &'a crate::material_domains::DomainLoops,
                fixed: Vec<u8>,
            }
            let mut requests = Vec::new();
            let mut copied = BTreeSet::new();
            for domain in &domains {
                let fixed = match domain.loops.as_slice() {
                    loops if is_band(loops) => Vec::new(),
                    [border] if border.len() >= 3 => {
                        let slot = slots[domain.members[0]];
                        let key = |border: &[usize]| CopyKey {
                            slot,
                            border: border.iter().copied().collect(),
                        };
                        if copied.contains(&key(border)) {
                            continue;
                        }
                        let BorderMirrors { fixed, images } = mirrors_of(border)?;
                        copied.extend(images.iter().map(|image| key(&image.border)));
                        fixed
                    }
                    _ => continue,
                };
                requests.push(Request { domain, fixed });
            }
            let planning = budget.fraction(crate::budget::SEARCH_SHARE);
            fits.extend(crate::budget::concurrently(
                &planning,
                requests,
                |Request { domain, fixed }, stop| {
                    let crate::material_domains::DomainLoops { members, loops } = domain;
                    let local = domain_options(members);
                    let options = local.as_ref().unwrap_or(options);
                    let faces: Vec<_> = members.iter().map(|&i| ids[i]).collect();
                    let fit = if is_band(loops) {
                        DomainFit::Band(self.material_band(
                            &scoped,
                            slots[members[0]],
                            loops,
                            faces,
                            &masks,
                            maps,
                            options,
                            band_rows,
                            stop,
                        ))
                    } else {
                        let grid = is_gridded(&loops[0]).then(|| Options {
                            fit: recovery_disk::Options {
                                mode: "GRID".into(),
                                density: None,
                                ..options.fit.clone()
                            },
                        });
                        let started = crate::budget::tracing().then(std::time::Instant::now);
                        let fit = domain_planner.material_fit(
                            &loops[0],
                            &faces,
                            &fixed,
                            &selected,
                            grid.as_ref().unwrap_or(options),
                            stop,
                        );
                        if let Some(started) = started {
                            let outcome = match &fit {
                                Ok(fit) => format!("made={}", fit.layout.input.faces.len()),
                                Err(error) => error.to_string(),
                            };
                            eprintln!(
                                "material slot={} rim={} source={} elapsed_ms={:.3} {outcome}",
                                slots[members[0]],
                                loops[0].len(),
                                faces.len(),
                                started.elapsed().as_secs_f64() * 1000.,
                            );
                        }
                        DomainFit::Disk(fit)
                    };
                    (members[0], fit)
                },
                |_| false,
            ));
        }
        for crate::material_domains::DomainLoops { members, loops } in domains {
            let local = domain_options(&members);
            let mut border = if loops.len() == 1 {
                loops[0].clone()
            } else {
                Vec::new()
            };
            let band = is_band(&loops);
            budget.check()?;
            let mut vertices = Vec::new();
            let mut indices = BTreeMap::new();
            let mut old_faces = Vec::new();
            for &i in &members {
                old_faces.push(
                    rows[i]
                        .iter()
                        .map(|&v| {
                            *indices.entry(v).or_insert_with(|| {
                                vertices.push(v);
                                vertices.len() - 1
                            })
                        })
                        .collect(),
                );
            }
            let old = Piece {
                boundary: vertices.clone(),
                points: vertices.iter().copied().map(point).collect(),
                faces: old_faces,
            };
            let slot = slots[members[0]];
            let mut reflection = None;
            let mut proposal = old.clone();
            let mut origins = Vec::new();
            let mut level = None;
            let faces: Vec<_> = members.iter().map(|&i| ids[i]).collect();
            if border.len() < 3 && !band && missing_rim.is_none() {
                let boundary = if loops.is_empty() {
                    self.source
                        .facts(&faces.iter().copied().collect(), budget)?
                        .boundary
                        .iter()
                        .flat_map(|&e| self.source.ends(e))
                        .collect::<BTreeSet<_>>()
                        .into_iter()
                        .collect()
                } else {
                    loops.iter().flatten().copied().collect()
                };
                missing_rim = Some(DomainRefusal {
                    slot,
                    faces: faces.len(),
                    border: boundary,
                });
            }
            let boundary_count = loops.iter().map(Vec::len).sum::<usize>();
            if odd.is_none() && boundary_count % 2 == 1 {
                odd = Some(DomainRefusal {
                    slot,
                    faces: faces.len(),
                    border: loops.iter().flatten().copied().collect(),
                });
            }
            let mut link = None;
            if source_only {
                piece_links.push(None);
                piece_origins.push(Vec::new());
                pieces.push(DomainPieces {
                    original: old.clone(),
                    proposal: old,
                    slot,
                });
                piece_members.push(members);
                reflections.push(None);
                levels.push(None);
                complete = false;
                continue;
            }
            let border_missing = border.len() < 3 && !band;
            let key = CopyKey {
                slot,
                border: border.iter().copied().collect(),
            };
            // A reflected copy shares its parent's fit, whose coarseness is counted once.
            if band {
                border = loops.iter().flatten().copied().collect();
                let Some(DomainFit::Band(fit)) = fits.remove(&members[0]) else {
                    unreachable!("every band was fitted");
                };
                let BandFit {
                    piece,
                    origins: labels,
                    link: record,
                    level: used,
                    limited: cut,
                    failure,
                } = fit?;
                limited |= cut;
                (link, origins, level) = (record, labels, used);
                if let Some(piece) = piece {
                    proposal = piece;
                    built = true;
                } else {
                    complete = false;
                }
                if let Some(failure) = failure {
                    region_failure.get_or_insert(failure);
                }
            } else if let Some(copy) = copies.get(&key) {
                reflection = Some(Reflection {
                    parent: copy.parent,
                    mask: copy.mask,
                });
                proposal = copy.piece.clone();
                link = copy.link.clone();
                origins.clone_from(&copy.origins);
            } else if unfilled.contains(&key) {
                complete = false;
            } else if border.len() >= 3 {
                let BorderMirrors { fixed, images } = mirrors_of(&border)?;
                let gridded = is_gridded(&border);
                let Some(DomainFit::Disk(fit)) = fits.remove(&members[0]) else {
                    unreachable!("every disk that is not a reflection was fitted");
                };
                match fit {
                    Ok(DiskFit {
                        layout,
                        level: used,
                        limited: cut,
                    }) => {
                        limited |= cut;
                        level = used;
                        let pts: Vec<_> = layout
                            .input
                            .points
                            .iter()
                            .map(|p| p.map(f64::from))
                            .collect();
                        for BorderImage {
                            mask,
                            border: image,
                        } in images
                        {
                            let crate::flow::Geometry { points, faces } =
                                material_reflect(pts.clone(), layout.input.faces.clone(), mask);
                            copies.insert(
                                CopyKey {
                                    slot,
                                    border: image.iter().copied().collect(),
                                },
                                ReflectedCopy {
                                    parent: pieces.len(),
                                    mask,
                                    piece: Piece {
                                        boundary: image,
                                        points,
                                        faces,
                                    },
                                    origins: layout.origins.clone(),
                                    link: layout.candidate.clone(),
                                },
                            );
                        }
                        if !gridded && local.is_some() {
                            refittable.push(Refittable {
                                piece: pieces.len(),
                                members: members.clone(),
                                border: border.clone(),
                                fixed: fixed.clone(),
                            });
                        }
                        proposal = Piece {
                            boundary: border,
                            points: pts,
                            faces: layout.input.faces.clone(),
                        };
                        link = layout.candidate;
                        origins = layout.origins;
                        built = true;
                    }
                    Err(e) => {
                        let refusal = DomainRefusal {
                            slot,
                            faces: faces.len(),
                            border: border.clone(),
                        };
                        refusal.record(&e.to_string(), e.is_timeout(), budget);
                        if e.is_timeout() {
                            limited = true;
                        } else if e.is_solve() {
                            region_failure
                                .get_or_insert_with(|| refusal.failure(&e.to_string(), Some(&e)));
                        } else {
                            return Err(e);
                        }
                        unfilled.extend(images.into_iter().map(|image| CopyKey {
                            slot,
                            border: image.border.into_iter().collect(),
                        }));
                        complete = false;
                    }
                }
            }
            if border_missing {
                complete = false;
            }
            pieces.push(DomainPieces {
                original: old,
                proposal,
                slot,
            });
            piece_members.push(members);
            reflections.push(reflection);
            piece_links.push(link);
            piece_origins.push(origins);
            levels.push(level);
        }
        let base = pieces.len();
        // A Density walk bounds the joined fill. Each domain aims at its share of the
        // target by area, but all of a domain's usable fills can lie far from its share
        // (624 faces against a share of about 500, for example), and the join then misses
        // the interval while the other domains meet theirs. Hold the domain that missed its share by the largest ratio
        // and fit the others again to share what remains. The joins that mix these fills
        // with the first ones are ranked with the rest.
        let mut alternative = vec![None; base];
        let mut extra: Vec<DomainPieces> = Vec::new();
        if complete
            && total_area > 0.
            && !refittable.is_empty()
            && let Some(walk) = options.fit.walk
        {
            let made = |piece: usize| pieces[piece].proposal.faces.len() as f64;
            let joined = (0..base).map(made).sum::<f64>() / ids.len() as f64;
            let family = |piece: usize| reflections[piece].map_or(piece, |r| r.parent);
            // The walk also tries targets outside its interval; refitting toward one of
            // those cannot bring the join inside.
            let inside = |ratio: f64| walk.contains(ratio);
            if inside(options.fit.trial_factor) && !inside(joined) {
                let mut missed = BTreeMap::<usize, Share>::new();
                for (piece, members) in piece_members.iter().enumerate() {
                    let entry = missed.entry(family(piece)).or_default();
                    entry.made += made(piece);
                    entry.wanted += share(members);
                }
                let miss = |share: &Share| (share.made / share.wanted.max(1.)).ln().abs();
                let held_family = missed
                    .iter()
                    .max_by(|a, b| miss(a.1).total_cmp(&miss(b.1)))
                    .map(|(&family, _)| family);
                let refit: Vec<_> = refittable
                    .iter()
                    .filter(|domain| Some(domain.piece) != held_family)
                    .collect();
                let moved = |piece: usize| refit.iter().any(|domain| domain.piece == family(piece));
                let held: f64 = (0..base).filter(|&p| !moved(p)).map(made).sum();
                let moved_area: f64 = (0..base)
                    .filter(|&p| moved(p))
                    .map(|p| area_of(&piece_members[p]))
                    .sum();
                let remaining = ids.len() as f64 * options.fit.trial_factor - held;
                /// A domain to fit again and the face count it now aims for.
                struct Refit<'a> {
                    domain: &'a Refittable,
                    wanted: f64,
                }
                /// A domain fitted again.
                struct Refitted<'a> {
                    domain: &'a Refittable,
                    fit: Result<DiskFit, Fault>,
                }
                let wanted: Vec<_> = refit
                    .iter()
                    .filter(|_| remaining > 0.)
                    .map(|&domain| Refit {
                        domain,
                        wanted: remaining * area_of(&domain.members) / moved_area,
                    })
                    .filter(|refit| (refit.wanted - share(&refit.domain.members)).abs() >= 0.5)
                    .collect();
                budget.check()?;
                let fits = crate::budget::concurrently(
                    budget,
                    wanted,
                    |Refit { domain, wanted }, stop| {
                        let faces: Vec<_> = domain.members.iter().map(|&i| ids[i]).collect();
                        let options = wanted_options(&domain.members, wanted);
                        let fit = domain_planner.material_fit(
                            &domain.border,
                            &faces,
                            &domain.fixed,
                            &selected,
                            &options,
                            stop,
                        );
                        Refitted { domain, fit }
                    },
                    |_| false,
                );
                for Refitted { domain, fit } in fits {
                    let (piece, border) = (domain.piece, &domain.border);
                    let DiskFit {
                        layout,
                        level: used,
                        limited: cut,
                    } = match fit {
                        Ok(fit) => fit,
                        Err(e) if e.is_solve() => continue,
                        Err(e) if e.is_timeout() => {
                            limited = true;
                            continue;
                        }
                        Err(e) => return Err(e),
                    };
                    limited |= cut;
                    let pts: Vec<_> = layout
                        .input
                        .points
                        .iter()
                        .map(|p| p.map(f64::from))
                        .collect();
                    // A domain often refits to its first fill; its mixes would only repeat
                    // joins already made.
                    let current = &pieces[piece].proposal;
                    if pts == current.points && layout.input.faces == current.faces {
                        continue;
                    }
                    // The refitted piece and its reflected copies, with their proposals.
                    let mut fitted = vec![(
                        piece,
                        Piece {
                            boundary: border.clone(),
                            points: pts.clone(),
                            faces: layout.input.faces.clone(),
                        },
                    )];
                    for copy in
                        (0..base).filter(|&p| reflections[p].is_some_and(|r| r.parent == piece))
                    {
                        let Reflection { mask, .. } =
                            reflections[copy].expect("filtered to reflected pieces");
                        let crate::flow::Geometry { points, faces } =
                            material_reflect(pts.clone(), layout.input.faces.clone(), mask);
                        fitted.push((
                            copy,
                            Piece {
                                boundary: pieces[copy].proposal.boundary.clone(),
                                points,
                                faces,
                            },
                        ));
                    }
                    for (p, proposal) in fitted {
                        alternative[p] = Some(base + extra.len());
                        extra.push(DomainPieces {
                            original: pieces[p].original.clone(),
                            proposal,
                            slot: pieces[p].slot,
                        });
                        piece_links.push(layout.candidate.clone());
                        piece_origins.push(layout.origins.clone());
                        levels.push(used);
                    }
                }
            }
        }
        // The families fitted again; each mix of first and second fits is one join, or
        // only the join of every second fit when there are more than three families.
        let moved: Vec<_> = (0..base)
            .filter(|&p| reflections[p].is_none() && alternative[p].is_some())
            .collect();
        let mixes: Vec<usize> = match moved.len() {
            0 => Vec::new(),
            k @ 1..=3 => (1..1usize << k).collect(),
            k => vec![(1usize << k) - 1],
        };
        let mut choices = vec![Vec::new()];
        if complete {
            choices.push((0..base).collect());
        }
        let positions: BTreeMap<_, _> = self
            .ring
            .iter()
            .chain(pieces.iter().flat_map(|piece| {
                piece
                    .original
                    .boundary
                    .iter()
                    .chain(&piece.proposal.boundary)
            }))
            .map(|&v| (v, point(v)))
            .collect();
        let mut layouts = material_assemble(
            self.ring.to_vec(),
            positions.clone(),
            pieces.clone(),
            choices.clone(),
        )?;
        for mix in mixes {
            let choice: Vec<_> = (0..base)
                .map(|p| {
                    let family = reflections[p].map_or(p, |r| r.parent);
                    match moved.iter().position(|&m| m == family) {
                        Some(bit) if mix >> bit & 1 == 1 => {
                            alternative[p].expect("a moved family refits every member")
                        }
                        _ => p,
                    }
                })
                .collect();
            let chosen = choice
                .iter()
                .map(|&k| {
                    if k < base {
                        pieces[k].clone()
                    } else {
                        extra[k - base].clone()
                    }
                })
                .collect();
            layouts.extend(material_assemble(
                self.ring.to_vec(),
                positions.clone(),
                chosen,
                vec![(0..base).collect()],
            )?);
            choices.push(choice);
        }
        let origins: Vec<Vec<_>> = choices
            .iter()
            .map(|choice| {
                choice
                    .iter()
                    .flat_map(|&piece| piece_origins[piece].iter().copied())
                    .collect()
            })
            .collect();
        let parents = choices
            .iter()
            .map(|choice| {
                choice
                    .iter()
                    .filter_map(|&i| piece_links[i].clone())
                    .collect()
            })
            .collect();
        Ok(Prepared {
            parents,
            layouts,
            origins,
            choices,
            levels,
            odd,
            missing_rim,
            region_failure,
            built,
            limited,
        })
    }
}

/// Choosing the fill of a disk with several materials.
pub trait MaterialContest {
    /// Choose the fill of a disk with several materials.
    ///
    /// Each material domain is refilled inside its own border, so the material curves
    /// keep their samples; the assembled set of generated domains competes with a
    /// fill of the whole disk whose curves are re-traced across it, and for Density with
    /// strip layouts. One joint ranking picks the winner against the fan outside the rim.
    #[allow(clippy::too_many_arguments)]
    fn contest(
        &self,
        slots: Vec<i32>,
        masks: Vec<u8>,
        maps: &crate::source_constraints::Maps,
        selected: Option<HashSet<usize>>,
        options: &Options,
        budget: &Budget,
        allow_tris: bool,
    ) -> Result<Chosen, Fault>;
}

impl MaterialContest for DiskInput {
    #[allow(clippy::too_many_arguments)]
    fn contest(
        &self,
        slots: Vec<i32>,
        masks: Vec<u8>,
        maps: &crate::source_constraints::Maps,
        selected: Option<HashSet<usize>>,
        options: &Options,
        budget: &Budget,
        allow_tris: bool,
    ) -> Result<Chosen, Fault> {
        let result = self.contest_at(&slots, &masks, maps, &selected, options, budget, allow_tris);
        if let (
            Ok(current),
            Some(DensityRequest {
                factor,
                scan: Scan::Exact,
            }),
        ) = (&result, options.fit.density)
            && factor >= 2.
            && !budget.project_rows
            && let Some(candidate) = self.densify_material_rows(
                &slots,
                &masks,
                maps,
                &selected,
                options,
                budget,
                allow_tris,
                factor * self.faces.len() as f64,
                current,
            )?
        {
            return Ok(candidate);
        }
        if let Some(DensityRequest {
            scan: Scan::Exact, ..
        }) = options.fit.density
            && result.as_ref().map_or(true, |chosen| {
                (chosen.fill.layout.input.faces.len() as f64)
                    < options.fit.trial_factor * self.faces.len() as f64
            })
        {
            let mut chosen = result?;
            let stop = budget.fraction(0.5);
            let chosen_ref = &chosen;
            let refined = self
                .refine_open_material_rows(
                    chosen_ref,
                    &slots,
                    &masks,
                    options.fit.trial_factor,
                    &stop,
                )
                .and_then(|refined| {
                    refined.map_or(Ok(None), |fill| {
                        self.cheaper(
                            &chosen_ref.fill,
                            fill,
                            options,
                            "material rows refined",
                            &stop,
                        )
                    })
                });
            match refined {
                Ok(Some(fill)) => chosen.fill = fill,
                Ok(None) => (),
                Err(Error::Timeout) => chosen.limited = true,
                Err(error) => return Err(error.into()),
            }
            return Ok(chosen);
        }
        if options.fit.mode != "ADAPTIVE"
            || options.fit.density.is_some()
            || !options.fit.inset_grid_fallback
            || !result.as_ref().is_err_and(|e| e.is_solve())
        {
            return result;
        }
        let Coarseness::Level(Level::Spacing(requested)) = options.fit.coarseness else {
            return result;
        };
        // A domain fit can pass on its own and fail once joined. Denser rows
        // can follow a fold that the individual coarse fills cut across.
        let mut tried = BTreeSet::from([requested]);
        let alternatives = [requested.saturating_add(1), requested.div_ceil(2), 3, 2, 1];
        let jobs: Vec<crate::budget::Job<'_, Result<Option<Chosen>, Fault>>> = alternatives
            .into_iter()
            .filter(|spacing| tried.insert(*spacing))
            .map(|spacing| {
                let slots = &slots;
                let masks = &masks;
                let selected = &selected;
                Box::new(move |stop: &Budget| {
                    let next = Options {
                        fit: recovery_disk::Options {
                            coarseness: Coarseness::Level(Level::Spacing(spacing)),
                            ..options.fit.clone()
                        },
                    };
                    match self.contest_at(slots, masks, maps, selected, &next, stop, allow_tris) {
                        Ok(layout) => Ok(Some(layout)),
                        Err(e) if e.is_solve() || e.is_timeout() => Ok(None),
                        Err(e) => Err(e),
                    }
                }) as crate::budget::Job<'_, Result<Option<Chosen>, Fault>>
            })
            .collect();
        for attempt in crate::budget::together(budget, jobs, |result| {
            result.as_ref().is_ok_and(Option::is_some)
        }) {
            if let Some(layout) = attempt? {
                return Ok(layout);
            }
        }
        result
    }
}

/// Changes to a chosen fill compete with it by the one score.
trait Compared {
    /// `changed`, when the request rates it better than the `current` fill it was made from.
    fn cheaper(
        &self,
        current: &SlottedLayout,
        changed: SlottedLayout,
        options: &Options,
        stage: &'static str,
        budget: &Budget,
    ) -> Result<Option<SlottedLayout>, Error>;
}

impl Compared for DiskInput {
    fn cheaper(
        &self,
        current: &SlottedLayout,
        changed: SlottedLayout,
        options: &Options,
        stage: &'static str,
        budget: &Budget,
    ) -> Result<Option<SlottedLayout>, Error> {
        let source = crate::row_source::RowSource::shared(self, budget)?;
        let outside = crate::row_source::outside_context(self, budget)?;
        let count = self.faces.len();
        let request = crate::fill_score::Request::density(
            options.fit.density.map(|asked| asked.factor * count as f64),
        )
        .within(options.fit.walk.map(|walk| walk.bounds), count);
        let rate = |fill: &SlottedLayout| {
            source.rated(&fill.layout, &fill.slots, &outside, request, budget)
        };
        let old = rate(current)?;
        let new = rate(&changed)?;
        let layout = changed.layout.with_origins_from(&current.layout).assessed(
            budget,
            stage,
            new.score(),
            &changed.slots,
        );
        Ok((new.rank < old.rank).then_some(SlottedLayout {
            layout,
            slots: changed.slots,
        }))
    }
}

/// The material contest's steps: its domains, their refinement and one contest at a share.
trait MaterialSteps {
    fn domains(&self) -> MaterialRegion<'_>;
    fn refine_open_material_rows(
        &self,
        chosen: &Chosen,
        slots: &[i32],
        masks: &[u8],
        factor: f64,
        stop: &Budget,
    ) -> Result<Option<SlottedLayout>, Error>;
    #[allow(clippy::too_many_arguments)]
    fn densify_material_rows(
        &self,
        slots: &[i32],
        masks: &[u8],
        maps: &crate::source_constraints::Maps,
        selected: &Option<HashSet<usize>>,
        options: &Options,
        budget: &Budget,
        allow_tris: bool,
        target: f64,
        current: &Chosen,
    ) -> Result<Option<Chosen>, Fault>;
    #[allow(clippy::too_many_arguments)]
    fn contest_at(
        &self,
        slots: &[i32],
        masks: &[u8],
        maps: &crate::source_constraints::Maps,
        selected: &Option<HashSet<usize>>,
        options: &Options,
        budget: &Budget,
        allow_tris: bool,
    ) -> Result<Chosen, Fault>;
}

impl MaterialSteps for DiskInput {
    fn domains(&self) -> MaterialRegion<'_> {
        MaterialRegion {
            source: &self.source,
            ring: &self.ring,
            faces: &self.faces,
        }
    }

    fn refine_open_material_rows(
        &self,
        chosen: &Chosen,
        slots: &[i32],
        masks: &[u8],
        factor: f64,
        stop: &Budget,
    ) -> Result<Option<SlottedLayout>, Error> {
        let crate::adaptive::Input {
            boundary: rim,
            points,
            faces,
        } = chosen.fill.layout.input.as_ref();
        let base = Layout {
            points: points.iter().map(|p| p.map(f64::from)).collect(),
            faces: faces.clone(),
            labels: chosen.fill.slots.clone(),
        };
        let mut source_edges = BTreeMap::new();
        let mut source_interfaces = 0;
        let mut area = 0.;
        for (&f, &label) in self.faces.iter().zip(slots) {
            stop.check()?;
            let row = self.source.corners(f);
            area += f64::from(crate::mesh_input::newell_area(
                row.iter().map(|&v| self.source.point(v as usize)),
            ));
            for (&a, &b) in row.iter().zip(row.iter().cycle().skip(1)) {
                if let Some(previous) = source_edges.insert((a.min(b), a.max(b)), label) {
                    source_interfaces += usize::from(previous != label);
                }
            }
        }
        if crate::material_contours::interface_count(&base, stop)? > source_interfaces {
            return Ok(None);
        }
        let width = (area / (factor * self.faces.len() as f64)).sqrt();
        let baseline = std::sync::OnceLock::new();
        let exterior = crate::region_context::untangle::LayoutBoundary {
            source: &self.source,
            rim: &self.ring,
            replaced: &self.faces,
            baseline: &baseline,
        };
        let admit = |Layout {
                         points,
                         faces: cells,
                         labels,
                     }: &Layout,
                     stop: &Budget| {
            let coords: Vec<_> = points.iter().map(|p| p.map(|x| x as f32)).collect();
            let Some(cells) =
                crate::validation::checked_faces_owned(&coords, cells.clone(), None, stop)?
            else {
                return Ok(None);
            };
            if !crate::band_intersection::valid(&coords, &cells, stop)?
                || !exterior.clear(&coords, &cells, stop)?
            {
                return Ok(None);
            }
            Ok(Some(SlottedLayout {
                layout: Expanded::mapped(*rim, coords, cells),
                slots: labels.clone(),
            }))
        };
        crate::material_contours::refine_open_interfaces(&base, *rim, width, masks, admit, stop)
    }

    #[allow(clippy::too_many_arguments)]
    fn densify_material_rows(
        &self,
        slots: &[i32],
        masks: &[u8],
        maps: &crate::source_constraints::Maps,
        selected: &Option<HashSet<usize>>,
        options: &Options,
        budget: &Budget,
        allow_tris: bool,
        target: f64,
        current: &Chosen,
    ) -> Result<Option<Chosen>, Fault> {
        let rim = current.fill.layout.input.boundary;
        let context = match crate::row_source::outside_context(self, budget) {
            Ok(outside) => outside,
            Err(Error::Timeout) => return Ok(None),
            Err(error) => return Err(error.into()),
        };
        let surface = match crate::row_source::RowSource::shared(self, budget) {
            Ok(surface) => surface,
            Err(Error::Timeout) => return Ok(None),
            Err(error) => return Err(error.into()),
        };
        /// Densification order: the fill rating, then the pole count. The derived
        /// comparison follows the field order.
        #[derive(Clone, Copy, Debug, PartialEq, PartialOrd)]
        struct DensityRank {
            rating: crate::fill_score::Rank,
            poles: usize,
        }
        /// A densification rank and the audit record it was logged under.
        struct DensityRating {
            rank: DensityRank,
            link: crate::candidate_audit::Link,
        }
        /// A densified fill that beat the current one, and its rank.
        struct RankedLayout {
            rank: DensityRank,
            chosen: Chosen,
        }
        let rank =
            |layout: &Expanded, labels: &[i32], stop: &Budget| -> Result<DensityRating, Error> {
                let flow = context.rank_layout(&layout.input, &|| stop.check())?;
                let rated = surface.rated_flow(
                    layout,
                    labels,
                    flow,
                    surface.surface_check(layout, stop)?,
                    crate::fill_score::Request::density(Some(target)),
                    stop,
                )?;
                let (rating, score) = (rated.rank, rated.score());
                let link = stop.journal.record(
                    "material densification",
                    layout.input.clone(),
                    labels,
                    score,
                    layout.candidate.clone(),
                );
                Ok(DensityRating {
                    rank: DensityRank {
                        rating,
                        poles: flow.poles,
                    },
                    link,
                })
            };
        let initial = match rank(&current.fill.layout, &current.fill.slots, budget) {
            Ok(DensityRating { rank, .. }) => rank,
            Err(Error::Timeout) => return Ok(None),
            Err(error) => return Err(error.into()),
        };
        // Already coherent dense fills do not need another planning pass.
        if initial.rating.clean() && initial.rating.density == 0. && initial.poles <= 8 {
            return Ok(None);
        }
        let baseline = std::sync::OnceLock::new();
        let exterior = crate::region_context::untangle::LayoutBoundary {
            source: &self.source,
            rim: &self.ring,
            replaced: &self.faces,
            baseline: &baseline,
        };
        let mut jobs: Vec<crate::budget::Job<'_, Result<Option<RankedLayout>, Fault>>> = Vec::new();
        let trace = crate::budget::tracing();
        // Include a seed that needs only one new row per five existing rows.
        // Nearby shares can round to the same search on small requests.
        let mut tried = Vec::new();
        for fraction in [0.74, 0.68, 0.82, 5. / 6.] {
            let factor = (target * fraction / self.faces.len() as f64 * 10.).round() / 10.;
            if tried.contains(&factor) {
                continue;
            }
            tried.push(factor);
            let rank = &rank;
            jobs.push(Box::new(move |stop| {
                {
                    let try_rows = || -> Result<_, Fault> {
                        let plan = Options {
                            fit: recovery_disk::Options {
                                density: Some(DensityRequest { factor, scan: Scan::Exact }),
                                trial_factor: factor,
                                reference: Reference::Source,
                                border_offset: 0,
                                // A walk accepts only counts on its own side of the origin,
                                // which a coarser seed need not be on.
                                walk: None,
                                ..options.fit.clone()
                            },
                        };
                        let Chosen {
                            fill: SlottedLayout { layout: seed, slots },
                            limited,
                            used: provenance,
                        } = self.contest_at(
                            slots, masks, maps, selected, &plan, stop, allow_tris,
                        )?;
                        if trace {
                            eprintln!("material row refinement target={target:.1} seed={factor:.2} faces={}",seed.input.faces.len());
                        }
                        (|| -> Result<_, Error> {
                        let input = Layout { points: seed.input.points.iter().map(|p| p.map(f64::from)).collect(), faces: seed.input.faces.clone(), labels: slots };
                        let seam = crate::work_queue::Seam::new(
                            options.fit.axes.clone(), crate::reflection::MIRROR_DISTANCE,
                        )?;
                        let admit = |Layout { points: positions, faces: cells, .. }: &Layout, stop: &Budget| {
                            let coords = positions.iter().map(|p| p.map(|x| x as f32)).collect::<Vec<_>>();
                            let checked =
                                crate::validation::checked_faces_owned(&coords, cells.clone(), None, stop)?;
                            let Some(checked) = checked else {
                                if trace { eprintln!("material row refinement refused face geometry at {}", cells.len()); }
                                return Ok(false);
                            };
                            if !seam.admits(&coords, &checked) {
                                if trace { eprintln!("material row refinement refused seam at {}", cells.len()); }
                                return Ok(false);
                            }
                            if !crate::band_intersection::valid(&coords, &checked, stop)? {
                                if trace { eprintln!("material row refinement refused contacts at {}", cells.len()); }
                                return Ok(false);
                            }
                            if !exterior.clear(&coords, &checked, stop)? {
                                if trace { eprintln!("material row refinement refused exterior at {}", cells.len()); }
                                return Ok(false);
                            }
                            Ok(crate::reflection::generated_maps(
                                rim, positions, &checked, masks, crate::reflection::MIRROR_DISTANCE,
                                stop.remaining(),
                            )?.is_some())
                        };
                        let Some(Layout { points: positions, faces: cells, labels }) =
                            crate::material_contours::densify_closed_rows(
                                &input, rim, target, masks, &admit, stop,
                            )?
                        else {
                            return Ok(None);
                        };
                        let coords = positions
                            .iter()
                            .map(|p| p.map(|x| x as f32))
                            .collect::<Vec<_>>();
                        let Some(cells) =
                            crate::validation::checked_faces_owned(&coords, cells, None, stop)?
                        else {
                            return Ok(None);
                        };
                        let mut fill = Expanded::mapped(rim, coords, cells).with_origins_from(&seed);
                        let DensityRating { rank: rating, link } = rank(&fill, &labels, stop)?;
                        fill.candidate=Some(link);
                        if trace {
                            eprintln!("material row refinement faces={} rank={rating:?} baseline={initial:?}",fill.input.faces.len());
                        }
                        Ok((rating < initial).then_some(RankedLayout {
                            rank: rating,
                            chosen: Chosen {
                                fill: SlottedLayout { layout: fill, slots: labels },
                                limited,
                                used: provenance,
                            },
                        }))
                        })()
                        .map_err(Fault::from)
                    };
                    match try_rows() {
                        Err(error)
                            if error.is_solve()
                                || error.is_timeout() =>
                        {
                            Ok(None)
                        }
                        result => result,
                    }
                }
            }));
        }
        let mut best = None;
        for candidate in
            crate::budget::together(budget, jobs, |r| r.as_ref().is_ok_and(Option::is_some))
        {
            if let Some(candidate) = candidate?
                && best
                    .as_ref()
                    .is_none_or(|best: &RankedLayout| candidate.rank < best.rank)
            {
                best = Some(candidate);
            }
        }
        Ok(best.map(|RankedLayout { chosen, .. }| chosen))
    }

    #[allow(clippy::too_many_arguments)]
    fn contest_at(
        &self,
        slots: &[i32],
        masks: &[u8],
        maps: &crate::source_constraints::Maps,
        selected: &Option<HashSet<usize>>,
        options: &Options,
        budget: &Budget,
        allow_tris: bool,
    ) -> Result<Chosen, Fault> {
        let rim = self.ring.len();
        let mode = options.fit.mode.as_str();
        // The Inset modes offer only the fill of every domain; the source is not a choice.
        let require_all = matches!(mode, "CONCENTRIC" | "CONCENTRIC_GRID");
        // Inset ends in a triangle fan by definition.
        let allow_tris = allow_tris || mode == "CONCENTRIC";
        let density = options.fit.density;
        let publish_fill = mode == "ADAPTIVE" && density.is_none();
        let target = density.map(|DensityRequest { factor, .. }| factor * self.faces.len() as f64);
        let baseline = std::sync::OnceLock::new();
        let exterior = crate::region_context::untangle::LayoutBoundary {
            source: &self.source,
            rim: &self.ring,
            replaced: &self.faces,
            baseline: &baseline,
        };
        let prepare = |stop: &Budget, source_only| {
            self.domains().prepare_materials(
                slots.to_vec(),
                masks.to_vec(),
                maps,
                selected.clone(),
                options,
                stop,
                false,
                None,
                source_only,
            )
        };
        let source = density
            .is_some()
            .then(|| prepare(budget, true))
            .transpose()?;
        let independent_parity = source.as_ref().is_some_and(|source| source.odd.is_some());
        let mut prepared = if let Some(source) = source.filter(|_| independent_parity) {
            source
        } else {
            prepare(budget, false)?
        };
        let mut limited = prepared.limited;
        let mut layouts = prepared.take_inputs(true);
        let odd_border = prepared.odd.as_ref();
        let built = prepared.built;
        let original = layouts[0].layout.clone();
        let goal = crate::row_source::target_count(
            options.fit.target(),
            &self.source,
            &self.faces,
            budget,
        )?;
        let width = std::sync::OnceLock::new();
        let target_width =
            || *width.get_or_init(|| crate::material_contours::target_width(&original, goal));
        let plans = crate::material_flow::plans(
            &original,
            rim,
            target_width(),
            // Spaced by length, a curve's count need not match an inset's rings.
            !require_all,
            budget,
        )?;
        // An inset carries every ring's vertices across the material borders it crosses.
        let mismatches =
            (require_all && !plans.is_empty()).then(|| crate::material_flow::unavoidable(&plans));
        let outside = crate::row_source::outside_context(self, budget)?;
        let missing_rim_refusal = |domain: &DomainRefusal| {
            domain.error(
                "The fill could not trace a single closed border for this region.",
                None,
            )
        };
        let odd_refusal = |domain: &DomainRefusal| {
            domain.error(&format!("This region has {} border edges. A separate all-quad fill with fixed borders needs an even count. Enable Allow Tris to try layouts with triangles.",domain.border.len()),None)
        };
        /// The admitted join, how it ranks, whether its ranking ran out of time, and the
        /// input it came from.
        struct RankedJoin {
            fill: SlottedLayout,
            order: JoinOrder,
            limited: bool,
            source: usize,
        }
        // `limited` says the search behind these layouts was cut short, so finding nothing
        // usable among them is a timeout and not a refusal.
        let rank = |layouts: &[JoinedInput],
                    fitted: &[usize],
                    limited: bool|
         -> Result<RankedJoin, Fault> {
            if layouts.len() == 1 && fitted.is_empty() && layouts[0].layout == original && !built {
                if !allow_tris && let Some(domain) = odd_border {
                    return Err(odd_refusal(domain));
                }
                if let Some(domain) = &prepared.missing_rim {
                    return Err(missing_rim_refusal(domain));
                }
                if limited {
                    return Err(Error::Timeout.into());
                }
                if let Some(reason) = &prepared.region_failure {
                    return Err(reason.fault());
                }
                return Err(Fault::solve(
                    "No 3D layout fit the material regions while preserving their boundaries.",
                ));
            }
            let mut valid = Vec::new();
            let mut sources = Vec::new();
            let mut fitting = Vec::new();
            let mut uneven = false;
            for (i, input) in layouts.iter().enumerate() {
                let layout = &input.layout;
                if i == 0 && !fitted.contains(&0) {
                    continue;
                }
                if let Some(most) = mismatches
                    && uneven_inset(layout, rim, most, budget)?
                {
                    uneven = true;
                    continue;
                }
                if crate::work_queue::preserves_seam(
                    &layout
                        .points
                        .iter()
                        .map(|p| p.map(|x| x as f32))
                        .collect::<Vec<_>>(),
                    &layout.faces,
                    &options.fit.axes,
                    crate::reflection::MIRROR_DISTANCE,
                ) && layout
                    .faces
                    .iter()
                    .all(|f| f.len() == 4 || allow_tris && f.len() == 3)
                    && options
                        .fit
                        .walk
                        .map(|w| DensityRequest {
                            factor: w.origin,
                            scan: w.direction.into(),
                        })
                        .or(density)
                        .is_none_or(|DensityRequest { factor, scan }| {
                            // Odd-domain joins are seeds. Their row count changes
                            // before the walk checks the completed candidate.
                            independent_parity
                                || scan == Scan::Exact
                                || crate::density_inset::density_distance(
                                    layout.faces.len() as f64 / self.faces.len() as f64,
                                    factor,
                                    scan,
                                )
                                .is_some()
                        })
                {
                    if fitted.contains(&i) {
                        fitting.push(valid.len());
                    }
                    valid.push(layout.clone());
                    sources.push(i);
                }
            }
            if valid.is_empty() {
                if !allow_tris && let Some(domain) = odd_border {
                    return Err(odd_refusal(domain));
                }
                if limited {
                    return Err(Error::Timeout.into());
                }
                if let Some(reason) = &prepared.region_failure {
                    return Err(reason.fault());
                }
                if uneven {
                    return Err(Fault::solve(UNEVEN_INSET));
                }
                if density.is_none_or(|DensityRequest { scan, .. }| scan == Scan::Exact)
                    && let Some(domain) = &prepared.missing_rim
                {
                    return Err(missing_rim_refusal(domain));
                }
                return Err(Error::Solve {
                    message: if density.is_some_and(|DensityRequest { scan, .. }| scan != Scan::Exact) {
                        "No tested material-preserving fill had the permitted face types and a face count in the requested density direction."
                    } else {
                        "No fill preserved the material curves with the permitted face types."
                    },
                    reasons: 0,
                }
                .into());
            }
            let parents = sources
                .iter()
                .map(|&i| layouts[i].parents.clone())
                .collect();
            let ranked = crate::material_layout::admitted_layout(
                rim,
                valid,
                parents,
                &outside,
                budget.remaining(),
                masks.to_vec(),
                None,
                crate::reflection::MIRROR_DISTANCE,
                target,
                options.fit.coarseness.row_spacing(),
                fitting,
                exterior,
                options.fit.walk.map(|w| w.bounds),
            );
            let crate::material_layout::Admitted {
                index: i,
                geometry: crate::flow::Geometry { points, faces },
                limited: stopped,
                order,
                link,
                ..
            } = match ranked {
                // The request's material check already matched the source faces.
                Err(Error::Reflection) => {
                    return Err(Error::Solve {
                        message: "No fill found so far both preserves the material boundaries and matches the mirror. Enable Ignore Symmetry to fill the selected side independently.",
                        reasons: 0,
                    }
                    .into());
                }
                Err(Error::Solve { .. }) if limited => {
                    return Err(Error::Timeout.into());
                }
                result => result?,
            };
            let winner = sources[i];
            let mut joined = Expanded::mapped(
                rim,
                points.into_iter().map(|p| p.map(|x| x as f32)).collect(),
                faces,
            );
            joined.candidate = Some(link);
            joined.origins.clone_from(&layouts[winner].origins);
            Ok(RankedJoin {
                fill: SlottedLayout {
                    layout: joined,
                    slots: layouts[winner].layout.labels.clone(),
                },
                order,
                limited: stopped,
                source: winner,
            })
        };
        if require_all && built && crate::budget::first_found() {
            match rank(&layouts, &[], limited) {
                Ok(RankedJoin {
                    fill,
                    limited: stopped,
                    source,
                    ..
                }) => {
                    return Ok(Chosen {
                        fill,
                        limited: limited || stopped,
                        used: layouts[source].levels.clone(),
                    });
                }
                Err(error) if error.is_solve() || error.is_reflection() => {}
                Err(error) => return Err(error),
            }
        }
        let mut fitted = Vec::new();
        // Crossing rows, admitted strips and the whole-disk challenger are independent
        // candidates: they run together, each with the whole deadline, and are offered
        // in this order. Once one has produced a candidate, the others get the refinement
        // window, so ranking keeps its time.
        let mut jobs: Vec<crate::budget::Job<'_, Produced>> = Vec::new();
        // A good standalone domain can be too dense in the assembled patch.
        // Offer a second complete join, keeping the unconstrained one in the contest.
        let closer = target
            .filter(|&goal| {
                options.fit.walk.is_none()
                    && mode == "ADAPTIVE"
                    && !independent_parity
                    && layouts.iter().skip(1).any(|g| {
                        g.layout.faces.len() as f64 > goal * crate::fill_score::DENSITY_BAND
                    })
            })
            .map(|goal| {
                let ratio = goal / self.faces.len() as f64;
                [
                    ratio / crate::fill_score::DENSITY_BAND,
                    ratio * crate::fill_score::DENSITY_BAND,
                ]
            });
        if independent_parity && allow_tris || closer.is_some() {
            let prepare = &prepare;
            jobs.push(Box::new(move |stop| {
                let mut trial = stop.clone();
                trial.row_interval = closer;
                match prepare(&trial, false) {
                    Ok(parts) => {
                        let limited = parts.limited;
                        Ok(Joined {
                            inputs: parts.generated(),
                            limited,
                        })
                    }
                    Err(e) if e.is_timeout() => Ok(Joined::none(true)),
                    Err(e) if e.is_solve() => Ok(Joined::none(false)),
                    Err(e) => Err(e),
                }
            }));
        }
        if odd_border.is_some() {
            for fixed_grid in [false, true]
                .into_iter()
                .filter(|&grid| !grid || density.is_some())
            {
                let original = &original;
                jobs.push(Box::new(move |stop| {
                    match self.even_material_domains(original, masks, options, fixed_grid, stop) {
                        Err(error) if error.is_solve() => Ok(Joined::none(false)),
                        Err(error) if error.is_timeout() => Ok(Joined::none(true)),
                        outcome => outcome,
                    }
                }));
            }
        }
        for plan in plans {
            let original = &original;
            jobs.push(Box::new(move |stop| {
                match resample::resampled_domains(
                    &self.source,
                    rim,
                    original,
                    options,
                    masks,
                    plan,
                    stop,
                ) {
                    Err(e) if e.is_solve() => Ok(Joined::none(false)),
                    Err(e) if e.is_timeout() => Ok(Joined::none(true)),
                    outcome => outcome,
                }
            }));
        }
        if publish_fill && rim >= 4 && rim.is_multiple_of(2) {
            let original = &original;
            let points = original.points[..rim]
                .iter()
                .map(|p| p.map(|x| x as f32))
                .collect::<Vec<_>>();
            let crate::row_source::inset::RimCorners {
                start: corner,
                width,
                bends,
                ..
            } = crate::row_source::inset::corners(&points, masks);
            let reach = points
                .iter()
                .map(|p| crate::vector::mathutils_length(crate::vector::sub(*p, self.center)))
                .fold(0., f64::max);
            if width.saturating_mul(rim / 2 - width) <= 65536
                && bends[corner] > 1.9
                && bends[(corner + width) % (rim / 2)] > 1.9
                && original.points.iter().all(|p| {
                    f64::from(crate::vector::dot(
                        crate::vector::sub(p.map(|x| x as f32), self.center),
                        self.normal,
                    ))
                    .abs()
                        <= reach * 4e-6
                })
            {
                jobs.push(Box::new(move |stop| {
                    let trial = (|| -> Produced {
                        let row = (0..rim).map(|i| (corner + i) % rim).collect::<Vec<_>>();
                        let mut points = points;
                        let mut cells = Vec::new();
                        crate::row_source::cap(
                            &row,
                            width,
                            &mut points,
                            &mut cells,
                            None,
                            &mut |_, _| stop.check(),
                        )?;
                        let points = points.into_iter().map(|p| p.map(f64::from)).collect();
                        let geometry = crate::flow::Geometry {
                            points,
                            faces: cells,
                        };
                        let layouts = crate::material_crossings::material_crossings(
                            rim,
                            original.clone(),
                            geometry,
                            stop.remaining(),
                        )?
                        .map(|layout| JoinedInput::generated(layout, "material cap"))
                        .into_iter()
                        .collect();
                        Ok(Joined {
                            inputs: layouts,
                            limited: false,
                        })
                    })();
                    match trial {
                        Err(e) if e.is_solve() => Ok(Joined::none(false)),
                        Err(e) if e.is_timeout() => Ok(Joined::none(true)),
                        outcome => outcome,
                    }
                }));
            }
        }
        if let Some(target) = target
            && target <= 6. * rim as f64
        {
            let (original, masks) = (&original, &masks);
            jobs.push(Box::new(
                move |stop| match crate::material_strips::admitted_strips(
                    rim,
                    original.clone(),
                    masks.to_vec(),
                    target,
                    stop.remaining(),
                    Some(exterior),
                ) {
                    Ok(crate::material_strips::StripLayouts {
                        layouts: mut strips,
                        limited,
                    }) => {
                        strips
                            .sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
                        Ok(Joined {
                            inputs: strips
                                .into_iter()
                                .map(|g| JoinedInput::generated(g, "material strips"))
                                .collect(),
                            limited,
                        })
                    }
                    Err(Error::Timeout) => Ok(Joined::none(true)),
                    Err(Error::Solve { .. }) => Ok(Joined::none(false)),
                    Err(e) => Err(e.into()),
                },
            ));
        }
        if !require_all {
            let (original, masks, selected) = (&original, &masks, &selected);
            jobs.push(Box::new(move |stop| {
                let challenger = (|| {
                    let faces: Vec<_> = self.faces.iter().copied().collect();
                    let DiskFit {
                        layout: g,
                        level,
                        limited: cut,
                    } = self
                        .domains()
                        .material_fit(&self.ring, &faces, masks, selected, options, stop)?;
                    let points = g.input.points.iter().map(|p| p.map(f64::from)).collect();
                    let geometry = crate::flow::Geometry {
                        points,
                        faces: g.input.faces.clone(),
                    };
                    Ok::<_, Fault>(
                        crate::material_crossings::material_crossings(
                            rim,
                            original.clone(),
                            geometry,
                            stop.remaining(),
                        )?
                        .map(|layout| Joined {
                            inputs: vec![JoinedInput {
                                layout,
                                parents: g.candidate.into_iter().collect(),
                                origins: g.origins,
                                levels: level.into_iter().collect(),
                            }],
                            limited: cut,
                        }),
                    )
                })();
                match challenger {
                    Ok(Some(joined)) => Ok(joined),
                    Err(e) if e.is_timeout() => Ok(Joined::none(true)),
                    Err(e) if !e.is_solve() => Err(e),
                    _ => Ok(Joined::none(false)),
                }
            }));
        }
        // Only a joined, checked candidate may shorten the other jobs. Retain it
        // if the combined comparison expires. Final publication still checks fit.
        let accepted = std::sync::Mutex::new(None);
        // The fill already assembled from the domains, for when the time runs out before the
        // combined comparison. Unlike `accepted`, it leaves the other jobs their search.
        let assembled = std::sync::Mutex::new(None);
        // The assembled seed still needs density adjustment, projection and
        // possibly smoothing. Only the finished geometry can establish fit.
        let settled = std::sync::atomic::AtomicBool::new(false);
        let consider = |produced: &Produced, stop: &Budget| {
            use std::sync::atomic::Ordering;
            let Ok(Joined {
                inputs: candidates, ..
            }) = produced
            else {
                return;
            };
            if candidates.is_empty() || settled.load(Ordering::Relaxed) {
                return;
            }
            let indices = (0..candidates.len()).collect::<Vec<_>>();
            let Ok(RankedJoin {
                fill,
                order,
                source,
                ..
            }) = rank(candidates, &indices, false)
            else {
                return;
            };
            let mut kept = accepted.lock().unwrap();
            if kept.as_ref().is_some_and(|old: &Kept| old.order <= order) {
                return;
            }
            // Kept only if the combined comparison expires, so it is reported as limited.
            *kept = Some(Kept {
                chosen: Chosen {
                    fill,
                    limited: true,
                    used: candidates[source].levels.clone(),
                },
                order,
            });
            if !order.folded {
                settled.store(true, Ordering::Relaxed);
            } else if let Some(left) = stop.remaining() {
                // Finishing refuses a fold its repair cannot clear, so the others go on.
                stop.shorten_search(left * crate::budget::SEARCH_SHARE);
            }
        };
        let consider = &consider;
        let mut jobs: Vec<_> = jobs
            .into_iter()
            .map(|job| {
                Box::new(move |stop: &Budget| {
                    let produced = job(stop);
                    consider(&produced, stop);
                    produced
                }) as crate::budget::Job<'_, Produced>
            })
            .collect();
        if built && !jobs.is_empty() {
            let (rank, layouts, assembled) = (&rank, &layouts, &assembled);
            jobs.push(Box::new(move |stop| {
                if let Ok(RankedJoin {
                    fill,
                    order,
                    source,
                    ..
                }) = rank(layouts, &[], limited)
                {
                    *assembled.lock().unwrap() = Some(Kept {
                        chosen: Chosen {
                            fill,
                            limited: true,
                            used: layouts[source].levels.clone(),
                        },
                        order,
                    });
                    // The comparison and finishing need the rest.
                    if let Some(left) = stop.remaining() {
                        stop.shorten_search(left * crate::budget::SEARCH_SHARE);
                    }
                }
                Ok(Joined::none(false))
            }));
        }
        let usable = |produced: &Produced| {
            settled.load(std::sync::atomic::Ordering::Relaxed)
                && matches!(produced, Ok(joined) if !joined.inputs.is_empty())
        };
        let produced = crate::budget::together(budget, jobs, usable);
        for result in produced {
            let Joined {
                inputs: candidates,
                limited: stopped,
            } = result?;
            limited |= stopped;
            for input in candidates {
                offer(&mut layouts, &mut fitted, input);
            }
        }
        if density.is_some() {
            let stop = budget.fraction(0.25);
            let width = target_width();
            let mut stopped = false;
            let alternatives = (|| -> Result<_, Error> {
                let mut alternatives = Vec::new();
                for (i, input) in layouts.iter().enumerate() {
                    let layout = &input.layout;
                    if i == 0 && !fitted.contains(&0) {
                        continue;
                    }
                    // A parity seed has to be joined before it can be refined
                    // by area. Extra seam rows here spend that budget at the
                    // interfaces and can crowd out the larger domains.
                    if independent_parity && goal >= layout.faces.len() as f64 {
                        continue;
                    }
                    let result = if goal < layout.faces.len() as f64 {
                        crate::material_contours::coarsen_interfaces(layout, rim, goal, &stop)
                    } else {
                        crate::material_contours::refine_interfaces(layout, goal, width, &stop)
                    };
                    match result {
                        Ok(Some(g)) => alternatives.push((i, g)),
                        Ok(None) => (),
                        Err(Error::Timeout) => {
                            stopped = true;
                            break;
                        }
                        Err(e) => return Err(e),
                    }
                }
                Ok(alternatives)
            })()?;
            limited |= stopped;
            for (index, g) in alternatives {
                let input = layouts[index].refined(g);
                offer(&mut layouts, &mut fitted, input);
            }
        }
        let RankedJoin {
            fill:
                SlottedLayout {
                    layout: mut g,
                    mut slots,
                },
            limited: stopped,
            source: chosen,
            ..
        } = match rank(&layouts, &fitted, limited) {
            Err(error)
                if error.is_timeout()
                    && let Some(kept) = Kept::best(
                        accepted.into_inner().unwrap(),
                        assembled.into_inner().unwrap(),
                    ) =>
            {
                return Ok(kept);
            }
            result => result?,
        };
        let used_levels = std::mem::take(&mut layouts[chosen].levels);
        if crate::budget::tracing() {
            let mut valences = vec![0usize; g.input.points.len()];
            for f in &g.input.faces {
                for &v in f {
                    valences[v] += 1;
                }
            }
            eprintln!(
                "material joined winner {} faces={} interior irregular={} remaining={:?}",
                chosen,
                g.input.faces.len(),
                valences[rim..].iter().filter(|&&v| v > 0 && v != 4).count(),
                budget.remaining(),
            );
        }
        let verify = |Layout {
                          points,
                          faces,
                          labels,
                      }: &Layout,
                      stop: &Budget| {
            let coords: Vec<_> = points.iter().map(|p| p.map(|x| x as f32)).collect();
            let Some(faces) =
                crate::validation::checked_faces_owned(&coords, faces.clone(), None, stop)?
            else {
                return Ok(None);
            };
            if crate::reflection::generated_maps(
                rim,
                points,
                &faces,
                masks,
                crate::reflection::MIRROR_DISTANCE,
                stop.remaining(),
            )?
            .is_some()
                && crate::band_intersection::valid(&coords, &faces, stop)?
                && exterior.clear(&coords, &faces, stop)?
            {
                return Ok(Some(SlottedLayout {
                    layout: Expanded::mapped(rim, coords, faces),
                    slots: labels.clone(),
                }));
            }
            Ok(None)
        };
        if let Some(DensityRequest {
            scan: Scan::Exact, ..
        }) = density
        {
            let stop = budget.fraction(0.5);
            let refine = || -> Result<Option<SlottedLayout>, Error> {
                let width = target_width();
                let base = crate::material_crossings::Layout {
                    points: g.input.points.iter().map(|p| p.map(f64::from)).collect(),
                    faces: g.input.faces.clone(),
                    labels: slots.clone(),
                };
                if let Some(candidate) =
                    crate::material_contours::split_crossing_rows(&base, width, &stop)?
                    && let Some(result) = verify(&candidate, &stop)?
                {
                    let current = SlottedLayout {
                        layout: g.clone(),
                        slots: slots.clone(),
                    };
                    return self.cheaper(&current, result, options, "material rows split", &stop);
                }
                Ok(None)
            };
            match refine() {
                Ok(Some(fill)) => (g, slots) = (fill.layout, fill.slots),
                Ok(None) => (),
                Err(Error::Timeout) => limited = true,
                Err(e) => return Err(e.into()),
            }
        }
        if odd_border.is_some()
            && let Some(target) = target
            && target + 0.5 < g.input.faces.len() as f64
        {
            let refinement = budget.fraction(0.65);
            let reduce = || -> Result<_, Error> {
                let Some(coarse) = crate::row_source::coarsen_generated_material(
                    self,
                    &g,
                    &slots,
                    target,
                    masks,
                    &options.fit.axes,
                    &refinement,
                )?
                else {
                    return Ok(None);
                };
                let input = &coarse.layout.input;
                if !exterior.clear(&input.points, &input.faces, &refinement)? {
                    return Ok(None);
                }
                let current = SlottedLayout {
                    layout: g.clone(),
                    slots: slots.clone(),
                };
                self.cheaper(
                    &current,
                    coarse,
                    options,
                    "material rows removed",
                    &refinement,
                )
            };
            match reduce() {
                Ok(Some(fill)) => (g, slots) = (fill.layout, fill.slots),
                Ok(None) | Err(Error::Solve { .. } | Error::Timeout) => (),
                Err(error) => return Err(error.into()),
            }
        }
        if odd_border.is_some()
            && let Some(target) = target
            && target > g.input.faces.len() as f64
        {
            let seam = crate::work_queue::Seam::new(
                options.fit.axes.clone(),
                crate::reflection::MIRROR_DISTANCE,
            )?;
            let densified = (|| -> Result<Option<SlottedLayout>, Error> {
                let input = Layout {
                    points: g.input.points.iter().map(|p| p.map(f64::from)).collect(),
                    faces: g.input.faces.clone(),
                    labels: slots.clone(),
                };
                let admit = |Layout { points, faces, .. }: &Layout, stop: &Budget| {
                    let coords: Vec<_> = points.iter().map(|p| p.map(|x| x as f32)).collect();
                    Ok(seam.admits(&coords, faces)
                        && faces
                            .iter()
                            .all(|f| crate::face_checks::valid_indexed(&coords, f))
                        && crate::band_intersection::valid(&coords, faces, stop)?
                        && exterior.clear(&coords, faces, stop)?)
                };
                let refinement = budget.fraction(0.65);
                let Some(Layout {
                    points,
                    faces,
                    labels,
                }) = crate::material_contours::densify_closed_rows(
                    &input,
                    rim,
                    target,
                    masks,
                    &admit,
                    &refinement,
                )?
                else {
                    return Ok(None);
                };
                let changed = SlottedLayout {
                    layout: Expanded::mapped(
                        rim,
                        points.iter().map(|p| p.map(|x| x as f32)).collect(),
                        faces,
                    ),
                    slots: labels,
                };
                let current = SlottedLayout {
                    layout: g.clone(),
                    slots: slots.clone(),
                };
                self.cheaper(
                    &current,
                    changed,
                    options,
                    "material rows added",
                    &refinement,
                )
            })();
            match densified {
                Ok(Some(fill)) => (g, slots) = (fill.layout, fill.slots),
                Ok(None) | Err(Error::Timeout) => (),
                Err(error) => return Err(error.into()),
            }
        }
        Ok(Chosen {
            fill: SlottedLayout { layout: g, slots },
            limited: limited || stopped,
            used: used_levels,
        })
    }
}

/// Whether an inset has more than `most` nested regions with unequal border counts. Such a
/// layout is never ranked, so the audit records why it was dropped.
fn uneven_inset(layout: &Layout, rim: usize, most: usize, budget: &Budget) -> Result<bool, Error> {
    let found = crate::material_flow::mismatches(layout, rim, budget)?;
    if found > most {
        budget.journal.refusal(
            "uneven inset",
            [
                crate::candidate_audit::Part::new("faces", layout.faces.len() as f64),
                crate::candidate_audit::Part::new("mismatches", found as f64),
                crate::candidate_audit::Part::new("unavoidable", most as f64),
            ],
            vec![],
        );
    }
    Ok(found > most)
}

/// Every inset built kept different vertex counts on a nested region's borders.
const UNEVEN_INSET: &str = "No inset fit with the same number of vertices on every material border. Try Adaptive Fill, which can change the count between borders.";

/// The band crate's sector fitter: material fills of a sector guide with surface rows or with
/// inset grids, either one aimed at the Density count when there is one.
pub fn sector_materials(
    guide: &RegionContext,
    rims: Vec<Vec<usize>>,
    slots: Vec<i32>,
    rows: bool,
    density: FaceTarget,
    budget: &Budget,
) -> Result<MaterialBandFill, Fault> {
    let counted = density.reference == Reference::Source;
    fit_band_materials(
        guide,
        rims,
        (0..slots.len()).collect(),
        slots,
        if rows { "ADAPTIVE" } else { "CONCENTRIC_GRID" }.into(),
        // Toward a count, an inset grid starts from its cap and gains or loses rows.
        if counted && !rows {
            Loops::Count(0)
        } else {
            Loops::Automatic
        },
        density,
        1,
        counted,
        false,
        false,
        false,
        Vec::new(),
        Vec::new(),
        &crate::band_build::RimMaps::default(),
        std::sync::Arc::default(),
        budget,
    )
}

#[expect(
    clippy::too_many_arguments,
    reason = "operator material and geometry inputs"
)]
/// `count_rows` fills each Adaptive domain with surface rows aimed at its share of the
/// `density` count rather than at the Surface Fit Target. Otherwise `spacing` is the coarseness
/// every domain is filled at. `inset` is set when the user chose an
/// inset, which must keep one vertex count across nested material borders; the sector fitter
/// uses inset grids for other interiors, which need not.
pub fn fit_band_materials(
    source: &RegionContext,
    rings: Vec<Vec<usize>>,
    faces: Vec<usize>,
    slots: Vec<i32>,
    mode: String,
    loops: Loops,
    density: FaceTarget,
    spacing: usize,
    count_rows: bool,
    allow_tris: bool,
    adaptive_density: bool,
    inset: bool,
    masks: Vec<u8>,
    axes: Vec<usize>,
    mirrors: &crate::band_build::RimMaps,
    maps: crate::source_constraints::Maps,
    budget: &Budget,
) -> Result<MaterialBandFill, Fault> {
    if rings.is_empty()
        || rings
            .iter()
            .any(|r| r.len() < 3 || r.iter().any(|&v| v >= source.mesh.positions.len() / 3))
        || faces.len() != slots.len()
        || faces.is_empty()
        || faces
            .iter()
            .any(|&f| f >= source.mesh.topology.offsets.len() - 1)
        || !faces.windows(2).all(|w| w[0] < w[1])
        || !density.factor.is_finite()
        || density.factor <= 0.
    {
        return Err(Error::Invalid("Invalid material band input").into());
    }
    let rim: Vec<_> = rings.iter().flatten().copied().collect();
    let selected = faces.into_iter().collect();
    let wanted = crate::row_source::target_count(density, source, &selected, budget)?;
    // Domains aimed at a count each take their share of the whole one.
    let density = if count_rows {
        FaceTarget::source(wanted / selected.len() as f64)
    } else {
        density
    };
    let region = MaterialRegion {
        source,
        ring: &rim,
        faces: &selected,
    };
    let options = Options {
        fit: recovery_disk::Options {
            mode,
            loops,
            coarseness: Coarseness::Level(Level::Spacing(spacing)),
            axes,
            layers: 0,
            move_boundary: false,
            tangent: true,
            density: count_rows.then_some(DensityRequest {
                factor: density.factor,
                scan: Scan::Exact,
            }),
            border_offset: 0,
            walk: None,
            trial_factor: density.factor,
            reference: density.reference,
            inset: adaptive_density,
            allow_tris,
            inset_grid_fallback: false,
        },
    };
    let target = wanted / spacing as f64;
    // Only Density asks for a face count. Otherwise it only sizes the seams.
    let requested = count_rows.then_some(target);
    let outside = crate::flow::OutsideContext::new(crate::material_source::outside_rings(
        source,
        &rim,
        &rings.iter().map(Vec::as_slice).collect::<Vec<_>>(),
        &selected.iter().copied().collect::<Vec<_>>(),
        budget,
    )?);
    let baseline = std::sync::OnceLock::new();
    let exterior = crate::region_context::untangle::LayoutBoundary {
        source,
        rim: &rim,
        replaced: &selected,
        baseline: &baseline,
    };
    /// An admitted band layout and its order: the lower order wins.
    struct BandWinner {
        order: crate::material_layout::JoinOrder,
        cost: crate::fill_score::LevelCost,
        fill: SlottedLayout,
    }
    /// One prepared row count and the layout it admitted, if any.
    struct BandTrial {
        parts: Prepared,
        admitted: Result<Option<BandWinner>, Fault>,
    }
    let mut winner: Option<BandWinner> = None;
    let mut region_failure = None;
    let mut admission_failure = None;
    let mut missing_rim: Option<DomainRefusal> = None;
    let mut limited = false;
    // The nominal rows compete with the one- and two-row bands. A loop count uses only the
    // nominal rows, and so does a band where no domain can follow the other counts.
    let mut counts = vec![None];
    if loops == Loops::Automatic {
        for count in [1, 2] {
            if region.follows_rows(&slots, count, options.fit.mode == "CONCENTRIC", budget)? {
                counts.push(Some(count));
            }
        }
    }
    let prepare = |count, stop: &Budget| -> Result<BandTrial, Fault> {
        let mut parts = region.prepare_materials(
            slots.clone(),
            masks.clone(),
            &maps,
            None,
            &options,
            stop,
            false,
            count,
            false,
        )?;
        let mut admit = || -> Result<Option<BandWinner>, Fault> {
            let mut candidates = Vec::new();
            let mut origins = Vec::new();
            let mut parents = Vec::new();
            let mut inputs = parts.take_inputs(true);
            let original = inputs.remove(0).layout;
            let plans = if inset || count.is_none() {
                let width = crate::material_contours::target_width(&original, target);
                crate::material_flow::plans(&original, rim.len(), width, false, stop)?
            } else {
                vec![]
            };
            // An inset carries every ring's vertices across the material borders it crosses.
            let mismatches =
                (inset && !plans.is_empty()).then(|| crate::material_flow::unavoidable(&plans));
            if count.is_none() {
                let jobs: Vec<crate::budget::Job<'_, Produced>> = plans
                    .into_iter()
                    .map(|plan| {
                        let patch = source;
                        let source = &original;
                        let options = &options;
                        let masks = &masks;
                        let n = rim.len();
                        Box::new(move |budget: &Budget| {
                            resample::resampled_domains(
                                patch, n, source, options, masks, plan, budget,
                            )
                        }) as crate::budget::Job<'_, _>
                    })
                    .collect();
                for result in crate::budget::together(stop, jobs, |r| {
                    r.as_ref().is_ok_and(|joined| !joined.inputs.is_empty())
                }) {
                    match result {
                        Ok(joined) => {
                            parts.limited |= joined.limited;
                            inputs.extend(joined.inputs);
                        }
                        Err(e) if e.is_solve() => (),
                        Err(e) if e.is_timeout() => parts.limited = true,
                        Err(e) => return Err(e),
                    }
                }
            }
            let mut uneven = false;
            for input in inputs {
                if let Some(most) = mismatches
                    && uneven_inset(&input.layout, rim.len(), most, stop)?
                {
                    uneven = true;
                    continue;
                }
                if !candidates.contains(&input.layout) {
                    candidates.push(input.layout);
                    parents.push(input.parents);
                    origins.push(input.origins);
                }
            }
            if candidates.is_empty() {
                return if uneven && count.is_none() && !parts.limited {
                    Err(Fault::solve(UNEVEN_INSET))
                } else {
                    Ok(None)
                };
            }
            let mut labels: Vec<_> = candidates.iter().map(|g| g.labels.clone()).collect();
            let crate::material_layout::Admitted {
                index,
                geometry: crate::flow::Geometry { points, faces },
                limited: stopped,
                order,
                cost,
                link,
            } = crate::material_layout::admitted_layout(
                rim.len(),
                candidates,
                parents,
                &outside,
                stop.remaining(),
                masks.clone(),
                Some(mirrors),
                crate::reflection::MIRROR_DISTANCE,
                requested,
                spacing,
                (0..labels.len()).collect(),
                exterior,
                None,
            )?;
            parts.limited |= stopped;
            let mut layout = Expanded::mapped(
                rim.len(),
                points.into_iter().map(|p| p.map(|x| x as f32)).collect(),
                faces,
            );
            layout.candidate = Some(link);
            layout.origins = std::mem::take(&mut origins[index]);
            Ok(Some(BandWinner {
                order,
                cost,
                fill: SlottedLayout {
                    layout,
                    slots: std::mem::take(&mut labels[index]),
                },
            }))
        };
        let admitted = admit();
        Ok(BandTrial { parts, admitted })
    };
    let jobs: Vec<crate::budget::Job<'_, Result<BandTrial, Fault>>> = counts
        .iter()
        .map(|&count| {
            let prepare = &prepare;
            Box::new(move |stop: &Budget| prepare(count, stop)) as crate::budget::Job<'_, _>
        })
        .collect();
    // Finishing refuses a fold its repair cannot clear, so a folded band keeps the others going.
    let publishable = |result: &Result<BandTrial, Fault>| {
        matches!(
            result,
            Ok(BandTrial {
                admitted: Ok(Some(band)),
                ..
            }) if !band.order.folded
        )
    };
    for result in crate::budget::compete(budget, jobs, publishable) {
        let BandTrial { parts, admitted } = match result {
            Ok(value) => value,
            Err(error) if error.is_timeout() => {
                limited = true;
                continue;
            }
            Err(error) => return Err(error),
        };
        region_failure = region_failure.or(parts.region_failure);
        missing_rim = missing_rim.or(parts.missing_rim);
        limited |= parts.limited;
        match admitted {
            Ok(Some(candidate))
                if winner
                    .as_ref()
                    .is_none_or(|old| candidate.order < old.order) =>
            {
                winner = Some(candidate);
            }
            Ok(_) => (),
            Err(error) if error.is_timeout() => {
                limited = true;
            }
            Err(error) if error.is_solve() || error.is_reflection() => {
                admission_failure.get_or_insert(error);
            }
            Err(error) => return Err(error),
        }
        if crate::budget::first_found() && winner.as_ref().is_some_and(|band| !band.order.folded) {
            break;
        }
    }
    if let Some(BandWinner { fill, cost, .. }) = winner {
        return Ok(MaterialBandFill {
            fill,
            limited,
            cost,
        });
    }
    if let Some(error) = admission_failure
        && !limited
    {
        return Err(error);
    }
    if let Some(domain) = missing_rim {
        return Err(domain.error(
            "Topopatch could not trace closed borders for this region.",
            None,
        ));
    }
    if limited {
        let mut error = Fault::from(Error::Timeout);
        if let Some(refusal) = region_failure {
            let mut detail = refusal.message;
            if let Some(evidence) = refusal.diagnostic {
                detail.push('\n');
                detail.push_str(&evidence);
            }
            error.details().diagnostic = Some(detail);
        }
        return Err(error);
    }
    if let Some(refusal) = region_failure {
        return Err(refusal.fault());
    }
    Err(Fault::solve(
        "None of the tested layouts joined the material regions into a fill that kept their shared borders.",
    ))
}

pub fn offer(layouts: &mut Vec<JoinedInput>, fitted: &mut Vec<usize>, mut input: JoinedInput) {
    let index = if let Some(i) = layouts.iter().position(|g| g.layout == input.layout) {
        // An independently generated match must carry its own attribution even
        // when it occupies the source slot. Keep all equivalent score links.
        if fitted.contains(&i) {
            layouts[i].parents.append(&mut input.parents);
        } else {
            input.parents.append(&mut layouts[i].parents);
            layouts[i] = input;
        }
        i
    } else {
        layouts.push(input);
        layouts.len() - 1
    };
    if !fitted.contains(&index) {
        fitted.push(index);
    }
}
