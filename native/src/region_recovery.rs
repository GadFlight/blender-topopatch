// SPDX-License-Identifier: CC0-1.0
//! Recovery owns candidate resolution and the common source neighborhood throughout the search.
use super::{Problem, RegionContext, boundary, images, report};
use crate::{
    border_recovery::{self, BorderRecoveries},
    budget::Budget,
    errors::Error,
};
use pyo3::prelude::*;
use std::collections::{BTreeSet, HashMap};
#[path = "region_disk.rs"]
pub(crate) mod disk;

type Candidate = (Vec<usize>, Vec<usize>, usize, usize, Vec<images::Image>);
type CandidateRefusal = (&'static str, &'static str, Py<PyAny>, Option<(f64, f64)>);
type PreparationRefusal = (&'static str, &'static str, Problem);

fn border_kind(added: usize, preserved: usize, adapted: bool) -> &'static str {
    if adapted {
        "adapted"
    } else if added > 0 {
        "expanded"
    } else if preserved > 0 {
        "cleansed"
    } else {
        "selected"
    }
}
type PreparedDisk = (Rim, crate::disk_input::DiskInput, bool, bool, usize, usize);
/// A border waiting for its trial, with its options, whether it is the adapted selected
/// border and whether it stands for the selected border.
type Queued = (Candidate, crate::disk_input::recovery::Options, bool, bool);
type DensityStats = ((f64, f64), (f64, f64), usize, usize, usize);
/// Why a fill missed the Density request, the density it reached against the request,
/// and whether this is the selected border's refusal.
type DensityRefusal = (Py<PyAny>, Option<(f64, f64)>, bool);
/// A fill, its phase after its vertices moved, and its Density statistics and quality.
type Measured = (
    crate::disk_input::recovery::Finished,
    Option<RegionContext>,
    Result<(Option<DensityStats>, crate::result_quality::Quality), DensityRefusal>,
);
/// A border's fill with what the search reports about its border.
struct Fitted {
    measured: Result<PyResult<Measured>, crate::disk_input::recovery::FitFailure>,
    rim: Rim,
    /// Faces added and preserved, vertices included and repaired, and whether the
    /// goal fell back to Flat and the source was folded.
    counts: (usize, usize, usize, usize, bool, bool),
    border: &'static str,
    unchanged: bool,
    materials: Option<Materials>,
    tried: Vec<(crate::disk_input::recovery::Family, Option<usize>)>,
}
/// One border's trial: a disk that could not be prepared, named by its border kind and
/// whether it stands for the selected border, or its fitted and measured fill.
enum Trial {
    Unprepared(&'static str, bool, Problem),
    Fitted(Box<Fitted>),
}
impl Trial {
    /// Whether the fill would win a search that has no winner yet.
    fn usable(&self) -> bool {
        matches!(self, Trial::Fitted(fit)
            if matches!(&fit.measured, Ok(Ok((_, _, Ok((_, quality))))) if quality.cost().is_finite()))
    }
}
type Rim = (
    Option<(
        super::Prepared,
        crate::source_constraints::SourceConstraints,
    )>,
    crate::region_conform::RimPhase,
);
type Winner = (
    Rim,
    crate::mesh_input::Composition,
    Vec<(usize, crate::Point)>,
    Vec<crate::disk_input::recovery::Record>,
    (usize, usize, usize, usize, bool, bool),
    (
        usize,
        usize,
        f32,
        bool,
        Option<usize>,
        bool,
        bool,
        bool,
        bool,
        Option<usize>,
        Option<(f64, f64)>,
        bool,
    ),
    Option<((f64, f64), (f64, f64), usize, usize, usize)>,
);
/// The winner, whether the search was time-limited, the trials assessed, the selected
/// border's refusal, each family tried with the face count of the ones that fitted, a
/// mixed-material fill's slots and coarseness, and the candidates refused.
type Solved = (
    Option<Winner>,
    bool,
    usize,
    Option<Py<PyAny>>,
    Vec<(&'static str, Option<usize>)>,
    Option<Materials>,
    Vec<CandidateRefusal>,
);
/// Face slots and the coarseness used by a mixed-material fill.
type Materials = (Vec<i32>, crate::disk_input::MaterialUse);
pub(crate) struct RecoverySearch {
    context: RegionContext,
    slots: Option<Vec<i32>>,
    faces: BTreeSet<usize>,
    constraints: crate::source_constraints::SourceConstraints,
    original: BTreeSet<usize>,
    common: BTreeSet<usize>,
    variants: BorderRecoveries,
    odd: bool,
    self_masks: Vec<u8>,
    fixed_hidden_image: Option<images::Image>,
    /// The selected border's images when the fill keeps material borders.
    images: Vec<images::Image>,
    face_images: HashMap<(usize, u8), Option<usize>>,
    tried_deltas: BTreeSet<(bool, Vec<usize>)>,
    budget: Budget,
    incumbent: Option<Rank>,
    /// Why the selected border could not be prepared, when it could not.
    unprepared: Option<Problem>,
    /// The selected border is a fill of its own, tried first with the whole deadline.
    selected_first: bool,
    /// Border changes may be searched; otherwise only the selected border is tried.
    changes: bool,
    walk: Option<crate::disk_input::recovery::Walk>,
    /// Cost, clean exits, flows considered, poles and worst cell of the winner's created
    /// faces.
    pub(crate) created: Option<(f64, usize, usize, usize, f64)>,
    /// The selected border, which an odd rim's adaptation starts from.
    ring: Vec<usize>,
    /// An odd selected rim may take in one adjacent face to become even.
    adapt: bool,
    /// The selected border was offered and its adaptation has not been tried.
    adapt_due: bool,
    /// Why the odd selected rim could not be adapted, when it could not.
    unadapted: Option<Problem>,
}
impl RecoverySearch {
    fn take_owned(&mut self) -> Result<Option<Candidate>, Problem> {
        while let Some((adding, delta)) =
            self.variants.next_with_pairs(&self.context.mesh.topology)?
        {
            self.budget.check()?;
            let Some(delta) =
                self.variants
                    .mirrored_delta(adding, delta, &self.self_masks, |face, mask| {
                        *self.face_images.entry((face, mask)).or_insert_with(|| {
                            let vertices = self
                                .context
                                .corners(face)
                                .iter()
                                .map(|&v| {
                                    let mut row = v as usize;
                                    for (axis, map) in self.constraints.maps.iter() {
                                        if mask & (1 << axis) != 0 {
                                            row = usize::try_from(map[row]).ok()?;
                                        }
                                    }
                                    Some(row)
                                })
                                .collect::<Option<Vec<_>>>()?;
                            images::matching_face(&self.context, &vertices)
                        })
                    })
            else {
                continue;
            };
            if !self.self_masks.is_empty() && !self.tried_deltas.insert((adding, delta.clone())) {
                continue;
            }
            // The selected border is offered with an odd rim too: Tris can fill it, and
            // otherwise its refusal is the one to report.
            let selected = delta.is_empty();
            // Each internal edge contributes two corners to a manifold disk.
            if !selected
                && delta.iter().fold(self.odd, |odd, &f| {
                    odd ^ !self.context.corners(f).len().is_multiple_of(2)
                })
            {
                continue;
            }
            let mut faces = self.faces.clone();
            if adding {
                faces.extend(delta)
            } else {
                for f in delta {
                    faces.remove(&f);
                }
            }
            // The selected border was resolved with the request, holes included.
            let ring = if selected && !self.ring.is_empty() {
                self.ring.clone()
            } else {
                match boundary::resolve(
                    &self.context,
                    &mut faces,
                    false,
                    false,
                    false,
                    None,
                    &self.budget,
                ) {
                    Ok(r) => r,
                    Err(Problem::Calculation(e)) => return Err(e.into()),
                    Err(_) => continue,
                }
            };
            let images = if let Some(image) = &self.fixed_hidden_image {
                if !selected {
                    continue;
                }
                vec![image.clone()]
            } else {
                let regions = vec![(ring.clone(), faces.iter().copied().collect())];
                match images::replacement(
                    &self.context,
                    regions,
                    &self.constraints.maps,
                    &self.budget,
                ) {
                    Ok(i) => i,
                    Err(Problem::Calculation(e)) => return Err(e.into()),
                    Err(_) => continue,
                }
            };
            if ring.len() % 2 != 0 && !selected {
                continue;
            }
            let replaced: BTreeSet<_> = images
                .iter()
                .flat_map(|(_, f, _, _)| f.iter().copied())
                .collect();
            let added = replaced.difference(&self.original).count();
            if self
                .original
                .difference(&replaced)
                .any(|&f| self.context.corners(f).len() > 4)
            {
                continue;
            }
            let preserved = self.original.difference(&replaced).count();
            // A changed border is generated as a single material domain. The selected
            // border may hold several: the material contest fills it.
            if (added != 0 || preserved != 0)
                && self.slots.as_ref().is_some_and(|slots| {
                    images.iter().any(|(_, faces, _, _)| {
                        faces
                            .windows(2)
                            .any(|pair| slots[pair[0]] != slots[pair[1]])
                    })
                })
            {
                continue;
            }
            return Ok(Some((
                ring,
                faces.into_iter().collect(),
                added,
                preserved,
                images,
            )));
        }
        Ok(None)
    }
    /// The next border to try, whether it is the adapted selected border, and whether it
    /// stands for the selected border. `options` receives its Density target.
    fn next_candidate(
        &mut self,
        options: &mut crate::disk_input::recovery::Options,
        rejected: &mut Vec<PreparationRefusal>,
    ) -> Result<Option<(Candidate, bool, bool)>, Problem> {
        loop {
            // Adaptation follows the selected border and precedes every border change.
            let adapted = std::mem::take(&mut self.adapt_due);
            let candidate = if adapted {
                match self.adapted_border() {
                    Ok(candidate) => candidate,
                    Err(e) if e.is_solve() => {
                        rejected.push(("adapted", "adapting the border", e.clone()));
                        self.unadapted = Some(e);
                        continue;
                    }
                    Err(e) => return Err(e),
                }
            } else {
                let Some(candidate) = self.take_owned()? else {
                    break;
                };
                candidate
            };
            let (_, faces, added, preserved, images) = &candidate;
            if let Some((factor, scan)) = options.density {
                let target = crate::density_inset::target_count(self.original.len(), factor, scan);
                let offset = *preserved as isize - *added as isize;
                options.density_footprint = Some((self.original.len(), offset));
                let copies = images
                    .iter()
                    .map(|im| im.1.as_slice())
                    .collect::<BTreeSet<_>>()
                    .len();
                options.walk = self.walk.map(|walk| {
                    let local = |factor: f64| {
                        (factor * self.original.len() as f64 - offset as f64)
                            / (faces.len() * copies) as f64
                    };
                    crate::disk_input::recovery::Walk {
                        origin: local(walk.origin),
                        bounds: walk.bounds.map(local),
                        ..walk
                    }
                });
                options.trial_factor =
                    ((target - offset as f64) / (faces.len() * copies) as f64).max(1e-12);
            }
            let unchanged = faces.iter().copied().eq(self.faces.iter().copied());
            // Without border changes only the selected border is a candidate, also
            // when it cannot be prepared.
            if !self.changes && !unchanged && !adapted {
                return Ok(None);
            }
            self.adapt_due = unchanged && self.adapt && self.ring.len() % 2 == 1;
            return Ok(Some((candidate, adapted, unchanged || adapted)));
        }
        Ok(None)
    }
    /// Conform a border's rim and prepare its disk. This reads the search only, so the
    /// borders of one batch are prepared together.
    fn prepare_disk(
        &self,
        candidate: &Candidate,
        options: &crate::disk_input::recovery::Options,
        budget: &Budget,
    ) -> Result<PreparedDisk, Problem> {
        let goal = options.goal.as_str();
        let density = options.density.is_some();
        let direct_quad = !density
            && options.guide.is_none()
            && matches!(options.mode.as_str(), "GRID" | "ADAPTIVE");
        let (rim, faces, _, _, images) = candidate;
        let members: BTreeSet<_> = rim.iter().copied().collect();
        let masks: Vec<_> = images
            .iter()
            .filter_map(|(ring, _, mask, _)| {
                (*mask != 0 && ring.iter().all(|v| members.contains(v))).then_some(*mask)
            })
            .collect();
        if goal == "ORIGINAL"
            && let Some(reason) = crate::disk_input::recovery::odd_refusal(rim.len(), goal, options)
        {
            return Err(Problem::message(&reason));
        }
        let conformed = self.constraints.conform_owned(
            images
                .iter()
                .map(|(r, f, m, _)| (r.clone(), f.clone(), *m))
                .collect(),
            rim.clone(),
            masks.clone(),
            budget,
        )?;
        let context = conformed
            .0
            .as_ref()
            .map_or(&self.context, |((ctx, ..), _)| ctx);
        // A face incident to a fixed edge inherits both of its ends.
        if !options.axes.is_empty()
            && rim.iter().zip(rim.iter().cycle().skip(1)).any(|(&a, &b)| {
                let (a, b) = (context.point(a), context.point(b));
                options.axes.iter().any(|&k| {
                    f64::from(a[k].min(b[k])) < -crate::reflection::MIRROR_DISTANCE
                        && f64::from(a[k].max(b[k])) > crate::reflection::MIRROR_DISTANCE
                })
            })
        {
            return Err(Error::Solve(
                "A fixed rim edge crosses the mirror plane.",
                crate::errors::reason::SEAM_CROSSING,
            )
            .into());
        }
        let (missing, zero_area, included, repaired) = crate::region_conform::goal_facts(
            context,
            &[(rim.clone(), faces.iter().copied().collect())],
            goal == "ORIGINAL"
                && options.flat_fallback
                && !matches!(options.mode.as_str(), "CONCENTRIC" | "CONCENTRIC_GRID"),
            budget,
        )?;
        if missing && density {
            return Err(Problem::message(
                "This density mode needs source faces in a disk patch without holes.",
            ));
        }
        if missing && goal == "ORIGINAL" && !options.flat_fallback {
            return Err(Problem::message(
                "Original Surface is unavailable inside the holes. Choose Flat or Dome to rebuild this patch.",
            ));
        }
        let folded =
            goal == "ORIGINAL" && !missing && options.flat_fallback && !zero_area.is_empty();
        let flat = goal == "ORIGINAL" && (missing || folded);
        // Adaptive disks with source faces build rows inside the family
        // comparison. An opening or mapped guide has no row prefit.
        let contested = contested(options, flat, faces.is_empty());
        // The material contest fits each domain; the parent disk gets no fit.
        let mixed = self.slots.as_ref().is_some_and(|slots| {
            faces
                .windows(2)
                .any(|pair| slots[pair[0]] != slots[pair[1]])
        });
        let disk = crate::disk_input::prepare_owned(
            context,
            rim.clone(),
            faces.iter().copied().collect(),
            Vec::new(),
            masks,
            if flat { "FLAT" } else { goal },
            direct_quad && !flat && goal == "ORIGINAL" && rim.len() == 4 && !faces.is_empty(),
            // A changed border takes in faces outside the selection. They are
            // planned as part of the region, as the selected ones are.
            Some(faces.iter().copied().collect()),
            budget.remaining(),
            true,
            &options.axes,
            None,
            mixed,
            (goal == "ORIGINAL"
                && !flat
                && !contested
                && !mixed
                && options.guide.is_none()
                && matches!(
                    options.mode.as_str(),
                    "CONCENTRIC" | "CONCENTRIC_GRID" | "GRID"
                ))
            .then_some((
                options.mode != "CONCENTRIC",
                if options.mode == "GRID" {
                    Some(0)
                } else {
                    options.loops
                },
                options.relax,
                options.allow_tris,
            )),
            // Rows, the working plane and its normal belong to the families.
            contested,
        )?;
        Ok((conformed, disk, flat, folded, included, repaired))
    }
    /// The selected border after one adjacent face made its odd rim even.
    fn adapted_border(&self) -> Result<Candidate, Problem> {
        let (ring, faces) = self.constraints.adapt(
            self.ring.clone(),
            self.faces.clone(),
            &self.self_masks,
            &self.budget,
        )?;
        let regions = vec![(ring.clone(), faces.iter().copied().collect())];
        let images =
            images::replacement(&self.context, regions, &self.constraints.maps, &self.budget)?;
        let replaced: BTreeSet<_> = images
            .iter()
            .flat_map(|(_, f, _, _)| f.iter().copied())
            .collect();
        Ok((
            ring,
            faces.into_iter().collect(),
            replaced.difference(&self.original).count(),
            self.original.difference(&replaced).count(),
            images,
        ))
    }
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn new(
        ctx: &RegionContext,
        faces: BTreeSet<usize>,
        regions: Vec<(Vec<usize>, Vec<usize>)>,
        maps: crate::source_constraints::Maps,
        budget: Budget,
        original: bool,
        slots: Option<Vec<i32>>,
        fixed_hidden_join: bool,
    ) -> Result<Self, Problem> {
        if faces.iter().any(|&f| f >= ctx.flags.hidden_faces.len()) {
            return Err(Error::Invalid("Invalid recovery source region").into());
        }
        budget.check()?;
        images::validate(ctx, &maps, &budget)?;
        let ring = regions
            .iter()
            .find(|(_, rows)| rows.iter().copied().collect::<BTreeSet<_>>() == faces)
            .map_or(Vec::new(), |(ring, _)| ring.clone());
        let resolved = if fixed_hidden_join {
            if !maps.is_empty() || regions.len() != 1 || ring.len() < 3 {
                return Err(Error::Invalid("Invalid fixed hidden join request").into());
            }
            let mut members = faces.clone();
            let verified =
                super::boundary::resolve(ctx, &mut members, true, false, true, None, &budget)?;
            let rim: BTreeSet<_> = ring.iter().copied().collect();
            if !verified.iter().copied().eq(ring.iter().copied())
                && verified.iter().copied().collect::<BTreeSet<_>>() != rim
            {
                return Err(
                    Error::Invalid("Fixed hidden join does not follow the patch border").into(),
                );
            }
            let facts = ctx.facts(&faces, &budget)?;
            ctx.require_visible(
                facts.vertices.into_iter().filter(|v| !rim.contains(v)),
                &budget,
            )?;
            vec![(ring.clone(), faces.iter().copied().collect(), 0, true)]
        } else {
            images::replacement(ctx, regions, &maps, &budget)?
        };
        let original_faces: BTreeSet<_> = resolved
            .iter()
            .flat_map(|(_, f, _, _)| f.iter().copied())
            .collect();
        let odd = faces
            .iter()
            .filter(|&&f| !ctx.corners(f).len().is_multiple_of(2))
            .count()
            % 2
            == 1;
        let self_masks = resolved
            .iter()
            .filter_map(|(_, rows, mask, _)| {
                (*mask != 0 && rows.iter().copied().eq(faces.iter().copied())).then_some(*mask)
            })
            .collect();
        let mut common = original_faces.clone();
        let fixed_hidden_image = fixed_hidden_join.then(|| resolved[0].clone());
        let images = if slots.is_some() {
            resolved.clone()
        } else {
            Vec::new()
        };
        let mut footprints = BTreeSet::new();
        for (_, faces, _, _) in resolved {
            if !footprints.insert(faces.clone()) {
                continue;
            }
            common.extend(
                border_recovery::variants(
                    &ctx.mesh.topology,
                    &faces,
                    &ctx.flags.hidden_faces,
                    &budget,
                )?[0]
                    .iter(),
            );
        }
        let variants = BorderRecoveries::new(
            &ctx.mesh.topology,
            faces.iter().copied().collect(),
            &ctx.flags.hidden_faces,
            budget.remaining(),
            true,
            original,
        )?;
        Ok(Self {
            context: ctx.shared(),
            slots,
            faces,
            constraints: crate::source_constraints::SourceConstraints::from_owned(
                ctx, maps, &budget,
            )?,
            original: original_faces,
            common,
            variants,
            odd,
            ring,
            adapt: false,
            adapt_due: false,
            unadapted: None,
            self_masks,
            fixed_hidden_image,
            images,
            face_images: HashMap::new(),
            tried_deltas: BTreeSet::new(),
            budget,
            incumbent: None,
            unprepared: None,
            selected_first: false,
            changes: true,
            walk: None,
            created: None,
        })
    }
}

use crate::fill_score::Rank;

/// Whether `faces` use more than one material slot.
fn mixed_faces(slots: &[i32], mut faces: impl Iterator<Item = usize>) -> bool {
    faces
        .next()
        .is_some_and(|first| faces.any(|f| slots[f] != slots[first]))
}

/// Refuse reflected images whose materials cannot match (`material_source::check_images`).
fn check_materials(
    ctx: &RegionContext,
    images: &[images::Image],
    slots: &[i32],
    maps: &[(usize, Vec<i32>)],
    budget: &Budget,
) -> Result<(), Problem> {
    let faces: Vec<_> = images
        .iter()
        .map(|(_, faces, mask, _)| (faces.as_slice(), *mask))
        .collect();
    crate::material_source::check_images(ctx, &faces, slots, maps, budget).map(drop)
}

/// Whether a disk compares its layout families instead of running a single fit.
fn contested(options: &crate::disk_input::recovery::Options, flat: bool, empty: bool) -> bool {
    !flat
        && !empty
        && options.goal == "ORIGINAL"
        && options.guide.is_none()
        && matches!(options.mode.as_str(), "ADAPTIVE" | "GRID")
}

/// Measure a finished trial over the neighborhood every trial of this search shares.
fn trial_quality(
    source: &RegionContext,
    common: &BTreeSet<usize>,
    context: &RegionContext,
    seconds: Option<f64>,
) -> Result<crate::result_quality::Quality, Problem> {
    let origin = context.origin.as_ref().ok_or(Error::Invalid(
        "Recovery trial has no source correspondence",
    ))?;
    if !std::sync::Arc::ptr_eq(&origin.source, &source.mesh.topology)
        || origin.faces.len() != source.flags.hidden_faces.len()
    {
        return Err(Error::Invalid("Recovery trial belongs to another source").into());
    }
    let mut scored: BTreeSet<_> = common
        .iter()
        .filter_map(|&f| (origin.faces[f] >= 0).then_some(origin.faces[f] as usize))
        .collect();
    scored.extend(origin.created.iter().flatten().map(|&f| f as usize));
    super::quality::measure(context, scored.into_iter().collect(), seconds)
}

fn density_rank(density: Option<(f64, usize)>) -> Result<Option<(f64, usize)>, Error> {
    if density.is_some_and(|(target, count)| !target.is_finite() || target <= 0. || count == 0) {
        return Err(Error::Invalid("Invalid border recovery density target"));
    }
    Ok(density)
}

fn accept(incumbent: &mut Option<Rank>, candidate: Rank) -> bool {
    if candidate.cost.is_finite()
        && incumbent.as_ref().is_none_or(|old| {
            candidate.excess < old.excess
                || candidate.excess == old.excess
                    && candidate.cost < old.cost - 1e-5 * old.cost.abs().max(1.)
        })
    {
        *incumbent = Some(candidate);
        true
    } else {
        false
    }
}

impl RecoverySearch {
    /// Run the whole border search and return its finished winner (`disk::fill`).
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn solve(
        &mut self,
        py: Python<'_>,
        mode: String,
        loops: Option<usize>,
        goal: String,
        flat_fallback: bool,
        partial: bool,
        relax: bool,
        spacing: usize,
        automatic: bool,
        guided: bool,
        axes: Vec<usize>,
        layers: usize,
        move_boundary: bool,
        tangent: Option<bool>,
        density: Option<(f64, i32)>,
        guide: Option<crate::surface_projector::SurfaceProjector>,
        selected_first: bool,
        changes: bool,
        relax_winner: bool,
        allow_tris: bool,
        alt_density: bool,
        adapt: bool,
        density_area: Option<f64>,
    ) -> PyResult<Solved> {
        if axes.iter().any(|&axis| axis >= 3) {
            return Err(Error::Invalid("Invalid mirror seam axis").into());
        }
        if density_area.is_some_and(|area| !area.is_finite() || area <= 0.) {
            return Err(Error::Invalid("Invalid density reference area").into());
        }
        // The family ranking divides by the Density target: a zero or nonfinite factor
        // would make every comparison false and leave the first arrival as the winner.
        if density.is_some_and(|(factor, scan)| {
            !factor.is_finite() || factor <= 0. || !(-1..=1).contains(&scan)
        }) {
            return Err(Error::Invalid("Invalid density request").into());
        }
        // Reflected images must carry matching materials before any border is searched; a
        // Density walk checks once for all of its targets (`browse`). A fixed odd rim at an
        // Alt Density target is refused by its own preparation instead.
        if self.walk.is_none()
            && let Some(slots) = &self.slots
        {
            let mixed = mixed_faces(slots, self.faces.iter().copied());
            let odd = self
                .images
                .first()
                .is_some_and(|image| image.0.len() % 2 == 1);
            if !(odd && alt_density && (mixed || !adapt)) {
                report(
                    py,
                    py.detach(|| {
                        check_materials(
                            &self.context,
                            &self.images,
                            slots,
                            &self.constraints.maps,
                            &self.budget,
                        )
                    }),
                )?;
            }
        }
        let mut options = crate::disk_input::recovery::Options {
            mode,
            loops,
            goal,
            flat_fallback,
            partial,
            relax,
            spacing,
            automatic,
            guided,
            axes,
            layers,
            move_boundary,
            tangent,
            density,
            density_footprint: None,
            walk: None,
            trial_factor: 1.,
            relax_winner,
            inset: !alt_density,
            allow_tris,
            inset_grid_fallback: true,
            guide,
        };
        let mut winner = None;
        let mut limited = false;
        let mut assessed = 0;
        let mut refinement_seconds = 1.;
        // The refusal of the selected border, reported when no border produced a fill.
        let mut refusal = None;
        let mut rejected: Vec<CandidateRefusal> = Vec::new();
        let mut preparation_refusals: Vec<PreparationRefusal> = Vec::new();
        let mut trials = 0;
        // Every family each disk tried, with the face count of the ones that fitted.
        let mut tried = Vec::new();
        self.variants.short_rims = true;
        self.selected_first = selected_first;
        self.changes = changes;
        // Adaptation makes an odd rim even by taking in a face, for the quad interiors
        // that need an even rim. A Density request counts the face it takes in, as it
        // does for any border change.
        self.adapt = adapt
            && matches!(
                options.mode.as_str(),
                "ADAPTIVE" | "GRID" | "CONCENTRIC_GRID"
            )
            && !self.slots.as_ref().is_some_and(|slots| {
                let mut used = self.faces.iter().map(|&face| slots[face]);
                used.next()
                    .is_some_and(|first| used.any(|slot| slot != first))
            });
        let (window, first) = crate::budget::current_refinement();
        let exhaustive = window.is_none() && !first;
        let mut fit_error = f64::INFINITY;
        let mut pending = std::collections::VecDeque::new();
        let mut queue_done = false;
        loop {
            // The fills a usable one ended are not candidates.
            if winner.is_some() && (first || !changes) {
                pending.clear();
            }
            if pending.is_empty() {
                let adapting = self.adapt_due && winner.is_none();
                if queue_done || trials > 0 && !adapting && (!changes || first && winner.is_some())
                {
                    break;
                }
                if winner.is_some()
                    && !exhaustive
                    && fit_error == 0.
                    && assessed > 1
                    && crate::budget::refinement_left(refinement_seconds) == Some(0.)
                {
                    limited = true;
                    break;
                }
                // The selected border, its adaptation and the permitted border changes
                // are prepared and fitted together, each with the whole deadline.
                let mut batch = Vec::new();
                for _ in 0..rayon::current_num_threads() {
                    // Without border changes, the selected border and its adaptation are
                    // the whole queue: asking for more would enumerate every changed
                    // border only to discard it.
                    if trials > 0 && !changes && !self.adapt_due {
                        break;
                    }
                    let (candidate, adapted, selected) = match py
                        .detach(|| self.next_candidate(&mut options, &mut preparation_refusals))
                    {
                        Ok(Some(trial)) => trial,
                        Ok(None) => {
                            queue_done = true;
                            break;
                        }
                        Err(Problem::Calculation(Error::Timeout)) => {
                            limited = true;
                            queue_done = true;
                            break;
                        }
                        Err(error) => return report(py, Err(error)),
                    };
                    trials += 1;
                    batch.push((candidate, options.clone(), adapted, selected));
                }
                if batch.is_empty() {
                    break;
                }
                let (source, common, slots, maps) = (
                    &self.context,
                    &self.common,
                    &self.slots,
                    &self.constraints.maps,
                );
                let retry_density = self.walk.is_none();
                let (search, original) = (&*self, self.original.len());
                let run = |(candidate, options, adapted, selected): Queued,
                           trial_budget: &Budget| {
                    Python::attach(|py| {
                        let prepared =
                            py.detach(|| search.prepare_disk(&candidate, &options, trial_budget));
                        let (ring, faces, added, preserved, images) = candidate;
                        let border = border_kind(added, preserved, adapted);
                        let (rim, disk, flat, folded, included, repaired) = match prepared {
                            Ok(prepared) => prepared,
                            Err(problem) => return Trial::Unprepared(border, selected, problem),
                        };
                        let unchanged = added == 0 && preserved == 0 || adapted;
                        let offset = preserved as isize - added as isize;
                        let mut tried = Vec::new();
                        let mixed = slots.as_ref().is_some_and(|slots| {
                            faces
                                .windows(2)
                                .any(|pair| slots[pair[0]] != slots[pair[1]])
                        });
                        let contested = contested(&options, flat, false);
                        let mut materials = None;
                        // Qualities measured for this trial's fills, by mesh and moved
                        // vertices: the contest measures the fill it returns, and so does
                        // the batch below. Holding each mesh keeps its address unique.
                        use crate::{
                            Point, disk_input::recovery::Finished, result_quality::Quality,
                        };
                        use std::sync::Arc;
                        type Scored = (Arc<Vec<f32>>, Vec<(usize, Point)>, Quality);
                        let scores = std::sync::Mutex::new(Vec::<Scored>::new());
                        let scored_before =
                            |scores: &std::sync::Mutex<Vec<Scored>>, fill: &Finished| {
                                scores
                                    .lock()
                                    .unwrap()
                                    .iter()
                                    .find(|(mesh, moved, _)| {
                                        Arc::ptr_eq(mesh, &fill.phase.mesh.positions)
                                            && *moved == fill.moved
                                    })
                                    .map(|scored| scored.2)
                            };
                        // Each trial is measured as the border search measures its winner.
                        let measure = |py: Python<'_>, trial: &Finished| {
                            if let Some(quality) = scored_before(&scores, trial) {
                                return Ok(quality);
                            }
                            let quality = report(
                                py,
                                py.detach(|| {
                                    if trial.moved.is_empty() {
                                        return trial_quality(source, common, &trial.phase, None);
                                    }
                                    let moved = trial
                                        .phase
                                        .with_mesh(&trial.phase.mesh.updated(&trial.moved)?)?;
                                    trial_quality(source, common, &moved, None)
                                }),
                            )?;
                            scores.lock().unwrap().push((
                                trial.phase.mesh.positions.clone(),
                                trial.moved.clone(),
                                quality,
                            ));
                            Ok(quality)
                        };
                        let fitted = if mixed {
                            let slots = slots.as_ref().unwrap();
                            crate::disk_input::recovery::finish_materials(
                                &disk,
                                py,
                                &images,
                                maps,
                                faces.iter().map(|&face| slots[face]).collect(),
                                &options,
                                if flat { "FLAT" } else { &options.goal },
                                allow_tris,
                                retry_density,
                                density_area,
                                &measure,
                                trial_budget,
                            )
                            .map(|(finished, slots, used)| {
                                materials = Some((slots, used));
                                finished
                            })
                        } else if contested && !options.odd_density(&options.goal, ring.len()) {
                            use crate::disk_input::recovery::contest;
                            contest(
                                &disk,
                                py,
                                &images,
                                maps,
                                &options,
                                density_area,
                                &measure,
                                &mut tried,
                                trial_budget,
                            )
                            .map(|(finished, _)| finished)
                        } else {
                            crate::disk_input::recovery::finish(
                                disk,
                                py,
                                images,
                                maps.clone(),
                                &options,
                                flat,
                                trial_budget,
                            )
                        };
                        // The fill is measured here, so a batch measures its fills together.
                        let measured = fitted.map(|finished| -> PyResult<Measured> {
                            // Measuring needs no Python; the trials beside this one do.
                            let moved = py.detach(|| -> Result<_, Error> {
                                if finished.moved.is_empty() {
                                    return Ok(None);
                                }
                                let mesh = finished.phase.mesh.updated(&finished.moved)?;
                                Ok(Some(finished.phase.with_mesh(&mesh)?))
                            })?;
                            let scored = moved.as_ref().unwrap_or(&finished.phase);
                            let refuse = |problem: Problem, station, selected| {
                                Err((
                                    problem.exception(py).into_value(py).into_any(),
                                    station,
                                    selected,
                                ))
                            };
                            let stats = (|| -> PyResult<Result<_, DensityRefusal>> {
                                let Some((factor, scan)) = density else {
                                    return Ok(Ok(None));
                                };
                                let origin = finished.phase.origin.as_ref().unwrap();
                                let created: Vec<_> = origin
                                    .created
                                    .iter()
                                    .flatten()
                                    .map(|&v| v as usize)
                                    .collect();
                                let made = created.len() as isize + offset;
                                if made <= 0 {
                                    return Ok(refuse(
                                        Problem::message("The trial produced no replacement faces."),
                                        None,
                                        false,
                                    ));
                                }
                                let station = made as f64 / original as f64;
                                if crate::density_inset::density_distance(station, factor, scan)
                                    .is_none()
                                {
                                    return Ok(refuse(
                                        Problem::message(
                                            "The fitted density is outside the requested direction.",
                                        ),
                                        Some((station, factor)),
                                        false,
                                    ));
                                }
                                let before = rim.0.as_ref().map_or(source, |((ctx, ..), _)| ctx);
                                let replaced = finished
                                    .records
                                    .iter()
                                    .flat_map(|r| r.1.iter().copied())
                                    .collect::<Vec<_>>();
                                let minimum = finished
                                    .records
                                    .iter()
                                    .map(|r| r.0.len() / 2 - 1)
                                    .sum::<usize>();
                                let sizes = |ctx: &RegionContext, faces: &[usize]| {
                                    crate::density_inset::region_sizes(
                                        ctx,
                                        faces,
                                        &HashMap::new(),
                                        factor < 1.,
                                    )
                                };
                                let (source_sizes, filled_sizes) = py.detach(|| {
                                    Ok::<_, Error>((
                                        sizes(before, &replaced)?,
                                        sizes(scored, &created)?,
                                    ))
                                })?;
                                if let Some(reason) = crate::density_inset::coarsening(
                                    options.inset,
                                    factor,
                                    source_sizes,
                                    filled_sizes,
                                ) {
                                    return Ok(refuse(
                                        Problem::Refused(reason, None, None),
                                        Some((station, factor)),
                                        unchanged,
                                    ));
                                }
                                Ok(Ok(Some((
                                    source_sizes,
                                    filled_sizes,
                                    original,
                                    made as usize,
                                    (minimum as isize + offset).max(0) as usize,
                                ))))
                            })()?;
                            let measured = match stats {
                                Ok(stats) => match scored_before(&scores, &finished) {
                                    Some(quality) => Ok((stats, quality)),
                                    None => {
                                        let quality = py.detach(|| {
                                            trial_quality(source, common, scored, None)
                                        });
                                        Ok((stats, report(py, quality)?))
                                    }
                                },
                                Err(refusal) => Err(refusal),
                            };
                            Ok((finished, moved, measured))
                        });
                        Trial::Fitted(Box::new(Fitted {
                            measured,
                            rim,
                            counts: (added, preserved, included, repaired, flat, folded),
                            border,
                            unchanged,
                            materials,
                            tried,
                        }))
                    })
                };
                if batch.len() == 1 {
                    let only = batch.pop().unwrap();
                    pending.push_back(py.detach(|| run(only, &self.budget)));
                } else {
                    let run = &run;
                    let jobs: Vec<crate::budget::Job<'_, Trial>> = batch
                        .into_iter()
                        .map(|trial| {
                            Box::new(move |budget: &Budget| run(trial, budget))
                                as crate::budget::Job<'_, _>
                        })
                        .collect();
                    // Under Accept First Found, and when the selected border is the only
                    // one permitted, a usable fill ends the borders tried after it.
                    let settles = first || !changes;
                    pending.extend(crate::budget::in_order(
                        py,
                        &self.budget,
                        jobs,
                        |trial: &Trial| (settles && trial.usable()).then_some(0.),
                    ));
                }
            }
            let Fitted {
                measured,
                rim,
                counts,
                border,
                unchanged,
                materials,
                tried: trial_history,
            } = match pending.pop_front().unwrap() {
                Trial::Fitted(fitted) => *fitted,
                Trial::Unprepared(border, selected, problem) => {
                    match &problem {
                        Problem::Calculation(Error::Timeout) => {
                            queue_done |= selected && self.selected_first && !changes;
                            limited = true;
                        }
                        problem if problem.is_solve() => {
                            if selected {
                                self.unprepared = Some(problem.clone());
                            }
                        }
                        _ => return report(py, Err(problem)),
                    }
                    preparation_refusals.push((border, "preparing the fill", problem));
                    continue;
                }
            };
            tried.extend(trial_history);
            let (added, preserved, included, repaired, flat, folded) = counts;
            let original = self.original.len();
            let finished = match measured {
                Ok(result) => result,
                Err(e) if e.skip_candidate(py) => {
                    let timed_out = e.timed_out(py);
                    let error = e.exception(py).into_value(py).into_any();
                    if unchanged && !timed_out {
                        refusal = Some(error.clone_ref(py));
                    }
                    rejected.push((border, "fitting the fill", error, None));
                    limited |= timed_out;
                    continue;
                }
                Err(e) => return Err(e.exception(py)),
            };
            let (mut finished, moved, measured) = finished?;
            let scored = moved.as_ref().unwrap_or(&finished.phase);
            let (density_stats, quality) = match measured {
                Ok(measured) => measured,
                Err((error, station, selected)) => {
                    if selected {
                        refusal = Some(error.clone_ref(py));
                    }
                    rejected.push((border, "measuring density", error, station));
                    continue;
                }
            };
            let base = quality.cost();
            assessed += 1;
            let target = density
                .zip(density_stats)
                .map(|((factor, _), (_, _, _, made, _))| (original as f64 * factor, made));
            let goal = density_rank(target)?;
            let rank = Rank::measured(
                finished.status.fit_error(),
                goal.map(|g| g.0),
                goal.map_or(1, |g| g.1),
                base,
                finished.status.source_gap,
                &self.budget,
            )
            .adjusted((added + preserved) as f64);
            if std::env::var_os("TOPOPATCH_TRACE_FILL_WORKFLOW").is_some() {
                eprintln!(
                    "border candidate added={added} preserved={preserved} cost={} quality={quality:?}",
                    rank.cost
                );
            }
            let accepted = accept(&mut self.incumbent, rank);
            let evidence = crate::candidate_audit::Score::ranked(rank)
                .term("accepted", f64::from(accepted))
                .term("exits", quality.exits as f64)
                .term("considered", quality.considered as f64)
                .term("poles", quality.poles as f64)
                .term("path", quality.path_cost)
                .term("cells", quality.shape_cost)
                .term("added", added as f64)
                .term("preserved", preserved as f64);
            let link = finished.evidence("border recovery", evidence, &self.budget, &[]);
            if accepted {
                if let Some(record) = finished.records.first_mut() {
                    record.6.as_mut().unwrap_or(&mut record.5).candidate = Some(link);
                }
                fit_error = rank.excess;
                let distorted = py.detach(|| {
                    scored
                        .origin
                        .as_ref()
                        .unwrap()
                        .created
                        .iter()
                        .flatten()
                        .any(|&face| crate::explore::distorted_face(&scored.mesh, face as usize))
                });
                refinement_seconds = if distorted { 2. } else { 1. };
                winner = Some((
                    rim,
                    finished,
                    (added, preserved, included, repaired, flat, folded),
                    density_stats,
                    materials,
                ));
            } else {
                let error = Problem::message("Another layout ranked higher.");
                rejected.push((
                    border,
                    "ranking fills",
                    error.exception(py).into_value(py).into_any(),
                    None,
                ));
            }
        }
        // A Density walk ranks its stops by the faces each fill created.
        self.created = match winner.as_mut().filter(|_| self.walk.is_some()) {
            Some((_, finished, ..)) => Some(report(
                py,
                py.detach(|| -> Result<_, Problem> {
                    let moved;
                    let phase = if finished.moved.is_empty() {
                        &finished.phase
                    } else {
                        moved = finished
                            .phase
                            .with_mesh(&finished.phase.mesh.updated(&finished.moved)?)?;
                        &moved
                    };
                    let origin = phase.origin.as_ref().ok_or(Error::Invalid(
                        "Recovery trial has no source correspondence",
                    ))?;
                    let selected = origin
                        .created
                        .iter()
                        .zip(&finished.records)
                        .filter(|(_, record)| record.7);
                    let created = selected.clone().flat_map(|(rows, _)| rows.iter().copied());
                    let quality = super::quality::measure(
                        phase,
                        created.clone().map(|f| f as usize).collect(),
                        None,
                    )?;
                    let rank = Rank::measured(
                        0.,
                        None,
                        1,
                        quality.cost(),
                        finished.status.source_gap,
                        &self.budget,
                    );
                    let link = self.budget.journal.record(
                        "density stop",
                        crate::candidate_audit::Journal::geometry(phase, &[], created),
                        &[],
                        crate::candidate_audit::Score::ranked(rank)
                            .term("path", quality.path_cost)
                            .term("cells", quality.shape_cost)
                            .term("exits", quality.exits as f64)
                            .term("considered", quality.considered as f64)
                            .term("poles", quality.poles as f64),
                        crate::candidate_audit::Journal::parents(&finished.records),
                    );
                    if let Some(record) = finished.records.first_mut() {
                        record.6.as_mut().unwrap_or(&mut record.5).candidate = Some(link);
                    }
                    Ok((
                        rank.cost,
                        quality.exits,
                        quality.considered,
                        quality.poles,
                        quality.worst_cell,
                    ))
                }),
            )?),
            None => None,
        };
        let mut materials = None;
        let result = winner
            .map(
                |(
                    rim,
                    finished,
                    (added, preserved, included, repaired, flat, folded),
                    density_stats,
                    winning_materials,
                )|
                 -> PyResult<_> {
                    materials = winning_materials;
                    let status = finished.status;
                    Ok((
                        rim,
                        crate::mesh_input::shared_composition(&finished.phase)?,
                        finished.moved,
                        finished.records,
                        (
                            added,
                            preserved,
                            included,
                            repaired,
                            flat || status.folded,
                            folded || status.folded,
                        ),
                        (
                            status.missed,
                            status.outside,
                            status.fraction,
                            status.started,
                            status.level,
                            status.limited,
                            status.alternate,
                            flat,
                            status.unrelaxed,
                            status.loops,
                            status.surface_gap,
                            status.surface_unmeasured,
                        ),
                        density_stats,
                    ))
                },
            )
            .transpose()?;
        if result.is_none()
            && refusal.is_none()
            && let Some(problem) = self.unprepared.take()
        {
            refusal = Some(problem.exception(py).into_value(py).into_any());
        }
        // Without Tris an odd rim that cannot be adapted has no fill: say why it cannot.
        if result.is_none()
            && !allow_tris
            && let Some(problem) = self.unadapted.take()
        {
            refusal = Some(problem.exception(py).into_value(py).into_any());
        }
        let tried = tried
            .into_iter()
            .map(|(family, faces)| {
                use crate::disk_input::recovery::Family;
                let name = match family {
                    Family::Rows => "rows",
                };
                (name, faces)
            })
            .collect();
        rejected.extend(
            preparation_refusals
                .into_iter()
                .map(|(border, stage, error)| {
                    (
                        border,
                        stage,
                        error.exception(py).into_value(py).into_any(),
                        None,
                    )
                }),
        );
        Ok((
            result, limited, assessed, refusal, tried, materials, rejected,
        ))
    }
}

/// The chosen target with its finished search, whether the walk reached a known
/// station, the targets tried, the refusals met, whether a trial was time-limited, and
/// the fixed-border density bound the trials established.
pub(crate) type Browsed = (
    Option<(f64, Solved)>,
    bool,
    Vec<f64>,
    Vec<(String, u8, Option<String>)>,
    bool,
    f64,
    bool,
    Vec<CandidateRefusal>,
);

/// Run one density interval's targets together, each as a whole search on its own
/// coordinator thread, as the fill contest runs its families; their inner jobs share one
/// Rayon pool. Every target gets the whole remaining budget.
///
/// `window` gives a result's refinement window when it could be the walk's stop; the
/// targets still running then get that window, as a fill's first usable candidate gives
/// the families still running. `merge` scores results on this thread in preference order,
/// so which search finishes first never decides the stop. Once the first target is
/// scored, each target it makes unnecessary (`needed`) is cancelled and has no result.
/// A search cut short before the deadline by the window is an unfinished trial rather
/// than a timeout.
fn concurrent_trials<R: Send>(
    py: Python<'_>,
    deadline: &Budget,
    targets: &[f64],
    needed: &crate::density_inset::Needed<'_>,
    run: &(dyn Fn(Python<'_>, f64, Budget) -> PyResult<R> + Sync),
    window: impl Fn(&R) -> Option<f64>,
    mut merge: impl FnMut(usize, R) -> PyResult<crate::density_inset::Trial>,
) -> Vec<Option<PyResult<crate::density_inset::Trial>>> {
    let stop = deadline.nested_stop();
    let shared = deadline.clone().with_stop(&stop);
    let own: Vec<_> = targets.iter().map(|_| shared.nested_stop()).collect();
    let trace = std::env::var_os("TOPOPATCH_TRACE_FILL_WORKFLOW").is_some();
    let started = std::time::Instant::now();
    let mut arrived: Vec<Option<PyResult<R>>> = targets.iter().map(|_| None).collect();
    let mut trials: Vec<Option<PyResult<crate::density_inset::Trial>>> = Vec::new();
    std::thread::scope(|scope| {
        let (send, mut receive) = std::sync::mpsc::channel();
        let mut workers = crate::budget::PythonWorkers::new(py, &stop);
        for (index, &target) in targets.iter().enumerate() {
            let send = send.clone();
            let stop = own[index].clone();
            let mut budget = shared.clone().with_stop(&stop);
            budget.journal.1 = Some(target);
            workers.handles.push(scope.spawn(move || {
                let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                    Python::attach(|py| {
                        crate::budget::with_search_stop(stop, || {
                            crate::budget::with_surface_fit(budget.surface_fit(), || {
                                run(py, target, budget)
                            })
                        })
                    })
                }))
                .unwrap_or_else(|_| Err(Error::Panicked.into()));
                let _ = send.send((index, result));
            }));
        }
        drop(send);
        while let Ok((index, result)) = py.detach(|| {
            let receiver = &mut receive;
            receiver.recv()
        }) {
            let scored = result.as_ref().ok().and_then(&window);
            if trace {
                eprintln!(
                    "density target={} elapsed_ms={:.3} finished={} fits={}",
                    targets[index],
                    started.elapsed().as_secs_f64() * 1000.,
                    result.is_ok(),
                    scored.is_some()
                );
            }
            if let Some(seconds) = scored {
                stop.shorten(seconds);
            }
            arrived[index] = Some(result);
            while trials.len() < targets.len() {
                let index = trials.len();
                let wanted = index == 0
                    || trials[0]
                        .as_ref()
                        .is_some_and(|anchor| needed(index, anchor));
                if !wanted {
                    trials.push(None);
                    continue;
                }
                let Some(result) = arrived[index].take() else {
                    break;
                };
                let trial = match result {
                    Ok(result) => merge(index, result),
                    Err(error)
                        if !deadline.expired()
                            && error.is_instance_of::<pyo3::exceptions::PyTimeoutError>(py) =>
                    {
                        Ok((None, false, 0.))
                    }
                    Err(error) => Err(error),
                };
                if index == 0 {
                    for (later, stop) in own.iter().enumerate().skip(1) {
                        if !needed(later, &trial) {
                            stop.cancel();
                        }
                    }
                }
                trials.push(Some(trial));
            }
        }
    });
    trials
}

/// How each disk is planned: mode, loops, goal, Flat fallback, Relax Interior, coarseness,
/// automatic coarseness and guided search.
pub(crate) type FillPlan = (String, Option<usize>, String, bool, bool, usize, bool, bool);
/// How a fill is finished and searched: seam axes, surrounding layers, Relax Boundary,
/// tangent surroundings, border changes, winner-only smoothing and
/// Allow Tris.
pub(crate) type FillFinish = (Vec<usize>, usize, bool, Option<bool>, bool, bool, bool);

/// One mirror image a Density step may plan a target from: the context with its whole
/// regions selected, its region faces and regions, and whether the user selected it.
pub(crate) struct Attempt<'a> {
    pub context: &'a RegionContext,
    pub faces: BTreeSet<usize>,
    pub regions: Vec<(Vec<usize>, Vec<usize>)>,
    pub selected: bool,
}

/// `Browsed` with the index of the attempt that planned the chosen stop.
pub(crate) type Walked = (
    Option<(f64, (Solved, usize))>,
    bool,
    Vec<f64>,
    Vec<(String, u8, Option<String>)>,
    bool,
    f64,
    bool,
    Vec<CandidateRefusal>,
);

/// One Denser or Looser step: walk the density intervals from `station`, run a whole
/// fill search at each target the walk asks for, score its created faces and return the
/// search of the stop the walk settles on.
///
/// Each target gets a new search without the ordinary refinement window and the whole
/// remaining budget. A refusal finishes that target. The fixed-border bound holds only while every trial keeps
/// the selected border (`fixed_border`).
///
/// Each target plans from `attempts` in their order, as an ordinary fill tries its mirror
/// images (`disk::fill`): the first image that fills supplies the target's search, and
/// when none does, the selected image's refusal does. The first attempt's faces decide
/// the step's own counts.
#[allow(clippy::too_many_arguments)]
pub(crate) fn browse(
    ctx: &RegionContext,
    py: Python<'_>,
    browser: &mut crate::density_inset::DensityBrowser,
    attempts: &[Attempt<'_>],
    maps: crate::source_constraints::Maps,
    slots: Option<Vec<i32>>,
    (station, scan, known): (f64, i32, Option<f64>),
    (fixed_border, floor): (bool, f64),
    seconds: Option<f64>,
    plan: FillPlan,
    finish: FillFinish,
    adapt: bool,
    guide: Option<crate::surface_projector::SurfaceProjector>,
    density_area: Option<f64>,
    fixed_hidden_join: bool,
) -> PyResult<Walked> {
    let (mode, loops, goal, flat_fallback, relax, spacing, automatic, guided) = plan;
    let (faces, regions) = (&attempts[0].faces, &attempts[0].regions);
    let (axes, layers, move_boundary, tangent, changes, relax_winner, allow_tris) = finish;
    let mut deadline = Budget::start(seconds);
    // Unrelaxed browsing compares projected station layouts.
    deadline.project_rows = !relax;
    // One check of the reflected images' materials covers every target. A hidden join
    // has no mirror images.
    if let Some(slots) = &slots
        && !fixed_hidden_join
    {
        report(
            py,
            py.detach(|| {
                let found = images::replacement(ctx, regions.clone(), &maps, &deadline)?;
                check_materials(ctx, &found, slots, &maps, &deadline)
            }),
        )?;
    }
    let mut tried = Vec::new();
    let mut refusals = Vec::new();
    let mut candidates = Vec::new();
    let mut limited = false;
    let mut minimum = 0f64;
    let mut offers: Vec<(f64, crate::density_inset::Stop, (Solved, usize))> = Vec::new();
    let mut reserve = None;
    let carried = std::cell::Cell::new(None);
    let mut interval = (0., 0.);
    // A target's search, its created-face quality, whether its budget ran out and the
    // attempt that planned it.
    type Searched = (Solved, Option<(f64, usize, usize, usize, f64)>, bool, usize);
    let require_surface_fit = !crate::budget::current_refinement().1;
    let surface_refusal = |solved: &Solved| {
        let status = &solved.0.as_ref()?.5;
        if !require_surface_fit {
            return None;
        }
        if status.11 {
            return Some((
                "The trial could not confirm the Surface Fit Target.".into(),
                0,
                None,
            ));
        }
        status.10.map(|(gap, target)| {
            (
                "A trial exceeded the Surface Fit Target.".into(),
                0,
                Some(format!(
                    "Sampled gap {gap:.4e}, target {target:.4e} mesh units."
                )),
            )
        })
    };
    let movable_interfaces = slots.as_ref().is_some_and(|slots| {
        faces.first().is_some_and(|&first| {
            faces
                .iter()
                .any(|&face| slots.get(face) != slots.get(first))
        })
    });
    let adjacent = if movable_interfaces {
        let slots = slots.as_ref().unwrap();
        let parity = py.detach(|| {
            let rows: Vec<Vec<_>> = faces
                .iter()
                .map(|&f| ctx.corners(f).iter().map(|&v| v as usize).collect())
                .collect();
            let labels: Vec<_> = faces.iter().map(|&f| slots[f]).collect();
            crate::material_layout::domain_loops(&rows, &labels, &deadline).map(|domains| {
                domains
                    .iter()
                    .any(|(_, loops)| loops.iter().map(Vec::len).sum::<usize>() % 2 == 1)
            })
        })?;
        let count = faces.len() as f64;
        let next = ((station * count).round() + f64::from(scan)) / count;
        (parity
            && next > floor
            && known.is_none_or(|known| {
                crate::density_inset::density_distance(known, next, scan).is_some()
            }))
        .then_some(next)
    } else {
        None
    };
    let attempt = |py: Python<'_>,
                   index: usize,
                   target: f64,
                   budget: Budget,
                   bounds: [f64; 2]|
     -> PyResult<Searched> {
        let planned = &attempts[index];
        let mut search = report(
            py,
            py.detach(|| {
                RecoverySearch::new(
                    planned.context,
                    planned.faces.clone(),
                    planned.regions.clone(),
                    maps.clone(),
                    budget.clone(),
                    true,
                    slots.clone(),
                    fixed_hidden_join,
                )
            }),
        )?;
        // Give the next all-quad count a direct trial. The other targets
        // still offer triangles when the request permits them.
        let exact_quad_step = adjacent == Some(target)
            && regions
                .first()
                .is_some_and(|(ring, _)| ring.len().is_multiple_of(2));
        search.walk = Some(crate::disk_input::recovery::Walk {
            origin: station,
            scan,
            bounds,
        });
        let solved = crate::budget::with_refinement((None, !require_surface_fit), || {
            search.solve(
                py,
                mode.clone(),
                loops,
                goal.clone(),
                flat_fallback,
                false,
                relax,
                spacing,
                automatic,
                guided,
                axes.clone(),
                layers,
                move_boundary,
                tangent,
                Some((target, 0)),
                guide.clone(),
                true,
                changes,
                relax_winner,
                allow_tris && !exact_quad_step,
                false,
                adapt,
                density_area,
            )
        })?;
        Ok((solved, search.created, budget.expired(), index))
    };
    let run =
        |py: Python<'_>, target: f64, budget: Budget, bounds: [f64; 2]| -> PyResult<Searched> {
            if attempts.len() == 1 {
                return attempt(py, 0, target, budget, bounds);
            }
            let mut chosen = None;
            for (index, planned) in attempts.iter().enumerate() {
                let searched = attempt(py, index, target, budget.clone(), bounds);
                match disk::next_image(
                    py,
                    searched.as_ref().map(|searched| &searched.0),
                    planned.selected,
                    changes,
                    &budget,
                ) {
                    disk::Next::Take => return searched,
                    disk::Next::Keep => chosen = Some(searched),
                    disk::Next::Skip => (),
                }
            }
            chosen.expect("the selected image is always attempted")
        };
    // Faces made per replaced face by a target's winner, when it has created faces.
    let fitted = |(solved, created, _, _): &Searched| {
        if surface_refusal(solved).is_some() {
            return None;
        }
        let (_, _, original, made, _) = solved.0.as_ref()?.6?;
        (created.is_some() && original != 0).then(|| made as f64 / original as f64)
    };
    let mut assess = |target: f64,
                      lo: f64,
                      hi: f64,
                      (solved, created, expired, index): Searched|
     -> PyResult<crate::density_inset::Trial> {
        tried.push(target);
        if interval != (lo, hi) {
            offers.clear();
            interval = (lo, hi);
        }
        let cut = solved.1 || solved.0.as_ref().is_some_and(|winner| winner.5.5);
        // Another target's fit ended this search's refinement window: it is unfinished,
        // but the request's time did not run out.
        let windowed = expired && !deadline.expired();
        let Some(counts) = solved.0.as_ref().map(|winner| winner.6) else {
            if windowed {
                return Ok((None, false, minimum));
            }
            let read = |error: &Py<PyAny>| -> PyResult<_> {
                let error = PyErr::from_value(error.bind(py).clone());
                Ok((
                    error.value(py).str()?.to_string(),
                    crate::errors::reasons(py, &error),
                    crate::errors::diagnostic(py, &error),
                ))
            };
            if let Some(error) = &solved.3 {
                refusals.push(read(error)?);
            }
            for (_, _, error, _) in &solved.6 {
                if !error
                    .bind(py)
                    .is_instance_of::<pyo3::exceptions::PyTimeoutError>()
                {
                    refusals.push(read(error)?);
                }
            }
            let no_rejections = solved.6.is_empty();
            candidates.extend(solved.6);
            if expired || solved.3.is_some() && solved.1 && changes {
                return Err(Error::Timeout.into());
            }
            if solved.3.is_none() && no_rejections {
                refusals.push((
                    "Topopatch found no usable fill for the borders it tried.".into(),
                    0,
                    None,
                ));
            }
            if fixed_border {
                minimum = minimum.max(floor);
            }
            return Ok((None, true, minimum));
        };
        limited |= cut && !windowed;
        let (Some((_, _, original, made, least)), Some((cost, exits, considered, poles, _))) =
            (counts, created)
        else {
            return Ok((None, !cut, minimum));
        };
        if original == 0 {
            return Ok((None, !cut, minimum));
        }
        if fixed_border {
            minimum = (least as f64 / original as f64).max(floor);
        }
        if let Some(refusal) = surface_refusal(&solved) {
            refusals.push(refusal);
            return Ok((None, !cut, minimum));
        }
        let fitted = made as f64 / original as f64;
        let score = (fitted, cost, exits, considered, poles);
        if !(lo <= fitted && fitted < hi) {
            refusals.push(outside_density_interval(target, fitted, lo, hi));
            if retain_directional(
                &mut reserve,
                target,
                (solved, index),
                fitted,
                station,
                scan,
                known,
            ) {
                carried.set(Some((score, target)));
            }
            return Ok((None, false, minimum));
        }
        offers.push((target, score, (solved, index)));
        Ok((Some(score), !cut, minimum))
    };
    let mut trial = |targets: &[f64], lo: f64, hi: f64, needed: &crate::density_inset::Needed| {
        let window = |searched: &Searched| {
            let fits = fitted(searched).is_some_and(|fitted| {
                lo <= fitted
                    && fitted < hi
                    && crate::density_inset::density_distance(fitted, station, scan).is_some()
            });
            fits.then(|| crate::budget::refinement_window(searched.1.map_or(0., |c| c.4)))
        };
        concurrent_trials(
            py,
            &deadline,
            targets,
            needed,
            &|py, t, b| run(py, t, b, [lo, hi]),
            window,
            |index, searched| assess(targets[index], lo, hi, searched),
        )
    };
    let (target, bounded, timed_out) = match browser.walk_owned(
        py,
        station,
        scan,
        known,
        movable_interfaces,
        adjacent,
        &carried,
        &mut trial,
    ) {
        Ok(result) => result,
        Err(error) if error.is_instance_of::<pyo3::exceptions::PyTimeoutError>(py) => {
            let winner = deadline_stop(&mut offers, reserve, station, scan, known);

            let expired = winner.is_none();
            return Ok((
                winner, false, tried, refusals, true, minimum, expired, candidates,
            ));
        }
        Err(error) => return Err(error),
    };
    let chosen = walked_stop(&mut offers, reserve, target, bounded);

    Ok((
        chosen,
        bounded,
        tried,
        refusals,
        limited || timed_out,
        minimum,
        false,
        candidates,
    ))
}

fn outside_density_interval(
    target: f64,
    fitted: f64,
    lo: f64,
    hi: f64,
) -> (String, u8, Option<String>) {
    (
        "A trial fitted outside the density range being searched.".into(),
        0,
        Some(format!(
            "A {target:.4e}× target produced {fitted:.4e}×. The preferred interval was {lo:.4e}× to {hi:.4e}×."
        )),
    )
}

/// Keep the nearest completed directional fill until the ordinary station search ends.
fn retain_directional<T>(
    reserve: &mut Option<(f64, f64, T)>,
    target: f64,
    fill: T,
    fitted: f64,
    station: f64,
    scan: i32,
    known: Option<f64>,
) -> bool {
    if let Some(distance) = crate::density_inset::density_distance(fitted, station, scan)
        && known.is_none_or(|k| crate::density_inset::density_distance(k, fitted, scan).is_some())
        && reserve.as_ref().is_none_or(|(old, _, _)| distance < *old)
    {
        *reserve = Some((distance, target, fill));
        return true;
    }
    false
}

/// Rank only completed, directional results that move toward the next unknown station.
fn completed_stop<T>(
    offers: &[(f64, crate::density_inset::Stop, T)],
    station: f64,
    scan: i32,
    known: Option<f64>,
) -> Option<usize> {
    let (indices, scores): (Vec<_>, Vec<_>) = offers
        .iter()
        .enumerate()
        .filter_map(|(index, (_, score, _))| {
            let distance = crate::density_inset::density_distance;
            (distance(score.0, station, scan).is_some()
                && known.is_none_or(|known| distance(known, score.0, scan).is_some()))
            .then_some((index, *score))
        })
        .unzip();
    crate::density_inset::density_stop(scores, station, scan).map(|index| indices[index])
}

/// At a deadline, the best completed directional offer, else the nearest directional miss.
fn deadline_stop<T>(
    offers: &mut Vec<(f64, crate::density_inset::Stop, T)>,
    reserve: Option<(f64, f64, T)>,
    station: f64,
    scan: i32,
    known: Option<f64>,
) -> Option<(f64, T)> {
    let winner = completed_stop(offers, station, scan, known)
        .map(|index| offers.swap_remove(index))
        .map(|(target, _, fill)| (target, fill))
        .or_else(|| reserve.map(|(_, target, fill)| (target, fill)));
    if let Some((target, _)) = &winner {
        crate::candidate_audit::current().decision("deadline stop", vec![("target", *target)]);
    }
    winner
}

/// The offer at the walk's target, else the nearest directional miss when no known
/// station bounded the walk.
fn walked_stop<T>(
    offers: &mut Vec<(f64, crate::density_inset::Stop, T)>,
    reserve: Option<(f64, f64, T)>,
    target: Option<f64>,
    bounded: bool,
) -> Option<(f64, T)> {
    target
        .and_then(|target| offers.iter().position(|(offered, ..)| *offered == target))
        .map(|index| offers.swap_remove(index))
        .map(|(target, _, fill)| (target, fill))
        .or_else(|| {
            (!bounded)
                .then_some(reserve)
                .flatten()
                .map(|(_, target, fill)| {
                    crate::candidate_audit::current()
                        .decision("reserve stop", vec![("target", target)]);
                    (target, fill)
                })
        })
}
/// The chosen target with its finished band, whether the walk reached a known station,
/// the targets tried, the refusals met, whether a trial was time-limited, and the
/// fixed-rim density bound.
pub(crate) type BandBrowsed = (
    Option<(f64, crate::disk_input::recovery::BandFill)>,
    bool,
    Vec<f64>,
    Vec<(String, u8, Option<String>)>,
    bool,
    f64,
    bool,
    Vec<CandidateRefusal>,
);

/// One Denser or Looser step on a two-rim band: walk the density intervals from
/// `station`, fill the band at each target the walk asks for, score its created faces
/// and return the fill of the stop the walk settles on.
///
/// Mirrored bands of different face counts share one count target (`images`: the total
/// and the first band's count times the number of bands).
#[allow(clippy::too_many_arguments)]
pub(crate) fn browse_band(
    ctx: &RegionContext,
    py: Python<'_>,
    browser: &mut crate::density_inset::DensityBrowser,
    band: (Vec<Vec<usize>>, Vec<usize>),
    copies: Vec<(u8, Vec<Vec<usize>>, Vec<usize>)>,
    initial: Vec<(usize, crate::Point)>,
    masks: Vec<u8>,
    goal: &str,
    axes: Vec<usize>,
    allow_tris: bool,
    relax: bool,
    layers: usize,
    move_boundary: bool,
    tangent: bool,
    maps: crate::source_constraints::Maps,
    (station, scan, known): (f64, i32, Option<f64>),
    (fixed_border, floor): (bool, f64),
    images: Option<(usize, usize)>,
    style: &crate::disk_input::recovery::BandStyle,
    seconds: Option<f64>,
) -> PyResult<BandBrowsed> {
    let deadline = Budget::start(seconds);
    let rim: usize = band.0.iter().map(Vec::len).sum();
    let mut tried = Vec::new();
    let mut refusals = Vec::new();
    let mut rejected = Vec::new();
    let mut minimum = 0f64;
    let mut offers = Vec::new();
    let mut reserve = None;
    let carried = std::cell::Cell::new(None);
    let mut interval = (0., 0.);
    let mut limited = false;
    // A target's band fill or refusal, the count and quality of its created faces, and
    // whether its budget ran out.
    type Quality = (f64, usize, usize, usize, f64);
    type Banded = (
        PyResult<crate::disk_input::recovery::BandFinished>,
        Option<(usize, Quality)>,
        bool,
    );
    let run = |py: Python<'_>, target: f64, budget: Budget| -> PyResult<Banded> {
        let density = images.map_or(target, |(original, repeated)| {
            (crate::density_inset::target_count(original, target, 0) / repeated as f64).max(1e-12)
        });
        let mut finished = match crate::disk_input::recovery::band_finished(
            ctx,
            py,
            band.clone(),
            copies.clone(),
            initial.clone(),
            masks.clone(),
            density,
            goal,
            axes.clone(),
            allow_tris,
            true,
            0,
            false,
            relax,
            layers,
            move_boundary,
            tangent,
            maps.clone(),
            Some((target < 1., target)),
            style,
            &budget,
        ) {
            Ok(finished) => finished,
            // A refusal is a finished answer for this target.
            Err(e) if e.is_instance_of::<crate::errors::SolveError>(py) => {
                return Ok((Err(e), None, budget.expired()));
            }
            Err(e) => return Err(e),
        };
        let (phase, moved, records, ..) = &mut finished;
        let phase = &*phase;
        let created: Vec<_> = phase
            .origin
            .as_ref()
            .unwrap()
            .created
            .iter()
            .flatten()
            .map(|&face| face as usize)
            .collect();
        let quality = if records.iter().all(|record| record.1.is_empty()) {
            None
        } else {
            let quality = report(
                py,
                py.detach(|| -> Result<_, Problem> {
                    let updated;
                    let scored = if moved.is_empty() {
                        phase
                    } else {
                        updated = phase.with_mesh(&phase.mesh.updated(moved)?)?;
                        &updated
                    };
                    super::quality::measure(scored, created.clone(), None)
                }),
            )?;
            let cost = quality.cost();
            let evidence = crate::candidate_audit::Score::new(
                &budget,
                None,
                vec![
                    ("base", cost),
                    ("total", cost),
                    ("considered", quality.considered as f64),
                    ("exits", quality.exits as f64),
                    ("poles", quality.poles as f64),
                    ("path", quality.path_cost),
                    ("cells", quality.shape_cost),
                ],
                [cost],
            );
            let link = budget.journal.composition(
                phase,
                moved,
                records,
                "band density stop",
                evidence,
                &[],
            );
            if let Some(record) = records.first_mut() {
                record.6.as_mut().unwrap_or(&mut record.5).candidate = Some(link);
            }
            Some((
                created.len(),
                (
                    cost,
                    quality.exits,
                    quality.considered,
                    quality.poles,
                    quality.worst_cell,
                ),
            ))
        };
        Ok((Ok(finished), quality, budget.expired()))
    };
    let fitted = |finished: &crate::disk_input::recovery::BandFinished, created: usize| {
        let original: usize = finished.2.iter().map(|record| record.1.len()).sum();
        created as f64 / original as f64
    };
    let mut assess = |target: f64,
                      lo: f64,
                      hi: f64,
                      (finished, quality, expired): Banded|
     -> PyResult<crate::density_inset::Trial> {
        tried.push(target);
        if interval != (lo, hi) {
            offers.clear();
            interval = (lo, hi);
        }
        let (phase, moved, records, sizes, cut, shape_fraction, choices) = match finished {
            Ok(finished) => finished,
            Err(e) => {
                refusals.push((
                    e.value(py).str()?.to_string(),
                    crate::errors::reasons(py, &e),
                    crate::errors::diagnostic(py, &e),
                ));
                rejected.push((
                    "selected",
                    "fitting a density target",
                    e.into_value(py).into_any(),
                    None,
                ));
                if fixed_border {
                    minimum = minimum.max(floor);
                }
                return Ok((None, true, minimum));
            }
        };
        // Another target's fit ended this fill's refinement window.
        limited |= cut && !(expired && !deadline.expired());
        let original: usize = records.iter().map(|record| record.1.len()).sum();
        let Some((created, (cost, exits, considered, poles, _))) = quality else {
            return Ok((None, !cut, minimum));
        };
        if fixed_border {
            // Annular Euler characteristic is zero: one more face per annulus than the
            // disk bound, plus one for odd total rim parity.
            let least: usize = records
                .iter()
                .map(|record| record.0.len() / 2 - 1)
                .sum::<usize>()
                + (1 + rim % 2) * records.len();
            minimum = (least as f64 / original as f64).max(floor);
        }
        let fitted = created as f64 / original as f64;
        let score = (fitted, cost, exits, considered, poles);
        let fill = (
            crate::mesh_input::shared_composition(&phase)?,
            moved,
            records,
            sizes,
            cut,
            shape_fraction,
            choices,
        );
        if !(lo <= fitted && fitted < hi) {
            refusals.push(outside_density_interval(target, fitted, lo, hi));
            if retain_directional(&mut reserve, target, fill, fitted, station, scan, known) {
                carried.set(Some((score, target)));
            }
            return Ok((None, false, minimum));
        }
        offers.push((target, score, fill));
        Ok((Some(score), !cut, minimum))
    };
    let mut trial = |targets: &[f64], lo: f64, hi: f64, needed: &crate::density_inset::Needed| {
        let window = |(finished, quality, _): &Banded| {
            let (Ok(finished), Some((created, quality))) = (finished, quality) else {
                return None;
            };
            let actual = fitted(finished, *created);
            (lo <= actual
                && actual < hi
                && crate::density_inset::density_distance(actual, station, scan).is_some())
            .then(|| crate::budget::refinement_window(quality.4))
        };
        concurrent_trials(
            py,
            &deadline,
            targets,
            needed,
            &run,
            window,
            |index, banded| assess(targets[index], lo, hi, banded),
        )
    };
    let (target, bounded, timed_out) =
        match browser.walk_owned(py, station, scan, known, false, None, &carried, &mut trial) {
            Ok(result) => result,
            Err(error) if error.is_instance_of::<pyo3::exceptions::PyTimeoutError>(py) => {
                let winner = deadline_stop(&mut offers, reserve, station, scan, known);

                let expired = winner.is_none();
                return Ok((
                    winner, false, tried, refusals, true, minimum, expired, rejected,
                ));
            }
            Err(error) => return Err(error),
        };
    let chosen = walked_stop(&mut offers, reserve, target, bounded);

    Ok((
        chosen,
        bounded,
        tried,
        refusals,
        limited || timed_out,
        minimum,
        false,
        rejected,
    ))
}
#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn deadline_stop_keeps_a_directional_fit_inside_the_known_bound() {
        let offers = [
            (0.95, (0.95, 0.1, 2, 6, 0), ()),
            (1.15, (1.14, 0.9, 2, 6, 0), ()),
            (1.36, (1.36, 0.2, 2, 6, 0), ()),
        ];
        assert_eq!(completed_stop(&offers, 1., 1, Some(1.25)), Some(1));
        assert_eq!(completed_stop(&offers, 1., 1, Some(1.1)), None);
        assert_eq!(completed_stop(&offers, 1., 1, None), Some(2));
    }

    #[test]
    fn expired_and_finished_walks_keep_completed_fills() {
        let offers = || {
            vec![
                (0.95, (0.95, 0.1, 2, 6, 0), 'a'),
                (1.15, (1.14, 0.9, 2, 6, 0), 'b'),
            ]
        };
        // A deadline publishes the completed directional offer before any reserve.
        let reserve = Some((0.4, 1.4, 'r'));
        assert_eq!(
            deadline_stop(&mut offers(), reserve, 1., 1, None),
            Some((1.15, 'b'))
        );
        // Without one, the nearest directional miss is the result; with neither, nothing is.
        let mut behind = vec![(0.95, (0.95, 0.1, 2, 6, 0), 'a')];
        assert_eq!(
            deadline_stop(&mut behind, reserve, 1., 1, None),
            Some((1.4, 'r'))
        );
        assert_eq!(deadline_stop(&mut behind, None, 1., 1, None), None);
        // A finished walk publishes its target, and the reserve only when no known
        // station bounded the walk.
        assert_eq!(
            walked_stop(&mut offers(), reserve, Some(1.15), false),
            Some((1.15, 'b'))
        );
        assert_eq!(
            walked_stop(&mut offers(), reserve, None, false),
            Some((1.4, 'r'))
        );
        assert_eq!(walked_stop(&mut offers(), reserve, None, true), None);

        let mut kept = None;
        retain_directional(&mut kept, 1.5, 'x', 1.5, 1., 1, None);
        retain_directional(&mut kept, 1.3, 'y', 1.3, 1., 1, None);
        retain_directional(&mut kept, 1.6, 'z', 1.6, 1., 1, None);
        assert_eq!(
            kept.map(|(_, target, fill)| (target, fill)),
            Some((1.3, 'y'))
        );
        // Fits behind the station or beyond the known station are never retained.
        let mut none = None;
        retain_directional(&mut none, 0.9, 'x', 0.9, 1., 1, None);
        retain_directional(&mut none, 1.5, 'y', 1.5, 1., 1, Some(1.25));
        assert!(none.is_none());
    }

    #[test]
    fn nearby_counts_compete_on_quality() {
        let quality = |path_cost| crate::result_quality::Quality {
            worst_cell: 4.,
            worst_bend: 0.3,
            considered: 12,
            exits: 9,
            poles: 2,
            mean_cell: 2.,
            mean_bend: 0.1,
            mean_winding: 0.2,
            worst_winding: 0.7,
            path_cost,
            shape_cost: 1.,
        };
        let mut incumbent = None;
        let rating = |path, count| Rank::from_cost(0., Some((80., count)), quality(path).cost());
        assert!(accept(&mut incumbent, rating(0.1, 85)));
        assert!(!accept(&mut incumbent, rating(1., 80)));
        assert!(accept(&mut incumbent, rating(0.05, 79)));
        assert!(!accept(&mut incumbent, rating(0.0, 200)));
        assert!(!accept(&mut incumbent, rating(f64::NAN, 80)));
    }
}
