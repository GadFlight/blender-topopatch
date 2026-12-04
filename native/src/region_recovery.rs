//! Recovery owns candidate resolution and the common source neighborhood throughout the search.
use super::{Problem, RegionContext, boundary, images, report};
use crate::{
    border_recovery::{self, BorderRecoveries},
    budget::Budget,
    errors::Error,
};
use pyo3::prelude::*;
use std::collections::{BTreeSet, HashMap};

type Candidate = (Vec<usize>, Vec<usize>, usize, usize, Vec<images::Image>);
type PreparedDisk = (
    Candidate,
    Rim,
    crate::disk_input::DiskInput,
    bool,
    bool,
    usize,
    usize,
    Option<f64>,
);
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
    ),
    Option<((f64, f64), (f64, f64), usize, usize, usize)>,
);
/// The winner, whether the search was time-limited, the trials assessed, the selected
/// border's refusal, each family tried with the face count of the ones that fitted, and
/// the source comparison's count and outcome.
type Solved = (
    Option<Winner>,
    bool,
    usize,
    Option<Py<PyAny>>,
    Vec<(&'static str, Option<usize>)>,
    Option<(usize, bool, usize)>,
    Option<Materials>,
    Option<Bar>,
);
/// The relaxed source an Auto or 1x comparison measured against: every vertex Relax
/// Interior, surroundings or Relax Boundary would move, the interior relaxation's missed
/// and outside points, whether it projected, the rim vertices it conformed, and whether
/// the relaxation was refused (then nothing moved and the selected source was the bar).
type Bar = (Vec<(usize, crate::Point)>, usize, usize, bool, usize, bool);
/// Face slots and the coarseness used by a mixed-material fill.
type Materials = (Vec<i32>, crate::disk_input::MaterialUse);
#[pyclass]
pub(crate) struct RecoverySearch {
    context: RegionContext,
    slots: Option<Vec<i32>>,
    faces: BTreeSet<usize>,
    constraints: crate::source_constraints::SourceConstraints,
    original: BTreeSet<usize>,
    original_regions: Vec<(Vec<usize>, BTreeSet<usize>)>,
    common: BTreeSet<usize>,
    variants: BorderRecoveries,
    odd: bool,
    self_masks: Vec<u8>,
    face_images: HashMap<(usize, u8), Option<usize>>,
    tried_deltas: BTreeSet<(bool, Vec<usize>)>,
    budget: Budget,
    incumbent: Option<Score>,
    /// Why the selected border could not be prepared, when it could not.
    unprepared: Option<Problem>,
    /// The selected border is a fill of its own, tried first with the whole deadline.
    selected_first: bool,
    /// Border changes may be searched; otherwise only the selected border is tried.
    changes: bool,
    /// Cost, clean exits, flows considered, poles and worst cell of the winner's created
    /// faces.
    pub(crate) created: Option<(f64, usize, usize, usize, f64)>,
    /// The selected border, which an odd rim's adaptation starts from.
    ring: Vec<usize>,
    /// An odd selected rim may take in one adjacent face to become even.
    adapt: bool,
    /// The selected border was offered and its adaptation has not been tried.
    adapt_due: bool,
    /// The disk `next_disk` returned last is the adapted selected border.
    adapted: bool,
    /// Why the odd selected rim could not be adapted, when it could not.
    unadapted: Option<Problem>,
}
impl RecoverySearch {
    fn take_owned(&mut self, minimal_only: bool) -> Result<Option<Candidate>, Problem> {
        while let Some((adding, delta)) = self
            .variants
            .next_with_pairs(&self.context.mesh.topology, minimal_only)?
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
            let regions = vec![(ring.clone(), faces.iter().copied().collect())];
            let images = match images::replacement(
                &self.context,
                regions,
                &self.constraints.maps,
                &self.budget,
            ) {
                Ok(i) => i,
                Err(Problem::Calculation(e)) => return Err(e.into()),
                Err(_) => continue,
            };
            if ring.len() % 2 != 0 && !selected {
                continue;
            }
            let replaced: BTreeSet<_> = images
                .iter()
                .flat_map(|(_, f, _, _)| f.iter().copied())
                .collect();
            let added = replaced.difference(&self.original).count();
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
    #[allow(clippy::too_many_arguments)]
    fn next_disk(
        &mut self,
        minimal_only: bool,
        options: &mut crate::disk_input::recovery::Options,
    ) -> Result<Option<PreparedDisk>, Problem> {
        let goal = options.goal.as_str();
        let density = options.density.is_some();
        let direct_quad = !density
            && options.guide.is_none()
            && matches!(options.mode.as_str(), "GRID" | "ADAPTIVE");
        loop {
            // Adaptation follows the selected border and precedes every border change.
            let adapted = std::mem::take(&mut self.adapt_due) && !minimal_only;
            let candidate = if adapted {
                match self.adapted_border() {
                    Ok(candidate) => candidate,
                    Err(e) if e.is_solve() => {
                        self.unadapted = Some(e);
                        continue;
                    }
                    Err(e) => return Err(e),
                }
            } else {
                let Some(candidate) = self.take_owned(minimal_only)? else {
                    break;
                };
                candidate
            };
            self.adapted = adapted;
            let (rim, faces, added, preserved, images) = &candidate;
            if let Some((factor, scan)) = options.density {
                let target = crate::density_inset::target_count(self.original.len(), factor, scan);
                let offset = *preserved as isize - *added as isize;
                options.density_footprint = Some((self.original.len(), offset));
                let copies = images
                    .iter()
                    .map(|im| im.1.as_slice())
                    .collect::<BTreeSet<_>>()
                    .len();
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
            let unchanged = unchanged || adapted;
            let seconds = self.budget.remaining().unwrap_or(5.) * 0.4;
            // The selected border of a fill keeps the whole deadline, as it does when
            // it is planned alone; candidates of a border search share it.
            let budget = if unchanged && self.selected_first {
                Budget::start(self.budget.remaining())
            } else {
                Budget::start(Some(if unchanged { seconds } else { seconds.min(1.) }))
            };
            let members: BTreeSet<_> = rim.iter().copied().collect();
            let masks: Vec<_> = images
                .iter()
                .filter_map(|(ring, _, mask, _)| {
                    (*mask != 0 && ring.iter().all(|v| members.contains(v))).then_some(*mask)
                })
                .collect();
            let prepared = (|| -> Result<_, Problem> {
                if goal == "ORIGINAL"
                    && let Some(reason) =
                        crate::disk_input::recovery::odd_refusal(rim.len(), goal, options)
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
                    &budget,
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
                    &budget,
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
                let folded = goal == "ORIGINAL"
                    && !missing
                    && options.flat_fallback
                    && !zero_area.is_empty();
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
                    direct_quad
                        && !flat
                        && goal == "ORIGINAL"
                        && rim.len() == 4
                        && !faces.is_empty(),
                    // A changed border takes in faces outside the selection. They are
                    // planned as part of the region, as the selected ones are.
                    Some(faces.iter().copied().collect()),
                    budget.remaining(),
                    Some(false),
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
                    None,
                )?;
                Ok(Some((conformed, disk, flat, folded, included, repaired)))
            })();
            match prepared {
                Ok(Some((rim, disk, flat, folded, included, repaired))) => {
                    return Ok(Some((
                        candidate,
                        rim,
                        disk,
                        flat,
                        folded,
                        included,
                        repaired,
                        budget.remaining(),
                    )));
                }
                Ok(None) => continue,
                Err(e) if e.is_solve() || matches!(e, Problem::Calculation(Error::Timeout)) => {
                    if unchanged && e.is_solve() {
                        self.unprepared = Some(e);
                    }
                    continue;
                }
                Err(e) => return Err(e),
            }
        }
        Ok(None)
    }
    /// The selected faces as the request's relaxation would leave them.
    fn relaxed_source(
        &self,
        py: Python<'_>,
        options: &crate::disk_input::recovery::Options,
    ) -> PyResult<Bar> {
        let faces: Vec<_> = self.original.iter().copied().collect();
        let mut bar: Bar = (Vec::new(), 0, 0, false, 0, false);
        if options.relax {
            let relaxed = crate::region_relax::run(
                &self.context,
                py,
                self.original_regions.clone(),
                Vec::new(),
                self.constraints.maps.clone(),
                true,
                "ORIGINAL",
                None,
                self.budget.remaining(),
            )?;
            bar = (
                relaxed.coordinates,
                relaxed.missed,
                relaxed.outside,
                relaxed.started,
                relaxed.conformed,
                false,
            );
        }
        if options.layers > 0 || options.move_boundary {
            let rim: Vec<_> = self
                .original_regions
                .iter()
                .flat_map(|(r, _)| r.iter().copied())
                .collect();
            let moved = report(
                py,
                py.detach(|| {
                    crate::disk_input::recovery::relaxed_surroundings(
                        &self.context,
                        &rim,
                        &faces,
                        &bar.0,
                        self.constraints.maps.clone(),
                        options.layers,
                        options.move_boundary,
                        options.tangent.unwrap_or(true),
                        &self.budget,
                    )
                }),
            )?;
            let mut positions: HashMap<_, _> = bar.0.drain(..).collect();
            positions.extend(moved);
            bar.0 = positions.into_iter().collect();
        }
        if !self.constraints.maps.is_empty() && !bar.0.is_empty() {
            report(
                py,
                py.detach(|| -> Result<(), Problem> {
                    let posed = self
                        .context
                        .with_mesh(&self.context.mesh.updated(&bar.0)?)?;
                    if !super::quality::mirrored_source(
                        &posed,
                        &self.original,
                        &self.constraints.maps,
                        &options.axes,
                        &self.budget,
                    )? {
                        return Err(Problem::message(
                            "The relaxed source does not keep the enabled symmetry.",
                        ));
                    }
                    Ok(())
                }),
            )?;
        }
        Ok(bar)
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
    pub(crate) fn new(
        ctx: &RegionContext,
        faces: BTreeSet<usize>,
        regions: Vec<(Vec<usize>, Vec<usize>)>,
        maps: crate::source_constraints::Maps,
        budget: Budget,
        original: bool,
        slots: Option<Vec<i32>>,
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
        let resolved = images::replacement(ctx, regions, &maps, &budget)?;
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
        let mut footprints = BTreeSet::new();
        let mut original_regions = Vec::new();
        for (ring, faces, _, _) in resolved {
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
            original_regions.push((ring, faces.into_iter().collect()));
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
            original_regions,
            common,
            variants,
            odd,
            ring,
            adapt: false,
            adapt_due: false,
            adapted: false,
            unadapted: None,
            self_masks,
            face_images: HashMap::new(),
            tried_deltas: BTreeSet::new(),
            budget,
            incumbent: None,
            unprepared: None,
            selected_first: false,
            changes: true,
            created: None,
        })
    }
}

struct Score {
    density: Option<(f64, usize)>,
    quality: f64,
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
    fingerprint: bool,
) -> Result<
    (
        crate::result_quality::Quality,
        crate::disk_input::recovery::GeometryKey,
    ),
    Problem,
> {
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
    let quality = super::quality::measure(context, scored.iter().copied().collect(), seconds)?;
    // Only the source comparison needs to detect geometrically identical layouts.
    let key = if fingerprint {
        geometry_key(context, scored.into_iter())
    } else {
        Default::default()
    };
    Ok((quality, key))
}

/// Faces as corner coordinates rotated to start at their smallest, so equal geometry
/// compares equal whatever the vertex numbering.
fn geometry_key(
    context: &RegionContext,
    faces: impl Iterator<Item = usize>,
) -> crate::disk_input::recovery::GeometryKey {
    faces
        .map(|face| {
            let mut corners: Vec<[u32; 3]> = context
                .corners(face)
                .iter()
                .map(|&v| context.point(v as usize).map(|x| (x + 0.).to_bits()))
                .collect();
            let first = (0..corners.len()).min_by_key(|&i| corners[i]).unwrap_or(0);
            corners.rotate_left(first);
            corners
        })
        .collect()
}

fn accept(
    incumbent: &mut Option<Score>,
    quality: crate::result_quality::Quality,
    density: Option<(f64, usize)>,
) -> bool {
    let mut previous = incumbent.as_ref().map(|score| score.quality);
    if let (Some(new), Some(old)) = (density, incumbent.as_ref().and_then(|score| score.density)) {
        match new.0.total_cmp(&old.0).then(new.1.cmp(&old.1)) {
            std::cmp::Ordering::Greater => return false,
            std::cmp::Ordering::Less => previous = None,
            std::cmp::Ordering::Equal => (),
        }
    }
    if let Some(quality) = quality.improved_cost(previous) {
        *incumbent = Some(Score { density, quality });
        true
    } else {
        false
    }
}

#[pymethods]
impl RecoverySearch {
    fn take(&mut self, py: Python<'_>, minimal_only: bool) -> PyResult<Option<Candidate>> {
        report(py, py.detach(|| self.take_owned(minimal_only)))
    }
    #[allow(clippy::too_many_arguments)]
    #[pyo3(signature=(mode,loops,goal,flat_fallback,partial,relax,spacing,automatic,guided,axes,layers,move_boundary,tangent,density,guide,selected_first=false,changes=true,relax_winner=false,compare_source=false,allow_tris=false,alt_density=false,adapt=false,density_area=None))]
    fn solve(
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
        compare_source: bool,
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
            trial_factor: 1.,
            relax_winner,
            inset: !alt_density,
            allow_tris,
            guide,
        };
        let mut winner = None;
        let mut limited = false;
        let mut assessed = 0;
        let start = std::time::Instant::now();
        let mut refinement_seconds = 1.;
        // The refusal of the selected border, reported when no border produced a fill.
        let mut refusal = None;
        let mut trials = 0;
        // Every family each disk tried, with the face count of the ones that fitted.
        let mut tried = Vec::new();
        // Distinct layouts compared with the selected source, and whether it was retained.
        let mut comparison = None;
        // The relaxed source a comparison measures against, computed when first needed.
        let mut bar: Option<Bar> = None;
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
        loop {
            let adapting = self.adapt_due && winner.is_none();
            if trials > 0 && !adapting && (!changes || selected_first && winner.is_some()) {
                break;
            }
            trials += 1;
            if winner.is_some() {
                let elapsed = start.elapsed().as_secs_f64();
                let close_count = self
                    .incumbent
                    .as_ref()
                    .and_then(|s| s.density)
                    .is_some_and(|(error, count)| error <= 0.005 * count as f64);
                let remaining = crate::budget::refinement_left(refinement_seconds)
                    .unwrap_or(refinement_seconds - elapsed);
                if close_count || elapsed / assessed as f64 >= remaining {
                    limited = true;
                    break;
                }
            }
            let trial = match py.detach(|| self.next_disk(winner.is_some(), &mut options)) {
                Ok(Some(t)) => t,
                Ok(None) => break,
                Err(Problem::Calculation(Error::Timeout)) => {
                    limited = true;
                    break;
                }
                Err(e) => return report(py, Err(e)),
            };
            let (
                (ring, faces, added, preserved, images),
                rim,
                disk,
                flat,
                folded,
                included,
                repaired,
                seconds,
            ) = trial;
            let offset = preserved as isize - added as isize;
            let original = self.original.len();
            let trial_budget = Budget::start(seconds);
            // The adapted border stands in for the selected one it replaces.
            let unchanged = added == 0 && preserved == 0 || self.adapted;
            let mixed = self.slots.as_ref().is_some_and(|slots| {
                faces
                    .windows(2)
                    .any(|pair| slots[pair[0]] != slots[pair[1]])
            });
            let contested = contested(&options, flat, false);
            let mut materials = None;
            let fitted = if mixed && (flat || options.goal != "ORIGINAL" || move_boundary) {
                Err(Problem::message(
                    "This material-preserving fill needs an unmoved Original Surface rim.",
                )
                .into())
            } else if mixed {
                let slots = self.slots.as_ref().unwrap();
                crate::disk_input::recovery::finish_materials(
                    &disk,
                    py,
                    &images,
                    &self.constraints.maps,
                    faces.iter().map(|&face| slots[face]).collect(),
                    &options,
                    allow_tris,
                    &trial_budget,
                )
                .map(|(finished, slots, used)| {
                    materials = Some((slots, used));
                    finished
                })
            } else if contested && !options.odd_density(&options.goal, ring.len()) {
                use crate::disk_input::recovery::{Compared, Finished, contest, source_comparison};
                let (source, common) = (&self.context, &self.common);
                // Each trial is measured as the border search measures its winner.
                let measure = |trial: &Finished, fingerprint| {
                    report(
                        py,
                        py.detach(|| {
                            if trial.moved.is_empty() {
                                return trial_quality(
                                    source,
                                    common,
                                    &trial.phase,
                                    None,
                                    fingerprint,
                                );
                            }
                            let moved = trial
                                .phase
                                .with_mesh(&trial.phase.mesh.updated(&trial.moved)?)?;
                            trial_quality(source, common, &moved, None, fingerprint)
                        }),
                    )
                };
                // A valid all-quad source is the bar an Auto or 1x replacement must beat.
                let before = rim.0.as_ref().map_or(source, |((ctx, ..), _)| ctx);
                let eligible = compare_source
                    && report(
                        py,
                        py.detach(|| -> Result<bool, Problem> {
                            let maps = &self.constraints.maps;
                            if maps.is_empty() {
                                super::quality::eligible_quads(
                                    before,
                                    faces.clone(),
                                    true,
                                    &trial_budget,
                                )
                            } else {
                                Ok(unchanged
                                    && self
                                        .faces
                                        .iter()
                                        .all(|&f| source.flags.selected_faces[f] != 0)
                                    && super::quality::mirrored_source(
                                        source,
                                        &self.original,
                                        maps,
                                        &options.axes,
                                        &trial_budget,
                                    )?
                                    && super::quality::eligible_quads(
                                        source,
                                        self.original.iter().copied().collect(),
                                        false,
                                        &trial_budget,
                                    )?)
                            }
                        }),
                    )?;
                if eligible
                    && bar.is_none()
                    && (options.relax || options.layers > 0 || options.move_boundary)
                {
                    // A refused relaxation leaves the selected source as the bar.
                    bar = Some(match self.relaxed_source(py, &options) {
                        Ok(relaxed) => relaxed,
                        Err(e)
                            if e.is_instance_of::<crate::errors::SolveError>(py)
                                || e.is_instance_of::<pyo3::exceptions::PyTimeoutError>(py) =>
                        {
                            (Vec::new(), 0, 0, false, 0, true)
                        }
                        Err(e) => return Err(e),
                    });
                }
                let baseline: &[(usize, crate::Point)] = bar.as_ref().map_or(&[], |b| &b.0);
                let baseline = if eligible {
                    report(
                        py,
                        py.detach(|| -> Result<_, Problem> {
                            let rows: Vec<_> = common.iter().copied().collect();
                            // With Relax Interior, surroundings or Relax Boundary the bar is
                            // the source as those would leave it, not as selected.
                            let relaxed;
                            let source = if baseline.is_empty() {
                                before
                            } else {
                                relaxed = before.with_mesh(&before.mesh.updated(baseline)?)?;
                                &relaxed
                            };
                            let cost = super::quality::measure(source, rows.clone(), None)?.cost();
                            Ok(cost
                                .is_finite()
                                .then(|| (cost, geometry_key(source, rows.into_iter()))))
                        }),
                    )?
                } else {
                    None
                };
                if let Some(baseline) = baseline {
                    match source_comparison(
                        &disk,
                        py,
                        &images,
                        &self.constraints.maps,
                        &options,
                        baseline,
                        &mut |trial| measure(trial, true),
                        &mut tried,
                        &trial_budget,
                    ) {
                        Ok(Compared::Filled(finished, count)) => {
                            comparison = Some((count, false, original));
                            Ok(*finished)
                        }
                        Ok(Compared::Retained(count, cut)) => {
                            // A changed border whose own faces already serve is no change.
                            if !unchanged {
                                continue;
                            }
                            comparison = Some((count, true, original));
                            limited |= cut;
                            break;
                        }
                        Err(e) => Err(e),
                    }
                } else {
                    let mut score =
                        |trial: &Finished| measure(trial, false).map(|(quality, _)| quality);
                    contest(
                        &disk,
                        py,
                        &images,
                        &self.constraints.maps,
                        &options,
                        density_area,
                        &mut score,
                        &mut tried,
                        &trial_budget,
                    )
                    .map(|(finished, _)| finished)
                }
            } else {
                crate::disk_input::recovery::finish(
                    disk,
                    py,
                    images,
                    self.constraints.maps.clone(),
                    &options,
                    flat,
                    &trial_budget,
                )
            };
            let finished = match fitted {
                Ok(result) => result,
                Err(e) if e.skip_candidate(py) => {
                    if unchanged && !e.timed_out(py) {
                        refusal = Some(e.exception(py).into_value(py).into_any());
                    }
                    continue;
                }
                Err(e) => return Err(e.exception(py)),
            };
            let phase = &finished.phase;
            let final_phase;
            let scored = if finished.moved.is_empty() {
                phase
            } else {
                final_phase = phase.with_mesh(&phase.mesh.updated(&finished.moved)?)?;
                &final_phase
            };
            let density_stats = if let Some((factor, scan)) = density {
                let origin = phase.origin.as_ref().unwrap();
                let created: Vec<_> = origin
                    .created
                    .iter()
                    .flatten()
                    .map(|&v| v as usize)
                    .collect();
                let made = created.len() as isize + offset;
                if made <= 0 {
                    continue;
                }
                let station = made as f64 / original as f64;
                if crate::density_inset::density_distance(station, factor, scan).is_none() {
                    continue;
                }
                let before = rim.0.as_ref().map_or(&self.context, |((ctx, ..), _)| ctx);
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
                    crate::density_inset::region_sizes(ctx, faces, &HashMap::new(), factor < 1.)
                };
                let (source_sizes, filled_sizes) =
                    (sizes(before, &replaced)?, sizes(scored, &created)?);
                if let Some(reason) = crate::density_inset::coarsening(
                    options.inset,
                    factor,
                    source_sizes,
                    filled_sizes,
                ) {
                    if unchanged {
                        let problem = Problem::Refused(reason, None);
                        refusal = Some(problem.exception(py).into_value(py).into_any());
                    }
                    continue;
                }
                Some((
                    source_sizes,
                    filled_sizes,
                    original,
                    made as usize,
                    (minimum as isize + offset).max(0) as usize,
                ))
            } else {
                None
            };
            assessed += 1;
            let target = density
                .zip(density_stats)
                .map(|((factor, _), (_, _, _, made, _))| (original as f64 * factor, made));
            if self.assess(py, scored, None, target)?.1 {
                {
                    refinement_seconds = if scored
                        .origin
                        .as_ref()
                        .unwrap()
                        .created
                        .iter()
                        .flatten()
                        .any(|&face| crate::explore::distorted_face(&scored.mesh, face as usize))
                    {
                        2.
                    } else {
                        1.
                    };
                }
                winner = Some((
                    rim,
                    finished,
                    (added, preserved, included, repaired, flat, folded),
                    density_stats,
                    materials,
                ));
            }
        }
        // A Density walk ranks its stops by the faces each fill created.
        self.created = match &winner {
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
                    let created = origin
                        .created
                        .iter()
                        .zip(&finished.records)
                        .filter(|(_, record)| record.7)
                        .flat_map(|(rows, _)| rows.iter().map(|&face| face as usize))
                        .collect();
                    let quality = super::quality::measure(phase, created, None)?;
                    Ok((
                        quality.cost(),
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
                    Family::Plane => "plane",
                    Family::Developed => "developed",
                    Family::Planned => "planned",
                    Family::FaceInsets => "face_insets",
                };
                (name, faces)
            })
            .collect();
        Ok((
            result, limited, assessed, refusal, tried, comparison, materials, bar,
        ))
    }
    #[pyo3(signature = (context, seconds, density = None))]
    fn assess(
        &mut self,
        py: Python<'_>,
        context: &RegionContext,
        seconds: Option<f64>,
        density: Option<(f64, usize)>,
    ) -> PyResult<(crate::result_quality::QualityRows, bool)> {
        if density.is_some_and(|(target, count)| !target.is_finite() || target <= 0. || count == 0)
        {
            return Err(Error::Invalid("Invalid border recovery density target").into());
        }
        let density = density.map(|(target, count)| ((count as f64 - target).abs(), count));
        report(
            py,
            py.detach(|| {
                let quality =
                    trial_quality(&self.context, &self.common, context, seconds, false)?.0;
                let accepted = accept(&mut self.incumbent, quality, density);
                Ok((quality.rows(), accepted))
            }),
        )
    }
}

/// The chosen target with its finished search, whether the walk reached a known
/// station, the targets tried, the refusals met, whether a trial was time-limited, and
/// the fixed-border density bound the trials established.
pub(crate) type Browsed = (
    Option<(f64, Solved)>,
    bool,
    Vec<f64>,
    Vec<(String, u8)>,
    bool,
    f64,
    bool,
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
    let shared = Budget::start(deadline.remaining()).with_stop(&stop);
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
            let budget = shared.clone().with_stop(&stop);
            workers.handles.push(scope.spawn(move || {
                let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                    Python::attach(|py| {
                        crate::budget::with_search_stop(stop, || {
                            crate::budget::with_surface_tolerance(budget.surface_tolerance, || {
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

/// Whether a fit could be the walk's stop: inside the interval and past the station in
/// the requested direction. Only such a fit starts the other targets' refinement window.
fn stops_at(fitted: f64, (lo, hi): (f64, f64), station: f64, scan: i32) -> bool {
    lo <= fitted
        && fitted < hi
        && crate::density_inset::density_distance(fitted, station, scan).is_some()
}

/// How each disk is planned: mode, loops, goal, Flat fallback, Relax Interior, coarseness,
/// automatic coarseness and guided search.
pub(crate) type FillPlan = (String, Option<usize>, String, bool, bool, usize, bool, bool);
/// How a fill is finished and searched: seam axes, surrounding layers, Relax Boundary,
/// tangent surroundings, border changes, winner-only smoothing and
/// Allow Tris.
pub(crate) type FillFinish = (Vec<usize>, usize, bool, Option<bool>, bool, bool, bool);

/// One Denser or Looser step: walk the density intervals from `station`, run a whole
/// fill search at each target the walk asks for, score its created faces and return the
/// search of the stop the walk settles on.
///
/// Each target gets a new search without the ordinary refinement window and the whole
/// remaining budget. A refusal finishes that target. The fixed-border bound holds only while every trial keeps
/// the selected border (`fixed_border`).
#[allow(clippy::too_many_arguments)]
pub(crate) fn browse(
    ctx: &RegionContext,
    py: Python<'_>,
    browser: &mut crate::density_inset::DensityBrowser,
    faces: BTreeSet<usize>,
    regions: Vec<(Vec<usize>, Vec<usize>)>,
    maps: crate::source_constraints::Maps,
    slots: Option<Vec<i32>>,
    (station, scan, known): (f64, i32, Option<f64>),
    (fixed_border, floor): (bool, f64),
    seconds: Option<f64>,
    plan: FillPlan,
    finish: FillFinish,
    compare_at_one: bool,
    adapt: bool,
    guide: Option<crate::surface_projector::SurfaceProjector>,
    density_area: Option<f64>,
) -> PyResult<Browsed> {
    let (mode, loops, goal, flat_fallback, relax, spacing, automatic, guided) = plan;
    let (axes, layers, move_boundary, tangent, changes, relax_winner, allow_tris) = finish;
    let deadline = Budget::start(seconds);
    let mut tried = Vec::new();
    let mut refusals = Vec::new();
    let mut limited = false;
    let mut minimum = 0f64;
    let mut offers: Vec<(f64, Solved)> = Vec::new();
    let mut interval = (0., 0.);
    // A target's search, its created-face quality and whether its budget ran out.
    type Searched = (Solved, Option<(f64, usize, usize, usize, f64)>, bool);
    let run = |py: Python<'_>, target: f64, budget: Budget| -> PyResult<Searched> {
        let mut search = report(
            py,
            py.detach(|| {
                RecoverySearch::new(
                    ctx,
                    faces.clone(),
                    regions.clone(),
                    maps.clone(),
                    budget.clone(),
                    true,
                    slots.clone(),
                )
            }),
        )?;
        let solved = crate::budget::without_refinement(|| {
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
                compare_at_one && target == 1.,
                allow_tris,
                false,
                adapt,
                density_area,
            )
        })?;
        Ok((solved, search.created, budget.expired()))
    };
    // Faces made per replaced face by a target's winner, when it has created faces.
    let fitted = |(solved, created, _): &Searched| {
        let (_, _, original, made, _) = solved.0.as_ref()?.6?;
        (created.is_some() && original != 0).then(|| made as f64 / original as f64)
    };
    let mut assess = |target: f64,
                      lo: f64,
                      hi: f64,
                      (solved, created, expired): Searched|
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
            if solved.5.is_some_and(|(_, retained, _)| retained) {
                // The selected faces already serve this target; there is nothing to offer.
                limited |= solved.1 && !windowed;
                if fixed_border {
                    minimum = floor;
                }
                return Ok((None, !solved.1, minimum));
            }
            if windowed {
                return Ok((None, false, minimum));
            }
            if expired || solved.3.is_some() && solved.1 && changes {
                return Err(Error::Timeout.into());
            }
            refusals.push(match &solved.3 {
                Some(error) => {
                    let error = PyErr::from_value(error.bind(py).clone());
                    (
                        error.value(py).str()?.to_string(),
                        crate::errors::reasons(py, &error),
                    )
                }
                None => ("No border produced a valid fill.".into(), 0),
            });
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
        let fitted = made as f64 / original as f64;
        if !(lo <= fitted && fitted < hi) {
            return Ok((None, !cut, minimum));
        }
        offers.push((target, solved));
        Ok((
            Some((fitted, cost, exits, considered, poles)),
            !cut,
            minimum,
        ))
    };
    let mut trial = |targets: &[f64], lo: f64, hi: f64, needed: &crate::density_inset::Needed| {
        let window = |searched: &Searched| {
            let fits =
                fitted(searched).is_some_and(|fitted| stops_at(fitted, (lo, hi), station, scan));
            fits.then(|| crate::budget::refinement_window(searched.1.map_or(0., |c| c.4)))
        };
        concurrent_trials(
            py,
            &deadline,
            targets,
            needed,
            &run,
            window,
            |index, searched| assess(targets[index], lo, hi, searched),
        )
    };
    let (target, bounded, timed_out) =
        match browser.walk_owned(py, station, scan, known, &mut trial) {
            Ok(result) => result,
            Err(error) if error.is_instance_of::<pyo3::exceptions::PyTimeoutError>(py) => {
                return Ok((None, false, tried, refusals, true, minimum, true));
            }
            Err(error) => return Err(error),
        };
    let chosen = target
        .and_then(|target| offers.iter().position(|(offered, _)| *offered == target))
        .map(|index| offers.swap_remove(index));
    Ok((
        chosen,
        bounded,
        tried,
        refusals,
        limited || timed_out,
        minimum,
        false,
    ))
}
/// The chosen target with its finished band, whether the walk reached a known station,
/// the targets tried, the refusals met, whether a trial was time-limited, and the
/// fixed-rim density bound.
pub(crate) type BandBrowsed = (
    Option<(f64, crate::disk_input::recovery::BandFill)>,
    bool,
    Vec<f64>,
    Vec<(String, u8)>,
    bool,
    f64,
    bool,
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
    allow_tris: bool,
    relax: bool,
    layers: usize,
    tangent: bool,
    maps: crate::source_constraints::Maps,
    (station, scan, known): (f64, i32, Option<f64>),
    (fixed_border, floor): (bool, f64),
    images: Option<(usize, usize)>,
    seconds: Option<f64>,
) -> PyResult<BandBrowsed> {
    let deadline = Budget::start(seconds);
    let rim: usize = band.0.iter().map(Vec::len).sum();
    let mut tried = Vec::new();
    let mut refusals = Vec::new();
    let mut minimum = 0f64;
    let mut offers = Vec::new();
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
        let finished = match crate::disk_input::recovery::band_finished(
            ctx,
            py,
            band.clone(),
            copies.clone(),
            initial.clone(),
            masks.clone(),
            density,
            allow_tris,
            true,
            0,
            relax,
            layers,
            tangent,
            maps.clone(),
            Some((target < 1., target)),
            &budget,
        ) {
            Ok(finished) => finished,
            // A refusal is a finished answer for this target.
            Err(e) if e.is_instance_of::<crate::errors::SolveError>(py) => {
                return Ok((Err(e), None, budget.expired()));
            }
            Err(e) => return Err(e),
        };
        let (phase, moved, records, ..) = &finished;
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
            Some((
                created.len(),
                (
                    quality.cost(),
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
        let (phase, moved, records, sizes, cut) = match finished {
            Ok(finished) => finished,
            Err(e) => {
                refusals.push((
                    e.value(py).str()?.to_string(),
                    crate::errors::reasons(py, &e),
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
        if !(lo <= fitted && fitted < hi) {
            return Ok((None, !cut, minimum));
        }
        offers.push((
            target,
            (
                crate::mesh_input::shared_composition(&phase)?,
                moved,
                records,
                sizes,
                cut,
            ),
        ));
        Ok((
            Some((fitted, cost, exits, considered, poles)),
            !cut,
            minimum,
        ))
    };
    let mut trial = |targets: &[f64], lo: f64, hi: f64, needed: &crate::density_inset::Needed| {
        let window = |(finished, quality, _): &Banded| {
            let (Ok(finished), Some((created, quality))) = (finished, quality) else {
                return None;
            };
            stops_at(fitted(finished, *created), (lo, hi), station, scan)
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
        match browser.walk_owned(py, station, scan, known, &mut trial) {
            Ok(result) => result,
            Err(error) if error.is_instance_of::<pyo3::exceptions::PyTimeoutError>(py) => {
                return Ok((None, false, tried, refusals, true, minimum, true));
            }
            Err(error) => return Err(error),
        };
    let chosen = target
        .and_then(|target| offers.iter().position(|(offered, _)| *offered == target))
        .map(|index| offers.swap_remove(index));
    Ok((
        chosen,
        bounded,
        tried,
        refusals,
        limited || timed_out,
        minimum,
        false,
    ))
}
#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn density_precedes_geometry_and_equal_counts_use_geometry() {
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
        };
        let mut incumbent = None;
        assert!(accept(&mut incumbent, quality(0.1), Some((5., 85))));
        assert!(accept(&mut incumbent, quality(1.), Some((1., 79))));
        assert!(!accept(&mut incumbent, quality(0.1), Some((1., 81))));
        assert!(accept(&mut incumbent, quality(0.9), Some((1., 79))));
        assert!(!accept(&mut incumbent, quality(1.), Some((1., 79))));
        assert!(!accept(&mut incumbent, quality(f64::NAN), Some((0., 80))));
    }
}
