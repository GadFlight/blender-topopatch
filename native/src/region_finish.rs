// SPDX-License-Identifier: CC0-1.0
//! The finishing stage of a fill the operator publishes: Relax Interior on the composed
//! fill, the fold, Surface Fit Target and concentrated-refinement refusals, the
//! mirror-plane check and the comparison with the operator's previous result. A fill
//! request runs it after its stage (`region_fill.rs`), Adjust Last Operation after reusing
//! a retained fill (`refinish_fill`, `finish_fill`). Python Code Only makes the same
//! decisions in `batch_rebuild.smooth_publication`, `patch_operator.PatchOperation.execute`
//! and `recovery.RecoverySession.allow_publication`.
use super::{Problem, RegionContext, quality, untangle};
use crate::Position;
use crate::candidate_audit::Part;
use crate::disk_input::ComposedFit;
use crate::face_checks::FOLDED_FILL;
use crate::unfold::{self, GuidedFaces};
use crate::{Point, budget::Budget, errors::Error, result_quality::Quality};
use pyo3::prelude::*;
use std::collections::{BTreeMap, BTreeSet, HashMap};

use crate::density_inset::{FaceCounts, PhysicalFit, SizeChange};

/// A Density request's station scale, evaluated target and reference area.
#[pyclass(frozen, get_all, skip_from_py_object, module = "_analysis")]
#[derive(Clone, Copy, Debug, PartialEq, FromPyObject)]
pub(crate) struct DensityReference {
    pub scale: f64,
    pub target: f64,
    pub area: f64,
}

pub use crate::disk_input::{GapExcess, SurfaceFit};

const WORSENED: &str = "The retained fill would worsen a crossing with an unselected face.";
const FIT_EXCEEDED: &str = "The smoothed fill would exceed the Surface Fit Target.";
const FOLD_RELAXATION: &str = "The smoothed fill would fold where the surface is smooth.";
pub(crate) const CONCENTRATED: &str = "The fill would concentrate the extra faces in too little of the patch to achieve the requested density across it.";
const PLANE: &str = "A face in the generated layout spans an enabled mirror plane. Faces Across Mirror Plane in Allowances permits faces to span it.";

/// What the operator asks of the fill it publishes (`batch_rebuild.Finishing`).
#[derive(Clone, Default, FromPyObject)]
#[pyo3(from_item_all)]
pub(crate) struct FinishRequest {
    /// Relax Interior.
    pub relax_interior: bool,
    /// A Density scan of Inset Density refuses refinement concentrated in a small area.
    pub concentrated: bool,
    /// The seam axes no published face may span.
    pub plane_axes: Vec<usize>,
    pub seam_axes: Vec<usize>,
    /// Measure the result's quality for the operator's history.
    pub measure: bool,
    /// Compare it with the cost of the previous result of the same request, `incumbent`
    /// (`None`: that result could not be measured), and with how far it missed the Surface
    /// Fit Target.
    pub compare: bool,
    pub incumbent: Option<f64>,
    pub incumbent_excess: f64,
}

/// The finished fill's measurements and verdicts. `moved` holds the positions Relax
/// Interior gave the composed fill; the caller publishes them with its own.
#[pyclass(frozen, module = "_analysis")]
#[derive(Default)]
pub(crate) struct Finish {
    pub generation: crate::candidate_audit::Evidence,
    pub review: crate::candidate_audit::Evidence,
    pub moved: Vec<Position>,
    /// Why Relax Interior moved nothing.
    #[pyo3(get)]
    pub relaxation: Option<String>,
    /// How many vertices finishing moved to remove a sharp fold.
    #[pyo3(get)]
    pub unfolded: usize,
    /// The published fill's surface fit.
    pub surface: SurfaceFit,
    #[pyo3(get)]
    pub density_reference: Option<DensityReference>,
    pub density_match: Option<PhysicalFit>,
    /// A refusal of the finished fill.
    #[pyo3(get)]
    pub refusal: Option<String>,
    /// For a fold refusal, the source vertices nearest the folded corners: each corner
    /// itself when it is an existing vertex, otherwise the closest fixed one.
    #[pyo3(get)]
    pub fold_vertices: Vec<usize>,
    /// A face spans a protected mirror plane.
    #[pyo3(get)]
    pub plane: Option<String>,
    /// The fill as the search left it, before Relax Interior: no comparison reads the polish.
    pub quality: Option<Quality>,
    pub rank: Option<crate::fill_score::Rank>,
    /// Whether the fill replaces the previous result.
    #[pyo3(get)]
    pub improves: bool,
}

#[pymethods]
impl Finish {
    #[getter]
    fn generation(&self) -> crate::py_base::Evidence {
        crate::py_base::Evidence(self.generation.clone())
    }
    #[getter]
    fn review(&self) -> crate::py_base::Evidence {
        crate::py_base::Evidence(self.review.clone())
    }
    #[getter]
    fn quality(&self) -> Option<crate::result_quality::PyQuality> {
        self.quality.map(Into::into)
    }
    /// The finished fill's score.
    #[getter]
    fn cost(&self) -> Option<f64> {
        self.rank.map(|rank| rank.cost)
    }
    /// How far the finished fill missed the Surface Fit Target (`fill_score::Fit::excess`).
    #[getter]
    fn excess(&self) -> f64 {
        self.rank.map_or(0., |rank| rank.fit.excess)
    }
    #[getter]
    fn moved(&self) -> Vec<crate::py_base::PyPosition> {
        crate::py_base::to_python(&self.moved)
    }
    #[getter]
    fn surface(&self) -> PySurfaceFit {
        self.surface.into()
    }
    #[getter]
    fn density_match(&self) -> Option<crate::py_fill::PyPhysicalFit> {
        self.density_match.map(Into::into)
    }
}

/// A Density request's measurements of the finished fill: its reference, and the face
/// counts and sizes of each fill it is made of. Python Code Only holds the same record
/// (`batch_rebuild.RetainedDensity`).
#[derive(FromPyObject)]
pub(crate) struct DensityCheck {
    pub reference: DensityReference,
    #[pyo3(from_py_with = crate::py_fill::face_counts)]
    pub counts: Vec<FaceCounts>,
    #[pyo3(from_py_with = crate::py_fill::size_changes)]
    pub sizes: Vec<SizeChange>,
}

impl DensityCheck {
    /// The requested face count for the faces replaced, and the count made.
    fn goal(&self) -> Option<crate::region_context::recovery::DensityGoal> {
        let original: usize = self.counts.iter().map(|c| c.original).sum();
        let made: usize = self.counts.iter().map(|c| c.made).sum();
        let DensityReference { scale, target, .. } = self.reference;
        (original > 0 && made > 0).then(|| crate::region_context::recovery::DensityGoal {
            target: original as f64 * target / scale,
            made,
        })
    }
}

/// A composed fill to finish: `phase` carries its composition, `moved` the positions
/// published on top of it. Each record lists its donor faces on `source`, the material
/// slots of its created faces and whether it is the user's copy.
pub(crate) struct Finishing<'a> {
    pub source: &'a RegionContext,
    pub phase: &'a RegionContext,
    pub moved: Vec<Position>,
    pub records: Vec<super::fill::FinishRecord>,
    /// The fit the search measured on the fill with `moved` applied.
    pub surface: SurfaceFit,
    /// Border faces it added or kept.
    pub allowances: usize,
    pub density: Option<DensityCheck>,
}

impl Finishing<'_> {
    /// The fit with `moved` published. It belongs to publication, so no search deadline
    /// applies.
    fn measured(&self, moved: &[Position], budget: &Budget) -> Result<ComposedFit, Error> {
        let placed = self.phase.with_mesh(&self.phase.mesh.updated(moved)?)?;
        self.fit(&placed, &budget.publication())
    }

    fn fit(&self, placed: &RegionContext, budget: &Budget) -> Result<ComposedFit, Error> {
        let origin = self
            .phase
            .origin
            .as_ref()
            .ok_or(Error::Invalid("A finished fill has no composition"))?;
        crate::disk_input::composed_fit_excess(
            self.source,
            placed,
            origin
                .created
                .iter()
                .zip(&self.records)
                .map(|(created, record)| crate::row_source::FitRegion {
                    donors: record.donors.clone(),
                    created: created.iter().map(|&f| f as usize).collect(),
                }),
            budget,
        )
    }
}

/// A retained fill to finish again for Adjust Last Operation, as Python holds it
/// (`batch_rebuild.retained_finish`): the request, each record's donor faces, material
/// slots and selection, its border faces added or kept, and the Density measurements its fill
/// reported.
#[derive(FromPyObject)]
#[pyo3(from_item_all)]
pub(crate) struct Retained {
    #[pyo3(from_py_with = crate::py_base::extract_evidence)]
    pub evidence: Option<crate::candidate_audit::Evidence>,
    pub request: FinishRequest,
    pub donors: Vec<BTreeSet<usize>>,
    pub slots: Vec<Option<Vec<i32>>>,
    pub selected: Vec<bool>,
    pub allowances: usize,
    pub density: Option<DensityCheck>,
}

impl Retained {
    /// Finish the retained fill composed on `phase` from `source`, published with `moved`.
    pub(crate) fn finish(
        self,
        source: &RegionContext,
        phase: &RegionContext,
        moved: Vec<Position>,
        budget: &Budget,
    ) -> Result<Finish, Problem> {
        if self.donors.len() != self.slots.len() || self.donors.len() != self.selected.len() {
            return Err(Error::Invalid("Invalid retained fill records").into());
        }
        let records = self
            .donors
            .into_iter()
            .zip(self.slots)
            .zip(self.selected)
            .map(|((donors, slots), selected)| super::fill::FinishRecord {
                donors,
                slots,
                selected,
            })
            .collect();
        let mut positions = moved.clone();
        let fill = Finishing {
            source,
            phase,
            moved,
            records,
            // Relaxing the surroundings again can have moved the rim since any earlier
            // measurement.
            surface: SurfaceFit::Unmeasured,
            allowances: self.allowances,
            density: self.density,
        };
        let mut result = finish(fill, &self.request, budget)?;
        positions.extend_from_slice(&result.moved);
        result.record(
            phase,
            &positions,
            self.evidence.unwrap_or_default(),
            &[],
            budget,
        );
        Ok(result)
    }
}

/// Finish a composed fill. Only an internal failure is an error; every finding is
/// reported in the returned `Finish`.
pub(crate) fn finish(
    mut fill: Finishing<'_>,
    request: &FinishRequest,
    budget: &Budget,
) -> Result<Finish, Problem> {
    let origin = fill
        .phase
        .origin
        .as_ref()
        .ok_or(Error::Invalid("A finished fill has no composition"))?;
    let faces = fill.source.flags.hidden.faces.len();
    if origin.created.len() != fill.records.len()
        || fill
            .records
            .iter()
            .any(|record| record.donors.last().is_some_and(|&f| f >= faces))
        || request
            .plane_axes
            .iter()
            .chain(&request.seam_axes)
            .any(|&axis| axis >= 3)
    {
        return Err(
            Error::Invalid("A finished fill's records do not match its composition").into(),
        );
    }
    let mut result = Finish {
        improves: true,
        ..Finish::default()
    };
    let mut surface = fill.surface;
    let mut moved = fill.moved.clone();
    // The search ended before it measured the fill, or nothing had: publication work, which
    // the search deadline does not limit.
    if surface == SurfaceFit::Unmeasured {
        surface = SurfaceFit::Measured(fill.measured(&moved, budget)?);
    }
    // Earlier stages only rank a fold; any search effort refuses a finished fill that
    // still folds where its source is smooth.
    if !surface.unfolded() {
        // The repair's rounds bound it.
        let review = Budget::start(None);
        if let Some(changed) = unfold(&fill, origin, &moved, request, &review)? {
            let mut after = moved.clone();
            after.extend(changed.iter().copied());
            let fit = fill.measured(&after, budget)?;
            if !fit.folded {
                moved = after;
                result.unfolded = changed.len();
                result.moved = changed;
                surface = SurfaceFit::Measured(fit);
            }
        }
    }
    // Relax Interior only polishes a fill that would be published without it, and comparisons
    // read the fill as it was before that.
    let searched = surface;
    fill.moved.clone_from(&moved);
    let accepted = surface.unfolded() || budget.allow_folds;
    if request.relax_interior && accepted {
        match smooth(&fill, origin, request, &budget.publication()) {
            Ok(Ok(SmoothedInterior {
                interior: smoothed,
                fit: measured,
            })) => {
                moved.extend(smoothed.iter().copied());
                // Every free vertex, so those the fold repair moved too.
                result.moved = smoothed;
                if let Some(measured) = measured {
                    surface = SurfaceFit::Measured(measured);
                }
            }
            Ok(Err(refusal)) => result.relaxation = Some(refusal),
            Err(error) => return Err(error),
        }
    }
    result.surface = surface;
    if !accepted {
        result.refusal = Some(FOLDED_FILL.into());
        result.fold_vertices = fold_sources(&fill, origin, &moved, request, &Budget::start(None))?;
    }
    let positions: HashMap<usize, Point> = moved.iter().copied().collect();
    let point = |v: usize| {
        positions
            .get(&v)
            .copied()
            .unwrap_or_else(|| fill.phase.point(v))
    };
    let created: BTreeSet<usize> = origin
        .created
        .iter()
        .flatten()
        .map(|&f| f as usize)
        .collect();
    result.density_reference = fill.density.as_ref().map(|density| density.reference);
    if result.refusal.is_none()
        && let Some(density) = &fill.density
    {
        let DensityReference { target, area, .. } = density.reference;
        // Measured before Relax Interior, which must not decide whether a fill is published.
        let searched: HashMap<usize, Point> = fill.moved.iter().copied().collect();
        // Search may have used its full allowance. Finish the winner's required
        // measurements; only an enclosing search's stop, when one exists, cancels them.
        result.density_match = crate::density_inset::physical_fit(
            fill.phase,
            created.iter().copied(),
            area / target,
            &|v| {
                searched
                    .get(&v)
                    .copied()
                    .unwrap_or_else(|| fill.phase.point(v))
            },
            &Budget::start(None),
        )?;
        if request.concentrated
            && concentrated(result.density_match, &density.counts, &density.sizes)
        {
            result.refusal = Some(CONCENTRATED.into());
        }
    }
    if result.refusal.is_some() {
        return Ok(result);
    }
    let limit = crate::reflection::MIRROR_DISTANCE as f32;
    // A band keeps its rim positions, so its captured pairs decide what lies on the plane.
    let on_seam = |v: usize, axis: usize| {
        origin.band_maps.as_ref().is_some_and(|maps| {
            // Created vertices have no source row.
            origin.originals.get(v).source().is_some_and(|row| {
                maps.iter()
                    .any(|crate::region_context::AxisMap { axis: other, map }| {
                        *other == axis && map.get(row) == crate::row_case::Mirrored::Partner(row)
                    })
            })
        })
    };
    if !request.plane_axes.is_empty()
        && created.iter().any(|&f| {
            request.plane_axes.iter().any(|&axis| {
                let values = fill.phase.corners(f).iter().map(|&v| {
                    let v = v as usize;
                    if on_seam(v, axis) { 0. } else { point(v)[axis] }
                });
                let (low, high) = values.fold((f32::INFINITY, f32::NEG_INFINITY), |(l, h), x| {
                    (l.min(x), h.max(x))
                });
                low < -limit && high > limit
            })
        })
    {
        result.plane = Some(PLANE.into());
        return Ok(result);
    }
    if request.measure {
        let finished = fill
            .phase
            .with_mesh(&fill.phase.mesh.updated(&fill.moved)?)?;
        let chosen: Vec<usize> = origin
            .created
            .iter()
            .zip(&fill.records)
            .filter(|(_, record)| record.selected)
            .flat_map(|(faces, _)| faces.iter().map(|&f| f as usize))
            .collect();
        if !chosen.is_empty() {
            let measured = quality::measure(&finished, chosen, None)?;
            let goal = fill.density.as_ref().and_then(DensityCheck::goal);
            let rank = crate::fill_score::Rank::measured(
                crate::fill_score::Request::density(goal.map(|goal| goal.target)),
                crate::fill_score::Measures {
                    faces: goal.map_or(measured.faces, |goal| goal.made),
                    ..measured.measures(
                        crate::fill_score::Fit::within(searched.rank().excess),
                        Some(searched.source_gap().unwrap_or(0.)),
                        fill.allowances,
                    )
                },
                budget,
            );
            result.quality = Some(measured);
            result.rank = Some(rank);
            if request.compare {
                result.improves = request.incumbent.is_some_and(|incumbent| {
                    let gained = request.incumbent_excess - rank.fit.excess;
                    if gained.abs() > 1e-6 {
                        gained > 0.
                    } else {
                        Quality::improved_cost(rank.cost, Some(incumbent)).is_some()
                    }
                });
            }
        }
    }
    Ok(result)
}

impl Finish {
    pub(crate) fn record(
        &mut self,
        phase: &RegionContext,
        moved: &[Position],
        generation: crate::candidate_audit::Evidence,
        labels: &[i32],
        budget: &Budget,
    ) {
        let mut key = vec![
            Part::new("refused", f64::from(self.refusal.is_some())),
            Part::new("not_improved", f64::from(!self.improves)),
        ];
        let mut terms = vec![
            Part::new("relaxed", f64::from(!self.moved.is_empty())),
            Part::new("measured", f64::from(self.quality.is_some())),
            // The fold judgement and its repair: vertices the repair moved, and the
            // vertices a remaining fold is reported at.
            Part::new("unfolded", self.unfolded as f64),
            Part::new("fold_vertices", self.fold_vertices.len() as f64),
        ];
        if let Some((quality, rank)) = self.quality.zip(self.rank) {
            key.push(Part::new("total", rank.cost));
            terms.extend(
                crate::candidate_audit::Score::ranked(rank)
                    .terms
                    .iter()
                    .copied(),
            );
            terms.extend([
                Part::new("poles", quality.poles as f64),
                Part::new("exits", quality.exits as f64),
                Part::new("helical", quality.helical as f64),
            ]);
        }
        let score = crate::candidate_audit::Score::new(
            budget,
            self.rank.and_then(|rank| rank.request.faces),
            terms,
            crate::candidate_audit::Key::new(key),
        );
        let journal = &budget.journal;
        let parents = generation.0.iter().cloned();
        let review =
            phase.record_placement(journal, moved, "publication review", score, labels, parents);
        self.generation = generation;
        self.review = crate::candidate_audit::Evidence([review].into());
    }
}

/// Whether a Density step's fill concentrates its extra faces in too little of the patch.
/// The walks apply it to each stop and publication to the finished fill. `unit_area` is
/// the surroundings' face area at the original density.
pub(crate) fn concentrates(
    phase: &RegionContext,
    moved: &[Position],
    counts: FaceCounts,
    sizes: SizeChange,
    unit_area: f64,
) -> Result<bool, Error> {
    let origin = phase
        .origin
        .as_ref()
        .ok_or(Error::Invalid("A Density stop has no composition"))?;
    if counts.original == 0 || counts.made == 0 {
        return Ok(false);
    }
    let positions: HashMap<usize, Point> = moved.iter().copied().collect();
    let found = crate::density_inset::physical_fit(
        phase,
        origin.created.iter().flatten().map(|&f| f as usize),
        unit_area * counts.original as f64 / counts.made as f64,
        &|v| positions.get(&v).copied().unwrap_or_else(|| phase.point(v)),
        &Budget::start(None),
    )?;
    Ok(concentrated(found, &[counts], &[sizes]))
}

/// `density_policy.concentrated_refinement`: a large refinement whose area statistics
/// show much less change than its face count.
fn concentrated(found: Option<PhysicalFit>, counts: &[FaceCounts], sizes: &[SizeChange]) -> bool {
    let before: usize = counts.iter().map(|c| c.original).sum();
    let made: usize = counts.iter().map(|c| c.made).sum();
    let Some(PhysicalFit { ratio, error }) = found else {
        return false;
    };
    if before == 0 || (made as f64) < 1.5 * before as f64 {
        return false;
    }
    ratio < 0.5
        || error > 2.
            && sizes.iter().any(
                |SizeChange {
                     before: old,
                     after: new,
                 }| {
                    new.median > 0.
                        && old.median > 0.
                        && old.median / new.median < (made as f64 / before as f64).sqrt()
                },
            )
}

pub(crate) use crate::region_context::untangle::band_partners;

/// A composed fill as one local layout: its rim first, then the other vertices that stay
/// fixed (material seams), then the free interior, with the mirror partners captured for a
/// composed band.
struct Composed {
    order: Vec<usize>,
    index: HashMap<usize, usize>,
    points: Vec<Point>,
    faces: Vec<Vec<usize>>,
    /// Each record's faces, as indices into `faces`.
    records: Vec<Vec<usize>>,
    /// How many leading points stay fixed.
    fixed: usize,
    masks: Vec<u8>,
    partners: Option<Vec<Vec<usize>>>,
}

impl Composed {
    /// The composed fill with `moved` published; `Err` explains a band whose faces no
    /// longer preserve the source mirror pairing.
    fn new(
        fill: &Finishing<'_>,
        origin: &super::Origin,
        moved: &[Position],
        request: &FinishRequest,
        budget: &Budget,
    ) -> Result<Result<Self, String>, Problem> {
        let phase = fill.phase;
        let positions: HashMap<usize, Point> = moved.iter().copied().collect();
        let point = |v: usize| positions.get(&v).copied().unwrap_or_else(|| phase.point(v));
        let added: BTreeSet<usize> = origin
            .created_vertices
            .iter()
            .flatten()
            .map(|&v| v as usize)
            .collect();
        let polygons: Vec<Vec<usize>> = origin
            .created
            .iter()
            .flatten()
            .map(|&f| {
                phase
                    .corners(f as usize)
                    .iter()
                    .map(|&v| v as usize)
                    .collect()
            })
            .collect();
        let mut records = Vec::with_capacity(origin.created.len());
        let mut start = 0;
        for rows in origin.created.iter() {
            records.push((start..start + rows.len()).collect());
            start += rows.len();
        }
        let vertices: BTreeSet<usize> = polygons.iter().flatten().copied().collect();
        let rim: BTreeSet<usize> = vertices.difference(&added).copied().collect();
        let mut fixed = rim.clone();
        for (rows, super::fill::FinishRecord { slots, .. }) in
            origin.created.iter().zip(&fill.records)
        {
            let Some(slots) = slots else { continue };
            if slots.iter().collect::<BTreeSet<_>>().len() < 2 {
                continue;
            }
            if slots.len() != rows.len() {
                return Err(Error::Invalid(
                    "A finished fill's material slots do not match its faces",
                )
                .into());
            }
            let mut owners: BTreeMap<(usize, usize), i32> = BTreeMap::new();
            for (&f, &slot) in rows.iter().zip(slots) {
                let corners = phase.corners(f as usize);
                for (i, &a) in corners.iter().enumerate() {
                    let b = corners[(i + 1) % corners.len()];
                    let (a, b) = (a as usize, b as usize);
                    if *owners.entry((a.min(b), a.max(b))).or_insert(slot) != slot {
                        fixed.extend([a, b]);
                    }
                }
            }
        }
        let order: Vec<usize> = rim
            .iter()
            .copied()
            .chain(fixed.difference(&rim).copied())
            .chain(vertices.difference(&fixed).copied())
            .collect();
        let index: HashMap<usize, usize> = order.iter().enumerate().map(|(i, &v)| (v, i)).collect();
        let points: Vec<Point> = order.iter().map(|&v| point(v)).collect();
        let faces: Vec<Vec<usize>> = polygons
            .iter()
            .map(|poly| poly.iter().map(|v| index[v]).collect())
            .collect();
        let masks: Vec<u8> = request.seam_axes.iter().map(|&axis| 1 << axis).collect();
        // Material seams are pinned too, but only original rim vertices seed the face walk.
        let partners = if let Some(source) = &origin.band_maps {
            let found = band_partners(
                origin,
                source,
                &request.seam_axes,
                &order[..rim.len()],
                &index,
                &faces,
                budget,
            )?;
            let Some(partners) = found else {
                return Ok(Err(
                    "The composed band faces do not preserve the source mirror pairing.".into(),
                ));
            };
            Some(partners)
        } else {
            None
        };
        Ok(Ok(Self {
            order,
            index,
            points,
            faces,
            records,
            fixed: fixed.len(),
            masks,
            partners,
        }))
    }
}

/// Clear a trial's sharp folds as finishing would, so the border search ranks the fill it
/// would publish. The trial stays as it is when the repair fails or the time runs out.
pub(crate) fn clear_folds(
    source: &RegionContext,
    fill: &mut crate::recovery_disk::Finished,
    slots: Option<&Vec<i32>>,
    seam_axes: &[usize],
    budget: &Budget,
) -> Result<(), Problem> {
    let folded = fill.status.surface.measured().is_some_and(|fit| fit.folded);
    let (true, Some(origin)) = (folded, fill.phase.origin.as_ref()) else {
        return Ok(());
    };
    let trial = Finishing {
        source,
        phase: &fill.phase,
        moved: Vec::new(),
        records: fill
            .records
            .iter()
            .map(|record| super::fill::FinishRecord {
                donors: record.faces.iter().copied().collect(),
                slots: slots.cloned(),
                selected: record.selected,
            })
            .collect(),
        surface: fill.status.surface,
        allowances: 0,
        density: None,
    };
    let request = FinishRequest {
        seam_axes: seam_axes.to_vec(),
        ..FinishRequest::default()
    };
    let changed = match unfold(&trial, origin, &fill.moved, &request, budget) {
        Ok(Some(changed)) => changed,
        Ok(None) | Err(Problem::Calculation(Error::Timeout | Error::Solve { .. })) => return Ok(()),
        Err(error) => return Err(error),
    };
    let mut moved = fill.moved.clone();
    moved.extend(changed);
    let fit = match trial.measured(&moved, budget) {
        Err(Error::Timeout) => return Ok(()),
        measured => measured?,
    };
    if !fit.folded {
        fill.moved = moved;
        fill.status.surface = SurfaceFit::Measured(fit);
    }
    Ok(())
}

/// Remove sharp folds from a finished Original Surface fill without changing its faces
/// (`unfold::unfold`). Returns the moved positions, or `None` when folds remain, a face
/// becomes invalid or a crossing with an unselected face gets worse.
fn unfold(
    fill: &Finishing<'_>,
    origin: &super::Origin,
    moved: &[Position],
    request: &FinishRequest,
    budget: &Budget,
) -> Result<Option<Vec<Position>>, Problem> {
    let Ok(local) = Composed::new(fill, origin, moved, request, budget)? else {
        return Ok(None);
    };
    let maps: Vec<Vec<usize>> = if local.masks.is_empty() {
        Vec::new()
    } else if let Some(partners) = &local.partners {
        partners.clone()
    } else {
        let candidate = crate::work_queue::Expanded::mapped(
            local.fixed,
            local.points.clone(),
            local.faces.clone(),
        );
        let found = match candidate.reflection_maps(
            &local.masks,
            crate::reflection::MIRROR_DISTANCE,
            budget,
        )? {
            Some(maps) => Some(maps),
            None => candidate.reflection_maps(&local.masks, 0., budget)?,
        };
        let Some(maps) = found else {
            return Ok(None);
        };
        maps.as_ref().clone()
    };
    let Some(unfold::Repaired {
        points,
        folded: false,
    }) = unfold::unfold(
        &local.points,
        local.fixed,
        &guided_records(fill, origin, &local, budget)?,
        &local.masks,
        &maps,
        usize::MAX,
        budget,
    )?
    else {
        return Ok(None);
    };
    if !local
        .faces
        .iter()
        .all(|face| crate::face_checks::valid_indexed(&points, face))
    {
        return Ok(None);
    }
    let changed: Vec<Position> = (local.fixed..points.len())
        .filter(|&i| points[i] != local.points[i])
        .map(|i| Position::new(local.order[i], points[i]))
        .collect();
    let active: BTreeSet<usize> = origin
        .created
        .iter()
        .flatten()
        .map(|&f| f as usize)
        .collect();
    let mut after = moved.to_vec();
    after.extend(changed.iter().copied());
    let crossed = untangle::worsened(
        &untangle::exterior_contacts(fill.phase, &active, moved, budget)?,
        &untangle::exterior_contacts(fill.phase, &active, &after, budget)?,
        &crate::row_case::Fate::Kept,
    );
    Ok(crossed.is_empty().then_some(changed))
}

/// A smoothed interior: the interior vertices that moved, and the surface fit it then has
/// when it was measured.
struct SmoothedInterior {
    interior: Vec<Position>,
    fit: Option<ComposedFit>,
}

/// Each record's faces in `local` rows, with the fold guide on its own source faces.
fn guided_records(
    fill: &Finishing<'_>,
    origin: &super::Origin,
    local: &Composed,
    budget: &Budget,
) -> Result<Vec<GuidedFaces>, Error> {
    origin
        .created
        .iter()
        .zip(&fill.records)
        .zip(&local.records)
        .map(|((created, record), rows)| {
            let guide = if created.is_empty() || record.donors.is_empty() {
                None
            } else {
                Some(crate::disk_input::RowSource::for_faces(
                    fill.source,
                    &record.donors,
                    budget,
                )?)
            };
            let faces = rows.iter().map(|&f| local.faces[f].clone()).collect();
            Ok(GuidedFaces { guide, faces })
        })
        .collect()
}

/// The source vertices that locate the folds of a refused fill: a folded corner that is an
/// existing vertex, otherwise the nearest fixed (rim or seam) vertex. A refused fill is not
/// published, so its created vertices cannot be shown.
fn fold_sources(
    fill: &Finishing<'_>,
    origin: &super::Origin,
    moved: &[Position],
    request: &FinishRequest,
    budget: &Budget,
) -> Result<Vec<usize>, Problem> {
    let Ok(local) = Composed::new(fill, origin, moved, request, budget)? else {
        return Ok(Vec::new());
    };
    let records = guided_records(fill, origin, &local, budget)?;
    let source = |i: usize| origin.originals.get(local.order[i]).source();
    let mut found = BTreeSet::new();
    for v in unfold::fold_corners(&records, &local.points, budget)? {
        found.extend(
            nearest_fixed(&local.points, local.fixed, v, |i| source(i).is_some()).and_then(source),
        );
    }
    Ok(found.into_iter().collect())
}

/// The fixed point (one of the first `fixed`) nearest corner `v` that has a source vertex: `v`
/// itself when it is fixed and has one. Python `batch_rebuild.nearest_fixed`.
pub fn nearest_fixed(
    points: &[Point],
    fixed: usize,
    v: usize,
    has_source: impl Fn(usize) -> bool,
) -> Option<usize> {
    let to = |i: usize| crate::vector::distance(points[v].map(f64::from), points[i].map(f64::from));
    (0..fixed)
        .filter(|&i| has_source(i))
        .min_by(|&a, &b| to(a).total_cmp(&to(b)))
}

/// Relax Interior on the composed fill with its rim and material interfaces fixed, and
/// the surface fit it then has. Where smoothing would worsen a crossing with an unselected
/// face, fold a fill that did not fold, or exceed the Surface Fit Target by more than the
/// fill did, the vertices responsible keep their places and the rest are smoothed again.
fn smooth(
    fill: &Finishing<'_>,
    origin: &super::Origin,
    request: &FinishRequest,
    budget: &Budget,
) -> Result<Result<SmoothedInterior, String>, Problem> {
    let phase = fill.phase;
    let local = match Composed::new(fill, origin, &fill.moved, request, budget)? {
        Ok(composed) => composed,
        Err(refusal) => return Ok(Err(refusal)),
    };
    let Composed {
        order,
        index,
        points,
        faces,
        fixed,
        masks,
        partners,
        ..
    } = &local;
    let fixed = *fixed;
    let donors: BTreeSet<usize> = fill
        .records
        .iter()
        .flat_map(|r| r.donors.iter().copied())
        .collect();
    let fitted = !donors.is_empty();
    let guide = fitted.then(|| {
        let rows: BTreeSet<usize> = donors
            .iter()
            .flat_map(|&f| fill.source.corners(f).iter().map(|&v| v as usize))
            .collect();
        let local: HashMap<usize, usize> = rows.iter().enumerate().map(|(i, &v)| (v, i)).collect();
        crate::vector::PolygonMesh {
            points: rows.iter().map(|&v| fill.source.point(v)).collect(),
            faces: donors
                .iter()
                .map(|&f| {
                    fill.source
                        .corners(f)
                        .iter()
                        .map(|&v| local[&(v as usize)])
                        .collect()
                })
                .collect(),
        }
    });
    let active: BTreeSet<usize> = origin
        .created
        .iter()
        .flatten()
        .map(|&f| f as usize)
        .collect();
    let fit = |moved: &[Position]| -> Result<ComposedFit, Problem> {
        let positioned = phase.with_mesh(&phase.mesh.updated(moved)?)?;
        Ok(fill.fit(&positioned, budget)?)
    };
    let mut pinned = BTreeSet::new();
    // The free vertex of `corners` that smoothing moved farthest.
    let farthest =
        |corners: &mut dyn Iterator<Item = usize>, smoothed: &[Point], pinned: &BTreeSet<usize>| {
            corners
                .filter(|i| *i >= fixed && !pinned.contains(i) && smoothed[*i] != points[*i])
                .max_by_key(|&i| {
                    crate::vector::mathutils_length(crate::vector::sub(points[i], smoothed[i]))
                        .to_bits()
                })
        };
    /// What a smoothed fill that misses is judged against, prepared at the first miss: how far
    /// the original fill misses the Surface Fit Target, and each record's own source.
    struct Baseline {
        excess: f64,
        records: Vec<GuidedFaces>,
    }
    let mut baseline = None;
    let mut contacts_before = None;
    let layout = crate::physical_relax::PlainLayout::new(
        fixed,
        points.clone(),
        faces.clone(),
        guide.as_ref(),
        budget,
    )?;
    loop {
        let held = pinned.iter().copied().collect::<Vec<_>>();
        let smoothed = match layout.smooth(masks, partners.as_deref(), &held, budget)? {
            Ok(points) => points,
            Err(refusal) => return Ok(Err(refusal.message().into())),
        };
        let interior: Vec<Position> = Position::zip(
            order[fixed..].iter().copied(),
            smoothed[fixed..].iter().copied(),
        )
        .collect();
        let mut after_moved = fill.moved.clone();
        after_moved.extend(interior.iter().copied());
        let after = untangle::exterior_contacts(phase, &active, &after_moved, budget)?;
        let crossed = if after.is_empty() {
            Vec::new()
        } else {
            let before = match &contacts_before {
                Some(before) => before,
                None => contacts_before.insert(untangle::exterior_contacts(
                    phase,
                    &active,
                    &fill.moved,
                    budget,
                )?),
            };
            untangle::worsened(before, &after, &crate::row_case::Fate::Kept)
                .into_iter()
                .collect()
        };
        if crossed.is_empty() {
            if !fitted {
                return Ok(Ok(SmoothedInterior {
                    interior,
                    fit: None,
                }));
            }
            let measured = fit(&after_moved)?;
            if !measured.folded && measured.gap <= measured.target {
                return Ok(Ok(SmoothedInterior {
                    interior,
                    fit: Some(measured),
                }));
            }
            let Baseline { excess, records } = match &mut baseline {
                Some(baseline) => baseline,
                empty => empty.insert(Baseline {
                    excess: fit(&fill.moved)?.excess().max(0.),
                    records: guided_records(fill, origin, &local, budget)?,
                }),
            };
            if measured.excess() <= *excess {
                return Ok(Ok(SmoothedInterior {
                    interior,
                    fit: Some(measured),
                }));
            }
            let mut held: Vec<usize> = if measured.folded {
                unfold::fold_corners(records, &smoothed, budget)?
                    .into_iter()
                    .filter(|&i| i >= fixed && smoothed[i] != points[i])
                    .collect()
            } else {
                Vec::new()
            };
            for GuidedFaces { guide, faces } in records.iter() {
                let Some(guide) = guide else { continue };
                let target = budget.surface_tolerance * (guide.area / faces.len() as f64).sqrt();
                for f in
                    crate::row_source::gap_faces(&smoothed, faces, guide, target + *excess, budget)?
                {
                    held.extend(farthest(&mut faces[f].iter().copied(), &smoothed, &pinned));
                }
            }
            let prior = pinned.len();
            pinned.extend(held);
            if pinned.len() == prior || pinned.len() + fixed == points.len() {
                return Ok(Err(if measured.folded {
                    FOLD_RELAXATION
                } else {
                    FIT_EXCEEDED
                }
                .into()));
            }
            continue;
        }
        // Fix the largest move on each offending face and retry the rest.
        let prior = pinned.len();
        for face in crossed {
            let mut corners = phase.corners(face).iter().map(|&v| index[&(v as usize)]);
            pinned.extend(farthest(&mut corners, &smoothed, &pinned));
        }
        if pinned.len() == prior || pinned.len() + fixed == points.len() {
            return Ok(Err(WORSENED.into()));
        }
    }
}

/// `ComposedFit` as Python reads it.
#[pyclass(
    name = "ComposedFit",
    frozen,
    skip_from_py_object,
    module = "_analysis"
)]
pub struct PyComposedFit(ComposedFit);

#[pymethods]
impl PyComposedFit {
    #[getter]
    fn gap(&self) -> f64 {
        self.0.gap
    }
    #[getter]
    fn target(&self) -> f64 {
        self.0.target
    }
    #[getter]
    fn source_gap(&self) -> f64 {
        self.0.source_gap
    }
    #[getter]
    fn folded(&self) -> bool {
        self.0.folded
    }
}

/// `SurfaceFit` as Python reads it.
#[pyclass(name = "SurfaceFit", frozen, skip_from_py_object, module = "_analysis")]
#[derive(Clone)]
pub struct PySurfaceFit(pub SurfaceFit);

impl From<SurfaceFit> for PySurfaceFit {
    fn from(value: SurfaceFit) -> Self {
        Self(value)
    }
}

#[pymethods]
impl PySurfaceFit {
    /// The measurement, or `None` when none finished.
    #[getter]
    fn measured(&self) -> Option<PyComposedFit> {
        self.0.measured().copied().map(PyComposedFit)
    }
}
