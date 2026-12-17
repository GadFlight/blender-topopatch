// SPDX-License-Identifier: CC0-1.0
//! The finishing stage of a fill the operator publishes: Relax Interior on the composed
//! fill, the Surface Fit Target and concentrated-refinement refusals, the mirror-plane
//! check and the comparison with the operator's previous result. A fill request runs it
//! after its stage (`region_fill.rs`), Adjust Last Operation after reusing a retained
//! fill (`refinish_fill`, `finish_fill`). Python Code Only makes the same decisions in
//! `batch_rebuild.smooth_publication`, `patch_operator.PatchOperation.execute` and
//! `recovery.RecoverySession.allow_publication`.
use super::{Problem, RegionContext, quality, untangle};
use crate::{Point, budget::Budget, errors::Error, result_quality::QualityRows};
use pyo3::prelude::*;
use std::collections::{BTreeMap, BTreeSet, HashMap};

/// A Density fill's face sizes before and after.
pub(crate) type Sizes = ((f64, f64), (f64, f64));

const WORSENED: &str = "The retained fill would worsen a crossing with an unselected face.";
const FIT_EXCEEDED: &str = "The smoothed fill would exceed the Surface Fit Target.";
const UNMEASURED: &str = "The search could not confirm the Surface Fit Target. Extend the search or choose Accept First Found.";
const CONCENTRATED: &str = "The fill would concentrate the extra faces in too little of the patch to achieve the requested density across it.";
const PLANE: &str = "A face in the generated layout spans an enabled mirror plane. Faces Across Mirror Plane in Allowances permits faces to span it.";

/// What the operator asks of the fill it publishes (`batch_rebuild.Finishing`).
#[derive(Clone, Default, FromPyObject)]
#[pyo3(from_item_all)]
pub(crate) struct FinishRequest {
    /// Relax Interior.
    pub relax_interior: bool,
    /// The operator asked for Original Surface.
    pub original_surface: bool,
    /// A search effort other than Accept First Found requires the Surface Fit Target.
    pub fit_required: bool,
    /// A Density scan of Inset Density refuses refinement concentrated in a small area.
    pub concentrated: bool,
    /// The seam axes no published face may span.
    pub plane_axes: Vec<usize>,
    pub seam_axes: Vec<usize>,
    /// Measure the result's quality for the operator's history.
    pub measure: bool,
    /// Compare it with the previous result of the same request, `incumbent`, measured
    /// the same way (`None`: that result could not be measured).
    pub compare: bool,
    pub incumbent: Option<(f64, bool)>,
    pub relax_boundary: bool,
    /// Rank by Grid construction's physical score.
    pub grid_quality: bool,
}

/// The finished fill's measurements and verdicts. `moved` holds the positions Relax
/// Interior gave the composed fill; the caller publishes them with its own.
#[pyclass(frozen, module = "_analysis")]
#[derive(Default)]
pub(crate) struct Finish {
    #[pyo3(get)]
    pub generation: crate::candidate_audit::Evidence,
    #[pyo3(get)]
    pub review: crate::candidate_audit::Evidence,
    #[pyo3(get)]
    pub moved: Vec<(usize, Point)>,
    /// Why Relax Interior was skipped.
    #[pyo3(get)]
    pub relaxation: Option<String>,
    /// Relax Interior ran out of time.
    #[pyo3(get)]
    pub relax_limited: bool,
    /// The surface fit measured after Relax Interior: its gap and target when the gap
    /// exceeds the target.
    #[pyo3(get)]
    pub surface_measured: bool,
    #[pyo3(get)]
    pub surface_gap: Option<(f64, f64)>,
    /// The station scale, evaluated target and reference area of a Density request.
    #[pyo3(get)]
    pub density_reference: Option<(f64, f64, f64)>,
    #[pyo3(get)]
    pub density_match: Option<(f64, f64)>,
    /// A refusal of the finished fill.
    #[pyo3(get)]
    pub refusal: Option<String>,
    /// A face spans a protected mirror plane.
    #[pyo3(get)]
    pub plane: Option<String>,
    #[pyo3(get)]
    pub quality: Option<(QualityRows, Option<f64>)>,
    /// Whether the fill replaces the previous result.
    #[pyo3(get)]
    pub improves: bool,
    #[pyo3(get)]
    pub surface_cost: f64,
    source_gap: f64,
    comparison: Option<Comparison>,
}

struct Comparison {
    original: crate::fill_score::Rank,
    smoothed: crate::fill_score::Rank,
    positions: Vec<(usize, Point)>,
}

/// A Density request's measurements of the finished fill: its station scale, evaluated
/// target and reference area, the original and created face counts and the face sizes
/// before and after.
pub(crate) struct DensityCheck {
    pub reference: (f64, f64, f64),
    pub counts: Vec<(usize, usize)>,
    pub sizes: Vec<Sizes>,
}

/// A composed fill to finish: `phase` carries its composition, `moved` the positions
/// published on top of it. Each record lists its donor faces on `source`, the material
/// slots of its created faces and whether it is the user's copy.
pub(crate) struct Finishing<'a> {
    pub source: &'a RegionContext,
    pub phase: &'a RegionContext,
    pub moved: Vec<(usize, Point)>,
    pub records: Vec<(BTreeSet<usize>, Option<Vec<i32>>, bool)>,
    /// The fill fell back to Flat from Original Surface.
    pub original_disabled: bool,
    /// The sampled gap and target the fill reported, and whether it went unmeasured.
    pub surface: (Option<(f64, f64)>, bool),
    pub density: Option<DensityCheck>,
}

impl Finishing<'_> {
    fn fit(&self, placed: &RegionContext, budget: &Budget) -> Result<(f64, f64, f64), Error> {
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
                .map(|(created, record)| {
                    (
                        record.0.clone(),
                        created.iter().map(|&f| f as usize).collect(),
                    )
                }),
            budget,
        )
    }
}

/// A retained fill to finish again for Adjust Last Operation, as Python holds it
/// (`batch_rebuild.retained_finish`): the request, each record's donor faces, material
/// slots and selection, the surface fit and Density measurements its fill reported, and
/// whether it fell back to Flat.
#[derive(FromPyObject)]
#[pyo3(from_item_all)]
pub(crate) struct Retained {
    pub evidence: Option<crate::candidate_audit::Evidence>,
    pub request: FinishRequest,
    pub donors: Vec<BTreeSet<usize>>,
    pub slots: Vec<Option<Vec<i32>>>,
    pub selected: Vec<bool>,
    pub surface: (Option<(f64, f64)>, bool),
    #[allow(clippy::type_complexity)]
    pub density: Option<((f64, f64, f64), Vec<(usize, usize)>, Vec<Sizes>)>,
    pub original_disabled: bool,
}

impl Retained {
    /// Finish the retained fill composed on `phase` from `source`, published with `moved`.
    pub(crate) fn finish(
        self,
        source: &RegionContext,
        phase: &RegionContext,
        moved: Vec<(usize, Point)>,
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
            .map(|((donors, slots), selected)| (donors, slots, selected))
            .collect();
        let mut positions = moved.clone();
        let mut result = finish(
            Finishing {
                source,
                phase,
                moved,
                records,
                original_disabled: self.original_disabled,
                surface: self.surface,
                density: self.density.map(|(reference, counts, sizes)| DensityCheck {
                    reference,
                    counts,
                    sizes,
                }),
            },
            &self.request,
            budget,
        )?;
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
    fill: Finishing<'_>,
    request: &FinishRequest,
    budget: &Budget,
) -> Result<Finish, Problem> {
    let origin = fill
        .phase
        .origin
        .as_ref()
        .ok_or(Error::Invalid("A finished fill has no composition"))?;
    let faces = fill.source.flags.hidden_faces.len();
    if origin.created.len() != fill.records.len()
        || fill
            .records
            .iter()
            .any(|record| record.0.last().is_some_and(|&f| f >= faces))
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
    let original = request.original_surface && !fill.original_disabled;
    let mut surface = fill.surface;
    let mut moved = fill.moved.clone();
    if request.relax_interior {
        match smooth(
            &fill,
            origin,
            original,
            request,
            budget,
            &mut result.comparison,
        ) {
            Ok(Ok((smoothed, measured))) => {
                moved.extend(smoothed.iter().copied());
                result.moved = smoothed;
                if let Some(gap) = measured {
                    surface = (gap, false);
                    result.surface_measured = true;
                    result.surface_gap = gap;
                }
            }
            Ok(Err(refusal)) => result.relaxation = Some(refusal),
            Err(Problem::Calculation(Error::Timeout)) => result.relax_limited = true,
            Err(error) => return Err(error),
        }
    }
    if request.fit_required {
        if surface.1 {
            result.refusal = Some(UNMEASURED.into());
        } else if let Some((gap, target)) = surface.0 {
            result.refusal = Some(format!(
                "Best sampled surface gap {} exceeds the target {} mesh units ({}×). Raise Surface Fit Target or choose Accept First Found.",
                crate::validation::general_digits(gap, 4),
                crate::validation::general_digits(target, 4),
                crate::validation::general_digits(gap / target, 2),
            ));
        }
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
        let (_, target, area) = density.reference;
        // Search may have used its full allowance. Finish the winner's required
        // measurements; only an enclosing search's stop, when one exists, cancels them.
        result.density_match = crate::density_inset::physical_fit(
            fill.phase,
            created.iter().copied(),
            area / target,
            point,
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
    if !request.plane_axes.is_empty()
        && created.iter().any(|&f| {
            request.plane_axes.iter().any(|&axis| {
                let values = fill
                    .phase
                    .corners(f)
                    .iter()
                    .map(|&v| point(v as usize)[axis]);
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
        let finished = fill.phase.with_mesh(&fill.phase.mesh.updated(&moved)?)?;
        let chosen: Vec<usize> = origin
            .created
            .iter()
            .zip(&fill.records)
            .filter(|(_, record)| record.2)
            .flat_map(|(faces, _)| faces.iter().map(|&f| f as usize))
            .collect();
        if !chosen.is_empty() {
            let measured = quality::measure(&finished, chosen, None)?;
            let grid = if request.grid_quality {
                let components: Vec<(Vec<usize>, Vec<usize>)> = origin
                    .created
                    .iter()
                    .zip(origin.rings.iter())
                    .zip(&fill.records)
                    .filter(|((faces, _), record)| record.2 && !faces.is_empty())
                    .map(|((faces, ring), _)| {
                        (
                            ring.iter().map(|&v| origin.vertices[v] as usize).collect(),
                            faces.iter().map(|&f| f as usize).collect(),
                        )
                    })
                    .collect();
                Some(quality::grid_quality(&finished, components)? + measured.path_cost)
            } else {
                None
            };
            result.quality = Some((measured.rows(), grid));
            if original && request.relax_boundary {
                result.source_gap = if let Some(pair) = &result.comparison {
                    if result.moved.is_empty() {
                        pair.original.gap
                    } else {
                        pair.smoothed.gap
                    }
                } else {
                    // This measurement belongs to publication, even after the search deadline.
                    let mut review = Budget::start(None);
                    review.surface_tolerance = budget.surface_tolerance;
                    fill.fit(&finished, &review)?.2
                };
            }
            result.surface_cost = budget.surface_cost(result.source_gap);
            if request.compare {
                result.improves = request.incumbent.is_some_and(|(previous, old_grid)| {
                    let current = grid.unwrap_or_else(|| measured.cost()) + result.surface_cost;
                    old_grid == grid.is_some()
                        && crate::result_quality::Quality::improved_cost(current, Some(previous))
                            .is_some()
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
        moved: &[(usize, Point)],
        generation: crate::candidate_audit::Evidence,
        labels: &[i32],
        budget: &Budget,
    ) {
        let mut key = vec![f64::from(self.refusal.is_some()), f64::from(!self.improves)];
        let mut terms = vec![
            ("relaxed", f64::from(!self.moved.is_empty())),
            ("measured", f64::from(self.quality.is_some())),
        ];
        if let Some((rows, grid)) = self.quality {
            let quality = from_rows(rows);
            let cost = grid.unwrap_or_else(|| quality.cost());
            let surface = self.surface_cost;
            key.push(cost + surface);
            terms.extend([
                ("base", cost),
                ("gap", self.source_gap),
                ("surface", surface),
                ("total", cost + surface),
                ("grid", f64::from(grid.is_some())),
                ("poles", quality.poles as f64),
                ("exits", quality.exits as f64),
            ]);
        }
        let score = crate::candidate_audit::Score::new(
            budget,
            self.density_reference.map(|r| r.1),
            terms,
            key,
        );
        let journal = &budget.journal;
        let parents = generation.0.iter().cloned();
        let review = if let Some(pair) = &self.comparison {
            let original = journal.placement(
                phase,
                &moved[..moved.len() - self.moved.len()],
                "relaxation comparison",
                crate::candidate_audit::Score::ranked(pair.original),
                labels,
                parents,
            );
            let relaxed = journal.placement(
                phase,
                &pair.positions,
                "relaxation comparison",
                crate::candidate_audit::Score::ranked(pair.smoothed),
                labels,
                [original.clone()],
            );
            let chosen = if self.moved.is_empty() {
                original
            } else {
                relaxed
            };
            journal.rescore(&chosen, "publication review", score)
        } else {
            journal.placement(phase, moved, "publication review", score, labels, parents)
        };
        self.generation = generation;
        self.review = crate::candidate_audit::Evidence([review].into());
    }
}

fn from_rows(rows: QualityRows) -> crate::result_quality::Quality {
    let (worst_cell, worst_bend, considered, exits, poles, mean_cell, mean_bend, mean_winding) = (
        rows.0, rows.1, rows.2, rows.3, rows.4, rows.5, rows.6, rows.7,
    );
    crate::result_quality::Quality {
        worst_cell,
        worst_bend,
        considered,
        exits,
        poles,
        mean_cell,
        mean_bend,
        mean_winding,
        worst_winding: rows.8,
        path_cost: rows.9,
        shape_cost: rows.10,
    }
}

/// `density_policy.concentrated_refinement`: a large refinement whose area statistics
/// show much less change than its face count.
fn concentrated(found: Option<(f64, f64)>, counts: &[(usize, usize)], sizes: &[Sizes]) -> bool {
    let before: usize = counts.iter().map(|c| c.0).sum();
    let made: usize = counts.iter().map(|c| c.1).sum();
    let Some((ratio, error)) = found else {
        return false;
    };
    if before == 0 || (made as f64) < 1.5 * before as f64 {
        return false;
    }
    ratio < 0.5
        || error > 2.
            && sizes.iter().any(|(old, new)| {
                new.0 > 0. && old.0 > 0. && old.0 / new.0 < (made as f64 / before as f64).sqrt()
            })
}

/// Relax Interior on the composed fill with its rim and material interfaces fixed, and
/// the surface fit it then has. A smoothing that worsens a crossing with an unselected
/// face, or exceeds the Surface Fit Target by more than the fill did, is refused.
#[allow(clippy::type_complexity)]
fn smooth(
    fill: &Finishing<'_>,
    origin: &super::Origin,
    original: bool,
    request: &FinishRequest,
    budget: &Budget,
    comparison: &mut Option<Comparison>,
) -> Result<Result<(Vec<(usize, Point)>, Option<Option<(f64, f64)>>), String>, Problem> {
    let phase = fill.phase;
    let positions: HashMap<usize, Point> = fill.moved.iter().copied().collect();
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
    let vertices: BTreeSet<usize> = polygons.iter().flatten().copied().collect();
    let mut fixed: BTreeSet<usize> = vertices.difference(&added).copied().collect();
    for (rows, (_, slots, _)) in origin.created.iter().zip(&fill.records) {
        let Some(slots) = slots else { continue };
        if slots.iter().collect::<BTreeSet<_>>().len() < 2 {
            continue;
        }
        if slots.len() != rows.len() {
            return Err(
                Error::Invalid("A finished fill's material slots do not match its faces").into(),
            );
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
    let order: Vec<usize> = fixed
        .iter()
        .copied()
        .chain(vertices.difference(&fixed).copied())
        .collect();
    let index: HashMap<usize, usize> = order.iter().enumerate().map(|(i, &v)| (v, i)).collect();
    let points: Vec<Point> = order.iter().map(|&v| point(v)).collect();
    let faces: Vec<Vec<usize>> = polygons
        .iter()
        .map(|poly| poly.iter().map(|v| index[v]).collect())
        .collect();
    let donors: BTreeSet<usize> = fill
        .records
        .iter()
        .flat_map(|r| r.0.iter().copied())
        .collect();
    let guide = (original && !donors.is_empty()).then(|| {
        let rows: BTreeSet<usize> = donors
            .iter()
            .flat_map(|&f| fill.source.corners(f).iter().map(|&v| v as usize))
            .collect();
        let local: HashMap<usize, usize> = rows.iter().enumerate().map(|(i, &v)| (v, i)).collect();
        (
            rows.iter()
                .map(|&v| fill.source.point(v))
                .collect::<Vec<_>>(),
            donors
                .iter()
                .map(|&f| {
                    fill.source
                        .corners(f)
                        .iter()
                        .map(|&v| local[&(v as usize)])
                        .collect()
                })
                .collect::<Vec<Vec<usize>>>(),
        )
    });
    let masks: Vec<u8> = request.seam_axes.iter().map(|&axis| 1 << axis).collect();
    let active: BTreeSet<usize> = origin
        .created
        .iter()
        .flatten()
        .map(|&f| f as usize)
        .collect();
    let mut pinned = BTreeSet::new();
    let (interior, after_moved) = loop {
        let smoothed = match crate::physical_relax::smooth_points(
            fixed.len(),
            points.clone(),
            faces.clone(),
            &masks,
            crate::reflection::MIRROR_DISTANCE,
            &pinned.iter().copied().collect::<Vec<_>>(),
            budget,
            guide.as_ref(),
        )? {
            Ok(points) => points,
            Err(refusal) => return Ok(Err(refusal.message().into())),
        };
        let interior: Vec<(usize, Point)> = order[fixed.len()..]
            .iter()
            .copied()
            .zip(smoothed[fixed.len()..].iter().copied())
            .collect();
        let mut after_moved = fill.moved.clone();
        after_moved.extend(interior.iter().copied());
        let after = untangle::exterior_contacts(phase, &active, &after_moved, budget)?;
        if after.is_empty() {
            break (interior, after_moved);
        }
        let crossed = untangle::worsened(
            &untangle::exterior_contacts(phase, &active, &fill.moved, budget)?,
            &after,
            |f| f,
        );
        if crossed.is_empty() {
            break (interior, after_moved);
        }
        // Fix the largest move on each offending face and retry the rest.
        let prior = pinned.len();
        for face in crossed {
            let moving = phase
                .corners(face)
                .iter()
                .map(|&v| index[&(v as usize)])
                .filter(|i| *i >= fixed.len() && !pinned.contains(i));
            if let Some(i) = moving.max_by_key(|&i| {
                crate::vector::mathutils_length(crate::vector::sub(points[i], smoothed[i]))
                    .to_bits()
            }) {
                pinned.insert(i);
            }
        }
        if pinned.len() == prior || pinned.len() + fixed.len() == points.len() {
            return Ok(Err(WORSENED.into()));
        }
    };
    // Constraining one side of a contact can stretch the neighboring
    // cells. Keep the original fill if that retry worsens its worst cell.
    if !pinned.is_empty() {
        let worst = |moved: &[(usize, Point)]| {
            let mut coords = points.iter().map(|p| p.map(f64::from)).collect::<Vec<_>>();
            for &(v, p) in moved {
                coords[index[&v]] = p.map(f64::from);
            }
            crate::explore::polygon_shape_checked(&coords, &faces, &|| budget.check()).map(|s| s[1])
        };
        if worst(&interior)? > worst(&[])? {
            return Ok(Err(
                "Avoiding an exterior crossing would distort the worst cell.".into(),
            ));
        }
    }
    if !(original && !donors.is_empty()) {
        return Ok(Ok((interior, None)));
    }
    let fit = |moved: &[(usize, Point)]| -> Result<(f64, f64, f64), Problem> {
        let positioned = phase.with_mesh(&phase.mesh.updated(moved)?)?;
        Ok(fill.fit(&positioned, budget)?)
    };
    let (gap, target, source_gap) = fit(&after_moved)?;
    if gap > target || request.relax_boundary {
        let (old_gap, old_target, old_source_gap) = fit(&fill.moved)?;
        if gap - target > (old_gap - old_target).max(0.) {
            return Ok(Err(FIT_EXCEEDED.into()));
        }
        if request.relax_boundary {
            let rate = |positions: &[(usize, Point)], distance| -> Result<_, Problem> {
                let placed = phase.with_mesh(&phase.mesh.updated(positions)?)?;
                let measured = quality::measure(
                    &placed,
                    active.iter().copied().collect(),
                    budget.remaining(),
                )?;
                Ok(measured.placement(distance, budget))
            };
            let before = rate(&fill.moved, old_source_gap)?;
            let after = rate(&after_moved, source_gap)?;
            *comparison = Some(Comparison {
                original: before,
                smoothed: after,
                positions: after_moved,
            });
            if crate::result_quality::Quality::improved_cost(after.cost, Some(before.cost))
                .is_none()
            {
                return Ok(Err(
                    "Interior relaxation did not improve the finished patch.".into(),
                ));
            }
        }
    }
    Ok(Ok((
        interior,
        Some((gap > target).then_some((gap, target))),
    )))
}
