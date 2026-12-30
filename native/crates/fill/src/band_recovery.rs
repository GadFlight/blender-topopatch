// SPDX-License-Identifier: CC0-1.0
//! Band fills of a disk's surroundings: planning the band, fitting its materials and
//! finishing it into the source.
use crate::Position;
use crate::candidate_audit::LevelOutcome;
use crate::errors::Fault;
use crate::fill_options::{Coarseness, FaceTarget, Loops};
use crate::recovery_disk::*;
use crate::{
    budget::Budget,
    errors::Error,
    region_context::{Problem, RegionContext},
};
use std::collections::HashMap;

/// The fixed-border density floor of a walk: whether the border is fixed, so the floor
/// bounds the walk, and the floor.
#[derive(Clone, Copy, Debug)]
pub struct DensityFloor {
    pub fixed_border: bool,
    pub floor: f64,
}

/// How a Density band fill measures its face sizes: at the fine end of the size range
/// or the coarse one.
#[derive(Clone, Copy)]
pub struct DensityMeasure {
    pub fine_end: bool,
}

/// What a band fill decided beyond its geometry: the Concentric row count it fitted, the
/// face slots every band copy takes when it keeps the material borders, and the coarseness
/// of its rows.
#[derive(Clone)]
pub struct BandChoices {
    pub rows: Option<usize>,
    pub slots: Option<Vec<i32>>,
    pub spacing: usize,
}

/// How a two-rim fill chooses its layout beyond the density target.
#[derive(Clone, Default)]
pub struct BandStyle {
    /// The interior mode: Concentric modes fill a band with collar rows.
    pub mode: String,
    pub loops: Loops,
    /// The first band's face slots, in face order, when the fill keeps material borders.
    pub slots: Option<Vec<i32>>,
}

#[allow(clippy::too_many_arguments)]
pub fn surroundings(
    source: &RegionContext,
    ring: &[usize],
    faces: &[usize],
    coordinates: &[Position],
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
        source.flags.slices(),
    )?;
    let phase = crate::mesh_input::composed_context(composed)?;
    let origin = phase.origin.as_ref().unwrap();
    let rows = faces
        .iter()
        .filter_map(|&f| origin.faces.get(f).kept())
        .collect();
    let crate::local_relaxation::border::Finished { moved, failure } =
        crate::local_relaxation::border::finish_owned(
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
            &[],
            &mut [],
            budget,
        )?;
    Ok(crate::local_relaxation::border::Finished {
        moved: moved
            .into_iter()
            .map(|Position { vertex: row, point }| {
                let row = origin
                    .originals
                    .get(row)
                    .source()
                    .ok_or(Error::Invalid(crate::region_context::KEPT_ROW))?;
                Ok(Position::new(row, point))
            })
            .collect::<Result<_, Error>>()?,
        failure,
    })
}

/// A finished two-rim fill as Python receives it: `BandFinished` with its phase shared as
/// a composition.
pub struct BandFill {
    pub composition: crate::mesh_input::Composition,
    pub moved: Vec<Position>,
    pub records: Vec<Record>,
    pub sizes: Option<crate::density_inset::SizeChange>,
    pub limited: bool,
    pub choices: BandChoices,
    pub surface: crate::disk_input::SurfaceFit,
}

/// Fill the strip between two fixed rims, with its mirrored copies, as one finished result.
///
/// The first band is planned in its `style`; a strip that crosses itself is refused. Each mirrored band receives the
/// reflected layout. Both rims stay fixed while the surroundings relax.
#[allow(clippy::too_many_arguments)]
pub fn fill_band(
    source: &RegionContext,
    band: crate::region_context::route::Band,
    copies: Vec<crate::region_context::route::BandCopy>,
    initial: Vec<Position>,
    masks: Vec<u8>,
    density: FaceTarget,
    coarseness: Coarseness,
    axes: Vec<usize>,
    allow_tris: bool,
    count_target: bool,
    scan: crate::density_inset::Scan,
    layers: usize,
    move_boundary: bool,
    tangent: bool,
    maps: crate::source_constraints::Maps,
    measure: Option<DensityMeasure>,
    style: &BandStyle,
    budget: &Budget,
) -> Result<BandFill, Fault> {
    band_finished(
        source,
        band,
        copies,
        initial,
        masks,
        density,
        coarseness,
        axes,
        allow_tris,
        count_target,
        scan,
        true,
        layers,
        move_boundary,
        tangent,
        maps,
        measure,
        style,
        budget,
    )?
    .exported()
}

/// A finished two-rim fill: the spliced phase, moved surroundings, its records, for a
/// Density request the face sizes before and after, whether the search was limited, the
/// layout's choices and its surface fit.
pub struct BandFinished {
    pub phase: RegionContext,
    pub moved: Vec<Position>,
    pub records: Vec<Record>,
    pub sizes: Option<crate::density_inset::SizeChange>,
    pub limited: bool,
    pub choices: BandChoices,
    pub surface: crate::disk_input::SurfaceFit,
}

impl BandFinished {
    /// The fill as Python receives it.
    pub fn exported(self) -> Result<BandFill, Fault> {
        Ok(BandFill {
            composition: crate::mesh_input::shared_composition(&self.phase)?,
            moved: self.moved,
            records: self.records,
            sizes: self.sizes,
            limited: self.limited,
            choices: self.choices,
            surface: self.surface,
        })
    }
}

impl BandStyle {
    fn concentric(&self) -> bool {
        matches!(self.mode.as_str(), "CONCENTRIC" | "CONCENTRIC_GRID")
    }

    /// The rows a Concentric band is asked for: its loops plus one, or two collar rows on
    /// a band with more than two rims.
    fn collar_rows(&self, rims: usize) -> Option<usize> {
        (self.concentric() && (rims > 2 || self.loops != Loops::Automatic))
            .then(|| self.loops.count().map_or(2, |loops| loops + 1))
    }
}

/// A band layout and what it decided beyond its geometry.
struct PlannedBand {
    plan: crate::band_build::BandPlan,
    choices: BandChoices,
}

/// The best band layout for `coarseness`. As on a disk (`recovery_disk::compare`),
/// Automatic plans every level together and keeps the one that meets the Surface Fit Target
/// with the best layout, ties going to the finer level.
#[allow(clippy::too_many_arguments)]
fn band_plan(
    source: &RegionContext,
    rings: &[Vec<usize>],
    faces: &[usize],
    initial: &[Position],
    masks: &[u8],
    density: FaceTarget,
    coarseness: Coarseness,
    allow_tris: bool,
    count_target: bool,
    scan: crate::density_inset::Scan,
    axes: &[usize],
    widen: bool,
    style: &BandStyle,
    mirrors: &crate::band_build::RimMaps,
    maps: &crate::source_constraints::Maps,
    budget: &Budget,
) -> Result<PlannedBand, Fault> {
    let plan = |spacing: usize, budget: &Budget| {
        level_plan(
            source,
            rings,
            faces,
            initial,
            masks,
            density,
            spacing,
            allow_tris,
            count_target,
            scan,
            axes,
            widen,
            style,
            mirrors,
            maps,
            budget,
        )
    };
    let rim = rings.iter().map(Vec::len).sum();
    let mut spacings: Vec<usize> = coarseness
        .alternatives(rim)
        .into_iter()
        .map(Coarseness::row_spacing)
        .collect();
    if style.slots.is_none() && spacings.len() > 1 {
        // Levels that round to the same row count plan the same band. Keep the finest.
        let placed: HashMap<_, _> = initial.iter().map(|p| (p.vertex, p.point)).collect();
        let points = |rings: &[Vec<usize>]| -> Vec<_> {
            rings
                .iter()
                .flatten()
                .map(|&v| placed.get(&v).copied().unwrap_or_else(|| source.point(v)))
                .collect()
        };
        let count = crate::row_source::target_count(
            density,
            source,
            &faces.iter().copied().collect(),
            budget,
        )?;
        let full = crate::band_build::full_rows(
            &points(&rings[..1]),
            &points(&rings[1..]),
            count / density.factor,
        );
        let rows =
            |spacing| crate::band_build::nominal_rows(full, density.spaced(spacing).factor, rim);
        spacings.reverse();
        spacings.dedup_by_key(|&mut spacing| rows(spacing));
        spacings.reverse();
    }
    if let [spacing] = spacings[..] {
        return plan(spacing, budget);
    }
    let jobs = spacings
        .into_iter()
        .map(|spacing| {
            let plan = &plan;
            Box::new(move |stop: &Budget| {
                let band = plan(spacing, stop);
                stop.journal.level(
                    spacing,
                    match &band {
                        Ok(band) => LevelOutcome::Fitted(band.plan.cost),
                        Err(error) if error.is_timeout() => LevelOutcome::TimedOut,
                        Err(_) => LevelOutcome::Refused,
                    },
                );
                band
            }) as crate::budget::Job<'_, _>
        })
        .collect();
    let cost = |band: &PlannedBand| band.plan.cost;
    let plans = crate::budget::compete(budget, jobs, |band: &Result<PlannedBand, Fault>| {
        band.as_ref()
            .is_ok_and(|band| cost(band).is_some_and(|cost| cost.fit.clean()))
    });
    let mut chosen: Option<PlannedBand> = None;
    let mut refusal = None;
    let mut timed_out = false;
    for plan in plans {
        match plan {
            Ok(band) => {
                // A layout the deadline left unscored only stands in for none.
                let better = match (chosen.as_ref().map(cost), cost(&band)) {
                    (None | Some(None), _) => true,
                    (Some(Some(old)), Some(new)) => new <= old,
                    (Some(Some(_)), None) => false,
                };
                if better {
                    chosen = Some(band);
                }
            }
            // Full resolution, listed last, explains the refusal.
            Err(error) if error.is_timeout() || error.is_refusal() => {
                timed_out |= error.is_timeout();
                refusal = Some(error);
            }
            Err(error) => return Err(error),
        }
    }
    let Some(mut band) = chosen else {
        return Err(refusal.expect("every level returns a plan or a failure"));
    };
    // A level ended by the refinement window was not needed; one ended by the deadline was.
    band.plan.limited |= timed_out && budget.expired();
    Ok(band)
}

/// The band layout for `style` with rows `spacing` source rows apart: material domains
/// joined across the band, or rows, with a Concentric band retried without collar rows when
/// no count was requested.
#[allow(clippy::too_many_arguments)]
fn level_plan(
    source: &RegionContext,
    rings: &[Vec<usize>],
    faces: &[usize],
    initial: &[Position],
    masks: &[u8],
    density: FaceTarget,
    spacing: usize,
    allow_tris: bool,
    count_target: bool,
    scan: crate::density_inset::Scan,
    axes: &[usize],
    widen: bool,
    style: &BandStyle,
    mirrors: &crate::band_build::RimMaps,
    maps: &crate::source_constraints::Maps,
    budget: &Budget,
) -> Result<PlannedBand, Fault> {
    if let Some(slots) = &style.slots {
        let current = source.with_mesh(&source.mesh.updated(initial)?)?;
        let mut ordered: Vec<_> = faces.iter().copied().zip(slots.iter().copied()).collect();
        ordered.sort_unstable();
        let crate::material_disk::MaterialBandFill {
            fill:
                crate::work_queue::SlottedLayout {
                    layout,
                    slots: materials,
                },
            limited,
            cost,
        } = crate::material_disk::fit_band_materials(
            &current,
            rings.to_vec(),
            ordered.iter().map(|&(f, _)| f).collect(),
            ordered.iter().map(|&(_, s)| s).collect(),
            style.mode.clone(),
            if style.concentric() {
                style.loops
            } else {
                Loops::Automatic
            },
            density,
            spacing,
            false,
            allow_tris,
            count_target,
            style.concentric(),
            masks.to_vec(),
            axes.to_vec(),
            mirrors,
            maps.clone(),
            budget,
        )?;
        let record =
            crate::band_build::source_record(&current, rings, faces, &Budget::start(None))?;
        let plan = crate::band_build::BandPlan {
            layout,
            record,
            limited,
            fitted_rows: None,
            cost: Some(cost),
        };
        return Ok(PlannedBand {
            plan,
            choices: BandChoices {
                rows: None,
                slots: Some(materials),
                spacing,
            },
        });
    }
    let collar = style.collar_rows(rings.len());
    let prepare = |rows: Option<usize>| {
        crate::band_build::prepare(
            source,
            rings.to_vec(),
            faces.to_vec(),
            initial.to_vec(),
            mirrors.clone(),
            density.spaced(spacing),
            allow_tris,
            count_target,
            scan,
            None,
            axes.to_vec(),
            rows,
            rows.is_some(),
            widen,
            Some(crate::material_disk::sector_materials),
            true,
            budget.remaining(),
        )
    };
    let Some(rows) = collar else {
        return Ok(PlannedBand {
            plan: prepare(None)?,
            choices: BandChoices {
                rows: None,
                slots: None,
                spacing,
            },
        });
    };
    let plan = match prepare(Some(rows)) {
        Ok(plan) => plan,
        // Without a requested count, a band that cannot take collar rows uses plain rows.
        Err(error) if style.loops == Loops::Automatic && error.is_refusal() => prepare(None)?,
        Err(error) => return Err(error),
    };
    let fitted = plan.fitted_rows.unwrap_or(1);
    Ok(PlannedBand {
        plan,
        choices: BandChoices {
            rows: Some(fitted),
            slots: None,
            spacing,
        },
    })
}

/// The completed band's surface fit, measured as a completed disk's is.
fn band_fit(
    source: &RegionContext,
    phase: &RegionContext,
    moved: &[Position],
    records: &[Record],
    budget: &Budget,
) -> Result<crate::disk_input::SurfaceFit, Error> {
    let origin = phase
        .origin
        .as_ref()
        .ok_or(Error::Invalid("A band fill has no composition"))?;
    let placed = phase.with_mesh(&phase.mesh.updated(moved)?)?;
    let regions = records
        .iter()
        .zip(origin.created.iter())
        .map(|(record, created)| crate::row_source::FitRegion {
            donors: record.faces.iter().copied().collect(),
            created: created.iter().map(|&f| f as usize).collect(),
        });
    let fit = crate::row_source::composed_fit_excess(source, &placed, regions, budget)?;
    Ok(crate::disk_input::SurfaceFit::Measured(fit))
}

#[allow(clippy::too_many_arguments)]
pub fn band_finished(
    source: &RegionContext,
    band: crate::region_context::route::Band,
    copies: Vec<crate::region_context::route::BandCopy>,
    initial: Vec<Position>,
    masks: Vec<u8>,
    density: FaceTarget,
    coarseness: Coarseness,
    axes: Vec<usize>,
    allow_tris: bool,
    count_target: bool,
    scan: crate::density_inset::Scan,
    widen: bool,
    layers: usize,
    move_boundary: bool,
    tangent: bool,
    maps: crate::source_constraints::Maps,
    measure: Option<DensityMeasure>,
    style: &BandStyle,
    budget: &Budget,
) -> Result<BandFinished, Fault> {
    let crate::region_context::route::Band { rims: rings, faces } = band;
    let mirrors = crate::band_build::rim_maps(&rings, &masks, &maps)?;
    let PlannedBand { plan, choices } = band_plan(
        source,
        &rings,
        &faces,
        &initial,
        &masks,
        density,
        coarseness,
        allow_tris,
        count_target,
        scan,
        &axes,
        widen,
        style,
        &mirrors,
        &maps,
        budget,
    )?;
    let mut limited = plan.limited;
    // Search has returned a layout. As for an Adaptive disk (`finish_geometry`), its
    // checks, reflected copies and Surrounding Relaxation finish even if comparing
    // later offers used up the search time. Only an enclosing search's stop, when one
    // exists (a Density walk), still cancels them.
    let budget = &Budget::start(None);
    let layout = plan.layout.clone();
    let clear = crate::band_intersection::valid(&layout.input.points, &layout.input.faces, budget)?;
    if !clear {
        return Err(Fault::solve(
            "The band intersects itself between its fixed rims.",
        ));
    }
    let record = |plan: crate::band_build::BandPlan, selected| -> Record {
        let crate::circle_copies::SourceRecord {
            ring,
            faces,
            edges,
            vertices,
            counts,
        } = plan.record;
        Record {
            ring,
            faces,
            edges,
            vertices,
            counts,
            layout: plan.layout,
            selected,
        }
    };
    let mut records = vec![record(plan, true)];
    for crate::region_context::route::BandCopy {
        mask,
        rims: rings,
        faces,
    } in copies
    {
        let selected = faces
            .iter()
            .any(|&f| source.flags.selected.faces.get(f).is_some_and(|&s| s != 0))
            || rings.iter().flatten().all(|&v| {
                source
                    .flags
                    .selected
                    .vertices
                    .get(v)
                    .is_some_and(|&s| s != 0)
            });
        let copy = crate::band_build::prepare(
            source,
            rings,
            faces,
            initial.clone(),
            crate::band_build::RimMaps::default(),
            density,
            allow_tris,
            count_target,
            scan,
            Some(crate::band_build::ReflectedCopy {
                mask,
                layout: layout.input.as_ref().clone(),
            }),
            // Its original passed the mirror plane check.
            Vec::new(),
            None,
            false,
            false,
            None,
            false,
            budget.remaining(),
        )?;
        records.push(record(copy, selected));
    }
    let Spliced { mut phase, moved } = finish_records(
        source,
        &mut records,
        maps.clone(),
        layers,
        move_boundary,
        tangent,
        true,
        budget,
    )?;
    if !maps.is_empty() {
        phase
            .origin
            .as_mut()
            .ok_or(Error::Invalid("A band fill has no composition"))?
            .band_maps = Some(maps);
    }
    let sizes = measure
        .map(|DensityMeasure { fine_end, .. }| -> Result<_, Error> {
            let replaced: Vec<_> = records
                .iter()
                .flat_map(|r| r.faces.iter().copied())
                .collect();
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
            Ok(crate::density_inset::SizeChange {
                before: crate::density_inset::region_sizes(
                    source,
                    &replaced,
                    &HashMap::new(),
                    fine_end,
                )?,
                after: crate::density_inset::region_sizes(
                    scored,
                    &created,
                    &HashMap::new(),
                    fine_end,
                )?,
            })
        })
        .transpose()?;
    let surface = match band_fit(source, &phase, &moved, &records, budget) {
        Ok(fit) => fit,
        Err(Error::Timeout) => {
            limited = true;
            crate::disk_input::SurfaceFit::Unmeasured
        }
        Err(error) => return Err(error.into()),
    };
    Ok(BandFinished {
        phase,
        moved,
        records,
        sizes,
        limited,
        choices,
        surface,
    })
}
