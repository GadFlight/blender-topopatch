// SPDX-License-Identifier: CC0-1.0
//! Whole-region inset candidates: wrap a quad core in rim rows, fit, map and measure.
//!
//! The retained rim search chooses the core families and their row counts, fits candidates
//! in parallel, then selects a winner against the requested physical density.
use crate::{
    Point, Point64,
    adaptive::{FitTrials, Input},
    budget::Budget,
    errors::Error,
    goal_projection::GoalProjection,
    work_queue::Expanded,
};
use pyo3::prelude::*;
use rayon::prelude::*;
use std::collections::BTreeSet;

/// A candidate's job index, fitted working layout, physical layout, and the physical
/// median face area by covered surface area.
type Measured = (usize, Expanded, Expanded, f64);

/// `rows` rings of quads between the fixed rim and the core, whose own rim moves inward.
///
/// Each new ring steps toward the mean center of the core faces at a rim vertex, which
/// follows a strip through bends and concave boundaries. `concentric` instead scales the
/// core about the rim's centroid so the rings enclose equal shares of the area.
pub(crate) fn wrap(
    boundary: usize,
    core: &[Point64],
    faces: &[[usize; 4]],
    rows: usize,
    concentric: bool,
) -> Input {
    let narrow =
        |points: &[Point64]| -> Vec<Point> { points.iter().map(|p| p.map(|v| v as f32)).collect() };
    let quads = |faces: &[[usize; 4]], shift: usize| -> Vec<Vec<usize>> {
        faces
            .iter()
            .map(|face| face.iter().map(|&v| v + shift).collect())
            .collect()
    };
    if rows == 0 {
        return (boundary, narrow(core), quads(faces, 0));
    }
    let n = boundary;
    let mut points: Vec<Point64> = Vec::with_capacity(core.len() + rows * n);
    let mut inner = core[n..].to_vec();
    if concentric {
        let mut center = [0.; 3];
        for p in &core[..n] {
            for k in 0..3 {
                center[k] += p[k];
            }
        }
        let center = center.map(|v| v / n as f64);
        let count = faces.len() as f64;
        let scale = (count / (count + (rows * n) as f64)).sqrt();
        for i in 0..=rows {
            let factor = (1. - (1. - scale * scale) * i as f64 / rows as f64).sqrt();
            points.extend(
                core[..n]
                    .iter()
                    .map(|p| std::array::from_fn(|k| center[k] + (p[k] - center[k]) * factor)),
            );
        }
        for p in &mut inner {
            *p = std::array::from_fn(|k| center[k] + (p[k] - center[k]) * scale);
        }
    } else {
        let mut sums = vec![[0.; 3]; n];
        let mut counts = vec![0usize; n];
        for face in faces {
            let mut center = [0.; 3];
            for &v in face {
                for k in 0..3 {
                    center[k] += core[v][k];
                }
            }
            let center = center.map(|v| v / 4.);
            for &v in face {
                if v < n {
                    for k in 0..3 {
                        sums[v][k] += center[k];
                    }
                    counts[v] += 1;
                }
            }
        }
        for i in 0..=rows {
            let fraction = i as f64 / (rows + 1) as f64;
            points.extend((0..n).map(|v| {
                std::array::from_fn(|k| {
                    core[v][k] + (sums[v][k] / counts[v] as f64 - core[v][k]) * fraction
                })
            }));
        }
    }
    points.extend(inner);
    let mut mesh = Vec::with_capacity(faces.len() + rows * n);
    for row in 0..rows {
        mesh.extend((0..n).map(|i| {
            let next = (i + 1) % n;
            vec![
                row * n + i,
                row * n + next,
                row * n + next + n,
                row * n + i + n,
            ]
        }));
    }
    mesh.extend(quads(faces, rows * n));
    (boundary, narrow(&points), mesh)
}

/// Face area at the median and at the tail of covered surface area: the 95th percentile,
/// or the 5th for `fine_end`. Areas use Blender's ordered float32 Newell terms, as
/// `batch_area.Area.face_areas` does.
pub(crate) fn size_percentiles(
    points: &[Point],
    faces: &[Vec<usize>],
    fine_end: bool,
) -> (f64, f64) {
    let sizes = faces
        .iter()
        .map(|face| newell_area(face.iter().map(|&v| points[v])))
        .collect();
    measure_sizes(sizes, Some(if fine_end { 0.05 } else { 0.95 }))
}

pub(crate) use crate::mesh_input::newell_area;

pub(crate) fn region_sizes(
    source: &crate::region_context::RegionContext,
    faces: &[usize],
    overrides: &std::collections::HashMap<usize, Point>,
    fine_end: bool,
) -> Result<(f64, f64), Error> {
    if faces
        .iter()
        .any(|&row| row >= source.flags.hidden_faces.len())
        || overrides
            .keys()
            .any(|&row| row >= source.flags.hidden_vertices.len())
    {
        return Err(Error::Invalid("Invalid density measure rows"));
    }
    let sizes = faces
        .iter()
        .map(|&row| {
            newell_area(source.corners(row).iter().map(|&v| {
                let row = v as usize;
                overrides
                    .get(&row)
                    .copied()
                    .unwrap_or_else(|| source.point(row))
            }))
        })
        .collect();
    Ok(measure_sizes(
        sizes,
        Some(if fine_end { 0.05 } else { 0.95 }),
    ))
}

pub(crate) fn physical_fit(
    source: &crate::region_context::RegionContext,
    faces: impl IntoIterator<Item = usize>,
    target_area: f64,
    point: impl Fn(usize) -> Point,
    budget: &Budget,
) -> Result<Option<(f64, f64)>, Error> {
    budget.check()?;
    let (mut area, mut signed, mut error) = (0., 0., 0.);
    for f in faces {
        budget.check()?;
        let a = f64::from(crate::mesh_input::displayed_area_by(
            source.corners(f),
            &point,
        ));
        if a > 0. && a.is_finite() {
            let delta = (target_area / a).ln();
            area += a;
            signed += a * delta;
            error += a * delta.abs();
        }
    }
    Ok((area > 0.).then(|| ((signed / area).exp(), (error / area).exp())))
}

fn size_median(points: &[Point], faces: &[Vec<usize>]) -> f64 {
    let sizes = faces
        .iter()
        .map(|face| newell_area(face.iter().map(|&v| points[v])))
        .collect();
    measure_sizes(sizes, None).0
}

/// Why an Alt Density request above 1x is refused: its fill is coarser than the source.
///
/// Sizes are (median, tail) face areas. Adaptive Density (inset) fits a face count
/// and is judged by that count instead.
pub(crate) fn coarsening(
    inset: bool,
    factor: f64,
    before: (f64, f64),
    after: (f64, f64),
) -> Option<String> {
    (!inset && factor > 1. && reversed_spacing(factor, before, after)).then(|| {
        format!(
            "This fill would coarsen the surface. Median face area would be {:.0}% of \
                 original and the 95th percentile {:.0}% (area-weighted).",
            100. * after.0 / before.0,
            100. * after.1 / before.1
        )
    })
}

/// Both measured area percentiles moved in the opposite direction to the request.
pub(crate) fn reversed_spacing(factor: f64, before: (f64, f64), after: (f64, f64)) -> bool {
    before.0.min(before.1) > 0.
        && after.0.min(after.1) > 0.
        && ((factor > 1. && after.0 > before.0 * 1.00001 && after.1 > before.1 * 1.00001)
            || (factor < 1. && after.0 < before.0 / 1.00001 && after.1 < before.1 / 1.00001))
}

fn measure_sizes(mut sizes: Vec<f32>, tail: Option<f64>) -> (f64, f64) {
    if sizes.is_empty() {
        return (0., 0.);
    }
    sizes.sort_by(f32::total_cmp);
    let mut total = 0.;
    let covered: Vec<f64> = sizes
        .iter()
        .map(|&size| {
            total += f64::from(size);
            total
        })
        .collect();
    let at = |share: f64| {
        let index = covered.partition_point(|&value| value < share * total);
        f64::from(sizes[index.min(sizes.len() - 1)])
    };
    (at(0.5), tail.map_or(0., at))
}

struct Search<'a> {
    normal: Point,
    masks: &'a [u8],
    tolerance: f64,
    goal: Option<&'a GoalProjection>,
    budget: Budget,
}
impl Search<'_> {
    fn check(&self) -> Result<(), Error> {
        self.budget.check()
    }
    /// The first relaxation trial that passes screening and the publication checks.
    fn fitted(&self, input: Input) -> Result<Option<Expanded>, Error> {
        let mut trials = match FitTrials::new(&input, self.normal, self.budget.remaining(), &|| {
            self.check()
        }) {
            Ok(trials) => trials,
            // An unsolvable candidate is skipped, as the fitting queue reports it.
            Err(Error::Solve(..)) => return Ok(None),
            Err(error) => return Err(error),
        };
        while let Some(trial) = trials.next(&|| self.check())? {
            if crate::validation::possible(&trial, &input.2, self.normal, &|| self.check(), false)?
                && crate::validation::trial_checks_owned(&trial, &input.2, self.normal, &|| {
                    self.check()
                })? == Some(true)
            {
                return Ok(Some(Expanded::mapped(input.0, trial, input.2.clone())));
            }
        }
        Ok(None)
    }
    /// A concentric wrap is published as built when its faces pass the finished-patch checks.
    fn checked(&self, input: Input) -> Result<Option<Expanded>, Error> {
        let (boundary, points, faces) = input;
        let (_, faces) = crate::validation::checked_faces_owned(
            &points,
            faces,
            Some(self.normal),
            &self.budget,
        )?;
        Ok(faces.map(|faces| Expanded::mapped(boundary, points, faces)))
    }
    /// The physical layout, or None when symmetry or the goal refuses the working one.
    fn physical(&self, fit: &Expanded) -> Result<Option<Expanded>, Error> {
        self.check()?;
        if fit
            .reflection_maps(self.masks, self.tolerance, &self.budget)?
            .is_none()
        {
            return Ok(None);
        }
        match self.goal {
            Some(goal) => Ok(goal.mapped(fit, &self.budget)?.map(|(mapped, _)| mapped)),
            None => Ok(Some(fit.clone())),
        }
    }
    fn measured(
        &self,
        index: usize,
        fit: Option<Expanded>,
        measure_area: bool,
    ) -> Result<Option<Measured>, Error> {
        let Some(fit) = fit else {
            return Ok(None);
        };
        let Some(mapped) = self.physical(&fit)? else {
            return Ok(None);
        };
        let median = if measure_area {
            size_median(&mapped.input.1, &mapped.input.2)
        } else {
            0.
        };
        Ok(Some((index, fit, mapped, median)))
    }
}

/// Working winner and, when available, its physical input and smoothed geometry.
type InsetFit = (Expanded, Option<(Expanded, Expanded)>);

type Smoothed = Option<(f64, Expanded)>;

struct RelaxSamples {
    surface: Option<crate::physical_relax::GuideMesh>,
    masks: Vec<u8>,
    tolerance: f64,
    guide: Option<std::sync::Arc<crate::surface_projector::TriangleDistance>>,
    insertion_order: std::collections::VecDeque<u64>,
    samples: std::collections::HashMap<u64, (Expanded, Smoothed)>,
    elements: usize,
}

/// Owned by one undo-verified density browsing configuration. The geometry hash
/// only locates the sample; complete mesh equality is required for a hit.
#[derive(Default)]
pub(crate) struct InsetCache {
    domains: Vec<RelaxSamples>,
}

impl InsetCache {
    fn domain(
        &mut self,
        surface: &Option<crate::physical_relax::GuideMesh>,
        masks: &[u8],
        tolerance: f64,
    ) -> Option<&mut RelaxSamples> {
        if surface
            .as_ref()
            .is_some_and(|(pts, faces)| pts.len() + faces.len() > 65_536)
        {
            return None;
        }
        if let Some(index) = self
            .domains
            .iter()
            .position(|d| d.masks == masks && d.tolerance == tolerance && &d.surface == surface)
        {
            return Some(&mut self.domains[index]);
        }
        if self.domains.len() == 8 {
            self.domains.remove(0);
        }
        self.domains.push(RelaxSamples {
            surface: surface.clone(),
            masks: masks.to_vec(),
            tolerance,
            guide: None,
            samples: Default::default(),
            insertion_order: Default::default(),
            elements: 0,
        });
        self.domains.last_mut()
    }
}

type Ranked = (f64, usize, usize, Expanded, Expanded, f64, f64);

/// Blender stores fitted stations in a float property. Recover an exact face
/// count before changing reference counts or looking one integer step away.
pub(crate) fn target_count(reference: usize, factor: f64, scan: i32) -> f64 {
    let count = reference as f64 * factor;
    if scan != 0 && (count.round() / reference as f64) as f32 == factor as f32 {
        count.round()
    } else {
        count
    }
}

pub(crate) fn density_distance(station: f64, factor: f64, scan: i32) -> Option<f64> {
    let delta = (station / factor).ln();
    (scan == 0 || (station as f32 - factor as f32) * scan as f32 > 0.).then_some(delta.abs())
}

type InsetJob = (usize, usize, bool);

fn inset_jobs(
    boundary: usize,
    count: usize,
    reference: usize,
    factor: f64,
    scan: i32,
) -> Vec<(f64, InsetJob)> {
    if count > 65536 {
        return Vec::new();
    }
    let limit = (65536 - count) / boundary;
    let target = ((boundary / 2 - 1) as f64).max(reference as f64 * factor);
    let rows = (((target - count as f64) / boundary as f64).round_ties_even() as usize).min(limit);
    // Keep the original-resolution neighborhood available in either direction.
    let base = ((reference.saturating_sub(count) as f64 / boundary as f64).round_ties_even()
        as usize)
        .min(limit);
    let mut wrapped = BTreeSet::from([0]);
    for center in [base, rows] {
        wrapped.extend(center.saturating_sub(3)..=(center + 3).min(limit));
    }
    if factor > 1. {
        // Face counts only estimate the physical density. Cover the gap between
        // the original and requested counts for both ways of adding rings.
        for quarter in 1..4 {
            let center = base + (rows - base) * quarter / 4;
            wrapped.extend(center.saturating_sub(1)..=(center + 1).min(limit));
        }
    }
    let mut radial = wrapped.clone();
    if factor > 1. && rows > 0 {
        radial.extend(
            [1.25, 1.5, 2.].map(|s| ((rows as f64 * s).round_ties_even() as usize).min(limit)),
        );
    }
    wrapped
        .iter()
        .map(|&k| (k, false))
        .chain(radial.iter().map(|&k| (k, true)))
        .enumerate()
        .filter_map(|(index, (k, concentric))| {
            let cost = density_distance(
                (count + k * boundary) as f64 / reference as f64,
                factor,
                scan,
            )?;
            Some((cost, (index, k, concentric)))
        })
        .collect()
}

/// Schedule the whole-region insets around one core. Rank each physical result in
/// job order so equal scores across cores preserve the first accepted candidate.
#[allow(clippy::too_many_arguments)]
fn inset_candidates(
    boundary: usize,
    mut points: Vec<Point64>,
    mut faces: Vec<[usize; 4]>,
    grid: Option<(usize, usize)>,
    owner: Option<&Expanded>,
    normal: Point,
    masks: Vec<u8>,
    tolerance: f64,
    goal: Option<&GoalProjection>,
    reference: usize,
    factor: f64,
    scan: i32,
    baseline: Option<(f64, f64)>,
    jobs: &[InsetJob],
    seconds: Option<f64>,
    check_job: impl Fn(usize) -> Result<(), Error> + Sync,
) -> Result<(Vec<Ranked>, bool), Error> {
    if !crate::budget::valid_seconds(seconds)
        || !factor.is_finite()
        || factor <= 0.
        || reference == 0
        || boundary < 4
    {
        return Err(Error::Invalid("Invalid inset density request"));
    }
    let budget = Budget::start(seconds);
    if let Some(core) = owner {
        if grid.is_some() || boundary != core.input.0 || !points.is_empty() || !faces.is_empty() {
            return Err(Error::Invalid("Invalid retained inset core"));
        }
        points = core.input.1.iter().map(|p| p.map(f64::from)).collect();
        faces = core
            .input
            .2
            .iter()
            .map(|f| {
                f.as_slice()
                    .try_into()
                    .map_err(|_| Error::Invalid("Invalid retained inset quad"))
            })
            .collect::<Result<_, _>>()?;
    }
    if let Some((start, width)) = grid {
        if boundary < 4
            || !boundary.is_multiple_of(2)
            || points.len() != boundary
            || !faces.is_empty()
            || points.iter().flatten().any(|v| !v.is_finite())
            || start >= boundary
            || width == 0
            || width >= boundary / 2
        {
            return Err(Error::Invalid("Invalid inset density grid core"));
        }
        let ring: Vec<Point> = points.iter().map(|p| p.map(|v| v as f32)).collect();
        let spec = (width, boundary / 2 - width, Vec::new(), start);
        let layout = crate::layout::generate(&spec, boundary, || budget.check())?;
        let (_, positioned, quads) = crate::adaptive::position(&ring, &layout);
        points.extend(positioned[boundary..].iter().map(|p| p.map(f64::from)));
        faces = quads
            .iter()
            .map(|face| [face[0], face[1], face[2], face[3]])
            .collect();
    }
    let mut rim_faces = vec![0usize; boundary.min(points.len())];
    for face in &faces {
        for &v in face {
            if v < rim_faces.len() {
                rim_faces[v] += 1;
            }
        }
    }
    if boundary < 4
        || boundary > points.len()
        || points.iter().flatten().any(|v| !v.is_finite())
        || normal.iter().any(|v| !v.is_finite())
        || faces.is_empty()
        || faces.iter().any(|face| {
            face.iter().any(|&v| v >= points.len())
                || face.iter().enumerate().any(|(i, v)| face[..i].contains(v))
        })
        || rim_faces.contains(&0)
        || !tolerance.is_finite()
        || tolerance < 0.
        || masks.iter().any(|&mask| !(1..=7).contains(&mask))
        || masks.iter().copied().collect::<BTreeSet<_>>().len() != masks.len()
    {
        return Err(Error::Invalid("Invalid inset density candidates"));
    }
    let search = Search {
        normal,
        masks: &masks,
        tolerance,
        goal,
        budget,
    };
    let measured = {
        jobs.par_iter()
            .map(|&(index, k, concentric)| {
                check_job(index)?;
                search.check()?;
                let input = wrap(boundary, &points, &faces, k, concentric);
                let fit = if concentric {
                    search.checked(input)?
                } else {
                    search.fitted(input)?
                };
                search.measured(index, fit, baseline.is_some())
            })
            .collect::<Vec<_>>()
    };
    let mut ranked = Vec::new();
    let mut timed_out = false;
    for result in measured {
        let (index, fit, mapped, median) = match result {
            Ok(Some(row)) => row,
            Ok(None) => continue,
            Err(Error::Timeout) => {
                timed_out = true;
                continue;
            }
            Err(error) => return Err(error),
        };
        let made = fit.input.2.len();
        let station = made as f64 / reference as f64;
        let Some(cost) = density_distance(station, factor, scan) else {
            continue;
        };
        let area_error = match baseline {
            Some((original, _)) if original > 0. && median > 0. => {
                (median / original * station).ln().abs()
            }
            Some(_) => continue,
            None => 0.,
        };
        ranked.push((cost, made, index, fit, mapped, station, area_error));
    }
    Ok((ranked, timed_out))
}

/// Select the complete inset layout, including the smoothed physical shortlist.
#[allow(clippy::too_many_arguments)]
pub(crate) fn inset_owned(
    py: Python<'_>,
    outside: &crate::flow::OutsideContext,
    queue: &mut crate::rim_quality::RimQueue,
    normal: Point,
    masks: Vec<u8>,
    tolerance: f64,
    goal: Option<&GoalProjection>,
    reference: usize,
    factor: f64,
    scan: i32,
    relax: bool,
    baseline: Option<(f64, f64)>,
    seconds: Option<f64>,
    source_surface: Option<crate::physical_relax::GuideMesh>,
    scoring_source: Option<&crate::disk_input::RowSource>,
    cache: Option<&mut InsetCache>,
) -> PyResult<Option<InsetFit>> {
    let ring = queue.points.clone();
    let n = ring.len();
    if n < 4
        || !n.is_multiple_of(2)
        || !crate::budget::valid_seconds(seconds)
        || !factor.is_finite()
        || factor <= 0.
        || reference == 0
        || !tolerance.is_finite()
        || tolerance < 0.
        || masks.iter().any(|m| !(1..=7).contains(m))
    {
        return Err(Error::Invalid("Invalid inset density search").into());
    }
    let budget = Budget::start(seconds);
    let mut samples = cache.and_then(|c| c.domain(&source_surface, &masks, tolerance));
    let miss = |error: f64| (error - crate::fill_score::DENSITY_BAND.ln()).max(0.);
    let quality = |mapped: &Expanded, error: f64, extra: f64| -> Result<Expanded, Error> {
        let (flow, _) = crate::flow::rank_input(&mapped.input, outside, &|| budget.check())?;
        crate::disk_input::RowSource::weighted(
            scoring_source,
            mapped,
            reference,
            &flow,
            &budget,
            "density inset",
            reference as f64 * factor,
            miss(error),
            extra,
        )
    };
    let compare = |a: &Ranked, b: &Ranked| {
        a.0.total_cmp(&b.0)
            .then(a.1.cmp(&b.1))
            .then(a.6.total_cmp(&b.6))
            .then(a.2.cmp(&b.2))
    };
    let mut ranked = Vec::new();
    let mut retained_guide = samples.as_ref().and_then(|store| store.guide.clone());
    let mut finish = |mut ranked: Vec<Ranked>| -> PyResult<Option<InsetFit>> {
        if ranked.is_empty() {
            return Ok(None);
        }
        ranked.sort_by(compare);
        let Some((a, _)) = baseline.filter(|_| relax) else {
            let budget = &budget;
            return py
                .detach(|| -> Result<_, Error> {
                    let mut best = None;
                    for (error, count, index, fit, mapped, _, spacing) in ranked {
                        if best
                            .as_ref()
                            .is_some_and(|((old, _, _, _), _)| miss(error) > *old)
                        {
                            break;
                        }
                        if crate::band_intersection::valid(
                            &mapped.input.1,
                            &mapped.input.2,
                            budget,
                        )? {
                            let rated = quality(&mapped, error, spacing)?;
                            let rank = (miss(error), rated.key()[1], count, index);
                            let mut fit = fit;
                            fit.candidate = rated.candidate;
                            if best.as_ref().is_none_or(|(old, _)| rank < *old) {
                                best = Some((rank, fit));
                            }
                        }
                    }
                    Ok(best.map(|(_, fit)| (fit, None)))
                })
                .map_err(PyErr::from);
        };
        if retained_guide.is_none()
            && let Some(mesh) = &source_surface
        {
            retained_guide = Some(std::sync::Arc::new(
                py.detach(|| crate::physical_relax::guide(mesh, &budget))?,
            ));
            if let Some(store) = samples.as_deref_mut() {
                store.guide.clone_from(&retained_guide);
            }
        }
        let guide = retained_guide.as_deref();
        py.detach(|| {
            let mut best: Option<((f64, f64, usize, usize), InsetFit)> = None;
            for rows in ranked.chunk_by(|a, b| a.1 == b.1) {
                if best
                    .as_ref()
                    .is_some_and(|(key, _)| miss(rows[0].0) > key.0)
                {
                    break;
                }
                let mut seen = BTreeSet::new();
                let distinct: Vec<_> = rows
                    .iter()
                    .filter(|row| rows.len() == 1 || seen.insert(row.3.geometry_key()))
                    .collect();
                let sizes = distinct
                    .par_iter()
                    .map(|row| {
                        let key = samples.as_ref().map(|_| row.4.geometry_key());
                        if let Some((input, value)) =
                            key.and_then(|k| samples.as_ref()?.samples.get(&k))
                            && input.input == row.4.input
                        {
                            return Ok((None, value.clone()));
                        }
                        let value = crate::physical_relax::run_guided(
                            &row.4,
                            &masks,
                            tolerance,
                            &[],
                            &budget,
                            guide,
                        )?
                        .ok()
                        .map(|s| (size_median(&s.input.1, &s.input.2), s));
                        Ok((key, value))
                    })
                    .collect::<Result<Vec<_>, Error>>()?;
                for (row, (key, sizes)) in distinct.iter().zip(sizes) {
                    if let (Some(store), Some(k)) = (samples.as_deref_mut(), key) {
                        let size = row.4.input.1.len()
                            + row.4.input.2.len()
                            + sizes
                                .as_ref()
                                .map_or(0, |(_, s)| s.input.1.len() + s.input.2.len());
                        if size <= 65_536 {
                            if store.samples.contains_key(&k) {
                                store.insertion_order.retain(|&old| old != k);
                                store.insertion_order.push_front(k);
                            }
                            while store.samples.contains_key(&k) || store.elements + size > 65_536 {
                                let oldest = store.insertion_order.pop_front().unwrap();
                                let (old, relaxed) = store.samples.remove(&oldest).unwrap();
                                store.elements -= old.input.1.len()
                                    + old.input.2.len()
                                    + relaxed
                                        .as_ref()
                                        .map_or(0, |(_, s)| s.input.1.len() + s.input.2.len());
                            }
                            store.insertion_order.push_back(k);
                            store.samples.insert(k, (row.4.clone(), sizes.clone()));
                            store.elements += size;
                        }
                    }
                    let Some((median, relaxed)) = sizes else {
                        continue;
                    };
                    if median <= 0. {
                        continue;
                    }
                    let area_error = (median / a * row.5).ln().abs();
                    let relaxed = quality(&relaxed, row.0, area_error)?;
                    let key = (miss(row.0), relaxed.key()[1], row.1, row.2);
                    // A successful guided relaxation has already passed the full intersection check.
                    if best.as_ref().is_none_or(|old| key < old.0) {
                        let mut fit = row.3.clone();
                        fit.candidate = relaxed.candidate.clone();
                        let finished = guide.map(|_| (row.4.clone(), relaxed));
                        best = Some((key, (fit, finished)));
                    }
                }
            }
            Ok::<_, Error>(best.map(|(_, fit)| fit))
        })
        .map_err(Into::into)
    };
    let tracing = std::env::var_os("TOPOPATCH_TRACE_FILL_WORKFLOW").is_some();
    let evaluate = |core: Option<&Expanded>, grid: Option<(usize, usize)>, jobs: &[InsetJob]| {
        budget.check()?;
        let points = if grid.is_some() {
            ring.iter().map(|p| p.map(f64::from)).collect()
        } else {
            Vec::new()
        };
        let started = tracing.then(std::time::Instant::now);
        let result = inset_candidates(
            n,
            points,
            Vec::new(),
            grid,
            core,
            normal,
            masks.clone(),
            tolerance,
            goal,
            reference,
            factor,
            scan,
            baseline,
            jobs,
            budget.remaining(),
            |_| Ok(()),
        );
        if let Some(started) = started {
            eprintln!(
                "fill inset fit jobs={} results={} elapsed_ms={:.3}",
                jobs.len(),
                result.as_ref().map_or(0, |(rows, _)| rows.len()),
                started.elapsed().as_secs_f64() * 1000.
            );
        }
        result
    };
    // Count error is the first sort key and is known before fitting. Defer the
    // more distant jobs until all nearer fits have failed physical validation.
    let mut deferred = Vec::new();
    let mut schedule = Vec::new();
    let responsive = crate::budget::refinement_left(1.).is_some();
    type CoreInput<'a> = (Option<&'a Expanded>, Option<(usize, usize)>);
    let mut fit = |inputs: &[CoreInput<'_>]| -> PyResult<Option<InsetFit>> {
        let mut tasks = Vec::with_capacity(inputs.len());
        for &(core, grid) in inputs {
            let count = match (core, grid) {
                (Some(s), None) => s.input.2.len(),
                (None, Some((_, w))) => w * (n / 2 - w),
                _ => return Err(Error::Invalid("Missing inset core").into()),
            };
            let jobs = inset_jobs(n, count, reference, factor, scan);
            if responsive {
                tasks.push((
                    core,
                    grid,
                    jobs.into_iter().map(|(_, job)| job).collect::<Vec<_>>(),
                ));
            } else {
                let id = deferred.len();
                schedule.extend(jobs.into_iter().map(|(cost, job)| (cost, id, job)));
                deferred.push((core.cloned(), grid));
            }
        }
        if !responsive {
            return Ok(None);
        }
        let target = target_count(reference, factor, scan);
        let ready = |count: usize, expired: bool| {
            if scan != 0 {
                count as f64
                    == if scan > 0 {
                        target.floor() + 1.
                    } else {
                        target.ceil() - 1.
                    }
            } else {
                (expired && (count as f64 - target).abs() < (reference as f64 - target).abs())
                    || (count as f64 - target).abs() <= 0.005 * count as f64
            }
        };
        let evaluated = py.detach(|| {
            let run = |(core, grid, jobs): &(_, _, Vec<_>)| evaluate(*core, *grid, jobs);
            if tasks.len() == 1 {
                vec![run(&tasks[0])]
            } else {
                tasks.par_iter().map(run).collect::<Vec<_>>()
            }
        });
        // Rayon pulls ready core and fit work as workers become free. Consume
        // results in input order so speculation cannot bypass an earlier offer.
        let mut timed_out = false;
        for result in evaluated {
            match result {
                Ok((rows, expired)) => {
                    ranked.extend(rows);
                    timed_out |= expired;
                }
                Err(Error::Timeout) => timed_out = true,
                Err(error) => return Err(error.into()),
            }
            let expired = crate::budget::refinement_left(1.) == Some(0.);
            if ranked.iter().any(|r| ready(r.1, expired)) {
                let (now, later) = std::mem::take(&mut ranked)
                    .into_iter()
                    .partition(|r| ready(r.1, expired));
                ranked = later;
                if let Some(winner) = finish(now)? {
                    return Ok(Some(winner));
                }
            }
        }
        if timed_out {
            return finish(std::mem::take(&mut ranked))?
                .map_or_else(|| Err(Error::Timeout.into()), |winner| Ok(Some(winner)));
        }
        Ok(None)
    };
    let mut pairs = Vec::new();
    while pairs.len() < 12 && !queue.done() {
        pairs.extend(queue.next(py)?);
    }
    pairs.truncate(12);
    if factor < 1. {
        for pair in queue.density_partitions(reference as f64 * factor, 12) {
            if !pairs.contains(&pair) {
                pairs.push(pair);
            }
        }
    }
    // Opposite side midpoints on the plane admit a mirror-invariant rectangle
    // at every even width. Generic rim ranking can exhaust its shortlist on
    // off-axis starts before it tries any of these row counts.
    if let [mask @ (1 | 2 | 4)] = masks.as_slice() {
        let axis = mask.trailing_zeros() as usize;
        let fixed: Vec<_> = (0..n)
            .filter(|&i| f64::from(ring[i][axis]).abs() <= tolerance)
            .collect();
        if let [first, second] = fixed[..]
            && second - first == n / 2
            && (0..n).all(|i| {
                let other = ring[(2 * first + n - i) % n];
                (0..3)
                    .map(|k| {
                        let x = if k == axis { -ring[i][k] } else { ring[i][k] };
                        (f64::from(x) - f64::from(other[k])).powi(2)
                    })
                    .sum::<f64>()
                    <= tolerance * tolerance
            })
        {
            pairs.retain(|&(s, w)| {
                let corners = [s, (s + w) % n, (s + n / 2) % n, (s + n / 2 + w) % n];
                corners
                    .iter()
                    .all(|&i| corners.contains(&((2 * first + n - i) % n)))
            });
            let target = factor * reference as f64;
            let mut widths: Vec<_> = (2..n / 2).step_by(2).collect();
            widths.sort_by(|&a, &b| {
                let error = |w| ((w * (n / 2 - w)) as f64 - target).abs();
                error(a).total_cmp(&error(b))
            });
            for w in widths.into_iter().take(8) {
                let pair = ((first + n - w / 2) % n, w);
                if !pairs.contains(&pair) {
                    pairs.push(pair);
                }
            }
        }
    }
    // A rectangular core usually offers eight or more fits. A bounded
    // lookahead keeps competing cores available without materializing the full search.
    let lookahead = rayon::current_num_threads().div_ceil(8).max(1);
    let rectangles: Vec<_> = pairs
        .into_iter()
        .filter_map(|(start, width)| {
            let faces = width * (n / 2 - width);
            (faces <= 65536 && faces <= reference + n).then_some((None, Some((start, width))))
        })
        .collect();
    for inputs in rectangles.chunks(lookahead) {
        if let Some(winner) = fit(inputs)? {
            return Ok(Some(winner));
        }
    }
    if n >= 16 {
        let cores = py.detach(|| -> Result<Vec<_>, Error> {
            let check = || budget.check();
            let mut cores = Vec::new();
            // A tapered rim can fit two independent reductions across one row.
            // Keep a few physical corner partitions beside the rectangular cores.
            for (_, start, width, height) in
                crate::partition::ranked(&ring, &vec![3; n], 4, &check)?
                    .into_iter()
                    .filter(|p| p.2 >= 7)
                    .take(4)
            {
                let edits = crate::partition::separated(width, height / 2, -2, 0);
                let spec = (width, height, edits.to_vec(), start);
                let layout = crate::layout::generate(&spec, n, check)?;
                if layout.4.len() <= 65536 && layout.4.len() <= reference + n {
                    let (rim, points, faces) = crate::adaptive::position(&ring, &layout);
                    cores.push(Expanded::mapped(rim, points, faces));
                }
            }
            Ok(cores)
        })?;
        for core in &cores {
            if let Some(winner) = fit(&[(Some(core), None)])? {
                return Ok(Some(winner));
            }
        }
    }
    if let Some(quads) =
        py.detach(|| crate::density_plan::minimum::faces(&ring, normal, || budget.check()))?
        && let Some(winner) = fit(&[(Some(&Expanded::mapped(n, ring.to_vec(), quads)), None)])?
    {
        return Ok(Some(winner));
    }
    match crate::concentric::visible_center(&ring, normal) {
        Ok(center) => {
            let mut points = ring.to_vec();
            points.push(center);
            for phase in 0..2 {
                let faces = (phase..n)
                    .step_by(2)
                    .map(|i| vec![i, (i + 1) % n, (i + 2) % n, n])
                    .collect();
                if let Some(winner) =
                    fit(&[(Some(&Expanded::mapped(n, points.clone(), faces)), None)])?
                {
                    return Ok(Some(winner));
                }
            }
        }
        Err(err) if err.is_instance_of::<crate::errors::SolveError>(py) => (),
        Err(err) => return Err(err),
    }
    if let Some(winner) = finish(ranked)? {
        return Ok(Some(winner));
    }
    // Every job with this count error must compete before a winner is final.
    // Stable sorting keeps core and job order for identical rankings.
    schedule.sort_by(|a, b| a.0.total_cmp(&b.0));
    // Different cores rarely share a count, so one group seldom fills the workers. Fit
    // the next few groups together, then rank them in their original order: the winner
    // is the one the group-by-group search would have found.
    let groups: Vec<_> = schedule.chunk_by(|a, b| miss(a.0) == miss(b.0)).collect();
    let workers = rayon::current_num_threads().max(1);
    let mut start = 0;
    while start < groups.len() {
        let mut end = start + 1;
        let mut queued = groups[start].len();
        while end < groups.len() && queued + groups[end].len() <= workers {
            queued += groups[end].len();
            end += 1;
        }
        let mut jobs = std::collections::BTreeMap::<usize, Vec<InsetJob>>::new();
        for entry in groups[start..end].iter().flat_map(|group| group.iter()) {
            jobs.entry(entry.1).or_default().push(entry.2);
        }
        let families: Vec<_> = jobs.iter().collect();
        if tracing {
            eprintln!(
                "fill inset dispatch workers={workers} jobs={queued} cores={}",
                families.len()
            );
        }
        let results: Vec<_> = py.detach(|| {
            families
                .par_iter()
                .map(|&(&family, list)| {
                    let (core, grid) = &deferred[family];
                    (family, evaluate(core.as_ref(), *grid, list))
                })
                .collect()
        });
        let mut fitted = std::collections::BTreeMap::new();
        let mut timed_out = false;
        for (family, result) in results {
            match result {
                Ok((rows, expired)) => {
                    timed_out |= expired;
                    fitted.insert(family, rows)
                }
                Err(Error::Timeout) => {
                    timed_out = true;
                    fitted.insert(family, Vec::new())
                }
                Err(error) => return Err(error.into()),
            };
        }
        for group in &groups[start..end] {
            let mut candidates = Vec::new();
            for family in group.chunk_by(|a, b| a.1 == b.1) {
                let rows = fitted
                    .get_mut(&family[0].1)
                    .expect("every scheduled family was fitted");
                let (mine, rest): (Vec<_>, Vec<_>) = std::mem::take(rows)
                    .into_iter()
                    .partition(|row| family.iter().any(|entry| entry.2.0 == row.2));
                *rows = rest;
                candidates.extend(mine);
            }
            if let Some(winner) = finish(candidates)? {
                return Ok(Some(winner));
            }
        }
        if timed_out {
            return Err(Error::Timeout.into());
        }
        start = end;
    }
    Ok(None)
}

#[cfg(test)]
#[path = "../../tests/density_inset.rs"]
mod tests;

/// Source-relative intervals shared by both directions of the Density browser.
pub(crate) fn density_neighborhoods(station: f64, scan: i32) -> PyResult<Vec<(f64, f64, f64)>> {
    if !station.is_finite() || station <= 0.0 || !matches!(scan, -1 | 1) {
        return Err(Error::Invalid("Invalid density station or direction").into());
    }
    let decade = station.log10().floor() as i32;
    let mut anchors = vec![0.9, 0.96, 0.98];
    for power in decade - 2..=decade + 2 {
        for mantissa in [1., 1.25, 1.6, 2., 2.5, 3.2, 4., 5., 6.4, 8.] {
            anchors.push(mantissa * 10_f64.powi(power));
        }
    }
    anchors.sort_by(f64::total_cmp);
    let mut bins: Vec<_> = anchors
        .windows(3)
        .map(|a| ((a[0] * a[1]).sqrt(), a[1], (a[1] * a[2]).sqrt()))
        .collect();
    let i = bins
        .iter()
        .position(|&(_, _, upper)| station < upper)
        .unwrap_or(bins.len() - 1);
    if scan < 0 {
        bins.truncate(i + 1);
        bins.reverse();
    } else {
        bins.drain(..i);
    }
    Ok(bins)
}

/// Retain a comparably shaped alternative if substantially more rows exit cleanly
/// or it removes a quarter of the poles while preserving the winner's clean exits.
pub(crate) fn density_stop(
    rows: Vec<(f64, f64, usize, usize, usize)>,
    origin: f64,
    scan: i32,
) -> Option<usize> {
    ranked_stop(rows, origin, scan, false)
}

fn ranked_stop(rows: Vec<Stop>, origin: f64, scan: i32, next_count: bool) -> Option<usize> {
    let choices = || {
        rows.iter()
            .enumerate()
            .filter(|(_, row)| density_distance(row.0, origin, scan).is_some())
    };
    let (_, best) = choices().min_by(|(_, a), (_, b)| a.1.total_cmp(&b.1))?;
    choices()
        .filter(|(_, row)| {
            let (station, cost, exits, considered, poles) = **row;
            let more_exits = exits.saturating_sub(best.2) >= considered.div_ceil(10).max(2);
            let fewer_poles =
                exits >= best.2 && best.4.saturating_sub(poles) >= best.4.div_ceil(4).max(2);
            let allowance = 0.35 * (usize::from(more_exits) + usize::from(fewer_poles)) as f64;
            // A directional step may move less and leave fewer poles without
            // losing any exits. Compare total cost proportionally so a large
            // patch need not shed a quarter of its poles in one step.
            let cleaner_step =
                next_count && exits >= best.2 && poles < best.4 && cost <= 1.1 * best.1;
            std::ptr::eq(*row, best)
                || cleaner_step
                || (station as f32 != best.0 as f32 && allowance > 0. && cost <= best.1 + allowance)
        })
        .min_by(|(_, a), (_, b)| (a.0 - origin).abs().total_cmp(&(b.0 - origin).abs()))
        .map(|(index, _)| index)
}

pub(crate) type Stop = (f64, f64, usize, usize, usize);
type Interval = (f64, f64, f64);
type IntervalKey = (Interval, Option<(f64, i32)>);

/// Own the interval walk, including exact replay and invalidation of scored targets.
/// The adapter constructs one publication and scores its finished geometry per request.
#[pyclass]
#[derive(Default)]
pub(crate) struct DensityBrowser {
    intervals: std::collections::VecDeque<(IntervalKey, Vec<(Stop, f64)>)>,
    /// The fixed-border bound learned from earlier trials of this request.
    minimum: f64,
}

#[pymethods]
impl DensityBrowser {
    #[new]
    fn new() -> Self {
        Self::default()
    }
}

/// A scored trial, whether its search finished, and the fixed-border bound it learned.
pub(crate) type Trial = (Option<Stop>, bool, f64);

/// Whether the target at an index is still needed once the first target's trial is known.
pub(crate) type Needed<'a> = dyn Fn(usize, &PyResult<Trial>) -> bool + 'a;

/// Runs one interval's targets, given in preference order, and returns their trials in
/// that order. The first target always runs; any other target the first one's trial
/// makes unnecessary (`Needed`) has no result.
pub(crate) type Trials<'a> =
    dyn FnMut(&[f64], f64, f64, &Needed<'_>) -> Vec<Option<PyResult<Trial>>> + 'a;

impl DensityBrowser {
    /// Walk the density intervals from `station` and return the target of the chosen stop,
    /// or whether the walk reached a station already known. The last flag marks
    /// a result retained when another target in its interval timed out.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn walk_owned(
        &mut self,
        py: Python<'_>,
        station: f64,
        scan: i32,
        known: Option<f64>,
        movable_interfaces: bool,
        adjacent: Option<f64>,
        carried: &std::cell::Cell<Option<(Stop, f64)>>,
        trial: &mut Trials<'_>,
    ) -> PyResult<(Option<f64>, bool, bool)> {
        let bounded = |f| known.is_some_and(|k| density_distance(k, f, scan).is_none());
        let choose = |rows: &[(Stop, f64)]| {
            ranked_stop(
                rows.iter().map(|r| r.0).collect(),
                station,
                scan,
                adjacent.is_some(),
            )
        };
        for interval @ (lo, anchor, hi) in density_neighborhoods(station, scan)? {
            py.check_signals()?;
            if scan < 0 && hi <= self.minimum {
                break;
            }
            let record = |stage, target, result: Option<(Option<Stop>, bool)>| {
                let mut terms = vec![
                    ("target", target),
                    ("origin", station),
                    ("scan", scan as f64),
                    ("lower", lo),
                    ("upper", hi),
                ];
                if let Some((row, complete)) = result {
                    terms.push(("complete", f64::from(complete)));
                    if let Some((density, cost, exits, considered, poles)) = row {
                        terms.extend([
                            ("density", density),
                            ("cost", cost),
                            ("exits", exits as f64),
                            ("considered", considered as f64),
                            ("poles", poles as f64),
                        ]);
                    }
                }
                crate::candidate_audit::current().decision(stage, terms);
            };
            let chosen_stop = |target, winner: Stop| {
                crate::candidate_audit::current().decision(
                    "chosen stop",
                    vec![
                        ("target", target),
                        ("density", winner.0),
                        ("cost", winner.1),
                    ],
                )
            };
            let wide = hi / lo > 1.12;
            let directional = lo < station && station < hi;
            let directional_probe = !wide && directional;
            // Compare a mixed-material fill's directional probe with the ordinary
            // interval offers, even when the latter reproduce the current stop.
            let compare_material_probes = !wide && movable_interfaces;
            // A probe can land ahead of its target interval. Its finished geometry
            // stays in the adapter until its achieved count can compete here.
            let in_range = || carried.get().filter(|(row, _)| lo <= row.0 && row.0 < hi);
            // The material join uses the walk origin even outside its first interval.
            let cache_key = (
                interval,
                (directional || movable_interfaces).then_some((station, scan)),
            );
            if in_range().is_none()
                && let Some(pos) = self.intervals.iter().position(|(key, _)| *key == cache_key)
            {
                let rows = &self.intervals[pos].1;
                if let Some(index) = choose(rows) {
                    let (old, target) = rows[index];
                    if bounded(old.0) {
                        return Ok((None, true, false));
                    }
                    let (row, complete, min) = trial(&[target], lo, hi, &|_, _| false)
                        .pop()
                        .flatten()
                        .expect("the first target is always run")
                        .inspect_err(|error| {
                            if error.is_instance_of::<pyo3::exceptions::PyTimeoutError>(py) {
                                record("probe timeout", target, None);
                            }
                        })?;
                    record("cached probe", target, Some((row, complete)));
                    self.minimum = self.minimum.max(min);
                    if complete && row == Some(old) {
                        chosen_stop(target, old);
                        return Ok((Some(target), false, false));
                    }
                } else if adjacent.is_none() {
                    continue;
                }
                self.intervals.remove(pos);
            }
            // A wide interval compares the anchor with a second target; in a narrow one the
            // second is needed only when the anchor cannot move in the requested direction.
            // Inside the current interval, probe on the requested side of the station.
            // Every target the anchor's outcome may need runs together with it.
            // The anchor may round back to the current count. Probe the
            // requested side of the interval so Denser can still advance.
            let second = if wide {
                ((if directional && scan > 0 && station >= (lo * anchor).sqrt() {
                    hi
                } else {
                    lo
                }) * anchor)
                    .sqrt()
            } else {
                lo * (anchor / lo).sqrt().sqrt()
            };
            let mut targets = vec![anchor, second];
            if directional {
                let edge = if scan < 0 {
                    lo
                } else if station < anchor {
                    anchor
                } else {
                    hi
                };
                targets.push((station * edge).sqrt());
            }
            let ordinary = targets.len();
            if movable_interfaces && hi / lo < 1.12 {
                // Changing a material interface can make the realized count
                // lag behind the requested count. Keep the interval fixed.
                targets.extend([hi, hi * 1.04, hi * 1.08, hi * 1.12, hi * 1.16]);
            }
            let adjacent = adjacent.filter(|&target| lo <= target && target < hi);
            if let Some(target) = adjacent {
                targets.retain(|&other| other != target);
                targets.insert(0, target);
            }
            let fits = |row: &Stop| density_distance(row.0, station, scan).is_some();
            let unfinished = |anchor: &PyResult<Trial>| match anchor {
                Ok((row, done, _)) => row.is_none() && !done,
                Err(error) => error.is_instance_of::<pyo3::exceptions::PyTimeoutError>(py),
            };
            // An exact fit at the adjacent count is not special: every target competes
            // and the ranking keeps the best close-enough stop.
            let needed = |index: usize, anchor: &PyResult<Trial>| {
                if scan < 0 && matches!(anchor,Ok((_,_,floor)) if *floor as f32>=station as f32) {
                    return false;
                }
                if adjacent.is_some() || compare_material_probes {
                    return true;
                }
                if directional_probe && index < ordinary && index > 0 {
                    return index == 2 && !matches!(anchor, Ok((Some(row), ..)) if fits(row));
                }
                if index == 1 {
                    if unfinished(anchor) {
                        !directional
                    } else {
                        matches!(anchor, Ok((row, ..)) if wide || row.is_none())
                    }
                } else if index < ordinary {
                    // A completed anchor can still round back to the current station.
                    !matches!(anchor, Ok((Some(row), ..)) if fits(row))
                } else {
                    matches!(anchor, Ok((None, ..)))
                }
            };
            let mut rows = Vec::new();
            let mut complete = true;
            let mut timed_out = false;
            let mut expired = None;
            let results = trial(&targets, lo, hi, &needed);
            for (target, result) in targets.into_iter().zip(results) {
                let Some(result) = result else {
                    record("probe skipped", target, None);
                    continue;
                };
                let (row, done, min) = match result {
                    Ok(result) => result,
                    // A timed-out target leaves the interval unfinished; another target's
                    // fit still stands.
                    Err(error) if error.is_instance_of::<pyo3::exceptions::PyTimeoutError>(py) => {
                        complete = false;
                        record("probe timeout", target, None);
                        expired.get_or_insert(error);
                        continue;
                    }
                    Err(error) => return Err(error),
                };
                if std::env::var_os("TOPOPATCH_TRACE_FILL_WORKFLOW").is_some() {
                    eprintln!(
                        "density browser trial station={station} scan={scan} interval={interval:?} target={target} row={row:?} done={done}"
                    );
                }
                record("probe", target, Some((row, done)));
                self.minimum = self.minimum.max(min);
                // An unfinished interval is never cached.
                complete &= done;
                if let Some(score) = row {
                    if directional_probe && !compare_material_probes && !fits(&score) {
                        continue;
                    }
                    rows.push((score, target));
                    if !wide && !compare_material_probes && (adjacent.is_none() || fits(&score)) {
                        break;
                    }
                }
            }
            if let Some(offer) = in_range() {
                rows.push(offer);
                complete = false;
            }
            if let Some(error) = expired {
                if choose(&rows).is_none() {
                    return Err(error);
                }
                timed_out = true;
            }
            // An interval whose every target finished is remembered even when none fitted.
            let chosen = choose(&rows).map(|index| rows[index]);
            if complete {
                if self.intervals.len() == 128 {
                    self.intervals.pop_front();
                }
                self.intervals.push_back((cache_key, rows));
            }
            let Some((winner, target)) = chosen else {
                continue;
            };
            chosen_stop(target, winner);
            return Ok(if bounded(winner.0) {
                (None, true, timed_out)
            } else {
                (Some(target), false, timed_out)
            });
        }
        Ok((None, false, false))
    }
}

#[test]
fn direction_precedes_quality() {
    let best = (0.75, 3., 75, 100, 20);
    let costly = (0.77, 12., 0, 100, 40);
    assert_eq!(ranked_stop(vec![best, costly], 0.75, 1, false), Some(1));
    assert_eq!(ranked_stop(vec![best, costly], 0.76, 1, false), Some(1));
    assert_eq!(
        ranked_stop(vec![best, (0.73, 12., 0, 100, 40)], 0.75, -1, false),
        Some(1)
    );
    assert_eq!(ranked_stop(vec![best, costly], 0.77, 1, false), None);
}

#[test]
fn a_directional_step_accepts_a_slightly_costlier_nearer_stop() {
    let near = (1.18, 15.4, 0, 57, 1257);
    let far = (1.21, 14.7, 0, 57, 1317);
    assert_eq!(ranked_stop(vec![far, near], 1.17, 1, true), Some(1));
    assert_eq!(ranked_stop(vec![far, near], 1.17, 1, false), Some(0));
    let costly = (1.18, 17., 0, 57, 1257);
    assert_eq!(ranked_stop(vec![far, costly], 1.17, 1, true), Some(0));
}
