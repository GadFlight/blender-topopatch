// SPDX-License-Identifier: CC0-1.0
//! Redistribute complete face strips by physical area, retaining their shared contours.
use crate::candidate_audit::Part;
use crate::row_source::*;
use crate::work_queue::SlottedLayout;
use crate::{
    Point, budget::Budget, disk_input::DiskInput, errors::Error, vector::sub, work_queue::Expanded,
};
use std::collections::BTreeSet;
use std::collections::HashMap;
use std::sync::Arc;

/// Single-material generators in First Found order.
#[derive(Clone, Copy, Debug)]
enum Generator {
    Transition,
    Exact,
    Sections,
    Transverse,
    Ends,
    RimFront,
    Fan,
    Grid,
    /// A grid whose faces are as long as the border's edges, whatever the source's count.
    RimGrid,
    Radial,
    Inset,
    Strip,
    Front,
}

/// One generator and the count it aims at, as a multiple of the replaced faces.
#[derive(Clone, Copy)]
struct Job {
    generator: Generator,
    factor: Option<f64>,
}

/// How a generated fill ranks, compared in field order.
#[derive(Clone, Copy, Debug)]
pub struct OfferRank {
    /// The excess is infinite when the time ran out before the fill was measured.
    pub fit: crate::fill_score::Fit,
    pub outside_interval: f64,
    /// The fill's score; infinite when it was not measured.
    pub cost: f64,
}

/// A layout whose faces all take the first requested slot, or slot 0.
fn first_slot(layout: Expanded, slots: &[i32]) -> SlottedLayout {
    let slots = vec![slots.first().copied().unwrap_or(0); layout.input.faces.len()];
    SlottedLayout { layout, slots }
}

use crate::surface_projector::TriangleDistance;
use crate::vector::dot;

#[allow(clippy::too_many_arguments)]
pub fn build(
    disk: &DiskInput,
    slots: &[i32],
    masks: &[u8],
    axes: &[usize],
    factor: Option<f64>,
    spacing: usize,
    budget: &Budget,
) -> Result<Option<SlottedLayout>, Error> {
    let initial = build_candidate(disk, slots, masks, axes, factor, spacing, true, budget)
        .map_err(|error| {
            crate::face_checks::summarize(error, crate::face_checks::ROWS_FACE_FAILURE)
        })?;
    let Some(SlottedLayout { layout, .. }) = &initial else {
        return Ok(None);
    };
    let source = RowSource::shared(disk, budget)?;
    let folds = |layout: &Expanded, budget: &Budget| -> Result<bool, Error> {
        Ok(!source.unfolded(
            usize::MAX,
            &layout.input.points,
            &layout.input.faces,
            budget,
        )?)
    };
    let mut best_gap = match layout_gap(layout, &source, budget) {
        Ok(gap) => gap,
        Err(Error::Timeout) => return Ok(initial),
        Err(e) => return Err(e),
    };
    let mut best_folds = match folds(layout, budget) {
        Ok(folded) => folded,
        Err(Error::Timeout) => return Ok(initial),
        Err(e) => return Err(e),
    };
    let width = (source.area / layout.input.faces.len() as f64).sqrt();
    // Finishing refuses a fold its repair cannot clear, so one that does not fold beats one
    // that does, then the smaller gap wins; a folding best keeps the search going.
    /// How a rows fit ranks; the derived order compares the fields in declaration order.
    #[derive(PartialEq, PartialOrd)]
    struct FitKey {
        folded: bool,
        gap: f64,
    }
    let key = |folded: bool, gap: f64| FitKey { folded, gap };
    let mut low = budget.surface_tolerance;
    let mut high = best_gap / width;
    let mut best = initial;
    if high > low * 0.5
        && factor.is_some()
        && !budget.project_rows
        && slots.iter().all(|s| Some(s) == slots.first())
        && matches!(
            single_sheet(&disk.source, disk.ring.clone(), disk.faces.clone(), budget),
            Ok(false)
        )
    {
        let mut probe = budget.fraction(0.25);
        for target in [0.4, 0.48, 0.2] {
            let Some(SlottedLayout { layout, slots }) = &best else {
                break;
            };
            probe.retry_surface(low * target);
            match improve_coverage(disk, layout, slots, masks, axes, &source, best_gap, &probe) {
                Ok(Some(Coverage { fill, gap })) => {
                    let folded = match folds(&fill.layout, &probe) {
                        Ok(folded) => folded,
                        Err(Error::Timeout) => break,
                        Err(e) => return Err(e),
                    };
                    if key(folded, gap) < key(best_folds, best_gap) {
                        best = Some(fill);
                        (best_folds, best_gap) = (folded, gap);
                        high = gap / width;
                    }
                }
                Ok(None) => (),
                Err(Error::Timeout) => break,
                Err(error) => return Err(error),
            }
            if high <= low * 0.5 {
                break;
            }
        }
    }
    if high <= low && !best_folds {
        return Ok(best);
    }
    // Retain the first valid mesh. Probe tighter fits between its measured gap
    // and the request, leaving time for final assembly and exterior checks.
    let mut probe = budget.fraction(0.5);
    // For an adequate shallow result the existing construction may already have the
    // requested density and pole. Compare whole-disk contours when the first fit misses the surface.
    if !masks.is_empty()
        && slots.iter().all(|s| Some(s) == slots.first())
        && match single_sheet(&disk.source, disk.ring.clone(), disk.faces.clone(), &probe) {
            Ok(shallow) => shallow,
            Err(Error::Timeout) => return Ok(best),
            Err(e) => return Err(e),
        }
    {
        let candidate = transverse::build(
            disk,
            slots.first().copied().unwrap_or(0),
            masks,
            axes,
            factor,
            spacing,
            None,
            true,
            &probe,
        );
        match candidate {
            Ok(Some(transverse::RowFill { fill, .. })) => {
                match layout_gap(&fill.layout, &source, &probe)
                    .and_then(|gap| Ok((folds(&fill.layout, &probe)?, gap)))
                {
                    Ok((folded, gap)) if key(folded, gap) < key(best_folds, best_gap) => {
                        (best_folds, best_gap) = (folded, gap);
                        best = Some(fill);
                    }
                    Ok(_) => (),
                    Err(Error::Timeout) => return Ok(best),
                    Err(e) => return Err(e),
                }
            }
            Ok(None) | Err(Error::Solve { .. }) => (),
            Err(Error::Timeout) => return Ok(best),
            Err(e) => return Err(e),
        }
        if best_gap <= low * width && !best_folds {
            return Ok(best);
        }
    }
    probe.prefer_closer_rows = true;
    let mut target = low;
    for _ in 0..6 {
        probe.retry_surface(target);
        match build_candidate(disk, slots, masks, axes, factor, spacing, true, &probe) {
            Ok(Some(candidate)) => {
                let (folded, gap) = match layout_gap(&candidate.layout, &source, &probe)
                    .and_then(|gap| Ok((folds(&candidate.layout, &probe)?, gap)))
                {
                    Ok(found) => found,
                    Err(Error::Timeout) => break,
                    Err(e) => return Err(e),
                };
                if key(folded, gap) < key(best_folds, best_gap) {
                    (best_folds, best_gap) = (folded, gap);
                    best = Some(candidate);
                }
                high = target;
            }
            Ok(None) | Err(Error::Solve { .. }) => low = target,
            Err(Error::Timeout) => break,
            Err(e) => return Err(e),
        }
        if high - low <= 0.01 * high || best_gap <= budget.surface_tolerance * width && !best_folds
        {
            break;
        }
        target = (low + high) * 0.5;
    }
    Ok(best)
}

// A bridge between two fixed curves can have all its corners on the source
// while a triangle center cuts across the bend. Split a pair within its
// material, preserving all six outside edges and both curves.
fn fit_bridges(
    n: usize,
    points: &mut Vec<Point>,
    faces: &mut Vec<Vec<usize>>,
    labels: &mut Vec<i32>,
    source: &RowSource,
    budget: &Budget,
) -> Result<bool, Error> {
    let limit = budget.surface_tolerance * (source.area / faces.len() as f64).sqrt();
    let gap = |points: &[Point], face: &[usize]| -> Result<f64, Error> {
        let polygon: Vec<_> = face.iter().map(|&v| points[v]).collect();
        let mut worst = 0f64;
        for tri in crate::face_checks::triangles(&polygon) {
            let center = crate::vector::mean(tri.map(|i| polygon[i]).into_iter());
            worst = worst.max(source.guide.gap(center, budget)?);
        }
        Ok(worst)
    };
    let before = faces.len();
    let mut bad = source.reversals(n, points, faces, budget)?;
    for i in 0..before {
        let missed = gap(points, &faces[i])?;
        let folded = faces[i].iter().any(|&v| v < n) && faces[i].iter().any(|v| bad.contains(v));
        if (!folded && missed <= limit) || faces[i].len() != 4 {
            continue;
        }
        let mut best = None;
        let mut score = if folded {
            limit.max(missed) * 1.02
        } else {
            missed
        };
        let v = points.len();
        for k in 0..4 {
            for j in 0..faces.len() {
                if labels[i] != labels[j] || i == j {
                    continue;
                }
                let Some(rim) =
                    crate::region_context::untangle::quad_pair_rim(&faces[i], &faces[j], k)
                else {
                    continue;
                };
                for t in [0.5, 0.35, 0.65, 0.2, 0.8] {
                    let center = mix(points[rim[0]], points[rim[3]], t);
                    let nearest = source.guide.nearest(center, budget)?.point;
                    for weight in [1., 0.5, 0.] {
                        let p = mix(center, nearest, weight);
                        points.push(p);
                        for start in 0..2 {
                            let cells = [0, 2, 4].map(|t| {
                                vec![
                                    rim[(start + t) % 6],
                                    rim[(start + t + 1) % 6],
                                    rim[(start + t + 2) % 6],
                                    v,
                                ]
                            });
                            if cells
                                .iter()
                                .all(|cell| crate::face_checks::valid_indexed(points, cell))
                            {
                                let mut loss = source.guide.gap(p, budget)?;
                                for cell in &cells {
                                    loss = loss.max(gap(points, cell)?);
                                }
                                if loss < score {
                                    let mut trial = faces.clone();
                                    trial[i] = cells[0].clone();
                                    trial[j] = cells[1].clone();
                                    trial.push(cells[2].clone());
                                    let reversed = source.reversals(n, points, &trial, budget)?;
                                    if !reversed.is_subset(&bad) || (folded && reversed == bad) {
                                        continue;
                                    }
                                    if !crate::band_intersection::valid(points, &trial, budget)? {
                                        continue;
                                    }
                                    score = loss;
                                    best = Some(BridgeSplit {
                                        partner: j,
                                        center: p,
                                        cells,
                                        reversed,
                                    });
                                }
                            }
                        }
                        points.pop();
                    }
                    if score <= limit {
                        break;
                    }
                }
            }
        }
        if let Some(BridgeSplit {
            partner: j,
            center: p,
            cells: [a, b, c],
            reversed: remaining,
        }) = best
        {
            bad = remaining;
            points.push(p);
            faces[i] = a;
            faces[j] = b;
            faces.push(c);
            labels.push(labels[i]);
        }
    }
    Ok(faces.len() > before)
}

/// A quad pair split around a new center vertex: the partner face, the center, the three
/// replacement cells and the rim corners that still reverse afterwards.
struct BridgeSplit {
    partner: usize,
    center: Point,
    cells: [Vec<usize>; 3],
    reversed: BTreeSet<usize>,
}

/// The fill's points once its sharp folds are repaired, with the first `fixed` in place.
/// `None` when it does not fold or the repair fails.
pub fn unfolded_cells(
    points: &[Point],
    cells: &[Vec<usize>],
    fixed: usize,
    masks: &[u8],
    source: &Arc<RowSource>,
    budget: &Budget,
) -> Result<Option<Vec<Point>>, Error> {
    if source.unfolded(usize::MAX, points, cells, budget)? {
        return Ok(None);
    }
    let maps = if masks.is_empty() {
        Vec::new()
    } else {
        let layout = Expanded::mapped(fixed, points.to_vec(), cells.to_vec());
        match layout.reflection_maps(masks, crate::reflection::MIRROR_DISTANCE, budget)? {
            Some(maps) => maps.as_ref().clone(),
            None => return Ok(None),
        }
    };
    let records = [crate::unfold::GuidedFaces {
        guide: Some(source.clone()),
        faces: cells.to_vec(),
    }];
    let repaired =
        crate::unfold::unfold(points, fixed, &records, masks, &maps, usize::MAX, budget)?;
    Ok(repaired
        .filter(|repaired| !repaired.folded)
        .map(|repaired| repaired.points))
}

/// The fill with its sharp folds repaired as finishing repairs them, still valid and clear of
/// the surrounding surface. `None` when it does not fold or the repair fails.
fn unfolded_rows(
    disk: &DiskInput,
    fill: &SlottedLayout,
    masks: &[u8],
    axes: &[usize],
    source: &Arc<RowSource>,
    budget: &Budget,
) -> Result<Option<SlottedLayout>, Error> {
    let crate::adaptive::Input {
        boundary,
        points,
        faces,
    } = fill.layout.input.as_ref();
    let Some(points) = unfolded_cells(points, faces, *boundary, masks, source, budget)? else {
        return Ok(None);
    };
    // Clearing a fold can move the fill off the source. A fit back onto it is tried first.
    let mut fitted = points.clone();
    let refit = transverse::fit_coverage(&mut fitted, faces, *boundary, source, true, budget)?
        && fitted != points;
    for points in refit.then_some(fitted).into_iter().chain([points]) {
        let repaired = match verified(
            *boundary,
            points,
            faces.clone(),
            fill.slots.clone(),
            masks,
            axes,
            &[],
            source.area,
            source,
            budget,
        ) {
            Ok(repaired) => repaired,
            Err(Error::Solve { .. }) => continue,
            Err(error) => return Err(error),
        };
        let input = &repaired.layout.input;
        if source.unfolded(usize::MAX, &input.points, &input.faces, budget)?
            && crate::region_context::untangle::layout_clear(
                &disk.source,
                &disk.ring,
                &disk.faces,
                &input.points,
                &input.faces,
                budget,
            )?
        {
            return Ok(Some(SlottedLayout {
                layout: repaired.layout.with_origins_from(&fill.layout),
                slots: repaired.slots,
            }));
        }
    }
    Ok(None)
}

pub fn fit_material_coverage(
    disk: &DiskInput,
    layout: &Expanded,
    labels: &[i32],
    masks: &[u8],
    axes: &[usize],
    inset_fixed: bool,
    budget: &Budget,
) -> Result<Option<SlottedLayout>, Error> {
    let crate::adaptive::Input {
        boundary: n,
        points,
        faces,
    } = layout.input.as_ref();
    let mut fixed = vec![false; points.len()];
    fixed[..*n].fill(true);
    let mut owners = HashMap::new();
    for (face, &label) in faces.iter().zip(labels) {
        for (&a, &b) in face.iter().zip(face.iter().cycle().skip(1)) {
            let key = (a.min(b), a.max(b));
            if *owners.entry(key).or_insert(label) != label {
                fixed[a] = true;
                fixed[b] = true;
            }
        }
    }
    let source = RowSource::shared(disk, budget)?;
    let mut points = points.clone();
    let mut polygons = Vec::new();
    let mut slots = Vec::new();
    let mut marked = BTreeSet::new();
    if inset_fixed {
        let limit = budget.surface_tolerance * (source.area / faces.len() as f64).sqrt();
        let mut triangles = Vec::new();
        let mut pinned = Vec::new();
        let mut owners = Vec::new();
        for (index, face) in faces.iter().enumerate() {
            let polygon: Vec<_> = face.iter().map(|&v| points[v]).collect();
            let immovable = face.len() == 4 && face.iter().all(|&v| fixed[v]);
            for triangle in crate::face_checks::triangles(&polygon) {
                let points = triangle.map(|i| polygon[i]);
                triangles.push(points);
                if immovable {
                    pinned.push(points);
                    owners.push(index);
                }
            }
        }
        if !pinned.is_empty() {
            let surface = TriangleDistance::new(triangles, budget)?;
            let pinned = TriangleDistance::new(pinned, budget)?;
            for &sample in source.samples(budget)? {
                let gap = surface.beyond(sample, limit, budget)?.distance;
                if gap > limit {
                    let crate::surface_projector::Nearest {
                        triangle: tri,
                        distance: pinned_gap,
                        ..
                    } = pinned.nearest(sample, budget)?;
                    // The closest triangle can lie on either side of a material seam.
                    // Include the pinned face there if its distance is effectively tied.
                    if pinned_gap <= gap + 0.125 * limit {
                        marked.insert(owners[tri[0] / 3]);
                    }
                }
            }
        }
    }
    if !marked.is_empty() && !masks.is_empty() {
        let Some(maps) =
            layout.reflection_maps(masks, crate::reflection::MIRROR_DISTANCE, budget)?
        else {
            return Ok(None);
        };
        let by_face: HashMap<BTreeSet<_>, _> = faces
            .iter()
            .enumerate()
            .map(|(i, face)| (face.iter().copied().collect(), i))
            .collect();
        for map in maps.iter() {
            let reflected: Vec<_> = marked
                .iter()
                .filter_map(|&i| {
                    let key = faces[i].iter().map(|&v| map[v]).collect();
                    by_face.get(&key).copied()
                })
                .collect();
            marked.extend(reflected);
        }
    }
    if crate::budget::tracing() {
        eprintln!(
            "material coverage pinned cells {:?} of {}",
            marked,
            faces.len()
        );
    }
    for (i, (face, &label)) in faces.iter().zip(labels).enumerate() {
        if !marked.contains(&i) {
            polygons.push(face.clone());
            slots.push(label);
            continue;
        }
        let center = crate::vector::mean(face.iter().map(|&v| points[v]));
        let start = points.len();
        for &v in face {
            points.push(
                source
                    .guide
                    .nearest(mix(center, points[v], 0.65), budget)?
                    .point,
            );
        }
        for j in 0..4 {
            let next = (j + 1) % 4;
            polygons.push(vec![face[j], face[next], start + next, start + j]);
            slots.push(label);
        }
        polygons.push((start..start + 4).collect());
        slots.push(label);
    }
    let split = inset_fixed
        && masks.is_empty()
        && fit_bridges(*n, &mut points, &mut polygons, &mut slots, &source, budget)?;
    fixed.resize(points.len(), false);
    let order: Vec<_> = (0..points.len())
        .filter(|&v| fixed[v])
        .chain((0..points.len()).filter(|&v| !fixed[v]))
        .collect();
    let mut indices = vec![0; points.len()];
    for (i, &v) in order.iter().enumerate() {
        indices[v] = i;
    }
    let mut fit: Vec<_> = order.iter().map(|&v| points[v]).collect();
    let cells: Vec<_> = polygons
        .iter()
        .map(|cell| cell.iter().map(|&v| indices[v]).collect())
        .collect();
    let pinned = fixed.iter().filter(|&&value| value).count();
    // Finishing refuses a fold its repair cannot clear, and clearing one widens the gap, so
    // the fold goes first and the coverage fit closes the gap it leaves.
    let unfolded = unfolded_cells(&fit, &cells, pinned, masks, &source, budget)?;
    let start = unfolded.as_ref().unwrap_or(&fit).clone();
    fit.clone_from(&start);
    if !transverse::fit_coverage(&mut fit, &cells, pinned, &source, true, budget)? {
        if marked.is_empty() && !split && unfolded.is_none() {
            return Ok(None);
        }
        fit = start;
    }
    let mut fitted: Vec<_> = indices.iter().map(|&i| fit[i]).collect();
    let bad = source.reversals(*n, &fitted, &polygons, budget)?;
    if !bad.is_empty() {
        source.redistribute(&mut fitted, &polygons, &bad, &fixed, budget)?;
    }
    let fill = verified(
        *n,
        fitted,
        polygons,
        slots,
        masks,
        axes,
        &[],
        source.area,
        &source,
        budget,
    )?;
    Ok(points
        .iter()
        .zip(&fill.layout.input.points)
        .zip(fixed)
        .all(|((a, b), fixed)| !fixed || a == b)
        .then_some(fill))
}

/// A fill whose fit was corrected toward the source, with its new surface gap.
struct Coverage {
    fill: SlottedLayout,
    gap: f64,
}

#[allow(clippy::too_many_arguments)]
fn improve_coverage(
    disk: &DiskInput,
    layout: &Expanded,
    labels: &[i32],
    masks: &[u8],
    axes: &[usize],
    source: &RowSource,
    gap: f64,
    budget: &Budget,
) -> Result<Option<Coverage>, Error> {
    let crate::adaptive::Input {
        boundary: n,
        points: start,
        faces,
    } = layout.input.as_ref();
    let mut fit = start.clone();
    if !transverse::fit_coverage(&mut fit, faces, *n, source, true, budget)? {
        return Ok(None);
    }
    let trace = crate::budget::tracing();
    let baseline = std::sync::OnceLock::new();
    let exterior = crate::region_context::untangle::LayoutBoundary {
        source: &disk.source,
        rim: &disk.ring,
        replaced: &disk.faces,
        baseline: &baseline,
    };
    for weight in [1., 0.75, 0.5, 0.25] {
        let points: Vec<_> = start
            .iter()
            .zip(&fit)
            .map(|(&p, &q)| mix(p, q, weight))
            .collect();
        let mut cells = faces.clone();
        let invalid: Vec<_> = faces
            .iter()
            .filter(|f| !crate::face_checks::valid_indexed(&points, f))
            .collect();
        if !invalid.is_empty() && invalid.len() <= 4 && masks.len() <= 1 {
            let nearby = faces
                .iter()
                .enumerate()
                .filter(|(_, f)| {
                    invalid
                        .iter()
                        .any(|bad| f.iter().filter(|v| bad.contains(v)).count() >= 2)
                })
                .map(|(i, _)| i)
                .collect();
            let maps = layout.reflection_maps(masks, crate::reflection::MIRROR_DISTANCE, budget)?;
            crate::region_context::untangle::rotate_clear(
                exterior,
                &points,
                &mut cells,
                labels,
                maps.as_deref()
                    .and_then(|maps| maps.first())
                    .map(Vec::as_slice),
                &nearby,
                budget,
            )?;
        }
        let candidate = verified(
            *n,
            points,
            cells,
            labels.to_vec(),
            masks,
            axes,
            &[],
            source.area,
            source,
            budget,
        );
        match candidate {
            Ok(SlottedLayout {
                layout: candidate,
                slots: labels,
            }) => {
                let candidate = candidate.with_origins_from(layout);
                let better = layout_gap(&candidate, source, budget)?;
                if trace {
                    eprintln!(
                        "coverage correction fraction={weight} gap={better:.5} prior={gap:.5}"
                    );
                }
                if better < gap
                    && crate::region_context::untangle::layout_clear(
                        &disk.source,
                        &disk.ring,
                        &disk.faces,
                        &candidate.input.points,
                        &candidate.input.faces,
                        budget,
                    )?
                {
                    return Ok(Some(Coverage {
                        fill: SlottedLayout {
                            layout: candidate,
                            slots: labels,
                        },
                        gap: better,
                    }));
                }
            }
            Err(error @ Error::Solve { .. }) => {
                if trace {
                    eprintln!("coverage correction fraction={weight} {error:?}");
                }
            }
            Err(error) => return Err(error),
        }
    }
    Ok(None)
}

/// Compares fills made toward one requested face count by their score.
struct TopUp<'a> {
    disk: &'a DiskInput,
    slots: &'a [i32],
    masks: &'a [u8],
    axes: &'a [usize],
    source: Arc<RowSource>,
    outside: Arc<crate::flow::OutsideContext>,
    request: crate::fill_score::Request,
    budget: &'a Budget,
}

impl<'a> TopUp<'a> {
    fn new(
        disk: &'a DiskInput,
        slots: &'a [i32],
        masks: &'a [u8],
        axes: &'a [usize],
        target: f64,
        budget: &'a Budget,
    ) -> Result<Self, Error> {
        let outside = crate::row_source::outside_context(disk, budget)?;
        Ok(Self {
            disk,
            slots,
            masks,
            axes,
            source: RowSource::shared(disk, budget)?,
            outside,
            request: crate::fill_score::Request::density(Some(target))
                .within(budget.row_interval, disk.faces.len()),
            budget,
        })
    }

    fn rate(&self, fill: Expanded, stage: &'static str) -> Result<Expanded, Error> {
        let rated = self
            .source
            .rated(&fill, &[], &self.outside, self.request, self.budget)?;
        Ok(fill.assessed(self.budget, stage, rated.score(), &[]))
    }

    /// `fill` rated, with its folds repaired where they can be, if it beats `best` and stays
    /// clear of the faces around it.
    fn better(
        &self,
        best: &Expanded,
        fill: Expanded,
        stage: &'static str,
    ) -> Result<Option<Expanded>, Error> {
        let mut fill = self.rate(fill, stage)?;
        if fill.key().part("folded") > 0.
            && let Some(fixed) = unfolded_rows(
                self.disk,
                &first_slot(fill.clone(), self.slots),
                self.masks,
                self.axes,
                &self.source,
                self.budget,
            )?
        {
            fill = self.rate(fixed.layout, "fold repaired")?;
        }
        let clear = fill.key() < best.key()
            && crate::region_context::untangle::layout_clear(
                &self.disk.source,
                &self.disk.ring,
                &self.disk.faces,
                &fill.input.points,
                &fill.input.faces,
                self.budget,
            )?;
        Ok(clear.then_some(fill))
    }
}

#[allow(clippy::too_many_arguments)]
fn build_candidate(
    disk: &DiskInput,
    slots: &[i32],
    masks: &[u8],
    axes: &[usize],
    factor: Option<f64>,
    spacing: usize,
    try_neighbors: bool,
    budget: &Budget,
) -> Result<Option<SlottedLayout>, Error> {
    let result = match build_rows(
        disk,
        slots,
        masks,
        axes,
        factor,
        spacing,
        try_neighbors,
        budget,
    ) {
        Err(original @ Error::Solve { .. })
            if factor.is_some() && !slots.iter().any(|slot| Some(slot) != slots.first()) =>
        {
            let target = disk.faces.len() as f64 * factor.unwrap();
            let source = RowSource::shared(disk, budget)?;
            // Callers comparing nearby counts or closer rows already hold a fill of their own.
            let fallback = try_neighbors && !budget.prefer_closer_rows;
            let mut kept = None;
            for fraction in [0.75, 0.5, 0.35] {
                let seed = match build_rows(
                    disk,
                    slots,
                    masks,
                    axes,
                    factor.map(|f| f * fraction),
                    spacing,
                    false,
                    budget,
                ) {
                    Ok(Some(seed)) => seed.layout,
                    Ok(None) | Err(Error::Solve { .. }) => continue,
                    Err(Error::Timeout) if kept.is_some() => return Ok(kept),
                    Err(error) => return Err(error),
                };
                for count in [target, target * 1.2] {
                    let refine = || -> Result<Option<Expanded>, Error> {
                        let refined =
                            refine_generated_rows(&seed, &source, masks, axes, count, budget)?;
                        let Some(layout) =
                            refined.filter(|fit| fit.input.faces.len() > seed.input.faces.len())
                        else {
                            return Ok(None);
                        };
                        let clear = crate::region_context::untangle::layout_clear(
                            &disk.source,
                            &disk.ring,
                            &disk.faces,
                            &layout.input.points,
                            &layout.input.faces,
                            budget,
                        )?;
                        Ok(clear.then_some(layout))
                    };
                    match refine() {
                        Ok(Some(layout)) => return Ok(Some(first_slot(layout, slots))),
                        Ok(None) | Err(Error::Solve { .. }) => (),
                        Err(Error::Timeout) if fallback => {
                            return Ok(kept.or_else(|| Some(first_slot(seed, slots))));
                        }
                        Err(error) => return Err(error),
                    }
                }
                if fallback && kept.is_none() {
                    // A finished fill with fewer faces than asked for beats a refusal.
                    kept = Some(first_slot(seed, slots));
                }
            }
            return kept.map(Some).ok_or(original);
        }
        result => result?,
    };
    let enough_faces = |target: f64| {
        if budget.project_rows {
            target / 1.25
        } else {
            target - disk.ring.len() as f64 * 0.5
        }
    };
    let first = crate::budget::first_found();
    let overshoots = |count: usize, factor: f64| {
        try_neighbors && !first && count as f64 > 1.5 * disk.faces.len() as f64 * factor
    };
    let mut result = result;
    if let (Some(SlottedLayout { layout: seed, .. }), Some(factor)) = (&result, factor)
        && ((seed.input.faces.len() as f64) < enough_faces(disk.faces.len() as f64 * factor)
            || overshoots(seed.input.faces.len(), factor))
        && !slots.iter().any(|slot| Some(slot) != slots.first())
    {
        let target = disk.faces.len() as f64 * factor;
        let overshoot = overshoots(seed.input.faces.len(), factor);
        let count = |layout: &Expanded| layout.input.faces.len() as f64;
        let started = TopUp::new(disk, slots, masks, axes, target, budget).and_then(|contest| {
            let seed = contest.rate(seed.clone(), "density seed")?;
            Ok((contest, seed))
        });
        let (contest, mut best) = match started {
            Ok(started) => started,
            Err(Error::Timeout) => return Ok(result),
            Err(error) => return Err(error),
        };
        // A layout far from the requested count may be the result of the
        // nominal rows folding. Compare nearby targets before refining it.
        if try_neighbors && (overshoot || count(&best) < target * 0.5) {
            let fractions = if overshoot {
                &[0.9, 0.8, 1.15, 1.25, 1.4, 1.6, 1.75, 2.][..]
            } else {
                &[0.9, 0.8, 0.7, 0.6, 0.5, 1.15, 1.4, 1.75, 2.][..]
            };
            let reduce = !budget.project_rows;
            // A reduced alternative asks for a whole face count. Fractions that round to
            // the same count make the same request, so each count is fitted once.
            let mut counts: Vec<f64> = Vec::new();
            for &fraction in fractions {
                let count = (target * fraction).round().max(1.);
                if !counts.contains(&count) {
                    counts.push(count);
                }
            }
            let reduced = if reduce {
                crate::budget::in_order_pool(
                    &budget.fraction(0.55),
                    counts,
                    |count, probe| {
                        build_candidate(
                            disk,
                            slots,
                            masks,
                            axes,
                            Some(count / disk.faces.len() as f64),
                            spacing,
                            false,
                            probe,
                        )
                    },
                    |_| None,
                )
            } else {
                Vec::new()
            };
            let trials: Box<dyn Iterator<Item = _>> = if reduce {
                Box::new(reduced.into_iter())
            } else {
                Box::new(fractions.iter().map(|&fraction| {
                    build_rows(
                        disk,
                        slots,
                        masks,
                        axes,
                        Some(factor * fraction),
                        spacing,
                        false,
                        budget,
                    )
                }))
            };
            for trial in trials {
                match trial {
                    Ok(Some(SlottedLayout { layout, .. })) => {
                        match contest.better(&best, layout, "density neighbor") {
                            Ok(Some(layout)) => best = layout,
                            Ok(None) => (),
                            Err(Error::Timeout) => break,
                            Err(error) => return Err(error),
                        }
                    }
                    Ok(None) | Err(Error::Solve { .. } | Error::Timeout) => (),
                    Err(error) => return Err(error),
                }
                if count(&best) >= enough_faces(target)
                    && (!overshoot || count(&best) <= 1.25 * target)
                {
                    break;
                }
            }
        }
        // Rows added step by step toward the target. Each step competes with the ones before.
        let mut grown = best.clone();
        for _ in 0..4 {
            if count(&grown) >= enough_faces(target) {
                break;
            }
            let refined =
                match refine_generated_rows(&grown, &contest.source, masks, axes, target, budget) {
                    Ok(Some(fitted)) if fitted.input.faces.len() > grown.input.faces.len() => {
                        fitted
                    }
                    Ok(_) | Err(Error::Solve { .. } | Error::Timeout) => break,
                    Err(error) => return Err(error),
                };
            grown = refined;
            match contest.better(&best, grown.clone(), "density top-up") {
                Ok(Some(layout)) => best = layout,
                Ok(None) => (),
                Err(Error::Timeout) => break,
                Err(error) => return Err(error),
            }
        }
        result = Some(first_slot(best, slots));
    }
    // The merges to try, coarsest first. Coarseness only makes more candidates, those of the
    // milder settings included: shape and flow decide, not how many faces a fill has.
    let goals: Vec<f64> = match factor {
        Some(f) => vec![disk.faces.len() as f64 * f],
        None if spacing > 1 => {
            let source = RowSource::shared(disk, budget)?;
            (2..=spacing)
                .rev()
                .map(|step| merged_cells(source.area / source.unit.powi(2), disk.ring.len(), step))
                .collect()
        }
        _ => vec![],
    };
    if let (Some(SlottedLayout { layout, .. }), Some(&target)) = (&result, goals.first())
        && !slots.iter().any(|s| Some(s) != slots.first())
    {
        let crate::adaptive::Input {
            boundary: n,
            points,
            faces,
        } = layout.input.as_ref();
        if faces.len() as f64 > target + 0.5 {
            let quads = faces
                .iter()
                .map(|f| f.as_slice().try_into().ok().map(Some))
                .collect::<Option<Vec<_>>>();
            if let Some(quads) = quads {
                let prepare = || -> Result<_, Error> {
                    let source = RowSource::shared(disk, budget)?;
                    Ok((source, crate::row_source::outside_context(disk, budget)?))
                };
                let (source, outside) = match prepare() {
                    Ok(prepared) => prepared,
                    Err(Error::Timeout) => return Ok(result),
                    Err(error) => return Err(error),
                };
                let request = match factor {
                    Some(_) => crate::fill_score::Request::density(Some(target)),
                    None => crate::fill_score::Request::coarseness(spacing, source.unit),
                }
                // Material joins can only compare layouts that survived domain ranking.
                .within(budget.row_interval, disk.faces.len());
                let rank = |fill: Expanded, stage| -> Result<Expanded, Error> {
                    let rated = source.rated(&fill, &[], &outside, request, budget)?;
                    Ok(fill.assessed(budget, stage, rated.score(), &[]))
                };
                let seed = match rank(layout.clone(), "reduction seed") {
                    Ok(seed) => seed,
                    Err(Error::Timeout) => return Ok(result),
                    Err(error) => return Err(error),
                };
                let mut best = seed.clone();
                let midway = 0.5 * (target + faces.len() as f64);
                // An unrestricted numeric target can trade a partial reduction for better flow.
                let trials =
                    if factor.is_some() && midway - target >= 1. && budget.row_interval.is_none() {
                        vec![target, midway]
                    } else {
                        goals
                    };
                for wanted in trials {
                    let reduced = match coarsen_rows(
                        *n,
                        points.clone(),
                        quads.clone(),
                        &source,
                        slots,
                        masks,
                        axes,
                        wanted,
                        budget,
                    ) {
                        Ok(Some(reduced)) => reduced,
                        Ok(None) => continue,
                        Err(Error::Timeout) => break,
                        Err(e) => return Err(e),
                    };
                    let candidate =
                        match rank(reduced.layout.with_origins_from(&seed), "row reduction") {
                            Ok(candidate) => candidate,
                            Err(Error::Timeout) => break,
                            Err(e) => return Err(e),
                        };
                    let balanced = balance_area(disk, &candidate, masks, axes, 40, budget)
                        .and_then(|fit| fit.map(|fit| rank(fit, "balanced reduction")).transpose());
                    let candidate = match balanced {
                        Ok(Some(other)) if other.key() < candidate.key() => other,
                        Ok(_) | Err(Error::Solve { .. } | Error::Timeout) => candidate,
                        Err(e) => return Err(e),
                    };
                    if candidate.key() >= best.key() {
                        continue;
                    }
                    match crate::region_context::untangle::layout_clear(
                        &disk.source,
                        &disk.ring,
                        &disk.faces,
                        &candidate.input.points,
                        &candidate.input.faces,
                        budget,
                    ) {
                        Ok(true) => best = candidate,
                        Ok(false) => (),
                        Err(Error::Timeout) => break,
                        Err(err) => return Err(err),
                    }
                }
                return Ok(Some(first_slot(best, slots)));
            }
        }
    }
    Ok(result)
}

/// The best fill any generator offers. With `try_nearby`, a Density request whose best fill has
/// badly shaped faces is also tried at other counts, scored against the same request.
#[allow(clippy::too_many_arguments)]
pub fn build_rows(
    disk: &DiskInput,
    slots: &[i32],
    masks: &[u8],
    axes: &[usize],
    factor: Option<f64>,
    spacing: usize,
    try_nearby: bool,
    budget: &Budget,
) -> Result<Option<SlottedLayout>, Error> {
    if !disk.complete_rim
        || disk.faces.is_empty()
        || disk.ring.len() < 4
        || !disk.ring.len().is_multiple_of(2)
        || disk.vertices.len() + disk.faces.len() != disk.edges.len() + 1
    {
        return Ok(None);
    }
    let mixed = slots.iter().any(|s| Some(s) != slots.first());
    if mixed && !masks.is_empty() {
        return bridge::material_sections(disk, slots, masks, axes, factor, spacing, budget);
    }
    let ctx = &disk.source;
    let first: Vec<_> = disk.ring.iter().map(|&v| ctx.point(v)).collect();
    let circumference = perimeter(&first);
    let depth = disk
        .vertices
        .iter()
        .map(|&v| f64::from(dot(sub(ctx.point(v), disk.center), disk.normal)).abs())
        .fold(0., f64::max);
    // One relative answer, so scaling a mesh never changes which generators apply.
    let planar = circumference * PLANAR;
    // Shallow, ordinarily sampled disks already have a broad layout search.
    let deep = depth > circumference / std::f64::consts::TAU;
    let exact = |budget: &Budget| -> Result<Option<SlottedLayout>, Error> {
        let source = RowSource::shared(disk, budget)?;
        let n = first.len();
        let rim = inset::corners(&first, masks);
        let partitions = surface_grid::partitions(&first, &rim, budget)?;
        let choices = std::iter::once(surface_grid::Corners {
            corner: rim.start,
            width: rim.width,
        })
        .chain(partitions.into_iter().take(8).map(|part| part.corners));
        let mut tried = BTreeSet::new();
        for choice in choices {
            if !tried.insert(choice) {
                continue;
            }
            let surface_grid::Corners { corner, width } = choice;
            let row = (0..n).map(|i| (corner + i) % n).collect::<Vec<_>>();
            for direction in [None, Some(true), Some(false)] {
                let mut points = first.clone();
                let mut faces = Vec::new();
                cap(
                    &row,
                    width,
                    &mut points,
                    &mut faces,
                    direction,
                    &mut |_, _| budget.check(),
                )?;
                // The cap keeps its blended points, and the gap below measures
                // each of them. One point off the source settles the trial before the checks.
                if off_source(&points[n..], &source, planar, budget)? {
                    continue;
                }
                let labels = vec![slots.first().copied().unwrap_or(0); faces.len()];
                match verified(
                    n,
                    points,
                    faces,
                    labels,
                    masks,
                    axes,
                    &[],
                    source.area,
                    &source,
                    budget,
                ) {
                    Ok(fill)
                        if layout_gap(&fill.layout, &source, budget)? < planar
                            && crate::region_context::untangle::layout_clear(
                                ctx,
                                &disk.ring,
                                &disk.faces,
                                &fill.layout.input.points,
                                &fill.layout.input.faces,
                                budget,
                            )? =>
                    {
                        return Ok(Some(fill));
                    }
                    Ok(_) | Err(Error::Solve { .. }) => (),
                    Err(error) => return Err(error),
                }
            }
        }
        Ok(None)
    };
    if mixed {
        return bridge::material_sections(disk, slots, masks, axes, factor, spacing, budget);
    }
    let folded = !single_sheet(&disk.source, disk.ring.clone(), disk.faces.clone(), budget)?;
    let n = disk.ring.len();
    let slot = slots.first().copied().unwrap_or(0);
    let source = RowSource::shared(disk, budget)?;
    // Only a Density request counts from the faces replaced.
    let count = disk.faces.len() as f64;
    let wanted = factor.map(|f| f * count);
    // Every generator that applies offers a fill, and the fills compete. The
    // order is the preference First Found keeps and the order ties resolve in.
    let simple = factor.is_none() && spacing == 1 && masks.is_empty();
    let generators: Vec<_> = [
        (Generator::Transition, simple && depth <= planar),
        (Generator::Exact, simple && depth > planar),
        (
            Generator::Sections,
            folded && !budget.project_rows && factor.is_some(),
        ),
        (Generator::Transverse, deep || folded),
        (Generator::Ends, deep),
        (Generator::RimFront, depth <= planar && factor.is_some()),
        (Generator::Front, true),
        (Generator::Fan, true),
        (Generator::Grid, true),
        (
            // The plain grid keeps the row counts its corners give, which leave a long strip
            // with too few rows for square faces.
            Generator::RimGrid,
            factor.is_none() && spacing == 1,
        ),
        (Generator::Radial, true),
        (
            Generator::Inset,
            (n / 4).saturating_mul(n / 2 - n / 4) <= 65536,
        ),
        (Generator::Strip, masks.len() <= 1 && n <= strip::LONG_RIM),
    ]
    .into_iter()
    .filter_map(|(generator, applies)| applies.then_some(generator))
    .collect();
    let outside = crate::row_source::outside_context(disk, budget)?;
    // Gives a generated fill its origin label, keeping its slots.
    let origin = |fill: SlottedLayout, label| SlottedLayout {
        layout: fill.layout.with_origin(label),
        slots: fill.slots,
    };
    let uniform = |layout: Expanded| first_slot(layout, &[slot]);
    // `factor` here is the count to generate, which can differ from the one requested.
    let generate = |generator,
                    factor: Option<f64>,
                    budget: &Budget|
     -> Result<Option<SlottedLayout>, Error> {
        let wanted = factor.map(|f| f * count);
        match generator {
            Generator::Transition => transition_rows(disk, &first, slots, budget),
            Generator::Exact => exact(budget),
            Generator::Sections => {
                let Some(wanted) = wanted else {
                    return Ok(None);
                };
                let stop = budget.fraction(0.15);
                match surface_grid::fit_sections(disk, &first, wanted, slot, masks, axes, &stop) {
                    // Only its own share of the time ran out.
                    Err(Error::Timeout) if budget.check().is_ok() => Ok(None),
                    result => result,
                }
            }
            Generator::Transverse => {
                let Some(transverse::RowFill {
                    fill:
                        SlottedLayout {
                            layout,
                            slots: labels,
                        },
                    ..
                }) = transverse::build(
                    disk, slot, masks, axes, factor, spacing, None, false, budget,
                )?
                else {
                    return Ok(None);
                };
                Ok(Some(SlottedLayout {
                    layout: layout.with_origin("transverse rows"),
                    slots: labels,
                }))
            }
            Generator::Ends => {
                // The end plane supplies height only. Generate every station from the
                // outer rim so tessellating the end cannot prescribe an interior row.
                let height = |p| dot(sub(p, disk.center), disk.normal);
                let tip = disk
                    .vertices
                    .iter()
                    .rev() // `max_by` keeps the last of several equal heights.
                    .map(|&v| height(ctx.point(v)))
                    .max_by(|a, b| a.abs().total_cmp(&b.abs()))
                    .unwrap();
                let at_tip = |p| f64::from((height(p) - tip).abs()) <= depth * 1e-5;
                let target = factor.map_or_else(
                    || source.area / (spacing as f64 * circumference / n as f64).powi(2),
                    |d| d * disk.faces.len() as f64,
                );
                if target > 65536.
                    || (n / 4) * (n / 2 - n / 4) + n > 65536
                    || !disk.faces.iter().any(|&f| {
                        ctx.corners(f)
                            .iter()
                            .all(|&v| at_tip(ctx.point(v as usize)))
                    })
                {
                    return Ok(None);
                }
                let mut end = Vec::with_capacity(n);
                for &p in &first {
                    let q = std::array::from_fn(|k| p[k] + disk.normal[k] * (tip - height(p)));
                    let nearest = source.guide.nearest(q, budget)?.point;
                    if !at_tip(nearest) {
                        return Ok(None);
                    }
                    end.push(nearest);
                }
                Ok(bridge::sweep(
                    &first,
                    &end,
                    target,
                    &source.guide,
                    &source,
                    bridge::SweepSlots {
                        band: slot,
                        cap: slot,
                    },
                    masks,
                    axes,
                    budget,
                )?
                .map(|fill| origin(fill, "end sections")))
            }
            Generator::RimFront => Ok(rim_front_rows(disk, &first, masks, axes, slot, budget)?
                .map(|fill| origin(fill, "rim front"))),
            Generator::Grid => {
                let request = match wanted {
                    Some(faces) => Some(surface_grid::GridRequest::Count { faces }),
                    None => (spacing > 1).then_some(surface_grid::GridRequest::Square { spacing }),
                };
                Ok(
                    surface_grid::fit(disk, slots, masks, axes, request, true, None, budget)?
                        .map(|fill| origin(fill, "surface grid")),
                )
            }
            Generator::RimGrid => Ok(surface_grid::fit(
                disk,
                slots,
                masks,
                axes,
                Some(surface_grid::GridRequest::Square { spacing }),
                true,
                None,
                budget,
            )?
            .map(|fill| origin(fill, "rim-spaced grid"))),
            Generator::Radial => Ok(radial_sections(
                &disk.source,
                &disk.ring,
                &disk.faces,
                &disk.vertices,
                disk.center,
                disk.normal,
                slot,
                masks,
                axes,
                factor,
                spacing,
                budget,
            )?
            .map(|fill| origin(fill, "radial sections"))),
            Generator::Front => {
                // Bound the search over placements of up to two interior poles.
                let wanted = wanted
                    .filter(|&wanted| masks.is_empty() && wanted <= 192. && n <= 96)
                    .map(|wanted| wanted.round_ties_even() as usize);
                Ok(
                    front::build(disk, &outside, masks, axes, wanted, &source, budget)?
                        .map(uniform),
                )
            }
            Generator::Fan => {
                Ok(fan::build(disk, &outside, masks, axes, &source, budget)?.map(uniform))
            }
            Generator::Strip => {
                Ok(strip::build(disk, masks, axes, &source, wanted, budget)?.map(uniform))
            }
            Generator::Inset => {
                let layout = match wanted {
                    Some(wanted) => inset_density_layout(disk, masks, axes, wanted, budget, true)?,
                    None => square_inset(disk, masks, axes, spacing, budget)?,
                };
                Ok(Some(uniform(layout)))
            }
        }
    };
    let first_found = crate::budget::first_found();
    let offer = |job: Job, budget: &Budget| -> Result<Option<Offer>, Error> {
        let generator = job.generator;
        let Some(mut fill) = generate(generator, job.factor, budget)? else {
            return Ok(None);
        };
        // Finishing refuses a fold its repair cannot clear, so the same repair runs here,
        // where the other fills can still replace one it fails on. At every effort a fill
        // that still folds ranks after every one that does not.
        let (mut folded, mut repaired) = (false, false);
        let mut measure = || -> Result<f64, Error> {
            let crate::adaptive::Input { points, faces, .. } = fill.layout.input.as_ref();
            folded = !source.unfolded(usize::MAX, points, faces, budget)?;
            if folded && let Some(fixed) = unfolded_rows(disk, &fill, masks, axes, &source, budget)?
            {
                fill = fixed;
                (folded, repaired) = (false, true);
            }
            layout_gap(&fill.layout, &source, budget)
        };
        // A fill the time ran out on is kept behind every measured one.
        let gap = match measure() {
            Ok(gap) => Some(gap),
            Err(Error::Timeout) => None,
            Err(error) => return Err(error),
        };
        let layout = &fill.layout;
        let faces = layout.input.faces.len() as f64;
        let width = (source.area / faces).sqrt();
        let excess = gap.map_or(f64::INFINITY, |gap| {
            (gap / (budget.surface_tolerance * width) - 1.).max(0.)
        });
        // Close enough to the requested count for a fill to be published unranked.
        let near_count = wanted
            .is_none_or(|wanted| (faces / wanted).ln().abs() <= crate::fill_score::NEAR_COUNT.ln());
        // A Looser or Denser press can publish only a fill in the interval it searches, so one
        // outside it must not displace one inside.
        let outside_interval = budget.grid_interval.map_or(0., |[lo, hi]| {
            let ratio = faces / count;
            (lo - ratio).max(ratio - hi).max(0.)
        });
        let request = match factor {
            Some(_) => crate::fill_score::Request::density(wanted),
            // Coarseness asks for longer cells, never for a number of them.
            None => crate::fill_score::Request::coarseness(spacing, source.unit),
        };
        // Only the first fill found is published without a comparison that would see its corners.
        let open = !first_found
            || crate::fill_score::open_corners(&layout.input.points, &layout.input.faces);
        let first = first_found && excess == 0. && near_count && !folded && open;
        /// What comparing the fill measured.
        struct Compared {
            rated: crate::row_source::Rated,
            shape: f64,
        }
        let compared = match gap {
            Some(gap) if !first => {
                let surface = crate::disk_input::SurfaceCheck { gap, folded };
                let rate = || {
                    let flow = outside.rank_layout(&layout.input, &|| budget.check())?;
                    let shape = flow.cells.cost;
                    let rated =
                        source.rated_flow(layout, &fill.slots, flow, surface, request, budget)?;
                    Ok(Compared { rated, shape })
                };
                match rate() {
                    Ok(compared) => Some(compared),
                    Err(Error::Timeout) => None,
                    Err(error) => return Err(error),
                }
            }
            _ => None,
        };
        let fit = crate::fill_score::Fit { excess, folded };
        let admission = Part::new("outside_interval", outside_interval);
        let key = |cost| {
            crate::candidate_audit::Key::new(
                fit.parts()
                    .into_iter()
                    .chain([admission, Part::new("total", cost)]),
            )
        };
        let shape = compared.as_ref().map_or(0., |compared| compared.shape);
        let (stage, cost, mut score) = match compared {
            Some(Compared { rated, .. }) => ("surface rows", rated.rank.cost, rated.score()),
            None => (
                if first {
                    "first found"
                } else {
                    "comparison timeout"
                },
                f64::INFINITY,
                crate::candidate_audit::Score::new(
                    budget,
                    wanted,
                    gap.into_iter()
                        .flat_map(|gap| {
                            [
                                Part::new("gap", gap / source.unit),
                                Part::new("raw_gap", gap),
                            ]
                        })
                        .chain([Part::new("width", width)]),
                    key(f64::INFINITY),
                ),
            ),
        };
        score.key = key(cost);
        let score = score
            .term("fold_repaired", f64::from(repaired))
            .term(Generator::audit_name(generator), 1.);
        let fill = SlottedLayout {
            layout: fill.layout.assessed(budget, stage, score, &fill.slots),
            slots: fill.slots,
        };
        if crate::budget::tracing() {
            eprintln!(
                "fill rows candidate ring={n} source={} {generator:?} faces={faces} excess={excess:.4} near_count={near_count} cost={cost:.6} folded={folded}",
                disk.faces.len()
            );
        }
        Ok(Some(Offer {
            rank: OfferRank {
                fit,
                outside_interval,
                cost,
            },
            near_count,
            open,
            shape,
            fill,
        }))
    };
    let trace = crate::budget::tracing();
    let timed = |job: Job, budget: &Budget| {
        let (generator, started, left) =
            (job.generator, std::time::Instant::now(), budget.remaining());
        let result = offer(job, budget);
        if trace {
            let outcome = match &result {
                Ok(Some(offer)) => format!("{:?}", offer.rank),
                Ok(None) => "nothing".to_owned(),
                Err(error) => error.to_string(),
            };
            eprintln!(
                "fill rows generator {generator:?} ring={n} source={count} wanted={wanted:?} left={left:.2?} seconds={:.3} {outcome}",
                started.elapsed().as_secs_f64()
            );
        }
        result
    };
    let window = crate::budget::alternative_window();
    let run = |jobs| {
        crate::budget::in_order_pool(budget, jobs, timed, |result| match result {
            // Under Sincere, any fill within the surface target opens the alternatives' window. Waiting for
            // an in-band fill instead let worse-flowing winners through.
            Ok(Some(offer)) if offer.opens_window(first_found) => window,
            _ => None,
        })
    };
    let results = run(generators
        .iter()
        .map(|&generator| Job { generator, factor })
        .collect());
    let mut best: Option<Offer> = None;
    let (mut refused, mut limited) = (None, false);
    for result in results {
        match result {
            Ok(Some(offer)) => {
                if first_found && offer.covers() {
                    return Ok(Some(offer.fill));
                }
                limited |= offer.rank.fit.excess.is_infinite();
                if best.as_ref().is_none_or(|old| offer.beats(old)) {
                    best = Some(offer);
                }
            }
            Ok(None) => (),
            Err(Error::Timeout) => limited = true,
            // The first refusal with a specific reason is reported if no fill is offered.
            Err(reason @ Error::Solve { reasons: bits, .. }) => {
                if refused
                    .as_ref()
                    .is_none_or(|old| matches!(old, Error::Solve { reasons: 0, .. }) && bits != 0)
                {
                    refused = Some(reason);
                }
            }
            Err(error) => return Err(error),
        }
    }
    if let (Some(factor), Some(wanted), Some(found)) = (factor, wanted, &best)
        && try_nearby
        && !first_found
        && !limited
    {
        let found_faces = found.fill.layout.input.faces.len() as f64;
        let miss = crate::fill_score::density_miss(found_faces, wanted);
        let jobs = crate::fill_score::nearby_counts(found.shape, miss)
            .into_iter()
            .map(|scale| factor * scale)
            .filter(|&factor| {
                (n as f64 * 0.5..=65536.).contains(&(factor * count))
                    && budget
                        .grid_interval
                        .is_none_or(|[low, high]| (low..=high).contains(&factor))
            })
            .flat_map(|factor| {
                let generators = generators.iter().filter(|g| g.follows_count());
                generators.map(move |&generator| Job {
                    generator,
                    factor: Some(factor),
                })
            })
            .collect();
        for result in run(jobs) {
            match result {
                Ok(Some(offer)) if best.as_ref().is_none_or(|old| offer.beats(old)) => {
                    best = Some(offer);
                }
                Ok(_) | Err(Error::Timeout | Error::Solve { .. }) => (),
                Err(error) => return Err(error),
            }
        }
    }
    // Reducing a folded seed is a recovery operation. Give the full set
    // of ordinary placements a chance before discarding spans.
    if best.is_none()
        && !limited
        && factor.is_none()
        && !mixed
        && (n / 4).saturating_mul(n / 2 - n / 4) <= 65536
    {
        match inset::recover(disk, inset::Symmetry { masks, axes }, budget) {
            Ok(layout) => return Ok(Some(uniform(layout.with_origin("reduced inset")))),
            Err(Error::Solve { .. }) => (),
            Err(error) => return Err(error),
        }
    }
    match (best, refused) {
        (Some(offer), _) => Ok(Some(offer.fill)),
        (None, _) if limited => Err(Error::Timeout),
        (None, Some(reason)) => Err(reason),
        (None, None) => Ok(None),
    }
}

impl Generator {
    /// Takes part in the search at other counts. `Front` follows its count too, but is a search of
    /// its own and too slow to repeat.
    fn follows_count(self) -> bool {
        matches!(
            self,
            Generator::Transverse
                | Generator::Ends
                | Generator::Grid
                | Generator::Radial
                | Generator::Inset
                | Generator::Strip
        )
    }

    /// The audit term naming the generator of an offered fill (Python Code Only names its
    /// generator functions the same way).
    fn audit_name(self) -> &'static str {
        match self {
            Generator::Transition => "generator_transition",
            Generator::Exact => "generator_exact",
            Generator::Sections => "generator_sections",
            Generator::Transverse => "generator_transverse",
            Generator::Ends => "generator_ends",
            Generator::RimFront => "generator_rim_front",
            Generator::Grid => "generator_grid",
            Generator::RimGrid => "generator_rim_grid",
            Generator::Radial => "generator_radial",
            Generator::Inset => "generator_inset",
            Generator::Strip => "generator_strip",
            Generator::Front => "generator_front",
            Generator::Fan => "generator_fan",
        }
    }
}

/// A generated fill with its rank.
pub struct Offer {
    pub fill: SlottedLayout,
    pub rank: OfferRank,
    /// Its face count is close to a Density request's, or there is no such request.
    pub near_count: bool,
    /// Its corners are well open, or its score has been compared.
    pub open: bool,
    /// What its face shapes and size jumps cost, or 0 when they were not measured.
    pub shape: f64,
}

impl Offer {
    /// Within the surface target, unfolded, with open corners, and for a Density request near its count without
    /// moving away from it: a fill First Found may publish without comparing scores.
    fn covers(&self) -> bool {
        self.rank.fit.clean() && self.near_count && self.open
    }

    pub fn opens_window(&self, first_found: bool) -> bool {
        if first_found {
            self.covers()
        } else {
            self.rank.fit.clean()
        }
    }

    /// A fill that does not fold beats one that does, which finishing refuses when it cannot
    /// repair the fold. Then the smaller miss of the surface target wins. All of it
    /// compares in steps of 1e-6, so float noise in the measures of geometrically equal
    /// fills cannot decide between them; those keep the generator order.
    pub fn beats(&self, other: &Self) -> bool {
        let step = |x: f64| {
            if x.is_finite() {
                (x * 1e6 + 0.5).floor()
            } else {
                x
            }
        };
        let order = |offer: &Self| {
            let OfferRank {
                fit,
                outside_interval,
                cost,
            } = offer.rank;
            [
                f64::from(fit.folded),
                step(fit.excess),
                step(outside_interval),
                step(cost),
            ]
        };
        order(self) < order(other)
    }
}

/// About how many cells a surface holding `cells` as long as its `rim` edges keeps when they
/// merge to `step` times that length. The rim cannot coarsen, so each of its edges keeps a cell
/// `step` deep, and only the cells inside merge in both directions.
fn merged_cells(cells: f64, rim: usize, step: usize) -> f64 {
    let (step, border) = (step as f64, rim as f64 * step as f64);
    if cells <= border {
        (cells / step).round_ties_even()
    } else {
        (rim as f64 + (cells - border) / (step * step)).round_ties_even()
    }
}

/// Opposite sides with different station counts need width transitions.
fn transition_rows(
    disk: &DiskInput,
    rim: &[Point],
    slots: &[i32],
    budget: &Budget,
) -> Result<Option<SlottedLayout>, Error> {
    let n = rim.len();
    let corners: Vec<_> = (0..n)
        .filter(|&i| {
            let a = crate::vector::mathutils_normalized(sub(rim[i], rim[(i + n - 1) % n]));
            let b = crate::vector::mathutils_normalized(sub(rim[(i + 1) % n], rim[i]));
            dot(a, b) < 0.98
        })
        .collect();
    if corners.len() != 4 {
        return Ok(None);
    }
    for i in 0..4 {
        let [a, b, c, d] = std::array::from_fn(|j| corners[(i + j) % 4]);
        let [width, height, lower, other] = [
            (b + n - a) % n,
            (c + n - b) % n,
            (d + n - c) % n,
            (a + n - d) % n,
        ];
        let reductions = width.saturating_sub(lower) / 2;
        if height != other
            || reductions == 0
            || width != lower + 2 * reductions
            || width < 3 * reductions
        {
            continue;
        }
        let source = RowSource::shared(disk, budget)?;
        for row in [height / 2, (height - 1) / 2, 0, height - 1] {
            let transitions = (0..reductions)
                .map(|i| crate::layout::Transition {
                    row,
                    change: -2,
                    offset: i * (width - 3) / (reductions - 1).max(1)
                        + if reductions == 1 { (width - 3) / 2 } else { 0 },
                    span: 3,
                })
                .collect();
            let spec = crate::layout::Spec {
                width,
                height,
                transitions,
                start: a,
            };
            let crate::adaptive::Layout {
                uv: stations,
                mut faces,
                ..
            } = crate::layout::generate(&spec, n, &|| budget.check())?;
            let corners = [rim[a], rim[b], rim[d], rim[c]];
            let mut points = rim.to_vec();
            for &[u, v] in &stations[n..] {
                let p = mix(
                    mix(corners[0], corners[1], u),
                    mix(corners[2], corners[3], u),
                    v,
                );
                points.push(source.guide.nearest(p, budget)?.point);
            }
            for index in faces.iter_mut().flatten() {
                if *index < n {
                    *index = (*index + a) % n;
                }
            }
            let labels = vec![slots.first().copied().unwrap_or(0); faces.len()];
            match verified(
                n,
                points,
                faces,
                labels,
                &[],
                &[],
                &[],
                source.area,
                &source,
                budget,
            ) {
                Ok(fill)
                    if crate::region_context::untangle::layout_clear(
                        &disk.source,
                        &disk.ring,
                        &disk.faces,
                        &fill.layout.input.points,
                        &fill.layout.input.faces,
                        budget,
                    )? =>
                {
                    return Ok(Some(fill));
                }
                Ok(_) | Err(Error::Solve { .. }) => (),
                Err(error) => return Err(error),
            }
        }
    }
    Ok(None)
}

fn rim_front_rows(
    disk: &DiskInput,
    border: &[Point],
    masks: &[u8],
    axes: &[usize],
    slot: i32,
    budget: &Budget,
) -> Result<Option<SlottedLayout>, Error> {
    if masks.len() > 1 {
        return Ok(None);
    }
    use crate::vector::{cross, dot, sub};
    let n = border.len();
    let edge = sub(border[1], border[0]);
    let scale = dot(edge, edge);
    if scale <= 0. {
        return Ok(None);
    }
    let mut remaining = Vec::with_capacity(n);
    for (i, &p) in border.iter().enumerate() {
        let u = sub(p, border[(i + n - 1) % n]);
        let v = sub(border[(i + 1) % n], p);
        if (dot(u, u) - scale).abs() > scale * 2e-4 {
            return Ok(None);
        }
        remaining.push(if (dot(u, v) - scale).abs() <= scale * 2e-4 {
            2
        } else if dot(u, v).abs() <= scale * 2e-4 {
            if dot(cross(u, v), disk.normal) > 0. {
                1
            } else {
                3
            }
        } else {
            return Ok(None);
        });
    }
    let source = RowSource::shared(disk, budget)?;
    let Some(seed) = crate::clipped_grid::advance(border, remaining, budget, &|p| {
        Ok(source.guide.nearest(p, budget)?.point)
    })?
    else {
        return Ok(None);
    };
    let crate::adaptive::Input {
        boundary: n,
        mut points,
        faces,
    } = seed.into_input();
    if !crate::reflection::fit_disk(
        n,
        &mut points,
        &faces,
        masks,
        crate::reflection::MIRROR_DISTANCE,
        budget,
    )? {
        return Ok(None);
    }
    let labels = vec![slot; faces.len()];
    match verified(
        n,
        points,
        faces,
        labels,
        masks,
        axes,
        &[],
        source.area,
        &source,
        budget,
    ) {
        Ok(fill)
            if crate::region_context::untangle::layout_clear(
                &disk.source,
                &disk.ring,
                &disk.faces,
                &fill.layout.input.points,
                &fill.layout.input.faces,
                budget,
            )? =>
        {
            Ok(Some(fill))
        }
        Ok(_) | Err(Error::Solve { .. }) => Ok(None),
        Err(error) => Err(error),
    }
}

/// An inset grid whose rings hold square cells, or every `spacing`th of those rings.
fn square_inset(
    disk: &DiskInput,
    masks: &[u8],
    axes: &[usize],
    spacing: usize,
    budget: &Budget,
) -> Result<Expanded, Error> {
    use crate::fill_options::Loops;
    let build = |loops| inset::build(disk, true, loops, masks, axes, true, budget);
    let crate::row_source::Inset { layout, loops } = build(Loops::Automatic)?;
    let rings = (loops as f64 / spacing.max(1) as f64).round_ties_even() as usize;
    let baseline = if rings == loops {
        layout
    } else {
        match build(Loops::Count(rings)) {
            Ok(fewer) => fewer.layout,
            // Every ring that holds square cells beats no fill.
            Err(Error::Solve { .. } | Error::Timeout) => layout,
            Err(error) => return Err(error),
        }
    };
    if masks.is_empty() {
        match stepped_core::minimum_partition(disk, &baseline, axes, budget) {
            Ok(Some(candidate)) => return Ok(candidate.with_origin("minimum partition")),
            Ok(None) | Err(Error::Solve { .. } | Error::Timeout) => (),
            Err(error) => return Err(error),
        }
    }
    Ok(baseline)
}

pub fn inset_density_layout(
    disk: &DiskInput,
    masks: &[u8],
    axes: &[usize],
    wanted: f64,
    budget: &Budget,
    center_pole: bool,
) -> Result<Expanded, Error> {
    enum Fit {
        Baseline(Result<Expanded, Error>),
        Stepped(Result<Option<Expanded>, Error>),
    }
    let missed = |layout: &Expanded| (layout.input.faces.len() as f64 - wanted).abs() > 0.5;
    let window = crate::budget::alternative_window();
    // The stepped core does not start from the baseline, so both are fitted together.
    // It is only wanted when the baseline misses the count or fails.
    let mut fits = crate::budget::in_order_pool(
        budget,
        vec![false, true],
        |stepped, budget| {
            if stepped {
                return Fit::Stepped(stepped_core::fit(disk, masks, axes, wanted, window, budget));
            }
            Fit::Baseline(fit_inset_density(disk.ring.len(), wanted, &|layers| {
                inset::fit(
                    disk,
                    true,
                    crate::fill_options::Loops::Count(layers),
                    inset::Symmetry { masks, axes },
                    budget,
                    Some(wanted),
                    center_pole,
                )
            }))
        },
        |fit| match fit {
            Fit::Baseline(Ok(layout)) if !missed(layout) => Some(0.),
            _ => None,
        },
    )
    .into_iter();
    let (Some(Fit::Baseline(baseline)), Some(Fit::Stepped(attempt))) = (fits.next(), fits.next())
    else {
        unreachable!("the baseline and the stepped core are fitted in this order");
    };
    let baseline = match (baseline, &attempt) {
        (Err(Error::Solve { .. } | Error::Timeout), Ok(Some(stepped))) => {
            return Ok(stepped.clone().with_origin("stepped core"));
        }
        (baseline, _) => baseline?,
    };
    if masks.is_empty() {
        // The partition review starts from the finished baseline and gets the time left.
        match stepped_core::minimum_partition(disk, &baseline, axes, budget) {
            Ok(Some(candidate)) => {
                return Ok(candidate.with_origin("minimum partition"));
            }
            Ok(None) | Err(Error::Solve { .. } | Error::Timeout) => (),
            Err(error) => return Err(error),
        }
    }
    if missed(&baseline) {
        if crate::budget::tracing() {
            match &attempt {
                Ok(result) => eprintln!(
                    "stepped core target={wanted:.2} baseline={} candidate={:?}",
                    baseline.input.faces.len(),
                    result.as_ref().map(|g| g.input.faces.len())
                ),
                Err(error) => eprintln!("stepped core target={wanted:.2} stopped: {error:?}"),
            }
        }
        match attempt {
            Ok(Some(candidate)) => {
                return Ok(candidate.with_origin("stepped core"));
            }
            Ok(None) | Err(Error::Solve { .. } | Error::Timeout) => (),
            Err(error) => return Err(error),
        }
    }
    Ok(baseline.with_origin("inset baseline"))
}
