// SPDX-License-Identifier: CC0-1.0
use super::{
    Budget, DiskInput, Error, Expanded, Point, RowSource, SlottedLayout, balance_area, dot, inset,
    length, mix, perimeter, refine_generated_rows, retained, sub, transverse, verified,
};
use crate::row_mesh::Ground;
use crate::surface_field::SurfaceField;
use rayon::prelude::*;
use std::collections::BTreeMap;
use std::collections::BTreeSet;
use std::collections::HashMap;
use std::sync::Arc;

/// The replaced region a prepared surface or grid field is cached for.
#[derive(Clone, PartialEq)]
pub struct Region {
    rim: Vec<usize>,
    faces: Vec<usize>,
}

impl Region {
    pub fn of(disk: &DiskInput) -> Self {
        Self {
            rim: disk.ring.clone(),
            faces: disk.faces.iter().copied().collect(),
        }
    }
}

/// The cache key of a grid field: the replaced region and the grid placement.
#[derive(PartialEq)]
pub struct Key {
    region: Region,
    corners: Corners,
}

/// Where a rectangular grid sits on the rim: its first corner station and its width.
/// The derived order compares the corner, then the width.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub struct Corners {
    pub corner: usize,
    pub width: usize,
}

/// A rectangular rim partition and the cost of its four side arcs.
#[derive(Clone, Copy)]
pub struct Partition {
    pub cost: f64,
    pub corners: Corners,
}

/// A banded grid to map onto the surface, and how far its face count misses the target.
#[derive(Clone, Copy)]
struct Growth {
    miss: f64,
    width_pairs: usize,
    height_pairs: usize,
    layers: usize,
    uniform: bool,
    inner: bool,
    /// The transition merges three rim edges into one instead of splitting them.
    coarser: bool,
}

/// Up to eight grids of larger cells than the rim's for `target` faces: those whose count the
/// score charges nothing for or least, then those with the squarest cells.
fn coarser_specs(w: usize, h: usize, target: f64) -> Vec<Growth> {
    use crate::density_band::{Bands, coarser_count, most_merges};
    let mut ranked = Vec::new();
    for x in 0..=most_merges(w) {
        for y in 0..=most_merges(h) {
            if x + y == 0 {
                continue;
            }
            let (wide, high) = (((w - 2 * x) * h) as f64, ((h - 2 * y) * w) as f64);
            for uniform in [true, false] {
                for layers in if uniform { 1..9 } else { 2..9 } {
                    let bands = Bands {
                        width_pairs: x,
                        height_pairs: y,
                        layers,
                    };
                    let count = coarser_count(w, h, bands, uniform) as f64;
                    let order = [
                        crate::fill_score::density_miss(count, target),
                        (wide / high).ln().abs(),
                        layers as f64,
                    ];
                    let growth = Growth {
                        miss: count - target,
                        width_pairs: x,
                        height_pairs: y,
                        layers,
                        uniform,
                        inner: false,
                        coarser: true,
                    };
                    ranked.push((order, growth));
                }
            }
        }
    }
    ranked.sort_by(|(a, _), (b, _)| a.partial_cmp(b).unwrap());
    ranked.into_iter().take(8).map(|(_, spec)| spec).collect()
}

/// A fill triangle seen beside an edge, by its vertices and unit normal.
#[derive(Clone, Copy)]
struct Side {
    ids: [usize; 3],
    normal: Point,
}

/// The best layout of a Rows grid fit so far.
#[derive(Default)]
struct GridProgress {
    best: Option<Expanded>,
    score: Option<crate::candidate_audit::Key>,
}

pub fn density_error(layout: &Expanded, target_area: f64) -> f64 {
    let crate::adaptive::Input {
        boundary: _,
        points,
        faces,
    } = layout.input.as_ref();
    let (mut area, mut error) = (0., 0.);
    for face in faces {
        let size = f64::from(crate::density_inset::newell_area(
            face.iter().map(|&v| points[v]),
        ));
        if size > 0. {
            area += size;
            error += size * (size / target_area).ln().abs();
        }
    }
    error / area.max(f64::MIN_POSITIVE)
}

/// The replaced surface prepared for rows, its rim vertices first in ring order.
fn ground(disk: &DiskInput, budget: &Budget) -> Result<Arc<Ground>, Error> {
    let surface = disk.source.surface(disk.faces.iter().copied());
    let mut vertices = disk.ring.clone();
    let boundary: BTreeSet<_> = vertices.iter().copied().collect();
    let used: BTreeSet<_> = surface
        .faces
        .iter()
        .flat_map(|&f| surface.corners(f).iter().map(|&v| v as usize))
        .collect();
    vertices.extend(used.difference(&boundary).copied());
    let local: BTreeMap<_, _> = vertices.iter().enumerate().map(|(i, &v)| (v, i)).collect();
    let polygons: Vec<Vec<_>> = surface
        .faces
        .iter()
        .map(|&f| {
            surface
                .corners(f)
                .iter()
                .map(|&v| local[&(v as usize)])
                .collect()
        })
        .collect();
    let points = vertices.iter().map(|&v| surface.mesh.point(v)).collect();
    Ground::new(points, &polygons, &[], budget)
}

/// The field whose rows cross a grid of an `n`-edge rim, placed at `corners`.
fn field(
    ground: Arc<Ground>,
    n: usize,
    corners: Corners,
    budget: &Budget,
) -> Result<SurfaceField, Error> {
    let Corners { corner, width: w } = corners;
    let h = n / 2 - w;
    let at = |i: usize| (corner + i) % n;
    let lower: Vec<_> = (0..=w).map(at).collect();
    let upper: Vec<_> = (0..=w).map(|i| at(2 * w + h - i)).collect();
    let station = |vertex: usize, j: usize| crate::surface_field::SideStation {
        vertex,
        height: Some(j as f64 / h as f64),
    };
    let left: Vec<_> = (0..=h).map(|j| station(at(n - j), j)).collect();
    let right: Vec<_> = (0..=h).map(|j| station(at(w + j), j)).collect();
    SurfaceField::open(ground, &lower, &upper, [&left, &right], budget)
}
/// Place a fresh strip on connected 3D sections between opposite rim arcs.
#[allow(clippy::too_many_arguments)]
pub fn fit_sections(
    disk: &DiskInput,
    border: &[Point],
    wanted: f64,
    slot: i32,
    masks: &[u8],
    axes: &[usize],
    budget: &Budget,
) -> Result<Option<SlottedLayout>, Error> {
    let n = border.len();
    let ranked = partitions(border, &inset::corners(border, masks), budget)?;
    let source = RowSource::shared(disk, budget)?;
    let eps = perimeter(border) * 1e-6;
    let trace = crate::budget::tracing();
    for partition in ranked.into_iter().take(6) {
        let Corners {
            corner: start,
            width: h,
        } = partition.corners;
        for (start, w, h) in [(start + h, n / 2 - h, h), (start, h, n / 2 - h)] {
            budget.check()?;
            let ring: Vec<_> = (0..n).map(|i| border[(start + i) % n]).collect();
            // The arcs run opposite ways around the ring: the second is sampled from its
            // far end (`sample(u, 2w+h, true)`), so its direction is from 2w+h to w+h.
            let direction = crate::vector::mathutils_normalized(crate::vector::add(
                sub(ring[w], ring[0]),
                sub(ring[w + h], ring[2 * w + h]),
            ));
            let sample = |u: f64, end: usize, reverse: bool| {
                let k = u * w as f64;
                let i = (k.floor() as usize).min(w - 1);
                let at = |j| {
                    if reverse {
                        ring[(end + n - j) % n]
                    } else {
                        ring[(end + j) % n]
                    }
                };
                mix(at(i), at(i + 1), k - i as f64)
            };
            let spec = crate::layout::Spec {
                width: w,
                height: h,
                transitions: Vec::new(),
                start: 0,
            };
            let rows = ((wanted - (w * h) as f64) / n as f64).round().max(0.) as usize;
            let count = w * h + rows * n;
            if count > 65536 || (count as f64 - wanted).abs() > 1.5 * n as f64 {
                continue;
            }
            let crate::adaptive::Layout {
                uv: stations,
                mut faces,
                ..
            } = if rows == 0 {
                crate::layout::generate(&spec, n, &|| budget.check())?
            } else {
                crate::density_band::fitted(
                    &spec,
                    crate::density_band::Bands {
                        width_pairs: 0,
                        height_pairs: 0,
                        layers: rows,
                    },
                    true,
                    false,
                    &|| budget.check(),
                )?
            };
            let mut profiles = HashMap::new();
            let mut points = border.to_vec();
            for &[u, v] in &stations[n..] {
                let key = u.to_bits();
                if let std::collections::hash_map::Entry::Vacant(entry) = profiles.entry(key) {
                    let a = sample(u, 0, false);
                    let b = sample(u, 2 * w + h, true);
                    let across = crate::vector::mathutils_normalized(sub(b, a));
                    let normal = sub(
                        direction,
                        crate::vector::scale(across, f64::from(dot(direction, across))),
                    );
                    let profile = transverse::profile(&source, a, b, normal, eps, budget)?;
                    entry.insert(profile);
                }
                let Some(profile) = &profiles[&key] else {
                    break;
                };
                points.push(profile.at(v));
            }
            if points.len() != stations.len() {
                continue;
            }
            for v in faces.iter_mut().flatten().filter(|v| **v < n) {
                *v = (*v + start) % n;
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
                    if trace {
                        eprintln!(
                            "surface sections {w}x{h} admitted {} faces",
                            fill.layout.input.faces.len()
                        );
                    }
                    return Ok(Some(fill));
                }
                Ok(_) | Err(Error::Solve { .. }) => (),
                Err(error) => return Err(error),
            }
        }
    }
    Ok(None)
}

/// Rates the four side arcs of a grid by how far they stray from straight, less its corners' turns.
fn side_costs<'a>(points: &'a [Point], bends: &'a [f32]) -> impl Fn(Corners) -> Partition + 'a {
    let n = points.len();
    let half = n / 2;
    let mut lengths = vec![0.];
    for i in 0..2 * n {
        lengths.push(lengths[i] + length(points[i % n], points[(i + 1) % n]));
    }
    move |corners| {
        let Corners {
            corner: c,
            width: w,
        } = corners;
        let stations = [c, c + w, c + half, c + half + w, c + n];
        let cost = stations
            .windows(2)
            .map(|pair| {
                let (a, b) = (pair[0], pair[1]);
                ((lengths[b] - lengths[a]) / length(points[b % n], points[a % n]).max(1e-12))
                    .max(1.)
                    .ln()
            })
            .sum::<f64>()
            - 0.12 * f64::from(bends[c] + bends[(c + w) % half]);
        Partition { cost, corners }
    }
}

/// The rim station where the flow that leaves the patch at each station comes back to it.
fn returning(
    outside: &crate::flow::OutsideInput,
    stations: usize,
    budget: &Budget,
) -> Result<Vec<Option<usize>>, Error> {
    budget.check()?;
    let mut found = vec![None; stations];
    let mut ports = vec![0; stations];
    let at = |port: usize| match outside.ports[port].vertex {
        crate::flow::FlowVertex::Inside(row) => Some(row as usize),
        crate::flow::FlowVertex::Outside(_) => None,
    };
    for port in 0..outside.ports.len() {
        if let Some(station) = at(port) {
            ports[station] += 1;
            found[station] = outside.returns.get(port).copied().flatten().and_then(at);
        }
    }
    // A corner of the patch sends out two flows, and no grid row enters there.
    for (station, count) in found.iter_mut().zip(ports) {
        if count != 1 {
            *station = None;
        }
    }
    Ok(found)
}

/// How many rows of a grid meet themselves again after running around the mesh. The two ends of
/// a row have the same sum of stations as the corners its sides end at.
fn closed(corners: Corners, returns: &[Option<usize>]) -> usize {
    let Corners { corner, width } = corners;
    let n = returns.len();
    let half = n / 2;
    returns
        .iter()
        .enumerate()
        .filter(|&(station, back)| {
            let along = (station + n - corner) % half;
            let sum = 2 * corner + width + if along < width { half } else { 0 };
            along != 0 && along != width && back.is_some_and(|b| (station + b) % n == sum % n)
        })
        .count()
}

/// A grid and how many of its rows close into loops.
struct Closing {
    rows: usize,
    partition: Partition,
}

/// The grid that turns the most rows into closed loops, when that is more than each of `offered`
/// does. On a leg whose rows wind like a screw thread, its corners sit apart from the patch's.
fn closing(
    points: &[Point],
    rim: &inset::RimCorners,
    returns: &[Option<usize>],
    offered: &[Corners],
    budget: &Budget,
) -> Result<Option<Corners>, Error> {
    let n = points.len();
    let half = n / 2;
    let mut sums = BTreeMap::new();
    for (station, back) in returns.iter().enumerate() {
        if let Some(back) = back {
            *sums.entry((station + back) % n).or_insert(0usize) += 1;
        }
    }
    let least = offered
        .iter()
        .map(|&c| closed(c, returns))
        .max()
        .unwrap_or(0);
    let partition = side_costs(points, &rim.bends);
    let mut best: Option<Closing> = None;
    for (&sum, _) in sums.iter().filter(|&(_, &rows)| rows > 1) {
        for corner in 0..half {
            budget.check()?;
            for opposite in [0, half] {
                let width = (sum + 3 * n - 2 * corner - opposite) % n;
                if !rim.grids.widths(corner).contains(&width) {
                    continue;
                }
                let found = partition(Corners { corner, width });
                let rows = closed(found.corners, returns);
                if rows > least
                    && best.as_ref().is_none_or(|best| {
                        rows > best.rows
                            || rows == best.rows && found.cost < best.partition.cost - 1e-6
                    })
                {
                    best = Some(Closing {
                        rows,
                        partition: found,
                    });
                }
            }
        }
    }
    Ok(best.map(|best| best.partition.corners))
}

/// A notch can put the two sharpest turns two edges apart. Score all four side
/// arcs together before fixing a rectangular grid to those corners. Only the grids the
/// rim's mirrors allow are offered.
pub fn partitions(
    points: &[Point],
    rim: &inset::RimCorners,
    budget: &Budget,
) -> Result<Vec<Partition>, Error> {
    let inset::RimCorners { bends, grids, .. } = rim;
    let half = points.len() / 2;
    let partition = side_costs(points, bends);
    let mut starts = (0..half).collect::<Vec<_>>();
    starts.sort_by(|&a, &b| bends[b].total_cmp(&bends[a]));
    let mut ranked = Vec::new();
    // A mirrored rim has one width to score for each start, so it can afford every start.
    let most = if grids.mirrored() { half } else { 32 };
    for &c in starts.iter().take(most) {
        budget.check()?;
        for w in grids.widths(c).take_while(|&w| w <= half / 2) {
            ranked.push(partition(Corners {
                corner: c,
                width: w,
            }));
        }
    }
    // Symmetric starts can differ only in the rounding of arc lengths.
    ranked.sort_by_key(|partition| {
        (
            (partition.cost * 1e6).round_ties_even() as i64,
            partition.corners,
        )
    });
    Ok(ranked)
}

/// The inset grids one Density grid search has built, by ring count. An inset grid
/// does not depend on the grid corners or the requested count, so every corner pair
/// of one search offers the same layouts. An interrupted build is not kept.
#[derive(Default)]
struct InsetBuilds {
    built: std::cell::RefCell<BTreeMap<usize, Result<Expanded, Error>>>,
    /// How many rings of square cells the surface holds, once measured.
    square: std::cell::Cell<Option<usize>>,
}

/// What sets the rows of a grid search.
#[derive(Clone, Copy, Debug)]
pub enum GridRequest {
    /// A Density request's face count.
    Count { faces: f64 },
    /// Cells `spacing` times as deep as the rim's edges are long. No face count is aimed at:
    /// it follows from the rim and the shape of the cells.
    Square { spacing: usize },
}

impl GridRequest {
    /// The face count a Density request aims for.
    fn count(self) -> Option<f64> {
        match self {
            Self::Count { faces } => Some(faces),
            Self::Square { .. } => None,
        }
    }
}

#[allow(clippy::too_many_arguments)]
pub fn fit(
    disk: &DiskInput,
    slots: &[i32],
    masks: &[u8],
    axes: &[usize],
    request: Option<GridRequest>,
    peel: bool,
    fixed_corners: Option<Corners>,
    budget: &Budget,
) -> Result<Option<SlottedLayout>, Error> {
    fit_corners(
        disk,
        slots,
        masks,
        axes,
        request,
        peel,
        fixed_corners,
        &InsetBuilds::default(),
        budget,
    )
}

#[allow(clippy::too_many_arguments)]
fn fit_corners(
    disk: &DiskInput,
    slots: &[i32],
    masks: &[u8],
    axes: &[usize],
    request: Option<GridRequest>,
    peel: bool,
    fixed_corners: Option<Corners>,
    insets: &InsetBuilds,
    budget: &Budget,
) -> Result<Option<SlottedLayout>, Error> {
    let n = disk.ring.len();
    let border: Vec<_> = disk.ring.iter().map(|&v| disk.source.point(v)).collect();
    let rim = inset::corners(&border, masks);
    let (corner, w) = (rim.start, rim.width);
    let manual_core = w * (n / 2 - w);
    let outside = crate::row_source::outside_context(disk, budget)?;
    let source = RowSource::shared(disk, budget)?;
    let rank = |layout: &Expanded| -> Result<crate::candidate_audit::Score, Error> {
        let asked = match request {
            Some(GridRequest::Square { spacing }) => {
                crate::fill_score::Request::coarseness(spacing, source.unit)
            }
            _ => crate::fill_score::Request::density(request.and_then(GridRequest::count)),
        }
        .within(budget.grid_interval, disk.faces.len());
        let rated = source.rated(layout, &[], &outside, asked, budget)?;
        Ok(rated.score())
    };
    if request.is_some() && fixed_corners.is_none() {
        let ranked = partitions(&border, &rim, budget)?[0].corners;
        let manual = Corners { corner, width: w };
        let mut pairs = vec![manual];
        if ranked != manual {
            pairs.push(ranked);
        }
        let returns = returning(&outside, n, budget)?;
        pairs.extend(closing(&border, &rim, &returns, &pairs, budget)?);
        let mut best: Option<SlottedLayout> = None;
        let mut error: Option<crate::candidate_audit::Key> = None;
        for pair in pairs {
            match fit_corners(
                disk,
                slots,
                masks,
                axes,
                request,
                peel,
                Some(pair),
                insets,
                budget,
            ) {
                Ok(Some(candidate)) => {
                    let score = match rank(&candidate.layout) {
                        Err(Error::Timeout) => return Ok(best.or(Some(candidate))),
                        result => result?,
                    };
                    let grid = candidate.layout.assessed(
                        budget,
                        "grid partition",
                        score,
                        &candidate.slots,
                    );
                    if error.as_ref().is_none_or(|old| grid.key() < old) {
                        error = Some(grid.key().clone());
                        best = Some(SlottedLayout {
                            layout: grid,
                            slots: candidate.slots,
                        });
                    }
                }
                Err(Error::Timeout) if best.is_some() => break,
                Err(e) => return Err(e),
                Ok(None) => (),
            }
        }
        if budget.whole_grid
            && let Some(SlottedLayout {
                layout,
                slots: labels,
            }) = &best
        {
            let improve = || -> Result<Option<Expanded>, Error> {
                let Some(proposal) = spread_turns(layout, &source, masks, axes, budget)? else {
                    return Ok(None);
                };
                let score = rank(&proposal)?;
                let proposal = proposal.assessed(budget, "grid turn redistribution", score, labels);
                if proposal.key() < layout.key()
                    && crate::region_context::untangle::layout_clear(
                        &disk.source,
                        &disk.ring,
                        &disk.faces,
                        &proposal.input.points,
                        &proposal.input.faces,
                        budget,
                    )?
                {
                    return Ok(Some(proposal));
                }
                Ok(None)
            };
            match improve() {
                Ok(Some(fit)) => {
                    return Ok(Some(SlottedLayout {
                        layout: fit,
                        slots: labels.clone(),
                    }));
                }
                Ok(None) | Err(Error::Timeout | Error::Solve { .. }) => (),
                Err(e) => return Err(e),
            }
        }
        return Ok(best);
    }
    let Corners { corner, width: w } = fixed_corners.unwrap_or(Corners { corner, width: w });
    let h = n / 2 - w;
    let counted = request.and_then(GridRequest::count);
    let target = counted.unwrap_or((w * h) as f64);
    let trace = crate::budget::tracing();
    if trace {
        eprintln!(
            "fill rows ring={n} source={} corner={corner} grid={w}x{h} target={target:.6} peel={peel}",
            disk.faces.len(),
        );
    }
    if target > 65536. || w * h > 65536 {
        return Ok(None);
    }
    let area = source.area;
    let mut local = GridProgress::default();
    let progress = &mut local;
    let result = |progress: &GridProgress| {
        progress.best.as_ref().map(|layout| SlottedLayout {
            layout: layout.clone(),
            slots: vec![slots.first().copied().unwrap_or(0); layout.input.faces.len()],
        })
    };
    let assess = |progress: &mut GridProgress,
                  layout: Expanded|
     -> Result<Option<Expanded>, Error> {
        let made = layout.input.faces.len() as f64;
        let physical = counted.map_or(0., |count| density_error(&layout, area / count));
        let score = rank(&layout)?;
        let layout = layout.assessed(budget, "surface grid", score, &[]);
        let rating = layout.key().clone();
        if trace {
            eprintln!(
                "fill rows offer count={made} score={rating:?} area_error={physical:.6} peel={peel}"
            );
        }
        // Within the interval when one is set, otherwise within the surface target.
        let within = rating.part(if budget.grid_interval.is_some() {
            "outside_interval"
        } else {
            "excess"
        }) == 0.;
        if progress.score.as_ref().is_none_or(|old| rating < *old) {
            let clear = crate::region_context::untangle::layout_clear(
                &disk.source,
                &disk.ring,
                &disk.faces,
                &layout.input.points,
                &layout.input.faces,
                budget,
            )?;
            if trace {
                eprintln!("fill rows count={made} exterior_clear={clear}");
            }
            if !clear {
                return Ok(None);
            }
            progress.score = Some(rating);
            progress.best = Some(layout.clone());
        }
        Ok((budget.whole_grid
            && counted.is_some()
            && made <= 4096.
            && physical > 1.25f64.ln()
            && within
            && (made - target).abs() < 0.16 * target)
            .then_some(layout))
    };
    let offer = |progress: &mut GridProgress, layout: Expanded| -> Result<(), Error> {
        if let Some(layout) = assess(progress, layout)? {
            match balance_area(
                disk,
                &layout,
                masks,
                axes,
                15.min(4096 / layout.input.faces.len()),
                budget,
            ) {
                Ok(Some(fit)) => {
                    assess(progress, fit)?;
                }
                Ok(None) | Err(Error::Solve { .. }) => (),
                Err(error) => return Err(error),
            }
        }
        Ok(())
    };
    let build_inset = |loops| inset::build(disk, true, loops, masks, axes, false, budget);
    let regular = match request {
        // As many rings as hold square cells, or every `spacing`th of them.
        Some(GridRequest::Square { spacing }) => {
            let rings = match insets.square.get() {
                Some(rings) => rings,
                None => match build_inset(crate::fill_options::Loops::Automatic) {
                    Ok(super::Inset { layout, loops }) => {
                        insets.built.borrow_mut().insert(loops, Ok(layout));
                        loops
                    }
                    Err(Error::Solve { .. }) => 0,
                    Err(e) => return Err(e),
                },
            };
            insets.square.set(Some(rings));
            (rings as f64 / spacing.max(1) as f64).round_ties_even() as usize
        }
        _ => ((target - manual_core as f64) / n as f64)
            .round_ties_even()
            .max(0.) as usize,
    };
    if request.is_some() {
        let mut loops = vec![regular, regular.saturating_sub(1), regular + 1, 0];
        loops.sort_unstable();
        loops.dedup();
        loops.sort_by(|&a, &b| {
            let distance = |k: usize| match counted {
                Some(target) => ((manual_core + k * n) as f64 - target).abs(),
                None => k.abs_diff(regular) as f64,
            };
            distance(a).total_cmp(&distance(b))
        });
        for k in loops {
            if manual_core + k * n > 65536 {
                continue;
            }
            let known = insets.built.borrow().get(&k).cloned();
            let built = known.unwrap_or_else(|| {
                let built =
                    build_inset(crate::fill_options::Loops::Count(k)).map(|inset| inset.layout);
                if !matches!(built, Err(Error::Timeout | Error::Cancelled)) {
                    insets.built.borrow_mut().insert(k, built.clone());
                }
                built
            });
            match built.and_then(|layout| offer(progress, layout)) {
                Ok(()) | Err(Error::Solve { .. }) => (),
                Err(Error::Timeout) if progress.best.is_some() => return Ok(result(progress)),
                Err(e) => return Err(e),
            }
        }
    }
    let mapped = (|| -> Result<(), Error> {
        let region = Region::of(disk);
        let corners = Corners { corner, width: w };
        let cache = disk.source.row_cache.of::<crate::disk_input::RowCache>();
        // Every grid placement shares the prepared surface.
        let surface = retained(&cache.grounds, region.clone(), || ground(disk, budget))?;
        let map = retained(&cache.grids, Key { region, corners }, || {
            field(surface, n, corners, budget).map(Arc::new)
        })?;
        let growth = |count: f64, width_pairs, height_pairs, layers, uniform, inner| Growth {
            miss: count - target,
            width_pairs,
            height_pairs,
            layers,
            uniform,
            inner,
            coarser: false,
        };
        let mut specs = Vec::new();
        specs.push(growth((w * h) as f64, 0, 0, 0, true, false));
        if counted.is_none() && request.is_some() {
            // The plain grid with a ring more or fewer than square cells need, and wider
            // cores reached through a transition on the first or the last ring.
            for x in 0..=3.min(w / 2) {
                for y in 0..=3.min(h / 2) {
                    let (cw, ch) = (w + 2 * x, h + 2 * y);
                    let first = cw * ch + n + 2 * (x + y);
                    for k in regular.saturating_sub(1).max(1)..=regular + 1 {
                        for (inner, stride) in [(false, 2 * (cw + ch)), (true, n)] {
                            if inner && (x + y == 0 || k < 2 || !budget.whole_grid) {
                                continue;
                            }
                            let count = first + (k - 1) * stride;
                            if count <= 65536 {
                                specs.push(growth(count as f64, x, y, k, true, inner));
                            }
                        }
                    }
                }
            }
        }
        if counted.is_some() {
            for x in 0..=3.min(w / 2) {
                for y in 0..=3.min(h / 2) {
                    let (cw, ch) = (w + 2 * x, h + 2 * y);
                    let first = cw * ch + n + 2 * (x + y);
                    // Preserve regular rows near the rim by making the
                    // transition on the last ring instead of the first.
                    if x + y > 0 && budget.whole_grid {
                        let late = ((target - first as f64) / n as f64)
                            .round_ties_even()
                            .max(1.) as usize
                            + 1;
                        let count = first + (late - 1) * n;
                        if count <= 65536 {
                            specs.push(growth(count as f64, x, y, late, true, true));
                        }
                    }
                    let stride = 2 * (cw + ch);
                    let near = ((target - first as f64) / stride as f64)
                        .round_ties_even()
                        .max(0.) as usize
                        + 1;
                    for k in near.saturating_sub(1).max(1)..=near + 1 {
                        let count = first + (k - 1) * stride;
                        if count <= 65536 {
                            specs.push(growth(count as f64, x, y, k, true, false));
                        }
                    }
                }
            }
        }
        if counted.is_some() {
            for xp in 0..=(w / 2).min(12) {
                for yp in 0..=(h / 2).min(12) {
                    let (mut cw, mut ch, mut x, mut y) = (w, h, xp, yp);
                    let mut bands = 0;
                    for k in 1.. {
                        bands += 2 * (cw + ch + x + y);
                        cw += 2 * x;
                        ch += 2 * y;
                        let count = bands + cw * ch;
                        if count > 65536 {
                            break;
                        }
                        if k > 1 {
                            specs.push(growth(count as f64, xp, yp, k, false, false));
                        }
                        if count as f64 >= target {
                            break;
                        }
                        x = cw / 2;
                        y = ch / 2;
                        if x == 0 && y == 0 {
                            break;
                        }
                    }
                }
            }
        }
        specs.sort_by(|a, b| {
            let turns = |s: &Growth| s.width_pairs + s.height_pairs;
            if counted.is_none() {
                // The fewest extra turns first, then the ring count nearest square cells.
                let order = |s: &Growth| {
                    let off = if s.layers == 0 {
                        0
                    } else {
                        s.layers.abs_diff(regular)
                    };
                    (turns(s), off, s.layers, s.inner)
                };
                return order(a).cmp(&order(b));
            }
            a.miss
                .abs()
                .total_cmp(&b.miss.abs())
                .then((turns(a), a.layers).cmp(&(turns(b), b.layers)))
        });
        specs.truncate(8);
        if counted.is_some() && ((w * h) as f64) < target && !specs.iter().any(|s| s.layers == 0) {
            specs.push(growth((w * h) as f64, 0, 0, 0, true, false));
        }
        if counted.is_some() && target * source.unit * source.unit < area {
            specs.extend(coarser_specs(w, h, target));
        }
        for spec in specs {
            let Growth {
                width_pairs: x,
                height_pairs: y,
                layers: k,
                uniform,
                inner,
                coarser,
                ..
            } = spec;
            let spec = crate::layout::Spec {
                width: w,
                height: h,
                transitions: Vec::new(),
                start: 0,
            };
            let crate::adaptive::Layout { uv, mut faces, .. } = if k == 0 {
                crate::layout::generate(&spec, n, &|| budget.check())?
            } else if coarser {
                let bands = crate::density_band::Bands {
                    width_pairs: x,
                    height_pairs: y,
                    layers: k,
                };
                crate::density_band::coarser(&spec, bands, uniform, &|| budget.check())?
            } else {
                crate::density_band::fitted(
                    &spec,
                    crate::density_band::Bands {
                        width_pairs: x,
                        height_pairs: y,
                        layers: k,
                    },
                    uniform,
                    inner,
                    &|| budget.check(),
                )?
            };
            let mut points = border.clone();
            let stations = &uv[n..];
            let place = |&[u, v]: &[f64; 2]| map.place(u, v, false, budget);
            let interior = if stations.len() >= 1024 {
                // The ordered results preserve the serial candidate's first refusal.
                stations
                    .par_iter()
                    .with_min_len(256)
                    .map(place)
                    .collect::<Vec<_>>()
                    .into_iter()
                    .collect::<Result<Vec<_>, _>>()
            } else {
                stations.iter().map(place).collect::<Result<Vec<_>, _>>()
            };
            match interior {
                Ok(interior) => points.extend(interior),
                Err(error @ Error::Solve { .. }) => {
                    if trace {
                        eprintln!(
                            "fill rows growth=({x},{y},{k}) surface mapping refused: {error:?}"
                        );
                    }
                    continue;
                }
                Err(e) => return Err(e),
            }
            for v in faces.iter_mut().flatten() {
                if *v < n {
                    *v = (*v + corner) % n;
                }
            }
            let count = faces.len();
            let fitted = match verified(
                n,
                points,
                faces,
                Vec::new(),
                masks,
                axes,
                &[],
                area,
                &source,
                budget,
            ) {
                Ok(fill) => Some(fill.layout),
                Err(error @ Error::Solve { .. }) => {
                    if trace {
                        eprintln!(
                            "fill rows growth=({x},{y},{k}) count={count} mapped geometry refused: {error:?}"
                        );
                    }
                    None
                }
                Err(error) => return Err(error),
            };
            if let Some(layout) = fitted {
                // Offered first: running out of time while refining must not lose it.
                offer(progress, layout.clone())?;
                if k == 0
                    && ((w * h) as f64) < target
                    && let Some(refined) =
                        refine_generated_rows(&layout, &source, masks, axes, target, budget)?
                {
                    offer(progress, refined)?;
                }
            }
        }
        Ok(())
    })();
    match mapped {
        Ok(()) | Err(Error::Solve { .. }) => Ok(result(progress)),
        Err(Error::Timeout) if progress.best.is_some() => Ok(result(progress)),
        Err(e) => Err(e),
    }
}

pub fn regular(
    disk: &DiskInput,
    masks: &[u8],
    axes: &[usize],
    budget: &Budget,
) -> Result<Expanded, Error> {
    let border = disk
        .ring
        .iter()
        .map(|&v| disk.source.point(v))
        .collect::<Vec<_>>();
    let rim = inset::corners(&border, masks);
    let chords = partitions(&border, &rim, budget)?;
    let bends = &rim.bends;
    let mut trials = chords.clone();
    // On curled surfaces long sides have short chords. Prefer two strong
    // pairs of turns to the chord estimate for this last grid sweep.
    let half = border.len() / 2;
    let weaker_turn = |c: Corners| bends[c.corner].min(bends[(c.corner + c.width) % half]);
    trials.sort_by(|a, b| weaker_turn(b.corners).total_cmp(&weaker_turn(a.corners)));
    // The first grid that fits from each order competes.
    let source = RowSource::shared(disk, budget)?;
    let outside = crate::row_source::outside_context(disk, budget)?;
    let mut tried = BTreeSet::new();
    let mut best: Option<Expanded> = None;
    'orders: for order in [trials, chords] {
        for Partition { corners, .. } in order {
            if !tried.insert(corners) {
                continue;
            }
            let fitted = fit(disk, &[], masks, axes, None, false, Some(corners), budget);
            let layout = match fitted {
                Ok(Some(fill)) => fill.layout,
                Ok(None) => continue,
                Err(Error::Timeout) if best.is_some() => break 'orders,
                Err(error) => return Err(error),
            };
            let rated = match source.rated(&layout, &[], &outside, Default::default(), budget) {
                Err(Error::Timeout) => return Ok(best.unwrap_or(layout)),
                rated => rated?,
            };
            let layout = layout.assessed(budget, "regular grid", rated.score(), &[]);
            if crate::budget::first_found() && rated.rank.clean() {
                return Ok(layout);
            }
            if best.as_ref().is_none_or(|old| layout.key() < old.key()) {
                best = Some(layout);
            }
            break;
        }
    }
    if let Some(layout) = best {
        return Ok(layout);
    }
    Err(Error::Solve {
        message: "No tested rectangular grid passed the checks on the original surface.",
        reasons: 0,
    })
}

// Distribute a sharp turn over adjacent triangles on the actual guide.
// The derivative of the normal dot product at a corner is the opposite
// edge crossed with the other normal's tangent component, divided by
// twice the triangle area. Weight by that area to limit skinny-cell steps.
fn spread_turns(
    layout: &Expanded,
    source: &RowSource,
    masks: &[u8],
    axes: &[usize],
    budget: &Budget,
) -> Result<Option<Expanded>, Error> {
    use crate::vector::{add, cross, mathutils_dot, mathutils_normalized, scale, sub};
    let crate::adaptive::Input {
        boundary: rim,
        points,
        faces,
    } = layout.input.as_ref();
    let mut trial = points.clone();
    let mut maps = None;
    let passes = 24.min(4096 / faces.len());
    for pass in 0..=passes {
        let mut sides = BTreeMap::new();
        let mut moves = vec![[0.; 3]; points.len()];
        let mut sharp = false;
        for face in faces {
            budget.check()?;
            let polygon: Vec<_> = face.iter().map(|&i| trial[i]).collect();
            for tri in crate::face_checks::triangles(&polygon) {
                let ids = tri.map(|i| face[i]);
                let [a, b, c] = ids.map(|i| trial[i]);
                let normal = mathutils_normalized(cross(sub(b, a), sub(c, a)));
                for j in 0..3 {
                    let (u, v) = (ids[j], ids[(j + 1) % 3]);
                    let Some(Side {
                        ids: other,
                        normal: n,
                    }) = sides.insert((u.min(v), u.max(v)), Side { ids, normal })
                    else {
                        continue;
                    };
                    let dot = mathutils_dot(n, normal);
                    sharp |= dot <= 0.;
                    if dot >= 0.25 {
                        continue;
                    }
                    for (vertices, p, q) in [(ids, normal, n), (other, n, normal)] {
                        let tangent = scale(sub(q, scale(p, dot)), 0.25 - dot);
                        for (i, &v) in vertices.iter().enumerate() {
                            let edge =
                                sub(trial[vertices[(i + 1) % 3]], trial[vertices[(i + 2) % 3]]);
                            moves[v] = add(moves[v], cross(edge, tangent));
                        }
                    }
                }
            }
        }
        if !sharp {
            if pass == 0 {
                return Ok(None);
            }
            let SlottedLayout { layout: result, .. } = verified(
                *rim,
                trial,
                faces.clone(),
                Vec::new(),
                masks,
                axes,
                &[],
                source.area,
                source,
                budget,
            )?;
            return Ok(Some(result.with_origins_from(layout)));
        }
        if pass == passes {
            break;
        }
        if maps.is_none() {
            maps = layout.reflection_maps(masks, crate::reflection::MIRROR_DISTANCE, budget)?;
        }
        let Some(maps) = &maps else { return Ok(None) };
        for (i, delta) in moves.into_iter().enumerate().skip(*rim) {
            if delta != [0.; 3] {
                trial[i] = source
                    .guide
                    .nearest(add(trial[i], scale(delta, 0.12)), budget)?
                    .point;
            }
        }
        if !maps.is_empty() {
            crate::reflection::fit_partners(&mut trial, *rim, masks, maps);
            for map in maps.iter() {
                for &v in &map[..*rim] {
                    trial[v] = points[v];
                }
            }
            trial[..*rim].copy_from_slice(&points[..*rim]);
        }
    }
    Ok(None)
}
