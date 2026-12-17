// SPDX-License-Identifier: CC0-1.0
//! Redistribute complete face strips by physical area, retaining their shared contours.
use super::*;
use rayon::prelude::*;
#[path = "surface_bridge.rs"]
mod bridge;
#[path = "surface_front.rs"]
mod front;
#[path = "surface_inset.rs"]
pub(super) mod inset;
#[path = "stepped_core.rs"]
mod stepped_core;
#[path = "surface_strip.rs"]
mod strip;
#[path = "surface_grid.rs"]
mod surface_grid;
#[path = "transverse_rows.rs"]
mod transverse;
#[allow(clippy::too_many_arguments)]
pub(super) fn inset(
    disk: &DiskInput,
    grid: bool,
    loops: Option<usize>,
    masks: &[u8],
    axes: &[usize],
    relax: bool,
    tris: bool,
    budget: &Budget,
) -> Result<(Expanded, usize), Error> {
    inset_layouts(disk, grid, loops, masks, axes, relax, tris, budget).map_err(|error| {
        crate::face_checks::summarize(error, crate::face_checks::INSET_FACE_FAILURE)
    })
}

#[allow(clippy::too_many_arguments)]
fn inset_layouts(
    disk: &DiskInput,
    grid: bool,
    loops: Option<usize>,
    masks: &[u8],
    axes: &[usize],
    relax: bool,
    tris: bool,
    budget: &Budget,
) -> Result<(Expanded, usize), Error> {
    if grid && tris && disk.ring.len() % 2 == 1 {
        return odd_inset(disk, loops, masks, axes, relax, budget, None)
            .map(|(layout, loops, _)| (layout, loops));
    }
    if let Some(result) = transverse_inset(disk, grid, loops, masks, axes, relax, budget)? {
        return Ok(result);
    }
    match inset::build(disk, grid, loops, masks, axes, relax, true, budget) {
        Err(original @ Error::Solve(..)) if loops.is_some_and(|count| count > 0) => {
            let count = loops.unwrap();
            match inset_cap_rows(disk, grid, count, masks, axes, relax, budget) {
                Ok(Some(layout)) => Ok((layout, count)),
                Ok(None) | Err(Error::Solve(..)) => Err(original),
                Err(error) => Err(error),
            }
        }
        Err(first @ Error::Solve(..))
            if grid
                && loops.is_none_or(|count| count == 0)
                && disk.complete_rim
                && disk.ring.len() >= 4
                && disk.ring.len().is_multiple_of(2)
                && !disk.faces.is_empty()
                && disk.vertices.len() + disk.faces.len() == disk.edges.len() + 1 =>
        // A mirror-plane refusal names its own remedy; keep it over the general report.
        {
            surface_grid::regular(disk, masks, axes, relax, budget)
                .map(|layout| (layout.with_origin("regular surface grid"), 0))
                .map_err(|error| match error {
                    Error::Solve(..)
                        if matches!(
                            first,
                            Error::Solve(_, crate::errors::reason::SEAM_CROSSING)
                        ) =>
                    {
                        first
                    }
                    error => error,
                })
        }
        result => result,
    }
}

/// Add the requested collar to a newly generated cap. Its local interior
/// directions are useful when rays to a single pole cross on the source.
fn inset_cap_rows(
    disk: &DiskInput,
    grid: bool,
    layers: usize,
    masks: &[u8],
    axes: &[usize],
    relax: bool,
    budget: &Budget,
) -> Result<Option<Expanded>, Error> {
    let (cap, _) = inset(disk, grid, Some(0), masks, axes, false, false, budget)?;
    add_cap_rows(disk, &cap, layers, masks, axes, relax, budget)
}

pub(super) fn retarget_cap(
    disk: &DiskInput,
    base: Expanded,
    target: f64,
    masks: &[u8],
    axes: &[usize],
    relax: bool,
    budget: &Budget,
) -> Result<Expanded, Error> {
    let (n, points, cells) = base.input.as_ref();
    let count = cells.len() as f64;
    // A strip with no interior vertices cannot move to meet the patch's fit target.
    // Fit a ring around the region when the nearest count would leave it pinned.
    let pinned = if points.len() == *n && cells.len() > 1 {
        let source = RowSource::shared(disk, budget)?;
        layout_gap(&base, &source, budget)?
            > budget.surface_tolerance * (source.area / target.max(1.)).sqrt()
    } else {
        false
    };
    let fitted = if target > count || pinned {
        let layers = ((target - count) / *n as f64).round() as usize;
        if layers > 0 || pinned {
            add_cap_rows(disk, &base, layers.max(1), masks, axes, relax, budget)
        } else {
            Ok(None)
        }
    } else if target + 0.5 < count
        && let Some(quads) = cells
            .iter()
            .map(|f| f.as_slice().try_into().ok().map(Some))
            .collect::<Option<Vec<_>>>()
    {
        let source = RowSource::shared(disk, budget)?;
        coarsen_rows(
            *n,
            points.clone(),
            quads,
            &source,
            &[],
            masks,
            axes,
            relax,
            target,
            true,
            budget,
        )
        .map(|fit| fit.map(|(layout, _)| layout))
    } else {
        Ok(None)
    };
    match fitted {
        Ok(Some(candidate)) => Ok(candidate),
        Ok(None) | Err(Error::Solve(..) | Error::Timeout) => Ok(base),
        Err(error) => Err(error),
    }
}

fn add_cap_rows(
    disk: &DiskInput,
    cap: &Expanded,
    layers: usize,
    masks: &[u8],
    axes: &[usize],
    relax: bool,
    budget: &Budget,
) -> Result<Option<Expanded>, Error> {
    let (n, original, faces) = cap.input.as_ref();
    let n = *n;
    if faces.len().saturating_add(n.saturating_mul(layers)) > 65536 {
        return Ok(None);
    }
    let source = RowSource::shared(disk, budget)?;
    let mut neighbors = vec![Vec::new(); original.len()];
    for face in faces {
        let center = crate::vector::mean(face.iter().map(|&v| original[v]));
        for &v in face {
            neighbors[v].push(center);
        }
    }
    let mut directions: Vec<_> = neighbors
        .iter()
        .map(|row| crate::vector::mean(row.iter().copied()))
        .collect();
    let mut cells = Vec::new();
    for start in (0..n * layers).step_by(n) {
        for i in 0..n {
            let j = (i + 1) % n;
            cells.push(vec![start + i, start + j, start + n + j, start + n + i]);
        }
    }
    cells.extend(
        faces
            .iter()
            .map(|face| face.iter().map(|&v| v + n * layers).collect()),
    );
    let exterior = std::sync::OnceLock::new();
    let exterior = crate::region_context::untangle::LayoutBoundary {
        source: &disk.source,
        rim: &disk.ring,
        replaced: &disk.faces,
        baseline: &exterior,
    };
    let mut best = None;
    let projections: &[f64] = if budget.project_rows {
        &[1.]
    } else {
        &[1., 0.5, 0.]
    };
    let mut interior = original[n..].to_vec();
    for redistribute in [false, true] {
        if redistribute {
            // At a reentrant corner the mean can point outside one incident edge.
            // Aim down the inward bisector and redistribute the cap interior on the surface.
            use crate::vector::{add, cross, mathutils_length, mathutils_normalized, scale};
            for (i, direction) in directions[..n].iter_mut().enumerate() {
                let a = original[i];
                let before = mathutils_normalized(sub(a, original[(i + n - 1) % n]));
                let after = mathutils_normalized(sub(original[(i + 1) % n], a));
                let normal = source.guide.nearest_normal(a, budget)?;
                let offset = sub(*direction, a);
                if [before, after]
                    .iter()
                    .any(|&edge| dot(cross(normal, edge), offset) <= 0.)
                {
                    let inward = mathutils_normalized(cross(normal, add(before, after)));
                    *direction = add(a, scale(inward, mathutils_length(offset)));
                }
            }
            interior.clear();
            for (&a, &b) in original[n..].iter().zip(&directions[n..]) {
                interior.push(source.guide.nearest(mix(a, b, 0.35), budget)?.0);
            }
        }
        for width in [0.8, 0.5, 0.25, 0.125] {
            for &projection in projections {
                let mut points = original[..n].to_vec();
                for layer in 1..=layers {
                    for (&a, &b) in original[..n].iter().zip(&directions) {
                        budget.check()?;
                        let p = mix(a, b, width * layer as f64 / layers as f64);
                        points.push(if projection == 0. {
                            p
                        } else {
                            mix(p, source.guide.nearest(p, budget)?.0, projection)
                        });
                    }
                }
                points.extend_from_slice(&interior);
                match verified(
                    n,
                    points,
                    cells.clone(),
                    Vec::new(),
                    masks,
                    axes,
                    relax,
                    &[],
                    source.area,
                    &source,
                    budget,
                ) {
                    Ok((layout, _))
                        if exterior.clear(&layout.input.1, &layout.input.2, budget)? =>
                    {
                        let gap = layout_gap(&layout, &source, budget)?;
                        if gap
                            <= budget.surface_tolerance
                                * (source.area / layout.input.2.len() as f64).sqrt()
                        {
                            return Ok(Some(layout));
                        }
                        if best.as_ref().is_none_or(|(old, _)| gap < *old) {
                            best = Some((gap, layout));
                        }
                    }
                    Ok(_) | Err(Error::Solve(..)) => (),
                    Err(Error::Timeout) if best.is_some() => {
                        return Ok(best.map(|(_, layout)| layout));
                    }
                    Err(error) => return Err(error),
                }
            }
        }
    }
    Ok(best.map(|(_, layout)| layout))
}
pub(super) fn transverse_inset(
    disk: &DiskInput,
    grid: bool,
    loops: Option<usize>,
    masks: &[u8],
    axes: &[usize],
    relax: bool,
    budget: &Budget,
) -> Result<Option<(Expanded, usize)>, Error> {
    let n = disk.ring.len();
    if !disk.complete_rim
        || n < 4
        || !n.is_multiple_of(2)
        || disk.faces.is_empty()
        || disk.vertices.len() + disk.faces.len() != disk.edges.len() + 1
    {
        return Ok(None);
    }
    let rim: Vec<_> = disk.ring.iter().map(|&v| disk.source.point(v)).collect();
    let radius = perimeter(&rim) / std::f64::consts::TAU;
    let normal = crate::vector::mathutils_normalized(
        (0..n)
            .map(|i| cross(sub(rim[i], disk.center), sub(rim[(i + 1) % n], disk.center)))
            .fold([0.; 3], crate::vector::add),
    );
    let depth = disk
        .vertices
        .iter()
        .map(|&v| f64::from(dot(sub(disk.source.point(v), disk.center), normal)).abs())
        .fold(0., f64::max);
    let shallow = depth <= radius
        && single_sheet(&disk.source, disk.ring.clone(), disk.faces.clone(), budget)?;
    if shallow && (masks.is_empty() || depth <= crate::reflection::MIRROR_DISTANCE) {
        return Ok(None);
    }
    let mut incumbent = None;
    let surface = RowSource::shared(disk, budget)?;
    if !masks.is_empty() {
        // Preserve a complete concentric wall when its ordinary 3D inset already
        // follows the source. Reserve time for whole-disk contours on a missed fold.
        let probe = budget.fraction(0.2);
        match inset::build(disk, grid, loops, masks, axes, relax, true, &probe) {
            Ok(result) => match covers(&result.0, &surface, surface.area, budget) {
                Ok(true) => return Ok(Some(result)),
                Ok(false) => incumbent = Some(result),
                Err(e) => return Err(e),
            },
            Err(Error::Solve(..) | Error::Timeout) => (),
            Err(e) => return Err(e),
        }
    }
    let candidate = transverse::build(
        disk,
        0,
        masks,
        axes,
        None,
        1,
        relax,
        Some((grid, loops)),
        shallow,
        budget,
    );
    match candidate {
        Ok(Some((layout, _, rows))) => {
            if let Some(previous) = incumbent {
                let compare = || {
                    Ok(layout_gap(&layout, &surface, budget)?
                        < layout_gap(&previous.0, &surface, budget)?)
                };
                match compare() {
                    Ok(false) | Err(Error::Timeout | Error::Solve(..)) => {
                        return Ok(Some(previous));
                    }
                    Ok(true) => (),
                    Err(e) => return Err(e),
                }
            }
            Ok(Some((layout, rows)))
        }
        Ok(None) | Err(Error::Solve(..)) => Ok(incumbent),
        Err(Error::Timeout) if incumbent.is_some() => Ok(incumbent),
        Err(e) => Err(e),
    }
}
/// An odd rim with Allow Tris: one rim vertex becomes the tip of the single triangle and
/// the grid inset fills the even rim that remains. Sharper corners are tried first. On a
/// three-edge rim the rest is one edge, so the triangle is the whole fill.
pub(super) fn odd_inset(
    disk: &DiskInput,
    loops: Option<usize>,
    masks: &[u8],
    axes: &[usize],
    relax: bool,
    budget: &Budget,
    wanted: Option<f64>,
) -> Result<(Expanded, usize, bool), Error> {
    let n = disk.ring.len();
    let border: Vec<_> = disk.ring.iter().map(|&v| disk.source.point(v)).collect();
    let turn = |i: usize| {
        let a = crate::vector::mathutils_normalized(sub(border[i], border[(i + n - 1) % n]));
        let b = crate::vector::mathutils_normalized(sub(border[(i + 1) % n], border[i]));
        1. - dot(a, b)
    };
    let mut order: Vec<_> = (0..n).collect();
    order.sort_by(|&a, &b| turn(b).total_cmp(&turn(a)).then(a.cmp(&b)));
    let source = RowSource::shared(disk, budget)?;
    let run = |k: usize,
               rectangular: Option<(usize, usize)>,
               budget: &Budget|
     -> Result<(Expanded, usize), Error> {
        budget.check()?;
        let triangle = vec![(k + n - 1) % n, k, (k + 1) % n];
        if !crate::face_checks::valid_indexed(&border, &triangle) {
            return Err(Error::Solve("A border triangle has zero area.", 0));
        }
        let place = |v: usize| if v < k { v } else { v + 1 };
        let mut points = border.clone();
        let mut faces: Vec<Vec<usize>> = Vec::new();
        let mut count = 0;
        let mut parent = None;
        if n > 3 {
            let inner;
            let fit = |layers, target| {
                inset::build_without(disk, layers, (masks, axes), relax, budget, k, target)
            };
            let result = if let Some((corner, width)) = rectangular {
                let mut core = border.clone();
                core.remove(k);
                let core_len = core.len();
                let row = (0..core_len)
                    .map(|i| (corner + i) % core_len)
                    .collect::<Vec<_>>();
                let mut cells = Vec::new();
                cap(&row, width, &mut core, &mut cells, None, |_, _| {
                    budget.check()
                })?;
                for p in &mut core[core_len..] {
                    *p = source.guide.nearest(*p, budget)?.0;
                }
                Ok((Expanded::mapped(core_len, core, cells), 0))
            } else if let Some(target) = wanted {
                let core = (target - 1.).max(1.);
                fit_inset_density(n - 1, core, |layers| {
                    fit(Some(layers), Some(core)).map(|v| v.0)
                })
                .map(|layout| (layout, 0))
            } else {
                fit(loops, None)
            };
            (inner, count) = result?;
            parent = inner.candidate.clone();
            points.extend_from_slice(&inner.input.1[n - 1..]);
            faces.extend(
                inner
                    .input
                    .2
                    .iter()
                    .map(|f| f.iter().map(|&v| place(v)).collect()),
            );
        }
        faces.push(triangle);
        let (mut layout, _) = verified(
            n,
            points,
            faces,
            Vec::new(),
            masks,
            axes,
            false,
            &[],
            source.area,
            &source,
            budget,
        )?;
        if !crate::region_context::untangle::layout_clear(
            &disk.source,
            &disk.ring,
            &disk.faces,
            &layout.input.1,
            &layout.input.2,
            budget,
        )? {
            return Err(Error::Solve(
                "The replacement would cross an unselected face.",
                0,
            ));
        }
        layout.candidate = parent;
        Ok((layout, count))
    };
    let outside = if wanted.is_none() {
        let faces: Vec<_> = disk.faces.iter().copied().collect();
        Some(crate::flow::OutsideContext::new(
            crate::material_source::outside(&disk.source, &disk.ring, &faces, budget)?,
        ))
    } else {
        None
    };
    /// A checked layout with its exits and cost, absent when a deadline ended the ranking.
    type Placed = (Expanded, usize, Option<(usize, f64)>);
    let place = |k, rectangular, budget: &Budget| -> Result<Placed, Error> {
        let (layout, count) = run(k, rectangular, budget)?;
        let Some(outside) = &outside else {
            let miss = (layout.input.2.len() as f64 - wanted.unwrap()).abs();
            let score = crate::candidate_audit::Score::new(
                budget,
                wanted,
                vec![("count_error", miss)],
                [miss],
            );
            return Ok((
                layout.assessed(budget, "odd inset count", score, &[]),
                count,
                None,
            ));
        };
        let rank = crate::flow::rank_polygon_input(&layout.input, &layout.input, outside, &|| {
            budget.check()
        });
        match rank {
            Ok((flow, _)) => {
                let gap = match layout_gap(&layout, &source, budget) {
                    Ok(gap) => gap,
                    Err(Error::Timeout) => return Ok((layout, count, None)),
                    Err(error) => return Err(error),
                };
                let score = crate::candidate_audit::Score::physical(
                    budget,
                    wanted,
                    &flow,
                    gap / (source.area / disk.faces.len() as f64).sqrt(),
                    1.5 * crate::flow::interior_turn(&layout.input),
                    vec![],
                );
                let layout = layout.assessed(budget, "inset placement", score, &[]);
                let cost = layout.key()[0];
                Ok((layout, count, Some((flow.exits, cost))))
            }
            Err(Error::Timeout) => Ok((layout, count, None)),
            Err(error) => Err(error),
        }
    };
    let miss = |layout: &Expanded| wanted.map(|n| (layout.input.2.len() as f64 - n).abs());
    // A requested count is met by the first placement that reaches it. Otherwise the
    // placements are ranked, and the operator's refinement policy says how long the
    // ones after a valid placement keep running.
    let (window, first) = (
        crate::budget::alternative_window(),
        crate::budget::current_refinement().1,
    );
    let settles = |result: &Result<Placed, Error>| match result {
        Ok((layout, ..)) => match miss(layout) {
            Some(miss) if miss <= 0.5 => Some(0.),
            _ => window,
        },
        Err(Error::Solve(..) | Error::Timeout) => None,
        Err(_) => Some(0.),
    };
    let rectangular = loops.unwrap_or(0) == 0 && masks.is_empty() && n > 3;
    let trials: Vec<_> = order
        .iter()
        .map(|&k| (k, false))
        .chain(order.iter().filter(|_| rectangular).map(|&k| (k, true)))
        .collect();
    // Every tip is fitted together; a tip's rectangular cores are fitted together too.
    let results = crate::budget::in_order_pool(
        budget,
        trials,
        |(k, rectangular), budget| {
            if !rectangular {
                return vec![place(k, None, budget)];
            }
            let mut core = border.clone();
            core.remove(k);
            let (_, _, bends) = inset::corners(&core);
            match surface_grid::partitions(&core, &bends, budget) {
                Ok(parts) => crate::budget::in_order_pool(
                    budget,
                    parts.into_iter().take(8).collect(),
                    |(_, c, w), budget| place(k, Some((c, w)), budget),
                    settles,
                ),
                Err(error) => vec![Err(error)],
            }
        },
        |results| results.iter().filter_map(settles).min_by(f64::total_cmp),
    );
    let mut reason = None;
    let mut limited = false;
    let mut best: Option<(f64, Expanded, usize)> = None;
    let mut first_exits = None;
    for result in results.into_iter().flatten() {
        match result {
            Ok((layout, count, rank)) => {
                if let Some(miss) = miss(&layout) {
                    if miss <= 0.5 {
                        return Ok((layout.with_origin("odd-rim surface grid"), count, false));
                    }
                    if best.as_ref().is_none_or(|&(old, ..)| miss < old) {
                        best = Some((miss, layout, count));
                    }
                    continue;
                }
                match rank {
                    Some((exits, cost)) => {
                        // Keep the first valid layout as the reference for clean exits.
                        let reference = *first_exits.get_or_insert(exits);
                        if exits >= reference && best.as_ref().is_none_or(|&(old, ..)| cost < old) {
                            best = Some((cost, layout, count));
                        }
                    }
                    None => {
                        limited = true;
                        if best.is_none() {
                            best = Some((f64::INFINITY, layout, count));
                        }
                    }
                }
                // The placements after the first valid one were stopped on purpose.
                if first {
                    break;
                }
            }
            Err(Error::Timeout) => limited = true,
            Err(why @ Error::Solve(..)) => {
                reason.get_or_insert(why);
            }
            Err(error) => return Err(error),
        }
    }
    if best.is_none()
        && loops.is_none()
        && masks.is_empty()
        && (4..=strip::MAX_RIM).contains(&n)
        && !limited
        && let Some(layout) = strip::build(disk, axes, &source, None, budget)?
    {
        return Ok((layout, 0, false));
    }
    match best {
        Some((_, layout, count)) => {
            Ok((layout.with_origin("odd-rim surface grid"), count, limited))
        }
        None if limited => Err(Error::Timeout),
        None => Err(reason.unwrap_or(Error::Solve(
            "No odd-rim grid passed the checks on the original surface.",
            0,
        ))),
    }
}
use crate::surface_projector::TriangleDistance;
use crate::vector::{distance, dot};
use std::collections::BTreeMap;
use std::sync::{Arc, Mutex};

fn mix(a: Point, b: Point, t: f64) -> Point {
    std::array::from_fn(|k| (f64::from(a[k]) * (1. - t) + f64::from(b[k]) * t) as f32)
}

fn length(a: Point, b: Point) -> f64 {
    distance(a.map(f64::from), b.map(f64::from))
}

fn area(triangles: &[[Point; 3]]) -> f64 {
    use crate::vector::{cross, mathutils_length};
    triangles
        .iter()
        .map(|&[a, b, c]| 0.5 * mathutils_length(cross(sub(b, a), sub(c, a))))
        .sum()
}

fn perimeter(row: &[Point]) -> f64 {
    row.iter()
        .zip(row.iter().cycle().skip(1))
        .map(|(&a, &b)| length(a, b))
        .sum()
}

/// Transfinite grid inside an even contour. Its corners and all edge samples are shared.
pub(super) fn cap(
    row: &[usize],
    w: usize,
    points: &mut Vec<Point>,
    faces: &mut Vec<Vec<usize>>,
    along_rows: Option<bool>,
    mut check: impl FnMut(&mut [Point], &mut Vec<usize>) -> Result<(), Error>,
) -> Result<Vec<usize>, Error> {
    let n = row.len();
    let h = n / 2 - w;
    let mut grid = vec![0; (w + 1) * (h + 1)];
    for y in 0..=h {
        for x in 0..=w {
            let i = y * (w + 1) + x;
            grid[i] = if y == 0 {
                row[x]
            } else if x == w {
                row[w + y]
            } else if y == h {
                row[2 * w + h - x]
            } else if x == 0 {
                row[n - y]
            } else {
                let sides = [row[x], row[2 * w + h - x], row[n - y], row[w + y]].map(|v| points[v]);
                let u = x as f64 / w as f64;
                let t = y as f64 / h as f64;
                let p = match along_rows {
                    Some(true) => mix(sides[2], sides[3], u),
                    Some(false) => mix(sides[0], sides[1], t),
                    None => {
                        let corners = [row[0], row[w], row[n - h], row[w + h]].map(|v| points[v]);
                        crate::vector::coons(sides, corners, u, t)
                    }
                };
                points.push(p);
                points.len() - 1
            };
            if x > 0 && y > 0 {
                let mut face = vec![grid[i - w - 2], grid[i - w - 1], grid[i], grid[i - 1]];
                check(points, &mut face)?;
                faces.push(face);
            }
        }
    }
    Ok(grid)
}

#[allow(clippy::too_many_arguments)]
pub(super) fn build(
    disk: &DiskInput,
    slots: &[i32],
    masks: &[u8],
    axes: &[usize],
    factor: Option<f64>,
    spacing: usize,
    relax: bool,
    budget: &Budget,
) -> Result<Option<(Expanded, Vec<i32>)>, Error> {
    let initial = build_candidate(
        disk, slots, masks, axes, factor, spacing, relax, true, budget,
    )
    .map_err(|error| crate::face_checks::summarize(error, crate::face_checks::ROWS_FACE_FAILURE))?;
    let Some((layout, _)) = &initial else {
        return Ok(None);
    };
    let source = RowSource::shared(disk, budget)?;
    let mut best_gap = match layout_gap(layout, &source, budget) {
        Ok(gap) => gap,
        Err(Error::Timeout) => return Ok(initial),
        Err(e) => return Err(e),
    };
    let width = (source.area / layout.input.2.len() as f64).sqrt();
    let mut low = budget.surface_tolerance;
    let mut high = best_gap / width;
    let mut best = initial;
    if high > low * 0.5
        && factor.is_some()
        && !relax
        && !budget.project_rows
        && slots.iter().all(|s| Some(s) == slots.first())
        && matches!(
            single_sheet(&disk.source, disk.ring.clone(), disk.faces.clone(), budget),
            Ok(false)
        )
    {
        let mut probe = budget.fraction(0.25);
        for target in [0.4, 0.48, 0.2] {
            let Some((layout, labels)) = &best else { break };
            probe.retry_surface(low * target);
            match improve_coverage(disk, layout, labels, masks, axes, &source, best_gap, &probe) {
                Ok(Some((candidate, labels, gap))) => {
                    best = Some((candidate, labels));
                    best_gap = gap;
                    high = gap / width;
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
    if high <= low {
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
            relax,
            None,
            true,
            &probe,
        );
        match candidate {
            Ok(Some((layout, labels, _))) => match layout_gap(&layout, &source, &probe) {
                Ok(gap) if gap < best_gap => {
                    best_gap = gap;
                    best = Some((layout, labels));
                }
                Ok(_) => (),
                Err(Error::Timeout) => return Ok(best),
                Err(e) => return Err(e),
            },
            Ok(None) | Err(Error::Solve(..)) => (),
            Err(Error::Timeout) => return Ok(best),
            Err(e) => return Err(e),
        }
        if best_gap <= low * width {
            return Ok(best);
        }
    }
    probe.prefer_closer_rows = true;
    let mut target = low;
    for _ in 0..6 {
        probe.retry_surface(target);
        match build_candidate(
            disk, slots, masks, axes, factor, spacing, relax, true, &probe,
        ) {
            Ok(Some(candidate)) => {
                let distance = match layout_gap(&candidate.0, &source, &probe) {
                    Ok(d) => d,
                    Err(Error::Timeout) => break,
                    Err(e) => return Err(e),
                };
                if distance < best_gap {
                    best_gap = distance;
                    best = Some(candidate);
                }
                high = target;
            }
            Ok(None) | Err(Error::Solve(..)) => low = target,
            Err(Error::Timeout) => break,
            Err(e) => return Err(e),
        }
        if high - low <= 0.01 * high || best_gap <= budget.surface_tolerance * width {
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
                let Some(rim) = crate::band_build::quad_pair_rim(&faces[i], &faces[j], k) else {
                    continue;
                };
                for t in [0.5, 0.35, 0.65, 0.2, 0.8] {
                    let center = mix(points[rim[0]], points[rim[3]], t);
                    let nearest = source.guide.nearest(center, budget)?.0;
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
                                    best = Some((j, p, cells, reversed));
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
        if let Some((j, p, [a, b, c], remaining)) = best {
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

pub(super) fn fit_material_coverage(
    disk: &DiskInput,
    layout: &Expanded,
    labels: &[i32],
    masks: &[u8],
    axes: &[usize],
    inset_fixed: bool,
    budget: &Budget,
) -> Result<Option<(Expanded, Vec<i32>)>, Error> {
    let (n, points, faces) = layout.input.as_ref();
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
                let gap = surface.gap(sample, budget)?;
                if gap > limit {
                    let (_, tri, pinned_gap) = pinned.nearest(sample, budget)?;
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
    if std::env::var_os("TOPOPATCH_TRACE_FILL_WORKFLOW").is_some() {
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
                    .0,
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
    if !transverse::fit_coverage(&mut fit, &cells, pinned, &source, true, budget)? {
        if marked.is_empty() && !split {
            return Ok(None);
        }
        for (point, &original) in fit.iter_mut().zip(&order) {
            *point = points[original];
        }
    }
    let mut fitted: Vec<_> = indices.iter().map(|&i| fit[i]).collect();
    let bad = source.reversals(*n, &fitted, &polygons, budget)?;
    if !bad.is_empty() {
        source.redistribute(&mut fitted, &polygons, &bad, &fixed, budget)?;
    }
    let (layout, labels) = verified(
        *n,
        fitted,
        polygons,
        slots,
        masks,
        axes,
        false,
        &[],
        source.area,
        &source,
        budget,
    )?;
    Ok(points
        .iter()
        .zip(&layout.input.1)
        .zip(fixed)
        .all(|((a, b), fixed)| !fixed || a == b)
        .then_some((layout, labels)))
}

pub(super) fn balance_area(
    disk: &DiskInput,
    layout: &Expanded,
    masks: &[u8],
    axes: &[usize],
    passes: usize,
    budget: &Budget,
) -> Result<Option<Expanded>, Error> {
    use crate::physical_relax::normal;
    use crate::vector::{cross, dot};

    let (rim, points, faces) = layout.input.as_ref();
    if points.len() <= *rim || faces.iter().any(|face| face.len() != 4) {
        return Ok(None);
    }
    let tolerance = crate::reflection::MIRROR_DISTANCE;
    let Some(maps) = layout.reflection_maps(masks, tolerance, budget)? else {
        return Ok(None);
    };
    let mut fixed = vec![false; points.len()];
    fixed[..*rim].fill(true);
    for map in maps.iter() {
        for v in 0..fixed.len() {
            fixed[v] |= fixed[map[v]];
        }
    }
    let source = RowSource::shared(disk, budget)?;
    let normals: Vec<_> = faces.iter().map(|face| normal(points, face)).collect();
    let mut degree = vec![0usize; points.len()];
    for face in faces {
        for &v in face {
            degree[v] += 1;
        }
    }
    // Whole-face area can hide a collapsing corner. Distribute area over
    // the four signed corner parallelograms, whose mean is the quad area.
    let sides = |points: &[Point], face: &[usize], i: usize| {
        let edge = |j: usize| {
            crate::vector::sub(
                points[face[j]].map(f64::from),
                points[face[i]].map(f64::from),
            )
        };
        (edge((i + 1) % 4), edge((i + 3) % 4))
    };
    let measure = |points: &[Point]| {
        let normals: Vec<_> = faces.iter().map(|face| normal(points, face)).collect();
        let mean =
            normals.iter().map(|&n| dot(n, n).sqrt()).sum::<f64>() * 0.5 / faces.len() as f64;
        let areas: Vec<[f64; 4]> = faces
            .iter()
            .zip(&normals)
            .map(|(face, &n)| {
                let scale = dot(n, n).sqrt() * mean;
                std::array::from_fn(|i| {
                    let (a, b) = sides(points, face, i);
                    dot(cross(a, b), n) / scale
                })
            })
            .collect();
        let cost = areas
            .iter()
            .flatten()
            .map(|&a| a * a.max(0.01).ln())
            .sum::<f64>()
            / (4 * faces.len()) as f64;
        (normals, areas, cost)
    };
    let mut fitted = points.clone();
    let mut velocity = vec![[0.; 3]; points.len()];
    for _ in 0..passes {
        budget.check()?;
        let (now, areas, cost) = measure(&fitted);
        let mut moves = vec![[0.; 3]; points.len()];
        for ((face, &n), areas) in faces.iter().zip(&now).zip(&areas) {
            let mut forward = [[0.; 3]; 4];
            let mut backward = [[0.; 3]; 4];
            for i in 0..4 {
                let (a, b) = sides(&fitted, face, i);
                let weight = areas[i].max(0.01).ln() * 0.5 / dot(n, n).sqrt();
                forward[i] = cross(b, n).map(|x| x * weight);
                backward[i] = cross(n, a).map(|x| x * weight);
            }
            for (i, &v) in face.iter().enumerate() {
                for (k, delta) in moves[v].iter_mut().enumerate() {
                    *delta += forward[(i + 3) % 4][k] + backward[(i + 1) % 4][k]
                        - forward[i][k]
                        - backward[i][k];
                }
            }
        }
        // Carry the previous projected displacement only while it descends.
        let direction = |v: usize| {
            std::array::from_fn(|k| {
                moves[v][k] / degree[v].max(1) as f64 - 0.92 * velocity[v][k] / 0.3
            })
        };
        let momentum = moves
            .iter()
            .enumerate()
            .map(|(v, &m)| dot(direction(v), m))
            .sum::<f64>()
            > 0.;
        let mut accepted = None;
        for step in [0.3, 0.15, 0.075, 0.03, 0.015] {
            let mut trial = fitted.clone();
            let project = |(v, p): (usize, &mut Point)| -> Result<(), Error> {
                if fixed[v] {
                    return Ok(());
                }
                let delta = if momentum {
                    direction(v)
                } else {
                    moves[v].map(|x| x / degree[v].max(1) as f64)
                };
                let target =
                    std::array::from_fn(|axis| (f64::from(p[axis]) - step * delta[axis]) as f32);
                *p = source.guide.nearest(target, budget)?.0;
                Ok(())
            };
            if trial.len() >= 512 {
                trial
                    .par_iter_mut()
                    .enumerate()
                    .with_min_len(128)
                    .try_for_each(project)?;
            } else {
                trial.iter_mut().enumerate().try_for_each(project)?;
            }
            if !masks.is_empty() {
                crate::reflection::fit_partners(&mut trial, *rim, masks, &maps);
                for (v, p) in trial.iter_mut().enumerate().filter(|(v, _)| fixed[*v]) {
                    *p = points[v];
                }
            }
            let (next, _, loss) = measure(&trial);
            if loss < cost
                && normals.iter().zip(next).all(|(&a, b)| dot(a, b) > 0.)
                && if faces.len() >= 512 {
                    faces
                        .par_iter()
                        .with_min_len(128)
                        .all(|f| crate::face_checks::valid_indexed(&trial, f))
                } else {
                    faces
                        .iter()
                        .all(|f| crate::face_checks::valid_indexed(&trial, f))
                }
            {
                accepted = Some(trial);
                break;
            }
        }
        let Some(next) = accepted else { break };
        for ((v, a), b) in velocity.iter_mut().zip(&next).zip(&fitted) {
            *v = crate::vector::sub(a.map(f64::from), b.map(f64::from));
        }
        fitted = next;
    }
    if &fitted == points {
        return Ok(None);
    }
    let (fitted, _) = verified(
        *rim,
        fitted,
        faces.clone(),
        Vec::new(),
        masks,
        axes,
        false,
        &[],
        source.area,
        &source,
        budget,
    )?;
    Ok(Some(fitted.with_origins_from(layout)))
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
) -> Result<Option<(Expanded, Vec<i32>, f64)>, Error> {
    let (n, start, faces) = layout.input.as_ref();
    let mut fit = start.clone();
    if !transverse::fit_coverage(&mut fit, faces, *n, source, true, budget)? {
        return Ok(None);
    }
    let trace = std::env::var_os("TOPOPATCH_TRACE_FILL_WORKFLOW").is_some();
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
            false,
            &[],
            source.area,
            source,
            budget,
        );
        match candidate {
            Ok((candidate, labels)) => {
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
                        &candidate.input.1,
                        &candidate.input.2,
                        budget,
                    )?
                {
                    return Ok(Some((candidate, labels, better)));
                }
            }
            Err(error @ Error::Solve(..)) => {
                if trace {
                    eprintln!("coverage correction fraction={weight} {error:?}");
                }
            }
            Err(error) => return Err(error),
        }
    }
    Ok(None)
}

#[allow(clippy::too_many_arguments)]
fn build_candidate(
    disk: &DiskInput,
    slots: &[i32],
    masks: &[u8],
    axes: &[usize],
    factor: Option<f64>,
    spacing: usize,
    relax: bool,
    try_neighbors: bool,
    budget: &Budget,
) -> Result<Option<(Expanded, Vec<i32>)>, Error> {
    // Coarsening rates the generated seed's edge flow before moving its vertices.
    let relax_seed = relax && (factor.is_some() || spacing <= 1);
    let result = match build_rows(
        disk, slots, masks, axes, factor, spacing, relax_seed, budget,
    ) {
        Err(original @ Error::Solve(..))
            if factor.is_some_and(|f| f > 1.)
                && !slots.iter().any(|slot| Some(slot) != slots.first()) =>
        {
            let target = disk.faces.len() as f64 * factor.unwrap();
            let source = RowSource::shared(disk, budget)?;
            for seed_factor in [0.98, 0.9, 0.8] {
                let seed = match build_rows(
                    disk,
                    slots,
                    masks,
                    axes,
                    Some(seed_factor),
                    spacing,
                    false,
                    budget,
                ) {
                    Ok(Some((seed, _))) => seed,
                    Ok(None) | Err(Error::Solve(..)) => continue,
                    Err(error) => return Err(error),
                };
                for count in [target, target * 1.2] {
                    if let Some(layout) =
                        refine_generated_rows(&seed, &source, masks, axes, relax, count, budget)?
                        && layout.input.2.len() > disk.faces.len()
                        && crate::region_context::untangle::layout_clear(
                            &disk.source,
                            &disk.ring,
                            &disk.faces,
                            &layout.input.1,
                            &layout.input.2,
                            budget,
                        )?
                    {
                        let labels =
                            vec![slots.first().copied().unwrap_or(0); layout.input.2.len()];
                        return Ok(Some((layout, labels)));
                    }
                }
            }
            return Err(original);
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
    let first = crate::budget::current_refinement().1;
    let overshoots = |count: usize, factor: f64| {
        try_neighbors
            && !first
            && factor < 1.
            && count as f64 > 1.5 * disk.faces.len() as f64 * factor
    };
    if let (Some((seed, _)), Some(factor)) = (&result, factor)
        && ((seed.input.2.len() as f64) < enough_faces(disk.faces.len() as f64 * factor)
            || (factor > 1. && seed.input.2.len() <= disk.faces.len())
            || overshoots(seed.input.2.len(), factor))
        && !slots.iter().any(|slot| Some(slot) != slots.first())
    {
        let source = RowSource::shared(disk, budget)?;
        let target = disk.faces.len() as f64 * factor;
        let mut layout = seed.clone();
        let overshoot = overshoots(seed.input.2.len(), factor);
        // A layout far from the requested count may be the result of the
        // nominal rows folding. Compare nearby targets before refining it.
        if try_neighbors && (overshoot || (layout.input.2.len() as f64) < target * 0.5) {
            let baseline = match layout_gap(&layout, &source, budget) {
                Ok(gap) => gap,
                Err(Error::Timeout) => return Ok(result),
                Err(error) => return Err(error),
            };
            let mut gap = baseline;
            let fractions = if overshoot {
                &[0.9, 0.8, 1.15, 1.25, 1.4, 1.6, 1.75, 2.][..]
            } else {
                &[0.9, 0.8, 0.7, 0.6, 0.5, 1.15, 1.4, 1.75, 2.][..]
            };
            let fit = |fraction: f64, stop: &Budget| {
                let nearby = Some((target * fraction).round().max(1.) / disk.faces.len() as f64);
                if factor < 1. && !budget.project_rows {
                    return build_candidate(
                        disk, slots, masks, axes, nearby, spacing, relax, false, stop,
                    );
                }
                build_rows(
                    disk,
                    slots,
                    masks,
                    axes,
                    Some(factor * fraction),
                    spacing,
                    relax_seed,
                    stop,
                )
            };
            let alternatives = if factor < 1. && !budget.project_rows {
                let stop = budget.nested_stop();
                let probe = budget.fraction(0.55).with_stop(&stop);
                fractions
                    .par_iter()
                    .map(|&fraction| {
                        crate::budget::with_search_stop(stop.clone(), || {
                            crate::budget::with_surface_fit(probe.surface_fit(), || {
                                fit(fraction, &probe)
                            })
                        })
                    })
                    .collect::<Vec<_>>()
            } else {
                Vec::new()
            };
            let serial = alternatives.is_empty();
            let trials = alternatives.into_iter().chain(
                fractions
                    .iter()
                    .filter(|_| serial)
                    .map(|&fraction| fit(fraction, budget)),
            );
            for trial in trials {
                match trial {
                    Ok(Some((candidate, _)))
                        if (candidate.input.2.len() as f64 - target).abs()
                            < (layout.input.2.len() as f64 - target).abs() =>
                    {
                        match layout_gap(&candidate, &source, budget) {
                            Ok(distance)
                                if distance <= gap + 1e-6 * baseline
                                    || overshoot
                                        && distance
                                            <= budget.surface_tolerance
                                                * (source.area
                                                    / candidate.input.2.len() as f64)
                                                    .sqrt() =>
                            {
                                gap = distance;
                                layout = candidate;
                            }
                            Ok(_) => (),
                            Err(Error::Timeout) => break,
                            Err(error) => return Err(error),
                        }
                    }
                    Ok(_) | Err(Error::Solve(..) | Error::Timeout) => (),
                    Err(error) => return Err(error),
                }
                if layout.input.2.len() as f64 >= enough_faces(target)
                    && (!overshoot || layout.input.2.len() as f64 <= 1.25 * target)
                {
                    break;
                }
            }
        }
        for _ in 0..4 {
            if layout.input.2.len() as f64 >= enough_faces(target)
                && !(factor > 1. && layout.input.2.len() <= disk.faces.len())
            {
                break;
            }
            match refine_generated_rows(&layout, &source, masks, axes, relax, target, budget) {
                Ok(Some(fitted)) if fitted.input.2.len() > layout.input.2.len() => layout = fitted,
                Ok(_) | Err(Error::Solve(..) | Error::Timeout) => break,
                Err(error) => return Err(error),
            }
        }
        if layout.input.2.len() != seed.input.2.len() {
            match crate::region_context::untangle::layout_clear(
                &disk.source,
                &disk.ring,
                &disk.faces,
                &layout.input.1,
                &layout.input.2,
                budget,
            ) {
                Ok(true) => {
                    let labels = vec![slots.first().copied().unwrap_or(0); layout.input.2.len()];
                    return Ok(Some((layout, labels)));
                }
                Ok(false) | Err(Error::Timeout) => (),
                Err(error) => return Err(error),
            }
        }
    }
    let adaptive = factor.is_none();
    let reduction = factor.or_else(|| (spacing > 1).then(|| 1. / (spacing as f64).powi(2)));
    if let (Some((layout, _)), Some(factor)) = (&result, reduction)
        && factor < 1.
        && !slots.iter().any(|s| Some(s) != slots.first())
    {
        let target = disk.faces.len() as f64 * factor;
        let (n, points, faces) = layout.input.as_ref();
        if faces.len() as f64 > target + 0.5 {
            let quads = faces
                .iter()
                .map(|f| f.as_slice().try_into().ok().map(Some))
                .collect::<Option<Vec<_>>>();
            if let Some(quads) = quads {
                let prepare = || -> Result<_, Error> {
                    let source = RowSource::shared(disk, budget)?;
                    let members: Vec<_> = disk.faces.iter().copied().collect();
                    let outside = crate::material_source::outside(
                        &disk.source,
                        &disk.ring,
                        &members,
                        budget,
                    )?;
                    let seed_gap = layout_gap(layout, &source, budget)?;
                    Ok((source, crate::flow::OutsideContext::new(outside), seed_gap))
                };
                let (source, outside, seed_gap) = match prepare() {
                    Ok(prepared) => prepared,
                    Err(Error::Timeout) => return Ok(result),
                    Err(error) => return Err(error),
                };
                let reference_area = source.area / target;
                let rank = |fill: Expanded, stage| -> Result<Expanded, Error> {
                    let area = surface_grid::density_error(&fill, reference_area);
                    let (flow, _) = crate::flow::rank_polygon_input(
                        &fill.input,
                        &fill.input,
                        &outside,
                        &|| budget.check(),
                    )?;
                    let seed = stage == "reduction seed";
                    let gap = if seed {
                        seed_gap
                    } else {
                        layout_gap(&fill, &source, budget)?
                    };
                    let width = (source.area / fill.input.2.len() as f64).sqrt();
                    let blocked = gap > budget.surface_tolerance * width && gap > seed_gap;
                    let rank = crate::fill_score::Rank::measured(
                        f64::from(blocked),
                        Some(target),
                        fill.input.2.len(),
                        flow.cost(Default::default()),
                        gap / (source.area / disk.faces.len() as f64).sqrt(),
                        budget,
                    )
                    .adjusted(area);
                    let score = crate::candidate_audit::Score::ranked(rank)
                        .flow(&flow)
                        .term("raw_gap", gap)
                        .term("width", width)
                        .term("area_error", area);
                    // Material joins can only compare layouts that survived domain ranking.
                    let score = if let Some([lo, hi]) = budget.row_interval {
                        let ratio = fill.input.2.len() as f64 / disk.faces.len() as f64;
                        let distance = (lo - ratio).max(ratio - hi).max(0.);
                        score
                            .term("lower", lo)
                            .term("upper", hi)
                            .term("ratio", ratio)
                            .ordered([rank.excess, distance, rank.cost])
                    } else {
                        score
                    };
                    Ok(fill.assessed(budget, stage, score, &[]))
                };
                let seed = match rank(layout.clone(), "reduction seed") {
                    Ok(seed) => seed,
                    Err(Error::Timeout) => return Ok(result),
                    Err(error) => return Err(error),
                };
                let mut best = seed.clone();
                let midway = 0.5 * (target + faces.len() as f64);
                // An unrestricted numeric target can trade a partial reduction for better flow.
                let trials = if !adaptive
                    && midway - target >= 1.
                    && (budget.row_interval.is_none()
                        || relax && faces.len() as f64 <= 1.1 * target)
                {
                    &[target, midway][..]
                } else {
                    std::slice::from_ref(&target)
                };
                for &wanted in trials {
                    let reduced = match coarsen_rows(
                        *n,
                        points.clone(),
                        quads.clone(),
                        &source,
                        slots,
                        masks,
                        axes,
                        relax,
                        wanted,
                        true,
                        budget,
                    ) {
                        Ok(Some(reduced)) => reduced,
                        Ok(None) => continue,
                        Err(Error::Timeout) => break,
                        Err(e) => return Err(e),
                    };
                    let candidate = match rank(reduced.0.with_origins_from(&seed), "row reduction")
                    {
                        Ok(candidate) => candidate,
                        Err(Error::Timeout) => break,
                        Err(e) => return Err(e),
                    };
                    let candidate = if budget.grid_interval.is_some() {
                        let balanced = balance_area(disk, &candidate, masks, axes, 40, budget)
                            .and_then(|fit| {
                                fit.map(|fit| rank(fit, "balanced reduction")).transpose()
                            });
                        match balanced {
                            Ok(Some(other)) if other.key() < candidate.key() => other,
                            Ok(_) | Err(Error::Solve(..)) => candidate,
                            Err(Error::Timeout) => break,
                            Err(e) => return Err(e),
                        }
                    } else {
                        candidate
                    };
                    if candidate.key() >= best.key() {
                        continue;
                    }
                    match crate::region_context::untangle::layout_clear(
                        &disk.source,
                        &disk.ring,
                        &disk.faces,
                        &candidate.input.1,
                        &candidate.input.2,
                        budget,
                    ) {
                        Ok(true) => best = candidate,
                        Ok(false) => (),
                        Err(Error::Timeout) => break,
                        Err(err) => return Err(err),
                    }
                }
                if best.input.2.len() != faces.len() || !relax || relax_seed {
                    let labels = vec![slots.first().copied().unwrap_or(0); best.input.2.len()];
                    return Ok(Some((best, labels)));
                }
            }
        }
    }
    if relax && !relax_seed && result.is_some() {
        match build_rows(disk, slots, masks, axes, factor, spacing, true, budget) {
            Ok(Some(relaxed)) => return Ok(Some(relaxed)),
            Ok(None) | Err(Error::Solve(..) | Error::Timeout) => (),
            Err(error) => return Err(error),
        }
    }
    Ok(result)
}

#[allow(clippy::too_many_arguments)]
fn build_rows(
    disk: &DiskInput,
    slots: &[i32],
    masks: &[u8],
    axes: &[usize],
    factor: Option<f64>,
    spacing: usize,
    relax: bool,
    budget: &Budget,
) -> Result<Option<(Expanded, Vec<i32>)>, Error> {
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
        return bridge::material_sections(disk, slots, masks, axes, factor, spacing, relax, budget);
    }
    let ctx = &disk.source;
    let first: Vec<_> = disk.ring.iter().map(|&v| ctx.point(v)).collect();
    let circumference = perimeter(&first);
    let depth = disk
        .vertices
        .iter()
        .map(|&v| f64::from(dot(sub(ctx.point(v), disk.center), disk.normal)).abs())
        .fold(0., f64::max);
    // Shallow, ordinarily sampled disks already have a broad layout search.
    let deep = depth > circumference / std::f64::consts::TAU;
    let exact = |budget: &Budget| -> Result<Option<(Expanded, Vec<i32>)>, Error> {
        let source = RowSource::shared(disk, budget)?;
        let n = first.len();
        let (corner, width, bends) = inset::corners(&first);
        let partitions = surface_grid::partitions(&first, &bends, budget)?;
        let choices = std::iter::once((corner, width))
            .chain(partitions.into_iter().take(8).map(|(_, c, w)| (c, w)));
        let mut tried = BTreeSet::new();
        for (corner, width) in choices {
            if !tried.insert((corner, width)) {
                continue;
            }
            let row = (0..n).map(|i| (corner + i) % n).collect::<Vec<_>>();
            for direction in [None, Some(true), Some(false)] {
                let mut points = first.clone();
                let mut faces = Vec::new();
                cap(&row, width, &mut points, &mut faces, direction, |_, _| {
                    budget.check()
                })?;
                // Unrelaxed, the cap keeps its blended points, and the gap below measures
                // each of them. One point off the source settles the trial before the checks.
                if !relax && off_source(&points[n..], &source, 1e-5, budget)? {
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
                    relax,
                    &[],
                    source.area,
                    &source,
                    budget,
                ) {
                    Ok((layout, labels))
                        if layout_gap(&layout, &source, budget)? < 1e-5
                            && crate::region_context::untangle::layout_clear(
                                ctx,
                                &disk.ring,
                                &disk.faces,
                                &layout.input.1,
                                &layout.input.2,
                                budget,
                            )? =>
                    {
                        return Ok(Some((layout, labels)));
                    }
                    Ok(_) | Err(Error::Solve(..)) => (),
                    Err(error) => return Err(error),
                }
            }
        }
        Ok(None)
    };
    if mixed {
        return bridge::material_sections(disk, slots, masks, axes, factor, spacing, relax, budget);
    }
    let folded = !single_sheet(&disk.source, disk.ring.clone(), disk.faces.clone(), budget)?;
    let n = disk.ring.len();
    let slot = slots.first().copied().unwrap_or(0);
    let wanted = disk.faces.len() as f64 * factor.unwrap_or(1. / (spacing as f64).powi(2));
    // Every generator that applies offers a fill, and the fills compete. The
    // order is the preference First Found keeps and the order ties resolve in.
    let simple = factor.is_none() && spacing == 1 && masks.is_empty();
    let generators: Vec<_> = [
        (
            Generator::Transition,
            simple && depth <= circumference * 1e-6,
        ),
        (Generator::Exact, simple && depth > 1e-5),
        (
            Generator::Sections,
            folded && !budget.project_rows && factor.is_some(),
        ),
        (Generator::Transverse, deep || folded),
        (Generator::Ends, deep),
        (
            Generator::RimFront,
            depth <= circumference * 1e-6 && factor.is_some(),
        ),
        // Bound the search over placements of up to two interior poles.
        (
            Generator::Front,
            masks.is_empty() && factor.is_some() && wanted <= 192. && n <= 96,
        ),
        (Generator::Grid, true),
        (Generator::Radial, true),
        (
            Generator::Inset,
            (n / 4).saturating_mul(n / 2 - n / 4) <= 65536,
        ),
        (
            Generator::Strip,
            masks.is_empty() && folded && n <= strip::MAX_RIM,
        ),
    ]
    .into_iter()
    .filter_map(|(generator, applies)| applies.then_some(generator))
    .collect();
    let source = RowSource::shared(disk, budget)?;
    let members: Vec<_> = disk.faces.iter().copied().collect();
    let outside = crate::flow::OutsideContext::new(crate::material_source::outside(
        &disk.source,
        &disk.ring,
        &members,
        budget,
    )?);
    let generate = |generator, budget: &Budget| -> Result<Option<(Expanded, Vec<i32>)>, Error> {
        match generator {
            Generator::Transition => transition_rows(disk, &first, slots, relax, budget),
            Generator::Exact => exact(budget),
            Generator::Sections => {
                let stop = budget.fraction(0.15);
                match surface_grid::fit_sections(
                    disk, &first, wanted, slot, masks, axes, relax, &stop,
                ) {
                    Err(Error::Timeout) => Ok(None),
                    result => result,
                }
            }
            Generator::Transverse => {
                let Some((layout, labels, _)) = transverse::build(
                    disk, slot, masks, axes, factor, spacing, relax, None, false, budget,
                )?
                else {
                    return Ok(None);
                };
                // A Density fill no further from the requested count than the source.
                let (actual, before) = (layout.input.2.len() as f64, disk.faces.len() as f64);
                let admitted = factor.is_none_or(|f| {
                    let target = before * f;
                    (actual - target).abs() <= (before - target).abs().max(n as f64 * 0.5)
                });
                Ok(admitted.then_some((layout.with_origin("transverse rows"), labels)))
            }
            Generator::Ends => {
                // The end plane supplies height only. Generate every station from the
                // outer rim so tessellating the end cannot prescribe an interior row.
                let height = |p| dot(sub(p, disk.center), disk.normal);
                let tip = disk
                    .vertices
                    .iter()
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
                    let nearest = source.guide.nearest(q, budget)?.0;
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
                    [slot; 2],
                    masks,
                    axes,
                    relax,
                    budget,
                )?
                .map(|(layout, labels)| (layout.with_origin("end sections"), labels)))
            }
            Generator::RimFront => Ok(rim_front_rows(
                disk, &first, masks, axes, slot, relax, budget,
            )?
            .map(|(layout, slots)| (layout.with_origin("rim front"), slots))),
            Generator::Grid => {
                // Adaptive coarseness asks the grid for fewer faces, as Density does.
                let factor =
                    factor.or_else(|| (spacing > 1).then(|| 1. / (spacing as f64).powi(2)));
                Ok(
                    surface_grid::fit(disk, slots, masks, axes, factor, relax, true, None, budget)?
                        .map(|(layout, slots)| (layout.with_origin("surface grid"), slots)),
                )
            }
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
                relax,
                budget,
            )?
            .map(|(layout, slots)| (layout.with_origin("radial sections"), slots))),
            Generator::Front => Ok(front::build(
                disk,
                &outside,
                axes,
                wanted.round_ties_even() as usize,
                &source,
                budget,
            )?
            .map(|layout| {
                let slots = vec![slot; layout.input.2.len()];
                (layout, slots)
            })),
            Generator::Strip => {
                Ok(
                    strip::build(disk, axes, &source, factor.map(|_| wanted), budget)?.map(
                        |layout| {
                            let materials = vec![slot; layout.input.2.len()];
                            (layout, materials)
                        },
                    ),
                )
            }
            Generator::Inset => {
                let layout = inset_density_layout(
                    disk,
                    masks,
                    axes,
                    relax,
                    wanted,
                    budget,
                    factor.is_some(),
                )?;
                let labels = vec![slot; layout.input.2.len()];
                Ok(Some((layout, labels)))
            }
        }
    };
    // A Density fill whose median and tail face areas both move against the request is
    // refused when published, so it ranks after every fill that does not.
    let fine_end = factor.is_some_and(|f| f < 1.);
    let before = match factor {
        Some(f) if f != 1. => Some(crate::density_inset::region_sizes(
            &disk.source,
            &members,
            &HashMap::new(),
            fine_end,
        )?),
        _ => None,
    };
    let first_found = crate::budget::current_refinement().1;
    let offer = |generator, budget: &Budget| -> Result<Option<Offer>, Error> {
        let Some(fill) = generate(generator, budget)? else {
            return Ok(None);
        };
        let layout = &fill.0;
        let faces = layout.input.2.len() as f64;
        let width = (source.area / faces).sqrt();
        let gap = layout_gap(layout, &source, budget)?;
        let excess = (gap / (budget.surface_tolerance * width)).max(1.);
        let (reversed, outside_band) = factor.map_or((false, 0.), |factor| {
            let sizes =
                crate::density_inset::size_percentiles(&layout.input.1, &layout.input.2, fine_end);
            let target = source.area / wanted;
            (
                before.is_some_and(|before| {
                    crate::density_inset::reversed_spacing(factor, before, sizes)
                }),
                ((sizes.0 / target).ln().abs() - 1.3_f64.ln()).max(0.),
            )
        });
        let target = factor.map(|_| wanted);
        let normalized = gap / (source.area / disk.faces.len() as f64).sqrt();
        let first = first_found && excess <= 1. && !reversed && outside_band == 0.;
        let flow = if first {
            None
        } else {
            match crate::flow::rank_polygon_input(&layout.input, &layout.input, &outside, &|| {
                budget.check()
            }) {
                Ok((flow, _)) => Some(flow),
                Err(Error::Timeout) => None,
                Err(error) => return Err(error),
            }
        };
        let (stage, score) = match flow {
            Some(flow) => (
                "surface rows",
                crate::candidate_audit::Score::physical(
                    budget,
                    target,
                    &flow,
                    normalized,
                    crate::fill_score::density_cost(outside_band),
                    vec![excess, f64::from(reversed)],
                )
                .term("area_miss", outside_band)
                .tie(outside_band),
            ),
            None => (
                if first {
                    "first found"
                } else {
                    "comparison timeout"
                },
                crate::candidate_audit::Score::new(
                    budget,
                    target,
                    vec![("gap", normalized), ("area_miss", outside_band)],
                    if first {
                        vec![excess, f64::from(reversed), outside_band]
                    } else {
                        vec![excess, f64::from(reversed), f64::INFINITY, outside_band]
                    },
                ),
            ),
        };
        let score = score
            .term("raw_gap", gap)
            .term("width", width)
            .term("area_band", 1.3);
        let fill = (fill.0.assessed(budget, stage, score, &fill.1), fill.1);
        let cost = if !first {
            fill.0.key()[2]
        } else {
            f64::INFINITY
        };
        if std::env::var_os("TOPOPATCH_TRACE_FILL_WORKFLOW").is_some() {
            eprintln!(
                "fill rows candidate ring={n} source={} {generator:?} faces={faces} excess={excess:.4} reversed={reversed} outside_band={outside_band:.4} cost={cost:.6}",
                disk.faces.len()
            );
        }
        Ok(Some(Offer {
            rank: [excess, f64::from(reversed), cost, outside_band],
            fill,
        }))
    };
    let window = crate::budget::alternative_window();
    let results = crate::budget::in_order_pool(budget, generators, offer, |result| match result {
        // Under Sincere, any fill within the surface target opens the alternatives' window. Waiting for
        // an in-band fill instead let worse-flowing winners through.
        Ok(Some(offer)) if offer.opens_window(first_found) => window,
        _ => None,
    });
    let mut best: Option<Offer> = None;
    let (mut refused, mut limited) = (None, false);
    for result in results {
        match result {
            Ok(Some(offer)) => {
                if first_found && offer.covers() {
                    return Ok(Some(offer.fill));
                }
                if best.as_ref().is_none_or(|old| offer.beats(old)) {
                    best = Some(offer);
                }
            }
            Ok(None) => (),
            Err(Error::Timeout) => limited = true,
            // The first refusal with a specific reason is reported if no fill is offered.
            Err(reason @ Error::Solve(_, bits)) => {
                if refused
                    .as_ref()
                    .is_none_or(|old| matches!(old, Error::Solve(_, 0)) && bits != 0)
                {
                    refused = Some(reason);
                }
            }
            Err(error) => return Err(error),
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
        match inset::recover(disk, (masks, axes), relax, budget, wanted) {
            Ok(layout) => {
                let labels = vec![slot; layout.input.2.len()];
                return Ok(Some((layout.with_origin("reduced inset"), labels)));
            }
            Err(Error::Solve(..)) => (),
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

/// Single-material generators in First Found order.
#[derive(Clone, Copy, Debug)]
enum Generator {
    Transition,
    Exact,
    Sections,
    Transverse,
    Ends,
    RimFront,
    Grid,
    Radial,
    Inset,
    Strip,
    Front,
}

/// A generated fill with its rank: the surface gap in Surface Fit Target units (one
/// when it is within the target), one if its face sizes move against a Density request,
/// the weighted quality cost and the distance outside the area range.
struct Offer {
    fill: (Expanded, Vec<i32>),
    rank: [f64; 4],
}

impl Offer {
    /// Within the surface target, and for a Density request within its band without
    /// reversing it: a fill First Found may publish without comparing scores.
    fn covers(&self) -> bool {
        self.rank[0] <= 1. && self.rank[1] == 0. && self.rank[3] == 0.
    }

    fn opens_window(&self, first_found: bool) -> bool {
        if first_found {
            self.covers()
        } else {
            self.rank[0] <= 1.
        }
    }

    /// Ranks compare in steps of 1e-6, so float noise in the measures of geometrically
    /// equal fills cannot decide between them; those keep the generator order.
    fn beats(&self, other: &Self) -> bool {
        let step = |x: f64| {
            if x.is_finite() {
                (x * 1e6 + 0.5).floor()
            } else {
                x
            }
        };
        [0, 1, 2, 3]
            .into_iter()
            .map(|i| (&self.rank[i], &other.rank[i]))
            .map(|(&a, &b)| step(a).total_cmp(&step(b)))
            .find(|order| order.is_ne())
            .is_some_and(std::cmp::Ordering::is_lt)
    }
}

/// Opposite sides with different station counts need width transitions.
fn transition_rows(
    disk: &DiskInput,
    rim: &[Point],
    slots: &[i32],
    relax: bool,
    budget: &Budget,
) -> Result<Option<(Expanded, Vec<i32>)>, Error> {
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
                .map(|i| {
                    (
                        row,
                        -2,
                        i * (width - 3) / (reductions - 1).max(1)
                            + if reductions == 1 { (width - 3) / 2 } else { 0 },
                        3,
                    )
                })
                .collect();
            let spec = (width, height, transitions, a);
            let (_, _, _, stations, mut faces, _) =
                crate::layout::generate(&spec, n, || budget.check())?;
            let corners = [rim[a], rim[b], rim[d], rim[c]];
            let mut points = rim.to_vec();
            for &[u, v] in &stations[n..] {
                let p = mix(
                    mix(corners[0], corners[1], u),
                    mix(corners[2], corners[3], u),
                    v,
                );
                points.push(source.guide.nearest(p, budget)?.0);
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
                relax,
                &[],
                source.area,
                &source,
                budget,
            ) {
                Ok((layout, labels))
                    if crate::region_context::untangle::layout_clear(
                        &disk.source,
                        &disk.ring,
                        &disk.faces,
                        &layout.input.1,
                        &layout.input.2,
                        budget,
                    )? =>
                {
                    return Ok(Some((layout, labels)));
                }
                Ok(_) | Err(Error::Solve(..)) => (),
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
    relax: bool,
    budget: &Budget,
) -> Result<Option<(Expanded, Vec<i32>)>, Error> {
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
    let Some(seed) = crate::clipped_grid::advance(border, remaining, budget, |p| {
        Ok(source.guide.nearest(p, budget)?.0)
    })?
    else {
        return Ok(None);
    };
    let (n, mut points, faces) = seed.into_input();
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
        relax,
        &[],
        source.area,
        &source,
        budget,
    ) {
        Ok((layout, labels))
            if crate::region_context::untangle::layout_clear(
                &disk.source,
                &disk.ring,
                &disk.faces,
                &layout.input.1,
                &layout.input.2,
                budget,
            )? =>
        {
            Ok(Some((layout, labels)))
        }
        Ok(_) | Err(Error::Solve(..)) => Ok(None),
        Err(error) => Err(error),
    }
}

fn inset_density_layout(
    disk: &DiskInput,
    masks: &[u8],
    axes: &[usize],
    relax: bool,
    wanted: f64,
    budget: &Budget,
    center_pole: bool,
) -> Result<Expanded, Error> {
    enum Fit {
        Baseline(Result<Expanded, Error>),
        Stepped(Result<Option<Expanded>, Error>),
    }
    let missed = |layout: &Expanded| (layout.input.2.len() as f64 - wanted).abs() > 0.5;
    let window = crate::budget::alternative_window();
    // The stepped core does not start from the baseline, so both are fitted together.
    // It is only wanted when the baseline misses the count.
    let mut fits = crate::budget::in_order_pool(
        budget,
        vec![false, true],
        |stepped, budget| {
            if stepped {
                return Fit::Stepped(stepped_core::fit(disk, masks, axes, wanted, window, budget));
            }
            Fit::Baseline(fit_inset_density(disk.ring.len(), wanted, |layers| {
                inset::fit(
                    disk,
                    true,
                    Some(layers),
                    (masks, axes),
                    relax,
                    budget,
                    Some(wanted),
                    center_pole,
                )
            }))
        },
        |fit| match fit {
            Fit::Baseline(Ok(layout)) if missed(layout) => None,
            Fit::Baseline(_) => Some(0.),
            Fit::Stepped(_) => None,
        },
    )
    .into_iter();
    let (Some(Fit::Baseline(baseline)), Some(Fit::Stepped(attempt))) = (fits.next(), fits.next())
    else {
        unreachable!("the baseline and the stepped core are fitted in this order");
    };
    let baseline = baseline?;
    if masks.is_empty() {
        // The partition review starts from the finished baseline and gets the time left.
        match stepped_core::minimum_partition(disk, &baseline, axes, budget) {
            Ok(Some(candidate)) => {
                return Ok(candidate.with_origin("minimum partition"));
            }
            Ok(None) | Err(Error::Solve(..) | Error::Timeout) => (),
            Err(error) => return Err(error),
        }
    }
    if missed(&baseline) {
        if std::env::var_os("TOPOPATCH_TRACE_FILL_WORKFLOW").is_some() {
            match &attempt {
                Ok(result) => eprintln!(
                    "stepped core target={wanted:.2} baseline={} candidate={:?}",
                    baseline.input.2.len(),
                    result.as_ref().map(|g| g.input.2.len())
                ),
                Err(error) => eprintln!("stepped core target={wanted:.2} stopped: {error:?}"),
            }
        }
        match attempt {
            Ok(Some(candidate)) => {
                return Ok(candidate.with_origin("stepped core"));
            }
            Ok(None) | Err(Error::Solve(..) | Error::Timeout) => (),
            Err(error) => return Err(error),
        }
    }
    Ok(baseline.with_origin("inset baseline"))
}

fn fit_inset_density(
    n: usize,
    wanted: f64,
    fit: impl Fn(usize) -> Result<Expanded, Error>,
) -> Result<Expanded, Error> {
    // A zero-ring grid cannot reach a target above its largest rectangular core.
    let largest_core = (n / 4) * (n / 2 - n / 4);
    if wanted > largest_core as f64 {
        let layers = ((wanted - largest_core as f64 / 2.) / n as f64)
            .round_ties_even()
            .max(1.) as usize;
        match fit(layers) {
            Ok(layout) => {
                let count = layout.input.2.len() as f64;
                let corrected = (layers as f64 + ((wanted - count) / n as f64).round_ties_even())
                    .max(0.) as usize;
                if corrected != layers {
                    match fit(corrected) {
                        Ok(other)
                            if (other.input.2.len() as f64 - wanted).abs()
                                < (count - wanted).abs() =>
                        {
                            return Ok(other);
                        }
                        Ok(_) | Err(Error::Solve(..) | Error::Timeout) => (),
                        Err(e) => return Err(e),
                    }
                }
                return Ok(layout);
            }
            Err(Error::Solve(..)) => (),
            Err(e) => return Err(e),
        }
    }
    let layout = match fit(0) {
        Ok(base) => {
            let layers = ((wanted - base.input.2.len() as f64) / n as f64)
                .round_ties_even()
                .max(0.) as usize;
            if layers == 0 {
                base
            } else {
                match fit(layers) {
                    Ok(layout) => layout,
                    Err(Error::Solve(..)) => base,
                    Err(e) => return Err(e),
                }
            }
        }
        Err(reason @ Error::Solve(..)) => {
            let end = ((wanted / n as f64).round_ties_even() as usize)
                .saturating_add(2)
                .min(65536 / n)
                .max(2);
            let mut found = None;
            for layers in 1..end {
                match fit(layers) {
                    Ok(layout) => {
                        found = Some(layout);
                        break;
                    }
                    Err(Error::Solve(..)) => (),
                    Err(e) => return Err(e),
                }
            }
            found.ok_or(reason)?
        }
        Err(e) => return Err(e),
    };
    Ok(layout)
}

/// Refine connected depth rows while pinning every vertex on the supplied boundary loops.
#[allow(clippy::too_many_arguments)]
fn refine_generated_rows(
    layout: &Expanded,
    source: &RowSource,
    masks: &[u8],
    axes: &[usize],
    relax: bool,
    wanted: f64,
    budget: &Budget,
) -> Result<Option<Expanded>, Error> {
    let (boundary, original, polygons) = layout.input.as_ref();
    let mut neighbors = vec![Vec::new(); original.len()];
    for polygon in polygons {
        for (&a, &b) in polygon.iter().zip(polygon.iter().cycle().skip(1)) {
            neighbors[a].push(b);
            neighbors[b].push(a);
        }
    }
    let mut depth = vec![usize::MAX; original.len()];
    depth[..*boundary].fill(0);
    let mut queue: std::collections::VecDeque<_> = (0..*boundary).collect();
    while let Some(v) = queue.pop_front() {
        budget.check()?;
        for &u in &neighbors[v] {
            if depth[u] == usize::MAX {
                depth[u] = depth[v] + 1;
                queue.push_back(u);
            }
        }
    }
    let mut widths = BTreeMap::<usize, (f64, usize)>::new();
    for polygon in polygons {
        let levels: Vec<_> = polygon.iter().map(|&v| depth[v]).collect();
        if levels.contains(&usize::MAX) {
            return Ok(None);
        }
        for k in *levels.iter().min().unwrap()..*levels.iter().max().unwrap() {
            widths.entry(k).or_default().1 += 1;
        }
        for (&a, &b) in polygon.iter().zip(polygon.iter().cycle().skip(1)) {
            if depth[a] != depth[b] {
                widths.entry(depth[a].min(depth[b])).or_default().0 +=
                    length(original[a], original[b]);
            }
        }
    }
    let mut widths: Vec<_> = widths
        .into_iter()
        .map(|(k, (sum, n))| (k, sum / n as f64))
        .collect();
    widths.sort_by(|a, b| b.1.total_cmp(&a.1));
    let mut active = BTreeSet::new();
    let mut best = None;
    let mut count = polygons.len();
    for (level, _) in widths {
        active.insert(level);
        let (points, mut faces) = insert_surface_rows(original, polygons, &depth, &active, budget)?;
        if (faces.len() as f64 - wanted).abs() < (count as f64 - wanted).abs()
            && check_cells(&points, &mut faces, "Invalid inserted row").is_ok()
        {
            count = faces.len();
            best = Some((points, faces));
        } else {
            active.remove(&level);
        }
    }
    let Some((points, faces)) = best else {
        return Ok(None);
    };
    let projected = points[original.len()..]
        .iter()
        .map(|&p| source.guide.nearest(p, budget).map(|(q, _, _)| q))
        .collect::<Result<Vec<_>, _>>()?;
    let steps: &[f64] = if budget.project_rows {
        &[1.]
    } else {
        &[1., 0.5, 0.25, 0.]
    };
    let mut baseline = None;
    for &fraction in steps {
        let mut trial = points.clone();
        for ((p, &before), &after) in trial[original.len()..]
            .iter_mut()
            .zip(&points[original.len()..])
            .zip(&projected)
        {
            *p = mix(before, after, fraction);
        }
        let Some((refined, _)) = verify(
            *boundary,
            trial,
            faces.clone(),
            Vec::new(),
            masks,
            axes,
            relax,
            &[],
            source.area,
            source,
            budget,
        )?
        else {
            continue;
        };
        let refined = refined.with_origins_from(layout);
        if fraction == 1. {
            return Ok(Some(refined));
        }
        // If nearest-point projection jumps across a fold, keep the new
        // stations as close to it as validity allows and check physical coverage.
        let gap = match baseline {
            Some(gap) => gap,
            None => {
                let gap = layout_gap(layout, source, budget)?;
                baseline = Some(gap);
                gap
            }
        };
        if layout_gap(&refined, source, budget)? <= gap * (1. + 1e-6) {
            return Ok(Some(refined));
        }
    }
    Ok(None)
}

fn insert_surface_rows(
    original: &[Point],
    polygons: &[Vec<usize>],
    depth: &[usize],
    levels: &BTreeSet<usize>,
    budget: &Budget,
) -> Result<(Vec<Point>, Vec<Vec<usize>>), Error> {
    let mut points = original.to_vec();
    let mut faces = Vec::new();
    let mut mid = HashMap::new();
    for polygon in polygons {
        budget.check()?;
        let mut cycle = Vec::new();
        let mut cuts = Vec::new();
        for (&a, &b) in polygon.iter().zip(polygon.iter().cycle().skip(1)) {
            cycle.push(a);
            if depth[a] == depth[b] || !levels.contains(&depth[a].min(depth[b])) {
                continue;
            }
            let v = *mid.entry(crate::vector::edge(a, b)).or_insert_with(|| {
                let row = points.len();
                points.push(mix(original[a], original[b], 0.5));
                row
            });
            cuts.push(cycle.len());
            cycle.push(v);
        }
        if cuts.is_empty() {
            faces.push(polygon.clone());
            continue;
        }
        cycle.rotate_left(cuts[0]);
        if polygon.len() == 3 {
            // A contour cuts two edges of a triangle. Its corner remains a single
            // triangle and the rest becomes a quad with the same winding.
            if cuts[1] - cuts[0] == 2 {
                faces.push(cycle[..3].to_vec());
                faces.push(vec![cycle[0], cycle[2], cycle[3], cycle[4]]);
            } else {
                faces.push(cycle[..4].to_vec());
                faces.push(vec![cycle[3], cycle[4], cycle[0]]);
            }
            continue;
        }
        if cuts.len() == 2 && cuts[1] - cuts[0] == 3 {
            faces.push(cycle[..4].to_vec());
            faces.push(vec![cycle[3], cycle[4], cycle[5], cycle[0]]);
            continue;
        }
        // A turn joins two adjacent edge stations and the opposite corner.
        // Where two rows cross, their four edge stations share the center.
        let center = crate::vector::mean(cycle.iter().step_by(2).map(|&v| points[v]));
        // Independent projection on warped quads can break reflection.
        // The average still has to pass source coverage.
        let middle = points.len();
        points.push(center);
        for j in (0..cycle.len()).step_by(2) {
            faces.push(vec![
                cycle[j],
                cycle[j + 1],
                cycle[(j + 2) % cycle.len()],
                middle,
            ]);
        }
    }
    Ok((points, faces))
}

#[allow(clippy::too_many_arguments)]
fn coarsen_rows(
    n: usize,
    mut points: Vec<Point>,
    mut quads: Vec<Option<[usize; 4]>>,
    source: &RowSource,
    slots: &[i32],
    masks: &[u8],
    axes: &[usize],
    relax: bool,
    wanted: f64,
    retain_partial: bool,
    budget: &Budget,
) -> Result<Option<(Expanded, Vec<i32>)>, Error> {
    let initial = quads.len();
    let mut alive = quads.len();
    let remove = (alive as f64 - wanted).round_ties_even();
    if remove < 1. {
        return Ok(None);
    }
    // A quad disk with n rim edges has at least n/2-1 faces.
    let remove = (remove as usize).min(alive.saturating_sub((n / 2).max(2) - 1));
    let target = alive - remove;
    // Merge spans are compared in steps of 1e-5 of the mean face area, so projection
    // noise in float32 positions cannot decide between geometrically equal merges;
    // those fall through to face order.
    let unit = source.area / initial as f64 * 1e-5;
    let total = points.len();
    let mut material_edges = vec![false; total];
    let per_face = slots.len() == quads.len();
    if per_face {
        let mut primary = vec![None; total];
        for (quad, &slot) in quads.iter().zip(slots) {
            for &v in quad.iter().flatten() {
                material_edges[v] |= *primary[v].get_or_insert(slot) != slot;
            }
        }
    }
    let incident = |quads: &[Option<[usize; 4]>]| {
        let mut rows = vec![Vec::new(); total];
        for (f, quad) in quads.iter().enumerate() {
            for &v in quad.iter().flatten() {
                rows[v].push(f);
            }
        }
        rows
    };
    let ideal: Vec<_> = incident(&quads)
        .iter()
        .enumerate()
        .map(|(v, faces)| if v < n { faces.len() as i64 } else { 4 })
        .collect();
    let mut history = Vec::new();
    // One vertex map per enabled reflection. A merge is applied together with its
    // reflected images, so the result keeps the symmetry its checks require.
    let reflect = |p: Point, mask: u8| -> Point {
        std::array::from_fn(|k| if mask >> k & 1 == 1 { -p[k] } else { p[k] })
    };
    let mut images: Vec<Vec<usize>> = Vec::with_capacity(masks.len());
    if !masks.is_empty() {
        let reach = crate::reflection::MIRROR_DISTANCE;
        let cell = |p: Point| p.map(|x| (f64::from(x) / (4. * reach)).floor() as i64);
        let mut cells: std::collections::HashMap<[i64; 3], Vec<usize>> = Default::default();
        for (i, &p) in points.iter().enumerate() {
            cells.entry(cell(p)).or_default().push(i);
        }
        for &mask in masks {
            let mut row = Vec::with_capacity(points.len());
            for &p in &points {
                budget.check()?;
                let q = reflect(p, mask);
                let [x, y, z] = cell(q);
                let mut best: Option<(f64, usize)> = None;
                for key in (0..27).map(|i| [x + i % 3 - 1, y + i / 3 % 3 - 1, z + i / 9 - 1]) {
                    for &j in cells.get(&key).map_or(&[][..], Vec::as_slice) {
                        let d = length(points[j], q);
                        if d <= reach && best.is_none_or(|(old, _)| d < old) {
                            best = Some((d, j));
                        }
                    }
                }
                // Without a reflected partner for every vertex no merge can be paired.
                let Some((_, j)) = best else {
                    return Ok(None);
                };
                row.push(j);
            }
            images.push(row);
        }
    }
    while alive > target {
        budget.check()?;
        let faces = incident(&quads);
        let mut neighbors = vec![Vec::new(); points.len()];
        for (v, rows) in faces.iter().enumerate() {
            budget.check()?;
            neighbors[v].extend(rows.iter().flat_map(|&f| {
                let quad = quads[f].unwrap();
                let i = quad.iter().position(|&x| x == v).unwrap();
                [quad[(i + 1) % 4], quad[(i + 3) % 4]]
            }));
            neighbors[v].sort_unstable();
            neighbors[v].dedup();
        }
        let mut ranked = Vec::new();
        for (f, quad) in quads.iter().enumerate() {
            budget.check()?;
            let Some(quad) = quad else {
                continue;
            };
            for d in 0..2 {
                let (a, b, c, e) = (quad[d], quad[d + 1], quad[d + 2], quad[(d + 3) % 4]);
                // Both ends on the fixed rim cannot merge; a side vertex keeps a face
                // on the rim and three inside.
                if a < n && c < n
                    || material_edges[a]
                    || material_edges[c]
                    || [b, e]
                        .iter()
                        .any(|&v| faces[v].len() < if v < n { 2 } else { 4 })
                {
                    continue;
                }
                let shared = neighbors[a]
                    .iter()
                    .filter(|v| neighbors[c].binary_search(v).is_ok());
                if shared.take(3).count() != 2
                    || faces[a]
                        .iter()
                        .filter(|x| faces[c].contains(x))
                        .take(2)
                        .count()
                        != 1
                {
                    continue;
                }
                let kept = if c < n { c } else { a };
                let count = |v: usize| faces[v].len() as i64;
                let after = (count(a) + count(c) - 2 - ideal[kept]).abs()
                    + (count(b) - 1 - ideal[b]).abs()
                    + (count(e) - 1 - ideal[e]).abs();
                let before = (count(a) - ideal[a]).abs()
                    + (count(c) - ideal[c]).abs()
                    + (count(b) - ideal[b]).abs()
                    + (count(e) - ideal[e]).abs();
                let (p, q) = (points[a].map(f64::from), points[c].map(f64::from));
                let span = (p[0] - q[0]).powi(2) + (p[1] - q[1]).powi(2) + (p[2] - q[2]).powi(2);
                ranked.push((after - before, (span / unit + 0.5).floor() as i64, f, d));
            }
        }
        ranked.sort_unstable();
        let mut by_corners: std::collections::HashMap<[usize; 4], usize> = Default::default();
        let mut legal = HashSet::new();
        if !images.is_empty() {
            for (f, quad) in quads.iter().enumerate() {
                if let Some(mut key) = *quad {
                    key.sort_unstable();
                    by_corners.insert(key, f);
                }
            }
            legal.extend(ranked.iter().map(|row| (row.2, row.3)));
        }
        let mut touched = vec![false; points.len()];
        let before = alive;
        'ranked: for (damage, _, f, d) in ranked {
            // Re-rank a whole grid before adding poles. Within a material
            // domain seam valences are provisional. Batch disjoint merges
            // there so that the complete joins can compete within budget.
            if alive == target || budget.whole_grid && damage > 0 && alive < before {
                break;
            }
            budget.check()?;
            // Faces around an untouched vertex are unchanged since this round's ranking.
            let Some(quad) = quads[f] else {
                continue;
            };
            let (a, c) = (quad[d], quad[d + 2]);
            let (kept, gone) = if c < n { (c, a) } else { (a, c) };
            // Each member: face, diagonal, kept vertex, merged vertex, reflection used.
            let mut members = vec![(f, d, kept, gone, None)];
            for (m, image) in images.iter().enumerate() {
                let mut key = quad.map(|v| image[v]);
                key.sort_unstable();
                let Some(other) = by_corners.get(&key).and_then(|&g| quads[g].map(|q| (g, q)))
                else {
                    continue 'ranked;
                };
                let Some(at) = other.1.iter().position(|&v| v == image[a]) else {
                    continue 'ranked;
                };
                let member = (other.0, at % 2);
                if members.iter().any(|row| (row.0, row.1) == member) {
                    continue;
                }
                // A reflection onto the face's other diagonal has no symmetric merge.
                if members.iter().any(|row| row.0 == member.0) || !legal.contains(&member) {
                    continue 'ranked;
                }
                members.push((member.0, member.1, image[kept], image[gone], Some(m)));
            }
            if members.len() > alive - target {
                continue;
            }
            let mut around = BTreeSet::new();
            for &(g, e, ..) in &members {
                let Some(quad) = quads[g] else {
                    continue 'ranked;
                };
                let (x, y) = (quad[e], quad[e + 2]);
                if touched[x] || touched[y] {
                    continue 'ranked;
                }
                for v in faces[x]
                    .iter()
                    .chain(&faces[y])
                    .flat_map(|&h| quads[h].unwrap())
                {
                    if touched[v] {
                        continue 'ranked;
                    }
                    around.insert((v, g));
                }
            }
            // Reflected merges can share an unchanged corner. They cannot both
            // rewrite the same face or leave a shared interior corner with two faces.
            let mut edited = BTreeSet::new();
            let mut removed = BTreeMap::<usize, usize>::new();
            for &(g, _, keep, lose, _) in &members {
                let mut changed = faces[keep]
                    .iter()
                    .chain(&faces[lose])
                    .copied()
                    .collect::<BTreeSet<_>>();
                if changed.iter().any(|f| edited.contains(f)) {
                    continue 'ranked;
                }
                edited.append(&mut changed);
                for v in quads[g]
                    .unwrap()
                    .into_iter()
                    .filter(|&v| v != keep && v != lose)
                {
                    let count = removed.entry(v).or_default();
                    *count += 1;
                    let minimum = if v < n { 1 } else { 3 };
                    if faces[v].len() < *count + minimum {
                        continue 'ranked;
                    }
                }
            }
            let mut place = if kept < n {
                points[kept]
            } else {
                source
                    .guide
                    .nearest(mix(points[a], points[c], 0.5), budget)?
                    .0
            };
            // A merge across a mirror plane lands on it.
            for (m, image) in images.iter().enumerate() {
                if image[kept] == gone {
                    for (k, coordinate) in place.iter_mut().enumerate() {
                        if masks[m] >> k & 1 == 1 {
                            *coordinate = 0.;
                        }
                    }
                }
            }
            let saved: Vec<_> = members.iter().map(|row| (row.2, points[row.2])).collect();
            for &(_, _, keep, _, m) in &members {
                // A reflected rim vertex keeps its own captured position.
                if keep >= n {
                    points[keep] = m.map_or(place, |m: usize| reflect(place, masks[m]));
                }
            }
            let mut moved = Vec::new();
            for &(g, e, keep, lose, _) in &members {
                let quad = quads[g].unwrap();
                for &h in faces[quad[e]].iter().chain(&faces[quad[e + 2]]) {
                    if h != g {
                        moved.push((
                            h,
                            quads[h].unwrap().map(|v| if v == lose { keep } else { v }),
                        ));
                    }
                }
            }
            let mut sound = true;
            for (_, quad) in &moved {
                let mut face = *quad;
                if !crate::face_checks::valid_indexed(&points, &face) {
                    face.rotate_left(1);
                    if !crate::face_checks::valid_indexed(&points, &face) {
                        sound = false;
                        break;
                    }
                }
                if !source.rim_quad_unfolded(n, &points, &face, budget)? {
                    sound = false;
                    break;
                }
            }
            if !sound {
                for (v, p) in saved {
                    points[v] = p;
                }
                continue;
            }
            if retain_partial {
                let replaced = moved
                    .iter()
                    .map(|&(h, _)| (h, quads[h].unwrap()))
                    .chain(members.iter().map(|&(g, ..)| (g, quads[g].unwrap())))
                    .collect::<Vec<_>>();
                history.push((saved, replaced, alive));
            }
            for (h, quad) in moved {
                quads[h] = Some(quad);
            }
            for &(g, _, keep, lose, _) in &members {
                quads[g] = None;
                for image in &mut images {
                    if image[keep] == lose {
                        image[keep] = keep;
                    }
                }
            }
            alive -= members.len();
            for (v, _) in around {
                touched[v] = true;
            }
        }
        if alive == before {
            break;
        }
    }
    // A Density request can keep a smaller step when the full reduction fails.
    while alive < initial {
        budget.check()?;
        let mut ids = vec![usize::MAX; points.len()];
        let mut kept_points = points[..n].to_vec();
        let mut faces = Vec::with_capacity(alive);
        let mut labels = Vec::with_capacity(alive);
        for (v, id) in ids[..n].iter_mut().enumerate() {
            *id = v;
        }
        for (i, quad) in quads.iter().enumerate() {
            let Some(quad) = quad else { continue };
            labels.push(if per_face {
                slots[i]
            } else {
                slots.first().copied().unwrap_or(0)
            });
            faces.push(
                quad.iter()
                    .map(|&v| {
                        if ids[v] == usize::MAX {
                            ids[v] = kept_points.len();
                            kept_points.push(points[v]);
                        }
                        ids[v]
                    })
                    .collect::<Vec<_>>(),
            );
        }
        match verified(
            n,
            kept_points,
            faces,
            labels,
            masks,
            axes,
            relax,
            &[],
            source.area,
            source,
            budget,
        ) {
            Ok(fitted) => return Ok(Some(fitted)),
            Err(Error::Solve(..)) => (),
            Err(error) => return Err(error),
        }
        let Some((saved, replaced, before)) = history.pop() else {
            break;
        };
        for (v, p) in saved {
            points[v] = p;
        }
        for (h, quad) in replaced {
            quads[h] = Some(quad);
        }
        alive = before;
    }
    Ok(None)
}

pub(super) fn coarsen_generated_material(
    disk: &DiskInput,
    layout: &Expanded,
    labels: &[i32],
    target: f64,
    masks: &[u8],
    axes: &[usize],
    budget: &Budget,
) -> Result<Option<(Expanded, Vec<i32>)>, Error> {
    let (n, coords, cells) = layout.input.as_ref();
    let Some(quads) = cells
        .iter()
        .map(|face| face.as_slice().try_into().ok().map(Some))
        .collect::<Option<Vec<Option<[usize; 4]>>>>()
    else {
        return Ok(None);
    };
    let source = RowSource::shared(disk, budget)?;
    coarsen_rows(
        *n,
        coords.clone(),
        quads,
        &source,
        labels,
        masks,
        axes,
        false,
        target,
        true,
        budget,
    )
}

/// Triangulated source faces with their distance index.
pub(crate) struct RowSource {
    ids: Vec<[usize; 3]>,
    triangles: Vec<[Point; 3]>,
    guide: TriangleDistance,
    pub(super) area: f64,
    samples: std::sync::OnceLock<Vec<Point>>,
    planar_normal: Option<Point>,
}
impl RowSource {
    fn new(ctx: &RegionContext, members: &BTreeSet<usize>, budget: &Budget) -> Result<Self, Error> {
        let mut ids = Vec::new();
        let triangles = indexed_source(ctx, members, budget, Some(&mut ids))?;
        Self::indexed(triangles, ids, budget)
    }
    fn indexed(
        triangles: Vec<[Point; 3]>,
        ids: Vec<[usize; 3]>,
        budget: &Budget,
    ) -> Result<Self, Error> {
        let guide = TriangleDistance::new(triangles.clone(), budget)?;
        let area = area(&triangles);
        let normals: Vec<_> = triangles
            .iter()
            .map(|&[a, b, c]| crate::vector::cross(sub(b, a), sub(c, a)))
            .collect();
        let sum = normals
            .iter()
            .fold([0.; 3], |sum, &n| crate::vector::add(sum, n));
        let normal = crate::vector::mathutils_normalized(sum);
        let mut planar_normal = None;
        if let Some(first) = triangles.first() {
            let (mut span_squared, mut height) = (0f32, 0f32);
            for (i, triangle) in triangles.iter().enumerate() {
                if i % 256 == 0 {
                    budget.check()?;
                }
                for &point in triangle {
                    let offset = sub(point, first[0]);
                    span_squared = span_squared.max(dot(offset, offset));
                    height = height.max(dot(offset, normal).abs());
                }
            }
            if height <= 1e-6 * span_squared.sqrt() && normals.iter().all(|&n| dot(n, normal) > 0.)
            {
                planar_normal = Some(normal);
            }
        }
        Ok(Self {
            ids,
            triangles,
            guide,
            area,
            samples: Default::default(),
            planar_normal,
        })
    }

    /// A quad spanning only fixed rim vertices cannot be repaired by smoothing.
    /// Its two triangles must agree on which side of the local surface they face.
    /// The whole patch may be wound in either direction.
    fn rim_quad_unfolded(
        &self,
        n: usize,
        points: &[Point],
        face: &[usize],
        budget: &Budget,
    ) -> Result<bool, Error> {
        use crate::vector::cross;
        if face.len() != 4 || self.planar_normal.is_some() || face.iter().any(|&v| v >= n) {
            return Ok(true);
        }
        let polygon: [Point; 4] = std::array::from_fn(|i| points[face[i]]);
        let mut sign = 0.;
        for tri in crate::face_checks::triangles(&polygon) {
            let [a, b, c] = tri.map(|i| polygon[i]);
            let center = crate::vector::mean([a, b, c].into_iter());
            let normal = self.guide.nearest_normal(center, budget)?;
            let facing = dot(cross(sub(b, a), sub(c, a)), normal);
            if sign * facing < 0. {
                return Ok(false);
            }
            if facing != 0. {
                sign = facing.signum();
            }
        }
        Ok(true)
    }

    /// Check the join between adjacent triangles at the rim, including quad diagonals.
    /// A real crease can turn sharply when both triangles follow their local source.
    fn follows_bends(
        &self,
        n: usize,
        points: &[Point],
        faces: &[Vec<usize>],
        budget: &Budget,
    ) -> Result<bool, Error> {
        Ok(self.reversals(n, points, faces, budget)?.is_empty())
    }

    /// Projection can bunch the first interior row against the rim. Redistribute
    /// only the free endpoints of reversed joins, then recheck the whole layout.
    fn redistribute(
        &self,
        placed: &mut [Point],
        faces: &[Vec<usize>],
        bad: &BTreeSet<usize>,
        fixed: &[bool],
        budget: &Budget,
    ) -> Result<(), Error> {
        for &v in bad {
            if fixed.get(v).copied().unwrap_or(false) {
                continue;
            }
            let adjacent = faces
                .iter()
                .filter(|f| f.contains(&v))
                .flatten()
                .filter(|&&u| u != v)
                .map(|&u| placed[u]);
            let mean = crate::vector::mean(adjacent.collect::<Vec<_>>().into_iter());
            placed[v] = self.guide.nearest(mix(placed[v], mean, 0.5), budget)?.0;
        }
        Ok(())
    }

    fn reversals(
        &self,
        n: usize,
        points: &[Point],
        faces: &[Vec<usize>],
        budget: &Budget,
    ) -> Result<BTreeSet<usize>, Error> {
        use crate::vector::{cross, mathutils_normalized, mean};
        let mut bad = BTreeSet::new();
        if self.planar_normal.is_some() {
            return Ok(bad);
        }
        let mut edges = HashMap::new();
        for face in faces {
            budget.check()?;
            if face.iter().all(|&v| v >= n) {
                continue;
            }
            let polygon: Vec<_> = face.iter().map(|&v| points[v]).collect();
            for tri in crate::face_checks::triangles(&polygon) {
                let [x, y, z] = tri.map(|i| face[i]);
                let [a, b, c] = tri.map(|i| polygon[i]);
                let normal = mathutils_normalized(cross(sub(b, a), sub(c, a)));
                let center = mean([a, b, c].into_iter());
                for (u, v) in [(x, y), (y, z), (z, x)] {
                    if u >= n && v >= n {
                        continue;
                    }
                    if let Some((prior, mid)) = edges.remove(&(v, u)) {
                        // Across a crease the nearest donor can switch sheets. Its
                        // sign only diagnoses a reversal if the fill doubles back.
                        if dot(normal, prior) < -0.924 {
                            let one =
                                mathutils_normalized(self.guide.nearest_normal(center, budget)?);
                            let two = mathutils_normalized(self.guide.nearest_normal(mid, budget)?);
                            // A nearly edge-on donor on a tight curl has an unreliable sign.
                            let a = dot(one, normal);
                            let b = dot(two, prior);
                            if dot(one, two) > 0.5 || (a.min(b) < -0.25 && a.max(b) > 0.25) {
                                bad.insert(u.max(v));
                            }
                        }
                    } else {
                        edges.insert((u, v), (normal, center));
                    }
                }
            }
        }
        Ok(bad)
    }

    fn preserves_sheet(
        &self,
        points: &[Point],
        faces: &[Vec<usize>],
        budget: &Budget,
    ) -> Result<bool, Error> {
        // A curved source can legitimately turn in this projection.
        let Some(normal) = self.planar_normal else {
            return Ok(true);
        };
        let mut sign = 0.;
        let mut polygon = Vec::new();
        for face in faces {
            budget.check()?;
            polygon.clear();
            polygon.extend(face.iter().map(|&v| points[v]));
            for [a, b, c] in crate::face_checks::triangles(&polygon) {
                let cross =
                    crate::vector::cross(sub(polygon[b], polygon[a]), sub(polygon[c], polygon[a]));
                let projected = dot(cross, normal);
                if projected == 0. || sign * projected < 0. {
                    return Ok(false);
                }
                sign = projected.signum();
            }
        }
        Ok(true)
    }
    fn samples(&self, budget: &Budget) -> Result<&[Point], Error> {
        if let Some(samples) = self.samples.get() {
            return Ok(samples);
        }
        let mut samples = Vec::new();
        for (i, point) in coverage_samples(&self.triangles).enumerate() {
            if i % 64 == 0 {
                budget.check()?;
            }
            samples.push(point);
        }
        Ok(self.samples.get_or_init(|| samples))
    }
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn weighted(
        source: Option<&Self>,
        layout: &Expanded,
        reference: usize,
        flow: &crate::flow::Score,
        budget: &Budget,
        stage: &'static str,
        target: f64,
        miss: f64,
        extra: f64,
    ) -> Result<Expanded, Error> {
        let gap = match source {
            Some(s) => layout_gap(layout, s, budget)? / (s.area / reference as f64).sqrt(),
            None => 0.,
        };
        let score = crate::candidate_audit::Score::physical(
            budget,
            Some(target),
            flow,
            gap,
            extra,
            vec![miss],
        )
        .term("miss", miss)
        .term("measured", f64::from(source.is_some()));
        Ok(layout.clone().assessed(budget, stage, score, &[]))
    }

    pub(crate) fn rank(
        &self,
        points: &[Point],
        faces: &[Vec<usize>],
        source_count: usize,
        target: Option<f64>,
        cost: f64,
        budget: &Budget,
    ) -> Result<crate::fill_score::Rank, Error> {
        let gap = sampled_gap(polygon_triangles(points, faces), self, budget)?;
        let limit = budget.surface_tolerance * (self.area / faces.len() as f64).sqrt();
        Ok(crate::fill_score::Rank::measured(
            (gap / limit - 1.).max(0.),
            target,
            faces.len(),
            cost,
            gap / (self.area / source_count as f64).sqrt(),
            budget,
        ))
    }

    /// The whole disk's source, built once for every disk over the same faces.
    pub(super) fn shared(disk: &DiskInput, budget: &Budget) -> Result<Arc<Self>, Error> {
        Self::for_faces(&disk.source, &disk.faces, budget)
    }
    pub(crate) fn for_faces(
        ctx: &RegionContext,
        faces: &BTreeSet<usize>,
        budget: &Budget,
    ) -> Result<Arc<Self>, Error> {
        retained(
            &ctx.row_cache.sources,
            faces.iter().copied().collect(),
            || Ok(Arc::new(Self::new(ctx, faces, budget)?)),
        )
    }
}

/// A simple projected border bounds a single sheet when all its triangles face
/// the same way in that plane. A zero projected area cannot establish a chart.
pub(crate) fn single_sheet(
    ctx: &RegionContext,
    ring: Vec<usize>,
    members: BTreeSet<usize>,
    budget: &Budget,
) -> Result<bool, Error> {
    if ring.len() < 3
        || ring.iter().any(|&v| v >= ctx.flags.hidden_vertices.len())
        || members.iter().any(|&f| f >= ctx.flags.hidden_faces.len())
    {
        return Err(Error::Invalid("Invalid source region"));
    }
    let border: Vec<_> = ring.iter().map(|&v| ctx.point(v)).collect();
    let Some((_, normal)) = crate::circle_relax::border_plane(&border) else {
        return Ok(false);
    };
    let source = RowSource::for_faces(ctx, &members, budget)?;
    let mut sign = 0.;
    for &[a, b, c] in &source.triangles {
        budget.check()?;
        let face = crate::vector::cross(sub(b, a), sub(c, a));
        let projected = dot(face, normal);
        if projected.abs() <= 1e-6 * crate::vector::mathutils_length(face) as f32
            || (sign != 0. && sign * projected < 0.)
        {
            return Ok(false);
        }
        sign = projected.signum();
    }
    Ok(sign != 0.)
}

/// Density-independent surface-row preparation for the disks of one coordinate phase.
/// Density trials and recovery candidates prepare a new disk per target over the same faces.
#[derive(Default)]
pub(crate) struct RowCache {
    grids: Mutex<Vec<(surface_grid::Key, Arc<crate::surface_field::SurfaceField>)>>,
    sources: Mutex<Vec<(Vec<usize>, Arc<RowSource>)>>,
    /// Ring counts whose every grid core was refused. The refusal does not depend on
    /// the requested face count, so later Density targets skip the same enumeration.
    inset_refusals: Mutex<Vec<(InsetKey, Error)>>,
    /// Individually refused cores survive an interrupted comparison.
    inset_trials: Mutex<Vec<(InsetKey, Arc<Mutex<InsetTrials>>)>>,
    /// The source's own exterior contacts around each replaced face set, which every
    /// candidate layout for that set is compared with.
    baselines: Mutex<Vec<(Vec<usize>, ContactBaseline)>>,
}
type ContactBaseline = Arc<std::sync::OnceLock<crate::region_context::untangle::Contacts>>;

impl RowCache {
    /// The shared exterior-contact baseline for layouts replacing `replaced`, measured
    /// when first needed.
    pub(crate) fn contact_baseline(&self, replaced: &BTreeSet<usize>) -> ContactBaseline {
        retained(&self.baselines, replaced.iter().copied().collect(), || {
            Ok(ContactBaseline::default())
        })
        .expect("an empty baseline is always made")
    }
}
type InsetKey = (
    Vec<usize>,
    Vec<usize>,
    Vec<u8>,
    Vec<usize>,
    bool,
    usize,
    // The surface tolerance of a search preferring closer rows; None otherwise.
    Option<u64>,
    bool,
);
type InsetTrials = BTreeMap<(usize, usize, Option<bool>), Error>;
/// Recovery offers many candidate regions; keep only the most recent few.
const RETAINED: usize = 8;

fn retained<K: PartialEq, V: Clone>(
    store: &Mutex<Vec<(K, V)>>,
    key: K,
    make: impl FnOnce() -> Result<V, Error>,
) -> Result<V, Error> {
    if let Some((_, value)) = store.lock().unwrap().iter().find(|(k, _)| *k == key) {
        return Ok(value.clone());
    }
    // An interrupted computation is not stored, so a later budget can complete it.
    let value = make()?;
    let mut store = store.lock().unwrap();
    if store.len() == RETAINED {
        store.remove(0);
    }
    store.push((key, value.clone()));
    Ok(value)
}

fn source_triangles(
    ctx: &RegionContext,
    members: &BTreeSet<usize>,
    budget: &Budget,
) -> Result<Vec<[Point; 3]>, Error> {
    indexed_source(ctx, members, budget, None)
}
fn indexed_source(
    ctx: &RegionContext,
    members: &BTreeSet<usize>,
    budget: &Budget,
    mut ids: Option<&mut Vec<[usize; 3]>>,
) -> Result<Vec<[Point; 3]>, Error> {
    let mut source_triangles = Vec::new();
    for &f in members {
        budget.check()?;
        let pts: Vec<_> = ctx
            .corners(f)
            .iter()
            .map(|&v| ctx.point(v as usize))
            .collect();
        for tri in crate::tessellation::polygon_checked(&pts, &|| budget.check())? {
            source_triangles.push(tri.map(|i| pts[i]));
            if let Some(ids) = &mut ids {
                ids.push(tri.map(|i| ctx.corners(f)[i] as usize));
            }
        }
    }
    Ok(source_triangles)
}

#[allow(clippy::too_many_arguments)]
fn verify(
    n: usize,
    points: Vec<Point>,
    faces: Vec<Vec<usize>>,
    materials: Vec<i32>,
    masks: &[u8],
    axes: &[usize],
    relax: bool,
    fixed: &[usize],
    area: f64,
    source: &RowSource,
    budget: &Budget,
) -> Result<Option<(Expanded, Vec<i32>)>, Error> {
    match verified(
        n, points, faces, materials, masks, axes, relax, fixed, area, source, budget,
    ) {
        Ok(result) => Ok(Some(result)),
        Err(Error::Solve(..)) => Ok(None),
        Err(error) => Err(error),
    }
}

fn check_cells(
    points: &[Point],
    faces: &mut [Vec<usize>],
    reason: &'static str,
) -> Result<(), Error> {
    for face in faces {
        if !crate::face_checks::valid_indexed(points, face) {
            face.rotate_left(1);
            if !crate::face_checks::valid_indexed(points, face) {
                return Err(Error::Solve(reason, 0));
            }
        }
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn verified(
    n: usize,
    points: Vec<Point>,
    faces: Vec<Vec<usize>>,
    materials: Vec<i32>,
    masks: &[u8],
    axes: &[usize],
    relax: bool,
    fixed: &[usize],
    area: f64,
    source: &RowSource,
    budget: &Budget,
) -> Result<(Expanded, Vec<i32>), Error> {
    let result = fit_rows(
        n, points, faces, materials, masks, axes, relax, fixed, area, source, budget,
    )?;
    let layout = &result.0.input;
    if !source.follows_bends(n, &layout.1, &layout.2, budget)? {
        return Err(Error::Solve(crate::face_checks::FITTED_FACE_FAILURE, 0));
    }
    Ok(result)
}

#[allow(clippy::too_many_arguments)]
fn fit_rows(
    n: usize,
    mut points: Vec<Point>,
    mut faces: Vec<Vec<usize>>,
    materials: Vec<i32>,
    masks: &[u8],
    axes: &[usize],
    relax: bool,
    fixed: &[usize],
    area: f64,
    source: &RowSource,
    budget: &Budget,
) -> Result<(Expanded, Vec<i32>), Error> {
    if fixed.is_empty()
        && let crate::reflection::DiskPartners::Complete(maps) = crate::reflection::disk_partners(
            n,
            &points,
            &faces,
            masks,
            crate::reflection::MIRROR_DISTANCE,
            budget.remaining(),
        )?
    {
        crate::reflection::fit_partners(&mut points, n, masks, &maps);
    }
    check_cells(&points, &mut faces, crate::face_checks::FITTED_FACE_FAILURE)?;
    for face in &faces {
        if !source.rim_quad_unfolded(n, &points, face, budget)? {
            return Err(Error::Solve(crate::face_checks::FITTED_FACE_FAILURE, 0));
        }
    }
    if !source.preserves_sheet(&points, &faces, budget)? {
        return Err(Error::Solve(
            "Seen against the flat source surface, triangles in this proposed fill have zero area or face opposite ways.",
            0,
        ));
    }
    let seam = crate::work_queue::Seam::new(axes.to_vec(), crate::reflection::MIRROR_DISTANCE)?;
    // A corner with three rim vertices on the mirror can tessellate
    // into two coincident, oppositely wound triangles after reflection.
    let overlaps_mirror = |axis: usize| {
        let on_plane =
            |v: usize| f64::from(points[v][axis]).abs() <= crate::reflection::MIRROR_DISTANCE;
        (0..n).any(|v| !on_plane(v))
            && faces.iter().any(|face| {
                if face.iter().filter(|&&v| v < n && on_plane(v)).count() < 3 {
                    return false;
                }
                let polygon = face.iter().map(|&v| points[v]).collect::<Vec<_>>();
                crate::face_checks::triangles(&polygon)
                    .iter()
                    .any(|tri| tri.iter().all(|&i| on_plane(face[i])))
            })
    };
    if !seam.admits(&points, &faces) || axes.iter().copied().any(overlaps_mirror) {
        return Err(Error::Solve(
            crate::errors::reason::CROSSES_SEAM,
            crate::errors::reason::SEAM_CROSSING,
        ));
    }
    if !crate::band_intersection::valid(&points, &faces, budget)? {
        return Err(Error::Solve("Two faces in the surface rows intersect.", 0));
    }
    let doubles = points.iter().map(|p| p.map(f64::from)).collect::<Vec<_>>();
    if crate::reflection::generated_maps(
        n,
        &doubles,
        &faces,
        masks,
        crate::reflection::MIRROR_DISTANCE,
        budget.remaining(),
    )?
    .is_none()
        && crate::reflection::generated_maps(n, &doubles, &faces, masks, 0., budget.remaining())?
            .is_none()
    {
        return Err(Error::Solve(
            "The surface rows do not match the enabled reflection.",
            0,
        ));
    }
    let layout = Expanded::mapped(n, points, faces);
    if relax
        && let Ok(fitted) = crate::physical_relax::run_guided(
            &layout,
            masks,
            crate::reflection::MIRROR_DISTANCE,
            fixed,
            budget,
            Some(&source.guide),
        )?
        && seam.admits(&fitted.input.1, &fitted.input.2)
        && source.preserves_sheet(&fitted.input.1, &fitted.input.2, budget)?
        && covers(&fitted, source, area, budget)?
    {
        return Ok((fitted, materials));
    }
    if budget.prefer_closer_rows && !covers(&layout, source, area, budget)? {
        return Err(Error::Solve(
            "This row layout does not improve the surface fit.",
            0,
        ));
    }
    Ok((layout, materials))
}

/// Compare the finished surface on the same physical scale for every candidate.
pub(super) fn fit_excess(
    disk: &DiskInput,
    finished: &crate::disk_input::recovery::Finished,
    budget: &Budget,
) -> Result<(f64, f64, f64), Error> {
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
            .map(|(record, created)| {
                (
                    record.1.iter().copied().collect(),
                    created.iter().map(|&f| f as usize).collect(),
                )
            }),
        budget,
    )
}

/// Largest miss in mesh units (zero pair if all pass), plus the worst
/// gap in source face widths even for successful fits. Each region
/// pairs its donor faces on `source` with the faces created for it on `phase`.
pub(crate) fn composed_fit_excess(
    source: &RegionContext,
    phase: &RegionContext,
    regions: impl IntoIterator<Item = (BTreeSet<usize>, BTreeSet<usize>)>,
    budget: &Budget,
) -> Result<(f64, f64, f64), Error> {
    let mut measured = (0., 0., 0_f64);
    for (donors, created) in regions {
        if donors.is_empty() || created.is_empty() {
            continue;
        }
        let guide = RowSource::for_faces(source, &donors, budget)?;
        let output = source_triangles(phase, &created, budget)?;
        let gap = sampled_gap(output, &guide, budget)?;
        let target = budget.surface_tolerance * (guide.area / created.len() as f64).sqrt();
        measured.2 = measured
            .2
            .max(gap / (guide.area / donors.len() as f64).sqrt());
        if gap - target > measured.0 - measured.1 {
            (measured.0, measured.1) = (gap, target);
        }
    }
    Ok(measured)
}

pub(crate) fn fitted_face_width(
    ctx: &RegionContext,
    faces: &BTreeSet<usize>,
    count: usize,
    budget: &Budget,
) -> Result<f64, Error> {
    Ok((RowSource::for_faces(ctx, faces, budget)?.area / count as f64).sqrt())
}

fn coverage_samples(triangles: &[[Point; 3]]) -> impl Iterator<Item = Point> + '_ {
    // Neighboring triangles repeat their corners; measure each position once.
    let mut measured = HashSet::new();
    triangles
        .iter()
        .flat_map(|tri| {
            [
                tri[0],
                tri[1],
                tri[2],
                crate::vector::mean(tri.iter().copied()),
            ]
        })
        .filter(move |p| measured.insert(p.map(f32::to_bits)))
}

pub(crate) fn covers(
    layout: &Expanded,
    source: &RowSource,
    area: f64,
    budget: &Budget,
) -> Result<bool, Error> {
    Ok(layout_gap(layout, source, budget)?
        <= budget.surface_tolerance * (area / layout.input.2.len() as f64).sqrt())
}

pub(super) fn layout_gap(
    layout: &Expanded,
    source: &RowSource,
    budget: &Budget,
) -> Result<f64, Error> {
    sampled_gap(layout_triangles(layout), source, budget)
}

fn layout_triangles(layout: &Expanded) -> Vec<[Point; 3]> {
    polygon_triangles(&layout.input.1, &layout.input.2)
}

fn polygon_triangles(points: &[Point], faces: &[Vec<usize>]) -> Vec<[Point; 3]> {
    let mut triangles = Vec::new();
    for face in faces {
        let pts: Vec<_> = face.iter().map(|&v| points[v]).collect();
        for tri in crate::face_checks::triangles(&pts) {
            triangles.push(tri.map(|i| pts[i]));
        }
    }
    triangles
}

/// Whether any of `points` lies at least `limit` from the source, as [`sampled_gap`]
/// measures its coverage samples.
fn off_source(
    points: &[Point],
    source: &RowSource,
    limit: f64,
    budget: &Budget,
) -> Result<bool, Error> {
    for &p in points {
        if source.guide.gap(p, budget)? >= limit {
            return Ok(true);
        }
    }
    Ok(false)
}

fn sampled_gap(
    triangles: Vec<[Point; 3]>,
    source: &RowSource,
    budget: &Budget,
) -> Result<f64, Error> {
    let output = TriangleDistance::new(triangles.clone(), budget)?;
    let samples = source.samples(budget)?;
    let distance = |&p: &Point| output.gap(p, budget);
    let mut gap = if samples.len() >= 4096 && rayon::current_num_threads() > 1 {
        samples
            .par_iter()
            .with_min_len(256)
            .map(distance)
            .try_reduce(|| 0., |a, b| Ok(a.max(b)))?
    } else {
        samples
            .iter()
            .try_fold(0_f64, |a, p| distance(p).map(|d| a.max(d)))?
    };
    for p in coverage_samples(&triangles) {
        gap = gap.max(source.guide.gap(p, budget)?);
    }
    Ok(gap)
}

/// Lay axial sections onto the measured side surface, then turn inward across its end.
/// Every ring owns its stations once. Rim order carries through both regions.
#[allow(clippy::too_many_arguments)]
fn radial_sections(
    ctx: &RegionContext,
    ring: &[usize],
    members: &BTreeSet<usize>,
    vertices: &BTreeSet<usize>,
    center: Point,
    normal: Point,
    slot: i32,
    masks: &[u8],
    axes: &[usize],
    factor: Option<f64>,
    spacing: usize,
    relax: bool,
    budget: &Budget,
) -> Result<Option<(Expanded, Vec<i32>)>, Error> {
    use crate::vector::{add, mathutils_normalized, scale};
    let mut points: Vec<_> = ring.iter().map(|&v| ctx.point(v)).collect();
    let n = points.len();
    let radius = perimeter(&points) / std::f64::consts::TAU;
    if radius <= 0. {
        return Ok(None);
    }
    let height = |p| f64::from(dot(sub(p, center), normal));
    let tip = vertices
        .iter()
        .map(|&v| height(ctx.point(v)))
        .max_by(|a, b| a.abs().total_cmp(&b.abs()))
        .unwrap();
    let depth = tip.abs();
    if depth <= radius * 0.5 {
        return Ok(None);
    }
    let axis = scale(normal, tip.signum());
    let tips: Vec<_> = vertices
        .iter()
        .map(|&v| ctx.point(v))
        .filter(|&p| (height(p) - tip).abs() <= depth * 1e-5)
        .collect();
    let top = crate::vector::mean(tips.into_iter());
    let lean = sub(sub(top, center), scale(axis, depth));
    let directions: Vec<_> = points
        .iter()
        .map(|&p| {
            let d = sub(p, center);
            mathutils_normalized(sub(d, scale(axis, f64::from(dot(d, axis)))))
        })
        .collect();
    let reach = (vertices
        .iter()
        .map(|&v| length(ctx.point(v), center))
        .fold(0., f64::max)
        * 4.) as f32;
    let source = RowSource::for_faces(ctx, members, budget)?;
    let guide = &source.guide;
    let area = source.area;
    let target = factor.map_or_else(
        || area / (spacing as f64 * perimeter(&points) / n as f64).powi(2),
        |d| d * members.len() as f64,
    );
    let core = (n / 4) * (n / 2 - n / 4);
    if !target.is_finite() || target > 65536. || core > 65536 {
        return Ok(None);
    }
    let layers = ((target - core as f64) / n as f64).round().max(1.) as usize;
    let upper = (depth - 0.55 * radius).max(depth * 0.1);
    let side = ((layers as f64 * upper / (upper + radius)).round() as usize).clamp(1, layers);
    let mut stack = Vec::new();
    let mut faces = Vec::new();
    let mut last: Vec<_> = (0..n).collect();
    let mut profile = Vec::new();
    let mut mid = center;
    for j in 1..=layers {
        let start = points.len();
        if j <= side {
            let level = upper * j as f64 / side as f64;
            mid = add(center, add(scale(axis, level), scale(lean, level / depth)));
            profile.clear();
            for &direction in &directions {
                let origin = add(mid, scale(direction, f64::from(reach)));
                let Some(p) =
                    guide.ray_point(origin, scale(direction, -1.), reach, budget, &mut stack)?
                else {
                    return Ok(None);
                };
                profile.push(p);
                points.push(p);
            }
        } else {
            let t = (j - side) as f64 / ((layers - side) as f64 + (n / 4) as f64 / 2.);
            for &p in &profile {
                let origin = add(mix(p, mid, t), scale(axis, f64::from(reach)));
                let Some(q) =
                    guide.ray_point(origin, scale(axis, -1.), 2. * reach, budget, &mut stack)?
                else {
                    return Ok(None);
                };
                points.push(q);
            }
        }
        let row: Vec<_> = (start..start + n).collect();
        for i in 0..n {
            let k = (i + 1) % n;
            faces.push(vec![last[i], last[k], row[k], row[i]]);
        }
        last = row;
    }
    let start = points.len();
    let width = n / 4;
    let mirror = if masks.len() == 1 && [1, 2, 4].contains(&masks[0]) && width.is_multiple_of(2) {
        let axis = masks[0].trailing_zeros() as usize;
        let seam = (0..n)
            .min_by(|&a, &b| points[a][axis].abs().total_cmp(&points[b][axis].abs()))
            .unwrap();
        for i in 0..n {
            let mut p = points[i];
            p[axis] = -p[axis];
            if length(p, points[(n + 2 * seam - i) % n]) > crate::reflection::MIRROR_DISTANCE {
                return Ok(None);
            }
        }
        last.rotate_left((n + seam - width / 2) % n);
        Some((axis, seam))
    } else {
        None
    };
    let grid = cap(
        &last,
        last.len() / 4,
        &mut points,
        &mut faces,
        None,
        |_, _| Ok(()),
    )?;
    for p in &mut points[start..] {
        let origin = add(*p, scale(axis, f64::from(reach)));
        let Some(q) = guide.ray_point(origin, scale(axis, -1.), 2. * reach, budget, &mut stack)?
        else {
            return Ok(None);
        };
        *p = q;
    }
    if let Some((axis, seam)) = mirror {
        let mut pair = |a: usize, b: usize| {
            if a > b {
                return;
            }
            let mut q = points[b];
            q[axis] = -q[axis];
            points[a] = mix(points[a], q, 0.5);
            points[b] = points[a];
            points[b][axis] = -points[b][axis];
        };
        for base in (n..start).step_by(n) {
            for i in 0..n {
                pair(base + i, base + (n + 2 * seam - i) % n);
            }
        }
        for (i, &a) in grid.iter().enumerate() {
            if a >= start {
                pair(a, grid[i + width - 2 * (i % (width + 1))]);
            }
        }
    }
    let labels = vec![slot; faces.len()];
    verify(
        n,
        points,
        faces,
        labels,
        masks,
        axes,
        relax,
        &[],
        area,
        &source,
        budget,
    )
}

#[cfg(test)]
#[path = "../../tests/native_surface_rows.rs"]
mod tests;
