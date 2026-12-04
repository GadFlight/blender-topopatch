//! Redistribute complete face strips by physical area, retaining their shared contours.
use super::*;
use rayon::prelude::*;
#[path = "surface_bridge.rs"]
mod bridge;
#[path = "developed_layout.rs"]
mod developed;
#[path = "surface_inset.rs"]
mod inset;
#[path = "surface_grid.rs"]
mod surface_grid;
pub(crate) use developed::Developed;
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
    if grid && tris && disk.ring.len() % 2 == 1 {
        return odd_inset(disk, loops, masks, axes, relax, budget, None)
            .map(|(layout, loops, _)| (layout, loops));
    }
    match inset::build(disk, grid, loops, masks, axes, relax, budget) {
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
                .map(|layout| (layout, 0))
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
    // A denser fill can follow the contours of a source that already has triangles.
    // Retain their count and positions on the rim instead of searching for a new ear.
    if let Some(target) = wanted.filter(|&n| n > disk.faces.len() as f64)
        && disk
            .faces
            .iter()
            .all(|&f| matches!(disk.source.corners(f).len(), 3 | 4))
        && disk
            .faces
            .iter()
            .any(|&f| disk.source.corners(f).len() == 4)
        && !disk.all_quads()
        && let Some(layout) = refine_source_rows(
            &disk.source,
            &disk.faces,
            &disk.vertices,
            &disk.ring,
            masks,
            axes,
            relax,
            target,
            budget,
        )?
        && crate::region_context::untangle::layout_clear(
            &disk.source,
            &disk.ring,
            &disk.faces,
            &layout.input.1,
            &layout.input.2,
            budget,
        )?
    {
        return Ok((layout, 0, false));
    }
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
    let mut reason = None;
    let mut best: Option<(f64, Expanded, usize)> = None;
    let mut limited = false;
    let run = |k| -> Result<(Expanded, usize), Error> {
        budget.check()?;
        let triangle = vec![(k + n - 1) % n, k, (k + 1) % n];
        if !crate::face_checks::valid_indexed(&border, &triangle) {
            return Err(Error::Solve("A border triangle has zero area.", 0));
        }
        let place = |v: usize| if v < k { v } else { v + 1 };
        let mut points = border.clone();
        let mut faces: Vec<Vec<usize>> = Vec::new();
        let mut count = 0;
        if n > 3 {
            let inner;
            let fit = |layers, target| {
                inset::build_without(disk, layers, (masks, axes), relax, budget, k, target)
            };
            let result = if let Some(target) = wanted {
                let core = (target - 1.).max(1.);
                fit_inset_density(n - 1, core, |layers| {
                    fit(Some(layers), Some(core)).map(|v| v.0)
                })
                .map(|layout| (layout, 0))
            } else {
                fit(loops, None)
            };
            (inner, count) = result?;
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
        let (layout, _) = verified(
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
        Ok((layout, count))
    };
    for k in order {
        match run(k) {
            Ok((layout, count)) => {
                let miss = wanted.map_or(0., |n| (layout.input.2.len() as f64 - n).abs());
                if miss <= 0.5 {
                    return Ok((layout, count, false));
                }
                if best.as_ref().is_none_or(|&(old, ..)| miss < old) {
                    best = Some((miss, layout, count));
                }
            }
            Err(Error::Timeout) if best.is_some() => {
                limited = true;
                break;
            }
            Err(why @ Error::Solve(..)) => {
                reason.get_or_insert(why);
            }
            Err(error) => return Err(error),
        }
    }
    best.map(|(_, layout, count)| (layout, count, limited))
        .ok_or_else(|| {
            reason.unwrap_or(Error::Solve(
                "No odd-rim grid passed the checks on the original surface.",
                0,
            ))
        })
}
use crate::surface_projector::TriangleDistance;
use crate::vector::{distance, dot};
use std::collections::BTreeMap;
use std::sync::{Arc, Mutex};

struct Section {
    points: Vec<Point>,
    distance: f64,
}

fn mix(a: Point, b: Point, t: f64) -> Point {
    std::array::from_fn(|k| (f64::from(a[k]) * (1. - t) + f64::from(b[k]) * t) as f32)
}

fn along(row: &[Point], u: f64) -> Point {
    let x = u.rem_euclid(1.) * row.len() as f64;
    let i = x.floor() as usize;
    mix(row[i % row.len()], row[(i + 1) % row.len()], x.fract())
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

/// Refine the largest faces while retaining the existing edges, including the rim.
pub(super) fn face_insets(
    disk: &DiskInput,
    masks: &[u8],
    axes: &[usize],
    factor: f64,
    relax: bool,
    budget: &Budget,
) -> Result<Expanded, Error> {
    let target = (disk.faces.len() as f64 * factor).round_ties_even();
    if !target.is_finite() || target > 65_536. || !disk.all_quads() {
        return Err(Error::Solve(
            "Face insets need an all-quad source within the construction limit.",
            0,
        ));
    }
    let (points, faces) = quad_source(disk);
    let (points, faces) = inset_largest_faces(points, faces, target as usize, budget)?;
    let source = RowSource::shared(disk, budget)?;
    verified(
        disk.ring.len(),
        points,
        faces,
        Vec::new(),
        masks,
        axes,
        relax,
        &[],
        source.area,
        &source,
        budget,
    )
    .map(|v| v.0)
}

fn quad_source(disk: &DiskInput) -> (Vec<Point>, Vec<[usize; 4]>) {
    let mut vertices = disk.ring.clone();
    let rim: BTreeSet<_> = vertices.iter().copied().collect();
    vertices.extend(disk.vertices.difference(&rim).copied());
    let indices: BTreeMap<_, _> = vertices.iter().enumerate().map(|(i, &v)| (v, i)).collect();
    let points = vertices.iter().map(|&v| disk.source.point(v)).collect();
    let faces = disk
        .faces
        .iter()
        .map(|&row| {
            let corners = disk.source.corners(row);
            std::array::from_fn(|k| indices[&(corners[k] as usize)])
        })
        .collect();
    (points, faces)
}

fn inset_largest_faces(
    mut points: Vec<Point>,
    faces: Vec<[usize; 4]>,
    target: usize,
    budget: &Budget,
) -> Result<(Vec<Point>, Vec<Vec<usize>>), Error> {
    use std::{cmp::Reverse, collections::BinaryHeap};
    let key = |face: [usize; 4], sequence, points: &[Point]| {
        let area = crate::density_inset::newell_area(face.map(|v| points[v]).into_iter());
        (area.to_bits(), Reverse(sequence), face)
    };
    let mut queue = BinaryHeap::new();
    for (i, face) in faces.into_iter().enumerate() {
        budget.check()?;
        queue.push(key(face, i, &points));
    }
    let mut sequence = queue.len();
    while queue.len() + 2 < target && queue.len() + 4 <= 65_536 {
        budget.check()?;
        let (_, _, face) = queue
            .pop()
            .ok_or(Error::Solve("The patch has no source faces.", 0))?;
        let quad = face.map(|v| points[v]);
        let first = crate::tessellation::polygon_checked(&quad, &|| budget.check())?[0];
        let diagonal = if first[2] == 2 { [0, 2] } else { [1, 3] };
        let center = mix(quad[diagonal[0]], quad[diagonal[1]], 0.5);
        let start = points.len();
        // Scaling the corners about the source diagonal keeps the inset on the
        // same two triangles. A square splits into five equal-area quads.
        points.extend(quad.map(|p| mix(center, p, 0.2_f64.sqrt())));
        let inner = std::array::from_fn(|i| start + i);
        queue.push(key(inner, sequence, &points));
        sequence += 1;
        for i in 0..4 {
            let j = (i + 1) % 4;
            queue.push(key(
                [face[i], face[j], inner[j], inner[i]],
                sequence,
                &points,
            ));
            sequence += 1;
        }
    }
    let mut quads = queue.into_iter().collect::<Vec<_>>();
    quads.sort_unstable_by_key(|entry| entry.1.0);
    Ok((
        points,
        quads
            .into_iter()
            .map(|(_, _, face)| face.to_vec())
            .collect(),
    ))
}

/// Transfinite grid inside an even contour. Its corners and all edge samples are shared.
fn cap(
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
    let n = disk.ring.len();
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
    if deep || (factor.is_some_and(|d| d < 1.) && disk.faces.len() > n * n) {
        for by_shape in [false, true] {
            if let Some(result) = candidate(
                disk,
                slots,
                masks,
                axes,
                factor,
                spacing,
                relax,
                by_shape,
                &first,
                circumference,
                depth,
                deep,
                budget,
            )? {
                return Ok(Some(result));
            }
        }
    }
    if mixed {
        bridge::material_sections(disk, slots, masks, axes, factor, spacing, relax, budget)
    } else {
        if (factor.is_some()
            || (spacing == 1
                && !single_sheet(&disk.source, disk.ring.clone(), disk.faces.clone(), budget)?))
            && let Some(layout) =
                surface_grid::fit(disk, slots, masks, axes, factor, relax, true, None, budget)?
        {
            return Ok(Some(layout));
        }
        let radial = radial_sections(
            &disk.source,
            &disk.ring,
            &disk.faces,
            &disk.vertices,
            disk.center,
            disk.normal,
            slots.first().copied().unwrap_or(0),
            masks,
            axes,
            factor,
            spacing,
            relax,
            budget,
        )?;
        if radial.is_some() {
            return Ok(radial);
        }
        let n = disk.ring.len();
        if (n / 4).saturating_mul(n / 2 - n / 4) > 65536 {
            return Ok(None);
        }
        let wanted = disk.faces.len() as f64 * factor.unwrap_or(1. / (spacing as f64).powi(2));
        let labelled = |layout: Expanded| {
            let labels = vec![slots.first().copied().unwrap_or(0); layout.input.2.len()];
            (layout, labels)
        };
        let started = std::time::Instant::now();
        let inset = |budget: &Budget| {
            let inset =
                inset_density_layout(disk, masks, axes, relax, wanted, budget, factor.is_some());
            if std::env::var_os("TOPOPATCH_TRACE_FILL_WORKFLOW").is_some() {
                eprintln!(
                    "fill rows inset checked={} elapsed_ms={:.3}",
                    inset.is_ok(),
                    started.elapsed().as_secs_f64() * 1000.
                );
            }
            inset
        };
        // An all-quad source can also change its existing quads toward the target: coarsen
        // them for a reduction, refine their rows for an increase. That alternative runs
        // alongside the inset and is used when the inset fails or is cut short.
        if !disk.all_quads() || wanted == disk.faces.len() as f64 {
            return Ok(Some(labelled(inset(budget)?)));
        }
        let reduction = wanted < disk.faces.len() as f64;
        let alternative = |budget: &Budget| -> Result<Option<(Expanded, Vec<i32>)>, Error> {
            if reduction {
                coarsen_source_quads(
                    disk,
                    slots,
                    masks,
                    axes,
                    relax,
                    wanted,
                    factor.is_some(),
                    budget,
                )
            } else {
                Ok(refine_source_rows(
                    &disk.source,
                    &disk.faces,
                    &disk.vertices,
                    &disk.ring,
                    masks,
                    axes,
                    relax,
                    wanted,
                    budget,
                )?
                .map(labelled))
            }
        };
        let (inset, alternative) = crate::budget::prefer(
            budget,
            inset,
            |inset| matches!(inset, Err(Error::Solve(..) | Error::Timeout)),
            alternative,
            |alternative| matches!(alternative, Ok(Some(_))),
        );
        match (inset, alternative) {
            (Ok(layout), _) => Ok(Some(labelled(layout))),
            (Err(_), Some(Ok(Some(changed)))) => Ok(Some(changed)),
            // An increase whose inset was refused offers only its changed rows.
            (Err(Error::Solve(..)), Some(Ok(None))) if !reduction => Ok(None),
            (Err(reason), Some(Ok(None) | Err(Error::Timeout)) | None) => Err(reason),
            (Err(_), Some(Err(error))) => Err(error),
        }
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
    fit_inset_density(disk.ring.len(), wanted, |layers| {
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
    })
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
pub(super) fn refine_source_rows(
    ctx: &RegionContext,
    members: &BTreeSet<usize>,
    member_vertices: &BTreeSet<usize>,
    rim: &[usize],
    masks: &[u8],
    axes: &[usize],
    relax: bool,
    wanted: f64,
    budget: &Budget,
) -> Result<Option<Expanded>, Error> {
    let mut vertices = rim.to_vec();
    let boundary: BTreeSet<_> = vertices.iter().copied().collect();
    vertices.extend(member_vertices.iter().filter(|v| !boundary.contains(v)));
    let indices: BTreeMap<_, _> = vertices.iter().enumerate().map(|(i, &v)| (v, i)).collect();
    let original: Vec<_> = vertices.iter().map(|&v| ctx.point(v)).collect();
    let mut polygons = Vec::new();
    let mut neighbors = vec![Vec::new(); vertices.len()];
    for &face in members {
        budget.check()?;
        let corners = ctx.corners(face);
        let polygon: Vec<_> = corners.iter().map(|&v| indices[&(v as usize)]).collect();
        for (&a, &b) in polygon.iter().zip(polygon.iter().cycle().skip(1)) {
            neighbors[a].push(b);
            neighbors[b].push(a);
        }
        polygons.push(polygon);
    }
    let mut depth = vec![usize::MAX; vertices.len()];
    depth[..rim.len()].fill(0);
    let mut queue: std::collections::VecDeque<_> = (0..rim.len()).collect();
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
    for polygon in &polygons {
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
        let (points, mut faces) =
            insert_surface_rows(&original, &polygons, &depth, &active, budget)?;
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
    let source = RowSource::for_faces(ctx, members, budget)?;
    Ok(verify(
        rim.len(),
        points,
        faces,
        Vec::new(),
        masks,
        axes,
        relax,
        &[],
        source.area,
        &source,
        budget,
    )?
    .map(|(layout, _)| layout))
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

/// Step the face count down inside the source's own quads: merge the two ends of one
/// quad diagonal, which removes that quad and leaves every other vertex in place. The
/// rim never moves. Each round applies the best-ranked collapses whose neighborhoods
/// do not overlap, so their admission tests stay independent.
#[allow(clippy::too_many_arguments)]
pub(super) fn coarsen_source_quads(
    disk: &DiskInput,
    slots: &[i32],
    masks: &[u8],
    axes: &[usize],
    relax: bool,
    wanted: f64,
    retain_partial: bool,
    budget: &Budget,
) -> Result<Option<(Expanded, Vec<i32>)>, Error> {
    let n = disk.ring.len();
    let mut vertices = disk.ring.clone();
    let boundary: BTreeSet<_> = vertices.iter().copied().collect();
    vertices.extend(disk.vertices.iter().filter(|v| !boundary.contains(v)));
    let indices: BTreeMap<_, _> = vertices.iter().enumerate().map(|(i, &v)| (v, i)).collect();
    let mut points: Vec<_> = vertices.iter().map(|&v| disk.source.point(v)).collect();
    let mut quads: Vec<Option<[usize; 4]>> = Vec::with_capacity(disk.faces.len());
    for &face in &disk.faces {
        let corners = disk.source.corners(face);
        if corners.len() != 4 {
            return Ok(None);
        }
        quads.push(Some(std::array::from_fn(|i| {
            indices[&(corners[i] as usize)]
        })));
    }
    let mut alive = quads.len();
    let remove = (alive as f64 - wanted).round_ties_even();
    if remove < 1. {
        return Ok(None);
    }
    // A quad disk with n rim edges has at least n/2-1 faces.
    let remove = (remove as usize).min(alive.saturating_sub((n / 2).max(2) - 1));
    let target = alive - remove;
    let total = points.len();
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
    let source = RowSource::shared(disk, budget)?;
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
                ranked.push((after - before, span, f, d));
            }
        }
        ranked.sort_by(|x, y| {
            x.0.cmp(&y.0)
                .then(x.1.total_cmp(&y.1))
                .then((x.2, x.3).cmp(&(y.2, y.3)))
        });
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
        'ranked: for (_, _, f, d) in ranked {
            if alive == target {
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
            // Overlapping neighborhoods would make one merge change another's test.
            let mut owner = BTreeMap::new();
            for &(v, g) in &around {
                if *owner.entry(v).or_insert(g) != g {
                    continue 'ranked;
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
            let sound = moved.iter().all(|(_, quad)| {
                let mut face = quad.to_vec();
                crate::face_checks::valid_indexed(&points, &face) || {
                    face.rotate_left(1);
                    crate::face_checks::valid_indexed(&points, &face)
                }
            });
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
    while alive < disk.faces.len() {
        budget.check()?;
        let mut ids = vec![usize::MAX; points.len()];
        let mut kept_points = points[..n].to_vec();
        let mut faces = Vec::with_capacity(alive);
        for (v, id) in ids[..n].iter_mut().enumerate() {
            *id = v;
        }
        for quad in quads.iter().flatten() {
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
        let labels = vec![slots.first().copied().unwrap_or(0); faces.len()];
        if let Some(fitted) = verify(
            n,
            kept_points,
            faces,
            labels,
            masks,
            axes,
            relax,
            &[],
            source.area,
            &source,
            budget,
        )? {
            return Ok(Some(fitted));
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

/// Partition a swept region at its terminal support plane. The disk and adjoining band
/// share the actual interface edges even when their interiors were triangulated separately.
fn end_faces(disk: &DiskInput, depth: f64, budget: &Budget) -> Result<BTreeSet<usize>, Error> {
    let height = |v| f64::from(dot(sub(disk.source.point(v), disk.center), disk.normal));
    let tip = disk
        .vertices
        .iter()
        .map(|&v| height(v))
        .max_by(|a, b| a.abs().total_cmp(&b.abs()))
        .unwrap();
    let mut end = BTreeSet::new();
    for &f in &disk.faces {
        budget.check()?;
        if disk
            .source
            .corners(f)
            .iter()
            .all(|&v| (height(v as usize) - tip).abs() <= depth * 1e-5)
        {
            end.insert(f);
        }
    }
    Ok(end)
}

/// The source's own face strips from the rim inward: one measured contour per strip.
/// Nothing here depends on the requested density, so Density trials share one result.
struct Peel {
    sections: Vec<Section>,
    /// Material slot and physical area of the strip between consecutive sections.
    bands: Vec<(i32, f64)>,
    anchors: Vec<usize>,
    /// Source faces inside the last contour, with their material slots.
    remaining: Vec<(usize, i32)>,
    /// The last contour's source vertices.
    original: Vec<usize>,
    single: bool,
    core_count: usize,
}

fn peel(
    disk: &DiskInput,
    slots: &[i32],
    by_shape: bool,
    deep: bool,
    depth: f64,
    budget: &Budget,
) -> Result<Option<Peel>, Error> {
    let n = disk.ring.len();
    let ctx = &disk.source;
    let points_of = |ring: &[usize]| ring.iter().map(|&v| ctx.point(v)).collect::<Vec<_>>();
    let first = points_of(&disk.ring);
    let labels: BTreeMap<_, _> = disk
        .faces
        .iter()
        .copied()
        .zip(slots.iter().copied())
        .collect();
    let slot = |f: usize| labels.get(&f).copied().unwrap_or(0);
    let mut original = disk.ring.clone();
    let mut remaining = disk.faces.clone();
    let mut edges = disk.barriers.clone();
    let mut sections = vec![Section {
        points: first,
        distance: 0.,
    }];
    let mut bands = Vec::new();
    let mut anchors = vec![0];
    let mut previous_steps: Vec<[f64; 3]> = Vec::new();
    let end = if by_shape {
        let end = end_faces(disk, depth, budget)?;
        if end.is_empty()
            || end.len() == remaining.len()
            || end.iter().any(|&f| slot(f) != slot(*end.first().unwrap()))
        {
            return Ok(None);
        }
        Some(end)
    } else {
        None
    };
    while !remaining.is_empty() {
        budget.check()?;
        if end.as_ref() == Some(&remaining) {
            break;
        }
        let cut: BTreeSet<_> = if let Some(end) = &end {
            remaining.difference(end).copied().collect()
        } else {
            edges
                .iter()
                .flat_map(|&e| ctx.linked(e))
                .map(|&f| f as usize)
                .filter(|f| remaining.contains(f))
                .collect()
        };
        if cut.is_empty() || cut.len() == remaining.len() {
            break;
        }
        let label = slot(*cut.first().unwrap());
        if cut.iter().any(|&f| slot(f) != label) {
            break;
        }
        let next: BTreeSet<_> = cut
            .iter()
            .flat_map(|&f| ctx.face_edges(f))
            .map(|&e| e as usize)
            .filter(|&e| {
                ctx.linked(e)
                    .iter()
                    .any(|&f| remaining.contains(&(f as usize)) && !cut.contains(&(f as usize)))
            })
            .collect();
        let (mut loops, branches) =
            crate::region_context::boundary::trace(&ctx.mesh.topology, &next);
        if loops.len() != 1 || !branches.is_empty() {
            break;
        }
        let mut ring = loops.pop().unwrap();
        // A shrinking perimeter across an existing quad grid marks the start of
        // its core. Preserve its row junctions instead of rebuilding them as strips.
        if !bands.is_empty()
            && ring.len() != original.len()
            && remaining.iter().all(|&f| ctx.corners(f).len() == 4)
        {
            break;
        }
        let old: BTreeSet<_> = original.iter().copied().collect();
        let inside: BTreeSet<_> = ring.iter().copied().collect();
        if ring.len() < 4
            || !ring.len().is_multiple_of(2)
            || !old.is_disjoint(&inside)
            || !by_shape
                && cut.iter().any(|&f| {
                    ctx.corners(f)
                        .iter()
                        .any(|&v| !old.contains(&(v as usize)) && !inside.contains(&(v as usize)))
                })
        {
            break;
        }
        let follows = ctx
            .linked(*next.first().unwrap())
            .iter()
            .map(|&f| f as usize)
            .filter(|f| remaining.contains(f) && !cut.contains(f))
            .any(|f| {
                let face = ctx.corners(f);
                ring.iter()
                    .zip(ring.iter().cycle().skip(1))
                    .any(|(&a, &b)| {
                        face.iter()
                            .zip(face.iter().cycle().skip(1))
                            .any(|(&u, &v)| a == u as usize && b == v as usize)
                    })
            });
        if !follows {
            ring.reverse();
        }
        let last = &sections.last().unwrap().points;
        let current = points_of(&ring);
        let samples = last.len().min(32);
        let linked = if !by_shape && ring.len() == original.len() {
            let candidates: Vec<_> = cut
                .iter()
                .flat_map(|&f| ctx.face_edges(f))
                .filter_map(|&e| {
                    let [a, b] = ctx.ends(e as usize);
                    if a == original[0] && inside.contains(&b) {
                        Some(b)
                    } else if b == original[0] && inside.contains(&a) {
                        Some(a)
                    } else {
                        None
                    }
                })
                .collect::<BTreeSet<_>>()
                .into_iter()
                .collect();
            (candidates.len() == 1)
                .then(|| ring.iter().position(|v| v == &candidates[0]))
                .flatten()
        } else {
            None
        };
        let start = linked.unwrap_or_else(|| {
            (0..ring.len())
                .min_by(|&a, &b| {
                    let cost = |i: usize| {
                        (0..samples)
                            .map(|j| {
                                let u = j as f64 / samples as f64;
                                length(
                                    along(last, u),
                                    along(&current, u + i as f64 / ring.len() as f64),
                                )
                                .powi(2)
                            })
                            .sum::<f64>()
                    };
                    cost(a).total_cmp(&cost(b))
                })
                .unwrap()
        });
        ring.rotate_left(start);
        let current = points_of(&ring);
        let mut steps = Vec::with_capacity(last.len());
        let mut travel = 0.;
        for (j, &p) in last.iter().enumerate() {
            let q = along(&current, j as f64 / last.len() as f64);
            travel += length(p, q);
            steps.push(std::array::from_fn(|k| f64::from(q[k]) - f64::from(p[k])));
        }
        travel /= last.len() as f64;
        if travel == 0. {
            break;
        }
        let area = 0.5 * (perimeter(last) + perimeter(&current)) * travel;
        let index = sections.len() - 1;
        let turned = previous_steps.len() == steps.len()
            && previous_steps
                .iter()
                .zip(&steps)
                .filter(|(a, b)| dot(**a, **b) < 0.8 * (dot(**a, **a) * dot(**b, **b)).sqrt())
                .count()
                * 2
                >= steps.len();
        if index > 0
            && (turned
                || bands.last().is_some_and(|&(s, _)| s != label)
                || sections[index - 1].points.len() != last.len()
                || current.len() != last.len())
            && anchors.last() != Some(&index)
        {
            anchors.push(index);
        }
        bands.push((label, area));
        previous_steps = steps;
        sections.push(Section {
            points: current,
            distance: sections[index].distance + travel,
        });
        for f in cut {
            remaining.remove(&f);
        }
        original = ring;
        edges = next;
    }
    if bands.is_empty() || (!deep && bands.len() < n) {
        return Ok(None);
    }
    anchors.push(bands.len());
    let single = remaining.len() == 1 || by_shape;
    if !by_shape && single && ctx.corners(*remaining.first().unwrap()).len() != original.len() {
        return Ok(None);
    }
    if !single && remaining.iter().any(|&f| ctx.corners(f).len() != 4) {
        return Ok(None);
    }
    let k = original.len();
    let core_count = if single {
        (k / 4) * (k / 2 - k / 4)
    } else {
        remaining.len()
    };
    // A density factor leaves the generated cap out of `requested`; bound it here.
    if single && core_count > 65536 {
        return Ok(None);
    }
    Ok(Some(Peel {
        sections,
        bands,
        anchors,
        remaining: remaining.into_iter().map(|f| (f, slot(f))).collect(),
        original,
        single,
        core_count,
    }))
}

#[allow(clippy::too_many_arguments)]
fn candidate(
    disk: &DiskInput,
    slots: &[i32],
    masks: &[u8],
    axes: &[usize],
    factor: Option<f64>,
    spacing: usize,
    relax: bool,
    by_shape: bool,
    first: &[Point],
    circumference: f64,
    depth: f64,
    deep: bool,
    budget: &Budget,
) -> Result<Option<(Expanded, Vec<i32>)>, Error> {
    let n = disk.ring.len();
    let ctx = &disk.source;
    let key = (
        disk.ring.clone(),
        disk.faces.iter().copied().collect(),
        slots.to_vec(),
        by_shape,
        disk.center.map(f32::to_bits),
        disk.normal.map(f32::to_bits),
    );
    let Some(peel) = retained(&ctx.row_cache.peels, key, || {
        Ok(peel(disk, slots, by_shape, deep, depth, budget)?.map(Arc::new))
    })?
    else {
        return Ok(None);
    };
    let (sections, bands) = (&peel.sections, &peel.bands);
    let (single, core_count) = (peel.single, peel.core_count);
    let mut anchors = peel.anchors.clone();
    let area = bands.iter().map(|&(_, a)| a).sum::<f64>();
    let requested = factor.map_or_else(
        || core_count as f64 + area / (spacing as f64 * circumference / n as f64).powi(2),
        |d| disk.faces.len() as f64 * d,
    );
    if !requested.is_finite() || requested > 65536. {
        return Ok(None);
    }
    // Keep a measured source contour wherever skipping it would straighten a bend.
    let deviation = 0.2 * (area / requested.max(1.)).sqrt();
    let mut spans: Vec<_> = anchors.windows(2).map(|w| (w[0], w[1])).collect();
    while let Some((a, b)) = spans.pop() {
        budget.check()?;
        if b <= a + 1 || sections[a].points.len() != sections[b].points.len() {
            continue;
        }
        let mut worst = (deviation, 0);
        for j in a + 1..b {
            let f = (sections[j].distance - sections[a].distance)
                / (sections[b].distance - sections[a].distance);
            for ((&p, &q), &r) in sections[a]
                .points
                .iter()
                .zip(&sections[b].points)
                .zip(&sections[j].points)
            {
                let d = length(mix(p, q, f), r);
                if d > worst.0 {
                    worst = (d, j);
                }
            }
        }
        if worst.1 != 0 {
            anchors.push(worst.1);
            spans.extend([(a, worst.1), (worst.1, b)]);
        }
    }
    anchors.sort_unstable();
    let mut points = first.to_vec();
    let mut faces = Vec::new();
    let mut materials = Vec::new();
    let mut fixed = Vec::new();
    let mut lower: Vec<usize> = (0..n).collect();
    for interval in anchors.windows(2) {
        let (a, b) = (interval[0], interval[1]);
        let upper: Vec<_> = (points.len()..points.len() + sections[b].points.len()).collect();
        points.extend_from_slice(&sections[b].points);
        fixed.extend_from_slice(&upper);
        let share = bands[a..b].iter().map(|&(_, s)| s).sum::<f64>() / area;
        let height = (((requested - core_count as f64) * share / upper.len() as f64).round()
            as usize)
            .max(1);
        let (uv, polys, _) = match crate::band_build::sector_layout(
            lower.len(),
            upper.len(),
            height,
            0,
            true,
            None,
            budget,
        ) {
            Ok(v) => v,
            Err(Error::Solve(..)) => return Ok(None),
            Err(e) => return Err(e),
        };
        let mut ids = Vec::with_capacity(uv.len());
        for (lo, hi, v) in uv {
            if v == 0. {
                ids.push(lower[(lo * lower.len() as f64).round() as usize % lower.len()]);
                continue;
            }
            if v == 1. {
                ids.push(upper[(hi * upper.len() as f64).round() as usize % upper.len()]);
                continue;
            }
            let distance = sections[a].distance * (1. - v) + sections[b].distance * v;
            let j = a + sections[a..b]
                .partition_point(|s| s.distance <= distance)
                .saturating_sub(1);
            let t = (distance - sections[j].distance)
                / (sections[j + 1].distance - sections[j].distance);
            let u = lo * (1. - v) + hi * v;
            ids.push(points.len());
            points.push(mix(
                along(&sections[j].points, u),
                along(&sections[j + 1].points, u),
                t,
            ));
        }
        for f in polys {
            faces.push(f.iter().map(|&i| ids[i]).collect());
            materials.push(bands[a].0);
        }
        lower = upper;
    }
    if single {
        let _ = cap(
            &lower,
            lower.len() / 4,
            &mut points,
            &mut faces,
            None,
            |_, _| Ok(()),
        )?;
        materials.resize(faces.len(), peel.remaining[0].1);
    } else {
        let mut ids: BTreeMap<_, _> = peel.original.iter().copied().zip(lower).collect();
        for &(f, slot) in &peel.remaining {
            faces.push(
                ctx.corners(f)
                    .iter()
                    .map(|&v| {
                        *ids.entry(v as usize).or_insert_with(|| {
                            points.push(ctx.point(v as usize));
                            points.len() - 1
                        })
                    })
                    .collect(),
            );
            materials.push(slot);
        }
    }
    // Align strip templates to the oriented source rim before joining the core.
    let strip_faces = faces.len() - core_count;
    if faces[..strip_faces].iter().any(|f| {
        f.iter()
            .zip(f.iter().cycle().skip(1))
            .any(|(&a, &b)| a == 1 && b == 0)
    }) {
        for f in &mut faces[..strip_faces] {
            f.reverse();
        }
    }
    let source = RowSource::shared(disk, budget)?;
    verify(
        n, points, faces, materials, masks, axes, relax, &fixed, area, &source, budget,
    )
}

/// Triangulated source faces with their distance index.
pub(super) struct RowSource {
    triangles: Vec<[Point; 3]>,
    guide: TriangleDistance,
    area: f64,
    samples: std::sync::OnceLock<Vec<Point>>,
}
impl RowSource {
    fn new(ctx: &RegionContext, members: &BTreeSet<usize>, budget: &Budget) -> Result<Self, Error> {
        Self::from_triangles(source_triangles(ctx, members, budget)?, budget)
    }
    fn from_triangles(triangles: Vec<[Point; 3]>, budget: &Budget) -> Result<Self, Error> {
        let guide = TriangleDistance::new(triangles.clone(), budget)?;
        let area = area(&triangles);
        Ok(Self {
            triangles,
            guide,
            area,
            samples: Default::default(),
        })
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
    /// The whole disk's source, built once for every disk over the same faces.
    fn shared(disk: &DiskInput, budget: &Budget) -> Result<Arc<Self>, Error> {
        Self::for_faces(&disk.source, &disk.faces, budget)
    }
    fn for_faces(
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

/// Preserve the rim layout in its working plane and find its height on selected triangles.
pub(crate) fn fit_connectivity(
    ctx: &RegionContext,
    ring: Vec<usize>,
    members: BTreeSet<usize>,
    faces: Vec<Vec<usize>>,
    template: Vec<Point>,
    budget: &Budget,
) -> Result<Expanded, Error> {
    let n = ring.len();
    let count = template.len();
    if n < 3
        || count < n
        || count > faces.iter().map(Vec::len).sum()
        || ring.iter().any(|&v| v >= ctx.flags.hidden_vertices.len())
        || members.is_empty()
        || members.iter().any(|&f| f >= ctx.flags.hidden_faces.len())
        || faces
            .iter()
            .any(|f| !(3..=4).contains(&f.len()) || f.iter().any(|&v| v >= count))
    {
        return Err(Error::Invalid("Invalid surface connectivity"));
    }
    let source = RowSource::for_faces(ctx, &members, budget)?;
    let mut points: Vec<_> = ring.iter().map(|&v| ctx.point(v)).collect();
    let (center, normal) = crate::circle_relax::raw_plane(&points, &ring)
        .map_err(|_| Error::Solve("No layout plane for this rim.", 0))?;
    let reach = source
        .triangles
        .iter()
        .flatten()
        .map(|&p| length(p, center))
        .fold(0., f64::max) as f32
        * 2.;
    let mut stack = Vec::new();
    for &p in &template[n..] {
        let mut best = None;
        for direction in [normal, normal.map(|v| -v)] {
            if let Some(hit) = source
                .guide
                .ray_point(p, direction, reach, budget, &mut stack)?
                && best.is_none_or(|old| length(hit, p) < length(old, p))
            {
                best = Some(hit);
            }
        }
        if best.is_none() {
            let (hit, _, dist) = source.guide.nearest(p, budget)?;
            if dist <= f64::from(reach) * 1e-6 {
                best = Some(hit);
            }
        }
        points.push(best.ok_or(Error::Solve(
            "A layout vertex falls outside the selected surface.",
            0,
        ))?);
    }
    verified(
        n,
        points,
        faces,
        Vec::new(),
        &[],
        &[],
        false,
        &[],
        source.area,
        &source,
        budget,
    )
    .map(|v| v.0)
}

type PeelKey = (Vec<usize>, Vec<usize>, Vec<i32>, bool, [u32; 3], [u32; 3]);
type DevelopedKey = (Vec<usize>, Vec<usize>);
/// Density-independent surface-row preparation for the disks of one coordinate phase.
/// Density trials and recovery candidates prepare a new disk per target over the same faces.
#[derive(Default)]
pub(crate) struct RowCache {
    grids: Mutex<Vec<(surface_grid::Key, Arc<surface_grid::Map>)>>,
    peels: Mutex<Vec<(PeelKey, Option<Arc<Peel>>)>>,
    sources: Mutex<Vec<(Vec<usize>, Arc<RowSource>)>>,
    developed: Mutex<Vec<(DevelopedKey, Arc<Developed>)>>,
    /// Ring counts whose every grid core was refused. The refusal does not depend on
    /// the requested face count, so later Density targets skip the same enumeration.
    inset_refusals: Mutex<Vec<(InsetKey, Error)>>,
    /// Individually refused cores survive an interrupted comparison.
    inset_trials: Mutex<Vec<(InsetKey, Arc<Mutex<InsetTrials>>)>>,
}
type InsetKey = (
    Vec<usize>,
    Vec<usize>,
    Vec<u8>,
    Vec<usize>,
    bool,
    usize,
    u64,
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
    check_cells(
        &points,
        &mut faces,
        "A generated face is concave or has no area on the original surface.",
    )?;
    let seam = crate::work_queue::Seam::new(axes.to_vec(), crate::reflection::MIRROR_DISTANCE)?;
    if !seam.admits(&points, &faces) {
        return Err(Error::Solve(
            crate::errors::reason::CROSSES_SEAM,
            crate::errors::reason::SEAM_CROSSING,
        ));
    }
    if !crate::band_intersection::valid(&points, &faces, budget)? {
        return Err(Error::Solve("Two faces in the surface rows intersect.", 0));
    }
    let doubles = points.iter().map(|p| p.map(f64::from)).collect::<Vec<_>>();
    if crate::reflection::maps(
        &doubles,
        &faces,
        masks,
        crate::reflection::MIRROR_DISTANCE,
        budget.remaining(),
    )?
    .is_none()
        && crate::reflection::maps(&doubles, &faces, masks, 0., budget.remaining())?.is_none()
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
        && covers(&fitted, source, area, budget)?
    {
        return Ok((fitted, materials));
    }
    if !covers(&layout, source, area, budget)? {
        return Err(Error::Solve(
            crate::errors::reason::SPANS_TOO_FAR,
            crate::errors::reason::SURFACE_SPAN,
        ));
    }
    Ok((layout, materials))
}

pub(super) fn covers_disk(
    disk: &DiskInput,
    layout: &Expanded,
    budget: &Budget,
) -> Result<bool, Error> {
    let source = RowSource::shared(disk, budget)?;
    covers(layout, &source, source.area, budget)
}

pub(crate) fn covers_region(
    ctx: &RegionContext,
    faces: &BTreeSet<usize>,
    layout: &Expanded,
    budget: &Budget,
) -> Result<bool, Error> {
    let source = RowSource::for_faces(ctx, faces, budget)?;
    covers(layout, &source, source.area, budget)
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

fn covers(
    layout: &Expanded,
    source: &RowSource,
    area: f64,
    budget: &Budget,
) -> Result<bool, Error> {
    let mut triangles = Vec::new();
    for face in &layout.input.2 {
        let pts: Vec<_> = face.iter().map(|&v| layout.input.1[v]).collect();
        for tri in crate::face_checks::triangles(&pts) {
            triangles.push(tri.map(|i| pts[i]));
        }
    }
    let output = TriangleDistance::new(triangles.clone(), budget)?;
    let tolerance = budget.surface_tolerance * (area / layout.input.2.len() as f64).sqrt();
    let samples = source.samples(budget)?;
    let breach = |&point: &Point| match output.nearest(point, budget) {
        Ok((_, _, distance)) => (distance > tolerance).then_some(Ok(false)),
        Err(error) => Some(Err(error)),
    };
    // Keep the first refusal in sample order while checking independent points.
    let failed = if samples.len() >= 4096 && rayon::current_num_threads() > 1 {
        samples.par_iter().with_min_len(256).find_map_first(breach)
    } else {
        samples.iter().find_map(breach)
    };
    if let Some(result) = failed {
        return result;
    }
    for point in coverage_samples(&triangles) {
        if source.guide.nearest(point, budget)?.2 > tolerance {
            return Ok(false);
        }
    }
    Ok(true)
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
