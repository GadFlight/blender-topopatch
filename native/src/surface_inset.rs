// SPDX-License-Identifier: CC0-1.0
//! Concentric rows sampled on 3D spokes with midpoints fitted to the selected surface.
use super::*;

type Spoke = (Vec<Point>, Vec<f64>);

fn path_point(path: &[Point], lengths: &[f64], t: f64) -> Point {
    let i = lengths.partition_point(|&d| d < t).clamp(1, path.len() - 1);
    mix(
        path[i - 1],
        path[i],
        (t - lengths[i - 1]) / (lengths[i] - lengths[i - 1]).max(1e-30),
    )
}

/// Minimize the larger sampled chord error on either side of each row. Bound
/// travel to a fraction of one row so a bend cannot consume several neighbors.
fn fitted_stations(
    path: &[Point],
    lengths: &[f64],
    count: usize,
    budget: &Budget,
) -> Result<Vec<f64>, Error> {
    let last = *lengths.last().unwrap();
    let spacing = last / (count + 1) as f64;
    let mut rows: Vec<_> = (0..count + 2).map(|i| spacing * i as f64).collect();
    rows[count + 1] = last;
    let gap = |a, b| {
        let pa = path_point(path, lengths, a);
        let pb = path_point(path, lengths, b);
        let chord = sub(pb, pa);
        let squared = dot(chord, chord);
        let first = lengths.partition_point(|&t| t < a);
        let end = lengths.partition_point(|&t| t < b);
        path[first..end]
            .iter()
            .map(|&p| {
                let u = if squared > 0. {
                    (dot(sub(p, pa), chord) / squared).clamp(0., 1.)
                } else {
                    0.
                };
                let delta = sub(p, mix(pa, pb, f64::from(u)));
                f64::from(dot(delta, delta))
            })
            .fold(0., f64::max)
    };
    for reverse in [false, true] {
        for step in 1..=count {
            if step % 64 == 1 {
                budget.check()?;
            }
            let i = if reverse { count + 1 - step } else { step };
            let (a, t, b) = (rows[i - 1], rows[i], rows[i + 1]);
            let mut best = gap(a, t).max(gap(t, b));
            for &q in &lengths[1..lengths.len() - 1] {
                if (q - spacing * i as f64).abs() > 0.75 * spacing || q <= a || q >= b {
                    continue;
                }
                let error = gap(a, q).max(gap(q, b));
                if error + last * last * 1e-12 < best {
                    rows[i] = q;
                    best = error;
                }
            }
        }
    }
    Ok(rows)
}

fn section_spokes(
    spokes: &[Spoke],
    axis: Point,
    pole: Point,
    source: &RowSource,
    budget: &Budget,
) -> Result<Option<Vec<Spoke>>, Error> {
    let mut result = Vec::with_capacity(spokes.len());
    let mut stack = Vec::new();
    for (old, _) in spokes {
        let mut path = vec![old[0]];
        for k in 1..32 {
            let sample = mix(old[0], pole, k as f64 / 32.);
            let mut best = None;
            for direction in [axis, axis.map(|v| -v)] {
                if let Some(hit) =
                    source
                        .guide
                        .ray_point(sample, direction, f32::MAX, budget, &mut stack)?
                    && best.is_none_or(|p| length(hit, sample) < length(p, sample))
                {
                    best = Some(hit);
                }
            }
            let Some(hit) = best else { return Ok(None) };
            path.push(hit);
        }
        path.push(pole);
        let mut lengths = vec![0.];
        for w in path.windows(2) {
            lengths.push(lengths.last().unwrap() + length(w[0], w[1]));
        }
        result.push((path, lengths));
    }
    Ok(Some(result))
}

/// Intersect the rim's wall generators with the plane at the pole. Sampling the
/// wall tangent planes leaves the new rings independent of source edge spacing.
fn cap_ring(
    border: &[Point],
    pole: Point,
    source: &RowSource,
    budget: &Budget,
) -> Result<Option<Vec<Point>>, Error> {
    use crate::vector::{cross, mathutils_normalized};
    let normal = |p| -> Result<Point, Error> {
        let (_, tri, _) = source.guide.nearest(p, budget)?;
        let [a, b, c] = source.triangles[tri[0] / 3];
        Ok(mathutils_normalized(cross(sub(b, a), sub(c, a))))
    };
    let cap = normal(pole)?;
    let mut walls = Vec::with_capacity(border.len());
    for (i, &p) in border.iter().enumerate() {
        walls.push(normal(mix(p, border[(i + 1) % border.len()], 0.5))?);
    }
    let axis = walls
        .iter()
        .map(|&w| cross(walls[0], w))
        .max_by(|a, b| dot(*a, *a).total_cmp(&dot(*b, *b)))
        .unwrap();
    let axis = mathutils_normalized(axis);
    let slope = dot(axis, cap);
    if slope.abs() < 0.01 || walls.iter().any(|&w| dot(axis, w).abs() > 0.001) {
        return Ok(None);
    }
    let epsilon = source.area.sqrt() * 1e-5;
    let mut ring = Vec::with_capacity(border.len());
    for &p in border {
        let t = dot(sub(pole, p), cap) / slope;
        let q = std::array::from_fn(|k| p[k] + t * axis[k]);
        if f64::from(t.abs()) <= epsilon || source.guide.gap(q, budget)? > epsilon {
            return Ok(None);
        }
        ring.push(q);
    }
    Ok(Some(ring))
}

pub(in crate::disk_input) fn corners(points: &[Point]) -> (usize, usize, Vec<f32>) {
    let n = points.len();
    let turn = |i: usize| {
        let a = crate::vector::mathutils_normalized(sub(points[i], points[(i + n - 1) % n]));
        let b = crate::vector::mathutils_normalized(sub(points[(i + 1) % n], points[i]));
        1. - dot(a, b)
    };
    let half = n / 2;
    let bends: Vec<_> = (0..half).map(|i| turn(i) + turn(i + half)).collect();
    let mut start = 0;
    for i in 1..half {
        if bends[i] > bends[start] + 1e-5 {
            start = i;
        }
    }
    let mut width = n / 4;
    for i in 1..half {
        if bends[(start + i) % half] > bends[(start + width) % half] + 1e-5 {
            width = i;
        }
    }
    (start, width, bends)
}

/// Grid corners that centre a side on each rim vertex lying on a protected mirror
/// plane. A corner on the plane would put the plane along a grid diagonal, through faces.
fn seam_corners(points: &[Point], axes: &[usize], width: usize) -> Vec<usize> {
    let n = points.len();
    let half = n / 2;
    let mut found = Vec::new();
    if half == 0 || !width.is_multiple_of(2) {
        return found;
    }
    for &axis in axes {
        for (i, p) in points.iter().enumerate() {
            if f64::from(p[axis]).abs() <= crate::reflection::MIRROR_DISTANCE {
                let corner = (i + n - width / 2) % n % half;
                if !found.contains(&corner) {
                    found.push(corner);
                }
            }
        }
    }
    found
}

/// Border points made exact mirror images of their partners across each axis.
///
/// Spokes project points from inside a curved surface to their nearest surface point,
/// which is ill-conditioned: the last-bit differences between mirrored rim vertices
/// would otherwise send mirrored spokes to different facets.
fn mirrored_border(points: &[Point], axes: &[usize], budget: &Budget) -> Result<Vec<Point>, Error> {
    let mut result = points.to_vec();
    if axes.is_empty() {
        return Ok(result);
    }
    let masks: Vec<_> = axes.iter().map(|&axis| 1u8 << axis).collect();
    let rim: Vec<_> = points.iter().map(|p| p.map(f64::from)).collect();
    let Some(maps) = crate::reflection::maps(
        &rim,
        &[(0..points.len()).collect()],
        &masks,
        crate::reflection::MIRROR_DISTANCE,
        budget.remaining(),
    )?
    else {
        return Ok(result);
    };
    for (&axis, map) in axes.iter().zip(maps) {
        for (i, j) in map.into_iter().enumerate() {
            if j < i {
                continue;
            }
            let mut partner = result[j];
            partner[axis] = -partner[axis];
            let mut middle = mix(result[i], partner, 0.5);
            if j == i {
                middle[axis] = 0.;
            }
            result[i] = middle;
            middle[axis] = -middle[axis];
            result[j] = middle;
        }
    }
    Ok(result)
}

#[allow(clippy::too_many_arguments)]
pub(in crate::disk_input) fn build(
    disk: &DiskInput,
    grid: bool,
    loops: Option<usize>,
    masks: &[u8],
    axes: &[usize],
    relax: bool,
    sweep: bool,
    budget: &Budget,
) -> Result<(Expanded, usize), Error> {
    fit_counted(
        disk,
        grid,
        loops,
        (masks, axes),
        relax,
        budget,
        None,
        None,
        true,
        sweep,
        false,
    )
}

/// The grid inset of the rim with one vertex left out, for an odd rim's single triangle.
/// The returned boundary has one vertex fewer than the disk's rim.
pub(super) fn build_without(
    disk: &DiskInput,
    loops: Option<usize>,
    symmetry: (&[u8], &[usize]),
    relax: bool,
    budget: &Budget,
    skip: usize,
    target: Option<f64>,
) -> Result<(Expanded, usize), Error> {
    fit_counted(
        disk,
        true,
        loops,
        symmetry,
        relax,
        budget,
        target,
        Some(skip),
        true,
        false,
        false,
    )
}

#[allow(clippy::too_many_arguments)]
pub(super) fn fit(
    disk: &DiskInput,
    grid: bool,
    loops: Option<usize>,
    symmetry: (&[u8], &[usize]),
    relax: bool,
    budget: &Budget,
    target: Option<f64>,
    center_pole: bool,
) -> Result<Expanded, Error> {
    fit_counted(
        disk,
        grid,
        loops,
        symmetry,
        relax,
        budget,
        target,
        None,
        center_pole,
        false,
        false,
    )
    .map(|fitted| fitted.0)
}

pub(super) fn recover(
    disk: &DiskInput,
    symmetry: (&[u8], &[usize]),
    relax: bool,
    budget: &Budget,
    wanted: f64,
) -> Result<Expanded, Error> {
    let (layout, _) = fit_counted(
        disk,
        true,
        Some(0),
        symmetry,
        relax,
        budget,
        Some(wanted),
        None,
        false,
        false,
        true,
    )?;
    // Removing spans can leave three collinear corners in an otherwise
    // triangulable quad. Apply the sector fill's corner condition limit.
    let points: Vec<_> = layout.input.1.iter().map(|p| p.map(f64::from)).collect();
    let [_, worst, _] =
        crate::explore::polygon_shape_checked(&points, &layout.input.2, &|| budget.check())?;
    if worst > 125. {
        return Err(Error::Solve(crate::face_checks::FITTED_FACE_FAILURE, 0));
    }
    Ok(layout)
}

/// The fitted layout with the ring count it uses, which automatic Loops chooses.
#[allow(clippy::too_many_arguments)]
fn fit_counted(
    disk: &DiskInput,
    grid: bool,
    loops: Option<usize>,
    symmetry: (&[u8], &[usize]),
    relax: bool,
    budget: &Budget,
    target: Option<f64>,
    skip: Option<usize>,
    center_pole: bool,
    sweep: bool,
    reduce: bool,
) -> Result<(Expanded, usize), Error> {
    use crate::vector::{cross, mathutils_length};
    let (masks, axes) = symmetry;
    // Only a target makes the core search below exhaustive, and so worth remembering.
    // Without a preference for closer rows no refusal reads the surface tolerance. With
    // one, `verified` adds a rejection for one tolerance, so such a refusal holds only for
    // that tolerance, but every refusal made without the preference still holds.
    let key_for = |tolerance: Option<u64>| {
        loops
            .filter(|_| grid && target.is_some() && skip.is_none() && !reduce)
            .map(|layers| {
                (
                    disk.ring.clone(),
                    disk.faces.iter().copied().collect::<Vec<_>>(),
                    masks.to_vec(),
                    axes.to_vec(),
                    relax,
                    layers,
                    tolerance,
                    center_pole,
                )
            })
    };
    let key = key_for(
        budget
            .prefer_closer_rows
            .then(|| budget.surface_tolerance.to_bits()),
    );
    let unpreferred = key_for(None).filter(|_| budget.prefer_closer_rows);
    let refusals = &disk.source.row_cache.inset_refusals;
    if let Some(&(_, reason)) = refusals
        .lock()
        .unwrap()
        .iter()
        .find(|(k, _)| key.as_ref() == Some(k) || unpreferred.as_ref() == Some(k))
    {
        return Err(reason);
    }
    let trials = key
        .as_ref()
        .map(|key| {
            retained(&disk.source.row_cache.inset_trials, key.clone(), || {
                Ok(Arc::default())
            })
        })
        .transpose()?;
    let unpreferred_trials = unpreferred.and_then(|key| {
        let store = disk.source.row_cache.inset_trials.lock().unwrap();
        store
            .iter()
            .find(|(k, _)| *k == key)
            .map(|(_, trials)| trials.clone())
    });
    let source = RowSource::shared(disk, budget)?;
    let size = source.area;
    if size <= 0. {
        return Err(Error::Solve(
            "Inset needs source faces with positive area.",
            0,
        ));
    }
    let border: Vec<_> = disk
        .ring
        .iter()
        .enumerate()
        .filter(|&(i, _)| Some(i) != skip)
        .map(|(_, &v)| disk.source.point(v))
        .collect();
    let n = border.len();
    if grid && (n < 4 || !n.is_multiple_of(2)) {
        return Err(Error::Solve("Inset Grid needs an even border.", 0));
    }
    let mut center = [0.; 3];
    for &[a, b, c] in &source.triangles {
        let weight = mathutils_length(cross(sub(b, a), sub(c, a))) / (6. * size);
        for k in 0..3 {
            center[k] += weight * (f64::from(a[k]) + f64::from(b[k]) + f64::from(c[k]));
        }
    }
    let project = |p: [f32; 3]| -> Result<[f32; 3], Error> {
        let mut sample = p;
        for &mask in masks {
            if [1, 2, 4].contains(&mask) {
                let axis = mask.trailing_zeros() as usize;
                sample[axis] = p[axis].abs();
            }
        }
        let mut hit = source.guide.nearest(sample, budget)?.0;
        for &mask in masks {
            if [1, 2, 4].contains(&mask) {
                let axis = mask.trailing_zeros() as usize;
                hit[axis] = if p[axis].abs() < 1e-6 {
                    0.
                } else {
                    hit[axis].copysign(p[axis])
                };
            }
        }
        Ok(hit)
    };
    // The common pole is fixed by every self-reflection, even if the mirrored
    // source quads use different triangulation diagonals and shift the weighted center.
    let flipped = masks.iter().fold(0, |axes, mask| axes | mask);
    let fixed = |axis| center_pole && flipped & (1_u8 << axis) != 0;
    let sample = std::array::from_fn(|k| if fixed(k) { 0. } else { center[k] as f32 });
    let origin = border[0];
    let axis = crate::vector::mathutils_normalized(
        (0..n)
            .map(|i| cross(sub(border[i], origin), sub(border[(i + 1) % n], origin)))
            .fold([0.; 3], crate::vector::add),
    );
    let mut pole = project(sample)?;
    for (axis, point) in pole.iter_mut().enumerate() {
        if fixed(axis) {
            *point = 0.;
        }
    }
    let mut spokes = Vec::with_capacity(n);
    let mut total = 0.;
    if loops != Some(0) {
        let mirror_axes: Vec<_> = masks
            .iter()
            .filter(|mask| [1, 2, 4].contains(*mask))
            .map(|mask| mask.trailing_zeros() as usize)
            .collect();
        for p in mirrored_border(&border, &mirror_axes, budget)? {
            let mut path = vec![p, pole];
            for _ in 0..4 {
                let mut next = Vec::with_capacity(path.len() * 2 - 1);
                for w in path.windows(2) {
                    next.push(w[0]);
                    next.push(project(mix(w[0], w[1], 0.5))?);
                }
                next.push(pole);
                path = next;
            }
            let mut lengths = vec![0.];
            for w in path.windows(2) {
                lengths.push(lengths.last().unwrap() + length(w[0], w[1]));
            }
            total += lengths.last().unwrap();
            spokes.push((path, lengths));
        }
    }
    let minimum_core = if grid { n / 2 - 1 } else { n };
    let layers = loops.unwrap_or_else(|| {
        let estimate = (total / perimeter(&border).max(1e-30)).round_ties_even() as usize;
        let max_layers = 65536usize.saturating_sub(minimum_core) / n;
        let estimated = if grid {
            estimate / 2
        } else {
            estimate.saturating_sub(1)
        };
        estimated.min(max_layers)
    });
    let bottom = if layers > 0 && target.is_none() {
        cap_ring(&border, pole, &source, budget)?
    } else {
        None
    };
    let curved = layers > 0
        && target.is_none()
        && source
            .triangles
            .iter()
            .flatten()
            .any(|&p| f64::from(dot(sub(p, origin), axis).abs()) > size.sqrt() * 1e-5);
    let sections = std::cell::OnceCell::new();
    let attempt = |layers: usize,
                   cap_border: Option<&[Point]>,
                   paths: &[Spoke],
                   follow: bool|
     -> Result<Expanded, Error> {
        if layers.saturating_mul(n).saturating_add(minimum_core) > 65536 {
            return Err(Error::Solve(
                "Requested inset rings exceed the 65536-cell construction budget.",
                0,
            ));
        }
        let stations = if follow {
            paths
                .iter()
                .map(|(path, ls)| fitted_stations(path, ls, layers, budget))
                .collect::<Result<Vec<_>, _>>()?
        } else {
            Vec::new()
        };
        let mut points = border.clone();
        let mut faces = Vec::new();
        let mut outer: Vec<_> = (0..n).collect();
        for layer in 0..layers {
            let step = layer + 1;
            let fraction = step as f64 / (if grid { 2 * layers } else { layers + 1 }) as f64;
            let inner: Vec<_> = (points.len()..points.len() + n).collect();
            for (i, (path, lengths)) in paths.iter().enumerate() {
                if let Some(ring) = cap_border {
                    points.push(mix(border[i], ring[i], step as f64 / layers as f64));
                    continue;
                }
                let t = if follow {
                    stations[i][step]
                } else {
                    fraction * lengths.last().unwrap()
                };
                points.push(project(path_point(path, lengths, t))?);
            }
            for i in 0..n {
                let j = (i + 1) % n;
                faces.push(vec![outer[i], outer[j], inner[j], inner[i]]);
            }
            outer = inner;
        }
        if grid {
            // Changing the core cannot repair any cell in these shared outer rings.
            check_cells(
                &points,
                &mut faces,
                "An inset face folds or collapses between consecutive rings.",
            )?;
            // Opposite corners must have the same number of stations between them.
            // Choose the two opposing pairs with the largest turns on the physical rim.
            let (mut start, mut width, bends) = corners(&points[..n]);
            if cap_border.is_some()
                && !axes.is_empty()
                && let Some(w) = (2..n / 2).step_by(2).min_by_key(|w| w.abs_diff(width))
                && let Some(&c) = seam_corners(&border, axes, w).first()
            {
                width = w;
                start = c;
            }
            let half = n / 2;
            let fits = |width: usize| width * (half - width) <= 65536 - faces.len();
            let complete = |corner: usize,
                            width: usize,
                            along_rows: Option<bool>|
             -> Result<Expanded, Error> {
                budget.check()?;
                if !fits(width) {
                    return Err(Error::Solve(
                        "Inset grid exceeds the 65536-cell construction budget.",
                        0,
                    ));
                }
                let mut row = outer.clone();
                row.rotate_left(corner);
                let mut pts = points.clone();
                let mut polygons = faces.clone();
                // Construct and project in face order; later points use only
                // the fixed contour, so a failed face ends both kinds of work.
                let start = points.len();
                let mut placed = vec![false; (width - 1) * (half - width - 1)];
                cap(
                    &row,
                    width,
                    &mut pts,
                    &mut polygons,
                    along_rows,
                    |pts, face| {
                        budget.check()?;
                        for &v in face.iter() {
                            if v >= start && !placed[v - start] {
                                pts[v] = project(pts[v])?;
                                placed[v - start] = true;
                            }
                        }
                        check_cells(
                            pts,
                            std::slice::from_mut(face),
                            crate::face_checks::FITTED_FACE_FAILURE,
                        )
                    },
                )?;
                let (layout, _) = fit_rows(
                    n,
                    pts,
                    polygons,
                    Vec::new(),
                    masks,
                    axes,
                    relax,
                    &[],
                    size,
                    &source,
                    budget,
                )?;
                let bad = source.reversals(n, &layout.input.1, &layout.input.2, budget)?;
                if bad.is_empty() {
                    return Ok(layout);
                }
                if bad.iter().all(|&v| v >= n) {
                    let mut placed = layout.input.1.clone();
                    source.redistribute(&mut placed, &layout.input.2, &bad, &[], budget)?;
                    match verified(
                        n,
                        placed,
                        layout.input.2.clone(),
                        Vec::new(),
                        masks,
                        axes,
                        false,
                        &[],
                        size,
                        &source,
                        budget,
                    ) {
                        Ok((adjusted, _)) => return Ok(adjusted),
                        Err(Error::Solve(..)) => (),
                        Err(other) => return Err(other),
                    }
                }
                // A folded seed cannot be offered. Flexible grids can still lose
                // the offending span during reduction, which verifies the result.
                if reduce
                    && let Some((reduced, _)) = coarsen_generated_material(
                        disk,
                        &layout,
                        &[],
                        (n / 2 - 1) as f64,
                        masks,
                        axes,
                        budget,
                    )?
                {
                    return Ok(reduced);
                }
                Err(Error::Solve(crate::face_checks::FITTED_FACE_FAILURE, 0))
            };
            let fit = |c, w, direction| {
                budget.check()?;
                let proposal = (c, w, direction);
                if let Some(error) = [&trials, &unpreferred_trials]
                    .into_iter()
                    .flatten()
                    .find_map(|trials| trials.lock().unwrap().get(&proposal).copied())
                {
                    return Err(error);
                }
                let result = complete(c, w, direction);
                if let Err(error @ Error::Solve(..)) = result
                    && let Some(trials) = &trials
                {
                    let mut trials = trials.lock().unwrap();
                    if trials.len() < 16_384 {
                        trials.insert(proposal, error);
                    }
                }
                result
            };
            let original = match fit(start, width, None) {
                // A poor Coons placement can bunch the first row. Compare both
                // physical rail directions on the same grid before adding poles.
                Ok(mut best) if target.is_some() => {
                    let shape = |layout: &Expanded| {
                        crate::explore::polygon_shape_checked(
                            &layout
                                .input
                                .1
                                .iter()
                                .map(|p| p.map(f64::from))
                                .collect::<Vec<_>>(),
                            &layout.input.2,
                            &|| budget.check(),
                        )
                    };
                    if let Ok([_, mut worst, _]) = shape(&best)
                        && worst > 125.
                    {
                        for direction in [true, false] {
                            if let Ok(other) = fit(start, width, Some(direction))
                                && let Ok([_, condition, _]) = shape(&other)
                                && condition <= worst
                                && let (Ok(gap), Ok(old)) = (
                                    layout_gap(&other, &source, budget),
                                    layout_gap(&best, &source, budget),
                                )
                                && gap < old
                            {
                                best = other;
                                worst = condition;
                            }
                        }
                    }
                    return Ok(best);
                }
                Err(reason @ Error::Solve(..)) => reason,
                result => return result,
            };
            for corner in seam_corners(&points[..n], axes, width) {
                if corner != start {
                    match fit(corner, width, None) {
                        Err(Error::Solve(..)) => {}
                        result => return result,
                    }
                }
            }
            if target.is_some() || sweep {
                let mut widths: Vec<_> = (1..=half / 2).filter(|&w| fits(w)).collect();
                let full_sweep = target.is_none();
                let target = target.unwrap_or((width * (half - width) + faces.len()) as f64);
                let distance = |w: usize| ((w * (half - w) + faces.len()) as f64 - target).abs();
                widths.sort_by(|&a, &b| distance(a).total_cmp(&distance(b)));
                let parallel = half >= 16;
                let try_width = |&w: &usize| {
                    let mut corners: Vec<_> = (0..half).collect();
                    corners.sort_by(|&a, &b| {
                        (bends[b] + bends[(b + w) % half])
                            .total_cmp(&(bends[a] + bends[(a + w) % half]))
                    });
                    if full_sweep {
                        let seam = seam_corners(&points[..n], axes, w);
                        corners.sort_by_key(|c| !seam.contains(c));
                    }
                    let try_corner = |&c| {
                        [None, Some(true), Some(false)]
                            .into_iter()
                            .find_map(|direction| {
                                if direction.is_none() && c == start && w == width {
                                    return None;
                                }
                                match fit(c, w, direction) {
                                    Err(Error::Solve(..)) => None,
                                    result => Some(result),
                                }
                            })
                    };
                    if parallel {
                        corners.par_iter().find_map_first(try_corner)
                    } else {
                        corners.iter().find_map(try_corner)
                    }
                };
                // Workers can search a later width while earlier corners are fitting.
                // A result only wins once all higher-ranked proposals have refused.
                let result = if parallel {
                    widths.par_iter().find_map_first(try_width)
                } else {
                    widths.iter().find_map(try_width)
                };
                if let Some(result) = result {
                    return result;
                }
                if let Some(key) = &key {
                    let mut refusals = refusals.lock().unwrap();
                    if refusals.len() == 64 {
                        refusals.remove(0);
                    }
                    refusals.push((key.clone(), original));
                }
            }
            return Err(original);
        } else {
            let end = points.len();
            points.push(pole);
            for i in 0..n {
                faces.push(vec![outer[i], outer[(i + 1) % n], end]);
            }
        }
        verified(
            n,
            points,
            faces,
            Vec::new(),
            masks,
            axes,
            relax,
            &[],
            size,
            &source,
            budget,
        )
        .map(|r| r.0)
    };
    let fit = |count| {
        if count > 0
            && let Some(ring) = bottom.as_deref()
        {
            match attempt(count, Some(ring), &spokes, false) {
                Err(Error::Solve(..)) => (),
                result => return result,
            }
        }
        if count > 0 && curved {
            let sections =
                sections.get_or_init(|| section_spokes(&spokes, axis, pole, &source, budget));
            let sections = sections.as_ref().map_err(|e| *e)?;
            // Sample each spoke at the same fractions first for a center fan.
            // Independently fitted stations can put neighboring vertices on different rings.
            let uniform = (spokes.as_slice(), false);
            let uniform_first = !grid
                && spokes.iter().all(|(path, _)| {
                    let chord = sub(*path.last().unwrap(), path[0]);
                    let limit = 0.02 * dot(chord, chord);
                    path.iter().all(|&p| {
                        mathutils_length(cross(sub(p, path[0]), chord)) <= f64::from(limit)
                    })
                });
            let paths = uniform_first
                .then_some(uniform)
                .into_iter()
                .chain(sections.as_deref().into_iter().map(|p| (p, true)))
                .chain([(spokes.as_slice(), true)])
                .chain((!uniform_first).then_some(uniform));
            let outside = crate::flow::OutsideContext::new(crate::material_source::outside(
                &disk.source,
                &disk.ring,
                &disk.faces.iter().copied().collect::<Vec<_>>(),
                budget,
            )?);
            let first = crate::budget::current_refinement().1;
            return closest_measured(
                paths.map(|(path, follow)| attempt(count, None, path, follow)),
                |layout| {
                    let gap = layout_gap(layout, &source, budget)?;
                    let limit =
                        budget.surface_tolerance * (size / layout.input.2.len() as f64).sqrt();
                    if first && gap <= limit {
                        let score = crate::candidate_audit::Score::new(
                            budget,
                            None,
                            vec![("raw_gap", gap), ("limit", limit)],
                            [0., 0.],
                        );
                        *layout = layout.clone().assessed(budget, "first inset", score, &[]);
                        return Ok((0., 0.));
                    }
                    let goal = crate::fill_score::Goal {
                        expected_triangles: if grid { 0 } else { n },
                        surface_cost: budget
                            .surface_cost(gap / (size / disk.faces.len() as f64).sqrt()),
                        ..Default::default()
                    };
                    let score = crate::flow::rank_polygon_input(
                        &layout.input,
                        &layout.input,
                        &outside,
                        &|| budget.check(),
                    )?
                    .0;
                    let excess = (gap / limit).max(1.);
                    let base = score.cost(crate::fill_score::Goal {
                        surface_cost: 0.,
                        ..goal
                    });
                    let cost = score.cost(goal);
                    let evidence = crate::candidate_audit::Score::new(
                        budget,
                        None,
                        vec![
                            ("base", base),
                            ("gap", gap / (size / disk.faces.len() as f64).sqrt()),
                            ("surface", goal.surface_cost),
                            ("expected", goal.expected_triangles as f64),
                            ("total", cost),
                        ],
                        [excess, cost],
                    )
                    .flow(&score);
                    *layout = layout
                        .clone()
                        .assessed(budget, "inset spokes", evidence, &[]);
                    Ok((excess, cost))
                },
            );
        }
        attempt(count, None, &spokes, false)
    };
    let reason = match fit(layers) {
        Err(reason @ Error::Solve(..)) if loops.is_none() => reason,
        result => return result.map(|layout| (layout, layers)),
    };
    // The ring count was the planner's own estimate. A refusal of that layout leaves
    // every smaller count open, down to the grid or fan with no rings.
    for fewer in (0..layers).rev() {
        match fit(fewer) {
            Err(Error::Solve(..)) => (),
            result => return result.map(|layout| (layout, fewer)),
        }
    }
    Err(reason)
}

/// Measurement is part of admitting a spoke layout. Only a measured result
/// can survive expiry while the next alternative is being evaluated.
fn closest_measured<T>(
    trials: impl Iterator<Item = Result<T, Error>>,
    measure: impl Fn(&mut T) -> Result<(f64, f64), Error>,
) -> Result<T, Error> {
    let mut best: Option<((f64, f64), T)> = None;
    let mut refusal = Error::Timeout;
    for trial in trials {
        match trial.and_then(|mut layout| Ok((measure(&mut layout)?, layout))) {
            Ok((rank, layout)) => {
                if rank.0 == 0. {
                    return Ok(layout);
                }
                if best.as_ref().is_none_or(|(d, _)| rank < *d) {
                    best = Some((rank, layout));
                }
            }
            Err(e @ Error::Solve(..)) => refusal = e,
            Err(Error::Timeout) => {
                refusal = Error::Timeout;
                break;
            }
            Err(e) => return Err(e),
        }
    }
    best.map(|(_, layout)| layout).ok_or(refusal)
}

#[cfg(test)]
#[path = "../../tests/inset_expiry.rs"]
mod expiry;
