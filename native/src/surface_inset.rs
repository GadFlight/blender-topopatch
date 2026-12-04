//! Concentric rows sampled on 3D spokes with midpoints fitted to the selected surface.
use super::*;

pub(super) fn corners(points: &[Point]) -> (usize, usize, Vec<f32>) {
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
fn mirrored_border(points: &[Point], axes: &[usize]) -> Vec<Point> {
    let mut result = points.to_vec();
    for &axis in axes {
        for i in 0..result.len() {
            let mut reflected = result[i];
            reflected[axis] = -reflected[axis];
            let Some((j, gap)) = result
                .iter()
                .map(|&q| length(q, reflected))
                .enumerate()
                .min_by(|a, b| a.1.total_cmp(&b.1))
            else {
                continue;
            };
            if j < i || gap > crate::reflection::MIRROR_DISTANCE {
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
    result
}

pub(in crate::disk_input) fn build(
    disk: &DiskInput,
    grid: bool,
    loops: Option<usize>,
    masks: &[u8],
    axes: &[usize],
    relax: bool,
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
    )
    .map(|fitted| fitted.0)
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
) -> Result<(Expanded, usize), Error> {
    use crate::vector::{cross, mathutils_length};
    let (masks, axes) = symmetry;
    // Only a target makes the core search below exhaustive, and so worth remembering. The
    // refusal holds for one surface tolerance: a looser one can admit a refused layout.
    let key = loops
        .filter(|_| grid && target.is_some() && skip.is_none())
        .map(|layers| {
            (
                disk.ring.clone(),
                disk.faces.iter().copied().collect::<Vec<_>>(),
                masks.to_vec(),
                axes.to_vec(),
                relax,
                layers,
                budget.surface_tolerance.to_bits(),
                center_pole,
            )
        });
    let refusals = &disk.source.row_cache.inset_refusals;
    if let Some(key) = &key
        && let Some(&(_, reason)) = refusals.lock().unwrap().iter().find(|(k, _)| k == key)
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
        for p in mirrored_border(&border, &mirror_axes) {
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
    let attempt = |layers: usize| -> Result<Expanded, Error> {
        if layers.saturating_mul(n).saturating_add(minimum_core) > 65536 {
            return Err(Error::Solve(
                "Requested inset rings exceed the 65536-cell construction budget.",
                0,
            ));
        }
        let mut points = border.clone();
        let mut faces = Vec::new();
        let mut outer: Vec<_> = (0..n).collect();
        for step in 1..=layers {
            let fraction = step as f64 / (if grid { 2 * layers } else { layers + 1 }) as f64;
            let inner: Vec<_> = (points.len()..points.len() + n).collect();
            for (path, lengths) in &spokes {
                let t = fraction * lengths.last().unwrap();
                let i = lengths.partition_point(|&d| d < t).max(1);
                points.push(project(mix(
                    path[i - 1],
                    path[i],
                    (t - lengths[i - 1]) / (lengths[i] - lengths[i - 1]).max(1e-30),
                ))?);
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
            let (start, width, bends) = corners(&points[..n]);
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
                            "A generated face is concave or has no area on the original surface.",
                        )
                    },
                )?;
                verified(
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
                )
                .map(|r| r.0)
            };
            let fit = |c, w, direction| {
                budget.check()?;
                let proposal = (c, w, direction);
                if let Some(trials) = &trials
                    && let Some(&error) = trials.lock().unwrap().get(&proposal)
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
            if let Some(target) = target {
                let mut widths: Vec<_> = (1..=half / 2).filter(|&w| fits(w)).collect();
                let distance = |w: usize| ((w * (half - w) + faces.len()) as f64 - target).abs();
                widths.sort_by(|&a, &b| distance(a).total_cmp(&distance(b)));
                let parallel = half >= 16;
                let try_width = |&w: &usize| {
                    let mut corners: Vec<_> = (0..half).collect();
                    corners.sort_by(|&a, &b| {
                        (bends[b] + bends[(b + w) % half])
                            .total_cmp(&(bends[a] + bends[(a + w) % half]))
                    });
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
    let reason = match attempt(layers) {
        Err(reason @ Error::Solve(..)) if loops.is_none() => reason,
        result => return result.map(|layout| (layout, layers)),
    };
    // The ring count was the planner's own estimate. A refusal of that layout leaves
    // every smaller count open, down to the grid or fan with no rings.
    for fewer in (0..layers).rev() {
        match attempt(fewer) {
            Err(Error::Solve(..)) => (),
            result => return result.map(|layout| (layout, fewer)),
        }
    }
    Err(reason)
}
