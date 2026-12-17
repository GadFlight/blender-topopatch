// SPDX-License-Identifier: CC0-1.0
use super::*;

pub(super) fn density_error(layout: &Expanded, target_area: f64) -> f64 {
    let (_, points, faces) = layout.input.as_ref();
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

pub(super) type Key = (Vec<usize>, Vec<usize>, usize, usize);

/// The field whose rows cross a `w` by `h` grid cornered at rim station `corner`.
fn field(
    disk: &DiskInput,
    corner: usize,
    w: usize,
    budget: &Budget,
) -> Result<crate::surface_field::SurfaceField, Error> {
    let n = disk.ring.len();
    let h = n / 2 - w;
    let mut vertices = disk.ring.clone();
    let boundary: BTreeSet<_> = vertices.iter().copied().collect();
    vertices.extend(disk.vertices.difference(&boundary).copied());
    let local: BTreeMap<_, _> = vertices.iter().enumerate().map(|(i, &v)| (v, i)).collect();
    let polygons: Vec<Vec<_>> = disk
        .faces
        .iter()
        .map(|&f| {
            disk.source
                .corners(f)
                .iter()
                .map(|&v| local[&(v as usize)])
                .collect()
        })
        .collect();
    let at = |i: usize| (corner + i) % n;
    let lower: Vec<_> = (0..=w).map(at).collect();
    let upper: Vec<_> = (0..=w).map(|i| at(2 * w + h - i)).collect();
    let left: Vec<_> = (0..=h).map(|j| (at(n - j), j as f64 / h as f64)).collect();
    let right: Vec<_> = (0..=h).map(|j| (at(w + j), j as f64 / h as f64)).collect();
    crate::surface_field::SurfaceField::open(
        vertices.iter().map(|&v| disk.source.point(v)).collect(),
        &polygons,
        &lower,
        &upper,
        [&left, &right],
        &[],
        true,
        budget,
    )
}
/// Place a fresh strip on connected 3D sections between opposite rim arcs.
#[allow(clippy::too_many_arguments)]
pub(super) fn fit_sections(
    disk: &DiskInput,
    border: &[Point],
    wanted: f64,
    slot: i32,
    masks: &[u8],
    axes: &[usize],
    relax: bool,
    budget: &Budget,
) -> Result<Option<(Expanded, Vec<i32>)>, Error> {
    let n = border.len();
    let (_, _, bends) = inset::corners(border);
    let ranked = partitions(border, &bends, budget)?;
    let source = RowSource::shared(disk, budget)?;
    let eps = perimeter(border) * 1e-6;
    let trace = std::env::var_os("TOPOPATCH_TRACE_FILL_WORKFLOW").is_some();
    for (_, start, h) in ranked.into_iter().take(6) {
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
            let spec = (w, h, Vec::new(), 0);
            let rows = ((wanted - (w * h) as f64) / n as f64).round().max(0.) as usize;
            let count = w * h + rows * n;
            if count > 65536 || (count as f64 - wanted).abs() > 1.5 * n as f64 {
                continue;
            }
            let (_, _, _, stations, mut faces, _) = if rows == 0 {
                crate::layout::generate(&spec, n, || budget.check())?
            } else {
                crate::density_plan::band::fitted(&spec, [0, 0, rows], true, false, || {
                    budget.check()
                })?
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
                    if trace {
                        eprintln!(
                            "surface sections {w}x{h} admitted {} faces",
                            layout.input.2.len()
                        );
                    }
                    return Ok(Some((layout, labels)));
                }
                Ok(_) | Err(Error::Solve(..)) => (),
                Err(error) => return Err(error),
            }
        }
    }
    Ok(None)
}

/// A notch can put the two sharpest turns two edges apart. Score all four side
/// arcs together before fixing a rectangular grid to those corners.
pub(super) fn partitions(
    points: &[Point],
    bends: &[f32],
    budget: &Budget,
) -> Result<Vec<(f64, usize, usize)>, Error> {
    let n = points.len();
    let half = n / 2;
    let mut lengths = vec![0.];
    for i in 0..2 * n {
        lengths.push(lengths[i] + length(points[i % n], points[(i + 1) % n]));
    }
    let mut starts = (0..half).collect::<Vec<_>>();
    starts.sort_by(|&a, &b| bends[b].total_cmp(&bends[a]));
    let mut ranked = Vec::new();
    for &c in starts.iter().take(32) {
        budget.check()?;
        for w in 1..=half / 2 {
            let corners = [c, c + w, c + half, c + half + w, c + n];
            let cost = corners
                .windows(2)
                .map(|pair| {
                    let (a, b) = (pair[0], pair[1]);
                    ((lengths[b] - lengths[a]) / length(points[b % n], points[a % n]).max(1e-12))
                        .max(1.)
                        .ln()
                })
                .sum::<f64>()
                - 0.12 * f64::from(bends[c] + bends[(c + w) % half]);
            ranked.push((cost, c, w));
        }
    }
    // Symmetric starts can differ only in the rounding of arc lengths.
    ranked
        .sort_by_key(|&(cost, start, width)| ((cost * 1e6).round_ties_even() as i64, start, width));
    Ok(ranked)
}

/// Candidates a Rows grid fit has completed, and the best layout among them.
#[derive(Default)]
struct GridProgress {
    inset: usize,
    mapped: usize,
    best: Option<Expanded>,
    score: Option<(f64, f64, f64)>,
}

#[allow(clippy::too_many_arguments)]
pub(super) fn fit(
    disk: &DiskInput,
    slots: &[i32],
    masks: &[u8],
    axes: &[usize],
    factor: Option<f64>,
    relax: bool,
    peel: bool,
    fixed_corners: Option<(usize, usize)>,
    budget: &Budget,
) -> Result<Option<(Expanded, Vec<i32>)>, Error> {
    let n = disk.ring.len();
    let border: Vec<_> = disk.ring.iter().map(|&v| disk.source.point(v)).collect();
    let (corner, w, bends) = inset::corners(&border);
    let manual_core = w * (n / 2 - w);
    let outside = crate::flow::OutsideContext::new(crate::material_source::outside(
        &disk.source,
        &disk.ring,
        &disk.faces.iter().copied().collect::<Vec<_>>(),
        budget,
    )?);
    let source = RowSource::shared(disk, budget)?;
    let rank = |layout: &Expanded,
                jump: f64,
                physical: f64|
     -> Result<crate::candidate_audit::Score, Error> {
        let (flow, _) = crate::flow::rank_input(&layout.input, &outside, &|| budget.check())?;
        let gap = layout_gap(layout, &source, budget)?;
        let rank = crate::fill_score::Rank::measured(
            0.,
            factor.map(|f| f * disk.faces.len() as f64),
            layout.input.2.len(),
            flow.cost(Default::default()),
            gap / (source.area / disk.faces.len() as f64).sqrt(),
            budget,
        )
        .adjusted(0.5 * jump + physical);
        let score = crate::candidate_audit::Score::ranked(rank)
            .flow(&flow)
            .term("jump", jump)
            .term("area_error", physical);
        if let Some([lo, hi]) = budget.grid_interval {
            let ratio = layout.input.2.len() as f64 / disk.faces.len() as f64;
            let distance = (lo - ratio).max(ratio - hi).max(0.);
            return Ok(score
                .term("lower", lo)
                .term("upper", hi)
                .term("ratio", ratio)
                .ordered([distance, rank.cost, rank.density]));
        }
        Ok(score)
    };
    if let Some(factor) = factor
        && fixed_corners.is_none()
    {
        let (_, c, width) = partitions(&border, &bends, budget)?[0];
        let mut pairs = vec![(corner, w)];
        if (c, width) != (corner, w) {
            pairs.push((c, width));
        }
        let mut best = None;
        let mut error = (f64::INFINITY, f64::INFINITY, f64::INFINITY);
        for pair in pairs {
            match fit(
                disk,
                slots,
                masks,
                axes,
                Some(factor),
                relax,
                peel,
                Some(pair),
                budget,
            ) {
                Ok(Some(candidate)) => {
                    let score = match rank(&candidate.0, 0., 0.) {
                        Err(Error::Timeout) => return Ok(best.or(Some(candidate))),
                        result => result?,
                    };
                    let grid = candidate
                        .0
                        .assessed(budget, "grid partition", score, &candidate.1);
                    let key = (grid.key()[0], grid.key()[1], grid.key()[2]);
                    if key < error {
                        error = key;
                        best = Some((grid, candidate.1));
                    }
                }
                Err(Error::Timeout) if best.is_some() => break,
                Err(e) => return Err(e),
                Ok(None) => (),
            }
        }
        if budget.whole_grid
            && let Some((layout, labels)) = &best
        {
            let improve = || -> Result<Option<Expanded>, Error> {
                let Some(proposal) = spread_turns(layout, &source, masks, axes, budget)? else {
                    return Ok(None);
                };
                let score = rank(&proposal, 0., 0.)?;
                let proposal = proposal.assessed(budget, "grid turn redistribution", score, labels);
                if proposal.key() < layout.key()
                    && crate::region_context::untangle::layout_clear(
                        &disk.source,
                        &disk.ring,
                        &disk.faces,
                        &proposal.input.1,
                        &proposal.input.2,
                        budget,
                    )?
                {
                    return Ok(Some(proposal));
                }
                Ok(None)
            };
            match improve() {
                Ok(Some(fit)) => return Ok(Some((fit, labels.clone()))),
                Ok(None) | Err(Error::Timeout | Error::Solve(..)) => (),
                Err(e) => return Err(e),
            }
        }
        return Ok(best);
    }
    let (corner, w) = fixed_corners.unwrap_or((corner, w));
    let h = n / 2 - w;
    let target = factor.map_or((w * h) as f64, |f| f * disk.faces.len() as f64);
    let trace = std::env::var_os("TOPOPATCH_TRACE_FILL_WORKFLOW").is_some();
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
        progress.best.as_ref().map(|layout| {
            let labels = vec![slots.first().copied().unwrap_or(0); layout.input.2.len()];
            (layout.clone(), labels)
        })
    };
    let assess = |progress: &mut GridProgress,
                  layout: Expanded|
     -> Result<Option<Expanded>, Error> {
        // A density request moves the face count toward its target; a layout on the
        // other side of the source count, or level with it, is no step in that direction.
        let (made, source) = (layout.input.2.len() as f64, disk.faces.len() as f64);
        if factor.is_some() && (made - source) * (target - source) <= 0. && target != source {
            return Ok(None);
        }
        let points = layout
            .input
            .1
            .iter()
            .map(|p| p.map(f64::from))
            .collect::<Vec<_>>();
        let faces = layout
            .input
            .2
            .iter()
            .map(|f| <[usize; 4]>::try_from(f.as_slice()).unwrap())
            .collect::<Vec<_>>();
        let (_, _, _, _, jump) =
            crate::density_quality::measure(&points, &faces, Some(area / target))
                .map_err(|message| Error::Solve(message, 0))?;
        let physical = if factor.is_some() {
            density_error(&layout, area / target)
        } else {
            0.
        };
        let score = rank(&layout, jump, physical)?;
        let layout = layout.assessed(budget, "surface grid", score, &[]);
        let rating = (layout.key()[0], layout.key()[1], layout.key()[2]);
        if trace {
            eprintln!(
                "fill rows offer count={} score={rating:?} area_error={physical:.6} peel={peel}",
                faces.len()
            );
        }
        if rating
            < progress
                .score
                .unwrap_or((f64::INFINITY, f64::INFINITY, f64::INFINITY))
        {
            let clear = crate::region_context::untangle::layout_clear(
                &disk.source,
                &disk.ring,
                &disk.faces,
                &layout.input.1,
                &layout.input.2,
                budget,
            )?;
            if trace {
                eprintln!("fill rows count={} exterior_clear={clear}", faces.len());
            }
            if !clear {
                return Ok(None);
            }
            progress.score = Some(rating);
            progress.best = Some(layout.clone());
        }
        Ok((budget.whole_grid
            && factor.is_some()
            && made <= 4096.
            && physical > 1.25f64.ln()
            && rating.0 == 0.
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
                15.min(4096 / layout.input.2.len()),
                budget,
            ) {
                Ok(Some(fit)) => {
                    assess(progress, fit)?;
                }
                Ok(None) | Err(Error::Solve(..)) => (),
                Err(error) => return Err(error),
            }
        }
        Ok(())
    };
    let regular = ((target - manual_core as f64) / n as f64)
        .round_ties_even()
        .max(0.) as usize;
    if factor.is_some() {
        let mut loops = vec![regular, regular.saturating_sub(1), regular + 1, 0];
        loops.sort_unstable();
        loops.dedup();
        loops.sort_by(|&a, &b| {
            let distance = |k| ((manual_core + k * n) as f64 - target).abs();
            distance(a).total_cmp(&distance(b))
        });
        for (index, k) in loops.into_iter().enumerate().skip(progress.inset) {
            if manual_core + k * n > 65536 {
                continue;
            }
            let built = inset::build(disk, true, Some(k), masks, axes, relax, false, budget);
            match built.and_then(|(layout, _)| offer(progress, layout)) {
                Ok(()) | Err(Error::Solve(..)) => (),
                Err(Error::Timeout) => return Ok(result(progress)),
                Err(e) => return Err(e),
            }
            progress.inset = index + 1;
        }
    }
    let mapped = (|| -> Result<(), Error> {
        let key = (
            disk.ring.clone(),
            disk.faces.iter().copied().collect(),
            corner,
            w,
        );
        let map = retained(&disk.source.row_cache.grids, key, || {
            field(disk, corner, w, budget).map(Arc::new)
        })?;
        let mut specs = Vec::new();
        specs.push(((w * h) as f64 - target, 0, 0, 0, true, false));
        if factor.is_some() {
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
                            specs.push((count as f64 - target, x, y, late, true, true));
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
                            specs.push((count as f64 - target, x, y, k, true, false));
                        }
                    }
                }
            }
        }
        if factor.is_some() {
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
                            specs.push((count as f64 - target, xp, yp, k, false, false));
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
            a.0.abs()
                .total_cmp(&b.0.abs())
                .then((a.1 + a.2, a.3).cmp(&(b.1 + b.2, b.3)))
        });
        specs.truncate(8);
        if factor.is_some() && ((w * h) as f64) < target && !specs.iter().any(|s| s.3 == 0) {
            specs.push(((w * h) as f64 - target, 0, 0, 0, true, false));
        }
        for (index, (_, x, y, k, uniform, inner)) in
            specs.into_iter().enumerate().skip(progress.mapped)
        {
            let spec = (w, h, Vec::new(), 0);
            let (_, _, _, uv, mut faces, _) = if k == 0 {
                crate::layout::generate(&spec, n, || budget.check())?
            } else {
                crate::density_plan::band::fitted(&spec, [x, y, k], uniform, inner, || {
                    budget.check()
                })?
            };
            let mut points = border.clone();
            let stations = &uv[n..];
            let place = |&[u, v]: &[f64; 2]| map.place(u, v, budget);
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
                Err(error @ Error::Solve(..)) => {
                    if trace {
                        eprintln!(
                            "fill rows growth=({x},{y},{k}) surface mapping refused: {error:?}"
                        );
                    }
                    progress.mapped = index + 1;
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
                relax,
                &[],
                area,
                &source,
                budget,
            ) {
                Ok((layout, _)) => Some(layout),
                Err(error @ Error::Solve(..)) => {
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
                if k == 0
                    && ((w * h) as f64) < target
                    && let Some(refined) =
                        refine_generated_rows(&layout, &source, masks, axes, relax, target, budget)?
                {
                    offer(progress, refined)?;
                }
                offer(progress, layout)?;
            }
            progress.mapped = index + 1;
        }
        Ok(())
    })();
    match mapped {
        Ok(()) | Err(Error::Solve(..)) => Ok(result(progress)),
        Err(Error::Timeout) if progress.best.is_some() => Ok(result(progress)),
        Err(e) => Err(e),
    }
}

pub(super) fn regular(
    disk: &DiskInput,
    masks: &[u8],
    axes: &[usize],
    relax: bool,
    budget: &Budget,
) -> Result<Expanded, Error> {
    let border = disk
        .ring
        .iter()
        .map(|&v| disk.source.point(v))
        .collect::<Vec<_>>();
    let (_, _, bends) = inset::corners(&border);
    let chords = partitions(&border, &bends, budget)?;
    let mut trials = chords.clone();
    // On curled surfaces long sides have short chords. Prefer two strong
    // pairs of turns to the chord estimate for this last grid sweep.
    let half = border.len() / 2;
    trials.sort_by(|&(_, a, w), &(_, b, h)| {
        bends[b]
            .min(bends[(b + h) % half])
            .total_cmp(&bends[a].min(bends[(a + w) % half]))
    });
    // A sharp corner may yield a valid grid which misses the guide.
    // Compare the arc-ranked partition before reporting that miss.
    let source = RowSource::shared(disk, budget)?;
    let mut tried = BTreeSet::new();
    let mut closest = None;
    let mut best = f64::INFINITY;
    'orders: for order in [trials, chords] {
        for (_, corner, width) in order {
            if !tried.insert((corner, width)) {
                continue;
            }
            let corners = Some((corner, width));
            let layout = match fit(disk, &[], masks, axes, None, relax, false, corners, budget) {
                Ok(Some((layout, _))) => layout,
                Ok(None) => continue,
                Err(Error::Timeout) if closest.is_some() => break 'orders,
                Err(error) => return Err(error),
            };
            let gap = match layout_gap(&layout, &source, budget) {
                Err(Error::Timeout) => return Ok(closest.unwrap_or(layout)),
                result => result?,
            };
            let gap = gap * (layout.input.2.len() as f64 / source.area).sqrt();
            let score = crate::candidate_audit::Score::new(
                budget,
                None,
                vec![
                    ("gap", gap),
                    ("corner", corner as f64),
                    ("columns", width as f64),
                ],
                vec![gap],
            );
            let layout = layout.assessed(budget, "grid surface gap", score, &[]);
            if gap <= budget.surface_tolerance {
                return Ok(layout);
            }
            if gap < best {
                closest = Some(layout);
                best = gap;
            }
            break;
        }
    }
    if let Some(layout) = closest {
        return Ok(layout);
    }
    Err(Error::Solve(
        "No tested rectangular grid passed the checks on the original surface.",
        0,
    ))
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
    let (rim, points, faces) = layout.input.as_ref();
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
                    let Some((other, n)) = sides.insert((u.min(v), u.max(v)), (ids, normal)) else {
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
            let (result, _) = verified(
                *rim,
                trial,
                faces.clone(),
                Vec::new(),
                masks,
                axes,
                false,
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
                    .0;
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
