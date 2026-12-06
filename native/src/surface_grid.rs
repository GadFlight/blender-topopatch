use super::*;

pub(super) type Key = (Vec<usize>, Vec<usize>, usize, usize);
pub(super) struct Map {
    tree: TriangleDistance,
    uv: Vec<[Point; 3]>,
    physical: Vec<[Point; 3]>,
}

impl Map {
    fn new(disk: &DiskInput, corner: usize, w: usize, budget: &Budget) -> Result<Self, Error> {
        let n = disk.ring.len();
        let h = n / 2 - w;
        let mut vertices = disk.ring.clone();
        let boundary: BTreeSet<_> = vertices.iter().copied().collect();
        vertices.extend(disk.vertices.difference(&boundary).copied());
        let local: BTreeMap<_, _> = vertices.iter().enumerate().map(|(i, &v)| (v, i)).collect();
        let physical: Vec<_> = vertices.iter().map(|&v| disk.source.point(v)).collect();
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
        let mut uv = vec![[0.; 3]; vertices.len()];
        for i in 0..n {
            let (x, y) = if i < w {
                (i, 0)
            } else if i < w + h {
                (w, i - w)
            } else if i < 2 * w + h {
                (2 * w + h - i, h)
            } else {
                (0, n - i)
            };
            uv[(corner + i) % n] = [x as f64 / w as f64, y as f64 / h as f64, 0.];
        }
        crate::surface_coordinates::harmonic(&mut uv, n, &polygons, Some(&physical), budget)?;
        let mut flat = Vec::new();
        let mut surface = Vec::new();
        for face in &polygons {
            let coords: Vec<_> = face.iter().map(|&v| physical[v]).collect();
            for t in crate::tessellation::polygon_checked(&coords, &|| budget.check())? {
                let p = t.map(|i| uv[face[i]].map(|v| v as f32));
                if determinant(p) == 0. {
                    continue;
                }
                flat.push(p);
                surface.push(t.map(|i| coords[i]));
            }
        }
        if flat.is_empty() {
            return Err(Error::Solve("No area between the row coordinates.", 0));
        }
        Self::from_triangles(flat, surface, budget)
    }

    pub(super) fn from_triangles(
        flat: Vec<[Point; 3]>,
        surface: Vec<[Point; 3]>,
        budget: &Budget,
    ) -> Result<Self, Error> {
        Ok(Self {
            tree: TriangleDistance::new(flat.clone(), budget)?,
            uv: flat,
            physical: surface,
        })
    }

    pub(super) fn place(&self, station: [f64; 2], budget: &Budget) -> Result<Point, Error> {
        let p = [station[0] as f32, station[1] as f32, 0.];
        let (_, indices, dist) = self.tree.nearest(p, budget)?;
        if dist > 1e-5 {
            return Err(Error::Solve("A row crossing missed the source.", 0));
        }
        let i = indices[0] / 3;
        let [a, b, c] = self.uv[i];
        let det = determinant([a, b, c]);
        let u = determinant([a, p, c]) / det;
        let t = determinant([a, b, p]) / det;
        let [a, b, c] = self.physical[i];
        Ok(std::array::from_fn(|k| {
            a[k] + (b[k] - a[k]) * u + (c[k] - a[k]) * t
        }))
    }
}

fn determinant([a, b, c]: [Point; 3]) -> f32 {
    (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])
}

/// A notch can put the two sharpest turns two edges apart. Score all four side
/// arcs together before fixing a rectangular grid to those corners.
fn partitions(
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
    ranked.sort_by(|a, b| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1)).then(a.2.cmp(&b.2)));
    Ok(ranked)
}

/// Candidates a Rows grid fit has completed, and the best layout among them.
#[derive(Default)]
struct GridProgress {
    inset: usize,
    mapped: usize,
    best: Option<Expanded>,
    score: Option<f64>,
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
    if let Some(factor) = factor
        && fixed_corners.is_none()
    {
        let target = disk.faces.len() as f64 * factor;
        let (_, c, width) = partitions(&border, &bends, budget)?[0];
        let mut pairs = vec![(corner, w)];
        if (c, width) != (corner, w) {
            pairs.push((c, width));
        }
        let mut best = None;
        let mut error = f64::INFINITY;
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
                    let miss = (candidate.0.input.2.len() as f64 - target).abs();
                    if miss < error {
                        error = miss;
                        best = Some(candidate);
                        if miss <= (0.01 * target).max(0.5) {
                            break;
                        }
                    }
                }
                Err(Error::Timeout) if best.is_some() => break,
                Err(e) => return Err(e),
                Ok(None) => (),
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
    let source = RowSource::shared(disk, budget)?;
    let area = source.area;
    let mut local = GridProgress::default();
    let progress = &mut local;
    let result = |progress: &GridProgress| {
        progress.best.as_ref().map(|layout| {
            let labels = vec![slots.first().copied().unwrap_or(0); layout.input.2.len()];
            (layout.clone(), labels)
        })
    };
    let offer = |progress: &mut GridProgress, layout: Expanded| -> Result<(), Error> {
        // A density request moves the face count toward its target; a layout on the
        // other side of the source count, or level with it, is no step in that direction.
        let (made, source) = (layout.input.2.len() as f64, disk.faces.len() as f64);
        if factor.is_some() && (made - source) * (target - source) <= 0. && target != source {
            return Ok(());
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
        let (_, size, shape, tail, jump) =
            crate::density_quality::measure(&points, &faces, Some(area / target))
                .map_err(|message| Error::Solve(message, 0))?;
        let rating =
            3. * size + shape + tail + 0.5 * jump + 4. * (faces.len() as f64 / target).ln().abs();
        if trace {
            eprintln!(
                "fill rows offer count={} score={rating:.6} peel={peel}",
                faces.len()
            );
        }
        if rating < progress.score.unwrap_or(f64::INFINITY) {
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
                return Ok(());
            }
            progress.score = Some(rating);
            progress.best = Some(layout);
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
            match inset::build(disk, true, Some(k), masks, axes, relax, budget) {
                Ok((layout, _)) => offer(progress, layout)?,
                Err(Error::Solve(..)) => (),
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
            Map::new(disk, corner, w, budget).map(Arc::new)
        })?;
        let mut specs = Vec::new();
        specs.push(((w * h) as f64 - target, 0, 0, 0, true));
        if factor.is_some() {
            for x in 0..=3.min(w / 2) {
                for y in 0..=3.min(h / 2) {
                    let (cw, ch) = (w + 2 * x, h + 2 * y);
                    let first = cw * ch + n + 2 * (x + y);
                    let stride = 2 * (cw + ch);
                    let near = ((target - first as f64) / stride as f64)
                        .round_ties_even()
                        .max(0.) as usize
                        + 1;
                    for k in near.saturating_sub(1).max(1)..=near + 1 {
                        let count = first + (k - 1) * stride;
                        if count <= 65536 {
                            specs.push((count as f64 - target, x, y, k, true));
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
                            specs.push((count as f64 - target, xp, yp, k, false));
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
            specs.push(((w * h) as f64 - target, 0, 0, 0, true));
        }
        for (index, (_, x, y, k, uniform)) in specs.into_iter().enumerate().skip(progress.mapped) {
            let spec = (w, h, Vec::new(), 0);
            let (_, _, _, uv, mut faces, _) = if k == 0 {
                crate::layout::generate(&spec, n, || budget.check())?
            } else {
                crate::density_plan::band::fitted(&spec, [x, y, k], uniform, || budget.check())?
            };
            let mut points = border.clone();
            let stations = &uv[n..];
            let place = |&station| map.place(station, budget);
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
    for (_, corner, width) in partitions(&border, &bends, budget)? {
        if let Some((layout, _)) = fit(
            disk,
            &[],
            masks,
            axes,
            None,
            relax,
            false,
            Some((corner, width)),
            budget,
        )? {
            return Ok(layout);
        }
    }
    Err(Error::Solve(
        "No tested rectangular grid passed the checks on the original surface.",
        0,
    ))
}
