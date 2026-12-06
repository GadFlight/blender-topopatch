//! Transfer independently spaced transverse rows through contours on the measured surface.
use super::*;
use std::collections::BTreeMap;

type Edge = ([u32; 3], [u32; 3]);

struct SectionTriangle {
    points: [Point; 3],
    heights: [f64; 3],
    low: f64,
    high: f64,
}

fn section(tris: &[SectionTriangle], level: f64) -> Option<Vec<Point>> {
    let mut links = HashMap::<Edge, Vec<Edge>>::new();
    let mut coords = HashMap::new();
    for tri in tris.iter().filter(|t| t.low < level && t.high >= level) {
        let mut ends = Vec::with_capacity(2);
        for i in 0..3 {
            let j = (i + 1) % 3;
            let [a, b] = [tri.heights[i], tri.heights[j]];
            if (a < level) == (b < level) {
                continue;
            }
            let p = tri.points[i];
            let q = tri.points[j];
            let [u, v] = [p, q].map(|s| s.map(f32::to_bits));
            let key = if u < v { (u, v) } else { (v, u) };
            coords
                .entry(key)
                .or_insert_with(|| mix(p, q, (level - a) / (b - a)));
            ends.push(key);
        }
        let [a, b] = ends[..] else { return None };
        links.entry(a).or_default().push(b);
        links.entry(b).or_default().push(a);
    }
    let start = *links.keys().min()?;
    let mut current = start;
    let mut previous = None;
    let mut path = Vec::new();
    loop {
        path.push(coords[&current]);
        let neighbors = &links[&current];
        if neighbors.len() != 2 {
            return None;
        }
        let next = if Some(neighbors[0]) == previous {
            neighbors[1]
        } else {
            neighbors[0]
        };
        previous = Some(current);
        current = next;
        if current == start {
            break;
        }
        if path.len() >= links.len() {
            return None;
        }
    }
    (path.len() == links.len()).then_some(path)
}

fn stations(
    path: &[Point],
    fractions: &[f64],
    previous: &[Point],
    budget: &Budget,
) -> Result<Option<Vec<Point>>, Error> {
    let mut arc = vec![0.];
    for i in 0..path.len() {
        arc.push(arc[i] + length(path[i], path[(i + 1) % path.len()]));
    }
    let total = arc[path.len()];
    if total <= 0. {
        return Ok(None);
    }
    let at = |s: f64| {
        let x = s.rem_euclid(1.) * total;
        let i = arc
            .partition_point(|&a| a <= x)
            .saturating_sub(1)
            .min(path.len() - 1);
        mix(
            path[i],
            path[(i + 1) % path.len()],
            (x - arc[i]) / (arc[i + 1] - arc[i]).max(f64::MIN_POSITIVE),
        )
    };
    let n = fractions.len();
    // The squared station distances are nonnegative. Start at the closest
    // anchor and abandon a phase as soon as it cannot beat the best total.
    let mut phases = (0..n)
        .map(|i| {
            let delta = sub(at(i as f64 / n as f64), previous[0]);
            (dot(delta, delta), i)
        })
        .collect::<Vec<_>>();
    phases.sort_by(|a, b| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1)));
    let cost = |offset: f64, sign: f64, limit: f64| {
        let mut total = 0.;
        for (&s, &p) in fractions.iter().zip(previous) {
            let d = sub(at(offset + sign * s), p);
            total += f64::from(dot(d, d));
            if total > limit {
                break;
            }
        }
        total
    };
    let mut best = f64::INFINITY;
    let mut best_order = usize::MAX;
    let mut offset = 0.;
    let mut sign = 1.;
    for &(_, i) in &phases {
        budget.check()?;
        let phase = i as f64 / n as f64;
        for (orientation, direction) in [(0, 1.), (1, -1.)] {
            let order = orientation * n + i;
            let value = cost(phase, direction, best);
            if value < best || (value == best && order < best_order) {
                best = value;
                best_order = order;
                offset = phase;
                sign = direction;
            }
        }
    }
    let mut step = 0.5 / n as f64;
    for _ in 0..8 {
        let lo = offset - step;
        let hi = offset + step;
        let lower = cost(lo, sign, best);
        if lower <= best {
            offset = lo;
            best = lower;
        }
        let upper = cost(hi, sign, best);
        if upper < best {
            offset = hi;
            best = upper;
        }
        step *= 0.5;
    }
    Ok(Some(
        fractions.iter().map(|&s| at(offset + sign * s)).collect(),
    ))
}

/// A harmonic coordinate between the rim and distal tip has no interior extrema.
fn harmonic(
    source: &RowSource,
    rim: &[Point],
    budget: &Budget,
) -> Result<HashMap<[u32; 3], f64>, Error> {
    let mut ids = HashMap::new();
    let mut pts = Vec::new();
    let mut weights = std::collections::BTreeMap::new();
    for &tri in &source.triangles {
        let vs = tri.map(|p| {
            *ids.entry(p.map(f32::to_bits)).or_insert_with(|| {
                pts.push(p);
                pts.len() - 1
            })
        });
        for k in 0..3 {
            let i = (k + 1) % 3;
            let j = (k + 2) % 3;
            let [a, b] = [i, j].map(|v| sub(tri[v], tri[k]));
            let area = crate::vector::mathutils_length(cross(a, b));
            if area > 0. {
                let (u, v) = (vs[i], vs[j]);
                *weights.entry((u.min(v), u.max(v))).or_insert(0.) += f64::from(dot(a, b)) / area;
            }
        }
    }
    let mut fixed = vec![false; pts.len()];
    let mut distances = vec![f64::INFINITY; pts.len()];
    let mut queue = std::collections::BinaryHeap::new();
    for p in rim {
        let i = ids[&p.map(f32::to_bits)];
        fixed[i] = true;
        distances[i] = 0.;
        queue.push(std::cmp::Reverse((0_u64, i)));
    }
    // Measure along the surface so folding a distal section toward the rim
    // does not turn a nearer section into the pole of every generated ring.
    let mut neighbors = vec![Vec::new(); pts.len()];
    for &(i, j) in weights.keys() {
        let span = length(pts[i], pts[j]);
        neighbors[i].push((j, span));
        neighbors[j].push((i, span));
    }
    while let Some(std::cmp::Reverse((bits, i))) = queue.pop() {
        budget.check()?;
        let distance = f64::from_bits(bits);
        if distance > distances[i] {
            continue;
        }
        for &(j, span) in &neighbors[i] {
            let next = distance + span;
            if next < distances[j] {
                distances[j] = next;
                queue.push(std::cmp::Reverse((next.to_bits(), j)));
            }
        }
    }
    let tip = (0..pts.len())
        .filter(|&i| !fixed[i] && distances[i].is_finite())
        .max_by(|&i, &j| {
            distances[i]
                .total_cmp(&distances[j])
                .then_with(|| pts[i].map(f32::to_bits).cmp(&pts[j].map(f32::to_bits)))
        })
        .ok_or(Error::Solve(
            "Transverse rows need an interior point for the tip.",
            0,
        ))?;
    fixed[tip] = true;
    let mut diag = vec![0.; pts.len()];
    let mut adj = vec![Vec::new(); pts.len()];
    let mut rhs = vec![[0.; 3]; pts.len()];
    for ((u, v), w) in weights {
        let w = w.max(1e-8);
        for (i, j) in [(u, v), (v, u)] {
            if !fixed[i] {
                diag[i] += w;
                if j == tip {
                    rhs[i][0] += w;
                }
                if !fixed[j] {
                    adj[i].push((j, w));
                }
            }
        }
    }
    for (i, &f) in fixed.iter().enumerate() {
        if f {
            diag[i] = 1.;
        }
    }
    rhs[tip][0] = 1.;
    let sol =
        crate::diffusion::solve_checked(&diag, &adj, &rhs, 1e-10, budget.remaining(), &|| {
            budget.check()
        })?;
    Ok(ids.into_iter().map(|(p, i)| (p, sol[i][0])).collect())
}

fn unique_positions(points: impl Iterator<Item = Point>, budget: &Budget) -> Result<bool, Error> {
    let mut seen = std::collections::HashSet::new();
    for (i, p) in points.enumerate() {
        if i % 256 == 0 {
            budget.check()?;
        }
        if !seen.insert(p.map(f32::to_bits)) {
            return Ok(false);
        }
    }
    Ok(true)
}

fn working_surface(
    source: &RowSource,
    rim: &[Point],
    budget: &Budget,
) -> Result<Option<RowSource>, Error> {
    let fixed: BTreeSet<_> = rim.iter().map(|p| p.map(f32::to_bits)).collect();
    let mut neighbors = BTreeMap::<[u32; 3], BTreeSet<[u32; 3]>>::new();
    for tri in &source.triangles {
        budget.check()?;
        let v = tri.map(|p| p.map(f32::to_bits));
        for i in 0..3 {
            neighbors
                .entry(v[i])
                .or_default()
                .extend([v[(i + 1) % 3], v[(i + 2) % 3]]);
        }
    }
    let mut points: BTreeMap<_, _> = neighbors
        .keys()
        .map(|&v| (v, v.map(f32::from_bits)))
        .collect();
    for _ in 0..2 {
        let mut updated = points.clone();
        for (&v, adjacent) in &neighbors {
            budget.check()?;
            if !fixed.contains(&v) {
                let mean = crate::vector::mean(adjacent.iter().map(|i| points[i]));
                updated.insert(v, mix(points[&v], mean, 0.5));
            }
        }
        points = updated;
    }
    if !unique_positions(points.values().copied(), budget)? {
        return Ok(None);
    }
    RowSource::from_triangles(
        source
            .triangles
            .iter()
            .map(|tri| tri.map(|p| points[&p.map(f32::to_bits)]))
            .collect(),
        budget,
    )
    .map(Some)
}

fn adjacent_vertices(count: usize, faces: &[Vec<usize>]) -> Vec<BTreeSet<usize>> {
    let mut neighbors = vec![BTreeSet::new(); count];
    for f in faces {
        for (&i, &j) in f.iter().zip(f.iter().cycle().skip(1)) {
            neighbors[i].insert(j);
            neighbors[j].insert(i);
        }
    }
    neighbors
}

fn settle_cells(
    points: &mut [Point],
    faces: &[Vec<usize>],
    boundary: usize,
    budget: &Budget,
) -> Result<bool, Error> {
    let neighbors = adjacent_vertices(points.len(), faces);
    for _ in 0..12 {
        budget.check()?;
        let mut changed = BTreeSet::new();
        for f in faces {
            if !crate::face_checks::valid_indexed(points, f) {
                changed.extend(f.iter().copied().filter(|&v| v >= boundary));
            }
        }
        if changed.is_empty() {
            return Ok(true);
        }
        let next: Vec<_> = changed
            .iter()
            .map(|&i| {
                let mean = crate::vector::mean(neighbors[i].iter().map(|&j| points[j]));
                (i, mix(points[i], mean, 0.45))
            })
            .collect();
        for (i, p) in next {
            points[i] = p;
        }
    }
    Ok(faces
        .iter()
        .all(|f| crate::face_checks::valid_indexed(points, f)))
}

pub(super) fn fit_coverage(
    points: &mut [Point],
    faces: &[Vec<usize>],
    boundary: usize,
    source: &RowSource,
    budget: &Budget,
) -> Result<bool, Error> {
    use crate::vector::{add, scale};
    let neighbors = adjacent_vertices(points.len(), faces);
    let limit = budget.surface_tolerance * (source.area / faces.len() as f64).sqrt();
    for _ in 0..40 {
        budget.check()?;
        let mut ids = Vec::with_capacity(2 * faces.len());
        for f in faces {
            let xyz: Vec<_> = f.iter().map(|&i| points[i]).collect();
            ids.extend(
                crate::face_checks::triangles(&xyz)
                    .into_iter()
                    .map(|tri| tri.map(|j| f[j])),
            );
        }
        let triangles: Vec<_> = ids.iter().map(|t| t.map(|i| points[i])).collect();
        let guide = TriangleDistance::new(triangles.clone(), budget)?;
        let mut moves = vec![([0.; 3], 0usize); points.len()];
        let mut worst = 0f64;
        let mut correct = |corners: &[usize], from: Point, to: Point, distance: f64| {
            worst = worst.max(distance);
            if distance > limit * 0.96 {
                let delta = scale(sub(to, from), 1. - limit * 0.92 / distance);
                for &i in corners.iter().filter(|&&i| i >= boundary) {
                    moves[i].0 = add(moves[i].0, delta);
                    moves[i].1 += 1;
                }
            }
        };
        for &sample in source.samples(budget)? {
            let (hit, t, d) = guide.nearest(sample, budget)?;
            correct(&ids[t[0] / 3], hit, sample, d);
        }
        for (i, &p) in points.iter().enumerate() {
            let (hit, _, d) = source.guide.nearest(p, budget)?;
            correct(&[i], p, hit, d);
        }
        for (t, corners) in triangles.iter().zip(&ids) {
            let p = crate::vector::mean(t.iter().copied());
            let (hit, _, d) = source.guide.nearest(p, budget)?;
            correct(corners, p, hit, d);
        }
        if worst <= limit {
            return Ok(true);
        }
        if moves.iter().all(|(_, n)| *n == 0) {
            return Ok(false);
        }
        for (p, n) in &mut moves {
            if *n > 0 {
                *p = scale(*p, 1. / *n as f64);
            }
        }
        // Spread corrections across adjacent rows to keep isolated pulls from folding a cell.
        for _ in 0..3 {
            let mut next = Vec::new();
            for i in boundary..points.len() {
                if moves[i].1 != 0 {
                    continue;
                }
                let mut sum = [0.; 3];
                let mut count = 0;
                for &j in &neighbors[i] {
                    if moves[j].1 != 0 {
                        sum = add(sum, moves[j].0);
                        count += 1;
                    }
                }
                if count > 0 {
                    next.push((i, scale(sum, 0.7 / count as f64)));
                }
            }
            for (i, p) in next {
                moves[i] = (p, 1);
            }
        }
        for (p, (delta, _)) in points.iter_mut().zip(moves) {
            *p = add(*p, scale(delta, 0.2));
        }
    }
    Ok(false)
}

#[allow(clippy::too_many_arguments)]
pub(super) fn build(
    disk: &DiskInput,
    slot: i32,
    masks: &[u8],
    axes: &[usize],
    factor: Option<f64>,
    spacing: usize,
    relax: bool,
    inset_request: Option<(bool, Option<usize>)>,
    budget: &Budget,
) -> Result<Option<(Expanded, Vec<i32>, usize)>, Error> {
    // Section edges use endpoint coordinates as keys. Distinct mesh vertices
    // at the same position would join unrelated paths through a touching fold.
    if !unique_positions(disk.vertices.iter().map(|&v| disk.source.point(v)), budget)? {
        return Ok(None);
    }
    let physical = RowSource::shared(disk, budget)?;
    let rim: Vec<_> = disk.ring.iter().map(|&v| disk.source.point(v)).collect();
    let folded = crate::circle_relax::border_plane(&rim).is_some_and(|(_, normal)| {
        let mut forward = false;
        let mut backward = false;
        physical.triangles.iter().any(|&[a, b, c]| {
            let face = cross(sub(b, a), sub(c, a));
            let projected = dot(face, normal);
            let epsilon = 1e-6 * dot(face, face).sqrt();
            forward |= projected > epsilon;
            backward |= projected < -epsilon;
            forward && backward
        })
    });
    let run = |source: &RowSource,
               transfer: bool|
     -> Result<Option<(Expanded, Vec<i32>, usize)>, Error> {
        let n = rim.len();
        let circ = perimeter(&rim);
        let target = factor.map_or_else(
            || physical.area / (spacing as f64 * circ / n as f64).powi(2),
            |f| f * disk.faces.len() as f64,
        );
        let boundary = n;
        let ideal = circ / (source.area / target).sqrt();
        // A free station count can give the quad cap a single vertex at the tip.
        // A transition connects at most three outer edges to each inner edge.
        let reduced =
            ((ideal / 8.).round() as usize * 8).clamp(n.div_ceil(3).next_multiple_of(8).min(n), n);
        let n = if inset_request.is_none() && target < (n / 4 * (n / 2 - n / 4) + 4 * n) as f64 {
            reduced
        } else {
            n
        };
        let fan = inset_request.is_some_and(|(grid, _)| !grid);
        if !target.is_finite() || target <= 0. || target > 65536. {
            return Ok(None);
        }
        let min_width = if n < boundary {
            4.max(2 * boundary.div_ceil(6)).max(n.saturating_sub(8))
        } else {
            n
        };
        let min_core = if fan {
            min_width
        } else {
            min_width / 4 * (min_width / 2 - min_width / 4)
        };
        if (inset_request.is_none() && min_core as f64 > target) || min_core > 65536 {
            return Ok(None);
        }
        let heights = match harmonic(source, &rim, budget) {
            Ok(heights) => heights,
            Err(Error::Solve(..)) => return Ok(None),
            Err(error) => return Err(error),
        };
        let mut tris = Vec::new();
        // Intersecting a linear field with a triangle gives a quadratic area
        // fraction. Centroid-only quantiles collapse rows on regularly sampled tubes.
        const BINS: usize = 2048;
        let mut cdf = vec![0.; BINS + 1];
        let mut completed = vec![0.; BINS + 1];
        for &points in &source.triangles {
            budget.check()?;
            let h = points.map(|p| heights[&p.map(f32::to_bits)]);
            let low = h.into_iter().fold(f64::INFINITY, f64::min);
            let high = h.into_iter().fold(0., f64::max);
            tris.push(SectionTriangle {
                points,
                heights: h,
                low,
                high,
            });
            let mut sorted = h;
            sorted.sort_by(f64::total_cmp);
            let [lo, mid, hi] = sorted;
            let area = area(&[points]);
            let end = (hi * BINS as f64).ceil().clamp(0., BINS as f64) as usize;
            completed[end] += area;
            let begin = (lo * BINS as f64).ceil().clamp(0., end as f64) as usize;
            for (i, value) in cdf.iter_mut().enumerate().take(end).skip(begin) {
                let x = i as f64 / BINS as f64;
                let frac = if x <= lo {
                    0.
                } else if x < mid {
                    (x - lo).powi(2) / ((mid - lo) * (hi - lo))
                } else {
                    1. - (hi - x).powi(2) / ((hi - mid) * (hi - lo))
                };
                *value += frac * area;
            }
        }
        let mut sum = 0.;
        for (v, amount) in cdf.iter_mut().zip(completed) {
            sum += amount;
            *v += sum;
        }
        let level = |a: f64| {
            let i = cdf.partition_point(|&v| v < a).clamp(1, BINS);
            ((i - 1) as f64 + (a - cdf[i - 1]) / (cdf[i] - cdf[i - 1]).max(f64::MIN_POSITIVE))
                / BINS as f64
        };
        let counts = |n: usize| {
            let collar = if n < boundary { (n + boundary) / 2 } else { 0 };
            let core = if fan { n } else { n / 4 * (n / 2 - n / 4) };
            let rows = inset_request
                .and_then(|(_, count)| count)
                .unwrap_or_else(|| {
                    ((target - (core + collar) as f64) / n as f64)
                        .round()
                        .max(1.) as usize
                });
            (rows, core, collar)
        };
        let fit = |n: usize,
                   rows: usize,
                   phase: usize|
         -> Result<Option<(Expanded, Vec<i32>, usize)>, Error> {
            budget.check()?;
            let (_, core, collar) = counts(n);
            if rows.saturating_mul(n).saturating_add(core + collar) > 65536
                || (inset_request.is_none() && core as f64 > target)
            {
                return Ok(None);
            }
            let mut points = rim.clone();
            points.rotate_left(phase);
            let mut faces = Vec::new();
            let total = rows * n + core + collar;
            let mut outer_frac = vec![0.; boundary];
            for i in 1..boundary {
                outer_frac[i] = outer_frac[i - 1] + length(points[i - 1], points[i]) / circ;
            }
            let mut fractions = outer_frac.clone();
            if collar > 0 {
                let reductions = (boundary - n) / 2;
                let outer: Vec<_> = (0..=n).map(|i| i + 2 * (i * reductions / n)).collect();
                fractions = (0..n).map(|i| outer_frac[outer[i]]).collect();
                let prev: Vec<_> = outer[..n].iter().map(|&i| points[i]).collect();
                let Some(path) = section(&tris, level(sum * collar as f64 / total as f64)) else {
                    return Ok(None);
                };
                let Some(row) = stations(&path, &fractions, &prev, budget)? else {
                    return Ok(None);
                };
                points.extend(row);
                for i in 0..n {
                    let (mut a, b) = (outer[i], outer[i + 1]);
                    if b - a == 3 {
                        faces.push(vec![a, a + 1, a + 2, boundary + i]);
                        a += 2;
                    }
                    faces.push(vec![a, b % boundary, boundary + (i + 1) % n, boundary + i]);
                }
            }
            for i in 1..=rows {
                budget.check()?;
                let mut a = sum * (collar + i * n) as f64 / total as f64;
                if fan {
                    // At a pole, equal radial spacing encloses quadratically less area.
                    let taper = (n / 4).min(rows);
                    if i > rows - taper {
                        let left = (rows + 1 - i) as f64;
                        a = sum
                            * (1. - n as f64 * left * left / ((taper + 1) as f64 * total as f64));
                    }
                }
                let Some(path) = section(&tris, level(a)) else {
                    if std::env::var_os("TOPOPATCH_TRACE_FILL_WORKFLOW").is_some() {
                        eprintln!("transverse section failed {i}/{rows}");
                    }
                    return Ok(None);
                };
                let start = points.len();
                let Some(row) = stations(&path, &fractions, &points[start - n..], budget)? else {
                    return Ok(None);
                };
                points.extend(row);
                for j in 0..n {
                    let k = (j + 1) % n;
                    faces.push(vec![start - n + j, start - n + k, start + k, start + j]);
                }
            }
            let last = (points.len() - n..points.len()).collect::<Vec<_>>();
            if fan {
                let tip = heights
                    .iter()
                    .max_by(|a, b| a.1.total_cmp(b.1))
                    .unwrap()
                    .0
                    .map(f32::from_bits);
                let end = points.len();
                points.push(tip);
                for i in 0..n {
                    faces.push(vec![last[i], last[(i + 1) % n], end]);
                }
            } else {
                let w = n / 4;
                let h = n / 2 - w;
                let grid = cap(&last, w, &mut points, &mut faces, None, |_, _| Ok(()))?;
                let mut previous = last;
                let mut previous_frac = fractions;
                let mut inset = 1;
                while 2 * inset < w && 2 * inset < h {
                    let (x, y) = (w - 2 * inset, h - 2 * inset);
                    let ids: Vec<_> = (0..x)
                        .map(|k| (k, 0))
                        .chain((0..y).map(|k| (x, k)))
                        .chain((0..x).map(|k| (x - k, y)))
                        .chain((0..y).map(|k| (0, y - k)))
                        .map(|(i, j)| grid[(j + inset) * (w + 1) + i + inset])
                        .collect();
                    let sample: Vec<_> = (0..ids.len())
                        .map(|k| k as f64 / ids.len() as f64)
                        .collect();
                    let guide: Vec<_> = sample
                        .iter()
                        .map(|&t| {
                            let idx = previous_frac.partition_point(|&a| a <= t).saturating_sub(1);
                            let next = (idx + 1) % previous.len();
                            let hi = if next == 0 { 1. } else { previous_frac[next] };
                            mix(
                                points[previous[idx]],
                                points[previous[next]],
                                (t - previous_frac[idx]) / (hi - previous_frac[idx]),
                            )
                        })
                        .collect();
                    let a = sum * (1. - (x * y) as f64 / total as f64);
                    let Some(path) = section(&tris, level(a)) else {
                        return Ok(None);
                    };
                    let Some(row) = stations(&path, &sample, &guide, budget)? else {
                        return Ok(None);
                    };
                    for (&id, p) in ids.iter().zip(row) {
                        points[id] = p;
                    }
                    previous = ids;
                    previous_frac = sample;
                    inset += 1;
                }
                if w >= 2 * inset && h >= 2 * inset {
                    for j in inset..=h - inset {
                        for i in inset..=w - inset {
                            let p = mix(
                                points[grid[j * (w + 1) + inset - 1]],
                                points[grid[j * (w + 1) + w - inset + 1]],
                                (i - inset + 1) as f64 / (w - 2 * inset + 2) as f64,
                            );
                            points[grid[j * (w + 1) + i]] = source.guide.nearest(p, budget)?.0;
                        }
                    }
                }
                if w.is_multiple_of(2) && h.is_multiple_of(2) {
                    let tip = heights
                        .iter()
                        .max_by(|a, b| a.1.total_cmp(b.1))
                        .unwrap()
                        .0
                        .map(f32::from_bits);
                    points[grid[(h / 2) * (w + 1) + w / 2]] = tip;
                }
            }
            if phase > 0 {
                points[..boundary].rotate_right(phase);
                for v in faces.iter_mut().flatten().filter(|v| **v < boundary) {
                    *v = (*v + phase) % boundary;
                }
            }
            let labels = vec![slot; faces.len()];
            if transfer {
                for p in &mut points[boundary..] {
                    let (hit, ids, _) = source.guide.nearest(*p, budget)?;
                    let idx = ids[0] / 3;
                    let [a, b, c] = source.triangles[idx];
                    let n = cross(sub(b, a), sub(c, a));
                    let denom = dot(n, n);
                    if denom <= 0. {
                        return Ok(None);
                    }
                    let u = dot(cross(sub(hit, a), sub(c, a)), n) / denom;
                    let v = dot(cross(sub(b, a), sub(hit, a)), n) / denom;
                    let [a, b, c] = physical.triangles[idx];
                    *p = std::array::from_fn(|i| a[i] + u * (b[i] - a[i]) + v * (c[i] - a[i]));
                }
            }
            let check = |pts| {
                verified(
                    boundary,
                    pts,
                    faces.clone(),
                    labels.clone(),
                    masks,
                    axes,
                    relax,
                    &[],
                    physical.area,
                    &physical,
                    budget,
                )
            };
            let result = if folded {
                let mut first = check(points.clone());
                if matches!(first, Err(Error::Solve(_, 0)))
                    && faces
                        .iter()
                        .any(|f| !crate::face_checks::valid_indexed(&points, f))
                    && settle_cells(&mut points, &faces, boundary, budget)?
                {
                    first = check(points.clone());
                }
                if matches!(
                    first,
                    Err(Error::Solve(_, crate::errors::reason::SURFACE_SPAN))
                ) && fit_coverage(&mut points, &faces, boundary, &physical, budget)?
                {
                    check(points)
                } else {
                    first
                }
            } else {
                verified(
                    boundary,
                    points,
                    faces,
                    labels,
                    masks,
                    axes,
                    relax,
                    &[],
                    physical.area,
                    &physical,
                    budget,
                )
            };
            match result {
                Ok((layout, labels)) => {
                    if folded
                        && !crate::region_context::untangle::layout_clear(
                            &disk.source,
                            &disk.ring,
                            &disk.faces,
                            &layout.input.1,
                            &layout.input.2,
                            budget,
                        )?
                    {
                        Ok(None)
                    } else {
                        Ok(Some((layout, labels, rows)))
                    }
                }
                Err(error @ Error::Solve(..)) => {
                    if std::env::var_os("TOPOPATCH_TRACE_FILL_WORKFLOW").is_some() {
                        eprintln!("transverse {rows} rows: {error:?}");
                    }
                    Ok(None)
                }
                Err(error) => Err(error),
            }
        };
        // A deadline ends optional improvement, but completed candidates remain usable.
        let search = |choices: &[(usize, usize, usize)], incumbent: Option<_>| {
            use std::sync::atomic::{AtomicBool, Ordering};
            let timed_out = AtomicBool::new(false);
            let result = choices
                .par_iter()
                .find_map_first(|&(width, count, phase)| match fit(width, count, phase) {
                    Err(Error::Timeout) => {
                        timed_out.store(true, Ordering::Relaxed);
                        None
                    }
                    outcome => outcome.transpose(),
                })
                .transpose()?
                .or(incumbent);
            if result.is_none() && timed_out.load(Ordering::Relaxed) {
                Err(Error::Timeout)
            } else {
                Ok(result)
            }
        };
        let (rows, core, collar) = counts(n);
        let first = fit(n, rows, 0)?;
        if transfer && first.is_none() && collar == 0 {
            // The ring count sets the surface spacing. Changing the cap's corner
            // positions also changes which chords cross a tight fold.
            let mut alternatives = Vec::new();
            let fixed = inset_request.and_then(|(_, count)| count).is_some();
            let phases = if fan { 1 } else { (n / 4).min(4) };
            for count in [rows, rows + 1, rows.saturating_sub(1), rows + 2] {
                if fixed && count != rows || count == 0 && rows != 0 {
                    continue;
                }
                for phase in 0..phases {
                    if (count, phase) != (rows, 0) && !alternatives.contains(&(n, count, phase)) {
                        alternatives.push((n, count, phase));
                    }
                }
            }
            return search(&alternatives, None);
        }
        let initial_error = ((rows * n + core + collar) as f64 - target).abs();
        if collar == 0 || (first.is_some() && initial_error <= n as f64 * 0.5) {
            return Ok(first);
        }
        // The requested area fixes the initial count. A coarse chord through a
        // bend can need extra rows to pass the physical coverage check.
        let phases = boundary.min(8);
        let mut alternatives = Vec::new();
        for width in (min_width..=n.saturating_add(8).min(boundary - 2)).step_by(2) {
            let (rows, core, collar) = counts(width);
            for count in rows..=rows + ((target * 0.3 / width as f64).ceil() as usize) {
                let err = ((width * count + core + collar) as f64 - target).abs();
                for phase in 0..phases {
                    if (width, count, phase) != (n, counts(n).0, 0) {
                        if first.is_some() && err >= initial_error {
                            continue;
                        }
                        alternatives.push((err, width.abs_diff(n), phase, width, count));
                    }
                }
            }
        }
        alternatives.sort_by(|a, b| a.partial_cmp(b).unwrap());
        let choices: Vec<_> = alternatives
            .into_iter()
            .map(|(_, _, phase, width, count)| (width, count, phase))
            .collect();
        search(&choices, first)
    };
    let result = run(&physical, false)?;
    if result.is_some() || !folded {
        return Ok(result);
    }
    let Some(chart) = working_surface(&physical, &rim, budget)? else {
        return Ok(None);
    };
    run(&chart, true)
}
