//! Fit adjacent material strips together with a monotone sequence of row widths.
use crate::{
    Point64,
    budget::{Budget, valid_seconds},
    errors::Error,
    material_crossings::{Layout, arcs, fit},
    region_context::untangle::LayoutBoundary,
    surface_projector::TriangleDistance,
    vector::distance,
};
use pyo3::prelude::*;
use rayon::prelude::*;
use std::collections::{BTreeMap, BTreeSet};

struct Piece {
    points: Vec<Point64>,
    faces: Vec<Vec<usize>>,
    mean: f64,
    worst: f64,
}
const PIECES_PER_COUNT: usize = 3;
const FINALISTS: usize = 8;

type Edge = (usize, usize);
type Opposites = BTreeMap<Edge, Vec<(Edge, i32)>>;

/// Split quad rows through material interfaces, sharing each edge sample.
pub(crate) fn crossing_rows(
    source: &Layout,
    masks: &[u8],
    axes: &[usize],
    target: f64,
    budget: &Budget,
) -> Result<(Vec<Layout>, bool), Error> {
    let (points, faces, slots) = source;
    if target <= faces.len() as f64 || faces.iter().any(|f| f.len() != 4) {
        return Ok((Vec::new(), false));
    }
    let edge = crate::vector::edge;
    let mut links = Opposites::new();
    for (f, &slot) in faces.iter().zip(slots) {
        budget.check()?;
        let sides: [Edge; 4] = std::array::from_fn(|i| edge(f[i], f[(i + 1) % 4]));
        for i in 0..4 {
            links
                .entry(sides[i])
                .or_default()
                .push((sides[(i + 2) % 4], slot));
        }
    }
    let mut remaining: BTreeSet<_> = links.keys().copied().collect();
    let mut rows = Vec::new();
    while let Some(first) = remaining.pop_first() {
        budget.check()?;
        let mut row = BTreeSet::from([first]);
        let mut work = vec![first];
        while let Some(e) = work.pop() {
            budget.check()?;
            for &(opposite, _) in &links[&e] {
                if remaining.remove(&opposite) {
                    row.insert(opposite);
                    work.push(opposite);
                }
            }
        }
        if row.iter().all(|e| links[e].len() == 2) {
            rows.push(row);
        }
    }
    let Some(maps) = crate::reflection::maps(
        points,
        faces,
        masks,
        crate::reflection::MIRROR_DISTANCE,
        budget.remaining(),
    )?
    else {
        return Ok((Vec::new(), false));
    };
    let owners: BTreeMap<_, _> = rows
        .iter()
        .enumerate()
        .flat_map(|(i, row)| row.iter().map(move |&e| (e, i)))
        .collect();
    let mut seen = BTreeSet::new();
    let mut groups = Vec::new();
    for (i, row) in rows.iter().enumerate() {
        if seen.contains(&i) || !row.iter().any(|e| links[e][0].1 != links[e][1].1) {
            continue;
        }
        let owners = &owners;
        let Some(images) = maps
            .iter()
            .flat_map(|map| {
                row.iter()
                    .map(move |&(a, b)| owners.get(&edge(map[a], map[b])).copied())
            })
            .collect::<Option<BTreeSet<_>>>()
        else {
            continue;
        };
        let group: BTreeSet<_> = images.into_iter().chain([i]).collect();
        let cuts: BTreeSet<_> = group
            .iter()
            .flat_map(|&j| rows[j].iter().copied())
            .collect();
        seen.extend(group);
        let width = cuts
            .iter()
            .map(|&(a, b)| distance(points[a], points[b]))
            .sum::<f64>()
            / cuts.len() as f64;
        groups.push((width, cuts));
    }
    groups.sort_by(|a, b| b.0.total_cmp(&a.0));
    let mut layouts = Vec::new();
    let mut combined = BTreeSet::new();
    for (_, cuts) in groups.into_iter().take(FINALISTS) {
        let previous = combined.len();
        combined.extend(cuts.iter().copied());
        for split in [&cuts, &combined]
            .into_iter()
            .take(if previous == 0 { 1 } else { 2 })
        {
            match split_rows(source, split, axes, target, budget) {
                Ok(Some(layout)) => layouts.push(layout),
                Ok(None) => (),
                Err(Error::Timeout) => return Ok((layouts, true)),
                Err(error) => return Err(error),
            }
        }
    }
    Ok((layouts, false))
}

fn split_rows(
    source: &Layout,
    split: &BTreeSet<Edge>,
    axes: &[usize],
    target: f64,
    budget: &Budget,
) -> Result<Option<Layout>, Error> {
    let (points, faces, slots) = source;
    if faces.len() + split.len() > 65536 {
        return Ok(None);
    }
    let edge = crate::vector::edge;
    let mut coords = points.clone();
    let middle: BTreeMap<_, _> = split
        .iter()
        .map(|&(a, b)| {
            let v = coords.len();
            coords.push(interpolate(points[a], points[b], 0.5));
            ((a, b), v)
        })
        .collect();
    let mut polys = Vec::new();
    let mut labels = Vec::new();
    for (f, &slot) in faces.iter().zip(slots) {
        budget.check()?;
        let start = polys.len();
        let mids: [Option<usize>; 4] =
            std::array::from_fn(|i| middle.get(&edge(f[i], f[(i + 1) % 4])).copied());
        if let [Some(a), Some(b), Some(c), Some(d)] = mids {
            let center = coords.len();
            coords.push(std::array::from_fn(|k| {
                f.iter().map(|&v| points[v][k]).sum::<f64>() * 0.25
            }));
            polys.extend([
                vec![f[0], a, center, d],
                vec![f[1], b, center, a],
                vec![f[2], c, center, b],
                vec![f[3], d, center, c],
            ]);
        } else if let Some(i) = mids.iter().position(Option::is_some) {
            let (Some(a), Some(b)) = (mids[i], mids[(i + 2) % 4]) else {
                return Ok(None);
            };
            polys.extend([
                vec![a, f[(i + 1) % 4], f[(i + 2) % 4], b],
                vec![b, f[(i + 3) % 4], f[i], a],
            ]);
        } else {
            polys.push(f.clone());
            labels.push(slot);
            continue;
        }
        if polys[start..].iter().any(|f| {
            axes.iter().any(|&axis| {
                let tol = crate::reflection::MIRROR_DISTANCE;
                f.iter().any(|&v| coords[v][axis] < -tol)
                    && f.iter().any(|&v| coords[v][axis] > tol)
            })
        }) {
            return Ok(None);
        }
        labels.resize(polys.len(), slot);
    }
    Ok(
        (polys.len() <= 65536 && (polys.len() as f64 - target).abs() < target - faces.len() as f64)
            .then_some((coords, polys, labels)),
    )
}

fn interpolate(a: Point64, b: Point64, t: f64) -> Point64 {
    std::array::from_fn(|i| a[i] + (b[i] - a[i]) * t)
}
fn sample(row: &[Point64], t: f64) -> Point64 {
    let u = t * (row.len() - 1) as f64;
    let i = (u as usize).min(row.len() - 2);
    interpolate(row[i], row[i + 1], u - i as f64)
}
fn uniform(row: &[Point64], count: usize) -> Vec<Point64> {
    let mut lengths = vec![0.];
    for w in row.windows(2) {
        lengths.push(lengths.last().unwrap() + distance(w[0], w[1]));
    }
    let total = *lengths.last().unwrap();
    (0..=count)
        .map(|i| {
            let d = i as f64 / count as f64 * total;
            let j = lengths
                .partition_point(|&v| v < d)
                .saturating_sub(1)
                .min(row.len() - 2);
            interpolate(
                row[j],
                row[j + 1],
                ((d - lengths[j]) / (lengths[j + 1] - lengths[j]).max(1e-30)).clamp(0., 1.),
            )
        })
        .collect()
}
fn resample(
    row: &[Point64],
    count: usize,
    axis: Option<usize>,
    budget: &Budget,
) -> Result<Option<Vec<Point64>>, Error> {
    if axis.is_none() {
        return fit(row, &uniform(row, count), budget);
    }
    let a = axis.unwrap();
    let center: Vec<_> = (0..row.len())
        .filter(|&i| row[i][a].abs() <= crate::reflection::MIRROR_DISTANCE)
        .collect();
    if center.len() != 1 || center[0] == 0 || center[0] + 1 == row.len() || !count.is_multiple_of(2)
    {
        return Ok(None);
    }
    let l = &row[..=center[0]];
    let r = &row[center[0]..];
    let Some(mut first) = fit(l, &uniform(l, count / 2), budget)? else {
        return Ok(None);
    };
    let targets: Vec<_> = first
        .iter()
        .rev()
        .map(|p| {
            let mut v = *p;
            v[a] = -v[a];
            v
        })
        .collect();
    let Some(second) = fit(r, &targets, budget)? else {
        return Ok(None);
    };
    first.extend_from_slice(&second[1..]);
    Ok(Some(first))
}

fn pieces(
    top: &[Point64],
    bottom: &[Point64],
    mirror: bool,
    forward: bool,
    surface: &TriangleDistance,
    budget: &Budget,
) -> Result<Vec<Piece>, Error> {
    let halves = if mirror { 2 } else { 1 };
    let (a, b) = ((top.len() - 1) / halves, (bottom.len() - 1) / halves);
    if a.abs_diff(b) % 2 != 0 || a.abs_diff(b) / 2 > a.min(b) {
        return Ok(vec![]);
    }
    let mut out = BTreeMap::<usize, Vec<(f64, Piece)>>::new();
    let mut shapes = BTreeSet::new();
    let changes = a.abs_diff(b) / 2;
    let max_span = a.max(b).div_ceil(changes.max(1));
    for extra in 0..=if changes == 0 {
        0
    } else {
        max_span.saturating_sub(3).min(12)
    } {
        for phase in 0..if changes == 0 { 1 } else { 5 } {
            let (uv, faces, h) =
                crate::band_build::sector_layout(a, b, 1, phase, false, Some(extra), budget)?;
            if h != 1 || !shapes.insert(faces.clone()) {
                continue;
            }
            let mut points = top.to_vec();
            points.extend_from_slice(bottom);
            let mut polys = Vec::new();
            for side in 0..halves {
                let mut ids = Vec::with_capacity(uv.len());
                for &(lo, hi, v) in &uv {
                    let u = if side == 0 {
                        lo / halves as f64
                    } else {
                        1. - lo / 2.
                    };
                    let t = if side == 0 {
                        hi / halves as f64
                    } else {
                        1. - hi / 2.
                    };
                    let idx = if v == 0. {
                        (u * (top.len() - 1) as f64).round() as usize
                    } else if v == 1. {
                        top.len() + (t * (bottom.len() - 1) as f64).round() as usize
                    } else {
                        let p = interpolate(sample(top, u), sample(bottom, t), v);
                        let t = (1. - v) * u + v * t;
                        let last = top.len() - 1;
                        let end = bottom.len() - 1;
                        let j = v.round_ties_even();
                        let p: Point64 = std::array::from_fn(|i| {
                            p[i] + (j - v)
                                * ((1. - t) * (bottom[0][i] - top[0][i])
                                    + t * (bottom[end][i] - top[last][i]))
                        });
                        let q = surface.nearest(p.map(|x| x as f32), budget)?.0;
                        points.push(q.map(f64::from));
                        points.len() - 1
                    };
                    ids.push(idx);
                }
                for face in &faces {
                    let mut f: Vec<_> = face.iter().map(|&i| ids[i]).collect();
                    if (side == 0) == forward {
                        f.reverse();
                    }
                    polys.push(f);
                }
            }
            let coords: Vec<_> = points.iter().map(|p| p.map(|v| v as f32)).collect();
            if !polys.iter_mut().all(|f| {
                if !crate::face_checks::valid_indexed(&coords, f) {
                    f.rotate_left(1);
                }
                crate::face_checks::valid_indexed(&coords, f)
            }) {
                continue;
            }
            let [mean, worst, _] =
                crate::explore::polygon_shape_checked(&points, &polys, &|| budget.check())?;
            let cost = 2. * mean.ln() + 0.5 * worst.ln();
            let offers = out.entry(polys.len()).or_default();
            if offers.len() == PIECES_PER_COUNT && offers.last().unwrap().0 <= cost {
                continue;
            }
            if crate::band_intersection::valid(&coords, &polys, budget)? {
                offers.push((
                    cost,
                    Piece {
                        points,
                        faces: polys,
                        mean,
                        worst,
                    },
                ));
                offers.sort_by(|a, b| a.0.total_cmp(&b.0));
                offers.truncate(PIECES_PER_COUNT);
            }
        }
    }
    Ok(out
        .into_values()
        .flatten()
        .map(|(_, piece)| piece)
        .collect())
}

struct BandRows {
    slot: i32,
    upper: Vec<usize>,
    lower: Vec<usize>,
}
fn join(
    rim: &[Point64],
    rows: &[BandRows; 3],
    strips: [&Piece; 3],
    first: &[Point64],
    second: &[Point64],
) -> Layout {
    let mut pts = rim.to_vec();
    pts.extend_from_slice(&first[1..first.len() - 1]);
    pts.extend_from_slice(&second[1..second.len() - 1]);
    let mut fs = Vec::new();
    let mut slots = Vec::new();
    for (row, piece) in rows.iter().zip(strips) {
        let mut ids = row.upper.clone();
        ids.extend_from_slice(&row.lower);
        let shared = ids.len();
        ids.extend(pts.len()..pts.len() + piece.points.len() - shared);
        pts.extend_from_slice(&piece.points[shared..]);
        for f in &piece.faces {
            fs.push(f.iter().map(|&v| ids[v]).collect());
            slots.push(row.slot);
        }
    }
    (pts, fs, slots)
}

#[pyfunction]
pub(crate) fn material_strips(
    py: Python<'_>,
    rim: usize,
    source: Layout,
    masks: Vec<u8>,
    target: f64,
    seconds: Option<f64>,
) -> PyResult<(Vec<Layout>, bool)> {
    admitted_strips(py, rim, source, masks, target, seconds, None)
}

pub(crate) fn admitted_strips(
    py: Python<'_>,
    rim: usize,
    source: Layout,
    masks: Vec<u8>,
    target: f64,
    seconds: Option<f64>,
    exterior: Option<LayoutBoundary<'_>>,
) -> PyResult<(Vec<Layout>, bool)> {
    py.detach(move || -> Result<_, Error> {
        let mut limited = false;
        let layouts = (|| -> Result<Vec<Layout>, Error> {
            let budget = Budget::start(seconds);
            let (pts, faces, slots) = source;
            if rim < 3
                || rim > pts.len()
                || faces.len() != slots.len()
                || !valid_seconds(seconds)
                || !target.is_finite()
                || pts.iter().flatten().any(|v| !v.is_finite())
                || faces
                    .iter()
                    .any(|f| f.len() < 3 || f.iter().any(|&v| v >= pts.len()))
            {
                return Err(Error::Invalid("Invalid material strip input"));
            }
            let axis = match masks.as_slice() {
                [] => None,
                [m] if matches!(m, 1 | 2 | 4) => Some(m.trailing_zeros() as usize),
                _ => return Ok(vec![]),
            };
            // Three one-row strips cannot reach a dense target. Skip surface construction.
            if target > 6. * rim as f64 {
                return Ok(vec![]);
            }
            let Some((paths, labels)) = arcs(&pts, &faces, &slots, rim, &budget)? else {
                return Ok(vec![]);
            };
            if paths.len() != 2 {
                return Ok(vec![]);
            }
            let starts: Vec<_> = (0..rim)
                .filter(|&i| labels[i] != labels[(i + rim - 1) % rim])
                .collect();
            if starts.len() != 4 {
                return Ok(vec![]);
            }
            let run = |i: usize| (starts[(i + 1) % 4] + rim - starts[i]) % rim;
            let Some(j) = (0..4).max_by_key(|&i| run(i)) else {
                return Ok(vec![]);
            };
            if run((j + 1) % 4) != 1 || run((j + 3) % 4) != 1 || run(j) < 5 || run((j + 2) % 4) < 5
            {
                return Ok(vec![]);
            }
            let range = |i: usize| {
                (0..=run(i))
                    .map(|n| (starts[i] + n) % rim)
                    .collect::<Vec<_>>()
            };
            let mut top = range(j);
            top.reverse();
            let bottom = range((j + 2) % 4);
            let cap = labels[starts[j]];
            let center = labels[starts[(j + 1) % 4]];
            let end = labels[starts[(j + 2) % 4]];
            if center != labels[starts[(j + 3) % 4]] || cap == end {
                return Ok(vec![]);
            }
            let path = |s: i32, row: &[usize]| {
                let (a, b) = (row[0], *row.last().unwrap());
                paths
                    .get(&(s.min(center), s.max(center), a.min(b), a.max(b)))
                    .map(|ids| {
                        let mut p: Vec<_> = ids.iter().map(|&i| pts[i]).collect();
                        if a > b {
                            p.reverse();
                        }
                        p
                    })
            };
            let (Some(first), Some(second)) = (path(cap, &top), path(end, &bottom)) else {
                return Ok(vec![]);
            };
            let upper = &top[1..top.len() - 1];
            let lower = &bottom[1..bottom.len() - 1];
            let (a, b) = (upper.len() - 1, lower.len() - 1);
            let step = if axis.is_some() { 4 } else { 2 };
            if a < b
                || (a - b) % step != 0
                || (axis.is_some() && a % 2 != 0)
                || target < 2.5 * b as f64
                || target > 5. * a as f64
            {
                return Ok(vec![]);
            }
            let mut trees = BTreeMap::new();
            for s in [cap, center, end] {
                let mut tris = Vec::new();
                for (f, _) in faces.iter().zip(&slots).filter(|(_, l)| **l == s) {
                    let points: Vec<_> = f.iter().map(|&v| pts[v].map(|x| x as f32)).collect();
                    tris.extend(
                        crate::tessellation::polyfill_checked(&points, &|| budget.check())?
                            .into_iter()
                            .map(|t| t.map(|i| points[i])),
                    );
                }
                trees.insert(s, TriangleDistance::new(tris, &budget)?);
            }
            let forward = faces.iter().any(|f| {
                f.iter()
                    .zip(f.iter().cycle().skip(1))
                    .any(|(&u, &v)| u == 0 && v == 1)
            });
            let top_pts: Vec<_> = upper.iter().map(|&i| pts[i]).collect();
            let bottom_pts: Vec<_> = lower.iter().map(|&i| pts[i]).collect();
            let mut first_rows = BTreeMap::new();
            let mut second_rows = BTreeMap::new();
            let widths = (a - b) / step;
            // Each width's rows and strips are independent of the others.
            let jobs: Vec<(usize, bool)> = (0..=widths.min(10))
                .flat_map(|i| {
                    let n = b + i * widths / widths.clamp(1, 10) * step;
                    [(n, true), (n, false)]
                })
                .collect();
            let prepare_budget = Budget::start(budget.remaining().map(|s| s * 0.8));
            let built: Vec<_> = jobs
                .par_iter()
                .map(|&(n, is_top)| {
                    let (src, outer, slot) = if is_top {
                        (&first, &top_pts, cap)
                    } else {
                        (&second, &bottom_pts, end)
                    };
                    let Some(row) = resample(src, n, axis, &prepare_budget)? else {
                        return Ok(None);
                    };
                    let (hi, lo) = if is_top {
                        (outer.as_slice(), row.as_slice())
                    } else {
                        (row.as_slice(), outer.as_slice())
                    };
                    let choices = pieces(
                        hi,
                        lo,
                        axis.is_some(),
                        forward,
                        &trees[&slot],
                        &prepare_budget,
                    )?;
                    Ok((!choices.is_empty()).then_some((row, choices)))
                })
                .collect();
            for (&(n, is_top), row) in jobs.iter().zip(built) {
                let target = if is_top {
                    &mut first_rows
                } else {
                    &mut second_rows
                };
                match row {
                    Ok(Some(row)) => {
                        target.insert(n, row);
                    }
                    Ok(None) => (),
                    Err(Error::Timeout) => limited = true,
                    Err(e) => return Err(e),
                }
            }
            // Fit independent middle strips in parallel, then compare complete candidates.
            let pairs: Vec<(usize, usize)> = first_rows
                .keys()
                .flat_map(|&na| second_rows.range(..=na).map(move |(&nb, _)| (na, nb)))
                .collect();
            let fitted: BTreeMap<_, _> = pairs
                .par_iter()
                .map(|&(na, nb)| {
                    let strips = pieces(
                        &first_rows[&na].0,
                        &second_rows[&nb].0,
                        axis.is_some(),
                        forward,
                        &trees[&center],
                        &prepare_budget,
                    );
                    ((na, nb), strips)
                })
                .collect();
            // Put near-target combinations first before doing geometric checks.
            // Walking widths in numeric order validates many layouts far from the target.
            let mut offers = Vec::new();
            for (&na, (_, uppers)) in &first_rows {
                for (&nb, (_, lowers)) in second_rows.range(..=na) {
                    let middles = match &fitted[&(na, nb)] {
                        Ok(pieces) => pieces,
                        Err(Error::Timeout) => {
                            limited = true;
                            continue;
                        }
                        Err(e) => return Err(*e),
                    };
                    for hi in uppers {
                        for mid in middles {
                            for lo in lowers {
                                let strips = [hi, mid, lo];
                                let count =
                                    strips.iter().map(|p| p.faces.len()).sum::<usize>() as f64;
                                let mean = strips
                                    .iter()
                                    .map(|p| p.mean * p.faces.len() as f64)
                                    .sum::<f64>()
                                    / count;
                                let worst = hi.worst.max(mid.worst).max(lo.worst);
                                offers.push((
                                    ((count - target).abs(), 2. * mean.ln() + 0.5 * worst.ln()),
                                    na,
                                    nb,
                                    strips,
                                ));
                            }
                        }
                    }
                }
            }
            offers.sort_by(|((a, b), ..), ((c, d), ..)| a.total_cmp(c).then(b.total_cmp(d)));
            let mut best = Vec::new();
            // A limit reached while ranking keeps the layouts already validated, as the fallback does.
            let ranked = (|| -> Result<(), Error> {
                for (_, na, nb, strips) in offers {
                    budget.check()?;
                    let (one, _) = &first_rows[&na];
                    let (two, _) = &second_rows[&nb];
                    let ids = |s: usize, e: usize, n: usize, base: usize| {
                        std::iter::once(s)
                            .chain(base..base + n - 1)
                            .chain(std::iter::once(e))
                            .collect::<Vec<_>>()
                    };
                    let r1 = ids(top[0], *top.last().unwrap(), na, rim);
                    let r2 = ids(bottom[0], *bottom.last().unwrap(), nb, rim + na - 1);
                    let rows = [
                        BandRows {
                            slot: cap,
                            upper: upper.to_vec(),
                            lower: r1.clone(),
                        },
                        BandRows {
                            slot: center,
                            upper: r1,
                            lower: r2.clone(),
                        },
                        BandRows {
                            slot: end,
                            upper: r2,
                            lower: lower.to_vec(),
                        },
                    ];
                    let mut layout = join(&pts[..rim], &rows, strips, one, two);
                    let coords: Vec<_> = layout.0.iter().map(|p| p.map(|v| v as f32)).collect();
                    if !crate::band_intersection::valid(&coords, &layout.1, &budget)? {
                        continue;
                    }
                    let Some(maps) = crate::reflection::maps(
                        &layout.0,
                        &layout.1,
                        &masks,
                        crate::reflection::MIRROR_DISTANCE,
                        budget.remaining(),
                    )?
                    else {
                        continue;
                    };
                    if let Some(exterior) = exterior
                        && !exterior.join(
                            &mut layout.0,
                            &mut layout.1,
                            &layout.2,
                            &masks,
                            &maps,
                            &budget,
                        )?
                    {
                        continue;
                    }
                    best.push(layout);
                    if best.len() == FINALISTS {
                        break;
                    }
                }
                Ok(())
            })();
            match ranked {
                Err(Error::Timeout) if !best.is_empty() => limited = true,
                other => other?,
            }
            Ok(best)
        })()?;
        Ok((layouts, limited))
    })
    .map_err(Into::into)
}
