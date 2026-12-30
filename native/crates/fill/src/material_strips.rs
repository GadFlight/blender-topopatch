// SPDX-License-Identifier: CC0-1.0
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
use rayon::prelude::*;
use std::collections::{BTreeMap, BTreeSet};

struct Piece {
    points: Vec<Point64>,
    faces: Vec<Vec<usize>>,
    mean: f64,
    worst: f64,
}

/// Interior widths of the first and second side rows.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
struct Widths {
    first: usize,
    second: usize,
}

impl Piece {
    /// Shape cost: lower is better.
    fn cost(&self) -> f64 {
        2. * self.mean.ln() + 0.5 * self.worst.ln()
    }
}

/// Strip layouts that passed every check, and whether the search ran out of time.
pub struct StripLayouts {
    pub layouts: Vec<Layout>,
    pub limited: bool,
}

/// One resampled side row and the strip pieces that fit against it.
struct SideRow {
    row: Vec<Point64>,
    pieces: Vec<Piece>,
}

/// A complete three-strip combination waiting for geometric checks.
struct Offer<'a> {
    count_error: f64,
    cost: f64,
    widths: Widths,
    strips: [&'a Piece; 3],
}
const PIECES_PER_COUNT: usize = 3;
const FINALISTS: usize = 8;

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
    let mut out = BTreeMap::<usize, Vec<Piece>>::new();
    let mut shapes = BTreeSet::new();
    let changes = a.abs_diff(b) / 2;
    let max_span = a.max(b).div_ceil(changes.max(1));
    for extra in 0..=if changes == 0 {
        0
    } else {
        max_span.saturating_sub(3).min(12)
    } {
        for phase in 0..if changes == 0 { 1 } else { 5 } {
            let crate::band_build::SectorLayout {
                points: uv,
                faces,
                height: h,
            } = crate::band_build::sector_layout(a, b, 1, phase, false, Some(extra), budget)?;
            if h != 1 || !shapes.insert(faces.clone()) {
                continue;
            }
            let mut points = top.to_vec();
            points.extend_from_slice(bottom);
            let mut polys = Vec::new();
            for side in 0..halves {
                let mut ids = Vec::with_capacity(uv.len());
                for &crate::band_build::SectorPoint {
                    first: lo,
                    second: hi,
                    across: v,
                } in &uv
                {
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
                        let q = surface.nearest(p.map(|x| x as f32), budget)?.point;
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
            let shape = crate::explore::polygon_shape_checked(&points, &polys, &|| budget.check())?;
            let piece = Piece {
                points,
                faces: polys,
                mean: shape.mean,
                worst: shape.worst,
            };
            let offers = out.entry(piece.faces.len()).or_default();
            if offers.len() == PIECES_PER_COUNT && offers.last().unwrap().cost() <= piece.cost() {
                continue;
            }
            if crate::band_intersection::valid(&coords, &piece.faces, budget)? {
                offers.push(piece);
                offers.sort_by(|a, b| a.cost().total_cmp(&b.cost()));
                offers.truncate(PIECES_PER_COUNT);
            }
        }
    }
    Ok(out.into_values().flatten().collect())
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
    Layout {
        points: pts,
        faces: fs,
        labels: slots,
    }
}

fn material_surface(
    source: &Layout,
    slot: i32,
    budget: &Budget,
) -> Result<TriangleDistance, Error> {
    let mut tris = Vec::new();
    for (face, _) in source
        .faces
        .iter()
        .zip(&source.labels)
        .filter(|(_, l)| **l == slot)
    {
        let points: Vec<_> = face
            .iter()
            .map(|&v| source.points[v].map(|x| x as f32))
            .collect();
        tris.extend(
            crate::tessellation::polygon_checked(&points, &|| budget.check())?
                .into_iter()
                .map(|t| t.map(|i| points[i])),
        );
    }
    TriangleDistance::new(tris, budget)
}

/// Three rows between a material interface and each outer arc. Each end
/// turns two quads around the extra rim edge, leaving one three-way pole.
fn paired_rows(
    source: &Layout,
    labels: &[i32],
    seam: &[usize],
    axis: Option<usize>,
    forward: bool,
    budget: &Budget,
) -> Result<Option<Layout>, Error> {
    let rim = labels.len();
    if seam.len() < 5
        || rim != 2 * (seam.len() + 1)
        || seam[0] >= rim
        || seam[0].abs_diff(*seam.last().unwrap()) != rim / 2
    {
        return Ok(None);
    }
    let width = seam.len() - 3;
    let mut path = seam.to_vec();
    let mut points = source.points[..rim].to_vec();
    if let Some(k) = axis
        && (!width.is_multiple_of(2) || points[path[0]][k] * points[path[width + 2]][k] >= 0.)
    {
        return Ok(None);
    }
    for v in &mut path[1..width + 2] {
        points.push(source.points[*v]);
        *v = points.len() - 1;
    }
    let mut cells = Vec::new();
    let mut materials = Vec::new();
    for _ in 0..2 {
        let outer: Vec<_> = (0..width + 5).map(|i| (path[0] + i) % rim).collect();
        let slot = labels[path[0]];
        let tree = material_surface(source, slot, budget)?;
        let start = points.len();
        let mut rows = vec![outer[2..width + 3].to_vec()];
        for depth in [1., 2.] {
            rows.push((points.len()..points.len() + width + 1).collect());
            for (&a, &b) in rows[0].iter().zip(&path[1..]) {
                let p = interpolate(points[a], points[b], depth / 3.);
                points.push(
                    tree.nearest(p.map(|x| x as f32), budget)?
                        .point
                        .map(f64::from),
                );
            }
        }
        rows.push(path[1..width + 2].to_vec());
        let first = cells.len();
        for pair in rows.windows(2) {
            let (a, b) = (&pair[0], &pair[1]);
            for i in 0..width {
                cells.push(vec![a[i], a[i + 1], b[i + 1], b[i]]);
            }
        }
        for (end, corner) in [(0, outer[1]), (width, outer[width + 3])] {
            let (a, b, c, d) = (rows[0][end], rows[1][end], rows[2][end], rows[3][end]);
            let tip = path[if end == 0 { 0 } else { width + 2 }];
            for mut face in [vec![tip, corner, c, d], vec![corner, a, b, c]] {
                if end != 0 {
                    face.reverse();
                }
                cells.push(face);
            }
        }
        materials.resize(cells.len(), slot);
        let mut neighbors = vec![BTreeSet::new(); points.len() - start];
        for face in &cells[first..] {
            for (a, b) in crate::material_domains::edges(face) {
                if a >= start {
                    neighbors[a - start].insert(b);
                }
                if b >= start {
                    neighbors[b - start].insert(a);
                }
            }
        }
        // Project each smoothing pass within this material, keeping the seam fixed.
        for _ in 0..4 {
            let mut next = Vec::with_capacity(neighbors.len());
            for ns in &neighbors {
                let sum = ns.iter().fold([0f32; 3], |sum, &i| {
                    crate::vector::add(sum, points[i].map(|x| x as f32))
                });
                let p = crate::vector::scale(sum, 1. / ns.len() as f64);
                next.push(tree.nearest(p, budget)?.point.map(f64::from));
            }
            points[start..].copy_from_slice(&next);
        }
        if let Some(k) = axis {
            for row in &rows[1..3] {
                for i in 0..=width / 2 {
                    let mut p = points[row[i]];
                    p[k] = if i == width / 2 { 0. } else { -p[k] };
                    points[row[width - i]] = p;
                }
            }
        }
        path.reverse();
    }
    if !forward {
        for f in &mut cells {
            f.reverse();
        }
    }
    Ok(Some(Layout {
        points,
        faces: cells,
        labels: materials,
    }))
}

pub fn admitted_strips(
    rim: usize,
    source: Layout,
    masks: Vec<u8>,
    target: f64,
    seconds: Option<f64>,
    exterior: Option<LayoutBoundary<'_>>,
) -> Result<StripLayouts, Error> {
    let mut limited = false;
    let layouts = (|| -> Result<Vec<Layout>, Error> {
        let budget = Budget::start(seconds);
        let Layout {
            points: pts,
            faces,
            labels: slots,
        } = &source;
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
        let Some(crate::material_crossings::Arcs {
            paths,
            rim_slots: labels,
        }) = arcs(pts, faces, slots, rim, &budget)?
        else {
            return Ok(vec![]);
        };
        let forward = faces.iter().any(|f| {
            f.iter()
                .zip(f.iter().cycle().skip(1))
                .any(|(&u, &v)| u == 0 && v == 1)
        });
        if paths.len() == 1 {
            return Ok(paired_rows(
                &source,
                &labels,
                paths.values().next().unwrap(),
                axis,
                forward,
                &budget,
            )?
            .into_iter()
            .collect());
        }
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
        if run((j + 1) % 4) != 1 || run((j + 3) % 4) != 1 || run(j) < 5 || run((j + 2) % 4) < 5 {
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
                .get(&crate::material_crossings::ArcKey {
                    low: s.min(center),
                    high: s.max(center),
                    first: crate::material_crossings::Anchor::At(a.min(b)),
                    last: crate::material_crossings::Anchor::At(a.max(b)),
                    instance: 0,
                })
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
            trees.insert(s, material_surface(&source, s, &budget)?);
        }
        let top_pts: Vec<_> = upper.iter().map(|&i| pts[i]).collect();
        let bottom_pts: Vec<_> = lower.iter().map(|&i| pts[i]).collect();
        let mut first_rows = BTreeMap::new();
        let mut second_rows = BTreeMap::new();
        let widths = (a - b) / step;
        // Each width's rows and strips are independent of the others.
        /// One side row to resample at an interior width.
        #[derive(Clone, Copy)]
        struct RowJob {
            width: usize,
            is_top: bool,
        }
        let jobs: Vec<RowJob> = (0..=widths.min(10))
            .flat_map(|i| {
                let width = b + i * widths / widths.clamp(1, 10) * step;
                [true, false].map(|is_top| RowJob { width, is_top })
            })
            .collect();
        let prepare_budget = Budget::start(budget.remaining().map(|s| s * 0.8));
        let built: Vec<_> = jobs
            .par_iter()
            .map(|&RowJob { width: n, is_top }| {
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
                Ok((!choices.is_empty()).then_some(SideRow {
                    row,
                    pieces: choices,
                }))
            })
            .collect();
        for (&RowJob { width: n, is_top }, row) in jobs.iter().zip(built) {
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
        let pairs: Vec<Widths> = first_rows
            .keys()
            .flat_map(|&first| {
                second_rows
                    .range(..=first)
                    .map(move |(&second, _)| Widths { first, second })
            })
            .collect();
        let fitted: BTreeMap<_, _> = pairs
            .par_iter()
            .map(|&widths| {
                let strips = pieces(
                    &first_rows[&widths.first].row,
                    &second_rows[&widths.second].row,
                    axis.is_some(),
                    forward,
                    &trees[&center],
                    &prepare_budget,
                );
                (widths, strips)
            })
            .collect();
        // Put near-target combinations first before doing geometric checks.
        // Walking widths in numeric order validates many layouts far from the target.
        let mut offers = Vec::new();
        for (&na, SideRow { pieces: uppers, .. }) in &first_rows {
            for (&nb, SideRow { pieces: lowers, .. }) in second_rows.range(..=na) {
                let widths = Widths {
                    first: na,
                    second: nb,
                };
                let middles = match &fitted[&widths] {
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
                            let count = strips.iter().map(|p| p.faces.len()).sum::<usize>() as f64;
                            let mean = strips
                                .iter()
                                .map(|p| p.mean * p.faces.len() as f64)
                                .sum::<f64>()
                                / count;
                            let worst = hi.worst.max(mid.worst).max(lo.worst);
                            offers.push(Offer {
                                count_error: (count - target).abs(),
                                cost: 2. * mean.ln() + 0.5 * worst.ln(),
                                widths,
                                strips,
                            });
                        }
                    }
                }
            }
        }
        offers.sort_by(|a, b| {
            a.count_error
                .total_cmp(&b.count_error)
                .then(a.cost.total_cmp(&b.cost))
        });
        let mut best = Vec::new();
        // A limit reached while ranking keeps the layouts already validated, as the fallback does.
        let ranked = (|| -> Result<(), Error> {
            for Offer {
                widths:
                    Widths {
                        first: na,
                        second: nb,
                    },
                strips,
                ..
            } in offers
            {
                budget.check()?;
                let one = &first_rows[&na].row;
                let two = &second_rows[&nb].row;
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
                let coords: Vec<_> = layout.points.iter().map(|p| p.map(|v| v as f32)).collect();
                if !crate::band_intersection::valid(&coords, &layout.faces, &budget)? {
                    continue;
                }
                let Some(maps) = crate::reflection::maps(
                    &layout.points,
                    &layout.faces,
                    &masks,
                    crate::reflection::MIRROR_DISTANCE,
                    budget.remaining(),
                )?
                else {
                    continue;
                };
                if let Some(exterior) = exterior
                    && !exterior.join(
                        &mut layout.points,
                        &mut layout.faces,
                        &layout.labels,
                        &masks,
                        &maps,
                        &budget,
                        crate::disk_input::fitted_face_width,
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
    Ok(StripLayouts { layouts, limited })
}
