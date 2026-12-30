// SPDX-License-Identifier: CC0-1.0
//! Repairs invalid faces and sharp folds in a fill without changing its faces. The band search
//! runs it before scoring a row count and finishing runs it on the fill it publishes
//! (`surface_folds.unfold`).
use crate::{Point, budget::Budget, disk_input::RowSource, errors::Error};
use std::{collections::BTreeSet, sync::Arc};

/// Rounds of fold repair, and how many rings around the folded joins it may widen to.
const UNFOLD_ROUNDS: usize = 24;
const UNFOLD_RINGS: usize = 3;

/// The faces one source footprint supplies, and the fold guide on that source. Faces without
/// a guide are not judged for folds.
pub struct GuidedFaces {
    pub guide: Option<Arc<RowSource>>,
    pub faces: Vec<Vec<usize>>,
}

/// Every corner of a folded join, judged by each record's own guide.
pub fn fold_corners(
    records: &[GuidedFaces],
    points: &[Point],
    budget: &Budget,
) -> Result<BTreeSet<usize>, Error> {
    let mut bad = BTreeSet::new();
    for GuidedFaces { guide, faces } in records {
        if let Some(guide) = guide {
            bad.extend(guide.fold_corners(points, faces, budget)?);
        }
    }
    Ok(bad)
}

/// Repaired points whose faces are all valid, and whether a join still folds.
pub struct Repaired {
    pub points: Vec<Point>,
    pub folded: bool,
}

/// Whether a face passes the shape checks on either of its diagonals.
fn valid(points: &[Point], face: &[usize]) -> bool {
    let mut rotated = face.to_vec();
    crate::face_checks::valid_indexed(points, &rotated) || {
        rotated.rotate_left(1);
        crate::face_checks::valid_indexed(points, &rotated)
    }
}

/// Each round moves the free corners of the invalid faces, or once none remain of the folded
/// joins, back onto their own record's source, one after another so each sees its neighbors'
/// new places, then averages mirror partners through `maps`. A corner with an inverted corner
/// area around it moves where its smallest corner area is largest (`untangled`), because
/// smoothing alone cannot pull a vertex back past a sharply turning rim; one without moves
/// halfway toward the mean of its neighbors. Four rounds without fewer such corners widen the moved set by one ring. The
/// first `fixed` points stay. Faces that cross another count as folded: beside a
/// crease of the source, neighbors can overlap without reading as a fold. Returns the valid
/// placement with the fewest folded corners among those it passed through, or `None` when
/// nothing needed repair, when more than `most` corners do, or when none was valid.
#[allow(clippy::too_many_arguments)]
pub fn unfold(
    start: &[Point],
    fixed: usize,
    records: &[GuidedFaces],
    masks: &[u8],
    maps: &[Vec<usize>],
    most: usize,
    budget: &Budget,
) -> Result<Option<Repaired>, Error> {
    let faces: Vec<&Vec<usize>> = records.iter().flat_map(|record| &record.faces).collect();
    let cells: Vec<Vec<usize>> = faces.iter().map(|&face| face.clone()).collect();
    let problems = |points: &[Point], invalid: &BTreeSet<usize>| {
        // A fold reading means nothing on a face that is still invalid, and costs more.
        if invalid.is_empty() {
            let mut bad = fold_corners(records, points, budget)?;
            crate::band_intersection::visit(points, &cells, budget, &|_, _| true, &mut |a, b| {
                bad.extend(cells[a].iter().chain(&cells[b]));
                true
            })?;
            Ok(bad)
        } else {
            Ok(invalid.iter().flat_map(|&f| faces[f]).copied().collect())
        }
    };
    let mut points = start.to_vec();
    let mut invalid: BTreeSet<usize> = (0..faces.len())
        .filter(|&f| !valid(&points, faces[f]))
        .collect();
    let mut bad: BTreeSet<usize> = problems(&points, &invalid)?;
    if bad.is_empty() || bad.len() > most {
        return Ok(None);
    }
    let mut touching = vec![Vec::new(); points.len()];
    for (f, face) in faces.iter().enumerate() {
        for &v in *face {
            touching[v].push(f);
        }
    }
    let mut owner = vec![None; points.len()];
    let mut neighbors = vec![BTreeSet::new(); points.len()];
    let mut stars = vec![Vec::new(); points.len()];
    for (record, GuidedFaces { guide, faces }) in records.iter().enumerate() {
        for face in faces {
            for (i, &a) in face.iter().enumerate() {
                let b = face[(i + 1) % face.len()];
                neighbors[a].insert(b);
                neighbors[b].insert(a);
                if guide.is_some() {
                    owner[a].get_or_insert(record);
                }
                stars[a].push([&face[i + 1..], &face[..i]].concat());
            }
        }
    }
    let facing = records
        .iter()
        .map(|record| fill_facing(&points, &record.faces, record.guide.as_deref(), budget))
        .collect::<Result<Vec<_>, _>>()?;
    // Invalid corners and folded corners are different counts; any valid placement is progress.
    let (mut best, mut stall, mut ring) = ((!invalid.is_empty(), bad.len()), 0, 0);
    // The valid placement with the fewest folded corners so far, and their number.
    let mut kept = invalid.is_empty().then(|| (bad.len(), points.clone()));
    for _ in 0..UNFOLD_ROUNDS {
        let mut free: BTreeSet<usize> = bad.iter().copied().filter(|&v| v >= fixed).collect();
        for _ in 0..ring {
            let grown: Vec<usize> = free
                .iter()
                .flat_map(|&v| neighbors[v].iter().copied())
                .filter(|&w| w >= fixed)
                .collect();
            free.extend(grown);
        }
        for map in maps {
            let images: Vec<usize> = free.iter().map(|&v| map[v]).collect();
            free.extend(images);
        }
        let before = points.clone();
        for &v in &free {
            let Some(record) = owner[v] else {
                continue;
            };
            let Some(guide) = &records[record].guide else {
                continue;
            };
            if v < fixed || neighbors[v].is_empty() {
                continue;
            }
            let star: Vec<Vec<Point>> = stars[v]
                .iter()
                .map(|corners| corners.iter().map(|&w| points[w]).collect())
                .collect();
            let normal = guide.nearest_normal(points[v], budget)?;
            let target = untangled(points[v], normal, &star, facing[record]).unwrap_or_else(|| {
                let mean = crate::vector::mean(neighbors[v].iter().map(|&w| points[w]));
                std::array::from_fn(|axis| 0.5 * (points[v][axis] + mean[axis]))
            });
            points[v] = guide.nearest_point(target, budget)?;
        }
        crate::reflection::fit_partners(&mut points, fixed, masks, maps);
        let moved = (0..points.len()).filter(|&v| points[v] != before[v]);
        for f in moved
            .flat_map(|v| &touching[v])
            .copied()
            .collect::<BTreeSet<_>>()
        {
            if valid(&points, faces[f]) {
                invalid.remove(&f);
            } else {
                invalid.insert(f);
            }
        }
        bad = problems(&points, &invalid)?;
        if invalid.is_empty() && kept.as_ref().is_none_or(|(least, _)| bad.len() < *least) {
            kept = Some((bad.len(), points.clone()));
        }
        if bad.is_empty() {
            break;
        }
        let reached = (!invalid.is_empty(), bad.len());
        if reached < best {
            (best, stall) = (reached, 0);
        } else {
            stall += 1;
            if stall == 4 {
                (stall, ring) = (0, ring + 1);
                if ring > UNFOLD_RINGS {
                    break;
                }
            }
        }
    }
    Ok(kept.map(|(least, points)| Repaired {
        points,
        folded: least > 0,
    }))
}

/// One linear requirement `a*x + b*y + c*t + d >= 0` on an offset `(x, y)` and smallest area `t`.
type Row = [f64; 4];

/// Where `center` makes the smallest corner area around it largest
/// (`surface_folds.untangled`), or `None` when no corner touching it is inverted or no
/// position makes them all positive. A partial untangling can jump the vertex across the
/// star, and the snap back onto the source can then land it on another sheet.
///
/// `stars` holds each polygon's other corners, in order after the center. Areas are signed in
/// the plane across `normal`, times `facing`. The search stays within the star's extent. This is
/// the local untangling step of Freitag and Plassmann, "Local optimization-based untangling
/// algorithms for quadrilateral meshes" (2000): a linear program in the offset and the smallest
/// area, whose optimum lies on a line where two of its rows hold with equality.
pub fn untangled(center: Point, normal: Point, stars: &[Vec<Point>], facing: f64) -> Option<Point> {
    let (across, along) = crate::vector::plane_basis_f64(normal.map(f64::from))?;
    let o = center.map(f64::from);
    let mut rows: Vec<Row> = Vec::new();
    let mut extent = 0f64;
    for star in stars {
        let ring: Vec<[f64; 2]> = star
            .iter()
            .map(|p| {
                let offset = crate::vector::sub(p.map(f64::from), o);
                [
                    crate::vector::dot(offset, across),
                    crate::vector::dot(offset, along),
                ]
            })
            .collect();
        for point in &ring {
            extent = extent.max(point[0].abs()).max(point[1].abs());
        }
        // Twice the area of (x, p, q) is p×q + x×(p−q): the corner at the center, then the
        // corners at its two neighbors.
        let last = ring.len() - 1;
        let mut pairs = vec![(ring[0], ring[last])];
        if ring.len() > 2 {
            pairs.extend([(ring[0], ring[1]), (ring[last - 1], ring[last])]);
        }
        rows.extend(pairs.into_iter().map(|(p, q)| {
            [
                facing * (p[1] - q[1]),
                facing * (q[0] - p[0]),
                -1.,
                facing * (p[0] * q[1] - p[1] * q[0]),
            ]
        }));
    }
    if rows.is_empty() || extent == 0. {
        return None;
    }
    let current = rows.iter().map(|row| row[3]).fold(f64::INFINITY, f64::min);
    if current > 0. {
        return None;
    }
    rows.extend([
        [-extent, 0., 0., extent * extent],
        [extent, 0., 0., extent * extent],
        [0., -extent, 0., extent * extent],
        [0., extent, 0., extent * extent],
    ]);
    let slack = -1e-9 * extent * extent;
    let mut best: Option<[f64; 3]> = None;
    for (i, first) in rows.iter().enumerate() {
        for second in &rows[i + 1..] {
            if let Some(found) = highest(first, second, &rows, slack)
                && best.is_none_or(|best| found[2] > best[2])
            {
                best = Some(found);
            }
        }
    }
    let [x, y, t] = best?;
    // Each row may slip by the slack, so a corner that can only be flat reads slightly positive.
    if t <= -4. * slack {
        return None;
    }
    Some(std::array::from_fn(|k| {
        (o[k] + across[k] * x + along[k] * y) as f32
    }))
}

/// The point with the largest `t` on the line where two rows hold with equality, among those
/// that meet every row to within `slack`. `None` when the rows are parallel or no point does.
fn highest(first: &Row, second: &Row, rows: &[Row], slack: f64) -> Option<[f64; 3]> {
    let normal = |row: &Row| [row[0], row[1], row[2]];
    let (n, m) = (normal(first), normal(second));
    let along = crate::vector::cross(n, m);
    let squared = crate::vector::dot(along, along);
    if squared == 0. {
        return None;
    }
    let (from_first, from_second) = (
        crate::vector::cross(m, along),
        crate::vector::cross(along, n),
    );
    let base: [f64; 3] =
        std::array::from_fn(|k| (-first[3] * from_first[k] - second[3] * from_second[k]) / squared);
    let (mut low, mut high) = (f64::NEG_INFINITY, f64::INFINITY);
    for row in rows {
        // Both rows of the line hold on all of it; rounding must not clip it.
        if std::ptr::eq(row, first) || std::ptr::eq(row, second) {
            continue;
        }
        let slope = crate::vector::dot(normal(row), along);
        let room = crate::vector::dot(normal(row), base) + row[3] - slack;
        if slope > 0. {
            low = low.max(-room / slope);
        } else if slope < 0. {
            high = high.min(-room / slope);
        } else if room < 0. {
            return None;
        }
        if low > high {
            return None;
        }
    }
    // Where the line is level, every place on it is as good, so stay clear of both ends.
    let place = if along[2].abs() * (high - low) <= slack.abs() {
        0.5 * (low + high)
    } else if along[2] > 0. {
        high
    } else {
        low
    };
    Some(std::array::from_fn(|k| base[k] + place * along[k]))
}

/// 1 when the faces wind counterclockwise around their source's normals, otherwise -1
/// (`surface_folds.fill_facing`).
fn fill_facing(
    points: &[Point],
    faces: &[Vec<usize>],
    guide: Option<&RowSource>,
    budget: &Budget,
) -> Result<f64, Error> {
    let mut total = 0.;
    if let Some(guide) = guide {
        for face in faces {
            let corners: Vec<[f64; 3]> = face.iter().map(|&v| points[v].map(f64::from)).collect();
            let center = crate::vector::mean(face.iter().map(|&v| points[v]));
            let normal = guide.nearest_normal(center, budget)?.map(f64::from);
            let mut newell = [0.; 3];
            for (i, &a) in corners.iter().enumerate() {
                newell = crate::vector::add(
                    newell,
                    crate::vector::cross(a, corners[(i + 1) % corners.len()]),
                );
            }
            total += crate::vector::dot(newell, normal);
        }
    }
    Ok(if total >= 0. { 1. } else { -1. })
}
