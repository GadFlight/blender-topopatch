// SPDX-License-Identifier: CC0-1.0
//! Advance a strip across an ordered 3D rim. An arc is identified by its first
//! vertex and remaining edge count. Its closing edge joins the two fronts.
use super::*;
use crate::vector::{cross, mathutils_dot, mathutils_length, mathutils_normalized, mean};

// Bound the quadratic arc table and the cubic search over two-row replacements.
pub(super) const MAX_RIM: usize = 32;

fn price(
    points: &[Point],
    face: &[usize],
    source: &RowSource,
    width: f64,
    budget: &Budget,
) -> Result<f64, Error> {
    if !crate::face_checks::valid_indexed(points, face) {
        return Ok(f64::INFINITY);
    }
    let polygon: Vec<_> = face.iter().map(|&v| points[v]).collect();
    let mut cost = 0.;
    let mut previous = None;
    for tri in crate::face_checks::triangles(&polygon) {
        let [a, b, c] = tri.map(|i| polygon[i]);
        let normal = mathutils_normalized(cross(sub(b, a), sub(c, a)));
        if previous.is_some_and(|prior| mathutils_dot(normal, prior) <= 0.) {
            return Ok(f64::INFINITY);
        }
        previous = Some(normal);
        let center = mean([a, b, c].into_iter());
        let (donor, gap) = source.guide.normal_and_gap(center, budget)?;
        let alignment = mathutils_dot(normal, mathutils_normalized(donor));
        if alignment <= 0. {
            return Ok(f64::INFINITY);
        }
        cost += 2. * (1. - alignment) + gap / width;
    }
    let mut shape = 0f64;
    let n = face.len();
    for (i, &b) in polygon.iter().enumerate() {
        let u = sub(b, polygon[(i + n - 1) % n]);
        let v = sub(polygon[(i + 1) % n], b);
        let area = mathutils_length(cross(u, v));
        if area == 0. {
            return Ok(f64::INFINITY);
        }
        shape = shape.max((mathutils_dot(u, u) + mathutils_dot(v, v)) / area);
    }
    Ok(cost + shape)
}

pub(super) fn build(
    disk: &DiskInput,
    axes: &[usize],
    source: &RowSource,
    wanted: Option<f64>,
    budget: &Budget,
) -> Result<Option<Expanded>, Error> {
    let points: Vec<_> = disk.ring.iter().map(|&v| disk.source.point(v)).collect();
    let n = points.len();
    let width = (source.area / (n / 2) as f64).sqrt();
    if width <= 0. {
        return Ok(None);
    }
    let mut costs = vec![vec![f64::INFINITY; n]; n];
    let mut steps = vec![vec![None; n]; n];
    for row in &mut costs {
        row[1] = 0.;
    }
    // Consume two edges in total for a quad. An even-length arc needs
    // exactly one single-edge step, which can occur anywhere in the strip.
    for count in 2..n {
        budget.check()?;
        if n % 2 == 0 && count % 2 == 0 {
            continue;
        }
        for i in 0..n {
            for (a, b) in [(0, 2), (1, 1), (2, 0), (0, 1), (1, 0)] {
                if count <= a + b || (a + b == 1 && count % 2 != 0) {
                    continue;
                }
                let tail = ((i + a) % n, count - a - b);
                let rest = costs[tail.0][tail.1];
                if !rest.is_finite() {
                    continue;
                }
                let face: Vec<_> = (0..=a)
                    .chain(count - b..=count)
                    .map(|j| (i + j) % n)
                    .collect();
                let value = rest + price(&points, &face, source, width, budget)?;
                if value < costs[i][count] {
                    costs[i][count] = value;
                    steps[i][count] = Some((face, tail));
                }
            }
        }
    }
    let start = (0..n)
        .min_by(|&a, &b| costs[a][n - 1].total_cmp(&costs[b][n - 1]))
        .unwrap();
    let mut key = (start, n - 1);
    let mut cuts = vec![key];
    let mut faces = Vec::new();
    while let Some((face, tail)) = steps[key.0][key.1].take() {
        faces.push(face);
        key = tail;
        cuts.push(key);
    }
    if faces.is_empty() {
        return Ok(None);
    }
    let checked = |pts, cells| -> Result<Option<Expanded>, Error> {
        let layout = match verified(
            n,
            pts,
            cells,
            vec![],
            &[],
            axes,
            false,
            &[],
            source.area,
            source,
            budget,
        ) {
            Ok((layout, _)) => layout,
            Err(Error::Solve(..)) => return Ok(None),
            Err(e) => return Err(e),
        };
        Ok(crate::region_context::untangle::layout_clear(
            &disk.source,
            &disk.ring,
            &disk.faces,
            &layout.input.1,
            &layout.input.2,
            budget,
        )?
        .then(|| layout.with_origin("surface strip")))
    };
    // A run of k quads has the same outline as two rows of k-1.
    // Try both ways to turn at its ends and the centered placement.
    if let Some(target) = wanted
        && target > faces.len() as f64 + 0.5
    {
        let size = faces.len().min(
            (target.round_ties_even() as usize)
                .saturating_sub(faces.len())
                .saturating_add(2),
        );
        for length in (3..=size).rev() {
            let mut trials = Vec::new();
            for start in 0..=faces.len() - length {
                budget.check()?;
                let (first, count) = cuts[start];
                let (end, remain) = cuts[start + length];
                let left = (end + n - first) % n;
                let ring: Vec<_> = (0..=left)
                    .chain(left + remain..=count)
                    .map(|j| (first + j) % n)
                    .collect();
                for shift in [2, 1, 0] {
                    let mut row = ring.clone();
                    row.rotate_right(shift);
                    let mut pts = points.clone();
                    let mut cells = Vec::new();
                    cap(&row, 2, &mut pts, &mut cells, Some(true), |_, _| Ok(()))?;
                    for p in &mut pts[n..] {
                        *p = source.guide.nearest(*p, budget)?.0;
                    }
                    let mut score = 0.;
                    for face in &cells {
                        score += price(&pts, face, source, width, budget)?;
                        if !score.is_finite() {
                            break;
                        }
                    }
                    if score.is_finite() {
                        trials.push((score, start, pts, cells));
                    }
                }
            }
            trials.sort_by(|a, b| a.0.total_cmp(&b.0));
            for (_, start, pts, cells) in trials {
                let mut result = faces.clone();
                result.splice(start..start + length, cells);
                if let Some(layout) = checked(pts, result)? {
                    return Ok(Some(layout));
                }
            }
        }
    }
    checked(points, faces)
}
