// SPDX-License-Identifier: CC0-1.0

use std::collections::BTreeSet;

use crate::{Point, errors::Error};

pub(crate) fn polygon(points: &[Point]) -> Vec<[usize; 3]> {
    match polygon_checked(points, &|| Ok(())) {
        Ok(triangles) => triangles,
        Err(_) => unreachable!("unchecked triangulation uses an infallible callback"),
    }
}

pub(crate) fn polygon_checked(
    points: &[Point],
    check: &dyn Fn() -> Result<(), Error>,
) -> Result<Vec<[usize; 3]>, Error> {
    check()?;
    match points.len() {
        0..=2 => Ok(Vec::new()),
        3 => Ok(vec![[0, 1, 2]]),
        4 => Ok(crate::face_checks::quad_triangles(points).to_vec()),
        _ => clip(points, check),
    }
}

pub(crate) fn polyfill_checked(
    points: &[Point],
    check: &dyn Fn() -> Result<(), Error>,
) -> Result<Vec<[usize; 3]>, Error> {
    if points.len() != 4 {
        return polygon_checked(points, check);
    }
    check()?;
    let (axis, winding) = projection(points, check)?;
    let [a, b, c, d] = std::array::from_fn(|index| projected(points[index], axis));
    if winding * orient(a, b, d) > 0.0 && winding * orient(b, c, d) > 0.0 {
        Ok(vec![[0, 1, 3], [1, 2, 3]])
    } else {
        Ok(vec![[0, 1, 2], [0, 2, 3]])
    }
}

type Point2 = [f64; 2];

fn projection(
    points: &[Point],
    check: &dyn Fn() -> Result<(), Error>,
) -> Result<(usize, f64), Error> {
    let origin = points[0].map(f64::from);
    let relative = |point: Point| -> [f64; 3] {
        std::array::from_fn(|axis| f64::from(point[axis]) - origin[axis])
    };
    let [mut ux, mut uy, mut uz] = relative(points[1]);
    let mut normal = [0.0_f64; 3];
    for (visit, &point) in points[2..].iter().enumerate() {
        if visit % 32 == 31 {
            check()?;
        }
        let [vx, vy, vz] = relative(point);
        normal[0] += uy * vz - uz * vy;
        normal[1] += uz * vx - ux * vz;
        normal[2] += ux * vy - uy * vx;
        [ux, uy, uz] = [vx, vy, vz];
    }
    let mut axis = 0;
    for candidate in 1..3 {
        if normal[candidate].abs() > normal[axis].abs() {
            axis = candidate;
        }
    }
    let winding = if normal[axis] < 0.0 { -1.0 } else { 1.0 };
    Ok((axis, winding))
}

fn projected(point: Point, axis: usize) -> Point2 {
    [
        f64::from(point[(axis + 1) % 3]),
        f64::from(point[(axis + 2) % 3]),
    ]
}

fn orient(a: Point2, b: Point2, c: Point2) -> f64 {
    (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])
}

struct Links {
    previous: usize,
    next: usize,
}

fn turn(points: &[Point2], links: &[Links], index: usize) -> f64 {
    orient(
        points[links[index].previous],
        points[index],
        points[links[index].next],
    )
}

fn ear(
    points: &[Point2],
    corners: [usize; 3],
    reflex: &BTreeSet<usize>,
    winding: f64,
    check: &dyn Fn() -> Result<(), Error>,
) -> Result<bool, Error> {
    let [a, b, c] = corners.map(|index| points[index]);
    if winding * orient(a, b, c) <= 0.0 {
        return Ok(false);
    }
    if reflex.is_empty() {
        return Ok(true);
    }
    let min_x = a[0].min(b[0]).min(c[0]);
    let max_x = a[0].max(b[0]).max(c[0]);
    let min_y = a[1].min(b[1]).min(c[1]);
    let max_y = a[1].max(b[1]).max(c[1]);
    // An ear of a simple polygon can be blocked by a reflex or collinear vertex.
    for (visit, &index) in reflex.iter().enumerate() {
        if visit % 32 == 31 {
            check()?;
        }
        let point = points[index];
        if corners.contains(&index)
            || point[0] < min_x
            || point[0] > max_x
            || point[1] < min_y
            || point[1] > max_y
        {
            continue;
        }
        if winding * orient(a, b, point) >= 0.0
            && winding * orient(b, c, point) >= 0.0
            && winding * orient(c, a, point) >= 0.0
        {
            return Ok(false);
        }
    }
    Ok(true)
}

fn clip(points: &[Point], check: &dyn Fn() -> Result<(), Error>) -> Result<Vec<[usize; 3]>, Error> {
    let count = points.len();
    let (axis, winding) = projection(points, check)?;
    let mut vertices = Vec::with_capacity(count);
    let mut links = Vec::with_capacity(count);
    for (index, &point) in points.iter().enumerate() {
        if index % 32 == 31 {
            check()?;
        }
        vertices.push(projected(point, axis));
        links.push(Links {
            previous: (index + count - 1) % count,
            next: (index + 1) % count,
        });
    }
    let mut reflex = BTreeSet::new();
    for index in 0..count {
        if index % 32 == 31 {
            check()?;
        }
        if winding * turn(&vertices, &links, index) <= 0.0 {
            reflex.insert(index);
        }
    }

    let mut triangles = Vec::with_capacity(count - 2);
    let mut remaining = count;
    let mut cursor = 1;
    let mut rejected = 0;
    while remaining > 3 && rejected < remaining {
        check()?;
        let previous = links[cursor].previous;
        let next = links[cursor].next;
        let corners = [previous, cursor, next];
        if ear(&vertices, corners, &reflex, winding, check)? {
            triangles.push(corners);
            links[previous].next = next;
            links[next].previous = previous;
            for index in [previous, next] {
                if winding * turn(&vertices, &links, index) <= 0.0 {
                    reflex.insert(index);
                } else {
                    reflex.remove(&index);
                }
            }
            remaining -= 1;
            rejected = 0;
        } else {
            rejected += 1;
        }
        cursor = next;
    }
    // If clipping stalls, retain the remaining boundary for downstream face checks.
    let mut second = links[cursor].next;
    for _ in 0..remaining - 2 {
        check()?;
        let third = links[second].next;
        triangles.push([cursor, second, third]);
        second = third;
    }
    Ok(triangles)
}
