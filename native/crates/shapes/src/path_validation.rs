// SPDX-License-Identifier: CC0-1.0
//! Path refusals use a spatial sweep, retaining linear behavior for long straight guides.
use crate::vector::add;
use crate::{
    Point,
    budget::Budget,
    region_context::Problem,
    vector::{cross, mathutils_dot, mathutils_length, sub},
};

fn mul(a: Point, f: f64) -> Point {
    a.map(|v| v * f as f32)
}
fn segment_distance(a: Point, b: Point, c: Point, d: Point) -> f64 {
    let u = sub(b, a);
    let v = sub(d, c);
    let w = sub(a, c);
    let aa = mathutils_dot(u, u);
    let bb = mathutils_dot(u, v);
    let cc = mathutils_dot(v, v);
    let dd = mathutils_dot(u, w);
    let ee = mathutils_dot(v, w);
    let denominator = aa * cc - bb * bb;
    let mut s = if denominator > aa * cc * 1e-12 {
        ((bb * ee - cc * dd) / denominator).clamp(0., 1.)
    } else {
        0.
    };
    let mut t = (bb * s + ee) / cc;
    if t < 0. {
        t = 0.;
        s = (-dd / aa).clamp(0., 1.);
    } else if t > 1. {
        t = 1.;
        s = ((bb - dd) / aa).clamp(0., 1.);
    }
    mathutils_length(sub(add(w, mul(u, s)), mul(v, t)))
}
pub fn validate(
    points: &[Point],
    closed: bool,
    vertices: Option<&[usize]>,
    budget: &Budget,
) -> Result<(), Problem> {
    let failure = |message: &str, rows: &[usize]| {
        if let Some(vertices) = vertices {
            Problem::PathFit {
                message: message.into(),
                vertices: rows.iter().map(|&i| vertices[i]).collect(),
            }
        } else {
            Problem::message(message)
        }
    };
    let length = points
        .windows(2)
        .map(|p| mathutils_length(sub(p[1], p[0])))
        .sum::<f64>();
    let tolerance = (length * 1e-7).max(1e-12);
    for (k, pair) in points.windows(2).enumerate() {
        budget.check()?;
        if mathutils_length(sub(pair[1], pair[0])) <= tolerance {
            return Err(if vertices.is_some() {
                failure(
                    "The fitted curve places consecutive points at the same position; Show Problem Vertices selects them. More Control Points lets the curve follow the original bends more closely.",
                    &[k, k + 1],
                )
            } else {
                Problem::message(
                    "The path contains collapsed or indistinguishably close consecutive points.",
                )
            });
        }
    }
    if !closed && mathutils_length(sub(*points.last().unwrap(), points[0])) <= tolerance {
        return Err(Problem::message(
            "The two endpoints occupy the same position. Choose distinct endpoints.",
        ));
    }
    if closed
        && (points.len() < 4
            || mathutils_length(sub(*points.last().unwrap(), points[0])) > tolerance)
    {
        return Err(Problem::message(
            "The closed path must return to its starting vertex.",
        ));
    }
    let mut corners = points.to_vec();
    if closed {
        corners.push(points[1]);
    }
    for (k, triple) in corners.windows(3).enumerate() {
        budget.check()?;
        let u = sub(triple[1], triple[0]);
        let v = sub(triple[2], triple[1]);
        if mathutils_dot(u, v) < 0.
            && mathutils_length(cross(u, v))
                <= tolerance * (mathutils_length(u) + mathutils_length(v))
        {
            return Err(if vertices.is_some() {
                failure(
                    "The fitted curve doubles back on itself at the problem point; Show Problem Vertices selects it. More Control Points lets the curve follow the original bends more closely.",
                    &[(k + 1) % points.len()],
                )
            } else {
                Problem::message(
                    "The path doubles back over itself. Choose a non-overlapping path.",
                )
            });
        }
    }
    let boxes: Vec<([f64; 3], [f64; 3])> = points
        .windows(2)
        .map(|p| {
            (
                std::array::from_fn(|a| f64::from(p[0][a].min(p[1][a]))),
                std::array::from_fn(|a| f64::from(p[0][a].max(p[1][a]))),
            )
        })
        .collect();
    let mut axis = 0;
    let range = |a: usize| {
        points
            .iter()
            .map(|p| f64::from(p[a]))
            .fold(f64::NEG_INFINITY, f64::max)
            - points
                .iter()
                .map(|p| f64::from(p[a]))
                .fold(f64::INFINITY, f64::min)
    };
    for a in 1..3 {
        if range(a) > range(axis) {
            axis = a;
        }
    }
    let mut order: Vec<_> = (0..boxes.len()).collect();
    order.sort_by(|&a, &b| boxes[a].0[axis].total_cmp(&boxes[b].0[axis]));
    let mut active: Vec<usize> = Vec::new();
    for i in order {
        budget.check()?;
        let (low, high) = boxes[i];
        active.retain(|&j| boxes[j].1[axis] + tolerance >= low[axis]);
        for &j in &active {
            budget.check()?;
            if i.abs_diff(j) == 1
                || closed && i.abs_diff(j) == boxes.len() - 1
                || (0..3).filter(|&a| a != axis).any(|a| {
                    boxes[j].1[a] + tolerance < low[a] || high[a] + tolerance < boxes[j].0[a]
                })
            {
                continue;
            }
            if segment_distance(points[i], points[i + 1], points[j], points[j + 1]) <= tolerance {
                return Err(failure(
                    "The fitted path crosses or touches itself at the problem points; Show Problem Vertices selects them. Topopatch could not keep this curve from overlapping. More Control Points lets the curve follow the original bends more closely.",
                    &[i, i + 1, j, j + 1],
                ));
            }
        }
        active.push(i);
    }
    Ok(())
}
