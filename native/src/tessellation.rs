// SPDX-FileCopyrightText: 2023 Blender Authors
// SPDX-FileCopyrightText: 2001-2002 NaN Holding BV. All rights reserved.
// SPDX-License-Identifier: GPL-2.0-or-later
//! BTR tessellation using Blender-compatible projection and alternating ear selection.
// Algorithm adapted from Blender's polyfill_2d.cc and mesh_tessellate.cc
// (Blender Authors, GPL-2.0-or-later). Spatial tests use owned rows instead of Blender's KDTree.
use crate::vector::{cross, dot, sub};
use crate::{Point, errors::Error};

fn project(points: &[Point]) -> Vec<[f32; 2]> {
    let mut normal = [0.0; 3];
    let mut previous = points[points.len() - 1];
    for &point in points {
        for (axis, value) in normal.iter_mut().enumerate() {
            let i = (axis + 1) % 3;
            let j = (axis + 2) % 3;
            *value += (previous[i] - point[i]) * (previous[j] + point[j]);
        }
        previous = point;
    }
    let length = dot(normal, normal);
    normal = if length > 1e-35 {
        normal.map(|v| -v * (1.0 / length.sqrt()))
    } else {
        [0.0, 0.0, -1.0]
    };
    let f = normal[0] * normal[0] + normal[1] * normal[1];
    let (u, v) = if f > f32::EPSILON {
        let d = 1.0 / f.sqrt();
        let u = [normal[1] * d, -normal[0] * d, 0.0];
        (
            u,
            [
                -normal[2] * u[1],
                normal[2] * u[0],
                normal[0] * u[1] - normal[1] * u[0],
            ],
        )
    } else {
        (
            [if normal[2] < 0.0 { -1.0 } else { 1.0 }, 0.0, 0.0],
            [0.0, 1.0, 0.0],
        )
    };
    points.iter().map(|&p| [dot(u, p), dot(v, p)]).collect()
}

fn sign(a: [f32; 2], b: [f32; 2], c: [f32; 2]) -> i8 {
    let d = [b[0] - c[0], b[1] - c[1]];
    let e = [a[0] - c[0], a[1] - c[1]];
    let value = d[0] * e[1] - e[0] * d[1];
    if value > 0.0 {
        1
    } else if value == 0.0 {
        0
    } else {
        -1
    }
}

/// Whether an active concave vertex lies inside `tri`. `concave` is the number of active
/// vertices with a non-positive sign; like Blender's polyfill, stop after visiting them all.
fn blocked(
    points: &[[f32; 2]],
    signs: &[i8],
    active: &[bool],
    concave: usize,
    tri: [usize; 3],
    check: &dyn Fn() -> Result<(), Error>,
) -> Result<bool, Error> {
    let edges: [[f32; 2]; 3] = std::array::from_fn(|i| {
        let a = points[tri[i]];
        let b = points[tri[(i + 1) % 3]];
        [b[0] - a[0], b[1] - a[1]]
    });
    let constants: [f32; 3] = std::array::from_fn(|i| {
        let p = points[tri[i]];
        edges[i][0] * p[1] - p[0] * edges[i][1]
    });
    let bounds: [[f32; 2]; 2] = std::array::from_fn(|axis| {
        [
            tri.iter()
                .map(|&i| points[i][axis])
                .fold(f32::INFINITY, f32::min),
            tri.iter()
                .map(|&i| points[i][axis])
                .fold(f32::NEG_INFINITY, f32::max),
        ]
    });
    let mut considered = 0;
    for (i, p) in points.iter().enumerate() {
        if i % 256 == 0 {
            check()?;
        }
        if !active[i] || signs[i] == 1 {
            continue;
        }
        if considered == concave {
            break;
        }
        considered += 1;
        if !tri.contains(&i)
            && (0..2).all(|axis| p[axis] >= bounds[axis][0] && p[axis] <= bounds[axis][1])
            && [1, 2, 0]
                .into_iter()
                .all(|j| edges[j][1] * p[0] - edges[j][0] * p[1] + constants[j] >= 0.)
        {
            return Ok(true);
        }
    }
    Ok(false)
}

pub(crate) fn polygon(points: &[Point]) -> Vec<[usize; 3]> {
    polygon_checked(points, &|| Ok(())).expect("unlimited tessellation cannot expire")
}

pub(crate) fn polygon_checked(
    points: &[Point],
    check: &dyn Fn() -> Result<(), Error>,
) -> Result<Vec<[usize; 3]>, Error> {
    check()?;
    match points.len() {
        3 => return Ok(vec![[0, 1, 2]]),
        4 => {
            let [a, b, c, d] = [points[0], points[1], points[2], points[3]];
            return Ok(
                if dot(cross(sub(b, a), sub(c, a)), cross(sub(d, a), sub(c, a))) > 0.0 {
                    vec![[0, 1, 3], [1, 2, 3]]
                } else {
                    vec![[0, 1, 2], [0, 2, 3]]
                },
            );
        }
        _ => {}
    }
    polyfill_checked(points, check)
}

/// BVHTree.FromPolygons uses general polygon filling even for quads, preserving cyclic
/// triangle order as well as the diagonal. Mesh tessellation keeps its fast quad path above.
pub(crate) fn polyfill_checked(
    points: &[Point],
    check: &dyn Fn() -> Result<(), Error>,
) -> Result<Vec<[usize; 3]>, Error> {
    check()?;
    if points.len() == 3 {
        return Ok(vec![[0, 1, 2]]);
    }
    let points = project(points);
    let count = points.len();
    let mut next: Vec<_> = (0..count).map(|i| (i + 1) % count).collect();
    let mut prev: Vec<_> = (0..count).map(|i| (i + count - 1) % count).collect();
    let mut signs: Vec<_> = (0..count)
        .map(|i| sign(points[prev[i]], points[i], points[next[i]]))
        .collect();
    let mut concave = signs.iter().filter(|&&s| s != 1).count();
    let mut active = vec![true; count];
    let mut head = 0;
    let mut start = 0;
    let mut reverse = false;
    let mut result = Vec::with_capacity(count - 2);
    for remaining in (4..=count).rev() {
        check()?;
        let mut ear = None;
        for accept in [1, 0] {
            let mut i = start;
            for step in 0..remaining {
                if step % 256 == 0 {
                    check()?;
                }
                if concave == 0
                    || (signs[i] == accept
                        && !blocked(
                            &points,
                            &signs,
                            &active,
                            concave,
                            [i, next[i], prev[i]],
                            check,
                        )?)
                {
                    ear = Some(i);
                    break;
                }
                i = if reverse { prev[i] } else { next[i] };
            }
            if ear.is_some() {
                break;
            }
        }
        let ear = if let Some(ear) = ear {
            ear
        } else {
            let mut i = start;
            let mut chosen = start;
            for step in 0..remaining {
                if step % 256 == 0 {
                    check()?;
                }
                if signs[i] != -1 {
                    chosen = i;
                    break;
                }
                i = next[i];
            }
            chosen
        };
        let (a, b) = (prev[ear], next[ear]);
        result.push([a, ear, b]);
        active[ear] = false;
        if signs[ear] != 1 {
            concave -= 1;
        }
        next[a] = b;
        prev[b] = a;
        if head == ear {
            head = b;
        }
        for i in [a, b] {
            if signs[i] != 1 {
                signs[i] = sign(points[prev[i]], points[i], points[next[i]]);
                if signs[i] == 1 {
                    concave -= 1;
                }
            }
        }
        start = if reverse { prev[a] } else { next[b] };
        if signs[start] != 1 {
            start = if reverse { prev[start] } else { next[start] };
            reverse = !reverse;
        }
    }
    result.push([head, next[head], next[next[head]]]);
    Ok(result)
}
