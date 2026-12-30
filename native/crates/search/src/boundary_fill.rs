// SPDX-License-Identifier: CC0-1.0
//! Projection and simple-outline checks for concentric rings.
use crate::vector::{cross, dot, orient, sub};
use crate::{Point64, errors::Error};
type XY = [f64; 2];
const EPS: f64 = 1e-12;

fn unit(a: Point64) -> Result<Point64, Error> {
    let length = dot(a, a).sqrt();
    if length == 0. {
        return Err(Error::Solve {
            message: "The fallback boundary contains a collapsed edge or face.",
            reasons: 0,
        });
    }
    Ok(a.map(|v| v / length))
}
pub fn projected(points: &[Point64], direction: Point64) -> Result<Vec<XY>, Error> {
    if points.len() < 3
        || points
            .iter()
            .flatten()
            .chain(direction.iter())
            .any(|v| !v.is_finite())
    {
        return Err(Error::Invalid("Invalid boundary fill input"));
    }
    let extent = points
        .iter()
        .flat_map(|p| (0..3).map(move |i| (p[i] - points[0][i]).abs()))
        .fold(0., f64::max);
    if extent == 0. || !extent.is_finite() {
        return Err(Error::Solve {
            message: "The fallback boundary has no finite positive area.",
            reasons: 0,
        });
    }
    let owned: Vec<Point64> = points
        .iter()
        .map(|&p| sub(p, points[0]).map(|x| x / extent))
        .collect();
    let axis = (0..3)
        .min_by(|&a, &b| direction[a].abs().total_cmp(&direction[b].abs()))
        .unwrap();
    let helper = std::array::from_fn(|i| f64::from(i == axis));
    let direction = unit(direction)?;
    let u = unit(cross(helper, direction))?;
    let v = cross(direction, u);
    Ok(owned.iter().map(|&p| [dot(p, u), dot(p, v)]).collect())
}
fn intersects(a: XY, b: XY, c: XY, d: XY) -> bool {
    if a[0].max(b[0]) < c[0].min(d[0]) - EPS
        || c[0].max(d[0]) < a[0].min(b[0]) - EPS
        || a[1].max(b[1]) < c[1].min(d[1]) - EPS
        || c[1].max(d[1]) < a[1].min(b[1]) - EPS
    {
        return false;
    }
    let [ab, ba, cd, dc] = [
        orient(a, b, c),
        orient(a, b, d),
        orient(c, d, a),
        orient(c, d, b),
    ];
    ((ab <= EPS && ba >= -EPS) || (ba <= EPS && ab >= -EPS))
        && ((cd <= EPS && dc >= -EPS) || (dc <= EPS && cd >= -EPS))
}
pub fn simple(points: &[XY], check: &dyn Fn() -> Result<(), Error>) -> Result<(), Error> {
    for (i, &a) in points.iter().enumerate() {
        check()?;
        let b = points[(i + 1) % points.len()];
        if (a[0] - b[0]).powi(2) + (a[1] - b[1]).powi(2) <= EPS * EPS {
            return Err(Error::Solve {
                message: "The fallback boundary contains coincident adjacent vertices.",
                reasons: 0,
            });
        }
        for j in i + 1..points.len() {
            if j == i + 1 || i == 0 && j == points.len() - 1 {
                continue;
            }
            if intersects(a, b, points[j], points[(j + 1) % points.len()]) {
                return Err(Error::Solve {
                    message: "The fallback boundary crosses or touches itself.",
                    reasons: 0,
                });
            }
        }
    }
    Ok(())
}
