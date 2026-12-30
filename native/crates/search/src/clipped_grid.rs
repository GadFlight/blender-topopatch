// SPDX-License-Identifier: CC0-1.0
//! Reconstruct and position a cropped lattice from outside fan evidence.
use crate::vector::{add, dot, sub};
use crate::{Point, adaptive::Input, budget::Budget, errors::Error};

pub struct Clipped {
    boundary: usize,
    points: Vec<Point>,
    cells: Vec<Vec<usize>>,
}

/// One missing face fixes three corners. Adjacent one-face corners close a strip.
pub fn advance(
    ring: &[Point],
    mut remaining: Vec<i32>,
    budget: &Budget,
    project: &dyn Fn(Point) -> Result<Point, Error>,
) -> Result<Option<Clipped>, Error> {
    let n = ring.len();
    if n < 4
        || !n.is_multiple_of(2)
        || remaining.len() != n
        || remaining.iter().any(|k| !(1..=3).contains(k))
        || remaining.iter().sum::<i32>() != 2 * n as i32 - 4
    {
        return Ok(None);
    }
    let mut front: Vec<_> = (0..n).collect();
    let mut points = ring.to_vec();
    let mut cells = Vec::new();
    while front.len() > 4 {
        budget.check()?;
        if cells.len() >= 65536.min(n.saturating_mul(n) / 16) {
            return Ok(None);
        }
        let m = front.len();
        /// A front corner to clip, ranked by `grow` then the squared diagonal.
        struct Clip {
            grow: bool,
            diagonal: f32,
            corner: usize,
        }
        let Some(Clip {
            grow, corner: i, ..
        }) = (0..m)
            .filter_map(|i| {
                let (a, b, c) = (front[(i + m - 1) % m], front[i], front[(i + 1) % m]);
                if remaining[b] != 1 || remaining[a] == 1 {
                    return None;
                }
                let diagonal = sub(points[a], points[c]);
                Some(Clip {
                    grow: remaining[c] != 1,
                    diagonal: dot(diagonal, diagonal),
                    corner: i,
                })
            })
            .min_by(|a, b| {
                a.grow
                    .cmp(&b.grow)
                    .then_with(|| a.diagonal.total_cmp(&b.diagonal))
            })
        else {
            return Ok(None);
        };
        let (a, b, c) = (front[(i + m - 1) % m], front[i], front[(i + 1) % m]);
        let d = if grow {
            let d = points.len();
            points.push(project(add(points[a], sub(points[c], points[b])))?);
            remaining.push(4);
            front[i] = d;
            d
        } else {
            let d = front[(i + 2) % m];
            if remaining[d] == 1 {
                return Ok(None);
            }
            front.remove(i);
            front.remove(i % (m - 1));
            d
        };
        for v in [a, b, c, d] {
            remaining[v] -= 1;
        }
        cells.push(vec![a, b, c, d]);
    }
    if front.iter().any(|&v| remaining[v] != 1) {
        return Ok(None);
    }
    cells.push(front);
    Ok(Some(Clipped {
        boundary: n,
        points,
        cells,
    }))
}

impl Clipped {
    pub fn into_input(self) -> Input {
        Input {
            boundary: self.boundary,
            points: self.points,
            faces: self.cells,
        }
    }
}
