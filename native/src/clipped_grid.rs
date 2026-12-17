// SPDX-License-Identifier: CC0-1.0
//! Reconstruct and position a cropped lattice from outside fan evidence.
use crate::vector::{add, dot, sub};
use crate::{Point, adaptive::Input, budget::Budget, errors::Error};
use std::collections::{HashMap, HashSet};

pub(crate) type FanEvidence = (Vec<i32>, bool, bool, Vec<(usize, usize)>);
pub(crate) struct Clipped {
    boundary: usize,
    points: Vec<Point>,
    cells: Vec<Vec<usize>>,
}

pub(crate) fn build(
    ring: &[Point],
    counts: &[i32],
    eligible: bool,
    open_rim: bool,
    chords: &[(usize, usize)],
    budget: &Budget,
) -> Result<Option<Input>, Error> {
    if ring.len() != counts.len() {
        return Err(Error::Invalid("Invalid cropped grid boundary count"));
    }
    infer(ring, counts, eligible, open_rim, chords, budget)?
        .map(|layout| layout.position(ring, budget))
        .transpose()
}

pub(crate) fn infer(
    ring: &[Point],
    counts: &[i32],
    eligible: bool,
    open_rim: bool,
    chords: &[(usize, usize)],
    budget: &Budget,
) -> Result<Option<Clipped>, Error> {
    budget.check()?;
    let count = counts.len();
    if counts.iter().any(|&n| n < 0)
        || chords
            .iter()
            .any(|&(a, b)| a >= count || b >= count || a == b)
    {
        return Err(Error::Invalid("Invalid cropped grid fan evidence"));
    }
    if count < 4 || !eligible || !open_rim {
        return Ok(None);
    }
    let Some(layout) = advance(ring, counts.iter().map(|&k| 4 - k).collect(), budget, Ok)? else {
        return Ok(None);
    };
    let chords: HashSet<_> = chords.iter().map(|&(a, b)| (a.min(b), a.max(b))).collect();
    for face in &layout.cells {
        budget.check()?;
        for i in 0..4 {
            let (a, b) = (face[i], face[(i + 1) % 4]);
            if chords.contains(&(a.min(b), a.max(b))) {
                return Ok(None);
            }
        }
    }
    Ok(Some(layout))
}

/// One missing face fixes three corners. Adjacent one-face corners close a strip.
pub(crate) fn advance(
    ring: &[Point],
    mut remaining: Vec<i32>,
    budget: &Budget,
    project: impl Fn(Point) -> Result<Point, Error>,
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
        let Some((grow, _, i)) = (0..m)
            .filter_map(|i| {
                let (a, b, c) = (front[(i + m - 1) % m], front[i], front[(i + 1) % m]);
                if remaining[b] != 1 || remaining[a] == 1 {
                    return None;
                }
                let diagonal = sub(points[a], points[c]);
                Some((remaining[c] != 1, dot(diagonal, diagonal), i))
            })
            .min_by(|a, b| a.0.cmp(&b.0).then_with(|| a.1.total_cmp(&b.1)))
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
    pub(crate) fn into_input(self) -> Input {
        (self.boundary, self.points, self.cells)
    }

    pub(crate) fn continuity(
        &self,
        hints: &[(usize, usize)],
        budget: &Budget,
    ) -> Result<f64, Error> {
        let mut neighbors = vec![HashSet::new(); self.points.len()];
        let mut beside = HashMap::<(usize, usize), HashSet<usize>>::new();
        for face in &self.cells {
            budget.check()?;
            for i in 0..4 {
                let (a, v, b) = (face[(i + 3) % 4], face[i], face[(i + 1) % 4]);
                neighbors[v].extend([a, b]);
                beside.entry((v, a)).or_default().insert(b);
                beside.entry((v, b)).or_default().insert(a);
            }
        }
        let mut broken = 0;
        for &(a, b) in hints {
            budget.check()?;
            let connected = neighbors[a].iter().any(|&start| {
                if beside[&(a, start)].len() != 2 {
                    return false;
                }
                let (mut u, mut v) = (a, start);
                while v >= self.boundary {
                    let Some(&next) = neighbors[v]
                        .iter()
                        .find(|&&w| w != u && !beside[&(v, u)].contains(&w))
                    else {
                        return false;
                    };
                    (u, v) = (v, next);
                }
                v == b
            });
            broken += usize::from(!connected);
        }
        Ok(2. * broken as f64 / hints.len().max(1) as f64)
    }
    pub(crate) fn position(&self, ring: &[Point], budget: &Budget) -> Result<Input, Error> {
        Ok((
            ring.len(),
            diffuse(ring, self.points.len(), &self.cells, budget)?,
            self.cells.clone(),
        ))
    }
}

pub(crate) fn diffuse(
    ring: &[Point],
    count: usize,
    faces: &[Vec<usize>],
    budget: &Budget,
) -> Result<Vec<Point>, Error> {
    let n = ring.len();
    let diffusion = crate::adaptive::DiffusionTopology::new(n, count, faces, &|| budget.check())?;
    let mut points = ring.to_vec();
    points.resize(count, ring[0]);
    diffusion.target(&points, n, 0, None, budget.remaining(), &|| budget.check())
}
