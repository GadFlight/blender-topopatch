//! Reconstruct and position a cropped lattice from outside fan evidence.
use crate::{Point, adaptive::Input, budget::Budget, errors::Error};
use std::collections::{BTreeMap, HashMap, HashSet};

pub(crate) type FanEvidence = (Vec<i32>, bool, bool, Vec<(usize, usize)>);
pub(crate) struct Clipped {
    boundary: Vec<(i64, i64)>,
    cells: Vec<(i64, i64)>,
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
    infer(counts, eligible, open_rim, chords, budget)?
        .map(|layout| layout.position(ring, budget))
        .transpose()
}

pub(crate) fn infer(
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
    let turns: Vec<_> = counts.iter().map(|&n| i64::from(n) - 2).collect();
    if turns.iter().sum::<i64>() != 4 {
        return Ok(None);
    }
    let mut points = vec![(0, 0)];
    let (mut x, mut y, mut dx, mut dy) = (0, 0, 1, 0);
    for i in 1..=count {
        budget.check()?;
        x += dx;
        y += dy;
        match turns[i % count] {
            1 => (dx, dy) = (-dy, dx),
            -1 => (dx, dy) = (dy, -dx),
            _ => (),
        }
        if i < count {
            points.push((x, y));
        }
    }
    if (x, y) != (0, 0) || points.iter().collect::<HashSet<_>>().len() != count {
        return Ok(None);
    }
    let mut crossings: BTreeMap<i64, Vec<i64>> = BTreeMap::new();
    for i in 0..count {
        let ((x, y), (u, v)) = (points[i], points[(i + 1) % count]);
        if x == u {
            crossings.entry(y.min(v)).or_default().push(x);
        }
    }
    let mut cells = Vec::new();
    for (row, mut xs) in crossings {
        budget.check()?;
        xs.sort_unstable();
        if xs.len() % 2 != 0 {
            return Ok(None);
        }
        for pair in xs.as_chunks::<2>().0 {
            for column in pair[0]..pair[1] {
                budget.check()?;
                cells.push((column, row));
            }
        }
    }
    if cells.is_empty() {
        return Ok(None);
    }
    let boundary: HashMap<_, _> = points.iter().enumerate().map(|(i, &p)| (p, i)).collect();
    let chords: HashSet<_> = chords.iter().map(|&(a, b)| (a.min(b), a.max(b))).collect();
    for &(x, y) in &cells {
        budget.check()?;
        let corners = [(x, y), (x + 1, y), (x + 1, y + 1), (x, y + 1)];
        for i in 0..4 {
            if let (Some(&a), Some(&b)) = (
                boundary.get(&corners[i]),
                boundary.get(&corners[(i + 1) % 4]),
            ) && chords.contains(&(a.min(b), a.max(b)))
            {
                return Ok(None);
            }
        }
    }
    Ok(Some(Clipped {
        boundary: points,
        cells,
    }))
}

impl Clipped {
    pub(crate) fn continuity(
        &self,
        hints: &[(usize, usize)],
        budget: &Budget,
    ) -> Result<f64, Error> {
        let cells: HashSet<_> = self.cells.iter().copied().collect();
        let mut broken = 0;
        for &(a, b) in hints {
            budget.check()?;
            let ((x, y), (u, v)) = (self.boundary[a], self.boundary[b]);
            let connected = if x == u {
                (y.min(v)..y.max(v)).all(|j| cells.contains(&(x - 1, j)) && cells.contains(&(x, j)))
            } else if y == v {
                (x.min(u)..x.max(u)).all(|i| cells.contains(&(i, y - 1)) && cells.contains(&(i, y)))
            } else {
                false
            };
            broken += usize::from(!connected);
        }
        Ok(2. * broken as f64 / hints.len().max(1) as f64)
    }
    pub(crate) fn position(&self, ring: &[Point], budget: &Budget) -> Result<Input, Error> {
        let points = &self.boundary;
        let count = points.len();
        let boundary: HashMap<_, _> = points.iter().enumerate().map(|(i, &p)| (p, i)).collect();
        let uv: Vec<_> = points.iter().map(|&(x, y)| [x as f64, y as f64]).collect();
        let fitted = crate::layout::BoundaryFit::new(&uv, ring)?;
        let mut coordinates = ring.to_vec();
        let mut vertices = boundary;
        let mut faces = Vec::new();
        for &(x, y) in &self.cells {
            budget.check()?;
            let mut face = Vec::with_capacity(4);
            for p in [(x, y), (x + 1, y), (x + 1, y + 1), (x, y + 1)] {
                let index = *vertices.entry(p).or_insert_with(|| {
                    let index = coordinates.len();
                    coordinates.push(fitted.position([p.0 as f64, p.1 as f64]));
                    index
                });
                face.push(index);
            }
            faces.push(face);
        }
        Ok((count, coordinates, faces))
    }
}

#[pyo3::pyfunction]
pub(crate) fn has_clipped_grid(
    py: pyo3::Python<'_>,
    counts: Vec<i32>,
    eligible: bool,
    open_rim: bool,
    chords: Vec<(usize, usize)>,
    seconds: Option<f64>,
) -> pyo3::PyResult<bool> {
    if !crate::budget::valid_seconds(seconds) {
        return Err(Error::Invalid("Invalid clipped inference budget").into());
    }
    py.detach(|| {
        infer(
            &counts,
            eligible,
            open_rim,
            &chords,
            &Budget::start(seconds),
        )
        .map(|v| v.is_some())
    })
    .map_err(Into::into)
}
