// SPDX-License-Identifier: CC0-1.0
//! A sparse Cholesky factorization, for solving one surface system with many right-hand sides.
use crate::{Point, Point64, budget::Budget, diffusion::Neighbors, errors::Error};

/// The most rows ordered without dividing them further.
const LEAF: usize = 24;

/// One column of the factor below its diagonal.
#[derive(Default)]
struct Column {
    rows: Vec<u32>,
    values: Vec<f64>,
}

/// The factor of a symmetric positive semidefinite matrix.
pub struct Factor {
    /// The matrix row eliminated at each step.
    order: Vec<usize>,
    diagonal: Vec<f64>,
    columns: Vec<Column>,
}

/// Eliminate the two halves of the surface before the vertices that separate them, and so on
/// within each half. Neither half then fills in the other's columns.
fn dissection(points: &[Point], adjacent: &Neighbors) -> Vec<usize> {
    /// A part to order and where its last vertex goes.
    struct Part {
        rows: Vec<usize>,
        end: usize,
    }
    let count = points.len();
    let mut order = vec![0; count];
    let mut half = vec![0u32; count];
    let mut stamp = 0;
    let mut pending = vec![Part {
        rows: (0..count).collect(),
        end: count,
    }];
    while let Some(Part { mut rows, end }) = pending.pop() {
        if rows.len() <= LEAF {
            order[end - rows.len()..end].copy_from_slice(&rows);
            continue;
        }
        let span = |k: usize| {
            let (low, high) = rows
                .iter()
                .map(|&v| points[v][k])
                .fold((f32::INFINITY, f32::NEG_INFINITY), |(low, high), x| {
                    (low.min(x), high.max(x))
                });
            high - low
        };
        let axis = (0..3)
            .max_by(|&a, &b| span(a).total_cmp(&span(b)))
            .unwrap_or(0);
        let middle = rows.len() / 2;
        rows.select_nth_unstable_by(middle, |&a, &b| {
            points[a][axis].total_cmp(&points[b][axis]).then(a.cmp(&b))
        });
        let upper = rows.split_off(middle);
        stamp += 1;
        for &v in &upper {
            half[v] = stamp;
        }
        let (wall, lower): (Vec<_>, Vec<_>) = rows
            .into_iter()
            .partition(|&v| adjacent[v].iter().any(|c| half[c.other] == stamp));
        let end = end - wall.len();
        order[end..end + wall.len()].copy_from_slice(&wall);
        let below = end - upper.len();
        pending.push(Part { rows: upper, end });
        pending.push(Part {
            rows: lower,
            end: below,
        });
    }
    order
}

impl Factor {
    /// Factor the matrix with this `diagonal` and minus the couplings' weights beside it.
    /// `points` place its rows in space, which only guides the order.
    pub fn new(
        points: &[Point],
        diagonal: &[f64],
        adjacent: &Neighbors,
        budget: &Budget,
    ) -> Result<Self, Error> {
        const NONE: usize = usize::MAX;
        let count = diagonal.len();
        let order = dissection(points, adjacent);
        let mut step = vec![0; count];
        for (k, &row) in order.iter().enumerate() {
            step[row] = k;
        }
        let mut columns: Vec<Column> = Vec::new();
        columns.resize_with(count, Column::default);
        let mut pivots = vec![0.; count];
        // The elimination tree: the first later row each column reaches.
        let (mut parent, mut ancestor) = (vec![NONE; count], vec![NONE; count]);
        let mut seen = vec![NONE; count];
        let mut row = vec![0.; count];
        let (mut path, mut reached) = (Vec::new(), Vec::new());
        for k in 0..count {
            if k % 256 == 0 {
                budget.check()?;
            }
            let source = order[k];
            reached.clear();
            seen[k] = k;
            for coupling in &adjacent[source] {
                let column = step[coupling.other];
                if column >= k {
                    continue;
                }
                row[column] -= coupling.weight;
                let mut at = column;
                while ancestor[at] != NONE && ancestor[at] != k {
                    let next = ancestor[at];
                    ancestor[at] = k;
                    at = next;
                }
                if ancestor[at] == NONE {
                    ancestor[at] = k;
                    parent[at] = k;
                }
                let mut at = column;
                while seen[at] != k {
                    path.push(at);
                    seen[at] = k;
                    at = parent[at];
                }
                // Later paths hold columns eliminated earlier, or apart from this one.
                reached.extend(path.drain(..).rev());
            }
            let mut pivot = diagonal[source];
            while let Some(column) = reached.pop() {
                let value = std::mem::take(&mut row[column]) / pivots[column];
                let below = &mut columns[column];
                for (&at, &entry) in below.rows.iter().zip(&below.values) {
                    row[at as usize] -= entry * value;
                }
                pivot -= value * value;
                below.rows.push(k as u32);
                below.values.push(value);
            }
            if !pivot.is_finite() {
                return Err(Error::Solve {
                    message: "Nonfinite values",
                    reasons: 0,
                });
            }
            // A part of the surface nothing holds has one row too many. It stays at zero.
            pivots[k] = if pivot > 1e-13 * diagonal[source] {
                pivot.sqrt()
            } else {
                f64::INFINITY
            };
        }
        Ok(Self {
            order,
            diagonal: pivots,
            columns,
        })
    }

    pub fn solve(&self, rhs: &[Point64]) -> Vec<Point64> {
        let mut values: Vec<_> = self.order.iter().map(|&row| rhs[row]).collect();
        for (k, column) in self.columns.iter().enumerate() {
            let value = values[k].map(|x| x / self.diagonal[k]);
            values[k] = value;
            for (&at, &entry) in column.rows.iter().zip(&column.values) {
                for i in 0..3 {
                    values[at as usize][i] -= entry * value[i];
                }
            }
        }
        for (k, column) in self.columns.iter().enumerate().rev() {
            let mut value = values[k];
            for (&at, &entry) in column.rows.iter().zip(&column.values) {
                for i in 0..3 {
                    value[i] -= entry * values[at as usize][i];
                }
            }
            values[k] = value.map(|x| x / self.diagonal[k]);
        }
        let mut result = vec![[0.; 3]; values.len()];
        for (&row, value) in self.order.iter().zip(values) {
            result[row] = value;
        }
        result
    }
}
