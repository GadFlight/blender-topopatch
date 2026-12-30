// SPDX-License-Identifier: CC0-1.0
//! Generated templates and the smoothing of their free vertices.
use crate::Point;
use crate::errors::Error;
use crate::vector::{dot, sub};

pub use crate::fill::Input;

/// A generated template: the [`crate::layout::Spec`] sides (`lower` is the far side),
/// rim-ordered UVs then interior UVs, its faces, and its starting rim vertex.
#[derive(Clone, Debug, PartialEq)]
pub struct Layout {
    pub width: usize,
    pub height: usize,
    pub lower: usize,
    pub uv: Vec<[f64; 2]>,
    pub faces: Vec<Vec<usize>>,
    pub start: usize,
}

/// Ordered neighbors and matrix rows depend only on the template's connectivity.
/// Rotating its boundary changes the right-hand side but leaves the matrix unchanged.
pub struct DiffusionTopology {
    movable: Vec<usize>,
    diagonal: Vec<f64>,
    adjacent: crate::diffusion::Neighbors,
    fixed: Vec<Vec<usize>>,
}
impl DiffusionTopology {
    pub fn new(
        boundary: usize,
        count: usize,
        faces: &[Vec<usize>],
        check: &dyn Fn() -> Result<(), Error>,
    ) -> Result<Self, Error> {
        let mut edges = std::collections::HashMap::<(usize, usize), usize>::with_capacity(
            count.saturating_mul(2),
        );
        let mut neighbors = vec![Vec::new(); count];
        for face in faces {
            check()?;
            for i in 0..face.len() {
                let a = face[i];
                let b = face[(i + 1) % face.len()];
                let key = (a.min(b), a.max(b));
                let count = edges.entry(key).or_default();
                if *count == 0 {
                    neighbors[a].push(b);
                    neighbors[b].push(a);
                }
                *count += 1;
            }
        }
        let movable: Vec<_> = (boundary..count)
            .filter(|&i| {
                neighbors[i]
                    .iter()
                    .all(|&j| edges[&(i.min(j), i.max(j))] >= 2)
            })
            .collect();
        let mut indices = vec![usize::MAX; count - boundary];
        for (i, &v) in movable.iter().enumerate() {
            indices[v - boundary] = i;
        }
        let mut adjacent = Vec::new();
        let mut fixed = Vec::new();
        let mut diagonal = Vec::new();
        for &i in &movable {
            check()?;
            let mut row = Vec::new();
            let mut pins = Vec::new();
            for &j in &neighbors[i] {
                if j >= boundary && indices[j - boundary] != usize::MAX {
                    row.push(crate::diffusion::Coupling::new(indices[j - boundary], 1.));
                } else {
                    pins.push(j);
                }
            }
            adjacent.push(row);
            fixed.push(pins);
            diagonal.push(neighbors[i].len() as f64);
        }
        Ok(Self {
            movable,
            diagonal,
            adjacent,
            fixed,
        })
    }
    pub fn target(
        &self,
        points: &[Point],
        boundary: usize,
        start: usize,
        tolerance: Option<f64>,
        remaining: Option<f64>,
        check: &(dyn Fn() -> Result<(), Error> + Sync),
    ) -> Result<Vec<Point>, Error> {
        let mut origin = [0.0; 3];
        for p in &points[..boundary] {
            for k in 0..3 {
                origin[k] += p[k];
            }
        }
        origin = origin.map(|v| v / boundary as f32);
        let mut rhs = Vec::with_capacity(self.fixed.len());
        for pins in &self.fixed {
            check()?;
            let mut sum = [0.; 3];
            for &j in pins {
                let j = if start != 0 && j < boundary {
                    (j + start) % boundary
                } else {
                    j
                };
                for k in 0..3 {
                    sum[k] += points[j][k] - origin[k];
                }
            }
            rhs.push(sum.map(f64::from));
        }
        let scale = points
            .iter()
            .map(|&p| f64::from(dot(sub(p, points[0]), sub(p, points[0]))).sqrt())
            .fold(0.0, f64::max);
        let displacement = crate::diffusion::solve_checked(
            &self.diagonal,
            &self.adjacent,
            &rhs,
            tolerance.unwrap_or((scale * 1e-7).max(1e-12)),
            remaining,
            check,
        )?;
        let mut target = points.to_vec();
        for (&i, row) in self.movable.iter().zip(displacement) {
            target[i] = std::array::from_fn(|k| origin[k] + row[k] as f32);
        }
        Ok(target)
    }
}
