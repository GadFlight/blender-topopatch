//! Harmonic source correspondence for a protected half-band, including existing plane seams.
use crate::{
    Point,
    budget::Budget,
    errors::Error,
    mesh_input::MeshInput,
    surface_projector::TriangleDistance,
    vector::{cross, mathutils_length, sub},
};
use pyo3::prelude::*;
use std::collections::{BTreeMap, BTreeSet, HashMap, VecDeque};

pub(crate) struct Chart {
    tree: TriangleDistance,
    uv: Vec<Point>,
    source: Vec<Point>,
    periodic: Option<(usize, usize)>,
}
impl Chart {
    pub(crate) fn sample(&self, u: f64, v: f64, budget: &Budget) -> Result<Point, Error> {
        let query = if let Some((a, b)) = self.periodic {
            let station = |n| {
                let row = u * n as f64;
                let i = row.floor();
                let t = row - i;
                let p = circle(i / n as f64);
                let q = circle((i + 1.) / n as f64);
                std::array::from_fn::<_, 3, _>(|j| p[j] * (1. - t as f32) + q[j] * t as f32)
            };
            let (p, q) = (station(a), station(b));
            std::array::from_fn(|i| p[i] * (1. - v as f32) + 2. * q[i] * v as f32)
        } else {
            [u as f32, v as f32, 0.]
        };
        let (hit, [a, b, c], distance) = self.tree.nearest(query, budget)?;
        if distance > 1e-5 {
            return Err(Error::Solve(
                "A generated strip between the two fixed borders could not place all of its new vertices on the selected surface.",
                0,
            ));
        }
        let ab = sub(self.uv[b], self.uv[a]);
        let ac = sub(self.uv[c], self.uv[a]);
        let delta = sub(hit, self.uv[a]);
        let determinant = f64::from(ab[0]) * f64::from(ac[1]) - f64::from(ab[1]) * f64::from(ac[0]);
        let first = (f64::from(delta[0]) * f64::from(ac[1])
            - f64::from(delta[1]) * f64::from(ac[0]))
            / determinant;
        let second = (f64::from(ab[0]) * f64::from(delta[1])
            - f64::from(ab[1]) * f64::from(delta[0]))
            / determinant;
        let weights = [(1. - first - second) as f32, first as f32, second as f32];
        Ok(std::array::from_fn(|axis| {
            (self.source[a][axis] * weights[0] + self.source[b][axis] * weights[1])
                + self.source[c][axis] * weights[2]
        }))
    }
}

fn circle(u: f64) -> Point {
    let (s, c) = (u * std::f64::consts::TAU).sin_cos();
    [c as f32, s as f32, 0.]
}
#[allow(clippy::too_many_arguments)]
pub(crate) fn prepare(
    mesh: &MeshInput,
    py: Python<'_>,
    faces: &[usize],
    lower: &[usize],
    upper: &[usize],
    rim: &[usize],
    axis: Option<usize>,
    budget: &Budget,
) -> PyResult<Chart> {
    budget.check()?;
    let corners = |f: usize| mesh.topology.face_vertices(f);
    let selected: Vec<_> = faces
        .iter()
        .copied()
        .filter(|&f| {
            axis.is_none_or(|axis| {
                corners(f).iter().all(|&v| {
                    mesh.positions[v as usize * 3 + axis]
                        >= -(crate::reflection::MIRROR_DISTANCE as f32)
                })
            })
        })
        .collect();
    let vertices: BTreeSet<_> = selected
        .iter()
        .flat_map(|&f| corners(f).iter().map(|&v| v as usize))
        .collect();
    let rows: Vec<_> = vertices.into_iter().collect();
    let indices: HashMap<_, _> = rows.iter().enumerate().map(|(i, &v)| (v, i)).collect();
    let points: Vec<Point> = rows.iter().map(|&v| mesh.point(v)).collect();
    let polygons: Vec<Vec<_>> = selected
        .iter()
        .map(|&f| corners(f).iter().map(|&v| indices[&(v as usize)]).collect())
        .collect();
    let match_rows = |ring: &[usize]| -> Result<Vec<usize>, Error> {
        ring.iter()
            .map(|&v| {
                indices.get(&rim[v]).copied().ok_or(Error::Solve(
                    "Topopatch could not trace the fixed border through the selected band faces.",
                    0,
                ))
            })
            .collect()
    };
    let bottom = match_rows(lower)?;
    let top = match_rows(upper)?;
    let mut fixed = BTreeMap::new();
    for (row, ring) in [&bottom, &top].into_iter().enumerate() {
        for (i, &v) in ring.iter().enumerate() {
            let p = if axis.is_some() {
                [i as f32 / (ring.len() - 1) as f32, row as f32, 0.]
            } else {
                let mut p = circle(i as f64 / ring.len() as f64);
                p[2] = row as f32;
                p
            };
            fixed.insert(v, p);
        }
    }
    let mut neighbors = vec![BTreeSet::new(); points.len()];
    for face in &polygons {
        for i in 0..face.len() {
            let a = face[i];
            let b = face[(i + 1) % face.len()];
            neighbors[a].insert(b);
            neighbors[b].insert(a);
        }
    }
    if let Some(axis) = axis {
        for (a, b, u) in [
            (bottom[0], top[0], 0.),
            (*bottom.last().unwrap(), *top.last().unwrap(), 1.),
        ] {
            let mut previous = vec![None; points.len()];
            let mut seen = vec![false; points.len()];
            seen[a] = true;
            let mut pending = VecDeque::from([a]);
            while !seen[b]
                && let Some(v) = pending.pop_front()
            {
                budget.check()?;
                for &other in &neighbors[v] {
                    if points[other][axis].abs() <= (crate::reflection::MIRROR_DISTANCE as f32)
                        && !seen[other]
                    {
                        seen[other] = true;
                        previous[other] = Some(v);
                        pending.push_back(other);
                    }
                }
            }
            if !seen[b] {
                return Err(Error::Solve("The protected band needs an existing edge seam on the symmetry plane. Source faces are not split.", 0).into());
            }
            let mut path = vec![b];
            while let Some(parent) = previous[*path.last().unwrap()] {
                path.push(parent);
            }
            path.reverse();
            let mut lengths = vec![0.];
            for pair in path.windows(2) {
                lengths.push(
                    lengths.last().unwrap()
                        + mathutils_length(sub(points[pair[1]], points[pair[0]])),
                );
            }
            let total = *lengths.last().unwrap();
            if total == 0. {
                return Err(Error::Solve("The protected band seam has zero length.", 0).into());
            }
            for (&v, distance) in path.iter().zip(lengths) {
                fixed.insert(v, [u, (distance / total) as f32, 0.]);
            }
        }
    }
    let moving: Vec<_> = (0..points.len())
        .filter(|v| !fixed.contains_key(v))
        .collect();
    let base = crate::splice::from_patch(points.clone(), polygons.clone())?;
    let mut diffusion = crate::diffusion::Diffusion::new(&base, 1e-9)?;
    diffusion.add_neighbor_rows(moving.clone(), &neighbors)?;
    let fixed: Vec<_> = fixed.into_iter().collect();
    let (diagonal, adjacent, rhs) =
        diffusion.assemble(&moving, &fixed, budget.remaining(), None)?;
    let solved = py.detach(|| {
        crate::diffusion::solve_checked(
            &diagonal,
            &adjacent,
            &rhs,
            1e-9,
            budget.remaining(),
            &|| budget.check(),
        )
    })?;
    let mut uv = vec![[0.; 3]; points.len()];
    for (v, p) in fixed {
        uv[v] = p;
    }
    for (v, p) in moving.into_iter().zip(solved) {
        uv[v] = p.map(|v| v as f32);
    }
    if axis.is_none() {
        for p in &mut uv {
            let r = p[0].hypot(p[1]);
            if r < 1e-8 {
                return Err(Error::Solve("Band chart lost its angular correspondence.", 0).into());
            }
            *p = [p[0] / r * (1. + p[2]), p[1] / r * (1. + p[2]), 0.];
        }
    }
    let mut triangles = Vec::new();
    for face in &polygons {
        let polygon: Vec<_> = face.iter().map(|&v| uv[v]).collect();
        for triangle in crate::tessellation::polygon_checked(&polygon, &|| budget.check())? {
            let [a, b, c] = triangle.map(|i| face[i]);
            if cross(sub(uv[b], uv[a]), sub(uv[c], uv[a]))[2].abs() >= 1e-14 {
                triangles.push(vec![a, b, c]);
            }
        }
    }
    if triangles.is_empty() {
        return Err(Error::Solve("The protected band surface mapping collapsed.", 0).into());
    }
    let chart = crate::splice::from_patch(uv.clone(), triangles.clone())?;
    let tree = TriangleDistance::from_mesh(&chart, (0..triangles.len()).collect(), budget)?;
    Ok(Chart {
        tree,
        uv,
        source: points,
        periodic: axis.is_none().then_some((bottom.len(), top.len())),
    })
}
