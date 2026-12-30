// SPDX-License-Identifier: CC0-1.0
//! Source-bound TopoCircle measurement, plane fitting and representative seed selection.
use crate::{
    Point,
    budget::Budget,
    errors::Error,
    geometric::Node,
    mesh_input::MeshInput,
    vector::{cross, mathutils_dot, mathutils_length, mathutils_normalized, sub},
};
use pyo3::prelude::*;
use std::collections::BTreeSet;

#[pyclass(frozen)]
pub(crate) struct CirclePatch {
    pub(crate) ring: Vec<usize>,
    pub(crate) faces: Vec<usize>,
    pub(crate) targets: Vec<Point>,
    pub(crate) center: Point,
    pub(crate) area: f64,
    pub(crate) seed: usize,
}
#[pymethods]
impl CirclePatch {
    #[getter]
    fn ring(&self) -> Vec<usize> {
        self.ring.clone()
    }
    #[getter]
    fn faces(&self) -> Vec<usize> {
        self.faces.clone()
    }
    fn targets(&self) -> Vec<Point> {
        self.targets.clone()
    }
    #[getter]
    fn center(&self) -> Point {
        self.center
    }
    #[getter]
    fn area(&self) -> f64 {
        self.area
    }
    #[getter]
    fn seed(&self) -> usize {
        self.seed
    }
}

pub(crate) fn prepare(
    mesh: &MeshInput,
    ring: Vec<usize>,
    mut faces: Vec<usize>,
    budget: &Budget,
) -> Result<CirclePatch, Error> {
    budget.check()?;
    if ring.len() < 3
        || ring.iter().any(|&v| v >= mesh.positions.len() / 3)
        || faces.iter().any(|&f| f >= mesh.topology.offsets.len() - 1)
    {
        return Err(Error::Invalid("Invalid TopoCircle source rows"));
    }
    if faces.is_empty() {
        return Err(Error::Solve {
            message: "Select a filled surface patch or its closed boundary.",
            reasons: 0,
        });
    }
    faces.sort_unstable();
    faces.dedup();
    let crate::mesh_measure::Measure {
        displayed: area,
        area: surface_area,
        center: measured,
    } = crate::mesh_measure::surface(mesh, &faces, budget)?;
    if area <= 0. || surface_area <= 0. {
        return Err(Error::Solve {
            message: "The selected patch has no measurable surface area.",
            reasons: 0,
        });
    }
    let measured = measured.map(|x| x as f32);
    let points: Vec<_> = ring
        .iter()
        .flat_map(|&v| mesh.positions[v * 3..v * 3 + 3].iter().copied())
        .collect();
    let mut targets: Vec<Point> = crate::circle_fit::fit(&points, 0.)
        .map_err(|message| Error::Solve {
            message,
            reasons: 0,
        })?
        .into_iter()
        .map(|p| p.map(|v| v as f32))
        .collect();
    let old_center = crate::vector::mean(targets.iter().copied());
    let normal = mathutils_normalized(cross(
        sub(targets[1], old_center),
        sub(targets[2], old_center),
    ));
    let offset = sub(measured, old_center);
    let projection = mathutils_dot(offset, normal) as f32;
    let center = std::array::from_fn(|a| (old_center[a] + offset[a]) - normal[a] * projection);
    let shift = sub(center, old_center);
    for p in &mut targets {
        for a in 0..3 {
            p[a] += shift[a];
        }
    }
    let vertices: BTreeSet<_> = faces
        .iter()
        .flat_map(|&f| mesh.topology.face_vertices(f).iter().map(|&v| v as usize))
        .collect();
    let ids: Vec<_> = vertices.into_iter().collect();
    let points: Vec<Point> = ids.iter().map(|&v| mesh.point(v)).collect();
    let radius = area.sqrt();
    let tolerance = (radius * 1e-3)
        .max(
            measured
                .iter()
                .map(|v| f64::from(v.abs()))
                .fold(0., f64::max)
                * 1e-6,
        )
        .max(1e-9);
    let doubles: Vec<_> = points.iter().map(|p| p.map(f64::from)).collect();
    let tree = Node::build(&mut (0..points.len()).collect::<Vec<_>>(), &doubles, 0).unwrap();
    let mut axes = Vec::new();
    for a in 0..3 {
        if f64::from(measured[a].abs()) > tolerance
            || !points.iter().any(|p| f64::from(p[a]) < -tolerance)
            || !points.iter().any(|p| f64::from(p[a]) > tolerance)
        {
            continue;
        }
        let mut symmetric = true;
        for &p in &doubles {
            budget.check()?;
            let mut mirrored = p;
            mirrored[a] = -mirrored[a];
            let mut found = Vec::new();
            tree.within(&doubles, mirrored, tolerance, &mut found);
            if found.is_empty() {
                symmetric = false;
                break;
            }
        }
        if symmetric {
            axes.push(a);
        }
    }
    let distance = |i: usize| mathutils_dot(sub(points[i], measured), sub(points[i], measured));
    let nearest = |rows: Vec<usize>| {
        rows.into_iter().min_by(|&a, &b| {
            distance(a)
                .total_cmp(&distance(b))
                .then(ids[a].cmp(&ids[b]))
        })
    };
    let mut seed = nearest((0..ids.len()).collect()).unwrap();
    if !axes.is_empty() {
        let centered = (0..ids.len())
            .filter(|&i| {
                axes.iter()
                    .all(|&a| f64::from(points[i][a].abs()) <= tolerance)
            })
            .collect();
        if let Some(candidate) = nearest(centered)
            && mathutils_length(sub(points[candidate], measured))
                <= mathutils_length(sub(points[seed], measured)) + radius
        {
            seed = candidate;
        }
    }
    Ok(CirclePatch {
        ring,
        faces,
        targets,
        center,
        area,
        seed: ids[seed],
    })
}
