// SPDX-License-Identifier: CC0-1.0
//! Circle goals derive their guide directly from retained boundary and source coordinates.
use crate::{
    Point,
    budget::Budget,
    errors::Error,
    region_context::RegionContext,
    vector::{cross, mathutils_dot, mathutils_normalized, sub},
};
use pyo3::prelude::*;

pub(crate) struct Goal {
    pub surface: Option<crate::surface_projector::SurfaceProjector>,
    pub dome: Option<crate::dome::DomeProjector>,
    pub normal: Point,
    pub center: Point,
}
impl Goal {
    pub fn started(&self) -> bool {
        self.surface.as_ref().is_some_and(|s| s.distance() > 0.)
    }
    pub fn active(&self) -> bool {
        self.surface.is_some() || self.dome.is_some()
    }
}
pub(crate) fn prepare(
    ctx: &RegionContext,
    py: Python<'_>,
    points: &[Point],
    faces: &[usize],
    seed: usize,
    goal: &str,
    budget: &Budget,
) -> PyResult<Goal> {
    if !matches!(goal, "FLAT" | "ORIGINAL" | "DOME")
        || points.len() < 3
        || seed >= ctx.flags.hidden_vertices.len()
    {
        return Err(Error::Invalid("Invalid retained TopoCircle goal").into());
    }
    let normal = mathutils_normalized(cross(sub(points[1], points[0]), sub(points[2], points[1])));
    let center = crate::vector::mean(points.iter().copied());
    let surface = if goal == "ORIGINAL" {
        Some(py.detach(|| {
            crate::surface_projector::SurfaceProjector::from_mesh(
                &ctx.mesh,
                ctx.flags.hidden_vertices.as_ref().clone(),
                ctx.flags.hidden_faces.as_ref().clone(),
                faces.to_vec(),
                points.to_vec(),
                normal,
                1.,
                false,
                budget.remaining(),
            )
        })?)
    } else {
        None
    };
    let dome = if goal == "DOME" {
        let radius = points
            .iter()
            .map(|&p| mathutils_dot(sub(p, center), sub(p, center)))
            .sum::<f64>()
            / points.len() as f64;
        Some(crate::dome::DomeProjector::new(
            py,
            center,
            normal,
            radius,
            mathutils_dot(sub(ctx.point(seed), center), normal),
            Vec::new(),
            budget.remaining(),
        )?)
    } else {
        None
    };
    Ok(Goal {
        surface,
        dome,
        normal,
        center,
    })
}
