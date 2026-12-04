//! Parabolic goals with retained circular or triangle-distance border guides.
use crate::{
    Point,
    budget::Budget,
    errors::Error,
    vector::{mathutils_dot as dot, sub},
    work_queue::Expanded,
};
use pyo3::prelude::*;

#[pyclass(frozen, from_py_object)]
#[derive(Clone)]
pub(crate) struct DomeProjector {
    center: Point,
    normal: Point,
    radius_squared: f64,
    height: f64,
    rim: Option<std::sync::Arc<crate::surface_projector::TriangleDistance>>,
}
impl DomeProjector {
    pub(crate) fn prepare(
        center: Point,
        normal: Point,
        radius_squared: f64,
        height: f64,
        boundary: Vec<Point>,
        seconds: Option<f64>,
    ) -> Result<Self, Error> {
        if center.iter().chain(&normal).any(|v| !v.is_finite())
            || dot(normal, normal) <= 0.
            || !radius_squared.is_finite()
            || radius_squared <= 0.
            || !height.is_finite()
            || !crate::budget::valid_seconds(seconds)
            || boundary.iter().flatten().any(|v| !v.is_finite())
            || !boundary.is_empty() && boundary.len() < 3
        {
            return Err(Error::Invalid("Invalid dome goal"));
        }
        let budget = Budget::start(seconds);
        budget.check()?;
        let rim = if boundary.is_empty() {
            None
        } else {
            let height = radius_squared.sqrt() as f32;
            let triangles = (0..boundary.len())
                .map(|i| {
                    let b = boundary[(i + 1) % boundary.len()];
                    [
                        boundary[i],
                        b,
                        std::array::from_fn(|a| b[a] + normal[a] * height),
                    ]
                })
                .collect();
            Some(crate::surface_projector::TriangleDistance::new(
                triangles, &budget,
            )?)
        };
        Ok(Self {
            center,
            normal,
            radius_squared,
            height,
            rim: rim.map(std::sync::Arc::new),
        })
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn mapped(
        &self,
        candidate: &Expanded,
        boundary: &[Point],
        strength: f64,
        masks: &[u8],
        tolerance: f64,
        partial: bool,
        budget: &Budget,
    ) -> Result<Option<(Expanded, usize)>, Error> {
        self.mapped_detailed(
            candidate, boundary, strength, masks, tolerance, partial, budget,
        )
        .map(|result| result.map(|(candidate, missed, _)| (candidate, missed)))
    }
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn mapped_detailed(
        &self,
        candidate: &Expanded,
        boundary: &[Point],
        strength: f64,
        masks: &[u8],
        tolerance: f64,
        partial: bool,
        budget: &Budget,
    ) -> Result<Option<(Expanded, usize, f32)>, Error> {
        if candidate.input.0 != boundary.len() || boundary.iter().flatten().any(|v| !v.is_finite())
        {
            return Err(Error::Invalid("Invalid dome candidate"));
        }
        budget.check()?;
        let inside = self.projected(&candidate.input.1[candidate.input.0..], strength, budget)?;
        crate::surface_projector::projected_patch_detailed(
            candidate,
            boundary,
            inside,
            self.normal,
            masks,
            tolerance,
            partial,
            0,
            budget,
        )
    }

    pub(crate) fn projected(
        &self,
        points: &[Point],
        strength: f64,
        budget: &Budget,
    ) -> Result<Vec<Point>, Error> {
        budget.check()?;
        if !strength.is_finite() || points.iter().flatten().any(|v| !v.is_finite()) {
            return Err(Error::Invalid("Invalid dome projection"));
        }
        let mut result = Vec::with_capacity(points.len());
        for (i, &p) in points.iter().enumerate() {
            if i % 256 == 0 {
                budget.check()?;
            }
            let offset = sub(p, self.center);
            let distance = dot(offset, self.normal) as f32;
            let radial = std::array::from_fn(|k| offset[k] - self.normal[k] * distance);
            let fraction = if let Some(rim) = &self.rim {
                let radius = dot(radial, radial).sqrt() + rim.distance(p, budget)?;
                if radius > 0. {
                    1. - dot(radial, radial) / (radius * radius)
                } else {
                    0.
                }
            } else {
                (1. - dot(radial, radial) / self.radius_squared).max(0.)
            };
            let height = (self.height * strength * fraction) as f32;
            result.push(std::array::from_fn(|k| p[k] + self.normal[k] * height));
        }
        Ok(result)
    }
}
#[pymethods]
impl DomeProjector {
    fn project(
        &self,
        py: Python<'_>,
        points: Vec<Point>,
        strength: f64,
        seconds: Option<f64>,
    ) -> PyResult<Vec<Point>> {
        if !crate::budget::valid_seconds(seconds) {
            return Err(Error::Invalid("Invalid dome projection budget").into());
        }
        py.detach(|| self.projected(&points, strength, &Budget::start(seconds)))
            .map_err(Into::into)
    }

    #[new]
    #[pyo3(signature=(center,normal,radius_squared,height,boundary=Vec::new(),seconds=None))]
    pub(crate) fn new(
        py: Python<'_>,
        center: Point,
        normal: Point,
        radius_squared: f64,
        height: f64,
        boundary: Vec<Point>,
        seconds: Option<f64>,
    ) -> PyResult<Self> {
        py.detach(|| Self::prepare(center, normal, radius_squared, height, boundary, seconds))
            .map_err(Into::into)
    }
    #[allow(clippy::too_many_arguments)]
    fn project_expansion(
        &self,
        py: Python<'_>,
        candidate: &Expanded,
        boundary: Vec<Point>,
        strength: f64,
        masks: Vec<u8>,
        tolerance: f64,
        partial: bool,
        seconds: Option<f64>,
    ) -> PyResult<Option<(Expanded, usize)>> {
        if !crate::budget::valid_seconds(seconds)
            || candidate.input.0 != boundary.len()
            || boundary.iter().flatten().any(|v| !v.is_finite())
        {
            return Err(Error::Invalid("Invalid dome candidate").into());
        }
        py.detach(|| {
            self.mapped(
                candidate,
                &boundary,
                strength,
                &masks,
                tolerance,
                partial,
                &Budget::start(seconds),
            )
        })
        .map_err(Into::into)
    }
}
