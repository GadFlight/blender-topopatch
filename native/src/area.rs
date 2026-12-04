//! Retained polygon connectivity for repeated float32 displayed-area evaluation.
use crate::mesh_input::{displayed_area, read, valid_polygons};
use pyo3::{buffer::PyBuffer, exceptions::PyValueError, prelude::*};

#[pyclass(frozen)]
pub struct PolygonArea {
    vertices: usize,
    offsets: Vec<i32>,
    corners: Vec<i32>,
}

impl PolygonArea {
    pub(crate) fn vertices(&self) -> usize {
        self.vertices
    }
    pub(crate) fn from_rows(
        vertices: usize,
        offsets: Vec<i32>,
        corners: Vec<i32>,
    ) -> Result<Self, &'static str> {
        if !valid_polygons(&offsets, &corners, vertices) {
            return Err("Invalid polygon area rows");
        }
        Ok(Self {
            vertices,
            offsets,
            corners,
        })
    }

    pub(crate) fn measure_rows(&self, positions: &[f32]) -> Result<f64, &'static str> {
        if positions.len() != self.vertices * 3 {
            return Err("Polygon area position count changed");
        }
        Ok(self
            .offsets
            .windows(2)
            .map(|face| {
                let corners = &self.corners[face[0] as usize..face[1] as usize];
                f64::from(displayed_area(positions, corners))
            })
            .fold(0.0, |total, area| total + area))
    }
}

#[pymethods]
impl PolygonArea {
    #[allow(clippy::too_many_arguments, clippy::type_complexity)]
    fn fit_projected(
        &self,
        py: Python<'_>,
        positions: PyBuffer<f32>,
        targets: Vec<(usize, crate::Point)>,
        center: crate::Point,
        normal: crate::Point,
        target: f64,
        guide: &crate::surface_projector::SurfaceProjector,
        strength: f32,
        maps: crate::area_fit::Correspondence,
        order: crate::area_fit::Ordering,
        seconds: Option<f64>,
    ) -> PyResult<(Vec<(usize, crate::Point)>, usize, usize)> {
        let positions = read(py, positions, 3)?;
        let mut status = None;
        let fitted = py.detach(|| {
            crate::area_fit::projected(
                self,
                positions,
                targets,
                center,
                normal,
                target,
                guide,
                strength,
                maps,
                order,
                seconds,
                &mut status,
            )
        });
        match fitted {
            Ok(points) => {
                let (missed, outside) = status.unwrap_or((0, 0));
                Ok((points, missed, outside))
            }
            Err(error) => {
                let error = PyErr::from(error);
                if let Some(status) = status {
                    crate::errors::failure(py, &error)?.projection_status = Some(status);
                }
                Err(error)
            }
        }
    }
    #[allow(clippy::too_many_arguments)]
    fn fit(
        &self,
        py: Python<'_>,
        positions: PyBuffer<f32>,
        targets: Vec<(usize, crate::Point)>,
        center: crate::Point,
        normal: crate::Point,
        target: f64,
        seconds: Option<f64>,
    ) -> PyResult<Vec<(usize, crate::Point)>> {
        let positions = read(py, positions, 3)?;
        py.detach(|| {
            crate::area_fit::fit(self, positions, targets, center, normal, target, seconds)
        })
        .map_err(Into::into)
    }
    #[new]
    fn new(
        py: Python<'_>,
        vertices: usize,
        offsets: PyBuffer<i32>,
        corners: PyBuffer<i32>,
    ) -> PyResult<Self> {
        let offsets = read(py, offsets, 1)?;
        let corners = read(py, corners, 1)?;
        Self::from_rows(vertices, offsets, corners).map_err(PyValueError::new_err)
    }

    fn measure(&self, py: Python<'_>, positions: PyBuffer<f32>) -> PyResult<f64> {
        let positions = read(py, positions, 3)?;
        py.detach(|| self.measure_rows(&positions))
            .map_err(PyValueError::new_err)
    }
}

#[cfg(test)]
#[path = "../../tests/native_area.rs"]
mod tests;
