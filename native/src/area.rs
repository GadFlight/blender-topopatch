// SPDX-License-Identifier: CC0-1.0
//! Retained polygon connectivity for repeated float32 displayed-area evaluation.
use crate::mesh_input::{displayed_area, valid_polygons};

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

#[cfg(test)]
#[path = "../../tests/native_area.rs"]
mod tests;
