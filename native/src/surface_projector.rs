// SPDX-License-Identifier: CC0-1.0
//! Python entry point for attribute transfer samples.
use crate::py_errors::PyResult;
use crate::vector::sub;
use crate::{Point, budget::Budget, errors::Error, mesh_input::read};
use pyo3::{buffer::PyBuffer, prelude::*};
use rayon::prelude::*;
pub use topopatch_search::surface_projector::*;

/// Each query's donor face and the closest position on it.
#[pyclass(frozen, get_all, skip_from_py_object, module = "_analysis")]
pub(crate) struct AttributeSamples {
    faces: Vec<usize>,
    points: Vec<Point>,
}

/// Closest donor-face positions for Blender's vertex and corner interpolation.
#[pyfunction]
pub(crate) fn attribute_samples(
    py: Python<'_>,
    points: PyBuffer<f32>,
    offsets: PyBuffer<i32>,
    corners: PyBuffer<i32>,
    queries: PyBuffer<f32>,
    preferred: PyBuffer<i32>,
    selected: Option<Vec<usize>>,
) -> PyResult<AttributeSamples> {
    let points = read(py, points, 3)?;
    let offsets = read(py, offsets, 1)?;
    let corners = read(py, corners, 1)?;
    let queries = read(py, queries, 3)?;
    let preferred = read(py, preferred, 1)?;
    let points = points.as_chunks::<3>().0;
    let queries = queries.as_chunks::<3>().0;
    if offsets.len() < 2
        || offsets.first() != Some(&0)
        || offsets.last().copied() != i32::try_from(corners.len()).ok()
        || offsets
            .windows(2)
            .any(|w| i64::from(w[1]) - i64::from(w[0]) < 3)
        || corners.iter().any(|&v| v < 0 || v as usize >= points.len())
        || queries.iter().flatten().any(|v| !v.is_finite())
        || preferred.len() != queries.len()
        || preferred
            .iter()
            .any(|&f| f < 0 || f as usize >= offsets.len() - 1)
        || selected
            .as_ref()
            .is_some_and(|rows| rows.iter().any(|&f| f >= offsets.len() - 1))
    {
        return Err(Error::Invalid("Invalid attribute surface input").into());
    }
    py.detach(|| -> Result<_, Error> {
        let budget = Budget::start(None);
        let mut triangles = Vec::new();
        let mut owners = Vec::new();
        let mut ranges = vec![0..0; offsets.len() - 1];
        for face in selected.unwrap_or_else(|| (0..offsets.len() - 1).collect()) {
            let start = triangles.len();
            let polygon: Vec<_> = corners[offsets[face] as usize..offsets[face + 1] as usize]
                .iter()
                .map(|&v| points[v as usize])
                .collect();
            for tri in crate::tessellation::polygon_checked(&polygon, &|| Ok(()))? {
                triangles.push(tri.map(|v| polygon[v]));
                owners.push(face);
            }
            ranges[face] = start..triangles.len();
        }
        let tree = TriangleDistance::new(triangles, &budget)?;
        let hits = queries
            .par_iter()
            .zip(&preferred)
            .map(|(&point, &preferred)| {
                let Nearest {
                    point: mut sample,
                    triangle,
                    mut distance,
                } = tree.nearest(point, &budget)?;
                let mut face = owners[triangle[0] / 3];
                let preferred = preferred as usize;
                let tolerance = f64::from(point.iter().map(|p| p.abs()).fold(0., f32::max))
                    * f64::from(8. * f32::EPSILON);
                if preferred != face {
                    // At shared edges preserve the existing centroid preference.
                    let best = ranges[preferred]
                        .clone()
                        .map(|index| {
                            let tri = std::array::from_fn(|v| tree.source.point(3 * index + v));
                            let hit = closest_triangle(point, tri);
                            let delta = sub(hit, point);
                            Nearest {
                                point: hit,
                                triangle: [3 * index, 3 * index + 1, 3 * index + 2],
                                distance: f64::from(crate::vector::dot(delta, delta).sqrt()),
                            }
                        })
                        .min_by(|a, b| a.distance.total_cmp(&b.distance));
                    if let Some(best) = best
                        && best.distance <= distance + tolerance
                    {
                        sample = best.point;
                        distance = best.distance;
                        face = preferred;
                    }
                }
                Ok((face, if distance <= tolerance { point } else { sample }))
            })
            .collect::<Result<Vec<_>, Error>>()?;
        let (faces, points) = hits.into_iter().unzip();
        Ok(AttributeSamples { faces, points })
    })
    .map_err(Into::into)
}
