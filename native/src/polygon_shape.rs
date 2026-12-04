//! Polygon corner/side targets stay owned through surface projection and exterior repair.
use crate::vector::add;
use crate::{
    Point,
    budget::Budget,
    errors::{Error, SolveError},
    region::plan::RepairPlan,
    region_context::{polygon::PolygonInput, report},
    vector::{cross, mathutils_dot, mathutils_length, mathutils_normalized, sub},
};
use pyo3::prelude::*;
use std::collections::{BTreeSet, HashMap, HashSet};
#[pyclass(frozen)]
pub(crate) struct PolygonShape {
    source: crate::region_context::RegionContext,
    faces: std::sync::Arc<Vec<i32>>,
    positions: Vec<(usize, Point)>,
    surface: Option<crate::surface_projector::SurfaceProjector>,
    #[pyo3(get)]
    pub normal: Point,
    #[pyo3(get)]
    pub missed: usize,
    #[pyo3(get)]
    pub outside: usize,
    #[pyo3(get)]
    pub started: bool,
    boundary: Vec<Point>,
}
#[pymethods]
impl PolygonShape {
    fn prepared(
        &self,
        py: Python<'_>,
        source: &crate::region_context::RegionContext,
        faces: pyo3::buffer::PyBuffer<i32>,
        vertex_mode: bool,
        edge_mode: bool,
    ) -> PyResult<crate::region_context::Prepared> {
        if !std::sync::Arc::ptr_eq(&self.source.mesh.positions, &source.mesh.positions)
            || !std::sync::Arc::ptr_eq(&self.source.mesh.topology, &source.mesh.topology)
            || !std::sync::Arc::ptr_eq(&self.source.flags, &source.flags)
        {
            return Err(
                Error::Invalid("Polygon preparation belongs to another source phase").into(),
            );
        }
        let supplied = if faces.is_c_contiguous()
            && faces.shape() == [self.faces.len()]
            && faces.buf_ptr().cast_const().cast::<i32>() == self.faces.as_ptr()
        {
            None
        } else {
            Some(crate::mesh_input::read(py, faces, 1)?)
        };
        py.detach(|| {
            self.source.prepared_owned(
                &self.positions,
                supplied.as_deref().unwrap_or(&self.faces),
                vertex_mode,
                edge_mode,
            )
        })
        .map_err(Into::into)
    }
    fn faces_view(&self) -> crate::mesh_input::IndexBuffer {
        crate::mesh_input::IndexBuffer::shared(self.faces.clone())
    }
    fn positions(&self) -> Vec<(usize, Point)> {
        self.positions.clone()
    }
    fn surface(&self) -> Option<crate::surface_projector::SurfaceProjector> {
        self.surface.clone()
    }
    fn boundary(&self) -> Vec<Point> {
        self.boundary.clone()
    }
}
fn mul(p: Point, s: f64) -> Point {
    p.map(|v| v * s as f32)
}
#[allow(clippy::too_many_arguments)]
pub(crate) fn shape(
    input: &PolygonInput,
    py: Python<'_>,
    angles: f64,
    equal: f64,
    goal: &str,
    seconds: Option<f64>,
) -> PyResult<PolygonShape> {
    if !crate::budget::valid_seconds(seconds) {
        return Err(Error::Invalid("Invalid Polygon shape options").into());
    }
    let budget = Budget::start(seconds);
    let source = &input.source;
    let frame = &input.frame;
    let outline = &input.outline;
    let normal = mathutils_normalized(cross(frame.u, frame.v));
    let plane: Vec<_> = frame
        .rows
        .iter()
        .map(|&v| {
            let p = sub(source.point(v), frame.center);
            [
                mathutils_dot(p, frame.u) as f32,
                mathutils_dot(p, frame.v) as f32,
                0.,
            ]
        })
        .collect();
    let fitted = report(
        py,
        py.detach(|| crate::polygon_fit::fit(&plane, angles, equal, &budget)),
    )?;
    let corners: HashMap<_, _> = frame
        .rows
        .iter()
        .copied()
        .zip(fitted)
        .map(|(v, q)| {
            let p = if angles == 0. && equal == 0. {
                source.point(v)
            } else {
                add(
                    add(
                        add(frame.center, mul(frame.u, f64::from(q[0]))),
                        mul(frame.v, f64::from(q[1])),
                    ),
                    mul(
                        mul(
                            normal,
                            mathutils_dot(sub(source.point(v), frame.center), normal),
                        ),
                        1. - angles.max(equal),
                    ),
                )
            };
            (v, p)
        })
        .collect();
    let scale = frame
        .rows
        .iter()
        .map(|&v| mathutils_length(sub(source.point(v), frame.center)))
        .fold(0f64, f64::max);
    if goal == "FLAT"
        && corners
            .values()
            .map(|&p| mathutils_dot(sub(p, frame.center), normal).abs())
            .fold(0f64, f64::max)
            > scale * 1e-5
    {
        return Err(Error::Solve("Flat requires coplanar corners. Choose Original Surface to retain their heights, or increase regularity to bring them into a plane.", 0).into());
    }
    let mut targets = Vec::new();
    let mut indices = HashMap::new();
    for side in &outline.sides {
        budget.check()?;
        let lengths: Vec<_> = side
            .windows(2)
            .map(|pair| mathutils_length(sub(source.point(pair[1]), source.point(pair[0]))))
            .collect();
        let total = crate::vector::python_sum(lengths.iter().copied());
        let mut travelled = 0.;
        for (i, &v) in side.iter().enumerate() {
            let point = add(
                corners[&side[0]],
                mul(
                    sub(corners[side.last().unwrap()], corners[&side[0]]),
                    travelled / total,
                ),
            );
            if let Some(&row) = indices.get(&v) {
                targets[row] = (v, point);
            } else {
                indices.insert(v, targets.len());
                targets.push((v, point));
            }
            if i < lengths.len() {
                travelled += lengths[i];
            }
        }
    }
    let boundary: Vec<_> = targets.iter().map(|&(_, p)| p).collect();
    let ring: Vec<_> = outline
        .sides
        .iter()
        .flat_map(|side| side[..side.len() - 1].iter().copied())
        .collect();
    let eligibility = source.eligibility(&budget)?;
    let mut reflection = crate::source_reflection::SourceReflection::from_validated(
        input.maps.clone(),
        eligibility.hidden.clone(),
        eligibility.open_rim.clone(),
        crate::reflection::MIRROR_DISTANCE,
    );
    let surface = if goal == "ORIGINAL" {
        Some(py.detach(|| {
            crate::surface_projector::SurfaceProjector::from_mesh(
                &source.mesh,
                source.flags.hidden_vertices.as_ref().clone(),
                source.flags.hidden_faces.as_ref().clone(),
                outline.faces.iter().copied().collect(),
                boundary.clone(),
                normal,
                1.,
                false,
                budget.remaining(),
            )
        })?)
    } else {
        None
    };
    let (mut missed, mut outside, mut started) = (0, 0, false);
    let mut attempted = false;
    let result = (|| {
        if let Some(surface) = &surface {
            let correspondence = py.detach(|| {
                crate::circle_coordinates::invariants(source, &ring, &[], &mut reflection, &budget)
            })?;
            attempted = true;
            started = surface.distance() > 0.;
            let (projected, m, o) =
                py.detach(|| surface.project_checked(&boundary, 1., &budget))?;
            missed = m;
            outside = o;
            let rows: Vec<_> = targets.iter().map(|&(v, _)| v).collect();
            let order = rows
                .iter()
                .map(|&v| (v, (source.point(v), v as i64)))
                .collect();
            let projected = py.detach(|| {
                crate::area_fit::correspond(
                    &rows,
                    &indices,
                    &projected,
                    &correspondence,
                    &order,
                    &budget,
                )
            })?;
            for ((_, point), projected) in targets.iter_mut().zip(projected) {
                *point = projected;
            }
        }
        if angles == 0. && equal == 0. {
            for &v in &frame.rows {
                targets[indices[&v]].1 = source.point(v);
            }
        }
        let mut replaced = outline.faces.clone();
        if input.constrained {
            let images = report(
                py,
                py.detach(|| super_images(source, &ring, &outline.faces, &input.maps, &budget)),
            )?;
            replaced.extend(images.into_iter().flat_map(|(_, faces, _, _)| faces));
            crate::circle_finish::source_projection(
                source,
                py,
                input.maps.clone(),
                &mut targets,
                true,
                &budget,
            )?;
        }
        let moving: HashSet<_> = targets.iter().map(|p| p.0).collect();
        let fixed: Vec<_> = replaced
            .iter()
            .flat_map(|&f| source.corners(f))
            .map(|&v| v as usize)
            .filter(|v| !moving.contains(v))
            .collect::<BTreeSet<_>>()
            .into_iter()
            .collect();
        let scale = targets
            .iter()
            .map(|&(_, p)| mathutils_length(sub(p, frame.center)))
            .fold(0f64, f64::max);
        let frontier = targets
            .iter()
            .map(|&(v, _)| v)
            .collect::<BTreeSet<_>>()
            .into_iter()
            .collect();
        let mut repair = RepairPlan::new(&source.mesh);
        if !input.maps.is_empty() {
            repair.source_owned(input.maps.clone(), &eligibility)?;
        }
        let mut diffusion = crate::diffusion::Diffusion::new(&source.mesh, scale * 1e-7)?;
        let (layers, worst, outcome, junctions) = repair.grow(
            py,
            &mut diffusion,
            &eligibility,
            targets,
            frontier,
            fixed,
            replaced.into_iter().collect(),
            3.,
            "EXTERIOR",
            0,
            false,
            budget.remaining(),
        )?;
        if outcome != "complete" {
            let error = SolveError::new_err("Retained Polygon exterior repair did not complete");
            crate::errors::failure(py, &error)?.repair(
                py,
                (layers, worst, outcome, junctions, 3.),
                repair,
            )?;
            return Err(error);
        }
        Ok(PolygonShape {
            source: source.shared(),
            faces: std::sync::Arc::new(outline.faces.iter().map(|&f| f as i32).collect()),
            positions: repair.geometry()?,
            surface,
            normal,
            missed,
            outside,
            started,
            boundary,
        })
    })();
    result.inspect_err(|error: &PyErr| {
        if attempted {
            crate::errors::failure(py, error)
                .expect("exception attributes")
                .projection_status = Some((missed, outside));
            crate::errors::failure(py, error)
                .expect("exception attributes")
                .projection_started = started;
        }
        if let Some(vertex) = reflection.failed {
            crate::errors::failure(py, error)
                .expect("exception attributes")
                .source_reflection_vertex = Some(vertex);
        }
    })
}
fn super_images(
    source: &crate::region_context::RegionContext,
    ring: &[usize],
    faces: &BTreeSet<usize>,
    maps: &crate::source_constraints::Maps,
    budget: &Budget,
) -> Result<Vec<crate::region_context::images::Image>, crate::region_context::Problem> {
    crate::region_context::images::replacement(
        source,
        vec![(ring.to_vec(), faces.iter().copied().collect())],
        maps,
        budget,
    )
}
