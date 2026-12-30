// SPDX-License-Identifier: CC0-1.0
//! Polygon corner/side targets stay owned through surface projection and exterior repair.
use crate::Position;
use crate::vector::add;
use crate::{
    Point,
    budget::Budget,
    errors::{Error, Fault},
    goal_surface::{self, Moves, Patch},
    region::plan::RepairPlan,
    region_context::{FineSurface, polygon::PolygonInput},
    vector::{cross, mathutils_dot, mathutils_length, mathutils_normalized, sub},
};
use pyo3::prelude::*;
use std::collections::{BTreeSet, HashMap, HashSet};
use topopatch_mesh::crossings;
#[pyclass(frozen)]
pub(crate) struct PolygonShape {
    source: crate::region_context::RegionContext,
    faces: std::sync::Arc<Vec<i32>>,
    positions: Vec<Position>,
    /// The surface the sides moved over, taken along with them.
    surface: Moves,
    #[pyo3(get)]
    pub missed: usize,
    #[pyo3(get)]
    pub outside: usize,
    #[pyo3(get)]
    pub started: bool,
}
#[pymethods]
impl PolygonShape {
    /// The prepared faces and positions, which a Relax publishes as coordinates.
    fn faces_view(&self) -> crate::mesh_input::IndexBuffer {
        crate::mesh_input::IndexBuffer::shared(self.faces.clone())
    }
    fn positions(&self) -> Vec<crate::py_base::PyPosition> {
        crate::py_base::to_python(&self.positions)
    }
}
impl PolygonShape {
    /// The source with the shaped positions and the outline's faces selected.
    pub(crate) fn prepared_phase(
        &self,
        vertex_mode: bool,
        edge_mode: bool,
    ) -> Result<crate::region_context::Prepared, Error> {
        let phase = self
            .source
            .prepared_owned(&self.positions, &self.faces, vertex_mode, edge_mode)?
            .moved_from(&self.source);
        let Moves {
            triangles, added, ..
        } = &self.surface;
        let fine = FineSurface::new(&phase.mesh, triangles, added);
        Ok(phase.with_fine(fine))
    }
}
fn mul(p: Point, s: f64) -> Point {
    p.map(|v| v * s as f32)
}
#[allow(clippy::too_many_arguments)]
pub(crate) fn shape(
    input: &PolygonInput,
    angles: f64,
    equal: f64,
    goal: &str,
    seconds: Option<f64>,
) -> Result<PolygonShape, Fault> {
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
    let fitted = crate::polygon_fit::fit(&plane, angles, equal, &budget)?;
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
        return Err(Error::Solve { message: "Flat requires coplanar corners. Choose Original Surface to retain their heights, or increase regularity to bring them into a plane.", reasons: 0 }.into());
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
                targets[row] = Position::new(v, point);
            } else {
                indices.insert(v, targets.len());
                targets.push(Position::new(v, point));
            }
            if i < lengths.len() {
                travelled += lengths[i];
            }
        }
    }
    let boundary: Vec<_> = targets.iter().map(|p| p.point).collect();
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
        Some(crate::surface_projector::SurfaceProjector::from_mesh(
            &source.mesh,
            source.flags.hidden.vertices.as_ref().clone(),
            source.flags.hidden.faces.as_ref().clone(),
            outline.faces.iter().copied().collect(),
            boundary.clone(),
            normal,
            1.,
            false,
            budget.remaining(),
        )?)
    } else {
        None
    };
    let (mut missed, mut outside, mut started) = (0, 0, false);
    let mut attempted = false;
    let result = (|| {
        if let Some(surface) = &surface {
            let correspondence = crate::circle_coordinates::invariants(
                source,
                &ring,
                &[],
                &mut reflection,
                &budget,
            )?;
            attempted = true;
            started = surface.distance() > 0.;
            let projection = surface.project_checked(&boundary, 1., &budget)?;
            let projected = projection.points;
            missed = projection.missed;
            outside = projection.outside;
            let rows: Vec<_> = targets.iter().map(|p| p.vertex).collect();
            let order = crate::area_fit::order_by_index(
                rows.iter().map(|&v| Position::new(v, source.point(v))),
            );
            let projected = crate::area_fit::correspond(
                &rows,
                &indices,
                &projected,
                &correspondence,
                &order,
                &budget,
            )?;
            for (target, projected) in targets.iter_mut().zip(projected) {
                target.point = projected;
            }
        }
        if angles == 0. && equal == 0. {
            for &v in &frame.rows {
                targets[indices[&v]].point = source.point(v);
            }
        }
        let mut replaced = outline.faces.clone();
        let mut patches = vec![Patch {
            rims: vec![ring.clone()],
            faces: outline.faces.iter().copied().collect(),
        }];
        let mut normals = vec![normal];
        if input.constrained {
            let images = super_images(source, &ring, &outline.faces, &input.maps, &budget)?;
            replaced.extend(images.iter().flat_map(|image| image.faces.iter().copied()));
            for image in images {
                if image.faces.iter().all(|f| !outline.faces.contains(f)) {
                    patches.push(Patch {
                        rims: vec![image.ring],
                        faces: image.faces,
                    });
                    normals.push(std::array::from_fn(|k| {
                        if image.mask & (1 << k) != 0 {
                            -normal[k]
                        } else {
                            normal[k]
                        }
                    }));
                }
            }
            crate::circle_finish::source_projection(
                source,
                input.maps.clone(),
                &mut targets,
                true,
                &budget,
            )?;
        }
        let moving: HashSet<_> = targets.iter().map(|p| p.vertex).collect();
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
            .map(|p| mathutils_length(sub(p.point, frame.center)))
            .fold(0f64, f64::max);
        let frontier = targets
            .iter()
            .map(|p| p.vertex)
            .collect::<BTreeSet<_>>()
            .into_iter()
            .collect();
        let mut repair = RepairPlan::new(&source.mesh);
        if !input.maps.is_empty() {
            repair.source_owned(input.maps.clone(), &eligibility)?;
        }
        let mut diffusion = crate::diffusion::Diffusion::new(&source.mesh, scale * 1e-7)?;
        let growth = repair.grow(
            &mut diffusion,
            &eligibility,
            targets,
            frontier,
            fixed,
            replaced.iter().copied().collect(),
            3.,
            "EXTERIOR",
            0,
            false,
            budget.remaining(),
        )?;
        if growth.outcome != crate::region::plan::Outcome::Complete {
            let mut error = Fault::solve("Retained Polygon exterior repair did not complete");
            crate::py_errors::IncompleteRepair {
                growth,
                limit: 3.,
                owner: repair,
            }
            .attach(error.details());
            return Err(error);
        }
        let mut positions = repair.trial_positions()?;
        crossings::refuse(source, &positions, &replaced, &budget)?;
        // The patch's surface follows its new sides.
        let mut targets: HashMap<usize, Point> = patches
            .iter()
            .flat_map(|patch| patch.rims.iter().flatten())
            .map(|&v| (v, source.point(v)))
            .collect();
        for p in &positions {
            targets.entry(p.vertex).and_modify(|point| *point = p.point);
        }
        let maps = if input.constrained {
            input.maps.clone()
        } else {
            Default::default()
        };
        let surface = goal_surface::carry(source, &patches, &normals, &targets, maps, &budget)?;
        let inner: HashSet<_> = surface.moved.iter().map(|p| p.vertex).collect();
        positions.retain(|p| !inner.contains(&p.vertex));
        positions.extend(surface.moved.iter().copied());
        Ok(PolygonShape {
            source: source.shared(),
            faces: std::sync::Arc::new(outline.faces.iter().map(|&f| f as i32).collect()),
            positions,
            surface,
            missed,
            outside,
            started,
        })
    })();
    result.map_err(|mut error: Fault| {
        if attempted {
            let details = error.details();
            details.projection_status = Some(crate::errors::ProjectionMisses { missed, outside });
            details.projection_started = started;
        }
        if let Some(vertex) = reflection.failed {
            error.details().source_reflection_vertex = Some(vertex);
        }
        error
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
        vec![crate::region_context::route::Region {
            ring: ring.to_vec(),
            faces: faces.iter().copied().collect(),
        }],
        maps,
        budget,
    )
}
