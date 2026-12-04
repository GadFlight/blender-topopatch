//! Coordinate Circle keeps interior distribution, projection, exact area and repair together.
use crate::{
    Point,
    budget::Budget,
    circle_patch::CirclePatch,
    diffusion::Diffusion,
    errors::{Error, SolveError},
    region::plan::RepairPlan,
    region_context::RegionContext,
    source_reflection::SourceReflection,
    vector::{cross, mathutils_dot, mathutils_length, sub},
};
use pyo3::prelude::*;
use std::collections::{BTreeSet, HashMap, HashSet};

#[pyclass(frozen)]
pub(crate) struct CircleCoordinates {
    source: RegionContext,
    faces: std::sync::Arc<Vec<i32>>,
    target_area: f64,
    prepared_mesh: std::sync::OnceLock<crate::mesh_input::MeshInput>,
    positions: Vec<(usize, Point)>,
    #[pyo3(get)]
    layers: usize,
    #[pyo3(get)]
    worst: f64,
    #[pyo3(get)]
    missed: usize,
    #[pyo3(get)]
    outside: usize,
    #[pyo3(get)]
    started: bool,
}
#[pymethods]
impl CircleCoordinates {
    fn faces_view(&self) -> crate::mesh_input::IndexBuffer {
        crate::mesh_input::IndexBuffer::shared(self.faces.clone())
    }
    fn area(&self, py: Python<'_>, seconds: Option<f64>) -> PyResult<f64> {
        if !crate::budget::valid_seconds(seconds) {
            return Err(Error::Invalid("Invalid Circle preparation budget").into());
        }
        py.detach(|| self.measure_area(&Budget::start(seconds)))
            .map_err(Into::into)
    }
    fn verify_area(&self, py: Python<'_>, seconds: Option<f64>) -> PyResult<()> {
        let area = self.area(py, seconds)?;
        if !area.is_finite() || (area / self.target_area - 1.).abs() > 0.000005 {
            return Err(crate::errors::SolveError::new_err(
                "The prepared circle does not preserve the requested area.",
            ));
        }
        Ok(())
    }
    fn prepared(
        &self,
        py: Python<'_>,
        source: &RegionContext,
        faces: pyo3::buffer::PyBuffer<i32>,
        vertex_mode: bool,
        edge_mode: bool,
    ) -> PyResult<crate::region_context::Prepared> {
        if !std::sync::Arc::ptr_eq(&self.source.mesh.positions, &source.mesh.positions)
            || !std::sync::Arc::ptr_eq(&self.source.mesh.topology, &source.mesh.topology)
            || !std::sync::Arc::ptr_eq(&self.source.flags, &source.flags)
        {
            return Err(
                Error::Invalid("Circle preparation belongs to another source phase").into(),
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
        let context = self.source.with_mesh(self.preparation_mesh()?)?;
        py.detach(|| {
            context.prepared_owned(
                &[],
                supplied.as_deref().unwrap_or(&self.faces),
                vertex_mode,
                edge_mode,
            )
        })
        .map_err(Into::into)
    }
    fn positions(&self) -> Vec<(usize, Point)> {
        self.positions.clone()
    }
}
impl CircleCoordinates {
    fn measure_area(&self, budget: &Budget) -> Result<f64, Error> {
        budget.check()?;
        let moved: HashMap<_, _> = self.positions.iter().copied().collect();
        let mut area = 0.;
        for &face in self.faces.iter() {
            budget.check()?;
            area += f64::from(crate::mesh_input::displayed_area_by(
                self.source.corners(face as usize),
                |row| {
                    moved
                        .get(&row)
                        .copied()
                        .unwrap_or_else(|| self.source.point(row))
                },
            ));
        }
        Ok(area)
    }

    fn preparation_mesh(&self) -> Result<&crate::mesh_input::MeshInput, Error> {
        if self.prepared_mesh.get().is_none() {
            let _ = self
                .prepared_mesh
                .set(self.source.mesh.updated(&self.positions)?);
        }
        Ok(self.prepared_mesh.get().expect("prepared coordinates"))
    }
}

pub(crate) fn invariants(
    ctx: &RegionContext,
    ring: &[usize],
    faces: &[usize],
    reflection: &mut SourceReflection,
    budget: &Budget,
) -> Result<crate::area_fit::Correspondence, Error> {
    let mut vertices: BTreeSet<_> = ring.iter().copied().collect();
    for &f in faces {
        vertices.extend(ctx.corners(f).iter().map(|&v| v as usize));
    }
    let images: HashMap<_, HashMap<_, _>> = vertices
        .iter()
        .map(|&v| {
            Ok((
                v,
                reflection
                    .orbit(v, budget)?
                    .into_iter()
                    .map(|(v, m)| (m, v))
                    .collect(),
            ))
        })
        .collect::<Result<_, Error>>()?;
    let members: BTreeSet<_> = ring.iter().copied().collect();
    let keys: HashSet<BTreeSet<_>> = faces
        .iter()
        .map(|&f| ctx.corners(f).iter().map(|&v| v as usize).collect())
        .collect();
    let mut masks: Vec<_> = images[&ring[0]]
        .keys()
        .copied()
        .filter(|&m| m != 0)
        .collect();
    masks.sort_unstable();
    Ok(masks
        .into_iter()
        .filter(|mask| {
            ring.iter()
                .map(|v| images[v][mask])
                .collect::<BTreeSet<_>>()
                == members
                && keys
                    .iter()
                    .all(|key| keys.contains(&key.iter().map(|v| images[v][mask]).collect()))
        })
        .map(|mask| {
            (
                mask,
                vertices.iter().map(|&v| (v, images[&v][&mask])).collect(),
            )
        })
        .collect())
}

pub(crate) fn constrain(
    ctx: &RegionContext,
    py: Python<'_>,
    maps: impl Into<crate::source_constraints::Maps>,
    positions: &mut Vec<(usize, Point)>,
    budget: &Budget,
) -> PyResult<()> {
    crate::circle_finish::source_projection(ctx, py, maps, positions, true, budget)?;
    let lookup: HashMap<_, _> = positions.iter().copied().collect();
    let faces: BTreeSet<_> = positions
        .iter()
        .flat_map(|&(v, _)| ctx.mesh.vertex_face_rows(v).iter().map(|&f| f as usize))
        .collect();
    let mut scratch = crate::validation::PolygonCheck::default();
    for f in faces {
        let source: Vec<_> = ctx
            .corners(f)
            .iter()
            .map(|&v| ctx.point(v as usize))
            .collect();
        let polygon: Vec<_> = ctx
            .corners(f)
            .iter()
            .map(|&v| {
                lookup
                    .get(&(v as usize))
                    .copied()
                    .unwrap_or_else(|| ctx.point(v as usize))
            })
            .collect();
        let normal = crate::validation::polygon_normal(&source);
        let area = crate::validation::mathutils_area(&source);
        if !crate::validation::canonical_polygon(&polygon, normal, area, &mut scratch, &|| {
            budget.check()
        })? {
            let error =
                SolveError::new_err("The complete symmetric deformation failed a face check");
            crate::errors::failure(py, &error)?.constraint_face(py, (polygon, normal, area))?;
            return Err(error);
        }
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn plan(
    ctx: &RegionContext,
    py: Python<'_>,
    patch: &CirclePatch,
    goal: &str,
    smooth: bool,
    maps: &Bound<'_, PyAny>,
    constrained: bool,
    center: Point,
    target: f64,
    relax: bool,
    surrounding_layers: usize,
    tangent: bool,
    seconds: Option<f64>,
) -> PyResult<CircleCoordinates> {
    if !crate::budget::valid_seconds(seconds)
        || patch
            .ring
            .iter()
            .any(|&v| v >= ctx.flags.hidden_vertices.len())
        || patch
            .faces
            .iter()
            .any(|&f| f >= ctx.flags.hidden_faces.len())
    {
        return Err(Error::Invalid("Invalid coordinate Circle options").into());
    }
    let budget = Budget::start(seconds);
    ctx.prepare(&budget)?;
    let guide = crate::circle_goal::prepare(
        ctx,
        py,
        &patch.targets,
        &patch.faces,
        patch.seed,
        goal,
        &budget,
    )?;
    let surface = guide.surface.as_ref();
    let dome = guide.dome.as_ref();
    let maps = crate::source_constraints::read_maps(
        py,
        maps,
        &ctx.mesh.topology,
        ctx.flags.hidden_vertices.len(),
        &budget,
    )?;
    let context = ctx.eligibility(&budget)?;
    let correspond = if maps.is_empty() {
        Vec::new()
    } else {
        let mut reflection = SourceReflection::new(
            maps.clone(),
            context.hidden.clone(),
            context.open_rim.clone(),
            crate::reflection::MIRROR_DISTANCE,
            ctx.flags.hidden_vertices.len(),
        )?;
        match py.detach(|| invariants(ctx, &patch.ring, &patch.faces, &mut reflection, &budget)) {
            Ok(maps) => maps,
            Err(error) => {
                let error = PyErr::from(error);
                if let Some(v) = reflection.failed {
                    crate::errors::failure(py, &error)?.source_reflection_vertex = Some(v);
                }
                return Err(error);
            }
        }
    };
    let ring = &patch.ring;
    let mut flat: Vec<_> = ring
        .iter()
        .copied()
        .zip(patch.targets.iter().copied())
        .collect();
    let mut normal = guide.normal;
    let face = patch
        .faces
        .iter()
        .copied()
        .find(|&f| {
            let corners = ctx.corners(f);
            (0..corners.len()).any(|i| {
                crate::vector::edge(
                    corners[i] as usize,
                    corners[(i + 1) % corners.len()] as usize,
                ) == crate::vector::edge(ring[0], ring[1])
            })
        })
        .ok_or(Error::Invalid("Circle border edge has no selected face"))?;
    let corners = ctx.corners(face);
    let first = corners.iter().position(|&v| v as usize == ring[0]).unwrap();
    if corners[(first + 1) % corners.len()] as usize != ring[1] {
        normal = normal.map(|x| -x);
    }
    let vertices: BTreeSet<_> = patch
        .faces
        .iter()
        .flat_map(|&f| ctx.corners(f).iter().map(|&v| v as usize))
        .collect();
    if smooth {
        let scale = patch
            .targets
            .iter()
            .map(|&p| mathutils_length(sub(p, patch.targets[0])))
            .fold(0., f64::max);
        let mut diffusion = Diffusion::new(&ctx.mesh, (scale * 1e-6).max(1e-12))?;
        let fixed: HashSet<_> = ring.iter().copied().collect();
        let moving: Vec<_> = vertices
            .iter()
            .copied()
            .filter(|v| !fixed.contains(v))
            .collect();
        let solved = diffusion.distribute(py, moving.clone(), flat.clone(), budget.remaining())?;
        flat.extend(moving.into_iter().zip(solved));
    } else {
        flat = crate::inner::targets(
            &ctx.mesh,
            py,
            crate::inner::Flags {
                vertices: &ctx.flags.hidden_vertices,
                edges: &ctx.flags.hidden_edges,
                faces: &ctx.flags.hidden_faces,
            },
            patch.faces.clone(),
            ring.clone(),
            flat,
            true,
            budget.remaining(),
            None,
        )?
        .0;
    }
    let rows: Vec<_> = flat.iter().map(|&(v, _)| v).collect();
    let indices: HashMap<_, _> = rows.iter().enumerate().map(|(i, &v)| (v, i)).collect();
    let order: HashMap<_, _> = vertices
        .iter()
        .map(|&v| (v, (ctx.point(v), v as i64)))
        .collect();
    let points: Vec<_> = flat.iter().map(|&(_, p)| p).collect();
    let points = py.detach(|| {
        crate::area_fit::correspond(&rows, &indices, &points, &correspond, &order, &budget)
    })?;
    let area_rows: Vec<_> = vertices.into_iter().collect();
    let area_indices: HashMap<_, _> = area_rows.iter().enumerate().map(|(i, &v)| (v, i)).collect();
    let mut offsets = vec![0];
    let mut corners = Vec::new();
    for &f in &patch.faces {
        corners.extend(
            ctx.corners(f)
                .iter()
                .map(|&v| area_indices[&(v as usize)] as i32),
        );
        offsets.push(corners.len() as i32);
    }
    let area = crate::area::PolygonArea::from_rows(area_rows.len(), offsets, corners)
        .map_err(Error::Invalid)?;
    let source = area_rows.iter().flat_map(|&v| ctx.point(v)).collect();
    let targets = rows
        .iter()
        .zip(&points)
        .map(|(&v, &p)| (area_indices[&v], p))
        .collect();
    let local_maps = correspond
        .iter()
        .map(|(m, mapping)| {
            (
                *m,
                mapping
                    .iter()
                    .map(|(a, b)| (area_indices[a], area_indices[b]))
                    .collect(),
            )
        })
        .collect();
    let mut status = None;
    let fitted = py.detach(|| {
        if let Some(surface) = surface {
            crate::area_fit::projected(
                &area,
                source,
                targets,
                center,
                normal,
                target,
                surface,
                1.,
                local_maps,
                area_rows
                    .iter()
                    .enumerate()
                    .map(|(i, &v)| (i, ctx.point(v), v as i64))
                    .collect(),
                budget.remaining(),
                &mut status,
            )
        } else {
            let shaped = if let Some(dome) = dome {
                let projected = dome.projected(&points, 1., &budget)?;
                crate::area_fit::correspond(
                    &rows,
                    &indices,
                    &projected,
                    &correspond,
                    &order,
                    &budget,
                )?
            } else {
                points
            };
            crate::area_fit::fit(
                &area,
                source,
                rows.iter()
                    .zip(shaped)
                    .map(|(&v, p)| (area_indices[&v], p))
                    .collect(),
                center,
                normal,
                target,
                budget.remaining(),
            )
        }
    });
    let mut positions: Vec<_> = match fitted {
        Ok(fitted) => fitted.into_iter().map(|(v, p)| (area_rows[v], p)).collect(),
        Err(error) => {
            let error = PyErr::from(error);
            if let Some(status) = status {
                crate::errors::failure(py, &error)?.projection_status = Some(status);
            }
            crate::errors::failure(py, &error)?.projection_started = guide.started();
            return Err(error);
        }
    };
    let (missed, outside) = status.unwrap_or((0, 0));
    let mut projection = crate::circle_relax::ProjectionStatus {
        missed,
        outside,
        started: guide.started(),
    };
    let result: PyResult<CircleCoordinates> = (|| {
        if constrained {
            crate::circle_finish::source_projection(
                ctx,
                py,
                maps.clone(),
                &mut positions,
                true,
                &budget,
            )?;
        }
        let lookup: HashMap<_, _> = positions.iter().copied().collect();
        let fixed: HashSet<_> = lookup.keys().copied().collect();
        let pinned: BTreeSet<_> = fixed
            .iter()
            .flat_map(|&v| ctx.mesh.vertex_face_rows(v).iter().map(|&f| f as usize))
            .filter(|&f| {
                ctx.corners(f)
                    .iter()
                    .all(|&v| fixed.contains(&(v as usize)))
            })
            .collect();
        let inside: HashSet<_> = patch.faces.iter().copied().collect();
        let mut scratch = crate::validation::PolygonCheck::default();
        for &f in &pinned {
            let source: Vec<_> = ctx
                .corners(f)
                .iter()
                .map(|&v| ctx.point(v as usize))
                .collect();
            let direction = if inside.contains(&f) {
                normal
            } else {
                crate::validation::polygon_normal(&source)
            };
            let reference = crate::validation::mathutils_area(&source);
            let polygon: Vec<_> = ctx
                .corners(f)
                .iter()
                .map(|&v| lookup[&(v as usize)])
                .collect();
            if !crate::validation::canonical_polygon(
                &polygon,
                direction,
                reference,
                &mut scratch,
                &|| budget.check(),
            )? {
                let error =
                    SolveError::new_err("The Circle transition contains an invalid fixed face");
                crate::errors::failure(py, &error)?
                    .pinned_face(py, (inside.contains(&f), polygon, direction, reference))?;
                return Err(error);
            }
        }
        let mean = crate::vector::mean(ring.iter().map(|v| lookup[v]));
        let radius = ring
            .iter()
            .map(|v| mathutils_length(sub(lookup[v], mean)))
            .sum::<f64>()
            / ring.len() as f64;
        if !radius.is_finite() || radius <= 1e-12 {
            return Err(Error::Solve("The selection does not define a usable circle", 0).into());
        }
        let perimeter = (0..ring.len())
            .map(|i| {
                mathutils_length(sub(
                    ctx.point(ring[i]),
                    ctx.point(ring[(i + 1) % ring.len()]),
                ))
            })
            .sum::<f64>();
        if perimeter <= 1e-12 {
            return Err(Error::Solve("The boundary has no measurable perimeter", 0).into());
        }
        let goal = (0..ring.len())
            .map(|i| mathutils_length(sub(lookup[&ring[i]], lookup[&ring[(i + 1) % ring.len()]])))
            .sum::<f64>();
        let limit = 3. * (goal / perimeter).max(1.);
        let mut repair = RepairPlan::new(&ctx.mesh);
        if !maps.is_empty() {
            repair.source_owned(maps.clone(), &context)?;
        }
        let mut diffusion = Diffusion::new(&ctx.mesh, radius * 1e-7)?;
        let (layers, worst, outcome, junctions) = repair.grow(
            py,
            &mut diffusion,
            &context,
            positions,
            ring.clone(),
            Vec::new(),
            pinned.into_iter().collect(),
            limit,
            if constrained { "INTRINSIC" } else { "NONE" },
            0,
            false,
            budget.remaining(),
        )?;
        if outcome != "complete" {
            let error = SolveError::new_err("Retained Circle transition did not complete");
            crate::errors::failure(py, &error)?.repair(
                py,
                (layers, worst, outcome, junctions, limit),
                repair,
            )?;
            return Err(error);
        }
        let mut positions = repair.geometry()?;
        let lookup: HashMap<_, _> = positions.iter().copied().collect();
        for &f in &patch.faces {
            let polygon: Vec<_> = ctx
                .corners(f)
                .iter()
                .map(|&v| {
                    lookup
                        .get(&(v as usize))
                        .copied()
                        .unwrap_or_else(|| ctx.point(v as usize))
                })
                .collect();
            let normal = crate::validation::polygon_normal(&polygon);
            if !crate::validation::canonical_polygon(
                &polygon,
                normal,
                crate::validation::mathutils_area(
                    &ctx.corners(f)
                        .iter()
                        .map(|&v| ctx.point(v as usize))
                        .collect::<Vec<_>>(),
                ),
                &mut scratch,
                &|| budget.check(),
            )? || crate::tessellation::polygon_checked(&polygon, &|| budget.check())?
                .iter()
                .any(|&[a, b, c]| {
                    mathutils_dot(
                        cross(sub(polygon[b], polygon[a]), sub(polygon[c], polygon[a])),
                        normal,
                    ) <= 0.
                })
            {
                return Err(Error::Solve("The attempted surface made part of a face turn backward relative to the rest of that face, or gave it zero area.", 0).into());
            }
        }
        if constrained {
            constrain(ctx, py, maps.clone(), &mut positions, &budget)?;
        }
        if relax {
            let masks: Vec<_> = correspond.iter().map(|(m, _)| *m).collect();
            let moved = crate::circle_source_relax::run(
                ctx,
                py,
                ring,
                &patch.faces,
                &positions,
                &masks,
                &budget,
                &mut projection,
            )?;
            if !maps.is_empty() {
                let members: HashSet<_> = patch
                    .faces
                    .iter()
                    .flat_map(|&f| ctx.corners(f).iter().map(|&v| v as usize))
                    .collect();
                let boundary: HashSet<_> = ring.iter().copied().collect();
                let mut reflection = SourceReflection::new(
                    maps.clone(),
                    context.hidden.clone(),
                    context.open_rim.clone(),
                    crate::reflection::MIRROR_DISTANCE,
                    ctx.flags.hidden_vertices.len(),
                )?;
                let mut copies = Vec::new();
                for &(v, p) in &moved {
                    if boundary.contains(&v) {
                        continue;
                    }
                    for (other, mask) in reflection.orbit(v, &budget)? {
                        if !members.contains(&other) {
                            copies.push((
                                other,
                                std::array::from_fn(|a| {
                                    p[a] * if mask & (1 << a) != 0 { -1. } else { 1. }
                                }),
                            ));
                        }
                    }
                }
                crate::circle_finish::merge(&mut positions, copies);
            }
            crate::circle_finish::merge(&mut positions, moved);
            if constrained {
                constrain(ctx, py, maps.clone(), &mut positions, &budget)?;
            }
        }
        if surrounding_layers > 0 {
            let current = ctx.with_mesh(&ctx.mesh.updated(&positions)?)?;
            let repair = current.eligibility(&budget)?;
            let (mut owner, rim, _, nearby, preserved) = crate::region_context::report(
                py,
                crate::local_relaxation::border::capture(
                    &current,
                    &repair,
                    patch.faces.clone(),
                    surrounding_layers + layers,
                    false,
                    maps.clone(),
                    None,
                    None,
                    &budget,
                ),
            )?;
            if constrained {
                owner.set_source_reference(py, &ctx.mesh, positions.clone(), budget.remaining())?;
            }
            let tolerance = owner.source_tolerance(py, rim, budget.remaining())?;
            let (moved, failure) = owner.run_source(
                py,
                tolerance,
                tangent,
                nearby,
                preserved.into_iter().collect(),
                budget.remaining(),
            )?;
            if let Some(failure) = failure {
                return Err(crate::circle_finish::projection(py, failure));
            }
            crate::circle_finish::merge(&mut positions, moved);
            if constrained {
                constrain(ctx, py, maps, &mut positions, &budget)?;
            }
        }
        Ok(CircleCoordinates {
            source: ctx.shared(),
            faces: std::sync::Arc::new(patch.faces.iter().map(|&f| f as i32).collect()),
            target_area: target,
            prepared_mesh: std::sync::OnceLock::new(),
            positions,
            layers,
            worst,
            missed: projection.missed,
            outside: projection.outside,
            started: projection.started,
        })
    })();
    match result {
        Ok(result) => Ok(result),
        Err(error) => {
            let mut details = crate::errors::failure(py, &error)?;
            details.projection_status = Some((projection.missed, projection.outside));
            details.projection_started = projection.started;
            Err(error)
        }
    }
}
