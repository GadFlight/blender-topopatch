// SPDX-License-Identifier: CC0-1.0
//! Circle transition preparation and growing repair over retained construction and phase maps.
use crate::{
    budget::Budget,
    diffusion::Diffusion,
    errors::Error,
    region::plan::RepairPlan,
    region_context::RegionContext,
    vector::{cross, mathutils_length, mathutils_normalized, sub},
    work_queue::Expanded,
};
use pyo3::prelude::*;
use std::collections::{BTreeSet, HashMap, HashSet};
pub(crate) type Outcome = (RepairPlan, usize, f64, &'static str, Vec<usize>, f64);

#[allow(clippy::too_many_arguments)]
pub(crate) fn repair(
    ctx: &RegionContext,
    py: Python<'_>,
    flat: &Expanded,
    shaped: &Expanded,
    maps: &[(usize, Vec<i32>)],
    excluded: HashSet<usize>,
    seconds: Option<f64>,
) -> PyResult<Outcome> {
    if !crate::budget::valid_seconds(seconds)
        || flat.input.0 < 3
        || flat.input.1.len() < 3
        || flat.input.0 != shaped.input.0
        || flat.input.1.len() != shaped.input.1.len()
        || flat.input.2 != shaped.input.2
    {
        return Err(Error::Invalid("Invalid retained TopoCircle transition layouts").into());
    }
    let budget = Budget::start(seconds);
    // Concurrent searches may be waiting for Python: hold it only to build errors.
    let (origin, ring, rows, radius, pinned, failure) = py.detach(|| {
        ctx.prepare(&budget)?;
        let origin = ctx.origin.as_ref().ok_or(Error::Invalid(
            "TopoCircle transition has no composed source maps",
        ))?;
        if origin.rings.len() != 1
            || origin.created_vertices.len() != 1
            || origin.created.len() != 1
            || origin.rings[0].len() != flat.input.0
        {
            return Err(Error::Invalid(
                "TopoCircle transition phase does not match its construction",
            ));
        }
        crate::source_constraints::validate_maps(maps, origin.vertices.len(), &budget)?;
        let ring: Vec<_> = origin.rings[0]
            .iter()
            .map(|&v| origin.vertices[v] as usize)
            .collect();
        let rows: Vec<_> = ring
            .iter()
            .copied()
            .chain(origin.created_vertices[0].iter().map(|&v| v as usize))
            .collect();
        if rows.len() != flat.input.1.len()
            || rows.iter().any(|&v| v >= ctx.flags.hidden_vertices.len())
        {
            return Err(Error::Invalid(
                "TopoCircle transition has invalid construction rows",
            ));
        }
        let indices: HashMap<_, _> = rows.iter().enumerate().map(|(i, &v)| (v, i)).collect();
        let center = crate::vector::mean(shaped.input.1[..flat.input.0].iter().copied());
        let radius = shaped.input.1[..ring.len()]
            .iter()
            .map(|&p| mathutils_length(sub(p, center)))
            .sum::<f64>()
            / ring.len() as f64;
        if !radius.is_finite() || radius <= 1e-12 {
            return Err(Error::Solve(
                "The selection does not define a usable circle",
                0,
            ));
        }
        let fixed: HashSet<_> = rows.iter().copied().collect();
        let pinned: BTreeSet<_> = rows
            .iter()
            .flat_map(|&v| ctx.mesh.vertex_face_rows(v).iter().map(|&f| f as usize))
            .filter(|&f| {
                ctx.corners(f)
                    .iter()
                    .all(|&v| fixed.contains(&(v as usize)))
            })
            .collect();
        let inside: HashSet<_> = origin.created[0].iter().map(|&f| f as usize).collect();
        let normal = mathutils_normalized(cross(
            sub(flat.input.1[1], flat.input.1[0]),
            sub(flat.input.1[2], flat.input.1[1]),
        ));
        let mut scratch = crate::validation::PolygonCheck::default();
        let mut failure = None;
        for &f in &pinned {
            budget.check()?;
            let current: Vec<_> = ctx
                .corners(f)
                .iter()
                .map(|&v| ctx.point(v as usize))
                .collect();
            let is_inside = inside.contains(&f);
            let normal = if is_inside {
                normal
            } else {
                crate::validation::polygon_normal(&current)
            };
            let area = if is_inside {
                crate::validation::mathutils_area(
                    &ctx.corners(f)
                        .iter()
                        .map(|&v| flat.input.1[indices[&(v as usize)]])
                        .collect::<Vec<_>>(),
                )
            } else {
                crate::validation::mathutils_area(&current)
            };
            let proposed: Vec<_> = ctx
                .corners(f)
                .iter()
                .map(|&v| shaped.input.1[indices[&(v as usize)]])
                .collect();
            if crate::screening::suspect(normal, area, &proposed)
                && !crate::validation::canonical_polygon(
                    &proposed,
                    normal,
                    area,
                    &mut scratch,
                    &|| budget.check(),
                )?
            {
                let source = if is_inside {
                    Vec::new()
                } else {
                    ctx.source_face_corners(f)
                };
                failure = Some(((is_inside, proposed, normal, area), source));
                break;
            }
        }
        Ok((origin, ring, rows, radius, pinned, failure))
    })?;
    if let Some((failure, source)) = failure {
        let error = crate::errors::SolveError::new_err(
            "The TopoCircle transition contains an invalid fixed face",
        );
        let mut details = crate::errors::failure(py, &error)?;
        details.pinned_face(py, failure)?;
        details.vertices(py, source)?;
        return Err(error);
    }
    let (limit, context, mut plan, mut diffusion) = py.detach(|| -> PyResult<_> {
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
            .map(|i| mathutils_length(sub(shaped.input.1[i], shaped.input.1[(i + 1) % ring.len()])))
            .sum::<f64>();
        let limit = 3. * (goal / perimeter).max(1.);
        let context = ctx.eligibility(&budget)?;
        let mut plan = RepairPlan::new(&ctx.mesh);
        if !maps.is_empty() {
            let active: Vec<_> = origin
                .originals
                .iter()
                .map(|&v| u8::from(v >= 0 && !excluded.contains(&(v as usize))))
                .collect();
            let maps: Vec<_> = maps
                .iter()
                .map(|(axis, map)| {
                    let current: Vec<i32> = origin
                        .originals
                        .iter()
                        .map(|&old| {
                            if old < 0 {
                                -1
                            } else {
                                let other = map[old as usize];
                                if other < 0 {
                                    -1
                                } else {
                                    origin.vertices[other as usize]
                                }
                            }
                        })
                        .collect();
                    (*axis, current)
                })
                .collect();
            plan.phase_owned(maps, &context, active, ring.iter().copied().collect())?;
        }
        let diffusion = Diffusion::new(&ctx.mesh, radius * 1e-7)?;
        Ok((limit, context, plan, diffusion))
    })?;
    let outcome = plan.grow(
        py,
        &mut diffusion,
        &context,
        rows.into_iter()
            .zip(shaped.input.1.iter().copied())
            .collect(),
        ring,
        Vec::new(),
        pinned.into_iter().collect(),
        limit,
        "INTRINSIC",
        0,
        false,
        budget.remaining(),
    );
    match outcome {
        Ok((layers, worst, outcome, junctions)) => {
            Ok((plan, layers, worst, outcome, junctions, limit))
        }
        Err(error) => {
            if let Some(row) = plan.reflection_source() {
                crate::errors::failure(py, &error)?.reflection_source = Some(row);
            }
            Err(error)
        }
    }
}
