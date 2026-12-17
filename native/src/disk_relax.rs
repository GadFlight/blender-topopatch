// SPDX-License-Identifier: CC0-1.0
//! Existing-connectivity relaxation consumes the disk's retained source and goal.
use super::DiskInput;
use crate::{Point, budget::Budget, errors::Error, work_queue::Expanded};
use pyo3::prelude::*;
use std::collections::{HashMap, HashSet};

pub(crate) struct Relaxed {
    pub(crate) coordinates: Vec<(usize, Point)>,
    pub(crate) missed: usize,
    pub(crate) outside: usize,
    pub(crate) started: bool,
}

#[allow(clippy::too_many_arguments)]
pub(super) fn smooth(
    py: Python<'_>,
    boundary: usize,
    rows: Vec<usize>,
    points: Vec<Point>,
    polygons: Vec<Vec<usize>>,
    fixed: &[usize],
    masks: &[u8],
    started: bool,
    budget: &Budget,
) -> PyResult<Relaxed> {
    let raw = Expanded::mapped(boundary, points, polygons);
    let relaxed = py.detach(|| {
        crate::physical_relax::run(
            &raw,
            masks,
            crate::reflection::MIRROR_DISTANCE,
            fixed,
            budget,
        )
    })?;
    let relaxed = match relaxed {
        Ok(layout) => layout,
        Err(reason @ crate::physical_relax::Refusal::InvalidFace(index)) => {
            let corners = raw.input.2[index].iter().map(|&i| rows[i]);
            return crate::region_context::report(
                py,
                Err(crate::region_context::Problem::vertices(
                    reason.message(),
                    corners,
                )),
            );
        }
        Err(reason @ crate::physical_relax::Refusal::Intersection(pair)) => {
            let corners: std::collections::BTreeSet<_> = pair
                .into_iter()
                .flat_map(|f| raw.input.2[f].iter().map(|&i| rows[i]))
                .collect();
            let error = PyErr::from(reason.error());
            crate::errors::failure(py, &error)?.vertices(py, corners.into_iter().collect())?;
            return Err(error);
        }
        Err(reason) => return Err(reason.error().into()),
    };
    Ok(Relaxed {
        coordinates: rows
            .into_iter()
            .zip(relaxed.input.1.iter().copied())
            .collect(),
        missed: 0,
        outside: 0,
        started,
    })
}
pub(crate) fn run(
    input: &DiskInput,
    py: Python<'_>,
    surface: Option<&crate::surface_projector::SurfaceProjector>,
    dome: Option<&crate::dome::DomeProjector>,
    masks: &[u8],
    protected: Option<HashSet<usize>>,
    budget: &Budget,
) -> PyResult<Relaxed> {
    if surface.is_some() && dome.is_some()
        || protected.as_ref().is_some_and(|rows| {
            rows.iter()
                .any(|v| !input.vertices.contains(v) && !input.ring.contains(v))
        })
    {
        return Err(Error::Invalid("Invalid disk relaxation input").into());
    }
    let source = &input.source;
    // Concurrent searches may be waiting for Python: gather the rows without it.
    let protected_ref = &protected;
    let (rows, indices, points, polygons, repair, fixed) = py.detach(|| -> Result<_, Error> {
        let rows: Vec<_> = input.ring.iter().chain(&input.interior).copied().collect();
        let indices: HashMap<_, _> = rows.iter().enumerate().map(|(i, &v)| (v, i)).collect();
        let points: Vec<_> = rows.iter().map(|&v| source.point(v)).collect();
        let polygons: Vec<Vec<_>> = input
            .faces
            .iter()
            .map(|&f| {
                source
                    .corners(f)
                    .iter()
                    .map(|&v| indices[&(v as usize)])
                    .collect()
            })
            .collect();
        let repair = source.eligibility(budget)?;
        let fixed: Vec<_> = rows
            .iter()
            .enumerate()
            .filter_map(|(i, &v)| {
                (i < input.ring.len()
                    || protected_ref
                        .as_ref()
                        .map_or_else(|| repair.geometry_hidden(v), |p| p.contains(&v)))
                .then_some(i)
            })
            .collect();
        Ok((rows, indices, points, polygons, repair, fixed))
    })?;
    let fixed_set: HashSet<_> = fixed.iter().copied().collect();
    if dome.is_none() && surface.is_some_and(|s| s.full_reach()) {
        // Pin exactly the vertices the equilibrium solve below leaves in place.
        let fixed: Vec<_> = rows
            .iter()
            .enumerate()
            .filter_map(|(i, &v)| {
                (fixed_set.contains(&i) || repair.hidden[v] || repair.open_rim[v]).then_some(i)
            })
            .collect();
        return smooth(
            py,
            input.ring.len(),
            rows,
            points,
            polygons,
            &fixed,
            masks,
            surface.is_some(),
            budget,
        );
    }
    let moving: Vec<_> = rows
        .iter()
        .enumerate()
        .filter_map(|(i, &v)| {
            (!fixed_set.contains(&i) && !repair.hidden[v] && !repair.open_rim[v]).then_some(i)
        })
        .collect();
    let moving_set: HashSet<_> = moving.iter().copied().collect();
    let neighbors = py.detach(|| {
        rows.iter()
            .enumerate()
            .map(|(i, &v)| {
                if !moving_set.contains(&i) {
                    return Vec::new();
                }
                source
                    .mesh
                    .topology
                    .vertex_edges()
                    .at(v)
                    .iter()
                    .map(|&e| {
                        let ends = source.ends(e as usize);
                        indices[&if ends[0] == v { ends[1] } else { ends[0] }]
                    })
                    .collect()
            })
            .collect()
    });
    let scope = crate::circle_relax::Scope {
        frame: Some((input.center, input.normal)),
        fixed,
        moving,
        neighbors,
        hidden_vertices: rows
            .iter()
            .map(|&v| source.flags.hidden_vertices[v])
            .collect(),
        hidden_faces: input
            .faces
            .iter()
            .map(|&f| source.flags.hidden_faces[f])
            .collect(),
    };
    let candidate = Expanded::mapped(input.ring.len(), points.clone(), polygons.clone());
    let (mut flat, fixed, normal) = crate::circle_relax::flatten_scoped(
        &candidate,
        py,
        &rows,
        masks,
        budget,
        Some(&scope),
        false,
    )?;
    let flattened = Expanded::mapped(input.ring.len(), flat.clone(), polygons.clone());
    let active = surface.is_some() || dome.is_some();
    let maps = if active {
        crate::circle_construction::projection_correspondence(py, &flattened, masks, budget, true)?
    } else {
        Vec::new()
    };
    let moving: Vec<_> = (0..points.len())
        .filter(|v| !fixed_set.contains(v))
        .collect();
    let proposed: Vec<_> = moving.iter().map(|&v| flat[v]).collect();
    let (projected, missed, outside) = if let Some(surface) = surface {
        py.detach(|| surface.project_checked(&proposed, 1., budget))?
    } else if let Some(dome) = dome {
        (py.detach(|| dome.projected(&proposed, 1., budget))?, 0, 0)
    } else {
        (proposed, 0, 0)
    };
    if maps
        .iter()
        .any(|(_, m)| moving.iter().any(|v| fixed_set.contains(&m[v])))
    {
        return Err(Error::Solve(
            "Surface projection would mix fixed and movable mirrored vertices.",
            0,
        )
        .into());
    }
    let mapping = moving.iter().enumerate().map(|(i, &v)| (v, i)).collect();
    let order = moving.iter().map(|&v| (v, (flat[v], v as i64))).collect();
    let projected = py.detach(|| {
        crate::area_fit::correspond(&moving, &mapping, &projected, &maps, &order, budget)
    })?;
    for (v, p) in moving.into_iter().zip(projected) {
        flat[v] = p;
    }
    for v in fixed {
        flat[v] = points[v];
    }
    if py.detach(|| {
        crate::validation::trial_checks_owned(&flat, &polygons, normal, &|| budget.check())
    })? != Some(true)
    {
        return Err(Error::Solve("With this Goal Shape, a face collapses, crosses itself in projection, or faces away from the patch. Try a different Goal Shape.", 0).into());
    }
    Ok(Relaxed {
        coordinates: rows.into_iter().zip(flat).collect(),
        missed,
        outside,
        started: surface.is_some_and(|s| s.distance() > 0.),
    })
}
