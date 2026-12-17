// SPDX-License-Identifier: CC0-1.0
//! Fixed-border Circle relaxation with creation-order adjacency and original refusal policy.
use crate::{
    Point,
    budget::Budget,
    errors::{Error, SolveError},
    vector::{cross, mathutils_dot, mathutils_length, mathutils_normalized, sub},
    work_queue::Expanded,
};
use pyo3::prelude::*;

fn facing(
    points: &[Point],
    normal: Point,
    masks: &[u8],
    budget: &Budget,
) -> Result<Option<Point>, Error> {
    let area = crate::validation::mathutils_area(points);
    let mut checks = crate::validation::PolygonCheck::default();
    let mut valid = |normal| {
        crate::validation::canonical_polygon(points, normal, area, &mut checks, &|| budget.check())
    };
    if valid(normal)? {
        return Ok(Some(normal));
    }
    let mut tangents = Vec::new();
    for a in 0..3 {
        let unit = std::array::from_fn(|i| if i == a { 1. } else { 0. });
        let distance = mathutils_dot(unit, normal) as f32;
        let tangent = std::array::from_fn(|i| unit[i] - normal[i] * distance);
        if mathutils_length(tangent) < 1e-6 {
            continue;
        }
        let tangent = mathutils_normalized(tangent);
        if masks
            .iter()
            .any(|mask| (0..3).any(|i| mask & (1 << i) != 0 && tangent[i].abs() > 1e-6))
        {
            continue;
        }
        tangents.push(tangent);
    }
    for degrees in [10f64, 15., 20., 30.] {
        let angle = degrees.to_radians();
        for &tangent in &tangents {
            for sign in [-1., 1.] {
                budget.check()?;
                let c = angle.cos() as f32;
                let s = (sign * angle.sin()) as f32;
                let candidate = std::array::from_fn(|a| normal[a] * c + tangent[a] * s);
                if valid(candidate)? {
                    return Ok(Some(candidate));
                }
            }
        }
    }
    Ok(None)
}
pub(crate) fn plane(
    py: Python<'_>,
    border: &[Point],
    ids: &[usize],
    masks: &[u8],
    budget: &Budget,
) -> PyResult<(Point, Point)> {
    crate::region_context::report(
        py,
        py.detach(|| {
            let (center, normal) = raw_plane(border, ids)?;
            Ok((center, accepted_normal(border, normal, ids, masks, budget)?))
        }),
    )
}

pub(crate) fn accepted_normal(
    border: &[Point],
    normal: Point,
    ids: &[usize],
    masks: &[u8],
    budget: &Budget,
) -> Result<Point, crate::region_context::Problem> {
    if let Some(direction) = facing(border, normal, masks, budget)? {
        return Ok(direction);
    }
    let reason = crate::validation::PolygonCheck::default()
        .failure(
            border,
            normal,
            crate::validation::mathutils_area(border),
            &|| budget.check(),
        )?
        .ok_or(Error::Invalid(
            "TopoCircle facing refusal disagreed with its diagnostic predicate",
        ))?;
    Err(crate::region_context::Problem::vertices(
        &format!(
            "The projected border cannot be filled. {reason} Use Show Problem Vertices to inspect the border."
        ),
        ids[..border.len()].iter().copied(),
    ))
}

pub(crate) fn raw_plane(
    border: &[Point],
    ids: &[usize],
) -> Result<(Point, Point), crate::region_context::Problem> {
    border_plane(border).ok_or_else(|| crate::region_context::Problem::vertices(
        "The border does not define a stable plane. It may be nearly straight or its turns may cancel out.",
        ids[..border.len()].iter().copied()))
}

pub(crate) fn border_plane(border: &[Point]) -> Option<(Point, Point)> {
    let center = crate::vector::mean(border.iter().copied());
    let mut normal = [0f32; 3];
    let scale = border
        .iter()
        .map(|&p| mathutils_length(sub(p, center)))
        .fold(0., f64::max);
    for i in 0..border.len() {
        let term = cross(
            sub(border[i], center),
            sub(border[(i + 1) % border.len()], center),
        );
        for a in 0..3 {
            normal[a] += term[a];
        }
    }
    if mathutils_length(normal) <= scale * scale * 1e-8 {
        return None;
    }
    Some((center, mathutils_normalized(normal)))
}

pub(crate) struct Scope {
    pub frame: Option<(Point, Point)>,
    pub fixed: Vec<usize>,
    pub moving: Vec<usize>,
    pub neighbors: Vec<Vec<usize>>,
    pub hidden_vertices: Vec<u8>,
    pub hidden_faces: Vec<u8>,
}

pub(crate) fn flatten_scoped(
    candidate: &Expanded,
    py: Python<'_>,
    ids: &[usize],
    masks: &[u8],
    budget: &Budget,
    scope: Option<&Scope>,
    check_source: bool,
) -> PyResult<(Vec<Point>, Vec<usize>, Point)> {
    let (count, points, faces) = candidate.input.as_ref();
    if *count < 3 || *count > points.len() || ![*count, points.len()].contains(&ids.len()) {
        return Err(Error::Invalid("Invalid retained TopoCircle relaxation border").into());
    }
    let border = &points[..*count];
    let (center, normal) = match scope.as_ref().and_then(|s| s.frame) {
        Some(frame) => frame,
        None => plane(py, border, ids, masks, budget)?,
    };
    // Concurrent searches may be waiting for Python: hold it only to build errors.
    let (bad, zero) = py.detach(|| -> Result<_, Error> {
        let mut bad = std::collections::BTreeSet::new();
        let mut zero = false;
        for face in faces {
            budget.check()?;
            let origin = points[face[0]];
            let mut normal = [0f32; 3];
            for i in 0..face.len() {
                let term = cross(
                    sub(points[face[i]], origin),
                    sub(points[face[(i + 1) % face.len()]], origin),
                );
                for a in 0..3 {
                    normal[a] += term[a];
                }
            }
            if crate::vector::dot(normal, normal).sqrt() * 0.5 == 0. {
                zero = true;
                bad.extend(face.iter().filter(|&&v| v < ids.len()).map(|&v| ids[v]));
            }
        }
        Ok((bad, zero))
    })?;
    if check_source && zero {
        let error = SolveError::new_err(
            "Some original faces have zero area. These faces cannot guide the replacement surface. Show Problem Vertices selects their vertices. A replacement Interior with Goal Shape Flat can rebuild them while keeping the rim.",
        );
        crate::errors::failure(py, &error)?.vertices(py, bad.into_iter().collect::<Vec<_>>())?;
        return Err(error);
    }
    let fixed = scope
        .as_ref()
        .map(|s| s.fixed.clone())
        .unwrap_or_else(|| (0..*count).collect());
    let moving = scope
        .as_ref()
        .map(|s| s.moving.clone())
        .unwrap_or_else(|| (*count..points.len()).collect());
    let mut flat = points.clone();
    for &v in &fixed {
        let distance = mathutils_dot(sub(flat[v], center), normal) as f32;
        flat[v] = std::array::from_fn(|a| flat[v][a] - normal[a] * distance);
    }
    if !moving.is_empty() {
        let (flat_ref, fixed_ref, moving_ref, scope_ref) = (&flat, &fixed, &moving, &scope);
        // Diffusion reports lazy Python errors, which need no Python to construct.
        let (origin, solved) = py.detach(|| -> PyResult<_> {
            let (flat, fixed, moving) = (flat_ref, fixed_ref, moving_ref);
            let mesh = crate::splice::from_patch(flat.clone(), faces.clone())?;
            let origin = crate::vector::mean(fixed.iter().map(|&v| flat[v]));
            let scale = fixed
                .iter()
                .map(|&v| mathutils_length(sub(flat[v], center)))
                .fold(0., f64::max);
            let mut diffusion = crate::diffusion::Diffusion::new(&mesh, scale * 1e-6)?;
            if let Some(scope) = scope_ref {
                diffusion.add_neighbor_rows(moving.clone(), &scope.neighbors)?;
            } else {
                diffusion.add_source_rows(moving.clone())?;
            }
            let anchors: Vec<_> = fixed.iter().map(|&v| (v, sub(flat[v], origin))).collect();
            let (diagonal, neighbors, rhs) =
                diffusion.assemble(moving, &anchors, budget.remaining(), Some(origin))?;
            let solved = crate::diffusion::solve_checked(
                &diagonal,
                &neighbors,
                &rhs,
                scale * 1e-6,
                budget.remaining(),
                &|| budget.check(),
            )?;
            Ok((origin, solved))
        })?;
        for (v, p) in moving.into_iter().zip(solved) {
            flat[v] = std::array::from_fn(|a| origin[a] + p[a] as f32);
        }
    }
    let valid = py.detach(|| {
        let mut scratch = crate::validation::PolygonCheck::default();
        for face in faces {
            let polygon: Vec<_> = face.iter().map(|&v| flat[v]).collect();
            if !crate::validation::canonical_polygon(
                &polygon,
                normal,
                crate::validation::mathutils_area(&polygon),
                &mut scratch,
                &|| budget.check(),
            )? {
                return Ok(false);
            }
        }
        Ok::<_, Error>(true)
    })?;
    if !valid {
        return Err(Error::Solve("Moving the existing vertices would fold or collapse a face near the border. A fill that rebuilds the connections may work here.", 0).into());
    }
    Ok((flat, fixed, normal))
}

#[derive(Clone, Copy, Default)]
pub(crate) struct ProjectionStatus {
    pub(crate) missed: usize,
    pub(crate) outside: usize,
    pub(crate) started: bool,
}

pub(crate) fn run_scoped(
    candidate: &Expanded,
    py: Python<'_>,
    ids: &[usize],
    masks: &[u8],
    budget: &Budget,
    scope: Option<Scope>,
    status: &mut ProjectionStatus,
) -> PyResult<Expanded> {
    let (count, points, faces) = candidate.input.as_ref();
    let (mut flat, fixed, normal) =
        flatten_scoped(candidate, py, ids, masks, budget, scope.as_ref(), true)?;
    let fixed_set: std::collections::HashSet<_> = fixed.iter().copied().collect();
    let base = crate::splice::from_patch(points.clone(), faces.clone())?;
    let guide = py.detach(|| {
        crate::surface_projector::SurfaceProjector::from_mesh(
            &base,
            scope
                .as_ref()
                .map(|s| s.hidden_vertices.clone())
                .unwrap_or_else(|| vec![0; points.len()]),
            scope
                .as_ref()
                .map(|s| s.hidden_faces.clone())
                .unwrap_or_else(|| vec![0; faces.len()]),
            (0..faces.len()).collect(),
            flat[..*count].to_vec(),
            normal,
            1.,
            true,
            budget.remaining(),
        )
    })?;
    let flattened = Expanded::mapped(*count, flat.clone(), faces.clone());
    let maps =
        crate::circle_construction::projection_correspondence(py, &flattened, masks, budget, true)?;
    let rows: Vec<_> = (0..points.len())
        .filter(|v| !fixed_set.contains(v))
        .collect();
    let proposed: Vec<_> = rows.iter().map(|&v| flat[v]).collect();
    status.started |= guide.distance() > 0.;
    let (projected, missed, outside) =
        py.detach(|| guide.project_checked(&proposed, 1., budget))?;
    status.missed += missed;
    status.outside += outside;
    let indices = rows.iter().enumerate().map(|(i, &v)| (v, i)).collect();
    if maps
        .iter()
        .any(|(_, m)| rows.iter().any(|v| fixed_set.contains(&m[v])))
    {
        return Err(Error::Solve(
            "Surface projection would mix fixed and movable mirrored vertices.",
            0,
        )
        .into());
    }
    let order = rows.iter().map(|&v| (v, (flat[v], v as i64))).collect();
    let projected =
        crate::area_fit::correspond(&rows, &indices, &projected, &maps, &order, budget)?;
    for (v, p) in rows.into_iter().zip(projected) {
        flat[v] = p;
    }
    for v in fixed {
        flat[v] = points[v];
    }
    if py.detach(|| {
        crate::validation::trial_checks_owned(&flat, faces, normal, &|| budget.check())
    })? != Some(true)
    {
        return Err(Error::Solve("With this Goal Shape, a face collapses, crosses itself in projection, or faces away from the patch. Try a different Goal Shape.", 0).into());
    }
    Ok(Expanded::mapped(*count, flat, faces.clone()))
}

#[cfg(test)]
#[path = "../../tests/native_circle_relax.rs"]
mod tests;
