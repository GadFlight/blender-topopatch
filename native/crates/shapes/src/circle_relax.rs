// SPDX-License-Identifier: CC0-1.0
//! Fixed-border Circle relaxation with creation-order adjacency and original refusal policy.
use crate::{
    Point,
    budget::Budget,
    errors::{Error, Fault},
    vector::{cross, mathutils_dot, mathutils_length, mathutils_normalized, sub},
    work_queue::Expanded,
};

/// A border's plane: the mean of its points and its unit normal.
#[derive(Clone, Copy)]
pub struct Plane {
    pub center: Point,
    pub normal: Point,
}

#[derive(Clone, Copy, Default)]
pub struct ProjectionStatus {
    pub missed: usize,
    pub outside: usize,
    pub started: bool,
}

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

pub fn plane(
    border: &[Point],
    ids: &[usize],
    masks: &[u8],
    budget: &Budget,
) -> Result<Plane, Fault> {
    let Plane { center, normal } = raw_plane(border, ids)?;
    Ok(Plane {
        center,
        normal: accepted_normal(border, normal, ids, masks, budget)?,
    })
}

pub fn accepted_normal(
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

pub fn raw_plane(border: &[Point], ids: &[usize]) -> Result<Plane, crate::region_context::Problem> {
    border_plane(border).ok_or_else(|| crate::region_context::Problem::vertices(
        "The border does not define a stable plane. It may be nearly straight or its turns may cancel out.",
        ids[..border.len()].iter().copied()))
}

pub fn border_plane(border: &[Point]) -> Option<Plane> {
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
    Some(Plane {
        center,
        normal: mathutils_normalized(normal),
    })
}

pub struct Scope {
    pub frame: Option<Plane>,
    pub fixed: Vec<usize>,
    pub moving: Vec<usize>,
    pub neighbors: Vec<Vec<usize>>,
    pub hidden_vertices: Vec<u8>,
    pub hidden_faces: Vec<u8>,
}

pub fn flatten_scoped(
    candidate: &Expanded,
    ids: &[usize],
    masks: &[u8],
    budget: &Budget,
    scope: Option<&Scope>,
    check_source: bool,
) -> Result<Flattened, Fault> {
    let crate::adaptive::Input {
        boundary: count,
        points,
        faces,
    } = candidate.input.as_ref();
    if *count < 3 || *count > points.len() || ![*count, points.len()].contains(&ids.len()) {
        return Err(Error::Invalid("Invalid retained TopoCircle relaxation border").into());
    }
    let border = &points[..*count];
    let Plane { center, normal } = match scope.as_ref().and_then(|s| s.frame) {
        Some(frame) => frame,
        None => plane(border, ids, masks, budget)?,
    };
    /// Whether any source face has zero area, and those faces' known corners.
    struct ZeroArea {
        found: bool,
        corners: std::collections::BTreeSet<usize>,
    }
    let ZeroArea {
        found: zero,
        corners: bad,
    } = (|| -> Result<_, Error> {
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
        Ok(ZeroArea {
            found: zero,
            corners: bad,
        })
    })()?;
    if check_source && zero {
        let mut fault = Fault::solve(
            "Some original faces have zero area. These faces cannot guide the replacement surface. Show Problem Vertices selects their vertices. A replacement Interior can rebuild them while keeping the rim.",
        );
        fault.details().vertices = Some(bad.into_iter().collect());
        return Err(fault);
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
        let placed = (|| -> Result<Vec<Point>, Fault> {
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
            let anchors: Vec<_> = fixed
                .iter()
                .map(|&v| crate::Position::new(v, sub(flat[v], origin)))
                .collect();
            let crate::diffusion::System {
                diagonal,
                adjacent: neighbors,
                rhs,
            } = diffusion.assemble(moving, &anchors, budget.remaining(), Some(origin))?;
            let solved = crate::diffusion::solve_checked(
                &diagonal,
                &neighbors,
                &rhs,
                scale * 1e-6,
                budget.remaining(),
                &|| budget.check(),
            )?;
            Ok(solved
                .into_iter()
                .map(|p| std::array::from_fn(|a| origin[a] + p[a] as f32))
                .collect())
        })()?;
        for (v, p) in moving.into_iter().zip(placed) {
            flat[v] = p;
        }
    }
    let valid = (|| -> Result<bool, Error> {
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
        Ok(true)
    })()?;
    if !valid {
        return Err(Error::Solve { message: "Moving the existing vertices would fold or collapse a face near the border. A fill that rebuilds the connections may work here.", reasons: 0 }.into());
    }
    Ok(Flattened {
        points: flat,
        fixed,
        normal,
    })
}

/// A layout flattened onto its border plane: every position, the vertices held fixed
/// and the plane normal.
pub struct Flattened {
    pub points: Vec<Point>,
    pub fixed: Vec<usize>,
    pub normal: Point,
}

pub fn run_scoped(
    candidate: &Expanded,
    ids: &[usize],
    masks: &[u8],
    budget: &Budget,
    scope: Option<Scope>,
    status: &mut ProjectionStatus,
) -> Result<Expanded, Fault> {
    let crate::adaptive::Input {
        boundary: count,
        points,
        faces,
    } = candidate.input.as_ref();
    let Flattened {
        points: mut flat,
        fixed,
        normal,
    } = flatten_scoped(candidate, ids, masks, budget, scope.as_ref(), true)?;
    let fixed_set: std::collections::HashSet<_> = fixed.iter().copied().collect();
    let base = crate::splice::from_patch(points.clone(), faces.clone())?;
    let guide = crate::surface_projector::SurfaceProjector::from_mesh(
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
    )?;
    let flattened = Expanded::mapped(*count, flat.clone(), faces.clone());
    let maps =
        crate::circle_construction::projection_correspondence(&flattened, masks, budget, true)?;
    let rows: Vec<_> = (0..points.len())
        .filter(|v| !fixed_set.contains(v))
        .collect();
    let proposed: Vec<_> = rows.iter().map(|&v| flat[v]).collect();
    status.started |= guide.distance() > 0.;
    let crate::surface_projector::Projection {
        points: projected,
        missed,
        outside,
        ..
    } = guide.project_checked(&proposed, 1., budget)?;
    status.missed += missed;
    status.outside += outside;
    let indices = rows.iter().enumerate().map(|(i, &v)| (v, i)).collect();
    if maps
        .iter()
        .any(|map| rows.iter().any(|v| fixed_set.contains(&map.partners[v])))
    {
        return Err(Error::Solve {
            message: "Surface projection would mix fixed and movable mirrored vertices.",
            reasons: 0,
        }
        .into());
    }
    let order =
        crate::area_fit::order_by_index(rows.iter().map(|&v| crate::Position::new(v, flat[v])));
    let projected =
        crate::area_fit::correspond(&rows, &indices, &projected, &maps, &order, budget)?;
    for (v, p) in rows.into_iter().zip(projected) {
        flat[v] = p;
    }
    for v in fixed {
        flat[v] = points[v];
    }
    if crate::validation::trial_checks_owned(&flat, faces, normal, &|| budget.check())?
        != Some(true)
    {
        return Err(Error::Solve { message: "With this Goal Shape, a face collapses, crosses itself in projection, or faces away from the patch. Try a different Goal Shape.", reasons: 0 }.into());
    }
    Ok(Expanded::mapped(*count, flat, faces.clone()))
}
