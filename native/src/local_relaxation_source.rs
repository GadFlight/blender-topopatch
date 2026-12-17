// SPDX-License-Identifier: CC0-1.0
//! Capture local relaxation rows from retained source incidence, keeping final source checks local.
use super::{LocalRelaxation, Polygons, Reference};
use crate::{
    Point,
    budget::Budget,
    errors::Error,
    mesh_input::MeshInput,
    vector::{dot, sub},
};
use std::collections::{BTreeSet, HashMap, HashSet};

pub(super) fn capture(
    mesh: &MeshInput,
    moving: Vec<usize>,
    extras: Vec<usize>,
    neighbors: Option<HashMap<usize, Vec<usize>>>,
    budget: &Budget,
) -> Result<LocalRelaxation, Error> {
    budget.check()?;
    let count = mesh.positions.len() / 3;
    if moving.iter().chain(&extras).any(|&v| v >= count)
        || moving.iter().collect::<HashSet<_>>().len() != moving.len()
        || neighbors.as_ref().is_some_and(|n| {
            moving.iter().any(|v| !n.contains_key(v))
                || n.iter()
                    .any(|(&v, ns)| v >= count || ns.iter().any(|&v| v >= count))
        })
    {
        return Err(Error::Invalid("Invalid source relaxation rows"));
    }
    mesh.prepare_neighborhood(&|| budget.check())?;
    let mut faces = BTreeSet::new();
    let mut scope: BTreeSet<_> = moving.iter().chain(&extras).copied().collect();
    let mut adjacent = Vec::with_capacity(moving.len());
    for &v in &moving {
        budget.check()?;
        faces.extend(mesh.vertex_face_rows(v).iter().map(|&f| f as usize));
        let neighbors: Vec<_> = neighbors
            .as_ref()
            .map(|n| n[&v].clone())
            .unwrap_or_else(|| mesh.vertex_neighbors(v).collect());
        scope.extend(&neighbors);
        adjacent.push(neighbors);
    }
    let corners = |f: usize| mesh.topology.face_vertices(f);
    for &f in &faces {
        scope.extend(corners(f).iter().map(|&v| v as usize));
    }
    let source_rows: Vec<_> = scope.into_iter().collect();
    let rows: HashMap<_, _> = source_rows
        .iter()
        .enumerate()
        .map(|(i, &v)| (v, i))
        .collect();
    let source = source_rows.iter().map(|&v| mesh.point(v)).collect();
    let faces = faces
        .into_iter()
        .map(|f| corners(f).iter().map(|&v| rows[&(v as usize)]).collect())
        .collect();
    Ok(LocalRelaxation {
        source_mesh: Some(MeshInput {
            positions: mesh.positions.clone(),
            topology: mesh.topology.clone(),
        }),
        source_rows,
        source,
        moving: moving.into_iter().map(|v| rows[&v]).collect(),
        neighbors: adjacent
            .into_iter()
            .map(|n| n.into_iter().map(|v| rows[&v]).collect())
            .collect(),
        table: Polygons { faces },
        reflection: None,
        reference: None,
        slides: Vec::new(),
    })
}

pub(super) fn reference(
    owner: &mut LocalRelaxation,
    mesh: &MeshInput,
    complete: Vec<(usize, Point)>,
    budget: &Budget,
) -> Result<(), Error> {
    budget.check()?;
    let count = mesh.positions.len() / 3;
    if complete
        .iter()
        .any(|(v, p)| *v >= count || p.iter().any(|v| !v.is_finite()))
        || owner.source_rows.iter().any(|&v| v >= count)
    {
        return Err(Error::Invalid("Invalid source reference rows"));
    }
    mesh.prepare_neighborhood(&|| budget.check())?;
    let mut wanted: BTreeSet<_> = complete.iter().map(|&(v, _)| v).collect();
    wanted.extend(owner.moving.iter().map(|&v| owner.source_rows[v]));
    let mut faces = BTreeSet::new();
    for &v in &wanted {
        budget.check()?;
        faces.extend(mesh.vertex_face_rows(v).iter().map(|&f| f as usize));
    }
    let corners = |f: usize| mesh.topology.face_vertices(f);
    for &f in &faces {
        wanted.extend(corners(f).iter().map(|&v| v as usize));
    }
    let source_rows: Vec<_> = wanted.into_iter().collect();
    let rows: HashMap<_, _> = source_rows
        .iter()
        .enumerate()
        .map(|(i, &v)| (v, i))
        .collect();
    let source: Vec<Point> = source_rows.iter().map(|&v| mesh.point(v)).collect();
    let mut points = source.clone();
    for (v, p) in complete {
        points[rows[&v]] = p;
    }
    let mapping: Vec<_> = owner
        .moving
        .iter()
        .map(|&v| (v, rows[&owner.source_rows[v]]))
        .collect();
    let inverse = owner
        .source_rows
        .iter()
        .enumerate()
        .filter_map(|(i, v)| rows.get(v).map(|&r| (r, i)))
        .collect();
    let table = Polygons {
        faces: faces
            .into_iter()
            .map(|f| corners(f).iter().map(|&v| rows[&(v as usize)]).collect())
            .collect(),
    };
    owner.reference = Some(Reference {
        geometry: table.geometry(&source, budget)?,
        table,
        source,
        points,
        mapping,
        inverse,
    });
    Ok(())
}

pub(super) fn tolerance(
    owner: &LocalRelaxation,
    ring: &[usize],
    budget: &Budget,
) -> Result<f64, Error> {
    budget.check()?;
    let mesh = owner
        .source_mesh
        .as_ref()
        .ok_or(Error::Invalid("Relaxation has no source mesh"))?;
    if ring.iter().any(|&v| v >= mesh.positions.len() / 3) {
        return Err(Error::Invalid("Invalid source ring"));
    }
    let mut sum = 0f32;
    let mut count = 0usize;
    for &v in ring {
        budget.check()?;
        for &n in mesh.vertex_edge_rows(v) {
            let [a, b] = mesh.topology.ends(n as usize);
            let point = |v| mesh.point(v);
            let d: Point = sub(point(a), point(b));
            sum += dot(d, d).sqrt();
            count += 1;
        }
    }
    Ok(if count == 0 {
        0.
    } else {
        f64::from(sum / count as f32) * 1e-5
    })
}

pub(super) fn check(
    owner: &LocalRelaxation,
    points: &[Point],
    nearby: &[usize],
    preserved: &HashSet<usize>,
    budget: &Budget,
) -> Result<(), Error> {
    let mesh = owner
        .source_mesh
        .as_ref()
        .ok_or(Error::Invalid("Relaxation has no source mesh"))?;
    if nearby.iter().any(|&f| f + 1 >= mesh.topology.offsets.len()) {
        return Err(Error::Invalid("Invalid source final-check faces"));
    }
    let rows: HashMap<_, _> = owner
        .source_rows
        .iter()
        .enumerate()
        .map(|(i, &v)| (v, i))
        .collect();
    let point = |v: usize| {
        rows.get(&v)
            .map(|&i| points[i])
            .unwrap_or_else(|| mesh.point(v))
    };
    for &f in nearby {
        budget.check()?;
        let corners = mesh.topology.face_vertices(f);
        let polygon: Vec<_> = corners.iter().map(|&v| point(v as usize)).collect();
        if preserved.contains(&f)
            && corners
                .iter()
                .zip(&polygon)
                .all(|(&v, p)| (0..3).all(|a| p[a] == mesh.positions[3 * v as usize + a]))
        {
            continue;
        }
        if !crate::face_checks::valid(&polygon) {
            return Err(Error::Solve(
                "The attempted surface made part of a face turn backward relative to the rest of that face, or gave it zero area. A lower Relax Outward setting may avoid it.",
                0,
            ));
        }
    }
    Ok(())
}
#[cfg(test)]
#[path = "../../tests/native_local_relaxation.rs"]
mod tests;
