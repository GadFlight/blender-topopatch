// SPDX-License-Identifier: CC0-1.0
//! Full source-map outward relaxation: growth, orbit protection, capture and sweeps.
use super::{Failure, LocalRelaxation};
use crate::{
    Point,
    budget::Budget,
    errors::Error,
    mesh_input::MeshInput,
    repair_topology::RepairContext,
    source_reflection::SourceReflection,
    vector::{dot, sub},
};
use pyo3::prelude::*;
use std::collections::{BTreeSet, HashSet};

fn orbit(
    symmetry: &mut Option<SourceReflection>,
    v: usize,
    budget: &Budget,
) -> Result<Vec<(usize, u8)>, Error> {
    budget.check()?;
    let Some(symmetry) = symmetry else {
        return Ok(vec![(v, 0)]);
    };
    match symmetry.orbit(v, budget) {
        Ok(group) => Ok(group),
        Err(Error::Reflection) => {
            // Preserve the two source-map diagnostics instead of collapsing them to one refusal.
            let mut members = vec![v];
            for (_, map) in symmetry.maps.iter() {
                for row in members.clone() {
                    if map[row] < 0 {
                        return Err(Error::Solve(
                            "The surroundings contain a vertex without a mirror.",
                            0,
                        ));
                    }
                    members.push(map[row] as usize);
                }
            }
            Err(Error::Solve(
                "The enabled symmetry axes give conflicting vertex matches.",
                0,
            ))
        }
        Err(error) => Err(error),
    }
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn plan(
    mesh: &MeshInput,
    context: &RepairContext,
    ring: &[usize],
    interior: &HashSet<usize>,
    layers: usize,
    move_boundary: bool,
    maps: crate::source_constraints::Maps,
    seconds: Option<f64>,
) -> PyResult<Vec<(usize, Point)>> {
    let budget = Budget::start(seconds);
    budget.check()?;
    let count = mesh.positions.len() / 3;
    if !context.belongs_to(mesh) || ring.iter().chain(interior).any(|&v| v >= count) {
        return Err(Error::Invalid("Outward source/context mismatch").into());
    }
    mesh.prepare_neighborhood(&|| budget.check())?;
    let mut symmetry = if maps.is_empty() {
        None
    } else {
        Some(SourceReflection::new(
            maps,
            vec![false; count],
            vec![false; count],
            0.,
            count,
        )?)
    };
    let mut reached: HashSet<_> = ring.iter().chain(interior).copied().collect();
    let mut frontier = ring.to_vec();
    let mut moving: BTreeSet<_> = if move_boundary {
        ring.iter().copied().collect()
    } else {
        BTreeSet::new()
    };
    for _ in 0..layers {
        budget.check()?;
        frontier = context.next_layer(&frontier, &reached, &budget)?;
        if frontier.is_empty() {
            break;
        }
        reached.extend(&frontier);
        moving.extend(&frontier);
    }
    let mut protected = HashSet::new();
    for &v in interior.iter().chain(if move_boundary {
        [].iter()
    } else {
        ring.iter()
    }) {
        protected.extend(orbit(&mut symmetry, v, &budget)?.iter().map(|&(v, _)| v));
    }
    let roots: Vec<_> = moving.iter().copied().collect();
    for v in roots {
        let group = orbit(&mut symmetry, v, &budget)?;
        if group.iter().any(|(v, _)| protected.contains(v)) {
            for (v, _) in group {
                moving.remove(&v);
            }
        } else {
            moving.extend(group.iter().map(|&(v, _)| v));
        }
    }
    moving.retain(|v| !interior.contains(v));
    let roots: Vec<_> = moving.iter().copied().collect();
    for v in roots {
        if orbit(&mut symmetry, v, &budget)?
            .iter()
            .any(|&(v, _)| context.geometry_hidden(v))
        {
            return Err(Error::Solve(crate::region_context::HIDDEN_CONTACT, 0).into());
        }
    }
    if moving.is_empty() {
        return Ok(Vec::new());
    }
    let mut groups = Vec::new();
    let mut visited = HashSet::new();
    for &v in &moving {
        if visited.contains(&v) {
            continue;
        }
        let group = orbit(&mut symmetry, v, &budget)?;
        visited.extend(group.iter().map(|&(v, _)| v));
        groups.push(group);
    }
    let mut owner = LocalRelaxation::from_source(
        mesh,
        moving.into_iter().collect(),
        Vec::new(),
        None,
        &budget,
    )?;
    owner.set_source_reflection(
        groups,
        Vec::new(),
        Vec::new(),
        None,
        Vec::new(),
        0.,
        Vec::new(),
    )?;
    owner.reflection.as_mut().unwrap().all = true;
    let tolerance = super::source::tolerance(&owner, ring, &budget)?;
    let points = match owner.run_owned(tolerance, true, None, super::sweep_passes(true), &budget) {
        Ok(points) => points,
        Err(Failure::Calculation(error)) => return Err(error.into()),
        Err(Failure::Projection(_)) => {
            return Err(Error::Invalid("Complete outward orbits failed projection").into());
        }
    };
    Ok(owner
        .moving
        .iter()
        .filter_map(|&v| {
            let d = sub(points[v], owner.source[v]);
            (dot(d, d).sqrt() > 1e-10).then_some((owner.source_rows[v], points[v]))
        })
        .collect())
}
