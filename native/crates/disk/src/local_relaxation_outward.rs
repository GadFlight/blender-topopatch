// SPDX-License-Identifier: CC0-1.0
//! Full source-map outward relaxation: growth, orbit protection, capture and sweeps.
use super::{Failure, LocalRelaxation};
use crate::Position;
use crate::{
    budget::Budget,
    errors::Error,
    mesh_input::MeshInput,
    orbits::Member,
    repair_topology::RepairContext,
    source_reflection::SourceReflection,
    vector::{dot, sub},
};
use std::collections::{BTreeSet, HashSet};

fn orbit(
    symmetry: &mut Option<SourceReflection>,
    v: usize,
    budget: &Budget,
) -> Result<Vec<Member>, Error> {
    budget.check()?;
    let Some(symmetry) = symmetry else {
        return Ok(vec![Member { row: v, mask: 0 }]);
    };
    match symmetry.orbit(v, budget) {
        Ok(group) => Ok(group),
        Err(Error::Reflection) => {
            // Preserve the two source-map diagnostics instead of collapsing them to one refusal.
            let mut members = vec![v];
            for crate::region_context::AxisMap { map, .. } in symmetry.maps.iter() {
                for row in members.clone() {
                    let crate::row_case::Mirrored::Partner(other) = map.get(row) else {
                        return Err(Error::Solve {
                            message: "The surroundings contain a vertex without a mirror.",
                            reasons: 0,
                        });
                    };
                    members.push(other);
                }
            }
            Err(Error::Solve {
                message: "The enabled symmetry axes give conflicting vertex matches.",
                reasons: 0,
            })
        }
        Err(error) => Err(error),
    }
}

#[allow(clippy::too_many_arguments)]
pub fn plan(
    mesh: &MeshInput,
    context: &RepairContext,
    ring: &[usize],
    interior: &HashSet<usize>,
    layers: usize,
    move_boundary: bool,
    maps: crate::source_constraints::Maps,
    seconds: Option<f64>,
) -> Result<Vec<Position>, Error> {
    let budget = Budget::start(seconds);
    budget.check()?;
    let count = mesh.positions.len() / 3;
    if !context.belongs_to(mesh) || ring.iter().chain(interior).any(|&v| v >= count) {
        return Err(Error::Invalid("Outward source/context mismatch"));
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
        protected.extend(orbit(&mut symmetry, v, &budget)?.iter().map(|m| m.row));
    }
    let roots: Vec<_> = moving.iter().copied().collect();
    for v in roots {
        let group = orbit(&mut symmetry, v, &budget)?;
        if group.iter().any(|m| protected.contains(&m.row)) {
            for m in group {
                moving.remove(&m.row);
            }
        } else {
            moving.extend(group.iter().map(|m| m.row));
        }
    }
    moving.retain(|v| !interior.contains(v));
    let roots: Vec<_> = moving.iter().copied().collect();
    for v in roots {
        if orbit(&mut symmetry, v, &budget)?
            .iter()
            .any(|m| context.geometry_hidden(m.row))
        {
            return Err(Error::Solve {
                message: crate::region_context::HIDDEN_CONTACT,
                reasons: 0,
            });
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
        visited.extend(group.iter().map(|m| m.row));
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
        Err(Failure::Calculation(error)) => return Err(error),
        Err(Failure::Projection(_)) => {
            return Err(Error::Invalid("Complete outward orbits failed projection"));
        }
    };
    Ok(owner
        .moving
        .iter()
        .filter_map(|&v| {
            let d = sub(points[v], owner.source[v]);
            (dot(d, d).sqrt() > 1e-10).then_some(Position::new(owner.source_rows[v], points[v]))
        })
        .collect())
}
