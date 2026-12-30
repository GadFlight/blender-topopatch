// SPDX-License-Identifier: CC0-1.0
//! Project planned coordinates onto their mirror planes and hidden counterparts.
use crate::Position;
use crate::{
    budget::Budget,
    errors::Fault,
    region_context::RegionContext,
    source_reflection::SourceReflection,
    vector::{mathutils_length, sub},
};
use std::{collections::HashMap, sync::Arc};

pub(crate) fn merge(points: &mut Vec<Position>, updates: Vec<Position>) {
    let mut rows: HashMap<_, _> = points
        .iter()
        .enumerate()
        .map(|(i, p)| (p.vertex, i))
        .collect();
    for update in updates {
        if let Some(&row) = rows.get(&update.vertex) {
            points[row].point = update.point;
        } else {
            rows.insert(update.vertex, points.len());
            points.push(update);
        }
    }
}
pub(crate) fn source_projection(
    source: &RegionContext,
    maps: impl Into<Arc<Vec<crate::region_context::AxisMap>>>,
    initial: &mut Vec<Position>,
    strict: bool,
    budget: &Budget,
) -> Result<(), Fault> {
    let maps = maps.into();
    let context = source.eligibility(budget)?;
    if maps.is_empty() {
        let hidden: Vec<_> = initial
            .iter()
            .filter_map(
                |&Position {
                     vertex: v,
                     point: p,
                 }| {
                    (context.hidden[v] && mathutils_length(sub(p, source.point(v))) > 1e-7)
                        .then_some(v)
                },
            )
            .collect();
        if !hidden.is_empty() {
            return Err(crate::region_context::projection(crate::orbits::Failure {
                kind: crate::orbits::FailureKind::HiddenMoved,
                rows: hidden,
                distance: 0.,
            }));
        }
        return Ok(());
    }
    let mut reflection = SourceReflection::new(
        maps,
        context.hidden.clone(),
        context.open_rim.clone(),
        crate::reflection::MIRROR_DISTANCE,
        source.flags.hidden.vertices.len(),
    )?;
    let roots: Vec<_> = initial.iter().map(|p| p.vertex).collect();
    if let Err(error) = reflection.register(&roots, &source.mesh, budget) {
        let mut fault = Fault::from(error);
        if let Some(v) = reflection.failed {
            fault.details().source_reflection_vertex = Some(v);
        }
        return Err(fault);
    }
    let mut proposals = vec![None; reflection.orbits.len()];
    for &Position {
        vertex: v,
        point: p,
    } in initial.iter()
    {
        proposals[reflection.rows[&v]] = Some(p.map(f64::from));
    }
    let order: Vec<_> = roots.iter().map(|v| reflection.rows[v]).collect();
    let projected = crate::orbits::project(
        &reflection.orbits,
        &mut proposals,
        &order,
        strict,
        crate::reflection::MIRROR_DISTANCE,
    );
    if let Some(failure) = projected.failure {
        return Err(crate::region_context::projection(
            failure.mapped(|r| reflection.sources[r]),
        ));
    }
    merge(
        initial,
        projected
            .assignments
            .into_iter()
            .map(|a| Position::new(reflection.sources[a.row], a.point.map(|v| v as f32)))
            .collect(),
    );
    Ok(())
}
