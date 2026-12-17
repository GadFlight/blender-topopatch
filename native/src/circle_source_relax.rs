// SPDX-License-Identifier: CC0-1.0
//! Relax existing Circle connectivity using retained source adjacency and visibility.
use crate::{
    Point,
    budget::Budget,
    region_context::{RegionContext, report},
};
use pyo3::prelude::*;
use std::collections::{BTreeSet, HashMap, HashSet};

#[allow(clippy::too_many_arguments)]
pub(crate) fn run(
    ctx: &RegionContext,
    py: Python<'_>,
    ring: &[usize],
    faces: &[usize],
    positions: &[(usize, Point)],
    masks: &[u8],
    budget: &Budget,
    status: &mut crate::circle_relax::ProjectionStatus,
) -> PyResult<Vec<(usize, Point)>> {
    ctx.prepare(budget)?;
    let members: HashSet<_> = faces.iter().copied().collect();
    let vertices: BTreeSet<_> = faces
        .iter()
        .flat_map(|&f| ctx.corners(f).iter().map(|&v| v as usize))
        .collect();
    let boundary: HashSet<_> = ring.iter().copied().collect();
    let interior: BTreeSet<_> = vertices
        .iter()
        .copied()
        .filter(|v| !boundary.contains(v))
        .collect();
    let lookup: HashMap<_, _> = positions.iter().copied().collect();
    let point = |v: usize| lookup.get(&v).copied().unwrap_or_else(|| ctx.point(v));
    let border: Vec<_> = ring.iter().map(|&v| point(v)).collect();
    let frame = crate::circle_relax::plane(py, &border, ring, masks, budget)?;
    let normal = frame.1;
    if faces.iter().any(|&f| ctx.flags.selected_faces[f] == 0) {
        report(
            py,
            ctx.check_inferred_rim(ring, |f| members.contains(&f), point, normal, budget),
        )?;
    }
    report(
        py,
        ctx.check_interior_attachments(interior.iter().copied(), |f| members.contains(&f)),
    )?;
    let rows: Vec<_> = ring.iter().copied().chain(interior).collect();
    let indices: HashMap<_, _> = rows.iter().enumerate().map(|(i, &v)| (v, i)).collect();
    let points: Vec<_> = rows.iter().map(|&v| point(v)).collect();
    let polygons: Vec<Vec<_>> = faces
        .iter()
        .map(|&f| {
            ctx.corners(f)
                .iter()
                .map(|&v| indices[&(v as usize)])
                .collect()
        })
        .collect();
    let repair = ctx.eligibility(budget)?;
    let fixed: Vec<_> = (0..ring.len())
        .chain(
            rows.iter()
                .enumerate()
                .filter_map(|(i, &v)| (i >= ring.len() && repair.geometry_hidden(v)).then_some(i)),
        )
        .collect();
    let fixed_set: HashSet<_> = fixed.iter().copied().collect();
    let moving: Vec<_> = rows
        .iter()
        .enumerate()
        .filter_map(|(i, &v)| {
            (!fixed_set.contains(&i) && !repair.hidden[v] && !repair.open_rim[v]).then_some(i)
        })
        .collect();
    let moving_set: HashSet<_> = moving.iter().copied().collect();
    let neighbors: Vec<_> = rows
        .iter()
        .enumerate()
        .map(|(i, &v)| {
            if !moving_set.contains(&i) {
                return Vec::new();
            }
            ctx.mesh
                .topology
                .vertex_edges()
                .at(v)
                .iter()
                .map(|&e| {
                    let ends = ctx.ends(e as usize);
                    indices[&if ends[0] == v { ends[1] } else { ends[0] }]
                })
                .collect()
        })
        .collect();
    let scope = crate::circle_relax::Scope {
        frame: Some(frame),
        fixed,
        moving,
        neighbors,
        hidden_vertices: rows.iter().map(|&v| ctx.flags.hidden_vertices[v]).collect(),
        hidden_faces: faces.iter().map(|&f| ctx.flags.hidden_faces[f]).collect(),
    };
    let candidate = crate::work_queue::Expanded::mapped(ring.len(), points, polygons);
    let relaxed =
        crate::circle_relax::run_scoped(&candidate, py, &rows, masks, budget, Some(scope), status)?;
    Ok(rows
        .into_iter()
        .zip(relaxed.input.1.iter().copied())
        .collect())
}
