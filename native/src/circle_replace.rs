// SPDX-License-Identifier: CC0-1.0
//! Retain replacement Circle from source checks and guide acquisition through final composition.
use crate::{
    Point,
    budget::Budget,
    circle_patch::CirclePatch,
    errors::Error,
    region_context::{Problem, RegionContext, report},
};
use pyo3::prelude::*;
use std::{
    collections::{BTreeSet, HashMap, HashSet},
    sync::Arc,
};

#[allow(clippy::too_many_arguments)]
pub(crate) fn plan(
    ctx: &RegionContext,
    py: Python<'_>,
    patch: &CirclePatch,
    mode: &str,
    goal: &str,
    maps: &Bound<'_, PyAny>,
    constrained: bool,
    layers: usize,
    relax: bool,
    allow_tris: bool,
    center: Point,
    target: f64,
    seconds: Option<f64>,
) -> PyResult<crate::circle_finish::CircleFinished> {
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
        return Err(Error::Invalid("Invalid replacement TopoCircle source").into());
    }
    let budget = Budget::start(seconds);
    let faces: BTreeSet<_> = patch.faces.iter().copied().collect();
    // Concurrent searches may be waiting for Python: hold it only to build errors.
    let (ring, barriers, interior, edges) = report(
        py,
        py.detach(|| -> Result<_, Problem> {
            ctx.prepare(&budget)?;
            let facts = ctx.facts(&faces, &budget)?;
            let mut ring = patch.ring.clone();
            let barriers = ctx.ring_edges(&ring, &facts.boundary);
            let boundary: HashSet<_> = ring.iter().copied().collect();
            let interior: BTreeSet<_> = facts
                .vertices
                .iter()
                .copied()
                .filter(|v| !boundary.contains(v))
                .collect();
            if facts
                .vertices
                .iter()
                .any(|&v| ctx.flags.hidden_vertices[v] != 0)
                || faces.iter().any(|&f| ctx.flags.hidden_faces[f] != 0)
                || facts.edges.iter().any(|&e| ctx.flags.hidden_edges[e] != 0)
            {
                return Err(Error::Solve("The replacement would change hidden geometry. Reveal it with Alt+H if those faces should be included; the hidden state was preserved.", 0).into());
            }
            let attached =
                ctx.vertices_with_external_faces(interior.iter().copied(), |f| faces.contains(&f));
            if !attached.is_empty() {
                return Err(Problem::vertices(
                    "Vertices inside the circle also belong to faces outside it. Replacing those vertices would tear the other surface.",
                    attached,
                ));
            }
            let edges: Vec<_> = facts.edges.difference(&barriers).copied().collect();
            if edges.iter().any(|&e| {
                ctx.linked(e)
                    .iter()
                    .any(|&f| !faces.contains(&(f as usize)))
            }) {
                return Err(Error::Solve("Edges inside the circle also belong to faces outside it. Replacing them would remove part of the other surface.", 0).into());
            }
            let wires = ctx.vertices_with_wire_edges(interior.iter().copied());
            if !wires.is_empty() {
                return Err(Problem::vertices(
                    "Loose edges with no faces attach inside the circle. Replacing their attachment vertices would delete those edges too.",
                    wires,
                ));
            }
            let edge = barriers
                .iter()
                .copied()
                .find(|&e| {
                    ctx.ends(e).iter().copied().collect::<BTreeSet<_>>()
                        == ring[..2].iter().copied().collect()
                })
                .ok_or(Error::Invalid("TopoCircle border has no first source edge"))?;
            if !ctx.winds_with(&ring, &faces, edge) {
                ring[1..].reverse();
            }
            Ok((ring, barriers, interior, edges))
        }),
    )?;
    let maps = crate::source_constraints::read_maps(
        py,
        maps,
        &ctx.mesh.topology,
        ctx.flags.hidden_vertices.len(),
        &budget,
    )?;
    let (masks, excluded) = report(
        py,
        py.detach(|| -> Result<_, Problem> {
            let images = crate::region_context::images::replacement(
                ctx,
                vec![(ring.clone(), patch.faces.clone())],
                &maps,
                &budget,
            )?;
            let members: BTreeSet<_> = ring.iter().copied().collect();
            let masks: Vec<_> = images
                .iter()
                .filter_map(|(r, _, m, _)| {
                    (*m != 0 && r.iter().copied().collect::<BTreeSet<_>>() == members).then_some(*m)
                })
                .collect();
            let excluded: HashSet<_> = images
                .iter()
                .flat_map(|(r, faces, _, _)| {
                    let boundary: HashSet<_> = r.iter().copied().collect();
                    faces
                        .iter()
                        .flat_map(|&f| ctx.corners(f).iter().map(|&v| v as usize))
                        .filter(move |v| !boundary.contains(v))
                })
                .collect();
            Ok((masks, excluded))
        }),
    )?;
    let targets: HashMap<_, _> = patch
        .ring
        .iter()
        .copied()
        .zip(patch.targets.iter().copied())
        .collect();
    let points: Vec<_> = ring.iter().map(|v| targets[v]).collect();
    let guide =
        crate::circle_goal::prepare(ctx, py, &points, &patch.faces, patch.seed, goal, &budget)?;
    let flat = if mode == "CONCENTRIC" {
        crate::circle_construction::concentric(py, &points, &budget)?
    } else {
        let graph = py.detach(|| {
            crate::neighborhood::build(
                &ctx.mesh,
                &ring,
                &ctx.flags.hidden_faces,
                budget.remaining(),
            )
        })?;
        let graph = crate::graph_context::GraphContext::captured(graph);
        let removed = (
            faces.iter().map(|&v| v as i64).collect(),
            edges.iter().map(|&v| v as i64).collect(),
            interior.iter().map(|&v| v as i64).collect(),
        );
        let graph = crate::graph_context::GraphContext {
            graph: Arc::new(py.detach(|| {
                crate::virtual_graph::prepared(
                    graph.graph.as_ref().clone(),
                    ring.len(),
                    removed,
                    targets
                        .iter()
                        .map(|(&v, p)| (v as i64, (p[0] as f64, p[1] as f64, p[2] as f64)))
                        .collect(),
                )
            })?),
        };
        crate::circle_construction::select(
            &graph,
            py,
            (0..ring.len()).collect(),
            mode,
            budget.remaining(),
        )?
    };
    let triangles = flat.input.2.iter().filter(|f| f.len() == 3).count();
    if mode != "CONCENTRIC" && triangles > if allow_tris { ring.len() % 2 } else { 0 } {
        return Err(crate::errors::SolveError::new_err(format!(
            "This circle has {} boundary vertices. An odd boundary needs one triangle in the grid core. Choose Tris in Allowances, use Replace Concentric, or select an even boundary.",
            ring.len()
        )));
    }
    let projection = crate::circle_construction::project(
        &flat,
        py,
        guide.surface.as_ref(),
        guide.dome.as_ref(),
        1.,
        masks.clone(),
        center,
        target,
        budget.remaining(),
    );
    let (shaped, missed, outside) = match projection {
        Ok(result) => result,
        Err(error) => {
            crate::errors::failure(py, &error)?.projection_started = guide.started();
            return Err(error);
        }
    };
    let edit = (
        ring.clone(),
        patch.faces.clone(),
        edges.clone(),
        interior.iter().copied().collect(),
        (flat.input.0, flat.input.1.clone(), flat.input.2.clone()),
        true,
    );
    let phase = py.detach(|| -> PyResult<_> {
        let mut composed = crate::splice::compose_shared(
            &ctx.mesh,
            vec![edit],
            Vec::new(),
            ctx.flags
                .mesh_columns()
                .into_iter()
                .map(|values| values.as_slice())
                .collect(),
        )?;
        // Composition with edits builds fresh positions, so this normally patches in place.
        let coordinates = Arc::make_mut(&mut composed.mesh.positions);
        for &v in &ring {
            let row = composed.maps[1][v] as usize;
            coordinates[3 * row..3 * row + 3]
                .copy_from_slice(&ctx.mesh.positions[3 * v..3 * v + 3]);
        }
        Ok(crate::mesh_input::composed_context(composed)?)
    })?;
    let result = crate::circle_finish::complete(
        (&phase, ctx),
        py,
        (&flat, &shaped),
        maps,
        excluded.clone(),
        crate::circle_finish::Options {
            layers,
            tangent: guide.active(),
            relax,
            constrained,
            center: guide.center,
            normal: guide.active().then_some(guide.normal),
            area: target,
            masks,
        },
        budget.remaining(),
    );
    let mut finished = match result {
        Ok(result) => result,
        Err(error) => {
            crate::errors::failure(py, &error)?.projection_status = Some((missed, outside));
            crate::errors::failure(py, &error)?.projection_started = guide.started();
            crate::errors::failure(py, &error)?.repair_phase(
                py,
                crate::mesh_input::shared_composition(&phase)?,
                excluded,
            )?;
            return Err(error);
        }
    };
    let counts = barriers.iter().map(|&e| (e, ctx.linked(e).len())).collect();
    finished.source_record = Some((
        ring,
        patch.faces.clone(),
        edges,
        interior.into_iter().collect(),
        counts,
    ));
    finished.missed = missed;
    finished.outside = outside;
    finished.started = guide.started();
    Ok(finished)
}
