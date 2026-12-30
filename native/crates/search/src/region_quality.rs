// SPDX-License-Identifier: CC0-1.0
//! Completed quality over retained source geometry, including local band and hole domains.
use crate::region_context::{Problem, RegionContext};
use crate::{
    budget::Budget,
    errors::Error,
    mesh_input::MeshInput,
    result_quality::{self, Flags, Quality},
};
use crate::{region_bands as bands, region_selection as selection};
use std::collections::{BTreeSet, HashMap};

fn crop(
    ctx: &RegionContext,
    chosen: &BTreeSet<usize>,
    budget: &Budget,
) -> Result<RegionContext, Problem> {
    ctx.prepare(budget)?;
    let patch: BTreeSet<_> = chosen
        .iter()
        .flat_map(|&f| ctx.corners(f).iter().map(|&v| v as usize))
        .collect();
    let faces: BTreeSet<_> = patch
        .iter()
        .flat_map(|&v| ctx.mesh.vertex_face_rows(v).iter().map(|&f| f as usize))
        .collect();
    let edges: BTreeSet<_> = patch
        .iter()
        .flat_map(|&v| ctx.mesh.vertex_edge_rows(v).iter().map(|&e| e as usize))
        .chain(
            faces
                .iter()
                .flat_map(|&f| ctx.face_edges(f).iter().map(|&e| e as usize)),
        )
        .collect();
    let vertices: BTreeSet<_> = edges
        .iter()
        .flat_map(|&e| ctx.ends(e))
        .chain(
            faces
                .iter()
                .flat_map(|&f| ctx.corners(f).iter().map(|&v| v as usize)),
        )
        .collect();
    let vertex_rows: HashMap<_, _> = vertices
        .iter()
        .enumerate()
        .map(|(i, &v)| (v, i as i32))
        .collect();
    let edge_rows: HashMap<_, _> = edges
        .iter()
        .enumerate()
        .map(|(i, &e)| (e, i as i32))
        .collect();
    let mut offsets = vec![0];
    let mut corners = Vec::new();
    let mut corner_edges = Vec::new();
    for &f in &faces {
        budget.check()?;
        corners.extend(ctx.corners(f).iter().map(|&v| vertex_rows[&(v as usize)]));
        corner_edges.extend(ctx.face_edges(f).iter().map(|&e| edge_rows[&(e as usize)]));
        offsets.push(corners.len() as i32);
    }
    let mesh = MeshInput::from_owned(
        vertices.iter().flat_map(|&v| ctx.point(v)).collect(),
        edges
            .iter()
            .flat_map(|&e| ctx.ends(e).map(|v| vertex_rows[&v]))
            .collect(),
        offsets,
        corners,
        corner_edges,
    )
    .map_err(|_| Error::Invalid("Invalid local completed-quality source"))?;
    let patch_edges: BTreeSet<_> = chosen
        .iter()
        .flat_map(|&f| ctx.face_edges(f).iter().map(|&e| e as usize))
        .collect();
    let hidden = &ctx.flags.hidden;
    let flags = crate::domains::FlagColumns {
        hidden: crate::domains::Domains {
            vertices: vertices.iter().map(|&v| hidden.vertices[v]).collect(),
            edges: edges.iter().map(|&e| hidden.edges[e]).collect(),
            faces: faces.iter().map(|&f| hidden.faces[f]).collect(),
        },
        selected: crate::domains::Domains {
            vertices: vertices
                .iter()
                .map(|&v| ctx.flags.selected.vertices[v])
                .collect(),
            edges: edges
                .iter()
                .map(|&e| u8::from(patch_edges.contains(&e)))
                .collect(),
            faces: faces.iter().map(|f| u8::from(chosen.contains(f))).collect(),
        },
    };
    Ok(RegionContext::new(&mesh, flags, budget)?)
}

pub fn measure(
    ctx: &RegionContext,
    chosen: Vec<usize>,
    seconds: Option<f64>,
) -> Result<Quality, Problem> {
    let budget = Budget::start(seconds);
    let flags = Flags {
        vertices: &ctx.flags.hidden.vertices,
        edges: &ctx.flags.hidden.edges,
        faces: &ctx.flags.hidden.faces,
    };
    if let Some(quality) = result_quality::measure(&ctx.mesh, chosen.clone(), &flags, seconds)? {
        return Ok(quality);
    }
    let local = crop(ctx, &chosen.into_iter().collect(), &budget)?;
    let bands = bands::selected(&local, &budget, true)?.bands;
    let is_band = bands.is_some();
    let regions = if let Some(bands) = bands {
        bands
    } else {
        selection::selected(&local, true, true, false, &budget)?
            .into_iter()
            .map(|crate::region_context::route::Region { ring, faces }| {
                crate::region_context::route::Band {
                    rims: vec![ring],
                    faces,
                }
            })
            .collect()
    };
    let flags = Flags {
        vertices: &local.flags.hidden.vertices,
        edges: &local.flags.hidden.edges,
        faces: &local.flags.hidden.faces,
    };
    Ok(result_quality::score(
        &local.mesh,
        regions,
        &flags,
        is_band,
        &budget,
    )?)
}
