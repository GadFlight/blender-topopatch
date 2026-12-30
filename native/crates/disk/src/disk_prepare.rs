// SPDX-License-Identifier: CC0-1.0
//! Disk preparation from a selection: source checks, the retained graph, and the surface rows
//! or inset the disk is prepared with.
use crate::Position;
use crate::disk_input::{DiskInput, InsetRequest, RowRequest, SlottedRows, check};
use crate::surface_rows;
use crate::{
    budget::Budget,
    errors::{Error, Fault},
    region_context::{Problem, RegionContext},
    work_queue::Expanded,
};
use std::collections::{BTreeSet, HashSet};

#[allow(clippy::too_many_arguments)]
pub fn prepare(
    ctx: &RegionContext,
    ring: Vec<usize>,
    faces: HashSet<usize>,
    positions: Vec<Position>,
    masks: Vec<u8>,
    direct_allowed: bool,
    selected: Option<HashSet<usize>>,
    seconds: Option<f64>,
    seam_axes: &[usize],
) -> Result<DiskInput, Fault> {
    Ok(prepare_owned(
        ctx,
        ring,
        faces,
        positions,
        masks,
        direct_allowed,
        selected,
        seconds,
        true,
        seam_axes,
        None,
        false,
        None,
        false,
    )?)
}

#[allow(clippy::too_many_arguments)]
pub fn prepare_owned(
    ctx: &RegionContext,
    ring: Vec<usize>,
    faces: HashSet<usize>,
    positions: Vec<Position>,
    masks: Vec<u8>,
    direct_allowed: bool,
    selected: Option<HashSet<usize>>,
    seconds: Option<f64>,
    intent: bool,
    seam_axes: &[usize],
    rows: Option<SlottedRows>,
    material_parent: bool,
    inset: Option<InsetRequest>,
    defer_rows: bool,
) -> Result<DiskInput, Problem> {
    if !crate::budget::valid_seconds(seconds)
        || ring.len() < 3
        || ring.iter().any(|&v| v >= ctx.flags.hidden.vertices.len())
        || ring.iter().copied().collect::<HashSet<_>>().len() != ring.len()
        || faces.iter().any(|&f| f >= ctx.flags.hidden.faces.len())
        || selected
            .as_ref()
            .is_some_and(|s| s.iter().any(|&f| f >= ctx.flags.hidden.faces.len()))
        || masks.iter().any(|&m| !(1..=7).contains(&m))
        || masks.iter().copied().collect::<HashSet<_>>().len() != masks.len()
        || seam_axes.iter().any(|&axis| axis >= 3)
    {
        return Err(Error::Invalid("Invalid disk source input").into());
    }
    let budget = Budget::start(seconds);
    let source = ctx.with_mesh(&ctx.mesh.updated(&positions)?)?;
    source.prepare(&budget)?;
    let faces: BTreeSet<_> = faces.into_iter().collect();
    let facts = source.facts(&faces, &budget)?;
    let interior: BTreeSet<_> = facts
        .vertices
        .difference(&ring.iter().copied().collect())
        .copied()
        .collect();
    let border: Vec<_> = ring.iter().map(|&v| source.point(v)).collect();
    let crate::circle_relax::Plane { center, normal } = if inset.is_some()
        && faces.iter().all(|&f| {
            selected
                .as_ref()
                .map_or(source.flags.selected.faces[f] != 0, |selection| {
                    selection.contains(&f)
                })
        }) {
        crate::circle_relax::Plane {
            center: crate::vector::mean(border.iter().copied()),
            normal: [0.; 3],
        }
    } else {
        crate::circle_relax::raw_plane(&border, &ring)?
    };
    if intent && !faces.is_empty() {
        check(
            &source,
            &ring,
            &faces,
            &interior,
            normal,
            selected.as_ref(),
            &budget,
        )?;
    }
    let mut direct = None;
    // A single quad needs no surface samples. Validate it first.
    if direct_allowed && ring.len() == 4 && !faces.is_empty() {
        let cycles = crate::validation::checked_faces_owned(
            &border,
            vec![vec![0, 1, 2, 3]],
            Some(normal),
            &budget,
        )?;
        if let Some(cycles) = cycles
            && crate::work_queue::preserves_seam(
                &border,
                &cycles,
                seam_axes,
                crate::reflection::MIRROR_DISTANCE,
            )
        {
            let candidate = Expanded::mapped(4, border.clone(), cycles);
            match crate::circle_construction::correspondence(&candidate, &masks, &budget, false) {
                Ok(_) => direct = Some(candidate),
                Err(Error::Solve { .. }) => (),
                Err(error) => return Err(error.into()),
            }
        }
    }
    let mut barriers = BTreeSet::new();
    for i in 0..ring.len() {
        for &e in source.mesh.topology.vertex_edges().at(ring[i]) {
            if source
                .ends(e as usize)
                .contains(&ring[(i + 1) % ring.len()])
            {
                barriers.insert(e as usize);
            }
        }
    }
    let donors: Vec<_> = if faces.is_empty() {
        barriers
            .iter()
            .flat_map(|&e| source.linked(e).iter().map(|&f| f as usize))
            .collect::<BTreeSet<_>>()
            .into_iter()
            .collect()
    } else {
        faces.iter().copied().collect()
    };
    let donor_vertices = donors
        .iter()
        .flat_map(|&f| source.corners(f).iter().map(|&v| v as usize))
        .collect::<BTreeSet<_>>()
        .into_iter()
        .collect();
    let mut disk = DiskInput {
        source: std::sync::Arc::new(source),
        ring,
        faces,
        vertices: facts.vertices,
        edges: facts.edges,
        complete_rim: barriers == facts.boundary && barriers.len() == border.len(),
        barriers,
        interior,
        donors,
        donor_vertices,
        center,
        normal,
        rows: None,
        row_probe: None,
        fitted_loops: None,
        direct,
    };
    if defer_rows {
        return Ok(disk);
    }
    // The refusal below reports the row planner's own failure. A caller that asked it
    // for nothing decides for itself.
    let asked = rows.is_some() || inset.is_some();
    if let Some(InsetRequest {
        grid,
        loops,
        allow_tris,
    }) = inset
    {
        let crate::row_source::Inset {
            layout,
            loops: count,
        } = crate::row_source::inset(&disk, grid, loops, &masks, seam_axes, allow_tris, &budget)?;
        disk.rows = Some(layout);
        disk.fitted_loops = Some(count);
        return Ok(disk);
    }
    if let Some(SlottedRows { slots, request }) = rows {
        let RowRequest { factor, spacing } = request;
        if (!slots.is_empty() && slots.len() != disk.faces.len())
            || factor.is_some_and(|v| !v.is_finite() || v <= 0.)
            || spacing == 0
        {
            return Err(Error::Invalid("Invalid surface row request").into());
        }
        if !disk.faces.is_empty() && disk.direct.is_none() {
            disk.row_probe = Some(request);
            disk.rows =
                surface_rows::build(&disk, &slots, &masks, seam_axes, factor, spacing, &budget)?
                    .map(|rows| rows.layout);
            if disk.rows.is_some() {
                return Ok(disk);
            }
        }
    }
    if asked && intent && !material_parent && !disk.faces.is_empty() && disk.direct.is_none() {
        return Err(Error::Solve { message: "The 3D planner could not fit this Original Surface patch. Please report this as a bug.", reasons: 0 }.into());
    }
    if !material_parent {
        disk.normal =
            crate::circle_relax::accepted_normal(&border, normal, &disk.ring, &masks, &budget)?;
    }
    check(
        &disk.source,
        &disk.ring,
        &disk.faces,
        &disk.interior,
        disk.normal,
        selected.as_ref(),
        &budget,
    )?;
    Ok(disk)
}
