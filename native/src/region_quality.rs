//! Completed quality over retained source geometry, including local band and hole domains.
use super::{Problem, RegionContext, bands, selection};
use crate::{
    budget::Budget,
    errors::Error,
    mesh_input::MeshInput,
    result_quality::{self, Flags, Quality},
};
use std::collections::{BTreeSet, HashMap};

/// A source candidate keeps the existing winding, diagonals and coordinates.
pub(super) fn eligible_quads(
    ctx: &RegionContext,
    faces: Vec<usize>,
    selected: bool,
    budget: &Budget,
) -> Result<bool, Problem> {
    let mut points = Vec::new();
    let mut rows = HashMap::new();
    let mut polygons = Vec::with_capacity(faces.len());
    for f in faces {
        budget.check()?;
        if f >= ctx.flags.selected_faces.len() {
            return Err(Error::Invalid("Invalid source candidate face").into());
        }
        let vs = ctx.corners(f);
        if vs.len() != 4 || selected && ctx.flags.selected_faces[f] == 0 {
            return Ok(false);
        }
        let face: Vec<_> = vs
            .iter()
            .map(|&id| {
                *rows.entry(id).or_insert_with(|| {
                    points.push(ctx.point(id as usize));
                    points.len() - 1
                })
            })
            .collect();
        if !crate::face_checks::valid_indexed(&points, &face) {
            return Ok(false);
        }
        polygons.push(face);
    }
    ctx.require_visible(rows.keys().map(|&v| v as usize), budget)?;
    Ok(!polygons.is_empty() && crate::band_intersection::valid(&points, &polygons, budget)?)
}

/// A source can compete with a symmetric replacement only if keeping it respects
/// the same mapped geometry and winding on every image.
pub(super) fn mirrored_source(
    ctx: &RegionContext,
    faces: &BTreeSet<usize>,
    maps: &crate::source_constraints::Maps,
    axes: &[usize],
    budget: &Budget,
) -> Result<bool, Error> {
    let cycle = |mut rows: Vec<usize>| {
        if let Some(first) = (0..rows.len()).min_by_key(|&i| rows[i]) {
            rows.rotate_left(first);
        }
        rows
    };
    let cycles: BTreeSet<_> = faces
        .iter()
        .map(|&f| cycle(ctx.corners(f).iter().map(|&v| v as usize).collect()))
        .collect();
    let tolerance = crate::reflection::MIRROR_DISTANCE;
    for vertices in &cycles {
        budget.check()?;
        if axes.iter().any(|&axis| {
            vertices
                .iter()
                .any(|&v| f64::from(ctx.point(v)[axis]) < -tolerance)
                && vertices
                    .iter()
                    .any(|&v| f64::from(ctx.point(v)[axis]) > tolerance)
        }) {
            return Ok(false);
        }
        for (axis, map) in maps.iter() {
            let mut reflected = Vec::with_capacity(vertices.len());
            for &v in vertices.iter().rev() {
                let Ok(other) = usize::try_from(map[v]) else {
                    return Ok(false);
                };
                let mut expected = ctx.point(v);
                expected[*axis] = -expected[*axis];
                let distance: f64 = expected
                    .into_iter()
                    .zip(ctx.point(other))
                    .map(|(a, b)| (f64::from(a) - f64::from(b)).powi(2))
                    .sum();
                if distance > tolerance * tolerance {
                    return Ok(false);
                }
                reflected.push(other);
            }
            if !cycles.contains(&cycle(reflected)) {
                return Ok(false);
            }
        }
    }
    Ok(true)
}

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
    let flags = vec![
        vertices
            .iter()
            .map(|&v| ctx.flags.hidden_vertices[v])
            .collect(),
        edges.iter().map(|&e| ctx.flags.hidden_edges[e]).collect(),
        faces.iter().map(|&f| ctx.flags.hidden_faces[f]).collect(),
        vertices
            .iter()
            .map(|&v| ctx.flags.selected_vertices[v])
            .collect(),
        edges.iter().map(|&e| ctx.flags.selected_edges[e]).collect(),
        faces.iter().map(|f| u8::from(chosen.contains(f))).collect(),
    ];
    Ok(RegionContext::new(&mesh, flags, budget)?)
}

pub(super) fn measure(
    ctx: &RegionContext,
    chosen: Vec<usize>,
    seconds: Option<f64>,
) -> Result<Quality, Problem> {
    let budget = Budget::start(seconds);
    let flags = Flags {
        vertices: &ctx.flags.hidden_vertices,
        edges: &ctx.flags.hidden_edges,
        faces: &ctx.flags.hidden_faces,
    };
    if let Some(quality) = result_quality::measure(&ctx.mesh, chosen.clone(), &flags, seconds)? {
        return Ok(quality);
    }
    let local = crop(ctx, &chosen.into_iter().collect(), &budget)?;
    let bands = bands::selected(&local, &budget)?;
    let is_band = bands.is_some();
    let regions = if let Some(bands) = bands {
        bands
    } else {
        selection::selected(&local, true, false, &budget)?
            .into_iter()
            .map(|(r, f)| (vec![r], f))
            .collect()
    };
    let flags = Flags {
        vertices: &local.flags.hidden_vertices,
        edges: &local.flags.hidden_edges,
        faces: &local.flags.hidden_faces,
    };
    Ok(result_quality::score(
        &local.mesh,
        regions,
        &flags,
        is_band,
        &budget,
    )?)
}

pub(super) fn grid_quality(
    ctx: &super::RegionContext,
    components: Vec<(Vec<usize>, Vec<usize>)>,
) -> Result<f64, crate::errors::Error> {
    use crate::errors::Error;
    if components.is_empty() {
        return Err(Error::Invalid(
            "No completed Grid patch is available for quality comparison",
        ));
    }
    let count = components.len();
    let mut total = 0.;
    for (mut vertices, faces) in components {
        if vertices
            .iter()
            .any(|&v| v >= ctx.flags.hidden_vertices.len())
            || faces.iter().any(|&f| f >= ctx.flags.hidden_faces.len())
        {
            return Err(Error::Invalid("Invalid Grid quality rows"));
        }
        let boundary = vertices.len();
        let rim: std::collections::BTreeSet<_> = vertices.iter().copied().collect();
        let inner: std::collections::BTreeSet<_> = faces
            .iter()
            .flat_map(|&f| ctx.corners(f))
            .map(|&v| v as usize)
            .filter(|v| !rim.contains(v))
            .collect();
        vertices.extend(inner);
        let rows: std::collections::HashMap<_, _> = vertices
            .iter()
            .enumerate()
            .map(|(row, &v)| (v, row))
            .collect();
        let points: Vec<_> = vertices.iter().map(|&v| ctx.point(v)).collect();
        let polygons: Vec<_> = faces
            .iter()
            .map(|&f| {
                ctx.corners(f)
                    .iter()
                    .map(|&v| rows[&(v as usize)])
                    .collect()
            })
            .collect();
        total += crate::rim_quality::layout_quality(&points, &polygons, boundary, &|| Ok(()))?;
    }
    Ok(total / count as f64)
}
