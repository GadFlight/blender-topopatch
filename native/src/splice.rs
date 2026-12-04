//! Compact source domains and append complete replacement patches in one owned phase.
use crate::{Point, errors::Error, mesh_input::MeshInput, vector::edge};
use pyo3::prelude::*;
use std::collections::{HashMap, HashSet};
use std::sync::Arc;

pub(crate) fn from_patch(points: Vec<Point>, faces: Vec<Vec<usize>>) -> Result<MeshInput, Error> {
    if points.len() > i32::MAX as usize
        || faces
            .iter()
            .any(|f| f.len() < 3 || f.iter().any(|&v| v >= points.len()))
    {
        return Err(Error::Invalid("Invalid completed patch topology"));
    }
    let mut lookup = HashMap::new();
    let mut edges = Vec::new();
    let mut offsets = vec![0];
    let mut corners = Vec::new();
    let mut corner_edges = Vec::new();
    for face in faces {
        for i in 0..face.len() {
            let (a, b) = (face[(i + face.len() - 1) % face.len()], face[i]);
            lookup.entry(edge(a, b)).or_insert_with(|| {
                let row = edges.len() / 2;
                edges.extend([a as i32, b as i32]);
                row as i32
            });
        }
        for i in 0..face.len() {
            corners.push(face[i] as i32);
            corner_edges.push(lookup[&edge(face[i], face[(i + 1) % face.len()])]);
        }
        if corners.len() > i32::MAX as usize || edges.len() / 2 > i32::MAX as usize {
            return Err(Error::Invalid("Completed patch exceeds row capacity"));
        }
        offsets.push(corners.len() as i32);
    }
    MeshInput::from_owned(
        points.into_iter().flatten().collect(),
        edges,
        offsets,
        corners,
        corner_edges,
    )
    .map_err(|_| Error::Invalid("Invalid completed patch geometry"))
}

pub(crate) type Edit = (
    Vec<usize>,
    Vec<usize>,
    Vec<usize>,
    Vec<usize>,
    (usize, Vec<Point>, Vec<Vec<usize>>),
    bool,
);
pub(crate) type InputEdit = (
    Vec<usize>,
    Vec<usize>,
    Vec<usize>,
    Vec<usize>,
    Py<PyAny>,
    bool,
);

pub(crate) fn read_edits(py: Python<'_>, edits: Vec<InputEdit>) -> PyResult<Vec<Edit>> {
    edits
        .into_iter()
        .map(|(ring, faces, edges, vertices, layout, selected)| {
            let layout = layout.bind(py);
            let input = if let Ok(owned) = layout.cast::<crate::work_queue::Expanded>() {
                owned.borrow().input.as_ref().clone()
            } else {
                layout.extract::<(usize, Vec<Point>, Vec<Vec<usize>>)>()?
            };
            Ok((ring, faces, edges, vertices, input, selected))
        })
        .collect()
}
pub(crate) struct Composed {
    pub source: Arc<crate::mesh_input::Topology>,
    pub rings: Vec<Vec<usize>>,
    pub mesh: MeshInput,
    pub flags: Vec<Vec<u8>>,
    pub maps: Vec<Vec<i32>>,
    pub vertices: Vec<Vec<i32>>,
    pub faces: Vec<Vec<i32>>,
}

/// The `[first, end)` runs of kept rows, in order.
fn runs(keep: &[bool]) -> Vec<(usize, usize)> {
    let mut result = Vec::new();
    let mut row = 0;
    while row < keep.len() {
        if !keep[row] {
            row += 1;
            continue;
        }
        let first = row;
        while row < keep.len() && keep[row] {
            row += 1;
        }
        result.push((first, row));
    }
    result
}

fn remap(keep: &[bool]) -> Vec<i32> {
    let mut next = 0;
    keep.iter()
        .map(|&on| {
            if on {
                let row = next;
                next += 1;
                row
            } else {
                -1
            }
        })
        .collect()
}

pub(crate) fn compose_shared(
    source: &MeshInput,
    edits: Vec<Edit>,
    coordinates: Vec<(usize, Point)>,
    flags: Vec<&[u8]>,
) -> Result<Composed, Error> {
    let t = &source.topology;
    let rings = edits.iter().map(|e| e.0.clone()).collect();
    let counts = [
        source.positions.len() / 3,
        t.edges.len() / 2,
        t.offsets.len() - 1,
    ];
    if flags.len() != 6
        || flags
            .iter()
            .enumerate()
            .any(|(i, row)| row.len() != counts[i / 2])
    {
        return Err(Error::Invalid("Invalid composed source flags"));
    }
    if edits.is_empty() {
        return coordinate_phase(
            source,
            coordinates,
            flags.into_iter().map(<[u8]>::to_vec).collect(),
        );
    }
    let mut keep: Vec<Vec<bool>> = counts.iter().map(|&n| vec![true; n]).collect();
    let mut boundary_vertices = vec![false; counts[0]];
    for (ring, faces, edges, vertices, (boundary, points, polygons), _) in &edits {
        if ring.len() < 3
            || ring.len() != *boundary
            || points.len() < *boundary
            || ring.iter().any(|&v| v >= counts[0])
            || ring.iter().collect::<HashSet<_>>().len() != ring.len()
            || points.iter().flatten().any(|x| !x.is_finite())
            || polygons
                .iter()
                .any(|f| f.len() < 3 || f.iter().any(|&v| v >= points.len()))
        {
            return Err(Error::Invalid(
                "Replacement has an invalid boundary or layout",
            ));
        }
        for &v in ring {
            boundary_vertices[v] = true;
        }
        for (domain, rows) in [(0, vertices), (1, edges), (2, faces)] {
            for &row in rows {
                if row >= counts[domain] || domain == 2 && !keep[domain][row] {
                    return Err(Error::Invalid(
                        "Replacement regions overlap or exceed source rows",
                    ));
                }
                keep[domain][row] = false;
            }
        }
    }
    let vertex_rows = remap(&keep[0]);
    let edge_rows = remap(&keep[1]);
    let face_rows = remap(&keep[2]);
    // Retained rows come in long runs on a large mesh: copy each run as a slice.
    let retained: Vec<_> = keep.iter().map(|on| runs(on)).collect();
    let mut positions: Vec<f32> = Vec::with_capacity(source.positions.len());
    for &(first, end) in &retained[0] {
        positions.extend_from_slice(&source.positions[3 * first..3 * end]);
    }
    for (v, p) in coordinates {
        if v >= counts[0] || p.iter().any(|x| !x.is_finite()) {
            return Err(Error::Invalid("Invalid composed source position"));
        }
        if vertex_rows[v] >= 0 {
            let row = vertex_rows[v] as usize;
            positions[3 * row..3 * row + 3].copy_from_slice(&p);
        }
    }
    // Retained rows dominate a local edit on a large mesh; growing these by doubling
    // copied them several times over.
    let mut endpoints = Vec::with_capacity(t.edges.len());
    let mut corners = Vec::with_capacity(t.corners.len());
    let mut corner_edges = Vec::with_capacity(t.corners.len());
    let mut offsets = Vec::with_capacity(counts[2] + 1);
    offsets.push(0);
    let mut output_flags: Vec<Vec<u8>> = flags
        .iter()
        .enumerate()
        .map(|(i, values)| {
            let mut kept = Vec::with_capacity(values.len());
            for &(first, end) in &retained[i / 2] {
                kept.extend_from_slice(&values[first..end]);
            }
            kept
        })
        .collect();
    let mut lookup = HashMap::new();
    for (e, &[a, b]) in t.edges.as_chunks::<2>().0.iter().enumerate() {
        if !keep[1][e] {
            continue;
        }
        let (a, b) = (a as usize, b as usize);
        let (x, y) = (vertex_rows[a], vertex_rows[b]);
        if x < 0 || y < 0 {
            return Err(Error::Invalid("Replacement removes an exterior attachment"));
        }
        if boundary_vertices[a] && boundary_vertices[b] {
            lookup.insert(edge(x as usize, y as usize), edge_rows[e]);
        }
        endpoints.extend([x, y]);
    }
    for &(first, f) in &retained[2] {
        let (start, end) = (t.offsets[first] as usize, t.offsets[f] as usize);
        let shift = corners.len() as i32 - t.offsets[first];
        corners.extend(
            t.corners[start..end]
                .iter()
                .map(|&v| vertex_rows[v as usize]),
        );
        corner_edges.extend(
            t.corner_edges[start..end]
                .iter()
                .map(|&e| edge_rows[e as usize]),
        );
        offsets.extend(t.offsets[first + 1..=f].iter().map(|&o| o + shift));
    }
    if corners.iter().chain(&corner_edges).any(|&row| row < 0) {
        return Err(Error::Invalid("Replacement removes an exterior attachment"));
    }
    let mut originals: Vec<_> = retained[0]
        .iter()
        .flat_map(|&(first, end)| first as i32..end as i32)
        .collect();
    // Retained faces come from the validated source through order-preserving row maps,
    // so only the appended faces need the corner/edge consistency check.
    let first_new_face = offsets.len() - 1;
    let mut new_vertices = Vec::new();
    let mut new_faces = Vec::new();
    for (ring, _, _, _, (_, points, polygons), selected) in edits {
        let boundary: Vec<_> = ring.iter().map(|&v| vertex_rows[v]).collect();
        if boundary.iter().any(|&v| v < 0) {
            return Err(Error::Invalid(
                "Replacement has an invalid surviving boundary",
            ));
        }
        let start = positions.len() / 3;
        let added = points.len() - boundary.len();
        if start + added > i32::MAX as usize {
            return Err(Error::Invalid("Composed mesh exceeds vertex row capacity"));
        }
        let created: Vec<_> = (start..start + added).map(|v| v as i32).collect();
        let rows: Vec<_> = boundary.iter().chain(&created).copied().collect();
        for (&v, p) in boundary.iter().zip(&points) {
            positions[3 * v as usize..3 * v as usize + 3].copy_from_slice(p);
        }
        positions.extend(points[boundary.len()..].iter().flatten());
        originals.extend(std::iter::repeat_n(-1, added));
        for flags in &mut output_flags[..2] {
            flags.resize(start + added, 0);
        }
        new_vertices.push(created);
        let first = offsets.len() - 1;
        for polygon in polygons {
            let face: Vec<_> = polygon.iter().map(|&v| rows[v]).collect();
            for i in 0..face.len() {
                let (a, b) = (face[(i + face.len() - 1) % face.len()], face[i]);
                lookup
                    .entry(edge(a as usize, b as usize))
                    .or_insert_with(|| {
                        let row = endpoints.len() / 2;
                        endpoints.extend([a, b]);
                        row as i32
                    });
            }
            for i in 0..face.len() {
                corners.push(face[i]);
                corner_edges
                    .push(lookup[&edge(face[i] as usize, face[(i + 1) % face.len()] as usize)]);
            }
            if corners.len() > i32::MAX as usize || endpoints.len() / 2 > i32::MAX as usize {
                return Err(Error::Invalid(
                    "Composed mesh exceeds topology row capacity",
                ));
            }
            offsets.push(corners.len() as i32);
            output_flags[4].push(0);
            output_flags[5].push(u8::from(selected));
        }
        new_faces.push((first..offsets.len() - 1).map(|f| f as i32).collect());
    }
    for flags in &mut output_flags[2..4] {
        flags.resize(endpoints.len() / 2, 0);
    }
    for f in 0..offsets.len() - 1 {
        if output_flags[5][f] != 0 {
            for c in offsets[f] as usize..offsets[f + 1] as usize {
                output_flags[1][corners[c] as usize] = 1;
                output_flags[3][corner_edges[c] as usize] = 1;
            }
        }
    }
    let mesh = MeshInput::from_composed(
        positions,
        endpoints,
        offsets,
        corners,
        corner_edges,
        first_new_face,
    )?;
    Ok(Composed {
        source: source.topology.clone(),
        rings,
        mesh,
        flags: output_flags,
        maps: vec![originals, vertex_rows, face_rows],
        vertices: new_vertices,
        faces: new_faces,
    })
}

fn coordinate_phase(
    source: &MeshInput,
    coordinates: Vec<(usize, Point)>,
    mut flags: Vec<Vec<u8>>,
) -> Result<Composed, Error> {
    let count = source.positions.len() / 3;
    let mut changed = None::<Vec<f32>>;
    for (v, p) in coordinates {
        if v >= count || p.iter().any(|x| !x.is_finite()) {
            return Err(Error::Invalid("Invalid composed source position"));
        }
        let current = changed.as_ref().unwrap_or(&source.positions);
        if (0..3).any(|a| current[3 * v + a].to_bits() != p[a].to_bits()) {
            let values = changed.get_or_insert_with(|| source.positions.as_ref().clone());
            values[3 * v..3 * v + 3].copy_from_slice(&p);
        }
    }
    let t = &source.topology;
    for f in 0..t.offsets.len() - 1 {
        if flags[5][f] != 0 {
            for c in t.face_range(f) {
                flags[1][t.corners[c] as usize] = 1;
                flags[3][t.corner_edges[c] as usize] = 1;
            }
        }
    }
    let mesh = MeshInput {
        positions: changed
            .map(Arc::new)
            .unwrap_or_else(|| source.positions.clone()),
        topology: source.topology.clone(),
    };
    let vertices: Vec<_> = (0..count).map(|v| v as i32).collect();
    let faces = (0..t.offsets.len() - 1).map(|f| f as i32).collect();
    Ok(Composed {
        source: source.topology.clone(),
        rings: Vec::new(),
        mesh,
        flags,
        maps: vec![vertices.clone(), vertices, faces],
        vertices: Vec::new(),
        faces: Vec::new(),
    })
}
