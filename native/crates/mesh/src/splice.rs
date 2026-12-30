// SPDX-License-Identifier: CC0-1.0
//! Compact source domains and append complete replacement patches in one owned phase.
use crate::Position;
use crate::{
    Point,
    domains::{Domains, FlagColumns},
    errors::Error,
    mesh_input::MeshInput,
    region_context::{KeptRows, SourceRows},
    row_case::{Fate, Provenance},
    vector::edge,
};
use std::collections::{HashMap, HashSet};
use std::sync::Arc;

pub fn from_patch(points: Vec<Point>, faces: Vec<Vec<usize>>) -> Result<MeshInput, Error> {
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

/// One replacement: the source rows it removes and the fill spliced into `ring`.
pub struct Edit {
    pub ring: Vec<usize>,
    pub faces: Vec<usize>,
    pub edges: Vec<usize>,
    pub vertices: Vec<usize>,
    pub fill: crate::fill::Input,
    pub selected: bool,
}

/// How the source and composed rows correspond.
pub struct RowMaps {
    /// Where each composed vertex comes from.
    pub originals: SourceRows,
    /// What became of each source vertex.
    pub vertex_rows: KeptRows,
    /// What became of each source face.
    pub face_rows: KeptRows,
}

pub struct Composed {
    pub source: Arc<crate::mesh_input::Topology>,
    pub rings: Vec<Vec<usize>>,
    pub mesh: MeshInput,
    pub flags: FlagColumns<Vec<u8>>,
    pub maps: RowMaps,
    pub vertices: Vec<Vec<i32>>,
    pub faces: Vec<Vec<i32>>,
}

/// Mark `rows` removed; `exclusive` rows may be removed only once.
fn remove_rows(keep: &mut [bool], rows: &[usize], exclusive: bool) -> Result<(), Error> {
    for &row in rows {
        if row >= keep.len() || exclusive && !keep[row] {
            return Err(Error::Invalid(
                "Replacement regions overlap or exceed source rows",
            ));
        }
        keep[row] = false;
    }
    Ok(())
}

/// The runs of kept rows, in order.
fn runs(keep: &[bool]) -> Vec<std::ops::Range<usize>> {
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
        result.push(first..row);
    }
    result
}

/// The composed row of a source row that a kept edge or face uses.
fn attached(rows: &KeptRows, source: i32) -> Result<i32, Error> {
    match rows.get(source as usize) {
        Fate::Kept(row) => Ok(row as i32),
        Fate::Removed => Err(Error::Invalid("Replacement removes an exterior attachment")),
    }
}

pub fn compose_shared(
    source: &MeshInput,
    edits: Vec<Edit>,
    coordinates: Vec<Position>,
    flags: FlagColumns<&[u8]>,
) -> Result<Composed, Error> {
    let t = &source.topology;
    let rings = edits.iter().map(|e| e.ring.clone()).collect();
    let counts = source.counts();
    let sized = |values: Domains<&[u8]>| {
        values
            .combine(counts, |row, count| row.len() == count)
            .all(|&ok| ok)
    };
    if !sized(flags.hidden) || !sized(flags.selected) {
        return Err(Error::Invalid("Invalid composed source flags"));
    }
    if edits.is_empty() {
        return coordinate_phase(source, coordinates, flags.map(<[u8]>::to_vec));
    }
    let mut keep = counts.map(|n| vec![true; n]);
    let mut boundary_vertices = vec![false; counts.vertices];
    for Edit {
        ring,
        faces,
        edges,
        vertices,
        fill:
            crate::fill::Input {
                boundary,
                points,
                faces: polygons,
            },
        ..
    } in &edits
    {
        if ring.len() < 3
            || ring.len() != *boundary
            || points.len() < *boundary
            || ring.iter().any(|&v| v >= counts.vertices)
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
        remove_rows(&mut keep.vertices, vertices, false)?;
        remove_rows(&mut keep.edges, edges, false)?;
        remove_rows(&mut keep.faces, faces, true)?;
    }
    let vertex_rows = KeptRows::compacted(&keep.vertices);
    let edge_rows = KeptRows::compacted(&keep.edges);
    let face_rows = KeptRows::compacted(&keep.faces);
    // Retained rows come in long runs on a large mesh: copy each run as a slice.
    let retained = keep.as_ref().map(|on| runs(on));
    let mut positions: Vec<f32> = Vec::with_capacity(source.positions.len());
    for run in &retained.vertices {
        positions.extend_from_slice(&source.positions[3 * run.start..3 * run.end]);
    }
    for Position {
        vertex: v,
        point: p,
    } in coordinates
    {
        if v >= counts.vertices || p.iter().any(|x| !x.is_finite()) {
            return Err(Error::Invalid("Invalid composed source position"));
        }
        if let Fate::Kept(row) = vertex_rows.get(v) {
            positions[3 * row..3 * row + 3].copy_from_slice(&p);
        }
    }
    // Retained rows dominate a local edit on a large mesh; growing these by doubling
    // copied them several times over.
    let mut endpoints = Vec::with_capacity(t.edges.len());
    let mut corners = Vec::with_capacity(t.corners.len());
    let mut corner_edges = Vec::with_capacity(t.corners.len());
    let mut offsets = Vec::with_capacity(counts.faces + 1);
    offsets.push(0);
    let kept = |values: Domains<&[u8]>| {
        values.combine(retained.as_ref(), |values, runs| {
            let mut kept = Vec::with_capacity(values.len());
            for run in runs {
                kept.extend_from_slice(&values[run.clone()]);
            }
            kept
        })
    };
    let mut output_flags = FlagColumns {
        hidden: kept(flags.hidden),
        selected: kept(flags.selected),
    };
    let mut lookup = HashMap::new();
    for (e, &[a, b]) in t.edges.as_chunks::<2>().0.iter().enumerate() {
        let Fate::Kept(row) = edge_rows.get(e) else {
            continue;
        };
        let (x, y) = (attached(&vertex_rows, a)?, attached(&vertex_rows, b)?);
        if boundary_vertices[a as usize] && boundary_vertices[b as usize] {
            lookup.insert(edge(x as usize, y as usize), row as i32);
        }
        endpoints.extend([x, y]);
    }
    for &std::ops::Range {
        start: first,
        end: f,
    } in &retained.faces
    {
        let (start, end) = (t.offsets[first] as usize, t.offsets[f] as usize);
        let shift = corners.len() as i32 - t.offsets[first];
        for &v in &t.corners[start..end] {
            corners.push(attached(&vertex_rows, v)?);
        }
        for &e in &t.corner_edges[start..end] {
            corner_edges.push(attached(&edge_rows, e)?);
        }
        offsets.extend(t.offsets[first + 1..=f].iter().map(|&o| o + shift));
    }
    // Retained faces come from the validated source through order-preserving row maps,
    // so only the appended faces need the corner/edge consistency check.
    let first_new_face = offsets.len() - 1;
    let mut new_vertices = Vec::new();
    let mut new_faces = Vec::new();
    for Edit {
        ring,
        fill:
            crate::fill::Input {
                points,
                faces: polygons,
                ..
            },
        selected,
        ..
    } in edits
    {
        let boundary = ring
            .iter()
            .map(|&v| vertex_rows.get(v).kept().map(|row| row as i32))
            .collect::<Option<Vec<_>>>()
            .ok_or(Error::Invalid(
                "Replacement has an invalid surviving boundary",
            ))?;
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
        output_flags.hidden.vertices.resize(start + added, 0);
        output_flags.selected.vertices.resize(start + added, 0);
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
            output_flags.hidden.faces.push(0);
            output_flags.selected.faces.push(u8::from(selected));
        }
        new_faces.push((first..offsets.len() - 1).map(|f| f as i32).collect());
    }
    output_flags.hidden.edges.resize(endpoints.len() / 2, 0);
    output_flags.selected.edges.resize(endpoints.len() / 2, 0);
    let selected = &mut output_flags.selected;
    for f in 0..offsets.len() - 1 {
        if selected.faces[f] != 0 {
            for c in offsets[f] as usize..offsets[f + 1] as usize {
                selected.vertices[corners[c] as usize] = 1;
                selected.edges[corner_edges[c] as usize] = 1;
            }
        }
    }
    let created: usize = new_vertices.iter().map(Vec::len).sum();
    let originals = SourceRows::from_cases(
        retained
            .vertices
            .iter()
            .flat_map(|run| run.clone().map(Provenance::Source))
            .chain(std::iter::repeat_n(Provenance::Created, created)),
    );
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
        maps: RowMaps {
            originals,
            vertex_rows,
            face_rows,
        },
        vertices: new_vertices,
        faces: new_faces,
    })
}

fn coordinate_phase(
    source: &MeshInput,
    coordinates: Vec<Position>,
    mut flags: FlagColumns<Vec<u8>>,
) -> Result<Composed, Error> {
    let count = source.positions.len() / 3;
    let mut changed = None::<Vec<f32>>;
    for Position {
        vertex: v,
        point: p,
    } in coordinates
    {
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
        let selected = &mut flags.selected;
        if selected.faces[f] != 0 {
            for c in t.face_range(f) {
                selected.vertices[t.corners[c] as usize] = 1;
                selected.edges[t.corner_edges[c] as usize] = 1;
            }
        }
    }
    let mesh = MeshInput {
        positions: changed
            .map(Arc::new)
            .unwrap_or_else(|| source.positions.clone()),
        topology: source.topology.clone(),
    };
    Ok(Composed {
        source: source.topology.clone(),
        rings: Vec::new(),
        mesh,
        flags,
        maps: RowMaps {
            originals: SourceRows::identity(count),
            vertex_rows: KeptRows::identity(count),
            face_rows: KeptRows::identity(t.offsets.len() - 1),
        },
        vertices: Vec::new(),
        faces: Vec::new(),
    })
}
