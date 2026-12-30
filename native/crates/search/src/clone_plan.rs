// SPDX-License-Identifier: CC0-1.0
//! Reflected replacement/removal records from a retained target neighborhood.
use crate::PointTuple64;
use crate::{
    budget::Budget,
    errors::Error,
    vector::{edge, mathutils_length, sub},
    virtual_graph::{Graph, captured},
};
use std::collections::{BTreeMap, BTreeSet};
/// The fill to reflect: its rim count, points and faces.
pub struct Source {
    pub boundary: usize,
    pub points: Vec<PointTuple64>,
    pub faces: Vec<Vec<usize>>,
}

/// A reflected replacement: its points and faces, the source vertex, edge and face keys
/// it removes, the donor faces, and each rim edge key with its resulting face count.
pub struct Plan {
    pub points: Vec<PointTuple64>,
    pub faces: Vec<Vec<usize>>,
    pub vertices: Vec<usize>,
    pub edges: Vec<usize>,
    pub region: Vec<usize>,
    pub donors: Vec<usize>,
    /// Rim edge key → its face count after the replacement.
    pub counts: BTreeMap<usize, usize>,
}

/// A target face incident to an edge, and the edge endpoint its winding leaves from.
struct Incident {
    face: usize,
    from: usize,
}

pub fn reflected(
    source: Source,
    target: &Graph,
    region: BTreeSet<usize>,
    mask: u8,
    tolerance: f64,
    budget: &Budget,
) -> Result<Plan, Error> {
    let Source {
        boundary: count,
        points: source_points,
        mut faces,
    } = source;
    if count < 3
        || count > source_points.len()
        || count > target.points.len()
        || target.vertex_keys.len() != target.points.len()
        || mask > 7
        || !tolerance.is_finite()
        || tolerance < 0.
        || faces
            .iter()
            .any(|f| f.len() < 3 || f.iter().any(|&v| v >= source_points.len()))
        || source_points
            .iter()
            .any(|&(x, y, z)| !x.is_finite() || !y.is_finite() || !z.is_finite())
    {
        return Err(Error::Invalid("Invalid reflected replacement input"));
    }
    budget.check()?;
    let mut points = Vec::with_capacity(source_points.len());
    for (i, (x, y, z)) in source_points.into_iter().enumerate() {
        budget.check()?;
        let p = [x as f32, y as f32, z as f32];
        let p: [f32; 3] = std::array::from_fn(|a| if mask & (1 << a) != 0 { -p[a] } else { p[a] });
        if i < count {
            let (x, y, z) = target.points[i];
            if mathutils_length(sub(p, [x as f32, y as f32, z as f32])) > tolerance {
                return Err(Error::Solve {
                    message: "The two patch borders occupy different positions when reflected. Enable Ignore Symmetry to fill the selected side independently.",
                    reasons: 0,
                });
            }
            points.push(target.points[i]);
        } else {
            points.push((p[0] as f64, p[1] as f64, p[2] as f64));
        }
    }
    if !mask.count_ones().is_multiple_of(2) {
        for face in &mut faces {
            face[1..].reverse();
        }
    }
    let selected: BTreeSet<_> = target
        .face_keys
        .iter()
        .enumerate()
        .filter_map(|(i, key)| region.contains(&key.source()?).then_some(i))
        .collect();
    let inside: BTreeSet<_> = selected
        .iter()
        .flat_map(|&i| target.faces[i].iter().copied())
        .filter(|&v| v >= count)
        .collect();
    let mut incidence: BTreeMap<_, Vec<_>> = BTreeMap::new();
    for (i, face) in target.faces.iter().enumerate() {
        budget.check()?;
        for (&a, &b) in face.iter().zip(face.iter().cycle().skip(1)) {
            incidence
                .entry(edge(a, b))
                .or_default()
                .push(Incident { face: i, from: a });
        }
    }
    if target
        .faces
        .iter()
        .enumerate()
        .any(|(i, f)| !selected.contains(&i) && f.iter().any(|v| inside.contains(v)))
        || target.edges.iter().any(|&(a, b)| {
            (inside.contains(&a) || inside.contains(&b)) && !incidence.contains_key(&edge(a, b))
        })
    {
        return Err(Error::Solve {
            message: "The mirrored interior has attachments outside its patch.",
            reasons: 0,
        });
    }
    let barriers: BTreeSet<_> = (0..count).map(|i| edge(i, (i + 1) % count)).collect();
    let indices: BTreeMap<_, _> = target
        .edges
        .iter()
        .enumerate()
        .map(|(i, &(a, b))| (edge(a, b), i))
        .collect();
    if barriers.iter().any(|e| !indices.contains_key(e)) {
        return Err(Error::Solve {
            message: "The mirrored boundary is missing an edge.",
            reasons: 0,
        });
    }
    let mut counts = BTreeMap::new();
    // Whether each rim edge key must run forward (from its first endpoint) in the fill.
    let mut directions = BTreeMap::new();
    let mut donors = region.clone();
    for e in &barriers {
        budget.check()?;
        let i = indices[e];
        let linked = incidence.get(e).map(Vec::as_slice).unwrap_or(&[]);
        let old: Vec<_> = linked
            .iter()
            .filter(|l| selected.contains(&l.face))
            .collect();
        let outside: Vec<_> = linked
            .iter()
            .filter(|l| !selected.contains(&l.face))
            .collect();
        let key = captured(target.edge_keys[i])?;
        counts.insert(key, outside.len() + 1);
        if old.len() == 1 {
            directions.insert(key, old[0].from == target.edges[i].0);
        } else if old.is_empty() && outside.len() == 1 {
            directions.insert(key, outside[0].from != target.edges[i].0);
        }
        if region.is_empty() {
            for l in outside {
                donors.insert(captured(target.face_keys[l.face])?);
            }
        }
    }
    let deleted: BTreeSet<_> = incidence
        .iter()
        .filter_map(|(&e, linked)| {
            (!barriers.contains(&e) && linked.iter().any(|l| selected.contains(&l.face)))
                .then_some(e)
        })
        .collect();
    if deleted
        .iter()
        .any(|e| incidence[e].iter().any(|l| !selected.contains(&l.face)))
    {
        return Err(Error::Solve {
            message: "The mirrored interior has edges shared with faces outside its patch.",
            reasons: 0,
        });
    }
    let mut proposed: BTreeMap<_, Vec<_>> = BTreeMap::new();
    for face in &faces {
        budget.check()?;
        for (&a, &b) in face.iter().zip(face.iter().cycle().skip(1)) {
            proposed.entry(edge(a, b)).or_default().push(a);
        }
    }
    if barriers
        .iter()
        .any(|e| proposed.get(e).is_none_or(|v| v.len() != 1))
    {
        return Err(Error::Solve {
            message: "The mirrored replacement did not join its boundary correctly.",
            reasons: 0,
        });
    }
    for e in &barriers {
        let i = indices[e];
        if directions
            .get(&captured(target.edge_keys[i])?)
            .is_some_and(|&forward| (proposed[e][0] == target.edges[i].0) != forward)
        {
            return Err(Error::Solve {
                message: "The mirrored replacement conflicts with boundary winding.",
                reasons: 0,
            });
        }
    }
    let mut vertices = inside
        .into_iter()
        .map(|i| captured(target.vertex_keys[i]))
        .collect::<Result<Vec<_>, _>>()?;
    vertices.sort();
    let mut edges = deleted
        .into_iter()
        .map(|e| captured(target.edge_keys[indices[&e]]))
        .collect::<Result<Vec<_>, _>>()?;
    edges.sort();
    budget.check()?;
    Ok(Plan {
        points,
        faces,
        vertices,
        edges,
        region: region.into_iter().collect(),
        donors: donors.into_iter().collect(),
        counts,
    })
}
