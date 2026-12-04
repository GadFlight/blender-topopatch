//! Reflected replacement/removal records from a retained target neighborhood.
use crate::PointTuple64;
use crate::{
    budget::Budget,
    errors::Error,
    vector::{edge, mathutils_length, sub},
    virtual_graph::Graph,
};
use std::collections::{BTreeMap, BTreeSet};
pub(crate) type Source = (usize, Vec<PointTuple64>, Vec<Vec<usize>>);
pub(crate) type Metadata = (
    Vec<i64>,
    Vec<i64>,
    Vec<i64>,
    Vec<i64>,
    Vec<(i64, usize)>,
    Vec<(i64, bool)>,
);
pub(crate) type Plan = (
    Vec<PointTuple64>,
    Vec<Vec<usize>>,
    Vec<i64>,
    Vec<i64>,
    Vec<i64>,
    Vec<i64>,
    Vec<(i64, usize)>,
    Vec<(i64, bool)>,
);

pub(crate) fn reflected(
    source: Source,
    target: &Graph,
    region: BTreeSet<i64>,
    mask: u8,
    tolerance: f64,
    budget: &Budget,
) -> Result<Plan, Error> {
    let (count, source_points, mut faces) = source;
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
                return Err(Error::Solve(
                    "Fixed mirrored boundaries do not agree in position. Topology Mirror cannot move Topopatch's fixed boundary.",
                    0,
                ));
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
        .filter_map(|(i, key)| region.contains(key).then_some(i))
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
            incidence.entry(edge(a, b)).or_default().push((i, a));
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
        return Err(Error::Solve(
            "The mirrored interior has attachments outside its patch.",
            0,
        ));
    }
    let barriers: BTreeSet<_> = (0..count).map(|i| edge(i, (i + 1) % count)).collect();
    let indices: BTreeMap<_, _> = target
        .edges
        .iter()
        .enumerate()
        .map(|(i, &(a, b))| (edge(a, b), i))
        .collect();
    if barriers.iter().any(|e| !indices.contains_key(e)) {
        return Err(Error::Solve("The mirrored boundary is missing an edge.", 0));
    }
    let mut counts = Vec::new();
    let mut winding = Vec::new();
    let mut donors = region.clone();
    for e in &barriers {
        budget.check()?;
        let i = indices[e];
        let linked = incidence.get(e).map(Vec::as_slice).unwrap_or(&[]);
        let old: Vec<_> = linked
            .iter()
            .filter(|(f, _)| selected.contains(f))
            .collect();
        let outside: Vec<_> = linked
            .iter()
            .filter(|(f, _)| !selected.contains(f))
            .collect();
        counts.push((target.edge_keys[i], outside.len() + 1));
        if old.len() == 1 {
            winding.push((target.edge_keys[i], old[0].1 == target.edges[i].0));
        } else if old.is_empty() && outside.len() == 1 {
            winding.push((target.edge_keys[i], outside[0].1 != target.edges[i].0));
        }
        if region.is_empty() {
            donors.extend(outside.iter().map(|&&(f, _)| target.face_keys[f]));
        }
    }
    let deleted: BTreeSet<_> = incidence
        .iter()
        .filter_map(|(&e, linked)| {
            (!barriers.contains(&e) && linked.iter().any(|(f, _)| selected.contains(f)))
                .then_some(e)
        })
        .collect();
    if deleted
        .iter()
        .any(|e| incidence[e].iter().any(|(f, _)| !selected.contains(f)))
    {
        return Err(Error::Solve(
            "The mirrored interior has edges shared with faces outside its patch.",
            0,
        ));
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
        return Err(Error::Solve(
            "The mirrored replacement did not join its boundary correctly.",
            0,
        ));
    }
    let directions: BTreeMap<_, _> = winding.iter().copied().collect();
    for e in &barriers {
        let i = indices[e];
        if directions
            .get(&target.edge_keys[i])
            .is_some_and(|&forward| (proposed[e][0] == target.edges[i].0) != forward)
        {
            return Err(Error::Solve(
                "The mirrored replacement conflicts with boundary winding.",
                0,
            ));
        }
    }
    let mut vertices: Vec<_> = inside.into_iter().map(|i| target.vertex_keys[i]).collect();
    vertices.sort();
    let mut edges: Vec<_> = deleted
        .into_iter()
        .map(|e| target.edge_keys[indices[&e]])
        .collect();
    edges.sort();
    counts.sort();
    winding.sort();
    budget.check()?;
    Ok((
        points,
        faces,
        vertices,
        edges,
        region.into_iter().collect(),
        donors.into_iter().collect(),
        counts,
        winding,
    ))
}
