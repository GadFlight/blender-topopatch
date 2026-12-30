// SPDX-License-Identifier: CC0-1.0
//! Faces that start to cross when vertices move (`crossings.py`).
use crate::{
    Point, Position,
    budget::Budget,
    errors::Error,
    mesh_input::MeshInput,
    region_context::{Problem, RegionContext},
};
use std::collections::BTreeSet;

/// Two faces that cross, by face number.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub struct Crossing {
    pub face: usize,
    pub other: usize,
}

fn corners(mesh: &MeshInput, face: usize) -> impl Iterator<Item = usize> + '_ {
    mesh.topology
        .face_vertices(face)
        .iter()
        .map(|&v| v as usize)
}

/// The pairs that cross at `points` with a face of `active` in them. Faces in `ignored` take
/// no part.
fn crossing_pairs(
    mesh: &MeshInput,
    points: &[Point],
    active: &BTreeSet<usize>,
    ignored: &BTreeSet<usize>,
    budget: &Budget,
) -> Result<BTreeSet<Crossing>, Error> {
    let mut low = [f32::INFINITY; 3];
    let mut high = [f32::NEG_INFINITY; 3];
    for v in active.iter().flat_map(|&f| corners(mesh, f)) {
        for k in 0..3 {
            low[k] = low[k].min(points[v][k]);
            high[k] = high[k].max(points[v][k]);
        }
    }
    let mut rows: Vec<usize> = active.iter().copied().collect();
    for face in 0..mesh.counts().faces {
        if face.is_multiple_of(1024) {
            budget.check()?;
        }
        let within = |k: usize| {
            corners(mesh, face).any(|v| points[v][k] >= low[k])
                && corners(mesh, face).any(|v| points[v][k] <= high[k])
        };
        if (0..3).all(within) && !active.contains(&face) && !ignored.contains(&face) {
            rows.push(face);
        }
    }
    let faces: Vec<Vec<usize>> = rows.iter().map(|&f| corners(mesh, f).collect()).collect();
    let mut found = BTreeSet::new();
    crate::band_intersection::visit(
        points,
        &faces,
        budget,
        &|a, b| a.min(b) < active.len(),
        &mut |a, b| {
            let (face, other) = (rows[a].min(rows[b]), rows[a].max(rows[b]));
            found.insert(Crossing { face, other });
            true
        },
    )?;
    Ok(found)
}

/// The faces that cross once `moved` is applied to `mesh` and did not in `unmoved`, the
/// coordinates before any move, which are `mesh`'s own when absent. A crossing the mesh already
/// had may slide to the faces beside it. Faces in `ignored` take no part.
pub fn started(
    mesh: &MeshInput,
    unmoved: Option<&[f32]>,
    moved: &[Position],
    ignored: &BTreeSet<usize>,
    budget: &Budget,
) -> Result<BTreeSet<Crossing>, Error> {
    let mut after = mesh.positions.as_chunks::<3>().0.to_vec();
    let before = unmoved.unwrap_or(&mesh.positions).as_chunks::<3>().0;
    for &Position { vertex, point } in moved {
        after[vertex] = point;
    }
    let moved: Vec<usize> = (0..after.len())
        .filter(|&v| before[v] != after[v])
        .collect();
    if moved.is_empty() {
        return Ok(BTreeSet::new());
    }
    mesh.prepare_neighborhood(&|| budget.check())?;
    let around = |v: usize| mesh.vertex_face_rows(v).iter().map(|&f| f as usize);
    let changed = moved
        .iter()
        .flat_map(|&v| around(v))
        .filter(|f| !ignored.contains(f))
        .collect();
    let mut found = crossing_pairs(mesh, &after, &changed, ignored, budget)?;
    if found.is_empty() {
        return Ok(found);
    }
    let beside =
        |face: usize| -> BTreeSet<usize> { corners(mesh, face).flat_map(around).collect() };
    let near = found
        .iter()
        .flat_map(|pair| [pair.face, pair.other])
        .flat_map(beside)
        .collect();
    let inherited = crossing_pairs(mesh, before, &near, ignored, budget)?;
    found.retain(|pair| {
        let (a, b) = (beside(pair.face), beside(pair.other));
        !inherited.iter().any(|old| {
            a.contains(&old.face) && b.contains(&old.other)
                || a.contains(&old.other) && b.contains(&old.face)
        })
    });
    Ok(found)
}

/// The corners of the faces in `crossings`.
pub fn vertices(mesh: &MeshInput, crossings: &BTreeSet<Crossing>) -> BTreeSet<usize> {
    crossings
        .iter()
        .flat_map(|pair| [pair.face, pair.other])
        .flat_map(|face| corners(mesh, face))
        .collect()
}

/// Refuse a move that makes faces cross, counting what a shape already moved in `ctx`.
/// `replaced` holds the faces a fill takes the place of.
pub fn refuse(
    ctx: &RegionContext,
    moved: &[Position],
    replaced: &BTreeSet<usize>,
    budget: &Budget,
) -> Result<(), Problem> {
    let unmoved = ctx.unmoved.as_ref().map(|p| p.as_slice());
    let found = started(&ctx.mesh, unmoved, moved, replaced, budget)?;
    if found.is_empty() {
        return Ok(());
    }
    Err(Problem::vertices(CROSSING, vertices(&ctx.mesh, &found)))
}

pub const CROSSING: &str = "The new shape would make faces cross each other or another part of the mesh. Show Problem Vertices selects their corners. Try a gentler shape or a different selection.";
