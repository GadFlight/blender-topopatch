// SPDX-License-Identifier: CC0-1.0
//! Reciprocal loose spatial matching and connected duplicate disambiguation on owned input.
use crate::budget::{Budget, valid_seconds};
use crate::vector::distance;
use crate::{errors::Error, mesh_input::MeshInput, row_case::Mirrored};
use rayon::prelude::*;

/// A k-d tree over point rows; `reflection` shares it for exact whole-mesh matching.
pub struct Node {
    row: usize,
    axis: usize,
    left: Option<Box<Node>>,
    right: Option<Box<Node>>,
}

impl Node {
    pub fn build(rows: &mut [usize], points: &[[f64; 3]], axis: usize) -> Option<Box<Self>> {
        if rows.is_empty() {
            return None;
        }
        let middle = rows.len() / 2;
        rows.select_nth_unstable_by(middle, |&a, &b| {
            points[a][axis].total_cmp(&points[b][axis]).then(a.cmp(&b))
        });
        let (left, remaining) = rows.split_at_mut(middle);
        let (row, right) = remaining.split_first_mut().unwrap();
        Some(Box::new(Self {
            row: *row,
            axis,
            left: Self::build(left, points, (axis + 1) % 3),
            right: Self::build(right, points, (axis + 1) % 3),
        }))
    }

    /// Callers check the deadline once per query rather than at every visited node.
    pub fn within(
        &self,
        points: &[[f64; 3]],
        target: [f64; 3],
        radius: f64,
        found: &mut Vec<usize>,
    ) {
        let point = points[self.row];
        let squared: f64 = (0..3)
            .map(|axis| (point[axis] - target[axis]).powi(2))
            .sum();
        if squared <= radius * radius {
            found.push(self.row);
        }
        let delta = target[self.axis] - point[self.axis];
        if delta <= radius
            && let Some(left) = &self.left
        {
            left.within(points, target, radius, found);
        }
        if delta >= -radius
            && let Some(right) = &self.right
        {
            right.within(points, target, radius, found);
        }
    }
}

pub fn maps(
    mesh: &MeshInput,
    axes: &[usize],
    tolerance: f64,
    seconds: Option<f64>,
) -> Result<Vec<crate::region_context::MirrorRows>, Error> {
    if axes.iter().any(|&axis| axis > 2)
        || !tolerance.is_finite()
        || tolerance < 0.0
        || !valid_seconds(seconds)
    {
        return Err(Error::Invalid("Invalid geometric matching options"));
    }
    let budget = Budget::start(seconds);
    maps_checked(mesh, axes, tolerance, &|| budget.check())
}

/// maps after option validation; check runs once per spatial query and per bounded step.
pub fn maps_checked(
    mesh: &MeshInput,
    axes: &[usize],
    tolerance: f64,
    check: &(dyn Fn() -> Result<(), Error> + Sync),
) -> Result<Vec<crate::region_context::MirrorRows>, Error> {
    check()?;
    let points = mesh.points_f64();
    if points.iter().flatten().any(|x| !x.is_finite()) {
        return Err(Error::Invalid("Reflection coordinates must be finite"));
    }
    let reach = reach(mesh, &points, check)?;
    // Neighbors in source edge order, from the capture's shared (cached) incidence.
    mesh.prepare_vertex_edges(&check)?;
    let mut rows: Vec<usize> = (0..points.len()).collect();
    let tree = Node::build(&mut rows, &points, 0);
    check()?;
    let mut result = Vec::new();
    for &axis in axes {
        let found = candidates(&points, &reach, tree.as_deref(), tolerance, axis, check)?;
        let memo = disambiguate(mesh, &found, check)?;
        result.push(crate::region_context::MirrorRows::from_cases(
            memo.iter().enumerate().map(|(vertex, &other)| match other {
                Some(other) if memo[other] == Some(vertex) => Mirrored::Partner(other),
                _ => Mirrored::Unpaired,
            }),
        ));
    }
    check()?;
    Ok(result)
}

/// A quarter of each vertex's shortest incident edge, or infinity for a loose vertex.
fn reach(
    mesh: &MeshInput,
    points: &[[f64; 3]],
    check: &dyn Fn() -> Result<(), Error>,
) -> Result<Vec<f64>, Error> {
    let mut reach = vec![f64::INFINITY; points.len()];
    for (row, edge) in mesh.topology.edges.as_chunks::<2>().0.iter().enumerate() {
        if row % 1024 == 0 {
            check()?;
        }
        let (a, b) = (edge[0] as usize, edge[1] as usize);
        let quarter = distance(points[a], points[b]) * 0.25;
        reach[a] = reach[a].min(quarter);
        reach[b] = reach[b].min(quarter);
    }
    Ok(reach)
}

/// Every vertex's candidates across the plane normal to `axis`: those within the
/// tolerance, preferring a unique exact match. Fall back to the vertex's
/// reach when there are no candidates within tolerance.
fn candidates(
    points: &[[f64; 3]],
    reach: &[f64],
    tree: Option<&Node>,
    tolerance: f64,
    axis: usize,
    check: &(dyn Fn() -> Result<(), Error> + Sync),
) -> Result<Vec<Vec<usize>>, Error> {
    let find = |row: usize| -> Result<Vec<usize>, Error> {
        check()?;
        let mut target = points[row];
        target[axis] = -target[axis];
        let mut found = Vec::new();
        if let Some(tree) = tree {
            tree.within(points, target, tolerance, &mut found);
            if found.len() > 1 {
                let mut exact = found.iter().copied().filter(|&i| points[i] == target);
                if let Some(other) = exact.next()
                    && exact.next().is_none()
                {
                    found.clear();
                    found.push(other);
                }
            }
            if found.is_empty() && reach[row].is_finite() && reach[row] > tolerance {
                tree.within(points, target, reach[row], &mut found);
            }
        }
        Ok(found)
    };
    if points.len() >= 4096 {
        (0..points.len())
            .into_par_iter()
            .map(find)
            .collect::<Result<_, _>>()
    } else {
        (0..points.len()).map(find).collect::<Result<_, _>>()
    }
}

/// Resolves vertices with several candidates by propagating from unique matches: a
/// candidate fits when it neighbors the mirrors of every already matched neighbor.
fn disambiguate(
    mesh: &MeshInput,
    candidates: &[Vec<usize>],
    check: &dyn Fn() -> Result<(), Error>,
) -> Result<Vec<Option<usize>>, Error> {
    let neighbors = |vertex: usize| mesh.vertex_neighbors(vertex);
    let mut memo: Vec<Option<usize>> = candidates
        .iter()
        .map(|c| if c.len() == 1 { Some(c[0]) } else { None })
        .collect();
    let mut queue: Vec<usize> = (0..candidates.len())
        .filter(|&v| candidates[v].len() > 1)
        .collect();
    while let Some(vertex) = queue.pop() {
        check()?;
        if memo[vertex].is_some() {
            continue;
        }
        let mirrored: Vec<usize> = neighbors(vertex).filter_map(|n| memo[n]).collect();
        if mirrored.is_empty() {
            continue;
        }
        let mut fitting = candidates[vertex]
            .iter()
            .copied()
            .filter(|&c| mirrored.iter().all(|&m| neighbors(c).any(|n| n == m)));
        if let Some(other) = fitting.next()
            && fitting.next().is_none()
        {
            memo[vertex] = Some(other);
            queue.extend(
                neighbors(vertex).filter(|&n| memo[n].is_none() && candidates[n].len() > 1),
            );
        }
    }
    Ok(memo)
}

/// Use only reciprocal anchors from the original capture. A recovered match
/// must never become evidence for a second, more speculative match.
fn inferred(
    mesh: &MeshInput,
    map: &crate::region_context::MirrorRows,
    v: usize,
    budget: &Budget,
) -> Result<Option<usize>, Error> {
    let mut anchors = Vec::new();
    for n in mesh.vertex_neighbors(v) {
        budget.check()?;
        if let Mirrored::Partner(other) = map.get(n) {
            if map.get(other) != Mirrored::Partner(n) {
                return Ok(None);
            }
            anchors.push(other);
        }
    }
    anchors.sort_unstable();
    anchors.dedup();
    if anchors.len() < 2 {
        return Ok(None);
    }
    let mut found = None;
    for w in mesh.vertex_neighbors(anchors[0]) {
        budget.check()?;
        if map.get(w) == Mirrored::Unpaired
            && mesh.vertex_edge_rows(w).len() == mesh.vertex_edge_rows(v).len()
            && anchors[1..]
                .iter()
                .all(|&a| mesh.vertex_neighbors(w).any(|n| n == a))
        {
            if found.is_some() {
                return Ok(None);
            }
            found = Some(w);
        }
    }
    Ok(found)
}

/// A mirror pair to reconnect in one symmetry map.
struct Repair {
    /// Index of the symmetry map in `Maps`.
    column: usize,
    vertex: usize,
    partner: usize,
}

pub fn restore(
    ctx: &crate::region_context::RegionContext,
    mut maps: crate::source_constraints::Maps,
    budget: &Budget,
) -> Result<Option<crate::source_constraints::Maps>, Error> {
    let mesh = &ctx.mesh;
    let mut repairs = Vec::new();
    ctx.prepare(budget)?;
    let point = |v| mesh.point(v).map(f64::from);
    for (column, crate::region_context::AxisMap { axis, map }) in maps.iter().enumerate() {
        for (v, &selected) in ctx.flags.selected.vertices.iter().enumerate() {
            if v % 1024 == 0 {
                budget.check()?;
            }
            if selected == 0 || map.get(v) != Mirrored::Unpaired || hidden_geometry(ctx, v) {
                continue;
            }
            // Interior vertices disappear during a fill. Only the joins need repair.
            if !mesh.vertex_edge_rows(v).iter().any(|&e| {
                let faces = ctx.linked(e as usize);
                faces.len() < 2
                    || faces
                        .iter()
                        .any(|&f| ctx.flags.selected.faces[f as usize] == 0)
            }) {
                continue;
            }
            let Some(w) = inferred(mesh, map, v, budget)? else {
                continue;
            };
            if w == v || hidden_geometry(ctx, w) || inferred(mesh, map, w, budget)? != Some(v) {
                continue;
            }
            let mut target = point(v);
            target[*axis] = -target[*axis];
            let gap = distance(target, point(w));
            // Keep a correction closer than half the shortest incident edge on either side.
            if [v, w].iter().all(|&i| {
                mesh.vertex_neighbors(i)
                    .all(|n| 2. * gap < distance(point(i), point(n)))
            }) {
                repairs.push(Repair {
                    column,
                    vertex: v,
                    partner: w,
                });
            }
        }
    }
    if repairs.is_empty() {
        return Ok(None);
    }
    let rows = std::sync::Arc::make_mut(&mut maps);
    for &Repair {
        column,
        vertex: v,
        partner: w,
    } in &repairs
    {
        rows[column].map.set(v, Mirrored::Partner(w));
        rows[column].map.set(w, Mirrored::Partner(v));
    }
    for &Repair { vertex: v, .. } in &repairs {
        budget.check()?;
        if crate::source_reflection::mapped_orbit(v, rows).is_err() {
            return Ok(None);
        }
    }
    Ok(Some(maps))
}

/// A vertex that is hidden or touches a hidden edge or face.
pub fn hidden_geometry(ctx: &crate::region_context::RegionContext, v: usize) -> bool {
    let flags = &ctx.flags;
    flags.hidden.vertices[v] != 0
        || ctx
            .mesh
            .vertex_edge_rows(v)
            .iter()
            .any(|&e| flags.hidden.edges[e as usize] != 0)
        || ctx
            .mesh
            .vertex_face_rows(v)
            .iter()
            .any(|&f| flags.hidden.faces[f as usize] != 0)
}
