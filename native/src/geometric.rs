// SPDX-License-Identifier: CC0-1.0
//! Reciprocal loose spatial matching and connected duplicate disambiguation on owned input.
use crate::budget::{Budget, valid_seconds};
use crate::vector::distance;
use crate::{errors::Error, mesh_input::MeshInput};
use rayon::prelude::*;

/// A k-d tree over point rows; `reflection` shares it for exact whole-mesh matching.
pub(crate) struct Node {
    row: usize,
    axis: usize,
    left: Option<Box<Node>>,
    right: Option<Box<Node>>,
}

impl Node {
    pub(crate) fn build(rows: &mut [usize], points: &[[f64; 3]], axis: usize) -> Option<Box<Self>> {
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
    pub(crate) fn within(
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

pub(crate) fn maps(
    mesh: &MeshInput,
    axes: &[usize],
    tolerance: f64,
    seconds: Option<f64>,
) -> Result<Vec<Vec<i32>>, Error> {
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
pub(crate) fn maps_checked(
    mesh: &MeshInput,
    axes: &[usize],
    tolerance: f64,
    check: &(impl Fn() -> Result<(), Error> + Sync),
) -> Result<Vec<Vec<i32>>, Error> {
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
        let mut rows = Vec::with_capacity(points.len());
        for (vertex, &other) in memo.iter().enumerate() {
            let row = other
                .filter(|&other| memo[other] == Some(vertex))
                .map_or(-1, |other| other as i32);
            rows.push(row);
        }
        result.push(rows);
    }
    check()?;
    Ok(result)
}

/// A quarter of each vertex's shortest incident edge, or infinity for a loose vertex.
fn reach(
    mesh: &MeshInput,
    points: &[[f64; 3]],
    check: &impl Fn() -> Result<(), Error>,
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
    check: &(impl Fn() -> Result<(), Error> + Sync),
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
    check: &impl Fn() -> Result<(), Error>,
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

#[cfg(test)]
mod tests {
    use super::Node;

    #[test]
    fn spatial_range_keeps_duplicates() {
        let points = vec![[0., 0., 0.], [0., 0., 0.], [1., 0., 0.], [3., 0., 0.]];
        let mut rows = vec![0, 1, 2, 3];
        let tree = Node::build(&mut rows, &points, 0).unwrap();
        let mut found = Vec::new();
        tree.within(&points, [0.; 3], 1., &mut found);
        found.sort_unstable();
        assert_eq!(found, vec![0, 1, 2]);
    }
}
