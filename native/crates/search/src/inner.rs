// SPDX-License-Identifier: CC0-1.0
//! Circle contraction, ring spacing and uniform interior solving over retained mesh arrays.
use crate::Position;
use crate::vector::{add, scale};
use crate::vector::{
    cross, mathutils_dot as dot, mathutils_length as length, mathutils_normalized as normalized,
    sub,
};
use crate::{
    budget::Budget,
    errors::{Error, Fault},
    mesh_input::{Incidence, MeshInput},
};
use std::collections::{BTreeSet, HashMap, HashSet};
use std::f64::consts::TAU;

/// Hidden-state rows borrowed from the caller's source capture.
#[derive(Clone, Copy)]
pub struct Flags<'a> {
    pub vertices: &'a [u8],
    pub edges: &'a [u8],
    pub faces: &'a [u8],
}
pub struct Contraction<'a> {
    mesh: &'a MeshInput,
    hidden: Flags<'a>,
    owners: &'a Incidence,
    edges: BTreeSet<usize>,
    faces: HashSet<usize>,
}
impl<'a> Contraction<'a> {
    pub fn new(
        mesh: &'a MeshInput,
        hidden: Flags<'a>,
        faces: &[usize],
        budget: &Budget,
    ) -> Result<Self, Error> {
        let t = &mesh.topology;
        if hidden.vertices.len() != mesh.positions.len() / 3
            || hidden.edges.len() != t.edges.len() / 2
            || hidden.faces.len() != t.offsets.len() - 1
            || faces.iter().any(|&f| f >= hidden.faces.len())
        {
            return Err(Error::Invalid("Invalid inner-ring source rows"));
        }
        let mut selected = HashSet::new();
        let mut edges = BTreeSet::new();
        for &f in faces {
            budget.check()?;
            selected.insert(f);
            for &e in t.face_edges(f) {
                edges.insert(e as usize);
            }
        }
        t.prepare_edge_faces(&|| budget.check())?;
        Ok(Self {
            mesh,
            hidden,
            owners: t.edge_faces(),
            edges,
            faces: selected,
        })
    }
    fn shrink(&mut self, budget: &Budget) -> Result<(), Error> {
        let t = &self.mesh.topology;
        let mut vertices = BTreeSet::new();
        for (i, &e) in self.edges.iter().enumerate() {
            if i % 1024 == 0 {
                budget.check()?;
            }
            vertices.extend(t.edges[2 * e..2 * e + 2].iter().map(|&v| v as usize));
        }
        let mut exposed = HashSet::new();
        for (i, v) in vertices.into_iter().enumerate() {
            if i % 1024 == 0 {
                budget.check()?;
            }
            if t.vertex_faces()
                .at(v)
                .iter()
                .any(|&f| !self.faces.contains(&(f as usize)))
                || t.vertex_edges().at(v).iter().any(|&e| {
                    !self.edges.contains(&(e as usize)) && self.owners.at(e as usize).is_empty()
                })
            {
                exposed.insert(v);
            }
        }
        self.edges.retain(|&e| {
            !t.edges[2 * e..2 * e + 2]
                .iter()
                .any(|&v| exposed.contains(&(v as usize)))
        });
        // Edges only disappear. Any face that can remain (or become) selected must
        // therefore belong to a surviving edge, including initially unselected faces.
        let mut candidates = HashSet::new();
        for (i, &e) in self.edges.iter().enumerate() {
            if i % 1024 == 0 {
                budget.check()?;
            }
            candidates.extend(self.owners.at(e).iter().map(|&f| f as usize));
        }
        self.faces = candidates
            .into_iter()
            .filter(|&f| {
                self.hidden.faces[f] == 0
                    && t.face_edges(f)
                        .iter()
                        .all(|&e| self.edges.contains(&(e as usize)))
            })
            .collect();
        Ok(())
    }
    fn ring(&self, budget: &Budget) -> Result<Option<Vec<usize>>, Error> {
        let t = &self.mesh.topology;
        let mut uses = HashMap::new();
        let mut boundary = BTreeSet::new();
        let mut incident: HashMap<usize, BTreeSet<usize>> = HashMap::new();
        for (i, &e) in self.edges.iter().enumerate() {
            if i % 1024 == 0 {
                budget.check()?;
            }
            let count = self
                .owners
                .at(e)
                .iter()
                .filter(|&&f| self.faces.contains(&(f as usize)))
                .count();
            if self.hidden.edges[e] == 0 && count < 2 {
                uses.insert(e, count);
                boundary.insert(e);
                for &v in &t.edges[2 * e..2 * e + 2] {
                    incident.entry(v as usize).or_default().insert(e);
                }
            }
        }
        let mut tips: Vec<_> = incident
            .iter()
            .filter_map(|(&v, row)| (row.len() == 1).then_some(v))
            .collect();
        while let Some(v) = tips.pop() {
            budget.check()?;
            let row = &incident[&v];
            if row.len() != 1 {
                continue;
            }
            let e = *row.first().unwrap();
            if uses[&e] > 0 {
                continue;
            }
            boundary.remove(&e);
            for &v in &t.edges[2 * e..2 * e + 2] {
                let row = incident.get_mut(&(v as usize)).unwrap();
                row.remove(&e);
                if row.len() == 1 {
                    tips.push(v as usize);
                }
            }
        }
        let mut neighbors: HashMap<usize, Vec<usize>> = HashMap::new();
        for e in boundary {
            let owners = self.owners.at(e);
            if !(1..=2).contains(&owners.len())
                || owners.iter().any(|&f| self.hidden.faces[f as usize] != 0)
            {
                return Ok(None);
            }
            let [a, b] = t.ends(e);
            neighbors.entry(a).or_default().push(b);
            neighbors.entry(b).or_default().push(a);
        }
        if neighbors.len() < 3 || neighbors.values().any(|row| row.len() != 2) {
            return Ok(None);
        }
        let start = *neighbors.keys().min().unwrap();
        let mut ring = vec![start];
        let mut seen = HashSet::from([start]);
        let mut previous = start;
        let mut current = *neighbors[&start].iter().min().unwrap();
        while current != start {
            budget.check()?;
            if !seen.insert(current) {
                return Ok(None);
            }
            ring.push(current);
            let next = *neighbors[&current]
                .iter()
                .find(|&&v| v != previous)
                .unwrap();
            previous = current;
            current = next;
        }
        Ok((ring.len() == neighbors.len()).then_some(ring))
    }
    pub fn layers(&mut self, ring: &[usize], budget: &Budget) -> Result<Vec<Vec<usize>>, Error> {
        self.mesh.prepare_neighborhood(&|| budget.check())?;
        let mut assigned: HashSet<_> = ring.iter().copied().collect();
        let mut layers = Vec::new();
        loop {
            self.shrink(budget)?;
            let Some(inner) = self.ring(budget)? else {
                break;
            };
            if inner.iter().any(|v| assigned.contains(v)) {
                break;
            }
            assigned.extend(&inner);
            layers.push(inner);
        }
        Ok(layers)
    }
}
/// How a ring turns to meet its neighbors: how well it does, its start angle and its direction.
struct Alignment {
    agreement: f64,
    phase: f64,
    winding: f64,
}

pub struct Prepared {
    fixed: Vec<Position>,
    pub movable: Vec<usize>,
    tolerance: f64,
}
#[allow(clippy::too_many_arguments)]
pub fn prepare(
    mesh: &MeshInput,
    flags: Flags<'_>,
    faces: &[usize],
    ring: &[usize],
    mut fixed: Vec<Position>,
    pin_source: bool,
    budget: &Budget,
    disk: Option<&[Vec<usize>]>,
) -> Result<Prepared, Error> {
    budget.check()?;
    let mut contraction = Contraction::new(mesh, flags, faces, budget)?;
    let mut indices: HashMap<_, _> = fixed
        .iter()
        .enumerate()
        .map(|(i, p)| (p.vertex, i))
        .collect();
    if ring.len() < 3
        || ring.iter().collect::<HashSet<_>>().len() != ring.len()
        || ring.iter().any(|v| !indices.contains_key(v))
        || indices.len() != fixed.len()
        || fixed.iter().any(|p| !p.fits(mesh.positions.len() / 3))
    {
        return Err(Error::Invalid("Invalid inner-ring boundary targets"));
    }
    mesh.prepare_neighborhood(&|| budget.check())?;
    let adjacent = |v: usize| -> Vec<usize> {
        disk.map_or_else(
            || mesh.vertex_neighbors(v).collect(),
            |rows| rows[v].clone(),
        )
    };
    let t = &mesh.topology;
    let selected: BTreeSet<_> = faces
        .iter()
        .flat_map(|&f| t.face_vertices(f).iter().map(|&v| v as usize))
        .collect();
    let layers = contraction.layers(ring, budget)?;
    let center = crate::vector::mean(fixed.iter().map(|p| p.point));
    let radius = length(sub(fixed[indices[&ring[0]]].point, center));
    let mut frontier: HashSet<_> = ring.iter().copied().collect();
    let mut remaining: HashSet<_> = selected
        .iter()
        .copied()
        .filter(|v| !frontier.contains(v))
        .collect();
    let mut depth = 0;
    while !remaining.is_empty() {
        budget.check()?;
        frontier = frontier
            .iter()
            .flat_map(|&v| adjacent(v))
            .filter(|v| remaining.contains(v))
            .collect();
        if frontier.is_empty() {
            return Err(Error::Solve {
                message: "Some interior points are disconnected from the selected boundary.",
                reasons: 0,
            });
        }
        for v in &frontier {
            remaining.remove(v);
        }
        depth += 1;
    }
    let steps = if frontier.len() == 1 {
        depth
    } else {
        depth + 1
    };
    let axis = normalized(sub(fixed[indices[&ring[0]]].point, center));
    let normal = normalized(cross(sub(fixed[indices[&ring[1]]].point, center), axis));
    let tangent = normalized(cross(axis, normal));
    for (level, row) in layers.iter().enumerate() {
        budget.check()?;
        let inner_radius = radius * (1. - (level + 1) as f64 / steps as f64);
        let directions: Vec<_> = row
            .iter()
            .map(|&v| {
                let linked: Vec<_> = adjacent(v)
                    .into_iter()
                    .filter_map(|other| indices.get(&other).map(|&i| sub(fixed[i].point, center)))
                    .collect();
                let direction = if linked.is_empty() {
                    sub(mesh.point(v), center)
                } else {
                    linked.into_iter().fold([0.; 3], add)
                };
                dot(direction, tangent).atan2(dot(direction, axis))
            })
            .collect();
        let mut best: Option<Alignment> = None;
        for winding in [-1., 1.] {
            let offsets: Vec<_> = directions
                .iter()
                .enumerate()
                .map(|(i, &a)| a - winding * i as f64 * TAU / row.len() as f64)
                .collect();
            let phase = offsets
                .iter()
                .map(|a| a.sin())
                .sum::<f64>()
                .atan2(offsets.iter().map(|a| a.cos()).sum());
            let agreement = offsets.iter().map(|a| (a - phase).cos()).sum::<f64>();
            if best.as_ref().is_none_or(|best| agreement > best.agreement) {
                best = Some(Alignment {
                    agreement,
                    phase,
                    winding,
                });
            }
        }
        let Alignment { phase, winding, .. } = best.unwrap();
        for (i, &v) in row.iter().enumerate() {
            let a = phase + winding * i as f64 * TAU / row.len() as f64;
            let p = add(
                center,
                scale(
                    add(scale(axis, a.cos()), scale(tangent, a.sin())),
                    inner_radius,
                ),
            );
            if let Some(&i) = indices.get(&v) {
                fixed[i].point = p;
            } else {
                indices.insert(v, fixed.len());
                fixed.push(Position::new(v, p));
            }
        }
    }
    // Only selected vertices are queried, so pin them from their own incidence
    // instead of marking the whole source mesh.
    let pinned = |v: usize| {
        pin_source
            && (flags.vertices[v] != 0
                || t.vertex_faces()
                    .at(v)
                    .iter()
                    .any(|&f| flags.faces[f as usize] != 0)
                || t.vertex_edges()
                    .at(v)
                    .iter()
                    .any(|&e| contraction.owners.at(e as usize).len() < 2))
    };
    let movable = selected
        .into_iter()
        .filter(|&v| !indices.contains_key(&v) && !pinned(v))
        .collect();
    Ok(Prepared {
        fixed,
        movable,
        tolerance: radius * 1e-7,
    })
}
#[allow(clippy::too_many_arguments)]
pub fn targets(
    mesh: &MeshInput,
    flags: Flags<'_>,
    faces: Vec<usize>,
    ring: Vec<usize>,
    fixed: Vec<Position>,
    pin_source: bool,
    seconds: Option<f64>,
    disk: Option<&[Vec<usize>]>,
) -> Result<Vec<Position>, Fault> {
    if !crate::budget::valid_seconds(seconds) {
        return Err(Error::Invalid("Invalid inner-ring budget").into());
    }
    let budget = Budget::start(seconds);
    let mut prepared = prepare(mesh, flags, &faces, &ring, fixed, pin_source, &budget, disk)?;
    if !prepared.movable.is_empty() {
        let (tolerance, movable) = (prepared.tolerance, &prepared.movable);
        let mut diffusion = crate::diffusion::Diffusion::new(mesh, tolerance)?;
        if let Some(disk) = disk {
            diffusion.add_neighbor_rows(movable.clone(), disk)?;
        }
        let solved = diffusion.distribute(
            prepared.movable.clone(),
            prepared.fixed.clone(),
            budget.remaining(),
        )?;
        prepared
            .fixed
            .extend(Position::zip(prepared.movable, solved));
    }
    Ok(prepared.fixed)
}
