// SPDX-License-Identifier: CC0-1.0
//! Material domains of a slotted face set: their edges, connected domains and border loops,
//! and the diagonals that complete a domain's missing faces.
use crate::Point64;
use crate::budget::Budget;
use crate::errors::Error;
use crate::vector::{cross, dot, sub};
use std::collections::BTreeMap;

pub type Edge = (usize, usize);

/// A face's corners and its material slot.
pub struct SlottedFace {
    pub face: Vec<usize>,
    pub slot: i32,
}

fn flat_cell(q: [Point64; 4]) -> bool {
    let n = cross(sub(q[1], q[0]), sub(q[2], q[0]));
    dot(n, sub(q[3], q[0])).abs() <= crate::reflection::MIRROR_DISTANCE * dot(n, n).sqrt()
        && (0..4).all(|k| {
            dot(
                n,
                cross(
                    sub(q[(k + 1) % 4], q[k]),
                    sub(q[(k + 2) % 4], q[(k + 1) % 4]),
                ),
            ) > 0.
        })
}

/// The first of the `missing` faces that no surface of `faces` in its slot covers, if any.
/// A convex planar quad represents the same surface with either diagonal.
pub fn material_diagonals(
    faces: Vec<SlottedFace>,
    missing: Vec<SlottedFace>,
    point: &dyn Fn(usize) -> Point64,
) -> Option<usize> {
    let flat = |a, b, c, d| {
        let mut quad = [[0.; 3]; 4];
        for (p, v) in quad.iter_mut().zip([a, b, c, d]) {
            *p = point(v);
        }
        flat_cell(quad)
    };
    let triangles = |face: &[usize]| -> Vec<[usize; 3]> {
        match *face {
            [a, b, c] => vec![[a, b, c]],
            [a, b, c, d] if flat(a, b, c, d) => vec![[a, b, c], [a, c, d]],
            _ => Vec::new(),
        }
    };
    let mut thirds = BTreeMap::<(usize, usize, i32), Vec<usize>>::new();
    for SlottedFace { face, slot } in faces {
        for tri in triangles(&face) {
            for i in 0..3 {
                let (a, b, c) = (tri[i], tri[(i + 1) % 3], tri[(i + 2) % 3]);
                thirds
                    .entry((a.min(b), a.max(b), slot))
                    .or_default()
                    .push(c);
            }
        }
    }
    for (index, SlottedFace { face, slot }) in missing.into_iter().enumerate() {
        let parts = triangles(&face);
        if parts.is_empty() {
            return Some(index);
        }
        for tri in parts {
            let mut covered = false;
            for i in 0..3 {
                let (a, b, c) = (tri[i], tri[(i + 1) % 3], tri[(i + 2) % 3]);
                let Some(ab) = thirds.get(&(a.min(b), a.max(b), slot)) else {
                    continue;
                };
                if ab.contains(&c) {
                    covered = true;
                    break;
                }
                let Some(bc) = thirds.get(&(b.min(c), b.max(c), slot)) else {
                    continue;
                };
                for &d in ab {
                    if !tri.contains(&d) && bc.contains(&d) && flat(a, b, c, d) {
                        covered = true;
                        break;
                    }
                }
                if covered {
                    break;
                }
            }
            if !covered {
                return Some(index);
            }
        }
    }
    None
}
pub fn edges(face: &[usize]) -> impl Iterator<Item = Edge> + '_ {
    face.iter()
        .copied()
        .zip(face.iter().copied().cycle().skip(1))
        .take(face.len())
}

/// A connected material domain: its member faces, by index, and its rim when it has
/// exactly one border loop, otherwise empty.
pub struct Domain {
    pub members: Vec<usize>,
    pub rim: Vec<usize>,
}

pub fn connected_domains(
    faces: &[Vec<usize>],
    labels: &[i32],
    budget: &Budget,
) -> Result<Vec<Domain>, Error> {
    Ok(domain_loops(faces, labels, budget)?
        .into_iter()
        .map(|DomainLoops { members, mut loops }| {
            let rim = if loops.len() == 1 {
                loops.pop().unwrap()
            } else {
                Vec::new()
            };
            Domain { members, rim }
        })
        .collect())
}

/// A connected material domain: its member faces, by index, and its border loops, none
/// when its border is not a set of simple loops.
pub struct DomainLoops {
    pub members: Vec<usize>,
    pub loops: Vec<Vec<usize>>,
}

pub fn domain_loops(
    faces: &[Vec<usize>],
    labels: &[i32],
    budget: &Budget,
) -> Result<Vec<DomainLoops>, Error> {
    budget.check()?;
    if faces.len() != labels.len() {
        return Err(Error::Invalid("Invalid material domain input"));
    }
    let mut owners = BTreeMap::<Edge, Vec<usize>>::new();
    for (i, f) in faces.iter().enumerate() {
        budget.check()?;
        if f.len() < 3 {
            return Err(Error::Invalid("Invalid material domain input"));
        }
        for (a, b) in edges(f) {
            owners.entry((a.min(b), a.max(b))).or_default().push(i);
        }
    }
    let mut seen = vec![false; faces.len()];
    let mut out = Vec::new();
    for first in 0..faces.len() {
        if seen[first] {
            continue;
        }
        seen[first] = true;
        let mut todo = vec![first];
        let mut members = Vec::new();
        let mut border = std::collections::BTreeSet::new();
        let mut simple = true;
        while let Some(i) = todo.pop() {
            budget.check()?;
            members.push(i);
            for (a, b) in edges(&faces[i]) {
                let side = &owners[&(a.min(b), a.max(b))];
                if let [j, k] = side[..] {
                    let j = if j == i { k } else { j };
                    if labels[i] == labels[j] {
                        if !seen[j] {
                            seen[j] = true;
                            todo.push(j);
                        }
                        continue;
                    }
                }
                simple &= !border.contains(&(b, a)) && border.insert((a, b));
            }
        }
        // Trace undirected, then settle one direction, so a flipped normal beside the
        // border leaves it closed.
        let mut next = BTreeMap::<usize, Vec<usize>>::new();
        for &(a, b) in &border {
            next.entry(a).or_default().push(b);
            next.entry(b).or_default().push(a);
        }
        simple &= next.values().all(|ends| ends.len() == 2);
        let mut loops = Vec::new();
        while simple && let Some((&start, ends)) = next.iter().next() {
            let mut ring = vec![start];
            let mut v = ends[0].min(ends[1]);
            while v != start {
                budget.check()?;
                let last = ring[ring.len() - 1];
                ring.push(v);
                let ends = &next[&v];
                v = if ends[0] == last { ends[1] } else { ends[0] };
            }
            for v in &ring {
                next.remove(v);
            }
            if !crate::region_context::settled(edges(&ring).map(|(a, b)| border.contains(&(a, b))))
            {
                ring[1..].reverse();
            }
            loops.push(ring);
        }
        if !simple {
            loops.clear();
        }
        members.sort_unstable();
        out.push(DomainLoops { members, loops });
    }
    Ok(out)
}
