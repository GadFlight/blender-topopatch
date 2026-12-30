// SPDX-License-Identifier: CC0-1.0
//! The surface of a face that covers a hole, continuing the slope of the faces around it
//! (`hole_cover.py`).
use crate::{
    Point,
    mesh_input::MeshInput,
    vector::{cross, distance, dot, sub},
};
use std::collections::BTreeMap;

type Point64 = [f64; 3];

/// A lid's triangles, over the mesh's vertices and then `added`.
pub struct Lids {
    pub triangles: BTreeMap<usize, Vec<[usize; 3]>>,
    pub added: Vec<Point>,
}

fn along(p: Point64, by: Point64, t: f64) -> Point64 {
    std::array::from_fn(|k| p[k] + t * by[k])
}

fn newell(points: &[Point64]) -> Point64 {
    let mut sum = [0.; 3];
    for (i, &p) in points.iter().enumerate() {
        sum = along(sum, cross(p, points[(i + 1) % points.len()]), 1.);
    }
    sum
}

/// The surfaces of the last `covers` faces of `mesh`. A face of three or four corners needs none,
/// and a rim that is one point or not seen whole from its middle keeps its flat face.
pub fn lids(mesh: &MeshInput, covers: usize) -> Lids {
    let mut lids = Lids {
        triangles: BTreeMap::new(),
        added: Vec::new(),
    };
    let faces = mesh.counts().faces;
    let first = faces - covers;
    let positions = mesh.positions.as_chunks::<3>().0;
    let point = |v: usize| positions[v].map(f64::from);
    // The corners of the covered rims, each with the summed area normal of the faces around it.
    let mut around: BTreeMap<usize, Point64> = (first..faces)
        .flat_map(|f| mesh.topology.face_vertices(f))
        .map(|&v| (v as usize, [0.; 3]))
        .collect();
    for f in 0..first {
        let corners = mesh.topology.face_vertices(f);
        if corners.iter().any(|&v| around.contains_key(&(v as usize))) {
            let origin = point(corners[0] as usize);
            let shape: Vec<_> = corners
                .iter()
                .map(|&v| sub(point(v as usize), origin))
                .collect();
            let normal = newell(&shape);
            for &v in corners {
                if let Some(sum) = around.get_mut(&(v as usize)) {
                    *sum = along(*sum, normal, 1.);
                }
            }
        }
    }
    for f in first..faces {
        let rim: Vec<usize> = mesh
            .topology
            .face_vertices(f)
            .iter()
            .map(|&v| v as usize)
            .collect();
        let count = rim.len();
        if count <= 4 {
            continue;
        }
        let next = |i: usize| (i + 1) % count;
        let corners: Vec<_> = rim.iter().map(|&v| point(v)).collect();
        let lengths: Vec<_> = (0..count)
            .map(|i| distance(corners[i], corners[next(i)]))
            .collect();
        let total: f64 = lengths.iter().sum();
        if total <= 0. {
            continue;
        }
        let mut middle = [0.; 3];
        for i in 0..count {
            let share = lengths[i] / (2. * total);
            middle = along(middle, along(corners[i], corners[next(i)], 1.), share);
        }
        let spokes: Vec<_> = corners.iter().map(|&p| sub(p, middle)).collect();
        let normal = newell(&spokes);
        let size = dot(normal, normal).sqrt();
        if size <= 1e-12 * total * total {
            continue;
        }
        let normal = normal.map(|v| v / size);
        let heights: Vec<_> = spokes.iter().map(|&s| dot(s, normal)).collect();
        let flat: Vec<_> = (0..count)
            .map(|i| along(spokes[i], normal, -heights[i]))
            .collect();
        if (0..count).any(|i| dot(cross(flat[i], flat[next(i)]), normal) <= 1e-6 * size / total) {
            continue;
        }
        // Along each spoke the height is a parabola from the middle that leaves the rim at the
        // slope of the faces there. The rim's vertices agree on the middle by their edges' share.
        let mut top = 0.;
        for i in 0..count {
            let outward = around[&rim[i]];
            let (rise, run) = (-dot(outward, flat[i]), dot(outward, normal));
            let reach = dot(flat[i], flat[i]).sqrt();
            let slope = if outward == [0.; 3] {
                // Without faces to continue, the lid stays flat.
                0.
            } else if rise.abs() >= run * reach {
                reach.copysign(rise)
            } else {
                rise / run
            };
            let share = (lengths[i] + lengths[(i + count - 1) % count]) / (2. * total);
            top += (heights[i] - slope / 2.) * share;
        }
        let rows = ((count + 3) / 6).max(2);
        let start = positions.len() + lids.added.len();
        lids.added
            .push(along(middle, normal, top).map(|v| v as f32));
        for row in 1..rows {
            let t = row as f64 / rows as f64;
            for i in 0..count {
                let height = top + (heights[i] - top) * t * t;
                lids.added
                    .push(along(along(middle, flat[i], t), normal, height).map(|v| v as f32));
            }
        }
        let vertex = |row: usize, i: usize| {
            if row == rows {
                rim[i]
            } else {
                start + 1 + (row - 1) * count + i
            }
        };
        let mut triangles: Vec<_> = (0..count)
            .map(|i| [start, vertex(1, i), vertex(1, next(i))])
            .collect();
        for row in 1..rows {
            for i in 0..count {
                let (a, b) = (vertex(row, i), vertex(row, next(i)));
                let (c, d) = (vertex(row + 1, next(i)), vertex(row + 1, i));
                triangles.extend([[a, d, c], [a, c, b]]);
            }
        }
        lids.triangles.insert(f, triangles);
    }
    lids
}
