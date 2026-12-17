// SPDX-License-Identifier: CC0-1.0
//! A growing repair region kept natively: base coordinates, face screening inputs and
//! edges are registered once, so each re-solve sends only the proposed positions.
//! BTR repair planners supply source rows and changed coordinates without BMesh binding.
use crate::Point;
use crate::errors::Error;
use crate::mesh_input::{MeshInput, Topology};
use crate::screening::suspect;
use crate::vector::{
    cross, dot, mathutils_dot as vector_dot, mathutils_length as vector_length, sub,
};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use rayon::prelude::*;
use std::collections::{HashMap, HashSet};
use std::sync::Arc;
#[path = "repair_plan.rs"]
pub(crate) mod plan;
#[path = "region_repair.rs"]
mod repair;

const PARALLEL_ITEMS: usize = 4096;

pub struct Region {
    base: Vec<Point>,
    source_rows: HashMap<usize, usize>,
    source_edges: HashSet<usize>,
    source: Option<(Arc<Vec<f32>>, Arc<Topology>)>,
    normals: Vec<Point>,
    areas: Vec<f64>,
    corners: Vec<Vec<usize>>,
    edges: Vec<(usize, usize, f64)>,
}

impl Region {
    pub(crate) fn source_valid(
        py: Python<'_>,
        mesh: &MeshInput,
        moved: &[(usize, Point)],
        fixed: &[usize],
        budget: &crate::budget::Budget,
    ) -> PyResult<bool> {
        mesh.prepare_neighborhood(&|| budget.check())?;
        let faces: std::collections::BTreeSet<_> = moved
            .iter()
            .flat_map(|&(v, _)| mesh.vertex_face_rows(v))
            .map(|&f| f as usize)
            .collect();
        if faces.is_empty() {
            return Ok(true);
        }
        let mut region = Self::new();
        region.add_source_faces(py, mesh, faces.into_iter().collect(), budget.remaining())?;
        let mut coordinates = region.base.clone();
        for &(v, p) in moved {
            if let Some(&i) = region.source_rows.get(&v) {
                coordinates[i] = p;
            }
        }
        let mut flags = vec![false; coordinates.len()];
        for v in fixed {
            if let Some(&i) = region.source_rows.get(v) {
                flags[i] = true;
            }
        }
        py.detach(|| {
            region.valid_points(
                &(0..region.corners.len()).collect::<Vec<_>>(),
                &coordinates,
                &flags,
                false,
                budget.remaining(),
            )
        })
        .map_err(Into::into)
    }
    fn active_edges(&self, rows: &[usize]) -> Vec<(usize, usize, f64)> {
        let pairs: HashSet<_> = rows
            .iter()
            .flat_map(|&f| {
                let corners = &self.corners[f];
                (0..corners.len())
                    .map(move |i| crate::vector::edge(corners[i], corners[(i + 1) % corners.len()]))
            })
            .collect();
        self.edges
            .iter()
            .copied()
            .filter(|&(a, b, _)| pairs.contains(&crate::vector::edge(a, b)))
            .collect()
    }
    fn valid_points(
        &self,
        rows: &[usize],
        coordinates: &[Point],
        fixed: &[bool],
        intrinsic: bool,
        seconds: Option<f64>,
    ) -> Result<bool, Error> {
        let budget = crate::budget::Budget::start(seconds);
        budget.check()?;
        let mut points = Vec::new();
        let mut scratch = crate::validation::PolygonCheck::default();
        for &f in rows {
            budget.check()?;
            let corners = &self.corners[f];
            points.clear();
            points.extend(corners.iter().map(|&v| coordinates[v]));
            let normal = if intrinsic {
                crate::validation::polygon_normal(&points)
            } else {
                self.normals[f]
            };
            if !intrinsic
                && !crate::validation::canonical_polygon(
                    &points,
                    normal,
                    self.areas[f],
                    &mut scratch,
                    &|| budget.check(),
                )?
            {
                return Ok(false);
            }
            let triangles = crate::tessellation::polygon_checked(&points, &|| budget.check())?;
            for [a, b, c] in triangles {
                budget.check()?;
                let n = cross(sub(points[b], points[a]), sub(points[c], points[a]));
                let signed = vector_dot(n, normal);
                let pinned =
                    !intrinsic && fixed[corners[a]] && fixed[corners[b]] && fixed[corners[c]];
                if signed <= 0. && !(pinned && vector_length(n) <= 0.04 * self.areas[f]) {
                    return Ok(false);
                }
            }
        }
        Ok(true)
    }
}

fn length(a: Point, b: Point) -> f64 {
    // Python subtracts the f32 Vectors in f32, then sums the squares in double precision.
    let d: [f64; 3] = std::array::from_fn(|k| f64::from(a[k] - b[k]));
    (d[0] * d[0] + d[1] * d[1] + d[2] * d[2]).sqrt()
}

pub(crate) fn worst_stretch(
    coords: &[Point],
    fixed: &[bool],
    edges: &[(usize, usize, f64)],
) -> f64 {
    let ratio = |&(a, b, original): &(usize, usize, f64)| {
        if fixed[a] && fixed[b] {
            0.0
        } else {
            length(coords[a], coords[b]) / original.max(1e-30)
        }
    };
    if edges.len() >= PARALLEL_ITEMS {
        edges.par_iter().map(ratio).reduce(|| 0.0, f64::max)
    } else {
        edges.iter().map(ratio).fold(0.0, f64::max)
    }
}

pub(crate) fn suspects(region: &Region, rows: &[usize], coords: &[Point]) -> Vec<usize> {
    let check = |&row: &usize| {
        let points: Vec<Point> = region.corners[row].iter().map(|&v| coords[v]).collect();
        suspect(region.normals[row], region.areas[row], &points)
    };
    if rows.len() >= PARALLEL_ITEMS {
        rows.par_iter().copied().filter(|row| check(row)).collect()
    } else {
        rows.iter().copied().filter(|row| check(row)).collect()
    }
}

impl Region {
    /// Register source faces once. Normals/areas retain Blender's reference semantics.
    fn add_mesh_faces(
        &mut self,
        mesh: &MeshInput,
        faces: Vec<usize>,
        normals: Vec<Point>,
        areas: Vec<f64>,
    ) -> PyResult<(usize, Vec<(usize, usize)>)> {
        if let Some((positions, topology)) = &self.source
            && (!Arc::ptr_eq(positions, &mesh.positions) || !Arc::ptr_eq(topology, &mesh.topology))
        {
            return Err(PyValueError::new_err("Region source capture changed"));
        }
        let topology = &mesh.topology;
        if faces.len() != normals.len()
            || faces.len() != areas.len()
            || faces.iter().any(|&f| f >= topology.offsets.len() - 1)
        {
            return Err(PyValueError::new_err("Invalid captured face registration"));
        }
        let mut source_vertices = Vec::new();
        let mut seen = HashSet::new();
        for &face in &faces {
            for &vertex in topology.face_vertices(face) {
                let vertex = vertex as usize;
                if !self.source_rows.contains_key(&vertex) && seen.insert(vertex) {
                    source_vertices.push(vertex);
                }
            }
        }
        let points = mesh.points(&source_vertices)?;
        if points.iter().flatten().any(|x| !x.is_finite()) {
            return Err(PyValueError::new_err(
                "Region vertex coordinates must be finite",
            ));
        }
        let mappings: Vec<_> = source_vertices
            .into_iter()
            .enumerate()
            .map(|(offset, source)| (source, self.base.len() + offset))
            .collect();
        self.source = Some((Arc::clone(&mesh.positions), Arc::clone(&mesh.topology)));
        self.source_rows.extend(mappings.iter().copied());
        self.base.extend(points);
        let start = self.corners.len();
        for face in faces {
            self.corners.push(
                topology
                    .face_vertices(face)
                    .iter()
                    .map(|&v| self.source_rows[&(v as usize)])
                    .collect(),
            );
            for &edge in topology.face_edges(face) {
                let edge = edge as usize;
                if self.source_edges.insert(edge) {
                    let [a, b] = topology.ends(edge).map(|v| self.source_rows[&v]);
                    let d = sub(self.base[a], self.base[b]);
                    // BMEdge.calc_length uses Blender's float vector length.
                    let original = f64::from(dot(d, d).sqrt());
                    self.edges.push((a, b, original));
                }
            }
        }
        self.normals.extend(normals);
        self.areas.extend(areas);
        Ok((start, mappings))
    }
}

impl Region {
    pub(crate) fn new() -> Self {
        Region {
            base: Vec::new(),
            source_rows: HashMap::new(),
            source_edges: HashSet::new(),
            source: None,
            normals: Vec::new(),
            areas: Vec::new(),
            corners: Vec::new(),
            edges: Vec::new(),
        }
    }

    pub(crate) fn add_source_faces(
        &mut self,
        py: Python<'_>,
        mesh: &MeshInput,
        faces: Vec<usize>,
        seconds: Option<f64>,
    ) -> PyResult<(usize, Vec<(usize, usize)>)> {
        if !crate::budget::valid_seconds(seconds)
            || faces.iter().any(|&f| f >= mesh.topology.offsets.len() - 1)
        {
            return Err(Error::Invalid("Invalid source face registration").into());
        }
        let (normals, areas) = py.detach(|| {
            let budget = crate::budget::Budget::start(seconds);
            let mut normals = Vec::with_capacity(faces.len());
            let mut areas = Vec::with_capacity(faces.len());
            let mut points = Vec::new();
            for &f in &faces {
                budget.check()?;
                points.clear();
                points.extend(
                    mesh.topology
                        .face_vertices(f)
                        .iter()
                        .map(|&v| std::array::from_fn(|k| mesh.positions[3 * v as usize + k])),
                );
                normals.push(crate::validation::polygon_normal(&points));
                areas.push(crate::validation::mathutils_area(&points));
            }
            Ok::<_, Error>((normals, areas))
        })?;
        self.add_mesh_faces(mesh, faces, normals, areas)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    fn square_region() -> Region {
        let mut region = Region::new();
        region.base = vec![[0., 0., 0.], [1., 0., 0.], [1., 1., 0.], [0., 1., 0.]];
        region.normals = vec![[0., 0., 1.]];
        region.areas = vec![1.0];
        region.corners = vec![vec![0, 1, 2, 3]];
        region.edges = vec![(0, 1, 1.0), (1, 2, 1.0), (2, 3, 1.0), (3, 0, 1.0)];
        region
    }

    #[test]
    fn stretch_ignores_edges_with_both_ends_fixed() {
        let region = square_region();
        let mut coords = region.base.clone();
        coords[2] = [3., 1., 0.];
        assert_eq!(worst_stretch(&coords, &[false; 4], &region.edges), 3.0);
        // Fixing rows 2 and 3 drops edge 2-3; edge 1-2 now spans (1,0)-(3,1).
        assert_eq!(
            worst_stretch(&coords, &[false, false, true, true], &region.edges),
            5f64.sqrt()
        );
    }

    #[test]
    fn crossed_proposal_is_suspect_and_valid_is_not() {
        let region = square_region();
        assert!(suspects(&region, &[0], &region.base).is_empty());
        let mut crossed = region.base.clone();
        crossed[1] = [0., 1., 0.];
        crossed[3] = [1., 0., 0.];
        assert_eq!(suspects(&region, &[0], &crossed), vec![0]);
    }

    #[test]
    fn parallel_stretch_matches_serial() {
        let coords: Vec<Point> = (0..PARALLEL_ITEMS + 1)
            .map(|i| [i as f32, 0., 0.])
            .collect();
        let edges: Vec<_> = (0..PARALLEL_ITEMS)
            .map(|i| (i, i + 1, if i == 7 { 0.5 } else { 1.0 }))
            .collect();
        let fixed = vec![false; coords.len()];
        assert_eq!(worst_stretch(&coords, &fixed, &edges), 2.0);
        assert_eq!(worst_stretch(&coords, &fixed, &edges[..100]), 2.0);
    }
}
