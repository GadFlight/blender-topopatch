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

type Moved = (usize, Point);
const PARALLEL_ITEMS: usize = 4096;

#[pyclass]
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
    fn proposed(&self, moved: &[Moved]) -> Result<Vec<Point>, Error> {
        let mut coords = self.base.clone();
        for &(row, point) in moved {
            if row >= coords.len() {
                return Err(Error::Invalid("A moved vertex row is outside the region"));
            }
            if point.iter().any(|x| !x.is_finite()) {
                return Err(Error::Invalid("A moved vertex position is not finite"));
            }
            coords[row] = point;
        }
        Ok(coords)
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

fn folded_candidate(region: &Region, row: usize, coords: &[Point], fixed: &[bool]) -> bool {
    let corners = &region.corners[row];
    // Non-quads keep Blender's source triangulation in Python.
    if corners.len() != 4 {
        return true;
    }
    let normal = region.normals[row];
    let area = region.areas[row];
    if area <= 0.0 || !area.is_finite() || normal.iter().any(|x| !x.is_finite()) {
        return true;
    }
    let [a, b, c, d] = std::array::from_fn(|i| corners[i]);
    let triangle_normal = |a: usize, b: usize, c: usize, points: &[Point]| {
        cross(sub(points[b], points[a]), sub(points[c], points[a]))
    };
    // Use edge products, not just the resulting cross length: cancellation can make
    // a nearly collinear triangle's cross tiny while its rounding error is larger.
    let cross_scale = |a: usize, b: usize, c: usize, points: &[Point]| {
        vector_length(sub(points[b], points[a])) * vector_length(sub(points[c], points[a]))
    };
    let suspect = |[a, b, c]: [usize; 3]| {
        let proposed = triangle_normal(a, b, c, coords);
        let original = triangle_normal(a, b, c, &region.base);
        let signed = vector_dot(normal, proposed);
        let magnitude = vector_length(proposed);
        let threshold = vector_dot(normal, original).abs() * 0.02;
        let proposed_scale = cross_scale(a, b, c, coords).max(magnitude);
        let original_scale = cross_scale(a, b, c, &region.base).max(vector_length(original));
        let scale = (proposed_scale.max(original_scale) * vector_length(normal))
            .max(signed.abs())
            .max(threshold)
            .max(1e-30);
        let margin = scale * f64::from(f32::EPSILON) * 64.0;
        if !signed.is_finite() || !magnitude.is_finite() || !margin.is_finite() {
            return true;
        }
        if fixed[a] && fixed[b] && fixed[c] {
            let limit = 0.04 * area;
            let length_margin =
                proposed_scale.max(limit).max(1e-30) * f64::from(f32::EPSILON) * 64.0;
            signed <= margin && magnitude >= limit - length_margin
        } else {
            signed <= threshold + margin
        }
    };
    let first = triangle_normal(a, b, c, coords);
    let third = triangle_normal(a, d, c, coords);
    let diagonal = vector_dot(first, third);
    let first_scale = cross_scale(a, b, c, coords).max(vector_length(first));
    let third_scale = cross_scale(a, d, c, coords).max(vector_length(third));
    let margin = first_scale * third_scale * f64::from(f32::EPSILON) * 64.0;
    if !diagonal.is_finite() || !margin.is_finite() {
        return true;
    }
    // A nearly degenerate diagonal gets both possibilities; Python selects the exact one.
    if diagonal > margin {
        suspect([a, b, d]) || suspect([b, c, d])
    } else if diagonal < -margin {
        suspect([a, b, c]) || suspect([a, c, d])
    } else {
        suspect([a, b, c]) || suspect([a, c, d]) || suspect([a, b, d]) || suspect([b, c, d])
    }
}

impl Region {
    /// Mark validated region rows as fixed; `message` names the caller's invalid input.
    fn fixed_mask(&self, rows: Vec<usize>, message: &'static str) -> PyResult<Vec<bool>> {
        let mut fixed = vec![false; self.base.len()];
        for row in rows {
            *fixed
                .get_mut(row)
                .ok_or_else(|| PyValueError::new_err(message))? = true;
        }
        Ok(fixed)
    }
}

#[pymethods]
impl Region {
    #[new]
    fn new() -> Self {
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

    fn add_source_faces(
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
    fn references(&self, rows: Vec<usize>) -> PyResult<Vec<(Point, f64)>> {
        if rows.iter().any(|&f| f >= self.normals.len()) {
            return Err(Error::Invalid("Unknown registered face").into());
        }
        Ok(rows
            .into_iter()
            .map(|f| (self.normals[f], self.areas[f]))
            .collect())
    }

    fn repair(
        &self,
        py: Python<'_>,
        rows: Vec<usize>,
        moved: Vec<Moved>,
        fixed_rows: Vec<usize>,
        seconds: Option<f64>,
    ) -> PyResult<(bool, Vec<Moved>)> {
        if !crate::budget::valid_seconds(seconds)
            || rows.iter().any(|&f| f >= self.normals.len())
            || rows.iter().collect::<HashSet<_>>().len() != rows.len()
        {
            return Err(Error::Invalid("Invalid repair region faces").into());
        }
        let fixed = self.fixed_mask(fixed_rows, "A fixed vertex row is outside the region")?;
        py.detach(|| repair::run(self, &rows, &moved, &fixed, seconds))
            .map_err(Into::into)
    }

    /// Repair and close registered reflection orbits after each sweep, without Python callbacks.
    #[allow(clippy::too_many_arguments)]
    fn repair_projected(
        &self,
        py: Python<'_>,
        rows: Vec<usize>,
        moved: Vec<Moved>,
        fixed_rows: Vec<usize>,
        orbits: &crate::orbits::Orbits,
        mapping: Vec<(usize, usize)>,
        tolerance: f64,
        seconds: Option<f64>,
    ) -> PyResult<(bool, Vec<Moved>, Option<crate::orbits::Failure>)> {
        if !crate::budget::valid_seconds(seconds)
            || rows.iter().any(|&f| f >= self.normals.len())
            || rows.iter().collect::<HashSet<_>>().len() != rows.len()
        {
            return Err(Error::Invalid("Invalid reflected repair faces").into());
        }
        let fixed = self.fixed_mask(fixed_rows, "A fixed vertex row is outside the region")?;
        py.detach(|| {
            repair::run_reflected(
                self,
                &rows,
                &moved,
                &fixed,
                repair::Reflection {
                    orbits,
                    mapping: &mapping,
                    tolerance,
                    boundary: None,
                },
                seconds,
            )
        })
        .map_err(Into::into)
    }

    #[allow(clippy::too_many_arguments)]
    fn validate_pinned(
        &self,
        py: Python<'_>,
        rows: Vec<usize>,
        moved: Vec<Moved>,
        inside: Vec<usize>,
        normal: Point,
        reference: Option<Vec<Moved>>,
        seconds: Option<f64>,
    ) -> PyResult<Option<usize>> {
        if !crate::budget::valid_seconds(seconds)
            || rows.iter().chain(&inside).any(|&f| f >= self.normals.len())
            || normal.iter().any(|v| !v.is_finite())
        {
            return Err(Error::Invalid("Invalid pinned face rows").into());
        }
        py.detach(|| {
            let budget = crate::budget::Budget::start(seconds);
            budget.check()?;
            let coordinates = self.proposed(&moved)?;
            let reference = reference
                .as_ref()
                .map(|rows| self.proposed(rows))
                .transpose()?;
            let inside: HashSet<_> = inside.into_iter().collect();
            let mut points = Vec::new();
            let mut base = Vec::new();
            let mut scratch = crate::validation::PolygonCheck::default();
            for f in rows {
                budget.check()?;
                let corners = &self.corners[f];
                points.clear();
                points.extend(corners.iter().map(|&v| coordinates[v]));
                let is_inside = inside.contains(&f);
                let normal = if is_inside { normal } else { self.normals[f] };
                let area = if is_inside && let Some(reference) = &reference {
                    base.clear();
                    base.extend(corners.iter().map(|&v| reference[v]));
                    crate::validation::mathutils_area(&base)
                } else {
                    self.areas[f]
                };
                if crate::screening::suspect(normal, area, &points)
                    && !crate::validation::canonical_polygon(
                        &points,
                        normal,
                        area,
                        &mut scratch,
                        &|| budget.check(),
                    )?
                {
                    return Ok(Some(f));
                }
            }
            Ok::<_, Error>(None)
        })
        .map_err(Into::into)
    }

    fn valid(
        &self,
        py: Python<'_>,
        rows: Vec<usize>,
        moved: Vec<Moved>,
        fixed_rows: Vec<usize>,
        intrinsic: bool,
        seconds: Option<f64>,
    ) -> PyResult<bool> {
        if !crate::budget::valid_seconds(seconds) || rows.iter().any(|&f| f >= self.normals.len()) {
            return Err(Error::Invalid("Invalid region validation rows").into());
        }
        let fixed = self.fixed_mask(fixed_rows, "A fixed vertex row is outside the region")?;
        py.detach(|| {
            let budget = crate::budget::Budget::start(seconds);
            budget.check()?;
            let coordinates = self.proposed(&moved)?;
            self.valid_points(&rows, &coordinates, &fixed, intrinsic, budget.remaining())
        })
        .map_err(Into::into)
    }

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

    /// Screen and measure one proposal without a second Python upload or coordinate copy.
    fn assess(
        &self,
        py: Python<'_>,
        rows: Vec<usize>,
        moved: Vec<Moved>,
        fixed_rows: Vec<usize>,
    ) -> PyResult<(f64, Vec<usize>)> {
        if rows.iter().any(|&row| row >= self.normals.len()) {
            return Err(PyValueError::new_err("A face row is outside the region"));
        }
        let fixed = self.fixed_mask(fixed_rows, "A fixed vertex row is outside the region")?;
        let coords = self.proposed(&moved).map_err(PyErr::from)?;
        Ok(py.detach(move || {
            let edges = self.active_edges(&rows);
            (
                worst_stretch(&coords, &fixed, &edges),
                suspects(self, &rows, &coords),
            )
        }))
    }

    /// Conservative polygon/fold screening over one coordinate upload.
    fn repair_candidates(
        &self,
        py: Python<'_>,
        rows: Vec<usize>,
        moved: Vec<Moved>,
        fixed_rows: Vec<usize>,
        screen_polygons: bool,
    ) -> PyResult<(Vec<usize>, Vec<usize>)> {
        if rows.iter().any(|&row| row >= self.normals.len()) {
            return Err(PyValueError::new_err("A repair row is outside the region"));
        }
        let fixed = self.fixed_mask(fixed_rows, "A repair row is outside the region")?;
        let coords = self.proposed(&moved).map_err(PyErr::from)?;
        Ok(py.detach(move || {
            let polygons = if screen_polygons {
                suspects(self, &rows, &coords)
            } else {
                Vec::new()
            };
            let check = |&row: &usize| folded_candidate(self, row, &coords, &fixed);
            let folded = if rows.len() >= PARALLEL_ITEMS {
                rows.par_iter().copied().filter(|row| check(row)).collect()
            } else {
                rows.iter().copied().filter(|row| check(row)).collect()
            };
            (polygons, folded)
        }))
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
        let coords = region.proposed(&[(2, [3., 1., 0.])]).unwrap();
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
        let valid = region.proposed(&[]).unwrap();
        assert!(suspects(&region, &[0], &valid).is_empty());
        let crossed = region
            .proposed(&[(1, [0., 1., 0.]), (3, [1., 0., 0.])])
            .unwrap();
        assert_eq!(suspects(&region, &[0], &crossed), vec![0]);
        assert!(region.proposed(&[(9, [0.; 3])]).is_err());
    }

    #[test]
    fn fold_screen_respects_pins_and_diagonal_changes() {
        let region = square_region();
        assert!(!folded_candidate(&region, 0, &region.base, &[false; 4]));
        let crossed = region
            .proposed(&[(1, [0., 1., 0.]), (3, [1., 0., 0.])])
            .unwrap();
        assert!(folded_candidate(&region, 0, &crossed, &[false; 4]));
        let compressed: Vec<Point> = region
            .base
            .iter()
            .map(|p| [p[0] * 0.001, p[1], p[2]])
            .collect();
        assert!(folded_candidate(&region, 0, &compressed, &[false; 4]));
        assert!(!folded_candidate(&region, 0, &compressed, &[true; 4]));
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
