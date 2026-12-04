//! Lazy odd-fill placement predicates over one retained virtual source graph.
use crate::{
    Point,
    budget::Budget,
    errors::Error,
    vector::{cross, edge, mathutils_dot as dot, mathutils_length as length, sub},
};
use pyo3::prelude::*;
use std::collections::{HashMap, HashSet};
use std::sync::OnceLock;
type Reconstruction = (usize, Point, usize, usize);

#[pyclass]
pub(crate) struct EarPositions {
    pub(crate) graph: std::sync::Arc<crate::virtual_graph::Graph>,
    existing: HashSet<(usize, usize)>,
    incident: HashMap<(usize, usize), Vec<usize>>,
    pub(crate) ring: Vec<usize>,
    pub(crate) normal: Point,
    pub(crate) masks: Vec<u8>,
    pub(crate) mirror_distance: f64,
    tolerance: f64,
    pub(crate) budget: Budget,
    reconstruction: usize,
    ear: usize,
    pub(crate) physical: Option<HashMap<usize, (f64, f64, f64)>>,
    reflections: OnceLock<Option<Vec<Vec<usize>>>>,
}
impl EarPositions {
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn from_shared(
        py: Python<'_>,
        graph: std::sync::Arc<crate::virtual_graph::Graph>,
        ring: Vec<usize>,
        normal: Point,
        masks: Vec<u8>,
        mirror_distance: f64,
        seconds: Option<f64>,
        physical: Option<HashMap<usize, (f64, f64, f64)>>,
    ) -> PyResult<Self> {
        crate::virtual_graph::validate(&graph)?;
        if !crate::budget::valid_seconds(seconds)
            || ring.len() < 3
            || ring.iter().any(|&v| v >= graph.points.len())
            || ring.iter().collect::<HashSet<_>>().len() != ring.len()
            || graph
                .points
                .iter()
                .any(|&(x, y, z)| ![x, y, z].iter().all(|v| v.is_finite()))
            || normal.iter().any(|v| !v.is_finite())
            || !mirror_distance.is_finite()
            || mirror_distance < 0.
            || masks.iter().any(|&m| !(1..=7).contains(&m))
            || physical.as_ref().is_some_and(|rows| {
                rows.iter().any(|(&v, &(x, y, z))| {
                    v >= graph.points.len() || ![x, y, z].iter().all(|v| v.is_finite())
                })
            })
        {
            return Err(Error::Invalid("Invalid mixed placement source").into());
        }
        py.detach(|| {
            let budget = Budget::start(seconds);
            budget.check()?;
            let point = |row: usize| {
                let (x, y, z) = graph.points[row];
                [x as f32, y as f32, z as f32]
            };
            let origin = point(ring[0]);
            let scale = ring
                .iter()
                .map(|&v| length(sub(point(v), origin)))
                .fold(0., f64::max);
            let mut incident: HashMap<_, Vec<_>> = HashMap::new();
            for (i, face) in graph.faces.iter().enumerate() {
                budget.check()?;
                for j in 0..face.len() {
                    incident
                        .entry(edge(face[j], face[(j + 1) % face.len()]))
                        .or_default()
                        .push(i);
                }
            }
            Ok::<_, Error>(Self {
                existing: graph.edges.iter().map(|&(a, b)| edge(a, b)).collect(),
                graph,
                incident,
                ring,
                normal,
                masks,
                mirror_distance,
                tolerance: (scale * scale * 1e-10).max(1e-20),
                budget,
                reconstruction: 0,
                ear: 0,
                physical,
                reflections: OnceLock::new(),
            })
        })
        .map_err(Into::into)
    }
    fn point(&self, row: usize) -> Point {
        {
            let (x, y, z) = self.graph.points[row];
            [x as f32, y as f32, z as f32]
        }
    }
    fn regular(&self, i: usize) -> Result<bool, Error> {
        self.budget.check()?;
        let n = self.ring.len();
        let (previous, following) = ((i + n - 1) % n, (i + 1) % n);
        let (a, b, c) = (
            self.point(self.ring[previous]),
            self.point(self.ring[i]),
            self.point(self.ring[following]),
        );
        if dot(cross(sub(b, a), sub(c, a)), self.normal) <= self.tolerance {
            return Ok(false);
        }
        if self
            .existing
            .contains(&edge(self.ring[previous], self.ring[following]))
        {
            return Ok(false);
        }
        if !self.symmetric_ear([previous, i, following])? {
            return Ok(false);
        }
        let triangle = [a, b, c];
        for (j, &row) in self.ring.iter().enumerate() {
            self.budget.check()?;
            if [previous, i, following].contains(&j) {
                continue;
            }
            let p = self.point(row);
            if (0..3).all(|k| {
                dot(
                    cross(sub(triangle[(k + 1) % 3], triangle[k]), sub(p, triangle[k])),
                    self.normal,
                ) >= -self.tolerance
            }) {
                return Ok(false);
            }
        }
        let area = crate::simple_grid::area(&triangle, &[0, 1, 2]);
        crate::validation::canonical_polygon(
            &triangle,
            self.normal,
            area,
            &mut crate::validation::PolygonCheck::default(),
            &|| self.budget.check(),
        )
    }

    fn symmetric_ear(&self, mut face: [usize; 3]) -> Result<bool, Error> {
        self.budget.check()?;
        if self.masks.is_empty() {
            return Ok(true);
        }
        if self.reflections.get().is_none() {
            let points: Vec<_> = self
                .ring
                .iter()
                .map(|&v| {
                    let (x, y, z) = self.graph.points[v];
                    [x, y, z]
                })
                .collect();
            let maps = crate::reflection::maps(
                &points,
                &[],
                &self.masks,
                self.mirror_distance,
                self.budget.remaining(),
            )?;
            // Preparation errors are never cached. The ring is immutable for this context.
            let _ = self.reflections.set(maps);
        }
        let Some(Some(maps)) = self.reflections.get() else {
            return Ok(false);
        };
        face.sort_unstable();
        Ok(maps.iter().all(|map| {
            let mut reflected = face.map(|v| map[v]);
            reflected.sort_unstable();
            reflected == face
        }))
    }
}

#[cfg(test)]
#[path = "../../tests/native_mixed_positions.rs"]
mod tests;
#[pymethods]
impl EarPositions {
    #[pyo3(signature=(chart=None,strength=1.,working_rows=None,goal=None))]
    fn search(
        &mut self,
        py: Python<'_>,
        chart: Option<crate::surface_coordinates::Chart>,
        strength: f32,
        working_rows: Option<Vec<usize>>,
        goal: Option<crate::goal_projection::GoalProjection>,
    ) -> PyResult<Option<(crate::full_search::Selected, usize, usize, usize)>> {
        if self.reconstruction != 0 || self.ear != 0 {
            return Err(Error::Invalid("Mixed search requires a fresh placement context").into());
        }
        crate::mixed_search::run(self, py, chart, strength, working_rows, goal)
    }

    pub(crate) fn capture_retained(
        &self,
        py: Python<'_>,
        index: usize,
        reconstructed: bool,
        added_physical: Option<(f64, f64, f64)>,
        seconds: Option<f64>,
    ) -> PyResult<crate::search_boundary::SearchBoundary> {
        self.capture(py, index, reconstructed, added_physical, seconds)
            .map(crate::search_boundary::SearchBoundary::new)
    }

    #[new]
    #[pyo3(signature=(graph,ring,normal,masks,mirror_distance,seconds,physical=None))]
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn new(
        py: Python<'_>,
        graph: crate::virtual_graph::Graph,
        ring: Vec<usize>,
        normal: Point,
        masks: Vec<u8>,
        mirror_distance: f64,
        seconds: Option<f64>,
        physical: Option<HashMap<usize, (f64, f64, f64)>>,
    ) -> PyResult<Self> {
        Self::from_shared(
            py,
            std::sync::Arc::new(graph),
            ring,
            normal,
            masks,
            mirror_distance,
            seconds,
            physical,
        )
    }
    fn capture(
        &self,
        py: Python<'_>,
        index: usize,
        reconstructed: bool,
        added_physical: Option<(f64, f64, f64)>,
        seconds: Option<f64>,
    ) -> PyResult<crate::neighborhood::BoundaryRows> {
        if index >= self.ring.len() || !crate::budget::valid_seconds(seconds) {
            return Err(Error::Invalid("Invalid retained mixed boundary request").into());
        }
        let budget = Budget::start(seconds);
        let (graph, ring, added_row) = py.detach(|| {
            self.budget.check()?;
            budget.check()?;
            let mut graph = self.graph.as_ref().clone();
            let mut ring = self.ring.clone();
            let added_row = if reconstructed {
                let (a, c) = (ring[index], ring[(index + 1) % ring.len()]);
                let faces = self
                    .incident
                    .get(&edge(a, c))
                    .ok_or(Error::Invalid("Missing reconstruction edge"))?;
                if faces.len() != 1 || graph.faces[faces[0]].len() != 3 || graph.hidden[faces[0]] {
                    return Err(Error::Invalid(
                        "Reconstruction requires one visible triangle",
                    ));
                }
                let donor = faces[0];
                let opposite = *graph.faces[donor]
                    .iter()
                    .find(|&&v| v != a && v != c)
                    .ok_or(Error::Invalid("Invalid reconstruction triangle"))?;
                let (x, z, other) = (self.point(a), self.point(c), self.point(opposite));
                let point: Point = std::array::from_fn(|k| x[k] + z[k] - other[k]);
                let d = graph.points.len();
                graph
                    .points
                    .push((point[0] as f64, point[1] as f64, point[2] as f64));
                graph = crate::virtual_graph::with_face(
                    graph,
                    vec![c, d, a, opposite],
                    Some(donor),
                    Some(HashSet::from([a, c])),
                )?;
                ring.insert(index + 1, d);
                Some(d)
            } else {
                let ear = vec![
                    ring[(index + ring.len() - 1) % ring.len()],
                    ring[index],
                    ring[(index + 1) % ring.len()],
                ];
                graph = crate::virtual_graph::with_face(graph, ear, None, None)?;
                ring.remove(index);
                None
            };
            Ok::<_, Error>((graph, ring, added_row))
        })?;
        let mut physical = self.physical.clone();
        if let (Some(row), Some(point)) = (added_row, added_physical) {
            physical.get_or_insert_default().insert(row, point);
        }
        let rows = crate::neighborhood::adaptive_boundary(
            py,
            (
                graph.points,
                graph.faces,
                graph.hidden,
                graph.face_keys,
                graph.edges,
                graph.edge_keys,
                graph.disk,
            ),
            ring,
            budget.remaining(),
            physical,
        )?;
        self.budget.check()?;
        Ok(rows)
    }
    pub(crate) fn next_reconstruction(
        &mut self,
        py: Python<'_>,
    ) -> PyResult<Option<Reconstruction>> {
        py.detach(|| {
            while self.reconstruction < self.ring.len() {
                self.budget.check()?;
                let i = self.reconstruction;
                self.reconstruction += 1;
                let (a, c) = (self.ring[i], self.ring[(i + 1) % self.ring.len()]);
                let Some(faces) = self.incident.get(&edge(a, c)) else {
                    continue;
                };
                if faces.len() != 1 {
                    continue;
                }
                let donor = faces[0];
                if self.graph.faces[donor].len() != 3 || self.graph.hidden[donor] {
                    continue;
                }
                let Some(&opposite) = self.graph.faces[donor].iter().find(|&&v| v != a && v != c)
                else {
                    continue;
                };
                let (x, z, other) = (self.point(a), self.point(c), self.point(opposite));
                let position = std::array::from_fn(|k| x[k] + z[k] - other[k]);
                if dot(cross(sub(z, x), sub(position, x)), self.normal) <= self.tolerance {
                    continue;
                }
                return Ok(Some((i, position, donor, opposite)));
            }
            self.budget.check()?;
            Ok::<_, Error>(None)
        })
        .map_err(Into::into)
    }
    pub(crate) fn next_ear(&mut self, py: Python<'_>) -> PyResult<Option<usize>> {
        py.detach(|| {
            while self.ear < self.ring.len() {
                self.budget.check()?;
                let i = self.ear;
                self.ear += 1;
                if self.regular(i)? {
                    return Ok(Some(i));
                }
            }
            self.budget.check()?;
            Ok::<_, Error>(None)
        })
        .map_err(Into::into)
    }
}
