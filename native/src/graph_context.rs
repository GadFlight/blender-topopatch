//! Retain acquired and virtually prepared neighborhoods across native planning stages.
use crate::{errors::Error, virtual_graph::Graph};
use pyo3::prelude::*;
use std::{
    collections::{HashMap, HashSet},
    sync::Arc,
};

type RimRows = (
    Vec<(f64, f64, f64)>,
    Vec<Vec<((f64, f64, f64), bool)>>,
    Vec<usize>,
    Vec<bool>,
);

fn circular(points: &[crate::Point], center: crate::Point) -> bool {
    let (small, large) = points
        .iter()
        .map(|&p| crate::vector::mathutils_length(crate::vector::sub(p, center)))
        .fold((f64::INFINITY, 0f64), |(s, l), r| (s.min(r), l.max(r)));
    large - small < large * 1e-5
}

#[pyclass(frozen)]
pub(crate) struct GraphContext {
    pub(crate) graph: Arc<Graph>,
}
#[pymethods]
impl GraphContext {
    /// `seam_axes` applies to a rim without a chart; a chart carries its own seam rule.
    #[allow(clippy::too_many_arguments)]
    #[pyo3(signature=(ring,normal,masks,working_keys,chart,strength,seconds,seam_axes=Vec::new()))]
    pub(crate) fn simple_grid(
        &self,
        py: Python<'_>,
        ring: Vec<usize>,
        normal: crate::Point,
        masks: Vec<u8>,
        working_keys: Option<HashSet<i64>>,
        chart: Option<crate::surface_coordinates::Chart>,
        strength: f32,
        seconds: Option<f64>,
        seam_axes: Vec<usize>,
    ) -> PyResult<(bool, Option<crate::work_queue::Expanded>)> {
        let seam = crate::work_queue::Seam::new(seam_axes, crate::reflection::MIRROR_DISTANCE)?;
        if !crate::budget::valid_seconds(seconds)
            || ring.len() < 4
            || !ring.len().is_multiple_of(2)
            || ring.iter().any(|&v| v >= self.graph.points.len())
        {
            return Err(Error::Invalid("Invalid retained Simple Fill boundary").into());
        }
        let budget = crate::budget::Budget::start(seconds);
        let rows = py.detach(|| {
            crate::neighborhood::graph_boundary(&self.graph, &ring, budget.remaining())
        })?;
        let points: Vec<_> = rows
            .0
            .iter()
            .map(|p| [p.0 as f32, p.1 as f32, p.2 as f32])
            .collect();
        let hints = crate::circle_construction::hints(&points, &budget)?;
        let fans = (
            rows.1.iter().map(|&n| n as i32).collect::<Vec<_>>(),
            rows.3,
            rows.4,
            rows.5,
        );
        let clipped =
            crate::clipped_grid::infer(&fans.0, fans.1, fans.2, &fans.3, &budget)?.is_some();
        let center = crate::vector::mean_f32_count(points.iter().copied());
        let mut queue = self.rim_queue(
            py,
            ring.clone(),
            working_keys,
            hints,
            chart,
            strength,
            budget.remaining(),
            false,
        )?;
        queue.seam = seam;
        if !clipped && circular(&points, center) {
            queue.select_circle(
                py,
                &self.graph,
                ring,
                masks,
                crate::reflection::MIRROR_DISTANCE,
                true,
                None,
            )
        } else {
            let (supported, selected) = queue.best_grid(
                py,
                normal,
                masks,
                crate::reflection::MIRROR_DISTANCE,
                Some(fans),
            )?;
            Ok((supported, selected.map(|result| result.0)))
        }
    }
    pub(crate) fn point_hints(
        &self,
        ring: Vec<usize>,
        seconds: Option<f64>,
    ) -> PyResult<Vec<(usize, usize)>> {
        if !crate::budget::valid_seconds(seconds)
            || ring.len() < 3
            || ring.iter().any(|&v| v >= self.graph.points.len())
        {
            return Err(Error::Invalid("Invalid retained hint boundary").into());
        }
        let points: Vec<_> = ring
            .iter()
            .map(|&v| {
                let p = self.graph.points[v];
                [p.0 as f32, p.1 as f32, p.2 as f32]
            })
            .collect();
        crate::circle_construction::hints(&points, &crate::budget::Budget::start(seconds))
            .map_err(Into::into)
    }
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn concentric(
        &self,
        py: Python<'_>,
        ring: Vec<usize>,
        normal: crate::Point,
        masks: Vec<u8>,
        chart: Option<crate::surface_coordinates::Chart>,
        strength: f32,
        seconds: Option<f64>,
    ) -> PyResult<Option<crate::work_queue::Expanded>> {
        if ring.iter().any(|&v| v >= self.graph.points.len()) {
            return Err(Error::Invalid("Invalid concentric boundary").into());
        }
        crate::concentric::concentric_candidate(
            py,
            ring.iter()
                .map(|&v| {
                    let p = self.graph.points[v];
                    [p.0, p.1, p.2]
                })
                .collect(),
            normal.map(f64::from),
            masks,
            crate::reflection::MIRROR_DISTANCE,
            seconds,
            chart,
            strength,
        )
    }
    /// `seam_axes` applies to a rim without a chart; a chart carries its own seam rule.
    #[allow(clippy::too_many_arguments)]
    #[pyo3(signature=(ring,normal,masks,tolerance,working_keys,hints,chart,strength,seconds,seam_axes=Vec::new()))]
    pub(crate) fn concentric_grid(
        &self,
        py: Python<'_>,
        ring: Vec<usize>,
        normal: crate::Point,
        masks: Vec<u8>,
        tolerance: f64,
        working_keys: Option<HashSet<i64>>,
        hints: Vec<(usize, usize)>,
        chart: Option<crate::surface_coordinates::Chart>,
        strength: f32,
        seconds: Option<f64>,
        seam_axes: Vec<usize>,
    ) -> PyResult<(bool, Option<crate::work_queue::Expanded>)> {
        let seam = crate::work_queue::Seam::new(seam_axes, tolerance)?;
        crate::concentric_grid::select(
            self,
            py,
            ring,
            normal,
            masks,
            tolerance,
            working_keys,
            hints,
            chart,
            strength,
            seconds,
            seam,
            None,
        )
    }
    fn append(
        &self,
        py: Python<'_>,
        ring: Vec<usize>,
        points: Vec<(f64, f64, f64)>,
        faces: Vec<Vec<usize>>,
        seconds: Option<f64>,
    ) -> PyResult<(Self, Vec<usize>)> {
        if !crate::budget::valid_seconds(seconds) {
            return Err(Error::Invalid("Invalid graph append budget").into());
        }
        let budget = crate::budget::Budget::start(seconds);
        py.detach(|| {
            budget.check()?;
            crate::virtual_graph::appended(
                self.graph.as_ref().clone(),
                &ring,
                &points,
                &faces,
                &budget,
            )
            .map(|(graph, rows)| {
                (
                    Self {
                        graph: Arc::new(graph),
                    },
                    rows,
                )
            })
            .map_err(Into::into)
        })
    }
    fn circularize(
        &self,
        py: Python<'_>,
        ring: Vec<usize>,
        points: Vec<crate::Point>,
        faces: Vec<Vec<usize>>,
        seconds: Option<f64>,
    ) -> PyResult<Vec<crate::Point>> {
        crate::inner::circularize(
            py,
            self.graph.as_ref().clone(),
            ring,
            points,
            faces,
            seconds,
        )
    }
    fn export(&self) -> Graph {
        self.graph.as_ref().clone()
    }
    fn points(&self) -> Vec<(f64, f64, f64)> {
        self.graph.points.clone()
    }
    fn vertex_keys(&self) -> Vec<i64> {
        self.graph.vertex_keys.clone()
    }
    fn rim_frame(&self, ring: Vec<usize>) -> PyResult<(bool, crate::Point)> {
        use crate::vector::{add, cross, mathutils_normalized, mean_f32_count, sub};
        let points = self
            .rim_points(ring)?
            .into_iter()
            .map(|(x, y, z)| [x as f32, y as f32, z as f32])
            .collect::<Vec<_>>();
        if points.len() < 3 {
            return Err(Error::Invalid("Invalid retained rim").into());
        }
        let center = mean_f32_count(points.iter().copied());
        let normal = (0..points.len())
            .map(|i| {
                cross(
                    sub(points[i], center),
                    sub(points[(i + 1) % points.len()], center),
                )
            })
            .fold([0.; 3], add);
        Ok((circular(&points, center), mathutils_normalized(normal)))
    }
    fn grid_corner(&self, ring: Vec<usize>, normal: crate::Point) -> PyResult<usize> {
        use crate::vector::{cross, mathutils_dot, sub};
        if ring.len() < 3 || ring.iter().any(|&i| i >= self.graph.points.len()) {
            return Err(Error::Invalid("Invalid retained triangle rim").into());
        }
        let n = ring.len();
        let point = |i: usize| {
            let (x, y, z) = self.graph.points[ring[i]];
            [x as f32, y as f32, z as f32]
        };
        let turn = |i: usize| {
            mathutils_dot(
                normal,
                cross(
                    sub(point(i), point((i + n - 1) % n)),
                    sub(point((i + 1) % n), point(i)),
                ),
            )
        };
        // Tuple ordering in the fallback gives an exact tie to the later corner.
        let mut best = (turn(0), 0);
        for i in 1..n {
            let row = (turn(i), i);
            if row > best {
                best = row;
            }
        }
        Ok(best.1)
    }
    fn rim_points(&self, ring: Vec<usize>) -> PyResult<Vec<(f64, f64, f64)>> {
        if ring.iter().any(|&v| v >= self.graph.points.len()) {
            return Err(Error::Invalid("Invalid retained rim rows").into());
        }
        Ok(ring.into_iter().map(|v| self.graph.points[v]).collect())
    }
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn rim_queue(
        &self,
        py: Python<'_>,
        ring: Vec<usize>,
        working_keys: Option<HashSet<i64>>,
        hints: Vec<(usize, usize)>,
        chart: Option<crate::surface_coordinates::Chart>,
        strength: f32,
        seconds: Option<f64>,
        relax: bool,
    ) -> PyResult<crate::rim_quality::RimQueue> {
        if !crate::budget::valid_seconds(seconds) {
            return Err(Error::Invalid("Invalid retained rim budget").into());
        }
        let budget = crate::budget::Budget::start(seconds);
        budget.check()?;
        let (points, neighbors, degrees, open) =
            self.rim_rows(py, ring, working_keys, chart.as_ref())?;
        let point = |(x, y, z): (f64, f64, f64)| [x as f32, y as f32, z as f32];
        crate::rim_quality::RimQueue::new(
            py,
            points.into_iter().map(point).collect(),
            neighbors
                .into_iter()
                .map(|row| {
                    row.into_iter()
                        .map(|(p, working)| (point(p), working))
                        .collect()
                })
                .collect(),
            degrees,
            open,
            hints,
            chart,
            strength,
            budget.remaining(),
            relax,
        )
    }
    #[pyo3(signature=(ring,working_keys,chart=None))]
    fn rim_rows(
        &self,
        py: Python<'_>,
        ring: Vec<usize>,
        working_keys: Option<HashSet<i64>>,
        chart: Option<&crate::surface_coordinates::Chart>,
    ) -> PyResult<RimRows> {
        let graph = &self.graph;
        if ring.iter().any(|&v| v >= graph.points.len())
            || graph.disk.len() != graph.points.len()
            || graph.vertex_keys.len() != graph.points.len()
            || ring.iter().collect::<HashSet<_>>().len() != ring.len()
        {
            return Err(Error::Invalid("Invalid retained rim input").into());
        }
        py.detach(|| {
            let boundary: HashSet<_> = ring.iter().copied().collect();
            let used: HashSet<_> = graph
                .faces
                .iter()
                .flat_map(|face| {
                    face.iter()
                        .zip(face.iter().cycle().skip(1))
                        .map(|(&a, &b)| crate::vector::edge(a, b))
                })
                .collect();
            let points = ring.iter().map(|&v| graph.points[v]).collect();
            let neighbors = ring
                .iter()
                .map(|&v| {
                    graph.disk[v]
                        .iter()
                        .filter(|v| !boundary.contains(v))
                        .map(|&other| {
                            (
                                graph.points[other],
                                working_keys.as_ref().map_or_else(
                                    || {
                                        chart.is_some_and(|chart| {
                                            chart.working_key(graph.vertex_keys[other])
                                        })
                                    },
                                    |keys| {
                                        graph.vertex_keys[other] < 0
                                            || keys.contains(&graph.vertex_keys[other])
                                    },
                                ),
                            )
                        })
                        .collect()
                })
                .collect();
            let degrees = ring.iter().map(|&v| graph.disk[v].len()).collect();
            let open = ring
                .iter()
                .enumerate()
                .map(|(i, &v)| {
                    [
                        ring[(i + ring.len() - 1) % ring.len()],
                        ring[(i + 1) % ring.len()],
                    ]
                    .iter()
                    .any(|&other| !used.contains(&crate::vector::edge(v, other)))
                })
                .collect();
            Ok((points, neighbors, degrees, open))
        })
    }
    fn reflected_owned(
        &self,
        py: Python<'_>,
        source: Bound<'_, PyAny>,
        region: std::collections::BTreeSet<i64>,
        mask: u8,
        tolerance: f64,
        seconds: Option<f64>,
    ) -> PyResult<(crate::clone_plan::Metadata, crate::work_queue::Expanded)> {
        if !crate::budget::valid_seconds(seconds) {
            return Err(Error::Invalid("Invalid reflected replacement budget").into());
        }
        let source = if let Ok(owned) = source.cast::<crate::work_queue::Expanded>() {
            let owned = owned.borrow();
            let owned = crate::circle_finish::creation_order(&owned);
            (
                owned.input.0,
                owned
                    .input
                    .1
                    .iter()
                    .map(|p| (p[0] as f64, p[1] as f64, p[2] as f64))
                    .collect(),
                owned.input.2.clone(),
            )
        } else {
            source.extract::<crate::clone_plan::Source>()?
        };
        let count = source.0;
        py.detach(|| {
            crate::clone_plan::reflected(
                source,
                &self.graph,
                region,
                mask,
                tolerance,
                &crate::budget::Budget::start(seconds),
            )
            .map(|plan| {
                let owned = crate::work_queue::Expanded::mapped(
                    count,
                    plan.0
                        .iter()
                        .map(|p| [p.0 as f32, p.1 as f32, p.2 as f32])
                        .collect(),
                    plan.1.clone(),
                );
                ((plan.2, plan.3, plan.4, plan.5, plan.6, plan.7), owned)
            })
            .map_err(|error| match error {
                Error::Solve(message, _) => crate::errors::ReflectionError::new_err(message),
                error => error.into(),
            })
        })
    }
    #[pyo3(signature=(*,points=None,faces=None,hidden=None,face_keys=None,edges=None,edge_keys=None,disk=None,vertex_keys=None))]
    #[allow(clippy::too_many_arguments)]
    fn changed(
        &self,
        py: Python<'_>,
        points: Option<Vec<(f64, f64, f64)>>,
        faces: Option<Vec<Vec<usize>>>,
        hidden: Option<Vec<bool>>,
        face_keys: Option<Vec<i64>>,
        edges: Option<Vec<(usize, usize)>>,
        edge_keys: Option<Vec<i64>>,
        disk: Option<Vec<Vec<usize>>>,
        vertex_keys: Option<Vec<i64>>,
    ) -> PyResult<Self> {
        py.detach(|| {
            let mut graph = self.graph.as_ref().clone();
            if let Some(rows) = points {
                graph.points = rows;
            }
            if let Some(rows) = faces {
                graph.faces = rows;
            }
            if let Some(rows) = hidden {
                graph.hidden = rows;
            }
            if let Some(rows) = face_keys {
                graph.face_keys = rows;
            }
            if let Some(rows) = edges {
                graph.edges = rows;
            }
            if let Some(rows) = edge_keys {
                graph.edge_keys = rows;
            }
            if let Some(rows) = disk {
                graph.disk = rows;
            }
            if let Some(rows) = vertex_keys {
                graph.vertex_keys = rows;
            }
            crate::virtual_graph::validate(&graph)?;
            Ok(Self {
                graph: Arc::new(graph),
            })
        })
    }
    fn with_face(
        &self,
        py: Python<'_>,
        face: Vec<usize>,
        remove_face: Option<usize>,
        remove_edge: Option<HashSet<usize>>,
    ) -> PyResult<Self> {
        py.detach(|| {
            crate::virtual_graph::with_face(
                self.graph.as_ref().clone(),
                face,
                remove_face,
                remove_edge,
            )
            .map(|graph| Self {
                graph: Arc::new(graph),
            })
            .map_err(Into::into)
        })
    }
    #[pyo3(signature=(count,removed,positions,chart=None))]
    fn prepared(
        &self,
        py: Python<'_>,
        count: usize,
        removed: (HashSet<i64>, HashSet<i64>, HashSet<i64>),
        mut positions: HashMap<i64, (f64, f64, f64)>,
        chart: Option<&crate::surface_coordinates::Chart>,
    ) -> PyResult<Self> {
        py.detach(|| {
            if let Some(chart) = chart {
                positions.extend(chart.working_positions());
            }
            crate::virtual_graph::prepared(self.graph.as_ref().clone(), count, removed, positions)
                .map(|graph| Self {
                    graph: Arc::new(graph),
                })
                .map_err(Into::into)
        })
    }
    pub(crate) fn boundary(
        &self,
        py: Python<'_>,
        ring: Vec<usize>,
        seconds: Option<f64>,
    ) -> PyResult<crate::search_boundary::SearchBoundary> {
        if !crate::budget::valid_seconds(seconds) {
            return Err(Error::Invalid("Invalid retained graph boundary budget").into());
        }
        py.detach(|| {
            crate::neighborhood::graph_boundary(&self.graph, &ring, seconds)
                .map(crate::search_boundary::SearchBoundary::new)
                .map_err(Into::into)
        })
    }

    #[pyo3(signature=(ring,seconds,physical=None))]
    fn boundary_rows(
        &self,
        py: Python<'_>,
        ring: Vec<usize>,
        seconds: Option<f64>,
        physical: Option<HashMap<usize, (f64, f64, f64)>>,
    ) -> PyResult<crate::neighborhood::BoundaryRows> {
        if let Some(physical) = physical {
            let graph = &self.graph;
            crate::neighborhood::adaptive_boundary(
                py,
                (
                    graph.points.clone(),
                    graph.faces.clone(),
                    graph.hidden.clone(),
                    graph.face_keys.clone(),
                    graph.edges.clone(),
                    graph.edge_keys.clone(),
                    graph.disk.clone(),
                ),
                ring,
                seconds,
                Some(physical),
            )
        } else {
            py.detach(|| {
                crate::neighborhood::graph_boundary(&self.graph, &ring, seconds).map_err(Into::into)
            })
        }
    }

    #[pyo3(signature=(ring,normal,masks,tolerance,seconds,physical=None))]
    #[allow(clippy::too_many_arguments)]
    fn ears(
        &self,
        py: Python<'_>,
        ring: Vec<usize>,
        normal: crate::Point,
        masks: Vec<u8>,
        tolerance: f64,
        seconds: Option<f64>,
        physical: Option<HashMap<usize, (f64, f64, f64)>>,
    ) -> PyResult<crate::mixed_positions::EarPositions> {
        crate::mixed_positions::EarPositions::from_shared(
            py,
            self.graph.clone(),
            ring,
            normal,
            masks,
            tolerance,
            seconds,
            physical,
        )
    }
}

impl GraphContext {
    pub(crate) fn captured(rows: crate::neighborhood::GraphRows) -> Self {
        Self {
            graph: Arc::new(Graph::captured(rows)),
        }
    }
}
