// SPDX-License-Identifier: CC0-1.0
//! Retain acquired and virtually prepared neighborhoods across native planning stages.
use crate::{errors::Error, virtual_graph::Graph};
use pyo3::prelude::*;
use std::{collections::HashSet, sync::Arc};

type RimRows = (
    Vec<(f64, f64, f64)>,
    Vec<Vec<(f64, f64, f64)>>,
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

pub(crate) struct GraphContext {
    pub(crate) graph: Arc<Graph>,
}

impl GraphContext {
    pub(crate) fn captured(rows: crate::neighborhood::GraphRows) -> Self {
        Self {
            graph: Arc::new(Graph::captured(rows)),
        }
    }
    /// Layouts with a face across a `seam_axes` mirror plane are refused.
    pub(crate) fn simple_grid(
        &self,
        py: Python<'_>,
        ring: Vec<usize>,
        normal: crate::Point,
        masks: Vec<u8>,
        seconds: Option<f64>,
        seam_axes: Vec<usize>,
    ) -> PyResult<Option<crate::work_queue::Expanded>> {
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
            crate::clipped_grid::infer(&points, &fans.0, fans.1, fans.2, &fans.3, &budget)?
                .is_some();
        let center = crate::vector::mean_f32_count(points.iter().copied());
        let mut queue = self.rim_queue(py, ring.clone(), hints, budget.remaining(), false)?;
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
            let selected = queue.best_grid(
                py,
                normal,
                masks,
                crate::reflection::MIRROR_DISTANCE,
                Some(fans),
            )?;
            Ok(selected.map(|result| result.0))
        }
    }
    pub(crate) fn concentric(
        &self,
        py: Python<'_>,
        ring: Vec<usize>,
        normal: crate::Point,
        masks: Vec<u8>,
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
        )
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
}

impl GraphContext {
    /// Layouts with a face across a `seam_axes` mirror plane are refused.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn concentric_grid(
        &self,
        py: Python<'_>,
        ring: Vec<usize>,
        normal: crate::Point,
        masks: Vec<u8>,
        tolerance: f64,
        hints: Vec<(usize, usize)>,
        seconds: Option<f64>,
        seam_axes: Vec<usize>,
    ) -> PyResult<Option<crate::work_queue::Expanded>> {
        let seam = crate::work_queue::Seam::new(seam_axes, tolerance)?;
        crate::concentric_grid::select(
            self, py, ring, normal, masks, tolerance, hints, seconds, seam, None,
        )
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

    pub(crate) fn rim_queue(
        &self,
        py: Python<'_>,
        ring: Vec<usize>,
        hints: Vec<(usize, usize)>,
        seconds: Option<f64>,
        relax: bool,
    ) -> PyResult<crate::rim_quality::RimQueue> {
        if !crate::budget::valid_seconds(seconds) {
            return Err(Error::Invalid("Invalid retained rim budget").into());
        }
        let budget = crate::budget::Budget::start(seconds);
        budget.check()?;
        let (points, neighbors, degrees, open) = self.rim_rows(py, ring)?;
        let point = |(x, y, z): (f64, f64, f64)| [x as f32, y as f32, z as f32];
        crate::rim_quality::RimQueue::new(
            py,
            points.into_iter().map(point).collect(),
            neighbors
                .into_iter()
                .map(|row| row.into_iter().map(point).collect())
                .collect(),
            degrees,
            open,
            hints,
            budget.remaining(),
            relax,
        )
    }
}

impl GraphContext {
    pub(crate) fn rim_rows(&self, py: Python<'_>, ring: Vec<usize>) -> PyResult<RimRows> {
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
                        .map(|&other| graph.points[other])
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
}
