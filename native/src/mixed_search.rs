//! Budgeted mixed placement probes and complete candidate selection without Python geometry.
use crate::{
    Point,
    budget::Budget,
    errors::Error,
    full_search::Selected,
    mixed_positions::EarPositions,
    preview_plan::{compare, layout_rank},
    search_boundary::SearchBoundary,
    surface_coordinates::Chart,
    work_queue::Expanded,
};
use pyo3::{exceptions::PyTimeoutError, prelude::*};
use std::{cmp::Ordering, collections::HashMap};
#[derive(Clone, Copy)]
struct Placement {
    index: usize,
    added: Option<Point>,
}

struct Mixed<'a> {
    source: &'a mut EarPositions,
    boundary: SearchBoundary,
    chart: Option<Chart>,
    goal: Option<crate::goal_projection::GoalProjection>,
    strength: f32,
    best: Option<Selected>,
    limited: bool,
    probed: usize,
    skipped: usize,
}
/// One placement's checked layout and whether its search was limited.
type Found = (Selected, bool);

impl Mixed<'_> {
    /// Search one placement with `local`, without changing the shared search state.
    fn evaluate(
        &self,
        py: Python<'_>,
        position: Placement,
        local: &Budget,
        initial: bool,
    ) -> PyResult<Option<Found>> {
        local.check()?;
        let added_physical = if let (Some(point), Some(chart)) = (position.added, &self.chart) {
            let Some((physical, _)) = chart.metric_sample(point, self.strength)? else {
                return Ok(None);
            };
            Some((
                f64::from(physical[0]),
                f64::from(physical[1]),
                f64::from(physical[2]),
            ))
        } else {
            None
        };
        let boundary = self.source.capture_retained(
            py,
            position.index,
            position.added.is_some(),
            added_physical,
            local.remaining(),
        )?;
        let chart = if let Some(chart) = &self.chart {
            let Some(child) = boundary.with_mapping(py, chart, self.strength, local.remaining())?
            else {
                return Ok(None);
            };
            Some(child)
        } else {
            None
        };
        let Some((core, _, _, limited, _)) = crate::full_search::run(
            &boundary,
            py,
            self.source.normal,
            self.source.masks.clone(),
            self.source.mirror_distance,
            chart,
            self.strength,
            local.remaining(),
            initial,
            None,
        )?
        else {
            return Ok(None);
        };
        let budget = local;
        let Some(candidate) = py.detach(|| {
            crate::mixed_layout::assemble(
                self.boundary.points(),
                &core,
                position.index,
                position.added,
                self.source.normal,
                &self.source.masks,
                self.source.mirror_distance,
                budget,
            )
        })?
        else {
            return Ok(None);
        };
        let (physical, missed) = if let Some(chart) = &self.chart {
            let Some((points, faces)) = py.detach(|| {
                chart.project_checked(
                    &candidate.input.1,
                    &candidate.input.2,
                    self.strength,
                    budget,
                )
            })?
            else {
                return Ok(None);
            };
            (Expanded::mapped(candidate.input.0, points, faces), 0)
        } else if let Some(goal) = &self.goal {
            let Some(mapped) = py.detach(|| goal.mapped(&candidate, budget))? else {
                return Ok(None);
            };
            mapped
        } else {
            (candidate.clone(), 0)
        };
        let outside = self.boundary.outside();
        let rank = py.detach(|| {
            crate::flow::rank_polygon_input(&physical.input, &candidate.input, outside, &|| {
                budget.check()
            })
        })?;
        Ok(Some((
            (candidate, rank, "one triangle", false, missed),
            limited,
        )))
    }

    /// Search every placement concurrently, each with the whole remaining budget, and keep
    /// the best in placement order: fewer missed projections, then the layout rank, the
    /// earlier placement winning a tie. Once a placement has a layout, the others get the
    /// refinement window. Returns how many placements ran out of time.
    fn search(
        &mut self,
        py: Python<'_>,
        placements: &[Placement],
        initial: bool,
    ) -> PyResult<usize> {
        let found = crate::budget::concurrently(
            py,
            &self.source.budget,
            placements.to_vec(),
            |py, position, budget| self.evaluate(py, position, budget, initial),
            |found| matches!(found, Ok(Some(_))),
        );
        let mut expired = 0;
        for result in found {
            let found = match result {
                Ok(found) => found,
                Err(error) if error.is_instance_of::<PyTimeoutError>(py) => {
                    expired += 1;
                    continue;
                }
                // A refused placement leaves the others competing.
                Err(error) if error.is_instance_of::<crate::errors::SolveError>(py) => continue,
                Err(error) => return Err(error),
            };
            let Some((candidate, limited)) = found else {
                continue;
            };
            self.limited |= limited;
            if self.best.as_ref().is_none_or(|(_, old, _, _, old_missed)| {
                candidate.4 < *old_missed
                    || candidate.4 == *old_missed
                        && compare(layout_rank(candidate.1), layout_rank(*old)) == Ordering::Less
            }) {
                self.best = Some(candidate);
            }
        }
        Ok(expired)
    }
}

pub(crate) fn run(
    source: &mut EarPositions,
    py: Python<'_>,
    chart: Option<Chart>,
    strength: f32,
    working_rows: Option<Vec<usize>>,
    goal: Option<crate::goal_projection::GoalProjection>,
) -> PyResult<Option<(Selected, usize, usize, usize)>> {
    if source.ring.len() < 5
        || chart.is_some() && goal.is_some()
        || source.ring.len().is_multiple_of(2)
        || !strength.is_finite()
        || strength < 0.
        || working_rows
            .as_ref()
            .is_some_and(|rows| rows.iter().any(|&v| v >= source.graph.points.len()))
    {
        return Err(Error::Invalid("Invalid retained mixed search input").into());
    }
    source.budget.check()?;
    if let Some(chart) = &chart {
        let working_rows = working_rows.unwrap_or_else(|| {
            source
                .graph
                .vertex_keys
                .iter()
                .enumerate()
                .filter_map(|(i, &key)| (key >= 0 && chart.working_key(key)).then_some(i))
                .collect()
        });
        let mut physical = HashMap::new();
        for row in working_rows {
            source.budget.check()?;
            let (x, y, z) = source.graph.points[row];
            let Some((p, _)) = chart.metric_sample([x as f32, y as f32, z as f32], strength)?
            else {
                return Err(
                    Error::Invalid("A prepared working row leaves its source surface").into(),
                );
            };
            physical.insert(row, (f64::from(p[0]), f64::from(p[1]), f64::from(p[2])));
        }
        source.physical = Some(physical);
    }
    let graph = &source.graph;
    let root = if source.physical.is_none() {
        py.detach(|| {
            crate::neighborhood::graph_boundary(graph, &source.ring, source.budget.remaining())
        })?
    } else {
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
            source.ring.clone(),
            source.budget.remaining(),
            source.physical.clone(),
        )?
    };
    let mut mixed = Mixed {
        source,
        boundary: SearchBoundary::new(root),
        chart,
        goal,
        strength,
        best: None,
        limited: false,
        probed: 0,
        skipped: 0,
    };
    let mut placements = Vec::new();
    let result = (|| {
        while let Some((index, point, _, _)) = mixed.source.next_reconstruction(py)? {
            placements.push(Placement {
                index,
                added: Some(point),
            });
        }
        while let Some(index) = mixed.source.next_ear(py)? {
            placements.push(Placement { index, added: None });
        }
        // Every placement is first probed with the initial search; only when none yields
        // a layout does each get the complete search.
        mixed.probed = placements.len();
        mixed.skipped = mixed.search(py, &placements, true)?;
        if mixed.best.is_none() {
            mixed.limited = false;
            if mixed.search(py, &placements, false)? > 0 {
                mixed.limited = true;
            }
        } else if mixed.skipped > 0 {
            mixed.limited = true;
        }
        mixed.source.budget.check()?;
        Ok::<_, PyErr>(())
    })();
    match result {
        Err(error) if error.is_instance_of::<PyTimeoutError>(py) && mixed.best.is_some() => {
            mixed.limited = true
        }
        Err(error) => return Err(error),
        Ok(()) => (),
    }
    if let Some(best) = &mut mixed.best {
        best.3 = mixed.limited;
    }
    Ok(mixed
        .best
        .map(|best| (best, placements.len(), mixed.probed, mixed.skipped)))
}
