//! Concentric outer rings and complete inner-grid selection over one retained graph.
use crate::{errors::Error, graph_context::GraphContext};
use pyo3::prelude::*;
use std::{collections::HashSet, sync::Arc};

fn triangle_corner(
    points: &[[f64; 3]],
    core: &[usize],
    normal: crate::Point,
    circular: bool,
) -> usize {
    if circular {
        return 1;
    }
    (0..core.len())
        .max_by(|&a, &b| {
            let turn = |i: usize| {
                let point = |j: usize| points[core[j]].map(|v| v as f32);
                crate::vector::mathutils_dot(
                    normal,
                    crate::vector::cross(
                        crate::vector::sub(point(i), point((i + core.len() - 1) % core.len())),
                        crate::vector::sub(point((i + 1) % core.len()), point(i)),
                    ),
                )
            };
            turn(a).total_cmp(&turn(b)).then(a.cmp(&b))
        })
        .unwrap()
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn select(
    source: &GraphContext,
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
    seam: crate::work_queue::Seam,
    loops: Option<usize>,
) -> PyResult<(bool, Option<crate::work_queue::Expanded>)> {
    if !crate::budget::valid_seconds(seconds)
        || ring.len() < 3
        || ring.iter().any(|&v| v >= source.graph.points.len())
        || !tolerance.is_finite()
        || tolerance < 0.
        || masks.iter().any(|&m| !(1..=7).contains(&m))
    {
        return Err(Error::Invalid("Invalid composed Concentric Grid input").into());
    }
    let budget = crate::budget::Budget::start(seconds);
    budget.check()?;
    let fixed = loops
        .map(|loops| {
            let points = ring
                .iter()
                .map(|&i| {
                    let (x, y, z) = source.graph.points[i];
                    [x as f32, y as f32, z as f32]
                })
                .collect();
            fixed_rings(points, normal, loops, true, 1., budget.remaining())
        })
        .transpose()?;
    let built = py.detach(|| {
        let points: Vec<_> = ring.iter().map(|&v| source.graph.points[v]).collect();
        let center: [f64; 3] = std::array::from_fn(|a| {
            points.iter().map(|p| [p.0, p.1, p.2][a]).sum::<f64>() / points.len() as f64
        });
        let radii: Vec<_> = points
            .iter()
            .map(|p| {
                ((p.0 - center[0]).powi(2) + (p.1 - center[1]).powi(2) + (p.2 - center[2]).powi(2))
                    .sqrt()
            })
            .collect();
        let largest = radii.iter().copied().fold(0., f64::max);
        let smallest = radii.iter().copied().fold(f64::INFINITY, f64::min);
        let circular = largest - smallest < largest * 1e-5;
        let input: Vec<_> = points.iter().map(|&(x, y, z)| [x, y, z]).collect();
        let (points, faces, core) = if let Some((outer, core)) = fixed {
            (
                outer.input.1.iter().map(|p| p.map(f64::from)).collect(),
                outer.input.2.clone(),
                core,
            )
        } else {
            crate::concentric::build(
                &input,
                normal.map(f64::from),
                true,
                &|| budget.check(),
                None,
            )?
        };
        if let Some(chart) = &chart {
            let packed: Vec<_> = points.iter().map(|p| p.map(|v| v as f32)).collect();
            if !chart.fixed_faces_fit(&packed, &faces, strength, &budget)? {
                return Ok(None);
            }
        }
        let tuples: Vec<_> = points.iter().map(|p| (p[0], p[1], p[2])).collect();
        let (graph, rows) = crate::virtual_graph::appended(
            source.graph.as_ref().clone(),
            &ring,
            &tuples,
            &faces,
            &budget,
        )?;
        Ok::<_, Error>(Some((points, faces, core, circular, graph, rows)))
    })?;
    let Some((points, faces, core, circular, graph, rows)) = built else {
        return Ok((true, None));
    };
    let core_ring: Vec<_> = core.iter().map(|&v| rows[v]).collect();
    if core.len() == 3 {
        return py
            .detach(|| {
                let points: Vec<_> = points.iter().map(|p| p.map(|v| v as f32)).collect();
                let mut faces = faces;
                let corner = triangle_corner(
                    &points.iter().map(|p| p.map(f64::from)).collect::<Vec<_>>(),
                    &core,
                    normal,
                    circular,
                );
                faces.push(vec![
                    core[(corner + 2) % 3],
                    core[corner],
                    core[(corner + 1) % 3],
                ]);
                let (_, checked) =
                    crate::validation::checked_faces_owned(&points, faces, Some(normal), &budget)?;
                let Some(faces) = checked else {
                    return Ok((true, None));
                };
                if !masks.is_empty()
                    && crate::reflection::maps(
                        &points.iter().map(|p| p.map(f64::from)).collect::<Vec<_>>(),
                        &faces,
                        &masks,
                        tolerance,
                        budget.remaining(),
                    )?
                    .is_none()
                {
                    return Ok((true, None));
                }
                if let Some(chart) = chart.as_ref() {
                    if chart
                        .project_checked(&points, &faces, strength, &budget)?
                        .is_none()
                    {
                        return Ok((true, None));
                    }
                } else if !seam.admits(&points, &faces) {
                    return Ok((true, None));
                }
                Ok::<_, Error>((
                    true,
                    Some(crate::work_queue::Expanded::mapped(
                        ring.len(),
                        points,
                        faces,
                    )),
                ))
            })
            .map_err(Into::into);
    }
    let graph = GraphContext {
        graph: Arc::new(graph),
    };
    let mut order: Vec<_> = (0..core.len()).collect();
    let mut prefix = Vec::new();
    let (ranking, rank_ring, hints) = if core.len().is_multiple_of(2) {
        (None, core_ring.clone(), hints)
    } else {
        let corner = triangle_corner(&points, &core, normal, circular);
        order = (0..core.len())
            .map(|i| (corner + core.len() - 1 + i) % core.len())
            .collect();
        let triangle = order[..3].to_vec();
        let ranking = py.detach(|| {
            crate::virtual_graph::with_face(
                graph.graph.as_ref().clone(),
                triangle.iter().map(|&i| core_ring[i]).collect(),
                None,
                None,
            )
        })?;
        order.remove(1);
        let remapped = hints
            .into_iter()
            .filter_map(|(a, b)| {
                Some((
                    order.iter().position(|&v| v == a)?,
                    order.iter().position(|&v| v == b)?,
                ))
            })
            .collect();
        (
            Some(GraphContext {
                graph: Arc::new(ranking),
            }),
            order.iter().map(|&i| core_ring[i]).collect(),
            remapped,
        )
    };
    if !circular && !core.len().is_multiple_of(2) {
        prefix.push(vec![order[0], (order[0] + 1) % core.len(), order[1]]);
    } else {
        order = (0..core.len()).collect();
    }
    let mut queue = ranking.as_ref().unwrap_or(&graph).rim_queue(
        py,
        rank_ring.clone(),
        working_keys,
        hints,
        chart,
        strength,
        budget.remaining(),
        false,
    )?;
    queue.seam = seam.clone();
    queue.composition = Some(Arc::new(crate::rim_quality::Composition {
        boundary: ring.len(),
        points: points.iter().map(|p| p.map(|v| v as f32)).collect(),
        faces,
        core,
        order,
        prefix,
    }));
    let (supported, candidate) = if circular {
        queue.select_circle(
            py,
            &graph.graph,
            core_ring,
            masks.clone(),
            tolerance,
            true,
            None,
        )?
    } else {
        let (_, counts, _, eligible, open, chords, _, _, _) = py.detach(|| {
            crate::neighborhood::graph_boundary(
                &ranking.as_ref().unwrap_or(&graph).graph,
                &rank_ring,
                budget.remaining(),
            )
        })?;
        let (supported, chosen) = queue.best_grid(
            py,
            normal,
            masks.clone(),
            tolerance,
            Some((
                counts.into_iter().map(|v| v as i32).collect(),
                eligible,
                open,
                chords,
            )),
        )?;
        (supported, chosen.map(|(candidate, _, _, _)| candidate))
    };
    let candidate = py.detach(|| -> Result<_, Error> {
        let Some(candidate) = candidate else {
            return Ok(None);
        };
        if !masks.is_empty() {
            let points: Vec<_> = candidate.input.1.iter().map(|p| p.map(f64::from)).collect();
            if crate::reflection::maps(
                &points,
                &candidate.input.2,
                &masks,
                tolerance,
                budget.remaining(),
            )?
            .is_none()
            {
                return Ok(None);
            }
        }
        let (_, faces) = crate::validation::checked_faces_owned(
            &candidate.input.1,
            candidate.input.2.clone(),
            Some(normal),
            &budget,
        )?;
        Ok(faces.map(|faces| {
            crate::work_queue::Expanded::mapped(ring.len(), candidate.input.1.clone(), faces)
        }))
    })?;
    Ok((supported, candidate))
}

/// `loops` rings of quads stepping from the rim toward `center`, as float32 vector
/// arithmetic places them: the points, the ring faces and the innermost ring's rows.
/// A grid core gets half the radius; a fan closes the last ring on a pole at the center.
fn rings(
    ring: &[crate::Point],
    center: crate::Point,
    loops: usize,
    mixed: bool,
    depth: f64,
) -> (Vec<crate::Point>, Vec<Vec<usize>>, Vec<usize>) {
    let n = ring.len();
    let mut points = ring.to_vec();
    let mut faces = Vec::with_capacity((loops + 1) * n);
    for step in 1..=loops {
        let fraction =
            (depth * step as f64 / if mixed { 2 * loops } else { loops + 1 } as f64) as f32;
        points.extend(
            ring.iter()
                .map(|p| std::array::from_fn(|k| p[k] + (center[k] - p[k]) * fraction)),
        );
        let (outer, inner) = ((step - 1) * n, step * n);
        faces.extend((0..n).map(|i| {
            let next = (i + 1) % n;
            vec![outer + i, outer + next, inner + next, inner + i]
        }));
    }
    let last = loops * n;
    if mixed {
        return (points, faces, (last..last + n).collect());
    }
    let pole = points.len();
    points.push(center);
    faces.extend((0..n).map(|i| vec![last + i, last + (i + 1) % n, pole]));
    (points, faces, Vec::new())
}

/// Build only the fixed rings for a grid core that needs its own ranked search.
#[pyfunction]
pub(crate) fn fixed_rings(
    ring: Vec<crate::Point>,
    normal: crate::Point,
    loops: usize,
    mixed: bool,
    depth: f64,
    seconds: Option<f64>,
) -> PyResult<(crate::work_queue::Expanded, Vec<usize>)> {
    let n = ring.len();
    if n < 3
        || loops.saturating_add(1).saturating_mul(n) > 65536
        || !depth.is_finite()
        || !crate::budget::valid_seconds(seconds)
    {
        return Err(Error::Invalid("Invalid fixed rings").into());
    }
    let budget = crate::budget::Budget::start(seconds);
    budget.check()?;
    let center = crate::concentric::visible_center(&ring, normal)?;
    let (points, faces, core) = rings(&ring, center, loops, mixed, depth);
    budget.check()?;
    Ok((crate::work_queue::Expanded::mapped(n, points, faces), core))
}

/// The first admitted fill with exactly `loops` quad rings, trying shallower rings in turn.
///
/// With `mixed`, each ring depth is tried with the rectangular grids in `pairs` (rim
/// start and width, best first) on its innermost ring; otherwise the rings close on a
/// fan. A fill is admitted when it keeps the mirror symmetry, passes the finished-patch
/// checks and maps onto the chart, or without a chart keeps its faces off the seam planes.
#[pyfunction]
#[allow(clippy::too_many_arguments)]
#[pyo3(signature=(ring,normal,loops,mixed,queue,reference,masks,tolerance,chart,strength,seam_axes,seconds,goal=None))]
pub(crate) fn loops_layout(
    py: Python<'_>,
    ring: Vec<crate::Point>,
    normal: crate::Point,
    loops: usize,
    mixed: bool,
    mut queue: Option<PyRefMut<'_, crate::rim_quality::RimQueue>>,
    reference: Option<usize>,
    masks: Vec<u8>,
    tolerance: f64,
    chart: Option<&crate::surface_coordinates::Chart>,
    strength: f32,
    seam_axes: Vec<usize>,
    seconds: Option<f64>,
    goal: Option<&crate::goal_projection::GoalProjection>,
) -> PyResult<Option<crate::work_queue::Expanded>> {
    loops_owned(
        py,
        ring,
        normal,
        loops,
        mixed,
        queue.as_deref_mut(),
        reference,
        masks,
        tolerance,
        chart,
        strength,
        seam_axes,
        seconds,
        goal,
    )
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn loops_owned(
    py: Python<'_>,
    ring: Vec<crate::Point>,
    normal: crate::Point,
    loops: usize,
    mixed: bool,
    queue: Option<&mut crate::rim_quality::RimQueue>,
    reference: Option<usize>,
    masks: Vec<u8>,
    tolerance: f64,
    chart: Option<&crate::surface_coordinates::Chart>,
    strength: f32,
    seam_axes: Vec<usize>,
    seconds: Option<f64>,
    goal: Option<&crate::goal_projection::GoalProjection>,
) -> PyResult<Option<crate::work_queue::Expanded>> {
    use rayon::prelude::*;
    let n = ring.len();
    if !crate::budget::valid_seconds(seconds)
        || n < 3
        || mixed && !n.is_multiple_of(2)
        || loops.saturating_add(1).saturating_mul(n) > 65536
        || ring.iter().flatten().chain(&normal).any(|v| !v.is_finite())
        || !strength.is_finite()
        || !tolerance.is_finite()
        || tolerance < 0.
        || masks.iter().any(|&m| !(1..=7).contains(&m))
        || mixed != queue.is_some()
        || queue.as_ref().is_some_and(|q| *q.points != ring)
    {
        return Err(Error::Invalid("Invalid concentric loop request").into());
    }
    let pairs = match queue {
        Some(q) => q.loop_partitions(py, reference)?,
        None => Vec::new(),
    };
    let center = if loops > 0 || !mixed {
        crate::concentric::visible_center(&ring, normal)?
    } else {
        [0.; 3]
    };
    let seam = crate::work_queue::Seam::new(seam_axes, tolerance)?;
    let budget = crate::budget::Budget::start(seconds);
    let symmetric = |points: &[crate::Point], faces: &[Vec<usize>]| -> Result<bool, Error> {
        if masks.is_empty() {
            return Ok(true);
        }
        let points: Vec<_> = points.iter().map(|p| p.map(f64::from)).collect();
        crate::reflection::maps(&points, faces, &masks, tolerance, budget.remaining())
            .map(|maps| maps.is_some())
    };
    let admitted = |points: Vec<crate::Point>,
                    faces: Vec<Vec<usize>>|
     -> Result<Option<crate::work_queue::Expanded>, Error> {
        let (_, faces) =
            crate::validation::checked_faces_owned(&points, faces, Some(normal), &budget)?;
        let Some(faces) = faces else {
            return Ok(None);
        };
        if !symmetric(&points, &faces)? {
            return Ok(None);
        }
        let fits = match chart {
            Some(chart) => chart
                .project_checked(&points, &faces, strength, &budget)?
                .is_some(),
            None => seam.admits(&points, &faces),
        };
        if !fits {
            return Ok(None);
        }
        let candidate = crate::work_queue::Expanded::mapped(n, points, faces);
        if let Some(goal) = goal
            && goal.mapped(&candidate, &budget)?.is_none()
        {
            return Ok(None);
        }
        Ok(Some(candidate))
    };
    let depths: &[f64] = if loops > 0 {
        &[1., 0.75, 0.5, 0.25, 0.125]
    } else {
        &[1.]
    };
    py.detach(|| {
        for &depth in depths {
            budget.check()?;
            let (points, faces, core) = rings(&ring, center, loops, mixed, depth);
            if !mixed {
                if let Some(found) = admitted(points, faces)? {
                    return Ok(Some(found));
                }
                continue;
            }
            let inner: Vec<_> = core.iter().map(|&v| points[v]).collect();
            let outer = crate::rim_quality::Composition {
                boundary: n,
                points,
                faces,
                order: (0..n).collect(),
                core,
                prefix: Vec::new(),
            };
            // Every grid of this depth at once; the first admitted one in rank order wins.
            let found = pairs
                .par_iter()
                .map(|&(start, width)| {
                    budget.check()?;
                    if width * (n / 2 - width) + loops * n > 65536 {
                        return Ok(None);
                    }
                    let spec = (width, n / 2 - width, Vec::new(), start);
                    let layout = crate::layout::generate(&spec, n, || budget.check())?;
                    let fill = crate::adaptive::position(&inner, &layout);
                    if !symmetric(&fill.1, &fill.2)? {
                        return Ok(None);
                    }
                    let (_, points, faces) = outer.combined(&fill);
                    admitted(points, faces)
                })
                .collect::<Result<Vec<_>, Error>>()?;
            if let Some(found) = found.into_iter().flatten().next() {
                return Ok(Some(found));
            }
        }
        Ok(None)
    })
    .map_err(|error: Error| error.into())
}
