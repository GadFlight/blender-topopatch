// SPDX-License-Identifier: CC0-1.0
//! Circle selection retains the chosen construction through projection and displayed-area fitting.
use crate::{
    Point, Point64,
    budget::Budget,
    errors::Error,
    geometric::Node,
    graph_context::GraphContext,
    vector::{cross, mathutils_length, mathutils_normalized, sub},
    work_queue::Expanded,
};
use pyo3::prelude::*;
use std::{collections::HashMap, sync::Arc};

pub(crate) fn projection_correspondence(
    py: Python<'_>,
    candidate: &Expanded,
    masks: &[u8],
    budget: &Budget,
    relaxed: bool,
) -> PyResult<crate::area_fit::Correspondence> {
    match py.detach(|| {
        if masks.is_empty() {
            return Ok(Vec::new());
        }
        if let crate::reflection::DiskPartners::Complete(maps) = crate::reflection::disk_partners(
            candidate.input.0,
            &candidate.input.1,
            &candidate.input.2,
            masks,
            crate::reflection::MIRROR_DISTANCE,
            budget.remaining(),
        )? {
            return Ok(masks
                .iter()
                .copied()
                .zip(
                    maps.into_iter()
                        .map(|m| m.into_iter().enumerate().collect()),
                )
                .collect());
        }
        correspondence(candidate, masks, budget, relaxed)
    }) {
        Err(error @ Error::Solve(..)) => {
            let error = PyErr::from(error);
            crate::errors::failure(py, &error)?.symmetry_mismatch = true;
            Err(error)
        }
        result => Ok(result?),
    }
}

pub(crate) fn correspondence(
    candidate: &Expanded,
    masks: &[u8],
    budget: &Budget,
    relaxed: bool,
) -> Result<crate::area_fit::Correspondence, Error> {
    if let Some(maps) =
        candidate.reflection_maps(masks, crate::reflection::MIRROR_DISTANCE, budget)?
    {
        return Ok(masks
            .iter()
            .copied()
            .zip(maps.iter().map(|m| m.iter().copied().enumerate().collect()))
            .collect());
    }
    let points: Vec<_> = candidate.input.1.iter().map(|p| p.map(f64::from)).collect();
    let tree = Node::build(&mut (0..points.len()).collect::<Vec<_>>(), &points, 0)
        .ok_or(Error::Invalid("TopoCircle construction has no coordinates"))?;
    let keys: std::collections::HashSet<_> = candidate
        .input
        .2
        .iter()
        .map(|f| f.iter().copied().collect::<std::collections::BTreeSet<_>>())
        .collect();
    let mut result = Vec::new();
    for &mask in masks {
        let mut mapping = HashMap::new();
        for (v, p) in points.iter().enumerate() {
            budget.check()?;
            let target =
                std::array::from_fn(|a| p[a] * if mask & (1 << a) != 0 { -1. } else { 1. });
            let mut found = Vec::new();
            tree.within(
                &points,
                target,
                crate::reflection::MIRROR_DISTANCE,
                &mut found,
            );
            if found.len() > 1 {
                found.retain(|&i| points[i] == target);
            }
            if found.len() != 1 {
                return Err(Error::Solve(
                    if relaxed {
                        "Topopatch could not position the relaxed patch symmetrically: a vertex has no unique mirror image within tolerance."
                    } else {
                        "Topopatch could not position the new fill symmetrically: a vertex has no unique mirror image within tolerance."
                    },
                    0,
                ));
            }
            mapping.insert(v, found[0]);
        }
        if mapping
            .iter()
            .any(|(v, other)| mapping.get(other) != Some(v))
            || candidate.input.2.iter().any(|f| {
                !keys.contains(
                    &f.iter()
                        .map(|v| mapping[v])
                        .collect::<std::collections::BTreeSet<_>>(),
                )
            })
        {
            return Err(Error::Solve(
                if relaxed {
                    "Topopatch could not preserve symmetric face connections in the relaxed patch. Try another Interior option."
                } else {
                    "Topopatch could not preserve symmetric face connections in the new fill. Try another Interior option."
                },
                0,
            ));
        }
        result.push((mask, mapping));
    }
    Ok(result)
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn project(
    candidate: &Expanded,
    py: Python<'_>,
    surface: Option<&crate::surface_projector::SurfaceProjector>,
    dome: Option<&crate::dome::DomeProjector>,
    strength: f64,
    masks: Vec<u8>,
    center: Point,
    target: f64,
    seconds: Option<f64>,
) -> PyResult<(Expanded, usize, usize)> {
    if !crate::budget::valid_seconds(seconds)
        || !strength.is_finite()
        || surface.is_some() && dome.is_some()
        || candidate.input.1.len() < 3
        || masks.iter().any(|&m| !(1..=7).contains(&m))
    {
        return Err(Error::Invalid("Invalid retained TopoCircle projection").into());
    }
    let budget = Budget::start(seconds);
    let maps = if surface.is_some() || dome.is_some() {
        projection_correspondence(py, candidate, &masks, &budget, false)?
    } else {
        Vec::new()
    };
    let mut status = None;
    let fitted = py.detach(|| {
        let points = &candidate.input.1;
        let normal =
            mathutils_normalized(cross(sub(points[1], points[0]), sub(points[2], points[1])));
        let mut offsets = vec![0];
        let mut corners = Vec::new();
        for face in &candidate.input.2 {
            budget.check()?;
            corners.extend(face.iter().map(|&v| v as i32));
            offsets.push(corners.len() as i32);
        }
        let area = crate::area::PolygonArea::from_rows(points.len(), offsets, corners)
            .map_err(Error::Invalid)?;
        let positions = points.iter().flatten().copied().collect();
        let targets = points.iter().enumerate().map(|(v, &p)| (v, p)).collect();
        let fitted = if let Some(surface) = surface {
            crate::area_fit::projected(
                &area,
                positions,
                targets,
                center,
                normal,
                target,
                surface,
                strength as f32,
                maps,
                points
                    .iter()
                    .enumerate()
                    .map(|(v, &p)| (v, p, v as i64))
                    .collect(),
                budget.remaining(),
                &mut status,
            )?
        } else {
            let shaped = if let Some(dome) = dome {
                let projected = dome.projected(points, strength, &budget)?;
                let rows: Vec<_> = (0..points.len()).collect();
                let indices = rows.iter().map(|&v| (v, v)).collect();
                let order = points
                    .iter()
                    .enumerate()
                    .map(|(v, &p)| (v, (p, v as i64)))
                    .collect();
                crate::area_fit::correspond(&rows, &indices, &projected, &maps, &order, &budget)?
            } else {
                points.clone()
            };
            crate::area_fit::fit(
                &area,
                positions,
                shaped.into_iter().enumerate().collect(),
                center,
                normal,
                target,
                budget.remaining(),
            )?
        };
        Ok::<_, crate::area_fit::AreaFitError>(Expanded::mapped(
            candidate.input.0,
            fitted.into_iter().map(|(_, p)| p).collect(),
            candidate.input.2.clone(),
        ))
    });
    match fitted {
        Ok(fitted) => {
            let (missed, outside) = status.unwrap_or((0, 0));
            Ok((fitted, missed, outside))
        }
        Err(error) => {
            let error = PyErr::from(error);
            if let Some(status) = status {
                crate::errors::failure(py, &error)?.projection_status = Some(status);
            }
            Err(error)
        }
    }
}

pub(crate) fn hints(points: &[Point], budget: &Budget) -> Result<Vec<(usize, usize)>, Error> {
    let center = crate::vector::mean_f32_count(points.iter().copied());
    let radius = points
        .iter()
        .map(|&p| mathutils_length(sub(p, center)))
        .fold(0., f64::max);
    let tolerance = (radius * 1e-3)
        .max(center.iter().map(|v| f64::from(v.abs())).fold(0., f64::max) * 1e-6)
        .max(1e-9);
    let positions: Vec<_> = points.iter().map(|p| p.map(f64::from)).collect();
    let tree = Node::build(&mut (0..points.len()).collect::<Vec<_>>(), &positions, 0).unwrap();
    let mut pairs = Vec::new();
    for a in 0..3 {
        if f64::from(center[a].abs()) > tolerance
            || !points.iter().any(|p| f64::from(p[a]) < -tolerance)
            || !points.iter().any(|p| f64::from(p[a]) > tolerance)
        {
            continue;
        }
        let mut symmetric = true;
        for &p in &positions {
            budget.check()?;
            let mut target = p;
            target[a] = -target[a];
            let mut found = Vec::new();
            tree.within(&positions, target, tolerance, &mut found);
            if found.is_empty() {
                symmetric = false;
                break;
            }
        }
        if symmetric {
            let seam: Vec<_> = points
                .iter()
                .enumerate()
                .filter_map(|(i, p)| (f64::from(p[a].abs()) <= tolerance).then_some(i))
                .collect();
            if seam.len() == 2 {
                pairs.push((seam[0], seam[1]));
            }
        }
    }
    Ok(pairs)
}
fn ring_normal(points: &[Point]) -> Point {
    let center = crate::vector::mean_f32_count(points.iter().copied());
    let mut normal = [0f32; 3];
    for i in 0..points.len() {
        let n = cross(
            sub(points[i], center),
            sub(points[(i + 1) % points.len()], center),
        );
        for a in 0..3 {
            normal[a] += n[a];
        }
    }
    mathutils_normalized(normal)
}

fn fan(py: Python<'_>, input: &[Point64], normal: Point, budget: &Budget) -> PyResult<Expanded> {
    let (points, faces, _) = py.detach(|| {
        crate::concentric::build(
            input,
            normal.map(f64::from),
            false,
            &|| budget.check(),
            None,
        )
    })?;
    Ok(Expanded::mapped(
        input.len(),
        points.into_iter().map(|p| p.map(|v| v as f32)).collect(),
        faces,
    ))
}

pub(crate) fn concentric(py: Python<'_>, points: &[Point], budget: &Budget) -> PyResult<Expanded> {
    let input: Vec<_> = points.iter().map(|p| p.map(f64::from)).collect();
    fan(py, &input, ring_normal(points), budget)
}

pub(crate) fn select(
    source: &GraphContext,
    py: Python<'_>,
    ring: Vec<usize>,
    mode: &str,
    seconds: Option<f64>,
) -> PyResult<Expanded> {
    if !crate::budget::valid_seconds(seconds)
        || ring.len() < 3
        || ring.iter().any(|&v| v >= source.graph.points.len())
        || !matches!(mode, "GRID" | "CONCENTRIC" | "CONCENTRIC_GRID")
    {
        return Err(Error::Invalid("Invalid retained TopoCircle construction").into());
    }
    let budget = Budget::start(seconds);
    budget.check()?;
    let points: Vec<Point> = ring
        .iter()
        .map(|&v| {
            let p = source.graph.points[v];
            [p.0 as f32, p.1 as f32, p.2 as f32]
        })
        .collect();
    let normal = ring_normal(&points);
    if mode == "CONCENTRIC" {
        let input: Vec<_> = ring
            .iter()
            .map(|&v| {
                let p = source.graph.points[v];
                [p.0, p.1, p.2]
            })
            .collect();
        return fan(py, &input, normal, &budget);
    }
    let hints = py.detach(|| hints(&points, &budget))?;
    if mode == "CONCENTRIC_GRID" {
        let selected = crate::concentric_grid::select(
            source,
            py,
            ring,
            normal,
            Vec::new(),
            crate::reflection::MIRROR_DISTANCE,
            hints,
            budget.remaining(),
            crate::work_queue::Seam::default(),
            None,
        )?;
        return selected.ok_or_else(|| {
            Error::Solve("No tested Concentric Grid fits this fixed border.", 0).into()
        });
    }
    let order: Vec<_> = (0..ring.len())
        .filter(|&i| ring.len().is_multiple_of(2) || i != 1)
        .collect();
    if order.len() < 4 {
        return Ok(Expanded::mapped(ring.len(), points, vec![vec![0, 1, 2]]));
    }
    let ranked = if ring.len().is_multiple_of(2) {
        GraphContext {
            graph: source.graph.clone(),
        }
    } else {
        GraphContext {
            graph: Arc::new(crate::virtual_graph::with_face(
                source.graph.as_ref().clone(),
                ring[..3].to_vec(),
                None,
                None,
            )?),
        }
    };
    let indices: HashMap<_, _> = order.iter().enumerate().map(|(i, &old)| (old, i)).collect();
    let hints = hints
        .into_iter()
        .filter_map(|(a, b)| Some((*indices.get(&a)?, *indices.get(&b)?)))
        .collect();
    let mut queue = ranked.rim_queue(
        py,
        order.iter().map(|&i| ring[i]).collect(),
        hints,
        budget.remaining(),
        false,
    )?;
    let selected = queue.select_circle(
        py,
        &source.graph,
        ring,
        Vec::new(),
        crate::reflection::MIRROR_DISTANCE,
        true,
        None,
    )?;
    selected.ok_or_else(||Error::Solve("No tested grid layout satisfied the required mirror symmetry and fixed border. A different layout may fit this outline.", 0).into())
}
