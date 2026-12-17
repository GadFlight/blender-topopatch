// SPDX-License-Identifier: CC0-1.0
//! Exact-area radial scaling without exporting intermediate coordinates or measurements.
use crate::{
    Point,
    area::PolygonArea,
    budget::Budget,
    errors::Error,
    vector::{mathutils_dot, sub},
};
use pyo3::{PyErr, Python};
use std::collections::{HashMap, HashSet};

#[derive(Debug, PartialEq)]
pub(crate) enum AreaFitError {
    Calculation(Error),
    Miss {
        reason: &'static str,
        target: f64,
        closest: f64,
        last_miss: Option<(Point, f64)>,
    },
}

impl From<Error> for AreaFitError {
    fn from(error: Error) -> Self {
        Self::Calculation(error)
    }
}

impl From<AreaFitError> for PyErr {
    fn from(error: AreaFitError) -> Self {
        match error {
            AreaFitError::Calculation(error) => error.into(),
            AreaFitError::Miss {
                reason,
                target,
                closest,
                last_miss,
            } => Python::attach(|py| {
                let error = crate::errors::SolveError::new_err(reason);
                let mut diagnostic = format!(
                    "Requested area {target:.6e}. Closest tested area {closest:.6e}. Areas are in squared mesh units. The accepted relative error is at most 0.0001%."
                );
                if let Some(([x, y, z], reach)) = last_miss {
                    diagnostic.push_str(&format!(
                        "\nOne point missed in the last projection at ({x:.6e}, {y:.6e}, {z:.6e}) in the object's local coordinates. Projection searched {reach:.6e} mesh units in each direction."
                    ));
                }
                crate::errors::failure(py, &error)
                    .expect("exception attributes")
                    .diagnostic = Some(diagnostic);
                error
            }),
        }
    }
}

pub(crate) type Correspondence = Vec<(u8, HashMap<usize, usize>)>;
pub(crate) type Ordering = Vec<(usize, Point, i64)>;

#[allow(clippy::too_many_arguments)]
pub(crate) fn projected(
    area: &PolygonArea,
    positions: Vec<f32>,
    targets: Vec<(usize, Point)>,
    center: Point,
    normal: Point,
    target: f64,
    guide: &crate::surface_projector::SurfaceProjector,
    strength: f32,
    maps: Correspondence,
    order: Ordering,
    seconds: Option<f64>,
    status: &mut Option<(usize, usize)>,
) -> Result<Vec<(usize, Point)>, AreaFitError> {
    let rows: Vec<_> = targets.iter().map(|&(v, _)| v).collect();
    let indices: HashMap<_, _> = rows.iter().enumerate().map(|(i, &v)| (v, i)).collect();
    let mut order: HashMap<_, _> = order.into_iter().map(|(v, p, id)| (v, (p, id))).collect();
    if !strength.is_finite()
        || rows.iter().any(|v| !order.contains_key(v))
        || order
            .values()
            .any(|(p, _)| p.iter().any(|v| !v.is_finite()))
        || maps.iter().any(|(mask, map)| {
            !(1..=7).contains(mask)
                || rows
                    .iter()
                    .any(|v| map.get(v).is_none_or(|w| !indices.contains_key(w)))
        })
    {
        return Err(Error::Invalid("Invalid projected exact-area correspondence").into());
    }
    let mut last_miss = None;
    let result = run(
        area,
        positions,
        targets,
        center,
        normal,
        target,
        seconds,
        true,
        |positions, budget| {
            let points: Vec<_> = rows
                .iter()
                .map(|&v| std::array::from_fn(|a| positions[3 * v + a]))
                .collect();
            let ((points, m, o), example) = guide.project_with_miss(&points, strength, budget)?;
            let points = correspond(&rows, &indices, &points, &maps, &order, budget)?;
            for (&v, p) in rows.iter().zip(points) {
                positions[3 * v..3 * v + 3].copy_from_slice(&p);
                order.get_mut(&v).unwrap().0 = p;
            }
            *status = Some((m, o));
            last_miss = example.map(|p| (p, guide.distance()));
            Ok(())
        },
    );
    result.map_err(|error| match error {
        AreaFitError::Miss {
            reason,
            target,
            closest,
            ..
        } => AreaFitError::Miss {
            reason,
            target,
            closest,
            last_miss,
        },
        other => other,
    })
}

pub(crate) fn correspond(
    rows: &[usize],
    indices: &HashMap<usize, usize>,
    points: &[Point],
    maps: &Correspondence,
    order: &HashMap<usize, (Point, i64)>,
    budget: &Budget,
) -> Result<Vec<Point>, Error> {
    if maps.is_empty() {
        return Ok(points.to_vec());
    }
    let mut result = vec![None; rows.len()];
    for &v in rows {
        budget.check()?;
        if result[indices[&v]].is_some() {
            continue;
        }
        let representative = std::iter::once(v)
            .chain(maps.iter().map(|(_, map)| map[&v]))
            .min_by(|a, b| {
                let (a, b) = (&order[a], &order[b]);
                (0..3)
                    .map(|k| crate::vector::nan_last_cmp(a.0[k], b.0[k]))
                    .find(|o| o.is_ne())
                    .unwrap_or(std::cmp::Ordering::Equal)
                    .then(a.1.cmp(&b.1))
            })
            .unwrap_or(v);
        let mut point = points[indices[&representative]];
        for (mask, map) in maps {
            if map[&representative] == representative {
                for (a, p) in point.iter_mut().enumerate() {
                    if mask & (1 << a) != 0 {
                        *p = 0.;
                    }
                }
            }
        }
        result[indices[&representative]] = Some(point);
        for (mask, map) in maps {
            result[indices[&map[&representative]]] = Some(std::array::from_fn(|a| {
                point[a] * if mask & (1 << a) == 0 { 1. } else { -1. }
            }));
        }
    }
    // Maps that are not closed under composition leave rows that no orbit reached.
    result
        .into_iter()
        .collect::<Option<Vec<_>>>()
        .ok_or(Error::Reflection)
}

pub(crate) fn fit(
    area: &PolygonArea,
    positions: Vec<f32>,
    targets: Vec<(usize, Point)>,
    center: Point,
    normal: Point,
    target: f64,
    seconds: Option<f64>,
) -> Result<Vec<(usize, Point)>, AreaFitError> {
    run(
        area,
        positions,
        targets,
        center,
        normal,
        target,
        seconds,
        false,
        |_, _| Ok(()),
    )
}

#[allow(clippy::too_many_arguments)]
fn run(
    area: &PolygonArea,
    mut positions: Vec<f32>,
    targets: Vec<(usize, Point)>,
    center: Point,
    normal: Point,
    target: f64,
    seconds: Option<f64>,
    projected: bool,
    mut project: impl FnMut(&mut [f32], &Budget) -> Result<(), Error>,
) -> Result<Vec<(usize, Point)>, AreaFitError> {
    if !crate::budget::valid_seconds(seconds)
        || !target.is_finite()
        || target <= 0.
        || positions.len() != area.vertices() * 3
        || targets.is_empty()
        || targets
            .iter()
            .any(|(v, p)| *v >= area.vertices() || p.iter().any(|v| !v.is_finite()))
        || targets.iter().map(|(v, _)| v).collect::<HashSet<_>>().len() != targets.len()
        || center.iter().chain(normal.iter()).any(|v| !v.is_finite())
    {
        return Err(Error::Invalid("Invalid exact-area fitting input").into());
    }
    let budget = Budget::start(seconds);
    budget.check()?;
    let coefficients: Vec<_> = targets
        .iter()
        .map(|&(row, point)| {
            let offset = sub(point, center);
            let distance = mathutils_dot(offset, normal) as f32;
            let axial = normal.map(|v| v * distance);
            (row, sub(offset, axial), axial)
        })
        .collect();
    scale(target, projected, |scale| {
        budget.check()?;
        for &(row, radial, axial) in &coefficients {
            for axis in 0..3 {
                positions[3 * row + axis] =
                    center[axis] + radial[axis] * (scale as f32) + axial[axis];
            }
        }
        project(&mut positions, &budget)?;
        let total = area.measure_rows(&positions).map_err(Error::Invalid)?;
        if !total.is_finite() || total <= 0. {
            return Err(Error::Solve(
                "The selected patch has no measurable surface area.",
                0,
            ));
        }
        budget.check()?;
        Ok(total)
    })?;
    Ok(targets
        .iter()
        .map(|&(row, _)| (row, std::array::from_fn(|a| positions[3 * row + a])))
        .collect())
}

fn scale(
    target: f64,
    projected: bool,
    mut evaluate: impl FnMut(f64) -> Result<f64, Error>,
) -> Result<(), AreaFitError> {
    let accepted = |area: f64| (area / target - 1.).abs() <= 1e-6;
    let mut closest = f64::INFINITY;
    let mut measure = |scale| -> Result<f64, Error> {
        let value = evaluate(scale)?;
        if (value - target).abs() < (closest - target).abs() {
            closest = value;
        }
        Ok(value)
    };
    let (mut low, mut high) = (1., 1.);
    let mut low_total = measure(1.)?;
    let mut high_total = low_total;
    if accepted(low_total) {
        return Ok(());
    }
    for _ in 0..40 {
        if high_total >= target {
            break;
        }
        low = high;
        low_total = high_total;
        high *= 2.;
        high_total = measure(high)?;
        if accepted(high_total) {
            return Ok(());
        }
    }
    for _ in 0..40 {
        if low_total < target {
            break;
        }
        high = low;
        high_total = low_total;
        low /= 2.;
        low_total = measure(low)?;
        if accepted(low_total) {
            return Ok(());
        }
    }
    if high_total < target || low_total > target {
        return Err(AreaFitError::Miss {
            reason: "The circle sizes tested never reached the requested area.",
            target,
            closest,
            last_miss: None,
        });
    }
    let root = target.sqrt();
    let (mut low_gap, mut high_gap) = (low_total.sqrt() - root, high_total.sqrt() - root);
    let mut side = 0;
    for _ in 0..40 {
        let mut middle = if high_gap != low_gap {
            high - high_gap * (high - low) / (high_gap - low_gap)
        } else {
            (low + high) / 2.
        };
        if !(low < middle && middle < high) {
            middle = (low + high) / 2.
        }
        let total = measure(middle)?;
        if accepted(total) {
            return Ok(());
        }
        let gap = total.sqrt() - root;
        if total < target {
            low = middle;
            low_gap = gap;
            if side < 0 {
                high_gap /= 2.;
            }
            side = -1;
        } else {
            high = middle;
            high_gap = gap;
            if side > 0 {
                low_gap /= 2.;
            }
            side = 1;
        }
    }
    let reason = if projected {
        "None of the tested circle sizes reached the requested area after fitting to the original surface. Choose Flat or Dome if either shape works for this patch."
    } else {
        "None of the tested circle sizes matched the requested area closely enough."
    };
    Err(AreaFitError::Miss {
        reason,
        target,
        closest,
        last_miss: None,
    })
}

#[cfg(test)]
#[path = "../../tests/native_area_fit.rs"]
mod tests;
