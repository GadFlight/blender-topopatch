// SPDX-License-Identifier: CC0-1.0
//! Exact-area radial scaling without exporting intermediate coordinates or measurements.
use crate::Position;
use crate::{
    Point,
    area::PolygonArea,
    budget::Budget,
    errors::Error,
    vector::{mathutils_dot, sub},
};
use std::collections::{HashMap, HashSet};

/// One reflection's vertex pairing: its axis mask and each vertex's mirror partner.
#[derive(Clone, Debug, PartialEq)]
pub struct MirrorMap {
    pub mask: u8,
    pub partners: HashMap<usize, usize>,
}

/// How an orbit's representative is chosen: the lowest position, then the lowest id.
#[derive(Clone, Copy, Debug)]
pub struct OrderKey {
    pub point: Point,
    pub id: i64,
}

pub type Correspondence = Vec<MirrorMap>;

/// Each vertex's representative-choice key.
pub type RepresentativeOrder = HashMap<usize, OrderKey>;

/// Order keys for vertices whose ids are their own indices.
pub fn order_by_index(rows: impl IntoIterator<Item = Position>) -> RepresentativeOrder {
    rows.into_iter()
        .map(|Position { vertex: v, point }| {
            (
                v,
                OrderKey {
                    point,
                    id: v as i64,
                },
            )
        })
        .collect()
}

/// How [`projected`] returns a scaled proposal to the surface.
#[derive(Clone, Copy, PartialEq, Eq)]
pub enum Return {
    /// From the circle's plane, along the projection direction.
    Projected,
    /// From beside the surface it started on ([`SurfaceProjector::follow`]).
    ///
    /// [`SurfaceProjector::follow`]: crate::surface_projector::ProjectorData::follow
    Followed,
}

#[allow(clippy::too_many_arguments)]
pub fn projected(
    area: &PolygonArea,
    positions: Vec<f32>,
    targets: Vec<Position>,
    center: Point,
    normal: Point,
    target: f64,
    guide: &crate::surface_projector::SurfaceProjector,
    strength: f32,
    returning: Return,
    maps: Correspondence,
    mut order: RepresentativeOrder,
    seconds: Option<f64>,
    status: &mut Option<crate::errors::ProjectionMisses>,
) -> Result<Vec<Position>, Error> {
    let rows: Vec<_> = targets.iter().map(|p| p.vertex).collect();
    let indices: HashMap<_, _> = rows.iter().enumerate().map(|(i, &v)| (v, i)).collect();
    if !strength.is_finite()
        || rows.iter().any(|v| !order.contains_key(v))
        || order
            .values()
            .any(|key| key.point.iter().any(|v| !v.is_finite()))
        || maps.iter().any(|MirrorMap { mask, partners }| {
            !(1..=7).contains(mask)
                || rows
                    .iter()
                    .any(|v| partners.get(v).is_none_or(|w| !indices.contains_key(w)))
        })
    {
        return Err(Error::Invalid(
            "Invalid projected exact-area correspondence",
        ));
    }
    run(
        area,
        positions,
        targets,
        center,
        normal,
        target,
        seconds,
        &mut |positions, budget| {
            let points: Vec<_> = rows
                .iter()
                .map(|&v| std::array::from_fn(|a| positions[3 * v + a]))
                .collect();
            let crate::surface_projector::Projection {
                points,
                missed: m,
                outside: o,
                ..
            } = match returning {
                Return::Projected => guide.project_checked(&points, strength, budget)?,
                Return::Followed => guide.follow(&points, budget)?,
            };
            let points = correspond(&rows, &indices, &points, &maps, &order, budget)?;
            for (&v, p) in rows.iter().zip(points) {
                positions[3 * v..3 * v + 3].copy_from_slice(&p);
                order.get_mut(&v).unwrap().point = p;
            }
            *status = Some(crate::errors::ProjectionMisses {
                missed: m,
                outside: o,
            });
            Ok(())
        },
    )
}

pub fn correspond(
    rows: &[usize],
    indices: &HashMap<usize, usize>,
    points: &[Point],
    maps: &Correspondence,
    order: &RepresentativeOrder,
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
            .chain(maps.iter().map(|map| map.partners[&v]))
            .min_by(|a, b| {
                let (a, b) = (&order[a], &order[b]);
                (0..3)
                    .map(|k| crate::vector::nan_last_cmp(a.point[k], b.point[k]))
                    .find(|o| o.is_ne())
                    .unwrap_or(std::cmp::Ordering::Equal)
                    .then(a.id.cmp(&b.id))
            })
            .unwrap_or(v);
        let mut point = points[indices[&representative]];
        for MirrorMap {
            mask,
            partners: map,
        } in maps
        {
            if map[&representative] == representative {
                for (a, p) in point.iter_mut().enumerate() {
                    if mask & (1 << a) != 0 {
                        *p = 0.;
                    }
                }
            }
        }
        result[indices[&representative]] = Some(point);
        for MirrorMap {
            mask,
            partners: map,
        } in maps
        {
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

pub fn fit(
    area: &PolygonArea,
    positions: Vec<f32>,
    targets: Vec<Position>,
    center: Point,
    normal: Point,
    target: f64,
    seconds: Option<f64>,
) -> Result<Vec<Position>, Error> {
    run(
        area,
        positions,
        targets,
        center,
        normal,
        target,
        seconds,
        &mut |_, _| Ok(()),
    )
}

/// Moves flat positions onto the surface in place.
type Projection<'a> = dyn FnMut(&mut [f32], &Budget) -> Result<(), Error> + 'a;

#[allow(clippy::too_many_arguments)]
fn run(
    area: &PolygonArea,
    mut positions: Vec<f32>,
    targets: Vec<Position>,
    center: Point,
    normal: Point,
    target: f64,
    seconds: Option<f64>,
    project: &mut Projection<'_>,
) -> Result<Vec<Position>, Error> {
    if !crate::budget::valid_seconds(seconds)
        || !target.is_finite()
        || target <= 0.
        || positions.len() != area.vertices() * 3
        || targets.is_empty()
        || targets.iter().any(
            |Position {
                 vertex: v,
                 point: p,
             }| *v >= area.vertices() || p.iter().any(|v| !v.is_finite()),
        )
        || targets
            .iter()
            .map(|p| p.vertex)
            .collect::<HashSet<_>>()
            .len()
            != targets.len()
        || center.iter().chain(normal.iter()).any(|v| !v.is_finite())
    {
        return Err(Error::Invalid("Invalid exact-area fitting input"));
    }
    let budget = Budget::start(seconds);
    budget.check()?;
    /// A target split into the part that scales with the circle and the part along its normal.
    struct Split {
        row: usize,
        radial: Point,
        axial: Point,
    }
    let coefficients: Vec<_> = targets
        .iter()
        .map(|&Position { vertex: row, point }| {
            let offset = sub(point, center);
            let distance = mathutils_dot(offset, normal) as f32;
            let axial = normal.map(|v| v * distance);
            Split {
                row,
                radial: sub(offset, axial),
                axial,
            }
        })
        .collect();
    scale(target, &mut |scale| {
        budget.check()?;
        for &Split { row, radial, axial } in &coefficients {
            for axis in 0..3 {
                positions[3 * row + axis] =
                    center[axis] + radial[axis] * (scale as f32) + axial[axis];
            }
        }
        project(&mut positions, &budget)?;
        let total = area.measure_rows(&positions).map_err(Error::Invalid)?;
        if !total.is_finite() || total <= 0. {
            return Err(Error::Solve {
                message: "The selected patch has no measurable surface area.",
                reasons: 0,
            });
        }
        budget.check()?;
        Ok(total)
    })?;
    Ok(targets
        .iter()
        .map(|&Position { vertex: row, .. }| {
            Position::new(row, std::array::from_fn(|a| positions[3 * row + a]))
        })
        .collect())
}

/// Search the scale whose area matches `target`, leaving `evaluate` at the best one. A
/// surface can make the area jump between scales; the closest scale found then stands.
pub fn scale(
    target: f64,
    evaluate: &mut dyn FnMut(f64) -> Result<f64, Error>,
) -> Result<(), Error> {
    /// The tested scale with the area nearest the target, and that area's miss.
    struct Closest {
        scale: f64,
        miss: f64,
    }
    let accepted = |area: f64| (area / target - 1.).abs() <= 1e-6;
    let mut closest = Closest {
        scale: 1.,
        miss: f64::INFINITY,
    };
    let mut measure = |scale| -> Result<f64, Error> {
        let area = evaluate(scale)?;
        let miss = (area - target).abs();
        if miss < closest.miss {
            closest = Closest { scale, miss };
        }
        Ok(area)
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
    if low_total <= target && target <= high_total {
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
    }
    evaluate(closest.scale).map(drop)
}
