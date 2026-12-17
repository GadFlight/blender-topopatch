// SPDX-License-Identifier: CC0-1.0
//! Shared physical fill ranking. Keep the terms and scales in sync with fill_score.py.
use crate::{Point64, errors::Error};

pub(crate) const DENSITY_BAND: f64 = 1.08;
const DENSITY_SCALE: f64 = 2.;
const TRIANGLE_SCALE: f64 = 2.;
const STOP_FRACTION: f64 = 0.1;
const STOP: f64 = 0.04;
const STOP_ROOT: f64 = 0.06;
const POLE: f64 = 0.22;

pub(crate) type Parameters = (f64, f64, Option<f64>, f64, f64, f64, f64, f64, f64, f64);
pub(crate) fn parameters(limit: f64, weight: f64, target: Option<f64>) -> Parameters {
    (
        limit,
        weight,
        target,
        DENSITY_BAND,
        DENSITY_SCALE,
        TRIANGLE_SCALE,
        STOP_FRACTION,
        STOP,
        STOP_ROOT,
        POLE,
    )
}

pub(crate) fn density_cost(miss: f64) -> f64 {
    DENSITY_SCALE * miss / DENSITY_BAND.ln()
}

pub(crate) fn density_miss(median: f64, target: f64) -> f64 {
    ((median / target).ln().abs() - DENSITY_BAND.ln()).max(0.)
}

#[derive(Default, Clone, Copy, Debug, PartialEq)]
pub(crate) struct Goal {
    pub expected_triangles: usize,
    pub surface_cost: f64,
    pub allowances: usize,
}

/// Admission comes first. Within the density interval only physical quality counts.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Rank {
    pub base: f64,
    pub gap: f64,
    pub weight: f64,
    pub tolerance: f64,
    pub target: Option<f64>,
    pub extra: f64,
    pub excess: f64,
    pub cost: f64,
    pub density: f64,
}

impl PartialEq for Rank {
    fn eq(&self, other: &Self) -> bool {
        self.key() == other.key()
    }
}
impl PartialOrd for Rank {
    fn partial_cmp(&self, other: &Self) -> Option<std::cmp::Ordering> {
        self.key().partial_cmp(&other.key())
    }
}
impl Rank {
    pub fn key(self) -> [f64; 3] {
        [self.excess, self.cost, self.density]
    }
    pub fn measured(
        excess: f64,
        target: Option<f64>,
        faces: usize,
        base: f64,
        gap: f64,
        budget: &crate::budget::Budget,
    ) -> Self {
        let (tolerance, weight, _) = budget.surface_fit();
        let density = target.map_or(0., |n| density_miss(faces as f64, n));
        Self {
            excess,
            target,
            base,
            gap,
            tolerance,
            weight,
            density,
            extra: 0.,
            cost: base + weight * gap + density_cost(density),
        }
    }
    pub fn with_spacing(self, ratio: f64, deviation: f64) -> Self {
        let density = density_miss(ratio, 1.);
        let cost = self.base + self.weight * self.gap + self.extra + density_cost(density);
        Self {
            density,
            cost,
            ..self
        }
        .adjusted(deviation.ln())
    }
    pub fn adjusted(self, extra: f64) -> Self {
        Self {
            extra: self.extra + extra,
            cost: self.cost + extra,
            ..self
        }
    }
    #[cfg(test)]
    pub fn from_cost(excess: f64, density: Option<(f64, usize)>, cost: f64) -> Self {
        Self::measured(
            excess,
            density.map(|d| d.0),
            density.map_or(1, |d| d.1),
            cost,
            0.,
            &crate::budget::Budget::start(None),
        )
    }
}
pub(crate) fn max_error(miss: f64) -> f64 {
    DENSITY_BAND.ln() + miss + 1e-12
}

impl Goal {
    pub(crate) fn penalty(self, triangles: usize) -> f64 {
        let difference = triangles.abs_diff(self.expected_triangles);
        TRIANGLE_SCALE * (difference as f64).sqrt() + self.surface_cost + self.allowances as f64
    }
}

#[derive(Default, Clone, Copy, Debug, PartialEq)]
pub(crate) struct Cells {
    pub cost: f64,
    pub triangles: usize,
}

pub(crate) fn cost(path: f64, considered: usize, exits: usize, poles: usize, shape: f64) -> f64 {
    let stops = (considered - exits) as f64;
    path + STOP_FRACTION * stops / considered.max(1) as f64
        + STOP * stops
        + STOP_ROOT * stops.sqrt()
        + POLE * poles as f64
        + shape
}

fn delta(a: Point64, b: Point64) -> Point64 {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}
fn dot(a: Point64, b: Point64) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}
fn cross(a: Point64, b: Point64) -> Point64 {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

/// Log aspect is deliberately mild for rectangles. The oriented turn distinguishes
/// a reflex corner from a convex one even when their absolute sines are identical.
pub(crate) fn cell(points: &[Point64], f: &[usize]) -> (f64, f64) {
    let n = f.len();
    let normal = if n == 4 {
        cross(
            delta(points[f[2]], points[f[0]]),
            delta(points[f[3]], points[f[1]]),
        )
    } else {
        [0.; 3]
    };
    let norm = dot(normal, normal).sqrt();
    let (mut worst, mut exceptional) = (0_f64, 0_f64);
    for i in 0..n {
        let a = points[f[i]];
        let u = delta(points[f[(i + 1) % n]], a);
        let v = delta(points[f[(i + n - 1) % n]], a);
        let (uu, vv) = (dot(u, u), dot(v, v));
        if uu.min(vv) <= 0. {
            return (20., 4.);
        }
        let scale = (uu * vv).sqrt();
        let cosine = (dot(u, v) / scale).clamp(-1., 1.);
        let sine = (1. - cosine * cosine).max(0.).sqrt();
        let aspect = 0.5 * (uu / vv).ln().abs();
        let skew = if n == 4 { -sine.max(0.1).ln() } else { 0. };
        worst = worst.max(skew + 0.18 * aspect + 0.55 * (aspect - 3_f64.ln()).max(0.));
        if n == 4 {
            let turn = dot(cross(u, v), normal);
            if turn < -1e-6 * scale * norm || (turn <= 1e-6 * scale * norm && cosine < 0.) {
                let reflex = if turn < -1e-6 * scale * norm {
                    3. * (-cosine).acos()
                } else {
                    0.
                };
                worst =
                    worst.max(-0.1_f64.ln() + 0.18 * aspect + 0.55 * (aspect - 3_f64.ln()).max(0.));
                exceptional += 2. + reflex;
            }
        }
    }
    (worst, exceptional)
}

pub(crate) fn distribution(mut values: Vec<f64>, defects: f64) -> f64 {
    if values.is_empty() {
        return 0.;
    }
    values.sort_unstable_by(f64::total_cmp);
    let n = values.len();
    let tail = n.div_ceil(20);
    2. * values[(n - 1) / 2]
        + 0.5 * values[n - n / 10 - 1]
        + 0.35 * values[n - tail..].iter().sum::<f64>() / tail as f64
        // A seam can improve a few cells without crossing any percentile.
        + 0.1 * values.iter().sum::<f64>() / n as f64
        + defects.sqrt()
}

pub(crate) fn cells(
    points: &[Point64],
    faces: &[Vec<usize>],
    check: &impl Fn() -> Result<(), Error>,
) -> Result<Cells, Error> {
    let mut values = Vec::with_capacity(faces.len());
    let mut defects = 0.;
    let mut triangles = 0;
    for (i, f) in faces.iter().enumerate() {
        if i % 256 == 0 {
            check()?;
        }
        let (value, extra) = cell(points, f);
        values.push(value);
        defects += extra;
        triangles += usize::from(f.len() == 3);
    }
    Ok(Cells {
        cost: distribution(values, defects),
        triangles,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn joined_quality_can_outweigh_a_count_miss() {
        let score = |error, faces, cost| Rank::from_cost(error, Some((144., faces)), cost);
        assert!(score(0., 136, 2.) < score(0., 144, 3.));
        assert!(score(0., 144, 2.) < score(0., 128, 1.));
        assert!(score(0., 128, 1.) < score(0., 144, 4.));
        assert!(score(0., 128, 1.) < score(0.01, 144, 0.));
        assert_eq!(Rank::from_cost(0., None, 2.), score(0., 136, 2.));
    }

    #[test]
    fn straight_and_reflex_corners_are_explicit_defects() {
        let measure = |y| {
            cell(
                &[[0., 0., 0.], [1., y, 0.], [2., 0., 0.], [1., 1., 0.]],
                &[0, 1, 2, 3],
            )
        };
        assert_eq!(measure(-1.), (0., 0.));
        assert_eq!(measure(0.).1, 2.);
        assert!(measure(0.5).1 > 2.);
        assert!(distribution(vec![0.; 100], 2.) > 0.);
    }
    #[test]
    fn goal_is_explicit() {
        let fan = Goal {
            expected_triangles: 8,
            ..Goal::default()
        };
        assert_eq!(fan.penalty(8), 0.);
        assert!(fan.penalty(7) > 0. && fan.penalty(9) > 0.);
        assert!(Goal::default().penalty(8) > 0.);
        let budget = crate::budget::Budget::start(None);
        let tight = Goal {
            surface_cost: budget.surface_cost(0.1),
            ..Default::default()
        };
        let loose = Goal {
            surface_cost: budget.surface_cost(0.2),
            ..Default::default()
        };
        assert!(cost(0., 0, 0, 3, 0.) + tight.penalty(0) < loose.penalty(0));
        assert!(cost(0., 0, 0, 4, 0.) + tight.penalty(0) > loose.penalty(0));
        assert_eq!(density_miss(85., 80.), 0.);
        assert!(density_miss(200., 80.) > 0.);
    }
}
