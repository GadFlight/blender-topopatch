// SPDX-License-Identifier: CC0-1.0
//! Best-fit corner planes and the existing bounded regularity least-squares objective.
use crate::{
    Point,
    budget::Budget,
    errors::Error,
    region_context::{Problem, RegionContext},
    vector::{cross, mathutils_dot, mathutils_length, mathutils_normalized, sub},
};
use nalgebra::{DMatrix, DVector};

pub(crate) struct Corners {
    pub rows: Vec<usize>,
    pub center: Point,
    pub u: Point,
    pub v: Point,
}
pub(crate) fn ordered(
    source: &RegionContext,
    vertices: Vec<usize>,
    budget: &Budget,
) -> Result<Corners, Problem> {
    if vertices.len() < 3 {
        return Err(Problem::message(
            "Select at least three corner vertices, with no intervening vertices selected.",
        ));
    }
    if vertices.len() > 256 {
        return Err(Problem::message(
            "Select at most 256 polygon corners; leave intermediate side vertices unselected.",
        ));
    }
    if vertices
        .iter()
        .any(|&v| v >= source.flags.hidden_vertices.len())
    {
        return Err(Error::Invalid("Invalid polygon corner rows").into());
    }
    let mut center = [0f32; 3];
    for &v in &vertices {
        let p = source.point(v);
        for a in 0..3 {
            center[a] += p[a];
        }
    }
    center = center.map(|v| v * (1f32 / vertices.len() as f32));
    let points: Vec<_> = vertices
        .iter()
        .map(|&v| sub(source.point(v), center))
        .collect();
    if points.iter().flatten().any(|v| !v.is_finite()) {
        return Err(Problem::message(
            "A selected polygon corner has a nonfinite position.",
        ));
    }
    budget.check()?;
    let matrix = DMatrix::from_fn(vertices.len(), 3, |i, a| f64::from(points[i][a]));
    let decomposition = matrix.svd(false, true);
    budget.check()?;
    if decomposition.singular_values[1] <= (decomposition.singular_values[0] * 1e-6).max(1e-12) {
        return Err(Problem::message(
            "The selected polygon corners are coincident or nearly collinear.",
        ));
    }
    let axes = decomposition
        .v_t
        .ok_or(Error::Invalid("Missing polygon plane decomposition"))?;
    let u = std::array::from_fn(|a| axes[(0, a)] as f32);
    let mut normal = std::array::from_fn(|a| axes[(2, a)] as f32);
    let normals =
        crate::local_relaxation::LocalRelaxation::normals_at(&source.mesh, &vertices, budget)?;
    let mut average = [0f32; 3];
    for p in normals {
        for a in 0..3 {
            average[a] += p[a];
        }
    }
    if mathutils_dot(normal, average) < 0. {
        normal = normal.map(|v| -v);
    }
    let v = mathutils_normalized(cross(normal, u));
    let angle = |row| {
        let p = sub(source.point(row), center);
        mathutils_dot(p, v).atan2(mathutils_dot(p, u))
    };
    let mut rows = vertices;
    rows.sort_by(|&a, &b| angle(a).total_cmp(&angle(b)));
    let scale = points
        .iter()
        .map(|&p| mathutils_length(p))
        .fold(0f64, f64::max);
    for i in 0..rows.len() {
        let a = source.point(rows[i]);
        let b = source.point(rows[(i + 1) % rows.len()]);
        let c = source.point(rows[(i + 2) % rows.len()]);
        if mathutils_dot(cross(sub(b, a), sub(c, b)), normal) <= scale * scale * 1e-8 {
            return Err(Problem::message(
                "Select the corners of one convex polygon; leave interior and intermediate side vertices unselected.",
            ));
        }
    }
    Ok(Corners { rows, center, u, v })
}
struct Equations {
    residual: DVector<f64>,
    edges: DMatrix<f64>,
    lengths: Vec<f64>,
}
impl Equations {
    fn new(
        points: &DMatrix<f64>,
        source: &DMatrix<f64>,
        wa: f64,
        we: f64,
    ) -> Result<Self, Problem> {
        let count = points.nrows();
        let edges = DMatrix::from_fn(count, 2, |i, a| {
            points[((i + 1) % count, a)] - points[(i, a)]
        });
        let lengths: Vec<_> = (0..count)
            .map(|i| (edges[(i, 0)].powi(2) + edges[(i, 1)].powi(2)).sqrt())
            .collect();
        if lengths.iter().any(|&v| v < 1e-10) {
            return Err(Problem::message(
                "Regularizing these corners would collapse a polygon side.",
            ));
        }
        let phases: Vec<_> = (0..count)
            .map(|i| edges[(i, 1)].atan2(edges[(i, 0)]))
            .collect();
        let average = lengths.iter().sum::<f64>() / count as f64;
        let mut residual = DVector::zeros(4 * count);
        for i in 0..count {
            let previous = (i + count - 1) % count;
            for a in 0..2 {
                residual[2 * i + a] = points[(i, a)] - source[(i, a)];
            }
            let turn = phases[i] - phases[previous] - std::f64::consts::TAU / count as f64;
            residual[2 * count + i] = wa * turn.sin().atan2(turn.cos());
            residual[3 * count + i] = we * (lengths[i] - average);
        }
        Ok(Self {
            residual,
            edges,
            lengths,
        })
    }

    fn jacobian(&self, wa: f64, we: f64) -> DMatrix<f64> {
        let count = self.lengths.len();
        let mut length_j = DMatrix::zeros(count, 2 * count);
        let mut phase_j = DMatrix::zeros(count, 2 * count);
        for i in 0..count {
            let j = (i + 1) % count;
            let unit = [
                self.edges[(i, 0)] / self.lengths[i],
                self.edges[(i, 1)] / self.lengths[i],
            ];
            let gradient = [-unit[1] / self.lengths[i], unit[0] / self.lengths[i]];
            for a in 0..2 {
                length_j[(i, 2 * i + a)] = -unit[a];
                length_j[(i, 2 * j + a)] = unit[a];
                phase_j[(i, 2 * i + a)] = -gradient[a];
                phase_j[(i, 2 * j + a)] = gradient[a];
            }
        }
        let means: Vec<_> = (0..2 * count)
            .map(|j| (0..count).map(|i| length_j[(i, j)]).sum::<f64>() / count as f64)
            .collect();
        let mut jacobian = DMatrix::zeros(4 * count, 2 * count);
        for i in 0..count {
            let previous = (i + count - 1) % count;
            for a in 0..2 {
                jacobian[(2 * i + a, 2 * i + a)] = 1.;
            }
            for j in 0..2 * count {
                jacobian[(2 * count + i, j)] = wa * (phase_j[(i, j)] - phase_j[(previous, j)]);
                jacobian[(3 * count + i, j)] = we * (length_j[(i, j)] - means[j]);
            }
        }
        jacobian
    }
}
pub(crate) fn fit(
    points: &[Point],
    angles: f64,
    equal: f64,
    budget: &Budget,
) -> Result<Vec<Point>, Problem> {
    if points.len() < 3 || !(0. ..=1.).contains(&angles) || !(0. ..=1.).contains(&equal) {
        return Err(Problem::message(
            "A polygon needs at least three corners and regularity between 0 and 1.",
        ));
    }
    if angles == 0. && equal == 0. {
        return Ok(points.to_vec());
    }
    let count = points.len();
    let center: [f64; 2] =
        std::array::from_fn(|a| points.iter().map(|p| f64::from(p[a])).sum::<f64>() / count as f64);
    let scale = points
        .iter()
        .map(|p| {
            ((f64::from(p[0]) - center[0]).powi(2) + (f64::from(p[1]) - center[1]).powi(2)).sqrt()
        })
        .fold(0f64, f64::max);
    if !scale.is_finite() || scale <= 1e-12 {
        return Err(Problem::message(
            "The selected corners do not span a usable polygon.",
        ));
    }
    let source = DMatrix::from_fn(count, 2, |i, a| {
        (f64::from(points[i][a]) - center[a]) / scale
    });
    let (wa, we) = (
        (angles / (1. - angles).max(1e-8)).sqrt(),
        (equal / (1. - equal).max(1e-8)).sqrt(),
    );
    let mut current = source.clone();
    for _ in 0..60 {
        budget.check()?;
        let equations = Equations::new(&current, &source, wa, we)?;
        let jacobian = equations.jacobian(wa, we);
        let residual = equations.residual;
        let decomposition = jacobian.svd(true, true);
        budget.check()?;
        let epsilon = decomposition.singular_values.amax() * 1e-12;
        let delta = decomposition.solve(&(-&residual), epsilon).map_err(|_| {
            Error::Solve(
                "The polygon corner calculation could not find a stable solution.",
                0,
            )
        })?;
        if delta.amax() < 1e-9 {
            break;
        }
        let energy = residual.dot(&residual);
        let mut step = 1.;
        let mut accepted = false;
        for _ in 0..16 {
            budget.check()?;
            let trial =
                DMatrix::from_fn(count, 2, |i, a| current[(i, a)] + step * delta[2 * i + a]);
            if let Ok(trial_equations) = Equations::new(&trial, &source, wa, we)
                && trial_equations.residual.dot(&trial_equations.residual) < energy
            {
                current = trial;
                accepted = true;
                break;
            }
            step *= 0.5;
        }
        if !accepted {
            break;
        }
    }
    let residual = Equations::new(&current, &source, wa, we)?.residual;
    if angles == 1. && residual.rows(2 * count, count).amax() / wa > 1e-4
        || equal == 1. && residual.rows(3 * count, count).amax() / we > 1e-4
    {
        return Err(Problem::message(
            "The selected corners did not converge to the requested regularity. Try less regularity or a less distorted corner arrangement.",
        ));
    }
    Ok((0..count)
        .map(|i| {
            [
                (current[(i, 0)] * scale + center[0]) as f32,
                (current[(i, 1)] * scale + center[1]) as f32,
                0.,
            ]
        })
        .collect())
}

#[cfg(test)]
#[path = "../../tests/native_polygon_fit.rs"]
mod tests;
