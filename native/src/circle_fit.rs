// SPDX-License-Identifier: CC0-1.0
//! Least-squares regular polygon fit from owned ordered boundary coordinates.

pub(crate) fn fit(points: &[f32], radius: f64) -> Result<Vec<[f64; 3]>, &'static str> {
    let count = points.len() / 3;
    if !points.len().is_multiple_of(3) || count < 3 || points.iter().any(|p| !p.is_finite()) {
        return Err("The boundary needs at least three finite positions");
    }
    if !radius.is_finite() || radius < 0.0 {
        return Err("Radius must be a finite nonnegative distance");
    }
    let mut center = [0.0; 3];
    for point in points.as_chunks::<3>().0 {
        for axis in 0..3 {
            center[axis] += f64::from(point[axis]) / count as f64;
        }
    }
    let basis: Vec<_> = (0..count)
        .map(|i| {
            let (sin, cos) = (i as f64 * (std::f64::consts::TAU / count as f64)).sin_cos();
            [cos, sin]
        })
        .collect();
    let mut coefficients = [[0.0; 2]; 3];
    for (point, basis) in points.as_chunks::<3>().0.iter().zip(&basis) {
        for axis in 0..3 {
            for (column, value) in basis.iter().enumerate() {
                coefficients[axis][column] += (f64::from(point[axis]) - center[axis]) * value;
            }
        }
    }
    let a: f64 = coefficients.iter().map(|p| p[0] * p[0]).sum();
    let b: f64 = coefficients.iter().map(|p| p[0] * p[1]).sum();
    let c: f64 = coefficients.iter().map(|p| p[1] * p[1]).sum();
    let cross: [f64; 3] = std::array::from_fn(|axis| {
        let i = (axis + 1) % 3;
        let j = (axis + 2) % 3;
        coefficients[i][0] * coefficients[j][1] - coefficients[j][0] * coefficients[i][1]
    });
    let determinant: f64 = cross.iter().map(|value| value * value).sum();
    if determinant <= (a + c).powi(2) * 1e-12 || a + c <= 1e-24 {
        return Err(
            "Topopatch could not fit a stable plane for the circle. Check that the selected border encloses a patch with area.",
        );
    }
    let root = determinant.sqrt();
    let trace = (a + c + 2.0 * root).sqrt();
    let frame = coefficients.map(|p| {
        [
            (p[0] * (c + root) - p[1] * b) / (root * trace),
            (p[1] * (a + root) - p[0] * b) / (root * trace),
        ]
    });
    let radius = if radius == 0.0 {
        trace / count as f64
    } else {
        radius
    };
    Ok(basis
        .iter()
        .map(|p| {
            std::array::from_fn(|axis| {
                center[axis] + radius * (p[0] * frame[axis][0] + p[1] * frame[axis][1])
            })
        })
        .collect())
}

#[cfg(test)]
#[path = "../../tests/native_circle_fit.rs"]
mod tests;
