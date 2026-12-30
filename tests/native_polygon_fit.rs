// SPDX-License-Identifier: CC0-1.0
use _analysis::polygon_fit::*;
use _analysis::{
    budget::Budget,
    vector::{mathutils_dot, mathutils_length, sub},
};
use nalgebra::DMatrix;
#[test]
fn regularity_derivatives_match_central_differences() {
    for count in [3, 4, 7, 16] {
        let points = DMatrix::from_fn(count, 2, |i, axis| {
            let angle = std::f64::consts::TAU * i as f64 / count as f64;
            if axis == 0 {
                1.7 * angle.cos()
            } else {
                angle.sin()
            }
        });
        for (wa, we) in [(0., 1.), (1., 0.), (3., 2.), (10000., 10000.)] {
            let values = Equations::new(&points, &points, wa, we)
                .ok()
                .expect("valid regularity fixture");
            let jacobian = values.jacobian(wa, we);
            for column in 0..2 * count {
                let mut plus = points.clone();
                let mut minus = points.clone();
                plus[(column / 2, column % 2)] += 1e-6;
                minus[(column / 2, column % 2)] -= 1e-6;
                let difference = (Equations::new(&plus, &points, wa, we)
                    .ok()
                    .expect("valid regularity fixture")
                    .residual
                    - Equations::new(&minus, &points, wa, we)
                        .ok()
                        .expect("valid regularity fixture")
                        .residual)
                    / 2e-6;
                for row in 0..4 * count {
                    assert!(
                        (difference[row] - jacobian[(row, column)]).abs()
                            < 1e-7 * wa.max(we).max(1.)
                    );
                }
            }
        }
    }
}

#[test]
fn polygon_regularity_and_cancellation() {
    for count in [3, 4, 7, 16] {
        let points: Vec<_> = (0..count)
            .map(|i| {
                let angle = std::f32::consts::TAU * i as f32 / count as f32;
                [1.7 * angle.cos(), angle.sin(), 0.]
            })
            .collect();
        assert_eq!(
            fit(&points, 0., 0., &Budget::start(None))
                .ok()
                .expect("valid regularity fixture"),
            points
        );
        let result = fit(&points, 1., 1., &Budget::start(None))
            .ok()
            .expect("valid regularity fixture");
        let edges: Vec<_> = (0..count)
            .map(|i| sub(result[(i + 1) % count], result[i]))
            .collect();
        let lengths: Vec<_> = edges.iter().map(|&p| mathutils_length(p)).collect();
        let mean = lengths.iter().sum::<f64>() / count as f64;
        assert!(lengths.iter().all(|v| (v / mean - 1.).abs() < 1e-4));
        for i in 0..count {
            let turn = (mathutils_dot(edges[i], edges[(i + 1) % count])
                / (lengths[i] * lengths[(i + 1) % count]))
                .clamp(-1., 1.)
                .acos();
            assert!((turn - std::f64::consts::TAU / count as f64).abs() < 1e-4);
        }
        assert!(fit(&points, 0.5, 0.5, &Budget::start(Some(0.))).is_err());
    }
    let collapsed = DMatrix::zeros(4, 2);
    assert!(Equations::new(&collapsed, &collapsed, 1., 1.).is_err());
}
