// SPDX-License-Identifier: CC0-1.0
//! Regular fitting preserves winding, scale, center and explicit validation failures.
use _analysis::circle_fit::fit;

#[test]
fn circle_fit_recovers_a_translated_tilted_circle() {
    let points = [4., 2., 3., 1., 2., 6., -2., 2., 3., 1., 2., 0.];
    let fitted = fit(&points, 0.).unwrap();
    for (actual, expected) in fitted.iter().flatten().zip(points.iter()) {
        assert!((actual - f64::from(*expected)).abs() < 1e-12);
    }
    for point in fit(&points, 5.).unwrap() {
        let radius = ((point[0] - 1.).powi(2) + (point[2] - 3.).powi(2)).sqrt();
        assert!((radius - 5.).abs() < 1e-12);
        assert!((point[1] - 2.).abs() < 1e-12);
    }
}

#[test]
fn circle_fit_rejects_short_nonfinite_collinear_and_invalid_radius() {
    assert!(fit(&[0.; 8], 0.).is_err());
    assert!(fit(&[0.; 10], 0.).is_err());
    assert!(fit(&[0.; 12], 0.).is_err());
    assert!(fit(&[0., 0., 0., 1., 0., 0., 2., 0., 0.], 0.).is_err());
    let points = [1., 0., 0., 0., 1., 0., -1., 0., 0., 0., -1., 0.];
    for radius in [-1., f64::NAN, f64::INFINITY] {
        assert!(fit(&points, radius).is_err());
    }
    let mut invalid = points;
    invalid[2] = f32::NAN;
    assert!(fit(&invalid, 0.).is_err());
}
