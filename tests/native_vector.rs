// SPDX-License-Identifier: CC0-1.0
//! Mixed-precision scaling must retain the float-factor rounding used by geometry callers.
use _analysis::vector::{python_sum, scale};

#[test]
fn scaling_rounds_the_factor_before_multiplication() {
    let factor = 1. + 2f64.powi(-24);
    let result = scale([3., -3., -0.], factor);
    assert_eq!(
        result.map(f32::to_bits),
        [3f32.to_bits(), (-3f32).to_bits(), (-0f32).to_bits()]
    );
    assert_ne!(result[0], (3. * factor) as f32);
    let overflow = scale([0., 1., -1.], f64::MAX);
    assert!(overflow[0].is_nan());
    assert_eq!(overflow[1], f32::INFINITY);
    assert_eq!(overflow[2], f32::NEG_INFINITY);
}

#[test]
fn means_preserve_caller_order_and_float_accumulation() {
    let points = [[16_777_216., 2., -3.], [1., 4., 0.], [-16_777_216., 6., 3.]];
    assert_eq!(_analysis::vector::mean(points.into_iter()), [0., 4., 0.]);
    assert_eq!(
        _analysis::vector::mean(points.into_iter().rev())[0],
        1f32 / 3.
    );
    assert!(
        _analysis::vector::mean([].into_iter())
            .iter()
            .all(|v| v.is_nan())
    );
}

#[test]
fn python_sum_cancellation_and_nonfinite_results() {
    // Expected results checked against CPython 3.15's built-in sum.
    assert_eq!(python_sum([]), 0.);
    assert_eq!(python_sum([1e16, 1., -1e16]), 1.);
    assert_eq!(python_sum([f64::INFINITY]), f64::INFINITY);
    assert_eq!(python_sum([f64::NEG_INFINITY]), f64::NEG_INFINITY);
    assert_eq!(python_sum([1e308, 1e308]), f64::INFINITY);
    assert!(python_sum([f64::INFINITY, f64::NEG_INFINITY]).is_nan());
    assert!(python_sum([f64::NAN]).is_nan());
    assert_eq!(python_sum([-0.]).to_bits(), 0f64.to_bits());
}

#[test]
fn point_order_is_lexicographic_and_survives_nan() {
    use _analysis::vector::point_cmp;
    use std::cmp::Ordering::{Equal, Greater, Less};
    assert_eq!(point_cmp(&[1., 2., 3.], &[1., 2., 4.]), Less);
    assert_eq!(point_cmp(&[0., -0., 5.], &[-0., 0., 5.]), Equal);
    assert_eq!(point_cmp(&[f32::NAN, 0., 0.], &[9., 0., 0.]), Greater);
}
