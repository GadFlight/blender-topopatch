// SPDX-License-Identifier: CC0-1.0
use super::*;

#[test]
fn square_and_reciprocal_scale() {
    let faces = [[0, 1, 2, 3]];
    let points = [[0., 0., 0.], [1., 0., 0.], [1., 1., 0.], [0., 1., 0.]];
    assert_eq!(
        measure(&points, &faces, None).unwrap(),
        (1., 0., 0., 0., 0.)
    );
    let small = measure(&points, &faces, Some(2.)).unwrap();
    let large = measure(&points, &faces, Some(0.5)).unwrap();
    assert_eq!(small.1, large.1);
    assert!(measure(&points, &faces, Some(0.)).is_err());
    let diamond = [[0., 0., 0.], [1., 0., 0.], [1.99, 0.1, 0.], [0.99, 0.1, 0.]];
    assert!(measure(&diamond, &faces, None).unwrap().2 > 2.);
}

#[test]
fn quad_area_is_independent_of_start_and_winding() {
    let points = [[0., 0., 0.], [2., 0., 0.], [1., 1., 1.], [0., 1., 0.]];
    // Average the areas from both possible diagonal tessellations.
    let expected = (3. * 2f64.sqrt() + 6f64.sqrt() + 2.) / 4.;
    for reverse in [false, true] {
        for start in 0..4 {
            let face = std::array::from_fn(|i| (start + if reverse { 4 - i } else { i }) % 4);
            let value = measure(&points, &[face], None).unwrap();
            assert!((value.0 - expected).abs() < 1e-14);
            assert_eq!(value.1, 0.);
        }
    }
}
