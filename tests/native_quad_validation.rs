// SPDX-License-Identifier: CC0-1.0
//! Exact publication decisions and cooperative stopping on owned quad rows.
use super::*;

#[test]
fn quad_checks_accept_regular_and_reject_crossed_reversed_or_collapsed() {
    let points = [[0., 0., 0.], [1., 0., 0.], [1., 1., 0.], [0., 1., 0.]];
    assert_eq!(
        quad_checks_owned(&points, &[vec![0, 1, 2, 3]], [0., 0., 1.], &|| Ok(())).unwrap(),
        Some((true, vec![]))
    );
    for face in [vec![0, 2, 1, 3], vec![3, 2, 1, 0], vec![0, 1, 1, 3]] {
        assert_eq!(
            quad_checks_owned(&points, &[face], [0., 0., 1.], &|| Ok(())).unwrap(),
            Some((false, vec![]))
        );
    }
    assert_eq!(
        quad_checks_owned(&points, &[vec![0, 1, 2]], [0., 0., 1.], &|| Ok(())).unwrap(),
        None
    );
}

#[test]
fn uncertain_thin_quad_is_completed_without_python_fallback() {
    let points = [[0., 0., 0.], [1., 0., 0.], [1., 1e-9, 0.], [0., 1e-9, 0.]];
    let checked = quad_checks_owned(&points, &[vec![0, 1, 2, 3]], [0., 0., 1.], &|| Ok(()))
        .unwrap()
        .unwrap();
    assert!(checked.0);
    assert!(checked.1.is_empty());
    assert!(canonical_valid(&points, [0., 0., 1.], 1e-9));
    assert!(!canonical_valid(&points, [0., 0., 1.], 1.));
    assert!(!canonical_valid(&points, [0., 0., -1.], 1e-9));
    assert!(!canonical_valid(&points, [0.; 3], 1e-9));
    assert!(!canonical_valid(
        &[points[0], points[2], points[1], points[3]],
        [0., 0., 1.],
        1e-9
    ));
}

#[test]
fn quad_validation_checks_cancellation_inside_the_face_batch() {
    let points = [[0., 0., 0.], [1., 0., 0.], [1., 1., 0.], [0., 1., 0.]];
    let calls = std::cell::Cell::new(0);
    let check = || {
        calls.set(calls.get() + 1);
        if calls.get() >= 3 {
            Err(Error::Timeout)
        } else {
            Ok(())
        }
    };
    assert_eq!(
        quad_checks_owned(&points, &vec![vec![0, 1, 2, 3]; 200], [0., 0., 1.], &check),
        Err(Error::Timeout)
    );
    assert_eq!(calls.get(), 3);
}
