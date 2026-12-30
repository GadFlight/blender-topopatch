// SPDX-License-Identifier: CC0-1.0
//! The mirror seam rule and the cached reflections of a generated layout.
use _analysis::work_queue::*;
use pyo3::prelude::*;
use std::sync::Arc;

#[test]
fn mirror_seam_admission_rejects_only_faces_straddling_the_plane() {
    Python::initialize();
    let rim = vec![[-1., 0., 0.], [0., -1., 0.], [1., 0., 0.], [0., 1., 0.]];
    let straddling = Expanded::mapped(4, rim.clone(), vec![vec![0, 1, 2, 3]]);
    let split = Expanded::mapped(4, rim.clone(), vec![vec![0, 1, 3], vec![1, 2, 3]]);
    let seam = |layout: &Expanded, axes: &[usize]| {
        preserves_seam(&layout.input.points, &layout.input.faces, axes, 1e-5)
    };
    assert!(!seam(&straddling, &[0]));
    assert!(seam(&split, &[0]));
    // Only the listed axes are checked: nothing here straddles the Z plane.
    assert!(seam(&straddling, &[2]));
}

#[test]
fn retained_reflections_cache_only_immutable_input_and_policy() {
    let points = vec![[-1., -1., 0.], [1., -1., 0.], [1., 1., 0.], [-1., 1., 0.]];
    let candidate = Expanded::mapped(4, points.clone(), vec![vec![0, 1, 2, 3]]);
    let budget = _analysis::budget::Budget::start(None);
    let first = candidate
        .reflection_maps(&[1], 2e-5, &budget)
        .unwrap()
        .unwrap();
    let second = candidate
        .clone()
        .reflection_maps(&[1], 2e-5, &budget)
        .unwrap()
        .unwrap();
    assert!(Arc::ptr_eq(&first, &second));
    let other = candidate
        .reflection_maps(&[2], 2e-5, &budget)
        .unwrap()
        .unwrap();
    assert_ne!(*first, *other);
    let changed = Expanded::mapped(4, points, vec![vec![0, 1, 2]]);
    assert!(
        changed
            .reflection_maps(&[1], 2e-5, &budget)
            .unwrap()
            .is_none()
    );
    assert!(
        candidate
            .reflection_maps(&[1], 2e-5, &_analysis::budget::Budget::start(Some(0.)))
            .is_err()
    );
    let duplicate = Expanded::mapped(4, vec![[0.; 3]; 4], vec![vec![0, 1, 2, 3]]);
    assert!(
        duplicate
            .reflection_maps(&[1], 2e-5, &budget)
            .unwrap()
            .is_none()
    );
    assert!(
        duplicate
            .reflection_maps(&[1], 2e-5, &budget)
            .unwrap()
            .is_none()
    );
}
