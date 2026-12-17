// SPDX-License-Identifier: CC0-1.0
use super::*;

#[test]
fn physical_smoothing_keeps_surface_and_fixed_points() {
    let points = vec![
        [0., 0., 0.],
        [0.5, 0., 0.],
        [1., 0., 0.],
        [1., 0.5, 0.],
        [1., 1., 0.],
        [0.5, 1., 0.],
        [0., 1., 0.],
        [0., 0.5, 0.],
        [0.7, 0.3, 0.],
    ];
    let faces = vec![
        vec![0, 1, 8, 7],
        vec![1, 2, 3, 8],
        vec![8, 3, 4, 5],
        vec![7, 8, 5, 6],
    ];
    let raw = Expanded::mapped(8, points.clone(), faces.clone());
    let result = run(&raw, &[], 2e-5, &[], &Budget::start(None))
        .unwrap()
        .unwrap();
    assert_eq!(&result.input.1[..8], &points[..8]);
    assert_eq!(result.input.2, faces);
    assert!((result.input.1[8][0] - 0.5).abs() < 1e-5);
    assert!((result.input.1[8][1] - 0.5).abs() < 1e-5);
    assert_eq!(result.input.1[8][2], 0.);
    let pinned = run(&raw, &[], 2e-5, &[8], &Budget::start(None))
        .unwrap()
        .unwrap();
    assert_eq!(pinned.input.1, points);
    let mut collapsed = points.clone();
    collapsed[1] = collapsed[0];
    let invalid = Expanded::mapped(8, collapsed, faces);
    assert!(matches!(
        run(&invalid, &[], 2e-5, &[], &Budget::start(None)),
        Ok(Err(Refusal::InvalidFace(0)))
    ));
    assert!(matches!(
        run(&raw, &[], 2e-5, &[], &Budget::start(Some(0.))),
        Err(Error::Timeout)
    ));
}
