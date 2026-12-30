// SPDX-License-Identifier: CC0-1.0
use _analysis::local_relaxation::source::*;
use _analysis::{budget::Budget, errors::Error};
use std::collections::HashSet;
#[test]
fn unchanged_degenerate_face_does_not_cancel_other_moves() {
    let mesh = _analysis::splice::from_patch(
        vec![
            [0., 0., 0.],
            [1., 0., 0.],
            [2., 0., 0.],
            [3., 0., 0.],
            [0., 2., 0.],
            [2., 2., 0.],
            [2., 4., 0.],
            [0., 4., 0.],
        ],
        vec![vec![0, 1, 2, 3], vec![4, 5, 6, 7]],
    )
    .unwrap();
    let budget = Budget::start(None);
    let mut owner = capture(&mesh, vec![0, 4], Vec::new(), None, &budget).unwrap();
    let result = owner
        .run_owned(1e-5, false, None, 20, &budget)
        .ok()
        .unwrap();
    assert_eq!(result[..4], owner.source[..4]);
    assert_ne!(result[4], owner.source[4]);
    assert!(_analysis::face_checks::valid(&result[4..8]));
}

#[test]
fn preserved_defects_must_remain_bitwise_unchanged() {
    let mesh = _analysis::splice::from_patch(
        vec![[0., 0., 0.], [1., 1., 0.], [0., 1., 0.], [1., 0., 0.]],
        vec![vec![0, 1, 2, 3]],
    )
    .unwrap();
    let budget = Budget::start(None);
    let owner = capture(&mesh, vec![0], Vec::new(), None, &budget).unwrap();
    let preserved = HashSet::from([0]);
    assert!(check(&owner, &owner.source, &[0], &preserved, &budget).is_ok());
    assert!(matches!(
        check(&owner, &owner.source, &[0], &HashSet::new(), &budget),
        Err(Error::Solve { .. })
    ));
    let mut moved = owner.source.clone();
    let row = owner.source_rows.iter().position(|&v| v == 0).unwrap();
    moved[row][0] += 0.00001;
    assert!(matches!(
        check(&owner, &moved, &[0], &preserved, &budget),
        Err(Error::Solve { .. })
    ));
}
