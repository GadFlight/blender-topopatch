// SPDX-License-Identifier: CC0-1.0
#[test]
fn intrinsic_winding_and_rigid_rotation_are_not_restrictions() {
    let square = [[0., 0., 0.], [1., 0., 0.], [1., 1., 0.], [0., 1., 0.]];
    assert!(super::valid(&square));
    assert!(super::valid(&square.into_iter().rev().collect::<Vec<_>>()));
    assert!(super::valid(&square.map(|p| [p[0], 0., p[1]])));
    assert!(!super::valid(&[square[0], square[2], square[1], square[3]]));
}

#[test]
fn near_collapsed_publication_triangle_is_rejected_consistently() {
    let points = [
        [-0.05585161, -1.7470974, -0.74993277],
        [-0.06691436, -1.7041856, -0.73444325],
        [-0.07464975, -1.6965169, -0.73825645],
        [-0.039492477, -1.7262611, -0.73862964],
    ];
    assert!(!super::valid(&points));
    assert!(!super::valid(&[[0.; 3]; 4]));
}

#[test]
fn rounding_wide_sliver_is_collapsed() {
    // A wall quad flattened onto its rim: the second corner pair differs only by rounding.
    let half = std::f32::consts::FRAC_1_SQRT_2;
    let a = [1., 0., 0.];
    let b = [half, half, 0.];
    let sliver = [
        a,
        b,
        [f32::from_bits(half.to_bits() + 1), half, 0.],
        [1., 1e-8, 0.],
    ];
    assert!(!super::valid(&sliver));
    assert!(!super::valid(&[sliver[1], sliver[2], sliver[3], sliver[0]]));
    // A thin but resolved face remains valid.
    assert!(super::valid(&[a, b, [half, half, 1e-3], [1., 0., 1e-3]]));
}

#[test]
fn publication_checks_the_normal_after_rounding_to_mesh_precision() {
    let check = |y: f32| {
        let points = [
            [0., y, 0.],
            [1., y, 0.],
            [1., y + 0.5, 1.],
            [0., y + 0.5, 1.],
        ];
        crate::validation::checked_faces_owned(
            &points,
            vec![vec![0, 1, 2, 3]],
            Some([0., 0., 1.]),
            &crate::budget::Budget::start(None),
        )
        .unwrap()
    };
    assert_eq!(check(0.), (true, Some(vec![vec![0, 1, 2, 3]])));
    assert_eq!(check(16_777_216.), (true, None));
}
