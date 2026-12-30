// SPDX-License-Identifier: CC0-1.0
fn shown_triangles(points: &[_analysis::Point]) -> Option<Vec<[usize; 3]>> {
    _analysis::face_checks::shown_triangles(points).map(Iterator::collect)
}

#[test]
fn large_polygon_enumeration_is_interruptible() {
    let ring: Vec<_> = (0..512)
        .map(|i| {
            let (y, x) = (i as f32 * std::f32::consts::TAU / 512.).sin_cos();
            [x, y, 0.]
        })
        .collect();
    assert!(matches!(
        _analysis::face_checks::shown_checked(&ring, &|| Err(_analysis::errors::Error::Timeout)),
        Err(_analysis::errors::Error::Timeout)
    ));
}
#[test]
fn intrinsic_winding_and_rigid_rotation_are_not_restrictions() {
    let square = [[0., 0., 0.], [1., 0., 0.], [1., 1., 0.], [0., 1., 0.]];
    assert!(_analysis::face_checks::valid(&square));
    assert!(_analysis::face_checks::valid(
        &square.into_iter().rev().collect::<Vec<_>>()
    ));
    assert!(_analysis::face_checks::valid(
        &square.map(|p| [p[0], 0., p[1]])
    ));
    assert!(!_analysis::face_checks::valid(&[
        square[0], square[2], square[1], square[3]
    ]));
}

#[test]
fn near_collapsed_publication_triangle_is_rejected_consistently() {
    let points = [
        [-0.05585161, -1.7470974, -0.74993277],
        [-0.06691436, -1.7041856, -0.73444325],
        [-0.07464975, -1.6965169, -0.73825645],
        [-0.039492477, -1.7262611, -0.73862964],
    ];
    assert!(!_analysis::face_checks::valid(&points));
    assert!(!_analysis::face_checks::valid(&[[0.; 3]; 4]));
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
    assert!(!_analysis::face_checks::valid(&sliver));
    assert!(!_analysis::face_checks::valid(&[
        sliver[1], sliver[2], sliver[3], sliver[0]
    ]));
    // A thin but resolved face remains valid.
    assert!(_analysis::face_checks::valid(&[
        a,
        b,
        [half, half, 1e-3],
        [1., 0., 1e-3]
    ]));
}

#[test]
fn the_published_split_of_a_warped_polygon_is_judged() {
    // Corner 0 is reflex seen flat along the Newell normal, yet the published split fans
    // from it and folds along a diagonal outside the Newell outline.
    let warped = [
        [-4.1566, -4.4295, 0.7689],
        [-3.3304, -4.5364, 0.9688],
        [-3.0933, -3.8511, 0.6063],
        [-3.8971, -4.0662, 0.6042],
        [-4.1611, -3.9899, 1.15],
        [-4.0512, -4.5375, 0.5608],
    ];
    assert!(_analysis::face_checks::triangles(&warped).contains(&[4, 5, 0]));
    assert!(shown_triangles(&warped).unwrap().contains(&[0, 4, 5]));
    assert!(!_analysis::face_checks::valid(&warped));
}

#[test]
fn shown_triangles_are_every_split_of_a_larger_polygon() {
    use std::f32::consts::TAU;
    // Every triple of a convex pentagon belongs to some split.
    let pentagon: Vec<_> = (0..5)
        .map(|i| {
            let angle = TAU * i as f32 / 5.;
            [angle.cos(), angle.sin(), 0.]
        })
        .collect();
    assert_eq!(shown_triangles(&pentagon).unwrap().len(), 10);
    // A notched pentagon has one split; triangles across the notch are never shown.
    let notched = [
        [0., 0., 0.],
        [4., 0., 0.],
        [4., 4., 0.],
        [2., 1., 0.],
        [0., 4., 0.],
    ];
    assert_eq!(
        shown_triangles(&notched).unwrap(),
        vec![[0, 1, 3], [0, 3, 4], [1, 2, 3]]
    );
    assert!(_analysis::face_checks::valid(&notched));
    // The same answer whichever way the polygon faces or which corner comes first.
    let reversed: Vec<_> = notched.iter().rev().copied().collect();
    assert_eq!(shown_triangles(&reversed).unwrap().len(), 3);
    let tilted: Vec<_> = notched.iter().map(|p| [p[0], p[2], p[1]]).collect();
    assert_eq!(shown_triangles(&tilted).unwrap().len(), 3);
    // A star crosses itself, so no split exists.
    let star: Vec<_> = (0..5).map(|i| pentagon[i * 2 % 5]).collect();
    assert!(shown_triangles(&star).is_none());
    assert!(!_analysis::face_checks::valid(&star));
    // Corners in a straight line give no triangle and do not invalidate the face.
    let straight = [
        [0., 0., 0.],
        [1., 0., 0.],
        [2., 0., 0.],
        [2., 1., 0.],
        [0., 1., 0.],
    ];
    let shown = shown_triangles(&straight).unwrap();
    // The diagonal 0–2 runs along the edge through corner 1, so no triangle uses it.
    assert!(shown.iter().all(|t| !(t.contains(&0) && t.contains(&2))));
    assert!(_analysis::face_checks::valid(&straight));
    // Triangles and quads keep their single split.
    assert_eq!(shown_triangles(&notched[..3]).unwrap(), vec![[0, 1, 2]]);
    assert_eq!(
        shown_triangles(&notched[..4]).unwrap(),
        _analysis::face_checks::quad_triangles(&notched[..4]).to_vec()
    );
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
        _analysis::validation::checked_faces_owned(
            &points,
            vec![vec![0, 1, 2, 3]],
            Some([0., 0., 1.]),
            &_analysis::budget::Budget::start(None),
        )
        .unwrap()
    };
    assert_eq!(check(0.), Some(vec![vec![0, 1, 2, 3]]));
    assert_eq!(check(16_777_216.), None);
}
