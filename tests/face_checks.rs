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
