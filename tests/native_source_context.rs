// SPDX-License-Identifier: CC0-1.0
use super::*;
#[test]
fn eligibility_shares_coordinates_but_not_visibility_changes() {
    let mesh = crate::splice::from_patch(
        vec![[0., 0., 0.], [1., 0., 0.], [1., 1., 0.], [0., 1., 0.]],
        vec![vec![0, 1, 2, 3]],
    )
    .unwrap();
    let flags = vec![
        vec![0; 4],
        vec![0; 4],
        vec![0; 1],
        vec![0; 4],
        vec![0; 4],
        vec![0; 1],
    ];
    let budget = Budget::start(None);
    let original = RegionContext::new(&mesh, flags.clone(), &budget).unwrap();
    let first = original.eligibility(&budget).unwrap();
    let changed = mesh.updated(&[(0, [-0.1, 0., 0.])]).unwrap();
    let positioned = original.with_mesh(&changed).unwrap();
    let second = positioned.eligibility(&budget).unwrap();
    assert!(std::sync::Arc::ptr_eq(
        &original.repair_cache,
        &positioned.repair_cache
    ));
    assert!(std::sync::Arc::ptr_eq(&first.hidden, &second.hidden));
    assert!(std::sync::Arc::ptr_eq(&first.open_rim, &second.open_rim));
    assert_eq!(original.point(0), [0., 0., 0.]);
    assert_eq!(positioned.point(0), [-0.1, 0., 0.]);
    let mut flags = flags;
    flags[0][0] = 1;
    let hidden = RegionContext::new(&changed, flags, &budget).unwrap();
    let third = hidden.eligibility(&budget).unwrap();
    assert!(!std::sync::Arc::ptr_eq(&first.hidden, &third.hidden));
    assert!(!first.hidden[0] && third.hidden[0]);
    assert!(matches!(
        positioned.eligibility(&Budget::start(Some(0.))),
        Err(Error::Timeout)
    ));
}

#[test]
fn rim_side_and_attachments_preserve_geometry_and_row_order() {
    let mesh = MeshInput::from_owned(
        vec![
            [0., 0., 0.],
            [1., 0., 0.],
            [1., 1., 0.],
            [0., 1., 0.],
            [2., 1., 0.],
            [2., 2., 0.],
            [-1., 1., 0.],
        ]
        .into_iter()
        .flatten()
        .collect(),
        vec![0, 1, 1, 2, 2, 3, 3, 0, 2, 4, 4, 5, 5, 2, 3, 6],
        vec![0, 4, 7],
        vec![0, 1, 2, 3, 2, 4, 5],
        vec![0, 1, 2, 3, 4, 5, 6],
    )
    .unwrap();
    let budget = Budget::start(None);
    let ctx = RegionContext::new(
        &mesh,
        vec![
            vec![0; 7],
            vec![0; 8],
            vec![0; 2],
            vec![0; 7],
            vec![0; 8],
            vec![0; 2],
        ],
        &budget,
    )
    .unwrap();
    ctx.prepare(&budget).unwrap();
    assert_eq!(
        ctx.vertices_with_external_faces([3, 2, 1, 0].into_iter(), |f| f == 0),
        vec![2]
    );
    assert!(
        ctx.vertices_with_external_faces([3, 2, 1, 0].into_iter(), |_| true)
            .is_empty()
    );
    assert_eq!(
        ctx.vertices_with_wire_edges([6, 3, 2, 1, 0].into_iter()),
        vec![6, 3]
    );
    assert!(
        ctx.check_inferred_rim(
            &[0, 1, 2, 3],
            |f| f == 0,
            |v| ctx.point(v),
            [0., 0., 1.],
            &budget
        )
        .is_ok()
    );
    assert!(
        ctx.check_inferred_rim(
            &[3, 2, 1, 0],
            |f| f == 0,
            |v| ctx.point(v),
            [0., 0., 1.],
            &budget
        )
        .is_err()
    );
    assert!(
        ctx.check_inferred_rim(
            &[0, 1, 2, 3],
            |f| f == 0,
            |v| {
                let [x, y, z] = ctx.point(v);
                [-x, y, z]
            },
            [0., 0., 1.],
            &budget
        )
        .is_err()
    );
    assert!(matches!(
        ctx.check_inferred_rim(
            &[0, 1, 2, 3],
            |f| f == 0,
            |v| ctx.point(v),
            [0., 0., 1.],
            &Budget::start(Some(0.))
        ),
        Err(Problem::Calculation(Error::Timeout))
    ));
}

#[test]
fn moved_retained_faces_outside_cached_bounds_are_checked() {
    let mut points = Vec::new();
    let mut faces = Vec::new();
    for row in 0..130 {
        let x = 10. * row as f32;
        let start = points.len();
        points.extend([[x, 0., 0.], [x + 1., 0., 0.], [x + 1., 1., 0.], [x, 1., 0.]]);
        faces.push((start..start + 4).collect());
    }
    let mesh = crate::splice::from_patch(points, faces).unwrap();
    let budget = Budget::start(None);
    let context = RegionContext::new(
        &mesh,
        [520, 520, 130, 520, 520, 130].map(|n| vec![0; n]).into(),
        &budget,
    )
    .unwrap();
    let active = BTreeSet::from([0]);
    assert!(
        untangle::exterior_contacts(&context, &active, &[], &budget)
            .unwrap()
            .is_empty()
    );
    let moved = [
        (516, [0.5, 0.25, -0.5]),
        (517, [0.5, 0.75, -0.5]),
        (518, [0.5, 0.75, 0.5]),
        (519, [0.5, 0.25, 0.5]),
    ];
    let contacts = untangle::exterior_contacts(&context, &active, &moved, &budget).unwrap();
    assert_eq!(contacts.len(), 1);
    assert!(contacts[&(0, 129)][0] > 0.49);
}
