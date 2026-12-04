use super::*;

#[test]
fn shallow_quad_is_built_on_the_surface_without_a_chart() {
    let mesh = crate::splice::from_patch(
        vec![[0., 0., 0.], [1., 0., 0.], [1., 1., 0.], [0., 1., 0.]],
        vec![vec![0, 1, 2, 3]],
    )
    .unwrap();
    let ctx = RegionContext::new(
        &mesh,
        [4, 4, 1, 4, 4, 1].map(|n| vec![0; n]).into(),
        &Budget::start(None),
    )
    .unwrap();
    let disk = super::super::prepare_owned(
        &ctx,
        vec![0, 1, 2, 3],
        [0].into(),
        vec![],
        vec![],
        "ORIGINAL",
        false,
        None,
        None,
        Some(false),
        &[],
        Some((vec![], None, 1, false)),
        false,
        None,
        false,
        None,
    )
    .ok()
    .expect("shallow disk preparation");
    assert!(disk.chart.is_none());
    let layout = &disk.rows.unwrap().0;
    assert_eq!(layout.input.2, vec![vec![0, 1, 2, 3]]);
    assert!(disk.row_probe.is_some());
}

// The engine's Face Insets family, as `density_checks.fixed_rim_face_insets` checks the
// Python one: refine the largest cell, keep the rim and the smaller source face.
#[test]
fn face_insets_refine_the_largest_cell_and_keep_the_rim() {
    let positions = vec![
        [0., 0., 0.],
        [1., 0., 0.],
        [5., 0., 0.],
        [0., 1., 0.],
        [1., 1., 0.],
        [5., 1., 0.],
    ];
    let mesh =
        crate::splice::from_patch(positions.clone(), vec![vec![0, 1, 4, 3], vec![1, 2, 5, 4]])
            .unwrap();
    let budget = Budget::start(None);
    let ctx = RegionContext::new(
        &mesh,
        [6, 7, 2, 6, 7, 2].map(|n| vec![0; n]).into(),
        &budget,
    )
    .unwrap();
    let ring = vec![0, 1, 2, 5, 4, 3];
    let disk = super::super::prepare_owned(
        &ctx,
        ring.clone(),
        [0, 1].into(),
        vec![],
        vec![],
        "ORIGINAL",
        false,
        None,
        None,
        Some(false),
        &[],
        Some((vec![], None, 1, false)),
        false,
        None,
        false,
        None,
    )
    .ok()
    .expect("two-quad disk preparation");
    let layout = face_insets(&disk, &[], &[], 3., false, &budget).unwrap();
    let (boundary, points, faces) = &*layout.input;
    assert_eq!(*boundary, 6);
    let rim: Vec<_> = ring.iter().map(|&v| positions[v]).collect();
    assert_eq!(points[..6], rim[..]);
    assert_eq!(faces.len(), 6);
    assert!(faces.iter().all(|face| face.len() == 4));
    assert!(points[6..].iter().all(|p| p[0] > 1.));
    let coarse: Vec<_> = [0, 1, 4, 3]
        .iter()
        .map(|v| ring.iter().position(|r| r == v).unwrap())
        .collect();
    assert!(faces.contains(&coarse), "{faces:?}");
    // A count the disk cannot reach by refining refuses instead of returning fewer faces.
    assert!(matches!(
        face_insets(&disk, &[], &[], 1e6, false, &budget),
        Err(Error::Solve(..))
    ));
}

#[test]
fn facing_refusal_preserves_crossing_reason_and_border_ids() {
    let border = [[0., 0., 0.], [2., 2., 0.], [0., 2., 0.], [1., 0., 0.]];
    let ids = [10, 20, 30, 40];
    let result = crate::circle_relax::accepted_normal(
        &border,
        [0., 0., 1.],
        &ids,
        &[],
        &Budget::start(None),
    );
    assert!(
        matches!(result, Err(Problem::Refused(reason, Some(vertices)))
        if reason.contains("Edges of a face cross or touch") && vertices == ids)
    );
}
