use super::*;

#[test]
fn zero_step_preserves_valid_wrapped_surface() {
    pyo3::Python::initialize();
    pyo3::Python::attach(|_| {
        let mut points = Vec::new();
        for i in 0..9 {
            let angle = (-135. + 270. * i as f64 / 8.).to_radians();
            points.push([angle.cos() as f32, -1., angle.sin() as f32]);
        }
        for i in (0..9).rev() {
            let angle = (-135. + 270. * i as f64 / 8.).to_radians();
            points.push([angle.cos() as f32, 1., angle.sin() as f32]);
        }
        let faces: Vec<_> = (0..8).map(|i| vec![i, i + 1, 16 - i, 17 - i]).collect();
        let input = (18, points, faces);
        let budget = Budget::start(None);
        assert!(
            crate::validation::checked_faces_owned(
                &input.1,
                input.2.clone(),
                Some([1., 0., 0.]),
                &budget,
            )
            .unwrap()
            .1
            .is_none()
        );
        let base = unchanged(&input, &[2], 2e-5, &budget).unwrap().unwrap();
        assert_eq!(base.input.as_ref(), &input);
        assert!(unchanged(&input, &[1], 2e-5, &budget).unwrap().is_none());
        assert!(matches!(
            unchanged(&input, &[], 2e-5, &Budget::start(Some(0.))),
            Err(Error::Timeout)
        ));
        let mut collapsed = input;
        collapsed.1[1] = collapsed.1[0];
        assert!(unchanged(&collapsed, &[], 2e-5, &budget).unwrap().is_none());
    });
}
