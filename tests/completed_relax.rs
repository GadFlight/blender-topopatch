// SPDX-License-Identifier: CC0-1.0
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
        let input = Expanded::mapped(18, points, faces).with_origin("wrapped rows");
        let budget = Budget::start(None);
        assert!(
            crate::validation::checked_faces_owned(
                &input.input.1,
                input.input.2.clone(),
                Some([1., 0., 0.]),
                &budget,
            )
            .unwrap()
            .1
            .is_none()
        );
        let base = unchanged(&input, &[2], 2e-5, &budget).unwrap().unwrap();
        assert_eq!(base.input, input.input);
        assert_eq!(base.origins, input.origins);
        assert!(unchanged(&input, &[1], 2e-5, &budget).unwrap().is_none());
        assert!(matches!(
            unchanged(&input, &[], 2e-5, &Budget::start(Some(0.))),
            Err(Error::Timeout)
        ));
        let mut collapsed_points = input.input.1.clone();
        collapsed_points[1] = collapsed_points[0];
        let collapsed = input.remapped(18, collapsed_points, input.input.2.clone());
        assert!(unchanged(&collapsed, &[], 2e-5, &budget).unwrap().is_none());
    });
}
