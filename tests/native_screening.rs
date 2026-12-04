use super::*;

#[test]
fn indexed_screening_preserves_size_limits_and_geometry_decisions() {
    let points: Vec<_> = (0..17)
        .map(|i| {
            let angle = i as f32 * std::f32::consts::TAU / 16.;
            [angle.cos(), angle.sin(), 0.]
        })
        .collect();
    for count in 0..=17 {
        let face: Vec<_> = (0..count).collect();
        let polygon: Vec<_> = face.iter().map(|&v| points[v]).collect();
        for area in [0., 1., 100., f64::NAN] {
            for normal in [[0., 0., 1.], [0., 0., -1.], [0.; 3]] {
                assert_eq!(
                    indexed(normal, area, &points, &face),
                    suspect(normal, area, &polygon)
                );
            }
        }
    }
    assert!(!indexed(
        [0., 0., 1.],
        1.,
        &points,
        &(0..16).collect::<Vec<_>>()
    ));
    assert!(indexed([0., 0., 1.], 1., &points, &[0, 8, 4, 12]));
}
