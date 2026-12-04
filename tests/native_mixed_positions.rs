//! Ear symmetry uses one immutable ring map and checks each triangle's vertex set.
use super::*;

#[test]
fn cached_ring_maps_retain_exact_ear_symmetry_and_expiry() {
    Python::initialize();
    Python::attach(|py| {
        let points: Vec<_> = (0..101)
            .map(|i| {
                let angle = std::f64::consts::TAU * i as f64 / 101.;
                (angle.cos(), angle.sin(), 0.)
            })
            .collect();
        let graph = (
            points.clone(),
            vec![],
            vec![],
            vec![],
            vec![],
            vec![],
            vec![vec![]; 101],
            (0..101).collect(),
        );
        let mut source = EarPositions::new(
            py,
            graph.into(),
            (0..101).collect(),
            [0., 0., 1.],
            vec![2],
            2e-5,
            None,
            None,
        )
        .unwrap();
        assert!(source.reflections.get().is_none());
        for i in 0..101 {
            let face = [(i + 100) % 101, i, (i + 1) % 101];
            let expected = crate::reflection::maps(
                &points
                    .iter()
                    .map(|&(x, y, z)| [x, y, z])
                    .collect::<Vec<_>>(),
                &[face.to_vec()],
                &[2],
                2e-5,
                None,
            )
            .unwrap()
            .is_some();
            assert_eq!(source.symmetric_ear(face).unwrap(), expected);
            assert_eq!(expected, i == 0);
        }
        let cached = source.reflections.get().unwrap() as *const _;
        assert!(source.regular(0).unwrap());
        assert_eq!(source.reflections.get().unwrap() as *const _, cached);
        source.budget = Budget::start(Some(0.));
        assert!(matches!(
            source.symmetric_ear([100, 0, 1]),
            Err(Error::Timeout)
        ));
    });
}
