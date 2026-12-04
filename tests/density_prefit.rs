use super::*;

#[test]
fn direction_rejection_precedes_fitting() {
    pyo3::Python::initialize();
    pyo3::Python::attach(|py| {
        let n = 24;
        let points = Arc::new(
            (0..n)
                .map(|i| {
                    let a = std::f64::consts::TAU * i as f64 / n as f64;
                    [a.cos() as f32, a.sin() as f32, 0.]
                })
                .collect::<Vec<_>>(),
        );
        let plan = DensityPlan::prepare(points, vec![(0, 1), (0, 3), (0, 6)], 20, &[], &|| Ok(()))
            .unwrap();
        for spec in plan.near.iter().chain(&plan.far) {
            let generated = match spec.band {
                Some(pairs) => band::layout(&spec.rows, pairs, || Ok(())),
                None => crate::layout::generate(&spec.rows, n, || Ok(())),
            }
            .unwrap();
            assert_eq!(spec.count, generated.4.len());
        }
        for direction in [(0, 1.), (20, f64::NAN), (20, 0.)] {
            assert!(
                plan.queue(
                    [0., 0., 1.],
                    vec![],
                    2e-5,
                    None,
                    true,
                    None,
                    Some(direction)
                )
                .is_err()
            );
        }
        for factor in [0.5, 2.] {
            for near in [true, false] {
                let mut old = plan
                    .queue([0., 0., 1.], vec![], 2e-5, None, near, None, None)
                    .unwrap();
                let mut filtered = plan
                    .queue(
                        [0., 0., 1.],
                        vec![],
                        2e-5,
                        None,
                        near,
                        None,
                        Some((20, factor)),
                    )
                    .unwrap();
                old.limit_error(2.);
                filtered.limit_error(2.);
                let mut expected = Vec::new();
                while let Some((index, candidate)) = old.take_ready(py).unwrap() {
                    if direction_allowed(candidate.input.2.len(), 20, factor) {
                        expected.push((index, candidate.input));
                    }
                }
                let mut actual = Vec::new();
                while let Some((index, candidate)) = filtered.take_ready(py).unwrap() {
                    actual.push((index, candidate.input));
                }
                expected.sort_by_key(|row| row.0);
                actual.sort_by_key(|row| row.0);
                assert_eq!(expected, actual);
                let before = old.queue.stats().2;
                let after = filtered.queue.stats().2;
                println!("factor={factor} near={near} fits={before}->{after}");
                assert!(after <= before);
                old.close(py);
                filtered.close(py);
            }
        }
    });
}
