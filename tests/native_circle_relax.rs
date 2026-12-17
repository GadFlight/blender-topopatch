// SPDX-License-Identifier: CC0-1.0
use super::*;
#[test]
fn plane_refusal_keeps_original_source_ids() {
    Python::initialize();
    Python::attach(|py| {
        let layout = Expanded::mapped(
            4,
            vec![[0., 0., 0.], [1., 0., 0.], [2., 0., 0.], [3., 0., 0.]],
            vec![vec![0, 1, 2, 3]],
        );
        let ids = [101usize, 117, 122, 143];
        let error = match run_scoped(
            &layout,
            py,
            &ids,
            &[],
            &Budget::start(None),
            None,
            &mut ProjectionStatus::default(),
        ) {
            Ok(_) => panic!("Degenerate border accepted"),
            Err(error) => error,
        };
        assert!(error.is_instance_of::<SolveError>(py));
        let details = crate::errors::failure_details(error.value(py))
            .unwrap()
            .expect("failure details");
        assert_eq!(
            details
                .bind(py)
                .getattr("vertices")
                .unwrap()
                .extract::<Vec<usize>>()
                .unwrap(),
            ids
        );
    });
}
