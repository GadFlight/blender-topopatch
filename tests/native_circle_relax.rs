// SPDX-License-Identifier: CC0-1.0
use _analysis::circle_relax::*;
use _analysis::{budget::Budget, work_queue::Expanded};
#[test]
fn plane_refusal_keeps_original_source_ids() {
    let layout = Expanded::mapped(
        4,
        vec![[0., 0., 0.], [1., 0., 0.], [2., 0., 0.], [3., 0., 0.]],
        vec![vec![0, 1, 2, 3]],
    );
    let ids = [101usize, 117, 122, 143];
    let error = match run_scoped(
        &layout,
        &ids,
        &[],
        &Budget::start(None),
        None,
        &mut ProjectionStatus::default(),
    ) {
        Ok(_) => panic!("Degenerate border accepted"),
        Err(error) => error,
    };
    assert!(error.is_solve());
    let details = error.details.as_ref().expect("failure details");
    assert_eq!(details.vertices.as_deref(), Some(&ids[..]));
}
