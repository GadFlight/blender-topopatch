// SPDX-License-Identifier: CC0-1.0
use super::Relaxed;
use crate::errors::Failure;

#[test]
fn projection_refusal_keeps_completed_and_failed_region_counts() {
    let completed = Relaxed {
        coordinates: Vec::new(),
        missed: 2,
        outside: 3,
        started: true,
        conformed: 0,
    };
    let mut failure = Failure::default();
    failure.projection_status = Some((5, 7));
    completed.add_projection_to(&mut failure);
    assert_eq!(failure.projection_status, Some((7, 10)));
    assert!(failure.projection_started);
}
