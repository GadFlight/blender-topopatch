// SPDX-License-Identifier: CC0-1.0
//! Reason bits come from producers and survive a refusal that lists others.
use super::*;

#[test]
fn reasons_follow_the_producer_and_survive_aggregation() {
    Python::initialize();
    Python::attach(|py| {
        let own = PyErr::from(Error::Solve(reason::CROSSES_SEAM, reason::SEAM_CROSSING));
        assert_eq!(reasons(py, &own), reason::SEAM_CROSSING);
        let reworded = PyErr::from(Error::Solve(reason::CROSSES_SEAM, 0));
        assert_eq!(reasons(py, &reworded), 0);
        assert!(failure_details(reworded.value(py)).unwrap().is_none());

        let details = failure_details(own.value(py))
            .unwrap()
            .expect("reason payload");
        assert_eq!(details.bind(py).borrow().reasons, reason::SEAM_CROSSING);

        let listed = tagged(
            py,
            SolveError::new_err("No tested layout passed its checks. First. Second."),
            reason::LISTS_LAYOUTS | reasons(py, &own),
        );
        let details = failure_details(listed.value(py))
            .unwrap()
            .expect("aggregate payload");
        assert_eq!(
            details.bind(py).borrow().reasons,
            reason::LISTS_LAYOUTS | reason::SEAM_CROSSING
        );
    });
}
