// SPDX-License-Identifier: CC0-1.0
//! Reason bits come from producers and survive a refusal that lists others.
use _analysis::errors::*;
#[test]
fn reasons_follow_the_producer_and_survive_aggregation() {
    let own = Fault::from(Error::Solve {
        message: reason::CROSSES_SEAM,
        reasons: reason::SEAM_CROSSING,
    });
    assert_eq!(own.reasons(), reason::SEAM_CROSSING);
    let reworded = Fault::from(Error::Solve {
        message: reason::CROSSES_SEAM,
        reasons: 0,
    });
    assert_eq!(reworded.reasons(), 0);
    assert!(reworded.details.is_none());

    let details = own.details.as_ref().expect("reason payload");
    assert_eq!(details.reasons, reason::SEAM_CROSSING);

    let listed = Fault::solve("No tested layout passed its checks. First. Second.")
        .tagged(reason::LISTS_LAYOUTS | own.reasons());
    let details = listed.details.as_ref().expect("aggregate payload");
    assert_eq!(
        details.reasons,
        reason::LISTS_LAYOUTS | reason::SEAM_CROSSING
    );
}
