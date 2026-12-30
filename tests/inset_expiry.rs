// SPDX-License-Identifier: CC0-1.0
use _analysis::errors::Error;
use _analysis::fill_score::{Fit, Measures, Rank, Request};
use _analysis::row_source::inset::*;
#[test]
fn expiry_cannot_admit_an_unmeasured_spoke_layout() {
    let budget = _analysis::budget::Budget::start(None);
    let rank = |quality| {
        let measures = Measures {
            fit: Fit::within(1.),
            faces: 1,
            quality,
            spread: 0.,
            shallow: 0.,
            seam: 0.,
            allowances: 0,
            gap: None,
        };
        Some(Rank::measured(Request::default(), measures, &budget))
    };
    let measure = |&mut trial: &mut usize| match trial {
        0 => Ok(rank(0.4)),
        1 => Ok(rank(0.8)),
        _ => Err(Error::Timeout),
    };
    assert_eq!(
        closest_measured([Ok(1), Ok(0)].into_iter(), measure).unwrap(),
        0
    );
    assert!(matches!(
        closest_measured([Ok(2)].into_iter(), measure),
        Err(Error::Timeout)
    ));
    assert_eq!(
        closest_measured([Ok(0), Ok(1), Ok(2)].into_iter(), measure).unwrap(),
        0
    );
    assert_eq!(
        closest_measured([Ok(0), Err(Error::Timeout)].into_iter(), measure).unwrap(),
        0
    );
}
