// SPDX-License-Identifier: CC0-1.0
use super::exact_sum;
use super::validate_maps;
use crate::{budget::Budget, errors::Error};

#[test]
fn correspondence_columns_share_one_checked_domain() {
    let budget = Budget::start(None);
    assert!(validate_maps(&[], 3, &budget).is_ok());
    assert!(validate_maps(&[(2, vec![-1, 2, 1]), (0, vec![0, 1, 2])], 3, &budget).is_ok());
    for maps in [
        vec![(3, vec![0, 1, 2])],
        vec![(0, vec![0, 1, 2]), (0, vec![0, 1, 2])],
        vec![(0, vec![])],
        vec![(0, vec![0, -2, 2])],
        vec![(0, vec![0, 1, 3])],
    ] {
        assert_eq!(
            validate_maps(&maps, 3, &budget),
            Err(Error::Invalid("Invalid source correspondence columns"))
        );
    }
    assert_eq!(
        validate_maps(&[], 0, &Budget::start(Some(0.))),
        Err(Error::Timeout)
    );
}

#[test]
fn source_averages_keep_small_terms_after_cancellation() {
    let large = 2f64.powi(60);
    assert_eq!(exact_sum([large, 1., 1., -large]), 2.);
    assert_eq!(exact_sum([large, 128., 1., -large]), 129.);
    assert_eq!(
        exact_sum([1., f64::EPSILON / 2., f64::EPSILON / 4.]),
        1. + f64::EPSILON
    );
    assert_eq!(exact_sum([-0.]).to_bits(), 0f64.to_bits());
}
