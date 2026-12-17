// SPDX-License-Identifier: CC0-1.0
use super::*;

fn quality(path_cost: f64) -> Quality {
    Quality {
        worst_cell: 4.,
        worst_bend: 0.3,
        considered: 12,
        exits: 9,
        poles: 2,
        mean_cell: 2.,
        mean_bend: 0.1,
        mean_winding: 0.2,
        worst_winding: 0.7,
        path_cost,
        shape_cost: 1.,
    }
}

#[test]
fn named_quality_keeps_python_field_order() {
    let q = quality(0.6);
    assert_eq!(q.rows(), (4., 0.3, 12, 9, 2, 2., 0.1, 0.2, 0.7, 0.6, 1.));
}

#[test]
fn incumbent_cost_keeps_layout_weights_and_needs_a_relative_improvement() {
    let q = quality(0.6);
    let expected = crate::fill_score::cost(0.6, 12, 9, 2, 1.);
    assert_eq!(q.cost(), expected);
    assert_eq!(Quality::improved_cost(q.cost(), None), Some(expected));
    assert_eq!(Quality::improved_cost(q.cost(), Some(expected)), None);
    assert_eq!(
        Quality::improved_cost(quality(0.6 - 1e-6).cost(), Some(expected)),
        None
    );
    assert!(Quality::improved_cost(quality(0.59).cost(), Some(expected)).is_some());
}

#[test]
fn nonfinite_cost_never_becomes_the_recovery_incumbent() {
    for cost in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        assert_eq!(Quality::improved_cost(quality(cost).cost(), None), None);
        assert_eq!(Quality::improved_cost(quality(cost).cost(), Some(3.)), None);
    }
    assert!(Quality::improved_cost(quality(0.6).cost(), None).is_some());
}

#[test]
fn material_spacing_replaces_count_error_and_keeps_surface_cost() {
    let budget = crate::budget::Budget::start(None);
    let seed = crate::fill_score::Rank::measured(0., Some(100.), 100, 2., 0.25, &budget);
    let even = crate::fill_score::Rank::measured(0., Some(100.), 120, 2., 0.25, &budget)
        .with_spacing(1., 1.1);
    assert_eq!(even.density, 0.);
    assert!((even.cost - seed.cost - 1.1f64.ln()).abs() < 1e-10);
    assert!(even < seed.with_spacing(0.7, 1.1));
}
