// SPDX-License-Identifier: CC0-1.0
use _analysis::result_quality::*;
fn quality(path_cost: f64) -> Quality {
    Quality {
        worst_cell: 4.,
        considered: 12,
        exits: 9,
        helical: 0,
        poles: 2,
        mean_cell: 2.,
        path_cost,
        shape_cost: 1.,
        faces: 100,
        spread: 0.,
    }
}

#[test]
fn incumbent_cost_keeps_layout_weights_and_needs_a_relative_improvement() {
    let q = quality(0.6);
    let expected = _analysis::fill_score::cost(
        0.6,
        _analysis::fill_score::Routing {
            considered: 12,
            exits: 9,
            helical: 0,
            poles: 2,
        },
        1.,
    );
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
