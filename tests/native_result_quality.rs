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
    }
}

#[test]
fn named_quality_keeps_python_field_order() {
    let q = quality(0.6);
    assert_eq!(q.rows(), (4., 0.3, 12, 9, 2, 2., 0.1, 0.2, 0.7, 0.6));
}

#[test]
fn incumbent_cost_keeps_layout_weights_and_needs_a_relative_improvement() {
    let q = quality(0.6);
    let expected = 2. * 2f64.ln() + 0.5 * 4f64.ln() + 0.6;
    assert_eq!(q.cost(), expected);
    assert_eq!(q.improved_cost(None), Some(expected));
    assert_eq!(q.improved_cost(Some(expected)), None);
    assert_eq!(quality(0.6 - 1e-6).improved_cost(Some(expected)), None);
    assert!(quality(0.59).improved_cost(Some(expected)).is_some());
}

#[test]
fn nonfinite_cost_never_becomes_the_recovery_incumbent() {
    for cost in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        assert_eq!(quality(cost).improved_cost(None), None);
        assert_eq!(quality(cost).improved_cost(Some(3.)), None);
    }
    assert!(quality(0.6).improved_cost(None).is_some());
}
