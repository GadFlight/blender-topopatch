// SPDX-License-Identifier: CC0-1.0
use _analysis::budget::Budget;
use _analysis::region_context::Problem;
use _analysis::region_context::paths::*;
use std::collections::BTreeSet;
#[test]
fn long_unambiguous_outline_does_not_exhaust_branch_limit() {
    let count = 12000;
    let vertices = (0..count).collect();
    let graph: Graph = (0..count)
        .map(|i| {
            (
                i,
                BTreeSet::from([(i + count - 1) % count, (i + 1) % count]),
            )
        })
        .collect();
    let route = closed(&vertices, &graph, &Budget::start(None))
        .ok()
        .expect("unique cycle");
    assert_eq!(route, (0..count).collect::<Vec<_>>());
    assert!(matches!(
        closed(&vertices, &graph, &Budget::start(Some(0.))),
        Err(Problem::Calculation(_analysis::errors::Error::Timeout))
    ));
}

#[test]
fn disconnected_cycles_are_not_one_outline() {
    let vertices = (0..6).collect();
    let graph: Graph = (0..6)
        .map(|i| {
            let base = i / 3 * 3;
            (i, BTreeSet::from([base + (i + 1) % 3, base + (i + 2) % 3]))
        })
        .collect();
    assert!(closed(&vertices, &graph, &Budget::start(None)).is_err());
}
