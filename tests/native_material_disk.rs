// SPDX-License-Identifier: CC0-1.0
use _analysis::fill_options::Level;
use _analysis::material_crossings::Layout;
use _analysis::material_disk::*;
#[test]
fn material_provenance_follows_the_generated_layout() {
    let layout = |slot| Layout {
        points: vec![[0.; 3]; 4],
        faces: vec![vec![0, 1, 2, 3]],
        labels: vec![slot],
    };
    let mut inputs = vec![JoinedInput::generated(layout(0), "reference")];
    let mut fitted = Vec::new();
    let mut whole = JoinedInput::generated(layout(1), "rows");
    whole.levels.push(Level::Spacing(3));
    offer(&mut inputs, &mut fitted, whole);
    offer(
        &mut inputs,
        &mut fitted,
        JoinedInput::generated(layout(0), "material strips"),
    );
    let refined = inputs[1].refined(layout(2));
    offer(&mut inputs, &mut fitted, refined);
    assert_eq!(fitted, [1, 0, 2]);
    assert_eq!(inputs[0].origins, ["material strips"]);
    assert!(inputs[0].levels.is_empty());
    assert_eq!(inputs[2].origins, ["rows"]);
    assert_eq!(inputs[2].levels, [Level::Spacing(3)]);
}

/// When the comparison runs out of time, the kept fill is the one it would have ranked first:
/// one without a fold, then the cheaper one, and the accepted one of equals.
#[test]
fn the_kept_join_is_the_better_ranked_one() {
    use _analysis::material_layout::JoinOrder;
    use _analysis::work_queue::{Expanded, SlottedLayout};
    let costing = |used: usize, folded, total| {
        Some(Kept {
            chosen: Chosen {
                fill: SlottedLayout {
                    layout: Expanded::mapped(0, Vec::new(), Vec::new()),
                    slots: Vec::new(),
                },
                limited: true,
                used: vec![Level::Spacing(used)],
            },
            order: JoinOrder {
                folded,
                excess: 0.,
                outside_interval: false,
                total,
            },
        })
    };
    let kept = |used, folded| costing(used, folded, 1.);
    let best = |accepted, assembled| {
        Kept::best(accepted, assembled).map(|kept| kept.used == [Level::Spacing(1)])
    };
    assert_eq!(best(kept(1, true), kept(2, false)), Some(false));
    assert_eq!(best(kept(1, false), kept(2, true)), Some(true));
    assert_eq!(best(kept(1, true), kept(2, true)), Some(true));
    assert_eq!(best(kept(1, false), kept(2, false)), Some(true));
    assert_eq!(best(kept(1, false), costing(2, false, 0.5)), Some(false));
    assert_eq!(best(kept(1, false), costing(2, true, 0.5)), Some(true));
    assert_eq!(best(None, kept(2, true)), Some(false));
    assert_eq!(best(None, None), None);
}
