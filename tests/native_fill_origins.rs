// SPDX-License-Identifier: CC0-1.0
use _analysis::work_queue::Expanded;
#[test]
fn equivalent_connectivity_keeps_the_selected_origin() {
    let selected =
        Expanded::mapped(4, vec![[0.; 3]; 4], vec![vec![0, 1, 2, 3]]).with_origin("selected");
    let discarded = selected.clone().with_origin("discarded");
    let published = selected.remapped(
        4,
        selected.input.points.clone(),
        discarded.input.faces.clone(),
    );
    assert_eq!(published.origins, ["selected"]);
    assert_eq!(discarded.origins, ["discarded"]);
}
