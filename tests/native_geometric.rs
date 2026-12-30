// SPDX-License-Identifier: CC0-1.0
use _analysis::geometric::Node;

#[test]
fn spatial_range_keeps_duplicates() {
    let points = vec![[0., 0., 0.], [0., 0., 0.], [1., 0., 0.], [3., 0., 0.]];
    let mut rows = vec![0, 1, 2, 3];
    let tree = Node::build(&mut rows, &points, 0).unwrap();
    let mut found = Vec::new();
    tree.within(&points, [0.; 3], 1., &mut found);
    found.sort_unstable();
    assert_eq!(found, vec![0, 1, 2]);
}
