// SPDX-License-Identifier: CC0-1.0
use _analysis::band_intersection::*;
use _analysis::budget::Budget;
/// Triangles sharing a corner touch there; one that passes through the other beyond
/// that corner crosses it.
#[test]
fn shared_corner_contact() {
    let points = [
        [0., 0., 0.],
        [2., 0., 0.],
        [0., 2., 0.],
        [1., 0.5, -1.],
        [1., 0.5, 1.],
    ];
    let budget = Budget::start(None);
    assert!(valid(&points, &[vec![0, 1, 2], vec![0, 1, 4]], &budget).unwrap());
    assert!(!valid(&points, &[vec![0, 1, 2], vec![0, 3, 4]], &budget).unwrap());
}
