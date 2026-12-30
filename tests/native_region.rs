// SPDX-License-Identifier: CC0-1.0
use _analysis::Point;
use _analysis::region::*;
fn square_region() -> Region {
    let mut region = Region::new();
    region.base = vec![[0., 0., 0.], [1., 0., 0.], [1., 1., 0.], [0., 1., 0.]];
    region.normals = vec![[0., 0., 1.]];
    region.areas = vec![1.0];
    region.corners = vec![vec![0, 1, 2, 3]];
    region.edges = [[0, 1], [1, 2], [2, 3], [3, 0]]
        .map(|ends| RestEdge { ends, length: 1.0 })
        .to_vec();
    region
}

#[test]
fn stretch_ignores_edges_with_both_ends_fixed() {
    let region = square_region();
    let mut coords = region.base.clone();
    coords[2] = [3., 1., 0.];
    assert_eq!(worst_stretch(&coords, &[false; 4], &region.edges), 3.0);
    // Fixing rows 2 and 3 drops edge 2-3; edge 1-2 now spans (1,0)-(3,1).
    assert_eq!(
        worst_stretch(&coords, &[false, false, true, true], &region.edges),
        5f64.sqrt()
    );
}

#[test]
fn crossed_proposal_is_suspect_and_valid_is_not() {
    let region = square_region();
    assert!(suspects(&region, &[0], &region.base).is_empty());
    let mut crossed = region.base.clone();
    crossed[1] = [0., 1., 0.];
    crossed[3] = [1., 0., 0.];
    assert_eq!(suspects(&region, &[0], &crossed), vec![0]);
}

#[test]
fn parallel_stretch_matches_serial() {
    let coords: Vec<Point> = (0..PARALLEL_ITEMS + 1)
        .map(|i| [i as f32, 0., 0.])
        .collect();
    let edges: Vec<_> = (0..PARALLEL_ITEMS)
        .map(|i| RestEdge {
            ends: [i, i + 1],
            length: if i == 7 { 0.5 } else { 1.0 },
        })
        .collect();
    let fixed = vec![false; coords.len()];
    assert_eq!(worst_stretch(&coords, &fixed, &edges), 2.0);
    assert_eq!(worst_stretch(&coords, &fixed, &edges[..100]), 2.0);
}
