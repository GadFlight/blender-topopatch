// SPDX-License-Identifier: CC0-1.0
use super::*;
use std::collections::BTreeMap;

#[test]
fn three_sided_topology_is_one_quad_disk_with_one_interior_pole() {
    let budget = Budget::start(None);
    for (count, corners) in [(12, [0, 4, 8]), (14, [1, 5, 10]), (68, [0, 22, 45])] {
        let (faces, total) = topology(count, corners, &budget).unwrap().unwrap();
        let mut edges = BTreeMap::new();
        let mut neighbors = vec![std::collections::BTreeSet::new(); total];
        for face in &faces {
            assert_eq!(face.len(), 4);
            for i in 0..4 {
                let (a, b) = (face[i], face[(i + 1) % 4]);
                *edges.entry((a.min(b), a.max(b))).or_insert(0) += 1;
                neighbors[a].insert(b);
                neighbors[b].insert(a);
            }
        }
        assert_eq!(total + faces.len(), edges.len() + 1);
        assert!(edges.values().all(|&count| count == 1 || count == 2));
        let rim: std::collections::BTreeSet<_> = edges
            .iter()
            .filter_map(|(&edge, &n)| (n == 1).then_some(edge))
            .collect();
        let expected = (0..count)
            .map(|i| (i.min((i + 1) % count), i.max((i + 1) % count)))
            .collect();
        assert_eq!(rim, expected);
        assert_eq!(neighbors[count].len(), 3);
        assert!(neighbors[count + 1..].iter().all(|row| row.len() == 4));
    }
    assert!(topology(12, [0, 1, 2], &budget).unwrap().is_none());
}

#[test]
fn three_sided_portfolio_is_bounded_and_cancellable() {
    let ring: Vec<_> = (0..200)
        .map(|i| {
            let t = std::f32::consts::TAU * i as f32 / 200.;
            [t.cos(), t.sin(), 0.]
        })
        .collect();
    let result = corners(&ring, [0., 0., 1.], &Budget::start(None)).unwrap();
    assert!(!result.is_empty() && result.len() <= 64);
    let cells: usize = result
        .iter()
        .map(|&c| {
            let [a, b, c] = widths(ring.len(), c).unwrap();
            a * b + b * c + c * a
        })
        .sum();
    assert!(cells <= 65536);
    assert!(corners(&ring, [0., 0., 1.], &Budget::start(Some(0.))).is_err());
}
