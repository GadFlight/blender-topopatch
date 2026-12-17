// SPDX-License-Identifier: CC0-1.0
use super::*;

#[test]
fn rectangles_visit_each_pair_of_opposite_corners_once() {
    for count in [4, 6, 8, 16, 32] {
        let mut specs = Specs::rectangles(count);
        let mut keys = BTreeSet::new();
        while let Some((w, h, edits, start)) = specs.next() {
            assert!(edits.is_empty());
            assert_eq!(2 * (w + h), count);
            assert!(keys.insert(regular_key(w, h, start)));
        }
        let half = count / 2;
        assert_eq!(keys.len(), half * (half - 1) / 2);
        for w in 1..half {
            for start in 0..count {
                assert!(keys.contains(&regular_key(w, half - w, start)));
            }
        }
    }
}

#[test]
fn transition_orientations_survive_regular_deduplication() {
    let count = 20;
    let ring: Vec<_> = (0..count)
        .map(|i| {
            let angle = i as f32 * std::f32::consts::TAU / count as f32;
            [angle.cos(), angle.sin(), 0.]
        })
        .collect();
    let mut expected = BTreeSet::new();
    for reduction in [0, 2] {
        for (_, start, w, h) in ranked(&ring, &vec![3; count], reduction, &|| Ok(())).unwrap() {
            for edits in transitions(w, h, reduction) {
                if !edits.is_empty() {
                    expected.insert((w, h, edits, start));
                }
            }
        }
    }
    let mut specs = Specs::new(&ring, false, None, &|| Ok(())).unwrap();
    let mut regular = BTreeSet::new();
    let mut actual = BTreeSet::new();
    while let Some(spec) = specs.next() {
        if spec.2.is_empty() {
            assert!(regular.insert(regular_key(spec.0, spec.1, spec.3)));
        } else {
            actual.insert(spec);
        }
    }
    assert_eq!(expected, actual);
    assert_eq!(regular.len(), count / 2 * (count / 2 - 1) / 2);
    let (initial, _, _) = Specs::full_plan(&ring, &vec![3; count], &|| Ok(())).unwrap();
    assert!(initial.iter().any(|(w, h, edits, _)| {
        edits.len() == 2
            && edits[0].0 == edits[1].0
            && crate::layout::generate(&(*w, *h, edits.clone(), 0), count, || Ok(())).is_ok()
    }));
}
