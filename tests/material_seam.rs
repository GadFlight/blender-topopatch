use crate::{budget::Budget, material_strips::crossing_rows};
use std::collections::BTreeMap;

#[test]
fn split_a_closed_quad_row_across_two_material_seams() {
    let sides = 8;
    let points: Vec<_> = [0., 2.]
        .into_iter()
        .flat_map(|z| {
            (0..sides).map(move |i| {
                let angle = std::f64::consts::TAU * i as f64 / sides as f64;
                [angle.cos(), angle.sin(), z]
            })
        })
        .collect();
    let faces: Vec<_> = (0..sides)
        .map(|i| {
            let next = (i + 1) % sides;
            vec![i, next, sides + next, sides + i]
        })
        .collect();
    let slots: Vec<i32> = (0..sides).map(|i| i32::from(i >= sides / 2)).collect();
    let source = (points, faces, slots);
    let budget = Budget::start(None);
    let (layouts, limited) = crossing_rows(&source, &[], &[], 16., &budget).unwrap();
    assert!(!limited);
    assert_eq!(layouts.len(), 1);
    let (points, faces, labels) = &layouts[0];
    assert_eq!(&points[..16], &source.0);
    assert_eq!((points.len(), faces.len(), labels.len()), (24, 16, 16));
    let mut uses = BTreeMap::new();
    for (face, &slot) in faces.iter().zip(labels) {
        assert_eq!(face.len(), 4);
        // Each new quad retains one original rim edge, which identifies its material.
        let rim: Vec<_> = face
            .iter()
            .copied()
            .filter(|&v| v < 16)
            .map(|v| v % sides)
            .collect();
        let [a, b] = rim[..] else {
            panic!("expected one rim edge")
        };
        let start = if (a + 1) % sides == b {
            a
        } else {
            assert_eq!((b + 1) % sides, a);
            b
        };
        assert_eq!(slot, source.2[start]);
        for (&a, &b) in face.iter().zip(face.iter().cycle().skip(1)) {
            uses.entry((a.min(b), a.max(b)))
                .or_insert_with(Vec::new)
                .push((a, slot));
        }
    }
    let mut seam_segments = 0;
    for ((a, b), adjacent) in uses {
        match adjacent.as_slice() {
            [_] => assert!(a < 16 && b < 16 && a / sides == b / sides),
            [(first, left), (second, right)] => {
                assert_ne!(first, second);
                if left != right {
                    seam_segments += 1;
                    assert!((points[a][0] - points[b][0]).abs() < 1e-12);
                    assert!(points[a][1].abs() < 1e-12 && points[b][1].abs() < 1e-12);
                }
            }
            _ => panic!("nonmanifold row edge"),
        }
    }
    assert_eq!(seam_segments, 4);
}
