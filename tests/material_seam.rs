// SPDX-License-Identifier: CC0-1.0
use _analysis::material_layout::{DomainPieces, Piece, material_assemble};
use std::collections::BTreeMap;

#[test]
fn join_generated_rows_across_two_material_seams() {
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
    // Independently generated half-cylinder patches share seam vertex identities.
    let mut positions: BTreeMap<_, _> = source.0.iter().copied().enumerate().collect();
    for i in 0..sides {
        positions.insert(2 * sides + i, [source.0[i][0], source.0[i][1], 1.]);
    }
    let pieces = (0..2)
        .map(|slot| {
            let mut ids = Vec::new();
            let mut quads = Vec::new();
            for i in slot * sides / 2..(slot + 1) * sides / 2 {
                let j = (i + 1) % sides;
                for face in [
                    [i, j, 2 * sides + j, 2 * sides + i],
                    [2 * sides + i, 2 * sides + j, sides + j, sides + i],
                ] {
                    quads.push(
                        face.map(|v| {
                            if let Some(row) = ids.iter().position(|&id| id == v) {
                                row
                            } else {
                                ids.push(v);
                                ids.len() - 1
                            }
                        })
                        .to_vec(),
                    );
                }
            }
            let points = ids.iter().map(|v| positions[v]).collect();
            let piece = Piece {
                boundary: ids,
                points,
                faces: quads,
            };
            DomainPieces {
                original: piece.clone(),
                proposal: piece,
                slot: slot as i32,
            }
        })
        .collect();
    let layouts = material_assemble(
        (0..2 * sides).collect(),
        positions,
        pieces,
        vec![vec![0, 1]],
    )
    .unwrap();
    assert_eq!(layouts.len(), 1);
    let (points, faces, labels) = (&layouts[0].points, &layouts[0].faces, &layouts[0].labels);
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
