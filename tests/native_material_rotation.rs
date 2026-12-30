// SPDX-License-Identifier: CC0-1.0
use _analysis::region_context::untangle::*;
use _analysis::{Point, budget::Budget};
use std::collections::BTreeSet;
/// Two rows of quads across x = -2..2, mirrored in x. The vertices on x = ±1 are pulled
/// apart so that every other division of a pair of quads is convex.
fn mirrored_strip() -> (Vec<Point>, Vec<Vec<usize>>, Vec<usize>) {
    let id = |x: i32, y: usize| (x + 2) as usize + 5 * y;
    let points = (0..2)
        .flat_map(|y| (-2..=2).map(move |x: i32| (x, y)))
        .map(|(x, y)| {
            let bulge = if x.abs() == 1 { 0.3 } else { 0. };
            let y = if y == 0 { -bulge } else { 1. + bulge };
            [x as f32, y as f32, 0.]
        })
        .collect();
    let faces = (-2..2)
        .map(|x| vec![id(x, 0), id(x + 1, 0), id(x + 1, 1), id(x, 1)])
        .collect();
    let mirror = (0..2)
        .flat_map(|y| (-2..=2).map(move |x| id(-x, y)))
        .collect();
    (points, faces, mirror)
}

fn has_edge(faces: &[Vec<usize>], a: usize, b: usize) -> bool {
    faces.iter().any(|f| {
        (0..f.len()).any(|i| {
            _analysis::vector::edge(f[i], f[(i + 1) % f.len()]) == _analysis::vector::edge(a, b)
        })
    })
}

#[test]
fn rotation_turns_the_shared_edge_and_its_reflection_together() {
    let (points, mut faces, mirror) = mirrored_strip();
    let budget = Budget::start(None);
    let crossed = BTreeSet::from([2]);
    let mut offered = 0;
    let rotated = rotate_material(
        &points,
        &mut faces,
        &[0; 4],
        Some(&mirror),
        &crossed,
        &budget,
        &mut |rows: &[Vec<usize>]| {
            offered += 1;
            // The admitted layout changes both copies of the edge in the same trial.
            Ok(!has_edge(rows, 8, 3) && !has_edge(rows, 6, 1))
        },
    )
    .unwrap();
    assert!(rotated);
    assert!(offered >= 1);
    assert!(!has_edge(&faces, 8, 3) && !has_edge(&faces, 6, 1));
    assert_eq!(faces.len(), 4);
    assert!(faces.iter().all(|f| f.len() == 4));
    assert!(
        faces
            .iter()
            .all(|f| _analysis::face_checks::valid_indexed(&points, f))
    );
}

#[test]
fn rotation_keeps_material_domains_and_refused_layouts() {
    let (points, faces, mirror) = mirrored_strip();
    let budget = Budget::start(None);
    let crossed = BTreeSet::from([2]);
    // The quads beside the edge belong to different materials: nothing can turn.
    let mut changed = faces.clone();
    let mut offered = 0;
    assert!(
        !rotate_material(
            &points,
            &mut changed,
            &[0, 1, 0, 1],
            Some(&mirror),
            &crossed,
            &budget,
            &mut |_: &[Vec<usize>]| {
                offered += 1;
                Ok(true)
            },
        )
        .unwrap()
    );
    assert_eq!((offered, &changed), (0, &faces));
    // Every trial refused: the layout is left unchanged.
    let mut refused = faces.clone();
    assert!(
        !rotate_material(
            &points,
            &mut refused,
            &[0; 4],
            None,
            &crossed,
            &budget,
            &mut |_: &[Vec<usize>]| Ok(false),
        )
        .unwrap()
    );
    assert_eq!(refused, faces);
}
