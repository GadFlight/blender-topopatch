//! Cooperative queue cancellation reaches the numerical rotation-fitting loops.
use super::*;
use std::cell::Cell;

#[test]
fn stop_callback_is_checked_inside_rotation_fitting() {
    let points = vec![
        [-1., -1., 0.],
        [0., -1., 0.],
        [1., -1., 0.],
        [1., 0., 0.],
        [1., 1., 0.],
        [0., 1., 0.],
        [-1., 1., 0.],
        [-1., 0., 0.],
        [0.2, 0.1, 0.],
    ];
    let faces = vec![[0, 1, 8, 7], [1, 2, 3, 8], [8, 3, 4, 5], [7, 8, 5, 6]];
    let checks = Cell::new(0);
    let edit = Edit {
        faces: [0, 1],
        removed: [1, 8],
        inserted: [0, 2],
        quads: [faces[0], faces[1]],
    };
    let result = evaluate(8, &points, faces, edit, &Vec::new(), 10_000, &|| {
        checks.set(checks.get() + 1);
        checks.get() >= 2
    });
    assert_eq!(checks.get(), 2);
    assert_eq!(result.status, "time_limit");
    assert_eq!(result.iterations, 0);
    assert_eq!(result.points, points);
}

/// A 4 by 4 quad grid in row-major vertex order. Moves are indexed by connectivity
/// alone, so the rim does not have to come first as it does in a fitted source.
fn grid_source() -> RotationSource {
    let side = 5;
    let points: Vec<Point64> = (0..side * side)
        .map(|i| [(i % side) as f64, (i / side) as f64, 0.])
        .collect();
    let faces: Vec<Quad> = (0..side - 1)
        .flat_map(|y| {
            (0..side - 1).map(move |x| {
                let a = y * side + x;
                [a, a + 1, a + side + 1, a + side]
            })
        })
        .collect();
    let edits = rotations(&faces, None).unwrap();
    let groups = compound_groups(&edits, &Vec::new(), None).unwrap();
    RotationSource {
        boundary: 3,
        points,
        faces,
        symmetry: Vec::new(),
        edits,
        groups,
    }
}

#[test]
fn selected_moves_are_disjoint_and_keep_priority_order() {
    let source = grid_source();
    assert!(source.groups.len() > 8);
    let order: Vec<_> = (0..source.groups.len()).rev().collect();
    let chosen = source.select(&order);
    assert!(chosen.len() >= 2 && chosen.len() < order.len());
    assert!(chosen.windows(2).all(|pair| pair[0] > pair[1]));
    assert_eq!(source.select(&chosen), chosen);
    assert_eq!(source.select(&[chosen[0], chosen[0]]), vec![chosen[0]]);
    let mut faces = BTreeSet::new();
    let mut inserted = BTreeSet::new();
    for &index in &chosen {
        for &row in &source.groups[index] {
            assert!(
                source.edits[row]
                    .faces
                    .iter()
                    .all(|&face| faces.insert(face))
            );
            assert!(inserted.insert(source.edits[row].inserted));
        }
    }
    // Every move left out conflicts with a higher-priority move that was kept.
    for &index in &order {
        if !chosen.contains(&index) {
            let mut earlier: Vec<_> = chosen.iter().copied().filter(|&i| i > index).collect();
            let kept = earlier.clone();
            earlier.push(index);
            assert_eq!(source.select(&earlier), kept);
        }
    }
}

#[test]
fn composition_applies_every_selected_move_once() {
    let source = grid_source();
    let order: Vec<_> = (0..source.groups.len()).collect();
    let chosen = source.select(&order);
    let composed = source.compose(&chosen, 0, &|| false);
    assert_eq!(composed.faces.len(), source.faces.len());
    assert_eq!(composed.points, source.points);
    let edges: BTreeSet<_> = composed
        .faces
        .iter()
        .flat_map(|face| (0..4).map(move |i| edge(face[i], face[(i + 1) % 4])))
        .collect();
    for &index in &chosen {
        for &row in &source.groups[index] {
            assert!(edges.contains(&source.edits[row].inserted));
            assert!(!edges.contains(&source.edits[row].removed));
        }
    }
    let single = source.compose(&chosen[..1], 0, &|| false);
    assert_eq!(single.faces, source.evaluate(chosen[0], 0, &|| false).faces);
    let changed = single
        .faces
        .iter()
        .zip(&source.faces)
        .filter(|(new, old)| new != old)
        .count();
    assert_eq!(changed, 2 * source.groups[chosen[0]].len());
}
