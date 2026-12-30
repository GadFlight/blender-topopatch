// SPDX-License-Identifier: CC0-1.0
use _analysis::region_context::finished::nearest_fixed;
use _analysis::unfold::{GuidedFaces, fold_corners, unfold, untangled};
use _analysis::{Point, budget::Budget, region_context::RegionContext};
use std::collections::BTreeSet;

/// A folded grid on a flat source is flattened without moving its border, and a fill that
/// does not fold is left alone.
#[test]
fn unfolding_moves_only_free_vertices() {
    let points: Vec<Point> = (0..25)
        .map(|v| [(v % 5) as f32, (v / 5) as f32, 0.])
        .collect();
    let faces: Vec<Vec<usize>> = (0..16)
        .map(|f| f / 4 * 5 + f % 4)
        .map(|v| vec![v, v + 1, v + 6, v + 5])
        .collect();
    let mesh = _analysis::splice::from_patch(points.clone(), faces.clone()).unwrap();
    let budget = Budget::start(None);
    let ctx = RegionContext::new(
        &mesh,
        _analysis::domains::FlagColumns::cleared(mesh.counts()),
        &budget,
    )
    .unwrap();
    let members: BTreeSet<usize> = (0..16).collect();
    // Number the border first, as every fill does.
    let border = |v: usize| [v % 5, v / 5].iter().any(|i| [0, 4].contains(i));
    let order: Vec<usize> = (0..25)
        .filter(|&v| border(v))
        .chain((0..25).filter(|&v| !border(v)))
        .collect();
    let place = |v: usize| order.iter().position(|&w| w == v).unwrap();
    let mut fill: Vec<Point> = order.iter().map(|&v| points[v]).collect();
    let records = [GuidedFaces {
        guide: Some(_analysis::disk_input::RowSource::for_faces(&ctx, &members, &budget).unwrap()),
        faces: faces
            .iter()
            .map(|face| face.iter().map(|&v| place(v)).collect())
            .collect(),
    }];
    let run = |fill: &[Point]| unfold(fill, 16, &records, &[], &[], usize::MAX, &budget).unwrap();
    assert!(run(&fill).is_none());
    // The middle vertex crosses the next column, which also makes a face cross itself.
    fill[place(12)] = [3.6, 2.3, 0.];
    let valid = |fill: &[Point]| {
        let checked = |face| _analysis::face_checks::valid_indexed(fill, face);
        records[0].faces.iter().all(|face| checked(face))
    };
    assert!(!valid(&fill));
    assert!(!fold_corners(&records, &fill, &budget).unwrap().is_empty());
    let repaired = run(&fill).expect("an unfolded grid").points;
    assert!(
        fold_corners(&records, &repaired, &budget)
            .unwrap()
            .is_empty()
    );
    assert!(valid(&repaired));
    assert_eq!(repaired[..16], fill[..16]);
}

/// A folded corner names itself when it is a fixed existing vertex; otherwise the nearest
/// fixed vertex that has a source, skipping fixed points created on a seam.
#[test]
fn fold_corners_name_the_nearest_existing_fixed_vertex() {
    let points: [[f32; 3]; 5] = [
        [0., 0., 0.],
        [1., 0., 0.],
        [2., 0., 0.],
        [3.2, 0., 0.],
        [2.4, 0.5, 0.],
    ];
    let existing = |i: usize| i != 2;
    assert_eq!(nearest_fixed(&points, 4, 1, existing), Some(1));
    assert_eq!(nearest_fixed(&points, 4, 4, existing), Some(3));
    assert_eq!(nearest_fixed(&points, 4, 2, existing), Some(1));
    assert_eq!(nearest_fixed(&points, 4, 4, |_| false), None);
}

/// A vertex pulled out past the far side of its four-quad star moves back inside it,
/// where every corner touching it is positive; a vertex already inside stays put.
#[test]
fn untangling_returns_an_inverted_vertex_inside_its_star() {
    let ring: [[f32; 3]; 8] = [
        [1., 0., 0.],
        [1., 1., 0.],
        [0., 1., 0.],
        [-1., 1., 0.],
        [-1., 0., 0.],
        [-1., -1., 0.],
        [0., -1., 0.],
        [1., -1., 0.],
    ];
    let stars: Vec<Vec<[f32; 3]>> = (0..4)
        .map(|q| (0..3).map(|k| ring[(2 * q + k) % 8]).collect())
        .collect();
    let normal = [0., 0., 1.];
    assert_eq!(untangled([0.2, 0.1, 0.], normal, &stars, 1.), None);
    let moved = untangled([1.6, 0.3, 0.], normal, &stars, 1.).expect("an untangled place");
    assert!(moved[0].abs() < 1. && moved[1].abs() < 1., "{moved:?}");
    assert_eq!(untangled(moved, normal, &stars, 1.), None);
    // With the faces wound the other way round the normal, the same rule applies.
    let reversed: Vec<Vec<[f32; 3]>> = stars
        .iter()
        .map(|star| star.iter().rev().copied().collect())
        .collect();
    assert!(untangled([1.6, 0.3, 0.], normal, &reversed, -1.).is_some());
}
