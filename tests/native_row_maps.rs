// SPDX-License-Identifier: CC0-1.0
//! How composed rows and source rows name each other, and which were created or removed.
use _analysis::region_context::{KeptRows, RegionContext, SourceRows};
use _analysis::row_case::{Fate, Provenance};
use _analysis::splice::{Edit, compose_shared, from_patch};
use std::collections::BTreeSet;

/// A strip of three quads whose first quad gives way to a fan around a new center vertex.
#[test]
fn composition_names_kept_created_and_removed_rows() {
    let points = (0..4)
        .flat_map(|x| [[x as f32, 0., 0.], [x as f32, 1., 0.]])
        .collect();
    let faces = (0..3)
        .map(|i| vec![2 * i, 2 * i + 2, 2 * i + 3, 2 * i + 1])
        .collect();
    let source = from_patch(points, faces).unwrap();
    let context = RegionContext::new(
        &source,
        _analysis::domains::FlagColumns::cleared(source.counts()),
        &_analysis::budget::Budget::start(None),
    )
    .unwrap();
    let edit = Edit {
        ring: vec![0, 2, 3, 1],
        faces: vec![0],
        edges: vec![],
        vertices: vec![],
        fill: _analysis::fill::Input {
            boundary: 4,
            points: vec![
                [0., 0., 0.],
                [1., 0., 0.],
                [1., 1., 0.],
                [0., 1., 0.],
                [0.5, 0.5, 0.],
            ],
            faces: (0..4).map(|i| vec![i, (i + 1) % 4, 4]).collect(),
        },
        selected: true,
    };
    let maps = compose_shared(&source, vec![edit], vec![], context.flags.slices())
        .unwrap()
        .maps;
    assert_eq!(
        maps.originals.iter().collect::<Vec<_>>(),
        (0..8)
            .map(Provenance::Source)
            .chain([Provenance::Created])
            .collect::<Vec<_>>()
    );
    assert_eq!(maps.vertex_rows, KeptRows::identity(8));
    assert_eq!(
        maps.face_rows.iter().collect::<Vec<_>>(),
        [Fate::Removed, Fate::Kept(0), Fate::Kept(1)]
    );
    assert_eq!(maps.face_rows.removed().collect::<Vec<_>>(), [0]);
    // Composed face 0 is source face 1; reading the map forward would call it removed.
    let composed = BTreeSet::from([0]);
    assert_eq!(maps.face_rows.naming(&composed).collect::<Vec<_>>(), [1]);
}

#[test]
fn stored_rows_are_absent_or_in_range() {
    assert!(SourceRows::from(vec![-1, 0, 1]).names_within(2));
    assert!(!SourceRows::from(vec![2]).names_within(2));
    assert!(!SourceRows::from(vec![-2]).names_within(2));
}
