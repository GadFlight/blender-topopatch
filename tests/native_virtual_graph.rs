// SPDX-License-Identifier: CC0-1.0
//! Virtual graph remapping and malformed-input contracts, without a Blender oracle.
use super::{Graph, prepared, with_face};
use std::collections::{HashMap, HashSet};

fn quad() -> Graph {
    (
        vec![(0., 0., 0.), (1., 0., 0.), (1., 1., 0.), (0., 1., 0.)],
        vec![vec![0, 1, 2, 3]],
        vec![false],
        vec![7],
        vec![(0, 1), (1, 2), (2, 3), (3, 0)],
        vec![10, 11, 12, 13],
        vec![vec![1, 3], vec![0, 2], vec![1, 3], vec![2, 0]],
        vec![20, 21, 22, 23],
    )
        .into()
}

#[test]
fn virtual_graph_preserves_stable_keys_and_coordinate_overlays() {
    let source = quad();
    let result = prepared(
        source.clone(),
        2,
        (HashSet::new(), HashSet::new(), HashSet::new()),
        HashMap::from([(22, (2., 3., 4.))]),
    )
    .unwrap();
    assert_eq!(result.points[2], (2., 3., 4.));
    assert_eq!(result.faces, source.faces);
    assert_eq!(result.face_keys, source.face_keys);
    assert_eq!(result.edge_keys, source.edge_keys);
    assert_eq!(result.disk, source.disk);
    assert_eq!(result.vertex_keys, source.vertex_keys);
}

#[test]
fn virtual_face_replacement_preserves_outside_edges_and_adds_virtual_keys() {
    let result = with_face(quad(), vec![0, 1, 2], Some(0), None).unwrap();
    assert_eq!(result.faces, vec![vec![0, 1, 2]]);
    assert_eq!(result.face_keys, vec![-1]);
    assert_eq!(&result.edge_keys[..4], &[10, 11, 12, 13]);
    assert_eq!(result.edge_keys[4], -1);
    assert!(result.edges.contains(&(2, 0)) || result.edges.contains(&(0, 2)));
    assert_eq!(result.vertex_keys, vec![20, 21, 22, 23]);
}

#[test]
fn virtual_graph_rejects_bad_rows_and_exterior_attachment_removal() {
    let mut source = quad();
    source.faces[0][0] = 4;
    assert!(with_face(source, vec![0, 1, 2], None, None).is_err());
    assert!(with_face(quad(), vec![0, 1, 4], None, None).is_err());
    assert!(with_face(quad(), vec![0, 1, 2], None, Some(HashSet::from([0]))).is_err());
    assert!(
        prepared(
            quad(),
            5,
            (HashSet::new(), HashSet::new(), HashSet::new()),
            HashMap::new()
        )
        .is_err()
    );
    assert!(
        prepared(
            quad(),
            0,
            (HashSet::new(), HashSet::from([10]), HashSet::new()),
            HashMap::new()
        )
        .is_err()
    );
    assert!(
        prepared(
            quad(),
            0,
            (HashSet::new(), HashSet::new(), HashSet::from([20])),
            HashMap::new()
        )
        .is_err()
    );
}
