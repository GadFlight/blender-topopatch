// SPDX-License-Identifier: CC0-1.0
//! Virtual graph remapping and malformed-input contracts, without a Blender oracle.
use _analysis::row_case::Provenance;
use _analysis::virtual_graph::{Graph, Removed, prepared};
use std::collections::{HashMap, HashSet};

fn quad() -> Graph {
    Graph {
        points: vec![(0., 0., 0.), (1., 0., 0.), (1., 1., 0.), (0., 1., 0.)],
        faces: vec![vec![0, 1, 2, 3]],
        hidden: vec![false],
        face_keys: vec![Provenance::Source(7)],
        edges: vec![(0, 1), (1, 2), (2, 3), (3, 0)],
        edge_keys: [10, 11, 12, 13].map(Provenance::Source).to_vec(),
        disk: vec![vec![1, 3], vec![0, 2], vec![1, 3], vec![2, 0]],
        vertex_keys: [20, 21, 22, 23].map(Provenance::Source).to_vec(),
        returns: Default::default(),
    }
}

#[test]
fn virtual_graph_preserves_stable_keys_and_coordinate_overlays() {
    let source = quad();
    let result = prepared(
        source.clone(),
        2,
        Removed {
            faces: HashSet::new(),
            edges: HashSet::new(),
            vertices: HashSet::new(),
        },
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
fn virtual_graph_rejects_bad_rows_and_outside_attachment_removal() {
    assert!(
        prepared(
            quad(),
            5,
            Removed {
                faces: HashSet::new(),
                edges: HashSet::new(),
                vertices: HashSet::new(),
            },
            HashMap::new()
        )
        .is_err()
    );
    assert!(
        prepared(
            quad(),
            0,
            Removed {
                faces: HashSet::new(),
                edges: HashSet::from([10]),
                vertices: HashSet::new(),
            },
            HashMap::new()
        )
        .is_err()
    );
    assert!(
        prepared(
            quad(),
            0,
            Removed {
                faces: HashSet::new(),
                edges: HashSet::new(),
                vertices: HashSet::from([20]),
            },
            HashMap::new()
        )
        .is_err()
    );
}
