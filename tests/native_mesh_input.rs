// SPDX-License-Identifier: CC0-1.0
use _analysis::mesh_input::{Incidence, MeshInput};

#[test]
fn composed_tables_check_corner_edges_only_from_the_first_new_face() {
    // Two triangles over four vertices; the first face's corner edges are deliberately
    // inconsistent, as a carried face never is.
    let positions = vec![0.; 12];
    let edges = vec![0, 1, 1, 2, 2, 0, 2, 3, 3, 0];
    let offsets = vec![0, 3, 6];
    let corners = vec![0, 1, 2, 0, 2, 3];
    let bad_first = [1, 0, 2, 2, 3, 4];
    let good = [0, 1, 2, 2, 3, 4];
    let compose = |corner_edges: &[i32], first: usize| {
        MeshInput::from_composed(
            positions.clone(),
            edges.clone(),
            offsets.clone(),
            corners.clone(),
            corner_edges.to_vec(),
            first,
        )
    };
    assert!(compose(&good, 0).is_ok());
    assert!(compose(&bad_first, 0).is_err());
    assert!(compose(&bad_first, 1).is_ok());
    let bad_second = [0, 1, 2, 3, 2, 4];
    assert!(compose(&bad_second, 1).is_err());
    // Range checks still cover carried faces.
    assert!(compose(&[0, 1, 9, 2, 3, 4], 2).is_err());
}

#[test]
fn packed_incidence_keeps_source_order_and_isolated_vertices() {
    let incidence = Incidence::build(5, &[0, 2, 1, 2, 0, 3, 2, 3]);
    assert_eq!(incidence.at(0), &[0, 2]);
    assert_eq!(incidence.at(1), &[1]);
    assert_eq!(incidence.at(2), &[0, 1, 3]);
    assert_eq!(incidence.at(3), &[2, 3]);
    assert!(incidence.at(4).is_empty());
    let empty = Incidence::build(0, &[]);
    assert_eq!(empty.offsets.as_slice(), &[0]);
    assert!(empty.edges.is_empty());
}
