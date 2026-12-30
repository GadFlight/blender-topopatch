// SPDX-License-Identifier: CC0-1.0
use _analysis::diffusion::*;
use _analysis::errors::Error;
use _analysis::mesh_input::MeshInput;
fn edge_mesh(edges: &[i32], vertices: usize) -> MeshInput {
    MeshInput::from_owned(
        vec![0.; vertices * 3],
        edges.to_vec(),
        vec![0],
        vec![],
        vec![],
    )
    .unwrap()
}

#[test]
fn neighbor_edge_rows_preserve_caller_order() {
    let edges = [0, 1, 1, 2, 2, 0];
    let mesh = edge_mesh(&edges, 3);
    let neighbors = vec![vec![2, 1], vec![0, 2], vec![1, 0]];
    assert_eq!(
        neighbor_edges(&mesh.topology, &[2, 0], &neighbors).unwrap(),
        vec![vec![1, 2], vec![2, 0]]
    );
}

#[test]
fn neighbor_edge_rows_reject_missing_rows_and_non_edges() {
    let edges = [0, 1, 1, 2];
    let mesh = edge_mesh(&edges, 3);
    assert_eq!(
        neighbor_edges(&mesh.topology, &[2], &[vec![1], vec![0]]),
        Err(Error::Invalid("Diffusion vertex has no neighbor row"))
    );
    for other in [0, 2, usize::MAX] {
        assert_eq!(
            neighbor_edges(&mesh.topology, &[0], &[vec![other]]),
            Err(Error::Invalid("Diffusion neighbor is not a mesh edge"))
        );
    }
}

#[test]
fn neighbor_edges_keep_last_duplicate_and_handle_isolated_vertices() {
    let mesh = edge_mesh(&[0, 1, 1, 0, 1, 1], 3);
    assert_eq!(
        neighbor_edges(&mesh.topology, &[0, 1, 2], &[vec![1], vec![0, 1], vec![]]).unwrap(),
        vec![vec![1], vec![1, 2], vec![]]
    );
    assert_eq!(mesh.topology.edge_between(3, 0), None);
    assert_eq!(mesh.topology.edge_between(0, usize::MAX), None);
}

#[test]
fn system_size_bounds_allow_long_paths_to_converge() {
    let count = 1025;
    let diagonal = vec![2.; count];
    let adjacent: Neighbors = (0..count)
        .map(|i| {
            [i.checked_sub(1), (i + 1 < count).then_some(i + 1)]
                .into_iter()
                .flatten()
                .map(|j| Coupling::new(j, 1.))
                .collect()
        })
        .collect();
    let mut rhs = vec![[0.; 3]; count];
    rhs[0][0] = 1.;
    let solved = solve(&diagonal, &adjacent, &rhs, 0., None).unwrap();
    for (i, point) in solved.iter().enumerate() {
        let expected = (count - i) as f64 / (count + 1) as f64;
        assert!((point[0] - expected).abs() < 1e-10);
        assert_eq!(&point[1..], &[0., 0.]);
    }
}

#[test]
fn equivalent_weighted_systems_have_the_same_solution() {
    let expected = [[0.25, -0.125, 0.], [0.5, 0.25, 0.]];
    for coordinates in [1e-8, 1., 1e8] {
        for weight in [1e-14, 1e-7, 1., 1e7, 1e14] {
            let diagonal = [2. * weight, 3. * weight];
            let adjacent = vec![
                vec![Coupling::new(1, weight)],
                vec![Coupling::new(0, weight)],
            ];
            let rhs = [
                std::array::from_fn(|a| {
                    weight * coordinates * (2. * expected[0][a] - expected[1][a])
                }),
                std::array::from_fn(|a| {
                    weight * coordinates * (3. * expected[1][a] - expected[0][a])
                }),
            ];
            let result = solve(&diagonal, &adjacent, &rhs, coordinates * 1e-3, None).unwrap();
            for (actual, reference) in result.iter().zip(expected) {
                for axis in 0..3 {
                    assert!(
                        (actual[axis] / coordinates - reference[axis]).abs() < 1e-10,
                        "weight={weight}, coordinate scale={coordinates}, result={result:?}"
                    );
                }
            }
        }
    }
}
