// SPDX-License-Identifier: CC0-1.0
//! Known-result graph order, visibility, wire cropping and retained incidence contracts.
use _analysis::errors::Error;
use _analysis::flow::FlowVertex;
use _analysis::mesh_input::{MeshInput, Topology};
use _analysis::neighborhood::build;
use _analysis::row_case::Provenance;
use std::sync::{Arc, OnceLock};

fn fixture() -> MeshInput {
    MeshInput {
        positions: Arc::new(vec![
            0., 0., 0., 1., 0., 0., 1., 1., 0., 0., 1., 0., 2., 0., 0., 9., 9., 9.,
        ]),
        topology: Arc::new(Topology {
            vertices: 6,
            edges: vec![0, 1, 1, 2, 2, 0, 2, 3, 3, 0, 1, 4, 4, 5],
            offsets: vec![0, 3, 6],
            corners: vec![0, 1, 2, 0, 2, 3],
            corner_edges: vec![0, 1, 2, 2, 3, 4],
            vertex_edges: OnceLock::new(),
            vertex_faces: OnceLock::new(),
            edge_faces: OnceLock::new(),
        }),
    }
}

#[test]
fn stable_graph_rows_and_wire_crop() {
    let mesh = fixture();
    let graph = build(&mesh, &[1, 0], &[0, 1], None, None).unwrap();
    assert_eq!(
        graph.points,
        vec![
            (1., 0., 0.),
            (0., 0., 0.),
            (1., 1., 0.),
            (0., 1., 0.),
            (2., 0., 0.)
        ]
    );
    assert_eq!(graph.faces, vec![vec![1, 0, 2], vec![1, 2, 3]]);
    assert_eq!(graph.hidden, vec![false, true]);
    assert_eq!(graph.face_keys, [0, 1].map(Provenance::Source));
    assert_eq!(
        graph.edges,
        vec![(1, 0), (0, 2), (2, 1), (2, 3), (3, 1), (0, 4)]
    );
    assert_eq!(graph.edge_keys, [0, 1, 2, 3, 4, 5].map(Provenance::Source));
    assert_eq!(
        graph.disk,
        vec![
            vec![1, 2, 4],
            vec![0, 2, 3],
            vec![0, 1, 3],
            vec![2, 1],
            vec![0]
        ]
    );
    assert_eq!(graph.vertex_keys, [1, 0, 2, 3, 4].map(Provenance::Source));
    let faces = mesh.topology.vertex_faces.get().unwrap() as *const _;
    assert_eq!(build(&mesh, &[1, 0], &[0, 1], None, None).unwrap(), graph);
    assert_eq!(mesh.topology.vertex_faces.get().unwrap() as *const _, faces);
    let moved = MeshInput {
        positions: Arc::new(vec![2.; 18]),
        topology: Arc::clone(&mesh.topology),
    };
    assert_eq!(
        build(&moved, &[1, 0], &[0, 1], None, None).unwrap().points,
        vec![(2., 2., 2.); 5]
    );
    assert_eq!(
        moved.topology.vertex_faces.get().unwrap() as *const _,
        faces
    );
    let empty = build(&mesh, &[], &[0, 1], None, None).unwrap();
    assert!(empty.points.is_empty() && empty.faces.is_empty() && empty.disk.is_empty());
}

#[test]
fn bad_graph_input_and_deadline() {
    let mesh = fixture();
    for ring in [vec![6], vec![1, 1]] {
        assert!(matches!(
            build(&mesh, &ring, &[0, 1], None, None),
            Err(Error::Invalid(_))
        ));
    }
    assert!(matches!(
        build(&mesh, &[0], &[], None, None),
        Err(Error::Invalid(_))
    ));
    assert!(matches!(
        build(&mesh, &[0], &[0, 1], None, Some(f64::NAN)),
        Err(Error::Invalid(_))
    ));
    assert!(matches!(
        build(&mesh, &[0], &[0, 1], None, Some(0.)),
        Err(Error::Timeout)
    ));
}

#[test]
fn virtual_boundary_keeps_disk_order_and_numbered_ports() {
    use _analysis::neighborhood::{OutsidePoint, Port, graph_boundary as boundary};
    let mut graph = _analysis::virtual_graph::Graph {
        points: vec![
            (0., 0., 0.),
            (1., 0., 0.),
            (0., 1., 0.),
            (2., 0., 0.),
            (0., 2., 0.),
            (2., 2., 0.),
        ],
        faces: vec![],
        hidden: vec![],
        face_keys: vec![],
        edges: vec![(0, 1), (1, 2), (2, 0), (0, 3), (0, 4), (1, 5)],
        edge_keys: vec![Provenance::Created; 6],
        disk: vec![
            vec![2, 4, 1, 3],
            vec![0, 5, 2],
            vec![1, 0],
            vec![0],
            vec![0],
            vec![1],
        ],
        vertex_keys: vec![],
        returns: Default::default(),
    };
    let result = boundary(&graph, &[0, 1, 2], None).unwrap();
    assert_eq!(result.counts, vec![0, 0, 0]);
    assert_eq!(result.valences, vec![4, 3, 2]);
    assert!(!result.eligible && !result.open && result.chords.is_empty());
    let outside = |number, v: usize| OutsidePoint {
        number,
        point: graph.points[v],
    };
    assert_eq!(
        result.outside_points,
        vec![outside(0, 4), outside(1, 3), outside(2, 5)]
    );
    assert!(result.outside_faces.is_empty());
    let port = |ring_index, number| Port {
        ring_index,
        neighbor: FlowVertex::Outside(number),
    };
    assert_eq!(result.ports, vec![port(0, 0), port(0, 1), port(1, 2)]);
    graph.faces.push(vec![0, 1, 2]);
    graph.hidden.push(false);
    graph.face_keys.push(Provenance::Created);
    let filled = boundary(&graph, &[0, 1, 2], None).unwrap();
    assert_eq!(filled.counts, vec![1, 1, 1]);
    assert!(filled.open);
    assert_eq!(
        filled.outside_faces,
        vec![[0, 1, 2].map(FlowVertex::Inside).to_vec()]
    );
    assert_eq!(filled.ports, result.ports);
    assert!(matches!(
        boundary(&graph, &[0, 1, 2], Some(0.)),
        Err(Error::Timeout)
    ));
    assert!(matches!(
        boundary(&graph, &[0, 0], None),
        Err(Error::Invalid(_))
    ));
    graph.disk[0].push(5);
    assert!(matches!(
        boundary(&graph, &[0, 1, 2], None),
        Err(Error::Invalid(_))
    ));
}

#[test]
fn cancelled_incidence_keeps_only_complete_indices() {
    let mesh = fixture();
    let result = mesh.prepare_neighborhood(&|| {
        if mesh.topology.vertex_edges.get().is_some() {
            Err(Error::Timeout)
        } else {
            Ok(())
        }
    });
    assert!(matches!(result, Err(Error::Timeout)));
    assert!(mesh.topology.vertex_edges.get().is_some());
    assert!(mesh.topology.vertex_faces.get().is_none());
    let edges = mesh.topology.vertex_edges.get().unwrap() as *const _;
    mesh.prepare_neighborhood(&|| Ok(())).unwrap();
    assert_eq!(mesh.topology.vertex_edges.get().unwrap() as *const _, edges);
    assert_eq!(mesh.vertex_face_rows(0), &[0, 1]);
    assert_eq!(mesh.vertex_edge_rows(4), &[5, 6]);
}

#[test]
fn geometric_matching_checks_every_query_and_propagates_each_expiry() {
    use std::sync::atomic::{AtomicUsize, Ordering};
    let mesh = fixture();
    let calls = AtomicUsize::new(0);
    let counted = || {
        calls.fetch_add(1, Ordering::Relaxed);
        Ok(())
    };
    assert!(_analysis::geometric::maps_checked(&mesh, &[0], 1e-5, &counted).is_ok());
    let total = calls.load(Ordering::Relaxed);
    // At least one check per vertex query, beyond setup.
    assert!(total > 6, "{total} checks");
    for expiring in 1..=total {
        let calls = AtomicUsize::new(0);
        let expires = || {
            if calls.fetch_add(1, Ordering::Relaxed) + 1 == expiring {
                Err(Error::Timeout)
            } else {
                Ok(())
            }
        };
        let mesh = fixture();
        assert_eq!(
            _analysis::geometric::maps_checked(&mesh, &[0], 1e-5, &expires),
            Err(Error::Timeout),
            "expiry at check {expiring} was ignored"
        );
    }
}
