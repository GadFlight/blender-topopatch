//! Known-result graph order, visibility, wire cropping and retained incidence contracts.
use super::{MeshInput, Topology};
use crate::{errors::Error, neighborhood::build};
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
    let graph = build(&mesh, &[1, 0], &[0, 1], None).unwrap();
    assert_eq!(
        graph.0,
        vec![
            (1., 0., 0.),
            (0., 0., 0.),
            (1., 1., 0.),
            (0., 1., 0.),
            (2., 0., 0.)
        ]
    );
    assert_eq!(graph.1, vec![vec![1, 0, 2], vec![1, 2, 3]]);
    assert_eq!(graph.2, vec![false, true]);
    assert_eq!(graph.3, vec![0, 1]);
    assert_eq!(
        graph.4,
        vec![(1, 0), (0, 2), (2, 1), (2, 3), (3, 1), (0, 4)]
    );
    assert_eq!(graph.5, vec![0, 1, 2, 3, 4, 5]);
    assert_eq!(
        graph.6,
        vec![
            vec![1, 2, 4],
            vec![0, 2, 3],
            vec![0, 1, 3],
            vec![2, 1],
            vec![0]
        ]
    );
    assert_eq!(graph.7, vec![1, 0, 2, 3, 4]);
    let faces = mesh.topology.vertex_faces.get().unwrap() as *const _;
    assert_eq!(build(&mesh, &[1, 0], &[0, 1], None).unwrap(), graph);
    assert_eq!(mesh.topology.vertex_faces.get().unwrap() as *const _, faces);
    let moved = MeshInput {
        positions: Arc::new(vec![2.; 18]),
        topology: Arc::clone(&mesh.topology),
    };
    assert_eq!(
        build(&moved, &[1, 0], &[0, 1], None).unwrap().0,
        vec![(2., 2., 2.); 5]
    );
    assert_eq!(
        moved.topology.vertex_faces.get().unwrap() as *const _,
        faces
    );
    let empty = build(&mesh, &[], &[0, 1], None).unwrap();
    assert!(empty.0.is_empty() && empty.1.is_empty() && empty.6.is_empty());
}

#[test]
fn bad_graph_input_and_deadline() {
    let mesh = fixture();
    for ring in [vec![6], vec![1, 1]] {
        assert!(matches!(
            build(&mesh, &ring, &[0, 1], None),
            Err(Error::Invalid(_))
        ));
    }
    assert!(matches!(
        build(&mesh, &[0], &[], None),
        Err(Error::Invalid(_))
    ));
    assert!(matches!(
        build(&mesh, &[0], &[0, 1], Some(f64::NAN)),
        Err(Error::Invalid(_))
    ));
    assert!(matches!(
        build(&mesh, &[0], &[0, 1], Some(0.)),
        Err(Error::Timeout)
    ));
}

#[test]
fn virtual_boundary_keeps_disk_order_and_signed_ports() {
    use crate::neighborhood::{BoundaryInput, boundary};
    let mut graph: BoundaryInput = (
        vec![
            (0., 0., 0.),
            (1., 0., 0.),
            (0., 1., 0.),
            (2., 0., 0.),
            (0., 2., 0.),
            (2., 2., 0.),
        ],
        vec![],
        vec![],
        vec![],
        vec![(0, 1), (1, 2), (2, 0), (0, 3), (0, 4), (1, 5)],
        vec![-1; 6],
        vec![
            vec![2, 4, 1, 3],
            vec![0, 5, 2],
            vec![1, 0],
            vec![0],
            vec![0],
            vec![1],
        ],
    );
    let result = boundary(&graph, &[0, 1, 2], None).unwrap();
    assert_eq!(result.1, vec![0, 0, 0]);
    assert_eq!(result.2, vec![4, 3, 2]);
    assert!(!result.3 && !result.4 && result.5.is_empty());
    assert_eq!(
        result.6,
        vec![(-1, graph.0[4]), (-2, graph.0[3]), (-3, graph.0[5])]
    );
    assert!(result.7.is_empty());
    assert_eq!(result.8, vec![(0, -1), (0, -2), (1, -3)]);
    graph.1.push(vec![0, 1, 2]);
    graph.2.push(false);
    graph.3.push(-1);
    let filled = boundary(&graph, &[0, 1, 2], None).unwrap();
    assert_eq!(filled.1, vec![1, 1, 1]);
    assert!(filled.4);
    assert_eq!(filled.7, vec![vec![0, 1, 2]]);
    assert_eq!(filled.8, result.8);
    assert!(matches!(
        boundary(&graph, &[0, 1, 2], Some(0.)),
        Err(Error::Timeout)
    ));
    assert!(matches!(
        boundary(&graph, &[0, 0], None),
        Err(Error::Invalid(_))
    ));
    graph.6[0].push(5);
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
fn packed_vertex_tables_are_reused_by_graphs_and_coordinate_phases() {
    use pyo3::prelude::*;
    Python::initialize();
    Python::attach(|py| {
        let mesh = fixture();
        let unpack = |buffer: &super::IndexBuffer| buffer.slice().to_vec();
        let buffers = mesh.incident_vertex_buffers(py).unwrap();
        assert_eq!(unpack(&buffers[0]), [0, 3, 6, 9, 11, 13, 14]);
        assert_eq!(
            unpack(&buffers[1]),
            [0, 2, 4, 0, 1, 5, 1, 2, 3, 3, 4, 5, 6, 6]
        );
        assert_eq!(unpack(&buffers[2]), [0, 2, 3, 5, 6, 6, 6]);
        assert_eq!(unpack(&buffers[3]), [0, 1, 0, 0, 1, 1]);
        let (offsets, faces) = mesh.incident_face_buffers(py);
        assert_eq!(unpack(&offsets), [0, 1, 2, 4, 5, 6, 6, 6]);
        assert_eq!(unpack(&faces), [0, 0, 0, 1, 1, 1]);
        let edges = mesh.topology.vertex_edges.get().unwrap() as *const _;
        let faces = mesh.topology.vertex_faces.get().unwrap() as *const _;
        assert_eq!(
            buffers[0].slice().as_ptr(),
            mesh.topology.vertex_edges.get().unwrap().offsets.as_ptr()
        );
        assert_eq!(
            buffers[3].slice().as_ptr(),
            mesh.topology.vertex_faces.get().unwrap().edges.as_ptr()
        );
        let graph = build(&mesh, &[1, 0], &[0, 1], None).unwrap();
        let moved = mesh
            .with_positions(
                py,
                pyo3::buffer::PyBuffer::get(
                    &py.eval(
                    pyo3::ffi::c_str!("memoryview(__import__('array').array('f', [0.0]*18)).cast('B').cast('f', [6, 3])"),
                        None,
                        None,
                    )
                    .unwrap(),
                )
                .unwrap(),
            )
            .unwrap();
        let _ = moved.incident_vertex_buffers(py).unwrap();
        assert_eq!(mesh.topology.vertex_edges.get().unwrap() as *const _, edges);
        assert_eq!(
            moved.topology.vertex_faces.get().unwrap() as *const _,
            faces
        );
        assert_eq!(build(&mesh, &[1, 0], &[0, 1], None).unwrap(), graph);
    });
}

#[test]
fn readonly_python_views_keep_shared_indices_alive() {
    use pyo3::{buffer::PyBuffer, prelude::*};
    Python::initialize();
    Python::attach(|py| {
        let mesh = fixture();
        let mut buffers = mesh.incident_vertex_buffers(py).unwrap();
        let rows = buffers.pop().unwrap();
        let pointer = rows.slice().as_ptr();
        let owner = Py::new(py, rows).unwrap();
        let view = PyBuffer::<u8>::get(owner.bind(py)).unwrap();
        assert_eq!(view.buf_ptr().cast_const(), pointer.cast());
        assert!(view.readonly());
        drop(owner);
        drop(mesh);
        drop(buffers);
        assert_eq!(
            view.to_vec(py)
                .unwrap()
                .as_chunks::<4>()
                .0
                .iter()
                .map(|&b| i32::from_ne_bytes(b))
                .collect::<Vec<_>>(),
            [0, 1, 0, 0, 1, 1]
        );
    });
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
    assert!(crate::geometric::maps_checked(&mesh, &[0], 1e-5, &counted).is_ok());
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
            crate::geometric::maps_checked(&mesh, &[0], 1e-5, &expires),
            Err(Error::Timeout),
            "expiry at check {expiring} was ignored"
        );
    }
}
