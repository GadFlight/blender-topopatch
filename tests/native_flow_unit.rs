// SPDX-License-Identifier: CC0-1.0
use _analysis::errors::Error;
use _analysis::flow::*;
use std::collections::BTreeMap;
#[test]
fn square_without_external_ports() {
    let square = _analysis::flow::Geometry {
        points: vec![[0., 0., 0.], [1., 0., 0.], [1., 1., 0.], [0., 1., 0.]],
        faces: vec![vec![0, 1, 2, 3]],
    };
    let score = evaluate(&square, &OutsideInput::default(), &|| Ok(())).unwrap();
    assert_eq!(
        (score.considered, score.exits, score.poles),
        (0, 0, 4),
        "{score:?}"
    );
    assert_eq!(score.path_cost, 0.);
}

#[test]
fn column_through_a_grid_is_one_clean_flow() {
    // A 2x2 patch (rim 0..7, center 8) with one quad above and one below the middle column.
    let patch = _analysis::flow::Geometry {
        points: vec![
            [0., 0., 0.],
            [1., 0., 0.],
            [2., 0., 0.],
            [2., 1., 0.],
            [2., 2., 0.],
            [1., 2., 0.],
            [0., 2., 0.],
            [0., 1., 0.],
            [1., 1., 0.],
        ],
        faces: vec![
            vec![0, 1, 8, 7],
            vec![1, 2, 3, 8],
            vec![8, 3, 4, 5],
            vec![7, 8, 5, 6],
        ],
    };
    let outside = BTreeMap::from([
        (1, [0., -1., 0.]),
        (2, [1., -1., 0.]),
        (3, [2., -1., 0.]),
        (4, [0., 3., 0.]),
        (5, [1., 3., 0.]),
        (6, [2., 3., 0.]),
    ]);
    use _analysis::flow::FlowVertex::{Inside, Outside};
    let face = |a, b, c, d| vec![a, b, c, d];
    let faces = vec![
        face(Outside(1), Outside(2), Inside(1), Inside(0)),
        face(Outside(2), Outside(3), Inside(2), Inside(1)),
        face(Inside(6), Inside(5), Outside(5), Outside(4)),
        face(Inside(5), Inside(4), Outside(6), Outside(5)),
    ];
    let port = |vertex, neighbor| Port {
        vertex: Inside(vertex),
        neighbor: Outside(neighbor),
    };
    let ports = vec![port(1, 2), port(5, 5)];
    let outside = OutsideInput {
        outside,
        faces,
        ports,
        returns: Vec::new(),
    };
    let score = evaluate(&patch, &outside, &|| Ok(())).unwrap();
    assert_eq!((score.considered, score.exits, score.poles), (2, 2, 6));
    assert!(score.path_cost.abs() < 1e-12);
}

#[test]
fn interruption_inside_indexing_and_shape() {
    use std::sync::atomic::{AtomicUsize, Ordering};
    let calls = AtomicUsize::new(0);
    let check = || {
        if calls.fetch_add(1, Ordering::Relaxed) >= 8 {
            Err(Error::Timeout)
        } else {
            Ok(())
        }
    };
    let input = Geometry {
        points: vec![[0., 0., 0.]; 4],
        faces: vec![vec![0, 1, 2, 3]; 1000],
    };
    assert_eq!(
        evaluate(&input, &OutsideInput::default(), &check),
        Err(Error::Timeout)
    );
    assert_eq!(calls.load(Ordering::Relaxed), 9);
    calls.store(0, Ordering::Relaxed);
    let faces = vec![vec![0, 1, 2, 3]; 3000];
    assert_eq!(
        _analysis::explore::polygon_shape_checked(&input.points, &faces, &check),
        Err(Error::Timeout)
    );
    assert_eq!(calls.load(Ordering::Relaxed), 9);
}
