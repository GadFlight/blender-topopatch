// SPDX-License-Identifier: CC0-1.0
use _analysis::budget::Budget;
use _analysis::errors::Error;
use _analysis::reflection::*;
#[test]
fn generated_disk_repairs_lopsided_interior_without_moving_the_rim() {
    let mut points = vec![
        [-1., -1., 0.],
        [1., -1., 0.],
        [1., 1., 0.],
        [-1., 1., 0.],
        [-0.2, -0.4, 0.1],
        [0.7, -0.4, 0.3],
        [0.6, 0.4, 0.3],
        [-0.3, 0.4, 0.1],
    ];
    let faces = vec![
        vec![0, 1, 5, 4],
        vec![1, 2, 6, 5],
        vec![2, 3, 7, 6],
        vec![3, 0, 4, 7],
        vec![4, 5, 6, 7],
    ];
    let rim = points[..4].to_vec();
    assert_eq!(
        extend_map(
            &[1, 0, 3, 2],
            points.len(),
            &faces,
            Some(&Budget::start(Some(0.)))
        ),
        Err(Error::Timeout)
    );
    let DiskPartners::Complete(maps) =
        disk_partners(4, &points, &faces, &[1, 2, 3], MIRROR_DISTANCE, None).unwrap()
    else {
        panic!("expected complete correspondence")
    };
    fit_partners(&mut points, 4, &[1, 2, 3], &maps);
    assert_eq!(points[..4], rim);
    for (mask, map) in [1, 2, 3].into_iter().zip(maps) {
        for (i, j) in map.into_iter().enumerate() {
            for (axis, coordinate) in points[i].into_iter().enumerate() {
                assert_eq!(
                    points[j][axis],
                    if mask & (1 << axis) == 0 {
                        coordinate
                    } else {
                        -coordinate
                    }
                );
            }
        }
    }
}

#[test]
fn correspondence_duplicates_faces_and_deadline() {
    let points = [[-1.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]];
    let faces = vec![vec![0, 1, 2]];
    assert_eq!(
        maps(&points, &faces, &[1], 1e-5, None).unwrap(),
        Some(vec![vec![1, 0, 2]])
    );
    let small = points.map(|point| point.map(|value| value * 1e-6));
    assert_eq!(
        maps(&small, &faces, &[1], 1e-5, None).unwrap(),
        Some(vec![vec![1, 0, 2]])
    );
    assert_eq!(
        maps(&points, &[vec![0, 2]], &[1], 1e-5, None).unwrap(),
        None
    );
    assert_eq!(maps(&[[0.0; 3]; 2], &[], &[1], 0.0, None).unwrap(), None);
    assert_eq!(
        maps(&points, &faces, &[1], 1e-5, Some(0.0)),
        Err(Error::Timeout)
    );
}

#[test]
fn parallel_correspondence() {
    let points: Vec<_> = (0..5000).map(|i| [i as f64 - 2499.5, 0.0, 0.0]).collect();
    let result = maps(&points, &[], &[1], 1e-6, None).unwrap().unwrap();
    assert_eq!(result[0], (0..5000).rev().collect::<Vec<_>>());
}

#[test]
fn packed_graph_checks_loose_edges_and_invalid_options() {
    let points = [[-1.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]];
    let packed = [0, 1, 2, 0, 2, 1, 2];
    let offsets = [0, 3, 5, 7];
    let row = |i: usize, buffer: &mut Vec<usize>| {
        buffer.extend_from_slice(&packed[offsets[i]..offsets[i + 1]])
    };
    assert_eq!(
        maps_from_rows(&points, 3, &row, &[1], 1e-5, None).unwrap(),
        Some(vec![vec![1, 0, 2]])
    );
    assert_eq!(
        maps_from_rows(&points, 2, &row, &[1], 1e-5, None).unwrap(),
        None
    );
    for tolerance in [-1.0, f64::NAN, f64::INFINITY] {
        assert!(matches!(
            maps_from_rows(&points, 3, &row, &[1], tolerance, None),
            Err(Error::Invalid(_))
        ));
    }
    assert_eq!(
        maps_from_rows(&points, 3, &row, &[1], 1e-5, Some(0.)),
        Err(Error::Timeout)
    );
}

#[test]
fn rows_are_validated_before_an_asymmetric_mesh_fails() {
    // Point 2 has no X mirror; the row still names a vertex outside the points.
    let points = [[-1.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.5, 1.0, 0.0]];
    assert!(matches!(
        maps(&points, &[vec![0, 1, 7]], &[1], 1e-5, None),
        Err(Error::Invalid(_))
    ));
    assert_eq!(maps(&points, &[vec![0, 1, 2]], &[1], 1e-5, None), Ok(None));
}

#[test]
fn ngons_and_degenerate_rows_keep_set_semantics() {
    // A pentagon fan around the origin is X-symmetric as a vertex set.
    let points = [
        [0.0, 0.0, 0.0],
        [-2.0, -1.0, 0.0],
        [2.0, -1.0, 0.0],
        [-1.0, 1.0, 0.0],
        [1.0, 1.0, 0.0],
        [0.0, 2.0, 0.0],
    ];
    let pentagon = vec![vec![1, 2, 4, 5, 3]];
    assert_eq!(
        maps(&points, &pentagon, &[1], 1e-5, None).unwrap(),
        Some(vec![vec![0, 2, 1, 4, 3, 5]])
    );
    // A quad listing a vertex twice is compared as the three-vertex set it names.
    let degenerate = vec![vec![1, 2, 4, 4], vec![1, 2, 3]];
    assert!(
        maps(&points, &degenerate, &[1], 1e-5, None)
            .unwrap()
            .is_some()
    );
    assert_eq!(
        maps(&points, &[vec![1, 2, 4]], &[1], 1e-5, None).unwrap(),
        None
    );
}
