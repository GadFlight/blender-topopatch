// SPDX-License-Identifier: CC0-1.0
//! Known-result topology and degeneracy contracts for the Rust tessellator.
use _analysis::tessellation::polygon;

#[test]
fn checked_tessellation_stops_inside_polygon_work() {
    let points: Vec<_> = (0..512)
        .map(|i| {
            let angle = i as f32 * std::f32::consts::TAU / 512.;
            let radius = if i % 2 == 0 { 1. } else { 0.5 };
            [radius * angle.cos(), radius * angle.sin(), 0.]
        })
        .collect();
    let checks = std::cell::Cell::new(0);
    let result = _analysis::tessellation::polygon_checked(&points, &|| {
        checks.set(checks.get() + 1);
        if checks.get() >= 4 {
            Err(_analysis::errors::Error::Timeout)
        } else {
            Ok(())
        }
    });
    assert_eq!(result, Err(_analysis::errors::Error::Timeout));
    assert_eq!(checks.get(), 4);
}

#[test]
fn convex_partition_and_publication_diagonal() {
    let pentagon = [
        [0., 0., 0.],
        [2., 0., 0.],
        [3., 1., 0.],
        [1., 3., 0.],
        [0., 1., 0.],
    ];
    check_partition(&pentagon);
    let square = [[0., 0., 0.], [1., 0., 0.], [1., 1., 0.], [0., 1., 0.]];
    assert_eq!(polygon(&square), vec![[0, 1, 2], [0, 2, 3]]);
}

#[test]
fn collapsed_polygon_keeps_complete_distinct_index_triangles() {
    let points = [[0., 0., 0.]; 9];
    let rows = polygon(&points);
    assert_eq!(rows.len(), points.len() - 2);
    assert!(rows.iter().all(|tri| tri[0] != tri[1]
        && tri[1] != tri[2]
        && tri[0] != tri[2]
        && tri.iter().all(|&i| i < points.len())));
}

fn check_partition(face: &[[f32; 3]]) {
    let rows = polygon(face);
    assert_eq!(rows.len(), face.len() - 2);
    let mut directed = std::collections::BTreeSet::new();
    let mut twice_area = 0.;
    let mut expected = 0.;
    let det = |a: [f32; 3], b: [f32; 3]| a[0] * b[1] - a[1] * b[0];
    for i in 0..face.len() {
        expected += det(face[i], face[(i + 1) % face.len()]);
    }
    for [a, b, c] in rows {
        let signed = det(face[a], face[b]) + det(face[b], face[c]) + det(face[c], face[a]);
        assert!(signed * expected > 0.);
        twice_area += signed;
        for pair in [(a, b), (b, c), (c, a)] {
            assert!(directed.insert(pair));
        }
    }
    assert_eq!(twice_area, expected);
    for i in 0..face.len() {
        assert!(directed.remove(&(i, (i + 1) % face.len())));
    }
    assert!(directed.iter().all(|&(a, b)| directed.contains(&(b, a))));
}

#[test]
fn concave_and_collinear_edges_preserve_coverage_in_both_directions() {
    let mut points = [
        [0., 0., 0.],
        [1., 0., 0.],
        [3., 0., 0.],
        [3., 3., 0.],
        [2., 1., 0.],
        [0., 3., 0.],
    ];
    for _ in 0..2 {
        for _ in 0..points.len() {
            check_partition(&points);
            points.rotate_left(1);
        }
        points.reverse();
    }
}

#[test]
fn nearest_point_orders_equal_donors_by_id_and_handles_large_coordinates() {
    use _analysis::point_index::{Closest, Samples};
    assert!(Samples::new(&[]).is_none());
    let tree = Samples::new(&[[1., 0., 0.], [-1., 0., 0.], [-1., 0., 0.]]).unwrap();
    let found = |squared, id| Closest { squared, id };
    assert_eq!(tree.closest([0.; 3]), found(1., 0));
    assert_eq!(tree.closest([-1., 0., 0.]), found(0., 1));
    let far = Samples::new(&[[-1e30, 0., 0.], [1e30, 0., 0.]]).unwrap();
    assert_eq!(far.closest([2e30, 0., 0.]).id, 1);
}

#[test]
fn concave_cap_has_three_positive_triangles_and_an_odd_rim() {
    let cap = [
        [0., 0., 0.],
        [2., 0., 0.],
        [2., 2., 0.],
        [1., 0.75, 0.],
        [0., 2., 0.],
    ];
    let triangles = polygon(&cap);
    assert_eq!(triangles.len(), 3);
    let mut area = 0.;
    for triangle in triangles {
        let [a, b, c] = triangle.map(|i| cap[i]);
        let cross = (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0]);
        assert!(cross > 0.);
        area += cross / 2.;
    }
    assert_eq!(area, 2.75);
    let normal = [0., 0., 1.];
    assert!(topopatch_geometry::quadrangulate(&cap, normal).is_none());
    let square = [cap[0], cap[1], cap[2], cap[4]];
    assert!(topopatch_geometry::quadrangulate(&square, normal).is_some());
}
