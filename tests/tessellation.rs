//! Known-result topology and degeneracy contracts for the Rust tessellator.
use crate::tessellation::polygon;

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
    let result = crate::tessellation::polygon_checked(&points, &|| {
        checks.set(checks.get() + 1);
        if checks.get() >= 4 {
            Err(crate::errors::Error::Timeout)
        } else {
            Ok(())
        }
    });
    assert_eq!(result, Err(crate::errors::Error::Timeout));
    assert_eq!(checks.get(), 4);
}

#[test]
fn convex_ears_and_warped_quad_diagonal() {
    let pentagon = [
        [0., 0., 0.],
        [2., 0., 0.],
        [3., 1., 0.],
        [1., 3., 0.],
        [0., 1., 0.],
    ];
    assert_eq!(polygon(&pentagon), vec![[4, 0, 1], [1, 2, 3], [1, 3, 4]]);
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
