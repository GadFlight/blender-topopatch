// SPDX-License-Identifier: CC0-1.0
//! PolygonArea contracts independently of Python buffer transport.
use _analysis::area::PolygonArea;

#[test]
fn area_retains_topology_and_remeasures_positions() {
    let area = PolygonArea::from_rows(4, vec![0, 4], vec![0, 1, 2, 3]).unwrap();
    let points = [0., 0., 0., 2., 0., 0., 2., 3., 0., 0., 3., 0.];
    assert_eq!(area.measure_rows(&points).unwrap(), 6.0);
    let scaled: Vec<_> = points.iter().map(|v| v * 2.).collect();
    assert_eq!(area.measure_rows(&scaled).unwrap(), 24.0);
    let triangles = PolygonArea::from_rows(4, vec![0, 3, 6], vec![0, 1, 2, 0, 2, 3]).unwrap();
    assert_eq!(triangles.measure_rows(&points).unwrap(), 6.0);
}

#[test]
fn area_rejects_malformed_topology_and_position_count() {
    for (offsets, corners) in [
        (vec![1, 4], vec![0, 1, 2, 3]),
        (vec![0, 5], vec![0, 1, 2, 3]),
        (vec![0, 4], vec![0, 1, 2, 4]),
        (vec![0, 2], vec![0, 1]),
    ] {
        assert!(PolygonArea::from_rows(4, offsets, corners).is_err());
    }
    let area = PolygonArea::from_rows(3, vec![0, 3], vec![0, 1, 2]).unwrap();
    assert!(area.measure_rows(&[0.; 8]).is_err());
    assert!(area.measure_rows(&[0.; 12]).is_err());
    assert_eq!(area.measure_rows(&[0.; 9]).unwrap(), 0.0);
}
