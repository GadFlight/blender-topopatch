// SPDX-License-Identifier: CC0-1.0
//! Construction invariants and explicit permission for shortened projection.
use super::*;

#[test]
fn area_centroid_is_independent_of_collinear_subdivision_and_origin() {
    for offset in [0., 1e8] {
        let polygon = [
            [0., 0.],
            [1., 0.],
            [2., 0.],
            [3., 0.],
            [4., 0.],
            [4., 2.],
            [0., 2.],
        ];
        for shift in 0..polygon.len() {
            let points: Vec<_> = (0..polygon.len())
                .map(|i| polygon[(i + shift) % polygon.len()].map(|x| x + offset))
                .collect();
            assert_eq!(area_center(&points), Some([offset + 2., offset + 1.]));
        }
    }
    assert_eq!(area_center(&[[0., 0.], [1., 0.], [2., 0.]]), None);
    let concave = [[0., 0.], [3., 0.], [3., 1.], [1., 1.], [1., 3.], [0., 3.]];
    assert_eq!(area_center(&concave), Some([1.1, 1.1]));
}

#[test]
fn fan_rings_preserve_rim_and_disk_counts() {
    let ring: Vec<Point64> = (0..32)
        .map(|i| {
            let t = i as f64 * std::f64::consts::TAU / 32.;
            [t.cos(), t.sin(), 0.]
        })
        .collect();
    for mixed in [false, true] {
        let (points, faces, core) = build(&ring, [0., 0., 1.], mixed, &|| Ok(()), None).unwrap();
        assert_eq!(&points[..ring.len()], &ring);
        assert!(points.len() > ring.len());
        assert_eq!(core.is_empty(), !mixed);
        assert_eq!(
            faces.iter().filter(|f| f.len() == 3).count(),
            if mixed { 0 } else { 32 }
        );
        if !mixed {
            assert_eq!(
                points.len() as isize
                    - faces.iter().map(|f| f.len()).sum::<usize>() as isize / 2
                    - 16
                    + faces.len() as isize,
                1
            );
        }
    }
}

#[test]
fn projection_shortening_requires_permission_and_keeps_border() {
    let base = [
        [0., 0., 0.],
        [1., 0., 0.],
        [1., 1., 0.],
        [0., 1., 0.],
        [0.5, 0.5, 0.],
    ];
    let faces = vec![vec![0, 1, 4], vec![1, 2, 4], vec![2, 3, 4], vec![3, 0, 4]];
    let mut target = base;
    target[4] = [2., 0.5, 0.];
    assert!(
        blend(&base, &target, 4, &faces, [0., 0., 1.], false, &|| Ok(()))
            .unwrap()
            .is_none()
    );
    let (points, _, fraction) = blend(&base, &target, 4, &faces, [0., 0., 1.], true, &|| Ok(()))
        .unwrap()
        .unwrap();
    assert!(fraction > 0. && fraction < 1.);
    assert_eq!(&points[..4], &base[..4]);
}

#[test]
fn absent_visibility_center_and_expired_budget_refuse() {
    let u = [
        [0., 0., 0.],
        [3., 0., 0.],
        [3., 3., 0.],
        [2., 3., 0.],
        [2., 1., 0.],
        [1., 1., 0.],
        [1., 3., 0.],
        [0., 3., 0.],
    ];
    assert!(matches!(
        build(&u, [0., 0., 1.], false, &|| Ok(()), None),
        Err(Error::Solve(..))
    ));
    assert!(matches!(
        build(&u, [0., 0., 1.], false, &|| Err(Error::Timeout), None),
        Err(Error::Timeout)
    ));
}
