// SPDX-License-Identifier: CC0-1.0
use super::*;

#[test]
fn dense_fans_keep_sparse_exterior_ids_and_neighbor_order() {
    let faces = vec![
        vec![999, -1, -5, -2],
        vec![999, -2, -6, -3],
        vec![999, -3, -7, -4],
        vec![999, -4, -8, -1],
    ];
    let adjacency = AdjacencySeed::new(&faces, &|| Ok(()))
        .unwrap()
        .with_candidate(1, &[], &|| Ok(()))
        .unwrap();
    assert!(adjacency.regular(0).is_none());
    assert_eq!(adjacency.regular(999).unwrap().neighbors, [-4, -3, -2, -1]);
    assert!(adjacency.regular(-5).is_none());
    for corners in [
        [(1, 2), (2, 3), (3, 4), (4, 1)],
        [(1, 1), (2, 2), (3, 3), (4, 4)],
    ] {
        let fan = Fan {
            corners,
            count: 4,
            nonquad: false,
        };
        assert_eq!(fan.regular().unwrap().neighbors, [1, 2, 3, 4]);
    }
    assert!(
        Fan {
            corners: [(1, 2); 4],
            count: 4,
            nonquad: false
        }
        .regular()
        .is_none()
    );
    assert!(
        Fan {
            corners: [(1, 2), (2, 3), (3, 4), (4, 5)],
            count: 4,
            nonquad: false
        }
        .regular()
        .is_none()
    );
}

fn grid(width: usize) -> (Geometry, OutsideInput) {
    let n = width as i64;
    let mut points = Vec::new();
    let mut outside = BTreeMap::new();
    let mut indices = BTreeMap::new();
    for y in -1..=n + 1 {
        for x in -1..=n + 1 {
            let p = [x as f64, y as f64, 0.];
            let key = if (0..=n).contains(&x) && (0..=n).contains(&y) {
                points.push(p);
                points.len() as i64 - 1
            } else {
                let key = -(outside.len() as i64) - 1;
                outside.insert(key, p);
                key
            };
            indices.insert((x, y), key);
        }
    }
    let mut faces = Vec::new();
    let mut exterior = Vec::new();
    for y in -1..=n {
        for x in -1..=n {
            let face = vec![
                indices[&(x, y)],
                indices[&(x + 1, y)],
                indices[&(x + 1, y + 1)],
                indices[&(x, y + 1)],
            ];
            if (0..n).contains(&x) && (0..n).contains(&y) {
                faces.push(face.into_iter().map(|v| v as usize).collect());
            } else {
                exterior.push(face);
            }
        }
    }
    let mut ports = Vec::new();
    for v in 0..=n {
        for (a, b) in [
            ((v, 0), (v, -1)),
            ((v, n), (v, n + 1)),
            ((0, v), (-1, v)),
            ((n, v), (n + 1, v)),
        ] {
            ports.push((indices[&a], indices[&b]));
        }
    }
    ((points, faces), (outside, exterior, ports))
}

#[test]
fn cached_exterior_preserves_flows_for_distinct_candidates() {
    for width in [2, 4, 12] {
        let (mut geometry, input) = grid(width);
        let context = OutsideContext::new(input.clone());
        let regular = context.rank(&geometry, &|| Ok(())).unwrap();
        assert_eq!(
            (regular.0.considered, regular.0.exits, regular.0.poles),
            (4 * (width + 1), 4 * (width + 1), 0)
        );
        assert_eq!(regular.0.path_cost, 0.);
        for (i, p) in geometry.0.iter_mut().enumerate() {
            p[2] = (i as f64).sin() * 0.1;
        }
        let cached = context.rank(&geometry, &|| Ok(())).unwrap();
        let ordinary =
            rank_prepared(&geometry, &input.0, &input.1, &input.2, None, &|| Ok(())).unwrap();
        assert_eq!(cached, ordinary);
        assert!(cached.0.path_cost > 0.);
        geometry.1.pop();
        assert_eq!(context.rank(&geometry, &|| Ok(())).unwrap().0.poles, 4);
        assert_eq!(
            context.rank(&geometry, &|| Ok(())).unwrap(),
            rank_prepared(&geometry, &input.0, &input.1, &input.2, None, &|| Ok(())).unwrap()
        );
    }
}

#[test]
fn cache_keeps_candidate_validation_and_does_not_cache_timeouts() {
    let (geometry, input) = grid(4);
    let context = OutsideContext::new(input.clone());
    assert_eq!(
        context.rank(&geometry, &|| Err(Error::Timeout)),
        Err(Error::Timeout)
    );
    assert!(context.prepared.get().is_none());
    let expected = context.rank(&geometry, &|| Ok(())).unwrap();
    let seed = context.prepared.get().unwrap() as *const _;
    assert_eq!(context.rank(&geometry, &|| Ok(())).unwrap(), expected);
    assert_eq!(context.prepared.get().unwrap() as *const _, seed);
    let mut invalid = geometry.clone();
    invalid.0.pop();
    assert!(context.rank(&invalid, &|| Ok(())).is_err());
    invalid = geometry.clone();
    invalid.0[0][0] = f64::NAN;
    assert!(context.rank(&invalid, &|| Ok(())).is_err());
    let mut bad = input;
    bad.1.push(vec![-999, 0, 1]);
    assert!(
        OutsideContext::new(bad)
            .rank(&geometry, &|| Ok(()))
            .is_err()
    );
    assert_eq!(
        context.rank(&geometry, &|| Err(Error::Timeout)),
        Err(Error::Timeout)
    );
}
#[test]
fn severe_shear_outweighs_clean_exits() {
    let rank = |angle: f64, exits, poles, path| {
        let (y, x) = angle.to_radians().sin_cos();
        let shape = crate::fill_score::cells(
            &[[0., 0., 0.], [1., 0., 0.], [1. + x, y, 0.], [x, y, 0.]],
            &[vec![0, 1, 2, 3]],
            &|| Ok(()),
        )
        .unwrap();
        crate::fill_score::cost(path, 4, exits, poles, shape.cost)
    };
    let stopped = rank(90., 0, 1, 1.25);
    assert!(rank(30., 4, 0, 0.) > stopped);
    assert!(rank(60., 4, 0, 0.) < stopped);
    assert!(rank(60., 3, 1, 1.15) > stopped);
}
