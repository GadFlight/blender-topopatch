// SPDX-License-Identifier: CC0-1.0
use _analysis::errors::Error;
use _analysis::flow::*;
use FlowVertex::{Inside, Outside};
use std::collections::BTreeMap;

#[test]
fn dense_fans_keep_sparse_exterior_numbers_and_neighbor_order() {
    let around = |a, b, c| vec![Outside(999), Outside(a), Outside(b), Outside(c)];
    let faces = vec![
        around(1, 5, 2),
        around(2, 6, 3),
        around(3, 7, 4),
        around(4, 8, 1),
    ];
    let adjacency = AdjacencySeed::new(&faces, &|| Ok(()))
        .unwrap()
        .with_candidate(1, &[], &|| Ok(()))
        .unwrap();
    assert!(adjacency.regular(Inside(0)).is_none());
    assert_eq!(
        adjacency.regular(Outside(999)).unwrap().neighbors,
        [1, 2, 3, 4].map(Outside)
    );
    assert!(adjacency.regular(Outside(5)).is_none());
    let fan = |corners: [(u32, u32); 4]| {
        Fan {
            corners: corners.map(|(a, b)| Some((Inside(a), Inside(b)))),
            count: 4,
            nonquad: false,
        }
        .regular()
    };
    for corners in [
        [(1, 2), (2, 3), (3, 4), (4, 1)],
        [(1, 1), (2, 2), (3, 3), (4, 4)],
        [(1, 1), (1, 2), (3, 3), (3, 4)],
    ] {
        assert_eq!(fan(corners).unwrap().neighbors, [1, 2, 3, 4].map(Inside));
    }
    assert!(fan([(1, 2); 4]).is_none());
    assert!(fan([(1, 2), (2, 3), (3, 4), (4, 5)]).is_none());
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
                FlowVertex::inside(points.len() - 1)
            } else {
                let number = outside.len() as u32;
                outside.insert(number, p);
                Outside(number)
            };
            indices.insert((x, y), key);
        }
    }
    let mut faces = Vec::new();
    let mut exterior = Vec::new();
    for y in -1..=n {
        for x in -1..=n {
            let face = [(x, y), (x + 1, y), (x + 1, y + 1), (x, y + 1)].map(|at| indices[&at]);
            if (0..n).contains(&x) && (0..n).contains(&y) {
                let row = |v| match v {
                    Inside(row) => row as usize,
                    Outside(_) => panic!("A fill face uses an outside vertex"),
                };
                faces.push(face.map(row).to_vec());
            } else {
                exterior.push(face.to_vec());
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
            ports.push(_analysis::flow::Port {
                vertex: indices[&a],
                neighbor: indices[&b],
            });
        }
    }
    (
        Geometry { points, faces },
        OutsideInput {
            outside,
            faces: exterior,
            ports,
            returns: Vec::new(),
        },
    )
}

#[test]
fn cached_exterior_preserves_flows_for_distinct_candidates() {
    for width in [2, 4, 12] {
        let (mut geometry, input) = grid(width);
        let context = OutsideContext::new(input.clone());
        let regular = context.rank(&geometry, &|| Ok(())).unwrap();
        assert_eq!(
            (regular.considered, regular.exits, regular.poles),
            (4 * (width + 1), 4 * (width + 1), 0)
        );
        assert_eq!(regular.path_cost, 0.);
        for (i, p) in geometry.points.iter_mut().enumerate() {
            p[2] = (i as f64).sin() * 0.1;
        }
        let cached = context.rank(&geometry, &|| Ok(())).unwrap();
        let ordinary = evaluate(&geometry, &input, &|| Ok(())).unwrap();
        assert_eq!(cached, ordinary);
        assert!(cached.path_cost > 0.);
        geometry.faces.pop();
        assert_eq!(context.rank(&geometry, &|| Ok(())).unwrap().poles, 4);
        assert_eq!(
            context.rank(&geometry, &|| Ok(())).unwrap(),
            evaluate(&geometry, &input, &|| Ok(())).unwrap()
        );
    }
}

/// A fill with triangles, such as a central fan, is ranked like any other.
#[test]
fn triangles_are_ranked() {
    let (geometry, input) = grid(2);
    let context = OutsideContext::new(input);
    let mut layout = _analysis::adaptive::Input {
        boundary: 0,
        points: geometry
            .points
            .iter()
            .map(|p| p.map(|x| x as f32))
            .collect(),
        faces: geometry.faces.clone(),
    };
    let quads = context
        .rank_layout(&layout.clone().into(), &|| Ok(()))
        .unwrap();
    assert_eq!(quads, context.rank(&geometry, &|| Ok(())).unwrap());
    let [a, b, c, d] = layout.faces.remove(0)[..] else {
        panic!("a grid has quads")
    };
    layout.faces.extend([vec![a, b, c], vec![a, c, d]]);
    let split = context
        .rank_layout(&layout.clone().into(), &|| Ok(()))
        .unwrap();
    assert_eq!((quads.cells.triangles, split.cells.triangles), (0, 2));
    assert!(split.exits < quads.exits && split.cost(0) > quads.cost(0));
}

/// Turning at the rim counts the same as turning inside, on the way in and on the way out.
#[test]
fn bends_at_the_outer_border_cost() {
    let cost = |angle: f64| {
        let (geometry, mut input) = grid(8);
        let slide = angle.to_radians().tan();
        for p in input.outside.values_mut() {
            // Rows arrive at `angle` from above and below; the fill itself stays square.
            if p[1] < 0. {
                p[0] -= slide;
            } else if p[1] > 8. {
                p[0] += slide;
            }
        }
        evaluate(&geometry, &input, &|| Ok(())).unwrap().path_cost
    };
    assert_eq!(cost(0.), 0.);
    assert!(cost(30.) > 0. && cost(60.) > 2. * cost(30.));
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
    invalid.points.pop();
    assert!(context.rank(&invalid, &|| Ok(())).is_err());
    invalid = geometry.clone();
    invalid.points[0][0] = f64::NAN;
    assert!(context.rank(&invalid, &|| Ok(())).is_err());
    let mut bad = input;
    bad.faces.push(vec![Outside(999), Inside(0), Inside(1)]);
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
        let shape = _analysis::fill_score::cells(
            &[[0., 0., 0.], [1., 0., 0.], [1. + x, y, 0.], [x, y, 0.]],
            &[vec![0, 1, 2, 3]],
            &|| Ok(()),
        )
        .unwrap();
        _analysis::fill_score::cost(
            path,
            _analysis::fill_score::Routing {
                considered: 4,
                exits,
                helical: 0,
                poles,
            },
            shape.cost,
        )
    };
    let stopped = rank(90., 0, 1, 1.25);
    assert!(rank(30., 4, 0, 0.) > stopped);
    assert!(rank(60., 4, 0, 0.) < stopped);
    assert!(rank(60., 3, 1, 1.15) > stopped);
}

/// Only rows that come back beside themselves in the same direction are a screw thread.
#[test]
fn returning_rows_wind_unless_they_close_cross_or_turn_back() {
    let width = 4;
    let (geometry, input) = grid(width);
    // `grid` lists, for each row and column in turn, its bottom, top, left and right port.
    let [bottom, top, left, right] = [0, 1, 2, 3].map(|side| move |v: usize| 4 * v + side);
    let helical = |pairs: Vec<[usize; 2]>| {
        let mut returns = vec![None; input.ports.len()];
        for [a, b] in pairs {
            returns[a] = Some(b);
            returns[b] = Some(a);
        }
        let ring: Vec<usize> = (0..=width)
            .chain((1..=width).map(|y| y * (width + 1) + width))
            .chain((0..width).rev().map(|x| width * (width + 1) + x))
            .chain((1..width).rev().map(|y| y * (width + 1)))
            .collect();
        // The order around the border is what tells the cases apart, so number it first.
        let rest = (0..geometry.points.len()).filter(|v| !ring.contains(v));
        let order: Vec<usize> = ring.iter().copied().chain(rest).collect();
        let place = |v: usize| order.iter().position(|&o| o == v).unwrap();
        let moved = |v: FlowVertex| match v {
            Inside(row) => FlowVertex::inside(place(row as usize)),
            outside => outside,
        };
        let candidate = Geometry {
            points: order.iter().map(|&v| geometry.points[v]).collect(),
            faces: geometry
                .faces
                .iter()
                .map(|f| f.iter().map(|&v| place(v)).collect())
                .collect(),
        };
        let outside = OutsideInput {
            outside: input.outside.clone(),
            faces: input
                .faces
                .iter()
                .map(|f| f.iter().map(|&v| moved(v)).collect())
                .collect(),
            ports: input
                .ports
                .iter()
                .map(|p| Port {
                    vertex: moved(p.vertex),
                    neighbor: p.neighbor,
                })
                .collect(),
            returns,
        };
        evaluate(&candidate, &outside, &|| Ok(())).unwrap().helical
    };
    assert_eq!(helical(vec![]), 0);
    let rows = |shift: usize| (0..=width - shift).map(move |y| [right(y), left(y + shift)]);
    assert_eq!(helical(rows(0).collect()), 0);
    assert_eq!(helical(rows(1).collect()), 2 * width);
    // Every row starts or ends at a corner of the patch, so none can close.
    assert_eq!(helical(rows(width - 1).collect()), 0);
    // A loop over two sides of a box crosses itself, and one over a tip comes back reversed.
    assert_eq!(helical(vec![[right(1), bottom(2)], [top(2), left(1)]]), 0);
    assert_eq!(helical(vec![[right(1), right(3)], [left(1), left(3)]]), 0);
}
