// SPDX-License-Identifier: CC0-1.0
use super::*;
use std::{hint::black_box, time::Instant};

fn curved_grid(size: usize) -> Vec<[Point; 3]> {
    let point = |x: usize, y: usize| {
        let x = x as f32 / size as f32;
        let y = y as f32 / size as f32;
        [x, y, 0.15 * (6. * x).sin() * (6. * y).cos()]
    };
    (0..size)
        .flat_map(|y| {
            (0..size).flat_map(move |x| {
                let [a, b, c, d] = [
                    point(x, y),
                    point(x + 1, y),
                    point(x + 1, y + 1),
                    point(x, y + 1),
                ];
                [[a, b, c], [a, c, d]]
            })
        })
        .collect()
}

// Exhaustive oracle retains the established right-first leaf tie priority without BVH pruning.
fn exhaustive(tree: &TriangleDistance, point: Point, rounded: bool) -> (Point, [usize; 3], f64) {
    let mut best = f64::INFINITY;
    let mut result = ([0.; 3], [0; 3], best);
    for node in tree
        .tree
        .nodes
        .iter()
        .rev()
        .filter(|node| node.children.is_none())
    {
        for &triangle in &tree.tree.triangles[node.range.clone()] {
            let hit = closest_triangle(point, triangle.map(|v| tree.source.point(v)));
            let offset = sub(hit, point);
            let distance = if rounded {
                f64::from(crate::vector::dot(offset, offset))
            } else {
                dot(offset, offset)
            };
            if distance < best {
                best = distance;
                result = (
                    hit,
                    triangle,
                    if rounded {
                        f64::from((best as f32).sqrt())
                    } else {
                        best.sqrt()
                    },
                );
            }
        }
    }
    result
}

#[test]
fn nearest_returns_face_interiors_and_edge_interiors() {
    let budget = Budget::start(None);
    let tree =
        TriangleDistance::new(vec![[[0., 0., 0.], [8., 0., 0.], [0., 8., 0.]]], &budget).unwrap();
    for (query, expected) in [
        ([2., 3., 5.], [2., 3., 0.]),
        ([3., -2., 1.], [3., 0., 0.]),
        ([-2., -3., 1.], [0., 0., 0.]),
    ] {
        assert_eq!(tree.nearest(query, &budget).unwrap().0, expected);
    }
}

#[test]
fn nearest_queries_match_exhaustive_faces_and_distance_ties() {
    let budget = Budget::start(None);
    let mut sources = vec![curved_grid(12)];
    // Coincident triangles force equal-distance ties across leaves and within a leaf.
    sources.push(vec![[[0., 0., 0.], [1., 0., 0.], [0., 1., 0.]]; 32]);
    // Symmetric disconnected surfaces can have different bounds but equal nearest distances.
    sources.push(
        (0..32)
            .map(|i| {
                let x = if i % 2 == 0 { -1. } else { 1. };
                [[x, -1., -1.], [x, 1., -1.], [x, 0., 1.]]
            })
            .collect(),
    );
    for source in sources {
        let tree = TriangleDistance::new(source, &budget).unwrap();
        for rounded in [false, true] {
            for i in 0..90 {
                let point = [(i % 10) as f32 / 7. - 0.2, (i / 10) as f32 / 6. - 0.2, 0.13];
                assert_eq!(
                    tree.closest(point, &budget, rounded).unwrap(),
                    exhaustive(&tree, point, rounded)
                );
            }
            for point in [[0.; 3], [1e20; 3]] {
                assert_eq!(
                    tree.closest(point, &budget, rounded).unwrap(),
                    exhaustive(&tree, point, rounded)
                );
            }
        }
    }
}

#[test]
fn nearest_breaks_exact_ties_by_coordinates_not_tree_order() {
    let budget = Budget::start(None);
    // Two walls equally far from the axis between them, and a flat quad split on a diagonal.
    let walls = [
        [[0., 1., -1.], [4., 1., -1.], [0., 1., 1.]],
        [[0., -1., -1.], [4., -1., -1.], [0., -1., 1.]],
    ];
    let quad = [
        [[0., 0., 0.], [2., 0., 0.], [2., 2., 0.]],
        [[0., 0., 0.], [2., 2., 0.], [0., 2., 0.]],
    ];
    for reversed in [false, true] {
        let order = |pair: [[Point; 3]; 2]| {
            let mut pair = pair.to_vec();
            if reversed {
                pair.reverse();
            }
            pair
        };
        let tree = TriangleDistance::new(order(walls), &budget).unwrap();
        let (hit, _, distance, tied) = tree.nearest_tied([0.5, 0., 0.], &budget).unwrap();
        assert_eq!((hit, distance, tied.len()), ([0.5, 1., 0.], 1., 2));
        // A point over the shared diagonal is as near both halves.
        let tree = TriangleDistance::new(order(quad), &budget).unwrap();
        let (hit, _, _, tied) = tree.nearest_tied([1., 1., 1.], &budget).unwrap();
        assert_eq!((hit, tied.len()), ([1., 1., 0.], 2));
    }
}

#[test]
#[ignore = "opt-in production-profile nearest-surface timing"]
fn curved_surface_queries() {
    let budget = Budget::start(None);
    let start = Instant::now();
    let tree = TriangleDistance::new(curved_grid(256), &budget).unwrap();
    let build = start.elapsed();
    let queries: Vec<_> = (0..256)
        .map(|i| {
            let x = (i % 16) as f32 / 15.;
            let y = (i / 16) as f32 / 15.;
            [x, y, 0.15 * (6. * x).sin() * (6. * y).cos() + 0.04]
        })
        .collect();
    for rounded in [false, true] {
        let start = Instant::now();
        let result: Vec<_> = queries
            .iter()
            .map(|&p| tree.closest(black_box(p), &budget, rounded).unwrap())
            .collect();
        eprintln!(
            "curved surface: triangles={} queries={} rounded={rounded} build={build:?} query={:?} checksum={:.15}",
            tree.tree.triangles.len(),
            queries.len(),
            start.elapsed(),
            result.iter().map(|r| r.2).sum::<f64>()
        );
        black_box(result);
    }
    // The resolved query adds the tie search to the rounded traversal.
    let start = Instant::now();
    let result: Vec<_> = queries
        .iter()
        .map(|&p| tree.nearest(black_box(p), &budget).unwrap())
        .collect();
    eprintln!(
        "curved surface: nearest with tie resolution query={:?}",
        start.elapsed()
    );
    black_box(result);
}

#[test]
#[ignore = "opt-in production-profile two-sided ray timing"]
fn curved_surface_rays() {
    let budget = Budget::start(None);
    let tree = TriangleDistance::new(curved_grid(256), &budget).unwrap();
    let mut stack = Vec::new();
    let start = Instant::now();
    let mut checksum = 0f64;
    for i in 0..65536 {
        let x = (i % 256) as f32 / 255.;
        let y = (i / 256) as f32 / 255.;
        let origin = [x, y, 0.15 * (6. * x).sin() * (6. * y).cos() + 0.01];
        if let Some(p) = tree
            .tree
            .hit(
                &tree.source,
                black_box(origin),
                [0., 0., 1.],
                1.,
                &budget,
                &mut stack,
            )
            .unwrap()
        {
            checksum += f64::from(p[2]);
        }
    }
    eprintln!(
        "curved surface rays: rays=65536 elapsed={:?} checksum={checksum:.9}",
        start.elapsed()
    );
}

#[test]
#[ignore = "opt-in production-profile local projector setup timing"]
fn local_projector_setup() {
    let triangles = curved_grid(256);
    let points: Vec<_> = triangles.into_iter().flatten().collect();
    let faces = (0..points.len() / 3)
        .map(|i| vec![3 * i, 3 * i + 1, 3 * i + 2])
        .collect();
    let boundary = points[..3].to_vec();
    let vertices = vec![0; points.len()];
    let hidden = vec![0; points.len() / 3];
    let mesh = crate::splice::from_patch(points, faces).unwrap();
    let start = Instant::now();
    for _ in 0..32 {
        let projector = SurfaceProjector::from_mesh(
            &mesh,
            vertices.clone(),
            hidden.clone(),
            (0..32).collect(),
            boundary.clone(),
            [0., 0., 1.],
            1.,
            false,
            None,
        )
        .unwrap();
        black_box(projector);
    }
    eprintln!(
        "local projector: vertices={} faces={} local_faces=32 setups=32 elapsed={:?}",
        vertices.len(),
        hidden.len(),
        start.elapsed()
    );
}
