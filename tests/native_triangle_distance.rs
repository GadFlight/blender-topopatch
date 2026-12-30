// SPDX-License-Identifier: CC0-1.0
use _analysis::surface_projector::*;
use _analysis::vector::{mathutils_dot as dot, sub};
use _analysis::{Point, budget::Budget};
use rayon::prelude::*;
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
fn exhaustive(tree: &TriangleDistance, point: Point, rounded: bool) -> Nearest {
    let mut best = f64::INFINITY;
    let mut result = Nearest {
        point: [0.; 3],
        triangle: [0; 3],
        distance: best,
    };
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
                f64::from(_analysis::vector::dot(offset, offset))
            } else {
                dot(offset, offset)
            };
            if distance < best {
                best = distance;
                result = Nearest {
                    point: hit,
                    triangle,
                    distance: if rounded {
                        f64::from((best as f32).sqrt())
                    } else {
                        best.sqrt()
                    },
                };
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
        assert_eq!(tree.nearest(query, &budget).unwrap().point, expected);
    }
}

#[test]
fn nearest_normal_follows_the_nearest_feature() {
    let budget = Budget::start(None);
    // A 90° crease along the x axis: one flank faces +z, the other +y.
    let tree = TriangleDistance::new(
        vec![
            [[0., 0., 0.], [0., -4., 0.], [4., 0., 0.]],
            [[0., 0., 0.], [4., 0., 0.], [0., 0., -4.]],
        ],
        &budget,
    )
    .unwrap();
    let half = std::f32::consts::FRAC_1_SQRT_2;
    let close = |a: Point, b: Point| (0..3).all(|k| (a[k] - b[k]).abs() < 1e-5);
    for (query, expected) in [
        // Inside a flank: that face's normal.
        ([1., -1., 2.], [0., 0., 1.]),
        // Beside the crease, outside both flanks, and on the edge itself.
        ([1., 1., 1.], [0., half, half]),
        ([1., 0., 0.], [0., half, half]),
    ] {
        let normal = tree.nearest_normal(query, &budget).unwrap();
        assert!(close(normal, expected), "{query:?} {normal:?}");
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
        let found = tree.nearest_tied([0.5, 0., 0.], &budget).unwrap();
        assert_eq!(found.nearest.point, [0.5, 1., 0.]);
        assert_eq!(found.nearest.distance, 1.);
        assert_eq!(found.tied.len(), 2);
        // A point over the shared diagonal is as near both halves.
        let tree = TriangleDistance::new(order(quad), &budget).unwrap();
        let found = tree.nearest_tied([1., 1., 1.], &budget).unwrap();
        assert_eq!(found.nearest.point, [1., 1., 0.]);
        assert_eq!(found.tied.len(), 2);
    }
}

#[test]
fn the_smoothing_guide_keeps_published_diagonals_and_folded_faces() {
    let budget = Budget::start(None);
    let warped = vec![[0., 0., 0.], [1., 0., 0.3], [1., 1., 0.], [0., 1., 0.3]];
    let folded = [[3., 0., 0.], [4., 1., 0.], [4., 0., 0.], [3., 1., 0.]];
    let points: Vec<Point> = warped.into_iter().chain(folded).collect();
    let mesh = _analysis::vector::PolygonMesh {
        points,
        faces: vec![vec![0, 1, 2, 3], vec![4, 5, 6, 7]],
    };
    let guide = _analysis::physical_relax::guide(&mesh, &budget).unwrap();
    // Diagonal 0-2 passes through the middle of the warped quad; 1-3 passes 0.3 above it.
    for point in [[0.5, 0.5, 0.], [3.75, 0.5, 0.]] {
        assert!(guide.distance(point, &budget).unwrap() < 1e-6, "{point:?}");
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
            result.iter().map(|r| r.distance).sum::<f64>()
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
    let mesh = _analysis::splice::from_patch(points, faces).unwrap();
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

/// Under a tent the worst gap lies along the ridge, inside the flat triangle, where corners
/// and centroids never sample it.
#[test]
fn farthest_finds_the_worst_gap_inside_a_triangle() {
    let budget = Budget::start(None);
    let (low, peak) = ([0., 0., 0.], [0.5, 0., 0.5]);
    let tent = TriangleDistance::new(
        vec![
            [low, peak, [0.5, 1., 0.5]],
            [low, [0.5, 1., 0.5], [0., 1., 0.]],
            [peak, [1., 0., 0.], [1., 1., 0.]],
            [peak, [1., 1., 0.], [0.5, 1., 0.5]],
        ],
        &budget,
    )
    .unwrap();
    let flat = [[0., 0., 0.], [1., 0., 0.], [0., 1., 0.]];
    let sampled = [flat[0], flat[1], flat[2], [1. / 3., 1. / 3., 0.]]
        .into_iter()
        .map(|p| tent.gap(p, &budget).unwrap())
        .fold(0_f64, f64::max);
    let exact = 0.5 / 2_f64.sqrt();
    assert!(
        (sampled - 1. / (3. * 2_f64.sqrt())).abs() < 1e-6,
        "{sampled}"
    );
    let farthest = tent.farthest(&[flat], &budget).unwrap();
    assert!(
        farthest <= exact + 1e-6 && farthest >= exact * (1. - 1.5e-2),
        "{farthest}"
    );
    // A triangle lying on the surface has no gap to find.
    assert_eq!(
        tent.farthest(&[[low, peak, [0.5, 1., 0.5]]], &budget)
            .unwrap(),
        0.
    );
}

/// The former corner-and-centroid estimate, kept here only to time against `farthest`.
fn sampled(fill: &[[Point; 3]], source: &[[Point; 3]], budget: &Budget) -> f64 {
    let to_fill = TriangleDistance::new(fill.to_vec(), budget).unwrap();
    let to_source = TriangleDistance::new(source.to_vec(), budget).unwrap();
    let corners = |triangles: &[[Point; 3]]| -> Vec<Point> {
        triangles
            .iter()
            .flat_map(|t| [t[0], t[1], t[2], _analysis::vector::mean(t.iter().copied())])
            .collect()
    };
    let worst = |points: Vec<Point>, tree: &TriangleDistance| {
        points
            .par_iter()
            .map(|&p| tree.gap(p, budget).unwrap())
            .reduce(|| 0., f64::max)
    };
    worst(corners(source), &to_fill).max(worst(corners(fill), &to_source))
}

#[test]
#[ignore = "opt-in production-profile worst-gap timing"]
fn worst_gap_cost() {
    let budget = Budget::start(None);
    let source = curved_grid(48);
    for size in [6, 12, 24, 48] {
        let fill = curved_grid(size);
        let runs = 20;
        let start = Instant::now();
        let mut old = 0.;
        for _ in 0..runs {
            old = black_box(sampled(&fill, &source, &budget));
        }
        let before = start.elapsed().as_secs_f64() / f64::from(runs);
        let start = Instant::now();
        let mut new = 0.;
        for _ in 0..runs {
            let to_fill = TriangleDistance::new(fill.clone(), &budget).unwrap();
            let to_source = TriangleDistance::new(source.clone(), &budget).unwrap();
            new = black_box(
                to_fill
                    .farthest(&source, &budget)
                    .unwrap()
                    .max(to_source.farthest(&fill, &budget).unwrap()),
            );
        }
        let after = start.elapsed().as_secs_f64() / f64::from(runs);
        let triangles = source.len() + fill.len();
        println!(
            "fill {:5} tris, source {} tris: sampled {old:.5} in {:.3} ms, bounded {new:.5} in {:.3} ms ({:.2}x, {:.2} us per triangle)",
            fill.len(),
            source.len(),
            before * 1e3,
            after * 1e3,
            after / before,
            after * 1e6 / triangles as f64
        );
    }
}

#[test]
fn the_worst_gap_matches_measuring_every_point() {
    let tree = TriangleDistance::new(curved_grid(12), &Budget::start(None)).unwrap();
    let budget = Budget::start(None);
    let points: Vec<Point> = (0..400)
        .map(|i| {
            let t = i as f32;
            [
                (t * 0.37).sin() * 0.7 + 0.5,
                (t * 0.91).cos() * 0.7 + 0.5,
                (t * 1.7).sin() * 0.3,
            ]
        })
        .collect();
    let gaps: Vec<_> = points
        .iter()
        .map(|&p| tree.gap(p, &budget).unwrap())
        .collect();
    let worst = gaps.iter().copied().fold(0., f64::max);
    assert_eq!(tree.worst_gap(&points, 0., &budget).unwrap(), worst);
    assert_eq!(
        tree.worst_gap(&points, 2. * worst, &budget).unwrap(),
        2. * worst
    );
    for (&p, gap) in points.iter().zip(gaps) {
        let found = tree.beyond(p, 0.5 * worst, &budget).unwrap().distance;
        assert!(if gap > 0.5 * worst {
            found == gap
        } else {
            found <= 0.5 * worst
        });
    }
}
