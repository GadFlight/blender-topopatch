// SPDX-License-Identifier: CC0-1.0
use _analysis::physical_relax::*;
use _analysis::{budget::Budget, errors::Error, work_queue::Expanded};

/// `raw` smoothed on its own surface, with the `fixed` points held besides its rim.
fn run(
    raw: &Expanded,
    fixed: &[usize],
    budget: &Budget,
) -> Result<Result<Vec<[f32; 3]>, Refusal>, Error> {
    let input = raw.input.as_ref();
    PlainLayout::new(
        input.boundary,
        input.points.clone(),
        input.faces.clone(),
        None,
        budget,
    )?
    .smooth(&[], None, fixed, budget)
}

/// No time limit, once averaging and once minimizing stretch.
fn methods() -> [Budget; 2] {
    [false, true].map(|least_stretch| {
        let mut budget = Budget::start(None);
        budget.least_stretch = least_stretch;
        budget
    })
}

#[test]
fn physical_smoothing_keeps_surface_and_fixed_points() {
    let points = vec![
        [0., 0., 0.],
        [0.5, 0., 0.],
        [1., 0., 0.],
        [1., 0.5, 0.],
        [1., 1., 0.],
        [0.5, 1., 0.],
        [0., 1., 0.],
        [0., 0.5, 0.],
        [0.7, 0.3, 0.],
    ];
    let faces = vec![
        vec![0, 1, 8, 7],
        vec![1, 2, 3, 8],
        vec![8, 3, 4, 5],
        vec![7, 8, 5, 6],
    ];
    let raw = Expanded::mapped(8, points.clone(), faces.clone());
    for budget in methods() {
        let result = run(&raw, &[], &budget).unwrap().unwrap();
        assert_eq!(&result[..8], &points[..8]);
        assert!((result[8][0] - 0.5).abs() < 1e-5);
        assert!((result[8][1] - 0.5).abs() < 1e-5);
        assert_eq!(result[8][2], 0.);
        let pinned = run(&raw, &[8], &budget).unwrap().unwrap();
        assert_eq!(pinned, points);
    }
    let mut collapsed = points.clone();
    collapsed[1] = collapsed[0];
    let invalid = Expanded::mapped(8, collapsed, faces);
    assert!(matches!(
        run(&invalid, &[], &Budget::start(None)),
        Ok(Err(Refusal::InvalidFace(0)))
    ));
    for least_stretch in [false, true] {
        let mut expired = Budget::start(Some(0.));
        expired.least_stretch = least_stretch;
        assert!(matches!(run(&raw, &[], &expired), Err(Error::Timeout)));
    }
}

/// The sharpest join of a quad fill: the least cosine between the triangles beside an edge.
fn sharpest_join(points: &[[f32; 3]], faces: &[Vec<usize>]) -> f64 {
    let mut sides = std::collections::HashMap::new();
    let mut sharpest = 1_f64;
    for face in faces {
        let corners = [0, 1, 2, 3].map(|i| points[face[i]]);
        for triangle in _analysis::face_checks::quad_triangles(&corners) {
            let [a, b, c] = triangle.map(|i| corners[i].map(f64::from));
            let u: [f64; 3] = std::array::from_fn(|k| b[k] - a[k]);
            let v: [f64; 3] = std::array::from_fn(|k| c[k] - a[k]);
            let normal: [f64; 3] = std::array::from_fn(|k| {
                u[(k + 1) % 3] * v[(k + 2) % 3] - u[(k + 2) % 3] * v[(k + 1) % 3]
            });
            for i in 0..3 {
                let edge = (face[triangle[i]], face[triangle[(i + 1) % 3]]);
                let Some(other): Option<[f64; 3]> = sides.remove(&(edge.1, edge.0)) else {
                    sides.insert(edge, normal);
                    continue;
                };
                let dot = |a: &[f64; 3], b: &[f64; 3]| (0..3).map(|k| a[k] * b[k]).sum::<f64>();
                let lengths = (dot(&normal, &normal) * dot(&other, &other)).sqrt();
                sharpest = sharpest.min(dot(&normal, &other) / lengths);
            }
        }
    }
    sharpest
}

/// Smoothing may not fold a fill: a join turns past a right angle only as far as it did.
#[test]
fn smoothing_never_adds_a_fold() {
    const N: usize = 7;
    let mut moved = [0; 2];
    for seed in 0..200_u32 {
        let noise = |i: usize, k: usize| {
            let x = (f64::from(seed) * 12.9898 + i as f64 * 78.233 + k as f64 * 37.719).sin()
                * 43758.5453;
            (x - x.floor()) as f32 - 0.5
        };
        let rim = |i: usize, j: usize| i == 0 || j == 0 || i == N - 1 || j == N - 1;
        let mut cells: Vec<_> = (0..N).flat_map(|i| (0..N).map(move |j| (i, j))).collect();
        cells.sort_by_key(|&(i, j)| !rim(i, j));
        let boundary = cells.iter().filter(|&&(i, j)| rim(i, j)).count();
        // Follow the rim in order, as a fill numbers it.
        let around = |&(i, j): &(usize, usize)| {
            let (x, y) = (i as f64 - 3., j as f64 - 3.);
            y.atan2(x)
        };
        cells[..boundary].sort_by(|a, b| around(a).total_cmp(&around(b)));
        let points: Vec<_> = cells
            .iter()
            .enumerate()
            .map(|(v, &(i, j))| {
                let free = if rim(i, j) { 0. } else { 0.7 };
                let x = i as f32 - 3. + free * noise(v, 0);
                let y = j as f32 - 3. + free * noise(v, 1);
                [x, y, 2.5 * (1. - x.abs()).max(0.) + free * noise(v, 2)]
            })
            .collect();
        let row = |i: usize, j: usize| cells.iter().position(|&c| c == (i, j)).unwrap();
        let faces: Vec<_> = (0..N - 1)
            .flat_map(|i| (0..N - 1).map(move |j| (i, j)))
            .map(|(i, j)| vec![row(i, j), row(i + 1, j), row(i + 1, j + 1), row(i, j + 1)])
            .collect();
        let raw = Expanded::mapped(boundary, points, faces);
        for (budget, moved) in methods().iter().zip(&mut moved) {
            let Ok(fitted) = run(&raw, &[], budget).unwrap() else {
                continue;
            };
            *moved += usize::from(fitted != raw.input.points);
            let before = sharpest_join(&raw.input.points, &raw.input.faces);
            let after = sharpest_join(&fitted, &raw.input.faces);
            assert!(
                after >= before.min(0.) - 1e-6,
                "seed {seed}: {before} to {after}"
            );
        }
    }
    assert!(moved.iter().all(|&count| count > 20), "{moved:?}");
}

/// Rings of `n` squares around an oval, shrinking toward a fan about a pole, the last point.
fn crowded_rings(n: usize, rings: usize) -> Expanded {
    let squeeze = 1. - std::f64::consts::TAU / n as f64;
    let mut points: Vec<[f32; 3]> = (0..=rings)
        .flat_map(|ring| {
            (0..n).map(move |i| {
                let turn = std::f64::consts::TAU * i as f64 / n as f64;
                let radius = squeeze.powi(ring as i32);
                [
                    (1.6 * radius * turn.cos()) as f32,
                    (radius * turn.sin()) as f32,
                    0.,
                ]
            })
        })
        .collect();
    let pole = points.len();
    points.push([0.; 3]);
    let mut faces: Vec<_> = (0..rings)
        .flat_map(|ring| {
            (0..n).map(move |i| {
                let (a, b) = (ring * n + i, ring * n + (i + 1) % n);
                vec![a, b, b + n, a + n]
            })
        })
        .collect();
    faces.extend((0..n).map(|i| vec![rings * n + i, rings * n + (i + 1) % n, pole]));
    Expanded::mapped(n, points, faces)
}

/// Rings crowded against a rim spread out over the fan they left inside, although no corner at
/// the pole can open and the rings start square.
#[test]
fn smoothing_spreads_crowded_rings() {
    const N: usize = 60;
    const RINGS: usize = 6;
    const POLE: usize = N * (RINGS + 1);
    let raw = crowded_rings(N, RINGS);
    for budget in methods() {
        let fitted = run(&raw, &[], &budget).unwrap().unwrap();
        for i in 0..N {
            let at = |ring: usize| {
                let p = fitted[if ring > RINGS { POLE } else { ring * N + i }];
                f64::from(p[0]).hypot(f64::from(p[1]))
            };
            let steps: Vec<_> = (0..=RINGS).map(|ring| at(ring) - at(ring + 1)).collect();
            let least = steps.iter().copied().fold(f64::INFINITY, f64::min);
            let most = steps.iter().copied().fold(0., f64::max);
            assert!(most < 2. * least, "spoke {i}: {steps:?}");
        }
    }
}

/// Whole rings slide past several faces in one step, which may not leave them where they were.
#[test]
fn least_stretch_moves_many_rings_at_once() {
    const N: usize = 140;
    const RINGS: usize = 49;
    let raw = crowded_rings(N, RINGS);
    let [_, budget] = methods();
    let fitted = run(&raw, &[], &budget).unwrap().unwrap();
    let fan = |points: &[[f32; 3]]| f64::from(points[N * RINGS][0]);
    let (before, after) = (fan(&raw.input.points), fan(&fitted));
    assert!(after < before / 4., "{before} to {after}");
}
