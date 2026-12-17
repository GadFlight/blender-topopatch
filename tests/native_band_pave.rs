// SPDX-License-Identifier: CC0-1.0
use super::*;

#[test]
fn paving_grid_keys_are_relative_to_the_surface() {
    let cell = 0.0001;
    let near = cell_key([0., 0.00025, 0.00035], [0.; 3], cell);
    let far = cell_key([1_000_000., 0.00025, 0.00035], [1_000_000., 0., 0.], cell);
    assert_eq!(near, [0, 2, 3]);
    assert_eq!(far, near);
    let distant = cell_key([f32::MAX, f32::MIN, 0.], [0.; 3], cell);
    assert_eq!(distant, [i32::MAX - 4, i32::MIN + 4, 0]);
}

/// A tube of radius 2 with `n` quads around and `h` rows, as mesh, tree and borders.
fn tube(n: usize, h: usize) -> (MeshInput, TriangleDistance, Vec<Point>, Vec<(usize, usize)>) {
    let id = |i: usize, j: usize| j * n + i % n;
    let points: Vec<Point> = (0..=h)
        .flat_map(|j| (0..n).map(move |i| (i, j)))
        .map(|(i, j)| {
            let (s, c) = (i as f64 / n as f64 * std::f64::consts::TAU).sin_cos();
            [2. * c, 2. * s, 0.5 * j as f64].map(|x| x as f32)
        })
        .collect();
    let faces: Vec<_> = (0..h)
        .flat_map(|j| (0..n).map(move |i| (i, j)))
        .map(|(i, j)| vec![id(i, j), id(i + 1, j), id(i + 1, j + 1), id(i, j + 1)])
        .collect();
    let count = faces.len();
    let mesh = crate::splice::from_patch(points.clone(), faces).unwrap();
    let budget = Budget::start(None);
    let tree = TriangleDistance::from_mesh(&mesh, (0..count).collect(), &budget).unwrap();
    let boundary: Vec<_> = (0..n)
        .map(|i| points[id(i, 0)])
        .chain((0..n).map(|i| points[id(i, h)]))
        .collect();
    let winding = (0..n)
        .map(|i| (i, (i + 1) % n))
        .chain((0..n).map(|i| (n + (i + 1) % n, n + i)))
        .collect();
    (mesh, tree, boundary, winding)
}

/// A tube wraps all the way around, so no plane shows it without overlap.
#[test]
fn tube_is_paved_with_quads_on_its_surface() {
    let (n, h) = (16, 8);
    let (mesh, tree, boundary, winding) = tube(n, h);
    let budget = Budget::start(None);
    let faces: Vec<_> = (0..n * h).collect();
    let target = (n * h) as f64;
    let surface = Surface::new(&mesh, &faces, target, &budget).unwrap();
    let layout = (0..32)
        .find_map(|phase| {
            pave(
                &boundary,
                &[n, n],
                target,
                phase,
                &surface,
                &[],
                &tree,
                &winding,
                &budget,
                |_| {},
            )
            .unwrap()
        })
        .expect("no phase paved the tube");
    let (rim, points, cells) = layout.input.as_ref();
    assert_eq!(*rim, 2 * n);
    assert_eq!(&points[..*rim], &boundary[..]);
    assert!(cells.iter().all(|f| f.len() == 4));
    assert!(
        (cells.len() as f64) > 0.5 * target && (cells.len() as f64) < 2. * target,
        "{} faces for a target of {target}",
        cells.len()
    );
    for p in points {
        let radius = f64::from(p[0]).hypot(f64::from(p[1]));
        assert!((1.95..=2.0001).contains(&radius), "{radius}");
        assert!((-1e-4..=0.5 * h as f64 + 1e-4).contains(&f64::from(p[2])));
    }
    let mut uses = HashMap::new();
    for face in cells {
        for (&a, &b) in face.iter().zip(face.iter().cycle().skip(1)) {
            *uses.entry((a, b)).or_insert(0) += 1;
        }
    }
    // Each directed edge is used once, and only the border edges lack a reversed partner.
    assert!(uses.values().all(|&count| count == 1));
    let open: BTreeSet<_> = uses
        .keys()
        .filter(|&&(a, b)| !uses.contains_key(&(b, a)))
        .copied()
        .collect();
    assert_eq!(open, winding.iter().copied().collect());
}
