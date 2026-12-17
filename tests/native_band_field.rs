// SPDX-License-Identifier: CC0-1.0
use super::*;

/// An annulus of `n` segments and three rows between radii 1 and 4, raised in a step.
fn annulus(n: usize) -> (MeshInput, Vec<usize>, Vec<usize>) {
    let id = |i: usize, j: usize| j * n + i % n;
    let points: Vec<Point> = (0..4)
        .flat_map(|j| (0..n).map(move |i| (i, j)))
        .map(|(i, j)| {
            let (s, c) = (i as f64 / n as f64 * std::f64::consts::TAU).sin_cos();
            let r = (j + 1) as f64;
            let c = if c.abs() < 1e-12 { 0. } else { c };
            let s = if s.abs() < 1e-12 { 0. } else { s };
            [r * c, r * s, [0., 0.7, 0.5, 0.][j]].map(|x| x as f32)
        })
        .collect();
    let faces: Vec<_> = (0..3)
        .flat_map(|j| (0..n).map(move |i| (i, j)))
        .map(|(i, j)| vec![id(i, j), id(i + 1, j), id(i + 1, j + 1), id(i, j + 1)])
        .collect();
    let mesh = crate::splice::from_patch(points, faces).unwrap();
    // The half rings on the positive X side, from -Y to +Y.
    let half = |j: usize| -> Vec<usize> { (0..=n / 2).map(|k| id(k + 3 * n / 4, j)).collect() };
    (mesh, half(0), half(3))
}

#[test]
fn half_band_rows_mirror_across_the_second_plane() {
    let n = 16;
    let (mesh, lower, upper) = annulus(n);
    let rim: Vec<_> = (0..mesh.positions.len() / 3).collect();
    let budget = Budget::start(None);
    let faces: Vec<_> = (0..3 * n).collect();
    let field = prepare(&mesh, &faces, &lower, &upper, &rim, Some(0), false, &budget).unwrap();
    for row in 1..3 {
        let v = row as f64 / 3.;
        for k in 0..=8 {
            let u = k as f64 / 8.;
            let p = field.place(u, v, &budget).unwrap();
            let q = field.place(1. - u, v, &budget).unwrap();
            assert!(
                (p[0] - q[0]).abs() < 1e-5
                    && (p[1] + q[1]).abs() < 1e-5
                    && (p[2] - q[2]).abs() < 1e-5,
                "u={u} v={v} {p:?} {q:?}"
            );
            let radius = f64::from(p[0]).hypot(f64::from(p[1]));
            assert!(
                (radius - (1. + 3. * v)).abs() < 0.15,
                "u={u} v={v} radius={radius}"
            );
        }
    }
}
