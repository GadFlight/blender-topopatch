// SPDX-License-Identifier: CC0-1.0
use _analysis::band_field::*;
use _analysis::{Point, budget::Budget, mesh_input::MeshInput};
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
    let mesh = _analysis::splice::from_patch(points, faces).unwrap();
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
    let field = Domain::new(&mesh, &faces, Some(0), &budget)
        .unwrap()
        .field(&lower, &upper, &rim, &budget)
        .unwrap();
    for row in 1..3 {
        let v = row as f64 / 3.;
        for k in 0..=8 {
            let u = k as f64 / 8.;
            let p = field.place(u, v, false, &budget).unwrap();
            let q = field.place(1. - u, v, false, &budget).unwrap();
            // The band pairs its vertices exactly; the field only comes near.
            assert!(
                (p[0] - q[0]).abs() < 2e-3
                    && (p[1] + q[1]).abs() < 2e-3
                    && (p[2] - q[2]).abs() < 2e-3,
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

/// A flat annulus of `n` segments between radii 1 and 4 with its outer ring of quads split
/// into triangles, whose extra edges flatten the solved field there. `turn` maps a ring's
/// row and an even angle to the angle of its vertex.
fn split_annulus(n: usize, turn: impl Fn(usize, f64) -> f64) -> MeshInput {
    let id = |i: usize, j: usize| j * n + i % n;
    let points: Vec<Point> = (0..4)
        .flat_map(|j| (0..n).map(move |i| (i, j)))
        .map(|(i, j)| {
            let (s, c) = turn(j, i as f64 / n as f64 * std::f64::consts::TAU).sin_cos();
            let flat = |x: f64| if x.abs() < 1e-12 { 0. } else { x };
            let r = (j + 1) as f64;
            [(r * flat(c)) as f32, (r * flat(s)) as f32, 0.]
        })
        .collect();
    let mut faces: Vec<Vec<usize>> = Vec::new();
    for j in 0..3 {
        for i in 0..n {
            let [a, b, c, d] = [id(i, j), id(i + 1, j), id(i + 1, j + 1), id(i, j + 1)];
            if j < 2 {
                faces.push(vec![a, b, c, d]);
            } else {
                faces.extend([vec![a, b, c], vec![a, c, d]]);
            }
        }
    }
    _analysis::splice::from_patch(points, faces).unwrap()
}

/// Rows are an even distance apart on the surface, wherever the field rises fastest.
#[test]
fn rows_are_evenly_spaced_on_the_surface() {
    let n = 32;
    let mesh = split_annulus(n, |_, angle| angle);
    let rim: Vec<_> = (0..4 * n).collect();
    let faces: Vec<_> = (0..4 * n).collect();
    let (lower, upper): (Vec<_>, Vec<_>) = ((0..n).collect(), (3 * n..4 * n).collect());
    let budget = Budget::start(None);
    let field = Domain::new(&mesh, &faces, None, &budget)
        .unwrap()
        .field(&lower, &upper, &rim, &budget)
        .unwrap();
    for row in 1..10 {
        let v = row as f64 / 10.;
        let mean = (0..n)
            .map(|k| {
                let p = field.place(k as f64 / n as f64, v, false, &budget).unwrap();
                f64::from(p[0]).hypot(f64::from(p[1]))
            })
            .sum::<f64>()
            / n as f64;
        assert!((mean - (1. + 3. * v)).abs() < 0.06, "v={v} radius={mean}");
    }
}

/// Spaced by arc length, a mirrored half band places its columns by the borders' own arc lengths,
/// so uneven border edges keep their proportions across the band.
#[test]
fn opened_half_band_keeps_uneven_border_columns() {
    let n = 32;
    let uneven = |angle: f64| angle - 0.35 * (2. * angle).sin();
    let mesh = split_annulus(n, |j, angle| if j % 3 == 0 { uneven(angle) } else { angle });
    let rim: Vec<_> = (0..4 * n).collect();
    let faces: Vec<_> = (0..4 * n).collect();
    let half =
        |j: usize| -> Vec<usize> { (0..=n / 2).map(|k| j * n + (k + 3 * n / 4) % n).collect() };
    let budget = Budget::start(None);
    let domain = Domain::new(&mesh, &faces, Some(0), &budget).unwrap();
    let field = domain.field(&half(0), &half(3), &rim, &budget).unwrap();
    let error = |spaced: bool| {
        (1..n / 2)
            .map(|k| {
                let p = field
                    .place(k as f64 / (n / 2) as f64, 0.5, spaced, &budget)
                    .unwrap();
                let wanted = uneven((k as f64 - n as f64 / 4.) / n as f64 * std::f64::consts::TAU);
                (f64::from(p[1]).atan2(f64::from(p[0])) - wanted).abs()
            })
            .fold(0., f64::max)
    };
    let (opened, solved) = (error(true), error(false));
    assert!(opened < 0.05 && solved > 2. * opened, "{opened} {solved}");
}
