// SPDX-License-Identifier: CC0-1.0
use super::*;

fn budget() -> Budget {
    Budget::start(None)
}

type Sheet = (
    Vec<Point>,
    Vec<Vec<usize>>,
    [Vec<usize>; 2],
    [Vec<(usize, f64)>; 2],
);

/// A `w` by `h` sheet of unit quads, bent by `shape`, with its rim rails and sides.
fn sheet(w: usize, h: usize, shape: impl Fn(f64, f64) -> [f64; 3]) -> Sheet {
    let id = |i: usize, j: usize| j * (w + 1) + i;
    let points = (0..=h)
        .flat_map(|j| (0..=w).map(move |i| (i, j)))
        .map(|(i, j)| shape(i as f64, j as f64).map(|x| x as f32))
        .collect();
    let polygons = (0..h)
        .flat_map(|j| (0..w).map(move |i| (i, j)))
        .map(|(i, j)| vec![id(i, j), id(i + 1, j), id(i + 1, j + 1), id(i, j + 1)])
        .collect();
    let rails = [0, h].map(|j| (0..=w).map(|i| id(i, j)).collect());
    let sides = [0, w].map(|i| (0..=h).map(|j| (id(i, j), j as f64 / h as f64)).collect());
    (points, polygons, rails, sides)
}

fn open(w: usize, h: usize, shape: impl Fn(f64, f64) -> [f64; 3]) -> SurfaceField {
    let (points, polygons, [lower, upper], [left, right]) = sheet(w, h, shape);
    SurfaceField::open(
        points,
        &polygons,
        &lower,
        &upper,
        [&left, &right],
        &[],
        true,
        &budget(),
    )
    .unwrap()
}

#[test]
fn flat_sheet_places_stations_at_their_coordinates() {
    let field = open(8, 6, |x, y| [x, y, 0.]);
    assert!(!field.spaced);
    for (u, v) in [(0.5, 0.5), (0.125, 0.75), (0.9, 0.1), (0.3, 1. / 3.)] {
        let p = field.place(u, v, &budget()).unwrap();
        assert!((f64::from(p[0]) - 8. * u).abs() < 1e-4, "{p:?}");
        assert!((f64::from(p[1]) - 6. * v).abs() < 1e-4, "{p:?}");
        assert_eq!(p[2], 0.);
    }
    // Rail stations are the rim's own points.
    assert_eq!(field.place(0.25, 0., &budget()).unwrap(), [2., 0., 0.]);
    assert_eq!(field.place(0.75, 1., &budget()).unwrap(), [6., 6., 0.]);
}

/// A sheet folded back over itself has no single-valued projection onto any plane.
/// Rows still follow it from one side to the other, and every station is on it.
#[test]
fn hairpin_sheet_keeps_stations_on_the_surface_in_order() {
    let turn = |x: f64| {
        let angle = (x / 12.) * std::f64::consts::PI;
        [2. * angle.cos(), 2. * angle.sin()]
    };
    let field = open(12, 4, |x, y| {
        let [a, b] = turn(x);
        [a, y, b]
    });
    for row in 1..4 {
        let v = row as f64 / 4.;
        let mut previous = 0.;
        for column in 1..12 {
            let p = field.place(column as f64 / 12., v, &budget()).unwrap();
            let radius = f64::from(p[0]).hypot(f64::from(p[2]));
            // Chords of the twelve flat source strips lie just inside the radius.
            assert!((1.98..=2.0001).contains(&radius), "{radius}");
            assert!((f64::from(p[1]) - 4. * v).abs() < 1e-3, "{p:?}");
            let angle = f64::from(p[2]).atan2(f64::from(p[0]));
            assert!(angle > previous, "{angle} after {previous}");
            previous = angle;
        }
    }
}

/// A band of `n` unit quads around a cylinder, `h` rows tall.
fn tube(n: usize, h: usize, cut: bool) -> SurfaceField {
    let id = |i: usize, j: usize| j * n + i % n;
    let points = (0..=h)
        .flat_map(|j| (0..n).map(move |i| (i, j)))
        .map(|(i, j)| {
            let (s, c) = (i as f64 / n as f64 * std::f64::consts::TAU).sin_cos();
            [3. * c, 3. * s, j as f64].map(|x| x as f32)
        })
        .collect();
    let polygons: Vec<_> = (0..h)
        .flat_map(|j| (0..n).map(move |i| (i, j)))
        .map(|(i, j)| vec![id(i, j), id(i + 1, j), id(i + 1, j + 1), id(i, j + 1)])
        .collect();
    let [lower, upper] = [0, h].map(|j| (0..n).map(|i| id(i, j)).collect::<Vec<_>>());
    SurfaceField::closed(points, &polygons, &lower, &upper, cut, &budget()).unwrap()
}

#[test]
fn closed_band_places_stations_around_each_row() {
    for cut in [false, true] {
        let field = tube(16, 3, cut);
        for row in 1..3 {
            for column in 0..16 {
                let (u, v) = (column as f64 / 16., row as f64 / 3.);
                let p = field.place(u, v, &budget()).unwrap();
                let angle = (u * std::f64::consts::TAU).sin_cos();
                assert!(
                    (f64::from(p[0]) - 3. * angle.1).abs() < 2e-2
                        && (f64::from(p[1]) - 3. * angle.0).abs() < 2e-2
                        // Smoothing draws the interior rows inward, which shifts the levels slightly.
                        && (f64::from(p[2]) - 3. * v).abs() < 2e-2,
                    "cut={cut} u={u} v={v} {p:?}"
                );
            }
        }
    }
}

#[test]
fn row_through_a_hole_is_refused() {
    let (points, mut polygons, [lower, upper], [left, right]) = sheet(6, 6, |x, y| [x, y, 0.]);
    polygons.remove(3 * 6 + 2);
    let field = SurfaceField::open(
        points,
        &polygons,
        &lower,
        &upper,
        [&left, &right],
        &[],
        true,
        &budget(),
    )
    .unwrap();
    assert!(matches!(
        field.place(0.5, 0.55, &budget()),
        Err(Error::Solve(..))
    ));
}

#[test]
fn concave_ngon_has_no_field_across_the_notch() {
    for sign in [1., -1.] {
        let points = [
            [0., 0.],
            [3., 0.],
            [3., 3.],
            [2., 3.],
            [2., 1.],
            [1., 1.],
            [1., 3.],
            [0., 3.],
        ]
        .map(|[x, y]| [x * sign, y, 0.])
        .to_vec();
        let field = SurfaceField::open(
            points,
            &[(0..8).collect()],
            &[0, 1],
            &[7, 6, 5, 4, 3, 2],
            [&[(0, 0.), (7, 1.)], &[(1, 0.), (2, 1.)]],
            &[],
            true,
            &budget(),
        )
        .unwrap();
        assert_eq!(field.triangles.len(), 6);
        let mut area = 0.;
        for ids in &field.triangles {
            let [a, b, c] = ids.map(|i| field.points[i]);
            area += ((b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])).abs() / 2.;
        }
        assert_eq!(area, 7.);
    }
}
