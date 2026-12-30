// SPDX-License-Identifier: CC0-1.0
use _analysis::row_mesh::Ground;
use _analysis::surface_field::*;
use _analysis::{Point, budget::Budget, errors::Error};
fn budget() -> Budget {
    Budget::start(None)
}

fn ground(points: Vec<Point>, polygons: &[Vec<usize>]) -> std::sync::Arc<Ground> {
    Ground::new(points, polygons, &[], &budget()).unwrap()
}

struct Sheet {
    points: Vec<Point>,
    polygons: Vec<Vec<usize>>,
    lower: Vec<usize>,
    upper: Vec<usize>,
    left: Vec<SideStation>,
    right: Vec<SideStation>,
}

fn station(vertex: usize, height: f64) -> SideStation {
    SideStation {
        vertex,
        height: Some(height),
    }
}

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
    let rail = |j: usize| (0..=w).map(|i| id(i, j)).collect();
    let side = |i: usize| {
        (0..=h)
            .map(|j| station(id(i, j), j as f64 / h as f64))
            .collect()
    };
    Sheet {
        points,
        polygons,
        lower: rail(0),
        upper: rail(h),
        left: side(0),
        right: side(w),
    }
}

fn open(w: usize, h: usize, shape: impl Fn(f64, f64) -> [f64; 3]) -> SurfaceField {
    let sheet = sheet(w, h, shape);
    SurfaceField::open(
        ground(sheet.points, &sheet.polygons),
        &sheet.lower,
        &sheet.upper,
        [&sheet.left, &sheet.right],
        &budget(),
    )
    .unwrap()
}

/// A flat face may be cut into triangles whose corners lie on one side of it. They have no area
/// and leave the rows beside them as they are.
#[test]
fn triangles_without_area_do_not_stop_rows() {
    let corner = |k: usize| (std::f64::consts::TAU * k as f64 / 6.).sin_cos();
    let points: Vec<Point> = (0..24)
        .map(|i| {
            let ((y0, x0), (y1, x1)) = (corner(i / 4), corner(i / 4 + 1));
            let t = (i % 4) as f64 / 4.;
            [x0 + (x1 - x0) * t, y0 + (y1 - y0) * t, 0.].map(|x| x as f32)
        })
        .collect();
    // Every triangle at the first corner; three on each side beside it lie along the side.
    let fan: Vec<_> = (1..23).map(|i| vec![0, i, i + 1]).collect();
    for polygons in [vec![(0..24).collect()], fan] {
        let side = |at: fn(usize) -> usize| -> Vec<_> {
            (0..=8).map(|j| station(at(j), j as f64 / 8.)).collect()
        };
        let field = SurfaceField::open(
            ground(points.clone(), &polygons),
            &[0, 1, 2, 3, 4],
            &[16, 15, 14, 13, 12],
            [&side(|j| (24 - j) % 24), &side(|j| 4 + j)],
            &budget(),
        )
        .unwrap();
        for j in 1..8 {
            for i in 1..4 {
                let (along, height) = (f64::from(i) / 4., f64::from(j) / 8.);
                field.place(along, height, false, &budget()).unwrap();
            }
        }
    }
}

#[test]
fn flat_sheet_places_stations_at_their_coordinates() {
    let field = open(8, 6, |x, y| [x, y, 0.]);
    assert!(!field.folded);
    for (u, v) in [(0.5, 0.5), (0.125, 0.75), (0.9, 0.1), (0.3, 1. / 3.)] {
        let p = field.place(u, v, false, &budget()).unwrap();
        assert!((f64::from(p[0]) - 8. * u).abs() < 1e-4, "{p:?}");
        assert!((f64::from(p[1]) - 6. * v).abs() < 1e-4, "{p:?}");
        assert_eq!(p[2], 0.);
    }
    // Rail stations are the rim's own points.
    assert_eq!(
        field.place(0.25, 0., false, &budget()).unwrap(),
        [2., 0., 0.]
    );
    assert_eq!(
        field.place(0.75, 1., false, &budget()).unwrap(),
        [6., 6., 0.]
    );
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
            let p = field
                .place(column as f64 / 12., v, false, &budget())
                .unwrap();
            let radius = f64::from(p[0]).hypot(f64::from(p[2]));
            // Chords of the twelve flat source strips lie just inside the radius.
            assert!((1.98..=2.0001).contains(&radius), "{radius}");
            assert!((f64::from(p[1]) - 4. * v).abs() < 5e-3, "{p:?}");
            let angle = f64::from(p[2]).atan2(f64::from(p[0]));
            assert!(angle > previous, "{angle} after {previous}");
            previous = angle;
        }
    }
}

/// A closed band: its points and faces, and the vertices of its two borders.
struct Tube {
    points: Vec<Point>,
    polygons: Vec<Vec<usize>>,
    lower: Vec<usize>,
    upper: Vec<usize>,
}

/// A band of `n` unit quads around a cylinder, `h` rows tall.
fn tube(n: usize, h: usize) -> Tube {
    let id = |i: usize, j: usize| j * n + i % n;
    let points = (0..=h)
        .flat_map(|j| (0..n).map(move |i| (i, j)))
        .map(|(i, j)| {
            let (s, c) = (i as f64 / n as f64 * std::f64::consts::TAU).sin_cos();
            [3. * c, 3. * s, j as f64].map(|x| x as f32)
        })
        .collect();
    let polygons = (0..h)
        .flat_map(|j| (0..n).map(move |i| (i, j)))
        .map(|(i, j)| vec![id(i, j), id(i + 1, j), id(i + 1, j + 1), id(i, j + 1)])
        .collect();
    let [lower, upper] = [0, h].map(|j| (0..n).map(|i| id(i, j)).collect());
    Tube {
        points,
        polygons,
        lower,
        upper,
    }
}

#[test]
fn closed_band_places_stations_around_each_row() {
    let Tube {
        points,
        polygons,
        lower,
        upper,
    } = tube(16, 3);
    let field = SurfaceField::closed(ground(points, &polygons), &lower, &upper, &budget()).unwrap();
    for spaced in [false, true] {
        for row in 1..3 {
            for column in 0..16 {
                let (u, v) = (column as f64 / 16., row as f64 / 3.);
                let p = field.place(u, v, spaced, &budget()).unwrap();
                let angle = (u * std::f64::consts::TAU).sin_cos();
                assert!(
                    (f64::from(p[0]) - 3. * angle.1).abs() < 2e-2
                        && (f64::from(p[1]) - 3. * angle.0).abs() < 2e-2
                        // Smoothing draws the interior rows inward, which shifts the levels slightly.
                        && (f64::from(p[2]) - 3. * v).abs() < 2e-2,
                    "spaced={spaced} u={u} v={v} {p:?}"
                );
            }
        }
    }
}

/// Fields that share a prepared surface also share its seam. Each must match one solved alone,
/// however far its second border is turned.
#[test]
fn fields_on_one_surface_match_fields_solved_alone() {
    let Tube {
        points,
        polygons,
        lower,
        upper,
    } = tube(16, 3);
    let shared = ground(points.clone(), &polygons);
    for turned in [0, 3, 13] {
        let upper: Vec<_> = (0..16).map(|i| upper[(i + turned) % 16]).collect();
        let [a, b] = [shared.clone(), ground(points.clone(), &polygons)]
            .map(|ground| SurfaceField::closed(ground, &lower, &upper, &budget()).unwrap());
        for (u, v) in [(0., 0.5), (0.3, 0.25), (0.95, 0.8)] {
            for spaced in [false, true] {
                let [p, q] = [&a, &b].map(|field| field.place(u, v, spaced, &budget()).unwrap());
                let moved = (0..3).map(|k| (p[k] - q[k]).powi(2)).sum::<f32>().sqrt();
                assert!(moved < 1e-3, "turned={turned} u={u} v={v} {p:?} {q:?}");
            }
        }
    }
}

#[test]
fn row_through_a_hole_is_refused() {
    let mut sheet = sheet(6, 6, |x, y| [x, y, 0.]);
    sheet.polygons.remove(3 * 6 + 2);
    let field = SurfaceField::open(
        ground(sheet.points, &sheet.polygons),
        &sheet.lower,
        &sheet.upper,
        [&sheet.left, &sheet.right],
        &budget(),
    )
    .unwrap();
    assert!(matches!(
        field.place(0.5, 0.55, false, &budget()),
        Err(Error::Solve { .. })
    ));
}

/// Rows stay on a concave face, off the notch its corners could bridge.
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
        let mesh = &ground(points, &[(0..8).collect()]).mesh;
        let mut area = 0.;
        for ids in &mesh.triangles {
            let [a, b, c] = ids.map(|i| mesh.points[i]);
            area += ((b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])).abs() / 2.;
            let x = (a[0] + b[0] + c[0]).abs() / 3.;
            let y = (a[1] + b[1] + c[1]) / 3.;
            assert!(y < 1. || !(1. ..2.).contains(&x), "{x} {y}");
        }
        assert_eq!(area, 7.);
    }
}

/// Cutting the same bent sheet up differently hardly moves its stations.
#[test]
fn stations_do_not_follow_the_cut_of_the_surface() {
    let bent = |x: f64, y: f64| [x, y, 0.4 * (x - 4.).abs()];
    let plain = sheet(8, 6, bent);
    let mut points = plain.points.clone();
    let mut fans = Vec::new();
    for face in &plain.polygons {
        let center = std::array::from_fn(|k| {
            0.75 * plain.points[face[0]][k] + 0.25 * plain.points[face[2]][k]
        });
        for i in 0..4 {
            fans.push(vec![face[i], face[(i + 1) % 4], points.len()]);
        }
        points.push(center);
    }
    let field = |points, polygons: &[Vec<usize>]| {
        SurfaceField::open(
            ground(points, polygons),
            &plain.lower,
            &plain.upper,
            [&plain.left, &plain.right],
            &budget(),
        )
        .unwrap()
    };
    let fields = [
        field(plain.points.clone(), &plain.polygons),
        field(points, &fans),
    ];
    for (u, v) in [(0.5, 0.5), (0.125, 0.75), (0.9, 0.1), (0.3, 1. / 3.)] {
        let [p, q] = fields
            .each_ref()
            .map(|field| field.place(u, v, false, &budget()).unwrap());
        let moved = (0..3).map(|k| (p[k] - q[k]).powi(2)).sum::<f32>().sqrt();
        assert!(moved < 0.02, "{p:?} {q:?}");
    }
}
