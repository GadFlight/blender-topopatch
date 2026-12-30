// SPDX-License-Identifier: CC0-1.0
use _analysis::disk_input::*;
use _analysis::row_source::*;
use _analysis::surface_rows::*;
use _analysis::vector::PolygonMesh;
use _analysis::work_queue::SlottedLayout;
use _analysis::{
    Point,
    budget::Budget,
    errors::Error,
    region_context::{Problem, RegionContext},
    work_queue::Expanded,
};
use std::collections::BTreeSet;
/// Measures of equal fills that differ by float noise keep the generator order
/// (Sections and Inset offered one 16-quad mesh 9e-8 apart).
#[test]
fn offers_within_float_noise_keep_the_generator_order() {
    let offer = |cost| Offer {
        fill: SlottedLayout {
            layout: Expanded::mapped(
                3,
                vec![[0.; 3], [1., 0., 0.], [0., 1., 0.]],
                vec![vec![0, 1, 2]],
            ),
            slots: vec![0],
        },
        rank: OfferRank {
            fit: _analysis::fill_score::Fit::within(1.),
            outside_interval: 0.,
            cost,
        },
        near_count: true,
        open: true,
        shape: 0.,
    };
    let first = offer(8.755_883_525);
    assert!(!offer(8.755_883_605).beats(&first));
    assert!(!offer(8.8).beats(&first));
    assert!(offer(8.7).beats(&first));
}

#[test]
fn row_admission_rejects_a_whole_quad_facing_backwards() {
    let budget = Budget::start(None);
    let mut points = vec![
        [0., 0., 0.],
        [1., 0., 0.],
        [1., 1., 0.],
        [0., 1., 0.],
        [2., 0., 0.],
        [2., 1., 0.],
    ];
    let faces = vec![vec![0, 1, 2, 3], vec![2, 1, 4, 5]];
    let ids = [[0, 1, 2], [0, 2, 3], [2, 1, 4], [2, 4, 5]];
    let source = RowSource::indexed(
        ids.map(|row| row.map(|i| points[i])).to_vec(),
        ids.to_vec(),
        &budget,
    )
    .unwrap();
    let check = |points| {
        verified(
            6,
            points,
            faces.clone(),
            vec![],
            &[],
            &[],
            &[],
            source.area,
            &source,
            &budget,
        )
    };
    assert!(check(points.clone()).is_ok());
    assert!(source.unfolded(6, &points, &faces, &budget).unwrap());
    points[4] = [0.5, 0., 1e-7];
    points[5] = [0.5, 1., 1e-7];
    assert!(!source.unfolded(6, &points, &faces, &budget).unwrap());
    assert!(
        faces
            .iter()
            .all(|f| _analysis::face_checks::valid_indexed(&points, f))
    );
    assert!(matches!(
        check(points),
        Err(Error::Solve {
            message: "Seen against the flat source surface, triangles in this proposed fill have zero area or face opposite ways.",
            reasons: 0,
        })
    ));
}

#[test]
fn shallow_quad_is_built_on_the_surface_without_a_chart() {
    let mesh = _analysis::splice::from_patch(
        vec![[0., 0., 0.], [1., 0., 0.], [1., 1., 0.], [0., 1., 0.]],
        vec![vec![0, 1, 2, 3]],
    )
    .unwrap();
    let ctx = RegionContext::new(
        &mesh,
        _analysis::domains::FlagColumns::cleared(mesh.counts()),
        &Budget::start(None),
    )
    .unwrap();
    let disk = _analysis::disk_prepare::prepare_owned(
        &ctx,
        vec![0, 1, 2, 3],
        [0].into(),
        vec![],
        vec![],
        false,
        None,
        None,
        true,
        &[],
        Some(_analysis::disk_input::SlottedRows {
            slots: vec![],
            request: _analysis::disk_input::RowRequest {
                factor: None,
                spacing: 1,
            },
        }),
        false,
        None,
        false,
    )
    .ok()
    .expect("shallow disk preparation");
    let layout = disk.rows.as_ref().unwrap();
    // The rim itself, from whichever corner the winning generator starts.
    let [face] = layout.input.faces.as_slice() else {
        panic!("one face expected, got {:?}", layout.input.faces);
    };
    let start = face.iter().position(|&v| v == 0).unwrap();
    assert_eq!(
        (0..4).map(|i| face[(start + i) % 4]).collect::<Vec<_>>(),
        vec![0, 1, 2, 3]
    );
    assert!(disk.row_probe.is_some());
    let mut offer = Offer {
        fill: _analysis::work_queue::SlottedLayout {
            layout: disk.rows.unwrap(),
            slots: Vec::new(),
        },
        rank: OfferRank {
            fit: _analysis::fill_score::Fit::within(0.),
            outside_interval: 0.,
            cost: 0.,
        },
        near_count: true,
        open: true,
        shape: 0.,
    };
    offer.near_count = false;
    assert!(offer.opens_window(false));
    assert!(!offer.opens_window(true));
    offer.near_count = true;
    assert!(offer.opens_window(true));
    // A folded fill ranks after every unfolded one, so it never opens the window.
    offer.rank.fit.folded = true;
    assert!(!offer.opens_window(true));
    assert!(!offer.opens_window(false));
}

/// A join past a right angle on a gently bent source is a fold when both triangles
/// lie on the source; one that only turns with the source is not. A triangle far
/// from the source is a fit miss, not a fold. Fits still reject only joins that
/// double back.
#[test]
fn a_join_past_a_right_angle_folds_where_the_source_is_smooth() {
    let budget = Budget::start(None);
    let source_points = [
        [0., 0., 0.],
        [1., 0., 0.],
        [2., 0., 0.3],
        [0., 1., 0.],
        [1., 1., 0.],
        [2., 1., 0.3],
    ];
    let ids = [[0, 1, 4], [0, 4, 3], [1, 2, 5], [1, 5, 4]];
    let source = RowSource::indexed(
        ids.map(|row| row.map(|i| source_points[i])).to_vec(),
        ids.to_vec(),
        &budget,
    )
    .unwrap();
    let faces = vec![vec![0, 1, 4, 3], vec![1, 2, 5, 4]];
    let mut points = source_points.to_vec();
    assert!(source.unfolded(6, &points, &faces, &budget).unwrap());
    // The second quad pleats back over the first, just above the source.
    points[2] = [0.1, 0., 0.05];
    points[5] = [0.1, 1., 0.05];
    assert!(!source.unfolded(6, &points, &faces, &budget).unwrap());
    // Raised past vertical, a 103° turn over a 17° source bend, the second quad
    // lies too far from the source for its nearest normal to judge the join.
    points[2] = [0.8, 0., 0.9];
    points[5] = [0.8, 1., 0.9];
    assert!(source.unfolded(6, &points, &faces, &budget).unwrap());
    assert!(source.follows_bends(6, &points, &faces, &budget).unwrap());
}

#[test]
fn surface_row_splits_share_the_crossing_edge_midpoint() {
    let points = vec![
        [0., 0., 0.],
        [1., 0., 0.],
        [5., 0., 0.],
        [0., 1., 0.],
        [1., 1., 0.],
        [5., 1., 0.],
    ];
    let PolygonMesh {
        points: result,
        faces,
    } = insert_surface_rows(
        &points,
        &[vec![0, 1, 4, 3], vec![1, 2, 5, 4]],
        &[0, 0, 0, 1, 1, 1],
        &BTreeSet::from([0]),
        &Budget::start(None),
    )
    .unwrap();
    assert_eq!(result[..6], points);
    assert_eq!(result.len(), 9);
    assert_eq!(faces.len(), 4);
    assert!(
        faces
            .iter()
            .all(|f| f.len() == 4 && f.iter().any(|&i| result[i] == [1., 0.5, 0.]))
    );
}

#[test]
fn facing_refusal_preserves_crossing_reason_and_border_ids() {
    let border = [[0., 0., 0.], [2., 2., 0.], [0., 2., 0.], [1., 0., 0.]];
    let ids = [10, 20, 30, 40];
    let result = _analysis::circle_relax::accepted_normal(
        &border,
        [0., 0., 1.],
        &ids,
        &[],
        &Budget::start(None),
    );
    assert!(
        matches!(result, Err(Problem::Refused { message, vertices: Some(vertices), .. })
        if message.contains("cross or touch") && vertices == ids)
    );
}

// Source stations rotate along the limb in the twisted variants. Generated rows
// must close transversely and longitudinal edges must keep their angular station.
#[test]
fn transverse_rows_on_straight_and_bent_limbs() {
    const N: usize = 24;
    const LEVELS: usize = 24;
    for (bend, height_scale) in [(0., 1.), (1.4, 1.), (1.4, 0.12)] {
        for (twist, touching) in [(0., false), (std::f64::consts::TAU, false), (0., true)] {
            if touching && (bend != 0. || height_scale != 1.) {
                continue;
            }
            let mut points = Vec::new();
            let mut faces = Vec::new();
            let frame = |t: f64| {
                if bend == 0. {
                    ([0., 0., 4. * t], 0.)
                } else {
                    let a = bend * t;
                    ([4. / bend * (1. - a.cos()), 0., 4. / bend * a.sin()], a)
                }
            };
            for j in 0..=LEVELS {
                let t = j as f64 / LEVELS as f64;
                let (c, a) = frame(t);
                for i in 0..N {
                    let angle = std::f64::consts::TAU * i as f64 / N as f64 + twist * t;
                    points.push([
                        (c[0] + a.cos() * angle.cos()) as f32,
                        angle.sin() as f32,
                        (c[2] - a.sin() * angle.cos()) as f32,
                    ]);
                    if j > 0 {
                        let v = (j - 1) * N;
                        let k = (i + 1) % N;
                        faces.push(vec![v + i, v + k, v + N + k, v + N + i]);
                    }
                }
            }
            let (c, a) = frame(1.);
            let tip = points.len();
            points.push([(c[0] + a.sin()) as f32, 0., (c[2] + a.cos()) as f32]);
            for i in 0..N {
                faces.push(vec![LEVELS * N + i, LEVELS * N + (i + 1) % N, tip]);
            }
            for p in &mut points {
                p[2] *= height_scale;
            }
            if touching {
                points[(LEVELS - 1) * N] = points[2 * N];
            }
            let nf = faces.len();
            let mesh = _analysis::splice::from_patch(points, faces).unwrap();
            let budget = Budget::start(None);
            let ctx = RegionContext::new(
                &mesh,
                _analysis::domains::FlagColumns::cleared(mesh.counts()),
                &budget,
            )
            .unwrap();
            let disk = _analysis::disk_prepare::prepare_owned(
                &ctx,
                (0..N).collect(),
                (0..nf).collect(),
                vec![],
                vec![],
                false,
                None,
                None,
                true,
                &[],
                None,
                false,
                None,
                true,
            )
            .ok()
            .unwrap();
            let candidate =
                transverse::build(&disk, 0, &[], &[], Some(1.), 1, None, false, &budget).unwrap();
            if touching {
                assert!(candidate.is_none(), "touching source sheets were joined");
                continue;
            }
            let transverse::RowFill {
                fill: SlottedLayout { layout, .. },
                rows,
            } = candidate.expect("transverse limb fill");
            assert!(rows >= 12);
            if height_scale < 1. {
                let normal = build_rows(&disk, &[0], &[], &[], Some(1.), 1, false, &budget)
                    .unwrap()
                    .expect("shallow folded disk should reach physical rows")
                    .layout;
                // Its tip rows fold. The offer tries to repair them before ranking, and these rows
                // win either way: the unfolded alternatives miss the surface target. The
                // untwisted limb's fold may survive, leaving the rows as generated for finishing.
                let source = RowSource::shared(&disk, &budget).unwrap();
                let unfolded = |points: &[Point], faces: &[Vec<usize>]| {
                    source.unfolded(usize::MAX, points, faces, &budget).unwrap()
                };
                assert!(!unfolded(&layout.input.points, &layout.input.faces));
                let repaired = unfolded(&normal.input.points, &normal.input.faces);
                assert!(repaired || twist == 0.);
                assert!(repaired || normal.input.points == layout.input.points);
                // A repair may start a face at another corner to choose its diagonal.
                let cycles = |faces: &[Vec<usize>]| -> Vec<Vec<usize>> {
                    let from_lowest = |f: &Vec<usize>| {
                        let k = (0..f.len()).min_by_key(|&k| f[k]).unwrap();
                        [&f[k..], &f[..k]].concat()
                    };
                    faces.iter().map(from_lowest).collect()
                };
                assert!(
                    cycles(&normal.input.faces) == cycles(&layout.input.faces),
                    "finishing changed the rows' faces"
                );
                assert_eq!(normal.input.points[..N], layout.input.points[..N]);
            }
            let _analysis::adaptive::Input {
                boundary: _,
                points: pts,
                faces,
            } = &*layout.input;
            let phase = faces[0]
                .iter()
                .copied()
                .find(|&i| i < N && faces[0].contains(&((i + 1) % N)))
                .unwrap();
            if height_scale == 1. {
                assert_eq!(phase, 0);
            }
            for j in 0..rows {
                for i in 0..N {
                    let v = j * N;
                    let k = (i + 1) % N;
                    let expected = if j == 0 {
                        [(phase + i) % N, (phase + k) % N, N + k, N + i]
                    } else {
                        [v + i, v + k, v + N + k, v + N + i]
                    };
                    let face = &faces[v + i];
                    assert_eq!(face.len(), 4);
                    assert!(
                        (0..4).any(|start| (0..4).all(|j| face[(start + j) % 4] == expected[j])),
                        "bend={bend} twist={twist} height={height_scale} ring={j} station={i}: {face:?}"
                    );
                }
            }
            // y is perpendicular to the bending plane. The outer side stays
            // on its side of that plane for the full length of the limb.
            for j in 1..=rows / 2 {
                assert!(
                    pts[j * N + (N + N / 4 - phase) % N][1] > 0.65
                        && pts[j * N + (N + 3 * N / 4 - phase) % N][1] < -0.65
                );
            }
        }
    }
}

/// A 6 × 6 quad disk on a paraboloid: a 24-vertex rim around 25 interior vertices.
fn curved_disk() -> (RegionContext, DiskInput) {
    let side = 7;
    let points: Vec<Point> = (0..side * side)
        .map(|v| {
            let (x, y) = ((v % side) as f32 - 3., (v / side) as f32 - 3.);
            [x, y, 0.1 * (x * x + y * y)]
        })
        .collect();
    let faces: Vec<Vec<usize>> = (0..side - 1)
        .flat_map(|y| (0..side - 1).map(move |x| y * side + x))
        .map(|v| vec![v, v + 1, v + side + 1, v + side])
        .collect();
    let mesh = _analysis::splice::from_patch(points, faces).unwrap();
    let ctx = RegionContext::new(
        &mesh,
        _analysis::domains::FlagColumns::cleared(mesh.counts()),
        &Budget::start(None),
    )
    .unwrap();
    let last = side - 1;
    let ring: Vec<usize> = (0..last)
        .chain((0..last).map(|y| y * side + last))
        .chain((1..=last).rev().map(|x| last * side + x))
        .chain((1..=last).rev().map(|y| y * side))
        .collect();
    let disk = _analysis::disk_prepare::prepare_owned(
        &ctx,
        ring,
        (0..36).collect(),
        vec![],
        vec![],
        false,
        None,
        None,
        true,
        &[],
        None,
        false,
        None,
        true,
    )
    .ok()
    .expect("curved disk preparation");
    (ctx, disk)
}

/// The stepped core fits mirrored patches only; this disk mirrors in x (mask 1).
#[test]
fn a_missed_count_publishes_the_stepped_core_and_names_it() {
    let (_ctx, disk) = curved_disk();
    let n = disk.ring.len();
    assert_eq!(n, 24);
    let mut stepped = 0;
    // Every count the stepped core can reach for this rim: n + w·h - 4·cut.
    for w in 3..=n / 4 {
        let h = n / 2 - w;
        for cut in 1..h / 2 {
            let wanted = n + w * h - 4 * cut;
            let budget = Budget::start(Some(20.));
            let layout = inset_density_layout(&disk, &[1], &[], wanted as f64, &budget, true)
                .expect("inset density layout");
            let origins = &layout.origins;
            if origins.contains(&"stepped core") {
                assert_eq!(layout.input.faces.len(), wanted, "w={w} cut={cut}");
                stepped += 1;
            } else {
                assert!(
                    origins.contains(&"inset baseline") || origins.contains(&"minimum partition"),
                    "w={w} cut={cut}: {origins:?}"
                );
            }
        }
    }
    assert!(stepped > 0, "the stepped core decided no count");
}

#[test]
fn improved_matching_finds_the_hole_between_samples() {
    let mut budget = Budget::start(None);
    let points = [
        [0., 0., 0.],
        [1., 0., 0.],
        [1., 1., 0.],
        [0., 1., 0.],
        [0.4, 0.4, 0.],
        [0.6, 0.4, 0.],
        [0.6, 0.6, 0.],
        [0.4, 0.6, 0.],
    ];
    let ids = [
        [0, 1, 5],
        [0, 5, 4],
        [1, 2, 6],
        [1, 6, 5],
        [2, 3, 7],
        [2, 7, 6],
        [3, 0, 4],
        [3, 4, 7],
    ];
    let source = RowSource::indexed(
        ids.map(|row| row.map(|i| points[i])).to_vec(),
        ids.to_vec(),
        &budget,
    )
    .unwrap();
    let fill = [[0, 1, 2], [0, 2, 3]]
        .map(|row| row.map(|i| points[i]))
        .to_vec();
    assert!(surface_gap(fill.clone(), &source, &budget).unwrap() < 1e-6);
    budget.exact_gap = true;
    assert!((surface_gap(fill, &source, &budget).unwrap() - 0.1).abs() < 1e-6);
}
