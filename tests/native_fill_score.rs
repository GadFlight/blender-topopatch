// SPDX-License-Identifier: CC0-1.0
use _analysis::fill_score::*;
fn measures(faces: usize, quality: f64) -> Measures {
    Measures {
        fit: Fit::within(0.),
        faces,
        quality,
        spread: 0.,
        shallow: 0.,
        seam: 0.,
        allowances: 0,
        gap: None,
    }
}

#[test]
fn quality_can_outweigh_a_count_miss_but_not_the_surface_target() {
    let budget = _analysis::budget::Budget::start(None);
    let score = |excess, faces, quality| {
        let mut m = measures(faces, quality);
        m.fit = Fit::within(excess);
        Rank::measured(Request::density(Some(144.)), m, &budget)
    };
    assert!(score(0., 136, 2.) < score(0., 144, 3.));
    assert!(score(0., 144, 2.) < score(0., 128, 1.));
    assert!(score(0., 128, 1.) < score(0., 144, 4.));
    assert!(score(0., 128, 1.) < score(0.01, 144, 0.));
}

/// Every part of the request and the fill reaches the one cost.
#[test]
fn every_measurement_counts() {
    let budget = _analysis::budget::Budget::start(None);
    let cost = |request: Request, m: Measures| Rank::measured(request, m, &budget).cost;
    let (free, asked) = (Request::default(), Request::density(Some(100.)));
    let plain = measures(100, 2.);
    assert_eq!(cost(free, plain), 2.);
    let uneven = Measures {
        spread: 0.5,
        ..plain
    };
    assert_eq!(cost(free, uneven), 2.);
    assert!(cost(asked, uneven) > cost(asked, plain));
    for worse in [
        Measures {
            shallow: 1.,
            ..plain
        },
        Measures { seam: 1., ..plain },
        Measures {
            allowances: 1,
            ..plain
        },
        Measures {
            gap: Some(0.1),
            ..plain
        },
    ] {
        assert!(cost(free, worse) > cost(free, plain));
    }
}

#[test]
fn other_counts_are_worth_trying_only_when_shapes_cost_more_than_the_miss() {
    let near = |a: f64, b: f64| (a - b).abs() < 1e-12;
    assert!(nearby_counts(5., 0.).is_empty());
    let one = nearby_counts(20., 0.);
    assert!(one.len() == 2 && near(one[0], 0.5f64.sqrt()) && near(one[1], 2f64.sqrt()));
    let all = nearby_counts(1e4, 0.);
    assert!(all.len() == 8 && near(all[6], 0.25) && near(all[7], 4.));
    // A fill that already misses the request has less to lose.
    assert!(nearby_counts(5., 0.3).len() > nearby_counts(5., 0.).len());
}

#[test]
fn fold_ranks_after_every_miss() {
    let fit = |excess, folded| Fit { excess, folded };
    let ordered = [
        fit(0., false),
        fit(0.01, false),
        fit(0.5, false),
        fit(0., true),
        fit(0.01, true),
        fit(f64::INFINITY, true),
    ];
    assert!(ordered.windows(2).all(|pair| pair[0] < pair[1]));
    assert!(fit(0., false).clean() && !fit(0., true).clean() && !fit(0.01, false).clean());
}

#[test]
fn straight_and_reflex_corners_are_explicit_defects() {
    let measure = |y| {
        cell(
            &Weights::DEFAULT,
            &[[0., 0., 0.], [1., y, 0.], [2., 0., 0.], [1., 1., 0.]],
            &[0, 1, 2, 3],
        )
    };
    let CellCost {
        worst, exceptional, ..
    } = measure(-1.);
    // The four corners are square to within rounding.
    assert!(worst < 1e-9 && exceptional == 0.);
    assert!(measure(0.).exceptional > 2.);
    assert!(measure(0.5).exceptional > measure(0.).exceptional);
    assert!(
        distribution(&Weights::DEFAULT, &[measure(0.5)], &[]).cost
            > distribution(&Weights::DEFAULT, &[measure(-1.)], &[]).cost
    );
}

/// Stretch and shear cost little while mild, then steeply more, and a severe face counts however
/// large its fill is.
#[test]
fn severe_faces_cost_steeply_more() {
    let quad = |long: f64, lean: f64| {
        let (sin, cos) = lean.to_radians().sin_cos();
        cell(
            &Weights::DEFAULT,
            &[
                [0., 0., 0.],
                [long, 0., 0.],
                [long + sin, cos, 0.],
                [sin, cos, 0.],
            ],
            &[0, 1, 2, 3],
        )
    };
    for worst in [
        [1., 2., 3., 5., 8.].map(|long| quad(long, 0.).worst),
        [0., 20., 40., 60., 80.].map(|lean| quad(1., lean).worst),
    ] {
        let steps: Vec<_> = worst.windows(2).map(|pair| pair[1] - pair[0]).collect();
        assert!(steps.windows(2).all(|pair| pair[1] > pair[0]), "{worst:?}");
    }
    let fill = |count: usize, severe: usize, bad: (f64, f64)| {
        let cells: Vec<_> = (0..count)
            .map(|i| {
                if i < severe {
                    quad(bad.0, bad.1)
                } else {
                    quad(1., 0.)
                }
            })
            .collect();
        distribution(&Weights::DEFAULT, &cells, &[]).cost
    };
    for bad in [(8., 0.), (1., 80.)] {
        assert!(fill(2000, 1, bad) > fill(2000, 0, bad) + 3.);
        assert!(fill(2000, 9, bad) > fill(2000, 1, bad) + 3.);
    }
    assert!(fill(2000, 2000, (1.5, 15.)) < 1.);
}

#[test]
fn triangles_and_count_misses_are_free_within_their_allowance() {
    assert_eq!(triangle_cost(7, 8), 0.);
    assert_eq!(triangle_cost(8, 8), 0.);
    assert_eq!(triangle_cost(9, 8), triangle_cost(1, 0));
    assert!(triangle_cost(1, 0) > 0.);
    let budget = _analysis::budget::Budget::start(None);
    let finished = |poles, gap| {
        let mut m = measures(
            1,
            cost(
                0.,
                _analysis::fill_score::Routing {
                    considered: 0,
                    exits: 0,
                    helical: 0,
                    poles,
                },
                0.,
            ),
        );
        m.gap = Some(gap);
        Rank::measured(Request::default(), m, &budget).cost
    };
    assert!(finished(3, 0.1) < finished(0, 0.116));
    assert!(finished(4, 0.1) > finished(0, 0.116));
    assert_eq!(density_miss(85., 80.), 0.);
    assert!(density_miss(200., 80.) > 0.);
}

/// A small face beside a large one costs more than the same sizes spread out gradually.
#[test]
fn size_jumps_cost_more_than_a_gradual_change() {
    let square = |size: f64| {
        cell(
            &Weights::DEFAULT,
            &[
                [0., 0., 0.],
                [size, 0., 0.],
                [size, size, 0.],
                [0., size, 0.],
            ],
            &[0, 1, 2, 3],
        )
    };
    let row = |sizes: [f64; 4]| {
        distribution(
            &Weights::DEFAULT,
            &sizes.map(square),
            &[[0, 1], [1, 2], [2, 3]],
        )
        .cost
    };
    assert!(row([1.; 4]) < row([1., 1.5, 2., 2.5]));
    assert!(row([1., 1.5, 2., 2.5]) < row([1., 2.5, 1.5, 2.]));
}
