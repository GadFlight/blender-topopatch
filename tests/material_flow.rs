// SPDX-License-Identifier: CC0-1.0
use _analysis::material_flow::*;
use _analysis::{budget::Budget, errors::Error, material_crossings::Layout};
#[test]
fn carry_opposite_counts_through_a_chain_and_keep_conflicting_choices() {
    // Three adjacent rectangles. The intermediate borders are deliberately
    // undersampled. Only the two end borders supply fixed transverse counts.
    let points = vec![
        [0., 0., 0.],
        [1., 0., 0.],
        [2., 0., 0.],
        [3., 0., 0.],
        [3., 1., 0.],
        [3., 2., 0.],
        [3., 3., 0.],
        [3., 4., 0.],
        [2., 4., 0.],
        [1., 4., 0.],
        [0., 4., 0.],
        [0., 2., 0.],
        [1., 2., 0.],
        [2., 2., 0.],
    ];
    let mut source = Layout {
        points,
        faces: vec![
            vec![0, 1, 12, 9, 10, 11],
            vec![1, 2, 13, 8, 9, 12],
            vec![2, 3, 4, 5, 6, 7, 8, 13],
        ],
        labels: vec![2, 4, 2],
    };
    let counts = |s: &Layout| {
        plans(s, 12, 1.5, true, &Budget::start(None))
            .unwrap()
            .into_iter()
            .map(|p| {
                p.paths
                    .into_iter()
                    .map(|path| path.stations)
                    .collect::<Vec<_>>()
            })
            .collect::<Vec<_>>()
    };
    assert_eq!(counts(&source), vec![vec![2, 2], vec![4, 4]]);
    source.faces[2] = vec![2, 3, 5, 7, 8, 13];
    assert_eq!(counts(&source), vec![vec![2, 2]]);
    assert!(matches!(
        plans(&source, 12, 1., false, &Budget::start(Some(0.))),
        Err(Error::Timeout)
    ));
}

#[test]
fn crossing_agreement_uses_both_sides_without_straightening_continuous_skew() {
    let points = (0..9)
        .map(|i| [(i % 3) as f64, (i / 3) as f64, 0.])
        .collect::<Vec<_>>();
    let mut g = Layout {
        points,
        faces: vec![
            vec![0, 1, 4, 3],
            vec![1, 2, 5, 4],
            vec![3, 4, 7, 6],
            vec![4, 5, 8, 7],
        ],
        labels: vec![0, 0, 1, 1],
    };
    let mut targets = Crossings::default();
    targets.schedule(&[3, 4, 5], &g.points);
    let budget = Budget::start(None);
    g.points[1][0] = 1.25;
    g.points[7][0] = 0.75;
    assert!(align(&targets, &g, 0, &budget).unwrap().is_none());
    g.points[7][0] = 1.25;
    let fixed = align(&targets, &g, 2, &budget).unwrap().unwrap();
    for i in 0..9 {
        if i == 7 {
            assert!((fixed.points[i][0] - 1.).abs() < 0.02)
        } else {
            assert_eq!(fixed.points[i], g.points[i]);
        }
    }
    assert_eq!(fixed.faces, g.faces);
    assert_eq!(fixed.labels, g.labels);
}

#[test]
fn nested_borders_with_unequal_counts_are_mismatches() {
    // A border of `outer` vertices around a material border of 4, around a square core. The
    // faces between them are quads where the counts agree and pentagons where they do not.
    let nested = |outer: usize| {
        let ring = |n: usize, radius: f64| {
            (0..n).map(move |i| {
                let turn = std::f64::consts::TAU * i as f64 / n as f64;
                [radius * turn.cos(), radius * turn.sin(), 0.]
            })
        };
        let step = outer / 4;
        let mut faces: Vec<Vec<usize>> = (0..4)
            .map(|i| {
                let mut face: Vec<_> = (0..=step).map(|k| (i * step + k) % outer).collect();
                face.extend([outer + (i + 1) % 4, outer + i]);
                face
            })
            .collect();
        faces.push((outer..outer + 4).collect());
        Layout {
            points: ring(outer, 2.).chain(ring(4, 1.)).collect(),
            faces,
            labels: vec![0, 0, 0, 0, 1],
        }
    };
    let budget = Budget::start(None);
    assert_eq!(mismatches(&nested(4), 4, &budget).unwrap(), 0);
    assert_eq!(mismatches(&nested(8), 8, &budget).unwrap(), 1);
    // The border's own count can always be carried to the material border.
    let planned = plans(&nested(8), 8, 1., false, &budget).unwrap();
    assert_eq!(unavoidable(&planned), 0);
}
