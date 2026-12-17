// SPDX-License-Identifier: CC0-1.0
//! Inset wrapping keeps the rim, adds whole rings, and measures area percentiles.
use super::*;

fn square() -> (Vec<Point64>, Vec<[usize; 4]>) {
    // A 2 by 2 grid of unit quads: eight rim vertices and one center.
    let points = vec![
        [0., 0., 0.],
        [1., 0., 0.],
        [2., 0., 0.],
        [2., 1., 0.],
        [2., 2., 0.],
        [1., 2., 0.],
        [0., 2., 0.],
        [0., 1., 0.],
        [1., 1., 0.],
    ];
    let faces = vec![[0, 1, 8, 7], [1, 2, 3, 8], [8, 3, 4, 5], [7, 8, 5, 6]];
    (points, faces)
}

#[test]
fn later_inset_timeout_preserves_completed_earlier_fit() {
    let (points, faces) = square();
    let jobs = [(0, 0, true), (1, 1, true)];
    let (rows, timed_out) = inset_candidates(
        8,
        points,
        faces,
        None,
        None,
        [0., 0., 1.],
        vec![],
        0.001,
        None,
        4,
        1.,
        0,
        None,
        &jobs,
        None,
        |index| {
            if index == 1 {
                Err(Error::Timeout)
            } else {
                Ok(())
            }
        },
    )
    .unwrap();
    assert!(timed_out);
    assert_eq!(rows.len(), 1);
    assert_eq!((rows[0].1, rows[0].2), (4, 0));
}

#[test]
fn wrapping_adds_rings_inside_a_fixed_rim() {
    let (points, faces) = square();
    let unchanged = wrap(8, &points, &faces, 0, false);
    assert_eq!((unchanged.1.len(), unchanged.2.len()), (9, 4));
    for concentric in [false, true] {
        let (boundary, wrapped, quads) = wrap(8, &points, &faces, 2, concentric);
        assert_eq!(boundary, 8);
        // Two rings add two copies of the rim and two bands of eight quads.
        assert_eq!((wrapped.len(), quads.len()), (9 + 16, 4 + 16));
        for (kept, original) in wrapped[..8].iter().zip(&points) {
            assert_eq!(*kept, original.map(|v| v as f32));
        }
        // The first band joins the rim to the first inner ring.
        assert_eq!(quads[0], vec![0, 1, 9, 8]);
        assert_eq!(quads[7], vec![7, 0, 8, 15]);
        // The core keeps its connectivity on the innermost ring, around the same center.
        assert_eq!(quads[16], vec![16, 17, 24, 23]);
        assert_eq!(wrapped[24], [1., 1., 0.]);
        // Every ring lies strictly between the rim and the center.
        for ring in 1..=2 {
            let corner = wrapped[ring * 8];
            assert!(corner[0] > 0. && corner[0] < 1. && corner[0] == corner[1]);
        }
        assert!(wrapped[8][0] < wrapped[16][0]);
    }
}

#[test]
fn percentiles_follow_covered_area() {
    // Unit squares of side 1, 1, 1 and 3: areas 1, 1, 1, 9, so 12 in total.
    let mut points = Vec::new();
    let mut faces = Vec::new();
    for (index, side) in [1f32, 1., 1., 3.].into_iter().enumerate() {
        let x = 10. * index as f32;
        let first = points.len();
        points.extend([
            [x, 0., 0.],
            [x + side, 0., 0.],
            [x + side, side, 0.],
            [x, side, 0.],
        ]);
        faces.push((first..first + 4).collect::<Vec<_>>());
    }
    // Half the area (6) is first covered inside the large face, as is 95 percent.
    assert_eq!(size_percentiles(&points, &faces, false), (9., 9.));
    // Five percent of the area (0.6) lies inside the first small face.
    assert_eq!(size_percentiles(&points, &faces, true), (9., 1.));
    assert_eq!(size_percentiles(&points, &[], false), (0., 0.));
}

#[test]
fn directions_rank_by_the_same_density() {
    assert_eq!(
        density_distance(0.75, 0.8, -1),
        density_distance(0.75, 0.8, 0)
    );
    assert!(density_distance(0.75, 0.8, 1).is_none());
    let station = 752. / 768.;
    let displayed = f64::from(station as f32);
    assert!(density_distance(station, displayed, -1).is_none());
    assert!(density_distance(station, displayed, 1).is_none());
    assert!(density_distance(0.799, 0.8, -1).is_some());
}

#[test]
fn adjacent_face_counts_start_from_the_displayed_station() {
    for count in [4424, 4430] {
        let station = f64::from((count as f64 / 3774.) as f32);
        for scan in [-1, 1] {
            assert_eq!(target_count(3774, station, scan), count as f64);
        }
    }
    assert_eq!(target_count(20, 0.525, 1), 10.5);
}

#[test]
fn relaxation_rechecks_partner_identity_and_uniqueness() {
    use crate::reflection::same_spatial_maps;
    let budget = Budget::start(None);
    let points = [[-1., -1., 0.], [1., -1., 0.], [-1., 1., 0.], [1., 1., 0.]];
    let maps = [vec![1, 0, 3, 2], vec![2, 3, 0, 1]];
    let check = |points: &[crate::Point], maps: &[Vec<usize>]| {
        same_spatial_maps(points, &[1, 2], maps, 0.001, &budget).unwrap()
    };
    assert!(check(&points, &maps));
    assert!(!check(&points, &[maps[1].clone(), maps[0].clone()]));
    let mut ambiguous = points;
    ambiguous[2] = [-1., -0.9999, 0.];
    assert!(!check(&ambiguous, &maps));
    assert!(same_spatial_maps(&points, &[1, 2], &maps, 0.001, &Budget::start(Some(0.))).is_err());

    // More than 65 distinct vertices in each widest-axis slice takes the tree path.
    let grid: Vec<_> = [-100., 100.]
        .into_iter()
        .flat_map(|x| (0..80).map(move |j| [x, j as f32, 0.]))
        .collect();
    let partners = (0..160).map(|i| (i + 80) % 160).collect();
    assert!(same_spatial_maps(&grid, &[1], &[partners], 0.001, &budget).unwrap());
}

#[test]
fn alt_density_above_one_refuses_a_coarser_fill() {
    // Both the median and the tail area must grow, on an Alt Density request above 1x.
    let reason = coarsening(false, 1.5, (1., 2.), (1.5, 2.5)).unwrap();
    assert!(
        reason.contains("150% of original") && reason.contains("125%"),
        "{reason}"
    );
    assert!(coarsening(false, 1.5, (1., 2.), (1.5, 2.)).is_none());
    assert!(coarsening(false, 1.5, (1., 2.), (0.9, 2.5)).is_none());
    assert!(coarsening(false, 1., (1., 2.), (1.5, 2.5)).is_none());
    assert!(coarsening(true, 1.5, (1., 2.), (1.5, 2.5)).is_none());
    assert!(coarsening(false, 1.5, (0., 2.), (1.5, 2.5)).is_none());
}
