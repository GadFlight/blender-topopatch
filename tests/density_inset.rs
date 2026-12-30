// SPDX-License-Identifier: CC0-1.0
//! Area percentiles, density directions and the relaxation partner check.
use _analysis::budget::Budget;
use _analysis::density_inset::*;

#[test]
fn percentiles_follow_covered_area() {
    let areas = vec![1., 1., 1., 9.];
    // Half the area (6) is first covered inside the large face, as is 95 percent.
    let sizes = |median, tail| FaceSizes { median, tail };
    assert_eq!(measure_sizes(areas.clone(), Some(0.95)), sizes(9., 9.));
    // Five percent of the area (0.6) lies inside the first small face.
    assert_eq!(measure_sizes(areas, Some(0.05)), sizes(9., 1.));
    assert_eq!(measure_sizes(Vec::new(), Some(0.95)), sizes(0., 0.));
}

#[test]
fn directions_rank_by_the_same_density() {
    assert_eq!(
        density_distance(0.75, 0.8, Direction::Looser),
        density_distance(0.75, 0.8, Scan::Exact)
    );
    assert!(density_distance(0.75, 0.8, Direction::Denser).is_none());
    let station = 752. / 768.;
    let displayed = f64::from(station as f32);
    assert!(density_distance(station, displayed, Direction::Looser).is_none());
    assert!(density_distance(station, displayed, Direction::Denser).is_none());
    assert!(density_distance(0.799, 0.8, Direction::Looser).is_some());
}

#[test]
fn adjacent_face_counts_start_from_the_displayed_station() {
    for count in [4424, 4430] {
        let station = f64::from((count as f64 / 3774.) as f32);
        for direction in [Direction::Looser, Direction::Denser] {
            assert_eq!(target_count(3774, station, direction), count as f64);
        }
    }
    assert_eq!(target_count(20, 0.525, Direction::Denser), 10.5);
}

#[test]
fn relaxation_rechecks_partner_identity_and_uniqueness() {
    use _analysis::reflection::same_spatial_maps;
    let budget = Budget::start(None);
    let points = [[-1., -1., 0.], [1., -1., 0.], [-1., 1., 0.], [1., 1., 0.]];
    let maps = [vec![1, 0, 3, 2], vec![2, 3, 0, 1]];
    let check = |points: &[_analysis::Point], maps: &[Vec<usize>]| {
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
