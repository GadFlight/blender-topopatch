// SPDX-License-Identifier: CC0-1.0
use _analysis::Point;
use _analysis::band_build::*;
use std::collections::HashSet;
use std::sync::Arc;

#[test]
fn reflected_half_borders_deduplicate_cycles_but_keep_alignment_ties() {
    for perpendicular in [false, true] {
        let first: Vec<_> = (0..12).collect();
        let second: Vec<_> = (12..28).collect();
        let points: Vec<Point> = (0..12)
            .map(|i| {
                let angle = std::f32::consts::TAU * i as f32 / 12.;
                [
                    if i == 3 || i == 9 { 0. } else { angle.cos() },
                    angle.sin(),
                    0.,
                ]
            })
            .chain((0..16).map(|i| {
                let angle = std::f32::consts::TAU * i as f32 / 16.;
                let x = if i == 4 || i == 12 {
                    0.
                } else {
                    2. * angle.cos()
                };
                if perpendicular {
                    [x, 0., 3. + 2. * angle.sin()]
                } else {
                    [x, 2. * angle.sin(), 0.]
                }
            }))
            .collect();
        let partners = RimMirror {
            mask: 1,
            partners: (0..12)
                .map(|i| (18 - i) % 12)
                .chain((0..16).map(|i| 12 + (24 - i) % 16))
                .collect(),
        };
        let mut unique = HashSet::new();
        for reverse in [false, true] {
            for offset in 0..16 {
                let order: Vec<_> = (0..16)
                    .map(|i| {
                        let row = (i + offset) % 16;
                        second[if reverse { 15 - row } else { row }]
                    })
                    .collect();
                let sides = reflected_sides(&points, &first, &order, &partners).unwrap();
                assert_eq!(
                    (sides.axis, sides.lower.len(), sides.upper.len()),
                    (0, 7, 9)
                );
                unique.insert((sides.lower, sides.upper));
            }
        }
        assert_eq!(unique.len(), if perpendicular { 2 } else { 1 });
    }
}

// A seam vertex slightly off the plane still lies on it: its captured pair decides.
#[test]
fn self_paired_rim_vertices_count_as_on_the_mirror_plane() {
    let rings = vec![vec![0, 1, 2, 3], vec![4, 5, 6, 7]];
    let maps = Arc::new(vec![_analysis::region_context::AxisMap::of(
        0,
        vec![0, 3, 2, 1, 4, 7, 6, 5],
    )]);
    let mirrors = rim_maps(&rings, &[1], &maps).ok().expect("a paired band");
    let points: Vec<Point> = vec![
        [1e-3, 1., 0.],
        [-1., 0., 0.],
        [-1e-3, -1., 0.],
        [1., 0., 0.],
        [0., 1., 1.],
        [-1., 0., 1.],
        [0., -1., 1.],
        [1., 0., 1.],
    ];
    let seated = mirrors.seated(&points);
    assert_eq!(seated[0], [0., 1., 0.]);
    assert_eq!(seated[2], [0., -1., 0.]);
    assert_eq!(seated[3], points[3]);
    let (first, second) = ([0, 1, 2, 3], [4, 5, 6, 7]);
    let drifted: Vec<Point> = points.iter().map(|p| [p[0] - 2e-3, p[1], p[2]]).collect();
    assert!(reflected_sides(&drifted, &first, &second, &mirrors[0]).is_err());
    assert!(reflected_sides(&mirrors.seated(&drifted), &first, &second, &mirrors[0]).is_ok());
}

#[test]
fn fixed_band_edges_require_matching_source_edges() {
    let rings = vec![vec![0, 1, 2, 3], vec![4, 5, 6, 7]];
    let bad = Arc::new(vec![_analysis::region_context::AxisMap::of(
        0,
        vec![0, 2, 1, 3, 4, 7, 6, 5],
    )]);
    assert!(matches!(
        rim_maps(&rings, &[1], &bad),
        Err(_analysis::region_context::Problem::SymmetryEvidence { .. })
    ));
    let missing = Arc::new(vec![_analysis::region_context::AxisMap::of(
        0,
        vec![0, -1, 2, -1, 4, 7, 6, 5],
    )]);
    assert!(matches!(
        rim_maps(&rings, &[1], &missing),
        Err(_analysis::region_context::Problem::SourceReflection(1))
    ));
}
