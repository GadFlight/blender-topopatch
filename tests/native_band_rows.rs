// SPDX-License-Identifier: CC0-1.0
use super::*;

#[test]
fn closed_strips_preserve_both_rims_and_redistribute_rows() {
    let levels = [0., 4., 0.04, 0.2, 1., 2.];
    let rows = [0, 2, 3, 4, 5, 1];
    let points: Vec<_> = levels
        .iter()
        .flat_map(|&z| {
            (0..8).map(move |j| {
                let angle = j as f64 * std::f64::consts::TAU / 8.;
                [angle.cos() as f32, angle.sin() as f32, z]
            })
        })
        .collect();
    let faces: Vec<_> = rows
        .windows(2)
        .flat_map(|r| {
            (0..8).map(move |j| {
                let n = (j + 1) % 8;
                vec![8 * r[0] + j, 8 * r[1] + j, 8 * r[1] + n, 8 * r[0] + n]
            })
        })
        .collect();
    let layout = rebuild(16, &points, &faces, None, 0, &Budget::start(None))
        .unwrap()
        .unwrap();
    assert_eq!(layout.input.0, 16);
    assert_eq!(&layout.input.1[..16], &points[..16]);
    assert_eq!(layout.input.2.len(), 40);
    for (target, scan, count) in [(16., 0, 16), (80., 0, 80), (40., -1, 32), (40., 1, 48)] {
        let changed = rebuild(
            16,
            &points,
            &faces,
            Some(target),
            scan,
            &Budget::start(None),
        )
        .unwrap()
        .unwrap();
        assert_eq!(changed.input.2.len(), count);
        assert_eq!(&changed.input.1[..16], &points[..16]);
    }
    let mut heights: Vec<_> = layout.input.1.iter().map(|p| p[2]).collect();
    heights.sort_by(f32::total_cmp);
    heights.dedup();
    assert_eq!(heights.len(), 6);
    for (i, h) in heights.into_iter().enumerate() {
        assert!((h - i as f32 * 0.8).abs() < 1e-5);
    }
    let mut incidence = BTreeMap::new();
    for f in &layout.input.2 {
        assert_eq!(f.len(), 4);
        for (&a, &b) in f.iter().zip(f.iter().cycle().skip(1)) {
            incidence.entry(edge(a, b)).or_insert_with(Vec::new).push(a);
        }
    }
    let mut rim_edges = 0;
    for ((a, b), directions) in incidence {
        if directions.len() == 1 {
            assert!(a < 16 && b < 16 && a / 8 == b / 8);
            rim_edges += 1;
        } else {
            assert_eq!(directions.len(), 2);
            assert_ne!(directions[0], directions[1]);
        }
    }
    assert_eq!(rim_edges, 16);
}

#[path = "material_seam.rs"]
mod material_seam;

#[path = "curled_strip.rs"]
mod curled_strip;
