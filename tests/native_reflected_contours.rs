// SPDX-License-Identifier: CC0-1.0
use _analysis::fill_options::Loops;
use _analysis::row_source::transverse::meridians::profile;
use _analysis::row_source::transverse::*;
use _analysis::row_source::*;
use _analysis::{Point, budget::Budget, work_queue::SlottedLayout};
#[test]
fn both_planes_constrain_contours_without_radial_planning() {
    let budget = Budget::start(None);
    let rim: Vec<Point> = (0..16)
        .map(|i| {
            let t = i as f64 * std::f64::consts::TAU / 16.;
            [t.cos(), t.sin(), 0.].map(|x| if x.abs() < 1e-10 { 0. } else { x as f32 })
        })
        .collect();
    let rings = [1., 0.75, 0.5, 0.25].map(|r| {
        rim.iter()
            .map(|p| [p[0] * r, p[1] * r, 1. - r])
            .collect::<Vec<_>>()
    });
    let mut triangles = Vec::new();
    let mut ids = Vec::new();
    for i in 0..16 {
        let j = (i + 1) % 16;
        for (row, pair) in rings.windows(2).enumerate() {
            let (u, v) = (row * 16 + i, row * 16 + j);
            ids.extend([[u, v, v + 16], [u, v + 16, u + 16]]);
            let (a, b, c, d) = (pair[0][i], pair[0][j], pair[1][j], pair[1][i]);
            triangles.extend([[a, b, c], [a, c, d]]);
        }
        ids.push([48 + i, 48 + j, 64]);
        triangles.push([rings[3][i], rings[3][j], [0., 0., 1.]]);
    }
    let source = RowSource::indexed(triangles, ids, &budget).unwrap();
    let mirrors = [0, 1].map(|axis| Mirror {
        axis,
        correspondence: reflected_disk::Correspondence {
            rim: (0..16)
                .map(|i| (if axis == 0 { 24 } else { 16 }) - i)
                .map(|j| j % 16)
                .collect(),
            partners: Default::default(),
        },
    });
    let RowFill {
        fill: SlottedLayout { layout, .. },
        rows,
    } = plan(
        &source,
        &rim,
        &(0..16).collect::<Vec<_>>(),
        64.,
        0,
        &[1, 2, 3],
        &[0],
        None,
        1,
        Some(RowInset {
            grid: false,
            loops: Loops::Count(2),
        }),
        Some(0),
        &mirrors,
        None,
        &budget,
    )
    .unwrap()
    .expect("two-plane contours");
    assert_eq!(rows, 2);
    for Mirror {
        axis,
        correspondence: pairs,
    } in mirrors
    {
        let points = &layout.input.points;
        let map = _analysis::reflection::extend_map(
            &pairs.rim,
            points.len(),
            &layout.input.faces,
            Some(&budget),
        )
        .unwrap()
        .unwrap();
        for (i, j) in map.into_iter().enumerate() {
            let mut reflected = points[i];
            reflected[axis] *= -1.;
            assert!(length(reflected, points[j]) < 1e-5);
        }
    }
}

#[test]
fn coincident_section_edges_retain_both_visits() {
    // A strip folded back onto itself has two distinct spokes at the same position.
    let rim = [[0., 0., 0.], [1., 0., 0.], [0., 0., 0.], [0., 1., 0.]];
    let tris = (0..4)
        .map(|i| SectionTriangle {
            ids: [i, (i + 1) % 4, 4],
            points: [rim[i], rim[(i + 1) % 4], [0., 0., 1.]],
            heights: [0., 0., 1.],
            low: 0.,
            high: 1.,
        })
        .collect::<Vec<_>>();
    let row = section(&tris, 0.5).unwrap();
    assert_eq!(row.len(), 4);
    assert_eq!(row.iter().filter(|&&p| p == [0., 0., 0.5]).count(), 2);
}

#[test]
fn meridian_cannot_jump_between_touching_sheets() {
    let budget = Budget::start(None);
    let a = [0., 0., 0.];
    let b = [1., 0., 0.];
    let c = [2., 0., 0.];
    for shared in [false, true] {
        let source = RowSource::indexed(
            vec![[a, b, [0., 1., 0.]], [b, c, [2., 1., 0.]]],
            vec![[0, 1, 2], [if shared { 1 } else { 3 }, 4, 5]],
            &budget,
        )
        .unwrap();
        let path = profile(&source, a, c, [0., 1., 0.], 1e-6, &budget).unwrap();
        assert_eq!(path.is_some(), shared);
    }
}
