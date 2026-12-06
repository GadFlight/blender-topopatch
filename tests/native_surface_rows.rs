use super::*;

#[test]
fn shallow_quad_is_built_on_the_surface_without_a_chart() {
    let mesh = crate::splice::from_patch(
        vec![[0., 0., 0.], [1., 0., 0.], [1., 1., 0.], [0., 1., 0.]],
        vec![vec![0, 1, 2, 3]],
    )
    .unwrap();
    let ctx = RegionContext::new(
        &mesh,
        [4, 4, 1, 4, 4, 1].map(|n| vec![0; n]).into(),
        &Budget::start(None),
    )
    .unwrap();
    let disk = super::super::prepare_owned(
        &ctx,
        vec![0, 1, 2, 3],
        [0].into(),
        vec![],
        vec![],
        "ORIGINAL",
        false,
        None,
        None,
        Some(false),
        &[],
        Some((vec![], None, 1, false)),
        false,
        None,
        false,
        None,
    )
    .ok()
    .expect("shallow disk preparation");
    assert!(disk.chart.is_none());
    let layout = &disk.rows.unwrap().0;
    assert_eq!(layout.input.2, vec![vec![0, 1, 2, 3]]);
    assert!(disk.row_probe.is_some());
}

#[test]
fn generated_quad_refinement_keeps_the_rim_and_refines_the_largest_cell() {
    let points = vec![
        [0., 0., 0.],
        [1., 0., 0.],
        [5., 0., 0.],
        [0., 1., 0.],
        [1., 1., 0.],
        [5., 1., 0.],
    ];
    let quads = vec![[0, 1, 4, 3], [1, 2, 5, 4]];
    let (result, faces) =
        inset_largest_faces(points.clone(), quads, 6, &Budget::start(None)).unwrap();
    assert_eq!(result[..6], points);
    assert_eq!(faces.len(), 6);
    assert!(faces.iter().all(|f| f.len() == 4));
    assert!(result[6..].iter().all(|p| p[0] > 1.));
    assert!(faces.contains(&vec![0, 1, 4, 3]));
}

#[test]
fn facing_refusal_preserves_crossing_reason_and_border_ids() {
    let border = [[0., 0., 0.], [2., 2., 0.], [0., 2., 0.], [1., 0., 0.]];
    let ids = [10, 20, 30, 40];
    let result = crate::circle_relax::accepted_normal(
        &border,
        [0., 0., 1.],
        &ids,
        &[],
        &Budget::start(None),
    );
    assert!(
        matches!(result, Err(Problem::Refused(reason, Some(vertices)))
        if reason.contains("Edges of a face cross or touch") && vertices == ids)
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
            let nv = points.len();
            let mesh = crate::splice::from_patch(points, faces).unwrap();
            let ne = mesh.topology.edges.len() / 2;
            let budget = Budget::start(None);
            let ctx = RegionContext::new(
                &mesh,
                [nv, ne, nf, nv, ne, nf].map(|n| vec![0; n]).into(),
                &budget,
            )
            .unwrap();
            let disk = super::super::prepare_owned(
                &ctx,
                (0..N).collect(),
                (0..nf).collect(),
                vec![],
                vec![],
                "ORIGINAL",
                false,
                None,
                None,
                Some(false),
                &[],
                None,
                false,
                None,
                true,
                None,
            )
            .ok()
            .unwrap();
            let candidate =
                transverse::build(&disk, 0, &[], &[], Some(1.), 1, false, None, &budget).unwrap();
            if touching {
                assert!(candidate.is_none(), "touching source sheets were joined");
                continue;
            }
            let (layout, _, rows) = candidate.expect("transverse limb fill");
            assert!(rows >= 12);
            if height_scale < 1. {
                let (normal, _) = build_rows(&disk, &[0], &[], &[], Some(1.), 1, false, &budget)
                    .unwrap()
                    .expect("shallow folded disk should reach physical rows");
                assert_eq!(normal.input.2, layout.input.2);
                assert_eq!(normal.input.1, layout.input.1);
            }
            let (_, pts, faces) = &*layout.input;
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
