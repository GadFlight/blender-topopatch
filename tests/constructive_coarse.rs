use super::*;

fn rim(count: usize) -> Arc<Vec<Point>> {
    Arc::new(
        (0..count)
            .map(|i| {
                let angle = std::f64::consts::TAU * i as f64 / count as f64;
                [angle.sin() as f32, -angle.cos() as f32, 0.]
            })
            .collect(),
    )
}

#[test]
fn constructed_spans_preserve_counts_and_mirror_endpoints() {
    for count in [12, 20, 54, 110] {
        for spacing in [3, 4, 8] {
            for masks in [vec![], vec![1]] {
                let boundary = rim(count);
                let plans = constructed_sources(&boundary, spacing, &masks, 2e-5, None).unwrap();
                assert!(!plans.is_empty(), "{count}/{spacing}/{masks:?}");
                assert!(plans.len() <= 256);
                assert_eq!(plans.iter().collect::<BTreeSet<_>>().len(), plans.len());
                for (starts, spec) in plans {
                    assert_eq!(starts.iter().collect::<BTreeSet<_>>().len(), starts.len());
                    let points = starts.iter().map(|&i| boundary[i]).collect::<Vec<_>>();
                    let layout = crate::layout::generate(&spec, starts.len(), || Ok(())).unwrap();
                    let input = crate::adaptive::position(&points, &layout);
                    assert!(
                        crate::coarse::compatibility(&input.2, &starts, count, None)
                            .unwrap()
                            .0
                    );
                    if !masks.is_empty() {
                        assert!(starts.contains(&0) && starts.contains(&(count / 2)));
                        let points = points.iter().map(|p| p.map(f64::from)).collect::<Vec<_>>();
                        assert!(
                            crate::reflection::maps(
                                &points,
                                &[(0..starts.len()).collect()],
                                &masks,
                                2e-5,
                                None
                            )
                            .unwrap()
                            .is_some()
                        );
                    }
                }
            }
        }
    }
    assert_eq!(
        constructed_sources(&rim(20), 4, &[1, 2], 2e-5, None)
            .unwrap()
            .len(),
        0
    );
    assert_eq!(
        constructed_sources(&rim(20), 4, &[], 2e-5, Some(Instant::now())),
        Err(Error::Timeout)
    );
}

#[test]
fn constructed_contexts_do_not_reuse_different_fixed_portfolios() {
    let mut queue = LayoutQueue::new(None, 4, true, true, vec![], 2e-5).unwrap();
    let full = queue.add_boundary(rim(12), [0., 0., 1.]).unwrap();
    let first = queue
        .add_constructed_context(full, vec![0, 3, 6, 9], 3, (1, 1, vec![], 0))
        .unwrap();
    let second = queue
        .add_constructed_context(full, vec![0, 3, 6, 9], 3, (1, 1, vec![], 1))
        .unwrap();
    assert!(!queue.equivalent_coarse_contexts(first, second));
}

#[test]
fn constructive_queue_retains_each_layouts_own_anchors() {
    pyo3::Python::initialize();
    pyo3::Python::attach(|py| {
        let points = rim(20);
        let outside = Arc::new(crate::flow::OutsideContext::new((
            BTreeMap::new(),
            vec![],
            vec![],
        )));
        let base = CoarseQueue::from_shared(
            py,
            points.clone(),
            [0., 0., 1.],
            outside,
            vec![],
            vec![1],
            2e-5,
            None,
            false,
            None,
        )
        .unwrap();
        let mut queue = base.for_constructive(py, 4, None).unwrap();
        let (source, spacing, candidate, _) = queue.take_ready(py).unwrap().unwrap();
        assert_eq!(spacing, 4);
        assert_eq!(candidate.input.1[..points.len()], **points);
        assert!(candidate.valid());
        assert!(
            candidate
                .reflection_maps(&[1], 2e-5, &crate::budget::Budget::start(None))
                .unwrap()
                .is_some()
        );
        queue.accept(source, vec![0.], true).unwrap();
        queue.close(py);
        assert_eq!(queue.active_jobs(), 0);
    });
}

#[test]
fn cached_rim_screen_matches_positioned_faces_at_every_rotation() {
    let n = 12;
    let ring = rim(n);
    let maps = [
        (0..n).map(|i| (n - i) % n).collect::<Vec<_>>(),
        (0..n).map(|i| (n / 2 + i) % n).collect(),
    ];
    for width in 1..n / 2 {
        let mut spec = (width, n / 2 - width, Vec::new(), 0);
        let layout = crate::layout::generate(&spec, n, || Ok(())).unwrap();
        let mut cached = crate::coarse::RimConstraints::new(&layout.4, n, None).unwrap();
        for rotation in 0..n {
            spec.3 = rotation;
            let layout = crate::layout::generate(&spec, n, || Ok(())).unwrap();
            let (_, points, faces) = crate::adaptive::position(&ring, &layout);
            for spans in [vec![2; n], (0..n).map(|i| 1 + i % 3).collect()] {
                let mut count = 0;
                let starts = spans
                    .iter()
                    .map(|s| {
                        let start = count;
                        count += s;
                        start
                    })
                    .collect::<Vec<_>>();
                let (compatible, anchored) =
                    crate::coarse::compatibility(&faces, &starts, count, None).unwrap();
                for axes in 0..=maps.len() {
                    let maps = &maps[..axes];
                    let possible = compatible
                        && maps
                            .iter()
                            .all(|m| crate::reflection::extends(m, points.len(), &faces));
                    assert_eq!(
                        cached.admission(&spec, &spans, maps, || Ok(())).unwrap(),
                        (possible, anchored)
                    );
                }
            }
        }
    }
}

#[test]
fn rotated_template_diffusion_matches_positioned_connectivity() {
    let n = 20;
    let points = rim(n);
    for reduction in [0, 2] {
        let width = 6;
        let height = (n - 2 * width + reduction) / 2;
        let transitions = if reduction == 0 {
            vec![]
        } else {
            vec![(1, -2, 1, 4)]
        };
        let spec = (width, height, transitions, 0);
        let layout = crate::layout::generate(&spec, n, || Ok(())).unwrap();
        let topology =
            crate::adaptive::DiffusionTopology::new(n, layout.3.len(), &layout.4, &|| Ok(()))
                .unwrap();
        for start in 0..n {
            let input = crate::adaptive::position_at(&points, &layout, start);
            let direct = crate::adaptive::diffuse_target(&input, None, None, &|| Ok(())).unwrap();
            let cached = topology
                .target(&input.1, n, start, None, None, &|| Ok(()))
                .unwrap();
            assert_eq!(direct, cached);
        }
    }
}
