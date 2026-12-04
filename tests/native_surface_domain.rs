//! Remainder boundaries share the domain and own their fixed correspondence.
use super::*;

#[test]
fn remainder_shares_domain_and_keeps_pins_after_parent_drop() {
    Python::initialize();
    Python::attach(|py| {
        let uv = vec![[1., 0., 0.], [0., 1., 0.], [-1., 0., 0.], [0., -1., 0.]];
        let domain = Domain {
            source_keys: std::sync::OnceLock::new(),
            normal: [0., 0., 1.],
            center: [0.; 3],
            rows: (0..4).collect(),
            masks: vec![],
            working_masks: vec![],
            source: uv.iter().map(|p| p.map(|v| v as f32)).collect(),
            uv: uv.clone(),
            triangles: vec![vec![0, 1, 2], vec![0, 2, 3]],
            bins: vec![vec![0, 1]],
            broad: vec![],
            size: 1,
            rim_rows: uv
                .iter()
                .enumerate()
                .map(|(i, p)| {
                    (
                        p.map(|v| {
                            let v = v as f32;
                            if v == 0. { 0 } else { v.to_bits() }
                        }),
                        i,
                    )
                })
                .collect(),
        };
        let mut parent = Chart {
            domain: Arc::new(domain),
            boundary: 4,
            fixed: None,
            seam: Default::default(),
        };
        let raw: Vec<_> = parent.uv.iter().map(|p| p.map(|v| v as f32)).collect();
        let budget = Budget::start(None);
        assert!(
            parent
                .fixed_faces_fit(&raw, &[vec![0, 1, 2, 3]], 1., &budget)
                .unwrap()
        );
        assert!(
            !parent
                .fixed_faces_fit(&raw, &[vec![0, 2, 1, 3]], 1., &budget)
                .unwrap()
        );
        {
            // The seam rule refuses only a mapping with a face across the listed plane,
            // and a remainder boundary inherits it.
            let quad = [vec![0, 1, 2, 3]];
            let split = [vec![0, 1, 3], vec![1, 2, 3]];
            let seamed = parent.with_seam(vec![0], 1e-5).unwrap();
            let mapped = |chart: &Chart, faces: &[Vec<usize>]| {
                chart
                    .project_checked(&raw, faces, 1., &budget)
                    .unwrap()
                    .is_some()
            };
            assert!(mapped(&parent, &quad) && mapped(&parent, &split));
            assert!(!mapped(&seamed, &quad) && mapped(&seamed, &split));
            assert!(mapped(&parent.with_seam(vec![2], 1e-5).unwrap(), &quad));
            assert!(parent.with_seam(vec![3], 1e-5).is_err());
            let child = seamed.with_boundary(py, raw.clone(), 1., None).unwrap();
            assert_eq!(child.unwrap().seam_axes(), vec![0]);
        }
        Arc::get_mut(&mut parent.domain).unwrap().masks = vec![1];
        assert!(
            parent
                .fixed_faces_fit(&raw, &[vec![0, 2, 1, 3]], 1., &budget)
                .unwrap(),
            "Self-reflection must wait for complete topology"
        );
        Arc::get_mut(&mut parent.domain).unwrap().masks.clear();
        // A reconstructed rim can be longer than the source domain's vertex array.
        let ring = vec![
            [1., 0., 0.],
            [0.5, 0.5, 0.],
            [0., 1., 0.],
            [-1., 0., 0.],
            [0., -1., 0.],
        ];
        let child = parent
            .with_boundary(py, ring.clone(), 1., None)
            .unwrap()
            .unwrap();
        assert!(Arc::ptr_eq(&parent.domain, &child.domain));
        assert!(child.matches_boundary(&ring));
        assert!(
            parent
                .with_boundary(py, ring.clone(), 1., Some(0.))
                .is_err()
        );
        drop(parent);
        let budget = Budget::start(None);
        let mapped = child
            .project_checked(&ring, &[], 1., &budget)
            .unwrap()
            .unwrap();
        assert_eq!(mapped.0, ring);
        assert!(child.project_checked(&ring, &[], 0.5, &budget).is_err());
        let mut wrong = ring;
        wrong[0] = [0., 0., 0.];
        assert!(child.project_checked(&wrong, &[], 1., &budget).is_err());
    });
}

#[test]
fn broad_chart_triangles_keep_exact_cell_order_and_sampling() {
    let count = 128;
    let size = 64;
    let mut uv = vec![[-0.95, -0.95, 0.]];
    for i in 0..=count {
        uv.push([0.95, -0.8 + 1.7 * i as f64 / count as f64, 0.]);
    }
    // A small triangle mixed into the index exercises merging the two sorted lists.
    uv.extend([[0.4, 0.2, 0.], [0.42, 0.2, 0.], [0.4, 0.22, 0.]]);
    let mut triangles: Vec<_> = (0..count).map(|i| vec![0, i + 1, i + 2]).collect();
    triangles.insert(count / 2, vec![count + 2, count + 3, count + 4]);
    let mut domain = Domain {
        normal: [0., 0., 1.],
        center: [0.; 3],
        rows: (0..uv.len()).collect(),
        source_keys: std::sync::OnceLock::new(),
        masks: vec![],
        working_masks: vec![],
        source: uv
            .iter()
            .map(|p| [p[0] as f32, p[1] as f32, (p[0] * p[1] * 0.1) as f32])
            .collect(),
        uv,
        triangles,
        bins: vec![vec![]; size * size],
        broad: vec![],
        size,
        rim_rows: HashMap::new(),
    };
    let mut old = vec![vec![]; size * size];
    let begin = std::time::Instant::now();
    for (index, tri) in domain.triangles.iter().enumerate() {
        let lo = std::array::from_fn(|axis| {
            tri.iter()
                .map(|&v| domain.uv[v][axis])
                .fold(f64::INFINITY, f64::min)
        });
        let hi = std::array::from_fn(|axis| {
            tri.iter()
                .map(|&v| domain.uv[v][axis])
                .fold(f64::NEG_INFINITY, f64::max)
        });
        let (a, b) = (domain.bucket(lo), domain.bucket(hi));
        for y in a / size..=b / size {
            for x in a % size..=b % size {
                old[y * size + x].push(index);
            }
        }
    }
    let old_seconds = begin.elapsed().as_secs_f64();
    let begin = std::time::Instant::now();
    domain.index_triangles(&Budget::start(None)).unwrap();
    let seconds = begin.elapsed().as_secs_f64();
    let references = domain.bins.iter().map(Vec::len).sum::<usize>() + domain.broad.len();
    let old_references = old.iter().map(Vec::len).sum::<usize>();
    assert!(!domain.broad.is_empty());
    assert!(references <= 16 * domain.triangles.len());
    println!(
        "chart fan index: old_refs={old_references} bounded_refs={references} old_s={old_seconds} bounded_s={seconds}"
    );
    for (cell, expected) in old.iter().enumerate() {
        let p = [
            2. * ((cell % size) as f64 + 0.5) / size as f64 - 1.,
            2. * ((cell / size) as f64 + 0.5) / size as f64 - 1.,
            0.,
        ];
        assert_eq!(domain.candidates(p).collect::<Vec<_>>(), *expected);
    }
    let mut chart = Chart {
        domain: Arc::new(domain),
        boundary: 0,
        fixed: None,
        seam: Default::default(),
    };
    let mut queries = vec![[-2., -2., 0.], [2., 2., 0.], [0.4, 0.2, 0.]];
    queries.extend(chart.uv.iter().copied());
    queries.extend(chart.triangles.iter().map(|f| {
        std::array::from_fn(|axis| f.iter().map(|&v| chart.uv[v][axis]).sum::<f64>() / 3.)
    }));
    let samples: Vec<_> = queries
        .iter()
        .map(|&p| chart.sample_optional(p).unwrap())
        .collect();
    let pulls: Vec<_> = queries
        .iter()
        .map(|&p| {
            chart
                .pullback(p.map(|v| v as f32), [0.01, -0.02, 0.], 1.)
                .unwrap()
        })
        .collect();
    let domain = Arc::get_mut(&mut chart.domain).unwrap();
    domain.bins = old;
    domain.broad.clear();
    for ((p, sample), pull) in queries.into_iter().zip(samples).zip(pulls) {
        assert_eq!(chart.sample_optional(p).unwrap(), sample);
        assert_eq!(
            chart
                .pullback(p.map(|v| v as f32), [0.01, -0.02, 0.], 1.)
                .unwrap(),
            pull
        );
    }
    assert!(
        Arc::get_mut(&mut chart.domain)
            .unwrap()
            .index_triangles(&Budget::start(Some(0.)))
            .is_err()
    );
}
