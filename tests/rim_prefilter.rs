use super::*;
use std::time::Instant;

#[test]
fn symmetry_prefilter_preserves_batches() {
    pyo3::Python::initialize();
    pyo3::Python::attach(|py| {
        for n in [12, 48, 96] {
            let points: Vec<Point> = (0..n)
                .map(|i| {
                    let angle = std::f64::consts::TAU * i as f64 / n as f64;
                    [(2. * angle.cos()) as f32, angle.sin() as f32, 0.]
                })
                .collect();
            for masks in [vec![], vec![1], vec![1, 2, 3]] {
                let maps = crate::reflection::maps(
                    &points.iter().map(|p| p.map(f64::from)).collect::<Vec<_>>(),
                    &[],
                    &masks,
                    2e-5,
                    None,
                )
                .unwrap()
                .unwrap();
                let make = || {
                    RimQueue::new(
                        py,
                        points.clone(),
                        vec![vec![]; n],
                        vec![4; n],
                        vec![false; n],
                        vec![],
                        None,
                        1.,
                        None,
                        true,
                    )
                    .unwrap()
                };
                let (mut old, mut new) = (make(), make());
                let mut before = 0;
                let mut after = 0;
                let mut old_time = std::time::Duration::ZERO;
                let mut new_time = std::time::Duration::ZERO;
                while !old.done() {
                    before += (old.candidates.len() - old.cursor).min(32);
                    let started = Instant::now();
                    let expected: Vec<_> = old
                        .next_partitions(None)
                        .unwrap()
                        .into_iter()
                        .filter(|&(s, w)| {
                            crate::density_plan::DensityPlan::compatible_partition(
                                w,
                                n / 2 - w,
                                s,
                                &maps,
                                n,
                            )
                        })
                        .collect();
                    old_time += started.elapsed();
                    let started = Instant::now();
                    let actual = new.next_partitions(Some(&maps)).unwrap();
                    new_time += started.elapsed();
                    after += actual.len();
                    assert_eq!(expected, actual);
                    assert_eq!(old.cursor, new.cursor);
                }
                assert!(new.done());
                assert!(masks.is_empty() || after < before);
                assert!(masks.is_empty() || n < 48 || after < before / 4);
                println!(
                    "rim={n} masks={masks:?} scored={before}->{after} old={old_time:?} new={new_time:?}"
                );
            }
        }
    });
}
