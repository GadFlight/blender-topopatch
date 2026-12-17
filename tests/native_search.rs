// SPDX-License-Identifier: CC0-1.0
//! Direct exported-path contracts, independent of a deployed Blender extension.
use crate::{adaptive, errors::Error, layout};
use pyo3::prelude::*;
use std::collections::BTreeMap;

#[test]
fn checked_budget_preserves_unlimited_zero_and_invalid_values() {
    let start = std::time::Instant::now();
    let deadline = |seconds| crate::budget::deadline(start, seconds, "Invalid test budget");
    assert_eq!(deadline(None), Ok(None));
    assert_eq!(deadline(Some(0.)), Ok(Some(start)));
    assert_eq!(
        deadline(Some(0.25)),
        Ok(Some(start + std::time::Duration::from_millis(250)))
    );
    for seconds in [-1., f64::NAN, f64::INFINITY, f64::MAX] {
        assert_eq!(
            deadline(Some(seconds)),
            Err(Error::Invalid("Invalid test budget"))
        );
    }
}

#[test]
fn worker_budgets_observe_coordinator_stop() {
    use crate::budget::{Budget, with_search_stop};

    for cancel in [false, true] {
        let stop = Budget::start(None).nested_stop();
        let (ready_tx, ready_rx) = std::sync::mpsc::channel();
        let (resume_tx, resume_rx) = std::sync::mpsc::channel();
        std::thread::scope(|scope| {
            let worker_stop = stop.clone();
            scope.spawn(move || {
                with_search_stop(worker_stop, || {
                    let unlimited = Budget::start(None);
                    assert_eq!(unlimited.remaining(), None);
                    ready_tx.send(()).unwrap();
                    resume_rx.recv().unwrap();
                    assert_eq!(unlimited.check(), Err(Error::Timeout));
                    assert_eq!(unlimited.remaining(), Some(0.));
                });
                assert_eq!(Budget::start(None).remaining(), None);
            });
            ready_rx.recv().unwrap();
            if cancel {
                stop.cancel();
            } else {
                stop.shorten(0.);
            }
            resume_tx.send(()).unwrap();
        });
    }
}

#[test]
fn a_failed_parallel_job_still_joins_its_python_sibling() {
    use crate::budget::{Budget, Job, together};
    use std::sync::atomic::{AtomicBool, Ordering};

    Python::initialize();
    let finished = AtomicBool::new(false);
    let failed = std::panic::catch_unwind(|| {
        Python::attach(|py| {
            let jobs: Vec<Job<'_, ()>> = vec![
                Box::new(|_| panic!("failed search")),
                Box::new(|_| Python::attach(|_| finished.store(true, Ordering::SeqCst))),
            ];
            together(py, &Budget::start(None), jobs, |_| false)
        })
    });
    assert!(failed.is_err());
    assert!(finished.load(Ordering::SeqCst));
}

#[test]
fn a_panicking_job_ends_its_unlimited_sibling() {
    use crate::budget::{Budget, Job, together};

    Python::initialize();
    let failed = std::panic::catch_unwind(|| {
        Python::attach(|py| {
            let jobs: Vec<Job<'_, ()>> = vec![
                Box::new(|_| panic!("failed search")),
                Box::new(|budget| {
                    while !budget.expired() {
                        std::thread::sleep(std::time::Duration::from_millis(1));
                    }
                }),
            ];
            together(py, &Budget::start(None), jobs, |_| false)
        })
    });
    assert!(failed.is_err());
}

/// Wait until the budget ends, and report whether it did.
fn outlasted(budget: &crate::budget::Budget) -> bool {
    let started = std::time::Instant::now();
    while !budget.expired() && started.elapsed().as_secs() < 30 {
        std::thread::sleep(std::time::Duration::from_millis(1));
    }
    budget.expired()
}

#[test]
fn a_settling_alternative_ends_only_the_ones_after_it() {
    use crate::budget::{Budget, Job, in_order};
    use std::sync::atomic::{AtomicBool, Ordering};

    Python::initialize();
    let settled = AtomicBool::new(false);
    let results = Python::attach(|py| {
        let jobs: Vec<Job<'_, (bool, bool)>> = vec![
            // The preferred alternative finishes last and is never cut short.
            Box::new(|budget| {
                while !settled.load(Ordering::SeqCst) {
                    std::thread::sleep(std::time::Duration::from_millis(1));
                }
                std::thread::sleep(std::time::Duration::from_millis(20));
                (false, budget.expired())
            }),
            Box::new(|budget| {
                settled.store(true, Ordering::SeqCst);
                (true, budget.expired())
            }),
            Box::new(|budget| (false, outlasted(budget))),
        ];
        in_order(py, &Budget::start(None), jobs, |(settles, _)| {
            settles.then_some(0.)
        })
    });
    assert_eq!(results, [(false, false), (true, false), (false, true)]);
}

#[test]
fn pooled_alternatives_keep_their_order_and_end_the_later_ones() {
    use crate::budget::{Budget, in_order_pool};

    let budget = Budget::start(None);
    let squares = in_order_pool(&budget, (0..64).collect(), |i: usize, _| i * i, |_| None);
    assert!(
        squares
            .iter()
            .enumerate()
            .all(|(i, &square)| square == i * i)
    );
    // An alternative that settles the choice is never ended by a later one, and ends
    // the ones after it whether or not they had started.
    let ended = in_order_pool(
        &budget,
        (0..6).collect(),
        |i: usize, budget| match i {
            0 => {
                std::thread::sleep(std::time::Duration::from_millis(20));
                budget.expired()
            }
            1 => false,
            _ => outlasted(budget),
        },
        |&ended| (!ended).then_some(0.),
    );
    assert_eq!(ended, [false, false, true, true, true, true]);
    assert!(!budget.expired());
}

#[test]
fn nested_stops_end_with_their_outer_search() {
    use crate::budget::{Budget, with_search_stop};

    let outer = Budget::start(None).nested_stop();
    let inner = with_search_stop(outer.clone(), || Budget::start(None).nested_stop());
    let inner_budget = Budget::start(Some(60.)).with_stop(&inner);
    let outer_budget = Budget::start(None).with_stop(&outer);
    let probe = inner_budget.fraction(0.25);
    assert!(probe.remaining().is_some_and(|left| left <= 15.));
    inner.shorten(30.);
    // The stop stores whole nanoseconds, so the reading can round a hair above 30.
    assert!(
        inner_budget
            .remaining()
            .is_some_and(|left| left <= 30. + 1e-6)
    );
    assert_eq!(outer_budget.remaining(), None);
    outer.cancel();
    assert_eq!(inner_budget.check(), Err(Error::Timeout));
    assert_eq!(probe.check(), Err(Error::Timeout));
}

fn patch() -> adaptive::Input {
    (
        8,
        vec![
            [0., 0., 0.],
            [1., 0., 0.],
            [2., 0., 0.],
            [2., 1., 0.],
            [2., 2., 0.],
            [1., 2., 0.],
            [0., 2., 0.],
            [0., 1., 0.],
            [1.4, 0.7, 0.],
        ],
        vec![
            vec![0, 1, 8, 7],
            vec![1, 2, 3, 8],
            vec![8, 3, 4, 5],
            vec![7, 8, 5, 6],
        ],
    )
}

#[test]
fn generated_layouts_are_oriented_quad_disks() {
    for spec in [
        (2, 2, vec![], 0),
        (3, 1, vec![(0, 2, 0, 3)], 2),
        (5, 1, vec![(0, -2, 1, 3)], 0),
        (3, 2, vec![(0, 2, 0, 3), (1, -2, 1, 3)], 0),
    ] {
        let boundary =
            (2 * (spec.0 + spec.1) as i32 + spec.2.iter().map(|t| t.1).sum::<i32>()) as usize;
        let (_, _, _, uv, faces, start) = layout::generate(&spec, boundary, || Ok(())).unwrap();
        assert_eq!(start, spec.3);
        let mut edges = BTreeMap::<(usize, usize), Vec<(usize, usize)>>::new();
        for face in &faces {
            assert_eq!(face.len(), 4);
            let area: f64 = (0..4)
                .map(|i| {
                    let (a, b) = (face[i], face[(i + 1) % 4]);
                    edges.entry((a.min(b), a.max(b))).or_default().push((a, b));
                    uv[a][0] * uv[b][1] - uv[b][0] * uv[a][1]
                })
                .sum();
            assert!(area > 0.);
        }
        assert_eq!(uv.len() + faces.len(), edges.len() + 1);
        for ((a, b), uses) in edges {
            if uses.len() == 1 {
                assert!(a < boundary && b < boundary);
                assert!(b == a + 1 || (a == 0 && b == boundary - 1));
            } else {
                assert_eq!(uses.len(), 2);
                assert_eq!(uses[0], (uses[1].1, uses[1].0));
            }
        }
    }
}

#[test]
fn layouts_reject_invalid_dimensions_transitions_and_spans() {
    for (spec, boundary) in [
        ((0, 1, vec![], 0), 4),
        ((2, 2, vec![], 8), 8),
        ((2, 2, vec![], 0), 9),
        ((1, 1, vec![(0, -2, 0, 3)], 0), 4),
        ((3, 1, vec![(1, 2, 0, 3)], 0), 10),
        ((3, 1, vec![(0, 1, 0, 3)], 0), 9),
        ((3, 1, vec![(0, 2, 0, 3), (0, 2, 0, 3)], 0), 10),
        ((3, 1, vec![(0, 2, 0, 2)], 0), 10),
        ((3, 1, vec![(0, 2, 3, 3)], 0), 10),
    ] {
        assert!(matches!(
            layout::generate(&spec, boundary, || Ok(())),
            Err(Error::Invalid(_))
        ));
    }
    assert_eq!(
        layout::generate(&(2, 2, vec![], 0), 8, || Err(Error::Cancelled)),
        Err(Error::Cancelled)
    );
}

/// The queues' fitting: generated, positioned layouts keep their rim and relax the interior.
#[test]
fn fitting_preserves_boundary_and_solves_center() {
    let input = patch();
    let normal = [0., 0., 1.];
    let mut stream = adaptive::FitTrials::new(&input, normal, None, &|| Ok(())).unwrap();
    let mut trials = Vec::new();
    while let Some(trial) = stream.next(&|| Ok(())).unwrap() {
        trials.push(trial);
    }
    assert_eq!(trials.len(), 10);
    for points in &trials {
        assert_eq!(&points[..8], &input.1[..8]);
    }
    assert!(
        trials[0][8]
            .iter()
            .zip([1., 1., 0.])
            .all(|(a, b)| (a - b).abs() < 1e-6)
    );
    let layout = layout::generate(&(2, 2, vec![], 0), 8, || Ok(())).unwrap();
    let positioned = adaptive::position(&input.1[..8], &layout);
    assert_eq!(positioned.0, 8);
    assert_eq!(positioned.1.len(), 9);
    assert_eq!(positioned.2.len(), 4);
    assert_eq!(&positioned.1[..8], &input.1[..8]);
    assert!(
        adaptive::FitTrials::new(&positioned, normal, None, &|| Ok(()))
            .unwrap()
            .next(&|| Ok(()))
            .unwrap()
            .is_some()
    );
    assert!(matches!(
        adaptive::FitTrials::new(&input, normal, None, &|| Err(Error::Cancelled)),
        Err(Error::Cancelled)
    ));
}
