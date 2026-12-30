// SPDX-License-Identifier: CC0-1.0
//! Direct exported-path contracts, independent of a deployed Blender extension.
use _analysis::{errors::Error, layout};
use pyo3::prelude::*;
use std::collections::BTreeMap;

#[test]
fn checked_budget_preserves_unlimited_zero_and_invalid_values() {
    let start = std::time::Instant::now();
    let deadline = |seconds| _analysis::budget::deadline(start, seconds, "Invalid test budget");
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
    use _analysis::budget::{Budget, with_search_stop};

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
    use _analysis::budget::{Budget, Job, together};
    use std::sync::atomic::{AtomicBool, Ordering};

    Python::initialize();
    let finished = AtomicBool::new(false);
    let failed = std::panic::catch_unwind(|| {
        Python::attach(|py| {
            let jobs: Vec<Job<'_, ()>> = vec![
                Box::new(|_| panic!("failed search")),
                Box::new(|_| Python::attach(|_| finished.store(true, Ordering::SeqCst))),
            ];
            py.detach(|| together(&Budget::start(None), jobs, |_| false))
        })
    });
    assert!(failed.is_err());
    assert!(finished.load(Ordering::SeqCst));
}

#[test]
fn a_panicking_job_ends_its_unlimited_sibling() {
    use _analysis::budget::{Budget, Job, together};

    let failed = std::panic::catch_unwind(|| {
        let jobs: Vec<Job<'_, ()>> = vec![
            Box::new(|_| panic!("failed search")),
            Box::new(|budget| {
                while !budget.expired() {
                    std::thread::sleep(std::time::Duration::from_millis(1));
                }
            }),
        ];
        together(&Budget::start(None), jobs, |_| false)
    });
    assert!(failed.is_err());
}

/// Wait until the budget ends, and report whether it did.
fn outlasted(budget: &_analysis::budget::Budget) -> bool {
    let started = std::time::Instant::now();
    while !budget.expired() && started.elapsed().as_secs() < 30 {
        std::thread::sleep(std::time::Duration::from_millis(1));
    }
    budget.expired()
}

#[test]
fn a_settling_alternative_ends_only_the_ones_after_it() {
    use _analysis::budget::{Budget, Job, in_order};
    use std::sync::atomic::{AtomicBool, Ordering};

    let settled = AtomicBool::new(false);
    let results = {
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
        in_order(&Budget::start(None), jobs, |(settles, _)| {
            settles.then_some(0.)
        })
    };
    assert_eq!(results, [(false, false), (true, false), (false, true)]);
}

#[test]
fn pooled_alternatives_keep_their_order_and_end_the_later_ones() {
    use _analysis::budget::{Budget, in_order_pool};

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
    use _analysis::budget::{Budget, with_search_stop};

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

/// A template [`layout::Spec`] for the tables below.
fn spec(
    width: usize,
    height: usize,
    transitions: Vec<layout::Transition>,
    start: usize,
) -> layout::Spec {
    layout::Spec {
        width,
        height,
        transitions,
        start,
    }
}

/// A width change for the tables below.
fn step(row: usize, change: i32, offset: usize, span: usize) -> layout::Transition {
    layout::Transition {
        row,
        change,
        offset,
        span,
    }
}

#[test]
fn generated_layouts_are_oriented_quad_disks() {
    for spec in [
        spec(2, 2, vec![], 0),
        spec(3, 1, vec![step(0, 2, 0, 3)], 2),
        spec(5, 1, vec![step(0, -2, 1, 3)], 0),
        spec(3, 2, vec![step(0, 2, 0, 3), step(1, -2, 1, 3)], 0),
    ] {
        let boundary = (2 * (spec.width + spec.height) as i32
            + spec.transitions.iter().map(|t| t.change).sum::<i32>())
            as usize;
        let _analysis::adaptive::Layout {
            uv, faces, start, ..
        } = layout::generate(&spec, boundary, &|| Ok(())).unwrap();
        assert_eq!(start, spec.start);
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
        (spec(0, 1, vec![], 0), 4),
        (spec(2, 2, vec![], 8), 8),
        (spec(2, 2, vec![], 0), 9),
        (spec(1, 1, vec![step(0, -2, 0, 3)], 0), 4),
        (spec(3, 1, vec![step(1, 2, 0, 3)], 0), 10),
        (spec(3, 1, vec![step(0, 1, 0, 3)], 0), 9),
        (spec(3, 1, vec![step(0, 2, 0, 3), step(0, 2, 0, 3)], 0), 10),
        (spec(3, 1, vec![step(0, 2, 0, 2)], 0), 10),
        (spec(3, 1, vec![step(0, 2, 3, 3)], 0), 10),
    ] {
        assert!(matches!(
            layout::generate(&spec, boundary, &|| Ok(())),
            Err(Error::Invalid(_))
        ));
    }
    assert_eq!(
        layout::generate(
            &_analysis::layout::Spec {
                width: 2,
                height: 2,
                transitions: vec![],
                start: 0
            },
            8,
            &|| Err(Error::Cancelled)
        ),
        Err(Error::Cancelled)
    );
}
