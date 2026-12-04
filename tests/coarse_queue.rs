//! Native coarse scheduler failures, delivery acknowledgment and cancellation ownership.
use super::*;
use crate::work_queue::tests::inject;

fn queue(py: Python<'_>, levels: Vec<usize>) -> CoarseQueue {
    let boundary = vec![
        [-1., -1., 0.],
        [0., -1., 0.],
        [1., -1., 0.],
        [1., 0., 0.],
        [1., 1., 0.],
        [0., 1., 0.],
        [-1., 1., 0.],
        [-1., 0., 0.],
    ];
    CoarseQueue::new(
        py,
        boundary,
        [0., 0., 1.],
        (BTreeMap::new(), vec![], vec![]),
        levels,
        vec![],
        1e-5,
        None,
        true,
        Some(4),
    )
    .unwrap()
}

#[test]
fn failed_completions_are_consumed_natively_without_losing_the_next_candidate() {
    Python::initialize();
    Python::attach(|py| {
        for failure in [
            Err(Error::Solve("injected solve failure", 0)),
            Ok((vec![], vec![], vec![])),
        ] {
            let mut q = queue(py, vec![2]);
            q.order.clear();
            let bad = inject(&mut q.queue, failure).unwrap();
            let context = q.sources[0].context.unwrap();
            let good = q.queue.submit_coarse(context).unwrap().unwrap();
            q.pending.insert(bad, (0, false));
            q.pending.insert(good, (0, false));
            let (source, level, candidate, refined) = q.take_ready(py).unwrap().unwrap();
            assert_eq!((source, level, refined), (0, 2, false));
            assert!(candidate.valid());
            q.accept(source, vec![0.], false).unwrap();
            assert!(q.take_ready(py).unwrap().is_none());
            // Either worker may finish first; draining consumes the failed task too.
            assert_eq!(q.completed, 2);
            assert_eq!(q.sources[0].examined, 2);
            q.close(py);
            assert_eq!(q.active_jobs(), 0);
        }
    });
}

#[test]
fn level_completion_and_delivery_acknowledgment_keep_owned_results_alive() {
    Python::initialize();
    Python::attach(|py| {
        let mut q = queue(py, vec![3, 2]);
        let mut levels = BTreeSet::new();
        let mut retained = Vec::new();
        while let Some((source, level, candidate, _)) = q.take_ready(py).unwrap() {
            assert!(
                q.take_ready(py).is_err(),
                "unacknowledged result was overwritten"
            );
            assert!(q.accept(source + 100, vec![], true).is_err());
            levels.insert(level);
            q.accept(source, vec![0.], true).unwrap();
            retained.push(candidate);
        }
        assert_eq!(levels, BTreeSet::from([2, 3]));
        q.close(py);
        q.close(py);
        assert_eq!(q.active_jobs(), 0);
        assert!(q.take_ready(py).is_err());
        assert!(
            retained
                .iter()
                .all(|candidate| candidate.input.1.len() == 9)
        );
    });
}

#[test]
fn unexpected_worker_failure_stops_and_joins_instead_of_skipping_the_defect() {
    Python::initialize();
    Python::attach(|py| {
        let mut q = queue(py, vec![2]);
        q.order.clear();
        let bad = inject(&mut q.queue, Err(Error::Panicked)).unwrap();
        q.pending.insert(bad, (0, false));
        let error = q.take_ready(py).err().expect("worker defect was swallowed");
        assert!(error.is_instance_of::<crate::errors::EngineError>(py));
        q.close(py);
        assert_eq!(q.active_jobs(), 0);
    });
}

#[test]
fn countdown_shares_the_full_boundary_and_outside_but_has_independent_cancellation() {
    Python::initialize();
    Python::attach(|py| {
        let mut factory = queue(py, vec![]);
        let (boundary, _, outside) = factory.queue.shared_context(factory.full).unwrap();
        let mut first = factory
            .for_levels(py, vec![3], None, true, Some(4))
            .unwrap();
        let (a, _, flow) = first.queue.shared_context(first.full).unwrap();
        assert!(Arc::ptr_eq(&boundary, &a));
        assert!(Arc::ptr_eq(&outside, &flow));
        let (source, _, _, _) = first.take_ready(py).unwrap().unwrap();
        first.accept(source, vec![0.], false).unwrap();
        first.close(py);
        assert_eq!(first.active_jobs(), 0);
        let mut second = factory
            .for_levels(py, vec![2], None, true, Some(4))
            .unwrap();
        let (b, _, flow) = second.queue.shared_context(second.full).unwrap();
        assert!(Arc::ptr_eq(&boundary, &b));
        assert!(Arc::ptr_eq(&outside, &flow));
        factory.close(py);
        assert!(second.take_ready(py).unwrap().is_some());
        second.close(py);
        assert_eq!(second.active_jobs(), 0);
    });
}
