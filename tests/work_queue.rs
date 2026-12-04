//! Failure injection for native job ownership without a Blender/Python runtime.
use super::*;

#[test]
fn validated_quad_fit_keeps_only_the_first_accepted_trial() {
    let input = (
        4,
        vec![[0., 0., 0.], [1., 0., 0.], [1., 1., 0.], [0., 1., 0.]],
        vec![vec![0, 1, 2, 3]],
    );
    let raw = LayoutQueue::new(None, 1, false, false, vec![], 1e-5).unwrap();
    let checked = LayoutQueue::new(None, 1, true, true, vec![], 1e-5).unwrap();
    let all = fit_trials(&input, [0., 0., 1.], false, &raw.jobs.shared).unwrap();
    let first = fit_trials(&input, [0., 0., 1.], true, &checked.jobs.shared).unwrap();
    assert_eq!(all.len(), 10);
    assert_eq!(first, all[..1]);
    let mut lazy = FitTrials::new(&input, [0., 0., 1.], None, &|| Ok(())).unwrap();
    assert_eq!(lazy.next(&|| Ok(())).unwrap(), Some(all[0].clone()));
    assert_eq!(lazy.next(&|| Err(Error::Timeout)), Err(Error::Timeout));
}

#[test]
fn mirror_seam_admission_rejects_only_faces_straddling_the_plane() {
    Python::initialize();
    let rim = vec![[-1., 0., 0.], [0., -1., 0.], [1., 0., 0.], [0., 1., 0.]];
    let straddling = Expanded::mapped(4, rim.clone(), vec![vec![0, 1, 2, 3]]);
    let split = Expanded::mapped(4, rim.clone(), vec![vec![0, 1, 3], vec![1, 2, 3]]);
    assert!(!straddling.preserves_seam(vec![0], 1e-5).unwrap());
    assert!(split.preserves_seam(vec![0], 1e-5).unwrap());
    // Only the listed axes are checked: nothing here straddles the Z plane.
    assert!(straddling.preserves_seam(vec![2], 1e-5).unwrap());
    assert!(straddling.preserves_seam(vec![3], 1e-5).is_err());
    assert!(straddling.preserves_seam(vec![0], f64::NAN).is_err());
    // A goal carrying the rule refuses the same layout inside every search that maps through it.
    {
        let flat = || {
            crate::goal_projection::GoalProjection::new(
                rim.clone(),
                1.,
                vec![],
                1e-5,
                false,
                None,
                None,
                Some([0., 0., 1.]),
            )
            .unwrap()
        };
        let budget = Budget::start(None);
        let seamed = flat().with_seam(vec![0], 1e-5).unwrap();
        assert!(flat().mapped(&straddling, &budget).unwrap().is_some());
        assert!(seamed.mapped(&straddling, &budget).unwrap().is_none());
        assert!(seamed.mapped(&split, &budget).unwrap().is_some());
        assert!(flat().with_seam(vec![3], 1e-5).is_err());
    }
}
#[test]
fn rim_reflection_extends_only_through_matching_connectivity() {
    // Three quads in a strip around an eight-vertex rim, with no interior vertex.
    let faces = vec![vec![0, 1, 2, 3], vec![0, 3, 4, 7], vec![4, 5, 6, 7]];
    let extends = |rim: [usize; 8]| crate::reflection::extends(&rim, 8, &faces);
    // Reflecting across the strip's short axis maps each quad to a quad.
    assert!(extends([3, 2, 1, 0, 7, 6, 5, 4]));
    // The rim also reflects through its first edge, but that sends a quad's corners to
    // four vertices no quad joins.
    assert!(!extends([1, 0, 7, 6, 5, 4, 3, 2]));
    // A half turn keeps the rim's direction and maps the end quads to each other.
    assert!(extends([4, 5, 6, 7, 0, 1, 2, 3]));
    assert!(!extends([2, 3, 4, 5, 6, 7, 0, 1]));
    // A layout the walk cannot judge is left to the fitted reflection test.
    assert!(crate::reflection::extends(&[1, 0, 2], 3, &[vec![0, 1, 2]]));
}
pub(crate) fn inject(queue: &mut LayoutQueue, result: Result<Built, Error>) -> PyResult<usize> {
    queue.jobs.submit(move |_| result)
}

#[test]
fn first_valid_fitting_geometry_is_selected_without_exporting_rejected_trials() {
    Python::initialize();
    Python::attach(|py| {
        let points = vec![[0., 0., 0.], [1., 0., 0.], [1., 1., 0.], [0., 1., 0.]];
        let faces = vec![vec![0, 1, 2, 3]];
        let bad = vec![points[0], points[2], points[1], points[3]];
        let fitted = Fitted::from((points.clone(), faces.clone(), vec![bad, points.clone()]));
        let (supported, result) = fitted
            .validated_geometry(py, [0., 0., 1.], vec![], 1e-5, None)
            .unwrap();
        assert!(supported);
        assert_eq!(result, Some((points, faces)));
        assert_eq!(
            fitted
                .validated_geometry(py, [0., 0., -1.], vec![], 1e-5, None)
                .unwrap(),
            (true, None)
        );
        let expired = fitted
            .validated_geometry(py, [0., 0., 1.], vec![], 1e-5, Some(0.))
            .unwrap_err();
        assert!(expired.is_instance_of::<pyo3::exceptions::PyTimeoutError>(py));
    });
}

fn receive(queue: &LayoutQueue) -> Message {
    queue
        .jobs
        .receiver
        .lock()
        .unwrap()
        .recv_timeout(Duration::from_secs(5))
        .expect("job hung")
}

#[test]
fn rejected_batches_preserve_failed_completion_and_admission() {
    let mut queue = LayoutQueue::new(None, 4, false, false, vec![], 1e-5).unwrap();
    let first = queue.jobs.submit(|_| Ok((vec![], vec![], vec![]))).unwrap();
    let failed = queue
        .jobs
        .submit(|_| Err(Error::Solve("injected", 0)))
        .unwrap();
    idle(&queue);
    let (discarded, ready) = queue.valid_batch().unwrap();
    assert_eq!(discarded, vec![first]);
    assert!(ready.is_none());
    assert_eq!(
        queue.valid_batch().unwrap_err(),
        (Some(failed), Error::Solve("injected", 0))
    );
    assert!(queue.jobs.pending.is_empty());
}

#[test]
fn worker_rejects_asymmetric_trials_before_python_delivery() {
    for (left, expected) in [(0., false), (-1., true)] {
        let mut queue = LayoutQueue::new(None, 4, true, true, vec![1], 1e-5).unwrap();
        let points = vec![[left, 0., 0.], [1., 0., 0.], [1., 1., 0.], [left, 1., 0.]];
        let context = queue.add_context(points.clone(), [0., 0., 1.]).unwrap();
        let job = queue
            .submit_fit(context, points, vec![vec![0, 1, 2, 3]])
            .unwrap();
        let (id, result) = receive(&queue);
        assert_eq!(id, job);
        assert_eq!(!result.unwrap().2.is_empty(), expected);
        idle(&queue);
    }
}

fn idle(queue: &LayoutQueue) {
    let active = queue.jobs.shared.active.lock().unwrap();
    let (active, timeout) = queue
        .jobs
        .shared
        .done
        .wait_timeout_while(active, Duration::from_secs(5), |n| *n != 0)
        .unwrap();
    assert!(!timeout.timed_out(), "job completion leaked");
    assert_eq!(*active, 0);
}

#[test]
fn panics_and_errors_release_admission() {
    let queue = LayoutQueue::new(None, 64, false, false, vec![], 1e-5).unwrap();
    for id in 0..64 {
        Job::new(queue.jobs.shared.clone(), id).launch(move |_| {
            if id % 2 == 0 {
                panic!("injected worker failure");
            }
            Err(Error::Invalid("injected invalid layout"))
        });
    }
    let mut received = BTreeSet::new();
    for _ in 0..64 {
        let (id, result) = receive(&queue);
        assert!(received.insert(id), "duplicate completion");
        assert_eq!(
            result.unwrap_err(),
            if id % 2 == 0 {
                Error::Panicked
            } else {
                Error::Invalid("injected invalid layout")
            }
        );
    }
    idle(&queue);
}

#[test]
fn abandoned_job_completes_and_failed_handoff_is_caught() {
    let queue = LayoutQueue::new(None, 4, false, false, vec![], 1e-5).unwrap();
    drop(Job::new(queue.jobs.shared.clone(), 0));
    assert_eq!(receive(&queue).1.unwrap_err(), Error::Panicked);
    // Invalid input deliberately panics inside fitting after a successful handoff.
    Job::new(queue.jobs.shared.clone(), 1)
        .launch(|_| Ok(Next::Fit((4, vec![], vec![]), [0., 0., 1.], false)));
    assert_eq!(receive(&queue).1.unwrap_err(), Error::Panicked);
    idle(&queue);
}

#[test]
fn cancellation_during_handoff_releases_every_job() {
    for _ in 0..16 {
        let queue = LayoutQueue::new(None, 64, false, false, vec![], 1e-5).unwrap();
        let (started, generation) = mpsc::channel();
        let (release, cancelled) = mpsc::channel();
        Job::new(queue.jobs.shared.clone(), 0).launch(move |_| {
            started.send(()).unwrap();
            cancelled
                .recv_timeout(Duration::from_secs(5))
                .expect("test did not release generation");
            Ok(Next::Fit(
                (4, vec![[0.; 3]; 4], vec![vec![0, 1, 2, 3]]),
                [0., 0., 1.],
                false,
            ))
        });
        generation
            .recv_timeout(Duration::from_secs(5))
            .expect("generation did not start");
        queue.jobs.shared.cancelled.store(true, Ordering::Relaxed);
        release.send(()).unwrap();
        assert_eq!(receive(&queue).1.unwrap_err(), Error::Cancelled);
        idle(&queue);
    }
}

#[test]
fn ready_retrieval_bypasses_an_unfinished_earlier_job() {
    let mut queue = LayoutQueue::new(None, 4, false, false, vec![], 1e-5).unwrap();
    let earlier = Job::new(queue.jobs.shared.clone(), 0);
    queue.jobs.pending.extend([0, 1]);
    Job::new(queue.jobs.shared.clone(), 1).complete(Ok((vec![[1.; 3]], vec![], vec![])));
    let (id, built) = queue.jobs.receive().unwrap();
    assert_eq!(id, 1);
    assert_eq!(built.unwrap().0, vec![[1.; 3]]);
    assert!(queue.jobs.pending.contains(&0));
    earlier.complete(Ok((vec![[0.; 3]], vec![], vec![])));
    assert_eq!(queue.jobs.receive().unwrap().0, 0);
    assert!(queue.jobs.pending.is_empty());
    idle(&queue);
}

#[test]
fn ready_retrieval_ignores_withdrawn_completions() {
    let mut queue = LayoutQueue::new(None, 4, false, false, vec![], 1e-5).unwrap();
    queue.jobs.pending.insert(1);
    Job::new(queue.jobs.shared.clone(), 0).complete(Ok((vec![], vec![], vec![])));
    Job::new(queue.jobs.shared.clone(), 1).complete(Ok((vec![], vec![], vec![])));
    assert_eq!(queue.jobs.receive().unwrap().0, 1);
    assert!(queue.jobs.pending.is_empty());
    idle(&queue);
}

#[test]
fn typed_queue_contains_panics_and_preserves_full_precision() {
    let mut queue = Queue::<Vec<f64>>::new(None, 4).unwrap();
    let failed = queue
        .submit(|_| panic!("injected generic worker failure"))
        .unwrap();
    assert!(matches!(
        queue.receive(),
        Ok((id, Err(Error::Panicked))) if id == failed
    ));
    let value = 1.123456789012345_f64;
    let id = queue.submit(move |_| Ok(vec![value])).unwrap();
    let (received, values) = queue.receive().unwrap();
    assert_eq!(received, id);
    assert_eq!(values.unwrap()[0].to_bits(), value.to_bits());
    queue.close();
    assert_eq!(queue.active_jobs(), 0);
}

#[test]
fn numerical_failure_keeps_its_id_and_does_not_abort_other_completions() {
    let mut queue = Queue::<usize>::new(None, 4).unwrap();
    let bad = queue
        .submit(|_| Err(Error::Solve("arbitrary wording", 0)))
        .unwrap();
    let good = queue.submit(|_| Ok(42)).unwrap();
    let mut completed = [queue.receive().unwrap(), queue.receive().unwrap()];
    completed.sort_by_key(|(id, _)| *id);
    assert_eq!(
        completed,
        [
            (bad, Err(Error::Solve("arbitrary wording", 0))),
            (good, Ok(42))
        ]
    );
    queue.close();
    assert_eq!(queue.active_jobs(), 0);
}
#[test]
fn flat_completion_selects_a_valid_quad_diagonal_before_refusing() {
    let points = vec![
        [1.6800001, 1.6799996, 0.],
        [1.3066666, 1.6799996, 0.],
        [0.93333304, 1.6799996, 0.],
        [1.123443, 1.350197, 0.],
    ];
    let candidate = super::Expanded::mapped(3, points.clone(), vec![vec![0, 1, 2, 3]]);
    let finished = candidate
        .finished_flat(
            &points[..3],
            [0., 0., 0.99999994],
            &crate::budget::Budget::start(None),
        )
        .unwrap()
        .expect("the other quad diagonal is valid");
    assert_eq!(finished.input.1, points);
    assert_eq!(finished.input.2, vec![vec![1, 2, 3, 0]]);
    assert!(crate::face_checks::valid_indexed(
        &finished.input.1,
        &finished.input.2[0]
    ));
    let crossed = super::Expanded::mapped(
        4,
        vec![[0., 0., 0.], [1., 1., 0.], [0., 1., 0.], [1., 0., 0.]],
        vec![vec![0, 1, 2, 3]],
    );
    assert!(
        crossed
            .finished_flat(
                &crossed.input.1,
                [0., 0., 1.],
                &crate::budget::Budget::start(None)
            )
            .unwrap()
            .is_none()
    );
}

#[test]
fn retained_reflections_cache_only_immutable_input_and_policy() {
    let points = vec![[-1., -1., 0.], [1., -1., 0.], [1., 1., 0.], [-1., 1., 0.]];
    let candidate = Expanded::mapped(4, points.clone(), vec![vec![0, 1, 2, 3]]);
    let budget = crate::budget::Budget::start(None);
    let first = candidate
        .reflection_maps(&[1], 2e-5, &budget)
        .unwrap()
        .unwrap();
    let second = candidate
        .clone()
        .reflection_maps(&[1], 2e-5, &budget)
        .unwrap()
        .unwrap();
    assert!(Arc::ptr_eq(&first, &second));
    let other = candidate
        .reflection_maps(&[2], 2e-5, &budget)
        .unwrap()
        .unwrap();
    assert_ne!(*first, *other);
    let changed = Expanded::mapped(4, points, vec![vec![0, 1, 2]]);
    assert!(
        changed
            .reflection_maps(&[1], 2e-5, &budget)
            .unwrap()
            .is_none()
    );
    assert!(
        candidate
            .reflection_maps(&[1], 2e-5, &crate::budget::Budget::start(Some(0.)))
            .is_err()
    );
    let duplicate = Expanded::mapped(4, vec![[0.; 3]; 4], vec![vec![0, 1, 2, 3]]);
    assert!(
        duplicate
            .reflection_maps(&[1], 2e-5, &budget)
            .unwrap()
            .is_none()
    );
    assert!(
        duplicate
            .reflection_maps(&[1], 2e-5, &budget)
            .unwrap()
            .is_none()
    );
}
