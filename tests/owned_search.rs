// SPDX-License-Identifier: CC0-1.0
//! Controlled stopping of retained family work, without wall-clock timing races.
use crate::{errors::Error, search_boundary::SearchBoundary};
use pyo3::prelude::*;

#[test]
fn structured_fits_share_partition_queue_and_are_not_repeated() {
    Python::initialize();
    Python::attach(|py| {
        let boundary = boundary_with(8);
        let mut queue = boundary
            .queue(py, [0., 0., 1.], None, Vec::new(), 1e-5)
            .unwrap();
        let plan = boundary.plan(py, &queue).unwrap();

        let mut search = super::Search {
            previews: Vec::new(),
            best: None,
            goal: None,
            outside: boundary.flow.clone(),
        };
        let portfolio = queue
            .run_plan_observed(py, &plan, Some(&boundary), &mut |label, candidate, rank| {
                search
                    .assess(
                        py,
                        candidate.clone(),
                        |_| Ok(rank),
                        label,
                        &crate::budget::Budget::start(None),
                    )
                    .map(|_| ())
            })
            .unwrap();
        queue.close(py);
        search.add(&portfolio);
        assert!(search.best.is_some());
        let indices: Vec<_> = search
            .previews
            .iter()
            .enumerate()
            .filter_map(|(index, preview)| (preview.label == "sector fan").then_some(index))
            .collect();
        assert!(!indices.is_empty());
        assert!(
            indices
                .iter()
                .all(|&index| search.previews[index].attempted)
        );
        // A second comparison needs no fitting work, even after the fitting budget expires.
        search
            .fit(
                py,
                &portfolio,
                &indices,
                (&[], 1e-5),
                &crate::budget::Budget::start(Some(0.)),
                false,
            )
            .unwrap();
    });
}

fn boundary() -> SearchBoundary {
    boundary_with(32)
}
fn boundary_with(count: usize) -> SearchBoundary {
    let points = (0..count)
        .map(|i| {
            let angle = i as f64 * std::f64::consts::TAU / count as f64;
            (angle.cos(), angle.sin(), 0.)
        })
        .collect();
    SearchBoundary::new((
        points,
        vec![1; count],
        vec![3; count],
        false,
        true,
        Vec::new(),
        Vec::new(),
        Vec::new(),
        Vec::new(),
    ))
}

#[test]
fn observed_plan_preserves_completed_fits_when_projection_stops() {
    Python::initialize();
    Python::attach(|py| {
        let boundary = boundary();
        let mut queue = boundary
            .queue(py, [0., 0., 1.], None, Vec::new(), 1e-5)
            .unwrap();
        let plan = boundary.plan(py, &queue).unwrap();
        let mut completed = 0;
        let portfolio = queue
            .run_plan_observed(py, &plan, None, &mut |_, _, _| {
                completed += 1;
                if completed == 2 {
                    Err(Error::Timeout.into())
                } else {
                    Ok(())
                }
            })
            .unwrap();
        queue.close(py);
        assert_eq!(completed, 2);
        assert!(portfolio.limited());
        assert_eq!(
            portfolio
                .rows()
                .iter()
                .filter(|row| row.4.is_some())
                .count(),
            1
        );
    });
}

/// The irregular 26-point ring, optionally reflected in x, reversed and started elsewhere.
fn irregular(mirrored: bool, start: usize) -> SearchBoundary {
    let count = 26;
    let mut points: Vec<_> = (0..count)
        .map(|i| {
            let angle = i as f64 * std::f64::consts::TAU / count as f64;
            let radius = 1. + 0.18 * (3. * angle).sin() + 0.07 * (5. * angle + 0.4).cos();
            let x = 1.3 * radius * angle.cos();
            (if mirrored { -x } else { x }, radius * angle.sin(), 0.)
        })
        .collect();
    if mirrored {
        points.reverse();
    }
    points.rotate_left(start);
    SearchBoundary::new((
        points,
        vec![1; count],
        vec![3; count],
        false,
        true,
        Vec::new(),
        Vec::new(),
        Vec::new(),
        Vec::new(),
    ))
}

/// The chosen layout as reflection-normalized interior points and its face count.
fn chosen(py: Python<'_>, boundary: &SearchBoundary, mirrored: bool) -> (usize, Vec<[i64; 2]>) {
    let (candidate, _, _, limited, _) = super::run(
        boundary,
        py,
        [0., 0., 1.],
        Vec::new(),
        1e-5,
        None,
        false,
        None,
    )
    .unwrap()
    .unwrap();
    assert!(!limited);
    let (border, points, faces) = &*candidate.input;
    let mut inner: Vec<_> = points[*border..]
        .iter()
        .map(|p| {
            let x = if mirrored { -p[0] } else { p[0] };
            [(x * 1e4).round() as i64, (p[1] * 1e4).round() as i64]
        })
        .collect();
    inner.sort();
    (faces.len(), inner)
}

#[test]
fn search_is_independent_of_ring_direction_and_start() {
    Python::initialize();
    Python::attach(|py| {
        let reference = chosen(py, &irregular(false, 0), false);
        for _ in 0..3 {
            assert_eq!(chosen(py, &irregular(false, 0), false), reference);
        }
        for start in [0, 7] {
            assert_eq!(chosen(py, &irregular(true, start), true), reference);
        }
        assert_eq!(chosen(py, &irregular(false, 11), false), reference);
    });
}

#[test]
fn observed_plan_does_not_hide_unexpected_projection_errors() {
    Python::initialize();
    Python::attach(|py| {
        let boundary = boundary();
        let mut queue = boundary
            .queue(py, [0., 0., 1.], None, Vec::new(), 1e-5)
            .unwrap();
        let plan = boundary.plan(py, &queue).unwrap();
        let result = queue.run_plan_observed(py, &plan, None, &mut |_, _, _| {
            Err(Error::Invalid("Deliberate projection invariant failure").into())
        });
        queue.close(py);
        let error = match result {
            Err(error) => error,
            Ok(_) => panic!("Projection failure was hidden"),
        };
        assert!(
            error
                .to_string()
                .contains("Deliberate projection invariant failure")
        );
    });
}
