// SPDX-License-Identifier: CC0-1.0
//! What is remembered about layouts: finished results, never ones cut short.
use _analysis::adaptive::Input;
use _analysis::budget::Budget;
use _analysis::errors::Error;
use _analysis::fill_options::Loops;
use _analysis::layout_checks::{InsetRequest, LayoutChecks, ResampledSources, Scoring};
use _analysis::row_source::Inset;
use _analysis::work_queue::Expanded;
use std::sync::Arc;

const REFUSAL: Error = Error::Solve {
    message: "Refused by this test.",
    reasons: 0,
};

fn square(height: f32) -> Expanded {
    let points = [[0., 0.], [1., 0.], [1., 1.], [0., 1.]];
    Expanded::mapped(
        4,
        points.map(|[x, y]| [x, y, height]).to_vec(),
        vec![vec![0, 1, 2, 3]],
    )
}

fn request() -> InsetRequest {
    InsetRequest {
        ring: vec![0, 1, 2, 3],
        grid: true,
        loops: Loops::Automatic,
        masks: Vec::new(),
        axes: Vec::new(),
        sweep: false,
        first_found: false,
        prefer_closer: false,
        scoring: Scoring::of(&Budget::start(None)),
        replaced: None,
    }
}

#[test]
fn a_gap_is_measured_once_for_equal_layouts() {
    let checks = LayoutChecks::default();
    assert_eq!(checks.gap(&square(0.), false, || Ok(1.)), Ok(1.));
    let again = checks.gap(&square(0.), false, || unreachable!("measured already"));
    assert_eq!(again, Ok(1.));
    // Another height, or another way to measure, is another question.
    assert_eq!(checks.gap(&square(1.), false, || Ok(2.)), Ok(2.));
    assert_eq!(checks.gap(&square(0.), true, || Ok(3.)), Ok(3.));
}

#[test]
fn a_check_that_ran_out_of_time_is_made_again() {
    let checks = LayoutChecks::default();
    let layout = square(0.);
    assert_eq!(
        checks.folded(&layout, || Err(Error::Timeout)),
        Err(Error::Timeout)
    );
    assert_eq!(checks.folded(&layout, || Ok(true)), Ok(true));
}

#[test]
fn an_inset_is_kept_only_when_it_finished_in_time() {
    let checks = LayoutChecks::default();
    let inset = |loops| {
        Ok(Inset {
            layout: square(0.),
            loops,
        })
    };
    let rings = |made: Result<Inset, Error>| made.map(|inset| inset.loops);
    // An expired search returns the best layout it had.
    let expired = Budget::start(Some(0.));
    let budget = Budget::start(None);
    assert_eq!(rings(checks.inset(request(), &expired, || inset(1))), Ok(1));
    assert_eq!(rings(checks.inset(request(), &budget, || inset(2))), Ok(2));
    assert_eq!(
        rings(checks.inset(request(), &budget, || unreachable!("made already"))),
        Ok(2)
    );
    // A refusal holds for every later attempt.
    let wider = InsetRequest {
        loops: Loops::Count(3),
        ..request()
    };
    assert_eq!(
        rings(checks.inset(wider.clone(), &budget, || Err(REFUSAL))),
        Err(REFUSAL)
    );
    assert_eq!(
        rings(checks.inset(wider, &budget, || inset(4))),
        Err(REFUSAL)
    );
}

#[test]
fn an_inset_is_made_again_for_other_scoring_settings() {
    let checks = LayoutChecks::default();
    let budget = Budget::start(None);
    let make = |scoring, loops| {
        let request = InsetRequest {
            scoring,
            ..request()
        };
        checks
            .inset(request, &budget, || {
                Ok(Inset {
                    layout: square(0.),
                    loops,
                })
            })
            .map(|inset| inset.loops)
    };
    let usual = Scoring::of(&budget);
    assert_eq!(make(usual.clone(), 1), Ok(1));
    let mut fan = Budget::start(None);
    fan.fan_requested = !budget.fan_requested;
    assert_eq!(make(Scoring::of(&fan), 2), Ok(2));
    // A retry with a tighter target names the user's own in its records.
    let mut retried = Budget::start(None);
    retried.retry_surface(budget.surface_tolerance);
    assert_eq!(make(Scoring::of(&retried), 3), Ok(3));
    let mut weights = usual.clone();
    weights.weights[0] ^= 1;
    assert_eq!(make(weights, 4), Ok(4));
    assert_eq!(make(usual, 5), Ok(1));
}

#[test]
fn equal_resampled_patches_share_one_source() {
    let sources = ResampledSources::default();
    let budget = Budget::start(None);
    let source = |height| {
        let layout = square(height);
        let Input { points, faces, .. } = layout.input.as_ref().clone();
        sources.source(4, points, faces, &budget).unwrap()
    };
    let first = source(0.);
    assert!(Arc::ptr_eq(&first, &source(0.)));
    assert!(!Arc::ptr_eq(&first, &source(1.)));
}
