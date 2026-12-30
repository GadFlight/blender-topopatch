// SPDX-License-Identifier: CC0-1.0
//! One Smooth Path request as Python captured it: the selected path (unless Adjust Last
//! Operation retains it), the Control Points it starts from or is clamped to, and the
//! fitted, repaired path with its Control Point retries. Python Code Only makes the same
//! decisions in `open_path.SmoothPath.execute` and `open_path.smooth_path`.
use super::{RegionContext, paths, report};
use crate::{
    budget::Budget,
    errors::{Error, Fault},
    source_constraints::MapsInput,
};
use pyo3::prelude::*;

/// A Smooth Path request's path and fit. `chain` is the guide (a closed path repeats its
/// start) and `boundary` whether it is the border of selected faces; `controls` is the
/// Control Points the fit started from and `limit` the note when the request was clamped.
/// The fit is `finished`, with `used` the Control Points a retry settled on. `failure`
/// is the failure that ended the stage `stage` names.
#[derive(Default)]
pub(crate) struct SmoothedPath {
    pub chain: Vec<usize>,
    pub boundary: bool,
    pub controls: usize,
    pub limit: String,
    pub finished: Option<crate::path_finish::PathCompletion>,
    pub used: Option<usize>,
    pub stage: String,
    pub failure: Option<Fault>,
}

/// `SmoothedPath` as Python receives it, its failure an exception.
#[pyclass(name = "SmoothedPath", frozen, get_all, module = "_analysis")]
pub(crate) struct PathSmoothing {
    pub chain: Vec<usize>,
    pub boundary: bool,
    pub controls: usize,
    pub limit: String,
    pub finished: Option<Py<crate::path_finish::PathFinished>>,
    pub used: Option<usize>,
    pub stage: String,
    pub failure: Option<Py<PyAny>>,
}

crate::py_errors::traversed!(PathSmoothing: finished, failure);

impl<'py> IntoPyObject<'py> for SmoothedPath {
    type Target = PathSmoothing;
    type Output = Bound<'py, PathSmoothing>;
    type Error = PyErr;

    fn into_pyobject(self, py: Python<'py>) -> pyo3::PyResult<Self::Output> {
        let finished = self
            .finished
            .map(|finished| finished.into_pyobject(py).map(Bound::unbind))
            .transpose()?;
        Bound::new(
            py,
            PathSmoothing {
                chain: self.chain,
                boundary: self.boundary,
                controls: self.controls,
                limit: self.limit,
                finished,
                used: self.used,
                stage: self.stage,
                failure: self
                    .failure
                    .map(|fault| super::recovery::exception(py, fault)),
            },
        )
    }
}

/// A selected path: its vertex chain (a closed path repeats its start) and whether it is
/// the border of selected faces. Python passes `open_path.PathGuide` back by attribute.
#[derive(FromPyObject)]
pub(crate) struct PathGuide {
    pub chain: Vec<usize>,
    pub boundary: bool,
}

pub(crate) const SELECTING: &str = "finding selected paths";
pub(crate) const FITTING: &str = "fitting and repairing the path";

/// `open_path.max_controls`: the most Control Points a chain of this many entries supports.
fn max_controls(length: usize, closed: bool) -> i64 {
    length as i64 - if closed { 1 } else { 2 }
}

/// `open_path.default_controls`: the starting Control Points of a fresh request, growing
/// with the square root of the vertex count.
fn default_controls(length: usize, closed: bool) -> i64 {
    let vertices = if closed { length - 1 } else { length };
    let estimate = (vertices as f64).sqrt().round() as i64;
    let maximum = max_controls(length, closed);
    if closed {
        3.max(maximum.min(6.max(estimate)))
    } else {
        0.max(maximum.min(3.max(estimate)))
    }
}

/// A Smooth Path request; `maps` are the mirror maps, if the path keeps symmetry.
#[allow(clippy::too_many_arguments)]
pub(crate) fn smooth_path(
    ctx: &RegionContext,
    guide: Option<PathGuide>,
    controls: Option<usize>,
    even: bool,
    maps: Option<&MapsInput>,
    surrounding: usize,
    started: std::time::Instant,
    seconds: Option<f64>,
) -> Result<SmoothedPath, Fault> {
    if !crate::budget::valid_seconds(seconds) {
        return Err(Error::Invalid("Invalid Smooth Path request").into());
    }
    let budget = Budget::since(started, seconds);
    let PathGuide { chain, boundary } = match guide {
        Some(guide) => guide,
        None => match paths::path(ctx, &budget) {
            Ok(found) => found,
            Err(problem) => {
                return Ok(SmoothedPath {
                    stage: SELECTING.into(),
                    failure: Some(problem.into()),
                    ..SmoothedPath::default()
                });
            }
        },
    };
    if chain.len() < 2 {
        return Err(Error::Invalid("Invalid selected path").into());
    }
    let closed = chain.first() == chain.last();
    let requested = controls.map_or_else(|| default_controls(chain.len(), closed), |c| c as i64);
    let maximum = max_controls(chain.len(), closed);
    let (applied, limit) = if requested > maximum {
        (
            maximum,
            format!("This path supports at most {maximum} Control Points (requested {requested})."),
        )
    } else if closed && (requested == 1 || requested == 2) {
        (
            3,
            format!("This closed loop needs at least 3 Control Points (requested {requested})."),
        )
    } else {
        (requested, String::new())
    };
    let applied = applied.max(0) as usize;
    let outcome = fit_path(
        ctx,
        chain.clone(),
        applied,
        even,
        maps,
        surrounding,
        budget.remaining(),
    );
    let mut smoothed = SmoothedPath {
        chain,
        boundary,
        controls: applied,
        limit,
        ..SmoothedPath::default()
    };
    match outcome {
        Ok(FittedPath { finished, used }) => {
            smoothed.finished = Some(finished);
            smoothed.used = used;
        }
        Err(error) => {
            smoothed.stage = FITTING.into();
            smoothed.failure = Some(error);
        }
    }
    Ok(smoothed)
}

/// A completed path and, when the requested count failed, the Control Point count that fitted.
pub(crate) struct FittedPath {
    finished: crate::path_finish::PathCompletion,
    used: Option<usize>,
}

pub(crate) fn prepare_path(
    ctx: &RegionContext,
    chain: Vec<usize>,
    controls: usize,
    even: bool,
    maps: Option<&MapsInput>,
    seconds: Option<f64>,
) -> Result<crate::path_spline::PathShape, Fault> {
    if !crate::budget::valid_seconds(seconds) {
        return Err(Error::Invalid("Invalid fitted path budget").into());
    }
    let budget = Budget::start(seconds);
    let mut reflection = match maps {
        None => None,
        Some(maps) => {
            let maps = maps.clone().validated_for(ctx, &budget)?;
            let eligibility = ctx.eligibility(&budget)?;
            Some(crate::source_reflection::SourceReflection::from_validated(
                maps,
                eligibility.hidden,
                eligibility.open_rim,
                crate::reflection::MIRROR_DISTANCE,
            ))
        }
    };
    report(crate::path_spline::PathShape::prepare(
        ctx,
        chain,
        controls,
        even,
        reflection.as_mut(),
        &budget,
    ))
    .map_err(|mut error| {
        if let Some(v) = reflection.as_ref().and_then(|state| state.failed) {
            error.details().source_reflection_vertex = Some(v);
        }
        error
    })
}
#[allow(clippy::too_many_arguments)]
pub(crate) fn fit_path(
    ctx: &RegionContext,
    chain: Vec<usize>,
    controls: usize,
    even: bool,
    maps: Option<&MapsInput>,
    surrounding: usize,
    seconds: Option<f64>,
) -> Result<FittedPath, Fault> {
    if !crate::budget::valid_seconds(seconds) {
        return Err(Error::Invalid("Invalid fitted path budget").into());
    }
    let budget = Budget::start(seconds);
    let fit = |count| -> Result<_, Fault> {
        let shape = prepare_path(ctx, chain.clone(), count, even, maps, budget.remaining())?;
        crate::path_finish::complete(&shape, surrounding, budget.remaining())
    };
    let mut original = match fit(controls) {
        Ok(finished) => {
            return Ok(FittedPath {
                finished,
                used: None,
            });
        }
        Err(error) if error.is_solve() => error,
        Err(error) => return Err(error),
    };
    let details = original.details();
    let closed = chain.first() == chain.last();
    let maximum = chain.len().saturating_sub(if closed { 1 } else { 2 });
    let (retries, exhausted) = if details.spline_fit {
        let minimum = std::cmp::max(controls.saturating_sub(3), if closed { 3 } else { 1 });
        ((minimum..controls).rev().collect::<Vec<_>>(), false)
    } else if details.path_fit && controls != 0 {
        (
            (controls.saturating_add(1)..=maximum.min(controls.saturating_add(3))).collect(),
            controls >= maximum,
        )
    } else {
        return Err(original);
    };
    for &count in &retries {
        match fit(count) {
            Ok(finished) => {
                return Ok(FittedPath {
                    finished,
                    used: Some(count),
                });
            }
            Err(error) if error.is_refusal() => {}
            Err(error) => return Err(error),
        }
    }
    if !retries.is_empty() || exhausted {
        let extra = if exhausted {
            format!("This path already uses its maximum of {maximum} Control Points.")
        } else {
            let tried = retries
                .iter()
                .map(usize::to_string)
                .collect::<Vec<_>>()
                .join(", ");
            format!("Also tried Control Points {tried}.")
        };
        original.message = format!("{} {extra}", original.message).into();
    }
    Err(original)
}
