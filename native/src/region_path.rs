// SPDX-License-Identifier: CC0-1.0
//! One Smooth Path request as Python captured it: the selected path (unless Adjust Last
//! Operation retains it), the Control Points it starts from or is clamped to, and the
//! fitted, repaired path with its Control Point retries. Python Code Only makes the same
//! decisions in `open_path.SmoothPath.execute` and `open_path.smooth_path`.
use super::{RegionContext, paths, report};
use crate::{
    budget::Budget,
    errors::{Error, SolveError},
};
use pyo3::prelude::*;

/// A Smooth Path request's path and fit. `chain` is the guide (a closed path repeats its
/// start) and `boundary` whether it is the border of selected faces; `controls` is the
/// Control Points the fit started from and `limit` the note when the request was clamped.
/// The fit is `finished`, with `used` the Control Points a retry settled on. `failure`
/// is the exception that ended the stage `stage` names.
#[pyclass(frozen, get_all, module = "_analysis")]
#[derive(Default)]
pub(crate) struct SmoothedPath {
    pub chain: Vec<usize>,
    pub boundary: bool,
    pub controls: usize,
    pub limit: String,
    pub finished: Option<Py<crate::path_finish::PathFinished>>,
    pub used: Option<usize>,
    pub stage: String,
    pub failure: Option<Py<PyAny>>,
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

#[allow(clippy::too_many_arguments)]
pub(crate) fn smooth_path(
    ctx: &RegionContext,
    py: Python<'_>,
    guide: Option<(Vec<usize>, bool)>,
    controls: Option<usize>,
    even: bool,
    maps: &Bound<'_, PyAny>,
    surrounding: usize,
    seconds: Option<f64>,
) -> PyResult<SmoothedPath> {
    if !crate::budget::valid_seconds(seconds) {
        return Err(Error::Invalid("Invalid Smooth Path request").into());
    }
    let budget = Budget::start(seconds);
    let (chain, boundary) = match guide {
        Some(guide) => guide,
        None => match py.detach(|| paths::path(ctx, &budget)) {
            Ok(found) => found,
            Err(problem) => {
                return Ok(SmoothedPath {
                    stage: SELECTING.into(),
                    failure: Some(problem.exception(py).into_value(py).into_any()),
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
    let outcome = ctx.fit_path(
        py,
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
        Ok((finished, used)) => {
            smoothed.finished = Some(Py::new(py, finished)?);
            smoothed.used = used;
        }
        Err(error) => {
            smoothed.stage = FITTING.into();
            smoothed.failure = Some(error.into_value(py).into_any());
        }
    }
    Ok(smoothed)
}

impl RegionContext {
    pub(crate) fn prepare_path(
        &self,
        py: Python<'_>,
        chain: Vec<usize>,
        controls: usize,
        even: bool,
        maps: &Bound<'_, PyAny>,
        seconds: Option<f64>,
    ) -> PyResult<crate::path_spline::PathShape> {
        if !crate::budget::valid_seconds(seconds) {
            return Err(Error::Invalid("Invalid fitted path budget").into());
        }
        let budget = Budget::start(seconds);
        let mut reflection = if maps.is_none() {
            None
        } else {
            let maps = crate::source_constraints::read_maps(
                py,
                maps,
                &self.mesh.topology,
                self.flags.hidden_vertices.len(),
                &budget,
            )?;
            let eligibility = py.detach(|| self.eligibility(&budget))?;
            Some(crate::source_reflection::SourceReflection::from_validated(
                maps,
                eligibility.hidden,
                eligibility.open_rim,
                crate::reflection::MIRROR_DISTANCE,
            ))
        };
        let result = report(
            py,
            py.detach(|| {
                crate::path_spline::PathShape::prepare(
                    self,
                    chain,
                    controls,
                    even,
                    reflection.as_mut(),
                    &budget,
                )
            }),
        );
        result.inspect_err(|error| {
            if let Some(v) = reflection.as_ref().and_then(|state| state.failed) {
                crate::errors::failure(py, error)
                    .expect("exception attributes")
                    .source_reflection_vertex = Some(v);
            }
        })
    }
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn fit_path(
        &self,
        py: Python<'_>,
        chain: Vec<usize>,
        controls: usize,
        even: bool,
        maps: &Bound<'_, PyAny>,
        surrounding: usize,
        seconds: Option<f64>,
    ) -> PyResult<(crate::path_finish::PathFinished, Option<usize>)> {
        if !crate::budget::valid_seconds(seconds) {
            return Err(Error::Invalid("Invalid fitted path budget").into());
        }
        let budget = Budget::start(seconds);
        let fit = |count| {
            let shape =
                self.prepare_path(py, chain.clone(), count, even, maps, budget.remaining())?;
            crate::path_finish::complete(&shape, py, surrounding, budget.remaining())
        };
        let original = match fit(controls) {
            Ok(path) => return Ok((path, None)),
            Err(error) if error.is_instance_of::<SolveError>(py) => error,
            Err(error) => return Err(error),
        };
        let details = crate::errors::failure(py, &original)?;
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
        drop(details);
        for &count in &retries {
            match fit(count) {
                Ok(path) => return Ok((path, Some(count))),
                Err(error)
                    if error.is_instance_of::<SolveError>(py)
                        || error.is_instance_of::<crate::errors::ReflectionError>(py) => {}
                Err(error) => return Err(error),
            }
        }
        if !retries.is_empty() || exhausted {
            let value = original.value(py);
            let message = value.str()?.to_string();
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
            value.setattr("args", (format!("{message} {extra}"),))?;
        }
        Err(original)
    }
}
