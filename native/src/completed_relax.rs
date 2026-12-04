//! Retain completed physical candidates through source-surface relaxation.
use crate::{
    adaptive::Input,
    budget::{Budget, valid_seconds},
    errors::Error,
    work_queue::Expanded,
};
use pyo3::prelude::*;
use std::collections::BTreeSet;

pub(crate) fn run(
    candidate: &Expanded,
    py: Python<'_>,
    masks: Vec<u8>,
    tolerance: f64,
    seconds: Option<f64>,
) -> PyResult<(bool, Option<Expanded>)> {
    if !valid_seconds(seconds) || !tolerance.is_finite() || tolerance < 0. {
        return Err(Error::Invalid("Invalid completed relaxation budget").into());
    }
    let budget = Budget::start(seconds);
    py.detach(|| run_owned(candidate, &masks, tolerance, &budget))
        .map_err(Into::into)
}

pub(crate) fn run_owned(
    candidate: &Expanded,
    masks: &[u8],
    tolerance: f64,
    budget: &Budget,
) -> Result<(bool, Option<Expanded>), Error> {
    let count = candidate.input.0;
    if !candidate.valid()
        || count < 3
        || count > candidate.input.1.len()
        || masks.iter().any(|&mask| !(1..=7).contains(&mask))
        || masks.iter().copied().collect::<BTreeSet<_>>().len() != masks.len()
    {
        return Err(Error::Invalid("Invalid completed relaxation input"));
    }
    if candidate
        .input
        .2
        .iter()
        .flatten()
        .copied()
        .collect::<BTreeSet<_>>()
        .len()
        != candidate.input.1.len()
    {
        return Ok((false, None));
    }
    if count == candidate.input.1.len() {
        return unchanged(&candidate.input, masks, tolerance, budget).map(|result| (true, result));
    }
    crate::physical_relax::run(candidate, masks, tolerance, &[], budget)
        .map(|result| (true, result.ok()))
}

fn unchanged(
    input: &Input,
    masks: &[u8],
    tolerance: f64,
    budget: &Budget,
) -> Result<Option<Expanded>, Error> {
    // A mapped surface may turn beyond the rim plane. Its zero relaxation step
    // must pass physical publication checks, not a new planar-facing requirement.
    let (_, faces) =
        crate::validation::checked_faces_owned(&input.1, input.2.clone(), None, budget)?;
    let Some(faces) = faces else {
        return Ok(None);
    };
    let base = Expanded::mapped(input.0, input.1.clone(), faces);
    if base.reflection_maps(masks, tolerance, budget)?.is_none() {
        return Ok(None);
    }
    Ok(Some(base))
}

#[cfg(test)]
#[path = "../../tests/completed_relax.rs"]
mod tests;
