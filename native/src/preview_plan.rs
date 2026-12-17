// SPDX-License-Identifier: CC0-1.0
//! Full-resolution partition descriptors, preview admission and deferred fits remain in Rust.
use crate::{
    adaptive::PreviewContext,
    errors::Error,
    flow::LayoutAssessment,
    layout::Spec,
    partition::Specs,
    work_queue::{Expanded, LayoutQueue},
};
use pyo3::prelude::*;
use std::{cmp::Ordering, collections::BTreeSet, sync::Arc};
#[derive(Default)]
pub(crate) struct Frontier {
    leaders: Vec<(usize, LayoutAssessment)>,
    flow: Vec<(usize, LayoutAssessment)>,
    ordinary: Option<(usize, LayoutAssessment)>,
    seen: BTreeSet<usize>,
}
/// The Adaptive layout order. The first entry is a continuous cost, so the other seven
/// (cell shape, unexited flows, windings, worst bend, pole count) decide only exact ties
/// and never trade against it; `quad_search.layout_rank` is the Python counterpart.
pub(crate) fn layout_rank((m, s): LayoutAssessment) -> [f64; 8] {
    [
        m.cost(Default::default()),
        s.0,
        s.1,
        (m.considered - m.exits) as f64 / m.considered.max(1) as f64,
        m.mean_winding,
        m.worst_winding,
        m.worst_bend,
        m.poles as f64,
    ]
}
pub(crate) fn flow_rank((m, _): LayoutAssessment) -> [f64; 5] {
    [
        -(m.exits as f64),
        m.worst_bend + 0.1 * m.length_quality,
        m.mean_bend,
        m.mean_winding,
        m.poles as f64,
    ]
}
/// Orders ranks lexicographically with a total order that sorts NaN last.
pub(crate) fn compare<const N: usize>(a: [f64; N], b: [f64; N]) -> Ordering {
    a.iter()
        .zip(b)
        .map(|(&a, b)| crate::vector::nan_last_cmp(a, b))
        .find(|&v| v != Ordering::Equal)
        .unwrap_or(Ordering::Equal)
}
impl Frontier {
    pub(crate) fn is_empty(&self) -> bool {
        self.seen.is_empty()
    }
    pub(crate) fn add(
        &mut self,
        index: usize,
        rank: LayoutAssessment,
        regular: bool,
    ) -> Result<bool, Error> {
        if !self.seen.insert(index) {
            return Err(Error::Invalid("Duplicate full-resolution preview"));
        }
        self.leaders.push((index, rank));
        self.leaders
            .sort_by(|a, b| compare(layout_rank(a.1), layout_rank(b.1)).then(a.0.cmp(&b.0)));
        self.leaders.truncate(12);
        self.flow.push((index, rank));
        self.flow
            .sort_by(|a, b| compare(flow_rank(a.1), flow_rank(b.1)).then(a.0.cmp(&b.0)));
        self.flow.truncate(12);
        let ordinary = regular
            && self.ordinary.is_none_or(|(_, old)| {
                compare(layout_rank(rank), layout_rank(old)) == Ordering::Less
            });
        if ordinary {
            self.ordinary = Some((index, rank))
        }
        Ok(self.leaders.iter().any(|p| p.0 == index)
            || self.flow.iter().any(|p| p.0 == index)
            || ordinary)
    }
}
pub(crate) struct FullPlan {
    pub(crate) source: Arc<PreviewContext>,
    pub(crate) initial: Vec<Spec>,
    deferred: Specs,
}
impl FullPlan {
    fn queue(
        &self,
        seconds: Option<f64>,
        masks: Vec<u8>,
        tolerance: f64,
        specs: Specs,
    ) -> PyResult<DeferredQueue> {
        let mut queue = LayoutQueue::new(seconds, 64, true, true, masks, tolerance)?;
        let context = queue.add_shared_context(
            self.source.ring.clone(),
            self.source.normal,
            self.source.flow.clone(),
        );
        Ok(DeferredQueue {
            queue,
            context,
            specs,
            pending: 0,
            generated: 0,
        })
    }
    pub(crate) fn prepare(
        source: Arc<PreviewContext>,
        valences: &[usize],
        check: &dyn Fn() -> Result<(), Error>,
    ) -> Result<Self, Error> {
        let (initial, deferred, _) = Specs::full_plan(&source.ring, valences, check)?;
        Ok(Self {
            source,
            initial,
            deferred,
        })
    }
}
impl FullPlan {
    pub(crate) fn deferred_queue(
        &self,
        seconds: Option<f64>,
        masks: Vec<u8>,
        tolerance: f64,
    ) -> PyResult<DeferredQueue> {
        self.queue(seconds, masks, tolerance, self.deferred.clone())
    }
    pub(crate) fn grid_queue(
        &self,
        seconds: Option<f64>,
        masks: Vec<u8>,
        tolerance: f64,
    ) -> PyResult<DeferredQueue> {
        self.queue(
            seconds,
            masks,
            tolerance,
            Specs::rectangles(self.source.ring.len()),
        )
    }
}
pub(crate) struct DeferredQueue {
    queue: LayoutQueue,
    context: usize,
    specs: Specs,
    pending: usize,
    generated: usize,
}
impl DeferredQueue {
    pub(crate) fn take_ready(&mut self, py: Python<'_>, admit: bool) -> PyResult<Option<Expanded>> {
        loop {
            while admit && self.pending < 64 {
                let Some(spec) = self.specs.next() else { break };
                self.queue.submit_layout(self.context, spec)?;
                self.pending += 1;
                self.generated += 1;
            }
            if self.pending == 0 {
                return Ok(None);
            }
            let (id, result) = self.queue.completed(py)?;
            self.pending -= 1;
            let fitted = match result {
                Ok(fitted) => fitted,
                Err(Error::Solve(..)) => continue,
                Err(error) => return Err(crate::errors::failed_job(py, id, error)),
            };
            if let Some(candidate) = self.queue.accepted_fit(self.context, &fitted)? {
                return Ok(Some(candidate));
            }
        }
    }
    pub(crate) fn close(&mut self, py: Python<'_>) {
        self.queue.close(py)
    }
}

impl FullPlan {
    pub(crate) fn poles_owned(
        source: Arc<PreviewContext>,
        counts: Vec<i32>,
        eligible: bool,
        chords: Vec<(usize, usize)>,
        budget: &crate::budget::Budget,
    ) -> Result<crate::adaptive::PreviewPortfolio, Error> {
        budget.check()?;
        let inputs = if eligible {
            crate::pole_grid::build(&source.ring, &counts, &chords, budget)?
        } else {
            Vec::new()
        };
        crate::adaptive::PreviewPortfolio::from_inputs(source.clone(), inputs, budget)
    }
    pub(crate) fn sectors_owned(
        source: Arc<PreviewContext>,
        budget: &crate::budget::Budget,
    ) -> Result<crate::adaptive::PreviewPortfolio, Error> {
        let inputs = crate::layout::sector_fans(&source.ring, &|| budget.check())?;
        crate::adaptive::PreviewPortfolio::from_inputs(source.clone(), inputs, budget)
    }
    pub(crate) fn clipped_owned(
        source: Arc<PreviewContext>,
        counts: Vec<i32>,
        eligible: bool,
        open_rim: bool,
        chords: Vec<(usize, usize)>,
        budget: &crate::budget::Budget,
    ) -> Result<Option<crate::adaptive::PreviewPortfolio>, Error> {
        let Some(input) =
            crate::clipped_grid::build(&source.ring, &counts, eligible, open_rim, &chords, budget)?
        else {
            return Ok(None);
        };
        crate::adaptive::PreviewPortfolio::single(source.clone(), input, budget).map(Some)
    }
}
