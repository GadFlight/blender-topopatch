//! Parallel adaptive fits. Blender remains the final polygon/tessellation oracle.
use crate::Point;
use crate::errors::Error;
use crate::vector::{add, coons, scale};
use crate::vector::{cross, dot, orient, plane_basis, sub};
use crate::work_queue::{Expanded, Fitted, LayoutQueue, Queue};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use std::collections::{BTreeMap, BTreeSet};
use std::sync::Arc;
/// Index span reserved for each structured preview family after the planned previews.
const FAMILY_SPAN: usize = 1 << 24;

pub(crate) type Input = (usize, Vec<Point>, Vec<Vec<usize>>);
type Trials = Vec<Vec<Point>>;
pub(crate) type Layout = (usize, usize, usize, Vec<[f64; 2]>, Vec<Vec<usize>>, usize);
pub(crate) type Built = (Vec<Point>, Vec<Vec<usize>>, Trials);

#[pyclass(frozen)]
pub struct RankedPreview {
    input: Arc<Input>,
    rank: crate::flow::LayoutAssessment,
    planned: Option<(usize, bool)>,
    promising: bool,
}

#[pymethods]
impl RankedPreview {
    #[getter]
    fn label(&self) -> &'static str {
        if self.planned.is_some_and(|(_, regular)| regular) {
            "grid"
        } else {
            "transitions"
        }
    }
    #[getter]
    fn promising(&self) -> bool {
        self.promising
    }
    #[getter]
    fn score(&self) -> crate::flow::LayoutAssessment {
        self.rank
    }

    #[pyo3(signature=(index=0))]
    fn geometry(&self, index: usize) -> PyResult<crate::flow::Geometry> {
        if index != 0 {
            return Err(pyo3::exceptions::PyIndexError::new_err(
                "Preview index out of range",
            ));
        }
        Ok((
            self.input.1.iter().map(|p| p.map(f64::from)).collect(),
            self.input.2.clone(),
        ))
    }
}

pub(crate) struct PreviewContext {
    pub(crate) ring: Arc<Vec<Point>>,
    pub(crate) normal: Point,
    pub(crate) flow: Arc<crate::flow::OutsideContext>,
    pub(crate) mapping: Option<(crate::surface_coordinates::Chart, f32)>,
}

impl PreviewContext {
    fn rank_preview(
        &self,
        input: &Input,
        budget: &crate::budget::Budget,
        check: &(impl Fn() -> Result<(), Error> + Sync),
    ) -> Result<crate::flow::LayoutAssessment, Error> {
        let geometry = if let Some((chart, strength)) = &self.mapping {
            let Some((points, faces)) =
                chart.preview_checked(&input.1, &input.2, *strength, budget)?
            else {
                return Ok(crate::flow::unknown_rank(self.flow.2.len()));
            };
            (
                points.into_iter().map(|p| p.map(f64::from)).collect(),
                faces,
            )
        } else {
            (
                input.1.iter().map(|p| p.map(f64::from)).collect(),
                input.2.clone(),
            )
        };
        self.flow.rank(&geometry, check)
    }
}

use crate::flow::OutsideInput;

enum FullOutput {
    Preview(RankedPreview),
    Fit(Built),
    Family(
        &'static str,
        Option<PreviewPortfolio>,
        Option<(usize, Built)>,
    ),
}

/// Preview generation/ranking and promising fits share one bounded completion queue.
#[pyclass]
pub struct FullResolutionQueue {
    context: Arc<PreviewContext>,
    jobs: Queue<FullOutput>,
    screen: bool,
    owner: Arc<()>,
    frontier: crate::preview_plan::Frontier,
}

type PortfolioRow = (
    usize,
    crate::flow::LayoutAssessment,
    bool,
    bool,
    Option<(crate::work_queue::Expanded, crate::flow::LayoutAssessment)>,
);
#[pyclass(frozen)]
pub(crate) struct PreviewPortfolio {
    source: Arc<PreviewContext>,
    previews: BTreeMap<usize, RankedPreview>,
    attempted: BTreeSet<usize>,
    fits: BTreeMap<usize, (crate::work_queue::Expanded, crate::flow::LayoutAssessment)>,
    labels: BTreeMap<usize, &'static str>,
    limited: bool,
}
impl PreviewPortfolio {
    pub(crate) fn label(&self, index: usize) -> Option<&'static str> {
        self.labels.get(&index).copied()
    }

    pub(crate) fn input(&self, index: usize) -> Result<Arc<Input>, Error> {
        self.previews
            .get(&index)
            .map(|p| p.input.clone())
            .ok_or(Error::Invalid("Unknown portfolio fitting index"))
    }

    pub(crate) fn shared_fits(
        &self,
        inputs: Vec<(usize, Arc<Input>)>,
        seconds: Option<f64>,
        masks: Vec<u8>,
        tolerance: f64,
    ) -> PyResult<PreviewFits> {
        let mut queue = LayoutQueue::new(seconds, 64, true, true, masks, tolerance)?;
        let context = queue.add_shared_context(
            self.source.ring.clone(),
            self.source.normal,
            self.source.flow.clone(),
        );
        Ok(PreviewFits {
            source: self.source.clone(),
            queue,
            context,
            inputs: inputs.into_iter(),
            pending: BTreeMap::new(),
        })
    }
    pub(crate) fn single(
        source: Arc<PreviewContext>,
        input: Input,
        budget: &crate::budget::Budget,
    ) -> Result<Self, Error> {
        Self::from_inputs(source, vec![input], budget)
    }

    pub(crate) fn from_inputs(
        source: Arc<PreviewContext>,
        inputs: Vec<Input>,
        budget: &crate::budget::Budget,
    ) -> Result<Self, Error> {
        let mut previews = BTreeMap::new();
        for (index, input) in inputs.into_iter().enumerate() {
            budget.check()?;
            let rank = source.rank_preview(&input, budget, &|| budget.check())?;
            previews.insert(
                index,
                RankedPreview {
                    input: Arc::new(input),
                    rank,
                    planned: None,
                    promising: false,
                },
            );
        }
        Ok(Self {
            source,
            previews,
            attempted: BTreeSet::new(),
            fits: BTreeMap::new(),
            labels: BTreeMap::new(),
            limited: false,
        })
    }
}
#[pymethods]
impl PreviewPortfolio {
    pub(crate) fn fit_queue(
        &self,
        indices: Vec<usize>,
        seconds: Option<f64>,
        masks: Vec<u8>,
        tolerance: f64,
    ) -> PyResult<PreviewFits> {
        if indices.iter().collect::<BTreeSet<_>>().len() != indices.len() {
            return Err(Error::Invalid("Repeated portfolio fitting index").into());
        }
        let inputs = indices
            .into_iter()
            .map(|i| self.input(i).map(|input| (i, input)))
            .collect::<Result<Vec<_>, Error>>()?;
        self.shared_fits(inputs, seconds, masks, tolerance)
    }
    #[getter]
    pub(crate) fn limited(&self) -> bool {
        self.limited
    }
    pub(crate) fn rows(&self) -> Vec<PortfolioRow> {
        self.previews
            .iter()
            .map(|(&index, p)| {
                (
                    index,
                    p.rank,
                    p.planned.is_some_and(|(_, r)| r),
                    self.attempted.contains(&index),
                    self.fits.get(&index).cloned(),
                )
            })
            .collect()
    }
    fn geometry(&self, index: usize) -> PyResult<crate::flow::Geometry> {
        let p = self
            .previews
            .get(&index)
            .ok_or_else(|| pyo3::exceptions::PyIndexError::new_err("Unknown preview"))?;
        Ok((
            p.input.1.iter().map(|p| p.map(f64::from)).collect(),
            p.input.2.clone(),
        ))
    }
}

#[pyclass]
pub(crate) struct PreviewFits {
    source: Arc<PreviewContext>,
    queue: LayoutQueue,
    context: usize,
    inputs: std::vec::IntoIter<(usize, Arc<Input>)>,
    pending: BTreeMap<usize, usize>,
}
#[pymethods]
impl PreviewFits {
    fn rank(
        &self,
        py: Python<'_>,
        candidate: &Expanded,
    ) -> PyResult<crate::flow::LayoutAssessment> {
        py.detach(|| {
            crate::flow::rank_input(&candidate.input, &self.source.flow, &|| self.queue.check())
        })
        .map_err(Into::into)
    }
    pub(crate) fn take_ready(
        &mut self,
        py: Python<'_>,
    ) -> PyResult<Option<(usize, Expanded, crate::flow::LayoutAssessment)>> {
        loop {
            while self.pending.len() < 64 {
                let Some((index, input)) = self.inputs.next() else {
                    break;
                };
                let job = self
                    .queue
                    .submit_expansion(self.context, &Expanded::retained(input))?;
                self.pending.insert(job, index);
            }
            if self.pending.is_empty() {
                return Ok(None);
            }
            let (job, result) = self.queue.completed(py)?;
            let index = self
                .pending
                .remove(&job)
                .ok_or(Error::Invalid("Unknown portfolio fitting task"))?;
            let fitted = match result {
                Ok(value) => value,
                Err(Error::Solve(..)) => continue,
                Err(error) => return Err(crate::errors::failed_job(py, job, error)),
            };
            let Some(candidate) = self.queue.accepted_fit(self.context, &fitted)? else {
                continue;
            };
            let mapped = if let Some((chart, strength)) = &self.source.mapping {
                py.detach(|| {
                    chart.project_checked(
                        &candidate.input.1,
                        &candidate.input.2,
                        *strength,
                        &crate::budget::Budget::start(self.queue.remaining()),
                    )
                })?
                .map(|(p, f)| Expanded::mapped(candidate.input.0, p, f))
            } else {
                Some(candidate.clone())
            };
            let Some(mapped) = mapped else { continue };
            let rank = self.queue.rank(py, &mapped)?;
            return Ok(Some((index, candidate, rank)));
        }
    }
    pub(crate) fn close(&mut self, py: Python<'_>) {
        self.queue.close(py)
    }
    #[getter]
    fn active_jobs(&self) -> usize {
        self.queue.stats().3
    }
}

impl FullResolutionQueue {
    pub(crate) fn source(&self) -> &Arc<PreviewContext> {
        &self.context
    }
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn from_shared(
        py: Python<'_>,
        ring: Arc<Vec<Point>>,
        normal: Point,
        flow: Arc<crate::flow::OutsideContext>,
        seconds: Option<f64>,
        capacity: usize,
        screen: bool,
        validate_quads: bool,
        masks: Vec<u8>,
        tolerance: f64,
    ) -> PyResult<Self> {
        if ring.len() < 4
            || ring
                .iter()
                .flatten()
                .chain(normal.iter())
                .any(|p| !p.is_finite())
        {
            return Err(PyValueError::new_err("Invalid preview source"));
        }
        let mut jobs = Queue::new(seconds, capacity)?;
        if validate_quads {
            jobs.set_quad_policy(masks, tolerance)?;
        }
        py.detach(|| {
            flow.validate_candidate(
                &(ring.iter().map(|p| p.map(f64::from)).collect(), Vec::new()),
                &|| jobs.check(),
            )
        })?;
        Ok(Self {
            context: Arc::new(PreviewContext {
                ring,
                normal,
                flow,
                mapping: None,
            }),
            jobs,
            screen,
            owner: Arc::new(()),
            frontier: crate::preview_plan::Frontier::default(),
        })
    }
    pub(crate) fn run_plan_observed(
        &mut self,
        py: Python<'_>,
        plan: &crate::preview_plan::FullPlan,
        boundary: Option<&crate::search_boundary::SearchBoundary>,
        observe: &mut dyn FnMut(
            &'static str,
            &Expanded,
            crate::flow::LayoutAssessment,
        ) -> PyResult<()>,
    ) -> PyResult<PreviewPortfolio> {
        if !Arc::ptr_eq(&self.context, &plan.source)
            || !self.jobs.validates_quads()
            || self.jobs.active_jobs() != 0
            || !self.frontier.is_empty()
        {
            return Err(Error::Invalid("Invalid full-resolution plan runner").into());
        }
        let mut result = PreviewPortfolio {
            source: self.context.clone(),
            previews: BTreeMap::new(),
            attempted: BTreeSet::new(),
            fits: BTreeMap::new(),
            labels: BTreeMap::new(),
            limited: false,
        };
        let mut next = 0;
        let mut pending = BTreeMap::new();
        let mut priority = std::collections::VecDeque::new();
        if let Some(boundary) = boundary {
            // Each family numbers its previews from a fixed base, so preview indices (the final
            // tie-break) do not depend on which family job finishes first.
            for (slot, label) in ["clipped grid", "sector fan", "pole grid"]
                .into_iter()
                .enumerate()
            {
                let base = plan.initial.len() + slot * FAMILY_SPAN;
                let source = self.context.clone();
                let counts = boundary.counts();
                let chords = boundary.chords.clone();
                let eligible = boundary.eligible;
                let open = boundary.open_rim;
                let budget = crate::budget::Budget::start(self.jobs.remaining());
                let normal = source.normal;
                let job = self.jobs.submit(move |shared| {
                    shared.check()?;
                    use crate::preview_plan::FullPlan;
                    let family = match label {
                        "clipped grid" => FullPlan::clipped_owned(
                            source, counts, eligible, open, chords, &budget,
                        )?,
                        "sector fan" => Some(FullPlan::sectors_owned(source, &budget)?),
                        _ => Some(FullPlan::poles_owned(
                            source, counts, eligible, chords, &budget,
                        )?),
                    };
                    // Continue the best preview on this worker while other workers explore.
                    let mut fitted = None;
                    if let Some(portfolio) = &family
                        && let Some((&index, preview)) = portfolio.previews.iter().min_by(|a, b| {
                            crate::preview_plan::compare(
                                crate::preview_plan::layout_rank(a.1.rank),
                                crate::preview_plan::layout_rank(b.1.rank),
                            )
                        })
                    {
                        let input = &preview.input;
                        let trials =
                            match crate::work_queue::fit_trials(input, normal, true, shared) {
                                Ok(trials) => trials,
                                Err(Error::Solve(..)) => Vec::new(),
                                Err(error) => return Err(error),
                            };
                        fitted = Some((index, (input.1.clone(), input.2.clone(), trials)));
                    }
                    Ok(FullOutput::Family(label, family, fitted))
                })?;
                pending.insert(job, (base, false));
            }
        }
        // Keep workers supplied while leaving new high-ranked fits close to the head
        // of Rayon's runnable work. Remaining preview specs stay ready on the plan.
        let outstanding = if crate::budget::refinement_left(1.).is_some() {
            self.jobs
                .capacity
                .min(rayon::current_num_threads().saturating_mul(2))
        } else {
            self.jobs.capacity
        };
        loop {
            while pending.len() < outstanding {
                let Some(index) = priority.pop_front() else {
                    break;
                };
                let job = self.submit_fit(&result.previews[&index])?;
                result.attempted.insert(index);
                pending.insert(job, (index, true));
            }
            while pending.len() < outstanding && next < plan.initial.len() {
                match self.submit_planned_preview(plan, next) {
                    Ok(job) => {
                        pending.insert(job, (next, false));
                        next += 1;
                    }
                    Err(error) if error.is_instance_of::<pyo3::exceptions::PyTimeoutError>(py) => {
                        result.limited = true;
                        return Ok(result);
                    }
                    Err(error) => return Err(error),
                }
            }
            if pending.is_empty() {
                break;
            }
            let (job, output) = match py.detach(|| self.jobs.receive()) {
                Ok(item) => item,
                Err(Error::Timeout) => {
                    result.limited = true;
                    break;
                }
                Err(error) => return Err(error.into()),
            };
            let (mut index, mut fitting) = pending
                .remove(&job)
                .ok_or(Error::Invalid("Unknown full-resolution task"))?;
            let output = match output {
                Ok(value) => value,
                Err(Error::Solve(..)) => continue,
                Err(Error::Timeout) => {
                    result.limited = true;
                    break;
                }
                Err(error) => return Err(error.into()),
            };
            let output = if let FullOutput::Family(label, family, fitted) = output {
                let first = index;
                if let Some(family) = family {
                    for (local, preview) in family.previews {
                        if local >= FAMILY_SPAN {
                            return Err(
                                Error::Invalid("Too many structured family previews").into()
                            );
                        }
                        let global = first + local;
                        result.labels.insert(global, label);
                        result.previews.insert(global, preview);
                        if label == "sector fan" && fitted.as_ref().is_none_or(|f| f.0 != local) {
                            priority.push_back(global);
                        }
                    }
                }
                let Some((local, built)) = fitted else {
                    continue;
                };
                index = first + local;
                fitting = true;
                result.attempted.insert(index);
                FullOutput::Fit(built)
            } else {
                output
            };
            match output {
                FullOutput::Family(..) => unreachable!(),
                FullOutput::Preview(mut preview) => {
                    if fitting {
                        return Err(Error::Invalid("Unexpected preview completion").into());
                    }
                    let regular = preview.planned.is_some_and(|(_, r)| r);
                    preview.promising = self.frontier.add(index, preview.rank, regular)?;
                    if preview.promising {
                        match self.submit_fit(&preview) {
                            Ok(job) => {
                                pending.insert(job, (index, true));
                                result.attempted.insert(index);
                            }
                            Err(error)
                                if error.is_instance_of::<pyo3::exceptions::PyTimeoutError>(py) =>
                            {
                                result.limited = true;
                                break;
                            }
                            Err(error) => return Err(error),
                        }
                    }
                    result.previews.insert(index, preview);
                }
                FullOutput::Fit(built) => {
                    if !fitting {
                        return Err(Error::Invalid("Unexpected fit completion").into());
                    }
                    let fitted = Fitted::owned(built, Some(self.owner.clone()));
                    let candidate = match self.accepted_fit(&fitted) {
                        Ok(candidate) => candidate,
                        Err(error)
                            if error.is_instance_of::<pyo3::exceptions::PyTimeoutError>(py) =>
                        {
                            result.limited = true;
                            break;
                        }
                        Err(error) => return Err(error),
                    };
                    let Some(candidate) = candidate else { continue };
                    let mapped = if let Some((chart, strength)) = &self.context.mapping {
                        match py.detach(|| {
                            chart.project_checked(
                                &candidate.input.1,
                                &candidate.input.2,
                                *strength,
                                &crate::budget::Budget::start(self.jobs.remaining()),
                            )
                        }) {
                            Ok(value) => value.map(|(p, f)| {
                                crate::work_queue::Expanded::mapped(candidate.input.0, p, f)
                            }),
                            Err(Error::Timeout) => {
                                result.limited = true;
                                break;
                            }
                            Err(error) => return Err(error.into()),
                        }
                    } else {
                        Some(candidate.clone())
                    };
                    let Some(mapped) = mapped else { continue };
                    match self.rank(py, &mapped) {
                        Ok(rank) => {
                            let label = result
                                .label(index)
                                .unwrap_or_else(|| result.previews[&index].label());
                            match observe(label, &candidate, rank) {
                                Ok(()) => (),
                                Err(error)
                                    if error
                                        .is_instance_of::<pyo3::exceptions::PyTimeoutError>(py) =>
                                {
                                    result.limited = true;
                                    break;
                                }
                                Err(error) => return Err(error),
                            }
                            result.fits.insert(index, (candidate, rank));
                        }
                        Err(error)
                            if error.is_instance_of::<pyo3::exceptions::PyTimeoutError>(py) =>
                        {
                            result.limited = true;
                            break;
                        }
                        Err(error) => return Err(error),
                    }
                }
            }
        }
        Ok(result)
    }
    fn submit_preview_internal(
        &mut self,
        spec: crate::layout::Spec,
        planned: Option<(usize, bool)>,
    ) -> PyResult<usize> {
        let context = self.context.clone();
        self.jobs.submit(move |shared| {
            shared.check()?;
            let layout = crate::layout::generate(&spec, context.ring.len(), || shared.check())?;
            let input = position(&context.ring, &layout);
            let rank = context.rank_preview(
                &input,
                &crate::budget::Budget::start(shared.remaining()),
                &|| shared.check(),
            )?;
            Ok(FullOutput::Preview(RankedPreview {
                input: Arc::new(input),
                planned,
                promising: false,
                rank,
            }))
        })
    }
}

#[pymethods]
impl FullResolutionQueue {
    #[new]
    #[allow(clippy::too_many_arguments)]
    #[pyo3(signature=(ring, normal, flow, seconds=None, capacity=64, screen=false,
                       validate_quads=false, masks=Vec::new(), tolerance=1e-5))]
    pub(crate) fn new(
        py: Python<'_>,
        ring: Vec<Point>,
        normal: Point,
        flow: OutsideInput,
        seconds: Option<f64>,
        capacity: usize,
        screen: bool,
        validate_quads: bool,
        masks: Vec<u8>,
        tolerance: f64,
    ) -> PyResult<Self> {
        Self::from_shared(
            py,
            Arc::new(ring),
            normal,
            Arc::new(crate::flow::OutsideContext::new(flow)),
            seconds,
            capacity,
            screen,
            validate_quads,
            masks,
            tolerance,
        )
    }

    fn submit_preview(&mut self, spec: crate::layout::Spec) -> PyResult<usize> {
        self.submit_preview_internal(spec, None)
    }
    fn assemble_ear(
        &self,
        py: Python<'_>,
        core: &Expanded,
        index: usize,
        added: Option<Point>,
        masks: Vec<u8>,
        tolerance: f64,
    ) -> PyResult<Option<Expanded>> {
        py.detach(|| {
            self.jobs.check()?;
            crate::mixed_layout::assemble(
                &self.context.ring,
                core,
                index,
                added,
                self.context.normal,
                &masks,
                tolerance,
                &crate::budget::Budget::start(self.jobs.remaining()),
            )
        })
        .map_err(Into::into)
    }
    fn rank_mixed(
        &self,
        py: Python<'_>,
        candidate: &Expanded,
        working: &Expanded,
    ) -> PyResult<crate::flow::LayoutAssessment> {
        py.detach(|| {
            crate::flow::rank_polygon_input(
                &candidate.input,
                &working.input,
                &self.context.flow,
                &|| self.jobs.check(),
            )
        })
        .map_err(Into::into)
    }
    pub(crate) fn prepare_plan(
        &self,
        py: Python<'_>,
        valences: Vec<usize>,
    ) -> PyResult<crate::preview_plan::FullPlan> {
        py.detach(|| {
            crate::preview_plan::FullPlan::prepare(self.context.clone(), &valences, &|| {
                self.jobs.check()
            })
        })
        .map_err(Into::into)
    }
    fn submit_planned_preview(
        &mut self,
        plan: &crate::preview_plan::FullPlan,
        index: usize,
    ) -> PyResult<usize> {
        if !Arc::ptr_eq(&self.context, &plan.source) {
            return Err(Error::Invalid("Preview plan belongs to another queue").into());
        }
        let spec = plan
            .initial
            .get(index)
            .ok_or(Error::Invalid("Preview plan index out of range"))?
            .clone();
        let regular = spec.2.is_empty();
        self.submit_preview_internal(spec, Some((index, regular)))
    }

    pub(crate) fn run_plan(
        &mut self,
        py: Python<'_>,
        plan: &crate::preview_plan::FullPlan,
    ) -> PyResult<PreviewPortfolio> {
        self.run_plan_observed(py, plan, None, &mut |_, _, _| Ok(()))
    }

    pub(crate) fn set_mapping(
        &mut self,
        chart: crate::surface_coordinates::Chart,
        strength: f32,
    ) -> PyResult<()> {
        if !strength.is_finite() || strength < 0. || !chart.matches_boundary(&self.context.ring) {
            return Err(PyValueError::new_err(
                "Surface mapping does not match preview boundary",
            ));
        }
        Arc::get_mut(&mut self.context)
            .ok_or_else(|| PyValueError::new_err("Preview context is already in use"))?
            .mapping = Some((chart, strength));
        Ok(())
    }

    fn submit_fit(&mut self, preview: &RankedPreview) -> PyResult<usize> {
        if preview.input.0 != self.context.ring.len()
            || preview.input.1[..preview.input.0] != *self.context.ring
        {
            return Err(PyValueError::new_err(
                "Preview belongs to a different boundary",
            ));
        }
        let input = preview.input.clone();
        let normal = self.context.normal;
        let screen = self.screen;
        self.jobs.submit(move |shared| {
            let trials = crate::work_queue::fit_trials(&input, normal, screen, shared)?;
            Ok(FullOutput::Fit((input.1.clone(), input.2.clone(), trials)))
        })
    }

    fn take_ready(
        &mut self,
        py: Python<'_>,
    ) -> PyResult<(usize, Option<RankedPreview>, Option<Fitted>)> {
        let owner = self.jobs.validates_quads().then(|| self.owner.clone());
        let (id, output) = self.jobs.take_ready(py)?;
        Ok(match output {
            FullOutput::Preview(mut preview) => {
                if let Some((index, regular)) = preview.planned {
                    preview.promising = self.frontier.add(index, preview.rank, regular)?;
                }
                (id, Some(preview), None)
            }
            FullOutput::Family(..) => {
                return Err(Error::Invalid("Unexpected structured portfolio").into());
            }
            FullOutput::Fit(built) => (id, None, Some(Fitted::owned(built, owner))),
        })
    }

    #[getter]
    fn validates_quads(&self) -> bool {
        self.jobs.validates_quads()
    }

    fn accepted_fit(&self, fitted: &Fitted) -> PyResult<Option<crate::work_queue::Expanded>> {
        self.jobs.check()?;
        if !self.jobs.validates_quads() {
            return Err(PyValueError::new_err(
                "Owned acceptance requires validated quad jobs",
            ));
        }
        fitted.accepted(&self.context.ring, &self.owner)
    }

    fn rank(
        &self,
        py: Python<'_>,
        candidate: &crate::work_queue::Expanded,
    ) -> PyResult<crate::flow::LayoutAssessment> {
        py.detach(|| {
            crate::flow::rank_input(&candidate.input, &self.context.flow, &|| self.jobs.check())
        })
        .map_err(Into::into)
    }
    pub(crate) fn close(&mut self, py: Python<'_>) {
        py.detach(|| self.jobs.close());
    }
    #[getter]
    fn capacity(&self) -> usize {
        self.jobs.capacity
    }
    #[getter]
    fn workers_used(&self) -> usize {
        self.jobs.workers_used()
    }
    #[getter]
    fn active_jobs(&self) -> usize {
        self.jobs.active_jobs()
    }
}

fn interpolate(points: &[Point], fraction: f64) -> Point {
    let position = fraction * (points.len() - 1) as f64;
    let index = (position as usize).min(points.len() - 2);
    add(
        points[index],
        scale(
            sub(points[index + 1], points[index]),
            position - index as f64,
        ),
    )
}

pub(crate) fn position(ring: &[Point], layout: &Layout) -> Input {
    position_at(ring, layout, layout.5)
}

pub(crate) fn position_at(ring: &[Point], layout: &Layout, start: usize) -> Input {
    let (width, height, lower, uv, faces, _) = layout;
    let count = ring.len();
    let ordered: Vec<_> = (0..count).map(|i| ring[(i + start) % count]).collect();
    let top = &ordered[..width + 1];
    let right = &ordered[*width..width + height + 1];
    let bottom: Vec<_> = (0..=(*lower))
        .map(|i| ordered[width + height + lower - i])
        .collect();
    let left: Vec<_> = (0..=(*height))
        .map(|i| ordered[(count - i) % count])
        .collect();
    let mut points = ring.to_vec();
    for &[u, v] in &uv[count..] {
        points.push(coons(
            [
                interpolate(top, u),
                interpolate(&bottom, u),
                interpolate(&left, v),
                interpolate(right, v),
            ],
            [top[0], top[*width], bottom[0], bottom[*lower]],
            u,
            v,
        ));
    }
    let polygons = faces
        .iter()
        .map(|f| {
            f.iter()
                .map(|&i| if i < count { (i + start) % count } else { i })
                .collect()
        })
        .collect();
    (count, points, polygons)
}

// Keep the same conservative predicate for every shortening fraction. A face that
// failed at the previous fraction is cheap to check before interpolating the mesh.
struct FitScreen {
    normal: Point,
    basis: Option<(Point, Point)>,
    offsets: Vec<Point>,
    projected: Vec<[f64; 2]>,
    witness: Option<usize>,
}
impl FitScreen {
    fn new(normal: Point) -> Self {
        Self {
            normal,
            basis: plane_basis(normal),
            offsets: Vec::new(),
            projected: Vec::new(),
            witness: None,
        }
    }
    fn rejects(&mut self, face: &[usize], point: impl Fn(usize) -> Point) -> bool {
        let Some((u, v)) = self.basis else {
            return false;
        };
        let normal = self.normal;
        let offsets = &mut self.offsets;
        let projected = &mut self.projected;
        offsets.clear();
        let origin = point(face[0]);
        offsets.extend(face.iter().map(|&i| sub(point(i), origin)));
        let scale = offsets
            .iter()
            .map(|&p| f64::from(dot(p, p)))
            .fold(0.0, f64::max);
        let epsilon = scale * 1e-5;
        let area: f64 = (0..offsets.len())
            .map(|i| {
                f64::from(dot(
                    normal,
                    cross(offsets[i], offsets[(i + 1) % offsets.len()]),
                ))
            })
            .sum();
        if area < -epsilon {
            return true;
        }
        projected.clear();
        projected.extend(
            offsets
                .iter()
                .map(|&p| [f64::from(dot(p, u)), f64::from(dot(p, v))]),
        );
        for i in 0..offsets.len() {
            for j in i + 2..offsets.len() {
                if i == 0 && j == offsets.len() - 1 {
                    continue;
                }
                let a = projected[i];
                let b = projected[(i + 1) % offsets.len()];
                let c = projected[j];
                let d = projected[(j + 1) % offsets.len()];
                let opposite =
                    |x: f64, y: f64| (x > epsilon && y < -epsilon) || (y > epsilon && x < -epsilon);
                if opposite(orient(a, b, c), orient(a, b, d))
                    && opposite(orient(c, d, a), orient(c, d, b))
                {
                    return true;
                }
            }
        }
        false
    }
}

pub(crate) fn diffuse_target(
    input: &Input,
    tolerance: Option<f64>,
    remaining: Option<f64>,
    check: &(impl Fn() -> Result<(), Error> + Sync),
) -> Result<Vec<Point>, Error> {
    check()?;
    let (boundary, points, faces) = input;
    DiffusionTopology::new(*boundary, points.len(), faces, check)?
        .target(points, *boundary, 0, tolerance, remaining, check)
}

/// Ordered neighbors and matrix rows depend only on the template's connectivity.
/// Rotating its boundary changes the right-hand side but leaves the matrix unchanged.
pub(crate) struct DiffusionTopology {
    movable: Vec<usize>,
    diagonal: Vec<f64>,
    adjacent: Vec<Vec<(usize, f64)>>,
    fixed: Vec<Vec<usize>>,
}
impl DiffusionTopology {
    pub(crate) fn new(
        boundary: usize,
        count: usize,
        faces: &[Vec<usize>],
        check: &impl Fn() -> Result<(), Error>,
    ) -> Result<Self, Error> {
        let mut edges = std::collections::HashMap::<(usize, usize), usize>::with_capacity(
            count.saturating_mul(2),
        );
        let mut neighbors = vec![Vec::new(); count];
        for face in faces {
            check()?;
            for i in 0..face.len() {
                let a = face[i];
                let b = face[(i + 1) % face.len()];
                let key = (a.min(b), a.max(b));
                let count = edges.entry(key).or_default();
                if *count == 0 {
                    neighbors[a].push(b);
                    neighbors[b].push(a);
                }
                *count += 1;
            }
        }
        let movable: Vec<_> = (boundary..count)
            .filter(|&i| {
                neighbors[i]
                    .iter()
                    .all(|&j| edges[&(i.min(j), i.max(j))] >= 2)
            })
            .collect();
        let mut indices = vec![usize::MAX; count - boundary];
        for (i, &v) in movable.iter().enumerate() {
            indices[v - boundary] = i;
        }
        let mut adjacent = Vec::new();
        let mut fixed = Vec::new();
        let mut diagonal = Vec::new();
        for &i in &movable {
            check()?;
            let mut row = Vec::new();
            let mut pins = Vec::new();
            for &j in &neighbors[i] {
                if j >= boundary && indices[j - boundary] != usize::MAX {
                    row.push((indices[j - boundary], 1.));
                } else {
                    pins.push(j);
                }
            }
            adjacent.push(row);
            fixed.push(pins);
            diagonal.push(neighbors[i].len() as f64);
        }
        Ok(Self {
            movable,
            diagonal,
            adjacent,
            fixed,
        })
    }
    pub(crate) fn target(
        &self,
        points: &[Point],
        boundary: usize,
        start: usize,
        tolerance: Option<f64>,
        remaining: Option<f64>,
        check: &(impl Fn() -> Result<(), Error> + Sync),
    ) -> Result<Vec<Point>, Error> {
        let mut origin = [0.0; 3];
        for p in &points[..boundary] {
            for k in 0..3 {
                origin[k] += p[k];
            }
        }
        origin = origin.map(|v| v / boundary as f32);
        let mut rhs = Vec::with_capacity(self.fixed.len());
        for pins in &self.fixed {
            check()?;
            let mut sum = [0.; 3];
            for &j in pins {
                let j = if start != 0 && j < boundary {
                    (j + start) % boundary
                } else {
                    j
                };
                for k in 0..3 {
                    sum[k] += points[j][k] - origin[k];
                }
            }
            rhs.push(sum.map(f64::from));
        }
        let scale = points
            .iter()
            .map(|&p| f64::from(dot(sub(p, points[0]), sub(p, points[0]))).sqrt())
            .fold(0.0, f64::max);
        let displacement = crate::diffusion::solve_checked(
            &self.diagonal,
            &self.adjacent,
            &rhs,
            tolerance.unwrap_or((scale * 1e-7).max(1e-12)),
            remaining,
            check,
        )?;
        let mut target = points.to_vec();
        for (&i, row) in self.movable.iter().zip(displacement) {
            target[i] = std::array::from_fn(|k| origin[k] + row[k] as f32);
        }
        Ok(target)
    }
}

/// Construct shortened trials only while the consumer still needs a valid result.
pub(crate) struct FitTrials<'a> {
    input: &'a Input,
    target: Vec<Point>,
    screen: FitScreen,
    attempt: i32,
}
impl<'a> FitTrials<'a> {
    pub(crate) fn new(
        input: &'a Input,
        normal: Point,
        remaining: Option<f64>,
        check: &(impl Fn() -> Result<(), Error> + Sync),
    ) -> Result<Self, Error> {
        Ok(Self {
            input,
            target: diffuse_target(input, None, remaining, check)?,
            screen: FitScreen::new(normal),
            attempt: 0,
        })
    }
    pub(crate) fn prepared(input: &'a Input, normal: Point, target: Vec<Point>) -> Self {
        Self {
            input,
            screen: FitScreen::new(normal),
            target,
            attempt: 0,
        }
    }
    pub(crate) fn next(
        &mut self,
        check: &impl Fn() -> Result<(), Error>,
    ) -> Result<Option<Vec<Point>>, Error> {
        let (_, points, faces) = self.input;
        while self.attempt < 10 {
            check()?;
            let fraction = 0.5_f32.powi(self.attempt);
            self.attempt += 1;
            let interpolate = |i: usize| {
                let a = points[i];
                let b = self.target[i];
                std::array::from_fn(|k| a[k] + (b[k] - a[k]) * fraction)
            };
            if let Some(index) = self.screen.witness
                && self.screen.rejects(&faces[index], interpolate)
            {
                continue;
            }
            let proposed: Vec<Point> = (0..points.len()).map(interpolate).collect();
            self.screen.witness = faces
                .iter()
                .position(|face| self.screen.rejects(face, |i| proposed[i]));
            if self.screen.witness.is_none() {
                return Ok(Some(proposed));
            }
        }
        Ok(None)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn conservative_crossing_and_valid_square() {
        let points = [[0., 0., 0.], [1., 0., 0.], [1., 1., 0.], [0., 1., 0.]];
        let mut screen = FitScreen::new([0., 0., 1.]);
        assert!(!screen.rejects(&[0, 1, 2, 3], |i| points[i]));
        assert!(screen.rejects(&[0, 2, 1, 3], |i| points[i]));
        assert!(screen.rejects(&[3, 2, 1, 0], |i| points[i]));
    }
}
