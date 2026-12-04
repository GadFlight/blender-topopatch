//! Bounded native generation/fitting jobs sharing one cancellation deadline.
use crate::Point;
use crate::adaptive::{Built, FitTrials, Input, position};
use crate::budget::{Budget, valid_seconds};
use crate::layout::Spec;
use pyo3::exceptions::{PyIndexError, PyValueError};
use pyo3::prelude::*;
use std::collections::{BTreeMap, BTreeSet};
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::sync::{
    Arc, Condvar, Mutex, MutexGuard, OnceLock,
    atomic::{AtomicBool, AtomicUsize, Ordering},
    mpsc,
};
use std::time::Duration;

pub(crate) use crate::errors::Error;

type Message<T = Built> = (usize, Result<T, Error>);
type ReadyBatch<T> = (Vec<usize>, Option<(usize, T)>);
type CompletionFailure = (Option<usize>, Error);
type ValidatedGeometry = (bool, Option<(Vec<Point>, Vec<Vec<usize>>)>);

/// Queue state stays consistent across a worker panic, so a poisoned lock is still usable;
/// owner calls such as close run in Python `finally` blocks and must not panic instead.
fn locked<T>(mutex: &Mutex<T>) -> MutexGuard<'_, T> {
    mutex.lock().unwrap_or_else(|e| e.into_inner())
}

/// Keep speculative trial coordinates native until Blender actually validates them.
#[pyclass(frozen)]
pub struct Fitted {
    built: Built,
    owner: Option<Arc<()>>,
}

impl From<Built> for Fitted {
    fn from(built: Built) -> Self {
        Self { built, owner: None }
    }
}

impl Fitted {
    pub(crate) fn owned(built: Built, owner: Option<Arc<()>>) -> Self {
        Self { built, owner }
    }

    pub(crate) fn accepted(&self, ring: &[Point], owner: &Arc<()>) -> PyResult<Option<Expanded>> {
        if !self
            .owner
            .as_ref()
            .is_some_and(|source| Arc::ptr_eq(source, owner))
            || self.built.1.iter().any(|face| face.len() != 4)
        {
            return Err(PyValueError::new_err(
                "Owned acceptance requires validated quad jobs",
            ));
        }
        let Some(points) = self.built.2.first() else {
            return Ok(None);
        };
        if points.len() < ring.len() || points[..ring.len()] != *ring {
            return Err(PyValueError::new_err(
                "Fit does not match candidate boundary",
            ));
        }
        Ok(Some(Expanded {
            input: Arc::new((ring.len(), points.clone(), self.built.1.clone())),
            valid: true,
            reflections: Arc::new(OnceLock::new()),
        }))
    }
}

impl Expanded {
    pub(crate) fn finished_flat(
        &self,
        boundary: &[Point],
        normal: Point,
        budget: &crate::budget::Budget,
    ) -> Result<Option<Self>, Error> {
        if boundary.len() != self.input.0 {
            return Err(Error::Invalid("Foreign fixed-border completion"));
        }
        budget.check()?;
        let mut points = self.input.1.clone();
        points[..self.input.0].copy_from_slice(boundary);
        // Completion may rotate a quad's cycle to select its valid publication
        // diagonal. Screening the unrotated candidate first rejects collinear
        // boundary triples that the final intrinsic checks can safely publish.
        let (_, faces) = crate::validation::checked_faces_owned(
            &points,
            self.input.2.clone(),
            Some(normal),
            budget,
        )?;
        Ok(faces.map(|faces| Self::mapped(self.input.0, points, faces)))
    }
    pub(crate) fn reflection_maps(
        &self,
        masks: &[u8],
        tolerance: f64,
        budget: &crate::budget::Budget,
    ) -> Result<Option<Arc<Vec<Vec<usize>>>>, Error> {
        budget.check()?;
        if !tolerance.is_finite() || tolerance < 0. {
            return Err(Error::Invalid("Invalid retained reflection tolerance"));
        }
        if masks.is_empty() {
            return Ok(Some(Arc::new(Vec::new())));
        }
        if let Some(cached) = self.reflections.get()
            && cached.masks == masks
            && cached.tolerance == tolerance.to_bits()
        {
            return Ok(cached.maps.clone());
        }
        let points: Vec<_> = self.input.1.iter().map(|p| p.map(f64::from)).collect();
        let maps =
            crate::reflection::maps(&points, &self.input.2, masks, tolerance, budget.remaining())?
                .map(Arc::new);
        // One policy per immutable input; a different policy is evaluated without replacing it.
        let _ = self.reflections.set(CachedReflections {
            masks: masks.to_vec(),
            tolerance: tolerance.to_bits(),
            maps: maps.clone(),
        });
        budget.check()?;
        Ok(maps)
    }

    pub(crate) fn from_python(value: &Bound<'_, PyAny>) -> PyResult<Self> {
        if let Ok(owner) = value.extract::<PyRef<'_, Self>>() {
            return Ok(owner.clone());
        }
        let (count, points, faces) = value.extract()?;
        Ok(Self::mapped(count, points, faces))
    }

    pub(crate) fn retained(input: Arc<Input>) -> Self {
        Self {
            input,
            valid: true,
            reflections: Arc::new(OnceLock::new()),
        }
    }
    pub(crate) fn mapped(boundary: usize, points: Vec<Point>, faces: Vec<Vec<usize>>) -> Self {
        Self {
            input: Arc::new((boundary, points, faces)),
            valid: true,
            reflections: Arc::new(OnceLock::new()),
        }
    }
}

/// Whether no face has corners strictly on both sides of an enabled mirror plane.
pub(crate) fn preserves_seam(
    points: &[Point],
    faces: &[Vec<usize>],
    axes: &[usize],
    tolerance: f64,
) -> bool {
    faces.iter().all(|face| {
        axes.iter().all(|&axis| {
            let mut negative = false;
            let mut positive = false;
            for &v in face {
                let x = f64::from(points[v][axis]);
                negative |= x < -tolerance;
                positive |= x > tolerance;
            }
            !(negative && positive)
        })
    })
}

/// The mirror axes whose planes generated faces may not cross, with the distance from a
/// plane within which a corner counts as lying on it. Empty axes impose no rule.
#[derive(Clone, Default)]
pub(crate) struct Seam {
    axes: Vec<usize>,
    tolerance: f64,
}
impl Seam {
    pub(crate) fn new(axes: Vec<usize>, tolerance: f64) -> Result<Self, Error> {
        if axes.iter().any(|&axis| axis >= 3) || !tolerance.is_finite() || tolerance < 0. {
            return Err(Error::Invalid("Invalid mirror seam axes or tolerance"));
        }
        Ok(Self { axes, tolerance })
    }
    pub(crate) fn axes(&self) -> &[usize] {
        &self.axes
    }
    pub(crate) fn admits(&self, points: &[Point], faces: &[Vec<usize>]) -> bool {
        preserves_seam(points, faces, &self.axes, self.tolerance)
    }
}

struct CachedReflections {
    masks: Vec<u8>,
    tolerance: u64,
    maps: Option<Arc<Vec<Vec<usize>>>>,
}

/// A full-resolution expansion retained for validation, publication or another fit.
/// Python can reject a projection without exporting and uploading this input again.
#[pyclass(frozen, skip_from_py_object)]
#[derive(Clone)]
pub struct Expanded {
    pub(crate) input: Arc<Input>,
    valid: bool,
    reflections: Arc<OnceLock<CachedReflections>>,
}

#[pymethods]
impl Expanded {
    fn preserves_seam(&self, axes: Vec<usize>, tolerance: f64) -> PyResult<bool> {
        if axes.iter().any(|&axis| axis >= 3) || !tolerance.is_finite() || tolerance < 0. {
            return Err(PyValueError::new_err(
                "Invalid mirror seam axes or tolerance",
            ));
        }
        Ok(preserves_seam(
            &self.input.1,
            &self.input.2,
            &axes,
            tolerance,
        ))
    }

    fn check_reflections(
        &self,
        py: Python<'_>,
        masks: Vec<u8>,
        seconds: Option<f64>,
    ) -> PyResult<()> {
        if !crate::budget::valid_seconds(seconds) || masks.iter().any(|&m| !(1..=7).contains(&m)) {
            return Err(Error::Invalid("Invalid retained reflection check").into());
        }
        py.detach(|| {
            crate::circle_construction::correspondence(
                self,
                &masks,
                &crate::budget::Budget::start(seconds),
                false,
            )
        })
        .map(|_| ())
        .map_err(Into::into)
    }
    fn finish_flat(
        &self,
        py: Python<'_>,
        boundary: Vec<Point>,
        normal: Point,
        seconds: Option<f64>,
    ) -> PyResult<Option<Self>> {
        if !crate::budget::valid_seconds(seconds)
            || boundary.len() != self.input.0
            || boundary
                .iter()
                .chain([&normal])
                .flatten()
                .any(|v| !v.is_finite())
        {
            return Err(crate::errors::Error::Invalid("Invalid fixed-border completion").into());
        }
        let budget = crate::budget::Budget::start(seconds);
        py.detach(|| self.finished_flat(&boundary, normal, &budget))
            .map_err(Into::into)
    }

    #[pyo3(signature=(masks, tolerance, seconds))]
    fn relax_completed(
        &self,
        py: Python<'_>,
        masks: Vec<u8>,
        tolerance: f64,
        seconds: Option<f64>,
    ) -> PyResult<(bool, Option<Self>)> {
        crate::completed_relax::run(self, py, masks, tolerance, seconds)
    }

    /// Equal for layouts with the same coordinates and faces, to recognise repeats
    /// without exporting them.
    pub(crate) fn geometry_key(&self) -> u64 {
        use std::hash::{Hash, Hasher};
        let mut state = std::collections::hash_map::DefaultHasher::new();
        self.input.0.hash(&mut state);
        for point in &self.input.1 {
            point.map(f32::to_bits).hash(&mut state);
        }
        self.input.2.hash(&mut state);
        state.finish()
    }

    #[getter]
    fn face_count(&self) -> usize {
        self.input.2.len()
    }
    #[getter]
    fn triangle_count(&self) -> usize {
        self.input.2.iter().filter(|face| face.len() == 3).count()
    }
    #[getter]
    fn all_quads(&self) -> bool {
        self.input.2.iter().all(|face| face.len() == 4)
    }
    #[getter]
    pub(crate) fn valid(&self) -> bool {
        self.valid
    }

    #[pyo3(signature=(index=0))]
    fn geometry(&self, index: usize) -> PyResult<(Vec<Point>, Vec<Vec<usize>>)> {
        if index != 0 {
            return Err(PyIndexError::new_err("Unknown expansion geometry"));
        }
        Ok((self.input.1.clone(), self.input.2.clone()))
    }
}

type ShapeKey = (usize, usize, Vec<crate::layout::Transition>);

struct CoarseContext {
    boundary: Arc<Vec<Point>>,
    starts: Vec<usize>,
    spacing: usize,
    specs: CoarseSpecs,
    screen: Option<(Vec<usize>, Vec<Vec<usize>>)>,
    spacing_independent: Arc<AtomicBool>,
}
enum CoarseSpecs {
    Sampled(crate::partition::Specs),
    Fixed(Option<Spec>),
}
impl CoarseSpecs {
    fn next(&mut self) -> Option<Spec> {
        match self {
            Self::Sampled(specs) => specs.next(),
            Self::Fixed(spec) => spec.take(),
        }
    }
}

#[pymethods]
impl Fitted {
    #[getter]
    fn trial_count(&self) -> usize {
        self.built.2.len()
    }

    fn validated_geometry(
        &self,
        py: Python<'_>,
        normal: Point,
        masks: Vec<u8>,
        tolerance: f64,
        seconds: Option<f64>,
    ) -> PyResult<ValidatedGeometry> {
        if !tolerance.is_finite()
            || tolerance <= 0.
            || masks.iter().any(|&m| m == 0 || m > 7)
            || !crate::budget::valid_seconds(seconds)
        {
            return Err(Error::Invalid("Invalid fitting validation input").into());
        }
        let budget = Budget::start(seconds);
        py.detach(|| -> Result<ValidatedGeometry, Error> {
            budget.check()?;
            for points in &self.built.2 {
                if !masks.is_empty() {
                    let positions: Vec<_> = points.iter().map(|p| p.map(f64::from)).collect();
                    if crate::reflection::maps(
                        &positions,
                        &self.built.1,
                        &masks,
                        tolerance,
                        budget.remaining(),
                    )?
                    .is_none()
                    {
                        continue;
                    }
                }
                if crate::validation::trial_checks_owned(points, &self.built.1, normal, &|| {
                    budget.check()
                })? == Some(true)
                {
                    return Ok((true, Some((points.clone(), self.built.1.clone()))));
                }
            }
            Ok((true, None))
        })
        .map_err(Into::into)
    }

    fn geometry(&self) -> (Vec<Point>, Vec<Vec<usize>>) {
        (self.built.0.clone(), self.built.1.clone())
    }

    fn trial(&self, index: usize) -> PyResult<Vec<Point>> {
        self.built
            .2
            .get(index)
            .cloned()
            .ok_or_else(|| PyIndexError::new_err("Unknown fitting trial"))
    }

    fn quad_checks(
        &self,
        py: Python<'_>,
        index: usize,
        normal: Point,
        masks: Vec<u8>,
        tolerance: f64,
        seconds: Option<f64>,
    ) -> PyResult<crate::validation::QuadChecks> {
        let points = self
            .built
            .2
            .get(index)
            .ok_or_else(|| PyIndexError::new_err("Unknown fitting trial"))?;
        if !tolerance.is_finite()
            || tolerance <= 0.
            || masks.iter().any(|&m| m == 0 || m > 7)
            || seconds.is_some_and(|s| !s.is_finite() || s < 0.)
        {
            return Err(Error::Invalid("Invalid fitting validation input").into());
        }
        let budget = Budget::start(seconds);
        py.detach(|| {
            if self.built.1.iter().any(|face| face.len() != 4) {
                return Ok(None);
            }
            if !masks.is_empty() {
                let positions: Vec<[f64; 3]> = points.iter().map(|p| p.map(f64::from)).collect();
                if crate::reflection::maps(
                    &positions,
                    &self.built.1,
                    &masks,
                    tolerance,
                    budget.remaining(),
                )?
                .is_none()
                {
                    return Ok(Some((false, Vec::new())));
                }
            }
            crate::validation::quad_checks_owned(points, &self.built.1, normal, &|| budget.check())
        })
        .map_err(Into::into)
    }
}

pub(crate) struct Shared<T> {
    budget: Budget,
    cancelled: AtomicBool,
    active: Mutex<usize>,
    done: Condvar,
    workers: Mutex<BTreeSet<usize>>,
    generated: AtomicUsize,
    fitted: AtomicUsize,
    sender: mpsc::Sender<Message<T>>,
    quad_policy: Option<(Vec<u8>, f64)>,
}

impl<T> Shared<T> {
    pub(crate) fn remaining(&self) -> Option<f64> {
        self.budget.remaining()
    }
    pub(crate) fn check(&self) -> Result<(), Error> {
        if self.cancelled.load(Ordering::Relaxed) {
            return Err(Error::Cancelled);
        }
        self.budget.check()
    }
    fn worker(&self) {
        if let Some(id) = rayon::current_thread_index() {
            locked(&self.workers).insert(id);
        }
    }
}

/// One admission owns one completion, including across generation-to-fit handoff.
/// Dropping an unfinished job publishes failure and releases shutdown's wait count.
struct Job<T = Built> {
    shared: Arc<Shared<T>>,
    id: usize,
    result: Option<Result<T, Error>>,
}

enum Next {
    Fit(Input, Point, bool),
    Complete(Built),
}

impl<T> Job<T> {
    fn new(shared: Arc<Shared<T>>, id: usize) -> Self {
        *locked(&shared.active) += 1;
        Self {
            shared,
            id,
            result: None,
        }
    }

    fn complete(mut self, result: Result<T, Error>) {
        self.result = Some(result);
        drop(self);
    }

    fn caught<U>(&self, task: impl FnOnce(&Shared<T>) -> Result<U, Error>) -> Result<U, Error> {
        catch_unwind(AssertUnwindSafe(|| {
            self.shared.worker();
            task(&self.shared)
        }))
        .unwrap_or(Err(Error::Panicked))
    }
}

impl<T: Send + 'static> Job<T> {
    fn run(self, task: impl FnOnce(&Shared<T>) -> Result<T, Error> + Send + 'static) {
        rayon::spawn(move || {
            let result = self.caught(task);
            self.complete(result);
        });
    }
}

impl Job<Built> {
    fn launch(self, task: impl FnOnce(&Shared<Built>) -> Result<Next, Error> + Send + 'static) {
        self.run(move |shared| match task(shared)? {
            Next::Fit(input, normal, screen) => fitted_job(input, normal, screen, shared),
            Next::Complete(built) => Ok(built),
        });
    }
}

impl<T> Drop for Job<T> {
    fn drop(&mut self) {
        let _ = self
            .shared
            .sender
            .send((self.id, self.result.take().unwrap_or(Err(Error::Panicked))));
        let mut active = locked(&self.shared.active);
        *active -= 1;
        self.shared.done.notify_all();
    }
}

/// Fit one positioned layout and optionally screen its trials, under the queue's budget.
/// Both queues use this; a deadline that expires during screening fails the job.
pub(crate) fn fit_trials<T: Send>(
    input: &Input,
    normal: Point,
    screen: bool,
    shared: &Shared<T>,
) -> Result<Vec<Vec<Point>>, Error> {
    fit_with_topology(input, normal, screen, shared, None)
}

fn fit_with_topology<T: Send>(
    input: &Input,
    normal: Point,
    screen: bool,
    shared: &Shared<T>,
    template: Option<(&crate::adaptive::DiffusionTopology, usize)>,
) -> Result<Vec<Vec<Point>>, Error> {
    shared.check()?;
    let quad_worker = shared.quad_policy.is_some() && input.2.iter().all(|face| face.len() == 4);
    // Whether the layout as positioned, before fitting, already lacks a reflection. When
    // the fully fitted layout lacks one too, the topology has no mirror automorphism: the
    // fit's solution is unique, so it is symmetric whenever the topology is. Every later
    // trial blends those two layouts and cannot be symmetric either. A positioned layout
    // alone is not evidence, since a symmetric topology can be positioned lopsidedly.
    let mut lopsided = false;
    if let Some((masks, tolerance)) = &shared.quad_policy
        && quad_worker
        && !masks.is_empty()
    {
        let positions: Vec<[f64; 3]> = input.1.iter().map(|p| p.map(f64::from)).collect();
        // The rim is fixed, so its own reflection is the one every trial must extend. A
        // layout whose connectivity cannot extend it has no symmetric trial: skip its solve.
        if let Some(rim) = crate::reflection::maps(
            &positions[..input.0],
            &[(0..input.0).collect()],
            masks,
            *tolerance,
            shared.remaining(),
        )? && rim
            .iter()
            .any(|map| !crate::reflection::extends(map, positions.len(), &input.2))
        {
            return Ok(Vec::new());
        }
        lopsided =
            crate::reflection::maps(&positions, &input.2, masks, *tolerance, shared.remaining())?
                .is_none();
    }
    let mut trials = if let Some((topology, start)) = template {
        FitTrials::prepared(
            input,
            normal,
            topology.target(&input.1, input.0, start, None, shared.remaining(), &|| {
                shared.check()
            })?,
        )
    } else {
        FitTrials::new(input, normal, shared.remaining(), &|| shared.check())?
    };
    let mut accepted = Vec::new();
    let mut first = true;
    while let Some(trial) = trials.next(&|| shared.check())? {
        let solved = std::mem::replace(&mut first, false);
        if screen
            && !quad_worker
            && !crate::validation::possible(&trial, &input.2, normal, &|| shared.check(), false)?
        {
            continue;
        }
        if let Some((masks, tolerance)) = &shared.quad_policy {
            if !masks.is_empty() {
                let positions: Vec<[f64; 3]> = trial.iter().map(|p| p.map(f64::from)).collect();
                if crate::reflection::maps(
                    &positions,
                    &input.2,
                    masks,
                    *tolerance,
                    shared.remaining(),
                )?
                .is_none()
                {
                    if solved && lopsided {
                        break;
                    }
                    continue;
                }
            }
            if crate::validation::trial_checks_owned(&trial, &input.2, normal, &|| shared.check())?
                == Some(false)
            {
                continue;
            }
        }
        accepted.push(trial);
        // Retained quad consumers use only the first fully validated symmetric trial.
        // Raw and non-quad consumers retain all alternatives for downstream validation.
        if quad_worker {
            break;
        }
    }
    shared.check()?;
    Ok(accepted)
}

fn fitted_job(
    input: Input,
    normal: Point,
    screen: bool,
    shared: &Shared<Built>,
) -> Result<Built, Error> {
    let trials = fit_trials(&input, normal, screen, shared)?;
    shared.fitted.fetch_add(1, Ordering::Relaxed);
    Ok((input.1, input.2, trials))
}

/// Shared ownership, admission and completion rules for typed numerical jobs.
pub(crate) struct Queue<T> {
    shared: Arc<Shared<T>>,
    receiver: Mutex<mpsc::Receiver<Message<T>>>,
    ready: BTreeMap<usize, Result<T, Error>>,
    pending: BTreeSet<usize>,
    next_id: usize,
    pub(crate) capacity: usize,
    closed: bool,
}

impl<T: Send + 'static> Queue<T> {
    pub(crate) fn remaining(&self) -> Option<f64> {
        self.shared.remaining()
    }
    pub(crate) fn set_quad_policy(&mut self, masks: Vec<u8>, tolerance: f64) -> PyResult<()> {
        if masks.iter().any(|&m| m == 0 || m > 7) || !tolerance.is_finite() || tolerance <= 0. {
            return Err(PyValueError::new_err("Invalid queue symmetry validation"));
        }
        Arc::get_mut(&mut self.shared)
            .ok_or_else(|| PyValueError::new_err("Queue shared before initialization"))?
            .quad_policy = Some((masks, tolerance));
        Ok(())
    }

    pub(crate) fn validates_quads(&self) -> bool {
        self.shared.quad_policy.is_some()
    }
    pub(crate) fn check(&self) -> Result<(), Error> {
        self.shared.check()
    }
    pub(crate) fn new(seconds: Option<f64>, capacity: usize) -> PyResult<Self> {
        if capacity == 0 || capacity > 4096 || !valid_seconds(seconds) {
            return Err(PyValueError::new_err(
                "Invalid native queue budget/capacity",
            ));
        }
        let (sender, receiver) = mpsc::channel();
        Ok(Self {
            shared: Arc::new(Shared {
                budget: Budget::start(seconds),
                cancelled: AtomicBool::new(false),
                active: Mutex::new(0),
                done: Condvar::new(),
                workers: Mutex::new(BTreeSet::new()),
                generated: AtomicUsize::new(0),
                fitted: AtomicUsize::new(0),
                sender,
                quad_policy: None,
            }),
            receiver: Mutex::new(receiver),
            ready: BTreeMap::new(),
            pending: BTreeSet::new(),
            next_id: 0,
            capacity,
            closed: false,
        })
    }
    fn reserve(&mut self) -> PyResult<Job<T>> {
        if self.closed || self.pending.len() >= self.capacity {
            return Err(PyValueError::new_err("Closed/full native work queue"));
        }
        self.shared.check()?;
        let job = Job::new(self.shared.clone(), self.next_id);
        self.pending.insert(self.next_id);
        self.next_id += 1;
        Ok(job)
    }

    pub(crate) fn submit(
        &mut self,
        task: impl FnOnce(&Shared<T>) -> Result<T, Error> + Send + 'static,
    ) -> PyResult<usize> {
        let job = self.reserve()?;
        let id = job.id;
        job.run(task);
        Ok(id)
    }

    fn drain(&mut self) {
        for (id, result) in locked(&self.receiver).try_iter() {
            if self.pending.contains(&id) {
                self.ready.insert(id, result);
            }
        }
    }

    pub(crate) fn receive(&mut self) -> Result<Message<T>, Error> {
        loop {
            // Collect everything already sent, so a finished job is never reported as expired.
            self.drain();
            let id = self.ready.keys().next().copied();
            if let Some(id) = id
                && let Some(result) = self.ready.remove(&id)
            {
                self.pending.remove(&id);
                return Ok((id, result));
            }
            self.shared.check()?;
            let remaining = self.shared.remaining().map(Duration::from_secs_f64);
            let received = {
                let receiver = locked(&self.receiver);
                if let Some(limit) = remaining {
                    receiver.recv_timeout(limit).map_err(|error| match error {
                        mpsc::RecvTimeoutError::Timeout => Error::Timeout,
                        mpsc::RecvTimeoutError::Disconnected => Error::Disconnected,
                    })
                } else {
                    receiver.recv().map_err(|_| Error::Disconnected)
                }
            }?;
            if self.pending.contains(&received.0) {
                self.ready.insert(received.0, received.1);
            }
        }
    }
    /// Wait without the interpreter for the next completion; its failure keeps the job ID.
    pub(crate) fn take_ready(&mut self, py: Python<'_>) -> PyResult<(usize, T)> {
        if self.closed || self.pending.is_empty() {
            return Err(PyValueError::new_err("Empty/closed native work queue"));
        }
        let (id, result) = py.detach(|| self.receive())?;
        result
            .map(|built| (id, built))
            .map_err(|error| crate::errors::failed_job(py, id, error))
    }

    pub(crate) fn close(&mut self) {
        self.closed = true;
        self.shared.cancelled.store(true, Ordering::Relaxed);
        let mut active = locked(&self.shared.active);
        while *active > 0 {
            active = self
                .shared
                .done
                .wait(active)
                .unwrap_or_else(|e| e.into_inner());
        }
        drop(active);
        self.pending.clear();
        self.ready.clear();
        for _ in locked(&self.receiver).try_iter() {}
    }

    pub(crate) fn workers_used(&self) -> usize {
        locked(&self.shared.workers).len()
    }

    pub(crate) fn active_jobs(&self) -> usize {
        *locked(&self.shared.active)
    }
}

impl<T> Drop for Queue<T> {
    fn drop(&mut self) {
        self.shared.cancelled.store(true, Ordering::Relaxed);
    }
}

struct CoarseTemplate {
    layout: crate::adaptive::Layout,
    diffusion: OnceLock<Result<crate::adaptive::DiffusionTopology, Error>>,
}

#[pyclass]
pub struct LayoutQueue {
    jobs: Queue<Built>,
    screen: bool,
    contexts: Vec<(Arc<Vec<Point>>, Point)>,
    coarse: BTreeMap<usize, CoarseContext>,
    constraints: BTreeMap<ShapeKey, (crate::coarse::RimConstraints, Option<Arc<CoarseTemplate>>)>,
    constraint_vertices: usize,
    template_vertices: usize,
    ranking: Option<Arc<crate::flow::OutsideContext>>,
    owner: Arc<()>,
}

impl LayoutQueue {
    pub(crate) fn add_boundary(&mut self, ring: Arc<Vec<Point>>, normal: Point) -> PyResult<usize> {
        if self.jobs.closed
            || ring.len() < 4
            || ring
                .iter()
                .flatten()
                .chain(normal.iter())
                .any(|x| !x.is_finite())
        {
            return Err(PyValueError::new_err("Invalid native queue context"));
        }
        // Worker acceptance certificates carry this queue's fixed symmetry policy.
        // Keep the goal normal fixed too; unvalidated queues may still mix normals.
        if self.jobs.validates_quads()
            && self
                .contexts
                .first()
                .is_some_and(|(_, goal)| *goal != normal)
        {
            return Err(PyValueError::new_err(
                "Validated queue contexts require one normal",
            ));
        }
        let id = self.contexts.len();
        self.contexts.push((ring, normal));
        Ok(id)
    }

    pub(crate) fn boundary(&self, context: usize) -> PyResult<&[Point]> {
        self.contexts
            .get(context)
            .map(|(p, _)| p.as_slice())
            .ok_or_else(|| Error::Invalid("Unknown boundary context").into())
    }

    pub(crate) fn shared_context(
        &self,
        context: usize,
    ) -> PyResult<(Arc<Vec<Point>>, Point, Arc<crate::flow::OutsideContext>)> {
        let (ring, normal) = self
            .contexts
            .get(context)
            .ok_or(Error::Invalid("Unknown shared context"))?;
        let outside = self
            .ranking
            .as_ref()
            .ok_or(Error::Invalid("Missing shared ranking context"))?;
        Ok((ring.clone(), *normal, outside.clone()))
    }

    /// Only a previously validated immutable queue context can take this path.
    pub(crate) fn add_shared_context(
        &mut self,
        ring: Arc<Vec<Point>>,
        normal: Point,
        outside: Arc<crate::flow::OutsideContext>,
    ) -> usize {
        let id = self.contexts.len();
        self.contexts.push((ring, normal));
        self.ranking = Some(outside);
        id
    }
    pub(crate) fn add_constructed_context(
        &mut self,
        full: usize,
        starts: Vec<usize>,
        spacing: usize,
        spec: Spec,
    ) -> PyResult<usize> {
        let (boundary, normal) = self
            .contexts
            .get(full)
            .ok_or(Error::Invalid("Unknown full boundary context"))?;
        let boundary = boundary.clone();
        let normal = *normal;
        let ring = starts.iter().map(|&i| boundary[i]).collect();
        let context = self.add_context(ring, normal)?;
        self.coarse.insert(
            context,
            CoarseContext {
                boundary,
                starts,
                spacing,
                screen: None,
                specs: CoarseSpecs::Fixed(Some(spec)),
                spacing_independent: Arc::new(AtomicBool::new(true)),
            },
        );
        Ok(context)
    }
    fn submit_generated(
        &mut self,
        context: usize,
        spec: Spec,
        spans: Option<(Vec<usize>, usize, Arc<AtomicBool>)>,
    ) -> PyResult<usize> {
        let (job, ring, normal) = self.reserve(context)?;
        let id = job.id;
        let screen = self.screen;
        job.launch(move |shared| {
            shared.check()?;
            let layout = crate::layout::generate(&spec, ring.len(), || shared.check())?;
            shared.generated.fetch_add(1, Ordering::Relaxed);
            shared.check()?;
            let input = position(&ring, &layout);
            if let Some((starts, count, independent)) = spans {
                let end = crate::budget::deadline(
                    std::time::Instant::now(),
                    shared.remaining(),
                    "Invalid coarse screening deadline",
                )?;
                let (possible, anchored) =
                    crate::coarse::compatibility(&input.2, &starts, count, end)?;
                if !anchored {
                    independent.store(false, Ordering::Relaxed);
                }
                if !possible {
                    return Ok(Next::Complete((input.1, input.2, Vec::new())));
                }
            }
            Ok(Next::Fit(input, normal, screen))
        });
        Ok(id)
    }
    pub(crate) fn screen_rotations(&mut self, context: usize, maps: Vec<Vec<usize>>) {
        let source = self
            .coarse
            .get_mut(&context)
            .expect("registered coarse source");
        let n = source.boundary.len();
        let starts = &source.starts;
        let spans = (0..starts.len())
            .map(|i| (starts[(i + 1) % starts.len()] + n - starts[i]) % n)
            .collect();
        source.screen = Some((spans, maps));
    }
    pub(crate) fn equivalent_coarse_contexts(&self, first: usize, second: usize) -> bool {
        let (Some(first), Some(second)) = (self.coarse.get(&first), self.coarse.get(&second))
        else {
            return false;
        };
        Arc::ptr_eq(&first.boundary, &second.boundary)
            && matches!(
                (&first.specs, &second.specs),
                (CoarseSpecs::Sampled(_), CoarseSpecs::Sampled(_))
            )
            && first.starts == second.starts
            && (first.spacing == second.spacing
                || first.spacing_independent.load(Ordering::Relaxed))
    }

    pub(crate) fn coarse_spacing_independent(&self) -> bool {
        self.coarse
            .values()
            .all(|source| source.spacing_independent.load(Ordering::Relaxed))
    }

    pub(crate) fn completed(
        &mut self,
        py: Python<'_>,
    ) -> Result<(usize, Result<Fitted, Error>), Error> {
        let owner = self
            .jobs
            .shared
            .quad_policy
            .as_ref()
            .map(|_| self.owner.clone());
        py.detach(|| self.jobs.receive())
            .map(|(id, built)| (id, built.map(|built| Fitted { built, owner })))
    }

    pub(crate) fn stats(&self) -> (usize, usize, usize, usize) {
        (
            self.jobs.workers_used(),
            self.jobs.shared.generated.load(Ordering::Relaxed),
            self.jobs.shared.fitted.load(Ordering::Relaxed),
            self.jobs.active_jobs(),
        )
    }

    pub(crate) fn check(&self) -> Result<(), Error> {
        self.jobs.check()
    }

    pub(crate) fn remaining(&self) -> Option<f64> {
        self.jobs.shared.remaining()
    }

    fn valid_batch(&mut self) -> Result<ReadyBatch<Built>, CompletionFailure> {
        let mut discarded = Vec::new();
        while !self.jobs.pending.is_empty() && discarded.len() < self.jobs.capacity {
            let (id, result) = match self.jobs.receive() {
                Ok(row) => row,
                Err(error) if discarded.is_empty() => return Err((None, error)),
                Err(_) => break,
            };
            match result {
                Ok(built) if built.2.is_empty() => discarded.push(id),
                Ok(built) => return Ok((discarded, Some((id, built)))),
                Err(error) if discarded.is_empty() => return Err((Some(id), error)),
                Err(error) => {
                    // Return consumed IDs before surfacing the next error; no admission leaks.
                    self.jobs.pending.insert(id);
                    self.jobs.ready.insert(id, Err(error));
                    break;
                }
            }
        }
        Ok((discarded, None))
    }

    fn reserve(&mut self, context: usize) -> PyResult<(Job, Arc<Vec<Point>>, Point)> {
        let (ring, normal) = self
            .contexts
            .get(context)
            .ok_or_else(|| PyValueError::new_err("Unknown native queue context"))?;
        let ring = ring.clone();
        let normal = *normal;
        Ok((self.jobs.reserve()?, ring, normal))
    }
}

#[pymethods]
impl LayoutQueue {
    #[new]
    #[pyo3(signature=(seconds=None, capacity=64, screen=false, validate_quads=false, masks=Vec::new(), tolerance=1e-5))]
    pub(crate) fn new(
        seconds: Option<f64>,
        capacity: usize,
        screen: bool,
        validate_quads: bool,
        masks: Vec<u8>,
        tolerance: f64,
    ) -> PyResult<Self> {
        if masks.iter().any(|&m| m == 0 || m > 7) || !tolerance.is_finite() || tolerance <= 0. {
            return Err(PyValueError::new_err("Invalid queue symmetry validation"));
        }
        let mut jobs = Queue::new(seconds, capacity)?;
        if validate_quads {
            jobs.set_quad_policy(masks, tolerance)?;
        }
        Ok(Self {
            screen,
            jobs,
            contexts: Vec::new(),
            coarse: BTreeMap::new(),
            constraints: BTreeMap::new(),
            constraint_vertices: 0,
            template_vertices: 0,
            ranking: None,
            owner: Arc::new(()),
        })
    }
    pub(crate) fn add_context(&mut self, ring: Vec<Point>, normal: Point) -> PyResult<usize> {
        self.add_boundary(Arc::new(ring), normal)
    }

    #[pyo3(signature=(full_context, starts, spacing, regular_only=false, spec_limit=None))]
    pub(crate) fn add_coarse_context(
        &mut self,
        py: Python<'_>,
        full_context: usize,
        starts: Vec<usize>,
        spacing: usize,
        regular_only: bool,
        spec_limit: Option<usize>,
    ) -> PyResult<usize> {
        let (boundary, normal) = self
            .contexts
            .get(full_context)
            .ok_or_else(|| PyValueError::new_err("Unknown full boundary context"))?;
        if self.jobs.shared.quad_policy.is_none()
            || spacing == 0
            || starts.len() < 4
            || starts.iter().any(|&i| i >= boundary.len())
            || starts.iter().collect::<BTreeSet<_>>().len() != starts.len()
        {
            return Err(PyValueError::new_err("Invalid coarse context"));
        }
        let boundary = boundary.clone();
        let ring: Vec<Point> = starts.iter().map(|&i| boundary[i]).collect();
        let specs = py.detach(|| {
            crate::partition::Specs::new(&ring, regular_only, spec_limit, &|| {
                self.jobs.shared.check()
            })
        })?;
        let id = self.add_context(ring, *normal)?;
        self.coarse.insert(
            id,
            CoarseContext {
                boundary,
                starts,
                spacing,
                screen: None,
                specs: CoarseSpecs::Sampled(specs),
                spacing_independent: Arc::new(AtomicBool::new(true)),
            },
        );
        Ok(id)
    }

    pub(crate) fn submit_coarse(&mut self, context: usize) -> PyResult<Option<usize>> {
        if self.jobs.closed || self.jobs.pending.len() >= self.jobs.capacity {
            return Err(PyValueError::new_err("Closed/full native work queue"));
        }
        self.jobs.check()?;
        let source = self
            .coarse
            .get_mut(&context)
            .ok_or_else(|| PyValueError::new_err("Unknown coarse context"))?;
        let Some(spec) = source.specs.next() else {
            return Ok(None);
        };
        if let Some((spans, maps)) = &source.screen {
            let key = (spec.0, spec.1, spec.2.clone());
            let end = crate::budget::deadline(
                std::time::Instant::now(),
                self.jobs.shared.remaining(),
                "Invalid coarse screening deadline",
            )?;
            // Rim summaries scale with the boundary, while a full grid can be
            // quadratic. Bound the two independently so small rims reuse later
            // rotations without retaining their entire portfolios of fitted grids.
            if !self.constraints.contains_key(&key)
                && self.constraint_vertices + spans.len() <= 262144
            {
                self.constraint_vertices += spans.len();
                let layout =
                    crate::layout::generate(&spec, spans.len(), || self.jobs.shared.check())?;
                let constraints = crate::coarse::RimConstraints::new(&layout.4, spans.len(), end)?;
                let template = if self.template_vertices + layout.3.len() <= 65536 {
                    self.template_vertices += layout.3.len();
                    Some(Arc::new(CoarseTemplate {
                        layout,
                        diffusion: OnceLock::new(),
                    }))
                } else {
                    None
                };
                self.constraints
                    .insert(key.clone(), (constraints, template));
            }
            if let Some((shape, template)) = self.constraints.get_mut(&key) {
                let (possible, anchored) =
                    shape.admission(&spec, spans, maps, || self.jobs.shared.check())?;
                if !anchored {
                    source.spacing_independent.store(false, Ordering::Relaxed);
                }
                if !possible {
                    // The caller already knows this result. Keep the logical job in
                    // submission order without a worker, channel send or wakeup.
                    let id = self.jobs.next_id;
                    self.jobs.next_id += 1;
                    self.jobs.pending.insert(id);
                    self.jobs
                        .ready
                        .insert(id, Ok((Vec::new(), Vec::new(), Vec::new())));
                    return Ok(Some(id));
                }
                if let Some(template) = template.clone() {
                    let (job, ring, normal) = self.reserve(context)?;
                    let id = job.id;
                    let screen = self.screen;
                    job.run(move |shared| {
                        shared.check()?;
                        let diffusion = template
                            .diffusion
                            .get_or_init(|| {
                                crate::adaptive::DiffusionTopology::new(
                                    ring.len(),
                                    template.layout.3.len(),
                                    &template.layout.4,
                                    &|| shared.check(),
                                )
                            })
                            .as_ref()
                            .map_err(|e| *e)?;
                        let input = crate::adaptive::position_at(&ring, &template.layout, spec.3);
                        shared.generated.fetch_add(1, Ordering::Relaxed);
                        let trials = fit_with_topology(
                            &input,
                            normal,
                            screen,
                            shared,
                            Some((diffusion, spec.3)),
                        )?;
                        shared.fitted.fetch_add(1, Ordering::Relaxed);
                        Ok((input.1, input.2, trials))
                    });
                    return Ok(Some(id));
                }
                return self.submit_generated(context, spec, None).map(Some);
            }
        }
        let spans = (
            source.starts.clone(),
            source.boundary.len(),
            source.spacing_independent.clone(),
        );
        self.submit_generated(context, spec, Some(spans)).map(Some)
    }

    pub(crate) fn expand(
        &self,
        py: Python<'_>,
        context: usize,
        fitted: &Fitted,
    ) -> PyResult<Option<Expanded>> {
        let coarse = self
            .coarse
            .get(&context)
            .ok_or_else(|| PyValueError::new_err("Unknown coarse context"))?;
        if !fitted
            .owner
            .as_ref()
            .is_some_and(|owner| Arc::ptr_eq(owner, &self.owner))
        {
            return Err(PyValueError::new_err("Fit was not validated by this queue"));
        }
        let normal = self.contexts[context].1;
        let shared = &self.jobs.shared;
        py.detach(|| -> Result<Option<Expanded>, Error> {
            shared.check()?;
            let Some(points) = fitted.built.2.first() else {
                return Ok(None);
            };
            let end = crate::budget::deadline(
                std::time::Instant::now(),
                shared.remaining(),
                "Invalid expansion deadline",
            )?;
            let geometry = crate::coarse::expand(
                points.iter().map(|p| p.map(f64::from)).collect(),
                fitted.built.1.clone(),
                coarse.boundary.iter().map(|p| p.map(f64::from)).collect(),
                coarse.starts.clone(),
                coarse.spacing,
                end,
            )?;
            let Some((positions, faces)) = geometry else {
                return Ok(None);
            };
            let (masks, tolerance) = shared
                .quad_policy
                .as_ref()
                .ok_or(Error::Invalid("Coarse queue requires quad validation"))?;
            if !masks.is_empty()
                && crate::reflection::maps(
                    &positions,
                    &faces,
                    masks,
                    *tolerance,
                    shared.remaining(),
                )?
                .is_none()
            {
                return Ok(None);
            }
            let points: Vec<Point> = positions.into_iter().map(|p| p.map(|v| v as f32)).collect();
            let valid =
                crate::validation::quad_checks_owned(&points, &faces, normal, &|| shared.check())?
                    .is_some_and(|(valid, _)| valid);
            Ok(Some(Expanded {
                input: Arc::new((coarse.boundary.len(), points, faces)),
                valid,
                reflections: Arc::new(OnceLock::new()),
            }))
        })
        .map_err(PyErr::from)
    }

    pub(crate) fn submit_expansion(
        &mut self,
        context: usize,
        expanded: &Expanded,
    ) -> PyResult<usize> {
        let (ring, normal) = self
            .contexts
            .get(context)
            .ok_or_else(|| PyValueError::new_err("Unknown native queue context"))?;
        if ring.len() != expanded.input.0 || **ring != expanded.input.1[..expanded.input.0] {
            return Err(PyValueError::new_err(
                "Expansion does not match full boundary",
            ));
        }
        let normal = *normal;
        let input = expanded.input.clone();
        let screen = self.screen;
        self.jobs.submit(move |shared| {
            let trials = fit_trials(&input, normal, screen, shared)?;
            shared.fitted.fetch_add(1, Ordering::Relaxed);
            Ok((input.1.clone(), input.2.clone(), trials))
        })
    }

    pub(crate) fn set_ranking(
        &mut self,
        py: Python<'_>,
        context: usize,
        outside: crate::flow::OutsideInput,
    ) -> PyResult<()> {
        let (ring, _) = self
            .contexts
            .get(context)
            .ok_or_else(|| PyValueError::new_err("Unknown ranking context"))?;
        let geometry = (ring.iter().map(|p| p.map(f64::from)).collect(), Vec::new());
        let outside = crate::flow::OutsideContext::new(outside);
        py.detach(|| outside.validate_candidate(&geometry, &|| self.jobs.check()))?;
        self.ranking = Some(Arc::new(outside));
        Ok(())
    }

    pub(crate) fn rank(
        &self,
        py: Python<'_>,
        expanded: &Expanded,
    ) -> PyResult<crate::flow::LayoutAssessment> {
        let outside = self
            .ranking
            .as_ref()
            .ok_or_else(|| PyValueError::new_err("Missing candidate ranking context"))?;
        py.detach(|| crate::flow::rank_input(&expanded.input, outside, &|| self.jobs.check()))
            .map_err(PyErr::from)
    }

    pub(crate) fn accepted_fit(
        &self,
        context: usize,
        fitted: &Fitted,
    ) -> PyResult<Option<Expanded>> {
        self.jobs.check()?;
        let (ring, _) = self
            .contexts
            .get(context)
            .ok_or_else(|| PyValueError::new_err("Unknown fitting context"))?;
        if !self.jobs.validates_quads() {
            return Err(PyValueError::new_err(
                "Owned acceptance requires validated quad jobs",
            ));
        }
        fitted.accepted(ring, &self.owner)
    }

    pub(crate) fn submit_layout(&mut self, context: usize, spec: Spec) -> PyResult<usize> {
        self.submit_generated(context, spec, None)
    }

    pub(crate) fn submit_fit(
        &mut self,
        context: usize,
        points: Vec<Point>,
        faces: Vec<Vec<usize>>,
    ) -> PyResult<usize> {
        let boundary = self
            .contexts
            .get(context)
            .ok_or_else(|| PyValueError::new_err("Unknown native queue context"))?
            .0
            .len();
        if boundary > points.len()
            || points.iter().flatten().any(|x| !x.is_finite())
            || faces.iter().any(|f| {
                f.len() < 3
                    || f.iter().any(|&i| i >= points.len())
                    || f.iter().collect::<BTreeSet<_>>().len() != f.len()
            })
        {
            return Err(PyValueError::new_err("Invalid native queue fit"));
        }
        let (job, _, normal) = self.reserve(context)?;
        let id = job.id;
        let screen = self.screen;
        job.run(move |shared| fitted_job((boundary, points, faces), normal, screen, shared));
        Ok(id)
    }
    fn take_ready(&mut self, py: Python<'_>) -> PyResult<(usize, Fitted)> {
        let owner = self
            .jobs
            .shared
            .quad_policy
            .as_ref()
            .map(|_| self.owner.clone());
        self.jobs
            .take_ready(py)
            .map(|(id, built)| (id, Fitted { built, owner }))
    }
    pub(crate) fn close(&mut self, py: Python<'_>) {
        py.detach(|| self.jobs.close());
    }

    fn take_valid_batch(&mut self, py: Python<'_>) -> PyResult<ReadyBatch<Fitted>> {
        if self.jobs.pending.is_empty() || self.jobs.closed {
            return Err(PyValueError::new_err("Empty/closed native work queue"));
        }
        let owner = self
            .jobs
            .shared
            .quad_policy
            .as_ref()
            .map(|_| self.owner.clone());
        py.detach(|| self.valid_batch())
            .map(|(discarded, ready)| {
                (
                    discarded,
                    ready.map(|(id, built)| (id, Fitted { built, owner })),
                )
            })
            .map_err(|(id, error)| match id {
                Some(id) => crate::errors::failed_job(py, id, error),
                None => error.into(),
            })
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
    #[getter]
    fn generated(&self) -> usize {
        self.jobs.shared.generated.load(Ordering::Relaxed)
    }
    #[getter]
    fn fitted(&self) -> usize {
        self.jobs.shared.fitted.load(Ordering::Relaxed)
    }
}

#[cfg(test)]
#[path = "../../tests/work_queue.rs"]
pub(crate) mod tests;
