// SPDX-License-Identifier: CC0-1.0
//! Relative API time budgets: validation, expiry checks and monotonic deadlines.
//!
//! At this boundary `None` means unlimited and a number is the time *remaining*, so 0 means
//! already expired. The user-facing Max Search Time, where 0 means unlimited, is translated
//! to `None` in Python (`budget.py`) before any engine call.
use crate::errors::Error;
use pyo3::prelude::*;
use std::sync::{
    Arc,
    atomic::{AtomicU64, Ordering},
};
use std::time::{Duration, Instant};

thread_local! {
    static SURFACE_FIT: std::cell::Cell<(f64, f64)> = const { std::cell::Cell::new((1., 8.)) };
    static FIRST_VALID: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    static FILL_STARTED: std::cell::Cell<Option<Instant>> = const { std::cell::Cell::new(None) };
    static SEARCH_STOP: std::cell::RefCell<Option<Arc<SearchStop>>> = const { std::cell::RefCell::new(None) };
}

/// Deadline shared by a coordinator and its workers. It also ends when the stop of the
/// search that started the coordinator ends, so cancelling an outer search reaches
/// the workers of every search nested in it.
pub(crate) struct SearchStop {
    start: Instant,
    deadline_ns: AtomicU64,
    parent: Option<Arc<SearchStop>>,
    project_rows: bool,
}

impl SearchStop {
    pub(crate) fn shorten(&self, seconds: f64) {
        let deadline = self.start.elapsed().as_secs_f64() + seconds;
        self.deadline_ns
            .fetch_min((deadline * 1e9) as u64, Ordering::Relaxed);
    }

    pub(crate) fn cancel(&self) {
        self.deadline_ns.store(0, Ordering::Relaxed);
    }

    /// Whether this stop or any stop it inherits has passed its deadline at `now`, which
    /// is when [`Self::remaining`] reaches zero. Cheaper: a cancelled stop needs no clock.
    fn expired_at(&self, now: Instant) -> bool {
        let deadline = self.deadline_ns.load(Ordering::Relaxed);
        deadline == 0
            || deadline != u64::MAX
                && deadline as f64 * 1e-9 <= now.duration_since(self.start).as_secs_f64()
            || self
                .parent
                .as_ref()
                .is_some_and(|stop| stop.expired_at(now))
    }

    fn remaining(&self) -> Option<f64> {
        let deadline = self.deadline_ns.load(Ordering::Relaxed);
        let own = (deadline != u64::MAX)
            .then(|| (deadline as f64 * 1e-9 - self.start.elapsed().as_secs_f64()).max(0.));
        let parent = self.parent.as_ref().and_then(|stop| stop.remaining());
        match (own, parent) {
            (Some(own), Some(parent)) => Some(own.min(parent)),
            (own, parent) => own.or(parent),
        }
    }
}

pub(crate) fn with_search_stop<T>(stop: Arc<SearchStop>, work: impl FnOnce() -> T) -> T {
    struct Restore(Option<Arc<SearchStop>>);
    impl Drop for Restore {
        fn drop(&mut self) {
            SEARCH_STOP.replace(self.0.take());
        }
    }
    let _restore = Restore(SEARCH_STOP.replace(Some(stop)));
    work()
}

/// Set the acceptance target and scoring weight together for the operation.
#[pyo3::pyfunction]
pub(crate) fn set_surface_fit(target: f64, weight: f64) -> PyResult<(f64, f64)> {
    if !target.is_finite() || target <= 0. {
        return Err(Error::Invalid("Invalid surface tolerance").into());
    }
    if !weight.is_finite() || weight < 0. {
        return Err(Error::Invalid("Invalid surface fit weight").into());
    }
    Ok(SURFACE_FIT.replace((target, weight)))
}

// Only the operator thread and the fill coordinators it starts schedule refinement.
// Inner workers receive ordinary relative budgets.
#[pyo3::pyfunction]
#[pyo3(signature=(elapsed, first_valid=false))]
pub(crate) fn set_fill_elapsed(elapsed: Option<f64>, first_valid: bool) -> pyo3::PyResult<()> {
    let start = elapsed
        .map(|s| {
            Duration::try_from_secs_f64(s)
                .ok()
                .and_then(|d| Instant::now().checked_sub(d))
                .ok_or(Error::Invalid("Invalid fill elapsed time"))
        })
        .transpose()?;
    FILL_STARTED.set(start);
    FIRST_VALID.set(first_valid);
    Ok(())
}

pub(crate) fn with_surface_fit<T>(
    value: (f64, f64, crate::candidate_audit::Journal),
    work: impl FnOnce() -> T,
) -> T {
    struct Restore((f64, f64));
    impl Drop for Restore {
        fn drop(&mut self) {
            SURFACE_FIT.set(self.0);
        }
    }
    let _restore = Restore(SURFACE_FIT.replace((value.0, value.1)));
    crate::candidate_audit::scoped(value.2, work)
}

/// The operator's refinement policy as it stands, for a coordinator on another thread.
pub(crate) fn current_refinement() -> (Option<Instant>, bool) {
    (FILL_STARTED.get(), FIRST_VALID.get())
}

pub(crate) fn with_refinement<T>(
    (start, first_valid): (Option<Instant>, bool),
    work: impl FnOnce() -> T,
) -> T {
    struct Restore(Option<Instant>, bool);
    impl Drop for Restore {
        fn drop(&mut self) {
            FILL_STARTED.set(self.0);
            FIRST_VALID.set(self.1);
        }
    }
    let _restore = Restore(
        FILL_STARTED.replace(start),
        FIRST_VALID.replace(first_valid),
    );
    work()
}

pub(crate) fn refinement_window(worst: f64) -> f64 {
    if worst > 5. { 2. } else { 1. }
}

pub(crate) fn refinement_left(window: f64) -> Option<f64> {
    if FIRST_VALID.get() {
        return Some(0.);
    }
    FILL_STARTED
        .get()
        .map(|start| (window - start.elapsed().as_secs_f64()).max(0.))
}

/// Shorten only the deadline. Preserve the probe, constraints and scoring parameters.
pub(crate) fn refined_budget(hard: Budget, worst: f64) -> Budget {
    match refinement_left(refinement_window(worst)) {
        Some(left) => Budget {
            start: Instant::now(),
            seconds: Some(hard.remaining().map_or(left, |s| s.min(left))),
            ..hard
        },
        None => hard,
    }
}

pub(crate) fn refinement_finished(worst: f64) -> bool {
    refinement_left(refinement_window(worst)) == Some(0.)
}

/// The window the work still running gets once an alternative has a usable result, while
/// the operator's refinement policy runs; `None` when each search returns its best layout.
pub(crate) fn alternative_window() -> Option<f64> {
    let (started, first_valid) = current_refinement();
    if first_valid {
        Some(0.)
    } else {
        started.map(|_| refinement_window(0.))
    }
}

/// A panic is resumed by the coordinator only after every worker is joined, so it ends
/// the shared search instead of leaving the other workers to spend their budgets.
struct CancelOnPanic(Arc<SearchStop>);
impl Drop for CancelOnPanic {
    fn drop(&mut self) {
        if std::thread::panicking() {
            self.0.cancel();
        }
    }
}

/// Run `work` on its own thread with the budget's remaining time under `stop`, carrying the
/// caller's surface settings and refinement policy.
fn spawn_under<'scope, T: Send + 'scope>(
    scope: &'scope std::thread::Scope<'scope, '_>,
    budget: &Budget,
    stop: &Arc<SearchStop>,
    work: impl FnOnce(&Budget) -> T + Send + 'scope,
) -> std::thread::ScopedJoinHandle<'scope, T> {
    let budget = budget.clone().with_stop(stop);
    let stop = stop.clone();
    let refinement = current_refinement();
    scope.spawn(move || {
        let _cancel = CancelOnPanic(stop.clone());
        with_search_stop(stop, || {
            with_surface_fit(budget.surface_fit(), || {
                with_refinement(refinement, || work(&budget))
            })
        })
    })
}

fn joined<T>(handle: std::thread::ScopedJoinHandle<'_, T>) -> T {
    handle
        .join()
        .unwrap_or_else(|panic| std::panic::resume_unwind(panic))
}

/// Coordinators that process results while attached must release Python even when
/// spawning a later worker or processing a result unwinds.
pub(crate) struct PythonWorkers<'scope, 'py> {
    py: Python<'py>,
    stop: Arc<SearchStop>,
    pub(crate) handles: Vec<std::thread::ScopedJoinHandle<'scope, ()>>,
}

impl<'scope, 'py> PythonWorkers<'scope, 'py> {
    pub(crate) fn new(py: Python<'py>, stop: &Arc<SearchStop>) -> Self {
        Self {
            py,
            stop: stop.clone(),
            handles: Vec::new(),
        }
    }
}

impl Drop for PythonWorkers<'_, '_> {
    fn drop(&mut self) {
        self.stop.cancel();
        let handles = std::mem::take(&mut self.handles);
        self.py.detach(move || {
            for handle in handles {
                let _ = handle.join();
            }
        });
    }
}

/// One of the independent jobs [`together`] runs.
pub(crate) type Job<'a, T> = Box<dyn FnOnce(&Budget) -> T + Send + 'a>;

/// Run independent jobs together, each on its own thread with the whole remaining budget,
/// and return their results in job order, instead of running them one after another with
/// a share of the deadline each. Once one has a usable result, the jobs still running get
/// the refinement window, as the families still running do after a fill's first usable
/// candidate. The wait releases Python.
pub(crate) fn together<T: Send>(
    py: Python<'_>,
    budget: &Budget,
    jobs: Vec<Job<'_, T>>,
    usable: impl Fn(&T) -> bool + Sync,
) -> Vec<T> {
    let window = alternative_window();
    together_in_window(py, budget, jobs, usable, |_| window)
}

/// Restrict optional work after a usable result, including within a search
/// that otherwise evaluates every strategy.
pub(crate) fn together_in_window<T: Send>(
    py: Python<'_>,
    budget: &Budget,
    jobs: Vec<Job<'_, T>>,
    usable: impl Fn(&T) -> bool + Sync,
    window: impl Fn(&Budget) -> Option<f64> + Sync,
) -> Vec<T> {
    let stop = budget.nested_stop();
    py.detach(|| {
        std::thread::scope(|scope| {
            let usable = &usable;
            let window = &window;
            let handles: Vec<_> = jobs
                .into_iter()
                .map(|job| {
                    let cut = stop.clone();
                    spawn_under(scope, budget, &stop, move |budget| {
                        let result = job(budget);
                        if let Some(window) = window(budget)
                            && usable(&result)
                        {
                            cut.shorten(window);
                        }
                        result
                    })
                })
                .collect();
            handles.into_iter().map(joined).collect()
        })
    })
}

/// Run alternatives listed in preference order together, each on its own thread with the
/// whole remaining budget, and return their results in that order, instead of starting
/// each one after the alternative before it fails. `limit` gives, for a finished result,
/// the seconds the alternatives listed after it still get: zero when none of them can be
/// chosen over it, `None` when they keep the deadline. An alternative listed before it
/// keeps the whole deadline, so the preference order decides between two usable results
/// and never which thread finished first. The wait releases Python.
pub(crate) fn in_order<T: Send>(
    py: Python<'_>,
    budget: &Budget,
    jobs: Vec<Job<'_, T>>,
    limit: impl Fn(&T) -> Option<f64> + Sync,
) -> Vec<T> {
    let group = budget.nested_stop();
    let shared = budget.clone().with_stop(&group);
    let own: Vec<_> = jobs.iter().map(|_| shared.nested_stop()).collect();
    py.detach(|| {
        std::thread::scope(|scope| {
            let (limit, own, group) = (&limit, &own, &group);
            let handles: Vec<_> = jobs
                .into_iter()
                .enumerate()
                .map(|(index, job)| {
                    spawn_under(scope, &shared, &own[index], move |budget| {
                        let _cancel = CancelOnPanic(group.clone());
                        let result = job(budget);
                        if let Some(seconds) = limit(&result) {
                            for later in &own[index + 1..] {
                                later.shorten(seconds);
                            }
                        }
                        result
                    })
                })
                .collect();
            handles.into_iter().map(joined).collect()
        })
    })
}

/// Run alternatives listed in preference order under the operator's effort policy. Accept
/// First Found keeps the most preferred usable result, so a usable result ends only the
/// alternatives after it; otherwise every alternative runs until one is usable and then
/// gets the refinement window, or runs to completion when the policy has no window.
pub(crate) fn compete<T: Send>(
    py: Python<'_>,
    budget: &Budget,
    jobs: Vec<Job<'_, T>>,
    usable: impl Fn(&T) -> bool + Sync,
) -> Vec<T> {
    if current_refinement().1 {
        in_order(py, budget, jobs, |result| usable(result).then_some(0.))
    } else {
        together(py, budget, jobs, usable)
    }
}

/// [`in_order`] on the Rayon pool, for alternatives that never attach to Python.
/// Workers inherit the caller's refinement policy for nested contests.
pub(crate) fn in_order_pool<I: Send, T: Send>(
    budget: &Budget,
    items: Vec<I>,
    work: impl Fn(I, &Budget) -> T + Sync,
    limit: impl Fn(&T) -> Option<f64> + Sync,
) -> Vec<T> {
    use rayon::prelude::*;
    // Nested row contests need the caller's First Found policy even on another worker.
    let refinement = current_refinement();
    let group = budget.nested_stop();
    let shared = budget.clone().with_stop(&group);
    let own: Vec<_> = items.iter().map(|_| shared.nested_stop()).collect();
    items
        .into_par_iter()
        .enumerate()
        .with_max_len(1)
        .map(|(index, item)| {
            let budget = shared.clone().with_stop(&own[index]);
            with_search_stop(own[index].clone(), || {
                with_surface_fit(budget.surface_fit(), || {
                    let result = with_refinement(refinement, || work(item, &budget));
                    if let Some(seconds) = limit(&result) {
                        for later in &own[index + 1..] {
                            later.shorten(seconds);
                        }
                    }
                    result
                })
            })
        })
        .collect()
}

/// Evaluate every item with `work` on coordinator threads, at most one per Rayon thread at
/// once (each item's work may fill the pool itself), each with the whole remaining
/// budget, and return the results in item order. Once one result is usable, the work
/// still running or not yet started gets the refinement window, as the fill contest's
/// families do. Each worker attaches to Python; the wait releases it.
pub(crate) fn concurrently<I: Send, T: Send>(
    py: Python<'_>,
    budget: &Budget,
    items: Vec<I>,
    work: impl Fn(Python<'_>, I, &Budget) -> T + Sync,
    usable: impl Fn(&T) -> bool + Sync,
) -> Vec<T> {
    let stop = budget.nested_stop();
    let window = alternative_window();
    let slots = rayon::current_num_threads().max(1);
    let count = items.len();
    let mut results: Vec<Option<T>> = (0..count).map(|_| None).collect();
    let pending = std::sync::Mutex::new(items.into_iter().enumerate());
    py.detach(|| {
        std::thread::scope(|scope| {
            let mut handles = Vec::new();
            for _ in 0..slots.min(count) {
                handles.push(spawn_under(scope, budget, &stop, |budget| {
                    let mut completed = Vec::new();
                    loop {
                        let item = pending.lock().expect("placement iterator poisoned").next();
                        let Some((index, item)) = item else { break };
                        let result = Python::attach(|py| work(py, item, budget));
                        if let Some(window) = window
                            && usable(&result)
                        {
                            stop.shorten(window);
                        }
                        completed.push((index, result));
                    }
                    completed
                }));
            }
            for handle in handles {
                for (index, result) in joined(handle) {
                    results[index] = Some(result);
                }
            }
        })
    });
    results
        .into_iter()
        .map(|result| result.expect("every item was evaluated"))
        .collect()
}

/// The budget range most entry points accept: absent, or finite seconds in `[0, 1e12]`.
/// Callers keep their own `Error::Invalid` message when this fails.
pub(crate) fn valid_seconds(seconds: Option<f64>) -> bool {
    seconds.is_none_or(|s| s.is_finite() && (0.0..=1e12).contains(&s))
}

/// Elapsed time against an optional budget in seconds; `None` never expires.
#[derive(Clone)]
pub(crate) struct Budget {
    pub(crate) journal: crate::candidate_audit::Journal,
    pub(crate) surface_tolerance: f64,
    surface_weight: f64,
    pub(crate) prefer_closer_rows: bool,
    /// Constrain the completed reduction of a disk or a material domain.
    pub(crate) row_interval: Option<[f64; 2]>,
    /// Only a whole disk grid can satisfy a walk interval on its own.
    pub(crate) whole_grid: bool,
    pub(crate) grid_interval: Option<[f64; 2]>,
    pub(crate) project_rows: bool,
    start: Instant,
    seconds: Option<f64>,
    stop: Option<Arc<SearchStop>>,
}

impl Budget {
    pub(crate) fn surface_fit(&self) -> (f64, f64, crate::candidate_audit::Journal) {
        (
            self.surface_tolerance,
            self.surface_weight,
            self.journal.clone(),
        )
    }

    pub(crate) fn surface_cost(&self, source_gap: f64) -> f64 {
        self.surface_weight * source_gap
    }

    /// A new stop for a coordinator working within this budget's search.
    pub(crate) fn nested_stop(&self) -> Arc<SearchStop> {
        Arc::new(SearchStop {
            start: Instant::now(),
            deadline_ns: AtomicU64::new(u64::MAX),
            parent: self.stop.clone(),
            project_rows: self.project_rows,
        })
    }

    pub(crate) fn with_stop(mut self, stop: &Arc<SearchStop>) -> Self {
        self.project_rows |= stop.project_rows;
        self.stop = Some(stop.clone());
        self
    }

    pub(crate) fn checked(seconds: Option<f64>) -> Result<Self, Error> {
        if !valid_seconds(seconds) {
            return Err(Error::Invalid("Invalid time budget"));
        }
        Ok(Self::start(seconds))
    }

    /// Start timing now. Validate `seconds` first; this does not.
    pub(crate) fn start(seconds: Option<f64>) -> Self {
        Self::since(Instant::now(), seconds)
    }

    pub(crate) fn since(start: Instant, seconds: Option<f64>) -> Self {
        let stop = SEARCH_STOP.with(|stop| stop.borrow().clone());
        Self {
            start,
            seconds,
            journal: crate::candidate_audit::current(),
            surface_tolerance: SURFACE_FIT.get().0,
            surface_weight: SURFACE_FIT.get().1,
            prefer_closer_rows: false,
            row_interval: None,
            whole_grid: false,
            grid_interval: None,
            project_rows: stop.as_ref().is_some_and(|stop| stop.project_rows),
            stop,
        }
    }

    pub(crate) fn expired(&self) -> bool {
        let now = Instant::now();
        self.seconds
            .is_some_and(|s| now.duration_since(self.start).as_secs_f64() >= s)
            || self.stop.as_ref().is_some_and(|stop| stop.expired_at(now))
    }

    pub(crate) fn check(&self) -> Result<(), Error> {
        if self.expired() {
            Err(Error::Timeout)
        } else {
            Ok(())
        }
    }

    /// Spend a fraction of the remaining time while inheriting search cancellation and policy.
    pub(crate) fn fraction(&self, fraction: f64) -> Self {
        Self {
            start: Instant::now(),
            seconds: self.remaining().map(|remaining| remaining * fraction),
            ..self.clone()
        }
    }

    /// Seconds left, clamped at zero, for handing a sub-budget to another engine call.
    pub(crate) fn remaining(&self) -> Option<f64> {
        let local = self
            .seconds
            .map(|s| (s - self.start.elapsed().as_secs_f64()).max(0.0));
        match (local, self.stop.as_ref().and_then(|stop| stop.remaining())) {
            (Some(local), Some(shared)) => Some(local.min(shared)),
            (local, shared) => local.or(shared),
        }
    }
}

pub(crate) fn deadline(
    start: Instant,
    seconds: Option<f64>,
    message: &'static str,
) -> Result<Option<Instant>, Error> {
    seconds
        .map(|seconds| {
            Duration::try_from_secs_f64(seconds)
                .ok()
                .and_then(|duration| start.checked_add(duration))
                .ok_or(Error::Invalid(message))
        })
        .transpose()
}
