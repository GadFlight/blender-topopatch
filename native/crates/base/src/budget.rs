// SPDX-License-Identifier: CC0-1.0
//! Relative API time budgets: validation, expiry checks and monotonic deadlines.
//!
//! At this boundary `None` means unlimited and a number is the time *remaining*, so 0 means
//! already expired. The user-facing Max Search Time, where 0 means unlimited, is translated
//! to `None` in Python (`budget.py`) before any engine call.
use crate::errors::Error;
use std::sync::{
    Arc,
    atomic::{AtomicU64, Ordering},
};
use std::time::{Duration, Instant};

thread_local! {
    static SURFACE_FIT: std::cell::Cell<SurfaceSettings> = const { std::cell::Cell::new(SurfaceSettings::DEFAULT) };
    static FIRST_VALID: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    static FILL_STARTED: std::cell::Cell<Option<Instant>> = const { std::cell::Cell::new(None) };
    static SEARCH_STOP: std::cell::RefCell<Option<Arc<SearchStop>>> = const { std::cell::RefCell::new(None) };
}

/// Deadline shared by a coordinator and its workers. It also ends when the stop of the
/// search that started the coordinator ends, so cancelling an outer search reaches
/// the workers of every search nested in it.
pub struct SearchStop {
    start: Instant,
    deadline_ns: AtomicU64,
    parent: Option<Arc<SearchStop>>,
    project_rows: bool,
}

/// The Surface Fit Target, its scoring weight, the fold allowance and whether the gap is
/// measured exactly, with whether the user asked for an Inset's central fan and which way
/// polishing relaxes. They travel together into every budget of an operation.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SurfaceSettings {
    pub target: f64,
    pub weight: f64,
    pub allow_folds: bool,
    pub exact_gap: bool,
    pub fan_requested: bool,
    pub least_stretch: bool,
}

/// The operator's refinement policy: when the fill started, if it refines its winner, and
/// whether the first usable result ends the search (Accept First Found).
#[derive(Clone, Copy, Debug)]
pub struct Refinement {
    pub started: Option<Instant>,
    pub first_found: bool,
}

/// Elapsed time against an optional budget in seconds; `None` never expires.
#[derive(Clone)]
pub struct Budget {
    pub journal: crate::candidate_audit::Journal,
    pub surface_tolerance: f64,
    pub surface_weight: f64,
    /// Whatever Works lets a finished fill fold where its source is smooth.
    pub allow_folds: bool,
    /// Measure the gap as the Hausdorff distance rather than at sampled points.
    pub exact_gap: bool,
    /// Inset ends in a central fan, whose triangles cost nothing (`fill_score::free_triangles`).
    pub fan_requested: bool,
    /// Relax Interior and Relax Patch minimize stretch rather than average neighbors.
    pub least_stretch: bool,
    pub prefer_closer_rows: bool,
    /// Constrain the completed reduction of a disk or a material domain.
    pub row_interval: Option<[f64; 2]>,
    /// Only a whole disk grid can satisfy a walk interval on its own.
    pub whole_grid: bool,
    pub grid_interval: Option<[f64; 2]>,
    pub project_rows: bool,
    start: Instant,
    seconds: Option<f64>,
    stop: Option<Arc<SearchStop>>,
}

impl SearchStop {
    pub fn shorten(&self, seconds: f64) {
        let deadline = self.start.elapsed().as_secs_f64() + seconds;
        self.deadline_ns
            .fetch_min((deadline * 1e9) as u64, Ordering::Relaxed);
    }

    pub fn cancel(&self) {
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

pub fn with_search_stop<T>(stop: Arc<SearchStop>, work: impl FnOnce() -> T) -> T {
    struct Restore(Option<Arc<SearchStop>>);
    impl Drop for Restore {
        fn drop(&mut self) {
            SEARCH_STOP.replace(self.0.take());
        }
    }
    let _restore = Restore(SEARCH_STOP.replace(Some(stop)));
    work()
}

impl SurfaceSettings {
    const DEFAULT: Self = SurfaceSettings {
        target: 1.,
        weight: 50.,
        allow_folds: false,
        exact_gap: false,
        fan_requested: false,
        least_stretch: false,
    };
}

/// Set the acceptance target, scoring weight, fold allowance and gap measurement together
/// for the operation. With `allow_folds`, a finished fill may fold where its source is
/// smooth (Whatever Works). With `exact_gap`, the gap is the Hausdorff distance between
/// fill and source rather than the distance at sampled points (the add-on's "Use improved
/// (slow) shape matching" preference). With `fan_requested`, the triangles an Inset's
/// central fan needs cost nothing. With `least_stretch`, polishing minimizes stretch
/// (`stretch_relax`) instead of averaging neighbors.
pub fn set_surface_fit(settings: SurfaceSettings) -> Result<SurfaceSettings, Error> {
    if !settings.target.is_finite() || settings.target <= 0. {
        return Err(Error::Invalid("Invalid surface tolerance"));
    }
    if !settings.weight.is_finite() || settings.weight < 0. {
        return Err(Error::Invalid("Invalid surface fit weight"));
    }
    Ok(SURFACE_FIT.replace(settings))
}

// Only the operator thread and the fill coordinators it starts schedule refinement.
// Inner workers receive ordinary relative budgets.
pub fn set_fill_elapsed(elapsed: Option<f64>, first_valid: bool) -> Result<(), Error> {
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

/// Run `work` with `budget`'s surface settings and candidate journal, as a thread that
/// starts new budgets from the operation's settings needs them.
pub fn with_surface_fit<T>(budget: &Budget, work: impl FnOnce() -> T) -> T {
    struct Restore(SurfaceSettings);
    impl Drop for Restore {
        fn drop(&mut self) {
            SURFACE_FIT.set(self.0);
        }
    }
    let _restore = Restore(SURFACE_FIT.replace(SurfaceSettings {
        target: budget.surface_tolerance,
        weight: budget.surface_weight,
        allow_folds: budget.allow_folds,
        exact_gap: budget.exact_gap,
        fan_requested: budget.fan_requested,
        least_stretch: budget.least_stretch,
    }));
    crate::candidate_audit::scoped(budget.journal.clone(), work)
}

/// The operator's refinement policy as it stands, for a coordinator on another thread.
pub fn current_refinement() -> Refinement {
    Refinement {
        started: FILL_STARTED.get(),
        first_found: FIRST_VALID.get(),
    }
}

/// Whether the first usable result ends the search (Accept First Found).
pub fn first_found() -> bool {
    FIRST_VALID.get()
}

pub fn with_refinement<T>(refinement: Refinement, work: impl FnOnce() -> T) -> T {
    struct Restore(Refinement);
    impl Drop for Restore {
        fn drop(&mut self) {
            FILL_STARTED.set(self.0.started);
            FIRST_VALID.set(self.0.first_found);
        }
    }
    let _restore = Restore(Refinement {
        started: FILL_STARTED.replace(refinement.started),
        first_found: FIRST_VALID.replace(refinement.first_found),
    });
    work()
}

/// The share of the time left that an exhaustive search goes on for once a fill has passed,
/// or a contest looks for an unfolded one once a folded one has. Finishing needs the rest.
pub const SEARCH_SHARE: f64 = 0.8;

pub fn refinement_window(worst: f64) -> f64 {
    if worst > 5. { 2. } else { 1. }
}

pub fn refinement_left(window: f64) -> Option<f64> {
    if FIRST_VALID.get() {
        return Some(0.);
    }
    FILL_STARTED
        .get()
        .map(|start| (window - start.elapsed().as_secs_f64()).max(0.))
}

/// Shorten only the deadline. Preserve the probe, constraints and scoring parameters.
pub fn refined_budget(hard: Budget, worst: f64) -> Budget {
    match refinement_left(refinement_window(worst)) {
        Some(left) => Budget {
            start: Instant::now(),
            seconds: Some(hard.remaining().map_or(left, |s| s.min(left))),
            ..hard
        },
        None => hard,
    }
}

pub fn refinement_finished(worst: f64) -> bool {
    refinement_left(refinement_window(worst)) == Some(0.)
}

/// The window the work still running gets once an alternative has a usable result, while
/// the operator's refinement policy runs; `None` when each search returns its best layout.
pub fn alternative_window() -> Option<f64> {
    let refinement = current_refinement();
    if refinement.first_found {
        Some(0.)
    } else {
        refinement.started.map(|_| refinement_window(0.))
    }
}

/// A panic is resumed by the coordinator only after every worker is joined, so it ends
/// the shared search instead of leaving the other workers to spend their budgets.
pub struct CancelOnPanic(pub Arc<SearchStop>);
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
            with_surface_fit(&budget, || with_refinement(refinement, || work(&budget)))
        })
    })
}

fn joined<T>(handle: std::thread::ScopedJoinHandle<'_, T>) -> T {
    handle
        .join()
        .unwrap_or_else(|panic| std::panic::resume_unwind(panic))
}

/// Whether `TOPOPATCH_TRACE_FILL_WORKFLOW` asks for search timings on standard error.
pub fn tracing() -> bool {
    std::env::var_os("TOPOPATCH_TRACE_FILL_WORKFLOW").is_some()
}

/// One of the independent jobs [`together`] runs.
pub type Job<'a, T> = Box<dyn FnOnce(&Budget) -> T + Send + 'a>;

/// Run independent jobs together, each on its own thread with the whole remaining budget,
/// and return their results in job order, instead of running them one after another with
/// a share of the deadline each. Once one has a usable result, the jobs still running get
/// the refinement window, as the families still running do after a fill's first usable
/// candidate.
pub fn together<T: Send>(
    budget: &Budget,
    jobs: Vec<Job<'_, T>>,
    usable: impl Fn(&T) -> bool + Sync,
) -> Vec<T> {
    let window = alternative_window();
    together_in_window(budget, jobs, usable, |_| window)
}

/// Restrict optional work after a usable result, including within a search
/// that otherwise evaluates every strategy.
pub fn together_in_window<T: Send>(
    budget: &Budget,
    jobs: Vec<Job<'_, T>>,
    usable: impl Fn(&T) -> bool + Sync,
    window: impl Fn(&Budget) -> Option<f64> + Sync,
) -> Vec<T> {
    let stop = budget.nested_stop();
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
}

/// Run alternatives listed in preference order together, each on its own thread with the
/// whole remaining budget, and return their results in that order, instead of starting
/// each one after the alternative before it fails. `limit` gives, for a finished result,
/// the seconds the alternatives listed after it still get: zero when none of them can be
/// chosen over it, `None` when they keep the deadline. An alternative listed before it
/// keeps the whole deadline, so the preference order decides between two usable results
/// and never which thread finished first.
pub fn in_order<T: Send>(
    budget: &Budget,
    jobs: Vec<Job<'_, T>>,
    limit: impl Fn(&T) -> Option<f64> + Sync,
) -> Vec<T> {
    let group = budget.nested_stop();
    let shared = budget.clone().with_stop(&group);
    let own: Vec<_> = jobs.iter().map(|_| shared.nested_stop()).collect();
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
}

/// Run alternatives listed in preference order under the operator's effort policy. Accept
/// First Found keeps the most preferred usable result, so a usable result ends only the
/// alternatives after it; otherwise every alternative runs until one is usable and then
/// gets the refinement window, or runs to completion when the policy has no window.
pub fn compete<T: Send>(
    budget: &Budget,
    jobs: Vec<Job<'_, T>>,
    usable: impl Fn(&T) -> bool + Sync,
) -> Vec<T> {
    if first_found() {
        in_order(budget, jobs, |result| usable(result).then_some(0.))
    } else {
        together(budget, jobs, usable)
    }
}

/// [`in_order`] on the Rayon pool, for alternatives that never attach to Python.
/// Workers inherit the caller's refinement policy for nested contests.
pub fn in_order_pool<I: Send, T: Send>(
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
                with_surface_fit(&budget, || {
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
/// families do.
pub fn concurrently<I: Send, T: Send>(
    budget: &Budget,
    items: Vec<I>,
    work: impl Fn(I, &Budget) -> T + Sync,
    usable: impl Fn(&T) -> bool + Sync,
) -> Vec<T> {
    concurrently_in(
        rayon::current_num_threads().max(1),
        budget,
        items,
        work,
        usable,
    )
}

/// [`concurrently`] with at most `slots` items at once, for items that each fill the Rayon
/// pool: more of them at once only delays the first result.
pub fn concurrently_in<I: Send, T: Send>(
    slots: usize,
    budget: &Budget,
    items: Vec<I>,
    work: impl Fn(I, &Budget) -> T + Sync,
    usable: impl Fn(&T) -> bool + Sync,
) -> Vec<T> {
    let stop = budget.nested_stop();
    let window = alternative_window();
    let count = items.len();
    let mut results: Vec<Option<T>> = (0..count).map(|_| None).collect();
    let pending = std::sync::Mutex::new(items.into_iter().enumerate());
    std::thread::scope(|scope| {
        let mut handles = Vec::new();
        for _ in 0..slots.min(count) {
            handles.push(spawn_under(scope, budget, &stop, |budget| {
                let mut completed = Vec::new();
                loop {
                    let item = pending.lock().expect("placement iterator poisoned").next();
                    let Some((index, item)) = item else { break };
                    let result = work(item, budget);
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
    });
    results
        .into_iter()
        .map(|result| result.expect("every item was evaluated"))
        .collect()
}

/// The budget range most entry points accept: absent, or finite seconds in `[0, 1e12]`.
/// Callers keep their own `Error::Invalid` message when this fails.
pub fn valid_seconds(seconds: Option<f64>) -> bool {
    seconds.is_none_or(|s| s.is_finite() && (0.0..=1e12).contains(&s))
}

impl Budget {
    pub fn surface_cost(&self, source_gap: f64) -> f64 {
        self.surface_weight * source_gap
    }

    /// A new stop for a coordinator working within this budget's search.
    pub fn nested_stop(&self) -> Arc<SearchStop> {
        Arc::new(SearchStop {
            start: Instant::now(),
            deadline_ns: AtomicU64::new(u64::MAX),
            parent: self.stop.clone(),
            project_rows: self.project_rows,
        })
    }

    /// End the search this budget works under within `seconds`.
    pub fn shorten_search(&self, seconds: f64) {
        if let Some(stop) = &self.stop {
            stop.shorten(seconds);
        }
    }

    pub fn with_stop(mut self, stop: &Arc<SearchStop>) -> Self {
        self.project_rows |= stop.project_rows;
        self.stop = Some(stop.clone());
        self
    }

    pub fn checked(seconds: Option<f64>) -> Result<Self, Error> {
        if !valid_seconds(seconds) {
            return Err(Error::Invalid("Invalid time budget"));
        }
        Ok(Self::start(seconds))
    }

    /// Start timing now. Validate `seconds` first; this does not.
    pub fn start(seconds: Option<f64>) -> Self {
        Self::since(Instant::now(), seconds)
    }

    pub fn since(start: Instant, seconds: Option<f64>) -> Self {
        let stop = SEARCH_STOP.with(|stop| stop.borrow().clone());
        let settings = SURFACE_FIT.get();
        Self {
            start,
            seconds,
            journal: crate::candidate_audit::current(),
            surface_tolerance: settings.target,
            surface_weight: settings.weight,
            allow_folds: settings.allow_folds,
            exact_gap: settings.exact_gap,
            fan_requested: settings.fan_requested,
            least_stretch: settings.least_stretch,
            prefer_closer_rows: false,
            row_interval: None,
            whole_grid: false,
            grid_interval: None,
            project_rows: stop.as_ref().is_some_and(|stop| stop.project_rows),
            stop,
        }
    }

    pub fn expired(&self) -> bool {
        let now = Instant::now();
        self.seconds
            .is_some_and(|s| now.duration_since(self.start).as_secs_f64() >= s)
            || self.stop.as_ref().is_some_and(|stop| stop.expired_at(now))
    }

    pub fn check(&self) -> Result<(), Error> {
        if self.expired() {
            Err(Error::Timeout)
        } else {
            Ok(())
        }
    }

    /// The same policy without the search deadline, for publication work. Only an enclosing
    /// search's stop, when one exists, still ends it.
    pub fn publication(&self) -> Self {
        Self {
            seconds: None,
            stop: SEARCH_STOP.with(|stop| stop.borrow().clone()),
            ..self.clone()
        }
    }

    /// Spend a fraction of the remaining time while inheriting search cancellation and policy.
    pub fn fraction(&self, fraction: f64) -> Self {
        Self {
            start: Instant::now(),
            seconds: self.remaining().map(|remaining| remaining * fraction),
            ..self.clone()
        }
    }

    /// Seconds left, clamped at zero, for handing a sub-budget to another engine call.
    pub fn remaining(&self) -> Option<f64> {
        let local = self
            .seconds
            .map(|s| (s - self.start.elapsed().as_secs_f64()).max(0.0));
        match (local, self.stop.as_ref().and_then(|stop| stop.remaining())) {
            (Some(local), Some(shared)) => Some(local.min(shared)),
            (local, shared) => local.or(shared),
        }
    }
}

pub fn deadline(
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
