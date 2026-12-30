// SPDX-License-Identifier: CC0-1.0
//! One append-only arena per operator. IDs are local to that arena. A parent is
//! the actual retained decision, never a guess based on equal vertex positions.
use crate::candidate_archive::CandidateArchive;
use crate::{budget::Budget, fill::Input};
use std::cell::RefCell;
use std::sync::{Arc, Mutex};

/// A fill in f64 coordinates, its first `boundary` points the ring. Flow may be evaluated
/// before rounding the working points for publication.
#[derive(Debug, Clone)]
pub struct PreciseGeometry {
    pub boundary: usize,
    pub points: Vec<crate::Point64>,
    pub faces: Vec<Vec<usize>>,
}
#[derive(Debug, Clone)]
pub enum Geometry {
    Mesh(Arc<Input>),
    Precise(Arc<PreciseGeometry>),
}
#[derive(Default)]
pub struct Log {
    pub rows: Vec<Link>,
    pub decisions: Vec<Decision>,
    imports: std::collections::HashMap<usize, Import>,
}

#[derive(Clone, Default)]
/// Where candidates are recorded, if anywhere, with the Surface Fit Target a probe search
/// uses and the target the user requested when a retry changed it.
pub struct Journal {
    log: Option<Arc<Mutex<Log>>>,
    pub probe: Option<f64>,
    requested_target: Option<f64>,
}
thread_local! {static ACTIVE:RefCell<Journal>=RefCell::default();}

/// Why the operator thread's candidate recording could not start or finish.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RecordingError {
    /// A recording was already running.
    Nested,
    /// No recording was running.
    Missing,
}

#[derive(Debug)]
pub struct Candidate {
    pub id: usize,
    pub stage: &'static str,
    pub parents: Box<[Arc<Candidate>]>,
    pub input: Geometry,
    pub labels: Box<[i32]>,
    pub score: Score,
}

/// One named value: a part of a candidate's ranking key, a score term or a decision term.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Part {
    pub name: &'static str,
    pub value: f64,
}

/// A candidate's ranking key: named parts compared in order. Only keys that name the same
/// parts in the same order can be compared; comparing others is a defect and panics.
#[derive(Debug, Clone, PartialEq)]
pub struct Key(Box<[Part]>);

#[derive(Debug, Clone)]
pub struct Score {
    pub parameters: crate::fill_score::Parameters,
    pub terms: Box<[Part]>,
    pub key: Key,
}

/// Retain only the scored ancestors of a published fill across adjustments.
#[derive(Clone, Default)]
pub struct Evidence(pub Arc<[Link]>);

impl From<Arc<Input>> for Geometry {
    fn from(value: Arc<Input>) -> Self {
        Self::Mesh(value)
    }
}
/// Why trials were refused, and how many gave that reason.
pub struct Refusal {
    pub reason: String,
    pub trials: usize,
}
/// A recorded decision: the stage that made it, its named terms and, for a refusal, why.
pub struct Decision {
    pub stage: &'static str,
    pub terms: Box<[Part]>,
    pub refusals: Vec<Refusal>,
}
/// A candidate from another operation's arena and its copy in this one. The original is
/// held so its address, the import key, cannot be reused.
struct Import {
    _original: Link,
    local: Link,
}
impl Log {
    // A retained input can outlive its original run. Never resolve a foreign ID
    // against an unrelated row with the same ordinal in this operation.
    fn include(&mut self, node: Link) -> Link {
        if node.id > 0
            && self
                .rows
                .get(node.id - 1)
                .is_some_and(|p| Arc::ptr_eq(p, &node))
        {
            return node;
        }
        let address = Arc::as_ptr(&node) as usize;
        if let Some(import) = self.imports.get(&address) {
            return import.local.clone();
        }
        let parents = node
            .parents
            .iter()
            .cloned()
            .map(|p| self.include(p))
            .collect();
        let local = Arc::new(Candidate {
            id: self.rows.len() + 1,
            stage: node.stage,
            parents,
            input: node.input.clone(),
            labels: node.labels.clone(),
            score: node.score.clone(),
        });
        self.rows.push(local.clone());
        self.imports.insert(
            address,
            Import {
                _original: node,
                local: local.clone(),
            },
        );
        local
    }
}
pub fn current() -> Journal {
    ACTIVE.with(|a| a.borrow().clone())
}
pub fn scoped<T>(journal: Journal, f: impl FnOnce() -> T) -> T {
    struct Restore(Journal);
    impl Drop for Restore {
        fn drop(&mut self) {
            ACTIVE.replace(self.0.clone());
        }
    }
    let _restore = Restore(ACTIVE.replace(journal));
    f()
}

impl RecordingError {
    pub fn message(self) -> &'static str {
        match self {
            Self::Nested => "Nested candidate recording",
            Self::Missing => "No candidate recording",
        }
    }
}

/// Start recording this thread's candidates.
pub fn start_candidates() -> Result<(), RecordingError> {
    if current().log.is_some() {
        return Err(RecordingError::Nested);
    }
    ACTIVE.replace(Journal {
        log: Some(Arc::default()),
        probe: None,
        requested_target: None,
    });
    Ok(())
}
/// A cache hit returns the original archive without starting another writer.
pub fn discard_candidates() {
    ACTIVE.take();
}

/// Finish this thread's recording, encoding it after the `first` candidates and decisions
/// already encoded, with its IDs shifted by `offset`.
pub fn finish_candidates(
    first: String,
    first_decisions: String,
    offset: usize,
) -> Result<std::io::Result<CandidateArchive>, RecordingError> {
    let Some(log) = ACTIVE.take().log else {
        return Err(RecordingError::Missing);
    };
    let log = std::mem::take(&mut *log.lock().unwrap());
    Ok(CandidateArchive::start(move || {
        let earlier = crate::candidate_archive::Earlier {
            candidates: &first,
            decisions: &first_decisions,
        };
        crate::candidate_archive::encode(&log, earlier, offset)
    }))
}

impl Part {
    pub const fn new(name: &'static str, value: f64) -> Self {
        Self { name, value }
    }
}

impl Key {
    pub fn new(parts: impl IntoIterator<Item = Part>) -> Self {
        Self(parts.into_iter().collect())
    }
    pub fn parts(&self) -> &[Part] {
        &self.0
    }
    /// The value of the part `name`; a key without it is a defect.
    pub fn part(&self, name: &str) -> f64 {
        self.0
            .iter()
            .find(|part| part.name == name)
            .unwrap_or_else(|| panic!("Ranking key has no part {name:?}: {self:?}"))
            .value
    }
    fn pairs<'a>(&'a self, other: &'a Self) -> impl Iterator<Item = (f64, f64)> + 'a {
        assert!(
            self.0.len() == other.0.len()
                && self.0.iter().zip(&other.0).all(|(a, b)| a.name == b.name),
            "Comparing ranking keys with different parts: {self:?} and {other:?}"
        );
        self.0.iter().zip(&other.0).map(|(a, b)| (a.value, b.value))
    }
}

impl PartialOrd for Key {
    fn partial_cmp(&self, other: &Self) -> Option<std::cmp::Ordering> {
        for (a, b) in self.pairs(other) {
            match a.partial_cmp(&b)? {
                std::cmp::Ordering::Equal => {}
                order => return Some(order),
            }
        }
        Some(std::cmp::Ordering::Equal)
    }
}

impl Score {
    pub fn new(
        budget: &Budget,
        target: Option<f64>,
        terms: impl IntoIterator<Item = Part>,
        key: Key,
    ) -> Self {
        let (limit, weight) = (budget.surface_tolerance, budget.surface_weight);
        Self {
            parameters: crate::fill_score::parameters(limit, weight, target),
            terms: terms.into_iter().collect(),
            key,
        }
    }
    pub fn ranked(rank: crate::fill_score::Rank) -> Self {
        let crate::fill_score::Measures {
            fit: _,
            faces,
            quality,
            spread,
            shallow,
            seam: _,
            allowances: _,
            gap,
        } = rank.measures;
        // An unmeasured gap has no term: a recorded gap is always a measured one.
        let surface = gap.map(|gap| {
            [
                Part::new("gap", gap),
                Part::new("surface", rank.surface_cost()),
            ]
        });
        let range = rank
            .request
            .range
            .map(|[lower, upper]| [Part::new("lower", lower), Part::new("upper", upper)]);
        Self {
            parameters: crate::fill_score::parameters(
                rank.tolerance,
                rank.weight,
                rank.request.faces,
            ),
            terms: [
                Part::new("base", quality),
                Part::new("faces", faces as f64),
                Part::new("miss", rank.density),
                Part::new(
                    "density_cost",
                    crate::fill_score::density_cost(rank.density),
                ),
                Part::new("spread", spread),
                Part::new("spread_cost", rank.spread_cost()),
                Part::new("shallow", shallow),
                Part::new("crossing", rank.crossing_cost()),
                Part::new("allowances", rank.allowance_cost()),
                Part::new("total", rank.cost),
            ]
            .into_iter()
            .chain(surface.into_iter().flatten())
            .chain(range.into_iter().flatten())
            .collect(),
            key: rank.key(),
        }
    }
    pub fn ordered<const N: usize>(mut self, key: [Part; N]) -> Self {
        self.key = Key::new(key);
        self
    }
    pub fn term(self, name: &'static str, value: f64) -> Self {
        self.extend([Part { name, value }])
    }
    /// These terms followed by `parts`.
    pub fn extend(mut self, parts: impl IntoIterator<Item = Part>) -> Self {
        let mut terms = self.terms.into_vec();
        terms.extend(parts);
        self.terms = terms.into();
        self
    }
}
pub type Link = Arc<Candidate>;

impl Evidence {
    /// Copy these candidates and their ancestors into this thread's recording, if any.
    pub fn include(&self) {
        if let Some(log) = current().log {
            let mut log = log.lock().unwrap();
            for link in self.0.iter() {
                log.include(link.clone());
            }
        }
    }
}

/// How one coarseness level fared beside the others.
pub enum LevelOutcome {
    Fitted(Option<crate::fill_score::LevelCost>),
    TimedOut,
    Refused,
}

impl Journal {
    /// Record how the level with rows `spacing` source rows apart fared. A fitted level
    /// without a cost reached the deadline before it was scored, or missed the target.
    pub fn level(&self, spacing: usize, outcome: LevelOutcome) {
        let mut terms = vec![Part::new("spacing", spacing as f64)];
        match outcome {
            LevelOutcome::Fitted(Some(level)) => terms.extend([
                Part::new("excess", level.fit.excess),
                Part::new("folded", f64::from(level.fit.folded)),
                Part::new("cost", level.cost),
            ]),
            LevelOutcome::Fitted(None) => terms.push(Part::new("unscored", 1.)),
            LevelOutcome::TimedOut => terms.push(Part::new("timed_out", 1.)),
            LevelOutcome::Refused => terms.push(Part::new("refused", 1.)),
        }
        self.decision("coarseness level", terms);
    }
    pub fn decision(&self, stage: &'static str, terms: impl IntoIterator<Item = Part>) {
        self.refusal(stage, terms, Vec::new());
    }
    /// Record work that produced no candidate, which would otherwise leave no trace.
    pub fn refusal(
        &self,
        stage: &'static str,
        terms: impl IntoIterator<Item = Part>,
        refusals: Vec<Refusal>,
    ) {
        if let Some(log) = &self.log {
            log.lock().unwrap().decisions.push(Decision {
                stage,
                terms: terms.into_iter().collect(),
                refusals,
            });
        }
    }
    pub fn rescore(&self, prior: &Link, stage: &'static str, score: Score) -> Link {
        self.record(
            stage,
            prior.input.clone(),
            &prior.labels,
            score,
            [prior.clone()],
        )
    }
    pub fn record(
        &self,
        stage: &'static str,
        input: impl Into<Geometry>,
        labels: &[i32],
        score: Score,
        parents: impl IntoIterator<Item = Link>,
    ) -> Link {
        // Generic only to convert: the body is compiled once here, not in every caller's crate.
        self.record_owned(
            stage,
            input.into(),
            labels,
            score,
            parents.into_iter().collect(),
        )
    }
    fn record_owned(
        &self,
        stage: &'static str,
        input: Geometry,
        labels: &[i32],
        score: Score,
        parents: Vec<Link>,
    ) -> Link {
        let score = if let Some(target) = self.probe {
            score.term("probe", target)
        } else {
            score
        };
        let score = if let Some(request) = self.requested_target {
            score.term("requested_target", request)
        } else {
            score
        };
        let mut rows = self.log.as_ref().map(|log| log.lock().unwrap());
        let parents = parents
            .into_iter()
            .map(|parent| match &mut rows {
                Some(log) => log.include(parent),
                None => parent,
            })
            .collect();
        let node = Arc::new(Candidate {
            id: rows.as_ref().map_or(0, |r| r.rows.len() + 1),
            stage,
            input,
            labels: labels.into(),
            score,
            parents,
        });
        if let Some(rows) = &mut rows {
            rows.rows.push(node.clone());
        }
        node
    }
}
impl Budget {
    /// The target the user set, when this work retries with a tighter one. Records name it.
    pub fn requested_target(&self) -> Option<f64> {
        self.journal.requested_target
    }

    pub fn retry_surface(&mut self, target: f64) {
        self.journal
            .requested_target
            .get_or_insert(self.surface_tolerance);
        self.surface_tolerance = target;
    }
}
