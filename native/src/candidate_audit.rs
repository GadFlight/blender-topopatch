// SPDX-License-Identifier: CC0-1.0
//! One append-only arena per operator. IDs are local to that arena. A parent is
//! the actual retained decision, never a guess based on equal vertex positions.
use crate::candidate_archive::CandidateArchive;
use crate::{adaptive::Input, budget::Budget, work_queue::Expanded};
use pyo3::prelude::*;
use std::cell::RefCell;
use std::sync::{Arc, Mutex};

// Flow may be evaluated before rounding the working points for publication.
type Precise = (usize, Vec<crate::Point64>, Vec<Vec<usize>>);
#[derive(Debug, Clone)]
pub(crate) enum Geometry {
    Mesh(Arc<Input>),
    Precise(Arc<Precise>),
}
impl From<Arc<Input>> for Geometry {
    fn from(value: Arc<Input>) -> Self {
        Self::Mesh(value)
    }
}
pub(crate) type Terms = Vec<(&'static str, f64)>;
type Decisions = Vec<(&'static str, Terms)>;
#[derive(Default)]
pub(crate) struct Log {
    pub(crate) rows: Vec<Link>,
    pub(crate) decisions: Decisions,
    imports: std::collections::HashMap<usize, (Link, Link)>,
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
        if let Some((_, copy)) = self.imports.get(&address) {
            return copy.clone();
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
        self.imports.insert(address, (node, local.clone()));
        local
    }
}
#[derive(Clone, Default)]
pub(crate) struct Journal(Option<Arc<Mutex<Log>>>, pub(crate) Option<f64>, Option<f64>);
thread_local! {static ACTIVE:RefCell<Journal>=RefCell::default();}
pub(crate) fn current() -> Journal {
    ACTIVE.with(|a| a.borrow().clone())
}
pub(crate) fn scoped<T>(journal: Journal, f: impl FnOnce() -> T) -> T {
    struct Restore(Journal);
    impl Drop for Restore {
        fn drop(&mut self) {
            ACTIVE.replace(self.0.clone());
        }
    }
    let _restore = Restore(ACTIVE.replace(journal));
    f()
}

#[pyfunction]
pub(crate) fn start_candidates() -> PyResult<()> {
    if current().0.is_some() {
        return Err(pyo3::exceptions::PyRuntimeError::new_err(
            "Nested candidate recording",
        ));
    }
    ACTIVE.replace(Journal(Some(Arc::default()), None, None));
    Ok(())
}
/// A cache hit returns the original archive without starting another writer.
#[pyfunction]
pub(crate) fn discard_candidates() {
    ACTIVE.take();
}

#[pyfunction]
pub(crate) fn finish_candidates(
    first: String,
    first_decisions: String,
    offset: usize,
) -> PyResult<CandidateArchive> {
    let Some(log) = ACTIVE.take().0 else {
        return Err(pyo3::exceptions::PyRuntimeError::new_err(
            "No candidate recording",
        ));
    };
    let log = std::mem::take(&mut *log.lock().unwrap());
    CandidateArchive::start(move || {
        crate::candidate_archive::encode(&log, (&first, &first_decisions), offset)
    })
}

#[derive(Debug)]
pub(crate) struct Candidate {
    pub(crate) id: usize,
    pub(crate) stage: &'static str,
    pub(crate) parents: Box<[Arc<Candidate>]>,
    pub(crate) input: Geometry,
    pub(crate) labels: Box<[i32]>,
    pub(crate) score: Score,
}
#[derive(Debug, Clone)]
pub(crate) struct Score {
    pub(crate) parameters: crate::fill_score::Parameters,
    pub(crate) terms: Box<[(&'static str, f64)]>,
    pub(crate) key: Box<[f64]>,
}

impl Score {
    pub(crate) fn layout(
        budget: &Budget,
        rank: crate::flow::LayoutAssessment,
        missed: usize,
    ) -> Self {
        let order = crate::preview_plan::layout_rank(rank);
        let mut key = vec![missed as f64];
        key.extend(order);
        Self::new(
            budget,
            None,
            vec![
                ("missed", missed as f64),
                ("base", order[0]),
                ("total", order[0]),
                ("mean", order[1]),
                ("worst", order[2]),
            ],
            key,
        )
        .flow(&rank.0)
    }

    pub(crate) fn new(
        budget: &Budget,
        target: Option<f64>,
        terms: Terms,
        key: impl Into<Box<[f64]>>,
    ) -> Self {
        let (limit, weight, _) = budget.surface_fit();
        Self {
            parameters: crate::fill_score::parameters(limit, weight, target),
            terms: terms.into(),
            key: key.into(),
        }
    }
    pub(crate) fn ranked(rank: crate::fill_score::Rank) -> Self {
        Self {
            parameters: crate::fill_score::parameters(rank.tolerance, rank.weight, rank.target),
            terms: vec![
                ("base", rank.base),
                ("gap", rank.gap),
                ("surface", rank.gap * rank.weight),
                ("miss", rank.density),
                (
                    "density_cost",
                    crate::fill_score::density_cost(rank.density),
                ),
                ("extra", rank.extra),
                ("total", rank.cost),
            ]
            .into(),
            key: rank.key().into(),
        }
    }
    pub(crate) fn physical(
        budget: &Budget,
        target: Option<f64>,
        flow: &crate::flow::Score,
        gap: f64,
        extra: f64,
        mut prefix: Vec<f64>,
    ) -> Self {
        let base = flow.cost(Default::default());
        let surface = budget.surface_cost(gap);
        let total = base + surface + extra;
        prefix.push(total);
        Self::new(
            budget,
            target,
            vec![
                ("base", base),
                ("surface", surface),
                ("gap", gap),
                ("extra", extra),
                ("total", total),
            ],
            prefix,
        )
        .flow(flow)
    }
    pub(crate) fn ordered(mut self, key: [f64; 3]) -> Self {
        self.key = key.into();
        self
    }
    pub(crate) fn tie(mut self, value: f64) -> Self {
        let mut key = self.key.into_vec();
        key.push(value);
        self.key = key.into();
        self
    }
    pub(crate) fn term(mut self, name: &'static str, value: f64) -> Self {
        let mut terms = self.terms.into_vec();
        terms.push((name, value));
        self.terms = terms.into();
        self
    }
    pub(crate) fn flow(mut self, flow: &crate::flow::Score) -> Self {
        let mut terms = self.terms.into_vec();
        terms.extend([
            ("path", flow.path_cost),
            ("considered", flow.considered as f64),
            ("exits", flow.exits as f64),
            ("poles", flow.poles as f64),
            ("cells", flow.cells.cost),
            ("triangles", flow.cells.triangles as f64),
        ]);
        self.terms = terms.into();
        self
    }
}
pub(crate) type Link = Arc<Candidate>;

/// Retain only the scored ancestors of a published fill across adjustments.
#[pyclass(frozen, from_py_object, module = "_analysis")]
#[derive(Clone, Default)]
pub(crate) struct Evidence(pub Arc<[Link]>);

#[pymethods]
impl Evidence {
    fn include(&self) {
        if let Some(log) = current().0 {
            let mut log = log.lock().unwrap();
            for link in self.0.iter() {
                log.include(link.clone());
            }
        }
    }
}

impl Journal {
    pub(crate) fn decision(&self, stage: &'static str, terms: Terms) {
        if let Some(log) = &self.0 {
            log.lock().unwrap().decisions.push((stage, terms));
        }
    }
    pub(crate) fn rescore(&self, prior: &Link, stage: &'static str, score: Score) -> Link {
        self.record(
            stage,
            prior.input.clone(),
            &prior.labels,
            score,
            [prior.clone()],
        )
    }
    pub(crate) fn composition(
        &self,
        phase: &crate::region_context::RegionContext,
        moves: &[(usize, crate::Point)],
        records: &[crate::disk_input::recovery::Record],
        stage: &'static str,
        score: Score,
        labels: &[i32],
    ) -> Link {
        self.placement(phase, moves, stage, score, labels, Self::parents(records))
    }
    pub(crate) fn parents(
        records: &[crate::disk_input::recovery::Record],
    ) -> impl Iterator<Item = Link> {
        records.iter().filter_map(|r| {
            r.6.as_ref()
                .and_then(|g| g.candidate.clone())
                .or_else(|| r.5.candidate.clone())
        })
    }
    pub(crate) fn placement(
        &self,
        phase: &crate::region_context::RegionContext,
        moves: &[(usize, crate::Point)],
        stage: &'static str,
        score: Score,
        labels: &[i32],
        parents: impl IntoIterator<Item = Link>,
    ) -> Link {
        let origin = phase
            .origin
            .as_ref()
            .expect("A composed fill has face correspondence");
        let geometry = Self::geometry(phase, moves, origin.created.iter().flatten().copied());
        let faces = &geometry.2;
        let repeated;
        let labels: &[i32] = if labels.len() == faces.len() {
            labels
        } else if !labels.is_empty() && origin.created.iter().all(|c| c.len() == labels.len()) {
            repeated = labels.repeat(origin.created.len());
            &repeated
        } else {
            &[]
        };
        self.record(stage, geometry, labels, score, parents)
    }

    pub(crate) fn geometry(
        phase: &crate::region_context::RegionContext,
        moves: &[(usize, crate::Point)],
        created: impl Iterator<Item = i32>,
    ) -> Arc<Input> {
        use std::collections::HashMap;
        let mut ids = HashMap::new();
        let mut points = Vec::new();
        let moved: HashMap<_, _> = moves.iter().copied().collect();
        let faces = created
            .map(|f| {
                phase
                    .corners(f as usize)
                    .iter()
                    .map(|&v| {
                        let v = v as usize;
                        *ids.entry(v).or_insert_with(|| {
                            points.push(moved.get(&v).copied().unwrap_or_else(|| phase.point(v)));
                            points.len() - 1
                        })
                    })
                    .collect()
            })
            .collect();
        Arc::new((0, points, faces))
    }

    pub(crate) fn record(
        &self,
        stage: &'static str,
        input: impl Into<Geometry>,
        labels: &[i32],
        score: Score,
        parents: impl IntoIterator<Item = Link>,
    ) -> Link {
        let score = if let Some(target) = self.1 {
            score.term("probe", target)
        } else {
            score
        };
        let score = if let Some(request) = self.2 {
            score.term("requested_target", request)
        } else {
            score
        };
        let mut rows = self.0.as_ref().map(|log| log.lock().unwrap());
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
            input: input.into(),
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
    pub(crate) fn retry_surface(&mut self, target: f64) {
        self.journal.2.get_or_insert(self.surface_tolerance);
        self.surface_tolerance = target;
    }
}

impl Expanded {
    pub(crate) fn assessed(
        mut self,
        budget: &Budget,
        stage: &'static str,
        score: Score,
        labels: &[i32],
    ) -> Self {
        self.candidate = Some(budget.journal.record(
            stage,
            self.input.clone(),
            labels,
            score,
            self.candidate.take(),
        ));
        self
    }
    pub(crate) fn key(&self) -> &[f64] {
        &self
            .candidate
            .as_ref()
            .expect("Unscored candidate")
            .score
            .key
    }
}
