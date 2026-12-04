//! Lazy whole-face border alternatives; retain deltas until a candidate is requested.
use crate::{
    budget::{Budget, valid_seconds},
    errors::Error,
    mesh_input::Topology,
};
use pyo3::prelude::*;
use std::collections::BTreeSet;

pub(crate) fn variants(
    topology: &Topology,
    faces: &[usize],
    hidden: &[u8],
    budget: &Budget,
) -> Result<[Vec<usize>; 2], Error> {
    if hidden.len() + 1 != topology.offsets.len() || faces.iter().any(|&f| f >= hidden.len()) {
        return Err(Error::Invalid("Invalid boundary recovery input"));
    }
    budget.check()?;
    topology.prepare_edge_faces(&|| budget.check())?;
    let owners = topology.edge_faces();
    let selected: BTreeSet<_> = faces.iter().copied().collect();
    let mut expanded = selected.clone();
    let mut trimmed = selected.clone();
    for &face in &selected {
        budget.check()?;
        for &edge in topology.face_edges(face) {
            let neighbors = owners.at(edge as usize);
            if neighbors.len() == 1 || neighbors.iter().any(|&f| !selected.contains(&(f as usize)))
            {
                trimmed.remove(&face);
            }
            expanded.extend(
                neighbors
                    .iter()
                    .map(|&f| f as usize)
                    .filter(|&f| hidden[f] == 0),
            );
        }
    }
    Ok([
        expanded.into_iter().collect(),
        trimmed.into_iter().collect(),
    ])
}

// Short runs keep the number of trials and the work per trial linear in the rim size.
const MAX_RUN: usize = 4;
const PAIR_EDITS_PER_LENGTH: usize = 16;
const PAIR_TRIALS_PER_DIRECTION: usize = 16;

fn runs(
    topology: &Topology,
    selected: &BTreeSet<usize>,
    changes: &[Vec<usize>; 2],
    budget: &Budget,
) -> Result<[Vec<Vec<usize>>; 2], Error> {
    let owners = topology.edge_faces();
    let mut edges = std::collections::BTreeMap::new();
    for &face in selected {
        budget.check()?;
        for &edge in topology.face_edges(face) {
            let linked = owners.at(edge as usize);
            if linked
                .iter()
                .filter(|&&f| selected.contains(&(f as usize)))
                .count()
                == 1
            {
                let [a, b] = topology.ends(edge as usize);
                edges.insert(crate::vector::edge(a, b), edge as usize);
            }
        }
    }
    let boundary = edges.values().copied().collect();
    let (rings, _) = crate::region_context::boundary::trace(topology, &boundary);
    let mut result: [Vec<Vec<usize>>; 2] = Default::default();
    for (group, changed) in changes.iter().enumerate() {
        let mut seen = BTreeSet::new();
        for ring in &rings {
            let mut slots = Vec::new();
            for (&a, &b) in ring.iter().zip(ring.iter().cycle().skip(1)) {
                budget.check()?;
                let edge = edges[&crate::vector::edge(a, b)];
                let mut options = owners
                    .at(edge)
                    .iter()
                    .map(|&f| f as usize)
                    .filter(|f| changed.binary_search(f).is_ok());
                let slot = options.next().filter(|_| options.next().is_none());
                if slots.last() != Some(&slot) {
                    slots.push(slot);
                }
            }
            if slots.len() > 1 && slots.first() == slots.last() {
                slots.pop();
            }
            for length in 2..=MAX_RUN.min(slots.len()) {
                for start in 0..slots.len() {
                    budget.check()?;
                    let Some(mut delta) = (0..length)
                        .map(|i| slots[(start + i) % slots.len()])
                        .collect::<Option<Vec<_>>>()
                    else {
                        continue;
                    };
                    delta.sort_unstable();
                    delta.dedup();
                    if delta.len() == length
                        && (group == 0 || length < selected.len())
                        && seen.insert(delta.clone())
                    {
                        result[group].push(delta);
                    }
                }
            }
        }
    }
    Ok(result)
}

#[pyclass]
pub(crate) struct BorderRecoveries {
    changes: [Vec<usize>; 2],
    steps: Vec<(bool, Vec<usize>)>,
    position: usize,
    later_runs: Option<(std::sync::Arc<Topology>, BTreeSet<usize>)>,
    pub(crate) short_rims: bool,
    ranked_singles: bool,
    original: bool,
    paired: bool,
    // Adding the whole neighbouring ring or keeping the whole outer row, tried after the
    // short runs. A wrapped border can need a complete row to change its outline.
    rows: Option<Vec<(bool, Vec<usize>)>>,
    source_faces: usize,
    budget: Budget,
}
impl BorderRecoveries {
    pub(crate) fn new(
        topology: &std::sync::Arc<Topology>,
        faces: Vec<usize>,
        hidden: &[u8],
        seconds: Option<f64>,
        singles_first: bool,
        original: bool,
    ) -> Result<Self, Error> {
        if !valid_seconds(seconds) {
            return Err(Error::Invalid("Invalid border recovery budget"));
        }
        let budget = Budget::start(seconds);
        let [expanded, trimmed] = variants(topology, &faces, hidden, &budget)?;
        let faces: BTreeSet<_> = faces.into_iter().collect();
        let changes = [
            expanded
                .into_iter()
                .filter(|f| !faces.contains(f))
                .collect::<Vec<_>>(),
            faces
                .iter()
                .filter(|f| trimmed.binary_search(f).is_err())
                .copied()
                .collect(),
        ];
        let deferred = singles_first.then(|| (topology.clone(), faces.clone()));
        let runs = if singles_first {
            Default::default()
        } else {
            runs(topology, &faces, &changes, &budget)?
        };
        let mut steps = Vec::new();
        for (group, (singles, runs)) in changes.iter().zip(runs).enumerate() {
            let adding = group == 0;
            if adding || faces.len() > 1 {
                steps.extend(singles.iter().map(|&f| (adding, vec![f])));
            }
            steps.extend(runs.into_iter().map(|run| (adding, run)));
        }
        let rows = changes
            .iter()
            .enumerate()
            .filter(|(group, row)| row.len() > MAX_RUN && (*group == 0 || row.len() < faces.len()))
            .map(|(group, row)| (group == 0, row.clone()))
            .collect();
        Ok(Self {
            changes,
            steps,
            position: 0,
            later_runs: deferred,
            short_rims: false,
            ranked_singles: false,
            original,
            paired: false,
            rows: Some(rows),
            source_faces: faces.len(),
            budget,
        })
    }
}
impl BorderRecoveries {
    pub(crate) fn next_with_pairs(
        &mut self,
        topology: &Topology,
        minimal_only: bool,
    ) -> Result<Option<(bool, Vec<usize>)>, Error> {
        if let Some(step) = self.next(minimal_only)? {
            return Ok(Some(step));
        }
        if minimal_only {
            return Ok(None);
        }
        if self.paired {
            // Whole rows are the largest edit, tried after every short edit and pair.
            if let Some(rows) = self.rows.take() {
                self.steps.extend(rows);
                return self.next(false);
            }
            return Ok(None);
        }
        self.paired = true;
        let mut combined = Vec::new();
        for adding in [true, false] {
            let mut edits = Vec::new();
            for length in [1, 2] {
                edits.extend(
                    self.steps
                        .iter()
                        .filter(|(direction, delta)| *direction == adding && delta.len() == length)
                        .take(PAIR_EDITS_PER_LENGTH)
                        .map(|(_, delta)| {
                            let corners = delta
                                .iter()
                                .flat_map(|&f| topology.face_vertices(f).iter().copied())
                                .collect::<BTreeSet<_>>();
                            (delta, corners)
                        }),
                );
            }
            let mut seen = BTreeSet::new();
            'pairs: for (i, (left, left_vertices)) in edits.iter().enumerate() {
                for (right, right_vertices) in &edits[i + 1..] {
                    self.budget.check()?;
                    if !left_vertices.is_disjoint(right_vertices)
                        || (!adding && left.len() + right.len() >= self.source_faces)
                    {
                        continue;
                    }
                    let mut delta = [left.as_slice(), right.as_slice()].concat();
                    delta.sort_unstable();
                    if seen.insert(delta.clone()) {
                        combined.push((adding, delta));
                        if seen.len() == PAIR_TRIALS_PER_DIRECTION {
                            break 'pairs;
                        }
                    }
                }
            }
        }
        self.steps.extend(combined);
        self.next_with_pairs(topology, false)
    }

    pub(crate) fn prefer_short_rims(
        &mut self,
        topology: &Topology,
        faces: &BTreeSet<usize>,
        budget: &Budget,
    ) -> Result<(), Error> {
        self.short_rims = true;
        let owners = topology.edge_faces();
        let mut ranked = Vec::with_capacity(self.steps.len());
        for (adding, delta) in self.steps.drain(self.position..) {
            budget.check()?;
            let edges: BTreeSet<_> = delta
                .iter()
                .flat_map(|&f| topology.face_edges(f))
                .copied()
                .collect();
            let mut change = 0i32;
            for edge in edges {
                let linked = owners.at(edge as usize);
                let before = linked
                    .iter()
                    .filter(|&&f| faces.contains(&(f as usize)))
                    .count();
                let edits = linked
                    .iter()
                    .filter(|&&f| delta.contains(&(f as usize)))
                    .count();
                let after = if adding {
                    before + edits
                } else {
                    before - edits
                };
                change += i32::from(after == 1) - i32::from(before == 1);
            }
            ranked.push((change, delta.len(), (adding, delta)));
        }
        ranked.sort_by_key(|row| (row.0, row.1));
        self.steps.extend(ranked.into_iter().map(|row| row.2));
        Ok(())
    }

    pub(crate) fn mirrored_delta(
        &self,
        adding: bool,
        delta: Vec<usize>,
        masks: &[u8],
        mut image: impl FnMut(usize, u8) -> Option<usize>,
    ) -> Option<Vec<usize>> {
        if masks.is_empty() {
            return Some(delta);
        }
        let allowed = &self.changes[usize::from(!adding)];
        let mut all: BTreeSet<_> = delta.iter().copied().collect();
        for face in delta {
            for &mask in masks {
                let mirrored = image(face, mask)?;
                if allowed.binary_search(&mirrored).is_err() {
                    return None;
                }
                all.insert(mirrored);
            }
        }
        Some(all.into_iter().collect())
    }

    pub(crate) fn next(&mut self, minimal_only: bool) -> Result<Option<(bool, Vec<usize>)>, Error> {
        self.budget.check()?;
        if self.original {
            self.original = false;
            return Ok(Some((true, Vec::new())));
        }
        if self.short_rims
            && !self.ranked_singles
            && let Some((topology, faces)) = self.later_runs.take()
        {
            self.prefer_short_rims(&topology, &faces, &Budget::start(self.budget.remaining()))?;
            self.later_runs = Some((topology, faces));
            self.ranked_singles = true;
        }
        while let Some((adding, changes)) = self.steps.get(self.position) {
            self.position += 1;
            self.budget.check()?;
            if minimal_only && changes.len() > 1 {
                continue;
            }
            return Ok(Some((*adding, changes.clone())));
        }
        if !minimal_only && let Some((topology, faces)) = self.later_runs.take() {
            for (group, edits) in runs(&topology, &faces, &self.changes, &self.budget)?
                .into_iter()
                .enumerate()
            {
                self.steps
                    .extend(edits.into_iter().map(|edit| (group == 0, edit)));
            }
            if self.short_rims {
                self.prefer_short_rims(&topology, &faces, &Budget::start(self.budget.remaining()))?;
            }
            return self.next(false);
        }
        Ok(None)
    }
}
#[pymethods]
impl BorderRecoveries {
    fn take(&mut self, py: Python<'_>, minimal_only: bool) -> PyResult<Option<(bool, Vec<usize>)>> {
        py.detach(|| self.next(minimal_only)).map_err(Into::into)
    }
}
