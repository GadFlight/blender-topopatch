// SPDX-License-Identifier: CC0-1.0
//! Lazy whole-face border alternatives; retain deltas until a candidate is requested.
use crate::{
    budget::{Budget, valid_seconds},
    errors::Error,
    mesh_input::Topology,
};
use std::collections::BTreeSet;

/// One border alternative: whether it adds or removes `faces`, and the faces.
/// Ordered by direction, then faces, for deduplication.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub struct Variant {
    pub adding: bool,
    pub faces: Vec<usize>,
}

/// A step ranked by `prefer_short_rims`, by field order: the change in single-owner
/// edges, then the number of faces.
#[derive(PartialEq, Eq, PartialOrd, Ord)]
struct ShortRim {
    change: i32,
    length: usize,
}

pub fn variants(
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
    let rings = crate::region_context::boundary::trace(topology, &boundary).rings;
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

/// The source the runs are computed from when they are deferred.
struct LaterRuns {
    topology: std::sync::Arc<Topology>,
    faces: BTreeSet<usize>,
}

pub struct BorderRecoveries {
    changes: [Vec<usize>; 2],
    steps: Vec<Variant>,
    position: usize,
    later_runs: Option<LaterRuns>,
    pub short_rims: bool,
    ranked_singles: bool,
    original: bool,
    paired: bool,
    // Adding the whole neighbouring ring or keeping the whole outer row, tried after the
    // short runs. A wrapped border can need a complete row to change its outline.
    rows: Option<Vec<Variant>>,
    source_faces: usize,
    budget: Budget,
}
impl BorderRecoveries {
    pub fn new(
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
        let deferred = singles_first.then(|| LaterRuns {
            topology: topology.clone(),
            faces: faces.clone(),
        });
        let runs = if singles_first {
            Default::default()
        } else {
            runs(topology, &faces, &changes, &budget)?
        };
        let mut steps = Vec::new();
        for (group, (singles, runs)) in changes.iter().zip(runs).enumerate() {
            let adding = group == 0;
            if adding || faces.len() > 1 {
                steps.extend(singles.iter().map(|&f| Variant {
                    adding,
                    faces: vec![f],
                }));
            }
            steps.extend(runs.into_iter().map(|run| Variant { adding, faces: run }));
        }
        let rows = changes
            .iter()
            .enumerate()
            .filter(|(group, row)| row.len() > MAX_RUN && (*group == 0 || row.len() < faces.len()))
            .map(|(group, row)| Variant {
                adding: group == 0,
                faces: row.clone(),
            })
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
    pub fn next_with_pairs(&mut self, topology: &Topology) -> Result<Option<Variant>, Error> {
        if let Some(step) = self.next()? {
            return Ok(Some(step));
        }
        if self.paired {
            // Whole rows are the largest edit, tried after every short edit and pair.
            if let Some(rows) = self.rows.take() {
                self.steps.extend(rows);
                return self.next();
            }
            return Ok(None);
        }
        self.paired = true;
        /// One short edit's faces and their corner vertices, for pairing disjoint edits.
        struct Edit<'a> {
            faces: &'a Vec<usize>,
            corners: BTreeSet<i32>,
        }
        let mut combined = Vec::new();
        for adding in [true, false] {
            let mut edits = Vec::new();
            for length in [1, 2] {
                edits.extend(
                    self.steps
                        .iter()
                        .filter(|step| step.adding == adding && step.faces.len() == length)
                        .take(PAIR_EDITS_PER_LENGTH)
                        .map(|Variant { faces, .. }| Edit {
                            corners: faces
                                .iter()
                                .flat_map(|&f| topology.face_vertices(f).iter().copied())
                                .collect(),
                            faces,
                        }),
                );
            }
            let mut seen = BTreeSet::new();
            'pairs: for (i, left) in edits.iter().enumerate() {
                for right in &edits[i + 1..] {
                    self.budget.check()?;
                    if !left.corners.is_disjoint(&right.corners)
                        || (!adding && left.faces.len() + right.faces.len() >= self.source_faces)
                    {
                        continue;
                    }
                    let mut delta = [left.faces.as_slice(), right.faces.as_slice()].concat();
                    delta.sort_unstable();
                    if seen.insert(delta.clone()) {
                        combined.push(Variant {
                            adding,
                            faces: delta,
                        });
                        if seen.len() == PAIR_TRIALS_PER_DIRECTION {
                            break 'pairs;
                        }
                    }
                }
            }
        }
        self.steps.extend(combined);
        self.next_with_pairs(topology)
    }

    pub fn prefer_short_rims(
        &mut self,
        topology: &Topology,
        faces: &BTreeSet<usize>,
        budget: &Budget,
    ) -> Result<(), Error> {
        self.short_rims = true;
        let owners = topology.edge_faces();
        let mut ranked = Vec::with_capacity(self.steps.len());
        for step in self.steps.drain(self.position..) {
            let Variant {
                adding,
                faces: ref delta,
            } = step;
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
            let rank = ShortRim {
                change,
                length: delta.len(),
            };
            ranked.push((rank, step));
        }
        ranked.sort_by(|(a, _), (b, _)| a.cmp(b));
        self.steps.extend(ranked.into_iter().map(|(_, step)| step));
        Ok(())
    }

    pub fn mirrored_delta(
        &self,
        adding: bool,
        delta: Vec<usize>,
        masks: &[u8],
        image: &mut dyn FnMut(usize, u8) -> Option<usize>,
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

    // A fallible, budgeted sequence: not an `Iterator`.
    #[allow(clippy::should_implement_trait)]
    pub fn next(&mut self) -> Result<Option<Variant>, Error> {
        self.budget.check()?;
        if self.original {
            self.original = false;
            return Ok(Some(Variant {
                adding: true,
                faces: Vec::new(),
            }));
        }
        if self.short_rims
            && !self.ranked_singles
            && let Some(later) = self.later_runs.take()
        {
            self.prefer_short_rims(
                &later.topology,
                &later.faces,
                &Budget::start(self.budget.remaining()),
            )?;
            self.later_runs = Some(later);
            self.ranked_singles = true;
        }
        if let Some(step) = self.steps.get(self.position) {
            self.position += 1;
            self.budget.check()?;
            return Ok(Some(step.clone()));
        }
        if let Some(LaterRuns { topology, faces }) = self.later_runs.take() {
            for (group, edits) in runs(&topology, &faces, &self.changes, &self.budget)?
                .into_iter()
                .enumerate()
            {
                self.steps.extend(edits.into_iter().map(|edit| Variant {
                    adding: group == 0,
                    faces: edit,
                }));
            }
            if self.short_rims {
                self.prefer_short_rims(&topology, &faces, &Budget::start(self.budget.remaining()))?;
            }
            return self.next();
        }
        Ok(None)
    }
}
