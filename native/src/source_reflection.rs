// SPDX-License-Identifier: CC0-1.0
//! Lazy complete source orbits shared by retained growing-repair stages.
use crate::{budget::Budget, errors::Error, mesh_input::MeshInput, orbits::Orbits};
use pyo3::prelude::*;
use std::collections::{HashMap, HashSet};
use std::sync::Arc;

#[derive(Debug, PartialEq, Eq)]
pub(crate) enum OrbitError {
    Missing,
    Conflicting,
}
impl OrbitError {
    pub(crate) fn surroundings_message(self) -> &'static str {
        match self {
            Self::Missing => "The surroundings contain a vertex without a mirror.",
            Self::Conflicting => "The enabled symmetry axes give conflicting vertex matches.",
        }
    }
}

/// Close a root under already-validated axis maps, retaining axis order and plane masks.
/// Callers validate the root and map domain before entering this bounded (at most 8 rows) walk.
pub(crate) fn mapped_orbit(
    root: usize,
    maps: &[(usize, Vec<i32>)],
) -> Result<Vec<(usize, u8)>, OrbitError> {
    let mut members = vec![(root, 0u8)];
    for (axis, map) in maps {
        for i in 0..members.len() {
            let (v, mask) = members[i];
            let other = map[v];
            if other < 0 {
                return Err(OrbitError::Missing);
            }
            members.push((other as usize, mask | (1 << axis)));
        }
    }
    let mut by_mask = [usize::MAX; 8];
    for &(v, mask) in &members {
        by_mask[mask as usize] = v;
    }
    if members.iter().any(|&(v, mask)| {
        maps.iter().any(|(axis, map)| {
            map[v] < 0 || map[v] as usize != by_mask[(mask ^ (1 << axis)) as usize]
        })
    }) {
        return Err(OrbitError::Conflicting);
    }
    Ok(members)
}

#[cfg(test)]
#[path = "../../tests/native_source_reflection.rs"]
mod tests;

pub(crate) struct SourceReflection {
    pub maps: Arc<Vec<(usize, Vec<i32>)>>,
    pub hidden: Arc<Vec<bool>>,
    pub open_rim: Arc<Vec<bool>>,
    pub tolerance: f64,
    pub orbits: Orbits,
    pub rows: HashMap<usize, usize>,
    pub sources: Vec<usize>,
    cached: HashMap<usize, Vec<(usize, u8)>>,
    pub phase: Option<PhaseDomain>,
    pub failed: Option<usize>,
}

pub(crate) struct PhaseDomain {
    pub active: Vec<u8>,
    pub boundary: HashSet<usize>,
    pub projected: HashSet<usize>,
}

impl SourceReflection {
    pub fn new(
        maps: impl Into<Arc<Vec<(usize, Vec<i32>)>>>,
        hidden: impl Into<Arc<Vec<bool>>>,
        open_rim: impl Into<Arc<Vec<bool>>>,
        tolerance: f64,
        count: usize,
    ) -> Result<Self, Error> {
        let maps = maps.into();
        let hidden = hidden.into();
        let open_rim = open_rim.into();
        if maps.is_empty()
            || hidden.len() != count
            || open_rim.len() != count
            || !tolerance.is_finite()
            || tolerance < 0.
        {
            return Err(Error::Invalid("Invalid source reflection maps"));
        }
        crate::source_constraints::validate_maps(&maps, count, &Budget::start(None))?;
        Ok(Self::from_validated(maps, hidden, open_rim, tolerance))
    }

    /// The source owner has already validated these immutable maps and eligibility rows.
    pub(crate) fn from_validated(
        maps: Arc<Vec<(usize, Vec<i32>)>>,
        hidden: Arc<Vec<bool>>,
        open_rim: Arc<Vec<bool>>,
        tolerance: f64,
    ) -> Self {
        Self {
            maps,
            hidden,
            open_rim,
            tolerance,
            orbits: Orbits::new(),
            rows: HashMap::new(),
            sources: Vec::new(),
            cached: HashMap::new(),
            phase: None,
            failed: None,
        }
    }

    pub fn orbit(&mut self, root: usize, budget: &Budget) -> Result<Vec<(usize, u8)>, Error> {
        budget.check()?;
        if let Some(group) = self.cached.get(&root) {
            return Ok(group.clone());
        }
        let members = mapped_orbit(root, &self.maps).map_err(|_| {
            self.failed = Some(root);
            Error::Reflection
        })?;
        self.cached.insert(root, members.clone());
        Ok(members)
    }

    pub fn expand(&mut self, vertices: &[usize], budget: &Budget) -> Result<HashSet<usize>, Error> {
        let mut result = HashSet::new();
        for &v in vertices {
            result.extend(self.orbit(v, budget)?.iter().map(|&(v, _)| v));
        }
        Ok(result)
    }

    pub fn groups(
        &mut self,
        vertices: &[usize],
        budget: &Budget,
    ) -> Result<Vec<Vec<(usize, u8)>>, Error> {
        let mut visited = HashSet::new();
        let mut groups = Vec::new();
        for &v in vertices {
            if visited.contains(&v) {
                continue;
            }
            let orbit = self.orbit(v, budget)?;
            visited.extend(orbit.iter().map(|&(v, _)| v));
            groups.push(orbit);
        }
        Ok(groups)
    }

    pub fn register(
        &mut self,
        vertices: &[usize],
        mesh: &MeshInput,
        budget: &Budget,
    ) -> PyResult<()> {
        budget.check()?;
        self.failed = None;
        if self.phase.is_none() && vertices.iter().all(|v| self.rows.contains_key(v)) {
            return Ok(());
        }
        let active;
        let seeds = if let Some(domain) = &self.phase {
            active = vertices
                .iter()
                .copied()
                .filter(|&v| domain.active[v] != 0)
                .collect::<Vec<_>>();
            &active
        } else {
            vertices
        };
        if let Some(domain) = &mut self.phase {
            domain.projected.clear()
        }
        for group in self.groups(seeds, budget)? {
            if let Some(domain) = &mut self.phase {
                domain.projected.extend(group.iter().map(|&(v, _)| v));
            }
            if self.rows.contains_key(&group[0].0) {
                continue;
            }
            let mut members = Vec::new();
            for (source, mask) in group {
                let row = if let Some(&row) = self.rows.get(&source) {
                    row
                } else {
                    let point = mesh.point(source).map(f64::from);
                    let row = self.orbits.add_vertices(
                        vec![point],
                        vec![self.hidden[source]],
                        vec![self.open_rim[source]],
                    )?;
                    self.rows.insert(source, row);
                    self.sources.push(source);
                    row
                };
                members.push((row, mask));
            }
            self.orbits.add_orbits(vec![members])?;
        }
        Ok(())
    }

    pub fn boundary_rows(&self) -> Option<Vec<usize>> {
        self.phase.as_ref().map(|domain| {
            let mut boundary: Vec<_> = domain
                .boundary
                .iter()
                .filter(|v| domain.projected.contains(v))
                .filter_map(|v| self.rows.get(v).map(|&row| (*v, row)))
                .collect();
            boundary.sort_unstable();
            boundary.into_iter().map(|(_, row)| row).collect()
        })
    }

    pub fn projection_row(&self, vertex: usize) -> Option<usize> {
        self.rows.get(&vertex).copied().filter(|_| {
            self.phase
                .as_ref()
                .is_none_or(|domain| domain.projected.contains(&vertex))
        })
    }
}
