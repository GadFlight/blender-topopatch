// SPDX-License-Identifier: CC0-1.0
//! Lazy complete source orbits shared by retained growing-repair stages.
use crate::{
    budget::Budget,
    errors::Error,
    mesh_input::MeshInput,
    orbits::{Member, Orbits},
    row_case::Mirrored,
};
use std::collections::{HashMap, HashSet};
use std::sync::Arc;

#[derive(Debug, PartialEq, Eq)]
pub enum OrbitError {
    Missing,
    Conflicting,
}
impl OrbitError {
    pub fn surroundings_message(self) -> &'static str {
        match self {
            Self::Missing => "The surroundings contain a vertex without a mirror.",
            Self::Conflicting => "The enabled symmetry axes give conflicting vertex matches.",
        }
    }
}

/// Close a root under already-validated axis maps, retaining axis order and plane masks.
/// Callers validate the root and map domain before entering this bounded (at most 8 rows) walk.
pub fn mapped_orbit(
    root: usize,
    maps: &[crate::region_context::AxisMap],
) -> Result<Vec<Member>, OrbitError> {
    let mut members = vec![Member { row: root, mask: 0 }];
    for crate::region_context::AxisMap { axis, map } in maps {
        for i in 0..members.len() {
            let Member { row, mask } = members[i];
            let other = map.get(row).partner().ok_or(OrbitError::Missing)?;
            members.push(Member {
                row: other,
                mask: mask | (1 << axis),
            });
        }
    }
    let mut by_mask = [usize::MAX; 8];
    for member in &members {
        by_mask[member.mask as usize] = member.row;
    }
    if members.iter().any(|m| {
        maps.iter()
            .any(|crate::region_context::AxisMap { axis, map }| {
                map.get(m.row) != Mirrored::Partner(by_mask[(m.mask ^ (1 << axis)) as usize])
            })
    }) {
        return Err(OrbitError::Conflicting);
    }
    Ok(members)
}

pub struct SourceReflection {
    pub maps: Arc<Vec<crate::region_context::AxisMap>>,
    pub hidden: Arc<Vec<bool>>,
    pub open_rim: Arc<Vec<bool>>,
    pub tolerance: f64,
    pub orbits: Orbits,
    pub rows: HashMap<usize, usize>,
    pub sources: Vec<usize>,
    cached: HashMap<usize, Vec<Member>>,
    pub failed: Option<usize>,
}

impl SourceReflection {
    pub fn new(
        maps: impl Into<Arc<Vec<crate::region_context::AxisMap>>>,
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
    pub fn from_validated(
        maps: Arc<Vec<crate::region_context::AxisMap>>,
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
            failed: None,
        }
    }

    pub fn orbit(&mut self, root: usize, budget: &Budget) -> Result<Vec<Member>, Error> {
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
            result.extend(self.orbit(v, budget)?.iter().map(|m| m.row));
        }
        Ok(result)
    }

    pub fn groups(
        &mut self,
        vertices: &[usize],
        budget: &Budget,
    ) -> Result<Vec<Vec<Member>>, Error> {
        let mut visited = HashSet::new();
        let mut groups = Vec::new();
        for &v in vertices {
            if visited.contains(&v) {
                continue;
            }
            let orbit = self.orbit(v, budget)?;
            visited.extend(orbit.iter().map(|m| m.row));
            groups.push(orbit);
        }
        Ok(groups)
    }

    pub fn register(
        &mut self,
        vertices: &[usize],
        mesh: &MeshInput,
        budget: &Budget,
    ) -> Result<(), Error> {
        budget.check()?;
        self.failed = None;
        if vertices.iter().all(|v| self.rows.contains_key(v)) {
            return Ok(());
        }
        for group in self.groups(vertices, budget)? {
            if self.rows.contains_key(&group[0].row) {
                continue;
            }
            let mut members = Vec::new();
            for Member { row: source, mask } in group {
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
                members.push(Member { row, mask });
            }
            self.orbits.add_orbits(vec![members])?;
        }
        Ok(())
    }

    pub fn projection_row(&self, vertex: usize) -> Option<usize> {
        self.rows.get(&vertex).copied()
    }
}
