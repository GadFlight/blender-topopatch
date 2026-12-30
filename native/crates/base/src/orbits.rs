// SPDX-License-Identifier: CC0-1.0
//! Symmetric projection over registered reflection orbits. `symmetry.Symmetry.project`
//! remains the Python reference; the orbit decoding and its errors stay in Python.

/// One orbit member: its row and the mirror axes, one bit per axis, that reflect the
/// orbit's root onto it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Member {
    pub row: usize,
    pub mask: u8,
}

/// A projected row and the position the projection gave it.
#[derive(Clone, Copy, Debug)]
pub struct Assignment {
    pub row: usize,
    pub point: Point64,
}

/// Why an orbit projection failed. Python reads it as the variant's name
/// (`symmetry.ProjectionKind`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FailureKind {
    /// Mirrored proposals disagree beyond the tolerance.
    StrictMismatch,
    /// The projection would move a hidden vertex.
    HiddenMoved,
    /// The projection would move a fixed open-rim vertex.
    OpenRimMoved,
}

/// A failed orbit projection: why, the orbit's rows and the measured distance behind it.
#[derive(Clone, Debug)]
pub struct Failure {
    pub kind: FailureKind,
    pub rows: Vec<usize>,
    pub distance: f64,
}

impl Default for Orbits {
    fn default() -> Self {
        Self::new()
    }
}

impl Orbits {
    pub fn new() -> Self {
        Orbits {
            base: Vec::new(),
            hidden: Vec::new(),
            open_rim: Vec::new(),
            orbits: Vec::new(),
            orbit_of: Vec::new(),
        }
    }

    /// Validate a whole batch before extending orbit membership.
    pub fn add_orbits(&mut self, groups: Vec<Vec<Member>>) -> Result<(), Error> {
        let mut pending = HashMap::new();
        for (group, members) in groups.iter().enumerate() {
            if members.is_empty() {
                return Err(Error::Invalid("Invalid orbit member"));
            }
            for &Member { row, mask } in members {
                if row >= self.base.len() || mask > 7 {
                    return Err(Error::Invalid("Invalid orbit member"));
                }
                if self.orbit_of[row].is_some()
                    || pending
                        .insert(row, group)
                        .is_some_and(|previous| previous != group)
                {
                    return Err(Error::Invalid("A vertex already belongs to an orbit"));
                }
            }
        }
        for members in groups {
            let index = self.orbits.len();
            for member in &members {
                self.orbit_of[member.row] = Some(index);
            }
            self.orbits.push(members);
        }
        Ok(())
    }
}
use crate::errors::Error;
use crate::vector::distance;
use std::collections::HashMap;

use crate::Point64;

impl FailureKind {
    pub fn name(self) -> &'static str {
        match self {
            Self::StrictMismatch => "STRICT_MISMATCH",
            Self::HiddenMoved => "HIDDEN_MOVED",
            Self::OpenRimMoved => "OPEN_RIM_MOVED",
        }
    }
}

impl Failure {
    /// The same failure with each row translated by `row`.
    pub fn mapped(self, row: impl Fn(usize) -> usize) -> Self {
        Self {
            rows: self.rows.into_iter().map(row).collect(),
            ..self
        }
    }
}

fn reflected(point: Point64, mask: u8) -> Point64 {
    std::array::from_fn(|axis| {
        if mask & (1 << axis) != 0 {
            -point[axis]
        } else {
            point[axis]
        }
    })
}

pub struct Orbits {
    pub base: Vec<Point64>,
    pub hidden: Vec<bool>,
    pub open_rim: Vec<bool>,
    pub orbits: Vec<Vec<Member>>,
    pub orbit_of: Vec<Option<usize>>,
}

pub struct Projection {
    pub assignments: Vec<Assignment>,
    pub changed: Vec<usize>,
    pub failure: Option<Failure>,
}

pub fn project(
    orbits: &Orbits,
    positions: &mut [Option<Point64>],
    order: &[usize],
    strict: bool,
    mirror_distance: f64,
) -> Projection {
    let mut visited = vec![false; orbits.base.len()];
    let mut assignments = Vec::new();
    let mut changed = Vec::new();
    for &row in order {
        if visited[row] {
            continue;
        }
        let members = &orbits.orbits[orbits.orbit_of[row].expect("registered row")];
        let proposals: Vec<Point64> = members
            .iter()
            .filter_map(|m| positions[m.row].map(|p| reflected(p, m.mask)))
            .collect();
        let count = proposals.len() as f64;
        let mean: Point64 =
            std::array::from_fn(|k| proposals.iter().map(|p| p[k]).sum::<f64>() / count);
        let displacement = members
            .iter()
            .filter_map(|m| positions[m.row].map(|p| distance(p, orbits.base[m.row])))
            .fold(0.0, f64::max);
        let tolerance = mirror_distance.max(displacement * 1e-6);
        if strict {
            let mismatch = proposals
                .iter()
                .map(|p| distance(*p, mean))
                .fold(0.0, f64::max);
            if mismatch > tolerance {
                let rows = members.iter().map(|m| m.row).collect();
                return Projection {
                    assignments,
                    changed,
                    failure: Some(Failure {
                        kind: FailureKind::StrictMismatch,
                        rows,
                        distance: mismatch,
                    }),
                };
            }
        }
        for &Member { row: other, mask } in members {
            let target = reflected(mean, mask);
            let moved = distance(target, orbits.base[other]);
            if orbits.hidden[other] && moved > 1e-7 {
                return Projection {
                    assignments,
                    changed,
                    failure: Some(Failure {
                        kind: FailureKind::HiddenMoved,
                        rows: vec![other],
                        distance: moved,
                    }),
                };
            }
            match positions[other] {
                Some(current) if current == target => {}
                Some(_) => changed.push(other),
                None => {
                    changed.push(other);
                    if !strict && orbits.open_rim[other] && moved > 1e-7 {
                        return Projection {
                            assignments,
                            changed,
                            failure: Some(Failure {
                                kind: FailureKind::OpenRimMoved,
                                rows: vec![other],
                                distance: moved,
                            }),
                        };
                    }
                }
            }
            positions[other] = Some(target);
            visited[other] = true;
            assignments.push(Assignment {
                row: other,
                point: target,
            });
        }
    }
    Projection {
        assignments,
        changed,
        failure: None,
    }
}

impl Orbits {
    pub fn complete_boundary(&self, positions: &mut [Option<Point64>], boundary: &[usize]) {
        for &row in boundary {
            let Some(point) = positions[row] else {
                continue;
            };
            let members = &self.orbits[self.orbit_of[row].expect("registered boundary orbit")];
            let mask = members.iter().find(|m| m.row == row).unwrap().mask;
            for member in members {
                if positions[member.row].is_none() {
                    positions[member.row] = Some(reflected(point, mask ^ member.mask));
                }
            }
        }
    }
    pub fn len(&self) -> usize {
        self.base.len()
    }

    pub fn is_empty(&self) -> bool {
        self.base.is_empty()
    }

    pub fn registered(&self, row: usize) -> bool {
        self.orbit_of.get(row).is_some_and(Option::is_some)
    }

    /// Register vertices with their source coordinates and blocking flags; returns the first row.
    pub fn add_vertices(
        &mut self,
        base: Vec<Point64>,
        hidden: Vec<bool>,
        open_rim: Vec<bool>,
    ) -> Result<usize, Error> {
        if base.len() != hidden.len() || base.len() != open_rim.len() {
            return Err(Error::Invalid("Vertex arrays must have equal lengths"));
        }
        if base.iter().flatten().any(|x| !x.is_finite()) {
            return Err(Error::Invalid("Vertex coordinates must be finite"));
        }
        let start = self.base.len();
        self.base.extend(base);
        self.hidden.extend(hidden);
        self.open_rim.extend(open_rim);
        self.orbit_of.resize(self.base.len(), None);
        Ok(start)
    }
}
