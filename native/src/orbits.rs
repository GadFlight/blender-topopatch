//! Symmetric projection over registered reflection orbits. `symmetry.Symmetry.project`
//! remains the Python reference; the orbit decoding and its errors stay in Python.
#[cfg(test)]
#[path = "../../tests/phase_reflection.rs"]
mod phase_tests;
use crate::mesh_input::MeshInput;
use crate::vector::distance;
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use std::collections::{HashMap, HashSet};

use crate::Point64;
type Member = (usize, u8);
type Assignment = (usize, Point64);
/// Error code, the orbit's rows and the measured distance behind it.
pub(crate) type Failure = (u8, Vec<usize>, f64);
pub const STRICT_MISMATCH: u8 = 1;
pub const HIDDEN_MOVED: u8 = 2;
pub const OPEN_RIM_MOVED: u8 = 3;

fn reflected(point: Point64, mask: u8) -> Point64 {
    std::array::from_fn(|axis| {
        if mask & (1 << axis) != 0 {
            -point[axis]
        } else {
            point[axis]
        }
    })
}

#[pyclass]
pub struct Orbits {
    base: Vec<Point64>,
    hidden: Vec<bool>,
    open_rim: Vec<bool>,
    orbits: Vec<Vec<Member>>,
    orbit_of: Vec<Option<usize>>,
}

pub(crate) struct Projection {
    pub assignments: Vec<Assignment>,
    pub changed: Vec<usize>,
    pub failure: Option<Failure>,
}

pub(crate) fn project(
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
            .filter_map(|&(other, mask)| positions[other].map(|p| reflected(p, mask)))
            .collect();
        let count = proposals.len() as f64;
        let mean: Point64 =
            std::array::from_fn(|k| proposals.iter().map(|p| p[k]).sum::<f64>() / count);
        let displacement = members
            .iter()
            .filter_map(|&(other, _)| positions[other].map(|p| distance(p, orbits.base[other])))
            .fold(0.0, f64::max);
        let tolerance = mirror_distance.max(displacement * 1e-6);
        if strict {
            let mismatch = proposals
                .iter()
                .map(|p| distance(*p, mean))
                .fold(0.0, f64::max);
            if mismatch > tolerance {
                let rows = members.iter().map(|m| m.0).collect();
                return Projection {
                    assignments,
                    changed,
                    failure: Some((STRICT_MISMATCH, rows, mismatch)),
                };
            }
        }
        for &(other, mask) in members {
            let target = reflected(mean, mask);
            let moved = distance(target, orbits.base[other]);
            if orbits.hidden[other] && moved > 1e-7 {
                return Projection {
                    assignments,
                    changed,
                    failure: Some((HIDDEN_MOVED, vec![other], moved)),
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
                            failure: Some((OPEN_RIM_MOVED, vec![other], moved)),
                        };
                    }
                }
            }
            positions[other] = Some(target);
            visited[other] = true;
            assignments.push((other, target));
        }
    }
    Projection {
        assignments,
        changed,
        failure: None,
    }
}

impl Orbits {
    pub(crate) fn complete_boundary(&self, positions: &mut [Option<Point64>], boundary: &[usize]) {
        for &row in boundary {
            let Some(point) = positions[row] else {
                continue;
            };
            let members = &self.orbits[self.orbit_of[row].expect("registered boundary orbit")];
            let mask = members.iter().find(|&&(v, _)| v == row).unwrap().1;
            for &(other, image) in members {
                if positions[other].is_none() {
                    positions[other] = Some(reflected(point, mask ^ image));
                }
            }
        }
    }
    pub(crate) fn len(&self) -> usize {
        self.base.len()
    }

    pub(crate) fn registered(&self, row: usize) -> bool {
        self.orbit_of.get(row).is_some_and(Option::is_some)
    }

    pub(crate) fn complete_rows(&self, rows: &HashSet<usize>) -> bool {
        rows.iter().all(|&row| {
            self.registered(row)
                && self.orbits[self.orbit_of[row].expect("registered orbit")]
                    .iter()
                    .all(|(other, _)| rows.contains(other))
        })
    }

    /// Register vertices with their source coordinates and blocking flags; returns the first row.
    pub(crate) fn add_vertices(
        &mut self,
        base: Vec<Point64>,
        hidden: Vec<bool>,
        open_rim: Vec<bool>,
    ) -> PyResult<usize> {
        if base.len() != hidden.len() || base.len() != open_rim.len() {
            return Err(PyValueError::new_err(
                "Vertex arrays must have equal lengths",
            ));
        }
        if base.iter().flatten().any(|x| !x.is_finite()) {
            return Err(PyValueError::new_err("Vertex coordinates must be finite"));
        }
        let start = self.base.len();
        self.base.extend(base);
        self.hidden.extend(hidden);
        self.open_rim.extend(open_rim);
        self.orbit_of.resize(self.base.len(), None);
        Ok(start)
    }
}

#[pymethods]
impl Orbits {
    #[new]
    pub(crate) fn new() -> Self {
        Orbits {
            base: Vec::new(),
            hidden: Vec::new(),
            open_rim: Vec::new(),
            orbits: Vec::new(),
            orbit_of: Vec::new(),
        }
    }

    /// Register source rows without rebuilding coordinate tuples in Python.
    fn add_mesh_vertices(
        &mut self,
        mesh: &MeshInput,
        rows: Vec<usize>,
        hidden: Vec<bool>,
        open_rim: Vec<bool>,
    ) -> PyResult<usize> {
        self.add_vertices(
            mesh.points(&rows)?
                .into_iter()
                .map(|p| p.map(f64::from))
                .collect(),
            hidden,
            open_rim,
        )
    }

    /// Validate a whole batch before extending orbit membership.
    pub(crate) fn add_orbits(&mut self, groups: Vec<Vec<Member>>) -> PyResult<()> {
        let mut pending = HashMap::new();
        for (group, members) in groups.iter().enumerate() {
            if members.is_empty() {
                return Err(PyValueError::new_err("Invalid orbit member"));
            }
            for &(row, mask) in members {
                if row >= self.base.len() || mask > 7 {
                    return Err(PyValueError::new_err("Invalid orbit member"));
                }
                if self.orbit_of[row].is_some()
                    || pending
                        .insert(row, group)
                        .is_some_and(|previous| previous != group)
                {
                    return Err(PyValueError::new_err(
                        "A vertex already belongs to an orbit",
                    ));
                }
            }
        }
        for members in groups {
            let index = self.orbits.len();
            for &(row, _) in &members {
                self.orbit_of[row] = Some(index);
            }
            self.orbits.push(members);
        }
        Ok(())
    }

    /// Project the proposed positions orbit by orbit in `order`.
    ///
    /// Returns the assigned (row, position) pairs in assignment order, the rows whose
    /// position was absent or differs, and an optional failure (code, rows, distance).
    #[pyo3(signature = (moved, order, strict, mirror_distance))]
    fn project(
        &self,
        py: Python<'_>,
        moved: Vec<Assignment>,
        order: Vec<usize>,
        strict: bool,
        mirror_distance: f64,
    ) -> PyResult<(Vec<Assignment>, Vec<usize>, Option<Failure>)> {
        let count = self.base.len();
        if moved
            .iter()
            .any(|&(row, p)| row >= count || p.iter().any(|x| !x.is_finite()))
            || order
                .iter()
                .any(|&row| row >= count || self.orbit_of[row].is_none())
            || !mirror_distance.is_finite()
        {
            return Err(PyValueError::new_err("Invalid projection input"));
        }
        let mut positions = vec![None; count];
        for (row, point) in moved {
            positions[row] = Some(point);
        }
        // Orbits are disjoint, so an orbit without a proposal now never gains one; its mean
        // would be NaN. The Python reference refuses the same input.
        if order.iter().any(|&row| {
            self.orbits[self.orbit_of[row].expect("checked above")]
                .iter()
                .all(|&(other, _)| positions[other].is_none())
        }) {
            return Err(PyValueError::new_err(
                "An ordered orbit has no proposed position",
            ));
        }
        let result =
            py.detach(move || project(self, &mut positions, &order, strict, mirror_distance));
        Ok((result.assignments, result.changed, result.failure))
    }
}

#[cfg(test)]
mod tests {
    #[test]
    fn orbit_batches_validate_atomically_and_keep_center_plane_masks() {
        let mut orbits = super::Orbits::new();
        orbits
            .add_vertices(vec![[0.; 3]; 3], vec![false; 3], vec![false; 3])
            .unwrap();
        assert!(orbits.add_orbits(vec![vec![(0, 0)], vec![(3, 0)]]).is_err());
        assert!(orbits.orbits.is_empty());
        assert!(orbits.add_orbits(vec![vec![(0, 0)], vec![(0, 1)]]).is_err());
        assert!(orbits.orbit_of.iter().all(Option::is_none));
        orbits
            .add_orbits(vec![vec![(0, 0), (0, 1)], vec![(1, 0)]])
            .unwrap();
        assert_eq!(orbits.orbit_of, vec![Some(0), Some(1), None]);
        assert!(orbits.add_orbits(vec![vec![(2, 0)], vec![(1, 0)]]).is_err());
        assert_eq!(orbits.orbit_of[2], None);
        orbits.add_orbits(vec![vec![(2, 0)]]).unwrap();
    }

    use super::*;

    fn mirrored_pair() -> Orbits {
        let mut orbits = Orbits::new();
        orbits.base = vec![[1., 0., 0.], [-1., 0., 0.], [0., 0., 1.]];
        orbits.hidden = vec![false; 3];
        orbits.open_rim = vec![false; 3];
        orbits.orbit_of = vec![Some(0), Some(0), Some(1)];
        orbits.orbits = vec![vec![(0, 0), (1, 1)], vec![(2, 0), (2, 1)]];
        orbits
    }

    #[test]
    fn averages_reflected_proposals_and_pins_plane_vertices() {
        let orbits = mirrored_pair();
        let mut positions = vec![
            Some([1.2, 0.5, 0.]),
            Some([-1.0, 0.5, 0.]),
            Some([0.3, 0., 1.]),
        ];
        let result = project(&orbits, &mut positions, &[0, 2], false, 1e-5);
        assert!(result.failure.is_none());
        assert_eq!(positions[0], Some([1.1, 0.5, 0.]));
        assert_eq!(positions[1], Some([-1.1, 0.5, 0.]));
        assert_eq!(positions[2], Some([0., 0., 1.]));
        // The plane vertex's second, reflected target equals its first: -0.0 == 0.0.
        assert_eq!(result.changed, vec![0, 1, 2]);
    }

    #[test]
    fn strict_mismatch_and_blocked_vertices_fail() {
        let mut orbits = mirrored_pair();
        let mut positions = vec![Some([1.2, 0., 0.]), Some([-1.0, 0., 0.]), None];
        let result = project(&orbits, &mut positions, &[0], true, 1e-5);
        assert_eq!(result.failure.as_ref().map(|f| f.0), Some(STRICT_MISMATCH));
        orbits.hidden[1] = true;
        let mut positions = vec![Some([1.2, 0., 0.]), None, None];
        let result = project(&orbits, &mut positions, &[0], false, 1e-5);
        assert_eq!(result.failure.as_ref().map(|f| f.0), Some(HIDDEN_MOVED));
        orbits.hidden[1] = false;
        orbits.open_rim[1] = true;
        let mut positions = vec![Some([1.2, 0., 0.]), None, None];
        let result = project(&orbits, &mut positions, &[0], false, 1e-5);
        assert_eq!(result.failure.as_ref().map(|f| f.0), Some(OPEN_RIM_MOVED));
    }
}
