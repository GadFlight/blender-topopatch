//! Owned conjugate-gradient solve: no Python callbacks between iterations.
use crate::budget::{Budget, valid_seconds};
use crate::errors::Error;
use crate::mesh_input::{MeshInput, Topology};
use pyo3::exceptions::{PyTimeoutError, PyValueError};
use pyo3::prelude::*;
use rayon::prelude::*;
use std::collections::{HashMap, HashSet};
use std::sync::Arc;

use crate::Point64;
type Neighbors = Vec<Vec<(usize, f64)>>;
const PARALLEL_ROWS: usize = 4096;

fn neighbor_edges<'a, T>(
    topology: &Topology,
    vertices: &[usize],
    neighbors: &'a [T],
) -> Result<Vec<Vec<usize>>, Error>
where
    &'a T: IntoIterator<Item = &'a usize>,
{
    vertices
        .iter()
        .map(|&vertex| {
            neighbors
                .get(vertex)
                .ok_or(Error::Invalid("Diffusion vertex has no neighbor row"))?
                .into_iter()
                .map(|&other| {
                    topology
                        .edge_between(vertex, other)
                        .ok_or(Error::Invalid("Diffusion neighbor is not a mesh edge"))
                })
                .collect()
        })
        .collect()
}

#[cfg(test)]
#[path = "../../tests/native_diffusion.rs"]
mod scaling_tests;

fn inner(a: &[Point64], b: &[Point64]) -> f64 {
    // Fixed summation order makes results independent of the Rayon worker count.
    a.iter()
        .zip(b)
        .flat_map(|(a, b)| (0..3).map(move |k| a[k] * b[k]))
        .sum()
}

fn multiply(diagonal: &[f64], adjacent: &Neighbors, values: &[Point64], result: &mut [Point64]) {
    let row = |i: usize, output: &mut Point64| {
        let mut sum = [0.0; 3];
        for &(j, weight) in &adjacent[i] {
            for k in 0..3 {
                sum[k] += weight * values[j][k];
            }
        }
        *output = std::array::from_fn(|k| diagonal[i] * values[i][k] - sum[k]);
    };
    if result.len() >= PARALLEL_ROWS {
        result
            .par_iter_mut()
            .enumerate()
            .for_each(|(i, output)| row(i, output));
    } else {
        result
            .iter_mut()
            .enumerate()
            .for_each(|(i, output)| row(i, output));
    }
}

pub(crate) fn solve(
    diagonal: &[f64],
    adjacent: &Neighbors,
    rhs: &[Point64],
    tolerance: f64,
    seconds: Option<f64>,
) -> Result<Vec<Point64>, Error> {
    solve_checked(diagonal, adjacent, rhs, tolerance, seconds, &|| Ok(()))
}

pub(crate) fn solve_checked(
    diagonal: &[f64],
    adjacent: &Neighbors,
    rhs: &[Point64],
    tolerance: f64,
    seconds: Option<f64>,
    check: &dyn Fn() -> Result<(), Error>,
) -> Result<Vec<Point64>, Error> {
    check()?;
    // Validated by every entry point; Budget itself cannot panic on a bad value.
    let budget = Budget::start(seconds);
    let count = diagonal.len();
    let mut residual = rhs.to_vec();
    let mut displacement = vec![[0.0; 3]; count];
    let mut preconditioned: Vec<Point64> = residual
        .iter()
        .zip(diagonal)
        .map(|(r, d)| r.map(|v| v / d))
        .collect();
    let mut direction = preconditioned.clone();
    let mut product = vec![[0.0; 3]; count];
    let mut energy = inner(&residual, &preconditioned);
    // Energy is sum(diagonal * preconditioned_residual^2), not squared length.
    // This floor bounds the correction norm and scales with equivalent A/b systems.
    let minimum_diagonal = diagonal.iter().copied().reduce(f64::min).unwrap_or(1.);
    let threshold = (energy * 1e-12).max(tolerance * tolerance * 1e-6 * minimum_diagonal);
    // In exact arithmetic CG needs at most the system dimension. A fixed ceiling
    // below that dimension rejects valid long paths; the shared budget bounds time.
    for _ in 0..count + 1 {
        check()?;
        budget.check()?;
        if !energy.is_finite() {
            return Err(Error::Solve("Nonfinite values", 0));
        }
        if energy <= threshold {
            return Ok(displacement);
        }
        multiply(diagonal, adjacent, &direction, &mut product);
        let denominator = inner(&direction, &product);
        if denominator <= 0.0 {
            return Err(Error::Solve("Solve did not converge", 0));
        }
        let alpha = energy / denominator;
        for i in 0..count {
            for k in 0..3 {
                displacement[i][k] += alpha * direction[i][k];
                residual[i][k] -= alpha * product[i][k];
                preconditioned[i][k] = residual[i][k] / diagonal[i];
            }
        }
        let updated = inner(&residual, &preconditioned);
        let beta = updated / energy;
        for (direction, &preconditioned) in direction
            .as_flattened_mut()
            .iter_mut()
            .zip(preconditioned.as_flattened())
        {
            *direction = preconditioned + beta * *direction;
        }
        energy = updated;
    }
    check()?;
    budget.check()?;
    if !energy.is_finite() {
        Err(Error::Solve("Nonfinite values", 0))
    } else if energy <= threshold {
        Ok(displacement)
    } else {
        Err(Error::Solve("Iteration limit reached", 0))
    }
}

#[pyfunction]
#[pyo3(signature = (diagonal, adjacent, rhs, tolerance, seconds=None))]
pub fn solve_diffusion(
    py: Python<'_>,
    diagonal: Vec<f64>,
    adjacent: Neighbors,
    rhs: Vec<Point64>,
    tolerance: f64,
    seconds: Option<f64>,
) -> PyResult<Vec<Point64>> {
    // Validation is O(nonzeros), so it runs with the solve after releasing Python.
    py.detach(move || {
        let count = diagonal.len();
        if adjacent.len() != count
            || rhs.len() != count
            || !tolerance.is_finite()
            || tolerance < 0.0
            || !valid_seconds(seconds)
            || diagonal.iter().any(|d| !d.is_finite() || *d <= 0.0)
            || rhs.iter().flatten().any(|v| !v.is_finite())
            || adjacent
                .iter()
                .flatten()
                .any(|(j, w)| *j >= count || !w.is_finite() || *w < 0.0)
        {
            return Err(Error::Invalid("Invalid diffusion system"));
        }
        solve(&diagonal, &adjacent, &rhs, tolerance, seconds)
    })
    .map_err(PyErr::from)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reflected_system_accumulates_both_sides_and_signed_edges() {
        let system = (
            vec![2., 3.],
            vec![vec![(1, 1.)], vec![(0, 1.)]],
            vec![[1., 1., 1.], [2., 2., 2.]],
        );
        let layout = vec![(0, [1., 1., 0.], [0.; 3]), (0, [-1., 1., 0.], [0.; 3])];
        let result = reflected_solve(system, &layout, 1, 1e-9, None).unwrap();
        assert!((result[0][0] + 1. / 7.).abs() < 1e-12);
        assert!((result[1][0] - 1. / 7.).abs() < 1e-12);
        assert_eq!(result[0][1], 1.);
        assert_eq!(result[1][1], 1.);
        assert_eq!(result[0][2], 0.);
    }

    #[test]
    fn fixed_boundary_equilibrium_and_deadline() {
        let adjacent = vec![vec![(1, 1.0)], vec![(0, 1.0)]];
        let result = solve(&[2.0, 2.0], &adjacent, &[[0.0; 3], [3.0; 3]], 1e-7, None).unwrap();
        assert_eq!(result, vec![[1.0; 3], [2.0; 3]]);
        assert_eq!(
            solve(&[2.0, 2.0], &adjacent, &[[0.0; 3]; 2], 1e-7, Some(0.0)),
            Err(Error::Timeout)
        );
    }

    #[test]
    fn parallel_rows_match_serial_rows() {
        let diagonal = vec![2.0; PARALLEL_ROWS];
        let adjacent = vec![vec![(0, 0.5)]; PARALLEL_ROWS];
        let values = vec![[1.0, 2.0, 3.0]; PARALLEL_ROWS];
        let mut output = vec![[0.0; 3]; PARALLEL_ROWS];
        multiply(&diagonal, &adjacent, &values, &mut output);
        assert!(output.iter().all(|row| *row == [1.5, 3.0, 4.5]));
    }
}

/// Source-weighted rows keep the caller-supplied edge order (production: the owned CSR index in
/// source-edge order); only newly reached rows cross Python.
#[pyclass]
pub struct Diffusion {
    positions: Arc<Vec<f32>>,
    topology: Arc<Topology>,
    tolerance: f64,
    rows: HashMap<usize, (f64, Vec<(usize, f64)>)>,
}

type SystemRow = (f64, Vec<(usize, f64)>, Point64);

type System = (Vec<f64>, Neighbors, Vec<Point64>);

/// Each source displacement is an affine function of one representative per axis.
/// Zero signs eliminate components fixed by a reflection plane. Accumulating source
/// rows directly forms T^t A T without constructing either dense matrix.
fn reflected_solve(
    system: System,
    layout: &[(usize, [f64; 3], Point64)],
    groups: usize,
    tolerance: f64,
    seconds: Option<f64>,
) -> Result<Vec<Point64>, Error> {
    let budget = Budget::start(seconds);
    let (diagonal, adjacent, rhs) = system;
    let mut result: Vec<Point64> = layout.iter().map(|row| row.2).collect();
    for axis in 0..3 {
        budget.check()?;
        let mut active = vec![None; groups];
        let mut count = 0;
        for &(group, signs, _) in layout {
            if signs[axis] != 0. && active[group].is_none() {
                active[group] = Some(count);
                count += 1;
            }
        }
        let mut d = vec![0.; count];
        let mut b = vec![[0.; 3]; count];
        let mut edges = vec![std::collections::BTreeMap::<usize, f64>::new(); count];
        for (i, &(group, signs, offset)) in layout.iter().enumerate() {
            if i % 1024 == 0 {
                budget.check()?;
            }
            if signs[axis] == 0. {
                continue;
            }
            let row = active[group].unwrap();
            let sign = signs[axis];
            d[row] += diagonal[i];
            let mut value = rhs[i][axis] - diagonal[i] * offset[axis];
            for &(j, weight) in &adjacent[i] {
                let (other, other_sign, other_offset) = layout[j];
                value += weight * other_offset[axis];
                if other_sign[axis] != 0. {
                    let column = active[other].unwrap();
                    let coefficient = weight * sign * other_sign[axis];
                    if column == row {
                        d[row] -= coefficient;
                    } else {
                        *edges[row].entry(column).or_default() += coefficient;
                    }
                }
            }
            b[row][0] += sign * value;
        }
        if d.iter().any(|v| !v.is_finite() || *v <= 0.) {
            return Err(Error::Solve("Invalid reflected diffusion diagonal", 0));
        }
        let a = edges
            .into_iter()
            .map(|row| row.into_iter().collect())
            .collect();
        let solved = solve(&d, &a, &b, tolerance, budget.remaining())?;
        for (i, &(group, signs, _)) in layout.iter().enumerate() {
            if signs[axis] != 0. {
                result[i][axis] += signs[axis] * solved[active[group].unwrap()][0];
            }
        }
    }
    Ok(result)
}

impl Diffusion {
    /// Preserve caller neighbor order, which fixes floating-point accumulation order.
    pub(crate) fn add_neighbor_rows<'a, T>(
        &mut self,
        vertices: Vec<usize>,
        neighbors: &'a [T],
    ) -> PyResult<()>
    where
        &'a T: IntoIterator<Item = &'a usize>,
    {
        let edges = neighbor_edges(&self.topology, &vertices, neighbors)?;
        self.add_rows(vertices, edges)
    }

    pub(crate) fn belongs_to(&self, mesh: &MeshInput) -> bool {
        Arc::ptr_eq(&self.positions, &mesh.positions) && Arc::ptr_eq(&self.topology, &mesh.topology)
    }
    pub(crate) fn assemble(
        &self,
        movable: &[usize],
        fixed: &[(usize, [f32; 3])],
        seconds: Option<f64>,
        origin: Option<[f32; 3]>,
    ) -> PyResult<System> {
        let budget = Budget::start(seconds);
        let indices: HashMap<_, _> = movable.iter().enumerate().map(|(i, &v)| (v, i)).collect();
        let fixed_map: HashMap<_, _> = fixed.iter().copied().collect();
        if indices.len() != movable.len()
            || fixed_map.len() != fixed.len()
            || movable
                .iter()
                .any(|v| !self.rows.contains_key(v) || fixed_map.contains_key(v))
            || fixed
                .iter()
                .any(|(v, p)| *v >= self.positions.len() / 3 || p.iter().any(|x| !x.is_finite()))
            || !valid_seconds(seconds)
        {
            return Err(PyValueError::new_err("Invalid captured diffusion inputs"));
        }
        let row = |v: &usize| -> PyResult<SystemRow> {
            if budget.expired() {
                return Err(PyTimeoutError::new_err(
                    "Diffusion calculation limit reached",
                ));
            }
            let (diagonal, source) = &self.rows[v];
            let mut neighbors = Vec::with_capacity(source.len());
            let mut rhs = [0.0_f32; 3];
            for &(other, weight) in source {
                let weight = if origin.is_some() { 1. } else { weight };
                if let Some(&index) = indices.get(&other) {
                    neighbors.push((index, weight));
                } else {
                    let value = fixed_map.get(&other).copied().unwrap_or_else(|| {
                        origin.map_or([0.; 3], |origin| {
                            std::array::from_fn(|k| self.positions[other * 3 + k] - origin[k])
                        })
                    });
                    for k in 0..3 {
                        rhs[k] += value[k] * weight as f32;
                    }
                }
            }
            Ok((
                if origin.is_some() {
                    source.len() as f64
                } else {
                    *diagonal
                },
                neighbors,
                rhs.map(f64::from),
            ))
        };
        let rows: Vec<_> = if movable.len() >= PARALLEL_ROWS {
            movable.par_iter().map(row).collect::<PyResult<_>>()?
        } else {
            movable.iter().map(row).collect::<PyResult<_>>()?
        };
        let mut diagonal = Vec::with_capacity(rows.len());
        let mut adjacent = Vec::with_capacity(rows.len());
        let mut rhs = Vec::with_capacity(rows.len());
        for (d, a, r) in rows {
            diagonal.push(d);
            adjacent.push(a);
            rhs.push(r);
        }
        Ok((diagonal, adjacent, rhs))
    }
}

#[pymethods]
impl Diffusion {
    #[new]
    pub(crate) fn new(mesh: &MeshInput, tolerance: f64) -> PyResult<Self> {
        if !tolerance.is_finite() || tolerance <= 0.0 {
            return Err(PyValueError::new_err("Invalid diffusion tolerance"));
        }
        Ok(Self {
            positions: Arc::clone(&mesh.positions),
            topology: Arc::clone(&mesh.topology),
            tolerance,
            rows: HashMap::new(),
        })
    }

    /// Complete movable reflection groups, in source-vertex indices. Duplicate
    /// members encode stabilizers (vertices fixed by one or several planes).
    pub(crate) fn solve_reflected(
        &self,
        py: Python<'_>,
        movable: Vec<usize>,
        fixed: Vec<(usize, [f32; 3])>,
        groups: Vec<Vec<(usize, u8)>>,
        seconds: Option<f64>,
    ) -> PyResult<Vec<Point64>> {
        let budget = Budget::start(seconds);
        py.detach(|| {
            let system = self.assemble(&movable, &fixed, seconds, None)?;
            let indices: HashMap<_, _> = movable.iter().enumerate().map(|(i, &v)| (v, i)).collect();
            let mut layout = vec![(usize::MAX, [0.; 3], [0.; 3]); movable.len()];
            for (group, members) in groups.iter().enumerate() {
                budget.check()?;
                let Some(&(root, mask)) = members.first() else {
                    return Err(PyValueError::new_err("Empty reflected diffusion group"));
                };
                if mask != 0 || !indices.contains_key(&root) {
                    return Err(PyValueError::new_err("Invalid reflected diffusion root"));
                }
                let mut base: Point64 =
                    std::array::from_fn(|k| f64::from(self.positions[3 * root + k]));
                let mut planes = 0;
                for &(v, mask) in members {
                    if !indices.contains_key(&v) || mask > 7 {
                        return Err(PyValueError::new_err("Invalid reflected diffusion member"));
                    }
                    if v == root {
                        planes |= mask;
                    }
                }
                // A complete reflection group is a subgroup of the eight axis masks.
                // Equal member IDs must be exactly the stabilizer's cosets.
                let masks: HashMap<_, _> = members.iter().map(|&(v, mask)| (mask, v)).collect();
                if masks.len() != members.len()
                    || members.len() > 8
                    || members.iter().any(|&(a, ma)| {
                        members.iter().any(|&(b, mb)| {
                            !masks.contains_key(&(ma ^ mb))
                                || ((a == b) != (masks[&(ma ^ mb)] == root))
                        })
                    })
                {
                    return Err(PyValueError::new_err(
                        "Invalid reflected diffusion group action",
                    ));
                }
                for (axis, value) in base.iter_mut().enumerate() {
                    if planes & (1 << axis) != 0 {
                        *value = 0.;
                    }
                }
                for &(v, mask) in members {
                    let row = indices[&v];
                    if layout[row].0 == group {
                        continue;
                    }
                    if layout[row].0 != usize::MAX {
                        return Err(PyValueError::new_err(
                            "Overlapping reflected diffusion groups",
                        ));
                    }
                    let signs = std::array::from_fn(|k| {
                        if planes & (1 << k) != 0 {
                            0.
                        } else if mask & (1 << k) != 0 {
                            -1.
                        } else {
                            1.
                        }
                    });
                    let offset = std::array::from_fn(|k| {
                        let reflected = if mask & (1 << k) != 0 {
                            -base[k]
                        } else {
                            base[k]
                        };
                        reflected - f64::from(self.positions[3 * v + k])
                    });
                    layout[row] = (group, signs, offset);
                }
            }
            if layout.iter().any(|row| row.0 == usize::MAX) {
                return Err(PyValueError::new_err(
                    "Incomplete reflected diffusion groups",
                ));
            }
            reflected_solve(
                system,
                &layout,
                groups.len(),
                self.tolerance,
                budget.remaining(),
            )
            .map_err(PyErr::from)
        })
    }

    /// Ensure stable source-edge rows inside Rust; retries after an interrupted solve
    /// can reuse rows registered before cancellation without resending their neighbors.
    pub(crate) fn add_source_rows(&mut self, vertices: Vec<usize>) -> PyResult<()> {
        if vertices.iter().any(|&v| v >= self.positions.len() / 3)
            || vertices.iter().collect::<HashSet<_>>().len() != vertices.len()
        {
            return Err(PyValueError::new_err("Diffusion vertex outside mesh"));
        }
        let vertices: Vec<_> = vertices
            .into_iter()
            .filter(|v| !self.rows.contains_key(v))
            .collect();
        let edges = vertices
            .iter()
            .map(|&v| {
                self.topology
                    .vertex_edges()
                    .at(v)
                    .iter()
                    .map(|&e| e as usize)
                    .collect()
            })
            .collect();
        self.add_rows(vertices, edges)
    }

    pub(crate) fn distribute(
        &mut self,
        py: Python<'_>,
        movable: Vec<usize>,
        fixed: Vec<(usize, [f32; 3])>,
        seconds: Option<f64>,
    ) -> PyResult<Vec<[f32; 3]>> {
        if fixed.is_empty() || !valid_seconds(seconds) {
            return Err(PyValueError::new_err("Invalid uniform diffusion input"));
        }
        let budget = Budget::start(seconds);
        py.detach(|| {
            budget.check()?;
            self.add_source_rows(
                movable
                    .iter()
                    .filter(|v| !self.rows.contains_key(v))
                    .copied()
                    .collect(),
            )?;
            let mut origin = [0f32; 3];
            for (_, p) in &fixed {
                for k in 0..3 {
                    origin[k] += p[k];
                }
            }
            for value in &mut origin {
                *value /= fixed.len() as f32;
            }
            let anchors: Vec<_> = fixed
                .into_iter()
                .map(|(v, p)| (v, std::array::from_fn(|k| p[k] - origin[k])))
                .collect();
            let (diagonal, adjacent, rhs) =
                self.assemble(&movable, &anchors, budget.remaining(), Some(origin))?;
            let solved = solve(
                &diagonal,
                &adjacent,
                &rhs,
                self.tolerance,
                budget.remaining(),
            )?;
            Ok(solved
                .into_iter()
                .map(|p| std::array::from_fn(|k| origin[k] + p[k] as f32))
                .collect())
        })
    }

    /// Register preselected edges without changing their accumulation order.
    pub(crate) fn add_rows(&mut self, rows: Vec<usize>, edges: Vec<Vec<usize>>) -> PyResult<()> {
        if rows.len() != edges.len()
            || rows.iter().collect::<HashSet<_>>().len() != rows.len()
            || rows
                .iter()
                .any(|v| *v >= self.positions.len() / 3 || self.rows.contains_key(v))
        {
            return Err(PyValueError::new_err("Invalid diffusion registration"));
        }
        let mut additions = Vec::with_capacity(rows.len());
        for (vertex, edges) in rows.into_iter().zip(edges) {
            if edges.iter().collect::<HashSet<_>>().len() != edges.len() {
                return Err(PyValueError::new_err("Duplicate diffusion edge"));
            }
            let mut neighbors = Vec::with_capacity(edges.len());
            let mut total = 0.0;
            for edge in edges {
                if edge >= self.topology.edges.len() / 2 {
                    return Err(PyValueError::new_err("Diffusion edge outside mesh"));
                }
                let [a, b] = self.topology.ends(edge);
                let other = if a == vertex {
                    b
                } else if b == vertex {
                    a
                } else {
                    return Err(PyValueError::new_err(
                        "Diffusion edge does not touch vertex",
                    ));
                };
                let delta = std::array::from_fn(|k| {
                    self.positions[vertex * 3 + k] - self.positions[other * 3 + k]
                });
                let length = f64::from(crate::vector::dot(delta, delta).sqrt());
                if !length.is_finite() {
                    return Err(PyValueError::new_err("Nonfinite diffusion edge"));
                }
                let weight = 1.0 / length.max(self.tolerance);
                total += weight;
                neighbors.push((other, weight));
            }
            if total <= 0.0 || !total.is_finite() {
                return Err(PyValueError::new_err("Invalid diffusion diagonal"));
            }
            additions.push((vertex, (total, neighbors)));
        }
        self.rows.extend(additions);
        Ok(())
    }

    /// Assemble and solve in one detached call. The assembled system is valid by
    /// construction except that an f32 rhs can overflow, which the solver reports.
    pub(crate) fn solve(
        &self,
        py: Python<'_>,
        movable: Vec<usize>,
        fixed: Vec<(usize, [f32; 3])>,
        seconds: Option<f64>,
    ) -> PyResult<Vec<Point64>> {
        let budget = Budget::start(seconds);
        py.detach(|| {
            // assemble rejects an invalid budget before the solver starts.
            let (diagonal, adjacent, rhs) = self.assemble(&movable, &fixed, seconds, None)?;
            solve(
                &diagonal,
                &adjacent,
                &rhs,
                self.tolerance,
                budget.remaining(),
            )
            .map_err(PyErr::from)
        })
    }
}

#[cfg(test)]
mod cancellation_tests {
    use super::*;
    use std::cell::Cell;

    #[test]
    fn cancellation_is_checked_inside_solver_iterations() {
        let diagonal = vec![2.; 32];
        let adjacent: Neighbors = (0..32)
            .map(|i| {
                let mut row = Vec::new();
                if i > 0 {
                    row.push((i - 1, 1.));
                }
                if i < 31 {
                    row.push((i + 1, 1.));
                }
                row
            })
            .collect();
        let mut rhs = vec![[0.; 3]; 32];
        rhs[0] = [1., 0., 0.];
        let checks = Cell::new(0);
        let result = solve_checked(&diagonal, &adjacent, &rhs, 1e-9, None, &|| {
            checks.set(checks.get() + 1);
            if checks.get() == 3 {
                Err(Error::Timeout)
            } else {
                Ok(())
            }
        });
        assert_eq!(result, Err(Error::Timeout));
        assert_eq!(checks.get(), 3);
    }
}
