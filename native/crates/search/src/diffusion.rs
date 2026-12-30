// SPDX-License-Identifier: CC0-1.0
//! Owned conjugate-gradient solve: no Python callbacks between iterations.
use crate::budget::{Budget, valid_seconds};
use crate::errors::{Error, Fault, FaultKind};
use crate::mesh_input::{MeshInput, Topology};
use crate::orbits::Member;
use rayon::prelude::*;
use std::collections::{HashMap, HashSet};
use std::sync::Arc;

use crate::{Point64, Position};

/// One off-diagonal matrix entry: the coupled row (or source vertex) and its weight.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Coupling {
    pub other: usize,
    pub weight: f64,
}

/// Each source displacement is an affine function of one representative per axis.
/// Zero signs eliminate components fixed by a reflection plane. Accumulating source
/// rows directly forms T^t A T without constructing either dense matrix.
/// How one movable row follows its reflection group's representative: the group, the sign
/// of each axis (zero where a reflection plane fixes the component) and the offset that
/// reflects the representative's position onto the row.
#[derive(Clone, Copy, Debug)]
pub struct Placement {
    pub group: usize,
    pub signs: [f64; 3],
    pub offset: Point64,
}

impl Coupling {
    pub fn new(other: usize, weight: f64) -> Self {
        Self { other, weight }
    }
}

pub type Neighbors = Vec<Vec<Coupling>>;
pub const PARALLEL_ROWS: usize = 4096;

pub fn neighbor_edges<'a, T>(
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

impl Diffusion {
    pub fn new(mesh: &MeshInput, tolerance: f64) -> Result<Self, Fault> {
        if !tolerance.is_finite() || tolerance <= 0.0 {
            return Err(Fault::invalid("Invalid diffusion tolerance"));
        }
        Ok(Self {
            positions: Arc::clone(&mesh.positions),
            topology: Arc::clone(&mesh.topology),
            tolerance,
            rows: HashMap::new(),
        })
    }

    /// Ensure stable source-edge rows inside Rust; retries after an interrupted solve
    /// can reuse rows registered before cancellation without resending their neighbors.
    pub fn add_source_rows(&mut self, vertices: Vec<usize>) -> Result<(), Fault> {
        if vertices.iter().any(|&v| v >= self.positions.len() / 3)
            || vertices.iter().collect::<HashSet<_>>().len() != vertices.len()
        {
            return Err(Fault::invalid("Diffusion vertex outside mesh"));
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

    /// Assemble and solve in one detached call. The assembled system is valid by
    /// construction except that an f32 rhs can overflow, which the solver reports.
    pub fn solve(
        &self,
        movable: Vec<usize>,
        fixed: Vec<Position>,
        seconds: Option<f64>,
    ) -> Result<Vec<Point64>, Fault> {
        let budget = Budget::start(seconds);
        {
            // assemble rejects an invalid budget before the solver starts.
            let System {
                diagonal,
                adjacent,
                rhs,
            } = self.assemble(&movable, &fixed, seconds, None)?;
            solve(
                &diagonal,
                &adjacent,
                &rhs,
                self.tolerance,
                budget.remaining(),
            )
            .map_err(Fault::from)
        }
    }

    /// Complete movable reflection groups, in source-vertex indices. Duplicate
    /// members encode stabilizers (vertices fixed by one or several planes).
    pub fn solve_reflected(
        &self,
        movable: Vec<usize>,
        fixed: Vec<Position>,
        groups: Vec<Vec<Member>>,
        seconds: Option<f64>,
    ) -> Result<Vec<Point64>, Fault> {
        let budget = Budget::start(seconds);
        {
            let system = self.assemble(&movable, &fixed, seconds, None)?;
            let indices: HashMap<_, _> = movable.iter().enumerate().map(|(i, &v)| (v, i)).collect();
            let mut layout: Vec<Option<Placement>> = vec![None; movable.len()];
            for (group, members) in groups.iter().enumerate() {
                budget.check()?;
                let Some(&Member { row: root, mask }) = members.first() else {
                    return Err(Fault::invalid("Empty reflected diffusion group"));
                };
                if mask != 0 || !indices.contains_key(&root) {
                    return Err(Fault::invalid("Invalid reflected diffusion root"));
                }
                let mut base: Point64 =
                    std::array::from_fn(|k| f64::from(self.positions[3 * root + k]));
                let mut planes = 0;
                for &Member { row: v, mask } in members {
                    if !indices.contains_key(&v) || mask > 7 {
                        return Err(Fault::invalid("Invalid reflected diffusion member"));
                    }
                    if v == root {
                        planes |= mask;
                    }
                }
                // A complete reflection group is a subgroup of the eight axis masks.
                // Equal member IDs must be exactly the stabilizer's cosets.
                let masks: HashMap<_, _> = members.iter().map(|m| (m.mask, m.row)).collect();
                if masks.len() != members.len()
                    || members.len() > 8
                    || members.iter().any(|a| {
                        members.iter().any(|b| {
                            !masks.contains_key(&(a.mask ^ b.mask))
                                || ((a.row == b.row) != (masks[&(a.mask ^ b.mask)] == root))
                        })
                    })
                {
                    return Err(Fault::invalid("Invalid reflected diffusion group action"));
                }
                for (axis, value) in base.iter_mut().enumerate() {
                    if planes & (1 << axis) != 0 {
                        *value = 0.;
                    }
                }
                for &Member { row: v, mask } in members {
                    let row = indices[&v];
                    match layout[row] {
                        Some(placed) if placed.group == group => continue,
                        Some(_) => {
                            return Err(Fault::invalid("Overlapping reflected diffusion groups"));
                        }
                        None => {}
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
                    layout[row] = Some(Placement {
                        group,
                        signs,
                        offset,
                    });
                }
            }
            let Some(layout) = layout.into_iter().collect::<Option<Vec<_>>>() else {
                return Err(Fault::invalid("Incomplete reflected diffusion groups"));
            };
            reflected_solve(
                system,
                &layout,
                groups.len(),
                self.tolerance,
                budget.remaining(),
            )
            .map_err(Fault::from)
        }
    }
}

impl Diffusion {
    pub fn distribute(
        &mut self,
        movable: Vec<usize>,
        fixed: Vec<Position>,
        seconds: Option<f64>,
    ) -> Result<Vec<[f32; 3]>, Fault> {
        if fixed.is_empty() || !valid_seconds(seconds) {
            return Err(Fault::invalid("Invalid uniform diffusion input"));
        }
        let budget = Budget::start(seconds);
        {
            budget.check()?;
            self.add_source_rows(
                movable
                    .iter()
                    .filter(|v| !self.rows.contains_key(v))
                    .copied()
                    .collect(),
            )?;
            let mut origin = [0f32; 3];
            for Position { point: p, .. } in &fixed {
                for k in 0..3 {
                    origin[k] += p[k];
                }
            }
            for value in &mut origin {
                *value /= fixed.len() as f32;
            }
            let anchors: Vec<_> = fixed
                .into_iter()
                .map(|p| Position::new(p.vertex, std::array::from_fn(|k| p.point[k] - origin[k])))
                .collect();
            let System {
                diagonal,
                adjacent,
                rhs,
            } = self.assemble(&movable, &anchors, budget.remaining(), Some(origin))?;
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
        }
    }
}

fn inner(a: &[Point64], b: &[Point64]) -> f64 {
    // Fixed summation order makes results independent of the Rayon worker count.
    a.iter()
        .zip(b)
        .flat_map(|(a, b)| (0..3).map(move |k| a[k] * b[k]))
        .sum()
}

pub fn multiply(
    diagonal: &[f64],
    adjacent: &Neighbors,
    values: &[Point64],
    result: &mut [Point64],
) {
    let row = |i: usize, output: &mut Point64| {
        let mut sum = [0.0; 3];
        for &Coupling { other: j, weight } in &adjacent[i] {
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

pub fn solve(
    diagonal: &[f64],
    adjacent: &Neighbors,
    rhs: &[Point64],
    tolerance: f64,
    seconds: Option<f64>,
) -> Result<Vec<Point64>, Error> {
    solve_checked(diagonal, adjacent, rhs, tolerance, seconds, &|| Ok(()))
}

pub fn solve_checked(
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
            return Err(Error::Solve {
                message: "Nonfinite values",
                reasons: 0,
            });
        }
        if energy <= threshold {
            return Ok(displacement);
        }
        multiply(diagonal, adjacent, &direction, &mut product);
        let denominator = inner(&direction, &product);
        if denominator <= 0.0 {
            return Err(Error::Solve {
                message: "Solve did not converge",
                reasons: 0,
            });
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
        Err(Error::Solve {
            message: "Nonfinite values",
            reasons: 0,
        })
    } else if energy <= threshold {
        Ok(displacement)
    } else {
        Err(Error::Solve {
            message: "Iteration limit reached",
            reasons: 0,
        })
    }
}

/// Source-weighted rows keep the caller-supplied edge order (production: the owned CSR index in
/// source-edge order); only newly reached rows cross Python.
pub struct Diffusion {
    positions: Arc<Vec<f32>>,
    topology: Arc<Topology>,
    tolerance: f64,
    rows: HashMap<usize, SourceRow>,
}

/// A registered source vertex's row: the diagonal and its weighted source-vertex neighbors.
struct SourceRow {
    diagonal: f64,
    neighbors: Vec<Coupling>,
}

/// One assembled equation: its diagonal, couplings to other movable rows and right-hand side.
struct SystemRow {
    diagonal: f64,
    adjacent: Vec<Coupling>,
    rhs: Point64,
}

/// An assembled diffusion system, one entry per movable row in each field.
pub struct System {
    pub diagonal: Vec<f64>,
    pub adjacent: Neighbors,
    pub rhs: Vec<Point64>,
}

pub fn reflected_solve(
    system: System,
    layout: &[Placement],
    groups: usize,
    tolerance: f64,
    seconds: Option<f64>,
) -> Result<Vec<Point64>, Error> {
    let budget = Budget::start(seconds);
    let System {
        diagonal,
        adjacent,
        rhs,
    } = system;
    let mut result: Vec<Point64> = layout.iter().map(|row| row.offset).collect();
    for axis in 0..3 {
        budget.check()?;
        let mut active = vec![None; groups];
        let mut count = 0;
        for &Placement { group, signs, .. } in layout {
            if signs[axis] != 0. && active[group].is_none() {
                active[group] = Some(count);
                count += 1;
            }
        }
        let mut d = vec![0.; count];
        let mut b = vec![[0.; 3]; count];
        let mut edges = vec![std::collections::BTreeMap::<usize, f64>::new(); count];
        for (
            i,
            &Placement {
                group,
                signs,
                offset,
            },
        ) in layout.iter().enumerate()
        {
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
            for &Coupling { other: j, weight } in &adjacent[i] {
                let other = layout[j];
                value += weight * other.offset[axis];
                if other.signs[axis] != 0. {
                    let column = active[other.group].unwrap();
                    let coefficient = weight * sign * other.signs[axis];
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
            return Err(Error::Solve {
                message: "Invalid reflected diffusion diagonal",
                reasons: 0,
            });
        }
        let a = edges
            .into_iter()
            .map(|row| {
                row.into_iter()
                    .map(|(other, weight)| Coupling { other, weight })
                    .collect()
            })
            .collect();
        let solved = solve(&d, &a, &b, tolerance, budget.remaining())?;
        for (i, &Placement { group, signs, .. }) in layout.iter().enumerate() {
            if signs[axis] != 0. {
                result[i][axis] += signs[axis] * solved[active[group].unwrap()][0];
            }
        }
    }
    Ok(result)
}

impl Diffusion {
    /// Preserve caller neighbor order, which fixes floating-point accumulation order.
    pub fn add_neighbor_rows<'a, T>(
        &mut self,
        vertices: Vec<usize>,
        neighbors: &'a [T],
    ) -> Result<(), Fault>
    where
        &'a T: IntoIterator<Item = &'a usize>,
    {
        let edges = neighbor_edges(&self.topology, &vertices, neighbors)?;
        self.add_rows(vertices, edges)
    }

    pub fn belongs_to(&self, mesh: &MeshInput) -> bool {
        Arc::ptr_eq(&self.positions, &mesh.positions) && Arc::ptr_eq(&self.topology, &mesh.topology)
    }
    pub fn assemble(
        &self,
        movable: &[usize],
        fixed: &[Position],
        seconds: Option<f64>,
        origin: Option<[f32; 3]>,
    ) -> Result<System, Fault> {
        let budget = Budget::start(seconds);
        let indices: HashMap<_, _> = movable.iter().enumerate().map(|(i, &v)| (v, i)).collect();
        let fixed_map: HashMap<_, _> = fixed.iter().copied().collect();
        if indices.len() != movable.len()
            || fixed_map.len() != fixed.len()
            || movable
                .iter()
                .any(|v| !self.rows.contains_key(v) || fixed_map.contains_key(v))
            || fixed.iter().any(|p| !p.fits(self.positions.len() / 3))
            || !valid_seconds(seconds)
        {
            return Err(Fault::invalid("Invalid captured diffusion inputs"));
        }
        let row = |v: &usize| -> Result<SystemRow, Fault> {
            if budget.expired() {
                return Err(Fault::new(
                    FaultKind::Timeout,
                    "Diffusion calculation limit reached",
                ));
            }
            let SourceRow {
                diagonal,
                neighbors: source,
            } = &self.rows[v];
            let mut adjacent = Vec::with_capacity(source.len());
            let mut rhs = [0.0_f32; 3];
            for &Coupling { other, weight } in source {
                let weight = if origin.is_some() { 1. } else { weight };
                if let Some(&index) = indices.get(&other) {
                    adjacent.push(Coupling::new(index, weight));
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
            Ok(SystemRow {
                diagonal: if origin.is_some() {
                    source.len() as f64
                } else {
                    *diagonal
                },
                adjacent,
                rhs: rhs.map(f64::from),
            })
        };
        let rows: Vec<_> = if movable.len() >= PARALLEL_ROWS {
            movable.par_iter().map(row).collect::<Result<_, Fault>>()?
        } else {
            movable.iter().map(row).collect::<Result<_, Fault>>()?
        };
        let mut diagonal = Vec::with_capacity(rows.len());
        let mut adjacent = Vec::with_capacity(rows.len());
        let mut rhs = Vec::with_capacity(rows.len());
        for row in rows {
            diagonal.push(row.diagonal);
            adjacent.push(row.adjacent);
            rhs.push(row.rhs);
        }
        Ok(System {
            diagonal,
            adjacent,
            rhs,
        })
    }
}

impl Diffusion {
    /// Register preselected edges without changing their accumulation order.
    pub fn add_rows(&mut self, rows: Vec<usize>, edges: Vec<Vec<usize>>) -> Result<(), Fault> {
        if rows.len() != edges.len()
            || rows.iter().collect::<HashSet<_>>().len() != rows.len()
            || rows
                .iter()
                .any(|v| *v >= self.positions.len() / 3 || self.rows.contains_key(v))
        {
            return Err(Fault::invalid("Invalid diffusion registration"));
        }
        let mut additions = Vec::with_capacity(rows.len());
        for (vertex, edges) in rows.into_iter().zip(edges) {
            if edges.iter().collect::<HashSet<_>>().len() != edges.len() {
                return Err(Fault::invalid("Duplicate diffusion edge"));
            }
            let mut neighbors = Vec::with_capacity(edges.len());
            let mut total = 0.0;
            for edge in edges {
                if edge >= self.topology.edges.len() / 2 {
                    return Err(Fault::invalid("Diffusion edge outside mesh"));
                }
                let [a, b] = self.topology.ends(edge);
                let other = if a == vertex {
                    b
                } else if b == vertex {
                    a
                } else {
                    return Err(Fault::invalid("Diffusion edge does not touch vertex"));
                };
                let delta = std::array::from_fn(|k| {
                    self.positions[vertex * 3 + k] - self.positions[other * 3 + k]
                });
                let length = f64::from(crate::vector::dot(delta, delta).sqrt());
                if !length.is_finite() {
                    return Err(Fault::invalid("Nonfinite diffusion edge"));
                }
                let weight = 1.0 / length.max(self.tolerance);
                total += weight;
                neighbors.push(Coupling::new(other, weight));
            }
            if total <= 0.0 || !total.is_finite() {
                return Err(Fault::invalid("Invalid diffusion diagonal"));
            }
            additions.push((
                vertex,
                SourceRow {
                    diagonal: total,
                    neighbors,
                },
            ));
        }
        self.rows.extend(additions);
        Ok(())
    }
}
