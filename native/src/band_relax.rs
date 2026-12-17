// SPDX-License-Identifier: CC0-1.0
//! Retained spatial band relaxation: ordered uniform diffusion, nearest projection and backtracking.
use crate::region_context::{Problem, RegionContext, report};
use crate::source_reflection::SourceReflection;
use crate::{
    Point,
    budget::Budget,
    errors::{Error, SolveError},
    vector::{cross, mathutils_dot, mathutils_length, sub},
    work_queue::Expanded,
};
use pyo3::prelude::*;
use std::collections::BTreeSet;
use std::collections::{HashMap, HashSet};

/// A band relaxation step and the reason of the face that refused it.
pub(crate) type Step = (f64, Option<String>);
/// A relaxed band with its surroundings: the band relaxation, the surrounding vertices
/// that moved, a projection failure of the surroundings, and any other refusal of them.
pub(crate) type Completed = (
    BandRelaxed,
    Vec<(usize, Point)>,
    Option<crate::orbits::Failure>,
    Option<Py<PyAny>>,
);

pub(crate) struct Input {
    pub layout: Expanded,
    pub neighbors: Vec<Vec<usize>>,
    pub fixed: Vec<usize>,
    pub moving: Vec<usize>,
    pub scale: f64,
    pub maps: crate::area_fit::Correspondence,
}
#[pyclass(frozen)]
pub(crate) struct BandRelaxed {
    pub(crate) layout: Expanded,
    moving: Vec<usize>,
    pub(crate) sources: Vec<usize>,
    #[pyo3(get)]
    pub(crate) faces: Vec<usize>,
    #[pyo3(get)]
    pub(crate) rim: Vec<usize>,
    #[pyo3(get)]
    missed: usize,
    #[pyo3(get)]
    fraction: f64,
    #[pyo3(get)]
    shape_fraction: f64,
    #[pyo3(get)]
    started: bool,
    #[pyo3(get)]
    steps: Vec<Step>,
}
#[pymethods]
impl BandRelaxed {
    pub(crate) fn positions(&self) -> Vec<(usize, Point)> {
        self.moving
            .iter()
            .map(|&v| {
                (
                    if self.sources.is_empty() {
                        v
                    } else {
                        self.sources[v]
                    },
                    self.layout.input.1[v],
                )
            })
            .collect()
    }
}

#[expect(
    clippy::too_many_arguments,
    reason = "retained mesh, operation settings and execution budget"
)]
pub(crate) fn source(
    ctx: &RegionContext,
    py: Python<'_>,
    bands: Vec<(Vec<Vec<usize>>, Vec<usize>)>,
    maps: &Bound<'_, PyAny>,
    initial: Vec<(usize, Point)>,
    goal: &str,
    debug: bool,
    seconds: Option<f64>,
) -> PyResult<BandRelaxed> {
    if !crate::budget::valid_seconds(seconds)
        || bands.is_empty()
        || bands.iter().any(|(r, f)| {
            r.is_empty()
                || r.iter()
                    .flatten()
                    .any(|&v| v >= ctx.flags.hidden_vertices.len())
                || f.is_empty()
                || f.iter().any(|&f| f >= ctx.flags.hidden_faces.len())
        })
    {
        return Err(Error::Invalid("Invalid source band relaxation rows").into());
    }
    let budget = Budget::start(seconds);
    py.detach(|| ctx.prepare(&budget))?;
    let maps = crate::source_constraints::read_maps(
        py,
        maps,
        &ctx.mesh.topology,
        ctx.flags.hidden_vertices.len(),
        &budget,
    )?;
    if !maps.is_empty() {
        let regions = bands
            .iter()
            .map(|(r, f)| (r[0].clone(), f.clone()))
            .collect();
        let _ = report(
            py,
            py.detach(|| crate::region_context::images::resolve(ctx, regions, &maps, &budget)),
        )?;
    } else if bands.len() != 1 {
        return Err(Error::Solve("Select one patch at a time. Additional selected patches must be matching copies under mesh symmetry.", crate::errors::reason::SEPARATE_PATCHES).into());
    }
    let (rings, mut faces) = bands.into_iter().next().unwrap();
    // A refusal with the source vertex whose reflection failed, if any.
    struct Refusal(Problem, Option<usize>);
    impl From<Error> for Refusal {
        fn from(error: Error) -> Self {
            Self(error.into(), None)
        }
    }
    // Concurrent searches may be waiting for Python: hold it only to build errors.
    let prepared = py.detach(|| -> Result<_, Refusal> {
        faces.sort_unstable();
        faces.dedup();
        let current = ctx.with_mesh(&ctx.mesh.updated(&initial)?)?;
        let repair = current.eligibility(&budget)?;
        let vertices: BTreeSet<_> = faces
            .iter()
            .flat_map(|&f| current.corners(f).iter().map(|&v| v as usize))
            .collect();
        let rim: BTreeSet<_> = rings.iter().flatten().copied().collect();
        if !rim.is_subset(&vertices) {
            return Err(Error::Invalid("Band rims leave their source faces").into());
        }
        let fixed = rim.clone();
        current
            .require_visible(vertices.iter().copied(), &budget)
            .map_err(|problem| Refusal(problem, None))?;
        let correspond = if maps.is_empty() {
            Vec::new()
        } else {
            let mut reflection = SourceReflection::new(
                maps,
                repair.hidden.clone(),
                repair.open_rim.clone(),
                crate::reflection::MIRROR_DISTANCE,
                current.flags.hidden_vertices.len(),
            )?;
            let prepared = (|| {
                for &v in &vertices {
                    if reflection
                        .orbit(v, &budget)?
                        .iter()
                        .any(|&(other, _)| repair.geometry_hidden(other))
                    {
                        return Err(Error::Solve(crate::region_context::HIDDEN_CONTACT, 0));
                    }
                }
                crate::circle_coordinates::invariants(
                    &current,
                    &fixed.iter().copied().collect::<Vec<_>>(),
                    &faces,
                    &mut reflection,
                    &budget,
                )
            })();
            prepared.map_err(|error| Refusal(error.into(), reflection.failed))?
        };
        let rows: Vec<_> = vertices.iter().copied().collect();
        let indices: HashMap<_, _> = rows.iter().enumerate().map(|(i, &v)| (v, i)).collect();
        let moving: Vec<_> = rows
            .iter()
            .enumerate()
            .filter_map(|(i, &v)| {
                (!fixed.contains(&v) && !repair.hidden[v] && !repair.open_rim[v]).then_some(i)
            })
            .collect();
        let moving_set: HashSet<_> = moving.iter().copied().collect();
        let neighbors = rows
            .iter()
            .enumerate()
            .map(|(i, &v)| {
                if !moving_set.contains(&i) {
                    return Ok(Vec::new());
                }
                current
                    .mesh
                    .topology
                    .vertex_edges()
                    .at(v)
                    .iter()
                    .map(|&e| {
                        let [a, b] = current.ends(e as usize);
                        let other = if a == v { b } else { a };
                        indices
                            .get(&other)
                            .copied()
                            .ok_or(Error::Invalid("Band interior has an exterior neighbor"))
                    })
                    .collect::<Result<Vec<_>, Error>>()
            })
            .collect::<Result<Vec<_>, Error>>()?;
        let edges: BTreeSet<_> = faces
            .iter()
            .flat_map(|&f| current.face_edges(f).iter().map(|&e| e as usize))
            .collect();
        let scale = edges
            .iter()
            .map(|&e| {
                let [a, b] = current.ends(e);
                let delta = sub(current.point(a), current.point(b));
                f64::from((delta[0] * delta[0] + delta[1] * delta[1] + delta[2] * delta[2]).sqrt())
            })
            .sum::<f64>()
            / edges.len() as f64;
        let points = rows.iter().map(|&v| current.point(v)).collect();
        let polygons = faces
            .iter()
            .map(|&f| {
                current
                    .corners(f)
                    .iter()
                    .map(|&v| indices[&(v as usize)])
                    .collect()
            })
            .collect();
        let maps = correspond
            .into_iter()
            .map(|(m, mapping)| {
                (
                    m,
                    mapping
                        .into_iter()
                        .map(|(a, b)| (indices[&a], indices[&b]))
                        .collect(),
                )
            })
            .collect();
        let input = Input {
            layout: Expanded::mapped(0, points, polygons),
            neighbors,
            fixed: fixed.iter().map(|v| indices[v]).collect(),
            moving,
            scale,
            maps,
        };
        Ok((current, rim, rows, indices, input))
    });
    let (current, rim, rows, indices, input) = prepared.map_err(|Refusal(problem, failed)| {
        let error = problem.exception(py);
        if let Some(v) = failed {
            match crate::errors::failure(py, &error) {
                Ok(mut details) => details.source_reflection_vertex = Some(v),
                Err(lookup) => return lookup,
            }
        }
        error
    })?;
    let mut result = run(input, py, debug, &budget)?;
    if goal != "ORIGINAL" {
        let local = rings
            .iter()
            .map(|r| r.iter().map(|i| indices[i]).collect())
            .collect::<Vec<_>>();
        (result.layout, result.shape_fraction) = py.detach(|| {
            crate::band_goal::shape(
                &result.layout,
                &local,
                &current,
                &rows,
                &faces,
                goal,
                &budget,
            )
        })?;
    }
    result.sources = rows;
    result.faces = faces;
    result.rim = rim.into_iter().collect();
    Ok(result)
}

fn run(input: Input, py: Python<'_>, debug: bool, budget: &Budget) -> PyResult<BandRelaxed> {
    let Input {
        layout,
        neighbors,
        fixed,
        moving,
        scale,
        maps,
    } = input;
    let (count, points, faces) = layout.input.as_ref();
    // Concurrent searches may be waiting for Python: hold it only to build errors.
    {
        let masks: Vec<_> = maps.iter().map(|(mask, _)| *mask).collect();
        let relaxed = py.detach(|| -> PyResult<_> {
            if fixed.is_empty()
                || neighbors.len() != points.len()
                || !scale.is_finite()
                || fixed.iter().chain(&moving).any(|&v| v >= points.len())
                || neighbors.iter().flatten().any(|&v| v >= points.len())
            {
                return Err(Error::Invalid("Invalid retained band relaxation input").into());
            }
            budget.check()?;
            Ok(crate::physical_relax::run(
                &layout,
                &masks,
                crate::reflection::MIRROR_DISTANCE,
                &fixed,
                budget,
            )?)
        })?;
        if let Ok(relaxed) = relaxed {
            return Ok(BandRelaxed {
                layout: relaxed,
                moving,
                sources: Vec::new(),
                faces: Vec::new(),
                rim: Vec::new(),
                missed: 0,
                fraction: 1.,
                shape_fraction: 1.,
                started: true,
                steps: if debug { vec![(1., None)] } else { Vec::new() },
            });
        }
        // Smoothing needs a valid starting surface. A generated band can start with
        // straight-corner quads, which the equilibrium solve below moves into shape.
    }
    let (tree, targets, reach, normals, areas, indices, order) = py.detach(|| -> PyResult<_> {
        let base = crate::splice::from_patch(points.clone(), faces.clone())?;
        let origin = crate::vector::mean(fixed.iter().map(|&v| points[v]));
        let tolerance = (scale * 1e-6).max(1e-12);
        let mut targets: HashMap<_, _> = fixed.iter().map(|&v| (v, points[v])).collect();
        if !moving.is_empty() {
            let mut diffusion = crate::diffusion::Diffusion::new(&base, tolerance)?;
            diffusion.add_neighbor_rows(moving.clone(), &neighbors)?;
            let anchors = fixed
                .iter()
                .map(|&v| (v, sub(points[v], origin)))
                .collect::<Vec<_>>();
            let (diagonal, adjacent, rhs) =
                diffusion.assemble(&moving, &anchors, budget.remaining(), Some(origin))?;
            let solved = crate::diffusion::solve_checked(
                &diagonal,
                &adjacent,
                &rhs,
                tolerance,
                budget.remaining(),
                &|| budget.check(),
            )?;
            targets.extend(
                moving
                    .iter()
                    .zip(solved)
                    .map(|(&v, p)| (v, std::array::from_fn(|a| origin[a] + p[a] as f32))),
            );
        }
        let reach = targets
            .iter()
            .map(|(&v, &p)| mathutils_length(sub(p, points[v])))
            .fold(0., f64::max)
            + scale * 0.05;
        let tree = crate::surface_projector::TriangleDistance::from_mesh(
            &base,
            (0..faces.len()).collect(),
            budget,
        )?;
        let normals: Vec<_> = faces
            .iter()
            .map(|f| {
                crate::validation::polygon_normal(&f.iter().map(|&v| points[v]).collect::<Vec<_>>())
            })
            .collect();
        let areas: Vec<_> = faces
            .iter()
            .map(|f| {
                crate::validation::mathutils_area(&f.iter().map(|&v| points[v]).collect::<Vec<_>>())
            })
            .collect();
        let indices: HashMap<_, _> = moving.iter().enumerate().map(|(i, &v)| (v, i)).collect();
        if maps.iter().any(|(_, m)| {
            moving
                .iter()
                .any(|v| !m.contains_key(v) || !indices.contains_key(&m[v]))
        }) {
            return Err(Error::Solve(
                "Surface projection would mix fixed and movable mirrored vertices.",
                0,
            )
            .into());
        }
        let order: HashMap<_, _> = points
            .iter()
            .enumerate()
            .map(|(v, &p)| (v, (p, v as i64)))
            .collect();
        Ok((tree, targets, reach, normals, areas, indices, order))
    })?;
    let started = reach > 0.;
    let symmetry = !maps.is_empty();
    let mut steps = Vec::new();
    let planned = py.detach(|| {
        let mut scratch = crate::validation::PolygonCheck::default();
        for backtrack in 0..16 {
            budget.check()?;
            let fraction = 0.5f64.powi(backtrack);
            let blend = fraction as f32;
            let mut missed = 0;
            let mut proposed = Vec::new();
            for &v in &moving {
                let mut p =
                    std::array::from_fn(|a| points[v][a] + (targets[&v][a] - points[v][a]) * blend);
                let (hit, _, distance) = tree.nearest(p, budget)?;
                if reach == 0. || distance > reach {
                    missed += 1;
                } else {
                    p = std::array::from_fn(|a| p[a] + (hit[a] - p[a]));
                }
                proposed.push(p);
            }
            let proposed =
                crate::area_fit::correspond(&moving, &indices, &proposed, &maps, &order, budget)?;
            let mut trial = points.clone();
            for (&v, &p) in moving.iter().zip(&proposed) {
                trial[v] = p;
            }
            let mut failed = false;
            for ((face, &normal), &area) in faces.iter().zip(&normals).zip(&areas) {
                let polygon: Vec<_> = face.iter().map(|&v| trial[v]).collect();
                if !crate::validation::canonical_polygon(
                    &polygon,
                    normal,
                    area,
                    &mut scratch,
                    &|| budget.check(),
                )? {
                    if debug {
                        let reason =
                            crate::validation::face_damage(&polygon, normal, area, &|| {
                                budget.check()
                            })?
                            .ok_or(crate::errors::Error::Invalid(
                                "Native band validation disagreed with its diagnostic predicate",
                            ))?;
                        steps.push((fraction, Some(reason)));
                    }
                    failed = true;
                    break;
                }
            }
            if failed {
                continue;
            }
            for face in faces {
                let polygon: Vec<_> = face.iter().map(|&v| trial[v]).collect();
                let normal = crate::validation::polygon_normal(&polygon);
                if crate::tessellation::polygon_checked(&polygon, &|| budget.check())?
                    .iter()
                    .any(|&[a, b, c]| {
                        mathutils_dot(
                            cross(sub(polygon[b], polygon[a]), sub(polygon[c], polygon[a])),
                            normal,
                        ) <= 0.
                    })
                {
                    if debug {
                        steps.push((fraction, None));
                    }
                    failed = true;
                    break;
                }
            }
            if failed {
                continue;
            }
            return Ok(Some((trial, missed, fraction)));
        }
        Ok::<_, Error>(None)
    });
    let (positions, missed, fraction) = match planned {
        Ok(Some(result)) => result,
        result => {
            let error = match result {
                Err(error) => PyErr::from(error),
                _ => SolveError::new_err(if symmetry {
                    "Relax Patch found no valid step in 16 smaller trials with both band borders fixed, down to a trial that barely moves. A band face is already invalid or the symmetry projection moves it."
                } else {
                    "Relax Patch found no valid step in 16 smaller trials with both band borders fixed, down to a trial that barely moves. A band face is already invalid."
                }),
            };
            crate::errors::failure(py, &error)?.band_steps(py, steps)?;
            crate::errors::failure(py, &error)?.projection_started = started;
            return Err(error);
        }
    };
    Ok(BandRelaxed {
        layout: Expanded::mapped(*count, positions, faces.clone()),
        moving,
        sources: Vec::new(),
        faces: Vec::new(),
        rim: Vec::new(),
        missed,
        fraction,
        shape_fraction: 1.,
        started,
        steps,
    })
}
