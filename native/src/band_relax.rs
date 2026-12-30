// SPDX-License-Identifier: CC0-1.0
//! Retained spatial band relaxation: ordered uniform diffusion, nearest projection and backtracking.
use crate::Position;
use crate::orbits::Member;
use crate::region_context::{Problem, RegionContext};
use crate::source_reflection::SourceReflection;
use crate::{
    Point,
    budget::Budget,
    errors::{Error, Fault},
    vector::{mathutils_length, sub},
    work_queue::Expanded,
};
use pyo3::prelude::*;
use std::collections::BTreeSet;
use std::collections::{HashMap, HashSet};

use crate::errors::BandStep;
/// A relaxed band with its surroundings.
pub(crate) type Completed = crate::region_relax::Completed<BandRelaxed>;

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
    started: bool,
    steps: Vec<BandStep>,
}
#[pymethods]
impl BandRelaxed {
    #[getter]
    fn steps(&self) -> Vec<crate::py_errors::PyBandStep> {
        self.steps.iter().cloned().map(Into::into).collect()
    }
    #[pyo3(name = "positions")]
    fn py_positions(&self) -> Vec<crate::py_base::PyPosition> {
        crate::py_base::to_python(&self.positions())
    }
}

impl BandRelaxed {
    pub(crate) fn positions(&self) -> Vec<Position> {
        self.moving
            .iter()
            .map(|&v| {
                Position::new(
                    if self.sources.is_empty() {
                        v
                    } else {
                        self.sources[v]
                    },
                    self.layout.input.points[v],
                )
            })
            .collect()
    }
}

pub(crate) fn source(
    ctx: &RegionContext,
    bands: Vec<crate::region_context::route::Band>,
    maps: crate::source_constraints::MapsInput,
    initial: Vec<Position>,
    debug: bool,
    seconds: Option<f64>,
) -> Result<BandRelaxed, Fault> {
    if !crate::budget::valid_seconds(seconds)
        || bands.is_empty()
        || bands
            .iter()
            .any(|crate::region_context::route::Band { rims: r, faces: f }| {
                r.is_empty()
                    || r.iter()
                        .flatten()
                        .any(|&v| v >= ctx.flags.hidden.vertices.len())
                    || f.is_empty()
                    || f.iter().any(|&f| f >= ctx.flags.hidden.faces.len())
            })
    {
        return Err(Error::Invalid("Invalid source band relaxation rows").into());
    }
    let budget = Budget::start(seconds);
    ctx.prepare(&budget)?;
    let maps = maps.validated(&ctx.mesh.topology, ctx.flags.hidden.vertices.len(), &budget)?;
    if !maps.is_empty() {
        let regions = bands
            .iter()
            .map(|band| crate::region_context::route::Region {
                ring: band.rims[0].clone(),
                faces: band.faces.clone(),
            })
            .collect();
        crate::region_context::images::resolve(ctx, regions, &maps, &budget)?;
    } else if bands.len() != 1 {
        let patches: Vec<BTreeSet<_>> = bands
            .iter()
            .map(|band| band.faces.iter().copied().collect())
            .collect();
        return Err(Problem::separate_patches(
            "Select one patch at a time. Additional selected patches must be matching copies under mesh symmetry.",
            ctx.smaller_patches(&patches),
        )
        .into());
    }
    let crate::region_context::route::Band {
        rims: rings,
        mut faces,
    } = bands.into_iter().next().unwrap();
    /// A refusal with the source vertex whose reflection failed, if any.
    struct Refusal {
        problem: Problem,
        failed: Option<usize>,
    }
    impl From<Error> for Refusal {
        fn from(error: Error) -> Self {
            Self {
                problem: error.into(),
                failed: None,
            }
        }
    }
    /// The band's source context and its relaxation input, with the rows they index.
    struct Prepared {
        rim: BTreeSet<usize>,
        rows: Vec<usize>,
        input: Input,
    }
    let prepared = (|| -> Result<_, Refusal> {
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
            .map_err(|problem| Refusal {
                problem,
                failed: None,
            })?;
        let correspond = if maps.is_empty() {
            Vec::new()
        } else {
            let mut reflection = SourceReflection::new(
                maps,
                repair.hidden.clone(),
                repair.open_rim.clone(),
                crate::reflection::MIRROR_DISTANCE,
                current.flags.hidden.vertices.len(),
            )?;
            let prepared = (|| {
                for &v in &vertices {
                    if reflection
                        .orbit(v, &budget)?
                        .iter()
                        .any(|&Member { row: other, .. }| repair.geometry_hidden(other))
                    {
                        return Err(Error::Solve {
                            message: crate::region_context::HIDDEN_CONTACT,
                            reasons: 0,
                        });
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
            prepared.map_err(|error| Refusal {
                problem: error.into(),
                failed: reflection.failed,
            })?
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
            .map(|map| crate::area_fit::MirrorMap {
                mask: map.mask,
                partners: map
                    .partners
                    .into_iter()
                    .map(|(a, b)| (indices[&a], indices[&b]))
                    .collect(),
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
        Ok(Prepared { rim, rows, input })
    })();
    let Prepared { rim, rows, input } = prepared.map_err(|Refusal { problem, failed }| {
        let mut error = Fault::from(problem);
        if let Some(v) = failed {
            error.details().source_reflection_vertex = Some(v);
        }
        error
    })?;
    let mut result = run(input, debug, &budget)?;
    result.sources = rows;
    result.faces = faces;
    result.rim = rim.into_iter().collect();
    Ok(result)
}

fn run(input: Input, debug: bool, budget: &Budget) -> Result<BandRelaxed, Fault> {
    let Input {
        layout,
        neighbors,
        fixed,
        moving,
        scale,
        maps,
    } = input;
    let crate::adaptive::Input {
        boundary: count,
        points,
        faces,
    } = layout.input.as_ref();
    {
        let masks: Vec<_> = maps.iter().map(|map| map.mask).collect();
        let relaxed = (|| -> Result<_, Fault> {
            if fixed.is_empty()
                || neighbors.len() != points.len()
                || !scale.is_finite()
                || fixed.iter().chain(&moving).any(|&v| v >= points.len())
                || neighbors.iter().flatten().any(|&v| v >= points.len())
            {
                return Err(Error::Invalid("Invalid retained band relaxation input").into());
            }
            budget.check()?;
            let partners: Vec<Vec<_>> = maps
                .iter()
                .map(|map| (0..points.len()).map(|v| map.partners[&v]).collect())
                .collect();
            Ok(crate::physical_relax::polish_mapped(
                &layout, &masks, &partners, None, &fixed, budget, None,
            )?)
        })()?;
        if let Ok(relaxed) = relaxed {
            return Ok(BandRelaxed {
                layout: relaxed,
                moving,
                sources: Vec::new(),
                faces: Vec::new(),
                rim: Vec::new(),
                missed: 0,
                fraction: 1.,
                started: true,
                steps: if debug {
                    vec![BandStep {
                        fraction: 1.,
                        refusal: None,
                    }]
                } else {
                    Vec::new()
                },
            });
        }
        // Smoothing needs a valid starting surface. A generated band can start with
        // straight-corner quads, which the equilibrium solve below moves into shape.
    }
    /// What every backtracking step projects and checks against.
    struct Guides {
        tree: crate::surface_projector::TriangleDistance,
        targets: HashMap<usize, Point>,
        reach: f64,
        normals: Vec<Point>,
        areas: Vec<f64>,
        indices: HashMap<usize, usize>,
        order: crate::area_fit::RepresentativeOrder,
    }
    /// A valid backtracking step: its positions, missed projections and step fraction.
    struct Planned {
        positions: Vec<Point>,
        missed: usize,
        fraction: f64,
    }
    let Guides {
        tree,
        targets,
        reach,
        normals,
        areas,
        indices,
        order,
    } = (|| -> Result<_, Fault> {
        let base = crate::splice::from_patch(points.clone(), faces.clone())?;
        let origin = crate::vector::mean(fixed.iter().map(|&v| points[v]));
        let tolerance = (scale * 1e-6).max(1e-12);
        let mut targets: HashMap<_, _> = fixed.iter().map(|&v| (v, points[v])).collect();
        if !moving.is_empty() {
            let mut diffusion = crate::diffusion::Diffusion::new(&base, tolerance)?;
            diffusion.add_neighbor_rows(moving.clone(), &neighbors)?;
            let anchors = fixed
                .iter()
                .map(|&v| Position::new(v, sub(points[v], origin)))
                .collect::<Vec<_>>();
            let crate::diffusion::System {
                diagonal,
                adjacent,
                rhs,
            } = diffusion.assemble(&moving, &anchors, budget.remaining(), Some(origin))?;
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
        if maps.iter().any(|map| {
            let m = &map.partners;
            moving
                .iter()
                .any(|v| !m.contains_key(v) || !indices.contains_key(&m[v]))
        }) {
            return Err(Error::Solve {
                message: "Surface projection would mix fixed and movable mirrored vertices.",
                reasons: 0,
            }
            .into());
        }
        let order = crate::area_fit::order_by_index(
            points
                .iter()
                .copied()
                .enumerate()
                .map(|(v, p)| Position::new(v, p)),
        );
        Ok(Guides {
            tree,
            targets,
            reach,
            normals,
            areas,
            indices,
            order,
        })
    })()?;
    let started = reach > 0.;
    let symmetry = !maps.is_empty();
    let mut steps = Vec::new();
    let planned = (|| {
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
                let crate::surface_projector::Nearest {
                    point: hit,
                    distance,
                    ..
                } = tree.nearest(p, budget)?;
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
                        steps.push(crate::errors::BandStep {
                            fraction,
                            refusal: Some(reason),
                        });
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
                if !crate::face_checks::forward(&polygon, normal) {
                    if debug {
                        steps.push(crate::errors::BandStep {
                            fraction,
                            refusal: None,
                        });
                    }
                    failed = true;
                    break;
                }
            }
            if failed {
                continue;
            }
            return Ok(Some(Planned {
                positions: trial,
                missed,
                fraction,
            }));
        }
        Ok::<_, Error>(None)
    })();
    let Planned {
        positions,
        missed,
        fraction,
    } = match planned {
        Ok(Some(result)) => result,
        result => {
            let mut error = match result {
                Err(error) => Fault::from(error),
                _ => Fault::solve(if symmetry {
                    "Relax Patch found no valid step in 16 smaller trials with both band borders fixed, down to a trial that barely moves. A band face is already invalid or the symmetry projection moves it."
                } else {
                    "Relax Patch found no valid step in 16 smaller trials with both band borders fixed, down to a trial that barely moves. A band face is already invalid."
                }),
            };
            let details = error.details();
            details.band_steps = Some(steps);
            details.projection_started = started;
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
        started,
        steps,
    })
}
