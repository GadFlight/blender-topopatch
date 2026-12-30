// SPDX-License-Identifier: CC0-1.0
//! Coordinate Circle keeps interior distribution, projection, area fitting and repair together.
use crate::Position;
use crate::orbits::Member;
use crate::{
    Point,
    budget::Budget,
    circle_patch::CirclePatch,
    diffusion::Diffusion,
    errors::{Error, Fault},
    goal_surface::PatchGround,
    region::plan::RepairPlan,
    region_context::RegionContext,
    source_reflection::SourceReflection,
    vector::{cross, mathutils_length, sub},
};
use pyo3::prelude::*;
use std::collections::{BTreeSet, HashMap, HashSet};
use topopatch_mesh::crossings;

/// An invalid fixed face found before a transition repair: whether it is inside the patch,
/// the face as its check reads it, and its source corners.
pub(crate) struct PinnedFailure {
    pub(crate) inside: bool,
    pub(crate) face: crate::errors::CheckedFace,
    pub(crate) corners: Vec<usize>,
}

#[pyclass(frozen)]
pub(crate) struct CircleCoordinates {
    source: RegionContext,
    faces: std::sync::Arc<Vec<i32>>,
    prepared_mesh: std::sync::OnceLock<crate::mesh_input::MeshInput>,
    positions: Vec<Position>,
    moved: Option<MovedSurface>,
    #[pyo3(get)]
    layers: usize,
    #[pyo3(get)]
    worst: f64,
    #[pyo3(get)]
    missed: usize,
    #[pyo3(get)]
    outside: usize,
    #[pyo3(get)]
    started: bool,
    #[pyo3(get)]
    relaxation_notes: Vec<String>,
    #[pyo3(get)]
    relaxation_limited: bool,
    /// How far the circle's area is from the patch's, as a share of it.
    #[pyo3(get)]
    area_change: f64,
}
#[pymethods]
impl CircleCoordinates {
    fn positions(&self) -> Vec<crate::py_base::PyPosition> {
        crate::py_base::to_python(&self.positions)
    }
}
impl CircleCoordinates {
    /// The source phase with these coordinates and the patch's faces selected, as the
    /// fill after a Smooth preparation sees it (`region_circle.rs`).
    pub(crate) fn prepared_phase(
        &self,
        vertex_mode: bool,
        edge_mode: bool,
    ) -> Result<crate::region_context::Prepared, Error> {
        let context = self.source.with_mesh(self.preparation_mesh()?)?;
        let phase = context
            .prepared_owned(&[], &self.faces, vertex_mode, edge_mode)?
            .moved_from(&self.source);
        Ok(match &self.moved {
            Some(moved) => {
                let fine = crate::region_context::FineSurface::new(
                    &phase.mesh,
                    &moved.triangles,
                    &moved.added,
                );
                phase.with_fine(fine)
            }
            None => phase,
        })
    }

    fn preparation_mesh(&self) -> Result<&crate::mesh_input::MeshInput, Error> {
        if self.prepared_mesh.get().is_none() {
            let _ = self
                .prepared_mesh
                .set(self.source.mesh.updated(&self.positions)?);
        }
        Ok(self.prepared_mesh.get().expect("prepared coordinates"))
    }
}

fn measure_area(
    source: &RegionContext,
    faces: impl IntoIterator<Item = usize>,
    positions: &[Position],
    budget: &Budget,
) -> Result<f64, Error> {
    budget.check()?;
    let moved: HashMap<_, _> = positions.iter().copied().collect();
    let mut area = 0.;
    for face in faces {
        budget.check()?;
        area += f64::from(crate::mesh_input::displayed_area_by(
            source.corners(face),
            |row| {
                moved
                    .get(&row)
                    .copied()
                    .unwrap_or_else(|| source.point(row))
            },
        ));
    }
    Ok(area)
}

fn optional_refusal(error: &Fault) -> bool {
    error.is_refusal() || error.is_timeout()
}

pub(crate) fn invariants(
    ctx: &RegionContext,
    ring: &[usize],
    faces: &[usize],
    reflection: &mut SourceReflection,
    budget: &Budget,
) -> Result<crate::area_fit::Correspondence, Error> {
    let mut vertices: BTreeSet<_> = ring.iter().copied().collect();
    for &f in faces {
        vertices.extend(ctx.corners(f).iter().map(|&v| v as usize));
    }
    let images: HashMap<_, HashMap<_, _>> = vertices
        .iter()
        .map(|&v| {
            Ok((
                v,
                reflection
                    .orbit(v, budget)?
                    .into_iter()
                    .map(|Member { row: v, mask: m }| (m, v))
                    .collect(),
            ))
        })
        .collect::<Result<_, Error>>()?;
    let members: BTreeSet<_> = ring.iter().copied().collect();
    let keys: HashSet<BTreeSet<_>> = faces
        .iter()
        .map(|&f| ctx.corners(f).iter().map(|&v| v as usize).collect())
        .collect();
    let mut masks: Vec<_> = images[&ring[0]]
        .keys()
        .copied()
        .filter(|&m| m != 0)
        .collect();
    masks.sort_unstable();
    Ok(masks
        .into_iter()
        .filter(|mask| {
            ring.iter()
                .map(|v| images[v][mask])
                .collect::<BTreeSet<_>>()
                == members
                && keys
                    .iter()
                    .all(|key| keys.contains(&key.iter().map(|v| images[v][mask]).collect()))
        })
        .map(|mask| crate::area_fit::MirrorMap {
            mask,
            partners: vertices.iter().map(|&v| (v, images[&v][&mask])).collect(),
        })
        .collect())
}

pub(crate) fn constrain(
    ctx: &RegionContext,
    maps: crate::source_constraints::Maps,
    positions: &mut Vec<Position>,
    budget: &Budget,
) -> Result<(), Fault> {
    crate::circle_finish::source_projection(ctx, maps, positions, true, budget)?;
    /// A face that failed its check, and its source corner vertices.
    struct FailedFace {
        face: crate::errors::CheckedFace,
        corners: Vec<usize>,
    }
    let failed = (|| -> Result<_, Error> {
        let lookup: HashMap<_, _> = positions.iter().copied().collect();
        let faces: BTreeSet<_> = positions
            .iter()
            .flat_map(|p| {
                ctx.mesh
                    .vertex_face_rows(p.vertex)
                    .iter()
                    .map(|&f| f as usize)
            })
            .collect();
        let mut scratch = crate::validation::PolygonCheck::default();
        for f in faces {
            let source: Vec<_> = ctx
                .corners(f)
                .iter()
                .map(|&v| ctx.point(v as usize))
                .collect();
            let polygon: Vec<_> = ctx
                .corners(f)
                .iter()
                .map(|&v| {
                    lookup
                        .get(&(v as usize))
                        .copied()
                        .unwrap_or_else(|| ctx.point(v as usize))
                })
                .collect();
            let normal = crate::validation::polygon_normal(&source);
            let area = crate::validation::mathutils_area(&source);
            if !crate::validation::canonical_polygon(&polygon, normal, area, &mut scratch, &|| {
                budget.check()
            })? {
                return Ok(Some(FailedFace {
                    face: crate::errors::CheckedFace {
                        points: polygon,
                        normal,
                        area,
                    },
                    corners: ctx.source_face_corners(f),
                }));
            }
        }
        Ok(None)
    })()?;
    if let Some(FailedFace {
        face,
        corners: rows,
    }) = failed
    {
        let mut fault = Fault::solve("The complete symmetric deformation failed a face check");
        let details = fault.details();
        details.constraint_face(&face)?;
        details.vertices = Some(rows);
        return Err(fault);
    }
    Ok(())
}

/// A patch's surface moved onto its circle, finer than the patch's own faces.
struct MovedSurface {
    /// The triangles each patch face became. Corners number the mesh's vertices, then `added`.
    triangles: std::collections::BTreeMap<usize, Vec<[usize; 3]>>,
    added: Vec<Point>,
}

impl MovedSurface {
    /// Its area, with the patch's own vertices at `positions`.
    fn area(&self, ctx: &RegionContext, positions: &[Position]) -> f64 {
        let moved: HashMap<_, _> = positions.iter().copied().collect();
        let first = ctx.mesh.counts().vertices;
        let point = |row: usize| match row.checked_sub(first) {
            Some(added) => self.added[added],
            None => moved.get(&row).copied().unwrap_or_else(|| ctx.point(row)),
        };
        self.triangles
            .values()
            .flatten()
            .map(|&[a, b, c]| {
                let [a, b, c] = [point(a), point(b), point(c)];
                mathutils_length(cross(sub(b, a), sub(c, a))) / 2.
            })
            .sum()
    }
}

/// A moved surface and where it puts the patch's own vertices.
struct Movement {
    surface: MovedSurface,
    vertices: Vec<Point>,
}

/// The patch's surface moved with its border onto the circle `targets`, scaled to the area
/// `target`.
///
/// The border's movement spreads over a refined copy of the surface, so neither the circle's
/// size nor the surface depends on how the interior is cut up, and a border that is already a
/// circle moves nothing. A Flat or Dome fill leaves the surface: its interior spreads out in
/// the circle's plane first.
#[allow(clippy::too_many_arguments)]
fn moved_surface(
    ctx: &RegionContext,
    patch: &CirclePatch,
    planes: u8,
    guide: &crate::circle_goal::Goal,
    normal: Point,
    center: Point,
    target: f64,
    budget: &Budget,
    status: &mut Option<crate::errors::ProjectionMisses>,
) -> Result<Movement, Error> {
    let shape = PatchGround::new(ctx, [patch.ring.as_slice()], &patch.faces, budget)?;
    let ground = &shape.ground;
    let mesh = &ground.mesh;
    let follows = guide.surface.is_some();
    let base = |v: usize| {
        if follows {
            mesh.points[v].map(f64::from)
        } else {
            [0.; 3]
        }
    };
    let border = patch
        .ring
        .iter()
        .zip(&patch.targets)
        .map(|(v, p)| {
            let v = shape.local(*v);
            let from = base(v);
            (v, std::array::from_fn(|k| f64::from(p[k]) - from[k]))
        })
        .collect();
    let mut moves = ground.solve(&border, budget)?;
    mesh.share_joined(&mut moves);
    let mut placed: Vec<Point> = moves
        .iter()
        .enumerate()
        .map(|(v, by)| {
            let from = base(v);
            std::array::from_fn(|k| (from[k] + by[k]) as f32)
        })
        .collect();
    if let Some(dome) = &guide.dome {
        placed = dome.projected(&placed, 1., budget)?;
    }
    let area = crate::area::PolygonArea::from_rows(
        placed.len(),
        (0..=mesh.triangles.len() as i32).map(|i| 3 * i).collect(),
        mesh.triangles.iter().flatten().map(|&v| v as i32).collect(),
    )
    .map_err(Error::Invalid)?;
    let source = mesh.points.iter().flatten().copied().collect();
    let targets = placed
        .into_iter()
        .enumerate()
        .map(|(v, p)| Position::new(v, p))
        .collect();
    let fitted = if let Some(surface) = &guide.surface {
        let order = crate::area_fit::order_by_index(
            mesh.points
                .iter()
                .enumerate()
                .map(|(v, &p)| Position::new(v, p)),
        );
        crate::area_fit::projected(
            &area,
            source,
            targets,
            center,
            normal,
            target,
            surface,
            1.,
            crate::area_fit::Return::Followed,
            Vec::new(),
            order,
            budget.remaining(),
            status,
        )?
    } else {
        crate::area_fit::fit(
            &area,
            source,
            targets,
            center,
            normal,
            target,
            budget.remaining(),
        )?
    };
    let mut points: Vec<_> = fitted.into_iter().map(|p| p.point).collect();
    shape.hold_planes(&mut points, planes);
    let added = points.split_off(shape.count());
    let triangles = shape.triangles(ctx);
    Ok(Movement {
        surface: MovedSurface { triangles, added },
        vertices: points,
    })
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn plan(
    ctx: &RegionContext,
    patch: &CirclePatch,
    goal: &str,
    smooth: bool,
    maps: crate::source_constraints::MapsInput,
    constrained: bool,
    center: Point,
    target: f64,
    relax: bool,
    surrounding_layers: usize,
    tangent: bool,
    seconds: Option<f64>,
    filling: bool,
) -> Result<CircleCoordinates, Fault> {
    if !crate::budget::valid_seconds(seconds)
        || patch
            .ring
            .iter()
            .any(|&v| v >= ctx.flags.hidden.vertices.len())
        || patch
            .faces
            .iter()
            .any(|&f| f >= ctx.flags.hidden.faces.len())
    {
        return Err(Error::Invalid("Invalid coordinate TopoCircle options").into());
    }
    let budget = Budget::start(seconds);
    ctx.prepare(&budget)?;
    let guide =
        crate::circle_goal::prepare(ctx, &patch.targets, &patch.faces, patch.seed, goal, &budget)?;
    let surface = guide.surface.as_ref();
    let dome = guide.dome.as_ref();
    let maps = maps.validated(&ctx.mesh.topology, ctx.flags.hidden.vertices.len(), &budget)?;
    let context = ctx.eligibility(&budget)?;
    let correspond = if maps.is_empty() {
        Vec::new()
    } else {
        let mut reflection = SourceReflection::new(
            maps.clone(),
            context.hidden.clone(),
            context.open_rim.clone(),
            crate::reflection::MIRROR_DISTANCE,
            ctx.flags.hidden.vertices.len(),
        )?;
        match invariants(ctx, &patch.ring, &patch.faces, &mut reflection, &budget) {
            Ok(maps) => maps,
            Err(error) => {
                let mut fault = Fault::from(error);
                if let Some(v) = reflection.failed {
                    fault.details().source_reflection_vertex = Some(v);
                }
                return Err(fault);
            }
        }
    };
    let ring = &patch.ring;
    let mut flat: Vec<_> =
        Position::zip(ring.iter().copied(), patch.targets.iter().copied()).collect();
    let normal = guide.normal;
    let vertices: BTreeSet<_> = patch
        .faces
        .iter()
        .flat_map(|&f| ctx.corners(f).iter().map(|&v| v as usize))
        .collect();
    let normal = {
        let mut normal = normal;
        let face = patch
            .faces
            .iter()
            .copied()
            .find(|&f| {
                let corners = ctx.corners(f);
                (0..corners.len()).any(|i| {
                    crate::vector::edge(
                        corners[i] as usize,
                        corners[(i + 1) % corners.len()] as usize,
                    ) == crate::vector::edge(ring[0], ring[1])
                })
            })
            .ok_or(Error::Invalid(
                "TopoCircle border edge has no selected face",
            ))?;
        let corners = ctx.corners(face);
        let first = corners.iter().position(|&v| v as usize == ring[0]).unwrap();
        if corners[(first + 1) % corners.len()] as usize != ring[1] {
            normal = normal.map(|x| -x);
        }
        normal
    };
    if filling {
        // `moved_surface` places every vertex.
    } else if smooth {
        let fixed: HashSet<_> = ring.iter().copied().collect();
        let moving: Vec<_> = vertices
            .iter()
            .copied()
            .filter(|v| !fixed.contains(v))
            .collect();
        let scale = patch
            .targets
            .iter()
            .map(|&p| mathutils_length(sub(p, patch.targets[0])))
            .fold(0., f64::max);
        let mut diffusion = Diffusion::new(&ctx.mesh, (scale * 1e-6).max(1e-12))?;
        let solved = diffusion.distribute(moving.clone(), flat.clone(), budget.remaining())?;
        flat.extend(Position::zip(moving, solved));
    } else {
        flat = crate::inner::targets(
            &ctx.mesh,
            crate::inner::Flags {
                vertices: &ctx.flags.hidden.vertices,
                edges: &ctx.flags.hidden.edges,
                faces: &ctx.flags.hidden.faces,
            },
            patch.faces.clone(),
            ring.clone(),
            flat,
            true,
            budget.remaining(),
            None,
        )?;
    }
    let rows: Vec<_> = flat.iter().map(|p| p.vertex).collect();
    let mut status = None;
    let mut surface_moved = None;
    // Preparation errors propagate as they are; fit errors carry the projection status.
    let area_rows: Vec<_> = vertices.iter().copied().collect();
    let fitted = (|| -> Result<_, Error> {
        if filling {
            let planes = correspond
                .iter()
                .filter(|map| map.mask.count_ones() == 1)
                .fold(0, |planes, map| planes | map.mask);
            let moved = match moved_surface(
                ctx,
                patch,
                planes,
                &guide,
                normal,
                center,
                target,
                &budget,
                &mut status,
            ) {
                Ok(moved) => moved,
                Err(error) => return Ok(Err(error)),
            };
            let indices = area_rows.iter().enumerate().map(|(i, &v)| (v, i)).collect();
            let order = crate::area_fit::order_by_index(
                vertices.iter().map(|&v| Position::new(v, ctx.point(v))),
            );
            let points = crate::area_fit::correspond(
                &area_rows,
                &indices,
                &moved.vertices,
                &correspond,
                &order,
                &budget,
            )?;
            surface_moved = Some(moved.surface);
            return Ok(Ok(Position::zip(0.., points).collect()));
        }
        let indices: HashMap<_, _> = rows.iter().enumerate().map(|(i, &v)| (v, i)).collect();
        let order = crate::area_fit::order_by_index(
            vertices.iter().map(|&v| Position::new(v, ctx.point(v))),
        );
        let points: Vec<_> = flat.iter().map(|p| p.point).collect();
        let points =
            crate::area_fit::correspond(&rows, &indices, &points, &correspond, &order, &budget)?;
        let area_indices: HashMap<_, _> =
            area_rows.iter().enumerate().map(|(i, &v)| (v, i)).collect();
        let mut offsets = vec![0];
        let mut corners = Vec::new();
        for &f in &patch.faces {
            corners.extend(
                ctx.corners(f)
                    .iter()
                    .map(|&v| area_indices[&(v as usize)] as i32),
            );
            offsets.push(corners.len() as i32);
        }
        let area = crate::area::PolygonArea::from_rows(area_rows.len(), offsets, corners)
            .map_err(Error::Invalid)?;
        let source = area_rows.iter().flat_map(|&v| ctx.point(v)).collect();
        let targets = rows
            .iter()
            .zip(&points)
            .map(|(&v, &p)| Position::new(area_indices[&v], p))
            .collect();
        let local_maps = correspond
            .iter()
            .map(|map| crate::area_fit::MirrorMap {
                mask: map.mask,
                partners: map
                    .partners
                    .iter()
                    .map(|(a, b)| (area_indices[a], area_indices[b]))
                    .collect(),
            })
            .collect();
        let fitted = if let Some(surface) = surface {
            crate::area_fit::projected(
                &area,
                source,
                targets,
                center,
                normal,
                target,
                surface,
                1.,
                crate::area_fit::Return::Projected,
                local_maps,
                area_rows
                    .iter()
                    .enumerate()
                    .map(|(i, &v)| {
                        (
                            i,
                            crate::area_fit::OrderKey {
                                point: ctx.point(v),
                                id: v as i64,
                            },
                        )
                    })
                    .collect(),
                budget.remaining(),
                &mut status,
            )
        } else {
            (|| {
                let shaped = if let Some(dome) = dome {
                    let projected = dome.projected(&points, 1., &budget)?;
                    crate::area_fit::correspond(
                        &rows,
                        &indices,
                        &projected,
                        &correspond,
                        &order,
                        &budget,
                    )?
                } else {
                    points
                };
                crate::area_fit::fit(
                    &area,
                    source,
                    rows.iter()
                        .zip(shaped)
                        .map(|(&v, p)| Position::new(area_indices[&v], p))
                        .collect(),
                    center,
                    normal,
                    target,
                    budget.remaining(),
                )
            })()
        };
        Ok(fitted)
    })()?;
    let mut positions: Vec<_> = match fitted {
        Ok(fitted) => fitted
            .into_iter()
            .map(|p| Position::new(area_rows[p.vertex], p.point))
            .collect(),
        Err(error) => {
            let mut fault = Fault::from(error);
            if let Some(status) = status {
                fault.details().projection_status = Some(status);
            }
            fault.details().projection_started = guide.started();
            return Err(fault);
        }
    };
    let crate::errors::ProjectionMisses { missed, outside } = status.unwrap_or_default();
    let mut projection = crate::circle_relax::ProjectionStatus {
        missed,
        outside,
        started: guide.started(),
    };
    let result: Result<CircleCoordinates, Fault> = (|| {
        if constrained {
            crate::circle_finish::source_projection(
                ctx,
                maps.clone(),
                &mut positions,
                true,
                &budget,
            )?;
        }
        // A pinned-face failure is reported after the pure checks and setup.
        /// The transition's pinned faces, edge growth limit, repair plan and solver.
        struct Transition {
            pinned: BTreeSet<usize>,
            limit: f64,
            repair: RepairPlan,
            diffusion: Diffusion,
        }
        let prepared = (|| -> Result<_, Fault> {
            let lookup: HashMap<_, _> = positions.iter().copied().collect();
            let fixed: HashSet<_> = lookup.keys().copied().collect();
            let pinned: BTreeSet<_> = fixed
                .iter()
                .flat_map(|&v| ctx.mesh.vertex_face_rows(v).iter().map(|&f| f as usize))
                .filter(|&f| {
                    ctx.corners(f)
                        .iter()
                        .all(|&v| fixed.contains(&(v as usize)))
                })
                .collect();
            let inside: HashSet<_> = patch.faces.iter().copied().collect();
            let mut scratch = crate::validation::PolygonCheck::default();
            // A fill replaces the faces inside, so they need not be usable.
            for &f in pinned.iter().filter(|f| !filling || !inside.contains(f)) {
                let source: Vec<_> = ctx
                    .corners(f)
                    .iter()
                    .map(|&v| ctx.point(v as usize))
                    .collect();
                let direction = if inside.contains(&f) {
                    normal
                } else {
                    crate::validation::polygon_normal(&source)
                };
                let reference = crate::validation::mathutils_area(&source);
                let polygon: Vec<_> = ctx
                    .corners(f)
                    .iter()
                    .map(|&v| lookup[&(v as usize)])
                    .collect();
                if !crate::validation::canonical_polygon(
                    &polygon,
                    direction,
                    reference,
                    &mut scratch,
                    &|| budget.check(),
                )? {
                    return Ok(Err(PinnedFailure {
                        inside: inside.contains(&f),
                        face: crate::errors::CheckedFace {
                            points: polygon,
                            normal: direction,
                            area: reference,
                        },
                        corners: ctx.source_face_corners(f),
                    }));
                }
            }
            let mean = crate::vector::mean(ring.iter().map(|v| lookup[v]));
            let radius = ring
                .iter()
                .map(|v| mathutils_length(sub(lookup[v], mean)))
                .sum::<f64>()
                / ring.len() as f64;
            if !radius.is_finite() || radius <= 1e-12 {
                return Err(Error::Solve {
                    message: "The selection does not define a usable circle",
                    reasons: 0,
                }
                .into());
            }
            let perimeter = (0..ring.len())
                .map(|i| {
                    mathutils_length(sub(
                        ctx.point(ring[i]),
                        ctx.point(ring[(i + 1) % ring.len()]),
                    ))
                })
                .sum::<f64>();
            if perimeter <= 1e-12 {
                return Err(Error::Solve {
                    message: "The boundary has no measurable perimeter",
                    reasons: 0,
                }
                .into());
            }
            let goal = (0..ring.len())
                .map(|i| {
                    mathutils_length(sub(lookup[&ring[i]], lookup[&ring[(i + 1) % ring.len()]]))
                })
                .sum::<f64>();
            let limit = 3. * (goal / perimeter).max(1.);
            let mut repair = RepairPlan::new(&ctx.mesh);
            if !maps.is_empty() {
                repair.source_owned(maps.clone(), &context)?;
            }
            let diffusion = Diffusion::new(&ctx.mesh, radius * 1e-7)?;
            Ok(Ok(Transition {
                pinned,
                limit,
                repair,
                diffusion,
            }))
        })()?;
        let Transition {
            pinned,
            limit,
            mut repair,
            mut diffusion,
        } = match prepared {
            Ok(prepared) => prepared,
            Err(pinned) => {
                let mut fault =
                    Fault::solve("The TopoCircle transition contains an invalid fixed face");
                let details = fault.details();
                details.pinned_face(pinned.inside, &pinned.face)?;
                details.vertices = Some(pinned.corners);
                return Err(fault);
            }
        };
        let growth = repair.grow(
            &mut diffusion,
            &context,
            positions,
            ring.clone(),
            Vec::new(),
            pinned.into_iter().collect(),
            limit,
            // A fill replaces the faces inside, so only those around it must stay usable.
            if filling { "EXTERIOR" } else { "INTRINSIC" },
            0,
            false,
            budget.remaining(),
        )?;
        if growth.outcome != crate::region::plan::Outcome::Complete {
            let mut fault = Fault::solve("Retained TopoCircle transition did not complete");
            crate::py_errors::IncompleteRepair {
                growth,
                limit,
                owner: repair,
            }
            .attach(fault.details());
            return Err(fault);
        }
        let mut positions = repair.trial_positions()?;
        let folded = (|| -> Result<_, Error> {
            let lookup: HashMap<_, _> = positions.iter().copied().collect();
            let mut scratch = crate::validation::PolygonCheck::default();
            for &f in patch.faces.iter().filter(|_| !filling) {
                let polygon: Vec<_> = ctx
                    .corners(f)
                    .iter()
                    .map(|&v| {
                        lookup
                            .get(&(v as usize))
                            .copied()
                            .unwrap_or_else(|| ctx.point(v as usize))
                    })
                    .collect();
                let normal = crate::validation::polygon_normal(&polygon);
                if !crate::validation::canonical_polygon(
                    &polygon,
                    normal,
                    crate::validation::mathutils_area(
                        &ctx.corners(f)
                            .iter()
                            .map(|&v| ctx.point(v as usize))
                            .collect::<Vec<_>>(),
                    ),
                    &mut scratch,
                    &|| budget.check(),
                )? || !crate::face_checks::forward(&polygon, normal)
                {
                    return Ok(Some(ctx.source_face_corners(f)));
                }
            }
            Ok(None)
        })()?;
        if let Some(rows) = folded {
            let message = if rows.is_empty() {
                "A face in the proposed circle folds or collapses after repair."
            } else {
                "A face in the proposed circle folds or collapses after repair. Show Problem Vertices marks its corners."
            };
            let mut fault = Fault::solve(message);
            fault.details().vertices = Some(rows);
            return Err(fault);
        }
        if constrained {
            constrain(ctx, maps.clone(), &mut positions, &budget)?;
        }
        budget.check()?;
        let replaced: BTreeSet<_> = if filling {
            crate::region_context::images::replacement(
                ctx,
                vec![crate::region_context::route::Region {
                    ring: patch.ring.clone(),
                    faces: patch.faces.clone(),
                }],
                &maps,
                &budget,
            )?
            .into_iter()
            .flat_map(|image| image.faces)
            .collect()
        } else {
            BTreeSet::new()
        };
        let mut relaxation_notes = Vec::new();
        let mut relaxation_limited = false;
        if relax {
            let saved = positions.clone();
            let mut progress = projection;
            let attempt = (|| -> Result<(), Fault> {
                let masks: Vec<_> = correspond.iter().map(|map| map.mask).collect();
                let moved = crate::circle_source_relax::run(
                    ctx,
                    ring,
                    &patch.faces,
                    &positions,
                    &masks,
                    &budget,
                    &mut progress,
                )?;
                if !maps.is_empty() {
                    let copies = (|| -> Result<_, Error> {
                        let members: HashSet<_> = patch
                            .faces
                            .iter()
                            .flat_map(|&f| ctx.corners(f).iter().map(|&v| v as usize))
                            .collect();
                        let boundary: HashSet<_> = ring.iter().copied().collect();
                        let mut reflection = SourceReflection::new(
                            maps.clone(),
                            context.hidden.clone(),
                            context.open_rim.clone(),
                            crate::reflection::MIRROR_DISTANCE,
                            ctx.flags.hidden.vertices.len(),
                        )?;
                        let mut copies = Vec::new();
                        for &Position {
                            vertex: v,
                            point: p,
                        } in &moved
                        {
                            if boundary.contains(&v) {
                                continue;
                            }
                            for Member { row: other, mask } in reflection.orbit(v, &budget)? {
                                if !members.contains(&other) {
                                    copies.push(Position::new(
                                        other,
                                        std::array::from_fn(|a| {
                                            p[a] * if mask & (1 << a) != 0 { -1. } else { 1. }
                                        }),
                                    ));
                                }
                            }
                        }
                        Ok(copies)
                    })()?;
                    crate::circle_finish::merge(&mut positions, copies);
                }
                crate::circle_finish::merge(&mut positions, moved);
                if constrained {
                    constrain(ctx, maps.clone(), &mut positions, &budget)?;
                }
                crossings::refuse(ctx, &positions, &replaced, &budget)?;
                Ok(())
            })();
            match attempt {
                Ok(()) => {
                    projection = progress;
                }
                Err(error) if optional_refusal(&error) => {
                    positions = saved;
                    relaxation_limited = error.is_timeout();
                    relaxation_notes.push(format!("Skipped Relax Interior. {error}"));
                }
                Err(error) => return Err(error),
            }
        }
        if surrounding_layers > 0 {
            let saved = positions.clone();
            let attempt = (|| -> Result<(), Fault> {
                let crate::local_relaxation::border::Captured {
                    mut owner,
                    ring: rim,
                    nearby,
                    preserved,
                } = crate::region_context::report(
                    (|| -> Result<_, crate::region_context::Problem> {
                        budget.check()?;
                        let current = ctx.with_mesh(&ctx.mesh.updated(&positions)?)?;
                        let repair = current.eligibility(&budget)?;
                        crate::local_relaxation::border::capture(
                            &current,
                            &repair,
                            patch.faces.clone(),
                            surrounding_layers + growth.layers,
                            false,
                            maps.clone(),
                            None,
                            None,
                            &budget,
                        )
                    })(),
                )?;
                if constrained {
                    owner.set_source_reference(&ctx.mesh, positions.clone(), budget.remaining())?;
                }
                let tolerance = owner.source_tolerance(rim, budget.remaining())?;
                let crate::local_relaxation::border::Finished { moved, failure } = owner
                    .run_source(
                        tolerance,
                        tangent,
                        nearby,
                        preserved.into_iter().collect(),
                        budget.remaining(),
                    )?;
                if let Some(failure) = failure {
                    return Err(crate::region_context::projection(failure));
                }
                crate::circle_finish::merge(&mut positions, moved);
                if constrained {
                    constrain(ctx, maps.clone(), &mut positions, &budget)?;
                }
                Ok(())
            })();
            match attempt {
                Ok(()) => {}
                Err(error) if optional_refusal(&error) => {
                    positions = saved;
                    relaxation_limited |= error.is_timeout();
                    relaxation_notes.push(format!("Skipped Relax Outward. {error}"));
                }
                Err(error) => return Err(error),
            }
        }
        crossings::refuse(ctx, &positions, &replaced, &budget)?;
        let area = match &surface_moved {
            Some(surface) => surface.area(ctx, &positions),
            None => measure_area(ctx, patch.faces.iter().copied(), &positions, &budget)?,
        };
        Ok(CircleCoordinates {
            area_change: area / target - 1.,
            source: ctx.shared(),
            faces: std::sync::Arc::new(patch.faces.iter().map(|&f| f as i32).collect()),
            prepared_mesh: std::sync::OnceLock::new(),
            positions,
            moved: surface_moved,
            layers: growth.layers,
            worst: growth.worst,
            missed: projection.missed,
            outside: projection.outside,
            started: projection.started,
            relaxation_notes,
            relaxation_limited,
        })
    })();
    match result {
        Ok(result) => Ok(result),
        Err(mut error) => {
            let details = error.details();
            details.projection_status = Some(crate::errors::ProjectionMisses {
                missed: projection.missed,
                outside: projection.outside,
            });
            details.projection_started = projection.started;
            Err(error)
        }
    }
}
