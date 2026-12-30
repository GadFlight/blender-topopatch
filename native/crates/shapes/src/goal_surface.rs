// SPDX-License-Identifier: CC0-1.0
//! Flat, Dome and a polygon's new sides move a patch's surface before anything is planned on
//! it, so every fill and relaxation reads one kind of source: a surface in space.
//! `goal_surface.py` is the Python Code Only counterpart; keep the two in step.
use crate::{
    Point, Position,
    budget::Budget,
    errors::{Error, Fault},
    orbits::Member,
    region_context::{FineSurface, RegionContext},
    row_mesh::{Ground, unit, wide},
    source_constraints::Maps,
    source_reflection::SourceReflection,
    vector::{cross, dot, edge, sub},
};
use nalgebra::{Matrix3, Vector3};
use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};
use std::sync::Arc;

type Point64 = [f64; 3];

/// A leveled triangle must keep this share of its area in the plane. Steeper faces would
/// stand on edge or lie upside down there.
const UPRIGHT: f64 = 0.02;

/// A patch's faces as a refined surface that keeps their vertices and whole border edges.
pub struct PatchGround {
    /// The source vertices, numbered first in `ground`.
    vertices: Vec<usize>,
    /// The face each of the ground's polygons belongs to.
    faces: Vec<usize>,
    pub ground: Arc<Ground>,
}

impl PatchGround {
    pub fn new<'a>(
        ctx: &RegionContext,
        rims: impl IntoIterator<Item = &'a [usize]>,
        faces: &[usize],
        budget: &Budget,
    ) -> Result<Self, Error> {
        // The cover of a hole has a finer surface than its one face.
        let surface = ctx.surface(faces.iter().copied());
        let owners = faces
            .iter()
            .flat_map(|&f| ctx.surface([f]).faces.into_iter().map(move |_| f))
            .collect();
        let mut vertices: Vec<usize> = surface
            .faces
            .iter()
            .flat_map(|&f| surface.corners(f).iter().map(|&v| v as usize))
            .collect::<BTreeSet<_>>()
            .into_iter()
            .collect();
        let local: HashMap<usize, usize> =
            vertices.iter().enumerate().map(|(i, &v)| (v, i)).collect();
        let polygons: Vec<Vec<usize>> = surface
            .faces
            .iter()
            .map(|&f| {
                surface
                    .corners(f)
                    .iter()
                    .map(|&v| local[&(v as usize)])
                    .collect()
            })
            .collect();
        // Fills measure themselves in border edges, so those stay whole.
        let whole = rims
            .into_iter()
            .flat_map(|rim| rim.iter().zip(rim.iter().cycle().skip(1)))
            .map(|(a, b)| edge(local[a], local[b]))
            .collect();
        let points = vertices.iter().map(|&v| surface.mesh.point(v)).collect();
        let ground = Ground::keeping(points, &polygons, &[], &whole, budget)?;
        vertices.truncate(vertices.partition_point(|&v| v < ctx.mesh.counts().vertices));
        Ok(Self {
            vertices,
            faces: owners,
            ground,
        })
    }

    pub fn local(&self, vertex: usize) -> usize {
        self.vertices
            .binary_search(&vertex)
            .expect("a vertex of the patch")
    }

    /// The triangles each face became, over the mesh's vertices and then the added ones.
    pub fn triangles(&self, ctx: &RegionContext) -> BTreeMap<usize, Vec<[usize; 3]>> {
        let first = ctx.mesh.counts().vertices;
        let mut triangles = BTreeMap::<_, Vec<_>>::new();
        for (triangle, &polygon) in self.ground.mesh.triangles.iter().zip(&self.ground.polygons) {
            triangles
                .entry(self.faces[polygon])
                .or_default()
                .push(triangle.map(|v| {
                    self.vertices
                        .get(v)
                        .copied()
                        .unwrap_or(first + v - self.vertices.len())
                }));
        }
        triangles
    }

    /// Put points on the mirror `planes` back on them. The refinement is not symmetric.
    pub fn hold_planes(&self, points: &mut [Point], planes: u8) {
        for (point, source) in points.iter_mut().zip(&self.ground.mesh.points) {
            for axis in 0..3 {
                if planes & (1 << axis) != 0
                    && f64::from(source[axis].abs()) <= crate::reflection::MIRROR_DISTANCE
                {
                    point[axis] = 0.;
                }
            }
        }
    }

    pub fn count(&self) -> usize {
        self.vertices.len()
    }

    /// Spread border values smoothly over the surface.
    fn spread(
        &self,
        fixed: &BTreeMap<usize, Point64>,
        budget: &Budget,
    ) -> Result<Vec<Point64>, Error> {
        let mut values = self.ground.solve(fixed, budget)?;
        self.ground.mesh.share_joined(&mut values);
        Ok(values)
    }
}

/// A patch to shape: its borders and its faces.
pub struct Patch {
    pub rims: Vec<Vec<usize>>,
    pub faces: Vec<usize>,
}

/// The phase a Flat or Dome request is planned on, and the vertices the goal moved there.
pub struct Shaped {
    pub context: RegionContext,
    pub moved: Vec<Position>,
}

fn along(p: Point64, by: Point64, t: f64) -> Point64 {
    std::array::from_fn(|k| p[k] + t * by[k])
}

/// Move `patches` of `ctx`, each with its border where it is, onto the surface `goal` asks for.
///
/// Flat levels the interior between its borders; Dome raises that by the interior's own
/// height. An interior that folds over itself seen along its border's normal spreads out
/// between its borders instead.
pub fn shape(
    ctx: &RegionContext,
    patches: &[Patch],
    goal: &str,
    initial: &[Position],
    maps: Maps,
    budget: &Budget,
) -> Result<Shaped, Fault> {
    let placed;
    let source = if initial.is_empty() {
        ctx
    } else {
        placed = ctx.with_mesh(&ctx.mesh.updated(initial)?)?;
        &placed
    };
    let Moves {
        moved,
        triangles,
        added,
    } = moves(source, patches, maps, budget, |patch, rims, _| {
        if let [rim] = rims {
            disk(source, patch, rim, goal, budget)
        } else {
            band(patch, rims, goal, budget)
        }
    })?;
    let mut context = source.with_mesh(&source.mesh.updated(&moved)?)?;
    if context.unmoved.is_none() {
        context = context.moved_from(ctx);
    }
    let fine = FineSurface::new(&context.mesh, &triangles, &added);
    Ok(Shaped {
        context: context.with_fine(fine),
        moved,
    })
}

/// Where a patch's surface went: its inner vertices, and its finer triangles by face over the
/// mesh's vertices and then the `added` points.
pub struct Moves {
    pub moved: Vec<Position>,
    pub triangles: BTreeMap<usize, Vec<[usize; 3]>>,
    pub added: Vec<Point>,
}

/// Take each patch's surface along with a border that moved over it to `targets`.
///
/// The border's movement spreads over the surface, and then every point returns to the surface
/// along `normals`, one direction for each patch. A surface that folds over itself seen that
/// way keeps the spread movement alone.
pub fn carry(
    ctx: &RegionContext,
    patches: &[Patch],
    normals: &[Point],
    targets: &HashMap<usize, Point>,
    maps: Maps,
    budget: &Budget,
) -> Result<Moves, Fault> {
    moves(ctx, patches, maps, budget, |patch, rims, index| {
        let points = &patch.ground.mesh.points;
        let border = rims
            .iter()
            .flatten()
            .map(|&v| {
                let row = patch.local(v);
                (row, sub(wide(targets[&v]), wide(points[row])))
            })
            .collect();
        let mut placed: Vec<Point> = patch
            .spread(&border, budget)?
            .iter()
            .zip(points)
            .map(|(&by, &p)| along(wide(p), by, 1.).map(|x| x as f32))
            .collect();
        let normal = normals[index];
        let surface = ctx.surface(patches[index].faces.iter().copied());
        let hidden = ctx.surface_hidden();
        let surface = crate::surface_projector::SurfaceProjector::from_mesh(
            &surface.mesh,
            hidden.vertices,
            hidden.faces,
            surface.faces,
            placed.clone(),
            normal,
            1.,
            false,
            budget.remaining(),
        )?;
        let returned = surface.project_checked(&placed, 1., budget)?.points;
        let seen: Vec<Point64> = returned.iter().map(|&p| wide(p)).collect();
        if folded(patch, &seen, wide(normal)) == 0. {
            placed = returned;
        }
        for &v in rims.iter().flatten() {
            placed[patch.local(v)] = targets[&v];
        }
        Ok(placed)
    })
}

/// Place each patch's surface with `place`, which gets the patch, its borders and its index.
/// A patch that mirrors an earlier one takes that one's surface, reflected.
fn moves(
    source: &RegionContext,
    patches: &[Patch],
    maps: Maps,
    budget: &Budget,
    place: impl Fn(&PatchGround, &[Vec<usize>], usize) -> Result<Vec<Point>, Fault>,
) -> Result<Moves, Fault> {
    let mut reflection = if maps.is_empty() {
        None
    } else {
        let context = source.eligibility(budget)?;
        Some(SourceReflection::new(
            maps,
            context.hidden.clone(),
            context.open_rim.clone(),
            crate::reflection::MIRROR_DISTANCE,
            source.flags.hidden.vertices.len(),
        )?)
    };
    let mut positions = BTreeMap::new();
    let mut triangles: BTreeMap<usize, Vec<[usize; 3]>> = BTreeMap::new();
    let mut added: Vec<Point> = Vec::new();
    let mut held = HashSet::new();
    let first = source.mesh.counts().vertices;
    for (index, Patch { rims, faces }) in patches.iter().enumerate() {
        held.extend(rims.iter().flatten().copied());
        let image = match &mut reflection {
            // Only borders must mirror each other: an interior that does not match has its
            // own shape.
            Some(reflection) => match Image::find(source, reflection, patches, index, budget) {
                Err(Error::Reflection) => None,
                found => found?,
            },
            None => None,
        };
        if let Some(image) = image {
            // Faces without an area have no surface, and their vertices may have none either.
            for (&v, &row) in &image.rows {
                if let Some(&p) = positions.get(&v) {
                    positions.insert(row, across(p, image.mask));
                }
            }
            let mut points = HashMap::new();
            for (&face, &other) in &image.faces {
                let Some(finer) = triangles.get(&face) else {
                    continue;
                };
                let finer = finer
                    .iter()
                    .map(|&[a, b, c]| {
                        // A reflection turns the winding around.
                        [a, c, b].map(|v| {
                            image.rows.get(&v).copied().unwrap_or_else(|| {
                                *points.entry(v).or_insert_with(|| {
                                    added.push(across(added[v - first], image.mask));
                                    first + added.len() - 1
                                })
                            })
                        })
                    })
                    .collect();
                triangles.insert(other, finer);
            }
            continue;
        }
        let patch = PatchGround::new(source, rims.iter().map(Vec::as_slice), faces, budget)?;
        let planes = match &mut reflection {
            Some(reflection) => own_planes(reflection, rims, budget)
                .map_err(|error| unmatched(error, reflection))?,
            None => 0,
        };
        let mut points = place(&patch, rims, index)?;
        patch.hold_planes(&mut points, planes);
        for (face, finer) in patch.triangles(source) {
            let finer: Vec<[usize; 3]> = finer
                .into_iter()
                .map(|t| t.map(|v| if v < first { v } else { v + added.len() }))
                .collect();
            triangles.insert(face, finer);
        }
        added.extend(points.split_off(patch.count()));
        let mut own: BTreeMap<_, _> = patch.vertices.iter().copied().zip(points).collect();
        // Each half of a patch across a mirror plane is shaped by itself.
        if let Some(reflection) = &mut reflection {
            own = matched(&own, reflection, budget)?;
        }
        positions.extend(own);
    }
    let moved = positions
        .into_iter()
        .filter(|(v, p)| !held.contains(v) && *p != source.point(*v))
        .map(|(v, p)| Position::new(v, p))
        .collect();
    Ok(Moves {
        moved,
        triangles,
        added,
    })
}

pub fn across<T: Copy + std::ops::Neg<Output = T>>(p: [T; 3], mask: u8) -> [T; 3] {
    std::array::from_fn(|k| if mask & (1 << k) != 0 { -p[k] } else { p[k] })
}

/// How a patch mirrors an earlier one: its vertex and its face for each of that patch's.
pub struct Image {
    /// The earlier patch's index.
    pub earlier: usize,
    pub mask: u8,
    pub rows: BTreeMap<usize, usize>,
    faces: BTreeMap<usize, usize>,
}

impl Image {
    pub fn find(
        source: &RegionContext,
        reflection: &mut SourceReflection,
        patches: &[Patch],
        index: usize,
        budget: &Budget,
    ) -> Result<Option<Self>, Error> {
        let corners = |f: usize| source.corners(f).iter().map(|&v| v as usize);
        let sides = |rows: &mut dyn Iterator<Item = usize>| rows.collect::<BTreeSet<_>>();
        let members: HashMap<_, _> = patches[index]
            .faces
            .iter()
            .map(|&f| (sides(&mut corners(f)), f))
            .collect();
        for (number, earlier) in patches[..index].iter().enumerate() {
            if earlier.faces.len() != members.len() {
                continue;
            }
            for Member { row, mask } in reflection.orbit(earlier.rims[0][0], budget)? {
                if mask == 0 || !patches[index].rims.iter().any(|rim| rim.contains(&row)) {
                    continue;
                }
                let mut rows = BTreeMap::new();
                for v in earlier.faces.iter().flat_map(|&f| corners(f)) {
                    let orbit = reflection.orbit(v, budget)?;
                    if let Some(partner) = orbit.iter().find(|member| member.mask == mask) {
                        rows.insert(v, partner.row);
                    }
                }
                let faces: Option<BTreeMap<_, _>> = earlier
                    .faces
                    .iter()
                    .map(|&f| {
                        let images: Option<BTreeSet<_>> =
                            corners(f).map(|v| rows.get(&v).copied()).collect();
                        Some((f, *members.get(&images?)?))
                    })
                    .collect();
                if let Some(faces) = faces {
                    return Ok(Some(Self {
                        earlier: number,
                        mask,
                        rows,
                        faces,
                    }));
                }
            }
        }
        Ok(None)
    }
}

fn unmatched(error: Error, reflection: &SourceReflection) -> Fault {
    let mut fault = Fault::from(error);
    if let Some(v) = reflection.failed {
        fault.details().source_reflection_vertex = Some(v);
    }
    fault
}

/// The planes that mirror this patch's own borders onto themselves, as a mask.
fn own_planes(
    reflection: &mut SourceReflection,
    rims: &[Vec<usize>],
    budget: &Budget,
) -> Result<u8, Error> {
    let members: HashSet<usize> = rims.iter().flatten().copied().collect();
    let mut own = 0b111;
    for &v in &members {
        let mut here = 0;
        for Member { row, mask } in reflection.orbit(v, budget)? {
            if mask.count_ones() == 1 && members.contains(&row) {
                here |= mask;
            }
        }
        own &= here;
    }
    Ok(own)
}

/// Each position as the mean of what its mirror images propose for it. A vertex without a mirror
/// image keeps its own.
fn matched(
    positions: &BTreeMap<usize, Point>,
    reflection: &mut SourceReflection,
    budget: &Budget,
) -> Result<BTreeMap<usize, Point>, Error> {
    let mut result = BTreeMap::new();
    for &v in positions.keys() {
        if result.contains_key(&v) {
            continue;
        }
        let orbit = match reflection.orbit(v, budget) {
            Err(Error::Reflection) => vec![Member { row: v, mask: 0 }],
            orbit => orbit?,
        };
        let members: Vec<_> = orbit
            .into_iter()
            .filter(|member| positions.contains_key(&member.row))
            .collect();
        let sum = members.iter().fold([0.; 3], |sum, m| {
            along(sum, across(wide(positions[&m.row]), m.mask), 1.)
        });
        let mean = sum.map(|x| x / members.len() as f64);
        for Member { row, mask } in members {
            result.insert(row, across(mean, mask).map(|x| x as f32));
        }
    }
    Ok(result)
}

/// A triangle's signed area seen along a direction, and its own area.
struct SeenArea {
    seen: f64,
    own: f64,
}

/// The nearest place on a border: how far it is, and its height.
struct BorderPlace {
    distance: f64,
    height: f64,
}

/// The share of the surface's area that `points` turn over or stand on edge, seen along `normal`.
fn folded(patch: &PatchGround, points: &[Point64], normal: Point64) -> f64 {
    let mut areas = Vec::with_capacity(patch.ground.mesh.triangles.len());
    for &[a, b, c] in &patch.ground.mesh.triangles {
        let area = |p: &dyn Fn(usize) -> Point64| cross(sub(p(b), p(a)), sub(p(c), p(a)));
        let source = area(&|v| wide(patch.ground.mesh.points[v]));
        areas.push(SeenArea {
            seen: dot(area(&|v| points[v]), normal),
            own: dot(source, source).sqrt(),
        });
    }
    let side = areas.iter().map(|a| a.seen).sum::<f64>().signum();
    let total: f64 = areas.iter().map(|a| a.own).sum();
    areas
        .iter()
        .filter(|a| a.seen * side < UPRIGHT * a.own)
        .map(|a| a.own)
        .sum::<f64>()
        / total.max(f64::MIN_POSITIVE)
}

/// The patch leveled between one border, raised to a dome when asked.
fn disk(
    ctx: &RegionContext,
    patch: &PatchGround,
    rim: &[usize],
    goal: &str,
    budget: &Budget,
) -> Result<Vec<Point>, Fault> {
    let points = &patch.ground.mesh.points;
    let border: Vec<Point> = rim.iter().map(|&v| ctx.point(v)).collect();
    let spread = |budget: &Budget| {
        let fixed = rim
            .iter()
            .zip(&border)
            .map(|(&v, &p)| (patch.local(v), wide(p)))
            .collect();
        patch.spread(&fixed, budget)
    };
    let frame = match crate::circle_relax::raw_plane(&border, rim) {
        Ok(frame) => frame,
        // A border with no plane has no height for a dome, but a surface still spans it.
        Err(_) if goal == "FLAT" => {
            return Ok(spread(budget)?
                .into_iter()
                .map(|p| p.map(|x| x as f32))
                .collect());
        }
        Err(problem) => return Err(problem.into()),
    };
    let (center, normal) = (wide(frame.center), wide(frame.normal));
    let height = |p: Point64| dot(sub(p, center), normal);
    let heights = rim
        .iter()
        .zip(&border)
        .map(|(&v, &p)| (patch.local(v), [height(wide(p)), 0., 0.]))
        .collect();
    let mut leveled: Vec<Point64> = patch
        .spread(&heights, budget)?
        .iter()
        .zip(points)
        .map(|(h, &p)| along(wide(p), normal, h[0] - height(wide(p))))
        .collect();
    let tangled = folded(patch, &leveled, normal);
    if tangled > 0. {
        let spread = spread(budget)?;
        if folded(patch, &spread, normal) < tangled {
            leveled = spread;
        }
    }
    if goal == "DOME" {
        let dome = dome(ctx, patch, &frame, &border, budget)?;
        let flat: Vec<Point> = leveled
            .iter()
            .map(|&p| along(p, normal, -height(p)).map(|x| x as f32))
            .collect();
        for ((p, raised), base) in leveled
            .iter_mut()
            .zip(dome.projected(&flat, 1., budget)?)
            .zip(&flat)
        {
            *p = along(*p, normal, dot(sub(wide(raised), wide(*base)), normal));
        }
    }
    Ok(leveled.into_iter().map(|p| p.map(|x| x as f32)).collect())
}

/// The parabolic cap over a border, as high as the interior where the border's axis meets it.
fn dome(
    ctx: &RegionContext,
    patch: &PatchGround,
    frame: &crate::circle_relax::Plane,
    border: &[Point],
    budget: &Budget,
) -> Result<crate::dome::DomeProjector, Error> {
    let (center, normal) = (wide(frame.center), wide(frame.normal));
    let surface = ctx.surface(patch.faces.iter().copied().collect::<BTreeSet<_>>());
    // Of the vertices equally near the axis, the lowest numbered one counts.
    let vertices: BTreeSet<_> = surface
        .faces
        .iter()
        .flat_map(|&f| surface.corners(f))
        .collect();
    let seed = vertices
        .into_iter()
        .map(|&v| sub(wide(surface.mesh.point(v as usize)), center))
        .min_by(|&a, &b| {
            let from = |p| {
                let away = cross(p, normal);
                dot(away, away)
            };
            from(a).total_cmp(&from(b))
        })
        .ok_or(Error::Invalid("Dome has no source vertices"))?;
    let flat: Vec<Point> = border
        .iter()
        .map(|&p| along(wide(p), normal, -dot(sub(wide(p), center), normal)).map(|x| x as f32))
        .collect();
    let radii: Vec<f64> = flat
        .iter()
        .map(|&p| {
            let p = sub(wide(p), center);
            dot(p, p)
        })
        .collect();
    let largest = radii.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let smallest = radii.iter().copied().fold(f64::INFINITY, f64::min);
    crate::dome::DomeProjector::prepare(
        frame.center,
        frame.normal,
        radii.iter().sum::<f64>() / radii.len() as f64,
        dot(seed, normal),
        if largest - smallest < largest * 2e-5 {
            Vec::new()
        } else {
            flat
        },
        budget.remaining(),
    )
}

/// The patch leveled between several borders, raised between them when asked.
fn band(
    patch: &PatchGround,
    rims: &[Vec<usize>],
    goal: &str,
    budget: &Budget,
) -> Result<Vec<Point>, Fault> {
    let points: Vec<Point64> = patch.ground.mesh.points.iter().map(|&p| wide(p)).collect();
    let rims: Vec<Vec<usize>> = rims
        .iter()
        .map(|rim| rim.iter().map(|&v| patch.local(v)).collect())
        .collect();
    let borders: Vec<Vec<Point64>> = rims
        .iter()
        .map(|rim| rim.iter().map(|&v| points[v]).collect())
        .collect();
    let profile = BandProfile::new(&borders);
    let level = points
        .iter()
        .enumerate()
        .map(|(i, &p)| {
            if i % 64 == 0 {
                budget.check()?;
            }
            Ok(profile.level(p))
        })
        .collect::<Result<Vec<_>, Error>>()?;
    let leveled: Vec<Point64> = level.iter().map(|l| l.point).collect();
    let upright = folded(patch, &leveled, profile.normal) == 0.;
    let (mut target, shares, normals) = if upright {
        let shares: Vec<f64> = level.iter().map(|l| l.share).collect();
        let normals = vec![profile.normal; points.len()];
        (leveled, shares, normals)
    } else {
        let Ruled { points, shares } = ruled(patch, &rims, &borders, budget)?;
        let normals = vertex_normals(patch, &points);
        (points, shares, normals)
    };
    if goal == "DOME" {
        let areas = vertex_areas(patch, &points);
        let (mut lift, mut weight) = (0., 0.);
        for (v, &area) in areas.iter().enumerate() {
            let w = shares[v];
            lift += area * w * dot(sub(points[v], target[v]), normals[v]);
            weight += area * w * w;
        }
        if weight > 0. {
            for (v, p) in target.iter_mut().enumerate() {
                *p = along(*p, normals[v], lift / weight * shares[v]);
            }
        }
    }
    for (rim, border) in rims.iter().zip(&borders) {
        for (&v, &p) in rim.iter().zip(border) {
            target[v] = p;
        }
    }
    Ok(target.into_iter().map(|p| p.map(|x| x as f32)).collect())
}

/// A border edge from `start` along `direction`, with the direction's squared length.
struct Segment {
    start: Point64,
    direction: Point64,
    squared: f64,
}

/// A point moved to the height its borders blend to there, and how far between them it is:
/// none on a border, one halfway.
struct Level {
    point: Point64,
    share: f64,
}

/// Several borders seen along the direction they extend least in.
struct BandProfile {
    normal: Point64,
    center: Point64,
    borders: Vec<Vec<Segment>>,
}

impl BandProfile {
    fn new(borders: &[Vec<Point64>]) -> Self {
        let points: Vec<_> = borders
            .iter()
            .flatten()
            .copied()
            .map(Vector3::from)
            .collect();
        let center = points.iter().sum::<Vector3<f64>>() / points.len() as f64;
        let eigen = points
            .iter()
            .map(|p| (p - center) * (p - center).transpose())
            .sum::<Matrix3<f64>>()
            .symmetric_eigen();
        let axis = (0..3)
            .min_by(|&i, &j| eigen.eigenvalues[i].total_cmp(&eigen.eigenvalues[j]))
            .unwrap();
        Self {
            normal: eigen.eigenvectors.column(axis).into_owned().into(),
            center: center.into(),
            borders: borders
                .iter()
                .map(|border| {
                    border
                        .iter()
                        .zip(border.iter().cycle().skip(1))
                        .map(|(&start, &end)| {
                            let direction = sub(end, start);
                            Segment {
                                start,
                                direction,
                                squared: dot(direction, direction),
                            }
                        })
                        .collect()
                })
                .collect(),
        }
    }

    fn level(&self, p: Point64) -> Level {
        let near: Vec<BorderPlace> = self
            .borders
            .iter()
            .map(|border| {
                border
                    .iter()
                    .map(|segment| {
                        let t = if segment.squared > 0. {
                            (dot(sub(p, segment.start), segment.direction) / segment.squared)
                                .clamp(0., 1.)
                        } else {
                            0.
                        };
                        let q = along(segment.start, segment.direction, t);
                        let away = sub(p, q);
                        BorderPlace {
                            distance: dot(away, away).sqrt(),
                            height: dot(sub(q, self.center), self.normal),
                        }
                    })
                    .min_by(|a, b| a.distance.total_cmp(&b.distance))
                    .expect("a border has edges")
            })
            .collect();
        let nearest = near
            .iter()
            .map(|n| n.distance)
            .fold(f64::INFINITY, f64::min)
            .max(1e-30);
        let weights: Vec<f64> = near
            .iter()
            .map(|n| nearest / n.distance.max(1e-30))
            .collect();
        let total: f64 = weights.iter().sum();
        let height = weights
            .iter()
            .zip(&near)
            .map(|(w, n)| w * n.height)
            .sum::<f64>()
            / total;
        let squares: f64 = weights.iter().map(|w| (w / total).powi(2)).sum();
        let count = near.len() as f64;
        Level {
            point: along(
                p,
                self.normal,
                height - dot(sub(p, self.center), self.normal),
            ),
            share: (1. - squares) * count / (count - 1.),
        }
    }
}

/// A surface of straight lines between borders, and how far between them each point is: none
/// on a border, one where every border has the same share.
struct Ruled {
    points: Vec<Point64>,
    shares: Vec<f64>,
}

/// Join each point's places on the borders by a straight line. Its place on a border is where
/// the way to that border leads, along the steepest climb of the border's share.
fn ruled(
    patch: &PatchGround,
    rims: &[Vec<usize>],
    borders: &[Vec<Point64>],
    budget: &Budget,
) -> Result<Ruled, Error> {
    let mesh = &patch.ground.mesh;
    let count = mesh.points.len();
    let mut neighbors = vec![BTreeSet::new(); count];
    for &[a, b, c] in &mesh.triangles {
        for (a, b) in [(a, b), (b, c), (c, a)] {
            neighbors[a].insert(b);
            neighbors[b].insert(a);
        }
    }
    let mut points = vec![[0.; 3]; count];
    let mut squares = vec![0.; count];
    for (rim, border) in rims.iter().zip(borders) {
        let fixed = rims
            .iter()
            .flatten()
            .map(|&v| (v, [0.; 3]))
            .chain(rim.iter().map(|&v| (v, [1., 0., 0.])))
            .collect();
        let share: Vec<f64> = patch
            .spread(&fixed, budget)?
            .iter()
            .map(|s| s[0].clamp(0., 1.))
            .collect();
        let mut place: Vec<Option<Point64>> = vec![None; count];
        for (&v, &p) in rim.iter().zip(border) {
            place[v] = Some(p);
        }
        let mut order: Vec<usize> = (0..count).collect();
        order.sort_by(|&a, &b| share[b].total_cmp(&share[a]).then(a.cmp(&b)));
        for (i, &v) in order.iter().enumerate() {
            if i % 256 == 0 {
                budget.check()?;
            }
            if place[v].is_some() {
                continue;
            }
            let (mut sum, mut total) = ([0.; 3], 0.);
            for &n in &neighbors[v] {
                if let Some(p) = place[n] {
                    let away = sub(wide(mesh.points[n]), wide(mesh.points[v]));
                    let weight = (share[n] - share[v]).max(1e-9) / dot(away, away).max(1e-30);
                    sum = along(sum, p, weight);
                    total += weight;
                }
            }
            if total > 0. {
                place[v] = Some(sum.map(|x| x / total));
            }
        }
        mesh.share_joined(&mut place);
        for v in 0..count {
            points[v] = along(
                points[v],
                place[v].unwrap_or(wide(mesh.points[v])),
                share[v],
            );
            squares[v] += share[v] * share[v];
        }
    }
    let borders = borders.len() as f64;
    Ok(Ruled {
        points,
        shares: squares
            .iter()
            .map(|s| ((1. - s) * borders / (borders - 1.)).max(0.))
            .collect(),
    })
}

/// Each triangle's normal, twice its area long, added at its corners.
fn corner_normals(patch: &PatchGround, points: &[Point64]) -> Vec<Point64> {
    let mut normals = vec![[0.; 3]; points.len()];
    for &[a, b, c] in &patch.ground.mesh.triangles {
        let normal = cross(sub(points[b], points[a]), sub(points[c], points[a]));
        for v in [a, b, c] {
            normals[v] = along(normals[v], normal, 1.);
        }
    }
    patch.ground.mesh.share_joined(&mut normals);
    normals
}

fn vertex_normals(patch: &PatchGround, points: &[Point64]) -> Vec<Point64> {
    corner_normals(patch, points)
        .into_iter()
        .map(unit)
        .collect()
}

fn vertex_areas(patch: &PatchGround, points: &[Point64]) -> Vec<f64> {
    let mut areas = vec![0.; points.len()];
    for &[a, b, c] in &patch.ground.mesh.triangles {
        let normal = cross(sub(points[b], points[a]), sub(points[c], points[a]));
        for v in [a, b, c] {
            areas[v] += dot(normal, normal).sqrt();
        }
    }
    areas
}
