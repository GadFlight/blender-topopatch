// SPDX-License-Identifier: CC0-1.0
use super::{Problem, RegionContext};
use crate::Position;
use crate::{
    Point,
    budget::Budget,
    errors::Error,
    row_case::{Fate, Mirrored, Provenance},
};
use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::sync::OnceLock;

/// A generated (active) face and the retained face outside it that it touches.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub struct FacePair {
    pub inside: usize,
    pub outside: usize,
}

/// Each touching face pair's crossing length and coplanar area.
pub type Contacts = BTreeMap<FacePair, crate::band_intersection::Contact>;

/// The axis-aligned bounds of one block of `CONTACT_BLOCK_SIZE` source faces.
#[derive(Clone, Copy)]
pub struct BlockBounds {
    low: Point,
    high: Point,
}

/// Can a fitted fixed-rim layout be joined without introducing an exterior crossing?
#[derive(Clone, Copy)]
pub struct LayoutBoundary<'a> {
    pub source: &'a RegionContext,
    pub rim: &'a [usize],
    pub replaced: &'a BTreeSet<usize>,
    pub baseline: &'a OnceLock<Contacts>,
}

/// Compare total intersection length and coplanar area on each retained face. `map_row` gives
/// the row in `after` of an outside face in `before`; a face without one no longer exists.
pub fn worsened(
    before: &Contacts,
    after: &Contacts,
    map_row: &dyn Fn(usize) -> Fate,
) -> BTreeSet<usize> {
    worsened_pairs(before, after, map_row)
        .map(|pair| pair.inside)
        .collect()
}

pub fn worsened_pairs<'a>(
    before: &Contacts,
    after: &'a Contacts,
    map_row: &dyn Fn(usize) -> Fate,
) -> impl Iterator<Item = FacePair> + 'a {
    fn totals(
        contacts: &Contacts,
        map_row: &dyn Fn(usize) -> Fate,
    ) -> BTreeMap<usize, crate::band_intersection::Contact> {
        let mut totals = BTreeMap::<usize, crate::band_intersection::Contact>::new();
        for (&FacePair { outside, .. }, &contact) in contacts {
            if let Fate::Kept(row) = map_row(outside) {
                *totals.entry(row).or_default() += contact;
            }
        }
        totals
    }
    let before = totals(before, map_row);
    let worse: BTreeSet<_> = totals(after, &Fate::Kept)
        .into_iter()
        .filter_map(|(row, contact)| {
            before
                .get(&row)
                .is_none_or(|&old| exceeds(contact, old))
                .then_some(row)
        })
        .collect();
    after
        .keys()
        .copied()
        .filter(move |pair| worse.contains(&pair.outside))
}

/// The corners of the `members` faces that intersect one another.
pub fn crossing_vertices(
    ctx: &RegionContext,
    members: impl IntoIterator<Item = usize>,
    budget: &Budget,
) -> Result<Vec<usize>, Error> {
    let mut vertices = Vec::new();
    let mut indices = std::collections::HashMap::new();
    let mut faces = Vec::new();
    for f in members {
        budget.check()?;
        if f >= ctx.flags.hidden.faces.len() {
            return Err(Error::Invalid("Invalid intersection face"));
        }
        faces.push(
            ctx.corners(f)
                .iter()
                .map(|&v| {
                    *indices.entry(v).or_insert_with(|| {
                        vertices.push(v as usize);
                        vertices.len() - 1
                    })
                })
                .collect::<Vec<_>>(),
        );
    }
    let points = vertices.iter().map(|&v| ctx.point(v)).collect::<Vec<_>>();
    let mut found = BTreeSet::new();
    crate::band_intersection::visit(&points, &faces, budget, &|_, _| true, &mut |a, b| {
        found.extend(faces[a].iter().chain(&faces[b]).map(|&v| vertices[v]));
        true
    })?;
    Ok(found.into_iter().collect())
}

/// Why a fill that follows the selected surface could not be made from `members`, when
/// those faces already intersect each other or an unselected face in the input: the refusal
/// names the corners involved. A crossing that shaping the patch made is not one of these. `action`, when not empty, leads the message.
pub fn crossing_evidence(
    ctx: &RegionContext,
    members: &BTreeSet<usize>,
    action: &str,
    budget: &Budget,
) -> Result<Option<Problem>, Error> {
    let ctx = &unshaped(ctx)?;
    let crossed = crossing_vertices(ctx, members.iter().copied(), budget)?;
    let (message, vertices) = if crossed.is_empty() {
        let contacts = exterior_contacts(ctx, members, &[], budget)?;
        if contacts.is_empty() {
            return Ok(None);
        }
        let vertices: BTreeSet<usize> = contacts
            .keys()
            .flat_map(|pair| [pair.inside, pair.outside])
            .flat_map(|f| ctx.corners(f).iter().map(|&v| v as usize))
            .collect();
        (
            format!(
                "Selected faces already intersect unselected faces ({} face pairs). Show Problem Vertices highlights the corners involved. Enable Repair Intersections to let Topopatch adjust the starting surface.",
                contacts.len()
            ),
            vertices.into_iter().collect(),
        )
    } else {
        (
            "Faces in the selected patch already intersect. Show Problem Vertices highlights their corners. Enable Repair Intersections to let Topopatch adjust the starting surface.".to_owned(),
            crossed,
        )
    };
    let message = if action.is_empty() {
        message
    } else {
        format!("{action} {message}")
    };
    Ok(Some(Problem::Refused {
        message,
        vertices: Some(vertices),
        diagnostic: None,
    }))
}

/// Compare incident faces with every potentially overlapping sheet, including the
/// unselected side of a mirrored repair. Existing crossings elsewhere are irrelevant.
pub fn clear_nearby(
    ctx: &RegionContext,
    points: &[Point],
    affected: &[Vec<usize>],
    nearby: &BTreeSet<usize>,
    budget: &Budget,
) -> Result<bool, Problem> {
    let mut candidates = affected.to_vec();
    append_neighbors(ctx, points, &mut candidates, nearby, &[], budget)?;
    Ok(crate::band_intersection::visit(
        points,
        &candidates,
        budget,
        &|a, b| a.min(b) < affected.len(),
        &mut |_, _| false,
    )?)
}

const CONTACT_BLOCK_SIZE: usize = 128;
/// Each source face block's bounds, in face order.
pub type ContactBlocks = Vec<BlockBounds>;

fn contact_blocks<'a>(ctx: &'a RegionContext, budget: &Budget) -> Result<&'a ContactBlocks, Error> {
    if let Some(blocks) = ctx.contact_blocks.get() {
        return Ok(blocks);
    }
    use rayon::prelude::*;
    // Every composed phase is a new context, so this whole-mesh scan runs once per
    // candidate; the blocks are independent.
    let faces = ctx.flags.hidden.faces.len();
    let bounds = (0..faces.div_ceil(CONTACT_BLOCK_SIZE))
        .into_par_iter()
        .map(|block| {
            budget.check()?;
            let start = block * CONTACT_BLOCK_SIZE;
            let end = (start + CONTACT_BLOCK_SIZE).min(faces);
            let mut low = [f32::INFINITY; 3];
            let mut high = [f32::NEG_INFINITY; 3];
            for &v in (start..end).flat_map(|f| ctx.corners(f)) {
                let point = ctx.point(v as usize);
                for k in 0..3 {
                    low[k] = low[k].min(point[k]);
                    high[k] = high[k].max(point[k]);
                }
            }
            Ok(BlockBounds { low, high })
        })
        .collect::<Result<ContactBlocks, Error>>()?;
    Ok(ctx.contact_blocks.get_or_init(|| bounds))
}

pub fn append_neighbors(
    ctx: &RegionContext,
    points: &[Point],
    candidates: &mut Vec<Vec<usize>>,
    nearby: &BTreeSet<usize>,
    moved: &[Position],
    budget: &Budget,
) -> Result<Vec<usize>, Error> {
    if candidates.is_empty() {
        return Ok(Vec::new());
    }
    let mut lo = [f32::INFINITY; 3];
    let mut hi = [f32::NEG_INFINITY; 3];
    for &v in candidates.iter().flatten() {
        for k in 0..3 {
            lo[k] = lo[k].min(points[v][k]);
            hi[k] = hi[k].max(points[v][k]);
        }
    }
    let mut outside = Vec::new();
    let retained = |face: &usize| {
        !nearby.contains(face)
            && !ctx
                .contact_replacements
                .as_ref()
                .is_some_and(|replaced| replaced.contains(face))
    };
    // Only blocks with moved retained faces can exceed their source bounds.
    let mut changed = BTreeSet::new();
    for &Position { vertex, .. } in moved {
        budget.check()?;
        changed.extend(
            ctx.mesh
                .vertex_face_rows(vertex)
                .iter()
                .map(|&f| f as usize)
                .filter(retained)
                .map(|f| f / CONTACT_BLOCK_SIZE),
        );
    }
    let blocks = contact_blocks(ctx, budget)?;
    for (block, start) in (0..ctx.flags.hidden.faces.len())
        .step_by(CONTACT_BLOCK_SIZE)
        .enumerate()
    {
        budget.check()?;
        let BlockBounds { low, high } = blocks[block];
        if !changed.contains(&block) && (0..3).any(|k| low[k] > hi[k] || high[k] < lo[k]) {
            continue;
        }
        let end = (start + CONTACT_BLOCK_SIZE).min(ctx.flags.hidden.faces.len());
        for f in (start..end).filter(retained) {
            let q = ctx.corners(f);
            if (0..3).all(|k| {
                q.iter().any(|&v| points[v as usize][k] >= lo[k])
                    && q.iter().any(|&v| points[v as usize][k] <= hi[k])
            }) {
                candidates.push(q.iter().map(|&v| v as usize).collect());
                outside.push(f);
            }
        }
    }
    Ok(outside)
}

/// Where the faces to replace already touched the faces around them, before any shape was made.
pub fn source_contacts(
    ctx: &RegionContext,
    replaced: &BTreeSet<usize>,
    budget: &Budget,
) -> Result<Contacts, Error> {
    exterior_contacts(&unshaped(ctx)?, replaced, &[], budget)
}

/// Whether replacing `before` with `after`, one group of faces per copy of a mirrored fill, makes
/// the copies cross one another, or cross more than the faces they replace did in the input.
pub fn copies_cross(
    source: &RegionContext,
    before: &[Vec<usize>],
    result: &RegionContext,
    after: &[Vec<usize>],
    moved: &[Position],
    budget: &Budget,
) -> Result<bool, Error> {
    let now = copy_contact(result, after, moved, budget)?;
    if now == crate::band_intersection::Contact::default() {
        return Ok(false);
    }
    Ok(exceeds(
        now,
        copy_contact(&unshaped(source)?, before, &[], budget)?,
    ))
}

/// How much faces of different copies cross.
fn copy_contact(
    ctx: &RegionContext,
    copies: &[Vec<usize>],
    moved: &[Position],
    budget: &Budget,
) -> Result<crate::band_intersection::Contact, Error> {
    let mut total = crate::band_intersection::Contact::default();
    if copies.len() < 2 {
        return Ok(total);
    }
    let mut points = ctx.mesh.positions.as_chunks::<3>().0.to_vec();
    for &Position { vertex, point } in moved {
        points[vertex] = point;
    }
    let mut owners = Vec::new();
    let mut faces: Vec<Vec<usize>> = Vec::new();
    for (copy, rows) in copies.iter().enumerate() {
        for &f in rows {
            owners.push(copy);
            faces.push(ctx.corners(f).iter().map(|&v| v as usize).collect());
        }
    }
    crate::band_intersection::visit_contacts(
        &points,
        &faces,
        budget,
        &|a, b| owners[a] != owners[b],
        &mut |_, _, measure| total += measure,
    )?;
    Ok(total)
}

/// Whether `new` crosses or overlaps by more than rounding beyond `old`.
fn exceeds(new: crate::band_intersection::Contact, old: crate::band_intersection::Contact) -> bool {
    let greater = |new: f64, old: f64| new > old * (1. + 1e-5);
    greater(new.crossing, old.crossing) || greater(new.overlap, old.overlap)
}

/// The input as it was before any shape was made.
fn unshaped(ctx: &RegionContext) -> Result<RegionContext, Error> {
    match &ctx.unmoved {
        Some(positions) => ctx.with_mesh(&crate::mesh_input::MeshInput {
            positions: positions.clone(),
            topology: ctx.mesh.topology.clone(),
        }),
        None => Ok(ctx.shared()),
    }
}

pub fn exterior_contacts(
    ctx: &RegionContext,
    active: &BTreeSet<usize>,
    moved: &[Position],
    budget: &Budget,
) -> Result<Contacts, Error> {
    let original = ctx.mesh.positions.as_chunks::<3>().0;
    let mut changed;
    let points = if moved.is_empty() {
        original
    } else {
        ctx.mesh.prepare_neighborhood(&|| budget.check())?;
        changed = original.to_vec();
        for &Position {
            vertex: v,
            point: p,
        } in moved
        {
            changed[v] = p;
        }
        &changed
    };
    let mut faces: Vec<_> = active
        .iter()
        .map(|&f| ctx.corners(f).iter().map(|&v| v as usize).collect())
        .collect();
    let outside = append_neighbors(ctx, points, &mut faces, active, moved, budget)?;
    let active: Vec<_> = active.iter().copied().collect();
    Ok(
        crossed_outside(points, &faces, &outside, active.len(), budget)?
            .into_iter()
            .map(|(pair, measure)| {
                let inside = active[pair.inside];
                (FacePair { inside, ..pair }, measure)
            })
            .collect(),
    )
}

fn crossed_outside(
    points: &[Point],
    faces: &[Vec<usize>],
    outside: &[usize],
    count: usize,
    budget: &Budget,
) -> Result<Contacts, Error> {
    let mut crossed = Contacts::new();
    crate::band_intersection::visit_contacts(
        points,
        faces,
        budget,
        &|a, b| (a < count) != (b < count),
        &mut |a, b, measure| {
            *crossed
                .entry(FacePair {
                    inside: a.min(b),
                    outside: outside[a.max(b) - count],
                })
                .or_default() += measure;
        },
    )?;
    Ok(crossed)
}

/// The width of a fitted source face when `count` faces cover `faces` (the surface rows'
/// `fitted_face_width`), which a crossing relaxation offsets corners by fractions of.
pub type FaceWidth = fn(&RegionContext, &BTreeSet<usize>, usize, &Budget) -> Result<f64, Error>;

impl LayoutBoundary<'_> {
    pub fn clear(
        self,
        points: &[Point],
        faces: &[Vec<usize>],
        budget: &Budget,
    ) -> Result<bool, Error> {
        Ok(self.crossings(points, faces, budget)?.is_empty())
    }

    #[allow(clippy::too_many_arguments)]
    pub fn join(
        self,
        points: &mut [crate::Point64],
        faces: &mut Vec<Vec<usize>>,
        slots: &[i32],
        masks: &[u8],
        maps: &[Vec<usize>],
        budget: &Budget,
        face_width: FaceWidth,
    ) -> Result<bool, Error> {
        let current: Vec<_> = points.iter().map(|p| p.map(|x| x as f32)).collect();
        let exterior = self.crossings(&current, faces, budget)?;
        let mut crossed = exterior.clone();
        let mut internal = BTreeSet::new();
        crate::band_intersection::visit(&current, faces, budget, &|_, _| true, &mut |a, b| {
            crossed.extend([a, b]);
            internal.insert(crate::vector::edge(a, b));
            true
        })?;
        if crossed.is_empty() {
            return Ok(true);
        }
        if crate::budget::tracing() {
            eprintln!(
                "joined fill faces={} exterior contacts on {} generated faces, internal pairs={}",
                faces.len(),
                exterior.len(),
                internal.len()
            );
        }
        if maps.len() > 1 {
            return Ok(false);
        }
        let mirror = maps.first().map(Vec::as_slice);
        if let Some(relaxed) = self.relax_crossing(
            &current, faces, slots, masks, maps, &crossed, &exterior, &internal, budget, face_width,
        )? {
            for (i, p) in relaxed
                .into_iter()
                .enumerate()
                .filter(|&(i, p)| p != current[i])
            {
                points[i] = p.map(f64::from);
            }
            return Ok(true);
        }
        join_material(self, &current, faces, slots, mirror, &crossed, budget)
    }

    pub fn crossings(
        self,
        points: &[Point],
        faces: &[Vec<usize>],
        budget: &Budget,
    ) -> Result<BTreeSet<usize>, Error> {
        let crossed = layout_contacts(self.source, self.rim, self.replaced, points, faces, budget)?;
        if crossed.is_empty() {
            return Ok(BTreeSet::new());
        }
        if self.baseline.get().is_none() {
            let _ = self
                .baseline
                .set(source_contacts(self.source, self.replaced, budget)?);
        }
        Ok(worsened(
            self.baseline.get().unwrap(),
            &crossed,
            &Fate::Kept,
        ))
    }

    /// Try a small normal offset on generated corners of the crossed faces.
    /// The fixed rim and material curves keep their original coordinates.
    #[allow(clippy::too_many_arguments)]
    fn relax_crossing(
        self,
        points: &[Point],
        faces: &[Vec<usize>],
        slots: &[i32],
        masks: &[u8],
        maps: &[Vec<usize>],
        crossed: &BTreeSet<usize>,
        exterior: &BTreeSet<usize>,
        internal: &BTreeSet<(usize, usize)>,
        budget: &Budget,
        face_width: FaceWidth,
    ) -> Result<Option<Vec<Point>>, Error> {
        let mirror = maps.first();
        let mut seed: BTreeSet<_> = crossed
            .iter()
            .flat_map(|&i| &faces[i])
            .copied()
            .filter(|&v| v >= self.rim.len())
            .collect();
        if let Some(map) = mirror {
            seed.extend(
                seed.iter()
                    .map(|&v| map[v])
                    .filter(|&v| v >= self.rim.len())
                    .collect::<Vec<_>>(),
            );
        }
        let mut materials: BTreeMap<_, _> = seed.iter().map(|&v| (v, BTreeSet::new())).collect();
        for (face, &slot) in faces.iter().zip(slots) {
            budget.check()?;
            for &v in face {
                if let Some(labels) = materials.get_mut(&v) {
                    labels.insert(slot);
                }
            }
        }
        let free = |v: usize| materials.get(&v).is_some_and(|labels| labels.len() == 1);
        let moving: BTreeSet<_> = seed
            .into_iter()
            .filter(|&v| free(v))
            .filter(|&v| mirror.is_none_or(|map| free(map[v])))
            .collect();
        if exterior
            .iter()
            .any(|&f| faces[f].iter().all(|v| !moving.contains(v)))
        {
            return Ok(None);
        }
        let unit = |n: [f64; 3]| {
            let len = crate::vector::dot(n, n).sqrt();
            n.map(|x| if len > 0. { x / len } else { 0. })
        };
        let mut normals = std::collections::BTreeMap::new();
        let mut touched = Vec::new();
        for f in faces
            .iter()
            .filter(|f| f.iter().any(|v| moving.contains(v)))
        {
            budget.check()?;
            let n = unit(normal(points, f));
            touched.push((f, n));
            for &v in f.iter().filter(|v| moving.contains(v)) {
                let sum = normals.entry(v).or_insert([0.; 3]);
                for k in 0..3 {
                    sum[k] += n[k];
                }
            }
        }
        let directions: Vec<_> = normals.into_iter().map(|(v, n)| (v, unit(n))).collect();
        let mut separating = BTreeMap::<_, [f64; 3]>::new();
        for &(a, b) in internal {
            budget.check()?;
            let center = |face: usize| {
                crate::vector::mean(faces[face].iter().map(|&v| points[v])).map(f64::from)
            };
            let delta = crate::vector::sub(center(a), center(b));
            for (f, direction) in [(a, delta), (b, delta.map(|x| -x))] {
                let n = unit(normal(points, &faces[f]));
                let sign = crate::vector::dot(n, direction).signum();
                for &v in faces[f].iter().filter(|v| moving.contains(v)) {
                    let total = separating.entry(v).or_default();
                    for axis in 0..3 {
                        total[axis] += sign * n[axis];
                    }
                }
            }
        }
        let separating: Vec<_> = directions
            .iter()
            .map(|&(v, n)| (v, separating.get(&v).copied().map_or(n, unit)))
            .collect();
        let width = face_width(self.source, self.replaced, faces.len(), budget)?;
        let mut proposed = points.to_vec();
        for fraction in [0.0125, 0.025, 0.05, 0.1, 0.2, 0.4] {
            for (distance, directions) in [
                (fraction * width, &directions),
                (-fraction * width, &directions),
                (fraction * width, &separating),
                (-fraction * width, &separating),
            ]
            .into_iter()
            .take(if internal.is_empty() { 2 } else { 4 })
            {
                budget.check()?;
                for &(v, n) in directions {
                    proposed[v] =
                        std::array::from_fn(|k| (f64::from(points[v][k]) + distance * n[k]) as f32);
                }
                if touched.iter().any(|(face, n)| {
                    !crate::face_checks::valid_indexed(&proposed, face)
                        || crate::vector::dot(*n, normal(&proposed, face)) <= 0.
                }) {
                    continue;
                }
                if self.clear(&proposed, faces, budget)?
                    && crate::band_intersection::valid(&proposed, faces, budget)?
                    && crate::reflection::same_spatial_maps(
                        &proposed,
                        masks,
                        maps,
                        crate::reflection::MIRROR_DISTANCE,
                        budget,
                    )?
                {
                    return Ok(Some(proposed));
                }
            }
        }
        Ok(None)
    }
}

pub fn layout_clear(
    ctx: &RegionContext,
    ring: &[usize],
    replaced: &BTreeSet<usize>,
    layout_points: &[Point],
    layout_faces: &[Vec<usize>],
    budget: &Budget,
) -> Result<bool, Error> {
    LayoutBoundary {
        source: ctx,
        rim: ring,
        replaced,
        baseline: &ctx.row_cache.contact_baseline(replaced),
    }
    .clear(layout_points, layout_faces, budget)
}

fn layout_contacts(
    ctx: &RegionContext,
    ring: &[usize],
    replaced: &BTreeSet<usize>,
    layout_points: &[Point],
    layout_faces: &[Vec<usize>],
    budget: &Budget,
) -> Result<Contacts, Error> {
    let mut points: Vec<_> = (0..ctx.flags.hidden.vertices.len())
        .map(|v| ctx.point(v))
        .collect();
    let offset = points.len();
    points.extend_from_slice(&layout_points[ring.len()..]);
    let mut faces: Vec<Vec<_>> = layout_faces
        .iter()
        .map(|face| {
            face.iter()
                .map(|&v| {
                    if v < ring.len() {
                        ring[v]
                    } else {
                        offset + v - ring.len()
                    }
                })
                .collect()
        })
        .collect();
    let count = faces.len();
    let outside = append_neighbors(ctx, &points, &mut faces, replaced, &[], budget)?;
    crossed_outside(&points, &faces, &outside, count, budget)
}

/// Rotate the common edge of crossed quads within a material domain, keeping its curves,
/// all coordinates and the face count. Each reflected copy uses the same rotation.
pub fn join_material(
    exterior: LayoutBoundary<'_>,
    points: &[Point],
    faces: &mut Vec<Vec<usize>>,
    slots: &[i32],
    mirror: Option<&[usize]>,
    crossed: &BTreeSet<usize>,
    budget: &Budget,
) -> Result<bool, Error> {
    /// Faces crossing the exterior, and pairs of layout faces crossing each other.
    struct Crossings {
        outside: BTreeSet<usize>,
        internal: BTreeSet<(usize, usize)>,
    }
    let contacts = |rows: &[Vec<usize>]| -> Result<Crossings, Error> {
        let outside = exterior.crossings(points, rows, budget)?;
        let mut internal = BTreeSet::new();
        crate::band_intersection::visit(points, rows, budget, &|_, _| true, &mut |a, b| {
            internal.insert(crate::vector::edge(a, b));
            true
        })?;
        Ok(Crossings { outside, internal })
    };
    let mut trial = faces.clone();
    let Crossings {
        mut outside,
        mut internal,
    } = contacts(&trial)?;
    let mut crossed = crossed.clone();
    while !outside.is_empty() || !internal.is_empty() {
        let mut admit = |rows: &[Vec<usize>]| {
            let Crossings {
                outside: new_outside,
                internal: new_internal,
            } = contacts(rows)?;
            let improved = new_outside.len() + new_internal.len() < outside.len() + internal.len()
                && new_outside.is_subset(&outside)
                && new_internal.is_subset(&internal);
            if improved {
                outside = new_outside;
                internal = new_internal;
            }
            Ok(improved)
        };
        if !rotate_material(
            points, &mut trial, slots, mirror, &crossed, budget, &mut admit,
        )? {
            return Ok(false);
        }
        crossed = outside
            .iter()
            .copied()
            .chain(internal.iter().flat_map(|&(a, b)| [a, b]))
            .collect();
    }
    *faces = trial;
    Ok(true)
}

/// Apply the first shared-edge rotation among `eligible` quads that leaves the layout
/// free of exterior and internal crossings. Unlike `join_material`, this changes the
/// connectivity of a layout that is already clear.
pub fn rotate_clear(
    exterior: LayoutBoundary<'_>,
    points: &[Point],
    faces: &mut Vec<Vec<usize>>,
    slots: &[i32],
    mirror: Option<&[usize]>,
    eligible: &BTreeSet<usize>,
    budget: &Budget,
) -> Result<bool, Error> {
    let mut admit = |rows: &[Vec<usize>]| {
        Ok(exterior.clear(points, rows, budget)?
            && crate::band_intersection::valid(points, rows, budget)?)
    };
    rotate_material(points, faces, slots, mirror, eligible, budget, &mut admit)
}

/// Decides whether a rotated face list may replace the current one.
type FaceAdmission<'a> = dyn FnMut(&[Vec<usize>]) -> Result<bool, Error> + 'a;

pub fn rotate_material(
    points: &[Point],
    faces: &mut Vec<Vec<usize>>,
    slots: &[i32],
    mirror: Option<&[usize]>,
    crossed: &BTreeSet<usize>,
    budget: &Budget,
    admit: &mut FaceAdmission<'_>,
) -> Result<bool, Error> {
    let mut owners = std::collections::HashMap::<_, Vec<usize>>::new();
    let mut keys = std::collections::HashMap::new();
    let key = |mut cycle: Vec<usize>| {
        cycle.sort_unstable();
        cycle
    };
    for (i, face) in faces.iter().enumerate() {
        budget.check()?;
        if mirror.is_some() {
            keys.insert(key(face.clone()), i);
        }
        for (&a, &b) in face.iter().zip(face.iter().cycle().skip(1)) {
            owners.entry(crate::vector::edge(a, b)).or_default().push(i);
        }
    }
    for &i in crossed {
        let a = &faces[i];
        for (j, (&u, &v)) in a.iter().zip(a.iter().cycle().skip(1)).enumerate() {
            budget.check()?;
            let alongside = &owners[&crate::vector::edge(u, v)];
            if alongside.len() != 2 {
                continue;
            }
            let other = alongside[usize::from(alongside[0] == i)];
            if (other <= i && crossed.contains(&other)) || slots[i] != slots[other] {
                continue;
            }
            let Some(choices) = quad_edge_rotations(a, &faces[other], j) else {
                continue;
            };
            for pair in choices {
                let (a, b) = (pair[0][0], pair[0][3]);
                if owners.contains_key(&crate::vector::edge(a, b)) {
                    continue;
                }
                let Some(pair) =
                    crate::validation::checked_faces_owned(points, pair.into(), None, budget)?
                else {
                    continue;
                };
                let mut trial = faces.clone();
                if let Some(map) = mirror {
                    let image = |face: &[usize]| key(face.iter().map(|&v| map[v]).collect());
                    let (p, q) = (keys[&image(&faces[i])], keys[&image(&faces[other])]);
                    if [i, other].contains(&p)
                        || [i, other].contains(&q)
                        || slots[p] != slots[i]
                        || slots[q] != slots[i]
                        || owners.contains_key(&crate::vector::edge(map[a], map[b]))
                    {
                        continue;
                    }
                    let reflected = |face: &[usize]| {
                        std::iter::once(map[face[0]])
                            .chain(face[1..].iter().rev().map(|&v| map[v]))
                            .collect()
                    };
                    trial[p] = reflected(&pair[0]);
                    trial[q] = reflected(&pair[1]);
                    if !crate::face_checks::valid_indexed(points, &trial[p])
                        || !crate::face_checks::valid_indexed(points, &trial[q])
                    {
                        continue;
                    }
                }
                for (row, cycle) in [i, other].into_iter().zip(pair) {
                    trial[row] = cycle;
                }
                if admit(&trial)? {
                    *faces = trial;
                    return Ok(true);
                }
            }
        }
    }
    Ok(false)
}

/// Include related faces when choosing a different diagonal in a mirrored patch.
pub fn mirrored_faces(
    ctx: &RegionContext,
    active: &BTreeSet<usize>,
    faces: &mut BTreeSet<usize>,
    captured: &crate::source_constraints::Maps,
    band: bool,
    budget: &Budget,
) -> Result<bool, Problem> {
    if captured.is_empty() {
        return Ok(true);
    }
    let mut vertices: Vec<_> = active
        .iter()
        .flat_map(|&f| ctx.corners(f))
        .map(|&v| v as usize)
        .collect::<BTreeSet<_>>()
        .into_iter()
        .collect();
    let origin = ctx
        .origin
        .as_ref()
        .ok_or(Error::Invalid("The filled faces have no composition"))?;
    // Source vertices first: they are the rims the captured pairs cover.
    vertices.sort_by_key(|&v| origin.originals.get(v) == Provenance::Created);
    let rim = vertices.partition_point(|&v| origin.originals.get(v) != Provenance::Created);
    let indices: std::collections::HashMap<_, _> =
        vertices.iter().enumerate().map(|(i, &v)| (v, i)).collect();
    let active: Vec<_> = active.iter().copied().collect();
    let polygons: Vec<Vec<_>> = active
        .iter()
        .map(|&f| {
            ctx.corners(f)
                .iter()
                .map(|&v| indices[&(v as usize)])
                .collect()
        })
        .collect();
    let maps = if band {
        // A band keeps its rim positions, so its captured pairs decide the partners.
        let axes: Vec<_> = captured
            .iter()
            .map(|crate::region_context::AxisMap { axis, .. }| *axis)
            .collect();
        band_partners(
            origin,
            captured,
            &axes,
            &vertices[..rim],
            &indices,
            &polygons,
            budget,
        )?
    } else {
        let points: Vec<_> = vertices
            .iter()
            .map(|&v| ctx.point(v).map(f64::from))
            .collect();
        let masks: Vec<_> = captured
            .iter()
            .map(|crate::region_context::AxisMap { axis, .. }| 1u8 << axis)
            .collect();
        crate::reflection::maps(
            &points,
            &polygons,
            &masks,
            crate::reflection::MIRROR_DISTANCE,
            budget.remaining(),
        )?
    };
    let Some(maps) = maps else {
        return Ok(false);
    };
    let key = |mut face: Vec<usize>| {
        face.sort_unstable();
        face
    };
    let indexed: std::collections::HashMap<_, _> = polygons
        .iter()
        .enumerate()
        .map(|(i, p)| (key(p.clone()), i))
        .collect();
    let mut targets: Vec<_> = active
        .iter()
        .enumerate()
        .filter_map(|(i, f)| faces.contains(f).then_some(i))
        .collect();
    let mut current = 0;
    while let Some(&i) = targets.get(current) {
        budget.check()?;
        for map in &maps {
            let other = indexed[&key(polygons[i].iter().map(|&v| map[v]).collect())];
            if faces.insert(active[other]) {
                targets.push(other);
            }
        }
        current += 1;
    }
    Ok(true)
}

pub fn check_changed_faces(
    ctx: &RegionContext,
    active: &BTreeSet<usize>,
    changed: &BTreeSet<usize>,
    moved: &[Position],
    budget: &Budget,
) -> Result<bool, Error> {
    let mut points: Vec<_> = (0..ctx.flags.hidden.vertices.len())
        .map(|v| ctx.point(v))
        .collect();
    for &Position {
        vertex: v,
        point: p,
    } in moved
    {
        points[v] = p;
    }
    let faces: Vec<_> = changed
        .iter()
        .chain(active.difference(changed))
        .map(|&f| ctx.corners(f).iter().map(|&v| v as usize).collect())
        .collect();
    crate::band_intersection::visit(
        &points,
        &faces,
        budget,
        &|a, b| a.min(b) < changed.len(),
        &mut |_, _| false,
    )
}

pub fn validate(ctx: &RegionContext, moved: &[Position], budget: &Budget) -> Result<bool, Problem> {
    ctx.prepare(budget)?;
    let mut points: Vec<_> = (0..ctx.flags.hidden.vertices.len())
        .map(|v| ctx.point(v))
        .collect();
    let mut nearby = BTreeSet::new();
    for &Position {
        vertex: v,
        point: p,
    } in moved
    {
        budget.check()?;
        if v >= points.len() || p.iter().any(|x| !x.is_finite()) {
            return Err(Problem::message("Invalid source repair coordinates."));
        }
        points[v] = p;
        nearby.extend(ctx.mesh.vertex_face_rows(v).iter().map(|&f| f as usize));
    }
    let faces: Vec<Vec<usize>> = nearby
        .iter()
        .map(|&f| ctx.corners(f).iter().map(|&v| v as usize).collect())
        .collect();
    if faces
        .iter()
        .any(|q| !crate::face_checks::valid_indexed(&points, q))
    {
        return Ok(false);
    }
    clear_nearby(ctx, &points, &faces, &nearby, budget)
}

pub fn normal(points: &[Point], face: &[usize]) -> [f64; 3] {
    let origin = points[face[0]].map(f64::from);
    let mut result = [0.; 3];
    for i in 0..face.len() {
        let a = points[face[i]].map(f64::from);
        let b = points[face[(i + 1) % face.len()]].map(f64::from);
        let a: [f64; 3] = std::array::from_fn(|k| a[k] - origin[k]);
        let b: [f64; 3] = std::array::from_fn(|k| b[k] - origin[k]);
        for k in 0..3 {
            result[k] += a[(k + 1) % 3] * b[(k + 2) % 3] - a[(k + 2) % 3] * b[(k + 1) % 3];
        }
    }
    result
}

/// The two other ways to divide a six-edge boundary into two quads.
pub fn quad_edge_rotations(
    face: &[usize],
    other: &[usize],
    j: usize,
) -> Option<[[Vec<usize>; 2]; 2]> {
    let ring = quad_pair_rim(face, other, j)?;
    Some([1, 2].map(|r| {
        let v = |n: usize| ring[(r + n) % 6];
        [vec![v(0), v(1), v(2), v(3)], vec![v(3), v(4), v(5), v(0)]]
    }))
}

pub fn quad_pair_rim(face: &[usize], other: &[usize], j: usize) -> Option<[usize; 6]> {
    if face.len() != 4 || other.len() != 4 {
        return None;
    }
    let (a, b) = (face[j], face[(j + 1) % 4]);
    let h = (0..4).find(|&h| other[h] == b && other[(h + 1) % 4] == a)?;
    let ring = [
        b,
        face[(j + 2) % 4],
        face[(j + 3) % 4],
        a,
        other[(h + 2) % 4],
        other[(h + 3) % 4],
    ];
    if ring.iter().collect::<BTreeSet<_>>().len() != 6 {
        return None;
    }
    Some(ring)
}

/// Every vertex's partner in a composed band, from the captured pairs of its source rims
/// extended through its faces. `index` numbers the vertices from 0, the `rim` first.
/// `None` when the faces do not keep the pairing.
pub fn band_partners(
    origin: &crate::region_context::Origin,
    maps: &crate::source_constraints::Maps,
    axes: &[usize],
    rim: &[usize],
    index: &HashMap<usize, usize>,
    faces: &[Vec<usize>],
    budget: &Budget,
) -> Result<Option<Vec<Vec<usize>>>, Problem> {
    let mut partners = Vec::new();
    for &axis in axes {
        let crate::region_context::AxisMap { map, .. } = maps
            .iter()
            .find(|m| m.axis == axis)
            .ok_or(Error::Invalid("Missing captured band axis"))?;
        let mut local = Vec::with_capacity(rim.len());
        for &v in rim {
            let original = origin
                .originals
                .get(v)
                .source()
                .ok_or(Error::Invalid(crate::region_context::KEPT_ROW))?;
            let Mirrored::Partner(other) = map.get(original) else {
                return Err(Problem::SourceReflection(original));
            };
            let target = origin
                .vertices
                .get(other)
                .kept()
                .ok_or(Error::Invalid(crate::region_context::KEPT_ROW))?;
            local.push(
                *index
                    .get(&target)
                    .ok_or(Error::Invalid("Mirror partner outside composed band"))?,
            );
        }
        match crate::reflection::extend_cycles(
            &local,
            index.len(),
            faces,
            Some(budget),
            Some(1 << axis),
        ) {
            Ok(Some(row)) => partners.push(row),
            Ok(None) | Err(Error::Solve { .. }) => return Ok(None),
            Err(e) => return Err(e.into()),
        }
    }
    Ok(Some(partners))
}
