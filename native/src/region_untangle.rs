// SPDX-License-Identifier: CC0-1.0
use super::{Problem, RegionContext};
use crate::{Point, budget::Budget, errors::Error, vector::mean};
use std::collections::{BTreeMap, BTreeSet};
use std::sync::OnceLock;

pub(crate) type Contacts = BTreeMap<(usize, usize), crate::band_intersection::Contact>;

/// Compare total intersection length and coplanar area on each retained face.
pub(crate) fn worsened(
    before: &Contacts,
    after: &Contacts,
    map_row: impl Fn(usize) -> usize,
) -> BTreeSet<usize> {
    worsened_pairs(before, after, map_row)
        .map(|(inside, _)| inside)
        .collect()
}

pub(crate) fn worsened_pairs<'a>(
    before: &Contacts,
    after: &'a Contacts,
    map_row: impl Fn(usize) -> usize,
) -> impl Iterator<Item = (usize, usize)> + 'a {
    fn totals(
        contacts: &Contacts,
        map_row: impl Fn(usize) -> usize,
    ) -> BTreeMap<usize, crate::band_intersection::Contact> {
        let mut totals = BTreeMap::<usize, [f64; 2]>::new();
        for (&(_, outside), &[length, area]) in contacts {
            let sum = totals.entry(map_row(outside)).or_default();
            sum[0] += length;
            sum[1] += area;
        }
        totals
    }
    let before = totals(before, map_row);
    let greater = |new: f64, old: f64| new > old * (1. + 1e-5);
    let worse: BTreeSet<_> = totals(after, |row| row)
        .into_iter()
        .filter_map(|(row, [length, area])| {
            before
                .get(&row)
                .is_none_or(|&[old_length, old_area]| {
                    greater(length, old_length) || greater(area, old_area)
                })
                .then_some(row)
        })
        .collect();
    after
        .keys()
        .copied()
        .filter(move |&(_, outside)| worse.contains(&outside))
}

/// The corners of the `members` faces that intersect one another.
pub(crate) fn crossing_vertices(
    ctx: &RegionContext,
    members: impl IntoIterator<Item = usize>,
    budget: &Budget,
) -> Result<Vec<usize>, Error> {
    let mut vertices = Vec::new();
    let mut indices = std::collections::HashMap::new();
    let mut faces = Vec::new();
    for f in members {
        budget.check()?;
        if f >= ctx.flags.hidden_faces.len() {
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
    crate::band_intersection::visit(
        &points,
        &faces,
        budget,
        |_, _| true,
        |a, b| {
            found.extend(faces[a].iter().chain(&faces[b]).map(|&v| vertices[v]));
            true
        },
    )?;
    Ok(found.into_iter().collect())
}

/// Why a fill that follows the selected surface could not be made from `members`, when
/// those faces already intersect each other or an unselected face: the refusal names the
/// corners involved. `action`, when not empty, leads the message.
pub(crate) fn crossing_evidence(
    ctx: &RegionContext,
    members: &BTreeSet<usize>,
    action: &str,
    budget: &Budget,
) -> Result<Option<Problem>, Error> {
    let crossed = crossing_vertices(ctx, members.iter().copied(), budget)?;
    let (message, vertices) = if crossed.is_empty() {
        let contacts = exterior_contacts(ctx, members, &[], budget)?;
        if contacts.is_empty() {
            return Ok(None);
        }
        let vertices: BTreeSet<usize> = contacts
            .keys()
            .flat_map(|&(a, b)| [a, b])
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
    Ok(Some(Problem::Refused(message, Some(vertices), None)))
}

/// Fit against the mesh neighborhood, including faces outside the selected rim.
/// Only a validated coordinate placement leaves this function.
pub(super) fn smooth(
    ctx: &RegionContext,
    members: &[usize],
    budget: &Budget,
) -> Result<Vec<(usize, Point)>, Problem> {
    ctx.prepare(budget)?;
    let mut polygons = Vec::new();
    for &f in members {
        budget.check()?;
        if f >= ctx.flags.hidden_faces.len() {
            return Err(Problem::message("Invalid repair face."));
        }
        let q: Vec<_> = ctx.corners(f).iter().map(|&v| v as usize).collect();
        polygons.push(q);
    }
    let original: Vec<_> = (0..ctx.flags.hidden_vertices.len())
        .map(|v| ctx.point(v))
        .collect();
    let count = polygons.len();
    let members = members.iter().copied().collect();
    append_neighbors(ctx, &original, &mut polygons, &members, &[], budget)?;
    let mut crossed = BTreeSet::new();
    for polygon in &polygons[..count] {
        budget.check()?;
        if !crate::face_checks::valid_indexed(&original, polygon) {
            crossed.extend(polygon.iter().copied());
        }
    }
    crate::band_intersection::visit(
        &original,
        &polygons,
        budget,
        |a, b| a.min(b) < count,
        |a, b| {
            crossed.extend(polygons[a].iter().chain(&polygons[b]).copied());
            true
        },
    )?;
    if crossed.is_empty() {
        return Ok(Vec::new());
    }
    let adjacent = |v: usize| {
        ctx.mesh.vertex_edge_rows(v).iter().map(move |&e| {
            let [a, b] = ctx.ends(e as usize);
            if a == v { b } else { a }
        })
    };
    let mut bands = Vec::new();
    let mut anchors = Vec::new();
    let mut unseen = crossed.clone();
    while let Some(start) = unseen.pop_first() {
        let mut pending = vec![start];
        let mut group = BTreeSet::from([start]);
        while let Some(v) = pending.pop() {
            for u in adjacent(v) {
                if unseen.remove(&u) {
                    group.insert(u);
                    pending.push(u);
                }
            }
        }
        let median: Point = std::array::from_fn(|k| {
            let mut axis: Vec<_> = group.iter().map(|&v| original[v][k]).collect();
            axis.sort_unstable_by(f32::total_cmp);
            0.5 * axis[(axis.len() - 1) / 2] + 0.5 * axis[axis.len() / 2]
        });
        anchors.extend(group.iter().map(|&v| (v, median)));
        let mut rings = vec![group];
        for _ in 0..5 {
            budget.check()?;
            let last = rings.last().unwrap();
            let mut next = last.clone();
            next.extend(last.iter().flat_map(|&v| adjacent(v)));
            if &next == last {
                break;
            }
            rings.push(next);
        }
        bands.push(rings);
    }
    // Diffusion is a convex combination of positions in the maximal incident
    // neighborhood and anchors within it. Only overlapping bounds can interact.
    let mut bounds = Vec::with_capacity(bands.len());
    for rings in &bands {
        let outer = rings.last().unwrap();
        let mut lo = [f32::INFINITY; 3];
        let mut hi = [f32::NEG_INFINITY; 3];
        let incident = outer.iter().flat_map(|&v| ctx.mesh.vertex_face_rows(v));
        let vertices = outer
            .iter()
            .copied()
            .chain(incident.flat_map(|&f| ctx.corners(f as usize).iter().map(|&v| v as usize)));
        for v in vertices {
            budget.check()?;
            for k in 0..3 {
                lo[k] = lo[k].min(original[v][k]);
                hi[k] = hi[k].max(original[v][k]);
            }
        }
        bounds.push((lo, hi));
    }
    let mut pending: BTreeSet<_> = (0..bands.len()).collect();
    let mut repairs = Vec::new();
    let mut groups = 0;
    while let Some(seed) = pending.pop_first() {
        let mut component = vec![seed];
        let mut cursor = 0;
        while cursor < component.len() {
            budget.check()?;
            let (lo, hi) = bounds[component[cursor]];
            pending.retain(|&j| {
                let (other_lo, other_hi) = bounds[j];
                let overlap = (0..3).all(|k| lo[k] <= other_hi[k] && other_lo[k] <= hi[k]);
                if overlap {
                    component.push(j);
                }
                !overlap
            });
            cursor += 1;
        }
        component.sort_unstable();
        let mut local: Vec<_> = component.iter().map(|&i| bands[i].clone()).collect();
        let Some(result) = fit_bands(ctx, &original, &mut local, &anchors, budget)? else {
            return Err(Problem::vertices(
                "Topopatch could not move the affected faces into a usable shape. Show Problem Vertices marks their corners.",
                local.iter().flat_map(|rings| rings[0].iter().copied()),
            ));
        };
        repairs.extend(result);
        groups += 1;
    }
    if groups > 1 && !validate(ctx, &repairs, budget)? {
        if let Some(result) = fit_bands(ctx, &original, &mut bands, &anchors, budget)? {
            return Ok(result);
        }
        return Err(Problem::vertices(
            "The combined repair still intersects or collapses a face.",
            crossed,
        ));
    }
    Ok(repairs)
}

fn fit_bands(
    ctx: &RegionContext,
    original: &[Point],
    bands: &mut [Vec<BTreeSet<usize>>],
    anchors: &[(usize, Point)],
    budget: &Budget,
) -> Result<Option<Vec<(usize, Point)>>, Problem> {
    let adjacent = |v: usize| {
        ctx.mesh.vertex_edge_rows(v).iter().map(move |&e| {
            let [a, b] = ctx.ends(e as usize);
            if a == v { b } else { a }
        })
    };
    let footprint = |bands: &[Vec<BTreeSet<usize>>], widths: &[usize]| -> BTreeSet<usize> {
        bands
            .iter()
            .zip(widths)
            .flat_map(|(rings, &w)| rings[w].iter().copied())
            .collect()
    };
    let zero = vec![0; bands.len()];
    let mut queue = BTreeSet::from([(footprint(bands, &zero).len(), zero.clone())]);
    let mut seen = BTreeSet::from([zero]);
    let mut exhausted = vec![false; bands.len()];
    let mut hidden_contact = None;
    while let Some((_, widths)) = queue.pop_first() {
        budget.check()?;
        let mut moving = footprint(bands, &widths);
        match ctx.require_visible(moving.iter().copied(), budget) {
            Ok(()) => {}
            Err(error @ Problem::Refused(..)) => {
                // Widening this combination cannot remove the hidden contact.
                hidden_contact = Some(error);
                continue;
            }
            Err(error) => return Err(error),
        }
        moving.retain(|&v| {
            ctx.mesh
                .vertex_edge_rows(v)
                .iter()
                .all(|&e| (1..=2).contains(&ctx.linked(e as usize).len()))
        });
        if !moving.is_empty() {
            let nearby: BTreeSet<_> = moving
                .iter()
                .flat_map(|&v| ctx.mesh.vertex_face_rows(v).iter().map(|&f| f as usize))
                .collect();
            let affected: Vec<Vec<usize>> = nearby
                .iter()
                .map(|&f| ctx.corners(f).iter().map(|&v| v as usize).collect())
                .collect();
            let mut winner = None;
            let mut least = f32::INFINITY;
            for weight in [0.25, 0.] {
                let mut points = original.to_vec();
                for &(v, center) in anchors {
                    if moving.contains(&v) {
                        points[v] = std::array::from_fn(|k| {
                            original[v][k] + weight * (center[k] - original[v][k])
                        });
                    }
                }
                let mut next = points.clone();
                for step in 1..=64 {
                    budget.check()?;
                    for &v in &moving {
                        let center = mean(adjacent(v).map(|u| points[u]));
                        next[v] = std::array::from_fn(|k| 0.5 * (points[v][k] + center[k]));
                    }
                    std::mem::swap(&mut points, &mut next);
                    if step % 4 != 0
                        || affected
                            .iter()
                            .any(|f| !crate::face_checks::valid_indexed(&points, f))
                        || !crate::band_intersection::valid(&points, &affected, budget)?
                    {
                        continue;
                    }
                    if clear_nearby(ctx, &points, &affected, &nearby, budget)? {
                        let peak = moving
                            .iter()
                            .map(|&v| {
                                (0..3)
                                    .map(|k| (points[v][k] - original[v][k]).powi(2))
                                    .sum::<f32>()
                            })
                            .fold(0., f32::max);
                        if peak < least {
                            least = peak;
                            winner = Some(
                                moving
                                    .iter()
                                    .filter(|&&v| points[v] != original[v])
                                    .map(|&v| (v, points[v]))
                                    .collect(),
                            );
                        }
                        break;
                    }
                }
            }
            if let Some(result) = winner {
                return Ok(Some(result));
            }
        }
        for (i, &w) in widths.iter().enumerate() {
            if w + 1 == bands[i].len() && !exhausted[i] {
                let last = &bands[i][w];
                let mut expanded = last.clone();
                let previous = w.checked_sub(1).map(|row| &bands[i][row]);
                let frontier = last
                    .iter()
                    .filter(|v| previous.is_none_or(|set| !set.contains(v)));
                for &v in frontier {
                    budget.check()?;
                    expanded.extend(adjacent(v));
                }
                if expanded == *last {
                    exhausted[i] = true;
                } else {
                    bands[i].push(expanded);
                }
            }
            if w + 1 < bands[i].len() {
                let mut next = widths.clone();
                next[i] += 1;
                if seen.insert(next.clone()) {
                    queue.insert((footprint(bands, &next).len(), next));
                }
            }
        }
    }
    hidden_contact.map_or(Ok(None), Err)
}

/// Compare incident faces with every potentially overlapping sheet, including the
/// unselected side of a mirrored repair. Existing crossings elsewhere are irrelevant.
fn clear_nearby(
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
        |a, b| a.min(b) < affected.len(),
        |_, _| false,
    )?)
}

const CONTACT_BLOCK_SIZE: usize = 128;
pub(super) type ContactBlocks = Vec<(Point, Point)>;

fn contact_blocks<'a>(ctx: &'a RegionContext, budget: &Budget) -> Result<&'a ContactBlocks, Error> {
    if let Some(blocks) = ctx.contact_blocks.get() {
        return Ok(blocks);
    }
    use rayon::prelude::*;
    // Every composed phase is a new context, so this whole-mesh scan runs once per
    // candidate; the blocks are independent.
    let faces = ctx.flags.hidden_faces.len();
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
            Ok((low, high))
        })
        .collect::<Result<ContactBlocks, Error>>()?;
    Ok(ctx.contact_blocks.get_or_init(|| bounds))
}

fn append_neighbors(
    ctx: &RegionContext,
    points: &[Point],
    candidates: &mut Vec<Vec<usize>>,
    nearby: &BTreeSet<usize>,
    moved: &[(usize, Point)],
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
    for &(vertex, _) in moved {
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
    for (block, start) in (0..ctx.flags.hidden_faces.len())
        .step_by(CONTACT_BLOCK_SIZE)
        .enumerate()
    {
        budget.check()?;
        let (low, high) = blocks[block];
        if !changed.contains(&block) && (0..3).any(|k| low[k] > hi[k] || high[k] < lo[k]) {
            continue;
        }
        let end = (start + CONTACT_BLOCK_SIZE).min(ctx.flags.hidden_faces.len());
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

pub(crate) fn exterior_contacts(
    ctx: &RegionContext,
    active: &BTreeSet<usize>,
    moved: &[(usize, Point)],
    budget: &Budget,
) -> Result<Contacts, Error> {
    let original = ctx.mesh.positions.as_chunks::<3>().0;
    let mut changed;
    let points = if moved.is_empty() {
        original
    } else {
        ctx.mesh.prepare_neighborhood(&|| budget.check())?;
        changed = original.to_vec();
        for &(v, p) in moved {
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
            .map(|((a, b), measure)| ((active[a], b), measure))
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
        |a, b| (a < count) != (b < count),
        |a, b, measure| {
            let sum = crossed
                .entry((a.min(b), outside[a.max(b) - count]))
                .or_default();
            sum[0] += measure[0];
            sum[1] += measure[1];
        },
    )?;
    Ok(crossed)
}

/// Can a fitted fixed-rim layout be joined without introducing an exterior crossing?
#[derive(Clone, Copy)]
pub(crate) struct LayoutBoundary<'a> {
    pub source: &'a RegionContext,
    pub rim: &'a [usize],
    pub replaced: &'a BTreeSet<usize>,
    pub baseline: &'a OnceLock<Contacts>,
}

impl LayoutBoundary<'_> {
    pub(crate) fn clear(
        self,
        points: &[Point],
        faces: &[Vec<usize>],
        budget: &Budget,
    ) -> Result<bool, Error> {
        Ok(self.crossings(points, faces, budget)?.is_empty())
    }

    pub(crate) fn join(
        self,
        points: &mut [crate::Point64],
        faces: &mut Vec<Vec<usize>>,
        slots: &[i32],
        masks: &[u8],
        maps: &[Vec<usize>],
        budget: &Budget,
    ) -> Result<bool, Error> {
        let current: Vec<_> = points.iter().map(|p| p.map(|x| x as f32)).collect();
        let exterior = self.crossings(&current, faces, budget)?;
        let mut crossed = exterior.clone();
        let mut internal = BTreeSet::new();
        crate::band_intersection::visit(
            &current,
            faces,
            budget,
            |_, _| true,
            |a, b| {
                crossed.extend([a, b]);
                internal.insert(crate::vector::edge(a, b));
                true
            },
        )?;
        if crossed.is_empty() {
            return Ok(true);
        }
        if std::env::var_os("TOPOPATCH_TRACE_FILL_WORKFLOW").is_some() {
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
            &current, faces, slots, masks, maps, &crossed, &exterior, &internal, budget,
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

    pub(crate) fn crossings(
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
                .set(exterior_contacts(self.source, self.replaced, &[], budget)?);
        }
        Ok(worsened(self.baseline.get().unwrap(), &crossed, |row| row))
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
    ) -> Result<Option<Vec<Point>>, Error> {
        use crate::physical_relax::normal;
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
        let width =
            crate::disk_input::fitted_face_width(self.source, self.replaced, faces.len(), budget)?;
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

pub(crate) fn layout_clear(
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
    let mut points: Vec<_> = (0..ctx.flags.hidden_vertices.len())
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
pub(crate) fn join_material(
    exterior: LayoutBoundary<'_>,
    points: &[Point],
    faces: &mut Vec<Vec<usize>>,
    slots: &[i32],
    mirror: Option<&[usize]>,
    crossed: &BTreeSet<usize>,
    budget: &Budget,
) -> Result<bool, Error> {
    let contacts = |rows: &[Vec<usize>]| -> Result<_, Error> {
        let outside = exterior.crossings(points, rows, budget)?;
        let mut internal = BTreeSet::new();
        crate::band_intersection::visit(
            points,
            rows,
            budget,
            |_, _| true,
            |a, b| {
                internal.insert(crate::vector::edge(a, b));
                true
            },
        )?;
        Ok((outside, internal))
    };
    let mut trial = faces.clone();
    let (mut outside, mut internal) = contacts(&trial)?;
    let mut crossed = crossed.clone();
    while !outside.is_empty() || !internal.is_empty() {
        let mut admit = |rows: &[Vec<usize>]| {
            let (new_outside, new_internal) = contacts(rows)?;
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
pub(crate) fn rotate_clear(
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

fn rotate_material(
    points: &[Point],
    faces: &mut Vec<Vec<usize>>,
    slots: &[i32],
    mirror: Option<&[usize]>,
    crossed: &BTreeSet<usize>,
    budget: &Budget,
    admit: &mut impl FnMut(&[Vec<usize>]) -> Result<bool, Error>,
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
            let Some(choices) = crate::band_build::quad_edge_rotations(a, &faces[other], j) else {
                continue;
            };
            for pair in choices {
                let (a, b) = (pair[0][0], pair[0][3]);
                if owners.contains_key(&crate::vector::edge(a, b)) {
                    continue;
                }
                let Some(pair) =
                    crate::validation::checked_faces_owned(points, pair.into(), None, budget)?.1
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
pub(crate) fn mirrored_faces(
    ctx: &RegionContext,
    active: &BTreeSet<usize>,
    faces: &mut BTreeSet<usize>,
    masks: &[u8],
    budget: &Budget,
) -> Result<bool, Error> {
    if masks.is_empty() {
        return Ok(true);
    }
    let vertices: BTreeSet<_> = active
        .iter()
        .flat_map(|&f| ctx.corners(f))
        .copied()
        .collect();
    let points: Vec<_> = vertices
        .iter()
        .map(|&v| ctx.point(v as usize).map(f64::from))
        .collect();
    let indices: std::collections::HashMap<_, _> =
        vertices.iter().enumerate().map(|(i, &v)| (v, i)).collect();
    let active: Vec<_> = active.iter().copied().collect();
    let polygons: Vec<Vec<_>> = active
        .iter()
        .map(|&f| ctx.corners(f).iter().map(|v| indices[v]).collect())
        .collect();
    let Some(maps) = crate::reflection::maps(
        &points,
        &polygons,
        masks,
        crate::reflection::MIRROR_DISTANCE,
        budget.remaining(),
    )?
    else {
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

pub(crate) fn check_changed_faces(
    ctx: &RegionContext,
    active: &BTreeSet<usize>,
    changed: &BTreeSet<usize>,
    moved: &[(usize, Point)],
    budget: &Budget,
) -> Result<bool, Error> {
    let mut points: Vec<_> = (0..ctx.flags.hidden_vertices.len())
        .map(|v| ctx.point(v))
        .collect();
    for &(v, p) in moved {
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
        |a, b| a.min(b) < changed.len(),
        |_, _| false,
    )
}

pub(super) fn validate(
    ctx: &RegionContext,
    moved: &[(usize, Point)],
    budget: &Budget,
) -> Result<bool, Problem> {
    ctx.prepare(budget)?;
    let mut points: Vec<_> = (0..ctx.flags.hidden_vertices.len())
        .map(|v| ctx.point(v))
        .collect();
    let mut nearby = BTreeSet::new();
    for &(v, p) in moved {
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

#[cfg(test)]
#[path = "../../tests/native_material_rotation.rs"]
mod tests;
