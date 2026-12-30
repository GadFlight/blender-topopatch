// SPDX-License-Identifier: CC0-1.0
use super::{Problem, RegionContext};
use crate::Position;
use crate::{Point, budget::Budget, vector::mean};
use std::collections::BTreeSet;
pub use topopatch_mesh::region_context::untangle::*;

/// The vertices a repair may move.
#[derive(Clone, Copy, PartialEq, Eq)]
pub enum Reach {
    /// Only those inside the patch. Every repair may do this.
    Inside,
    /// Those around the patch too, which Repair Intersections permits.
    Around,
}

/// Separate crossed and invalid `members`, and with [`Reach::Around`] the faces outside the
/// patch that they cross. Only a validated coordinate placement leaves this function.
pub(super) fn smooth(
    ctx: &RegionContext,
    members: &[usize],
    reach: Reach,
    budget: &Budget,
) -> Result<Vec<Position>, Problem> {
    ctx.prepare(budget)?;
    if members.iter().any(|&f| f >= ctx.flags.hidden.faces.len()) {
        return Err(Problem::message("Invalid repair face."));
    }
    let original: Vec<_> = (0..ctx.flags.hidden.vertices.len())
        .map(|v| ctx.point(v))
        .collect();
    let crossed = crossed_vertices(ctx, &original, members, reach, budget)?;
    if crossed.is_empty() {
        return Ok(Vec::new());
    }
    let inside = match reach {
        Reach::Inside => Some(Inside::new(ctx, members)),
        Reach::Around => None,
    };
    let movable = |v: &usize| inside.as_ref().is_none_or(|inside| inside.vertices[*v]);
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
        anchors.extend(group.iter().map(|&v| Position::new(v, median)));
        let mut rings = vec![group];
        for _ in 0..5 {
            budget.check()?;
            let last = rings.last().unwrap();
            let mut next = last.clone();
            next.extend(last.iter().flat_map(|&v| adjacent(v)).filter(movable));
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
        let Some(result) = fit_bands(
            ctx,
            &original,
            &mut local,
            &anchors,
            inside.as_ref(),
            budget,
        )?
        else {
            return Err(Problem::vertices(
                "Topopatch could not move the affected faces into a usable shape. Show Problem Vertices marks their corners.",
                local.iter().flat_map(|rings| rings[0].iter().copied()),
            ));
        };
        repairs.extend(result);
        groups += 1;
    }
    if groups > 1 && !validate(ctx, &repairs, budget)? {
        if let Some(result) = fit_bands(
            ctx,
            &original,
            &mut bands,
            &anchors,
            inside.as_ref(),
            budget,
        )? {
            return Ok(result);
        }
        return Err(Problem::vertices(
            "The combined repair still intersects or collapses a face.",
            crossed,
        ));
    }
    Ok(repairs)
}

/// The vertices with a member on both sides of every edge, so moving them leaves the border and
/// the faces around the patch as they are.
struct Inside {
    vertices: Vec<bool>,
}

impl Inside {
    fn new(ctx: &RegionContext, members: &[usize]) -> Self {
        let mut member = vec![false; ctx.flags.hidden.faces.len()];
        for &f in members {
            member[f] = true;
        }
        let vertices = (0..ctx.flags.hidden.vertices.len())
            .map(|v| {
                let edges = ctx.mesh.vertex_edge_rows(v);
                !edges.is_empty()
                    && edges.iter().all(|&e| {
                        let faces = ctx.linked(e as usize);
                        faces.len() == 2 && faces.iter().all(|&f| member[f as usize])
                    })
            })
            .collect();
        Self { vertices }
    }
}

/// The most faces beyond the members that following a crossing examines. A crossing that has
/// not ended by then is too long for a local repair. The longest measured one needs 365.
/// Python Code Only uses source_repair.FOLLOWED_FACES.
const FOLLOWED_FACES: usize = 1024;

/// The corners of invalid `members` and of every face pair in a crossing that reaches them.
///
/// Two sheets cross along a line that can run on past the members. A repair that moves only
/// part of the line leaves the rest crossing beside it, so the line is followed through the
/// visible faces around each crossing to its end. When it does not end within
/// [`FOLLOWED_FACES`], only the pairs that reach the members are returned.
/// With [`Reach::Inside`] only pairs of members count.
fn crossed_vertices(
    ctx: &RegionContext,
    original: &[Point],
    members: &[usize],
    reach: Reach,
    budget: &Budget,
) -> Result<BTreeSet<usize>, Problem> {
    let corners = |f: usize| -> Vec<usize> { ctx.corners(f).iter().map(|&v| v as usize).collect() };
    let mut crossed = BTreeSet::new();
    for &f in members {
        budget.check()?;
        let polygon = corners(f);
        if !crate::face_checks::valid_indexed(original, &polygon) {
            crossed.extend(polygon);
        }
    }
    let mut examined: BTreeSet<usize> = members.iter().copied().collect();
    let limit = examined.len() + FOLLOWED_FACES;
    let mut active = examined.clone();
    let mut reaching: Option<BTreeSet<usize>> = None;
    while !active.is_empty() {
        let mut polygons: Vec<_> = active.iter().map(|&f| corners(f)).collect();
        let count = polygons.len();
        if reach == Reach::Around {
            append_neighbors(ctx, original, &mut polygons, &active, &[], budget)?;
        }
        let mut found = BTreeSet::new();
        crate::band_intersection::visit(
            original,
            &polygons,
            budget,
            &|a, b| a.min(b) < count,
            &mut |a, b| {
                found.extend(polygons[a].iter().chain(&polygons[b]).copied());
                true
            },
        )?;
        if reach == Reach::Inside {
            crossed.extend(found);
            break;
        }
        active = found
            .iter()
            .flat_map(|&v| ctx.mesh.vertex_face_rows(v))
            .map(|&f| f as usize)
            .filter(|&f| ctx.flags.hidden.faces[f] == 0 && !examined.contains(&f))
            .collect();
        examined.extend(&active);
        crossed.extend(found);
        let reaching = reaching.get_or_insert_with(|| crossed.clone());
        if examined.len() > limit {
            return Ok(std::mem::take(reaching));
        }
    }
    Ok(crossed)
}

/// The most ring-width combinations one repair tries. Successful repairs in the test
/// suite need at most 17, and an unbounded search can spend the whole deadline before fill
/// search begins.
/// Python Code Only uses source_repair.REPAIR_COMBINATIONS.
const REPAIR_COMBINATIONS: usize = 256;

fn fit_bands(
    ctx: &RegionContext,
    original: &[Point],
    bands: &mut [Vec<BTreeSet<usize>>],
    anchors: &[Position],
    inside: Option<&Inside>,
    budget: &Budget,
) -> Result<Option<Vec<Position>>, Problem> {
    let movable = |v: &usize| inside.is_none_or(|inside| inside.vertices[*v]);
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
    /// Ring widths per band, queued smallest moving footprint first, then by widths.
    /// Field order is the queue order.
    #[derive(PartialEq, Eq, PartialOrd, Ord)]
    struct Widening {
        size: usize,
        widths: Vec<usize>,
    }
    let zero = vec![0; bands.len()];
    let mut queue = BTreeSet::from([Widening {
        size: footprint(bands, &zero).len(),
        widths: zero.clone(),
    }]);
    let mut seen = BTreeSet::from([zero]);
    let mut exhausted = vec![false; bands.len()];
    let mut hidden_contact = None;
    let mut tried = 0;
    while let Some(Widening { widths, .. }) = queue.pop_first() {
        if tried == REPAIR_COMBINATIONS {
            break;
        }
        tried += 1;
        budget.check()?;
        let mut moving = footprint(bands, &widths);
        moving.retain(movable);
        match ctx.require_visible(moving.iter().copied(), budget) {
            Ok(()) => {}
            Err(error @ Problem::Refused { .. }) => {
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
                for &Position {
                    vertex: v,
                    point: center,
                } in anchors
                {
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
                                    .map(|&v| Position::new(v, points[v]))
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
                    expanded.extend(adjacent(v).filter(movable));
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
                    queue.insert(Widening {
                        size: footprint(bands, &next).len(),
                        widths: next,
                    });
                }
            }
        }
    }
    hidden_contact.map_or(Ok(None), Err)
}
