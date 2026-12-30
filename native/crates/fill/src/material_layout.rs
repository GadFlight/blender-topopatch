// SPDX-License-Identifier: CC0-1.0
//! Connected material domains and joint, fixed-rim seam placement.
use crate::Point64;
use crate::budget::{Budget, valid_seconds};
use crate::candidate_audit::Part;
use crate::errors::Error;
use crate::flow::FlowTerms;
use crate::flow::{Geometry, OutsideContext};
use crate::material_domains::{Edge, edges};
use crate::region_context::untangle::LayoutBoundary;
use crate::vector::{cross, distance, dot, sub};
use std::collections::BTreeMap;

/// One material domain's layout: the source vertex of each of its leading border points,
/// its points and its faces.
#[derive(Clone)]
pub struct Piece {
    pub boundary: Vec<usize>,
    pub points: Vec<Point64>,
    pub faces: Vec<Vec<usize>>,
}

/// A material domain's source faces, the proposal that may replace them, and its slot.
#[derive(Clone)]
pub struct DomainPieces {
    pub original: Piece,
    pub proposal: Piece,
    pub slot: i32,
}

/// How a joined material layout ranks; the derived order compares the fields in declaration order.
#[derive(Clone, Copy, Debug, PartialEq, PartialOrd)]
pub struct JoinOrder {
    pub folded: bool,
    pub excess: f64,
    pub outside_interval: bool,
    /// The cost rounded to published precision.
    pub total: f64,
}

/// A seam placement kept in the search beam.
#[derive(Clone)]
struct Placement {
    rank: LayoutRank,
    points: Vec<Point64>,
    link: Link,
}

impl JoinOrder {
    fn parts(self) -> [Part; 4] {
        [
            Part::new("folded", f64::from(self.folded)),
            Part::new("excess", self.excess),
            Part::new("outside_interval", f64::from(self.outside_interval)),
            Part::new("total", self.total),
        ]
    }
}
/// Join one alternative per material domain into a whole-disk layout for each choice.
/// A domain uses its proposal when the choice names it and its source faces otherwise.
/// Border vertices are shared by source index; `positions` holds each one's coordinates.
pub fn material_assemble(
    ring: Vec<usize>,
    positions: BTreeMap<usize, Point64>,
    pieces: Vec<DomainPieces>,
    choices: Vec<Vec<usize>>,
) -> Result<Vec<Labeled>, Error> {
    let invalid = || Error::Invalid("Invalid material assembly input");
    for DomainPieces {
        original, proposal, ..
    } in &pieces
    {
        for Piece {
            boundary,
            points,
            faces,
        } in [original, proposal]
        {
            if boundary.len() > points.len()
                || boundary.iter().any(|v| !positions.contains_key(v))
                || faces.iter().flatten().any(|&v| v >= points.len())
            {
                return Err(invalid());
            }
        }
    }
    if ring.iter().any(|v| !positions.contains_key(v)) {
        return Err(invalid());
    }
    let mut layouts = Vec::with_capacity(choices.len());
    for choice in &choices {
        let mut ids: BTreeMap<usize, usize> =
            ring.iter().enumerate().map(|(i, &v)| (v, i)).collect();
        let mut points: Vec<Point64> = ring.iter().map(|v| positions[v]).collect();
        let mut polygons = Vec::new();
        let mut slots = Vec::new();
        for (
            i,
            DomainPieces {
                original,
                proposal,
                slot,
            },
        ) in pieces.iter().enumerate()
        {
            let Piece {
                boundary,
                points: patch,
                faces,
            } = if choice.contains(&i) {
                proposal
            } else {
                original
            };
            let mut local = Vec::with_capacity(patch.len());
            for (j, &p) in patch.iter().enumerate() {
                local.push(match boundary.get(j) {
                    Some(&key) => *ids.entry(key).or_insert_with(|| {
                        points.push(positions[&key]);
                        points.len() - 1
                    }),
                    None => {
                        points.push(p);
                        points.len() - 1
                    }
                });
            }
            polygons.extend(
                faces
                    .iter()
                    .map(|f| f.iter().map(|&v| local[v]).collect::<Vec<_>>()),
            );
            slots.extend(std::iter::repeat_n(*slot, faces.len()));
        }
        layouts.push(Labeled {
            points,
            faces: polygons,
            labels: slots,
        });
    }
    Ok(layouts)
}

type Labeled = crate::material_crossings::Layout;
use crate::candidate_audit::{Link, Score as AuditScore};
pub use crate::fill_score::Rank as LayoutRank;
/// The joined material layout that ranked best: its index among the offered layouts, its
/// geometry, whether its ranking or seam refinement was time-limited, its order among
/// joined layouts and its audit record.
pub struct Admitted {
    pub index: usize,
    pub geometry: Geometry,
    pub limited: bool,
    pub order: JoinOrder,
    /// Its cost beside the fills of other coarseness levels.
    pub cost: crate::fill_score::LevelCost,
    pub link: Link,
}

/// An offered layout ordered by its face-count error, with its reflection maps.
struct Offered {
    count_error: f64,
    index: usize,
    layout: Labeled,
    maps: Vec<Vec<usize>>,
}

/// The best joined layout so far.
struct Best {
    rank: LayoutRank,
    order: JoinOrder,
    index: usize,
    geometry: Geometry,
    labels: Vec<i32>,
    maps: Vec<Vec<usize>>,
    link: Link,
}

/// Each vertex's incident faces and each seam vertex's seam neighbours.
struct SeamGraph {
    incident: Vec<Vec<usize>>,
    seam: BTreeMap<usize, Vec<usize>>,
}

/// A joined layout's rank, its order among joined layouts and its audit record.
struct Assessed {
    rank: LayoutRank,
    order: JoinOrder,
    link: Link,
}

/// A seam vertex that may slide: its arc-length imbalance, the vertex and its two seam
/// neighbours in position order.
struct SeamArc {
    imbalance: f64,
    vertex: usize,
    ends: [usize; 2],
}

/// How far along a segment of a material border a vertex may slide.
const SEAM_SLIDE: f64 = 0.25;

/// Put each vertex on a material border of `g` back onto that border: to the nearest place on
/// its two segments, no farther than `SEAM_SLIDE` along either. Border ends and junctions
/// return to their own places.
fn slide_on_seams(g: &Geometry, labels: &[i32], points: &mut [Point64]) {
    let mut owners = BTreeMap::<Edge, Vec<i32>>::new();
    for (face, &label) in g.faces.iter().zip(labels) {
        for (a, b) in edges(face) {
            owners.entry((a.min(b), a.max(b))).or_default().push(label);
        }
    }
    let mut seam = BTreeMap::<usize, Vec<usize>>::new();
    for ((a, b), found) in owners {
        if found.iter().any(|&label| label != found[0]) {
            seam.entry(a).or_default().push(b);
            seam.entry(b).or_default().push(a);
        }
    }
    for (v, neighbors) in seam {
        let (own, moved) = (g.points[v], points[v]);
        points[v] = own;
        if neighbors.len() != 2 {
            continue;
        }
        let mut nearest = distance(own, moved);
        for u in neighbors {
            let along = sub(g.points[u], own);
            let length = dot(along, along);
            if length == 0. {
                continue;
            }
            let share = (dot(sub(moved, own), along) / length).clamp(0., SEAM_SLIDE);
            let place = std::array::from_fn(|k| own[k] + share * along[k]);
            if distance(place, moved) < nearest {
                nearest = distance(place, moved);
                points[v] = place;
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
pub fn admitted_layout(
    boundary: usize,
    layouts: Vec<Labeled>,
    parents: Vec<Vec<Link>>,
    ctx: &OutsideContext,
    seconds: Option<f64>,
    masks: Vec<u8>,
    mirrors: Option<&crate::band_build::RimMaps>,
    tolerance: f64,
    target: Option<f64>,
    spacing: usize,
    fitted: Vec<usize>,
    exterior: LayoutBoundary<'_>,
    interval: Option<[f64; 2]>,
) -> Result<Admitted, Error> {
    if !valid_seconds(seconds) {
        return Err(Error::Invalid("Invalid material time limit"));
    }
    let budget = Budget::start(seconds);
    let mut best = None;
    let source =
        crate::disk_input::RowSource::for_faces(exterior.source, exterior.replaced, &budget)?;
    let free = crate::fill_score::free_triangles(&budget, boundary);
    let request = match target {
        Some(_) => crate::fill_score::Request::density(target),
        None => crate::fill_score::Request::coarseness(spacing, source.unit),
    };
    let rating = |g: &Geometry,
                  quality: f64,
                  spread: f64,
                  seam: f64,
                  budget: &Budget|
     -> Result<LayoutRank, Error> {
        let points: Vec<_> = g.points.iter().map(|p| p.map(|x| x as f32)).collect();
        let gap = crate::row_source::surface_gap(
            crate::row_source::polygon_triangles(&points, &g.faces),
            &source,
            budget,
        )?;
        let limit = budget.surface_tolerance * (source.area / g.faces.len() as f64).sqrt();
        let measures = crate::fill_score::Measures {
            // Joining orders folds itself, after trying to repair them (`JoinOrder`).
            fit: crate::fill_score::Fit::within((gap / limit - 1.).max(0.)),
            faces: g.faces.len(),
            quality,
            spread,
            shallow: request.shallow(&g.points, &g.faces),
            seam,
            allowances: 0,
            gap: Some(gap / source.unit),
        };
        Ok(LayoutRank::measured(request, measures, budget))
    };
    let record = |g: &Geometry,
                  labels: &[i32],
                  rank: LayoutRank,
                  stage,
                  inputs: Vec<Link>,
                  flow: Option<crate::flow::Score>| {
        let input = crate::candidate_audit::Geometry::Precise(std::sync::Arc::new(
            crate::candidate_audit::PreciseGeometry {
                boundary,
                points: g.points.clone(),
                faces: g.faces.clone(),
            },
        ));
        let mut score = AuditScore::ranked(rank);
        if let Some(flow) = flow {
            score = score.flow(&flow).term("expected", free as f64);
        }
        if let Some([lo, hi]) = interval {
            score = score.term("lower", lo).term("upper", hi);
        }
        budget.journal.record(stage, input, labels, score, inputs)
    };
    /// A placement's rank and the edge flow it was ranked with.
    struct Scored {
        rank: LayoutRank,
        flow: crate::flow::Score,
    }
    let score = |g: &Geometry,
                 stations: &crate::seam_crossings::Stations,
                 budget: &Budget|
     -> Result<Scored, Error> {
        let check = || budget.check();
        ctx.validate_candidate(g, &check)?;
        let flow = crate::flow::evaluate(g, ctx, &check)?;
        Ok(Scored {
            rank: rating(
                g,
                flow.cost(free),
                flow.cells.spread,
                stations.cost(&g.points),
                budget,
            )?,
            flow,
        })
    };
    let valid = |g: &Geometry, check_exterior: bool, budget: &Budget| {
        budget.check()?;
        let points: Vec<_> = g.points.iter().map(|p| p.map(|v| v as f32)).collect();
        for f in &g.faces {
            budget.check()?;
            let polygon: Vec<_> = f.iter().map(|&v| points[v]).collect();
            if !crate::face_checks::valid(&polygon) {
                return Ok(false);
            }
        }
        // The initial join has already checked contacts. Edits invalidate that check.
        Ok(!check_exterior
            || (crate::band_intersection::valid(&points, &g.faces, budget)?
                && exterior.clear(&points, &g.faces, budget)?))
    };
    let trace = crate::budget::tracing();
    let mut longest_trial = 0.0_f64;
    let mut ranking_limited = false;
    let mut ordered = Vec::with_capacity(layouts.len());
    for (i, layout) in layouts.into_iter().enumerate() {
        if layout.faces.len() != layout.labels.len()
            || boundary > layout.points.len()
            || layout.faces.is_empty()
            || layout
                .faces
                .iter()
                .flatten()
                .any(|&v| v >= layout.points.len())
        {
            return Err(Error::Invalid("Invalid material layout"));
        }
        let maps = if let Some(mirrors) = mirrors {
            // The captured rim pairing of a band decides, not its coordinates.
            match crate::band_build::face_maps(mirrors, layout.points.len(), &layout.faces, &budget)
            {
                Ok(maps) => Some(maps),
                Err(Error::Solve { .. }) => None,
                Err(error) => return Err(error),
            }
        } else {
            crate::reflection::generated_maps(
                boundary,
                &layout.points,
                &layout.faces,
                &masks,
                tolerance,
                budget.remaining(),
            )?
        };
        if let Some(maps) = maps {
            ordered.push((i, layout, maps));
        }
    }
    if ordered.is_empty() && !masks.is_empty() {
        return Err(Error::Reflection);
    }
    let count_error = |count: usize| target.map_or(0., |n| (count as f64 / n).ln().abs());
    let mut ranked = Vec::with_capacity(ordered.len());
    for (i, layout, maps) in ordered {
        let error = count_error(layout.faces.len());
        ranked.push(Offered {
            count_error: error,
            index: i,
            layout,
            maps,
        });
    }
    ranked.sort_by(|a, b| a.count_error.total_cmp(&b.count_error));
    // Keep directional misses available as reserves, but never let one displace an
    // unfolded candidate inside the interval being searched. Finishing refuses a fold
    // its repair cannot clear, so a fill that folds where the source is smooth ranks
    // after every one that does not. A fold inside the interval would otherwise end the
    // retry that looks for an unfolded fill there.
    let key = |rank: LayoutRank, g: &Geometry, folded: bool| {
        let ratio = g.faces.len() as f64 / exterior.replaced.len() as f64;
        let outside = interval.is_some_and(|[lo, hi]| !(lo <= ratio && ratio < hi));
        // A change below the precision of the published coordinates can
        // otherwise decide whether the winning seam is eligible to slide.
        JoinOrder {
            folded,
            excess: rank.fit.excess,
            outside_interval: outside,
            total: f64::from(rank.cost as f32),
        }
    };
    let folds = |g: &Geometry, budget: &Budget| -> Result<bool, Error> {
        let points: Vec<_> = g.points.iter().map(|p| p.map(|v| v as f32)).collect();
        Ok(!source.unfolded(usize::MAX, &points, &g.faces, budget)?)
    };
    // A join whose sharp folds can be cleared competes without them. The repair knows no
    // materials, so the vertices on material borders go back onto their curves afterwards.
    let unfold =
        |g: &Geometry, labels: &[i32], budget: &Budget| -> Result<Option<Geometry>, Error> {
            let points: Vec<_> = g.points.iter().map(|p| p.map(|v| v as f32)).collect();
            let mut repaired = match crate::surface_rows::unfolded_cells(
                &points, &g.faces, boundary, &masks, &source, budget,
            ) {
                Ok(Some(points)) => Geometry {
                    points: points.into_iter().map(|p| p.map(f64::from)).collect(),
                    faces: g.faces.clone(),
                },
                Ok(None) | Err(Error::Timeout | Error::Solve { .. }) => return Ok(None),
                Err(error) => return Err(error),
            };
            slide_on_seams(g, labels, &mut repaired.points);
            Ok((valid(&repaired, true, budget)? && !folds(&repaired, budget)?).then_some(repaired))
        };
    let mut best_order = None;
    let mut crossed_join = false;
    for Offered {
        index: i,
        layout:
            crate::material_crossings::Layout {
                points,
                faces,
                labels,
            },
        maps,
        ..
    } in ranked
    {
        // Leave time for another validation and the final mirror check.
        if best.is_some() && budget.remaining().is_some_and(|s| s < 3. * longest_trial) {
            ranking_limited = true;
            break;
        }
        let started = std::time::Instant::now();
        let mut g: Geometry = Geometry { points, faces };
        let assessment = (|| {
            if !exterior.join(
                &mut g.points,
                &mut g.faces,
                &labels,
                &masks,
                &maps,
                &budget,
                crate::disk_input::fitted_face_width,
            )? {
                crossed_join = true;
                if trace {
                    eprintln!("material layout {i} still crossed after joining");
                }
                return Ok(None);
            }
            if !valid(&g, false, &budget)? {
                if trace {
                    eprintln!("material layout {i} refused after joining");
                }
                return Ok(None);
            }
            let stations = crate::seam_crossings::stations(
                g.points.len(),
                &g.faces,
                &labels,
                boundary,
                &budget,
            )?;
            let Scored { mut rank, flow } = score(&g, &stations, &budget)?;
            let mut link = record(
                &g,
                &labels,
                rank,
                "material join",
                parents[i].clone(),
                Some(flow),
            );
            if trace {
                eprintln!("material scored {i} faces={} rank={rank:?}", g.faces.len());
            }
            let mut folded = folds(&g, &budget)?;
            if folded && let Some(repaired) = unfold(&g, &labels, &budget)? {
                let scored = score(&repaired, &stations, &budget)?;
                rank = scored.rank;
                g = repaired;
                folded = false;
                link = record(
                    &g,
                    &labels,
                    rank,
                    "fold repaired",
                    vec![link],
                    Some(scored.flow),
                );
            }
            let order = key(rank, &g, folded);
            let rounding = order.total - rank.cost;
            link = budget.journal.rescore(
                &link,
                "material comparison",
                AuditScore::ranked(rank)
                    .term("rounding", rounding)
                    .ordered(order.parts()),
            );
            if best_order.is_some_and(|old| order >= old) {
                return Ok(None);
            }
            best_order = Some(order);
            Ok(Some(Assessed { rank, order, link }))
        })();
        match assessment {
            Ok(Some(Assessed { rank, order, link })) => {
                best = Some(Best {
                    rank,
                    order,
                    index: i,
                    geometry: g,
                    labels,
                    maps,
                    link,
                });
                // All generated density alternatives compete, even under First Found.
                if crate::budget::first_found() && target.is_none() {
                    break;
                }
            }
            // One alternative that cannot be scored leaves the others competing.
            Ok(None) | Err(Error::Solve { .. }) => (),
            Err(Error::Timeout) if best.is_some() => {
                ranking_limited = true;
                break;
            }
            Err(e) => return Err(e),
        }
        longest_trial = longest_trial.max(started.elapsed().as_secs_f64());
    }
    let Best {
        rank: mut cost,
        order,
        index,
        geometry: mut g,
        labels,
        maps,
        mut link,
    } = best.ok_or(Error::Solve {
        message: if crossed_join {
            "No joined material fill passed the geometry checks. An attempted fill crossed itself or intersected faces outside the patch."
        } else {
            "The tested fills could not be joined along the material boundaries."
        },
        reasons: 0,
    })?;
    let level = |rank: LayoutRank, order: JoinOrder| crate::fill_score::LevelCost {
        fit: crate::fill_score::Fit {
            excess: order.excess,
            folded: order.folded,
        },
        ..rank.level()
    };
    if ranking_limited || fitted.contains(&index) || target.is_some() {
        return Ok(Admitted {
            index,
            geometry: g,
            limited: ranking_limited,
            order,
            cost: level(cost, order),
            link,
        });
    }
    // Leave time for the caller to validate and publish this feasible layout.
    let budget = Budget::start(
        seconds
            .zip(budget.remaining())
            .map(|(total, left)| left - (2. * (total - left)).min(left * 0.5)),
    );
    let setup = || -> Result<_, Error> {
        let mut owners = BTreeMap::<Edge, Vec<i32>>::new();
        let mut incident = vec![Vec::new(); g.points.len()];
        for (f, poly) in g.faces.iter().enumerate() {
            budget.check()?;
            for (a, b) in edges(poly) {
                owners
                    .entry((a.min(b), a.max(b)))
                    .or_default()
                    .push(labels[f]);
                incident[a].push(f);
            }
        }
        let mut seam = BTreeMap::<usize, Vec<usize>>::new();
        for ((a, b), ls) in owners {
            budget.check()?;
            if ls.len() == 2 && ls[0] != ls[1] {
                seam.entry(a).or_default().push(b);
                seam.entry(b).or_default().push(a);
            }
        }
        Ok(SeamGraph { incident, seam })
    };
    let SeamGraph { incident, seam } = match setup() {
        Ok(value) => value,
        Err(Error::Timeout) => {
            return Ok(Admitted {
                index,
                geometry: g,
                limited: true,
                order,
                cost: level(cost, order),
                link,
            });
        }
        Err(e) => return Err(e),
    };
    let source = g.points.clone();
    let position_order =
        |a: usize, b: usize| crate::vector::point_cmp(&source[a], &source[b]).then(a.cmp(&b));
    let mut winner = g.points.clone();
    let refined = (|| -> Result<(), Error> {
        let stations =
            crate::seam_crossings::stations(g.points.len(), &g.faces, &labels, boundary, &budget)?;
        let mut arcs = Vec::new();
        for (&v, neighbors) in &seam {
            budget.check()?;
            if maps.iter().any(|map| position_order(map[v], v).is_lt())
                || v < boundary
                || neighbors.len() != 2
                || incident[v].len() != 4
            {
                continue;
            }
            let mut ends = [neighbors[0], neighbors[1]];
            ends.sort_by(|a, b| position_order(*a, *b));
            let [a, b] = ends;
            let left = distance(source[v], source[a]);
            let right = distance(source[v], source[b]);
            let imbalance = (left - right).abs() / (left + right).max(1e-15);
            arcs.push(SeamArc {
                imbalance,
                vertex: v,
                ends,
            });
        }
        arcs.sort_by(|a, b| {
            b.imbalance
                .total_cmp(&a.imbalance)
                .then_with(|| position_order(a.vertex, b.vertex))
        });
        // Compare the complete joined geometry. Retain two partial proposals in
        // each direction, and always include unchanged seam placement.
        let seam_score = (!arcs.is_empty())
            .then(|| crate::flow::SeamScore::new(ctx, &g, free, &budget))
            .transpose()?;
        let base_cost = cost;
        let base_link = link.clone();
        for reverse in [false, true].into_iter().filter(|_| !arcs.is_empty()) {
            let mut beam = vec![Placement {
                rank: base_cost,
                points: source.clone(),
                link: base_link.clone(),
            }];
            let mut attempts = 0;
            for step in 0..arcs.len() {
                budget.check()?;
                let SeamArc {
                    vertex: v, ends, ..
                } = arcs[if reverse { arcs.len() - 1 - step } else { step }];
                let mut choices = beam.clone();
                for Placement {
                    points: current,
                    link: parent,
                    ..
                } in &beam
                {
                    for target in ends {
                        if attempts >= 48 {
                            break;
                        }
                        let orbit: BTreeMap<_, _> = std::iter::once((v, target))
                            .chain(maps.iter().map(|map| (map[v], map[target])))
                            .collect();
                        if orbit.get(&v) != Some(&target)
                            || maps
                                .iter()
                                .any(|map| orbit.get(&map[v]) != Some(&map[target]))
                        {
                            continue;
                        }
                        g.points.clone_from(current);
                        let mut safe = true;
                        let mut fraction = 0.25_f64;
                        for (&vertex, &toward) in &orbit {
                            let Some(ns) = seam.get(&vertex) else {
                                safe = false;
                                break;
                            };
                            if vertex < boundary
                                || ns.len() != 2
                                || incident[vertex].len() != 4
                                || !ns.contains(&toward)
                                || ns
                                    .iter()
                                    .any(|n| orbit.contains_key(n) || current[*n] != source[*n])
                            {
                                safe = false;
                                break;
                            }
                            let other = if ns[0] == toward { ns[1] } else { ns[0] };
                            let base = source[vertex];
                            let direction = sub(source[toward], base);
                            let prev = sub(base, source[other]);
                            let l = distance(base, source[other]);
                            let len = distance(base, source[toward]);
                            if l.min(len) <= 1e-15 {
                                safe = false;
                                break;
                            }
                            // Match the old corner to the new chord at its proportional
                            // arc length. Linear interpolation bounds both subsegments.
                            let kink = distance(direction.map(|v| v / len), prev.map(|v| v / l));
                            if kink > 0. {
                                fraction = fraction.min(0.01 * (l + len) / (len * kink));
                            }
                        }
                        if !safe {
                            continue;
                        }
                        for (&vertex, &toward) in &orbit {
                            g.points[vertex] = std::array::from_fn(|k| {
                                source[vertex][k]
                                    + fraction * (source[toward][k] - source[vertex][k])
                            });
                        }
                        attempts += 1;
                        if !orbit.keys().flat_map(|v| &incident[*v]).all(|&f| {
                            let poly = &g.faces[f];
                            (0..poly.len()).all(|j| {
                                let n = |coords: &[Point64]| {
                                    let c = coords[poly[j]];
                                    cross(
                                        sub(coords[poly[(j + 1) % poly.len()]], c),
                                        sub(coords[poly[(j + poly.len() - 1) % poly.len()]], c),
                                    )
                                };
                                dot(n(&source), n(&g.points)) > 0.
                            })
                        }) {
                            continue;
                        }
                        let value = seam_score
                            .as_ref()
                            .unwrap()
                            .cost(ctx, &g, &source, &budget)?;
                        let value = rating(
                            &g,
                            value.cost,
                            value.spread,
                            stations.cost(&g.points),
                            &budget,
                        )?;
                        let evidence = record(
                            &g,
                            &labels,
                            value,
                            "seam movement",
                            vec![parent.clone()],
                            None,
                        );
                        if choices
                            .iter()
                            .filter(|candidate| candidate.rank <= value)
                            .take(2)
                            .count()
                            == 2
                        {
                            continue;
                        }
                        if !valid(&g, true, &budget)? {
                            continue;
                        }
                        if value < cost {
                            cost = value;
                            link = evidence.clone();
                            winner.clone_from(&g.points);
                        }
                        choices.push(Placement {
                            rank: value,
                            points: g.points.clone(),
                            link: evidence,
                        });
                    }
                }
                choices.sort_by(|a, b| {
                    a.rank
                        .partial_cmp(&b.rank)
                        .unwrap_or(std::cmp::Ordering::Equal)
                });
                choices.truncate(2);
                beam = choices;
                if attempts >= 48 {
                    break;
                }
            }
        }

        Ok(())
    })();
    let limited = match refined {
        Ok(()) => false,
        Err(Error::Timeout) => true,
        Err(e) => return Err(e),
    };
    Ok(Admitted {
        index,
        geometry: Geometry {
            points: winner,
            faces: g.faces,
        },
        limited: limited || ranking_limited,
        order: JoinOrder {
            total: f64::from(cost.cost as f32),
            ..order
        },
        cost: level(cost, order),
        link,
    })
}

pub fn material_reflect(
    mut points: Vec<Point64>,
    mut faces: Vec<Vec<usize>>,
    mask: u8,
) -> Geometry {
    for point in &mut points {
        for (axis, value) in point.iter_mut().enumerate() {
            if mask & (1 << axis) != 0 {
                *value = -*value;
            }
        }
    }
    if mask.count_ones() % 2 == 1 {
        for face in &mut faces {
            if let Some(tail) = face.get_mut(1..) {
                tail.reverse();
            }
        }
    }
    Geometry { points, faces }
}
