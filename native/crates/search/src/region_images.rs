// SPDX-License-Identifier: CC0-1.0
//! Complete mirrored region and visible-rim resolution without Python topology tables.
use crate::region_context::{Problem, RegionContext};
use crate::region_selection as selection;
use crate::row_case::Mirrored;
use crate::{budget::Budget, errors::Error};
use std::collections::{BTreeMap, BTreeSet, HashMap};
/// One mirror image of a disk: its rim, its source faces, the axes `mask` that maps the
/// selection onto it, and whether the user selected it.
#[derive(Clone, Debug, PartialEq)]
pub struct Image {
    pub ring: Vec<usize>,
    pub faces: Vec<usize>,
    pub mask: u8,
    pub selected: bool,
}

fn missing_mirror_detail(
    ctx: &RegionContext,
    row: usize,
    axis: usize,
    budget: &Budget,
) -> Option<String> {
    let mut target = ctx.point(row).map(f64::from);
    target[axis] = -target[axis];
    let tolerance = crate::reflection::MIRROR_DISTANCE;
    let (mut nearest, mut distance, mut close) = (0, f64::INFINITY, 0);
    for other in 0..ctx.flags.hidden.vertices.len() {
        if other % 1024 == 0 && budget.expired() {
            return None;
        }
        let delta = crate::vector::sub(ctx.point(other).map(f64::from), target);
        let squared = crate::vector::dot(delta, delta);
        if squared < distance {
            nearest = other;
            distance = squared;
        }
        close += usize::from(squared <= tolerance * tolerance);
    }
    let hidden = if ctx.flags.hidden.vertices[nearest] != 0 {
        " (hidden)"
    } else {
        ""
    };
    Some(format!(
        "For unmatched vertex {row}, the nearest vertex to its reflected position is {nearest}{hidden}, {:.6e} mesh units away. There are {close} candidates within the geometric comparison distance of {tolerance:.6e} mesh units.",
        distance.sqrt()
    ))
}
/// The refusal of independent `regions`. It names the vertices of those that are neither
/// the largest nor, when `images` are the first region's and that is the largest, one of
/// its mirror images.
pub fn separate_patches(
    ctx: &RegionContext,
    regions: &[crate::region_context::route::Region],
    images: &BTreeSet<BTreeSet<usize>>,
) -> Problem {
    let patches: Vec<BTreeSet<usize>> = regions
        .iter()
        .map(|region| region.faces.iter().copied().collect())
        .collect();
    let most = patches.iter().map(BTreeSet::len).max();
    let vertices = if patches.first().map(BTreeSet::len) == most {
        let others = patches
            .iter()
            .skip(1)
            .filter(|&faces| !images.contains(faces));
        ctx.corners_of(others.flatten().copied())
    } else {
        ctx.smaller_patches(&patches)
    };
    let mut counts: Vec<_> = regions
        .iter()
        .map(|crate::region_context::route::Region { faces, .. }| faces.len())
        .collect();
    counts.sort_unstable_by(|a, b| b.cmp(a));
    let sizes = counts
        .iter()
        .map(usize::to_string)
        .collect::<Vec<_>>()
        .join(", ");
    Problem::separate_patches(
        format!(
            "Select one patch at a time. The selection contains {} separate patches ({sizes} faces). Select Largest Patch keeps the largest connected selection.",
            counts.len()
        ),
        vertices,
    )
}

pub fn rim_targets(ctx: &RegionContext, images: &[Image]) -> Result<Vec<crate::Position>, Error> {
    /// A reflected image's rim in the first image's order, with its axes.
    struct Twin {
        mask: u8,
        rows: Vec<usize>,
    }
    let Some(Image { ring, .. }) = images.first() else {
        return Err(Error::Invalid("Missing source rim images"));
    };
    let canonical: BTreeSet<_> = ring.iter().copied().collect();
    if images.iter().any(
        |Image {
             ring: rows, mask, ..
         }| {
            *mask > 7
                || rows.len() != ring.len()
                || rows.iter().any(|&v| v >= ctx.flags.hidden.vertices.len())
        },
    ) {
        return Err(Error::Invalid("Invalid source rim images"));
    }
    let reflect = |mut p: crate::Point, mask: u8| {
        for (axis, value) in p.iter_mut().enumerate() {
            if mask & (1 << axis) != 0 {
                *value = -*value;
            }
        }
        p
    };
    // Preserve image order and Vector's float32 accumulation and reciprocal.
    let twins: Vec<_> = images
        .iter()
        .filter(|image| image.mask != 0)
        .map(|&Image { ref ring, mask, .. }| {
            let mut rows = ring.clone();
            if !mask.count_ones().is_multiple_of(2) {
                rows.reverse();
            }
            Twin { mask, rows }
        })
        .collect();
    let mut targets = BTreeMap::new();
    for (i, &v) in ring.iter().enumerate() {
        let mut sum = ctx.point(v);
        let mut count = 1;
        for Twin { mask, rows } in &twins {
            if canonical.contains(&rows[i]) {
                let other = reflect(ctx.point(rows[i]), *mask);
                for axis in 0..3 {
                    sum[axis] += other[axis];
                }
                count += 1;
            }
        }
        let inverse = 1. / count as f32;
        targets.insert(v, sum.map(|value| value * inverse));
    }
    for Twin { mask, rows } in twins {
        for (&v, other) in ring.iter().zip(rows) {
            if !canonical.contains(&other) {
                targets.insert(other, reflect(targets[&v], mask));
            }
        }
    }
    Ok(targets
        .into_iter()
        .map(|(v, p)| crate::Position::new(v, p))
        .collect())
}

pub fn validate(
    ctx: &RegionContext,
    maps: &[crate::region_context::AxisMap],
    budget: &Budget,
) -> Result<(), Problem> {
    crate::source_constraints::validate_maps(maps, ctx.flags.hidden.vertices.len(), budget)?;
    Ok(())
}

/// Canonical corner cycle, independent of starting corner and winding.
fn cycle_key(vertices: &[usize]) -> Vec<usize> {
    let Some(start) = (0..vertices.len()).min_by_key(|&i| vertices[i]) else {
        return Vec::new();
    };
    let n = vertices.len();
    let forward: Vec<_> = (0..n).map(|i| vertices[(start + i) % n]).collect();
    let reverse: Vec<_> = (0..n).map(|i| vertices[(start + n - i) % n]).collect();
    forward.min(reverse)
}

/// The unique face with the mapped cycle. Duplicate cycles are ambiguous.
pub fn matching_face(ctx: &RegionContext, vertices: &[usize]) -> Option<usize> {
    let first = *vertices.first()?;
    let key = cycle_key(vertices);
    let mut matches = ctx
        .mesh
        .vertex_face_rows(first)
        .iter()
        .map(|&f| f as usize)
        .filter(|&f| {
            let corners: Vec<_> = ctx.corners(f).iter().map(|&v| v as usize).collect();
            cycle_key(&corners) == key
        });
    let face = matches.next()?;
    matches.next().is_none().then_some(face)
}

/// `rim` in the direction of a face that fills it, against the `faces` beside it. Without a
/// face there, `outside` runs along the rim in that direction.
fn missing_side(
    ctx: &RegionContext,
    faces: &BTreeSet<usize>,
    outside: &[usize],
    mut rim: Vec<usize>,
) -> Vec<usize> {
    let next = |v: usize| {
        let i = outside.iter().position(|&r| r == v)?;
        Some(outside[(i + 1) % outside.len()])
    };
    let along = |(&a, &b): (&usize, &usize)| {
        let beside = ctx.mesh.vertex_face_rows(a).iter().map(|&f| f as usize);
        beside
            .filter(|f| faces.contains(f))
            .find_map(|f| {
                if ctx.runs_along(f, a, b) {
                    Some(false)
                } else {
                    ctx.runs_along(f, b, a).then_some(true)
                }
            })
            .unwrap_or_else(|| next(a) == Some(b))
    };
    if !crate::region_context::settled(rim.iter().zip(rim.iter().cycle().skip(1)).map(along)) {
        rim[1..].reverse();
    }
    rim
}

/// The rims of the holes in the wall of a selected band, which has two other borders. With
/// nothing beyond any border, the holes are those less than half as long as the longest.
fn band_holes(ctx: &RegionContext, budget: &Budget) -> Result<Vec<Vec<usize>>, Problem> {
    let bands = match crate::region_bands::selected(ctx, budget, true) {
        Ok(found) => found.bands.unwrap_or_default(),
        Err(problem @ Problem::Calculation(_)) => return Err(problem),
        Err(_) => Vec::new(),
    };
    let mut result = Vec::new();
    for crate::region_context::route::Band { rims, faces } in bands {
        let faces: BTreeSet<_> = faces.into_iter().collect();
        let edges = ctx.facts(&faces, budget)?.boundary;
        let (open, joined): (Vec<_>, Vec<_>) = rims.into_iter().partition(|rim| {
            let edges = ctx.ring_edges(rim, &edges);
            edges.iter().all(|&e| ctx.linked(e).len() == 1)
        });
        let holes = if joined.is_empty() {
            let length = |rim: &[usize]| crate::region_context::boundary::length(ctx, rim);
            let longest = open.iter().map(|rim| length(rim)).fold(0., f64::max);
            let (holes, ends): (Vec<_>, Vec<_>) =
                open.into_iter().partition(|rim| 2. * length(rim) < longest);
            if ends.len() < 2 { Vec::new() } else { holes }
        } else if joined.len() >= 2 {
            open
        } else {
            Vec::new()
        };
        result.extend(
            holes
                .into_iter()
                .map(|rim| missing_side(ctx, &faces, &[], rim)),
        );
    }
    Ok(result)
}

/// The rims of the holes inside the selected patch and its mirror images, each wound as the
/// missing face beside its neighbors. A selection that is refused as a patch has none.
///
/// A ring of faces around unselected ones is a band, not a patch with a hole. `cleanse` also
/// accepts the border Cleanse Border would take.
pub fn hole_rims(
    ctx: &RegionContext,
    maps: &[crate::region_context::AxisMap],
    cleanse: bool,
    budget: &Budget,
) -> Result<Vec<Vec<usize>>, Problem> {
    let usable = |found: Result<selection::Resolved, Problem>| match found {
        Ok(regions) => Ok((!regions.is_empty()).then_some(regions)),
        Err(problem @ Problem::Calculation(_)) => Err(problem),
        Err(_) => Ok(None),
    };
    let mut regions = usable(selection::selected(ctx, true, false, false, budget))?;
    if regions.is_none() && cleanse {
        regions = usable(selection::selected(ctx, true, false, true, budget))?;
    }
    let Some(regions) = regions else {
        return band_holes(ctx, budget);
    };
    rims_inside(ctx, regions, maps, budget)
}

/// The rims of the holes inside `regions`, one region and its mirror images.
pub fn rims_inside(
    ctx: &RegionContext,
    regions: Vec<crate::region_context::route::Region>,
    maps: &[crate::region_context::AxisMap],
    budget: &Budget,
) -> Result<Vec<Vec<usize>>, Problem> {
    let images = match replacement(ctx, regions, maps, budget) {
        Ok(images) => images,
        Err(problem @ Problem::Calculation(_)) => return Err(problem),
        Err(_) => return Ok(Vec::new()),
    };
    let mut rims = Vec::new();
    let mut seen = BTreeSet::new();
    for Image { ring, faces, .. } in &images {
        budget.check()?;
        let mut border = ring.clone();
        border.sort_unstable();
        if !seen.insert(border) {
            continue; // The patch mirrors onto itself: these are the same holes.
        }
        if faces.is_empty() {
            // The whole patch is a hole.
            let around = ring
                .iter()
                .flat_map(|&v| ctx.mesh.vertex_face_rows(v).iter().map(|&f| f as usize))
                .collect();
            rims.push(missing_side(ctx, &around, ring, ring.clone()));
            continue;
        }
        let faces = &faces.iter().copied().collect();
        let border = ctx.facts(faces, budget)?;
        let mut open: BTreeSet<_> = border
            .boundary
            .iter()
            .copied()
            .filter(|&e| ctx.linked(e).len() == 1)
            .collect();
        for (&a, &b) in ring.iter().zip(ring.iter().cycle().skip(1)) {
            let rim = ctx
                .mesh
                .vertex_edge_rows(a)
                .iter()
                .map(|&e| e as usize)
                .filter(|&e| ctx.ends(e).contains(&b));
            for e in rim {
                if border.edges.contains(&e) {
                    open.remove(&e);
                } else {
                    // The hole reaches the rim here.
                    open.insert(e);
                }
            }
        }
        let Some(found) = crate::region_context::boundary::loops(ctx, faces, &open, ring) else {
            return Ok(Vec::new());
        };
        rims.extend(
            found
                .into_iter()
                .map(|rim| missing_side(ctx, faces, ring, rim)),
        );
    }
    Ok(rims)
}

pub fn resolve(
    ctx: &RegionContext,
    regions: Vec<crate::region_context::route::Region>,
    maps: &[crate::region_context::AxisMap],
    budget: &Budget,
) -> Result<Vec<Image>, Problem> {
    resolve_regions(ctx, regions, maps, budget, false)
}

pub fn replacement(
    ctx: &RegionContext,
    regions: Vec<crate::region_context::route::Region>,
    maps: &[crate::region_context::AxisMap],
    budget: &Budget,
) -> Result<Vec<Image>, Problem> {
    resolve_regions(ctx, regions, maps, budget, true)
}

fn resolve_regions(
    ctx: &RegionContext,
    regions: Vec<crate::region_context::route::Region>,
    maps: &[crate::region_context::AxisMap],
    budget: &Budget,
    replacement: bool,
) -> Result<Vec<Image>, Problem> {
    ctx.prepare(budget)?;
    let count = ctx.flags.hidden.vertices.len();
    if regions.is_empty()
        || regions.iter().any(
            |crate::region_context::route::Region { ring: r, faces: f }| {
                r.len() < 3
                    || r.iter().any(|&v| v >= count)
                    || f.iter().any(|&f| f >= ctx.flags.hidden.faces.len())
            },
        )
    {
        return Err(Error::Invalid("Invalid mirrored source regions").into());
    }
    let crate::region_context::route::Region { ring, faces } = &regions[0];
    let mut rows: BTreeSet<_> = ring.iter().copied().collect();
    for &f in faces.iter().filter(|_| !replacement) {
        budget.check()?;
        rows.extend(ctx.corners(f).iter().map(|&v| v as usize));
    }
    let members: Vec<_> = rows.into_iter().collect();
    let mut masks = BTreeMap::from([(0u8, members.clone())]);
    for crate::region_context::AxisMap { axis, map } in maps {
        for (mask, previous) in masks.clone() {
            budget.check()?;
            let missing: Vec<_> = previous
                .iter()
                .copied()
                .filter(|&v| map.get(v) == Mirrored::Unpaired)
                .collect();
            if !missing.is_empty() {
                let detail = missing_mirror_detail(ctx, missing[0], *axis, budget);
                let axis = ["X", "Y", "Z"][*axis];
                let location = if replacement { "patch border" } else { "patch" };
                let subject = if missing.len() == 1 {
                    "One vertex has".to_string()
                } else {
                    format!("{} vertices have", missing.len())
                };
                return Err(Problem::Refused {
                    message: format!(
                        "{subject} no {axis}-axis mirror match on the {location}. Show Problem Vertices marks the affected selection. Enable Ignore Symmetry to use only the selected patch."
                    ),
                    vertices: Some(missing),
                    diagnostic: detail,
                });
            }
            masks.insert(
                mask | (1 << axis),
                // Every row has a partner: `missing` is empty.
                previous
                    .iter()
                    .filter_map(|&v| map.get(v).partner())
                    .collect(),
            );
        }
    }
    for (&mask, image) in &masks {
        for crate::region_context::AxisMap { axis, map } in maps {
            budget.check()?;
            if let Some((&v, _)) = image
                .iter()
                .zip(&masks[&(mask ^ (1 << axis))])
                .find(|&(&v, &other)| map.get(v) != Mirrored::Partner(other))
            {
                let name = ["X", "Y", "Z"][*axis];
                return Err(Problem::SymmetryEvidence {
                    message: format!(
                        "The enabled mirror axes disagree on the {name}-axis match for vertex {v}. Show Problem Vertices marks it."
                    ),
                    vertices: vec![v],
                });
            }
        }
    }
    let mut result = Vec::new();
    let mut occupied = BTreeSet::new();
    let mut resolved: BTreeMap<BTreeSet<usize>, BTreeSet<usize>> = BTreeMap::new();
    for (mask, image) in masks {
        budget.check()?;
        let mapping: HashMap<_, _> = members.iter().copied().zip(image).collect();
        let mut rim: Vec<_> = ring.iter().map(|v| mapping[v]).collect();
        if !mask.count_ones().is_multiple_of(2) {
            rim.reverse();
        }
        let mut copied = BTreeSet::new();
        let selected_region =
            regions
                .iter()
                .find(|crate::region_context::route::Region { ring: other, .. }| {
                    cycle_key(other) == cycle_key(&rim)
                });
        if replacement
            && let Some(crate::region_context::route::Region {
                faces: footprint, ..
            }) = selected_region
        {
            copied.extend(footprint);
        }
        for &face in faces.iter().filter(|_| !replacement) {
            budget.check()?;
            let mut vertices: Vec<_> = ctx
                .corners(face)
                .iter()
                .map(|&v| mapping[&(v as usize)])
                .collect();
            let Some(face) = matching_face(ctx, &vertices) else {
                vertices.sort_unstable();
                vertices.dedup();
                return Err(Problem::SymmetryEvidence {
                    message: "The reflected corners do not identify a single matching face. Show Problem Vertices marks those corners.".into(),
                    vertices,
                });
            };
            copied.insert(face);
        }
        let mut barriers = BTreeSet::new();
        for i in 0..rim.len() {
            budget.check()?;
            let (a, b) = (rim[i], rim[(i + 1) % rim.len()]);
            let mut matches = ctx
                .mesh
                .vertex_edge_rows(a)
                .iter()
                .copied()
                .map(|e| e as usize)
                .filter(|&e| ctx.ends(e).contains(&b))
                .peekable();
            let exists = matches.peek().is_some();
            if let Some(edge) = matches.find(|&e| ctx.flags.hidden.edges[e] == 0) {
                barriers.insert(edge);
            } else {
                let message = if exists {
                    "An edge on the mirrored border is hidden. Reveal it with Alt+H."
                } else {
                    "Two consecutive vertices on the mirrored border have no edge between them."
                };
                return Err(Problem::SymmetryEvidence {
                    message: format!("{message} Show Problem Vertices marks the two vertices."),
                    vertices: vec![a.min(b), a.max(b)],
                });
            }
        }
        if replacement && selected_region.is_none() && ctx.flags.has_hidden {
            let hidden: Vec<_> = rim
                .iter()
                .copied()
                .filter(|&v| {
                    ctx.mesh
                        .vertex_face_rows(v)
                        .iter()
                        .any(|&f| ctx.flags.hidden.faces[f as usize] != 0)
                })
                .collect();
            if !hidden.is_empty() {
                return Err(Problem::vertices(
                    "The mirrored border touches hidden geometry. Reveal it with Alt+H and try again.",
                    hidden,
                ));
            }
        }
        if replacement
            && selected_region.is_none()
            && faces.is_empty()
            && barriers.iter().any(|&e| ctx.linked(e).len() > 1)
        {
            return Err(Problem::Symmetry(
                "The reflected opening has a filled border.",
            ));
        }
        if replacement && selected_region.is_none() && !faces.is_empty() {
            let first_edge = |r: &[usize]| {
                ctx.mesh
                    .vertex_edge_rows(r[0])
                    .iter()
                    .copied()
                    .find(|&e| ctx.ends(e as usize).contains(&r[1]))
                    .map(|e| e as usize)
            };
            let error = || {
                Problem::Symmetry("The mirrored border does not identify a matching patch side.")
            };
            let seed = first_edge(&rim).ok_or_else(error)?;
            let source_edge = first_edge(ring).ok_or_else(error)?;
            let source_faces: BTreeSet<_> = faces.iter().copied().collect();
            if !ctx
                .linked(source_edge)
                .iter()
                .any(|&f| source_faces.contains(&(f as usize)))
            {
                return Err(error());
            }
            let winding = ctx.winds_with(ring, &source_faces);
            let mut sides = crate::region_selection::Floods::new(ctx, seed);
            copied = loop {
                let side = sides.next(ctx, &barriers, budget)?.ok_or_else(error)?;
                // Either side can have holes that the other lacks.
                let mut allowed = barriers.clone();
                allowed.extend(
                    side.iter()
                        .flat_map(|&f| ctx.face_edges(f))
                        .map(|&e| e as usize)
                        .filter(|&e| ctx.linked(e).len() == 1),
                );
                if ctx.winds_with(&rim, &side) == winding
                    && crate::region_selection::border(ctx, &side, &allowed, false, budget)?
                        .is_some_and(|border| border.is_superset(&barriers))
                {
                    break side;
                }
            };
        }
        if mapping.values().any(|&v| ctx.flags.hidden.vertices[v] != 0)
            || copied.iter().any(|&f| {
                ctx.flags.hidden.faces[f] != 0
                    || replacement
                        && ctx.flags.has_hidden
                        && ctx
                            .corners(f)
                            .iter()
                            .any(|&v| ctx.flags.hidden.vertices[v as usize] != 0)
                    || ctx
                        .face_edges(f)
                        .iter()
                        .any(|&e| ctx.flags.hidden.edges[e as usize] != 0)
            })
        {
            return Err(Problem::Symmetry(
                "A mirrored patch contains hidden geometry. Reveal it with Alt+H and try again.",
            ));
        }
        ctx.require_visible(mapping.values().copied(), budget)?;
        if replacement && ctx.flags.has_hidden {
            ctx.require_visible(
                copied
                    .iter()
                    .flat_map(|&f| ctx.corners(f))
                    .map(|&v| v as usize),
                budget,
            )?;
        }
        let key: BTreeSet<_> = rim.iter().copied().collect();
        if let Some(previous) = resolved.get(&key) {
            if previous != &copied {
                return Err(Problem::Symmetry(
                    "Mirrored boundaries enclose incompatible regions.",
                ));
            }
        } else {
            if !occupied.is_disjoint(&copied) {
                let (other_rim, other_faces) = resolved
                    .iter()
                    .find(|(_, other)| !other.is_disjoint(&copied))
                    .expect("occupied faces belong to a resolved image");
                let shared = other_faces.intersection(&copied).count();
                let a = other_faces.len() - shared;
                let b = copied.len() - shared;
                return Err(Problem::SymmetryEvidence {
                    message: format!(
                        "The selected patch overlaps its mirror but their boundaries differ. They share {shared} faces, with {a} and {b} faces outside the overlap. Show Problem Vertices selects the differing border vertices. Select a patch that mirrors onto itself or enable Ignore Symmetry."
                    ),
                    vertices: key.symmetric_difference(other_rim).copied().collect(),
                });
            }
            occupied.extend(&copied);
            resolved.insert(key, copied.clone());
        }
        let selected = copied.iter().any(|&f| ctx.flags.selected.faces[f] != 0)
            || rim.iter().all(|&v| ctx.flags.selected.vertices[v] != 0);
        result.push(Image {
            ring: rim,
            faces: copied.into_iter().collect(),
            mask,
            selected,
        });
    }
    if regions.iter().any(
        |crate::region_context::route::Region { ring: r, faces: f }| {
            resolved.get(&r.iter().copied().collect()) != Some(&f.iter().copied().collect())
        },
    ) {
        return Err(separate_patches(
            ctx,
            &regions,
            &resolved.into_values().collect(),
        ));
    }
    Ok(result)
}
