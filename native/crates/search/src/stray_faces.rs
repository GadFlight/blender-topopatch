// SPDX-License-Identifier: CC0-1.0
//! Faces inside a patch that are no part of its surface: fins, overlapping sheets and copies, and
//! pieces split off their neighbors. The fill is planned as if they were gone.
use crate::budget::Budget;
use crate::region_bands;
use crate::region_context::{AxisMap, Problem, RegionContext};
use crate::region_selection as selection;
use crate::row_case::Mirrored;
use std::collections::{BTreeMap, BTreeSet};

/// The most unselected faces attached inside a patch that count as damage to it.
const ATTACHED: usize = 8;

/// The faces the selection asks to replace, even when they are refused as a patch.
pub fn selected_faces(ctx: &RegionContext, budget: &Budget) -> Result<BTreeSet<usize>, Problem> {
    let flags = &ctx.flags;
    let faces: BTreeSet<_> = (0..flags.hidden.faces.len())
        .filter(|&f| flags.selected.faces[f] != 0 && flags.hidden.faces[f] == 0)
        .collect();
    if !faces.is_empty() {
        return Ok(faces);
    }
    match region_bands::selected(ctx, budget, true) {
        Ok(found) => {
            if let Some(bands) = found.bands {
                return Ok(bands.into_iter().flat_map(|band| band.faces).collect());
            }
        }
        Err(problem @ Problem::Calculation(_)) => return Err(problem),
        Err(_) => (),
    }
    match selection::selected(ctx, true, false, false, budget) {
        Ok(regions) => {
            return Ok(regions
                .into_iter()
                .flat_map(|region| region.faces)
                .collect());
        }
        Err(problem @ Problem::Calculation(_)) => return Err(problem),
        Err(_) => (),
    }
    let edges = (0..flags.hidden.edges.len())
        .filter(|&e| flags.selected.edges[e] != 0 && flags.hidden.edges[e] == 0)
        .collect();
    let rims = selection::edge_components(ctx, edges, budget)?;
    let [rim] = rims.as_slice() else {
        return Ok(BTreeSet::new());
    };
    Ok(selection::within(ctx, rim, budget)?.unwrap_or_default())
}

/// The stray faces of `patch` and of its mirror images.
pub fn find(
    ctx: &RegionContext,
    mut patch: BTreeSet<usize>,
    maps: &[AxisMap],
    budget: &Budget,
) -> Result<Vec<usize>, Problem> {
    let mut strays = BTreeSet::new();
    while let Some(sheet) = extra_sheet(ctx, &patch, &strays, budget)? {
        patch.retain(|f| !sheet.contains(f));
        strays.extend(sheet);
    }
    let pieces = split_off(ctx, &patch, budget)?;
    patch.retain(|f| !pieces.contains(f));
    strays.extend(pieces);
    let own = strays.clone();
    let mut masks = vec![Vec::new()];
    for map in maps {
        for mask in masks.clone() {
            masks.push([mask, vec![map]].concat());
        }
    }
    for mask in masks {
        let region: BTreeSet<_> = patch
            .iter()
            .filter_map(|&f| image(ctx, f, &mask, &BTreeSet::new()))
            .collect();
        strays.extend(own.iter().filter_map(|&f| image(ctx, f, &mask, &region)));
        attached(ctx, &region, &mut strays, budget)?;
    }
    Ok(strays.into_iter().collect())
}

/// The visible face at the reflection of `face` across the axes of `mask`, if it is not `taken`.
fn image(
    ctx: &RegionContext,
    face: usize,
    mask: &[&AxisMap],
    taken: &BTreeSet<usize>,
) -> Option<usize> {
    if mask.is_empty() {
        return (!taken.contains(&face)).then_some(face);
    }
    let mut corners = Vec::new();
    for &v in ctx.corners(face) {
        let mut vertex = v as usize;
        for AxisMap { map, .. } in mask {
            let Mirrored::Partner(partner) = map.get(vertex) else {
                return None;
            };
            vertex = partner;
        }
        corners.push(vertex);
    }
    corners.sort_unstable();
    ctx.mesh
        .vertex_face_rows(corners[0])
        .iter()
        .map(|&f| f as usize)
        .find(|&f| {
            let mut other: Vec<_> = ctx.corners(f).iter().map(|&v| v as usize).collect();
            other.sort_unstable();
            other == corners && ctx.flags.hidden.faces[f] == 0 && !taken.contains(&f)
        })
}

/// Of the sheets of `patch` that meet at edges with more than two of its faces, one that leaves
/// a surface there and does not go on outside the patch. A sheet with a free edge goes before one
/// without, then the smaller goes first; the largest is the surface.
fn extra_sheet(
    ctx: &RegionContext,
    patch: &BTreeSet<usize>,
    strays: &BTreeSet<usize>,
    budget: &Budget,
) -> Result<Option<BTreeSet<usize>>, Problem> {
    let mut beside: BTreeMap<usize, Vec<usize>> = BTreeMap::new();
    for &f in patch {
        budget.check()?;
        for &e in ctx.face_edges(f) {
            beside.entry(e as usize).or_default().push(f);
        }
    }
    if beside.values().all(|faces| faces.len() <= 2) {
        return Ok(None);
    }
    let mut pending = patch.clone();
    let mut sheets = Vec::new();
    while let Some(seed) = pending.pop_first() {
        budget.check()?;
        let mut sheet = BTreeSet::from([seed]);
        let mut stack = vec![seed];
        while let Some(f) = stack.pop() {
            for &e in ctx.face_edges(f) {
                let faces = &beside[&(e as usize)];
                if faces.len() == 2 {
                    for &other in faces {
                        if pending.remove(&other) {
                            sheet.insert(other);
                            stack.push(other);
                        }
                    }
                }
            }
        }
        sheets.push(sheet);
    }
    sheets.sort_by_key(|sheet| (sheet.len(), sheet.first().copied()));
    sheets.pop();
    let mut closed = None;
    for sheet in sheets {
        budget.check()?;
        let edges: BTreeSet<_> = sheet
            .iter()
            .flat_map(|&f| ctx.face_edges(f).iter().map(|&e| e as usize))
            .collect();
        let mut joined = false;
        let mut free = false;
        let extra = edges.iter().all(|&e| {
            let faces = &beside[&e];
            let junction = faces.len() > 2;
            joined |= junction;
            free |= ctx.linked(e).len() == 1;
            (!junction || faces.iter().filter(|f| !sheet.contains(f)).count() >= 2)
                && ctx.linked(e).iter().all(|&f| {
                    let f = f as usize;
                    patch.contains(&f) || strays.contains(&f)
                })
        });
        if extra && joined {
            if free {
                return Ok(Some(sheet));
            }
            closed.get_or_insert(sheet);
        }
    }
    Ok(closed)
}

/// The components of `patch` that share no edge with other faces, and whose borders lie on the
/// vertices of a larger component.
fn split_off(
    ctx: &RegionContext,
    patch: &BTreeSet<usize>,
    budget: &Budget,
) -> Result<BTreeSet<usize>, Problem> {
    let mut components = ctx.components(patch, budget)?;
    components.sort_by_key(|faces| (std::cmp::Reverse(faces.len()), faces.first().copied()));
    let mut pieces = BTreeSet::new();
    let mut larger: BTreeSet<usize> = BTreeSet::new();
    for component in components {
        let facts = ctx.facts(&component, budget)?;
        let free =
            !facts.boundary.is_empty() && facts.boundary.iter().all(|&e| ctx.linked(e).len() == 1);
        if free && !larger.is_empty() {
            let place = |v: usize| ctx.point(v).map(f64::from);
            let apart = |a: usize, b: usize| {
                let (a, b) = (place(a), place(b));
                (0..3).map(|i| (a[i] - b[i]).powi(2)).sum::<f64>()
            };
            let shortest = facts
                .boundary
                .iter()
                .map(|&e| {
                    let [a, b] = ctx.ends(e);
                    apart(a, b)
                })
                .fold(f64::INFINITY, f64::min);
            let border: BTreeSet<_> = facts.boundary.iter().flat_map(|&e| ctx.ends(e)).collect();
            let mut coincident = true;
            for &v in &border {
                budget.check()?;
                if !larger.iter().any(|&w| apart(v, w) <= 1e-6 * shortest) {
                    coincident = false;
                    break;
                }
            }
            if coincident {
                pieces.extend(component);
                continue;
            }
        }
        larger.extend(facts.vertices);
    }
    Ok(pieces)
}

/// Add the few visible faces that hang on the inside of `region` and on nothing else.
fn attached(
    ctx: &RegionContext,
    region: &BTreeSet<usize>,
    strays: &mut BTreeSet<usize>,
    budget: &Budget,
) -> Result<(), Problem> {
    if region.is_empty() {
        return Ok(());
    }
    let facts = ctx.facts(region, budget)?;
    let border: BTreeSet<_> = facts.boundary.iter().flat_map(|&e| ctx.ends(e)).collect();
    let hidden = &ctx.flags.hidden;
    let mut seen = BTreeSet::new();
    for &inner in facts.vertices.difference(&border) {
        budget.check()?;
        for &seed in ctx.mesh.vertex_face_rows(inner) {
            let seed = seed as usize;
            if region.contains(&seed) || strays.contains(&seed) || !seen.insert(seed) {
                continue;
            }
            let mut found = BTreeSet::from([seed]);
            let mut stack = vec![seed];
            let mut loose = true;
            'flood: while let Some(f) = stack.pop() {
                loose &= hidden.faces[f] == 0;
                for &v in ctx.corners(f) {
                    let v = v as usize;
                    loose &= hidden.vertices[v] == 0 && !border.contains(&v);
                    if facts.vertices.contains(&v) {
                        continue;
                    }
                    for &other in ctx.mesh.vertex_face_rows(v) {
                        let other = other as usize;
                        if !strays.contains(&other) && found.insert(other) {
                            seen.insert(other);
                            stack.push(other);
                        }
                    }
                }
                if !loose || found.len() > ATTACHED {
                    loose = false;
                    break 'flood;
                }
            }
            if loose {
                strays.extend(found);
            }
        }
    }
    Ok(())
}
