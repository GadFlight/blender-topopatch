// SPDX-License-Identifier: CC0-1.0
//! The route of one fill request: its selected bands or disk regions, the borders it may
//! take instead of a refused selection, face-step routing, reflected band siblings and the
//! surface goal decided before the search. Python Code Only makes the same decisions in
//! `batch_rebuild.python_route`.
use super::{Problem, RegionContext, bands, boundary, images, paths, selection};
use crate::{budget::Budget, errors::Error};
use pyo3::prelude::*;
use std::collections::BTreeSet;

/// What the request asks of the resolution, as captured by Python.
pub(crate) struct Request<'a> {
    pub mode: &'a str,
    pub goal: &'a str,
    pub flat_fallback: bool,
    /// Blender's vertex, edge and face select modes.
    pub select_mode: (bool, bool, bool),
    pub guide: bool,
    pub cleanse: bool,
    pub hidden_border: bool,
    pub prepared: bool,
    /// Surrounding layers or Relax Boundary: a hidden join keeps its exterior fixed.
    pub surroundings: bool,
    pub density: bool,
}

/// A surface goal decision and the status it reports: the goal, whether a region is an
/// empty hole, the included and repaired face counts, and whether Original Surface was
/// disabled, the source folded or Dome disabled.
pub(crate) type Goal = (String, bool, usize, usize, bool, bool, bool);

/// A band's rims and faces.
pub(crate) type Band = (Vec<Vec<usize>>, Vec<usize>);

/// The resolved route. `kind` is `BAND`, `DISK`, `RELAX` (regions relaxed in place)
/// or `ROUTED` (a face-stepped outline relaxed in place). `refusal` is the goal's refusal, raised after Python reports
/// the goal status beside it.
#[pyclass(frozen, get_all, module = "_analysis")]
pub(crate) struct Route {
    pub kind: String,
    pub bands: Vec<Band>,
    /// Each reflected copy of the first band's rim: its mask and vertex pairs.
    pub reflected: Vec<(u8, Vec<(usize, usize)>)>,
    /// The rims of the bands the user selected.
    pub selected_bands: Vec<Vec<usize>>,
    pub regions: Vec<(Vec<usize>, Vec<usize>)>,
    pub images: Vec<(Vec<usize>, Vec<usize>, u8, bool)>,
    pub hidden_join: bool,
    /// Faces a cleansed border took in from outside the selection, and its face count.
    pub cleansed: Option<(usize, usize)>,
    pub count: usize,
    pub drop_materials: bool,
    pub goal: Option<Goal>,
    pub refusal: Option<Py<PyAny>>,
}

impl Route {
    fn new(kind: &str) -> Self {
        Self {
            kind: kind.into(),
            bands: Vec::new(),
            reflected: Vec::new(),
            selected_bands: Vec::new(),
            regions: Vec::new(),
            images: Vec::new(),
            hidden_join: false,
            cleansed: None,
            count: 1,
            drop_materials: false,
            goal: None,
            refusal: None,
        }
    }
}

/// Whether Python sees `problem` as a refusal (`CircleRetry`), which the chain may answer
/// by trying the next resolution, rather than an expired budget or an internal failure.
pub(crate) fn refusal(problem: &Problem) -> bool {
    !matches!(
        problem,
        Problem::Calculation(
            Error::Timeout
                | Error::Cancelled
                | Error::Mismatch
                | Error::Panicked
                | Error::Disconnected
                | Error::Invalid(_)
        )
    )
}

/// The goal shared by `regions` and the status it reports, or the refusal it raises
/// after that status is reported (`batch_region_plan.resolve_goal`).
pub(crate) fn resolve_goal(
    ctx: &RegionContext,
    regions: &[(Vec<usize>, BTreeSet<usize>)],
    mode: &str,
    goal: &str,
    flat_fallback: bool,
    budget: &Budget,
) -> Result<(Goal, Option<Problem>), Error> {
    budget.check()?;
    let relax = mode == "RELAX";
    let inspect_area = goal == "ORIGINAL"
        && (relax || flat_fallback && !matches!(mode, "CONCENTRIC" | "CONCENTRIC_GRID"));
    let (missing, zero_area, included, repaired) =
        crate::region_conform::goal_facts(ctx, regions, inspect_area, budget)?;
    let empty = regions.iter().any(|(_, faces)| faces.is_empty());
    let mut decided: Goal = (
        goal.to_owned(),
        empty,
        included,
        repaired,
        false,
        false,
        false,
    );
    if missing && relax {
        return Ok((
            decided,
            Some(Problem::message(
                "Relax Patch cannot fill missing faces. Use Topopatch to rebuild the patch across its holes.",
            )),
        ));
    }
    if !missing && inspect_area && !zero_area.is_empty() {
        if relax {
            // Relax keeps the faces, so it cannot replace them with a Flat goal.
            return Ok((
                decided,
                Some(Problem::vertices(
                    "Some original faces have zero area. These faces cannot guide the replacement surface. Show Problem Vertices selects their vertices. A replacement Interior with Goal Shape Flat can rebuild them while keeping the rim.",
                    zero_area,
                )),
            ));
        }
        decided.0 = "FLAT".into();
        decided.4 = true;
        decided.5 = true;
    }
    if missing && decided.0 == "ORIGINAL" {
        if !flat_fallback {
            return Ok((
                decided,
                Some(Problem::message(
                    "Original Surface is unavailable inside the holes. Choose Flat or Dome to rebuild this patch.",
                )),
            ));
        }
        decided.0 = "FLAT".into();
        decided.4 = true;
    }
    if decided.0 == "DOME" && empty {
        if !flat_fallback {
            return Ok((
                decided,
                Some(Problem::message(
                    "This rim surrounds an empty hole, so there is no original center height for Dome. Choose Flat to fill it.",
                )),
            ));
        }
        decided.0 = "FLAT".into();
        decided.6 = true;
    }
    Ok((decided, None))
}

fn face_set(faces: &[usize]) -> BTreeSet<usize> {
    faces.iter().copied().collect()
}

/// Every selected visible vertex has exactly two selected visible edges.
pub(crate) fn edges_close_selection(ctx: &RegionContext) -> bool {
    let flags = &ctx.flags;
    let mut degree = vec![0usize; flags.hidden_vertices.len()];
    for e in 0..flags.selected_edges.len() {
        if flags.selected_edges[e] != 0 && flags.hidden_edges[e] == 0 {
            for v in ctx.ends(e) {
                degree[v] += 1;
            }
        }
    }
    let mut selected = (0..degree.len())
        .filter(|&v| flags.selected_vertices[v] != 0 && flags.hidden_vertices[v] == 0)
        .peekable();
    selected.peek().is_some() && selected.all(|v| degree[v] == 2)
}

/// A vertex that is hidden or touches a hidden edge or face.
fn hidden_geometry(ctx: &RegionContext, v: usize) -> bool {
    let flags = &ctx.flags;
    flags.hidden_vertices[v] != 0
        || ctx
            .mesh
            .vertex_edge_rows(v)
            .iter()
            .any(|&e| flags.hidden_edges[e as usize] != 0)
        || ctx
            .mesh
            .vertex_face_rows(v)
            .iter()
            .any(|&f| flags.hidden_faces[f as usize] != 0)
}

/// A rim with no face beyond it borders deleted faces.
fn missing_inner_faces(
    ctx: &RegionContext,
    faces: &[usize],
    budget: &Budget,
) -> Result<bool, Problem> {
    if faces.is_empty() {
        return Ok(false);
    }
    match boundary::resolve(ctx, &mut face_set(faces), true, false, false, None, budget) {
        Ok(_) => Ok(true),
        Err(problem) if refusal(&problem) => Ok(false),
        Err(problem) => Err(problem),
    }
}

/// A join with hidden neighbors: one region whose hidden contacts all lie on its rim.
/// `None` declines it, so the strict refusal stands.
fn hidden_border(
    ctx: &RegionContext,
    budget: &Budget,
) -> Result<Option<selection::Resolved>, Problem> {
    let resolved = match selection::selected(ctx, true, true, false, budget) {
        Ok(resolved) => resolved,
        Err(problem) if refusal(&problem) => return Ok(None),
        Err(problem) => return Err(problem),
    };
    let [(rim, faces)] = resolved.as_slice() else {
        return Ok(None);
    };
    let facts = ctx.facts(&face_set(faces), budget)?;
    let rim: BTreeSet<_> = rim.iter().copied().collect();
    let touching: Vec<_> = facts
        .vertices
        .iter()
        .copied()
        .filter(|&v| hidden_geometry(ctx, v))
        .collect();
    Ok((!touching.is_empty() && touching.iter().all(|v| rim.contains(v))).then_some(resolved))
}

/// Each reflection of a rim: its mask and vertex pairs.
pub(crate) type Reflections = Vec<(u8, Vec<(usize, usize)>)>;

type Reflected = (Vec<Band>, Reflections, Vec<Vec<usize>>);

/// Each reflection of `rim` under the enabled mirror axes: its mask and vertex pairs, in
/// the order the masks first appear along the rim.
pub(crate) fn reflections(
    rim: &[usize],
    maps: &[(usize, Vec<i32>)],
    budget: &Budget,
) -> Result<Reflections, Problem> {
    let mut reflected = Reflections::new();
    if maps.is_empty() {
        return Ok(reflected);
    }
    for &v in rim {
        budget.check()?;
        let orbit = crate::source_reflection::mapped_orbit(v, maps)
            .map_err(|_| Problem::SourceReflection(v))?;
        for (other, mask) in orbit {
            if mask == 0 {
                continue;
            }
            match reflected.iter_mut().find(|(m, _)| *m == mask) {
                Some((_, pairs)) => pairs.push((v, other)),
                None => reflected.push((mask, vec![(v, other)])),
            }
        }
    }
    Ok(reflected)
}

/// The selected bands with the reflected copies of the first, found between its mirrored
/// rims when they were not selected (`batch_rebuild.resolve_reflected_bands`).
fn reflected_bands(
    ctx: &RegionContext,
    found: bands::Bands,
    maps: &[(usize, Vec<i32>)],
    budget: &Budget,
) -> Result<Reflected, Problem> {
    let (rings, faces) = found[0].clone();
    let rim: Vec<usize> = rings.iter().flatten().copied().collect();
    // Each band keyed by its rim vertices, in the order Python's dict keeps them.
    let mut siblings: Vec<(BTreeSet<usize>, Band)> = Vec::new();
    for (pair, region) in found {
        let key: BTreeSet<_> = pair.iter().flatten().copied().collect();
        match siblings.iter_mut().find(|(k, _)| *k == key) {
            Some(entry) => entry.1 = (pair, region),
            None => siblings.push((key, (pair, region))),
        }
    }
    let selected: Vec<BTreeSet<usize>> = siblings.iter().map(|(key, _)| key.clone()).collect();
    let reflected = reflections(&rim, maps, budget)?;
    let own: BTreeSet<_> = rim.iter().copied().collect();
    let targets: Vec<BTreeSet<usize>> = reflected
        .iter()
        .map(|(_, pairs)| pairs.iter().map(|&(_, other)| other).collect())
        .collect();
    if !selected
        .iter()
        .all(|key| *key == own || targets.contains(key))
    {
        return Err(Problem::SeparatePatches(
            "Select one patch at a time. Additional selected bands must match under mesh symmetry."
                .into(),
        ));
    }
    let mut seen = vec![own];
    for ((_, pairs), target) in reflected.iter().zip(targets) {
        if seen.contains(&target) {
            continue;
        }
        seen.push(target.clone());
        if siblings.iter().any(|(key, _)| *key == target) {
            continue;
        }
        let mapping: std::collections::HashMap<_, _> = pairs.iter().copied().collect();
        let pair: Vec<Vec<usize>> = rings
            .iter()
            .map(|ring| ring.iter().map(|v| mapping[v]).collect())
            .collect();
        let Some(counterpart) = bands::reflected(ctx, pair.clone(), faces.is_empty(), budget)?
        else {
            return Err(Problem::message(
                "No visible band lies between the reflected rims.",
            ));
        };
        siblings.push((target, (pair, counterpart)));
    }
    Ok((
        siblings.into_iter().map(|(_, band)| band).collect(),
        reflected,
        selected
            .into_iter()
            .map(|key| key.into_iter().collect())
            .collect(),
    ))
}

/// Resolve the request's route. A refusal of the selection that cannot be routed through
/// face steps leaves the selected bands' detail in `detail`, for the caller to attach.
pub(crate) fn resolve(
    ctx: &RegionContext,
    request: &Request<'_>,
    maps: &[(usize, Vec<i32>)],
    slots: Option<&[i32]>,
    budget: &Budget,
    detail: &mut Option<String>,
) -> Result<(Route, Option<Problem>), Problem> {
    let relax = request.mode == "RELAX";
    let (mut found, band_detail) = bands::selected(ctx, budget, true)?;
    if !relax && let Some(list) = &found {
        let mut open = false;
        for (rings, faces) in list {
            if rings.len() > 2 {
                let facts = ctx.facts(&face_set(faces), budget)?;
                open |= facts.boundary.iter().any(|&e| ctx.linked(e).len() == 1);
            }
        }
        if open {
            found = None;
        }
    }
    if !relax
        && found.is_none()
        && request.select_mode == (false, true, false)
        && let Some(rims) = bands::open_rims(ctx, budget)?
    {
        found = Some(vec![(rims, Vec::new())]);
    }
    // Flat and Dome rebuild a patch across its holes; only Original Surface treats a band
    // whose rims border deleted faces as a two-rim strip.
    if !relax
        && let Some(list) = &found
        && (request.goal != "ORIGINAL"
            || !matches!(
                request.mode,
                "GRID" | "ADAPTIVE" | "CONCENTRIC" | "CONCENTRIC_GRID"
            ))
    {
        let mut all = true;
        for (_, faces) in list {
            if !missing_inner_faces(ctx, faces, budget)? {
                all = false;
                break;
            }
        }
        if all {
            found = None;
        }
    }
    if let Some(list) = found {
        let mut route = Route::new("BAND");
        if relax {
            route.bands = list;
            return Ok((route, None));
        }
        if request.guide {
            return Err(Problem::message(
                "This band cannot be fitted to the supplied projection guide.",
            ));
        }
        (route.bands, route.reflected, route.selected_bands) =
            reflected_bands(ctx, list, maps, budget)?;
        return Ok((route, None));
    }
    let mut route = Route::new(if relax { "RELAX" } else { "DISK" });
    let resolved = match selection::selected(ctx, true, false, false, budget) {
        Ok(resolved) => Ok(resolved),
        Err(strict) if refusal(&strict) => {
            let cleansed = if maps.is_empty() && request.cleanse && !relax {
                match selection::selected(ctx, true, false, true, budget) {
                    Ok(resolved) if !resolved.is_empty() => Some(resolved),
                    Ok(_) => None,
                    Err(problem) if refusal(&problem) => None,
                    Err(problem) => return Err(problem),
                }
            } else {
                None
            };
            if let Some(resolved) = cleansed {
                let faces = resolved.iter().flat_map(|(_, faces)| faces);
                route.cleansed = Some((
                    faces
                        .clone()
                        .filter(|&&f| ctx.flags.selected_faces[f] == 0)
                        .count(),
                    faces.count(),
                ));
                Ok(resolved)
            } else if !request.hidden_border
                || !maps.is_empty()
                || relax
                || request.prepared
                || request.surroundings
            {
                Err(strict)
            } else if let Some(resolved) = hidden_border(ctx, budget)? {
                route.hidden_join = true;
                Ok(resolved)
            } else {
                Err(strict)
            }
        }
        Err(problem) => return Err(problem),
    };
    let resolved = match resolved {
        Ok(resolved) => resolved,
        Err(strict) => {
            if request.prepared
                || request.select_mode != (true, false, false)
                || ctx.flags.selected_faces.iter().any(|&s| s != 0)
                || edges_close_selection(ctx)
            {
                *detail = Some(band_detail);
                return Err(strict);
            }
            let routed = paths::stepped_regions(ctx, maps, budget)?;
            if relax {
                let mut route = Route::new("ROUTED");
                route.regions = routed;
                return Ok((route, None));
            }
            routed
        }
    };
    if relax {
        if resolved.len() > 1 {
            let found = images::resolve(ctx, resolved.clone(), maps, budget)?;
            let rings: BTreeSet<BTreeSet<usize>> = found
                .iter()
                .map(|(ring, ..)| ring.iter().copied().collect())
                .collect();
            route.count = rings.len();
        }
        let regions: Vec<_> = resolved
            .iter()
            .map(|(ring, faces)| (ring.clone(), face_set(faces)))
            .collect();
        let (goal, refused) = resolve_goal(
            ctx,
            &regions,
            request.mode,
            request.goal,
            request.flat_fallback,
            budget,
        )?;
        route.regions = resolved;
        route.goal = Some(goal);
        return Ok((route, refused));
    }
    route.images = if route.hidden_join {
        let (ring, faces) = resolved[0].clone();
        vec![(ring, faces, 0, true)]
    } else {
        images::replacement(ctx, resolved.clone(), maps, budget)?
    };
    route.regions = resolved;
    let (ring, region) = (&route.images[0].0, &route.images[0].1);
    let mixed = slots.is_some_and(|slots| {
        route.images.iter().any(|(_, faces, ..)| {
            faces
                .first()
                .is_some_and(|&first| faces.iter().any(|&f| slots[f] != slots[first]))
        })
    });
    // A material partition of a partial surface omits the hole. An adjustment
    // can request Flat explicitly after the first run fell back to it.
    if mixed && request.goal == "ORIGINAL" && request.flat_fallback {
        let ((goal, ..), _) = resolve_goal(
            ctx,
            &[(ring.clone(), face_set(region))],
            request.mode,
            request.goal,
            request.flat_fallback,
            budget,
        )?;
        route.drop_materials = goal != "ORIGINAL";
    } else if mixed && request.goal != "ORIGINAL" {
        let regions = [(ring.clone(), face_set(region))];
        route.drop_materials = crate::region_conform::goal_facts(ctx, &regions, false, budget)?.0;
    }
    if !region.is_empty() {
        return Ok((route, None));
    }
    // An opening has no surface of its own: settle its goal before the search.
    if request.density {
        return Err(Problem::message(
            "This density mode needs source faces in a disk patch without holes.",
        ));
    }
    let (goal, refused) = resolve_goal(
        ctx,
        &[(ring.clone(), BTreeSet::new())],
        request.mode,
        request.goal,
        request.flat_fallback,
        budget,
    )?;
    route.goal = Some(goal);
    Ok((route, refused))
}
