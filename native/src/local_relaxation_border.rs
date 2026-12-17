// SPDX-License-Identifier: CC0-1.0
//! Completed-patch boundary, source-preferred correspondence and surrounding ownership.
use super::LocalRelaxation;
use crate::{
    Point,
    budget::Budget,
    errors::Error,
    geometric::Node,
    region_context::{Problem, RegionContext},
    repair_topology::RepairContext,
};
use std::collections::{BTreeSet, HashMap, HashSet};
pub(crate) type Captured = (
    LocalRelaxation,
    Vec<usize>,
    Vec<usize>,
    Vec<usize>,
    BTreeSet<usize>,
);
use crate::reflection::MIRROR_DISTANCE;
pub(crate) type Finished = (Vec<(usize, Point)>, Option<crate::orbits::Failure>);
pub(crate) type Refinished = (Vec<(usize, Point)>, Option<Vec<Point>>);

fn smooth_interior(
    phase: &RegionContext,
    origin: &crate::region_context::Origin,
    guide: &crate::surface_projector::TriangleDistance,
    budget: &Budget,
) -> Result<Vec<Point>, Problem> {
    let ring = &origin.rings[0];
    let rows = ring
        .iter()
        .map(|&v| origin.vertices[v] as usize)
        .chain(origin.created_vertices[0].iter().map(|&v| v as usize))
        .collect::<Vec<_>>();
    let positions = rows.iter().map(|&v| phase.point(v)).collect();
    let local: HashMap<_, _> = rows.into_iter().enumerate().map(|(i, v)| (v, i)).collect();
    let polygons = origin.created[0]
        .iter()
        .map(|&f| {
            phase
                .corners(f as usize)
                .iter()
                .map(|&v| local[&(v as usize)])
                .collect()
        })
        .collect();
    let layout = crate::work_queue::Expanded::mapped(ring.len(), positions, polygons);
    let fitted =
        crate::physical_relax::run_guided(&layout, &[], MIRROR_DISTANCE, &[], budget, Some(guide))?
            .map_err(|refusal| refusal.error())?;
    Ok(fitted.input.1.clone())
}

fn interior_updates(
    origin: &crate::region_context::Origin,
    points: &[Point],
) -> impl Iterator<Item = (usize, Point)> {
    origin.created_vertices[0]
        .iter()
        .map(|&v| v as usize)
        .zip(points[origin.rings[0].len()..].iter().copied())
}

/// Smooth a single interior against the rim that moved. Keep the checked placement
/// when this pass is refused, exceeds the deadline, or worsens an exterior contact.
pub(crate) fn settle_interior(
    current: &RegionContext,
    guide: &crate::surface_projector::TriangleDistance,
    moved: &mut Vec<(usize, Point)>,
    budget: &Budget,
) -> Result<(), Problem> {
    let origin = current
        .origin
        .as_ref()
        .ok_or(Error::Invalid("Missing completed fill origin"))?;
    let result = (|| -> Result<_, Problem> {
        let phase = current.with_mesh(&current.mesh.updated(moved)?)?;
        let points = smooth_interior(&phase, origin, guide, budget)?;
        let updates: Vec<_> = interior_updates(origin, &points).collect();
        let faces = origin.created[0].iter().map(|&f| f as usize).collect();
        use crate::region_context::untangle::{exterior_contacts, worsened};
        let after = exterior_contacts(&phase, &faces, &updates, budget)?;
        if after.is_empty()
            || worsened(
                &exterior_contacts(&phase, &faces, &[], budget)?,
                &after,
                |f| f,
            )
            .is_empty()
        {
            return Ok(Some(updates));
        }
        Ok(None)
    })();
    match result {
        Ok(Some(updates)) => moved.extend(updates),
        Ok(None) | Err(Problem::Calculation(Error::Timeout)) => {}
        Err(error) if error.is_solve() => {}
        Err(error) => return Err(error),
    }
    Ok(())
}

/// Reuse a composed fill for Adjust Last Operation. The retained layout can be
/// smoothed first, and then settled again if the new surroundings moved its rim.
#[allow(clippy::too_many_arguments)]
pub(crate) fn refinish(
    ctx: &RegionContext,
    source: &RegionContext,
    layers: usize,
    move_boundary: bool,
    maps: crate::source_constraints::Maps,
    tangent: bool,
    original_surface: bool,
    refresh: bool,
    settle: bool,
    donors: Option<&[BTreeSet<usize>]>,
    budget: &Budget,
) -> Result<Option<Refinished>, Problem> {
    let Some(origin) = ctx
        .origin
        .as_ref()
        .filter(|origin| std::sync::Arc::ptr_eq(&origin.source, &source.mesh.topology))
    else {
        return Ok(None);
    };
    let replaced: BTreeSet<_> = origin
        .faces
        .iter()
        .enumerate()
        .filter_map(|(row, &new)| (new < 0).then_some(row))
        .collect();
    let faces: Vec<_> = origin
        .created
        .iter()
        .flatten()
        .map(|&f| f as usize)
        .collect();
    let guide = if (refresh || settle && move_boundary && maps.is_empty())
        && origin.rings.len() == 1
        && !replaced.is_empty()
    {
        let rows: BTreeSet<_> = replaced
            .iter()
            .flat_map(|&f| source.corners(f))
            .copied()
            .collect();
        let points = rows.iter().map(|&v| source.point(v as usize)).collect();
        let local: HashMap<_, _> = rows.into_iter().enumerate().map(|(i, v)| (v, i)).collect();
        let polygons = replaced
            .iter()
            .map(|&f| source.corners(f).iter().map(|v| local[v]).collect())
            .collect();
        Some(crate::physical_relax::guide(&(points, polygons), budget))
    } else {
        None
    };
    if refresh && guide.is_none() {
        return Ok(None);
    }
    let mut refreshed = None;
    let current = if refresh {
        let fitted = smooth_interior(
            ctx,
            origin,
            guide.as_ref().unwrap().as_ref().map_err(|&e| e)?,
            budget,
        )?;
        let updates: Vec<_> = interior_updates(origin, &fitted).collect();
        let phase = ctx.with_mesh(&ctx.mesh.updated(&updates)?)?;
        refreshed = Some(fitted);
        phase
    } else {
        ctx.shared()
    };
    if let Some(rows) = donors
        && (rows.len() != origin.created.len()
            || rows
                .iter()
                .flatten()
                .any(|&f| f >= source.flags.hidden_faces.len()))
    {
        return Err(Error::Invalid("Invalid retained fill records").into());
    }
    let donors = donors.unwrap_or_else(|| std::slice::from_ref(&replaced));
    let mut moved = if original_surface && move_boundary {
        let (moved, failure) = finish_owned(
            &current,
            source,
            origin.rings.iter().flatten().copied().collect(),
            replaced.clone(),
            faces.clone(),
            layers,
            move_boundary,
            maps.clone(),
            tangent,
            true,
            true,
            donors,
            &mut [],
            budget,
        )?;
        if let Some(failure) = failure {
            return Err(Problem::Projection(failure));
        }
        moved
    } else if layers > 0 || move_boundary {
        let repair = current.eligibility(budget)?;
        let retain = (!maps.is_empty()).then(|| origin.originals.clone());
        let (mut owner, ring, _, near, preserved) = capture(
            &current,
            &repair,
            faces.clone(),
            layers,
            move_boundary,
            maps.clone(),
            retain,
            None,
            budget,
        )?;
        let tolerance = super::source::tolerance(&owner, &ring, budget)?;
        let (moved, failure) = owner.run_source_owned(
            tolerance,
            tangent,
            &near,
            &preserved.into_iter().collect(),
            None,
            super::sweep_passes(tangent),
            budget,
        )?;
        if let Some(failure) = failure {
            return Err(Problem::Projection(failure));
        }
        moved
    } else {
        Vec::new()
    };
    if settle
        && move_boundary
        && maps.is_empty()
        && let Some(Ok(guide)) = &guide
    {
        let count = moved.len();
        settle_interior(&current, guide, &mut moved, budget)?;
        if original_surface
            && moved.len() > count
            && boundary_miss(&current, source, donors, &moved, budget)?.is_some()
        {
            moved.truncate(count);
        }
    }
    let mut updates: Vec<_> = refreshed
        .iter()
        .flat_map(|fit| interior_updates(origin, fit))
        .collect();
    updates.extend(moved);
    if !updates.is_empty() {
        use crate::region_context::untangle::{exterior_contacts, worsened};
        let after = exterior_contacts(ctx, &faces.into_iter().collect(), &updates, budget)?;
        if !after.is_empty()
            && !worsened(
                &exterior_contacts(source, &replaced, &[], budget)?,
                &after,
                |f| origin.faces[f] as usize,
            )
            .is_empty()
        {
            return Err(Problem::message(
                "The retained fill would worsen a crossing with an unselected face.",
            ));
        }
    }
    Ok(Some((updates, refreshed)))
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn finish_owned(
    ctx: &RegionContext,
    source: &RegionContext,
    rims: Vec<usize>,
    replaced: BTreeSet<usize>,
    faces: Vec<usize>,
    layers: usize,
    move_boundary: bool,
    maps: crate::source_constraints::Maps,
    tangent: bool,
    replacement: bool,
    original_surface: bool,
    donors: &[BTreeSet<usize>],
    records: &mut [crate::disk_input::recovery::Record],
    budget: &Budget,
) -> Result<Finished, Problem> {
    let origin = ctx
        .origin
        .as_ref()
        .ok_or(Error::Invalid("Completed surroundings have no source maps"))?;
    if !std::sync::Arc::ptr_eq(&origin.source, &source.mesh.topology)
        || rims
            .iter()
            .any(|&v| v >= source.flags.hidden_vertices.len())
        || replaced
            .iter()
            .any(|&f| f >= source.flags.hidden_faces.len())
        || faces.iter().any(|&f| f >= ctx.flags.hidden_faces.len())
    {
        return Err(Error::Invalid("Completed surroundings belong to another source phase").into());
    }
    if replacement {
        for &f in &faces {
            budget.check()?;
            if !crate::face_checks::valid(
                &ctx.corners(f)
                    .iter()
                    .map(|&v| ctx.point(v as usize))
                    .collect::<Vec<_>>(),
            ) {
                return Err(Error::Solve("The mirrored copy of the fill folds.", 0).into());
            }
        }
    }
    if layers == 0 && !move_boundary {
        // With no movable vertices there are no surrounding orbits to acquire.
        crate::source_constraints::validate_maps(
            &maps,
            source.flags.hidden_vertices.len(),
            budget,
        )?;
        return Ok((Vec::new(), None));
    }
    source.prepare(budget)?;
    let nearby: BTreeSet<_> = rims
        .iter()
        .flat_map(|&v| source.mesh.vertex_face_rows(v).iter().map(|&f| f as usize))
        .collect();
    let mut preserved = BTreeSet::new();
    for &f in nearby.difference(&replaced) {
        budget.check()?;
        let polygon: Vec<_> = source
            .corners(f)
            .iter()
            .map(|&v| source.point(v as usize))
            .collect();
        if !crate::face_checks::valid(&polygon) && origin.faces[f] >= 0 {
            preserved.insert(origin.faces[f] as usize);
        }
    }
    let repair = ctx.eligibility(budget)?;
    let (mut owner, ring, _, nearby, preserved) = capture(
        ctx,
        &repair,
        faces,
        layers,
        move_boundary,
        maps,
        Some(origin.originals.clone()),
        Some(preserved),
        budget,
    )?;
    if owner.moving.is_empty() {
        return Ok((Vec::new(), None));
    }
    let tolerance = super::source::tolerance(&owner, &ring, budget)?;
    let original = if tangent && move_boundary && original_surface {
        let face_rows: BTreeSet<_> = owner
            .moving
            .iter()
            .map(|&v| origin.originals[owner.source_rows[v]])
            .filter(|&v| v >= 0)
            .flat_map(|v| source.mesh.vertex_face_rows(v as usize))
            .map(|&f| f as usize)
            .collect();
        let vertices: BTreeSet<_> = face_rows
            .iter()
            .flat_map(|&f| source.corners(f))
            .copied()
            .collect();
        let ids: HashMap<_, _> = vertices.iter().enumerate().map(|(i, &v)| (v, i)).collect();
        let points: Vec<_> = vertices.iter().map(|&v| source.point(v as usize)).collect();
        let polygons: Vec<_> = face_rows
            .iter()
            .map(|&f| source.corners(f).iter().map(|v| ids[v]).collect())
            .collect();
        let guide = crate::physical_relax::surface(&points, &polygons, budget)?;
        if guide.is_none() {
            return Ok((Vec::new(), None));
        }
        guide
    } else {
        None
    };
    let preserved = preserved.into_iter().collect();
    // Restart at the captured rim so every shorter sweep still projects onto
    // the original surface and applies the same symmetry and face checks.
    let mut passes = super::sweep_passes(tangent);
    let mut best = None;
    let mut cost = f64::INFINITY;
    while passes > 0 {
        let attempt = (|| -> Result<_, Problem> {
            let result = owner.run_source_owned(
                tolerance,
                tangent,
                &nearby,
                &preserved,
                original.as_ref(),
                passes,
                budget,
            )?;
            if !original_surface || !move_boundary || result.0.is_empty() {
                return Ok(Some(result));
            }
            let phase = ctx.with_mesh(&ctx.mesh.updated(&result.0)?)?;
            let (gap, target, distance) = boundary_fit(&phase, source, donors, budget)?;
            if gap <= target {
                let chosen = origin
                    .created
                    .iter()
                    .flatten()
                    .map(|&f| f as usize)
                    .collect();
                let measured =
                    crate::region_context::quality::measure(&phase, chosen, budget.remaining())?;
                let rank = measured.placement(distance, budget);
                let link = budget.journal.composition(
                    ctx,
                    &result.0,
                    records,
                    "boundary sweep",
                    crate::candidate_audit::Score::ranked(rank).term("passes", passes as f64),
                    &[],
                );
                if rank.cost < cost {
                    cost = rank.cost;
                    best = Some((result, link));
                }
            }
            Ok(None)
        })();
        match attempt {
            Ok(Some(result)) if best.is_none() => return Ok(result),
            Ok(None) => passes /= 2,
            Ok(Some(_)) => break,
            Err(Problem::Calculation(Error::Timeout)) if best.is_some() => break,
            Err(error) => return Err(error),
        }
    }
    if let Some((result, link)) = best {
        if let Some(record) = records.first_mut() {
            record.6.as_mut().unwrap_or(&mut record.5).candidate = Some(link);
        }
        return Ok(result);
    }
    Ok((Vec::new(), None))
}

pub(crate) fn boundary_miss(
    ctx: &RegionContext,
    source: &RegionContext,
    donors: &[BTreeSet<usize>],
    moved: &[(usize, Point)],
    budget: &Budget,
) -> Result<Option<(f64, f64)>, Error> {
    let phase = ctx.with_mesh(&ctx.mesh.updated(moved)?)?;
    let (gap, target, _) = boundary_fit(&phase, source, donors, budget)?;
    Ok((gap > target).then_some((gap, target)))
}

fn boundary_fit(
    phase: &RegionContext,
    source: &RegionContext,
    donors: &[BTreeSet<usize>],
    budget: &Budget,
) -> Result<(f64, f64, f64), Error> {
    let origin = phase
        .origin
        .as_ref()
        .ok_or(Error::Invalid("Missing completed fill origin"))?;
    let mut regions = Vec::new();
    if donors.len() == origin.created.len() {
        for (before, after) in donors.iter().zip(origin.created.iter()) {
            regions.push((before.clone(), after.iter().map(|&v| v as usize).collect()));
        }
    } else {
        // Without retained records only the union of the donor faces is known.
        regions.push((
            donors.iter().flatten().copied().collect(),
            origin
                .created
                .iter()
                .flatten()
                .map(|&v| v as usize)
                .collect(),
        ));
    }
    crate::disk_input::composed_fit_excess(source, phase, regions, budget)
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn phase(
    owner: &LocalRelaxation,
    repair: &RepairContext,
    maps: impl Into<crate::source_constraints::Maps>,
    originals: std::sync::Arc<Vec<i32>>,
    vertices: std::sync::Arc<Vec<i32>>,
    excluded: HashSet<usize>,
    protected: HashSet<usize>,
    boundary: Vec<usize>,
    budget: &Budget,
) -> Result<(LocalRelaxation, Vec<usize>), Problem> {
    let maps = maps.into();
    let mesh = owner
        .source_mesh
        .as_ref()
        .ok_or(Error::Invalid("Phase surroundings have no source"))?;
    let count = mesh.positions.len() / 3;
    let source_count = vertices.len();
    if !repair.belongs_to(mesh)
        || originals.len() != count
        || vertices.iter().any(|&v| v < -1 || v >= count as i32)
        || originals
            .iter()
            .any(|&v| v < -1 || v >= source_count as i32)
        || protected.iter().chain(&boundary).any(|&v| v >= count)
    {
        return Err(Error::Invalid("Invalid phase surroundings correspondence").into());
    }
    crate::source_constraints::validate_maps(&maps, source_count, budget)?;
    let active = |v: usize| originals[v] >= 0 && !excluded.contains(&(originals[v] as usize));
    let mut cache: HashMap<usize, Vec<(usize, u8)>> = HashMap::new();
    let mut orbit = |v: usize| -> Result<Vec<(usize, u8)>, Problem> {
        budget.check()?;
        if !active(v) {
            return Ok(vec![(v, 0)]);
        }
        if let Some(group) = cache.get(&v) {
            return Ok(group.clone());
        }
        let group = crate::source_reflection::mapped_orbit(originals[v] as usize, &maps)
            .map_err(|error| Problem::Symmetry(error.surroundings_message()))?;
        let group = group
            .into_iter()
            .map(|(v, m)| {
                vertices
                    .get(v)
                    .filter(|&&row| row >= 0)
                    .map(|&row| (row as usize, m))
                    .ok_or(Problem::Symmetry(
                        "The circle overlaps a mirrored interior being replaced.",
                    ))
            })
            .collect::<Result<Vec<_>, _>>()?;
        cache.insert(v, group.clone());
        Ok(group)
    };
    let mut moving = Vec::new();
    for &v in &owner.moving {
        let v = owner.source_rows[v];
        if !orbit(v)?
            .iter()
            .any(|&(v, _)| protected.contains(&v) || repair.geometry_hidden(v))
        {
            moving.push(v);
        }
    }
    let mut pending = HashSet::new();
    let mut groups = Vec::new();
    for &v in &moving {
        if active(v) && !pending.contains(&v) {
            let group = orbit(v)?;
            pending.extend(group.iter().map(|&(v, _)| v));
            groups.push(group);
        }
    }
    let mut result = LocalRelaxation::from_source(
        mesh,
        moving.clone(),
        pending.iter().copied().collect(),
        None,
        budget,
    )?;
    let point = |v: usize| mesh.point(v);
    result
        .set_source_reflection(
            groups,
            pending
                .iter()
                .filter(|&&v| repair.hidden[v])
                .copied()
                .collect(),
            pending
                .iter()
                .filter(|&&v| repair.open_rim[v])
                .copied()
                .collect(),
            Some(pending.clone()),
            boundary,
            MIRROR_DISTANCE,
            pending.iter().map(|&v| (v, point(v))).collect(),
        )
        .map_err(|_| Error::Invalid("Invalid phase surroundings projection"))?;
    Ok((result, moving))
}
struct Matches<'a> {
    ctx: &'a RegionContext,
    maps: crate::source_constraints::Maps,
    originals: Option<std::sync::Arc<Vec<i32>>>,
    retained_copies: Option<std::sync::Arc<Vec<i32>>>,
    copies: HashMap<i32, usize>,
    points: Vec<[f64; 3]>,
    rows: Vec<usize>,
    tree: Option<Box<Node>>,
    matched: HashMap<(usize, usize), usize>,
    groups: HashMap<usize, Vec<(usize, u8)>>,
}
impl Matches<'_> {
    fn positional(&self, v: usize, axis: usize) -> Option<usize> {
        let mut target = self.ctx.point(v).map(f64::from);
        target[axis] = -target[axis];
        let mut found = Vec::new();
        self.tree
            .as_ref()?
            .within(&self.points, target, MIRROR_DISTANCE, &mut found);
        (found.len() == 1).then(|| self.rows[found[0]])
    }
    fn other(&mut self, v: usize, axis: usize, budget: &Budget) -> Result<usize, Problem> {
        budget.check()?;
        if let Some(&other) = self.matched.get(&(v, axis)) {
            return Ok(other);
        }
        let map = &self.maps.iter().find(|(a, _)| *a == axis).unwrap().1;
        let preferred = if let Some(originals) = &self.originals {
            let old = originals[v];
            (old >= 0).then(|| map[old as usize]).and_then(|other| {
                if let Some(rows) = &self.retained_copies {
                    rows.get(other as usize)
                        .filter(|&&v| v >= 0)
                        .map(|&v| v as usize)
                } else {
                    self.copies.get(&other).copied()
                }
            })
        } else {
            if map.get(v).is_some_and(|&v| v < 0) {
                return Err(Problem::Symmetry(
                    "The surroundings contain a vertex without a mirror.",
                ));
            }
            map.get(v).filter(|&&v| v >= 0).map(|&v| v as usize)
        };
        let matched = preferred
            .or_else(|| {
                self.positional(v, axis)
                    .filter(|&other| self.positional(other, axis) == Some(v))
            })
            .ok_or(Problem::Symmetry(
                "The surroundings contain a vertex without a mirror.",
            ))?;
        self.matched.insert((v, axis), matched);
        Ok(matched)
    }
    fn orbit(&mut self, v: usize, budget: &Budget) -> Result<Vec<(usize, u8)>, Problem> {
        if let Some(group) = self.groups.get(&v) {
            return Ok(group.clone());
        }
        let axes: Vec<_> = self.maps.iter().map(|(a, _)| *a).collect();
        let mut group = vec![(v, 0)];
        for &axis in &axes {
            for (other, mask) in group.clone() {
                group.push((self.other(other, axis, budget)?, mask | (1 << axis)));
            }
        }
        for &(other, mask) in &group {
            for &axis in &axes {
                if self.other(other, axis, budget)?
                    != group
                        .iter()
                        .find(|(_, m)| *m == mask ^ (1 << axis))
                        .unwrap()
                        .0
                {
                    return Err(Problem::Symmetry(
                        "The enabled symmetry axes give conflicting matches.",
                    ));
                }
            }
        }
        self.groups.insert(v, group.clone());
        Ok(group)
    }
}
#[allow(clippy::too_many_arguments)]
pub(crate) fn capture(
    ctx: &RegionContext,
    repair: &RepairContext,
    faces: Vec<usize>,
    layers: usize,
    move_boundary: bool,
    maps: impl Into<crate::source_constraints::Maps>,
    originals: Option<std::sync::Arc<Vec<i32>>>,
    preserved: Option<BTreeSet<usize>>,
    budget: &Budget,
) -> Result<Captured, Problem> {
    ctx.prepare(budget)?;
    if faces.iter().any(|&f| f >= ctx.flags.hidden_faces.len())
        || preserved
            .as_ref()
            .is_some_and(|p| p.iter().any(|&f| f >= ctx.flags.hidden_faces.len()))
    {
        return Err(Error::Invalid("Invalid completed boundary source").into());
    }
    let faces: BTreeSet<_> = faces.into_iter().collect();
    let facts = ctx.facts(&faces, budget)?;
    let ring: BTreeSet<_> = facts.boundary.iter().flat_map(|&e| ctx.ends(e)).collect();
    let mut interior: HashSet<_> = facts.vertices.difference(&ring).copied().collect();
    let nearby: BTreeSet<_> = ring
        .iter()
        .flat_map(|&v| ctx.mesh.vertex_face_rows(v).iter().map(|&f| f as usize))
        .chain(faces.iter().copied())
        .collect();
    let preserved = if let Some(p) = preserved {
        p.difference(&faces).copied().collect()
    } else {
        let mut p = BTreeSet::new();
        for &f in nearby.difference(&faces) {
            budget.check()?;
            if !crate::face_checks::valid(
                &ctx.corners(f)
                    .iter()
                    .map(|&v| ctx.point(v as usize))
                    .collect::<Vec<_>>(),
            ) {
                p.insert(f);
            }
        }
        p
    };
    interior.extend(
        preserved
            .iter()
            .flat_map(|&f| ctx.corners(f).iter().map(|&v| v as usize)),
    );
    let slides = boundary_slides(ctx, &faces, &ring, &facts.boundary, budget)?;
    let mut captured = from_ring(
        ctx,
        repair,
        ring,
        interior,
        layers,
        move_boundary,
        maps,
        originals,
        Some(nearby),
        preserved,
        budget,
    )?;
    captured.0.set_slides(&slides);
    Ok(captured)
}

/// Boundary vertices with no vertex off the ring on one side of the boundary, with their
/// two boundary neighbours: an open mesh rim, or a ring bordered only by an n-gon. Nothing
/// on that side balances the pull of the other, so Relax Boundary slides them only along
/// the boundary (`boundary_slides` in Python).
fn boundary_slides(
    ctx: &RegionContext,
    faces: &BTreeSet<usize>,
    ring: &BTreeSet<usize>,
    boundary: &BTreeSet<usize>,
    budget: &Budget,
) -> Result<HashMap<usize, (usize, usize)>, Problem> {
    let mut along: HashMap<usize, Vec<usize>> = HashMap::new();
    for &edge in boundary {
        let ends: Vec<usize> = ctx.ends(edge).into_iter().collect();
        if let [a, b] = ends[..] {
            along.entry(a).or_default().push(b);
            along.entry(b).or_default().push(a);
        }
    }
    let mut slides = HashMap::new();
    for &v in ring {
        budget.check()?;
        let (mut inside, mut outside) = (false, false);
        for &f in ctx.mesh.vertex_face_rows(v) {
            let f = f as usize;
            let off_ring = ctx
                .corners(f)
                .iter()
                .any(|&w| !ring.contains(&(w as usize)));
            if faces.contains(&f) {
                inside |= off_ring;
            } else {
                outside |= off_ring;
            }
        }
        if !(inside && outside)
            && let Some(&[a, b]) = along.get(&v).map(Vec::as_slice)
        {
            slides.insert(v, (a, b));
        }
    }
    Ok(slides)
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn from_ring(
    ctx: &RegionContext,
    repair: &RepairContext,
    ring: BTreeSet<usize>,
    interior: HashSet<usize>,
    layers: usize,
    move_boundary: bool,
    maps: impl Into<crate::source_constraints::Maps>,
    originals: Option<std::sync::Arc<Vec<i32>>>,
    nearby: Option<BTreeSet<usize>>,
    preserved: BTreeSet<usize>,
    budget: &Budget,
) -> Result<Captured, Problem> {
    let maps = maps.into();
    ctx.prepare(budget)?;
    let nearby = nearby.unwrap_or_else(|| {
        ring.iter()
            .filter(|&&v| v < ctx.flags.hidden_vertices.len())
            .flat_map(|&v| ctx.mesh.vertex_face_rows(v).iter().map(|&f| f as usize))
            .collect()
    });
    let count = ctx.flags.hidden_vertices.len();
    let mut axes = HashSet::new();
    if !repair.belongs_to(&ctx.mesh)
        || maps.iter().any(|(a, m)| {
            *a > 2 || !axes.insert(*a) || m.iter().any(|&v| v < -1 || v >= m.len() as i32)
        })
        || originals.as_ref().is_some_and(|o| {
            o.len() != count
                || o.iter()
                    .any(|&v| v < -1 || maps.iter().any(|(_, m)| v >= m.len() as i32))
        })
        || originals.is_none() && maps.iter().any(|(_, m)| !m.is_empty() && m.len() != count)
        // Composed maps index one another, so every supplied column has one length.
        || maps
            .iter()
            .filter(|(_, m)| !m.is_empty())
            .map(|(_, m)| m.len())
            .collect::<HashSet<_>>()
            .len()
            > 1
        || ring.iter().chain(&interior).any(|&v| v >= count)
        || nearby
            .iter()
            .chain(&preserved)
            .any(|&f| f >= ctx.flags.hidden_faces.len())
    {
        return Err(Error::Invalid("Invalid completed boundary source").into());
    }
    let mut reached: HashSet<_> = ring.iter().chain(&interior).copied().collect();
    let mut frontier: Vec<_> = ring.iter().copied().collect();
    let mut moving = if move_boundary {
        ring.clone()
    } else {
        BTreeSet::new()
    };
    for _ in 0..layers {
        frontier = repair.next_layer(&frontier, &reached, budget)?;
        if frontier.is_empty() {
            break;
        }
        reached.extend(&frontier);
        moving.extend(&frontier);
    }
    if move_boundary && !crate::region_context::bands::manifold(ctx, ring.clone(), budget)? {
        return Err(Problem::message(
            "The boundary touches nonmanifold geometry. Keep Relax Boundary off, or repair those connections first.",
        ));
    }
    let mut low = [f32::INFINITY; 3];
    let mut high = [f32::NEG_INFINITY; 3];
    for &v in &reached {
        let p = ctx.point(v);
        for a in 0..3 {
            low[a] = low[a].min(p[a]);
            high[a] = high[a].max(p[a]);
        }
    }
    let masks: Vec<usize> = (0..8)
        .filter(|mask| (0..3).all(|a| mask & (1 << a) == 0 || axes.contains(&a)))
        .collect();
    let margin = (MIRROR_DISTANCE * (axes.len() + 2) as f64) as f32;
    let mut points = Vec::new();
    let mut rows = Vec::new();
    if !maps.is_empty() {
        for v in 0..count {
            if v % 1024 == 0 {
                budget.check()?;
            }
            let p = ctx.point(v);
            if masks.iter().any(|&mask| {
                (0..3).all(|a| {
                    let (lo, hi) = if mask & (1 << a) != 0 {
                        (-high[a], -low[a])
                    } else {
                        (low[a], high[a])
                    };
                    p[a] >= lo - margin && p[a] <= hi + margin
                })
            }) {
                points.push(p.map(f64::from));
                rows.push(v);
            }
        }
    }
    let tree = Node::build(&mut (0..points.len()).collect::<Vec<_>>(), &points, 0);
    let retained_copies = originals.as_ref().and_then(|rows| {
        let origin = ctx.origin.as_ref()?;
        std::sync::Arc::ptr_eq(rows, &origin.originals).then(|| origin.vertices.clone())
    });
    let mut copies = HashMap::new();
    if !maps.is_empty()
        && retained_copies.is_none()
        && let Some(rows) = &originals
    {
        for (i, &original) in rows.iter().enumerate() {
            if i.is_multiple_of(1024) {
                budget.check()?;
            }
            if original >= 0 {
                copies.insert(original, i);
            }
        }
    }
    let mut matches = Matches {
        ctx,
        maps,
        originals,
        retained_copies,
        copies,
        points,
        rows,
        tree,
        matched: HashMap::new(),
        groups: HashMap::new(),
    };
    let mut groups = Vec::new();
    let mut pending = BTreeSet::new();
    if matches.maps.is_empty() {
        moving.retain(|v| !interior.contains(v) && !repair.geometry_hidden(*v));
    } else {
        let mut protected = HashSet::new();
        for &v in interior
            .iter()
            .chain(ring.iter().filter(|_| !move_boundary))
        {
            protected.extend(matches.orbit(v, budget)?.iter().map(|&(v, _)| v));
        }
        for v in moving.iter().copied().collect::<Vec<_>>() {
            let group = matches.orbit(v, budget)?;
            if group.iter().any(|(v, _)| protected.contains(v)) {
                for (v, _) in group {
                    moving.remove(&v);
                }
            } else {
                moving.extend(group.iter().map(|&(v, _)| v));
            }
        }
        moving.retain(|v| !interior.contains(v));
        for v in moving.iter().copied().collect::<Vec<_>>() {
            if matches
                .orbit(v, budget)?
                .iter()
                .any(|&(v, _)| repair.geometry_hidden(v))
            {
                moving.remove(&v);
            }
        }
        for &v in &moving {
            if pending.contains(&v) {
                continue;
            }
            let group = matches.orbit(v, budget)?;
            pending.extend(group.iter().map(|&(v, _)| v));
            groups.push(group);
        }
    }
    let movable: Vec<_> = moving.into_iter().collect();
    let mut owner = LocalRelaxation::from_source(
        &ctx.mesh,
        movable.clone(),
        pending.iter().copied().collect(),
        None,
        budget,
    )?;
    if !groups.is_empty() {
        let hidden = pending
            .iter()
            .filter(|&&v| repair.hidden[v])
            .copied()
            .collect();
        let open = pending
            .iter()
            .filter(|&&v| repair.open_rim[v])
            .copied()
            .collect();
        let base: Vec<(usize, Point)> = pending.iter().map(|&v| (v, ctx.point(v))).collect();
        owner
            .set_source_reflection(
                groups,
                hidden,
                open,
                None,
                Vec::new(),
                MIRROR_DISTANCE,
                base,
            )
            .map_err(|_| Error::Invalid("Invalid prepared boundary reflection"))?;
    }
    Ok((
        owner,
        ring.into_iter().collect(),
        movable,
        nearby.into_iter().collect(),
        preserved,
    ))
}
