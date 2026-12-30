// SPDX-License-Identifier: CC0-1.0
//! Completed-patch boundary, source-preferred correspondence and surrounding ownership.
use super::LocalRelaxation;
use crate::Position;
use crate::orbits::Member;
use crate::region_context::{KeptRows, SourceRows};
use crate::row_case::{Mirrored, Provenance};
use crate::row_source::FitRegion;
use crate::{
    budget::Budget,
    errors::Error,
    geometric::Node,
    region_context::{Problem, RegionContext},
    repair_topology::RepairContext,
};
use std::collections::{BTreeSet, HashMap, HashSet};
/// A boundary relaxation ready to run: its owner, the boundary ring, the faces it may
/// fold, and the faces it must leave unchanged.
pub struct Captured {
    pub owner: LocalRelaxation,
    pub ring: Vec<usize>,
    pub nearby: Vec<usize>,
    pub preserved: BTreeSet<usize>,
}
use crate::reflection::MIRROR_DISTANCE;
/// The surrounding vertices a relaxation moved, and a projection failure of them.
pub struct Finished {
    pub moved: Vec<Position>,
    pub failure: Option<crate::orbits::Failure>,
}
/// Relax a composed fill's surroundings again for Adjust Last Operation. Returns the moved
/// vertices, or `None` when the fill was not composed from `source`.
#[allow(clippy::too_many_arguments)]
pub fn refinish(
    ctx: &RegionContext,
    source: &RegionContext,
    layers: usize,
    move_boundary: bool,
    maps: crate::source_constraints::Maps,
    tangent: bool,
    donors: Option<&[BTreeSet<usize>]>,
    budget: &Budget,
) -> Result<Option<Vec<Position>>, Problem> {
    let Some(origin) = ctx
        .origin
        .as_ref()
        .filter(|origin| std::sync::Arc::ptr_eq(&origin.source, &source.mesh.topology))
    else {
        return Ok(None);
    };
    let replaced: BTreeSet<_> = origin.faces.removed().collect();
    let faces: Vec<_> = origin
        .created
        .iter()
        .flatten()
        .map(|&f| f as usize)
        .collect();
    if let Some(rows) = donors
        && (rows.len() != origin.created.len()
            || rows
                .iter()
                .flatten()
                .any(|&f| f >= source.flags.hidden.faces.len()))
    {
        return Err(Error::Invalid("Invalid retained fill records").into());
    }
    let donors = donors.unwrap_or_else(|| std::slice::from_ref(&replaced));
    let moved = if move_boundary {
        let Finished { moved, failure } = finish_owned(
            ctx,
            source,
            origin.rings.iter().flatten().copied().collect(),
            replaced.clone(),
            faces.clone(),
            layers,
            move_boundary,
            maps.clone(),
            tangent,
            true,
            donors,
            &mut [],
            budget,
        )?;
        if let Some(failure) = failure {
            return Err(Problem::Projection(failure));
        }
        moved
    } else if layers > 0 {
        let repair = ctx.eligibility(budget)?;
        let retain = (!maps.is_empty()).then(|| origin.originals.clone());
        let Captured {
            mut owner,
            ring,
            nearby: near,
            preserved,
        } = capture(
            ctx,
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
        let Finished { moved, failure } = owner.run_source_owned(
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
    if !moved.is_empty() {
        use crate::region_context::untangle::{exterior_contacts, source_contacts, worsened};
        let after = exterior_contacts(ctx, &faces.into_iter().collect(), &moved, budget)?;
        if !after.is_empty()
            && !worsened(&source_contacts(source, &replaced, budget)?, &after, &|f| {
                origin.faces.get(f)
            })
            .is_empty()
        {
            return Err(Problem::message(
                "The retained fill would worsen a crossing with an unselected face.",
            ));
        }
    }
    Ok(Some(moved))
}

#[allow(clippy::too_many_arguments)]
pub fn finish_owned(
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
    donors: &[BTreeSet<usize>],
    records: &mut [crate::recovery_disk::Record],
    budget: &Budget,
) -> Result<Finished, Problem> {
    let origin = ctx
        .origin
        .as_ref()
        .ok_or(Error::Invalid("Completed surroundings have no source maps"))?;
    if !std::sync::Arc::ptr_eq(&origin.source, &source.mesh.topology)
        || rims
            .iter()
            .any(|&v| v >= source.flags.hidden.vertices.len())
        || replaced
            .iter()
            .any(|&f| f >= source.flags.hidden.faces.len())
        || faces.iter().any(|&f| f >= ctx.flags.hidden.faces.len())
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
                return Err(Error::Solve {
                    message: "The mirrored copy of the fill folds.",
                    reasons: 0,
                }
                .into());
            }
        }
    }
    if layers == 0 && !move_boundary {
        // With no movable vertices there are no surrounding orbits to acquire.
        crate::source_constraints::validate_maps(
            &maps,
            source.flags.hidden.vertices.len(),
            budget,
        )?;
        return Ok(Finished {
            moved: Vec::new(),
            failure: None,
        });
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
        if !crate::face_checks::valid(&polygon) {
            preserved.extend(origin.faces.get(f).kept());
        }
    }
    let repair = ctx.eligibility(budget)?;
    let Captured {
        mut owner,
        ring,
        nearby,
        preserved,
    } = capture(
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
        return Ok(Finished {
            moved: Vec::new(),
            failure: None,
        });
    }
    let tolerance = super::source::tolerance(&owner, &ring, budget)?;
    let original = if tangent && move_boundary && replacement {
        let face_rows: BTreeSet<_> = owner
            .moving
            .iter()
            .filter_map(|&v| origin.originals.get(owner.source_rows[v]).source())
            .flat_map(|v| source.mesh.vertex_face_rows(v))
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
            return Ok(Finished {
                moved: Vec::new(),
                failure: None,
            });
        }
        guide
    } else {
        None
    };
    let preserved = preserved.into_iter().collect();
    // Take the longest sweep that keeps the fill within the Surface Fit Target.
    // Restart at the captured rim so every shorter sweep still projects onto
    // the original surface and applies the same symmetry and face checks.
    let mut passes = super::sweep_passes(tangent);
    while passes > 0 {
        let result = owner.run_source_owned(
            tolerance,
            tangent,
            &nearby,
            &preserved,
            original.as_ref(),
            passes,
            budget,
        )?;
        if !replacement || !move_boundary || result.moved.is_empty() {
            return Ok(result);
        }
        let phase = ctx.with_mesh(&ctx.mesh.updated(&result.moved)?)?;
        let BoundaryFit {
            gap,
            target,
            source_gap: distance,
        } = boundary_fit(&phase, source, donors, budget)?;
        if gap <= target {
            let chosen = origin
                .created
                .iter()
                .flatten()
                .map(|&f| f as usize)
                .collect();
            let measured = crate::region_quality::measure(&phase, chosen, budget.remaining())?;
            let rank = crate::fill_score::Rank::measured(
                Default::default(),
                measured.measures(Default::default(), distance.into(), 0),
                budget,
            );
            let link = crate::recovery_disk::record_composition(
                &budget.journal,
                ctx,
                &result.moved,
                records,
                "boundary sweep",
                crate::candidate_audit::Score::ranked(rank).term("passes", passes as f64),
                &[],
            );
            if let Some(record) = records.first_mut() {
                record.layout.candidate = Some(link);
            }
            return Ok(result);
        }
        passes /= 2;
    }
    Ok(Finished {
        moved: Vec::new(),
        failure: None,
    })
}

/// How far a relaxed fill's border strays from the source surface.
struct BoundaryFit {
    /// Composed surface gap; infinite when the relaxation folds the fill.
    gap: f64,
    /// The gap the fill may reach and still fit.
    target: f64,
    /// Distance from the source surface used to rank placements.
    source_gap: f64,
}

fn boundary_fit(
    phase: &RegionContext,
    source: &RegionContext,
    donors: &[BTreeSet<usize>],
    budget: &Budget,
) -> Result<BoundaryFit, Error> {
    let origin = phase
        .origin
        .as_ref()
        .ok_or(Error::Invalid("Missing completed fill origin"))?;
    let mut regions = Vec::new();
    if donors.len() == origin.created.len() {
        for (before, after) in donors.iter().zip(origin.created.iter()) {
            regions.push(FitRegion {
                donors: before.clone(),
                created: after.iter().map(|&v| v as usize).collect(),
            });
        }
    } else {
        // Without retained records only the union of the donor faces is known.
        regions.push(FitRegion {
            donors: donors.iter().flatten().copied().collect(),
            created: origin
                .created
                .iter()
                .flatten()
                .map(|&v| v as usize)
                .collect(),
        });
    }
    // A relaxation that folds the fill misses the surface; the caller keeps the fill as it was.
    let fit = crate::row_source::composed_fit_excess(source, phase, regions, budget)?;
    Ok(if fit.folded {
        BoundaryFit {
            gap: f64::INFINITY,
            target: 0.,
            source_gap: f64::INFINITY,
        }
    } else {
        BoundaryFit {
            gap: fit.gap,
            target: fit.target,
            source_gap: fit.source_gap,
        }
    })
}

#[allow(clippy::too_many_arguments)]
pub fn phase(
    owner: &LocalRelaxation,
    repair: &RepairContext,
    maps: crate::source_constraints::Maps,
    originals: SourceRows,
    vertices: KeptRows,
    excluded: HashSet<usize>,
    protected: HashSet<usize>,
    boundary: Vec<usize>,
    budget: &Budget,
) -> Result<LocalRelaxation, Problem> {
    let mesh = owner
        .source_mesh
        .as_ref()
        .ok_or(Error::Invalid("Phase surroundings have no source"))?;
    let count = mesh.positions.len() / 3;
    let source_count = vertices.len();
    if !repair.belongs_to(mesh)
        || originals.len() != count
        || !vertices.names_within(count)
        || !originals.names_within(source_count)
        || protected.iter().chain(&boundary).any(|&v| v >= count)
    {
        return Err(Error::Invalid("Invalid phase surroundings correspondence").into());
    }
    crate::source_constraints::validate_maps(&maps, source_count, budget)?;
    let active = |v: usize| {
        originals
            .get(v)
            .source()
            .is_some_and(|old| !excluded.contains(&old))
    };
    let mut cache: HashMap<usize, Vec<Member>> = HashMap::new();
    let mut orbit = |v: usize| -> Result<Vec<Member>, Problem> {
        budget.check()?;
        if !active(v) {
            return Ok(vec![Member { row: v, mask: 0 }]);
        }
        if let Some(group) = cache.get(&v) {
            return Ok(group.clone());
        }
        let old = originals
            .get(v)
            .source()
            .ok_or(Error::Invalid(crate::region_context::KEPT_ROW))?;
        let group = crate::source_reflection::mapped_orbit(old, &maps)
            .map_err(|error| Problem::Symmetry(error.surroundings_message()))?;
        let group = group
            .into_iter()
            .map(|m| {
                vertices
                    .get(m.row)
                    .kept()
                    .map(|row| Member { row, mask: m.mask })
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
            .any(|m| protected.contains(&m.row) || repair.geometry_hidden(m.row))
        {
            moving.push(v);
        }
    }
    let mut pending = HashSet::new();
    let mut groups = Vec::new();
    for &v in &moving {
        if active(v) && !pending.contains(&v) {
            let group = orbit(v)?;
            pending.extend(group.iter().map(|m| m.row));
            groups.push(group);
        }
    }
    let mut result = LocalRelaxation::from_source(
        mesh,
        moving,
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
            pending
                .iter()
                .map(|&v| Position::new(v, point(v)))
                .collect(),
        )
        .map_err(|_| Error::Invalid("Invalid phase surroundings projection"))?;
    Ok(result)
}
struct Matches<'a> {
    ctx: &'a RegionContext,
    maps: crate::source_constraints::Maps,
    originals: Option<SourceRows>,
    retained_copies: Option<KeptRows>,
    copies: HashMap<usize, usize>,
    points: Vec<[f64; 3]>,
    rows: Vec<usize>,
    tree: Option<Box<Node>>,
    matched: HashMap<(usize, usize), usize>,
    groups: HashMap<usize, Vec<Member>>,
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
        let map = &self.maps.iter().find(|m| m.axis == axis).unwrap().map;
        let preferred = if let Some(originals) = &self.originals {
            originals
                .get(v)
                .source()
                .and_then(|old| map.get(old).partner())
                .and_then(|other| {
                    if let Some(rows) = &self.retained_copies {
                        rows.at(other)?.kept()
                    } else {
                        self.copies.get(&other).copied()
                    }
                })
        } else {
            if map.at(v) == Some(Mirrored::Unpaired) {
                return Err(Problem::Symmetry(
                    "The surroundings contain a vertex without a mirror.",
                ));
            }
            map.at(v).and_then(Mirrored::partner)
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
    fn orbit(&mut self, v: usize, budget: &Budget) -> Result<Vec<Member>, Problem> {
        if let Some(group) = self.groups.get(&v) {
            return Ok(group.clone());
        }
        let axes: Vec<_> = self
            .maps
            .iter()
            .map(|crate::region_context::AxisMap { axis: a, .. }| *a)
            .collect();
        let mut group = vec![Member { row: v, mask: 0 }];
        for &axis in &axes {
            for member in group.clone() {
                group.push(Member {
                    row: self.other(member.row, axis, budget)?,
                    mask: member.mask | (1 << axis),
                });
            }
        }
        for &Member { row: other, mask } in &group {
            for &axis in &axes {
                if self.other(other, axis, budget)?
                    != group
                        .iter()
                        .find(|m| m.mask == mask ^ (1 << axis))
                        .unwrap()
                        .row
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
pub fn capture(
    ctx: &RegionContext,
    repair: &RepairContext,
    faces: Vec<usize>,
    layers: usize,
    move_boundary: bool,
    maps: crate::source_constraints::Maps,
    originals: Option<SourceRows>,
    preserved: Option<BTreeSet<usize>>,
    budget: &Budget,
) -> Result<Captured, Problem> {
    ctx.prepare(budget)?;
    if faces.iter().any(|&f| f >= ctx.flags.hidden.faces.len())
        || preserved
            .as_ref()
            .is_some_and(|p| p.iter().any(|&f| f >= ctx.flags.hidden.faces.len()))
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
    captured.owner.set_slides(&slides);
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
pub fn from_ring(
    ctx: &RegionContext,
    repair: &RepairContext,
    ring: BTreeSet<usize>,
    interior: HashSet<usize>,
    layers: usize,
    move_boundary: bool,
    maps: crate::source_constraints::Maps,
    originals: Option<SourceRows>,
    nearby: Option<BTreeSet<usize>>,
    preserved: BTreeSet<usize>,
    budget: &Budget,
) -> Result<Captured, Problem> {
    ctx.prepare(budget)?;
    let nearby = nearby.unwrap_or_else(|| {
        ring.iter()
            .filter(|&&v| v < ctx.flags.hidden.vertices.len())
            .flat_map(|&v| ctx.mesh.vertex_face_rows(v).iter().map(|&f| f as usize))
            .collect()
    });
    let count = ctx.flags.hidden.vertices.len();
    let mut axes = HashSet::new();
    if !repair.belongs_to(&ctx.mesh)
        || maps.iter().any(|entry| {
            entry.axis > 2 || !axes.insert(entry.axis) || !entry.map.names_within(entry.map.len())
        })
        || originals.as_ref().is_some_and(|o| {
            o.len() != count || maps.iter().any(|entry| !o.names_within(entry.map.len()))
        })
        || originals.is_none()
            && maps
                .iter()
                .any(|entry| !entry.map.is_empty() && entry.map.len() != count)
        // Composed maps index one another, so every supplied column has one length.
        || maps
            .iter()
            .filter(|entry| !entry.map.is_empty())
            .map(|entry| entry.map.len())
            .collect::<HashSet<_>>()
            .len()
            > 1
        || ring.iter().chain(&interior).any(|&v| v >= count)
        || nearby
            .iter()
            .chain(&preserved)
            .any(|&f| f >= ctx.flags.hidden.faces.len())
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
    if move_boundary {
        let broken = crate::region_bands::broken_fans(ctx, ring.iter().copied(), budget)?;
        if !broken.is_empty() {
            // Show Problem Vertices needs source rows; the fill composed its own.
            let source = |&v: &usize| match &ctx.origin {
                Some(origin) => origin.originals.get(v).source(),
                None => Some(v),
            };
            return Err(Problem::vertices(
                "The boundary touches nonmanifold geometry. Keep Relax Boundary off, or repair those connections first.",
                broken.iter().filter_map(source).collect::<Vec<_>>(),
            ));
        }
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
        std::sync::Arc::ptr_eq(rows.buffer(), origin.originals.buffer())
            .then(|| origin.vertices.clone())
    });
    let mut copies = HashMap::new();
    if !maps.is_empty()
        && retained_copies.is_none()
        && let Some(rows) = &originals
    {
        for (i, original) in rows.iter().enumerate() {
            if i.is_multiple_of(1024) {
                budget.check()?;
            }
            if let Provenance::Source(original) = original {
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
            protected.extend(matches.orbit(v, budget)?.iter().map(|m| m.row));
        }
        for v in moving.iter().copied().collect::<Vec<_>>() {
            let group = matches.orbit(v, budget)?;
            if group.iter().any(|m| protected.contains(&m.row)) {
                for m in group {
                    moving.remove(&m.row);
                }
            } else {
                moving.extend(group.iter().map(|m| m.row));
            }
        }
        moving.retain(|v| !interior.contains(v));
        for v in moving.iter().copied().collect::<Vec<_>>() {
            if matches
                .orbit(v, budget)?
                .iter()
                .any(|m| repair.geometry_hidden(m.row))
            {
                moving.remove(&v);
            }
        }
        for &v in &moving {
            if pending.contains(&v) {
                continue;
            }
            let group = matches.orbit(v, budget)?;
            pending.extend(group.iter().map(|m| m.row));
            groups.push(group);
        }
    }
    let mut owner = LocalRelaxation::from_source(
        &ctx.mesh,
        moving.into_iter().collect(),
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
        let base: Vec<Position> = pending
            .iter()
            .map(|&v| Position::new(v, ctx.point(v)))
            .collect();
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
    Ok(Captured {
        owner,
        ring: ring.into_iter().collect(),
        nearby: nearby.into_iter().collect(),
        preserved,
    })
}
