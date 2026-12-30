// SPDX-License-Identifier: CC0-1.0
//! What every surface-row generator shares: the source surface rows are measured against,
//! row fitting and verification, coarsening and refinement of generated rows, surface gaps
//! and fitted face widths. The generators are its child modules.
use crate::Position;
use crate::candidate_audit::Part;
use crate::fill_options::Loops;
use crate::flow::FlowTerms;
use crate::surface_projector::TriangleDistance;
use crate::vector::PolygonMesh;
use crate::vector::{distance, dot};
use crate::work_queue::SlottedLayout;
use crate::{
    Point,
    budget::Budget,
    disk_input::DiskInput,
    errors::Error,
    region_context::RegionContext,
    vector::{cross, sub},
    work_queue::Expanded,
};
use rayon::prelude::*;
use std::collections::BTreeMap;
use std::collections::BTreeSet;
use std::collections::HashMap;
use std::collections::HashSet;
use std::sync::{Arc, Mutex};
#[path = "surface_bridge.rs"]
pub mod bridge;
#[path = "surface_fan.rs"]
pub mod fan;
#[path = "surface_front.rs"]
pub mod front;
#[path = "surface_inset.rs"]
pub mod inset;
#[path = "stepped_core.rs"]
pub mod stepped_core;
#[path = "surface_strip.rs"]
pub mod strip;
#[path = "surface_grid.rs"]
pub mod surface_grid;
#[path = "transverse_rows.rs"]
pub mod transverse;

/// The cosine below which adjacent fill triangles double back on themselves (157°).
pub const DOUBLED_BACK: f32 = -0.924;
/// Fold judgement trusts the nearest source normal only for triangles whose centers lie
/// within this fraction of their spacing from the source.
pub const ON_SOURCE: f64 = 0.25;

/// An inset fill and the number of concentric loops around its core.
#[derive(Clone)]
pub struct Inset {
    pub layout: Expanded,
    pub loops: usize,
}

/// A quad diagonal, by its face and the first of the two corners it joins (0 or 1).
#[derive(Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct Diagonal {
    pub face: usize,
    pub start: usize,
}

/// How a diagonal collapse ranks: by valence damage, then by the squared length of the
/// diagonal in mean face areas, then by the diagonal itself.
pub struct MergeRank {
    pub damage: i64,
    pub span: f64,
    pub diagonal: Diagonal,
}

/// Squared diagonal lengths this close, in mean face areas, rank as equal. Reflected or
/// renumbered inputs give positions that differ by a few rounding steps, which must not
/// decide between merges a regular grid makes equally good.
const EQUAL_SPAN: f64 = 1e-3;

/// Sorts the merges best first. Spans count from the shortest of each run of equal ones.
/// Fixed steps would split a tie that happens to fall on the edge of a step.
fn rank_merges(ranked: &mut [MergeRank]) {
    ranked.sort_unstable_by(|x, y| {
        x.damage
            .cmp(&y.damage)
            .then(x.span.total_cmp(&y.span))
            .then(x.diagonal.cmp(&y.diagonal))
    });
    for run in ranked.chunk_by_mut(|x, y| x.damage == y.damage) {
        let mut start = 0;
        while start < run.len() {
            let longest = run[start].span + EQUAL_SPAN;
            // The run always holds its own first merge, even with an undefined span.
            let end = start + run[start..].partition_point(|x| x.span <= longest).max(1);
            run[start..end].sort_unstable_by_key(|x| x.diagonal);
            start = end;
        }
    }
}

/// Density-independent surface-row preparation for the disks of one coordinate phase.
/// Density trials and recovery candidates prepare a new disk per target over the same faces.
#[derive(Default)]
pub struct RowCache {
    pub grounds: Mutex<Vec<(surface_grid::Region, Arc<crate::row_mesh::Ground>)>>,
    pub grids: Mutex<Vec<(surface_grid::Key, Arc<crate::surface_field::SurfaceField>)>>,
    pub sources: Mutex<Vec<(Vec<usize>, Arc<RowSource>)>>,
    /// The faces around each border, as edge flow is measured against them.
    pub outsides: Mutex<Vec<(OutsideKey, Arc<crate::flow::OutsideContext>)>>,
    /// Ring counts whose every grid core was refused. The refusal does not depend on
    /// the requested face count, so later Density targets skip the same enumeration.
    pub inset_refusals: Mutex<Vec<(InsetKey, Error)>>,
    /// Individually refused cores survive an interrupted comparison.
    pub inset_trials: Mutex<Vec<(InsetKey, Arc<Mutex<InsetTrials>>)>>,
    /// This patch resampled for material borders.
    pub resampled: crate::layout_checks::ResampledSources,
    pub band_fields: crate::layout_checks::BandFields,
}

/// A region and the faces replaced together with it, which its surroundings leave out.
#[derive(PartialEq)]
pub struct OutsideKey {
    region: surface_grid::Region,
    replaced: Option<Arc<BTreeSet<usize>>>,
}

/// Everything an inset grid core search depends on besides the requested face count.
#[derive(Clone, PartialEq)]
pub struct InsetKey {
    pub rim: Vec<usize>,
    pub faces: Vec<usize>,
    pub masks: Vec<u8>,
    pub axes: Vec<usize>,
    pub loops: usize,
    /// The surface tolerance bits of a search preferring closer rows; None otherwise.
    pub closer_tolerance: Option<u64>,
    pub center_pole: bool,
}

/// One grid core an inset search fits: its first rim corner, its width and the cap's row
/// direction (`cap`'s `along_rows`). The derived order compares the fields in that order.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub struct CoreTrial {
    pub corner: usize,
    pub width: usize,
    pub along_rows: Option<bool>,
}

/// A composed fill's fit to its source, measured once for every caller.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct ComposedFit {
    /// The largest miss in mesh units, with the target it missed (zero pair if all pass).
    pub gap: f64,
    pub target: f64,
    /// The worst gap in border edge lengths, even for successful fits.
    pub source_gap: f64,
    /// The fill folds where its source is smooth, and Whatever Works does not allow it.
    /// A fold ranks the fill after every fill that only misses the target, but a later
    /// stage that moves its vertices may still unfold it, so only finishing
    /// (`region_finish::finish`) refuses a fill that still folds.
    pub folded: bool,
}

pub fn mix(a: Point, b: Point, t: f64) -> Point {
    std::array::from_fn(|k| (f64::from(a[k]) * (1. - t) + f64::from(b[k]) * t) as f32)
}

pub fn length(a: Point, b: Point) -> f64 {
    distance(a.map(f64::from), b.map(f64::from))
}

pub fn area(triangles: &[[Point; 3]]) -> f64 {
    use crate::vector::{cross, mathutils_length};
    triangles
        .iter()
        .map(|&[a, b, c]| 0.5 * mathutils_length(cross(sub(b, a), sub(c, a))))
        .sum()
}

pub fn perimeter(row: &[Point]) -> f64 {
    row.iter()
        .zip(row.iter().cycle().skip(1))
        .map(|(&a, &b)| length(a, b))
        .sum()
}

/// Runs on each face a cap adds, with the points it may move in place.
type FaceCheck<'a> = dyn FnMut(&mut [Point], &mut Vec<usize>) -> Result<(), Error> + 'a;

/// Transfinite grid inside an even contour. Its corners and all edge samples are shared.
pub fn cap(
    row: &[usize],
    w: usize,
    points: &mut Vec<Point>,
    faces: &mut Vec<Vec<usize>>,
    along_rows: Option<bool>,
    check: &mut FaceCheck<'_>,
) -> Result<Vec<usize>, Error> {
    let n = row.len();
    let h = n / 2 - w;
    let mut grid = vec![0; (w + 1) * (h + 1)];
    for y in 0..=h {
        for x in 0..=w {
            let i = y * (w + 1) + x;
            grid[i] = if y == 0 {
                row[x]
            } else if x == w {
                row[w + y]
            } else if y == h {
                row[2 * w + h - x]
            } else if x == 0 {
                row[n - y]
            } else {
                let sides = [row[x], row[2 * w + h - x], row[n - y], row[w + y]].map(|v| points[v]);
                let u = x as f64 / w as f64;
                let t = y as f64 / h as f64;
                let p = match along_rows {
                    Some(true) => mix(sides[2], sides[3], u),
                    Some(false) => mix(sides[0], sides[1], t),
                    None => {
                        let corners = [row[0], row[w], row[n - h], row[w + h]].map(|v| points[v]);
                        crate::vector::coons(sides, corners, u, t)
                    }
                };
                points.push(p);
                points.len() - 1
            };
            if x > 0 && y > 0 {
                let mut face = vec![grid[i - w - 2], grid[i - w - 1], grid[i], grid[i - 1]];
                check(points, &mut face)?;
                faces.push(face);
            }
        }
    }
    Ok(grid)
}

pub fn balance_area(
    disk: &DiskInput,
    layout: &Expanded,
    masks: &[u8],
    axes: &[usize],
    passes: usize,
    budget: &Budget,
) -> Result<Option<Expanded>, Error> {
    use crate::physical_relax::normal;
    use crate::vector::{cross, dot};

    let crate::adaptive::Input {
        boundary: rim,
        points,
        faces,
    } = layout.input.as_ref();
    if points.len() <= *rim || faces.iter().any(|face| face.len() != 4) {
        return Ok(None);
    }
    let tolerance = crate::reflection::MIRROR_DISTANCE;
    let Some(maps) = layout.reflection_maps(masks, tolerance, budget)? else {
        return Ok(None);
    };
    let mut fixed = vec![false; points.len()];
    fixed[..*rim].fill(true);
    for map in maps.iter() {
        for v in 0..fixed.len() {
            fixed[v] |= fixed[map[v]];
        }
    }
    let source = RowSource::shared(disk, budget)?;
    let normals: Vec<_> = faces.iter().map(|face| normal(points, face)).collect();
    let mut degree = vec![0usize; points.len()];
    for face in faces {
        for &v in face {
            degree[v] += 1;
        }
    }
    // Whole-face area can hide a collapsing corner. Distribute area over
    // the four signed corner parallelograms, whose mean is the quad area.
    let sides = |points: &[Point], face: &[usize], i: usize| {
        let edge = |j: usize| {
            crate::vector::sub(
                points[face[j]].map(f64::from),
                points[face[i]].map(f64::from),
            )
        };
        (edge((i + 1) % 4), edge((i + 3) % 4))
    };
    let measure = |points: &[Point]| {
        let normals: Vec<_> = faces.iter().map(|face| normal(points, face)).collect();
        let mean =
            normals.iter().map(|&n| dot(n, n).sqrt()).sum::<f64>() * 0.5 / faces.len() as f64;
        let areas: Vec<[f64; 4]> = faces
            .iter()
            .zip(&normals)
            .map(|(face, &n)| {
                let scale = dot(n, n).sqrt() * mean;
                std::array::from_fn(|i| {
                    let (a, b) = sides(points, face, i);
                    dot(cross(a, b), n) / scale
                })
            })
            .collect();
        let cost = areas
            .iter()
            .flatten()
            .map(|&a| a * a.max(0.01).ln())
            .sum::<f64>()
            / (4 * faces.len()) as f64;
        CornerAreas {
            normals,
            areas,
            cost,
        }
    };
    let mut fitted = points.clone();
    let mut velocity = vec![[0.; 3]; points.len()];
    for _ in 0..passes {
        budget.check()?;
        let CornerAreas {
            normals: now,
            areas,
            cost,
        } = measure(&fitted);
        let mut moves = vec![[0.; 3]; points.len()];
        for ((face, &n), areas) in faces.iter().zip(&now).zip(&areas) {
            let mut forward = [[0.; 3]; 4];
            let mut backward = [[0.; 3]; 4];
            for i in 0..4 {
                let (a, b) = sides(&fitted, face, i);
                let weight = areas[i].max(0.01).ln() * 0.5 / dot(n, n).sqrt();
                forward[i] = cross(b, n).map(|x| x * weight);
                backward[i] = cross(n, a).map(|x| x * weight);
            }
            for (i, &v) in face.iter().enumerate() {
                for (k, delta) in moves[v].iter_mut().enumerate() {
                    *delta += forward[(i + 3) % 4][k] + backward[(i + 1) % 4][k]
                        - forward[i][k]
                        - backward[i][k];
                }
            }
        }
        // Carry the previous projected displacement only while it descends.
        let direction = |v: usize| {
            std::array::from_fn(|k| {
                moves[v][k] / degree[v].max(1) as f64 - 0.92 * velocity[v][k] / 0.3
            })
        };
        let momentum = moves
            .iter()
            .enumerate()
            .map(|(v, &m)| dot(direction(v), m))
            .sum::<f64>()
            > 0.;
        let mut accepted = None;
        for step in [0.3, 0.15, 0.075, 0.03, 0.015] {
            let mut trial = fitted.clone();
            let project = |(v, p): (usize, &mut Point)| -> Result<(), Error> {
                if fixed[v] {
                    return Ok(());
                }
                let delta = if momentum {
                    direction(v)
                } else {
                    moves[v].map(|x| x / degree[v].max(1) as f64)
                };
                let target =
                    std::array::from_fn(|axis| (f64::from(p[axis]) - step * delta[axis]) as f32);
                *p = source.guide.nearest(target, budget)?.point;
                Ok(())
            };
            if trial.len() >= 512 {
                trial
                    .par_iter_mut()
                    .enumerate()
                    .with_min_len(128)
                    .try_for_each(project)?;
            } else {
                trial.iter_mut().enumerate().try_for_each(project)?;
            }
            if !masks.is_empty() {
                crate::reflection::fit_partners(&mut trial, *rim, masks, &maps);
                for (v, p) in trial.iter_mut().enumerate().filter(|(v, _)| fixed[*v]) {
                    *p = points[v];
                }
            }
            let CornerAreas {
                normals: next,
                cost: loss,
                ..
            } = measure(&trial);
            if loss < cost
                && normals.iter().zip(next).all(|(&a, b)| dot(a, b) > 0.)
                && if faces.len() >= 512 {
                    faces
                        .par_iter()
                        .with_min_len(128)
                        .all(|f| crate::face_checks::valid_indexed(&trial, f))
                } else {
                    faces
                        .iter()
                        .all(|f| crate::face_checks::valid_indexed(&trial, f))
                }
            {
                accepted = Some(trial);
                break;
            }
        }
        let Some(next) = accepted else { break };
        for ((v, a), b) in velocity.iter_mut().zip(&next).zip(&fitted) {
            *v = crate::vector::sub(a.map(f64::from), b.map(f64::from));
        }
        fitted = next;
    }
    if &fitted == points {
        return Ok(None);
    }
    let SlottedLayout { layout: fitted, .. } = verified(
        *rim,
        fitted,
        faces.clone(),
        Vec::new(),
        masks,
        axes,
        &[],
        source.area,
        &source,
        budget,
    )?;
    Ok(Some(fitted.with_origins_from(layout)))
}

/// Each quad's unnormalized normal, its four signed corner areas relative to the mean
/// face area, and the area balance cost they give.
pub struct CornerAreas {
    pub normals: Vec<[f64; 3]>,
    pub areas: Vec<[f64; 4]>,
    pub cost: f64,
}

/// Refine connected depth rows while pinning every vertex on the supplied boundary loops.
#[allow(clippy::too_many_arguments)]
pub fn refine_generated_rows(
    layout: &Expanded,
    source: &RowSource,
    masks: &[u8],
    axes: &[usize],
    wanted: f64,
    budget: &Budget,
) -> Result<Option<Expanded>, Error> {
    let crate::adaptive::Input {
        boundary,
        points: original,
        faces: polygons,
    } = layout.input.as_ref();
    let mut neighbors = vec![Vec::new(); original.len()];
    for polygon in polygons {
        for (&a, &b) in polygon.iter().zip(polygon.iter().cycle().skip(1)) {
            neighbors[a].push(b);
            neighbors[b].push(a);
        }
    }
    let mut depth = vec![usize::MAX; original.len()];
    depth[..*boundary].fill(0);
    let mut queue: std::collections::VecDeque<_> = (0..*boundary).collect();
    while let Some(v) = queue.pop_front() {
        budget.check()?;
        for &u in &neighbors[v] {
            if depth[u] == usize::MAX {
                depth[u] = depth[v] + 1;
                queue.push_back(u);
            }
        }
    }
    /// The depth-crossing edge lengths of one row level and the faces spanning it.
    #[derive(Default)]
    struct RowSpan {
        length: f64,
        faces: usize,
    }
    let mut spans = BTreeMap::<usize, RowSpan>::new();
    for polygon in polygons {
        let levels: Vec<_> = polygon.iter().map(|&v| depth[v]).collect();
        if levels.contains(&usize::MAX) {
            return Ok(None);
        }
        for k in *levels.iter().min().unwrap()..*levels.iter().max().unwrap() {
            spans.entry(k).or_default().faces += 1;
        }
        for (&a, &b) in polygon.iter().zip(polygon.iter().cycle().skip(1)) {
            if depth[a] != depth[b] {
                spans.entry(depth[a].min(depth[b])).or_default().length +=
                    length(original[a], original[b]);
            }
        }
    }
    let mut widths: Vec<_> = spans
        .into_iter()
        .map(|(level, span)| (level, span.length / span.faces as f64))
        .collect();
    widths.sort_by(|(_, a), (_, b)| b.total_cmp(a));
    let mut active = BTreeSet::new();
    let mut best = None;
    let mut count = polygons.len();
    for (level, _) in widths {
        active.insert(level);
        let mut rows = insert_surface_rows(original, polygons, &depth, &active, budget)?;
        if (rows.faces.len() as f64 - wanted).abs() < (count as f64 - wanted).abs()
            && check_cells(&rows.points, &mut rows.faces, "Invalid inserted row").is_ok()
        {
            count = rows.faces.len();
            best = Some(rows);
        } else {
            active.remove(&level);
        }
    }
    let Some(PolygonMesh { points, faces }) = best else {
        return Ok(None);
    };
    let projected = points[original.len()..]
        .iter()
        .map(|&p| source.guide.nearest(p, budget).map(|nearest| nearest.point))
        .collect::<Result<Vec<_>, _>>()?;
    let steps: &[f64] = if budget.project_rows {
        &[1.]
    } else {
        &[1., 0.5, 0.25, 0.]
    };
    let mut baseline = None;
    for &fraction in steps {
        let mut trial = points.clone();
        for ((p, &before), &after) in trial[original.len()..]
            .iter_mut()
            .zip(&points[original.len()..])
            .zip(&projected)
        {
            *p = mix(before, after, fraction);
        }
        let Some(SlottedLayout {
            layout: refined, ..
        }) = verify(
            *boundary,
            trial,
            faces.clone(),
            Vec::new(),
            masks,
            axes,
            &[],
            source.area,
            source,
            budget,
        )?
        else {
            continue;
        };
        let refined = refined.with_origins_from(layout);
        if fraction == 1. {
            return Ok(Some(refined));
        }
        // If nearest-point projection jumps across a fold, keep the new
        // stations as close to it as validity allows and check physical coverage.
        let gap = match baseline {
            Some(gap) => gap,
            None => {
                let gap = layout_gap(layout, source, budget)?;
                baseline = Some(gap);
                gap
            }
        };
        if layout_gap(&refined, source, budget)? <= gap * (1. + 1e-6) {
            return Ok(Some(refined));
        }
    }
    Ok(None)
}

pub fn insert_surface_rows(
    original: &[Point],
    polygons: &[Vec<usize>],
    depth: &[usize],
    levels: &BTreeSet<usize>,
    budget: &Budget,
) -> Result<PolygonMesh, Error> {
    let mut points = original.to_vec();
    let mut faces = Vec::new();
    let mut mid = HashMap::new();
    for polygon in polygons {
        budget.check()?;
        let mut cycle = Vec::new();
        let mut cuts = Vec::new();
        for (&a, &b) in polygon.iter().zip(polygon.iter().cycle().skip(1)) {
            cycle.push(a);
            if depth[a] == depth[b] || !levels.contains(&depth[a].min(depth[b])) {
                continue;
            }
            let v = *mid.entry(crate::vector::edge(a, b)).or_insert_with(|| {
                let row = points.len();
                points.push(mix(original[a], original[b], 0.5));
                row
            });
            cuts.push(cycle.len());
            cycle.push(v);
        }
        if cuts.is_empty() {
            faces.push(polygon.clone());
            continue;
        }
        cycle.rotate_left(cuts[0]);
        if polygon.len() == 3 {
            // A contour cuts two edges of a triangle. Its corner remains a single
            // triangle and the rest becomes a quad with the same winding.
            if cuts[1] - cuts[0] == 2 {
                faces.push(cycle[..3].to_vec());
                faces.push(vec![cycle[0], cycle[2], cycle[3], cycle[4]]);
            } else {
                faces.push(cycle[..4].to_vec());
                faces.push(vec![cycle[3], cycle[4], cycle[0]]);
            }
            continue;
        }
        if cuts.len() == 2 && cuts[1] - cuts[0] == 3 {
            faces.push(cycle[..4].to_vec());
            faces.push(vec![cycle[3], cycle[4], cycle[5], cycle[0]]);
            continue;
        }
        // A turn joins two adjacent edge stations and the opposite corner.
        // Where two rows cross, their four edge stations share the center.
        let center = crate::vector::mean(cycle.iter().step_by(2).map(|&v| points[v]));
        // Independent projection on warped quads can break reflection.
        // The average still has to pass source coverage.
        let middle = points.len();
        points.push(center);
        for j in (0..cycle.len()).step_by(2) {
            faces.push(vec![
                cycle[j],
                cycle[j + 1],
                cycle[(j + 2) % cycle.len()],
                middle,
            ]);
        }
    }
    Ok(PolygonMesh { points, faces })
}

/// The original face numbers in the order a walk from the rim's first edge meets them. Each
/// quad is turned to start at the edge the walk entered by. One layout can arrive with its
/// inner vertices and faces numbered in several ways, and ties between equal merges fall to
/// this order, so it may depend only on the rim and the connectivity.
fn number_from_rim(quads: &mut [Option<[usize; 4]>]) -> Vec<usize> {
    let mut beside = std::collections::HashMap::new();
    for (f, quad) in quads.iter().enumerate() {
        for (i, &v) in quad.iter().flatten().enumerate() {
            beside.insert((v, quad.unwrap()[(i + 1) % 4]), f);
        }
    }
    let mut order = Vec::with_capacity(quads.len());
    let mut met = vec![false; quads.len()];
    let first = beside.get(&(0, 1)).or_else(|| beside.get(&(1, 0)));
    let mut walk = std::collections::VecDeque::new();
    if let Some(&f) = first {
        met[f] = true;
        let entry = if beside.contains_key(&(0, 1)) { 0 } else { 1 };
        walk.push_back((f, entry));
    }
    while let Some((f, entry)) = walk.pop_front() {
        order.push(f);
        let Some(quad) = &mut quads[f] else { continue };
        let at = quad.iter().position(|&v| v == entry).unwrap_or(0);
        quad.rotate_left(at);
        for i in 0..4 {
            let (a, b) = (quad[i], quad[(i + 1) % 4]);
            if let Some(&g) = beside.get(&(b, a))
                && !met[g]
            {
                met[g] = true;
                walk.push_back((g, b));
            }
        }
    }
    order.extend((0..quads.len()).filter(|&f| !met[f]));
    order
}

#[allow(clippy::too_many_arguments)]
pub fn coarsen_rows(
    n: usize,
    mut points: Vec<Point>,
    mut quads: Vec<Option<[usize; 4]>>,
    source: &RowSource,
    slots: &[i32],
    masks: &[u8],
    axes: &[usize],
    wanted: f64,
    budget: &Budget,
) -> Result<Option<SlottedLayout>, Error> {
    let initial = quads.len();
    let mut alive = quads.len();
    let remove = (alive as f64 - wanted).round_ties_even();
    if remove < 1. {
        return Ok(None);
    }
    // A quad disk with n rim edges has at least n/2-1 faces.
    let remove = (remove as usize).min(alive.saturating_sub((n / 2).max(2) - 1));
    let target = alive - remove;
    let unit = source.area / initial as f64;
    let order = number_from_rim(&mut quads);
    let slots: Vec<_> = if slots.len() == initial {
        order.iter().map(|&f| slots[f]).collect()
    } else {
        slots.to_vec()
    };
    quads = order.iter().map(|&f| quads[f]).collect();
    let total = points.len();
    let mut material_edges = vec![false; total];
    let per_face = slots.len() == quads.len();
    if per_face {
        let mut primary = vec![None; total];
        for (quad, &slot) in quads.iter().zip(&slots) {
            for &v in quad.iter().flatten() {
                material_edges[v] |= *primary[v].get_or_insert(slot) != slot;
            }
        }
    }
    let incident = |quads: &[Option<[usize; 4]>]| {
        let mut rows = vec![Vec::new(); total];
        for (f, quad) in quads.iter().enumerate() {
            for &v in quad.iter().flatten() {
                rows[v].push(f);
            }
        }
        rows
    };
    let ideal: Vec<_> = incident(&quads)
        .iter()
        .enumerate()
        .map(|(v, faces)| if v < n { faces.len() as i64 } else { 4 })
        .collect();
    let mut history = Vec::new();
    // One vertex map per enabled reflection. A merge is applied together with its
    // reflected images, so the result keeps the symmetry its checks require.
    let reflect = |p: Point, mask: u8| -> Point {
        std::array::from_fn(|k| if mask >> k & 1 == 1 { -p[k] } else { p[k] })
    };
    let mut images: Vec<Vec<usize>> = Vec::with_capacity(masks.len());
    if !masks.is_empty() {
        let reach = crate::reflection::MIRROR_DISTANCE;
        let cell = |p: Point| p.map(|x| (f64::from(x) / (4. * reach)).floor() as i64);
        let mut cells: std::collections::HashMap<[i64; 3], Vec<usize>> = Default::default();
        for (i, &p) in points.iter().enumerate() {
            cells.entry(cell(p)).or_default().push(i);
        }
        for &mask in masks {
            let mut row = Vec::with_capacity(points.len());
            for &p in &points {
                budget.check()?;
                let q = reflect(p, mask);
                let [x, y, z] = cell(q);
                let (mut partner, mut nearest) = (None, f64::INFINITY);
                for key in (0..27).map(|i| [x + i % 3 - 1, y + i / 3 % 3 - 1, z + i / 9 - 1]) {
                    for &j in cells.get(&key).map_or(&[][..], Vec::as_slice) {
                        let d = length(points[j], q);
                        if d <= reach && d < nearest {
                            (partner, nearest) = (Some(j), d);
                        }
                    }
                }
                // Without a reflected partner for every vertex no merge can be paired.
                let Some(j) = partner else {
                    return Ok(None);
                };
                row.push(j);
            }
            images.push(row);
        }
    }
    while alive > target {
        budget.check()?;
        let faces = incident(&quads);
        let mut neighbors = vec![Vec::new(); points.len()];
        for (v, rows) in faces.iter().enumerate() {
            budget.check()?;
            neighbors[v].extend(rows.iter().flat_map(|&f| {
                let quad = quads[f].unwrap();
                let i = quad.iter().position(|&x| x == v).unwrap();
                [quad[(i + 1) % 4], quad[(i + 3) % 4]]
            }));
            neighbors[v].sort_unstable();
            neighbors[v].dedup();
        }
        let mut ranked = Vec::new();
        for (f, quad) in quads.iter().enumerate() {
            budget.check()?;
            let Some(quad) = quad else {
                continue;
            };
            for d in 0..2 {
                let (a, b, c, e) = (quad[d], quad[d + 1], quad[d + 2], quad[(d + 3) % 4]);
                // Both ends on the fixed rim cannot merge; a side vertex keeps a face
                // on the rim and three inside.
                if a < n && c < n
                    || material_edges[a]
                    || material_edges[c]
                    || [b, e]
                        .iter()
                        .any(|&v| faces[v].len() < if v < n { 2 } else { 4 })
                {
                    continue;
                }
                let shared = neighbors[a]
                    .iter()
                    .filter(|v| neighbors[c].binary_search(v).is_ok());
                if shared.take(3).count() != 2
                    || faces[a]
                        .iter()
                        .filter(|x| faces[c].contains(x))
                        .take(2)
                        .count()
                        != 1
                {
                    continue;
                }
                let kept = if c < n { c } else { a };
                let count = |v: usize| faces[v].len() as i64;
                let after = (count(a) + count(c) - 2 - ideal[kept]).abs()
                    + (count(b) - 1 - ideal[b]).abs()
                    + (count(e) - 1 - ideal[e]).abs();
                let before = (count(a) - ideal[a]).abs()
                    + (count(c) - ideal[c]).abs()
                    + (count(b) - ideal[b]).abs()
                    + (count(e) - ideal[e]).abs();
                let (p, q) = (points[a].map(f64::from), points[c].map(f64::from));
                let span = (p[0] - q[0]).powi(2) + (p[1] - q[1]).powi(2) + (p[2] - q[2]).powi(2);
                ranked.push(MergeRank {
                    damage: after - before,
                    span: span / unit,
                    diagonal: Diagonal { face: f, start: d },
                });
            }
        }
        rank_merges(&mut ranked);
        let mut by_corners: std::collections::HashMap<[usize; 4], usize> = Default::default();
        let mut legal = HashSet::new();
        if !images.is_empty() {
            for (f, quad) in quads.iter().enumerate() {
                if let Some(mut key) = *quad {
                    key.sort_unstable();
                    by_corners.insert(key, f);
                }
            }
            legal.extend(ranked.iter().map(|row| row.diagonal));
        }
        let mut touched = vec![false; points.len()];
        let before = alive;
        'ranked: for MergeRank {
            damage,
            diagonal: Diagonal { face: f, start: d },
            ..
        } in ranked
        {
            // Re-rank a whole grid before adding poles. Within a material
            // domain seam valences are provisional. Batch disjoint merges
            // there so that the complete joins can compete within budget.
            if alive == target || budget.whole_grid && damage > 0 && alive < before {
                break;
            }
            budget.check()?;
            // Faces around an untouched vertex are unchanged since this round's ranking.
            let Some(quad) = quads[f] else {
                continue;
            };
            let (a, c) = (quad[d], quad[d + 2]);
            let (kept, gone) = if c < n { (c, a) } else { (a, c) };
            let mut members = vec![Merge {
                diagonal: Diagonal { face: f, start: d },
                keep: kept,
                lose: gone,
                reflection: None,
            }];
            for (m, image) in images.iter().enumerate() {
                let mut key = quad.map(|v| image[v]);
                key.sort_unstable();
                let Some((g, other)) = by_corners.get(&key).and_then(|&g| quads[g].map(|q| (g, q)))
                else {
                    continue 'ranked;
                };
                let Some(at) = other.iter().position(|&v| v == image[a]) else {
                    continue 'ranked;
                };
                let diagonal = Diagonal {
                    face: g,
                    start: at % 2,
                };
                if members.iter().any(|row| row.diagonal == diagonal) {
                    continue;
                }
                // A reflection onto the face's other diagonal has no symmetric merge.
                if members.iter().any(|row| row.diagonal.face == g) || !legal.contains(&diagonal) {
                    continue 'ranked;
                }
                members.push(Merge {
                    diagonal,
                    keep: image[kept],
                    lose: image[gone],
                    reflection: Some(m),
                });
            }
            if members.len() > alive - target {
                continue;
            }
            let mut around = BTreeSet::new();
            for row in &members {
                let Diagonal { face: g, start: e } = row.diagonal;
                let Some(quad) = quads[g] else {
                    continue 'ranked;
                };
                let (x, y) = (quad[e], quad[e + 2]);
                if touched[x] || touched[y] {
                    continue 'ranked;
                }
                for v in faces[x]
                    .iter()
                    .chain(&faces[y])
                    .flat_map(|&h| quads[h].unwrap())
                {
                    if touched[v] {
                        continue 'ranked;
                    }
                    around.insert(v);
                }
            }
            // Reflected merges can share an unchanged corner. They cannot both
            // rewrite the same face or leave a shared interior corner with two faces.
            let mut edited = BTreeSet::new();
            let mut removed = BTreeMap::<usize, usize>::new();
            for &Merge {
                diagonal: Diagonal { face: g, .. },
                keep,
                lose,
                ..
            } in &members
            {
                let mut changed = faces[keep]
                    .iter()
                    .chain(&faces[lose])
                    .copied()
                    .collect::<BTreeSet<_>>();
                if changed.iter().any(|f| edited.contains(f)) {
                    continue 'ranked;
                }
                edited.append(&mut changed);
                for v in quads[g]
                    .unwrap()
                    .into_iter()
                    .filter(|&v| v != keep && v != lose)
                {
                    let count = removed.entry(v).or_default();
                    *count += 1;
                    let minimum = if v < n { 1 } else { 3 };
                    if faces[v].len() < *count + minimum {
                        continue 'ranked;
                    }
                }
            }
            let mut place = if kept < n {
                points[kept]
            } else {
                source
                    .guide
                    .nearest(mix(points[a], points[c], 0.5), budget)?
                    .point
            };
            // A merge across a mirror plane lands on it.
            for (m, image) in images.iter().enumerate() {
                if image[kept] == gone {
                    for (k, coordinate) in place.iter_mut().enumerate() {
                        if masks[m] >> k & 1 == 1 {
                            *coordinate = 0.;
                        }
                    }
                }
            }
            let saved: Vec<_> = members
                .iter()
                .map(|row| crate::Position::new(row.keep, points[row.keep]))
                .collect();
            for row in &members {
                // A reflected rim vertex keeps its own captured position.
                if row.keep >= n {
                    points[row.keep] = row
                        .reflection
                        .map_or(place, |m: usize| reflect(place, masks[m]));
                }
            }
            let mut moved = Vec::new();
            for &Merge {
                diagonal: Diagonal { face: g, start: e },
                keep,
                lose,
                ..
            } in &members
            {
                let quad = quads[g].unwrap();
                for &h in faces[quad[e]].iter().chain(&faces[quad[e + 2]]) {
                    if h != g {
                        moved.push((
                            h,
                            quads[h].unwrap().map(|v| if v == lose { keep } else { v }),
                        ));
                    }
                }
            }
            let mut sound = true;
            for (_, quad) in &moved {
                let mut face = *quad;
                if !crate::face_checks::valid_indexed(&points, &face) {
                    face.rotate_left(1);
                    if !crate::face_checks::valid_indexed(&points, &face) {
                        sound = false;
                        break;
                    }
                }
                if !source.rim_quad_unfolded(n, &points, &face, budget)? {
                    sound = false;
                    break;
                }
            }
            if !sound {
                for crate::Position {
                    vertex: v,
                    point: p,
                } in saved
                {
                    points[v] = p;
                }
                continue;
            }
            let replaced = moved
                .iter()
                .map(|&(h, _)| h)
                .chain(members.iter().map(|row| row.diagonal.face))
                .map(|face| SavedQuad {
                    face,
                    corners: quads[face].unwrap(),
                })
                .collect::<Vec<_>>();
            history.push(Undo {
                saved,
                replaced,
                alive,
            });
            for (h, quad) in moved {
                quads[h] = Some(quad);
            }
            for row in &members {
                quads[row.diagonal.face] = None;
                for image in &mut images {
                    if image[row.keep] == row.lose {
                        image[row.keep] = row.keep;
                    }
                }
            }
            alive -= members.len();
            for v in around {
                touched[v] = true;
            }
        }
        if alive == before {
            break;
        }
    }
    // A Density request can keep a smaller step when the full reduction fails.
    while alive < initial {
        budget.check()?;
        let mut ids = vec![usize::MAX; points.len()];
        let mut kept_points = points[..n].to_vec();
        let mut faces = Vec::with_capacity(alive);
        let mut labels = Vec::with_capacity(alive);
        for (v, id) in ids[..n].iter_mut().enumerate() {
            *id = v;
        }
        for (i, quad) in quads.iter().enumerate() {
            let Some(quad) = quad else { continue };
            labels.push(if per_face {
                slots[i]
            } else {
                slots.first().copied().unwrap_or(0)
            });
            faces.push(
                quad.iter()
                    .map(|&v| {
                        if ids[v] == usize::MAX {
                            ids[v] = kept_points.len();
                            kept_points.push(points[v]);
                        }
                        ids[v]
                    })
                    .collect::<Vec<_>>(),
            );
        }
        match verified(
            n,
            kept_points,
            faces,
            labels,
            masks,
            axes,
            &[],
            source.area,
            source,
            budget,
        ) {
            Ok(fitted) => return Ok(Some(fitted)),
            Err(Error::Solve { .. }) => (),
            Err(error) => return Err(error),
        }
        let Some(Undo {
            saved,
            replaced,
            alive: before,
        }) = history.pop()
        else {
            break;
        };
        for crate::Position {
            vertex: v,
            point: p,
        } in saved
        {
            points[v] = p;
        }
        for SavedQuad { face, corners } in replaced {
            quads[face] = Some(corners);
        }
        alive = before;
    }
    Ok(None)
}

/// One collapse of a symmetric merge: the diagonal, the vertex kept, the vertex merged into
/// it, and the reflection that produced it, if it is an image.
pub struct Merge {
    pub diagonal: Diagonal,
    pub keep: usize,
    pub lose: usize,
    pub reflection: Option<usize>,
}

/// What restores the coarsening to an earlier step: the moved vertex positions, the
/// rewritten faces and the face count before the step.
pub struct Undo {
    pub saved: Vec<Position>,
    pub replaced: Vec<SavedQuad>,
    pub alive: usize,
}

/// A quad slot and the corners it held before a coarsening step.
pub struct SavedQuad {
    pub face: usize,
    pub corners: [usize; 4],
}

pub fn coarsen_generated_material(
    disk: &DiskInput,
    layout: &Expanded,
    labels: &[i32],
    target: f64,
    masks: &[u8],
    axes: &[usize],
    budget: &Budget,
) -> Result<Option<SlottedLayout>, Error> {
    let crate::adaptive::Input {
        boundary: n,
        points: coords,
        faces: cells,
    } = layout.input.as_ref();
    let Some(quads) = cells
        .iter()
        .map(|face| face.as_slice().try_into().ok().map(Some))
        .collect::<Option<Vec<Option<[usize; 4]>>>>()
    else {
        return Ok(None);
    };
    let source = RowSource::shared(disk, budget)?;
    coarsen_rows(
        *n,
        coords.clone(),
        quads,
        &source,
        labels,
        masks,
        axes,
        target,
        budget,
    )
}

/// Triangulated source faces with their distance index.
pub struct RowSource {
    pub ids: Vec<[usize; 3]>,
    pub triangles: Vec<[Point; 3]>,
    pub guide: TriangleDistance,
    pub area: f64,
    /// The mean length of the border's edges, the unit surface gaps are scored in. The
    /// border is fixed for every fill, so the unit does not depend on the source's faces.
    pub unit: f64,
    pub samples: std::sync::OnceLock<Vec<Point>>,
    /// The surface prepared for contour rows, which every row count tried on it shares.
    pub domes: transverse::Domes,
    pub planar_normal: Option<Point>,
    pub checks: crate::layout_checks::LayoutChecks,
}
/// The mean length of the edges only one triangle uses, or the width of the whole surface
/// when it has no border.
fn border_edge(triangles: &[[Point; 3]], ids: &[[usize; 3]], area: f64) -> f64 {
    let mut edges: BTreeMap<(usize, usize), (usize, f64)> = BTreeMap::new();
    for (points, vertices) in triangles.iter().zip(ids) {
        for i in 0..3 {
            let j = (i + 1) % 3;
            let (a, b) = (vertices[i], vertices[j]);
            let edge = sub(points[j], points[i]).map(f64::from);
            edges
                .entry((a.min(b), a.max(b)))
                .or_insert_with(|| (0, edge.iter().map(|x| x * x).sum::<f64>().sqrt()))
                .0 += 1;
        }
    }
    let (count, length) = edges
        .into_values()
        .filter(|&(uses, _)| uses == 1)
        .fold((0, 0.), |(count, sum), (_, length)| {
            (count + 1, sum + length)
        });
    if length > 0. {
        length / f64::from(count)
    } else {
        area.sqrt()
    }
}

impl RowSource {
    pub fn new(
        ctx: &RegionContext,
        members: &BTreeSet<usize>,
        budget: &Budget,
    ) -> Result<Self, Error> {
        let mut ids = Vec::new();
        let triangles = indexed_source(ctx, members, budget, Some(&mut ids))?;
        Self::indexed(triangles, ids, budget)
    }
    pub fn indexed(
        triangles: Vec<[Point; 3]>,
        ids: Vec<[usize; 3]>,
        budget: &Budget,
    ) -> Result<Self, Error> {
        let guide = TriangleDistance::new(triangles.clone(), budget)?;
        let area = area(&triangles);
        let unit = border_edge(&triangles, &ids, area);
        let normals: Vec<_> = triangles
            .iter()
            .map(|&[a, b, c]| crate::vector::cross(sub(b, a), sub(c, a)))
            .collect();
        let sum = normals
            .iter()
            .fold([0.; 3], |sum, &n| crate::vector::add(sum, n));
        let normal = crate::vector::mathutils_normalized(sum);
        let mut planar_normal = None;
        if let Some(first) = triangles.first() {
            let (mut span_squared, mut height) = (0f32, 0f32);
            for (i, triangle) in triangles.iter().enumerate() {
                if i % 256 == 0 {
                    budget.check()?;
                }
                for &point in triangle {
                    let offset = sub(point, first[0]);
                    span_squared = span_squared.max(dot(offset, offset));
                    height = height.max(dot(offset, normal).abs());
                }
            }
            if height <= 1e-6 * span_squared.sqrt() && normals.iter().all(|&n| dot(n, normal) > 0.)
            {
                planar_normal = Some(normal);
            }
        }
        Ok(Self {
            ids,
            triangles,
            guide,
            area,
            unit,
            samples: Default::default(),
            domes: Default::default(),
            planar_normal,
            checks: Default::default(),
        })
    }

    /// How many square faces as wide as the border's mean edge cover the surface.
    pub fn border_count(&self) -> f64 {
        self.area / (self.unit * self.unit)
    }

    /// A gap of `gap` border edge lengths, in mean face widths of a fill of `count` faces.
    pub fn fill_widths(&self, gap: f64, count: usize) -> f64 {
        gap * self.unit * (count as f64 / self.area).sqrt()
    }

    /// A quad spanning only fixed rim vertices cannot be repaired by smoothing.
    /// Its two triangles must agree on which side of the local surface they face.
    /// The whole patch may be wound in either direction.
    pub fn rim_quad_unfolded(
        &self,
        n: usize,
        points: &[Point],
        face: &[usize],
        budget: &Budget,
    ) -> Result<bool, Error> {
        use crate::vector::cross;
        if face.len() != 4 || self.planar_normal.is_some() || face.iter().any(|&v| v >= n) {
            return Ok(true);
        }
        let polygon: [Point; 4] = std::array::from_fn(|i| points[face[i]]);
        let mut sign = 0.;
        for tri in crate::face_checks::triangles(&polygon) {
            let [a, b, c] = tri.map(|i| polygon[i]);
            let center = crate::vector::mean([a, b, c].into_iter());
            let normal = self.guide.nearest_normal(center, budget)?;
            let facing = dot(cross(sub(b, a), sub(c, a)), normal);
            if sign * facing < 0. {
                return Ok(false);
            }
            if facing != 0. {
                sign = facing.signum();
            }
        }
        Ok(true)
    }

    /// Check the join between adjacent triangles at the rim, including quad diagonals.
    /// A real crease can turn sharply when both triangles follow their local source.
    pub fn follows_bends(
        &self,
        n: usize,
        points: &[Point],
        faces: &[Vec<usize>],
        budget: &Budget,
    ) -> Result<bool, Error> {
        Ok(self.reversals(n, points, faces, budget)?.is_empty())
    }

    /// Whether no join among the first `n` vertices turns past a right angle where
    /// the source turns less than 60°. Fits reject only joins that double back,
    /// because later stages can still smooth a fold out.
    pub fn unfolded(
        &self,
        n: usize,
        points: &[Point],
        faces: &[Vec<usize>],
        budget: &Budget,
    ) -> Result<bool, Error> {
        Ok(self
            .turns(n, points, faces, 0., Some(ON_SOURCE), false, budget)?
            .is_empty())
    }

    /// Every corner of the two triangles at each join that `folds` judges folded.
    pub fn fold_corners(
        &self,
        points: &[Point],
        faces: &[Vec<usize>],
        budget: &Budget,
    ) -> Result<BTreeSet<usize>, Error> {
        self.turns(usize::MAX, points, faces, 0., Some(ON_SOURCE), true, budget)
    }

    /// The closest point on the source.
    pub fn nearest_point(&self, point: Point, budget: &Budget) -> Result<Point, Error> {
        Ok(self.guide.nearest(point, budget)?.point)
    }

    /// The unit normal of the nearest source feature.
    pub fn nearest_normal(&self, point: Point, budget: &Budget) -> Result<Point, Error> {
        self.guide.nearest_normal(point, budget)
    }

    /// Whether the `created` faces of `phase` fold anywhere the source is smooth.
    pub fn folds(
        &self,
        phase: &RegionContext,
        created: &BTreeSet<usize>,
        budget: &Budget,
    ) -> Result<bool, Error> {
        let fill = phase.fill_geometry(&[], &mut created.iter().map(|&f| f as i32));
        Ok(!self.unfolded(usize::MAX, &fill.points, &fill.faces, budget)?)
    }

    /// Projection can bunch the first interior row against the rim. Redistribute
    /// only the free endpoints of reversed joins, then recheck the whole layout.
    pub fn redistribute(
        &self,
        placed: &mut [Point],
        faces: &[Vec<usize>],
        bad: &BTreeSet<usize>,
        fixed: &[bool],
        budget: &Budget,
    ) -> Result<(), Error> {
        for &v in bad {
            if fixed.get(v).copied().unwrap_or(false) {
                continue;
            }
            let adjacent = faces
                .iter()
                .filter(|f| f.contains(&v))
                .flatten()
                .filter(|&&u| u != v)
                .map(|&u| placed[u]);
            let mean = crate::vector::mean(adjacent.collect::<Vec<_>>().into_iter());
            placed[v] = self.guide.nearest(mix(placed[v], mean, 0.5), budget)?.point;
        }
        Ok(())
    }

    /// Whether both triangle centers of a join lie within `on_source` of their spacing
    /// from the source; farther away, the nearest source normal says nothing about
    /// the surface under the triangle. `None` judges every join.
    pub fn lies_on(
        &self,
        center: Point,
        mid: Point,
        on_source: Option<f64>,
        budget: &Budget,
    ) -> Result<bool, Error> {
        let Some(fraction) = on_source else {
            return Ok(true);
        };
        let reach = fraction * crate::vector::mathutils_length(sub(center, mid));
        for p in [center, mid] {
            let q = self.guide.nearest(p, budget)?.point;
            if crate::vector::mathutils_length(sub(p, q)) > reach {
                return Ok(false);
            }
        }
        Ok(true)
    }

    pub fn reversals(
        &self,
        n: usize,
        points: &[Point],
        faces: &[Vec<usize>],
        budget: &Budget,
    ) -> Result<BTreeSet<usize>, Error> {
        self.turns(n, points, faces, DOUBLED_BACK, None, false, budget)
    }

    /// Rim joins whose normals meet below `limit` where the source does not turn
    /// with them; each is reported by its later vertex, or with `corners` by every
    /// corner of its two triangles.
    #[allow(clippy::too_many_arguments)]
    pub fn turns(
        &self,
        n: usize,
        points: &[Point],
        faces: &[Vec<usize>],
        limit: f32,
        on_source: Option<f64>,
        corners: bool,
        budget: &Budget,
    ) -> Result<BTreeSet<usize>, Error> {
        use crate::vector::{cross, mathutils_normalized, mean};
        let mut bad = BTreeSet::new();
        let mut edges = HashMap::new();
        for face in faces {
            budget.check()?;
            if face.iter().all(|&v| v >= n) {
                continue;
            }
            let polygon: Vec<_> = face.iter().map(|&v| points[v]).collect();
            for tri in crate::face_checks::triangles(&polygon) {
                let [x, y, z] = tri.map(|i| face[i]);
                let [a, b, c] = tri.map(|i| polygon[i]);
                let normal = mathutils_normalized(cross(sub(b, a), sub(c, a)));
                let center = mean([a, b, c].into_iter());
                for (u, v) in [(x, y), (y, z), (z, x)] {
                    if u >= n && v >= n {
                        continue;
                    }
                    if let Some(EdgeTriangle {
                        normal: prior,
                        center: mid,
                        corners: other,
                    }) = edges.remove(&(v, u))
                    {
                        // The join folds where the source under its two triangles
                        // turns less than 60°. Across a crease the nearest donor can
                        // switch sheets, so its facing sign only diagnoses a reversal
                        // if the fill doubles back.
                        let join = dot(normal, prior);
                        if join < limit {
                            let one = self.guide.nearest_normal(center, budget)?;
                            let two = self.guide.nearest_normal(mid, budget)?;
                            // A nearly edge-on donor on a tight curl has an unreliable sign.
                            let a = dot(one, normal);
                            let b = dot(two, prior);
                            if (dot(one, two) > 0.5
                                || (join < DOUBLED_BACK && a.min(b) < -0.25 && a.max(b) > 0.25))
                                && self.lies_on(center, mid, on_source, budget)?
                            {
                                if corners {
                                    bad.extend([x, y, z]);
                                    bad.extend(other);
                                } else {
                                    bad.insert(u.max(v));
                                }
                            }
                        }
                    } else {
                        edges.insert(
                            (u, v),
                            EdgeTriangle {
                                normal,
                                center,
                                corners: [x, y, z],
                            },
                        );
                    }
                }
            }
        }
        Ok(bad)
    }

    pub fn preserves_sheet(
        &self,
        points: &[Point],
        faces: &[Vec<usize>],
        budget: &Budget,
    ) -> Result<bool, Error> {
        // A curved source can legitimately turn in this projection.
        let Some(normal) = self.planar_normal else {
            return Ok(true);
        };
        let mut sign = 0.;
        let mut polygon = Vec::new();
        for face in faces {
            budget.check()?;
            polygon.clear();
            polygon.extend(face.iter().map(|&v| points[v]));
            let Some(shown) = crate::face_checks::shown_checked(&polygon, &|| budget.check())?
            else {
                return Ok(false);
            };
            for (step, [a, b, c]) in shown.enumerate() {
                if step % 256 == 0 {
                    budget.check()?;
                }
                let cross =
                    crate::vector::cross(sub(polygon[b], polygon[a]), sub(polygon[c], polygon[a]));
                let projected = dot(cross, normal);
                if projected == 0. || sign * projected < 0. {
                    return Ok(false);
                }
                sign = projected.signum();
            }
        }
        Ok(true)
    }
    /// Where the gap from the source to a fill is measured: the corners of pieces no longer
    /// than the row mesh's, so a surface left in few large faces is measured as closely as the
    /// same surface cut up. Half a border edge apart, they reach the middle of any cell as wide
    /// as a border edge.
    pub fn samples(&self, budget: &Budget) -> Result<&[Point], Error> {
        if let Some(samples) = self.samples.get() {
            return Ok(samples);
        }
        // Rounding must not decide which halves of border-length edges split again: none do.
        let limit = 1.01 * crate::row_mesh::finest(self.unit, self.area);
        let pieces = divided(&self.triangles, limit, budget)?;
        let samples = distinct(pieces.into_iter().flatten()).collect();
        Ok(self.samples.get_or_init(|| samples))
    }
    /// A finished layout's rank against `request`: every generator's layouts on this source
    /// are measured here. `labels` gives each face's material, or is empty for one material.
    pub fn rated(
        &self,
        layout: &Expanded,
        labels: &[i32],
        outside: &crate::flow::OutsideContext,
        request: crate::fill_score::Request,
        budget: &Budget,
    ) -> Result<Rated, Error> {
        let surface = self.surface_check(layout, budget)?;
        let flow = outside.rank_layout(&layout.input, &|| budget.check())?;
        self.rated_flow(layout, labels, flow, surface, request, budget)
    }

    pub fn surface_check(&self, layout: &Expanded, budget: &Budget) -> Result<SurfaceCheck, Error> {
        let crate::adaptive::Input { points, faces, .. } = layout.input.as_ref();
        Ok(SurfaceCheck {
            gap: layout_gap(layout, self, budget)?,
            folded: self.checks.folded(layout, || {
                Ok(!self.unfolded(usize::MAX, points, faces, budget)?)
            })?,
        })
    }

    /// `rated`, or the score without a surface fit where the fill has no source.
    pub fn rated_against(
        source: Option<&Self>,
        layout: &Expanded,
        outside: &crate::flow::OutsideContext,
        request: crate::fill_score::Request,
        budget: &Budget,
    ) -> Result<Rated, Error> {
        if let Some(source) = source {
            return source.rated(layout, &[], outside, request, budget);
        }
        let flow = outside.rank_layout(&layout.input, &|| budget.check())?;
        Ok(Rated::unsourced(layout, flow, request, budget))
    }

    /// `rated` for a layout whose edge flow and place on the source are already measured.
    pub fn rated_flow(
        &self,
        layout: &Expanded,
        labels: &[i32],
        flow: crate::flow::Score,
        surface: SurfaceCheck,
        request: crate::fill_score::Request,
        budget: &Budget,
    ) -> Result<Rated, Error> {
        let crate::adaptive::Input {
            boundary,
            points,
            faces,
        } = layout.input.as_ref();
        let SurfaceCheck { gap, folded } = surface;
        let width = (self.area / faces.len() as f64).sqrt();
        let free_triangles = crate::fill_score::free_triangles(budget, *boundary);
        let positions: Vec<_> = points.iter().map(|p| p.map(f64::from)).collect();
        let measures = crate::fill_score::Measures {
            fit: crate::fill_score::Fit {
                excess: (gap / (budget.surface_tolerance * width) - 1.).max(0.),
                folded,
            },
            faces: faces.len(),
            quality: flow.cost(free_triangles),
            spread: flow.cells.spread,
            shallow: request.shallow(&positions, faces),
            seam: crate::seam_crossings::cost(&positions, faces, labels, *boundary, budget)?,
            allowances: 0,
            gap: Some(gap / self.unit),
        };
        Ok(Rated {
            rank: crate::fill_score::Rank::measured(request, measures, budget),
            flow,
            gap,
            width,
            free_triangles,
        })
    }

    /// How far the layout's gap exceeds the Surface Fit Target, relative to the target.
    pub fn excess(&self, layout: &Expanded, budget: &Budget) -> Result<f64, Error> {
        let limit = budget.surface_tolerance * (self.area / layout.input.faces.len() as f64).sqrt();
        Ok((layout_gap(layout, self, budget)? / limit - 1.).max(0.))
    }

    /// The whole disk's source, built once for every disk over the same faces.
    pub fn shared(disk: &DiskInput, budget: &Budget) -> Result<Arc<Self>, Error> {
        Self::for_faces(&disk.source, &disk.faces, budget)
    }
    pub fn for_faces(
        ctx: &RegionContext,
        faces: &BTreeSet<usize>,
        budget: &Budget,
    ) -> Result<Arc<Self>, Error> {
        retained(
            &ctx.row_cache.of::<RowCache>().sources,
            faces.iter().copied().collect(),
            || Ok(Arc::new(Self::new(ctx, faces, budget)?)),
        )
    }
}

/// A fill triangle waiting at a directed edge for its neighbor across it: its unit normal,
/// its center and its corner vertices.
pub struct EdgeTriangle {
    pub normal: Point,
    pub center: Point,
    pub corners: [usize; 3],
}

/// A layout's greatest distance from its source in scene units, and whether it folds where
/// the source is smooth.
#[derive(Clone, Copy)]
pub struct SurfaceCheck {
    pub gap: f64,
    pub folded: bool,
}

/// A finished layout's rank and what it was measured from.
pub struct Rated {
    pub rank: crate::fill_score::Rank,
    pub flow: crate::flow::Score,
    /// The gap in scene units and the mean face width it is judged by.
    pub gap: f64,
    pub width: f64,
    free_triangles: usize,
}

impl Rated {
    /// The rank of a layout with no source surface to compare it with.
    pub fn unsourced(
        layout: &Expanded,
        flow: crate::flow::Score,
        request: crate::fill_score::Request,
        budget: &Budget,
    ) -> Self {
        let crate::adaptive::Input {
            boundary,
            points,
            faces,
        } = layout.input.as_ref();
        let free_triangles = crate::fill_score::free_triangles(budget, *boundary);
        let positions: Vec<_> = points.iter().map(|p| p.map(f64::from)).collect();
        let measures = crate::fill_score::Measures {
            fit: Default::default(),
            faces: faces.len(),
            quality: flow.cost(free_triangles),
            spread: flow.cells.spread,
            shallow: request.shallow(&positions, faces),
            seam: 0.,
            allowances: 0,
            gap: None,
        };
        Self {
            rank: crate::fill_score::Rank::measured(request, measures, budget),
            flow,
            gap: 0.,
            width: 0.,
            free_triangles,
        }
    }

    pub fn score(&self) -> crate::candidate_audit::Score {
        crate::candidate_audit::Score::ranked(self.rank)
            .flow(&self.flow)
            .term("expected", self.free_triangles as f64)
            .term("raw_gap", self.gap)
            .term("width", self.width)
    }
}

/// A simple projected border bounds a single sheet when all its triangles face
/// the same way in that plane. A zero projected area cannot establish a chart.
pub fn single_sheet(
    ctx: &RegionContext,
    ring: Vec<usize>,
    members: BTreeSet<usize>,
    budget: &Budget,
) -> Result<bool, Error> {
    if ring.len() < 3
        || ring.iter().any(|&v| v >= ctx.flags.hidden.vertices.len())
        || members.iter().any(|&f| f >= ctx.flags.hidden.faces.len())
    {
        return Err(Error::Invalid("Invalid source region"));
    }
    let border: Vec<_> = ring.iter().map(|&v| ctx.point(v)).collect();
    let Some(crate::circle_relax::Plane { normal, .. }) =
        crate::circle_relax::border_plane(&border)
    else {
        return Ok(false);
    };
    // Judge every triangle a face can show, so the answer does not depend on how one
    // program splits a polygon of five or more corners.
    let mut sign = 0.;
    let mut polygon = Vec::new();
    let surface = ctx.surface(members);
    for &f in &surface.faces {
        budget.check()?;
        polygon.clear();
        polygon.extend(
            surface
                .corners(f)
                .iter()
                .map(|&v| surface.mesh.point(v as usize)),
        );
        let Some(shown) = crate::face_checks::shown_checked(&polygon, &|| budget.check())? else {
            return Ok(false);
        };
        for (step, [a, b, c]) in shown.enumerate() {
            if step % 256 == 0 {
                budget.check()?;
            }
            let face =
                crate::vector::cross(sub(polygon[b], polygon[a]), sub(polygon[c], polygon[a]));
            let projected = dot(face, normal);
            if projected.abs() <= 1e-6 * crate::vector::mathutils_length(face) as f32
                || (sign != 0. && sign * projected < 0.)
            {
                return Ok(false);
            }
            sign = projected.signum();
        }
    }
    Ok(sign != 0.)
}

pub type InsetTrials = BTreeMap<CoreTrial, Error>;
use crate::region_context::retained;

pub fn source_triangles(
    ctx: &RegionContext,
    members: &BTreeSet<usize>,
    budget: &Budget,
) -> Result<Vec<[Point; 3]>, Error> {
    indexed_source(ctx, members, budget, None)
}
pub fn indexed_source(
    ctx: &RegionContext,
    members: &BTreeSet<usize>,
    budget: &Budget,
    mut ids: Option<&mut Vec<[usize; 3]>>,
) -> Result<Vec<[Point; 3]>, Error> {
    let mut source_triangles = Vec::new();
    let surface = ctx.surface(members.iter().copied());
    for &f in &surface.faces {
        budget.check()?;
        let corners = surface.corners(f);
        let pts: Vec<_> = corners
            .iter()
            .map(|&v| surface.mesh.point(v as usize))
            .collect();
        for tri in crate::tessellation::polygon_checked(&pts, &|| budget.check())? {
            source_triangles.push(tri.map(|i| pts[i]));
            if let Some(ids) = &mut ids {
                ids.push(tri.map(|i| corners[i] as usize));
            }
        }
    }
    Ok(source_triangles)
}

#[allow(clippy::too_many_arguments)]
pub fn verify(
    n: usize,
    points: Vec<Point>,
    faces: Vec<Vec<usize>>,
    materials: Vec<i32>,
    masks: &[u8],
    axes: &[usize],
    fixed: &[usize],
    area: f64,
    source: &RowSource,
    budget: &Budget,
) -> Result<Option<SlottedLayout>, Error> {
    match verified(
        n, points, faces, materials, masks, axes, fixed, area, source, budget,
    ) {
        Ok(result) => Ok(Some(result)),
        Err(Error::Solve { .. }) => Ok(None),
        Err(error) => Err(error),
    }
}

pub fn check_cells(
    points: &[Point],
    faces: &mut [Vec<usize>],
    reason: &'static str,
) -> Result<(), Error> {
    for face in faces {
        if !crate::face_checks::valid_indexed(points, face) {
            face.rotate_left(1);
            if !crate::face_checks::valid_indexed(points, face) {
                return Err(Error::Solve {
                    message: reason,
                    reasons: 0,
                });
            }
        }
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
pub fn verified(
    n: usize,
    points: Vec<Point>,
    faces: Vec<Vec<usize>>,
    materials: Vec<i32>,
    masks: &[u8],
    axes: &[usize],
    fixed: &[usize],
    area: f64,
    source: &RowSource,
    budget: &Budget,
) -> Result<SlottedLayout, Error> {
    let key = crate::layout_checks::Fitting {
        geometry: crate::layout_checks::Geometry(std::sync::Arc::new(crate::adaptive::Input {
            boundary: n,
            points,
            faces,
        })),
        masks: masks.to_vec(),
        axes: axes.to_vec(),
        fixed: fixed.to_vec(),
        closer: budget
            .prefer_closer_rows
            .then(|| crate::layout_checks::GapLimit {
                tolerance: budget.surface_tolerance.to_bits(),
                area: area.to_bits(),
                exact: budget.exact_gap,
            }),
    };
    let input = key.geometry.0.clone();
    let layout = source.checks.fit(key, || {
        let SlottedLayout { layout, .. } = fit_rows(
            n,
            input.points.clone(),
            input.faces.clone(),
            Vec::new(),
            masks,
            axes,
            fixed,
            area,
            source,
            budget,
        )?;
        let fitted = &layout.input;
        if !source.follows_bends(n, &fitted.points, &fitted.faces, budget)? {
            return Err(Error::Solve {
                message: crate::face_checks::FITTED_FACE_FAILURE,
                reasons: 0,
            });
        }
        Ok(layout)
    })?;
    Ok(SlottedLayout {
        layout,
        slots: materials,
    })
}

#[allow(clippy::too_many_arguments)]
pub fn fit_rows(
    n: usize,
    mut points: Vec<Point>,
    mut faces: Vec<Vec<usize>>,
    materials: Vec<i32>,
    masks: &[u8],
    axes: &[usize],
    fixed: &[usize],
    area: f64,
    source: &RowSource,
    budget: &Budget,
) -> Result<SlottedLayout, Error> {
    if fixed.is_empty()
        && let crate::reflection::DiskPartners::Complete(maps) = crate::reflection::disk_partners(
            n,
            &points,
            &faces,
            masks,
            crate::reflection::MIRROR_DISTANCE,
            budget.remaining(),
        )?
    {
        crate::reflection::fit_partners(&mut points, n, masks, &maps);
    }
    check_cells(&points, &mut faces, crate::face_checks::FITTED_FACE_FAILURE)?;
    for face in &faces {
        if !source.rim_quad_unfolded(n, &points, face, budget)? {
            return Err(Error::Solve {
                message: crate::face_checks::FITTED_FACE_FAILURE,
                reasons: 0,
            });
        }
    }
    if !source.preserves_sheet(&points, &faces, budget)? {
        return Err(Error::Solve {
            message: "Seen against the flat source surface, triangles in this proposed fill have zero area or face opposite ways.",
            reasons: 0,
        });
    }
    let seam = crate::work_queue::Seam::new(axes.to_vec(), crate::reflection::MIRROR_DISTANCE)?;
    // A corner with three rim vertices on the mirror can tessellate
    // into two coincident, oppositely wound triangles after reflection.
    let overlaps_mirror = |axis: usize| {
        let on_plane =
            |v: usize| f64::from(points[v][axis]).abs() <= crate::reflection::MIRROR_DISTANCE;
        (0..n).any(|v| !on_plane(v))
            && faces.iter().any(|face| {
                if face.iter().filter(|&&v| v < n && on_plane(v)).count() < 3 {
                    return false;
                }
                let polygon = face.iter().map(|&v| points[v]).collect::<Vec<_>>();
                crate::face_checks::triangles(&polygon)
                    .iter()
                    .any(|tri| tri.iter().all(|&i| on_plane(face[i])))
            })
    };
    if !seam.admits(&points, &faces) || axes.iter().copied().any(overlaps_mirror) {
        return Err(Error::Solve {
            message: crate::errors::reason::CROSSES_SEAM,
            reasons: crate::errors::reason::SEAM_CROSSING,
        });
    }
    if !crate::band_intersection::valid(&points, &faces, budget)? {
        return Err(Error::Solve {
            message: crate::face_checks::FITTED_FACES_CROSS,
            reasons: 0,
        });
    }
    let doubles = points.iter().map(|p| p.map(f64::from)).collect::<Vec<_>>();
    if crate::reflection::generated_maps(
        n,
        &doubles,
        &faces,
        masks,
        crate::reflection::MIRROR_DISTANCE,
        budget.remaining(),
    )?
    .is_none()
        && crate::reflection::generated_maps(n, &doubles, &faces, masks, 0., budget.remaining())?
            .is_none()
    {
        return Err(Error::Solve {
            message: "The surface rows do not match the enabled reflection.",
            reasons: 0,
        });
    }
    let layout = Expanded::mapped(n, points, faces);
    if budget.prefer_closer_rows && !covers(&layout, source, area, budget)? {
        return Err(Error::Solve {
            message: "This row layout does not improve the surface fit.",
            reasons: 0,
        });
    }
    Ok(SlottedLayout {
        layout,
        slots: materials,
    })
}

impl ComposedFit {
    /// The gap past the target, ranking a fold after every finite miss.
    pub fn excess(&self) -> f64 {
        if self.folded {
            f64::INFINITY
        } else {
            self.gap - self.target
        }
    }
}

/// A region's donor faces on the source and the faces created for it.
pub struct FitRegion {
    pub donors: BTreeSet<usize>,
    pub created: BTreeSet<usize>,
}

/// The fit of each region of `source` with its created faces on `phase`.
pub fn composed_fit_excess(
    source: &RegionContext,
    phase: &RegionContext,
    regions: impl IntoIterator<Item = FitRegion>,
    budget: &Budget,
) -> Result<ComposedFit, Error> {
    let mut measured = ComposedFit::default();
    for FitRegion { donors, created } in regions {
        if donors.is_empty() || created.is_empty() {
            continue;
        }
        let guide = RowSource::for_faces(source, &donors, budget)?;
        measured.folded |= guide.folds(phase, &created, budget)?;
        let output = source_triangles(phase, &created, budget)?;
        let gap = surface_gap(output, &guide, budget)?;
        let target = budget.surface_tolerance * (guide.area / created.len() as f64).sqrt();
        measured.source_gap = measured.source_gap.max(gap / guide.unit);
        if gap - target > measured.gap - measured.target {
            (measured.gap, measured.target) = (gap, target);
        }
    }
    Ok(measured)
}

/// The same surface in triangles with no edge longer than `limit`. Longer edges are split
/// at their midpoints, the longest first.
fn divided(
    triangles: &[[Point; 3]],
    limit: f64,
    budget: &Budget,
) -> Result<Vec<[Point; 3]>, Error> {
    let mut pieces = Vec::with_capacity(triangles.len());
    let mut left = triangles.to_vec();
    while let Some([a, b, c]) = left.pop() {
        if pieces.len() % 256 == 0 {
            budget.check()?;
        }
        let edges = [[a, b, c], [b, c, a], [c, a, b]];
        let lengths = edges.map(|[p, q, _]| length(p, q));
        let longest = (0..3).fold(0, |k, i| if lengths[i] > lengths[k] { i } else { k });
        // Coincident points leave no limit to meet.
        if lengths[longest] <= limit || limit <= 0. {
            pieces.push([a, b, c]);
            continue;
        }
        let [p, q, r] = edges[longest];
        let middle = crate::vector::mean([p, q].into_iter());
        left.extend([[p, middle, r], [middle, q, r]]);
    }
    Ok(pieces)
}

/// Each position once: neighboring triangles repeat their corners.
fn distinct(points: impl Iterator<Item = Point>) -> impl Iterator<Item = Point> {
    let mut met = HashSet::new();
    points.filter(move |p| met.insert(p.map(f32::to_bits)))
}

pub fn covers(
    layout: &Expanded,
    source: &RowSource,
    area: f64,
    budget: &Budget,
) -> Result<bool, Error> {
    Ok(layout_gap(layout, source, budget)?
        <= budget.surface_tolerance * (area / layout.input.faces.len() as f64).sqrt())
}

pub fn layout_gap(layout: &Expanded, source: &RowSource, budget: &Budget) -> Result<f64, Error> {
    source.checks.gap(layout, budget.exact_gap, || {
        surface_gap(layout_triangles(layout), source, budget)
    })
}

pub fn layout_triangles(layout: &Expanded) -> Vec<[Point; 3]> {
    polygon_triangles(&layout.input.points, &layout.input.faces)
}

pub fn polygon_triangles(points: &[Point], faces: &[Vec<usize>]) -> Vec<[Point; 3]> {
    let mut triangles = Vec::new();
    for face in faces {
        let pts: Vec<_> = face.iter().map(|&v| points[v]).collect();
        for tri in crate::face_checks::triangles(&pts) {
            triangles.push(tri.map(|i| pts[i]));
        }
    }
    triangles
}

/// Depth, relative to the rim's length, within which a patch or layout counts as lying on
/// its plane or source (`PLANAR` in Python).
pub const PLANAR: f64 = 1e-6;

/// Whether any of `points` lies at least `limit` from the source, measured as
/// [`surface_gap`] measures a fill's corners.
pub fn off_source(
    points: &[Point],
    source: &RowSource,
    limit: f64,
    budget: &Budget,
) -> Result<bool, Error> {
    for &p in points {
        if source.guide.gap(p, budget)? >= limit {
            return Ok(true);
        }
    }
    Ok(false)
}

/// The worst gap between a fill and its source, both ways (`surface.surface_gap` in
/// Python). By default it is measured at the fill's triangle corners and centroids and at
/// [`RowSource::samples`], which can miss a worse gap inside a face. With `Budget::exact_gap` it is
/// the Hausdorff distance between the two surfaces, at several times the cost.
pub fn surface_gap(
    triangles: Vec<[Point; 3]>,
    source: &RowSource,
    budget: &Budget,
) -> Result<f64, Error> {
    let output = TriangleDistance::new(triangles.clone(), budget)?;
    if budget.exact_gap {
        return Ok(output
            .farthest(&source.triangles, budget)?
            .max(source.guide.farthest(&triangles, budget)?));
    }
    let samples = source.samples(budget)?;
    let centers = triangles
        .iter()
        .map(|tri| crate::vector::mean(tri.iter().copied()));
    let placed: Vec<_> = distinct(triangles.iter().flatten().copied().chain(centers)).collect();
    let gap = source.guide.worst_gap(&placed, 0., budget)?;
    if samples.len() >= 4096 && rayon::current_num_threads() > 1 {
        samples
            .par_chunks(256)
            .map(|chunk| output.worst_gap(chunk, gap, budget))
            .try_reduce(|| gap, |a, b| Ok(a.max(b)))
    } else {
        output.worst_gap(samples, gap, budget)
    }
}

/// The layout smoothed on its source, or as it was when smoothing would leave the source's
/// side or miss the Surface Fit Target.
pub fn smoothed(
    layout: Expanded,
    masks: &[u8],
    source: &RowSource,
    area: f64,
    budget: &Budget,
) -> Result<Expanded, Error> {
    if let Ok(fitted) = crate::physical_relax::run_guided(
        &layout,
        masks,
        crate::reflection::MIRROR_DISTANCE,
        &[],
        budget,
        Some(&source.guide),
    )? && source.preserves_sheet(&fitted.input.points, &fitted.input.faces, budget)?
        && covers(&fitted, source, area, budget)?
    {
        return Ok(fitted);
    }
    Ok(layout)
}

/// The faces of a fill farther than `limit` from the source, measured both ways at the
/// places `surface_gap` measures. A source point too far from the fill counts against the
/// face nearest it.
pub fn gap_faces(
    points: &[Point],
    faces: &[Vec<usize>],
    source: &RowSource,
    limit: f64,
    budget: &Budget,
) -> Result<BTreeSet<usize>, Error> {
    let mut triangles = Vec::new();
    let mut owners = Vec::new();
    for (index, face) in faces.iter().enumerate() {
        let polygon: Vec<_> = face.iter().map(|&v| points[v]).collect();
        for triangle in crate::face_checks::triangles(&polygon) {
            triangles.push(triangle.map(|i| polygon[i]));
            owners.push(index);
        }
    }
    let output = TriangleDistance::new(triangles.clone(), budget)?;
    let samples = |t: &[Point; 3]| [t[0], t[1], t[2], crate::vector::mean(t.iter().copied())];
    // Whether some point of a triangle lies beyond the limit from the surface.
    let beyond = |triangle: &[Point; 3], surface: &TriangleDistance| -> Result<bool, Error> {
        if budget.exact_gap {
            return Ok(surface.farthest(std::slice::from_ref(triangle), budget)? > limit);
        }
        for p in samples(triangle) {
            if surface.beyond(p, limit, budget)?.distance > limit {
                return Ok(true);
            }
        }
        Ok(false)
    };
    let mut found = BTreeSet::new();
    for (triangle, &owner) in triangles.iter().zip(&owners) {
        if !found.contains(&owner) && beyond(triangle, &source.guide)? {
            found.insert(owner);
        }
    }
    // The fill's triangles are packed three corners at a time.
    let mut charge = |p: Point, limit: f64| -> Result<(), Error> {
        let nearest = output.beyond(p, limit, budget)?;
        if nearest.distance > limit {
            found.insert(owners[nearest.triangle[0] / 3]);
        }
        Ok(())
    };
    if budget.exact_gap {
        // The worst point can lie between a triangle's samples, so each one's face counts.
        for triangle in &source.triangles {
            if output.farthest(std::slice::from_ref(triangle), budget)? > limit {
                for p in samples(triangle) {
                    charge(p, f64::NEG_INFINITY)?;
                }
            }
        }
    } else {
        for &p in source.samples(budget)? {
            charge(p, limit)?;
        }
    }
    Ok(found)
}

/// The share of its depth over which a surface counts as its end (`END_DEPTH` in Python).
const END_DEPTH: f64 = 0.01;

/// Lay axial sections onto the measured side surface, then turn inward across its end.
/// Every ring owns its stations once. Rim order carries through both regions.
#[allow(clippy::too_many_arguments)]
pub fn radial_sections(
    ctx: &RegionContext,
    ring: &[usize],
    members: &BTreeSet<usize>,
    vertices: &BTreeSet<usize>,
    center: Point,
    normal: Point,
    slot: i32,
    masks: &[u8],
    axes: &[usize],
    factor: Option<f64>,
    spacing: usize,
    budget: &Budget,
) -> Result<Option<SlottedLayout>, Error> {
    use crate::vector::{add, mathutils_normalized, scale};
    /// The mirror plane's coordinate axis and the rim station nearest that plane.
    struct MirrorSeam {
        axis: usize,
        seam: usize,
    }
    let mut points: Vec<_> = ring.iter().map(|&v| ctx.point(v)).collect();
    let n = points.len();
    let radius = perimeter(&points) / std::f64::consts::TAU;
    if radius <= 0. {
        return Ok(None);
    }
    let height = |p| f64::from(dot(sub(p, center), normal));
    let tip = vertices
        .iter()
        .map(|&v| height(ctx.point(v)))
        .max_by(|a, b| a.abs().total_cmp(&b.abs()))
        .unwrap();
    let depth = tip.abs();
    if depth <= radius * 0.5 {
        return Ok(None);
    }
    let axis = scale(normal, tip.signum());
    let directions: Vec<_> = points
        .iter()
        .map(|&p| {
            let d = sub(p, center);
            mathutils_normalized(sub(d, scale(axis, f64::from(dot(d, axis)))))
        })
        .collect();
    let reach = (vertices
        .iter()
        .map(|&v| length(ctx.point(v), center))
        .fold(0., f64::max)
        * 4.) as f32;
    let source = RowSource::for_faces(ctx, members, budget)?;
    let guide = &source.guide;
    let area = source.area;
    // The center of the surface's end, wherever its old vertices are.
    let slopes = source
        .triangles
        .iter()
        .map(|&corners| crate::row_mesh::Slope {
            corners,
            heights: corners.map(|p| (height(p) * tip.signum()).max(0.)),
        });
    let Some(end) = crate::row_mesh::centroid_above(slopes, depth * (1. - END_DEPTH)) else {
        return Ok(None);
    };
    let end = sub(end.map(|x| x as f32), center);
    let lean = sub(end, scale(axis, f64::from(dot(end, axis))));
    let target = factor.map_or_else(
        || area / (spacing as f64 * perimeter(&points) / n as f64).powi(2),
        |d| d * members.len() as f64,
    );
    let half = n / 2;
    let plane = (masks.len() == 1 && [1, 2, 4].contains(&masks[0]))
        .then(|| masks[0].trailing_zeros() as usize);
    // A core symmetric about a plane through two opposite rim stations centres a side on
    // each of them, which needs an even side.
    let width = if plane.is_some() {
        (2..half)
            .step_by(2)
            .min_by_key(|w| w.abs_diff(n / 4))
            .unwrap_or(n / 4)
    } else {
        n / 4
    };
    let plane = plane.filter(|_| width.is_multiple_of(2));
    let core = width * (half - width);
    if !target.is_finite() || target > 65536. || core > 65536 {
        return Ok(None);
    }
    let layers = ((target - core as f64) / n as f64).round().max(1.) as usize;
    let upper = (depth - 0.55 * radius).max(depth * 0.1);
    let side = ((layers as f64 * upper / (upper + radius)).round() as usize).clamp(1, layers);
    let mut stack = Vec::new();
    let mut faces = Vec::new();
    let mut last: Vec<_> = (0..n).collect();
    let mut profile = Vec::new();
    let mut mid = center;
    for j in 1..=layers {
        let start = points.len();
        if j <= side {
            let level = upper * j as f64 / side as f64;
            mid = add(center, add(scale(axis, level), scale(lean, level / depth)));
            profile.clear();
            for &direction in &directions {
                let origin = add(mid, scale(direction, f64::from(reach)));
                let Some(p) =
                    guide.ray_point(origin, scale(direction, -1.), reach, budget, &mut stack)?
                else {
                    return Ok(None);
                };
                profile.push(p);
                points.push(p);
            }
        } else {
            let t = (j - side) as f64 / ((layers - side) as f64 + (n / 4) as f64 / 2.);
            for &p in &profile {
                let origin = add(mix(p, mid, t), scale(axis, f64::from(reach)));
                let Some(q) =
                    guide.ray_point(origin, scale(axis, -1.), 2. * reach, budget, &mut stack)?
                else {
                    return Ok(None);
                };
                points.push(q);
            }
        }
        let row: Vec<_> = (start..start + n).collect();
        for i in 0..n {
            let k = (i + 1) % n;
            faces.push(vec![last[i], last[k], row[k], row[i]]);
        }
        last = row;
    }
    let start = points.len();
    let mirror = if let Some(axis) = plane {
        let seam = (0..n)
            .min_by(|&a, &b| points[a][axis].abs().total_cmp(&points[b][axis].abs()))
            .unwrap();
        for i in 0..n {
            let mut p = points[i];
            p[axis] = -p[axis];
            if length(p, points[(n + 2 * seam - i) % n]) > crate::reflection::MIRROR_DISTANCE {
                return Ok(None);
            }
        }
        last.rotate_left((n + seam - width / 2) % n);
        Some(MirrorSeam { axis, seam })
    } else {
        None
    };
    let grid = cap(&last, width, &mut points, &mut faces, None, &mut |_, _| {
        Ok(())
    })?;
    for p in &mut points[start..] {
        let origin = add(*p, scale(axis, f64::from(reach)));
        let Some(q) = guide.ray_point(origin, scale(axis, -1.), 2. * reach, budget, &mut stack)?
        else {
            return Ok(None);
        };
        *p = q;
    }
    if let Some(MirrorSeam { axis, seam }) = mirror {
        let mut pair = |a: usize, b: usize| {
            if a > b {
                return;
            }
            let mut q = points[b];
            q[axis] = -q[axis];
            points[a] = mix(points[a], q, 0.5);
            points[b] = points[a];
            points[b][axis] = -points[b][axis];
        };
        for base in (n..start).step_by(n) {
            for i in 0..n {
                pair(base + i, base + (n + 2 * seam - i) % n);
            }
        }
        for (i, &a) in grid.iter().enumerate() {
            if a >= start {
                pair(a, grid[i + width - 2 * (i % (width + 1))]);
            }
        }
    }
    let labels = vec![slot; faces.len()];
    verify(
        n,
        points,
        faces,
        labels,
        masks,
        axes,
        &[],
        area,
        &source,
        budget,
    )
}

pub fn fitted_face_width(
    ctx: &RegionContext,
    faces: &BTreeSet<usize>,
    count: usize,
    budget: &Budget,
) -> Result<f64, Error> {
    Ok((RowSource::for_faces(ctx, faces, budget)?.area / count as f64).sqrt())
}
/// The faces around a disk, as edge flow is measured against them. Every search over the disk
/// shares them.
pub fn outside_context(
    disk: &DiskInput,
    budget: &Budget,
) -> Result<Arc<crate::flow::OutsideContext>, Error> {
    let members: Vec<_> = disk.faces.iter().copied().collect();
    let key = OutsideKey {
        region: surface_grid::Region::of(disk),
        replaced: disk.source.contact_replacements.clone(),
    };
    let cache = disk.source.row_cache.of::<RowCache>();
    retained(&cache.outsides, key, || {
        let outside = crate::material_source::outside(&disk.source, &disk.ring, &members, budget)?;
        Ok(Arc::new(crate::flow::OutsideContext::new(outside)))
    })
}

#[allow(clippy::too_many_arguments)]
pub fn inset(
    disk: &DiskInput,
    grid: bool,
    loops: Loops,
    masks: &[u8],
    axes: &[usize],
    tris: bool,
    budget: &Budget,
) -> Result<Inset, Error> {
    inset_layouts(disk, grid, loops, masks, axes, tris, budget).map_err(|error| {
        crate::face_checks::summarize(error, crate::face_checks::INSET_FACE_FAILURE)
    })
}

/// An inset, or a fill without rings where the shape of the border allows a better one or
/// leaves no room for an inset.
#[allow(clippy::too_many_arguments)]
pub fn inset_layouts(
    disk: &DiskInput,
    grid: bool,
    loops: Loops,
    masks: &[u8],
    axes: &[usize],
    tris: bool,
    budget: &Budget,
) -> Result<Inset, Error> {
    let found = ringed(disk, grid, loops, masks, axes, tris, budget);
    if loops.count().is_some_and(|count| count > 0)
        || disk.faces.is_empty()
        || !disk.complete_rim
        || disk.ring.len() < 4
        || !disk.ring.len().is_multiple_of(2)
    {
        return found;
    }
    let plain = |layout| Inset { layout, loops: 0 };
    match found {
        // A plain grid follows the rows around the border where they fit together.
        Ok(inset) if grid && loops == Loops::Count(0) => {
            let follow = || -> Result<Option<Expanded>, Error> {
                let source = RowSource::shared(disk, budget)?;
                let outside = outside_context(disk, budget)?;
                let Some(rows) = front::build(disk, &outside, masks, axes, None, &source, budget)?
                else {
                    return Ok(None);
                };
                let rank = |layout| {
                    let rated = source.rated(layout, &[], &outside, Default::default(), budget)?;
                    Ok::<_, Error>(rated.rank)
                };
                Ok((rank(&rows)? < rank(&inset.layout)?).then_some(rows))
            };
            match follow() {
                Ok(Some(rows)) => Ok(plain(rows)),
                Ok(None) | Err(Error::Solve { .. } | Error::Timeout) => Ok(inset),
                Err(error) => Err(error),
            }
        }
        // A mirror-plane refusal names its own remedy.
        Err(refused @ Error::Solve { reasons, .. })
            if reasons & crate::errors::reason::SEAM_CROSSING == 0 =>
        {
            let source = RowSource::shared(disk, budget)?;
            match strip::build(disk, masks, axes, &source, None, budget)? {
                Some(layout) => Ok(plain(layout)),
                None => Err(refused),
            }
        }
        found => found,
    }
}

#[allow(clippy::too_many_arguments)]
fn ringed(
    disk: &DiskInput,
    grid: bool,
    loops: Loops,
    masks: &[u8],
    axes: &[usize],
    tris: bool,
    budget: &Budget,
) -> Result<Inset, Error> {
    if grid && tris && disk.ring.len() % 2 == 1 {
        return odd_inset(disk, loops, masks, axes, budget, None).map(|odd| odd.inset);
    }
    if let Some(result) = transverse_inset(disk, grid, loops, masks, axes, budget)? {
        return Ok(result);
    }
    match inset::build(disk, grid, loops, masks, axes, true, budget) {
        Err(original @ Error::Solve { .. }) if loops.count().is_some_and(|count| count > 0) => {
            let count = loops.count().unwrap();
            match inset_cap_rows(disk, grid, count, masks, axes, budget) {
                Ok(Some(layout)) => Ok(Inset {
                    layout,
                    loops: count,
                }),
                Ok(None) | Err(Error::Solve { .. }) => Err(original),
                Err(error) => Err(error),
            }
        }
        Err(first @ Error::Solve { .. })
            if grid
                && matches!(loops, Loops::Automatic | Loops::Count(0))
                && disk.complete_rim
                && disk.ring.len() >= 4
                && disk.ring.len().is_multiple_of(2)
                && !disk.faces.is_empty()
                && disk.vertices.len() + disk.faces.len() == disk.edges.len() + 1 =>
        {
            surface_grid::regular(disk, masks, axes, budget)
                .map(|layout| Inset {
                    layout: layout.with_origin("regular surface grid"),
                    loops: 0,
                })
                // A mirror-plane refusal names its own remedy; keep it over the general report.
                .map_err(|error| match error {
                    Error::Solve { .. }
                        if matches!(
                            first,
                            Error::Solve {
                                reasons: crate::errors::reason::SEAM_CROSSING,
                                ..
                            }
                        ) =>
                    {
                        first
                    }
                    error => error,
                })
        }
        result => result,
    }
}

/// Add the requested collar to a newly generated cap. Its local interior
/// directions are useful when rays to a single pole cross on the source.
pub fn inset_cap_rows(
    disk: &DiskInput,
    grid: bool,
    layers: usize,
    masks: &[u8],
    axes: &[usize],
    budget: &Budget,
) -> Result<Option<Expanded>, Error> {
    let cap = inset(disk, grid, Loops::Count(0), masks, axes, false, budget)?.layout;
    add_cap_rows(disk, &cap, layers, masks, axes, budget)
}

pub fn retarget_cap(
    disk: &DiskInput,
    base: Expanded,
    target: f64,
    masks: &[u8],
    axes: &[usize],
    budget: &Budget,
) -> Result<Expanded, Error> {
    let crate::adaptive::Input {
        boundary: n,
        points,
        faces: cells,
    } = base.input.as_ref();
    let count = cells.len() as f64;
    // A strip with no interior vertices cannot move to meet the patch's fit target.
    // Fit a ring around the region when the nearest count would leave it pinned.
    let pinned = if points.len() == *n && cells.len() > 1 {
        let source = RowSource::shared(disk, budget)?;
        layout_gap(&base, &source, budget)?
            > budget.surface_tolerance * (source.area / target.max(1.)).sqrt()
    } else {
        false
    };
    let fitted = if target > count || pinned {
        let layers = ((target - count) / *n as f64).round() as usize;
        if layers > 0 || pinned {
            add_cap_rows(disk, &base, layers.max(1), masks, axes, budget)
        } else {
            Ok(None)
        }
    } else if target + 0.5 < count
        && let Some(quads) = cells
            .iter()
            .map(|f| f.as_slice().try_into().ok().map(Some))
            .collect::<Option<Vec<_>>>()
    {
        let source = RowSource::shared(disk, budget)?;
        coarsen_rows(
            *n,
            points.clone(),
            quads,
            &source,
            &[],
            masks,
            axes,
            target,
            budget,
        )
        .map(|fit| fit.map(|fit| fit.layout))
    } else {
        Ok(None)
    };
    match fitted {
        Ok(Some(candidate)) => Ok(candidate),
        Ok(None) | Err(Error::Solve { .. } | Error::Timeout) => Ok(base),
        Err(error) => Err(error),
    }
}

pub fn add_cap_rows(
    disk: &DiskInput,
    cap: &Expanded,
    layers: usize,
    masks: &[u8],
    axes: &[usize],
    budget: &Budget,
) -> Result<Option<Expanded>, Error> {
    let crate::adaptive::Input {
        boundary: n,
        points: original,
        faces,
    } = cap.input.as_ref();
    let n = *n;
    if faces.len().saturating_add(n.saturating_mul(layers)) > 65536 {
        return Ok(None);
    }
    let source = RowSource::shared(disk, budget)?;
    let mut neighbors = vec![Vec::new(); original.len()];
    for face in faces {
        let center = crate::vector::mean(face.iter().map(|&v| original[v]));
        for &v in face {
            neighbors[v].push(center);
        }
    }
    let mut directions: Vec<_> = neighbors
        .iter()
        .map(|row| crate::vector::mean(row.iter().copied()))
        .collect();
    let mut cells = Vec::new();
    for start in (0..n * layers).step_by(n) {
        for i in 0..n {
            let j = (i + 1) % n;
            cells.push(vec![start + i, start + j, start + n + j, start + n + i]);
        }
    }
    cells.extend(
        faces
            .iter()
            .map(|face| face.iter().map(|&v| v + n * layers).collect()),
    );
    let exterior = std::sync::OnceLock::new();
    let exterior = crate::region_context::untangle::LayoutBoundary {
        source: &disk.source,
        rim: &disk.ring,
        replaced: &disk.faces,
        baseline: &exterior,
    };
    let mut best = None;
    let projections: &[f64] = if budget.project_rows {
        &[1.]
    } else {
        &[1., 0.5, 0.]
    };
    let mut interior = original[n..].to_vec();
    let mut search = || -> Result<Option<Expanded>, Error> {
        for redistribute in [false, true] {
            if redistribute {
                // At a reentrant corner the mean can point outside one incident edge.
                // Aim down the inward bisector and redistribute the cap interior on the surface.
                use crate::vector::{add, cross, mathutils_length, mathutils_normalized, scale};
                for (i, direction) in directions[..n].iter_mut().enumerate() {
                    let a = original[i];
                    let before = mathutils_normalized(sub(a, original[(i + n - 1) % n]));
                    let after = mathutils_normalized(sub(original[(i + 1) % n], a));
                    let normal = source.guide.nearest_normal(a, budget)?;
                    let offset = sub(*direction, a);
                    if [before, after]
                        .iter()
                        .any(|&edge| dot(cross(normal, edge), offset) <= 0.)
                    {
                        let inward = mathutils_normalized(cross(normal, add(before, after)));
                        *direction = add(a, scale(inward, mathutils_length(offset)));
                    }
                }
                interior.clear();
                for (&a, &b) in original[n..].iter().zip(&directions[n..]) {
                    interior.push(source.guide.nearest(mix(a, b, 0.35), budget)?.point);
                }
            }
            for width in [0.8, 0.5, 0.25, 0.125] {
                for &projection in projections {
                    let mut points = original[..n].to_vec();
                    for layer in 1..=layers {
                        for (&a, &b) in original[..n].iter().zip(&directions) {
                            budget.check()?;
                            let p = mix(a, b, width * layer as f64 / layers as f64);
                            points.push(if projection == 0. {
                                p
                            } else {
                                mix(p, source.guide.nearest(p, budget)?.point, projection)
                            });
                        }
                    }
                    points.extend_from_slice(&interior);
                    match verified(
                        n,
                        points,
                        cells.clone(),
                        Vec::new(),
                        masks,
                        axes,
                        &[],
                        source.area,
                        &source,
                        budget,
                    ) {
                        Ok(SlottedLayout { layout, .. })
                            if exterior.clear(
                                &layout.input.points,
                                &layout.input.faces,
                                budget,
                            )? =>
                        {
                            let gap = match layout_gap(&layout, &source, budget) {
                                // The first checked fill serves when nothing is measured.
                                Err(Error::Timeout) if best.is_none() => return Ok(Some(layout)),
                                gap => gap?,
                            };
                            if gap
                                <= budget.surface_tolerance
                                    * (source.area / layout.input.faces.len() as f64).sqrt()
                            {
                                return Ok(Some(layout));
                            }
                            if best.as_ref().is_none_or(|old: &Closest| gap < old.gap) {
                                best = Some(Closest { gap, layout });
                            }
                        }
                        Ok(_) | Err(Error::Solve { .. }) => (),
                        Err(error) => return Err(error),
                    }
                }
            }
        }
        Ok(None)
    };
    match search() {
        Ok(Some(layout)) => Ok(Some(layout)),
        Err(Error::Timeout) if best.is_none() => Err(Error::Timeout),
        Ok(None) | Err(Error::Timeout) => Ok(best.map(|best| best.layout)),
        Err(error) => Err(error),
    }
}

/// The layout closest to the source so far, with its surface gap.
pub struct Closest {
    pub gap: f64,
    pub layout: Expanded,
}
/// An odd-rim inset, and whether a deadline cut its placement ranking short.
pub struct OddInset {
    pub inset: Inset,
    pub limited: bool,
}

pub fn transverse_inset(
    disk: &DiskInput,
    grid: bool,
    loops: Loops,
    masks: &[u8],
    axes: &[usize],
    budget: &Budget,
) -> Result<Option<Inset>, Error> {
    let n = disk.ring.len();
    if !disk.complete_rim
        || n < 4
        || !n.is_multiple_of(2)
        || disk.faces.is_empty()
        || disk.vertices.len() + disk.faces.len() != disk.edges.len() + 1
    {
        return Ok(None);
    }
    let rim: Vec<_> = disk.ring.iter().map(|&v| disk.source.point(v)).collect();
    let radius = perimeter(&rim) / std::f64::consts::TAU;
    let normal = crate::vector::mathutils_normalized(
        (0..n)
            .map(|i| cross(sub(rim[i], disk.center), sub(rim[(i + 1) % n], disk.center)))
            .fold([0.; 3], crate::vector::add),
    );
    let depth = disk
        .vertices
        .iter()
        .map(|&v| f64::from(dot(sub(disk.source.point(v), disk.center), normal)).abs())
        .fold(0., f64::max);
    let shallow = depth <= radius
        && single_sheet(&disk.source, disk.ring.clone(), disk.faces.clone(), budget)?;
    if shallow && (masks.is_empty() || depth <= crate::reflection::MIRROR_DISTANCE) {
        return Ok(None);
    }
    let mut incumbent = None;
    let surface = RowSource::shared(disk, budget)?;
    // Preserve a complete concentric wall when its ordinary 3D inset already
    // follows the source. Reserve time for whole-disk contours on a missed fold.
    let probe = budget.fraction(0.2);
    match inset::build(disk, grid, loops, masks, axes, true, &probe) {
        Ok(result) => match covers(&result.layout, &surface, surface.area, budget) {
            Ok(true) => return Ok(Some(result)),
            Ok(false) => incumbent = Some(result),
            Err(e) => return Err(e),
        },
        Err(Error::Solve { .. } | Error::Timeout) => (),
        Err(e) => return Err(e),
    }
    let candidate = transverse::build(
        disk,
        0,
        masks,
        axes,
        None,
        1,
        Some(transverse::RowInset { grid, loops }),
        shallow,
        budget,
    );
    match candidate {
        Ok(Some(transverse::RowFill {
            fill: SlottedLayout { layout, .. },
            rows,
        })) => {
            if let Some(previous) = incumbent {
                let compare = || {
                    Ok(layout_gap(&layout, &surface, budget)?
                        < layout_gap(&previous.layout, &surface, budget)?)
                };
                match compare() {
                    Ok(false) | Err(Error::Timeout | Error::Solve { .. }) => {
                        return Ok(Some(previous));
                    }
                    Ok(true) => (),
                    Err(e) => return Err(e),
                }
            }
            Ok(Some(Inset {
                layout,
                loops: rows,
            }))
        }
        Ok(None) | Err(Error::Solve { .. }) => Ok(incumbent),
        Err(Error::Timeout) if incumbent.is_some() => Ok(incumbent),
        Err(e) => Err(e),
    }
}
/// An odd rim with Allow Tris: one rim vertex becomes the tip of the single triangle and
/// the grid inset fills the even rim that remains. Sharper corners are tried first. On a
/// three-edge rim the rest is one edge, so the triangle is the whole fill.
pub fn odd_inset(
    disk: &DiskInput,
    loops: Loops,
    masks: &[u8],
    axes: &[usize],
    budget: &Budget,
    wanted: Option<f64>,
) -> Result<OddInset, Error> {
    let n = disk.ring.len();
    let border: Vec<_> = disk.ring.iter().map(|&v| disk.source.point(v)).collect();
    let turn = |i: usize| {
        let a = crate::vector::mathutils_normalized(sub(border[i], border[(i + n - 1) % n]));
        let b = crate::vector::mathutils_normalized(sub(border[(i + 1) % n], border[i]));
        1. - dot(a, b)
    };
    let mut order: Vec<_> = (0..n).collect();
    order.sort_by(|&a, &b| turn(b).total_cmp(&turn(a)).then(a.cmp(&b)));
    let source = RowSource::shared(disk, budget)?;
    let run = |k: usize,
               rectangular: Option<surface_grid::Corners>,
               budget: &Budget|
     -> Result<Inset, Error> {
        budget.check()?;
        let triangle = vec![(k + n - 1) % n, k, (k + 1) % n];
        if !crate::face_checks::valid_indexed(&border, &triangle) {
            return Err(Error::Solve {
                message: "A border triangle has zero area.",
                reasons: 0,
            });
        }
        let place = |v: usize| if v < k { v } else { v + 1 };
        let mut points = border.clone();
        let mut faces: Vec<Vec<usize>> = Vec::new();
        let mut count = 0;
        let mut parent = None;
        if n > 3 {
            let inner;
            let fit = |layers, target| {
                let symmetry = inset::Symmetry { masks, axes };
                inset::build_without(disk, layers, symmetry, budget, k, target)
            };
            let result = if let Some(surface_grid::Corners { corner, width }) = rectangular {
                let mut core = border.clone();
                core.remove(k);
                let core_len = core.len();
                let row = (0..core_len)
                    .map(|i| (corner + i) % core_len)
                    .collect::<Vec<_>>();
                let mut cells = Vec::new();
                cap(&row, width, &mut core, &mut cells, None, &mut |_, _| {
                    budget.check()
                })?;
                for p in &mut core[core_len..] {
                    *p = source.guide.nearest(*p, budget)?.point;
                }
                Ok(Inset {
                    layout: Expanded::mapped(core_len, core, cells),
                    loops: 0,
                })
            } else if let Some(target) = wanted {
                let core = (target - 1.).max(1.);
                fit_inset_density(n - 1, core, &|layers| {
                    fit(Loops::Count(layers), Some(core)).map(|v| v.layout)
                })
                .map(|layout| Inset { layout, loops: 0 })
            } else {
                fit(loops, None)
            };
            Inset {
                layout: inner,
                loops: count,
            } = result?;
            parent = inner.candidate.clone();
            points.extend_from_slice(&inner.input.points[n - 1..]);
            faces.extend(
                inner
                    .input
                    .faces
                    .iter()
                    .map(|f| f.iter().map(|&v| place(v)).collect()),
            );
        }
        faces.push(triangle);
        let SlottedLayout { mut layout, .. } = verified(
            n,
            points,
            faces,
            Vec::new(),
            masks,
            axes,
            &[],
            source.area,
            &source,
            budget,
        )?;
        if !crate::region_context::untangle::layout_clear(
            &disk.source,
            &disk.ring,
            &disk.faces,
            &layout.input.points,
            &layout.input.faces,
            budget,
        )? {
            return Err(Error::Solve {
                message: "The replacement would cross an unselected face.",
                reasons: 0,
            });
        }
        layout.candidate = parent;
        Ok(Inset {
            layout,
            loops: count,
        })
    };
    let outside = outside_context(disk, budget)?;
    let request = wanted.map_or_else(Default::default, |count| {
        crate::fill_score::Request::density(Some(count))
    });
    use crate::fill_score::Rank;
    /// A checked inset with its rank, absent when a deadline ended the ranking.
    struct Placed {
        inset: Inset,
        rank: Option<Rank>,
    }
    let unranked = |layout, loops| Placed {
        inset: Inset { layout, loops },
        rank: None,
    };
    let place = |k, rectangular, budget: &Budget| -> Result<Placed, Error> {
        let Inset {
            layout,
            loops: count,
        } = run(k, rectangular, budget)?;
        match source.rated(&layout, &[], &outside, request, budget) {
            Ok(rated) => {
                let layout = layout.assessed(budget, "inset placement", rated.score(), &[]);
                Ok(Placed {
                    inset: Inset {
                        layout,
                        loops: count,
                    },
                    rank: Some(rated.rank),
                })
            }
            Err(Error::Timeout) => Ok(unranked(layout, count)),
            Err(error) => Err(error),
        }
    };
    // The operator's refinement policy says how long the placements after a valid one keep running.
    let (window, first) = (
        crate::budget::alternative_window(),
        crate::budget::first_found(),
    );
    let settles = |result: &Result<Placed, Error>| match result {
        Ok(_) => window,
        Err(Error::Solve { .. } | Error::Timeout) => None,
        Err(_) => Some(0.),
    };
    let rectangular =
        matches!(loops, Loops::Automatic | Loops::Count(0)) && masks.is_empty() && n > 3;
    let trials: Vec<_> = order
        .iter()
        .map(|&k| (k, false))
        .chain(order.iter().filter(|_| rectangular).map(|&k| (k, true)))
        .collect();
    // Every tip is fitted together; a tip's rectangular cores are fitted together too.
    let results = crate::budget::in_order_pool(
        budget,
        trials,
        |(k, rectangular), budget| {
            if !rectangular {
                return vec![place(k, None, budget)];
            }
            let mut core = border.clone();
            core.remove(k);
            match surface_grid::partitions(&core, &inset::corners(&core, masks), budget) {
                Ok(parts) => crate::budget::in_order_pool(
                    budget,
                    parts.into_iter().take(8).collect(),
                    |part: surface_grid::Partition, budget| place(k, Some(part.corners), budget),
                    settles,
                ),
                Err(error) => vec![Err(error)],
            }
        },
        |results| results.iter().filter_map(settles).min_by(f64::total_cmp),
    );
    let mut reason = None;
    let mut limited = false;
    let finished = |inset: Inset, limited| OddInset {
        inset: Inset {
            layout: inset.layout.with_origin("odd-rim surface grid"),
            loops: inset.loops,
        },
        limited,
    };
    let mut best: Option<Placed> = None;
    for result in results.into_iter().flatten() {
        match result {
            Ok(placed) => {
                limited |= placed.rank.is_none();
                // An unranked placement serves until a ranked one arrives.
                if best
                    .as_ref()
                    .is_none_or(|old| match (&placed.rank, &old.rank) {
                        (Some(rank), Some(old)) => rank < old,
                        (rank, old) => rank.is_some() && old.is_none(),
                    })
                {
                    best = Some(placed);
                }
                // The placements after the first valid one were stopped on purpose.
                if first {
                    break;
                }
            }
            Err(Error::Timeout) => limited = true,
            Err(why @ Error::Solve { .. }) => {
                reason.get_or_insert(why);
            }
            Err(error) => return Err(error),
        }
    }
    if best.is_none()
        && loops == Loops::Automatic
        && masks.is_empty()
        && (4..=strip::MAX_RIM).contains(&n)
        && !limited
        && let Some(layout) = strip::build(disk, &[], axes, &source, None, budget)?
    {
        return Ok(OddInset {
            inset: Inset { layout, loops: 0 },
            limited: false,
        });
    }
    match best {
        Some(Placed { inset, .. }) => Ok(finished(inset, limited)),
        None if limited => Err(Error::Timeout),
        None => Err(reason.unwrap_or(Error::Solve {
            message: "No odd-rim grid passed the checks on the original surface.",
            reasons: 0,
        })),
    }
}
pub fn fit_inset_density(
    n: usize,
    wanted: f64,
    fit: &dyn Fn(usize) -> Result<Expanded, Error>,
) -> Result<Expanded, Error> {
    // A zero-ring grid cannot reach a target above its largest rectangular core.
    let largest_core = (n / 4) * (n / 2 - n / 4);
    if wanted > largest_core as f64 {
        let layers = ((wanted - largest_core as f64 / 2.) / n as f64)
            .round_ties_even()
            .max(1.) as usize;
        match fit(layers) {
            Ok(layout) => {
                let count = layout.input.faces.len() as f64;
                let corrected = (layers as f64 + ((wanted - count) / n as f64).round_ties_even())
                    .max(0.) as usize;
                if corrected != layers {
                    match fit(corrected) {
                        Ok(other)
                            if (other.input.faces.len() as f64 - wanted).abs()
                                < (count - wanted).abs() =>
                        {
                            return Ok(other);
                        }
                        Ok(_) | Err(Error::Solve { .. } | Error::Timeout) => (),
                        Err(e) => return Err(e),
                    }
                }
                return Ok(layout);
            }
            Err(Error::Solve { .. }) => (),
            Err(e) => return Err(e),
        }
    }
    let layout = match fit(0) {
        Ok(base) => {
            let layers = ((wanted - base.input.faces.len() as f64) / n as f64)
                .round_ties_even()
                .max(0.) as usize;
            if layers == 0 {
                base
            } else {
                match fit(layers) {
                    Ok(layout) => layout,
                    Err(Error::Solve { .. } | Error::Timeout) => base,
                    Err(e) => return Err(e),
                }
            }
        }
        Err(reason @ Error::Solve { .. }) => {
            let end = ((wanted / n as f64).round_ties_even() as usize)
                .saturating_add(2)
                .min(65536 / n)
                .max(2);
            let mut found = None;
            for layers in 1..end {
                match fit(layers) {
                    Ok(layout) => {
                        found = Some(layout);
                        break;
                    }
                    Err(Error::Solve { .. }) => (),
                    Err(e) => return Err(e),
                }
            }
            found.ok_or(reason)?
        }
        Err(e) => return Err(e),
    };
    Ok(layout)
}

/// The face count `target` asks of a fill replacing `faces` of `ctx`.
pub fn target_count(
    target: crate::fill_options::FaceTarget,
    ctx: &RegionContext,
    faces: &BTreeSet<usize>,
    budget: &Budget,
) -> Result<f64, Error> {
    let reference = match target.reference {
        crate::fill_options::Reference::Source => faces.len() as f64,
        crate::fill_options::Reference::Border => {
            RowSource::for_faces(ctx, faces, budget)?.border_count()
        }
    };
    Ok(target.factor * reference)
}
