// SPDX-License-Identifier: CC0-1.0
//! Protected-band strip selection, count transitions, reflection and source projection.
use crate::Position;
use crate::density_inset::{Direction, Scan};
use crate::fill_options::FaceTarget;
use crate::row_case::Mirrored;
use crate::{
    Point,
    budget::Budget,
    errors::{Error, Fault},
    mesh_input::MeshInput,
    region_context::RegionContext,
    surface_projector::TriangleDistance,
    vector::{mathutils_dot, sub},
    work_queue::Expanded,
};
use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};

#[path = "band_cuts.rs"]
mod band_cuts;

#[path = "band_sectors.rs"]
pub mod band_sectors;

#[derive(Default)]
struct Rejections {
    counts: BTreeMap<String, usize>,
    reasons: u8,
}

/// Each mask with the rim row every rim row reflects to, and the captured source maps
/// they came from. They decide which vertices lie on a mirror plane: a vertex paired with
/// itself does, even where its coordinate is slightly off.
#[derive(Clone, Default)]
pub struct RimMaps {
    rows: Vec<RimMirror>,
    source: crate::source_constraints::Maps,
}

/// One mirror mask and, for each rim row, the rim row it reflects to.
#[derive(Clone)]
pub struct RimMirror {
    pub mask: u8,
    pub partners: Vec<usize>,
}

/// A sector template point as fractions along the first rim, the second rim and across the band.
#[derive(Clone, Copy)]
pub struct SectorPoint {
    pub first: f64,
    pub second: f64,
    pub across: f64,
}

impl Rejections {
    fn record(&mut self, message: &str, reasons: u8) {
        *self.counts.entry(message.to_owned()).or_default() += 1;
        self.reasons |= reasons;
    }

    fn fault(&mut self, error: &Fault) {
        self.record(&error.message, error.reasons());
    }

    /// The rejections added since `before`.
    fn since(&self, before: &BTreeMap<String, usize>) -> Vec<crate::candidate_audit::Refusal> {
        self.counts
            .iter()
            .map(|(reason, &count)| crate::candidate_audit::Refusal {
                reason: reason.clone(),
                trials: count - before.get(reason).copied().unwrap_or(0),
            })
            .filter(|refusal| refusal.trials > 0)
            .collect()
    }

    fn details(&self) -> Option<String> {
        if self.counts.is_empty() {
            return None;
        }
        let mut lines = vec!["Rejected band layouts".to_owned()];
        lines.extend(self.counts.iter().map(|(reason, count)| {
            format!(
                "{} ({count} {}).",
                reason.trim_end_matches('.'),
                if *count == 1 { "trial" } else { "trials" }
            )
        }));
        Some(lines.join("\n"))
    }
}

fn band_attempts(rings: &[Vec<usize>], tried_rows: &BTreeSet<usize>) -> String {
    let sizes = rings
        .iter()
        .map(|r| r.len().to_string())
        .collect::<Vec<_>>()
        .join(", ");
    let mut text = format!("{} fixed borders ({sizes} edges).", rings.len());
    if let Some((low, high)) = tried_rows.first().zip(tried_rows.last()) {
        if low == high {
            text.push_str(&format!(" Tried {low} rows."));
        } else {
            text.push_str(&format!(
                " Tried {} row counts from {low} to {high}.",
                tried_rows.len()
            ));
        }
    }
    text
}

pub fn sector_rims(rings: &[Vec<usize>]) -> bool {
    matches!(rings,[a,b] if a.len().max(b.len()) > 3*a.len().min(b.len()))
}

/// The rows between two rims at full resolution: those of a band of `faces` faces, or on an
/// empty bridge (no faces) the mean gap over the first rim's edge length.
pub fn full_rows(first: &[Point], second: &[Point], faces: f64) -> f64 {
    if faces > 0. {
        return 2. * faces / (first.len() + second.len()) as f64;
    }
    let perimeter: f64 = first
        .iter()
        .zip(first.iter().cycle().skip(1))
        .map(|(&a, &b)| distance(a, b).sqrt())
        .sum();
    let span = first
        .iter()
        .map(|&p| {
            second
                .iter()
                .map(|&q| distance(p, q))
                .fold(f64::INFINITY, f64::min)
                .sqrt()
        })
        .sum::<f64>();
    span / perimeter.max(1e-20)
}

/// The row count a band of `rim` border edges starts from at `density` times `full` rows.
pub fn nominal_rows(full: f64, density: f64, rim: usize) -> usize {
    (density * full)
        .round_ties_even()
        .clamp(1., (65536 / rim).max(1) as f64) as usize
}

/// A planned band layout, the source footprint it replaces, whether its search was cut
/// short, the row count it fitted when rows were requested, and its cost beside the plans
/// of other coarseness levels when it was scored.
pub struct BandPlan {
    pub layout: Expanded,
    pub record: crate::circle_copies::SourceRecord,
    pub limited: bool,
    pub fitted_rows: Option<usize>,
    pub cost: Option<crate::fill_score::LevelCost>,
}
impl std::ops::Deref for RimMaps {
    type Target = [RimMirror];
    fn deref(&self) -> &Self::Target {
        &self.rows
    }
}
impl RimMaps {
    /// Points whose first rows are the rims, with self-paired rim rows on their planes.
    /// Use them to decide sides, never as positions to publish.
    pub fn seated(&self, points: &[Point]) -> Vec<Point> {
        let mut points = points.to_vec();
        for mirror in &self.rows {
            for (i, &j) in mirror.partners.iter().enumerate() {
                if i == j {
                    seat(&mut points[i], mirror.mask);
                }
            }
        }
        points
    }
    /// The source mesh with the self-paired `vertices` on their planes.
    fn seated_mesh(
        &self,
        mesh: &MeshInput,
        vertices: &BTreeSet<usize>,
    ) -> Result<MeshInput, Error> {
        let axes = self.rows.iter().fold(0, |axes, mirror| {
            axes | if mirror.mask.count_ones() == 1 {
                mirror.mask
            } else {
                0
            }
        });
        let moved: Vec<_> = vertices
            .iter()
            .filter_map(|&v| {
                let mut p = mesh.point(v);
                for crate::region_context::AxisMap { axis, map } in self.source.iter() {
                    if axes & (1 << axis) != 0 && map.get(v) == Mirrored::Partner(v) {
                        p[*axis] = 0.;
                    }
                }
                (p != mesh.point(v)).then_some(crate::Position::new(v, p))
            })
            .collect();
        mesh.updated(&moved)
    }
}
fn seat(point: &mut Point, mask: u8) {
    for (axis, value) in point.iter_mut().enumerate() {
        if mask & (1 << axis) != 0 {
            *value = 0.;
        }
    }
}

/// Restrict the captured source maps to the fixed borders, before any layout trials.
pub fn rim_maps(
    rings: &[Vec<usize>],
    masks: &[u8],
    maps: &crate::source_constraints::Maps,
) -> Result<RimMaps, crate::region_context::Problem> {
    use crate::region_context::Problem;
    if masks.is_empty() {
        return Ok(RimMaps::default());
    }
    let rim: Vec<_> = rings.iter().flatten().copied().collect();
    let rows: HashMap<_, _> = rim.iter().enumerate().map(|(i, &v)| (v, i)).collect();
    let edges: HashSet<_> = rings
        .iter()
        .flat_map(|r| {
            r.iter()
                .zip(r.iter().cycle().skip(1))
                .map(|(&a, &b)| crate::vector::edge(a, b))
        })
        .collect();
    let mut result = Vec::new();
    for &mask in masks {
        let mut partners = Vec::with_capacity(rim.len());
        for &v in &rim {
            let mut w = v;
            for crate::region_context::AxisMap { axis, map } in maps.iter() {
                if mask & (1 << axis) != 0 {
                    w = map
                        .at(w)
                        .and_then(Mirrored::partner)
                        .ok_or(Problem::SourceReflection(v))?;
                }
            }
            partners.push(*rows.get(&w).ok_or(Problem::SymmetryEvidence {
                message: format!("Vertex {v} mirrors outside the fixed band borders."),
                vertices: vec![v, w],
            })?);
        }
        for &(a, b) in &edges {
            let (x, y) = (rim[partners[rows[&a]]], rim[partners[rows[&b]]]);
            if !edges.contains(&crate::vector::edge(x, y)) {
                return Err(Problem::SymmetryEvidence {
                    message: format!(
                        "Fixed border edge {a}–{b} has no matching mirror edge between vertices {x} and {y}."
                    ),
                    vertices: vec![a, b, x, y],
                });
            }
        }
        result.push(RimMirror { mask, partners });
    }
    Ok(RimMaps {
        rows: result,
        source: maps.clone(),
    })
}

pub fn layout_maps(
    mirrors: &RimMaps,
    layout: &Expanded,
    budget: &Budget,
) -> Result<Vec<Vec<usize>>, Error> {
    face_maps(
        mirrors,
        layout.input.points.len(),
        &layout.input.faces,
        budget,
    )
}

/// Extend the captured rim pairing through a band's faces. Positions take no part.
pub fn face_maps(
    mirrors: &RimMaps,
    count: usize,
    faces: &[Vec<usize>],
    budget: &Budget,
) -> Result<Vec<Vec<usize>>, Error> {
    mirrors
        .iter()
        .map(|mirror| {
            crate::reflection::extend_cycles(
                &mirror.partners,
                count,
                faces,
                Some(budget),
                Some(mirror.mask),
            )?
            .ok_or(Error::Solve {
                message: "The band layout does not preserve mirrored face connectivity.",
                reasons: 0,
            })
        })
        .collect()
}

/// Whether a selected face runs along the rim edge from `start` to `end` (rim rows).
struct Vote {
    along: bool,
    start: usize,
    end: usize,
}
/// One way to align the second rim with the first, and its straight-row distance.
struct Alignment {
    loss: f64,
    reverse: bool,
    offset: usize,
}
/// One bridge placement to try: template phase, rim alignment and whether the field opens.
struct Attempt {
    phase: usize,
    reverse: bool,
    offset: usize,
    opened: bool,
}
/// Scores a placement. A search that takes the first valid one has none.
type Rate<'a> = &'a (dyn Fn(&Expanded, &Budget) -> Result<crate::disk_input::Rated, Error> + Sync);
/// How a placement compares with others of its band: by its score, which reads folds too, or
/// without one by whether it folds.
#[derive(Clone, Copy, PartialEq, PartialOrd)]
struct Place {
    rank: Option<crate::fill_score::Rank>,
    folded: bool,
}
impl Place {
    fn clean(&self) -> bool {
        self.rank
            .map_or(!self.folded, |rank| rank.fit.clean() && !self.folded)
    }
}
/// A built band and how it compares.
struct Fitted {
    place: Place,
    band: Banded,
}
/// A built band and its rating, or none when nothing compared it or time ran out first.
pub struct Banded {
    pub layout: Expanded,
    pub rated: Option<crate::disk_input::Rated>,
}
/// The most bad corners a placement may have and still be repaired. In 25 band captures the
/// repair never succeeded on a strip of over 500 points that started with more than 99, and
/// those attempts cost the most.
const REPAIRABLE_CORNERS: usize = 128;

/// A band after fold repair, and whether it still folds.
struct Unfolded {
    layout: Expanded,
    folded: bool,
}

/// The two borders a surface field runs between.
#[derive(PartialEq, Eq, Hash)]
struct FieldRims {
    lower: Vec<usize>,
    upper: Vec<usize>,
}

impl FieldRims {
    fn of(lower: &[usize], upper: &[usize]) -> Self {
        Self {
            lower: lower.to_vec(),
            upper: upper.to_vec(),
        }
    }
}

struct Band<'a> {
    source: &'a MeshInput,
    /// `source` with its mirror seam exactly on the plane, for the half-band field.
    seated: MeshInput,
    rim: &'a [usize],
    faces: Vec<usize>,
    rows: usize,
    sizes: Vec<usize>,
    forward: bool,
    winding: Vec<(usize, usize)>,
    mirrors: RimMaps,
    seam: crate::work_queue::Seam,
    tangents: Vec<Point>,
    domain: Option<crate::band_field::Domain>,
    fields: HashMap<FieldRims, std::sync::Arc<crate::band_field::BandField>>,
    /// The fields other bands on this source have solved.
    known_fields: &'a crate::layout_checks::BandFields,
}
pub use crate::region_context::untangle::quad_edge_rotations;

/// Replace the shared edge of two quads while preserving their six outer edges.
fn repair_folded_quads(
    points: &[Point],
    faces: &[Vec<usize>],
    budget: &Budget,
) -> Result<Option<Vec<Vec<usize>>>, Error> {
    let mut result = faces.to_vec();
    let mut owners = HashMap::<_, Vec<usize>>::new();
    for (i, face) in faces.iter().enumerate() {
        for (&a, &b) in face.iter().zip(face.iter().cycle().skip(1)) {
            owners.entry(crate::vector::edge(a, b)).or_default().push(i);
        }
    }
    for i in 0..result.len() {
        budget.check()?;
        let face = result[i].clone();
        if crate::face_checks::valid_indexed(points, &face) {
            continue;
        }
        if face.len() != 4 {
            return Ok(None);
        }
        let mut rotated = face.clone();
        rotated.rotate_left(1);
        if crate::face_checks::valid_indexed(points, &rotated) {
            result[i] = rotated;
            continue;
        }
        let mut repaired = false;
        'neighbor: for j in 0..4 {
            let (a, b) = (face[j], face[(j + 1) % 4]);
            let old = crate::vector::edge(a, b);
            let Some(&k) = owners[&old].iter().find(|&&k| k != i) else {
                continue;
            };
            let other = &result[k];
            let Some(choices) = quad_edge_rotations(&face, other, j) else {
                continue;
            };
            for pair in choices {
                let new = crate::vector::edge(pair[0][0], pair[0][3]);
                if owners.contains_key(&new) {
                    continue;
                }
                let Some(valid) =
                    crate::validation::checked_faces_owned(points, pair.into(), None, budget)?
                else {
                    continue;
                };
                for f in [i, k] {
                    for (&x, &y) in result[f].iter().zip(result[f].iter().cycle().skip(1)) {
                        let key = crate::vector::edge(x, y);
                        let row = owners.get_mut(&key).unwrap();
                        row.retain(|&id| id != f);
                        if row.is_empty() {
                            owners.remove(&key);
                        }
                    }
                }
                for (f, cycle) in [i, k].into_iter().zip(valid) {
                    for (&x, &y) in cycle.iter().zip(cycle.iter().cycle().skip(1)) {
                        owners.entry(crate::vector::edge(x, y)).or_default().push(f);
                    }
                    result[f] = cycle;
                }
                repaired = true;
                break 'neighbor;
            }
        }
        if !repaired {
            return Ok(None);
        }
    }
    Ok(Some(result))
}

fn blend(a: Point, b: Point, t: f64) -> Point {
    let first = (1. - t) as f32;
    let second = t as f32;
    std::array::from_fn(|i| a[i] * first + b[i] * second)
}
fn point(points: &[Point], ring: &[usize], fraction: f64) -> Point {
    sample(points, ring.len(), fraction, |i| ring[i])
}
fn sample(points: &[Point], count: usize, fraction: f64, index: impl Fn(usize) -> usize) -> Point {
    let position = fraction.rem_euclid(1.) * count as f64;
    let row = position as usize;
    blend(
        points[index(row)],
        points[index((row + 1) % count)],
        position - row as f64,
    )
}
fn distance(a: Point, b: Point) -> f64 {
    let delta = sub(a, b);
    mathutils_dot(delta, delta)
}
/// Place one opposite corner across a very short fixed edge before projecting it.
fn align_short_rim_edges(
    points: &mut [Point],
    faces: &[Vec<usize>],
    boundary: usize,
    budget: &Budget,
) -> Result<(), Error> {
    for face in faces.iter().filter(|f| f.len() == 4) {
        budget.check()?;
        let lengths: [f64; 4] =
            std::array::from_fn(|i| distance(points[face[i]], points[face[(i + 1) % 4]]).sqrt());
        let i = (0..4)
            .min_by(|&i, &j| lengths[i].total_cmp(&lengths[j]))
            .unwrap();
        let shortest = lengths[i];
        let (a, b) = (face[i], face[(i + 1) % 4]);
        if a.max(b) >= boundary
            || shortest == 0.
            || shortest >= lengths.into_iter().fold(0., f64::max) * f64::from(f32::EPSILON)
        {
            continue;
        }
        let tangent = sub(points[b], points[a]).map(|x| x / shortest as f32);
        let mid: Point = std::array::from_fn(|j| (points[a][j] + points[b][j]) * 0.5);
        let along = |v: usize| mathutils_dot(sub(points[v], mid), tangent) as f32;
        if let Some(v) = face
            .iter()
            .copied()
            .filter(|&v| v >= boundary)
            .min_by(|&a, &b| along(a).abs().total_cmp(&along(b).abs()))
        {
            let shift = along(v);
            points[v] = std::array::from_fn(|j| points[v][j] - shift * tangent[j]);
        }
    }
    Ok(())
}

fn template(
    width: usize,
    height: usize,
    changes: Vec<crate::layout::Transition>,
    budget: &Budget,
) -> Result<crate::adaptive::Layout, Error> {
    let end = width as i64 + changes.iter().map(|t| i64::from(t.change)).sum::<i64>();
    if end < 1 {
        return Err(Error::Invalid("Band transition consumed the strip"));
    }
    crate::layout::generate(
        &crate::layout::Spec {
            width,
            height,
            transitions: changes,
            start: 0,
        },
        width + end as usize + 2 * height,
        &|| budget.check(),
    )
}
fn arc(
    points: &[Point],
    ring: &[usize],
    axis: usize,
    partners: &[usize],
) -> Result<Vec<usize>, Error> {
    let fixed: Vec<_> = ring
        .iter()
        .enumerate()
        .filter_map(|(i, &v)| (partners[v] == v).then_some(i))
        .collect();
    if fixed.len() != 2 {
        return Err(Error::Solve {
            message: "A mirrored band needs two existing vertices on the symmetry plane on each border. Existing border edges are not split.",
            reasons: 0,
        });
    }
    let (a, b) = (fixed[0], fixed[1]);
    if 2 * (b - a) != ring.len() {
        return Err(Error::Solve {
            message: "A mirrored band needs equal edge counts on both sides of each fixed border.",
            reasons: 0,
        });
    }
    for rows in [
        ring[a..=b].to_vec(),
        ring[b..].iter().chain(&ring[..=a]).copied().collect(),
    ] {
        if rows.len() > 2
            && rows
                .iter()
                .all(|&v| points[v][axis] >= -(crate::reflection::MIRROR_DISTANCE as f32))
        {
            return Ok(rows);
        }
    }
    Err(Error::Solve {
        message: "The band border crosses the symmetry plane more than twice.",
        reasons: 0,
    })
}
pub struct ReflectedSides {
    first_count: usize,
    pub axis: usize,
    pub lower: Vec<usize>,
    pub upper: Vec<usize>,
}
pub fn reflected_sides(
    boundary: &[Point],
    first: &[usize],
    second: &[usize],
    RimMirror { mask, partners }: &RimMirror,
) -> Result<ReflectedSides, Error> {
    if ![1, 2, 4].contains(mask) {
        return Err(Error::Solve {
            message: "The band needs a single reflection plane for its seam.",
            reasons: 0,
        });
    }
    let axis = mask.trailing_zeros() as usize;
    let lower = arc(boundary, first, axis, partners)?;
    let mut upper = arc(boundary, second, axis, partners)?;
    if distance(boundary[lower[0]], boundary[*upper.last().unwrap()])
        + distance(boundary[*lower.last().unwrap()], boundary[upper[0]])
        < distance(boundary[lower[0]], boundary[upper[0]])
            + distance(
                boundary[*lower.last().unwrap()],
                boundary[*upper.last().unwrap()],
            )
    {
        upper.reverse();
    }
    Ok(ReflectedSides {
        axis,
        lower,
        upper,
        first_count: first.len(),
    })
}
/// A band template between two rims: its points, quads and the row count it used.
pub struct SectorLayout {
    pub points: Vec<SectorPoint>,
    pub faces: Vec<Vec<usize>>,
    pub height: usize,
}

fn sectors(
    a: usize,
    b: usize,
    rows: usize,
    phase: usize,
    closed: bool,
    budget: &Budget,
) -> Result<SectorLayout, Error> {
    sector_layout(a, b, rows, phase, closed, None, budget)
}

pub fn sector_layout(
    a: usize,
    b: usize,
    rows: usize,
    phase: usize,
    closed: bool,
    span_extra: Option<usize>,
    budget: &Budget,
) -> Result<SectorLayout, Error> {
    // A sector can absorb one +/-2 transition per row. Spread transitions
    // around the circumference before adding rows across the band.
    let changes = a.abs_diff(b) / 2;
    let sectors = changes.max(1).min(if span_extra.is_some() {
        a.min(b)
    } else {
        (a.min(b) / 3).max(1)
    });
    let height = rows.max(changes.div_ceil(sectors)).max(1);
    let mut uv = Vec::new();
    let mut faces = Vec::new();
    let mut seams = HashMap::new();
    for sector in 0..sectors {
        let station = |i: usize| {
            let base = i * a.min(b) / sectors;
            let wide = base + 2 * (i * changes / sectors);
            if a > b { (wide, base) } else { (base, wide) }
        };
        let (i, k) = station(sector);
        let (j, l) = station(sector + 1);
        let width = j - i;
        let end = l - k;
        let delta = width.abs_diff(end) / 2;
        let sign = if end > width { 2 } else { -2 };
        let wider = |step: usize| {
            (width as i32 + sign * step as i32).max(width as i32 + sign * (step + 1) as i32)
                as usize
        };
        let mut edits = Vec::new();
        for step in 0..delta {
            let wide = wider(step);
            let span = (3 + span_extra.unwrap_or(0)).min(wide);
            // Space count changes across the band and center each transition in its sector.
            let row = (2 * step + 1) * height / (2 * delta);
            let start = if phase == 0 {
                (wide - span) / 2
            } else {
                (phase + sector) % (wide - span + 1)
            };
            edits.push(crate::layout::Transition {
                row,
                change: sign,
                offset: start,
                span,
            });
        }
        let layout = template(width, height, edits, budget)?;
        let mut ids = Vec::with_capacity(layout.uv.len());
        for &[u, v] in &layout.uv {
            let lo = (i as f64 + u * width as f64) / a as f64;
            let hi = (k as f64 + u * end as f64) / b as f64;
            let join = (u == 0. || u == 1.).then(|| {
                let side = sector + usize::from(u == 1.);
                (
                    if closed { side % sectors } else { side },
                    (v * height as f64).round() as usize,
                )
            });
            let id = if let Some(id) = join.and_then(|key| seams.get(&key)).copied() {
                id
            } else {
                let id = uv.len();
                uv.push(SectorPoint {
                    first: lo,
                    second: hi,
                    across: v,
                });
                if let Some(key) = join {
                    seams.insert(key, id);
                }
                id
            };
            ids.push(id);
        }
        for quad in layout.faces {
            let f: Vec<_> = quad.into_iter().map(|v| ids[v]).collect();
            faces.push(f);
        }
    }
    Ok(SectorLayout {
        points: uv,
        faces,
        height,
    })
}
/// How far around a pole a strip's count change is eased, and in how many rounds.
const SETTLED_RINGS: usize = 1;
const SETTLE_ROUNDS: usize = 8;

/// Ease the vertices around each pole of a strip over the surface. A count change is built on
/// straight rows, where the columns that merge leave faces with nearly straight and nearly
/// closed corners. Each group of eased vertices that touch keeps its places only where they
/// shape its faces better.
fn settle_transitions(
    mut points: Vec<Point>,
    faces: &[Vec<usize>],
    fixed: usize,
    masks: &[u8],
    partners: &[Vec<usize>],
    tree: &TriangleDistance,
    budget: &Budget,
) -> Result<Vec<Point>, Error> {
    let mut neighbors = vec![BTreeSet::new(); points.len()];
    let mut touching = vec![Vec::new(); points.len()];
    for (f, face) in faces.iter().enumerate() {
        for (i, &a) in face.iter().enumerate() {
            let b = face[(i + 1) % face.len()];
            neighbors[a].insert(b);
            neighbors[b].insert(a);
            touching[a].push(f);
        }
    }
    let mut free: BTreeSet<usize> = (fixed..points.len())
        .filter(|&v| !neighbors[v].is_empty() && neighbors[v].len() != 4)
        .collect();
    for _ in 0..SETTLED_RINGS {
        let grown: Vec<usize> = free
            .iter()
            .flat_map(|&v| neighbors[v].iter().copied())
            .filter(|&v| v >= fixed)
            .collect();
        free.extend(grown);
    }
    let start = points.clone();
    let weights = crate::fill_score::weights();
    while let Some(first) = free.pop_first() {
        let mut group = vec![first];
        let mut next = 0;
        while next < group.len() {
            for w in &neighbors[group[next]] {
                if free.remove(w) {
                    group.push(*w);
                }
            }
            next += 1;
        }
        let cells: BTreeSet<usize> = group
            .iter()
            .flat_map(|&v| touching[v].iter().copied())
            .collect();
        let shape = |points: &[Point]| {
            cells
                .iter()
                .map(|&f| {
                    let corners: Vec<_> =
                        faces[f].iter().map(|&v| points[v].map(f64::from)).collect();
                    let row: Vec<_> = (0..corners.len()).collect();
                    crate::fill_score::cell(&weights, &corners, &row).worst
                })
                .sum::<f64>()
        };
        let before = shape(&points);
        for _ in 0..SETTLE_ROUNDS {
            for &v in &group {
                let mean = crate::vector::mean(neighbors[v].iter().map(|&w| points[w]));
                points[v] = tree.nearest(mean, budget)?.point;
            }
        }
        if shape(&points) >= before {
            for &v in &group {
                points[v] = start[v];
            }
        }
    }
    crate::reflection::fit_partners(&mut points, fixed, masks, partners);
    Ok(points)
}
impl Band<'_> {
    fn bridge(
        &self,
        boundary: &[Point],
        first: &[usize],
        second: &[usize],
        lo: f64,
        hi: f64,
        v: f64,
    ) -> Point {
        let a = point(boundary, first, lo);
        let b = point(boundary, second, hi);
        let base = blend(a, b, v);
        if self.tangents.is_empty() {
            return base;
        }
        let d = sub(b, a);
        let length = distance(a, b).sqrt() as f32;
        let derivative = |ring: &[usize], u, sign: f32| {
            let tangent = point(&self.tangents, ring, u);
            if mathutils_dot(tangent, tangent) < 1e-12 {
                d
            } else {
                crate::vector::mathutils_normalized(tangent).map(|x| x * length * sign)
            }
        };
        let t = v as f32;
        let da = derivative(first, lo, 1.);
        let db = derivative(second, hi, -1.);
        std::array::from_fn(|i| {
            base[i] + t * (1. - t) * ((1. - t) * (da[i] - d[i]) - t * (db[i] - d[i]))
        })
    }
    #[allow(clippy::too_many_arguments)]
    fn construct(
        &self,
        boundary: &[Point],
        first: &[usize],
        second: &[usize],
        phase: usize,
        opened: bool,
        field: Option<&crate::band_field::BandField>,
        budget: &Budget,
    ) -> Result<Expanded, Error> {
        let a = first.len();
        let b = second.len();
        let odd = a.abs_diff(b) % 2;
        let SectorLayout {
            points: uv,
            faces: raw,
            ..
        } = sectors(a, b + odd, self.rows, phase, true, budget)?;
        let mut points = boundary.to_vec();
        let mut ids = Vec::with_capacity(uv.len());
        for SectorPoint {
            first: lo,
            second: hi,
            across: v,
        } in uv
        {
            let hi = (hi * (b + odd) as f64 / b as f64).min(1.);
            ids.push(if v == 0. {
                first[(lo.mul_add(a as f64, 0.).round() as usize) % a]
            } else if v == 1. {
                second[((hi * b as f64).round() as usize) % b]
            } else {
                let id = points.len();
                points.push(if let Some(field) = field {
                    field.place((1. - v) * lo + v * hi, v, opened, budget)?
                } else {
                    self.bridge(boundary, first, second, lo, hi, v)
                });
                id
            });
        }
        let faces = raw
            .into_iter()
            .map(|f| {
                let mut q: Vec<_> = f.iter().map(|&i| ids[i]).collect();
                q.dedup();
                if q.len() > 1 && q.first() == q.last() {
                    q.pop();
                }
                if !self.forward {
                    q.reverse();
                }
                q
            })
            .collect();
        Ok(Expanded::mapped(boundary.len(), points, faces))
    }
    /// Solve the surface field between two borders, unless it is solved already. The surface
    /// under it is prepared once for the band.
    fn prepare_field(
        &mut self,
        lower: &[usize],
        upper: &[usize],
        axis: Option<usize>,
        budget: &Budget,
    ) -> Result<(), Error> {
        let key = FieldRims::of(lower, upper);
        if self.fields.contains_key(&key) {
            return Ok(());
        }
        let rows = |border: &[usize]| border.iter().map(|&v| self.rim[v]).collect();
        let shared = crate::layout_checks::BandFieldKey {
            lower: rows(lower),
            upper: rows(upper),
            faces: self.faces.clone(),
            masks: self.mirrors.iter().map(|mirror| mirror.mask).collect(),
            axis,
        };
        let field = self.known_fields.field(shared, || {
            let domain = match &self.domain {
                Some(domain) => domain,
                None => {
                    let mesh = if axis.is_some() {
                        &self.seated
                    } else {
                        self.source
                    };
                    let domain = crate::band_field::Domain::new(mesh, &self.faces, axis, budget)?;
                    self.domain.insert(domain)
                }
            };
            domain.field(lower, upper, self.rim, budget)
        })?;
        self.fields.insert(key, field);
        Ok(())
    }
    #[allow(clippy::too_many_arguments)]
    fn construct_reflected(
        &mut self,
        boundary: &[Point],
        sides: &ReflectedSides,
        phase: usize,
        smooth: bool,
        opened: bool,
        tree: Option<&TriangleDistance>,
        budget: &Budget,
    ) -> Result<Expanded, Error> {
        let axis = sides.axis;
        let lower = &sides.lower;
        let upper = &sides.upper;
        let width = lower.len() - 1;
        let rim_end = upper.len() - 1;
        // Move the last template interval onto the seam when the two half-rims
        // have opposite parity. This adds a seam segment without splitting a rim.
        let end = rim_end + width.abs_diff(rim_end) % 2;
        let SectorLayout {
            points: uv,
            faces,
            height,
        } = sectors(width, end, self.rows, phase, false, budget)?;
        if !self.faces.is_empty() {
            self.prepare_field(lower, upper, Some(axis), budget)?;
        }
        let field = self.fields.get(&FieldRims::of(lower, upper));
        let mut points = boundary.to_vec();
        let mut indices = Vec::new();
        let mut folded_corner = None;
        let mut seam = HashSet::new();
        for SectorPoint {
            first: lo,
            second: hi,
            across: v,
        } in uv
        {
            let u = (1. - v) * lo + v * hi;
            budget.check()?;
            let turn = end != rim_end && u == 1. && v == 1.;
            let (u, v) = if end != rim_end {
                let along = u * end as f64;
                (
                    (1. - v) * u + v * (along / rim_end as f64).min(1.),
                    v * (1. - (along - rim_end as f64).max(0.) / (height + 1) as f64),
                )
            } else {
                (u, v)
            };
            let index = if v == 0. {
                lower[(u * width as f64).round_ties_even() as usize]
            } else if v == 1. {
                upper[(u * rim_end as f64).round_ties_even() as usize]
            } else {
                let mut p = if let Some(field) = field {
                    field.place(u, v, opened, budget)?
                } else {
                    let arc_point = |rows: &[usize]| {
                        let t = u * (rows.len() - 1) as f64;
                        let i = t as usize;
                        blend(
                            boundary[rows[i]],
                            boundary[rows[(i + 1).min(rows.len() - 1)]],
                            t - i as f64,
                        )
                    };
                    blend(arc_point(lower), arc_point(upper), v)
                };
                if u == 0. || u == 1. {
                    p[axis] = 0.;
                }
                let index = points.len();
                points.push(p);
                index
            };
            if turn {
                folded_corner = Some(index);
            }
            indices.push(index);
            if u == 0. || u == 1. {
                seam.insert(index);
            }
        }
        let forward = if lower[1] == (lower[0] + 1) % sides.first_count {
            self.forward
        } else {
            !self.forward
        };
        let mut half: Vec<Vec<_>> = faces
            .into_iter()
            .map(|face| {
                let mut face: Vec<_> = face.into_iter().map(|v| indices[v]).collect();
                if !forward {
                    face.reverse();
                }
                face
            })
            .collect();
        let mut mirrored: HashMap<_, _> = self.mirrors[0]
            .partners
            .iter()
            .copied()
            .enumerate()
            .collect();
        for i in boundary.len()..points.len() {
            if seam.contains(&i) {
                mirrored.insert(i, i);
            } else {
                mirrored.insert(i, points.len());
                mirrored.insert(points.len(), i);
                let mut p = points[i];
                p[axis] = -p[axis];
                points.push(p);
            }
        }
        if let Some(corner) = folded_corner {
            // Move the template corner onto the actual fixed rim endpoint.
            // Rotating the other interior edge would leave a valence-two vertex
            // one step farther along the seam.
            let i = half.iter().position(|f| f.contains(&corner)).unwrap();
            let mut q = half[i].clone();
            let start = q.iter().position(|&v| v == corner).unwrap();
            q.rotate_left(start);
            let tip = *upper.last().unwrap();
            let k = if q[1] == tip {
                1
            } else if q[3] == tip {
                2
            } else {
                return Err(Error::Solve {
                    message: "The parity transition does not reach the rim endpoint.",
                    reasons: 0,
                });
            };
            let (a, b) = (q[k], q[k + 1]);
            let (j, t) = half
                .iter()
                .enumerate()
                .find_map(|(j, f)| {
                    (0..4)
                        .find(|&t| f[t] == b && f[(t + 1) % 4] == a)
                        .map(|t| (j, t))
                })
                .ok_or(Error::Solve {
                    message: "The parity transition needs an adjacent quad.",
                    reasons: 0,
                })?;
            let f = &half[j];
            let mut hex = q[..=k].to_vec();
            hex.extend([f[(t + 2) % 4], f[(t + 3) % 4]]);
            hex.extend_from_slice(&q[k + 1..]);
            half[i] = hex[..4].to_vec();
            half[j] = vec![hex[0], hex[3], hex[4], hex[5]];
        }
        if folded_corner.is_some() && smooth {
            let mut neighbors = vec![BTreeSet::new(); points.len()];
            for f in &half {
                for (&a, &b) in f.iter().zip(f.iter().cycle().skip(1)) {
                    neighbors[a].insert(b);
                    neighbors[b].insert(a);
                }
            }
            for _ in 0..30 {
                let old = points.clone();
                for (v, adjacent) in neighbors.iter().enumerate().skip(boundary.len()) {
                    if adjacent.is_empty() {
                        continue;
                    }
                    budget.check()?;
                    let p = crate::vector::mean(adjacent.iter().map(|&j| old[j]));
                    let mut q = blend(old[v], p, 0.5);
                    if seam.contains(&v) {
                        q[axis] = 0.;
                    }
                    if let Some(tree) = tree {
                        q = tree.nearest(q, budget)?.point;
                    }
                    if seam.contains(&v) {
                        q[axis] = 0.;
                    }
                    points[v] = q;
                    q[axis] = -q[axis];
                    points[mirrored[&v]] = q;
                }
            }
        }
        let mut faces = half.clone();
        faces.extend(half.iter().map(|f| {
            crate::reflection::reversed_winding(f)
                .map(|v| mirrored[v])
                .collect()
        }));
        Ok(Expanded::mapped(boundary.len(), points, faces))
    }
    /// The band moved onto `tree`, the surface of the source `folds` guides, and checked.
    fn project(
        &self,
        layout: Expanded,
        tree: Option<&TriangleDistance>,
        folds: Option<&std::sync::Arc<crate::disk_input::RowSource>>,
        budget: &Budget,
    ) -> Result<Expanded, Error> {
        let Some(guide) = folds else {
            return self.placed(&layout, tree, folds, budget);
        };
        // Different counts and coarseness levels construct the same band many times.
        let key = crate::layout_checks::BandPlacement {
            geometry: crate::layout_checks::Geometry(layout.input.clone()),
            masks: self.mirrors.iter().map(|mirror| mirror.mask).collect(),
            partners: self
                .mirrors
                .iter()
                .map(|mirror| mirror.partners.clone())
                .collect(),
            axes: self.seam.axes().to_vec(),
            winding: self.winding.clone(),
            borders: self.sizes.len(),
            projected: tree.is_some(),
        };
        let placed = guide
            .checks
            .band(key, || self.placed(&layout, tree, folds, budget))?;
        Ok(placed.with_origins_from(&layout))
    }

    fn placed(
        &self,
        layout: &Expanded,
        tree: Option<&TriangleDistance>,
        folds: Option<&std::sync::Arc<crate::disk_input::RowSource>>,
        budget: &Budget,
    ) -> Result<Expanded, Error> {
        let crate::adaptive::Input {
            boundary: count,
            points: source,
            faces,
        } = layout.input.as_ref();
        let mut points = source.clone();
        let partners = layout_maps(&self.mirrors, layout, budget)?;
        let masks: Vec<u8> = self.mirrors.iter().map(|mirror| mirror.mask).collect();
        let maps = masks
            .iter()
            .zip(&partners)
            .map(|(mask, row)| crate::area_fit::MirrorMap {
                mask: *mask,
                partners: row.iter().copied().enumerate().collect(),
            })
            .collect::<Vec<_>>();
        let rows: Vec<_> = (*count..points.len()).collect();
        let indices = rows.iter().enumerate().map(|(i, &v)| (v, i)).collect();
        let order = crate::area_fit::order_by_index(
            source
                .iter()
                .copied()
                .enumerate()
                .map(|(v, p)| crate::Position::new(v, p)),
        );
        if tree.is_some() {
            align_short_rim_edges(&mut points, faces, *count, budget)?;
        }
        let mut projected = Vec::new();
        for &v in &rows {
            let (hit, distance) = match tree {
                Some(tree) => {
                    let nearest = tree.nearest(points[v], budget)?;
                    (nearest.point, nearest.distance)
                }
                None => (points[v], 0.),
            };
            if !distance.is_finite() {
                return Err(Error::Solve {
                    message: "The new band could not be projected onto its source surface.",
                    reasons: 0,
                });
            }
            projected.push(hit);
        }
        let projected =
            crate::area_fit::correspond(&rows, &indices, &projected, &maps, &order, budget)?;
        for (v, p) in rows.into_iter().zip(projected) {
            points[v] = p;
        }
        if let Some(tree) = tree {
            points = settle_transitions(points, faces, *count, &masks, &partners, tree, budget)?;
        }
        let mut edges: HashMap<_, Vec<_>> = HashMap::new();
        for face in faces {
            budget.check()?;
            if !(3..=4).contains(&face.len()) {
                return Err(Error::Solve {
                    message: "The band bridge did not preserve quad faces and both boundary joins.",
                    reasons: 0,
                });
            }
            for i in 0..face.len() {
                let a = face[i];
                let b = face[(i + 1) % face.len()];
                edges.entry(crate::vector::edge(a, b)).or_default().push(a);
            }
        }
        if self
            .winding
            .iter()
            .any(|&(a, b)| edges.get(&crate::vector::edge(a, b)) != Some(&vec![a]))
            || edges
                .values()
                .any(|starts| starts.len() == 2 && starts[0] == starts[1])
        {
            return Err(Error::Solve {
                message: "The proposed band could not join every edge with a consistent face orientation.",
                reasons: 0,
            });
        }
        if self.sizes.len() > 2
            && (edges.values().filter(|v| v.len() == 1).count() != *count
                || edges.values().any(|v| v.len() > 2))
        {
            return Err(Error::Solve {
                message: "The proposed band leaves an unintended opening or puts more than two faces on a join edge.",
                reasons: 0,
            });
        }
        let mut cycles =
            crate::validation::checked_faces_owned(&points, faces.clone(), None, budget)?;
        let clear = |points: &[Point], cycles: &Option<Vec<Vec<usize>>>| {
            cycles.as_ref().map_or(Ok(false), |cycles| {
                crate::band_intersection::valid(points, cycles, budget)
            })
        };
        // Rows crowded or sheared beside a sharply turning rim fail the shape checks or fold
        // into one another.
        let mut sound = clear(&points, &cycles)?;
        if let Some(guide) = folds
            && !sound
        {
            let records = [crate::unfold::GuidedFaces {
                guide: Some(guide.clone()),
                faces: faces.clone(),
            }];
            if let Some(repaired) = crate::unfold::unfold(
                &points,
                *count,
                &records,
                &masks,
                &partners,
                REPAIRABLE_CORNERS,
                budget,
            )? {
                points = repaired.points;
                cycles =
                    crate::validation::checked_faces_owned(&points, faces.clone(), None, budget)?;
                sound = clear(&points, &cycles)?;
            }
        }
        if cycles.is_none() && tree.is_some() && self.mirrors.is_empty() {
            cycles = repair_folded_quads(&points, faces, budget)?;
            sound = clear(&points, &cycles)?;
        }
        let Some(cycles) = cycles else {
            return Err(Error::Solve {
                message: "A face in the proposed band failed the shape checks after fitting to the surface.",
                reasons: 0,
            });
        };
        if !sound {
            return Err(Error::Solve {
                message: "The band intersects itself between its fixed rims.",
                reasons: 0,
            });
        }
        if !self.seam.admits(&self.mirrors.seated(&points), &cycles) {
            return Err(Error::Solve {
                message: "A generated band face crosses a protected mirror plane.",
                reasons: crate::errors::reason::SEAM_CROSSING,
            });
        }
        Ok(Expanded::mapped(*count, points, cycles).with_origins_from(layout))
    }
    /// Remove the folds finishing would refuse, or keep `layout` when that fails or its
    /// repair breaks another band check.
    fn unfold(
        &self,
        layout: Expanded,
        folds: Option<&std::sync::Arc<crate::disk_input::RowSource>>,
        exterior: crate::region_context::untangle::LayoutBoundary<'_>,
        budget: &Budget,
    ) -> Result<Unfolded, Error> {
        let Some(guide) = folds else {
            return Ok(Unfolded {
                layout,
                folded: false,
            });
        };
        let crate::adaptive::Input {
            boundary,
            points,
            faces,
        } = layout.input.as_ref();
        if guide.unfolded(usize::MAX, points, faces, budget)? {
            return Ok(Unfolded {
                layout,
                folded: false,
            });
        }
        let records = [crate::unfold::GuidedFaces {
            guide: Some(guide.clone()),
            faces: faces.clone(),
        }];
        let masks: Vec<u8> = self.mirrors.iter().map(|mirror| mirror.mask).collect();
        let maps = layout_maps(&self.mirrors, &layout, budget)?;
        if let Some(crate::unfold::Repaired {
            points,
            folded: false,
        }) = crate::unfold::unfold(
            points,
            *boundary,
            &records,
            &masks,
            &maps,
            REPAIRABLE_CORNERS,
            budget,
        )? && crate::band_intersection::valid(&points, faces, budget)?
            && self.seam.admits(&self.mirrors.seated(&points), faces)
            && exterior.clear(&points, faces, budget)?
        {
            return Ok(Unfolded {
                layout: layout.remapped(*boundary, points, faces.clone()),
                folded: false,
            });
        }
        Ok(Unfolded {
            layout,
            folded: true,
        })
    }
    /// Check a sector fill and clear its folds, as strips are when they are placed. It
    /// stands as it was when time runs out.
    fn finish_sectors(
        &self,
        mut made: Banded,
        folds: Option<&std::sync::Arc<crate::disk_input::RowSource>>,
        exterior: crate::region_context::untangle::LayoutBoundary<'_>,
        rate: Rate<'_>,
        limited: &mut bool,
        budget: &Budget,
    ) -> Result<Banded, Error> {
        let finished = (|made: &mut Banded| {
            let layout = self.project(made.layout.clone(), None, folds, budget)?;
            if layout.input.points != made.layout.input.points
                || layout.input.faces != made.layout.input.faces
            {
                *made = Banded {
                    layout,
                    rated: None,
                };
            }
            if made
                .rated
                .as_ref()
                .is_some_and(|rated| !rated.rank.fit.folded)
            {
                return Ok(());
            }
            let Unfolded { layout, folded } =
                self.unfold(made.layout.clone(), folds, exterior, budget)?;
            if !folded {
                let rated = Some(rate(&layout, budget)?);
                *made = Banded { layout, rated };
            }
            Ok(())
        })(&mut made);
        match finished {
            Err(Error::Timeout) => *limited = true,
            finished => finished?,
        }
        Ok(made)
    }
    /// Plan the strip between two rims.
    /// Rows run either straight between the rims or along the surface. Of each kind the first
    /// placement that meets the Surface Fit Target without folding stands, and the better score
    /// of the two is used; without any, the best one found. Without `rate` the first placement
    /// that does not fold is used.
    #[allow(clippy::too_many_arguments)]
    fn plan(
        &mut self,
        first: Vec<Point>,
        second: Vec<Point>,
        tree: Option<&TriangleDistance>,
        rate: Option<Rate<'_>>,
        folds: Option<&std::sync::Arc<crate::disk_input::RowSource>>,
        exterior: crate::region_context::untangle::LayoutBoundary<'_>,
        budget: &Budget,
        failures: &mut Rejections,
    ) -> Result<Option<Banded>, Error> {
        let first_count = first.len();
        let second_count = second.len();
        let points: Vec<_> = first.into_iter().chain(second).collect();
        let first: Vec<_> = (0..first_count).collect();
        let second: Vec<_> = (first_count..points.len()).collect();
        let seated = self.mirrors.seated(&points);
        let mut candidates = Vec::new();
        let upper_forward = self
            .winding
            .iter()
            .find(|&&(a, _)| a >= first_count)
            .map(|&(a, b)| b == first_count + (a - first_count + 1) % second_count);
        // Faces traverse the two borders in opposite directions.
        for reverse in [false, true] {
            if upper_forward.is_some_and(|forward| reverse != (forward == self.forward)) {
                continue;
            }
            for offset in 0..second_count {
                budget.check()?;
                let index = |i| {
                    let row = (offset + i) % second_count;
                    second[if reverse { second_count - 1 - row } else { row }]
                };
                let count = first_count.max(second_count);
                let loss = if first_count == second_count {
                    first
                        .iter()
                        .enumerate()
                        .map(|(i, &a)| distance(points[a], points[index(i)]))
                        .sum::<f64>()
                } else {
                    (0..count)
                        .map(|i| {
                            distance(
                                point(&points, &first, i as f64 / count as f64),
                                sample(&points, second_count, i as f64 / count as f64, index),
                            )
                        })
                        .sum()
                };
                candidates.push(Alignment {
                    loss,
                    reverse,
                    offset,
                });
            }
        }
        candidates.sort_by(|a, b| a.loss.total_cmp(&b.loss));
        let different = first_count != second_count;
        let mut seen = HashSet::new();
        candidates.truncate(if different { 8 } else { 1 });
        let phases = 0..if different {
            4
        } else if tree.is_some() {
            2
        } else {
            1
        };
        let mut attempts = Vec::new();
        for phase in phases {
            for &Alignment {
                reverse, offset, ..
            } in &candidates
            {
                attempts.push(Attempt {
                    phase,
                    reverse,
                    offset,
                    opened: false,
                });
                if phase > 0 && tree.is_some() {
                    attempts.push(Attempt {
                        phase,
                        reverse,
                        offset,
                        opened: true,
                    });
                }
            }
        }
        let mut closest: Option<Fitted> = None;
        let mut settled = [false; 2];
        let mut refused: [Rejections; 2] = Default::default();
        'placements: for Attempt {
            phase,
            reverse,
            offset,
            opened,
        } in attempts
        {
            let kind = usize::from(phase > 0);
            if settled[kind] {
                continue;
            }
            // Straight rows between the rims miss a swelling surface at every offset.
            if phase == 0 && closest.is_some() && self.mirrors.is_empty() {
                continue;
            }
            let second: Vec<_> = (0..second_count)
                .map(|i| {
                    let row = (offset + i) % second_count;
                    second[if reverse { second_count - 1 - row } else { row }]
                })
                .collect();
            if budget.expired() {
                if closest.is_some() {
                    break;
                }
                return Err(Error::Timeout);
            }
            let sides = if self.mirrors.is_empty() {
                None
            } else {
                match reflected_sides(&seated, &first, &second, &self.mirrors[0]) {
                    Ok(sides) => {
                        if !seen.insert((phase, opened, sides.lower.clone(), sides.upper.clone())) {
                            continue;
                        }
                        Some(sides)
                    }
                    Err(Error::Solve { message, reasons }) => {
                        failures.record(message, reasons);
                        continue;
                    }
                    Err(error) => return Err(error),
                }
            };
            if opened {
                let rows = sides.as_ref().map_or_else(
                    || FieldRims::of(&first, &second),
                    |sides| FieldRims::of(&sides.lower, &sides.upper),
                );
                // The attempt before this one had no field, or already spaced its rows so.
                if self.fields.get(&rows).is_none_or(|field| field.folded()) {
                    continue;
                }
            }
            let blends = if sides
                .as_ref()
                .is_some_and(|s| s.lower.len().abs_diff(s.upper.len()) % 2 == 1)
            {
                &[false, true][..]
            } else {
                &[false][..]
            };
            for &smooth in blends {
                let candidate = if let Some(sides) = &sides {
                    self.construct_reflected(&points, sides, phase, smooth, opened, tree, budget)
                } else {
                    if phase > 0 && tree.is_some() {
                        match self.prepare_field(&first, &second, None, budget) {
                            Ok(()) => (),
                            Err(Error::Solve { message, reasons }) => {
                                failures.record(message, reasons);
                                refused[kind].record(message, reasons);
                                continue;
                            }
                            Err(Error::Timeout) if closest.is_some() => break 'placements,
                            Err(e) => return Err(e),
                        }
                    }
                    self.construct(
                        &points,
                        &first,
                        &second,
                        phase,
                        opened,
                        // Straight rows stay straight whichever row counts were tried before.
                        self.fields
                            .get(&FieldRims::of(&first, &second))
                            .map(std::sync::Arc::as_ref)
                            .filter(|_| phase > 0),
                        budget,
                    )
                };
                let result = candidate.and_then(|layout| {
                    let layout = self.project(layout, tree, folds, budget)?;
                    if !exterior.clear(&layout.input.points, &layout.input.faces, budget)? {
                        return Err(Error::Solve {
                            message: "The band would worsen a crossing with an unselected face.",
                            reasons: 0,
                        });
                    }
                    // A placed band stands in for none when time runs out before it is compared.
                    let unrated = |layout, folded| Fitted {
                        place: Place { rank: None, folded },
                        band: Banded {
                            layout,
                            rated: None,
                        },
                    };
                    let Unfolded { layout, folded } =
                        match self.unfold(layout.clone(), folds, exterior, budget) {
                            Err(Error::Timeout) if closest.is_none() => {
                                return Ok(unrated(layout, true));
                            }
                            unfolded => unfolded?,
                        };
                    let Some(rate) = rate else {
                        return Ok(unrated(layout, folded));
                    };
                    let rated = match rate(&layout, budget) {
                        Err(Error::Timeout) if closest.is_none() => {
                            return Ok(unrated(layout, folded));
                        }
                        rated => rated?,
                    };
                    Ok(Fitted {
                        place: Place {
                            rank: Some(rated.rank),
                            folded,
                        },
                        band: Banded {
                            // Every rated placement is recorded, so that a losing one can be
                            // examined.
                            layout: layout.assessed(budget, "band placement", rated.score(), &[]),
                            rated: Some(rated),
                        },
                    })
                });
                match result {
                    Ok(fitted) => {
                        let clean = fitted.place.clean();
                        if clean && rate.is_none() {
                            return Ok(Some(fitted.band));
                        }
                        if closest.as_ref().is_none_or(|old| fitted.place < old.place) {
                            closest = Some(fitted);
                        }
                        if clean {
                            settled[kind] = true;
                            continue 'placements;
                        }
                    }
                    Err(Error::Solve { message, reasons }) => {
                        failures.record(message, reasons);
                        refused[kind].record(message, reasons);
                    }
                    Err(Error::Timeout) if closest.is_some() => break 'placements,
                    Err(error) => return Err(error),
                }
            }
        }
        for (kind, refused) in refused.iter().enumerate() {
            if !refused.counts.is_empty() {
                budget.journal.refusal(
                    "refused band placements",
                    [
                        crate::candidate_audit::Part::new("rows", self.rows as f64),
                        crate::candidate_audit::Part::new("kind", kind as f64),
                    ],
                    refused.since(&BTreeMap::new()),
                );
            }
        }
        Ok(closest.map(|fitted| fitted.band))
    }
}

/// A fitted band layout to reflect across the mirror planes in `mask` instead of planning one.
pub struct ReflectedCopy {
    pub mask: u8,
    pub layout: crate::adaptive::Input,
}
/// A rated band fit and its planning cost.
struct Scored {
    cost: crate::fill_score::Rank,
    rated: Expanded,
}
/// A completed band fit and whether the deadline stopped its search.
struct Raced {
    fit: Result<Option<Banded>, Fault>,
    stopped: bool,
}
/// A band fit to score, and whether the sector search produced it.
struct Outcome {
    result: Result<Option<Banded>, Fault>,
    from_sectors: bool,
}

#[allow(clippy::too_many_arguments)]
pub fn prepare(
    ctx: &RegionContext,
    rings: Vec<Vec<usize>>,
    mut faces: Vec<usize>,
    initial: Vec<Position>,
    mirrors: RimMaps,
    density: FaceTarget,
    allow_tris: bool,
    count_target: bool,
    scan: Scan,
    copy: Option<ReflectedCopy>,
    axes: Vec<usize>,
    requested_rows: Option<usize>,
    alternate_rows: bool,
    widen: bool,
    sectors: Option<band_sectors::SectorMaterials>,
    fit: bool,
    seconds: Option<f64>,
) -> Result<BandPlan, Fault> {
    if !crate::budget::valid_seconds(seconds)
        || rings.len() < 2
        || rings
            .iter()
            .any(|r| r.len() < 3 || r.iter().any(|&v| v >= ctx.flags.hidden.vertices.len()))
        || !density.factor.is_finite()
        || density.factor <= 0.
        || faces.iter().any(|&f| f >= ctx.flags.hidden.faces.len())
    {
        return Err(Error::Invalid("Invalid protected band input").into());
    }
    let edges = rings.iter().map(Vec::len).sum::<usize>();
    if !edges.is_multiple_of(2) && !allow_tris {
        let counts = rings
            .iter()
            .map(|ring| ring.len().to_string())
            .collect::<Vec<_>>()
            .join(", ");
        let mut error = Fault::solve(format!(
            "The fixed borders have {counts} edges ({edges} total). An all-quad fill requires an even total. Enable Allow Tris to permit a triangle. Show Problem Vertices selects the fixed borders."
        ));
        let vertices = rings.iter().flatten().copied().collect::<BTreeSet<_>>();
        error.details().vertices = Some(vertices.into_iter().collect());
        return Err(error);
    }
    let budget = Budget::start(seconds);
    faces.sort_unstable();
    faces.dedup();
    let current = (|| -> Result<_, Error> {
        ctx.prepare(&budget)?;
        ctx.with_mesh(&ctx.mesh.updated(&initial)?)
    })()?;
    let rim: Vec<_> = rings.iter().flatten().copied().collect();
    let row_limit = 131072 / rim.len();
    if let Some(count) = requested_rows
        && !(1..=row_limit).contains(&count)
    {
        let message = if row_limit == 0 {
            format!(
                "The band has {} border edges. This fill supports at most 131,072 border edges.",
                rim.len()
            )
        } else {
            format!(
                "This band has {} border edges and was asked to use {count} rows. It supports 1 to {row_limit} rows.",
                rim.len()
            )
        };
        return Err(Fault::solve(message));
    }
    let rows: HashMap<_, _> = rim.iter().enumerate().map(|(i, &v)| (v, i)).collect();
    let chosen: BTreeSet<_> = faces.iter().copied().collect();
    let empty = faces.is_empty();
    let facts = current.facts(&chosen, &budget)?;
    let mut barriers = BTreeSet::new();
    let mut winding = Vec::new();
    let mut tangents = if empty {
        vec![[0.; 3]; rim.len()]
    } else {
        Vec::new()
    };
    for ring in &rings {
        let mut votes = Vec::new();
        for (&a, &b) in ring.iter().zip(ring.iter().cycle().skip(1)) {
            let e = current
                .mesh
                .vertex_edge_rows(a)
                .iter()
                .map(|&e| e as usize)
                .find(|&e| current.ends(e).contains(&b))
                .ok_or(Error::Invalid("Missing band rim edge"))?;
            barriers.insert(e);
            if empty && current.linked(e).len() > 1 {
                return Err(Error::Solve {
                    message: "Both bridge rims must be open.",
                    reasons: 0,
                }
                .into());
            }
            for &face in current.linked(e) {
                let f = face as usize;
                if empty || chosen.contains(&f) {
                    let cycle = current.corners(f);
                    if empty {
                        let center =
                            crate::vector::mean(cycle.iter().map(|&v| current.point(v as usize)));
                        let mid = blend(current.point(a), current.point(b), 0.5);
                        let edge = crate::vector::mathutils_normalized(sub(
                            current.point(a),
                            current.point(b),
                        ));
                        let d = sub(mid, center);
                        let tangent = crate::vector::mathutils_normalized(sub(
                            d,
                            crate::vector::scale(edge, mathutils_dot(d, edge)),
                        ));
                        for v in [a, b] {
                            tangents[rows[&v]] = crate::vector::add(tangents[rows[&v]], tangent);
                        }
                    }
                    votes.push(Vote {
                        along: current.runs_along(f, a, b) != empty,
                        start: rows[&a],
                        end: rows[&b],
                    });
                }
            }
        }
        // The new faces take one direction along each border, even where a source normal
        // is flipped.
        let along = crate::region_context::settled(votes.iter().map(|v| v.along));
        winding.extend(votes.into_iter().map(|v| {
            if along {
                (v.start, v.end)
            } else {
                (v.end, v.start)
            }
        }));
    }
    let forward = winding
        .iter()
        .find(|&&(a, b)| a < rings[0].len() && b < rings[0].len())
        .is_none_or(|&(a, b)| b == (a + 1) % rings[0].len());
    let first: Vec<Point> = rings[0].iter().map(|&v| current.point(v)).collect();
    let second: Vec<Point> = rings[1..]
        .iter()
        .flatten()
        .map(|&v| current.point(v))
        .collect();
    // No edge can run along a mirror plane that passes between two fixed vertices.
    let points: Vec<_> = first.iter().chain(&second).copied().collect();
    let sides = mirrors.seated(&points);
    let plane_edge = !mirrors.is_empty() && !empty && {
        let tolerance = crate::reflection::MIRROR_DISTANCE as f32;
        (0..3)
            .filter(|&axis| mirrors.iter().any(|mirror| mirror.mask == 1 << axis))
            .any(|axis| {
                winding.iter().any(|&(a, b)| {
                    let (x, y) = (sides[a][axis], sides[b][axis]);
                    x.min(y) < -tolerance && x.max(y) > tolerance
                })
            })
    };
    if plane_edge && !axes.is_empty() {
        return Err(Error::Solve {
            message: "A fixed rim edge crosses the mirror plane.",
            reasons: crate::errors::reason::SEAM_CROSSING,
        }
        .into());
    }
    // The counts a factor of 1 and this request ask for, unknown on an empty bridge.
    let wanted = if empty {
        0.
    } else {
        crate::disk_input::target_count(density, &current, &chosen, &budget)?
    };
    let full = full_rows(&first, &second, wanted / density.factor);
    let surface = current.surface(faces.iter().copied());
    let mut band = Band {
        seated: mirrors.seated_mesh(&surface.mesh, &facts.vertices)?,
        source: &surface.mesh,
        rim: &rim,
        faces: surface.faces.clone(),
        rows: nominal_rows(full, density.factor, rim.len()),
        sizes: rings.iter().map(Vec::len).collect(),
        forward,
        winding,
        mirrors,
        seam: crate::work_queue::Seam::new(axes, crate::reflection::MIRROR_DISTANCE)?,
        domain: None,
        fields: HashMap::new(),
        known_fields: &current
            .row_cache
            .of::<crate::disk_input::RowCache>()
            .band_fields,
        tangents,
    };
    let mut limited = false;
    let mut fitted_rows = requested_rows;
    let mut level_cost = None;
    let layout = if let Some(ReflectedCopy {
        mask,
        layout:
            crate::adaptive::Input {
                boundary,
                mut points,
                mut faces,
            },
    }) = copy
    {
        if boundary != rim.len()
            || points.len() < boundary
            || faces.iter().any(|f| f.iter().any(|&v| v >= points.len()))
        {
            return Err(Error::Invalid("Invalid reflected band layout").into());
        }
        for p in &mut points {
            for (i, x) in p.iter_mut().enumerate() {
                if mask & (1 << i) != 0 {
                    *x = -*x;
                }
            }
        }
        for (p, q) in points.iter_mut().zip(first.iter().chain(&second)) {
            *p = *q;
        }
        if mask.count_ones() % 2 == 1 {
            for f in &mut faces {
                // Reversing around the same first corner reflects the validated diagonal.
                f[1..].reverse();
            }
        }
        let band = &band;
        band.project(
            Expanded::mapped(boundary, points, faces),
            None,
            None,
            &budget,
        )?
    } else {
        let target = if empty {
            band.rows as f64 * rim.len() as f64 / 2.
        } else {
            wanted
        };
        let reference = target / density.factor;
        // Only a Density request, which counts from the replaced faces, scores the face count.
        let counted = count_target && density.reference == crate::fill_options::Reference::Source;
        let rows = requested_rows.unwrap_or(band.rows);
        let tree = if empty {
            None
        } else {
            Some(TriangleDistance::from_mesh(
                &surface.mesh,
                surface.faces.clone(),
                &budget,
            )?)
        };
        // A band shaped another way is not compared with its source.
        let source = (!empty && fit)
            .then(|| crate::disk_input::RowSource::for_faces(&current, &chosen, &budget))
            .transpose()?;
        // Every band on the source checks the folds its row repair could make; the guide
        // is the cached one finishing checks the published fill with.
        let fold_guide = (!empty)
            .then(|| crate::disk_input::RowSource::for_faces(&current, &chosen, &budget))
            .transpose()?;
        let folds = fold_guide.as_ref();
        let mut best = None;
        let baseline = std::sync::OnceLock::new();
        let exterior = crate::region_context::untangle::LayoutBoundary {
            source: &current,
            rim: &rim,
            replaced: &chosen,
            baseline: &baseline,
        };
        let flow = if !empty {
            crate::material_source::outside_rings(
                &current,
                &rim,
                &rings.iter().map(Vec::as_slice).collect::<Vec<_>>(),
                &faces,
                &budget,
            )?
        } else {
            Default::default()
        };
        let flow = crate::flow::OutsideContext::new(flow);
        let scoring = source.as_deref();
        let request = crate::fill_score::Request {
            faces: counted.then_some(target),
            ..crate::fill_score::Request::coarseness(
                density.spacing,
                scoring.map_or(0., |source| source.unit),
            )
        }
        .within(density.interval, faces.len());
        let rate = |layout: &Expanded, budget: &Budget| {
            let mut rated = crate::disk_input::RowSource::rated_against(
                scoring, layout, &flow, request, budget,
            )?;
            // The guide finishing checks folds with decides here too. It is the one a scored
            // band was already measured against.
            if let Some(guide) = folds.filter(|_| scoring.is_none()) {
                let crate::adaptive::Input { points, faces, .. } = layout.input.as_ref();
                rated.rank.fit.folded = !guide.unfolded(usize::MAX, points, faces, budget)?;
            }
            Ok(rated)
        };
        // Accept First Found takes the first valid placement, as it does for disks.
        let place: Option<Rate<'_>> =
            (scoring.is_some() && !crate::budget::first_found()).then_some(&rate);
        let mut cost: Option<crate::fill_score::Rank> = None;
        let mut failures = Rejections::default();
        let mut tried_rows = BTreeSet::new();
        // Sector fills cut the band into disks. They serve any number of borders, so they are the
        // only fills of a band with more than two and the last resort of one with two.
        let (seated, surface_faces) = (band.seated.clone(), band.faces.clone());
        let (winding, rim_mirrors) = (band.winding.clone(), band.mirrors.clone());
        let sector_band = &band_sectors::SectorBand {
            ctx: &current,
            rings: &rings,
            faces: &faces,
            surface: &seated,
            surface_faces: &surface_faces,
            winding: &winding,
            mirrors: &rim_mirrors,
            collars: if rings.len() > 2 {
                requested_rows.unwrap_or(1) - 1
            } else {
                0
            },
        };
        let extra = match scan {
            Scan::Step(Direction::Looser) => rows.saturating_sub(2),
            Scan::Step(Direction::Denser) => (131072 / rim.len()).saturating_sub(rows + 1),
            Scan::Exact => 0,
        };
        let mut longest = 0.0_f64;
        let mut levels = vec![rows, rows.saturating_sub(1), rows + 1];
        if counted && scan == Scan::Exact {
            levels = vec![
                rows,
                (3 * rows).div_ceil(2),
                (rows / 2).max(1),
                2 * rows,
                rows + 1,
                rows.saturating_sub(1),
                1,
            ];
            let mut seen = BTreeSet::new();
            levels.retain(|r| seen.insert(*r));
        }
        // For two fixed rims, a failed strip at the nominal count is evidence
        // to check nearby strip counts.
        let mut strips = count_target && rings.len() == 2 && requested_rows.is_none() && !empty;
        if strips {
            // A source that crosses its retained exterior can require a non-strip layout.
            let contacts =
                crate::region_context::untangle::source_contacts(&current, &chosen, &budget)?;
            strips = contacts.is_empty();
            let _ = baseline.set(contacts);
        }
        // A band that swells between its borders can need more rows than they suggest to
        // meet the Surface Fit Target.
        let finer = if fit && scan == Scan::Exact && requested_rows.is_none() && !empty {
            let maximum = 131072 / rim.len();
            [(3 * rows).div_ceil(2), 2 * rows, 3 * rows, 4 * rows]
                .into_iter()
                .filter(|&row| row <= maximum)
                .collect()
        } else {
            Vec::new()
        };
        let mut finer_trials = 0..0;
        let add_finer = |levels: &mut Vec<usize>| {
            let start = levels.len();
            for &row in &finer {
                if !levels.contains(&row) {
                    levels.push(row);
                }
            }
            start..levels.len()
        };
        let mut nominal_trials = 0;
        let mut wider_trials = usize::MAX;
        if strips {
            let maximum = 131072 / rim.len();
            let mut seen = BTreeSet::new();
            if scan == Scan::Exact {
                levels.retain(|&row| (1..=maximum).contains(&row) && seen.insert(row));
                finer_trials = add_finer(&mut levels);
                seen.extend(&levels);
                nominal_trials = levels.len();
            } else {
                levels.clear();
            }
            if scan != Scan::Step(Direction::Denser) {
                levels.extend((1..=rows).rev().filter(|&row| seen.insert(row)));
            }
            if scan == Scan::Step(Direction::Denser) || scan == Scan::Exact && widen {
                if scan == Scan::Exact {
                    wider_trials = levels.len();
                }
                levels.extend((rows..=maximum).filter(|&row| seen.insert(row)));
            }
        }
        if !strips {
            finer_trials = add_finer(&mut levels);
        }
        let alternate = alternate_rows && rings.len() == 2 && requested_rows.is_some();
        if alternate {
            let maximum = 131072 / rim.len();
            levels = std::iter::once(rows)
                .chain((1..=maximum).flat_map(|distance| {
                    [rows.checked_sub(distance), rows.checked_add(distance)]
                        .into_iter()
                        .flatten()
                        .filter(move |&row| (1..=maximum).contains(&row))
                }))
                .collect();
        }
        let planned = levels.len();
        let trace = crate::budget::tracing();
        if trace {
            eprintln!(
                "band plan rims={:?} nominal_rows={rows} levels={levels:?} strips={strips} target={target:.1}",
                rings.iter().map(Vec::len).collect::<Vec<_>>()
            );
        }
        let mut neighbor_fitted = false;
        // The sector search beside the strip ran to its end and found nothing.
        let mut sectors_exhausted = false;
        let mut sector_search =
            sectors.filter(|_| strips && band.mirrors.is_empty() && sector_rims(&rings));
        let listed = levels
            .into_iter()
            .chain((0..if strips { 0 } else { extra }).map(|i| {
                if scan == Scan::Step(Direction::Looser) {
                    rows - 2 - i
                } else {
                    rows + 2 + i
                }
            }))
            .take(if rings.len() > 2 {
                0
            } else if requested_rows.is_some() && !alternate {
                1
            } else {
                usize::MAX
            })
            .enumerate();
        'trials: for (trial, h) in listed {
            // A folding best keeps the planned levels going to the deadline: finishing would refuse it.
            let settled = best.is_some() && cost.is_some_and(|cost| !cost.fit.folded);
            let fits = cost.is_some_and(|cost| cost.clean());
            if trial >= planned.min(wider_trials) && best.is_some() {
                break;
            }
            if strips
                && settled
                && (crate::budget::first_found()
                    || (fits || trial >= finer_trials.end)
                        && neighbor_fitted
                        && crate::budget::refinement_finished(1.))
            {
                limited |= !crate::budget::first_found();
                break;
            }
            if settled && budget.remaining().is_some_and(|left| left < 2. * longest) {
                limited = true;
                break;
            }
            if finer_trials.contains(&trial) && (best.is_none() || fits) {
                continue;
            }
            if h == 0 || h * rim.len() > 131072 {
                continue;
            }
            if !tried_rows.insert(h) {
                continue;
            }
            band.rows = h;
            let rejected = failures.counts.clone();
            let refused = |failures: &Rejections, timed_out: bool| {
                budget.journal.refusal(
                    "refused band rows",
                    [
                        crate::candidate_audit::Part::new("rows", h as f64),
                        crate::candidate_audit::Part::new("timed_out", f64::from(timed_out)),
                    ],
                    failures.since(&rejected),
                );
            };
            let started = std::time::Instant::now();
            let attempt = if best.is_some() {
                Budget::start(budget.remaining().map(|left| (left - longest / 2.).max(0.)))
            } else {
                budget.clone()
            };
            let outcomes = if let Some(materials) = sector_search.take() {
                let seam = band.seam.clone();
                let band = &mut band;
                let (first, second, tree, failures) =
                    (&first, &second, tree.as_ref(), &mut failures);
                // Strips require a count target on a non-empty source, which builds both.
                let (source, outside) = (tree.expect("sector search has a source index"), &flow);
                let strip: crate::budget::Job<'_, Raced> = Box::new(move |stop| {
                    let fit = band
                        .plan(
                            first.clone(),
                            second.clone(),
                            tree,
                            place,
                            folds,
                            exterior,
                            stop,
                            failures,
                        )
                        .map_err(Fault::from);
                    Raced {
                        fit,
                        stopped: false,
                    }
                });
                let sectors: crate::budget::Job<'_, Raced> = Box::new(move |stop| {
                    match band_sectors::contender(
                        sector_band,
                        density,
                        target,
                        request,
                        scan,
                        &seam,
                        source,
                        scoring,
                        exterior,
                        outside,
                        materials,
                        stop,
                    ) {
                        Ok(band_sectors::Contender { fit, stopped }) => Raced {
                            fit: Ok(fit),
                            stopped,
                        },
                        Err(error) => Raced {
                            fit: Err(error),
                            stopped: false,
                        },
                    }
                });
                // Either fit gives the other the refinement window; both completed fits
                // are scored below and the lower cost wins, the strip on a tie.
                let mut results = crate::budget::together_in_window(
                    &attempt,
                    vec![strip, sectors],
                    |raced| raced.fit.as_ref().is_ok_and(Option::is_some),
                    |budget| {
                        // An exhaustive search leaves time to score and finish what it found.
                        crate::budget::alternative_window().or_else(|| {
                            budget
                                .remaining()
                                .map(|left| left * crate::budget::SEARCH_SHARE)
                        })
                    },
                )
                .into_iter();
                let strip = results.next().unwrap().fit;
                let Raced {
                    fit: sectors,
                    stopped,
                } = results.next().unwrap();
                limited |= stopped && !crate::budget::first_found();
                sectors_exhausted = !stopped && matches!(sectors, Ok(None));
                if trace {
                    let count = |fit: &Result<Option<Banded>, Fault>| match fit {
                        Ok(Some(band)) => band.layout.input.faces.len().to_string(),
                        Ok(None) => "none".into(),
                        Err(error) => format!("refused({error})"),
                    };
                    eprintln!(
                        "band race rows={h} strip={} sectors={}",
                        count(&strip),
                        count(&sectors)
                    );
                }
                // Only an ordinary refusal or a timeout can leave the other fit in play.
                for result in [&strip, &sectors] {
                    if let Err(error) = result
                        && error.is_timeout()
                    {
                        limited |= !crate::budget::first_found();
                    }
                }
                let (strip, sectors) = match (strip, sectors) {
                    (Err(error), _) | (_, Err(error))
                        if !error.is_timeout() && !error.is_refusal() =>
                    {
                        return Err(error);
                    }
                    pair => pair,
                };
                let outcome = |result, from_sectors| Outcome {
                    result,
                    from_sectors,
                };
                match (strip, sectors) {
                    (Ok(Some(strip)), Ok(Some(sectors))) => {
                        vec![
                            outcome(Ok(Some(strip)), false),
                            outcome(Ok(Some(sectors)), true),
                        ]
                    }
                    // A sector failure beside a fitted strip only removes a contender.
                    (Ok(Some(strip)), _) => vec![outcome(Ok(Some(strip)), false)],
                    (_, Ok(Some(sectors))) => vec![outcome(Ok(Some(sectors)), true)],
                    (strip, Err(error)) if !error.is_timeout() => {
                        vec![outcome(strip.and(Err(error)), false)]
                    }
                    (strip, _) => vec![outcome(strip, false)],
                }
            } else {
                let (band, failures, tree) = (&mut band, &mut failures, tree.as_ref());
                let plan = band.plan(
                    first.clone(),
                    second.clone(),
                    tree,
                    place,
                    folds,
                    exterior,
                    &attempt,
                    failures,
                );
                vec![Outcome {
                    result: plan.map_err(Fault::from),
                    from_sectors: false,
                }]
            };
            for Outcome {
                result,
                from_sectors,
            } in outcomes
            {
                match result {
                    Ok(Some(made)) => {
                        let count = made.layout.input.faces.len() as f64;
                        if crate::density_inset::density_distance(
                            count / reference,
                            density.factor,
                            scan,
                        )
                        .is_none()
                        {
                            failures.record(
                                "The fitted density was outside the requested direction.",
                                0,
                            );
                            continue;
                        }
                        // Sector fills come from another generator; strips are repaired as placed.
                        let Banded { layout, rated } = if from_sectors {
                            match band.finish_sectors(
                                made,
                                folds,
                                exterior,
                                &rate,
                                &mut limited,
                                &budget,
                            ) {
                                Err(Error::Solve { message, reasons }) => {
                                    failures.record(message, reasons);
                                    continue;
                                }
                                finished => finished?,
                            }
                        } else {
                            made
                        };
                        let origin = if from_sectors {
                            "band sectors"
                        } else {
                            "band strip"
                        };
                        let layout = layout.with_origin(origin);
                        neighbor_fitted |= from_sectors || trial >= nominal_trials;
                        if alternate {
                            fitted_rows = Some(h);
                            best = Some(layout);
                            break 'trials;
                        }
                        let rated = rated.map_or_else(|| rate(&layout, &budget), Ok);
                        let scored = rated.map(|rated| Scored {
                            cost: rated.rank,
                            rated: layout.clone().assessed(&budget, origin, rated.score(), &[]),
                        });
                        let summary = scored.as_ref().map(|v| v.cost);
                        if trace {
                            eprintln!(
                                "band trial rows={h} sectors={from_sectors} count={count} target={target:.1} seconds={:.3} score={summary:?} best={cost:?}",
                                started.elapsed().as_secs_f64()
                            );
                        }
                        match scored {
                            Ok(Scored { cost: score, rated })
                                if cost.is_none_or(|cost| score < cost) =>
                            {
                                cost = Some(score);
                                best = Some(rated);
                            }
                            Ok(_) => (),
                            // A layout cut short by the deadline still stands in for none.
                            Err(Error::Timeout) => {
                                limited = true;
                                if best.is_none() {
                                    best = Some(layout);
                                }
                                break 'trials;
                            }
                            Err(error) => return Err(error.into()),
                        }
                    }
                    Ok(None) => {
                        refused(&failures, false);
                        if trace {
                            eprintln!(
                                "band trial rows={h} sectors={from_sectors} failed; so far: {}",
                                failures.details().unwrap_or_default().replace('\n', " | ")
                            );
                        }
                    }
                    Err(error) if alternate && error.is_solve() => {
                        failures.fault(&error);
                    }
                    Err(mut e) if e.is_timeout() => {
                        refused(&failures, true);
                        if best.is_some() {
                            limited = true;
                            break 'trials;
                        }
                        let mut details = band_attempts(&rings, &tried_rows);
                        if let Some(rejected) = failures.details() {
                            details.push('\n');
                            details.push_str(&rejected);
                        }
                        e.details().diagnostic = Some(details);
                        return Err(e);
                    }
                    Err(e) => return Err(e),
                }
            }
            longest = longest.max(started.elapsed().as_secs_f64());
        }
        if best.is_none()
            && (rings.len() > 2 || requested_rows.is_none())
            && let Some((materials, source)) = sectors.zip(tree.as_ref())
        {
            let searched = if sectors_exhausted {
                Ok(band_sectors::Contender {
                    fit: None,
                    stopped: false,
                })
            } else {
                band_sectors::contender(
                    sector_band,
                    density,
                    target,
                    request,
                    scan,
                    &band.seam.clone(),
                    source,
                    scoring,
                    exterior,
                    &flow,
                    materials,
                    &budget,
                )
            };
            let found = searched.and_then(|band_sectors::Contender { fit, stopped }| {
                limited |= stopped && !crate::budget::first_found();
                let Some(made) = fit else {
                    if stopped {
                        return Err(Error::Timeout.into());
                    }
                    return Err(Fault::solve(if plane_edge {
                        "A border edge crosses the mirror plane. A region with several borders needs a vertex there. Split that edge or turn off the mirror."
                    } else {
                        "No way of cutting the region into simple pieces gave a fill that joins its borders."
                    }));
                };
                Ok(band.finish_sectors(made, folds, exterior, &rate, &mut limited, &budget)?)
            });
            match found {
                Ok(Banded { layout, rated }) => {
                    let layout = layout.with_origin("band sectors");
                    match rated.map_or_else(|| rate(&layout, &budget), Ok) {
                        Ok(rated) => {
                            cost = Some(rated.rank);
                            best =
                                Some(layout.assessed(&budget, "band sectors", rated.score(), &[]));
                        }
                        Err(Error::Timeout) => {
                            limited = true;
                            best = Some(layout);
                        }
                        Err(error) => return Err(error.into()),
                    }
                }
                Err(error) if error.is_solve() => failures.fault(&error),
                Err(mut error) => {
                    if error.is_timeout() {
                        let mut details = band_attempts(&rings, &tried_rows);
                        if let Some(rejected) = failures.details() {
                            details.push('\n');
                            details.push_str(&rejected);
                        }
                        error.details().diagnostic = Some(details);
                    }
                    return Err(error);
                }
            }
        }
        level_cost = cost.map(|cost| cost.level());
        best.ok_or_else(|| {
            let message = format!(
                "Topopatch found no fill that joins all {}",
                band_attempts(&rings, &tried_rows)
            );
            let mut error = Fault::solve(message).tagged(failures.reasons);
            if let Some(details) = failures.details() {
                error.details().diagnostic = Some(details);
            }
            error
        })?
    };
    let boundary: BTreeSet<_> = rim.iter().copied().collect();
    let vertices = facts.vertices.difference(&boundary).copied().collect();
    let edges = facts.edges.difference(&barriers).copied().collect();
    let counts = barriers
        .iter()
        .map(|&e| (e, current.linked(e).len() + usize::from(empty)))
        .collect();
    Ok(BandPlan {
        layout,
        record: crate::circle_copies::SourceRecord {
            ring: rim,
            faces,
            edges,
            vertices,
            counts,
        },
        limited,
        fitted_rows,
        cost: level_cost,
    })
}

/// The source footprint a fill of the band between `rings` replaces: its rim, sorted
/// faces, interior edges and vertices, and each rim edge with its face count.
pub fn source_record(
    ctx: &RegionContext,
    rings: &[Vec<usize>],
    faces: &[usize],
    budget: &Budget,
) -> Result<crate::circle_copies::SourceRecord, crate::region_context::Problem> {
    let chosen: BTreeSet<_> = faces.iter().copied().collect();
    let facts = ctx.facts(&chosen, budget)?;
    let mut barriers = BTreeSet::new();
    for ring in rings {
        for (&a, &b) in ring.iter().zip(ring.iter().cycle().skip(1)) {
            barriers.insert(
                ctx.mesh
                    .vertex_edge_rows(a)
                    .iter()
                    .map(|&e| e as usize)
                    .find(|&e| ctx.ends(e).contains(&b))
                    .ok_or(Error::Invalid("Missing band rim edge"))?,
            );
        }
    }
    let rim: Vec<_> = rings.iter().flatten().copied().collect();
    let boundary: BTreeSet<_> = rim.iter().copied().collect();
    let vertices = facts.vertices.difference(&boundary).copied().collect();
    let edges = facts.edges.difference(&barriers).copied().collect();
    let counts = barriers.iter().map(|&e| (e, ctx.linked(e).len())).collect();
    Ok(crate::circle_copies::SourceRecord {
        ring: rim,
        faces: chosen.into_iter().collect(),
        edges,
        vertices,
        counts,
    })
}
