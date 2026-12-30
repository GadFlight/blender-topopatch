// SPDX-License-Identifier: CC0-1.0
//! Concentric rows sampled on 3D spokes with midpoints fitted to the selected surface.
use super::{
    Budget, CoreTrial, DiskInput, Error, Expanded, Inset, InsetKey, Point, RowSource,
    SlottedLayout, cap, check_cells, coarsen_generated_material, dot, fit_rows, layout_gap, length,
    mix, perimeter, retained, sub, verified,
};
use crate::candidate_audit::Part;
use crate::fill_options::Loops;
use rayon::prelude::*;
use std::sync::Arc;

/// A surface path from a rim vertex to the pole, with the cumulative length at each point.
struct Spoke {
    path: Vec<Point>,
    lengths: Vec<f64>,
}

/// Grid corners for an even rim: the first corner, the stations from one corner to the
/// next, each half-rim position's summed turn with its opposite vertex, and the grids the
/// rim can carry.
#[derive(Clone)]
pub struct RimCorners {
    pub start: usize,
    pub width: usize,
    pub bends: Vec<f32>,
    pub grids: RimGrids,
}

/// The rectangular grids an even rim can carry, by corner station and width. On a mirrored rim
/// a grid must be its own mirror image, with the mirror plane through the middle of two
/// opposite sides: any other puts the plane across faces. So the mirror leaves one width to
/// each corner station.
#[derive(Clone, Copy)]
pub struct RimGrids {
    half: usize,
    /// The sum of two mirrored stations, modulo half the rim.
    mirror: Option<usize>,
}

impl RimGrids {
    /// Each mask is a protected reflection, with one bit for each axis it flips.
    fn of(points: &[Point], masks: &[u8]) -> Self {
        let half = points.len() / 2;
        let mut sums = masks
            .iter()
            .filter_map(|&mask| reversal(points, mask))
            .map(|sum| sum % half.max(1));
        // Four rim vertices, two on the plane, leave no grid. Checks refuse those later.
        let mirror = sums
            .next()
            .filter(|&first| sums.all(|sum| sum == first))
            .filter(|&sum| half > 2 || sum % 2 == 1);
        Self { half, mirror }
    }

    /// The widths a grid cornered at `corner` can have.
    pub fn widths(self, corner: usize) -> std::ops::Range<usize> {
        match self.mirror {
            None => 1..self.half,
            Some(sum) => {
                let width = (sum + 2 * (self.half - corner % self.half)) % self.half;
                width.max(1)..width + 1
            }
        }
    }

    pub fn mirrored(self) -> bool {
        self.mirror.is_some()
    }
}

/// The sum of every station and its mirror image when the reflection maps the rim onto itself
/// and reverses its direction, as a mirror plane through the rim does.
fn reversal(points: &[Point], mask: u8) -> Option<usize> {
    let n = points.len();
    let reflected = |p: Point| -> Point {
        std::array::from_fn(|k| if mask & (1 << k) != 0 { -p[k] } else { p[k] })
    };
    (0..n).find(|&sum| {
        (0..n).all(|i| {
            length(reflected(points[i]), points[(sum + n - i) % n])
                <= crate::reflection::MIRROR_DISTANCE
        })
    })
}

/// A measured trial and its rank.
struct Measured<T> {
    rank: crate::fill_score::Rank,
    layout: T,
}

/// The mirror masks an inset must keep and the axes whose seam it must respect.
#[derive(Clone, Copy)]
pub struct Symmetry<'a> {
    pub masks: &'a [u8],
    pub axes: &'a [usize],
}

fn path_point(path: &[Point], lengths: &[f64], t: f64) -> Point {
    let i = lengths.partition_point(|&d| d < t).clamp(1, path.len() - 1);
    mix(
        path[i - 1],
        path[i],
        (t - lengths[i - 1]) / (lengths[i] - lengths[i - 1]).max(1e-30),
    )
}

/// How many rings of square cells fit between the rim and each share of the spokes.
struct SquareRings {
    /// The sampled share where the measurement stops.
    end: f64,
    /// The rings that fit from the rim to each evenly spaced sample up to `end`.
    counts: Vec<f64>,
    /// The width of a ring's cells at each sample, as a share of the spokes.
    widths: Vec<f64>,
}

/// A cell width between two samples and how fast it changes there.
struct Width {
    value: f64,
    slope: f64,
}

impl SquareRings {
    const SAMPLES: usize = 64;

    /// A ring cell is as deep as it is wide when its step equals its width. One step serves
    /// every spoke, so the cells are square in the geometric mean over the ring.
    fn measure(spokes: &[Spoke], end: f64, budget: &Budget) -> Result<Self, Error> {
        let mut counts = Vec::with_capacity(Self::SAMPLES + 1);
        let mut widths = Vec::with_capacity(Self::SAMPLES + 1);
        let mut before = 0.;
        for k in 0..=Self::SAMPLES {
            budget.check()?;
            let share = end * k as f64 / Self::SAMPLES as f64;
            let at = |spoke: &Spoke| {
                let last = *spoke.lengths.last().unwrap();
                path_point(&spoke.path, &spoke.lengths, share * last)
            };
            let ring: Vec<_> = spokes.iter().map(at).collect();
            let mut logs = 0.;
            for (i, spoke) in spokes.iter().enumerate() {
                let j = (i + 1) % spokes.len();
                let depth = spoke.lengths.last().unwrap() + spokes[j].lengths.last().unwrap();
                let width = length(ring[i], ring[j]).max(depth * 1e-6);
                logs += (0.5 * depth / width.max(1e-30)).max(1e-30).ln();
            }
            let rate = (logs / spokes.len() as f64).exp();
            counts.push(match counts.last() {
                None => 0.,
                Some(&total) => total + 0.5 * (before + rate) * end / Self::SAMPLES as f64,
            });
            before = rate;
            widths.push(rate.recip());
        }
        Ok(Self {
            end,
            counts,
            widths,
        })
    }

    fn total(&self) -> f64 {
        *self.counts.last().unwrap()
    }

    /// The share that `rings` rings reach.
    fn share(&self, rings: f64) -> f64 {
        let k = self
            .counts
            .partition_point(|&c| c < rings)
            .clamp(1, Self::SAMPLES);
        let (a, b) = (self.counts[k - 1], self.counts[k]);
        let part = ((rings - a) / (b - a).max(1e-30)).clamp(0., 1.);
        self.end * ((k - 1) as f64 + part) / Self::SAMPLES as f64
    }

    fn width(&self, share: f64) -> Width {
        let scale = Self::SAMPLES as f64 / self.end;
        let k = ((share * scale) as usize).min(Self::SAMPLES - 1);
        let (a, b) = (self.widths[k], self.widths[k + 1]);
        Width {
            value: a + (share * scale - k as f64) * (b - a),
            slope: (b - a) * scale,
        }
    }

    /// The shares of `count` rings too few to be square all the way to the pole. Every ring,
    /// and the fan inside them as the last one, is as nearly as deep as it is wide as the
    /// least sum of squared differences allows. That sum is also each cell's stretch weighted
    /// by its area, so square outer rings cannot leave all the stretch to a large fan. The
    /// last ring stays outside `end`. Measured to the pole.
    fn spread(&self, count: usize, end: f64, budget: &Budget) -> Result<Vec<f64>, Error> {
        let even = |last: f64, rings: usize| -> Vec<f64> {
            (0..=rings)
                .map(|i| last * i as f64 / rings as f64)
                .collect()
        };
        let mut rings = self.balanced(even(1., count + 1), budget)?;
        if rings[count] > end {
            rings = self.balanced(even(end, count), budget)?;
            rings.push(1.);
        }
        Ok(rings)
    }

    /// Move the shares between the first and last to the least squared difference between
    /// each ring's depth and its width, by damped Gauss-Newton steps.
    fn balanced(&self, mut rings: Vec<f64>, budget: &Budget) -> Result<Vec<f64>, Error> {
        const ROUNDS: usize = 32;
        const HALVINGS: usize = 20;
        let free = rings.len() - 2;
        let cost = |rings: &[f64]| -> f64 {
            rings
                .windows(2)
                .map(|w| (w[1] - w[0] - self.width(0.5 * (w[0] + w[1])).value).powi(2))
                .sum()
        };
        let mut current = cost(&rings);
        for _ in 0..ROUNDS {
            budget.check()?;
            // The normal equations are tridiagonal: a ring meets only its two neighbors.
            let mut diagonal = vec![1e-12; free + 2];
            let mut beside = vec![0.; free + 2];
            let mut moves = vec![0.; free + 2];
            for i in 1..rings.len() {
                let width = self.width(0.5 * (rings[i - 1] + rings[i]));
                let miss = rings[i] - rings[i - 1] - width.value;
                let (inner, outer) = (1. - 0.5 * width.slope, -1. - 0.5 * width.slope);
                diagonal[i] += inner * inner;
                diagonal[i - 1] += outer * outer;
                beside[i] = inner * outer;
                moves[i] -= inner * miss;
                moves[i - 1] -= outer * miss;
            }
            for i in 2..=free {
                let factor = beside[i] / diagonal[i - 1];
                diagonal[i] -= factor * beside[i];
                moves[i] -= factor * moves[i - 1];
            }
            moves[0] = 0.;
            moves[free + 1] = 0.;
            for i in (1..=free).rev() {
                let next = if i < free {
                    beside[i + 1] * moves[i + 1]
                } else {
                    0.
                };
                moves[i] = (moves[i] - next) / diagonal[i];
            }
            let mut scale = 1.;
            let mut better = None;
            for _ in 0..HALVINGS {
                let trial: Vec<_> = rings
                    .iter()
                    .zip(&moves)
                    .map(|(r, m)| r + scale * m)
                    .collect();
                let cost = cost(&trial);
                if cost < current && trial.windows(2).all(|w| w[0] < w[1]) {
                    better = Some((trial, cost));
                    break;
                }
                scale *= 0.5;
            }
            let Some((trial, cost)) = better else { break };
            let settled = current - cost <= current * 1e-9;
            (rings, current) = (trial, cost);
            if settled {
                break;
            }
        }
        Ok(rings)
    }
}

/// The share of every spoke's length at which each ring crosses it, from the rim to the pole.
/// The spokes share one value per ring, because a ring whose points moved separately would
/// zigzag between its neighbors. Cells are square where `count` rings reach `end`, and evenly
/// flatter where more are asked for. Where fewer are asked for than automatic Loops would fit
/// before `fan`, the rings and the fan share the depth left over (`SquareRings::spread`); a
/// grid, without `fan`, takes it up in its core. With `follow`, each ring then moves toward bends to reduce the
/// largest sampled chord error on either side of it over all spokes, by at most a quarter
/// of the distance to its neighbor so that its cells stay close to square.
fn ring_shares(
    spokes: &[Spoke],
    count: usize,
    end: f64,
    fan: Option<f64>,
    follow: bool,
    budget: &Budget,
) -> Result<Vec<f64>, Error> {
    const STEPS: i32 = 8;
    const TRAVEL: i32 = 2;
    let squares = SquareRings::measure(spokes, end, budget)?;
    let few = match fan {
        Some(reach) if reach > 0. => {
            let fitting = SquareRings::measure(spokes, reach, budget)?.total();
            (count as f64) < fitting.round_ties_even()
        }
        _ => false,
    };
    let mut rings = if few {
        SquareRings::measure(spokes, 1., budget)?.spread(count, end, budget)?
    } else {
        let step = (squares.total() / count.max(1) as f64).min(1.);
        let mut rings: Vec<_> = (0..=count)
            .map(|i| squares.share(step * i as f64))
            .collect();
        rings.push(1.);
        rings
    };
    if !follow {
        return Ok(rings);
    }
    let even = rings.clone();
    let gap = |from: f64, to: f64| {
        spokes
            .iter()
            .map(|Spoke { path, lengths }| {
                let last = *lengths.last().unwrap();
                let (a, b) = (from * last, to * last);
                let pa = path_point(path, lengths, a);
                let chord = sub(path_point(path, lengths, b), pa);
                let squared = dot(chord, chord);
                let first = lengths.partition_point(|&t| t < a);
                let end = lengths.partition_point(|&t| t < b);
                path[first..end]
                    .iter()
                    .map(|&p| {
                        let u = if squared > 0. {
                            (dot(sub(p, pa), chord) / squared).clamp(0., 1.)
                        } else {
                            0.
                        };
                        let delta = sub(p, std::array::from_fn(|k| pa[k] + chord[k] * u));
                        f64::from(dot(delta, delta))
                    })
                    .fold(0., f64::max)
            })
            .fold(0., f64::max)
    };
    let longest = spokes
        .iter()
        .map(|spoke| *spoke.lengths.last().unwrap())
        .fold(0., f64::max);
    for reverse in [false, true] {
        for step in 1..=count {
            budget.check()?;
            let i = if reverse { count + 1 - step } else { step };
            let (a, t, b) = (rings[i - 1], rings[i], rings[i + 1]);
            let spacing = even[i] - even[i - 1];
            let mut best = gap(a, t).max(gap(t, b));
            for offset in -TRAVEL..=TRAVEL {
                let q = even[i] + spacing * f64::from(offset) / f64::from(STEPS);
                if q <= a || q >= b {
                    continue;
                }
                let error = gap(a, q).max(gap(q, b));
                if error + longest * longest * 1e-12 < best {
                    rings[i] = q;
                    best = error;
                }
            }
        }
    }
    Ok(rings)
}
fn section_spokes(
    spokes: &[Spoke],
    axis: Point,
    pole: Point,
    source: &RowSource,
    budget: &Budget,
) -> Result<Option<Vec<Spoke>>, Error> {
    let mut result = Vec::with_capacity(spokes.len());
    let mut stack = Vec::new();
    for Spoke { path: old, .. } in spokes {
        let mut path = vec![old[0]];
        for k in 1..32 {
            let sample = mix(old[0], pole, k as f64 / 32.);
            let mut best = None;
            for direction in [axis, axis.map(|v| -v)] {
                if let Some(hit) =
                    source
                        .guide
                        .ray_point(sample, direction, f32::MAX, budget, &mut stack)?
                    && best.is_none_or(|p| length(hit, sample) < length(p, sample))
                {
                    best = Some(hit);
                }
            }
            let Some(hit) = best else { return Ok(None) };
            path.push(hit);
        }
        path.push(pole);
        let mut lengths = vec![0.];
        for w in path.windows(2) {
            lengths.push(lengths.last().unwrap() + length(w[0], w[1]));
        }
        result.push(Spoke { path, lengths });
    }
    Ok(Some(result))
}

/// Intersect the rim's wall generators with the plane at the pole. Sampling the
/// wall tangent planes leaves the new rings independent of source edge spacing.
fn cap_ring(
    border: &[Point],
    pole: Point,
    source: &RowSource,
    budget: &Budget,
) -> Result<Option<Vec<Point>>, Error> {
    use crate::vector::{cross, mathutils_normalized};
    let normal = |p| -> Result<Point, Error> { source.guide.nearest_normal(p, budget) };
    let cap = normal(pole)?;
    let mut walls = Vec::with_capacity(border.len());
    for (i, &p) in border.iter().enumerate() {
        walls.push(normal(mix(p, border[(i + 1) % border.len()], 0.5))?);
    }
    let axis = walls
        .iter()
        .map(|&w| cross(walls[0], w))
        .max_by(|a, b| dot(*a, *a).total_cmp(&dot(*b, *b)))
        .unwrap();
    let axis = mathutils_normalized(axis);
    let slope = dot(axis, cap);
    if slope.abs() < 0.01 || walls.iter().any(|&w| dot(axis, w).abs() > 0.001) {
        return Ok(None);
    }
    let epsilon = source.area.sqrt() * 1e-5;
    let mut ring = Vec::with_capacity(border.len());
    for &p in border {
        let t = dot(sub(pole, p), cap) / slope;
        let q = std::array::from_fn(|k| p[k] + t * axis[k]);
        if f64::from(t.abs()) <= epsilon || source.guide.gap(q, budget)? > epsilon {
            return Ok(None);
        }
        ring.push(q);
    }
    Ok(Some(ring))
}

/// The grid corners at the rim's sharpest turns, among the grids its mirrors allow.
pub fn corners(points: &[Point], masks: &[u8]) -> RimCorners {
    let n = points.len();
    let turn = |i: usize| {
        let a = crate::vector::mathutils_normalized(sub(points[i], points[(i + n - 1) % n]));
        let b = crate::vector::mathutils_normalized(sub(points[(i + 1) % n], points[i]));
        1. - dot(a, b)
    };
    let half = n / 2;
    let bends: Vec<_> = (0..half).map(|i| turn(i) + turn(i + half)).collect();
    let mut start = 0;
    for i in 1..half {
        if bends[i] > bends[start] + 1e-5 {
            start = i;
        }
    }
    let mut width = n / 4;
    for i in 1..half {
        if bends[(start + i) % half] > bends[(start + width) % half] + 1e-5 {
            width = i;
        }
    }
    let grids = RimGrids::of(points, masks);
    if !grids.widths(start).contains(&width) {
        // The sharpest corners make no mirrored grid. Both corners of a side turn alike in
        // one that is, and among equal turns the squarest grid wins.
        let (mut sharpest, mut squarest) = (f32::NEG_INFINITY, 0);
        for c in 0..half {
            for w in grids.widths(c) {
                let turn = bends[c] + bends[(c + w) % half];
                let uneven = w.abs_diff(n / 4);
                if turn > sharpest + 1e-5 || (turn >= sharpest - 1e-5 && uneven < squarest) {
                    (sharpest, squarest) = (turn, uneven);
                    (start, width) = (c, w);
                }
            }
        }
    }
    RimCorners {
        start,
        width,
        bends,
        grids,
    }
}

/// The grid corners whose cells are squarest, among the grids the rim's mirrors allow. Corners
/// belong at the rim's own corners: a grid pays for each of its four that turns less than a
/// right angle, so on a rim without corners the shape of the cells decides alone. The spokes
/// measure the distance across the surface, through the pole.
fn square_corners(points: &[Point], masks: &[u8], spokes: &[Spoke]) -> RimCorners {
    /// What a grid corner on a straight run of the rim costs, in log aspect ratio.
    const STRAIGHT_CORNER: f64 = 0.5;
    let rim = corners(points, masks);
    let (n, half) = (points.len(), rim.grids.half);
    let missing: Vec<_> = rim
        .bends
        .iter()
        .map(|&bend| 2. - f64::from(bend.min(2.)))
        .collect();
    // From each vertex and edge middle to the opposite one, in rim order.
    let reach = |i: usize| *spokes[i % n].lengths.last().unwrap();
    let across: Vec<_> = (0..n)
        .map(|k| {
            let (i, j) = (k / 2, k.div_ceil(2));
            0.5 * (reach(i) + reach(j) + reach(i + half) + reach(j + half))
        })
        .collect();
    let (mut start, mut width, mut least) = (rim.start, rim.width, f64::INFINITY);
    for c in 0..half {
        for w in rim.grids.widths(c).filter(|&w| w < half) {
            let h = half - w;
            let x = across[(2 * (c + w) + h) % n] / w as f64;
            let y = across[(2 * c + w) % n] / h as f64;
            let cost = (x.max(1e-30) / y.max(1e-30)).ln().abs()
                + STRAIGHT_CORNER * (missing[c] + missing[(c + w) % half]);
            if cost < least - 1e-5 {
                (start, width, least) = (c, w, cost);
            }
        }
    }
    RimCorners {
        start,
        width,
        ..rim
    }
}
/// Border points made exact mirror images of their partners across each axis.
///
/// Spokes project points from inside a curved surface to their nearest surface point,
/// which is ill-conditioned: the last-bit differences between mirrored rim vertices
/// would otherwise send mirrored spokes to different facets.
fn mirrored_border(points: &[Point], axes: &[usize], budget: &Budget) -> Result<Vec<Point>, Error> {
    let mut result = points.to_vec();
    if axes.is_empty() {
        return Ok(result);
    }
    let masks: Vec<_> = axes.iter().map(|&axis| 1u8 << axis).collect();
    let rim: Vec<_> = points.iter().map(|p| p.map(f64::from)).collect();
    let Some(maps) = crate::reflection::maps(
        &rim,
        &[(0..points.len()).collect()],
        &masks,
        crate::reflection::MIRROR_DISTANCE,
        budget.remaining(),
    )?
    else {
        return Ok(result);
    };
    for (&axis, map) in axes.iter().zip(maps) {
        for (i, j) in map.into_iter().enumerate() {
            if j < i {
                continue;
            }
            let mut partner = result[j];
            partner[axis] = -partner[axis];
            let mut middle = mix(result[i], partner, 0.5);
            if j == i {
                middle[axis] = 0.;
            }
            result[i] = middle;
            middle[axis] = -middle[axis];
            result[j] = middle;
        }
    }
    Ok(result)
}

#[allow(clippy::too_many_arguments)]
pub fn build(
    disk: &DiskInput,
    grid: bool,
    loops: Loops,
    masks: &[u8],
    axes: &[usize],
    sweep: bool,
    budget: &Budget,
) -> Result<Inset, Error> {
    let key = crate::layout_checks::InsetRequest {
        ring: disk.ring.clone(),
        grid,
        loops,
        masks: masks.to_vec(),
        axes: axes.to_vec(),
        sweep,
        first_found: crate::budget::first_found(),
        prefer_closer: budget.prefer_closer_rows,
        scoring: crate::layout_checks::Scoring::of(budget),
        replaced: disk.source.contact_replacements.clone(),
    };
    let source = RowSource::shared(disk, budget)?;
    source.checks.inset(key, budget, || {
        fit_counted(
            disk,
            grid,
            loops,
            Symmetry { masks, axes },
            budget,
            None,
            None,
            true,
            sweep,
            false,
        )
    })
}

/// The grid inset of the rim with one vertex left out, for an odd rim's single triangle.
/// The returned boundary has one vertex fewer than the disk's rim.
pub fn build_without(
    disk: &DiskInput,
    loops: Loops,
    symmetry: Symmetry<'_>,
    budget: &Budget,
    skip: usize,
    target: Option<f64>,
) -> Result<Inset, Error> {
    fit_counted(
        disk,
        true,
        loops,
        symmetry,
        budget,
        target,
        Some(skip),
        true,
        false,
        false,
    )
}

#[allow(clippy::too_many_arguments)]
pub fn fit(
    disk: &DiskInput,
    grid: bool,
    loops: Loops,
    symmetry: Symmetry<'_>,
    budget: &Budget,
    target: Option<f64>,
    center_pole: bool,
) -> Result<Expanded, Error> {
    fit_counted(
        disk,
        grid,
        loops,
        symmetry,
        budget,
        target,
        None,
        center_pole,
        false,
        false,
    )
    .map(|fitted| fitted.layout)
}

pub fn recover(
    disk: &DiskInput,
    symmetry: Symmetry<'_>,
    budget: &Budget,
) -> Result<Expanded, Error> {
    let Inset { layout, .. } = fit_counted(
        disk,
        true,
        Loops::Count(0),
        symmetry,
        budget,
        None,
        None,
        false,
        true,
        true,
    )?;
    // Removing spans can leave three collinear corners in an otherwise
    // triangulable quad. Apply the sector fill's corner condition limit.
    let points: Vec<_> = layout
        .input
        .points
        .iter()
        .map(|p| p.map(f64::from))
        .collect();
    let worst =
        crate::explore::polygon_shape_checked(&points, &layout.input.faces, &|| budget.check())?
            .worst;
    if worst > 125. {
        return Err(Error::Solve {
            message: crate::face_checks::FITTED_FACE_FAILURE,
            reasons: 0,
        });
    }
    Ok(layout)
}

/// The fitted layout with the ring count it uses, which automatic Loops chooses.
#[allow(clippy::too_many_arguments)]
fn fit_counted(
    disk: &DiskInput,
    grid: bool,
    loops: Loops,
    symmetry: Symmetry<'_>,
    budget: &Budget,
    target: Option<f64>,
    skip: Option<usize>,
    center_pole: bool,
    sweep: bool,
    reduce: bool,
) -> Result<Inset, Error> {
    use crate::vector::{cross, mathutils_length};
    let Symmetry { masks, axes } = symmetry;
    // Only a target makes the core search below exhaustive, and so worth remembering.
    // Without a preference for closer rows no refusal reads the surface tolerance. With
    // one, `verified` adds a rejection for one tolerance, so such a refusal holds only for
    // that tolerance, but every refusal made without the preference still holds.
    let key_for = |tolerance: Option<u64>| {
        loops
            .count()
            .filter(|_| grid && target.is_some() && skip.is_none() && !reduce)
            .map(|layers| InsetKey {
                rim: disk.ring.clone(),
                faces: disk.faces.iter().copied().collect(),
                masks: masks.to_vec(),
                axes: axes.to_vec(),
                loops: layers,
                closer_tolerance: tolerance,
                center_pole,
            })
    };
    let key = key_for(
        budget
            .prefer_closer_rows
            .then(|| budget.surface_tolerance.to_bits()),
    );
    let unpreferred = key_for(None).filter(|_| budget.prefer_closer_rows);
    let refusals = &disk
        .source
        .row_cache
        .of::<crate::disk_input::RowCache>()
        .inset_refusals;
    if let Some(&(_, reason)) = refusals
        .lock()
        .unwrap()
        .iter()
        .find(|(k, _)| key.as_ref() == Some(k) || unpreferred.as_ref() == Some(k))
    {
        return Err(reason);
    }
    let trials = key
        .as_ref()
        .map(|key| {
            retained(
                &disk
                    .source
                    .row_cache
                    .of::<crate::disk_input::RowCache>()
                    .inset_trials,
                key.clone(),
                || Ok(Arc::default()),
            )
        })
        .transpose()?;
    let unpreferred_trials = unpreferred.and_then(|key| {
        let store = disk
            .source
            .row_cache
            .of::<crate::disk_input::RowCache>()
            .inset_trials
            .lock()
            .unwrap();
        store
            .iter()
            .find(|(k, _)| *k == key)
            .map(|(_, trials)| trials.clone())
    });
    let source = RowSource::shared(disk, budget)?;
    let size = source.area;
    if size <= 0. {
        return Err(Error::Solve {
            message: "Inset needs source faces with positive area.",
            reasons: 0,
        });
    }
    let border: Vec<_> = disk
        .ring
        .iter()
        .enumerate()
        .filter(|&(i, _)| Some(i) != skip)
        .map(|(_, &v)| disk.source.point(v))
        .collect();
    let n = border.len();
    if grid && (n < 4 || !n.is_multiple_of(2)) {
        return Err(Error::Solve {
            message: "Inset Grid needs an even border.",
            reasons: 0,
        });
    }
    let mut center = [0.; 3];
    for &[a, b, c] in &source.triangles {
        let weight = mathutils_length(cross(sub(b, a), sub(c, a))) / (6. * size);
        for k in 0..3 {
            center[k] += weight * (f64::from(a[k]) + f64::from(b[k]) + f64::from(c[k]));
        }
    }
    let project = |p: [f32; 3]| -> Result<[f32; 3], Error> {
        let mut sample = p;
        for &mask in masks {
            if [1, 2, 4].contains(&mask) {
                let axis = mask.trailing_zeros() as usize;
                sample[axis] = p[axis].abs();
            }
        }
        let mut hit = source.guide.nearest(sample, budget)?.point;
        for &mask in masks {
            if [1, 2, 4].contains(&mask) {
                let axis = mask.trailing_zeros() as usize;
                hit[axis] = if p[axis].abs() < 1e-6 {
                    0.
                } else {
                    hit[axis].copysign(p[axis])
                };
            }
        }
        Ok(hit)
    };
    // The common pole is fixed by every self-reflection, even if the mirrored
    // source quads use different triangulation diagonals and shift the weighted center.
    let flipped = masks.iter().fold(0, |axes, mask| axes | mask);
    let fixed = |axis| center_pole && flipped & (1_u8 << axis) != 0;
    let sample = std::array::from_fn(|k| if fixed(k) { 0. } else { center[k] as f32 });
    let origin = border[0];
    let axis = crate::vector::mathutils_normalized(
        (0..n)
            .map(|i| cross(sub(border[i], origin), sub(border[(i + 1) % n], origin)))
            .fold([0.; 3], crate::vector::add),
    );
    let mut pole = project(sample)?;
    for (axis, point) in pole.iter_mut().enumerate() {
        if fixed(axis) {
            *point = 0.;
        }
    }
    let mut spokes = Vec::with_capacity(n);
    let mut total = 0.;
    if grid || loops != Loops::Count(0) {
        let mirror_axes: Vec<_> = masks
            .iter()
            .filter(|mask| [1, 2, 4].contains(*mask))
            .map(|mask| mask.trailing_zeros() as usize)
            .collect();
        for p in mirrored_border(&border, &mirror_axes, budget)? {
            let mut path = vec![p, pole];
            for _ in 0..4 {
                let mut next = Vec::with_capacity(path.len() * 2 - 1);
                for w in path.windows(2) {
                    next.push(w[0]);
                    next.push(project(mix(w[0], w[1], 0.5))?);
                }
                next.push(pole);
                path = next;
            }
            let mut lengths = vec![0.];
            for w in path.windows(2) {
                lengths.push(lengths.last().unwrap() + length(w[0], w[1]));
            }
            total += lengths.last().unwrap();
            spokes.push(Spoke { path, lengths });
        }
    }
    let minimum_core = if grid { n / 2 - 1 } else { n };
    let bottom = if loops != Loops::Count(0) && target.is_none() {
        cap_ring(&border, pole, &source, budget)?
    } else {
        None
    };
    // Rings around a grid reach half way to the pole. A fan's rings go on until its
    // triangles are no taller than two rim edges.
    let reach = if grid {
        0.5
    } else {
        1. - 2. * perimeter(&border) / total.max(1e-30)
    };
    let layers = match loops.count() {
        Some(count) => count,
        None => {
            let fitting = if let Some(ring) = &bottom {
                // The rings divide the wall above a flat bottom.
                let height: f64 = border.iter().zip(ring).map(|(&a, &b)| length(a, b)).sum();
                (height / perimeter(&border).max(1e-30)).max(1.)
            } else if reach > 0. {
                SquareRings::measure(&spokes, reach, budget)?.total()
            } else {
                0.
            };
            // A fan taller than a rim edge and a half gets a ring even where none fits.
            let fitting = if grid || total < 1.5 * perimeter(&border) {
                fitting
            } else {
                fitting.max(1.)
            };
            let most = 65536usize.saturating_sub(minimum_core) / n;
            (fitting.round_ties_even() as usize).min(most)
        }
    };
    let curved = layers > 0
        && target.is_none()
        && source
            .triangles
            .iter()
            .flatten()
            .any(|&p| f64::from(dot(sub(p, origin), axis).abs()) > size.sqrt() * 1e-5);
    let sections = std::cell::OnceCell::new();
    let attempt = |layers: usize,
                   cap_border: Option<&[Point]>,
                   paths: &[Spoke],
                   follow: bool|
     -> Result<Expanded, Error> {
        if layers.saturating_mul(n).saturating_add(minimum_core) > 65536 {
            return Err(Error::Solve {
                message: "Requested inset rings exceed the 65536-cell construction budget.",
                reasons: 0,
            });
        }
        let shares = if layers > 0 && cap_border.is_none() {
            let end = if grid {
                reach
            } else {
                reach.max(layers as f64 / (layers + 1) as f64)
            };
            ring_shares(paths, layers, end, (!grid).then_some(reach), follow, budget)?
        } else {
            Vec::new()
        };
        let mut points = border.clone();
        let mut faces = Vec::new();
        let mut outer: Vec<_> = (0..n).collect();
        for layer in 0..layers {
            let step = layer + 1;
            let inner: Vec<_> = (points.len()..points.len() + n).collect();
            for (i, Spoke { path, lengths }) in paths.iter().enumerate() {
                if let Some(ring) = cap_border {
                    points.push(mix(border[i], ring[i], step as f64 / layers as f64));
                    continue;
                }
                let t = shares[step] * lengths.last().unwrap();
                points.push(project(path_point(path, lengths, t))?);
            }
            for i in 0..n {
                let j = (i + 1) % n;
                faces.push(vec![outer[i], outer[j], inner[j], inner[i]]);
            }
            outer = inner;
        }
        if grid {
            // Changing the core cannot repair any cell in these shared outer rings.
            check_cells(
                &points,
                &mut faces,
                "An inset face folds or collapses between consecutive rings.",
            )?;
            // Opposite corners must have the same number of stations between them.
            // Choose the two opposing pairs with the largest turns on the physical rim.
            let RimCorners {
                start,
                width,
                bends,
                grids,
            } = square_corners(&border, masks, &spokes);
            let half = n / 2;
            let fits = |width: usize| width * (half - width) <= 65536 - faces.len();
            let complete = |corner: usize,
                            width: usize,
                            along_rows: Option<bool>|
             -> Result<Expanded, Error> {
                budget.check()?;
                if !fits(width) {
                    return Err(Error::Solve {
                        message: "Inset grid exceeds the 65536-cell construction budget.",
                        reasons: 0,
                    });
                }
                let mut row = outer.clone();
                row.rotate_left(corner);
                let mut pts = points.clone();
                let mut polygons = faces.clone();
                // Construct and project in face order; later points use only
                // the fixed contour, so a failed face ends both kinds of work.
                let start = points.len();
                let mut placed = vec![false; (width - 1) * (half - width - 1)];
                cap(
                    &row,
                    width,
                    &mut pts,
                    &mut polygons,
                    along_rows,
                    &mut |pts, face| {
                        budget.check()?;
                        for &v in face.iter() {
                            if v >= start && !placed[v - start] {
                                pts[v] = project(pts[v])?;
                                placed[v - start] = true;
                            }
                        }
                        check_cells(
                            pts,
                            std::slice::from_mut(face),
                            crate::face_checks::FITTED_FACE_FAILURE,
                        )
                    },
                )?;
                let SlottedLayout { layout, .. } = fit_rows(
                    n,
                    pts,
                    polygons,
                    Vec::new(),
                    masks,
                    axes,
                    &[],
                    size,
                    &source,
                    budget,
                )?;
                let bad = source.reversals(n, &layout.input.points, &layout.input.faces, budget)?;
                if bad.is_empty() {
                    return Ok(layout);
                }
                if bad.iter().all(|&v| v >= n) {
                    let mut placed = layout.input.points.clone();
                    source.redistribute(&mut placed, &layout.input.faces, &bad, &[], budget)?;
                    match verified(
                        n,
                        placed,
                        layout.input.faces.clone(),
                        Vec::new(),
                        masks,
                        axes,
                        &[],
                        size,
                        &source,
                        budget,
                    ) {
                        Ok(adjusted) => return Ok(adjusted.layout),
                        Err(Error::Solve { .. }) => (),
                        Err(other) => return Err(other),
                    }
                }
                // A folded seed cannot be offered. Flexible grids can still lose
                // the offending span during reduction, which verifies the result.
                if reduce
                    && let Some(SlottedLayout {
                        layout: reduced, ..
                    }) = coarsen_generated_material(
                        disk,
                        &layout,
                        &[],
                        (n / 2 - 1) as f64,
                        masks,
                        axes,
                        budget,
                    )?
                {
                    return Ok(reduced);
                }
                Err(Error::Solve {
                    message: crate::face_checks::FITTED_FACE_FAILURE,
                    reasons: 0,
                })
            };
            let fit = |c, w, direction| {
                budget.check()?;
                let proposal = CoreTrial {
                    corner: c,
                    width: w,
                    along_rows: direction,
                };
                if let Some(error) = [&trials, &unpreferred_trials]
                    .into_iter()
                    .flatten()
                    .find_map(|trials| trials.lock().unwrap().get(&proposal).copied())
                {
                    return Err(error);
                }
                let result = complete(c, w, direction);
                if let Err(error @ Error::Solve { .. }) = result
                    && let Some(trials) = &trials
                {
                    let mut trials = trials.lock().unwrap();
                    if trials.len() < 16_384 {
                        trials.insert(proposal, error);
                    }
                }
                result
            };
            let original = match fit(start, width, None) {
                // A poor Coons placement can bunch the first row. Compare both
                // physical rail directions on the same grid before adding poles.
                Ok(mut best) if target.is_some() || sweep => {
                    let shape = |layout: &Expanded| {
                        crate::explore::polygon_shape_checked(
                            &layout
                                .input
                                .points
                                .iter()
                                .map(|p| p.map(f64::from))
                                .collect::<Vec<_>>(),
                            &layout.input.faces,
                            &|| budget.check(),
                        )
                    };
                    if let Ok(crate::explore::Shape { mut worst, .. }) = shape(&best)
                        && worst > 125.
                    {
                        for direction in [true, false] {
                            if let Ok(other) = fit(start, width, Some(direction))
                                && let Ok(crate::explore::Shape {
                                    worst: condition, ..
                                }) = shape(&other)
                                && condition <= worst
                                && let (Ok(gap), Ok(old)) = (
                                    layout_gap(&other, &source, budget),
                                    layout_gap(&best, &source, budget),
                                )
                                && gap < old
                            {
                                best = other;
                                worst = condition;
                            }
                        }
                    }
                    return Ok(best);
                }
                Err(reason @ Error::Solve { .. }) => reason,
                result => return result,
            };
            if grids.mirrored() {
                // The same grid can also be centred a quarter turn around the rim.
                for corner in (0..half).filter(|&c| c != start && grids.widths(c).contains(&width))
                {
                    match fit(corner, width, None) {
                        Err(Error::Solve { .. }) => {}
                        result => return result,
                    }
                }
            }
            if target.is_some() || sweep {
                let mut widths: Vec<_> = (1..=half / 2).filter(|&w| fits(w)).collect();
                let target = target.unwrap_or((width * (half - width) + faces.len()) as f64);
                let distance = |w: usize| ((w * (half - w) + faces.len()) as f64 - target).abs();
                widths.sort_by(|&a, &b| distance(a).total_cmp(&distance(b)));
                let parallel = half >= 16;
                let try_width = |&w: &usize| {
                    let mut corners: Vec<_> = (0..half)
                        .filter(|&c| grids.widths(c).contains(&w))
                        .collect();
                    corners.sort_by(|&a, &b| {
                        (bends[b] + bends[(b + w) % half])
                            .total_cmp(&(bends[a] + bends[(a + w) % half]))
                    });
                    let try_corner = |&c| {
                        [None, Some(true), Some(false)]
                            .into_iter()
                            .find_map(|direction| {
                                if direction.is_none() && c == start && w == width {
                                    return None;
                                }
                                match fit(c, w, direction) {
                                    Err(Error::Solve { .. }) => None,
                                    result => Some(result),
                                }
                            })
                    };
                    if parallel {
                        corners.par_iter().find_map_first(try_corner)
                    } else {
                        corners.iter().find_map(try_corner)
                    }
                };
                // Workers can search a later width while earlier corners are fitting.
                // A result only wins once all higher-ranked proposals have refused.
                let result = if parallel {
                    widths.par_iter().find_map_first(try_width)
                } else {
                    widths.iter().find_map(try_width)
                };
                if let Some(result) = result {
                    return result;
                }
                if let Some(key) = &key {
                    let mut refusals = refusals.lock().unwrap();
                    if refusals.len() == 64 {
                        refusals.remove(0);
                    }
                    refusals.push((key.clone(), original));
                }
            }
            return Err(original);
        } else {
            let end = points.len();
            points.push(pole);
            for i in 0..n {
                faces.push(vec![outer[i], outer[(i + 1) % n], end]);
            }
        }
        verified(
            n,
            points,
            faces,
            Vec::new(),
            masks,
            axes,
            &[],
            size,
            &source,
            budget,
        )
        .map(|r| r.layout)
    };
    // An inset with nothing to compare it with is still recorded, so that the audit names the
    // generator of every fill.
    let recorded = |layout: crate::work_queue::Expanded, count: usize| {
        let score = crate::candidate_audit::Score::new(
            budget,
            None,
            vec![Part::new("rings", count as f64)],
            crate::candidate_audit::Key::new([Part::new("gap_ratio", 0.), Part::new("total", 0.)]),
        );
        layout.assessed(budget, "inset rows", score, &[])
    };
    let fit = |count| {
        if count > 0
            && let Some(ring) = bottom.as_deref()
        {
            match attempt(count, Some(ring), &spokes, false) {
                Err(Error::Solve { .. }) => (),
                result => return result.map(|layout| recorded(layout, count)),
            }
        }
        if count > 0 && curved {
            let sections =
                sections.get_or_init(|| section_spokes(&spokes, axis, pole, &source, budget));
            let sections = sections.as_ref().map_err(|e| *e)?;
            let paths = [(spokes.as_slice(), false)]
                .into_iter()
                .chain(sections.as_deref().into_iter().map(|p| (p, true)))
                .chain([(spokes.as_slice(), true)]);
            let outside = crate::row_source::outside_context(disk, budget)?;
            let first = crate::budget::first_found();
            return closest_measured(
                paths.map(|(path, follow)| attempt(count, None, path, follow)),
                |layout| {
                    let gap = layout_gap(layout, &source, budget)?;
                    let limit =
                        budget.surface_tolerance * (size / layout.input.faces.len() as f64).sqrt();
                    if first
                        && gap <= limit
                        && crate::fill_score::open_corners(
                            &layout.input.points,
                            &layout.input.faces,
                        )
                    {
                        let score = crate::candidate_audit::Score::new(
                            budget,
                            None,
                            vec![Part::new("raw_gap", gap), Part::new("limit", limit)],
                            crate::candidate_audit::Key::new([
                                Part::new("gap_ratio", 0.),
                                Part::new("total", 0.),
                            ]),
                        );
                        *layout = layout.clone().assessed(budget, "first inset", score, &[]);
                        return Ok(None);
                    }
                    let rated = source.rated(layout, &[], &outside, Default::default(), budget)?;
                    *layout = layout
                        .clone()
                        .assessed(budget, "inset spokes", rated.score(), &[]);
                    Ok(Some(rated.rank))
                },
            );
        }
        attempt(count, None, &spokes, false).map(|layout| recorded(layout, count))
    };
    // A refused ring count produces no candidate; record why it gave way to a smaller one.
    let refused = |rings: usize, reason: &Error| {
        budget.journal.refusal(
            "refused inset rings",
            [
                Part::new("rings", rings as f64),
                Part::new("border", n as f64),
            ],
            vec![crate::candidate_audit::Refusal {
                reason: reason.to_string(),
                trials: 1,
            }],
        );
    };
    let reason = match fit(layers) {
        Err(reason @ Error::Solve { .. }) if loops == Loops::Automatic => reason,
        result => {
            return result.map(|layout| Inset {
                layout,
                loops: layers,
            });
        }
    };
    // The ring count was the planner's own estimate. A refusal of that layout leaves
    // every smaller count open, down to the grid or fan with no rings.
    refused(layers, &reason);
    for fewer in (0..layers).rev() {
        match fit(fewer) {
            Err(reason @ Error::Solve { .. }) => refused(fewer, &reason),
            result => {
                return result.map(|layout| Inset {
                    layout,
                    loops: fewer,
                });
            }
        }
    }
    Err(reason)
}

/// Measurement is part of admitting a spoke layout. Only a measured result
/// can survive expiry while the next alternative is being evaluated. A trial `measure`
/// leaves unranked is good enough to end the search.
pub fn closest_measured<T>(
    trials: impl Iterator<Item = Result<T, Error>>,
    measure: impl Fn(&mut T) -> Result<Option<crate::fill_score::Rank>, Error>,
) -> Result<T, Error> {
    let mut best: Option<Measured<T>> = None;
    let mut refusal = Error::Timeout;
    for trial in trials {
        match trial.and_then(|mut layout| {
            let rank = measure(&mut layout)?;
            Ok((layout, rank))
        }) {
            Ok((layout, None)) => return Ok(layout),
            Ok((layout, Some(rank))) => {
                let measured = Measured { rank, layout };
                if best.as_ref().is_none_or(|b| measured.rank < b.rank) {
                    best = Some(measured);
                }
            }
            Err(e @ Error::Solve { .. }) => refusal = e,
            Err(Error::Timeout) => {
                refusal = Error::Timeout;
                break;
            }
            Err(e) => return Err(e),
        }
    }
    best.map(|b| b.layout).ok_or(refusal)
}
