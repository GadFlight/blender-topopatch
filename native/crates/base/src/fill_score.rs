// SPDX-License-Identifier: CC0-1.0
//! Shared physical fill ranking. Keep the terms and scales in sync with fill_score.py.
use crate::candidate_audit::Part;
use crate::vector::{cross, dot, sub};
use crate::{Point64, errors::Error};

pub const DENSITY_BAND: f64 = 1.08;
/// How far off the requested face count First Found may publish without looking further.
pub const NEAR_COUNT: f64 = 1.3;

macro_rules! weights {
    ($($(#[$doc:meta])* $name:ident = $value:literal,)*) => {
        /// What each fault of a fill costs, except its distance from the surface
        /// (`Budget::surface_weight`). The sidebar lists them under these names
        /// (`candidate_audit.Weights` in Python).
        #[derive(Clone, Copy, Debug, PartialEq)]
        pub struct Weights {
            $($(#[$doc])* pub $name: f64,)*
        }
        impl Weights {
            pub const DEFAULT: Self = Self { $($name: $value,)* };
            pub fn set(&mut self, name: &str, value: f64) -> Result<(), Error> {
                if !value.is_finite() || value < 0. {
                    return Err(Error::Invalid("Invalid score weight"));
                }
                match name {
                    $(stringify!($name) => self.$name = value,)*
                    _ => return Err(Error::Invalid("Unknown score weight")),
                }
                Ok(())
            }
            /// The bits of every weight, to compare settings by.
            pub fn bits(&self) -> Vec<u64> {
                vec![$(self.$name.to_bits(),)*]
            }
            pub fn named(&self) -> std::collections::BTreeMap<&'static str, f64> {
                [$((stringify!($name), self.$name),)*].into()
            }
        }
    };
}

weights! {
    /// Rows that bend, wind or stop, over all the rows that enter the patch.
    bends = 1.,
    /// Each row that enters and never leaves.
    stopped = 0.04,
    /// The square root of their number, so the first few cost the most.
    stopped_first = 0.06,
    /// The share of rows that stop.
    stopped_share = 0.1,
    /// One pass of a flow that winds around the mesh (`Routing::helical`). Each pass is traced
    /// from both of its ends.
    winding = 4.,
    poles = 0.22,
    /// Rows that bend or stop where they cross a border between materials.
    crossings = 1.,
    /// How far corners are from square (`SHEAR`).
    shear = 1.,
    /// How much longer than wide faces are (`STRETCH`).
    stretch = 1.,
    /// The square root of every defect's charge beyond `DART`.
    bad_faces = 1.,
    /// The median face's shape.
    typical_face = 2.,
    /// The shape of the best of the worst tenth of the faces.
    worst_tenth = 0.5,
    /// The mean shape of the worst twentieth of the faces.
    worst_twentieth = 0.35,
    /// The mean shape. A seam can improve a few cells without crossing any percentile.
    average_face = 0.1,
    /// A jump in size between neighboring faces, per unit of root-mean-square log area.
    size_jumps = 0.5,
    /// The square root of the number of triangles.
    triangles = 2.,
    /// Missing a requested face count, per further factor of `DENSITY_BAND`. A fill with fewer
    /// faces than its rim's own rows needs poles to join them, and has to be worth those.
    density = 4.,
    /// Uneven face sizes in a Density request.
    uneven = 1.,
    /// Cells shallower than a Coarseness request asks for, per further factor of `DENSITY_BAND`.
    shallow = 2.,
    /// Each border face added or kept through an allowance.
    allowances = 1.,
}

/// The running operation's weights. Blender runs one operation at a time, and every thread it
/// starts scores with the same ones.
static WEIGHTS: std::sync::RwLock<Weights> = std::sync::RwLock::new(Weights::DEFAULT);

pub fn weights() -> Weights {
    *WEIGHTS
        .read()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
}

/// Weigh every later score with `weights`, returning the previous ones.
pub fn set_weights(weights: Weights) -> Weights {
    let mut current = WEIGHTS
        .write()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    std::mem::replace(&mut current, weights)
}

/// What a quad corner `d` radians from square costs: `SHEAR * (exp(d / SHEAR_STEP) - 1)`. That is
/// 0.01 at 10°, 0.15 at 30°, 0.7 at 45°, 3 at 60°, 13 at 75° and 57 where the corner closes.
const SHEAR: f64 = 0.00833;
const SHEAR_STEP: f64 = 0.17785;
/// A face that costs more than this is a defect of its own, however large the fill is.
const DART: f64 = 1.;
/// What a face `a` times as long as wide costs: `STRETCH * (exp((a - 1) / STRETCH_STEP) - 1)`.
/// That is 0.2 at 2:1, 0.5 at 3:1, 1.2 at 4:1, 2.5 at 5:1 and 20 at 8:1.
const STRETCH: f64 = 0.1725;
const STRETCH_STEP: f64 = 1.4702;
/// The most one face's stretch can cost, which keeps totals finite.
const LONGEST: f64 = 1e4;

/// The scoring constants a candidate was rated with (`candidate_audit.Parameters` in Python).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Parameters {
    pub target: f64,
    pub weight: f64,
    pub density: Option<f64>,
    pub band: f64,
    pub density_scale: f64,
    pub triangle_scale: f64,
    pub stopped_fraction: f64,
    pub stopped: f64,
    pub stopped_root: f64,
    pub pole: f64,
    pub helix: f64,
    pub bends: f64,
    pub uneven: f64,
}

/// What the user asked for, as far as it decides between finished fills. Every candidate of
/// one search is scored against the same request.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Request {
    /// The face count a Density request asks for. Only Density has one.
    pub faces: Option<f64>,
    /// How long a Coarseness request wants the cells, in scene units.
    pub depth: Option<f64>,
    /// The face counts a Denser or Looser step is searching, lowest and highest. A fill outside
    /// them is no step, so it ranks after every one inside whatever it costs.
    pub range: Option<[f64; 2]>,
}

/// Everything about a finished fill that its cost reads. There is no default: whoever scores
/// a fill states each measurement.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Measures {
    pub fit: Fit,
    pub faces: usize,
    /// Edge flow, poles, triangles and the shapes and size jumps of the faces (`cost`,
    /// `Cells` and `triangle_cost`).
    pub quality: f64,
    /// How far face sizes stray from their mean (`Cells::spread`).
    pub spread: f64,
    /// What missing the requested cell depth costs (`Request::shallow`).
    pub shallow: f64,
    /// How far rows bend or stop where they cross a material border.
    pub seam: f64,
    /// Border faces added or kept through an allowance.
    pub allowances: usize,
    /// The gap in border edge lengths. An unmeasured gap costs nothing, because `fit` already
    /// ranks the fill after every measured one that meets the target.
    pub gap: Option<f64>,
}

/// How a fill meets the Surface Fit Target: its relative miss (infinite when unmeasured)
/// and whether it folds where its source is smooth (`fill_score.Fit` in Python). Finishing
/// refuses a fold its repair cannot clear and publishes a miss, so a fill that does not fold
/// ranks first, then the smaller miss.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Fit {
    pub excess: f64,
    pub folded: bool,
}

/// `Fit`'s sort key. Field order is the sort order.
#[derive(PartialEq, PartialOrd)]
struct FitOrder {
    folded: bool,
    excess: f64,
}

/// The order Automatic coarseness chooses its levels in: the surface fit, then the layout
/// cost. The derived ordering follows the field order.
#[derive(Clone, Copy, Debug, PartialEq, PartialOrd)]
pub struct LevelCost {
    pub fit: Fit,
    pub cost: f64,
}

/// Admission comes first. Within the density interval only physical quality counts.
#[derive(Clone, Copy, Debug)]
pub struct Rank {
    pub measures: Measures,
    pub request: Request,
    pub weight: f64,
    pub tolerance: f64,
    pub fit: Fit,
    pub cost: f64,
    /// How far the face count misses the requested one.
    pub density: f64,
    /// How many faces the count is outside `Request::range`.
    pub outside_interval: f64,
}

/// `Rank`'s sort key. Field order is the sort order.
#[derive(PartialEq, PartialOrd)]
struct RankOrder {
    fit: Fit,
    outside_interval: f64,
    cost: f64,
    density: f64,
}

#[derive(Default, Clone, Copy, Debug, PartialEq)]
pub struct Cells {
    pub cost: f64,
    pub triangles: usize,
    pub faces: usize,
    /// The area-weighted mean log ratio between a face's area and the mean face area.
    pub spread: f64,
}

/// One face's condition: its worst corner, and what its defects cost beside every other
/// face's: closed or reflex corners, and whatever exceeds `DART`.
#[derive(Clone, Copy, Debug)]
pub struct CellCost {
    pub worst: f64,
    pub exceptional: f64,
    pub area: f64,
}

pub fn parameters(limit: f64, weight: f64, target: Option<f64>) -> Parameters {
    let weights = weights();
    Parameters {
        target: limit,
        weight,
        density: target,
        band: DENSITY_BAND,
        density_scale: weights.density,
        triangle_scale: weights.triangles,
        stopped_fraction: weights.stopped_share,
        stopped: weights.stopped,
        stopped_root: weights.stopped_first,
        pole: weights.poles,
        helix: weights.winding,
        bends: weights.bends,
        uneven: weights.uneven,
    }
}

pub fn density_cost(miss: f64) -> f64 {
    weights().density * miss / DENSITY_BAND.ln()
}

impl Request {
    pub fn density(faces: Option<f64>) -> Self {
        Self {
            faces,
            ..Default::default()
        }
    }
    /// A Coarseness request for cells `spacing` border edges of length `unit` long.
    pub fn coarseness(spacing: usize, unit: f64) -> Self {
        Self {
            depth: (spacing > 1).then_some(spacing as f64 * unit),
            ..Default::default()
        }
    }
    /// This request within `interval`, as shares of the `original` faces.
    pub fn within(self, interval: Option<[f64; 2]>, original: usize) -> Self {
        Self {
            range: interval.map(|bounds| bounds.map(|share| share * original as f64)),
            ..self
        }
    }
    /// What cells shorter than the requested depth cost: the cells beside a rim keep its
    /// edges, so a coarser cell is longer, not always larger. A longer cell costs nothing
    /// here; its shape already does. Each cell counts, never how many there are.
    pub fn shallow(&self, points: &[Point64], faces: &[Vec<usize>]) -> f64 {
        self.depth
            .map_or(0., |depth| shallow_cost(points, faces, depth))
    }
}

fn shallow_cost(points: &[Point64], faces: &[Vec<usize>], depth: f64) -> f64 {
    let side = |a: usize, b: usize| {
        let d = sub(points[a], points[b]);
        dot(d, d).sqrt()
    };
    let miss = |f: &Vec<usize>| {
        let sides: Vec<_> = (0..f.len())
            .map(|i| side(f[i], f[(i + 1) % f.len()]))
            .collect();
        let long = match sides[..] {
            [a, b, c, d] => 0.5 * (a + c).max(b + d),
            _ => sides.iter().copied().fold(0., f64::max),
        };
        (depth / long.max(1e-30)).ln().max(0.)
    };
    weights().shallow * faces.iter().map(miss).sum::<f64>()
        / faces.len().max(1) as f64
        / DENSITY_BAND.ln()
}

/// How far a log count error exceeds the free band around the target.
pub fn beyond_band(error: f64) -> f64 {
    (error - DENSITY_BAND.ln()).max(0.)
}

pub fn density_miss(median: f64, target: f64) -> f64 {
    beyond_band((median / target).ln().abs())
}

impl Fit {
    pub fn within(excess: f64) -> Self {
        Self {
            excess,
            folded: false,
        }
    }
    /// Within the target and unfolded.
    pub fn clean(self) -> bool {
        self.excess == 0. && !self.folded
    }
    fn order(self) -> FitOrder {
        FitOrder {
            folded: self.folded,
            excess: self.excess,
        }
    }
    /// The ranking parts in `order`'s order.
    pub fn parts(self) -> [Part; 2] {
        [
            Part::new("folded", f64::from(self.folded)),
            Part::new("excess", self.excess),
        ]
    }
}

impl PartialOrd for Fit {
    fn partial_cmp(&self, other: &Self) -> Option<std::cmp::Ordering> {
        self.order().partial_cmp(&other.order())
    }
}

impl PartialEq for Rank {
    fn eq(&self, other: &Self) -> bool {
        self.order() == other.order()
    }
}
impl PartialOrd for Rank {
    fn partial_cmp(&self, other: &Self) -> Option<std::cmp::Ordering> {
        self.order().partial_cmp(&other.order())
    }
}
impl Rank {
    /// The candidate's audit key, in `order`'s order.
    pub fn key(self) -> crate::candidate_audit::Key {
        crate::candidate_audit::Key::new(self.fit.parts().into_iter().chain([
            Part::new("outside_interval", self.outside_interval),
            Part::new("total", self.cost),
            Part::new("density_miss", self.density),
        ]))
    }
    /// A key with `admission` in place of the requested range: another limit on the count that
    /// a search must keep to, whatever a layout outside it would cost.
    pub fn material_key(self, admission: Part) -> [Part; 5] {
        let [folded, excess] = self.fit.parts();
        [
            folded,
            excess,
            admission,
            Part::new("total", self.cost),
            Part::new("density_miss", self.density),
        ]
    }
    fn order(self) -> RankOrder {
        RankOrder {
            fit: self.fit,
            outside_interval: self.outside_interval,
            cost: self.cost,
            density: self.density,
        }
    }
    /// The one cost of a finished fill: its measurements against the request.
    pub fn measured(request: Request, measures: Measures, budget: &crate::budget::Budget) -> Self {
        let mut rank = Self {
            measures,
            request,
            tolerance: budget.surface_tolerance,
            weight: budget.surface_weight,
            fit: measures.fit,
            density: request
                .faces
                .map_or(0., |n| density_miss(measures.faces as f64, n)),
            outside_interval: request.range.map_or(0., |[lo, hi]| {
                let made = measures.faces as f64;
                (lo - made).max(made - hi).max(0.)
            }),
            cost: 0.,
        };
        rank.cost = measures.quality
            + rank.surface_cost()
            + density_cost(rank.density)
            + rank.spread_cost()
            + measures.shallow
            + rank.crossing_cost()
            + rank.allowance_cost();
        rank
    }
    /// Within the surface target and the requested range, and unfolded.
    pub fn clean(&self) -> bool {
        self.fit.clean() && self.outside_interval == 0.
    }
    /// Whether the face count is close enough to the requested one, if any, to look no further.
    pub fn near_count(&self) -> bool {
        self.request.faces.is_none_or(|wanted| {
            (self.measures.faces as f64 / wanted).ln().abs() <= NEAR_COUNT.ln()
        })
    }
    /// What the measured gap costs.
    pub fn surface_cost(&self) -> f64 {
        self.weight * self.measures.gap.unwrap_or(0.)
    }
    /// What uneven face sizes cost a Density request, which asks for one size everywhere.
    pub fn spread_cost(&self) -> f64 {
        self.request
            .faces
            .map_or(0., |_| weights().uneven * self.measures.spread)
    }
    /// What rows bending or stopping at material borders cost.
    pub fn crossing_cost(&self) -> f64 {
        weights().crossings * self.measures.seam
    }
    /// What the border faces added or kept through an allowance cost.
    pub fn allowance_cost(&self) -> f64 {
        weights().allowances * self.measures.allowances as f64
    }
    /// The cost beside fills made for another Coarseness, which each tried a depth of their own.
    pub fn level(&self) -> LevelCost {
        LevelCost {
            fit: self.fit,
            cost: self.cost - self.measures.shallow,
        }
    }
}

/// The face counts worth trying beside the requested one, as multiples of it and nearest first,
/// when the best fill misses the request by `miss` and its face shapes cost `shape`. Rows fixed by
/// the border can make every fill at the requested count stretched. A count is listed while missing
/// the request by that much costs less than those shapes do.
pub fn nearby_counts(shape: f64, miss: f64) -> Vec<f64> {
    (1..=4)
        .map(|step| f64::from(step) * 0.5 * std::f64::consts::LN_2)
        .filter(|&error| density_cost(beyond_band(error)) - density_cost(miss) < shape)
        .flat_map(|error| [(-error).exp(), error.exp()])
        .collect()
}

/// Triangles that cost nothing inside `rim` border vertices. An Inset ends in a central fan,
/// which needs one triangle for each of them; only triangles beyond those cost anything.
pub fn free_triangles(budget: &crate::budget::Budget, rim: usize) -> usize {
    if budget.fan_requested { rim } else { 0 }
}

pub fn triangle_cost(triangles: usize, free: usize) -> f64 {
    weights().triangles * (triangles.saturating_sub(free) as f64).sqrt()
}

/// The least share of a fill's cost its gap to the source must make up for another search
/// to look for a closer fill. A flat fill's gap is only rounding.
pub const GAP_WORTH_CLOSING: f64 = 0.001;

/// How a fill's flows run.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Routing {
    /// Flows that enter the patch, counted at each border edge they enter by.
    pub considered: usize,
    /// Those that leave it again.
    pub exits: usize,
    /// Those that leave, run around the mesh and come back beside themselves in the same
    /// direction, so they wind like a screw thread instead of closing into a loop.
    pub helical: usize,
    /// Patch vertices that are not regular.
    pub poles: usize,
}

pub fn cost(path: f64, routing: Routing, shape: f64) -> f64 {
    let Routing {
        considered,
        exits,
        helical,
        poles,
    } = routing;
    let stops = (considered - exits) as f64;
    let weights = weights();
    weights.bends * path
        + weights.stopped_share * stops / considered.max(1) as f64
        + weights.stopped * stops
        + weights.stopped_first * stops.sqrt()
        + weights.poles * poles as f64
        + weights.winding * helical as f64
        + shape
}

/// What a quad corner `angle` radians from square costs.
fn shear(weights: &Weights, angle: f64) -> f64 {
    weights.shear * SHEAR * ((angle / SHEAR_STEP).exp() - 1.)
}

/// What a corner squeezed shut, or bent past straight, costs.
fn closed_corner(weights: &Weights) -> f64 {
    shear(weights, std::f64::consts::FRAC_PI_2)
}

/// What a face `aspect` times as long as wide costs.
fn stretch(weights: &Weights, aspect: f64) -> f64 {
    weights.stretch * (STRETCH * (((aspect - 1.) / STRETCH_STEP).exp() - 1.)).min(LONGEST)
}

/// How many times as long as wide a quad is, from its edge lengths in order. A tapering quad is as
/// wide as the geometric mean of its two ends, so it counts as long before its narrow end closes.
fn quad_aspect([a, b, c, d]: [f64; 4]) -> f64 {
    let long = |side: [f64; 2], end: [f64; 2]| {
        0.5 * (side[0] + side[1]) / (end[0] * end[1]).sqrt().max(1e-300)
    };
    long([a, c], [b, d]).max(long([b, d], [a, c])).max(1.)
}

/// The oriented turn distinguishes
/// a reflex corner from a convex one even when their absolute sines are identical.
pub fn cell(weights: &Weights, points: &[Point64], f: &[usize]) -> CellCost {
    let n = f.len();
    let normal = if n == 4 {
        cross(
            sub(points[f[2]], points[f[0]]),
            sub(points[f[3]], points[f[1]]),
        )
    } else {
        [0.; 3]
    };
    let norm = dot(normal, normal).sqrt();
    let side = |i: usize| {
        let edge = sub(points[f[(i + 1) % n]], points[f[i]]);
        dot(edge, edge).sqrt()
    };
    let quad = (n == 4).then(|| stretch(weights, quad_aspect(std::array::from_fn(side))));
    let (mut worst, mut exceptional) = (0_f64, 0_f64);
    for i in 0..n {
        let a = points[f[i]];
        let u = sub(points[f[(i + 1) % n]], a);
        let v = sub(points[f[(i + n - 1) % n]], a);
        let (uu, vv) = (dot(u, u), dot(v, v));
        if uu.min(vv) <= 0. {
            return CellCost {
                worst: closed_corner(weights),
                exceptional: (closed_corner(weights) - DART).max(0.) + 4.,
                area: area(points, f),
            };
        }
        let scale = (uu * vv).sqrt();
        let cosine = (dot(u, v) / scale).clamp(-1., 1.);
        let long = quad.unwrap_or_else(|| stretch(weights, (uu.max(vv) / uu.min(vv)).sqrt()));
        let mut skew = if n == 4 {
            shear(weights, cosine.abs().asin())
        } else {
            0.
        };
        if n == 4 {
            let turn = dot(cross(u, v), normal);
            if turn < -1e-6 * scale * norm || (turn <= 1e-6 * scale * norm && cosine < 0.) {
                let reflex = if turn < -1e-6 * scale * norm {
                    3. * (-cosine).acos()
                } else {
                    0.
                };
                skew = closed_corner(weights);
                exceptional += 2. + reflex;
            }
        }
        worst = worst.max(skew + long);
    }
    CellCost {
        worst,
        exceptional: exceptional + (worst - DART).max(0.),
        area: area(points, f),
    }
}

/// The sine of the smallest angle a quad corner may keep from flat or closed for its fill to be
/// taken without comparing it: 15 degrees.
const OPEN: f64 = 0.258819;

/// Whether every quad corner is well open: neither nearly flat, nearly closed nor reflex.
pub fn open_corners(points: &[crate::Point], faces: &[Vec<usize>]) -> bool {
    let at = |v: usize| points[v].map(f64::from);
    faces.iter().filter(|f| f.len() == 4).all(|f| {
        let normal = cross(sub(at(f[2]), at(f[0])), sub(at(f[3]), at(f[1])));
        let norm = dot(normal, normal).sqrt();
        (0..4).all(|i| {
            let u = sub(at(f[(i + 1) % 4]), at(f[i]));
            let v = sub(at(f[(i + 3) % 4]), at(f[i]));
            dot(cross(u, v), normal) > OPEN * norm * (dot(u, u) * dot(v, v)).sqrt()
        })
    })
}

pub fn area(points: &[Point64], f: &[usize]) -> f64 {
    let origin = points[f[0]];
    let mut total = [0.; 3];
    for pair in f[1..].windows(2) {
        let part = cross(sub(points[pair[0]], origin), sub(points[pair[1]], origin));
        for (sum, value) in total.iter_mut().zip(part) {
            *sum += value;
        }
    }
    0.5 * dot(total, total).sqrt()
}

/// The pairs of faces that share an edge.
pub fn neighbors(faces: &[Vec<usize>]) -> Vec<[usize; 2]> {
    let mut seen = std::collections::HashMap::new();
    let mut pairs = Vec::new();
    for (row, f) in faces.iter().enumerate() {
        for (i, &a) in f.iter().enumerate() {
            let b = f[(i + 1) % f.len()];
            if let Some(old) = seen.insert((a.min(b), a.max(b)), row) {
                pairs.push([old, row]);
            }
        }
    }
    pairs
}

/// The shape and size cost of a fill's faces, `neighbors` being those that share an edge.
/// Shape counts through the typical face and the worst ones; size through the jumps between
/// neighbors, so a gradual change from a fine border to a coarse one stays cheap.
pub fn distribution(weights: &Weights, cells: &[CellCost], neighbors: &[[usize; 2]]) -> Cells {
    if cells.is_empty() {
        return Cells::default();
    }
    let n = cells.len();
    let mut values: Vec<_> = cells.iter().map(|cell| cell.worst).collect();
    let defects: f64 = cells.iter().map(|cell| cell.exceptional).sum();
    let total: f64 = cells.iter().map(|cell| cell.area).sum();
    let mean = (total / n as f64).max(1e-300);
    // A collapsed face costs its shape; its size counts as a millionth of the mean.
    let size = |cell: &CellCost| (cell.area / mean).max(1e-6).ln();
    let jump = neighbors
        .iter()
        .map(|&[a, b]| (size(&cells[a]) - size(&cells[b])).powi(2))
        .sum::<f64>()
        / neighbors.len().max(1) as f64;
    let spread = cells
        .iter()
        .map(|cell| cell.area * size(cell).abs())
        .sum::<f64>()
        / total.max(1e-300);
    values.sort_unstable_by(f64::total_cmp);
    let tail = n.div_ceil(20);
    let cost = weights.typical_face * values[(n - 1) / 2]
        + weights.worst_tenth * values[n - n / 10 - 1]
        + weights.worst_twentieth * values[n - tail..].iter().sum::<f64>() / tail as f64
        + weights.average_face * values.iter().sum::<f64>() / n as f64
        + weights.bad_faces * defects.sqrt()
        + weights.size_jumps * jump.sqrt();
    Cells {
        cost,
        triangles: 0,
        faces: n,
        spread,
    }
}

pub fn cells(
    points: &[Point64],
    faces: &[Vec<usize>],
    check: &dyn Fn() -> Result<(), Error>,
) -> Result<Cells, Error> {
    let weights = weights();
    let mut values = Vec::with_capacity(faces.len());
    for (i, f) in faces.iter().enumerate() {
        if i % 256 == 0 {
            check()?;
        }
        values.push(cell(&weights, points, f));
    }
    Ok(Cells {
        triangles: faces.iter().filter(|f| f.len() == 3).count(),
        ..distribution(&weights, &values, &neighbors(faces))
    })
}
