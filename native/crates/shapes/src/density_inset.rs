// SPDX-License-Identifier: CC0-1.0
//! Inset Density building blocks: wrap a quad core in rim rows, source face sizes, Density
//! requests, distances and stops, and the Density browser's walk.
//!
//! The inset search itself (inset_search in the disk crate) chooses the core families and
//! their row counts, fits candidates in parallel, then selects a winner against the
//! requested physical density.
use crate::candidate_audit::Part;
use crate::{
    Point,
    budget::Budget,
    errors::{Error, Fault},
};

/// Face area at the median and at the tail of covered surface area.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct FaceSizes {
    pub median: f64,
    pub tail: f64,
}

/// A Density fill's face sizes before and after.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct SizeChange {
    pub before: FaceSizes,
    pub after: FaceSizes,
}

/// The way a Looser or Denser step moves the face count.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Direction {
    Looser,
    Denser,
}

impl Direction {
    /// Whether `density` lies beyond `origin` this way, in the single precision Blender
    /// stores a station in.
    pub fn passes(self, origin: f64, density: f64) -> bool {
        let (origin, density) = (origin as f32, density as f32);
        match self {
            Self::Looser => density < origin,
            Self::Denser => density > origin,
        }
    }

    /// The nearest whole face count beyond `count` this way.
    pub fn next_count(self, count: f64) -> f64 {
        match self {
            Self::Looser => count.ceil() - 1.,
            Self::Denser => count.floor() + 1.,
        }
    }
}

/// What a Density request searches for: its factor itself, or a step beyond it.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Scan {
    Exact,
    Step(Direction),
}

impl From<Direction> for Scan {
    fn from(direction: Direction) -> Self {
        Self::Step(direction)
    }
}

/// A Density request: the face-count factor and what the search does with it.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DensityRequest {
    pub factor: f64,
    pub scan: Scan,
}

/// A Denser or Looser step: the station it starts from, its direction and the station
/// already known in that direction.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct WalkRequest {
    pub station: f64,
    pub direction: Direction,
    pub known: Option<f64>,
}

/// The source face count a previous fill recorded for Density, and its retained minus
/// added faces (`fill_measures.DensityRecovery`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DensityRecovery {
    pub original: i64,
    pub offset: i64,
}

/// Faces a mirrored request removes: all of them, and the representative region's count
/// times its copies.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ImageCounts {
    pub total: usize,
    pub repeated: usize,
}

/// A Density fill's original face count and the faces it made.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct FaceCounts {
    pub original: usize,
    pub made: usize,
}

/// How created faces match a target face area: the area-weighted geometric mean of the
/// target-to-face area ratio, and of its absolute log deviation.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PhysicalFit {
    pub ratio: f64,
    pub error: f64,
}

/// A density stop: the density a fill achieved and the quality of the faces it created.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Stop {
    pub density: f64,
    pub cost: f64,
    pub exits: usize,
    pub considered: usize,
    pub poles: usize,
}

/// A density interval around its anchor.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Interval {
    pub lower: f64,
    pub anchor: f64,
    pub upper: f64,
}

/// Where and which way a Density step walks.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct WalkOrigin {
    pub station: f64,
    pub direction: Direction,
}

/// A cached interval: the interval, with the walk's origin when a directional or material
/// step depends on it.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct IntervalKey {
    pub interval: Interval,
    pub origin: Option<WalkOrigin>,
}

/// A stop a target offered.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Offer {
    pub stop: Stop,
    pub target: f64,
}

/// Own the interval walk, including exact replay and invalidation of scored targets.
/// The adapter constructs one publication and scores its finished geometry per request.
#[derive(Default)]
pub struct DensityBrowser {
    pub intervals: std::collections::VecDeque<(IntervalKey, Vec<Offer>)>,
    /// The fixed-border bound learned from earlier trials of this request.
    pub minimum: f64,
}

pub use crate::mesh_input::newell_area;

pub fn region_sizes(
    source: &crate::region_context::RegionContext,
    faces: &[usize],
    overrides: &std::collections::HashMap<usize, Point>,
    fine_end: bool,
) -> Result<FaceSizes, Error> {
    if faces
        .iter()
        .any(|&row| row >= source.flags.hidden.faces.len())
        || overrides
            .keys()
            .any(|&row| row >= source.flags.hidden.vertices.len())
    {
        return Err(Error::Invalid("Invalid density measure rows"));
    }
    let sizes = faces
        .iter()
        .map(|&row| {
            newell_area(source.corners(row).iter().map(|&v| {
                let row = v as usize;
                overrides
                    .get(&row)
                    .copied()
                    .unwrap_or_else(|| source.point(row))
            }))
        })
        .collect();
    Ok(measure_sizes(
        sizes,
        Some(if fine_end { 0.05 } else { 0.95 }),
    ))
}

pub fn physical_fit(
    source: &crate::region_context::RegionContext,
    faces: impl IntoIterator<Item = usize>,
    target_area: f64,
    point: &dyn Fn(usize) -> Point,
    budget: &Budget,
) -> Result<Option<PhysicalFit>, Error> {
    budget.check()?;
    let (mut area, mut signed, mut error) = (0., 0., 0.);
    for f in faces {
        budget.check()?;
        let a = f64::from(crate::mesh_input::displayed_area_by(
            source.corners(f),
            point,
        ));
        if a > 0. && a.is_finite() {
            let delta = (target_area / a).ln();
            area += a;
            signed += a * delta;
            error += a * delta.abs();
        }
    }
    Ok((area > 0.).then(|| PhysicalFit {
        ratio: (signed / area).exp(),
        error: (error / area).exp(),
    }))
}

pub fn measure_sizes(mut sizes: Vec<f32>, tail: Option<f64>) -> FaceSizes {
    if sizes.is_empty() {
        return FaceSizes::default();
    }
    sizes.sort_by(f32::total_cmp);
    let mut total = 0.;
    let covered: Vec<f64> = sizes
        .iter()
        .map(|&size| {
            total += f64::from(size);
            total
        })
        .collect();
    let at = |share: f64| {
        let index = covered.partition_point(|&value| value < share * total);
        f64::from(sizes[index.min(sizes.len() - 1)])
    };
    FaceSizes {
        median: at(0.5),
        tail: tail.map_or(0., at),
    }
}

/// Blender stores fitted stations in a float property. Recover an exact face
/// count before changing reference counts or looking one integer step away.
pub fn target_count(reference: usize, factor: f64, scan: impl Into<Scan>) -> f64 {
    let count = reference as f64 * factor;
    if scan.into() != Scan::Exact && (count.round() / reference as f64) as f32 == factor as f32 {
        count.round()
    } else {
        count
    }
}

/// How far a fill's density lies from the requested one, or `None` when a step did not
/// move beyond it.
pub fn density_distance(station: f64, factor: f64, scan: impl Into<Scan>) -> Option<f64> {
    let reached = match scan.into() {
        Scan::Exact => true,
        Scan::Step(direction) => direction.passes(factor, station),
    };
    reached.then_some((station / factor).ln().abs())
}

/// Source-relative intervals shared by both directions of the Density browser.
pub fn density_neighborhoods(station: f64, direction: Direction) -> Result<Vec<Interval>, Error> {
    if !station.is_finite() || station <= 0.0 {
        return Err(Error::Invalid("Invalid density station"));
    }
    let decade = station.log10().floor() as i32;
    let mut anchors = vec![0.9, 0.96, 0.98];
    for power in decade - 2..=decade + 2 {
        for mantissa in [1., 1.25, 1.6, 2., 2.5, 3.2, 4., 5., 6.4, 8.] {
            anchors.push(mantissa * 10_f64.powi(power));
        }
    }
    anchors.sort_by(f64::total_cmp);
    let mut bins: Vec<_> = anchors
        .windows(3)
        .map(|a| Interval {
            lower: (a[0] * a[1]).sqrt(),
            anchor: a[1],
            upper: (a[1] * a[2]).sqrt(),
        })
        .collect();
    let i = bins
        .iter()
        .position(|bin| station < bin.upper)
        .unwrap_or(bins.len() - 1);
    match direction {
        Direction::Looser => {
            bins.truncate(i + 1);
            bins.reverse();
        }
        Direction::Denser => {
            bins.drain(..i);
        }
    }
    Ok(bins)
}

/// The stop that scores best among those beyond `origin`, the nearer of equals.
pub fn density_stop(rows: &[Stop], origin: f64, direction: Direction) -> Option<usize> {
    let far = |stop: &Stop| (stop.density - origin).abs();
    rows.iter()
        .enumerate()
        .filter(|(_, row)| density_distance(row.density, origin, direction).is_some())
        .min_by(|(_, a), (_, b)| a.cost.total_cmp(&b.cost).then(far(a).total_cmp(&far(b))))
        .map(|(index, _)| index)
}

/// How a walk ended: the target of its chosen stop, whether it reached a station already
/// known, and whether its result was retained when another target in its interval timed
/// out.
pub struct WalkEnd {
    pub target: Option<f64>,
    pub bounded: bool,
    pub timed_out: bool,
}

/// A scored trial, whether its search finished, and the fixed-border bound it learned.
pub struct Probe {
    pub stop: Option<Stop>,
    pub finished: bool,
    pub minimum: f64,
}

/// Whether the target at an index is still needed once the first target's trial is known.
pub type Needed<'a> = dyn Fn(usize, &Result<Probe, Fault>) -> bool + 'a;

/// Runs one interval's targets, given in preference order, and returns their trials in
/// that order. The first target always runs; any other target the first one's trial
/// makes unnecessary (`Needed`) has no result.
pub type Trials<'a> =
    dyn FnMut(&[f64], f64, f64, &Needed<'_>) -> Vec<Option<Result<Probe, Fault>>> + 'a;

/// Reports, once per density interval, whether the caller interrupted the walk.
pub type Interruption<'a> = dyn FnMut() -> bool + Send + 'a;

/// Why a Density walk, or a step that ran one, ended without a result: a failure, or the
/// caller's interruption (`Interruption`), whose cause only the caller knows.
pub enum Halt {
    Failed(Fault),
    Interrupted,
}

impl From<Fault> for Halt {
    fn from(fault: Fault) -> Self {
        Self::Failed(fault)
    }
}

impl From<Error> for Halt {
    fn from(error: Error) -> Self {
        Self::Failed(error.into())
    }
}

impl From<crate::region_context::Problem> for Halt {
    fn from(problem: crate::region_context::Problem) -> Self {
        Self::Failed(problem.into())
    }
}

impl DensityBrowser {
    /// Walk the density intervals from `station` and say how the walk ended. `interrupted`
    /// is asked once per interval, before its trials.
    #[allow(clippy::too_many_arguments)]
    pub fn walk_owned(
        &mut self,
        interrupted: &mut Interruption<'_>,
        station: f64,
        direction: Direction,
        known: Option<f64>,
        movable_interfaces: bool,
        adjacent: Option<f64>,
        carried: &std::cell::Cell<Option<Offer>>,
        trial: &mut Trials<'_>,
    ) -> Result<WalkEnd, Halt> {
        let bounded = |f| known.is_some_and(|k| density_distance(k, f, direction).is_none());
        let choose = |rows: &[Offer]| {
            density_stop(
                &rows.iter().map(|offer| offer.stop).collect::<Vec<_>>(),
                station,
                direction,
            )
        };
        for interval in density_neighborhoods(station, direction)? {
            let Interval {
                lower: lo,
                anchor,
                upper: hi,
            } = interval;
            if interrupted() {
                return Err(Halt::Interrupted);
            }
            if direction == Direction::Looser && hi <= self.minimum {
                break;
            }
            let record = |stage, target, result: Option<&Probe>| {
                let mut terms = vec![
                    Part::new("target", target),
                    Part::new("origin", station),
                    Part::new("denser", f64::from(direction == Direction::Denser)),
                    Part::new("lower", lo),
                    Part::new("upper", hi),
                ];
                if let Some(trial) = result {
                    terms.push(Part::new("complete", f64::from(trial.finished)));
                    if let Some(Stop {
                        density,
                        cost,
                        exits,
                        considered,
                        poles,
                    }) = trial.stop
                    {
                        terms.extend([
                            Part::new("density", density),
                            Part::new("cost", cost),
                            Part::new("exits", exits as f64),
                            Part::new("considered", considered as f64),
                            Part::new("poles", poles as f64),
                        ]);
                    }
                }
                crate::candidate_audit::current().decision(stage, terms);
            };
            let chosen_stop = |target, winner: Stop| {
                crate::candidate_audit::current().decision(
                    "chosen stop",
                    vec![
                        Part::new("target", target),
                        Part::new("density", winner.density),
                        Part::new("cost", winner.cost),
                    ],
                )
            };
            let wide = hi / lo > 1.12;
            let directional = lo < station && station < hi;
            let directional_probe = !wide && directional;
            // Compare a mixed-material fill's directional probe with the ordinary
            // interval offers, even when the latter reproduce the current stop.
            let compare_material_probes = !wide && movable_interfaces;
            // A probe can land ahead of its target interval. Its finished geometry
            // stays in the adapter until its achieved count can compete here.
            let in_range = || {
                carried
                    .get()
                    .filter(|offer| lo <= offer.stop.density && offer.stop.density < hi)
            };
            // The material join uses the walk origin even outside its first interval.
            let cache_key = IntervalKey {
                interval,
                origin: (directional || movable_interfaces)
                    .then_some(WalkOrigin { station, direction }),
            };
            if in_range().is_none()
                && let Some(pos) = self.intervals.iter().position(|(key, _)| *key == cache_key)
            {
                let rows = &self.intervals[pos].1;
                if let Some(index) = choose(rows) {
                    let Offer { stop: old, target } = rows[index];
                    if bounded(old.density) {
                        return Ok(WalkEnd {
                            target: None,
                            bounded: true,
                            timed_out: false,
                        });
                    }
                    let probe = trial(&[target], lo, hi, &|_, _| false)
                        .pop()
                        .flatten()
                        .expect("the first target is always run")
                        .inspect_err(|error| {
                            if error.is_timeout() {
                                record("probe timeout", target, None);
                            }
                        })?;
                    record("cached probe", target, Some(&probe));
                    self.minimum = self.minimum.max(probe.minimum);
                    if probe.finished && probe.stop == Some(old) {
                        chosen_stop(target, old);
                        return Ok(WalkEnd {
                            target: Some(target),
                            bounded: false,
                            timed_out: false,
                        });
                    }
                } else if adjacent.is_none() {
                    continue;
                }
                self.intervals.remove(pos);
            }
            // A wide interval compares the anchor with a second target; in a narrow one the
            // second is needed only when the anchor cannot move in the requested direction.
            // Inside the current interval, probe on the requested side of the station.
            // Every target the anchor's outcome may need runs together with it.
            // The anchor may round back to the current count. Probe the
            // requested side of the interval so Denser can still advance.
            let second = if wide {
                ((if directional
                    && direction == Direction::Denser
                    && station >= (lo * anchor).sqrt()
                {
                    hi
                } else {
                    lo
                }) * anchor)
                    .sqrt()
            } else {
                lo * (anchor / lo).sqrt().sqrt()
            };
            let mut targets = vec![anchor, second];
            if directional {
                let edge = if direction == Direction::Looser {
                    lo
                } else if station < anchor {
                    anchor
                } else {
                    hi
                };
                targets.push((station * edge).sqrt());
            }
            let ordinary = targets.len();
            if movable_interfaces && hi / lo < 1.12 {
                // Changing a material interface can make the realized count
                // lag behind the requested count. Keep the interval fixed.
                targets.extend([hi, hi * 1.04, hi * 1.08, hi * 1.12, hi * 1.16]);
            }
            let adjacent = adjacent.filter(|&target| lo <= target && target < hi);
            if let Some(target) = adjacent {
                targets.retain(|&other| other != target);
                targets.insert(0, target);
            }
            let fits = |row: &Stop| density_distance(row.density, station, direction).is_some();
            let unfinished = |anchor: &Result<Probe, Fault>| match anchor {
                Ok(trial) => trial.stop.is_none() && !trial.finished,
                Err(error) => error.is_timeout(),
            };
            // An exact fit at the adjacent count is not special: every target competes
            // and the ranking keeps the best close-enough stop.
            let needed = |index: usize, anchor: &Result<Probe, Fault>| {
                if direction == Direction::Looser
                    && matches!(anchor, Ok(trial) if trial.minimum as f32 >= station as f32)
                {
                    return false;
                }
                if adjacent.is_some() || compare_material_probes {
                    return true;
                }
                if directional_probe && index < ordinary && index > 0 {
                    return index == 2
                        && !matches!(anchor, Ok(Probe { stop: Some(row), .. }) if fits(row));
                }
                if index == 1 {
                    if unfinished(anchor) {
                        !directional
                    } else {
                        matches!(anchor, Ok(trial) if wide || trial.stop.is_none())
                    }
                } else if index < ordinary {
                    // A completed anchor can still round back to the current station.
                    !matches!(anchor, Ok(Probe { stop: Some(row), .. }) if fits(row))
                } else {
                    matches!(anchor, Ok(Probe { stop: None, .. }))
                }
            };
            let mut rows = Vec::new();
            let mut complete = true;
            let mut timed_out = false;
            let mut expired = None;
            let results = trial(&targets, lo, hi, &needed);
            for (target, result) in targets.into_iter().zip(results) {
                let Some(result) = result else {
                    record("probe skipped", target, None);
                    continue;
                };
                let probe = match result {
                    Ok(probe) => probe,
                    // A timed-out target leaves the interval unfinished; another target's
                    // fit still stands.
                    Err(error) if error.is_timeout() => {
                        complete = false;
                        record("probe timeout", target, None);
                        expired.get_or_insert(error);
                        continue;
                    }
                    Err(error) => return Err(error.into()),
                };
                if crate::budget::tracing() {
                    eprintln!(
                        "density browser trial station={station} direction={direction:?} interval={interval:?} target={target} row={:?} done={}",
                        probe.stop, probe.finished
                    );
                }
                record("probe", target, Some(&probe));
                self.minimum = self.minimum.max(probe.minimum);
                // An unfinished interval is never cached.
                complete &= probe.finished;
                if let Some(score) = probe.stop {
                    if directional_probe && !compare_material_probes && !fits(&score) {
                        continue;
                    }
                    rows.push(Offer {
                        stop: score,
                        target,
                    });
                    if !wide && !compare_material_probes && (adjacent.is_none() || fits(&score)) {
                        break;
                    }
                }
            }
            if let Some(offer) = in_range() {
                rows.push(offer);
                complete = false;
            }
            if let Some(error) = expired {
                if choose(&rows).is_none() {
                    return Err(error.into());
                }
                timed_out = true;
            }
            // An interval whose every target finished is remembered even when none fitted.
            let chosen = choose(&rows).map(|index| rows[index]);
            if complete {
                if self.intervals.len() == 128 {
                    self.intervals.pop_front();
                }
                self.intervals.push_back((cache_key, rows));
            }
            let Some(Offer {
                stop: winner,
                target,
            }) = chosen
            else {
                continue;
            };
            chosen_stop(target, winner);
            let bounded = bounded(winner.density);
            return Ok(WalkEnd {
                target: (!bounded).then_some(target),
                bounded,
                timed_out,
            });
        }
        Ok(WalkEnd {
            target: None,
            bounded: false,
            timed_out: false,
        })
    }
}

/// `browse_choices` in tests/density_checks.py pins the same choices in Python.
#[test]
pub fn direction_precedes_quality() {
    let best = Stop {
        density: 0.75,
        cost: 3.,
        exits: 75,
        considered: 100,
        poles: 20,
    };
    let costly = Stop {
        density: 0.77,
        cost: 12.,
        exits: 0,
        considered: 100,
        poles: 40,
    };
    let below = Stop {
        density: 0.73,
        ..costly
    };
    assert_eq!(
        density_stop(&[best, costly], 0.75, Direction::Denser),
        Some(1)
    );
    assert_eq!(
        density_stop(&[best, costly], 0.76, Direction::Denser),
        Some(1)
    );
    assert_eq!(
        density_stop(&[best, below], 0.75, Direction::Looser),
        Some(1)
    );
    assert_eq!(density_stop(&[best, costly], 0.77, Direction::Denser), None);
    let level = Stop { cost: 3., ..costly };
    assert_eq!(
        density_stop(&[level, best], 0.74, Direction::Denser),
        Some(1)
    );
}
