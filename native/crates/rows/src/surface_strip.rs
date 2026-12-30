// SPDX-License-Identifier: CC0-1.0
//! Advance a strip across an ordered 3D rim. An arc is identified by its first
//! vertex and remaining edge count. Its closing edge joins the two fronts.
use super::{
    Budget, DiskInput, Error, Expanded, Point, RowSource, cap, layout_gap, perimeter, sub, verified,
};
use crate::reflection::MIRROR_DISTANCE;
use crate::vector::{
    PolygonMesh, add, cross, mathutils_dot, mathutils_length, mathutils_normalized, mean,
};
use std::collections::HashMap;

// Bound the quadratic arc table and the cubic search over two-row replacements. An elongated
// region keeps the table worthwhile up to LONG_RIM: its isoperimetric quotient 4πA/P² is at
// most ELONGATION, about that of an 8:1 rectangle (a square's is .785).
pub const MAX_RIM: usize = 32;
pub const LONG_RIM: usize = 256;
const ELONGATION: f64 = 0.3;

/// A run replaces faces `start..start + length` of the half strip with `rows` rows of quads;
/// the outline turns right by `shift`, choosing where `cap` starts its rows.
#[derive(Clone, Copy)]
struct Run {
    start: usize,
    length: usize,
    rows: usize,
    shift: usize,
}

/// An arc of the rim: its first vertex and its remaining edge count.
#[derive(Clone, Copy)]
struct RimArc {
    first: usize,
    count: usize,
}

/// One cheapest strip step: the face it adds and the arc that remains after it.
#[derive(Clone)]
struct Step {
    face: Vec<usize>,
    tail: RimArc,
}

/// The faces of a chain of steps and the arcs cut between them.
struct Chain {
    faces: Vec<Vec<usize>>,
    cuts: Vec<RimArc>,
}

struct Strip<'a> {
    n: usize,
    points: Vec<Point>,
    half: Vec<Vec<usize>>,
    cuts: Vec<RimArc>,
    middle: Vec<Vec<usize>>,
    mirror: Option<Vec<usize>>,
    masks: &'a [u8],
    axes: &'a [usize],
    source: &'a RowSource,
    width: f64,
    /// Each rim vertex's unit normal: the mean of its selected faces' unit normals.
    rim_normals: Vec<Point>,
}

/// A set of runs with its assembled fill and the price of the replaced runs.
struct Trial {
    cost: f64,
    runs: Vec<Run>,
    mesh: PolygonMesh,
}

/// The assembled fill and the price of the replaced runs.
struct Assembled {
    mesh: PolygonMesh,
    cost: f64,
}

/// The best way found to join a reflected strip's halves across the mirror: its total
/// price, the half arc, the middle faces and the points they use.
struct Joined {
    total: f64,
    key: RimArc,
    middle: Vec<Vec<usize>>,
    coords: Vec<Point>,
}

/// A ray cast's surface point and its squared distance from the origin.
#[derive(Clone, Copy)]
struct RayHit {
    squared: f64,
    point: Point,
}

/// A source triangle sample of a face: its centroid and unit normal.
struct Facet {
    center: Point,
    normal: Point,
}

/// Runs of `length` starting at each of `starts`, with `rows` rows of quads.
struct Growth {
    length: usize,
    starts: Vec<isize>,
    rows: usize,
}

/// A trial that brought the fill closer to the source, with its surface fit excess.
struct Improvement {
    value: f64,
    runs: Vec<Run>,
    layout: Expanded,
}

/// The price of `face`, or infinity once it must exceed `bound`. Every term is non-negative,
/// so the cheap shape term is found first and the surface queries stop at the bound.
fn price(
    points: &[Point],
    face: &[usize],
    source: &RowSource,
    width: f64,
    axes: &[usize],
    bound: f64,
    budget: &Budget,
) -> Result<f64, Error> {
    // Publication refuses a face across a protected mirror plane.
    for &axis in axes {
        let (low, high) = face
            .iter()
            .fold((f64::INFINITY, f64::NEG_INFINITY), |(lo, hi), &v| {
                let x = f64::from(points[v][axis]);
                (lo.min(x), hi.max(x))
            });
        if low < -MIRROR_DISTANCE && high > MIRROR_DISTANCE {
            return Ok(f64::INFINITY);
        }
    }
    if !crate::face_checks::valid_indexed(points, face) {
        return Ok(f64::INFINITY);
    }
    let polygon: Vec<_> = face.iter().map(|&v| points[v]).collect();
    let mut shape = 0f64;
    let n = face.len();
    for (i, &b) in polygon.iter().enumerate() {
        let u = sub(b, polygon[(i + n - 1) % n]);
        let v = sub(polygon[(i + 1) % n], b);
        let area = mathutils_length(cross(u, v));
        if area == 0. {
            return Ok(f64::INFINITY);
        }
        shape = shape.max((mathutils_dot(u, u) + mathutils_dot(v, v)) / area);
    }
    let mut triangles = Vec::new();
    let mut previous = None;
    for tri in crate::face_checks::triangles(&polygon) {
        let [a, b, c] = tri.map(|i| polygon[i]);
        let normal = mathutils_normalized(cross(sub(b, a), sub(c, a)));
        if previous.is_some_and(|prior| mathutils_dot(normal, prior) <= 0.) {
            return Ok(f64::INFINITY);
        }
        previous = Some(normal);
        triangles.push(Facet {
            center: mean([a, b, c].into_iter()),
            normal,
        });
    }
    let mut cost = 0.;
    for Facet { center, normal } in triangles {
        if cost + shape > bound {
            return Ok(f64::INFINITY);
        }
        let crate::surface_projector::AlignedGap { alignment, gap } =
            source.guide.aligned_gap(center, normal, budget)?;
        if alignment <= 0. {
            return Ok(f64::INFINITY);
        }
        cost += 2. * (1. - alignment) + gap / width;
    }
    Ok(cost + shape)
}

/// A bound that never discards a face the exact comparison `rest + price < best` keeps.
fn slack(best: f64, rest: f64) -> f64 {
    (best - rest) * (1. + 1e-9) + 1e-12
}

/// `point` reflected across every masked plane.
fn reflect(mut point: Point, masks: &[u8]) -> Point {
    for &mask in masks {
        for (axis, x) in point.iter_mut().enumerate() {
            if mask & (1 << axis) != 0 {
                *x = -*x;
            }
        }
    }
    point
}

fn centroid(points: &[Point], face: &[usize]) -> Point {
    mean(face.iter().map(|&v| points[v]))
}

impl Strip<'_> {
    fn price(&self, points: &[Point], face: &[usize], budget: &Budget) -> Result<f64, Error> {
        self.price_below(points, face, f64::INFINITY, budget)
    }
    fn price_below(
        &self,
        points: &[Point],
        face: &[usize],
        bound: f64,
        budget: &Budget,
    ) -> Result<f64, Error> {
        price(
            points,
            face,
            self.source,
            self.width,
            self.axes,
            bound,
            budget,
        )
    }
    /// The face's image across the mirror, for faces of rim vertices and shared ones.
    fn reflected(&self, face: &[usize]) -> Vec<usize> {
        let mirror = self.mirror.as_deref().unwrap();
        face.iter()
            .rev()
            .map(|&v| if v < self.n { mirror[v] } else { v })
            .collect()
    }
    /// A reflected strip publishes each face of its half together with the face's image.
    fn priced(&self, points: &[Point], face: &[usize], budget: &Budget) -> Result<f64, Error> {
        self.priced_below(points, face, f64::INFINITY, budget)
    }
    /// `priced`, or infinity once it must exceed `bound`.
    fn priced_below(
        &self,
        points: &[Point],
        face: &[usize],
        bound: f64,
        budget: &Budget,
    ) -> Result<f64, Error> {
        let value = self.price_below(points, face, bound, budget)?;
        if self.mirror.is_none() || !value.is_finite() {
            return Ok(value);
        }
        let image = self.price_below(points, &self.reflected(face), bound - value, budget)?;
        Ok(value + image)
    }
    /// The whole fill with each run's faces replaced by rows of quads, the half reflected
    /// with new vertices of its own, and the price of the runs' faces.
    fn assembled(&self, runs: &[Run], budget: &Budget) -> Result<Assembled, Error> {
        let n = self.n;
        let mut pts = self.points.clone();
        let mut cells = Vec::new();
        let mut replaced = vec![false; self.half.len()];
        let mut stack = Vec::new();
        for run in runs {
            let RimArc { first, count } = self.cuts[run.start];
            let RimArc {
                first: end,
                count: remain,
            } = self.cuts[run.start + run.length];
            let left = (end + n - first) % n;
            let mut ring: Vec<_> = (0..=left)
                .chain(left + remain..=count)
                .map(|j| (first + j) % n)
                .collect();
            if ring.len() / 2 < run.rows + 1 {
                return Ok(Assembled {
                    mesh: PolygonMesh {
                        points: pts,
                        faces: cells,
                    },
                    cost: f64::INFINITY,
                });
            }
            ring.rotate_right(run.shift);
            let grid = cap(
                &ring,
                run.rows,
                &mut pts,
                &mut cells,
                Some(true),
                &mut |_, _| Ok(()),
            )?;
            replaced[run.start..run.start + run.length].fill(true);
            // Each new vertex lies on a chord between two rim vertices. Across a sharp bend
            // the nearest source point lies on one flank; the source along the chord ends'
            // mean normal follows the bend.
            let w = run.rows + 1;
            for y in 1..grid.len() / w - 1 {
                let (p, q) = (pts[grid[y * w]], pts[grid[y * w + run.rows]]);
                let direction = add(
                    self.rim_normals[grid[y * w]],
                    self.rim_normals[grid[y * w + run.rows]],
                );
                let reach = mathutils_length(sub(p, q)) as f32;
                for x in 1..run.rows {
                    let v = grid[y * w + x];
                    let origin = pts[v];
                    let mut hit: Option<RayHit> = None;
                    if mathutils_dot(direction, direction) > 0. {
                        let unit = mathutils_normalized(direction);
                        for sign in [1., -1.] {
                            if let Some(point) = self.source.guide.ray_point(
                                origin,
                                unit.map(|x| x * sign),
                                reach,
                                budget,
                                &mut stack,
                            )? {
                                let d = sub(point, origin);
                                let squared = mathutils_dot(d, d);
                                if hit.is_none_or(|best| squared < best.squared) {
                                    hit = Some(RayHit { squared, point });
                                }
                            }
                        }
                    }
                    // A cast reaching more than twice as far as the nearest point has crossed
                    // to another part of the sheet; a bend's apex is about 1.4 times as far.
                    let crate::surface_projector::Nearest {
                        point: nearest,
                        distance: gap,
                        ..
                    } = self.source.guide.nearest(origin, budget)?;
                    pts[v] = match hit {
                        Some(RayHit { squared, point }) if squared <= 4. * gap * gap => point,
                        _ => nearest,
                    };
                }
            }
        }
        // New vertices have no reflection yet: price the run faces alone. Verification
        // checks the images.
        let mut cost = 0.;
        for face in &cells {
            cost += self.price(&pts, face, budget)?;
            if !cost.is_finite() {
                break;
            }
        }
        let half: Vec<_> = self
            .half
            .iter()
            .zip(&replaced)
            .filter(|(_, replaced)| !**replaced)
            .map(|(face, _)| face.clone())
            .chain(cells)
            .collect();
        let Some(mirror) = self.mirror.as_deref() else {
            return Ok(Assembled {
                mesh: PolygonMesh {
                    points: pts,
                    faces: half,
                },
                cost,
            });
        };
        let added = self.points.len();
        let count = pts.len();
        let image = |face: &Vec<usize>| -> Vec<usize> {
            face.iter()
                .rev()
                .map(|&v| match v {
                    v if v < n => mirror[v],
                    v if v >= added => v - added + count,
                    v => v,
                })
                .collect()
        };
        let images: Vec<_> = half.iter().map(image).collect();
        for v in added..count {
            pts.push(reflect(pts[v], self.masks));
        }
        let faces = half
            .into_iter()
            .chain(images)
            .chain(self.middle.iter().cloned())
            .collect();
        Ok(Assembled {
            mesh: PolygonMesh { points: pts, faces },
            cost,
        })
    }
    /// `runs` with one more run of `length` and `rows` at each start, cheapest first. The new
    /// run absorbs the runs it overlaps; it must contain each of them whole.
    fn trials(
        &self,
        runs: &[Run],
        length: usize,
        starts: impl IntoIterator<Item = isize>,
        rows: usize,
        budget: &Budget,
    ) -> Result<Vec<Trial>, Error> {
        let mut found = Vec::new();
        for start in starts {
            let Ok(start) = usize::try_from(start) else {
                continue;
            };
            let end = start + length;
            if end > self.half.len() {
                continue;
            }
            let (kept, absorbed): (Vec<Run>, Vec<Run>) = runs
                .iter()
                .copied()
                .partition(|r| r.start + r.length <= start || end <= r.start);
            if absorbed
                .iter()
                .any(|r| r.start < start || r.start + r.length > end)
            {
                continue;
            }
            for shift in (0..=rows).rev() {
                budget.check()?;
                let mut trial = kept.clone();
                trial.push(Run {
                    start,
                    length,
                    rows,
                    shift,
                });
                trial.sort_by_key(|r| (r.start, r.length, r.rows, std::cmp::Reverse(r.shift)));
                let Assembled { mesh, cost } = self.assembled(&trial, budget)?;
                if cost.is_finite() {
                    found.push(Trial {
                        cost,
                        runs: trial,
                        mesh,
                    });
                }
            }
        }
        found.sort_by(|a, b| a.cost.total_cmp(&b.cost));
        Ok(found)
    }
}

/// The source samples nearest each face, and each face's own distance from the source,
/// charged to that face: its share of the surface gap.
fn spread(layout: &Expanded, source: &RowSource, budget: &Budget) -> Result<Vec<f64>, Error> {
    let crate::adaptive::Input {
        boundary: _,
        points,
        faces,
    } = layout.input.as_ref();
    let mut triangles = Vec::new();
    let mut owners = Vec::new();
    for (f, face) in faces.iter().enumerate() {
        let pts: Vec<_> = face.iter().map(|&v| points[v]).collect();
        for tri in crate::face_checks::triangles(&pts) {
            triangles.push(tri.map(|i| pts[i]));
            owners.push(f);
        }
    }
    let tree = crate::surface_projector::TriangleDistance::new(triangles, budget)?;
    let mut spread = vec![0f64; faces.len()];
    for &sample in source.samples(budget)? {
        let crate::surface_projector::Nearest {
            triangle: ids,
            distance,
            ..
        } = tree.nearest(sample, budget)?;
        let f = owners[ids[0] / 3];
        spread[f] = spread[f].max(distance);
    }
    for (f, face) in faces.iter().enumerate() {
        spread[f] = spread[f].max(source.guide.gap(centroid(points, face), budget)?);
    }
    Ok(spread)
}

/// The mean of the unit Newell normals of the selected faces around each rim vertex. A rim
/// vertex lies on several source triangles, so the normal of a nearest one is ambiguous.
fn rim_normals(disk: &DiskInput) -> Vec<Point> {
    let index: HashMap<usize, usize> = disk.ring.iter().enumerate().map(|(i, &v)| (v, i)).collect();
    let mut sums = vec![[0f64; 3]; disk.ring.len()];
    let surface = disk.source.surface(disk.faces.iter().copied());
    for &f in &surface.faces {
        let corners: Vec<usize> = surface.corners(f).iter().map(|&v| v as usize).collect();
        let mut normal = [0f64; 3];
        for (i, &a) in corners.iter().enumerate() {
            let (a, b) = (
                surface.mesh.point(a).map(f64::from),
                surface
                    .mesh
                    .point(corners[(i + 1) % corners.len()])
                    .map(f64::from),
            );
            normal[0] += a[1] * b[2] - a[2] * b[1];
            normal[1] += a[2] * b[0] - a[0] * b[2];
            normal[2] += a[0] * b[1] - a[1] * b[0];
        }
        let length = normal.iter().map(|x| x * x).sum::<f64>().sqrt();
        if length == 0. {
            continue;
        }
        for v in &corners {
            if let Some(&i) = index.get(v) {
                for (sum, x) in sums[i].iter_mut().zip(normal) {
                    *sum += x / length;
                }
            }
        }
    }
    sums.into_iter()
        .map(|s| {
            let length = s.iter().map(|x| x * x).sum::<f64>().sqrt();
            s.map(|x| if length > 0. { (x / length) as f32 } else { 0. })
        })
        .collect()
}

pub fn build(
    disk: &DiskInput,
    masks: &[u8],
    axes: &[usize],
    source: &RowSource,
    wanted: Option<f64>,
    budget: &Budget,
) -> Result<Option<Expanded>, Error> {
    let mut points: Vec<_> = disk.ring.iter().map(|&v| disk.source.point(v)).collect();
    let n = points.len();
    let width = (source.area / (n / 2) as f64).sqrt();
    if width <= 0. || masks.len() > 1 {
        return Ok(None);
    }
    if n > MAX_RIM
        && (n > LONG_RIM
            || 2. * std::f64::consts::TAU * source.area > ELONGATION * perimeter(&points).powi(2))
    {
        return Ok(None);
    }
    let mirror = if masks.is_empty() {
        None
    } else {
        let rim: Vec<_> = points.iter().map(|p| p.map(f64::from)).collect();
        match crate::reflection::maps(
            &rim,
            &[(0..n).collect()],
            masks,
            MIRROR_DISTANCE,
            budget.remaining(),
        )? {
            Some(maps) => maps.into_iter().next(),
            None => return Ok(None),
        }
    };
    let mut strip = Strip {
        n,
        points: Vec::new(),
        half: Vec::new(),
        cuts: Vec::new(),
        middle: Vec::new(),
        mirror,
        masks,
        axes,
        source,
        width,
        rim_normals: rim_normals(disk),
    };
    let mut costs = vec![vec![f64::INFINITY; n]; n];
    let mut steps: Vec<Vec<Option<Step>>> = vec![vec![None; n]; n];
    for row in &mut costs {
        row[1] = 0.;
    }
    // Consume two edges in total for a quad. An even-length arc needs
    // exactly one single-edge step, which can occur anywhere in the strip.
    // A reflected strip uses arcs of at most half the rim.
    let longest = if strip.mirror.is_some() { n / 2 + 1 } else { n };
    for count in 2..longest {
        budget.check()?;
        if n % 2 == 0 && count % 2 == 0 {
            continue;
        }
        for i in 0..n {
            for (a, b) in [(0, 2), (1, 1), (2, 0), (0, 1), (1, 0)] {
                if count <= a + b || (a + b == 1 && count % 2 != 0) {
                    continue;
                }
                let tail = RimArc {
                    first: (i + a) % n,
                    count: count - a - b,
                };
                let rest = costs[tail.first][tail.count];
                if !rest.is_finite() {
                    continue;
                }
                let face: Vec<_> = (0..=a)
                    .chain(count - b..=count)
                    .map(|j| (i + j) % n)
                    .collect();
                let bound = slack(costs[i][count], rest);
                let value = rest + strip.priced_below(&points, &face, bound, budget)?;
                if value < costs[i][count] {
                    costs[i][count] = value;
                    steps[i][count] = Some(Step { face, tail });
                }
            }
        }
    }
    let mut chain = |mut key: RimArc| {
        let mut cuts = vec![key];
        let mut faces = Vec::new();
        while let Some(Step { face, tail }) = steps[key.first][key.count].take() {
            faces.push(face);
            key = tail;
            cuts.push(key);
        }
        Chain { faces, cuts }
    };
    let faces = match strip.mirror.clone() {
        None => {
            let start = (0..n)
                .min_by(|&a, &b| costs[a][n - 1].total_cmp(&costs[b][n - 1]))
                .unwrap();
            Chain {
                faces: strip.half,
                cuts: strip.cuts,
            } = chain(RimArc {
                first: start,
                count: n - 1,
            });
            strip.half.clone()
        }
        Some(mirror) => {
            // The half arc x..y and its reflection cover the rim but for the middle. Between
            // two rim vertices on the plane the halves share a rung, or a vertex on the plane
            // between them joins a quad of each half when the rung would leave each half an
            // odd outline. Otherwise the runs y..m(y) and m(x)..x form one quad the reflection
            // maps to itself.
            let mut best: Option<Joined> = None;
            let mut consider = |total: f64, key, middle, coords| {
                if total.is_finite() && best.as_ref().is_none_or(|b| total < b.total) {
                    best = Some(Joined {
                        total,
                        key,
                        middle,
                        coords,
                    });
                }
            };
            let arc = |first, count| RimArc { first, count };
            for x in 0..n {
                budget.check()?;
                for count in 1..n {
                    let y = (x + count) % n;
                    let (after, before) = ((mirror[y] + n - y) % n, (x + n - mirror[x]) % n);
                    if 2 * count + after + before != n {
                        continue;
                    }
                    let value = costs[x][count];
                    if after + before == 2 && value.is_finite() {
                        let middle: Vec<_> = (0..=after)
                            .map(|j| (y + j) % n)
                            .chain((0..=before).map(|j| (x + n - before + j) % n))
                            .collect();
                        let total = value + strip.price(&points, &middle, budget)?;
                        consider(total, arc(x, count), vec![middle], points.clone());
                    } else if after + before == 0 {
                        if value.is_finite() {
                            consider(value, arc(x, count), vec![], points.clone());
                        }
                        let mid = mean([points[x], points[y]].into_iter());
                        let mut center = source.guide.nearest(mid, budget)?.point;
                        for &mask in masks {
                            for (axis, c) in center.iter_mut().enumerate() {
                                if mask & (1 << axis) != 0 {
                                    *c = 0.;
                                }
                            }
                        }
                        let mut coords = points.clone();
                        coords.push(center);
                        for Step { face, tail } in [
                            Step {
                                face: vec![x, (x + 1) % n, y, n],
                                tail: arc((x + 1) % n, count - 1),
                            },
                            Step {
                                face: vec![x, (y + n - 1) % n, y, n],
                                tail: arc(x, count - 1),
                            },
                        ] {
                            if tail.count >= 1 && costs[tail.first][tail.count].is_finite() {
                                let total = costs[tail.first][tail.count]
                                    + strip.priced(&coords, &face, budget)?;
                                let image = strip.reflected(&face);
                                consider(total, tail, vec![face, image], coords.clone());
                            }
                        }
                    }
                }
            }
            let Some(Joined {
                key,
                middle,
                coords,
                ..
            }) = best
            else {
                return Ok(None);
            };
            Chain {
                faces: strip.half,
                cuts: strip.cuts,
            } = chain(key);
            strip.middle = middle;
            points = coords;
            strip
                .half
                .iter()
                .cloned()
                .chain(strip.half.iter().map(|f| strip.reflected(f)))
                .chain(strip.middle.iter().cloned())
                .collect()
        }
    };
    if faces.is_empty() {
        return Ok(None);
    }
    strip.points = points;
    let strip = strip;
    let checked = |mesh: PolygonMesh| -> Result<Option<Expanded>, Error> {
        let layout = match verified(
            n,
            mesh.points,
            mesh.faces,
            vec![],
            masks,
            axes,
            &[],
            source.area,
            source,
            budget,
        ) {
            Ok(fill) => fill.layout,
            Err(Error::Solve { .. }) => return Ok(None),
            Err(e) => return Err(e),
        };
        Ok(crate::region_context::untangle::layout_clear(
            &disk.source,
            &disk.ring,
            &disk.faces,
            &layout.input.points,
            &layout.input.faces,
            budget,
        )?
        .then(|| layout.with_origin("surface strip")))
    };
    let half = strip.half.len();
    // Runs only add rows along the strip. When the strip itself fails verification, its runs
    // fail too (every one of up to 1,878 tries, where measured), and each try costs
    // a verification, so the strip is verified first in both modes.
    let Some(mut layout) = checked(PolygonMesh {
        points: strip.points.clone(),
        faces: faces.clone(),
    })?
    else {
        return Ok(None);
    };
    if let Some(target) = wanted {
        // Density: the longest run within the requested face count that verifies.
        let added = if strip.mirror.is_none() { 1. } else { 2. };
        if target > faces.len() as f64 + 0.5 {
            let size =
                half.min(((target - faces.len() as f64) / added).round_ties_even() as usize + 2);
            for length in (3..=size).rev() {
                let starts = (0..=(half - length) as isize).collect::<Vec<_>>();
                for trial in strip.trials(&[], length, starts, 2, budget)? {
                    if let Some(layout) = checked(trial.mesh)? {
                        return Ok(Some(layout));
                    }
                }
            }
        }
        return Ok(Some(layout));
    }
    if half == 0 {
        return Ok(Some(layout));
    }
    // Adaptive: while the fill misses the Surface Fit Target, double the shortest run around
    // the face farthest from the source that brings the fill closer, extending a run it is
    // part of.
    let excess = |layout: &Expanded| -> Result<f64, Error> {
        Ok(layout_gap(layout, source, budget)?
            / (budget.surface_tolerance * (source.area / layout.input.faces.len() as f64).sqrt()))
    };
    let mut sites: Vec<_> = strip
        .half
        .iter()
        .map(|f| centroid(&strip.points, f))
        .collect();
    if strip.mirror.is_some() {
        let images: Vec<_> = strip
            .half
            .iter()
            .map(|f| centroid(&strip.points, &strip.reflected(f)))
            .collect();
        sites.extend(images);
    }
    let mut closest = excess(&layout)?;
    let mut runs: Vec<Run> = Vec::new();
    while closest > 1. {
        let spread = spread(&layout, source, budget)?;
        let mut worst = 0;
        for (f, &value) in spread.iter().enumerate() {
            if value > spread[worst] {
                worst = f;
            }
        }
        let crate::adaptive::Input {
            boundary: _,
            points,
            faces,
        } = layout.input.as_ref();
        let site = centroid(points, &faces[worst]);
        let mut nearest = 0;
        let mut distance = f64::INFINITY;
        for (s, &p) in sites.iter().enumerate() {
            let d = sub(p, site);
            let value = mathutils_dot(d, d);
            if value < distance {
                (nearest, distance) = (s, value);
            }
        }
        let k = (nearest % half) as isize;
        // A new run contains k and absorbs any run it reaches. A run already containing k
        // grows: first another row in place, then longer.
        let owner = runs
            .iter()
            .find(|r| r.start as isize <= k && k < (r.start + r.length) as isize)
            .copied();
        let options: Vec<Growth> = match owner {
            None => (3..=half)
                .map(|length| Growth {
                    length,
                    starts: (k - length as isize + 1..=k).collect(),
                    rows: 2,
                })
                .collect(),
            Some(run) => {
                let (start, length) = (run.start as isize, run.length);
                std::iter::once(Growth {
                    length,
                    starts: vec![start],
                    rows: run.rows + 1,
                })
                .chain((length + 1..=half).map(|longer| Growth {
                    length: longer,
                    starts: (start + length as isize - longer as isize..=start).collect(),
                    rows: run.rows,
                }))
                .collect()
            }
        };
        let mut improved: Option<Improvement> = None;
        for Growth {
            length,
            starts,
            rows,
        } in options
        {
            for trial in strip.trials(&runs, length, starts, rows, budget)? {
                if let Some(result) = checked(trial.mesh)? {
                    let value = excess(&result)?;
                    if value < closest && improved.as_ref().is_none_or(|i| value < i.value) {
                        improved = Some(Improvement {
                            value,
                            runs: trial.runs,
                            layout: result,
                        });
                    }
                }
            }
            if improved.is_some() {
                break;
            }
        }
        let Some(improvement) = improved else {
            break;
        };
        Improvement {
            value: closest,
            runs,
            layout,
        } = improvement;
    }
    Ok(Some(layout))
}
