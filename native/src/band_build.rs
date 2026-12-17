// SPDX-License-Identifier: CC0-1.0
//! Protected-band strip selection, count transitions, reflection and source projection.
use crate::{
    Point,
    budget::Budget,
    errors::{Error, SolveError},
    mesh_input::MeshInput,
    region_context::{RegionContext, report},
    surface_projector::TriangleDistance,
    vector::{mathutils_dot, sub},
    work_queue::Expanded,
};
use pyo3::prelude::*;
use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};

#[path = "band_pave.rs"]
mod band_pave;

#[path = "band_sectors.rs"]
mod band_sectors;

#[cfg(test)]
#[path = "band_rows.rs"]
mod band_rows;

#[derive(Default)]
struct Rejections {
    counts: BTreeMap<String, usize>,
    reasons: u8,
}

impl Rejections {
    fn record(&mut self, message: &str, reasons: u8) {
        *self.counts.entry(message.to_owned()).or_default() += 1;
        self.reasons |= reasons;
    }

    fn python(&mut self, py: Python<'_>, error: &PyErr) -> PyResult<()> {
        self.record(
            error.value(py).str()?.to_str()?,
            crate::errors::reasons(py, error),
        );
        Ok(())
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

pub(crate) fn sector_rims(rings: &[Vec<usize>]) -> bool {
    matches!(rings,[a,b] if a.len().max(b.len()) > 3*a.len().min(b.len()))
}

/// A planned band layout, the source footprint it replaces, whether its search was cut
/// short, and the row count it fitted when rows were requested.
pub(crate) struct BandPlan {
    pub(crate) layout: Expanded,
    pub(crate) record: crate::circle_finish::SourceRecord,
    pub(crate) limited: bool,
    pub(crate) fitted_rows: Option<usize>,
}
struct Band<'a> {
    source: &'a MeshInput,
    rim: &'a [usize],
    faces: Vec<usize>,
    rows: usize,
    sizes: Vec<usize>,
    forward: bool,
    winding: Vec<(usize, usize)>,
    masks: Vec<u8>,
    seam: crate::work_queue::Seam,
    exact_rows: bool,
    collars: usize,
    pave_target: Option<f64>,
    tangents: Vec<Point>,
    fields: HashMap<(Vec<usize>, Vec<usize>, bool), crate::surface_field::SurfaceField>,
    paving: Option<band_pave::Surface>,
}
/// The two other ways to divide a six-edge boundary into two quads.
pub(crate) fn quad_edge_rotations(
    face: &[usize],
    other: &[usize],
    j: usize,
) -> Option<[[Vec<usize>; 2]; 2]> {
    let ring = quad_pair_rim(face, other, j)?;
    Some([1, 2].map(|r| {
        let v = |n: usize| ring[(r + n) % 6];
        [vec![v(0), v(1), v(2), v(3)], vec![v(3), v(4), v(5), v(0)]]
    }))
}

pub(crate) fn quad_pair_rim(face: &[usize], other: &[usize], j: usize) -> Option<[usize; 6]> {
    if face.len() != 4 || other.len() != 4 {
        return None;
    }
    let (a, b) = (face[j], face[(j + 1) % 4]);
    let h = (0..4).find(|&h| other[h] == b && other[(h + 1) % 4] == a)?;
    let ring = [
        b,
        face[(j + 2) % 4],
        face[(j + 3) % 4],
        a,
        other[(h + 2) % 4],
        other[(h + 3) % 4],
    ];
    if ring.iter().collect::<BTreeSet<_>>().len() != 6 {
        return None;
    }
    Some(ring)
}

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
                    crate::validation::checked_faces_owned(points, pair.into(), None, budget)?.1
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
    let end = width as i64 + changes.iter().map(|t| i64::from(t.1)).sum::<i64>();
    if end < 1 {
        return Err(Error::Invalid("Band transition consumed the strip"));
    }
    crate::layout::generate(
        &(width, height, changes, 0),
        width + end as usize + 2 * height,
        || budget.check(),
    )
}
fn arc(points: &[Point], ring: &[usize], axis: usize) -> Result<Vec<usize>, Error> {
    let fixed: Vec<_> = ring
        .iter()
        .enumerate()
        .filter_map(|(i, &v)| {
            (points[v][axis].abs() <= (crate::reflection::MIRROR_DISTANCE as f32)).then_some(i)
        })
        .collect();
    if fixed.len() != 2 {
        return Err(Error::Solve(
            "A mirrored band needs two existing vertices on the symmetry plane on each border. Existing border edges are not split.",
            0,
        ));
    }
    let (a, b) = (fixed[0], fixed[1]);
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
    Err(Error::Solve(
        "The band border crosses the symmetry plane more than twice.",
        0,
    ))
}
struct ReflectedSides {
    first_count: usize,
    axis: usize,
    lower: Vec<usize>,
    upper: Vec<usize>,
}
fn reflected_sides(
    boundary: &[Point],
    first: &[usize],
    second: &[usize],
    mask: u8,
) -> Result<ReflectedSides, Error> {
    if ![1, 2, 4].contains(&mask) {
        return Err(Error::Solve(
            "The band needs a single reflection plane for its seam.",
            0,
        ));
    }
    let axis = mask.trailing_zeros() as usize;
    let lower = arc(boundary, first, axis)?;
    let mut upper = arc(boundary, second, axis)?;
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
type SectorLayout = (Vec<(f64, f64, f64)>, Vec<Vec<usize>>, usize);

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

pub(crate) fn sector_layout(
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
            if wide < 3 {
                return Err(Error::Solve(
                    "The rim is too narrow for this transition.",
                    0,
                ));
            }
            let span = (3 + span_extra.unwrap_or(0)).min(wide);
            // Space count changes across the band and center each transition in its sector.
            let row = (2 * step + 1) * height / (2 * delta);
            let start = if phase == 0 {
                (wide - span) / 2
            } else {
                (phase + sector) % (wide - span + 1)
            };
            edits.push((row, sign, start, span));
        }
        let layout = template(width, height, edits, budget)?;
        let mut ids = Vec::with_capacity(layout.3.len());
        for &[u, v] in &layout.3 {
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
                uv.push((lo, hi, v));
                if let Some(key) = join {
                    seams.insert(key, id);
                }
                id
            };
            ids.push(id);
        }
        for quad in layout.4 {
            let f: Vec<_> = quad.into_iter().map(|v| ids[v]).collect();
            faces.push(f);
        }
    }
    Ok((uv, faces, height))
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
    fn construct(
        &self,
        boundary: &[Point],
        first: &[usize],
        second: &[usize],
        phase: usize,
        field: Option<&crate::surface_field::SurfaceField>,
        budget: &Budget,
    ) -> Result<Expanded, Error> {
        let a = first.len();
        let b = second.len();
        let odd = a.abs_diff(b) % 2;
        let (uv, raw, _) = sectors(a, b + odd, self.rows, phase, true, budget)?;
        let mut points = boundary.to_vec();
        let mut ids = Vec::with_capacity(uv.len());
        for (lo, hi, v) in uv {
            let hi = (hi * (b + odd) as f64 / b as f64).min(1.);
            ids.push(if v == 0. {
                first[(lo.mul_add(a as f64, 0.).round() as usize) % a]
            } else if v == 1. {
                second[((hi * b as f64).round() as usize) % b]
            } else {
                let id = points.len();
                points.push(if let Some(field) = field {
                    field.place((1. - v) * lo + v * hi, v, budget)?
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
    #[allow(clippy::too_many_arguments)]
    fn construct_reflected(
        &mut self,
        boundary: &[Point],
        sides: &ReflectedSides,
        phase: usize,
        smooth: bool,
        tree: Option<&TriangleDistance>,
        budget: &Budget,
    ) -> Result<(Expanded, Vec<usize>), Error> {
        let axis = sides.axis;
        let lower = &sides.lower;
        let upper = &sides.upper;
        let width = lower.len() - 1;
        let rim_end = upper.len() - 1;
        // Move the last template interval onto the seam when the two half-rims
        // have opposite parity. This adds a seam segment without splitting a rim.
        let end = rim_end + width.abs_diff(rim_end) % 2;
        let (uv, faces, height) = sectors(width, end, self.rows, phase, false, budget)?;
        let key = (lower.clone(), upper.clone(), false);
        if !self.faces.is_empty() && !self.fields.contains_key(&key) {
            let field = crate::band_field::prepare(
                self.source,
                &self.faces,
                lower,
                upper,
                self.rim,
                Some(axis),
                false,
                budget,
            )?;
            self.fields.insert(key.clone(), field);
        }
        let field = self.fields.get(&key);
        let mut points = boundary.to_vec();
        let mut indices = Vec::new();
        let mut folded_corner = None;
        let mut seam = HashSet::new();
        for (lo, hi, v) in uv {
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
                    field.place(u, v, budget)?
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
        let mut mirrored = HashMap::new();
        for (start, count, anchor) in [
            (0, sides.first_count, lower[0]),
            (
                sides.first_count,
                boundary.len() - sides.first_count,
                upper[0],
            ),
        ] {
            for i in 0..count {
                let v = start + i;
                let partner = start + (2 * (anchor - start) + count - i) % count;
                let mut expected = boundary[v];
                expected[axis] = -expected[axis];
                if distance(expected, boundary[partner])
                    > crate::reflection::MIRROR_DISTANCE.powi(2)
                {
                    return Err(Error::Solve(
                        "The two sides of a fixed border have different vertex spacing across the mirror plane.",
                        0,
                    ));
                }
                mirrored.insert(v, partner);
            }
        }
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
                return Err(Error::Solve(
                    "The parity transition does not reach the rim endpoint.",
                    0,
                ));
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
                .ok_or(Error::Solve(
                    "The parity transition needs an adjacent quad.",
                    0,
                ))?;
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
                        q = tree.nearest(q, budget)?.0;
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
        let mapping = (0..points.len()).map(|v| mirrored[&v]).collect();
        Ok((Expanded::mapped(boundary.len(), points, faces), mapping))
    }
    fn project(
        &self,
        layout: Expanded,
        constructed: Option<Vec<usize>>,
        tree: Option<&TriangleDistance>,
        budget: &Budget,
    ) -> Result<Expanded, Error> {
        let (count, source, faces) = layout.input.as_ref();
        let mut points = source.clone();
        let doubles: Vec<_> = points.iter().map(|p| p.map(f64::from)).collect();
        let mut mapping = crate::reflection::maps(
            &doubles,
            faces,
            &self.masks[usize::from(constructed.is_some())..],
            crate::reflection::MIRROR_DISTANCE,
            budget.remaining(),
        )?
        .ok_or(Error::Solve(
            "The band layout does not preserve mirrored face connectivity.",
            0,
        ))?;
        if let Some(first) = constructed {
            mapping.insert(0, first);
        }
        let maps = self
            .masks
            .iter()
            .copied()
            .zip(mapping)
            .map(|(m, row)| (m, row.into_iter().enumerate().collect()))
            .collect();
        let rows: Vec<_> = (*count..points.len()).collect();
        let indices = rows.iter().enumerate().map(|(i, &v)| (v, i)).collect();
        let order = source
            .iter()
            .enumerate()
            .map(|(v, &p)| (v, (p, v as i64)))
            .collect();
        if tree.is_some() {
            align_short_rim_edges(&mut points, faces, *count, budget)?;
        }
        let mut projected = Vec::new();
        for &v in &rows {
            let (hit, _, distance) = match tree {
                Some(tree) => tree.nearest(points[v], budget)?,
                None => (points[v], [0; 3], 0.),
            };
            if !distance.is_finite() {
                return Err(Error::Solve(
                    "The new band could not be projected onto its source surface.",
                    0,
                ));
            }
            projected.push(hit);
        }
        let projected =
            crate::area_fit::correspond(&rows, &indices, &projected, &maps, &order, budget)?;
        for (v, p) in rows.into_iter().zip(projected) {
            points[v] = p;
        }
        let mut edges: HashMap<_, Vec<_>> = HashMap::new();
        for face in faces {
            budget.check()?;
            if !(3..=4).contains(&face.len()) {
                return Err(Error::Solve(
                    "The band bridge did not preserve quad faces and both boundary joins.",
                    0,
                ));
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
            return Err(Error::Solve(
                "The proposed band could not join every edge with a consistent face orientation.",
                0,
            ));
        }
        if self.sizes.len() > 2
            && (edges.values().filter(|v| v.len() == 1).count() != *count
                || edges.values().any(|v| v.len() > 2))
        {
            return Err(Error::Solve(
                "The proposed band leaves an unintended opening or puts more than two faces on a join edge.",
                0,
            ));
        }
        let (_, mut cycles) =
            crate::validation::checked_faces_owned(&points, faces.clone(), None, budget)?;
        if cycles.is_none() && tree.is_some() && self.masks.is_empty() {
            cycles = repair_folded_quads(&points, faces, budget)?;
        }
        let Some(cycles) = cycles else {
            return Err(Error::Solve(
                "A face in the proposed band failed the shape checks after fitting to the surface.",
                0,
            ));
        };
        if !crate::band_intersection::valid(&points, &cycles, budget)? {
            return Err(Error::Solve(
                "The band intersects itself between its fixed rims.",
                0,
            ));
        }
        if !self.seam.admits(&points, &cycles) {
            return Err(Error::Solve(
                "A generated band face crosses a protected mirror plane.",
                crate::errors::reason::SEAM_CROSSING,
            ));
        }
        Ok(Expanded::mapped(*count, points, cycles))
    }
    /// Plan the strip between two rims. Pure geometry: callers run it without Python.
    #[allow(clippy::too_many_arguments)]
    fn plan(
        &mut self,
        first: Vec<Point>,
        second: Vec<Point>,
        tree: Option<&TriangleDistance>,
        exterior: crate::region_context::untangle::LayoutBoundary<'_>,
        budget: &Budget,
        failures: &mut Rejections,
        allow_paving: bool,
    ) -> Result<Option<Expanded>, Error> {
        let first_count = first.len();
        let second_count = second.len();
        let points: Vec<_> = first.into_iter().chain(second).collect();
        let first: Vec<_> = (0..first_count).collect();
        let second: Vec<_> = (first_count..points.len()).collect();
        let mut candidates = Vec::new();
        let upper_forward = self
            .winding
            .iter()
            .find(|&&(a, _)| a >= first_count)
            .map(|&(a, b)| b == first_count + (a - first_count + 1) % second_count);
        // Faces traverse the two borders in opposite directions.
        for reverse in [false, true] {
            if self.sizes.len() > 2 {
                break;
            }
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
                candidates.push((loss, reverse, offset));
            }
        }
        candidates.sort_by(|a, b| a.0.total_cmp(&b.0));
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
            for &(_, reverse, offset) in &candidates {
                attempts.push((phase, reverse, offset, false));
                if phase > 0 && tree.is_some() && self.masks.is_empty() {
                    attempts.push((phase, reverse, offset, true));
                }
            }
        }
        for (phase, reverse, offset, opened) in attempts {
            let second: Vec<_> = (0..second_count)
                .map(|i| {
                    let row = (offset + i) % second_count;
                    second[if reverse { second_count - 1 - row } else { row }]
                })
                .collect();
            budget.check()?;
            let sides = if self.masks.is_empty() {
                None
            } else {
                match reflected_sides(&points, &first, &second, self.masks[0]) {
                    Ok(sides) => {
                        if !seen.insert((phase, sides.lower.clone(), sides.upper.clone())) {
                            continue;
                        }
                        Some(sides)
                    }
                    Err(Error::Solve(message, reasons)) => {
                        failures.record(message, reasons);
                        continue;
                    }
                    Err(error) => return Err(error),
                }
            };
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
                    self.construct_reflected(&points, sides, phase, smooth, tree, budget)
                        .map(|(layout, map)| (layout, Some(map)))
                } else {
                    let key = (first.clone(), second.clone(), opened);
                    if phase > 0 && tree.is_some() && !self.fields.contains_key(&key) {
                        match crate::band_field::prepare(
                            self.source,
                            &self.faces,
                            &first,
                            &second,
                            self.rim,
                            None,
                            opened,
                            budget,
                        ) {
                            Ok(field) => {
                                self.fields.insert(key.clone(), field);
                            }
                            Err(Error::Solve(message, reasons)) => {
                                failures.record(message, reasons);
                                continue;
                            }
                            Err(e) => return Err(e),
                        }
                    }
                    self.construct(
                        &points,
                        &first,
                        &second,
                        phase,
                        self.fields.get(&key),
                        budget,
                    )
                    .map(|layout| (layout, None))
                };
                let result = candidate.and_then(|(layout, map)| {
                    let layout = self.project(layout, map, tree, budget)?;
                    if !exterior.clear(&layout.input.1, &layout.input.2, budget)? {
                        return Err(Error::Solve(
                            "The band would worsen a crossing with an unselected face.",
                            0,
                        ));
                    }
                    Ok(layout)
                });
                match result {
                    Ok(result) => return Ok(Some(result)),
                    Err(Error::Solve(message, reasons)) => failures.record(message, reasons),
                    Err(error) => return Err(error),
                }
            }
        }
        if let Some(tree) = tree
            && allow_paving
            && (!self.exact_rows || self.sizes.len() > 2)
        {
            for &fraction in if self.collars > 0 {
                &[0.25, 0.125, 0.0625][..]
            } else {
                &[1.][..]
            } {
                let (expanded, rows) = band_pave::inset_rows(
                    &points,
                    &self.winding,
                    self.collars,
                    fraction,
                    self.source,
                    tree,
                    budget,
                )?;
                let start = expanded.len() - points.len();
                for phase in 0..if self.collars > 0 {
                    96
                } else if self.sizes.len() > 2 {
                    32
                } else {
                    8
                } {
                    let wanted = self
                        .pave_target
                        .unwrap_or(self.rows as f64 * points.len() as f64 / 2.);
                    if self.paving.as_ref().is_none_or(|s| !s.serves(wanted)) {
                        self.paving = Some(band_pave::Surface::new(
                            self.source,
                            &self.faces,
                            wanted,
                            budget,
                        )?);
                    }
                    if let Some(core) = band_pave::pave(
                        &expanded[start..],
                        &self.sizes,
                        wanted * [1., 0.5, 2.][phase / 32],
                        phase % 32,
                        self.paving.as_ref().unwrap(),
                        if start == 0 { &[] } else { &points },
                        tree,
                        &self.winding,
                        budget,
                        |reason| failures.record(reason, 0),
                    )? {
                        let layout = if start == 0 {
                            core
                        } else {
                            let mut coords = expanded[..start].to_vec();
                            coords.extend_from_slice(&core.input.1);
                            let mut cycles = rows.clone();
                            cycles.extend(
                                core.input
                                    .2
                                    .iter()
                                    .map(|f| f.iter().map(|i| i + start).collect()),
                            );
                            Expanded::mapped(points.len(), coords, cycles)
                        };
                        for &side in if self.masks.is_empty() {
                            &[1.][..]
                        } else {
                            &[1., -1.][..]
                        } {
                            let Some((fitted, known)) =
                                band_pave::symmetrize(layout.clone(), &self.masks, side, budget)?
                            else {
                                failures.record(
                                    "This layout could not match the enabled mirror symmetry.",
                                    0,
                                );
                                continue;
                            };
                            match self.project(fitted, known, None, budget) {
                                Ok(layout)
                                    if exterior.clear(
                                        &layout.input.1,
                                        &layout.input.2,
                                        budget,
                                    )? =>
                                {
                                    return Ok(Some(layout));
                                }
                                Err(Error::Solve(message, reasons)) => {
                                    failures.record(message, reasons);
                                }
                                Err(error) => return Err(error),
                                _ => {
                                    failures.record(
                                        "The band would worsen a crossing with an unselected face.",
                                        0,
                                    );
                                }
                            }
                        }
                    }
                }
            }
        }
        Ok(None)
    }
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn prepare(
    ctx: &RegionContext,
    py: Python<'_>,
    rings: Vec<Vec<usize>>,
    mut faces: Vec<usize>,
    initial: Vec<(usize, Point)>,
    masks: Vec<u8>,
    density: f64,
    allow_tris: bool,
    count_target: bool,
    scan: i32,
    copy: Option<(u8, crate::adaptive::Input)>,
    axes: Vec<usize>,
    requested_rows: Option<usize>,
    alternate_rows: bool,
    widen: bool,
    allow_sectors: bool,
    seconds: Option<f64>,
) -> PyResult<BandPlan> {
    if !crate::budget::valid_seconds(seconds)
        || rings.len() < 2
        || rings
            .iter()
            .any(|r| r.len() < 3 || r.iter().any(|&v| v >= ctx.flags.hidden_vertices.len()))
        || !density.is_finite()
        || density <= 0.
        || faces.iter().any(|&f| f >= ctx.flags.hidden_faces.len())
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
        let error = SolveError::new_err(format!(
            "The fixed borders have {counts} edges ({edges} total). An all-quad fill requires an even total. Enable Allow Tris to permit a triangle. Show Problem Vertices selects the fixed borders."
        ));
        let vertices = rings.iter().flatten().copied().collect::<BTreeSet<_>>();
        crate::errors::failure(py, &error)?.vertices(py, vertices.into_iter().collect())?;
        return Err(error);
    }
    let budget = Budget::start(seconds);
    faces.sort_unstable();
    faces.dedup();
    // Concurrent searches may be waiting for Python: hold it only to build errors.
    let current = py.detach(|| -> Result<_, Error> {
        ctx.prepare(&budget)?;
        ctx.with_mesh(&ctx.mesh.updated(&initial)?)
    })?;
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
        return Err(SolveError::new_err(message));
    }
    let rows: HashMap<_, _> = rim.iter().enumerate().map(|(i, &v)| (v, i)).collect();
    let chosen: BTreeSet<_> = faces.iter().copied().collect();
    let empty = faces.is_empty();
    let facts = report(py, py.detach(|| current.facts(&chosen, &budget)))?;
    let mut barriers = BTreeSet::new();
    let mut winding = Vec::new();
    let mut tangents = if empty {
        vec![[0.; 3]; rim.len()]
    } else {
        Vec::new()
    };
    for ring in &rings {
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
                return Err(Error::Solve("Both bridge rims must be open.", 0).into());
            }
            for &face in current.linked(e) {
                let f = face as usize;
                if empty || chosen.contains(&f) {
                    let cycle = current.corners(f);
                    let same = cycle
                        .iter()
                        .zip(cycle.iter().cycle().skip(1))
                        .any(|(&x, &y)| x as usize == a && y as usize == b);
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
                    winding.push(if same != empty {
                        (rows[&a], rows[&b])
                    } else {
                        (rows[&b], rows[&a])
                    });
                }
            }
        }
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
    let mut band = Band {
        source: &current.mesh,
        rim: &rim,
        faces: faces.clone(),
        rows: {
            let base = if empty {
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
            } else {
                2. * faces.len() as f64 / rim.len() as f64
            };
            (density * base)
                .round_ties_even()
                .clamp(1., (65536 / rim.len()).max(1) as f64) as usize
        },
        sizes: rings.iter().map(Vec::len).collect(),
        forward,
        winding,
        masks,
        seam: crate::work_queue::Seam::new(axes, crate::reflection::MIRROR_DISTANCE)?,
        exact_rows: requested_rows.is_some(),
        collars: if rings.len() > 2 {
            requested_rows.unwrap_or(1) - 1
        } else {
            0
        },
        pave_target: requested_rows
            .filter(|_| rings.len() > 2)
            .map(|_| faces.len() as f64 * density),
        fields: HashMap::new(),
        paving: None,
        tangents,
    };
    let mut limited = false;
    let mut fitted_rows = requested_rows;
    let layout = if let Some((mask, (boundary, mut points, mut faces))) = copy {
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
            if distance(*p, *q).sqrt() > crate::reflection::MIRROR_DISTANCE {
                return Err(Error::Solve("Reflected band rims do not coincide.", 0).into());
            }
            *p = *q;
        }
        if mask.count_ones() % 2 == 1 {
            for f in &mut faces {
                // Reversing around the same first corner reflects the validated diagonal.
                f[1..].reverse();
            }
        }
        let band = &band;
        py.detach(|| {
            band.project(
                Expanded::mapped(boundary, points, faces),
                None,
                None,
                &budget,
            )
        })?
    } else {
        let reference = if empty {
            band.rows as f64 * rim.len() as f64 / 2. / density
        } else {
            faces.len() as f64
        };
        let target = reference * density;
        let rows = requested_rows.unwrap_or(band.rows);
        let tree = if empty {
            None
        } else {
            Some(py.detach(|| TriangleDistance::from_mesh(&current.mesh, faces.clone(), &budget))?)
        };
        let mut best = None;
        let baseline = std::sync::OnceLock::new();
        let exterior = crate::region_context::untangle::LayoutBoundary {
            source: &current,
            rim: &rim,
            replaced: &chosen,
            baseline: &baseline,
        };
        let flow = if !empty {
            Some(py.detach(|| {
                crate::result_quality::replacement_exterior(
                    &current.mesh,
                    &rings,
                    &faces,
                    &current.flags.hidden_faces,
                    true,
                    &budget,
                )
            })?)
        } else {
            None
        };
        let mut cost = (f64::INFINITY, f64::INFINITY);
        let mut failures = Rejections::default();
        let mut tried_rows = BTreeSet::new();
        let extra = if scan < 0 {
            rows.saturating_sub(2)
        } else if scan > 0 {
            (131072 / rim.len()).saturating_sub(rows + 1)
        } else {
            0
        };
        let mut longest = 0.0_f64;
        let mut levels = vec![rows, rows.saturating_sub(1), rows + 1];
        let mut target_area = 0.;
        if rings.len() > 2 || (count_target && scan == 0) {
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
            target_area = py.detach(|| {
                faces
                    .iter()
                    .map(|&f| {
                        crate::density_inset::newell_area(
                            current
                                .corners(f)
                                .iter()
                                .map(|&v| current.point(v as usize)),
                        )
                    })
                    .map(f64::from)
                    .sum::<f64>()
            }) / target;
        }
        // For two fixed rims, a failed strip at the nominal count is evidence
        // to check nearby strip counts, independent of whether paving could fit.
        let mut strips = count_target && rings.len() == 2 && requested_rows.is_none() && !empty;
        if strips {
            // A source that crosses its retained exterior can require a non-strip layout.
            let contacts = py.detach(|| {
                crate::region_context::untangle::exterior_contacts(&current, &chosen, &[], &budget)
            })?;
            strips = contacts.is_empty();
            let _ = baseline.set(contacts);
        }
        let mut nominal_trials = 0;
        let mut wider_trials = usize::MAX;
        if strips {
            let maximum = 131072 / rim.len();
            let mut seen = BTreeSet::new();
            if scan == 0 {
                levels.retain(|&row| (1..=maximum).contains(&row) && seen.insert(row));
                nominal_trials = levels.len();
            } else {
                levels.clear();
            }
            if scan <= 0 {
                levels.extend((1..=rows).rev().filter(|&row| seen.insert(row)));
            }
            if scan > 0 || scan == 0 && widen {
                if scan == 0 {
                    wider_trials = levels.len();
                }
                levels.extend((rows..=maximum).filter(|&row| seen.insert(row)));
            }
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
        let trace = std::env::var_os("TOPOPATCH_TRACE_FILL_WORKFLOW").is_some();
        if trace {
            eprintln!(
                "band plan rims={:?} nominal_rows={rows} levels={levels:?} strips={strips} target={target:.1}",
                rings.iter().map(Vec::len).collect::<Vec<_>>()
            );
        }
        let mut neighbor_fitted = false;
        let sector_search = allow_sectors && strips && band.masks.is_empty() && sector_rims(&rings);
        'trials: for (trial, h) in levels
            .into_iter()
            .chain(
                (0..if strips { 0 } else { extra })
                    .map(|i| if scan < 0 { rows - 2 - i } else { rows + 2 + i }),
            )
            .take(if requested_rows.is_some() && !alternate {
                1
            } else {
                usize::MAX
            })
            .enumerate()
        {
            if trial >= planned.min(wider_trials) && best.is_some() {
                break;
            }
            if strips
                && best.is_some()
                && (crate::budget::current_refinement().1
                    || neighbor_fitted && crate::budget::refinement_finished(1.))
            {
                limited |= !crate::budget::current_refinement().1;
                break;
            }
            if best.is_some() && budget.remaining().is_some_and(|left| left < 2. * longest) {
                limited = true;
                break;
            }
            if h == 0 || h * rim.len() > 131072 {
                continue;
            }
            band.rows = h;
            tried_rows.insert(h);
            let started = std::time::Instant::now();
            let attempt = if best.is_some() {
                Budget::start(budget.remaining().map(|left| (left - longest / 2.).max(0.)))
            } else {
                budget.clone()
            };
            let outcomes = if sector_search && trial == 0 {
                let seam = band.seam.clone();
                let band = &mut band;
                let (first, second, tree, failures) =
                    (&first, &second, tree.as_ref(), &mut failures);
                let (current, rings, faces) = (&current, &rings, &faces);
                // Strips require a count target on a non-empty source, which builds both.
                let (source, outside) = (
                    tree.expect("sector search has a source index"),
                    flow.as_ref().expect("sector search has exterior flow"),
                );
                let strip: crate::budget::Job<'_, (_, bool)> = Box::new(move |stop| {
                    let fit = band
                        .plan(
                            first.clone(),
                            second.clone(),
                            tree,
                            exterior,
                            stop,
                            failures,
                            false,
                        )
                        .map_err(PyErr::from);
                    (fit, false)
                });
                let sectors: crate::budget::Job<'_, (_, bool)> = Box::new(move |stop| {
                    match Python::attach(|py| {
                        band_sectors::contender(
                            py, current, rings, faces, density, scan, &seam, source, exterior,
                            outside, stop,
                        )
                    }) {
                        Ok((layout, stopped)) => (Ok(layout), stopped),
                        Err(error) => (Err(error), false),
                    }
                });
                // Either fit gives the other the refinement window; both completed fits
                // are scored below and the lower cost wins, the strip on a tie.
                let mut results =
                    crate::budget::together(py, &attempt, vec![strip, sectors], |(fit, _)| {
                        fit.as_ref().is_ok_and(Option::is_some)
                    })
                    .into_iter();
                let (strip, _) = results.next().unwrap();
                let (sectors, stopped) = results.next().unwrap();
                limited |= stopped && !crate::budget::current_refinement().1;
                if trace {
                    let count = |fit: &PyResult<Option<Expanded>>| match fit {
                        Ok(Some(layout)) => layout.input.2.len().to_string(),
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
                    if let Err(error) = result {
                        if error.is_instance_of::<pyo3::exceptions::PyTimeoutError>(py) {
                            limited |= !crate::budget::current_refinement().1;
                        } else if !error.is_instance_of::<SolveError>(py)
                            && !error.is_instance_of::<crate::errors::ReflectionError>(py)
                        {
                            return Err(error.clone_ref(py));
                        }
                    }
                }
                match (strip, sectors) {
                    (Ok(Some(strip)), Ok(Some(sectors))) => {
                        vec![(Ok(Some(strip)), false), (Ok(Some(sectors)), true)]
                    }
                    // A sector failure beside a fitted strip only removes a contender.
                    (Ok(Some(strip)), _) => vec![(Ok(Some(strip)), false)],
                    (_, Ok(Some(sectors))) => vec![(Ok(Some(sectors)), true)],
                    (strip, Err(error))
                        if !error.is_instance_of::<pyo3::exceptions::PyTimeoutError>(py) =>
                    {
                        vec![(strip.and(Err(error)), false)]
                    }
                    (strip, _) => vec![(strip, false)],
                }
            } else {
                let (band, failures, tree) = (&mut band, &mut failures, tree.as_ref());
                let plan = py.detach(|| {
                    band.plan(
                        first.clone(),
                        second.clone(),
                        tree,
                        exterior,
                        &attempt,
                        failures,
                        !strips,
                    )
                });
                vec![(plan.map_err(PyErr::from), false)]
            };
            for (result, from_sectors) in outcomes {
                match result {
                    Ok(Some(layout)) => {
                        let count = layout.input.2.len() as f64;
                        if crate::density_inset::density_distance(count / reference, density, scan)
                            .is_none()
                        {
                            failures.record(
                                "The fitted density was outside the requested direction.",
                                0,
                            );
                            continue;
                        }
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
                        let scored = py.detach(|| -> Result<_, Error> {
                            let geometry = (
                                layout.input.1.iter().map(|p| p.map(f64::from)).collect(),
                                layout.input.2.clone(),
                            );
                            let empty_exterior = Default::default();
                            let (outside, exterior_faces, ports) =
                                flow.as_ref().unwrap_or(&empty_exterior);
                            let quality = crate::flow::evaluate(
                                &geometry,
                                outside,
                                exterior_faces,
                                ports,
                                &|| budget.check(),
                            )?;
                            let mut miss = if count_target {
                                crate::fill_score::density_miss(count, target)
                            } else {
                                0.
                            };
                            let mut variation = 0.;
                            if target_area > 0. && scan == 0 && count_target {
                                let (mut total, mut signed, mut spread) = (0., 0., 0.);
                                for f in &layout.input.2 {
                                    let a = f64::from(crate::density_inset::newell_area(
                                        f.iter().map(|&v| layout.input.1[v]),
                                    ));
                                    if a > 0. {
                                        let delta = (target_area / a).ln();
                                        total += a;
                                        signed += a * delta;
                                        spread += a * delta.abs();
                                    }
                                }
                                if total > 0. {
                                    miss =
                                        crate::fill_score::density_miss((signed / total).exp(), 1.);
                                    variation = spread / total;
                                }
                            }
                            let source = (!empty && budget.surface_cost(1.) > 0.)
                                .then(|| {
                                    crate::disk_input::RowSource::for_faces(
                                        &current, &chosen, &budget,
                                    )
                                })
                                .transpose()?;
                            let rated = crate::disk_input::RowSource::weighted(
                                source.as_deref(),
                                &layout,
                                faces.len(),
                                &quality,
                                &budget,
                                origin,
                                target,
                                miss,
                                0.25 * variation,
                            )?;
                            Ok(((miss, rated.key()[1]), rated))
                        });
                        let summary = scored.as_ref().map(|v| v.0);
                        if trace {
                            eprintln!(
                                "band trial rows={h} sectors={from_sectors} count={count} target={target:.1} score={summary:?} best={cost:?}"
                            );
                        }
                        match scored {
                            Ok((score, rated)) if score < cost => {
                                cost = score;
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
                    Ok(None) => (),
                    Err(error) if alternate && error.is_instance_of::<SolveError>(py) => {
                        failures.python(py, &error)?;
                    }
                    Err(e) if e.is_instance_of::<pyo3::exceptions::PyTimeoutError>(py) => {
                        if best.is_some() {
                            limited = true;
                            break 'trials;
                        }
                        let mut details = band_attempts(&rings, &tried_rows);
                        if let Some(rejected) = failures.details() {
                            details.push('\n');
                            details.push_str(&rejected);
                        }
                        crate::errors::failure(py, &e)?.diagnostic = Some(details);
                        return Err(e);
                    }
                    Err(e) => return Err(e),
                }
            }
            longest = longest.max(started.elapsed().as_secs_f64());
        }
        best.ok_or_else(|| {
            let message = format!(
                "Topopatch found no fill that joins all {}",
                band_attempts(&rings, &tried_rows)
            );
            let error = crate::errors::tagged(py, SolveError::new_err(message), failures.reasons);
            if let Some(details) = failures.details() {
                crate::errors::failure(py, &error)
                    .expect("exception attributes")
                    .diagnostic = Some(details);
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
        record: (rim, faces, edges, vertices, counts),
        limited,
        fitted_rows,
    })
}

/// The source footprint a fill of the band between `rings` replaces: its rim, sorted
/// faces, interior edges and vertices, and each rim edge with its face count.
pub(crate) fn source_record(
    ctx: &RegionContext,
    rings: &[Vec<usize>],
    faces: &[usize],
    budget: &Budget,
) -> Result<crate::circle_finish::SourceRecord, crate::region_context::Problem> {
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
    Ok((rim, chosen.into_iter().collect(), edges, vertices, counts))
}

#[cfg(test)]
#[path = "../../tests/native_band_build.rs"]
mod tests;
