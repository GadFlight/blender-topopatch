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
use std::collections::{BTreeSet, HashMap, HashSet};

#[path = "band_rows.rs"]
mod band_rows;

#[pyclass(frozen)]
pub(crate) struct BandPlan {
    pub(crate) layout: Expanded,
    pub(crate) record: crate::circle_finish::SourceRecord,
    #[pyo3(get)]
    pub(crate) limited: bool,
}
#[pymethods]
impl BandPlan {
    fn layout(&self) -> Expanded {
        self.layout.clone()
    }
    fn source_record(&self) -> crate::circle_finish::SourceRecord {
        self.record.clone()
    }
}
struct Band<'a> {
    source: &'a MeshInput,
    rim: &'a [usize],
    faces: Vec<usize>,
    rows: usize,
    forward: bool,
    winding: Vec<(usize, usize)>,
    masks: Vec<u8>,
    tangents: Vec<Point>,
    charts: HashMap<(Vec<usize>, Vec<usize>), crate::band_chart::Chart>,
}
/// The two other ways to divide a six-edge boundary into two quads.
pub(crate) fn quad_edge_rotations(
    face: &[usize],
    other: &[usize],
    j: usize,
) -> Option<[[Vec<usize>; 2]; 2]> {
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
    Some([1, 2].map(|r| {
        let v = |n: usize| ring[(r + n) % 6];
        [vec![v(0), v(1), v(2), v(3)], vec![v(3), v(4), v(5), v(0)]]
    }))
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
            edits.push((
                (step + phase + sector) % height,
                sign,
                (phase + sector) % (wide - span + 1),
                span,
            ));
        }
        // The phase can wrap a later step onto an earlier row, where the wide side is
        // narrower than that step assumed. Keep each run inside the row it lands on.
        let mut order: Vec<_> = (0..edits.len()).collect();
        order.sort_by_key(|&e| edits[e].0);
        for (position, e) in order.into_iter().enumerate() {
            let wide = wider(position);
            edits[e].3 = edits[e].3.min(wide);
            edits[e].2 = edits[e].2.min(wide - edits[e].3);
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
    fn rebuild_rows(
        &self,
        target: Option<f64>,
        scan: i32,
        tree: Option<&TriangleDistance>,
        budget: &Budget,
    ) -> Result<Option<Expanded>, Error> {
        let mut vertices = self.rim.to_vec();
        let fixed: BTreeSet<_> = self.rim.iter().copied().collect();
        let inside: BTreeSet<_> = self
            .faces
            .iter()
            .flat_map(|&f| self.source.topology.face_vertices(f))
            .map(|&v| v as usize)
            .filter(|v| !fixed.contains(v))
            .collect();
        vertices.extend(inside);
        let local: HashMap<_, _> = vertices.iter().enumerate().map(|(i, &v)| (v, i)).collect();
        let points: Vec<_> = vertices.iter().map(|&v| self.source.point(v)).collect();
        let polygons: Vec<_> = self
            .faces
            .iter()
            .map(|&f| {
                self.source
                    .topology
                    .face_vertices(f)
                    .iter()
                    .map(|&v| local[&(v as usize)])
                    .collect()
            })
            .collect();
        band_rows::rebuild(self.rim.len(), &points, &polygons, target, scan, budget)?
            .map(|layout| self.project(layout, None, tree, budget))
            .transpose()
    }
    fn construct(
        &self,
        boundary: &[Point],
        first: &[usize],
        second: &[usize],
        phase: usize,
        chart: Option<&crate::band_chart::Chart>,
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
                points.push(if let Some(c) = chart {
                    c.sample((1. - v) * lo + v * hi, v, budget)?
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
    fn construct_reflected(
        &mut self,
        py: Python<'_>,
        boundary: &[Point],
        sides: &ReflectedSides,
        phase: usize,
        tree: Option<&TriangleDistance>,
        budget: &Budget,
    ) -> PyResult<(Expanded, Vec<usize>)> {
        let axis = sides.axis;
        let lower = &sides.lower;
        let upper = &sides.upper;
        let width = lower.len() - 1;
        let rim_end = upper.len() - 1;
        // Move the last template interval onto the seam when the two half-rims
        // have opposite parity. This adds a seam segment without splitting a rim.
        let end = rim_end + width.abs_diff(rim_end) % 2;
        let (uv, faces, height) = sectors(width, end, self.rows, phase, false, budget)?;
        let key = (lower.clone(), upper.clone());
        if !self.faces.is_empty() && !self.charts.contains_key(&key) {
            let chart = crate::band_chart::prepare(
                self.source,
                py,
                &self.faces,
                lower,
                upper,
                self.rim,
                Some(axis),
                budget,
            )?;
            self.charts.insert(key.clone(), chart);
        }
        let chart = self.charts.get(&key);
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
                let mut p = if let Some(chart) = chart {
                    chart.sample(u, v, budget)?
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
                    return Err(Error::Solve("The two sides of a fixed border have different vertex spacing across the mirror plane.", 0).into());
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
                )
                .into());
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
        if folded_corner.is_some() {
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
        faces.extend(
            half.iter()
                .map(|f| f.iter().rev().map(|v| mirrored[v]).collect()),
        );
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
                "The band bridge could not preserve consistent face winding at both fixed borders.",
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
                "The replacement still contains a folded face between the two borders.",
                0,
            ));
        };
        if !crate::band_intersection::valid(&points, &cycles, budget)? {
            return Err(Error::Solve(
                "The band intersects itself between its fixed rims.",
                0,
            ));
        }
        Ok(Expanded::mapped(*count, points, cycles))
    }
    #[allow(clippy::too_many_arguments)]
    fn plan(
        &mut self,
        py: Python<'_>,
        first: Vec<Point>,
        second: Vec<Point>,
        tree: Option<&TriangleDistance>,
        exterior: crate::region_context::untangle::LayoutBoundary<'_>,
        budget: &Budget,
        failures: &mut BTreeSet<String>,
    ) -> PyResult<Option<Expanded>> {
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
        for (_, reverse, offset) in candidates.into_iter().take(if different { 8 } else { 1 }) {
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
                        if !seen.insert((sides.lower.clone(), sides.upper.clone())) {
                            continue;
                        }
                        Some(sides)
                    }
                    Err(error @ Error::Solve(..)) => {
                        failures.insert(error.to_string());
                        continue;
                    }
                    Err(error) => return Err(error.into()),
                }
            };
            for phase in 0..if different {
                4
            } else if tree.is_some() {
                2
            } else {
                1
            } {
                let candidate = if let Some(sides) = &sides {
                    self.construct_reflected(py, &points, sides, phase, tree, budget)
                        .map(|(layout, map)| (layout, Some(map)))
                } else {
                    let key = (first.clone(), second.clone());
                    if phase > 0 && tree.is_some() && !self.charts.contains_key(&key) {
                        match crate::band_chart::prepare(
                            self.source,
                            py,
                            &self.faces,
                            &first,
                            &second,
                            self.rim,
                            None,
                            budget,
                        ) {
                            Ok(chart) => {
                                self.charts.insert(key.clone(), chart);
                            }
                            Err(e) if e.is_instance_of::<SolveError>(py) => {
                                failures.insert(e.value(py).to_string());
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
                        self.charts.get(&key),
                        budget,
                    )
                    .map(|layout| (layout, None))
                    .map_err(PyErr::from)
                };
                let result = candidate.and_then(|(layout, map)| {
                    py.detach(|| {
                        let layout = self.project(layout, map, tree, budget)?;
                        if !exterior.clear(&layout.input.1, &layout.input.2, budget)? {
                            return Err(Error::Solve(
                                "The band would worsen a crossing with an unselected face.",
                                0,
                            ));
                        }
                        Ok(layout)
                    })
                    .map_err(PyErr::from)
                });
                match result {
                    Ok(result) => return Ok(Some(result)),
                    Err(error) if error.is_instance_of::<SolveError>(py) => {
                        failures.insert(error.value(py).to_string());
                    }
                    Err(error) => return Err(error),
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
    seconds: Option<f64>,
) -> PyResult<BandPlan> {
    if !crate::budget::valid_seconds(seconds)
        || rings.len() != 2
        || rings
            .iter()
            .any(|r| r.len() < 3 || r.iter().any(|&v| v >= ctx.flags.hidden_vertices.len()))
        || !density.is_finite()
        || density <= 0.
        || faces.iter().any(|&f| f >= ctx.flags.hidden_faces.len())
    {
        return Err(Error::Invalid("Invalid protected band input").into());
    }
    if !(rings[0].len() + rings[1].len()).is_multiple_of(2) && !allow_tris {
        return Err(Error::Solve("The protected band has one odd-count border and one even-count border. An all-quad fill cannot keep both borders unchanged. Enable Tris to bridge these rims with one triangle.", 0).into());
    }
    let budget = Budget::start(seconds);
    ctx.prepare(&budget)?;
    faces.sort_unstable();
    faces.dedup();
    let current = ctx.with_mesh(&ctx.mesh.updated(&initial)?)?;
    let rim: Vec<_> = rings.iter().flatten().copied().collect();
    let rows: HashMap<_, _> = rim.iter().enumerate().map(|(i, &v)| (v, i)).collect();
    let chosen: BTreeSet<_> = faces.iter().copied().collect();
    let empty = faces.is_empty();
    let facts = report(py, current.facts(&chosen, &budget))?;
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
    let second: Vec<Point> = rings[1].iter().map(|&v| current.point(v)).collect();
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
        forward,
        winding,
        masks,
        charts: HashMap::new(),
        tangents,
    };
    let mut limited = false;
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
                f.reverse();
            }
        }
        band.project(
            Expanded::mapped(boundary, points, faces),
            None,
            None,
            &budget,
        )?
    } else {
        let reference = if empty {
            band.rows as f64 * rim.len() as f64 / 2. / density
        } else {
            faces.len() as f64
        };
        let target = reference * density;
        let rows = band.rows;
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
        let mut cost = f64::INFINITY;
        let mut failures = BTreeSet::new();
        let extra = if scan < 0 {
            rows.saturating_sub(2)
        } else if scan > 0 {
            (131072 / rim.len()).saturating_sub(rows + 1)
        } else {
            0
        };
        let mut longest = 0.0_f64;
        for (trial, h) in [rows, rows.saturating_sub(1), rows + 1]
            .into_iter()
            .chain((0..extra).map(|i| if scan < 0 { rows - 2 - i } else { rows + 2 + i }))
            .enumerate()
        {
            if trial >= 3 && best.is_some() {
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
            let started = std::time::Instant::now();
            let attempt = if best.is_some() {
                Budget::start(budget.remaining().map(|left| (left - longest / 2.).max(0.)))
            } else {
                budget.clone()
            };
            match band.plan(
                py,
                first.clone(),
                second.clone(),
                tree.as_ref(),
                exterior,
                &attempt,
                &mut failures,
            ) {
                Ok(Some(layout)) => {
                    let count = layout.input.2.len() as f64;
                    if crate::density_inset::density_distance(count / reference, density, scan)
                        .is_none()
                    {
                        continue;
                    }
                    let mut score = (count / target).ln().abs();
                    if !count_target && scan == 0 {
                        let mut penalty = 0.;
                        for f in &layout.input.2 {
                            let (mut lo, mut hi) = (f64::INFINITY, 0f64);
                            for (&a, &b) in f.iter().zip(f.iter().cycle().skip(1)) {
                                let len = distance(layout.input.1[a], layout.input.1[b]);
                                lo = lo.min(len);
                                hi = hi.max(len);
                            }
                            penalty += (hi / lo.max(1e-30)).ln();
                            if let Some(tree) = &tree {
                                let center =
                                    crate::vector::mean(f.iter().map(|&v| layout.input.1[v]));
                                let (near, _, _) = tree.nearest(center, &budget)?;
                                penalty += 4. * (distance(center, near) / lo.max(1e-30)).sqrt();
                            }
                        }
                        score += 0.08 * penalty / count;
                    }
                    if score < cost {
                        cost = score;
                        best = Some(layout);
                    }
                }
                Ok(None) => {
                    if trial == 0 && !empty && band.masks.is_empty() {
                        let requested =
                            (count_target || density != 1. || scan != 0).then_some(target);
                        match py.detach(|| {
                            let layout =
                                band.rebuild_rows(requested, scan, tree.as_ref(), &budget)?;
                            if let Some(layout) = &layout
                                && !exterior.clear(&layout.input.1, &layout.input.2, &budget)?
                            {
                                return Err(Error::Solve(
                                    "The band would worsen a crossing with an unselected face.",
                                    0,
                                ));
                            }
                            Ok(layout)
                        }) {
                            Ok(Some(layout))
                                if crate::density_inset::density_distance(
                                    layout.input.2.len() as f64 / reference,
                                    density,
                                    scan,
                                )
                                .is_some() =>
                            {
                                best = Some(layout);
                                break;
                            }
                            Ok(_) => (),
                            Err(error @ Error::Solve(..)) => {
                                failures.insert(error.to_string());
                            }
                            Err(e) => return Err(e.into()),
                        }
                    }
                }
                Err(e)
                    if best.is_some()
                        && e.is_instance_of::<pyo3::exceptions::PyTimeoutError>(py) =>
                {
                    limited = true;
                    break;
                }
                Err(e) => return Err(e),
            }
            longest = longest.max(started.elapsed().as_secs_f64());
        }
        best.ok_or_else(|| {
            let detail = failures.into_iter().collect::<Vec<_>>().join(" ");
            SolveError::new_err(
                format!("No tested strip between the fixed borders passed its checks. {detail}")
                    .trim_end()
                    .to_owned(),
            )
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
    })
}

#[cfg(test)]
#[path = "../../tests/native_band_build.rs"]
mod tests;
