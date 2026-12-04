//! Disk coordinates and locally validated source correspondence for ordinary layout planning.
use crate::vector::{cross, dot, orient, sub};
use crate::{Point, Point64, budget::Budget, errors::Error, mesh_input::MeshInput};
use pyo3::prelude::*;
use std::collections::{BTreeSet, HashMap};
use std::{ops::Deref, sync::Arc};

pub(crate) type Geometry = (Vec<Point>, Vec<Vec<usize>>);

pub(crate) fn harmonic(
    points: &mut [Point64],
    boundary: usize,
    faces: &[Vec<usize>],
    physical: Option<&[Point]>,
    budget: &Budget,
) -> Result<(), Error> {
    let mut neighbors = vec![BTreeSet::new(); points.len()];
    for face in faces {
        for i in 0..face.len() {
            let (a, b) = (face[i], face[(i + 1) % face.len()]);
            neighbors[a].insert(b);
            neighbors[b].insert(a);
        }
    }
    let mut diagonal = Vec::new();
    let mut adjacent = Vec::new();
    let mut rhs = Vec::new();
    for (i, row) in neighbors.iter().enumerate().skip(boundary) {
        budget.check()?;
        if row.is_empty() {
            return Err(Error::Solve("The surface contains an isolated vertex.", 0));
        }
        let mut sum = 0.;
        let mut interior = Vec::new();
        let mut value = [0.; 3];
        for &v in row {
            let weight = if let Some(source) = physical {
                let length_squared: f64 = (0..3)
                    .map(|axis| (f64::from(source[v][axis]) - f64::from(source[i][axis])).powi(2))
                    .sum();
                if length_squared == 0. {
                    return Err(Error::Solve(
                        "Two connected source vertices have identical positions.",
                        0,
                    ));
                }
                length_squared.recip()
            } else {
                1.
            };
            sum += weight;
            if v >= boundary {
                interior.push((v - boundary, weight));
            } else {
                for (axis, entry) in value.iter_mut().enumerate() {
                    *entry += weight * points[v][axis];
                }
            }
        }
        diagonal.push(sum);
        adjacent.push(interior);
        rhs.push(value);
    }
    if points.len() > boundary {
        let solved = crate::diffusion::solve_checked(
            &diagonal,
            &adjacent,
            &rhs,
            1e-8,
            budget.remaining(),
            &|| budget.check(),
        )?;
        points[boundary..].copy_from_slice(&solved);
    }
    Ok(())
}

#[pyclass(frozen, from_py_object)]
#[derive(Clone)]
pub(crate) struct Chart {
    domain: Arc<Domain>,
    boundary: usize,
    fixed: Option<Arc<FixedBoundary>>,
    /// Applied to every validated mapping, so each consumer of the chart honors the rule.
    seam: crate::work_queue::Seam,
}
#[derive(Clone)]
struct FixedBoundary {
    raw: Vec<Point>,
    physical: Vec<Point>,
    strength: f32,
}
pub(crate) struct Domain {
    normal: Point,
    center: Point,
    rows: Vec<usize>,
    source_keys: std::sync::OnceLock<std::collections::HashSet<i64>>,
    masks: Vec<u8>,
    working_masks: Vec<u8>,
    source: Vec<Point>,
    uv: Vec<Point64>,
    triangles: Vec<Vec<usize>>,
    bins: Vec<Vec<usize>>,
    broad: Vec<(usize, usize, usize)>,
    size: usize,
    rim_rows: HashMap<[u32; 3], usize>,
}
impl Deref for Chart {
    type Target = Domain;
    fn deref(&self) -> &Domain {
        &self.domain
    }
}
impl Chart {
    pub(crate) fn map_expansion(
        &self,
        candidate: &crate::work_queue::Expanded,
        strength: f32,
        budget: &Budget,
    ) -> Result<Option<crate::work_queue::Expanded>, Error> {
        if candidate.input.0 != self.boundary
            || !self.matches_boundary(&candidate.input.1[..candidate.input.0])
        {
            return Err(Error::Invalid(
                "Candidate belongs to another surface boundary",
            ));
        }
        self.project_checked(&candidate.input.1, &candidate.input.2, strength, budget)
            .map(|p| {
                p.map(|(points, faces)| {
                    crate::work_queue::Expanded::mapped(self.boundary, points, faces)
                })
            })
    }

    pub(crate) fn working_key(&self, key: i64) -> bool {
        key < 0
            || self
                .source_keys
                .get_or_init(|| self.rows.iter().map(|&v| v as i64).collect())
                .contains(&key)
    }
    pub(crate) fn working_positions(&self) -> HashMap<i64, (f64, f64, f64)> {
        self.rows
            .iter()
            .zip(&self.uv)
            .map(|(&v, p)| {
                let p = p.map(|x| f64::from(x as f32));
                (v as i64, (p[0], p[1], p[2]))
            })
            .collect()
    }
}
impl Domain {
    fn index_triangles(&mut self, budget: &Budget) -> Result<(), Error> {
        self.bins.iter_mut().for_each(Vec::clear);
        self.broad.clear();
        for (index, tri) in self.triangles.iter().enumerate() {
            budget.check()?;
            let lo = std::array::from_fn(|axis| {
                tri.iter()
                    .map(|&v| self.uv[v][axis])
                    .fold(f64::INFINITY, f64::min)
            });
            let hi = std::array::from_fn(|axis| {
                tri.iter()
                    .map(|&v| self.uv[v][axis])
                    .fold(f64::NEG_INFINITY, f64::max)
            });
            let (a, b) = (self.bucket(lo), self.bucket(hi));
            let cells = (b / self.size - a / self.size + 1) * (b % self.size - a % self.size + 1);
            if cells > 16 {
                self.broad.push((index, a, b));
                continue;
            }
            for y in a / self.size..=b / self.size {
                for x in a % self.size..=b % self.size {
                    self.bins[y * self.size + x].push(index);
                }
            }
        }
        Ok(())
    }

    fn candidates(&self, p: Point64) -> impl Iterator<Item = usize> + '_ {
        let cell = self.bucket(p);
        let (x, y) = (cell % self.size, cell / self.size);
        let mut local = self.bins[cell].iter().copied().peekable();
        // Keep the former cell membership and triangle order, including shared-edge
        // ties. Broad triangles are stored once rather than copied into every cell.
        let mut broad = self
            .broad
            .iter()
            .filter_map(move |&(index, a, b)| {
                (x >= a % self.size
                    && x <= b % self.size
                    && y >= a / self.size
                    && y <= b / self.size)
                    .then_some(index)
            })
            .peekable();
        std::iter::from_fn(move || match (local.peek(), broad.peek()) {
            (Some(a), Some(b)) if a < b => local.next(),
            (Some(_), Some(_)) => broad.next(),
            (Some(_), None) => local.next(),
            (None, Some(_)) => broad.next(),
            (None, None) => None,
        })
    }

    fn bucket(&self, p: Point64) -> usize {
        let axis = |v: f64| {
            (((v + 1.) * 0.5 * self.size as f64).floor() as isize).clamp(0, self.size as isize - 1)
                as usize
        };
        axis(p[1]) * self.size + axis(p[0])
    }
}
impl Chart {
    fn fixed_points(&self) -> &[Point] {
        self.fixed
            .as_ref()
            .map_or_else(|| &self.source[..self.boundary], |f| &f.physical)
    }
    pub(crate) fn metric_sample(
        &self,
        p: Point,
        strength: f32,
    ) -> Result<Option<(Point, Point)>, Error> {
        let row = self
            .rim_rows
            .get(&p.map(|v| if v == 0. { 0 } else { v.to_bits() }))
            .copied();
        let sampled = self.sample_optional(p.map(f64::from))?;
        let (mut point, normal) = match (sampled, row) {
            (Some(value), _) => value,
            (None, Some(i)) => {
                // Rounded fixed rim coordinates can fall just outside a very thin UV
                // triangle. Their correspondence is exact, not a failed ray search.
                let mut normal = [0.; 3];
                for f in self.triangles.iter().filter(|f| f.contains(&i)) {
                    let n = cross(
                        sub(self.source[f[1]], self.source[f[0]]),
                        sub(self.source[f[2]], self.source[f[0]]),
                    );
                    for k in 0..3 {
                        normal[k] += n[k];
                    }
                }
                (self.source[i], crate::vector::mathutils_normalized(normal))
            }
            (None, None) => return Ok(None),
        };
        // The fixed rim is never flattened by projection, including partial projection.
        if let Some(i) = row {
            point = self.source[i];
        } else {
            let height = dot(sub(point, self.center), self.normal) * (1. - strength);
            for (axis, value) in point.iter_mut().enumerate() {
                *value -= self.normal[axis] * height;
            }
        }
        Ok(Some((point, normal)))
    }
    pub(crate) fn matches_boundary(&self, ring: &[Point]) -> bool {
        ring.len() == self.boundary
            && self.fixed.as_ref().map_or_else(
                || {
                    ring.iter()
                        .zip(&self.uv)
                        .all(|(p, uv)| *p == uv.map(|v| v as f32))
                },
                |f| ring == f.raw,
            )
    }
    pub(crate) fn pullback(
        &self,
        p: Point,
        delta: Point,
        strength: f32,
    ) -> Result<Option<Point>, Error> {
        let p = p.map(f64::from);
        let xy = |p: Point64| [p[0], p[1]];
        for index in self.candidates(p) {
            let f = &self.triangles[index];
            let (a, b, c) = (self.uv[f[0]], self.uv[f[1]], self.uv[f[2]]);
            let area = orient(xy(a), xy(b), xy(c));
            let u = orient(xy(a), xy(p), xy(c)) / area;
            let v = orient(xy(a), xy(b), xy(p)) / area;
            if u < -1e-6 || v < -1e-6 || u + v > 1. + 1e-6 {
                continue;
            }
            let tangent = |v: Point| {
                let height = dot(v, self.normal) * (1. - strength);
                std::array::from_fn(|i| f64::from(v[i] - self.normal[i] * height))
            };
            let e = tangent(sub(self.source[f[1]], self.source[f[0]]));
            let g = tangent(sub(self.source[f[2]], self.source[f[0]]));
            let delta = delta.map(f64::from);
            let (ee, eg, gg) = (dot(e, e), dot(e, g), dot(g, g));
            let determinant = ee * gg - eg * eg;
            if determinant <= 1e-30 * ee.max(gg).powi(2) {
                return Ok(None);
            }
            let (de, dg) = (dot(delta, e), dot(delta, g));
            let (u, v) = (
                (de * gg - dg * eg) / determinant,
                (dg * ee - de * eg) / determinant,
            );
            return Ok(Some(std::array::from_fn(|i| {
                ((b[i] - a[i]) * u + (c[i] - a[i]) * v) as f32
            })));
        }
        Ok(None)
    }
    pub(crate) fn sample_optional(&self, p: Point64) -> Result<Option<(Point, Point)>, Error> {
        for index in self.candidates(p) {
            let face = &self.triangles[index];
            let (a, b, c) = (self.uv[face[0]], self.uv[face[1]], self.uv[face[2]]);
            let xy = |p: Point64| [p[0], p[1]];
            let area = orient(xy(a), xy(b), xy(c));
            let u = orient(xy(a), xy(p), xy(c)) / area;
            let v = orient(xy(a), xy(b), xy(p)) / area;
            if u >= -1e-6 && v >= -1e-6 && u + v <= 1. + 1e-6 {
                let (a, b, c) = (
                    self.source[face[0]],
                    self.source[face[1]],
                    self.source[face[2]],
                );
                let normal = cross(sub(b, a), sub(c, a));
                let length = dot(normal, normal).sqrt();
                if length == 0. {
                    return Err(Error::Solve("A source triangle has zero area.", 0));
                }
                return Ok(Some((
                    std::array::from_fn(|i| {
                        f64::from(a[i]) * (1. - u - v) + f64::from(b[i]) * u + f64::from(c[i]) * v
                    })
                    .map(|v| v as f32),
                    normal.map(|v| v / length),
                )));
            }
        }
        Ok(None)
    }
}

/// Whether the border turns against `normal` anywhere in the working plane.
pub(crate) fn concave_border(co: &dyn Fn(usize) -> Point, ring: &[usize], normal: Point) -> bool {
    (0..ring.len()).any(|i| {
        let a = sub(co(ring[i]), co(ring[(i + ring.len() - 1) % ring.len()]));
        let b = sub(co(ring[(i + 1) % ring.len()]), co(ring[i]));
        dot(cross(a, b), normal) < -1e-6 * (dot(a, a) * dot(b, b)).sqrt()
    })
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn prepare(
    mesh: &MeshInput,
    ring: &[usize],
    faces: &[usize],
    normal: Point,
    masks: &[u8],
    moved: &HashMap<usize, Point>,
    concave_chart: bool,
    seconds: Option<f64>,
) -> Result<Option<Chart>, Error> {
    let top = &mesh.topology;
    if !crate::budget::valid_seconds(seconds)
        || ring.len() < 3
        || ring.iter().any(|&v| v >= mesh.positions.len() / 3)
        || moved
            .iter()
            .any(|(&v, p)| v >= mesh.positions.len() / 3 || p.iter().any(|v| !v.is_finite()))
        || faces
            .iter()
            .any(|&f| f >= top.offsets.len().saturating_sub(1))
        || normal.iter().any(|v| !v.is_finite())
        || dot(normal, normal) <= 0.
        || masks.iter().any(|&mask| !(1..=7).contains(&mask))
        || masks.iter().copied().collect::<BTreeSet<_>>().len() != masks.len()
        || ring.iter().copied().collect::<BTreeSet<_>>().len() != ring.len()
    {
        return Err(Error::Invalid("Invalid surface layout input"));
    }
    let budget = Budget::start(seconds);
    budget.check()?;
    let co = |v: usize| moved.get(&v).copied().unwrap_or_else(|| mesh.point(v));
    let mut all = BTreeSet::new();
    let mut polygons = Vec::new();
    let mut source_faces = Vec::new();
    let mut wraps = false;
    for &face in faces {
        budget.check()?;
        let polygon: Vec<_> = top
            .face_vertices(face)
            .iter()
            .map(|&v| v as usize)
            .collect();
        all.extend(polygon.iter().copied());
        let positions: Vec<_> = polygon.iter().map(|&v| co(v)).collect();
        if positions.iter().flatten().any(|v| !v.is_finite()) {
            return Err(Error::Invalid("Nonfinite surface coordinates"));
        }
        let mut has_area = false;
        for tri in crate::tessellation::polygon(&positions) {
            let [a, b, c] = tri.map(|i| positions[i]);
            let area = cross(
                sub(b.map(f64::from), a.map(f64::from)),
                sub(c.map(f64::from), a.map(f64::from)),
            );
            has_area |= area != [0.; 3];
            wraps |= dot(cross(sub(b, a), sub(c, a)), normal) <= 0.;
            polygons.push(tri.map(|i| polygon[i]).to_vec());
        }
        if !has_area {
            return Err(Error::Solve(
                "A face in this patch has zero surface area.",
                0,
            ));
        }
        source_faces.push(polygon);
    }
    // A concave working-plane border can invalidate symmetric rectangular fits even when
    // every source face points forward. Planning tries the working plane first, which keeps
    // the outline's corners, and requests this convex chart (`concave_chart`) only after
    // that plane refuses (batch_region_plan.plan).
    let concave = concave_chart && concave_border(&co, ring, normal);
    if !wraps && !concave {
        return Ok(None);
    }
    let boundary = ring.len();
    let mut rows = ring.to_vec();
    for &v in ring {
        all.remove(&v);
    }
    rows.extend(all);
    let indices: HashMap<_, _> = rows.iter().enumerate().map(|(i, &v)| (v, i)).collect();
    let triangles: Vec<Vec<usize>> = polygons
        .iter()
        .map(|f| f.iter().map(|v| indices[v]).collect())
        .collect();
    let source: Vec<_> = rows.iter().map(|&v| co(v)).collect();
    let lengths: Vec<_> = (0..boundary)
        .map(|i| {
            let d = sub(source[(i + 1) % boundary], source[i]);
            f64::from(dot(d, d).sqrt())
        })
        .collect();
    let perimeter: f64 = lengths.iter().sum();
    if perimeter <= 0. {
        return Err(Error::Solve("The surface boundary has zero length.", 0));
    }
    let mut uv = vec![[0.; 3]; rows.len()];
    let mut angle: f64 = 0.;
    let uniform_rim = lengths
        .iter()
        .any(|&s| s / perimeter * std::f64::consts::TAU < f64::from(f32::EPSILON));
    for i in 0..boundary {
        uv[i] = [angle.cos(), angle.sin(), 0.];
        angle += if uniform_rim {
            1. / boundary as f64
        } else {
            lengths[i] / perimeter
        } * std::f64::consts::TAU;
    }
    // Interior solves cannot open a triangle whose three stations are fixed.
    let xy = |v: usize| [f64::from(uv[v][0] as f32), f64::from(uv[v][1] as f32)];
    if !uniform_rim
        && triangles.iter().any(|t| {
            t.iter().all(|&v| v < boundary) && orient(xy(t[0]), xy(t[1]), xy(t[2])).abs() <= 1e-12
        })
    {
        for (i, p) in uv[..boundary].iter_mut().enumerate() {
            let angle = std::f64::consts::TAU * i as f64 / boundary as f64;
            *p = [angle.cos(), angle.sin(), 0.];
        }
    }
    let source_faces: Vec<Vec<usize>> = source_faces
        .iter()
        .map(|f| f.iter().map(|v| indices[v]).collect())
        .collect();
    harmonic(&mut uv, boundary, &source_faces, None, &budget)?;
    let size = (triangles.len() as f64).sqrt().ceil().clamp(4., 128.) as usize;
    let center = std::array::from_fn(|axis| {
        source[..boundary].iter().map(|p| p[axis]).sum::<f32>() / boundary as f32
    });
    let mut chart = Domain {
        normal,
        center,
        rows,
        masks: masks.to_vec(),
        working_masks: Vec::new(),
        source,
        uv,
        triangles,
        bins: vec![Vec::new(); size * size],
        broad: Vec::new(),
        size,
        rim_rows: HashMap::new(),
        source_keys: std::sync::OnceLock::new(),
    };
    // Align chart reflections with coordinate axes so the ordinary planner's
    // symmetry checks apply without a surface-specific layout generator.
    let mut reflected_rows = Vec::with_capacity(masks.len());
    for &mask in masks {
        let target = std::array::from_fn(|axis| {
            chart.source[0][axis] * if mask & (1 << axis) == 0 { 1. } else { -1. }
        });
        let row = chart.source[..boundary]
            .iter()
            .position(|&p| dot(sub(p, target), sub(p, target)) < 1e-10)
            .ok_or(Error::Solve(
                "The surface boundary has no reflected correspondence.",
                0,
            ))?;
        reflected_rows.push((mask, row));
    }
    if let Some(&(_, row)) = reflected_rows
        .iter()
        .find(|(mask, _)| mask.count_ones() % 2 == 1)
    {
        let angle = (std::f64::consts::PI - chart.uv[row][1].atan2(chart.uv[row][0])) * 0.5;
        let (s, c) = angle.sin_cos();
        for p in &mut chart.uv {
            *p = [c * p[0] - s * p[1], s * p[0] + c * p[1], 0.];
        }
    }
    let mut diagonals_added = false;
    let mut triangulated = false;
    let mut weighted = false;
    let mut source_faces = source_faces;
    loop {
        // These coordinates also drive float32 planning and queries into the locator.
        for p in &mut chart.uv {
            *p = p.map(|x| f64::from(x as f32));
        }
        let mut valid = true;
        for tri in &chart.triangles {
            budget.check()?;
            let xy = |v: usize| [chart.uv[v][0], chart.uv[v][1]];
            if orient(xy(tri[0]), xy(tri[1]), xy(tri[2])) <= 1e-12 {
                valid = false;
                break;
            }
        }
        if valid {
            break;
        }
        if !diagonals_added && source_faces.iter().any(|face| face.len() == 4) {
            let diagonals: Vec<_> = source_faces
                .iter()
                .filter(|f| f.len() == 4)
                .flat_map(|f| [vec![f[0], f[2]], vec![f[1], f[3]]])
                .collect();
            source_faces.extend(diagonals);
            harmonic(&mut chart.uv, boundary, &source_faces, None, &budget)?;
            diagonals_added = true;
        } else if !triangulated {
            harmonic(&mut chart.uv, boundary, &chart.triangles, None, &budget)?;
            triangulated = true;
        } else if !weighted {
            harmonic(
                &mut chart.uv,
                boundary,
                &chart.triangles,
                Some(&chart.source),
                &budget,
            )?;
            weighted = true;
        } else {
            // The chart stays usable where it is valid. A layout is mapped only through
            // triangles that kept a positive area, a point no such triangle covers
            // refuses that layout alone, and every mapped fill is checked again in 3D.
            let uv = chart.uv.clone();
            chart.triangles.retain(|tri| {
                let xy = |v: usize| [uv[v][0], uv[v][1]];
                orient(xy(tri[0]), xy(tri[1]), xy(tri[2])) > 1e-12
            });
            if chart.triangles.is_empty() {
                return Err(Error::Solve(
                    "The disk mapping has no triangle with a positive area.",
                    0,
                ));
            }
            break;
        }
    }
    chart.index_triangles(&budget)?;
    for (_, row) in reflected_rows {
        let a = chart.uv[0];
        let b = chart.uv[row];
        let candidate = [1u8, 2, 3].into_iter().find(|&m| {
            (0..2).all(|axis| {
                (a[axis] * if m & (1 << axis) == 0 { 1. } else { -1. } - b[axis]).abs() < 2e-5
            })
        });
        chart
            .working_masks
            .push(candidate.ok_or(Error::Solve("Surface reflections cannot be aligned.", 0))?);
    }
    chart.rim_rows = chart.uv[..boundary]
        .iter()
        .enumerate()
        .map(|(i, p)| {
            (
                p.map(|v| {
                    let v = v as f32;
                    if v == 0. { 0 } else { v.to_bits() }
                }),
                i,
            )
        })
        .collect();
    Ok(Some(Chart {
        domain: Arc::new(chart),
        boundary,
        fixed: None,
        seam: crate::work_queue::Seam::default(),
    }))
}

#[pymethods]
impl Chart {
    pub(crate) fn with_boundary(
        &self,
        py: Python<'_>,
        ring: Vec<Point>,
        strength: f32,
        seconds: Option<f64>,
    ) -> PyResult<Option<Self>> {
        if ring.len() < 3
            || ring.iter().flatten().any(|p| !p.is_finite())
            || !strength.is_finite()
            || strength < 0.
            || !crate::budget::valid_seconds(seconds)
        {
            return Err(Error::Invalid("Invalid surface sub-boundary").into());
        }
        py.detach(|| {
            let budget = Budget::start(seconds);
            let mut physical = Vec::with_capacity(ring.len());
            for &p in &ring {
                budget.check()?;
                let Some((p, _)) = self.metric_sample(p, strength)? else {
                    return Ok(None);
                };
                physical.push(p);
            }
            Ok(Some(Self {
                domain: self.domain.clone(),
                boundary: ring.len(),
                fixed: Some(Arc::new(FixedBoundary {
                    raw: ring,
                    physical,
                    strength,
                })),
                seam: self.seam.clone(),
            }))
        })
        .map_err(|e: Error| e.into())
    }
    /// The same chart, refusing mapped layouts with a face across an enabled mirror plane.
    pub(crate) fn with_seam(&self, axes: Vec<usize>, tolerance: f64) -> Result<Self, Error> {
        Ok(Self {
            seam: crate::work_queue::Seam::new(axes, tolerance)?,
            ..self.clone()
        })
    }
    fn seam_axes(&self) -> Vec<usize> {
        self.seam.axes().to_vec()
    }
    fn coordinates(&self) -> (Vec<usize>, Vec<Point>, Vec<u8>) {
        (
            self.rows.clone(),
            self.uv.iter().map(|p| p.map(|v| v as f32)).collect(),
            self.working_masks.clone(),
        )
    }
    fn keys(&self) -> Vec<usize> {
        self.rows.clone()
    }
    pub(crate) fn masks(&self) -> Vec<u8> {
        self.working_masks.clone()
    }
    fn rim(&self) -> Vec<Point> {
        self.uv[..self.boundary]
            .iter()
            .map(|p| p.map(|v| v as f32))
            .collect()
    }

    fn polish_expansion(
        &self,
        py: Python<'_>,
        candidate: &crate::work_queue::Expanded,
        outside: crate::flow::OutsideInput,
        strength: f32,
        seconds: Option<f64>,
    ) -> PyResult<
        Option<(
            crate::work_queue::Expanded,
            crate::flow::LayoutAssessment,
            usize,
        )>,
    > {
        py.detach(|| {
            crate::surface_spacing::polish(
                self,
                candidate.input.clone(),
                &outside,
                strength,
                seconds,
            )
        })
        .map_err(Into::into)
    }
    fn polish_geometry(
        &self,
        py: Python<'_>,
        points: Vec<Point>,
        faces: Vec<Vec<usize>>,
        outside: crate::flow::OutsideInput,
        strength: f32,
        seconds: Option<f64>,
    ) -> PyResult<
        Option<(
            crate::work_queue::Expanded,
            crate::flow::LayoutAssessment,
            usize,
        )>,
    > {
        let input = std::sync::Arc::new((self.boundary, points, faces));
        py.detach(|| crate::surface_spacing::polish(self, input, &outside, strength, seconds))
            .map_err(Into::into)
    }
    fn pullback_steps(
        &self,
        py: Python<'_>,
        points: Vec<Point>,
        shifts: Vec<Point>,
        strength: f32,
        seconds: Option<f64>,
    ) -> PyResult<Vec<Point>> {
        if points.len() != shifts.len()
            || !strength.is_finite()
            || strength < 0.
            || !crate::budget::valid_seconds(seconds)
            || points
                .iter()
                .chain(&shifts)
                .flatten()
                .any(|v| !v.is_finite())
        {
            return Err(Error::Invalid("Invalid surface displacement input").into());
        }
        let budget = Budget::start(seconds);
        py.detach(|| {
            points
                .into_iter()
                .zip(shifts)
                .map(|(p, delta)| {
                    budget.check()?;
                    self.pullback(p, delta, strength)
                        .map(|v| v.unwrap_or([0.; 3]))
                })
                .collect::<Result<Vec<_>, Error>>()
        })
        .map_err(Into::into)
    }

    pub(crate) fn project_expansion(
        &self,
        py: Python<'_>,
        candidate: &crate::work_queue::Expanded,
        strength: f32,
        seconds: Option<f64>,
    ) -> PyResult<Option<crate::work_queue::Expanded>> {
        if !crate::budget::valid_seconds(seconds) {
            return Err(Error::Invalid("Invalid surface deadline").into());
        }
        py.detach(|| self.map_expansion(candidate, strength, &Budget::start(seconds)))
            .map_err(Into::into)
    }

    fn layout_quality(
        &self,
        py: Python<'_>,
        points: Vec<Point>,
        faces: Vec<Vec<usize>>,
        strength: f32,
        seconds: Option<f64>,
    ) -> PyResult<Option<f64>> {
        if !crate::budget::valid_seconds(seconds) {
            return Err(Error::Invalid("Invalid surface quality budget").into());
        }
        let budget = Budget::start(seconds);
        py.detach(|| {
            let Some((points, faces)) = self.project_checked(&points, &faces, strength, &budget)?
            else {
                return Ok(None);
            };
            crate::rim_quality::layout_quality(&points, &faces, self.boundary, &|| budget.check())
                .map(Some)
        })
        .map_err(PyErr::from)
    }
    fn project(
        &self,
        py: Python<'_>,
        uv: Vec<Point>,
        faces: Vec<Vec<usize>>,
        strength: f32,
        seconds: Option<f64>,
    ) -> PyResult<Option<Geometry>> {
        if !crate::budget::valid_seconds(seconds) {
            return Err(Error::Invalid("Invalid surface deadline").into());
        }
        py.detach(|| self.project_checked(&uv, &faces, strength, &Budget::start(seconds)))
            .map_err(Into::into)
    }
    fn preview(
        &self,
        py: Python<'_>,
        uv: Vec<Point>,
        faces: Vec<Vec<usize>>,
        strength: f32,
        seconds: Option<f64>,
    ) -> PyResult<Option<Geometry>> {
        if !crate::budget::valid_seconds(seconds) {
            return Err(Error::Invalid("Invalid surface deadline").into());
        }
        py.detach(|| self.preview_checked(&uv, &faces, strength, &Budget::start(seconds)))
            .map_err(Into::into)
    }

    fn metric_samples(
        &self,
        py: Python<'_>,
        points: Vec<Point>,
        strength: f32,
        seconds: Option<f64>,
    ) -> PyResult<Vec<Option<(Point, Point)>>> {
        if !strength.is_finite()
            || strength < 0.
            || !crate::budget::valid_seconds(seconds)
            || points.iter().flatten().any(|v| !v.is_finite())
        {
            return Err(Error::Invalid("Invalid surface metric input").into());
        }
        let budget = Budget::start(seconds);
        py.detach(|| {
            points
                .into_iter()
                .map(|p| {
                    budget.check()?;
                    self.metric_sample(p, strength)
                })
                .collect::<Result<Vec<_>, Error>>()
        })
        .map_err(Into::into)
    }
    pub(crate) fn smooth(
        &self,
        py: Python<'_>,
        faces: Vec<Vec<usize>>,
        fixed: Vec<usize>,
        strength: f32,
        seconds: Option<f64>,
    ) -> PyResult<Option<Geometry>> {
        if !crate::budget::valid_seconds(seconds)
            || fixed.iter().any(|&v| v >= self.source.len())
            || faces
                .iter()
                .any(|f| f.len() < 3 || f.iter().any(|&v| v >= self.source.len()))
        {
            return Err(Error::Invalid("Invalid surface smoothing rows").into());
        }
        py.detach(|| {
            let budget = Budget::start(seconds);
            let fixed: BTreeSet<_> = fixed.into_iter().chain(0..self.boundary).collect();
            let edges: BTreeSet<_> = faces
                .iter()
                .flat_map(|f| {
                    (0..f.len()).map(|i| {
                        let (a, b) = (f[i], f[(i + 1) % f.len()]);
                        if a < b { (a, b) } else { (b, a) }
                    })
                })
                .collect();
            let mut uv = self.uv.clone();
            let mut physical = self.source.clone();
            let mut best = None;
            for _ in 0..20 {
                budget.check()?;
                let mut sums = vec![[0.; 3]; uv.len()];
                let mut totals = vec![0.; uv.len()];
                for &(a, b) in &edges {
                    let distance: f64 = (0..3)
                        .map(|i| (f64::from(physical[a][i]) - f64::from(physical[b][i])).powi(2))
                        .sum();
                    let span: f64 = (0..3).map(|i| (uv[a][i] - uv[b][i]).powi(2)).sum();
                    if span <= 0. {
                        return Err(Error::Solve(
                            "The surface contains a collapsed parameter edge.",
                            0,
                        ));
                    }
                    let weight = distance / span;
                    for (a, b) in [(a, b), (b, a)] {
                        totals[a] += weight;
                        for axis in 0..3 {
                            sums[a][axis] += uv[b][axis] * weight;
                        }
                    }
                }
                let mut accepted = None;
                for fraction in [0.5, 0.25, 0.125, 0.0625] {
                    let proposed: Vec<_> = uv
                        .iter()
                        .enumerate()
                        .map(|(i, &p)| {
                            if fixed.contains(&i) || totals[i] <= 0. {
                                p
                            } else {
                                std::array::from_fn(|axis| {
                                    p[axis] + (sums[i][axis] / totals[i] - p[axis]) * fraction
                                })
                            }
                        })
                        .collect();
                    let packed: Vec<Point> = proposed.iter().map(|p| p.map(|v| v as f32)).collect();
                    if let Some((mut points, polygons)) =
                        self.project_checked(&packed, &faces, strength, &budget)?
                    {
                        for &v in &fixed {
                            points[v] = self.source[v];
                        }
                        if polygons
                            .iter()
                            .all(|f| crate::face_checks::valid_indexed(&points, f))
                        {
                            accepted = Some((proposed, points, polygons));
                            break;
                        }
                    }
                }
                let Some((proposed, points, polygons)) = accepted else {
                    break;
                };
                let movement = uv
                    .iter()
                    .zip(&proposed)
                    .map(|(a, b)| (a[0] - b[0]).abs().max((a[1] - b[1]).abs()))
                    .fold(0., f64::max);
                uv = proposed;
                physical = points.clone();
                best = Some((points, polygons));
                if movement < 1e-6 {
                    break;
                }
            }
            Ok(best)
        })
        .map_err(|error: Error| error.into())
    }
    fn valid(
        &self,
        py: Python<'_>,
        uv: Vec<Point>,
        faces: Vec<Vec<usize>>,
        strength: f32,
        seconds: Option<f64>,
    ) -> PyResult<bool> {
        if !crate::budget::valid_seconds(seconds) {
            return Err(Error::Invalid("Invalid surface deadline").into());
        }
        py.detach(|| {
            self.project_checked(&uv, &faces, strength, &Budget::start(seconds))
                .map(|p| p.is_some())
        })
        .map_err(Into::into)
    }
}
impl Chart {
    pub(crate) fn project_checked(
        &self,
        uv: &[Point],
        faces: &[Vec<usize>],
        strength: f32,
        budget: &Budget,
    ) -> Result<Option<Geometry>, Error> {
        self.map_checked(uv, faces, strength, budget, true)
    }

    pub(crate) fn fixed_faces_fit(
        &self,
        uv: &[Point],
        faces: &[Vec<usize>],
        strength: f32,
        budget: &Budget,
    ) -> Result<bool, Error> {
        budget.check()?;
        // Without symmetry averaging, adding core vertices cannot alter these mapped faces.
        // Partial topology is insufficient to resolve a complete self-reflection, so defer it.
        if !self.masks.is_empty() || faces.is_empty() {
            return Ok(true);
        }
        self.project_checked(uv, faces, strength, budget)
            .map(|result| result.is_some())
    }

    pub(crate) fn preview_checked(
        &self,
        uv: &[Point],
        faces: &[Vec<usize>],
        strength: f32,
        budget: &Budget,
    ) -> Result<Option<Geometry>, Error> {
        self.map_checked(uv, faces, strength, budget, false)
    }

    fn map_checked(
        &self,
        uv: &[Point],
        faces: &[Vec<usize>],
        strength: f32,
        budget: &Budget,
        validate: bool,
    ) -> Result<Option<Geometry>, Error> {
        if !strength.is_finite()
            || strength < 0.
            || uv.len() < self.boundary
            || self
                .fixed
                .as_ref()
                .is_some_and(|f| f.strength != strength || uv[..self.boundary] != f.raw)
            || uv.iter().flatten().any(|v| !v.is_finite())
            || faces
                .iter()
                .any(|f| f.len() < 3 || f.iter().any(|&v| v >= uv.len()))
        {
            return Err(Error::Invalid("Invalid surface candidate"));
        }
        let proposed: Vec<Point64> = uv.iter().map(|p| p.map(f64::from)).collect();
        let mut points = self.fixed_points().to_vec();
        for &p in proposed.iter().skip(self.boundary) {
            budget.check()?;
            let Some((mut point, _)) = self.sample_optional(p)? else {
                return Ok(None);
            };
            let height = dot(sub(point, self.center), self.normal) * (1. - strength);
            for (axis, value) in point.iter_mut().enumerate() {
                *value -= self.normal[axis] * height;
            }
            points.push(point);
        }
        if !conform(self, &proposed, faces, &mut points, &self.masks, budget)? {
            return Ok(None);
        }
        points[..self.boundary].copy_from_slice(self.fixed_points());
        if !validate {
            return Ok(Some((points, faces.to_vec())));
        }
        let mut accepted = Vec::with_capacity(faces.len());
        for face in faces {
            budget.check()?;
            let mut face = face.clone();
            let valid = |face: &[usize]| crate::face_checks::valid_indexed(&points, face);
            if !valid(&face) && face.len() == 4 {
                face.rotate_left(1);
            }
            if !valid(&face) {
                return Ok(None);
            }
            accepted.push(face);
        }
        if !self.seam.admits(&points, &accepted)
            || !crate::band_intersection::valid(&points, &accepted, budget)?
        {
            return Ok(None);
        }
        Ok(Some((points, accepted)))
    }
}

fn conform(
    chart: &Chart,
    uv: &[Point64],
    faces: &[Vec<usize>],
    points: &mut [Point],
    masks: &[u8],
    budget: &Budget,
) -> Result<bool, Error> {
    if masks.is_empty() {
        return Ok(true);
    }
    let mut rows: Vec<_> = (0..uv.len()).collect();
    let tree = crate::geometric::Node::build(&mut rows, uv, 0);
    let keys: BTreeSet<Vec<usize>> = faces
        .iter()
        .map(|face| {
            let mut key = face.clone();
            key.sort_unstable();
            key
        })
        .collect();
    let mut mappings = Vec::new();
    for &mask in masks {
        budget.check()?;
        let target: Point = std::array::from_fn(|axis| {
            chart.source[0][axis] * if mask & (1 << axis) == 0 { 1. } else { -1. }
        });
        let Some(boundary_match) = chart
            .source
            .iter()
            .position(|&p| dot(sub(p, target), sub(p, target)) < 1e-10)
        else {
            return Ok(false);
        };
        let a = chart.uv[0];
        let b = chart.uv[boundary_match];
        let (c, s) = if mask.count_ones() % 2 == 1 {
            (a[0] * b[0] - a[1] * b[1], a[0] * b[1] + a[1] * b[0])
        } else {
            (a[0] * b[0] + a[1] * b[1], a[0] * b[1] - a[1] * b[0])
        };
        let mut mapping = Vec::new();
        let mut found = Vec::new();
        for &p in uv {
            let target = if mask.count_ones() % 2 == 1 {
                [c * p[0] + s * p[1], s * p[0] - c * p[1], 0.]
            } else {
                [c * p[0] - s * p[1], s * p[0] + c * p[1], 0.]
            };
            found.clear();
            if let Some(tree) = &tree {
                tree.within(uv, target, 2e-5, &mut found);
            }
            if found.len() != 1 {
                return Ok(false);
            }
            mapping.push(found[0]);
        }
        if faces.iter().any(|face| {
            let mut key: Vec<_> = face.iter().map(|&v| mapping[v]).collect();
            key.sort_unstable();
            !keys.contains(&key)
        }) {
            return Ok(false);
        }
        mappings.push((mask, mapping));
    }
    let original = points.to_vec();
    for (i, point) in points.iter_mut().enumerate() {
        for (axis, value) in point.iter_mut().enumerate() {
            let sum: f64 = mappings
                .iter()
                .map(|(mask, map)| {
                    f64::from(original[map[i]][axis])
                        * if mask & (1 << axis) == 0 { 1. } else { -1. }
                })
                .sum();
            *value = ((f64::from(original[i][axis]) + sum) / (mappings.len() + 1) as f64) as f32;
        }
    }
    Ok(true)
}

#[cfg(test)]
#[path = "../../tests/native_surface_domain.rs"]
mod tests;
