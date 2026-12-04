//! Boundary development for proposing connectivity and mean-value coordinates for transfer.
use super::*;
use crate::Point64;
use std::f64::consts::{PI, TAU};
use std::sync::OnceLock;

#[pyclass(frozen)]
pub(crate) struct Developed {
    ids: Vec<usize>,
    points: Vec<Point>,
    triangles: Vec<[usize; 3]>,
    n: usize,
    lengths: Vec<f64>,
    perimeter: f64,
    chart: OnceLock<Vec<(usize, Point)>>,
    transfer_source: OnceLock<TransferSource>,
}

struct TransferSource {
    circle: Vec<Point64>,
    map: surface_grid::Map,
    surface: RowSource,
}

fn angle(a: Point, b: Point) -> f64 {
    let cross = cross(a, b);
    f64::from(dot(cross, cross))
        .sqrt()
        .atan2(f64::from(dot(a, b)))
}

fn triangles(
    points: &[Point],
    faces: &[Vec<usize>],
    budget: &Budget,
) -> Result<Vec<[usize; 3]>, Error> {
    let mut out = Vec::new();
    for face in faces {
        budget.check()?;
        let p: Vec<_> = face.iter().map(|&i| points[i]).collect();
        for t in crate::tessellation::polygon_checked(&p, &|| budget.check())? {
            out.push(t.map(|i| face[i]));
        }
    }
    Ok(out)
}

impl Developed {
    pub(crate) fn new(
        ctx: &RegionContext,
        ring: Vec<usize>,
        members: BTreeSet<usize>,
        budget: &Budget,
    ) -> Result<Self, Error> {
        let n = ring.len();
        let rim: BTreeSet<_> = ring.iter().copied().collect();
        if n < 3
            || rim.len() != n
            || ring.iter().any(|&i| i >= ctx.flags.hidden_vertices.len())
            || members.is_empty()
            || members.iter().any(|&f| f >= ctx.flags.hidden_faces.len())
        {
            return Err(Error::Invalid("Invalid developed surface region"));
        }
        let mut ids = ring;
        let vertices: BTreeSet<_> = members
            .iter()
            .flat_map(|&f| ctx.corners(f).iter().map(|&v| v as usize))
            .collect();
        if !rim.is_subset(&vertices) {
            return Err(Error::Solve("Rim is outside the selected faces.", 0));
        }
        ids.extend(vertices.difference(&rim).copied());
        let local: HashMap<_, _> = ids.iter().enumerate().map(|(i, &v)| (v, i)).collect();
        let points: Vec<_> = ids.iter().map(|&v| ctx.point(v)).collect();
        let faces = members
            .iter()
            .map(|&f| {
                ctx.corners(f)
                    .iter()
                    .map(|&v| local[&(v as usize)])
                    .collect()
            })
            .collect::<Vec<_>>();
        let triangles = triangles(&points, &faces, budget)?;
        let lengths: Vec<_> = (0..n)
            .map(|i| length(points[i], points[(i + 1) % n]))
            .collect();
        if lengths.iter().any(|&l| l <= 0.) {
            return Err(Error::Solve("Zero-length boundary edge.", 0));
        }
        let perimeter = lengths.iter().sum();
        Ok(Self {
            ids,
            points,
            triangles,
            n,
            lengths,
            perimeter,
            chart: OnceLock::new(),
            transfer_source: OnceLock::new(),
        })
    }
    pub(crate) fn shared(disk: &DiskInput, budget: &Budget) -> Result<Arc<Self>, Error> {
        let key = (disk.ring.clone(), disk.faces.iter().copied().collect());
        retained(&disk.source.row_cache.developed, key, || {
            Self::new(&disk.source, disk.ring.clone(), disk.faces.clone(), budget).map(Arc::new)
        })
    }

    pub(crate) fn chart(&self, budget: &Budget) -> Result<Vec<(usize, Point)>, Error> {
        budget.check()?;
        if let Some(chart) = self.chart.get() {
            return Ok(chart.clone());
        }
        let n = self.n;
        let mut turns = vec![PI; n];
        for tri in &self.triangles {
            budget.check()?;
            for (i, &v) in tri.iter().enumerate().filter(|(_, v)| **v < n) {
                turns[v] -= angle(
                    sub(self.points[tri[(i + 1) % 3]], self.points[v]),
                    sub(self.points[tri[(i + 2) % 3]], self.points[v]),
                );
            }
        }
        let excess = turns.iter().sum::<f64>() - TAU;
        let mut uv = vec![[0.; 3]; self.points.len()];
        let mut at = [0.; 2];
        let mut heading = 0f64;
        for (i, p) in uv[..n].iter_mut().enumerate() {
            *p = [at[0], at[1], 0.];
            let l = self.lengths[i];
            at[0] += heading.cos() * l;
            at[1] += heading.sin() * l;
            let j = (i + 1) % n;
            heading += turns[j] - excess * (l + self.lengths[j]) / (2. * self.perimeter);
        }
        let mut distance = 0.;
        for (i, p) in uv[..n].iter_mut().enumerate() {
            for k in 0..2 {
                p[k] -= at[k] * distance / self.perimeter;
            }
            distance += self.lengths[i];
        }
        let faces = self
            .triangles
            .iter()
            .map(|t| t.to_vec())
            .collect::<Vec<_>>();
        crate::surface_coordinates::harmonic(&mut uv, n, &faces, Some(&self.points), budget)?;
        let chart = self
            .ids
            .iter()
            .copied()
            .zip(uv.into_iter().map(|p| p.map(|x| x as f32)))
            .collect();
        Ok(self.chart.get_or_init(|| chart).clone())
    }
    /// Turn the chart so the mesh mirror becomes a reflection of chart coordinate `axis`.
    ///
    /// The chart is intrinsic, so a mirrored region develops into a congruent outline
    /// whose reflection line is arbitrary; planning with the mirror masks needs it on the
    /// axis plane. `None` when the region is not closed under the mirror map.
    pub(crate) fn aligned(
        &self,
        chart: &[(usize, Point)],
        axis: usize,
        map: &[i32],
        budget: &Budget,
    ) -> Result<Option<Vec<(usize, Point)>>, Error> {
        budget.check()?;
        let index: HashMap<_, _> = chart
            .iter()
            .enumerate()
            .map(|(i, &(v, _))| (v, i))
            .collect();
        let mut mirror = Vec::with_capacity(chart.len());
        for &(v, _) in chart {
            let Some(&j) = map
                .get(v)
                .and_then(|&w| usize::try_from(w).ok())
                .and_then(|w| index.get(&w))
            else {
                return Ok(None);
            };
            mirror.push(j);
        }
        let uv: Vec<[f64; 2]> = chart
            .iter()
            .map(|(_, p)| [f64::from(p[0]), f64::from(p[1])])
            .collect();
        let count = uv.len() as f64;
        let center = [0, 1].map(|k| uv.iter().map(|p| p[k]).sum::<f64>() / count);
        let (mut xx, mut xy, mut yy) = (0f64, 0f64, 0f64);
        for (i, p) in uv.iter().enumerate() {
            let q = uv[mirror[i]];
            let (dx, dy) = (q[0] - p[0], q[1] - p[1]);
            xx += dx * dx;
            xy += dx * dy;
            yy += dy * dy;
        }
        if !(xx + yy).is_finite() || xx + yy <= 0. {
            return Ok(None);
        }
        let angle = 0.5 * (2. * xy).atan2(xx - yy);
        let mut normal = [angle.cos(), angle.sin()];
        // The first gap fixes the sign, so both engines turn the chart the same way.
        if let Some(gap) = uv.iter().enumerate().find_map(|(i, p)| {
            let q = uv[mirror[i]];
            let d = (q[0] - p[0]) * normal[0] + (q[1] - p[1]) * normal[1];
            (d.abs() > 1e-9 * (xx + yy).sqrt()).then_some(d)
        }) && gap < 0.
        {
            normal = normal.map(|x| -x);
        }
        let tangent = [-normal[1], normal[0]];
        let local: Vec<[f64; 2]> = uv
            .iter()
            .map(|p| {
                let d = [p[0] - center[0], p[1] - center[1]];
                [
                    d[0] * normal[0] + d[1] * normal[1],
                    d[0] * tangent[0] + d[1] * tangent[1],
                ]
            })
            .collect();
        Ok(Some(
            chart
                .iter()
                .enumerate()
                .map(|(i, &(v, _))| {
                    let (p, q) = (local[i], local[mirror[i]]);
                    let mut out = [0f32; 3];
                    out[axis] = (0.5 * (p[0] - q[0])) as f32;
                    out[(axis + 1) % 3] = (0.5 * (p[1] + q[1])) as f32;
                    (v, out)
                })
                .collect(),
        ))
    }
    /// Turn the chart for one or two mirrors, each `(axis, vertex map)`.
    ///
    /// Two perpendicular mirrors develop into perpendicular chart reflections. After
    /// aligning the first, make the other chart coordinate antisymmetric under the
    /// second map. The maps commute, so averaging keeps the first reflection exact.
    pub(crate) fn aligned_all(
        &self,
        chart: &[(usize, Point)],
        mirrors: &[(usize, &[i32])],
        budget: &Budget,
    ) -> Result<Option<Vec<(usize, Point)>>, Error> {
        let (&(first, map), rest) = match mirrors {
            [one] | [one, _] => (one, &mirrors[1..]),
            _ => return Ok(None),
        };
        let Some(aligned) = self.aligned(chart, first, map, budget)? else {
            return Ok(None);
        };
        let Some(&(second, map)) = rest.first() else {
            return Ok(Some(aligned));
        };
        if second == first {
            return Ok(None);
        }
        let index: HashMap<_, _> = aligned
            .iter()
            .enumerate()
            .map(|(i, &(v, _))| (v, i))
            .collect();
        let mut mirror = Vec::with_capacity(aligned.len());
        for &(v, _) in &aligned {
            budget.check()?;
            let Some(&j) = map
                .get(v)
                .and_then(|&w| usize::try_from(w).ok())
                .and_then(|w| index.get(&w))
            else {
                return Ok(None);
            };
            mirror.push(j);
        }
        let across = (first + 1) % 3;
        Ok(Some(
            aligned
                .iter()
                .enumerate()
                .map(|(i, &(v, p))| {
                    let q = aligned[mirror[i]].1;
                    let mut out = [0f32; 3];
                    out[first] = 0.5 * (p[first] + q[first]);
                    out[second] = 0.5 * (p[across] - q[across]);
                    (v, out)
                })
                .collect(),
        ))
    }
    /// Make a transferred layout as symmetric as its chart.
    ///
    /// The transfer interpolates over triangulations that need not be mirror images, so
    /// reflected template vertices can land a little apart. Keep the vertex on the
    /// negative side of the chart's mirror line, reflect it onto its partner and put
    /// vertices that map to themselves onto the mirror plane. Rim vertices stay.
    fn mirrored(
        &self,
        template: &[Point],
        faces: &[Vec<usize>],
        points: &mut [Point],
        axis: usize,
        budget: &Budget,
    ) -> Result<(), Error> {
        let chart: Vec<Point64> = template.iter().map(|p| p.map(f64::from)).collect();
        let Some(maps) = crate::reflection::maps(
            &chart,
            faces,
            &[1 << axis],
            crate::reflection::MIRROR_DISTANCE,
            budget.remaining(),
        )?
        else {
            return Err(Error::Solve(
                "The fitted rim layout does not preserve mesh symmetry.",
                0,
            ));
        };
        let placed = points.to_vec();
        for (i, &j) in maps[0].iter().enumerate().skip(self.n) {
            if j == i {
                points[i][axis] = 0.;
            } else if template[i][axis] > 0. {
                points[i] = placed[j];
                points[i][axis] = -points[i][axis];
            }
        }
        Ok(())
    }
    pub(crate) fn transfer(
        &self,
        template: Vec<Point>,
        faces: Vec<Vec<usize>>,
        axes: &[usize],
        budget: &Budget,
    ) -> Result<Expanded, Error> {
        let n = self.n;
        if template.len() < n
            || faces.is_empty()
            || faces
                .iter()
                .any(|f| !(3..=4).contains(&f.len()) || f.iter().any(|&i| i >= template.len()))
        {
            return Err(Error::Invalid("Invalid layout for surface transfer"));
        }
        let source = self.transfer_source(budget)?;
        let stations = mean_value(
            &template,
            &triangles(&template, &faces, budget)?,
            &source.circle,
            budget,
        )?;
        let mut points = self.points[..n].to_vec();
        for s in &stations[n..] {
            points.push(source.map.place([s[0], s[1]], budget)?);
        }
        for &axis in axes {
            self.mirrored(&template, &faces, &mut points, axis, budget)?;
        }
        verified(
            n,
            points,
            faces,
            vec![],
            &[],
            &[],
            false,
            &[],
            source.surface.area,
            &source.surface,
            budget,
        )
        .map(|v| v.0)
    }

    fn transfer_source(&self, budget: &Budget) -> Result<&TransferSource, Error> {
        budget.check()?;
        if let Some(source) = self.transfer_source.get() {
            return Ok(source);
        }
        let mut distance = 0.;
        let circle: Vec<_> = self
            .lengths
            .iter()
            .map(|&l| {
                let t = TAU * distance / self.perimeter;
                distance += l;
                [t.cos(), t.sin(), 0.]
            })
            .collect();
        let uv = mean_value(&self.points, &self.triangles, &circle, budget)?;
        let mut flat = Vec::new();
        let mut physical = Vec::new();
        for tri in &self.triangles {
            let chart = tri.map(|i| uv[i].map(|x| x as f32));
            if crate::vector::cross(sub(chart[1], chart[0]), sub(chart[2], chart[0]))[2].abs() > 0.
            {
                flat.push(chart);
                physical.push(tri.map(|i| self.points[i]));
            }
        }
        if flat.is_empty() {
            return Err(Error::Solve(
                "No area in the surface transfer coordinates.",
                0,
            ));
        }
        let map = surface_grid::Map::from_triangles(flat, physical, budget)?;
        let triangles: Vec<_> = self
            .triangles
            .iter()
            .map(|t| t.map(|i| self.points[i]))
            .collect();
        let surface = RowSource::from_triangles(triangles, budget)?;
        Ok(self.transfer_source.get_or_init(|| TransferSource {
            circle,
            map,
            surface,
        }))
    }
}

// Directional weights need a nonsymmetric solve. Gauss-Seidel uses only the edge
// adjacency and the fixed boundary; check the residual as well as the deadline.
fn mean_value(
    points: &[Point],
    tris: &[[usize; 3]],
    boundary: &[Point64],
    budget: &Budget,
) -> Result<Vec<Point64>, Error> {
    let n = boundary.len();
    let mut weights = vec![BTreeMap::<usize, f64>::new(); points.len() - n];
    for tri in tris {
        budget.check()?;
        for (i, &v) in tri.iter().enumerate().filter(|(_, v)| **v >= n) {
            let a = tri[(i + 1) % 3];
            let b = tri[(i + 2) % 3];
            let half = (angle(sub(points[a], points[v]), sub(points[b], points[v])) * 0.5).tan();
            for u in [a, b] {
                let w = half / length(points[u], points[v]);
                if !w.is_finite() {
                    return Err(Error::Solve("Degenerate mean-value neighborhood.", 0));
                }
                *weights[v - n].entry(u).or_default() += w;
            }
        }
    }
    let mut rows = Vec::new();
    for row in weights {
        let sum = row.values().sum::<f64>();
        if sum <= 0. {
            return Err(Error::Solve("Missing surface neighbors.", 0));
        }
        rows.push(
            row.into_iter()
                .map(|(v, w)| (v, w / sum))
                .collect::<Vec<_>>(),
        );
    }
    let mut uv = boundary.to_vec();
    uv.resize(points.len(), [0.; 3]);
    for _ in 0..(points.len().saturating_mul(8).max(128)) {
        let mut delta = 0f64;
        for (i, row) in rows.iter().enumerate() {
            if i % 256 == 0 {
                budget.check()?;
            }
            let mut p = [0.; 3];
            for &(v, w) in row {
                for k in 0..2 {
                    p[k] += uv[v][k] * w;
                }
            }
            for k in 0..2 {
                delta = delta.max((p[k] - uv[n + i][k]).abs());
            }
            uv[n + i] = p;
        }
        if delta < 1e-10 {
            return Ok(uv);
        }
    }
    Err(Error::Solve(
        "Surface transfer coordinates did not converge.",
        0,
    ))
}

#[pymethods]
impl Developed {
    /// The developed chart and whether it was turned so each of `mirrors` (an axis and its
    /// vertex map, at most two) reflects that chart coordinate.
    #[pyo3(signature = (seconds, mirrors=Vec::new()))]
    fn coordinates(
        &self,
        py: Python<'_>,
        seconds: Option<f64>,
        mirrors: Vec<(usize, pyo3::buffer::PyBuffer<i32>)>,
    ) -> PyResult<(Vec<(usize, Point)>, bool)> {
        let budget = Budget::checked(seconds)?;
        let mut read = Vec::with_capacity(mirrors.len());
        for (axis, buffer) in mirrors {
            if axis >= 3 {
                return Err(Error::Invalid("Invalid developed mirror axis").into());
            }
            read.push((axis, crate::mesh_input::read(py, buffer, 1)?));
        }
        py.detach(|| {
            let chart = self.chart(&budget)?;
            let borrowed: Vec<_> = read.iter().map(|(a, m)| (*a, &m[..])).collect();
            if !borrowed.is_empty()
                && let Some(aligned) = self.aligned_all(&chart, &borrowed, &budget)?
            {
                return Ok((aligned, true));
            }
            Ok((chart, false))
        })
        .map_err(|error: Error| error.into())
    }
    /// Place a Flat layout on the surface; `axes` name the chart reflections it keeps.
    #[pyo3(signature = (points, faces, seconds, axes=Vec::new()))]
    fn fit(
        &self,
        py: Python<'_>,
        points: Vec<Point>,
        faces: Vec<Vec<usize>>,
        seconds: Option<f64>,
        axes: Vec<usize>,
    ) -> PyResult<Expanded> {
        if axes.iter().any(|&a| a >= 3) {
            return Err(Error::Invalid("Invalid developed mirror axis").into());
        }
        let budget = Budget::checked(seconds)?;
        py.detach(|| self.transfer(points, faces, &axes, &budget))
            .map_err(Into::into)
    }
}
