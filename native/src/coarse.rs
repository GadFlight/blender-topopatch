//! Exact-count coarse expansion with ordered parallel cell construction.
use crate::Point64;
use crate::errors::Error;
use crate::vector::add;
use crate::vector::edge;
use pyo3::prelude::*;
use rayon::prelude::*;
use std::collections::{BTreeSet, HashMap};
use std::time::Instant;
type Edge = (usize, usize);
type Geometry = (Vec<Point64>, Vec<Vec<usize>>);
type PythonGeometry = (Vec<(f64, f64, f64)>, Vec<(usize, usize, usize, usize)>);
fn root(parent: &mut HashMap<Edge, Edge>, mut e: Edge) -> Edge {
    while parent[&e] != e {
        let next = parent[&e];
        let grand = parent[&next];
        parent.insert(e, grand);
        e = grand;
    }
    e
}
pub(crate) fn check(end: Option<Instant>) -> Result<(), Error> {
    if end.is_some_and(|end| Instant::now() >= end) {
        Err(Error::Timeout)
    } else {
        Ok(())
    }
}
fn scale(p: Point64, s: f64) -> [f32; 3] {
    crate::vector::scale(p.map(|x| x as f32), s)
}
fn validate(
    points: &[Point64],
    faces: &[Vec<usize>],
    boundary: &[Point64],
    starts: &[usize],
    spacing: usize,
) -> Result<(), Error> {
    let n = boundary.len();
    if spacing == 0
        || starts.len() < 4
        || starts.len() > points.len()
        || n < starts.len()
        || starts.iter().any(|&i| i >= n)
        || starts.iter().collect::<BTreeSet<_>>().len() != starts.len()
        || faces
            .iter()
            .any(|f| f.len() != 4 || f.iter().any(|&i| i >= points.len()))
        || points
            .iter()
            .chain(boundary)
            .flatten()
            .any(|x| !x.is_finite())
        || starts
            .iter()
            .enumerate()
            .any(|(i, &j)| points[i] != boundary[j])
    {
        return Err(Error::Invalid("Invalid coarse expansion input"));
    }
    Ok(())
}

/// Coarse edges joined into strips of opposite quad edges, which must share one
/// segment count, and the vertex row chosen for each directed coarse edge.
struct Strips {
    parent: HashMap<Edge, Edge>,
    counts: HashMap<Edge, usize>,
    rows: HashMap<(usize, usize), Vec<usize>>,
}

impl Strips {
    fn new(faces: &[Vec<usize>], end: Option<Instant>) -> Result<(BTreeSet<Edge>, Self), Error> {
        let edges: BTreeSet<_> = faces
            .iter()
            .flat_map(|f| (0..4).map(move |i| edge(f[i], f[(i + 1) % 4])))
            .collect();
        let mut parent: HashMap<_, _> = edges.iter().map(|&e| (e, e)).collect();
        for f in faces {
            check(end)?;
            for (a, b) in [
                (edge(f[0], f[1]), edge(f[2], f[3])),
                (edge(f[1], f[2]), edge(f[3], f[0])),
            ] {
                let ra = root(&mut parent, a);
                let rb = root(&mut parent, b);
                parent.insert(ra, rb);
            }
        }
        let strips = Self {
            parent,
            counts: HashMap::new(),
            rows: HashMap::new(),
        };
        Ok((edges, strips))
    }

    /// Boundary spans between starts fix their strips' counts. Returns `false` when one
    /// strip would need two different counts.
    fn boundary(&mut self, starts: &[usize], n: usize, rows: bool) -> Result<bool, Error> {
        for (i, &start) in starts.iter().enumerate() {
            let j = (i + 1) % starts.len();
            let count = (starts[j] + n - start) % n;
            if !self.parent.contains_key(&edge(i, j)) {
                return Err(Error::Invalid("Missing coarse boundary edge"));
            }
            let group = root(&mut self.parent, edge(i, j));
            if self.counts.get(&group).is_some_and(|&old| old != count) {
                return Ok(false);
            }
            self.counts.insert(group, count);
            if rows {
                let row: Vec<_> = (0..=count).map(|k| (start + k) % n).collect();
                self.rows
                    .insert((j, i), row.iter().rev().copied().collect::<Vec<_>>());
                self.rows.insert((i, j), row);
            }
        }
        Ok(true)
    }

    /// Subdivides every remaining coarse edge by its strip count, or by `spacing` when
    /// no boundary span fixes it, appending the new vertices to `output`.
    fn interior(
        &mut self,
        edges: BTreeSet<Edge>,
        points: &[Point64],
        mapping: &[usize],
        spacing: usize,
        output: &mut Vec<Point64>,
        end: Option<Instant>,
    ) -> Result<(), Error> {
        for (a, b) in edges {
            check(end)?;
            if self.rows.contains_key(&(a, b)) {
                continue;
            }
            let count = *self
                .counts
                .get(&root(&mut self.parent, (a, b)))
                .unwrap_or(&spacing);
            let mut row = vec![mapping[a]];
            for k in 1..count {
                if k % 256 == 1 {
                    check(end)?;
                }
                row.push(output.len());
                output.push(
                    add(
                        scale(points[a], 1.0 - k as f64 / count as f64),
                        scale(points[b], k as f64 / count as f64),
                    )
                    .map(f64::from),
                );
            }
            row.push(mapping[b]);
            self.rows
                .insert((b, a), row.iter().rev().copied().collect());
            self.rows.insert((a, b), row);
        }
        Ok(())
    }
}

pub(crate) fn compatibility(
    faces: &[Vec<usize>],
    starts: &[usize],
    count: usize,
    end: Option<Instant>,
) -> Result<(bool, bool), Error> {
    check(end)?;
    let (edges, mut strips) = Strips::new(faces, end)?;
    if !strips.boundary(starts, count, false)? {
        return Ok((false, true));
    }
    let independent = edges.into_iter().all(|edge| {
        let group = root(&mut strips.parent, edge);
        strips.counts.contains_key(&group)
    });
    Ok((true, independent))
}

/// The constraints shared by every rotation of a generated quad template. Opposite
/// edges of a quad subdivide equally. A mirror must preserve each rim vertex's
/// incident face count. Both tests precede positioning or solving a coarse layout.
pub(crate) struct RimConstraints {
    same_span: Vec<(usize, usize)>,
    incidence: Vec<usize>,
    anchored: bool,
    reflections: HashMap<(usize, bool), bool>,
}
impl RimConstraints {
    pub(crate) fn new(faces: &[Vec<usize>], n: usize, end: Option<Instant>) -> Result<Self, Error> {
        let (edges, mut strips) = Strips::new(faces, end)?;
        let mut first = HashMap::new();
        let mut same_span = Vec::new();
        for i in 0..n {
            let edge = edge(i, (i + 1) % n);
            if !strips.parent.contains_key(&edge) {
                return Err(Error::Invalid("Missing coarse boundary edge"));
            }
            let group = root(&mut strips.parent, edge);
            let representative = *first.entry(group).or_insert(i);
            if representative != i {
                same_span.push((representative, i));
            }
        }
        let anchored = edges
            .into_iter()
            .all(|e| first.contains_key(&root(&mut strips.parent, e)));
        let mut incidence = vec![0; n];
        for &v in faces.iter().flatten() {
            if v < n {
                incidence[v] += 1;
            }
        }
        Ok(Self {
            same_span,
            incidence,
            anchored,
            reflections: HashMap::new(),
        })
    }
    pub(crate) fn admission(
        &mut self,
        spec: &crate::layout::Spec,
        spans: &[usize],
        maps: &[Vec<usize>],
        check: impl Fn() -> Result<(), Error>,
    ) -> Result<(bool, bool), Error> {
        let n = spans.len();
        let rotation = spec.3;
        let rotated = |i| (i + rotation) % n;
        if self
            .same_span
            .iter()
            .any(|&(a, b)| spans[rotated(a)] != spans[rotated(b)])
        {
            return Ok((false, true));
        }
        for map in maps {
            let image = |i| (map[rotated(i)] + n - rotation) % n;
            if (0..n).any(|i| self.incidence[i] != self.incidence[image(i)]) {
                return Ok((false, self.anchored));
            }
            let first = image(0);
            let forward = image(1) == (first + 1) % n;
            if !(0..n).all(|i| image(i) == (if forward { first + i } else { first + n - i }) % n) {
                continue;
            }
            // The same rotated rim permutation on the same template has the same
            // answer at every phase, independent of the coordinates of that phase.
            let extends = match self.reflections.entry((first, forward)) {
                std::collections::hash_map::Entry::Occupied(value) => *value.get(),
                std::collections::hash_map::Entry::Vacant(slot) => {
                    let layout = crate::layout::generate(spec, n, &check)?;
                    *slot.insert(crate::reflection::extends(
                        &(0..n).map(image).collect::<Vec<_>>(),
                        layout.3.len(),
                        &layout.4,
                    ))
                }
            };
            if !extends {
                return Ok((false, self.anchored));
            }
        }
        Ok((true, self.anchored))
    }
}

/// Choose positive strip spans before fitting, with mirrored boundary spans paired.
pub(crate) fn balanced_counts(
    faces: &[Vec<usize>],
    count: usize,
    total: usize,
    seam: Option<usize>,
    end: Option<Instant>,
) -> Result<Option<Vec<usize>>, Error> {
    check(end)?;
    if count < 4 || !count.is_multiple_of(2) || total < count || !total.is_multiple_of(2) {
        return Ok(None);
    }
    let (edges, mut strips) = Strips::new(faces, end)?;
    if !strips.boundary(&(0..count).collect::<Vec<_>>(), count, false)?
        || edges.iter().any(|&edge| {
            let group = root(&mut strips.parent, edge);
            !strips.counts.contains_key(&group)
        })
    {
        return Ok(None);
    }
    if let Some(seam) = seam {
        for i in 0..count {
            let reflected = (2 * seam + count - i - 1) % count;
            let a = root(&mut strips.parent, edge(i, (i + 1) % count));
            let b = root(&mut strips.parent, edge(reflected, (reflected + 1) % count));
            strips.parent.insert(a, b);
        }
    }
    let groups: Vec<_> = (0..count)
        .map(|i| root(&mut strips.parent, edge(i, (i + 1) % count)))
        .collect();
    let mut order = Vec::new();
    for &group in &groups {
        if !order.contains(&group) {
            order.push(group);
        }
    }
    let weights: Vec<_> = order
        .iter()
        .map(|g| groups.iter().filter(|&v| v == g).count())
        .collect();
    let values = if seam.is_none() && weights.iter().all(|&w| w == 2) {
        let base = total / 2 / weights.len();
        let extra = total / 2 % weights.len();
        (0..weights.len())
            .map(|i| {
                base + usize::from((i + 1) * extra / weights.len() > i * extra / weights.len())
            })
            .collect::<Vec<_>>()
    } else {
        let target = total as f64 / count as f64;
        let mut costs = vec![f64::INFINITY; total + 1];
        costs[0] = 0.;
        let mut choices = Vec::new();
        for &weight in &weights {
            check(end)?;
            let mut next = vec![f64::INFINITY; total + 1];
            let mut chosen = vec![0; total + 1];
            for (used, &old) in costs.iter().enumerate() {
                if !old.is_finite() {
                    continue;
                }
                for value in 1..=(total - used) / weight {
                    if value % 256 == 1 {
                        check(end)?;
                    }
                    let end = used + weight * value;
                    let cost = old + weight as f64 * (value as f64 - target).powi(2);
                    if cost < next[end] {
                        next[end] = cost;
                        chosen[end] = value;
                    }
                }
            }
            costs = next;
            choices.push(chosen);
        }
        if !costs[total].is_finite() {
            return Ok(None);
        }
        let mut used = total;
        let mut values = Vec::new();
        for (&weight, chosen) in weights.iter().zip(&choices).rev() {
            let value = chosen[used];
            values.push(value);
            used -= weight * value;
        }
        values.reverse();
        values
    };
    Ok(Some(
        groups
            .iter()
            .map(|g| values[order.iter().position(|v| v == g).unwrap()])
            .collect(),
    ))
}

pub(crate) fn expand(
    points: Vec<Point64>,
    faces: Vec<Vec<usize>>,
    boundary: Vec<Point64>,
    starts: Vec<usize>,
    spacing: usize,
    end: Option<Instant>,
) -> Result<Option<Geometry>, Error> {
    check(end)?;
    validate(&points, &faces, &boundary, &starts, spacing)?;
    let n = boundary.len();
    let (edges, mut strips) = Strips::new(&faces, end)?;
    if !strips.boundary(&starts, n, true)? {
        return Ok(None);
    }
    let mut output = boundary;
    output.extend_from_slice(&points[starts.len()..]);
    let mapping: Vec<_> = starts.iter().copied().chain(n..output.len()).collect();
    strips.interior(edges, &points, &mapping, spacing, &mut output, end)?;
    let quads = cells(&points, &faces, &strips.rows, &mut output, end)?;
    check(end)?;
    Ok(Some((output, quads)))
}

/// Fills every coarse face from its edge rows, appending interior vertices to `output`.
fn cells(
    points: &[Point64],
    faces: &[Vec<usize>],
    rows: &HashMap<(usize, usize), Vec<usize>>,
    output: &mut Vec<Point64>,
    end: Option<Instant>,
) -> Result<Vec<Vec<usize>>, Error> {
    // Cells have disjoint interior vertices. Prefix offsets preserve the Python numbering.
    let mut next = output.len();
    let offsets: Vec<_> = faces
        .iter()
        .map(|f| {
            let offset = next;
            next += (rows[&(f[0], f[1])].len() - 2) * (rows[&(f[0], f[3])].len() - 2);
            offset
        })
        .collect();
    let cells: Vec<_> = {
        let fixed: &[Point64] = output;
        let build =
            |(index, f): (usize, &Vec<usize>)| cell(points, fixed, rows, f, offsets[index], end);
        if next - fixed.len() >= 512 {
            faces.par_iter().enumerate().map(build).collect()
        } else {
            faces.iter().enumerate().map(build).collect()
        }
    };
    let mut quads = Vec::new();
    for result in cells {
        let (vertices, faces) = result?;
        output.extend(vertices);
        quads.extend(faces);
    }
    Ok(quads)
}

/// One face's bilinearly blended grid; new vertices are numbered from `offset`.
fn cell(
    points: &[Point64],
    output: &[Point64],
    rows: &HashMap<(usize, usize), Vec<usize>>,
    f: &[usize],
    offset: usize,
    end: Option<Instant>,
) -> Result<Geometry, Error> {
    check(end)?;
    let (a, b, c, d) = (f[0], f[1], f[2], f[3]);
    let (bottom, right, top, left) = (
        &rows[&(a, b)],
        &rows[&(b, c)],
        &rows[&(d, c)],
        &rows[&(a, d)],
    );
    let (w, h) = (bottom.len() - 1, left.len() - 1);
    if top.len() != w + 1 || right.len() != h + 1 {
        return Err(Error::Invalid("Inconsistent coarse strip counts"));
    }
    let mut vertices = Vec::new();
    let mut grid = vec![bottom.clone()];
    for y in 1..h {
        check(end)?;
        let v = y as f64 / h as f64;
        let mut row = vec![left[y]];
        for x in 1..w {
            if x % 256 == 1 {
                check(end)?;
            }
            let u = x as f64 / w as f64;
            // Coarse retains clockwise corner accumulation (00, 10, 11, 01), unlike
            // vector::coons; exchanging the last two terms changes f32 rounding.
            let corners = add(
                add(
                    add(
                        scale(points[a], (1.0 - u) * (1.0 - v)),
                        scale(points[b], u * (1.0 - v)),
                    ),
                    scale(points[c], u * v),
                ),
                scale(points[d], (1.0 - u) * v),
            );
            let p = add(
                add(
                    add(scale(output[bottom[x]], 1.0 - v), scale(output[top[x]], v)),
                    scale(output[left[y]], 1.0 - u),
                ),
                scale(output[right[y]], u),
            );
            row.push(offset + vertices.len());
            vertices.push(std::array::from_fn(|i| f64::from(p[i] - corners[i])));
        }
        row.push(right[y]);
        grid.push(row);
    }
    grid.push(top.clone());
    let mut quads = Vec::new();
    for pair in grid.windows(2) {
        check(end)?;
        for x in 0..w {
            quads.push(vec![pair[0][x], pair[0][x + 1], pair[1][x + 1], pair[1][x]]);
        }
    }
    Ok((vertices, quads))
}
#[pyfunction]
pub(crate) fn expand_coarse(
    py: Python<'_>,
    points: Vec<Point64>,
    faces: Vec<Vec<usize>>,
    boundary: Vec<Point64>,
    starts: Vec<usize>,
    spacing: usize,
    seconds: Option<f64>,
) -> PyResult<Option<PythonGeometry>> {
    let end = crate::budget::deadline(Instant::now(), seconds, "Invalid expansion deadline")?;
    py.detach(move || expand(points, faces, boundary, starts, spacing, end))
        .map(|result| {
            result.map(|(points, faces)| {
                (
                    points.into_iter().map(|p| (p[0], p[1], p[2])).collect(),
                    faces
                        .into_iter()
                        .map(|f| (f[0], f[1], f[2], f[3]))
                        .collect(),
                )
            })
        })
        .map_err(Into::into)
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn strip_screen_and_spacing_dependence() {
        let quad = vec![vec![0, 1, 2, 3]];
        assert_eq!(
            compatibility(&quad, &[0, 2, 4, 6], 8, None).unwrap(),
            (true, true)
        );
        assert_eq!(
            compatibility(&quad, &[0, 1, 3, 5], 8, None).unwrap(),
            (false, true)
        );
        let band = vec![
            vec![0, 1, 5, 4],
            vec![1, 2, 6, 5],
            vec![2, 3, 7, 6],
            vec![3, 0, 4, 7],
        ];
        assert_eq!(
            compatibility(&band, &[0, 1, 2, 3], 4, None).unwrap(),
            (true, false)
        );
    }

    #[test]
    fn identity_and_invalid() {
        let points = vec![[0., 0., 0.], [1., 0., 0.], [1., 1., 0.], [0., 1., 0.]];
        let faces = vec![vec![0, 1, 2, 3]];
        assert_eq!(
            expand(
                points.clone(),
                faces.clone(),
                points.clone(),
                vec![0, 1, 2, 3],
                1,
                None
            )
            .unwrap(),
            Some((points.clone(), faces.clone()))
        );
        assert!(
            expand(
                points.clone(),
                faces.clone(),
                points.clone(),
                vec![0, 1, 2, 3],
                0,
                None
            )
            .is_err()
        );
        assert_eq!(
            expand(
                points.clone(),
                faces,
                points,
                vec![0, 1, 2, 3],
                1,
                Some(Instant::now())
            ),
            Err(Error::Timeout)
        );
    }
}
