// SPDX-License-Identifier: CC0-1.0
//! The replaced surface as row generators measure it, whatever faces it is cut into.
//!
//! The surface is refined until its edges are short beside the border's, its bumps are
//! smoothed over a fixed share of a border edge, and values given on the border are spread
//! with cotangent weights on the surface's intrinsic Delaunay triangulation. Each depends on
//! the surface and its border; how the old interior was cut only shifts the result by the
//! refinement's small error.
//!
//! `row_mesh.py` is the Python Code Only counterpart; keep the two in step.
use crate::vector::{cross, distance, dot, edge, sub};
use crate::{Point, Point64, budget::Budget, diffusion::Coupling, errors::Error};
use std::collections::{BTreeMap, BTreeSet, BinaryHeap, HashMap, HashSet};
use std::sync::{Arc, Mutex, OnceLock};

pub type Edge = (usize, usize);
pub type Triangle = [usize; 3];

/// The longest edge of the refined surface, in mean border edges.
const FINEST: f64 = 0.5;
/// How many squares as wide as the longest edge may cover the surface. A small border around a
/// large surface would otherwise ask for millions of triangles.
const MOST: f64 = 2_500.;
/// An edge beside one that stays whole is split only when longer than this share of it. The
/// diagonals such splits leave shrink to `sqrt(2/3)` of the whole edge, so splitting ends.
const GRADING: f64 = 0.85;
/// How far bumps are smoothed: the diffusion time, in squared mean border edges.
const SMOOTHING: f64 = 0.25;
/// A triangle lower than this share of its longest side counts as having no area.
const FLAT: f64 = 1e-5;
/// The share of the greatest depth above which the surface counts as its deepest part.
const DEEPEST: f64 = 0.9;

pub fn wide(p: Point) -> Point64 {
    p.map(f64::from)
}

fn single(p: Point64) -> Point {
    p.map(|x| x as f32)
}

pub fn span(a: Point, b: Point) -> f64 {
    distance(wide(a), wide(b))
}

pub fn unit(n: Point64) -> Point64 {
    let length = dot(n, n).sqrt();
    if length > 0. {
        n.map(|x| x / length)
    } else {
        n
    }
}

/// The normal of a triangle, twice its area long.
pub fn normal(points: &[Point], [a, b, c]: Triangle) -> Point64 {
    let [a, b, c] = [a, b, c].map(|v| wide(points[v]));
    cross(sub(b, a), sub(c, a))
}

/// A triangle's side, from corner `corner` to the next one.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
struct Side {
    triangle: usize,
    corner: usize,
}

/// A vertex refinement added halfway along an edge, and whether that edge was on the border.
#[derive(Clone, Copy, Debug)]
struct Midpoint {
    ends: Edge,
    border: bool,
}

/// A refined surface. Its first vertices are the source's; each later one is a midpoint.
pub struct RowMesh {
    pub points: Vec<Point>,
    pub triangles: Vec<Triangle>,
    midpoints: Vec<Midpoint>,
    /// The source triangle each triangle is part of.
    pub parents: Vec<usize>,
    /// The source's mean border edge length.
    unit: f64,
}

impl RowMesh {
    /// Border values with those of the midpoints refinement put between them.
    pub fn spread<T: Copy>(
        &self,
        mut fixed: BTreeMap<usize, T>,
        middle: impl Fn(T, T) -> T,
    ) -> BTreeMap<usize, T> {
        let first = self.points.len() - self.midpoints.len();
        for (i, made) in self.midpoints.iter().enumerate() {
            if made.border
                && let (Some(&a), Some(&b)) = (fixed.get(&made.ends.0), fixed.get(&made.ends.1))
            {
                fixed.insert(first + i, middle(a, b));
            }
        }
        fixed
    }

    /// The vertex halfway along each edge refinement split.
    pub fn splits(&self) -> HashMap<Edge, usize> {
        let first = self.points.len() - self.midpoints.len();
        self.midpoints
            .iter()
            .enumerate()
            .map(|(i, made)| (made.ends, first + i))
            .collect()
    }

    /// The vertices `welded` joined to another at the same place, each with that vertex.
    pub fn joined(&self) -> HashMap<usize, usize> {
        let used: BTreeSet<usize> = self.triangles.iter().flatten().copied().collect();
        if used.len() == self.points.len() {
            return HashMap::new();
        }
        let mut at = HashMap::new();
        for &v in &used {
            at.entry(self.points[v].map(f32::to_bits)).or_insert(v);
        }
        (0..self.points.len())
            .filter(|v| !used.contains(v))
            .filter_map(|v| Some((v, *at.get(&self.points[v].map(f32::to_bits))?)))
            .collect()
    }

    /// Give vertices `welded` joined to another at the same place that vertex's value.
    pub fn share_joined<T: Copy>(&self, values: &mut [T]) {
        for (v, same) in self.joined() {
            values[v] = values[same];
        }
    }
}

/// The side across each triangle side; none on a border or where three faces meet.
fn links(triangles: &[Triangle]) -> Vec<[Option<Side>; 3]> {
    let mut owners = HashMap::<Edge, Vec<Side>>::new();
    for (t, tri) in triangles.iter().enumerate() {
        for i in 0..3 {
            owners
                .entry(edge(tri[i], tri[(i + 1) % 3]))
                .or_default()
                .push(Side {
                    triangle: t,
                    corner: i,
                });
        }
    }
    let mut across = vec![[None; 3]; triangles.len()];
    for pair in owners.values() {
        if let [a, b] = pair[..] {
            across[a.triangle][a.corner] = Some(b);
            across[b.triangle][b.corner] = Some(a);
        }
    }
    across
}

/// The triangles wound alike wherever they join, each piece as its first one.
fn oriented(triangles: &[Triangle]) -> Vec<Triangle> {
    let across = links(triangles);
    let mut turned: Vec<Option<bool>> = vec![None; triangles.len()];
    for start in 0..triangles.len() {
        if turned[start].is_some() {
            continue;
        }
        turned[start] = Some(false);
        let mut pending = vec![start];
        while let Some(t) = pending.pop() {
            for (i, other) in across[t].iter().enumerate() {
                let Some(other) = other.filter(|other| turned[other.triangle].is_none()) else {
                    continue;
                };
                let same = triangles[t][i] == triangles[other.triangle][other.corner];
                turned[other.triangle] = Some((turned[t] == Some(true)) != same);
                pending.push(other.triangle);
            }
        }
    }
    triangles
        .iter()
        .zip(turned)
        .map(|(&[a, b, c], turn)| {
            if turn == Some(true) {
                [a, c, b]
            } else {
                [a, b, c]
            }
        })
        .collect()
}

/// Whether a triangle's corners lie on one line. A triangle without area spreads no values.
fn flat(points: &[Point], tri: Triangle) -> bool {
    let n = normal(points, tri);
    let longest = (0..3)
        .map(|i| span(points[tri[i]], points[tri[(i + 1) % 3]]))
        .fold(0., f64::max);
    dot(n, n).sqrt() <= FLAT * longest * longest
}

/// Give each triangle without area to the one across its longest side, by cutting the quad they
/// make the other way. The surface stays where it is. Triangles must be wound alike; edges in
/// `whole` stay.
fn opened(points: &[Point], tris: &mut [Triangle], parents: &mut [usize], whole: &BTreeSet<Edge>) {
    loop {
        let thin: Vec<_> = (0..tris.len()).filter(|&t| flat(points, tris[t])).collect();
        if thin.is_empty() {
            return;
        }
        let across = links(tris);
        let mut edges: HashSet<Edge> = tris
            .iter()
            .flat_map(|tri| (0..3).map(|i| edge(tri[i], tri[(i + 1) % 3])))
            .collect();
        let mut changed = HashSet::new();
        for t in thin {
            let tri = tris[t];
            let length = |i: usize| span(points[tri[i]], points[tri[(i + 1) % 3]]);
            let side = (0..3)
                .rev()
                .max_by(|&i, &j| length(i).total_cmp(&length(j)))
                .unwrap_or(0);
            let [a, b, m] = [0, 1, 2].map(|k| tri[(side + k) % 3]);
            let Some(other) = across[t][side] else {
                continue;
            };
            let u = other.triangle;
            if changed.contains(&t) || changed.contains(&u) || whole.contains(&edge(a, b)) {
                continue;
            }
            let p = tris[u][(other.corner + 2) % 3];
            let made = [[a, p, m], [p, b, m]];
            if m == p
                || edges.contains(&edge(m, p))
                || made.iter().any(|&tri| flat(points, tri))
                || tris[u][other.corner] != b
            {
                continue;
            }
            [tris[t], tris[u]] = made;
            parents[t] = parents[u];
            edges.insert(edge(m, p));
            changed.extend([t, u]);
        }
        if changed.is_empty() {
            return;
        }
    }
}

/// The edges only one triangle uses.
fn open_edges(triangles: &[Triangle]) -> BTreeSet<Edge> {
    let mut uses = BTreeMap::<Edge, usize>::new();
    for tri in triangles {
        for i in 0..3 {
            *uses.entry(edge(tri[i], tri[(i + 1) % 3])).or_default() += 1;
        }
    }
    uses.into_iter()
        .filter(|&(_, count)| count == 1)
        .map(|(key, _)| key)
        .collect()
}

fn ends(edges: &BTreeSet<Edge>) -> HashSet<usize> {
    edges.iter().flat_map(|&(a, b)| [a, b]).collect()
}

/// Triangles joined into a sheet, and the row each came from.
struct Joined {
    triangles: Vec<Triangle>,
    parents: Vec<usize>,
}

/// The triangles with joined vertices at one place made one vertex, border vertices kept.
/// With them, the row each came from.
fn welded(points: &[Point], triangles: &[Triangle], border: &HashSet<usize>) -> Joined {
    let mut into = HashMap::<usize, usize>::new();
    let root = |into: &HashMap<usize, usize>, mut v: usize| {
        while let Some(&next) = into.get(&v) {
            v = next;
        }
        v
    };
    for tri in triangles {
        for i in 0..3 {
            let mut pair = [root(&into, tri[i]), root(&into, tri[(i + 1) % 3])];
            pair.sort_by_key(|v| (!border.contains(v), *v));
            let [a, b] = pair;
            if a != b && !border.contains(&b) && points[a] == points[b] {
                into.insert(b, a);
            }
        }
    }
    if into.is_empty() {
        return Joined {
            triangles: triangles.to_vec(),
            parents: (0..triangles.len()).collect(),
        };
    }
    let (triangles, parents) = triangles
        .iter()
        .enumerate()
        .map(|(row, tri)| (tri.map(|v| root(&into, v)), row))
        .filter(|([a, b, c], _)| a != b && b != c && c != a)
        .unzip();
    Joined { triangles, parents }
}

/// An edge ordered by its squared length.
struct Ranked {
    length: f64,
    edge: Edge,
}
impl Ord for Ranked {
    fn cmp(&self, other: &Self) -> std::cmp::Ordering {
        self.length
            .total_cmp(&other.length)
            .then(self.edge.cmp(&other.edge))
    }
}
impl PartialOrd for Ranked {
    fn partial_cmp(&self, other: &Self) -> Option<std::cmp::Ordering> {
        Some(self.cmp(other))
    }
}
impl PartialEq for Ranked {
    fn eq(&self, other: &Self) -> bool {
        self.cmp(other).is_eq()
    }
}
impl Eq for Ranked {}

/// The refinement in progress: the vertices so far and the edges split in this pass.
struct Splitter<'a> {
    points: Vec<Point>,
    midpoints: Vec<Midpoint>,
    border: BTreeSet<Edge>,
    on_border: HashSet<usize>,
    /// Edges that are never split.
    whole: &'a BTreeSet<Edge>,
    /// Edges this pass leaves alone: those kept whole and the ones graded to them.
    kept: HashSet<Edge>,
    limit: f64,
    middle: BTreeMap<Edge, usize>,
}

impl Splitter<'_> {
    /// Find the edges to leave alone in this pass over `tris`.
    fn grade(&mut self, tris: &[Triangle]) {
        self.kept = self.whole.iter().copied().collect();
        if self.kept.is_empty() {
            return;
        }
        let mut owners = HashMap::<Edge, Vec<Triangle>>::new();
        for &tri in tris {
            for i in 0..3 {
                owners
                    .entry(edge(tri[i], tri[(i + 1) % 3]))
                    .or_default()
                    .push(tri);
            }
        }
        // The longest edges first, so each edge is graded to the longest one beside it.
        let mut pending: BinaryHeap<_> = self
            .whole
            .iter()
            .map(|&(a, b)| Ranked {
                length: self.length(a, b),
                edge: (a, b),
            })
            .collect();
        while let Some(Ranked { length, edge: at }) = pending.pop() {
            for tri in owners.get(&at).into_iter().flatten() {
                for i in 0..3 {
                    let (a, b) = edge(tri[i], tri[(i + 1) % 3]);
                    let own = self.length(a, b);
                    if own <= GRADING * GRADING * length && self.kept.insert((a, b)) {
                        pending.push(Ranked {
                            length: own,
                            edge: (a, b),
                        });
                    }
                }
            }
        }
    }

    fn length(&self, a: usize, b: usize) -> f64 {
        let d = sub(wide(self.points[a]), wide(self.points[b]));
        dot(d, d)
    }

    /// The midpoint of an edge that is too long or crosses from border to border.
    fn split(&mut self, a: usize, b: usize) -> Option<usize> {
        let key = edge(a, b);
        if let Some(&made) = self.middle.get(&key) {
            return Some(made);
        }
        let border = self.border.contains(&key);
        let bridge = !border && self.on_border.contains(&a) && self.on_border.contains(&b);
        if self.whole.contains(&key)
            || !bridge && (self.kept.contains(&key) || self.length(a, b) <= self.limit)
        {
            return None;
        }
        let (p, q) = (wide(self.points[key.0]), wide(self.points[key.1]));
        let made = self.points.len();
        self.points
            .push(single(std::array::from_fn(|k| (p[k] + q[k]) / 2.)));
        self.midpoints.push(Midpoint { ends: key, border });
        self.middle.insert(key, made);
        Some(made)
    }
}

/// The longest edge a surface of `area` with border edges of mean length `unit` is measured
/// with, however it was cut up.
pub fn finest(unit: f64, area: f64) -> f64 {
    (FINEST * unit).max((area / MOST).sqrt())
}

/// Split edges at their midpoints until none is longer than `spacing` times `finest` and
/// none crosses the surface from border to border. Edges in `whole` are never split.
pub fn refine(
    points: Vec<Point>,
    triangles: &[Triangle],
    whole: &BTreeSet<Edge>,
    spacing: f64,
    budget: &Budget,
) -> Result<RowMesh, Error> {
    let border = open_edges(triangles);
    let on_border = ends(&border);
    let Joined {
        triangles: joined,
        mut parents,
    } = welded(&points, triangles, &on_border);
    let mut tris = oriented(&joined);
    opened(&points, &mut tris, &mut parents, whole);
    let mean = border
        .iter()
        .map(|&(a, b)| span(points[a], points[b]))
        .sum::<f64>()
        / border.len().max(1) as f64;
    let area = tris
        .iter()
        .map(|&[a, b, c]| {
            heron([
                span(points[a], points[b]),
                span(points[b], points[c]),
                span(points[c], points[a]),
            ])
        })
        .sum();
    let mut state = Splitter {
        points,
        midpoints: Vec::new(),
        border,
        on_border,
        whole,
        kept: HashSet::new(),
        // Halves of a border-length edge meet `FINEST` exactly. Rounding must not decide which of
        // them split again, so all do.
        limit: (spacing * finest(mean, area) * 0.99).powi(2),
        middle: BTreeMap::new(),
    };
    loop {
        budget.check()?;
        state.grade(&tris);
        let mut finer = Vec::with_capacity(tris.len());
        let mut origins = Vec::with_capacity(tris.len());
        for (&tri, &parent) in tris.iter().zip(&parents) {
            let [a, b, c] = tri;
            let mids = [state.split(a, b), state.split(b, c), state.split(c, a)];
            let count = mids.iter().flatten().count();
            origins.extend(std::iter::repeat_n(parent, count + 1));
            // Turn the triangle so its first side is split and, of two, its last is not.
            let Some(turn) =
                (0..3).find(|&i| mids[i].is_some() && (count != 2 || mids[(i + 2) % 3].is_none()))
            else {
                finer.push(tri);
                continue;
            };
            let [a, b, c] = [0, 1, 2].map(|k| tri[(turn + k) % 3]);
            match [0, 1, 2].map(|k| mids[(turn + k) % 3]) {
                [Some(m), None, _] => finer.extend([[a, m, c], [m, b, c]]),
                [Some(m), Some(n), None] => {
                    finer.push([m, b, n]);
                    finer.extend(if state.length(a, n) <= state.length(m, c) {
                        [[a, m, n], [a, n, c]]
                    } else {
                        [[a, m, c], [m, n, c]]
                    });
                }
                [Some(m), Some(n), Some(o)] => {
                    finer.extend([[a, m, o], [m, b, n], [o, n, c], [m, n, o]]);
                }
                [None, ..] => unreachable!("the first side is split"),
            }
        }
        if state.middle.is_empty() {
            return Ok(RowMesh {
                points: state.points,
                triangles: tris,
                midpoints: state.midpoints,
                parents,
                unit: mean,
            });
        }
        for (key, made) in std::mem::take(&mut state.middle) {
            if state.border.remove(&key) {
                state.border.extend([edge(key.0, made), edge(made, key.1)]);
                state.on_border.insert(made);
            }
        }
        tris = finer;
        parents = origins;
    }
}

/// An intrinsic triangle: its corners, its side lengths and the sides across them. A corner's
/// `lift` is what its value gains when read in this triangle, on a surface values wind around.
#[derive(Clone, Copy)]
struct Cell {
    corners: Triangle,
    lengths: [f64; 3],
    across: [Option<Side>; 3],
    lifts: [i32; 3],
}

/// Heron's triangle area, in Kahan's stable order.
fn heron(sides: [f64; 3]) -> f64 {
    let mut sides = sides;
    sides.sort_by(|a, b| b.total_cmp(a));
    let [x, y, z] = sides;
    0.25 * ((x + (y + z)) * (z - (x - y)) * (z + (x - y)) * (x + (y - z)))
        .max(0.)
        .sqrt()
}

impl Cell {
    /// The cotangent of the angle opposite a side; infinite in a triangle without area.
    fn cotangent(&self, side: usize) -> f64 {
        let [a, b, c] = [0, 1, 2].map(|k| self.lengths[(side + k) % 3]);
        let (over, size) = (b * b + c * c - a * a, 4. * heron([a, b, c]));
        if size > 0. {
            over / size
        } else if over > 0. {
            f64::INFINITY
        } else if over < 0. {
            f64::NEG_INFINITY
        } else {
            0.
        }
    }
}

/// Two vertices an intrinsic edge joins, its weight, and how much `b`'s value gains beside `a`.
#[derive(Clone, Copy, Debug)]
pub struct Tie {
    a: usize,
    b: usize,
    weight: f64,
    gain: i32,
}

/// Where a triangle's third corner lies beside a side unfolded along x from the origin.
struct Beside {
    along: f64,
    away: f64,
}

/// Replace the side two triangles share by the other diagonal of the quad they form.
fn flip(cells: &mut [Cell], at: Side, other: Side) {
    let (t, i, u, j) = (at.triangle, at.corner, other.triangle, other.corner);
    let (here, there) = (cells[t], cells[u]);
    let [i1, i2, j1, j2] = [(i + 1) % 3, (i + 2) % 3, (j + 1) % 3, (j + 2) % 3];
    let base = here.lengths[i];
    let beside = |near: f64, far: f64| {
        let along = if base > 0. {
            (base * base + near * near - far * far) / (2. * base)
        } else {
            0.
        };
        Beside {
            along,
            away: (near * near - along * along).max(0.).sqrt(),
        }
    };
    let p = beside(here.lengths[i2], here.lengths[i1]);
    let q = beside(there.lengths[j1], there.lengths[j2]);
    let across = ((p.along - q.along).powi(2) + (p.away + q.away).powi(2)).sqrt();
    let shift = here.lifts[i] - there.lifts[j1];
    // The shared side runs from `a` to `b`; `p` and `q` are the corners across it.
    let [a, b, p, q] = [
        here.corners[i],
        here.corners[i1],
        here.corners[i2],
        there.corners[j2],
    ];
    let [la, lb, lp, lq] = [
        here.lifts[i],
        here.lifts[i1],
        here.lifts[i2],
        there.lifts[j2] + shift,
    ];
    let side = |triangle, corner| Side { triangle, corner };
    // The four outer sides move; two of them may be joined to each other.
    let beyond = |cell: &Cell, k: usize| {
        cell.across[k].map(|other| match other {
            _ if other == side(t, i2) => side(t, 2),
            _ if other == side(t, i1) => side(u, 1),
            _ if other == side(u, j1) => side(t, 0),
            _ if other == side(u, j2) => side(u, 0),
            _ => other,
        })
    };
    let made = [
        Cell {
            corners: [a, q, p],
            lengths: [there.lengths[j1], across, here.lengths[i2]],
            across: [beyond(&there, j1), Some(side(u, 2)), beyond(&here, i2)],
            lifts: [la, lq, lp],
        },
        Cell {
            corners: [q, b, p],
            lengths: [there.lengths[j2], here.lengths[i1], across],
            across: [beyond(&there, j2), beyond(&here, i1), Some(side(t, 1))],
            lifts: [lq, lb, lp],
        },
    ];
    [cells[t], cells[u]] = made;
    for (cell, outer) in [(t, [0, 2]), (u, [0, 1])] {
        for k in outer {
            if let Some(other) = cells[cell].across[k] {
                cells[other.triangle].across[other.corner] = Some(side(cell, k));
            }
        }
    }
}

/// The cotangent weights of the surface's intrinsic Delaunay triangulation, none negative.
/// `lifts`, when given, has each triangle corner's.
fn ties(
    measure: &[Point],
    triangles: &[Triangle],
    lifts: Option<&[[i32; 3]]>,
    budget: &Budget,
) -> Result<Vec<Tie>, Error> {
    let mut cells: Vec<_> = links(triangles)
        .into_iter()
        .enumerate()
        .map(|(t, across)| {
            let tri = triangles[t];
            Cell {
                corners: tri,
                lengths: [0, 1, 2].map(|i| span(measure[tri[i]], measure[tri[(i + 1) % 3]])),
                // A one-sided surface cannot be wound alike everywhere. Leave such a join
                // unflipped.
                across: [0, 1, 2].map(|i| {
                    across[i].filter(|other| triangles[other.triangle][other.corner] != tri[i])
                }),
                lifts: lifts.map_or([0; 3], |lifts| lifts[t]),
            }
        })
        .collect();
    let mut pending: Vec<_> = (0..cells.len())
        .flat_map(|triangle| (0..3).map(move |corner| Side { triangle, corner }))
        .collect();
    for step in 0..100 * pending.len() {
        let Some(at) = pending.pop() else {
            break;
        };
        if step % 1024 == 0 {
            budget.check()?;
        }
        let Some(other) = cells[at.triangle].across[at.corner] else {
            continue;
        };
        if other.triangle != at.triangle
            && cells[at.triangle].cotangent(at.corner)
                + cells[other.triangle].cotangent(other.corner)
                < -1e-9
        {
            flip(&mut cells, at, other);
            pending.extend(
                [
                    (at.triangle, 0),
                    (at.triangle, 2),
                    (other.triangle, 0),
                    (other.triangle, 1),
                ]
                .map(|(triangle, corner)| Side { triangle, corner }),
            );
        }
    }
    let mut result = Vec::with_capacity(cells.len() * 2);
    for (triangle, cell) in cells.iter().enumerate() {
        for corner in 0..3 {
            let other = cell.across[corner];
            if other.is_some_and(|other| other < Side { triangle, corner }) {
                continue;
            }
            let weight = cell.cotangent(corner)
                + other.map_or(0., |other| cells[other.triangle].cotangent(other.corner));
            let next = (corner + 1) % 3;
            if weight > 0. && weight.is_finite() && cell.corners[corner] != cell.corners[next] {
                result.push(Tie {
                    a: cell.corners[corner],
                    b: cell.corners[next],
                    weight: weight / 2.,
                    gain: cell.lifts[next] - cell.lifts[corner],
                });
            }
        }
    }
    Ok(result)
}

/// What acts on a solved surface besides its fixed values.
#[derive(Clone, Copy)]
enum Pull<'a> {
    None,
    /// The first component gains one across each lift.
    Winding,
    /// Added to the first component at each vertex.
    Source(&'a [f64]),
    /// Each vertex is drawn to its position with this weight.
    Held(&'a [f64], &'a [Point]),
}

/// The most vertices solved for by factoring. The factor of a larger system would take hundreds
/// of megabytes.
const FACTORED: usize = 100_000;

/// The equations that put each vertex at the weighted mean of its neighbors, with some vertices
/// fixed. Factored once, they serve any values the fixed vertices take.
struct System {
    /// Each vertex's equation, or `usize::MAX`.
    rows: Vec<usize>,
    /// The vertices solved for.
    moving: Vec<usize>,
    diagonal: Vec<f64>,
    adjacent: Vec<Vec<Coupling>>,
    factor: Option<crate::factor::Factor>,
}

impl System {
    /// `held`, when given, is each vertex's weight toward a position of its own.
    fn new(
        points: &[Point],
        joined: &[Tie],
        fixed: impl IntoIterator<Item = usize>,
        held: Option<&[f64]>,
        budget: &Budget,
    ) -> Result<Self, Error> {
        let mut known = vec![false; points.len()];
        for v in fixed {
            known[v] = true;
        }
        let mut diagonal = vec![0.; points.len()];
        for tie in joined {
            diagonal[tie.a] += tie.weight;
            diagonal[tie.b] += tie.weight;
        }
        let moving: Vec<_> = (0..points.len())
            .filter(|&v| !known[v] && diagonal[v] > 0.)
            .collect();
        let mut rows = vec![usize::MAX; points.len()];
        for (i, &v) in moving.iter().enumerate() {
            rows[v] = i;
        }
        let mut adjacent = vec![Vec::new(); moving.len()];
        for tie in joined {
            let (a, b) = (rows[tie.a], rows[tie.b]);
            if a != usize::MAX && b != usize::MAX {
                adjacent[a].push(Coupling::new(b, tie.weight));
                adjacent[b].push(Coupling::new(a, tie.weight));
            }
        }
        let diagonal: Vec<_> = moving
            .iter()
            .map(|&v| diagonal[v] + held.map_or(0., |held| held[v]))
            .collect();
        let factor = if moving.len() <= FACTORED {
            let places: Vec<_> = moving.iter().map(|&v| points[v]).collect();
            Some(crate::factor::Factor::new(
                &places, &diagonal, &adjacent, budget,
            )?)
        } else {
            None
        };
        Ok(Self {
            rows,
            moving,
            diagonal,
            adjacent,
            factor,
        })
    }

    /// Every vertex's value, given those of the fixed ones.
    fn solve(
        &self,
        joined: &[Tie],
        fixed: &BTreeMap<usize, Point64>,
        pull: Pull<'_>,
        budget: &Budget,
    ) -> Result<Vec<Point64>, Error> {
        let mut values = vec![[0.; 3]; self.rows.len()];
        for (&v, &p) in fixed {
            values[v] = p;
        }
        let winding = f64::from(u8::from(matches!(pull, Pull::Winding)));
        let mut rhs = vec![[0.; 3]; self.moving.len()];
        for tie in joined {
            let gain = f64::from(tie.gain) * winding;
            for (a, b, gain) in [(tie.a, tie.b, gain), (tie.b, tie.a, -gain)] {
                let Some(row) = rhs.get_mut(self.rows[a]) else {
                    continue;
                };
                row[0] += tie.weight * gain;
                if self.rows[b] == usize::MAX {
                    for k in 0..3 {
                        row[k] += tie.weight * values[b][k];
                    }
                }
            }
        }
        for (row, &v) in rhs.iter_mut().zip(&self.moving) {
            match pull {
                Pull::None | Pull::Winding => (),
                Pull::Source(source) => row[0] += source[v],
                Pull::Held(weight, held) => {
                    for k in 0..3 {
                        row[k] += weight[v] * f64::from(held[v][k]);
                    }
                }
            }
        }
        budget.check()?;
        let solved = if let Some(factor) = &self.factor {
            factor.solve(&rhs)
        } else {
            crate::diffusion::solve_checked(
                &self.diagonal,
                &self.adjacent,
                &rhs,
                1e-9,
                budget.remaining(),
                &|| budget.check(),
            )?
        };
        if solved.iter().flatten().any(|x| !x.is_finite()) {
            return Err(Error::Solve {
                message: "Nonfinite values",
                reasons: 0,
            });
        }
        for (&v, p) in self.moving.iter().zip(solved) {
            values[v] = p;
        }
        Ok(values)
    }
}

/// Spread `fixed` over the surface, each other vertex at the weighted mean of its neighbors.
fn solve(
    points: &[Point],
    joined: &[Tie],
    fixed: &BTreeMap<usize, Point64>,
    pull: Pull<'_>,
    budget: &Budget,
) -> Result<Vec<Point64>, Error> {
    let held = match pull {
        Pull::Held(weight, _) => Some(weight),
        _ => None,
    };
    System::new(points, joined, fixed.keys().copied(), held, budget)?
        .solve(joined, fixed, pull, budget)
}

/// A third of the area of the triangles around each vertex.
fn vertex_areas(points: &[Point], triangles: &[Triangle]) -> Vec<f64> {
    let mut areas = vec![0.; points.len()];
    for &tri in triangles {
        let n = normal(points, tri);
        let size = dot(n, n).sqrt() / 6.;
        for v in tri {
            areas[v] += size;
        }
    }
    areas
}

/// The surface with its small bumps smoothed away. Fixed vertices, sharp edges and mirror
/// seams on the `axes` planes keep their positions.
///
/// The weights leave a flat area where it is, however it is cut, so vertices move only near
/// bends.
pub fn smoothed(
    mesh: &RowMesh,
    fixed: impl IntoIterator<Item = usize>,
    axes: &[usize],
    budget: &Budget,
) -> Result<Vec<Point>, Error> {
    let points = &mesh.points;
    let mut held = vec![false; points.len()];
    for v in fixed {
        held[v] = true;
    }
    let normals: Vec<_> = mesh
        .triangles
        .iter()
        .map(|&tri| unit(normal(points, tri)))
        .collect();
    for (t, sides) in links(&mesh.triangles).into_iter().enumerate() {
        let tri = mesh.triangles[t];
        for (i, other) in sides.into_iter().enumerate() {
            if other.is_some_and(|other| dot(normals[t], normals[other.triangle]) < 0.8) {
                held[tri[i]] = true;
                held[tri[(i + 1) % 3]] = true;
            }
        }
    }
    for (hold, p) in held.iter_mut().zip(points) {
        *hold |= axes
            .iter()
            .any(|&k| f64::from(p[k]).abs() <= crate::reflection::MIRROR_DISTANCE);
    }
    let time = SMOOTHING * mesh.unit * mesh.unit;
    let pull: Vec<_> = if time > 0. {
        vertex_areas(points, &mesh.triangles)
            .into_iter()
            .map(|size| size / time)
            .collect()
    } else {
        vec![1.; points.len()]
    };
    let fixed = (0..points.len())
        .filter(|&v| held[v])
        .map(|v| (v, wide(points[v])))
        .collect();
    let settled = solve(
        points,
        &ties(points, &mesh.triangles, None, budget)?,
        &fixed,
        Pull::Held(&pull, points),
        budget,
    )?;
    Ok(settled
        .into_iter()
        .zip(points.iter().zip(held))
        .map(|(q, (&p, hold))| if hold { p } else { single(q) })
        .collect())
}

/// A triangle and the height at each of its corners.
pub struct Slope {
    pub corners: [Point; 3],
    pub heights: [f64; 3],
}

/// The center of area of the part of the surface at or above `level`, with heights linear in
/// each triangle.
pub fn centroid_above(triangles: impl IntoIterator<Item = Slope>, level: f64) -> Option<Point64> {
    let (mut total, mut moment) = (0., [0.; 3]);
    for Slope { corners, heights } in triangles {
        if heights.iter().all(|&h| h <= level) {
            continue;
        }
        let corners = corners.map(wide);
        let mut kept = Vec::<Point64>::with_capacity(4);
        for i in 0..3 {
            let j = (i + 1) % 3;
            if heights[i] >= level {
                kept.push(corners[i]);
            }
            if (heights[i] >= level) != (heights[j] >= level) {
                let t = (level - heights[i]) / (heights[j] - heights[i]);
                let (p, q) = (corners[i], corners[j]);
                kept.push(std::array::from_fn(|k| p[k] + (q[k] - p[k]) * t));
            }
        }
        for i in 1..kept.len().saturating_sub(1) {
            let (a, b, c) = (kept[0], kept[i], kept[i + 1]);
            let n = cross(sub(b, a), sub(c, a));
            let size = dot(n, n).sqrt();
            total += size;
            for k in 0..3 {
                moment[k] += size * (a[k] + b[k] + c[k]) / 3.;
            }
        }
    }
    (total > 0.).then(|| moment.map(|x| x / total))
}

/// The surface with a vertex at its deepest point, and heights rising to it from the rim.
pub struct Pole {
    pub points: Vec<Point>,
    /// The same vertices on the surface before smoothing.
    pub physical: Vec<Point>,
    pub triangles: Vec<Triangle>,
    pub heights: Vec<f64>,
    pub tip: usize,
}

/// A place on a triangle, by its corners' weights, and its squared distance from a point.
struct Nearest {
    triangle: usize,
    weights: Point64,
    gap: f64,
}

fn blend([a, b, c]: [Point; 3], [u, v, w]: Point64) -> Point64 {
    std::array::from_fn(|k| f64::from(a[k]) * u + f64::from(b[k]) * v + f64::from(c[k]) * w)
}

/// The place on a triangle nearest `p` (Ericson, Real-Time Collision Detection 5.1.5).
fn nearest(p: Point64, corners: [Point; 3], triangle: usize) -> Nearest {
    let [a, b, c] = corners.map(wide);
    let (ab, ac, ap) = (sub(b, a), sub(c, a), sub(p, a));
    let (bp, cp) = (sub(p, b), sub(p, c));
    let (d1, d2) = (dot(ab, ap), dot(ac, ap));
    let (d3, d4) = (dot(ab, bp), dot(ac, bp));
    let (d5, d6) = (dot(ab, cp), dot(ac, cp));
    let (va, vb, vc) = (d3 * d6 - d5 * d4, d5 * d2 - d1 * d6, d1 * d4 - d3 * d2);
    let weights = if d1 <= 0. && d2 <= 0. {
        [1., 0., 0.]
    } else if d3 >= 0. && d4 <= d3 {
        [0., 1., 0.]
    } else if d6 >= 0. && d5 <= d6 {
        [0., 0., 1.]
    } else if vc <= 0. && d1 >= 0. && d3 <= 0. {
        let t = d1 / (d1 - d3);
        [1. - t, t, 0.]
    } else if vb <= 0. && d2 >= 0. && d6 <= 0. {
        let t = d2 / (d2 - d6);
        [1. - t, 0., t]
    } else if va <= 0. && d4 >= d3 && d5 >= d6 {
        let t = (d4 - d3) / ((d4 - d3) + (d5 - d6));
        [0., 1. - t, t]
    } else {
        let total = va + vb + vc;
        [va / total, vb / total, vc / total]
    };
    let d = sub(p, blend(corners, weights));
    Nearest {
        triangle,
        weights,
        gap: dot(d, d),
    }
}

/// Heights from the rim (0) to the surface's deepest point (1), which becomes a vertex.
///
/// The depth rises evenly from the rim inward along the surface (its Laplacian is constant),
/// so a part folded back toward the rim is no less deep. With mirror `axes` the tip lies on
/// all of their planes.
pub fn pole(
    mesh: &RowMesh,
    measure: &[Point],
    rim: &BTreeSet<usize>,
    axes: &[usize],
    budget: &Budget,
) -> Result<Option<Pole>, Error> {
    let triangles = &mesh.triangles;
    let count = measure.len();
    let joined = ties(measure, triangles, None, budget)?;
    let mut fixed: BTreeMap<_, _> = rim.iter().map(|&v| (v, [0.; 3])).collect();
    let areas = vertex_areas(measure, triangles);
    let depth: Vec<_> = solve(measure, &joined, &fixed, Pull::Source(&areas), budget)?
        .into_iter()
        .map(|p| p[0])
        .collect();
    let on_planes = |v: usize| axes.iter().all(|&axis| measure[v][axis] == 0.);
    let used: BTreeSet<_> = triangles.iter().flatten().copied().collect();
    let eligible: Vec<_> = used
        .into_iter()
        .filter(|v| !rim.contains(v) && depth[*v] > 0. && on_planes(*v))
        .collect();
    let farthest = eligible.iter().map(|&v| depth[v]).fold(0., f64::max);
    // Equally deep points differ by the refinement's error. One fixed direction picks among them.
    let ahead = |v: usize| {
        let p = wide(measure[v]);
        p[0] + 0.618 * p[1] + 0.414 * p[2]
    };
    let Some(top) = eligible
        .into_iter()
        .filter(|&v| depth[v] >= farthest * 0.99)
        .reduce(|a, b| if ahead(b) > ahead(a) { b } else { a })
    else {
        return Ok(None);
    };
    let level = depth[top] * DEEPEST;
    let mut around = vec![Vec::new(); count];
    for (t, tri) in triangles.iter().enumerate() {
        for &v in tri {
            around[v].push(t);
        }
    }
    let mut region = BTreeSet::new();
    let (mut pending, mut seen) = (vec![top], HashSet::from([top]));
    while let Some(at) = pending.pop() {
        for &t in &around[at] {
            region.insert(t);
            for v in triangles[t] {
                if depth[v] >= level && seen.insert(v) {
                    pending.push(v);
                }
            }
        }
    }
    let slopes = region.iter().map(|&t| Slope {
        corners: triangles[t].map(|v| measure[v]),
        heights: triangles[t].map(|v| depth[v]),
    });
    let Some(center) = centroid_above(slopes, level) else {
        return Ok(None);
    };
    let mut best: Option<Nearest> = None;
    for &t in &region {
        let tri = triangles[t];
        // On a mirror plane, only the corners on every plane carry the tip.
        let on = tri.map(on_planes);
        let Some(first) = on.iter().position(|&ok| ok) else {
            continue;
        };
        let carrier = [0, 1, 2].map(|k| if on[k] { k } else { first });
        let found = nearest(center, carrier.map(|k| measure[tri[k]]), t);
        if best.as_ref().is_none_or(|best| found.gap < best.gap) {
            let mut weights = [0.; 3];
            for (k, weight) in carrier.into_iter().zip(found.weights) {
                weights[k] += weight;
            }
            best = Some(Nearest { weights, ..found });
        }
    }
    let Some(best) = best else {
        return Ok(None);
    };
    // A place beside a corner or side is on it: splitting there would only leave slivers.
    let near = best.weights.map(|w| if w > 1e-3 { w } else { 0. });
    let total: f64 = near.iter().sum();
    let weights = near.map(|w| w / total);
    let tri = triangles[best.triangle];
    let mut points = measure.to_vec();
    let mut physical = mesh.points.clone();
    let mut tris = triangles.clone();
    let on_side: Vec<_> = (0..3)
        .filter(|&k| weights[k] > 0.)
        .map(|k| tri[k])
        .collect();
    let (tip, joined) = if let [tip] = on_side[..] {
        if rim.contains(&tip) {
            return Ok(None);
        }
        (tip, joined)
    } else {
        for rows in [&mut points, &mut physical] {
            rows.push(single(blend(tri.map(|v| rows[v]), weights)));
        }
        // The tip divides its triangle, or the two that share the side it is on.
        for (t, &[x, y, z]) in triangles.iter().enumerate() {
            let divided = if on_side.len() == 3 {
                t == best.triangle
            } else {
                on_side.iter().all(|v| triangles[t].contains(v))
            };
            if !divided {
                continue;
            }
            let mut pieces = [(x, y), (y, z), (z, x)]
                .into_iter()
                .filter(|(p, q)| {
                    !(on_side.len() == 2 && on_side.contains(p) && on_side.contains(q))
                })
                .map(|(p, q)| [p, q, count]);
            tris[t] = pieces.next().expect("a divided triangle leaves pieces");
            tris.extend(pieces);
        }
        let joined = ties(&points, &tris, None, budget)?;
        (count, joined)
    };
    fixed.insert(tip, [1., 0., 0.]);
    let heights = solve(&points, &joined, &fixed, Pull::None, budget)?
        .into_iter()
        .map(|p| p[0])
        .collect();
    Ok(Some(Pole {
        points,
        physical,
        triangles: tris,
        heights,
        tip,
    }))
}

/// Which corners lie past the seam of a closed band, where a value that winds around it gains
/// one turn.
struct Winding {
    /// Each triangle corner's gain.
    lifts: Vec<[i32; 3]>,
    /// The gain from the first vertex of an edge to the second, where it is not zero.
    gains: HashMap<Edge, i32>,
}

/// A vertex reached at a path cost. Ordered by the cost's bits, which order like the
/// nonnegative cost, and then by vertex.
#[derive(PartialEq, Eq, PartialOrd, Ord)]
struct Reached {
    cost_bits: u64,
    vertex: usize,
}

/// The shortest edge path between two border vertices that touches the border nowhere else.
fn route(
    neighbors: &[Vec<usize>],
    measure: &[Point],
    start: usize,
    end: usize,
    border: &HashSet<usize>,
    budget: &Budget,
) -> Result<Vec<usize>, Error> {
    use std::cmp::Reverse;
    let mut cost = vec![f64::INFINITY; measure.len()];
    let mut parent = vec![None; measure.len()];
    cost[start] = 0.;
    let mut heap = BinaryHeap::from([Reverse(Reached {
        cost_bits: 0,
        vertex: start,
    })]);
    while let Some(Reverse(Reached {
        cost_bits,
        vertex: v,
    })) = heap.pop()
    {
        budget.check()?;
        if v == end {
            break;
        }
        let reached = f64::from_bits(cost_bits);
        if reached > cost[v] {
            continue;
        }
        for &w in &neighbors[v] {
            let following = reached + span(measure[v], measure[w]);
            if (w == end || !border.contains(&w)) && following < cost[w] {
                cost[w] = following;
                parent[w] = Some(v);
                heap.push(Reverse(Reached {
                    cost_bits: following.to_bits(),
                    vertex: w,
                }));
            }
        }
    }
    let mut path = vec![end];
    while path[path.len() - 1] != start {
        path.push(parent[path[path.len() - 1]].ok_or(Error::Solve {
            message: "This layout could not connect its two chosen border vertices through the band without following either border.",
            reasons: 0,
        })?);
    }
    path.reverse();
    Ok(path)
}

/// Lift the corners on one side of an edge path across a closed band: the side where the
/// border comes back to the path's first vertex from the vertices `late` in its turn. Values
/// solved with these lifts do not depend on the path, only on how it winds around the band.
fn seam(mesh: &RowMesh, path: &[usize], late: &HashSet<usize>) -> Result<Winding, Error> {
    let walls: HashSet<_> = path.windows(2).map(|pair| edge(pair[0], pair[1])).collect();
    let members: HashSet<_> = path.iter().copied().collect();
    let across = links(&mesh.triangles);
    let first = (0..across.len())
        .find(|&t| {
            let tri = mesh.triangles[t];
            (0..3).any(|i| {
                let side = [tri[i], tri[(i + 1) % 3]];
                across[t][i].is_none()
                    && side.contains(&path[0])
                    && side.iter().any(|v| late.contains(v))
            })
        })
        .ok_or(Error::Solve {
            message: "This layout could not trace consistent rows between the two fixed borders.",
            reasons: 0,
        })?;
    let mut result = Winding {
        lifts: vec![[0; 3]; across.len()],
        gains: HashMap::new(),
    };
    let (mut pending, mut seen) = (vec![first], HashSet::from([first]));
    while let Some(t) = pending.pop() {
        let tri = mesh.triangles[t];
        for i in 0..3 {
            let (a, b) = (tri[i], tri[(i + 1) % 3]);
            let on = [a, b].map(|v| members.contains(&v));
            if on[0] {
                result.lifts[t][i] = 1;
            }
            if on[0] != on[1] {
                let gain = if members.contains(&a.max(b)) { 1 } else { -1 };
                result.gains.insert(edge(a, b), gain);
            }
            if let Some(other) = across[t][i]
                && (on[0] || on[1])
                && !walls.contains(&edge(a, b))
                && seen.insert(other.triangle)
            {
                pending.push(other.triangle);
            }
        }
    }
    Ok(result)
}

/// A refined surface with its small bumps smoothed away, and its border's vertices.
pub struct Ground {
    pub mesh: RowMesh,
    pub measure: Vec<Point>,
    /// The polygon each triangle of `mesh` is part of.
    pub polygons: Vec<usize>,
    /// The edges only one triangle uses, and their ends.
    rim: BTreeSet<Edge>,
    border: HashSet<usize>,
    joined: OnceLock<Vec<Tie>>,
    neighbors: OnceLock<Vec<Vec<usize>>>,
    /// The systems solved so far, by the vertices they fix. Most fields fix the whole border.
    systems: Mutex<HashMap<Vec<usize>, Arc<System>>>,
    wound: OnceLock<Wound>,
}

/// A closed band's weights with one seam across it, shared by every field around the band.
struct Wound {
    joined: Vec<Tie>,
    gains: Arc<HashMap<Edge, i32>>,
}

impl Wound {
    /// How much a turn count gains from `a` to `b`, beside the values the two hold.
    fn gain(&self, a: usize, b: usize) -> f64 {
        let gain = f64::from(self.gains.get(&edge(a, b)).copied().unwrap_or(0));
        if a < b { gain } else { -gain }
    }
}

/// Two fields around a closed band: turns, which gain one over the edges in `gains`, and heights.
pub struct Turns {
    pub values: Vec<Point64>,
    pub gains: Arc<HashMap<Edge, i32>>,
}

impl Ground {
    /// Prepare faces for rows. Mirror seams on the `axes` planes stay where they are.
    pub fn new(
        points: Vec<Point>,
        polygons: &[Vec<usize>],
        axes: &[usize],
        budget: &Budget,
    ) -> Result<Arc<Self>, Error> {
        Self::keeping(points, polygons, axes, &BTreeSet::new(), budget)
    }

    /// As `new`, without splitting the edges in `whole`.
    pub fn keeping(
        points: Vec<Point>,
        polygons: &[Vec<usize>],
        axes: &[usize],
        whole: &BTreeSet<Edge>,
        budget: &Budget,
    ) -> Result<Arc<Self>, Error> {
        let mut triangles = Vec::new();
        let mut owners = Vec::new();
        for (owner, face) in polygons.iter().enumerate() {
            if let [a, b, c] = face[..] {
                triangles.push([a, b, c]);
                owners.push(owner);
                continue;
            }
            let coords: Vec<_> = face.iter().map(|&v| points[v]).collect();
            triangles.extend(
                crate::tessellation::polygon_checked(&coords, &|| budget.check())?
                    .into_iter()
                    .map(|tri| tri.map(|i| face[i])),
            );
            owners.resize(triangles.len(), owner);
        }
        let mesh = refine(points, &triangles, whole, 1., budget)?;
        let polygons = mesh.parents.iter().map(|&t| owners[t]).collect();
        let rim = open_edges(&mesh.triangles);
        let border = ends(&rim);
        let measure = smoothed(&mesh, border.iter().copied(), axes, budget)?;
        Ok(Arc::new(Self {
            mesh,
            measure,
            polygons,
            rim,
            border,
            joined: OnceLock::new(),
            neighbors: OnceLock::new(),
            systems: Mutex::default(),
            wound: OnceLock::new(),
        }))
    }

    /// The smoothed surface's weights, found once for every field on it.
    fn ties(&self, budget: &Budget) -> Result<&[Tie], Error> {
        if let Some(joined) = self.joined.get() {
            return Ok(joined);
        }
        let joined = ties(&self.measure, &self.mesh.triangles, None, budget)?;
        Ok(self.joined.get_or_init(|| joined))
    }

    /// Spread border values over the surface.
    pub fn solve(
        &self,
        fixed: &BTreeMap<usize, Point64>,
        budget: &Budget,
    ) -> Result<Vec<Point64>, Error> {
        let joined = self.ties(budget)?;
        self.system(joined, fixed, budget)?
            .solve(joined, fixed, Pull::None, budget)
    }

    /// The system with these vertices fixed. Lifts change no weight, so a wound surface's ties
    /// make the same system as the plain ones.
    fn system(
        &self,
        joined: &[Tie],
        fixed: &BTreeMap<usize, Point64>,
        budget: &Budget,
    ) -> Result<Arc<System>, Error> {
        let key: Vec<_> = fixed.keys().copied().collect();
        let mut systems = self.systems.lock().unwrap();
        if let Some(system) = systems.get(&key) {
            return Ok(system.clone());
        }
        let held = key.iter().copied();
        let system = Arc::new(System::new(&self.measure, joined, held, None, budget)?);
        systems.insert(key, system.clone());
        Ok(system)
    }

    fn neighbors(&self) -> &[Vec<usize>] {
        self.neighbors.get_or_init(|| {
            let mut neighbors = vec![Vec::new(); self.measure.len()];
            for tri in &self.mesh.triangles {
                for i in 0..3 {
                    let (a, b) = (tri[i], tri[(i + 1) % 3]);
                    neighbors[a].push(b);
                    neighbors[b].push(a);
                }
            }
            for row in &mut neighbors {
                row.sort_unstable();
                row.dedup();
            }
            neighbors
        })
    }

    /// The band's weights with a seam along `path`, or along the first path asked for.
    fn wound(
        &self,
        path: &[usize],
        fixed: &BTreeMap<usize, Point64>,
        budget: &Budget,
    ) -> Result<&Wound, Error> {
        if let Some(wound) = self.wound.get() {
            return Ok(wound);
        }
        let late = fixed
            .iter()
            .filter(|(_, p)| p[0] > 0.5)
            .map(|(&v, _)| v)
            .collect();
        let winding = seam(&self.mesh, path, &late)?;
        let joined = ties(
            &self.measure,
            &self.mesh.triangles,
            Some(&winding.lifts),
            budget,
        )?;
        Ok(self.wound.get_or_init(|| Wound {
            joined,
            gains: Arc::new(winding.gains),
        }))
    }

    /// Spread border values over a closed band. Their first component counts turns around it
    /// from `start` on one border and `end` on the other, the short way between the two. Every
    /// call for one surface runs the first border in the same direction.
    ///
    /// One seam serves every pair of starting vertices: the border values are counted across
    /// it, so the solved turns differ from the asked ones by whole turns only.
    pub fn solve_turns(
        &self,
        fixed: &BTreeMap<usize, Point64>,
        start: usize,
        end: usize,
        budget: &Budget,
    ) -> Result<Turns, Error> {
        let path = route(
            self.neighbors(),
            &self.measure,
            start,
            end,
            &self.border,
            budget,
        )?;
        let wound = self.wound(&path, fixed, budget)?;
        let across: f64 = path.windows(2).map(|p| wound.gain(p[0], p[1])).sum();
        let mut beside = HashMap::<usize, Vec<usize>>::new();
        for &(a, b) in &self.rim {
            beside.entry(a).or_default().push(b);
            beside.entry(b).or_default().push(a);
        }
        let mut counted = BTreeMap::from([(start, fixed[&start]), (end, fixed[&end])]);
        counted.entry(end).and_modify(|p| p[0] -= across);
        let mut pending = vec![start, end];
        while let Some(a) = pending.pop() {
            for &b in beside.get(&a).into_iter().flatten() {
                if let Some(&[turn, height, _]) = fixed.get(&b)
                    && !counted.contains_key(&b)
                {
                    let step = turn - fixed[&a][0];
                    let turns = counted[&a][0] + step - step.round() - wound.gain(a, b);
                    counted.insert(b, [turns, height, 0.]);
                    pending.push(b);
                }
            }
        }
        if counted.len() != fixed.len() {
            return Err(Error::Solve {
                message: "This layout could not trace consistent rows between the two fixed borders.",
                reasons: 0,
            });
        }
        Ok(Turns {
            values: self.system(&wound.joined, &counted, budget)?.solve(
                &wound.joined,
                &counted,
                Pull::Winding,
                budget,
            )?,
            gains: wound.gains.clone(),
        })
    }
}
