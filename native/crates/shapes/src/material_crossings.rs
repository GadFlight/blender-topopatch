// SPDX-License-Identifier: CC0-1.0
use crate::{
    Point64,
    budget::{Budget, valid_seconds},
    errors::Error,
    flow::Geometry,
    surface_projector::TriangleDistance,
    vector::{dot, sub},
};
use std::collections::{BTreeMap, BTreeSet};

/// A fill with a material slot label per face. Ordered field by field.
#[derive(Clone, Debug, PartialEq, PartialOrd)]
pub struct Layout {
    pub points: Vec<Point64>,
    pub faces: Vec<Vec<usize>>,
    pub labels: Vec<i32>,
}

/// Where a material interface ends: a rim vertex or junction (numbered after the rim), or
/// nowhere for a closed curve. Ordered so `Free` follows every anchor.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum Anchor {
    At(usize),
    Free,
}

/// One interface curve: the two labels it separates (`low < high`), its end anchors
/// (`first <= last`), and which of several curves with the same ends it is. Field order
/// is the map order.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub struct ArcKey {
    pub low: i32,
    pub high: i32,
    pub first: Anchor,
    pub last: Anchor,
    pub instance: usize,
}

/// An interface edge from one vertex to `next`, between labels `low` and `high`.
#[derive(Clone, Copy)]
struct Crossing {
    next: usize,
    low: i32,
    high: i32,
}

impl ArcKey {
    pub fn closed(&self) -> bool {
        self.first == Anchor::Free
    }
}

/// The interface curves by key, and the label of each rim edge in order (empty when the
/// rim was not traced as a single loop).
pub struct Arcs {
    pub paths: BTreeMap<ArcKey, Vec<usize>>,
    pub rim_slots: Vec<i32>,
}

/// Match the labeled interface graph, including its fixed rim attachments and junctions.
pub fn arcs(
    points: &[Point64],
    faces: &[Vec<usize>],
    slots: &[i32],
    rim: usize,
    budget: &Budget,
) -> Result<Option<Arcs>, Error> {
    trace(points, faces, slots, rim, true, budget)
}

// Material bands can have several fixed loops. Only whole-disk transfer needs
// the cyclic slot sequence along a single outer rim.
pub fn trace(
    points: &[Point64],
    faces: &[Vec<usize>],
    slots: &[i32],
    rim: usize,
    single_rim: bool,
    budget: &Budget,
) -> Result<Option<Arcs>, Error> {
    let mut owners = BTreeMap::<(usize, usize), Vec<i32>>::new();
    for (face, &slot) in faces.iter().zip(slots) {
        budget.check()?;
        for (&a, &b) in face.iter().zip(face.iter().cycle().skip(1)) {
            owners.entry((a.min(b), a.max(b))).or_default().push(slot);
        }
    }
    let mut rim_slots = Vec::new();
    if single_rim {
        for a in 0..rim {
            let b = (a + 1) % rim;
            let Some(&[slot]) = owners.get(&(a.min(b), a.max(b))).map(Vec::as_slice) else {
                return Ok(None);
            };
            rim_slots.push(slot);
        }
    }
    let mut neighbors = BTreeMap::<usize, Vec<Crossing>>::new();
    for ((a, b), labels) in owners {
        match labels.as_slice() {
            [x, y] if x != y => {
                for (u, v) in [(a, b), (b, a)] {
                    neighbors.entry(u).or_default().push(Crossing {
                        next: v,
                        low: *x.min(y),
                        high: *x.max(y),
                    });
                }
            }
            [_] | [_, _] => (),
            _ => return Ok(None),
        }
    }
    /// A vertex where interfaces between several label pairs meet.
    struct Junction {
        labels: Vec<(i32, i32)>,
        vertex: usize,
    }
    let mut junctions = Vec::new();
    for (&v, ns) in neighbors.range(rim..) {
        if ns.len() != 2 || ns[0].low != ns[1].low || ns[0].high != ns[1].high {
            let mut labels: Vec<_> = ns.iter().map(|n| (n.low, n.high)).collect();
            labels.sort_unstable();
            junctions.push(Junction { labels, vertex: v });
        }
    }
    junctions.sort_by(|a, b| {
        a.labels
            .cmp(&b.labels)
            .then_with(|| crate::vector::point_cmp(&points[a.vertex], &points[b.vertex]))
    });
    let mut anchors: BTreeMap<_, _> = neighbors
        .range(..rim)
        .map(|(&v, _)| (v, Anchor::At(v)))
        .collect();
    anchors.extend(
        junctions
            .iter()
            .enumerate()
            .map(|(i, j)| (j.vertex, Anchor::At(rim + i))),
    );
    let mut used = BTreeSet::new();
    let edge = |a: usize, b: usize| (a.min(b), a.max(b));
    let mut paths = BTreeMap::new();
    // Start at real endpoints first. Every edge left afterwards belongs to a closed curve.
    for &start in anchors.keys().chain(neighbors.keys()) {
        for &Crossing {
            next: first,
            low,
            high,
        } in &neighbors[&start]
        {
            if !used.insert(edge(start, first)) {
                continue;
            }
            let mut path = vec![start];
            let mut v = first;
            while v != start && !anchors.contains_key(&v) {
                let ns = &neighbors[&v];
                let next = if ns[0].next == *path.last().unwrap() {
                    ns[1].next
                } else {
                    ns[0].next
                };
                if !used.insert(edge(v, next)) {
                    return Ok(None);
                }
                path.push(v);
                v = next;
            }
            path.push(v);
            let a = *anchors.get(&start).unwrap_or(&Anchor::Free);
            let b = *anchors.get(&v).unwrap_or(&Anchor::Free);
            if a > b {
                path.reverse();
            }
            let mut key = ArcKey {
                low,
                high,
                first: a.min(b),
                last: a.max(b),
                instance: 0,
            };
            while paths.contains_key(&key) {
                if a != Anchor::Free || b != Anchor::Free {
                    return Ok(None);
                }
                key.instance += 1;
            }
            paths.insert(key, path);
        }
    }
    Ok(Some(Arcs { paths, rim_slots }))
}

fn d2(a: Point64, b: Point64) -> f64 {
    let d = sub(a, b);
    dot(d, d)
}

/// Fit increasing stations along the old polyline. A chord is admissible
/// only if the entire skipped subarc lies in its tolerance tube. The tube
/// is convex, and continuous projection covers the chord in reverse too.
pub fn fit(
    old: &[Point64],
    target: &[Point64],
    budget: &Budget,
) -> Result<Option<Vec<Point64>>, Error> {
    if old.len() < 2 || target.len() < 2 {
        return Ok(None);
    }
    let parts = 2usize.max(target.len().div_ceil(old.len() - 1));
    let n = (old.len() - 1) * parts + 1;
    if n > 513 {
        return Ok(None);
    }
    let mut stations = Vec::with_capacity(n);
    let mut limits = Vec::with_capacity(n);
    for (i, w) in old.windows(2).enumerate() {
        let length = d2(w[0], w[1]).sqrt();
        if length <= 1e-12 {
            return Ok(None);
        }
        for j in 0..parts {
            let t = j as f64 / parts as f64;
            stations.push(std::array::from_fn(|k| w[0][k] + t * (w[1][k] - w[0][k])));
            let adjacent = if j == 0 && i > 0 {
                d2(old[i - 1], old[i]).sqrt()
            } else {
                length
            };
            limits.push((0.01 * (length + adjacent)).powi(2));
        }
    }
    stations.push(*old.last().unwrap());
    limits.push(0.);
    let mut links = vec![Vec::new(); n];
    for j in 1..n {
        budget.check()?;
        for i in (0..j).rev() {
            let d = sub(stations[j], stations[i]);
            let len = dot(d, d);
            if len <= 0. {
                continue;
            }
            if (i + 1..j).all(|k| {
                let t = (dot(sub(stations[k], stations[i]), d) / len).clamp(0., 1.);
                d2(
                    stations[k],
                    std::array::from_fn(|a| stations[i][a] + t * d[a]),
                ) <= limits[k]
            }) {
                links[j].push(i);
            }
        }
    }
    let mut costs = vec![f64::INFINITY; n];
    costs[0] = 0.;
    let mut parents = vec![vec![0; n]; target.len()];
    for (k, &point) in target.iter().enumerate().skip(1) {
        budget.check()?;
        let mut next = vec![f64::INFINITY; n];
        for j in k..=n - (target.len() - k) {
            let mut best = f64::INFINITY;
            for &i in &links[j] {
                if costs[i] < best {
                    best = costs[i];
                    parents[k][j] = i;
                }
            }
            next[j] = best + d2(stations[j], point);
        }
        costs = next;
    }
    if !costs[n - 1].is_finite() {
        return Ok(None);
    }
    let mut result = target.to_vec();
    let mut j = n - 1;
    for k in (1..target.len()).rev() {
        result[k] = stations[j];
        j = parents[k][j];
    }
    result[0] = old[0];
    Ok(Some(result))
}

pub fn material_crossings(
    rim: usize,
    source: Layout,
    trial: Geometry,
    seconds: Option<f64>,
) -> Result<Option<Layout>, Error> {
    let budget = Budget::start(seconds);
    let Layout {
        points: src,
        faces,
        labels: slots,
    } = source;
    let Geometry {
        mut points,
        faces: polys,
    } = trial;
    if !valid_seconds(seconds)
        || rim < 3
        || rim > points.len()
        || rim > src.len()
        || slots.len() != faces.len()
        || [(&src, &faces), (&points, &polys)].iter().any(|(p, f)| {
            p.iter().flatten().any(|x| !x.is_finite())
                || f.iter()
                    .any(|row| row.len() < 3 || row.iter().any(|&i| i >= p.len()))
        })
    {
        return Err(Error::Invalid("Invalid material crossing input"));
    }
    if src[..rim] != points[..rim] {
        return Ok(None);
    }
    let Some(Arcs {
        paths: original,
        rim_slots: border,
    }) = arcs(&src, &faces, &slots, rim, &budget)?
    else {
        return Ok(None);
    };
    if original.is_empty() {
        return Ok(None);
    }
    let mut tris = Vec::new();
    let mut donors = Vec::new();
    for (f, &slot) in faces.iter().zip(&slots) {
        let polygon: Vec<_> = f.iter().map(|&i| src[i].map(|x| x as f32)).collect();
        for tri in crate::tessellation::polygon_checked(&polygon, &|| budget.check())? {
            tris.push(tri.map(|i| polygon[i]));
            donors.push(slot);
        }
    }
    let surface = TriangleDistance::new(tris, &budget)?;
    let mut labels = Vec::with_capacity(polys.len());
    for face in &polys {
        let center = std::array::from_fn(|k| {
            (face.iter().map(|&i| points[i][k]).sum::<f64>() / face.len() as f64) as f32
        });
        let ids = surface.nearest(center, &budget)?.triangle;
        labels.push(donors[ids[0] / 3]);
    }
    let Some(Arcs {
        paths: mut candidate,
        rim_slots,
    }) = arcs(&points, &polys, &labels, rim, &budget)?
    else {
        return Ok(None);
    };
    if border != rim_slots || original.keys().ne(candidate.keys()) {
        return Ok(None);
    }
    let before = points.clone();
    for (key, mut path) in original {
        // Distinct islands can have the same two material names. Match their
        // locations independently of traversal order or the number of samples.
        let matched = if key.closed() {
            let center = |pts: &[Point64], ids: &[usize]| -> Point64 {
                let mut sum = [0.; 3];
                let mut length = 0.;
                for pair in ids.windows(2) {
                    let (a, b) = (pts[pair[0]], pts[pair[1]]);
                    let w = d2(a, b).sqrt();
                    length += w;
                    for k in 0..3 {
                        sum[k] += w * (a[k] + b[k]) * 0.5;
                    }
                }
                sum.map(|x| x / length.max(1e-30))
            };
            let at = center(&src, &path);
            candidate
                .range(
                    ArcKey { instance: 0, ..key }..=ArcKey {
                        instance: usize::MAX,
                        ..key
                    },
                )
                .min_by(|(_, a), (_, b)| {
                    d2(at, center(&points, a)).total_cmp(&d2(at, center(&points, b)))
                })
                .map(|(&k, _)| k)
                .unwrap()
        } else {
            key
        };
        let mut other = candidate.remove(&matched).unwrap();
        if key.first == key.last {
            other.pop();
            if key.closed() {
                path.pop();
                // A sharp corner must survive simplification. Starting there
                // avoids using up an extra station halfway along a straight side. Equal
                // corners differ only by rounding, which must not pick among them.
                let bend = |i: usize| {
                    let a = sub(src[path[(i + path.len() - 1) % path.len()]], src[path[i]]);
                    let b = sub(src[path[(i + 1) % path.len()]], src[path[i]]);
                    let cosine = dot(a, b) / (dot(a, a) * dot(b, b)).sqrt().max(f64::MIN_POSITIVE);
                    (cosine * 1e4).round()
                };
                let corner = (0..path.len())
                    .max_by(|&i, &j| {
                        bend(i)
                            .total_cmp(&bend(j))
                            .then_with(|| crate::vector::point_cmp(&src[path[i]], &src[path[j]]))
                    })
                    .unwrap();
                path.rotate_left(corner);
                path.push(path[0]);
                let start = (0..other.len())
                    .min_by(|&a, &b| {
                        d2(src[path[0]], points[other[a]])
                            .total_cmp(&d2(src[path[0]], points[other[b]]))
                    })
                    .unwrap();
                other.rotate_left(start);
            }
            other.push(other[0]);
            let cost = |reverse: bool| {
                (1..other.len() - 1)
                    .map(|i| {
                        let j = i * (path.len() - 1) / (other.len() - 1);
                        d2(
                            src[path[j]],
                            points[other[if reverse { other.len() - 1 - i } else { i }]],
                        )
                    })
                    .sum::<f64>()
            };
            if cost(true) < cost(false) {
                other.reverse();
            }
        }
        let old: Vec<_> = path.iter().map(|&i| src[i]).collect();
        let target: Vec<_> = other.iter().map(|&i| points[i]).collect();
        let Some(placed) = fit(&old, &target, &budget)? else {
            return Ok(None);
        };
        for (&i, p) in other.iter().zip(placed) {
            points[i] = p;
        }
    }
    for face in &polys {
        let normal = |p: &[Point64]| {
            let mut n = [0.; 3];
            for pair in face[1..].windows(2) {
                let v =
                    crate::vector::cross(sub(p[pair[0]], p[face[0]]), sub(p[pair[1]], p[face[0]]));
                for k in 0..3 {
                    n[k] += v[k];
                }
            }
            n
        };
        if dot(normal(&before), normal(&points)) <= 0. {
            return Ok(None);
        }
    }
    Ok(Some(Layout {
        points,
        faces: polys,
        labels,
    }))
}
