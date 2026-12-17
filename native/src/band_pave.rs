// SPDX-License-Identifier: CC0-1.0
//! Independently pave a band on its 3D surface.
//!
//! Sites are spread over the selected triangles by distance along the surface. Each
//! triangle corner belongs to its nearest site, and three sites form a triangle of the
//! paving wherever their regions meet. The surface is never projected to a plane.
use crate::{
    Point, budget::Budget, errors::Error, mesh_input::MeshInput,
    surface_projector::TriangleDistance, work_queue::Expanded,
};
use std::cmp::Reverse;
use std::collections::{BTreeSet, BinaryHeap, HashMap};

/// Marks triangle corners nearer the fixed borders than a requested collar row.
const BLOCKED: u32 = u32::MAX - 1;
const UNOWNED: u32 = u32::MAX;

/// The selected triangles, subdivided until surface distances resolve the sites.
pub(super) struct Surface {
    points: Vec<Point>,
    triangles: Vec<[u32; 3]>,
    links: Vec<Vec<(u32, f32)>>,
    area: f64,
    cell: f64,
    origin: Point,
    grid: HashMap<[i32; 3], Vec<u32>>,
    /// The corner that halves each subdivided edge, at every level.
    splits: HashMap<(u32, u32), u32>,
    /// Each subdivision level's longest edge and whether a further level would exceed the
    /// triangle limit, through the level built. They decide which targets it serves.
    levels: Vec<(f64, bool)>,
}

/// The longest edge the subdivision for `target` faces stops at: three corners across the
/// closest pair of sites any trial of that target asks for.
fn finest(area: f64, target: f64) -> f64 {
    (area * 6. / (2. * target.max(1.))).sqrt() * 0.8 / 3.
}

/// Whether subdivision stops at a level with this longest edge and limit flag.
fn stops((longest, limited): (f64, bool), finest: f64) -> bool {
    longest <= finest || limited
}

fn span(a: Point, b: Point) -> f64 {
    (0..3)
        .map(|k| (f64::from(a[k]) - f64::from(b[k])).powi(2))
        .sum::<f64>()
        .sqrt()
}

fn cell_key(point: Point, origin: Point, cell: f64) -> [i32; 3] {
    std::array::from_fn(|axis| {
        let delta = f64::from(point[axis]) - f64::from(origin[axis]);
        // Leave room for the four-cell search even for distant disconnected geometry.
        ((delta / cell).floor() as i32).clamp(i32::MIN + 4, i32::MAX - 4)
    })
}

impl Surface {
    pub(super) fn new(
        source: &MeshInput,
        faces: &[usize],
        target: f64,
        budget: &Budget,
    ) -> Result<Self, Error> {
        let mut ids = HashMap::new();
        let mut points = Vec::new();
        let mut triangles = Vec::new();
        for &f in faces {
            budget.check()?;
            let corners = source.topology.face_vertices(f);
            let coords: Vec<_> = corners.iter().map(|&v| source.point(v as usize)).collect();
            for t in crate::tessellation::polygon_checked(&coords, &|| budget.check())? {
                triangles.push(t.map(|i| {
                    *ids.entry(corners[i]).or_insert_with(|| {
                        points.push(coords[i]);
                        points.len() as u32 - 1
                    })
                }));
            }
        }
        let area = |points: &[Point], t: &[u32; 3]| {
            let [a, b, c] = t.map(|v| points[v as usize]);
            crate::vector::mathutils_length(crate::vector::cross(
                crate::vector::sub(b, a),
                crate::vector::sub(c, a),
            )) * 0.5
        };
        let total: f64 = triangles.iter().map(|t| area(&points, t)).sum();
        let finest = finest(total, target);
        let mut splits = HashMap::new();
        let mut levels = Vec::new();
        loop {
            let longest = triangles
                .iter()
                .flat_map(|t| {
                    (0..3).map(|i| span(points[t[i] as usize], points[t[(i + 1) % 3] as usize]))
                })
                .fold(0., f64::max);
            levels.push((longest, triangles.len() * 4 > 400_000));
            if stops(levels[levels.len() - 1], finest) {
                break;
            }
            let mut mids = HashMap::new();
            let mut next = Vec::with_capacity(triangles.len() * 4);
            for t in &triangles {
                budget.check()?;
                let m: [u32; 3] = std::array::from_fn(|i| {
                    let (a, b) = (t[i], t[(i + 1) % 3]);
                    *mids.entry((a.min(b), a.max(b))).or_insert_with(|| {
                        points.push(crate::vector::mean(
                            [points[a as usize], points[b as usize]].into_iter(),
                        ));
                        points.len() as u32 - 1
                    })
                });
                next.extend([
                    [t[0], m[0], m[2]],
                    [m[0], t[1], m[1]],
                    [m[2], m[1], t[2]],
                    [m[0], m[1], m[2]],
                ]);
            }
            triangles = next;
            splits.extend(mids);
        }
        let mut links = vec![Vec::new(); points.len()];
        let mut seen = BTreeSet::new();
        let mut longest = 0f64;
        for (index, t) in triangles.iter().enumerate() {
            if index % 256 == 0 {
                budget.check()?;
            }
            for i in 0..3 {
                let (a, b) = (t[i], t[(i + 1) % 3]);
                if seen.insert((a.min(b), a.max(b))) {
                    let d = span(points[a as usize], points[b as usize]);
                    longest = longest.max(d);
                    links[a as usize].push((b, d as f32));
                    links[b as usize].push((a, d as f32));
                }
            }
        }
        let cell = longest.max(f64::MIN_POSITIVE);
        let origin = points.first().copied().unwrap_or_default();
        let mut grid = HashMap::<_, Vec<u32>>::new();
        for (i, &p) in points.iter().enumerate() {
            grid.entry(cell_key(p, origin, cell))
                .or_default()
                .push(i as u32);
        }
        Ok(Self {
            points,
            triangles,
            links,
            area: total,
            cell,
            origin,
            grid,
            splits,
            levels,
        })
    }

    /// Whether [`Self::new`] would build this same surface for `target`: its subdivision
    /// stops at the same level.
    pub(super) fn serves(&self, target: f64) -> bool {
        let finest = finest(self.area, target);
        self.levels.iter().position(|&level| stops(level, finest)) == Some(self.levels.len() - 1)
    }

    /// The corners strictly between two ends of a source edge, in no particular order.
    fn between(&self, a: u32, b: u32, found: &mut Vec<u32>) {
        if let Some(&middle) = self.splits.get(&(a.min(b), a.max(b))) {
            found.push(middle);
            self.between(a, middle, found);
            self.between(middle, b, found);
        }
    }

    /// The triangle corner nearest to a point on the surface.
    fn corner(&self, p: Point) -> Option<(u32, f32)> {
        let home = cell_key(p, self.origin, self.cell);
        let mut best: Option<(u32, f32)> = None;
        for reach in 1..=4 {
            for x in -reach..=reach {
                for y in -reach..=reach {
                    for z in -reach..=reach {
                        let Some(cell) = self.grid.get(&[home[0] + x, home[1] + y, home[2] + z])
                        else {
                            continue;
                        };
                        for &v in cell {
                            let d = span(p, self.points[v as usize]) as f32;
                            if best.is_none_or(|(w, e)| (d, v) < (e, w)) {
                                best = Some((v, d));
                            }
                        }
                    }
                }
            }
            if best.is_some_and(|(_, d)| f64::from(d) <= reach as f64 * self.cell) {
                break;
            }
        }
        best
    }
}

/// Every corner's nearest site, grown outward along the triangle edges.
struct Regions<'a> {
    surface: &'a Surface,
    distance: Vec<f32>,
    owner: Vec<u32>,
}

impl Regions<'_> {
    fn grow(&mut self, seeds: &[(u32, f32, u32)], budget: &Budget) -> Result<(), Error> {
        let mut heap = BinaryHeap::new();
        for &(v, d, owner) in seeds {
            if d < self.distance[v as usize] {
                self.distance[v as usize] = d;
                self.owner[v as usize] = owner;
                heap.push(Reverse((d.to_bits(), v)));
            }
        }
        let mut steps = 0usize;
        while let Some(Reverse((bits, v))) = heap.pop() {
            steps += 1;
            if steps.is_multiple_of(4096) {
                budget.check()?;
            }
            let d = f32::from_bits(bits);
            if d > self.distance[v as usize] {
                continue;
            }
            let owner = self.owner[v as usize];
            for &(w, length) in &self.surface.links[v as usize] {
                let next = d + length;
                if next < self.distance[w as usize] {
                    self.distance[w as usize] = next;
                    self.owner[w as usize] = owner;
                    heap.push(Reverse((next.to_bits(), w)));
                }
            }
        }
        Ok(())
    }
}

/// Pave the surface inside `boundary`, whose rings have the given `sizes`. `collar`
/// holds the fixed borders when `boundary` is a row inset from them.
#[allow(clippy::too_many_arguments)]
pub(super) fn pave(
    boundary: &[Point],
    sizes: &[usize],
    target: f64,
    phase: usize,
    surface: &Surface,
    collar: &[Point],
    tree: &TriangleDistance,
    winding: &[(usize, usize)],
    budget: &Budget,
    mut refused: impl FnMut(&'static str),
) -> Result<Option<Expanded>, Error> {
    let mut reject = |message| {
        refused(message);
        Ok(None)
    };
    let full = sizes.iter().any(|&n| n < 6 || n % 2 != 0) || sizes.len() > 2 && phase % 32 >= 16;
    if target > 32000. {
        return reject("This layout exceeded the band generator's limit of 32,000 target faces.");
    }
    if phase >= 32 {
        return Ok(None);
    }
    let mut points = boundary.to_vec();
    let rim = points.len();
    let mut base = 0;
    let rings: Vec<_> = sizes
        .iter()
        .map(|&k| {
            let row = (base, k);
            base += k;
            row
        })
        .collect();
    let coarse: Vec<Vec<usize>> = rings
        .iter()
        .enumerate()
        .map(|(r, &(base, k))| {
            let offset = phase.checked_shr(r as u32).unwrap_or(0) & 1;
            if full {
                return (0..k).map(|i| base + (i + offset) % k).collect();
            }
            (0..k / 2).map(|i| base + (2 * i + offset) % k).collect()
        })
        .collect();
    let mut midpoints = HashMap::new();
    if !full {
        for (ring, &(base, len)) in coarse.iter().zip(&rings) {
            for (&a, &b) in ring.iter().zip(ring.iter().cycle().skip(1)) {
                midpoints.insert((a.min(b), a.max(b)), base + (a - base + 1) % len);
            }
        }
    }
    let mut regions = Regions {
        surface,
        distance: vec![f32::INFINITY; surface.points.len()],
        owner: vec![UNOWNED; surface.points.len()],
    };
    // Site numbers index `ids`, which holds each site's row of `points`.
    let mut ids: Vec<usize> = coarse.iter().flatten().copied().collect();
    let mut site_at = vec![UNOWNED; rim];
    let mut seeds = Vec::new();
    let mut taken = BTreeSet::new();
    for (site, &i) in ids.iter().enumerate() {
        site_at[i] = site as u32;
        let Some((v, d)) = surface.corner(boundary[i]) else {
            return reject("This layout could not match a border point to the source surface.");
        };
        if !taken.insert(v) {
            return reject(
                "Two border points in this layout matched the same point on the source surface.",
            );
        }
        seeds.push((v, d, site as u32));
    }
    // Every corner along a border edge belongs to the site at its nearer end. A site
    // added on or beside the border would otherwise claim part of an edge, and the
    // paving could not use that edge whole. A fixed border follows source edges; a row
    // inset from one crosses faces, so the corners nearest to it stand in.
    for (r, &(base, k)) in rings.iter().enumerate() {
        let offset = phase.checked_shr(r as u32).unwrap_or(0) & 1;
        let site = |i: usize| {
            let kept = full || (i + k - offset).is_multiple_of(2);
            let station = base + if kept { i } else { (i + k - 1) % k };
            site_at[station]
        };
        for i in 0..k {
            budget.check()?;
            let j = (i + 1) % k;
            let (first, second) = (site(i), site(j));
            if first == UNOWNED || second == UNOWNED {
                return reject("This layout left part of a border edge disconnected.");
            }
            let ends = [boundary[base + i], boundary[base + j]];
            let mut along = Vec::new();
            if collar.is_empty() {
                let (Some((a, _)), Some((b, _))) =
                    (surface.corner(ends[0]), surface.corner(ends[1]))
                else {
                    return reject(
                        "This layout could not match a border point to the source surface.",
                    );
                };
                along.extend([(a, 0.), (b, 0.)]);
                let mut inner = Vec::new();
                surface.between(a, b, &mut inner);
                along.extend(inner.into_iter().map(|v| (v, 0.)));
            } else {
                let steps = (span(ends[0], ends[1]) / surface.cell).ceil().max(1.) as usize * 2;
                for step in 0..=steps {
                    let t = step as f32 / steps as f32;
                    let p = std::array::from_fn(|c| ends[0][c] + (ends[1][c] - ends[0][c]) * t);
                    along.extend(surface.corner(p));
                }
            }
            for (v, d) in along {
                let p = surface.points[v as usize];
                let nearer = span(p, ends[0]) <= span(p, ends[1]);
                seeds.push((v, d, if nearer { first } else { second }));
            }
        }
    }
    for &p in collar {
        let Some((v, d)) = surface.corner(p) else {
            return reject("This layout could not match a border point to the source surface.");
        };
        if !taken.contains(&v) {
            seeds.push((v, d, BLOCKED));
        }
    }
    regions.grow(&seeds, budget)?;
    let spacing = (surface.area * if full { 2. } else { 6. } / target.max(1.)).sqrt()
        * [1., 0.9, 1.1, 0.8][(phase / 4) % 4];
    if spacing <= 0. {
        return reject("This layout had no usable face spacing on the source surface.");
    }
    // Two triangles per interior site and one per border site, as on any paved disk.
    let wanted = (surface.area / (spacing * spacing) - ids.len() as f64 / 2.).round();
    let mut far: BinaryHeap<_> = (0..surface.points.len() as u32)
        .filter(|&v| regions.distance[v as usize].is_finite())
        .map(|v| (regions.distance[v as usize].to_bits(), Reverse(v)))
        .collect();
    let mut added = 0.;
    while added < wanted {
        let Some((bits, Reverse(v))) = far.pop() else {
            break;
        };
        budget.check()?;
        let current = regions.distance[v as usize];
        if regions.owner[v as usize] == BLOCKED {
            continue;
        }
        if current.to_bits() != bits {
            far.push((current.to_bits(), Reverse(v)));
            continue;
        }
        if f64::from(current) < 0.35 * spacing {
            break;
        }
        let site = ids.len() as u32;
        ids.push(points.len());
        points.push(surface.points[v as usize]);
        regions.grow(&[(v, 0., site)], budget)?;
        added += 1.;
    }
    let mut active = BTreeSet::new();
    for t in &surface.triangles {
        let [a, b, c] = t.map(|v| regions.owner[v as usize]);
        if a != b && b != c && a != c && [a, b, c].iter().all(|&s| s < BLOCKED) {
            let first = (0..3).min_by_key(|&k| [a, b, c][k]).unwrap();
            active.insert(std::array::from_fn::<_, 3, _>(|k| {
                ids[[a, b, c][(first + k) % 3] as usize]
            }));
        }
    }
    let mut active: Vec<[usize; 3]> = active.into_iter().collect();
    budget.check()?;
    let mut faces = Vec::new();
    if full {
        if !active.is_empty() {
            let root = phase * 7 % active.len();
            active.rotate_left(root);
        }
        faces = partition(&mut points, &active, budget)?;
    } else {
        for verts in &active {
            budget.check()?;
            let c = points.len();
            let center = crate::vector::mean(verts.iter().map(|&i| points[i]));
            points.push(tree.nearest(center, budget)?.0);
            let mut mids = [0; 3];
            for k in 0..3 {
                let (a, b) = (verts[k], verts[(k + 1) % 3]);
                mids[k] = match midpoints.entry((a.min(b), a.max(b))) {
                    std::collections::hash_map::Entry::Occupied(e) => *e.get(),
                    std::collections::hash_map::Entry::Vacant(e) => {
                        let middle = crate::vector::mean([points[a], points[b]].into_iter());
                        points.push(tree.nearest(middle, budget)?.0);
                        *e.insert(points.len() - 1)
                    }
                };
            }
            for k in 0..3 {
                faces.push(vec![verts[k], mids[k], c, mids[(k + 2) % 3]]);
            }
        }
    }
    // The paving joins the mesh only if every prescribed border edge is used once and
    // every other edge twice.
    let mut owners = HashMap::<_, usize>::new();
    for face in &faces {
        for (&a, &b) in face.iter().zip(face.iter().cycle().skip(1)) {
            *owners.entry((a.min(b), a.max(b))).or_default() += 1;
        }
    }
    for &(a, b) in winding {
        if owners.remove(&(a.min(b), a.max(b))) != Some(1) {
            return reject(
                "This layout failed to join every edge of the fixed borders exactly once.",
            );
        }
    }
    if owners.values().any(|&n| n != 2) {
        return reject(
            "This layout left an open edge inside the band or placed more than two faces on one edge.",
        );
    }
    let Some(&(a, b)) = winding.first() else {
        return Ok(None);
    };
    if faces.iter().any(|f| {
        f.iter()
            .zip(f.iter().cycle().skip(1))
            .any(|(&x, &y)| x == b && y == a)
    }) {
        for f in &mut faces {
            f.reverse();
        }
    }
    Ok(Some(Expanded::mapped(rim, points, faces)))
}
/// Split dual-tree edges from leaf to root. Every triangle then has even
/// boundary parity, except one when the fixed perimeter itself is odd.
fn partition(
    points: &mut Vec<Point>,
    tris: &[[usize; 3]],
    budget: &Budget,
) -> Result<Vec<Vec<usize>>, Error> {
    use std::collections::HashSet;
    let mut owners = HashMap::new();
    let mut adj = vec![Vec::new(); tris.len()];
    for (i, t) in tris.iter().enumerate() {
        for k in 0..3 {
            let (a, b) = (t[k], t[(k + 1) % 3]);
            let key = (a.min(b), a.max(b));
            if let Some(j) = owners.insert(key, i) {
                adj[i].push((j, key));
                adj[j].push((i, key));
            }
        }
    }
    let mut splits = HashSet::new();
    let mut seen = vec![false; tris.len()];
    let mut odd = vec![true; tris.len()];
    for root in 0..tris.len() {
        if seen[root] {
            continue;
        }
        seen[root] = true;
        let mut queue = std::collections::VecDeque::from([root]);
        let mut parents = Vec::new();
        while let Some(i) = queue.pop_front() {
            budget.check()?;
            for &(j, key) in &adj[i] {
                if !seen[j] {
                    seen[j] = true;
                    queue.push_back(j);
                    parents.push((j, i, key));
                }
            }
        }
        for (j, i, key) in parents.into_iter().rev() {
            if odd[j] {
                splits.insert(key);
                odd[i] = !odd[i];
            }
        }
    }
    let mut mids = HashMap::new();
    let mut faces = Vec::new();
    for t in tris {
        budget.check()?;
        let mut cycle = Vec::new();
        let mut stations = Vec::new();
        for k in 0..3 {
            let (a, b) = (t[k], t[(k + 1) % 3]);
            let key = (a.min(b), a.max(b));
            cycle.push(a);
            if splits.contains(&key) {
                let m = *mids.entry(key).or_insert_with(|| {
                    points.push(crate::vector::mean([points[a], points[b]].into_iter()));
                    points.len() - 1
                });
                cycle.push(m);
                stations.push(m);
            }
        }
        match cycle.len() {
            3 | 4 => faces.push(cycle),
            5 => {
                let k = (0..5)
                    .find(|&k| {
                        stations.contains(&cycle[(k + 4) % 5])
                            && stations.contains(&cycle[(k + 1) % 5])
                    })
                    .unwrap();
                cycle.rotate_left(k);
                faces.push(vec![cycle[4], cycle[0], cycle[1]]);
                faces.push(cycle[1..].to_vec());
            }
            _ => {
                let c = points.len();
                points.push(crate::vector::mean(t.iter().map(|&i| points[i])));
                for k in 0..3 {
                    faces.push(vec![t[k], stations[k], c, stations[(k + 2) % 3]]);
                }
            }
        }
    }
    Ok(faces)
}

type MirroredLayout = (Expanded, Option<Vec<usize>>);

pub(super) fn symmetrize(
    mut layout: Expanded,
    masks: &[u8],
    side: f32,
    budget: &Budget,
) -> Result<Option<MirroredLayout>, Error> {
    let mut known = None;
    let tol = crate::reflection::MIRROR_DISTANCE as f32;
    for axis in 0..3 {
        if !masks.contains(&(1 << axis)) {
            continue;
        }
        let (rim, source, cells) = layout.input.as_ref();
        let mut points = source[..*rim].to_vec();
        let mut swap = HashMap::new();
        for (i, &p) in points.iter().enumerate() {
            budget.check()?;
            let mut q = p;
            q[axis] = -q[axis];
            let mut hits = points
                .iter()
                .enumerate()
                .filter(|(_, v)| (0..3).map(|k| (v[k] - q[k]).powi(2)).sum::<f32>() <= tol * tol);
            let Some((j, _)) = hits.next() else {
                return Ok(None);
            };
            if hits.next().is_some() {
                return Ok(None);
            }
            swap.insert(i, j);
        }
        let mut originals: HashMap<_, _> = (0..*rim).map(|i| (i, i)).collect();
        let mut cuts = HashMap::new();
        let mut faces = Vec::new();
        for f in cells {
            budget.check()?;
            if !f.iter().any(|&i| source[i][axis] * side > tol) {
                continue;
            }
            let mut poly = Vec::new();
            for (&a, &b) in f.iter().zip(f.iter().cycle().skip(1)) {
                let (x, y) = (source[a][axis] * side, source[b][axis] * side);
                if x >= -tol {
                    poly.push(*originals.entry(a).or_insert_with(|| {
                        points.push(source[a]);
                        points.len() - 1
                    }));
                }
                if (x > tol && y < -tol) || (x < -tol && y > tol) {
                    let cut = *cuts.entry((a.min(b), a.max(b))).or_insert_with(|| {
                        let mut q = std::array::from_fn(|k| {
                            source[a][k] + (source[b][k] - source[a][k]) * x / (x - y)
                        });
                        q[axis] = 0.;
                        points.push(q);
                        points.len() - 1
                    });
                    poly.push(cut);
                }
            }
            // Each odd clipped cell owns its edge on the plane. Bisecting that
            // edge produces quads without inserting a station on a fixed join.
            if poly.len() % 2 == 1 {
                let Some(k) = (0..poly.len()).find(|&k| {
                    points[poly[k]][axis].abs() <= tol
                        && points[poly[(k + 1) % poly.len()]][axis].abs() <= tol
                }) else {
                    return Ok(None);
                };
                poly.rotate_left(k);
                points.push(std::array::from_fn(|k| {
                    (points[poly[0]][k] + points[poly[1]][k]) * 0.5
                }));
                poly.rotate_left(1);
                poly.push(points.len() - 1);
            }
            match poly.len() {
                4 => faces.push(poly),
                6 => {
                    faces.push(vec![poly[5], poly[0], poly[1], poly[2]]);
                    faces.push(poly[2..].to_vec());
                }
                _ => return Ok(None),
            }
        }
        for j in 0..faces.len() {
            let mirrored = crate::reflection::reversed_winding(&faces[j])
                .map(|&i| {
                    *swap.entry(i).or_insert_with(|| {
                        let mut q = points[i];
                        if q[axis].abs() <= tol {
                            return i;
                        }
                        q[axis] = -q[axis];
                        points.push(q);
                        points.len() - 1
                    })
                })
                .collect();
            faces.push(mirrored);
        }
        if masks.len() == 1 {
            let mut map = vec![usize::MAX; points.len()];
            for (a, b) in swap {
                map[a] = b;
                map[b] = a;
            }
            if map.contains(&usize::MAX) {
                return Ok(None);
            }
            known = Some(map);
        }
        layout = Expanded::mapped(*rim, points, faces);
    }
    Ok(Some((layout, known)))
}

type InsetRows = (Vec<Point>, Vec<Vec<usize>>);

pub(super) fn inset_rows(
    boundary: &[Point],
    winding: &[(usize, usize)],
    count: usize,
    fraction: f32,
    source: &crate::mesh_input::MeshInput,
    tree: &TriangleDistance,
    budget: &Budget,
) -> Result<InsetRows, Error> {
    use crate::vector::{add, cross, mathutils_length, mathutils_normalized, scale, sub};
    if count == 0 {
        return Ok((boundary.to_vec(), Vec::new()));
    }
    let n = boundary.len();
    let mut shifts = vec![[0.; 3]; n];
    let mut widths = vec![f32::INFINITY; n];
    for &(a, b) in winding {
        let edge = sub(boundary[b], boundary[a]);
        let mid = scale(add(boundary[a], boundary[b]), 0.5);
        let (_, tri, _) = tree.nearest(mid, budget)?;
        let [p, q, r] = tri.map(|i| source.point(i));
        let normal = cross(sub(q, p), sub(r, p));
        let inward = mathutils_normalized(cross(normal, edge));
        for i in [a, b] {
            shifts[i] = add(shifts[i], inward);
            widths[i] = widths[i].min(mathutils_length(edge) as f32);
        }
    }
    let mut points = boundary.to_vec();
    let mut faces = Vec::new();
    for row in 0..count {
        let t = fraction * (row + 1) as f32 / count as f32;
        for i in 0..n {
            let d = scale(mathutils_normalized(shifts[i]), f64::from(widths[i] * t));
            points.push(tree.nearest(add(boundary[i], d), budget)?.0);
        }
        faces.extend(winding.iter().map(|&(a, b)| {
            vec![
                row * n + a,
                row * n + b,
                (row + 1) * n + b,
                (row + 1) * n + a,
            ]
        }));
    }
    Ok((points, faces))
}

#[cfg(test)]
#[path = "../../tests/native_band_pave.rs"]
mod tests;
