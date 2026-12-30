// SPDX-License-Identifier: CC0-1.0
//! Density-guided changes to shared closed material contours and their quad rows.
use crate::{
    Point64,
    budget::Budget,
    errors::Error,
    material_crossings::Layout,
    material_domains::{domain_loops, edges},
    vector::{cross, distance, dot, sub},
};
use std::collections::{BTreeMap, BTreeSet};
type Edge = (usize, usize);

/// A quad seen from one of its edges: the edge opposite it and the quad's material slot.
struct LabelledLink {
    opposite: Edge,
    label: i32,
}

/// A quad seen from one of its edges: the edge opposite it and the quad's face index.
struct FaceLink {
    opposite: Edge,
    face: usize,
}

/// An interface edge from `a` to `b` and the two quads sharing it, `first` and `second`
/// (`material_contours.InterfaceSplit`). Ordered field by field: open interfaces of equal
/// gain rank by their splits in this order.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
struct InterfaceSplit {
    a: usize,
    b: usize,
    first: usize,
    second: usize,
}

/// A material edge worth splitting, and its squared length.
struct LongInterface {
    squared: f64,
    split: InterfaceSplit,
}

/// A material edge with its mirror images, and what splitting them gains.
struct OpenInterface {
    gain: f64,
    splits: Vec<InterfaceSplit>,
}

/// The edges a closed row of quads crosses, and their mean length.
struct ClosedRow {
    length: f64,
    edges: BTreeSet<Edge>,
}

/// How many stations a cell takes along each of two contours.
struct Advance {
    first: usize,
    second: usize,
}

/// Bisect a closed row in a generated patch when that improves the spacing
/// along the material curves it crosses. Open rows would split the exterior rim.
pub fn split_crossing_rows(
    layout: &Layout,
    width: f64,
    budget: &Budget,
) -> Result<Option<Layout>, Error> {
    let Layout {
        points,
        faces,
        labels,
    } = layout;
    if width <= 0. || faces.iter().any(|f| f.len() != 4) {
        return Ok(None);
    }
    let edge = crate::vector::edge;
    let mut links = BTreeMap::<Edge, Vec<LabelledLink>>::new();
    for (f, &label) in faces.iter().zip(labels) {
        budget.check()?;
        for i in 0..4 {
            links
                .entry(edge(f[i], f[(i + 1) % 4]))
                .or_default()
                .push(LabelledLink {
                    opposite: edge(f[(i + 2) % 4], f[(i + 3) % 4]),
                    label,
                });
        }
    }
    let mut seen = BTreeSet::new();
    let mut split = BTreeSet::new();
    for (&seed, owners) in &links {
        if owners.len() != 2 || owners[0].label == owners[1].label || seen.contains(&seed) {
            continue;
        }
        let mut pending = vec![seed];
        let mut row = Vec::new();
        let mut closed = true;
        let mut gain = 0.;
        while let Some(e) = pending.pop() {
            budget.check()?;
            if !seen.insert(e) {
                continue;
            }
            let neighbors = &links[&e];
            closed &= neighbors.len() == 2;
            if neighbors.len() == 2 && neighbors[0].label != neighbors[1].label {
                let d = distance(points[e.0], points[e.1]);
                if d > 0. {
                    gain += d * ((d / width).ln().abs() - (d / (2. * width)).ln().abs());
                }
            }
            row.push(e);
            pending.extend(neighbors.iter().map(|link| link.opposite));
        }
        if closed && gain > 0. {
            split.extend(row);
        }
    }
    if split.is_empty() || faces.len() + split.len() > 65536 {
        return Ok(None);
    }
    split_rows(layout, split, budget)
}

fn material_goals(layout: &Layout, wanted: usize) -> BTreeMap<i32, usize> {
    let mut areas = BTreeMap::new();
    for (cell, &slot) in layout.faces.iter().zip(&layout.labels) {
        *areas.entry(slot).or_insert(0.) += crate::fill_score::area(&layout.points, cell);
    }
    let total = areas.values().sum::<f64>();
    areas
        .into_iter()
        .map(|(slot, value)| {
            (
                slot,
                (value * wanted as f64 / total).round_ties_even() as usize,
            )
        })
        .collect()
}

/// Densify a generated fill by bisecting complete interior quad strips. A
/// split preserves the original through paths and introduces no new poles.
pub fn densify_closed_rows(
    layout: &Layout,
    boundary: usize,
    target: f64,
    masks: &[u8],
    admit: &dyn Fn(&Layout, &Budget) -> Result<bool, Error>,
    budget: &Budget,
) -> Result<Option<Layout>, Error> {
    let Layout { points, faces, .. } = layout;
    if target <= faces.len() as f64 || faces.iter().any(|f| f.len() != 4) {
        return Ok(None);
    }
    let Some(maps) = crate::reflection::generated_maps(
        boundary,
        points,
        faces,
        masks,
        crate::reflection::MIRROR_DISTANCE,
        budget.remaining(),
    )?
    else {
        return Ok(None);
    };
    let edge = crate::vector::edge;
    let mut links = BTreeMap::<Edge, Vec<FaceLink>>::new();
    for (i, f) in faces.iter().enumerate() {
        budget.check()?;
        for j in 0..4 {
            links
                .entry(edge(f[j], f[(j + 1) % 4]))
                .or_default()
                .push(FaceLink {
                    opposite: edge(f[(j + 2) % 4], f[(j + 3) % 4]),
                    face: i,
                });
        }
    }
    let mut seen = BTreeSet::new();
    let mut rows = Vec::new();
    for &seed in links.keys() {
        if seen.contains(&seed) {
            continue;
        }
        let mut row = BTreeSet::new();
        let mut pending = vec![seed];
        let mut closed = true;
        while let Some(e) = pending.pop() {
            budget.check()?;
            if !seen.insert(e) {
                continue;
            }
            row.insert(e);
            closed &= links[&e].len() == 2;
            pending.extend(links[&e].iter().map(|link| link.opposite));
            pending.extend(maps.iter().map(|map| edge(map[e.0], map[e.1])));
        }
        if closed {
            let mean = row
                .iter()
                .map(|&(a, b)| distance(points[a], points[b]))
                .sum::<f64>()
                / row.len() as f64;
            rows.push(ClosedRow {
                length: mean,
                edges: row,
            });
        }
    }
    rows.sort_by(|a, b| b.length.total_cmp(&a.length));
    let goals = material_goals(layout, target.round() as usize);
    let select = |check_each: bool| -> Result<Option<Layout>, Error> {
        let mut counts = BTreeMap::<i32, usize>::new();
        for &slot in &layout.labels {
            *counts.entry(slot).or_default() += 1;
        }
        let mut cuts = vec![0; faces.len()];
        let mut chosen = BTreeSet::new();
        let mut count = faces.len();
        let mut best = None;
        for ClosedRow { edges: row, .. } in &rows {
            budget.check()?;
            let mut delta = BTreeMap::<usize, usize>::new();
            for e in row {
                for link in &links[e] {
                    *delta.entry(link.face).or_default() += 1;
                }
            }
            let extra = |n| match n {
                4 => 3,
                2 => 1,
                _ => 0,
            };
            let gain = delta
                .iter()
                .map(|(&i, &n)| extra(cuts[i] + n) - extra(cuts[i]))
                .sum::<usize>();
            if count + gain > 65536
                || (count as f64 - target).abs() <= ((count + gain) as f64 - target).abs()
            {
                continue;
            }
            // A long row in a small material must not consume the face
            // budget of an under-resolved neighbor.
            let mut added = BTreeMap::<i32, usize>::new();
            for (&i, &n) in &delta {
                *added.entry(layout.labels[i]).or_default() += extra(cuts[i] + n) - extra(cuts[i]);
            }
            // A row can cross several materials. Keep it when the combined
            // allocation improves, even if one material overshoots slightly.
            let before: usize = added.keys().map(|s| counts[s].abs_diff(goals[s])).sum();
            let after: usize = added
                .iter()
                .map(|(s, n)| (counts[s] + n).abs_diff(goals[s]))
                .sum();
            if after >= before {
                continue;
            }
            chosen.extend(row.iter().copied());
            if check_each {
                let trial = split_rows(layout, chosen.clone(), budget)?;
                match trial {
                    Some(trial) if admit(&trial, budget)? => best = Some(trial),
                    _ => {
                        for e in row {
                            chosen.remove(e);
                        }
                        continue;
                    }
                }
            }
            for (slot, n) in added {
                *counts.entry(slot).or_default() += n;
            }
            count += gain;
            for (i, n) in delta {
                cuts[i] += n;
            }
        }
        if check_each || chosen.is_empty() {
            return Ok(best);
        }
        match split_rows(layout, chosen, budget)? {
            Some(trial) if admit(&trial, budget)? => Ok(Some(trial)),
            _ => Ok(None),
        }
    };
    if let Some(candidate) = select(false)? {
        return Ok(Some(candidate));
    }
    select(true)
}

fn split_rows(
    layout: &Layout,
    split: BTreeSet<Edge>,
    budget: &Budget,
) -> Result<Option<Layout>, Error> {
    let Layout {
        points,
        faces,
        labels,
    } = layout;
    let edge = crate::vector::edge;
    let mut coords = points.clone();
    let mut mids = BTreeMap::new();
    for (a, b) in split {
        mids.insert((a, b), coords.len());
        coords.push(std::array::from_fn(|k| (points[a][k] + points[b][k]) * 0.5));
    }
    let (mut polys, mut slots) = (Vec::new(), Vec::new());
    for (f, &label) in faces.iter().zip(labels) {
        budget.check()?;
        // The new vertex on each side of the quad, if any.
        let cuts: [Option<usize>; 4] =
            std::array::from_fn(|i| mids.get(&edge(f[i], f[(i + 1) % 4])).copied());
        match cuts {
            [None, None, None, None] => polys.push(f.clone()),
            [Some(a), None, Some(b), None] => {
                polys.extend([vec![a, f[1], f[2], b], vec![b, f[3], f[0], a]]);
            }
            [None, Some(a), None, Some(b)] => {
                polys.extend([vec![a, f[2], f[3], b], vec![b, f[0], f[1], a]]);
            }
            [Some(p), Some(q), Some(r), Some(s)] => {
                let c = coords.len();
                coords.push(std::array::from_fn(|k| {
                    f.iter().map(|&v| points[v][k]).sum::<f64>() * 0.25
                }));
                polys.extend([
                    vec![f[0], p, c, s],
                    vec![f[1], q, c, p],
                    vec![f[2], r, c, q],
                    vec![f[3], s, c, r],
                ]);
            }
            _ => return Ok(None),
        }
        slots.resize(polys.len(), label);
    }
    Ok((polys.len() <= 65536).then_some(Layout {
        points: coords,
        faces: polys,
        labels: slots,
    }))
}

/// Tile between independently sampled contours using just their vertices. The
/// shortest path through pairs of contour stations selects which side advances.
pub fn bridge_contours(
    a: &[Point64],
    b: &[Point64],
    budget: &Budget,
) -> Result<Option<Vec<Vec<usize>>>, Error> {
    let (m, n) = (a.len(), b.len());
    if (m + n) % 2 != 0 || m.saturating_mul(n) > 65536 {
        return Ok(None);
    }
    let pts: Vec<_> = a.iter().chain(b).map(|p| p.map(|x| x as f32)).collect();
    let mut starts = (0..n).collect::<Vec<_>>();
    starts.sort_by(|&i, &j| distance(a[0], b[i]).total_cmp(&distance(a[0], b[j])));
    let mut best = None;
    let mut best_cost = f64::INFINITY;
    for offset in starts.into_iter().take(4) {
        let lower = |i: usize| i % m;
        let upper = |j: usize| m + (offset + n - j % n) % n;
        let steps = [(1, 1), (2, 0), (0, 2)].map(|(first, second)| Advance { first, second });
        let cell = |i: usize, j: usize, s: usize| match s {
            0 => [lower(i), lower(i + 1), upper(j + 1), upper(j)],
            1 => [lower(i), lower(i + 1), lower(i + 2), upper(j)],
            _ => [lower(i), upper(j + 2), upper(j + 1), upper(j)],
        };
        let at = |i: usize, j: usize| i * (n + 1) + j;
        let mut cost = vec![f64::INFINITY; (n + 1) * (m + 1)];
        let mut prev = vec![0; cost.len()];
        cost[0] = 0.;
        for i in 0..=m {
            budget.check()?;
            for j in 0..=n {
                let base = cost[at(i, j)];
                if !base.is_finite() {
                    continue;
                }
                for (s, step) in steps.iter().enumerate() {
                    if i + step.first > m || j + step.second > n {
                        continue;
                    }
                    let q = cell(i, j, s);
                    let poly = q.map(|k| pts[k]);
                    if !crate::face_checks::valid(&poly) {
                        continue;
                    }
                    let mut penalty = 0f64;
                    for k in 0..4 {
                        let u = sub(poly[(k + 3) % 4], poly[k]).map(f64::from);
                        let v = sub(poly[(k + 1) % 4], poly[k]).map(f64::from);
                        let x = cross(u, v);
                        penalty = penalty
                            .max((dot(u, u) + dot(v, v)) / (2. * dot(x, x).sqrt()).max(1e-20));
                    }
                    let score = base + penalty.ln_1p();
                    let to = at(i + step.first, j + step.second);
                    if score < cost[to] {
                        cost[to] = score;
                        prev[to] = s;
                    }
                }
            }
        }
        if cost[at(m, n)] >= best_cost {
            continue;
        }
        let mut faces = Vec::new();
        let (mut i, mut j) = (m, n);
        while i + j > 0 {
            let s = prev[at(i, j)];
            i -= steps[s].first;
            j -= steps[s].second;
            faces.push(cell(i, j, s).to_vec());
        }
        // Across the cyclic cut the same spoke can be visited twice. Only the
        // two prescribed contours may be boundary edges of the stitched band.
        let mut owners = BTreeMap::new();
        for f in &faces {
            for (a, b) in edges(f) {
                let (count, balance) = owners.entry((a.min(b), a.max(b))).or_insert((0i32, 0i32));
                *count += 1;
                *balance += if a < b { 1 } else { -1 };
            }
        }
        let on_loop = |x: usize, y: usize| {
            if x < m && y < m {
                y == x + 1 || x == 0 && y == m - 1
            } else if x >= m && y >= m {
                y == x + 1 || x == m && y == m + n - 1
            } else {
                false
            }
        };
        if owners.iter().all(|(&(a, b), &(count, balance))| {
            if on_loop(a, b) {
                count == 1
            } else {
                count == 2 && balance == 0
            }
        }) && crate::band_intersection::valid(&pts, &faces, budget)?
        {
            best_cost = cost[at(m, n)];
            best = Some(faces);
        }
    }
    Ok(best)
}

/// Rows between two contours: the new positions and the quads indexing them.
pub struct ContourMesh {
    pub points: Vec<Point64>,
    pub quads: Vec<Vec<usize>>,
}

/// Interpolate row positions at equal arc-length stations on each contour, then
/// project to the band's own surface. Only the attachment rows use mesh indices.
pub fn contour_rows(
    a: &[Point64],
    b: &[Point64],
    count: usize,
    inset: bool,
    surface: &crate::surface_projector::TriangleDistance,
    budget: &Budget,
) -> Result<Option<ContourMesh>, Error> {
    if count == 0 || count.saturating_mul(a.len() + b.len()) > 131072 {
        return Ok(None);
    }
    let mut points: Vec<_> = a.iter().chain(b).copied().collect();
    if inset && a.len() == b.len() {
        // Pick one cyclic correspondence for the entire band. Independent joins
        // between successive rows can change partners and interrupt a spoke.
        let n = a.len();
        let mut start = 0;
        let mut best = f64::INFINITY;
        for offset in 0..n {
            budget.check()?;
            let cost = (0..n)
                .map(|i| distance(a[i], b[(offset + n - i) % n]).powi(2))
                .sum();
            if cost < best {
                (best, start) = (cost, offset);
            }
        }
        let mut prior: Vec<_> = (0..n).collect();
        let mut faces = Vec::with_capacity(count * n);
        for row in 1..=count {
            let mut next = Vec::with_capacity(n);
            for (i, p) in a.iter().enumerate() {
                let j = (start + n - i) % n;
                if row == count {
                    next.push(n + j);
                } else {
                    let t = row as f64 / count as f64;
                    let point = std::array::from_fn(|k| (p[k] + t * (b[j][k] - p[k])) as f32);
                    next.push(points.len());
                    points.push(surface.nearest(point, budget)?.point.map(f64::from));
                }
            }
            for i in 0..n {
                let j = (i + 1) % n;
                faces.push(vec![prior[i], prior[j], next[j], next[i]]);
            }
            prior = next;
        }
        return Ok(Some(ContourMesh {
            points,
            quads: faces,
        }));
    }
    if count == 1 {
        return Ok(bridge_contours(a, b, budget)?.map(|quads| ContourMesh { points, quads }));
    }
    let lengths = |ring: &[Point64]| {
        let mut arc = vec![0.];
        for (&p, &q) in ring.iter().zip(ring.iter().cycle().skip(1)) {
            arc.push(arc.last().unwrap() + distance(p, q));
        }
        arc
    };
    let sample = |ring: &[Point64], arc: &[f64], t: f64| {
        let d = t.rem_euclid(1.) * arc[ring.len()];
        let k = arc
            .partition_point(|x| *x <= d)
            .saturating_sub(1)
            .min(ring.len() - 1);
        let f = (d - arc[k]) / (arc[k + 1] - arc[k]).max(1e-30);
        std::array::from_fn::<_, 3, _>(|i| {
            ring[k][i] + f * (ring[(k + 1) % ring.len()][i] - ring[k][i])
        })
    };
    let (la, lb) = (lengths(a), lengths(b));
    let mut phase = 0.;
    let mut best = f64::INFINITY;
    for &offset in &lb[..b.len()] {
        budget.check()?;
        let t = offset / lb[b.len()].max(1e-30);
        let cost = (0..32)
            .map(|k| {
                let u = k as f64 / 32.;
                distance(sample(a, &la, u), sample(b, &lb, t - u)).powi(2)
            })
            .sum();
        if cost < best {
            best = cost;
            phase = t;
        }
    }
    let mut prior = (0..a.len()).collect::<Vec<_>>();
    let mut faces = Vec::new();
    for r in 1..=count {
        let t = r as f64 / count as f64;
        let mut next = if r == count {
            (a.len()..points.len().min(a.len() + b.len()))
                .rev()
                .collect::<Vec<_>>()
        } else {
            let raw = (1. - t) * a.len() as f64 + t * b.len() as f64;
            let n = 2 * ((raw - (a.len() % 2) as f64) * 0.5).round() as usize + a.len() % 2;
            let mut ring = Vec::with_capacity(n);
            for k in 0..n {
                let u = k as f64 / n as f64;
                let (p, q) = (sample(a, &la, u), sample(b, &lb, phase - u));
                let v = std::array::from_fn(|i| (p[i] + t * (q[i] - p[i])) as f32);
                ring.push(points.len());
                points.push(surface.nearest(v, budget)?.point.map(f64::from));
            }
            ring
        };
        let p = prior.iter().map(|&v| points[v]).collect::<Vec<_>>();
        next.reverse();
        let q = next.iter().map(|&v| points[v]).collect::<Vec<_>>();
        let Some(row) = bridge_contours(&p, &q, budget)? else {
            return Ok(None);
        };
        for f in row {
            faces.push(
                f.into_iter()
                    .map(|v| {
                        if v < p.len() {
                            prior[v]
                        } else {
                            next[v - p.len()]
                        }
                    })
                    .collect(),
            );
        }
        next.reverse();
        prior = next;
    }
    Ok(Some(ContourMesh {
        points,
        quads: faces,
    }))
}

pub fn target_width(source: &Layout, target: f64) -> f64 {
    let area = source
        .faces
        .iter()
        .map(|f| crate::fill_score::area(&source.points, f))
        .sum::<f64>();
    (area / target.max(1.)).sqrt().max(1e-12)
}

/// Remove redundant samples on a generated seam and repave the incident faces on
/// both sides. A chord must satisfy the same curve test as whole-disk transfers.
pub fn coarsen_interfaces(
    layout: &Layout,
    rim: usize,
    target: f64,
    budget: &Budget,
) -> Result<Option<Layout>, Error> {
    let Layout {
        points,
        faces,
        labels,
    } = layout;
    let Some(crate::material_crossings::Arcs { paths: arcs, .. }) =
        crate::material_crossings::arcs(points, faces, labels, rim, budget)?
    else {
        return Ok(None);
    };
    let mut incident = vec![Vec::new(); points.len()];
    for (i, f) in faces.iter().enumerate() {
        for &v in f {
            incident[v].push(i);
        }
    }
    let mut removed = std::collections::BTreeSet::new();
    let mut added = Vec::new();
    for mut path in arcs.into_values() {
        if path.len() < 4 {
            continue;
        }
        if path.first() == path.last() {
            if path.len() < 6 {
                continue;
            }
            path.extend_from_within(1..3);
        }
        for w in path.windows(4) {
            budget.check()?;
            let (a, b) = (w[1], w[2]);
            if a < rim || b < rim {
                continue;
            }
            let local: std::collections::BTreeSet<_> =
                incident[a].iter().chain(&incident[b]).copied().collect();
            if !local.is_disjoint(&removed) {
                continue;
            }
            let old = w.iter().map(|&v| points[v]).collect::<Vec<_>>();
            if crate::material_crossings::fit(&old, &[old[0], old[3]], budget)?.is_none() {
                continue;
            }
            let mut sides = BTreeMap::<i32, Vec<Vec<usize>>>::new();
            for &f in &local {
                sides.entry(labels[f]).or_default().push(faces[f].clone());
            }
            if sides.len() != 2 {
                continue;
            }
            let mut fill = Vec::new();
            for (slot, rows) in sides {
                let loops = domain_loops(&rows, &vec![slot; rows.len()], budget)?;
                if loops.len() != 1 || loops[0].loops.len() != 1 {
                    break;
                }
                let cycle = &loops[0].loops[0];
                if !cycle.contains(&a) || !cycle.contains(&b) {
                    break;
                }
                let ring: Vec<_> = cycle
                    .iter()
                    .copied()
                    .filter(|&v| v != a && v != b)
                    .collect();
                if ring.len() < 4 || ring.len() % 2 != 0 {
                    break;
                }
                let coords: Vec<_> = ring.iter().map(|&v| points[v].map(|x| x as f32)).collect();
                let origin = coords[0];
                let mut normal = [0.; 3];
                for edge in coords[1..].windows(2) {
                    let n = cross(sub(edge[0], origin), sub(edge[1], origin));
                    for k in 0..3 {
                        normal[k] += n[k];
                    }
                }
                let normal = crate::vector::mathutils_normalized(normal);
                let Some(quads) = topopatch_geometry::faces(&coords, normal, || budget.check())?
                else {
                    break;
                };
                fill.push((
                    slot,
                    quads
                        .into_iter()
                        .map(|q| q.into_iter().map(|i| ring[i]).collect::<Vec<_>>())
                        .collect::<Vec<_>>(),
                ));
            }
            if fill.len() != 2 {
                continue;
            }
            let count = faces.len() - removed.len() + added.len();
            let next = count - local.len() + fill.iter().map(|(_, fs)| fs.len()).sum::<usize>();
            if (next as f64 - target).abs() >= (count as f64 - target).abs() {
                continue;
            }
            removed.extend(local);
            for (slot, fs) in fill {
                added.extend(fs.into_iter().map(|f| (f, slot)));
            }
        }
    }
    if removed.is_empty() {
        return Ok(None);
    }
    let mut remap: BTreeMap<usize, usize> = (0..rim).map(|v| (v, v)).collect();
    let mut pts = points[..rim].to_vec();
    let mut polygons = Vec::new();
    let mut slots = Vec::new();
    for (f, slot) in faces
        .iter()
        .enumerate()
        .filter(|(i, _)| !removed.contains(i))
        .map(|(i, f)| (f, labels[i]))
        .chain(added.iter().map(|(f, s)| (f, *s)))
    {
        polygons.push(
            f.iter()
                .map(|&v| {
                    *remap.entry(v).or_insert_with(|| {
                        pts.push(points[v]);
                        pts.len() - 1
                    })
                })
                .collect(),
        );
        slots.push(slot);
    }
    Ok(Some(Layout {
        points: pts,
        faces: polygons,
        labels: slots,
    }))
}

/// Split a material edge on both sides of an independently generated layout. Each
/// adjacent quad transitions from three edge segments back to one at its far edge.
pub fn refine_interfaces(
    layout: &Layout,
    target: f64,
    width: f64,
    budget: &Budget,
) -> Result<Option<Layout>, Error> {
    let wanted = ((target - layout.faces.len() as f64) / 6.).round() as usize;
    if wanted == 0 {
        return Ok(None);
    }
    let owners = interface_owners(layout, budget)?;
    let mut candidates = Vec::new();
    for ((a, b), [first, second]) in owners {
        let d = sub(layout.points[a], layout.points[b]);
        // A three-way split improves logarithmic spacing only above sqrt(3) widths.
        let squared = dot(d, d);
        if squared > 3. * width * width {
            candidates.push(LongInterface {
                squared,
                split: InterfaceSplit {
                    a,
                    b,
                    first,
                    second,
                },
            });
        }
    }
    candidates.sort_by(|x, y| (y.squared.total_cmp(&x.squared)).then(x.split.a.cmp(&y.split.a)));
    subdivide_interfaces(
        layout,
        candidates.into_iter().map(|long| long.split),
        wanted,
        budget,
    )
}

pub fn interface_count(layout: &Layout, budget: &Budget) -> Result<usize, Error> {
    let mut owners = BTreeMap::new();
    let mut count = 0;
    for (face, &label) in layout.faces.iter().zip(&layout.labels) {
        budget.check()?;
        for (a, b) in edges(face) {
            let edge = crate::vector::edge(a, b);
            if let Some(previous) = owners.insert(edge, label) {
                count += usize::from(previous != label);
            }
        }
    }
    Ok(count)
}

fn interface_owners(layout: &Layout, budget: &Budget) -> Result<BTreeMap<Edge, [usize; 2]>, Error> {
    let mut owners = BTreeMap::<Edge, Vec<usize>>::new();
    for (i, face) in layout.faces.iter().enumerate() {
        budget.check()?;
        for (a, b) in edges(face) {
            owners.entry((a.min(b), a.max(b))).or_default().push(i);
        }
    }
    Ok(owners
        .into_iter()
        .filter_map(|(edge, fs)| {
            let [i, j] = fs[..] else { return None };
            (layout.labels[i] != layout.labels[j]
                && layout.faces[i].len() == 4
                && layout.faces[j].len() == 4)
                .then_some((edge, [i, j]))
        })
        .collect())
}

/// Refine an interface edge when its row cannot reach another part of the
/// patch without splitting the exterior rim. Terminate the three new
/// segments in the adjacent quads and apply the edit to the full mirror orbit.
pub fn refine_open_interfaces<T>(
    layout: &Layout,
    boundary: usize,
    width: f64,
    masks: &[u8],
    admit: impl Fn(&Layout, &Budget) -> Result<Option<T>, Error>,
    budget: &Budget,
) -> Result<Option<T>, Error> {
    if width <= 0. {
        return Ok(None);
    }
    let owners = interface_owners(layout, budget)?;
    let points = &layout.points;
    let Some(maps) = crate::reflection::generated_maps(
        boundary,
        points,
        &layout.faces,
        masks,
        crate::reflection::MIRROR_DISTANCE,
        budget.remaining(),
    )?
    else {
        return Ok(None);
    };
    let mut visited = BTreeSet::new();
    let mut candidates = Vec::new();
    for &(a, b) in owners.keys() {
        budget.check()?;
        if visited.contains(&(a, b)) {
            continue;
        }
        let orbit: BTreeSet<_> = std::iter::once((a, b))
            .chain(maps.iter().map(|map| crate::vector::edge(map[a], map[b])))
            .collect();
        visited.extend(orbit.iter().copied());
        let mut used_faces = BTreeSet::new();
        let mut pairs = Vec::new();
        let mut gain = 0.;
        for &(a, b) in &orbit {
            let Some(&[first, second]) = owners.get(&(a, b)) else {
                break;
            };
            if !used_faces.insert(first) || !used_faces.insert(second) {
                break;
            }
            let d = distance(points[a], points[b]);
            if d > 0. {
                gain += d * ((d / width).ln().abs() - (d / (3. * width)).ln().abs());
            }
            pairs.push(InterfaceSplit {
                a,
                b,
                first,
                second,
            });
        }
        if pairs.len() == orbit.len() && gain > 0. && layout.faces.len() + 6 * pairs.len() <= 65536
        {
            candidates.push(OpenInterface {
                gain,
                splits: pairs,
            });
        }
    }
    candidates.sort_by(|a, b| (b.gain.total_cmp(&a.gain)).then_with(|| a.splits.cmp(&b.splits)));
    for OpenInterface { splits: pairs, .. } in candidates {
        let count = pairs.len();
        if let Some(trial) = subdivide_interfaces(layout, pairs.into_iter(), count, budget)?
            && let Some(accepted) = admit(&trial, budget)?
        {
            return Ok(Some(accepted));
        }
    }
    Ok(None)
}

fn subdivide_interfaces(
    layout: &Layout,
    candidates: impl Iterator<Item = InterfaceSplit>,
    wanted: usize,
    budget: &Budget,
) -> Result<Option<Layout>, Error> {
    let Layout {
        mut points,
        mut faces,
        mut labels,
    } = layout.clone();
    let mut used = vec![false; faces.len()];
    let mix = |a: Point64, b: Point64, t: f64| std::array::from_fn(|k| a[k] + t * (b[k] - a[k]));
    let mut added = 0;
    for InterfaceSplit {
        a,
        b,
        first: i,
        second: j,
    } in candidates
    {
        budget.check()?;
        if used[i] || used[j] {
            continue;
        }
        if faces.len() + 6 > 65536 {
            break;
        }
        let p = points.len();
        points.extend([
            mix(points[a], points[b], 1. / 3.),
            mix(points[a], points[b], 2. / 3.),
        ]);
        for f in [i, j] {
            used[f] = true;
            let q = &faces[f];
            let k = (0..4)
                .find(|&k| [a, b].contains(&q[k]) && [a, b].contains(&q[(k + 1) % 4]))
                .unwrap();
            let (x, y, c, d) = (q[k], q[(k + 1) % 4], q[(k + 2) % 4], q[(k + 3) % 4]);
            let (l, r) = if x == a { (p, p + 1) } else { (p + 1, p) };
            let u = points.len();
            points.extend([
                mix(points[l], mix(points[d], points[c], 1. / 3.), 0.5),
                mix(points[r], mix(points[d], points[c], 2. / 3.), 0.5),
            ]);
            faces[f] = vec![x, l, u, d];
            faces.extend([
                vec![l, r, u + 1, u],
                vec![r, y, c, u + 1],
                vec![u, u + 1, c, d],
            ]);
            labels.extend([labels[f]; 3]);
        }
        added += 1;
        if added == wanted {
            break;
        }
    }
    Ok((added > 0).then_some(Layout {
        points,
        faces,
        labels,
    }))
}
