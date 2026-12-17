// SPDX-License-Identifier: CC0-1.0
//! Density-guided changes to shared closed material contours and their quad rows.
use crate::{
    Point64,
    budget::Budget,
    errors::Error,
    material_crossings::Layout as Labeled,
    material_layout::{domain_loops, edges},
    vector::{cross, distance, dot, sub},
};
use std::collections::{BTreeMap, BTreeSet};
type Edge = (usize, usize);

/// Bisect a closed row in a generated patch when that improves the spacing
/// along the material curves it crosses. Open rows would split the exterior rim.
pub(crate) fn split_crossing_rows(
    layout: &Labeled,
    width: f64,
    budget: &Budget,
) -> Result<Option<Labeled>, Error> {
    let (points, faces, labels) = layout;
    if width <= 0. || faces.iter().any(|f| f.len() != 4) {
        return Ok(None);
    }
    let edge = crate::vector::edge;
    let mut links = BTreeMap::<Edge, Vec<(Edge, i32)>>::new();
    for (f, &label) in faces.iter().zip(labels) {
        budget.check()?;
        for i in 0..4 {
            links
                .entry(edge(f[i], f[(i + 1) % 4]))
                .or_default()
                .push((edge(f[(i + 2) % 4], f[(i + 3) % 4]), label));
        }
    }
    let mut seen = BTreeSet::new();
    let mut split = BTreeSet::new();
    for (&seed, owners) in &links {
        if owners.len() != 2 || owners[0].1 == owners[1].1 || seen.contains(&seed) {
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
            if neighbors.len() == 2 && neighbors[0].1 != neighbors[1].1 {
                let d = distance(points[e.0], points[e.1]);
                if d > 0. {
                    gain += d * ((d / width).ln().abs() - (d / (2. * width)).ln().abs());
                }
            }
            row.push(e);
            pending.extend(neighbors.iter().map(|(other, _)| *other));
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

fn material_goals(layout: &Labeled, wanted: usize) -> BTreeMap<i32, usize> {
    let mut areas = BTreeMap::new();
    for (cell, &slot) in layout.1.iter().zip(&layout.2) {
        *areas.entry(slot).or_insert(0.) += face_area(&layout.0, cell);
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
pub(crate) fn densify_closed_rows(
    layout: &Labeled,
    boundary: usize,
    target: f64,
    masks: &[u8],
    admit: impl Fn(&Labeled, &Budget) -> Result<bool, Error>,
    budget: &Budget,
) -> Result<Option<Labeled>, Error> {
    let (points, faces, _) = layout;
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
    let mut links = BTreeMap::<Edge, Vec<(Edge, usize)>>::new();
    for (i, f) in faces.iter().enumerate() {
        budget.check()?;
        for j in 0..4 {
            links
                .entry(edge(f[j], f[(j + 1) % 4]))
                .or_default()
                .push((edge(f[(j + 2) % 4], f[(j + 3) % 4]), i));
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
            pending.extend(links[&e].iter().map(|&(v, _)| v));
            pending.extend(maps.iter().map(|map| edge(map[e.0], map[e.1])));
        }
        if closed {
            let mean = row
                .iter()
                .map(|&(a, b)| distance(points[a], points[b]))
                .sum::<f64>()
                / row.len() as f64;
            rows.push((mean, row));
        }
    }
    rows.sort_by(|a, b| b.0.total_cmp(&a.0));
    let goals = material_goals(layout, target.round() as usize);
    let select = |check_each: bool| -> Result<Option<Labeled>, Error> {
        let mut counts = BTreeMap::<i32, usize>::new();
        for &slot in &layout.2 {
            *counts.entry(slot).or_default() += 1;
        }
        let mut cuts = vec![0; faces.len()];
        let mut chosen = BTreeSet::new();
        let mut count = faces.len();
        let mut best = None;
        for (_, row) in &rows {
            budget.check()?;
            let mut delta = BTreeMap::<usize, usize>::new();
            for e in row {
                for &(_, i) in &links[e] {
                    *delta.entry(i).or_default() += 1;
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
                *added.entry(layout.2[i]).or_default() += extra(cuts[i] + n) - extra(cuts[i]);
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

/// Add one face per nonoverlapping pair of quads. A station on the old
/// common edge and three spokes fill the unchanged six-edge outline.
/// Coherent row insertion takes precedence over this density adjustment.
pub(crate) fn densify_quad_pairs(
    mut layout: Labeled,
    target: f64,
    conflicts: impl Fn(&Labeled, &Budget) -> Result<BTreeSet<usize>, Error>,
    budget: &Budget,
) -> Result<Labeled, Error> {
    let wanted = target.round().min(65536.) as usize;
    let goals = material_goals(&layout, wanted);
    while layout.1.len() < wanted {
        let (points, cells, labels) = &layout;
        let mut owners = BTreeMap::<Edge, (usize, usize)>::new();
        let mut choices = Vec::new();
        for (i, face) in cells.iter().enumerate() {
            budget.check()?;
            for (k, (a, b)) in edges(face).enumerate() {
                let edge = crate::vector::edge(a, b);
                let Some((j, position)) = owners.insert(edge, (i, k)) else {
                    continue;
                };
                if labels[i] != labels[j] {
                    continue;
                }
                let Some(rim) = crate::band_build::quad_pair_rim(&cells[j], face, position) else {
                    continue;
                };
                let corners = rim.map(|v| points[v]);
                let normal = |p: Point64, q: Point64, r: Point64| cross(sub(q, p), sub(r, p));
                let area = |n: Point64| dot(n, n).sqrt();
                let [p, q, _, s, t, _] = corners;
                let (x, y) = (normal(p, q, s), normal(s, t, p));
                let (side_a, side_b) = (area(x), area(y));
                if side_a * side_b <= 0. || dot(x, y) <= 0.95 * side_a * side_b {
                    continue;
                }
                let station = std::array::from_fn(|axis| 0.5 * (p[axis] + s[axis]));
                let mut best = None;
                for start in 0..=1 {
                    let mut smallest = f64::INFINITY;
                    let mut largest: f64 = 0.;
                    let mut valid = true;
                    for turn in [0, 2, 4] {
                        let at = |d: usize| corners[(start + turn + d) % 6];
                        let quad = [at(0), at(1), at(2), station].map(|p| p.map(|v| v as f32));
                        let tri = normal(at(0), at(1), station);
                        let surface = area(tri) + area(normal(at(1), at(2), station));
                        if surface <= 0. || dot(tri, x) <= 0. || !crate::face_checks::valid(&quad) {
                            valid = false;
                            break;
                        }
                        smallest = smallest.min(surface);
                        largest = largest.max(surface);
                    }
                    let rating = smallest / largest;
                    if valid && best.is_none_or(|(old, _)| rating > old) {
                        best = Some((rating, start));
                    }
                }
                if let Some((balance, start)) = best {
                    choices.push(((side_a + side_b) * balance, i, j, rim, start, station));
                }
            }
        }
        choices.sort_by(|a, b| b.0.total_cmp(&a.0).then((a.1, a.2).cmp(&(b.1, b.2))));
        // Remove only pairs involved in a failed check, then refill the batch
        // from the remaining choices and validate the result as a whole.
        let mut respect_area = true;
        loop {
            let mut counts = BTreeMap::new();
            for &slot in labels {
                *counts.entry(slot).or_insert(0usize) += 1;
            }
            let mut groups = Vec::new();
            let mut next = layout.clone();
            let mut used = BTreeSet::new();
            for &(_, i, j, rim, start, station) in &choices {
                budget.check()?;
                if next.1.len() == wanted {
                    break;
                }
                if used.contains(&i) || used.contains(&j) {
                    continue;
                }
                let count = counts.get_mut(&labels[i]).unwrap();
                if respect_area && *count >= goals[&labels[i]] {
                    continue;
                }
                *count += 1;
                groups.push((i, j, next.1.len()));
                used.extend([i, j]);
                let v = next.0.len();
                next.0.push(station);
                let [a, b, c] = [0, 2, 4].map(|k| {
                    let at = |d: usize| rim[(k + start + d) % 6];
                    vec![at(0), at(1), at(2), v]
                });
                next.1[i] = a;
                next.1[j] = b;
                next.1.push(c);
                next.2.push(next.2[i]);
            }
            if groups.is_empty() {
                if respect_area {
                    respect_area = false;
                    continue;
                }
                return Ok(layout);
            }
            let blocked = conflicts(&next, budget)?;
            if blocked.is_empty() {
                layout = next;
                break;
            }
            let refused: BTreeSet<_> = groups
                .into_iter()
                .filter(|&(i, j, k)| [i, j, k].iter().any(|u| blocked.contains(u)))
                .map(|(i, j, _)| (i, j))
                .collect();
            if refused.is_empty() {
                return Ok(layout);
            }
            choices.retain(|entry| !refused.contains(&(entry.1, entry.2)));
        }
    }
    Ok(layout)
}

fn split_rows(
    layout: &Labeled,
    split: BTreeSet<Edge>,
    budget: &Budget,
) -> Result<Option<Labeled>, Error> {
    let (points, faces, labels) = layout;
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
        let cuts: Vec<_> = (0..4)
            .filter_map(|i| mids.get(&edge(f[i], f[(i + 1) % 4])).map(|&v| (i, v)))
            .collect();
        match cuts.as_slice() {
            [] => polys.push(f.clone()),
            &[(i, a), (j, b)] if j == i + 2 => {
                polys.extend([vec![a, f[i + 1], f[j], b], vec![b, f[(j + 1) % 4], f[i], a]]);
            }
            [_, _, _, _] => {
                let c = coords.len();
                coords.push(std::array::from_fn(|k| {
                    f.iter().map(|&v| points[v][k]).sum::<f64>() * 0.25
                }));
                polys.extend((0..4).map(|i| vec![f[i], cuts[i].1, c, cuts[(i + 3) % 4].1]));
            }
            _ => return Ok(None),
        }
        slots.resize(polys.len(), label);
    }
    Ok((polys.len() <= 65536).then_some((coords, polys, slots)))
}

/// Tile between independently sampled contours using just their vertices. The
/// shortest path through pairs of contour stations selects which side advances.
pub(crate) fn bridge_contours(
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
        let steps = [(1, 1), (2, 0), (0, 2)];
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
                for (s, &(di, dj)) in steps.iter().enumerate() {
                    if i + di > m || j + dj > n {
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
                    let to = at(i + di, j + dj);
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
            i -= steps[s].0;
            j -= steps[s].1;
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

type ContourMesh = (Vec<Point64>, Vec<Vec<usize>>);

/// Interpolate row positions at equal arc-length stations on each contour, then
/// project to the band's own surface. Only the attachment rows use mesh indices.
pub(crate) fn contour_rows(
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
                    points.push(surface.nearest(point, budget)?.0.map(f64::from));
                }
            }
            for i in 0..n {
                let j = (i + 1) % n;
                faces.push(vec![prior[i], prior[j], next[j], next[i]]);
            }
            prior = next;
        }
        return Ok(Some((points, faces)));
    }
    if count == 1 {
        return Ok(bridge_contours(a, b, budget)?.map(|f| (points, f)));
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
                points.push(surface.nearest(v, budget)?.0.map(f64::from));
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
    Ok(Some((points, faces)))
}

fn face_area(points: &[Point64], f: &[usize]) -> f64 {
    let mut sum = [0.; 3];
    for pair in f[1..].windows(2) {
        let n = cross(
            sub(points[pair[0]], points[f[0]]),
            sub(points[pair[1]], points[f[0]]),
        );
        for k in 0..3 {
            sum[k] += n[k];
        }
    }
    dot(sum, sum).sqrt() * 0.5
}

pub(crate) fn target_width(source: &Labeled, target: f64) -> f64 {
    let area = source
        .1
        .iter()
        .map(|f| face_area(&source.0, f))
        .sum::<f64>();
    (area / target.max(1.)).sqrt().max(1e-12)
}

/// Remove redundant samples on a generated seam and repave the incident faces on
/// both sides. A chord must satisfy the same curve test as whole-disk transfers.
pub(crate) fn coarsen_interfaces(
    layout: &Labeled,
    rim: usize,
    target: f64,
    budget: &Budget,
) -> Result<Option<Labeled>, Error> {
    let (points, faces, labels) = layout;
    let Some((arcs, _)) = crate::material_crossings::arcs(points, faces, labels, rim, budget)?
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
                if loops.len() != 1 || loops[0].1.len() != 1 {
                    break;
                }
                let cycle = &loops[0].1[0];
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
                let Some(quads) =
                    crate::density_plan::minimum::faces(&coords, normal, || budget.check())?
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
    Ok(Some((pts, polygons, slots)))
}

/// Split a material edge on both sides of an independently generated layout. Each
/// adjacent quad transitions from three edge segments back to one at its far edge.
pub(crate) fn refine_interfaces(
    layout: &Labeled,
    target: f64,
    width: f64,
    budget: &Budget,
) -> Result<Option<Labeled>, Error> {
    let wanted = ((target - layout.1.len() as f64) / 6.).round() as usize;
    if wanted == 0 {
        return Ok(None);
    }
    let owners = interface_owners(layout, budget)?;
    let mut candidates = Vec::new();
    for ((a, b), [i, j]) in owners {
        let d = sub(layout.0[a], layout.0[b]);
        // A three-way split improves logarithmic spacing only above sqrt(3) widths.
        let squared = dot(d, d);
        if squared > 3. * width * width {
            candidates.push((squared, a, b, i, j));
        }
    }
    candidates.sort_by(|a, b| b.0.total_cmp(&a.0).then(a.1.cmp(&b.1)));
    subdivide_interfaces(
        layout,
        candidates.into_iter().map(|(_, a, b, i, j)| (a, b, i, j)),
        wanted,
        budget,
    )
}

pub(crate) fn interface_count(layout: &Labeled, budget: &Budget) -> Result<usize, Error> {
    let mut owners = BTreeMap::new();
    let mut count = 0;
    for (face, &label) in layout.1.iter().zip(&layout.2) {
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

fn interface_owners(
    layout: &Labeled,
    budget: &Budget,
) -> Result<BTreeMap<Edge, [usize; 2]>, Error> {
    let mut owners = BTreeMap::<Edge, Vec<usize>>::new();
    for (i, face) in layout.1.iter().enumerate() {
        budget.check()?;
        for (a, b) in edges(face) {
            owners.entry((a.min(b), a.max(b))).or_default().push(i);
        }
    }
    Ok(owners
        .into_iter()
        .filter_map(|(edge, fs)| {
            let [i, j] = fs[..] else { return None };
            (layout.2[i] != layout.2[j] && layout.1[i].len() == 4 && layout.1[j].len() == 4)
                .then_some((edge, [i, j]))
        })
        .collect())
}

/// Refine an interface edge when its row cannot reach another part of the
/// patch without splitting the exterior rim. Terminate the three new
/// segments in the adjacent quads and apply the edit to the full mirror orbit.
pub(crate) fn refine_open_interfaces<T>(
    layout: &Labeled,
    boundary: usize,
    width: f64,
    masks: &[u8],
    admit: impl Fn(&Labeled, &Budget) -> Result<Option<T>, Error>,
    budget: &Budget,
) -> Result<Option<T>, Error> {
    if width <= 0. {
        return Ok(None);
    }
    let owners = interface_owners(layout, budget)?;
    let points = &layout.0;
    let Some(maps) = crate::reflection::generated_maps(
        boundary,
        points,
        &layout.1,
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
            let Some(&[i, j]) = owners.get(&(a, b)) else {
                break;
            };
            if !used_faces.insert(i) || !used_faces.insert(j) {
                break;
            }
            let d = distance(points[a], points[b]);
            if d > 0. {
                gain += d * ((d / width).ln().abs() - (d / (3. * width)).ln().abs());
            }
            pairs.push((a, b, i, j));
        }
        if pairs.len() == orbit.len() && gain > 0. && layout.1.len() + 6 * pairs.len() <= 65536 {
            candidates.push((gain, pairs));
        }
    }
    candidates.sort_by(|a, b| b.0.total_cmp(&a.0).then(a.1.cmp(&b.1)));
    for (_, pairs) in candidates {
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
    layout: &Labeled,
    candidates: impl Iterator<Item = (usize, usize, usize, usize)>,
    wanted: usize,
    budget: &Budget,
) -> Result<Option<Labeled>, Error> {
    let (mut points, mut faces, mut labels) = layout.clone();
    let mut used = vec![false; faces.len()];
    let mix = |a: Point64, b: Point64, t: f64| std::array::from_fn(|k| a[k] + t * (b[k] - a[k]));
    let mut added = 0;
    for (a, b, i, j) in candidates {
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
    Ok((added > 0).then_some((points, faces, labels)))
}
