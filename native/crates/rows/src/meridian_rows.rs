// SPDX-License-Identifier: CC0-1.0
//! Whole inset contours sampled along connected sections of the measured 3D surface.
use super::{
    Budget, DiskInput, Error, Mirror, Point, RowFill, RowInset, RowSource, area, cap, cross, dot,
    length, mix, perimeter, sub, verified,
};
use crate::vector::{add, mathutils_normalized, mean, scale};
use std::collections::HashMap;

pub struct Profile {
    path: Vec<Point>,
    arc: Vec<f64>,
}

/// A sharp turn along a profile: its arc-length fraction and one minus the cosine of the
/// turn.
#[derive(Clone, Copy)]
struct Bend {
    position: f64,
    turn: f64,
}

impl Profile {
    fn new(path: Vec<Point>) -> Self {
        let mut arc = vec![0.];
        for pair in path.windows(2) {
            arc.push(arc.last().unwrap() + length(pair[0], pair[1]));
        }
        Self { path, arc }
    }
    pub fn at(&self, t: f64) -> Point {
        let distance = t * self.arc.last().unwrap();
        let i = self
            .arc
            .partition_point(|&s| s < distance)
            .clamp(1, self.path.len() - 1);
        mix(
            self.path[i - 1],
            self.path[i],
            (distance - self.arc[i - 1]) / (self.arc[i] - self.arc[i - 1]),
        )
    }
    /// Slide along the physical seam to minimize the bend of the two mirrored
    /// edges. Adjacent rows own disjoint intervals, even at a tight turn.
    fn nearest_between(&self, neighbor: Point, lower: f64, upper: f64) -> Point {
        let length = *self.arc.last().unwrap();
        let (lo, hi) = (lower * length, upper * length);
        let begin = self
            .arc
            .partition_point(|&x| x < lo)
            .clamp(1, self.path.len() - 1);
        let end = self
            .arc
            .partition_point(|&x| x < hi)
            .clamp(begin, self.path.len() - 1);
        let (mut best_distance, mut best) = (f64::INFINITY, self.at(lower));
        for i in begin..=end {
            let a = self.path[i - 1];
            let d = sub(self.path[i], a);
            let span = self.arc[i] - self.arc[i - 1];
            let t = f64::from(dot(sub(neighbor, a), d)) / span.powi(2);
            let t = t.clamp(
                ((lo - self.arc[i - 1]) / span).clamp(0., 1.),
                ((hi - self.arc[i - 1]) / span).clamp(0., 1.),
            );
            let p = mix(a, self.path[i], t);
            let distance = super::length(p, neighbor);
            if distance < best_distance {
                (best_distance, best) = (distance, p);
            }
        }
        best
    }
    fn bends(&self) -> Vec<Bend> {
        (1..self.path.len() - 1)
            .filter_map(|i| {
                let a = mathutils_normalized(sub(self.path[i], self.path[i - 1]));
                let b = mathutils_normalized(sub(self.path[i + 1], self.path[i]));
                let turn = 1. - f64::from(dot(a, b));
                let t = self.arc[i] / self.arc.last().unwrap();
                (turn > 0.08 && t > 0.001 && t < 0.999).then_some(Bend { position: t, turn })
            })
            .collect()
    }
}

/// A rim station's profile toward the pole.
struct Section {
    rim: usize,
    profile: Profile,
}

pub fn profile(
    source: &RowSource,
    start: Point,
    pole: Point,
    normal: Point,
    eps: f64,
    budget: &Budget,
) -> Result<Option<Profile>, Error> {
    type Key = (usize, usize);
    let mut coords = HashMap::<Key, Point>::new();
    let mut links = HashMap::<Key, Vec<Key>>::new();
    for (index, tri) in source.triangles.iter().enumerate() {
        if index % 256 == 0 {
            budget.check()?;
        }
        let ids = source.ids[index];
        let h = tri.map(|p| f64::from(dot(sub(p, start), normal)));
        if h.iter().all(|v| v.abs() <= eps) {
            continue;
        }
        let mut ends = Vec::with_capacity(2);
        for i in 0..3 {
            let j = (i + 1) % 3;
            if h[i].abs() <= eps {
                let key = (ids[i], ids[i]);
                coords.insert(key, tri[i]);
                ends.push(key);
            } else if h[j].abs() > eps && h[i].is_sign_negative() != h[j].is_sign_negative() {
                let (a, b) = if h[i] < 0. { (i, j) } else { (j, i) };
                let key = (ids[i].min(ids[j]), ids[i].max(ids[j]));
                coords.insert(key, mix(tri[a], tri[b], h[a] / (h[a] - h[b])));
                ends.push(key);
            }
        }
        if let [a, b] = ends[..]
            && a != b
        {
            for (from, to) in [(a, b), (b, a)] {
                let adjacent = links.entry(from).or_default();
                if !adjacent.contains(&to) {
                    adjacent.push(to);
                }
            }
        }
    }
    let mut path = vec![start];
    // A rim station may fall inside an edge. An ambiguous start cannot
    // establish which of two touching sheets owns the section.
    /// A section crossing near the start and its distance from it.
    struct Nearby {
        distance: f64,
        key: Key,
    }
    let mut nearby: Vec<_> = links
        .keys()
        .map(|k| Nearby {
            distance: length(coords[k], start),
            key: *k,
        })
        .filter(|near| near.distance <= eps * 8.)
        .collect();
    nearby.sort_unstable_by(|a, b| a.distance.total_cmp(&b.distance));
    let Some(&Nearby {
        distance,
        key: mut cur,
    }) = nearby.first()
    else {
        return Ok(None);
    };
    if nearby.get(1).is_some_and(|near| near.distance == distance) {
        return Ok(None);
    }
    let mut prev = None;
    while let Some(neighbors) = links.get(&cur) {
        let mut next = neighbors.iter().copied().filter(|&k| Some(k) != prev);
        let Some(k) = next.next() else {
            break;
        };
        if next.next().is_some() || path.len() > links.len() {
            break;
        }
        let a = coords[&cur];
        let b = coords[&k];
        let d = sub(b, a);
        let t = (dot(sub(pole, a), d) / dot(d, d)).clamp(0., 1.);
        if length(mix(a, b, f64::from(t)), pole) <= eps * 8. {
            if length(a, pole) > eps {
                path.push(pole);
            } else {
                *path.last_mut().unwrap() = pole;
            }
            return Ok((path.len() > 1).then(|| Profile::new(path)));
        }
        path.push(b);
        prev = Some(cur);
        cur = k;
    }
    Ok(None)
}

#[allow(clippy::too_many_arguments)]
pub fn build(
    disk: &DiskInput,
    source: &RowSource,
    rim: &[Point],
    partners: &[usize],
    axis: usize,
    additional: &[Mirror],
    slot: i32,
    masks: &[u8],
    axes: &[usize],
    factor: Option<f64>,
    spacing: usize,
    inset: Option<RowInset>,
    budget: &Budget,
) -> Result<Option<RowFill>, Error> {
    let n = rim.len();
    let fixed: Vec<_> = (0..n).filter(|&i| partners[i] == i).collect();
    let [seam, other] = fixed[..] else {
        return Ok(None);
    };
    if n < 6 || (seam + n / 2) % n != other {
        return Ok(None);
    }
    let on_intersection = |p: &mut Point| {
        p[axis] = 0.;
        for mirror in additional {
            p[mirror.axis] = 0.;
        }
    };
    let mut center = mean(rim.iter().copied());
    on_intersection(&mut center);
    let mut up = disk.normal;
    on_intersection(&mut up);
    up = mathutils_normalized(up);
    if dot(up, up) < 0.5 {
        up = mathutils_normalized(
            (0..n)
                .map(|i| cross(sub(rim[i], center), sub(rim[(i + 1) % n], center)))
                .fold([0.; 3], add),
        );
        on_intersection(&mut up);
        up = mathutils_normalized(up);
    }
    let radius = source
        .triangles
        .iter()
        .flatten()
        .map(|&p| length(p, center))
        .fold(0., f64::max);
    if radius <= 0. || dot(up, up) < 0.5 {
        return Ok(None);
    }
    let eps = radius * 1e-6;
    let reach = 2. * radius;
    let mut poles = Vec::new();
    for sign in [1., -1.] {
        let origin = add(center, scale(up, sign * reach));
        if let Some(mut p) = source.guide.ray_point(
            origin,
            scale(up, -sign),
            2. * reach as f32,
            budget,
            &mut Vec::new(),
        )? {
            on_intersection(&mut p);
            poles.push(p);
        }
    }
    let Some(pole) = poles
        .into_iter()
        .max_by(|&a, &b| length(a, center).total_cmp(&length(b, center)))
    else {
        return Ok(None);
    };
    let mut profiles = Vec::new();
    for (i, &p) in rim.iter().enumerate() {
        if partners[i] != i && p[axis] < 0. {
            continue;
        }
        if additional
            .iter()
            .any(|mirror| mirror.correspondence.rim[i] != i && p[mirror.axis] < 0.)
        {
            continue;
        }
        let mut normal = mathutils_normalized(cross(sub(p, pole), up));
        if partners[i] == i {
            normal = [0.; 3];
            normal[axis] = 1.;
        }
        for mirror in additional {
            if mirror.correspondence.rim[i] == i {
                normal = [0.; 3];
                normal[mirror.axis] = 1.;
            }
        }
        let Some(path) = profile(source, p, pole, normal, eps, budget)? else {
            if crate::budget::tracing() {
                eprintln!("whole rings: section {i} does not connect to pole {pole:?}");
            }
            return Ok(None);
        };
        for mirror in additional {
            let partner = mirror.correspondence.rim[i];
            if partner != i {
                let mirrored = path
                    .path
                    .iter()
                    .map(|&p| {
                        let mut q = p;
                        q[mirror.axis] = -q[mirror.axis];
                        q
                    })
                    .collect();
                profiles.push(Section {
                    rim: partner,
                    profile: Profile::new(mirrored),
                });
            }
        }
        profiles.push(Section {
            rim: i,
            profile: path,
        });
    }
    if profiles.len() != n / 2 + 1 {
        return Ok(None);
    }
    let fan = inset.is_some_and(|inset| !inset.grid);
    let target = factor.map_or_else(
        || source.area / (spacing.max(1) as f64 * perimeter(rim) / n as f64).powi(2),
        |f| f * disk.faces.len() as f64,
    );
    // Estimate the circumference away from the fixed rim, where expanding
    // profiles may need twice as many stations to keep the cells near square.
    let mut mean_perimeter = 0.;
    for t in [0.2, 0.4, 0.6, 0.8] {
        let mut contour = vec![[0.; 3]; n];
        for &Section {
            rim: i,
            ref profile,
        } in &profiles
        {
            let mut v = profile.at(t);
            contour[i] = v;
            v[axis] = -v[axis];
            contour[partners[i]] = v;
        }
        mean_perimeter += perimeter(&contour) * 0.25;
    }
    let desired = mean_perimeter / (source.area / target).sqrt();
    let doubled = n.is_multiple_of(4)
        && inset.is_none()
        && desired > 1.5 * n as f64
        && target > (n * n / 4 + 4 * n) as f64;
    let stations = if doubled { 2 * n } else { n };
    let w = (2 * (stations / 8)).max(2);
    let h = stations / 2 - w;
    let core = if fan { stations } else { w * h };
    let rows = inset
        .and_then(|inset| inset.loops.count())
        .unwrap_or_else(|| {
            ((target - core as f64 + if doubled { n as f64 / 2. } else { 0. }) / stations as f64)
                .round()
                .max(1.) as usize
        });
    if rows.saturating_mul(stations).saturating_add(core) > 65536 {
        return Ok(None);
    }
    let intervals = if fan {
        rows + 1
    } else {
        rows + (w.min(h) / 2).max(1)
    };
    // Assign a separate row to each shared sharp turn. Two close turns often
    // bound a thin lip and must survive even when the surrounding rows are coarse.
    let mut bends: Vec<_> = profiles
        .iter()
        .map(|section| section.profile.bends())
        .collect();
    let count = bends
        .iter()
        .map(Vec::len)
        .min()
        .unwrap_or(0)
        .min(intervals - 1);
    for turns in &mut bends {
        turns.sort_by(|a, b| b.turn.total_cmp(&a.turn));
        turns.truncate(count);
        turns.sort_by(|a, b| a.position.total_cmp(&b.position));
    }
    let at_turn = |j: usize, k: usize| {
        if k == 0 {
            0.
        } else if k > count {
            1.
        } else {
            bends[j][k - 1].position
        }
    };
    // Density controls physical cell area. Integrate a narrow strip on each
    // side of each profile, so long and short sides can advance at different
    // speeds between the same crease rows.
    const SAMPLES: usize = 16;
    let mut cumulative = Vec::new();
    let mut whole_area = vec![0.];
    let cells = |row: f64| {
        let strip = stations as f64 * row.min(rows as f64);
        let cap = if row <= rows as f64 {
            0.
        } else {
            let left = (intervals as f64 - row) / (intervals - rows) as f64;
            core as f64 * (1. - left * left)
        };
        strip + cap
    };
    if factor.is_some() {
        let mut previous = rim.to_vec();
        for k in 0..=count {
            budget.check()?;
            let mut areas = vec![[0.; SAMPLES + 1]; profiles.len()];
            let mut total = 0.;
            for step in 1..=SAMPLES {
                let mut next = vec![[0.; 3]; n];
                for (
                    j,
                    &Section {
                        rim: i,
                        ref profile,
                    },
                ) in profiles.iter().enumerate()
                {
                    let (a, b) = (at_turn(j, k), at_turn(j, k + 1));
                    let mut q = profile.at(a + (b - a) * step as f64 / SAMPLES as f64);
                    next[i] = q;
                    q[axis] = -q[axis];
                    next[partners[i]] = q;
                }
                let bands = (0..n)
                    .map(|i| {
                        let o = (i + 1) % n;
                        area(&[
                            [previous[i], previous[o], next[o]],
                            [previous[i], next[o], next[i]],
                        ])
                    })
                    .collect::<Vec<_>>();
                for (j, section) in profiles.iter().enumerate() {
                    let i = section.rim;
                    areas[j][step] = areas[j][step - 1] + (bands[i] + bands[(i + n - 1) % n]) * 0.5;
                }
                total += bands.iter().sum::<f64>();
                previous = next;
            }
            cumulative.push(areas);
            whole_area.push(whole_area[k] + total);
        }
    }
    let mut stops = vec![0];
    for i in 0..count {
        let mut positions = bends.iter().map(|v| v[i].position).collect::<Vec<_>>();
        positions.sort_by(f64::total_cmp);
        let desired = if cumulative.is_empty() {
            (intervals as f64 * positions[positions.len() / 2]).round() as usize
        } else {
            let wanted = cells(intervals as f64) * whole_area[i + 1] / whole_area.last().unwrap();
            (0..=intervals)
                .min_by(|&a, &b| {
                    (cells(a as f64) - wanted)
                        .abs()
                        .total_cmp(&(cells(b as f64) - wanted).abs())
                })
                .unwrap()
        };
        stops.push(desired.clamp(stops[i] + 1, intervals - count + i));
    }
    stops.push(intervals);
    let station = |row: f64, j: usize| {
        let segment = stops
            .partition_point(|&k| (k as f64) < row)
            .clamp(1, stops.len() - 1);
        let (lo, hi) = (stops[segment - 1] as f64, stops[segment] as f64);
        let mut t = (row - lo) / (hi - lo);
        if !cumulative.is_empty() {
            let area = &cumulative[segment - 1][j];
            let desired = (cells(row) - cells(lo)) / (cells(hi) - cells(lo)) * area[SAMPLES];
            let i = area.partition_point(|&v| v < desired).clamp(1, SAMPLES);
            t = ((i - 1) as f64
                + ((desired - area[i - 1]) / (area[i] - area[i - 1]).max(f64::MIN_POSITIVE))
                    .clamp(0., 1.))
                / SAMPLES as f64;
        }
        at_turn(j, segment - 1) + (at_turn(j, segment) - at_turn(j, segment - 1)) * t
    };
    let mut points = rim.to_vec();
    let mut faces = Vec::new();
    let mut last = (0..n).collect::<Vec<_>>();
    for row in 1..=rows {
        budget.check()?;
        let start = points.len();
        points.resize(start + n, [0.; 3]);
        for (
            j,
            &Section {
                rim: i,
                ref profile,
            },
        ) in profiles.iter().enumerate()
        {
            let t = station(row as f64, j);
            let mut v = profile.at(t);
            if partners[i] == i {
                v[axis] = 0.;
            }
            points[start + i] = v;
            v[axis] = -v[axis];
            points[start + partners[i]] = v;
        }
        let current = if doubled {
            let mut indices = vec![0; stations];
            for i in 0..n {
                indices[2 * i] = start + i;
                let j = (i + 1) % n;
                if rim[i][axis] + rim[j][axis] < 0. {
                    continue;
                }
                let mut q = source
                    .guide
                    .nearest(mix(points[start + i], points[start + j], 0.5), budget)?
                    .point;
                let index = points.len();
                points.push(q);
                q[axis] = -q[axis];
                points.push(q);
                indices[2 * i + 1] = index;
                indices[2 * partners[j] + 1] = index + 1;
            }
            indices
        } else {
            (start..start + n).collect()
        };
        if !stops.contains(&row) {
            for (
                j,
                &Section {
                    rim: i,
                    ref profile,
                },
            ) in profiles
                .iter()
                .enumerate()
                .filter(|(_, section)| partners[section.rim] == section.rim)
            {
                let k = i * (stations / n);
                let t = station(row as f64, j);
                let lo = t * 0.55 + station((row - 1) as f64, j) * 0.45;
                let hi = t * 0.55 + station((row + 1) as f64, j) * 0.45;
                let mut p = profile.nearest_between(points[current[(k + 1) % stations]], lo, hi);
                p[axis] = 0.;
                points[current[k]] = p;
            }
        }
        if last.len() == current.len() {
            for j in 0..stations {
                let k = (j + 1) % stations;
                faces.push(vec![last[j], last[k], current[k], current[j]]);
            }
        } else {
            // Two outer edges meet four inner edges. Align the even stations
            // with the seam so each transition has a reflected counterpart.
            for j in (0..n).step_by(2) {
                let a = (seam + j) % n;
                let b = (a + 1) % n;
                let c = (a + 2) % n;
                let inner = |k| (2 * a + k) % stations;
                faces.push(vec![last[a], last[b], current[inner(1)], current[inner(0)]]);
                faces.push(vec![last[b], last[c], current[inner(4)], current[inner(3)]]);
                faces.push(vec![
                    last[b],
                    current[inner(3)],
                    current[inner(2)],
                    current[inner(1)],
                ]);
            }
        }
        last = current;
    }
    if fan {
        let end = points.len();
        points.push(pole);
        for j in 0..n {
            faces.push(vec![last[j], last[(j + 1) % n], end]);
        }
    } else {
        let start = points.len();
        last.rotate_left((seam * (stations / n) + stations - w / 2) % stations);
        let grid = cap(&last, w, &mut points, &mut faces, None, &mut |_, _| Ok(()))?;
        let mut profile_index = vec![0; n];
        for (j, section) in profiles.iter().enumerate() {
            profile_index[section.rim] = j;
            profile_index[partners[section.rim]] = j;
        }
        let corner_index = (seam * (stations / n) + stations - w / 2) % stations;
        // The rectangular cap already has its connectivity. Locate its inner
        // rows along the remaining physical profiles, including any lip that
        // falls inside the cap when few surrounding rings were requested.
        let on_profile = |index: usize, row: f64| {
            let j = profile_index[index];
            let mut p = profiles[j].profile.at(station(row, j));
            if profiles[j].rim != index {
                p[axis] = -p[axis];
            }
            p
        };
        for y in 1..h {
            for x in 1..=w / 2 {
                let i = grid[y * (w + 1) + x];
                let j = grid[y * (w + 1) + w - x];
                if i < start {
                    continue;
                }
                let u = 2. * x as f64 / w as f64 - 1.;
                let v = 2. * y as f64 / h as f64 - 1.;
                let radius = u.abs().max(v.abs());
                let mut q = if radius < 1e-12 {
                    pole
                } else {
                    let (bx, by) = (
                        (1. + u / radius) * w as f64 * 0.5,
                        (1. + v / radius) * h as f64 * 0.5,
                    );
                    let offset = if by <= 1e-9 {
                        bx
                    } else if bx >= w as f64 - 1e-9 {
                        w as f64 + by
                    } else if by >= h as f64 - 1e-9 {
                        (2 * w + h) as f64 - bx
                    } else {
                        stations as f64 - by
                    };
                    let pos = (corner_index as f64 + offset) / (stations / n) as f64;
                    let k = pos.floor() as usize % n;
                    let row = rows as f64 + (1. - radius) * (intervals - rows) as f64;
                    let guess = mix(
                        on_profile(k, row),
                        on_profile((k + 1) % n, row),
                        pos.fract(),
                    );
                    source.guide.nearest(guess, budget)?.point
                };
                if i == j {
                    q[axis] = 0.;
                }
                points[i] = q;
                q[axis] = -q[axis];
                points[j] = q;
            }
        }
    }
    for mirror in additional {
        let k = mirror.axis;
        let mapping = match crate::reflection::extend_map(
            &mirror.correspondence.rim,
            points.len(),
            &faces,
            Some(budget),
        ) {
            Ok(Some(map)) => map,
            Err(Error::Timeout) => return Err(Error::Timeout),
            _ => return Ok(None),
        };
        for (i, &j) in mapping.iter().enumerate().skip(n) {
            if i == j {
                points[i][k] = 0.;
            } else if i < j {
                let (from, to) = if points[i][k] >= points[j][k] {
                    (i, j)
                } else {
                    (j, i)
                };
                let mut p = points[from];
                p[k] = -p[k];
                points[to] = p;
            }
        }
    }
    let labels = vec![slot; faces.len()];
    match verified(
        n,
        points,
        faces,
        labels,
        masks,
        axes,
        &[],
        source.area,
        source,
        budget,
    ) {
        Ok(fill)
            if crate::region_context::untangle::layout_clear(
                &disk.source,
                &disk.ring,
                &disk.faces,
                &fill.layout.input.points,
                &fill.layout.input.faces,
                budget,
            )? =>
        {
            if crate::budget::tracing() {
                eprintln!("whole surface rings: {rows} rows, {core} cap faces");
            }
            Ok(Some(RowFill { fill, rows }))
        }
        Ok(_) => Ok(None),
        Err(error @ Error::Solve { .. }) => {
            if crate::budget::tracing() {
                eprintln!("whole rings: {error:?}");
            }
            Ok(None)
        }
        Err(e) => Err(e),
    }
}
