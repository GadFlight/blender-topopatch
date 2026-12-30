// SPDX-License-Identifier: CC0-1.0
//! Build a planning surface with a common resampled contour for both adjacent domains.
use super::{
    Budget, DiskInput, Error, Fault, Joined, Layout, MaterialRegion, Options, RegionContext,
    domain_loops, recovery_disk,
};
use crate::Point64;
use std::collections::BTreeMap;
use std::collections::BTreeSet;
use std::sync::Arc;

/// A planning surface with evened material domains, its face slots and mirror maps.
struct Evened {
    ctx: Arc<RegionContext>,
    labels: Vec<i32>,
    axes: crate::source_constraints::Maps,
}

/// A planning surface with resampled shared contours, its face slots and mirror maps, and
/// the crossings that coordinate the domains along those contours.
struct Resampled {
    ctx: Arc<RegionContext>,
    labels: Vec<i32>,
    axes: crate::source_constraints::Maps,
    crossings: crate::material_flow::Crossings,
}

fn single(points: &[Point64]) -> Vec<crate::Point> {
    points.iter().map(|p| p.map(|x| x as f32)).collect()
}

fn resampled_sources(patch: &RegionContext) -> &crate::layout_checks::ResampledSources {
    &patch
        .row_cache
        .of::<crate::disk_input::RowCache>()
        .resampled
}

/// The single-axis maps among a planning surface's reflections.
fn axis_maps(
    masks: &[u8],
    partners: impl IntoIterator<Item = Vec<usize>>,
) -> crate::source_constraints::Maps {
    Arc::new(
        masks
            .iter()
            .zip(partners)
            .filter(|(mask, _)| mask.count_ones() == 1)
            .map(|(mask, map)| crate::region_context::AxisMap {
                axis: mask.trailing_zeros() as usize,
                map: crate::region_context::MirrorRows::from_cases(
                    map.into_iter().map(crate::row_case::Mirrored::Partner),
                ),
            })
            .collect(),
    )
}

/// A protected reflection of the source: the axes it flips, one bit each, and every
/// source vertex's partner.
struct Reflected {
    mask: u8,
    partners: Vec<usize>,
}

impl Reflected {
    fn image(&self, p: Point64) -> Point64 {
        std::array::from_fn(|k| {
            if self.mask & (1 << k) != 0 {
                -p[k]
            } else {
                p[k]
            }
        })
    }
}

/// A part of a contour, by its source vertices, and the stations that replace them.
struct Stretch {
    path: Vec<usize>,
    stations: Vec<usize>,
}

/// The place on a path farthest from its chord, and how far that is.
struct Bend {
    gap: f64,
    at: usize,
}

/// Contours being resampled. Each mirrored contour is cut where the mirror fixes it, and only
/// one stretch of every mirrored set is spaced. The others are its exact images.
struct Contours<'a> {
    source: &'a [Point64],
    mirrors: Vec<Reflected>,
    /// Straighter bends than this times the target width are not kept.
    width: f64,
    points: Vec<Point64>,
    /// The station each replaced source vertex became.
    merge: BTreeMap<usize, usize>,
    /// Stations added inside a source edge, from its lower vertex to its higher one.
    insert: BTreeMap<(usize, usize), Vec<usize>>,
    drawn: BTreeMap<BTreeSet<usize>, Stretch>,
}

impl Contours<'_> {
    /// Cut a contour at the vertices of the mirrors that reverse it.
    fn stretches(&self, mut path: Vec<usize>, closed: bool) -> Vec<Vec<usize>> {
        if closed {
            path.pop();
        }
        let members: BTreeSet<_> = path.iter().copied().collect();
        let mut fixed = BTreeSet::new();
        for Reflected { partners, .. } in &self.mirrors {
            if path.iter().all(|&v| members.contains(&partners[v]))
                && path.iter().any(|&v| partners[v] != v)
            {
                fixed.extend(path.iter().copied().filter(|&v| partners[v] == v));
            }
        }
        if closed {
            // Choose a geometric origin so sorting vertex IDs or subdividing a straight
            // segment cannot rotate the whole layout.
            let start = (0..path.len())
                .filter(|&i| fixed.is_empty() || fixed.contains(&path[i]))
                .min_by(|&i, &j| {
                    crate::vector::point_cmp(&self.source[path[i]], &self.source[path[j]])
                })
                .unwrap();
            path.rotate_left(start);
            path.push(path[0]);
        }
        let last = path.len() - 1;
        let mut result = Vec::new();
        let mut from = 0;
        for i in 1..=last {
            if i == last || fixed.contains(&path[i]) {
                result.push(path[from..=i].to_vec());
                from = i;
            }
        }
        result
    }

    /// Resample a contour with `count` stations, or with more where its shape needs them and
    /// `flexible` allows it. Returns its stations in order, its first one again at the end
    /// when it is closed.
    fn resample(
        &mut self,
        path: Vec<usize>,
        count: usize,
        closed: bool,
        flexible: bool,
        budget: &Budget,
    ) -> Result<Option<Vec<usize>>, Error> {
        let stretches = self.stretches(path, closed);
        let parts = stretches.len();
        if !flexible && !count.is_multiple_of(parts) {
            return Ok(None);
        }
        let mut result = Vec::new();
        for path in stretches {
            let key: BTreeSet<_> = path.iter().copied().collect();
            let mut stations = match self.copy(&key) {
                Some(stations) => stations,
                None => {
                    let Some(stations) =
                        self.space(&path, count, parts, closed, flexible, budget)?
                    else {
                        return Ok(None);
                    };
                    stations
                }
            };
            self.drawn.insert(
                key,
                Stretch {
                    path: path.clone(),
                    stations: stations.clone(),
                },
            );
            if stations[0] != path[0] {
                stations.reverse();
            }
            if !result.is_empty() {
                stations.remove(0);
            }
            result.extend(stations);
        }
        Ok(Some(result))
    }

    /// Reflect a stretch that is already spaced onto the one with these source vertices.
    fn copy(&mut self, wanted: &BTreeSet<usize>) -> Option<Vec<usize>> {
        let (mirror, from) = self.mirrors.iter().find_map(|mirror| {
            let image: BTreeSet<_> = wanted.iter().map(|&v| mirror.partners[v]).collect();
            self.drawn.get(&image).map(|from| (mirror, from))
        })?;
        // Spacing leaves only the first and last stations on their source positions.
        let ends = [from.stations[0], *from.stations.last().unwrap()];
        let mut images = BTreeMap::new();
        for &v in &from.stations {
            let w = mirror.partners.get(v).copied().unwrap_or_else(|| {
                self.points.push([0.; 3]);
                self.points.len() - 1
            });
            if !ends.contains(&v) {
                self.points[w] = mirror.image(self.points[v]);
            }
            images.insert(v, w);
        }
        for pair in from.path.windows(2) {
            let (a, b) = (pair[0], pair[1]);
            let (x, y) = (mirror.partners[a], mirror.partners[b]);
            let station = images[&self.merge[&a]];
            self.merge.insert(x, station);
            if let Some(between) = self.insert.get(&crate::vector::edge(a, b)) {
                let mut between: Vec<_> = between.iter().map(|v| images[v]).collect();
                if (a > b) != (x > y) {
                    between.reverse();
                }
                self.insert.insert(crate::vector::edge(x, y), between);
            }
        }
        Some(from.stations.iter().map(|v| images[v]).collect())
    }

    /// Space one of a contour's `parts` equal stretches, keeping its shape-defining turns and
    /// distributing the other stations by length.
    fn space(
        &mut self,
        path: &[usize],
        count: usize,
        parts: usize,
        closed: bool,
        flexible: bool,
        budget: &Budget,
    ) -> Result<Option<Vec<usize>>, Error> {
        let source = self.source;
        let n = path.len() - 1;
        let mut arc = vec![0.];
        for pair in path.windows(2) {
            arc.push(
                arc.last().unwrap() + crate::vector::distance(source[pair[0]], source[pair[1]]),
            );
        }
        if arc[n] <= 1e-12 {
            return Ok(None);
        }
        // Bends a regular polygon with this many sides also cuts off do not shape a loop.
        let rounding = if closed {
            let chord = arc[n] * parts as f64 / count.max(1) as f64;
            chord * (std::f64::consts::FRAC_PI_2 / count.max(3) as f64).tan() * 0.5
        } else {
            0.
        };
        let limit = (self.width * 0.08).max(rounding * 1.01);
        let mut spans = Vec::new();
        let mut pending = vec![(0, n)];
        while let Some((lo, hi)) = pending.pop() {
            budget.check()?;
            let (p, q) = (source[path[lo]], source[path[hi]]);
            let d = crate::vector::sub(q, p);
            let den = crate::vector::dot(d, d).max(1e-30);
            let worst = (lo + 1..hi)
                .map(|i| {
                    let t = (crate::vector::dot(crate::vector::sub(source[path[i]], p), d) / den)
                        .clamp(0., 1.);
                    Bend {
                        gap: crate::vector::distance(
                            source[path[i]],
                            std::array::from_fn(|k| p[k] + t * d[k]),
                        ),
                        at: i,
                    }
                })
                .max_by(|a, b| a.gap.total_cmp(&b.gap));
            if let Some(Bend { gap, at: i }) = worst
                && gap > limit
            {
                pending.push((i, hi));
                pending.push((lo, i));
            } else {
                spans.push((lo, hi));
            }
        }
        let desired = if flexible {
            let size = count
                .div_ceil(parts)
                .max(spans.len())
                .max(4_usize.div_ceil(parts));
            // The whole contour needs an even count.
            size + size * parts % 2
        } else {
            count / parts
        };
        if desired.saturating_mul(parts) > 65536 || desired < spans.len() {
            return Ok(None);
        }
        let mut pieces = vec![1; spans.len()];
        let mut longest = std::collections::BinaryHeap::new();
        for (i, &(lo, hi)) in spans.iter().enumerate() {
            longest.push(((arc[hi] - arc[lo]).to_bits(), i));
        }
        for _ in spans.len()..desired {
            budget.check()?;
            let (_, i) = longest.pop().unwrap();
            pieces[i] += 1;
            let (lo, hi) = spans[i];
            longest.push((((arc[hi] - arc[lo]) / pieces[i] as f64).to_bits(), i));
        }
        let mut stations = vec![path[0]];
        for ((lo, hi), segments) in spans.into_iter().zip(pieces) {
            let len = arc[hi] - arc[lo];
            if len <= 1e-15 {
                return Ok(None);
            }
            let station = |i: usize| {
                (((arc[i] - arc[lo]) / len * segments as f64).round() as usize).min(segments)
            };
            let mut reps = vec![None; segments + 1];
            for i in lo..=hi {
                let j = station(i);
                let err = (arc[i] - arc[lo] - len * j as f64 / segments as f64).abs();
                if reps[j].is_none_or(|(best, _)| err < best) {
                    reps[j] = Some((err, path[i]));
                }
            }
            reps[0] = Some((0., path[lo]));
            reps[segments] = Some((0., path[hi]));
            let mut vertices = Vec::new();
            for (j, rep) in reps.into_iter().enumerate() {
                let at = arc[lo] + len * j as f64 / segments as f64;
                let i = arc
                    .partition_point(|&x| x <= at)
                    .saturating_sub(1)
                    .clamp(lo, hi - 1);
                let t = ((at - arc[i]) / (arc[i + 1] - arc[i]).max(1e-30)).clamp(0., 1.);
                let v = rep.map(|(_, v)| v).unwrap_or_else(|| {
                    self.points.push([0.; 3]);
                    self.points.len() - 1
                });
                if j != 0 && j != segments {
                    self.points[v] = std::array::from_fn(|k| {
                        source[path[i]][k] * (1. - t) + source[path[i + 1]][k] * t
                    });
                }
                vertices.push(v);
            }
            stations.extend_from_slice(&vertices[1..]);
            for i in lo..hi {
                let (a, b) = (path[i], path[i + 1]);
                let (j, k) = (station(i), station(i + 1));
                self.merge.insert(a, vertices[j]);
                if k > j + 1 {
                    let mut between = vertices[j + 1..k].to_vec();
                    if a > b {
                        between.reverse();
                    }
                    self.insert.insert(crate::vector::edge(a, b), between);
                }
            }
        }
        Ok(Some(stations))
    }
}

/// Material domains resampled to shared contours.
pub trait EvenDomains {
    /// Make odd material domains even by inserting stations on shared curves.
    /// Each action inserts the full reflection orbit of one edge.
    fn even_material_domains(
        &self,
        source: &Layout,
        masks: &[u8],
        options: &Options,
        fixed_grid: bool,
        budget: &Budget,
    ) -> Result<Joined, Fault>;
}

impl EvenDomains for DiskInput {
    fn even_material_domains(
        &self,
        source: &Layout,
        masks: &[u8],
        options: &Options,
        fixed_grid: bool,
        budget: &Budget,
    ) -> Result<Joined, Fault> {
        let rim = self.ring.len();
        let trace = crate::budget::tracing();
        let prepared = (|| -> Result<Option<_>, Error> {
            let domains = domain_loops(&source.faces, &source.labels, budget)?;
            let mut domain_of = vec![0; source.faces.len()];
            let mut odd = BTreeSet::new();
            for (i, crate::material_domains::DomainLoops { members, loops }) in
                domains.iter().enumerate()
            {
                for &face in members {
                    domain_of[face] = i;
                }
                if loops.iter().map(Vec::len).sum::<usize>() % 2 != 0 {
                    odd.insert(i);
                }
            }
            let Some(partners) = crate::reflection::generated_maps(
                rim,
                &source.points,
                &source.faces,
                masks,
                crate::reflection::MIRROR_DISTANCE,
                budget.remaining(),
            )?
            else {
                return Ok(None);
            };
            let edge = crate::vector::edge;
            let mut owners = BTreeMap::<_, Vec<_>>::new();
            for (face, &domain) in source.faces.iter().zip(&domain_of) {
                budget.check()?;
                for (&a, &b) in face.iter().zip(face.iter().cycle().skip(1)) {
                    owners.entry(edge(a, b)).or_default().push(domain);
                }
            }
            /// Inserting a station on every edge of one shared reflection orbit: the
            /// shortest edge, the domains whose parity it flips and the orbit's edges.
            struct Action {
                length: f64,
                flips: BTreeSet<usize>,
                orbit: BTreeSet<(usize, usize)>,
            }
            /// One reduced parity row and the actions that combine into it.
            struct Pivot {
                row: BTreeSet<usize>,
                actions: BTreeSet<usize>,
            }
            let mut actions = Vec::new();
            for (&(a, b), domains) in &owners {
                if domains.len() != 2 || domains[0] == domains[1] {
                    continue;
                }
                let orbit: BTreeSet<_> = std::iter::once((a, b))
                    .chain(partners.iter().map(|map| edge(map[a], map[b])))
                    .collect();
                if orbit.first() != Some(&(a, b)) {
                    continue;
                }
                let mut flips = BTreeSet::new();
                for e in &orbit {
                    for &domain in &owners[e] {
                        if !flips.insert(domain) {
                            flips.remove(&domain);
                        }
                    }
                }
                if !flips.is_empty() {
                    let length = orbit
                        .iter()
                        .map(|&(a, b)| crate::vector::distance(source.points[a], source.points[b]))
                        .fold(f64::INFINITY, f64::min);
                    actions.push(Action {
                        length,
                        flips,
                        orbit,
                    });
                }
            }
            actions.sort_by(|a, b| b.length.total_cmp(&a.length).then(a.orbit.cmp(&b.orbit)));
            // Eliminate parity constraints over GF(2). A station can affect more
            // than two domains when its reflected edges lie in different regions.
            let mut basis = BTreeMap::<usize, Pivot>::new();
            for (i, Action { flips, .. }) in actions.iter().enumerate() {
                let mut flips = flips.clone();
                let mut chosen = BTreeSet::from([i]);
                while let Some(&pivot) = flips.first() {
                    budget.check()?;
                    if let Some(Pivot {
                        row,
                        actions: previous,
                    }) = basis.get(&pivot)
                    {
                        flips = flips.symmetric_difference(row).copied().collect();
                        chosen = chosen.symmetric_difference(previous).copied().collect();
                    } else {
                        basis.insert(
                            pivot,
                            Pivot {
                                row: flips,
                                actions: chosen,
                            },
                        );
                        break;
                    }
                }
            }
            let mut chosen = BTreeSet::new();
            while let Some(&pivot) = odd.first() {
                let Some(Pivot {
                    row,
                    actions: indices,
                }) = basis.get(&pivot)
                else {
                    return Ok(None);
                };
                odd = odd.symmetric_difference(row).copied().collect();
                chosen = chosen.symmetric_difference(indices).copied().collect();
            }
            if chosen.is_empty() {
                return Ok(None);
            }
            if trace {
                eprintln!(
                    "material parity repair: {} shared edge orbits",
                    chosen.len()
                );
            }
            let mut points = source.points.clone();
            let mut inserted = BTreeMap::new();
            for i in chosen {
                for &(a, b) in &actions[i].orbit {
                    inserted.insert((a, b), points.len());
                    points.push(std::array::from_fn(|k| {
                        0.5 * (source.points[a][k] + source.points[b][k])
                    }));
                }
            }
            let mut faces = Vec::new();
            let mut labels = Vec::new();
            for (face, &label) in source.faces.iter().zip(&source.labels) {
                budget.check()?;
                if !face
                    .iter()
                    .zip(face.iter().cycle().skip(1))
                    .any(|(&a, &b)| inserted.contains_key(&edge(a, b)))
                {
                    faces.push(face.clone());
                    labels.push(label);
                    continue;
                }
                // Inserted seam stations lie on the same source triangles.
                // Retessellating a warped source quad as an n-gon could change
                // the shape we are trying to preserve.
                let polygon: Vec<_> = face.iter().map(|&i| points[i].map(|p| p as f32)).collect();
                for triangle in crate::tessellation::polygon_checked(&polygon, &|| budget.check())?
                {
                    let triangle = triangle.map(|i| face[i]);
                    let mut expanded = Vec::new();
                    for (&a, &b) in triangle.iter().zip(triangle.iter().cycle().skip(1)) {
                        expanded.push(a);
                        expanded.extend(inserted.get(&edge(a, b)));
                    }
                    faces.push(expanded);
                    labels.push(label);
                }
            }
            let mut added: Vec<_> = inserted.iter().collect();
            added.sort_by_key(|&(_, &v)| v);
            let axes = axis_maps(
                masks,
                partners.into_iter().map(|mut map| {
                    let images: Vec<_> = added
                        .iter()
                        .map(|&(&(a, b), _)| inserted[&edge(map[a], map[b])])
                        .collect();
                    map.extend(images);
                    map
                }),
            );
            let ctx =
                resampled_sources(&self.source).source(rim, single(&points), faces, budget)?;
            Ok(Some(Evened { ctx, labels, axes }))
        })()?;
        let Some(Evened { ctx, labels, axes }) = prepared else {
            return Ok(Joined::none(false));
        };
        let mut options = Options {
            fit: recovery_disk::Options {
                allow_tris: false,
                ..options.fit.resampled(source.labels.len(), labels.len())
            },
        };
        if fixed_grid {
            options.fit.mode = "CONCENTRIC_GRID".into();
            options.fit.loops = crate::fill_options::Loops::Count(0);
        }
        let region = MaterialRegion {
            source: &ctx,
            ring: &(0..rim).collect::<Vec<_>>(),
            faces: &(0..labels.len()).collect(),
        };
        let parts = region.prepare_materials(
            labels,
            masks.to_vec(),
            &axes,
            None,
            &options,
            budget,
            false,
            None,
            false,
        )?;
        if trace {
            eprintln!(
                "material parity repair produced {} assembled layouts",
                parts
                    .choices
                    .iter()
                    .filter(|choice| !choice.is_empty())
                    .count(),
            );
        }
        let limited = parts.limited;
        Ok(Joined {
            inputs: parts.generated(),
            limited,
        })
    }
}

/// The temporary surface is only for the generators. Admission still
/// checks their joined faces against the actual retained mesh. `patch` holds the replaced faces.
pub(super) fn resampled_domains(
    patch: &RegionContext,
    rim: usize,
    source: &Layout,
    options: &Options,
    masks: &[u8],
    plan: crate::material_flow::Plan,
    budget: &Budget,
) -> Result<Joined, Fault> {
    let coordinated = plan.coordinated;
    let inset = matches!(options.fit.mode.as_str(), "CONCENTRIC" | "CONCENTRIC_GRID");
    let grid = plan.island && !inset;
    let prepared = (|| -> Result<Option<_>, Error> {
        let partners = crate::reflection::generated_maps(
            rim,
            &source.points,
            &source.faces,
            masks,
            crate::reflection::MIRROR_DISTANCE,
            budget.remaining(),
        )?;
        let Some(partners) = partners else {
            return Ok(None);
        };
        let mut contours = Contours {
            source: &source.points,
            mirrors: masks
                .iter()
                .zip(partners)
                .map(|(&mask, partners)| Reflected { mask, partners })
                .collect(),
            width: plan.width,
            points: source.points.clone(),
            merge: BTreeMap::new(),
            insert: BTreeMap::new(),
            drawn: BTreeMap::new(),
        };
        let mut crossings = crate::material_flow::Crossings::default();
        let mut expected = BTreeSet::new();
        let edge = |w: &[usize]| crate::vector::edge(w[0], w[1]);
        for crate::material_flow::PlannedPath {
            vertices,
            stations,
            closed,
        } in plan.paths
        {
            let Some(sampled) =
                contours.resample(vertices, stations, closed, !coordinated, budget)?
            else {
                return Ok(None);
            };
            if coordinated {
                expected.extend(sampled.windows(2).map(edge));
                crossings.schedule(&sampled, &contours.points);
            }
        }
        let Contours {
            points,
            merge,
            insert,
            ..
        } = contours;
        let mut rows = Vec::new();
        let mut labels = Vec::new();
        for (face, &slot) in source.faces.iter().zip(&source.labels) {
            budget.check()?;
            let mut row = Vec::new();
            for (&a, &b) in face.iter().zip(face.iter().cycle().skip(1)) {
                row.push(*merge.get(&a).unwrap_or(&a));
                if let Some(vs) = insert.get(&(a.min(b), a.max(b))) {
                    if a < b {
                        row.extend(vs);
                    } else {
                        row.extend(vs.iter().rev());
                    }
                }
            }
            row.dedup();
            if row.first() == row.last() {
                row.pop();
            }
            if row.len() < 3 {
                continue;
            }
            if row.iter().collect::<BTreeSet<_>>().len() != row.len() {
                return Ok(None);
            }
            rows.push(row);
            labels.push(slot);
        }
        // A collapsed face can erase a thin region or join two distinct arcs.
        if coordinated {
            let Some(crate::material_crossings::Arcs { paths: found, .. }) =
                crate::material_crossings::trace(&points, &rows, &labels, rim, false, budget)?
            else {
                return Ok(None);
            };
            let actual = found
                .values()
                .flat_map(|path| path.windows(2).map(edge))
                .collect::<BTreeSet<_>>();
            if expected != actual {
                return Ok(None);
            }
        }
        if labels.is_empty() {
            return Ok(None);
        }
        // A contour that crosses the mirror between two vertices has no mirrored stations.
        let Some(partners) = crate::reflection::generated_maps(
            rim,
            &points,
            &rows,
            masks,
            crate::reflection::MIRROR_DISTANCE,
            budget.remaining(),
        )?
        else {
            return Ok(None);
        };
        let axes = axis_maps(masks, partners);
        let ctx = resampled_sources(patch).source(rim, single(&points), rows, budget)?;
        Ok(Some(Resampled {
            ctx,
            labels,
            axes,
            crossings,
        }))
    })()?;
    let Some(Resampled {
        ctx,
        labels,
        axes,
        crossings,
    }) = prepared
    else {
        return Ok(Joined::none(false));
    };
    let region = MaterialRegion {
        source: &ctx,
        ring: &(0..rim).collect::<Vec<_>>(),
        faces: &(0..labels.len()).collect(),
    };
    let adjusted = Options {
        fit: options.fit.resampled(source.faces.len(), labels.len()),
    };
    let mut layouts = Vec::new();
    let mut limited = false;
    for (regular, compact) in [
        (true, Some(1)),
        (true, Some(2)),
        (true, Some(3)),
        (true, None),
        (false, None),
    ] {
        if (coordinated || inset) && compact.is_some() || regular && !grid && compact.is_none() {
            continue;
        }
        match region.prepare_materials(
            labels.clone(),
            masks.to_vec(),
            &axes,
            None,
            &adjusted,
            budget,
            regular && grid,
            compact,
            false,
        ) {
            Ok(parts) => {
                limited |= parts.limited;
                layouts.extend(parts.generated());
            }
            Err(e) if e.is_solve() => (),
            Err(e) if !layouts.is_empty() && e.is_timeout() => {
                limited = true;
                break;
            }
            Err(e) => return Err(e),
        }
    }
    // An empty result says nothing fits, which a search cut short has not shown.
    if limited && layouts.is_empty() {
        return Err(Error::Timeout.into());
    }
    if coordinated {
        let mut variants = Vec::new();
        for input in &layouts {
            match crate::material_flow::align(&crossings, &input.layout, rim, budget) {
                Ok(Some(g)) => variants.push(input.refined(g)),
                Ok(None) => (),
                Err(Error::Timeout) => {
                    limited = true;
                    break;
                }
                Err(e) => return Err(e.into()),
            }
        }
        layouts.extend(variants);
    }
    Ok(Joined {
        inputs: layouts,
        limited,
    })
}
