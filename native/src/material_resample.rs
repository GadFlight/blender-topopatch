// SPDX-License-Identifier: CC0-1.0
//! Build a planning surface with a common resampled contour for both adjacent domains.
use super::*;

impl DiskInput {
    /// Make odd material domains even by inserting stations on shared curves.
    /// Each action inserts the full reflection orbit of one edge.
    pub(super) fn even_material_domains(
        &self,
        py: Python<'_>,
        source: &Layout,
        masks: &[u8],
        options: &Options,
        fixed_grid: bool,
        budget: &Budget,
    ) -> PyResult<Vec<JoinedInput>> {
        let rim = self.ring.len();
        let trace = std::env::var_os("TOPOPATCH_TRACE_FILL_WORKFLOW").is_some();
        // The surface is pure geometry: build it without holding Python, which the
        // concurrent alternatives beside this one need.
        let prepared = py.detach(|| -> Result<Option<_>, Error> {
            let domains = domain_loops(&source.1, &source.2, budget)?;
            let mut domain_of = vec![0; source.1.len()];
            let mut odd = BTreeSet::new();
            for (i, (members, loops)) in domains.iter().enumerate() {
                for &face in members {
                    domain_of[face] = i;
                }
                if loops.iter().map(Vec::len).sum::<usize>() % 2 != 0 {
                    odd.insert(i);
                }
            }
            let Some(partners) = crate::reflection::generated_maps(
                rim,
                &source.0,
                &source.1,
                masks,
                crate::reflection::MIRROR_DISTANCE,
                budget.remaining(),
            )?
            else {
                return Ok(None);
            };
            let edge = crate::vector::edge;
            let mut owners = BTreeMap::<_, Vec<_>>::new();
            for (face, &domain) in source.1.iter().zip(&domain_of) {
                budget.check()?;
                for (&a, &b) in face.iter().zip(face.iter().cycle().skip(1)) {
                    owners.entry(edge(a, b)).or_default().push(domain);
                }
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
                        .map(|&(a, b)| crate::vector::distance(source.0[a], source.0[b]))
                        .fold(f64::INFINITY, f64::min);
                    actions.push((length, flips, orbit));
                }
            }
            actions.sort_by(|a, b| b.0.total_cmp(&a.0).then(a.2.cmp(&b.2)));
            // Eliminate parity constraints over GF(2). A station can affect more
            // than two domains when its reflected edges lie in different regions.
            let mut basis = BTreeMap::<usize, (BTreeSet<usize>, BTreeSet<usize>)>::new();
            for (i, (_, flips, _)) in actions.iter().enumerate() {
                let mut flips = flips.clone();
                let mut chosen = BTreeSet::from([i]);
                while let Some(&pivot) = flips.first() {
                    budget.check()?;
                    if let Some((row, previous)) = basis.get(&pivot) {
                        flips = flips.symmetric_difference(row).copied().collect();
                        chosen = chosen.symmetric_difference(previous).copied().collect();
                    } else {
                        basis.insert(pivot, (flips, chosen));
                        break;
                    }
                }
            }
            let mut chosen = BTreeSet::new();
            while let Some(&pivot) = odd.first() {
                let Some((row, indices)) = basis.get(&pivot) else {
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
            let mut points = source.0.clone();
            let mut inserted = BTreeMap::new();
            for i in chosen {
                for &(a, b) in &actions[i].2 {
                    inserted.insert((a, b), points.len());
                    points.push(std::array::from_fn(|k| {
                        0.5 * (source.0[a][k] + source.0[b][k])
                    }));
                }
            }
            let mut faces = Vec::new();
            let mut labels = Vec::new();
            for (face, &label) in source.1.iter().zip(&source.2) {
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
            let axes = Arc::new(
                masks
                    .iter()
                    .zip(partners)
                    .filter_map(|(&mask, mut map)| {
                        if mask.count_ones() != 1 {
                            return None;
                        }
                        let mut added: Vec<_> = inserted.iter().collect();
                        added.sort_by_key(|&(_, &v)| v);
                        let images: Vec<_> = added
                            .into_iter()
                            .map(|(&(a, b), _)| inserted[&edge(map[a], map[b])])
                            .collect();
                        map.extend(images);
                        Some((
                            mask.trailing_zeros() as usize,
                            map.into_iter().map(|v| v as i32).collect(),
                        ))
                    })
                    .collect(),
            );
            let mesh = crate::splice::from_patch(
                points.iter().map(|p| p.map(|x| x as f32)).collect(),
                faces,
            )?;
            let counts = [points.len(), mesh.topology.edges.len() / 2, labels.len()];
            let flags = (0..6)
                .map(|i| vec![u8::from(i == 5); counts[i % 3]])
                .collect();
            let ctx = RegionContext::new(&mesh, flags, budget)?;
            Ok(Some((ctx, labels, axes)))
        })?;
        let Some((ctx, labels, axes)) = prepared else {
            return Ok(vec![]);
        };
        let disk = prepare_with_rows(
            &ctx,
            py,
            (0..rim).collect(),
            (0..labels.len()).collect(),
            vec![],
            vec![],
            "ORIGINAL",
            false,
            None,
            budget.remaining(),
            true,
            &[],
            None,
        )?;
        let factor = options.fit.trial_factor * source.2.len() as f64 / labels.len() as f64;
        let mut options = Options {
            fit: recovery::Options {
                trial_factor: factor,
                allow_tris: false,
                ..options.fit.clone()
            },
            joint_relax: options.joint_relax,
        };
        if fixed_grid {
            options.fit.mode = "CONCENTRIC_GRID".into();
            options.fit.loops = Some(0);
        }
        let parts = disk.domains().prepare_materials(
            py,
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
        Ok(parts.generated())
    }

    /// Refit both domains against a common simplified closed seam. The temporary
    /// mesh supplies a surface to the usual band and disk generators; only their
    /// independently built faces can enter the contest on the original mesh.
    pub(super) fn resampled_domains(
        &self,
        py: Python<'_>,
        source: &Layout,
        options: &Options,
        fraction: f64,
        budget: &Budget,
    ) -> PyResult<Vec<JoinedInput>> {
        let rim = self.ring.len();
        // The common seam and its surface are pure geometry: build them without holding
        // Python, which the concurrent alternatives beside this one need.
        let prepared = py.detach(|| -> Result<Option<_>, Error> {
            let Some((arcs, _)) =
                crate::material_crossings::arcs(&source.0, &source.1, &source.2, rim, budget)?
            else {
                return Ok(None);
            };
            let width = crate::material_contours::target_width(
                source,
                options.fit.trial_factor * source.1.len() as f64,
            );
            let mut merge = BTreeMap::new();
            let mut points = source.0.clone();
            let mut insert = BTreeMap::<(usize, usize), Vec<usize>>::new();
            let mut closed = false;
            for ((_, _, a, b, _), mut path) in arcs {
                if a != usize::MAX || b != usize::MAX || path.len() < 4 {
                    continue;
                }
                closed = true;
                path.pop();
                // Choose a geometric origin so sorting vertex IDs or subdividing a straight
                // segment cannot rotate the whole layout.
                let start = (0..path.len())
                    .min_by(|&i, &j| {
                        crate::vector::point_cmp(&source.0[path[i]], &source.0[path[j]])
                    })
                    .unwrap();
                path.rotate_left(start);
                path.push(path[0]);
                let n = path.len() - 1;
                let mut arc = vec![0.];
                for pair in path.windows(2) {
                    arc.push(
                        arc.last().unwrap()
                            + crate::vector::distance(source.0[pair[0]], source.0[pair[1]]),
                    );
                }
                if arc[n] <= 1e-12 {
                    return Ok(None);
                }
                // Preserve shape-defining turns, then distribute samples by physical length.
                let mut spans = Vec::new();
                let mut pending = vec![(0, n)];
                while let Some((lo, hi)) = pending.pop() {
                    budget.check()?;
                    let (p, q) = (source.0[path[lo]], source.0[path[hi]]);
                    let d = crate::vector::sub(q, p);
                    let den = crate::vector::dot(d, d).max(1e-30);
                    let worst = (lo + 1..hi)
                        .map(|i| {
                            let t =
                                (crate::vector::dot(crate::vector::sub(source.0[path[i]], p), d)
                                    / den)
                                    .clamp(0., 1.);
                            (
                                crate::vector::distance(
                                    source.0[path[i]],
                                    std::array::from_fn(|k| p[k] + t * d[k]),
                                ),
                                i,
                            )
                        })
                        .max_by(|a, b| a.0.total_cmp(&b.0));
                    if let Some((gap, i)) = worst
                        && gap > width * 0.08
                    {
                        pending.push((i, hi));
                        pending.push((lo, i));
                    } else {
                        spans.push((lo, hi));
                    }
                }
                let desired = ((arc[n] / (width * fraction)).round() as usize)
                    .max(spans.len())
                    .max(4);
                let desired = desired + (desired % 2);
                if desired > 65536 {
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
                for ((lo, hi), segments) in spans.into_iter().zip(pieces) {
                    let len = arc[hi] - arc[lo];
                    if len <= 1e-15 {
                        return Ok(None);
                    }
                    let station = |i: usize| {
                        (((arc[i] - arc[lo]) / len * segments as f64).round() as usize)
                            .min(segments)
                    };
                    let mut reps = vec![None; segments + 1];
                    for i in lo..=hi {
                        let j = station(i);
                        let err = (arc[i] - arc[lo] - len * j as f64 / segments as f64).abs();
                        if reps[j].is_none_or(|(best, _)| err < best) {
                            reps[j] = Some((err, path[i]));
                        }
                    }
                    let mut vertices = Vec::new();
                    for (j, rep) in reps.into_iter().enumerate() {
                        let at = arc[lo] + len * j as f64 / segments as f64;
                        let i = arc
                            .partition_point(|&x| x <= at)
                            .saturating_sub(1)
                            .clamp(lo, hi - 1);
                        let t = ((at - arc[i]) / (arc[i + 1] - arc[i]).max(1e-30)).clamp(0., 1.);
                        let v = rep.map(|(_, v)| v).unwrap_or_else(|| {
                            points.push([0.; 3]);
                            points.len() - 1
                        });
                        points[v] = std::array::from_fn(|k| {
                            source.0[path[i]][k] * (1. - t) + source.0[path[i + 1]][k] * t
                        });
                        vertices.push(v);
                    }
                    for i in lo..hi {
                        let (a, b) = (path[i], path[i + 1]);
                        let (j, k) = (station(i), station(i + 1));
                        merge.insert(a, vertices[j]);
                        if k > j + 1 {
                            let mut between = vertices[j + 1..k].to_vec();
                            if a > b {
                                between.reverse();
                            }
                            insert.insert((a.min(b), a.max(b)), between);
                        }
                    }
                }
            }
            if !closed {
                return Ok(None);
            }
            let mut rows = Vec::new();
            let mut labels = Vec::new();
            for (face, &slot) in source.1.iter().zip(&source.2) {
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
            let mesh = crate::splice::from_patch(
                points.iter().map(|p| p.map(|x| x as f32)).collect(),
                rows,
            )?;
            let counts = [points.len(), mesh.topology.edges.len() / 2, labels.len()];
            let flags = (0..6)
                .map(|i| vec![u8::from(i == 5); counts[i % 3]])
                .collect();
            let ctx = RegionContext::new(&mesh, flags, budget)?;
            Ok(Some((ctx, labels)))
        })?;
        let Some((ctx, labels)) = prepared else {
            return Ok(vec![]);
        };
        let disk = prepare_with_rows(
            &ctx,
            py,
            (0..rim).collect(),
            (0..labels.len()).collect(),
            vec![],
            vec![],
            "ORIGINAL",
            false,
            None,
            budget.remaining(),
            true,
            &[],
            None,
        )?;
        let adjusted = Options {
            fit: recovery::Options {
                trial_factor: options.fit.trial_factor * source.1.len() as f64
                    / labels.len() as f64,
                ..options.fit.clone()
            },
            joint_relax: options.joint_relax,
        };
        let mut layouts = Vec::new();
        for (regular, compact) in [
            (true, Some(1)),
            (true, Some(2)),
            (true, Some(3)),
            (true, None),
            (false, None),
        ] {
            match disk.domains().prepare_materials(
                py,
                labels.clone(),
                vec![],
                &Arc::default(),
                None,
                &adjusted,
                budget,
                regular,
                if matches!(options.fit.mode.as_str(), "CONCENTRIC" | "CONCENTRIC_GRID") {
                    None
                } else {
                    compact
                },
                false,
            ) {
                Ok(parts) => layouts.extend(parts.generated()),
                Err(e) if e.is_instance_of::<crate::errors::SolveError>(py) => (),
                Err(e)
                    if !layouts.is_empty()
                        && e.is_instance_of::<pyo3::exceptions::PyTimeoutError>(py) =>
                {
                    break;
                }
                Err(e) => return Err(e),
            }
        }
        Ok(layouts)
    }
}
