// SPDX-License-Identifier: CC0-1.0
//! Quad collars around a rectangular core with small steps at its corners.
use super::{
    Budget, DiskInput, Error, Expanded, Point, RowSource, SlottedLayout, layout_gap, mix, verify,
};
use std::collections::BTreeMap;
use std::collections::BTreeSet;

type Cell = [usize; 2];

/// A ranked partition: its continued flow exits, its physical cost and the candidate.
struct Rotation {
    exits: usize,
    cost: f64,
    candidate: Expanded,
}

/// A stepped core template: its grid stations, rim first, and its faces.
struct Core {
    stations: Vec<Cell>,
    faces: Vec<Vec<usize>>,
}

/// A rim offset whose reflection maps the template onto itself, with that vertex map.
struct Placement {
    pub offset: usize,
    map: Vec<usize>,
}

/// The face-count floor leaves no interior points to move. Review alternate
/// shared edges on the actual boundary before retaining that minimum fill.
pub fn minimum_partition(
    disk: &DiskInput,
    base: &Expanded,
    axes: &[usize],
    budget: &Budget,
) -> Result<Option<Expanded>, Error> {
    let crate::adaptive::Input {
        boundary: n,
        points,
        faces,
    } = base.input.as_ref();
    if *n != points.len() || faces.len() + 1 != n / 2 || faces.iter().any(|f| f.len() != 4) {
        return Ok(None);
    }
    let outside = super::outside_context(disk, budget)?;
    let source = RowSource::shared(disk, budget)?;
    let score = |cells: &[Vec<usize>], parent: &Expanded, budget: &Budget| -> Result<_, Error> {
        let candidate = parent.remapped(*n, points.clone(), cells.to_vec());
        let rated = source.rated(&candidate, &[], &outside, Default::default(), budget)?;
        let candidate = candidate.assessed(budget, "minimum partition", rated.score(), &[]);
        Ok(Rotation {
            exits: rated.flow.exits,
            cost: rated.rank.cost,
            candidate,
        })
    };
    let gap = layout_gap(base, &source, budget)?;
    let Rotation {
        exits,
        mut cost,
        candidate: mut best,
    } = score(faces, base, budget)?;
    let mut improved = false;
    // Each round keeps the cheapest rotation that passes every check.
    let round = |best: &Expanded, cost: f64| -> Result<Option<Rotation>, Error> {
        let mut owners = BTreeMap::new();
        let cells = &best.input.faces;
        let edges: BTreeSet<_> = cells
            .iter()
            .flat_map(|f| {
                f.iter()
                    .zip(f.iter().cycle().skip(1))
                    .map(|(&a, &b)| crate::vector::edge(a, b))
            })
            .collect();
        let mut trials = Vec::new();
        for (i, face) in cells.iter().enumerate() {
            budget.check()?;
            for j in 0..4 {
                let edge = crate::vector::edge(face[j], face[(j + 1) % 4]);
                let Some(previous) = owners.insert(edge, i) else {
                    continue;
                };
                let Some(choices) =
                    crate::region_context::untangle::quad_edge_rotations(face, &cells[previous], j)
                else {
                    continue;
                };
                for [a, b] in choices {
                    if edges.contains(&crate::vector::edge(a[0], a[3]))
                        || !crate::face_checks::valid_indexed(points, &a)
                        || !crate::face_checks::valid_indexed(points, &b)
                    {
                        continue;
                    }
                    let mut trial = cells.clone();
                    trial[i] = a;
                    trial[previous] = b;
                    trials.push(trial);
                }
            }
        }
        // Flow ranking is the expensive part: every rotation is ranked together.
        let scores = crate::budget::in_order_pool(
            budget,
            trials.iter().collect(),
            |trial: &Vec<Vec<usize>>, budget| score(trial, best, budget),
            |_| None,
        );
        let mut ranked = Vec::new();
        for (index, score) in scores.into_iter().enumerate() {
            let rotation = score?;
            if rotation.exits >= exits && rotation.cost < cost {
                ranked.push((index, rotation));
            }
        }
        // Stable: equal costs keep trial order.
        ranked.sort_by(|(_, a): &(usize, Rotation), (_, b)| a.cost.total_cmp(&b.cost));
        for (
            index,
            Rotation {
                exits: continued,
                cost: value,
                candidate,
            },
        ) in ranked
        {
            let Some(SlottedLayout {
                layout: checked, ..
            }) = verify(
                *n,
                points.clone(),
                trials[index].clone(),
                vec![],
                &[],
                axes,
                &[],
                source.area,
                &source,
                budget,
            )?
            else {
                continue;
            };
            if layout_gap(&checked, &source, budget)? <= gap
                && crate::region_context::untangle::layout_clear(
                    &disk.source,
                    &disk.ring,
                    &disk.faces,
                    &checked.input.points,
                    &checked.input.faces,
                    budget,
                )?
            {
                return Ok(Some(Rotation {
                    exits: continued,
                    cost: value,
                    candidate: checked.with_origins_from(&candidate),
                }));
            }
        }
        Ok(None)
    };
    for _ in 0..4 {
        match round(&best, cost) {
            Ok(Some(rotation)) => {
                cost = rotation.cost;
                best = rotation.candidate;
                improved = true;
            }
            Ok(None) => break,
            // A deadline keeps the partition an earlier round validated.
            Err(Error::Timeout) if improved => break,
            Err(error) => return Err(error),
        }
    }
    Ok(improved.then_some(best))
}

fn core(width: usize, height: usize, cut: usize) -> Core {
    let mut cells = Vec::new();
    let mut edges = BTreeMap::new();
    for y in 0..height {
        for x in 0..width {
            if (x == 0 || x + 1 == width) && y.min(height - 1 - y) < cut {
                continue;
            }
            let face = [[x, y], [x + 1, y], [x + 1, y + 1], [x, y + 1]];
            for (&a, &b) in face.iter().zip(face.iter().cycle().skip(1)) {
                edges
                    .entry((a.min(b), a.max(b)))
                    .and_modify(|entry| *entry = None)
                    .or_insert(Some((a, b)));
            }
            cells.push(face);
        }
    }
    let next: BTreeMap<_, _> = edges.into_values().flatten().collect();
    let start = *next.first_key_value().unwrap().0;
    let mut ring = vec![start];
    while next[ring.last().unwrap()] != start {
        ring.push(next[ring.last().unwrap()]);
    }
    let rim: BTreeSet<_> = ring.iter().copied().collect();
    let vertices: BTreeSet<_> = cells.iter().flatten().copied().collect();
    let n = ring.len();
    ring.extend(vertices.difference(&rim));
    let ids: BTreeMap<_, _> = ring.iter().enumerate().map(|(i, &p)| (p, n + i)).collect();
    let mut faces: Vec<_> = (0..n)
        .map(|i| {
            let j = (i + 1) % n;
            vec![i, j, n + j, n + i]
        })
        .collect();
    faces.extend(cells.iter().map(|f| f.iter().map(|p| ids[p]).collect()));
    Core {
        stations: ring,
        faces,
    }
}

fn valences(count: usize, faces: &[Vec<usize>]) -> Vec<usize> {
    let mut degree = vec![0; count];
    let mut edges = BTreeSet::new();
    for f in faces {
        for (&a, &b) in f.iter().zip(f.iter().cycle().skip(1)) {
            if edges.insert((a.min(b), a.max(b))) {
                degree[a] += 1;
                degree[b] += 1;
            }
        }
    }
    degree
}

fn turn_collar(
    points: &[Point],
    faces: &mut [Vec<usize>],
    n: usize,
    reflection: &[usize],
    budget: &Budget,
) -> Result<(), Error> {
    let excess = |cells: &[Vec<usize>]| {
        valences(points.len(), cells)[n..]
            .iter()
            .map(|&v| v.saturating_sub(4))
            .sum::<usize>()
    };
    let mut current = excess(faces);
    for i in 0..n {
        if current == 0 {
            break;
        }
        budget.check()?;
        let j = (i + 1) % n;
        let mirror = |f: usize| reflection[(f + 1) % n];
        let (r, s) = (mirror(i), mirror(j));
        if BTreeSet::from([i, j, r, s]).len() != 4 {
            continue;
        }
        let Some(edge) = (0..4).find(|&edge| {
            let f = &faces[i];
            faces[j].contains(&f[edge]) && faces[j].contains(&f[(edge + 1) % 4])
        }) else {
            continue;
        };
        let Some(choices) =
            crate::region_context::untangle::quad_edge_rotations(&faces[i], &faces[j], edge)
        else {
            continue;
        };
        for [a, b] in choices {
            let reflected = |f: &[usize]| f.iter().rev().map(|&v| reflection[v]).collect();
            let changes = [(r, reflected(&a)), (s, reflected(&b)), (i, a), (j, b)];
            if changes
                .iter()
                .any(|(_, f)| !crate::face_checks::valid_indexed(points, f))
            {
                continue;
            }
            let mut trial = faces.to_vec();
            for (row, face) in changes {
                trial[row] = face;
            }
            let imbalance = excess(&trial);
            if imbalance < current && crate::band_intersection::valid(points, &trial, budget)? {
                faces.clone_from_slice(&trial);
                current = imbalance;
                break;
            }
        }
    }
    Ok(())
}

/// Compare exact-count stepped cores on the ordinary inset's already fitted 3D rows.
/// `window` is the caller's refinement window for the trials after a usable one.
pub fn fit(
    disk: &DiskInput,
    masks: &[u8],
    axes: &[usize],
    wanted: f64,
    window: Option<f64>,
    budget: &Budget,
) -> Result<Option<Expanded>, Error> {
    let &[mask] = masks else {
        return Ok(None);
    };
    if ![1, 2, 4].contains(&mask) {
        return Ok(None);
    }
    let n = disk.ring.len();
    if !n.is_multiple_of(2) || n < 12 || !(0. ..=65536.).contains(&wanted) {
        return Ok(None);
    }
    let target = wanted.round_ties_even() as usize;
    let Some((width, height, cut)) = (3..=n / 4).find_map(|w| {
        let h = n / 2 - w;
        let removed = (n + w * h).checked_sub(target)?;
        let cut = removed / 4;
        (removed.is_multiple_of(4) && (1..h / 2).contains(&cut)).then_some((w, h, cut))
    }) else {
        return Ok(None);
    };
    let base = super::inset(
        disk,
        true,
        crate::fill_options::Loops::Count(2),
        masks,
        axes,
        false,
        budget,
    )?
    .layout;
    let crate::adaptive::Input {
        boundary: _,
        points: original,
        faces: _,
    } = base.input.as_ref();
    if original.len() < 3 * n {
        return Ok(None);
    }
    let source = RowSource::shared(disk, budget)?;
    let Core { stations, faces } = core(width, height, cut);
    if stations.len() < n {
        return Ok(None);
    }
    // The template's boundary is the first n stations, pinned during diffusion.
    let core_faces: Vec<_> = faces[n..]
        .iter()
        .map(|f| f.iter().map(|v| v - n).collect())
        .collect();
    let diffusion =
        crate::adaptive::DiffusionTopology::new(n, stations.len(), &core_faces, &|| {
            budget.check()
        })?;
    let ids: BTreeMap<_, _> = stations.iter().enumerate().map(|(i, &p)| (p, i)).collect();
    let axis = mask.trailing_zeros() as usize;
    let mirrored = |p: Point| std::array::from_fn(|k| if k == axis { -p[k] } else { p[k] });
    let Some(maps) = base.reflection_maps(masks, crate::reflection::MIRROR_DISTANCE, budget)?
    else {
        return Ok(None);
    };
    let mate = &maps[0];
    let outside = super::outside_context(disk, budget)?;
    let mut placements = Vec::new();
    for offset in 0..n {
        budget.check()?;
        let reflect: Vec<_> = (0..n)
            .map(|i| (mate[(i + offset) % n] + n - offset) % n)
            .collect();
        let partner = |p: Cell, along_width: bool| {
            if along_width {
                [width - p[0], p[1]]
            } else {
                [p[0], height - p[1]]
            }
        };
        let Some(along_width) = [true, false].into_iter().find(|&along_width| {
            (0..n).all(|i| stations[reflect[i]] == partner(stations[i], along_width))
        }) else {
            continue;
        };
        let map: Vec<_> = reflect
            .iter()
            .copied()
            .chain(stations.iter().map(|&p| n + ids[&partner(p, along_width)]))
            .collect();
        placements.push(Placement { offset, map });
    }
    let trial = |&Placement { offset, ref map }: &Placement,
                 fraction: f64,
                 budget: &Budget|
     -> Result<Option<Expanded>, Error> {
        let mut inner = Vec::with_capacity(stations.len());
        for i in 0..n {
            let row = (i + offset) % n;
            inner.push(
                source
                    .guide
                    .nearest(
                        mix(original[n + row], original[2 * n + row], fraction),
                        budget,
                    )?
                    .point,
            );
        }
        inner.resize(stations.len(), inner[0]);
        inner = diffusion.target(&inner, n, 0, None, budget.remaining(), &|| budget.check())?;
        for p in &mut inner[n..] {
            *p = source.guide.nearest(*p, budget)?.point;
        }
        let mut points: Vec<_> = (0..n)
            .map(|i| original[(i + offset) % n])
            .chain(inner)
            .collect();
        for i in n..points.len() {
            let j = map[i];
            if i <= j {
                points[i] = mix(points[i], mirrored(points[j]), 0.5);
                points[j] = mirrored(points[i]);
            }
        }
        let mut cells = faces.clone();
        if cells
            .iter()
            .any(|f| !crate::face_checks::valid_indexed(&points, f))
        {
            return Ok(None);
        }
        turn_collar(&points, &mut cells, n, map, budget)?;
        points[..n].rotate_right(offset);
        for v in cells.iter_mut().flatten().filter(|v| **v < n) {
            *v = (*v + offset) % n;
        }
        let Some(SlottedLayout {
            layout: candidate, ..
        }) = verify(
            n,
            points,
            cells,
            vec![],
            masks,
            axes,
            &[],
            source.area,
            &source,
            budget,
        )?
        else {
            return Ok(None);
        };
        if !crate::region_context::untangle::layout_clear(
            &disk.source,
            &disk.ring,
            &disk.faces,
            &candidate.input.points,
            &candidate.input.faces,
            budget,
        )? {
            return Ok(None);
        }
        let score = source
            .rated(&candidate, &[], &outside, Default::default(), budget)?
            .score();
        Ok(Some(candidate.with_origins_from(&base).assessed(
            budget,
            "stepped core",
            score,
            &[],
        )))
    };
    // Every rim offset and collar depth is fitted together. Once one passes its checks,
    // the trials after it get the caller's refinement window. A failure other than a
    // deadline is the fit's result, so it ends the trials after it.
    let results = crate::budget::in_order_pool(
        budget,
        placements
            .iter()
            .flat_map(|placement| [1., 1.5, 1.75].map(|fraction| (placement, fraction)))
            .collect(),
        |(placement, fraction), budget| trial(placement, fraction, budget),
        |result| match result {
            Ok(Some(_)) => window,
            Ok(None) | Err(Error::Timeout) => None,
            Err(_) => Some(0.),
        },
    );
    let mut best: Option<Expanded> = None;
    let mut limited = false;
    for result in results {
        match result {
            Ok(Some(candidate)) => {
                if best.as_ref().is_none_or(|old| candidate.key() < old.key()) {
                    best = Some(candidate);
                }
            }
            Ok(None) => (),
            Err(Error::Timeout) => limited = true,
            Err(error) => return Err(error),
        }
    }
    // A deadline keeps the best core that already passed its checks.
    match best {
        Some(candidate) => Ok(Some(candidate)),
        None if limited => Err(Error::Timeout),
        None => Ok(None),
    }
}
