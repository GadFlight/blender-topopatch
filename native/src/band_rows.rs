// SPDX-License-Identifier: CC0-1.0
//! Rebuild the regular parts of an annulus on their source edge tracks.
use crate::{
    Point,
    budget::Budget,
    errors::Error,
    vector::{edge, mathutils_length, sub},
    work_queue::Expanded,
};
use std::collections::{BTreeMap, BTreeSet, HashSet};
type Edge = (usize, usize);
struct Strip {
    sides: [Vec<usize>; 2],
    contours: [Vec<Edge>; 2],
    faces: Vec<usize>,
}
fn contour(row: &[usize]) -> Vec<Edge> {
    let mut result: Vec<_> = row
        .iter()
        .zip(row.iter().cycle().skip(1))
        .map(|(&a, &b)| edge(a, b))
        .collect();
    result.sort_unstable();
    result
}
pub(super) fn rebuild(
    boundary: usize,
    points: &[Point],
    faces: &[Vec<usize>],
    target: Option<f64>,
    scan: i32,
    budget: &Budget,
) -> Result<Option<Expanded>, Error> {
    let mut incidence = vec![0; points.len()];
    let mut links = BTreeMap::<Edge, Vec<(Edge, usize)>>::new();
    for (i, f) in faces.iter().enumerate() {
        budget.check()?;
        let [a, b, c, d] = f[..] else { return Ok(None) };
        if a == b || a == c || a == d || b == c || b == d || c == d {
            return Ok(None);
        }
        for &v in f {
            incidence[v] += 1;
        }
        for (x, y) in [(edge(a, b), edge(c, d)), (edge(b, c), edge(d, a))] {
            links.entry(x).or_default().push((y, i));
            links.entry(y).or_default().push((x, i));
        }
    }
    let mut strips = Vec::new();
    let mut seen = HashSet::new();
    for &start in links.keys() {
        if seen.contains(&start) {
            continue;
        }
        let mut pending = vec![start];
        let mut component = Vec::new();
        while let Some(e) = pending.pop() {
            if seen.insert(e) {
                component.push(e);
                pending.extend(links[&e].iter().map(|v| v.0));
            }
        }
        if component.len() < 3 || component.iter().any(|e| links[e].len() != 2) {
            continue;
        }
        let mut sides = [Vec::new(), Vec::new()];
        let mut members = Vec::new();
        let mut e = start;
        let mut previous = usize::MAX;
        while let Some(&(other, i)) = links[&e].iter().find(|v| v.1 != previous) {
            let f = &faces[i];
            let j = (0..4).find(|&k| edge(f[k], f[(k + 1) % 4]) == e).unwrap();
            sides[0].push(f[j]);
            sides[1].push(f[(j + 1) % 4]);
            members.push(i);
            e = other;
            previous = i;
            if e == start {
                break;
            }
        }
        if members.len() != component.len()
            || sides.iter().flatten().collect::<HashSet<_>>().len() != 2 * members.len()
            || members.iter().collect::<HashSet<_>>().len() != members.len()
        {
            continue;
        }
        let contours = [contour(&sides[0]), contour(&sides[1])];
        strips.push(Strip {
            sides,
            contours,
            faces: members,
        });
    }
    let mut ends = BTreeMap::<Vec<Edge>, Vec<usize>>::new();
    for (i, strip) in strips.iter().enumerate() {
        for rim in &strip.contours {
            ends.entry(rim.clone()).or_default().push(i);
        }
    }
    let mut vertices = points.to_vec();
    let mut replacement = Vec::new();
    let mut removed = BTreeSet::new();
    let mut visited = HashSet::new();
    let mut chains = Vec::new();
    for (start, ids) in &ends {
        if ids.len() != 1 || visited.contains(&ids[0]) {
            continue;
        }
        let mut i = ids[0];
        let mut side = usize::from(strips[i].contours[0] != *start);
        let forward = side == 0;
        let mut rows = vec![strips[i].sides[side].clone()];
        let mut members = Vec::new();
        while visited.insert(i) {
            let strip = &strips[i];
            let paired: BTreeMap<_, _> = strip.sides[side]
                .iter()
                .copied()
                .zip(strip.sides[1 - side].iter().copied())
                .collect();
            rows.push(rows.last().unwrap().iter().map(|v| paired[v]).collect());
            members.extend_from_slice(&strip.faces);
            let end = &strip.contours[1 - side];
            let next = &ends[end];
            if next.len() != 2 {
                break;
            }
            i = if next[0] == i { next[1] } else { next[0] };
            side = usize::from(strips[i].contours[0] != *end);
        }
        if rows.len() < 4
            || members.iter().any(|i| removed.contains(i))
            || rows[1..rows.len() - 1]
                .iter()
                .flatten()
                .any(|&v| v < boundary || incidence[v] != 4)
        {
            continue;
        }
        removed.extend(members);
        chains.push((rows, forward));
    }
    for (rows, forward) in chains {
        budget.check()?;
        let width = rows[0].len();
        let spacing = rows
            .iter()
            .flat_map(|row| row.iter().zip(row.iter().cycle().skip(1)))
            .map(|(&a, &b)| mathutils_length(sub(points[a], points[b])))
            .sum::<f64>()
            / (width * rows.len()) as f64;
        let lengths: Vec<_> = (0..width)
            .map(|j| {
                let mut ls = vec![0.];
                for w in rows.windows(2) {
                    ls.push(
                        ls.last().unwrap()
                            + mathutils_length(sub(points[w[1][j]], points[w[0][j]])),
                    );
                }
                ls
            })
            .collect();
        let height = (lengths.iter().map(|ls| ls.last().unwrap()).sum::<f64>()
            / (width as f64 * spacing.max(1e-20)))
        .round_ties_even()
        .max(1.) as usize;
        let height = target.map_or(height, |target| {
            let remaining = target - (faces.len() - removed.len()) as f64;
            let desired = remaining * (rows.len() - 1) as f64 / removed.len() as f64;
            (match scan.cmp(&0) {
                std::cmp::Ordering::Greater => desired.floor() + 1.,
                std::cmp::Ordering::Less => desired.ceil() - 1.,
                std::cmp::Ordering::Equal => desired.round_ties_even(),
            })
            .max(1.) as usize
        });
        if height > 65536 / width {
            return Ok(None);
        }
        let mut previous = rows[0].clone();
        for k in 1..=height {
            budget.check()?;
            let current = if k == height {
                rows.last().unwrap().clone()
            } else {
                lengths
                    .iter()
                    .enumerate()
                    .map(|(j, ls)| {
                        let t = ls.last().unwrap() * k as f64 / height as f64;
                        let n = ls.partition_point(|&l| l < t).max(1);
                        let v = vertices.len();
                        vertices.push(super::blend(
                            points[rows[n - 1][j]],
                            points[rows[n][j]],
                            (t - ls[n - 1]) / (ls[n] - ls[n - 1]).max(1e-30),
                        ));
                        v
                    })
                    .collect()
            };
            for j in 0..width {
                let n = (j + 1) % width;
                let mut f = vec![previous[j], current[j], current[n], previous[n]];
                if !forward {
                    f.reverse()
                }
                replacement.push(f);
            }
            previous = current;
        }
    }
    if removed.is_empty() {
        return Ok(None);
    }
    let mut result: Vec<_> = faces
        .iter()
        .enumerate()
        .filter(|(i, _)| !removed.contains(i))
        .map(|(_, f)| f.clone())
        .collect();
    result.extend(replacement);
    let used: BTreeSet<_> = result.iter().flatten().copied().collect();
    let mut map = vec![0; vertices.len()];
    for (i, &v) in used.iter().enumerate() {
        map[v] = i
    }
    for f in &mut result {
        for v in f {
            *v = map[*v]
        }
    }
    Ok(Some(Expanded::mapped(
        boundary,
        used.into_iter().map(|v| vertices[v]).collect(),
        result,
    )))
}

#[cfg(test)]
#[path = "../../tests/native_band_rows.rs"]
mod tests;
