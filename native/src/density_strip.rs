//! Coarsen opposite ends of a narrow quad strip, keeping the middle and fixed rim.
use crate::{budget::Budget, density_plan::minimum, errors::Error, work_queue::Expanded};
use std::collections::{BTreeMap, BTreeSet};

fn edges(face: &[usize]) -> impl Iterator<Item = (usize, usize)> + '_ {
    face.iter()
        .copied()
        .zip(face.iter().copied().cycle().skip(1))
}

pub(super) fn candidates(
    source: &Expanded,
    physical: &Expanded,
    mirror: &[usize],
    axis: usize,
    reference: usize,
    request: (f64, i32),
    budget: &Budget,
) -> Result<Vec<Expanded>, Error> {
    let (n, points, faces) = &*source.input;
    if faces.iter().any(|f| f.iter().all(|v| v >= n)) {
        return Ok(Vec::new());
    }
    let coords = &physical.input.1;
    let mut order: Vec<_> = faces
        .iter()
        .enumerate()
        .filter(|(_, f)| f.iter().all(|&v| coords[v][axis] <= 0.))
        .map(|(i, f)| {
            (
                f.iter().map(|&v| f64::from(coords[v][axis])).sum::<f64>(),
                i,
            )
        })
        .collect();
    order.sort_by(|a, b| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1)));
    let mut outline = BTreeSet::new();
    let mut choices = BTreeMap::new();
    for (j, &(_, i)) in order.iter().enumerate() {
        budget.check()?;
        for (a, b) in edges(&faces[i]) {
            if !outline.remove(&(b, a)) {
                outline.insert((a, b));
            }
        }
        let k = j + 1;
        if !(4..=100).contains(&outline.len()) {
            continue;
        }
        // Each end replaces k faces by B/2 - 1. Both mirrored ends contribute.
        let reduction = 2 * k + 2;
        if reduction <= outline.len() || reduction - outline.len() >= faces.len() {
            continue;
        }
        let count = faces.len() - (reduction - outline.len());
        if let Some(cost) =
            super::density_distance(count as f64 / reference as f64, request.0, request.1)
        {
            choices.entry(count).or_insert((cost, k));
        }
    }
    let mut choices: Vec<_> = choices.into_values().collect();
    choices.sort_by(|a, b| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1)));
    let key = |face: &[usize]| {
        let mut f = face.to_vec();
        f.sort_unstable();
        f
    };
    let mut output = Vec::new();
    for (_, k) in choices.into_iter().take(3) {
        let mut removed = BTreeSet::new();
        outline.clear();
        for &(_, i) in &order[..k] {
            let f = &faces[i];
            removed.insert(key(f));
            removed.insert(key(&f.iter().map(|&v| mirror[v]).collect::<Vec<_>>()));
            for (a, b) in edges(f) {
                if !outline.remove(&(b, a)) {
                    outline.insert((a, b));
                }
            }
        }
        let mut following: BTreeMap<_, _> = outline.iter().copied().collect();
        if following.len() != outline.len() || removed.len() != 2 * k {
            continue;
        }
        let mut v = *following.first_key_value().unwrap().0;
        let mut ring = Vec::new();
        while let Some(next) = following.remove(&v) {
            ring.push(v);
            v = next;
        }
        if !following.is_empty() || v != ring[0] {
            continue;
        }
        let polygon: Vec<_> = ring.iter().map(|&i| coords[i]).collect();
        let Some(end) = minimum::faces(
            &polygon,
            crate::validation::polygon_normal(&polygon),
            || budget.check(),
        )?
        else {
            continue;
        };
        let mut result: Vec<_> = faces
            .iter()
            .filter(|f| !removed.contains(&key(f)))
            .cloned()
            .collect();
        if result.len() + 2 * k != faces.len() {
            continue;
        }
        let end: Vec<Vec<_>> = end
            .iter()
            .map(|f| f.iter().map(|&i| ring[i]).collect())
            .collect();
        result.extend(end.iter().cloned());
        result.extend(
            end.iter()
                .map(|f| f.iter().rev().map(|&i| mirror[i]).collect()),
        );
        let mut counts = BTreeMap::new();
        for f in &result {
            for (a, b) in edges(f) {
                *counts.entry((a.min(b), a.max(b))).or_insert(0) += 1;
            }
        }
        let rim_edge = |a: usize, b: usize| b < *n && (b == a + 1 || a == 0 && b + 1 == *n);
        if counts
            .iter()
            .any(|(&(a, b), &count)| count != if rim_edge(a, b) { 1 } else { 2 })
            || counts.values().filter(|&&c| c == 1).count() != *n
        {
            continue;
        }
        let used: BTreeSet<_> = result.iter().flatten().copied().collect();
        let mut ids = vec![0; points.len()];
        let compact = used
            .into_iter()
            .enumerate()
            .map(|(i, v)| {
                ids[v] = i;
                points[v]
            })
            .collect();
        for f in &mut result {
            for v in f {
                *v = ids[*v];
            }
        }
        output.push(Expanded::mapped(*n, compact, result));
    }
    Ok(output)
}
