// SPDX-License-Identifier: CC0-1.0
//! Self-reflected path seams and target representatives preserve fixed open endpoints.
use crate::{
    Point, budget::Budget, errors::Error, orbits::Member, region_context::RegionContext,
    source_reflection::SourceReflection,
};
use std::collections::{HashMap, HashSet};
/// One mirror image of a path: its axes and the chain position each position maps to.
struct Image {
    mask: u8,
    map: HashMap<usize, usize>,
}

/// How a path position ranks as its orbit's representative: interior after open endpoints,
/// then by point, then by vertex.
struct Representative {
    interior: usize,
    point: Point,
    vertex: usize,
}

type Images = Vec<Image>;
fn images(
    chain: &[usize],
    reflection: &mut SourceReflection,
    complete: bool,
    budget: &Budget,
) -> Result<Images, Error> {
    let count = chain.len() - usize::from(chain[0] == *chain.last().unwrap());
    let positions: HashMap<_, _> = chain[..count]
        .iter()
        .enumerate()
        .map(|(i, &v)| (v, i))
        .collect();
    let orbits = chain[..count]
        .iter()
        .map(|&v| reflection.orbit(v, budget))
        .collect::<Result<Vec<_>, _>>()?;
    let mut result = Vec::new();
    for &Member { mask, .. } in &orbits[0] {
        if mask == 0 {
            continue;
        }
        let mapping: HashMap<_, _> = orbits
            .iter()
            .enumerate()
            .filter_map(|(i, orbit)| {
                let other = orbit.iter().find(|o| o.mask == mask).unwrap().row;
                positions.get(&other).map(|&j| (i, j))
            })
            .collect();
        if !complete || mapping.len() == count {
            result.push(Image { mask, map: mapping });
        }
    }
    Ok(result)
}
pub fn start(
    chain: &mut Vec<usize>,
    reflection: &mut SourceReflection,
    budget: &Budget,
) -> Result<(), Error> {
    let maps = images(chain, reflection, true, budget)?;
    let start = (0..chain.len() - 1)
        .filter(|i| maps.iter().all(|image| image.map[i] == *i))
        .min_by_key(|&i| chain[i]);
    if let Some(start) = start {
        chain.pop();
        chain.rotate_left(start);
        chain.push(chain[0]);
    }
    Ok(())
}
pub fn goals(
    source: &RegionContext,
    chain: &[usize],
    goals: &mut [Point],
    reflection: &mut SourceReflection,
    budget: &Budget,
) -> Result<(), Error> {
    let maps = images(chain, reflection, false, budget)?;
    if maps.is_empty() {
        return Ok(());
    }
    let closed = chain[0] == *chain.last().unwrap();
    let count = chain.len() - usize::from(closed);
    let mut result = HashMap::new();
    for vertex in 0..count {
        budget.check()?;
        if result.contains_key(&vertex) {
            continue;
        }
        let mut orbit = HashSet::from([vertex]);
        orbit.extend(
            maps.iter()
                .filter_map(|image| image.map.get(&vertex))
                .copied(),
        );
        let rank = |i: usize| {
            let endpoint = !closed && (i == 0 || i == count - 1);
            Representative {
                interior: usize::from(!endpoint),
                point: source.point(chain[i]),
                vertex: chain[i],
            }
        };
        let representative = *orbit
            .iter()
            .min_by(|&&a, &&b| {
                let (a, b) = (rank(a), rank(b));
                a.interior
                    .cmp(&b.interior)
                    .then_with(|| {
                        (0..3)
                            .map(|k| crate::vector::nan_last_cmp(a.point[k], b.point[k]))
                            .find(|o| o.is_ne())
                            .unwrap_or(std::cmp::Ordering::Equal)
                    })
                    .then(a.vertex.cmp(&b.vertex))
            })
            .unwrap();
        let mut position = goals[representative];
        for Image { mask, map } in &maps {
            if map.get(&representative) == Some(&representative) {
                for (axis, value) in position.iter_mut().enumerate() {
                    if mask & (1 << axis) != 0 {
                        *value = 0.;
                    }
                }
            }
        }
        result.insert(representative, position);
        for Image { mask, map } in &maps {
            if let Some(&other) = map.get(&representative) {
                result.insert(
                    other,
                    std::array::from_fn(|axis| {
                        if mask & (1 << axis) != 0 {
                            -position[axis]
                        } else {
                            position[axis]
                        }
                    }),
                );
            }
        }
    }
    for (i, point) in goals[..count].iter_mut().enumerate() {
        *point = result[&i];
    }
    if closed {
        goals[count] = goals[0];
    }
    Ok(())
}
