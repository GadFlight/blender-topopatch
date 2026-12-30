// SPDX-License-Identifier: CC0-1.0
//! Verified source correspondence for planning rings around a single symmetric disk.
use super::{Budget, DiskInput, Error, Point, RowSource, mix};
use std::collections::HashMap;

/// The operator can also supply topologically paired, intentionally sculpted
/// counterparts. Exact geometric reflection is appropriate only for geometric pairs.
pub struct Correspondence {
    pub rim: Vec<usize>,
    pub partners: HashMap<usize, usize>,
}
pub fn correspondence(
    disk: &DiskInput,
    mask: u8,
    budget: &Budget,
) -> Result<Option<Correspondence>, Error> {
    let mut points = Vec::with_capacity(disk.vertices.len());
    let mut ids = HashMap::with_capacity(disk.vertices.len());
    for &v in &disk.vertices {
        ids.insert(v, points.len());
        points.push(disk.source.point(v).map(f64::from));
    }
    let faces = disk
        .faces
        .iter()
        .map(|&f| {
            disk.source
                .corners(f)
                .iter()
                .map(|&v| ids[&(v as usize)])
                .collect()
        })
        .collect::<Vec<_>>();
    let Some(mut maps) = crate::reflection::maps(
        &points,
        &faces,
        &[mask],
        crate::reflection::MIRROR_DISTANCE,
        budget.remaining(),
    )?
    else {
        return Ok(None);
    };
    let map = maps.pop().unwrap();
    let border: HashMap<_, _> = disk
        .ring
        .iter()
        .enumerate()
        .map(|(i, v)| (ids[v], i))
        .collect();
    let Some(rim) = disk
        .ring
        .iter()
        .map(|v| border.get(&map[ids[v]]).copied())
        .collect()
    else {
        return Ok(None);
    };
    let rim: Vec<usize> = rim;
    let fixed_rim: Vec<_> = (0..rim.len()).filter(|&i| rim[i] == i).collect();
    if fixed_rim.len() != 2 || (fixed_rim[0] + rim.len() / 2) % rim.len() != fixed_rim[1] {
        return Ok(None);
    }
    let vertices: Vec<_> = disk.vertices.iter().copied().collect();
    let partners = vertices
        .iter()
        .copied()
        .enumerate()
        .map(|(i, v)| (v, vertices[map[i]]))
        .collect();
    Ok(Some(Correspondence { rim, partners }))
}

/// A row surface made mirror-symmetric across one axis, with its matching rim points.
pub struct SymmetricSurface {
    pub surface: RowSource,
    pub border: Vec<Point>,
}

/// Use identical triangle diagonals and weights on the two sides of the
/// diffusion solve. Only the true outer rim is a zero boundary of the field.
pub fn symmetric_surface(
    source: &RowSource,
    rim: &[Point],
    pairs: &Correspondence,
    axis: usize,
    budget: &Budget,
) -> Result<Option<SymmetricSurface>, Error> {
    let snap = |mut p: Point, fixed: bool| {
        if fixed {
            p[axis] = 0.;
        }
        p
    };
    let mirror = |mut p: Point| {
        if p[axis] != 0. {
            p[axis] = -p[axis];
        }
        p
    };
    let mut triangles = Vec::new();
    let mut ids = Vec::new();
    let mut cuts = HashMap::new();
    let mut partners = pairs.partners.clone();
    let mut next = 1 + source
        .ids
        .iter()
        .flatten()
        .chain(partners.keys())
        .copied()
        .max()
        .unwrap_or(0);
    for (&tri, &vertices) in source.triangles.iter().zip(&source.ids) {
        budget.check()?;
        let tri = [0, 1, 2].map(|i| snap(tri[i], partners.get(&vertices[i]) == Some(&vertices[i])));
        if !tri.iter().any(|p| p[axis] > 0.) {
            continue;
        }
        let mut clipped = Vec::with_capacity(4);
        for i in 0..3 {
            let (a, b) = (tri[i], tri[(i + 1) % 3]);
            if a[axis] >= 0. {
                clipped.push((a, vertices[i]));
            }
            if (a[axis] < 0. && b[axis] > 0.) || (a[axis] > 0. && b[axis] < 0.) {
                let (lo, hi) = if a[axis] < 0. { (a, b) } else { (b, a) };
                let mut p = mix(
                    lo,
                    hi,
                    -f64::from(lo[axis]) / (f64::from(hi[axis]) - f64::from(lo[axis])),
                );
                p[axis] = 0.;
                let (u, v) = (vertices[i], vertices[(i + 1) % 3]);
                let id = *cuts.entry((u.min(v), u.max(v))).or_insert_with(|| {
                    next += 1;
                    next - 1
                });
                clipped.push((p, id));
            }
        }
        for i in 1..clipped.len() - 1 {
            let [(a, x), (b, y), (c, z)] = [clipped[0], clipped[i], clipped[i + 1]];
            let mut reflected = |p: Point, v| {
                if p[axis] == 0. {
                    v
                } else {
                    *partners.entry(v).or_insert_with(|| {
                        next += 1;
                        next - 1
                    })
                }
            };
            ids.extend([
                [x, y, z],
                [reflected(a, x), reflected(c, z), reflected(b, y)],
            ]);
            triangles.extend([[a, b, c], [mirror(a), mirror(c), mirror(b)]]);
        }
    }
    let mut border = rim.to_vec();
    for (i, &p) in rim.iter().enumerate() {
        let p = snap(p, pairs.rim[i] == i);
        if p[axis] >= 0. {
            border[i] = p;
            border[pairs.rim[i]] = mirror(p);
        }
    }
    if triangles.is_empty() || !border.iter().any(|p| p[axis] == 0.) {
        return Ok(None);
    }
    Ok(Some(SymmetricSurface {
        surface: RowSource::indexed(triangles, ids, budget)?,
        border,
    }))
}
