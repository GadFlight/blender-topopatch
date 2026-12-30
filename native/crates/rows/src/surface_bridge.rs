// SPDX-License-Identifier: CC0-1.0
//! A material interface is one shared, fixed contour. Fit each side on its own triangles.
use super::{
    Budget, DiskInput, Error, Part, Point, RowSource, SlottedLayout, TriangleDistance, cap, dot,
    layout_gap, length, mix, perimeter, radial_sections, source_triangles, sub, verify,
};
use std::collections::BTreeMap;
use std::collections::BTreeSet;

/// A strip stitched between two rows: the stations reached after each face, starting
/// at both rows' first stations, and the faces.
struct Strip {
    stations: Vec<Stations>,
    faces: Vec<Vec<usize>>,
}

/// A position along a stitched strip: the station reached on each row.
#[derive(Clone, Copy)]
struct Stations {
    first: usize,
    second: usize,
}

/// A face corner: whether it lies on the second row, and its station offset there.
#[derive(Clone, Copy)]
struct Corner {
    second: bool,
    offset: usize,
}

/// One stitching step: the stations it advances along each row and its face's corners.
#[derive(Clone, Copy)]
struct Move {
    first_steps: usize,
    second_steps: usize,
    corners: &'static [Corner],
}

/// The material slots of a swept band and of the cap closing it.
#[derive(Clone, Copy)]
pub struct SweepSlots {
    pub band: i32,
    pub cap: i32,
}

const fn corner(second: bool, offset: usize) -> Corner {
    Corner { second, offset }
}

const MOVES: [Move; 5] = [
    Move {
        first_steps: 1,
        second_steps: 1,
        corners: &[
            corner(false, 0),
            corner(false, 1),
            corner(true, 1),
            corner(true, 0),
        ],
    },
    Move {
        first_steps: 2,
        second_steps: 0,
        corners: &[
            corner(false, 0),
            corner(false, 1),
            corner(false, 2),
            corner(true, 0),
        ],
    },
    Move {
        first_steps: 0,
        second_steps: 2,
        corners: &[
            corner(false, 0),
            corner(true, 2),
            corner(true, 1),
            corner(true, 0),
        ],
    },
    Move {
        first_steps: 1,
        second_steps: 0,
        corners: &[corner(false, 0), corner(false, 1), corner(true, 0)],
    },
    Move {
        first_steps: 0,
        second_steps: 1,
        corners: &[corner(false, 0), corner(true, 1), corner(true, 0)],
    },
];

fn path(
    a: &[usize],
    b: &[usize],
    points: &[Point],
    guides: bool,
    budget: &Budget,
) -> Result<Option<Strip>, Error> {
    let (n, m) = (a.len() - 1, b.len() - 1);
    if a.len().saturating_mul(b.len()) > 65536 {
        return Ok(None);
    }
    let index = |i: usize, j: usize| i * (m + 1) + j;
    let mut cost = vec![f64::INFINITY; a.len() * b.len()];
    let mut previous = vec![usize::MAX; cost.len()];
    cost[0] = 0.;
    let moves = &MOVES[..if guides { 5 } else { 3 }];
    for k in 0..n + m {
        budget.check()?;
        for (
            h,
            &Move {
                first_steps: di,
                second_steps: dj,
                corners,
            },
        ) in moves.iter().enumerate()
        {
            if di > n || dj > m {
                continue;
            }
            for i in k.saturating_sub(m - dj)..=k.min(n - di) {
                let j = k - i;
                let before = cost[index(i, j)];
                if !before.is_finite() {
                    continue;
                }
                let mut buffer = [[0.; 3]; 4];
                let q = &mut buffer[..corners.len()];
                for (p, &Corner { second, offset }) in q.iter_mut().zip(corners) {
                    *p = points[if second { b[j + offset] } else { a[i + offset] }];
                }
                let (mut shortest, mut longest) = (f32::INFINITY, 0f32);
                for (x, y) in q.iter().zip(q.iter().cycle().skip(1)) {
                    let d = sub(*x, *y);
                    let length = dot(d, d).sqrt();
                    shortest = shortest.min(length);
                    longest = longest.max(length);
                }
                let mut step = (longest / shortest.max(1e-20)).min(100.);
                if q.len() == 3 {
                    step += 40.;
                }
                if !crate::face_checks::valid(q) {
                    q.rotate_left(1);
                    if q.len() == 3 || !crate::face_checks::valid(q) {
                        step += 1e6;
                    }
                }
                let dst = index(i + di, j + dj);
                if before + f64::from(step) < cost[dst] {
                    cost[dst] = before + f64::from(step);
                    previous[dst] = h;
                }
            }
        }
    }
    if previous[index(n, m)] == usize::MAX {
        return Ok(None);
    }
    let mut stations = vec![Stations {
        first: n,
        second: m,
    }];
    let mut faces = Vec::new();
    let (mut i, mut j) = (n, m);
    while i != 0 || j != 0 {
        let step = moves[previous[index(i, j)]];
        i -= step.first_steps;
        j -= step.second_steps;
        stations.push(Stations {
            first: i,
            second: j,
        });
        faces.push(
            step.corners
                .iter()
                .map(
                    |&Corner { second, offset }| {
                        if second { b[j + offset] } else { a[i + offset] }
                    },
                )
                .collect(),
        );
    }
    stations.reverse();
    Ok(Some(Strip { stations, faces }))
}

fn half(
    row: &[Point],
    base: usize,
    mirror: Option<usize>,
    partners: &mut [usize],
) -> Option<Vec<usize>> {
    let n = row.len();
    let Some(axis) = mirror else {
        return Some((0..=n).map(|i| base + i % n).collect());
    };
    let on: Vec<_> = (0..n)
        .filter(|&i| f64::from(row[i][axis].abs()) <= crate::reflection::MIRROR_DISTANCE)
        .collect();
    if on.len() != 2 || !n.is_multiple_of(2) {
        return None;
    }
    let s = on[0];
    let forward = row[(s + 1) % n][axis] < 0.;
    let ids: Vec<_> = (0..=n / 2)
        .map(|i| {
            if forward {
                (s + i) % n
            } else {
                (s + n - i) % n
            }
        })
        .collect();
    if ids.last() != Some(&on[1]) || ids[1..ids.len() - 1].iter().any(|&i| row[i][axis] >= 0.) {
        return None;
    }
    for &i in &ids {
        let k = (2 * s + n - i) % n;
        let mut p = row[i];
        p[axis] = -p[axis];
        if length(p, row[k]) > crate::reflection::MIRROR_DISTANCE {
            return None;
        }
        partners[base + i] = base + k;
    }
    Some(ids.into_iter().map(|i| base + i).collect())
}

/// A disk of two materials, a band around a cap, filled with rows from the outer rim to
/// the material interface and a cap inside it. The fill is recorded in the
/// candidate audit as the generator of every publication built on it.
#[allow(clippy::too_many_arguments)]
pub fn material_sections(
    disk: &DiskInput,
    slots: &[i32],
    masks: &[u8],
    axes: &[usize],
    factor: Option<f64>,
    spacing: usize,
    budget: &Budget,
) -> Result<Option<SlottedLayout>, Error> {
    let Some(fill) = section_fill(disk, slots, masks, axes, factor, spacing, budget)? else {
        return Ok(None);
    };
    let full = RowSource::shared(disk, budget)?;
    let gap = layout_gap(&fill.layout, &full, budget)?;
    let width = (full.area / fill.layout.input.faces.len() as f64).sqrt();
    let normalized = gap / full.unit;
    let score = crate::candidate_audit::Score::new(
        budget,
        factor.map(|f| f * disk.faces.len() as f64),
        [
            Part::new("raw_gap", gap),
            Part::new("width", width),
            Part::new("gap", normalized),
        ],
        crate::candidate_audit::Key::new([Part::new("gap", normalized)]),
    );
    Ok(Some(SlottedLayout {
        layout: fill
            .layout
            .assessed(budget, "material sections", score, &fill.slots),
        slots: fill.slots,
    }))
}

#[allow(clippy::too_many_arguments)]
fn section_fill(
    disk: &DiskInput,
    slots: &[i32],
    masks: &[u8],
    axes: &[usize],
    factor: Option<f64>,
    spacing: usize,
    budget: &Budget,
) -> Result<Option<SlottedLayout>, Error> {
    if masks.len() > 1 || masks.first().is_some_and(|m| ![1, 2, 4].contains(m)) {
        return Ok(None);
    }
    let mirror = masks.first().map(|m| m.trailing_zeros() as usize);
    let ctx = &disk.source;
    let ids: Vec<_> = disk.faces.iter().copied().collect();
    let corners: Vec<_> = ids
        .iter()
        .map(|&f| ctx.corners(f).iter().map(|&v| v as usize).collect())
        .collect();
    let mut groups = crate::material_domains::connected_domains(&corners, slots, budget)?;
    if groups.len() != 2 {
        return Ok(None);
    }
    groups.sort_by_key(|g| g.rim.len());
    let crate::material_domains::Domain {
        members: side,
        rim: outer,
    } = &groups[0];
    let crate::material_domains::Domain {
        members: end,
        rim: inner,
    } = &groups[1];
    let n = disk.ring.len();
    let m = inner.len();
    if !outer.is_empty() || m < 4 || !m.is_multiple_of(2) || !(n + m).is_multiple_of(2) {
        return Ok(None);
    }
    let rim: BTreeSet<_> = disk.ring.iter().copied().collect();
    let interface: BTreeSet<_> = inner.iter().copied().collect();
    if !rim.is_disjoint(&interface) {
        return Ok(None);
    }
    let band: BTreeSet<_> = side.iter().map(|&i| ids[i]).collect();
    let end_faces: BTreeSet<_> = end.iter().map(|&i| ids[i]).collect();
    let facts = ctx.facts(&band, budget).map_err(|p| match p {
        crate::region_context::Problem::Calculation(e) => e,
        _ => Error::Invalid("Invalid shared region"),
    })?;
    let crate::region_context::boundary::BorderTrace { rings, branches } =
        crate::region_context::boundary::trace(&ctx.mesh.topology, &facts.boundary);
    let borders: BTreeSet<BTreeSet<usize>> =
        rings.into_iter().map(|r| r.into_iter().collect()).collect();
    if !branches.is_empty()
        || borders != BTreeSet::from([rim, interface])
        || facts.vertices.len() + band.len() != facts.edges.len()
    {
        return Ok(None);
    }
    let vertices: BTreeSet<_> = end
        .iter()
        .flat_map(|&i| corners[i].iter().copied())
        .collect();
    let outer: Vec<_> = disk.ring.iter().map(|&v| ctx.point(v)).collect();
    let inner_pts: Vec<_> = inner.iter().map(|&v| ctx.point(v)).collect();
    let Some(crate::circle_relax::Plane { center, normal }) =
        crate::circle_relax::border_plane(&inner_pts)
    else {
        return Ok(None);
    };
    let mut partners = vec![usize::MAX; n + m];
    let Some(a) = half(&outer, 0, mirror, &mut partners) else {
        return Ok(None);
    };
    let Some(mut b) = half(&inner_pts, n, mirror, &mut partners) else {
        return Ok(None);
    };
    let initial = [outer.as_slice(), inner_pts.as_slice()].concat();
    if mirror.is_none() {
        let s = (0..m)
            .min_by(|&i, &j| {
                length(inner_pts[i], outer[0]).total_cmp(&length(inner_pts[j], outer[0]))
            })
            .unwrap();
        b = (0..=m).map(|i| n + (s + i) % m).collect();
    } else if length(initial[a[0]], initial[b[0]])
        > length(initial[a[0]], initial[*b.last().unwrap()])
    {
        b.reverse();
    }
    let Some(Strip {
        stations: route, ..
    }) = path(&a, &b, &initial, true, budget)?
    else {
        return Ok(None);
    };
    let band_tris = source_triangles(ctx, &band, budget)?;
    let band_tree = TriangleDistance::new(band_tris, budget)?;
    let full = RowSource::shared(disk, budget)?;
    let full_area = full.area;
    let target = factor.map_or_else(
        || full_area / (spacing as f64 * perimeter(&outer) / n as f64).powi(2),
        |d| d * ids.len() as f64,
    );
    let core = (n / 4) * (n / 2 - n / 4);
    let separation = 1e-5 * perimeter(&outer);
    let separated = outer
        .iter()
        .any(|&p| f64::from(dot(sub(p, center), normal)).abs() > separation);
    if n == m && (separated || factor.is_some()) && core + n <= 65536 && target <= 65536. {
        let mut order = Vec::new();
        let mut best = f64::INFINITY;
        let start = (0..n)
            .min_by(|&i, &j| {
                length(outer[0], inner_pts[i]).total_cmp(&length(outer[0], inner_pts[j]))
            })
            .unwrap();
        for reverse in [false, true] {
            budget.check()?;
            let row: Vec<_> = (0..n)
                .map(|i| (start + if reverse { n - i } else { i }) % n)
                .collect();
            let cost: f64 = row
                .iter()
                .enumerate()
                .map(|(i, &j)| length(outer[i], inner_pts[j]).powi(2))
                .sum();
            if cost < best {
                best = cost;
                order = row;
            }
        }
        let ordered: Vec<_> = order.iter().map(|&j| inner_pts[j]).collect();
        if let Some(result) = sweep(
            &outer,
            &ordered,
            target,
            &band_tree,
            &full,
            SweepSlots {
                band: slots[side[0]],
                cap: slots[end[0]],
            },
            masks,
            axes,
            budget,
        )? {
            return Ok(Some(result));
        }
    }
    let mut caps = BTreeMap::new();
    for fraction in [0.5, 0.3, 0.7] {
        let mut base = initial.clone();
        let mut middle = Vec::new();
        for &Stations {
            first: i,
            second: j,
        } in &route
        {
            let query = mix(initial[a[i]], initial[b[j]], fraction);
            let mut hit = band_tree.nearest(query, budget)?.point;
            if let Some(axis) = mirror
                && ((i, j) == (0, 0) || (i + 1, j + 1) == (a.len(), b.len()))
            {
                hit[axis] = 0.;
            }
            middle.push(base.len());
            base.push(hit);
        }
        if mirror.is_none() {
            base.pop();
            *middle.last_mut().unwrap() = middle[0];
            if a.len() % 2 != middle.len() % 2 {
                // `max_by` keeps the last maximum; reversed, ties go to the first gap as in Python.
                let k = (0..middle.len() - 1)
                    .rev()
                    .max_by(|&i, &j| {
                        length(base[middle[i]], base[middle[i + 1]])
                            .total_cmp(&length(base[middle[j]], base[middle[j + 1]]))
                    })
                    .unwrap();
                let mid = mix(base[middle[k]], base[middle[k + 1]], 0.5);
                middle.insert(k + 1, base.len());
                base.push(mid);
            }
        }
        for &at_start in if mirror.is_some() {
            &[true, false][..]
        } else {
            &[true][..]
        } {
            let mut pts = base.clone();
            let mut faces = Vec::new();
            let mut complete = true;
            for (lo, hi) in [(&a, &middle), (&middle, &b)] {
                let mut upper = hi.clone();
                if lo.len() % 2 != hi.len() % 2 {
                    let (l, r) = if at_start {
                        (lo[0], hi[0])
                    } else {
                        (*lo.last().unwrap(), *hi.last().unwrap())
                    };
                    upper.insert(if at_start { 0 } else { upper.len() }, pts.len());
                    pts.push(mix(pts[l], pts[r], 0.5));
                }
                let Some(strip) = path(lo, &upper, &pts, false, budget)? else {
                    complete = false;
                    break;
                };
                faces.extend(strip.faces);
            }
            if !complete {
                continue;
            }
            if a[1] != (a[0] + 1) % n {
                for f in &mut faces {
                    f.reverse();
                }
            }
            if let Some(axis) = mirror {
                let mut reflected = partners.clone();
                for i in n + m..pts.len() {
                    if f64::from(pts[i][axis].abs()) <= crate::reflection::MIRROR_DISTANCE {
                        pts[i][axis] = 0.;
                        reflected.push(i);
                    } else {
                        let mut p = pts[i];
                        p[axis] = -p[axis];
                        reflected.push(pts.len());
                        pts.push(p);
                    }
                }
                let images: Vec<Vec<_>> = faces
                    .iter()
                    .map(|f| {
                        crate::reflection::reversed_winding(f)
                            .map(|&v| reflected[v])
                            .collect()
                    })
                    .collect();
                faces.extend(images);
            }
            let count = faces.len();
            if let std::collections::btree_map::Entry::Vacant(entry) = caps.entry(count) {
                let cap_factor = (target - count as f64).max(1.) / end_faces.len() as f64;
                entry.insert(radial_sections(
                    ctx,
                    inner,
                    &end_faces,
                    &vertices,
                    center,
                    normal,
                    slots[end[0]],
                    masks,
                    axes,
                    Some(cap_factor),
                    spacing,
                    budget,
                )?);
            }
            let Some(SlottedLayout {
                layout: cap,
                slots: cap_slots,
            }) = &caps[&count]
            else {
                continue;
            };
            let extra = pts.len();
            pts.extend_from_slice(&cap.input.points[m..]);
            faces.extend(cap.input.faces.iter().map(|f| {
                f.iter()
                    .map(|&v| if v < m { n + v } else { extra + v - m })
                    .collect()
            }));
            let mut labels = vec![slots[side[0]]; count];
            labels.extend_from_slice(cap_slots);
            if let Some(result) = verify(
                n,
                pts,
                faces,
                labels,
                masks,
                axes,
                &[],
                full_area,
                &full,
                budget,
            )? {
                return Ok(Some(result));
            }
        }
    }
    Ok(None)
}

/// The correspondence between rims is fixed before projecting intermediate rows.
#[allow(clippy::too_many_arguments)]
pub fn sweep(
    outer: &[Point],
    inner: &[Point],
    target: f64,
    band_tree: &TriangleDistance,
    full: &RowSource,
    slots: SweepSlots,
    masks: &[u8],
    axes: &[usize],
    budget: &Budget,
) -> Result<Option<SlottedLayout>, Error> {
    let n = outer.len();
    let core = (n / 4) * (n / 2 - n / 4);
    let layers = ((target - core as f64) / n as f64)
        .round_ties_even()
        .max(1.) as usize;
    let mut pts = outer.to_vec();
    let mut faces = Vec::new();
    for k in 1..=layers {
        budget.check()?;
        for (i, &point) in inner.iter().enumerate() {
            pts.push(if k == layers {
                point
            } else {
                band_tree
                    .nearest(mix(outer[i], point, k as f64 / layers as f64), budget)?
                    .point
            });
        }
        for i in 0..n {
            let a = (k - 1) * n + i;
            let b = (k - 1) * n + (i + 1) % n;
            faces.push(vec![a, b, b + n, a + n]);
        }
    }
    let seam: Vec<_> = (layers * n..(layers + 1) * n).collect();
    let mut labels = vec![slots.band; faces.len()];
    cap(&seam, n / 4, &mut pts, &mut faces, None, &mut |_, _| Ok(()))?;
    labels.resize(faces.len(), slots.cap);
    verify(
        n, pts, faces, labels, masks, axes, &seam, full.area, full, budget,
    )
}
