// SPDX-License-Identifier: CC0-1.0
//! Whole-face odd-rim adaptation. Existing quads are never divided.
use super::{Problem, RegionContext, boundary};
use crate::{budget::Budget, errors::Error, source_reflection::SourceReflection};
use std::collections::{BTreeSet, HashMap};

pub(crate) fn adapt(
    ctx: &RegionContext,
    ring: Vec<usize>,
    region: BTreeSet<usize>,
    reflection: &mut SourceReflection,
    masks: &[u8],
    cleanse: bool,
    budget: &Budget,
) -> Result<(Vec<usize>, BTreeSet<usize>), Problem> {
    if region.is_empty() {
        return Err(Problem::message(
            "Boundary adaptation needs source faces to preserve the patch. Choose Tris in Allowances to fill this opening with its existing rim.",
        ));
    }
    if ring.iter().any(|&v| v >= ctx.flags.hidden_vertices.len())
        || region.iter().any(|&f| f >= ctx.flags.hidden_faces.len())
        || masks.iter().any(|&mask| mask > 7)
    {
        return Err(Error::Invalid("Invalid boundary adaptation source").into());
    }
    ctx.prepare(budget)?;
    // Correspondence is needed only in the one-step source neighborhood. Missing
    // or conflicting orbits reject that alternative, rather than the entire repair.
    let nearby: BTreeSet<_> = ring
        .iter()
        .flat_map(|&v| ctx.mesh.vertex_face_rows(v))
        .flat_map(|&f| ctx.corners(f as usize))
        .map(|&v| v as usize)
        .collect();
    let mut images = HashMap::new();
    if !masks.is_empty() {
        for v in nearby {
            match reflection.orbit(v, budget) {
                Ok(orbit) => {
                    images.insert(
                        v,
                        orbit
                            .into_iter()
                            .map(|(v, m)| (m, v))
                            .collect::<HashMap<_, _>>(),
                    );
                }
                Err(Error::Reflection) => (),
                Err(error) => return Err(error.into()),
            }
        }
    }
    let resolve = |mut faces: BTreeSet<usize>, holes| {
        let rim = boundary::resolve(ctx, &mut faces, holes, false, false, None, budget)?;
        Ok::<_, Problem>((rim, faces))
    };
    if cleanse {
        let mut variants = crate::border_recovery::BorderRecoveries::new(
            &ctx.mesh.topology,
            region.iter().copied().collect(),
            &ctx.flags.hidden_faces,
            budget.remaining(),
            false,
            false,
        )?;
        while let Some((adding, delta)) = variants.next()? {
            budget.check()?;
            let Some(delta) = variants.mirrored_delta(adding, delta, masks, |face, mask| {
                let corners = ctx
                    .corners(face)
                    .iter()
                    .map(|&v| images.get(&(v as usize))?.get(&mask).copied())
                    .collect::<Option<Vec<_>>>()?;
                super::images::matching_face(ctx, &corners)
            }) else {
                continue;
            };
            let mut candidate = region.clone();
            for f in delta {
                if adding {
                    candidate.insert(f);
                } else {
                    candidate.remove(&f);
                }
            }
            let (rim, faces) = match resolve(candidate, false) {
                Ok(value) => value,
                Err(Problem::Calculation(error)) => return Err(error.into()),
                Err(_) => continue,
            };
            let members: BTreeSet<_> = rim.iter().copied().collect();
            if masks.iter().any(|mask| {
                rim.iter()
                    .filter_map(|v| images.get(v).and_then(|map| map.get(mask)))
                    .copied()
                    .collect::<BTreeSet<_>>()
                    != members
            }) {
                continue;
            }
            if rim.len().is_multiple_of(2) {
                return Ok((rim, faces));
            }
        }
    }
    let facts = ctx.facts(&region, budget)?;
    let pairs: BTreeSet<_> = ring
        .iter()
        .zip(ring.iter().cycle().skip(1))
        .take(ring.len())
        .map(|(&a, &b)| crate::vector::edge(a, b))
        .collect();
    let barriers: Vec<_> = facts
        .boundary
        .iter()
        .copied()
        .filter(|&e| {
            let [a, b] = ctx.ends(e);
            pairs.contains(&crate::vector::edge(a, b))
        })
        .collect();
    let neighbors: BTreeSet<_> = barriers
        .iter()
        .flat_map(|&e| ctx.linked(e))
        .map(|&f| f as usize)
        .filter(|f| {
            !region.contains(f) && ctx.corners(*f).len() == 3 && ctx.flags.hidden_faces[*f] == 0
        })
        .collect();
    let affected: BTreeSet<_> = ring
        .iter()
        .flat_map(|&v| ctx.mesh.vertex_face_rows(v))
        .map(|&f| f as usize)
        .collect();
    let lookup: HashMap<BTreeSet<usize>, usize> = affected
        .iter()
        .map(|&f| (ctx.corners(f).iter().map(|&v| v as usize).collect(), f))
        .collect();
    let mut best: Option<(f64, usize, Vec<usize>, BTreeSet<usize>)> = None;
    for face in neighbors {
        budget.check()?;
        let mut addition = BTreeSet::from([face]);
        let corners = ctx.corners(face);
        let mut valid = true;
        for mask in masks {
            let mapped: Option<BTreeSet<_>> = corners
                .iter()
                .map(|&v| {
                    images
                        .get(&(v as usize))
                        .and_then(|map| map.get(mask))
                        .copied()
                })
                .collect();
            match mapped.and_then(|rows| lookup.get(&rows).copied()) {
                Some(f) if ctx.flags.hidden_faces[f] == 0 => {
                    addition.insert(f);
                }
                _ => {
                    valid = false;
                    break;
                }
            }
        }
        if !valid || addition.len().is_multiple_of(2) {
            continue;
        }
        let candidate: BTreeSet<_> = region.union(&addition).copied().collect();
        let (rim, faces) = match resolve(candidate.clone(), true) {
            Ok(value) => value,
            Err(Problem::Calculation(error)) => return Err(error.into()),
            Err(_) => continue,
        };
        if !rim.len().is_multiple_of(2) || faces != candidate {
            continue;
        }
        let area: f64 = addition
            .iter()
            .map(|&f| {
                let rows = ctx.corners(f);
                let mut normal = [0f32; 3];
                for (i, &v) in rows.iter().enumerate() {
                    let a = ctx.point(v as usize);
                    let b = ctx.point(rows[(i + 1) % rows.len()] as usize);
                    for (axis, value) in normal.iter_mut().enumerate() {
                        let j = (axis + 1) % 3;
                        let k = (axis + 2) % 3;
                        *value += ((f64::from(a[j]) - f64::from(b[j]))
                            * (f64::from(a[k]) + f64::from(b[k])))
                            as f32;
                    }
                }
                crate::vector::mathutils_length(normal) * 0.5
            })
            .sum();
        if best
            .as_ref()
            .is_none_or(|old| (area, face) < (old.0, old.1))
        {
            best = Some((area, face, rim, faces));
        }
    }
    best.map(|(_,_,rim,faces)| (rim,faces)).ok_or_else(|| Problem::message(
        "Boundary adaptation found no adjacent triangle that makes an even rim while preserving the patch and symmetry. Choose Tris in Allowances or select a larger repair area."))
}
