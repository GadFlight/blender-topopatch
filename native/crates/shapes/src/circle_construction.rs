// SPDX-License-Identifier: CC0-1.0
//! Circle selection retains the chosen construction through projection and displayed-area fitting.
use crate::{
    budget::Budget,
    errors::{Error, Fault},
    geometric::Node,
    work_queue::Expanded,
};
use std::collections::HashMap;

pub fn projection_correspondence(
    candidate: &Expanded,
    masks: &[u8],
    budget: &Budget,
    relaxed: bool,
) -> Result<crate::area_fit::Correspondence, Fault> {
    match mirror_maps(candidate, masks, budget, relaxed) {
        Err(error @ Error::Solve { .. }) => {
            let mut fault = Fault::from(error);
            fault.details().symmetry_mismatch = true;
            Err(fault)
        }
        result => Ok(result?),
    }
}

/// The partners of `candidate` under each mask: the disk's own pairing when complete,
/// else the nearest mirrored vertices.
fn mirror_maps(
    candidate: &Expanded,
    masks: &[u8],
    budget: &Budget,
    relaxed: bool,
) -> Result<crate::area_fit::Correspondence, Error> {
    if masks.is_empty() {
        return Ok(Vec::new());
    }
    if let crate::reflection::DiskPartners::Complete(maps) = crate::reflection::disk_partners(
        candidate.input.boundary,
        &candidate.input.points,
        &candidate.input.faces,
        masks,
        crate::reflection::MIRROR_DISTANCE,
        budget.remaining(),
    )? {
        return Ok(masks
            .iter()
            .copied()
            .zip(
                maps.into_iter()
                    .map(|m| m.into_iter().enumerate().collect()),
            )
            .map(|(mask, partners)| crate::area_fit::MirrorMap { mask, partners })
            .collect());
    }
    correspondence(candidate, masks, budget, relaxed)
}
pub fn correspondence(
    candidate: &Expanded,
    masks: &[u8],
    budget: &Budget,
    relaxed: bool,
) -> Result<crate::area_fit::Correspondence, Error> {
    if let Some(maps) =
        candidate.reflection_maps(masks, crate::reflection::MIRROR_DISTANCE, budget)?
    {
        return Ok(masks
            .iter()
            .copied()
            .zip(maps.iter().map(|m| m.iter().copied().enumerate().collect()))
            .map(|(mask, partners)| crate::area_fit::MirrorMap { mask, partners })
            .collect());
    }
    let points: Vec<_> = candidate
        .input
        .points
        .iter()
        .map(|p| p.map(f64::from))
        .collect();
    let tree = Node::build(&mut (0..points.len()).collect::<Vec<_>>(), &points, 0)
        .ok_or(Error::Invalid("TopoCircle construction has no coordinates"))?;
    let keys: std::collections::HashSet<_> = candidate
        .input
        .faces
        .iter()
        .map(|f| f.iter().copied().collect::<std::collections::BTreeSet<_>>())
        .collect();
    let mut result = Vec::new();
    for &mask in masks {
        let mut mapping = HashMap::new();
        for (v, p) in points.iter().enumerate() {
            budget.check()?;
            let target =
                std::array::from_fn(|a| p[a] * if mask & (1 << a) != 0 { -1. } else { 1. });
            let mut found = Vec::new();
            tree.within(
                &points,
                target,
                crate::reflection::MIRROR_DISTANCE,
                &mut found,
            );
            if found.len() > 1 {
                found.retain(|&i| points[i] == target);
            }
            if found.len() != 1 {
                return Err(Error::Solve {
                    message: if relaxed {
                        "Topopatch could not position the relaxed patch symmetrically: a vertex has no unique mirror image within tolerance."
                    } else {
                        "Topopatch could not position the new fill symmetrically: a vertex has no unique mirror image within tolerance."
                    },
                    reasons: 0,
                });
            }
            mapping.insert(v, found[0]);
        }
        if mapping
            .iter()
            .any(|(v, other)| mapping.get(other) != Some(v))
            || candidate.input.faces.iter().any(|f| {
                !keys.contains(
                    &f.iter()
                        .map(|v| mapping[v])
                        .collect::<std::collections::BTreeSet<_>>(),
                )
            })
        {
            return Err(Error::Solve {
                message: if relaxed {
                    "Topopatch could not preserve symmetric face connections in the relaxed patch. Try another Interior option."
                } else {
                    "Topopatch could not preserve symmetric face connections in the new fill. Try another Interior option."
                },
                reasons: 0,
            });
        }
        result.push(crate::area_fit::MirrorMap {
            mask,
            partners: mapping,
        });
    }
    Ok(result)
}
