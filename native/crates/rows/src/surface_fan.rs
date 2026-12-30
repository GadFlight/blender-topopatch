// SPDX-License-Identifier: CC0-1.0
//! Quads around one center, each holding two edges of a short rim. A grid cannot give a rim of
//! six or ten edges a center of three or five quads.
use super::{Budget, DiskInput, Error, Expanded, RowSource, SlottedLayout, verified};

/// A center fan and its rank.
struct Fan {
    rank: crate::fill_score::Rank,
    layout: Expanded,
}

/// The better of the two ways to pair the rim's edges.
pub fn build(
    disk: &DiskInput,
    outside: &crate::flow::OutsideContext,
    masks: &[u8],
    axes: &[usize],
    source: &RowSource,
    budget: &Budget,
) -> Result<Option<Expanded>, Error> {
    let n = disk.ring.len();
    if n != 6 && n != 10 {
        return Ok(None);
    }
    let border: Vec<_> = disk.ring.iter().map(|&v| disk.source.point(v)).collect();
    let center = crate::vector::mean(border.iter().copied());
    let center = source.guide.nearest(center, budget)?.point;
    let mut best: Option<Fan> = None;
    for first in 0..2 {
        let faces = (first..n)
            .step_by(2)
            .map(|i| vec![i, (i + 1) % n, (i + 2) % n, n])
            .collect();
        let points = border.iter().copied().chain([center]).collect();
        let layout = match verified(
            n,
            points,
            faces,
            Vec::new(),
            masks,
            axes,
            &[],
            source.area,
            source,
            budget,
        ) {
            Ok(SlottedLayout { layout, .. }) => {
                super::smoothed(layout, masks, source, source.area, budget)?
            }
            Err(Error::Solve { .. }) => continue,
            Err(error) => return Err(error),
        };
        if !crate::region_context::untangle::layout_clear(
            &disk.source,
            &disk.ring,
            &disk.faces,
            &layout.input.points,
            &layout.input.faces,
            budget,
        )? {
            continue;
        }
        let rank = source
            .rated(&layout, &[], outside, Default::default(), budget)?
            .rank;
        if best.as_ref().is_none_or(|best| rank < best.rank) {
            best = Some(Fan { rank, layout });
        }
    }
    Ok(best.map(|best| best.layout.with_origin("center fan")))
}
