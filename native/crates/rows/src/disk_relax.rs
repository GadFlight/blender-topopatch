// SPDX-License-Identifier: CC0-1.0
//! Relaxation of a patch's own faces inside its border.
use crate::Position;
use crate::{
    Point,
    budget::Budget,
    errors::{Error, Fault},
    work_queue::Expanded,
};

pub struct Relaxed {
    pub coordinates: Vec<Position>,
}

#[allow(clippy::too_many_arguments)]
pub fn smooth(
    boundary: usize,
    rows: Vec<usize>,
    points: Vec<Point>,
    polygons: Vec<Vec<usize>>,
    fixed: &[usize],
    masks: &[u8],
    partners: &[Vec<usize>],
    budget: &Budget,
) -> Result<Relaxed, Fault> {
    let raw = Expanded::mapped(boundary, points, polygons);
    let relaxed =
        crate::physical_relax::polish_mapped(&raw, masks, partners, None, fixed, budget, None)?;
    let relaxed = match relaxed {
        Ok(layout) => layout,
        // An existing face: Repair Intersections can reshape it where the operator offers it.
        Err(reason @ crate::physical_relax::Refusal::InvalidFace(index)) => {
            let corners = raw.input.faces[index].iter().map(|&i| rows[i]).collect();
            let mut fault = Fault::from(Error::Solve {
                message: reason.message(),
                reasons: crate::errors::reason::INVALID_START,
            });
            fault.details().vertices = Some(corners);
            return Err(fault);
        }
        Err(reason @ crate::physical_relax::Refusal::Intersection(pair)) => {
            let corners: std::collections::BTreeSet<_> = pair
                .into_iter()
                .flat_map(|f| raw.input.faces[f].iter().map(|&i| rows[i]))
                .collect();
            let mut fault = Fault::from(reason.error());
            fault.details().vertices = Some(corners.into_iter().collect());
            return Err(fault);
        }
        Err(reason) => return Err(reason.error().into()),
    };
    Ok(Relaxed {
        coordinates: Position::zip(rows, relaxed.input.points.iter().copied()).collect(),
    })
}
