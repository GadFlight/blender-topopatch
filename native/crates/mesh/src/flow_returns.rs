// SPDX-License-Identifier: CC0-1.0
//! Where flows that leave a patch come back to it (`flow_returns.py`).
use crate::{errors::Error, mesh_input::MeshInput, virtual_graph::FlowEdge};

/// Follows the flow leaving a patch along `start` straight through regular vertices until it
/// reaches a border vertex. Returns the edge it arrives by, named from the patch like `start`,
/// or `None` when the flow ends outside: at a pole, a rim or a `blocked` face.
///
/// A regular vertex has one way on and the same way back, so the walk cannot enter a cycle
/// that misses the border it started from.
pub fn returned(
    mesh: &MeshInput,
    border: &dyn Fn(usize) -> bool,
    blocked: &dyn Fn(usize) -> bool,
    start: FlowEdge,
    check: &dyn Fn() -> Result<(), Error>,
) -> Result<Option<FlowEdge>, Error> {
    let FlowEdge {
        vertex: mut previous,
        neighbor: mut current,
    } = start;
    for step in 0usize.. {
        if step % 256 == 0 {
            check()?;
        }
        if border(current) {
            return Ok(Some(FlowEdge {
                vertex: current,
                neighbor: previous,
            }));
        }
        let Some(next) = straight_on(mesh, blocked, previous, current) else {
            break;
        };
        (previous, current) = (current, next);
    }
    Ok(None)
}

/// The neighbor of `current` opposite `previous`, when four retained quads close around it.
fn straight_on(
    mesh: &MeshInput,
    blocked: &dyn Fn(usize) -> bool,
    previous: usize,
    current: usize,
) -> Option<usize> {
    let faces = mesh.vertex_face_rows(current);
    if faces.len() != 4 {
        return None;
    }
    let mut corners = [[0; 2]; 4];
    for (corner, &face) in corners.iter_mut().zip(faces) {
        let polygon = mesh.topology.face_vertices(face as usize);
        if polygon.len() != 4 || blocked(face as usize) {
            return None;
        }
        let at = polygon.iter().position(|&v| v as usize == current)?;
        *corner = [(at + 3) % 4, (at + 1) % 4].map(|i| polygon[i] as usize);
    }
    let mut beside = corners.iter().filter(|c| c.contains(&previous));
    let (Some(a), Some(b), None) = (beside.next(), beside.next(), beside.next()) else {
        return None;
    };
    let mut ahead = corners.iter().filter(|c| !c.contains(&previous));
    let (c, d) = (ahead.next()?, ahead.next()?);
    let side = |corner: &[usize; 2]| {
        if corner[0] == previous {
            corner[1]
        } else {
            corner[0]
        }
    };
    let sides = [side(a), side(b)];
    let next = *c.iter().find(|v| !sides.contains(v))?;
    // The faces ahead share the edge that goes on, and each closes on one side.
    (sides[0] != sides[1]
        && d.contains(&next)
        && c.iter().chain(d).filter(|&&v| v == sides[0]).count() == 1
        && c.iter().chain(d).filter(|&&v| v == sides[1]).count() == 1)
        .then_some(next)
}
