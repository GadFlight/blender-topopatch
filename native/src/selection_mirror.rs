//! Selection and material correspondence on the retained source topology.
use super::{Problem, RegionContext, images};
use crate::source_constraints::Maps;
use std::{
    cmp::Ordering,
    collections::{BTreeSet, HashMap},
};

enum OrbitError {
    Missing,
    Conflict,
}

fn orbit(row: usize, maps: &Maps, axes: usize) -> Result<Vec<usize>, OrbitError> {
    let active = maps
        .iter()
        .enumerate()
        .filter_map(|(axis, (_, map))| (axes & (1 << axis) != 0).then_some(map));
    let mut rows = vec![row];
    for map in active.clone() {
        for i in 0..rows.len() {
            let other = map[rows[i]];
            if other < 0 {
                return Err(OrbitError::Missing);
            }
            rows.push(other as usize);
        }
    }
    for (i, &row) in rows.iter().enumerate() {
        for (axis, map) in active.clone().enumerate() {
            if map[row] != rows[i ^ (1 << axis)] as i32 {
                return Err(OrbitError::Conflict);
            }
        }
    }
    Ok(rows)
}

fn vertex_error(error: OrbitError) -> Problem {
    match error {
        OrbitError::Missing => Problem::Symmetry(
            "A selected vertex has no reciprocal visible mirror match. Reveal any hidden counterpart with Alt+H.",
        ),
        OrbitError::Conflict => {
            Problem::Symmetry("The enabled symmetry axes disagree on selection matches.")
        }
    }
}

pub(super) type Selection = (Vec<usize>, Vec<usize>, Vec<usize>);
pub(super) type Plan = (Selection, Selection, Selection, bool);
type Domains = [BTreeSet<usize>; 3];

pub(super) fn selection(
    ctx: &RegionContext,
    maps: &Maps,
    mode: [bool; 3],
) -> Result<Plan, Problem> {
    let selected = [
        &ctx.flags.selected_vertices,
        &ctx.flags.selected_edges,
        &ctx.flags.selected_faces,
    ];
    let hidden = [
        &ctx.flags.hidden_vertices,
        &ctx.flags.hidden_edges,
        &ctx.flags.hidden_faces,
    ];
    let selected: Domains = std::array::from_fn(|kind| {
        selected[kind]
            .iter()
            .zip(hidden[kind].iter())
            .enumerate()
            .filter_map(|(row, (&selected, &hidden))| {
                (mode[kind] && selected != 0 && hidden == 0).then_some(row)
            })
            .collect()
    });
    let mut complete: Domains = Default::default();
    let mut positive: Domains = Default::default();
    let mut negative: Domains = Default::default();
    let all_axes = (1 << maps.len()) - 1;
    let visible_orbit = |row| {
        let members = orbit(row, maps, all_axes).map_err(vertex_error)?;
        if members.iter().any(|&v| hidden[0][v] != 0) {
            return Err(vertex_error(OrbitError::Missing));
        }
        Ok(members)
    };
    let vertex_side = |a: &&usize, b: &&usize| {
        let x = ctx.point(**a);
        let y = ctx.point(**b);
        maps.iter()
            .find_map(|(axis, _)| {
                let order = x[*axis].partial_cmp(&y[*axis]).unwrap_or(Ordering::Equal);
                (order != Ordering::Equal).then_some(order)
            })
            .unwrap_or_else(|| a.cmp(b))
    };
    for &row in &selected[0] {
        if complete[0].contains(&row) {
            continue;
        }
        let members = visible_orbit(row)?;
        positive[0].insert(*members.iter().max_by(vertex_side).expect("identity image"));
        negative[0].insert(*members.iter().min_by(vertex_side).expect("identity image"));
        complete[0].extend(members);
    }

    let corners = |kind: usize, row: usize| -> Vec<usize> {
        if kind == 1 {
            ctx.ends(row).to_vec()
        } else {
            ctx.corners(row).iter().map(|&v| v as usize).collect()
        }
    };
    let needed: BTreeSet<_> = selected
        .iter()
        .enumerate()
        .skip(1)
        .flat_map(|(kind, domain)| domain.iter().flat_map(move |&row| corners(kind, row)))
        .collect();
    let orbits = needed
        .into_iter()
        .map(|v| visible_orbit(v).map(|rows| (v, rows)))
        .collect::<Result<HashMap<_, _>, _>>()?;

    for kind in 1..3 {
        for &row in &selected[kind] {
            if complete[kind].contains(&row) {
                continue;
            }
            let vertices = corners(kind, row);
            let members = (0..1 << maps.len()).map(|image| {
                let rows: Vec<_> = vertices.iter().map(|v| orbits[v][image]).collect();
                let other = match kind {
                    1 => {
                        let mut matches = ctx.mesh.vertex_edge_rows(rows[0]).iter()
                            .map(|&e| e as usize).filter(|&e| ctx.ends(e).contains(&rows[1]));
                        matches.next().filter(|_| matches.next().is_none())
                    }
                    _ => images::matching_face(ctx, &rows),
                };
                other.filter(|&row| hidden[kind][row] == 0).ok_or(Problem::Symmetry(
                    "A selected element has no unique visible mirrored counterpart. Reveal any hidden counterpart with Alt+H."))
            }).collect::<Result<BTreeSet<_>, _>>()?;
            let candidates: Vec<_> = members
                .iter()
                .map(|&row| {
                    let vertices = corners(kind, row);
                    let means: Vec<_> = maps
                        .iter()
                        .map(|(axis, _)| {
                            vertices
                                .iter()
                                .map(|&v| f64::from(ctx.point(v)[*axis]))
                                .sum::<f64>()
                                / vertices.len() as f64
                        })
                        .collect();
                    (row, means)
                })
                .collect();
            let side = |a: &&(usize, Vec<f64>), b: &&(usize, Vec<f64>)| {
                a.1.iter()
                    .zip(&b.1)
                    .find_map(|(x, y)| {
                        let order = x.partial_cmp(y).unwrap_or(Ordering::Equal);
                        (order != Ordering::Equal).then_some(order)
                    })
                    .unwrap_or_else(|| a.0.cmp(&b.0))
            };
            positive[kind].insert(candidates.iter().max_by(side).expect("identity image").0);
            negative[kind].insert(candidates.iter().min_by(side).expect("identity image").0);
            complete[kind].extend(members);
        }
    }
    let symmetric = selected == complete;
    let rows = |[vertices, edges, faces]: Domains| {
        (
            vertices.into_iter().collect(),
            edges.into_iter().collect(),
            faces.into_iter().collect(),
        )
    };
    Ok((rows(complete), rows(positive), rows(negative), symmetric))
}

fn material_orbit(row: usize, maps: &Maps) -> Result<Vec<Option<usize>>, Problem> {
    let all_axes = (1 << maps.len()) - 1;
    let conflict =
        || Problem::Symmetry("The enabled symmetry axes give conflicting vertex matches.");
    match orbit(row, maps, all_axes) {
        Ok(rows) => Ok(rows.into_iter().map(Some).collect()),
        Err(OrbitError::Conflict) => Err(conflict()),
        Err(OrbitError::Missing) => (0..=all_axes)
            .map(|axes| match orbit(row, maps, axes) {
                Ok(rows) => Ok(rows.last().copied()),
                Err(OrbitError::Missing) => Ok(None),
                Err(OrbitError::Conflict) => Err(conflict()),
            })
            .collect(),
    }
}

pub(super) fn materials(
    ctx: &RegionContext,
    faces: Vec<usize>,
    maps: &Maps,
    budget: &crate::budget::Budget,
) -> Result<(Vec<usize>, Vec<usize>), Problem> {
    if faces
        .iter()
        .any(|&face| face >= ctx.flags.hidden_faces.len())
    {
        return Err(crate::errors::Error::Invalid("Invalid material face row").into());
    }
    let mut result: BTreeSet<_> = faces.iter().copied().collect();
    let mut unmatched = Vec::new();
    let mut orbits = HashMap::<usize, Vec<Option<usize>>>::new();
    for face in faces {
        if maps.is_empty() {
            break;
        }
        let vertices = ctx.corners(face);
        for &v in vertices {
            let v = v as usize;
            if let std::collections::hash_map::Entry::Vacant(entry) = orbits.entry(v) {
                entry.insert(material_orbit(v, maps)?);
            }
        }
        let mut incomplete = false;
        // Each column is one axis combination across all corner orbits.
        #[expect(
            clippy::needless_range_loop,
            reason = "transpose corner orbits by symmetry image"
        )]
        for image in 1..1 << maps.len() {
            let corners: Option<Vec<_>> = vertices
                .iter()
                .map(|&v| orbits[&(v as usize)][image])
                .collect();
            if let Some(other) = corners.and_then(|rows| images::matching_face(ctx, &rows)) {
                result.insert(other);
            } else {
                incomplete = true;
            }
        }
        if incomplete {
            unmatched.push(face);
        }
    }
    result.retain(|&face| {
        ctx.flags.hidden_faces[face] == 0
            && ctx
                .corners(face)
                .iter()
                .all(|&v| ctx.flags.hidden_vertices[v as usize] == 0)
    });
    ctx.require_visible(
        result
            .iter()
            .flat_map(|&f| ctx.corners(f).iter().map(|&v| v as usize)),
        budget,
    )?;
    Ok((result.into_iter().collect(), unmatched))
}
