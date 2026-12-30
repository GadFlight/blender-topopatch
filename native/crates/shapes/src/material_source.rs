// SPDX-License-Identifier: CC0-1.0
//! Source-mesh facts for material-preserving fills: the exterior fan a joined layout is
//! ranked against, and the material correspondence of a reflected region.
use crate::row_case::Mirrored;
use crate::{
    Point64,
    budget::Budget,
    errors::Error,
    flow::{FlowVertex, OutsideInput},
    region_context::RegionContext,
};
use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};

/// Reflected triangles and quads with no whole image face, each with its slot, and for
/// each the vertices to show if no surface in that slot covers it.
#[derive(Default)]
pub struct Uncovered {
    pub faces: Vec<crate::material_domains::SlottedFace>,
    pub shown: Vec<Vec<usize>>,
}

/// A mirrored region's faces and its mask; the first is the region planned from.
#[derive(Clone, Copy)]
pub struct MirroredFaces<'a> {
    pub faces: &'a [usize],
    pub mask: u8,
}

/// The faces around `ring` that are not replaced. Ring vertices take their ring position;
/// every other vertex is `Outside` under its source row. Faces replaced together with these
/// (`RegionContext::replacing_together`) are not retained either: their old edges say nothing
/// about the fill to make.
pub fn outside(
    ctx: &RegionContext,
    ring: &[usize],
    faces: &[usize],
    budget: &Budget,
) -> Result<OutsideInput, Error> {
    outside_rings(ctx, ring, &[ring], faces, budget)
}

pub fn outside_rings(
    ctx: &RegionContext,
    ring: &[usize],
    rings: &[&[usize]],
    faces: &[usize],
    budget: &Budget,
) -> Result<OutsideInput, Error> {
    let count = ctx.flags.hidden.vertices.len();
    let face_count = ctx.flags.hidden.faces.len();
    if ring.iter().any(|&v| v >= count) || faces.iter().any(|&f| f >= face_count) {
        return Err(Error::Invalid("Invalid material exterior input"));
    }
    let mut replaced: HashSet<_> = faces.iter().copied().collect();
    replaced.extend(
        ctx.contact_replacements
            .iter()
            .flat_map(|together| together.iter()),
    );
    let mut ids: HashMap<usize, FlowVertex> = ring
        .iter()
        .enumerate()
        .map(|(i, &v)| (v, FlowVertex::inside(i)))
        .collect();
    let border: HashSet<_> = rings
        .iter()
        .flat_map(|r| r.iter().zip(r.iter().cycle().skip(1)))
        .map(|(&a, &b)| (a.min(b), a.max(b)))
        .collect();
    let exterior: BTreeSet<usize> = ring
        .iter()
        .flat_map(|&v| ctx.mesh.vertex_face_rows(v))
        .map(|&f| f as usize)
        .filter(|f| !replaced.contains(f))
        .collect();
    let mut beyond = BTreeMap::<u32, Point64>::new();
    let mut polygons = Vec::with_capacity(exterior.len());
    let mut ports = BTreeSet::new();
    for f in exterior {
        budget.check()?;
        let poly: Vec<_> = ctx.corners(f).iter().map(|&v| v as usize).collect();
        for &v in &poly {
            ids.entry(v).or_insert_with(|| {
                beyond.insert(v as u32, ctx.point(v).map(f64::from));
                FlowVertex::outside(v)
            });
        }
        polygons.push(poly.iter().map(|v| ids[v]).collect());
        for (&a, &b) in poly.iter().zip(poly.iter().cycle().skip(1)) {
            if border.contains(&(a.min(b), a.max(b))) {
                continue;
            }
            if matches!(ids[&a], FlowVertex::Inside(_)) {
                ports.insert(crate::flow::Port {
                    vertex: ids[&a],
                    neighbor: ids[&b],
                });
            }
            if matches!(ids[&b], FlowVertex::Inside(_)) {
                ports.insert(crate::flow::Port {
                    vertex: ids[&b],
                    neighbor: ids[&a],
                });
            }
        }
    }
    let ports: Vec<_> = ports.into_iter().collect();
    // The order around the border that tells a screw thread needs a single border.
    let returns = if rings.len() == 1 {
        returns(ctx, ring, &ports, &replaced, budget)?
    } else {
        Vec::new()
    };
    Ok(OutsideInput {
        outside: beyond,
        faces: polygons,
        ports,
        returns,
    })
}

/// The port each port's flow comes back by (`OutsideInput::returns`).
fn returns(
    ctx: &RegionContext,
    ring: &[usize],
    ports: &[crate::flow::Port],
    replaced: &HashSet<usize>,
    budget: &Budget,
) -> Result<Vec<Option<usize>>, Error> {
    let row = |v: FlowVertex| match v {
        FlowVertex::Inside(i) => ring[i as usize],
        FlowVertex::Outside(v) => v as usize,
    };
    let edges: Vec<_> = ports
        .iter()
        .map(|port| crate::virtual_graph::FlowEdge {
            vertex: row(port.vertex),
            neighbor: row(port.neighbor),
        })
        .collect();
    let numbers: BTreeMap<_, _> = edges.iter().enumerate().map(|(i, &e)| (e, i)).collect();
    let border: HashSet<_> = ring.iter().copied().collect();
    edges
        .iter()
        .map(|&start| {
            let end = crate::flow_returns::returned(
                &ctx.mesh,
                &|v| border.contains(&v),
                &|f| replaced.contains(&f) || ctx.flags.hidden.faces[f] != 0,
                start,
                &|| budget.check(),
            )?;
            Ok(end.and_then(|end| numbers.get(&end).copied()))
        })
        .collect()
}

/// How a reflected region failed to match its image, if it did.
pub enum Mismatch {
    /// A corner has no mirror vertex; the face's own corners.
    Unmapped(Vec<usize>),
    /// The reflected corners form no source face.
    NoFace(Vec<usize>),
    /// The matching faces use two different slots: the region face's and its image's.
    Slots {
        vertices: Vec<usize>,
        own: i32,
        other: i32,
    },
}

/// Whether reflected `images` carry several materials, refusing one that cannot match
/// (Python Code Only: `batch_rebuild.check_mirrored_materials`).
///
/// Uniform regions use their own donors. A region with an interface needs a matching
/// source surface in each reflected face's material slot.
pub fn check_images(
    ctx: &RegionContext,
    images: &[MirroredFaces<'_>],
    slots: &[i32],
    maps: &[crate::region_context::AxisMap],
    budget: &Budget,
) -> Result<bool, crate::region_context::Problem> {
    use crate::region_context::Problem;
    if images.len() < 2
        || !images.iter().any(|MirroredFaces { faces, .. }| {
            faces
                .first()
                .is_some_and(|&first| faces.iter().any(|&f| slots[f] != slots[first]))
        })
    {
        return Ok(false);
    }
    let refused = |message: String, vertices: Vec<usize>| {
        Err(Problem::SymmetryEvidence { message, vertices })
    };
    let region = images[0].faces;
    for &MirroredFaces { faces: image, mask } in &images[1..] {
        match mirror(ctx, region, image, slots, maps, mask, budget)? {
            Err(Mismatch::Unmapped(vertices)) => {
                return refused(
                    "Input is not symmetric: a material face has no mirror vertex correspondence."
                        .into(),
                    vertices,
                );
            }
            Err(Mismatch::NoFace(vertices)) => {
                return refused(
                    "Input is not symmetric: the reflected vertices do not form a matching source face."
                        .into(),
                    vertices,
                );
            }
            Err(Mismatch::Slots {
                vertices,
                own,
                other,
            }) => {
                return refused(
                    format!(
                        "Input is not symmetric: matching source faces use material slots {own} and {other}."
                    ),
                    vertices,
                );
            }
            Ok(Uncovered {
                faces: missing,
                shown,
            }) if !missing.is_empty() => {
                let target = image
                    .iter()
                    .map(|&f| crate::material_domains::SlottedFace {
                        face: ctx.corners(f).iter().map(|&v| v as usize).collect(),
                        slot: slots[f],
                    })
                    .collect();
                let point = |v: usize| ctx.point(v).map(f64::from);
                if let Some(failed) =
                    crate::material_domains::material_diagonals(target, missing, &point)
                {
                    return refused(
                        "Input is not symmetric: a reflected face has no matching surface in its material slot."
                            .into(),
                        shown[failed].clone(),
                    );
                }
            }
            Ok(_) => {}
        }
    }
    Ok(true)
}

/// Check every face of `region`, in ascending order, against the faces of its image under
/// `mask`. A reflected face that is only split differently is returned for a surface check.
pub fn mirror(
    ctx: &RegionContext,
    region: &[usize],
    image: &[usize],
    slots: &[i32],
    maps: &[crate::region_context::AxisMap],
    mask: u8,
    budget: &Budget,
) -> Result<Result<Uncovered, Mismatch>, Error> {
    let face_count = ctx.flags.hidden.faces.len();
    if slots.len() != face_count || region.iter().chain(image).any(|&f| f >= face_count) {
        return Err(Error::Invalid("Invalid material mirror input"));
    }
    let sorted = |corners: &[usize]| {
        let mut key = corners.to_vec();
        key.sort_unstable();
        key.dedup();
        key
    };
    let own = |f: usize| {
        ctx.corners(f)
            .iter()
            .map(|&v| v as usize)
            .collect::<Vec<_>>()
    };
    let by_vertices: HashMap<_, _> = image.iter().map(|&f| (sorted(&own(f)), slots[f])).collect();
    let mut faces = region.to_vec();
    faces.sort_unstable();
    let mut uncovered: Uncovered = Default::default();
    for f in faces {
        budget.check()?;
        let original = own(f);
        let mut corners = original.clone();
        for crate::region_context::AxisMap { axis, map: mapping } in maps {
            if mask & (1 << axis) == 0 {
                continue;
            }
            for v in &mut corners {
                match mapping.at(*v) {
                    Some(Mirrored::Partner(other)) => *v = other,
                    Some(Mirrored::Unpaired) | None => {
                        return Ok(Err(Mismatch::Unmapped(original)));
                    }
                }
            }
        }
        let mirrored = sorted(&corners);
        let other = by_vertices.get(&mirrored).copied();
        if other == Some(slots[f]) {
            continue;
        }
        let vertices = sorted(&[mirrored.as_slice(), original.as_slice()].concat());
        match other {
            Some(slot) => {
                return Ok(Err(Mismatch::Slots {
                    vertices,
                    own: slots[f],
                    other: slot,
                }));
            }
            None if mirrored.len() == original.len() && matches!(original.len(), 3 | 4) => {
                uncovered.faces.push(crate::material_domains::SlottedFace {
                    face: corners,
                    slot: slots[f],
                });
                uncovered.shown.push(vertices);
            }
            None => return Ok(Err(Mismatch::NoFace(vertices))),
        }
    }
    Ok(Ok(uncovered))
}
