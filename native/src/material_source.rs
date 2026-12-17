// SPDX-License-Identifier: CC0-1.0
//! Source-mesh facts for material-preserving fills: the exterior fan a joined layout is
//! ranked against, and the material correspondence of a reflected region.
use crate::{
    Point64, budget::Budget, errors::Error, flow::OutsideInput, region_context::RegionContext,
};
use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};

/// The faces around `ring` that are not replaced. Ring vertices take their ring position;
/// every other vertex `v` takes `-v - 1`, so only exterior vertices are negative.
pub(crate) fn outside(
    ctx: &RegionContext,
    ring: &[usize],
    faces: &[usize],
    budget: &Budget,
) -> Result<OutsideInput, Error> {
    outside_rings(ctx, ring, &[ring], faces, budget)
}

pub(crate) fn outside_rings(
    ctx: &RegionContext,
    ring: &[usize],
    rings: &[&[usize]],
    faces: &[usize],
    budget: &Budget,
) -> Result<OutsideInput, Error> {
    let count = ctx.flags.hidden_vertices.len();
    let face_count = ctx.flags.hidden_faces.len();
    if ring.iter().any(|&v| v >= count) || faces.iter().any(|&f| f >= face_count) {
        return Err(Error::Invalid("Invalid material exterior input"));
    }
    let replaced: HashSet<_> = faces.iter().copied().collect();
    let mut ids: HashMap<usize, i64> = ring
        .iter()
        .enumerate()
        .map(|(i, &v)| (v, i as i64))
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
    let mut beyond = BTreeMap::<i64, Point64>::new();
    let mut polygons = Vec::with_capacity(exterior.len());
    let mut ports = BTreeSet::new();
    for f in exterior {
        budget.check()?;
        let poly: Vec<_> = ctx.corners(f).iter().map(|&v| v as usize).collect();
        for &v in &poly {
            ids.entry(v).or_insert_with(|| {
                let id = -(v as i64) - 1;
                beyond.insert(id, ctx.point(v).map(f64::from));
                id
            });
        }
        polygons.push(poly.iter().map(|v| ids[v]).collect());
        for (&a, &b) in poly.iter().zip(poly.iter().cycle().skip(1)) {
            if border.contains(&(a.min(b), a.max(b))) {
                continue;
            }
            if ids[&a] >= 0 {
                ports.insert((ids[&a], ids[&b]));
            }
            if ids[&b] >= 0 {
                ports.insert((ids[&b], ids[&a]));
            }
        }
    }
    Ok((beyond, polygons, ports.into_iter().collect()))
}

/// How a reflected region failed to match its image, if it did.
pub(crate) enum Mismatch {
    /// A corner has no mirror vertex; the face's own corners.
    Unmapped(Vec<usize>),
    /// The reflected corners form no source face.
    NoFace(Vec<usize>),
    /// The matching faces use these two different slots.
    Slots(Vec<usize>, i32, i32),
}

/// Reflected triangles and quads with no whole image face, each with its slot and the
/// vertices to show if no surface in that slot covers it.
pub(crate) type Uncovered = (Vec<(Vec<usize>, i32)>, Vec<Vec<usize>>);

/// A mirrored region's faces and its mask; the first is the region planned from.
pub(crate) type MirroredFaces<'a> = (&'a [usize], u8);

/// Whether reflected `images` carry several materials, refusing one that cannot match
/// (Python Code Only: `batch_rebuild.check_mirrored_materials`).
///
/// Uniform regions use their own donors. A region with an interface needs a matching
/// source surface in each reflected face's material slot.
pub(crate) fn check_images(
    ctx: &RegionContext,
    images: &[MirroredFaces<'_>],
    slots: &[i32],
    maps: &[(usize, Vec<i32>)],
    budget: &Budget,
) -> Result<bool, crate::region_context::Problem> {
    use crate::region_context::Problem;
    if images.len() < 2
        || !images.iter().any(|(faces, _)| {
            faces
                .first()
                .is_some_and(|&first| faces.iter().any(|&f| slots[f] != slots[first]))
        })
    {
        return Ok(false);
    }
    let refused =
        |message: String, vertices: Vec<usize>| Err(Problem::SymmetryEvidence(message, vertices));
    let region = images[0].0;
    for &(image, mask) in &images[1..] {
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
            Err(Mismatch::Slots(vertices, own, other)) => {
                return refused(
                    format!(
                        "Input is not symmetric: matching source faces use material slots {own} and {other}."
                    ),
                    vertices,
                );
            }
            Ok((missing, shown)) if !missing.is_empty() => {
                let target = image
                    .iter()
                    .map(|&f| {
                        (
                            ctx.corners(f).iter().map(|&v| v as usize).collect(),
                            slots[f],
                        )
                    })
                    .collect();
                let point = |v: usize| ctx.point(v).map(f64::from);
                if let Some(failed) =
                    crate::material_layout::material_diagonals(target, missing, point)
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
pub(crate) fn mirror(
    ctx: &RegionContext,
    region: &[usize],
    image: &[usize],
    slots: &[i32],
    maps: &[(usize, Vec<i32>)],
    mask: u8,
    budget: &Budget,
) -> Result<Result<Uncovered, Mismatch>, Error> {
    let face_count = ctx.flags.hidden_faces.len();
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
        for (axis, mapping) in maps {
            if mask & (1 << axis) == 0 {
                continue;
            }
            for v in &mut corners {
                match mapping.get(*v) {
                    Some(&other) if other >= 0 => *v = other as usize,
                    _ => return Ok(Err(Mismatch::Unmapped(original))),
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
            Some(slot) => return Ok(Err(Mismatch::Slots(vertices, slots[f], slot))),
            None if mirrored.len() == original.len() && matches!(original.len(), 3 | 4) => {
                uncovered.0.push((corners, slots[f]));
                uncovered.1.push(vertices);
            }
            None => return Ok(Err(Mismatch::NoFace(vertices))),
        }
    }
    Ok(Ok(uncovered))
}
