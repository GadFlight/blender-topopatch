// SPDX-License-Identifier: CC0-1.0
//! Exact mirrored-rim placement validates only neighboring source faces it changes.
use crate::{
    Point,
    budget::Budget,
    errors::Error,
    region_context::{Problem, RegionContext, report},
    vector::{mathutils_length, sub},
};
use pyo3::prelude::*;
use std::collections::{BTreeSet, HashMap};

#[pyclass(frozen)]
pub(crate) struct RimPhase {
    pub(crate) moved: Vec<(usize, Point)>,
}
#[pymethods]
impl RimPhase {
    #[getter]
    fn count(&self) -> usize {
        self.moved.len()
    }
    fn positions(&self) -> Vec<(usize, Point)> {
        self.moved.clone()
    }
}
fn face_geometry(points: &[Point]) -> (Point, f64) {
    let mut normal = [0.; 3];
    for i in 0..points.len() {
        let cross = crate::vector::cross(
            sub(points[i], points[0]),
            sub(points[(i + 1) % points.len()], points[0]),
        );
        normal = std::array::from_fn(|axis| normal[axis] + cross[axis]);
    }
    let length = crate::vector::dot(normal, normal).sqrt();
    let divisor = length.max(f32::MIN_POSITIVE);
    (normal.map(|v| v / divisor), f64::from(length * 0.5))
}
pub(crate) fn goal_facts(
    source: &RegionContext,
    regions: &[(Vec<usize>, BTreeSet<usize>)],
    inspect_area: bool,
    budget: &Budget,
) -> Result<(bool, BTreeSet<usize>, usize, usize), Error> {
    source.prepare(budget)?;
    let mut missing = false;
    // Corner rows of zero-area faces; the caller refuses or falls back to Flat with them.
    let mut folded = BTreeSet::new();
    let mut repaired = BTreeSet::new();
    for (ring, faces) in regions {
        budget.check()?;
        if ring.len() < 3
            || ring
                .iter()
                .any(|&v| v >= source.flags.hidden_vertices.len())
            || faces.iter().any(|&f| f >= source.flags.hidden_faces.len())
        {
            return Err(Error::Invalid("Invalid goal region"));
        }
        missing |= faces.is_empty();
        let outer: BTreeSet<_> = (0..ring.len())
            .map(|i| crate::vector::edge(ring[i], ring[(i + 1) % ring.len()]))
            .collect();
        let mut edges = std::collections::BTreeMap::new();
        for &f in faces {
            budget.check()?;
            repaired.insert(f);
            if inspect_area {
                let points: Vec<_> = source
                    .corners(f)
                    .iter()
                    .map(|&v| source.point(v as usize))
                    .collect();
                if face_geometry(&points).1 == 0. {
                    folded.extend(source.corners(f).iter().map(|&v| v as usize));
                }
            }
            for &e in source.face_edges(f) {
                *edges.entry(e as usize).or_insert(0usize) += 1;
            }
        }
        missing |= edges.iter().any(|(&e, &n)| {
            let [a, b] = source.ends(e);
            n == 1 && !outer.contains(&crate::vector::edge(a, b))
        });
    }
    let included = repaired
        .iter()
        .filter(|&&f| source.flags.selected_faces[f] == 0 || source.flags.hidden_faces[f] != 0)
        .count();
    let selected = source
        .flags
        .selected_faces
        .iter()
        .zip(source.flags.hidden_faces.iter())
        .any(|(&s, &h)| s != 0 && h == 0);
    Ok((
        missing,
        folded,
        if selected { included } else { 0 },
        if selected { repaired.len() } else { 0 },
    ))
}
pub(crate) fn validate(
    source: &RegionContext,
    updates: &[(usize, Point)],
    budget: &Budget,
) -> Result<(BTreeSet<usize>, bool), Error> {
    if updates
        .iter()
        .any(|(v, p)| *v >= source.flags.hidden_vertices.len() || p.iter().any(|v| !v.is_finite()))
    {
        return Err(Error::Invalid("Invalid coordinate deformation"));
    }
    source.prepare(budget)?;
    let moved: HashMap<_, _> = updates
        .iter()
        .copied()
        .filter(|&(v, p)| mathutils_length(sub(p, source.point(v))) > 1e-10)
        .collect();
    let faces: BTreeSet<_> = moved
        .keys()
        .flat_map(|&v| source.mesh.vertex_face_rows(v))
        .map(|&f| f as usize)
        .collect();
    let proposed: HashMap<_, _> = updates.iter().copied().collect();
    let mut bad = BTreeSet::new();
    let mut folded = false;
    let mut scratch = crate::validation::PolygonCheck::default();
    for f in faces {
        budget.check()?;
        let corners = source.corners(f);
        let original: Vec<_> = corners.iter().map(|&v| source.point(v as usize)).collect();
        let points: Vec<_> = corners
            .iter()
            .map(|&v| {
                proposed
                    .get(&(v as usize))
                    .copied()
                    .unwrap_or_else(|| source.point(v as usize))
            })
            .collect();
        let (normal, area) = face_geometry(&original);
        if !crate::validation::canonical_polygon(&points, normal, area, &mut scratch, &|| {
            budget.check()
        })? {
            bad.extend(corners.iter().map(|&v| v as usize));
        }
        folded |= !crate::face_checks::valid(&points);
    }
    Ok((bad, folded))
}
pub(crate) fn run(
    source: &RegionContext,
    py: Python<'_>,
    targets: Vec<(usize, Point)>,
    replaced: &BTreeSet<usize>,
    budget: &Budget,
) -> PyResult<Vec<(usize, Point)>> {
    report(
        py,
        py.detach(|| run_owned(source, targets, replaced, budget)),
    )
}

pub(crate) fn run_owned(
    source: &RegionContext,
    targets: Vec<(usize, Point)>,
    replaced: &BTreeSet<usize>,
    budget: &Budget,
) -> Result<Vec<(usize, Point)>, Problem> {
    if targets
        .iter()
        .any(|(v, p)| *v >= source.flags.hidden_vertices.len() || p.iter().any(|v| !v.is_finite()))
        || replaced
            .iter()
            .any(|&f| f >= source.flags.hidden_faces.len())
    {
        return Err(Error::Invalid("Invalid rim conformation input").into());
    }
    budget.check()?;
    let moved: Vec<_> = targets
        .into_iter()
        .filter(|&(v, p)| {
            mathutils_length(sub(p, source.point(v))) > crate::reflection::MIRROR_DISTANCE
        })
        .collect();
    if moved.is_empty() {
        return Ok(moved);
    }
    let eligibility = source.eligibility(budget)?;
    let hidden: BTreeSet<_> = moved
        .iter()
        .map(|&(v, _)| v)
        .filter(|&v| eligibility.hidden[v])
        .collect();
    if !hidden.is_empty() {
        return Err(Problem::vertices(
            "Placing the rim on its exact mirror position would move hidden geometry. Show Problem Vertices selects the affected rim vertices. Reveal their faces or enable Ignore Symmetry.",
            hidden,
        ));
    }
    let faces: BTreeSet<_> = moved
        .iter()
        .flat_map(|&(v, _)| source.mesh.vertex_face_rows(v))
        .map(|&f| f as usize)
        .filter(|f| !replaced.contains(f))
        .collect();
    let lookup: HashMap<_, _> = moved.iter().copied().collect();
    let mut scratch = crate::validation::PolygonCheck::default();
    for f in faces {
        budget.check()?;
        let corners: Vec<_> = source.corners(f).iter().map(|&v| v as usize).collect();
        let original: Vec<_> = corners.iter().map(|&v| source.point(v)).collect();
        let proposed: Vec<_> = corners
            .iter()
            .map(|&v| lookup.get(&v).copied().unwrap_or_else(|| source.point(v)))
            .collect();
        let normal = crate::validation::polygon_normal(&original);
        let area = crate::validation::mathutils_area(&original);
        if !crate::validation::canonical_polygon(&proposed, normal, area, &mut scratch, &|| {
            budget.check()
        })? {
            let reason =
                crate::validation::face_damage(&proposed, normal, area, &|| budget.check())?
                    .ok_or(Error::Invalid(
                        "Retained rim conformation disagreed with its diagnostic face",
                    ))?;
            return Err(Problem::vertices(
                &format!(
                    "Placing the rim on its exact mirror position would damage a face next to it: {reason} Show Problem Vertices selects that face. Enable Ignore Symmetry to skip mirrored rim placement."
                ),
                corners,
            ));
        }
    }
    Ok(moved)
}
