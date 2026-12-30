// SPDX-License-Identifier: CC0-1.0
//! Exact mirrored-rim placement validates only neighboring source faces it changes.
use crate::Position;
use crate::{
    Point,
    budget::Budget,
    errors::Error,
    region_context::{Problem, RegionContext, RegionFaces},
    vector::{mathutils_length, sub},
};
use pyo3::prelude::*;
use std::collections::{BTreeSet, HashMap};

/// A border's rim after conforming it to its exact mirrored positions: the source with
/// the moves applied when any rim vertex moved, and the moves.
pub struct ConformedRim {
    pub(crate) prepared: Option<RegionContext>,
    pub(crate) phase: RimPhase,
}

#[pyclass(frozen)]
pub(crate) struct RimPhase {
    pub(crate) moved: Vec<Position>,
    /// How many of them moved by more than a rounding difference.
    pub(crate) aligned: usize,
}
#[pymethods]
impl RimPhase {
    #[getter]
    fn count(&self) -> usize {
        self.aligned
    }
    fn positions(&self) -> Vec<crate::py_base::PyPosition> {
        crate::py_base::to_python(&self.moved)
    }
}
/// A polygon's unit normal and its area.
struct FaceGeometry {
    normal: Point,
    area: f64,
}

fn face_geometry(points: &[Point]) -> FaceGeometry {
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
    FaceGeometry {
        normal: normal.map(|v| v / divisor),
        area: f64::from(length * 0.5),
    }
}

/// What a goal decision needs to know about its regions: whether faces are missing,
/// the corners of zero-area faces, and, when faces are selected, how many replaced faces
/// were not selected and how many faces are replaced.
pub(crate) struct GoalFacts {
    pub missing: bool,
    pub folded: BTreeSet<usize>,
    pub included: usize,
    pub repaired: usize,
}

/// The refusal of a patch whose holes could not be covered before planning.
pub(crate) const OPEN_HOLE: &str = "A hole in this patch meets its border or another hole in a way Topopatch cannot follow. Fill that hole first, or select an area without it.";

pub(crate) fn goal_facts(
    source: &RegionContext,
    regions: &[RegionFaces],
    inspect_area: bool,
    budget: &Budget,
) -> Result<GoalFacts, Error> {
    source.prepare(budget)?;
    let mut missing = false;
    // Corner rows of zero-area faces; Relax Patch keeps those faces, so it refuses them.
    let mut folded = BTreeSet::new();
    let mut repaired = BTreeSet::new();
    for RegionFaces { ring, faces } in regions {
        budget.check()?;
        if ring.len() < 3
            || ring
                .iter()
                .any(|&v| v >= source.flags.hidden.vertices.len())
            || faces.iter().any(|&f| f >= source.flags.hidden.faces.len())
        {
            return Err(Error::Invalid("Invalid goal region"));
        }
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
                if face_geometry(&points).area == 0. {
                    folded.extend(source.corners(f).iter().map(|&v| v as usize));
                }
            }
            for &e in source.face_edges(f) {
                *edges.entry(e as usize).or_insert(0usize) += 1;
            }
        }
        missing |= faces.is_empty()
            || edges.iter().any(|(&e, &n)| {
                let [a, b] = source.ends(e);
                n == 1 && !outer.contains(&crate::vector::edge(a, b))
            });
    }
    let included = repaired
        .iter()
        .filter(|&&f| source.flags.selected.faces[f] == 0 || source.flags.hidden.faces[f] != 0)
        .count();
    let selected = source
        .flags
        .selected
        .faces
        .iter()
        .zip(source.flags.hidden.faces.iter())
        .any(|(&s, &h)| s != 0 && h == 0);
    Ok(GoalFacts {
        missing,
        folded,
        included: if selected { included } else { 0 },
        repaired: if selected { repaired.len() } else { 0 },
    })
}

/// A deformation's damage: the corners of faces it makes invalid and whether it folds any.
pub(crate) struct Deformation {
    pub bad: BTreeSet<usize>,
    pub folded: bool,
}

pub(crate) fn validate(
    source: &RegionContext,
    updates: &[Position],
    budget: &Budget,
) -> Result<Deformation, Error> {
    if updates
        .iter()
        .any(|p| !p.fits(source.flags.hidden.vertices.len()))
    {
        return Err(Error::Invalid("Invalid coordinate deformation"));
    }
    source.prepare(budget)?;
    let moved: HashMap<_, _> = updates
        .iter()
        .copied()
        .filter(|p| mathutils_length(sub(p.point, source.point(p.vertex))) > 1e-10)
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
        let FaceGeometry { normal, area } = face_geometry(&original);
        if !crate::validation::canonical_polygon(&points, normal, area, &mut scratch, &|| {
            budget.check()
        })? {
            bad.extend(corners.iter().map(|&v| v as usize));
        }
        folded |= !crate::face_checks::valid(&points);
    }
    Ok(Deformation { bad, folded })
}
pub(crate) fn run_owned(
    source: &RegionContext,
    targets: Vec<Position>,
    replaced: &BTreeSet<usize>,
    budget: &Budget,
) -> Result<Vec<Position>, Problem> {
    if targets
        .iter()
        .any(|p| !p.fits(source.flags.hidden.vertices.len()))
        || replaced
            .iter()
            .any(|&f| f >= source.flags.hidden.faces.len())
    {
        return Err(Error::Invalid("Invalid rim conformation input").into());
    }
    budget.check()?;
    let mut moved: Vec<_> = targets
        .into_iter()
        .filter(|p| p.point != source.point(p.vertex))
        .collect();
    if moved.is_empty() {
        return Ok(moved);
    }
    let eligibility = source.eligibility(budget)?;
    let hidden: BTreeSet<_> = moved
        .iter()
        .filter(|p| eligibility.hidden[p.vertex] && aligned(source, p.vertex, p.point))
        .map(|p| p.vertex)
        .collect();
    if !hidden.is_empty() {
        return Err(Problem::vertices(
            "Placing the rim on its exact mirror position would move hidden geometry. Show Problem Vertices selects the affected rim vertices. Reveal their faces or enable Ignore Symmetry.",
            hidden,
        ));
    }
    // Rounding differences stay where exact placement would touch hidden geometry or a
    // neighboring face that cannot take it: those pairs already match.
    moved.retain(|p| !eligibility.hidden[p.vertex]);
    let faces: BTreeSet<_> = moved
        .iter()
        .flat_map(|p| source.mesh.vertex_face_rows(p.vertex))
        .map(|&f| f as usize)
        .filter(|f| !replaced.contains(f))
        .collect();
    let lookup: HashMap<_, _> = moved.iter().copied().collect();
    let mut kept = BTreeSet::new();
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
            if corners
                .iter()
                .all(|&v| lookup.get(&v).is_none_or(|&p| !aligned(source, v, p)))
            {
                kept.extend(corners);
                continue;
            }
            let reason =
                crate::validation::face_damage(&proposed, normal, area, &|| budget.check())?
                    .ok_or(Error::Invalid(
                        "Retained rim conformation disagreed with its diagnostic face",
                    ))?;
            if !crate::validation::canonical_polygon(
                &original,
                normal,
                area,
                &mut scratch,
                &|| budget.check(),
            )? {
                return Err(Problem::vertices(
                    &format!(
                        "A face next to the rim is already damaged, so the rim cannot take its exact mirror position: {reason} Show Problem Vertices selects that face. Repair it or enable Ignore Symmetry to skip mirrored rim placement."
                    ),
                    corners,
                ));
            }
            return Err(Problem::vertices(
                &format!(
                    "Placing the rim on its exact mirror position would damage a face next to it: {reason} Show Problem Vertices selects that face. Enable Ignore Symmetry to skip mirrored rim placement."
                ),
                corners,
            ));
        }
    }
    moved.retain(|p| !kept.contains(&p.vertex));
    Ok(moved)
}

/// Whether exact placement visibly aligns `v`. Each vertex of a mismatched pair moves
/// half their distance, so a smaller move joins a pair that already matches.
pub(crate) fn aligned(source: &RegionContext, v: usize, target: Point) -> bool {
    mathutils_length(sub(target, source.point(v))) > 0.5 * crate::reflection::MIRROR_DISTANCE
}
