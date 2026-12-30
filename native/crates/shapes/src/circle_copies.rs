// SPDX-License-Identifier: CC0-1.0
//! The records of a finished fill's source footprint and of its reflected copies, and the
//! copies a mirrored request places beside the first image.
use crate::{
    Point,
    budget::Budget,
    errors::Error,
    region_context::{Problem, RegionContext},
    work_queue::Expanded,
};
use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};
/// One reflected copy of the circle: its rim, layout, the source elements it replaces,
/// each rim edge's resulting face count and the faces it takes attributes from.
#[derive(Clone)]
pub struct CopyRecord {
    pub ring: Vec<usize>,
    pub layout: Expanded,
    pub faces: Vec<usize>,
    pub edges: Vec<usize>,
    pub vertices: Vec<usize>,
    /// Rim edge → the number of faces it must have after publication.
    pub counts: BTreeMap<usize, usize>,
    pub donors: Vec<usize>,
    pub donor_vertices: Vec<usize>,
    pub selected: bool,
}

/// The source footprint a fill replaces: its rim, faces, interior edges and vertices, and
/// each rim edge with its face count.
#[derive(Clone)]
pub struct SourceRecord {
    pub ring: Vec<usize>,
    pub faces: Vec<usize>,
    pub edges: Vec<usize>,
    pub vertices: Vec<usize>,
    /// Rim edge → the number of faces it must have after publication.
    pub counts: BTreeMap<usize, usize>,
}
pub fn creation_order(layout: &Expanded) -> Expanded {
    let mut order: Vec<_> = (0..layout.input.boundary).collect();
    let mut seen: HashSet<_> = order.iter().copied().collect();
    for &v in layout.input.faces.iter().flatten() {
        if seen.insert(v) {
            order.push(v);
        }
    }
    let rows: HashMap<_, _> = order.iter().enumerate().map(|(i, &v)| (v, i)).collect();
    layout.remapped(
        layout.input.boundary,
        order.iter().map(|&v| layout.input.points[v]).collect(),
        layout
            .input
            .faces
            .iter()
            .map(|f| f.iter().map(|v| rows[v]).collect())
            .collect(),
    )
}
#[allow(clippy::too_many_arguments)]
pub fn reflected_copies(
    source: &RegionContext,
    layout: &Expanded,
    boundary: &BTreeSet<usize>,
    images: Vec<crate::region_images::Image>,
    changed: &HashMap<usize, Point>,
    budget: &Budget,
) -> Result<Vec<CopyRecord>, Problem> {
    let mut copies = Vec::new();
    let clone_source = creation_order(layout);
    let mut completed = HashSet::from([boundary.clone()]);
    for crate::region_images::Image {
        ring: mut rim,
        faces: image_faces,
        mask,
        selected,
    } in images.into_iter().skip(1)
    {
        budget.check()?;
        let key: BTreeSet<_> = rim.iter().copied().collect();
        if &key == boundary {
            if let Err(error) =
                crate::circle_construction::correspondence(&clone_source, &[mask], budget, false)
            {
                return Err(match error {
                    Error::Solve { message, .. } => Problem::SymmetryMismatch(message),
                    other => other.into(),
                });
            }
            continue;
        }
        if !completed.insert(key) {
            continue;
        }
        if !mask.count_ones().is_multiple_of(2) {
            rim.reverse();
        }
        let mut scope = rim.clone();
        let mut seen: HashSet<_> = scope.iter().copied().collect();
        for &f in &image_faces {
            for &v in source.corners(f) {
                if seen.insert(v as usize) {
                    scope.push(v as usize);
                }
            }
        }
        let mut graph = crate::neighborhood::build(
            &source.mesh,
            &scope,
            &source.flags.hidden.faces,
            None,
            budget.remaining(),
        )?;
        for (p, &v) in graph.points.iter_mut().zip(&graph.vertex_keys) {
            if let Some(p1) = v.source().and_then(|v| changed.get(&v)) {
                *p = (f64::from(p1[0]), f64::from(p1[1]), f64::from(p1[2]));
            }
        }
        let copied = match crate::clone_plan::reflected(
            crate::clone_plan::Source {
                boundary: clone_source.input.boundary,
                points: clone_source
                    .input
                    .points
                    .iter()
                    .map(|p| (f64::from(p[0]), f64::from(p[1]), f64::from(p[2])))
                    .collect(),
                faces: clone_source.input.faces.clone(),
            },
            &graph,
            image_faces.into_iter().collect(),
            mask,
            crate::reflection::MIRROR_DISTANCE,
            budget,
        ) {
            Ok(c) => c,
            Err(error) => {
                return Err(match error {
                    Error::Solve { message, .. } => Problem::Symmetry(message),
                    other => other.into(),
                });
            }
        };
        let crate::clone_plan::Plan {
            points,
            faces: polygons,
            vertices,
            edges,
            region: faces,
            donors,
            counts,
        } = copied;
        let donor_vertices: BTreeSet<_> = donors
            .iter()
            .flat_map(|&f| source.corners(f).iter().map(|&v| v as usize))
            .collect();
        copies.push(CopyRecord {
            ring: rim,
            layout: Expanded::mapped(
                layout.input.boundary,
                points
                    .into_iter()
                    .map(|p| [p.0 as f32, p.1 as f32, p.2 as f32])
                    .collect(),
                polygons,
            ),
            faces,
            edges,
            vertices,
            counts,
            donors,
            donor_vertices: donor_vertices.into_iter().collect(),
            selected,
        });
    }
    Ok(copies)
}
