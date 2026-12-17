// SPDX-License-Identifier: CC0-1.0
//! Retain Circle geometry through surroundings, interior relaxation, source projection and copies.
use crate::{
    Point,
    budget::Budget,
    errors::{Error, SolveError},
    region_context::{Problem, RegionContext, report},
    source_reflection::SourceReflection,
    vector::{cross, mathutils_dot, mathutils_length, mathutils_normalized, sub},
    work_queue::Expanded,
};
use pyo3::prelude::*;
use std::{
    collections::{BTreeSet, HashMap, HashSet},
    sync::Arc,
};
type CopyRows = (
    Vec<usize>,
    Expanded,
    Vec<usize>,
    Vec<usize>,
    Vec<usize>,
    Vec<(usize, usize)>,
    Vec<usize>,
    Vec<usize>,
    bool,
);
pub(crate) struct CopyRecord {
    pub(crate) ring: Vec<usize>,
    pub(crate) layout: Expanded,
    pub(crate) faces: Vec<usize>,
    pub(crate) edges: Vec<usize>,
    pub(crate) vertices: Vec<usize>,
    pub(crate) counts: Vec<(usize, usize)>,
    pub(crate) donors: Vec<usize>,
    pub(crate) donor_vertices: Vec<usize>,
    pub(crate) selected: bool,
}
impl CopyRecord {
    fn rows(&self) -> CopyRows {
        (
            self.ring.clone(),
            self.layout.clone(),
            self.faces.clone(),
            self.edges.clone(),
            self.vertices.clone(),
            self.counts.clone(),
            self.donors.clone(),
            self.donor_vertices.clone(),
            self.selected,
        )
    }
}
pub(crate) type SourceRecord = (
    Vec<usize>,
    Vec<usize>,
    Vec<usize>,
    Vec<usize>,
    Vec<(usize, usize)>,
);
#[pyclass(frozen)]
pub(crate) struct CircleFinished {
    pub(crate) source_record: Option<SourceRecord>,
    #[pyo3(get)]
    pub(crate) missed: usize,
    #[pyo3(get)]
    pub(crate) outside: usize,
    #[pyo3(get)]
    pub(crate) started: bool,
    base: Expanded,
    layout: Expanded,
    copies: Vec<CopyRecord>,
    initial: Vec<(usize, Point)>,
    phase: RegionContext,
    seed: (usize, usize, usize),
    triangles: usize,
}
#[pymethods]
impl CircleFinished {
    fn source_record(&self) -> Option<SourceRecord> {
        self.source_record.clone()
    }
    fn base(&self) -> Expanded {
        self.base.clone()
    }
    fn layout(&self) -> Expanded {
        self.layout.clone()
    }
    fn copies(&self) -> Vec<CopyRows> {
        self.copies.iter().map(CopyRecord::rows).collect()
    }
    fn initial(&self) -> Vec<(usize, Point)> {
        self.initial.clone()
    }
    fn phase(&self) -> PyResult<crate::mesh_input::Composition> {
        crate::mesh_input::shared_composition(&self.phase)
    }
    #[getter]
    fn seed(&self) -> (usize, usize, usize) {
        self.seed
    }
    #[getter]
    fn triangles(&self) -> usize {
        self.triangles
    }
}
impl CircleFinished {
    /// The finishing stage of the replaced circle published from `source` (`region_finish.rs`):
    /// the mirror-plane check, its quality and the comparison with the previous result. The
    /// phase already holds every published position, and its records are the circle and its
    /// copies, in their composition's order.
    pub(crate) fn finish(
        &self,
        source: &RegionContext,
        request: &crate::region_context::finished::FinishRequest,
        budget: &Budget,
    ) -> Result<crate::region_context::finished::Finish, Problem> {
        let source_faces = self
            .source_record
            .as_ref()
            .map(|record| record.1.iter().copied().collect::<BTreeSet<usize>>())
            .ok_or(Error::Invalid("A finished circle has no source record"))?;
        let records = std::iter::once((source_faces, None, true))
            .chain(
                self.copies
                    .iter()
                    .map(|copy| (copy.faces.iter().copied().collect(), None, copy.selected)),
            )
            .collect();
        crate::region_context::finished::finish(
            crate::region_context::finished::Finishing {
                source,
                phase: &self.phase,
                moved: Vec::new(),
                records,
                original_disabled: false,
                surface: (None, false),
                density: None,
            },
            request,
            budget,
        )
    }
}
pub(crate) struct Options {
    pub layers: usize,
    pub tangent: bool,
    pub relax: bool,
    pub constrained: bool,
    pub center: Point,
    pub normal: Option<Point>,
    pub area: f64,
    pub masks: Vec<u8>,
}
pub(crate) fn projection(py: Python<'_>, failure: crate::orbits::Failure) -> PyErr {
    let error = SolveError::new_err("Retained TopoCircle reflection failed");
    crate::errors::failure(py, &error)
        .expect("exception attributes")
        .projection_failure(py, failure)
        .expect("exception attributes");
    error
}
pub(crate) fn merge(points: &mut Vec<(usize, Point)>, updates: Vec<(usize, Point)>) {
    let mut rows: HashMap<_, _> = points
        .iter()
        .enumerate()
        .map(|(i, (v, _))| (*v, i))
        .collect();
    for (v, p) in updates {
        if let Some(&row) = rows.get(&v) {
            points[row].1 = p;
        } else {
            rows.insert(v, points.len());
            points.push((v, p));
        }
    }
}
fn diagonals(candidate: &Expanded, normal: Point, budget: &Budget) -> Result<Expanded, Error> {
    let mut faces = candidate.input.2.clone();
    let mut scratch = crate::validation::PolygonCheck::default();
    for face in &mut faces {
        budget.check()?;
        if !crate::face_checks::valid_indexed(&candidate.input.1, face) {
            if face.len() != 4 {
                return Err(Error::Solve(
                    "The attempted layout contains overlapping or zero-area faces. Topopatch discarded the attempted result.",
                    0,
                ));
            }
            face.rotate_left(1);
            if !crate::face_checks::valid_indexed(&candidate.input.1, face) {
                return Err(Error::Solve(
                    "The attempted layout contains overlapping or zero-area faces. Topopatch discarded the attempted result.",
                    0,
                ));
            }
        }
        let polygon: Vec<_> = face.iter().map(|&v| candidate.input.1[v]).collect();
        let facing = crate::validation::polygon_normal(&polygon);
        if mathutils_dot(facing, normal) <= 0.
            || !crate::validation::canonical_polygon(
                &polygon,
                facing,
                crate::validation::mathutils_area(&polygon),
                &mut scratch,
                &|| budget.check(),
            )?
        {
            return Err(Error::Solve(
                "The attempted layout contains overlapping or zero-area faces. Topopatch discarded the attempted result.",
                0,
            ));
        }
    }
    Ok(candidate.remapped(candidate.input.0, candidate.input.1.clone(), faces))
}
pub(crate) fn creation_order(layout: &Expanded) -> Expanded {
    let mut order: Vec<_> = (0..layout.input.0).collect();
    let mut seen: HashSet<_> = order.iter().copied().collect();
    for &v in layout.input.2.iter().flatten() {
        if seen.insert(v) {
            order.push(v);
        }
    }
    let rows: HashMap<_, _> = order.iter().enumerate().map(|(i, &v)| (v, i)).collect();
    layout.remapped(
        layout.input.0,
        order.iter().map(|&v| layout.input.1[v]).collect(),
        layout
            .input
            .2
            .iter()
            .map(|f| f.iter().map(|v| rows[v]).collect())
            .collect(),
    )
}
pub(crate) fn source_projection(
    source: &RegionContext,
    py: Python<'_>,
    maps: impl Into<Arc<Vec<(usize, Vec<i32>)>>>,
    initial: &mut Vec<(usize, Point)>,
    strict: bool,
    budget: &Budget,
) -> PyResult<()> {
    let maps = maps.into();
    // Concurrent searches may be waiting for Python: hold it only to build errors.
    let outcome = py.detach(
        || -> Result<Option<crate::orbits::Failure>, (PyErr, Option<usize>)> {
            let context = source
                .eligibility(budget)
                .map_err(|error| (error.into(), None))?;
            if maps.is_empty() {
                let hidden: Vec<_> = initial
                    .iter()
                    .filter_map(|&(v, p)| {
                        (context.hidden[v] && mathutils_length(sub(p, source.point(v))) > 1e-7)
                            .then_some(v)
                    })
                    .collect();
                if !hidden.is_empty() {
                    return Ok(Some((crate::orbits::HIDDEN_MOVED, hidden, 0.)));
                }
                return Ok(None);
            }
            let mut reflection = SourceReflection::new(
                maps,
                context.hidden.clone(),
                context.open_rim.clone(),
                crate::reflection::MIRROR_DISTANCE,
                source.flags.hidden_vertices.len(),
            )
            .map_err(|error| (error.into(), None))?;
            let roots: Vec<_> = initial.iter().map(|(v, _)| *v).collect();
            if let Err(error) = reflection.register(&roots, &source.mesh, budget) {
                return Err((error, reflection.failed));
            }
            let mut proposals = vec![None; reflection.orbits.len()];
            for &(v, p) in initial.iter() {
                proposals[reflection.rows[&v]] = Some(p.map(f64::from));
            }
            let order: Vec<_> = roots.iter().map(|v| reflection.rows[v]).collect();
            let projected = crate::orbits::project(
                &reflection.orbits,
                &mut proposals,
                &order,
                strict,
                crate::reflection::MIRROR_DISTANCE,
            );
            if let Some((code, rows, distance)) = projected.failure {
                return Ok(Some((
                    code,
                    rows.into_iter().map(|r| reflection.sources[r]).collect(),
                    distance,
                )));
            }
            merge(
                initial,
                projected
                    .assignments
                    .into_iter()
                    .map(|(row, p)| (reflection.sources[row], p.map(|v| v as f32)))
                    .collect(),
            );
            Ok(None)
        },
    );
    match outcome {
        Ok(None) => Ok(()),
        Ok(Some(failure)) => Err(projection(py, failure)),
        Err((error, failed)) => {
            if let Some(v) = failed {
                crate::errors::failure(py, &error)?.source_reflection_vertex = Some(v);
            }
            Err(error)
        }
    }
}
#[allow(clippy::too_many_arguments)]
pub(crate) fn reflected_copies(
    source: &RegionContext,
    layout: &Expanded,
    boundary: &BTreeSet<usize>,
    images: Vec<crate::region_context::images::Image>,
    changed: &HashMap<usize, Point>,
    budget: &Budget,
) -> Result<Vec<CopyRecord>, Problem> {
    let mut copies = Vec::new();
    let clone_source = creation_order(layout);
    let mut completed = HashSet::from([boundary.clone()]);
    for (mut rim, image_faces, mask, selected) in images.into_iter().skip(1) {
        budget.check()?;
        let key: BTreeSet<_> = rim.iter().copied().collect();
        if &key == boundary {
            if let Err(error) =
                crate::circle_construction::correspondence(&clone_source, &[mask], budget, false)
            {
                return Err(match error {
                    Error::Solve(message, _) => Problem::SymmetryMismatch(message),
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
        let graph = crate::neighborhood::build(
            &source.mesh,
            &scope,
            &source.flags.hidden_faces,
            budget.remaining(),
        )?;
        let mut graph =
            Arc::unwrap_or_clone(crate::graph_context::GraphContext::captured(graph).graph);
        for (p, &v) in graph.points.iter_mut().zip(&graph.vertex_keys) {
            if let Some(p1) = changed.get(&(v as usize)) {
                *p = (f64::from(p1[0]), f64::from(p1[1]), f64::from(p1[2]));
            }
        }
        let copied = match crate::clone_plan::reflected(
            (
                clone_source.input.0,
                clone_source
                    .input
                    .1
                    .iter()
                    .map(|p| (f64::from(p[0]), f64::from(p[1]), f64::from(p[2])))
                    .collect(),
                clone_source.input.2.clone(),
            ),
            &graph,
            image_faces.into_iter().map(|f| f as i64).collect(),
            mask,
            crate::reflection::MIRROR_DISTANCE,
            budget,
        ) {
            Ok(c) => c,
            Err(error) => {
                return Err(match error {
                    Error::Solve(message, _) => Problem::Symmetry(message),
                    other => other.into(),
                });
            }
        };
        let (points, polygons, vertices, edges, faces, donors, counts, _) = copied;
        if vertices
            .iter()
            .chain(&edges)
            .chain(&faces)
            .chain(&donors)
            .any(|&v| v < 0)
        {
            return Err(
                Error::Invalid("Mirrored TopoCircle returned virtual source removals").into(),
            );
        }
        let donors: Vec<_> = donors.into_iter().map(|f| f as usize).collect();
        let donor_vertices: BTreeSet<_> = donors
            .iter()
            .flat_map(|&f| source.corners(f).iter().map(|&v| v as usize))
            .collect();
        copies.push(CopyRecord {
            ring: rim,
            layout: Expanded::mapped(
                layout.input.0,
                points
                    .into_iter()
                    .map(|p| [p.0 as f32, p.1 as f32, p.2 as f32])
                    .collect(),
                polygons,
            ),
            faces: faces.into_iter().map(|v| v as usize).collect(),
            edges: edges.into_iter().map(|v| v as usize).collect(),
            vertices: vertices.into_iter().map(|v| v as usize).collect(),
            counts: counts.into_iter().map(|(e, n)| (e as usize, n)).collect(),
            donors,
            donor_vertices: donor_vertices.into_iter().collect(),
            selected,
        });
    }
    Ok(copies)
}

pub(crate) fn complete(
    contexts: (&RegionContext, &RegionContext),
    py: Python<'_>,
    patches: (&Expanded, &Expanded),
    maps: crate::source_constraints::Maps,
    excluded: HashSet<usize>,
    options: Options,
    seconds: Option<f64>,
) -> PyResult<CircleFinished> {
    let (phase, source) = contexts;
    let (flat, shaped) = patches;
    if !crate::budget::valid_seconds(seconds)
        || options.center.iter().any(|x| !x.is_finite())
        || options
            .normal
            .is_some_and(|n| n.iter().any(|x| !x.is_finite()))
        || !options.area.is_finite()
        || options.area <= 0.
        || options.masks.iter().any(|&m| !(1..=7).contains(&m))
    {
        return Err(Error::Invalid("Invalid retained TopoCircle finishing options").into());
    }
    let budget = Budget::start(seconds);
    budget.check()?;
    let origin = phase.origin.as_ref().ok_or(Error::Invalid(
        "TopoCircle finishing phase has no source maps",
    ))?;
    if !Arc::ptr_eq(&origin.source, &source.mesh.topology) {
        return Err(Error::Invalid("TopoCircle finishing belongs to another source").into());
    }
    let trace = std::env::var_os("TOPOPATCH_TRACE_FILL_WORKFLOW").is_some();
    let started = std::time::Instant::now();
    let (repair, layers, worst, outcome, junctions, limit) = crate::circle_transition::repair(
        phase,
        py,
        flat,
        shaped,
        &maps,
        excluded.clone(),
        budget.remaining(),
    )?;
    if trace {
        eprintln!(
            "circle transition: {:.3}s, layers={layers}, outcome={outcome}",
            started.elapsed().as_secs_f64()
        );
    }
    if outcome != "complete" {
        let error = SolveError::new_err("Retained TopoCircle transition did not complete");
        crate::errors::failure(py, &error)?.repair(
            py,
            (layers, worst, outcome, junctions, limit),
            repair,
        )?;
        return Err(error);
    }
    let mut positions = repair.geometry()?;
    let ring: Vec<_> = origin.rings[0]
        .iter()
        .map(|&v| origin.vertices[v] as usize)
        .collect();
    let rows: Vec<_> = ring
        .iter()
        .copied()
        .chain(origin.created_vertices[0].iter().map(|&v| v as usize))
        .collect();
    if options.layers > 0 {
        // Concurrent searches may be waiting for Python: hold it only to build errors.
        let (mut owner, rim, nearby, preserved) = report(
            py,
            py.detach(|| -> Result<_, Problem> {
                let current = phase.with_mesh(&phase.mesh.updated(&positions)?)?;
                let context = current.eligibility(&budget)?;
                let (owner, rim, _, nearby, preserved) = crate::local_relaxation::border::capture(
                    &current,
                    &context,
                    origin.created[0].iter().map(|&f| f as usize).collect(),
                    options.layers + layers,
                    false,
                    Vec::new(),
                    None,
                    Some(BTreeSet::new()),
                    &budget,
                )?;
                let owner = if maps.is_empty() {
                    owner
                } else {
                    crate::local_relaxation::border::phase(
                        &owner,
                        &context,
                        maps.clone(),
                        origin.originals.clone(),
                        origin.vertices.clone(),
                        excluded.clone(),
                        rows.iter().copied().collect(),
                        ring.clone(),
                        &budget,
                    )?
                    .0
                };
                Ok((owner, rim, nearby, preserved))
            }),
        )?;
        let tolerance = owner.source_tolerance(py, rim, budget.remaining())?;
        let (moved, failure) = owner.run_source(
            py,
            tolerance,
            options.tangent,
            nearby,
            preserved.into_iter().collect(),
            budget.remaining(),
        )?;
        if let Some((code, failed, distance)) = failure {
            return Err(projection(
                py,
                (
                    code,
                    failed
                        .into_iter()
                        .map(|v| origin.originals[v] as usize)
                        .collect(),
                    distance,
                ),
            ));
        }
        merge(&mut positions, moved);
    }
    let mut base = py.detach(|| {
        let lookup: HashMap<_, _> = positions.iter().copied().collect();
        let points: Vec<_> = rows.iter().map(|v| lookup[v]).collect();
        let normal = options.normal.unwrap_or_else(|| {
            mathutils_normalized(cross(sub(points[1], points[0]), sub(points[2], points[1])))
        });
        diagonals(
            &Expanded::mapped(flat.input.0, points, flat.input.2.clone()),
            normal,
            &budget,
        )
    })?;
    let mut layout = if options.relax {
        py.detach(|| {
            crate::physical_relax::run(
                &base,
                &options.masks,
                crate::reflection::MIRROR_DISTANCE,
                &[],
                &budget,
            )
        })?
        .map_err(|reason| reason.error())?
    } else {
        base.clone()
    };
    let canonical = origin.rings[0].clone();
    let (mut initial, faces, removed_edges, boundary, removed_vertices) = report(
        py,
        py.detach(|| -> Result<_, Problem> {
            let initial: Vec<_> = positions
                .into_iter()
                .filter_map(|(row, p)| {
                    let old = origin.originals[row];
                    (old >= 0
                        && !excluded.contains(&(old as usize))
                        && mathutils_length(sub(source.point(old as usize), p)) > 1e-10)
                        .then_some((old as usize, p))
                })
                .collect();
            let faces: BTreeSet<_> = origin
                .faces
                .iter()
                .enumerate()
                .filter_map(|(f, &row)| (row < 0).then_some(f))
                .collect();
            let facts = source.facts(&faces, &budget)?;
            let barriers = source.ring_edges(&canonical, &facts.boundary);
            let removed_edges: Vec<_> = facts.edges.difference(&barriers).copied().collect();
            let boundary: BTreeSet<_> = canonical.iter().copied().collect();
            let removed_vertices: Vec<_> = facts.vertices.difference(&boundary).copied().collect();
            Ok((initial, faces, removed_edges, boundary, removed_vertices))
        }),
    )?;
    let mut copies: Vec<CopyRecord> = Vec::new();
    if options.constrained {
        source_projection(source, py, maps.clone(), &mut initial, true, &budget)?;
        let (constrained, reflected) = report(
            py,
            py.detach(|| -> Result<_, Problem> {
                let changed: HashMap<_, _> = initial.iter().copied().collect();
                let mut points = layout.input.1.clone();
                for (i, &v) in canonical.iter().enumerate() {
                    points[i] = changed.get(&v).copied().unwrap_or_else(|| source.point(v));
                }
                let layout = layout.remapped(layout.input.0, points, layout.input.2.clone());
                let images = crate::region_context::images::replacement(
                    source,
                    vec![(canonical.clone(), faces.iter().copied().collect())],
                    &maps,
                    &budget,
                )?;
                let copies =
                    reflected_copies(source, &layout, &boundary, images, &changed, &budget)?;
                Ok((layout, copies))
            }),
        )?;
        layout = constrained;
        if !options.relax {
            base = layout.clone();
        }
        copies = reflected;
    }
    if trace {
        eprintln!(
            "circle reflected copies: {:.3}s, copies={}",
            started.elapsed().as_secs_f64(),
            copies.len()
        );
    }
    let final_phase = py.detach(|| -> PyResult<_> {
        let mut edits = vec![(
            canonical.clone(),
            faces.iter().copied().collect(),
            removed_edges,
            removed_vertices,
            (
                layout.input.0,
                layout.input.1.clone(),
                layout.input.2.clone(),
            ),
            true,
        )];
        edits.extend(copies.iter().map(|copy| {
            (
                copy.ring.clone(),
                copy.faces.clone(),
                copy.edges.clone(),
                copy.vertices.clone(),
                (
                    copy.layout.input.0,
                    copy.layout.input.1.clone(),
                    copy.layout.input.2.clone(),
                ),
                copy.selected,
            )
        }));
        let composed = crate::splice::compose_shared(
            &source.mesh,
            edits,
            initial.clone(),
            source
                .flags
                .mesh_columns()
                .into_iter()
                .map(|values| values.as_slice())
                .collect(),
        )?;
        let final_phase = crate::mesh_input::composed_context(composed)?;
        if options.constrained {
            final_phase.prepare(&budget)?;
            let final_origin = final_phase.origin.as_ref().unwrap();
            let changed: Vec<_> = initial
                .iter()
                .map(|(v, _)| final_origin.vertices[*v] as usize)
                .chain(
                    final_origin
                        .created_vertices
                        .iter()
                        .flatten()
                        .map(|&v| v as usize),
                )
                .collect();
            let affected: BTreeSet<_> = changed
                .iter()
                .flat_map(|&v| {
                    final_phase
                        .mesh
                        .vertex_face_rows(v)
                        .iter()
                        .map(|&f| f as usize)
                })
                .collect();
            for f in affected {
                budget.check()?;
                if !crate::face_checks::valid(
                    &final_phase
                        .corners(f)
                        .iter()
                        .map(|&v| final_phase.point(v as usize))
                        .collect::<Vec<_>>(),
                ) {
                    return Err(Error::Solve("The attempted mirrored circle folds a face. The attempted result was discarded.", 0).into());
                }
            }
        }
        Ok(final_phase)
    })?;
    if !options.relax {
        let actual = py.detach(|| -> Result<_, Error> {
            let mut offsets = vec![0];
            let mut corners = Vec::new();
            for face in &layout.input.2 {
                corners.extend(face.iter().map(|&v| v as i32));
                offsets.push(corners.len() as i32);
            }
            let area = crate::area::PolygonArea::from_rows(layout.input.1.len(), offsets, corners)
                .map_err(Error::Invalid)?;
            area.measure_rows(layout.input.1.as_flattened())
                .map_err(Error::Invalid)
        })?;
        if trace {
            eprintln!("circle area: actual={actual:.9} target={:.9}", options.area);
        }
        if !actual.is_finite() || (actual / options.area - 1.).abs() > 5e-6 {
            let error = crate::errors::SolveError::new_err(
                "The final faces do not preserve the requested area closely enough. This command promises exact area, so the result was discarded. Another Interior layout or Goal Shape may meet that constraint.",
            );
            crate::errors::failure(py, &error)?.diagnostic = Some(format!(
                "Requested area {:.6e}. Final area {actual:.6e}. Areas are in squared mesh units. The accepted relative error is at most 0.0005%.",
                options.area
            ));
            return Err(error);
        }
    }
    let (seed, neighbor, face, triangles) = py.detach(|| -> Result<_, Error> {
        let candidates: BTreeSet<_> = layout.input.2.iter().flatten().copied().collect();
        let distance = |v: usize| {
            let d = sub(layout.input.1[v], options.center);
            let d = if let Some(normal) = options.normal {
                cross(d, normal)
            } else {
                d
            };
            mathutils_dot(d, d)
        };
        let seed = *candidates
            .iter()
            .min_by(|&&a, &&b| distance(a).total_cmp(&distance(b)).then(a.cmp(&b)))
            .ok_or(Error::Invalid("Completed TopoCircle has no seed vertex"))?;
        let face = layout
            .input
            .2
            .iter()
            .position(|f| f.contains(&seed))
            .unwrap();
        let polygon = &layout.input.2[face];
        let neighbor =
            polygon[(polygon.iter().position(|&v| v == seed).unwrap() + 1) % polygon.len()];
        let triangles = layout.input.2.iter().filter(|f| f.len() == 3).count()
            + copies
                .iter()
                .map(|copy| copy.layout.input.2.iter().filter(|f| f.len() == 3).count())
                .sum::<usize>();
        Ok((seed, neighbor, face, triangles))
    })?;
    Ok(CircleFinished {
        source_record: None,
        missed: 0,
        outside: 0,
        started: false,
        base,
        layout,
        copies,
        initial,
        phase: final_phase,
        seed: (seed, neighbor, face),
        triangles,
    })
}
