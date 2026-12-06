//! Fill planning across connected material domains and the independent whole-disk challenger.
use super::*;
use crate::material_crossings::Layout;
use crate::material_layout::{connected_domains, material_assemble, material_reflect};
use std::collections::BTreeMap;

type Piece = (Vec<usize>, Vec<crate::Point64>, Vec<Vec<usize>>);
/// A fitted disk, the coarseness it used and whether its search was time-limited.
type DiskFit = (Expanded, Option<usize>, bool);
/// Candidate layouts from one contest producer, whether it was cut short, and the level
/// the whole-disk challenger settled on (`None` for other producers).
type Produced = PyResult<(
    Vec<crate::material_crossings::Layout>,
    bool,
    Option<Option<usize>>,
)>;
/// What the chosen fill used: the coarseness levels of its fitted parts, whether any
/// part was replaced, and the first level any part or the whole disk settled on.
pub(crate) type Used = (Vec<usize>, bool, Option<usize>);
/// The layout, its material slots, whether the search was limited and what it used.
pub(crate) type Chosen = (Expanded, Vec<i32>, bool, Used);

/// The domains of one disk, assembled in every offered combination.
struct Prepared {
    /// One layout per combination, the unchanged source first.
    layouts: Vec<Layout>,
    /// The pieces each combination replaced.
    choices: Vec<Vec<usize>>,
    /// The coarseness each piece's fill used.
    levels: Vec<Option<usize>>,
    /// The first odd material border.
    odd: Option<(i32, usize)>,
    /// A domain fill was built, even one identical to its source faces.
    built: bool,
    limited: bool,
}

pub(crate) struct Options {
    /// How one disk is fitted: Adaptive at a coarseness, or a Density inset.
    pub fit: recovery::Options,
    /// Relax Interior smooths the joined fill against the source faces, not each domain.
    pub joint_relax: bool,
}

/// Marks a layout that came from the whole disk or a strip, not from material domains.
const WHOLE: usize = usize::MAX;

impl DiskInput {
    /// One fill of the disk `faces` inside `ring`.
    ///
    /// The search in planning coordinates comes first: it ranks whole layouts by their
    /// physical cells and answers in a fraction of the time surface rows take. A concave
    /// border on a forward-facing sheet is planned in its working plane, which keeps the
    /// outline's corners, and in the convex chart only after that plane refuses. Surface
    /// rows cover a disk whose planned searches all refuse.
    #[allow(clippy::too_many_arguments)]
    fn material_fit(
        &self,
        py: Python<'_>,
        ring: &[usize],
        faces: &[usize],
        masks: &[u8],
        selected: &Option<HashSet<usize>>,
        options: &Options,
        budget: &Budget,
    ) -> PyResult<DiskFit> {
        let fit = &options.fit;
        if fit.mode != "ADAPTIVE" {
            // Simple Fill and the Inset modes fit their rows once, as on a whole disk.
            let grid = fit.mode != "CONCENTRIC";
            let loops = if fit.mode == "GRID" {
                Some(0)
            } else {
                fit.loops
            };
            let disk = report(
                py,
                py.detach(|| {
                    super::prepare_owned(
                        &self.source,
                        ring.to_vec(),
                        faces.iter().copied().collect(),
                        Vec::new(),
                        masks.to_vec(),
                        "ORIGINAL",
                        fit.mode == "GRID" && ring.len() == 4,
                        selected.clone(),
                        budget.remaining(),
                        Some(false),
                        &fit.axes,
                        None,
                        false,
                        Some((grid, loops, fit.relax, fit.allow_tris)),
                        false,
                        None,
                    )
                }),
            )?;
            return match disk.fit(py, "ORIGINAL", fit, masks, budget, None) {
                // Simple Fill reports as coarseness 0, as it does on a whole disk.
                Ok((layout, relaxed, status)) => Ok((
                    relaxed.unwrap_or(layout),
                    (fit.mode == "GRID").then_some(0),
                    status.limited,
                )),
                Err(e) => Err(e.exception(py)),
            };
        }
        let mut concave_chart = false;
        let disk = loop {
            let mut disk = super::prepare_with_chart(
                &self.source,
                py,
                ring.to_vec(),
                faces.iter().copied().collect(),
                Vec::new(),
                masks.to_vec(),
                "ORIGINAL",
                false,
                selected.clone(),
                budget.remaining(),
                Some(false),
                &fit.axes,
                None,
                Some(concave_chart),
            )?;
            // Surface rows are the fallback below, not a step of this search.
            disk.row_probe = fit.row_request("ORIGINAL");
            // Reduction generators compare fixed material counts before the
            // assembled mesh has a usable stop. Give those trials their full
            // remaining allowance, as the browser does.
            let search = || disk.fit(py, "ORIGINAL", fit, masks, budget, None);
            let fitted = if fit.density.is_some() && fit.trial_factor < 1. {
                crate::budget::without_refinement(search)
            } else {
                search()
            };
            match fitted {
                Ok((layout, relaxed, status)) => {
                    return Ok((relaxed.unwrap_or(layout), status.level, status.limited));
                }
                Err(e) if !e.refused(py) => return Err(e.exception(py)),
                Err(_) if disk.planar_concave && !concave_chart => concave_chart = true,
                Err(_) => break disk,
            }
        };
        let spacing = fit.row_spacing();
        let factor = fit.density.map(|_| fit.trial_factor);
        if let Some((layout, _)) = py.detach(|| {
            surface_rows::build(
                &disk,
                &[],
                masks,
                &fit.axes,
                factor,
                spacing,
                fit.relax,
                budget,
            )
        })? {
            return Ok((layout, fit.density.is_none().then_some(spacing), false));
        }
        Err(Error::Solve("No tested layout fits this material region.", 0).into())
    }

    #[allow(clippy::too_many_arguments)]
    fn prepare_materials(
        &self,
        py: Python<'_>,
        slots: Vec<i32>,
        masks: Vec<u8>,
        maps: &crate::source_constraints::Maps,
        selected: Option<HashSet<usize>>,
        options: &Options,
        budget: &Budget,
    ) -> PyResult<Prepared> {
        let ids: Vec<_> = self.faces.iter().copied().collect();
        let rows: Vec<Vec<usize>> = ids
            .iter()
            .map(|&f| self.source.corners(f).iter().map(|&v| v as usize).collect())
            .collect();
        let point = |v: usize| self.source.point(v).map(f64::from);
        // A domain with an inadmissible source face must be rebuilt before a
        // separately valid proposal can change the density of another domain.
        let mut complete = true;

        let mut copies = BTreeMap::<(i32, BTreeSet<usize>), (usize, Piece)>::new();
        let mut pieces = Vec::new();
        let mut odd = None;
        let mut levels = Vec::new();
        let mut built = false;
        let mut limited = false;

        // An Inset has no fill that keeps some source domains: every domain is refilled.
        let require_all = matches!(options.fit.mode.as_str(), "CONCENTRIC" | "CONCENTRIC_GRID");

        let domains = py.detach(|| connected_domains(&rows, &slots, budget))?;
        for (members, border) in domains {
            budget.check()?;
            let mut vertices = Vec::new();
            let mut indices = BTreeMap::new();
            let mut old_faces = Vec::new();
            for &i in &members {
                old_faces.push(
                    rows[i]
                        .iter()
                        .map(|&v| {
                            *indices.entry(v).or_insert_with(|| {
                                vertices.push(v);
                                vertices.len() - 1
                            })
                        })
                        .collect(),
                );
            }
            let old = (
                vertices.clone(),
                vertices.iter().copied().map(point).collect(),
                old_faces,
            );
            let slot = slots[members[0]];
            let mut family = pieces.len();
            let mut proposal = old.clone();
            let mut level = None;
            let faces: Vec<_> = members.iter().map(|&i| ids[i]).collect();
            if odd.is_none() && border.len() % 2 == 1 {
                odd = Some((slot, border.len()));
            }
            let border_missing = border.len() < 3;
            let key = (slot, border.iter().copied().collect::<BTreeSet<_>>());
            // A reflected copy shares its parent's fit, whose coarseness is counted once.
            if let Some((parent, copy)) = copies.get(&key) {
                family = *parent;
                proposal = copy.clone();
            } else if border.len() >= 3 {
                let mut images = Vec::new();
                let mut fixed = Vec::new();
                for &mask in &masks {
                    let mut image = border.clone();
                    for (axis, map) in maps.iter() {
                        if mask & (1 << axis) != 0 {
                            for v in &mut image {
                                *v = map
                                    .get(*v)
                                    .copied()
                                    .filter(|&v| v >= 0)
                                    .ok_or(Error::Mismatch)?
                                    as usize;
                            }
                        }
                    }
                    if image.iter().copied().collect::<BTreeSet<_>>() == key.1 {
                        fixed.push(mask);
                    } else {
                        images.push((mask, image));
                    }
                }
                let started = std::env::var_os("TOPOPATCH_TRACE_FILL_WORKFLOW")
                    .is_some()
                    .then(std::time::Instant::now);
                let fit =
                    self.material_fit(py, &border, &faces, &fixed, &selected, options, budget);
                if let Some(started) = started {
                    let elapsed = started.elapsed().as_secs_f64() * 1000.;
                    match &fit {
                        Ok((layout, ..)) => eprintln!(
                            "material slot={slot} rim={} source={} made={} elapsed_ms={elapsed:.3}",
                            border.len(),
                            faces.len(),
                            layout.input.2.len(),
                        ),
                        Err(error) => eprintln!(
                            "material slot={slot} rim={} source={} elapsed_ms={elapsed:.3} {error}",
                            border.len(),
                            faces.len(),
                        ),
                    }
                }
                match fit {
                    Ok((layout, used, cut)) => {
                        limited |= cut;
                        level = used;
                        let pts: Vec<_> = layout.input.1.iter().map(|p| p.map(f64::from)).collect();
                        for (mask, image) in images {
                            let (points, faces) =
                                material_reflect(pts.clone(), layout.input.2.clone(), mask);
                            copies.insert(
                                (slot, image.iter().copied().collect()),
                                (family, (image, points, faces)),
                            );
                        }
                        proposal = (border, pts, layout.input.2.clone());
                        built = true;
                    }
                    Err(e) if !require_all && e.is_instance_of::<crate::errors::SolveError>(py) => {
                        complete = false;
                    }
                    Err(e) => return Err(e),
                }
            } else if require_all {
                return Err(crate::errors::SolveError::new_err(format!(
                    "Material slot {slot} has no single closed rim for Inset."
                )));
            }
            if border_missing {
                complete = false;
            }
            pieces.push((old, proposal, slot));
            levels.push(level);
        }
        let mut choices = vec![Vec::new()];
        if complete {
            choices.push((0..pieces.len()).collect());
        }
        let positions = self
            .ring
            .iter()
            .chain(pieces.iter().flat_map(|(a, b, _)| a.0.iter().chain(&b.0)))
            .map(|&v| (v, point(v)))
            .collect();
        Ok(Prepared {
            layouts: material_assemble(py, self.ring.clone(), positions, pieces, choices.clone())?,
            choices,
            levels,
            odd,
            built,
            limited,
        })
    }
}

impl DiskInput {
    /// Choose the fill of a disk with several materials.
    ///
    /// Each material domain is refilled inside its own border, so the material curves
    /// keep their samples; the assembled set of generated domains competes with a
    /// fill of the whole disk whose curves are re-traced across it, and for Density with
    /// strip layouts. One joint ranking picks the winner against the fan outside the rim.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn contest(
        &self,
        py: Python<'_>,
        slots: Vec<i32>,
        masks: Vec<u8>,
        maps: &crate::source_constraints::Maps,
        selected: Option<HashSet<usize>>,
        options: &Options,
        budget: &Budget,
        allow_tris: bool,
    ) -> PyResult<Chosen> {
        let result = self.contest_at(
            py, &slots, &masks, maps, &selected, options, budget, allow_tris,
        );
        if options.fit.mode != "ADAPTIVE"
            || options.fit.density.is_some()
            || options.fit.automatic
            || !result
                .as_ref()
                .is_err_and(|e| e.is_instance_of::<crate::errors::SolveError>(py))
        {
            return result;
        }
        // A domain fit can pass on its own and fail once joined. Regenerate the complete
        // layout at the next coarseness while retaining the original request's deadline.
        let Some(spacing) = options.fit.spacing.checked_add(1) else {
            return result;
        };
        let next = Options {
            fit: recovery::Options {
                spacing,
                ..options.fit.clone()
            },
            joint_relax: options.joint_relax,
        };
        self.contest_at(
            py, &slots, &masks, maps, &selected, &next, budget, allow_tris,
        )
        .or_else(|error| {
            if error.is_instance_of::<crate::errors::SolveError>(py) {
                result
            } else {
                Err(error)
            }
        })
    }

    #[allow(clippy::too_many_arguments)]
    fn contest_at(
        &self,
        py: Python<'_>,
        slots: &[i32],
        masks: &[u8],
        maps: &crate::source_constraints::Maps,
        selected: &Option<HashSet<usize>>,
        options: &Options,
        budget: &Budget,
        allow_tris: bool,
    ) -> PyResult<Chosen> {
        let rim = self.ring.len();
        let mode = options.fit.mode.as_str();
        // The Inset modes offer only the fill of every domain; the source is not a choice.
        let require_all = matches!(mode, "CONCENTRIC" | "CONCENTRIC_GRID");
        // Inset ends in a triangle fan by definition.
        let allow_tris = allow_tris || mode == "CONCENTRIC";
        let density = options.fit.density;
        let publish_fill = mode == "ADAPTIVE" && density.is_none();
        let target = density.map(|(factor, _)| factor * self.faces.len() as f64);
        let baseline = std::sync::OnceLock::new();
        let exterior = crate::region_context::untangle::LayoutBoundary {
            source: &self.source,
            rim: &self.ring,
            replaced: &self.faces,
            baseline: &baseline,
        };
        // The pieces each layout replaced, or `WHOLE`; and each piece's coarseness.
        let mut provenance: Vec<Vec<usize>> = Vec::new();
        let prepared = self.prepare_materials(
            py,
            slots.to_vec(),
            masks.to_vec(),
            maps,
            selected.clone(),
            options,
            budget,
        )?;
        let mut limited = prepared.limited;
        let odd_border = prepared.odd;
        let built = prepared.built;
        let levels = prepared.levels;
        let original = prepared.layouts[0].clone();
        let mut layouts = Vec::new();
        for (layout, choice) in prepared.layouts.into_iter().zip(prepared.choices) {
            let reproduced =
                publish_fill && layout == original && choice.iter().any(|&i| levels[i].is_some());
            if !choice.is_empty() || layouts.is_empty() || reproduced {
                layouts.push(layout);
                provenance.push(choice);
            }
        }
        let mut fitted = Vec::new();
        // Crossing rows, admitted strips and the whole-disk challenger are independent
        // candidates: they run together, each with the whole deadline, and are offered
        // in this order. Once one has produced a candidate, the others get the refinement
        // window, so ranking keeps its time.
        let mut jobs: Vec<crate::budget::Job<'_, Produced>> = Vec::new();
        if let Some(target) = target
            && target <= 6. * rim as f64
        {
            let (original, masks) = (&original, &masks);
            jobs.push(Box::new(move |stop| {
                Python::attach(|py| {
                    match crate::material_strips::admitted_strips(
                        py,
                        rim,
                        original.clone(),
                        masks.to_vec(),
                        target,
                        stop.remaining(),
                        Some(exterior),
                    ) {
                        Ok((mut strips, stopped)) => {
                            strips.sort_by(|a, b| {
                                a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal)
                            });
                            Ok((strips, stopped, None))
                        }
                        Err(e) if e.is_instance_of::<pyo3::exceptions::PyTimeoutError>(py) => {
                            Ok((Vec::new(), true, None))
                        }
                        Err(e) if e.is_instance_of::<crate::errors::SolveError>(py) => {
                            Ok((Vec::new(), false, None))
                        }
                        Err(e) => Err(e),
                    }
                })
            }));
        }
        if !require_all {
            let (original, masks, selected) = (&original, &masks, &selected);
            jobs.push(Box::new(move |stop| {
                Python::attach(|py| {
                    let challenger = (|| {
                        let faces: Vec<_> = self.faces.iter().copied().collect();
                        let (g, level, cut) = self
                            .material_fit(py, &self.ring, &faces, masks, selected, options, stop)?;
                        let points = g.input.1.iter().map(|p| p.map(f64::from)).collect();
                        Ok::<_, PyErr>(
                            crate::material_crossings::material_crossings(
                                py,
                                rim,
                                original.clone(),
                                (points, g.input.2.clone()),
                                stop.remaining(),
                            )?
                            .map(|(p, slots)| ((p, g.input.2.clone(), slots), level, cut)),
                        )
                    })();
                    match challenger {
                        Ok(Some((layout, level, cut))) => Ok((vec![layout], cut, Some(level))),
                        Err(e) if e.is_instance_of::<pyo3::exceptions::PyTimeoutError>(py) => {
                            Ok((Vec::new(), true, None))
                        }
                        Err(e) if !e.is_instance_of::<crate::errors::SolveError>(py) => Err(e),
                        _ => Ok((Vec::new(), false, None)),
                    }
                })
            }));
        }
        let produced = crate::budget::together(py, budget, jobs, |produced| {
            produced
                .as_ref()
                .is_ok_and(|(layouts, ..)| !layouts.is_empty())
        });
        let mut whole_level = None;
        for result in produced {
            let (candidates, stopped, level) = result?;
            limited |= stopped;
            if level.is_some() {
                whole_level = level.flatten();
            }
            for layout in candidates {
                offer(&mut layouts, &mut fitted, layout);
            }
        }
        let original = layouts[0].clone();
        let outside = crate::material_source::outside(
            &self.source,
            &self.ring,
            &self.faces.iter().copied().collect::<Vec<_>>(),
            budget,
        )?;
        // Relax Interior smooths the joined fill against the faces it replaces.
        let guide = options.joint_relax.then(|| {
            (
                original
                    .0
                    .iter()
                    .map(|p| p.map(|x| x as f32))
                    .collect::<Vec<_>>(),
                original.1.clone(),
            )
        });
        let odd_refusal = |slot: i32, count: usize| {
            crate::errors::SolveError::new_err(format!(
                "Material slot {slot} has a region with {count} boundary edges. An all-quad fill needs an even boundary count. Enable Allow Tris to permit triangles."
            ))
        };
        let rank = |layouts: &[Layout],
                    fitted: &[usize]|
         -> PyResult<(Expanded, Vec<i32>, bool, usize)> {
            if layouts.len() == 1 && fitted.is_empty() && layouts[0] == original && !built {
                // An odd material border without Allow Tris is a proof, not a planner defect.
                if !allow_tris && let Some((slot, count)) = odd_border {
                    return Err(odd_refusal(slot, count));
                }
                return Err(crate::errors::SolveError::new_err(
                    "The 3D planner could not fit the material regions. Please report this as a bug.",
                ));
            }
            let mut valid = Vec::new();
            let mut sources = Vec::new();
            let mut fitting = Vec::new();
            for (i, layout) in layouts.iter().enumerate() {
                if i == 0 && !fitted.contains(&0) {
                    continue;
                }
                if layout
                    .1
                    .iter()
                    .all(|f| f.len() == 4 || allow_tris && f.len() == 3)
                    && density.is_none_or(|(factor, scan)| {
                        scan == 0
                            || crate::density_inset::density_distance(
                                layout.1.len() as f64 / self.faces.len() as f64,
                                factor,
                                scan,
                            )
                            .is_some()
                    })
                {
                    if fitted.contains(&i) {
                        fitting.push(valid.len());
                    }
                    valid.push(layout.clone());
                    sources.push(i);
                }
            }
            if valid.is_empty() {
                if !allow_tris && let Some((slot, count)) = odd_border {
                    return Err(odd_refusal(slot, count));
                }
                return Err(Error::Solve(
                    if density.is_some() {
                        "No material fill fits the requested density."
                    } else {
                        "No fill preserved the material curves with the permitted face types."
                    },
                    0,
                )
                .into());
            }
            let (i, (points, faces), stopped) = crate::material_layout::admitted_layout(
                py,
                rim,
                valid,
                outside.clone(),
                budget.remaining(),
                masks.to_vec(),
                crate::reflection::MIRROR_DISTANCE,
                target,
                guide.clone(),
                fitting,
                Some(exterior),
            )?;
            let winner = sources[i];
            Ok((
                Expanded::mapped(
                    rim,
                    points.into_iter().map(|p| p.map(|x| x as f32)).collect(),
                    faces,
                ),
                layouts[winner].2.clone(),
                stopped,
                winner,
            ))
        };
        let (g, slots, stopped, chosen) = rank(&layouts, &fitted)?;
        // A whole-disk or strip layout replaces the domain combination it equals.
        provenance.resize(layouts.len(), vec![WHOLE]);
        for &i in &fitted {
            if let Some(choice) = provenance.get_mut(i) {
                *choice = vec![WHOLE];
            }
        }
        let choice = provenance.get(chosen).cloned().unwrap_or_default();
        let used_levels = if choice == [WHOLE] {
            whole_level.into_iter().collect()
        } else {
            choice
                .iter()
                .filter_map(|&piece| levels.get(piece).copied().flatten())
                .collect()
        };
        let first = levels.iter().flatten().next().copied().or(whole_level);
        Ok((
            g,
            slots,
            limited || stopped,
            (used_levels, !choice.is_empty(), first),
        ))
    }
}

fn offer(layouts: &mut Vec<Layout>, fitted: &mut Vec<usize>, layout: Layout) {
    let index = layouts
        .iter()
        .position(|g| *g == layout)
        .unwrap_or_else(|| {
            layouts.push(layout);
            layouts.len() - 1
        });
    if !fitted.contains(&index) {
        fitted.push(index);
    }
}
