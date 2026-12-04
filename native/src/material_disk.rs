//! Fill planning across connected material domains and the independent whole-disk challenger.
use super::*;
use crate::material_crossings::Layout;
use crate::material_layout::{
    connected_domains, material_assemble, material_choices, material_reflect,
};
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
        let spacing = fit.spacing.max(1);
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
        allow_tris: bool,
        budget: &Budget,
    ) -> PyResult<Prepared> {
        let ids: Vec<_> = self.faces.iter().copied().collect();
        let rows: Vec<Vec<usize>> = ids
            .iter()
            .map(|&f| self.source.corners(f).iter().map(|&v| v as usize).collect())
            .collect();
        let point = |v: usize| self.source.point(v).map(f64::from);
        let density = options.fit.density;
        // A domain with an inadmissible source face must be rebuilt before a
        // separately valid proposal can change the density of another domain.
        let unusable = |row: &Vec<usize>| {
            let corners: Vec<_> = row.iter().map(|&v| self.source.point(v)).collect();
            !(row.len() == 4 || allow_tris && row.len() == 3)
                || !crate::face_checks::valid_indexed(&corners, &(0..row.len()).collect::<Vec<_>>())
        };
        let mut failed = Vec::new();
        let mut families = BTreeMap::<usize, Vec<usize>>::new();
        let mut copies = BTreeMap::<(i32, BTreeSet<usize>), (usize, Piece)>::new();
        let mut pieces = Vec::new();
        let mut odd = None;
        let mut levels = Vec::new();
        let mut built = false;
        let mut limited = false;
        let mut total_area = None;
        // An Inset has no fill that keeps some source domains: every domain is refilled.
        let require_all = matches!(options.fit.mode.as_str(), "CONCENTRIC" | "CONCENTRIC_GRID");

        let domains = py.detach(|| connected_domains(&rows, &slots, budget))?;
        for (members, mut border) in domains {
            budget.check()?;
            if members.iter().any(|&i| unusable(&rows[i])) {
                failed.push(pieces.len());
            }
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
            let mut multiring = None;
            if border.is_empty()
                && density.is_some_and(|(factor, scan)| factor > 1. && scan == 0)
                && members
                    .iter()
                    .all(|&i| rows[i].len() == 4 || allow_tris && rows[i].len() == 3)
            {
                let faces: BTreeSet<_> = faces.iter().copied().collect();
                let facts = report(py, py.detach(|| self.source.facts(&faces, budget)))?;
                let (rings, branches) = crate::region_context::boundary::trace(
                    &self.source.mesh.topology,
                    &facts.boundary,
                );
                if branches.is_empty()
                    && rings.len() > 1
                    && facts.vertices.len() + faces.len() + rings.len() - 2 == facts.edges.len()
                    && facts.edges.iter().all(|&e| {
                        self.source
                            .linked(e)
                            .iter()
                            .filter(|&&f| faces.contains(&(f as usize)))
                            .count()
                            <= 2
                    })
                {
                    border = rings.into_iter().flatten().collect();
                    multiring = Some((faces, facts.vertices));
                }
            }
            if multiring.is_none() && odd.is_none() && border.len() % 2 == 1 {
                odd = Some((slot, border.len()));
            }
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
                let fit = if let Some((members, vertices)) = multiring {
                    // The existing face count underallocates sparse material regions.
                    let measure = |f| -> Result<f64, Error> {
                        budget.check()?;
                        Ok(f64::from(crate::mesh_input::displayed_area_by(
                            self.source.corners(f),
                            |v| self.source.point(v),
                        )))
                    };
                    let area = match total_area {
                        Some(area) => area,
                        None => {
                            let area = ids.iter().copied().map(measure).sum::<Result<f64, _>>()?;
                            total_area = Some(area);
                            area
                        }
                    };
                    let share = if area > 0. {
                        members
                            .iter()
                            .copied()
                            .map(measure)
                            .sum::<Result<f64, _>>()?
                            / area
                    } else {
                        members.len() as f64 / ids.len() as f64
                    };
                    let wanted = share * ids.len() as f64 * options.fit.trial_factor;
                    py.detach(|| {
                        surface_rows::refine_source_rows(
                            &self.source,
                            &members,
                            &vertices,
                            &border,
                            &fixed,
                            &options.fit.axes,
                            options.fit.relax,
                            wanted,
                            budget,
                        )
                    })?
                    .map(|layout| (layout, None, false))
                    .ok_or_else(|| {
                        Error::Solve("No connected rows fit the material region.", 0).into()
                    })
                } else {
                    // An Inset Density increase also fits connected rows alongside the
                    // ordinary fit; they replace it when they come closer to the target.
                    let wanted = faces.len() as f64 * options.fit.trial_factor;
                    let rows_eligible = options.fit.inset
                        && matches!(density, Some((factor, 0)) if factor > 1.)
                        && faces.iter().all(|&f| {
                            let n = self.source.corners(f).len();
                            n == 4 || allow_tris && n == 3
                        });
                    let miss = |ordinary: &PyResult<DiskFit>| {
                        let made = ordinary
                            .as_ref()
                            .map_or(faces.len(), |fit| fit.0.input.2.len());
                        (made as f64 - wanted).abs()
                    };
                    let rows = |stop: &Budget| -> Result<Option<Expanded>, Error> {
                        let members = faces.iter().copied().collect();
                        let vertices = faces
                            .iter()
                            .flat_map(|&f| self.source.corners(f))
                            .map(|&v| v as usize)
                            .collect();
                        let Some(rows) = surface_rows::refine_source_rows(
                            &self.source,
                            &members,
                            &vertices,
                            &border,
                            &fixed,
                            &options.fit.axes,
                            options.fit.relax,
                            wanted,
                            stop,
                        )?
                        else {
                            return Ok(None);
                        };
                        let clear = crate::region_context::untangle::layout_clear(
                            &self.source,
                            &border,
                            &members,
                            &rows.input.1,
                            &rows.input.2,
                            stop,
                        )?;
                        Ok(clear.then_some(rows))
                    };
                    let (ordinary, alternative) = if rows_eligible {
                        crate::budget::prefer(
                            budget,
                            |budget| {
                                self.material_fit(
                                    py, &border, &faces, &fixed, &selected, options, budget,
                                )
                            },
                            |ordinary| {
                                ordinary.as_ref().err().is_none_or(|e| {
                                    e.is_instance_of::<crate::errors::SolveError>(py)
                                }) && miss(ordinary) > 0.5
                            },
                            rows,
                            |_| false,
                        )
                    } else {
                        let ordinary = self
                            .material_fit(py, &border, &faces, &fixed, &selected, options, budget);
                        (ordinary, None)
                    };
                    let closer = |rows: &Expanded| {
                        (rows.input.2.len() as f64 - wanted).abs() < miss(&ordinary)
                    };
                    match alternative {
                        Some(Ok(Some(rows))) if closer(&rows) => Ok((rows, None, false)),
                        Some(Ok(_) | Err(Error::Timeout)) | None => ordinary,
                        Some(Err(e)) => Err(e.into()),
                    }
                };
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
                    }
                    Err(e) => return Err(e),
                }
            } else if require_all {
                return Err(crate::errors::SolveError::new_err(format!(
                    "Material slot {slot} has no single closed rim for Inset."
                )));
            }
            families.entry(family).or_default().push(pieces.len());
            pieces.push((old, proposal, slot));
            levels.push(level);
        }
        let choices = if require_all {
            vec![Vec::new(), (0..pieces.len()).collect()]
        } else {
            let mut choices = material_choices(
                families.values().cloned().collect(),
                failed.clone(),
                pieces.len(),
                density.is_some_and(|(_, scan)| scan != 0),
                density.is_some(),
            );
            // A material can have a valid fit that moves away from the requested
            // density. Compare the useful refinements together without that piece.
            if let Some((factor, 0)) = density.filter(|&(factor, _)| factor != 1.) {
                let mut directional = Vec::new();
                for family in families.values() {
                    let change: isize = family
                        .iter()
                        .map(|&i| (pieces[i].1.2.len() as isize) - (pieces[i].0.2.len() as isize))
                        .sum();
                    if family.iter().any(|i| failed.contains(i))
                        || (change as f64) * (factor - 1.) > 0.
                    {
                        directional.extend(family);
                    }
                }
                directional.sort_unstable();
                if !choices.contains(&directional) {
                    choices.push(directional);
                }
            }
            choices
        };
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
    /// keep their samples; combinations of refilled and retained domains compete with a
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
            slots,
            masks.clone(),
            maps,
            selected.clone(),
            options,
            allow_tris,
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
            if require_all || !layouts.contains(&layout) || reproduced {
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
        if let Some(target) = target {
            let (original, masks) = (&original, &masks);
            jobs.push(Box::new(
                move |stop| match crate::material_strips::crossing_rows(
                    original,
                    masks,
                    &options.fit.axes,
                    target,
                    stop,
                ) {
                    Ok((rows, stopped)) => Ok((rows, stopped, None)),
                    Err(Error::Timeout) => Ok((Vec::new(), true, None)),
                    Err(error) => Err(error.into()),
                },
            ));
        }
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
                        masks.clone(),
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
                if (require_all || publish_fill) && i == 0 && !fitted.contains(&0) {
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
                masks.clone(),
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
