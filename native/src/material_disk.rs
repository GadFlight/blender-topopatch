// SPDX-License-Identifier: CC0-1.0
//! Fill planning across connected material domains and the independent whole-disk challenger.
use super::*;
use crate::material_crossings::Layout;
use crate::material_layout::{domain_loops, material_assemble, material_reflect};
use crate::region_context::Problem;
use std::collections::BTreeMap;

#[path = "material_resample.rs"]
mod resample;

type Piece = (Vec<usize>, Vec<crate::Point64>, Vec<Vec<usize>>);
/// A fitted disk, the coarseness it used and whether its search was time-limited.
type DiskFit = (Expanded, Option<usize>, bool);
type Produced = PyResult<(Vec<JoinedInput>, bool)>;
/// The coarseness levels of the chosen fill's fitted parts.
pub(crate) type Used = Vec<usize>;
/// The layout, its material slots, whether the search was limited and what it used.
pub(crate) type Chosen = (Expanded, Vec<i32>, bool, Used);

type Links = Vec<crate::candidate_audit::Link>;
struct JoinedInput {
    layout: Layout,
    parents: Links,
    origins: Vec<&'static str>,
    levels: Used,
}

impl JoinedInput {
    fn generated(layout: Layout, origin: &'static str) -> Self {
        Self {
            layout,
            parents: Vec::new(),
            origins: vec![origin],
            levels: Vec::new(),
        }
    }
    fn refined(&self, layout: Layout) -> Self {
        Self {
            layout,
            parents: self.parents.clone(),
            origins: self.origins.clone(),
            levels: self.levels.clone(),
        }
    }
}

impl Prepared {
    fn generated(mut self) -> Vec<JoinedInput> {
        self.take_inputs(false)
    }

    fn take_inputs(&mut self, include_reference: bool) -> Vec<JoinedInput> {
        std::mem::take(&mut self.layouts)
            .into_iter()
            .zip(std::mem::take(&mut self.parents))
            .zip(std::mem::take(&mut self.origins))
            .zip(std::mem::take(&mut self.choices))
            .enumerate()
            .filter(|(i, (_, choice))| (include_reference && *i == 0) || !choice.is_empty())
            .map(|(_, (((layout, parents), origins), choice))| JoinedInput {
                layout,
                parents,
                origins,
                levels: choice.into_iter().filter_map(|i| self.levels[i]).collect(),
            })
            .collect()
    }
}

/// The refilled domains of one disk, assembled into whole layouts.
struct Prepared {
    /// The unchanged source, which is never offered, then each assembled fill.
    layouts: Vec<Layout>,
    /// The contests that chose each layout's generated pieces.
    origins: Vec<Vec<&'static str>>,
    parents: Vec<Vec<crate::candidate_audit::Link>>,
    /// The pieces each layout replaced.
    choices: Vec<Vec<usize>>,
    /// The coarseness each piece's fill used.
    levels: Vec<Option<usize>>,
    /// The first odd material border.
    odd: Option<DomainRefusal>,
    /// A domain fill was built, even one identical to its source faces.
    built: bool,
    missing_rim: Option<DomainRefusal>,
    region_failure: Option<PyErr>,
    limited: bool,
}

struct DomainRefusal {
    slot: i32,
    faces: usize,
    border: Vec<usize>,
}

impl DomainRefusal {
    fn error(&self, py: Python<'_>, reason: &str, cause: Option<&PyErr>) -> PyErr {
        let Self {
            slot,
            faces,
            border,
        } = self;
        let mut message = format!(
            "Material slot {slot} could not be rebuilt in a region of {faces} {}. {reason}",
            if *faces == 1 { "face" } else { "faces" }
        );
        if !border.is_empty() {
            message.push_str(" Show Problem Vertices marks the region's border.");
        }
        let error = crate::errors::SolveError::new_err(message);
        let mut evidence = crate::errors::failure(py, &error).expect("exception attributes");
        evidence.reasons = crate::errors::reason::MATERIAL_DOMAIN;
        evidence
            .vertices(py, border.clone())
            .expect("exception attributes");
        if let Some(cause) = cause {
            evidence.reasons |= crate::errors::reasons(py, cause);
            evidence.diagnostic = crate::errors::diagnostic(py, cause);
        }
        error
    }
}

pub(crate) struct Options {
    /// How one disk is fitted: Adaptive at a coarseness, or a Density inset.
    pub fit: recovery::Options,
    /// Relax Interior smooths the joined fill against the source faces, not each domain.
    pub joint_relax: bool,
}

struct MaterialRegion<'a> {
    source: &'a RegionContext,
    ring: &'a [usize],
    faces: &'a BTreeSet<usize>,
}

impl MaterialRegion<'_> {
    /// Whether a material domain is bounded by exactly two loops, the only kind whose
    /// layout follows a requested band row count in `prepare_materials`.
    fn has_two_loop_domain(&self, slots: &[i32], budget: &Budget) -> Result<bool, Error> {
        let rows: Vec<Vec<usize>> = self
            .faces
            .iter()
            .map(|&f| self.source.corners(f).iter().map(|&v| v as usize).collect())
            .collect();
        Ok(domain_loops(&rows, slots, budget)?
            .iter()
            .any(|(_, loops)| loops.len() == 2))
    }

    /// Fit one material domain on its 3D surface.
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
                        self.source,
                        ring.to_vec(),
                        faces.iter().copied().collect(),
                        Vec::new(),
                        masks.to_vec(),
                        "ORIGINAL",
                        fit.mode == "GRID" && ring.len() == 4,
                        selected.clone(),
                        budget.remaining(),
                        true,
                        &fit.axes,
                        None,
                        false,
                        Some((grid, loops, fit.relax, fit.allow_tris)),
                        false,
                    )
                }),
            )?;
            return match disk.fit(py, "ORIGINAL", fit, masks, budget, None) {
                // Simple Fill reports as coarseness 0, as it does on a whole disk.
                Ok((layout, relaxed, status)) => {
                    let mut layout = relaxed.unwrap_or(layout);
                    if fit.mode == "CONCENTRIC_GRID" && loops == Some(0) && fit.density.is_some() {
                        let target = fit.trial_factor * faces.len() as f64;
                        layout = py.detach(|| {
                            surface_rows::retarget_cap(
                                &disk, layout, target, masks, &fit.axes, fit.relax, budget,
                            )
                        })?;
                    }
                    Ok((layout, (fit.mode == "GRID").then_some(0), status.limited))
                }
                Err(e) => Err(e.exception(py)),
            };
        }
        let disk = report(
            py,
            py.detach(|| {
                super::prepare_owned(
                    self.source,
                    ring.to_vec(),
                    faces.iter().copied().collect(),
                    Vec::new(),
                    masks.to_vec(),
                    "ORIGINAL",
                    false,
                    selected.clone(),
                    budget.remaining(),
                    true,
                    &fit.axes,
                    None,
                    false,
                    None,
                    true,
                )
            }),
        )?;
        let mut domain = budget.clone();
        domain.row_interval = fit.walk.map(|w| w.bounds).or(budget.row_interval);
        let spacing = fit.row_spacing();
        let factor = fit.density.map(|_| fit.trial_factor);
        if fit.allow_tris && !ring.len().is_multiple_of(2) {
            let target = factor.map(|f| f * faces.len() as f64);
            let (layout, _, limited) = py.detach(|| {
                surface_rows::odd_inset(&disk, None, masks, &fit.axes, fit.relax, budget, target)
            })?;
            return Ok((layout, fit.density.is_none().then_some(spacing), limited));
        }
        if let Some((layout, _)) = py.detach(|| {
            surface_rows::build(
                &disk,
                &[],
                masks,
                &fit.axes,
                factor,
                spacing,
                fit.relax,
                &domain,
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
        regular_islands: bool,
        band_rows: Option<usize>,
        source_only: bool,
    ) -> PyResult<Prepared> {
        // Every domain needs a fresh candidate before the combined fill can
        // publish. Another domain's old faces are temporary geometry here.
        // The assembled result is checked against the actual retained mesh.
        let scoped = self.source.replacing_together(self.faces);
        let domain_planner = MaterialRegion {
            source: &scoped,
            ring: self.ring,
            faces: self.faces,
        };
        let ids: Vec<_> = self.faces.iter().copied().collect();
        let rows: Vec<Vec<usize>> = ids
            .iter()
            .map(|&f| self.source.corners(f).iter().map(|&v| v as usize).collect())
            .collect();
        let point = |v: usize| self.source.point(v).map(f64::from);
        // A domain with an inadmissible source face must be rebuilt before a
        // separately valid proposal can change the density of another domain.
        let mut complete = true;

        let mut copies = BTreeMap::<
            (i32, BTreeSet<usize>),
            (
                usize,
                Piece,
                Vec<&'static str>,
                Option<crate::candidate_audit::Link>,
            ),
        >::new();
        let mut piece_origins = Vec::new();
        let mut piece_links = Vec::new();
        let mut pieces = Vec::new();
        let mut odd = None;
        let mut missing_rim = None;
        let mut region_failure = None;
        let mut levels = Vec::new();
        let mut built = false;
        let mut limited = false;

        // The Inset modes offer only the fill of every domain.
        let require_all = matches!(options.fit.mode.as_str(), "CONCENTRIC" | "CONCENTRIC_GRID");

        let areas: Vec<_> = if !source_only && options.fit.density.is_some() {
            rows.iter()
                .map(|r| {
                    f64::from(crate::mesh_input::newell_area(
                        r.iter().map(|&v| self.source.point(v)),
                    ))
                })
                .collect()
        } else {
            Vec::new()
        };
        let total_area = areas.iter().sum::<f64>();
        let domains = py.detach(|| domain_loops(&rows, &slots, budget))?;
        let domain_options = |members: &[usize]| {
            (total_area > 0.).then(|| {
                let wanted = ids.len() as f64
                    * options.fit.trial_factor
                    * members.iter().map(|&i| areas[i]).sum::<f64>()
                    / total_area;
                let factor = wanted.max(1.) / members.len() as f64;
                Options {
                    fit: recovery::Options {
                        density: Some((factor, 0)),
                        trial_factor: factor,
                        density_footprint: None,
                        ..options.fit.clone()
                    },
                    joint_relax: options.joint_relax,
                }
            })
        };
        let mut prefitted = BTreeMap::new();
        if !source_only
            && masks.is_empty()
            && domains.len() >= 6
            && total_area > 0.
            && !regular_islands
        {
            let disks = domains
                .iter()
                .filter_map(|(members, loops)| match loops.as_slice() {
                    [border] if border.len() >= 3 => Some((members, border)),
                    _ => None,
                })
                .collect();
            let results = crate::budget::concurrently(
                py,
                budget,
                disks,
                |py, (members, border), stop| {
                    let local = domain_options(members);
                    let faces: Vec<_> = members.iter().map(|&i| ids[i]).collect();
                    (
                        members[0],
                        domain_planner.material_fit(
                            py,
                            border,
                            &faces,
                            &[],
                            &selected,
                            local.as_ref().unwrap_or(options),
                            stop,
                        ),
                    )
                },
                |_| false,
            );
            prefitted.extend(results);
        }
        for (members, loops) in domains {
            let local = domain_options(&members);
            let options = local.as_ref().unwrap_or(options);
            let mut border = if loops.len() == 1 {
                loops[0].clone()
            } else {
                Vec::new()
            };
            let band = loops.len() >= 2 && options.fit.goal == "ORIGINAL";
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
            let mut origins = Vec::new();
            let mut level = None;
            let faces: Vec<_> = members.iter().map(|&i| ids[i]).collect();
            if border.len() < 3 && !band && missing_rim.is_none() {
                let boundary = if loops.is_empty() {
                    py.detach(|| self.source.facts(&faces.iter().copied().collect(), budget))
                        .map_err(|e| e.exception(py))?
                        .boundary
                        .iter()
                        .flat_map(|&e| self.source.ends(e))
                        .collect::<BTreeSet<_>>()
                        .into_iter()
                        .collect()
                } else {
                    loops.iter().flatten().copied().collect()
                };
                missing_rim = Some(DomainRefusal {
                    slot,
                    faces: faces.len(),
                    border: boundary,
                });
            }
            let boundary_count = loops.iter().map(Vec::len).sum::<usize>();
            if odd.is_none() && boundary_count % 2 == 1 {
                odd = Some(DomainRefusal {
                    slot,
                    faces: faces.len(),
                    border: loops.iter().flatten().copied().collect(),
                });
            }
            let mut link = None;
            if source_only {
                piece_links.push(None);
                piece_origins.push(Vec::new());
                pieces.push((old.clone(), old, slot));
                levels.push(None);
                complete = false;
                continue;
            }
            let border_missing = border.len() < 3 && !band;
            let key = (slot, border.iter().copied().collect::<BTreeSet<_>>());
            // A reflected copy shares its parent's fit, whose coarseness is counted once.
            if band {
                border = loops.iter().flatten().copied().collect();
                let boundary: BTreeSet<_> = border.iter().copied().collect();
                let fixed = masks
                    .iter()
                    .copied()
                    .filter(|&mask| {
                        boundary.iter().all(|&v| {
                            let mut w = v;
                            for (axis, map) in maps.iter() {
                                if mask & (1 << axis) != 0 {
                                    let Some(mapped) = map.get(w).copied().filter(|&i| i >= 0)
                                    else {
                                        return false;
                                    };
                                    w = mapped as usize;
                                }
                            }
                            boundary.contains(&w)
                        })
                    })
                    .collect();
                let requested = band_rows.or_else(|| {
                    require_all.then(|| {
                        options.fit.loops.map_or_else(
                            || {
                                (2. * faces.len() as f64 / border.len() as f64)
                                    .round()
                                    .max(1.) as usize
                            },
                            |n| n.saturating_add(1),
                        )
                    })
                });
                let compact = py.detach(|| -> Result<_, Error> {
                    let Some(count) = requested.filter(|_| loops.len() == 2) else {
                        return Ok(None);
                    };
                    let tree = crate::surface_projector::TriangleDistance::from_mesh(
                        &self.source.mesh,
                        faces.clone(),
                        budget,
                    )?;
                    Ok(crate::material_contours::contour_rows(
                        &loops[0].iter().copied().map(point).collect::<Vec<_>>(),
                        &loops[1].iter().copied().map(point).collect::<Vec<_>>(),
                        count,
                        options.fit.mode == "CONCENTRIC",
                        &tree,
                        budget,
                    )?
                    .filter(|(points, quads)| {
                        options.fit.axes.is_empty()
                            || crate::work_queue::preserves_seam(
                                &points
                                    .iter()
                                    .map(|p| p.map(|x| x as f32))
                                    .collect::<Vec<_>>(),
                                quads,
                                &options.fit.axes,
                                crate::reflection::MIRROR_DISTANCE,
                            )
                    }))
                })?;
                if let Some((points, quads)) = compact {
                    proposal = (border, points, quads);
                    built = true;
                } else {
                    let ring_count = if loops.len() > 2 {
                        options.fit.loops.map(|n| n + 1)
                    } else {
                        options.fit.loops.and_then(|n| require_all.then_some(n + 1))
                    };
                    let adaptive_band = options.fit.inset
                        && options.fit.density.is_none()
                        && crate::band_build::sector_rims(&loops);
                    match crate::band_build::prepare(
                        &scoped,
                        py,
                        loops,
                        faces.clone(),
                        Vec::new(),
                        fixed,
                        options.fit.trial_factor,
                        options.fit.allow_tris,
                        options.fit.density.is_some() || adaptive_band,
                        0,
                        None,
                        options.fit.axes.clone(),
                        ring_count,
                        false,
                        false,
                        adaptive_band,
                        budget
                            .remaining()
                            .map(|s| if adaptive_band { s } else { s * 0.25 }),
                    ) {
                        Ok(plan) => {
                            proposal = (
                                border,
                                plan.layout
                                    .input
                                    .1
                                    .iter()
                                    .map(|p| p.map(f64::from))
                                    .collect(),
                                plan.layout.input.2.clone(),
                            );
                            link = plan.layout.candidate.clone();
                            origins = plan.layout.origins.clone();
                            built = true;
                        }
                        Err(e) if e.is_instance_of::<pyo3::exceptions::PyTimeoutError>(py) => {
                            limited = true;
                            complete = false;
                        }
                        Err(e) if e.is_instance_of::<crate::errors::SolveError>(py) => {
                            if std::env::var_os("TOPOPATCH_TRACE_FILL_WORKFLOW").is_some() {
                                // Format before printing; see the domain trace below.
                                let message = e.to_string();
                                eprintln!("material band slot={slot}: {message}");
                            }
                            region_failure.get_or_insert_with(|| {
                                DomainRefusal {
                                    slot,
                                    faces: faces.len(),
                                    border: border.clone(),
                                }
                                .error(
                                    py,
                                    &e.value(py).to_string(),
                                    Some(&e),
                                )
                            });
                            complete = false;
                        }
                        Err(e) => return Err(e),
                    }
                }
            } else if let Some((parent, copy, copied_origins, copied_link)) = copies.get(&key) {
                family = *parent;
                proposal = copy.clone();
                link = copied_link.clone();
                origins.clone_from(copied_origins);
            } else if border.len() >= 3 {
                let mut images = Vec::new();
                let mut fixed = Vec::new();
                for &mask in &masks {
                    let mut image = border.clone();
                    for (axis, map) in maps.iter() {
                        if mask & (1 << axis) != 0 {
                            for v in &mut image {
                                *v =
                                    map.get(*v).copied().filter(|&v| v >= 0).ok_or_else(|| {
                                        Problem::SourceReflection(*v).exception(py)
                                    })? as usize;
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
                let grid;
                let fit_options = if regular_islands
                    && !require_all
                    && border.iter().all(|v| !self.ring.contains(v))
                {
                    grid = Options {
                        fit: recovery::Options {
                            mode: "GRID".into(),
                            density: None,
                            ..options.fit.clone()
                        },
                        joint_relax: false,
                    };
                    &grid
                } else {
                    options
                };
                let fit = prefitted.remove(&members[0]).unwrap_or_else(|| {
                    domain_planner.material_fit(
                        py,
                        &border,
                        &faces,
                        &fixed,
                        &selected,
                        fit_options,
                        budget,
                    )
                });
                if let Some(started) = started {
                    let elapsed = started.elapsed().as_secs_f64() * 1000.;
                    match &fit {
                        Ok((layout, ..)) => eprintln!(
                            "material slot={slot} rim={} source={} made={} elapsed_ms={elapsed:.3}",
                            border.len(),
                            faces.len(),
                            layout.input.2.len(),
                        ),
                        // Formatting a Python exception runs Python, which can hand the
                        // interpreter to a thread that then waits for stderr while this one
                        // holds it: format before printing.
                        Err(error) => {
                            let error = error.to_string();
                            eprintln!(
                                "material slot={slot} rim={} source={} elapsed_ms={elapsed:.3} {error}",
                                border.len(),
                                faces.len(),
                            );
                        }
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
                                (
                                    family,
                                    (image, points, faces),
                                    layout.origins.clone(),
                                    layout.candidate.clone(),
                                ),
                            );
                        }
                        proposal = (border, pts, layout.input.2.clone());
                        link = layout.candidate;
                        origins = layout.origins;
                        built = true;
                    }
                    Err(e) if e.is_instance_of::<crate::errors::SolveError>(py) => {
                        region_failure.get_or_insert_with(|| {
                            DomainRefusal {
                                slot,
                                faces: faces.len(),
                                border: border.clone(),
                            }
                            .error(
                                py,
                                &e.value(py).to_string(),
                                Some(&e),
                            )
                        });
                        complete = false;
                    }
                    Err(e) => return Err(e),
                }
            }
            if border_missing {
                complete = false;
            }
            pieces.push((old, proposal, slot));
            piece_links.push(link);
            piece_origins.push(origins);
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
        let layouts =
            material_assemble(py, self.ring.to_vec(), positions, pieces, choices.clone())?;
        let origins: Vec<Vec<_>> = choices
            .iter()
            .map(|choice| {
                choice
                    .iter()
                    .flat_map(|&piece| piece_origins[piece].iter().copied())
                    .collect()
            })
            .collect();
        let parents = choices
            .iter()
            .map(|choice| {
                choice
                    .iter()
                    .filter_map(|&i| piece_links[i].clone())
                    .collect()
            })
            .collect();
        Ok(Prepared {
            parents,
            layouts,
            origins,
            choices,
            levels,
            odd,
            missing_rim,
            region_failure,
            built,
            limited,
        })
    }
}

impl DiskInput {
    fn domains(&self) -> MaterialRegion<'_> {
        MaterialRegion {
            source: &self.source,
            ring: &self.ring,
            faces: &self.faces,
        }
    }
}

#[expect(
    clippy::too_many_arguments,
    reason = "operator material and geometry inputs"
)]
pub(crate) fn fit_band_materials(
    source: &RegionContext,
    py: Python<'_>,
    rings: Vec<Vec<usize>>,
    faces: Vec<usize>,
    slots: Vec<i32>,
    mode: String,
    loops: Option<usize>,
    density: f64,
    allow_tris: bool,
    adaptive_density: bool,
    masks: Vec<u8>,
    axes: Vec<usize>,
    maps: crate::source_constraints::Maps,
    budget: &Budget,
) -> PyResult<(Expanded, Vec<i32>, bool)> {
    if rings.len() < 2
        || rings
            .iter()
            .any(|r| r.len() < 3 || r.iter().any(|&v| v >= source.mesh.positions.len() / 3))
        || faces.len() != slots.len()
        || faces.is_empty()
        || faces
            .iter()
            .any(|&f| f >= source.mesh.topology.offsets.len() - 1)
        || !faces.windows(2).all(|w| w[0] < w[1])
        || !density.is_finite()
        || density <= 0.
    {
        return Err(Error::Invalid("Invalid material band input").into());
    }
    let rim: Vec<_> = rings.iter().flatten().copied().collect();
    let selected = faces.into_iter().collect();
    let region = MaterialRegion {
        source,
        ring: &rim,
        faces: &selected,
    };
    let options = Options {
        fit: recovery::Options {
            mode,
            loops,
            goal: "ORIGINAL".into(),
            guide: None,
            flat_fallback: false,
            partial: false,
            relax: false,
            spacing: 1,
            automatic: false,
            guided: false,
            axes,
            layers: 0,
            move_boundary: false,
            tangent: None,
            density: None,
            density_footprint: None,
            walk: None,
            trial_factor: density,
            relax_winner: false,
            inset: adaptive_density,
            allow_tris,
            inset_grid_fallback: false,
        },
        joint_relax: false,
    };
    let target = density * selected.len() as f64;
    let outside = crate::material_source::outside_rings(
        source,
        &rim,
        &rings.iter().map(Vec::as_slice).collect::<Vec<_>>(),
        &selected.iter().copied().collect::<Vec<_>>(),
        budget,
    )?;
    let baseline = std::sync::OnceLock::new();
    let exterior = crate::region_context::untangle::LayoutBoundary {
        source,
        rim: &rim,
        replaced: &selected,
        baseline: &baseline,
    };
    type BandWinner = (crate::material_layout::LayoutRank, Expanded, Vec<i32>);
    type BandTrial = (Prepared, PyResult<Option<BandWinner>>);
    let mut winner: Option<BandWinner> = None;
    let mut region_failure = None;
    let mut admission_failure = None;
    let mut missing_rim: Option<DomainRefusal> = None;
    let mut limited = false;
    // The nominal rows and the one- and two-row bands are prepared together. A loop count
    // uses only the nominal rows; Adaptive Density keeps them when they yield a candidate.
    // The row count shapes only domains bounded by exactly two loops: without one, the
    // other counts would rebuild the nominal layout.
    let banded = py.detach(|| region.has_two_loop_domain(&slots, budget))?;
    let counts: &[Option<usize>] = if loops.is_some() || !banded {
        &[None]
    } else {
        &[None, Some(1), Some(2)]
    };
    let prepare = |py: Python<'_>, count, stop: &Budget| -> PyResult<BandTrial> {
        let mut parts = region.prepare_materials(
            py,
            slots.clone(),
            masks.clone(),
            &maps,
            None,
            &options,
            stop,
            false,
            count,
            false,
        )?;
        let mut admit = || -> PyResult<Option<BandWinner>> {
            let mut candidates = Vec::new();
            let mut origins = Vec::new();
            let mut parents = Vec::new();
            for (((layout, choice), origin), links) in std::mem::take(&mut parts.layouts)
                .into_iter()
                .zip(&parts.choices)
                .zip(std::mem::take(&mut parts.origins))
                .zip(std::mem::take(&mut parts.parents))
            {
                if !choice.is_empty() && !candidates.contains(&layout) {
                    candidates.push(layout);
                    parents.push(links);
                    origins.push(origin);
                }
            }
            if candidates.is_empty() {
                return Ok(None);
            }
            let mut labels: Vec<_> = candidates.iter().map(|g| g.2.clone()).collect();
            let (index, (points, faces), stopped, rank, link) =
                crate::material_layout::admitted_layout(
                    py,
                    rim.len(),
                    candidates,
                    parents,
                    outside.clone(),
                    stop.remaining(),
                    masks.clone(),
                    crate::reflection::MIRROR_DISTANCE,
                    Some(target),
                    None,
                    (0..labels.len()).collect(),
                    exterior,
                    None,
                    None,
                )?;
            parts.limited |= stopped;
            let mut layout = Expanded::mapped(
                rim.len(),
                points.into_iter().map(|p| p.map(|x| x as f32)).collect(),
                faces,
            );
            layout.candidate = Some(link);
            layout.origins = std::mem::take(&mut origins[index]);
            Ok(Some((rank, layout, std::mem::take(&mut labels[index]))))
        };
        let admitted = admit();
        Ok((parts, admitted))
    };
    let jobs: Vec<crate::budget::Job<'_, PyResult<BandTrial>>> = counts
        .iter()
        .map(|&count| {
            let prepare = &prepare;
            Box::new(move |stop: &Budget| Python::attach(|py| prepare(py, count, stop)))
                as crate::budget::Job<'_, _>
        })
        .collect();
    let settles = |result: &PyResult<BandTrial>| {
        (adaptive_density && matches!(result, Ok((_, Ok(Some(_)))))).then_some(0.)
    };
    for result in crate::budget::in_order(py, budget, jobs, settles) {
        let (parts, admitted) = match result {
            Ok(value) => value,
            Err(error) if error.is_instance_of::<pyo3::exceptions::PyTimeoutError>(py) => {
                limited = true;
                continue;
            }
            Err(error) => return Err(error),
        };
        region_failure = region_failure.or(parts.region_failure);
        missing_rim = missing_rim.or(parts.missing_rim);
        limited |= parts.limited;
        match admitted {
            Ok(Some(candidate)) if winner.as_ref().is_none_or(|old| candidate.0 < old.0) => {
                winner = Some(candidate);
            }
            Ok(_) => (),
            Err(error) if error.is_instance_of::<pyo3::exceptions::PyTimeoutError>(py) => {
                limited = true;
            }
            Err(error)
                if error.is_instance_of::<crate::errors::SolveError>(py)
                    || error.is_instance_of::<crate::errors::ReflectionError>(py) =>
            {
                admission_failure.get_or_insert(error);
            }
            Err(error) => return Err(error),
        }
        if adaptive_density && winner.is_some() {
            break;
        }
    }
    if let Some((_, layout, labels)) = winner {
        return Ok((layout, labels, limited));
    }
    if let Some(error) = admission_failure
        && !limited
    {
        return Err(error);
    }
    if let Some(domain) = missing_rim {
        return Err(domain.error(
            py,
            "Topopatch could not trace closed borders for this region.",
            None,
        ));
    }
    if limited {
        let error = PyErr::from(Error::Timeout);
        if let Some(refusal) = region_failure {
            let mut detail = refusal.value(py).str()?.to_string();
            if let Some(evidence) = crate::errors::diagnostic(py, &refusal) {
                detail.push('\n');
                detail.push_str(&evidence);
            }
            crate::errors::failure(py, &error)?.diagnostic = Some(detail);
        }
        return Err(error);
    }
    if let Some(refusal) = region_failure {
        return Err(refusal);
    }
    Err(crate::errors::SolveError::new_err(
        "None of the tested layouts joined the material regions into a fill that kept their shared borders.",
    ))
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
        if let (Ok(current), Some((factor, 0))) = (&result, options.fit.density)
            && factor >= 2.
            && !budget.project_rows
            && let Some(candidate) = self.densify_material_rows(
                py,
                &slots,
                &masks,
                maps,
                &selected,
                options,
                budget,
                allow_tris,
                factor * self.faces.len() as f64,
                current,
            )?
        {
            return Ok(candidate);
        }
        if let Some((_, 0)) = options.fit.density
            && options.fit.trial_factor > 1.
        {
            let mut chosen = result?;
            let stop = budget.fraction(0.5);
            let chosen_ref = &chosen;
            match py.detach(|| {
                self.refine_open_material_rows(
                    chosen_ref,
                    &slots,
                    &masks,
                    options.fit.trial_factor,
                    &stop,
                )
            }) {
                Ok(Some((layout, labels))) => (chosen.0, chosen.1) = (layout, labels),
                Ok(None) => (),
                Err(Error::Timeout) => chosen.2 = true,
                Err(error) => return Err(error.into()),
            }
            return Ok(chosen);
        }
        if options.fit.mode != "ADAPTIVE"
            || options.fit.density.is_some()
            || options.fit.automatic
            || !result
                .as_ref()
                .is_err_and(|e| e.is_instance_of::<crate::errors::SolveError>(py))
        {
            return result;
        }
        // A domain fit can pass on its own and fail once joined. Denser rows
        // can follow a fold that the individual coarse fills cut across.
        let requested = options.fit.spacing;
        let mut tried = BTreeSet::from([requested]);
        let alternatives = [requested.saturating_add(1), requested.div_ceil(2), 3, 2, 1];
        let jobs: Vec<crate::budget::Job<'_, PyResult<Option<Chosen>>>> =
            alternatives
                .into_iter()
                .filter(|spacing| tried.insert(*spacing))
                .map(|spacing| {
                    let slots = &slots;
                    let masks = &masks;
                    let selected = &selected;
                    Box::new(move |stop: &Budget| {
                        let next = Options {
                            fit: recovery::Options {
                                spacing,
                                ..options.fit.clone()
                            },
                            joint_relax: options.joint_relax,
                        };
                        Python::attach(|py| {
                            match self.contest_at(
                        py, slots, masks, maps, selected, &next, stop, allow_tris,
                    ) {
                        Ok(layout) => Ok(Some(layout)),
                        Err(e) if e.is_instance_of::<crate::errors::SolveError>(py)
                            || e.is_instance_of::<pyo3::exceptions::PyTimeoutError>(py) => Ok(None),
                        Err(e) => Err(e),
                    }
                        })
                    }) as crate::budget::Job<'_, PyResult<Option<Chosen>>>
                })
                .collect();
        for attempt in crate::budget::together(py, budget, jobs, |result| {
            result.as_ref().is_ok_and(Option::is_some)
        }) {
            if let Some(layout) = attempt? {
                return Ok(layout);
            }
        }
        result
    }

    fn refine_open_material_rows(
        &self,
        chosen: &Chosen,
        slots: &[i32],
        masks: &[u8],
        factor: f64,
        stop: &Budget,
    ) -> Result<Option<(Expanded, Vec<i32>)>, Error> {
        let (rim, points, faces) = chosen.0.input.as_ref();
        let base = (
            points.iter().map(|p| p.map(f64::from)).collect(),
            faces.clone(),
            chosen.1.clone(),
        );
        let mut source_edges = BTreeMap::new();
        let mut source_interfaces = 0;
        let mut area = 0.;
        for (&f, &label) in self.faces.iter().zip(slots) {
            stop.check()?;
            let row = self.source.corners(f);
            area += f64::from(crate::mesh_input::newell_area(
                row.iter().map(|&v| self.source.point(v as usize)),
            ));
            for (&a, &b) in row.iter().zip(row.iter().cycle().skip(1)) {
                if let Some(previous) = source_edges.insert((a.min(b), a.max(b)), label) {
                    source_interfaces += usize::from(previous != label);
                }
            }
        }
        if crate::material_contours::interface_count(&base, stop)? > source_interfaces {
            return Ok(None);
        }
        let width = (area / (factor * self.faces.len() as f64)).sqrt();
        let baseline = std::sync::OnceLock::new();
        let exterior = crate::region_context::untangle::LayoutBoundary {
            source: &self.source,
            rim: &self.ring,
            replaced: &self.faces,
            baseline: &baseline,
        };
        let admit = |(points, cells, labels): &Layout, stop: &Budget| {
            let coords: Vec<_> = points.iter().map(|p| p.map(|x| x as f32)).collect();
            let (_, Some(cells)) =
                crate::validation::checked_faces_owned(&coords, cells.clone(), None, stop)?
            else {
                return Ok(None);
            };
            if !crate::band_intersection::valid(&coords, &cells, stop)?
                || !exterior.clear(&coords, &cells, stop)?
            {
                return Ok(None);
            }
            Ok(Some((
                Expanded::mapped(*rim, coords, cells),
                labels.clone(),
            )))
        };
        crate::material_contours::refine_open_interfaces(&base, *rim, width, masks, admit, stop)
    }

    #[allow(clippy::too_many_arguments)]
    fn densify_material_rows(
        &self,
        py: Python<'_>,
        slots: &[i32],
        masks: &[u8],
        maps: &crate::source_constraints::Maps,
        selected: &Option<HashSet<usize>>,
        options: &Options,
        budget: &Budget,
        allow_tris: bool,
        target: f64,
        current: &Chosen,
    ) -> PyResult<Option<Chosen>> {
        let rim = current.0.input.0;
        let context = match py.detach(|| {
            crate::material_source::outside(
                &self.source,
                &self.ring,
                &self.faces.iter().copied().collect::<Vec<_>>(),
                budget,
            )
        }) {
            Ok(outside) => crate::flow::OutsideContext::new(outside),
            Err(Error::Timeout) => return Ok(None),
            Err(error) => return Err(error.into()),
        };
        // Closed-row refinement runs with Relax Interior. Compare its expected
        // placement, leaving publication to smooth the winning geometry once.
        let guide = match py.detach(|| crate::physical_relax::guide(&self.source_surface(), budget))
        {
            Ok(guide) => guide,
            Err(Error::Timeout) => return Ok(None),
            Err(error) => return Err(error.into()),
        };
        let surface = surface_rows::RowSource::shared(self, budget)?;
        let rank = |layout: &Expanded,
                    labels: &[i32],
                    stop: &Budget|
         -> Result<
            (
                (crate::fill_score::Rank, usize),
                crate::candidate_audit::Link,
            ),
            Error,
        > {
            let fixed = recovery::seam_vertices(&layout.input.2, labels);
            let relaxed = crate::physical_relax::run_guided(
                layout,
                masks,
                crate::reflection::MIRROR_DISTANCE,
                &fixed,
                stop,
                Some(&guide),
            )?;
            let measured = relaxed.as_ref().unwrap_or(layout);
            let flow = crate::flow::rank_input(&measured.input, &context, &|| stop.check())?.0;
            let rating = surface.rank(
                &measured.input.1,
                &measured.input.2,
                self.faces.len(),
                Some(target),
                flow.cost(Default::default()),
                stop,
            )?;
            let score = crate::candidate_audit::Score::ranked(rating)
                .flow(&flow)
                .tie(flow.poles as f64);
            let link = stop.journal.record(
                "material densification",
                measured.input.clone(),
                labels,
                score,
                layout.candidate.clone(),
            );
            Ok(((rating, flow.poles), link))
        };
        let (initial, _) = match py.detach(|| rank(&current.0, &current.1, budget)) {
            Ok(initial) => initial,
            Err(Error::Timeout) => return Ok(None),
            Err(error) => return Err(error.into()),
        };
        // Already coherent dense fills do not need another planning pass.
        if initial.0.excess == 0. && initial.0.density == 0. && initial.1 <= 8 {
            return Ok(None);
        }
        let baseline = std::sync::OnceLock::new();
        let exterior = crate::region_context::untangle::LayoutBoundary {
            source: &self.source,
            rim: &self.ring,
            replaced: &self.faces,
            baseline: &baseline,
        };
        type RankedLayout = ((crate::fill_score::Rank, usize), Chosen);
        let mut jobs: Vec<crate::budget::Job<'_, PyResult<Option<RankedLayout>>>> = Vec::new();
        let trace = std::env::var_os("TOPOPATCH_TRACE_FILL_WORKFLOW").is_some();
        // Include a seed that needs only one new row per five existing rows.
        // Nearby shares can round to the same search on small requests.
        let mut tried = Vec::new();
        for fraction in [0.74, 0.68, 0.82, 5. / 6.] {
            let factor = (target * fraction / self.faces.len() as f64 * 10.).round() / 10.;
            if tried.contains(&factor) {
                continue;
            }
            tried.push(factor);
            let rank = &rank;
            jobs.push(Box::new(move |stop| {
                Python::attach(|py| {
                    let try_rows = || -> PyResult<_> {
                        let plan = Options {
                            fit: recovery::Options {
                                density: Some((factor, 0)),
                                trial_factor: factor,
                                density_footprint: None,
                                ..options.fit.clone()
                            },
                            joint_relax: options.joint_relax,
                        };
                        let (seed, slots, limited, provenance) = self.contest_at(
                            py, slots, masks, maps, selected, &plan, stop, allow_tris,
                        )?;
                        if trace {
                            eprintln!("material row refinement target={target:.1} seed={factor:.2} faces={}",seed.input.2.len());
                        }
                        // The densification is pure geometry: release Python for the
                        // other fractions and the searches beside this one.
                        py.detach(|| -> Result<_, Error> {
                        let input = (
                            seed.input.1.iter().map(|p| p.map(f64::from)).collect(),
                            seed.input.2.clone(),
                            slots,
                        );
                        let seam = crate::work_queue::Seam::new(
                            options.fit.axes.clone(), crate::reflection::MIRROR_DISTANCE,
                        )?;
                        let admit = |(positions, cells, _): &Layout, stop: &Budget| {
                            let coords = positions.iter().map(|p| p.map(|x| x as f32)).collect::<Vec<_>>();
                            let (_, checked) =
                                crate::validation::checked_faces_owned(&coords, cells.clone(), None, stop)?;
                            let Some(checked) = checked else {
                                if trace { eprintln!("material row refinement refused face geometry at {}", cells.len()); }
                                return Ok(false);
                            };
                            if !seam.admits(&coords, &checked) {
                                if trace { eprintln!("material row refinement refused seam at {}", cells.len()); }
                                return Ok(false);
                            }
                            if !crate::band_intersection::valid(&coords, &checked, stop)? {
                                if trace { eprintln!("material row refinement refused contacts at {}", cells.len()); }
                                return Ok(false);
                            }
                            if !exterior.clear(&coords, &checked, stop)? {
                                if trace { eprintln!("material row refinement refused exterior at {}", cells.len()); }
                                return Ok(false);
                            }
                            Ok(crate::reflection::generated_maps(
                                rim, positions, &checked, masks, crate::reflection::MIRROR_DISTANCE,
                                stop.remaining(),
                            )?.is_some())
                        };
                        let Some((positions, cells, labels)) =
                            crate::material_contours::densify_closed_rows(
                                &input, rim, target, masks, admit, stop,
                            )?
                        else {
                            return Ok(None);
                        };
                        let coords = positions
                            .iter()
                            .map(|p| p.map(|x| x as f32))
                            .collect::<Vec<_>>();
                        let (_, Some(cells)) =
                            crate::validation::checked_faces_owned(&coords, cells, None, stop)?
                        else {
                            return Ok(None);
                        };
                        let mut fill = Expanded::mapped(rim, coords, cells).with_origins_from(&seed);
                        let (rating,link) = rank(&fill, &labels, stop)?;
                        fill.candidate=Some(link);
                        if trace {
                            eprintln!("material row refinement faces={} rank={rating:?} baseline={initial:?}",fill.input.2.len());
                        }
                        Ok((rating < initial)
                            .then_some((rating, (fill, labels, limited, provenance))))
                        })
                        .map_err(PyErr::from)
                    };
                    match try_rows() {
                        Err(error)
                            if error.is_instance_of::<crate::errors::SolveError>(py)
                                || error.is_instance_of::<pyo3::exceptions::PyTimeoutError>(py) =>
                        {
                            Ok(None)
                        }
                        result => result,
                    }
                })
            }));
        }
        let mut best = None;
        for candidate in
            crate::budget::together(py, budget, jobs, |r| r.as_ref().is_ok_and(Option::is_some))
        {
            if let Some(candidate) = candidate?
                && best
                    .as_ref()
                    .is_none_or(|(rating, _)| candidate.0 < *rating)
            {
                best = Some(candidate);
            }
        }
        Ok(best.map(|(_, result)| result))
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
        let prepare = |py: Python<'_>, stop: &Budget, source_only| {
            self.domains().prepare_materials(
                py,
                slots.to_vec(),
                masks.to_vec(),
                maps,
                selected.clone(),
                options,
                stop,
                false,
                None,
                source_only,
            )
        };
        let source = density
            .is_some()
            .then(|| prepare(py, budget, true))
            .transpose()?;
        let independent_parity = source.as_ref().is_some_and(|source| source.odd.is_some());
        let mut prepared = if let Some(source) = source.filter(|_| independent_parity) {
            source
        } else {
            prepare(py, budget, false)?
        };
        let mut limited = prepared.limited;
        let mut layouts = prepared.take_inputs(true);
        let odd_border = prepared.odd.as_ref();
        let built = prepared.built;
        let original = layouts[0].layout.clone();
        let goal = options.fit.trial_factor * self.faces.len() as f64;
        let width = std::sync::OnceLock::new();
        let target_width =
            || *width.get_or_init(|| crate::material_contours::target_width(&original, goal));
        let outside = py.detach(|| {
            crate::material_source::outside(
                &self.source,
                &self.ring,
                &self.faces.iter().copied().collect::<Vec<_>>(),
                budget,
            )
        })?;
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
        let missing_rim_refusal = |py: Python<'_>, domain: &DomainRefusal| {
            domain.error(
                py,
                "The fill could not trace a single closed border for this region.",
                None,
            )
        };
        let odd_refusal = |py: Python<'_>, domain: &DomainRefusal| {
            domain.error(py,&format!("This region has {} border edges. A separate all-quad fill with fixed borders needs an even count. Enable Allow Tris to try layouts with triangles.",domain.border.len()),None)
        };
        let rank = |py: Python<'_>,
                    layouts: &[JoinedInput],
                    fitted: &[usize]|
         -> PyResult<(Expanded, Vec<i32>, bool, usize)> {
            if layouts.len() == 1 && fitted.is_empty() && layouts[0].layout == original && !built {
                if !allow_tris && let Some(domain) = odd_border {
                    return Err(odd_refusal(py, domain));
                }
                if let Some(domain) = &prepared.missing_rim {
                    return Err(missing_rim_refusal(py, domain));
                }
                if prepared.limited {
                    return Err(Error::Timeout.into());
                }
                if let Some(reason) = &prepared.region_failure {
                    return Err(reason.clone_ref(py));
                }
                return Err(crate::errors::SolveError::new_err(
                    "No 3D layout fit the material regions while preserving their boundaries.",
                ));
            }
            let mut valid = Vec::new();
            let mut sources = Vec::new();
            let mut fitting = Vec::new();
            for (i, input) in layouts.iter().enumerate() {
                let layout = &input.layout;
                if i == 0 && !fitted.contains(&0) {
                    continue;
                }
                if crate::work_queue::preserves_seam(
                    &layout
                        .0
                        .iter()
                        .map(|p| p.map(|x| x as f32))
                        .collect::<Vec<_>>(),
                    &layout.1,
                    &options.fit.axes,
                    crate::reflection::MIRROR_DISTANCE,
                ) && layout
                    .1
                    .iter()
                    .all(|f| f.len() == 4 || allow_tris && f.len() == 3)
                    && options
                        .fit
                        .walk
                        .map(|w| (w.origin, w.scan))
                        .or(density)
                        .is_none_or(|(factor, scan)| {
                            // Odd-domain joins are seeds. Their row count changes
                            // before the walk checks the completed candidate.
                            independent_parity
                                || scan == 0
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
                if !allow_tris && let Some(domain) = odd_border {
                    return Err(odd_refusal(py, domain));
                }
                if prepared.limited {
                    return Err(Error::Timeout.into());
                }
                if let Some(reason) = &prepared.region_failure {
                    return Err(reason.clone_ref(py));
                }
                if density.is_none_or(|(_, scan)| scan == 0)
                    && let Some(domain) = &prepared.missing_rim
                {
                    return Err(missing_rim_refusal(py, domain));
                }
                return Err(Error::Solve(
                    if density.is_some_and(|(_, scan)| scan != 0) {
                        "No tested material-preserving fill had the permitted face types and a face count in the requested density direction."
                    } else {
                        "No fill preserved the material curves with the permitted face types."
                    },
                    0,
                )
                .into());
            }
            let ranked = crate::material_layout::admitted_layout(
                py,
                rim,
                valid,
                sources
                    .iter()
                    .map(|&i| layouts[i].parents.clone())
                    .collect(),
                outside.clone(),
                budget.remaining(),
                masks.to_vec(),
                crate::reflection::MIRROR_DISTANCE,
                target,
                guide.clone(),
                fitting,
                exterior,
                options.fit.walk.map(|w| w.bounds),
                density.map(|_| target_width()),
            );
            let (i, (points, faces), stopped, _, link) = match ranked {
                Err(error) if error.is_instance_of::<crate::errors::ReflectionError>(py) => {
                    let source_matches = py.detach(|| {
                        crate::reflection::maps(
                            &original.0,
                            &original.1,
                            masks,
                            crate::reflection::MIRROR_DISTANCE,
                            budget.remaining(),
                        )
                    })?;
                    if source_matches.is_none() {
                        return Err(error);
                    }
                    return Err(Error::Solve(
                        "No fill found so far both preserves the material boundaries and matches the mirror. Enable Ignore Symmetry to fill the selected side independently.",
                        0,
                    )
                    .into());
                }
                Err(error)
                    if prepared.limited
                        && error.is_instance_of::<crate::errors::SolveError>(py) =>
                {
                    return Err(Error::Timeout.into());
                }
                result => result?,
            };
            let winner = sources[i];
            let mut joined = Expanded::mapped(
                rim,
                points.into_iter().map(|p| p.map(|x| x as f32)).collect(),
                faces,
            );
            joined.candidate = Some(link);
            joined.origins.clone_from(&layouts[winner].origins);
            Ok((joined, layouts[winner].layout.2.clone(), stopped, winner))
        };
        if require_all && built && crate::budget::current_refinement().1 {
            match rank(py, &layouts, &[]) {
                Ok((layout, labels, stopped, chosen)) => {
                    let used = layouts[chosen].levels.clone();
                    return Ok((layout, labels, limited || stopped, used));
                }
                Err(error)
                    if error.is_instance_of::<crate::errors::SolveError>(py)
                        || error.is_instance_of::<crate::errors::ReflectionError>(py) => {}
                Err(error) => return Err(error),
            }
        }
        let mut fitted = Vec::new();
        // Crossing rows, admitted strips and the whole-disk challenger are independent
        // candidates: they run together, each with the whole deadline, and are offered
        // in this order. Once one has produced a candidate, the others get the refinement
        // window, so ranking keeps its time.
        let reference_options =
            (prepared.missing_rim.is_some() && density.is_some() && options.fit.trial_factor != 1.)
                .then(|| Options {
                    fit: recovery::Options {
                        trial_factor: 1.,
                        density: Some((1., 0)),
                        density_footprint: None,
                        ..options.fit.clone()
                    },
                    joint_relax: options.joint_relax,
                });
        let mut jobs: Vec<crate::budget::Job<'_, Produced>> = Vec::new();
        // A good standalone domain can be too dense in the assembled patch.
        // Offer a second complete join, keeping the unconstrained one in the contest.
        let closer = target
            .filter(|&goal| {
                options.fit.walk.is_none()
                    && mode == "ADAPTIVE"
                    && !independent_parity
                    && layouts
                        .iter()
                        .skip(1)
                        .any(|g| g.layout.1.len() as f64 > goal * crate::fill_score::DENSITY_BAND)
            })
            .map(|goal| {
                let ratio = goal / self.faces.len() as f64;
                [
                    ratio / crate::fill_score::DENSITY_BAND,
                    ratio * crate::fill_score::DENSITY_BAND,
                ]
            });
        if independent_parity && allow_tris || closer.is_some() {
            let prepare = &prepare;
            jobs.push(Box::new(move |stop| {
                let mut trial = stop.clone();
                trial.row_interval = closer;
                Python::attach(|py| match prepare(py, &trial, false) {
                    Ok(parts) => {
                        let limited = parts.limited;
                        Ok((parts.generated(), limited))
                    }
                    Err(e) if e.is_instance_of::<pyo3::exceptions::PyTimeoutError>(py) => {
                        Ok((Vec::new(), true))
                    }
                    Err(e) if e.is_instance_of::<crate::errors::SolveError>(py) => {
                        Ok((Vec::new(), false))
                    }
                    Err(e) => Err(e),
                })
            }));
        }
        if odd_border.is_some() {
            for fixed_grid in [false, true]
                .into_iter()
                .filter(|&grid| !grid || density.is_some())
            {
                let original = &original;
                jobs.push(Box::new(move |stop| {
                    Python::attach(|py| {
                        match self
                            .even_material_domains(py, original, masks, options, fixed_grid, stop)
                        {
                            Ok(layouts) => Ok((layouts, false)),
                            Err(error) if error.is_instance_of::<crate::errors::SolveError>(py) => {
                                Ok((Vec::new(), false))
                            }
                            Err(error)
                                if error.is_instance_of::<pyo3::exceptions::PyTimeoutError>(py) =>
                            {
                                Ok((Vec::new(), true))
                            }
                            Err(error) => Err(error),
                        }
                    })
                }));
            }
        }
        for fraction in [1., 1.2, 0.85]
            .into_iter()
            .filter(|_| options.fit.goal == "ORIGINAL" && mode != "CONCENTRIC")
        {
            let original = &original;
            jobs.push(Box::new(move |stop| {
                Python::attach(|py| {
                    match self.resampled_domains(py, original, options, fraction, stop) {
                        Ok(layouts) => Ok((layouts, false)),
                        Err(e) if e.is_instance_of::<crate::errors::SolveError>(py) => {
                            Ok((Vec::new(), false))
                        }
                        Err(e) if e.is_instance_of::<pyo3::exceptions::PyTimeoutError>(py) => {
                            Ok((Vec::new(), true))
                        }
                        Err(e) => Err(e),
                    }
                })
            }));
        }
        if publish_fill && rim >= 4 && rim.is_multiple_of(2) {
            let original = &original;
            let points = original.0[..rim]
                .iter()
                .map(|p| p.map(|x| x as f32))
                .collect::<Vec<_>>();
            let (corner, width, bends) = surface_rows::inset::corners(&points);
            let reach = points
                .iter()
                .map(|p| crate::vector::mathutils_length(crate::vector::sub(*p, self.center)))
                .fold(0., f64::max);
            if width.saturating_mul(rim / 2 - width) <= 65536
                && bends[corner] > 1.9
                && bends[(corner + width) % (rim / 2)] > 1.9
                && original.0.iter().all(|p| {
                    f64::from(crate::vector::dot(
                        crate::vector::sub(p.map(|x| x as f32), self.center),
                        self.normal,
                    ))
                    .abs()
                        <= reach * 4e-6
                })
            {
                jobs.push(Box::new(move |stop| {
                    Python::attach(|py| {
                        let trial = (|| -> Produced {
                            let row = (0..rim).map(|i| (corner + i) % rim).collect::<Vec<_>>();
                            let mut points = points;
                            let mut cells = Vec::new();
                            py.detach(|| {
                                surface_rows::cap(
                                    &row,
                                    width,
                                    &mut points,
                                    &mut cells,
                                    None,
                                    |_, _| stop.check(),
                                )
                            })?;
                            let points = points.into_iter().map(|p| p.map(f64::from)).collect();
                            let layouts = crate::material_crossings::material_crossings(
                                py,
                                rim,
                                original.clone(),
                                (points, cells.clone()),
                                stop.remaining(),
                            )?
                            .map(|(pts, labels)| {
                                JoinedInput::generated((pts, cells, labels), "material cap")
                            })
                            .into_iter()
                            .collect();
                            Ok((layouts, false))
                        })();
                        match trial {
                            Err(e) if e.is_instance_of::<crate::errors::SolveError>(py) => {
                                Ok((Vec::new(), false))
                            }
                            Err(e) if e.is_instance_of::<pyo3::exceptions::PyTimeoutError>(py) => {
                                Ok((Vec::new(), true))
                            }
                            outcome => outcome,
                        }
                    })
                }));
            }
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
                        masks.to_vec(),
                        target,
                        stop.remaining(),
                        Some(exterior),
                    ) {
                        Ok((mut strips, stopped)) => {
                            strips.sort_by(|a, b| {
                                a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal)
                            });
                            Ok((
                                strips
                                    .into_iter()
                                    .map(|g| JoinedInput::generated(g, "material strips"))
                                    .collect(),
                                stopped,
                            ))
                        }
                        Err(e) if e.is_instance_of::<pyo3::exceptions::PyTimeoutError>(py) => {
                            Ok((Vec::new(), true))
                        }
                        Err(e) if e.is_instance_of::<crate::errors::SolveError>(py) => {
                            Ok((Vec::new(), false))
                        }
                        Err(e) => Err(e),
                    }
                })
            }));
        }
        for options in std::iter::once(options)
            .chain(reference_options.as_ref())
            .filter(|_| !require_all)
        {
            let (original, masks, selected) = (&original, &masks, &selected);
            jobs.push(Box::new(move |stop| {
                Python::attach(|py| {
                    let challenger = (|| {
                        let faces: Vec<_> = self.faces.iter().copied().collect();
                        let (g, level, cut) = self
                            .domains()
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
                            .map(|(p, slots)| {
                                (
                                    JoinedInput {
                                        layout: (p, g.input.2.clone(), slots),
                                        parents: g.candidate.into_iter().collect(),
                                        origins: g.origins,
                                        levels: level.into_iter().collect(),
                                    },
                                    cut,
                                )
                            }),
                        )
                    })();
                    match challenger {
                        Ok(Some((layout, cut))) => Ok((vec![layout], cut)),
                        Err(e) if e.is_instance_of::<pyo3::exceptions::PyTimeoutError>(py) => {
                            Ok((Vec::new(), true))
                        }
                        Err(e) if !e.is_instance_of::<crate::errors::SolveError>(py) => Err(e),
                        _ => Ok((Vec::new(), false)),
                    }
                })
            }));
        }
        // Only a joined, checked candidate may shorten the other jobs. Retain it
        // if the combined comparison expires. Final publication still checks fit.
        let accepted = std::sync::OnceLock::new();
        let (responsive, first) = crate::budget::current_refinement();
        // The assembled seed still needs density adjustment, projection and
        // possibly smoothing. Only the finished geometry can establish fit.
        let usable = |produced: &Produced| {
            let Ok((candidates, _)) = produced else {
                return false;
            };
            if candidates.is_empty() {
                return false;
            }
            if accepted.get().is_some() {
                return true;
            }
            let indices = (0..candidates.len()).collect::<Vec<_>>();
            let Ok((layout, labels, _, winner)) =
                Python::attach(|py| rank(py, candidates, &indices))
            else {
                return false;
            };
            let _ = accepted.set((layout, labels, candidates[winner].levels.clone()));
            true
        };
        let produced = if independent_parity && (responsive.is_some() || first) {
            crate::budget::together_in_window(py, budget, jobs, usable, |stop| {
                // This is a seed, not a finished fill. Reserve the rest of the
                // window for densifying, checking intersections and scoring.
                let window = crate::budget::refinement_window(0.) * 0.25;
                Some(
                    stop.remaining()
                        .map_or(window, |remaining| window.min(remaining * 0.1)),
                )
            })
        } else {
            crate::budget::together(py, budget, jobs, usable)
        };
        for result in produced {
            let (candidates, stopped) = result?;
            limited |= stopped;
            for input in candidates {
                offer(&mut layouts, &mut fitted, input);
            }
        }
        if density.is_some() {
            let stop = budget.fraction(0.25);
            let width = target_width();
            let (alternatives, stopped) = py.detach(|| -> Result<_, Error> {
                let mut alternatives = Vec::new();
                for (i, input) in layouts.iter().enumerate() {
                    let layout = &input.layout;
                    if i == 0 && !fitted.contains(&0) {
                        continue;
                    }
                    // A parity seed has to be joined before it can be refined
                    // by area. Extra seam rows here spend that budget at the
                    // interfaces and can crowd out the larger domains.
                    if independent_parity && goal >= layout.1.len() as f64 {
                        continue;
                    }
                    let result = if goal < layout.1.len() as f64 {
                        crate::material_contours::coarsen_interfaces(layout, rim, goal, &stop)
                    } else {
                        crate::material_contours::refine_interfaces(layout, goal, width, &stop)
                    };
                    match result {
                        Ok(Some(g)) => alternatives.push((i, g)),
                        Ok(None) => (),
                        Err(Error::Timeout) => return Ok((alternatives, true)),
                        Err(e) => return Err(e),
                    }
                }
                Ok((alternatives, false))
            })?;
            limited |= stopped;
            for (index, g) in alternatives {
                let input = layouts[index].refined(g);
                offer(&mut layouts, &mut fitted, input);
            }
        }
        let (mut g, mut slots, stopped, chosen) = match rank(py, &layouts, &fitted) {
            Err(error)
                if error.is_instance_of::<pyo3::exceptions::PyTimeoutError>(py)
                    && let Some((layout, labels, level)) = accepted.into_inner() =>
            {
                return Ok((layout, labels, true, level));
            }
            result => result?,
        };
        let used_levels = std::mem::take(&mut layouts[chosen].levels);
        if std::env::var_os("TOPOPATCH_TRACE_FILL_WORKFLOW").is_some() {
            let mut valences = vec![0usize; g.input.1.len()];
            for f in &g.input.2 {
                for &v in f {
                    valences[v] += 1;
                }
            }
            eprintln!(
                "material joined winner {} faces={} interior irregular={} remaining={:?}",
                chosen,
                g.input.2.len(),
                valences[rim..].iter().filter(|&&v| v > 0 && v != 4).count(),
                budget.remaining(),
            );
        }
        let verify = |(points, faces, labels): &Layout, stop: &Budget| {
            let coords: Vec<_> = points.iter().map(|p| p.map(|x| x as f32)).collect();
            let (_, Some(faces)) =
                crate::validation::checked_faces_owned(&coords, faces.clone(), None, stop)?
            else {
                return Ok(None);
            };
            if crate::reflection::generated_maps(
                rim,
                points,
                &faces,
                masks,
                crate::reflection::MIRROR_DISTANCE,
                stop.remaining(),
            )?
            .is_some()
                && crate::band_intersection::valid(&coords, &faces, stop)?
                && exterior.clear(&coords, &faces, stop)?
            {
                return Ok(Some((Expanded::mapped(rim, coords, faces), labels.clone())));
            }
            Ok(None)
        };
        if let Some((_, 0)) = density {
            let stop = budget.fraction(0.5);
            let refine = || -> Result<Option<(Expanded, Vec<i32>)>, Error> {
                let width = target_width();
                let base = (
                    g.input.1.iter().map(|p| p.map(f64::from)).collect(),
                    g.input.2.clone(),
                    slots.clone(),
                );
                if let Some(candidate) =
                    crate::material_contours::split_crossing_rows(&base, width, &stop)?
                    && let Some(result) = verify(&candidate, &stop)?
                {
                    return Ok(Some(result));
                }
                Ok(None)
            };
            match py.detach(refine) {
                Ok(Some((layout, labels))) => {
                    g = layout.with_origins_from(&g);
                    slots = labels;
                }
                Ok(None) => (),
                Err(Error::Timeout) => limited = true,
                Err(e) => return Err(e.into()),
            }
        }
        if odd_border.is_some()
            && let Some(target) = target
            && target + 0.5 < g.input.2.len() as f64
        {
            let refinement = budget.fraction(0.65);
            let reduce = || -> Result<_, Error> {
                let Some((layout, labels)) = surface_rows::coarsen_generated_material(
                    self,
                    &g,
                    &slots,
                    target,
                    masks,
                    &options.fit.axes,
                    &refinement,
                )?
                else {
                    return Ok(None);
                };
                if exterior.clear(&layout.input.1, &layout.input.2, &refinement)? {
                    return Ok(Some((layout, labels)));
                }
                Ok(None)
            };
            match py.detach(reduce) {
                Ok(Some((layout, labels))) => {
                    g = layout.with_origins_from(&g);
                    slots = labels;
                }
                Ok(None) | Err(Error::Solve(..) | Error::Timeout) => (),
                Err(error) => return Err(error.into()),
            }
        }
        if odd_border.is_some()
            && let Some(target) = target
            && target > g.input.2.len() as f64
        {
            let seam = crate::work_queue::Seam::new(
                options.fit.axes.clone(),
                crate::reflection::MIRROR_DISTANCE,
            )?;
            let (g_ref, slots_ref) = (&g, &slots);
            // Densifying is pure geometry: release Python while it runs.
            let densified = py.detach(|| -> Result<Option<Layout>, Error> {
                let g = g_ref;
                let mut input = (
                    g.input.1.iter().map(|p| p.map(f64::from)).collect(),
                    g.input.2.clone(),
                    slots_ref.clone(),
                );
                let conflicts = |(positions, cells, _): &Layout,
                                 stop: &Budget|
                 -> Result<BTreeSet<usize>, Error> {
                    let coords: Vec<_> = positions.iter().map(|p| p.map(|x| x as f32)).collect();
                    if !seam.admits(&coords, cells) {
                        return Ok((0..cells.len()).collect());
                    }
                    let mut blocked: BTreeSet<_> = cells
                        .iter()
                        .enumerate()
                        .filter(|(_, f)| !crate::face_checks::valid_indexed(&coords, f))
                        .map(|(i, _)| i)
                        .collect();
                    if blocked.is_empty() {
                        crate::band_intersection::visit(
                            &coords,
                            cells,
                            stop,
                            |_, _| true,
                            |a, b| {
                                blocked.extend([a, b]);
                                true
                            },
                        )?;
                        blocked.extend(exterior.crossings(&coords, cells, stop)?);
                    }
                    Ok(blocked)
                };
                let admit = |input: &Layout, stop: &Budget| Ok(conflicts(input, stop)?.is_empty());
                let refinement = budget.fraction(0.65);
                let before = input.1.len();
                match crate::material_contours::densify_closed_rows(
                    &input,
                    rim,
                    target,
                    masks,
                    admit,
                    &refinement,
                ) {
                    Ok(Some(candidate)) => input = candidate,
                    Ok(None) => (),
                    Err(Error::Timeout) => (),
                    Err(error) => return Err(error),
                }
                if masks.is_empty() && input.1.len() < target.round() as usize {
                    match crate::material_contours::densify_quad_pairs(
                        input.clone(),
                        target,
                        conflicts,
                        &refinement,
                    ) {
                        Ok(candidate) => input = candidate,
                        Err(Error::Timeout) => (),
                        Err(error) => return Err(error),
                    }
                }
                Ok((before < input.1.len()).then_some(input))
            })?;
            if let Some((points, cells, labels)) = densified {
                let before = g.input.2.len();
                if std::env::var_os("TOPOPATCH_TRACE_FILL_WORKFLOW").is_some() {
                    eprintln!(
                        "material parity seed refined from {before} to {} faces",
                        cells.len()
                    );
                }
                g = Expanded::mapped(
                    rim,
                    points.iter().map(|p| p.map(|x| x as f32)).collect(),
                    cells,
                )
                .with_origins_from(&g);
                slots = labels;
            }
        }
        Ok((g, slots, limited || stopped, used_levels))
    }
}

fn offer(layouts: &mut Vec<JoinedInput>, fitted: &mut Vec<usize>, mut input: JoinedInput) {
    let index = if let Some(i) = layouts.iter().position(|g| g.layout == input.layout) {
        // An independently generated match must carry its own attribution even
        // when it occupies the source slot. Keep all equivalent score links.
        if fitted.contains(&i) {
            layouts[i].parents.append(&mut input.parents);
        } else {
            input.parents.append(&mut layouts[i].parents);
            layouts[i] = input;
        }
        i
    } else {
        layouts.push(input);
        layouts.len() - 1
    };
    if !fitted.contains(&index) {
        fitted.push(index);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn material_provenance_follows_the_generated_layout() {
        let layout = |slot| (vec![[0.; 3]; 4], vec![vec![0, 1, 2, 3]], vec![slot]);
        let mut inputs = vec![JoinedInput::generated(layout(0), "reference")];
        let mut fitted = Vec::new();
        let mut whole = JoinedInput::generated(layout(1), "rows");
        whole.levels.push(3);
        offer(&mut inputs, &mut fitted, whole);
        offer(
            &mut inputs,
            &mut fitted,
            JoinedInput::generated(layout(0), "material strips"),
        );
        let refined = inputs[1].refined(layout(2));
        offer(&mut inputs, &mut fitted, refined);
        assert_eq!(fitted, [1, 0, 2]);
        assert_eq!(inputs[0].origins, ["material strips"]);
        assert!(inputs[0].levels.is_empty());
        assert_eq!(inputs[2].origins, ["rows"]);
        assert_eq!(inputs[2].levels, [3]);
    }
}
