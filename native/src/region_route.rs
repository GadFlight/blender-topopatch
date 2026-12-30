// SPDX-License-Identifier: CC0-1.0
//! The route of one fill request: its selected bands or disk regions, the borders it may
//! take instead of a refused selection, face-step routing, reflected band siblings and the
//! surface goal decided before the search. Python Code Only makes the same decisions in
//! `batch_rebuild.python_route`.
use super::{Problem, RegionContext, RegionFaces, bands, images, paths, selection};
use crate::fill_options::Loops;
use crate::orbits::Member;
use crate::{budget::Budget, errors::Error};
use pyo3::prelude::*;
use std::collections::{BTreeMap, BTreeSet};
pub use topopatch_mesh::region_context::route::*;

/// Which domains the user selects in: Python's `batch_data.SelectMode`, read by attribute.
#[derive(Clone, Copy, Debug, PartialEq, Eq, FromPyObject)]
pub(crate) struct SelectMode {
    pub(crate) vertices: bool,
    pub(crate) edges: bool,
    pub(crate) faces: bool,
}

impl SelectMode {
    pub(crate) const VERTICES: Self = SelectMode {
        vertices: true,
        edges: false,
        faces: false,
    };
    pub(crate) const EDGES: Self = SelectMode {
        vertices: false,
        edges: true,
        faces: false,
    };
    pub(crate) fn domains(self) -> crate::domains::Domains<bool> {
        crate::domains::Domains {
            vertices: self.vertices,
            edges: self.edges,
            faces: self.faces,
        }
    }
}

/// A resolved route, and the refusal of the request it reports instead of filling.
pub(crate) struct Resolved {
    pub route: Route,
    pub refused: Option<Problem>,
}

/// What a relaxation reads its surface from, and why it cannot.
struct Inspected {
    source: SourceFacts,
    refused: Option<Problem>,
}

/// What the request asks of the resolution, as captured by Python.
pub(crate) struct Request<'a> {
    pub mode: &'a str,
    pub goal: &'a str,
    /// Blender's vertex, edge and face select modes.
    pub select_mode: crate::region_context::route::SelectMode,
    pub cleanse: bool,
    pub hidden_border: bool,
    pub prepared: bool,
    /// Surrounding layers or Relax Boundary: a hidden join keeps its exterior fixed.
    pub surroundings: bool,
}

/// The faces a relaxation takes in beside the selection, and those it repairs.
#[pyclass(frozen, get_all, skip_from_py_object, module = "_analysis")]
#[derive(Clone, Copy, Debug)]
pub(crate) struct SourceFacts {
    pub included: usize,
    pub repaired: usize,
}

/// What a band fill asks of its interior: the operator's mode, Concentric loop
/// count and, when the fill keeps material borders, the mesh's face slots.
pub(crate) struct StyleRequest<Slots> {
    pub mode: String,
    pub loops: Loops,
    pub slots: Option<Slots>,
}

/// Faces a cleansed border took in from outside the selection, and its face count.
#[pyclass(frozen, get_all, skip_from_py_object, module = "_analysis")]
#[derive(Clone, Copy, Debug)]
pub(crate) struct Cleansed {
    pub included: usize,
    pub repaired: usize,
}

/// The resolved route. `kind` is `BAND`, `DISK`, `RELAX` (regions relaxed in place)
/// or `ROUTED` (a face-stepped outline relaxed in place). `refusal` is why
/// its regions cannot relax, raised after Python reports `source` beside it.
pub(crate) struct Route {
    pub kind: String,
    pub bands: Vec<Band>,
    pub reflected: Vec<ReflectedRim>,
    /// The rims of the bands the user selected.
    pub selected_bands: Vec<Vec<usize>>,
    pub regions: Vec<Region>,
    pub images: Vec<images::Image>,
    pub hidden_join: bool,
    pub cleansed: Option<Cleansed>,
    pub count: usize,
    pub source: Option<SourceFacts>,
    pub refusal: Option<crate::errors::Fault>,
}

/// `Route` as Python receives it, its refusal an exception.
#[pyclass(name = "Route", frozen, get_all, module = "_analysis")]
pub(crate) struct Routed {
    pub kind: String,
    pub bands: Vec<PyBand>,
    pub reflected: Vec<PyReflectedRim>,
    pub selected_bands: Vec<Vec<usize>>,
    pub regions: Vec<PyRegion>,
    pub images: Vec<super::PyImage>,
    pub hidden_join: bool,
    pub cleansed: Option<Cleansed>,
    pub count: usize,
    pub source: Option<SourceFacts>,
    pub refusal: Option<Py<PyAny>>,
}

crate::py_errors::traversed!(Routed: refusal);

impl<'py> IntoPyObject<'py> for Route {
    type Target = Routed;
    type Output = Bound<'py, Routed>;
    type Error = PyErr;

    fn into_pyobject(self, py: Python<'py>) -> pyo3::PyResult<Self::Output> {
        let Self {
            kind,
            bands,
            reflected,
            selected_bands,
            regions,
            images,
            hidden_join,
            cleansed,
            count,
            source,
            refusal,
        } = self;
        Bound::new(
            py,
            Routed {
                kind,
                bands: bands.into_iter().map(PyBand).collect(),
                reflected: reflected.into_iter().map(PyReflectedRim).collect(),
                selected_bands,
                regions: regions.into_iter().map(PyRegion).collect(),
                images: images.into_iter().map(super::PyImage).collect(),
                hidden_join,
                cleansed,
                count,
                source,
                refusal: refusal.map(|fault| super::recovery::exception(py, fault)),
            },
        )
    }
}

impl Route {
    fn new(kind: &str) -> Self {
        Self {
            kind: kind.into(),
            bands: Vec::new(),
            reflected: Vec::new(),
            selected_bands: Vec::new(),
            regions: Vec::new(),
            images: Vec::new(),
            hidden_join: false,
            cleansed: None,
            count: 1,
            source: None,
            refusal: None,
        }
    }

    /// The regions and those mirror images that no region covers. A fill may be planned
    /// from any image.
    pub fn footprints(&self) -> Vec<RegionFaces> {
        let regions = self.regions.iter().map(|r| (&r.ring, &r.faces));
        let images = self.images.iter().map(|i| (&i.ring, &i.faces));
        let mut seen = BTreeSet::new();
        regions
            .chain(images)
            .filter(|(ring, _)| seen.insert(ring.iter().copied().collect::<BTreeSet<_>>()))
            .map(|(ring, faces)| RegionFaces {
                ring: ring.clone(),
                faces: faces.iter().copied().collect(),
            })
            .collect()
    }
}

/// Whether Python sees `problem` as a refusal (`CircleRetry`), which the chain may answer
/// by trying the next resolution, rather than an expired budget or an internal failure.
pub(crate) fn refusal(problem: &Problem) -> bool {
    !matches!(
        problem,
        Problem::Calculation(
            Error::Timeout
                | Error::Cancelled
                | Error::Mismatch
                | Error::Panicked
                | Error::Disconnected
                | Error::Invalid(_)
        )
    )
}

/// What relaxing `regions` with `goal` reads from their faces, or why it cannot
/// (`batch_region_plan.inspect_source`).
fn inspect_source(
    ctx: &RegionContext,
    regions: &[RegionFaces],
    goal: &str,
    budget: &Budget,
) -> Result<Inspected, Error> {
    budget.check()?;
    let crate::region_conform::GoalFacts {
        missing,
        folded: zero_area,
        included,
        repaired,
    } = crate::region_conform::goal_facts(ctx, regions, goal == "ORIGINAL", budget)?;
    let refused = if missing {
        Some(Problem::message(
            "Relax Patch cannot fill missing faces. Use Topopatch to rebuild the patch across its holes.",
        ))
    } else if !zero_area.is_empty() {
        // Relax keeps these faces, so they cannot guide it. A replacement drops them.
        Some(Problem::vertices(
            "Some original faces have zero area. These faces cannot guide the replacement surface. Show Problem Vertices selects their vertices. A replacement Interior can rebuild them while keeping the rim.",
            zero_area,
        ))
    } else {
        None
    };
    Ok(Inspected {
        source: SourceFacts { included, repaired },
        refused,
    })
}

fn face_set(faces: &[usize]) -> BTreeSet<usize> {
    faces.iter().copied().collect()
}

/// Every selected visible vertex has exactly two selected visible edges.
pub(crate) fn edges_close_selection(ctx: &RegionContext) -> bool {
    let flags = &ctx.flags;
    let mut degree = vec![0usize; flags.hidden.vertices.len()];
    for e in 0..flags.selected.edges.len() {
        if flags.selected.edges[e] != 0 && flags.hidden.edges[e] == 0 {
            for v in ctx.ends(e) {
                degree[v] += 1;
            }
        }
    }
    let mut selected = (0..degree.len())
        .filter(|&v| flags.selected.vertices[v] != 0 && flags.hidden.vertices[v] == 0)
        .peekable();
    selected.peek().is_some() && selected.all(|v| degree[v] == 2)
}

pub(crate) use crate::geometric::hidden_geometry;

/// A join with hidden neighbors: one region whose hidden contacts all lie on its rim.
/// `None` declines it, so the strict refusal stands.
fn hidden_border(
    ctx: &RegionContext,
    budget: &Budget,
) -> Result<Option<selection::Resolved>, Problem> {
    let resolved = match selection::selected(ctx, true, true, false, budget) {
        Ok(resolved) => resolved,
        Err(problem) if refusal(&problem) => return Ok(None),
        Err(problem) => return Err(problem),
    };
    let [Region { ring: rim, faces }] = resolved.as_slice() else {
        return Ok(None);
    };
    let facts = ctx.facts(&face_set(faces), budget)?;
    let rim: BTreeSet<_> = rim.iter().copied().collect();
    let touching: Vec<_> = facts
        .vertices
        .iter()
        .copied()
        .filter(|&v| hidden_geometry(ctx, v))
        .collect();
    Ok((!touching.is_empty() && touching.iter().all(|v| rim.contains(v))).then_some(resolved))
}

/// Each reflection of a rim.
pub(crate) type Reflections = Vec<ReflectedRim>;

/// The bands with their reflected siblings, the reflections of the first band's rim, and
/// the rims of the bands the user selected.
struct Reflected {
    bands: Vec<Band>,
    reflected: Reflections,
    selected: Vec<Vec<usize>>,
}

/// Each reflection of `rim` under the enabled mirror axes: its mask and vertex images, in
/// the order the masks first appear along the rim.
pub(crate) fn reflections(
    rim: &[usize],
    maps: &[crate::region_context::AxisMap],
    budget: &Budget,
) -> Result<Reflections, Problem> {
    let mut reflected = Reflections::new();
    if maps.is_empty() {
        return Ok(reflected);
    }
    for &v in rim {
        budget.check()?;
        let orbit = crate::source_reflection::mapped_orbit(v, maps)
            .map_err(|_| Problem::SourceReflection(v))?;
        for Member { row: other, mask } in orbit {
            if mask == 0 {
                continue;
            }
            match reflected.iter_mut().find(|r| r.mask == mask) {
                Some(r) => {
                    r.images.insert(v, other);
                }
                None => reflected.push(ReflectedRim {
                    mask,
                    images: BTreeMap::from([(v, other)]),
                }),
            }
        }
    }
    Ok(reflected)
}

/// The selected bands with the reflected copies of the first, found between its mirrored
/// rims when they were not selected (`batch_rebuild.resolve_reflected_bands`).
fn reflected_bands(
    ctx: &RegionContext,
    found: bands::Bands,
    maps: &[crate::region_context::AxisMap],
    budget: &Budget,
) -> Result<Reflected, Problem> {
    let Band { rims: rings, faces } = found[0].clone();
    let rim: Vec<usize> = rings.iter().flatten().copied().collect();
    // Each band keyed by its rim vertices, in the order Python's dict keeps them.
    let mut siblings: Vec<(BTreeSet<usize>, Band)> = Vec::new();
    for Band {
        rims: pair,
        faces: region,
    } in found
    {
        let key: BTreeSet<_> = pair.iter().flatten().copied().collect();
        match siblings.iter_mut().find(|(k, _)| *k == key) {
            Some(entry) => {
                entry.1 = Band {
                    rims: pair,
                    faces: region,
                }
            }
            None => siblings.push((
                key,
                Band {
                    rims: pair,
                    faces: region,
                },
            )),
        }
    }
    let selected: Vec<BTreeSet<usize>> = siblings.iter().map(|(key, _)| key.clone()).collect();
    let reflected = reflections(&rim, maps, budget)?;
    let own: BTreeSet<_> = rim.iter().copied().collect();
    let targets: Vec<BTreeSet<usize>> = reflected
        .iter()
        .map(|r| r.images.values().copied().collect())
        .collect();
    if !selected
        .iter()
        .all(|key| *key == own || targets.contains(key))
    {
        return Err(Problem::separate_patches(
            "Select one patch at a time. Additional selected bands must match under mesh symmetry.",
            selected
                .iter()
                .filter(|&key| *key != own && !targets.contains(key))
                .flatten()
                .copied()
                .collect::<BTreeSet<_>>()
                .into_iter()
                .collect(),
        ));
    }
    let mut seen = vec![own];
    for (
        ReflectedRim {
            images: mapping, ..
        },
        target,
    ) in reflected.iter().zip(targets)
    {
        if seen.contains(&target) {
            continue;
        }
        seen.push(target.clone());
        if siblings.iter().any(|(key, _)| *key == target) {
            continue;
        }
        let pair: Vec<Vec<usize>> = rings
            .iter()
            .map(|ring| ring.iter().map(|v| mapping[v]).collect())
            .collect();
        let Some(counterpart) = bands::reflected(ctx, pair.clone(), faces.is_empty(), budget)?
        else {
            return Err(Problem::message(
                "No visible band lies between the reflected rims.",
            ));
        };
        siblings.push((
            target,
            Band {
                rims: pair,
                faces: counterpart,
            },
        ));
    }
    Ok(Reflected {
        bands: siblings.into_iter().map(|(_, band)| band).collect(),
        reflected,
        selected: selected
            .into_iter()
            .map(|key| key.into_iter().collect())
            .collect(),
    })
}

/// Resolve the request's route. A refusal of the selection that cannot be routed through
/// face steps leaves the selected bands' detail in `detail`, for the caller to attach.
pub(crate) fn resolve(
    ctx: &RegionContext,
    request: &Request<'_>,
    maps: &[crate::region_context::AxisMap],
    budget: &Budget,
    detail: &mut Option<String>,
) -> Result<Resolved, Problem> {
    let relax = request.mode == "RELAX";
    let bands::BandSelection {
        bands: mut found,
        detail: band_detail,
    } = bands::selected(ctx, budget, true)?;
    if !relax && let Some(list) = &found {
        let mut open = false;
        for Band { rims: rings, faces } in list {
            if rings.len() > 2 {
                let facts = ctx.facts(&face_set(faces), budget)?;
                open |= facts.boundary.iter().any(|&e| ctx.linked(e).len() == 1);
            }
        }
        if open {
            found = None;
        }
    }
    if !relax
        && found.is_none()
        && request.select_mode == crate::region_context::route::SelectMode::EDGES
        && let Some(rims) = bands::open_rims(ctx, budget)?
    {
        found = Some(vec![Band {
            rims,
            faces: Vec::new(),
        }]);
    }
    if let Some(list) = found {
        let mut route = Route::new("BAND");
        if relax {
            route.bands = list;
            return Ok(Resolved {
                route,
                refused: None,
            });
        }
        let found = reflected_bands(ctx, list, maps, budget)?;
        (route.bands, route.reflected, route.selected_bands) =
            (found.bands, found.reflected, found.selected);
        return Ok(Resolved {
            route,
            refused: None,
        });
    }
    let mut route = Route::new(if relax { "RELAX" } else { "DISK" });
    let resolved = match selection::selected(ctx, true, false, false, budget) {
        Ok(resolved) => Ok(resolved),
        Err(strict) if refusal(&strict) => {
            let cleansed = if request.cleanse && !relax {
                match selection::selected(ctx, true, false, true, budget).and_then(|resolved| {
                    // The repaired border must still have its mirrored copy.
                    if !resolved.is_empty() && !maps.is_empty() {
                        images::replacement(ctx, resolved.clone(), maps, budget)?;
                    }
                    Ok(resolved)
                }) {
                    Ok(resolved) if !resolved.is_empty() => Some(resolved),
                    Ok(_) => None,
                    Err(problem) if refusal(&problem) => None,
                    Err(problem) => return Err(problem),
                }
            } else {
                None
            };
            if let Some(resolved) = cleansed {
                let faces = resolved.iter().flat_map(|Region { faces, .. }| faces);
                route.cleansed = Some(Cleansed {
                    included: faces
                        .clone()
                        .filter(|&&f| ctx.flags.selected.faces[f] == 0)
                        .count(),
                    repaired: faces.count(),
                });
                Ok(resolved)
            } else if !request.hidden_border
                || !maps.is_empty()
                || relax
                || request.prepared
                || request.surroundings
            {
                Err(strict)
            } else if let Some(resolved) = hidden_border(ctx, budget)? {
                route.hidden_join = true;
                Ok(resolved)
            } else {
                Err(strict)
            }
        }
        Err(problem) => return Err(problem),
    };
    let resolved = match resolved {
        Ok(resolved) => resolved,
        Err(strict) => {
            if request.prepared
                || request.select_mode != crate::region_context::route::SelectMode::VERTICES
                || ctx.flags.selected.faces.iter().any(|&s| s != 0)
                || edges_close_selection(ctx)
            {
                *detail = Some(band_detail);
                return Err(strict);
            }
            let routed = paths::stepped_regions(ctx, maps, budget)?;
            if relax {
                let mut route = Route::new("ROUTED");
                route.regions = routed;
                return Ok(Resolved {
                    route,
                    refused: None,
                });
            }
            routed
        }
    };
    if relax {
        // A prepared phase moved the mirrored patches too, so they relax with this one.
        let resolved = if request.prepared && resolved.len() == 1 {
            let mut patches: Vec<Region> = Vec::new();
            for image in images::replacement(ctx, resolved, maps, budget)? {
                if patches
                    .iter()
                    .all(|p| face_set(&p.faces) != face_set(&image.faces))
                {
                    patches.push(Region {
                        ring: image.ring,
                        faces: image.faces,
                    });
                }
            }
            patches
        } else {
            resolved
        };
        if resolved.len() > 1 {
            let found = images::resolve(ctx, resolved.clone(), maps, budget)?;
            let rings: BTreeSet<BTreeSet<usize>> = found
                .iter()
                .map(|image| image.ring.iter().copied().collect())
                .collect();
            route.count = rings.len();
        }
        let regions: Vec<_> = resolved
            .iter()
            .map(|Region { ring, faces }| RegionFaces {
                ring: ring.clone(),
                faces: face_set(faces),
            })
            .collect();
        let Inspected { source, refused } = inspect_source(ctx, &regions, request.goal, budget)?;
        route.regions = resolved;
        route.source = Some(source);
        return Ok(Resolved { route, refused });
    }
    route.images = if route.hidden_join {
        let Region { ring, faces } = resolved[0].clone();
        vec![crate::region_context::images::Image {
            ring,
            faces,
            mask: 0,
            selected: true,
        }]
    } else {
        images::replacement(ctx, resolved.clone(), maps, budget)?
    };
    route.regions = resolved;
    Ok(Resolved {
        route,
        refused: None,
    })
}

/// `Band` as Python reads it.
#[pyclass(name = "Band", frozen, skip_from_py_object, module = "_analysis")]
#[derive(Clone)]
pub struct PyBand(pub Band);

impl From<Band> for PyBand {
    fn from(value: Band) -> Self {
        Self(value)
    }
}

#[pymethods]
impl PyBand {
    #[getter]
    fn rims(&self) -> Vec<Vec<usize>> {
        self.0.rims.clone()
    }
    #[getter]
    fn faces(&self) -> Vec<usize> {
        self.0.faces.clone()
    }
}

/// `ReflectedRim` as Python reads it.
#[pyclass(
    name = "ReflectedRim",
    frozen,
    skip_from_py_object,
    module = "_analysis"
)]
#[derive(Clone)]
pub struct PyReflectedRim(pub ReflectedRim);

impl From<ReflectedRim> for PyReflectedRim {
    fn from(value: ReflectedRim) -> Self {
        Self(value)
    }
}

#[pymethods]
impl PyReflectedRim {
    #[getter]
    fn mask(&self) -> u8 {
        self.0.mask
    }
    #[getter]
    fn images(&self) -> BTreeMap<usize, usize> {
        self.0.images.clone()
    }
}

/// `Region` as Python reads it.
#[pyclass(name = "Region", frozen, skip_from_py_object, module = "_analysis")]
#[derive(Clone)]
pub struct PyRegion(pub Region);

impl From<Region> for PyRegion {
    fn from(value: Region) -> Self {
        Self(value)
    }
}

#[pymethods]
impl PyRegion {
    #[getter]
    fn ring(&self) -> Vec<usize> {
        self.0.ring.clone()
    }
    #[getter]
    fn faces(&self) -> Vec<usize> {
        self.0.faces.clone()
    }
}
