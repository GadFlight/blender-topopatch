// SPDX-License-Identifier: CC0-1.0
//! Recovery owns candidate resolution and the common source neighborhood throughout the search.
use super::{Problem, RegionContext, boundary, images, report};
use crate::Position;
use crate::candidate_audit::Part;
use crate::density_inset::{DensityRequest, Halt, Offer, Probe, Scan, WalkEnd};
use crate::disk_input::SurfaceFit;
use crate::fill_options::{Coarseness, Loops};
use crate::region_conform::ConformedRim;
use crate::{
    border_recovery::{self, BorderRecoveries},
    budget::Budget,
    errors::{Error, Fault},
};
use pyo3::prelude::*;
use std::collections::{BTreeSet, HashMap};
#[path = "region_disk.rs"]
pub(crate) mod disk;

/// A border to try: its rim, the faces it encloses, the faces it added to and preserved
/// from the selection, and its mirror images.
struct Candidate {
    ring: Vec<usize>,
    pub faces: Vec<usize>,
    added: usize,
    preserved: usize,
    images: Vec<images::Image>,
}

/// The Density a fill reached and the Density requested of it.
#[pyclass(frozen, get_all, skip_from_py_object, module = "_analysis")]
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct DensityReached {
    pub reached: f64,
    pub requested: f64,
}

/// A border's fill that the search refused: the border kind, the stage that refused it,
/// the refusal, and the Density it reached when Density refused it.
pub(crate) struct CandidateRefusal {
    pub border: &'static str,
    pub stage: &'static str,
    pub error: Fault,
    pub measured: Option<DensityReached>,
}

/// `CandidateRefusal` as Python receives it, its refusal an exception.
#[pyclass(
    name = "CandidateRefusal",
    frozen,
    get_all,
    skip_from_py_object,
    module = "_analysis"
)]
pub(crate) struct RefusedCandidate {
    pub border: &'static str,
    pub stage: &'static str,
    pub error: Py<PyAny>,
    pub measured: Option<DensityReached>,
}

crate::py_errors::traversed!(RefusedCandidate: error);

impl RefusedCandidate {
    fn clone_ref(&self, py: Python<'_>) -> Self {
        Self {
            error: self.error.clone_ref(py),
            ..*self
        }
    }
}

impl CandidateRefusal {
    /// This refusal as Python receives it.
    fn into_python(self, py: Python<'_>) -> RefusedCandidate {
        RefusedCandidate {
            border: self.border,
            stage: self.stage,
            error: exception(py, self.error),
            measured: self.measured,
        }
    }
}

/// `fault` raised as Python's exception object.
pub(crate) fn exception(py: Python<'_>, fault: Fault) -> Py<PyAny> {
    crate::py_errors::exception(fault).into_value(py).into_any()
}

/// A border whose disk could not be prepared: its kind, the stage and the problem.
struct PreparationRefusal {
    border: &'static str,
    stage: &'static str,
    problem: Problem,
}

fn border_kind(added: usize, preserved: usize, adapted: bool) -> &'static str {
    if adapted {
        "adapted"
    } else if added > 0 {
        "expanded"
    } else if preserved > 0 {
        "cleansed"
    } else {
        "selected"
    }
}
/// A border's conformed rim and prepared disk, and the faces and vertices preparing its
/// surface included and repaired.
struct PreparedDisk {
    rim: ConformedRim,
    disk: crate::disk_input::DiskInput,
    included: usize,
    repaired: usize,
}
/// A border waiting for its trial, with its options, whether it is the adapted selected
/// border and whether it stands for the selected border.
struct Queued {
    candidate: Candidate,
    options: crate::recovery_disk::Options,
    adapted: bool,
    selected: bool,
}
/// A Density fill's face sizes before and after, its original and created face counts,
/// and the fewest faces its rings allow.
#[pyclass(frozen, skip_from_py_object, module = "_analysis")]
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct DensityStats {
    pub sizes: crate::density_inset::SizeChange,
    pub counts: crate::density_inset::FaceCounts,
    #[pyo3(get)]
    pub minimum: usize,
}

#[pymethods]
impl DensityStats {
    #[getter]
    fn sizes(&self) -> crate::py_fill::PySizeChange {
        self.sizes.into()
    }
    #[getter]
    fn counts(&self) -> crate::py_fill::PyFaceCounts {
        self.counts.into()
    }
}

/// The quality of a density stop's created faces: its rank cost, clean exits, flows
/// considered, poles and worst cell.
#[derive(Clone, Copy, Debug)]
pub(crate) struct StopQuality {
    pub cost: f64,
    pub exits: usize,
    pub considered: usize,
    pub poles: usize,
    pub worst_cell: f64,
}

impl StopQuality {
    /// The walk's stop for a fill of this quality that reached `density`.
    fn stop(&self, density: f64) -> crate::density_inset::Stop {
        crate::density_inset::Stop {
            density,
            cost: self.cost,
            exits: self.exits,
            considered: self.considered,
            poles: self.poles,
        }
    }
}

/// Why the Density walk passed a target by: the message, its refusal reason flags and a
/// diagnostic.
#[pyclass(frozen, get_all, skip_from_py_object, module = "_analysis")]
#[derive(Clone, Debug)]
pub(crate) struct StopRefusal {
    pub message: String,
    pub reasons: u8,
    pub diagnostic: Option<String>,
}

impl StopRefusal {
    fn message(message: impl Into<String>) -> Self {
        Self {
            message: message.into(),
            reasons: 0,
            diagnostic: None,
        }
    }

    fn read(error: &Fault) -> Self {
        Self {
            message: error.to_string(),
            reasons: error.reasons(),
            diagnostic: error.diagnostic(),
        }
    }
}
/// Why a fill missed the Density request, the density it reached against the request,
/// and whether this is the selected border's refusal.
struct DensityRefusal {
    error: Fault,
    measured: Option<DensityReached>,
    selected: bool,
}
/// A fill's Density statistics and quality.
struct Assessment {
    density: Option<DensityStats>,
    quality: crate::result_quality::Quality,
}
/// A fill, its phase after its vertices moved, and its assessment.
struct Measured {
    finished: crate::recovery_disk::Finished,
    moved: Option<RegionContext>,
    assessed: Result<Assessment, DensityRefusal>,
}
/// Faces added to and preserved from the selection, and vertices preparing the surface
/// included and repaired.
#[pyclass(frozen, get_all, skip_from_py_object, module = "_analysis")]
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct Footprint {
    pub added: usize,
    pub preserved: usize,
    pub included: usize,
    pub repaired: usize,
}
/// A border's fill with what the search reports about its border.
struct Fitted {
    measured: Result<Result<Measured, Fault>, crate::recovery_disk::FitFailure>,
    rim: ConformedRim,
    counts: Footprint,
    border: &'static str,
    unchanged: bool,
    materials: Option<Materials>,
    tried: Vec<crate::recovery_disk::TriedFamily>,
}
/// The next border to try, whether it is the adapted selected border, and whether it
/// stands for the selected border.
struct NextCandidate {
    candidate: Candidate,
    adapted: bool,
    selected: bool,
}
/// One border's trial: a disk that could not be prepared, named by its border kind and
/// whether it stands for the selected border, or its fitted and measured fill.
enum Trial {
    Unprepared {
        border: &'static str,
        selected: bool,
        problem: Problem,
    },
    Fitted(Box<Fitted>),
}
impl Trial {
    /// Whether the fill would win a search that has no winner yet, and publication would
    /// not refuse it for folding.
    fn usable(&self) -> bool {
        matches!(self, Trial::Fitted(fit)
            if matches!(&fit.measured, Ok(Ok(Measured { finished, assessed: Ok(Assessment { quality, .. }), .. }))
                if quality.cost().is_finite() && finished.status.surface.unfolded()))
    }
}
/// The fill a border search published: the phase its conformed rim prepared, when the rim
/// moved, and how many rim vertices conforming aligned; its composed phase, the
/// surroundings it moved, its records, its footprint, what fitting reported and its Density statistics.
#[pyclass(frozen, skip_from_py_object, module = "_analysis")]
pub(crate) struct Winner {
    pub(crate) prepared: Option<RegionContext>,
    pub(crate) conformed: usize,
    pub(crate) composition: crate::mesh_input::Composition,
    pub(crate) moved: Vec<crate::Position>,
    pub(crate) records: Vec<crate::recovery_disk::Record>,
    pub(crate) footprint: Footprint,
    pub(crate) status: crate::recovery_disk::FitStatus,
    pub(crate) density: Option<DensityStats>,
}
impl Clone for Winner {
    fn clone(&self) -> Self {
        Self {
            prepared: self.prepared.as_ref().map(RegionContext::shared),
            composition: self.composition.share(),
            moved: self.moved.clone(),
            records: self.records.clone(),
            status: self.status.clone(),
            ..*self
        }
    }
}
#[pymethods]
impl Winner {
    #[getter]
    fn prepared(&self) -> Option<super::PyRegionContext> {
        self.prepared
            .as_ref()
            .map(|context| context.shared().into())
    }
    #[getter]
    fn conformed(&self) -> usize {
        self.conformed
    }
    #[getter]
    fn composition(&self) -> crate::mesh_input::PyComposition {
        self.composition.share().into()
    }
    #[getter]
    fn moved(&self) -> Vec<crate::py_base::PyPosition> {
        crate::py_base::to_python(&self.moved)
    }
    #[getter]
    fn records(&self) -> Vec<crate::py_fill::PyRecord> {
        self.records.iter().cloned().map(Into::into).collect()
    }
    #[getter]
    fn footprint(&self) -> Footprint {
        self.footprint
    }
    #[getter]
    fn status(&self) -> crate::py_fill::PyFitStatus {
        self.status.clone().into()
    }
    #[getter]
    fn density(&self) -> Option<DensityStats> {
        self.density
    }
}
/// A layout family the search tried, with the face count of its fill when it fitted.
#[pyclass(frozen, get_all, skip_from_py_object, module = "_analysis")]
#[derive(Clone)]
pub(crate) struct FamilyTried {
    pub family: &'static str,
    pub faces: Option<usize>,
}
/// The winner, whether the search was time-limited, the trials assessed, the selected
/// border's refusal, each family tried, a mixed-material fill's slots and coarseness,
/// and the candidates refused.
pub(crate) struct Solved {
    pub winner: Option<Winner>,
    pub limited: bool,
    pub assessed: usize,
    pub refusal: Option<Refusal>,
    pub tried: Vec<FamilyTried>,
    pub materials: Option<Materials>,
    pub rejected: Vec<CandidateRefusal>,
}

/// The selected border's refusal: its own, or the refusal of one of the search's
/// rejected candidates, by index, which Python sees as the same exception.
pub(crate) enum Refusal {
    Own(Fault),
    Rejected(usize),
}

impl Solved {
    /// The selected border's refusal.
    pub(crate) fn refusal(&self) -> Option<&Fault> {
        self.refusal.as_ref().map(|refusal| match refusal {
            Refusal::Own(fault) => fault,
            Refusal::Rejected(index) => &self.rejected[*index].error,
        })
    }
}

/// `Solved` as Python receives it.
#[pyclass(name = "Solved", frozen, module = "_analysis")]
pub(crate) struct SolvedSearch {
    #[pyo3(get)]
    winner: Option<Winner>,
    #[pyo3(get)]
    limited: bool,
    #[pyo3(get)]
    assessed: usize,
    #[pyo3(get)]
    refusal: Option<Py<PyAny>>,
    #[pyo3(get)]
    tried: Vec<FamilyTried>,
    #[pyo3(get)]
    materials: Option<Materials>,
    rejected: Vec<RefusedCandidate>,
}
#[pymethods]
impl SolvedSearch {
    #[getter]
    fn rejected(&self, py: Python<'_>) -> Vec<RefusedCandidate> {
        self.rejected.iter().map(|row| row.clone_ref(py)).collect()
    }

    /// See `py_errors::traversed`.
    fn __traverse__(&self, visit: pyo3::PyVisit<'_>) -> Result<(), pyo3::PyTraverseError> {
        visit.call(&self.refusal)?;
        self.rejected
            .iter()
            .try_for_each(|row| visit.call(&row.error))
    }
}

impl<'py> IntoPyObject<'py> for Solved {
    type Target = SolvedSearch;
    type Output = Bound<'py, SolvedSearch>;
    type Error = PyErr;

    fn into_pyobject(self, py: Python<'py>) -> pyo3::PyResult<Self::Output> {
        let rejected: Vec<RefusedCandidate> = self
            .rejected
            .into_iter()
            .map(|row| row.into_python(py))
            .collect();
        let refusal = self.refusal.map(|refusal| match refusal {
            Refusal::Own(fault) => exception(py, fault),
            Refusal::Rejected(index) => rejected[index].error.clone_ref(py),
        });
        Bound::new(
            py,
            SolvedSearch {
                winner: self.winner,
                limited: self.limited,
                assessed: self.assessed,
                refusal,
                tried: self.tried,
                materials: self.materials,
                rejected,
            },
        )
    }
}
/// Face slots and the coarseness levels used by a mixed-material fill.
#[pyclass(frozen, skip_from_py_object, module = "_analysis")]
#[derive(Clone)]
pub(crate) struct Materials {
    #[pyo3(get)]
    pub slots: Vec<i32>,
    pub levels: crate::material_disk::Used,
}

#[pymethods]
impl Materials {
    #[getter]
    fn levels<'py>(&self, py: Python<'py>) -> pyo3::PyResult<Vec<Bound<'py, PyAny>>> {
        self.levels
            .iter()
            .map(|&level| crate::py_fill::level_object(py, level))
            .collect()
    }
}
pub(crate) struct RecoverySearch {
    context: RegionContext,
    slots: Option<Vec<i32>>,
    faces: BTreeSet<usize>,
    constraints: crate::source_constraints::SourceConstraints,
    original: BTreeSet<usize>,
    common: BTreeSet<usize>,
    variants: BorderRecoveries,
    odd: bool,
    self_masks: Vec<u8>,
    fixed_hidden_image: Option<images::Image>,
    /// The selected border's images when the fill keeps material borders.
    images: Vec<images::Image>,
    face_images: HashMap<(usize, u8), Option<usize>>,
    tried_deltas: BTreeSet<border_recovery::Variant>,
    budget: Budget,
    incumbent: Option<Rank>,
    /// Why the selected border could not be prepared, when it could not.
    unprepared: Option<Problem>,
    /// The selected border is a fill of its own, tried first with the whole deadline.
    selected_first: bool,
    /// Border changes may be searched; otherwise only the selected border is tried.
    changes: bool,
    walk: Option<crate::recovery_disk::Walk>,
    /// The quality of the winner's created faces.
    pub(crate) created: Option<StopQuality>,
    /// The selected border, which an odd rim's adaptation starts from.
    ring: Vec<usize>,
    /// An odd selected rim may take in one adjacent face to become even.
    adapt: bool,
    /// The selected border was offered and its adaptation has not been tried.
    adapt_due: bool,
    /// Why the odd selected rim could not be adapted, when it could not.
    unadapted: Option<Problem>,
}
impl RecoverySearch {
    fn take_owned(&mut self) -> Result<Option<Candidate>, Problem> {
        while let Some(border_recovery::Variant {
            adding,
            faces: delta,
        }) = self.variants.next_with_pairs(&self.context.mesh.topology)?
        {
            self.budget.check()?;
            let Some(delta) =
                self.variants
                    .mirrored_delta(adding, delta, &self.self_masks, &mut |face, mask| {
                        *self.face_images.entry((face, mask)).or_insert_with(|| {
                            let vertices = self
                                .context
                                .corners(face)
                                .iter()
                                .map(|&v| {
                                    let mut row = v as usize;
                                    for crate::region_context::AxisMap { axis, map } in
                                        self.constraints.maps.iter()
                                    {
                                        if mask & (1 << axis) != 0 {
                                            row = map.get(row).partner()?;
                                        }
                                    }
                                    Some(row)
                                })
                                .collect::<Option<Vec<_>>>()?;
                            images::matching_face(&self.context, &vertices)
                        })
                    })
            else {
                continue;
            };
            if !self.self_masks.is_empty()
                && !self.tried_deltas.insert(border_recovery::Variant {
                    adding,
                    faces: delta.clone(),
                })
            {
                continue;
            }
            // The selected border is offered with an odd rim too: Tris can fill it, and
            // otherwise its refusal is the one to report.
            let selected = delta.is_empty();
            // Each internal edge contributes two corners to a manifold disk.
            if !selected
                && delta.iter().fold(self.odd, |odd, &f| {
                    odd ^ !self.context.corners(f).len().is_multiple_of(2)
                })
            {
                continue;
            }
            let mut faces = self.faces.clone();
            if adding {
                faces.extend(delta)
            } else {
                for f in delta {
                    faces.remove(&f);
                }
            }
            // The selected border was resolved with the request, holes included.
            let ring = if selected && !self.ring.is_empty() {
                self.ring.clone()
            } else {
                match boundary::resolve(
                    &self.context,
                    &mut faces,
                    false,
                    false,
                    false,
                    None,
                    &self.budget,
                ) {
                    Ok(r) => r,
                    Err(Problem::Calculation(e)) => return Err(e.into()),
                    Err(_) => continue,
                }
            };
            let images = if let Some(image) = &self.fixed_hidden_image {
                if !selected {
                    continue;
                }
                vec![image.clone()]
            } else {
                let regions = vec![crate::region_context::route::Region {
                    ring: ring.clone(),
                    faces: faces.iter().copied().collect(),
                }];
                match images::replacement(
                    &self.context,
                    regions,
                    &self.constraints.maps,
                    &self.budget,
                ) {
                    Ok(i) => i,
                    Err(Problem::Calculation(e)) => return Err(e.into()),
                    Err(_) => continue,
                }
            };
            if ring.len() % 2 != 0 && !selected {
                continue;
            }
            let replaced: BTreeSet<_> = images
                .iter()
                .flat_map(|crate::region_context::images::Image { faces: f, .. }| f.iter().copied())
                .collect();
            let added = replaced.difference(&self.original).count();
            if self
                .original
                .difference(&replaced)
                .any(|&f| self.context.corners(f).len() > 4)
            {
                continue;
            }
            let preserved = self.original.difference(&replaced).count();
            // A changed border is generated as a single material domain. The selected
            // border may hold several: the material contest fills it.
            if (added != 0 || preserved != 0)
                && self.slots.as_ref().is_some_and(|slots| {
                    images
                        .iter()
                        .any(|crate::region_context::images::Image { faces, .. }| {
                            faces
                                .windows(2)
                                .any(|pair| slots[pair[0]] != slots[pair[1]])
                        })
                })
            {
                continue;
            }
            return Ok(Some(Candidate {
                ring,
                faces: faces.into_iter().collect(),
                added,
                preserved,
                images,
            }));
        }
        Ok(None)
    }
    /// The next border to try, whether it is the adapted selected border, and whether it
    /// stands for the selected border. `options` receives its Density target.
    fn next_candidate(
        &mut self,
        options: &mut crate::recovery_disk::Options,
        rejected: &mut Vec<PreparationRefusal>,
    ) -> Result<Option<NextCandidate>, Problem> {
        loop {
            // Adaptation follows the selected border and precedes every border change.
            let adapted = std::mem::take(&mut self.adapt_due);
            let candidate = if adapted {
                match self.adapted_border() {
                    Ok(candidate) => candidate,
                    Err(e) if e.is_solve() => {
                        rejected.push(PreparationRefusal {
                            border: "adapted",
                            stage: "adapting the border",
                            problem: e.clone(),
                        });
                        self.unadapted = Some(e);
                        continue;
                    }
                    Err(e) => return Err(e),
                }
            } else {
                let Some(candidate) = self.take_owned()? else {
                    break;
                };
                candidate
            };
            let Candidate {
                faces,
                added,
                preserved,
                images,
                ..
            } = &candidate;
            if let Some(DensityRequest { factor, scan }) = options.density {
                let target = crate::density_inset::target_count(self.original.len(), factor, scan);
                let offset = *preserved as isize - *added as isize;
                options.border_offset = offset;
                let copies = images
                    .iter()
                    .map(|im| im.faces.as_slice())
                    .collect::<BTreeSet<_>>()
                    .len();
                options.walk = self.walk.map(|walk| {
                    let local = |factor: f64| {
                        (factor * self.original.len() as f64 - offset as f64)
                            / (faces.len() * copies) as f64
                    };
                    crate::recovery_disk::Walk {
                        origin: local(walk.origin),
                        bounds: walk.bounds.map(local),
                        ..walk
                    }
                });
                options.trial_factor =
                    ((target - offset as f64) / (faces.len() * copies) as f64).max(1e-12);
            }
            let unchanged = faces.iter().copied().eq(self.faces.iter().copied());
            // Without border changes only the selected border is a candidate, also
            // when it cannot be prepared.
            if !self.changes && !unchanged && !adapted {
                return Ok(None);
            }
            self.adapt_due = unchanged && self.adapt && self.ring.len() % 2 == 1;
            return Ok(Some(NextCandidate {
                candidate,
                adapted,
                selected: unchanged || adapted,
            }));
        }
        Ok(None)
    }
    /// Conform a border's rim and prepare its disk. This reads the search only, so the
    /// borders of one batch are prepared together.
    fn prepare_disk(
        &self,
        candidate: &Candidate,
        options: &crate::recovery_disk::Options,
        budget: &Budget,
    ) -> Result<PreparedDisk, Problem> {
        let density = options.density.is_some();
        let direct_quad = !density && matches!(options.mode.as_str(), "GRID" | "ADAPTIVE");
        let Candidate {
            ring: rim,
            faces,
            images,
            ..
        } = candidate;
        let members: BTreeSet<_> = rim.iter().copied().collect();
        let masks: Vec<_> = images
            .iter()
            .filter_map(|crate::region_context::images::Image { ring, mask, .. }| {
                (*mask != 0 && ring.iter().all(|v| members.contains(v))).then_some(*mask)
            })
            .collect();
        if let Some(reason) = crate::recovery_disk::odd_refusal(rim.len(), options) {
            return Err(Problem::message(&reason));
        }
        let conformed = self.constraints.conform_owned(
            images,
            rim.clone(),
            masks.clone(),
            self.slots.as_deref(),
            budget,
        )?;
        let context = conformed.prepared.as_ref().unwrap_or(&self.context);
        // A face incident to a fixed edge inherits both of its ends.
        if !options.axes.is_empty()
            && rim.iter().zip(rim.iter().cycle().skip(1)).any(|(&a, &b)| {
                let (a, b) = (context.point(a), context.point(b));
                options.axes.iter().any(|&k| {
                    f64::from(a[k].min(b[k])) < -crate::reflection::MIRROR_DISTANCE
                        && f64::from(a[k].max(b[k])) > crate::reflection::MIRROR_DISTANCE
                })
            })
        {
            return Err(Error::Solve {
                message: "A fixed rim edge crosses the mirror plane.",
                reasons: crate::errors::reason::SEAM_CROSSING,
            }
            .into());
        }
        let crate::region_conform::GoalFacts {
            missing,
            included,
            repaired,
            ..
        } = crate::region_conform::goal_facts(
            context,
            &[crate::region_context::RegionFaces {
                ring: rim.clone(),
                faces: faces.iter().copied().collect(),
            }],
            false,
            budget,
        )?;
        if missing {
            return Err(Problem::message(crate::region_conform::OPEN_HOLE));
        }
        // Adaptive disks build rows inside the family comparison.
        let contested = contested(options);
        // The material contest fits each domain; the parent disk gets no fit.
        let mixed = self.slots.as_ref().is_some_and(|slots| {
            faces
                .windows(2)
                .any(|pair| slots[pair[0]] != slots[pair[1]])
        });
        let disk = crate::disk_prepare::prepare_owned(
            context,
            rim.clone(),
            faces.iter().copied().collect(),
            Vec::new(),
            masks,
            direct_quad && rim.len() == 4,
            // A changed border takes in faces outside the selection. They are
            // planned as part of the region, as the selected ones are.
            Some(faces.iter().copied().collect()),
            budget.remaining(),
            true,
            &options.axes,
            None,
            mixed,
            (!contested
                && !mixed
                && matches!(
                    options.mode.as_str(),
                    "CONCENTRIC" | "CONCENTRIC_GRID" | "GRID"
                ))
            .then_some(crate::disk_input::InsetRequest {
                grid: options.mode != "CONCENTRIC",
                loops: if options.mode == "GRID" {
                    Loops::Count(0)
                } else {
                    options.loops
                },
                allow_tris: options.allow_tris,
            }),
            // Rows, the working plane and its normal belong to the families.
            contested,
        )?;
        Ok(PreparedDisk {
            rim: conformed,
            disk,
            included,
            repaired,
        })
    }
    /// The selected border after one adjacent face made its odd rim even.
    fn adapted_border(&self) -> Result<Candidate, Problem> {
        let crate::region_context::RegionFaces { ring, faces } = self.constraints.adapt(
            self.ring.clone(),
            self.faces.clone(),
            &self.self_masks,
            &self.budget,
        )?;
        let regions = vec![crate::region_context::route::Region {
            ring: ring.clone(),
            faces: faces.iter().copied().collect(),
        }];
        let images =
            images::replacement(&self.context, regions, &self.constraints.maps, &self.budget)?;
        let replaced: BTreeSet<_> = images
            .iter()
            .flat_map(|crate::region_context::images::Image { faces: f, .. }| f.iter().copied())
            .collect();
        Ok(Candidate {
            ring,
            faces: faces.into_iter().collect(),
            added: replaced.difference(&self.original).count(),
            preserved: self.original.difference(&replaced).count(),
            images,
        })
    }
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn new(
        ctx: &RegionContext,
        faces: BTreeSet<usize>,
        regions: Vec<crate::region_context::route::Region>,
        maps: crate::source_constraints::Maps,
        budget: Budget,
        original: bool,
        slots: Option<Vec<i32>>,
        fixed_hidden_join: bool,
    ) -> Result<Self, Problem> {
        if faces.iter().any(|&f| f >= ctx.flags.hidden.faces.len()) {
            return Err(Error::Invalid("Invalid recovery source region").into());
        }
        budget.check()?;
        images::validate(ctx, &maps, &budget)?;
        let ring = regions
            .iter()
            .find(|crate::region_context::route::Region { faces: rows, .. }| {
                rows.iter().copied().collect::<BTreeSet<_>>() == faces
            })
            .map_or(
                Vec::new(),
                |crate::region_context::route::Region { ring, .. }| ring.clone(),
            );
        let resolved = if fixed_hidden_join {
            if !maps.is_empty() || regions.len() != 1 || ring.len() < 3 {
                return Err(Error::Invalid("Invalid fixed hidden join request").into());
            }
            let mut members = faces.clone();
            let verified =
                super::boundary::resolve(ctx, &mut members, true, false, true, None, &budget)?;
            let rim: BTreeSet<_> = ring.iter().copied().collect();
            if !verified.iter().copied().eq(ring.iter().copied())
                && verified.iter().copied().collect::<BTreeSet<_>>() != rim
            {
                return Err(
                    Error::Invalid("Fixed hidden join does not follow the patch border").into(),
                );
            }
            let facts = ctx.facts(&faces, &budget)?;
            ctx.require_visible(
                facts.vertices.into_iter().filter(|v| !rim.contains(v)),
                &budget,
            )?;
            vec![images::Image {
                ring: ring.clone(),
                faces: faces.iter().copied().collect(),
                mask: 0,
                selected: true,
            }]
        } else {
            images::replacement(ctx, regions, &maps, &budget)?
        };
        let original_faces: BTreeSet<_> = resolved
            .iter()
            .flat_map(|crate::region_context::images::Image { faces: f, .. }| f.iter().copied())
            .collect();
        let odd = faces
            .iter()
            .filter(|&&f| !ctx.corners(f).len().is_multiple_of(2))
            .count()
            % 2
            == 1;
        let self_masks = resolved
            .iter()
            .filter_map(
                |crate::region_context::images::Image {
                     faces: rows, mask, ..
                 }| {
                    (*mask != 0 && rows.iter().copied().eq(faces.iter().copied())).then_some(*mask)
                },
            )
            .collect();
        let mut common = original_faces.clone();
        let fixed_hidden_image = fixed_hidden_join.then(|| resolved[0].clone());
        let images = if slots.is_some() {
            resolved.clone()
        } else {
            Vec::new()
        };
        let mut footprints = BTreeSet::new();
        for crate::region_context::images::Image { faces, .. } in resolved {
            if !footprints.insert(faces.clone()) {
                continue;
            }
            let mut expanded = border_recovery::variants(
                &ctx.mesh.topology,
                &faces,
                &ctx.flags.hidden.faces,
                &budget,
            )?[0]
                .iter()
                .copied()
                .collect();
            // Faces around the patch that leave no usable border cannot be compared: around a
            // patch that is all of an object but a few faces, they close its surface.
            match crate::region_context::boundary::resolve(
                ctx,
                &mut expanded,
                true,
                false,
                true,
                None,
                &budget,
            ) {
                Ok(_) => common.extend(expanded),
                Err(
                    problem @ Problem::Calculation(
                        Error::Timeout | Error::Cancelled | Error::Panicked,
                    ),
                ) => return Err(problem),
                Err(_) => {}
            }
        }
        // A trial that keeps a face without area cannot improve it, so it is not charged for its shape.
        common.retain(|&f| {
            let points: Vec<_> = ctx
                .corners(f)
                .iter()
                .map(|&v| ctx.point(v as usize))
                .collect();
            !crate::face_checks::collapsed(&points)
        });
        let variants = BorderRecoveries::new(
            &ctx.mesh.topology,
            faces.iter().copied().collect(),
            &ctx.flags.hidden.faces,
            budget.remaining(),
            true,
            original,
        )?;
        Ok(Self {
            context: ctx.shared(),
            slots,
            faces,
            constraints: crate::source_constraints::SourceConstraints::from_owned(
                ctx, maps, &budget,
            )?,
            original: original_faces,
            common,
            variants,
            odd,
            ring,
            adapt: false,
            adapt_due: false,
            unadapted: None,
            self_masks,
            fixed_hidden_image,
            images,
            face_images: HashMap::new(),
            tried_deltas: BTreeSet::new(),
            budget,
            incumbent: None,
            unprepared: None,
            selected_first: false,
            changes: true,
            walk: None,
            created: None,
        })
    }
}

use crate::fill_score::Rank;

/// Whether `faces` use more than one material slot.
fn mixed_faces(slots: &[i32], mut faces: impl Iterator<Item = usize>) -> bool {
    faces
        .next()
        .is_some_and(|first| faces.any(|f| slots[f] != slots[first]))
}

/// Refuse reflected images whose materials cannot match (`material_source::check_images`).
fn check_materials(
    ctx: &RegionContext,
    images: &[images::Image],
    slots: &[i32],
    maps: &[crate::region_context::AxisMap],
    budget: &Budget,
) -> Result<(), Problem> {
    let faces: Vec<_> = images
        .iter()
        .map(|crate::region_context::images::Image { faces, mask, .. }| {
            crate::material_source::MirroredFaces {
                faces: faces.as_slice(),
                mask: *mask,
            }
        })
        .collect();
    crate::material_source::check_images(ctx, &faces, slots, maps, budget).map(drop)
}

/// Whether a disk compares its layout families instead of running a single fit.
fn contested(options: &crate::recovery_disk::Options) -> bool {
    matches!(options.mode.as_str(), "ADAPTIVE" | "GRID")
}

/// Measure a finished trial over the neighborhood every trial of this search shares.
fn trial_quality(
    source: &RegionContext,
    common: &BTreeSet<usize>,
    context: &RegionContext,
    seconds: Option<f64>,
) -> Result<crate::result_quality::Quality, Problem> {
    let origin = context.origin.as_ref().ok_or(Error::Invalid(
        "Recovery trial has no source correspondence",
    ))?;
    if !std::sync::Arc::ptr_eq(&origin.source, &source.mesh.topology)
        || origin.faces.len() != source.flags.hidden.faces.len()
    {
        return Err(Error::Invalid("Recovery trial belongs to another source").into());
    }
    let mut scored: BTreeSet<_> = common
        .iter()
        .filter_map(|&f| origin.faces.get(f).kept())
        .collect();
    scored.extend(origin.created.iter().flatten().map(|&f| f as usize));
    super::quality::measure(context, scored.into_iter().collect(), seconds)
}

/// A Density fill's target face count and the count it made.
#[derive(Clone, Copy)]
pub(crate) struct DensityGoal {
    pub target: f64,
    pub made: usize,
}

fn density_rank(density: Option<DensityGoal>) -> Result<Option<DensityGoal>, Error> {
    if density.is_some_and(|DensityGoal { target, made }| {
        !target.is_finite() || target <= 0. || made == 0
    }) {
        return Err(Error::Invalid("Invalid border recovery density target"));
    }
    Ok(density)
}

pub fn accept(incumbent: &mut Option<Rank>, candidate: Rank) -> bool {
    if candidate.cost.is_finite()
        && incumbent.as_ref().is_none_or(|old| {
            candidate.fit < old.fit
                || candidate.fit == old.fit
                    && candidate.cost < old.cost - 1e-5 * old.cost.abs().max(1.)
        })
    {
        *incumbent = Some(candidate);
        true
    } else {
        false
    }
}

impl RecoverySearch {
    /// The quality of the faces a Density stop's fill created for the selected border,
    /// recorded as the stop's candidate.
    fn stop_quality(
        &self,
        finished: &mut crate::recovery_disk::Finished,
    ) -> Result<StopQuality, Problem> {
        let moved;
        let phase = if finished.moved.is_empty() {
            &finished.phase
        } else {
            moved = finished
                .phase
                .with_mesh(&finished.phase.mesh.updated(&finished.moved)?)?;
            &moved
        };
        let origin = phase.origin.as_ref().ok_or(Error::Invalid(
            "Recovery trial has no source correspondence",
        ))?;
        let selected = origin
            .created
            .iter()
            .zip(&finished.records)
            .filter(|(_, record)| record.selected);
        let mut created = selected.clone().flat_map(|(rows, _)| rows.iter().copied());
        let quality =
            super::quality::measure(phase, created.clone().map(|f| f as usize).collect(), None)?;
        let rank = Rank::measured(
            Default::default(),
            quality.measures(
                finished.status.surface.rank(),
                finished.status.surface.source_gap(),
                0,
            ),
            &self.budget,
        );
        let link = self.budget.journal.record(
            "density stop",
            phase.fill_geometry(&[], &mut created),
            &[],
            crate::candidate_audit::Score::ranked(rank)
                .term("path", quality.path_cost)
                .term("cells", quality.shape_cost)
                .term("exits", quality.exits as f64)
                .term("helical", quality.helical as f64)
                .term("considered", quality.considered as f64)
                .term("poles", quality.poles as f64),
            crate::recovery_disk::record_parents(&finished.records),
        );
        if let Some(record) = finished.records.first_mut() {
            record.layout.candidate = Some(link);
        }
        Ok(StopQuality {
            cost: rank.cost,
            exits: quality.exits,
            considered: quality.considered,
            poles: quality.poles,
            worst_cell: quality.worst_cell,
        })
    }
    /// Run the whole border search and return its finished winner (`disk::fill`).
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn solve(
        &mut self,
        mode: String,
        loops: Loops,
        coarseness: Coarseness,
        axes: Vec<usize>,
        layers: usize,
        move_boundary: bool,
        tangent: bool,
        density: Option<crate::density_inset::DensityRequest>,
        selected_first: bool,
        changes: bool,
        allow_tris: bool,
        alt_density: bool,
        adapt: bool,
        density_area: Option<f64>,
    ) -> Result<Solved, Fault> {
        if axes.iter().any(|&axis| axis >= 3) {
            return Err(Error::Invalid("Invalid mirror seam axis").into());
        }
        if density_area.is_some_and(|area| !area.is_finite() || area <= 0.) {
            return Err(Error::Invalid("Invalid density reference area").into());
        }
        // The family ranking divides by the Density target: a zero or nonfinite factor
        // would make every comparison false and leave the first arrival as the winner.
        if density.is_some_and(|DensityRequest { factor, .. }| !factor.is_finite() || factor <= 0.)
        {
            return Err(Error::Invalid("Invalid density request").into());
        }
        // Reflected images must carry matching materials before any border is searched; a
        // Density walk checks once for all of its targets (`browse`). A fixed odd rim at an
        // Alt Density target is refused by its own preparation instead.
        if self.walk.is_none()
            && let Some(slots) = &self.slots
        {
            let mixed = mixed_faces(slots, self.faces.iter().copied());
            let odd = self
                .images
                .first()
                .is_some_and(|image| image.ring.len() % 2 == 1);
            if !(odd && alt_density && (mixed || !adapt)) {
                report(check_materials(
                    &self.context,
                    &self.images,
                    slots,
                    &self.constraints.maps,
                    &self.budget,
                ))?;
            }
        }
        let mut options = crate::recovery_disk::Options {
            mode,
            loops,
            coarseness,
            axes,
            layers,
            move_boundary,
            tangent,
            density,
            border_offset: 0,
            walk: None,
            trial_factor: 1.,
            reference: if density.is_some() {
                crate::fill_options::Reference::Source
            } else {
                crate::fill_options::Reference::Border
            },
            inset: !alt_density,
            allow_tris,
            inset_grid_fallback: true,
        };
        let mut winner = None;
        // First Found keeps looking past a winner that publication would refuse.
        let mut usable = false;
        let mut limited = false;
        let mut assessed = 0;
        let mut refinement_seconds = 1.;
        // The refusal of the selected border, reported when no border produced a fill.
        let mut refusal = None;
        let mut rejected: Vec<CandidateRefusal> = Vec::new();
        let mut preparation_refusals: Vec<PreparationRefusal> = Vec::new();
        let mut trials = 0;
        // Every family each disk tried, with the face count of the ones that fitted.
        let mut tried = Vec::new();
        self.variants.short_rims = true;
        self.selected_first = selected_first;
        self.changes = changes;
        // Adaptation makes an odd rim even by taking in a face, for the quad interiors
        // that need an even rim. A Density request counts the face it takes in, as it
        // does for any border change.
        self.adapt = adapt
            && matches!(
                options.mode.as_str(),
                "ADAPTIVE" | "GRID" | "CONCENTRIC_GRID"
            );
        let crate::budget::Refinement {
            started: window,
            first_found: first,
        } = crate::budget::current_refinement();
        let exhaustive = window.is_none() && !first;
        let mut clean = false;
        let mut pending = std::collections::VecDeque::new();
        let mut queue_done = false;
        loop {
            // The fills a usable one ended are not candidates.
            if winner.is_some() && !changes || first && usable {
                pending.clear();
            }
            if pending.is_empty() {
                let adapting = self.adapt_due && winner.is_none();
                if queue_done || trials > 0 && !adapting && (!changes || first && usable) {
                    break;
                }
                if winner.is_some()
                    && !exhaustive
                    && clean
                    && assessed > 1
                    && crate::budget::refinement_left(refinement_seconds) == Some(0.)
                {
                    limited = true;
                    break;
                }
                // The selected border, its adaptation and the permitted border changes
                // are prepared and fitted together, each with the whole deadline.
                let mut batch = Vec::new();
                for _ in 0..rayon::current_num_threads() {
                    // Without border changes, the selected border and its adaptation are
                    // the whole queue: asking for more would enumerate every changed
                    // border only to discard it.
                    if trials > 0 && !changes && !self.adapt_due {
                        break;
                    }
                    let NextCandidate {
                        candidate,
                        adapted,
                        selected,
                    } = match self.next_candidate(&mut options, &mut preparation_refusals) {
                        Ok(Some(trial)) => trial,
                        Ok(None) => {
                            queue_done = true;
                            break;
                        }
                        Err(Problem::Calculation(Error::Timeout)) => {
                            limited = true;
                            queue_done = true;
                            break;
                        }
                        Err(error) => return Err(error.into()),
                    };
                    trials += 1;
                    batch.push(Queued {
                        candidate,
                        options: options.clone(),
                        adapted,
                        selected,
                    });
                }
                if batch.is_empty() {
                    break;
                }
                let (source, common, slots, maps) = (
                    &self.context,
                    &self.common,
                    &self.slots,
                    &self.constraints.maps,
                );
                let retry_density = self.walk.is_none();
                let (search, original) = (&*self, self.original.len());
                let run = |Queued {
                               candidate,
                               options,
                               adapted,
                               selected,
                           }: Queued,
                           trial_budget: &Budget| {
                    let prepared = search.prepare_disk(&candidate, &options, trial_budget);
                    let Candidate {
                        ring,
                        faces,
                        added,
                        preserved,
                        images,
                    } = candidate;
                    let border = border_kind(added, preserved, adapted);
                    let PreparedDisk {
                        rim,
                        disk,
                        included,
                        repaired,
                    } = match prepared {
                        Ok(prepared) => prepared,
                        Err(problem) => {
                            return Trial::Unprepared {
                                border,
                                selected,
                                problem,
                            };
                        }
                    };
                    let unchanged = added == 0 && preserved == 0 || adapted;
                    let offset = preserved as isize - added as isize;
                    let mut tried = Vec::new();
                    let mixed = slots.as_ref().is_some_and(|slots| {
                        faces
                            .windows(2)
                            .any(|pair| slots[pair[0]] != slots[pair[1]])
                    });
                    let contested = contested(&options);
                    let mut materials = None;
                    // Qualities measured for this trial's fills, by mesh and moved
                    // vertices: the contest measures the fill it returns, and so does
                    // the batch below. Holding each mesh keeps its address unique.
                    use crate::{recovery_disk::Finished, result_quality::Quality};
                    use std::sync::Arc;
                    /// A fill's measured quality, keyed by its mesh and moved vertices.
                    struct Scored {
                        mesh: Arc<Vec<f32>>,
                        moved: Vec<Position>,
                        quality: Quality,
                    }
                    let scores = std::sync::Mutex::new(Vec::<Scored>::new());
                    let scored_before = |scores: &std::sync::Mutex<Vec<Scored>>,
                                         fill: &Finished| {
                        scores
                            .lock()
                            .unwrap()
                            .iter()
                            .find(|scored| {
                                Arc::ptr_eq(&scored.mesh, &fill.phase.mesh.positions)
                                    && scored.moved == fill.moved
                            })
                            .map(|scored| scored.quality)
                    };
                    // Each trial is measured as the border search measures its winner.
                    let measure = |trial: &Finished| -> Result<Quality, Fault> {
                        if let Some(quality) = scored_before(&scores, trial) {
                            return Ok(quality);
                        }
                        let quality = report((|| {
                            if trial.moved.is_empty() {
                                return trial_quality(source, common, &trial.phase, None);
                            }
                            let moved = trial
                                .phase
                                .with_mesh(&trial.phase.mesh.updated(&trial.moved)?)?;
                            trial_quality(source, common, &moved, None)
                        })())?;
                        scores.lock().unwrap().push(Scored {
                            mesh: trial.phase.mesh.positions.clone(),
                            moved: trial.moved.clone(),
                            quality,
                        });
                        Ok(quality)
                    };
                    let fitted = if mixed {
                        let slots = slots.as_ref().unwrap();
                        crate::material_recovery::finish_materials(
                            &disk,
                            &images,
                            maps,
                            faces.iter().map(|&face| slots[face]).collect(),
                            &options,
                            allow_tris,
                            retry_density,
                            density_area,
                            &measure,
                            trial_budget,
                        )
                        .map(
                            |crate::material_recovery::MaterialFill {
                                 finished,
                                 slots,
                                 used,
                             }| {
                                materials = Some(Materials {
                                    slots,
                                    levels: used,
                                });
                                finished
                            },
                        )
                    } else if contested && !options.odd_density(ring.len()) {
                        use crate::recovery_disk::contest;
                        contest(
                            &disk,
                            &images,
                            maps,
                            &options,
                            density_area,
                            &measure,
                            &mut tried,
                            trial_budget,
                        )
                    } else {
                        crate::recovery_disk::finish(
                            disk,
                            images,
                            maps.clone(),
                            &options,
                            trial_budget,
                        )
                    };
                    // The fill is measured here, so a batch measures its fills together.
                    let measured = fitted.map(|mut finished| -> Result<Measured, Fault> {
                        super::finished::clear_folds(
                            rim.prepared.as_ref().unwrap_or(source),
                            &mut finished,
                            materials.as_ref().map(|materials| &materials.slots),
                            &options.axes,
                            trial_budget,
                        )?;
                        let moved = if finished.moved.is_empty() {
                            None
                        } else {
                            let mesh = finished.phase.mesh.updated(&finished.moved)?;
                            Some(finished.phase.with_mesh(&mesh)?)
                        };
                        let scored = moved.as_ref().unwrap_or(&finished.phase);
                        let refuse = |problem: Problem, measured, selected| {
                            Err(DensityRefusal {
                                error: Fault::from(problem),
                                measured,
                                selected,
                            })
                        };
                        let stats = (|| -> Result<Result<_, DensityRefusal>, Fault> {
                            let Some(DensityRequest { factor, scan }) = density else {
                                return Ok(Ok(None));
                            };
                            let origin = finished.phase.origin.as_ref().unwrap();
                            let created: Vec<_> = origin
                                .created
                                .iter()
                                .flatten()
                                .map(|&v| v as usize)
                                .collect();
                            let made = created.len() as isize + offset;
                            if made <= 0 {
                                return Ok(refuse(
                                    Problem::message("The trial produced no replacement faces."),
                                    None,
                                    false,
                                ));
                            }
                            let station = made as f64 / original as f64;
                            if crate::density_inset::density_distance(station, factor, scan)
                                .is_none()
                            {
                                return Ok(refuse(
                                    Problem::message(
                                        "The fitted density is outside the requested direction.",
                                    ),
                                    Some(DensityReached {
                                        reached: station,
                                        requested: factor,
                                    }),
                                    false,
                                ));
                            }
                            let before = rim.prepared.as_ref().unwrap_or(source);
                            let replaced = finished
                                .records
                                .iter()
                                .flat_map(|r| r.faces.iter().copied())
                                .collect::<Vec<_>>();
                            let minimum = finished
                                .records
                                .iter()
                                .map(|r| r.ring.len() / 2 - 1)
                                .sum::<usize>();
                            let sizes = |ctx: &RegionContext, faces: &[usize]| {
                                crate::density_inset::region_sizes(
                                    ctx,
                                    faces,
                                    &HashMap::new(),
                                    factor < 1.,
                                )
                            };
                            let sizes = crate::density_inset::SizeChange {
                                before: sizes(before, &replaced)?,
                                after: sizes(scored, &created)?,
                            };
                            Ok(Ok(Some(DensityStats {
                                sizes,
                                counts: crate::density_inset::FaceCounts {
                                    original,
                                    made: made as usize,
                                },
                                minimum: (minimum as isize + offset).max(0) as usize,
                            })))
                        })()?;
                        let assessed = match stats {
                            Ok(density) => Ok(Assessment {
                                density,
                                quality: match scored_before(&scores, &finished) {
                                    Some(quality) => quality,
                                    None => report(trial_quality(source, common, scored, None))?,
                                },
                            }),
                            Err(refusal) => Err(refusal),
                        };
                        Ok(Measured {
                            finished,
                            moved,
                            assessed,
                        })
                    });
                    Trial::Fitted(Box::new(Fitted {
                        measured,
                        rim,
                        counts: Footprint {
                            added,
                            preserved,
                            included,
                            repaired,
                        },
                        border,
                        unchanged,
                        materials,
                        tried,
                    }))
                };
                if batch.len() == 1 {
                    let only = batch.pop().unwrap();
                    pending.push_back(run(only, &self.budget));
                } else {
                    let run = &run;
                    let jobs: Vec<crate::budget::Job<'_, Trial>> = batch
                        .into_iter()
                        .map(|trial| {
                            Box::new(move |budget: &Budget| run(trial, budget))
                                as crate::budget::Job<'_, _>
                        })
                        .collect();
                    // Under Accept First Found, and when the selected border is the only
                    // one permitted, a usable fill ends the borders tried after it.
                    let settles = first || !changes;
                    pending.extend(crate::budget::in_order(
                        &self.budget,
                        jobs,
                        |trial: &Trial| (settles && trial.usable()).then_some(0.),
                    ));
                }
            }
            let Fitted {
                measured,
                rim,
                counts,
                border,
                unchanged,
                materials,
                tried: trial_history,
            } = match pending.pop_front().unwrap() {
                Trial::Fitted(fitted) => *fitted,
                Trial::Unprepared {
                    border,
                    selected,
                    problem,
                } => {
                    match &problem {
                        Problem::Calculation(Error::Timeout) => {
                            queue_done |= selected && self.selected_first && !changes;
                            limited = true;
                        }
                        problem if problem.is_solve() => {
                            if selected {
                                self.unprepared = Some(problem.clone());
                            }
                        }
                        _ => return Err(problem.into()),
                    }
                    preparation_refusals.push(PreparationRefusal {
                        border,
                        stage: "preparing the fill",
                        problem,
                    });
                    continue;
                }
            };
            tried.extend(trial_history);
            let Footprint {
                added,
                preserved,
                included,
                repaired,
            } = counts;
            let original = self.original.len();
            let finished = match measured {
                Ok(result) => result,
                Err(e) if e.skip_candidate() => {
                    let timed_out = e.timed_out();
                    if unchanged && !timed_out {
                        refusal = Some(Refusal::Rejected(rejected.len()));
                    }
                    rejected.push(CandidateRefusal {
                        border,
                        stage: "fitting the fill",
                        error: Fault::from(e),
                        measured: None,
                    });
                    limited |= timed_out;
                    continue;
                }
                Err(e) => return Err(e.into()),
            };
            let Measured {
                mut finished,
                moved,
                assessed: assessment,
            } = match finished {
                Ok(measured) => measured,
                // Another Density target ended this search, or the fill cannot be measured:
                // an earlier border's fill still stands.
                Err(error) if error.is_timeout() || error.is_solve() => {
                    let timed_out = error.is_timeout();
                    if unchanged && !timed_out {
                        refusal = Some(Refusal::Rejected(rejected.len()));
                    }
                    rejected.push(CandidateRefusal {
                        border,
                        stage: "measuring the fill",
                        error,
                        measured: None,
                    });
                    limited |= timed_out;
                    continue;
                }
                Err(error) => return Err(error),
            };
            let scored = moved.as_ref().unwrap_or(&finished.phase);
            let Assessment {
                density: density_stats,
                quality,
            } = match assessment {
                Ok(assessment) => assessment,
                Err(DensityRefusal {
                    error,
                    measured,
                    selected,
                }) => {
                    if selected {
                        refusal = Some(Refusal::Rejected(rejected.len()));
                    }
                    rejected.push(CandidateRefusal {
                        border,
                        stage: "measuring density",
                        error,
                        measured,
                    });
                    continue;
                }
            };
            assessed += 1;
            let target =
                density
                    .zip(density_stats)
                    .map(|(DensityRequest { factor, .. }, stats)| DensityGoal {
                        target: original as f64 * factor,
                        made: stats.counts.made,
                    });
            let goal = density_rank(target)?;
            let rank = Rank::measured(
                crate::fill_score::Request::density(goal.map(|g| g.target)),
                crate::fill_score::Measures {
                    faces: goal.map_or(quality.faces, |g| g.made),
                    ..quality.measures(
                        finished.status.surface.rank(),
                        finished.status.surface.source_gap(),
                        added + preserved,
                    )
                },
                &self.budget,
            );
            if crate::budget::tracing() {
                eprintln!(
                    "border candidate added={added} preserved={preserved} cost={} quality={quality:?}",
                    rank.cost
                );
            }
            let accepted = accept(&mut self.incumbent, rank);
            let evidence = crate::candidate_audit::Score::ranked(rank)
                .term("accepted", f64::from(accepted))
                .term("exits", quality.exits as f64)
                .term("helical", quality.helical as f64)
                .term("considered", quality.considered as f64)
                .term("poles", quality.poles as f64)
                .term("path", quality.path_cost)
                .term("cells", quality.shape_cost)
                .term("added", added as f64)
                .term("preserved", preserved as f64);
            let link = finished.evidence("border recovery", evidence, &self.budget, &[]);
            if accepted {
                if let Some(record) = finished.records.first_mut() {
                    record.layout.candidate = Some(link);
                }
                clean = rank.fit.clean();
                let distorted = scored
                    .origin
                    .as_ref()
                    .unwrap()
                    .created
                    .iter()
                    .flatten()
                    .any(|&face| crate::explore::distorted_face(&scored.mesh, face as usize));
                refinement_seconds = if distorted { 2. } else { 1. };
                usable = finished.status.surface.unfolded();
                winner = Some(Leader {
                    rim,
                    finished,
                    footprint: Footprint {
                        added,
                        preserved,
                        included,
                        repaired,
                    },
                    density: density_stats,
                    materials,
                });
            } else {
                rejected.push(CandidateRefusal {
                    border,
                    stage: "ranking fills",
                    error: Problem::message("Another layout ranked higher.").into(),
                    measured: None,
                });
            }
        }
        // A Density walk ranks its stops by the faces each fill created.
        self.created = match winner.as_mut().filter(|_| self.walk.is_some()) {
            Some(Leader { finished, .. }) => match report(self.stop_quality(finished)) {
                Ok(created) => Some(created),
                Err(error) if error.is_timeout() => {
                    limited = true;
                    None
                }
                Err(error) => return Err(error),
            },
            None => None,
        };
        let mut materials = None;
        let result = winner
            .map(|leader| -> Result<_, Error> {
                materials = leader.materials;
                let status = leader.finished.status;
                let winner = Winner {
                    prepared: leader.rim.prepared,
                    conformed: leader.rim.phase.aligned,
                    composition: crate::mesh_input::shared_composition(&leader.finished.phase)?,
                    moved: leader.finished.moved,
                    records: leader.finished.records,
                    footprint: leader.footprint,
                    status,
                    density: leader.density,
                };
                Ok(winner)
            })
            .transpose()?;
        if result.is_none()
            && refusal.is_none()
            && let Some(problem) = self.unprepared.take()
        {
            refusal = Some(Refusal::Own(problem.into()));
        }
        // Without Tris an odd rim that cannot be adapted has no fill: say why it cannot.
        if result.is_none()
            && !allow_tris
            && let Some(problem) = self.unadapted.take()
        {
            refusal = Some(Refusal::Own(problem.into()));
        }
        let tried = tried
            .into_iter()
            .map(|crate::recovery_disk::TriedFamily { family, faces }| {
                use crate::recovery_disk::Family;
                let name = match family {
                    Family::Rows => "rows",
                };
                FamilyTried {
                    family: name,
                    faces,
                }
            })
            .collect();
        rejected.extend(preparation_refusals.into_iter().map(
            |PreparationRefusal {
                 border,
                 stage,
                 problem: error,
             }| {
                CandidateRefusal {
                    border,
                    stage,
                    error: error.into(),
                    measured: None,
                }
            },
        ));
        Ok(Solved {
            winner: result,
            limited,
            assessed,
            refusal,
            tried,
            materials,
            rejected,
        })
    }
}

/// The search's best fill so far: its conformed rim, the fill, its footprint before
/// fitting, its Density statistics and a mixed-material fill's slots.
struct Leader {
    rim: ConformedRim,
    finished: crate::recovery_disk::Finished,
    footprint: Footprint,
    density: Option<DensityStats>,
    materials: Option<Materials>,
}

/// The stop a Density walk chose: its target and its fill.
#[derive(Debug, PartialEq)]
pub struct Chosen<T> {
    pub target: f64,
    pub fill: T,
}

/// A Density step: the stop it chose, whether the walk reached a known station, the
/// targets tried, the refusals met, whether a trial was time-limited, the fixed-border
/// density bound the trials established, whether the deadline ended it with nothing
/// chosen, and the candidates refused.
pub(crate) struct DensityWalk<T> {
    pub chosen: Option<Chosen<T>>,
    pub bounded: bool,
    pub tried: Vec<f64>,
    pub refusals: Vec<StopRefusal>,
    pub limited: bool,
    pub minimum: f64,
    pub expired: bool,
    pub rejected: Vec<CandidateRefusal>,
}

impl<T> DensityWalk<T> {
    pub(crate) fn map<U>(self, f: impl FnOnce(T) -> U) -> DensityWalk<U> {
        DensityWalk {
            chosen: self.chosen.map(|Chosen { target, fill }| Chosen {
                target,
                fill: f(fill),
            }),
            bounded: self.bounded,
            tried: self.tried,
            refusals: self.refusals,
            limited: self.limited,
            minimum: self.minimum,
            expired: self.expired,
            rejected: self.rejected,
        }
    }
}

/// The stop a Density walk chose, as Python receives it.
#[pyclass(frozen, get_all, module = "_analysis")]
pub(crate) struct ChosenStop {
    pub target: f64,
    pub fill: Py<PyAny>,
}

crate::py_errors::traversed!(ChosenStop: fill);

/// A Density step as Python receives it (`DensityWalk`).
#[pyclass(frozen, get_all, module = "_analysis")]
pub(crate) struct DensityStep {
    pub chosen: Option<Py<ChosenStop>>,
    pub bounded: bool,
    pub tried: Vec<f64>,
    pub refusals: Vec<StopRefusal>,
    pub limited: bool,
    pub minimum: f64,
    pub expired: bool,
    pub rejected: Vec<Py<RefusedCandidate>>,
}

#[pymethods]
impl DensityStep {
    /// See `py_errors::traversed`.
    fn __traverse__(&self, visit: pyo3::PyVisit<'_>) -> Result<(), pyo3::PyTraverseError> {
        visit.call(&self.chosen)?;
        self.rejected.iter().try_for_each(|row| visit.call(row))
    }
}

impl<'py, T> IntoPyObject<'py> for DensityWalk<T>
where
    T: IntoPyObject<'py>,
    PyErr: From<T::Error>,
{
    type Target = DensityStep;
    type Output = Bound<'py, DensityStep>;
    type Error = PyErr;

    fn into_pyobject(self, py: Python<'py>) -> pyo3::PyResult<Self::Output> {
        use pyo3::BoundObject;
        let chosen = self
            .chosen
            .map(|Chosen { target, fill }| -> pyo3::PyResult<_> {
                let fill = fill.into_pyobject(py)?.into_any().unbind();
                Py::new(py, ChosenStop { target, fill })
            })
            .transpose()?;
        let rejected = self
            .rejected
            .into_iter()
            .map(|row| Py::new(py, row.into_python(py)))
            .collect::<pyo3::PyResult<_>>()?;
        Bound::new(
            py,
            DensityStep {
                chosen,
                bounded: self.bounded,
                tried: self.tried,
                refusals: self.refusals,
                limited: self.limited,
                minimum: self.minimum,
                expired: self.expired,
                rejected,
            },
        )
    }
}

pub(crate) type Browsed = DensityWalk<Solved>;

/// A stop the walk holds for its target, with its fill.
pub struct Held<T> {
    pub target: f64,
    pub stop: crate::density_inset::Stop,
    pub fill: T,
}

/// A directional fill kept until the ordinary station search ends: its density's distance
/// from the station, its target and its fill.
pub struct Reserved<T> {
    pub distance: f64,
    pub target: f64,
    pub fill: T,
}

/// A target's search, the quality of its created faces, whether its budget ran out and the
/// attempt that planned it.
struct Searched {
    solved: Solved,
    created: Option<StopQuality>,
    expired: bool,
    attempt: usize,
}

/// Run one density interval's targets together, each as a whole search on its own
/// coordinator thread, as the fill contest runs its families; their inner jobs share one
/// Rayon pool. Every target gets the whole remaining budget.
///
/// `window` gives a result's refinement window when it could be the walk's stop, and none
/// under Exhaust, which schedules no refinement; the
/// targets still running then get that window, as a fill's first usable candidate gives
/// the families still running. `merge` scores results on this thread in preference order,
/// so which search finishes first never decides the stop. Once the first target is
/// scored, each target it makes unnecessary (`needed`) is cancelled and has no result.
/// A search cut short before the deadline by the window is an unfinished trial rather
/// than a timeout.
fn concurrent_trials<R: Send>(
    deadline: &Budget,
    targets: &[f64],
    needed: &crate::density_inset::Needed<'_>,
    run: &(dyn Fn(f64, Budget) -> Result<R, Fault> + Sync),
    window: impl Fn(&R) -> Option<f64>,
    mut merge: impl FnMut(usize, R) -> Result<Probe, Fault>,
) -> Vec<Option<Result<Probe, Fault>>> {
    let stop = deadline.nested_stop();
    let shared = deadline.clone().with_stop(&stop);
    let own: Vec<_> = targets.iter().map(|_| shared.nested_stop()).collect();
    // A target's search refines nothing itself: `window` limits the targets instead.
    let refinement = crate::budget::Refinement {
        started: None,
        first_found: crate::budget::first_found(),
    };
    let trace = crate::budget::tracing();
    let started = std::time::Instant::now();
    let mut arrived: Vec<Option<Result<R, Fault>>> = targets.iter().map(|_| None).collect();
    let mut trials: Vec<Option<Result<Probe, Fault>>> = Vec::new();
    std::thread::scope(|scope| {
        let (send, receive) = std::sync::mpsc::channel();
        // A panic while scoring ends the targets still running before the scope joins them.
        let _cancel = crate::budget::CancelOnPanic(stop.clone());
        for (index, &target) in targets.iter().enumerate() {
            let send = send.clone();
            let stop = own[index].clone();
            let mut budget = shared.clone().with_stop(&stop);
            budget.journal.probe = Some(target);
            scope.spawn(move || {
                let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                    crate::budget::with_search_stop(stop, || {
                        crate::budget::with_surface_fit(&budget.clone(), || {
                            crate::budget::with_refinement(refinement, || run(target, budget))
                        })
                    })
                }))
                .unwrap_or_else(|_| Err(Error::Panicked.into()));
                let _ = send.send((index, result));
            });
        }
        drop(send);
        while let Ok((index, result)) = receive.recv() {
            let scored = result.as_ref().ok().and_then(&window);
            if trace {
                eprintln!(
                    "density target={} elapsed_ms={:.3} finished={} fits={}",
                    targets[index],
                    started.elapsed().as_secs_f64() * 1000.,
                    result.is_ok(),
                    scored.is_some()
                );
            }
            if let Some(seconds) = scored {
                stop.shorten(seconds);
            }
            arrived[index] = Some(result);
            while trials.len() < targets.len() {
                let index = trials.len();
                let wanted = index == 0
                    || trials[0]
                        .as_ref()
                        .is_some_and(|anchor| needed(index, anchor));
                if !wanted {
                    trials.push(None);
                    continue;
                }
                let Some(result) = arrived[index].take() else {
                    break;
                };
                let trial = match result {
                    Ok(result) => merge(index, result),
                    Err(error) if !deadline.expired() && error.is_timeout() => Ok(Probe {
                        stop: None,
                        finished: false,
                        minimum: 0.,
                    }),
                    Err(error) => Err(error),
                };
                if index == 0 {
                    for (later, stop) in own.iter().enumerate().skip(1) {
                        if !needed(later, &trial) {
                            stop.cancel();
                        }
                    }
                }
                trials.push(Some(trial));
            }
        }
    });
    trials
}

/// How each disk is planned.
pub(crate) struct FillPlan {
    pub mode: String,
    pub loops: Loops,
    pub coarseness: Coarseness,
}

/// How a fill is finished and searched.
pub(crate) struct FillFinish {
    /// Seam axes.
    pub axes: Vec<usize>,
    /// Surrounding layers.
    pub layers: usize,
    /// Relax Boundary.
    pub move_boundary: bool,
    /// Tangent surroundings.
    pub tangent: bool,
    /// Border changes.
    pub changes: bool,
    /// Allow Tris.
    pub allow_tris: bool,
}

/// One mirror image a Density step may plan a target from: the context with its whole
/// regions selected, its region faces and regions, and whether the user selected it.
pub(crate) struct Attempt<'a> {
    pub context: &'a RegionContext,
    pub faces: BTreeSet<usize>,
    pub regions: Vec<crate::region_context::route::Region>,
    pub selected: bool,
}

/// A Density step's search with the index of the attempt that planned it.
pub(crate) struct Attempted {
    pub solved: Solved,
    pub attempt: usize,
}

/// `Browsed` with the index of the attempt that planned the chosen stop.
pub(crate) type Walked = DensityWalk<Attempted>;

/// One Denser or Looser step: walk the density intervals from `station`, run a whole
/// fill search at each target the walk asks for, score its created faces and return the
/// search of the stop the walk settles on.
///
/// Each target gets a new search without the ordinary refinement window and the whole
/// remaining budget. A refusal finishes that target. The fixed-border bound holds only while every trial keeps
/// the selected border (`fixed_border`).
///
/// Each target plans from `attempts` in their order, as an ordinary fill tries its mirror
/// images (`disk::fill`): the first image that fills supplies the target's search, and
/// when none does, the selected image's refusal does. The first attempt's faces decide
/// the step's own counts.
#[allow(clippy::too_many_arguments)]
pub(crate) fn browse(
    ctx: &RegionContext,
    interrupted: &mut crate::density_inset::Interruption<'_>,
    browser: &mut crate::density_inset::DensityBrowser,
    attempts: &[Attempt<'_>],
    maps: crate::source_constraints::Maps,
    slots: Option<Vec<i32>>,
    crate::density_inset::WalkRequest {
        station,
        direction,
        known,
    }: crate::density_inset::WalkRequest,
    crate::band_recovery::DensityFloor {
        fixed_border,
        floor,
    }: crate::band_recovery::DensityFloor,
    seconds: Option<f64>,
    plan: FillPlan,
    finish: FillFinish,
    adapt: bool,
    density_area: Option<f64>,
    fixed_hidden_join: bool,
) -> Result<Walked, Halt> {
    let FillPlan {
        mode,
        loops,
        coarseness,
    } = plan;
    let (faces, regions) = (&attempts[0].faces, &attempts[0].regions);
    let FillFinish {
        axes,
        layers,
        move_boundary,
        tangent,
        changes,
        allow_tris,
    } = finish;
    let mut deadline = Budget::start(seconds);
    // Browsing compares projected station layouts.
    deadline.project_rows = true;
    // One check of the reflected images' materials covers every target. A hidden join
    // has no mirror images.
    if let Some(slots) = &slots
        && !fixed_hidden_join
    {
        let found = images::replacement(ctx, regions.clone(), &maps, &deadline)?;
        check_materials(ctx, &found, slots, &maps, &deadline)?;
    }
    let mut tried = Vec::new();
    let mut refusals = Vec::new();
    let mut candidates = Vec::new();
    let mut limited = false;
    let mut minimum = 0f64;
    let mut offers: Vec<Held<Attempted>> = Vec::new();
    let mut reserve = None;
    let carried = std::cell::Cell::new(None);
    let mut interval = (0., 0.);
    let refused = |solved: &Solved| {
        let Some(winner) = &solved.winner else {
            return Ok(None);
        };
        stop_refusal(
            winner.composition.context_ref(),
            &winner.moved,
            winner.density.map(|density| density.sizes),
            winner
                .density
                .map(|density| density.counts)
                .unwrap_or_default(),
            density_area,
        )
    };
    // Finishing repairs a fold or refuses it, and publishes a miss of the Surface Fit Target.
    // The walk ranks both after every other stop, with one that nothing measured in time: it
    // passes them by and keeps the nearest as a last resort.
    let doubt = |solved: &Solved| {
        solved
            .winner
            .as_ref()
            .and_then(|winner| doubtful(winner.status.surface))
    };
    let mut doubted = Doubted::default();
    let movable_interfaces = slots.as_ref().is_some_and(|slots| {
        faces.first().is_some_and(|&first| {
            faces
                .iter()
                .any(|&face| slots.get(face) != slots.get(first))
        })
    });
    let adjacent = if movable_interfaces {
        let slots = slots.as_ref().unwrap();
        let rows: Vec<Vec<_>> = faces
            .iter()
            .map(|&f| ctx.corners(f).iter().map(|&v| v as usize).collect())
            .collect();
        let labels: Vec<_> = faces.iter().map(|&f| slots[f]).collect();
        let parity = crate::material_domains::domain_loops(&rows, &labels, &deadline)?
            .iter()
            .any(|domain| domain.loops.iter().map(Vec::len).sum::<usize>() % 2 == 1);
        let count = faces.len() as f64;
        let next = direction.next_count((station * count).round()) / count;
        (parity
            && next > floor
            && known.is_none_or(|known| {
                crate::density_inset::density_distance(known, next, direction).is_some()
            }))
        .then_some(next)
    } else {
        None
    };
    let attempt =
        |index: usize, target: f64, budget: Budget, bounds: [f64; 2]| -> Result<Searched, Fault> {
            let planned = &attempts[index];
            let mut search = report(RecoverySearch::new(
                planned.context,
                planned.faces.clone(),
                planned.regions.clone(),
                maps.clone(),
                budget.clone(),
                true,
                slots.clone(),
                fixed_hidden_join,
            ))?;
            // Give the next all-quad count a direct trial. The other targets
            // still offer triangles when the request permits them.
            let exact_quad_step = adjacent == Some(target)
                && regions.first().is_some_and(
                    |crate::region_context::route::Region { ring, .. }| {
                        ring.len().is_multiple_of(2)
                    },
                );
            search.walk = Some(crate::recovery_disk::Walk {
                origin: station,
                direction,
                bounds,
            });
            let solved = search.solve(
                mode.clone(),
                loops,
                coarseness,
                axes.clone(),
                layers,
                move_boundary,
                tangent,
                Some(DensityRequest {
                    factor: target,
                    scan: crate::density_inset::Scan::Exact,
                }),
                true,
                changes,
                allow_tris && !exact_quad_step,
                false,
                adapt,
                density_area,
            )?;
            Ok(Searched {
                solved,
                created: search.created,
                expired: budget.expired(),
                attempt: index,
            })
        };
    let run = |target: f64, budget: Budget, bounds: [f64; 2]| -> Result<Searched, Fault> {
        if attempts.len() == 1 {
            return attempt(0, target, budget, bounds);
        }
        let mut chosen = None;
        for (index, planned) in attempts.iter().enumerate() {
            let searched = attempt(index, target, budget.clone(), bounds);
            match disk::next_image(
                searched.as_ref().map(|searched| &searched.solved),
                planned.selected,
                changes,
                &budget,
            ) {
                disk::Next::Take => return searched,
                disk::Next::Keep => chosen = Some(searched),
                disk::Next::Skip => (),
            }
        }
        chosen.expect("the selected image is always attempted")
    };
    // Faces made per replaced face by a target's winner, when it has created faces.
    let fitted = |searched: &Searched| {
        let solved = &searched.solved;
        if !matches!(refused(solved), Ok(None)) || doubt(solved).is_some() {
            return None;
        }
        let counts = solved.winner.as_ref()?.density?.counts;
        (searched.created.is_some() && counts.original != 0)
            .then(|| counts.made as f64 / counts.original as f64)
    };
    let mut assess = |target: f64,
                      lo: f64,
                      hi: f64,
                      Searched {
                          solved,
                          created,
                          expired,
                          attempt: index,
                      }: Searched|
     -> Result<Probe, Fault> {
        tried.push(target);
        if interval != (lo, hi) {
            offers.clear();
            interval = (lo, hi);
        }
        let cut = solved.limited
            || solved
                .winner
                .as_ref()
                .is_some_and(|winner| winner.status.limited);
        // Another target's fit ended this search's refinement window: it is unfinished,
        // but the request's time did not run out.
        let windowed = expired && !deadline.expired();
        let Some(counts) = solved.winner.as_ref().map(|winner| winner.density) else {
            if windowed {
                return Ok(Probe {
                    stop: None,
                    finished: false,
                    minimum,
                });
            }
            if let Some(error) = solved.refusal() {
                refusals.push(StopRefusal::read(error));
            }
            for CandidateRefusal { error, .. } in &solved.rejected {
                if !error.is_timeout() {
                    refusals.push(StopRefusal::read(error));
                }
            }
            let no_rejections = solved.rejected.is_empty();
            candidates.extend(solved.rejected);
            if expired || solved.refusal.is_some() && solved.limited && changes {
                return Err(Error::Timeout.into());
            }
            if solved.refusal.is_none() && no_rejections {
                refusals.push(StopRefusal::message(
                    "Topopatch found no usable fill for the borders it tried.",
                ));
            }
            if fixed_border {
                minimum = minimum.max(floor);
            }
            return Ok(Probe {
                stop: None,
                finished: true,
                minimum,
            });
        };
        limited |= cut && !windowed;
        let (Some(density), Some(quality)) = (counts, created) else {
            return Ok(Probe {
                stop: None,
                finished: !cut,
                minimum,
            });
        };
        let crate::density_inset::FaceCounts { original, made } = density.counts;
        if original == 0 {
            return Ok(Probe {
                stop: None,
                finished: !cut,
                minimum,
            });
        }
        if fixed_border {
            minimum = (density.minimum as f64 / original as f64).max(floor);
        }
        if let Some(refusal) = refused(&solved)? {
            refusals.push(refusal);
            return Ok(Probe {
                stop: None,
                finished: !cut,
                minimum,
            });
        }
        let fitted = made as f64 / original as f64;
        if let Some(doubt) = doubt(&solved) {
            let surface = solved
                .winner
                .as_ref()
                .map_or(SurfaceFit::Unmeasured, |winner| winner.status.surface);
            refusals.push(doubt);
            retain_directional(
                doubted.of(surface),
                target,
                Attempted {
                    solved,
                    attempt: index,
                },
                fitted,
                station,
                direction,
                known,
            );
            return Ok(Probe {
                stop: None,
                finished: !cut,
                minimum,
            });
        }
        let score = quality.stop(fitted);
        if !(lo <= fitted && fitted < hi) {
            refusals.push(outside_density_interval(target, fitted, lo, hi));
            if retain_directional(
                &mut reserve,
                target,
                Attempted {
                    solved,
                    attempt: index,
                },
                fitted,
                station,
                direction,
                known,
            ) {
                carried.set(Some(Offer {
                    stop: score,
                    target,
                }));
            }
            return Ok(Probe {
                stop: None,
                finished: false,
                minimum,
            });
        }
        offers.push(Held {
            target,
            stop: score,
            fill: Attempted {
                solved,
                attempt: index,
            },
        });
        Ok(Probe {
            stop: Some(score),
            finished: !cut,
            minimum,
        })
    };
    // Exhaust schedules no refinement: every target runs to its end or the deadline.
    let refines = crate::budget::current_refinement().started.is_some();
    let mut trial = |targets: &[f64], lo: f64, hi: f64, needed: &crate::density_inset::Needed| {
        let window = |searched: &Searched| {
            let fits = fitted(searched).is_some_and(|fitted| {
                lo <= fitted
                    && fitted < hi
                    && crate::density_inset::density_distance(fitted, station, direction).is_some()
            });
            fits.then(|| {
                crate::budget::refinement_window(
                    searched.created.map_or(0., |quality| quality.worst_cell),
                )
            })
            .filter(|_| refines)
        };
        concurrent_trials(
            &deadline,
            targets,
            needed,
            &|t, b| run(t, b, [lo, hi]),
            window,
            |index, searched| assess(targets[index], lo, hi, searched),
        )
    };
    let WalkEnd {
        target,
        bounded,
        timed_out,
    } = match browser.walk_owned(
        interrupted,
        station,
        direction,
        known,
        movable_interfaces,
        adjacent,
        &carried,
        &mut trial,
    ) {
        Ok(result) => result,
        Err(Halt::Failed(error)) if error.is_timeout() => {
            let chosen = deadline_stop(&mut offers, reserve, station, direction, known)
                .or_else(|| doubted.chosen());
            let expired = chosen.is_none();
            return Ok(DensityWalk {
                chosen,
                bounded: false,
                tried,
                refusals,
                limited: true,
                minimum,
                expired,
                rejected: candidates,
            });
        }
        Err(error) => return Err(error),
    };
    let chosen = walked_stop(&mut offers, reserve, target, bounded)
        .or_else(|| (!bounded).then(|| doubted.chosen()).flatten());
    Ok(DensityWalk {
        chosen,
        bounded,
        tried,
        refusals,
        limited: limited || timed_out,
        minimum,
        expired: false,
        rejected: candidates,
    })
}

/// Why publication would refuse a Density stop: it concentrates its extra faces. `unit_area`
/// is given for Adaptive Density, which alone has the rule. A fold is not a refusal here:
/// finishing repairs it first.
fn stop_refusal(
    phase: &RegionContext,
    moved: &[crate::Position],
    sizes: Option<crate::density_inset::SizeChange>,
    counts: crate::density_inset::FaceCounts,
    unit_area: Option<f64>,
) -> Result<Option<StopRefusal>, Error> {
    if let Some((sizes, area)) = sizes.zip(unit_area)
        && super::finished::concentrates(phase, moved, counts, sizes, area)?
    {
        return Ok(Some(StopRefusal::message(super::finished::CONCENTRATED)));
    }
    Ok(None)
}

fn outside_density_interval(target: f64, fitted: f64, lo: f64, hi: f64) -> StopRefusal {
    StopRefusal {
        diagnostic: Some(format!(
            "A {target:.4e}× target produced {fitted:.4e}×. The preferred interval was {lo:.4e}× to {hi:.4e}×."
        )),
        ..StopRefusal::message("A trial fitted outside the density range being searched.")
    }
}

/// Keep the nearest completed directional fill until the ordinary station search ends.
pub fn retain_directional<T>(
    reserve: &mut Option<Reserved<T>>,
    target: f64,
    fill: T,
    fitted: f64,
    station: f64,
    direction: crate::density_inset::Direction,
    known: Option<f64>,
) -> bool {
    if let Some(distance) = crate::density_inset::density_distance(fitted, station, direction)
        && known
            .is_none_or(|k| crate::density_inset::density_distance(k, fitted, direction).is_some())
        && reserve.as_ref().is_none_or(|old| distance < old.distance)
    {
        *reserve = Some(Reserved {
            distance,
            target,
            fill,
        });
        return true;
    }
    false
}

/// Rank only completed, directional results that move toward the next unknown station.
pub fn completed_stop<T>(
    offers: &[Held<T>],
    station: f64,
    direction: crate::density_inset::Direction,
    known: Option<f64>,
) -> Option<usize> {
    let (indices, scores): (Vec<_>, Vec<_>) = offers
        .iter()
        .enumerate()
        .filter_map(|(index, held)| {
            let distance = crate::density_inset::density_distance;
            let density = held.stop.density;
            (distance(density, station, direction).is_some()
                && known.is_none_or(|known| distance(known, density, direction).is_some()))
            .then_some((index, held.stop))
        })
        .unzip();
    crate::density_inset::density_stop(&scores, station, direction).map(|index| indices[index])
}

/// At a deadline, the best completed directional offer, else the nearest directional miss.
pub fn deadline_stop<T>(
    offers: &mut Vec<Held<T>>,
    reserve: Option<Reserved<T>>,
    station: f64,
    direction: crate::density_inset::Direction,
    known: Option<f64>,
) -> Option<Chosen<T>> {
    let winner = completed_stop(offers, station, direction, known)
        .map(|index| offers.swap_remove(index))
        .map(Held::chosen)
        .or_else(|| reserve.map(Reserved::chosen));
    if let Some(chosen) = &winner {
        crate::candidate_audit::current()
            .decision("deadline stop", [Part::new("target", chosen.target)]);
    }
    winner
}

const UNCONFIRMED: &str = "The trial could not confirm the Surface Fit Target.";

/// Why a stop that publication may still accept ranks after every other: it folds, nothing
/// measured whether it does, or it misses the Surface Fit Target. Accept First Found takes a
/// miss like any other stop.
fn doubtful(surface: SurfaceFit) -> Option<StopRefusal> {
    if surface == SurfaceFit::Unmeasured {
        return Some(StopRefusal::message(UNCONFIRMED));
    }
    if !surface.unfolded() {
        return Some(StopRefusal::message(crate::face_checks::FOLDED_FILL));
    }
    let super::finished::GapExcess { gap, target } =
        surface.miss().filter(|_| !crate::budget::first_found())?;
    Some(StopRefusal {
        diagnostic: Some(format!(
            "Surface gap {gap:.4e}, target {target:.4e} mesh units."
        )),
        ..StopRefusal::message("A trial exceeded the Surface Fit Target.")
    })
}

/// The nearest doubtful stops of a walk, for when it chooses nothing else.
struct Doubted<T> {
    /// It only misses the Surface Fit Target, so finishing publishes it.
    missed: Option<Reserved<T>>,
    /// Finishing measures it, and repairs a fold or refuses it.
    folded: Option<Reserved<T>>,
}

impl<T> Default for Doubted<T> {
    fn default() -> Self {
        Self {
            missed: None,
            folded: None,
        }
    }
}

impl<T> Doubted<T> {
    fn of(&mut self, surface: SurfaceFit) -> &mut Option<Reserved<T>> {
        if surface.unfolded() {
            &mut self.missed
        } else {
            &mut self.folded
        }
    }

    fn chosen(self) -> Option<Chosen<T>> {
        let chosen = self.missed.or(self.folded)?.chosen();
        crate::candidate_audit::current()
            .decision("last resort stop", [Part::new("target", chosen.target)]);
        Some(chosen)
    }
}

/// The latest offer at the walk's target (a target whose earlier fill no longer counts is
/// filled again), else the nearest directional miss when no known
/// station bounded the walk.
pub fn walked_stop<T>(
    offers: &mut Vec<Held<T>>,
    reserve: Option<Reserved<T>>,
    target: Option<f64>,
    bounded: bool,
) -> Option<Chosen<T>> {
    target
        .and_then(|target| offers.iter().rposition(|held| held.target == target))
        .map(|index| offers.swap_remove(index))
        .map(Held::chosen)
        .or_else(|| {
            (!bounded).then_some(reserve).flatten().map(|reserved| {
                crate::candidate_audit::current()
                    .decision("reserve stop", [Part::new("target", reserved.target)]);
                reserved.chosen()
            })
        })
}

impl<T> Held<T> {
    fn chosen(self) -> Chosen<T> {
        Chosen {
            target: self.target,
            fill: self.fill,
        }
    }
}

impl<T> Reserved<T> {
    pub fn chosen(self) -> Chosen<T> {
        Chosen {
            target: self.target,
            fill: self.fill,
        }
    }
}
/// A Density step on a band, with the band fill of the stop it chose.
pub(crate) type BandBrowsed = DensityWalk<crate::band_recovery::BandFill>;

/// A band target's fill or refusal, the count and quality of its created faces, and whether
/// its budget ran out.
struct Banded {
    finished: Result<crate::band_recovery::BandFinished, Fault>,
    quality: Option<CreatedQuality>,
    expired: bool,
}

/// How many faces a band fill created, and their quality.
#[derive(Clone, Copy)]
struct CreatedQuality {
    created: usize,
    quality: StopQuality,
}

/// One Denser or Looser step on a two-rim band: walk the density intervals from
/// `station`, fill the band at each target the walk asks for, score its created faces
/// and return the fill of the stop the walk settles on.
///
/// Mirrored bands of different face counts share one count target (`images`: the total
/// and the first band's count times the number of bands).
#[allow(clippy::too_many_arguments)]
pub(crate) fn browse_band(
    ctx: &RegionContext,
    interrupted: &mut crate::density_inset::Interruption<'_>,
    browser: &mut crate::density_inset::DensityBrowser,
    band: super::route::Band,
    copies: Vec<super::route::BandCopy>,
    initial: Vec<crate::Position>,
    masks: Vec<u8>,
    axes: Vec<usize>,
    allow_tris: bool,
    layers: usize,
    move_boundary: bool,
    tangent: bool,
    maps: crate::source_constraints::Maps,
    crate::density_inset::WalkRequest {
        station,
        direction,
        known,
    }: crate::density_inset::WalkRequest,
    crate::band_recovery::DensityFloor {
        fixed_border,
        floor,
    }: crate::band_recovery::DensityFloor,
    images: Option<crate::density_inset::ImageCounts>,
    density_area: Option<f64>,
    style: &crate::band_recovery::BandStyle,
    seconds: Option<f64>,
) -> Result<BandBrowsed, Halt> {
    let deadline = Budget::start(seconds);
    let rim: usize = band.rims.iter().map(Vec::len).sum();
    let mut tried = Vec::new();
    let mut refusals = Vec::new();
    let mut rejected = Vec::new();
    let mut minimum = 0f64;
    let mut offers = Vec::new();
    let mut reserve = None;
    let carried = std::cell::Cell::new(None);
    let mut interval = (0., 0.);
    let mut limited = false;
    let run = |target: f64, budget: Budget, bounds: [f64; 2]| -> Result<Banded, Fault> {
        let density = images.map_or(target, |images| {
            (crate::density_inset::target_count(images.total, target, Scan::Exact)
                / images.repeated as f64)
                .max(1e-12)
        });
        let mut finished = match crate::band_recovery::band_finished(
            ctx,
            band.clone(),
            copies.clone(),
            initial.clone(),
            masks.clone(),
            crate::fill_options::FaceTarget {
                interval: Some(bounds),
                ..crate::fill_options::FaceTarget::source(density)
            },
            crate::fill_options::Coarseness::Level(crate::fill_options::Level::Spacing(1)),
            axes.clone(),
            allow_tris,
            true,
            Scan::Exact,
            false,
            layers,
            move_boundary,
            tangent,
            maps.clone(),
            Some(crate::band_recovery::DensityMeasure {
                fine_end: target < 1.,
            }),
            style,
            &budget,
        ) {
            Ok(finished) => finished,
            // A refusal is a finished answer for this target.
            Err(e) if e.is_solve() => {
                return Ok(Banded {
                    finished: Err(e),
                    quality: None,
                    expired: budget.expired(),
                });
            }
            Err(e) => return Err(e),
        };
        let source_gap = finished.surface.source_gap();
        let crate::band_recovery::BandFinished {
            phase,
            moved,
            records,
            ..
        } = &mut finished;
        let phase = &*phase;
        let created: Vec<_> = phase
            .origin
            .as_ref()
            .unwrap()
            .created
            .iter()
            .flatten()
            .map(|&face| face as usize)
            .collect();
        let quality = if records.iter().all(|record| record.faces.is_empty()) {
            None
        } else {
            let updated;
            let scored = if moved.is_empty() {
                phase
            } else {
                updated = phase.with_mesh(&phase.mesh.updated(moved)?)?;
                &updated
            };
            let quality = report(super::quality::measure(scored, created.clone(), None))?;
            let rank = Rank::measured(
                Default::default(),
                quality.measures(Default::default(), source_gap, 0),
                &budget,
            );
            let evidence = crate::candidate_audit::Score::ranked(rank)
                .term("considered", quality.considered as f64)
                .term("exits", quality.exits as f64)
                .term("helical", quality.helical as f64)
                .term("poles", quality.poles as f64)
                .term("path", quality.path_cost)
                .term("cells", quality.shape_cost);
            let link = crate::recovery_disk::record_composition(
                &budget.journal,
                phase,
                moved,
                records,
                "band density stop",
                evidence,
                &[],
            );
            if let Some(record) = records.first_mut() {
                record.layout.candidate = Some(link);
            }
            Some(CreatedQuality {
                created: created.len(),
                quality: StopQuality {
                    cost: rank.cost,
                    exits: quality.exits,
                    considered: quality.considered,
                    poles: quality.poles,
                    worst_cell: quality.worst_cell,
                },
            })
        };
        Ok(Banded {
            finished: Ok(finished),
            quality,
            expired: budget.expired(),
        })
    };
    let replaced = |records: &[crate::recovery_disk::Record]| {
        records
            .iter()
            .map(|record| record.faces.len())
            .sum::<usize>()
    };
    let refused = |finished: &crate::band_recovery::BandFinished, created: usize| {
        stop_refusal(
            &finished.phase,
            &finished.moved,
            finished.sizes,
            crate::density_inset::FaceCounts {
                original: replaced(&finished.records),
                made: created,
            },
            density_area,
        )
    };
    // As in `browse`: a doubtful stop ranks after every other.
    let mut doubted = Doubted::default();
    let mut assess = |target: f64,
                      lo: f64,
                      hi: f64,
                      Banded {
                          finished,
                          quality,
                          expired,
                      }: Banded|
     -> Result<Probe, Fault> {
        tried.push(target);
        if interval != (lo, hi) {
            offers.clear();
            interval = (lo, hi);
        }
        let finished = match finished {
            Ok(finished) => finished,
            Err(e) => {
                refusals.push(StopRefusal::read(&e));
                rejected.push(CandidateRefusal {
                    border: "selected",
                    stage: "fitting a density target",
                    error: e,
                    measured: None,
                });
                if fixed_border {
                    minimum = minimum.max(floor);
                }
                return Ok(Probe {
                    stop: None,
                    finished: true,
                    minimum,
                });
            }
        };
        // Another target's fit ended this fill's refinement window.
        let cut = finished.limited;
        limited |= cut && !(expired && !deadline.expired());
        let Some(CreatedQuality { created, quality }) = quality else {
            return Ok(Probe {
                stop: None,
                finished: !cut,
                minimum,
            });
        };
        let refusal = refused(&finished, created)?;
        let records = &finished.records;
        let original = replaced(records);
        if fixed_border {
            // Annular Euler characteristic is zero: one more face per annulus than the
            // disk bound, plus one for odd total rim parity.
            let least: usize = records
                .iter()
                .map(|record| record.ring.len() / 2 - 1)
                .sum::<usize>()
                + (1 + rim % 2) * records.len();
            minimum = (least as f64 / original as f64).max(floor);
        }
        if let Some(refusal) = refusal {
            refusals.push(refusal);
            return Ok(Probe {
                stop: None,
                finished: !cut,
                minimum,
            });
        }
        let fitted = created as f64 / original as f64;
        let score = quality.stop(fitted);
        let surface = finished.surface;
        let doubt = doubtful(surface);
        let fill = finished.exported()?;
        if let Some(doubt) = doubt {
            refusals.push(doubt);
            retain_directional(
                doubted.of(surface),
                target,
                fill,
                fitted,
                station,
                direction,
                known,
            );
            return Ok(Probe {
                stop: None,
                finished: !cut,
                minimum,
            });
        }
        if !(lo <= fitted && fitted < hi) {
            refusals.push(outside_density_interval(target, fitted, lo, hi));
            if retain_directional(
                &mut reserve,
                target,
                fill,
                fitted,
                station,
                direction,
                known,
            ) {
                carried.set(Some(Offer {
                    stop: score,
                    target,
                }));
            }
            return Ok(Probe {
                stop: None,
                finished: false,
                minimum,
            });
        }
        offers.push(Held {
            target,
            stop: score,
            fill,
        });
        Ok(Probe {
            stop: Some(score),
            finished: !cut,
            minimum,
        })
    };
    // Exhaust schedules no refinement: every target runs to its end or the deadline.
    let refines = crate::budget::current_refinement().started.is_some();
    let mut trial = |targets: &[f64], lo: f64, hi: f64, needed: &crate::density_inset::Needed| {
        let window = |banded: &Banded| {
            let (Ok(finished), Some(CreatedQuality { created, quality })) =
                (&banded.finished, banded.quality)
            else {
                return None;
            };
            let actual = created as f64 / replaced(&finished.records) as f64;
            (matches!(refused(finished, created), Ok(None))
                && doubtful(finished.surface).is_none()
                && lo <= actual
                && actual < hi
                && crate::density_inset::density_distance(actual, station, direction).is_some())
            .then(|| crate::budget::refinement_window(quality.worst_cell))
            .filter(|_| refines)
        };
        concurrent_trials(
            &deadline,
            targets,
            needed,
            &|t, b| run(t, b, [lo, hi]),
            window,
            |index, banded| assess(targets[index], lo, hi, banded),
        )
    };
    let WalkEnd {
        target,
        bounded,
        timed_out,
    } = match browser.walk_owned(
        interrupted,
        station,
        direction,
        known,
        false,
        None,
        &carried,
        &mut trial,
    ) {
        Ok(result) => result,
        Err(Halt::Failed(error)) if error.is_timeout() => {
            let chosen = deadline_stop(&mut offers, reserve, station, direction, known)
                .or_else(|| doubted.chosen());
            let expired = chosen.is_none();
            return Ok(DensityWalk {
                chosen,
                bounded: false,
                tried,
                refusals,
                limited: true,
                minimum,
                expired,
                rejected,
            });
        }
        Err(error) => return Err(error),
    };
    let chosen = walked_stop(&mut offers, reserve, target, bounded)
        .or_else(|| (!bounded).then(|| doubted.chosen()).flatten());
    Ok(DensityWalk {
        chosen,
        bounded,
        tried,
        refusals,
        limited: limited || timed_out,
        minimum,
        expired: false,
        rejected,
    })
}
