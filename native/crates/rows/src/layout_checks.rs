// SPDX-License-Identifier: CC0-1.0
//! What checking a layout against one source found, kept so that no search checks it again.
//! Different counts, corners and trials reach the same layout many times.
use crate::Point;
use crate::adaptive::Input;
use crate::band_field::BandField;
use crate::budget::Budget;
use crate::errors::Error;
use crate::fill_options::Loops;
pub use crate::known::Geometry;
use crate::known::Known;
use crate::region_context::RegionContext;
use crate::row_source::Inset;
use crate::work_queue::Expanded;
use std::collections::BTreeSet;
use std::sync::Arc;

/// Everything `verified` depends on besides the source.
#[derive(Clone, PartialEq, Eq, Hash)]
pub struct Fitting {
    pub geometry: Geometry,
    pub masks: Vec<u8>,
    pub axes: Vec<usize>,
    pub fixed: Vec<usize>,
    /// The bits of the largest gap allowed, when closer rows are preferred.
    pub closer: Option<GapLimit>,
}

/// How a gap is measured and limited, by the bits of its numbers.
#[derive(Clone, Copy, PartialEq, Eq, Hash)]
pub struct GapLimit {
    pub tolerance: u64,
    pub area: u64,
    pub exact: bool,
}

/// A gap and how it was measured.
#[derive(Clone, PartialEq, Eq, Hash)]
struct Measured {
    geometry: Geometry,
    exact: bool,
}

/// Everything placing a band on its source depends on besides that source.
#[derive(Clone, PartialEq, Eq, Hash)]
pub struct BandPlacement {
    pub geometry: Geometry,
    /// Each protected mirror mask, and for each border vertex the one it reflects to.
    pub masks: Vec<u8>,
    pub partners: Vec<Vec<usize>>,
    pub axes: Vec<usize>,
    /// The directed border edges the band's faces must use.
    pub winding: Vec<(usize, usize)>,
    pub borders: usize,
    /// Interior points move onto the source.
    pub projected: bool,
}

/// The settings that decide which of several fills ranks best and what their records say, by the
/// bits of their numbers. The user can change them between two operations on the same mesh.
#[derive(Clone, PartialEq, Eq, Hash)]
pub struct Scoring {
    pub tolerance: u64,
    pub requested: Option<u64>,
    pub weight: u64,
    pub weights: Vec<u64>,
    pub exact: bool,
    pub fan_requested: bool,
}

impl Scoring {
    pub fn of(budget: &Budget) -> Self {
        Self {
            tolerance: budget.surface_tolerance.to_bits(),
            requested: budget.requested_target().map(f64::to_bits),
            weight: budget.surface_weight.to_bits(),
            weights: crate::fill_score::weights().bits(),
            exact: budget.exact_gap,
            fan_requested: budget.fan_requested,
        }
    }
}

/// Everything an inset of one disk depends on besides its source.
#[derive(Clone, PartialEq, Eq, Hash)]
pub struct InsetRequest {
    pub ring: Vec<usize>,
    pub grid: bool,
    pub loops: Loops,
    pub masks: Vec<u8>,
    pub axes: Vec<usize>,
    pub sweep: bool,
    pub first_found: bool,
    pub prefer_closer: bool,
    pub scoring: Scoring,
    /// The faces replaced together with the disk, which its surroundings leave out.
    pub replaced: Option<Arc<BTreeSet<usize>>>,
}

/// A band field's two borders and its faces, by their source rows.
#[derive(Clone, PartialEq, Eq, Hash)]
pub struct BandFieldKey {
    pub lower: Vec<usize>,
    pub upper: Vec<usize>,
    pub faces: Vec<usize>,
    /// The protected mirrors, and the axis whose positive side the field covers.
    pub masks: Vec<u8>,
    pub axis: Option<usize>,
}

/// The surface fields solved between two borders of one source.
#[derive(Default)]
pub struct BandFields(Known<BandFieldKey, Result<Arc<BandField>, Error>>);

impl BandFields {
    pub fn field(
        &self,
        key: BandFieldKey,
        make: impl FnOnce() -> Result<BandField, Error>,
    ) -> Result<Arc<BandField>, Error> {
        let faces = key.faces.len();
        self.0
            .result(key, faces, || settled(make().map(Arc::new)))?
    }
}

/// A result to keep: a fit or its refusal. Every other error stays an error, which is not kept.
fn settled<T>(result: Result<T, Error>) -> Result<Result<T, Error>, Error> {
    match result {
        Err(error @ Error::Solve { .. }) => Ok(Err(error)),
        result => result.map(Ok),
    }
}

/// Sources made by resampling one patch, by their geometry. Different counts and plans often
/// resample it alike, and then share what is known about the result.
#[derive(Default)]
pub struct ResampledSources(Known<Geometry, Arc<RegionContext>>);

impl ResampledSources {
    /// `faces` on `points` as a source of its own, whose first `rim` points are its border.
    pub fn source(
        &self,
        rim: usize,
        points: Vec<Point>,
        faces: Vec<Vec<usize>>,
        budget: &Budget,
    ) -> Result<Arc<RegionContext>, Error> {
        let key = Geometry(Arc::new(Input {
            boundary: rim,
            points,
            faces,
        }));
        let input = key.0.clone();
        self.0.result(key, input.faces.len(), || {
            let mesh = crate::splice::from_patch(input.points.clone(), input.faces.clone())?;
            let flags = crate::domains::FlagColumns::faces_selected(mesh.counts());
            Ok(Arc::new(RegionContext::new(&mesh, flags, budget)?))
        })
    }
}

/// The finished checks of layouts against one source.
#[derive(Default)]
pub struct LayoutChecks {
    gaps: Known<Measured, f64>,
    folds: Known<Geometry, bool>,
    fits: Known<Fitting, Result<Expanded, Error>>,
    bands: Known<BandPlacement, Result<Expanded, Error>>,
    insets: Known<InsetRequest, Result<Inset, Error>>,
}

impl LayoutChecks {
    pub fn gap(
        &self,
        layout: &Expanded,
        exact: bool,
        make: impl FnOnce() -> Result<f64, Error>,
    ) -> Result<f64, Error> {
        let key = Measured {
            geometry: Geometry(layout.input.clone()),
            exact,
        };
        self.gaps.result(key, layout.input.faces.len(), make)
    }

    pub fn folded(
        &self,
        layout: &Expanded,
        make: impl FnOnce() -> Result<bool, Error>,
    ) -> Result<bool, Error> {
        let key = Geometry(layout.input.clone());
        self.folds.result(key, layout.input.faces.len(), make)
    }

    /// The inset, or the refusal every attempt at it ends in. An inset search keeps its best
    /// layout when its time runs out, so only one that finished in time is kept.
    pub fn inset(
        &self,
        key: InsetRequest,
        budget: &Budget,
        make: impl FnOnce() -> Result<Inset, Error>,
    ) -> Result<Inset, Error> {
        if let Some(found) = self.insets.get(&key) {
            return found;
        }
        let made = make();
        if matches!(made, Ok(_) | Err(Error::Solve { .. })) && budget.check().is_ok() {
            let faces = made
                .as_ref()
                .map_or(1, |inset| inset.layout.input.faces.len());
            return self.insets.keep(key, faces, made);
        }
        made
    }

    /// The fitted layout, or the refusal every attempt at it ends in.
    pub fn fit(
        &self,
        key: Fitting,
        make: impl FnOnce() -> Result<Expanded, Error>,
    ) -> Result<Expanded, Error> {
        let faces = key.geometry.0.faces.len();
        self.fits.result(key, faces, || settled(make()))?
    }

    /// The band placed on its source, or the refusal every attempt at it ends in.
    pub fn band(
        &self,
        key: BandPlacement,
        make: impl FnOnce() -> Result<Expanded, Error>,
    ) -> Result<Expanded, Error> {
        let faces = key.geometry.0.faces.len();
        self.bands.result(key, faces, || settled(make()))?
    }
}
