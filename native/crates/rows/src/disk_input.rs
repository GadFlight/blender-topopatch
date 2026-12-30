// SPDX-License-Identifier: CC0-1.0
//! Ordinary disk source preparation, intent checks and retained graph ownership.
use crate::fill_options::Loops;
use crate::{
    Point,
    budget::Budget,
    errors::{Error, Fault},
    region_context::{Problem, RegionContext},
    work_queue::Expanded,
};
use std::collections::{BTreeSet, HashMap, HashSet};
#[path = "disk_relax.rs"]
mod relaxation;
pub use crate::row_source::{
    ComposedFit, Rated, RowCache, RowSource, SurfaceCheck, composed_fit_excess, fitted_face_width,
    layout_gap, target_count,
};

/// An inset fill a disk is prepared with.
#[derive(Clone, Copy)]
pub struct InsetRequest {
    /// A grid core rather than concentric rings.
    pub grid: bool,
    pub loops: Loops,
    pub allow_tris: bool,
}

#[derive(Clone)]
pub struct DiskInput {
    pub source: std::sync::Arc<RegionContext>,
    pub ring: Vec<usize>,
    pub faces: BTreeSet<usize>,
    pub vertices: BTreeSet<usize>,
    pub edges: BTreeSet<usize>,
    pub barriers: BTreeSet<usize>,
    pub complete_rim: bool,
    pub interior: BTreeSet<usize>,
    pub donors: Vec<usize>,
    pub donor_vertices: Vec<usize>,
    pub center: Point,
    pub normal: Point,
    /// The layout fitted during preparation, by surface rows or an inset.
    pub rows: Option<Expanded>,
    pub row_probe: Option<RowRequest>,
    /// Ring count of the fitted inset, including the one automatic Loops settled on.
    pub fitted_loops: Option<usize>,
    pub direct: Option<Expanded>,
}

/// A surface gap that exceeds its Surface Fit Target, both in mesh units.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct GapExcess {
    pub gap: f64,
    pub target: f64,
}

/// What is known about a fill's fit to its source surface. This is the only record of a
/// fill's gap and folds: ranking, the Density walk and finishing all read it, so a
/// measurement that did not finish cannot pass for a good one. A stage that moves the
/// fill's vertices replaces it. Python's is `surface.SurfaceFit`.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub enum SurfaceFit {
    /// No measurement finished: neither the gap nor the folds are known.
    #[default]
    Unmeasured,
    Measured(ComposedFit),
}

/// A surface-rows request: the Density factor, the row spacing and whether rows smooth.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct RowRequest {
    pub factor: Option<f64>,
    pub spacing: usize,
}

/// Surface rows a disk is prepared with: each face's material slot, or none, and the
/// row request.
pub struct SlottedRows {
    pub slots: Vec<i32>,
    pub request: RowRequest,
}

#[allow(clippy::too_many_arguments)]
pub fn check(
    source: &RegionContext,
    ring: &[usize],
    faces: &BTreeSet<usize>,
    interior: &BTreeSet<usize>,
    normal: Point,
    selected: Option<&HashSet<usize>>,
    budget: &Budget,
) -> Result<(), Problem> {
    let chosen = faces
        .iter()
        .all(|&f| selected.map_or(source.flags.selected.faces[f] != 0, |s| s.contains(&f)));
    if !faces.is_empty() && !chosen {
        source.check_inferred_rim(
            ring,
            &|f| faces.contains(&f),
            &|v| source.point(v),
            normal,
            budget,
        )?;
    }
    source.check_interior_attachments(interior.iter().copied(), &|f| faces.contains(&f))
}
/// Physical relaxation moves vertices on the faces the region finder resolved, so the
/// rim needs no plane. `correspondence` is the region's captured mirror pairing.
#[allow(clippy::too_many_arguments)]
pub fn smooth_region(
    source: &RegionContext,
    ring: &[usize],
    faces: &BTreeSet<usize>,
    correspondence: &crate::area_fit::Correspondence,
    protected: &HashSet<usize>,
    budget: &Budget,
) -> Result<relaxation::Relaxed, Fault> {
    let facts = source.facts(faces, budget)?;
    let boundary: BTreeSet<_> = ring.iter().copied().collect();
    let interior: BTreeSet<_> = facts.vertices.difference(&boundary).copied().collect();
    source.check_interior_attachments(interior.iter().copied(), &|f| faces.contains(&f))?;
    /// The patch's local rows: source vertex of each row, positions, faces by row, the
    /// fixed rows and each mirror map's partner rows.
    struct Gathered {
        rows: Vec<usize>,
        points: Vec<Point>,
        polygons: Vec<Vec<usize>>,
        fixed: Vec<usize>,
        partners: Vec<Vec<usize>>,
    }
    let Gathered {
        rows,
        points,
        polygons,
        fixed,
        partners,
    } = (|| -> Result<_, Error> {
        let rows: Vec<_> = ring.iter().chain(&interior).copied().collect();
        let local: HashMap<_, _> = rows.iter().enumerate().map(|(i, &v)| (v, i)).collect();
        let points = rows.iter().map(|&v| source.point(v)).collect();
        let polygons = faces
            .iter()
            .map(|&f| {
                source
                    .corners(f)
                    .iter()
                    .map(|&v| local[&(v as usize)])
                    .collect()
            })
            .collect();
        let flags = source.eligibility(budget)?;
        let fixed: Vec<_> = rows
            .iter()
            .enumerate()
            .filter_map(|(i, &v)| {
                (i < ring.len() || protected.contains(&v) || flags.hidden[v] || flags.open_rim[v])
                    .then_some(i)
            })
            .collect();
        let partners = correspondence
            .iter()
            .map(|map| rows.iter().map(|v| local[&map.partners[v]]).collect())
            .collect::<Vec<Vec<_>>>();
        Ok(Gathered {
            rows,
            points,
            polygons,
            fixed,
            partners,
        })
    })()?;
    let masks: Vec<_> = correspondence.iter().map(|map| map.mask).collect();
    relaxation::smooth(
        ring.len(),
        rows,
        points,
        polygons,
        &fixed,
        &masks,
        &partners,
        budget,
    )
}

impl DiskInput {
    /// The source footprint this disk's fill replaces; its vertices are the interior ones.
    pub fn source_record(&self) -> crate::circle_copies::SourceRecord {
        crate::circle_copies::SourceRecord {
            ring: self.ring.clone(),
            faces: self.faces.iter().copied().collect(),
            edges: self.edges.difference(&self.barriers).copied().collect(),
            vertices: self.interior.iter().copied().collect(),
            counts: self
                .barriers
                .iter()
                .map(|&e| {
                    (
                        e,
                        1 + self
                            .source
                            .linked(e)
                            .iter()
                            .filter(|&&f| !self.faces.contains(&(f as usize)))
                            .count(),
                    )
                })
                .collect(),
        }
    }
}

impl SurfaceFit {
    pub fn measured(&self) -> Option<&ComposedFit> {
        match self {
            Self::Measured(fit) => Some(fit),
            Self::Unmeasured => None,
        }
    }

    /// The worst gap and its target, when a measured gap exceeds the target.
    pub fn miss(&self) -> Option<GapExcess> {
        self.measured()
            .filter(|fit| fit.gap > fit.target)
            .map(|fit| GapExcess {
                gap: fit.gap,
                target: fit.target,
            })
    }

    /// The worst gap in border edge lengths, or none when it is unknown.
    pub fn source_gap(&self) -> Option<f64> {
        match self {
            Self::Unmeasured => None,
            Self::Measured(fit) => Some(fit.source_gap),
        }
    }

    /// Whether the fill is known not to fold.
    pub fn unfolded(&self) -> bool {
        match self {
            Self::Unmeasured => false,
            Self::Measured(fit) => !fit.folded,
        }
    }

    /// How the fill ranks on its fit. Unmeasured misses the target without bound.
    pub fn rank(&self) -> crate::fill_score::Fit {
        match self {
            Self::Unmeasured => crate::fill_score::Fit::within(f64::INFINITY),
            Self::Measured(fit) => crate::fill_score::Fit {
                excess: self.miss().map_or(0., |miss| miss.gap / miss.target - 1.),
                folded: fit.folded,
            },
        }
    }
}

#[allow(clippy::too_many_arguments)]
impl DiskInput {
    /// The selected faces as the guide mesh Relax Interior smooths a fitted layout on.
    pub fn source_surface(&self) -> crate::physical_relax::GuideMesh {
        let surface = self.source.surface(self.faces.iter().copied());
        let keys: BTreeSet<_> = surface
            .faces
            .iter()
            .flat_map(|&f| surface.corners(f).iter().map(|&v| v as usize))
            .collect();
        let indices: HashMap<_, _> = keys.iter().enumerate().map(|(i, &v)| (v, i)).collect();
        crate::vector::PolygonMesh {
            points: keys.iter().map(|&v| surface.mesh.point(v)).collect(),
            faces: surface
                .faces
                .iter()
                .map(|&f| {
                    surface
                        .corners(f)
                        .iter()
                        .map(|&v| indices[&(v as usize)])
                        .collect()
                })
                .collect(),
        }
    }
}
