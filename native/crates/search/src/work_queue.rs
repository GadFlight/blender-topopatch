// SPDX-License-Identifier: CC0-1.0
//! Generated layouts as the search, scoring and publication hold them.
use crate::Point;
use crate::adaptive::Input;
use crate::budget::Budget;
use crate::errors::Error;
use std::sync::{Arc, OnceLock};

/// The mirror axes whose planes generated faces may not cross, with the distance from a
/// plane within which a corner counts as lying on it. Empty axes impose no rule.
#[derive(Clone, Default)]
pub struct Seam {
    axes: Vec<usize>,
    tolerance: f64,
}

/// A generated layout and the material slot of each of its faces.
#[derive(Clone)]
pub struct SlottedLayout {
    pub layout: Expanded,
    pub slots: Vec<i32>,
}

/// A full-resolution expansion retained for validation, publication or another fit.
/// Python can reject a projection without exporting and uploading this input again.
#[derive(Clone)]
pub struct Expanded {
    pub input: Arc<Input>,
    valid: bool,
    pub candidate: Option<crate::candidate_audit::Link>,
    pub origins: Vec<&'static str>,
    reflections: Arc<OnceLock<CachedReflections>>,
}

impl Expanded {
    pub fn reflection_maps(
        &self,
        masks: &[u8],
        tolerance: f64,
        budget: &crate::budget::Budget,
    ) -> Result<Option<Arc<Vec<Vec<usize>>>>, Error> {
        budget.check()?;
        if !tolerance.is_finite() || tolerance < 0. {
            return Err(Error::Invalid("Invalid retained reflection tolerance"));
        }
        if masks.is_empty() {
            return Ok(Some(Arc::new(Vec::new())));
        }
        if let Some(cached) = self.reflections.get()
            && cached.masks == masks
            && cached.tolerance == tolerance.to_bits()
        {
            return Ok(cached.maps.clone());
        }
        let points: Vec<_> = self.input.points.iter().map(|p| p.map(f64::from)).collect();
        let maps = crate::reflection::generated_maps(
            self.input.boundary,
            &points,
            &self.input.faces,
            masks,
            tolerance,
            budget.remaining(),
        )?
        .map(Arc::new);
        // One policy per immutable input; a different policy is evaluated without replacing it.
        let _ = self.reflections.set(CachedReflections {
            masks: masks.to_vec(),
            tolerance: tolerance.to_bits(),
            maps: maps.clone(),
        });
        budget.check()?;
        Ok(maps)
    }

    pub fn retained(input: Arc<Input>) -> Self {
        Self {
            input,
            valid: true,
            reflections: Arc::new(OnceLock::new()),
            candidate: None,
            origins: Vec::new(),
        }
    }
    pub fn with_origin(mut self, origin: &'static str) -> Self {
        self.origins = vec![origin];
        self
    }

    pub fn remapped(&self, boundary: usize, points: Vec<Point>, faces: Vec<Vec<usize>>) -> Self {
        Self::mapped(boundary, points, faces).with_origins_from(self)
    }

    pub fn with_origins_from(mut self, source: &Self) -> Self {
        self.origins.clone_from(&source.origins);
        self.candidate.clone_from(&source.candidate);
        self
    }

    pub fn mapped(boundary: usize, points: Vec<Point>, faces: Vec<Vec<usize>>) -> Self {
        Self {
            input: Arc::new(Input {
                boundary,
                points,
                faces,
            }),
            valid: true,
            reflections: Arc::new(OnceLock::new()),
            candidate: None,
            origins: Vec::new(),
        }
    }
}

/// Whether no face has corners strictly on both sides of an enabled mirror plane.
pub fn preserves_seam(
    points: &[Point],
    faces: &[Vec<usize>],
    axes: &[usize],
    tolerance: f64,
) -> bool {
    faces.iter().all(|face| {
        axes.iter().all(|&axis| {
            let mut negative = false;
            let mut positive = false;
            for &v in face {
                let x = f64::from(points[v][axis]);
                negative |= x < -tolerance;
                positive |= x > tolerance;
            }
            !(negative && positive)
        })
    })
}

impl Seam {
    pub fn new(axes: Vec<usize>, tolerance: f64) -> Result<Self, Error> {
        if axes.iter().any(|&axis| axis >= 3) || !tolerance.is_finite() || tolerance < 0. {
            return Err(Error::Invalid("Invalid mirror seam axes or tolerance"));
        }
        Ok(Self { axes, tolerance })
    }
    pub fn axes(&self) -> &[usize] {
        &self.axes
    }
    pub fn admits(&self, points: &[Point], faces: &[Vec<usize>]) -> bool {
        preserves_seam(points, faces, &self.axes, self.tolerance)
    }
}

struct CachedReflections {
    masks: Vec<u8>,
    tolerance: u64,
    maps: Option<Arc<Vec<Vec<usize>>>>,
}

impl Expanded {
    pub fn valid(&self) -> bool {
        self.valid
    }
}

impl Expanded {
    /// This layout recorded as a candidate of `stage`, descending from its previous record.
    pub fn assessed(
        mut self,
        budget: &Budget,
        stage: &'static str,
        score: crate::candidate_audit::Score,
        labels: &[i32],
    ) -> Self {
        self.candidate = Some(budget.journal.record(
            stage,
            self.input.clone(),
            labels,
            score,
            self.candidate.take(),
        ));
        self
    }
    pub fn key(&self) -> &crate::candidate_audit::Key {
        &self
            .candidate
            .as_ref()
            .expect("Unscored candidate")
            .score
            .key
    }
}
