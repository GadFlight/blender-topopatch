//! A retained candidate's existing source-surface or Dome projection contract.
use crate::{
    Point, budget::Budget, dome::DomeProjector, errors::Error, surface_projector::SurfaceProjector,
    work_queue::Expanded,
};
use pyo3::prelude::*;

#[pyclass(frozen, from_py_object)]
#[derive(Clone)]
pub(crate) struct GoalProjection {
    boundary: std::sync::Arc<Vec<Point>>,
    strength: f64,
    masks: Vec<u8>,
    tolerance: f64,
    partial: bool,
    surface: Option<SurfaceProjector>,
    dome: Option<DomeProjector>,
    flat_normal: Option<Point>,
    /// Applied to every projected candidate, so each consumer of the goal honors the rule.
    seam: crate::work_queue::Seam,
}
impl GoalProjection {
    pub(crate) fn complete_owned(
        &self,
        candidate: &Expanded,
        budget: &Budget,
    ) -> Result<Option<(Expanded, usize, usize, f32)>, Error> {
        let completed = if self.flat_normal.is_some() {
            self.mapped_unchecked(candidate, budget)
                .map(|result| result.map(|(candidate, _)| (candidate, 0, 0, 1.)))
        } else if let Some(surface) = &self.surface {
            surface.completed_detailed(
                candidate,
                &self.boundary,
                self.strength as f32,
                &self.masks,
                self.tolerance,
                self.partial,
                budget,
            )
        } else {
            self.dome
                .as_ref()
                .unwrap()
                .mapped_detailed(
                    candidate,
                    &self.boundary,
                    self.strength,
                    &self.masks,
                    self.tolerance,
                    self.partial,
                    budget,
                )
                .map(|result| {
                    result.map(|(candidate, missed, fraction)| (candidate, missed, 0, fraction))
                })
        }?;
        Ok(completed.filter(|(candidate, ..)| self.admits(candidate)))
    }
    fn admits(&self, candidate: &Expanded) -> bool {
        self.seam.admits(&candidate.input.1, &candidate.input.2)
    }
    pub(crate) fn mapped(
        &self,
        candidate: &Expanded,
        budget: &Budget,
    ) -> Result<Option<(Expanded, usize)>, Error> {
        Ok(self
            .mapped_unchecked(candidate, budget)?
            .filter(|(candidate, _)| self.admits(candidate)))
    }
    fn mapped_unchecked(
        &self,
        candidate: &Expanded,
        budget: &Budget,
    ) -> Result<Option<(Expanded, usize)>, Error> {
        if let Some(normal) = self.flat_normal {
            candidate
                .finished_flat(&self.boundary, normal, budget)
                .map(|result| result.map(|candidate| (candidate, 0)))
        } else if let Some(surface) = &self.surface {
            surface.mapped_expansion(
                candidate,
                &self.boundary,
                self.strength as f32,
                &self.masks,
                self.tolerance,
                self.partial,
                budget,
            )
        } else {
            self.dome.as_ref().unwrap().mapped(
                candidate,
                &self.boundary,
                self.strength,
                &self.masks,
                self.tolerance,
                self.partial,
                budget,
            )
        }
    }
}
#[pymethods]
impl GoalProjection {
    pub(crate) fn complete(
        &self,
        py: Python<'_>,
        candidate: &Expanded,
        seconds: Option<f64>,
    ) -> PyResult<Option<(Expanded, usize, usize, f32)>> {
        if !crate::budget::valid_seconds(seconds) {
            return Err(Error::Invalid("Invalid goal completion budget").into());
        }
        py.detach(|| self.complete_owned(candidate, &Budget::start(seconds)))
            .map_err(Into::into)
    }
    /// The same goal, refusing projected layouts with a face across an enabled mirror plane.
    pub(crate) fn with_seam(&self, axes: Vec<usize>, tolerance: f64) -> Result<Self, Error> {
        Ok(Self {
            boundary: self.boundary.clone(),
            strength: self.strength,
            masks: self.masks.clone(),
            tolerance: self.tolerance,
            partial: self.partial,
            surface: self.surface.clone(),
            dome: self.dome.clone(),
            flat_normal: self.flat_normal,
            seam: crate::work_queue::Seam::new(axes, tolerance)?,
        })
    }
    fn seam_axes(&self) -> Vec<usize> {
        self.seam.axes().to_vec()
    }
    pub(crate) fn polish(
        &self,
        py: Python<'_>,
        candidate: &Expanded,
        boundary: &crate::search_boundary::SearchBoundary,
        seconds: Option<f64>,
    ) -> PyResult<Option<(Expanded, crate::flow::LayoutAssessment, usize, usize)>> {
        let surface = self
            .surface
            .as_ref()
            .ok_or(Error::Invalid("Dome has no source spacing guide"))?;
        if self.partial {
            let normal = surface.normal;
            return py
                .detach(|| {
                    crate::surface_spacing::run(
                        candidate.input.clone(),
                        &boundary.flow,
                        seconds,
                        |input, budget| {
                            self.mapped(&Expanded::retained(input.clone()), budget)
                                .map(|v| v.map(|(c, m)| (c, m, 0)))
                        },
                        |_, delta| {
                            Ok(Some(crate::vector::sub(
                                delta,
                                normal.map(|n| {
                                    n * crate::vector::mathutils_dot(delta, normal) as f32
                                }),
                            )))
                        },
                    )
                })
                .map_err(Into::into);
        }
        py.detach(|| {
            crate::surface_spacing::polish_projector(
                surface,
                candidate.input.clone(),
                &boundary.flow,
                &self.boundary,
                surface.normal,
                self.strength as f32,
                &self.masks,
                self.tolerance,
                seconds,
                |candidate| self.admits(candidate),
            )
        })
        .map_err(Into::into)
    }

    #[new]
    #[allow(clippy::too_many_arguments)]
    #[pyo3(signature=(boundary,strength,masks,tolerance,partial,surface=None,dome=None,flat_normal=None))]
    pub(crate) fn new(
        boundary: Vec<Point>,
        strength: f64,
        masks: Vec<u8>,
        tolerance: f64,
        partial: bool,
        surface: Option<SurfaceProjector>,
        dome: Option<DomeProjector>,
        flat_normal: Option<Point>,
    ) -> Result<Self, Error> {
        if usize::from(surface.is_some())
            + usize::from(dome.is_some())
            + usize::from(flat_normal.is_some())
            != 1
            || flat_normal.is_some_and(|normal| {
                normal.iter().any(|v| !v.is_finite()) || crate::vector::dot(normal, normal) == 0.
            })
            || boundary.len() < 3
            || boundary.iter().flatten().any(|v| !v.is_finite())
            || !strength.is_finite()
            || !tolerance.is_finite()
            || tolerance < 0.
            || masks.iter().any(|&m| !(1..=7).contains(&m))
            || masks
                .iter()
                .copied()
                .collect::<std::collections::BTreeSet<_>>()
                .len()
                != masks.len()
        {
            return Err(Error::Invalid("Invalid retained goal projection"));
        }
        Ok(Self {
            boundary: std::sync::Arc::new(boundary),
            strength,
            masks,
            tolerance,
            partial,
            surface,
            dome,
            flat_normal,
            seam: crate::work_queue::Seam::default(),
        })
    }
    fn project(
        &self,
        py: Python<'_>,
        candidate: &Expanded,
        seconds: Option<f64>,
    ) -> PyResult<Option<(Expanded, usize)>> {
        if !crate::budget::valid_seconds(seconds) {
            return Err(Error::Invalid("Invalid goal budget").into());
        }
        py.detach(|| self.mapped(candidate, &Budget::start(seconds)))
            .map_err(Into::into)
    }
}
#[pyfunction]
pub(crate) fn flat_frame(
    py: Python<'_>,
    points: Vec<Point>,
    ids: Vec<usize>,
    seconds: Option<f64>,
) -> PyResult<(Point, Point, bool)> {
    if points.len() < 3 || points.len() != ids.len() || !crate::budget::valid_seconds(seconds) {
        return Err(Error::Invalid("Invalid Flat border").into());
    }
    let budget = Budget::start(seconds);
    crate::region_context::report(py, py.detach(|| flat_outline(&points, &ids, &budget)))
}

pub(crate) fn flat_outline(
    points: &[Point],
    ids: &[usize],
    budget: &Budget,
) -> Result<(Point, Point, bool), crate::region_context::Problem> {
    let (center, normal) = crate::circle_relax::raw_plane(points, ids)?;
    let valid = crate::validation::canonical_polygon(
        points,
        normal,
        crate::validation::mathutils_area(points),
        &mut Default::default(),
        &|| budget.check(),
    )?;
    Ok((center, normal, valid))
}
