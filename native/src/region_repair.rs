// SPDX-License-Identifier: CC0-1.0
//! Gradient sweeps over a retained region, with optional retained orbit projection.
use super::Region;
use crate::orbits::{self, Failure, Orbits};
use crate::vector::{cross, mathutils_dot as dot, mathutils_length as length, sub};
use crate::{Point, budget::Budget, errors::Error};

/// A region row and the orbit row it projects through.
#[derive(Clone, Copy)]
pub(super) struct OrbitRow {
    pub row: usize,
    pub orbit: usize,
}

pub(super) struct Reflection<'a> {
    pub orbits: &'a Orbits,
    /// Region rows with their orbit rows in source vertex order, matching Python's sweep
    /// order.
    pub mapping: &'a [OrbitRow],
    pub tolerance: f64,
}

impl Reflection<'_> {
    pub(super) fn project(
        &self,
        points: &mut [Point],
        moved: &[bool],
    ) -> Result<Vec<usize>, Failure> {
        let mut positions = vec![None; self.orbits.len()];
        let mut inverse = vec![None; self.orbits.len()];
        for &OrbitRow { row, orbit } in self.mapping {
            positions[orbit] = Some(points[row].map(f64::from));
            inverse[orbit] = Some(row);
        }
        let order: Vec<_> = self
            .mapping
            .iter()
            .filter(|mapped| moved[mapped.row])
            .map(|mapped| mapped.orbit)
            .collect();
        let projected = orbits::project(self.orbits, &mut positions, &order, false, self.tolerance);
        if let Some(failure) = projected.failure {
            return Err(failure);
        }
        for assignment in projected.assignments {
            let row = inverse[assignment.row].expect("complete projected repair orbit");
            points[row] = assignment.point.map(|v| v as f32);
        }
        Ok(projected
            .changed
            .into_iter()
            .filter_map(|orbit| inverse[orbit])
            .collect())
    }
}

/// The triangles a face shows at `points`, which repair both judges and pushes open.
/// An outline that crosses itself shows none, so push those of the source face.
fn triangles<'a>(
    corners: &'a [usize],
    polygon: &[Point],
    base: &[Point],
    budget: &Budget,
) -> Result<impl Iterator<Item = [usize; 3]> + Clone + use<'a>, Error> {
    use rayon::iter::Either;
    let check = || budget.check();
    let shown = if let Some(current) = crate::face_checks::shown_checked(polygon, &check)? {
        Either::Left(current)
    } else {
        let source: Vec<_> = corners.iter().map(|&v| base[v]).collect();
        match crate::face_checks::shown_checked(&source, &check)? {
            Some(original) => Either::Left(original),
            None => {
                Either::Right(crate::tessellation::polygon_checked(&source, &check)?.into_iter())
            }
        }
    };
    Ok(shown.map(|t| t.map(|i| corners[i])))
}

fn folded(
    region: &Region,
    face: usize,
    triangles: impl Iterator<Item = [usize; 3]>,
    points: &[Point],
    fixed: &[bool],
    budget: &Budget,
) -> Result<bool, Error> {
    crate::face_checks::any_checked(triangles, &|| budget.check(), &|[a, b, c]: [usize; 3]| {
        let normal = cross(sub(points[b], points[a]), sub(points[c], points[a]));
        let signed = dot(region.normals[face], normal);
        if fixed[a] && fixed[b] && fixed[c] {
            signed <= 0. && length(normal) > 0.04 * region.areas[face]
        } else {
            signed
                < dot(
                    region.normals[face],
                    cross(
                        sub(region.base[b], region.base[a]),
                        sub(region.base[c], region.base[a]),
                    ),
                )
                .abs()
                    * 0.02
        }
    })
}

fn intrinsic_normal(
    polygon: &[Point],
    points: &[Point],
    triangles: impl Iterator<Item = [usize; 3]>,
    budget: &Budget,
) -> Result<Option<Point>, Error> {
    let normal = crate::validation::polygon_normal(polygon);
    let folded = crate::face_checks::any_checked(
        triangles,
        &|| budget.check(),
        &|[a, b, c]: [usize; 3]| {
            dot(
                normal,
                cross(sub(points[b], points[a]), sub(points[c], points[a])),
            ) <= 0.
        },
    )?;
    Ok(folded.then_some(normal))
}

#[allow(clippy::too_many_arguments)]
pub(super) fn run_projected(
    region: &Region,
    rows: &[usize],
    points: &mut [Point],
    active: &[bool],
    fixed: &[bool],
    reflection: Option<&Reflection<'_>>,
    intrinsic: bool,
    seconds: Option<f64>,
) -> Result<Swept, Error> {
    let budget = Budget::start(seconds);
    budget.check()?;
    let mut incident = vec![Vec::new(); points.len()];
    for (i, &f) in rows.iter().enumerate() {
        budget.check()?;
        let corners = &region.corners[f];
        for &v in corners {
            incident[v].push(i);
        }
    }
    let mut scratch = crate::validation::PolygonCheck::default();
    let mut polygon = Vec::new();
    let mut dirty = vec![true; rows.len()];
    let mut valid = false;
    for _ in 0..128 {
        budget.check()?;
        let mut changed = false;
        let mut moved = reflection.map(|_| vec![false; points.len()]);
        for (i, &f) in rows.iter().enumerate() {
            if !dirty[i] {
                continue;
            }
            dirty[i] = false;
            polygon.clear();
            polygon.extend(region.corners[f].iter().map(|&v| points[v]));
            let current = triangles(&region.corners[f], &polygon, &region.base, &budget)?;
            let folded_normal = if intrinsic {
                intrinsic_normal(&polygon, points, current.clone(), &budget)?
            } else {
                None
            };
            if folded_normal.is_none()
                && crate::validation::canonical_polygon(
                    &polygon,
                    region.normals[f],
                    region.areas[f],
                    &mut scratch,
                    &|| budget.check(),
                )?
                && !folded(region, f, current.clone(), points, fixed, &budget)?
            {
                continue;
            }
            dirty[i] = true;
            let normal = folded_normal.unwrap_or(region.normals[f]);
            for [a, b, c] in current {
                budget.check()?;
                let minimum = dot(
                    normal,
                    cross(
                        sub(region.base[b], region.base[a]),
                        sub(region.base[c], region.base[a]),
                    ),
                )
                .abs()
                    * 0.25;
                let area = dot(
                    normal,
                    cross(sub(points[b], points[a]), sub(points[c], points[a])),
                );
                if area >= minimum {
                    continue;
                }
                let gb = cross(sub(points[c], points[a]), normal);
                let gc = cross(normal, sub(points[b], points[a]));
                let gradients = [std::array::from_fn(|k| -(gb[k] + gc[k])), gb, gc];
                let denominator: f64 = [a, b, c]
                    .iter()
                    .zip(&gradients)
                    .filter(|(v, _)| active[**v] && !fixed[**v])
                    .map(|(_, g)| {
                        g.iter()
                            .rev()
                            .map(|&x| f64::from(x) * f64::from(x))
                            .sum::<f64>()
                    })
                    .sum();
                if denominator <= 1e-30 {
                    continue;
                }
                let scale = ((minimum - area) / denominator) as f32;
                for (v, g) in [a, b, c].into_iter().zip(gradients) {
                    if active[v] && !fixed[v] {
                        for k in 0..3 {
                            points[v][k] += scale * g[k];
                        }
                        for &other in &incident[v] {
                            dirty[other] = true;
                        }
                        if let Some(moved) = &mut moved {
                            moved[v] = true;
                        }
                    }
                }
                changed = true;
            }
        }
        if let (Some(reflection), Some(moved)) = (reflection, moved)
            && moved.iter().any(|&on| on)
        {
            let mirrored = match reflection.project(points, &moved) {
                Ok(mirrored) => mirrored,
                Err(failure) => return Ok(Swept::Projection(failure)),
            };
            for v in mirrored {
                for &other in &incident[v] {
                    dirty[other] = true;
                }
            }
        }
        for (i, &f) in rows.iter().enumerate() {
            if !dirty[i] {
                continue;
            }
            budget.check()?;
            polygon.clear();
            polygon.extend(region.corners[f].iter().map(|&v| points[v]));
            let current = triangles(&region.corners[f], &polygon, &region.base, &budget)?;
            dirty[i] = intrinsic
                && intrinsic_normal(&polygon, points, current.clone(), &budget)?.is_some()
                || !crate::validation::canonical_polygon(
                    &polygon,
                    region.normals[f],
                    region.areas[f],
                    &mut scratch,
                    &|| budget.check(),
                )?
                || folded(region, f, current, points, fixed, &budget)?;
        }
        if !dirty.iter().any(|&on| on) {
            valid = true;
            break;
        }
        if !changed {
            break;
        }
    }
    Ok(if valid { Swept::Valid } else { Swept::Invalid })
}

/// How a projected repair sweep ended.
pub(super) enum Swept {
    Valid,
    Invalid,
    /// The orbit projection failed, with orbit rows.
    Projection(Failure),
}
