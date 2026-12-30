// SPDX-License-Identifier: CC0-1.0
//! Endpoint-constrained and periodic spline fitting over retained source coordinates.
use crate::vector::{add, python_sum};
use crate::{
    Point,
    budget::Budget,
    errors::Error,
    region_context::Problem,
    vector::{mathutils_length, scale as mul, sub},
};

pub struct PathShape {
    pub source: crate::region_context::RegionContext,
    pub chain: Vec<usize>,
    pub original: Vec<Point>,
    pub goals: Vec<Point>,
    pub damaged: bool,
    pub maps: crate::source_constraints::Maps,
    pub constrained: bool,
}
/// One sparse term: a control point (or matrix column) and its coefficient.
#[derive(Clone, Copy, Debug)]
pub struct Term {
    pub index: usize,
    pub weight: f64,
}

impl PathShape {
    pub fn prepare(
        source: &crate::region_context::RegionContext,
        mut chain: Vec<usize>,
        controls: usize,
        even: bool,
        mut reflection: Option<&mut crate::source_reflection::SourceReflection>,
        budget: &Budget,
    ) -> Result<Self, Problem> {
        let constrained = reflection.is_some();
        let maps = reflection
            .as_ref()
            .map(|state| state.maps.clone())
            .unwrap_or_default();
        if chain.len() < 2
            || chain
                .iter()
                .any(|&v| v >= source.flags.hidden.vertices.len())
        {
            return Err(Error::Invalid("Invalid fitted path source").into());
        }
        if chain[0] == *chain.last().unwrap()
            && let Some(reflection) = reflection.as_deref_mut()
        {
            crate::path_reflection::start(&mut chain, reflection, budget)?;
        }
        let original: Vec<_> = chain.iter().map(|&v| source.point(v)).collect();
        let damaged = match crate::path_validation::validate(
            &original,
            chain[0] == *chain.last().unwrap(),
            None,
            budget,
        ) {
            Ok(()) => false,
            Err(Problem::Calculation(error)) => return Err(error.into()),
            Err(_) => true,
        };
        let spline = Spline::fit(
            &original,
            controls,
            chain[0] == *chain.last().unwrap(),
            budget,
        )?;
        let stepped = chain.windows(2).any(|pair| {
            !source
                .mesh
                .vertex_edge_rows(pair[0])
                .iter()
                .any(|&e| source.ends(e as usize).contains(&pair[1]))
        });
        let route = if stepped {
            crate::path_route::routed(
                source,
                &chain,
                &spline.sample(128.max(original.len() * 4), budget)?,
                budget,
            )?
        } else {
            chain.clone()
        };
        let mut goals = if even {
            spline.sample(route.len(), budget)?
        } else if stepped {
            spline.fractions(
                &crate::path_route::fractions(source, &chain, &route, budget)?,
                budget,
            )?
        } else {
            spline.original_fractions(&original, budget)?
        };
        if let Some(reflection) = reflection {
            crate::path_reflection::goals(source, &route, &mut goals, reflection, budget)?;
        }
        crate::path_validation::validate(
            &goals,
            route[0] == *route.last().unwrap(),
            Some(&route),
            budget,
        )?;
        Ok(Self {
            source: source.shared(),
            chain: route,
            original,
            goals,
            damaged,
            maps,
            constrained,
        })
    }
}
pub struct Spline {
    pub poles: Vec<Point>,
    knots: Vec<f64>,
    degree: usize,
    pub closed: bool,
}
fn div(p: Point, s: f64) -> Point {
    // mathutils converts the divisor before computing its float32 reciprocal.
    let inverse = 1f32 / s as f32;
    p.map(|v| v * inverse)
}
fn vector_sum(values: impl IntoIterator<Item = Point>) -> Point {
    values.into_iter().fold([0.; 3], add)
}
fn bad_points() -> Problem {
    Problem::message(
        "The path points all occupy the same position, or their coordinates are invalid. There is no curve to fit between them.",
    )
}
fn unstable(closed: bool) -> Problem {
    Problem::SplineFit(if closed {
        "The closed-curve calculation could not settle on a stable result. Fewer Control Points requests a simpler curve; no points were moved."
    } else {
        "The curve calculation became unstable with this many Control Points. A lower count uses a simpler curve and may avoid the instability."
    })
}
pub fn resample(points: &[Point], count: usize, budget: &Budget) -> Result<Vec<Point>, Problem> {
    let mut lengths = vec![0.];
    for pair in points.windows(2) {
        lengths.push(lengths.last().unwrap() + mathutils_length(sub(pair[1], pair[0])));
    }
    let total = *lengths.last().unwrap();
    if !total.is_finite() || total <= 0. {
        return Err(bad_points());
    }
    let mut result = vec![points[0]];
    for i in 1..count - 1 {
        if i % 256 == 1 {
            budget.check()?;
        }
        let distance = total * i as f64 / (count - 1) as f64;
        let j = lengths
            .partition_point(|&v| v <= distance)
            .saturating_sub(1)
            .min(points.len() - 2);
        let t = (distance - lengths[j]) / (lengths[j + 1] - lengths[j]);
        result.push(add(points[j], mul(sub(points[j + 1], points[j]), t)));
    }
    result.push(*points.last().unwrap());
    Ok(result)
}

impl Spline {
    /// The nonzero basis weights at `t`, one per control point.
    pub fn basis(&self, t: f64) -> Vec<Term> {
        if self.closed {
            let position = t.rem_euclid(1.) * self.poles.len() as f64;
            let segment = position as isize;
            let u = position - segment as f64;
            let weights = [
                (1. - u).powi(3) / 6.,
                (3. * u.powi(3) - 6. * u * u + 4.) / 6.,
                (-3. * u.powi(3) + 3. * u * u + 3. * u + 1.) / 6.,
                u.powi(3) / 6.,
            ];
            let mut result: Vec<Term> = Vec::new();
            for (offset, weight) in weights.into_iter().enumerate() {
                let index =
                    (segment + offset as isize - 1).rem_euclid(self.poles.len() as isize) as usize;
                if let Some(term) = result.iter_mut().find(|term| term.index == index) {
                    term.weight += weight;
                } else {
                    result.push(Term { index, weight });
                }
            }
            return result;
        }
        let span = self
            .knots
            .partition_point(|&v| v <= t)
            .saturating_sub(1)
            .min(self.poles.len() - 1);
        let mut values = vec![0.; self.degree + 1];
        values[0] = 1.;
        let mut left = vec![0.; self.degree + 1];
        let mut right = left.clone();
        for j in 1..=self.degree {
            left[j] = t - self.knots[span + 1 - j];
            right[j] = self.knots[span + j] - t;
            let mut saved = 0.;
            for r in 0..j {
                let value = values[r] / (right[r + 1] + left[j - r]);
                values[r] = saved + right[r + 1] * value;
                saved = left[j - r] * value;
            }
            values[j] = saved;
        }
        values
            .into_iter()
            .enumerate()
            .map(|(i, weight)| Term {
                index: span - self.degree + i,
                weight,
            })
            .collect()
    }
    pub fn evaluate(&self, t: f64) -> Point {
        vector_sum(
            self.basis(t)
                .into_iter()
                .map(|term| mul(self.poles[term.index], term.weight)),
        )
    }
    pub fn fit(
        points: &[Point],
        controls: usize,
        closed: bool,
        budget: &Budget,
    ) -> Result<Self, Problem> {
        budget.check()?;
        if points.len() < 2 || points.iter().flatten().any(|v| !v.is_finite()) {
            return Err(Error::Invalid("Invalid spline source points").into());
        }
        if closed && !(3..points.len()).contains(&controls) {
            return Err(Problem::message(&format!(
                "A closed loop needs between 3 and {} control points. Zero-control straightening is only available for open paths.",
                points.len() - 1
            )));
        }
        if !closed && controls > points.len() - 2 {
            return Err(Problem::message(&format!(
                "This path has {} interior vertices. Use between 0 and {} control points.",
                points.len() - 2,
                points.len() - 2
            )));
        }
        let size = controls + if closed { 0 } else { 2 };
        let degree = 3.min(controls + 1);
        let knots = if closed {
            Vec::new()
        } else {
            std::iter::repeat_n(0., degree + 1)
                .chain((1..size - degree).map(|i| i as f64 / (size - degree) as f64))
                .chain(std::iter::repeat_n(1., degree + 1))
                .collect()
        };
        let mut spline = Self {
            poles: vec![points[0]; size],
            knots,
            degree,
            closed,
        };
        if !closed {
            spline.poles[size - 1] = *points.last().unwrap();
        }
        if !closed && controls == 0 {
            return Ok(spline);
        }
        let origin = points[0];
        let scale = python_sum(points.windows(2).map(|p| mathutils_length(sub(p[1], p[0]))));
        if !scale.is_finite() || scale <= 0. {
            return Err(if closed {
                Problem::message(
                    "The loop points all occupy the same position, or their coordinates are invalid. There is no curve to fit between them.",
                )
            } else {
                bad_points()
            });
        }
        let normalized: Vec<_> = points.iter().map(|&p| div(sub(p, origin), scale)).collect();
        if closed {
            let mut samples = resample(&normalized, 64.max(controls * 8) + 1, budget)?;
            samples.pop();
            // Keep each sparse row in insertion order, matching the periodic basis.
            let mut matrix = vec![Vec::<Term>::new(); controls];
            let mut rhs = vec![vec![0.; controls]; 3];
            for (step, sample) in samples.iter().enumerate() {
                if step % 256 == 0 {
                    budget.check()?;
                }
                let basis = spline.basis(step as f64 / samples.len() as f64);
                for &Term {
                    index: i,
                    weight: w,
                } in &basis
                {
                    for axis in 0..3 {
                        rhs[axis][i] += f64::from(sample[axis]) * w;
                    }
                    for &Term {
                        index: j,
                        weight: other,
                    } in &basis
                    {
                        if let Some(entry) = matrix[i].iter_mut().find(|entry| entry.index == j) {
                            entry.weight += w * other;
                        } else {
                            matrix[i].push(Term {
                                index: j,
                                weight: w * other,
                            });
                        }
                    }
                }
            }
            let solved = rhs
                .into_iter()
                .map(|values| periodic(&matrix, values, budget))
                .collect::<Result<Vec<_>, _>>()?;
            spline.poles = (0..controls)
                .map(|i| {
                    add(
                        origin,
                        mul(std::array::from_fn(|a| solved[a][i] as f32), scale),
                    )
                })
                .collect();
        } else {
            let samples = resample(&normalized, 64.max(size * 8), budget)?;
            let end = div(sub(*points.last().unwrap(), origin), scale);
            let mut matrix = vec![vec![0.; degree + 1]; controls];
            let mut rhs = vec![[0.; 3]; controls];
            for (step, &sample) in samples.iter().enumerate() {
                if step % 256 == 0 {
                    budget.check()?;
                }
                let basis = spline.basis(step as f64 / (samples.len() - 1) as f64);
                let residual = sub(
                    sample,
                    mul(
                        end,
                        python_sum(
                            basis
                                .iter()
                                .filter(|term| term.index == size - 1)
                                .map(|term| term.weight),
                        ),
                    ),
                );
                // Free control points, indexed from the first interior pole.
                let free: Vec<_> = basis
                    .into_iter()
                    .filter(|term| term.index > 0 && term.index < size - 1)
                    .map(|term| Term {
                        index: term.index - 1,
                        ..term
                    })
                    .collect();
                for &Term {
                    index: i,
                    weight: w,
                } in &free
                {
                    rhs[i] = add(rhs[i], mul(residual, w));
                    for &Term {
                        index: j,
                        weight: other,
                    } in &free
                    {
                        if j <= i {
                            matrix[i][i - j] += w * other;
                        }
                    }
                }
            }
            let mut lower = vec![vec![0.; degree + 1]; controls];
            for i in 0..controls {
                if i % 256 == 0 {
                    budget.check()?;
                }
                for j in i.saturating_sub(degree)..=i {
                    let value = matrix[i][i - j]
                        - python_sum(
                            (i.saturating_sub(degree).max(j.saturating_sub(degree))..j)
                                .map(|k| lower[i][i - k] * lower[j][j - k]),
                        );
                    if i == j {
                        if value <= 0. {
                            return Err(unstable(false));
                        }
                        lower[i][0] = value.sqrt();
                    } else {
                        lower[i][i - j] = value / lower[j][0];
                    }
                }
            }
            let mut solution = Vec::new();
            for i in 0..controls {
                if i % 256 == 0 {
                    budget.check()?;
                }
                let value = sub(
                    rhs[i],
                    vector_sum(
                        (i.saturating_sub(degree)..i).map(|j| mul(solution[j], lower[i][i - j])),
                    ),
                );
                solution.push(div(value, lower[i][0]));
            }
            for i in (0..controls).rev() {
                if i % 256 == 0 {
                    budget.check()?;
                }
                let following = vector_sum(
                    (i + 1..controls.min(i + degree + 1))
                        .map(|j| mul(solution[j], lower[j][j - i])),
                );
                solution[i] = div(sub(solution[i], following), lower[i][0]);
            }
            for (i, value) in solution.into_iter().enumerate() {
                spline.poles[i + 1] = add(origin, mul(value, scale));
            }
        }
        Ok(spline)
    }
    pub fn sample(&self, size: usize, budget: &Budget) -> Result<Vec<Point>, Problem> {
        let controls = self.poles.len() - if self.closed { 0 } else { 2 };
        let mut result = if controls == 0 {
            (0..size)
                .map(|i| {
                    add(
                        self.poles[0],
                        mul(
                            sub(*self.poles.last().unwrap(), self.poles[0]),
                            i as f64 / (size - 1) as f64,
                        ),
                    )
                })
                .collect()
        } else {
            let count = 128.max(16 * size).max(32 * (controls + 1));
            let mut samples = Vec::with_capacity(count);
            for i in 0..count {
                if i % 256 == 0 {
                    budget.check()?;
                }
                samples.push(self.evaluate(i as f64 / (count - 1) as f64));
            }
            resample(&samples, size, budget)?
        };
        if self.closed {
            result[size - 1] = result[0];
        } else {
            result[0] = self.poles[0];
            result[size - 1] = *self.poles.last().unwrap();
        }
        Ok(result)
    }
    pub fn fractions(&self, fractions: &[f64], budget: &Budget) -> Result<Vec<Point>, Problem> {
        if !self.closed && self.poles.len() == 2 {
            let mut result: Vec<_> = fractions
                .iter()
                .map(|&f| add(self.poles[0], mul(sub(self.poles[1], self.poles[0]), f)))
                .collect();
            result[0] = self.poles[0];
            *result.last_mut().unwrap() = self.poles[1];
            return Ok(result);
        }
        let count = 128.max(32 * (self.poles.len() + 1));
        let mut table = Vec::with_capacity(count);
        for i in 0..count {
            if i % 256 == 0 {
                budget.check()?;
            }
            table.push(self.evaluate(i as f64 / (count - 1) as f64));
        }
        let mut arcs = vec![0.];
        for p in table.windows(2) {
            arcs.push(arcs.last().unwrap() + mathutils_length(sub(p[1], p[0])));
        }
        let mut result = Vec::with_capacity(fractions.len());
        for (i, &fraction) in fractions.iter().enumerate() {
            if i % 256 == 0 {
                budget.check()?;
            }
            let distance = if self.closed {
                fraction.rem_euclid(1.)
            } else {
                fraction
            } * arcs[count - 1];
            let j = arcs
                .partition_point(|&a| a <= distance)
                .saturating_sub(1)
                .min(count - 2);
            let span = arcs[j + 1] - arcs[j];
            let share = if span > 0. {
                (distance - arcs[j]) / span
            } else {
                0.
            };
            let a = j as f64 / (count - 1) as f64;
            let b = (j + 1) as f64 / (count - 1) as f64;
            result.push(self.evaluate(a + (b - a) * share));
        }
        if self.closed {
            *result.last_mut().unwrap() = result[0];
        } else {
            result[0] = self.poles[0];
            *result.last_mut().unwrap() = *self.poles.last().unwrap();
        }
        Ok(result)
    }
    pub fn original_fractions(
        &self,
        points: &[Point],
        budget: &Budget,
    ) -> Result<Vec<Point>, Problem> {
        let lengths: Vec<_> = points
            .windows(2)
            .map(|p| mathutils_length(sub(p[1], p[0])))
            .collect();
        let total = python_sum(lengths.iter().copied());
        if !total.is_finite() || total <= 0. {
            return Err(bad_points());
        }
        let minimum = 0.02 / lengths.len() as f64;
        let mut fractions = vec![0.];
        for length in lengths {
            fractions.push(fractions.last().unwrap() + (length / total).max(minimum));
        }
        let total = *fractions.last().unwrap();
        for value in &mut fractions {
            *value /= total;
        }
        self.fractions(&fractions, budget)
    }
}
fn periodic(matrix: &[Vec<Term>], rhs: Vec<f64>, budget: &Budget) -> Result<Vec<f64>, Problem> {
    let mut result = vec![0.; rhs.len()];
    let mut residual = rhs.clone();
    let mut direction = rhs;
    let mut squared = python_sum(residual.iter().map(|v| v * v));
    let tolerance = squared * 1e-24;
    if squared == 0. {
        return Ok(result);
    }
    for _ in 0..32.max(4 * result.len()) {
        budget.check()?;
        let product: Vec<_> = matrix
            .iter()
            .map(|row| python_sum(row.iter().map(|term| term.weight * direction[term.index])))
            .collect();
        let denominator = python_sum(direction.iter().zip(&product).map(|(a, b)| a * b));
        if denominator <= 0. {
            break;
        }
        let step = squared / denominator;
        for i in 0..result.len() {
            result[i] += step * direction[i];
            residual[i] -= step * product[i];
        }
        let updated = python_sum(residual.iter().map(|v| v * v));
        if updated <= tolerance {
            return Ok(result);
        }
        for i in 0..direction.len() {
            direction[i] = residual[i] + updated / squared * direction[i];
        }
        squared = updated;
    }
    Err(unstable(true))
}
