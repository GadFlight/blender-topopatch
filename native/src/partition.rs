//! Boundary partition ranking and lazy coarse layout descriptors, retained by the queue.
use crate::Point;
use crate::errors::Error;
use crate::layout::{Spec, Transition};
use crate::vector::{mathutils_dot, mathutils_length, mathutils_normalized, sub};
use pyo3::prelude::*;
use std::collections::BTreeSet;

pub(crate) type RankedPartition = (f64, usize, usize, usize);

#[cfg(test)]
#[path = "../../tests/native_partitions.rs"]
mod tests;

pub(crate) fn regular_key(width: usize, height: usize, start: usize) -> [usize; 4] {
    let count = 2 * (width + height);
    let mut corners = [0, width, width + height, 2 * width + height].map(|i| (start + i) % count);
    corners.sort_unstable();
    corners
}

#[pyfunction]
pub(crate) fn boundary_partitions(
    py: Python<'_>,
    points: Vec<Point>,
    valences: Vec<usize>,
    reductions: Vec<usize>,
    seconds: Option<f64>,
) -> PyResult<Vec<Vec<RankedPartition>>> {
    if !crate::budget::valid_seconds(seconds) {
        return Err(Error::Invalid("Invalid partition deadline").into());
    }
    let budget = crate::budget::Budget::start(seconds);
    py.detach(|| {
        reductions
            .iter()
            .map(|&reduction| ranked(&points, &valences, reduction, &|| budget.check()))
            .collect::<Result<Vec<_>, Error>>()
    })
    .map_err(PyErr::from)
}

pub(crate) fn ranked(
    ring: &[Point],
    valences: &[usize],
    reduction: usize,
    check: &dyn Fn() -> Result<(), Error>,
) -> Result<Vec<RankedPartition>, Error> {
    check()?;
    let count = ring.len();
    if count < 4
        || valences.len() != count
        || reduction > count
        || ring.iter().flatten().any(|v| !v.is_finite())
    {
        return Err(Error::Invalid("Invalid boundary partition input"));
    }
    let mut lengths: Vec<_> = (0..count)
        .map(|i| mathutils_length(sub(ring[(i + 1) % count], ring[i])))
        .collect();
    lengths.sort_by(f64::total_cmp);
    let spacing = if count.is_multiple_of(2) {
        (lengths[count / 2 - 1] + lengths[count / 2]) / 2.
    } else {
        lengths[count / 2]
    };
    let corners: Vec<_> = (0..count)
        .map(|i| {
            mathutils_dot(
                mathutils_normalized(sub(ring[(i + count - 1) % count], ring[i])),
                mathutils_normalized(sub(ring[(i + 1) % count], ring[i])),
            )
            .abs()
        })
        .collect();
    let joined: Vec<_> = valences.iter().map(|&v| (v as f64 - 4.).powi(2)).collect();
    let mut ranked = Vec::new();
    for width in (reduction + 1).max(1)..count / 2 {
        check()?;
        let height = (count - 2 * width + reduction) / 2;
        if height == 0 {
            continue;
        }
        let lower = width - reduction;
        for start in 0..count {
            if start % 256 == 0 {
                check()?;
            }
            let indices =
                [0, width, width + height, width + height + lower].map(|i| (start + i) % count);
            let corner: f64 = indices.iter().map(|&i| corners[i]).sum();
            let joined: f64 = indices.iter().map(|&i| joined[i]).sum::<f64>() / 4.;
            let length = mathutils_length(sub(ring[indices[1]], ring[indices[0]]));
            let aspect = (length.max(1e-15) / (width as f64 * spacing).max(1e-15))
                .ln()
                .abs();
            ranked.push((corner + 0.25 * joined + aspect, start, width, height));
        }
    }
    ranked.sort_by(|a, b| {
        a.0.total_cmp(&b.0)
            .then_with(|| (a.1, a.2, a.3).cmp(&(b.1, b.2, b.3)))
    });
    check()?;
    Ok(ranked)
}

fn locations(width: usize, span: usize) -> BTreeSet<usize> {
    BTreeSet::from([0, (width - span) / 2, width - span])
}

pub(crate) fn separated(width: usize, row: usize, change: i32, inset: usize) -> [Transition; 2] {
    [(row, change, inset, 3), (row, change, width - 3 - inset, 3)]
}

fn transitions(width: usize, height: usize, reduction: usize) -> Vec<Vec<Transition>> {
    let mut variants = Vec::new();
    if reduction == 0 {
        variants.push(Vec::new());
    } else if reduction == 2 {
        for row in BTreeSet::from([0, height / 2, height - 1]) {
            for span in 3..=5.min(width) {
                for location in locations(width, span) {
                    variants.push(vec![(row, -2, location, span)]);
                }
            }
        }
    } else if reduction == 4 && width >= 7 {
        for row in BTreeSet::from([0, height / 2, height - 1]) {
            for inset in BTreeSet::from([0, (width - 7) / 2]) {
                variants.push(separated(width, row, -2, inset).to_vec());
            }
        }
    }
    if reduction == 0 && width >= 3 && height >= 2 {
        let pairs = BTreeSet::from([
            (0, height - 1),
            (height / 3, (height / 3 + 1).max(2 * height / 3)),
        ]);
        for span in 3..=5.min(width) {
            for first in locations(width, span) {
                for second in locations(width, span) {
                    for &(top, bottom) in &pairs {
                        variants.push(vec![(top, -2, first, span), (bottom, 2, second, span)]);
                    }
                }
            }
        }
    }
    variants
}

#[derive(Clone)]
pub(crate) struct Specs {
    ordered: std::sync::Arc<Vec<(usize, usize, usize, usize)>>,
    cursor: usize,
    variants: std::vec::IntoIter<Vec<Transition>>,
    regular: bool,
    remaining: usize,
    rectangles: Option<(usize, usize)>,
    seen_regular: BTreeSet<[usize; 4]>,
}

impl Specs {
    pub(crate) fn rectangles(count: usize) -> Self {
        Self {
            ordered: std::sync::Arc::new(Vec::new()),
            cursor: 0,
            variants: Vec::new().into_iter(),
            regular: true,
            remaining: usize::MAX,
            rectangles: Some((count, 0)),
            seen_regular: BTreeSet::new(),
        }
    }
    pub(crate) fn new(
        ring: &[Point],
        regular: bool,
        limit: Option<usize>,
        check: &dyn Fn() -> Result<(), Error>,
    ) -> Result<Self, Error> {
        let mut initial = Vec::new();
        let mut deferred = Vec::new();
        let valences = vec![3; ring.len()];
        for reduction in if regular { &[0][..] } else { &[0, 2][..] } {
            for (index, (score, start, width, height)) in
                ranked(ring, &valences, *reduction, check)?
                    .into_iter()
                    .enumerate()
            {
                if index < 12 {
                    initial.push((*reduction, start, width, height));
                } else {
                    deferred.push((score, *reduction, start, width, height));
                }
            }
        }
        deferred.sort_by(|a, b| {
            a.0.total_cmp(&b.0)
                .then_with(|| (a.1, a.2, a.3, a.4).cmp(&(b.1, b.2, b.3, b.4)))
        });
        initial.extend(deferred.into_iter().map(|(_, r, s, w, h)| (r, s, w, h)));
        Ok(Self {
            ordered: std::sync::Arc::new(initial),
            cursor: 0,
            variants: Vec::new().into_iter(),
            regular,
            remaining: limit.unwrap_or(usize::MAX),
            rectangles: None,
            seen_regular: BTreeSet::new(),
        })
    }

    pub(crate) fn full_plan(
        ring: &[Point],
        valences: &[usize],
        check: &dyn Fn() -> Result<(), Error>,
    ) -> Result<(Vec<Spec>, Self, usize), Error> {
        let mut initial = Vec::new();
        let mut deferred = Vec::new();
        let mut seen_regular = BTreeSet::new();
        for reduction in [0, 2, 4] {
            for (index, (score, start, width, height)) in ranked(ring, valences, reduction, check)?
                .into_iter()
                .filter(|p| reduction != 4 || p.2 >= 7)
                .enumerate()
            {
                if index < 12 {
                    for edits in transitions(width, height, reduction) {
                        check()?;
                        if edits.is_empty()
                            && !seen_regular.insert(regular_key(width, height, start))
                        {
                            continue;
                        }
                        initial.push((width, height, edits, start));
                    }
                } else {
                    deferred.push((score, reduction, start, width, height));
                }
            }
        }
        deferred.sort_by(|a, b| {
            a.0.total_cmp(&b.0)
                .then((a.1, a.2, a.3, a.4).cmp(&(b.1, b.2, b.3, b.4)))
        });
        let count = deferred.len();
        let specs = Self {
            ordered: std::sync::Arc::new(
                deferred
                    .into_iter()
                    .map(|(_, r, s, w, h)| (r, s, w, h))
                    .collect(),
            ),
            cursor: 0,
            variants: Vec::new().into_iter(),
            regular: false,
            remaining: usize::MAX,
            rectangles: None,
            seen_regular,
        };
        Ok((initial, specs, count))
    }

    pub(crate) fn next(&mut self) -> Option<Spec> {
        while let Some((count, cursor)) = &mut self.rectangles {
            let width = *cursor / *count + 1;
            if width >= *count / 2 {
                return None;
            }
            let start = *cursor % *count;
            *cursor += 1;
            let height = *count / 2 - width;
            if self.seen_regular.insert(regular_key(width, height, start)) {
                return Some((width, height, Vec::new(), start));
            }
        }
        if self.remaining == 0 {
            return None;
        }
        loop {
            if let Some(transitions) = self.variants.next() {
                let (_, start, width, height) = self.ordered[self.cursor - 1];
                if transitions.is_empty()
                    && !self.seen_regular.insert(regular_key(width, height, start))
                {
                    continue;
                }
                self.remaining -= 1;
                return Some((width, height, transitions, start));
            }
            let &(reduction, _, width, height) = self.ordered.get(self.cursor)?;
            self.cursor += 1;
            self.variants = if self.regular {
                vec![Vec::new()]
            } else {
                transitions(width, height, reduction)
            }
            .into_iter();
        }
    }
}
