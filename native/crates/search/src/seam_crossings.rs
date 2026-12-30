// SPDX-License-Identifier: CC0-1.0
//! How well a fill's rows continue across the borders between its materials.
use crate::{
    Point64,
    budget::Budget,
    errors::Error,
    vector::{dot, edge, sub},
};
use std::collections::{BTreeMap, BTreeSet};

pub fn unit(v: Point64) -> Point64 {
    let length = dot(v, v).sqrt().max(1e-30);
    v.map(|x| x / length)
}

fn sides(face: &[usize]) -> impl Iterator<Item = (usize, usize)> + '_ {
    (0..face.len()).map(|i| (face[i], face[(i + 1) % face.len()]))
}

pub struct Station {
    pub vertex: usize,
    pub along: [usize; 2],
    pub across: [usize; 2],
}
impl Station {
    pub fn skew(&self, points: &[Point64], t: Point64) -> f64 {
        self.across
            .iter()
            .map(|&u| dot(t, unit(sub(points[u], points[self.vertex]))))
            .sum()
    }
}

pub struct Stations {
    pub incident: Vec<BTreeSet<usize>>,
    pub shared: Vec<bool>,
    pub regular: Vec<Station>,
    interrupted: usize,
}

impl Stations {
    /// Mean disagreement of signed tangent components. A missing continuation
    /// costs one full component so deleting a difficult crossing isn't free.
    pub fn cost(&self, points: &[Point64]) -> f64 {
        let mut total = self.interrupted as f64;
        for station in &self.regular {
            let [a, b] = station.along;
            total += station.skew(points, unit(sub(points[b], points[a]))).abs();
        }
        total / (self.regular.len() + self.interrupted).max(1) as f64
    }
}

/// What a finished fill pays for its rows bending or stopping at material borders
/// (`Stations::cost`); nothing with a single material. `rim` counts its fixed vertices.
pub fn cost(
    points: &[Point64],
    faces: &[Vec<usize>],
    labels: &[i32],
    rim: usize,
    budget: &Budget,
) -> Result<f64, Error> {
    if labels.iter().all(|&label| label == labels[0]) {
        return Ok(0.);
    }
    Ok(stations(points.len(), faces, labels, rim, budget)?.cost(points))
}

pub fn stations(
    vertices: usize,
    faces: &[Vec<usize>],
    labels: &[i32],
    rim: usize,
    budget: &Budget,
) -> Result<Stations, Error> {
    let mut owners = BTreeMap::new();
    let mut incident = vec![BTreeSet::new(); vertices];
    let mut slots = vec![BTreeSet::new(); vertices];
    for (face, &slot) in faces.iter().zip(labels) {
        budget.check()?;
        for (a, b) in sides(face) {
            incident[a].insert(b);
            incident[b].insert(a);
            slots[a].insert(slot);
            owners
                .entry(edge(a, b))
                .and_modify(|s| {
                    if *s != Some(slot) {
                        *s = None
                    }
                })
                .or_insert(Some(slot));
        }
    }
    let mut regular = Vec::new();
    let mut interrupted = 0;
    for v in rim..vertices {
        budget.check()?;
        if slots[v].len() != 2 {
            continue;
        }
        let (along, across): (Vec<_>, Vec<_>) = incident[v]
            .iter()
            .copied()
            .partition(|&w| owners[&edge(v, w)].is_none());
        if let ([a, b], [x, y]) = (along.as_slice(), across.as_slice())
            && owners[&edge(v, *x)] != owners[&edge(v, *y)]
        {
            regular.push(Station {
                vertex: v,
                along: [*a, *b],
                across: [*x, *y],
            });
        } else {
            interrupted += 1;
        }
    }
    Ok(Stations {
        incident,
        shared: slots.iter().map(|s| s.len() > 1).collect(),
        regular,
        interrupted,
    })
}
