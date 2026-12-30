// SPDX-License-Identifier: CC0-1.0
//! The 3D surface field of a protected band between its two fixed borders.
use crate::{
    Point,
    budget::Budget,
    errors::Error,
    mesh_input::MeshInput,
    row_mesh::Ground,
    surface_field::{SideStation, SurfaceField},
};
use std::collections::{BTreeSet, HashMap, VecDeque};
use std::sync::Arc;

/// The vertices on the mirror plane that existing edges join from `a` to `b`.
fn seam(
    points: &[Point],
    neighbors: &[BTreeSet<usize>],
    axis: usize,
    a: usize,
    b: usize,
    budget: &Budget,
) -> Result<Vec<SideStation>, Error> {
    let mut previous = vec![None; points.len()];
    let mut seen = vec![false; points.len()];
    seen[a] = true;
    let mut pending = VecDeque::from([a]);
    while !seen[b]
        && let Some(v) = pending.pop_front()
    {
        budget.check()?;
        for &other in &neighbors[v] {
            if points[other][axis].abs() <= (crate::reflection::MIRROR_DISTANCE as f32)
                && !seen[other]
            {
                seen[other] = true;
                previous[other] = Some(v);
                pending.push_back(other);
            }
        }
    }
    if !seen[b] {
        return Err(Error::Solve {
            message: "The protected band needs an existing edge seam on the symmetry plane. Source faces are not split.",
            reasons: 0,
        });
    }
    let mut vertex = b;
    let mut stations = vec![b];
    while let Some(parent) = previous[vertex] {
        stations.push(parent);
        vertex = parent;
    }
    Ok(stations
        .into_iter()
        .map(|vertex| SideStation {
            vertex,
            height: None,
        })
        .collect())
}

/// How many even heights the row spacing is measured at.
const TRAVEL_STEPS: usize = 256;

/// A band's surface field with its rows an even distance apart on the surface. The field
/// rises fastest beside a small border or a narrow part, so rows at even field heights
/// would crowd there.
pub struct BandField {
    field: SurfaceField,
    travel: Vec<f64>,
}

impl BandField {
    fn new(field: SurfaceField, budget: &Budget) -> Result<Self, Error> {
        let travel = field.travel(TRAVEL_STEPS, budget)?;
        Ok(Self { field, travel })
    }

    /// The source point at `along` in [0, 1] and `across` of the way between the borders.
    /// `spaced` asks for rows spaced by arc length.
    pub fn place(
        &self,
        along: f64,
        across: f64,
        spaced: bool,
        budget: &Budget,
    ) -> Result<Point, Error> {
        self.field.place(along, self.height(across), spaced, budget)
    }

    /// Rows are spaced by arc length even when that is not asked for.
    pub fn folded(&self) -> bool {
        self.field.folded
    }

    fn height(&self, across: f64) -> f64 {
        if across <= 0. || across >= 1. {
            return across;
        }
        let i = self
            .travel
            .partition_point(|&t| t < across)
            .clamp(1, TRAVEL_STEPS);
        let (low, high) = (self.travel[i - 1], self.travel[i]);
        let share = if high > low {
            (across - low) / (high - low)
        } else {
            0.
        };
        (i as f64 - 1. + share) / TRAVEL_STEPS as f64
    }
}

/// The part of a band its fields are solved on, prepared once for every way its borders can
/// correspond.
pub struct Domain {
    ground: Arc<Ground>,
    points: Vec<Point>,
    /// Each source vertex's place in `points`.
    indices: HashMap<usize, usize>,
    axis: Option<usize>,
    neighbors: Vec<BTreeSet<usize>>,
}

impl Domain {
    /// With `axis`, the half band on the positive side of that mirror plane; otherwise the
    /// closed band.
    pub fn new(
        mesh: &MeshInput,
        faces: &[usize],
        axis: Option<usize>,
        budget: &Budget,
    ) -> Result<Self, Error> {
        budget.check()?;
        let corners = |f: usize| mesh.topology.face_vertices(f);
        let selected: Vec<_> = faces
            .iter()
            .copied()
            .filter(|&f| {
                axis.is_none_or(|axis| {
                    corners(f).iter().all(|&v| {
                        mesh.positions[v as usize * 3 + axis]
                            >= -(crate::reflection::MIRROR_DISTANCE as f32)
                    })
                })
            })
            .collect();
        let vertices: BTreeSet<_> = selected
            .iter()
            .flat_map(|&f| corners(f).iter().map(|&v| v as usize))
            .collect();
        let points: Vec<Point> = vertices.iter().map(|&v| mesh.point(v)).collect();
        let indices: HashMap<_, _> = vertices.into_iter().zip(0..).collect();
        let polygons: Vec<Vec<_>> = selected
            .iter()
            .map(|&f| corners(f).iter().map(|&v| indices[&(v as usize)]).collect())
            .collect();
        let mut neighbors = Vec::new();
        if axis.is_some() {
            neighbors.resize(points.len(), BTreeSet::new());
            for face in &polygons {
                for (i, &a) in face.iter().enumerate() {
                    let b = face[(i + 1) % face.len()];
                    neighbors[a].insert(b);
                    neighbors[b].insert(a);
                }
            }
        }
        Ok(Self {
            ground: Ground::new(points.clone(), &polygons, axis.as_slice(), budget)?,
            points,
            indices,
            axis,
            neighbors,
        })
    }

    /// The field between `lower` and `upper`, which index `rim`. A half band's runs between
    /// its two seams on the mirror plane.
    pub fn field(
        &self,
        lower: &[usize],
        upper: &[usize],
        rim: &[usize],
        budget: &Budget,
    ) -> Result<BandField, Error> {
        let rows = |ring: &[usize]| -> Result<Vec<usize>, Error> {
            ring.iter()
                .map(|&v| {
                    self.indices.get(&rim[v]).copied().ok_or(Error::Solve {
                        message: "Topopatch could not trace the fixed border through the selected band faces.",
                        reasons: 0,
                    })
                })
                .collect()
        };
        let (bottom, top) = (rows(lower)?, rows(upper)?);
        let field = if let Some(axis) = self.axis {
            let side = |a, b| seam(&self.points, &self.neighbors, axis, a, b, budget);
            let left = side(bottom[0], top[0])?;
            let right = side(bottom[bottom.len() - 1], top[top.len() - 1])?;
            SurfaceField::open(self.ground.clone(), &bottom, &top, [&left, &right], budget)?
        } else {
            SurfaceField::closed(self.ground.clone(), &bottom, &top, budget)?
        };
        BandField::new(field, budget)
    }
}
