// SPDX-License-Identifier: CC0-1.0
//! Topopatch engine foundations: points and vector arithmetic, failures, budgets, the
//! candidate audit, fill scoring and the face checks every later stage shares.
pub mod budget;
pub mod candidate_archive;
pub mod candidate_audit;
pub mod circle_fit;
pub mod digest;
pub mod domains;
pub mod errors;
pub mod face_checks;
pub mod fill;
pub mod fill_options;
pub mod fill_score;
pub mod orbits;
pub mod row_case;
pub mod screening;
pub mod tessellation;
pub mod validation;
pub mod vector;
pub mod virtual_graph;

pub type Point = [f32; 3];
pub type Point64 = [f64; 3];
/// An f64 point as the tuple PyO3 converts to and from a Python `(x, y, z)`.
pub type PointTuple64 = (f64, f64, f64);

/// A vertex and the position it has or should take.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Position {
    pub vertex: usize,
    pub point: Point,
}

impl Position {
    pub fn new(vertex: usize, point: Point) -> Self {
        Self { vertex, point }
    }

    /// Pair each vertex with the point at the same place in `points`.
    pub fn zip(
        vertices: impl IntoIterator<Item = usize>,
        points: impl IntoIterator<Item = Point>,
    ) -> impl Iterator<Item = Self> {
        vertices
            .into_iter()
            .zip(points)
            .map(|(vertex, point)| Self { vertex, point })
    }

    /// Whether the vertex is one of `vertices` and the point is finite.
    pub fn fits(&self, vertices: usize) -> bool {
        self.vertex < vertices && self.point.iter().all(|x| x.is_finite())
    }
}

macro_rules! position_maps {
    ($($map:ident),*) => {$(
        impl FromIterator<Position> for std::collections::$map<usize, Point> {
            fn from_iter<I: IntoIterator<Item = Position>>(positions: I) -> Self {
                positions.into_iter().map(|p| (p.vertex, p.point)).collect()
            }
        }

        impl Extend<Position> for std::collections::$map<usize, Point> {
            fn extend<I: IntoIterator<Item = Position>>(&mut self, positions: I) {
                self.extend(positions.into_iter().map(|p| (p.vertex, p.point)));
            }
        }
    )*};
}
// Positions collect into a vertex-to-point map, the later of two entries winning.
position_maps!(HashMap, BTreeMap);
