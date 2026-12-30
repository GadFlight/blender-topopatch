// SPDX-License-Identifier: CC0-1.0
//! The fill every generator produces and the candidate audit records.
use crate::Point;

/// A fill: its first `boundary` points are the ring, in ring order.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Input {
    pub boundary: usize,
    pub points: Vec<Point>,
    pub faces: Vec<Vec<usize>>,
}
