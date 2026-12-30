// SPDX-License-Identifier: CC0-1.0
//! The regions a fill request routes to: bands with their rims, their mirrored copies and
//! disk regions.
use std::collections::BTreeMap;

/// A band's rims and faces.
#[derive(Clone, Debug)]
pub struct Band {
    pub rims: Vec<Vec<usize>>,
    pub faces: Vec<usize>,
}

/// A distinct mirrored copy of a band: its axes mask, rims and faces.
#[derive(Clone, Debug)]
pub struct BandCopy {
    pub mask: u8,
    pub rims: Vec<Vec<usize>>,
    pub faces: Vec<usize>,
}

/// A reflected copy of the first band's rim: its axes mask and each rim vertex's image.
#[derive(Clone, Debug)]
pub struct ReflectedRim {
    pub mask: u8,
    /// Rim vertex → its image under `mask`.
    pub images: BTreeMap<usize, usize>,
}

/// A disk region: its rim and faces.
#[derive(Clone, Debug)]
pub struct Region {
    pub ring: Vec<usize>,
    pub faces: Vec<usize>,
}
