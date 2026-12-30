// SPDX-License-Identifier: CC0-1.0
//! The fill settings that name a choice or give a number: loop count, coarseness and the
//! face count a fill aims for.

/// The concentric loops a request asks for.
#[derive(Clone, Copy, Debug, Default, Eq, Hash, PartialEq)]
pub enum Loops {
    /// The fill settles on its own count.
    #[default]
    Automatic,
    Count(usize),
}

impl Loops {
    pub fn count(self) -> Option<usize> {
        match self {
            Self::Automatic => None,
            Self::Count(count) => Some(count),
        }
    }
}

/// The count a `FaceTarget` factor multiplies.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Reference {
    /// The faces replaced. Only a Density request, which asks for a share of them, uses it.
    Source,
    /// Square faces as wide as the border's mean edge, whatever faces the source has.
    Border,
}

/// The face count a fill aims for, as a multiple of a reference count.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FaceTarget {
    pub factor: f64,
    pub reference: Reference,
    /// How many border edges long the cells should be.
    pub spacing: usize,
    /// The counts a Denser or Looser step accepts, as shares of the faces replaced.
    pub interval: Option<[f64; 2]>,
}

impl FaceTarget {
    /// The target of a fill with no Density request.
    pub const BORDER: Self = Self {
        factor: 1.,
        reference: Reference::Border,
        spacing: 1,
        interval: None,
    };

    /// `factor` times the faces replaced, as a Density request asks.
    pub fn source(factor: f64) -> Self {
        Self {
            factor,
            reference: Reference::Source,
            spacing: 1,
            interval: None,
        }
    }

    /// This target at rows `spacing` edges apart.
    pub fn spaced(self, spacing: usize) -> Self {
        Self {
            factor: self.factor / spacing as f64,
            spacing,
            ..self
        }
    }
}

/// The coarseness of one fill: Simple Fill's plain grid, or rows this many edges apart.
#[derive(Clone, Copy, Debug, Eq, Ord, PartialEq, PartialOrd)]
pub enum Level {
    Simple,
    Spacing(usize),
}

/// The coarseness a request asks for: one level, or the best one no coarser than `coarsest`.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Coarseness {
    Automatic { coarsest: usize },
    Level(Level),
}

impl Coarseness {
    pub fn automatic(self) -> bool {
        matches!(self, Self::Automatic { .. })
    }

    /// The coarsest spacing a search tries.
    pub fn coarsest(self) -> usize {
        match self {
            Self::Automatic { coarsest } => coarsest,
            Self::Level(_) => self.row_spacing(),
        }
    }

    /// The requests whose fills compete for this one on a border of `rim` edges, coarsest
    /// first. Automatic compares every level the border admits and lists itself last, for
    /// full resolution. One level stands alone.
    pub fn alternatives(self, rim: usize) -> Vec<Self> {
        let coarser = match self {
            Self::Automatic { coarsest } if rim > 4 => coarsest.min(rim / 4),
            _ => 1,
        };
        (2..=coarser)
            .rev()
            .map(|spacing| Self::Level(Level::Spacing(spacing)))
            .chain([self])
            .collect()
    }

    /// The spacing of rows that set their density directly: full resolution unless one
    /// spacing was requested.
    pub fn row_spacing(self) -> usize {
        match self {
            Self::Level(Level::Spacing(spacing)) => spacing,
            Self::Level(Level::Simple) | Self::Automatic { .. } => 1,
        }
    }
}
