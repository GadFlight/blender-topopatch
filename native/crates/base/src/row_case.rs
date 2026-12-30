// SPDX-License-Identifier: CC0-1.0
//! What a row of one mesh is to another mesh: a separate named answer for each relation, so
//! that "created by the fill", "removed by the fill" and "without a mirror partner" are
//! different types and no answer is a number with a reserved value.

/// One relation's answer for a row. `RowMap` stores answers through this trait; other code
/// matches the variants or asks for the row by name (`source`, `kept`, `partner`).
pub trait RowCase: Copy + PartialEq + std::fmt::Debug {
    fn from_row(row: Option<usize>) -> Self;
    fn row(self) -> Option<usize>;
}

/// Where an element of a composed mesh or a virtual graph comes from. `Created` sorts first,
/// so a stable sort keeps created elements in insertion order ahead of captured ones.
#[derive(Clone, Copy, Debug, Eq, Hash, Ord, PartialEq, PartialOrd)]
pub enum Provenance {
    /// A layout made it.
    Created,
    /// It is this row of the source.
    Source(usize),
}

/// What became of a source element in a composed mesh.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Fate {
    /// The fill replaced it.
    Removed,
    /// It is this row of the composed mesh.
    Kept(usize),
}

/// What a vertex is across one mirror axis.
#[derive(Clone, Copy, Debug, Eq, Ord, PartialEq, PartialOrd)]
pub enum Mirrored {
    /// No vertex was matched to it.
    Unpaired,
    /// This row is its mirror image; a vertex on the plane is its own.
    Partner(usize),
}

macro_rules! row_case {
    ($case:ident, $present:ident, $absent:ident, $name:ident, $doc:literal) => {
        impl RowCase for $case {
            fn from_row(row: Option<usize>) -> Self {
                row.map_or(Self::$absent, Self::$present)
            }
            fn row(self) -> Option<usize> {
                self.$name()
            }
        }
        impl $case {
            #[doc = $doc]
            pub fn $name(self) -> Option<usize> {
                match self {
                    Self::$present(row) => Some(row),
                    Self::$absent => None,
                }
            }
        }
    };
}
row_case!(
    Provenance,
    Source,
    Created,
    source,
    "The source row, unless a layout created the element."
);
row_case!(
    Fate,
    Kept,
    Removed,
    kept,
    "The composed row, unless the fill removed the element."
);
row_case!(
    Mirrored,
    Partner,
    Unpaired,
    partner,
    "The mirror partner, unless the vertex has none."
);
