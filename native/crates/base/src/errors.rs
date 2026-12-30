// SPDX-License-Identifier: CC0-1.0
//! Typed numerical, cancellation and invariant failures shared by native entry points.
use std::any::Any;
use std::borrow::Cow;
use std::fmt;

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Error {
    Timeout,
    Cancelled,
    Mismatch,
    Reflection,
    /// A numerical refusal.
    Solve {
        message: &'static str,
        /// Reason bits tagged on the Python exception; 0 when Python needs only the message.
        reasons: u8,
    },
    Invalid(&'static str),
    Panicked,
    Disconnected,
}

/// The Python exception class a `Fault` is raised as.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FaultKind {
    /// `SolveError`: a numerical refusal.
    Solve,
    /// `ValueError`: an invalid request or input.
    Invalid,
    /// `TimeoutError`: the search deadline expired.
    Timeout,
    /// `EngineError`: an invariant failure of the engine itself.
    Engine,
    /// `ReflectionError`: missing or conflicting mirror matches.
    Reflection,
}

/// What the engine knows about a failure beyond its message. Python reads it as `Failure`.
#[derive(Default)]
pub struct Details {
    pub symmetry: bool,
    pub symmetry_mismatch: bool,
    pub projection_started: bool,
    pub path_fit: bool,
    pub spline_fit: bool,
    pub conformed: usize,
    pub source_reflection_vertex: Option<usize>,
    pub region_number: Option<usize>,
    pub projection_status: Option<ProjectionMisses>,
    /// `reason` bits: this refusal's own, or of every refusal an aggregate lists.
    pub reasons: u8,
    pub diagnostic: Option<String>,
    pub vertices: Option<Vec<usize>>,
    pub constraint_rows: Option<Vec<i32>>,
    /// The orbit projection's failure: its kind, its vertices and the offending distance.
    pub projection_failure: Option<crate::orbits::Failure>,
    /// An incomplete repair (Python's `RepairFailure`), as the binding's `IncompleteRepair`:
    /// its owner belongs to a crate above this one.
    pub repair: Option<Box<dyn Any + Send + Sync>>,
    pub constraint_face: Option<String>,
    pub pinned_face: Option<PinnedFace>,
    /// Each attempted band relaxation step with the reason of the face that refused it.
    pub band_steps: Option<Vec<BandStep>>,
}

/// How many projected points missed the source surface and how many landed outside it.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ProjectionMisses {
    pub missed: usize,
    pub outside: usize,
}

/// An invalid fixed face: whether it is inside the patch and why its check fails.
#[derive(Clone, Debug)]
pub struct PinnedFace {
    pub inside: bool,
    pub reason: String,
}

/// One attempted band relaxation step: its fraction of the full step and the reason of the
/// face that refused it, `None` when the relaxed band folds.
#[derive(Clone, Debug)]
pub struct BandStep {
    pub fraction: f64,
    pub refusal: Option<String>,
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.message())
    }
}

impl Error {
    /// The message Python's exception carries.
    pub fn message(&self) -> &'static str {
        match self {
            Self::Timeout => "Native search deadline expired",
            Self::Cancelled => "Native queue cancelled",
            Self::Mismatch => "Reflection correspondence mismatch",
            Self::Reflection => {
                "Some vertices have missing or conflicting mirror matches. Enable Ignore Symmetry to work on the selection alone."
            }
            Self::Solve { message, .. } | Self::Invalid(message) => message,
            Self::Panicked => "Native queue worker panicked",
            Self::Disconnected => "Native queue disconnected",
        }
    }
}

impl FaultKind {
    /// The Python class name, as a traceback shows it.
    pub fn name(self) -> &'static str {
        match self {
            Self::Solve => "SolveError",
            Self::Invalid => "ValueError",
            Self::Timeout => "TimeoutError",
            Self::Engine => "EngineError",
            Self::Reflection => "ReflectionError",
        }
    }
}

/// A failure as the engine reports it: its exception class, its message and what the engine
/// knows about it beyond the message. Python receives it as an exception of that class
/// carrying `Failure`.
pub struct Fault {
    pub kind: FaultKind,
    pub message: Cow<'static, str>,
    /// Created on first use, so a fault that never records details raises without them.
    pub details: Option<Box<Details>>,
}

impl fmt::Display for Fault {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.message)
    }
}

impl fmt::Debug for Fault {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}: {}", self.kind.name(), self.message)
    }
}

impl std::error::Error for Fault {}

// Worker threads return faults to the thread that started them.
const _: fn() = || {
    fn sendable<T: Send>() {}
    sendable::<Fault>();
};

impl From<Error> for Fault {
    fn from(error: Error) -> Self {
        let kind = match error {
            Error::Timeout => FaultKind::Timeout,
            Error::Solve { .. } => FaultKind::Solve,
            Error::Reflection => FaultKind::Reflection,
            Error::Invalid(_) => FaultKind::Invalid,
            Error::Cancelled | Error::Mismatch | Error::Panicked | Error::Disconnected => {
                FaultKind::Engine
            }
        };
        let fault = Self::new(kind, error.message());
        match error {
            Error::Solve { reasons, .. } => fault.tagged(reasons),
            _ => fault,
        }
    }
}

impl Fault {
    pub fn new(kind: FaultKind, message: impl Into<Cow<'static, str>>) -> Self {
        Self {
            kind,
            message: message.into(),
            details: None,
        }
    }

    /// A numerical refusal (`SolveError`).
    pub fn solve(message: impl Into<Cow<'static, str>>) -> Self {
        Self::new(FaultKind::Solve, message)
    }

    /// An invalid request or input (`ValueError`).
    pub fn invalid(message: impl Into<Cow<'static, str>>) -> Self {
        Self::new(FaultKind::Invalid, message)
    }

    /// This failure's details, created on first use.
    pub fn details(&mut self) -> &mut Details {
        self.details.get_or_insert_default()
    }

    /// This failure with `bits` beside its own reasons, for a refusal that reports others.
    pub fn tagged(mut self, bits: u8) -> Self {
        if bits != 0 {
            self.details().reasons |= bits;
        }
        self
    }

    /// The reason bits attached by the producer.
    pub fn reasons(&self) -> u8 {
        self.details.as_ref().map_or(0, |details| details.reasons)
    }

    pub fn diagnostic(&self) -> Option<String> {
        self.details
            .as_ref()
            .and_then(|details| details.diagnostic.clone())
    }

    pub fn is_timeout(&self) -> bool {
        self.kind == FaultKind::Timeout
    }

    pub fn is_solve(&self) -> bool {
        self.kind == FaultKind::Solve
    }

    pub fn is_reflection(&self) -> bool {
        self.kind == FaultKind::Reflection
    }

    /// A numerical or mirror refusal, as opposed to a time limit or an internal failure.
    pub fn is_refusal(&self) -> bool {
        self.is_solve() || self.is_reflection()
    }
}

impl Details {
    /// Whether this refusal reports mirrored positions that disagree, as
    /// `batch_circle_repair.failure` classifies a refusal that is not a `ReflectionError`:
    /// a strict orbit projection mismatch, else, with no damaged constraint face, the
    /// mismatch flag.
    pub fn mirrored_disagreement(&self) -> bool {
        match &self.projection_failure {
            Some(failure) => failure.kind == crate::orbits::FailureKind::StrictMismatch,
            None => self.constraint_face.is_none() && self.symmetry_mismatch,
        }
    }
    /// A face the constraints damage, kept as the reason it fails.
    pub fn constraint_face(&mut self, face: &CheckedFace) -> Result<(), Error> {
        self.constraint_face = Some(worded(
            face,
            "Native constraint validation disagreed with its diagnostic predicate",
        )?);
        Ok(())
    }
    /// An invalid fixed face: whether it is inside the patch and the reason its check
    /// fails.
    pub fn pinned_face(&mut self, inside: bool, face: &CheckedFace) -> Result<(), Error> {
        let reason = worded(
            face,
            "Native pinned-face validation disagreed with its diagnostic predicate",
        )?;
        self.pinned_face = Some(PinnedFace { inside, reason });
        Ok(())
    }
}

/// A face as its check reads it: the polygon, the reference normal and the reference area.
pub struct CheckedFace {
    pub points: Vec<crate::Point>,
    pub normal: crate::Point,
    pub area: f64,
}

impl std::ops::Add for ProjectionMisses {
    type Output = Self;

    fn add(self, other: Self) -> Self {
        Self {
            missed: self.missed + other.missed,
            outside: self.outside + other.outside,
        }
    }
}

/// Refusals whose kind Python acts on. Producers attach the corresponding bit alongside these
/// messages; the bits travel in `Failure::reasons`, so no consumer reads message text.
pub mod reason {
    pub const RELAX_INTERSECTION: u8 = 1;
    /// An existing face the relaxation starts from is concave, twisted or collapsed.
    pub const INVALID_START: u8 = 2;
    pub const SEAM_CROSSING: u8 = 8;
    pub const SEPARATE_PATCHES: u8 = 64;
    pub const MATERIAL_DOMAIN: u8 = 128;
    /// The message is a heading followed by each layout's own reason.
    pub const LISTS_LAYOUTS: u8 = 16;

    pub const RELAX_INTERSECTS: &str = "The starting faces of the patch intersect.";
    pub const CROSSES_SEAM: &str = "A generated face crosses a protected mirror plane.";
}

/// The reason `face` fails its face check (`validation::face_damage`); a face that passes
/// it contradicts the refusal that reported it.
fn worded(face: &CheckedFace, disagreement: &'static str) -> Result<String, Error> {
    crate::validation::face_damage(&face.points, face.normal, face.area, &|| Ok(()))?
        .ok_or(Error::Invalid(disagreement))
}
