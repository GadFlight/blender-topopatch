# SPDX-License-Identifier: CC0-1.0
"""Named measurements of a fill, shared by Python Code Only and the Rust helper's results.

Each record has the field names of its Rust counterpart, so a native result and a Python
one are read the same way. `from_native` copies a native result into the Python record.
"""
from dataclasses import dataclass
from typing import Self
from .analysis_engine import (NativeDensityReference, NativeFaceCounts, NativeFaceSizes,
                              NativePhysicalFit, NativeSizeChange)


@dataclass(frozen=True, slots=True)
class GapExcess:
    """The worst gap between a fill and its source, and the Surface Fit Target it exceeds."""
    gap: float
    target: float


@dataclass(frozen=True, slots=True)
class FaceSizes:
    """Area-weighted face-area percentiles: the median and the tail at the measured end."""
    median: float
    tail: float

    @classmethod
    def from_native(cls, native: NativeFaceSizes) -> Self:
        return cls(native.median, native.tail)


@dataclass(frozen=True, slots=True)
class SizeChange:
    """A region's face sizes before and after its fill."""
    before: FaceSizes
    after: FaceSizes

    @classmethod
    def from_native(cls, native: NativeSizeChange) -> Self:
        return cls(FaceSizes.from_native(native.before), FaceSizes.from_native(native.after))


@dataclass(frozen=True, slots=True)
class FaceCounts:
    """A region's original face count and the faces its fill made."""
    original: int
    made: int

    @classmethod
    def from_native(cls, native: NativeFaceCounts) -> Self:
        return cls(native.original, native.made)


@dataclass(frozen=True, slots=True)
class PhysicalFit:
    """How created faces match a target face area: the area-weighted geometric mean of the
    target-to-face area ratio, and of its absolute log deviation, as factors."""
    ratio: float
    error: float

    @classmethod
    def from_native(cls, native: NativePhysicalFit) -> Self:
        return cls(native.ratio, native.error)


@dataclass(frozen=True, slots=True)
class DensityReference:
    """A Density request measured against its surroundings: the station scale, the
    evaluated target and the reference face area."""
    scale: float
    target: float
    area: float

    @classmethod
    def from_native(cls, native: NativeDensityReference) -> Self:
        return cls(native.scale, native.target, native.area)


@dataclass(frozen=True, slots=True)
class RetainedDensity:
    """A retained fill's Density measurements, for finishing it again
    (`region_finish.rs` `DensityCheck`)."""
    reference: DensityReference
    counts: tuple[FaceCounts, ...]
    sizes: tuple[SizeChange, ...]


@dataclass(frozen=True, slots=True)
class ImageCounts:
    """Faces a mirrored request removes: all of them, and the representative region's
    count times its copies."""
    total: int
    repeated: int


@dataclass(frozen=True, slots=True)
class DensityRecovery:
    """The source face count a previous fill recorded for Density, and its retained
    minus added faces (`region_fill.rs` `DensityRecovery`)."""
    original: int
    offset: int


def total_counts(counts: tuple[FaceCounts, ...]) -> FaceCounts:
    """The summed original and made face counts of several regions."""
    return FaceCounts(sum(count.original for count in counts), sum(count.made for count in counts))
