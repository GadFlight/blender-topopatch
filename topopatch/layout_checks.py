# SPDX-License-Identifier: CC0-1.0
"""What checking a layout against one source found, kept so that no search checks it again
(native `layout_checks`). Different counts, corners and trials reach the same layout many times."""
from __future__ import annotations
from collections.abc import Callable, Hashable
from dataclasses import dataclass, field
from time import monotonic
from .adaptive_topology import Geometry, Patch, SlottedLayout

from .candidate_audit import Weights
from .fill_settings import Loops
from .geometry_core import CircleRetry, Reason


# Once a store's layouts hold this many faces in all, it keeps no more.
FACES = 1<<16


@dataclass(frozen=True, slots=True)
class Refusal:
    """A remembered refusal's message and `Reason` bits."""
    message: str
    reasons: int

    @classmethod
    def of(cls, refused: CircleRetry) -> Refusal:
        return cls(str(refused),refused.reasons.value)

    def error(self) -> CircleRetry:
        return CircleRetry(self.message,reasons=Reason(self.reasons))


@dataclass(frozen=True,slots=True)
class Inset:
    """A fitted inset layout and the ring count it uses (native `surface_rows::Inset`)."""
    layout: Patch
    loops: int


@dataclass(frozen=True, slots=True)
class Gap:
    """A layout's gap and whether it was measured exactly."""
    geometry: Geometry
    exact: bool


@dataclass(frozen=True, slots=True)
class Bends:
    """Which joins of a layout `surface_folds.reversals` judges, and how it names them."""
    geometry: Geometry
    boundary: int
    limit: float
    on_source: float | None
    corners: bool


@dataclass(frozen=True, slots=True)
class GapLimit:
    """How a gap is measured and limited."""
    tolerance: float
    area: float
    exact: bool


@dataclass(frozen=True, slots=True)
class Fitting:
    """Everything `batch_surface_rows.fit_rows` depends on besides the source."""
    boundary: int
    geometry: Geometry
    slots: tuple[int,...]
    masks: tuple[int,...]
    axes: tuple[int,...]
    fixed: tuple[int,...]
    closer: GapLimit | None  # The largest gap allowed, when closer rows are preferred.


@dataclass(frozen=True, slots=True)
class Scoring:
    """The settings that decide which of several fills ranks best and what their records say.
    The user can change them between two operations on the same mesh."""
    tolerance: float
    requested: float | None
    weight: float
    weights: Weights
    exact: bool
    fan_requested: bool


@dataclass(frozen=True, slots=True)
class InsetRequest:
    """Everything an inset of one disk depends on besides its source."""
    rim: tuple[int,...]
    grid: bool
    loops: Loops
    masks: tuple[int,...]
    axes: tuple[int,...]
    center_pole: bool
    sweep: bool
    first_found: bool
    prefer_closer: bool
    scoring: Scoring
    replaced: frozenset[int]  # Its faces and those replaced together with them.


class Known[K: Hashable, V]:
    """Finished results by key. An unfinished one raises, so it is never kept."""

    def __init__(self) -> None:
        self.results: dict[K,V] = {}
        self.faces: int = 0

    def keep(self, key: K, faces: int, value: V) -> V:
        if self.faces+faces<=FACES:
            self.faces += faces
            self.results[key] = value
        return value

    def result(self, key: K, faces: int, make: Callable[[],V]) -> V:
        """The result for `key`, or what `make` returns."""
        found = self.results.get(key)
        return self.keep(key,faces,make()) if found is None else found


@dataclass(slots=True)
class LayoutChecks:
    """The finished checks of layouts against one source."""
    gaps: Known[Gap,float] = field(default_factory=Known)
    bends: Known[Bends,frozenset[int]] = field(default_factory=Known)
    fits: Known[Fitting,SlottedLayout | Refusal] = field(default_factory=Known)
    insets: Known[InsetRequest,Inset | Refusal] = field(default_factory=Known)

    def inset(self, key: InsetRequest, deadline: float | None, make: Callable[[],Inset]) -> Inset:
        """The inset, or the refusal every attempt at it ends in. An inset search keeps its best
        layout when its time runs out, so only one that finished in time is kept."""
        found = self.insets.results.get(key)
        if found is None:
            try:
                found = make()
            except CircleRetry as refused:
                if deadline is None or monotonic()<deadline:
                    _ = self.insets.keep(key,1,Refusal.of(refused))
                raise
            if deadline is None or monotonic()<deadline:
                _ = self.insets.keep(key,len(found.layout.faces),found)
        if isinstance(found,Refusal):
            raise found.error()
        return found
