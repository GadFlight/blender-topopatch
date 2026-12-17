# SPDX-License-Identifier: CC0-1.0
"""Compound rotation plans for Python Code Only guided search.

All evaluated states in a returned batch are retained, including failed fits. Metrics
describe shape; they do not choose a winner. Extended Adaptive Grid guidance is the live
caller and supplies ranking and final publication checks; this module does not certify
a replacement.
"""
from collections.abc import Callable, Generator, Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from math import isfinite
from time import monotonic
from .adaptive_topology import Patch, reflection_maps
from .analysis_engine import Summary
from .geometry import check_deadline
from .quad_fit import relax
from .quad_search import Edge, Rotation, Shape, apply, compound_rotations, shape

@dataclass(frozen=True)
class Evaluated:
    patch: Patch
    removed: Edge
    inserted: Edge
    quality: Shape


def validate_input(patch: Patch, masks: tuple[int, ...]) -> None:
    if (patch.boundary < 3 or patch.boundary > len(patch.points) or len(patch.faces) == 0
            or any(not 0 <= mask <= 7 for mask in masks)
            or any(len(point) != 3 or any(not isfinite(x) for x in point) for point in patch.points)
            or any(len(face) != 4 or len(set(face)) != 4
                   or any(not 0 <= v < len(patch.points) for v in face) for face in patch.faces)):
        raise ValueError('Invalid boundary, quad connectivity, coordinates or masks')


@dataclass(frozen=True)
class Neighborhood:
    boundary: int
    summaries: tuple[Summary, ...]
    python: tuple[Evaluated, ...]
    seconds: float

    def __len__(self) -> int:
        return len(self.summaries)

    def candidate(self, index: int) -> Patch:
        if not 0 <= index < len(self):
            raise IndexError('Candidate index out of range')
        return self.python[index].patch


@dataclass(frozen=True)
class RotationPlan:
    """One source and its disjoint reflection-closed moves, reused across batch windows."""
    patch: Patch
    masks: tuple[int, ...]
    groups: tuple[tuple[Rotation, ...], ...] = ()

    def __len__(self) -> int:
        return len(self.groups)

    def fit_source(self, *, steps: int = 3, check: Callable[[],None] = lambda:None,
                    deadline: float | None = None) -> Patch:
        if steps < 0:
            raise ValueError('Fitting steps must be nonnegative')
        def budget() -> None:
            check()
            check_deadline(deadline,'fitting the unchanged guided topology')
        budget()
        return relax(self.patch,budget,steps=steps,masks=self.masks)

    def moves(self, index: int) -> tuple[tuple[Edge, Edge], ...]:
        if not 0 <= index < len(self):
            raise IndexError('Compound index out of range')
        return tuple((edit.removed, edit.inserted) for edit in self.groups[index])

    @contextmanager
    def ready(self, *, steps: int = 3, capacity: int = 64,
              check: Callable[[], None] = lambda: None,
              deadline: float | None = None) -> Generator[Iterator[tuple[int, Patch]]]:
        """Yield each move fitted in order."""
        if steps < 0 or not 1 <= capacity <= 4096:
            raise ValueError('Invalid compound steps/capacity')

        def reference() -> Iterator[tuple[int, Patch]]:
            for index in range(len(self)):
                yield index, self.evaluate(index, 1, steps=steps, check=check,
                                           deadline=deadline).candidate(0)

        yield reference()

    def select(self, order: Sequence[int]) -> tuple[int, ...]:
        """The moves of `order` that can be applied together, kept in that priority order.

        A move joins when none of its faces is already rewritten and none of its inserted
        edges is already inserted; every move was indexed against the unchanged source.
        """
        if any(not 0 <= index < len(self) for index in order):
            raise IndexError('Compound index out of range')
        faces: set[int] = set()
        inserted: set[Edge] = set()
        chosen: list[int] = []
        for index in order:
            group = self.groups[index]
            if all(not faces.intersection(edit.faces) and edit.inserted not in inserted
                   for edit in group):
                for edit in group:
                    faces.update(edit.faces)
                    inserted.add(edit.inserted)
                chosen.append(index)
        return tuple(chosen)

    def compose(self, indices: Sequence[int], *, steps: int = 3,
                check: Callable[[], None] = lambda: None,
                deadline: float | None = None) -> Patch:
        """One fitted candidate applying every listed move, which `select` must keep whole."""
        if steps < 0:
            raise ValueError('Fitting steps must be nonnegative')
        if len(indices) == 0 or self.select(indices) != tuple(indices):
            raise ValueError('Composed rotations must be distinct and must not overlap')
        def budget() -> None:
            check()
            check_deadline(deadline, 'fitting composed rotations')
        budget()
        candidate = apply(self.patch, tuple(edit for index in indices
                                            for edit in self.groups[index]))
        assert candidate is not None
        return relax(candidate, budget, steps=steps, masks=self.masks)

    def evaluate(self, offset: int, count: int, *, steps: int = 3,
                 check: Callable[[], None] = lambda: None,
                 deadline: float | None = None) -> Neighborhood:
        if min(offset, count, steps) < 0:
            raise ValueError('Compound window and steps must be nonnegative')
        def budget() -> None:
            check()
            check_deadline(deadline, 'fitting compound rotations')
        budget()
        started = monotonic()
        candidates: list[Evaluated] = []
        for group in self.groups[offset:offset+count]:
            budget()
            candidate = apply(self.patch, group)
            assert candidate is not None
            fitted = relax(candidate, budget, steps=steps, masks=self.masks)
            candidates.append(
                Evaluated(fitted, group[0].removed, group[0].inserted, shape(fitted)))
        budget()
        summaries: tuple[Summary, ...] = tuple((
            c.removed, c.inserted, (c.quality.mean, c.quality.worst, c.quality.min_angle_sine),
            'reference', steps)
            for c in candidates)
        return Neighborhood(self.patch.boundary, summaries, tuple(candidates),
                            monotonic()-started)


def rotation_plan(patch: Patch, masks: tuple[int, ...], *,
                  check: Callable[[], None] = lambda: None,
                  deadline: float | None = None) -> RotationPlan:
    """Index each move once; ambiguous/non-invariant sources have no compound moves."""
    def budget() -> None:
        check()
        check_deadline(deadline, 'indexing compound rotations')
    budget()
    validate_input(patch, masks)
    mappings = reflection_maps(patch, masks, 2e-5, budget)
    valid = mappings is not None and all(
        mapping[mapping[i]] == i and (i < patch.boundary) == (mapping[i] < patch.boundary)
        for mapping in mappings for i in range(len(patch.points)))
    groups = (
        () if not valid or mappings is None else tuple(compound_rotations(patch, mappings, budget)))
    budget()
    return RotationPlan(patch, masks, groups)
