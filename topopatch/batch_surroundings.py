# SPDX-License-Identifier: CC0-1.0
"""Owned local smoothing sweeps with reflected constraints and final reference validation."""
from collections.abc import Callable
from dataclasses import dataclass, field
import numpy as np
from mathutils import Vector
from mathutils.bvhtree import BVHTree
from .batch_arrays import Floats, Integers, integer_list
from .batch_reflection import Projector
from .batch_data import MeshData
from . import batch_outward
from .batch_relaxation import Sweep
from .symmetry import Orbit

type Rejected = Callable[[dict[int, Vector]], set[int]]


@dataclass
class Reference:
    """Final publication checks against an owned original phase, localized on first use."""
    data: MeshData
    complete: dict[int, Vector]
    deadline: float | None
    scope: Integers = field(default_factory=lambda: np.empty(0, dtype=np.int32))
    source: Floats = field(default_factory=lambda: np.empty((0, 3), dtype=np.float32))
    table: 'batch_outward.PolygonTable | None' = None
    rows: dict[int, int] = field(default_factory=dict)

    def prepare(self, proposal: dict[int, Vector]) -> None:
        fresh = not proposal.keys() <= self.complete.keys()
        self.complete.update(proposal)
        if not self.complete:
            return
        if self.table is None or fresh:
            self.data.index()
            vertices = np.array(list(self.complete), dtype=np.int32)
            faces = self.data.affected(vertices)
            if not len(faces):
                return
            polygons = [self.data.corners(i) for i in integer_list(faces)]
            self.table = batch_outward.PolygonTable(polygons, vertices)
            self.scope = np.unique(np.concatenate((self.table.corners, vertices)))
            self.table.localize(self.scope)
            self.source = self.data.source.positions[self.scope].copy()
            self.rows = {v: i for i, v in enumerate(integer_list(self.scope))}

    def reject(self, proposal: dict[int, Vector]) -> set[int]:
        self.prepare(proposal)
        if self.table is None:
            return set()
        positions = self.source.copy()
        for v, co in self.complete.items():
            positions[self.rows[v]] = co.x, co.y, co.z
        return {int(self.scope.item(i)) for i in self.table.blocked(
            positions, self.source, self.deadline)}


def plan(source: Floats, movable: Integers, neighbors: list[list[int]], polygons: list[Integers],
         tolerance: float, tangent: bool, deadline: float | None,
         reflection: Projector | None, rejected: Rejected,
         surface: BVHTree | None = None, slides: dict[int, tuple[int, int]] | None = None,
         passes: int | None = None
         ) -> dict[int, Vector]:
    table = batch_outward.PolygonTable(polygons, movable)
    moving = integer_list(movable)
    def dictionary(proposal: Floats) -> dict[int, Vector]:
        return {v: Vector((proposal.item(v, 0), proposal.item(v, 1), proposal.item(v, 2)))
                for v in moving}
    def project(proposal: Floats, only: list[int]) -> None:
        if reflection is None:
            return
        values = dictionary(proposal)
        _ = reflection.project(values, only)
        for v, point in values.items():
            proposal[v] = point.x, point.y, point.z
    def final_blocks(proposal: Floats, _baseline: Floats) -> set[int]:
        bad = table.blocked(proposal, source, deadline, final=True)
        bad.update(rejected(dictionary(proposal)))
        return bad
    def expand(bad: set[int]) -> set[int]:
        return (bad if reflection is None else
                {other for v in bad
                 for other in reflection.orbits.get(v, Orbit.single(v)).vertices()})
    positions = Sweep(source, movable, neighbors, table, tolerance, tangent, deadline,
                      project, expand, final_blocks,surface,slides or {}).run(passes)
    return dictionary(positions)
