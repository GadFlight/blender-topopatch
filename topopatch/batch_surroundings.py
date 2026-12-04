"""Owned local smoothing sweeps with reflected constraints and final reference validation."""
from collections.abc import Callable
from dataclasses import dataclass, field
import numpy as np
from mathutils import Vector
from mathutils.bvhtree import BVHTree
from .geometry_core import remaining_seconds
from .batch_arrays import Floats, Integers, integer_list
from .batch_reflection import Projector
from .analysis_engine import NativeLocalRelaxation
from . import symmetry
from .batch_data import MeshData
from . import batch_outward
from .batch_relaxation import Sweep, reflection_groups
from . import analysis_engine
from . import geometry

type Rejected = Callable[[dict[int, Vector]], set[int]]


def prepared_plan(context: NativeLocalRelaxation, ring: tuple[int,...], nearby: tuple[int,...],
                  preserved: frozenset[int], deadline: float | None, tangent: bool,
                  reference: 'Reference | None', diagnostic_ids: Integers | None = None
                  ) -> dict[int,Vector]:
    engine = analysis_engine.current_engine()
    if engine is None:
        raise ValueError('Prepared surroundings lost their native engine')
    def seconds() -> float | None:
        return remaining_seconds(deadline)
    with geometry.native_call('relaxing the surroundings', retry=True):
        if reference is not None:
            original = reference.data.native_input()
            assert original is not None
            context.set_source_reference(original,
                [(v,(p.x,p.y,p.z)) for v,p in reference.complete.items()],seconds())
        tolerance = context.source_tolerance(ring,seconds())
        positions,failure = context.run_source(tolerance,tangent,nearby,preserved,seconds())
    if failure is not None:
        code,rows,distance = failure
        ids = set(rows) if diagnostic_ids is None else {diagnostic_ids.item(v) for v in rows}
        raise symmetry.projection_error(code,ids,distance)
    result = {v:Vector(p) for v,p in positions}
    if reference is not None:
        reference.complete.update(result)
        reference.table = None
    return result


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


def source_plan(data: MeshData, movable: Integers, ring: tuple[int,...], nearby: tuple[int,...],
                preserved: frozenset[int], neighbors: dict[int,list[int]] | None,
                deadline: float | None, tangent: bool, reflection: Projector | None,
                reference: Reference | None) -> dict[int,Vector] | None:
    engine = analysis_engine.current_engine() if analysis_engine.using_native() else None
    mesh = data.native_input() if engine is not None else None
    if mesh is None or engine is None:
        return None
    def seconds() -> float | None:
        return remaining_seconds(deadline)
    with geometry.native_call('relaxing the surroundings', retry=True):
        context = mesh.local_relaxation(integer_list(movable),
            [] if reflection is None else list(reflection.source),neighbors,seconds())
        if reflection is not None:
            context.set_source_reflection(reflection_groups(reflection),sorted(reflection.hidden),
                sorted(reflection.open_rim),reflection.active,sorted(reflection.boundary or ()),
                reflection.tolerance,[(v,(p.x,p.y,p.z)) for v,p in reflection.source.items()])
        if reference is not None:
            original = reference.data.native_input()
            assert original is not None
            context.set_source_reference(original,
                [(v,(p.x,p.y,p.z)) for v,p in reference.complete.items()],seconds())
        tolerance = context.source_tolerance(ring,seconds())
        positions,failure = context.run_source(tolerance,tangent,nearby,preserved,seconds())
    if failure is not None:
        if reflection is None:
            raise ValueError('Unconstrained relaxation returned a reflection failure')
        code,rows,distance = failure
        raise reflection.failure(code,{reflection.source_ids[v] for v in rows},distance)
    result = {v:Vector(p) for v,p in positions}
    if reference is not None:
        reference.complete.update(result)
        reference.table = None
    return result


def plan(source: Floats, movable: Integers, neighbors: list[list[int]], polygons: list[Integers],
         tolerance: float, tangent: bool, deadline: float | None,
         reflection: Projector | None, rejected: Rejected | None,
         surface: BVHTree | None = None) -> dict[int, Vector]:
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
        if rejected is not None:
            bad.update(rejected(dictionary(proposal)))
        return bad
    def expand(bad: set[int]) -> set[int]:
        return (bad if reflection is None else
                {other for v in bad for other, _ in reflection.orbits.get(v, ((v, 0),))})
    positions = Sweep(source, movable, neighbors, table, tolerance, tangent, deadline,
                      project, expand, final_blocks,surface).run()
    return dictionary(positions)
