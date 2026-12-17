# SPDX-License-Identifier: CC0-1.0
"""Owned growing repair regions: diffusion, stretch assessment and polygon repair."""
from collections.abc import Callable
from dataclasses import dataclass, field
from math import ceil
from typing import Literal, Never
from .analysis_engine import NativeRepairFailure
import numpy as np
from mathutils import Vector
from mathutils.geometry import normal as polygon_normal
from .batch_arrays import Flags, Floats, integer_list
from .batch_data import MeshData, placed
from .batch_diffusion import Context as Diffusion
from .batch_repair import Context
from .batch_reflection import Projector
from .batch_constraints import Constraints, PhaseConstraints
from . import batch_face_repair as repair
from . import geometry_core
from . import geometry
from . import symmetry
from . import batch_symmetric_diffusion
from .analysis_engine import NativeRepairPlan

type Orbit = Callable[[int], tuple[tuple[int, int], ...]]
type Projection = Callable[[list[int], list[int]], Projector]


@dataclass
class Result:
    positions: dict[int, Vector]
    surrounding_layers: int
    stretched: float = 0.


@dataclass
class Planner:
    data: MeshData
    diffusion: Diffusion
    orbit: Orbit | None = None
    projection: Projection | None = None
    source_orbit: Orbit | None = None  # Complete source correspondence; excludes partial phase maps.
    source_constraints: Constraints | None = None
    phase_constraints: PhaseConstraints | None = None
    points: dict[int, Vector] = field(default_factory=dict)
    faces: dict[int, repair.Face] = field(default_factory=dict)
    retained: NativeRepairPlan | None = None
    symmetric_key: tuple[int, ...] | None = None
    symmetric_groups: batch_symmetric_diffusion.Groups | None = None

    def solve(self, movable: list[int], fixed: dict[int, Vector], tolerance: float,
              deadline: float | None) -> list[list[float]]:
        if self.source_orbit is not None and self.symmetric_key != tuple(movable):
            self.symmetric_groups = batch_symmetric_diffusion.groups(self.source_orbit, movable)
            self.symmetric_key = tuple(movable)
        groups = self.symmetric_groups if self.source_orbit is not None else None
        adjacent, diagonal, rhs = self.diffusion.assemble(movable, fixed, Vector(), tolerance,
                                                          False)
        if groups is not None:
            return batch_symmetric_diffusion.solve(self.data, movable, groups, adjacent,
                                                   diagonal, rhs, tolerance, deadline)
        return geometry.solve_diffusion(adjacent, diagonal, rhs, tolerance, deadline,
                                        'adapting surrounding geometry')

    def assess(self, faces: list[int], positions: dict[int, Vector], fixed: dict[int, Vector],
               deadline: float | None = None) -> tuple[float,set[int]]:
        geometry.check_deadline(deadline, 'checking surrounding faces')
        return self.stretch(faces,fixed,positions),set(faces)

    def point(self, row: int) -> Vector:
        if row not in self.points:
            self.points[row] = self.data.point(row)
        return self.points[row]

    def expand(self, vertices: set[int]) -> set[int]:
        return (vertices.copy() if self.orbit is None else
                {other for v in vertices for other, _ in self.orbit(v)})

    def project(self, positions: dict[int, Vector]) -> None:
        if self.projection is None:
            return
        rows = list(positions)
        projector = self.projection(rows, list(positions))
        local = {i: positions[row].copy() for i, row in enumerate(rows) if row in positions}
        _ = projector.project(local, list(local))
        positions.update((rows[i], point) for i, point in local.items())

    def records(self, faces: list[int]) -> list[repair.Face]:
        missing = [f for f in faces if f not in self.faces]
        for face in missing:
            corners = tuple(integer_list(self.data.corners(face)))
            points = [self.point(v) for v in corners]
            triangles = [(corners[a],corners[b],corners[c]) for a, b,
                         c in geometry_core.triangle_indices(points)]
            normal,area = polygon_normal(points),geometry_core.area(points)
            self.faces[face] = repair.Face(corners,triangles,normal,area)
        return [self.faces[face] for face in faces]

    def failure(self, faces: list[int], positions: dict[int,Vector],
                deadline: float | None) -> geometry.FaceFailure | None:
        for record in self.records(faces):
            failure = geometry.polygon_failure(
                [placed(self, v, positions) for v in record.corners], record.normal,
                record.area, deadline)
            if failure is not None:
                return failure
        return None

    def valid(self, positions: dict[int, Vector], targets: dict[int, Vector],
              deadline: float | None, faces: list[int] | None = None, *,
              intrinsic: bool = False) -> bool:
        """Validate source orientation and proposed tessellation, allowing fixed path slivers."""
        if faces is None:
            faces = Context(self.data).face_indices(list(positions))
        if intrinsic:
            for face in faces:
                geometry.check_deadline(deadline,'checking the completed surface')
                points = [
                    placed(self, v, positions) for v in integer_list(self.data.corners(face))]
                normal = polygon_normal(points)
                if not geometry_core.triangles_forward(points, normal):
                    return False
            return True
        records = self.records(faces)
        points = [
            [placed(self, v, positions).copy() for v in face.corners] for face in records]
        for row in range(len(records)):
            geometry.check_deadline(deadline, 'checking deformed faces')
            record = records[row]
            if geometry.polygon_failure(points[row], record.normal, record.area, deadline):
                return False
        for record, polygon in zip(records, points, strict=True):
            geometry.check_deadline(deadline, 'checking final face triangles')
            fixed = [p for v, p in zip(record.corners, polygon, strict=True) if v in targets]
            for a, b, c in geometry_core.triangles(polygon):
                cross = (b-a).cross(c-a)
                if cross.dot(record.normal) <= 0 and not (
                        all(any(p is point for point in fixed) for p in (a, b, c))
                        and cross.length <= .04*record.area):
                    return False
        return True

    def stretch(self, faces: list[int], fixed: dict[int, Vector],
                positions: dict[int, Vector]) -> float:
        if not faces:
            return 0.
        edge_ids = np.unique(np.concatenate([self.data.face_edges(f) for f in faces]))
        endpoints = self.data.source.edges[edge_ids]
        active: Flags = np.logical_not(
            np.asarray(np.all(np.isin(endpoints, list(fixed)), axis=1), dtype=np.bool_))
        endpoints = endpoints[active]
        if not len(endpoints):
            return 0.
        vertices = np.unique(endpoints)
        rows = np.searchsorted(vertices, endpoints)
        source: Floats = self.data.source.positions[vertices]
        proposed = source.copy()
        for row, v in enumerate(integer_list(vertices)):
            if v in positions:
                proposed[row] = tuple(positions[v])
        original: Floats = source[rows[:, 0]]-source[rows[:, 1]]
        changed: Floats = proposed[rows[:, 0]]-proposed[rows[:, 1]]
        squared: np.ndarray[tuple[int], np.dtype[np.float64]] = np.asarray(
            np.sum(original.astype(np.float64)**2, axis=1), dtype=np.float64)
        changed_squared: np.ndarray[tuple[int], np.dtype[np.float64]] = np.asarray(
            np.sum(changed.astype(np.float64)**2, axis=1), dtype=np.float64)
        return float(np.max(np.sqrt(changed_squared)/np.maximum(np.sqrt(squared), 1e-30)))

    def fix(self, face_ids: list[int], faces: list[repair.Face] | None,
            positions: dict[int, Vector], fixed: dict[int, Vector], deadline: float | None,
            intrinsic: bool = False) -> bool:
        if faces is None:
            faces = self.records(face_ids)
        rows = list(dict.fromkeys([*positions, *fixed, *(v for f in faces for v in f.corners)]))
        projector = None if self.projection is None else self.projection(rows, list(positions))
        indices = {v: i for i, v in enumerate(rows)}
        records = [repair.Face(tuple(indices[v] for v in f.corners),
                               [(indices[a], indices[b], indices[c]) for a, b, c in f.triangles],
                               f.normal, f.area)
            for f in faces]
        state = repair.Repair([self.point(v) for v in rows], records,
            {indices[v]: p.copy() for v, p in positions.items()}, {indices[v] for v in fixed},
            rows, projector, intrinsic)
        everything = set(range(len(records)))
        result = state.run(everything, everything, lambda p, n,
                           a: geometry.polygon_failure(p, n, a, deadline) is None,
                           lambda: geometry.check_deadline(deadline, 'repairing compressed faces'))
        positions.update((rows[i], p) for i, p in state.positions.items())
        return result

    def refuse_native(self, failure: NativeRepairFailure, label: str) -> Never:
        """Replay the retained repair diagnostic; an incomplete repair cannot return success."""
        self.retained = failure.owner
        _ = self.finish_native(failure.kind, failure.layers, failure.worst,
            list(failure.junctions), label, failure.limit)
        raise ValueError(f'Incomplete {label} repair returned a successful diagnostic')

    def finish_native(self, outcome: str, layers: int, worst: float, junctions: list[int],
                      label: str, stretch_limit: float) -> Result | None:
        """Interpret the shared native repair result and materialize only its final moved rows."""
        assert self.retained is not None
        match outcome:
            case 'partial_reflection':
                return None
            case 'projection':
                failure = self.retained.reflection_failure()
                if failure is None:
                    raise ValueError('A failed retained projection lost its diagnostic')
                code, rows, distance = failure
                if self.phase_constraints is not None:
                    originals = self.phase_constraints.phase.originals
                    rows = [originals.item(row) for row in rows]
                raise symmetry.projection_error(code, set(rows), distance)
            case 'complete':
                return Result({v: Vector(p) for v, p in self.retained.geometry()}, layers, worst)
            case 'nonmanifold':
                raise geometry.PatchProblem.from_indices(
                    'More than two faces share an edge near the area being moved. Show Problem '
                    + 'Vertices selects the junctions. Inspect them for stray or overlapping faces.',
                    set(junctions))
            case 'stretch':
                raise stretch_refusal(label,layers,worst,stretch_limit)
            case 'repair':
                failed = self.retained.failed_face()
                if failed is None:
                    raise ValueError('A failed native repair lost its diagnostic face')
                reason, detail = failed, ''
            case 'repair_stretch':
                raise stretch_refusal(label,layers,worst,stretch_limit)
            case 'validation':
                reason, detail = ('A face still folds or collapses after the local repair.',
                                  'final tessellation check failed')
            case 'stalled':
                reason, detail = 'The repair could not find another safe move.', ''
            case _:
                raise ValueError(f'Unknown growing repair outcome: {outcome}')
        raise geometry.CircleRetry(f'Topopatch could not make room around the {label}. '+reason,
                                   '. '.join(filter(None,(f'Tried {layers} surrounding layers',detail))))

    def plan(self, targets: dict[int, Vector], frontier: set[int], excluded: set[int],
             scale: float, stretch_limit: float, deadline: float | None, *,
             accept: Callable[[dict[int, Vector]], bool] | None = None, label: str = 'shape',
             validation: Literal['NONE','SOURCE','EXTERIOR','INTRINSIC'] = 'NONE',
             initial_layers: int = 0, protected: set[int] | None = None,
             tolerate_stretch: bool = False) -> Result:
        geometry.check_deadline(deadline)
        context = Context(self.data,deadline=deadline)
        eligible = context.eligibility() if self.orbit is not None else None
        vertices = set(targets)
        frontier = self.expand(frontier)
        protected = self.expand(protected or set())
        pinned: set[int] = set()
        layers = 0
        def layer() -> set[int]:
            geometry.check_deadline(deadline)
            return set(integer_list(context.layer(np.array(sorted(frontier), dtype=np.int32),
                                                  np.array(sorted(vertices), dtype=np.int32))))
        for _ in range(initial_layers):
            frontier = layer()
            if not frontier:
                break
            vertices.update(frontier)
            layers += 1
        previous: tuple[float, int] | None = None
        stalled = False
        unchecked = vertices.copy()
        reason, detail = 'The repair could not move farther without leaving an invalid face or stretching an edge too far.', ''
        while True:
            geometry.check_deadline(deadline)
            junctions = integer_list(context.junctions(np.array(sorted(unchecked), dtype=np.int32)))
            if junctions:
                raise geometry.PatchProblem.from_indices(
                    'More than two faces share an edge near the area being moved. Show Problem '
                    + 'Vertices selects the junctions. Inspect them for stray or overlapping faces.',
                    set(junctions))
            if self.orbit is not None:
                assert eligible is not None
                for vertex in unchecked-targets.keys():
                    orbit = self.expand({vertex})
                    if any(not eligible.item(v) for v in orbit):
                        pinned.update(orbit)
            unchecked.clear()
            fixed_rows = vertices & (protected | pinned)
            movable = context.movable_rows(vertices,fixed_rows | targets.keys())
            fixed = {**{v:self.point(v).copy() for v in fixed_rows},**targets}
            self.diffusion.owned_rows(self.data, movable, deadline)
            positions = fixed.copy()
            if movable:
                solved = self.solve(movable, {v: p-self.point(v) for v, p in fixed.items()},
                                    scale*1e-7, deadline)
                positions.update((v, self.point(v)+Vector(row)) for v,
                                 row in zip(movable, solved, strict=True))
            self.project(positions)
            faces = [f for f in context.face_indices(list(positions)) if f not in excluded]
            worst,suspects = self.assess(faces,positions,fixed,deadline)
            if (worst > stretch_limit and previous is not None
                    and previous[0]-worst < previous[0]*.01):
                stalled = True
            if stalled and (not tolerate_stretch or worst > 2*stretch_limit):
                raise stretch_refusal(label,layers,worst,stretch_limit)
            tolerated = stalled and tolerate_stretch
            stretch_exceeded = worst > stretch_limit and not tolerated
            if not stretch_exceeded:
                suspect_faces = [f for f in faces if f in suspects]
                failure = self.failure(suspect_faces,positions,deadline)
                intrinsic = validation == 'INTRINSIC'
                needs_repair = failure is not None or (intrinsic and not self.valid(
                    positions, targets, deadline, intrinsic=True))
                repaired = not needs_repair or self.fix(faces,None,positions,fixed,deadline,intrinsic)
                if repaired and needs_repair:
                    worst,_ = self.assess(faces,positions,fixed,deadline)
                if repaired:
                    validated = True
                    if (worst <= (2*stretch_limit if tolerated else stretch_limit)
                            and validation!='NONE'):
                        validated = self.valid(positions, targets, deadline,
                                               faces if validation=='EXTERIOR' else None,
                                               intrinsic=validation=='INTRINSIC')
                    if worst > (2*stretch_limit if tolerated else stretch_limit):
                        limit = 2*stretch_limit if tolerated else stretch_limit
                        reason = f'A repaired edge reached {worst:.3g}× its original length. The limit was {limit:.3g}×.'
                        detail = ''
                    elif not validated or accept is not None and not accept(positions):
                        reason, detail = ('A face still folds or collapses after the local repair.',
                                          'final tessellation check failed')
                    else:
                        return Result(positions, layers, worst if worst > stretch_limit else 0.)
                elif failure is not None:
                    reason, detail = failure.message, failure.diagnostic
            growth = 1
            if stretch_exceeded:
                if previous is not None and previous[0] > worst:
                    per_layer = (previous[0]-worst)/(layers-previous[1])
                    growth = min(32, max(1, ceil((worst-stretch_limit)/per_layer)))
                previous = worst, layers
            added = 0
            for _ in range(growth):
                frontier = layer()
                if not frontier:
                    break
                vertices.update(frontier)
                unchecked.update(frontier)
                layers += 1
                added += 1
            if not frontier and not added:
                if stretch_exceeded:
                    raise stretch_refusal(label,layers,worst,stretch_limit)
                raise geometry.CircleRetry(f'Topopatch could not make room around the {label}. '+reason,
                                           '. '.join(filter(None,(f'Tried {layers} surrounding layers',detail))))


def stretch_refusal(label: str,layers: int,worst: float,limit: float) -> geometry.CircleRetry:
    return geometry.CircleRetry(f'Moving this {label} would stretch a nearby edge to {worst:.3g}× its '
                                + f'original length. The limit is {limit:.3g}×.',
                                f'Tried {layers} surrounding layers.')


def refuse_source_repair(data: MeshData, failure: NativeRepairFailure, label: str) -> Never:
    """Raise the refusal for a native repair that failed over unmodified source ``data``."""
    planner = Planner(data, Diffusion(positions=data.source.positions,
                                      source_edges=data.source.edges, repair=Context(data)))
    planner.refuse_native(failure, label)
