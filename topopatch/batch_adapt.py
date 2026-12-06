"""Owned growing repair regions: diffusion, stretch assessment and polygon repair."""
from collections.abc import Callable
from dataclasses import dataclass, field
from math import ceil
from typing import Literal, Never
from .analysis_engine import NativeRepairFailure
import numpy as np
from mathutils import Vector
from mathutils.geometry import normal as polygon_normal
from .geometry_core import remaining_seconds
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
from .analysis_engine import (current_engine, using_native, NativeMesh, NativeRegion,
                              NativeRepairPlan, Engine)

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
    mesh: NativeMesh | None = None
    native: NativeRegion | None = None
    face_rows: dict[int, int] = field(default_factory=dict)
    vertex_rows: dict[int, int] = field(default_factory=dict)
    native_engine: Engine | None = None
    retained: NativeRepairPlan | None = None
    symmetric_key: tuple[int, ...] | None = None
    symmetric_groups: batch_symmetric_diffusion.Groups | None = None

    def upload(self) -> NativeMesh | None:
        engine = current_engine() if using_native() else None
        if engine is None:
            return None
        if self.mesh is None or self.native_engine is not engine:
            self.mesh = self.data.native_input()
            self.native_engine = engine
            self.native = self.retained = None
            self.face_rows.clear()
            self.vertex_rows.clear()
        return self.mesh

    def solve(self, movable: list[int], fixed: dict[int, Vector], tolerance: float,
              deadline: float | None) -> list[list[float]]:
        if self.source_orbit is not None and self.symmetric_key != tuple(movable):
            self.symmetric_groups = batch_symmetric_diffusion.groups(self.source_orbit, movable)
            self.symmetric_key = tuple(movable)
        groups = self.symmetric_groups if self.source_orbit is not None else None
        engine = current_engine() if using_native() else None
        mesh = self.upload()
        if engine is not None and mesh is not None:
            context = self.diffusion
            native = context.native_for(mesh,tolerance)
            with geometry.native_call('adapting surrounding geometry', failure=True):
                native.add_source_rows(movable)
                targets = [(v, (p.x, p.y, p.z)) for v, p in fixed.items()]
                seconds = remaining_seconds(deadline)
                result = (native.solve_reflected(movable, targets, groups, seconds)
                          if groups is not None else native.solve(movable, targets, seconds))
            geometry.check_deadline(deadline, 'adapting surrounding geometry')
            return result
        adjacent, diagonal, rhs = self.diffusion.assemble(movable, fixed, Vector(), tolerance,
                                                          False)
        if groups is not None:
            return batch_symmetric_diffusion.solve(self.data, movable, groups, adjacent,
                                                   diagonal, rhs, tolerance, deadline)
        return geometry.solve_diffusion(adjacent, diagonal, rhs, tolerance, deadline,
                                        'adapting surrounding geometry')

    def prepare_native(self, faces: list[int], deadline: float | None) -> NativeRegion | None:
        engine = current_engine() if using_native() else None
        mesh = self.upload()
        if engine is None or mesh is None:
            return None
        if self.native is None:
            self.native = engine.Region()
        missing = [f for f in faces if f not in self.face_rows]
        if missing:
            with geometry.native_call('preparing repair faces'):
                start,mapping = self.native.add_source_faces(
                    mesh, missing, remaining_seconds(deadline))
            self.vertex_rows.update(mapping)
            self.face_rows.update((f,start+i) for i,f in enumerate(missing))
        return self.native

    def assess(self, faces: list[int], positions: dict[int, Vector], fixed: dict[int, Vector],
               deadline: float | None = None) -> tuple[float,set[int]]:
        native = self.prepare_native(faces,deadline)
        if native is None:
            return self.stretch(faces,fixed,positions),set(faces)
        worst, failed = native.assess([self.face_rows[f] for f in faces],
            [(self.vertex_rows[v], (p.x, p.y, p.z)) for v,
             p in positions.items() if v in self.vertex_rows],
            [self.vertex_rows[v] for v in fixed if v in self.vertex_rows])
        suspects = set(failed)
        return worst, {f for f in faces if self.face_rows[f] in suspects}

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
        references: dict[int,tuple[Vector,float]] = {}
        if self.native is not None:
            registered = [f for f in missing if f in self.face_rows]
            references = {f:(Vector(n),area) for f,(n,area) in zip(
                registered, self.native.references([self.face_rows[f] for f in registered]),
                strict=True)}
        for face in missing:
            corners = tuple(integer_list(self.data.corners(face)))
            points = [self.point(v) for v in corners]
            triangles = [(corners[a],corners[b],corners[c]) for a, b,
                         c in geometry_core.triangle_indices(points)]
            normal,area = (references[face] if face in references else
                           (polygon_normal(points),geometry_core.area(points)))
            self.faces[face] = repair.Face(corners,triangles,normal,area)
        return [self.faces[face] for face in faces]

    def pinned_failure(self, faces: list[int], positions: dict[int,Vector], inside: set[int],
                       normal: Vector, reference: dict[int,Vector] | None,
                       deadline: float | None) -> tuple[bool,int | None]:
        native = self.prepare_native(faces,deadline)
        if native is None:
            return False,None
        def moved(values: dict[int,Vector]) -> list[tuple[int,tuple[float,float,float]]]:
            return [(self.vertex_rows[v],(p.x,p.y,p.z)) for v,
                    p in values.items() if v in self.vertex_rows]
        with geometry.native_call('checking the reshaped faces'):
            failed = native.validate_pinned(
                [self.face_rows[f] for f in faces], moved(positions),
                [self.face_rows[f] for f in faces if f in inside], (normal.x,normal.y,normal.z),
                None if reference is None else moved(reference),
                remaining_seconds(deadline))
        if failed is None:
            return True,None
        for face in faces:
            if self.face_rows[face]==failed:
                return True,face
        raise ValueError("Pinned-face validation returned an unknown registered face")

    def native_valid(self, positions: dict[int,Vector], targets: dict[int,Vector],
                     faces: list[int], deadline: float | None, *,
                     intrinsic: bool = False) -> bool | None:
        native = self.prepare_native(faces,deadline)
        if native is None:
            return None
        with geometry.native_call('checking deformed faces'):
            return native.valid([self.face_rows[f] for f in faces],
                [(self.vertex_rows[v],(p.x,p.y,p.z)) for v,
                 p in positions.items() if v in self.vertex_rows],
                [self.vertex_rows[v] for v in targets if v in self.vertex_rows],intrinsic,
                remaining_seconds(deadline))

    def failure(self, faces: list[int], positions: dict[int,Vector],
                deadline: float | None) -> geometry.FaceFailure | None:
        supported,failed = self.pinned_failure(faces,positions,set(),Vector(),None,deadline)
        if supported and failed is None:
            return None
        records = self.records([failed] if failed is not None else faces)
        for record in records:
            failure = geometry.polygon_failure(
                [placed(self, v, positions) for v in record.corners], record.normal,
                record.area, deadline)
            if failure is not None:
                return failure
        if failed is not None:
            raise ValueError('Native repair validation disagreed with its diagnostic predicate')
        return None

    def valid(self, positions: dict[int, Vector], targets: dict[int, Vector],
              deadline: float | None, faces: list[int] | None = None, *,
              intrinsic: bool = False) -> bool:
        """Validate source orientation and proposed tessellation, allowing fixed path slivers."""
        if faces is None:
            faces = Context(self.data).face_indices(list(positions))
        native = self.native_valid(positions,targets,faces,deadline,intrinsic=intrinsic)
        if native is not None:
            return native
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
        engine = current_engine() if using_native() else None
        suspects = (engine.suspect_faces([tuple(f.normal) for f in records],
                                         [f.area for f in records],
                                         [[tuple(p) for p in polygon] for polygon in points])
                    if engine is not None else range(len(records)))
        for row in suspects:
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
        engine = current_engine() if using_native() else None
        rows: list[int] | None = None
        projector: Projector | None = None
        if engine is not None:
            native = self.prepare_native(face_ids, deadline)
            assert native is not None
            if self.projection is not None:
                rows = list(dict.fromkeys([*positions, *fixed, *self.vertex_rows]))
                projector = self.projection(rows, list(positions))
            projected = (projector is not None and projector.native is not None
                         and projector.native_rows is not None and projector.active is None
                         and all(v in self.vertex_rows for v in positions)
                         and all(projector.source_ids[row] in positions
                                 for row in projector.native_rows))
            if not intrinsic and (self.projection is None or projected):
                moved = [(self.vertex_rows[v], (p.x, p.y, p.z)) for v, p in positions.items()
                         if v in self.vertex_rows]
                fixed_rows = [self.vertex_rows[v] for v in fixed if v in self.vertex_rows]
                native_faces = [self.face_rows[f] for f in face_ids]
                seconds = remaining_seconds(deadline)
                with geometry.native_call('repairing compressed faces'):
                    if projected:
                        assert (projector is not None and projector.native is not None
                                and projector.native_rows is not None)
                        ordered = sorted(projector.native_rows,
                                         key=lambda row: projector.source_ids[row])
                        mapping = [(self.vertex_rows[projector.source_ids[row]],
                                    projector.native_rows[row]) for row in ordered]
                        result, moved, failure = native.repair_projected(
                            native_faces, moved, fixed_rows, projector.native, mapping,
                            projector.tolerance, seconds)
                        if failure is not None:
                            code, failed, distance = failure
                            sources = {projector.native_rows[row]: projector.source_ids[row]
                                       for row in ordered}
                            raise projector.failure(code, {sources[row] for row in failed}, distance)
                    else:
                        result, moved = native.repair(native_faces, moved, fixed_rows, seconds)
                inverse = {row: v for v, row in self.vertex_rows.items()}
                positions.update((inverse[row], Vector(p)) for row, p in moved)
                return result
        if faces is None:
            faces = self.records(face_ids)
        if rows is None:
            rows = list(dict.fromkeys([*positions, *fixed, *(v for f in faces for v in f.corners)]))
            projector = (None if self.projection is None else self.projection(rows, list(positions)))
        indices = {v: i for i, v in enumerate(rows)}
        records = [repair.Face(tuple(indices[v] for v in f.corners),
                               [(indices[a], indices[b], indices[c]) for a, b, c in f.triangles],
                               f.normal, f.area)
            for f in faces]
        state = repair.Repair([self.point(v) for v in rows], records,
            {indices[v]: p.copy() for v, p in positions.items()}, {indices[v] for v in fixed},
            rows, repair.Screening(
                current_engine() if using_native() else None, self.native,
                [self.face_rows[f] for f in face_ids] if self.native is not None else [],
                {indices[v]: self.vertex_rows[v] for v in rows if v in self.vertex_rows}),
            projector, intrinsic)
        polygons, folds = state.screening.candidates(records, list(range(len(records))),
                                                     state.positions, state.source, state.fixed)
        result = state.run(polygons, folds, lambda p, n,
                           a: geometry.polygon_failure(p, n, a, deadline) is None,
                           lambda: geometry.check_deadline(deadline, 'repairing compressed faces'))
        positions.update((rows[i], p) for i, p in state.positions.items())
        return result

    def native_plan(self, targets: dict[int, Vector], frontier: set[int], excluded: set[int],
                    scale: float, stretch_limit: float, deadline: float | None, label: str,
                    validation: str, initial_layers: int, protected: set[int],
                    tolerate_stretch: bool) -> Result | None:
        mesh = self.upload()
        engine = current_engine() if using_native() else None
        if mesh is None or engine is None:
            return None
        if self.source_constraints is not None and self.source_constraints.data is not self.data:
            raise ValueError('Source reflection constraints do not belong to this repair phase')
        if (self.phase_constraints is not None
                and self.phase_constraints.phase.data is not self.data):
            raise ValueError('Partial reflection constraints do not belong to this repair phase')
        if self.phase_constraints is not None and self.source_constraints is not None:
            raise ValueError('A repair cannot have both full and partial reflection constraints')
        context = Context(self.data, deadline=deadline).native()
        assert context is not None
        if self.retained is None:
            retained = engine.RepairPlan(mesh)
            if self.source_constraints is not None:
                retained.set_reflection(self.source_constraints.native_maps(), context,
                                        symmetry.MIRROR_DISTANCE)
            elif self.phase_constraints is not None:
                phase = self.phase_constraints
                originals = phase.phase.originals
                active = np.logical_and(originals>=0,~np.isin(originals,list(phase.excluded)))
                retained.set_phase_reflection(phase.constraints().native_maps(),context,
                    symmetry.MIRROR_DISTANCE,active.view(np.uint8),sorted(phase.boundary))
            self.retained = retained
        diffusion = self.diffusion.native_for(mesh, scale*1e-7)
        try:
            layers, worst, outcome, junctions = self.retained.grow(
                diffusion, context, [(v, (p.x, p.y, p.z)) for v, p in targets.items()],
                sorted(frontier), sorted(protected), sorted(excluded), stretch_limit,
                validation, initial_layers, tolerate_stretch,
                remaining_seconds(deadline))
        except TimeoutError as error:
            raise geometry.CalculationLimit('growing and repairing surrounding geometry') from error
        except engine.ReflectionError as error:
            if self.phase_constraints is not None:
                failed = self.retained.reflection_source()
                if failed is None:
                    raise ValueError('A failed phase correspondence lost its source row') from error
                _ = self.phase_constraints.orbit(failed)
                raise ValueError('Retained phase correspondence disagreed with its source') from error
            raise symmetry.SymmetryError(str(error)) from error
        except ValueError as error:
            raise geometry.native_solve_failure(error, 'adapting surrounding geometry') from error
        return self.finish_native(outcome,layers,worst,junctions,label,stretch_limit,deadline)

    def refuse_native(self, failure: NativeRepairFailure, label: str,
                      deadline: float | None) -> Never:
        """Replay the retained repair diagnostic; an incomplete repair cannot return success."""
        self.retained = failure.owner
        _ = self.finish_native(failure.kind, failure.layers, failure.worst,
            list(failure.junctions), label, failure.limit, deadline)
        raise ValueError(f'Incomplete {label} repair returned a successful diagnostic')

    def finish_native(self, outcome: str, layers: int, worst: float, junctions: list[int],
                      label: str, stretch_limit: float, deadline: float | None) -> Result | None:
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
                    'The affected neighborhood contains nonmanifold geometry', set(junctions))
            case 'stretch':
                raise geometry.CircleRetry(
                    f'I could not spread this {label} into the available surrounding '
                    + 'mesh without severely stretched edges.',
                    f'{layers} surrounding layers; worst stretch {worst:.3g} of '
                    + f'limit {stretch_limit:.3g}')
            case 'repair':
                diagnostic = self.retained.diagnostic()
                if diagnostic is None:
                    raise ValueError('A failed native repair lost its diagnostic face')
                _, polygon, normal, area = diagnostic
                failure = geometry.polygon_failure([Vector(p) for p in polygon],
                                                   Vector(normal), area, deadline)
                if failure is None:
                    raise ValueError('Native repair disagreed with its diagnostic predicate')
                reason, detail = failure.message, failure.diagnostic
            case 'repair_stretch':
                reason = 'Repairing the faces stretched an edge beyond the limit again.'
                detail = f'worst stretch {worst:.3g} of limit {stretch_limit:.3g}'
            case 'validation':
                reason, detail = ('The surface still folds after repair.',
                                  'final tessellation check failed')
            case 'stalled':
                reason, detail = 'The repair stalled.', 'no face failure'
            case _:
                raise ValueError(f'Unknown growing repair outcome: {outcome}')
        raise geometry.CircleRetry(f'I could not make room around the {label}. '+reason,
                                   f'{layers} surrounding layers; '+detail)

    def plan(self, targets: dict[int, Vector], frontier: set[int], excluded: set[int],
             scale: float, stretch_limit: float, deadline: float | None, *,
             accept: Callable[[dict[int, Vector]], bool] | None = None, label: str = 'shape',
             validation: Literal['NONE','SOURCE','EXTERIOR','INTRINSIC'] = 'NONE',
             initial_layers: int = 0, protected: set[int] | None = None,
             tolerate_stretch: bool = False) -> Result:
        geometry.check_deadline(deadline)
        reflected = self.source_constraints is not None or self.phase_constraints is not None
        if accept is None and (self.orbit is None and self.projection is None or reflected):
            native = self.native_plan(targets, frontier, excluded, scale, stretch_limit,
                                      deadline, label, validation, initial_layers,
                                      protected or set(), tolerate_stretch)
            if native is not None:
                return native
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
        reason, detail = 'The repair stalled.', 'no face failure'
        while True:
            geometry.check_deadline(deadline)
            junctions = integer_list(context.junctions(np.array(sorted(unchecked), dtype=np.int32)))
            if junctions:
                raise geometry.PatchProblem.from_indices(
                    'The affected neighborhood contains nonmanifold geometry', set(junctions))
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
            if not using_native():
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
                raise geometry.CircleRetry(
                    f'I could not spread this {label} into the available surrounding '
                    + 'mesh without severely stretched edges.',
                    f'{layers} surrounding layers; worst stretch {worst:.3g} of '
                    + f'limit {stretch_limit:.3g}')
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
                        reason = 'Repairing the faces stretched an edge beyond the limit again.'
                        detail = f'worst stretch {worst:.3g} of limit {stretch_limit:.3g}'
                    elif not validated or accept is not None and not accept(positions):
                        reason, detail = ('The surface still folds after repair.',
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
                    raise geometry.CircleRetry(
                        f'I could not spread this {label} into the available surrounding '
                        + 'mesh without severely stretched edges.',
                        f'{layers} surrounding layers; worst stretch {worst:.3g} of '
                        + f'limit {stretch_limit:.3g}')
                raise geometry.CircleRetry(f'I could not make room around the {label}. '+reason,
                                           f'{layers} surrounding layers; '+detail)


def refuse_source_repair(data: MeshData, failure: NativeRepairFailure, label: str,
                         deadline: float | None) -> Never:
    """Raise the refusal for a native repair that failed over unmodified source ``data``."""
    planner = Planner(data, Diffusion(positions=data.source.positions,
                                      source_edges=data.source.edges, repair=Context(data)))
    planner.refuse_native(failure, label, deadline)
