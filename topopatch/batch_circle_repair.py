"""Pinned-face validation and mandatory Circle transition repair over owned source rows."""
from math import isfinite
from typing import Never
from mathutils import Vector
from .analysis_engine import NativeFailure, current_engine, using_native
from .batch_adapt import Planner, Result
from .batch_data import placed
from .batch_repair import Context
from . import geometry
from . import geometry_core
from . import symmetry
from . import batch_boundary as boundary


def failure(error: ValueError, planner: Planner, deadline: float | None,
            details: NativeFailure) -> Never:
    engine = current_engine()
    assert engine is not None
    phase = planner.phase_constraints
    if isinstance(error,engine.ReflectionError):
        source_row = details.source_reflection_vertex
        failed = details.reflection_source
        if phase is not None:
            if source_row is not None:
                _ = phase.source.orbit(source_row)
            elif failed is not None:
                _ = phase.orbit(failed)
            raise ValueError('Retained Circle correspondence disagreed with its source') from error
        if planner.source_constraints is not None:
            vertex = source_row if source_row is not None else failed
            if vertex is not None:
                _ = planner.source_constraints.orbit(vertex)
                raise ValueError('Retained Circle correspondence disagreed with its source') from error
        raise symmetry.SymmetryError(str(error)) from error
    projection = details.projection_failure
    if projection is not None:
        code,rows,distance = projection
        raise symmetry.projection_error(code,set(rows),distance) from error
    constrained = details.constraint_face
    if constrained is not None:
        points,direction,reference_area = constrained
        reason = geometry.polygon_failure([Vector(p) for p in points],Vector(direction),reference_area,deadline)
        if reason is None:
            raise ValueError('Native constraint validation disagreed with its diagnostic predicate') from error
        raise symmetry.SymmetryError('The complete symmetric deformation failed a face check: '
                                     +reason.message,reason.diagnostic) from error
    if details.symmetry_mismatch:
        raise symmetry.SymmetryMismatch(str(error)) from error
    outcome = details.repair
    if outcome is not None:
        planner.refuse_native(outcome, 'circle', deadline)
    pinned = details.pinned_face
    if pinned is not None:
        inside,points,direction,reference_area = pinned
        reason = geometry.polygon_failure([Vector(p) for p in points],Vector(direction),reference_area,deadline)
        if reason is None:
            raise ValueError('Native pinned-face validation disagreed with its diagnostic predicate') from error
        prefix = ('The interior does not fit the circle. ' if inside else
                  'A face outside the circle has every corner on its boundary, and the '
                  + 'new boundary positions would break it. ')
        raise geometry.CircleRetry(prefix+reason.message,reason.diagnostic) from error
    raise boundary.native_refusal(error, details) from error


def valid_surface(planner: Planner, positions: dict[int, Vector], faces: list[int],
                  deadline: float | None) -> bool:
    return planner.valid(positions,{},deadline,faces,intrinsic=True)


def plan(planner: Planner, ring: tuple[int, ...], faces: tuple[int, ...],
         targets: dict[int, Vector], normal: Vector, deadline: float | None, *,
         reference: dict[int, Vector] | None = None, mirrored: bool = False) -> Result:
    """Validate fixed polygons, then widen and repair the transition without source handles."""
    geometry.check_deadline(deadline, 'checking the reshaped faces')
    center = sum((targets[v] for v in ring), Vector())/len(ring)
    radius = sum((targets[v]-center).length for v in ring)/len(ring)
    if not isfinite(radius) or radius <= 1e-12:
        raise geometry.CircleRetry('The selection does not define a usable circle')
    context = Context(planner.data)
    pinned = context.face_indices(list(targets), pinned=True)
    inside = set(faces)
    supported,failed = planner.pinned_failure(pinned,targets,inside,normal,reference,deadline)
    checked = ([failed] if failed is not None else []) if supported else pinned
    records = planner.records(checked)
    normals = [normal if f in inside else record.normal for f,
               record in zip(checked,records,strict=True)]
    areas = [geometry_core.area([placed(planner, v, reference) for v in record.corners])
             if reference is not None and f in inside else record.area
             for f,record in zip(checked,records,strict=True)]
    points = [[targets[v] for v in record.corners] for record in records]
    engine = current_engine() if using_native() else None
    suspects = (engine.suspect_faces(
        [tuple(n) for n in normals], areas,
        [[tuple(p) for p in polygon] for polygon in points]) if engine is not None else
        list(range(len(checked)))) if checked else []
    for row in suspects:
        geometry.check_deadline(deadline,'checking the reshaped faces')
        failure = geometry.polygon_failure(points[row],normals[row],areas[row],deadline)
        if failure is not None:
            prefix = ('The interior does not fit the circle. ' if checked[row] in inside else
                      'A face outside the circle has every corner on its boundary, and the '
                      + 'new boundary positions would break it. ')
            raise geometry.CircleRetry(prefix+failure.message,failure.diagnostic)
    if failed is not None:
        raise ValueError('Native pinned-face validation disagreed with its diagnostic predicate')
    perimeter = sum((planner.point(a)-planner.point(b)).length for a,
                    b in zip(ring, ring[1:]+ring[:1]))
    if perimeter <= 1e-12:
        raise geometry.CircleRetry('The boundary has no measurable perimeter')
    goal = sum((targets[a]-targets[b]).length for a, b in zip(ring, ring[1:]+ring[:1]))
    return planner.plan(targets, set(ring), set(pinned), radius, 3*max(1., goal/perimeter),
                        deadline, label='circle', validation='INTRINSIC' if mirrored else 'NONE')
