# SPDX-License-Identifier: CC0-1.0
"""Pinned-face validation and mandatory Circle transition repair over owned source rows."""
from math import isfinite
from typing import Never
from mathutils import Vector
from mathutils.geometry import normal as polygon_normal
from .analysis_engine import NativeFailure, current_engine
from .batch_adapt import Planner, Result
from .batch_data import integer_list, placed
from .batch_arrays import Integers
from .batch_repair import Context
from . import geometry
from . import geometry_core
from . import symmetry
from . import batch_boundary as boundary


def pinned_refusal(inside: bool, reason: geometry_core.FaceFailure,
                   vertices: tuple[int,...]) -> geometry.CircleRetry:
    prefix = ('The proposed circle would damage a face inside the patch.' if inside else
              'The proposed circle would damage an adjoining face whose corners are fixed by the circle.')
    message = f'{prefix} {reason.message}'
    if vertices:
        error = geometry.PatchProblem.from_indices(message+' Show Problem Vertices marks its corners.',set(vertices))
        error.diagnostic = reason.diagnostic
        return error
    return geometry.CircleRetry(message,reason.diagnostic)


def failure(error: ValueError, planner: Planner, details: NativeFailure) -> Never:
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
            raise ValueError('Retained TopoCircle correspondence disagreed with its source') from error
        if planner.source_constraints is not None:
            vertex = source_row if source_row is not None else failed
            if vertex is not None:
                _ = planner.source_constraints.orbit(vertex)
                raise ValueError('Retained TopoCircle correspondence disagreed with its source') from error
        raise symmetry.SymmetryError(str(error)) from error
    projection = details.projection_failure
    if projection is not None:
        code,rows,distance = projection
        raise symmetry.projection_error(code,set(rows),distance) from error
    constrained = details.constraint_face
    if constrained is not None:
        refused = symmetry.SymmetryError('The mirrored positions would damage a face. '+constrained,'')
        if details.vertices:
            refused.args = (f'{refused} Show Problem Vertices marks its corners.',)
            refused.vertices = details.vertices
        raise refused from error
    if details.symmetry_mismatch:
        raise symmetry.SymmetryMismatch(str(error)) from error
    outcome = details.repair
    if outcome is not None:
        planner.refuse_native(outcome, 'circle')
    pinned = details.pinned_face
    if pinned is not None:
        inside,reason = pinned
        raise pinned_refusal(inside,geometry.FaceFailure(reason,''),details.vertices or ()) from error
    raise boundary.native_refusal(error, details) from error


def valid_surface(planner: Planner, positions: dict[int, Vector], faces: list[int],
                  deadline: float | None) -> bool:
    return planner.valid(positions,{},deadline,faces,intrinsic=True)


def surface_refusal(planner: Planner, positions: dict[int,Vector], faces: list[int],
                    deadline: float | None) -> geometry.CircleRetry:
    message = 'A face in the proposed circle folds or collapses after repair.'
    for face in faces:
        geometry.check_deadline(deadline,'locating the failed circle face')
        corners=integer_list(planner.data.corners(face))
        points=[placed(planner,v,positions) for v in corners]
        if not geometry_core.triangles_forward(points,polygon_normal(points)):
            return geometry.PatchProblem.from_indices(message+' Show Problem Vertices marks its corners.',set(corners))
    return geometry.CircleRetry(message)


def plan(planner: Planner, ring: tuple[int, ...], faces: tuple[int, ...],
         targets: dict[int, Vector], normal: Vector, deadline: float | None, *,
         reference: dict[int, Vector] | None = None, originals: Integers | None = None) -> Result:
    """Validate fixed polygons, then widen and repair the transition without source handles."""
    geometry.check_deadline(deadline, 'checking the reshaped faces')
    center = sum((targets[v] for v in ring), Vector())/len(ring)
    radius = sum((targets[v]-center).length for v in ring)/len(ring)
    if not isfinite(radius) or radius <= 1e-12:
        raise geometry.CircleRetry('The selection does not define a usable circle')
    context = Context(planner.data)
    pinned = context.face_indices(list(targets), pinned=True)
    inside = set(faces)
    checked = pinned
    records = planner.records(checked)
    normals = [normal if f in inside else record.normal for f,
               record in zip(checked,records,strict=True)]
    areas = [geometry_core.area([placed(planner, v, reference) for v in record.corners])
             if reference is not None and f in inside else record.area
             for f,record in zip(checked,records,strict=True)]
    points = [[targets[v] for v in record.corners] for record in records]
    for row in range(len(checked)):
        geometry.check_deadline(deadline,'checking the reshaped faces')
        failure = geometry.polygon_failure(points[row],normals[row],areas[row],deadline)
        if failure is not None:
            corners = records[row].corners
            within = checked[row] in inside
            source = (tuple(corners) if originals is None else () if within else
                      tuple(originals.item(v) for v in corners))
            raise pinned_refusal(within,failure,source if all(v>=0 for v in source) else ())
    perimeter = sum((planner.point(a)-planner.point(b)).length for a,
                    b in zip(ring, ring[1:]+ring[:1]))
    if perimeter <= 1e-12:
        raise geometry.CircleRetry('The boundary has no measurable perimeter')
    goal = sum((targets[a]-targets[b]).length for a, b in zip(ring, ring[1:]+ring[:1]))
    return planner.plan(targets, set(ring), set(pinned), radius, 3*max(1., goal/perimeter),
                        deadline, label='circle', validation='INTRINSIC')
