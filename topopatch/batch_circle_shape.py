# SPDX-License-Identifier: CC0-1.0
"""Coordinate Circle shaping, projection and mandatory repair from owned BTR inputs."""
import numpy as np
from typing import Never
from mathutils import Vector
from .batch_data import MeshData, integer_list, placed
from .batch_constraints import Constraints
from .batch_diffusion import Context as Diffusion
from .batch_repair import Context as RepairContext
from .analysis_engine import (failure_details, NativeCircleCoordinates, NativeSourceMaps,
                              current_engine, using_native)
from .exact_patch import (ExactPatch, Resolution, circle_request, fit_area, native_circle,
                          proposed_area, selected_patch, take_patch, verify_area)
from .surface import DomeGuide, GoalShape, ProjectionStatus, SurfaceGuide
from .symmetric_regions import project_correspondence
from . import batch_inner as inner
from . import batch_adapt as adapt
from . import batch_circle_repair as repair
from . import batch_boundary as boundary
from . import geometry
from . import symmetry
from . import batch_region_plan as region_plan
from . import batch_border
from . import batch_circle_fill as circle_fill
from . import batch_surroundings as surroundings


def shape_failure(failure: BaseException, data: MeshData, constraints: Constraints | None,
                  diffusion: Diffusion | None, status: ProjectionStatus) -> Never:
    """Report the Rust helper's refusal of a Circle shape, as the stage's caller reports it."""
    engine = current_engine()
    assert engine is not None
    try:
        raise failure
    except TimeoutError as error:
        raise geometry.CalculationLimit('shaping the circle') from error
    except (engine.ReflectionError,engine.SolveError) as error:
        details = failure_details(error)
        previous = details.projection_status
        if previous is not None:
            status.missed,status.outside = previous
            status.projection_started |= details.projection_started
        diffusion=diffusion or Diffusion(positions=data.source.positions,
                                         source_edges=data.source.edges,repair=RepairContext(data))
        reflecting = constraints if constraints is not None and constraints.maps else None
        repair.failure(error,adapt.Planner(data,diffusion,source_constraints=reflecting),details)


def native_maps(constraints: Constraints | None) -> NativeSourceMaps:
    """Constraints without mirror maps describe an unmirrored mesh, as on the Python path."""
    return () if constraints is None or not constraints.maps else constraints.native_maps()


def prepared(data: MeshData, goal_shape: GoalShape,
             status: ProjectionStatus, smooth: bool,
             constraints: Constraints | None, diffusion: Diffusion | None, deadline: float | None,
             relax: bool, layers: int, exact: bool = False, *,
             resolution: Resolution | None = None) -> NativeCircleCoordinates:
    """Shape a coordinate Circle in one Rust helper call, resolving the patch from the
    selection; `resolution` receives the patch it resolved."""
    context = data.native_regions(deadline)
    assert context is not None
    circled = native_circle(context, circle_request(
        'SMOOTH' if smooth else 'CIRCULARIZE', goal_shape,
        constrained=bool(constraints is not None and constraints.maps), relax=relax,
        layers=layers, tangent=goal_shape!='FLAT', exact=exact), native_maps(constraints), deadline)
    _ = take_patch(circled, resolution)
    if circled.failure is not None:
        shape_failure(circled.failure,data,constraints,diffusion,status)
    owned = circled.coordinates
    assert owned is not None
    status.missed,status.outside = owned.missed,owned.outside
    status.projection_started |= owned.started
    status.optional_relaxation_notes += tuple(owned.relaxation_notes)
    status.search_limited |= owned.relaxation_limited
    return owned


def plan(data: MeshData, patch: ExactPatch | None, goal_shape: GoalShape,
         status: ProjectionStatus, *, smooth: bool,
         constraints: Constraints | None, diffusion: Diffusion | None,
         deadline: float | None, relax: bool = False, layers: int = 0,
         exact: bool = False, resolution: Resolution | None = None) -> adapt.Result:
    """Plan a coordinate Circle. With the Rust helper `patch` is always None: the same call
    resolves it (`resolution` receives it). Python Code Only resolves it first when missing."""
    geometry.check_deadline(deadline, 'preparing the circle')
    if using_native():
        assert patch is None, 'With the Rust helper the circle call resolves its own patch'
        owned=prepared(data,goal_shape,status,smooth,constraints,diffusion,deadline,relax,
                       layers,exact,resolution=resolution)
        return adapt.Result({v:Vector(p) for v,p in owned.positions()},owned.layers,owned.worst)
    if patch is None:
        patch = selected_patch(data, () if constraints is None else constraints.maps,
                               deadline=deadline)
        if resolution is not None:
            resolution.patch = patch
    diffusion = diffusion or Diffusion(positions=data.source.positions,
                                       source_edges=data.source.edges, repair=RepairContext(data))
    ring = patch.ring_indices
    source = data.source.positions
    flat = {i: p.copy() for i, p in patch.targets.items()}
    guide = ((DomeGuide.capture(flat, Vector(
        tuple( source.item(patch.seed, axis) for axis in range(3)))) if goal_shape == 'DOME' else
              SurfaceGuide.from_source(data.source, tuple(patch.face_indices), list(flat.values()),
                                       1.))
             if goal_shape != 'FLAT' else None)
    normal = (flat[ring[1]]-flat[ring[0]]).cross(flat[ring[2]]-flat[ring[1]]).normalized()
    data.index()
    edge = next(
        e for e in integer_list(data.vertex_edges.at(ring[0])) if ring[1] in boundary.ends(data, e))
    if not boundary.winds_with(data, ring, patch.face_indices, edge):
        normal = -normal
    maps = constraints.invariants(ring, patch.face_indices) if constraints is not None else ()
    if smooth:
        vertices = integer_list(
            np.unique( np.concatenate( [data.corners(f) for f in sorted(patch.face_indices)])))
        scale = max((co-flat[ring[0]]).length for co in flat.values())
        flat.update(diffusion.distribute(data, vertices, flat, max(scale*1e-6, 1e-12), deadline))
    else:
        _ = inner.targets(data, list(patch.face_indices), ring, flat, deadline, diffusion)
    def order(i: int) -> tuple[float, float, float, int]:
        return source.item(i, 0), source.item(i, 1), source.item(i, 2), i
    flat = project_correspondence(flat, maps, order)
    if isinstance(guide, SurfaceGuide):
        shaped = fit_area(data, tuple(patch.face_indices), flat, patch, normal, guide=guide,
                          strength=1., status=status, reflection_maps=maps, deadline=deadline)
    else:
        shaped = (guide.project(
            flat, 1., status,
            check=lambda: geometry.check_deadline(deadline, 'projecting the circle'),
            deadline=deadline)
                  if guide is not None else flat)
        shaped = project_correspondence(shaped, maps, order)
        shaped = fit_area(data, tuple(patch.face_indices), shaped, patch, normal, deadline=deadline)
    if constraints is not None:
        constraints.project(shaped, strict=True)
    reflecting = constraints if constraints is not None and constraints.maps else None
    planner = adapt.Planner(data, diffusion,
                            orbit=None if reflecting is None else reflecting.orbit,
                            projection=None if reflecting is None else reflecting.capture,
                            source_orbit=None if reflecting is None else reflecting.orbit,
                            source_constraints=reflecting)
    result = repair.plan(planner, tuple(ring), tuple(patch.face_indices), shaped, normal, deadline)
    selected_faces = list(patch.face_indices)
    if not repair.valid_surface(planner,result.positions,selected_faces,deadline):
        raise repair.surface_refusal(planner,result.positions,selected_faces,deadline)
    if constraints is not None:
        constrain(planner, result.positions, constraints, deadline)
    geometry.check_deadline(deadline,'finishing the circle repair')
    def check_area(positions: dict[int, Vector]) -> None:
        geometry.check_deadline(deadline,'checking the circle area')
        actual = proposed_area(data, tuple(patch.face_indices), positions)
        geometry.check_deadline(deadline,'checking the circle area')
        verify_area(actual, patch.area)

    baseline_error = None
    if exact:
        try:
            check_area(result.positions)
        except geometry.CircleRetry as error:
            baseline_error = error
    relaxed = False
    if relax:
        trial = result.positions.copy()
        progress = status.snapshot()
        try:
            relax_interior(data,patch,trial,constraints,deadline,progress)
        except (geometry.CircleRetry,geometry.CalculationLimit) as error:
            skip_relaxation(status,'Relax Interior',error)
        else:
            result.positions.update(trial)
            status.restore(progress)
            relaxed = True
    if not relaxed and baseline_error is not None:
        raise baseline_error
    if layers>0:
        trial = result.positions.copy()
        try:
            relax_surroundings(data,patch,trial,layers+result.surrounding_layers,
                               goal_shape!='FLAT',constraints,deadline)
            if exact and not relaxed:
                check_area(trial)
        except (geometry.CircleRetry,geometry.CalculationLimit) as error:
            skip_relaxation(status,'Relax Outward',error)
        else:
            result.positions.update(trial)
    return result


def skip_relaxation(status: ProjectionStatus, label: str, error: geometry.CircleRetry |
                    geometry.CalculationLimit) -> None:
    status.search_limited |= isinstance(error,geometry.CalculationLimit)
    status.optional_relaxation_notes += (f'Skipped {label}. {str(error).rstrip(".")}.',)


def constrain(planner: adapt.Planner, positions: dict[int, Vector], constraints: Constraints,
              deadline: float | None) -> None:
    constraints.project(positions, strict=True)
    for record in planner.records(RepairContext(planner.data).face_indices(list(positions))):
        failure = geometry.polygon_failure(
            [placed(planner, v, positions) for v in record.corners], record.normal,
            record.area, deadline)
        if failure is not None:
            error=symmetry.SymmetryError('The mirrored positions would damage a face. '
                +failure.message+' Show Problem Vertices marks its corners.',failure.diagnostic)
            error.vertices=tuple(sorted(record.corners))
            raise error


def relax_interior(data: MeshData, patch: ExactPatch, positions: dict[int, Vector],
                   constraints: Constraints | None, deadline: float | None,
                   status: ProjectionStatus) -> None:
    """Relax the completed patch against its proposed surface without rebinding native faces."""
    geometry.check_deadline(deadline, 'relaxing the completed patch')
    data.index()
    ring, faces = patch.ring_indices, patch.face_indices
    vertices = {v for f in faces for v in integer_list(data.corners(f))}
    interior = vertices-set(ring)
    maps = constraints.invariants(ring, faces) if constraints is not None else ()
    masks = tuple(mask for mask, _ in maps)
    captured, rows = region_plan.capture_relax(data, tuple(ring), set(faces), deadline, masks,
                                               positions=positions)
    relaxed = {rows[i]: p for i, p in captured.plan(deadline, status, masks).items()}
    positions.update(relaxed)
    if constraints is not None:
        for vertex in interior:
            for other, mask in constraints.orbit(vertex):
                if other not in vertices:
                    positions[other] = symmetry.reflected(relaxed[vertex], mask)
        constrain(adapt.Planner(data, Diffusion()), positions, constraints, deadline)


def relax_surroundings(data: MeshData, patch: ExactPatch, positions: dict[int, Vector],
                       layers: int, tangent: bool, constraints: Constraints | None,
                       deadline: float | None) -> None:
    """Smooth outside the completed Circle while preserving its patch and reflected images."""
    prepared = circle_fill.positioned(data, positions)
    border = batch_border.capture(
        prepared, tuple(patch.face_indices), layers, False, deadline,
        () if constraints is None else tuple(axis for axis, _ in constraints.maps),
        None if constraints is None else batch_border.Correspondence(
            constraints.maps,owner=constraints.source_owner()))
    reference = None if constraints is None else surroundings.Reference(data, dict(positions),
                                                                        deadline)
    positions.update(border.plan(deadline,tangent,reference))
    if constraints is not None:
        constrain(adapt.Planner(data, Diffusion()), positions, constraints, deadline)
