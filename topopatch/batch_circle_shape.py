# SPDX-License-Identifier: CC0-1.0
"""Coordinate Circle shaping, projection and mandatory repair from owned BTR inputs."""
from dataclasses import dataclass
import numpy as np
from typing import Never
from mathutils import Vector
from .batch_area import Area
from .batch_data import FineSurface, MeshData, integer_list, placed
from .batch_constraints import Constraints
from .batch_diffusion import Context as Diffusion
from .batch_repair import Context as RepairContext
from .analysis_engine import (failure_details, NativeCircleCoordinates, NativeSourceMaps,
                              current_engine, using_native)
from .exact_patch import (ExactPatch, Resolution, circle_request, fit_area, fit_rows, native_circle,
                          proposed_area, selected_patch, take_patch)
from .surface import DomeGuide, GoalShape, ProjectionStatus, SurfaceGuide
from .symmetric_regions import OrbitOrder, project_correspondence
from . import batch_inner as inner
from . import batch_adapt as adapt
from . import batch_circle_repair as repair
from . import batch_boundary as boundary
from . import batch_region_input, batch_regions, crossings, geometry
from . import fill_score, goal_surface
from . import symmetry
from . import batch_region_plan as region_plan
from . import batch_border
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
            status.missed,status.outside = previous.missed,previous.outside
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
             relax: bool, layers: int, *,
             resolution: Resolution | None = None) -> NativeCircleCoordinates:
    """Shape a coordinate Circle in one Rust helper call, resolving the patch from the
    selection; `resolution` receives the patch it resolved."""
    context = data.native_regions(deadline)
    assert context is not None
    circled = native_circle(context, circle_request(
        'SMOOTH' if smooth else 'CIRCULARIZE', goal_shape,
        constrained=bool(constraints is not None and constraints.maps), relax=relax,
        layers=layers, tangent=goal_shape!='FLAT'), native_maps(constraints), deadline)
    _ = take_patch(circled, resolution)
    if circled.failure is not None:
        shape_failure(circled.failure,data,constraints,diffusion,status)
    owned = circled.coordinates
    assert owned is not None
    status.missed,status.outside = owned.missed,owned.outside
    status.projection_started |= owned.started
    status.optional_relaxation_notes += tuple(owned.relaxation_notes)
    status.search_limited |= owned.relaxation_limited
    status.area_change = owned.area_change
    return owned


@dataclass
class Movement:
    """Asks a coordinate Circle for its surface as a fill replaces it, and receives it."""
    surface: FineSurface | None = None


def moved_surface(data: MeshData, patch: ExactPatch, guide: SurfaceGuide | DomeGuide | None, normal: Vector,
                  planes: int, status: ProjectionStatus, movement: Movement,
                  deadline: float | None) -> dict[int, Vector]:
    """Move the patch's surface with its border onto the circle, scaled to the patch's area, and
    return where that puts the patch's own vertices (native `circle_coordinates::moved_surface`).

    The border's movement spreads over a refined copy of the surface, so neither the circle's
    size nor the surface depends on how the interior is cut up, and a border that is already a
    circle moves nothing. A Flat or Dome fill leaves the surface: its interior spreads out in
    the circle's plane first. `planes` are the axes of the patch's own mirror planes, as a mask.
    """
    ground = goal_surface.PatchGround.capture(data, (tuple(patch.ring_indices),), patch.face_indices, deadline)
    mesh,local = ground.ground.mesh,ground.local
    base = mesh.points if isinstance(guide, SurfaceGuide) else [(0., 0., 0.)]*len(mesh.points)
    moves = ground.spread({local[v]: fill_score.sub((p.x, p.y, p.z), base[local[v]])
                           for v, p in patch.targets.items()}, deadline)
    placed = {v: Vector((p[0]+by[0], p[1]+by[1], p[2]+by[2]))
              for v, (p, by) in enumerate(zip(base, moves, strict=True))}
    if isinstance(guide, DomeGuide):
        placed = guide.project(placed, 1., status, deadline=deadline,
            check=lambda: geometry.check_deadline(deadline, 'projecting the circle'))
    area = Area(np.array(mesh.points, dtype=np.float32),
                np.arange(0, 3*len(mesh.triangles)+1, 3, dtype=np.int32),
                np.array(mesh.triangles, dtype=np.int32).reshape(-1))
    fitted = fit_rows(area, placed, patch, normal, {v: OrbitOrder(p, v) for v, p in enumerate(mesh.points)},
                      guide=guide if isinstance(guide, SurfaceGuide) else None, status=status, deadline=deadline,
                      follow=True)
    points = [fitted[v] for v in range(len(mesh.points))]
    ground.hold_planes(points, planes)
    status.area_change = area.evaluate(fitted)/patch.area-1
    count = len(ground.vertices)
    movement.surface = FineSurface.build(data.source, ground.triangles(len(data.source.positions)),
        [(p.x, p.y, p.z) for p in points[count:]])
    return dict(zip(ground.vertices, points[:count], strict=True))


def plan(data: MeshData, patch: ExactPatch | None, goal_shape: GoalShape,
         status: ProjectionStatus, *, smooth: bool,
         constraints: Constraints | None, diffusion: Diffusion | None,
         deadline: float | None, relax: bool = False, layers: int = 0,
         resolution: Resolution | None = None,
         movement: Movement | None = None) -> adapt.Result:
    """Plan a coordinate Circle; with `movement`, as the surface of a fill (Python Code Only).
    With the Rust helper `patch` is always None: the same call resolves it (`resolution`
    receives it). Python Code Only resolves it first when missing."""
    geometry.check_deadline(deadline, 'preparing the circle')
    if using_native():
        assert patch is None, 'With the Rust helper the circle call resolves its own patch'
        owned=prepared(data,goal_shape,status,smooth,constraints,diffusion,deadline,relax,
                       layers,resolution=resolution)
        return adapt.Result({p.vertex:Vector(p.point) for p in owned.positions()},owned.layers,
                            owned.worst)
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
    if not boundary.winds_with(data, ring, patch.face_indices):
        normal = -normal
    maps = constraints.invariants(ring, patch.face_indices) if constraints is not None else ()
    if movement is not None:
        pass  # `moved_surface` places every vertex.
    elif smooth:
        vertices = integer_list(
            np.unique( np.concatenate( [data.corners(f) for f in sorted(patch.face_indices)])))
        scale = max((co-flat[ring[0]]).length for co in flat.values())
        flat.update(diffusion.distribute(data, vertices, flat, max(scale*1e-6, 1e-12), deadline))
    else:
        _ = inner.targets(data, list(patch.face_indices), ring, flat, deadline, diffusion)
    def order(i: int) -> OrbitOrder:
        return OrbitOrder((source.item(i, 0), source.item(i, 1), source.item(i, 2)), i)
    if movement is None:
        flat = project_correspondence(flat, maps, order)
    if movement is not None:
        planes = sum(entry.mask for entry in maps if entry.mask.bit_count() == 1)
        shaped = project_correspondence(
            moved_surface(data, patch, guide, normal, planes, status, movement, deadline), maps, order)
    elif isinstance(guide, SurfaceGuide):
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
    result = repair.plan(planner, tuple(ring), tuple(patch.face_indices), shaped, normal, deadline,
                         replaced=movement is not None)
    selected_faces = list(patch.face_indices)
    if movement is None and not repair.valid_surface(planner,result.positions,selected_faces,deadline):
        raise repair.surface_refusal(planner,result.positions,selected_faces,deadline)
    if constraints is not None:
        constrain(planner, result.positions, constraints, deadline)
    geometry.check_deadline(deadline,'finishing the circle repair')
    # A fill replaces the patch and its mirror images.
    replaced: set[int] = (set() if movement is None else
        {f for image in batch_region_input.images(data,
            (batch_regions.Region(tuple(ring),frozenset(patch.face_indices)),),
            () if constraints is None else constraints.maps,deadline,replacement=True)
         for f in image.faces})
    if relax:
        trial = result.positions.copy()
        progress = status.snapshot()
        try:
            relax_interior(data,patch,trial,constraints,deadline,progress)
            crossings.refuse(data,trial,replaced,deadline)
        except (geometry.CircleRetry,geometry.CalculationLimit) as error:
            skip_relaxation(status,'Relax Interior',error)
        else:
            result.positions.update(trial)
            status.restore(progress)
    if layers>0:
        trial = result.positions.copy()
        try:
            relax_surroundings(data,patch,trial,layers+result.surrounding_layers,
                               goal_shape!='FLAT',constraints,deadline)
        except (geometry.CircleRetry,geometry.CalculationLimit) as error:
            skip_relaxation(status,'Relax Outward',error)
        else:
            result.positions.update(trial)
    crossings.refuse(data,result.positions,replaced,deadline)
    if movement is None:
        status.area_change = proposed_area(data,tuple(patch.face_indices),result.positions)/patch.area-1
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
    masks = tuple(entry.mask for entry in maps)
    captured = region_plan.capture_relax(data, tuple(ring), set(faces), deadline, masks,
                                         positions=positions)
    relaxed = {captured.rows[i]: p for i, p in captured.relax.plan(deadline, status, masks).items()}
    positions.update(relaxed)
    if constraints is not None:
        for vertex in interior:
            for member in constraints.orbit(vertex):
                if member.vertex not in vertices:
                    positions[member.vertex] = symmetry.reflected(relaxed[vertex], member.mask)
        constrain(adapt.Planner(data, Diffusion()), positions, constraints, deadline)


def relax_surroundings(data: MeshData, patch: ExactPatch, positions: dict[int, Vector],
                       layers: int, tangent: bool, constraints: Constraints | None,
                       deadline: float | None) -> None:
    """Smooth outside the completed Circle while preserving its patch and reflected images."""
    prepared = data.moved(positions)
    border = batch_border.capture(
        prepared, tuple(patch.face_indices), layers, False, deadline,
        () if constraints is None else tuple(entry.axis for entry in constraints.maps),
        None if constraints is None else batch_border.Correspondence(
            constraints.maps,owner=constraints.source_owner()))
    reference = None if constraints is None else surroundings.Reference(data, dict(positions),
                                                                        deadline)
    positions.update(border.plan(deadline,tangent,reference))
    if constraints is not None:
        constrain(adapt.Planner(data, Diffusion()), positions, constraints, deadline)
