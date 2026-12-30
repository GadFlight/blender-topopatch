# SPDX-License-Identifier: CC0-1.0
"""Owned corner-defined polygon shaping, followed by ordinary Topopatch publication."""
from collections.abc import Callable
from dataclasses import dataclass, replace
from math import atan2
import numpy as np
from bmesh.types import BMesh
from mathutils import Vector
from .geometry import (CalculationLimit, CircleRetry, FloatVector, Rows, check_deadline,
                       fit_polygon)
from .patch_result import BasePatch
from .surface import GoalShape, ProjectionStatus, SurfaceGuide, FULL_STRENGTH, FULL_REACH
from .symmetric_regions import OrbitOrder, project_correspondence
from .batch_data import FineSurface, MeshData, integer_list
from .batch_constraints import Constraints
from .batch_diffusion import Context as Diffusion
from .batch_repair import Context as RepairContext
from .batch_adapt import Planner, refuse_source_repair
from .batch_outward import PolygonTable
from .analysis_engine import failure_details, current_engine, NativePolygoned, using_native
from .batch_boundary import native_refusal, winds_with
from .batch_arrays import Maps, map_buffers
from .geometry_core import native_call, remaining_seconds
from . import batch_rebuild
from . import patch_plan
from . import batch_polygon, crossings, goal_surface, symmetry
from . import batch_regions
from . import batch_region_input as region_input
from . import mesh_snapshot
from . import recovery_mesh
from . import batch_data

# Dense corner fitting grows cubically; a large selected ring is not a corner selection.
MAX_CORNERS = 256


@dataclass(frozen=True, slots=True)
class Corners:
    """Polygon corners in cyclic order and the plane they were ordered in (native `Corners`)."""
    rows: list[int]
    center: Vector
    u: Vector
    v: Vector


def ordered_corners(data: MeshData, vertices: list[int]) -> Corners:
    """Infer cyclic order in the best-fit plane, requiring convex corners."""
    if len(vertices) < 3:
        raise CircleRetry(
            'Select at least three corner vertices, with no intervening vertices ' + 'selected.')
    if len(vertices) > MAX_CORNERS:
        raise CircleRetry(f'Select at most {MAX_CORNERS} polygon corners; leave intermediate '
                          + 'side vertices unselected.')
    points = {v: Vector(tuple(data.source.positions.item(v, axis) for axis in range(3)))
              for v in vertices}
    center = sum(points.values(), Vector())/len(vertices)
    array: Rows = np.array([tuple(points[v]-center) for v in vertices], dtype=np.float64)
    if not np.isfinite(array).all():
        raise CircleRetry('A selected polygon corner has a nonfinite position.')
    decomposition = np.linalg.svd(array, full_matrices=False)
    values: FloatVector = decomposition[1]
    axes: Rows = decomposition[2]
    if values.tolist()[1] <= max(values.tolist()[0]*1e-6, 1e-12):
        raise CircleRetry('The selected polygon corners are coincident or nearly collinear.')
    u = Vector(tuple(float(x) for x in axes.tolist()[0]))
    normal = Vector(tuple(float(x) for x in axes.tolist()[-1]))
    data.index()
    faces = integer_list(data.affected(np.array(vertices, dtype=np.int32)))
    average = Vector()
    if faces:
        normals = PolygonTable([data.corners(f) for f in faces],
                               np.array(vertices, dtype=np.int32)).normals(data.source.positions).vertices
        summed: FloatVector = np.asarray(np.sum(normals, axis=0), dtype=np.float64)
        average = Vector((summed.item(0), summed.item(1), summed.item(2)))
    if normal.dot(average) < 0:
        normal = -normal
    v_axis = normal.cross(u).normalized()
    ordered = sorted(vertices,
                     key=lambda p: atan2((points[p]-center).dot(v_axis), (points[p]-center).dot(u)))
    scale = max((points[p]-center).length for p in vertices)
    if any((points[b]-points[a]).cross(points[c]-points[b]).dot(normal) <= scale*scale*1e-8 for a,
           b, c in zip(ordered, ordered[1:]+ordered[:1], ordered[2:]+ordered[:2])):
        raise CircleRetry('Select the corners of one convex polygon; leave interior and '
                          + 'intermediate side vertices unselected.')
    return Corners(ordered, center, u, v_axis)


@dataclass
class Shape:
    positions: dict[int, Vector]
    faces: set[int]
    # The surface the sides moved over, taken along with them.
    fine: FineSurface
    count: int


def polygon_request(angles: float, equal_sides: float, goal: GoalShape, constrained: bool,
                    outline: batch_regions.PolygonOutline | None) -> dict[str, object]:
    """A Polygon request for `RegionContext.polygon` (`region_polygon.rs`), reusing the
    outline an earlier request on the same selection routed."""
    return {'angles': angles, 'equal': equal_sides, 'goal': goal, 'constrained': constrained,
            'outline': None if outline is None else outline.native}


def polygon_fill(data: MeshData, angles: float, equal_sides: float, status: ProjectionStatus,
                 goal: GoalShape, constraints: Constraints | None,
                 selection: batch_regions.Selection) -> batch_rebuild.PolygonFill:
    """The Polygon stages of the request's one Rust helper call: `take` records the outline
    it routed and the shape's projection, and raises a failure of either."""
    engine = current_engine()
    assert engine is not None
    axes = () if constraints is None else tuple(entry.axis for entry in constraints.maps)
    def take(polygoned: NativePolygoned) -> None:
        owner = polygoned.outline
        retained = selection.polygon
        if owner is not None and (retained is None or retained.native is not owner):
            selection.polygon = batch_regions.PolygonOutline(tuple(owner.corners()), axes,
                                                             None, None, owner)
        error = polygoned.failure
        if error is not None:
            details = failure_details(error)
            progress = details.projection_status
            if progress is not None:
                status.missed += progress.missed
                status.outside += progress.outside
                status.projection_started = details.projection_started
            if isinstance(error, TimeoutError):
                raise CalculationLimit(polygoned.stage) from error
            if isinstance(error, ValueError):
                if details.repair is not None:
                    refuse_source_repair(data, details.repair, 'polygon')
                if constraints is not None:
                    constraints.refused(error)
                if isinstance(error, engine.SolveError):
                    raise native_refusal(error) from error
            raise error
        shaped = polygoned.shape
        assert shaped is not None
        status.missed += shaped.missed
        status.outside += shaped.outside
        if goal == 'ORIGINAL':
            status.projection_started = shaped.started
    retained = selection.polygon
    return batch_rebuild.PolygonFill(polygon_request(
        angles, equal_sides, goal, constraints is not None,
        retained if retained is not None and retained.native is not None else None), take)


def shape(data: MeshData, angles: float, equal_sides: float, status: ProjectionStatus,
          deadline: float | None = None, *, goal_shape: GoalShape = 'ORIGINAL',
          constraints: Constraints | None = None,
          selection: batch_regions.Selection | None = None) -> Shape:
    """Complete corner fitting, side routing, projection and exterior repair from owned rows.

    Python Code Only; the Rust helper makes the same decisions in the Polygon's one call
    (`polygon_fill`).
    """
    check_deadline(deadline, 'preparing polygon corners')
    if selection is not None and selection.data is not data:
        raise ValueError('Polygon selection does not belong to this input phase')
    if constraints is not None and constraints.data is not data:
        raise ValueError('Polygon symmetry does not belong to this input phase')
    ordered = ordered_corners(data,
        integer_list(np.flatnonzero(
            data.source.flags['.select_vert'] & ~data.source.flags['.hide_vert']).astype(np.int32)))
    corners,center,u,v_axis = ordered.rows,ordered.center,ordered.u,ordered.v
    if any(data.hidden_geometry.item(v) for v in corners):
        raise CircleRetry('A selected polygon corner touches hidden geometry. Reveal it first.')
    normal = u.cross(v_axis).normalized()
    axes = () if constraints is None else tuple(entry.axis for entry in constraints.maps)
    indices = tuple(corners)
    outline = None if selection is None else selection.polygon
    # An outline the Rust helper routed keeps its sides and faces there.
    if (outline is None or outline.native is not None or outline.corners != indices
            or outline.axes != axes):
        def orbit(vertex: int) -> dict[int, int]:
            assert constraints is not None
            return constraints.orbit(vertex).by_mask()
        outline = batch_polygon.outline(data, corners, axes,
                                        None if constraints is None else orbit, deadline)
        if selection is not None:
            selection.polygon = outline
    diffusion = Diffusion(positions=data.source.positions, source_edges=data.source.edges,
                          repair=RepairContext(data))
    reflecting = constraints if constraints is not None and constraints.maps else None
    planner = Planner(data, diffusion, orbit=None if reflecting is None else reflecting.orbit,
                      projection=None if reflecting is None else reflecting.capture,
                      source_orbit=None if reflecting is None else reflecting.orbit,
                      source_constraints=reflecting)
    sides = outline.sides
    ring = [v for side in sides for v in side[:-1]]
    plane = [Vector(((planner.point(p)-center).dot(u), (planner.point(p)-center).dot(v_axis),
                     0.)) for p in corners]
    fitted = fit_polygon(plane, angles, equal_sides, deadline)
    corner_targets = {p: center+u*q.x+v_axis*q.y
        + normal*(planner.point(p)-center).dot(normal)*(1-max(angles, equal_sides))
        for p, q in zip(corners, fitted, strict=True)}
    if angles == 0 and equal_sides == 0:
        corner_targets = {p: planner.point(p).copy() for p in corners}
    scale = max((planner.point(p)-center).length for p in corners)
    if goal_shape == 'FLAT' and max(
        abs((co-center).dot(normal)) for co in corner_targets.values()) > scale*1e-5:
        raise CircleRetry('Flat requires coplanar corners. Choose Original Surface to retain '
                          + 'their heights, or increase regularity to bring them into a plane.')
    targets: dict[int, Vector] = {}
    for side in sides:
        lengths = [(planner.point(b)-planner.point(a)).length for a, b in zip(side, side[1:])]
        total, travelled = sum(lengths), 0.
        for i, p in enumerate(side):
            targets[p] = corner_targets[side[0]]+(
                corner_targets[side[-1]] - corner_targets[side[0]])*(travelled/total)
            if i < len(lengths):
                travelled += lengths[i]
    guide = (SurfaceGuide.from_source(data.source, tuple(sorted(outline.faces)),
                                      list(targets.values()), FULL_REACH, normal=normal)
             if goal_shape == 'ORIGINAL' else None)
    if guide is not None:
        maps = constraints.invariants(ring, set()) if constraints is not None else ()
        targets = guide.project(targets, FULL_STRENGTH, status,
                                check=lambda: check_deadline(deadline, 'projecting polygon sides'),
                                deadline=deadline)
        targets = project_correspondence(targets, maps,
                                         lambda v: OrbitOrder.of(planner.point(v), v))
    if angles == 0 and equal_sides == 0:
        targets.update((p, planner.point(p).copy()) for p in corners)
    replaced = set(outline.faces)
    patches = [goal_surface.Patch((tuple(ring),), outline.faces)]
    normals = [normal]
    if constraints is not None:
        images = region_input.images(data, (batch_regions.Region(tuple(ring), outline.faces),), constraints.maps,
                                     deadline, replacement=True)
        for image in images:
            replaced.update(image.faces)
            if outline.faces.isdisjoint(image.faces):
                patches.append(goal_surface.Patch((image.ring,), image.faces))
                normals.append(Vector(symmetry.reflected(normal, image.mask)))
        constraints.project(targets, strict=True)
    fixed = {v for f in replaced for v in integer_list(data.corners(f))}-targets.keys()
    scale = max((co-center).length for co in targets.values())
    repair = planner.plan(targets, set(targets), replaced, scale, 3., deadline, protected=fixed,
                          validation='EXTERIOR', label='polygon')
    crossings.refuse(data, repair.positions, replaced, deadline)
    positions = dict(repair.positions)
    # The patch's surface follows its new sides.
    rims = {v: positions.get(v, data.point(v)) for patch in patches for rim in patch.rims for v in rim}
    moves = goal_surface.carry(data, patches, normals, rims,
                               constraints or Constraints(data, (), deadline), deadline)
    positions.update(moves.moved)
    return Shape(positions, set(outline.faces), moves.fine(data), len(corners))


def selected_outline(selection: batch_regions.Selection, maps: Maps, deadline: float | None
                     ) -> batch_regions.PolygonOutline | None:
    """The outline of the selected corners, which can enclose stray and missing faces, or None if
    it is refused (Python Code Only)."""
    data = selection.data
    constraints = Constraints(data,maps,deadline)
    try:
        corners = ordered_corners(data,integer_list(np.flatnonzero(
            data.source.flags['.select_vert'] & ~data.source.flags['.hide_vert']).astype(np.int32))).rows
        return batch_polygon.outline(data,corners,tuple(entry.axis for entry in maps),
            lambda v: constraints.orbit(v).by_mask(),deadline,damaged=True)
    except CircleRetry:
        return None


def hole_rims(selection: batch_regions.Selection, maps: Maps, deadline: float | None
              ) -> tuple[tuple[int, ...], ...]:
    """The rims of the holes inside the outline of the selected corners and its mirror images,
    each wound as the missing face. An outline that is refused has none."""
    data = selection.data
    native = data.native_regions(deadline)
    if native is not None:
        with native_call('finding holes in the polygon'):
            return tuple(tuple(rim) for rim in
                         native.hole_rims(map_buffers(maps),False,True,remaining_seconds(deadline)))
    outline = selected_outline(selection,maps,deadline)
    if outline is None:
        return ()
    ring = [v for side in outline.sides for v in side[:-1]]
    if not winds_with(data,ring,set(outline.faces)):
        ring = [ring[0],*ring[:0:-1]]
    return region_input.rims_inside(data,(batch_regions.Region(tuple(ring),outline.faces),),maps,deadline)


def rebuild_polygon(
        bm: BMesh, angles: float, equal_sides: float, status: ProjectionStatus,
        deadline: float | None = None, *, goal_shape: GoalShape = 'ORIGINAL',
        surrounding_layers: int = 0, allow_tris: bool = False,
        constraints: Constraints | None = None, mode: patch_plan.PatchInterior,
        capture_base: Callable[[BasePatch], None] | None = None,
        data: MeshData | None = None, selection: batch_regions.Selection | None = None,
        donor_source: recovery_mesh.MeshState | None = None) -> batch_rebuild.Planned:
    """Capture input when needed and bind only ordinary Topopatch's publication boundary."""
    if selection is not None:
        data = selection.data
    if data is None:
        data = MeshData(mesh_snapshot.capture_prepared(bm, 0))
    selected = selection or batch_regions.Selection(data)
    def corners() -> int:
        outline = selected.polygon
        assert outline is not None
        return len(outline.corners)
    counted: Callable[[BasePatch], None] | None = None
    if capture_base is not None:
        def with_count(base: BasePatch) -> None:
            capture_base(replace(base, count=corners()))
        counted = with_count
    if using_native():
        # One Rust helper call shapes the polygon and fills it (`region_polygon.rs`).
        token = batch_rebuild.polygon_fill.set(polygon_fill(
            data, angles, equal_sides, status, goal_shape, constraints, selected))
        try:
            plan = patch_plan.rebuild(bm, mode, deadline, status=status,
                goal_shape=goal_shape, constraints=constraints, allow_tris=allow_tris,
                surrounding_layers=surrounding_layers,
                donor_source=donor_source, selection=selected, capture_base=counted).plan
        finally:
            batch_rebuild.polygon_fill.reset(token)
        return batch_rebuild.Planned(plan, corners())
    shaped = shape(data, angles, equal_sides, status, deadline, goal_shape=goal_shape,
                   constraints=constraints,
                   selection=selected)
    plan = patch_plan.rebuild(bm, mode, deadline, status=status,
        goal_shape=goal_shape, constraints=constraints, allow_tris=allow_tris,
        surrounding_layers=surrounding_layers,
        donor_source=donor_source,
        preparation=batch_data.Preparation.capture(shaped.positions, shaped.faces,
                                                   original=data.source.flags,
                                                   fine=shaped.fine),
        selection=selected, density_source=selected, capture_base=counted).plan
    return batch_rebuild.Planned(plan, shaped.count)
