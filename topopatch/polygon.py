"""Owned corner-defined polygon shaping, followed by ordinary Topopatch publication."""
from collections.abc import Callable
from dataclasses import dataclass, replace
from math import atan2
import numpy as np
from bmesh.types import BMesh
from mathutils import Vector
from mathutils.bvhtree import BVHTree
from .geometry_core import remaining_seconds
from .geometry import (CalculationLimit, CircleRetry, FloatVector, Rows, check_deadline,
                       fit_polygon)
from .interiors import Replacement
from .patch_result import BasePatch
from .surface import GoalShape, ProjectionStatus, SurfaceGuide, FULL_STRENGTH, FULL_REACH
from .symmetric_regions import project_correspondence
from .batch_data import MeshData, integer_list
from .batch_constraints import Constraints
from .batch_diffusion import Context as Diffusion
from .batch_repair import Context as RepairContext
from .batch_adapt import Planner, refuse_source_repair
from .batch_outward import PolygonTable
from .analysis_engine import failure_details, current_engine,NativeRegionContext,NativePolygonShape,using_native
from .batch_boundary import native_refusal
from . import batch_surface
from . import patch_plan
from . import batch_polygon
from . import batch_regions
from . import batch_region_input as region_input
from . import mesh_snapshot
from . import recovery_mesh
from . import batch_data

# Dense corner fitting grows cubically; a large selected ring is not a corner selection.
MAX_CORNERS = 256


def ordered_corners(data: MeshData,
                    vertices: list[int]) -> tuple[list[int], Vector, Vector, Vector]:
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
        _, normals = PolygonTable([data.corners(f) for f in faces],
                                  np.array(vertices, dtype=np.int32)).normals(data.source.positions)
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
    return ordered, center, u, v_axis


@dataclass
class Shape:
    _positions: dict[int, Vector] | None
    _faces: set[int] | None
    guide: SurfaceGuide | None
    count: int
    native: NativePolygonShape | None = None

    @property
    def positions(self) -> dict[int,Vector]:
        if self._positions is None:
            assert self.native is not None
            self._positions={v:Vector(p) for v,p in self.native.positions()}
        return self._positions

    @property
    def faces(self) -> set[int]:
        if self._faces is None:
            assert self.native is not None
            self._faces = set(integer_list(np.frombuffer(self.native.faces_view(), dtype=np.int32)))
        return self._faces

    @property
    def retained(self) -> NativePolygonShape | None:
        return self.native if self._positions is None else None


def native_shape(data:MeshData,native:NativeRegionContext,angles:float,equal:float,
                 status:ProjectionStatus,deadline:float | None,goal:GoalShape,
                 constraints:Constraints | None,selection:batch_regions.Selection | None
                 ) -> Shape:
    engine=current_engine()
    assert engine is not None
    def seconds() -> float | None:
        return remaining_seconds(deadline)
    def failure_status(error:Exception) -> None:
        details = failure_details(error)
        progress = details.projection_status
        if progress is not None:
            status.missed+=progress[0]
            status.outside+=progress[1]
            status.projection_started=details.projection_started
    try:
        maps=None if constraints is None else constraints.native_maps()
        outline=None if selection is None else selection.polygon
        owner=None if outline is None else outline.native
        if owner is None or not owner.compatible(native,maps):
            owner=native.prepare_polygon(maps,seconds())
            outline = batch_regions.PolygonOutline(tuple(owner.corners()),
                () if constraints is None else tuple(axis for axis, _ in constraints.maps),
                None, None, owner)
            if selection is not None:
                selection.polygon=outline
        assert outline is not None
        shaped=owner.shape(angles,equal,goal,seconds())
    except TimeoutError as error:
        failure_status(error)
        raise CalculationLimit('preparing and shaping the polygon') from error
    except ValueError as error:
        failure_status(error)
        outcome=failure_details(error).repair
        if outcome is not None:
            refuse_source_repair(data, outcome, 'polygon', deadline)
        if constraints is not None:
            constraints.refused(error)
        if isinstance(error,engine.SolveError):
            raise native_refusal(error) from error
        raise
    status.missed+=shaped.missed
    status.outside+=shaped.outside
    surface=shaped.surface()
    guide:SurfaceGuide | None=None
    if surface is not None:
        status.projection_started=shaped.started
        normal=Vector(shaped.normal)
        def acquire() -> tuple[BVHTree, batch_surface.Fallback, float]:
            source=data.source
            return batch_surface.capture(source.positions,source.face_offsets,source.corner_vertices,
                source.flags['.hide_vert'],source.flags['.hide_poly'],
                np.array(sorted(outline.faces),dtype=np.int32),
                [Vector(p) for p in shaped.boundary()],FULL_REACH,normal,False)
        guide=SurfaceGuide.from_owned(surface,normal,acquire)
    return Shape(None, None, guide, len(outline.corners), shaped)


def shape(data: MeshData, angles: float, equal_sides: float, status: ProjectionStatus,
          deadline: float | None = None, *, goal_shape: GoalShape = 'ORIGINAL',
          constraints: Constraints | None = None,
          selection: batch_regions.Selection | None = None) -> Shape:
    """Complete corner fitting, side routing, projection and exterior repair from owned rows."""
    check_deadline(deadline, 'preparing polygon corners')
    if selection is not None and selection.data is not data:
        raise ValueError('Polygon selection does not belong to this input phase')
    if constraints is not None and constraints.data is not data:
        raise ValueError('Polygon symmetry does not belong to this input phase')
    native=data.native_regions(deadline)
    if native is not None:
        return native_shape(data,native,angles,equal_sides,status,deadline,goal_shape,
                            constraints,selection)
    corners, center, u, v_axis = ordered_corners(data,
        integer_list(np.flatnonzero(
            data.source.flags['.select_vert'] & ~data.source.flags['.hide_vert']).astype(np.int32)))
    if any(data.hidden_geometry.item(v) for v in corners):
        raise CircleRetry('A selected polygon corner touches hidden geometry. Reveal it first.')
    normal = u.cross(v_axis).normalized()
    axes = () if constraints is None else tuple(axis for axis, _ in constraints.maps)
    indices = tuple(corners)
    outline = None if selection is None else selection.polygon
    if outline is None or outline.corners != indices or outline.axes != axes:
        def orbit(vertex: int) -> dict[int, int]:
            assert constraints is not None
            return dict((mask, other) for other, mask in constraints.orbit(vertex))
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
                                      list(targets.values()), FULL_REACH, normal=normal,
                                      deadline=deadline, native_mesh=data.native_input())
             if goal_shape == 'ORIGINAL' else None)
    if guide is not None:
        maps = constraints.invariants(ring, set()) if constraints is not None else ()
        targets = guide.project(targets, FULL_STRENGTH, status,
                                check=lambda: check_deadline(deadline, 'projecting polygon sides'),
                                deadline=deadline)
        targets = project_correspondence(targets, maps, lambda v: (*planner.point(v), v))
    if angles == 0 and equal_sides == 0:
        targets.update((p, planner.point(p).copy()) for p in corners)
    replaced = set(outline.faces)
    if constraints is not None:
        images = region_input.images(data, ((tuple(ring), outline.faces),), constraints.maps,
                                     deadline, replacement=True)
        replaced.update(f for image in images for f in image.faces)
        constraints.project(targets, strict=True)
    fixed = {v for f in replaced for v in integer_list(data.corners(f))}-targets.keys()
    scale = max((co-center).length for co in targets.values())
    repair = planner.plan(targets, set(targets), replaced, scale, 3., deadline, protected=fixed,
                          validation='EXTERIOR', label='polygon')
    return Shape(repair.positions, set(outline.faces), guide, len(corners))


def rebuild_polygon(
        bm: BMesh, angles: float, equal_sides: float, status: ProjectionStatus,
        deadline: float | None = None, *, goal_shape: GoalShape = 'ORIGINAL',
        surrounding_layers: int = 0, allow_tris: bool = False,
        constraints: Constraints | None = None, mode: patch_plan.PatchInterior,
        relax_interior: bool = False, capture_base: Callable[[BasePatch], None] | None = None,
        data: MeshData | None = None, selection: batch_regions.Selection | None = None,
        donor_source: recovery_mesh.MeshState | None = None) -> tuple[Replacement, int]:
    """Capture input when needed and bind only ordinary Topopatch's publication boundary."""
    if selection is not None:
        data = selection.data
    if data is None:
        data = MeshData(mesh_snapshot.capture_prepared(bm, 0))
    selected = selection or batch_regions.Selection(data)
    shaped = shape(data, angles, equal_sides, status, deadline, goal_shape=goal_shape,
                   constraints=constraints,
                   selection=selected)
    counted: Callable[[BasePatch], None] | None = None
    if capture_base is not None:
        def with_count(base: BasePatch) -> None:
            capture_base(replace(base, count=shaped.count))
        counted = with_count
    retained=shaped.retained
    preparation=(batch_data.Preparation.retained(retained, data.source.flags)
        if retained is not None and using_native() else
        batch_data.Preparation.capture(shaped.positions,shaped.faces,original=data.source.flags))
    plan, _ = patch_plan.rebuild(bm, mode, deadline, status=status,
        goal_shape=goal_shape, constraints=constraints, allow_tris=allow_tris,
        surrounding_layers=surrounding_layers, source_guide=shaped.guide,
        relax_interior=relax_interior, donor_source=donor_source,
        preparation=preparation,
        selection=selected, capture_base=counted)
    return plan, shaped.count
