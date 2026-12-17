# SPDX-License-Identifier: CC0-1.0
"""Projection and mandatory exterior repair of an uninstalled circular replacement."""
import numpy as np
from .geometry_core import triangles_forward
from mathutils import Vector
from mathutils.geometry import normal as polygon_normal
from .adaptive_topology import Patch
from .surface import DomeGuide, SurfaceGuide, ProjectionStatus
from .batch_data import MeshData
from .batch_arrays import Integers
from . import batch_area as area
from . import batch_adapt as adapt
from . import batch_circle_repair as circle_repair
from . import batch_trials as trials
from . import batch_reflection as reflection
from . import symmetric_regions as symmetry
from . import symmetry as constraints
from . import geometry


def project(layout: Patch, guide: SurfaceGuide | DomeGuide | None, strength: float,
            status: ProjectionStatus, masks: tuple[int, ...], deadline: float | None,
            exact: tuple[Vector, float] | None = None) -> Patch:
    points = [Vector(p) for p in layout.points]
    normal = (points[1]-points[0]).cross(points[2]-points[1]).normalized()
    maps = tuple((mask, reflection.disk_mapping(
        points, layout.faces, layout.boundary, mask, constraints.MIRROR_DISTANCE,
        lambda: geometry.check_deadline(deadline),
        constraints.SymmetryMismatch)) for mask in masks) if guide is not None else ()
    targets = dict(enumerate(points))
    order = {i: (*p, i) for i, p in enumerate(layout.points)}
    def projected(proposal: dict[int, Vector]) -> dict[int, Vector]:
        assert guide is not None
        current = ProjectionStatus()
        result = guide.project(
            proposal, strength, current,
            check=lambda: geometry.check_deadline(deadline, 'projecting the circle'),
            deadline=deadline)
        result = symmetry.project_correspondence(result, maps, order.__getitem__)
        order.update((i, (p.x, p.y, p.z, order[i][3])) for i, p in result.items())
        status.outside, status.missed = current.outside, current.missed
        status.projection_started |= current.projection_started
        return result
    offsets = np.zeros(len(layout.faces)+1, dtype=np.int32)
    offsets[1:] = np.cumsum([len(f) for f in layout.faces], dtype=np.int32)
    measured = area.Area(np.array(layout.points, dtype=np.float32), offsets,
                         np.array([v for f in layout.faces for v in f], dtype=np.int32))
    if exact is not None and isinstance(guide, SurfaceGuide):
        shaped = area.fit(measured,targets,exact[0],normal,exact[1],deadline,projected)
    else:
        shaped = projected(targets) if guide is not None else targets
        if exact is not None:
            shaped = area.fit(measured, shaped, exact[0], normal, exact[1], deadline, None)
    return Patch(layout.boundary,
                 tuple( (shaped[i].x, shaped[i].y, shaped[i].z) for i in range(len(points))),
                 layout.faces)


def repair(planner: adapt.Planner, ring: tuple[int, ...], faces: tuple[int, ...], flat: Patch,
           shaped: Patch, vertices: tuple[int, ...], originals: Integers,
           deadline: float | None) -> adapt.Result:
    targets = {v: Vector(point) for v, point in zip(vertices, shaped.points, strict=True)}
    reference = {v: Vector(point) for v, point in zip(vertices, flat.points, strict=True)}
    normal = (Vector(flat.points[1])-Vector(flat.points[0])).cross(
        Vector(flat.points[2])-Vector(flat.points[1])).normalized()
    return circle_repair.plan(planner,ring,faces,targets,normal,deadline,
                              reference=reference,originals=originals)


def positioned(data: MeshData, positions: dict[int, Vector]) -> MeshData:
    return data.updated({row:(point.x,point.y,point.z) for row,point in positions.items()})


def diagonals(layout: Patch, normal: Vector) -> Patch:
    points = [Vector(p) for p in layout.points]
    def folded(face: tuple[int, ...]) -> bool:
        polygon = [points[v] for v in face]
        facing = polygon_normal(polygon)
        return not triangles_forward(polygon, facing)
    faces: list[tuple[int, ...]] = []
    for face in layout.faces:
        if folded(face):
            if len(face) != 4 or folded(face[1:]+face[:1]):
                raise geometry.CircleRetry('The attempted layout contains overlapping or zero-area '
                                           + 'faces. Topopatch discarded the attempted result.')
            face = face[1:]+face[:1]
        polygon = [points[v] for v in face]
        facing = polygon_normal(polygon)
        if facing.dot(normal) <= 0 or not trials.valid(polygon, facing, None):
            raise geometry.CircleRetry('The attempted layout contains overlapping or zero-area '
                                       + 'faces. Topopatch discarded the attempted result.')
        faces.append(face)
    return Patch(layout.boundary, layout.points, tuple(faces))
