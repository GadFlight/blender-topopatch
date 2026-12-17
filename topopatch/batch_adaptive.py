# SPDX-License-Identifier: CC0-1.0
"""Owned adaptive candidate assembly, relaxation and publication-normal validation."""
from mathutils import Vector
from mathutils.geometry import normal as polygon_normal
import numpy as np
from .batch_arrays import Floats, FloatVector, Integers
from . import batch_area
from . import batch_diffusion as diffusion
from . import batch_trials as trials
from . import geometry
from . import adaptive_topology as topology


def neighbors(patch: topology.Patch, deadline: float | None = None
              ) -> tuple[list[list[int]], set[int]]:
    """Reproduce creation-order adjacency without constructing the proposed mesh.

    BM_face_create_verts creates the closing edge first and appends new edges to each
    vertex's disk cycle. Order matters to float32 diffusion sums. This internal Blender
    behavior is version-sensitive and checked against native construction in tests.
    """
    rows: list[list[int]] = [[] for _ in patch.points]
    edges: dict[tuple[int, int], int] = {}
    for index, face in enumerate(patch.faces):
        if index % 256 == 0:
            geometry.check_deadline(deadline, 'assembling adaptive candidate adjacency')
        for a, b in zip(face[-1:]+face[:-1], face):
            key = (a, b) if a <= b else (b, a)
            count = edges.get(key, 0)
            if count == 0:
                rows[a].append(b)
                rows[b].append(a)
            edges[key] = count+1
    return rows, {v for edge, count in edges.items() if count < 2 for v in edge}


def relaxed(patch: topology.Patch, deadline: float | None) -> list[Vector]:
    geometry.check_deadline(deadline, 'distributing interior points')
    points = [Vector(p) for p in patch.points]
    rows, rim = neighbors(patch, deadline)
    movable = [i for i in range(patch.boundary, len(points)) if i not in rim]
    if not movable:
        return points
    tolerance = max(max((p-points[0]).length for p in points)*1e-7, 1e-12)
    fixed = {i: points[i] for i in range(patch.boundary)}
    source = diffusion.Context()
    source.extend([(p.x, p.y, p.z) for p in points], [(i, rows[i]) for i in movable])
    for i, position in source.solve_positions(movable, fixed, tolerance, deadline).items():
        points[i] = position
    return points


def area_input(patch: topology.Patch) -> batch_area.Area:
    offsets = np.zeros(len(patch.faces)+1, dtype=np.int32)
    offsets[1:] = np.cumsum([len(face) for face in patch.faces], dtype=np.int32)
    corners = np.array([i for face in patch.faces for i in face], dtype=np.int32)
    points: Floats = np.array(patch.points, dtype=np.float32).reshape(-1, 3)
    return batch_area.Area(points, offsets, corners)


def triangles_valid(points: list[Vector], normal: Vector) -> bool:
    """Match publication, including either diagonal for a warped quad's own normal."""
    triangles = trials.triangles(points)
    crosses = [(b-a).cross(c-a) for a, b, c in triangles]
    if any(cross.dot(normal) <= 0 for cross in crosses):
        return False
    face_normal = polygon_normal(points)
    if all(cross.dot(face_normal) > 0 for cross in crosses):
        return True
    if len(points) != 4:
        return False
    a, b, c, d = points
    return (((b-a).cross(c-a).dot(face_normal) > 0 and (c-a).cross(d-a).dot(face_normal) > 0)
            or ((c-b).cross(d-b).dot(face_normal) > 0
                and (d-b).cross(a-b).dot(face_normal) > 0))


def quad_triangles_valid(points: Floats, corners: Integers, normal: Vector) -> bool:
    """Bulk equivalent of triangles_valid for the ordinary all-quad search path.

    Preserve float32 cross/dot order, native quad diagonal selection and normal
    normalization cutoff; these are publication compatibility, not quality heuristics.
    """
    def dot(first: Floats, second: Floats | FloatVector) -> FloatVector:
        products: Floats = first*second
        return np.asarray((products[:, 0]+products[:, 1])+products[:, 2], dtype=np.float32)

    quads = corners.reshape(-1, 4)
    a, b, c, d = (points[quads[:, i]] for i in range(4))
    ac_first: Floats = np.asarray(np.cross(b-a, c-a), dtype=np.float32)
    ac_second: Floats = np.asarray(np.cross(c-a, d-a), dtype=np.float32)
    bd_first: Floats = np.asarray(np.cross(b-a, d-a), dtype=np.float32)
    bd_second: Floats = np.asarray(np.cross(c-b, d-b), dtype=np.float32)
    flip = dot(ac_first, -ac_second) > 0
    goal: FloatVector = np.array(tuple(normal), dtype=np.float32)
    if not np.all(np.where(flip,
            (dot(bd_first, goal) > 0) & (dot(bd_second, goal) > 0),
            (dot(ac_first, goal) > 0) & (dot(ac_second, goal) > 0))):
        return False
    normals: Floats = np.asarray(np.cross(a-c, b-d), dtype=np.float32)
    squared = dot(normals, normals)
    inverse = np.zeros_like(squared)
    nonzero = squared > np.float32(1e-35)
    inverse[nonzero] = np.float32(1.)/np.sqrt(squared[nonzero])
    normals *= inverse[:, None]
    return bool(np.all(((dot(ac_first, normals) > 0) & (dot(ac_second, normals) > 0))
                       | ((dot(bd_first, normals) > 0) & (dot(bd_second, normals) > 0))))
