# SPDX-License-Identifier: CC0-1.0
"""BTR polygon tessellation in float32, without Blender mesh access."""
import numpy as np
from mathutils import Vector
from .batch_arrays import Floats, Integers, integer_list
from .batch_tessellation import polygon


def quad_split(vertices: Integers, positions: Floats, *, sampling: bool) -> tuple[Integers, Integers]:
    # Gather each corner into contiguous rows for the vector operations.
    points: np.typing.NDArray[np.float32] = positions.take(vertices.T, axis=0)
    if sampling:
        # Match polyfill_checked on the dominant plane, including warped donors.
        precise = points.astype(np.float64)
        a, b, c, d = (precise[i, :, :] for i in range(4))
        normal = np.cross(b-a, c-a) + np.cross(c-a, d-a)
        axes = np.asarray(np.argmax(np.abs(normal), axis=1), dtype=np.intp)
        rows = np.arange(len(vertices))
        sign = np.where(normal[rows, axes] < 0., -1., 1.)
        alternate = ((sign*np.cross(b-a, d-a)[rows, axes] > 0.) &
                     (sign*np.cross(c-b, d-b)[rows, axes] > 0.))
    else:
        origin = points[0, :, :]
        ab = points[1, :, :] - origin
        ac = points[2, :, :] - origin
        ad = points[3, :, :] - origin
        products = np.cross(ab, ac) * np.cross(ac, ad)
        alternate = products[:, 0] + products[:, 1] + products[:, 2] < 0.0
    left = vertices[:, :3].copy()
    right = vertices[:, (0, 2, 3)]
    left[alternate, 2] = vertices[alternate, 3]
    right[alternate, 0] = vertices[alternate, 1]
    return left, right


def triangles(positions: Floats, offsets: Integers, corners: Integers, *,
              sampling: bool = False) -> tuple[Integers, Integers]:
    """Return source vertex triangles and owning face IDs without Blender mesh access.

    Fully collapsed/collinear polygons still emit n-2 distinct-index triangles;
    their zero-area ear order is unspecified and need not match Blender's KDTree.
    """
    if (positions.ndim != 2 or positions.shape[1] != 3 or offsets.ndim != 1
            or corners.ndim != 1 or not len(offsets) or offsets.item(0) != 0
            or offsets.item(-1) != len(corners) or np.any(np.diff(offsets) < 3)
            or np.any(corners < 0) or np.any(corners >= len(positions))
            or not np.all(np.isfinite(positions))):
        raise ValueError('Invalid tessellation rows')
    positions = np.ascontiguousarray(positions, dtype=np.float32)
    offsets = np.ascontiguousarray(offsets, dtype=np.int32)
    corners = np.ascontiguousarray(corners, dtype=np.int32)
    sizes = np.diff(offsets)
    output_offsets = np.zeros(len(offsets), dtype=np.int32)
    output_offsets[1:] = np.cumsum(sizes-2, dtype=np.int32)
    result = np.empty((output_offsets.item(-1), 3), dtype=np.int32)
    owners = np.repeat(np.arange(len(sizes), dtype=np.int32), sizes-2)
    triangular = np.flatnonzero(np.equal(sizes, 3)).astype(np.int32)
    result[output_offsets[triangular]] = corners[offsets[triangular, None]+np.arange(3)]
    quads = np.flatnonzero(np.equal(sizes, 4)).astype(np.int32)
    vertices = corners[offsets[quads, None]+np.arange(4)]
    first, second = quad_split(vertices, positions, sampling=sampling)
    result[output_offsets[quads]], result[output_offsets[quads]+1] = first, second
    for face in integer_list(np.flatnonzero(np.greater(sizes, 4)).astype(np.int32)):
        vertices = corners[offsets.item(face):offsets.item(face+1)]
        rows = np.array(polygon(positions[vertices]), dtype=np.int32)
        result[output_offsets.item(face):output_offsets.item(face+1)] = vertices[rows]
    return result, owners


def ngon_triangles(polygons: list[list[Vector]]) -> list[list[tuple[Vector, Vector, Vector]]]:
    """Preserve original Vector identities while tessellating packed coordinate rows.

    Quad splits follow the mesh publication rule. Larger polygons use an independent
    triangulation that preserves corner identity without requiring a particular ear order.
    """
    if not polygons:
        return []
    points = [point for face in polygons for point in face]
    positions: Floats = np.array([tuple(p) for p in points], dtype=np.float32)
    offsets = np.zeros(len(polygons)+1, dtype=np.int32)
    offsets[1:] = np.cumsum([len(face) for face in polygons], dtype=np.int32)
    rows, owners = triangles(positions, offsets, np.arange(len(points), dtype=np.int32))
    result: list[list[tuple[Vector, Vector, Vector]]] = [[] for _ in polygons]
    for i in range(len(rows)):
        a, b, c = rows.item(i, 0), rows.item(i, 1), rows.item(i, 2)
        result[owners.item(i)].append((points[a], points[b], points[c]))
    return result
