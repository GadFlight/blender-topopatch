# SPDX-License-Identifier: CC0-1.0
"""BTR polygon tessellation in float32, without Blender mesh access."""
from dataclasses import dataclass
import numpy as np
from .batch_arrays import Floats, Integers, integer_list
from .batch_tessellation import polygon


@dataclass(frozen=True, slots=True)
class Tessellation:
    """Triangle vertex rows and, for each triangle, the face it came from."""
    triangles: Integers
    owners: Integers


def quad_split(vertices: Integers, positions: Floats) -> tuple[Integers, Integers]:
    # Gather each corner into contiguous rows for the vector operations.
    points: np.typing.NDArray[np.float32] = positions.take(vertices.T, axis=0)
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


def triangles(positions: Floats, offsets: Integers, corners: Integers) -> Tessellation:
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
    first, second = quad_split(vertices, positions)
    result[output_offsets[quads]], result[output_offsets[quads]+1] = first, second
    for face in integer_list(np.flatnonzero(np.greater(sizes, 4)).astype(np.int32)):
        vertices = corners[offsets.item(face):offsets.item(face+1)]
        rows = np.array(polygon(positions[vertices]), dtype=np.int32)
        result[output_offsets.item(face):output_offsets.item(face+1)] = vertices[rows]
    return Tessellation(result, owners)
