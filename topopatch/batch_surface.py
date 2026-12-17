# SPDX-License-Identifier: CC0-1.0
"""Surface projector construction from owned positions, visibility and polygon topology."""
from collections.abc import Callable
from functools import cache
import numpy as np
from mathutils import Vector
from mathutils.bvhtree import BVHTree
from .batch_arrays import Flags, Floats, Integers, integer_list
from . import batch_geometry

# The whole visible surface, or a function building it on first use.
type Fallback = BVHTree | Callable[[], BVHTree]


def tree(positions: Floats, corners: Integers, *, compact: bool = True) -> BVHTree:
    if compact:
        vertices, inverse = np.unique(corners, return_inverse=True)
        positions = positions[vertices]
        corners = inverse.reshape(-1, 3).astype(np.int32)
    points: list[list[float]] = positions.tolist()
    polygons: list[list[int]] = corners.tolist()
    return BVHTree.FromPolygons(points, polygons, all_triangles=True)


def resolve(fallback: Fallback) -> BVHTree:
    return fallback if isinstance(fallback, BVHTree) else fallback()


def capture(positions: Floats, offsets: Integers, corners: Integers,
            hidden_vertices: Flags, hidden_faces: Flags, region: Integers,
            boundary: list[Vector], factor: float, normal: Vector, local_only: bool
            ) -> tuple[BVHTree, Fallback, float]:
    """Build the region's visible surface; the whole-surface fallback is deferred until a miss.

    The deferred builder reads `positions` and the other arrays when first called, so callers
    must not mutate them afterwards. Captured snapshot buffers are immutable.
    """
    region = np.unique(region)
    face_ids = np.repeat(np.arange(len(offsets)-1, dtype=np.int32), np.diff(offsets))
    hidden = hidden_faces.copy()
    hidden[face_ids[hidden_vertices[corners]]] = True
    selected = np.zeros(len(offsets)-1, dtype=np.bool_)
    selected[region] = True
    source_vertices = np.unique(corners[selected[face_ids]])
    center = sum(boundary, Vector())/len(boundary)
    # Retain mathutils' float32 dot arithmetic used by the original projection reach.
    depth = max(abs((Vector((positions.item(i, 0), positions.item(i, 1),
                            positions.item(i, 2)))-center).dot(normal))
                for i in integer_list(source_vertices))
    distance = (depth+(boundary[0]-center).length*.05)*factor
    local_offsets = np.zeros(len(region)+1, dtype=np.int32)
    local_offsets[1:] = np.cumsum(np.diff(offsets)[region], dtype=np.int32)
    local_corners = np.searchsorted(
        source_vertices, corners[selected[face_ids]]).astype(np.int32)
    local_positions = positions[source_vertices]
    triangle_rows, owners = batch_geometry.triangles(
        local_positions, local_offsets, local_corners)
    local = tree(local_positions, triangle_rows[~hidden[region][owners]], compact=False)
    if local_only:
        return local, local, distance

    @cache
    def whole() -> BVHTree:
        rows, whole_owners = batch_geometry.triangles(positions, offsets, corners)
        return tree(positions, rows[~hidden[whole_owners]], compact=False)
    return local, whole, distance
