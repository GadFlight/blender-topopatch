# SPDX-License-Identifier: CC0-1.0
"""Surface projector construction from owned positions, visibility and polygon topology."""
from collections.abc import Callable
from dataclasses import dataclass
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


@dataclass(frozen=True, slots=True)
class OpenEdges:
    """Where a triangulated surface ends (native `surface_projector::NearSurface`)."""
    positions: Floats
    triangles: Integers
    ends: dict[int, list[int]]
    """The open edges at each vertex that has some, by their other end."""

    @classmethod
    def of(cls, positions: Floats, triangles: Integers) -> 'OpenEdges':
        edges = np.sort(np.concatenate([triangles[:, pair] for pair in ([0, 1], [1, 2], [2, 0])]), axis=1)
        unique, counts = np.unique(edges, axis=0, return_counts=True)
        ends: dict[int, list[int]] = {}
        single: Integers = unique[np.equal(counts, 1)]
        for row in range(len(single)):
            a, b = single.item(row, 0), single.item(row, 1)
            ends.setdefault(a, []).append(b)
            ends.setdefault(b, []).append(a)
        return cls(positions, triangles, ends)

    def point(self, v: int) -> Vector:
        return Vector((self.positions.item(v, 0), self.positions.item(v, 1), self.positions.item(v, 2)))

    def ends_at(self, location: Vector, triangle: int, rounding: float) -> bool:
        """Whether the point `location` of `triangle` lies within `rounding` of an open edge."""
        for corner in range(3):
            a = self.triangles.item(triangle, corner)
            for b in self.ends.get(a, ()):
                start, along = self.point(a), self.point(b)-self.point(a)
                t = min(1., max(0., (location-start).dot(along)/max(along.length_squared, 1e-300)))
                if (start+along*t-location).length <= rounding:
                    return True
        return False


@dataclass(frozen=True, slots=True)
class Capture:
    local: BVHTree
    """The region's visible surface."""
    fallback: Fallback
    distance: float
    """The projection reach."""
    ends: Callable[[], OpenEdges]
    """Where the fallback surface ends, built on first use."""


def capture(positions: Floats, offsets: Integers, corners: Integers,
            hidden_vertices: Flags, hidden_faces: Flags, region: Integers,
            boundary: list[Vector], factor: float, normal: Vector, local_only: bool
            ) -> Capture:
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
    local_triangles = batch_geometry.triangles(local_positions, local_offsets, local_corners)
    local_visible: Integers = local_triangles.triangles[~hidden[region][local_triangles.owners]]
    local = tree(local_positions, local_visible, compact=False)
    if local_only:
        return Capture(local, local, distance, cache(lambda: OpenEdges.of(local_positions, local_visible)))

    @cache
    def visible() -> Integers:
        whole_triangles = batch_geometry.triangles(positions, offsets, corners)
        return whole_triangles.triangles[~hidden[whole_triangles.owners]]

    @cache
    def whole() -> BVHTree:
        return tree(positions, visible(), compact=False)
    return Capture(local, whole, distance, cache(lambda: OpenEdges.of(positions, visible())))
