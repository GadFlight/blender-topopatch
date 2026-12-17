# SPDX-License-Identifier: CC0-1.0
"""Nearest-point queries that break exact distance ties the same way as the Rust helper.

On a creased or curved surface several separate points can be equally near a query, and
each spatial tree picks a different one: Blender's BVH tree and the Rust helper's
`TriangleDistance` disagree. Every query whose result position, normal or face is used
therefore goes through `nearest_point`, as every native query goes through
`TriangleDistance::nearest`. Distance-only queries need no rule: tied points share it.
"""
from collections.abc import Sequence
from math import sqrt
import numpy as np
from .batch_geometry import triangles
from .batch_arrays import Floats, integer_list
from mathutils import Vector
from mathutils.kdtree import KDTree
from mathutils.bvhtree import BVHTree

# Relative distance within which nearest surface points tie (native NEAR_TIE).
NEAR_TIE = 1e-6
# Tied points must be separate minima: no nearer point within this fraction of the
# distance (native NEAR_SEPARATION).
NEAR_SEPARATION = 1e-2
# Coordinates of tied points within this fraction of the distance compare equal
# (native NEAR_NOISE).
NEAR_NOISE = 1e-4

type Hit = tuple[Vector | None, Vector | None, int | None, float | None]
type Found = tuple[Vector, Vector, int, float]


def nearest_tied(tree: BVHTree, point: Vector, *, smoothing: bool=False
                 ) -> tuple[Hit, list[Found]]:
    """`nearest_point`, with every tree element whose closest point lies within NEAR_TIE of
    the nearest distance (native `TriangleDistance::nearest_tied`)."""
    found: Hit = tree.find_nearest(point)
    location,normal,index,distance = found
    if location is None or normal is None or index is None or distance is None:
        return found,[]
    # A query on the surface has distance 0, where the range search finds nothing.
    tolerance=distance*NEAR_TIE
    if smoothing:
        # At a crease the error of a coordinate can exceed the relative
        # tolerance for a short step. Match TriangleDistance.project_step.
        tolerance=max(tolerance,min(max(map(abs,point))*2.**-23,distance*1e-3))
    near: list[Found] = tree.find_nearest_range(point,distance+tolerance) or [
        (location,normal,index,distance)]
    if len(near)==1 and near[0][2]==index:
        return found,near
    radius = distance*NEAR_SEPARATION
    # Mirror-image minima differ by rounding in the coordinates that should be equal.
    noise = distance*NEAR_NOISE
    def larger(a: Vector, b: Vector) -> bool:
        for x,y in zip(a,b):
            if abs(x-y)>noise:
                return x>y
        return False
    for spot,facing,face,gap in near:
        if larger(spot,location) and not any(
                other<gap and (place-spot).length<=radius for place,_,_,other in near):
            location,normal,index = spot,facing,face
    return (location,normal,index,distance),near


def nearest_point(tree: BVHTree, point: Vector) -> Hit:
    """`tree.find_nearest`, or of the separate points as near the largest x, then y, then z.

    Candidates are the closest points within NEAR_TIE of the nearest distance that are the
    nearest within NEAR_SEPARATION of the distance around them; points beside one minimum
    are not ties. Coordinates within NEAR_NOISE of the distance compare equal.
    """
    return nearest_tied(tree,point)[0]


def polygon_tree(points: Sequence[Sequence[float]], faces: Sequence[Sequence[int]]
                 ) -> tuple[BVHTree, Sequence[int]]:
    """Match Rust's sampling surface and map BVH hits back to source faces.

    Warped faces can move the sampled surface when split differently.
    Keep donor sampling separate from Blender publication diagonals.
    """
    if all(len(face) == 3 for face in faces):
        return BVHTree.FromPolygons(points, faces, all_triangles=True), range(len(faces))
    positions: Floats = np.asarray(points, dtype=np.float32)
    offsets = np.zeros(len(faces)+1, dtype=np.int32)
    offsets[1:] = np.cumsum([len(face) for face in faces], dtype=np.int32)
    corners = np.fromiter((v for face in faces for v in face), dtype=np.int32)
    rows, owners = triangles(positions, offsets, corners, sampling=True)
    matrix: np.ndarray[tuple[int, int], np.dtype[np.int32]] = rows.reshape(-1, 3)
    pieces: list[list[int]] = matrix.tolist()
    return BVHTree.FromPolygons(points, pieces, all_triangles=True), integer_list(owners)


class SampleIndex:
    """Use the installed spatial index for pruning and compare ties at double precision."""

    def __init__(self, samples: list[Vector]) -> None:
        if not samples:
            raise ValueError('Nearest-face provenance requires donor faces')
        self.samples: list[Vector] = samples
        self.tree: KDTree = KDTree(len(samples))
        for index, sample in enumerate(samples):
            self.tree.insert(sample, index)
        self.tree.balance()

    def closest(self, point: Vector) -> tuple[int, float]:
        _, first, distance = self.tree.find(point)
        # Blender returns float32 distances. Include nearby candidates before choosing the
        # lowest row at equal distance, even for coincident points and closed path seams.
        if first is None or distance is None or distance > 1e18:
            candidates = list(range(len(self.samples)))
        else:
            radius = max(1e-18, distance * 1.000001)
            candidates = [row for _, row, _ in self.tree.find_range(point, radius)] or [first]

        def key(row: int) -> tuple[float, int]:
            sample = self.samples[row]
            x, y, z = sample.x-point.x, sample.y-point.y, sample.z-point.z
            return x*x + y*y + z*z, row

        squared, row = min(map(key, candidates))
        return row, sqrt(squared)
