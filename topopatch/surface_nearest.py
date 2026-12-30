# SPDX-License-Identifier: CC0-1.0
"""Nearest-point queries that break exact distance ties the same way as the Rust helper.

On a creased or curved surface several separate points can be equally near a query, and
each spatial tree picks a different one: Blender's BVH tree and the Rust helper's
`TriangleDistance` disagree. Every query whose result position, normal or face is used
therefore goes through `nearest_point`, as every native query goes through
`TriangleDistance::nearest`. Distance-only queries need no rule: tied points share it.
Triangles sharing the nearest point (an edge or corner) are not told apart, so the normal
a query returns beside a crease is arbitrary: `nearest_normal` averages the feature's
triangles, and `aligned_gap` considers every one.
"""
from collections.abc import Sequence
from dataclasses import dataclass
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
# Closest points within this fraction of the query's largest coordinate, plus NEAR_NOISE of
# the distance, lie on one feature (native FEATURE_FLOOR). The absolute part keeps a query
# on the surface itself, at distance 0, from missing the triangles beside it.
FEATURE_FLOOR = 2.**-20


@dataclass(frozen=True, slots=True)
class Hit:
    """A nearest-point query's surface point, face normal, face index and distance; all
    `None` when the tree holds nothing."""
    location: Vector | None
    normal: Vector | None
    index: int | None
    distance: float | None


@dataclass(frozen=True, slots=True)
class Found:
    """One tree element a range query found: its closest point, normal, index and distance."""
    location: Vector
    normal: Vector
    index: int
    distance: float


@dataclass(frozen=True, slots=True)
class Tied:
    """The nearest point, and every element whose closest point ties with it (native
    `surface_projector::Tied`)."""
    nearest: Hit
    tied: list[Found]


@dataclass(frozen=True, slots=True)
class FeatureNormal:
    """The unit normal of the surface feature nearest a query, and its distance."""
    normal: Vector
    distance: float


@dataclass(frozen=True, slots=True)
class AlignedGap:
    """The best alignment of a normal with a nearest element, and the distance to them
    (native `surface_projector::AlignedGap`)."""
    alignment: float
    gap: float


def _range(tree: BVHTree, point: Vector, distance: float) -> list[Found]:
    return [Found(*item) for item in tree.find_nearest_range(point,distance)]


def nearest_tied(tree: BVHTree, point: Vector, *, smoothing: bool=False) -> Tied:
    """`nearest_point`, with every tree element whose closest point lies within NEAR_TIE of
    the nearest distance (native `TriangleDistance::nearest_tied`)."""
    found = Hit(*tree.find_nearest(point))
    location,normal,index,distance = found.location,found.normal,found.index,found.distance
    if location is None or normal is None or index is None or distance is None:
        return Tied(found,[])
    # A query on the surface has distance 0, where the range search finds nothing.
    tolerance=distance*NEAR_TIE
    if smoothing:
        # At a crease the error of a coordinate can exceed the relative
        # tolerance for a short step. Match TriangleDistance.project_step.
        tolerance=max(tolerance,min(max(map(abs,point))*2.**-23,distance*1e-3))
    near = _range(tree,point,distance+tolerance) or [Found(location,normal,index,distance)]
    if len(near)==1 and near[0].index==index:
        return Tied(found,near)
    radius = distance*NEAR_SEPARATION
    # Mirror-image minima differ by rounding in the coordinates that should be equal.
    noise = distance*NEAR_NOISE
    def larger(a: Vector, b: Vector) -> bool:
        for x,y in zip(a,b):
            if abs(x-y)>noise:
                return x>y
        return False
    for item in near:
        if larger(item.location,location) and not any(
                other.distance<item.distance and (other.location-item.location).length<=radius
                for other in near):
            location,normal,index = item.location,item.normal,item.index
    return Tied(Hit(location,normal,index,distance),near)


def nearest_point(tree: BVHTree, point: Vector) -> Hit:
    """`tree.find_nearest`, or of the separate points as near the largest x, then y, then z.

    Candidates are the closest points within NEAR_TIE of the nearest distance that are the
    nearest within NEAR_SEPARATION of the distance around them; points beside one minimum
    are not ties. Coordinates within NEAR_NOISE of the distance compare equal.
    """
    return nearest_tied(tree,point).nearest


def nearest_normal(tree: BVHTree, point: Vector) -> FeatureNormal | None:
    """The unit normal of the surface feature nearest `point`, and its distance (native
    `TriangleDistance::nearest_normal`): of its triangle when the nearest point lies inside
    one, and otherwise the mean of the triangles sharing the edge or corner it lies on. Which
    of those a query returns is arbitrary, but the feature itself is not."""
    hit = nearest_point(tree,point)
    location,normal,distance = hit.location,hit.normal,hit.distance
    if location is None or normal is None or distance is None:
        return None
    floor = max(map(abs,point))*FEATURE_FLOOR
    radius = floor+distance*NEAR_NOISE
    near = _range(tree,point,distance*(1.+NEAR_TIE+NEAR_NOISE)+floor)
    mean = sum((item.normal.normalized() for item in near
                if (item.location-location).length<=radius),Vector()).normalized()
    # Opposite flanks of a knife edge cancel; the nearest triangle still faces somewhere.
    return FeatureNormal(normal.normalized() if mean.length==0. else mean,distance)


def aligned_gap(tree: BVHTree, point: Vector, normal: Vector) -> AlignedGap | None:
    """The best alignment of the unit `normal` with a nearest element, and the distance to
    them (native `TriangleDistance::aligned_gap`). A point beside a crease is nearest to an
    edge or corner several triangles share; which of them a query returns is arbitrary, and a
    face there may follow either flank."""
    tied=nearest_tied(tree,point)
    found=tied.nearest
    if found.normal is None or found.distance is None:
        return None
    return AlignedGap(max(normal.dot(facing) for facing in (found.normal,*(n.normal for n in tied.tied))),
                      found.distance)


@dataclass(frozen=True, slots=True)
class PolygonTree:
    """A triangle tree over polygons, and the polygon owning each of its triangles."""
    tree: BVHTree
    owners: Sequence[int]


def polygon_tree(points: Sequence[Sequence[float]], faces: Sequence[Sequence[int]]) -> PolygonTree:
    """Index faces on their published diagonals and map BVH hits back to source faces."""
    if all(len(face) == 3 for face in faces):
        return PolygonTree(BVHTree.FromPolygons(points, faces, all_triangles=True), range(len(faces)))
    positions: Floats = np.asarray(points, dtype=np.float32)
    offsets = np.zeros(len(faces)+1, dtype=np.int32)
    offsets[1:] = np.cumsum([len(face) for face in faces], dtype=np.int32)
    corners = np.fromiter((v for face in faces for v in face), dtype=np.int32)
    tessellated = triangles(positions, offsets, corners)
    matrix: np.ndarray[tuple[int, int], np.dtype[np.int32]] = tessellated.triangles.reshape(-1, 3)
    pieces: list[list[int]] = matrix.tolist()
    return PolygonTree(BVHTree.FromPolygons(points, pieces, all_triangles=True),
                       integer_list(tessellated.owners))


@dataclass(frozen=True, slots=True, order=True)
class SampleKey:
    """A sample's squared distance from a query, ordered by distance and then by row."""
    squared: float
    row: int


@dataclass(frozen=True, slots=True)
class ClosestSample:
    """The nearest sample row and its distance from the query."""
    row: int
    distance: float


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

    def closest(self, point: Vector) -> ClosestSample:
        _, first, distance = self.tree.find(point)
        # Blender returns float32 distances. Include nearby candidates before choosing the
        # lowest row at equal distance, even for coincident points and closed path seams.
        if first is None or distance is None or distance > 1e18:
            candidates = list(range(len(self.samples)))
        else:
            radius = max(1e-18, distance * 1.000001)
            candidates = [row for _, row, _ in self.tree.find_range(point, radius)] or [first]

        def key(row: int) -> SampleKey:
            sample = self.samples[row]
            x, y, z = sample.x-point.x, sample.y-point.y, sample.z-point.z
            return SampleKey(x*x + y*y + z*z, row)

        best = min(map(key, candidates))
        return ClosestSample(best.row, sqrt(best.squared))
