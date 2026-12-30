# SPDX-License-Identifier: CC0-1.0
"""Spatial symmetry and representative point rows without native mesh handles."""
from dataclasses import dataclass
from mathutils import Vector
from mathutils.kdtree import KDTree


@dataclass(frozen=True, slots=True)
class MirrorPlanes:
    """Object axes whose mirror plane maps the input onto itself, and the distance within
    which a mirrored point counts as matched or as lying on a plane."""
    axes: tuple[int, ...]
    tolerance: float


def symmetry_points(selected: list[Vector], center: Vector, radius: float) -> MirrorPlanes:
    """Find object-coordinate mirror planes supported by the input geometry itself."""
    # Allow small editing noise (one thousandth of the patch radius), not just roundoff.
    tolerance = max(radius * 1e-3, max(abs(x) for x in center) * 1e-6, 1e-9)
    axes = [axis for axis in range(3) if abs(center[axis]) <= tolerance
            and min(v[axis] for v in selected) < -tolerance
            and max(v[axis] for v in selected) > tolerance]
    symmetric: list[int] = []
    if len(axes) > 0:
        tree = KDTree(len(selected))
        for i, vertex in enumerate(selected):
            tree.insert(vertex, i)
        tree.balance()
        for axis in axes:
            for vertex in selected:
                mirrored = vertex.copy()
                mirrored[axis] = -mirrored[axis]
                _, _, distance = tree.find(mirrored)
                if distance is None or distance > tolerance:
                    break
            else:
                symmetric.append(axis)
    return MirrorPlanes(tuple(symmetric), tolerance)


def centered_points(points: dict[int, Vector], center: Vector, radius: float) -> int:
    """Choose a representative interior row without native positions or topology handles."""
    nearest = min(points, key=lambda v: ((points[v]-center).length_squared, v))
    planes = symmetry_points(list(points.values()), center, radius)
    if len(planes.axes) > 0:
        centered = [v for v, point in points.items()
                    if all(abs(point[axis]) <= planes.tolerance for axis in planes.axes)]
        if len(centered) > 0:
            candidate = min(centered, key=lambda v: ((points[v]-center).length_squared, v))
            if (points[candidate]-center).length <= (points[nearest]-center).length + radius:
                return candidate
    return nearest
