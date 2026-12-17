# SPDX-License-Identifier: CC0-1.0
"""The 3D surface field of a protected band between its two fixed borders."""
from collections import deque
from mathutils import Vector
from .adaptive_topology import Patch
from .surface_field import SurfaceField, distance
from .symmetry import MIRROR_DISTANCE
from . import geometry


def prepare(layout: Patch, lower: list[int], upper: list[int], axis: int | None,
            deadline: float | None, *, cut: bool = False) -> SurfaceField:
    """Solve the field over the band's source faces.

    With `axis`, the field covers the half band on the positive side, between its two
    seams on that mirror plane; otherwise it runs around the closed band, and `cut`
    spaces its rows by arc length from one edge path.
    """
    faces = [face for face in layout.faces
             if axis is None or all(layout.points[v][axis] >= -MIRROR_DISTANCE for v in face)]
    members = sorted({v for face in faces for v in face})
    indices = {v: i for i, v in enumerate(members)}
    points = [layout.points[v] for v in members]
    polygons = [tuple(indices[v] for v in face) for face in faces]
    if any(v not in indices for v in lower+upper):
        raise geometry.CircleRetry('Topopatch could not trace the fixed border through the selected band faces.')
    bottom, top = [indices[v] for v in lower], [indices[v] for v in upper]
    if axis is None:
        return SurfaceField.closed(points, polygons, bottom, top, cut, deadline)
    neighbors: list[set[int]] = [set() for _ in points]
    for face in polygons:
        for a, b in zip(face, face[1:]+face[:1]):
            neighbors[a].add(b)
            neighbors[b].add(a)
    def seam(a: int, b: int) -> list[tuple[int, float]]:
        """Follow existing edges on the mirror plane, with each vertex's share of the length."""
        previous: dict[int, int | None] = {a: None}
        pending = deque([a])
        while pending and b not in previous:
            geometry.check_deadline(deadline, 'finding the protected band seam')
            v = pending.popleft()
            for other in sorted(neighbors[v]):
                if abs(points[other][axis]) <= MIRROR_DISTANCE and other not in previous:
                    previous[other] = v
                    pending.append(other)
        if b not in previous:
            raise geometry.CircleRetry('The protected band needs an existing edge seam on '
                + 'the symmetry plane. Source faces are not split.')
        path = [b]
        while (parent := previous[path[-1]]) is not None:
            path.append(parent)
        path.reverse()
        lengths = [0.]
        for first, second in zip(path, path[1:]):
            lengths.append(lengths[-1]+distance(points[first], points[second]))
        if lengths[-1] == 0:
            raise geometry.CircleRetry('The protected band seam has zero length.')
        return [(v, length/lengths[-1]) for v, length in zip(path, lengths, strict=True)]
    return SurfaceField.open(points, polygons, bottom, top,
                             (seam(bottom[0], top[0]), seam(bottom[-1], top[-1])), (axis,), False,
                             deadline)


def sample(field: SurfaceField, u: float, v: float, deadline: float | None) -> Vector:
    return Vector(field.place(u, v, deadline))
