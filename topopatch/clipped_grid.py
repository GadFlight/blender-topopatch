# SPDX-License-Identifier: CC0-1.0
"""Grow regular quad patches from the remaining face counts at a 3D rim."""
from collections.abc import Callable
from dataclasses import dataclass
from mathutils import Vector
from .geometry import check_deadline


@dataclass(frozen=True)
class ClippedGrid:
    boundary: int
    points: list[Vector]
    cells: list[tuple[int, ...]]


@dataclass(frozen=True, order=True, slots=True)
class Corner:
    """A one-face corner of the front, best first: one that closes a strip, then the shortest reach."""
    grows: bool
    reach: float
    index: int


def advance(ring: list[Vector], remaining: list[int], deadline: float | None,
            project: Callable[[Vector], Vector | None]) -> ClippedGrid | None:
    n = len(ring)
    if (n < 4 or n%2 or len(remaining) != n or sum(remaining) != 2*n-4
            or any(k < 1 or k > 3 for k in remaining)):
        return None
    front = list(range(n))
    points = ring.copy()
    faces: list[tuple[int, ...]] = []
    # A one-face corner fixes three corners of a quad. Two consecutive
    # one-face corners fix all four and close a strip without adding a vertex.
    while len(front) > 4:
        check_deadline(deadline, 'advancing quad rows')
        if len(faces) >= min(65536, n*n//16):
            return None
        best: Corner | None = None
        for i, b in enumerate(front):
            if remaining[b] != 1:
                continue
            a, c = front[i-1], front[(i+1)%len(front)]
            if remaining[a] == 1:
                continue
            key = Corner(remaining[c] != 1, (points[a]-points[c]).length_squared, i)
            if best is None or key < best:
                best = key
        if best is None:
            return None
        i = best.index
        a, b, c = front[i-1], front[i], front[(i+1)%len(front)]
        if best.grows:
            d = len(points)
            point = project(points[a]+(points[c]-points[b]))
            if point is None:
                return None
            points.append(point)
            remaining.append(4)
            front[i] = d
        else:
            d = front[(i+2)%len(front)]
            if remaining[d] == 1:
                return None
            del front[i]
            del front[i%len(front)]
        faces.append((a, b, c, d))
        for v in faces[-1]:
            remaining[v] -= 1
    if any(remaining[v] != 1 for v in front):
        return None
    faces.append(tuple(front))
    return ClippedGrid(n, points, faces)
