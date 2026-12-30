# SPDX-License-Identifier: CC0-1.0

"""Triangulate individual n-gons in their dominant coordinate plane."""
from dataclasses import dataclass
from .batch_arrays import Floats

type Point2 = tuple[float, float]
type Point3 = tuple[float, float, float]


@dataclass(frozen=True, slots=True)
class Projection:
    """The dominant normal axis a polygon is projected along and its winding sign there."""
    axis: int
    winding: float


def _projection(points: list[Point3]) -> Projection:
    ox, oy, oz = points[0]
    x, y, z = points[1]
    ux, uy, uz = x - ox, y - oy, z - oz
    normal = [0.0, 0.0, 0.0]
    for index in range(2, len(points)):
        x, y, z = points[index]
        vx, vy, vz = x - ox, y - oy, z - oz
        normal[0] += uy * vz - uz * vy
        normal[1] += uz * vx - ux * vz
        normal[2] += ux * vy - uy * vx
        ux, uy, uz = vx, vy, vz
    axis = 0
    for candidate in (1, 2):
        if abs(normal[candidate]) > abs(normal[axis]):
            axis = candidate
    winding = -1.0 if normal[axis] < 0.0 else 1.0
    return Projection(axis, winding)


def _orient(a: Point2, b: Point2, c: Point2) -> float:
    return (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])


def _is_ear(points: list[Point2], corners: tuple[int, int, int], reflex: set[int],
            winding: float) -> bool:
    first, middle, last = corners
    a, b, c = points[first], points[middle], points[last]
    if winding * _orient(a, b, c) <= 0.0:
        return False
    if not reflex:
        return True
    min_x = min(a[0], b[0], c[0])
    max_x = max(a[0], b[0], c[0])
    min_y = min(a[1], b[1], c[1])
    max_y = max(a[1], b[1], c[1])
    for index in reflex:
        point = points[index]
        if index in corners or not (min_x <= point[0] <= max_x and min_y <= point[1] <= max_y):
            continue
        if (winding * _orient(a, b, point) >= 0.0
            and winding * _orient(b, c, point) >= 0.0
            and winding * _orient(c, a, point) >= 0.0):
            return False
    return True


def polygon(points: Floats) -> list[tuple[int, int, int]]:
    count = len(points)
    rows = [
        (float(points.item(index, 0)), float(points.item(index, 1)), float(points.item(index, 2)))
        for index in range(count)
    ]
    projection = _projection(rows)
    axis, winding = projection.axis, projection.winding
    first, second = (axis + 1) % 3, (axis + 2) % 3
    vertices = [(row[first], row[second]) for row in rows]
    previous = [(index + count - 1) % count for index in range(count)]
    following = [(index + 1) % count for index in range(count)]
    reflex = {
        index
        for index in range(count)
        if winding * _orient(vertices[previous[index]], vertices[index], vertices[following[index]])
        <= 0.0
    }

    triangles: list[tuple[int, int, int]] = []
    remaining = count
    cursor = 1
    rejected = 0
    while remaining > 3 and rejected < remaining:
        before, after = previous[cursor], following[cursor]
        corners = (before, cursor, after)
        if _is_ear(vertices, corners, reflex, winding):
            triangles.append(corners)
            following[before] = after
            previous[after] = before
            for index in (before, after):
                a, b, c = vertices[previous[index]], vertices[index], vertices[following[index]]
                if winding * _orient(a, b, c) <= 0.0:
                    reflex.add(index)
                else:
                    reflex.discard(index)
            remaining -= 1
            rejected = 0
        else:
            rejected += 1
        cursor = after

    # A collapsed or crossed remainder still needs n-2 rows for downstream validation.
    second = following[cursor]
    for _ in range(remaining - 2):
        third = following[second]
        triangles.append((cursor, second, third))
        second = third
    return triangles
