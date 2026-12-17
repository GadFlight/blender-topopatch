# SPDX-License-Identifier: CC0-1.0
"""Owned grid and concentric connectivity; Blender adapters install completed layouts."""
from collections.abc import Callable
from mathutils import Vector
from . import adaptive_topology as topology


def grid_position(points: list[Vector], width: int, i: int, j: int) -> Vector:
    """Coons interpolation, shared by layout scoring and owned construction."""
    count = len(points)
    height = count // 2 - width
    if j == 0:
        return points[i]
    if i == width:
        return points[width+j]
    if j == height:
        return points[2*width+height-i]
    if i == 0:
        return points[-j % count]
    u, v = i / width, j / height
    corners = ((1-u)*(1-v)*points[0] + u*(1-v)*points[width]
               + (1-u)*v*points[-height] + u*v*points[width+height])
    return ((1-v)*points[i] + v*points[2*width+height-i]
            + (1-u)*points[-j % count] + u*points[width+j] - corners)


def grid(points: list[Vector], order: list[int], width: int,
         check: Callable[[], None]) -> topology.Patch:
    height = len(order)//2-width
    if width < 1 or height < 1 or len(order) % 2:
        raise ValueError('A grid requires an even rim and positive side dimensions')
    coordinates = [point.copy() for point in points]
    ordered = [points[i] for i in order]
    rows: dict[tuple[int, int], int] = {}
    for i in range(width+1):
        rows[i, 0], rows[i, height] = order[i], order[2*width+height-i]
    for j in range(height+1):
        rows[0, j], rows[width, j] = order[-j % len(order)], order[width+j]
    for j in range(1, height):
        check()
        for i in range(1, width):
            rows[i, j] = len(coordinates)
            coordinates.append(grid_position(ordered, width, i, j))
    faces: list[tuple[int, ...]] = []
    for j in range(height):
        check()
        faces.extend((rows[i, j], rows[i+1, j], rows[i+1, j+1], rows[i, j+1])
                     for i in range(width))
    return topology.Patch(len(points), tuple((v.x, v.y, v.z) for v in coordinates), tuple(faces))
