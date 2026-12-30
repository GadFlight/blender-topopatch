# SPDX-License-Identifier: CC0-1.0
"""Whether a face Blender would build is valid: its shape, and the triangles Blender cuts it into."""
from mathutils import Vector
from . import geometry
from .geometry_core import area as area, triangles as triangles, triangles_forward


def valid(points: list[Vector], normal: Vector, deadline: float | None, *,
          native: bool = False) -> bool:
    if geometry.polygon_failure(points, normal, area(points), deadline) is not None:
        return False
    if not native:
        return True
    return triangles_forward(points, normal)
