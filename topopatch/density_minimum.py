# SPDX-License-Identifier: CC0-1.0
"""Quadrangulate a fixed even rim with no interior vertices, when convex cells fit."""
from collections.abc import Sequence
from mathutils import Vector
from .topopatch_geometry import quadrangulate
from .adaptive_topology import Patch
from .geometry_core import check_deadline


def minimum(ring: Sequence[Vector], normal: Vector, deadline: float | None) -> Patch | None:
    # Three odd-length subintervals and the closing rim chord form one quad.
    # Their independent costs sum, so the best subdivision of each interval suffices.
    n = len(ring)
    if n > 100 or n < 4 or n%2:
        return None
    points = tuple((p.x,p.y,p.z) for p in ring)
    faces = quadrangulate(points,(normal.x,normal.y,normal.z),
                          lambda stage: check_deadline(deadline,stage))
    return None if faces is None else Patch(n,points,faces)
