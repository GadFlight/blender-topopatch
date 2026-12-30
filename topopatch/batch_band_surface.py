# SPDX-License-Identifier: CC0-1.0
"""The 3D surface field of a protected band between its two fixed borders."""
from bisect import bisect_left
from collections import deque
from dataclasses import dataclass
from mathutils import Vector
from .adaptive_topology import Patch, Point
from .row_mesh import Ground, ground
from .surface_field import SideStation, SurfaceField
from .symmetry import MIRROR_DISTANCE
from . import geometry


# How many even heights the row spacing is measured at.
TRAVEL_STEPS = 256


@dataclass(frozen=True, slots=True)
class BandField:
    """A band's surface field with its rows an even distance apart on the surface (native
    `band_field::BandField`). The field rises fastest beside a small border or a narrow
    part, so rows at even field heights would crowd there."""
    field: SurfaceField
    travel: list[float]

    @classmethod
    def measured(cls, field: SurfaceField, deadline: float | None) -> 'BandField':
        return cls(field, field.travel(TRAVEL_STEPS, deadline))

    def height(self, across: float) -> float:
        if across <= 0 or across >= 1:
            return across
        i = min(TRAVEL_STEPS, max(1, bisect_left(self.travel, across)))
        low, high = self.travel[i-1], self.travel[i]
        return (i-1+((across-low)/(high-low) if high > low else 0.))/TRAVEL_STEPS


@dataclass(frozen=True, slots=True)
class Domain:
    """The part of a band its fields are solved on, prepared once for every way its borders can
    correspond (native `band_field::Domain`)."""
    ground: Ground
    points: list[Point]
    # Each source vertex's place in `points`.
    indices: dict[int, int]
    axis: int | None
    neighbors: list[set[int]]

    @classmethod
    def of(cls, layout: Patch, axis: int | None, deadline: float | None) -> 'Domain':
        """With `axis`, the half band on the positive side of that mirror plane; otherwise the
        closed band."""
        faces = [face for face in layout.faces
                 if axis is None or all(layout.points[v][axis] >= -MIRROR_DISTANCE for v in face)]
        members = sorted({v for face in faces for v in face})
        indices = {v: i for i, v in enumerate(members)}
        points = [layout.points[v] for v in members]
        polygons = [tuple(indices[v] for v in face) for face in faces]
        neighbors: list[set[int]] = [set() for _ in points]
        for face in polygons:
            for a, b in zip(face, face[1:]+face[:1]):
                neighbors[a].add(b)
                neighbors[b].add(a)
        return cls(ground(points, polygons, () if axis is None else (axis,), deadline), points, indices,
                   axis, neighbors)

    def field(self, lower: list[int], upper: list[int], deadline: float | None) -> BandField:
        """The field between two borders. A half band's runs between its two seams on the
        mirror plane."""
        if any(v not in self.indices for v in lower+upper):
            raise geometry.CircleRetry('Topopatch could not trace the fixed border through the selected band faces.')
        bottom, top = [self.indices[v] for v in lower], [self.indices[v] for v in upper]
        if self.axis is None:
            return BandField.measured(SurfaceField.closed(self.ground, bottom, top, deadline), deadline)
        sides = (self.seam(self.axis, bottom[0], top[0], deadline),
                 self.seam(self.axis, bottom[-1], top[-1], deadline))
        return BandField.measured(SurfaceField.open(self.ground, bottom, top, sides, deadline), deadline)

    def seam(self, axis: int, a: int, b: int, deadline: float | None) -> list[SideStation]:
        """The vertices on the mirror plane that existing edges join."""
        previous: dict[int, int | None] = {a: None}
        pending = deque([a])
        while pending and b not in previous:
            geometry.check_deadline(deadline, 'finding the protected band seam')
            v = pending.popleft()
            for other in sorted(self.neighbors[v]):
                if abs(self.points[other][axis]) <= MIRROR_DISTANCE and other not in previous:
                    previous[other] = v
                    pending.append(other)
        if b not in previous:
            raise geometry.CircleRetry('The protected band needs an existing edge seam on '
                + 'the symmetry plane. Source faces are not split.')
        path = [SideStation(b, None)]
        while (parent := previous[path[-1].vertex]) is not None:
            path.append(SideStation(parent, None))
        return path


def sample(band: BandField, u: float, v: float, spaced: bool, deadline: float | None) -> Vector:
    """The source point at `u` along the row `v` of the way between the borders. `spaced` asks
    for rows spaced by arc length."""
    return Vector(band.field.place(u, band.height(v), deadline, spaced=spaced))
