# SPDX-License-Identifier: CC0-1.0
"""Owned local relaxation systems and coordinate-only backtracking for replacement grids."""
from dataclasses import dataclass
from mathutils import Vector
from .batch_diffusion import Context
from . import geometry


@dataclass
class Grid:
    positions: list[Vector]
    neighbors: list[list[int]]
    movable: list[int]
    fixed: list[int]
    interior: list[int]
    faces: list[tuple[int, ...]]
    areas: list[float]

    def relax(self, normal: Vector, scale: float, deadline: float | None) -> dict[int, Vector]:
        if not self.interior or not self.movable:
            return {}
        geometry.check_deadline(deadline, 'relaxing the grid interior')
        fixed = {i: self.positions[i] for i in self.fixed}
        source = Context()
        source.extend([(p.x, p.y, p.z) for p in self.positions],
                      [(i, self.neighbors[i]) for i in self.movable])
        targets = source.solve_positions(self.movable, fixed, scale*1e-7, deadline)
        for attempt in range(12):
            geometry.check_deadline(deadline, 'relaxing the grid interior')
            fraction = .5**attempt
            positions = {i: self.positions[i]+(targets.get(i, self.positions[i])-
                         self.positions[i])*fraction for i in self.interior}
            if all(geometry.polygon_failure([positions.get(i, self.positions[i]) for i in face],
                                   normal, area, deadline) is None
                   for face, area in zip(self.faces, self.areas, strict=True)):
                return positions
        return {}
