# SPDX-License-Identifier: CC0-1.0
"""Sparse reflection-constrained diffusion fallback and complete-group acquisition."""
from collections.abc import Callable
from mathutils import Vector
from . import geometry
from .batch_data import MeshData
from .geometry_core import Coupling
from .symmetry import Orbit

type Groups = list[Orbit]


def groups(orbit_of: Callable[[int], Orbit], movable: list[int]) -> Groups | None:
    """Acquire complete movable groups from validated source correspondence, each with its
    members in mask order."""
    members = set(movable)
    visited: set[int] = set()
    result: Groups = []
    for vertex in movable:
        if vertex in visited:
            continue
        orbit = orbit_of(vertex)
        if any(other not in members for other in orbit.vertices()):
            return None
        result.append(Orbit(tuple(sorted(orbit, key=lambda member: member.mask))))
        visited.update(orbit.vertices())
    return result


def solve(data: MeshData, movable: list[int], orbits: Groups,
          adjacent: list[list[Coupling]], diagonal: list[float], rhs: list[Vector],
          tolerance: float, deadline: float | None) -> list[list[float]]:
    """Assemble signed sparse representative rows independently of the Rust solver."""
    indices = {v: row for row, v in enumerate(movable)}
    layout: dict[int, tuple[int, tuple[float, ...], tuple[float, ...]]] = {}
    source = data.source.positions
    for group, orbit in enumerate(orbits):
        root = orbit.image(0)
        planes = 0
        for member in orbit:
            if member.vertex == root:
                planes |= member.mask
        base = [0. if planes & (1 << k) else source.item(root, k) for k in range(3)]
        for member in orbit:
            v, mask = member.vertex, member.mask
            if indices[v] in layout:
                continue
            signs = tuple(0. if planes & (1 << k) else -1. if mask & (1 << k) else 1.
                          for k in range(3))
            offsets = tuple((-base[k] if mask & (1 << k) else base[k])-source.item(v, k)
                            for k in range(3))
            layout[indices[v]] = group, signs, offsets
    result = [list(layout[i][2]) for i in range(len(movable))]
    for axis in range(3):
        geometry.check_deadline(deadline, 'solving symmetric diffusion')
        active = dict.fromkeys(group for group, signs, _ in layout.values() if signs[axis])
        rows = {group: row for row, group in enumerate(active)}
        d = [0.] * len(rows)
        b = [Vector() for _ in rows]
        edges: list[dict[int, float]] = [{} for _ in rows]
        for i in range(len(movable)):
            if i % 256 == 0:
                geometry.check_deadline(deadline, 'assembling symmetric diffusion')
            group, signs, offset = layout[i]
            sign = signs[axis]
            if not sign:
                continue
            row = rows[group]
            d[row] += diagonal[i]
            value = rhs[i][axis]-diagonal[i]*offset[axis]
            for coupling in adjacent[i]:
                weight = coupling.weight
                other, other_signs, other_offset = layout[coupling.column]
                value += weight*other_offset[axis]
                if other_signs[axis]:
                    column = rows[other]
                    coefficient = weight*sign*other_signs[axis]
                    if row == column:
                        d[row] -= coefficient
                    else:
                        edges[row][column] = edges[row].get(column, 0.)+coefficient
            b[row].x += sign*value
        values = geometry.solve_diffusion(
            [[Coupling(column, weight) for column, weight in sorted(row.items())] for row in edges], d, b,
            tolerance, deadline, 'solving symmetric diffusion')
        for i, (group, signs, _) in layout.items():
            if signs[axis]:
                result[i][axis] += signs[axis]*values[rows[group]][0]
    return result
