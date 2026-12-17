# SPDX-License-Identifier: CC0-1.0
"""Sparse reflection-constrained diffusion fallback and complete-group acquisition."""
from collections.abc import Callable
from mathutils import Vector
from . import geometry
from .batch_data import MeshData

type Groups = list[list[tuple[int, int]]]


def groups(orbit_of: Callable[[int], tuple[tuple[int, int], ...]],
           movable: list[int]) -> Groups | None:
    """Acquire complete movable groups from validated source correspondence."""
    members = set(movable)
    visited: set[int] = set()
    result: Groups = []
    for vertex in movable:
        if vertex in visited:
            continue
        orbit = list(orbit_of(vertex))
        if any(other not in members for other, _ in orbit):
            return None
        result.append(sorted(orbit, key=lambda pair: pair[1]))
        visited.update(other for other, _ in orbit)
    return result


def solve(data: MeshData, movable: list[int], orbits: Groups,
          adjacent: list[list[tuple[int, float]]], diagonal: list[float], rhs: list[Vector],
          tolerance: float, deadline: float | None) -> list[list[float]]:
    """Assemble signed sparse representative rows independently of the Rust solver."""
    indices = {v: row for row, v in enumerate(movable)}
    layout: dict[int, tuple[int, tuple[float, ...], tuple[float, ...]]] = {}
    source = data.source.positions
    for group, orbit in enumerate(orbits):
        root = orbit[0][0]
        planes = 0
        for v, mask in orbit:
            if v == root:
                planes |= mask
        base = [0. if planes & (1 << k) else source.item(root, k) for k in range(3)]
        for v, mask in orbit:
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
            for j, weight in adjacent[i]:
                other, other_signs, other_offset = layout[j]
                value += weight*other_offset[axis]
                if other_signs[axis]:
                    column = rows[other]
                    coefficient = weight*sign*other_signs[axis]
                    if row == column:
                        d[row] -= coefficient
                    else:
                        edges[row][column] = edges[row].get(column, 0.)+coefficient
            b[row].x += sign*value
        values = geometry.diffusion_reference([sorted(row.items()) for row in edges], d, b,
            tolerance, deadline, 'solving symmetric diffusion')
        for i, (group, signs, _) in layout.items():
            if signs[axis]:
                result[i][axis] += signs[axis]*values[rows[group]][0]
    return result
