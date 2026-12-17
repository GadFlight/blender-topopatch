# SPDX-License-Identifier: CC0-1.0
"""Reconcile BTR coordinate proposals through fixed integer reflection correspondence."""
from collections.abc import Callable
from mathutils import Vector
from .symmetry import SymmetryError, reflected


def project_correspondence[K](positions: dict[K, Vector], maps: tuple[tuple[int, dict[K, K]], ...],
                              order: Callable[[K], tuple[float, ...]], *,
                              partial: bool = False) -> dict[K, Vector]:
    """Reflect one proposal per orbit, using all available axis combinations.

    Partial maps reconcile only the selected overlap of reflected paths. They must
    contain every correspondence within that overlap, including combined-axis masks;
    missing targets outside it are supplied later by ordinary symmetry expansion.
    """
    if len(maps) == 0:
        return positions
    if any((v not in mapping and not partial)
           or (v in mapping and mapping[v] not in positions)
           for _, mapping in maps for v in positions):
        raise SymmetryError('Surface projection would mix fixed and movable mirrored vertices.')
    result: dict[K, Vector] = {}
    for vertex in positions:
        if vertex in result:
            continue
        orbit = {vertex, *(mapping[vertex] for _, mapping in maps if vertex in mapping)}
        representative = min(orbit, key=order)
        position = positions[representative].copy()
        for mask, mapping in maps:
            # Keys may be integers above the interning range, so compare by value.
            if representative in mapping and mapping[representative] == representative:
                for axis in range(3):
                    if mask & (1 << axis):
                        position[axis] = 0
        result[representative] = position
        for mask, mapping in maps:
            if representative in mapping:
                result[mapping[representative]] = reflected(position, mask)
    return result
