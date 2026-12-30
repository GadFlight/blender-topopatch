# SPDX-License-Identifier: CC0-1.0
"""Reconcile BTR coordinate proposals through fixed integer reflection correspondence."""
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from mathutils import Vector
from .symmetry import SymmetryError, reflected


@dataclass(frozen=True, slots=True)
class MaskMapping[K]:
    """A mirror mask and the image of each key under it."""
    mask: int
    mapping: dict[K, K]


@dataclass(frozen=True, slots=True, order=True)
class OrbitOrder:
    """Sort key choosing an orbit's representative; the least key wins.

    Keys compare by `preference` (lower first), then lexicographically by `point`, then
    by `tie`, normally the vertex index. Equal keys keep the orbit's iteration order.
    """
    preference: int = field(default=0, kw_only=True)
    point: tuple[float, float, float]
    tie: int = 0

    @classmethod
    def of(cls, point: Vector | Sequence[float], tie: int = 0, *,
           preference: int = 0) -> 'OrbitOrder':
        return cls((point[0], point[1], point[2]), tie, preference=preference)


def project_correspondence[K](positions: dict[K, Vector], maps: Sequence[MaskMapping[K]],
                              order: Callable[[K], OrbitOrder], *,
                              partial: bool = False) -> dict[K, Vector]:
    """Reflect one proposal per orbit, using all available axis combinations.

    Partial maps reconcile only the selected overlap of reflected paths. They must
    contain every correspondence within that overlap, including combined-axis masks;
    missing targets outside it are supplied later by ordinary symmetry expansion.
    """
    if len(maps) == 0:
        return positions
    if any((v not in entry.mapping and not partial)
           or (v in entry.mapping and entry.mapping[v] not in positions)
           for entry in maps for v in positions):
        raise SymmetryError('Surface projection would mix fixed and movable mirrored vertices.')
    result: dict[K, Vector] = {}
    for vertex in positions:
        if vertex in result:
            continue
        orbit = {vertex, *(entry.mapping[vertex] for entry in maps if vertex in entry.mapping)}
        representative = min(orbit, key=order)
        position = positions[representative].copy()
        for entry in maps:
            # Keys may be integers above the interning range, so compare by value.
            if representative in entry.mapping and entry.mapping[representative] == representative:
                for axis in range(3):
                    if entry.mask & (1 << axis):
                        position[axis] = 0
        result[representative] = position
        for entry in maps:
            if representative in entry.mapping:
                result[entry.mapping[representative]] = reflected(position, entry.mask)
    return result
