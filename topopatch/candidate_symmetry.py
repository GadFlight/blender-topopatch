# SPDX-License-Identifier: CC0-1.0
"""Deadline-aware reflection correspondence for owned Adaptive candidate geometry."""
from collections.abc import Sequence
from .adaptive_topology import Patch, reflection_maps as reference_maps
from .geometry import check_deadline
from .symmetry import MIRROR_DISTANCE


def reversed_winding(face: Sequence[int]) -> tuple[int,...]:
    """Reflect winding about corner zero so a nonplanar quad keeps its diagonal."""
    return (*face[:1],*reversed(face[1:]))


def reflection_maps(patch: Patch, masks: tuple[int, ...], tolerance: float,
                    deadline: float | None = None) -> tuple[tuple[int, ...], ...] | None:
    def check() -> None:
        check_deadline(deadline, 'matching adaptive symmetry')
    check()
    if not masks:
        return ()
    return reference_maps(patch, masks, tolerance, check)


def invariant(patch: Patch, masks: tuple[int, ...], tolerance: float,
              deadline: float | None = None) -> bool:
    return reflection_maps(patch, masks, tolerance, deadline) is not None


def preserves_seam(patch: Patch, axes: tuple[int, ...]) -> bool:
    return all(not (min(patch.points[v][axis] for v in face) < -MIRROR_DISTANCE
                    and max(patch.points[v][axis] for v in face) > MIRROR_DISTANCE)
               for face in patch.faces for axis in axes)
