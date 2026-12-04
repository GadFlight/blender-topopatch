"""Deadline-aware reflection correspondence for owned Adaptive candidate geometry."""
from .geometry_core import remaining_seconds, native_call
from .adaptive_topology import Patch, reflection_maps as reference_maps
from .analysis_engine import current_engine, using_native
from .geometry import check_deadline


def reflection_maps(patch: Patch, masks: tuple[int, ...], tolerance: float,
                    deadline: float | None = None) -> tuple[tuple[int, ...], ...] | None:
    def check() -> None:
        check_deadline(deadline, 'matching adaptive symmetry')
    check()
    if not masks:
        return ()
    engine = current_engine() if using_native() else None
    if engine is None:
        return reference_maps(patch, masks, tolerance, check)
    with native_call('matching adaptive symmetry'):
        result = engine.reflection_maps(patch.points, patch.faces, masks, tolerance,
            remaining_seconds(deadline))
    check()
    return None if result is None else tuple(tuple(mapping) for mapping in result)


def invariant(patch: Patch, masks: tuple[int, ...], tolerance: float,
              deadline: float | None = None) -> bool:
    if patch.owner is not None and masks and using_native():
        engine = current_engine()
        assert engine is not None
        with native_call('matching adaptive symmetry'):
            return engine.retains_reflection(patch.owner,masks,tolerance,remaining_seconds(deadline))
    return reflection_maps(patch, masks, tolerance, deadline) is not None
