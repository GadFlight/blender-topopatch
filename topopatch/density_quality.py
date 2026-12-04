"""Uniform projected cell size, corner shape and local size transitions."""
from dataclasses import dataclass
from math import ceil, isfinite, sqrt
import numpy as np
from numpy.typing import NDArray
from .adaptive_topology import Patch
from .analysis_engine import current_engine, using_native


@dataclass(frozen=True)
class Quality:
    area: float
    size: float
    shape: float
    tail: float
    transition: float

    @property
    def cost(self) -> float:
        return 3*self.size + self.shape + self.tail + .5*self.transition


def measure(patch: Patch, target_area: float | None = None) -> Quality:
    """Measure uniformity about the candidate mean, or an explicit diagnostic target."""
    if target_area is not None and (not isfinite(target_area) or target_area <= 0):
        raise ValueError('Uniform density requires a finite positive target cell area')
    engine = current_engine() if using_native() else None
    if engine is not None:
        return Quality(*engine.density_quality(patch.points, patch.faces, target_area))
    points = np.asarray(patch.points, dtype=np.float64)
    faces = np.asarray(patch.faces, dtype=np.int32)
    if not len(faces) or faces.ndim != 2 or faces.shape[-1] != 4:
        raise ValueError('Uniform density requires nonempty quadrilateral faces')
    if np.any(faces < 0) or np.any(faces >= len(points)) or not np.all(np.isfinite(points)):
        raise ValueError('Invalid uniform-density coordinates or face indices')
    corners = points[faces]
    before = np.roll(corners, 1, axis=1)-corners
    after = np.roll(corners, -1, axis=1)-corners
    cross: NDArray[np.float64] = np.asarray(np.linalg.norm(np.cross(before, after), axis=2),
                                          dtype=np.float64)
    squared: NDArray[np.float64] = np.asarray(np.sum(before*before + after*after, axis=2),
                                            dtype=np.float64)
    condition: NDArray[np.float64] = np.maximum(1., squared/np.maximum(2*cross, 1e-300))
    shape: NDArray[np.float64] = np.asarray(np.max(np.log(condition), axis=1), dtype=np.float64)
    # Mean of both diagonal triangulation areas, independent of the face cycle origin.
    areas: NDArray[np.float64] = np.asarray(np.sum(cross, axis=1)*.25, dtype=np.float64)
    if target_area is None:
        target_area = float(np.cumsum(areas).item(-1))/len(faces)
        if not isfinite(target_area) or target_area <= 0:
            raise ValueError('Uniform density requires positive measurable cell area')
    error: NDArray[np.float64] = np.log(np.maximum(areas/target_area, 1e-300))
    combined: NDArray[np.float64] = np.sqrt(error*error + shape*shape)
    tail = np.sort(combined)[-max(1, ceil(.05*len(faces))):]
    edges = np.sort(faces[:, ((0, 1), (1, 2), (2, 3), (3, 0))].reshape(-1, 2), axis=1)
    order: NDArray[np.intp] = np.asarray(np.lexsort((edges[:, 1], edges[:, 0])), dtype=np.intp)
    ordered = edges[order]
    shared: NDArray[np.bool_] = np.asarray(np.all(np.equal(ordered[1:], ordered[:-1]), axis=1),
                                          dtype=np.bool_)
    owners = np.repeat(np.arange(len(faces)), 4)[order]
    jumps: NDArray[np.float64] = error[owners[1:][shared]]-error[owners[:-1][shared]]
    # Sequential reductions, as in the Rust engine (NumPy's pairwise sums differ slightly).
    def total(values: NDArray[np.float64]) -> float:
        return float(np.cumsum(values).item(-1))
    return Quality(total(areas), sqrt(total(error*error)/len(faces)),
                   sqrt(total(shape*shape)/len(faces)), total(tail)/len(tail),
                   sqrt(total(jumps*jumps)/len(jumps)) if len(jumps) else 0.)
