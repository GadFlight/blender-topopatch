# SPDX-License-Identifier: CC0-1.0
"""Conservative NumPy acceptance of clearly convex triangles and quads."""
import numpy as np
from numpy.typing import NDArray
from .batch_arrays import Floats, FloatVector


def clear(polygons: np.ndarray[tuple[int, int, int], np.dtype[np.float32]], normals: Floats,
          areas: FloatVector) -> np.ndarray[tuple[int], np.dtype[np.bool_]]:
    """Accept only well-separated positive turns; uncertain faces need canonical checks.

    Like the Rust suspect screen, the scale-relative margin leaves float32-sensitive
    decisions to polygon_failure. Strict convexity proves the two nonadjacent edge
    pairs of a quad cannot cross. This function does not classify arbitrary n-gons.
    """
    offsets = polygons.astype(np.float64) - polygons[:, :1]
    normal = normals.astype(np.float64)
    axes = np.eye(3)[np.argmin(np.abs(normal), axis=1)]
    basis = np.cross(normal, axes)
    lengths: NDArray[np.float64] = np.asarray(np.linalg.norm(basis, axis=1), dtype=np.float64)
    basis = np.asarray(basis / np.maximum(lengths[:, None], np.finfo(np.float64).tiny),
                       dtype=np.float64)
    second: NDArray[np.float64] = np.asarray(np.cross(normal, basis), dtype=np.float64)
    x: NDArray[np.float64] = np.asarray(np.sum(offsets*basis[:, None], axis=2), dtype=np.float64)
    y: NDArray[np.float64] = np.asarray(np.sum(offsets*second[:, None], axis=2), dtype=np.float64)
    dx: NDArray[np.float64] = np.roll(x, -1, axis=1)-x
    dy: NDArray[np.float64] = np.roll(y, -1, axis=1)-y
    turns: NDArray[np.float64] = dx*np.roll(dy, -1, axis=1) - dy*np.roll(dx, -1, axis=1)
    epsilon: NDArray[np.float64] = np.asarray(np.max(np.abs(offsets), axis=(1, 2))**2 * 1e-5,
                                              dtype=np.float64)
    projected: NDArray[np.float64] = np.asarray(
        np.sum( normal[:, None]*np.cross( offsets, np.roll(offsets, -1, axis=1)), axis=(1, 2))*.5,
        dtype=np.float64)
    return np.asarray(np.all(np.isfinite(polygons), axis=(1, 2))
            & np.all(np.isfinite(normals), axis=1)
            & np.isfinite(areas) & (areas > 0) & (lengths > 0)
            & np.all(turns > epsilon[:, None], axis=1)
            & (projected > areas*.02 + epsilon), dtype=np.bool_)
