# SPDX-License-Identifier: CC0-1.0
"""Fixed-rim quadrangulation for Python and NumPy."""
from collections.abc import Callable, Sequence
from math import isfinite
import numpy as np
from numpy.typing import NDArray


def quadrangulate(ring: Sequence[tuple[float,float,float]], normal: tuple[float,float,float],
                  check: Callable[[str],None] | None = None) -> tuple[tuple[int,int,int,int],...] | None:
    """Return quads indexing the ordered rim, or None if no admissible partition exists.

    The normal points along the rim's winding. An optional check callback can raise
    to cancel the calculation. No interior vertices are introduced.
    """
    n = len(ring)
    if not 4 <= n <= 100 or n%2:
        return None
    points: NDArray[np.float64] = np.asarray(ring,dtype=np.float64)
    delta: NDArray[np.float64] = points[None,:,:]-points[:,None,:]
    axis: NDArray[np.float64] = np.asarray(normal,dtype=np.float64)
    lengths: NDArray[np.float64] = np.asarray(np.sum(delta*delta,axis=2),dtype=np.float64)
    corner = np.full((n,n,n),np.inf,dtype=np.float64)
    for a in range(n):
        if check is not None:
            check('measuring fixed-rim corners')
        row: NDArray[np.float64] = delta[a,:,:]
        oriented: NDArray[np.float64] = np.asarray(np.cross(axis,row),dtype=np.float64)
        turns: NDArray[np.float64] = np.asarray(np.sum(oriented[:,None,:]*delta,axis=2),
                                                dtype=np.float64)
        _ = np.divide(lengths[a,:,None]+lengths,2*turns,out=corner[a,:,:],where=turns>0)
    cost = np.full((n,n),np.inf,dtype=np.float64)
    cost[np.arange(n-1),np.arange(1,n)] = 0.
    split: dict[tuple[int,int],tuple[int,int]] = {}
    for span in range(3,n,2):
        if check is not None:
            check('quadrangulating the fixed rim')
        # All split offsets for one span, reused along the rim.
        b,c = np.triu_indices(span//2)
        b,c = 1+2*b,2+2*c
        for a in range(n-span):
            d = a+span
            j,k = a+b,a+c
            score: NDArray[np.float64] = np.asarray(cost[a,j]+cost[j,k]+cost[k,d]
                +np.maximum.reduce((corner[a,j,k],corner[j,k,d],corner[k,d,a],corner[d,a,j])),
                dtype=np.float64)
            best = int(np.argmin(score))
            value = float(score.item(best))
            if isfinite(value):
                cost[a,d] = value
                split[a,d] = int(j.item(best)),int(k.item(best))
    if (0,n-1) not in split:
        return None
    pending = [(0,n-1)]
    faces: list[tuple[int,int,int,int]] = []
    while pending:
        a,d = pending.pop()
        if d>a+1:
            b,c = split[a,d]
            faces.append((a,b,c,d))
            pending.extend(((c,d),(b,c),(a,b)))
    return tuple(faces)
