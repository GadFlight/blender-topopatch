# SPDX-FileCopyrightText: 2023 Blender Authors
# SPDX-FileCopyrightText: 2001-2002 NaN Holding BV. All rights reserved.
# SPDX-License-Identifier: GPL-2.0-or-later
"""Float32 fallback for Blender-compatible polygon projection and alternating ear clipping.

Adapted from Blender Authors' polyfill_2d.cc and mesh_tessellate.cc (GPL-2.0-or-later).
Only packed coordinates enter this implementation; it creates no Blender geometry.
"""
from math import sqrt
import numpy as np
from .batch_arrays import Flags, Floats, FloatVector


def project(points: Floats) -> Floats:
    previous = np.roll(points, 1, axis=0)
    terms = (previous[:, (1, 2, 0)]-points[:, (1, 2, 0)]) * (
             previous[:, (2, 0, 1)]+points[:, (2, 0, 1)])
    accumulated: Floats = np.cumsum(terms, axis=0, dtype=np.float32)
    normal: FloatVector = np.asarray(accumulated[-1], dtype=np.float32)
    nx, ny, nz = (np.float32(normal.item(i)) for i in range(3))
    length = (nx*nx+ny*ny)+nz*nz
    normal = (-normal*(np.float32(1)/np.float32(sqrt(float(length)))) if length > np.float32(1e-35)
              else np.array([0, 0, -1], dtype=np.float32))
    nx, ny, nz = (np.float32(normal.item(i)) for i in range(3))
    f = nx*nx+ny*ny
    if f > np.finfo(np.float32).eps:
        d = np.float32(1)/np.float32(sqrt(float(f)))
        u = np.array([ny*d, -nx*d, 0], dtype=np.float32)
        ux, uy = np.float32(u.item(0)), np.float32(u.item(1))
        v = np.array([-nz*uy, nz*ux, nx*uy-ny*ux], dtype=np.float32)
    else:
        u = np.array([-1 if nz < 0 else 1, 0, 0], dtype=np.float32)
        v = np.array([0, 1, 0], dtype=np.float32)
    return np.column_stack(((points[:, 0]*u[0]+points[:, 1]*u[1])+points[:, 2]*u[2],
                            (points[:, 0]*v[0]+points[:, 1]*v[1])+points[:, 2]*v[2]))


def polygon(points: Floats) -> list[tuple[int, int, int]]:
    count = len(points)
    if count == 3:
        return [(0, 1, 2)]
    if count == 4:
        qa: FloatVector = np.asarray(points[0], dtype=np.float32)
        qb: FloatVector = np.asarray(points[1], dtype=np.float32)
        qc: FloatVector = np.asarray(points[2], dtype=np.float32)
        qd: FloatVector = np.asarray(points[3], dtype=np.float32)
        first: FloatVector = np.cross(qb-qa, qc-qa)
        second: FloatVector = np.cross(qd-qa, qc-qa)
        products: FloatVector = first*second
        x, y, z = (np.float32(products.item(i)) for i in range(3))
        value = (x+y)+z
        return [(0, 1, 3), (1, 2, 3)] if value > 0 else [(0, 1, 2), (0, 2, 3)]
    projected = project(points)
    following = [(i+1) % count for i in range(count)]
    previous = [(i+count-1) % count for i in range(count)]
    def sign(i: int) -> int:
        d: FloatVector = np.asarray(projected[i]-projected[following[i]], dtype=np.float32)
        e: FloatVector = np.asarray(projected[previous[i]]-projected[following[i]], dtype=np.float32)
        dx, dy = np.float32(d.item(0)), np.float32(d.item(1))
        ex, ey = np.float32(e.item(0)), np.float32(e.item(1))
        value = dx*ey-ex*dy
        return 1 if value > 0 else 0 if value == 0 else -1
    signs: np.ndarray[tuple[int], np.dtype[np.int8]] = np.array(
        [sign(i) for i in range(count)], dtype=np.int8)
    active: Flags = np.ones(count, dtype=np.bool_)
    concave = int(np.count_nonzero(np.not_equal(signs, 1)))
    def blocked(i: int) -> bool:
        tri = [i, following[i], previous[i]]
        eligible: Flags = np.logical_and(active, np.not_equal(signs, 1))
        eligible[tri] = False
        candidates: Floats = projected[eligible]
        if not len(candidates):
            return False
        corners: Floats = projected[tri]
        edges: Floats = np.roll(corners, -1, axis=0)-corners
        constants: FloatVector = np.asarray(edges[:, 0]*corners[:, 1]
            -corners[:, 0]*edges[:, 1], dtype=np.float32)
        inside: Floats = np.asarray((edges[None, :, 1]*candidates[:, None, 0]
            -edges[None, :, 0]*candidates[:, None, 1])+constants, dtype=np.float32)
        lower: FloatVector = np.asarray(corners.min(axis=0), dtype=np.float32)
        upper: FloatVector = np.asarray(corners.max(axis=0), dtype=np.float32)
        bounded: np.ndarray[tuple[int, int], np.dtype[np.bool_]] = np.logical_and(
            np.greater_equal(candidates, lower), np.less_equal(candidates, upper))
        interior: Flags = np.asarray(np.greater_equal(inside, 0).all(axis=1), dtype=np.bool_)
        in_bounds: Flags = np.asarray(bounded.all(axis=1), dtype=np.bool_)
        hits: Flags = np.logical_and(interior, in_bounds)
        return bool(np.any(hits))
    head = start = 0
    reverse = False
    result: list[tuple[int, int, int]] = []
    for remaining in range(count, 3, -1):
        ear: int | None = None
        for accept in (1, 0):
            i = start
            for _ in range(remaining):
                if concave == 0 or (signs.item(i) == accept and not blocked(i)):
                    ear = i
                    break
                i = previous[i] if reverse else following[i]
            if ear is not None:
                break
        if ear is None:
            ear = start
            for _ in range(remaining):
                if signs.item(ear) != -1:
                    break
                ear = following[ear]
        a, b = previous[ear], following[ear]
        result.append((a, ear, b))
        active[ear] = False
        concave -= int(signs.item(ear) != 1)
        following[a], previous[b] = b, a
        if head == ear:
            head = b
        for i in (a, b):
            if signs.item(i) != 1:
                signs[i] = sign(i)
                concave -= int(signs.item(i) == 1)
        start = previous[a] if reverse else following[b]
        if signs.item(start) != 1:
            start = previous[start] if reverse else following[start]
            reverse = not reverse
    result.append((head, following[head], following[following[head]]))
    return result
