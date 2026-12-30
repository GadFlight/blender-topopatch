# SPDX-License-Identifier: CC0-1.0
"""Owned selected-surface area and centroid, with an explicit n-gon tessellation boundary."""
from dataclasses import dataclass
from math import isfinite
import numpy as np
from numpy.typing import NDArray
from mathutils import Vector
from .batch_data import Floats, FloatVector, Integers, MeshData, integer_list
from .batch_area import Area, NO_FACE_AREA
from .batch_geometry import triangles as mesh_triangles
from .geometry import CircleRetry, check_deadline


@dataclass(frozen=True)
class Measure:
    face_area: float  # Blender's displayed polygon area; TopoCircle preserves this value.
    area: float  # Triangulated surface area, used to weight the centroid.
    center: Vector


def surface(data: MeshData, faces: tuple[int, ...], deadline: float | None = None) -> Measure:
    """Measure captured faces without mesh handles; source IDs remain unchanged."""
    check_deadline(deadline, 'measuring the selected circle patch')
    source = data.source
    rows = np.array(sorted(set(faces)), dtype=np.int32)
    if len(rows) == 0:
        raise CircleRetry('Select a filled surface patch or its closed boundary.')
    if np.any(rows < 0) or np.any(rows >= len(source.face_offsets)-1):
        raise ValueError('Surface measurement names a face outside the captured mesh')
    sizes: Integers = source.face_offsets[rows+1] - source.face_offsets[rows]
    offsets: Integers = np.concatenate((np.zeros(1, dtype=np.int32),
                                        np.cumsum(sizes, dtype=np.int32)))
    corners = np.concatenate([data.corners(f) for f in integer_list(rows)])
    vertices, inverse = np.unique(corners, return_inverse=True)
    local = inverse.astype(np.int32)
    positions: Floats = source.positions[vertices]
    if not np.all(np.isfinite(positions)):
        raise CircleRetry(NO_FACE_AREA)
    starts = offsets[:-1]
    triangle_faces = np.flatnonzero(np.equal(sizes, 3))
    triangle_counts: Integers = sizes-2
    triangle_starts: Integers = np.concatenate((np.zeros(1, dtype=np.int32),
        np.cumsum(triangle_counts, dtype=np.int32)))
    triangulated: Integers = np.empty((triangle_starts.item(-1), 3), dtype=np.int32)
    triangulated[triangle_starts[triangle_faces]] = local[
        starts[triangle_faces, None] + np.arange(3)]
    quad_faces = np.flatnonzero(np.equal(sizes, 4))
    quads = local[starts[quad_faces, None] + np.arange(4)]
    if len(quads) > 0:
        a, b, c, d = (positions[quads[:, axis]] for axis in range(4))
        first: Floats = np.cross(b-a, c-a)
        second: Floats = np.cross(d-a, c-a)
        dotted: Floats = first * second
        alternate = (dotted[:, 0]+dotted[:, 1]+dotted[:, 2]) > 0
        triangulated[triangle_starts[quad_faces]] = np.where(
            alternate[:, None], quads[:, (0, 1, 3)], quads[:, (0, 1, 2)])
        triangulated[triangle_starts[quad_faces]+1] = np.where(
            alternate[:, None], quads[:, (1, 2, 3)], quads[:, (0, 2, 3)])
    ngons = np.flatnonzero(np.greater(sizes, 4)).astype(np.int32)
    if len(ngons) > 0:
        ngon_offsets: Integers = np.concatenate((np.zeros(1, dtype=np.int32),
            np.cumsum(sizes[ngons], dtype=np.int32)))
        ngon_corners = np.concatenate([local[offsets.item(f):offsets.item(f+1)]
                                       for f in integer_list(ngons)])
        extra = mesh_triangles(positions, ngon_offsets, ngon_corners)
        for local_face, face in enumerate(integer_list(ngons)):
            triangulated[triangle_starts.item(face):triangle_starts.item(face+1)] = (
                extra.triangles[extra.owners == local_face])
    check_deadline(deadline, 'measuring the selected circle patch')
    face_area = Area(positions, offsets, local).measure(positions)
    # Keep ordered float32 vector accumulation: tiny centroid shifts can change
    # a projection ray near a surface boundary. Area weights use double precision.
    anchor: FloatVector = positions[:1].reshape(3)
    points: np.ndarray[tuple[int, int, int], np.dtype[np.float32]] = positions[triangulated]
    cross: NDArray[np.float64] = np.cross(points[:, 1]-points[:, 0],
                                         points[:, 2]-points[:, 0]).astype(np.float64)
    weights: NDArray[np.float64] = np.sqrt(
        cross[:, 0]**2+cross[:, 1]**2+cross[:, 2]**2)*.5
    # Sequential, like the Rust engine; np.sum's pairwise order differs in the last bits.
    area = float(np.cumsum(weights).item(-1))
    centers: Floats = np.add(np.add(np.subtract(points[:, 0], anchor, dtype=np.float32),
        np.subtract(points[:, 1], anchor, dtype=np.float32), dtype=np.float32),
        np.subtract(points[:, 2], anchor, dtype=np.float32), dtype=np.float32)
    weighted: Floats = centers*(weights[:, None]/3).astype(np.float32)
    accumulated: Floats = np.cumsum(weighted, axis=0, dtype=np.float32)
    center = tuple(float(np.float32(anchor.item(axis)) + np.float32(
        accumulated.item(-1, axis))*np.float32(1./np.float32(area)))
        for axis in range(3)) if area > 0 else (0., 0., 0.)
    if not isfinite(face_area) or face_area <= 0 or not isfinite(area) or area <= 0:
        raise CircleRetry(NO_FACE_AREA)
    check_deadline(deadline, 'measuring the selected circle patch')
    return Measure(face_area, area, Vector(center))
