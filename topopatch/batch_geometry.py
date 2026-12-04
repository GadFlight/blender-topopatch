"""BTR polygon tessellation with batched Rust computation and a float32 fallback."""
import numpy as np
from mathutils import Vector
from .batch_arrays import Floats, FloatVector, Integers, integer_list
from .analysis_engine import current_engine, using_native
from .batch_tessellation import polygon


def triangles(positions: Floats, offsets: Integers, corners: Integers
              ) -> tuple[Integers, Integers]:
    """Return source vertex triangles and owning face IDs without Blender mesh access.

    Fully collapsed/collinear polygons still emit n-2 distinct-index triangles;
    their zero-area ear order is unspecified and need not match Blender's KDTree.
    """
    if (positions.ndim != 2 or positions.shape[1] != 3 or offsets.ndim != 1
            or corners.ndim != 1 or not len(offsets) or offsets.item(0) != 0
            or offsets.item(-1) != len(corners) or np.any(np.diff(offsets) < 3)
            or np.any(corners < 0) or np.any(corners >= len(positions))
            or not np.all(np.isfinite(positions))):
        raise ValueError('Invalid tessellation rows')
    positions = np.ascontiguousarray(positions, dtype=np.float32)
    offsets = np.ascontiguousarray(offsets, dtype=np.int32)
    corners = np.ascontiguousarray(corners, dtype=np.int32)
    engine = current_engine() if using_native() else None
    if engine is not None:
        rows_buffer, owners_buffer = engine.tessellate(positions, offsets, corners)
        return np.frombuffer(rows_buffer, dtype=np.int32).reshape(-1, 3), np.frombuffer(
            owners_buffer, dtype=np.int32)
    sizes = np.diff(offsets)
    output_offsets = np.zeros(len(offsets), dtype=np.int32)
    output_offsets[1:] = np.cumsum(sizes-2, dtype=np.int32)
    result = np.empty((output_offsets.item(-1), 3), dtype=np.int32)
    owners = np.repeat(np.arange(len(sizes), dtype=np.int32), sizes-2)
    triangular = np.flatnonzero(np.equal(sizes, 3)).astype(np.int32)
    result[output_offsets[triangular]] = corners[offsets[triangular, None]+np.arange(3)]
    quads = np.flatnonzero(np.equal(sizes, 4)).astype(np.int32)
    vertices = corners[offsets[quads, None]+np.arange(4)]
    a: Floats = positions[vertices[:, 0]]
    b: Floats = positions[vertices[:, 1]]
    c: Floats = positions[vertices[:, 2]]
    d: Floats = positions[vertices[:, 3]]
    products: Floats = np.asarray(np.cross(b-a, c-a)*np.cross(d-a, c-a), dtype=np.float32)
    dots: FloatVector = np.asarray((products[:, 0]+products[:, 1])+products[:, 2],
                                  dtype=np.float32)
    flipped = np.greater(dots, 0)
    first, second = vertices[:, (0, 1, 2)].copy(), vertices[:, (0, 2, 3)].copy()
    first[flipped, 2], second[flipped, 0] = vertices[flipped, 3], vertices[flipped, 1]
    result[output_offsets[quads]], result[output_offsets[quads]+1] = first, second
    for face in integer_list(np.flatnonzero(np.greater(sizes, 4)).astype(np.int32)):
        vertices = corners[offsets.item(face):offsets.item(face+1)]
        rows = np.array(polygon(positions[vertices]), dtype=np.int32)
        result[output_offsets.item(face):output_offsets.item(face+1)] = vertices[rows]
    return result, owners


def ngon_triangles(polygons: list[list[Vector]]) -> list[list[tuple[Vector, Vector, Vector]]]:
    """Preserve original Vector identities while tessellating packed coordinate rows.

    Triangle choices follow Blender's normal projection and alternating ear rules,
    including degenerate fallback. Version-sensitive parity uses actual Mesh/BMesh
    tessellation as an independent publication oracle in tests.
    """
    if not polygons:
        return []
    points = [point for face in polygons for point in face]
    positions: Floats = np.array([tuple(p) for p in points], dtype=np.float32)
    offsets = np.zeros(len(polygons)+1, dtype=np.int32)
    offsets[1:] = np.cumsum([len(face) for face in polygons], dtype=np.int32)
    rows, owners = triangles(positions, offsets, np.arange(len(points), dtype=np.int32))
    result: list[list[tuple[Vector, Vector, Vector]]] = [[] for _ in polygons]
    for i in range(len(rows)):
        a, b, c = rows.item(i, 0), rows.item(i, 1), rows.item(i, 2)
        result[owners.item(i)].append((points[a], points[b], points[c]))
    return result
