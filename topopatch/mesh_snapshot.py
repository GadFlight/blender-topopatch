"""Owned immutable core mesh capture for synchronous operation inputs."""
from dataclasses import dataclass
from types import MappingProxyType
from collections.abc import Mapping
import bmesh
import bpy
import numpy as np
from numpy.typing import NDArray
from bpy.types import (Float2Attribute, FloatVectorAttribute, Int2Attribute, IntAttribute, Mesh,
                       Object)
from bmesh.types import BMesh
from .analysis_engine import current_engine, using_native
from .recovery_identity import intrinsic_collision, boolean_values
from .batch_arrays import BlenderInt, Flags, Integers, frozen

@dataclass(frozen=True)
class Snapshot:
    """Rows belong to this capture; source_uid is identity, not a mutation counter."""
    source_uid: int
    positions: NDArray[np.float32]
    edges: NDArray[np.int32]
    face_offsets: NDArray[np.int32]
    corner_vertices: NDArray[np.int32]
    flags: Mapping[str, NDArray[np.bool_]]
    uv: tuple[NDArray[np.float32], ...]
    uv_names: tuple[str, ...]
    corner_edges: NDArray[np.int32]


def capture(obj: Object, *, include_uv: bool = False) -> Snapshot:
    """Read Object Mode storage or export the current Edit Mode BMesh exactly once."""
    source = obj.data
    assert isinstance(source, Mesh)
    if obj.mode != 'EDIT':
        return read_owned(source, source.session_uid, include_uv=include_uv)
    bm = bmesh.from_edit_mesh(source)
    if intrinsic_collision(bm):
        raise ValueError('Cannot capture ambiguous intrinsic custom-data names')
    mesh = bpy.data.meshes.new('Topopatch acquisition')
    try:
        bm.to_mesh(mesh)
        return read_owned(mesh, source.session_uid, include_uv=include_uv)
    finally:
        bpy.data.meshes.remove(mesh)


def capture_direct(bm: BMesh, source_uid: int) -> Snapshot:
    """Capture source rows directly when intrinsic custom names prevent bulk Mesh conversion."""
    for elements in (bm.verts, bm.edges, bm.faces):
        elements.index_update()
    flags: dict[str, Flags] = {}
    for suffix, elements in (('vert', bm.verts), ('edge', bm.edges), ('poly', bm.faces)):
        flags['.select_' + suffix] = frozen(np.array([e.select for e in elements], dtype=np.bool_))
        flags['.hide_' + suffix] = frozen(np.array([e.hide for e in elements], dtype=np.bool_))
    offsets = np.zeros(len(bm.faces) + 1, dtype=np.int32)
    offsets[1:] = np.cumsum([len(face.verts) for face in bm.faces])
    return Snapshot(source_uid,
        frozen(np.array([tuple(v.co) for v in bm.verts], dtype=np.float32).reshape(-1, 3)),
        frozen(np.array([[v.index for v in e.verts] for e in bm.edges],
                         dtype=np.int32).reshape(-1, 2)), frozen(offsets),
        frozen(np.array([v.index for face in bm.faces for v in face.verts], dtype=np.int32)),
        MappingProxyType(flags), (), (),
        frozen(np.array([loop.edge.index for face in bm.faces for loop in face.loops],
                         dtype=np.int32)))


def capture_prepared(bm: BMesh, source_uid: int) -> Snapshot:
    """Capture a detached input mesh without synchronizing the live object.

    This is acquisition for fixture/proposed input phases, not permission to alter
    source topology. The temporary Mesh is released before returning owned arrays.
    """
    if intrinsic_collision(bm):
        return capture_direct(bm, source_uid)
    temporary = bpy.data.meshes.new('Topopatch prepared input')
    try:
        bm.to_mesh(temporary)
        return read_owned(temporary, source_uid)
    finally:
        bpy.data.meshes.remove(temporary)


def read_owned(mesh: Mesh, source_uid: int, *, include_uv: bool = False) -> Snapshot:
    """Copy arrays from already-owned storage; the caller keeps the input phase unchanged."""
    assert not mesh.is_editmode
    positions = np.empty(len(mesh.vertices) * 3, dtype=np.float32)
    position = mesh.attributes.get('position')
    if len(mesh.vertices) > 0:
        assert isinstance(position, FloatVectorAttribute)
        position.data.foreach_get('vector', positions)
    edges = np.empty(len(mesh.edges) * 2, dtype=BlenderInt)
    endpoints = mesh.attributes.get('.edge_verts')
    if len(mesh.edges) > 0:
        assert isinstance(endpoints, Int2Attribute)
        endpoints.data.foreach_get('value', edges)
    starts = np.empty(len(mesh.polygons), dtype=np.int32)
    mesh.polygons.foreach_get('loop_start', starts)
    offsets = np.empty(len(mesh.polygons) + 1, dtype=np.int32)
    offsets[:-1], offsets[-1] = starts, len(mesh.loops)
    corners = np.empty(len(mesh.loops), dtype=BlenderInt)
    corner = mesh.attributes.get('.corner_vert')
    if len(mesh.loops) > 0:
        assert isinstance(corner, IntAttribute)
        corner.data.foreach_get('value', corners)
    flags: dict[str, NDArray[np.bool_]] = {}
    for name, size in (('.select_vert', len(mesh.vertices)), ('.select_edge', len(mesh.edges)),
                       ('.select_poly', len(mesh.polygons)), ('.hide_vert', len(mesh.vertices)),
                       ('.hide_edge', len(mesh.edges)), ('.hide_poly', len(mesh.polygons))):
        values = boolean_values(mesh, name, size)
        flags[name] = np.frombuffer(values.tobytes(), dtype=np.bool_)
    uv: list[NDArray[np.float32]] = []
    for layer in (mesh.uv_layers if include_uv else ()):
        values = np.empty(len(mesh.loops) * 2, dtype=np.float32)
        attribute = mesh.attributes.get(layer.name)
        assert isinstance(attribute, Float2Attribute)
        attribute.data.foreach_get('vector', values)
        uv.append(np.frombuffer(values.tobytes(), dtype=np.float32).reshape(-1, 2))
    corner_edges = np.empty(len(mesh.loops), dtype=BlenderInt)
    corner_edge = mesh.attributes.get('.corner_edge')
    if len(mesh.loops) > 0:
        assert isinstance(corner_edge, IntAttribute)
        corner_edge.data.foreach_get('value', corner_edges)
    return Snapshot(source_uid,
                    np.frombuffer(positions.tobytes(), dtype=np.float32).reshape(-1, 3),
                    np.frombuffer(edges.tobytes(), dtype=np.int32).reshape(-1, 2),
                    np.frombuffer(offsets.tobytes(), dtype=np.int32),
                    np.frombuffer(corners.tobytes(), dtype=np.int32), MappingProxyType(flags),
                    tuple(uv), tuple(layer.name for layer in mesh.uv_layers) if include_uv else (),
                    np.frombuffer(corner_edges.tobytes(), dtype=np.int32))


def material_indices(mesh: Mesh) -> Integers:
    values = np.empty(len(mesh.polygons), dtype=np.int32)
    mesh.polygons.foreach_get('material_index', values)
    return values


def selected_rows(snapshot: Snapshot, domain: str) -> list[int]:
    """Visible selected rows, preserving Blender element order."""
    engine = current_engine() if using_native() else None
    if engine is not None:
        return engine.selected_rows(snapshot.flags['.select_' + domain].view(np.uint8),
                                    snapshot.flags['.hide_' + domain].view(np.uint8))
    rows: NDArray[np.intp] = np.flatnonzero(
        snapshot.flags['.select_' + domain] & ~snapshot.flags['.hide_' + domain])
    return [rows.item(i) for i in range(len(rows))]


def equal[T: np.generic](left: NDArray[T], right: NDArray[T]) -> bool:
    """Exact stored bits; numerical equality loses signed zero and NaN distinctions."""
    return (left is right or (left.dtype == right.dtype and left.shape == right.shape
                             and left.tobytes() == right.tobytes()))
