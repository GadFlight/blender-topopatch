# SPDX-License-Identifier: CC0-1.0
"""Mesh-local reflection constraints for private Topopatch deformation plans."""
from collections.abc import Iterator, Mapping
from contextlib import redirect_stdout
from dataclasses import dataclass
from io import StringIO
import numpy as np
import bmesh
import bpy
from typing import final
from bmesh.types import BMesh, BMVert
from bpy.types import Context, Mesh
from mathutils import Vector

from .mesh_utils import SavedSelectionState, deselect_all, edit_mesh
from .analysis_engine import ProjectionFailure, ProjectionKind
from .geometry import check_deadline
from .geometry_core import SourceSymmetryError as SourceSymmetryError, SymmetryError as SymmetryError
from . import batch_symmetry
from .batch_arrays import AxisMap, Maps, MirrorRows
from .batch_data import MeshData

# Blender 5.2.2 transform_convert_mesh.cc uses this object-local matching distance.
MIRROR_DISTANCE = 0.00002


def projection_error(failure: ProjectionFailure) -> Exception:
    indices = set(failure.rows)
    match failure.kind:
        case ProjectionKind.STRICT_MISMATCH:
            return _mismatch(indices, failure.distance)
        case ProjectionKind.HIDDEN_MOVED:
            error = SymmetryError(_HIDDEN_MOVED)
        case ProjectionKind.OPEN_RIM_MOVED:
            error = SymmetryError(_OPEN_RIM_MOVED)
    error.vertices = tuple(sorted(indices))
    return error


def topology_rows(context: Context, data: MeshData, axes: tuple[int, ...],
                  deadline: float | None) -> Maps:
    """Acquire owned topology correspondence without constructing live planning adapters.

    Exact graph reflection uses captured data. Only unresolved axes enter Blender's
    topology decoder, whose native selection and custom-data access is input capture.
    """
    if len(axes) == 0:
        check_deadline(deadline, 'matching mirrored topology')
        return ()
    captured = batch_symmetry.exact_maps(data, axes, MIRROR_DISTANCE, deadline)
    rows: list[AxisMap] = []
    for axis in axes:
        mapping = captured[axis]
        if mapping is None:
            bm = bmesh.from_edit_mesh(edit_mesh(context))
            bm.verts.ensure_lookup_table()
            bm.verts.index_update()
            pairs = topology_map(context, bm, axis, deadline)
            decoded = MirrorRows.partial(len(data.source.positions),
                np.array([vertex.index for vertex in pairs], dtype=np.int32),
                np.array([other.index for other in pairs.values()], dtype=np.int32))
            mapping = batch_symmetry.complete_topology(data,axis,decoded,MIRROR_DISTANCE,deadline)
        rows.append(AxisMap(axis, mapping))
    check_deadline(deadline, 'matching mirrored topology')
    return tuple(rows)



class SymmetryMismatch(SymmetryError):
    """Proposed positions or connectivity disagree under reflection."""


@final
class MissingSourceMirror(SourceSymmetryError):
    """An input vertex with no partner on a known axis can be selected on the source."""

    def __init__(self, vertex: int, axis: int) -> None:
        super().__init__(f'Vertex {vertex} has no {"XYZ"[axis]}-axis mirror match. '
                         + 'Use Ignore Symmetry to plan without mirror constraints.')
        self.vertices = (vertex,)


# Shared by the Python reference and the native projection so their refusals match.
_HIDDEN_MOVED = ('The mirrored deformation would move hidden geometry. '
                 + 'Show Problem Vertices selects the affected vertices. Reveal the hidden geometry '
                 + 'or enable Ignore Symmetry to change only the selection.')
_OPEN_RIM_MOVED = ('The mirrored deformation would move a fixed open rim. '
                   + 'Show Problem Vertices selects the affected vertices. Enable Ignore Symmetry '
                   + 'to change only the selection.')


def _mismatch(indices: set[int], disagreement: float) -> SymmetryMismatch:
    vertices = tuple(sorted(indices))
    error = SymmetryMismatch('The proposed positions disagree when mirrored. The largest difference '
                             + f'is {disagreement:.4g} mesh units. Show Problem Vertices selects the '
                             + 'affected vertices. Enable Ignore Symmetry to change only the selection.')
    error.vertices = vertices
    return error


# Component signs for each axis mask; projection calls `reflected` once per orbit member.
_SIGNS = tuple(tuple(-1.0 if mask & (1 << axis) else 1.0 for axis in range(3)) for mask in range(8))


def reflected(point: Vector, mask: int) -> Vector:
    x, y, z = _SIGNS[mask]
    return Vector((x * point.x, y * point.y, z * point.z))


@dataclass(frozen=True, slots=True)
class Member:
    """One vertex of a reflection orbit and the mirror-axes mask that reflects the orbit's
    root onto it."""
    vertex: int
    mask: int


@dataclass(frozen=True, slots=True)
class Orbit:
    """The members of one reflection orbit; the root is the member whose mask is 0."""
    members: tuple[Member, ...]

    @staticmethod
    def single(vertex: int) -> 'Orbit':
        """The orbit of a vertex with no mirror images."""
        return Orbit((Member(vertex, 0),))

    def by_mask(self) -> dict[int, int]:
        """Map each axes mask to the vertex it reflects the root onto."""
        return {member.mask: member.vertex for member in self.members}

    def image(self, mask: int) -> int:
        """Return the vertex the given axes mask reflects the root onto."""
        for member in self.members:
            if member.mask == mask:
                return member.vertex
        raise KeyError(mask)

    def vertices(self) -> tuple[int, ...]:
        return tuple(member.vertex for member in self.members)

    def remapped(self, indices: Mapping[int, int]) -> 'Orbit':
        """The same orbit with each vertex renumbered through `indices`."""
        return Orbit(tuple(Member(indices[member.vertex], member.mask) for member in self.members))

    def __iter__(self) -> Iterator[Member]:
        return iter(self.members)

    def __len__(self) -> int:
        return len(self.members)


def topology_map(context: Context, bm: BMesh, axis: int,
                 deadline: float | None) -> dict[BMVert, BMVert]:
    """Read freshly generated native correspondence; decode selections if unavailable.

    Blender leaves its temporary __mirror_index int layer after Select Mirror. Never
    reuse it across calls: select every visible vertex and regenerate it first. The
    feature check and reciprocal/selection checks guard this private implementation
    detail; the binary decoder remains the compatibility path.
    """
    check_deadline(deadline, 'matching mirrored topology')
    saved = {obj.data: SavedSelectionState.from_context(context, obj.data)
             for obj in context.objects_in_mode_unique_data if isinstance(obj.data, Mesh)}
    mesh = edit_mesh(context)
    try:
        context.tool_settings.mesh_select_mode = (True, False, False)
        for other in saved:
            deselect_all(bmesh.from_edit_mesh(other))
        for vertex in bm.verts:
            vertex.select = not vertex.hide
        bm.select_flush_mode()
        bmesh.update_edit_mesh(mesh, loop_triangles=False, destructive=False)
        check_deadline(deadline, 'matching mirrored topology')
        select_topology_mirror(axis)
        # Native layer allocation can invalidate retained wrappers.
        bm = bmesh.from_edit_mesh(mesh)
        bm.verts.ensure_lookup_table()
        bm.verts.index_update()
        check_deadline(deadline, 'matching mirrored topology')
        pairs = native_topology_pairs(bm)
        check_deadline(deadline, 'matching mirrored topology')
        if pairs is None:
            return _decode_topology_map(context, bm, axis, deadline)
        return pairs
    finally:
        for other, state in saved.items():
            state.restore(context, other)


def select_topology_mirror(axis: int) -> None:
    with redirect_stdout(StringIO()):
        result = bpy.ops.mesh.select_mirror(axis={'XYZ'[axis]}, extend=False)
    if result != {'FINISHED'}:
        raise SymmetryError('Blender could not match the topology for mirrored editing.')


def native_topology_pairs(bm: BMesh) -> dict[BMVert, BMVert] | None:
    # Undocumented Blender implementation detail, verified on 5.3.0 Beta f75ffda59776:
    # editmesh_utils.cc leaves this temporary layer after EDBM_verts_mirror_cache_end.
    # Its name, lifetime and index semantics may change between Blender versions.
    # Missing/inconsistent data triggers selection-decoder fallback; these checks
    # cannot prove compatibility with every semantic change. Re-run topology parity
    # tests when upgrading Blender.
    layer = bm.verts.layers.int.get('__mirror_index')
    if layer is None:
        return None
    vertices = list(bm.verts)
    result: dict[BMVert, BMVert] = {}
    for vertex in vertices:
        if vertex.hide:
            continue
        index = vertex[layer]
        if index == -1:
            continue
        if not 0 <= index < len(vertices):
            return None
        other = vertices[index]
        if other.hide:
            continue
        if other[layer] != vertex.index:
            return None
        result[vertex] = other
    if {v for v in vertices if v.select} != set(result.values()):
        return None
    return result


def _decode_topology_map(context: Context, bm: BMesh, axis: int,
                         deadline: float | None) -> dict[BMVert, BMVert]:
    """Decode Blender's own Select Mirror correspondence using binary vertex labels.

    A mirrored selection is a set, not an ordered mapping. One selection per bit of
    index+1 recovers the mapping in log2(N) native calls without private RNA or caches.
    Runs under `topology_map`'s selection transaction, with other edited meshes
    deselected; recapturing it here would rescan every edited domain and restore an
    intermediate selection.
    """
    codes = [0] * len(bm.verts)
    for bit in range(len(bm.verts).bit_length()):
        # A budget expiry remains retryable for the owning operation, rather than
        # becoming a symmetry refusal. The outer transaction restores selections.
        check_deadline(deadline, 'matching mirrored topology')
        for vertex in bm.verts:
            vertex.select = not vertex.hide and bool((vertex.index + 1) & (1 << bit))
        bm.select_flush_mode()
        bmesh.update_edit_mesh(edit_mesh(context), loop_triangles=False, destructive=False)
        select_topology_mirror(axis)
        for vertex in bm.verts:
            if vertex.select:
                codes[vertex.index] |= 1 << bit
    return {vertex: bm.verts[code - 1] for vertex, code in zip(bm.verts, codes)
            if 0 < code <= len(bm.verts) and codes[code - 1] == vertex.index + 1}
