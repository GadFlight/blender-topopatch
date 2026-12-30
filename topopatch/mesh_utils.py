# SPDX-License-Identifier: CC0-1.0
# This code is licensed under CC0 (Public Domain). You may freely use or modify it for any purpose.
# The original code was written by GadFlight: https://github.com/GadFlight

"""Package-local mesh selection and operator option contracts."""
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from typing import Literal
import bmesh
import numpy as np
from bmesh.types import BMesh, BMVert, BMEdge, BMFace, BMVertSeq, BMEdgeSeq, BMFaceSeq
from bpy.types import Context, Mesh
from .batch_arrays import Flags, integer_list

type RegistrationOption = Literal['REGISTER', 'UNDO', 'UNDO_GROUPED', 'BLOCKING', 'MACRO',
                                  'GRAB_CURSOR', 'GRAB_CURSOR_X', 'GRAB_CURSOR_Y',
                                  'DEPENDS_ON_CURSOR', 'PRESET', 'INTERNAL', 'MODAL_PRIORITY']


@dataclass(frozen=True, slots=True)
class HistoryRecord:
    """One active-element history entry: the element's type and its row."""
    kind: type[BMVert] | type[BMEdge] | type[BMFace]
    row: int

    @classmethod
    def of(cls, element: BMVert | BMEdge | BMFace) -> 'HistoryRecord':
        return cls(type(element), element.index)


def effective_material_slot(index: int, slots: int) -> int:
    """Match Blender's clamped display slot, including the implicit first slot."""
    return max(0, min(index, slots-1))


@dataclass(frozen=True, slots=True)
class DensityReached:
    """The density a refused Density trial reached, against the density it requested."""
    reached: float
    requested: float


@dataclass(frozen=True)
class CandidateRefusal:
    border: str
    stage: str
    message: str
    reasons: int
    vertices: tuple[int, ...]
    measured: DensityReached | None
    diagnostic: str = ''


class RefusedInput(ValueError):
    """A refusal addressed to the user; the operators report it as a diagnosis.

    `geometry.CircleRetry` derives from it. Any other `ValueError` reaching an operator
    is a defect and is reported with `INTERNAL_ERROR` instead of as a geometry diagnosis.
    """
    vertices: tuple[int, ...] = ()  # Indices on the original input, when identified.
    diagnostic: str = ''
    candidates: tuple[CandidateRefusal, ...] = ()


INTERNAL_ERROR = 'Internal Topopatch error: '


def edit_mesh(context: Context) -> Mesh:
    """Require the active mesh before crossing the native edit-mesh boundary."""
    obj = context.active_object
    if obj is None or not isinstance(obj.data, Mesh):
        raise RefusedInput('Topopatch requires an active mesh object')
    return obj.data


def add_history(bm: BMesh, records: Iterable[HistoryRecord]) -> None:
    """Rebuild the active-element history from element types and indices; tables must be ready."""
    for record in records:
        if record.kind is BMVert:
            bm.select_history.add(bm.verts[record.row])
        elif record.kind is BMEdge:
            bm.select_history.add(bm.edges[record.row])
        else:
            bm.select_history.add(bm.faces[record.row])

def deselect_all(bm: BMesh) -> None:
    """Clear every selection flag; callers re-select and flush from the elements they keep."""
    for face in bm.faces:
        face.select = False
    for edge in bm.edges:
        edge.select = False
    for vertex in bm.verts:
        vertex.select = False


SELECTION_FLAGS = ('.select_vert', '.select_edge', '.select_poly')


def _domains(bm: BMesh) -> dict[str, BMVertSeq | BMEdgeSeq | BMFaceSeq]:
    """Each element sequence by its selection flag name, in `SELECTION_FLAGS` order."""
    return dict(zip(SELECTION_FLAGS, (bm.verts, bm.edges, bm.faces), strict=True))


def deselect_rows(bm: BMesh, flags: Mapping[str, Flags]) -> None:
    """`deselect_all` for a mesh whose current selection is known as captured flag arrays.

    The caller guarantees that `flags` describe this mesh's selection (the acquisition
    snapshot of an unchanged input), so clearing only the set rows clears everything.
    """
    for name, elements in _domains(bm).items():
        rows = flags[name]
        if len(rows) != len(elements):
            raise ValueError('Captured selection flags do not match the mesh')
        elements.ensure_lookup_table()
        for row in integer_list(np.flatnonzero(rows).astype(np.int32)):
            elements[row].select = False


@dataclass(frozen=True, slots=True)
class SavedSelectionState:
    """Selection flags and active-element identity, valid while mesh indices remain stable."""
    mode: tuple[bool, ...]
    selected_verts: frozenset[int]
    selected_edges: frozenset[int]
    selected_faces: frozenset[int]
    history: tuple[HistoryRecord, ...] = ()

    @classmethod
    def from_context(cls, context: Context, mesh: Mesh | None = None) -> 'SavedSelectionState':
        """Create a SavedSelectionState from the current selection state of the active object."""
        bm = bmesh.from_edit_mesh(edit_mesh(context) if mesh is None else mesh)
        bm.verts.index_update()
        bm.edges.index_update()
        bm.faces.index_update()
        return cls(tuple(context.tool_settings.mesh_select_mode),
                   frozenset(v.index for v in bm.verts if v.select),
                   frozenset(e.index for e in bm.edges if e.select),
                   frozenset(f.index for f in bm.faces if f.select),
                   tuple(HistoryRecord.of(element) for element in bm.select_history))

    @classmethod
    def from_flags(cls, context: Context, flags: Mapping[str, Flags],
                   bm: BMesh) -> 'SavedSelectionState':
        """Capture from flag arrays known to equal the mesh's selection; history from the mesh."""
        for name, elements in _domains(bm).items():
            if len(flags[name]) != len(elements):
                raise ValueError('Captured selection flags do not match the mesh')
            elements.index_update()
        verts, edges, faces = (frozenset(integer_list(np.flatnonzero(flags[name]).astype(np.int32)))
                               for name in SELECTION_FLAGS)
        return cls(tuple(context.tool_settings.mesh_select_mode), verts, edges, faces,
                   tuple(HistoryRecord.of(element) for element in bm.select_history))

    def restore(self, context: Context, mesh: Mesh | None = None, *,
                reference: Mapping[str, Flags] | None = None) -> None:
        """Restore the exact selection state captured by this SavedSelectionState.

        `reference` describes the mesh's current selection when the caller knows it (a
        verified input phase); only the rows that differ are then written. Reference
        arrays of another size are ignored and every element is written.
        """
        # Mixed selection modes need the original active element type. Retain its index,
        # since a BMesh element reference may become invalid between capture and restore.
        context.tool_settings.mesh_select_mode = list(self.mode)
        if mesh is None:
            mesh = edit_mesh(context)
        bm = bmesh.from_edit_mesh(mesh)
        bm.verts.ensure_lookup_table()
        bm.edges.ensure_lookup_table()
        bm.faces.ensure_lookup_table()
        saved = (self.selected_verts, self.selected_edges, self.selected_faces)
        if reference is not None and all(len(reference[name]) == len(elements)
                                         for name, elements in _domains(bm).items()):
            changed: list[set[int]] = []
            for name, chosen in zip(SELECTION_FLAGS, saved, strict=True):
                current = np.flatnonzero(reference[name]).astype(np.int32)
                wanted = np.fromiter(chosen, dtype=np.int32, count=len(chosen))
                changed.append(set(integer_list(np.setxor1d(current, wanted).astype(np.int32))))
            vertices, edges, faces = changed
            # BMesh face writes affect incident edges and vertices. Edge writes affect endpoints.
            for row in faces:
                face = bm.faces[row]
                face.select = row in self.selected_faces
                edges.update(edge.index for edge in face.edges)
                vertices.update(vertex.index for vertex in face.verts)
            for row in edges:
                edge = bm.edges[row]
                selected = row in self.selected_edges
                if edge.select != selected:
                    edge.select = selected
                    vertices.update(vertex.index for vertex in edge.verts)
            for row in vertices:
                bm.verts[row].select = row in self.selected_verts
        else:
            # Clear only this mesh; a native select_all would clear other Edit Mode objects too.
            for face in bm.faces:
                face.select = face.index in self.selected_faces
            for edge in bm.edges:
                edge.select = edge.index in self.selected_edges
            for vertex in bm.verts:
                vertex.select = vertex.index in self.selected_verts
        bm.select_history.clear()
        add_history(bm, self.history)
        bmesh.update_edit_mesh(mesh, loop_triangles=False, destructive=False)
