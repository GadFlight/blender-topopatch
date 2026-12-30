# SPDX-License-Identifier: CC0-1.0
"""Private publication plans: a replacement's mesh or a coordinate result."""
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Literal, final
import bpy
from . import batch_data
from .batch_arrays import integer_list
from bmesh.types import BMFace, BMesh, BMVert
from mathutils import Vector
from .mesh_utils import HistoryRecord, add_history
from .publication import Publication
from .analysis_engine import NativeFinish

type Interior = Literal['GRID', 'CONCENTRIC', 'CONCENTRIC_GRID']  # The constructed layouts.


@dataclass(frozen=True)
class SelectionFlags:
    """Vertex, edge and face selection flags a coordinate result restores."""
    vertices: batch_data.Flags
    edges: batch_data.Flags
    faces: batch_data.Flags

    @classmethod
    def of(cls, flags: Mapping[str, batch_data.Flags]) -> 'SelectionFlags':
        return cls(flags['.select_vert'], flags['.select_edge'], flags['.select_poly'])


def publish(source: BMesh, live: BMesh) -> None:
    """Replace the live mesh's complete state with the private mesh, including its history.

    Blender's custom-data conversion carries every layer; material slots and object state
    stay in place.
    """
    temporary = bpy.data.meshes.new('Topopatch commit')
    history = [HistoryRecord.of(element) for element in source.select_history]
    try:
        source.to_mesh(temporary)
        live.clear()
        live.from_mesh(temporary)
        live.select_mode = source.select_mode
        for elements in (live.verts, live.edges, live.faces):
            elements.index_update()
            elements.ensure_lookup_table()
        add_history(live, history)
        live.normal_update()
    finally:
        bpy.data.meshes.remove(temporary)


@final
class Replacement:
    """A completed native replacement or an owned coordinate-only publication plan.

    The source binding of a coordinate result is execution-local, never retained. Direct
    callers requesting `mesh` materialize a final native result; operators apply coordinate
    arrays directly and never request that compatibility view.
    """
    _mesh: BMesh | None
    _source: BMesh | None
    new_vertices: list[BMVert]
    _new_faces: list[BMFace]
    _face_indices: tuple[int, ...] | None
    coordinates: batch_data.CoordinatePlan | None
    selection: 'SelectionFlags | None'
    publication: Publication | None
    # The Rust helper's finishing stage of the published fill (`region_finish.rs`).
    finish: NativeFinish | None
    applied: bool

    def __init__(self, source: BMesh | None) -> None:
        self._mesh = None
        self._source = source
        self.new_vertices = []
        self._new_faces = []
        self._face_indices = None
        self.coordinates = None
        self.selection = None
        self.publication = None
        self.finish = None
        self.applied = False

    @classmethod
    def topology_plan(cls, source: BMesh | None, publication: Publication) -> 'Replacement':
        result = cls(source)
        result.publication = publication
        return result

    @classmethod
    def coordinate_plan(cls, source: BMesh, positions: dict[int, Vector], *,
                        faces: tuple[int, ...] | None = None,
                        selection: 'SelectionFlags | None' = None) -> 'Replacement':
        result = cls(source)
        result._face_indices = faces
        result.selection = selection
        result.coordinates = batch_data.CoordinatePlan.from_positions(positions)
        return result

    @property
    def mesh(self) -> BMesh:
        if self._mesh is None:
            if self._source is None:
                assert self.publication is not None
                result = self.publication.source.copy()
            else:
                result = self._source.copy()
            try:
                self.apply(result)
            except BaseException:
                result.free()
                raise
            self._mesh = result
            if self.publication is None:
                result.faces.ensure_lookup_table()
                self._new_faces = ([f for f in result.faces if f.select] if self._face_indices is None
                                   else [result.faces[i] for i in self._face_indices])
        return self._mesh

    @property
    def new_faces(self) -> list[BMFace]:
        if self._mesh is None and not self.applied:
            _ = self.mesh
        return self._new_faces

    def free(self) -> None:
        if self._mesh is not None:
            self._mesh.free()
            self._mesh = None
        self._source = None
        if self.publication is not None:
            self.publication.free()
            self.publication = None

    def apply(self, live: BMesh) -> None:
        if self.publication is not None:
            result = self.publication.apply(live)
            self.new_vertices = result.vertices
            self._new_faces = result.faces
            self.applied = True
        else:
            assert self.coordinates is not None
            live.verts.ensure_lookup_table()
            for index, row in zip(integer_list(self.coordinates.indices),
                                  self.coordinates.positions.tolist(), strict=True):
                live.verts[index].co = Vector(row)
            if (selection := self.selection) is not None:
                for row, vertex in enumerate(live.verts):
                    vertex.select = selection.vertices.item(row)
                for row, edge in enumerate(live.edges):
                    edge.select = selection.edges.item(row)
                for row, face in enumerate(live.faces):
                    face.select = selection.faces.item(row)
            live.select_history.validate()
            live.normal_update()
