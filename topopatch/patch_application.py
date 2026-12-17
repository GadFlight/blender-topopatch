# SPDX-License-Identifier: CC0-1.0
"""Apply completed owned region edits; no layout or deformation decisions live here."""
from dataclasses import dataclass
from bmesh.types import BMesh, BMFace, BMVert, BMEdge
from .adaptive_topology import Patch, Point
from .attributes import Donor, prepared_attributes, install_attributes
from .recovery_mesh import MeshState
from . import adaptive_grid


@dataclass
class Bindings:
    """Publication-local source identities, stable across sequential native removals."""
    vertices: dict[int, BMVert]
    edges: dict[int, BMEdge]
    faces: dict[int, BMFace]

    @classmethod
    def capture(cls, bm: BMesh, records: tuple['Region', ...], vertices: set[int],
                edges: set[int], faces: set[int]) -> 'Bindings':
        for record in records:
            vertices.update(record.coordinates if record.layout is None else record.ring)
            vertices.update(record.vertices)
            edges.update(record.edges)
            edges.update(row for row, _ in record.counts)
            faces.update(record.faces)
        for elements in (bm.verts,bm.edges,bm.faces):
            elements.ensure_lookup_table()
        return cls({row:bm.verts[row] for row in vertices},
                   {row:bm.edges[row] for row in edges},
                   {row:bm.faces[row] for row in faces})


@dataclass
class Region:
    ring: tuple[int, ...]
    faces: tuple[int, ...]
    edges: tuple[int, ...]
    vertices: tuple[int, ...]
    counts: tuple[tuple[int, int], ...]
    coordinates: dict[int, Point]
    layout: Patch | None = None
    relaxed: Patch | None = None
    donor: Donor | None = None
    prepared: MeshState | None = None

    materials: tuple[int,...] | None = None

    def prepare(self) -> None:
        if self.layout is not None and self.prepared is None:
            assert self.donor is not None
            self.prepared = prepared_attributes(self.donor, self.layout.points,
                                                self.layout.faces, self.layout.boundary, self.materials)

    def free(self) -> None:
        if self.prepared is not None:
            self.prepared.free()
            self.prepared = None
        if self.donor is not None:
            self.donor.free()
            self.donor = None

    def apply(self, bm: BMesh, bindings: Bindings | None = None
              ) -> tuple[list[BMFace], list[BMVert]]:
        source = Bindings.capture(bm,(self,),set(),set(),set()) if bindings is None else bindings
        self.prepare()
        if self.layout is None:
            for row, point in self.coordinates.items():
                source.vertices[row].co = point
            if bindings is None:
                bm.normal_update()
            return [source.faces[i] for i in self.faces], []
        ring = [source.vertices[i] for i in self.ring]
        counts = [(source.edges[i], count) for i, count in self.counts]
        faces = [source.faces[i] for i in self.faces]
        edges = [source.edges[i] for i in self.edges]
        vertices = [source.vertices[i] for i in self.vertices]
        for face in faces:
            bm.faces.remove(face)
        for edge in edges:
            bm.edges.remove(edge)
        for vertex in vertices:
            bm.verts.remove(vertex)
        for vertex, point in zip(ring, self.layout.points[:len(ring)], strict=True):
            vertex.co = point
        installed, made = adaptive_grid.install_geometry(bm, ring, self.layout)
        assert self.prepared is not None
        install_attributes(bm, self.prepared, installed, made, len(ring))
        new = installed[len(ring):]
        if self.relaxed is not None:
            for vertex, point in zip(installed, self.relaxed.points, strict=True):
                vertex.co = point
        # Publication passes shared bindings and updates normals once after every record.
        if bindings is None:
            bm.normal_update()
        if any(len(edge.link_faces) != count for edge, count in counts):
            raise ValueError('Publication left a gap or an extra face along the patch join')
        return made, new
