# SPDX-License-Identifier: CC0-1.0
"""Apply completed owned region edits; no layout or deformation decisions live here."""
from dataclasses import dataclass
from bmesh.types import BMesh, BMFace, BMVert, BMEdge
from .fill_score import LevelCost
from .adaptive_topology import Patch, Point
from .attributes import Donor, prepared_attributes, install_attributes
from .recovery_mesh import MeshState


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
            edges.update(record.counts)
            faces.update(record.faces)
        for elements in (bm.verts,bm.edges,bm.faces):
            elements.ensure_lookup_table()
        return cls({row:bm.verts[row] for row in vertices},
                   {row:bm.edges[row] for row in edges},
                   {row:bm.faces[row] for row in faces})


@dataclass(frozen=True)
class Applied:
    """The faces a published record made (or kept) and the vertices it created."""
    faces: list[BMFace]
    vertices: list[BMVert]


@dataclass
class Region:
    ring: tuple[int, ...]
    faces: tuple[int, ...]
    edges: tuple[int, ...]
    vertices: tuple[int, ...]
    # Rim edge row -> the number of faces it must have after publication.
    counts: dict[int, int]
    coordinates: dict[int, Point]
    layout: Patch | None = None
    donor: Donor | None = None
    prepared: MeshState | None = None

    materials: tuple[int,...] | None = None
    # One set of rows fills several materials; each can still be refilled by itself.
    shared_rows: bool = False
    # A band fill's cost beside those of other coarseness levels, when it was scored.
    level: LevelCost | None = None
    # The row spacing of a band's coarseness level.
    spacing: int = 1

    def prepare(self, points: tuple[Point, ...]) -> None:
        """Sample the attributes at `points`, where publication puts the layout's vertices.
        Relaxing and unfolding move them along the source after the layout is made."""
        if self.layout is not None and self.prepared is None:
            assert self.donor is not None
            self.prepared = prepared_attributes(self.donor, points, self.layout.faces,
                                                self.layout.boundary, self.materials)

    def free(self) -> None:
        if self.prepared is not None:
            self.prepared.free()
            self.prepared = None
        if self.donor is not None:
            self.donor.free()
            self.donor = None

    def apply(self, bm: BMesh, bindings: Bindings | None = None) -> 'Applied':
        source = Bindings.capture(bm,(self,),set(),set(),set()) if bindings is None else bindings
        if self.layout is not None:
            self.prepare(self.layout.points)
        if self.layout is None:
            for row, point in self.coordinates.items():
                source.vertices[row].co = point
            if bindings is None:
                bm.normal_update()
            return Applied([source.faces[i] for i in self.faces], [])
        ring = [source.vertices[i] for i in self.ring]
        counts = {source.edges[i]: count for i, count in self.counts.items()}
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
        # The ring, then the created interior vertices, in layout row order.
        installed = ring+[bm.verts.new(point) for point in self.layout.points[len(ring):]]
        made = [bm.faces.new([installed[i] for i in face]) for face in self.layout.faces]
        assert self.prepared is not None
        install_attributes(bm, self.prepared, installed, made, len(ring))
        new = installed[len(ring):]
        # Publication passes shared bindings and updates normals once after every record.
        if bindings is None:
            bm.normal_update()
        if any(len(edge.link_faces) != count for edge, count in counts.items()):
            raise ValueError('Publication left a gap or an extra face along the patch join')
        return Applied(made, new)
