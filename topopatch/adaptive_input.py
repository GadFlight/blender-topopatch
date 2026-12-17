# SPDX-License-Identifier: CC0-1.0
"""BTR boundary fan facts and virtual local topology for adaptive inference."""
from dataclasses import dataclass
from functools import cached_property
from typing import override
import numpy as np
from mathutils import Vector
from .batch_data import MeshData, integer_list
from . import geometry
from . import adaptive_topology as topology

type GraphInput = tuple[tuple[topology.Point, ...], tuple[tuple[int, ...], ...], tuple[bool, ...],
                        tuple[int, ...], tuple[tuple[int, int], ...], tuple[int, ...],
                        tuple[tuple[int, ...], ...], tuple[int, ...]]


@dataclass(frozen=True)
class Fans:
    counts: tuple[int, ...]
    valences: tuple[int, ...]
    eligible: bool
    open_rim: bool
    chords: frozenset[frozenset[int]]


@dataclass(frozen=True)
class Boundary:
    points: tuple[topology.Point, ...]
    fans: Fans
    outside: topology.Outside

    @property
    def count(self) -> int:
        return len(self.points)


@dataclass(frozen=True,init=False,eq=False)
class Graph:
    """Owned one-ring topology, sufficient for virtual ears and outside-triangle replacement.

    Source index keys preserve face/port ordering. Virtual elements use -1, matching
    newly created BMesh elements before index_update; no BMesh element is retained.
    """
    exported: GraphInput

    def __init__(self, points: tuple[topology.Point,...], faces: tuple[tuple[int,...],...],
                 hidden: tuple[bool,...], face_keys: tuple[int,...],
                 edges: tuple[tuple[int,int],...], edge_keys: tuple[int,...],
                 disk: tuple[tuple[int,...],...], vertex_keys: tuple[int,...]) -> None:
        object.__setattr__(self,'exported',
            (points,faces,hidden,face_keys,edges,edge_keys,disk,vertex_keys))

    @classmethod
    def from_region(cls, data: MeshData, ring: tuple[int,...], faces: frozenset[int],
                    positions: dict[int,topology.Point], deadline: float | None) -> 'Graph':
        rows=tuple(dict.fromkeys((*ring,*(v for f in sorted(faces) for v in integer_list(data.corners(f))))))
        graph=cls.from_data(data,rows,deadline)
        return graph.replaced(points=tuple(positions.get(key,p) for key,p in
            zip(graph.vertex_keys,graph.points,strict=True)))

    @override
    def __eq__(self, other: object) -> bool:
        return isinstance(other,Graph) and self.exported==other.exported

    @cached_property
    def points(self) -> tuple[topology.Point, ...]:
        return self.exported[0]

    @cached_property
    def faces(self) -> tuple[tuple[int, ...], ...]:
        return self.exported[1]

    @cached_property
    def hidden(self) -> tuple[bool, ...]:
        return self.exported[2]

    @cached_property
    def face_keys(self) -> tuple[int, ...]:
        return self.exported[3]

    @cached_property
    def edges(self) -> tuple[tuple[int, int], ...]:
        return self.exported[4]

    @cached_property
    def edge_keys(self) -> tuple[int, ...]:
        return self.exported[5]

    @cached_property
    def disk(self) -> tuple[tuple[int, ...], ...]:
        return self.exported[6]

    @cached_property
    def vertex_keys(self) -> tuple[int, ...]:
        return self.exported[7]

    def replaced(self, *, points: tuple[topology.Point,...] | None = None,
                 faces: tuple[tuple[int,...],...] | None = None,
                 hidden: tuple[bool,...] | None = None, face_keys: tuple[int,...] | None = None,
                 disk: tuple[tuple[int,...],...] | None = None,
                 edges: tuple[tuple[int,int],...] | None = None,
                 edge_keys: tuple[int,...] | None = None,
                 vertex_keys: tuple[int,...] | None = None) -> 'Graph':
        return Graph(self.points if points is None else points,
            self.faces if faces is None else faces,self.hidden if hidden is None else hidden,
            self.face_keys if face_keys is None else face_keys,
            self.edges if edges is None else edges,
            self.edge_keys if edge_keys is None else edge_keys,
            self.disk if disk is None else disk,
            self.vertex_keys if vertex_keys is None else vertex_keys)

    def rim_points(self, ring: tuple[int,...]) -> tuple[topology.Point,...]:
        return tuple(self.points[v] for v in ring)

    def rim_frame(self, ring: tuple[int,...]) -> tuple[bool,Vector]:
        points = [Vector(p) for p in self.rim_points(ring)]
        center = sum(points,Vector())/len(points)
        offsets = [p-center for p in points]
        radii = [p.length for p in offsets]
        normal = sum((a.cross(b) for a,b in zip(offsets,offsets[1:]+offsets[:1])),Vector())
        return max(radii)-min(radii)<max(radii)*1e-5,normal.normalized()

    def grid_corner(self, ring: tuple[int,...], normal: Vector) -> int:
        points = [Vector(p) for p in self.rim_points(ring)]
        return max((normal.dot((p-points[i-1]).cross(points[(i+1)%len(ring)]-p)),i)
                   for i,p in enumerate(points))[1]

    def prepared(self, count: int, faces: set[int], edges: set[int], vertices: set[int],
                 positions: dict[int, topology.Point]) -> 'Graph':
        """Describe the post-removal neighborhood without deleting source geometry.

        Removal IDs and coordinate overrides name the captured source phase. Preserve
        captured disk order and reconstruct local row order after removal. Source IDs
        remain stable so coordinate-domain ownership survives the transformation.
        """
        kept_faces = [i for i, key in enumerate(self.face_keys) if key not in faces]
        kept_edges = [i for i, key in enumerate(self.edge_keys) if key not in edges]
        removed = {frozenset(edge) for edge,
                   key in zip(self.edges, self.edge_keys, strict=True) if key in edges}
        if any(frozenset((a, b)) in removed for i in kept_faces for a,
               b in zip(self.faces[i], self.faces[i][1:]+self.faces[i][:1])):
            raise geometry.CircleRetry('Edges inside this patch also belong to faces outside it. '
                + 'Replacing them would remove part of the other surface.')
        ordered = list(dict.fromkeys([*range(count),
                                      *(v for i in kept_faces for v in self.faces[i]),
                                      *(v for i in kept_edges for v in self.edges[i])]))
        attached = {self.vertex_keys[v] for v in ordered if self.vertex_keys[v] in vertices}
        if attached:
            raise geometry.PatchProblem('Some vertices inside the patch still touch retained geometry. '
                                        + 'Show Problem Vertices selects those attachments.',attached)
        rows = {v: i for i, v in enumerate(ordered)}
        pairs = {frozenset(self.edges[i]) for i in kept_edges}
        return Graph(tuple(positions.get(self.vertex_keys[v], self.points[v]) for v in ordered),
            tuple(tuple(rows[v] for v in self.faces[i]) for i in kept_faces),
            tuple(self.hidden[i] for i in kept_faces),
            tuple(self.face_keys[i] for i in kept_faces),
            tuple((rows[self.edges[i][0]], rows[self.edges[i][1]]) for i in kept_edges),
            tuple(self.edge_keys[i] for i in kept_edges),
            tuple(tuple(rows[other] for other in self.disk[v]
                        if frozenset((v, other)) in pairs) for v in ordered),
            tuple(self.vertex_keys[v] for v in ordered))

    @classmethod
    def from_data(cls, data: MeshData, ring: tuple[int, ...], deadline: float | None) -> 'Graph':
        """Build the one-ring graph from owned topology in stable source-edge order."""
        geometry.check_deadline(deadline, 'capturing adaptive neighborhood')
        source = data.source
        if len(set(ring)) != len(ring) or any(not 0 <= v < len(source.positions) for v in ring):
            raise ValueError('Invalid adaptive neighborhood ring')
        data.index()
        faces = integer_list(data.affected(np.array(ring, dtype=np.int32)))
        edges = sorted({edge for face in faces for edge in integer_list(data.face_edges(face))}
                       | {edge for v in ring for edge in integer_list(data.vertex_edges.at(v))})
        vertices = list(dict.fromkeys([
            *ring, *(v for face in faces for v in integer_list(data.corners(face))),
            *(source.edges.item(edge, end) for edge in edges for end in (0, 1))]))
        indices = {v: i for i, v in enumerate(vertices)}
        included = set(edges)
        rows: list[tuple[int, ...]] = []
        for v in vertices:
            adjacent = integer_list(data.vertex_edges.at(v))
            ordered = adjacent
            rows.append(tuple(indices[source.edges.item(e, 1)
                if source.edges.item(e, 0) == v else source.edges.item(e, 0)]
                for e in ordered if e in included))
        result = cls(tuple((source.positions.item(v, 0), source.positions.item(v, 1),
                            source.positions.item(v, 2)) for v in vertices),
            tuple(tuple(indices[v] for v in integer_list(data.corners(face))) for face in faces),
            tuple(bool(source.flags['.hide_poly'].item(f)) for f in faces), tuple(faces),
            tuple((indices[source.edges.item(e, 0)], indices[source.edges.item(e, 1)])
                  for e in edges), tuple(edges), tuple(rows), tuple(vertices))
        geometry.check_deadline(deadline, 'capturing adaptive neighborhood')
        return result

    def with_face(self, face: tuple[int, ...], *, remove_face: int | None = None,
                  remove_edge: frozenset[int] | None = None) -> 'Graph':
        faces = [i for i in range(len(self.faces)) if i != remove_face]
        edges = [
            (edge, key) for edge,
            key in zip(self.edges, self.edge_keys, strict=True) if frozenset(edge) != remove_edge]
        existing = {frozenset(edge) for edge, _ in edges}
        disk = [[other for other in row if frozenset((i, other)) != remove_edge] for i,
                row in enumerate(self.disk)]
        disk.extend([] for _ in range(len(self.points)-len(disk)))
        for a, b in zip(face[-1:]+face[:-1], face):
            if frozenset((a, b)) not in existing:
                edges.append(((a, b), -1))
                existing.add(frozenset((a, b)))
                disk[a].append(b)
                disk[b].append(a)
        return self.replaced(faces=tuple(self.faces[i] for i in faces)+(face,),
                       hidden=tuple(self.hidden[i] for i in faces)+(False,),
                       face_keys=tuple(self.face_keys[i] for i in faces)+(-1,),
                       edges=tuple(edge for edge, _ in edges),
                       edge_keys=tuple(key for _, key in edges),
                       disk=tuple(tuple(row) for row in disk),
                       vertex_keys=self.vertex_keys+(-1,)*(len(self.points)-len(self.vertex_keys)))

    def boundary(self, ring: tuple[int, ...], deadline: float | None) -> Boundary:
        geometry.check_deadline(deadline, 'indexing the owned adaptive boundary')
        if any(v<0 for v in ring) or len(set(ring))!=len(ring):
            raise ValueError('Invalid adaptive boundary ring')
        if len(set(ring)) != len(ring) or any(not 0 <= v < len(self.points) for v in ring):
            raise ValueError('Invalid adaptive boundary ring')
        indices = {v: i for i, v in enumerate(ring)}
        faces = sorted((i for i, face in enumerate(self.faces) if any(v in indices for v in face)),
                       key=lambda i: self.face_keys[i])
        incident: dict[int, list[int]] = {v: [] for v in ring}
        edge_faces: dict[frozenset[int], int] = {}
        for i in faces:
            face = self.faces[i]
            for v in face:
                if v in incident:
                    incident[v].append(i)
            for a, b in zip(face, face[1:]+face[:1]):
                edge = frozenset((a, b))
                edge_faces[edge] = edge_faces.get(edge, 0)+1
        keys = {frozenset(edge): key for edge, key in zip(self.edges, self.edge_keys, strict=True)}
        # New/prepared edges can share index -1. Stable port sorting then depends
        # on disk order, not global edge order. Preserve it through virtual construction.
        linked = {v: [(other, keys[frozenset((v, other))]) for other in self.disk[v]] for v in ring}
        count = len(ring)
        rim = {frozenset((a, b)) for a, b in zip(ring, ring[1:]+ring[:1])}
        counts = tuple(len(incident[v]) for v in ring)
        valences = tuple(len(linked[v]) for v in ring)
        eligible = all(1 <= len(incident[v]) <= 3 and len(linked[v]) == len(incident[v])+1
            and all(len(self.faces[i]) == 4 and not self.hidden[i] for i in incident[v])
            and all(1 <= edge_faces.get(frozenset((v, other)), 0) <= 2 for other, _ in linked[v])
            for v in ring)
        open_rim = all(edge_faces.get(edge, 0) == 1 for edge in rim)
        chords = frozenset(frozenset((i, indices[other])) for v, i in indices.items() for other,
                           _ in linked[v] if other in indices and frozenset((v, other)) not in rim)
        outside_indices = dict(indices)
        for i in faces:
            for v in self.faces[i]:
                if v not in outside_indices:
                    outside_indices[v] = count-len(outside_indices)-1
        starts = [(v, other, key) for v in ring for other,
                  key in linked[v] if frozenset((v, other)) not in rim]
        for _, other, _ in starts:
            if other not in outside_indices:
                outside_indices[other] = count-len(outside_indices)-1
        starts.sort(key=lambda row: (indices[row[0]], row[2]))
        outside = topology.Outside(
            {i: self.points[v] for v,
             i in outside_indices.items() if i < 0},
            tuple(tuple(outside_indices[v] for v in self.faces[i]) for i in faces),
            tuple(topology.Port(indices[v], outside_indices[other]) for v, other, _ in starts))
        return Boundary(tuple(self.points[v] for v in ring),
                        Fans(counts, valences, eligible, open_rim, chords), outside)
