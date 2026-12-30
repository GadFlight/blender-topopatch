# SPDX-License-Identifier: CC0-1.0
"""The captured faces and edges around a patch border, with the flows that meet it."""
from dataclasses import dataclass, field
import numpy as np
from .batch_data import FlowEdge, MeshData, integer_list
from .flow_returns import returned
from . import geometry
from . import adaptive_topology as topology


@dataclass(frozen=True)
class Graph:
    """Owned one-ring topology. Each key is the element's source row, which orders faces and ports."""
    points: tuple[topology.Point, ...]
    faces: tuple[tuple[int, ...], ...]
    hidden: tuple[bool, ...]
    face_keys: tuple[int, ...]
    edges: tuple[tuple[int, int], ...]
    edge_keys: tuple[int, ...]
    disk: tuple[tuple[int, ...], ...]
    vertex_keys: tuple[int, ...]
    returns: dict[FlowEdge,FlowEdge] = field(default_factory=dict,compare=False)
    """Where each flow that leaves the ring comes back to it (`flow_returns`)."""

    @classmethod
    def from_region(cls, data: MeshData, ring: tuple[int,...], faces: frozenset[int],
                    positions: dict[int,topology.Point], deadline: float | None) -> 'Graph':
        rows=tuple(dict.fromkeys((*ring,*(v for f in sorted(faces) for v in integer_list(data.corners(f))))))
        graph=cls.from_data(data,rows,deadline)
        return graph.replaced(points=tuple(positions.get(key,p) for key,p in
            zip(graph.vertex_keys,graph.points,strict=True)))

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
            self.vertex_keys if vertex_keys is None else vertex_keys,self.returns)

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
        attached = {key for v in ordered
                    if (key := self.vertex_keys[v]) in vertices}
        if attached:
            raise geometry.PatchProblem('Some vertices inside the patch still touch retained geometry. '
                                        + 'Show Problem Vertices selects those attachments.',attached)
        rows = {v: i for i, v in enumerate(ordered)}
        pairs = {frozenset(self.edges[i]) for i in kept_edges}
        return Graph(tuple(positions.get(key, self.points[v])
                           for v in ordered for key in (self.vertex_keys[v],)),
            tuple(tuple(rows[v] for v in self.faces[i]) for i in kept_faces),
            tuple(self.hidden[i] for i in kept_faces),
            tuple(self.face_keys[i] for i in kept_faces),
            tuple((rows[self.edges[i][0]], rows[self.edges[i][1]]) for i in kept_edges),
            tuple(self.edge_keys[i] for i in kept_edges),
            tuple(tuple(rows[other] for other in self.disk[v]
                        if frozenset((v, other)) in pairs) for v in ordered),
            tuple(self.vertex_keys[v] for v in ordered),self.returns)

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
                  for e in edges), tuple(edges), tuple(rows), tuple(vertices),
            returned(data,frozenset(ring),(),[FlowEdge(v,vertices[n]) for v,row in zip(ring,rows) for n in row]))
        geometry.check_deadline(deadline, 'capturing adaptive neighborhood')
        return result

    def port_returns(self, starts: list[tuple[int,int]]) -> tuple[int | None,...]:
        """The port each port's flow comes back by (`adaptive_topology.Outside.returns`)."""
        def edge(vertex: int, neighbor: int) -> FlowEdge | None:
            if max(vertex,neighbor) >= len(self.vertex_keys):
                return None
            a, b = self.vertex_keys[vertex], self.vertex_keys[neighbor]
            return FlowEdge(a,b)
        edges = [edge(v,other) for v,other in starts]
        numbers = {e:i for i,e in enumerate(edges) if e is not None}
        found = [None if e is None else self.returns.get(e) for e in edges]
        return tuple(None if e is None else numbers.get(e) for e in found)

    def outside(self, ring: tuple[int, ...], deadline: float | None) -> topology.Outside:
        """The kept faces beside `ring` and the edges that leave it, in source order."""
        geometry.check_deadline(deadline, 'indexing the patch border')
        if len(set(ring)) != len(ring) or any(not 0 <= v < len(self.points) for v in ring):
            raise ValueError('Invalid patch border ring')
        indices = {v: i for i, v in enumerate(ring)}
        faces = sorted((i for i, face in enumerate(self.faces) if any(v in indices for v in face)),
                       key=lambda i: self.face_keys[i])
        keys = {frozenset(edge): key for edge, key in zip(self.edges, self.edge_keys, strict=True)}
        rim = {frozenset((a, b)) for a, b in zip(ring, ring[1:]+ring[:1])}
        exterior: dict[int, topology.FlowVertex] = dict(indices)
        for i in faces:
            for v in self.faces[i]:
                if v not in exterior:
                    exterior[v] = topology.Beyond(self.points[v])
        starts = [(v, other, keys[frozenset((v, other))]) for v in ring for other in self.disk[v]
                  if frozenset((v, other)) not in rim]
        for _, other, _ in starts:
            if other not in exterior:
                exterior[other] = topology.Beyond(self.points[other])
        starts.sort(key=lambda row: (indices[row[0]], row[2]))
        return topology.Outside(
            tuple(tuple(exterior[v] for v in self.faces[i]) for i in faces),
            tuple(topology.Port(indices[v], exterior[other]) for v, other, _ in starts),
            self.port_returns([(v,other) for v,other,_ in starts]))
