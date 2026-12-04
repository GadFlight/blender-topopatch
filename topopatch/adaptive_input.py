"""BTR boundary fan facts and virtual local topology for adaptive inference."""
from dataclasses import dataclass
from functools import cached_property
from typing import override
import numpy as np
from mathutils import Vector
from .geometry_core import remaining_seconds
from .batch_data import MeshData, integer_list
from .analysis_engine import (GraphInput, NativeGraph, NativeBoundary, NativeEarPositions,
                              NativeSearchBoundary, NativeGraphContext, NativeClone, NativeRimRows,
                              NativeRimQueue, NativeSurfaceCoordinates,
                              NativeExpansion, NativeDiskInput, NativeDiskGoal,
                              current_engine, using_native)
from . import geometry
from . import adaptive_topology as topology
from . import symmetry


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

    @classmethod
    def from_native(cls, rows: NativeBoundary) -> 'Boundary':
        return cls(tuple(rows[0]), Fans(tuple(rows[1]), tuple(rows[2]), rows[3], rows[4],
            frozenset(frozenset(pair) for pair in rows[5])), topology.Outside(
            dict(rows[6]), tuple(tuple(face) for face in rows[7]),
            tuple(topology.Port(*pair) for pair in rows[8])))


@dataclass(frozen=True)
class RetainedBoundary:
    native: NativeSearchBoundary

    @property
    def count(self) -> int:
        return self.native.count

    @cached_property
    def exported(self) -> Boundary:
        """Materialize only for the supported general path or explicit inspection."""
        return Boundary.from_native(self.native.export())

    @property
    def points(self) -> tuple[topology.Point, ...]:
        return self.exported.points

    @property
    def fans(self) -> Fans:
        return self.exported.fans

    @property
    def outside(self) -> topology.Outside:
        return self.exported.outside


@dataclass(frozen=True,init=False,eq=False)
class Graph:
    """Owned one-ring topology, sufficient for virtual ears and outside-triangle replacement.

    Native index keys preserve face/port ordering. Virtual elements use -1, matching
    newly created BMesh elements before index_update; no native element is retained.
    """
    _captured: GraphInput | None
    _native: NativeGraphContext | None

    def __init__(self, points: tuple[topology.Point,...], faces: tuple[tuple[int,...],...],
                 hidden: tuple[bool,...], face_keys: tuple[int,...],
                 edges: tuple[tuple[int,int],...], edge_keys: tuple[int,...],
                 disk: tuple[tuple[int,...],...], vertex_keys: tuple[int,...]) -> None:
        object.__setattr__(self,'_captured',
            (points,faces,hidden,face_keys,edges,edge_keys,disk,vertex_keys))
        object.__setattr__(self,'_native',None)

    @classmethod
    def _from_native(cls, native: NativeGraphContext) -> 'Graph':
        result = cls((),(),(),(),(),(),(),())
        object.__setattr__(result,'_captured',None)
        object.__setattr__(result,'_native',native)
        return result

    @classmethod
    def constructed(cls, source: NativeDiskInput, goal: 'NativeDiskGoal | None',
                    protected: set[int], deadline: float | None) -> 'Graph':
        with geometry.native_call('preparing the patch graph'):
            return cls._from_native(source.construction_graph(goal,protected,
                remaining_seconds(deadline)))

    @classmethod
    def from_disk(cls, source: NativeDiskInput, positions: dict[int,topology.Point],
                  deadline: float | None) -> 'Graph':
        with geometry.native_call('preparing the patch graph'):
            return cls._from_native(source.graph(positions,
                remaining_seconds(deadline)))

    @classmethod
    def from_region(cls, data: MeshData, ring: tuple[int,...], faces: frozenset[int],
                    positions: dict[int,topology.Point], deadline: float | None) -> 'Graph':
        engine=current_engine() if using_native() else None
        if engine is not None:
            context=data.native_regions(deadline)
            assert context is not None
            with geometry.native_call('preparing the region graph'):
                return cls._from_native(context.region_graph(ring,sorted(faces),positions,
                    remaining_seconds(deadline)))
        rows=tuple(dict.fromkeys((*ring,*(v for f in sorted(faces) for v in integer_list(data.corners(f))))))
        graph=cls.from_data(data,rows,deadline)
        return graph.replaced(points=tuple(positions.get(key,p) for key,p in
            zip(graph.vertex_keys,graph.points,strict=True)))

    @cached_property
    def exported(self) -> GraphInput:
        if self._captured is not None:
            return self._captured
        assert self._native is not None
        rows = self._native.export()
        return (tuple(rows[0]),tuple(tuple(f) for f in rows[1]),tuple(rows[2]),tuple(rows[3]),
                tuple(rows[4]),tuple(rows[5]),tuple(tuple(row) for row in rows[6]),tuple(rows[7]))

    @override
    def __eq__(self, other: object) -> bool:
        return isinstance(other,Graph) and self.exported==other.exported

    @cached_property
    def points(self) -> tuple[topology.Point, ...]:
        if self._native is not None:
            return tuple(self._native.points())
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
        if self._native is not None:
            return tuple(self._native.vertex_keys())
        return self.exported[7]

    def replaced(self, *, points: tuple[topology.Point,...] | None = None,
                 faces: tuple[tuple[int,...],...] | None = None,
                 hidden: tuple[bool,...] | None = None, face_keys: tuple[int,...] | None = None,
                 disk: tuple[tuple[int,...],...] | None = None,
                 edges: tuple[tuple[int,int],...] | None = None,
                 edge_keys: tuple[int,...] | None = None,
                 vertex_keys: tuple[int,...] | None = None) -> 'Graph':
        if self._native is not None and using_native():
            return self._from_native(self._native.changed(
                points=points,faces=faces,hidden=hidden,face_keys=face_keys,edges=edges,
                edge_keys=edge_keys,disk=disk,vertex_keys=vertex_keys))
        return Graph(self.points if points is None else points,
            self.faces if faces is None else faces,self.hidden if hidden is None else hidden,
            self.face_keys if face_keys is None else face_keys,
            self.edges if edges is None else edges,
            self.edge_keys if edge_keys is None else edge_keys,
            self.disk if disk is None else disk,
            self.vertex_keys if vertex_keys is None else vertex_keys)

    def native_ears(self, ring: tuple[int, ...], normal: topology.Point, masks: tuple[int, ...],
                    tolerance: float, deadline: float | None, *,
                    physical: dict[int, topology.Point] | None = None) -> NativeEarPositions | None:
        engine = current_engine() if using_native() else None
        if engine is None:
            return None
        with geometry.native_call('preparing triangle placements'):
            return (engine.EarPositions(self._rows(), ring, normal, masks, tolerance,
                remaining_seconds(deadline), physical) if self._native is None else
                self._native.ears(ring,normal,masks,tolerance,
                    remaining_seconds(deadline),physical))

    def native_clone(self, source: topology.Patch, region: frozenset[int], mask: int,
                     tolerance: float, deadline: float | None) -> NativeClone | None:
        engine = current_engine() if using_native() else None
        if engine is None or self._native is None:
            return None
        with geometry.native_call('planning mirrored patch topology',
                                  reflection=lambda error: symmetry.SymmetryError(str(error))):
            return self._native.reflected_owned(source.owner if source.owner is not None else
                (source.boundary,source.points,source.faces),region,mask,
                tolerance,remaining_seconds(deadline))

    def native_rim(self, ring: tuple[int,...], working_keys: frozenset[int] | None,
                   chart: NativeSurfaceCoordinates | None = None
                   ) -> NativeRimRows | None:
        return (None if self._native is None or not using_native() else
                self._native.rim_rows(ring,working_keys,chart))

    def rim_points(self, ring: tuple[int,...]) -> tuple[topology.Point,...]:
        return (tuple(self._native.rim_points(ring)) if self._native is not None and using_native()
                else tuple(self.points[v] for v in ring))

    def rim_frame(self, ring: tuple[int,...]) -> tuple[bool,Vector]:
        if self._native is not None and using_native():
            circular,normal = self._native.rim_frame(ring)
            return circular,Vector(normal)
        points = [Vector(p) for p in self.rim_points(ring)]
        center = sum(points,Vector())/len(points)
        offsets = [p-center for p in points]
        radii = [p.length for p in offsets]
        normal = sum((a.cross(b) for a,b in zip(offsets,offsets[1:]+offsets[:1])),Vector())
        return max(radii)-min(radii)<max(radii)*1e-5,normal.normalized()

    def grid_corner(self, ring: tuple[int,...], normal: Vector) -> int:
        if self._native is not None and using_native():
            return self._native.grid_corner(ring,(normal.x,normal.y,normal.z))
        points = [Vector(p) for p in self.rim_points(ring)]
        return max((normal.dot((p-points[i-1]).cross(points[(i+1)%len(ring)]-p)),i)
                   for i,p in enumerate(points))[1]

    def point_hints(self, ring: tuple[int,...], deadline: float | None
                    ) -> tuple[tuple[int,int],...] | None:
        if self._native is None or not using_native():
            return None
        with geometry.native_call('preparing symmetry hints'):
            return tuple(self._native.point_hints(ring,
                remaining_seconds(deadline)))

    def concentric(self, ring: tuple[int,...], normal: topology.Point, masks: tuple[int,...],
                   chart: NativeSurfaceCoordinates | None, strength: float, deadline: float | None
                   ) -> tuple[bool,NativeExpansion | None]:
        if self._native is None or not using_native():
            return False,None
        with geometry.native_call('selecting concentric rings'):
            return True,self._native.concentric(ring,normal,masks,chart,strength,
                remaining_seconds(deadline))

    def simple_grid(self, ring: tuple[int,...], normal: topology.Point, masks: tuple[int,...],
                    working_keys: frozenset[int] | None, chart: NativeSurfaceCoordinates | None,
                    strength: float, deadline: float | None, seam_axes: tuple[int, ...] = ()
                    ) -> tuple[bool,NativeExpansion | None]:
        """Rust Simple Fill; `seam_axes` keeps a chartless layout's faces off those planes."""
        if self._native is None or not using_native():
            return False,None
        with geometry.native_call('building Simple Fill'):
            return self._native.simple_grid(ring,normal,masks,working_keys,chart,strength,
                remaining_seconds(deadline),seam_axes)

    def native_rim_queue(
            self, ring: tuple[int,...], working_keys: frozenset[int] | None,
            hints: tuple[tuple[int,int],...], chart: NativeSurfaceCoordinates | None,
            strength: float, seconds: float | None, relax: bool) -> NativeRimQueue | None:
        return (None if self._native is None or not using_native() else
                self._native.rim_queue(ring,working_keys,hints,chart,strength,seconds,relax))

    def _rows(self) -> GraphInput:
        return self.exported

    def native_append(self, ring: tuple[int,...], layout: topology.Patch,
                      deadline: float | None) -> tuple['Graph',tuple[int,...]] | None:
        if self._native is None or not using_native():
            return None
        with geometry.native_call('appending a replacement layout'):
            graph,rows = self._native.append(ring,layout.points,layout.faces,
                remaining_seconds(deadline))
        return self._from_native(graph),tuple(rows)

    def concentric_grid(self, ring: tuple[int,...], normal: topology.Point,
                        masks: tuple[int,...], working_keys: frozenset[int] | None,
                        hints: tuple[tuple[int,int],...], chart: NativeSurfaceCoordinates | None,
                        strength: float, deadline: float | None,
                        seam_axes: tuple[int, ...] = ()) -> tuple[bool,NativeExpansion | None]:
        engine = current_engine() if using_native() else None
        if engine is None or self._native is None:
            return False,None
        with geometry.native_call('building Concentric Grid', retry=True):
            return self._native.concentric_grid(ring,normal,masks,symmetry.MIRROR_DISTANCE,
                working_keys,hints,chart,strength,
                remaining_seconds(deadline),seam_axes)

    def circle_grid(self, queue: NativeRimQueue, ring: tuple[int,...], masks: tuple[int,...],
                    circular: bool, width: int | None) -> tuple[bool,NativeExpansion | None]:
        return (queue.circle_grid(self._rows(),ring,masks,symmetry.MIRROR_DISTANCE,circular,width)
                if self._native is None else queue.circle_grid_retained(
                    self._native,ring,masks,symmetry.MIRROR_DISTANCE,circular,width))

    def native_circularize(self, ring: tuple[int,...], layout: topology.Patch,
                           seconds: float | None) -> list[list[float]] | None:
        return (None if self._native is None or not using_native() else
                self._native.circularize(ring,layout.points,layout.faces,seconds))

    @classmethod
    def _from_rows(cls, rows: NativeGraph) -> 'Graph':
        return cls(tuple(rows[0]), tuple(tuple(f) for f in rows[1]), tuple(rows[2]),
                   tuple(rows[3]), tuple(rows[4]), tuple(rows[5]),
                   tuple(tuple(row) for row in rows[6]), tuple(rows[7]))

    def prepared(self, count: int, faces: set[int], edges: set[int], vertices: set[int],
                 positions: dict[int, topology.Point],
                 chart: NativeSurfaceCoordinates | None = None) -> 'Graph':
        """Describe the post-removal neighborhood without deleting native geometry.

        Removal IDs and coordinate overrides name the captured source phase. Preserve
        captured disk order and reconstruct local row order after removal. Source IDs
        remain stable so coordinate-domain ownership survives the transformation.
        """
        engine = current_engine() if using_native() else None
        if chart is not None and (engine is None or self._native is None):
            keys,points,_ = chart.coordinates()
            positions = positions | dict(zip(keys,points,strict=True))
        if engine is not None:
            try:
                return (self._from_native(
                    self._native.prepared(count,(faces,edges,vertices),positions,chart))
                        if self._native is not None else self._from_rows(
                            engine.graph_prepared(
                                self._rows(),count,(faces,edges,vertices),positions)))
            except engine.SolveError as error:
                raise geometry.CircleRetry(str(error)) from error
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
        if any(self.vertex_keys[v] in vertices for v in ordered):
            raise ValueError('A removed patch vertex still has exterior attachments')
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
        native = data.native_input()
        if native is not None:
            with geometry.native_call('capturing adaptive neighborhood'):
                captured = native.adaptive_context(ring, source.flags['.hide_poly'].view(np.uint8),
                    remaining_seconds(deadline))
            result = cls._from_native(captured)
            geometry.check_deadline(deadline, 'capturing adaptive neighborhood')
            return result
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
        engine = current_engine() if using_native() else None
        if engine is not None:
            return self._from_rows(
                engine.graph_with_face(self._rows(), face, remove_face, remove_edge)) if (
                    self._native is None) else self._from_native(
                        self._native.with_face(face,remove_face,remove_edge))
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

    def retained_boundary(self, ring: tuple[int, ...], deadline: float | None
                          ) -> Boundary | RetainedBoundary:
        if any(v<0 for v in ring) or len(set(ring))!=len(ring):
            raise ValueError('Invalid adaptive boundary ring')
        engine = current_engine() if using_native() else None
        if engine is None:
            return self.boundary(ring,deadline)
        with geometry.native_call('retaining the adaptive boundary'):
            native = (engine.retained_boundary((self.points,self.faces,self.hidden,self.face_keys,
                self.edges,self.edge_keys,self.disk),ring,
                remaining_seconds(deadline)) if self._native is None else
                self._native.boundary(ring,remaining_seconds(deadline)))
        return RetainedBoundary(native)

    def boundary(self, ring: tuple[int, ...], deadline: float | None, *,
                 physical: dict[int,topology.Point] | None = None) -> Boundary:
        geometry.check_deadline(deadline, 'indexing the owned adaptive boundary')
        if any(v<0 for v in ring) or len(set(ring))!=len(ring):
            raise ValueError('Invalid adaptive boundary ring')
        if self._native is not None and using_native():
            with geometry.native_call('indexing the owned adaptive boundary'):
                rows = self._native.boundary_rows(ring,
                    remaining_seconds(deadline),physical)
            return Boundary.from_native(rows)
        if len(set(ring)) != len(ring) or any(not 0 <= v < len(self.points) for v in ring):
            raise ValueError('Invalid adaptive boundary ring')
        engine = current_engine() if using_native() else None
        if engine is not None:
            with geometry.native_call('indexing the owned adaptive boundary'):
                rows = engine.adaptive_boundary((self.points, self.faces, self.hidden,
                                                 self.face_keys, self.edges, self.edge_keys,
                                                 self.disk), ring,
                    remaining_seconds(deadline), **(
                        {} if physical is None else dict(physical=physical)))
            result = Boundary.from_native(rows)
            geometry.check_deadline(deadline, 'indexing the owned adaptive boundary')
            return result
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
        # New/prepared edges can share index -1. Stable native port sorting then depends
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
            {i: (physical or {}).get(v,self.points[v]) for v,
             i in outside_indices.items() if i < 0},
            tuple(tuple(outside_indices[v] for v in self.faces[i]) for i in faces),
            tuple(topology.Port(indices[v], outside_indices[other]) for v, other, _ in starts))
        return Boundary(tuple(self.points[v] for v in ring),
                        Fans(counts, valences, eligible, open_rim, chords), outside)
