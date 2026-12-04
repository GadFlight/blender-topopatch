"""Owned topology publications and retained results derived from one captured input."""
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
import numpy as np
from bmesh.types import BMesh, BMVert, BMFace, BMEdge
from mathutils import Vector
from .batch_arrays import Flags, Floats, FloatVector, Integers, frozen, integer_list
from .batch_data import MeshData
from .batch_splice import Edit, Phase, compose
from .mesh_snapshot import Snapshot
from .patch_application import Bindings, Region
from .recovery_mesh import Buffer, DomainRows, MeshState, StatePart


@dataclass
class Published:
    vertices: list[BMVert]
    faces: list[BMFace]
    created: list[BMFace]
    seed: int | None


def element_at[T](row: int, originals: Integers, source: Mapping[int,T],
                  created: Sequence[T], kept: int) -> T:
    return source[originals.item(row)] if row < kept else created[row-kept]


def canonical_row[T](element: T, originals: Integers, source: dict[int,T],
                     created: list[T], kept: int) -> int:
    if element in created:
        return kept+created.index(element)
    original = next((row for row, bound in source.items() if element == bound), -1)
    row = int(np.searchsorted(originals[:kept], original))
    if row >= kept or originals.item(row) != original:
        raise ValueError('Publication retained an element outside the validated topology plan')
    return row


@dataclass
class Publication:
    source: MeshState
    phase: Phase
    snapshot: Snapshot
    records: tuple[Region, ...]
    selected: tuple[bool, ...]
    originals: DomainRows
    _state: MeshState | None
    seed: tuple[int, int, int] | None = None
    keep_history: bool = False
    canonical_only: bool = False
    history: tuple[tuple[type[BMVert] | type[BMEdge] | type[BMFace], int], ...] | None = None
    active_face: int | None = None

    @classmethod
    def create(cls, source: MeshState, data: MeshData, records: tuple[Region, ...],
               selected: tuple[bool, ...], *,
               initial: dict[int, Vector] | None = None, phase: Phase | None = None,
               positions: dict[int, Vector] | None = None,
               seed: tuple[int, int, int] | None = None, keep_history: bool = False,
               canonical_only: bool = False) -> 'Publication':
        if phase is None:
            edits = tuple(Edit(record.ring, record.faces, record.edges, record.vertices,
                record.relaxed or record.layout, chosen)
                for record, chosen in zip(records, selected, strict=True)
                if record.layout is not None)
            phase = compose(data, edits, None if initial is None else
                            {row: (point.x, point.y, point.z) for row, point in initial.items()})
        if positions:
            phase = replace(phase,data=phase.data.updated(
                {row:(point.x,point.y,point.z) for row,point in positions.items()}))
        snapshot = phase.data.source
        old = data.source
        keep_edges = np.ones(len(old.edges), dtype=np.bool_)
        keep_faces = np.ones(len(old.face_offsets)-1, dtype=np.bool_)
        for record in records:
            keep_edges[list(record.edges)] = False
            keep_faces[list(record.faces)] = False
        def surviving(keep: np.ndarray[tuple[int, ...], np.dtype[np.bool_]], count: int) -> Integers:
            rows = np.flatnonzero(keep).astype(np.int32)
            return frozen(np.concatenate((rows, np.full(count-len(rows), -1, dtype=np.int32))))
        originals = DomainRows(phase.originals,
            surviving(keep_edges, len(snapshot.edges)),
            surviving(np.repeat(keep_faces, np.diff(old.face_offsets)),
                      len(snapshot.corner_vertices)),
            surviving(keep_faces, len(snapshot.face_offsets)-1))
        return cls(source.clone(),phase,snapshot,records,selected,originals,None,
                   seed,keep_history,canonical_only)

    def crosses_plane(self, axes: tuple[bool,bool,bool], tolerance: float) -> bool:
        """Check every appended face, including unselected mirror copies, at its final positions."""
        count = sum(map(len,self.phase.created_faces))
        if not count:
            return False
        # Composition appends replacement faces after the surviving source faces.
        offsets = self.snapshot.face_offsets[-count-1:-1]
        first: int = offsets.item(0)
        vertices = self.snapshot.corner_vertices[first:]
        starts = offsets-first
        for axis,enabled in enumerate(axes):
            if enabled:
                values: FloatVector = np.take(self.snapshot.positions[:,axis],vertices)
                if np.any((np.minimum.reduceat(values,starts) < -tolerance)
                          & (np.maximum.reduceat(values,starts) > tolerance)):
                    return True
        return False

    @property
    def state(self) -> MeshState:
        if self._state is None:
            self.prepare_state()
        assert self._state is not None
        return self._state

    def prepare_state(self) -> None:
        """Interpolate attributes only for a result requested by publication or recovery."""
        source,phase,snapshot,records,originals=(self.source,self.phase,self.snapshot,
                                               self.records,self.originals)
        for record in records:
            record.prepare()
        edge_count=int(np.count_nonzero(originals.edge>=0))
        added_edges = {frozenset((snapshot.edges.item(row, 0), snapshot.edges.item(row, 1))): row
                       for row in range(edge_count, len(snapshot.edges))}
        parts: list[StatePart] = []
        for i, record in enumerate(records):
            state = record.prepared
            assert state is not None and record.layout is not None
            geometry = state.geometry()
            vertices = np.array([phase.vertex_rows.item(row) for row in record.ring]
                                 + list(phase.created_vertices[i]), dtype=np.int32)
            point_rows = vertices.copy()
            point_rows[:len(record.ring)] = -1
            edges = np.array([added_edges.get(frozenset((vertices.item(geometry.edges.item(row, 0)),
                vertices.item(geometry.edges.item(row, 1)))), -1) for row in range(len(geometry.edges))], dtype=np.int32)
            faces = np.array(phase.created_faces[i], dtype=np.int32)
            corners = np.concatenate([np.arange(snapshot.face_offsets.item(face),
                snapshot.face_offsets.item(face+1), dtype=np.int32) for face in integer_list(faces)])
            parts.append(StatePart(state, DomainRows(frozen(point_rows), frozen(edges),
                                                     frozen(corners), frozen(faces))))
        self._state=MeshState.derived(source,snapshot,originals,tuple(parts))
        if self.history is not None:
            self._state.history = self.history
            self._state.active_face = self.active_face

    def clone(self) -> 'Publication':
        records = tuple(replace(record, coordinates=dict(record.coordinates),
            donor=None if record.prepared is not None or record.donor is None else record.donor.clone(),
            prepared=None if record.prepared is None else record.prepared.clone())
            for record in self.records)
        return replace(self, source=self.source.clone(), records=records,
                       _state=None if self._state is None else self._state.clone())

    def positioned(self, points: Floats, *, data: MeshData | None = None) -> 'Publication':
        result = self.clone()
        if data is None:
            data = self.phase.data.positioned(points)
        elif (data.source.positions is not points or data.source.edges is not self.phase.data.source.edges
              or data.source.face_offsets is not self.phase.data.source.face_offsets):
            raise ValueError('Positioned publication does not belong to its topology phase')
        result.phase = replace(self.phase,data=data)
        result.snapshot = data.source
        if result._state is not None:
            result._state.layers = tuple(replace(layer, values=Buffer.pack(points.reshape(-1)))
                if layer.name == 'position' and layer.domain == 'POINT' else layer
                for layer in result._state.layers)
        return result

    def fits(self, live: BMesh) -> bool:
        """Whether the live mesh still has the element counts this publication was planned on."""
        return (len(live.verts), len(live.edges), len(live.faces)) == (
            self.source.counts[0], self.source.counts[1], self.source.counts[3])

    def apply(self, live: BMesh) -> Published:
        if not self.fits(live):
            raise ValueError('Publication input no longer matches its captured topology')
        for record in self.records:
            record.prepare()
        for elements in (live.verts, live.edges, live.faces):
            elements.index_update()
        vertex_count = len(self.snapshot.positions)
        edge_count = len(self.snapshot.edges)
        face_count = len(self.snapshot.face_offsets)-1
        kept_vertices = len(live.verts)-sum(len(record.vertices) for record in self.records)
        kept_edges = len(live.edges)-sum(len(record.edges) for record in self.records)
        kept_faces = len(live.faces)-sum(len(record.faces) for record in self.records)
        prior = self.source.geometry()
        differences: Flags = np.not_equal(self.snapshot.positions[:kept_vertices],
            prior.positions[self.originals.point[:kept_vertices]])
        changed = integer_list(np.flatnonzero(differences.any(axis=1)).astype(np.int32))
        point_rows = {self.originals.point.item(row) for row in changed}
        edge_rows: set[int] = set()
        face_rows: set[int] = set()
        for row in range(kept_edges,edge_count):
            for column in (0,1):
                vertex = self.snapshot.edges.item(row,column)
                if vertex < kept_vertices:
                    point_rows.add(self.originals.point.item(vertex))
        if self.keep_history:
            for kind,row in self.source.history:
                (point_rows if kind is BMVert else edge_rows if kind is BMEdge else face_rows).add(row)
        if (active := live.faces.active) is not None:
            face_rows.add(active.index)
        seed_edge: int | None = None
        if self.seed is not None:
            vertex,neighbor,face = self.seed
            point_rows.update(self.originals.point.item(row) for row in (vertex,neighbor)
                              if row < kept_vertices)
            if face < kept_faces:
                face_rows.add(self.originals.face.item(face))
            if 'EDGE' in self.source.mode:
                endpoints = self.snapshot.edges
                a,b = endpoints[:,0],endpoints[:,1]
                forward = np.equal(a,vertex)&np.equal(b,neighbor)
                backward = np.equal(a,neighbor)&np.equal(b,vertex)
                matching = np.flatnonzero(np.logical_or(forward,backward))
                if len(matching) != 1:
                    raise ValueError('Publication omitted the planned selection edge')
                seed_edge = matching.item(0)
                if seed_edge < kept_edges:
                    edge_rows.add(self.originals.edge.item(seed_edge))
        flag_changes: dict[str,list[int]] = {}
        for suffix, original, kept, source_rows in (
            ('vert',self.originals.point,kept_vertices,point_rows),
            ('edge',self.originals.edge,kept_edges,edge_rows),
            ('poly',self.originals.face,kept_faces,face_rows),
        ):
            for prefix in ('.select_', '.hide_'):
                name = prefix+suffix
                wanted = self.snapshot.flags[name]
                different: Flags = np.not_equal(prior.flags[name][original[:kept]],wanted[:kept])
                changed_flags = integer_list(np.flatnonzero(different).astype(np.int32))
                source_rows.update(original.item(row) for row in changed_flags)
                added_flags: Flags = wanted[kept:]
                added = integer_list(np.flatnonzero(added_flags).astype(np.int32))
                flag_changes[name] = changed_flags + [kept+row for row in added]
        bound = Bindings.capture(live,self.records,point_rows,edge_rows,face_rows)
        made: list[BMFace] = []
        created: list[BMVert] = []
        first: list[BMFace] = []
        for i, record in enumerate(self.records):
            faces, vertices = record.apply(live, bound)
            if i == 0:
                first = faces
            made.extend(faces)
            created.extend(vertices)
        if ((len(live.verts),len(live.edges),len(live.faces)) != (vertex_count,edge_count,face_count)
                or len(created) != vertex_count-kept_vertices or len(made) != face_count-kept_faces):
            raise ValueError('Publication differs from the validated topology plan')

        def vertex_at(row: int) -> BMVert:
            return element_at(row,self.originals.point,bound.vertices,created,kept_vertices)

        edges: list[BMEdge] = []
        for row in range(kept_edges,edge_count):
            edge = live.edges.get((vertex_at(self.snapshot.edges.item(row,0)),
                                   vertex_at(self.snapshot.edges.item(row,1))))
            if edge is None:
                raise ValueError('Publication omitted a planned edge')
            edges.append(edge)
        for row in [*changed, *range(kept_vertices,vertex_count)]:
            vertex_at(row).co = tuple(self.snapshot.positions.item(row, axis) for axis in range(3))
        for suffix, source, added_elements, original, kept in (
            ('vert',bound.vertices,created,self.originals.point,kept_vertices),
            ('edge',bound.edges,edges,self.originals.edge,kept_edges),
            ('poly',bound.faces,made,self.originals.face,kept_faces),
        ):
            for prefix in ('.select_', '.hide_'):
                name = prefix+suffix
                wanted = self.snapshot.flags[name]
                for row in flag_changes[name]:
                    element = element_at(row,original,source,added_elements,kept)
                    if prefix == '.select_':
                        element.select = wanted.item(row)
                    else:
                        element.hide = wanted.item(row)
        live.select_mode = set(self.source.mode)
        live.select_flush_mode()
        live.select_history.clear()
        history_rows: dict[BMVert | BMEdge | BMFace, int] = {}
        if self.keep_history:
            for kind, row in self.source.history:
                element = (bound.vertices[row] if kind is BMVert else
                           bound.edges[row] if kind is BMEdge else bound.faces[row])
                if element.is_valid and element.select:
                    original, kept = ((self.originals.point, kept_vertices) if kind is BMVert else
                                      (self.originals.edge, kept_edges) if kind is BMEdge else
                                      (self.originals.face, kept_faces))
                    history_rows[element] = int(np.searchsorted(original[:kept], row))
                    live.select_history.add(element)
        seed = None
        if self.seed is not None:
            vertex, _, face = self.seed
            if 'VERT' in live.select_mode:
                element = vertex_at(vertex)
                history_rows[element] = vertex
            elif 'EDGE' in live.select_mode:
                assert seed_edge is not None
                element = element_at(seed_edge,self.originals.edge,bound.edges,edges,kept_edges)
                history_rows[element] = seed_edge
            else:
                element = element_at(face,self.originals.face,bound.faces,made,kept_faces)
                history_rows[element] = face
            live.select_history.add(element)
            seed = vertex
        for elements in (live.verts, live.edges, live.faces):
            elements.index_update()
        # Retained arrays use canonical plan rows, independent of BMesh slot reuse.
        self.history = tuple((type(element), history_rows[element]) for element in live.select_history)
        active = live.faces.active
        self.active_face = (None if active is None else
                            canonical_row(active,self.originals.face,bound.faces,made,kept_faces))
        if self._state is not None:
            self._state.history = self.history
            self._state.active_face = self.active_face
        live.normal_update()
        return Published(created, first if self.canonical_only else made, made,
                         None if seed is None else vertex_at(seed).index)

    def free(self) -> None:
        self.source.free()
        if self._state is not None:
            self._state.free()
            self._state=None
        for record in self.records:
            record.free()
