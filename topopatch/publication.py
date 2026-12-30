# SPDX-License-Identifier: CC0-1.0
"""Owned topology publications and retained results derived from one captured input."""
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, replace
import numpy as np
from bmesh.types import BMesh, BMVert, BMFace, BMEdge
from . import candidate_audit, fill_score, hole_cover
from .analysis_engine import NativeEvidence
from .batch_arrays import Flags, Floats, FloatVector, Integers, FillRows, SUPPLIED, SourceRows, axis_maps, frozen, integer_list
from .batch_data import MeshData
from .batch_splice import Phase
from .mesh_snapshot import Snapshot
from .patch_application import Bindings, Region
from .recovery_mesh import Buffer, DomainRows, MeshState, StatePart


@dataclass
class Published:
    """The live elements a publication created."""
    vertices: list[BMVert]
    faces: list[BMFace]


@dataclass(frozen=True, slots=True)
class PublicationFit:
    """What the finished fill is scored against besides its own layout: its gap in border edge
    lengths (None when unmeasured), how far it misses the Surface Fit Target, the request, the count a Density request compares with it,
    its border changes and the fit settings it was measured under."""
    gap: float | None
    excess: float
    request: fill_score.Request
    made: int | None
    allowances: int
    parameters: candidate_audit.Parameters


def element_at[T](row: int, kept: Integers, source: Mapping[int,T], created: Sequence[T]) -> T:
    """The live element at a plan row: `kept` source rows come first, then created ones."""
    return source[kept.item(row)] if row < len(kept) else created[row-len(kept)]


def canonical_row[T](element: T, kept: Integers, source: dict[int,T], created: list[T]) -> int:
    if element in created:
        return len(kept)+created.index(element)
    original = next((row for row, bound in source.items() if element == bound), None)
    row = len(kept) if original is None else int(np.searchsorted(kept, original))
    if row >= len(kept) or kept.item(row) != original:
        raise ValueError('Publication retained an element outside the validated topology plan')
    return row


def evidence_parents(evidence: candidate_audit.Candidate | None, records: Iterable[Region]
                     ) -> list[candidate_audit.Candidate | None]:
    """The scored geometry a result came from: its own record, or its regions' fills."""
    return [evidence] if evidence else [layout.evidence for record in records
        if (layout:=record.layout) is not None]


@dataclass(frozen=True, slots=True)
class Searched:
    """A fill as the search left it, before Relax Interior: its mesh and its distance from the
    source surface. A comparison with another result reads these, never the polished fill."""
    data: MeshData
    gap: float | None


@dataclass
class Publication:
    """A validated topology plan. Each `kept_` array holds the source rows that survive, in
    order; in the plan those rows come first and created ones follow."""
    source: MeshState
    phase: Phase
    snapshot: Snapshot
    records: tuple[Region, ...]
    selected: tuple[bool, ...]
    kept_points: Integers
    kept_edges: Integers
    kept_faces: Integers
    source_face_offsets: Integers
    _state: MeshState | None
    published: bool = False
    active_face: int | None = None
    evidence: candidate_audit.Candidate | None = None
    native_evidence: NativeEvidence | None = None
    fit: PublicationFit | None = None
    searched: Searched | None = None

    @classmethod
    def create(cls, source: MeshState, data: MeshData, records: tuple[Region, ...],
               selected: tuple[bool, ...], *, phase: Phase) -> 'Publication':
        snapshot = phase.data.source
        old = data.source
        keep_edges = np.ones(len(old.edges), dtype=np.bool_)
        keep_faces = np.ones(len(old.face_offsets)-1, dtype=np.bool_)
        for record in records:
            keep_edges[list(record.edges)] = False
            keep_faces[list(record.faces)] = False
        covers = 0 if source.damage is None else len(source.damage.rims)
        if covers and np.any(keep_faces[-covers:]):
            raise ValueError('A fill kept a face that only covers a hole')
        kept_edges=frozen(np.flatnonzero(keep_edges).astype(np.int32))
        kept_faces=frozen(np.flatnonzero(keep_faces).astype(np.int32))
        return cls(source.clone(),phase,snapshot,records,selected,phase.originals.matches().partners,
                   kept_edges,kept_faces,old.face_offsets,None)

    @property
    def originals(self) -> DomainRows[SourceRows]:
        """Materialize the corner map only for consumers of the full domain mapping."""
        deleted=sorted({f for record in self.records for f in record.faces})
        runs: list[Integers]=[]
        source_row=0
        for face in deleted:
            end: int=self.source_face_offsets.item(face)
            runs.append(np.arange(source_row,end,dtype=np.int32))
            source_row=self.source_face_offsets.item(face+1)
        runs.append(np.arange(source_row,self.source_face_offsets.item(-1),dtype=np.int32))
        snapshot=self.snapshot
        return DomainRows(self.phase.originals,SourceRows.leading(self.kept_edges,len(snapshot.edges)),
                          SourceRows.leading(np.concatenate(runs),len(snapshot.corner_vertices)),
                          SourceRows.leading(self.kept_faces,len(snapshot.face_offsets)-1))

    def crosses_plane(self, axes: tuple[bool,bool,bool], tolerance: float) -> bool:
        """Check every appended face, including unselected mirror copies, at its final positions.

        A band keeps its rim positions, so its captured pairs decide which of its source
        vertices lie on a plane.
        """
        count = sum(map(len,self.phase.created_faces))
        if not count:
            return False
        # Composition appends replacement faces after the surviving source faces.
        offsets = self.snapshot.face_offsets[-count-1:-1]
        first: int = offsets.item(0)
        vertices = self.snapshot.corner_vertices[first:]
        starts = offsets-first
        pairs = axis_maps(self.phase.band_maps)
        kept = self.phase.originals.matches_at(vertices)
        for axis,enabled in enumerate(axes):
            if enabled:
                values: FloatVector = np.take(self.snapshot.positions[:,axis],vertices)
                if axis in pairs:
                    values[kept.rows[pairs[axis].fixed()[kept.partners]]] = 0.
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

    def prepare_attributes(self) -> None:
        for i,record in enumerate(self.records):
            if record.layout is not None:
                rows = [self.phase.vertex_rows.image(row) for row in record.ring]
                rows.extend(self.phase.created_vertices[i])
                points = self.snapshot.positions
                record.prepare(tuple((points.item(v,0),points.item(v,1),points.item(v,2)) for v in rows))

    def prepare_state(self) -> None:
        """Interpolate attributes only for a result requested by publication or recovery."""
        source,phase,snapshot,records=self.source,self.phase,self.snapshot,self.records
        self.prepare_attributes()
        added_edges = {frozenset((snapshot.edges.item(row, 0), snapshot.edges.item(row, 1))): row
                       for row in range(len(self.kept_edges), len(snapshot.edges))}
        parts: list[StatePart] = []
        for i, record in enumerate(records):
            state = record.prepared
            assert state is not None and record.layout is not None
            geometry = state.geometry()
            vertices = np.array([phase.vertex_rows.image(row) for row in record.ring]
                                 + list(phase.created_vertices[i]), dtype=np.int32)
            points = FillRows.of([*(SUPPLIED for _ in record.ring), *phase.created_vertices[i]])
            edges = FillRows.of(added_edges.get(frozenset((vertices.item(geometry.edges.item(row, 0)),
                vertices.item(geometry.edges.item(row, 1)))), SUPPLIED) for row in range(len(geometry.edges)))
            faces = np.array(phase.created_faces[i], dtype=np.int32)
            corners = np.concatenate([np.arange(snapshot.face_offsets.item(face),
                snapshot.face_offsets.item(face+1), dtype=np.int32) for face in integer_list(faces)])
            parts.append(StatePart(state, DomainRows(points, edges, FillRows(frozen(corners)),
                                                     FillRows(frozen(faces)))))
        self._state=MeshState.derived(source,snapshot,self.originals,tuple(parts))
        if self.published:
            self._state.history = ()
            self._state.active_face = self.active_face

    def include_evidence(self) -> None:
        """Carry the winning fill's scored ancestry into a new comparison."""
        if self.native_evidence is not None:
            self.native_evidence.include()
        elif (journal:=candidate_audit.active.get()) is not None:
            for parent in evidence_parents(self.evidence,self.records):
                if parent is not None:
                    _=journal.include(parent)

    def clone(self) -> 'Publication':
        records = tuple(replace(record, coordinates=dict(record.coordinates),
            donor=None if record.donor is None else record.donor.clone(),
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
        result.fit = None
        result.phase = replace(self.phase,data=data)
        result.snapshot = data.source
        if result._state is not None:
            result._state.layers = tuple(replace(layer, values=Buffer.pack(points.reshape(-1)))
                if layer.name == 'position' and layer.domain == 'POINT' else layer
                for layer in result._state.layers)
        return result

    def fits(self, live: BMesh) -> bool:
        """Whether the live mesh still has the element counts this publication was planned on."""
        damage = self.source.damage
        return (self.source.counts if damage is None else damage.counts).fits(live)

    def apply(self, live: BMesh) -> Published:
        if not self.fits(live):
            raise ValueError('Publication input no longer matches its captured topology')
        self.prepare_attributes()
        if self.source.damage is not None:
            _ = hole_cover.repair(live,self.source.damage)
        for elements in (live.verts, live.edges, live.faces):
            elements.index_update()
        vertex_count = len(self.snapshot.positions)
        edge_count = len(self.snapshot.edges)
        face_count = len(self.snapshot.face_offsets)-1
        kept_vertices,kept_edges,kept_faces = map(len,(self.kept_points,self.kept_edges,self.kept_faces))
        prior = self.source.geometry()
        differences: Flags = np.not_equal(self.snapshot.positions[:kept_vertices],
            prior.positions[self.kept_points])
        changed = integer_list(np.flatnonzero(differences.any(axis=1)).astype(np.int32))
        point_rows = {self.kept_points.item(row) for row in changed}
        edge_rows: set[int] = set()
        face_rows: set[int] = set()
        for row in range(kept_edges,edge_count):
            for column in (0,1):
                vertex = self.snapshot.edges.item(row,column)
                if vertex < kept_vertices:
                    point_rows.add(self.kept_points.item(vertex))
        if (active := live.faces.active) is not None:
            face_rows.add(active.index)
        flag_changes: dict[str,list[int]] = {}
        for suffix, original, source_rows in (
            ('vert',self.kept_points,point_rows),
            ('edge',self.kept_edges,edge_rows),
            ('poly',self.kept_faces,face_rows),
        ):
            kept = len(original)
            for prefix in ('.select_', '.hide_'):
                name = prefix+suffix
                wanted = self.snapshot.flags[name]
                different: Flags = np.not_equal(prior.flags[name][original],wanted[:kept])
                changed_flags = integer_list(np.flatnonzero(different).astype(np.int32))
                source_rows.update(original.item(row) for row in changed_flags)
                added_flags: Flags = wanted[kept:]
                added = integer_list(np.flatnonzero(added_flags).astype(np.int32))
                flag_changes[name] = changed_flags + [kept+row for row in added]
        bound = Bindings.capture(live,self.records,point_rows,edge_rows,face_rows)
        made: list[BMFace] = []
        created: list[BMVert] = []
        for record in self.records:
            applied = record.apply(live, bound)
            made.extend(applied.faces)
            created.extend(applied.vertices)
        if ((len(live.verts),len(live.edges),len(live.faces)) != (vertex_count,edge_count,face_count)
                or len(created) != vertex_count-kept_vertices or len(made) != face_count-kept_faces):
            raise ValueError('Publication differs from the validated topology plan')

        def vertex_at(row: int) -> BMVert:
            return element_at(row,self.kept_points,bound.vertices,created)

        edges: list[BMEdge] = []
        for row in range(kept_edges,edge_count):
            edge = live.edges.get((vertex_at(self.snapshot.edges.item(row,0)),
                                   vertex_at(self.snapshot.edges.item(row,1))))
            if edge is None:
                raise ValueError('Publication omitted a planned edge')
            edges.append(edge)
        for row in [*changed, *range(kept_vertices,vertex_count)]:
            vertex_at(row).co = tuple(self.snapshot.positions.item(row, axis) for axis in range(3))
        for suffix, source, added_elements, original in (
            ('vert',bound.vertices,created,self.kept_points),
            ('edge',bound.edges,edges,self.kept_edges),
            ('poly',bound.faces,made,self.kept_faces),
        ):
            for prefix in ('.select_', '.hide_'):
                name = prefix+suffix
                wanted = self.snapshot.flags[name]
                for row in flag_changes[name]:
                    element = element_at(row,original,source,added_elements)
                    if prefix == '.select_':
                        element.select = wanted.item(row)
                    else:
                        element.hide = wanted.item(row)
        live.select_mode = set(self.source.mode)
        live.select_flush_mode()
        live.select_history.clear()
        for elements in (live.verts, live.edges, live.faces):
            elements.index_update()
        self.published = True
        # Retained arrays use canonical plan rows, independent of BMesh slot reuse.
        active = live.faces.active
        self.active_face = (None if active is None else
                            canonical_row(active,self.kept_faces,bound.faces,made))
        if self._state is not None:
            self._state.history = ()
            self._state.active_face = self.active_face
        live.normal_update()
        return Published(created, made)

    def free(self) -> None:
        self.source.free()
        if self._state is not None:
            self._state.free()
            self._state=None
        for record in self.records:
            record.free()
