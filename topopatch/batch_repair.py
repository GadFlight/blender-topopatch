"""Owned repair eligibility and edge-neighborhood queries for an unchanged source phase."""
from dataclasses import dataclass, field
from collections.abc import Buffer, Callable, Iterable
from time import monotonic
import numpy as np
from .batch_data import Flags, Incidence, Integers, MeshData, frozen, integer_list
from .analysis_engine import NativeRepair
from .geometry_core import check_deadline, native_call


@dataclass
class Context:
    data: MeshData
    movable: Flags | None = None
    junction_edges: Flags = field(init=False)
    deadline: float | None = None

    def native(self, deadline: float | None = None) -> NativeRepair | None:
        stop = self.deadline if deadline is None else deadline
        check_deadline(stop,'preparing repair neighborhoods')
        with native_call('preparing repair neighborhoods'):
            return self.data.native_repair(stop)

    def indices(self, query: Callable[[float | None],Buffer],
                deadline: float | None = None) -> Integers:
        stop = self.deadline if deadline is None else deadline
        with native_call('finding repair neighborhoods'):
            return np.frombuffer(query(None if stop is None else max(0.,stop-monotonic())),
                                 dtype=np.int32)

    def movable_rows(self, vertices: Iterable[int], fixed: Iterable[int],
                     deadline: float | None = None) -> list[int]:
        native = self.native(deadline)
        if native is not None:
            return integer_list(self.indices(
                lambda seconds:native.movable( list(vertices), list(fixed), seconds), deadline))
        eligible = self.eligibility()
        pinned = set(fixed)
        return sorted(v for v in vertices if v not in pinned and eligible.item(v))

    def eligibility(self) -> Flags:
        if self.movable is None:
            native = self.native()
            if native is not None:
                movable,junctions = native.flags()
                self.movable = np.frombuffer(movable,dtype=np.bool_)
                self.junction_edges = np.frombuffer(junctions,dtype=np.bool_)
                return self.movable
            self.data.index()
            self.movable = frozen(~(self.data.hidden | self.data.open_rim))
            self.junction_edges = frozen(np.diff(self.data.edge_faces.offsets) > 2)
        return self.movable

    def edges(self, vertices: Integers) -> Integers:
        native = self.native()
        if native is not None:
            return self.indices(lambda seconds:native.edges(vertices,seconds))
        self.data.index()
        return self.data.vertex_edges.gather(vertices)

    def faces(self, vertices: Integers, *, pinned: bool = False) -> Integers:
        native = self.native()
        if native is not None:
            return self.indices(lambda seconds:native.faces(vertices,pinned,seconds))
        self.data.index()
        faces = np.unique(self.data.vertex_faces.gather(vertices))
        if not pinned or not len(faces):
            return faces
        source = self.data.source
        corners = Incidence(source.face_offsets, source.corner_vertices).gather(faces)
        fixed = np.isin(corners, vertices)
        counts = source.face_offsets[faces + 1] - source.face_offsets[faces]
        starts = np.cumsum(counts, dtype=np.int32) - counts
        return faces[np.logical_and.reduceat(fixed, starts)]

    def face_indices(self, vertices: list[int], *, pinned: bool = False) -> list[int]:
        return integer_list(self.faces(np.array(vertices, dtype=np.int32), pinned=pinned))

    def layer(self, frontier: Integers, reached: Integers) -> Integers:
        native = self.native()
        if native is not None:
            return self.indices(lambda seconds:native.layer(frontier,reached,seconds))
        edges = self.edges(frontier)
        source = self.data.source
        offsets = self.data.vertex_edges.offsets
        owners = np.repeat(frontier, offsets[frontier + 1] - offsets[frontier])
        endpoints = source.edges[edges]
        first: Integers = endpoints[:, 0]
        second: Integers = endpoints[:, 1]
        others: Integers = np.where(np.equal(first, owners), second, first)
        candidates = np.unique(others[~source.flags['.hide_edge'][edges]])
        movable = self.eligibility()
        return candidates[movable[candidates] & ~np.isin(candidates, reached)]

    def junctions(self, vertices: Integers) -> Integers:
        native = self.native()
        if native is not None:
            return self.indices(lambda seconds:native.junctions(vertices,seconds))
        _ = self.eligibility()
        edges = self.edges(vertices)
        return np.unique(self.data.source.edges[edges[self.junction_edges[edges]]].reshape(-1))
