# SPDX-License-Identifier: CC0-1.0
"""Owned repair eligibility and edge-neighborhood queries for an unchanged source phase."""
from dataclasses import dataclass, field
from collections.abc import Iterable
import numpy as np
from .batch_data import Flags, Incidence, Integers, MeshData, frozen, integer_list
from .geometry_core import check_deadline


@dataclass
class Context:
    data: MeshData
    movable: Flags | None = None
    junction_edges: Flags = field(init=False)
    deadline: float | None = None

    def movable_rows(self, vertices: Iterable[int], fixed: Iterable[int],
                     deadline: float | None = None) -> list[int]:
        check_deadline(self.deadline if deadline is None else deadline, 'finding movable vertices')
        eligible = self.eligibility()
        pinned = set(fixed)
        return sorted(v for v in vertices if v not in pinned and eligible.item(v))

    def eligibility(self) -> Flags:
        if self.movable is None:
            self.data.index()
            self.movable = frozen(~(self.data.hidden | self.data.open_rim))
            self.junction_edges = frozen(np.diff(self.data.edge_faces.offsets) > 2)
        return self.movable

    def edges(self, vertices: Integers) -> Integers:
        self.data.index()
        return self.data.vertex_edges.gather(vertices)

    def faces(self, vertices: Integers, *, pinned: bool = False) -> Integers:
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
        _ = self.eligibility()
        edges = self.edges(vertices)
        return np.unique(self.data.source.edges[edges[self.junction_edges[edges]]].reshape(-1))
