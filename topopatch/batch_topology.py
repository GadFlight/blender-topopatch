# SPDX-License-Identifier: CC0-1.0
"""Owned topology subsets and replacement layouts with explicit source-domain provenance."""
from dataclasses import dataclass
import numpy as np
from .batch_arrays import Integers, frozen


@dataclass(frozen=True)
class Subset:
    vertices: Integers
    edges: Integers
    corners: Integers
    faces: Integers
    starts: Integers
    vertex_map: Integers
    edge_map: Integers

    @classmethod
    def capture(cls, vertex_count: int, edge_count: int, offsets: Integers,
                corner_vertices: Integers, corner_edges: Integers, faces: Integers) -> 'Subset':
        if np.any(faces < 0) or np.any(faces >= len(offsets) - 1):
            raise ValueError('A retained face index is outside the source mesh')
        faces = np.unique(faces)
        starts = offsets[faces]
        counts = offsets[faces + 1] - starts
        ends = np.cumsum(counts, dtype=np.int32)
        total: int = ends.item(-1) if len(ends) else 0
        corners = np.arange(total, dtype=np.int32)
        corners += np.repeat(starts - (ends - counts), counts)
        vertices = np.unique(corner_vertices[corners])
        edges = np.unique(corner_edges[corners])
        vertex_map = np.full(vertex_count, -1, dtype=np.int32)
        vertex_map[vertices] = np.arange(len(vertices), dtype=np.int32)
        edge_map = np.full(edge_count, -1, dtype=np.int32)
        edge_map[edges] = np.arange(len(edges), dtype=np.int32)
        return cls(frozen(vertices), frozen(edges), frozen(corners), frozen(faces),
                   frozen(ends-counts), frozen(vertex_map), frozen(edge_map))

    def domain(self, name: str) -> Integers:
        return {'POINT': self.vertices, 'EDGE': self.edges,
                'CORNER': self.corners, 'FACE': self.faces}[name]
