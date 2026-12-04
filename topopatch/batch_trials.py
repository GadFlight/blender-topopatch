"""Owned replacement candidates: validate, relax and rank before installing any topology."""
from dataclasses import dataclass
from math import log
from statistics import median
import numpy as np
from mathutils import Vector
from . import batch_coordinates as coordinates
from . import geometry
from .geometry_core import area as area, triangles as triangles, triangles_forward
from .analysis_engine import current_engine,using_native


def valid(points: list[Vector], normal: Vector, deadline: float | None, *,
          native: bool = False) -> bool:
    if geometry.polygon_failure(points, normal, area(points), deadline) is not None:
        return False
    if not native:
        return True
    return triangles_forward(points, normal)


@dataclass
class Layout:
    boundary: int
    points: list[Vector]
    faces: list[tuple[int, ...]]

    def valid(self, normal: Vector, deadline: float | None, *, native: bool = False) -> bool:
        return all(valid([self.points[i] for i in face], normal, deadline, native=native)
                   for face in self.faces)

    def relax(self, normal: Vector, deadline: float | None) -> None:
        neighbors: list[list[int]] = [[] for _ in self.points]
        edges: dict[tuple[int, int], int] = {}
        for face in self.faces:
            for a, b in zip(face, face[1:]+face[:1]):
                edge = (min(a, b), max(a, b))
                edges[edge] = edges.get(edge, 0)+1
                if b not in neighbors[a]:
                    neighbors[a].append(b)
                    neighbors[b].append(a)
        open_vertices = {v for edge, count in edges.items() if count == 1 for v in edge}
        interior = list(range(self.boundary, len(self.points)))
        movable = [i for i in interior if i not in open_vertices]
        data = coordinates.Grid(self.points, neighbors, movable, list(range(self.boundary)),
                                interior, self.faces,
                                [area([self.points[i] for i in face]) for face in self.faces])
        scale = max((p-self.points[0]).length for p in self.points[:self.boundary])
        for i, point in data.relax(normal, scale, deadline).items():
            self.points[i] = point

    def score(self) -> float:
        engine = current_engine() if using_native() else None
        if engine is not None:
            return engine.score_layout(np.asarray(self.points,dtype=np.float32), self.faces,
                                       self.boundary, None)
        ring = self.points[:self.boundary]
        spacing = median((a-b).length for a, b in zip(ring, ring[1:]+ring[:1]))
        half = self.boundary//2
        target = max(1.0, min(
            (half//2)*(half-half//2),
            sum(area([self.points[i] for i in f]) for f in self.faces)/max(spacing**2, 1e-20)))
        return 4*abs(log(len(self.faces)/target))+cell_score(self.points, self.faces)


def cell_score(points: list[Vector], faces: list[tuple[int, ...]]) -> float:
    """Grid aspect and bounded quad-angle preference, shared with acceptance."""
    distortion: list[float] = []
    angle_error = 0.
    corners = 0
    for face in faces:
        if len(face) == 4:
            coords = [tuple(float(x) for x in points[i]) for i in face]
            for i, point in enumerate(coords):
                u = [coords[i-1][k]-point[k] for k in range(3)]
                v = [coords[(i+1)%4][k]-point[k] for k in range(3)]
                dot = sum(a*b for a, b in zip(u, v, strict=True))
                norm = sum(a*a for a in u)*sum(b*b for b in v)
                angle_error += min(1., dot*dot/max(norm, 1e-40))
                corners += 1
        lengths = [(points[a]-points[b]).length for a,
                   b in zip(face, face[1:]+face[:1])]
        distortion.append(log(max(lengths)/max(min(lengths), 1e-20)))
    return (2*max(distortion, default=0)+sum(distortion)/max(1, len(distortion))
            +.05*angle_error/max(1, corners))
