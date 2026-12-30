# SPDX-License-Identifier: CC0-1.0
"""Owned polygon repair sweeps and dirty-face propagation."""
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from mathutils import Vector
from mathutils.geometry import normal as polygon_normal
from .batch_reflection import Projector
from .geometry_core import shown_triangles, triangle_indices

type Triangle = tuple[int, int, int]
type Valid = Callable[[list[Vector], Vector, float], bool]


@dataclass
class Face:
    corners: tuple[int, ...]
    normal: Vector
    area: float

    def tessellation(self, positions: dict[int, Vector], source: list[Vector],
                     deadline: float | None) -> Iterator[Triangle]:
        """The triangles the face shows now, which repair both judges and pushes open.

        An outline that crosses itself shows none, so push those of the source face.
        """
        corners = self.corners
        shown = shown_triangles([positions.get(v, source[v]).copy() for v in corners], deadline)
        if shown is None:
            original = [source[v] for v in corners]
            shown = shown_triangles(original, deadline)
            if shown is None:
                shown = iter(triangle_indices(original))
        return ((corners[a], corners[b], corners[c]) for a, b, c in shown)

    def folded(self, positions: dict[int, Vector], source: list[Vector], fixed: set[int],
               deadline: float | None) -> bool:
        for a, b, c in self.tessellation(positions, source, deadline):
            p, q, r = (positions.get(v, source[v]) for v in (a, b, c))
            cross = (q-p).cross(r-p)
            if a in fixed and b in fixed and c in fixed:
                if self.normal.dot(cross) <= 0 and cross.length > .04*self.area:
                    return True
            elif self.normal.dot(cross) < abs(self.normal.dot(
                    (source[b]-source[a]).cross(source[c]-source[a])))*.02:
                return True
        return False


@dataclass
class Repair:
    source: list[Vector]
    faces: list[Face]
    positions: dict[int, Vector]
    fixed: set[int]
    order: list[int]
    reflection: Projector | None = None
    intrinsic: bool = False
    deadline: float | None = None

    def run(self, polygons: set[int], folds: set[int], valid: Valid,
            check: Callable[[], None]) -> bool:
        incident: list[set[int]] = [set() for _ in self.source]
        for i, face in enumerate(self.faces):
            for v in face.corners:
                incident[v].add(i)
        dirty: set[int] = polygons.copy()
        def folded_normal(face: Face) -> Vector | None:
            if self.intrinsic:
                def point(v: int) -> Vector:
                    return self.positions.get(v, self.source[v])
                normal = polygon_normal([point(v) for v in face.corners])
                for a, b, c in face.tessellation(self.positions, self.source, self.deadline):
                    if normal.dot((point(b)-point(a)).cross(point(c)-point(a))) <= 0:
                        return normal
            return None
        if self.intrinsic:
            dirty.update(range(len(self.faces)))
        dirty.update(i for i in folds if self.faces[i].folded(
            self.positions, self.source, self.fixed, self.deadline))
        def failed(face: Face) -> bool:
            return not valid([self.positions.get(v, self.source[v]) for v in face.corners],
                             face.normal, face.area)
        for _ in range(128):
            check()
            changed = False
            moved: set[int] = set()
            for i, face in enumerate(self.faces):
                if i not in dirty:
                    continue
                dirty.discard(i)
                normal = folded_normal(face)
                if normal is None and not failed(face) and not face.folded(self.positions, self.source, self.fixed, self.deadline):
                    continue
                dirty.add(i)
                if normal is None:
                    normal = face.normal
                for triangle in face.tessellation(self.positions, self.source, self.deadline):
                    a, b, c = triangle
                    minimum = abs(normal.dot((self.source[b]-self.source[a]).cross(
                        self.source[c]-self.source[a])))*.25
                    p, q, r = (self.positions.get(v, self.source[v]) for v in triangle)
                    area = normal.dot((q-p).cross(r-p))
                    if area >= minimum:
                        continue
                    gb, gc = (r-p).cross(normal), normal.cross(q-p)
                    gradients = (-(gb+gc), gb, gc)
                    free = [(v, g) for v, g in zip(triangle, gradients)
                            if v in self.positions and v not in self.fixed]
                    denominator = sum(g.length_squared for _, g in free)
                    if denominator <= 1e-30:
                        continue
                    scale = (minimum-area)/denominator
                    for vertex, gradient in free:
                        self.positions[vertex] += scale*gradient
                        moved.add(vertex)
                        dirty.update(incident[vertex])
                    changed = True
            if self.reflection is not None and moved:
                mirrored = self.reflection.project(
                    self.positions, sorted(moved, key=lambda v: self.order[v]))
                dirty.update(f for v in mirrored for f in incident[v])
            dirty = {i for i in dirty if folded_normal(self.faces[i]) is not None or failed(self.faces[i]) or
                     self.faces[i].folded(self.positions, self.source, self.fixed, self.deadline)}
            if not dirty:
                return True
            if not changed:
                return False
        return False
