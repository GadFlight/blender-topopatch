"""Owned polygon repair sweeps, native screening and dirty-face propagation."""
from collections.abc import Callable
from dataclasses import dataclass
from mathutils import Vector
from mathutils.geometry import normal as polygon_normal
from .analysis_engine import Engine, NativeRegion
from .batch_reflection import Projector

type Triangle = tuple[int, int, int]
type Valid = Callable[[list[Vector], Vector, float], bool]


@dataclass
class Face:
    corners: tuple[int, ...]
    triangles: list[Triangle]
    normal: Vector
    area: float

    def tessellation(self, positions: dict[int, Vector], source: list[Vector]) -> list[Triangle]:
        if len(self.corners) != 4:
            return self.triangles
        a, b, c, d = self.corners
        p, q, r, s = (positions.get(v, source[v]) for v in self.corners)
        return ([(a, b, d), (b, c, d)] if (q-p).cross(r-p).dot((s-p).cross(r-p)) > 0 else
                [(a, b, c), (a, c, d)])

    def folded(self, positions: dict[int, Vector], source: list[Vector], fixed: set[int]) -> bool:
        for a, b, c in self.tessellation(positions, source):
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
class Screening:
    engine: Engine | None
    region: NativeRegion | None
    face_rows: list[int]
    vertex_rows: dict[int, int]

    def candidates(self, faces: list[Face], rows: list[int], positions: dict[int, Vector],
                   source: list[Vector], fixed: set[int]) -> tuple[set[int], set[int]]:
        if self.engine is None or len(rows) < 32:
            return set(rows), set(rows)
        if self.region is not None and 2*len(rows) >= len(positions):
            moved = [(self.vertex_rows[v], (co.x, co.y, co.z)) for v, co in positions.items()
                     if v in self.vertex_rows]
            fixed_rows = [self.vertex_rows[v] for v in fixed if v in self.vertex_rows]
            native_rows = [self.face_rows[i] for i in rows]
            polygons, folds = self.region.repair_candidates(native_rows, moved, fixed_rows, True)
            inverse = dict(zip(native_rows, rows, strict=True))
            return {inverse[i] for i in polygons}, {inverse[i] for i in folds}
        suspects = self.engine.suspect_faces([tuple(faces[i].normal) for i in rows],
            [faces[i].area for i in rows],
            [[tuple(positions.get(v, source[v])) for v in faces[i].corners] for i in rows])
        return {rows[i] for i in suspects}, set(rows)


@dataclass
class Repair:
    source: list[Vector]
    faces: list[Face]
    positions: dict[int, Vector]
    fixed: set[int]
    order: list[int]
    screening: Screening
    reflection: Projector | None = None
    intrinsic: bool = False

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
                for a, b, c in face.tessellation(self.positions, self.source):
                    if normal.dot((point(b)-point(a)).cross(point(c)-point(a))) <= 0:
                        return normal
            return None
        if self.intrinsic:
            dirty.update(range(len(self.faces)))
        dirty.update(i for i in folds if self.faces[i].folded(
            self.positions, self.source, self.fixed))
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
                if normal is None and not failed(face) and not face.folded(self.positions, self.source, self.fixed):
                    continue
                dirty.add(i)
                if normal is None:
                    normal = face.normal
                for triangle in face.tessellation(self.positions, self.source):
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
            polygons, folds = self.screening.candidates(self.faces,
                [i for i in range(len(self.faces)) if i in dirty], self.positions,
                self.source, self.fixed)
            dirty = {i for i in dirty if folded_normal(self.faces[i]) is not None or (i in polygons and failed(self.faces[i])) or
                     (i in folds and self.faces[i].folded(self.positions, self.source, self.fixed))}
            if not dirty:
                return True
            if not changed:
                return False
        return False
