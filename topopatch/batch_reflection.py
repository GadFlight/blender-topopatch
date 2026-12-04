"""Owned reflection projection for iterative planning, including canonical replacement policy."""
from collections.abc import Callable
from dataclasses import dataclass, replace
from math import fsum
from mathutils import Vector
from mathutils.kdtree import KDTree
from .analysis_engine import NativeOrbits
from .symmetry import reflected


@dataclass
class Projector:
    orbits: dict[int, tuple[tuple[int, int], ...]]
    source: dict[int, Vector]
    hidden: set[int]
    open_rim: set[int]
    source_ids: dict[int, int]
    failure: Callable[[int, set[int], float], Exception]
    check: Callable[[], None]
    tolerance: float
    native: NativeOrbits | None = None
    native_rows: dict[int, int] | None = None
    active: set[int] | None = None
    boundary: set[int] | None = None

    def remap(self, indices: dict[int, int]) -> 'Projector':
        """Change the proposal's row domain while preserving source IDs and native registrations."""
        return replace(self,
            orbits={indices[v]: tuple((indices[other], mask) for other, mask in orbit)
                    for v, orbit in self.orbits.items()},
            source={indices[v]: point for v, point in self.source.items()},
            hidden={indices[v] for v in self.hidden},
            open_rim={indices[v] for v in self.open_rim},
            source_ids={indices[v]: key for v, key in self.source_ids.items()},
            native_rows=None if self.native_rows is None else
                        {indices[v]: row for v, row in self.native_rows.items()},
            active=None if self.active is None else {indices[v] for v in self.active},
            boundary=None if self.boundary is None else
                     {indices[v] for v in self.boundary if v in indices})

    def project(self, positions: dict[int, Vector], only: list[int], *,
                strict: bool = False) -> set[int]:
        if self.active is None:
            return self._project(positions, only, strict)
        original = {v: co for v, co in positions.items() if v in self.active}
        proposed = set(original)
        for vertex in proposed & (self.boundary or set()):
            for other, mask in self.orbits[vertex]:
                _ = original.setdefault(other, reflected(positions[vertex], mask))
        changed = self._project(original, [v for v in only if v in original], strict)
        positions.update((v, original[v]) for v in proposed)
        return changed & proposed

    def _project(self, positions: dict[int, Vector], only: list[int],
                 strict: bool) -> set[int]:
        if self.native is not None:
            assert self.native_rows is not None
            rows = self.native_rows
            # An orbit is listed under every member; upload each proposal only once.
            proposed = dict.fromkeys(other for v in only
                                     for other, _ in self.orbits[v] if other in positions)
            moved = [(rows[other], (positions[other].x, positions[other].y, positions[other].z))
                     for other in proposed]
            assignments, changed_rows, failure = self.native.project(
                moved, [rows[v] for v in only], strict, self.tolerance)
            inverse = {row: v for v, row in rows.items()}
            if failure is not None:
                code, failed, distance = failure
                raise self.failure(code, {self.source_ids[inverse[row]] for row in failed},
                                   distance)
            positions.update((inverse[row], Vector(co)) for row, co in assignments)
            return {inverse[row] for row in changed_rows}
        visited: set[int] = set()
        changed: set[int] = set()
        for vertex in only:
            if vertex in visited:
                continue
            self.check()
            orbit = self.orbits[vertex]
            proposals = [reflected(positions[v], mask) for v, mask in orbit if v in positions]
            if not proposals:
                raise ValueError('An ordered orbit has no proposed position')
            mean = Vector(tuple(fsum(p[axis] for p in proposals)/len(proposals)
                                for axis in range(3)))
            if strict:
                displacement = max((positions[v]-self.source[v]).length for v, _ in orbit
                                   if v in positions)
                distance = max((p-mean).length for p in proposals)
                if distance > max(self.tolerance, displacement*1e-6):
                    raise self.failure(1, {self.source_ids[v] for v, _ in orbit}, distance)
            for other, mask in orbit:
                target = reflected(mean, mask)
                if other in self.hidden and (target-self.source[other]).length > 1e-7:
                    raise self.failure(2, {self.source_ids[other]}, 0.)
                if other not in positions or positions[other] != target:
                    changed.add(other)
                if (not strict and other not in positions and other in self.open_rim
                        and (target-self.source[other]).length > 1e-7):
                    raise self.failure(3, {self.source_ids[other]}, 0.)
                positions[other] = target
                visited.add(other)
        return changed


def mapping(points: list[Vector], faces: tuple[tuple[int, ...], ...], mask: int,
            tolerance: float, check: Callable[[], None],
            failure: Callable[[str], Exception], *, result_name: str = 'new fill'
            ) -> dict[int, int]:
    """Resolve unique spatial mirrors and require reflected polygon connectivity."""
    tree = KDTree(len(points))
    for index, point in enumerate(points):
        tree.insert(point, index)
    tree.balance()
    result: dict[int, int] = {}
    for index, point in enumerate(points):
        check()
        target=reflected(point,mask)
        found = tree.find_range(target, tolerance)
        if len(found)>1:
            found=[hit for hit in found if tuple(points[hit[1]])==tuple(target)]
        if len(found) != 1:
            raise failure(f'Topopatch could not position the {result_name} '
                + 'symmetrically: a vertex has no unique mirror image within tolerance.')
        result[index] = found[0][1]
    keys = {frozenset(face) for face in faces}
    if any(result.get(other)!=v for v,other in result.items()) or any(frozenset(result[v] for v in face) not in keys for face in faces):
        raise failure('Topopatch could not preserve symmetric face connections '
            + f'in the {result_name}. '
            + 'Try another Interior option.')
    return result
