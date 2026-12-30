# SPDX-License-Identifier: CC0-1.0
"""Owned reflection projection for iterative planning, including canonical replacement policy."""
from collections.abc import Callable
from dataclasses import dataclass, replace
from math import fsum
from mathutils import Vector
from mathutils.kdtree import KDTree
from .analysis_engine import ProjectionFailure, ProjectionKind
from .symmetry import Orbit, reflected


@dataclass
class Projector:
    orbits: dict[int, Orbit]
    source: dict[int, Vector]
    hidden: set[int]
    open_rim: set[int]
    source_ids: dict[int, int]
    failure: Callable[[ProjectionFailure], Exception]
    check: Callable[[], None]
    tolerance: float

    def remap(self, indices: dict[int, int]) -> 'Projector':
        """Change the proposal's row domain while preserving source IDs."""
        return replace(self,
            orbits={indices[v]: orbit.remapped(indices) for v, orbit in self.orbits.items()},
            source={indices[v]: point for v, point in self.source.items()},
            hidden={indices[v] for v in self.hidden},
            open_rim={indices[v] for v in self.open_rim},
            source_ids={indices[v]: key for v, key in self.source_ids.items()})

    def project(self, positions: dict[int, Vector], only: list[int], *,
                strict: bool = False) -> set[int]:
        visited: set[int] = set()
        changed: set[int] = set()
        for vertex in only:
            if vertex in visited:
                continue
            self.check()
            orbit = self.orbits[vertex]
            proposals = [reflected(positions[member.vertex], member.mask) for member in orbit
                         if member.vertex in positions]
            if not proposals:
                raise ValueError('An ordered orbit has no proposed position')
            mean = Vector(tuple(fsum(p[axis] for p in proposals)/len(proposals)
                                for axis in range(3)))
            if strict:
                displacement = max((positions[v]-self.source[v]).length for v in orbit.vertices()
                                   if v in positions)
                distance = max((p-mean).length for p in proposals)
                if distance > max(self.tolerance, displacement*1e-6):
                    raise self.failure(ProjectionFailure(ProjectionKind.STRICT_MISMATCH,
                        tuple(sorted({self.source_ids[v] for v in orbit.vertices()})), distance))
            for member in orbit:
                other = member.vertex
                target = reflected(mean, member.mask)
                if other in self.hidden and (target-self.source[other]).length > 1e-7:
                    raise self.failure(ProjectionFailure(ProjectionKind.HIDDEN_MOVED,
                                                         (self.source_ids[other],), 0.))
                if other not in positions or positions[other] != target:
                    changed.add(other)
                if (not strict and other not in positions and other in self.open_rim
                        and (target-self.source[other]).length > 1e-7):
                    raise self.failure(ProjectionFailure(ProjectionKind.OPEN_RIM_MOVED,
                                                         (self.source_ids[other],), 0.))
                positions[other] = target
                visited.add(other)
        return changed


def disk_mapping(points: list[Vector], faces: tuple[tuple[int,...],...], boundary: int,
                 mask: int, tolerance: float, check: Callable[[],None],
                 failure: Callable[[str],Exception]) -> dict[int,int]:
    """Match the fixed rim, then propagate each directed edge to its paired face."""
    rim = mapping(points[:boundary], (), mask, tolerance, check, failure)
    step = (rim[1]-rim[0]) % boundary
    if step in (1,boundary-1) and all(rim[i]==(rim[0]+step*i)%boundary for i in range(boundary)):
        sides: dict[tuple[int,int],tuple[int,int]] = {}
        for row,face in enumerate(faces):
            check()
            for k,v in enumerate(face):
                sides[v,face[(k+1)%len(face)]] = row,k
        images = dict(rim)
        inverse = {v:k for k,v in images.items()}
        pending = [(i,(i+1)%boundary) if (i,(i+1)%boundary) in sides else ((i+1)%boundary,i)
                   for i in range(boundary)]
        seen: set[int] = set()
        while pending:
            check()
            a,b = pending.pop()
            if (a,b) not in sides:
                break
            row,k = sides[a,b]
            if row in seen:
                continue
            reverse = step!=1
            twin = (images[b],images[a]) if reverse else (images[a],images[b])
            if twin not in sides:
                break
            other,j = sides[twin]
            face,paired = faces[row],faces[other]
            n = len(face)
            if n!=len(paired):
                break
            for offset in range(n):
                v = face[(k+offset)%n]
                w = paired[(j+(1-offset if reverse else offset))%n]
                if images.get(v,w)!=w or inverse.get(w,v)!=v:
                    break
                images[v],inverse[w] = w,v
            else:
                seen.add(row)
                pending.extend((face[(i+1)%n],v) for i,v in enumerate(face)
                               if (face[(i+1)%n],v) in sides)
                continue
            break
        if len(seen)==len(faces) and len(images)==len(points):
            return images
    return mapping(points,faces,mask,tolerance,check,failure)


def mapping(points: list[Vector], faces: tuple[tuple[int, ...], ...], mask: int,
            tolerance: float, check: Callable[[], None],
            failure: Callable[[str], Exception]) -> dict[int, int]:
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
            raise failure('Topopatch could not position the new fill '
                + 'symmetrically: a vertex has no unique mirror image within tolerance.')
        result[index] = found[0][1]
    keys = {frozenset(face) for face in faces}
    if any(result.get(other)!=v for v,other in result.items()) or any(frozenset(result[v] for v in face) not in keys for face in faces):
        raise failure('Topopatch could not preserve symmetric face connections '
            + 'in the new fill. '
            + 'Try another Interior option.')
    return result
