"""Infer cropped quad grids around one three-edge pole from outside face counts.

Three square-grid quadrants share their axes and origin. Walking their regular
vertices with the boundary's prescribed quarter turns finds possible pole positions
without consulting any old interior. The planar embedding is only a fitting seed.
"""
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from math import cos, sin, tau
from .adaptive_topology import Quad, UV


@dataclass(frozen=True)
class PoleGrid:
    points: tuple[UV, ...]  # Boundary first, in the caller's order.
    faces: tuple[Quad, ...]


def infer(counts: list[int], check: Callable[[], None]) -> Iterator[PoleGrid]:
    if (len(counts) < 4 or any(count not in (1, 2, 3) for count in counts)
            or sum(k-2 for k in counts) != 3):
        return
    radius = len(counts)//2
    indices: dict[tuple[int, int, int], int] = {}
    points: list[UV] = []
    sectors: list[int] = []

    def vertex(sector: int, x: int, y: int) -> int:
        key = ((0, 0, 0) if x == y == 0 else ((sector+1) % 3, y, 0) if x == 0
               else (sector, x, y))
        if key not in indices:
            indices[key] = len(points)
            sectors.append(key[0])
            points.append((x*cos(sector*tau/3) + y*cos((sector+1)*tau/3),
                           x*sin(sector*tau/3) + y*sin((sector+1)*tau/3)))
        return indices[key]

    faces: list[Quad] = []
    for sector in range(3):
        for x in range(radius):
            check()
            for y in range(radius):
                faces.append((vertex(sector, x, y), vertex(sector, x+1, y),
                              vertex(sector, x+1, y+1), vertex(sector, x, y+1)))
    turn: dict[tuple[int, int], int] = {}
    left: dict[tuple[int, int], int] = {}
    neighbors: dict[int, set[int]] = {}
    for index, face in enumerate(faces):
        if index % 64 == 0:
            check()
        for a, b, c in zip(face, face[1:]+face[:1], face[2:]+face[:2]):
            turn[b, a] = c
            left[a, b] = index
            neighbors.setdefault(a, set()).add(b)
            neighbors.setdefault(b, set()).add(a)

    def advance(current: int, previous: int, count: int) -> int | None:
        neighbor: int | None = previous
        for _ in range(4-count):
            if neighbor is None:
                return None
            neighbor = turn.get((current, neighbor))
        return neighbor

    for step, (start, following) in enumerate(left):
        if step % 64 == 0:
            check()
        # Atlas rotations are identical topology. Anchor the first boundary vertex
        # in one sector so each pole placement is fitted only once.
        if sectors[start] != 0 or len(neighbors[start]) != 4:
            continue
        walk = [start]
        visited = {start}
        previous, current = start, following
        for count in counts[1:]:
            if current in visited or len(neighbors[current]) != 4:
                break
            walk.append(current)
            visited.add(current)
            next_vertex = advance(current, previous, count)
            if next_vertex is None:
                break
            previous, current = current, next_vertex
        else:
            if current != start:
                continue
            next_vertex = advance(start, previous, counts[0])
            if next_vertex != following:
                continue
            barriers = {frozenset((a, b)) for a, b in zip(walk, walk[1:]+walk[:1])}
            pending, interior = [left[start, following]], set[int]()
            while len(pending) > 0:
                check()
                index = pending.pop()
                if index in interior:
                    continue
                interior.add(index)
                face = faces[index]
                for a, b in zip(face, face[1:]+face[:1]):
                    if frozenset((a, b)) not in barriers and (b, a) in left:
                        pending.append(left[b, a])
            # Reject walks enclosing the truncated atlas exterior or an extra rim.
            incidence: dict[frozenset[int], int] = {}
            for index in interior:
                face = faces[index]
                for a, b in zip(face, face[1:]+face[:1]):
                    edge = frozenset((a, b))
                    incidence[edge] = incidence.get(edge, 0)+1
            if {edge for edge, count in incidence.items() if count == 1} != barriers:
                continue
            vertices = walk + sorted({v for i in interior for v in faces[i]} - visited)
            mapping = {v: i for i, v in enumerate(vertices)}
            quads = tuple((mapping[a], mapping[b], mapping[c], mapping[d])
                          for a, b, c, d in (faces[i] for i in sorted(interior)))
            yield PoleGrid(tuple(points[v] for v in vertices), quads)
