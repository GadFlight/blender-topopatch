# SPDX-License-Identifier: CC0-1.0
"""Grow regular quad patches from the remaining face counts at a 3D rim."""
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from mathutils import Vector
from .geometry import check_deadline
from . import adaptive_input, batch_diffusion, batch_trials
from .grid_quality import GridHints, Pair


@dataclass(frozen=True)
class ClippedGrid:
    boundary: int
    points: list[Vector]
    cells: list[tuple[int, ...]]

    def continuity_cost(self, hints: GridHints) -> float:
        # Across a regular interior vertex only one edge is opposite the incoming edge.
        neighbors: list[set[int]] = [set() for _ in self.points]
        beside: dict[Pair, set[int]] = {}
        for face in self.cells:
            for i, v in enumerate(face):
                a, b = face[i-1], face[(i+1)%4]
                neighbors[v].update((a, b))
                beside.setdefault((v, a), set()).add(b)
                beside.setdefault((v, b), set()).add(a)
        def connected(a: int, b: int) -> bool:
            for start in neighbors[a]:
                if len(beside[a, start]) != 2:
                    continue
                u, v = a, start
                while v >= self.boundary:
                    u, v = v, next(iter(neighbors[v] - beside[v, u] - {u}))
                if v == b:
                    return True
            return False
        broken = sum(not connected(a, b) for a, b in hints.symmetric)
        return 2 * broken / max(1, len(hints.symmetric))


def advance(ring: list[Vector], remaining: list[int], deadline: float | None,
            project: Callable[[Vector], Vector | None]) -> ClippedGrid | None:
    n = len(ring)
    if (n < 4 or n%2 or len(remaining) != n or sum(remaining) != 2*n-4
            or any(k < 1 or k > 3 for k in remaining)):
        return None
    front = list(range(n))
    points = ring.copy()
    faces: list[tuple[int, ...]] = []
    # A one-face corner fixes three corners of a quad. Two consecutive
    # one-face corners fix all four and close a strip without adding a vertex.
    while len(front) > 4:
        check_deadline(deadline, 'advancing quad rows')
        if len(faces) >= min(65536, n*n//16):
            return None
        best: tuple[bool, float, int] | None = None
        for i, b in enumerate(front):
            if remaining[b] != 1:
                continue
            a, c = front[i-1], front[(i+1)%len(front)]
            if remaining[a] == 1:
                continue
            key = remaining[c] != 1, (points[a]-points[c]).length_squared, i
            if best is None or key < best:
                best = key
        if best is None:
            return None
        grow, _, i = best
        a, b, c = front[i-1], front[i], front[(i+1)%len(front)]
        if grow:
            d = len(points)
            point = project(points[a]+(points[c]-points[b]))
            if point is None:
                return None
            points.append(point)
            remaining.append(4)
            front[i] = d
        else:
            d = front[(i+2)%len(front)]
            if remaining[d] == 1:
                return None
            del front[i]
            del front[i%len(front)]
        faces.append((a, b, c, d))
        for v in faces[-1]:
            remaining[v] -= 1
    if any(remaining[v] != 1 for v in front):
        return None
    faces.append(tuple(front))
    return ClippedGrid(n, points, faces)


def infer_fans(fans: adaptive_input.Fans, ring: list[Vector],
               deadline: float | None) -> ClippedGrid | None:
    if not fans.eligible or not fans.open_rim:
        return None
    layout = advance(ring, [4-k for k in fans.counts], deadline, lambda p: p)
    if layout is None:
        return None
    for face in layout.cells:
        check_deadline(deadline, 'checking cropped grid attachments')
        if any(frozenset((face[i-1], v)) in fans.chords for i, v in enumerate(face)):
            return None
    return layout


def owned(ring: list[Vector], layout: ClippedGrid,
          deadline: float | None) -> batch_trials.Layout:
    points = diffuse(ring, len(layout.points), layout.cells, deadline)
    return batch_trials.Layout(len(ring), points, layout.cells)


def diffuse(ring: list[Vector], count: int, faces: Sequence[tuple[int,...]],
            deadline: float | None) -> list[Vector]:
    n = len(ring)
    neighbors: list[set[int]] = [set() for _ in range(count)]
    for face in faces:
        for i, v in enumerate(face):
            neighbors[v].update((face[i-1], face[(i+1)%4]))
    diffusion = batch_diffusion.Context()
    movable = list(range(n, len(neighbors)))
    diffusion.extend([(0.,0.,0.)]*len(neighbors), [(i, sorted(neighbors[i])) for i in movable])
    tolerance = max((p-ring[0]).length for p in ring)*1e-7
    moved = diffusion.solve_positions(movable, dict(enumerate(ring)), tolerance, deadline)
    points = [p.copy() for p in ring] + [moved[i] for i in movable]
    return points
