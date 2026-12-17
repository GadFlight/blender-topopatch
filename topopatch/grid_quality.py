# SPDX-License-Identifier: CC0-1.0
"""Rank rectangular fills by through-paths, joined valence, flow and sampled distortion."""
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from functools import cached_property
from heapq import heapify, heappop
from math import acos, log, pi
from statistics import median
from mathutils import Vector
from .geometry import check_deadline, segments_cross
from .selection_goal import symmetry_points
from .adaptive_input import Graph
from .batch_layout import grid_position as grid_position
from .adaptive_topology import Point

type Pair = tuple[int, int]


@dataclass(frozen=True)
class GridHints:
    symmetric: tuple[Pair, ...] = ()

    def remap(self, order: list[int]) -> 'GridHints':
        indices = {old: new for new, old in enumerate(order)}
        return GridHints(tuple((indices[a], indices[b]) for a,
                               b in self.symmetric if a in indices and b in indices))


def point_hints(ring: list[Vector]) -> GridHints:
    center = sum(ring, Vector()) / len(ring)
    axes, tolerance = symmetry_points(ring, center, max((v-center).length for v in ring))
    pairs: list[Pair] = []
    for axis in axes:
        seam = [i for i, vertex in enumerate(ring) if abs(vertex[axis]) <= tolerance]
        if len(seam) == 2:
            pairs.append((seam[0], seam[1]))
    return GridHints(symmetric=tuple(pairs))


def graph_hints(graph: Graph, ring: tuple[int,...]) -> GridHints:
    return point_hints([Vector(p) for p in graph.rim_points(ring)])


def grid_address(index: int, width: int, height: int) -> Pair:
    if index <= width:
        return index, 0
    if index <= width + height:
        return width, index - width
    if index <= 2*width + height:
        return 2*width + height - index, height
    return 0, 2*(width+height) - index


def continues(pair: Pair, start: int, width: int, count: int) -> bool:
    height = count // 2 - width
    a = grid_address((pair[0]-start) % count, width, height)
    b = grid_address((pair[1]-start) % count, width, height)
    return ((a[0] == b[0] and 0 < a[0] < width and {a[1], b[1]} == {0, height})
            or (a[1] == b[1] and 0 < a[1] < height and {a[0], b[0]} == {0, width}))


def continuity_cost(hints: GridHints, start: int, width: int, count: int) -> float:
    """Prefer continuous grid rows through inferred symmetry seams."""
    return (2*sum(not continues(pair,start,width,count) for pair in hints.symmetric)
            / max(1,len(hints.symmetric)))


type RimFacts = tuple[list[Vector],list[list[Vector]],list[int],list[bool],
                     tuple[tuple[Point,...],...]]


class Rim:
    """Fixed input graph; materialize general facts only when a consumer requests them."""
    _captured: RimFacts | None
    _graph: Graph | None
    _ring: tuple[int, ...]

    def __init__(self, points: list[Vector], outside: list[list[Vector]], degrees: list[int],
                 open_edges: list[bool], neighbors: tuple[tuple[Point,...],...] = ()
                 ) -> None:
        self._captured = (points, outside, degrees, open_edges, neighbors)
        self._graph = None
        self._ring = ()

    def __len__(self) -> int:
        return len(self._ring) if self._captured is None else len(self._captured[0])

    @cached_property
    def points(self) -> list[Vector]:
        if self._captured is not None:
            return self._captured[0]
        assert self._graph is not None
        return [Vector(p) for p in self._graph.rim_points(self._ring)]

    @property
    def outside(self) -> list[list[Vector]]:
        return self.exported[1]

    @property
    def degrees(self) -> list[int]:
        return self.exported[2]

    @property
    def open_edges(self) -> list[bool]:
        return self.exported[3]

    @property
    def neighbors(self) -> tuple[tuple[Point,...],...]:
        return self.exported[4]

    @classmethod
    def from_graph(cls, graph: Graph, count: int) -> 'Rim':
        return cls.from_ring(graph, tuple(range(count)))

    @classmethod
    def from_ring(cls, graph: Graph, ring: tuple[int, ...]) -> 'Rim':
        result = cls([],[],[],[])
        result._captured,result._graph,result._ring = None,graph,ring
        return result

    @cached_property
    def exported(self) -> RimFacts:
        if self._captured is not None:
            return self._captured
        graph,ring = self._graph,self._ring
        assert graph is not None
        points = [Vector(graph.points[v]) for v in ring]
        boundary = set(ring)
        used = {frozenset((a, b)) for face in graph.faces for a, b in zip(face, face[1:]+face[:1])}
        neighbors = tuple(tuple(graph.points[other]
            for other in graph.disk[v] if other not in boundary) for v in ring)
        return (points,
            [[Vector(graph.points[other])-points[i] for other in graph.disk[v]
              if other not in boundary] for i, v in enumerate(ring)],
            [len(graph.disk[v]) for v in ring],
            [any(
                frozenset((v, other)) not in used for other in (ring[i-1], ring[(i+1) % len(ring)]))
             for i, v in enumerate(ring)], neighbors)



def geometry_score(source: Rim, start: int, width: int, normal: Vector
                   ) -> tuple[float, float, float, float]:
    ring = source.points
    count, height = len(ring), len(ring) // 2 - width
    points = ring[start:] + ring[:start]
    turns: list[float] = []
    distortion: list[float] = []
    # Use the same boundary samples for every candidate, and include all four
    # corners: omitting terminated connections falsely rewards thin ribbon grids.
    samples = {(index-start) % count for index in range(0,count,max(1,count//32))}
    samples.update((0,width,width+height,2*width+height))
    for index in sorted(samples):
        i, j = grid_address(index, width, height)
        vertex = points[index]
        corner = i in (0,width) and j in (0,height)
        ni, nj = (i, 1 if j == 0 else height-1) if j in (0,height) else (1 if i == 0 else width-1,
                                                                         j)
        inside = grid_position(points,width,ni,nj) - vertex
        inside -= normal * inside.dot(normal)
        for direction in source.outside[(start+index) % count]:
            outside = direction - normal * direction.dot(normal)
            if corner:
                # No edge enters the patch at a grid corner. It is a terminated
                # through-connection even if the rim edges themselves look smooth.
                turns.append(pi)
            elif inside.length_squared > 0 and outside.length_squared > 0:
                cosine = -inside.normalized().dot(outside.normalized())
                turns.append(acos(max(-1.0,min(1.0,cosine))))
                distortion.append(abs(log(inside.length / outside.length)))
    for fu in (.1, .5, .9):
        for fv in (.1, .5, .9):
            i, j = min(width-1, int(fu*width)), min(height-1, int(fv*height))
            origin = grid_position(points,width,i,j)
            u = grid_position(points,width,i+1,j) - origin
            v = grid_position(points,width,i,j+1) - origin
            if min(u.length, v.length) == 0 or u.cross(v).dot(normal) <= 0:
                distortion.append(100.0)
            else:
                distortion.append(
                    abs(log(u.length / v.length)) + abs(u.normalized().dot(v.normalized())))
    # Treat small angular differences as ties so numerical noise cannot buy
    # significantly worse quads. Ten degrees is an experimental comparison bin.
    return (round(max(turns, default=0) / (pi/18)),
            round(sum(turns) / max(1,len(turns)) / (pi/18)), max(distortion, default=0),
            sum(distortion) / max(1,len(distortion)))


def preview_valid(points: list[Vector], width: int, normal: Vector) -> bool:
    """Reject crossed rim cells before allocating thousands of interior vertices and faces."""
    height = len(points) // 2 - width
    cells = {(i,j) for i in range(width) for j in (0,height-1)}
    cells.update((i,j) for j in range(height) for i in (0,width-1))
    cells.update((min(width-1,int(u*width)),min(height-1,int(v*height)))
                 for u in (.1,.5,.9) for v in (.1,.5,.9))
    axis = (points[1]-points[0]).normalized()
    other = normal.cross(axis)
    positions: dict[Pair, tuple[float,float]] = {}
    for i, j in sorted(cells):
        addresses = [(i,j),(i+1,j),(i+1,j+1),(i,j+1)]
        for address in addresses:
            if address not in positions:
                co = grid_position(points,width,*address)-points[0]
                positions[address] = (co.dot(axis),co.dot(other))
        a,b,c,d = [positions[address] for address in addresses]
        area = sum(p[0]*q[1]-p[1]*q[0] for p,q in ((a,b),(b,c),(c,d),(d,a)))
        if area <= 0 or segments_cross(a,b,c,d) or segments_cross(b,c,d,a):
            return False
    return True


def ranked_points(source: Rim, deadline: float | None, hints: GridHints, *,
                  density_target: float | None = None,
                  relax: bool = False,
                  compatible: Callable[[int,int],bool] | None = None) -> Iterator[Pair]:
    """Shortlist by density and topology, then balance flow against sampled quad quality."""
    ring = source.points
    count, half = len(ring), len(ring) // 2
    center = sum(ring, Vector()) / count
    normal = sum(((a-center).cross(b-center) for a, b in zip(ring, ring[1:]+ring[:1])),
                 Vector()).normalized()
    area = abs(
        sum((a-center).cross(b-center).dot(normal) for a, b in zip(ring,ring[1:]+ring[:1]))) / 2
    spacing = median((a-b).length for a,b in zip(ring,ring[1:]+ring[:1]))
    target_cells = max(1.0,min((half//2)*(half-half//2),area / max(spacing**2,1e-20)))
    base = 0
    delta: list[int] = []
    corner_cost: list[float] = []
    for i, vertex in enumerate(ring):
        previous, following = ring[i-1], ring[(i+1) % count]
        angle = (previous-vertex).normalized().dot((following-vertex).normalized())
        # Straight runs read float noise as tiny signed turns; count them as convex so
        # both engines classify them alike.
        convex = ((vertex-previous).cross(following-vertex).dot(normal)
                  > -1e-3*(vertex-previous).length*(following-vertex).length)
        open_boundary = source.open_edges[i]
        expected = (2 if convex and angle > -.5 else 3) if open_boundary else 4
        degree = source.degrees[i]
        base += (degree+1-expected)**2
        delta.append((degree-expected)**2 - (degree+1-expected)**2)
        corner_cost.append(abs(angle) + (0 if convex else 1))
    candidates: list[tuple[float, float, int, int]] = []
    for width in range(1, half//2 + 1):
        check_deadline(deadline, 'ranking grid connectivity')
        height = half - width
        density = abs(log(width*height / target_cells))
        for start in range(width if width == height else half):
            corners = [(start+i) % count for i in (0,width,half,half+width)]
            poles = base + sum(delta[i] for i in corners)
            structural = (2*poles/count + continuity_cost(hints,start,width,count) + 4*density)
            rough = structural + .15*sum(corner_cost[i] for i in corners)
            candidates.append((rough, structural, start, width))
    if density_target is not None:
        for _,_,start,width in sorted(candidates,key=lambda c:(abs(c[3]*(half-c[3])-density_target),c))[:12]:
            yield start,width
        return
    heapify(candidates)
    while len(candidates) > 0:
        ranked: list[tuple[float, int, int]] = []
        for _ in range(min(32, len(candidates))):
            _, structural, start, width = heappop(candidates)
            check_deadline(deadline, 'ranking grid flow')
            if compatible is not None and not compatible(start,width):
                continue
            ordered = ring[start:] + ring[:start]
            if not relax and not preview_valid(ordered,width,normal):
                continue
            worst_turn, mean_turn, worst_shape, mean_shape = geometry_score(source, start, width,
                                                                            normal)
            score = (structural + .25*worst_turn/9 + mean_turn/9 + 2*worst_shape + mean_shape)
            ranked.append((score,start,width))
        for _, start, width in sorted(ranked):
            yield start, width
