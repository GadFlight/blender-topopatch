# SPDX-License-Identifier: CC0-1.0
"""Existing-edge Polygon routes over owned topology; no Blender element handles."""
from collections.abc import Callable
from dataclasses import dataclass, field
from heapq import heappop, heappush
from math import inf
import numpy as np
from mathutils import Vector
from .batch_data import Flags, MeshData, integer_list
from .geometry import CircleRetry, check_deadline
from . import batch_region_resolve
from . import batch_regions


@dataclass
class Graph:
    data: MeshData
    points: dict[int, Vector] = field(default_factory=dict)
    adjacency: dict[int, tuple[int, ...]] = field(default_factory=dict)
    usable: Flags = field(init=False)

    def __post_init__(self) -> None:
        self.data.index()
        self.usable = np.logical_and(~self.data.source.flags['.hide_edge'],
                                     np.diff(self.data.edge_faces.offsets) <= 2)

    def point(self, vertex: int) -> Vector:
        # Materialize only visited coordinates; retain mathutils rounding in route costs.
        if vertex not in self.points:
            self.points[vertex] = self.data.point(vertex)
        return self.points[vertex]

    def neighbors(self, vertex: int) -> tuple[int, ...]:
        if vertex not in self.adjacency:
            ends = self.data.source.edges
            self.adjacency[vertex] = tuple(
                ends.item(e, 1) if ends.item(e, 0) == vertex else ends.item(e, 0)
                for e in integer_list(self.data.vertex_edges.at(vertex)) if self.usable.item(e))
        return self.adjacency[vertex]

    def spacing(self, vertex: int) -> float:
        ends = self.data.source.edges
        edges = integer_list(self.data.vertex_edges.at(vertex))
        # BMEdge.calc_length returns float32, unlike Vector.length's Python float.
        return sum(float(np.float32((self.point(ends.item(e, 0))
                                     - self.point(ends.item(e, 1))).length))
                   for e in edges)/max(1, len(edges))


def side_route(graph: Graph, start: int, end: int, blocked: set[int], deadline: float | None,
               accept: Callable[[int], bool] | None = None) -> list[int]:
    """Prefer nearby existing edges; selected corners and previous sides cannot be bypassed."""
    direction = graph.point(end)-graph.point(start)
    length = direction.length
    spacing = graph.spacing(start)
    if length <= 1e-10:
        raise CircleRetry('Two polygon corners occupy the same position.')
    distances = {start: 0.}
    previous: dict[int, int] = {}
    queue = [(0., start)]
    while queue:
        check_deadline(deadline, 'routing polygon sides')
        cost, vertex = heappop(queue)
        if cost != distances[vertex]:
            continue
        if vertex == end:
            chain = [end]
            while chain[-1] != start:
                chain.append(previous[chain[-1]])
            return list(reversed(chain))
        adjacent = graph.neighbors(vertex)
        for other in adjacent:
            if (other in blocked or graph.data.hidden.item(other)
                    or (accept is not None and not accept(other))):
                continue
            t = (graph.point(other)-graph.point(start)).dot(direction)/(length*length)
            nearest = graph.point(start)+direction*min(1., max(0., t))
            gap = (graph.point(other)-nearest).length
            if gap > .5*length+spacing or t < -.25 or t > 1.25:
                continue
            candidate = cost+(graph.point(other)-graph.point(vertex)).length*(
                1+4*(gap/max(spacing, 1e-12))**2)
            if candidate < distances.get(other, inf):
                distances[other] = candidate
                previous[other] = vertex
                heappush(queue, (candidate, other))
    raise CircleRetry('No separate visible edge route connects these polygon corners. '
                      + 'Space the corners farther apart on one connected surface.')


def routed_sides(graph: Graph, corners: list[int], orbit: Callable[[int], dict[int, int]] | None,
                 deadline: float | None) -> list[list[int]]:
    """Route reflected side pairs together, keeping their interiors off shared seams."""
    pairs = list(zip(corners, corners[1:]+corners[:1]))
    corner_set = set(corners)
    side_keys = {frozenset(pair) for pair in pairs}
    maps = ({v: orbit(v) for v in corners} if orbit is not None else {})
    masks = [mask for mask in maps[corners[0]] if mask != 0 and
             {maps[v][mask] for v in corners} == corner_set] if maps else []
    routes: dict[frozenset[int], list[int]] = {}
    used: set[int] = set()
    for a, b in pairs:
        key = frozenset((a, b))
        if key in routes:
            continue
        paired = [mask for mask in masks if frozenset((maps[a][mask], maps[b][mask])) != key]
        # If a side and its image meet at a corner on a seam, no interior side
        # vertex may lie on that seam: it would belong to both side routes.
        first, second = graph.point(a), graph.point(b)
        halfspaces = [(axis, first[axis]+second[axis]) for axis in range(3)
                      if any(mask & (1 << axis) for mask in paired)
                      and first[axis]*second[axis] >= 0 and first[axis]+second[axis] != 0]
        def accept(vertex: int) -> bool:
            return vertex == b or all(graph.point(vertex)[axis]*sign > 0
                                       for axis, sign in halfspaces)
        side = side_route(graph, a, b, (corner_set|used)-{a, b}, deadline, accept)
        images = [side]
        if orbit is not None:
            for mask in paired:
                image = [orbit(v)[mask] for v in side]
                if (frozenset((image[0], image[-1])) not in side_keys
                        or any(graph.data.hidden.item(v) for v in image)
                        or any(w not in graph.neighbors(v)
                               for v, w in zip(image, image[1:]))):
                    raise CircleRetry('Mirrored polygon sides need matching visible existing '
                                      + 'edges.')
                images.append(image)
        for image in images:
            image_key = frozenset((image[0], image[-1]))
            if image_key in routes:
                continue
            if any(v in used or v in corner_set for v in image[1:-1]):
                raise CircleRetry('No separate symmetric routes fit these polygon sides.')
            routes[image_key] = image
            used.update(image[1:-1])
    return [routes[frozenset((a, b))] if routes[frozenset((a, b))][0] == a else
            list(reversed(routes[frozenset((a, b))])) for a, b in pairs]


def outline(data: MeshData, corners: list[int], axes: tuple[int, ...],
            orbit: Callable[[int], dict[int, int]] | None,
            deadline: float | None, *, damaged: bool = False) -> batch_regions.PolygonOutline:
    """Route and enclose on the immutable baseline, before coordinate fitting changes it.

    With `damaged`, the outline can enclose stray and missing faces, which only
    `polygon.selected_outline` accepts."""
    check_deadline(deadline, 'routing polygon sides')
    graph = Graph(data)
    sides = routed_sides(graph, corners, orbit, deadline)
    ring = [v for side in sides for v in side[:-1]]
    if len(set(ring)) != len(ring):
        raise CircleRetry('The polygon sides overlap. Select more widely separated corners.')
    ends = data.source.edges
    barriers = {e for a, b in zip(ring, ring[1:]+ring[:1])
                for e in integer_list(data.vertex_edges.at(a))
                if ends.item(e, 0) == b or ends.item(e, 1) == b}
    rows = (batch_region_resolve.enclosed_region(data, min(barriers), barriers, deadline,
                allow_holes=True, allow_hidden_border=False, expand=False) if damaged else
            batch_regions.smallest_enclosure(data, min(barriers), barriers, deadline))
    faces = None if rows is None or rows.boundary != barriers else rows.faces
    if faces is None and damaged:
        faces = batch_region_resolve.within(data, barriers, deadline)
    if faces is None:
        raise CircleRetry('The routed sides do not enclose one filled patch without holes. '
                          + 'Select corners around a single visible surface region.')
    return batch_regions.PolygonOutline(tuple(corners), axes, tuple(tuple(side) for side in sides),
                   frozenset(faces))
