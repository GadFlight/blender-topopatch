"""Curve-following existing-edge routes over owned arrays, retaining one completed result."""
from dataclasses import dataclass, field, replace
from heapq import heappop, heappush
from math import inf
import numpy as np
from mathutils import Vector
from mathutils.kdtree import KDTree
from .geometry_core import remaining_seconds, native_call
from .batch_data import Flags, FloatVector, Incidence, MeshData, integer_list
from .geometry import PatchProblem, check_deadline
from .analysis_engine import (NativePathContext, NativePathResult, NativeRegionContext,
                              current_engine)
from .batch_boundary import native_refusal

HALF_OVERLAP = 0.15


@dataclass(frozen=True)
class Route:
    vertices: tuple[int, ...]
    fractions: tuple[float, ...] | None = None


@dataclass
class Context:
    data: MeshData
    points: dict[int, Vector] = field(default_factory=dict)
    adjacent: dict[int, tuple[tuple[int, float], ...]] = field(default_factory=dict)
    junctions: Flags = field(init=False)
    hidden: Flags = field(init=False)
    vertex_edges: Incidence = field(init=False)
    faces: tuple[tuple[int, ...], ...] = ()
    lengths: FloatVector = field(init=False)
    corridor_key: frozenset[int] = frozenset()
    corridor_rows: frozenset[int] = frozenset()
    step_key: tuple[int, ...] = ()
    has_steps: bool = False
    route_key: tuple[tuple[int, ...], bytes] | None = None
    result: Route | None = None
    native_context: NativePathContext | None = field(default=None,repr=False)
    native_result: NativePathResult | None = field(default=None,repr=False)
    native_source: NativeRegionContext | None = field(default=None,repr=False)
    native_guide: tuple[int,...] = ()

    def point(self, vertex: int) -> Vector:
        if vertex not in self.points:
            self.points[vertex] = self.data.point(vertex)
        return self.points[vertex]

    def stepped(self, guide: list[int]) -> bool:
        key = tuple(guide)
        if key != self.step_key:
            native = self.data.native_regions()
            if native is not None:
                self.has_steps = native.path_stepped(guide, None)
                self.step_key = key
                return self.has_steps
            selected = np.zeros(len(self.data.source.positions), dtype=np.bool_)
            selected[guide] = True
            edges = self.data.source.edges
            chosen = edges[selected[edges[:, 0]] & selected[edges[:, 1]]]
            pairs = {frozenset((chosen.item(i, 0), chosen.item(i, 1))) for i in range(len(chosen))}
            self.has_steps = any(frozenset((a, b)) not in pairs for a, b in zip(guide, guide[1:]))
            self.step_key = key
        return self.has_steps

    def corridor(self, guide: list[int]) -> frozenset[int]:
        key = frozenset(guide)
        if key != self.corridor_key:
            _ = self.data.face_rows()
            source = self.data.source
            selected = np.zeros(len(source.positions), dtype=np.bool_)
            selected[guide] = True
            touched = np.bincount(self.data.corner_faces,
                weights=selected[source.corner_vertices], minlength=len(source.face_offsets)-1) > 0
            visible = np.logical_and(touched, ~source.flags['.hide_poly'])
            selected[source.corner_vertices[visible[self.data.corner_faces]]] = True
            self.corridor_rows = frozenset(integer_list(np.flatnonzero(selected).astype(np.int32)))
            hidden = source.flags['.hide_vert'].copy()
            hidden_corners = source.flags['.hide_poly'][self.data.corner_faces]
            hidden[source.corner_vertices[hidden_corners]] = True
            self.hidden = hidden
            counts = np.bincount(source.corner_edges, minlength=len(source.edges))
            junctions = np.zeros(len(source.positions), dtype=np.bool_)
            junctions[source.edges[counts > 2].reshape(-1)] = True
            self.junctions = junctions
            incident = selected[source.edges[:, 0]] | selected[source.edges[:, 1]]
            edges = np.flatnonzero(incident).astype(np.int32)
            ends = source.edges[edges]
            self.vertex_edges = Incidence.build(ends.reshape(-1), np.repeat(edges, 2),
                                                len(source.positions))
            touching = np.bincount(self.data.corner_faces,
                weights=selected[source.corner_vertices], minlength=len(source.face_offsets)-1) > 0
            self.faces = tuple(tuple(integer_list(self.data.corners(f)))
                               for f in integer_list(np.flatnonzero(touching).astype(np.int32)))
            # Match BMEdge.calc_length float32 operations, in one corridor-wide batch.
            delta = source.positions[ends[:, 1]] - source.positions[ends[:, 0]]
            self.lengths = np.zeros(len(source.edges), dtype=np.float32)
            self.lengths[edges] = np.sqrt(delta[:, 0]**2 + delta[:, 1]**2 + delta[:, 2]**2)
            self.corridor_key = key
        return self.corridor_rows

    def neighbors(self, vertex: int) -> tuple[tuple[int, float], ...]:
        if vertex not in self.adjacent:
            source = self.data.source
            rows = [e for e in integer_list(self.vertex_edges.at(vertex))
                    if not source.flags['.hide_edge'].item(e)]
            ends = source.edges
            self.adjacent[vertex] = tuple((ends.item(e, 1) if ends.item(e, 0) == vertex
                else ends.item(e, 0), self.lengths.item(e)) for e in rows)
        return self.adjacent[vertex]

    def route(self, guide: list[int], curve: list[Vector],
              deadline: float | None, *, keep_stations: bool = True) -> Route:
        check_deadline(deadline, 'choosing existing edges for the path')
        coordinates = np.array([tuple(co) for co in curve], dtype=np.float32)
        key = tuple(guide), coordinates.tobytes()
        native = self.data.native_regions(deadline)
        if native is not None:
            engine = current_engine()
            assert engine is not None
            def seconds() -> float | None:
                return remaining_seconds(deadline)
            with native_call('choosing existing edges for the path', refusal=native_refusal):
                if (self.native_context is None or self.native_source is not native or
                        self.native_guide != tuple(guide)):
                    self.native_context = native.path_context(guide,seconds())
                    self.native_source, self.native_guide = native, tuple(guide)
                    self.route_key, self.result, self.native_result = None, None, None
                if key != self.route_key or self.result is None:
                    self.native_result = self.native_context.route(
                        [(p.x,p.y,p.z) for p in curve],seconds())
                    self.route_key, self.result = key, Route(tuple(self.native_result.vertices))
                if keep_stations and self.result.fractions is None:
                    assert self.native_result is not None
                    self.result = replace(self.result,
                        fractions=tuple(self.native_result.stations(seconds())))
            check_deadline(deadline, 'choosing existing edges for the path')
            return self.result
        if key != self.route_key or self.result is None:
            chain = edge_route(self, guide, curve, deadline)
            result = Route(tuple(chain), tuple(route_fractions(self, guide, chain))
                           if keep_stations else None)
            check_deadline(deadline, 'choosing existing edges for the path')
            self.route_key, self.result = key, result
        if keep_stations and self.result.fractions is None:
            self.result = replace(self.result,
                fractions=tuple(route_fractions(self, guide, list(self.result.vertices))))
        check_deadline(deadline, 'choosing existing edges for the path')
        return self.result


def route_fractions(context: Context, guide: list[int], route: list[int]) -> list[float]:
    """Retain guide stations instead of letting staircase length slide the fitted targets.

    Shared vertices anchor their original fractions. New route vertices interpolate
    within each anchored span, so diagonal detours do not shift later guide vertices.
    Closed routes may choose another seam; unwrap its stations for interpolation.
    """
    closed = guide[0] == guide[-1]
    lengths = [0.0]
    for a, b in zip(guide, guide[1:]):
        lengths.append(lengths[-1] + (context.point(b) - context.point(a)).length)
    stations = {v: d / lengths[-1] for v, d in zip(guide, lengths)}
    stations[guide[0]] = 0.0
    count = len(route) - int(closed)
    anchors = [(i, stations[v]) for i, v in enumerate(route[:count]) if v in stations]
    if closed:
        unwrapped: list[tuple[int, float]] = []
        offset = 0.0
        for i, value in anchors:
            if unwrapped and value + offset <= unwrapped[-1][1]:
                offset += 1.0
            unwrapped.append((i, value + offset))
        anchors = [(unwrapped[-1][0] - count, unwrapped[-1][1] - 1.0),
                   *unwrapped, (unwrapped[0][0] + count, unwrapped[0][1] + 1.0)]
    if any(b[1] <= a[1] for a, b in zip(anchors, anchors[1:])):
        raise PatchProblem.from_indices('The existing edge route reverses the selected guide. '
                           + 'Select a path with a consistent route through these faces.',
                           set(route))
    fractions = [0.0] * len(route)
    for (a, start), (b, end) in zip(anchors, anchors[1:]):
        distances = [(context.point(route[(i+1) % count])-context.point(route[i % count])).length
                     for i in range(a, b)]
        # Collapsed route edges still need distinct targets, as unrouted paths do.
        minimum = .02 * sum(distances) / len(distances) or 1.0
        spans = [0.0]
        for distance in distances:
            spans.append(spans[-1] + max(distance, minimum))
        for i in range(max(0, a), min(len(route) - 1, b) + 1):
            fractions[i] = start + (end - start) * spans[i - a] / spans[-1]
    return fractions


def edge_route(context: Context, guide: list[int], curve: list[Vector],
               deadline: float | None) -> list[int]:
    """Choose the existing-edge chain nearest the curve through the faces around the guide.

    Guide vertices are where the curve was fitted, not a list the chain must visit: a
    diagonal zigzag has no edge chain through every one of its vertices that leaves each
    crossed face a free corner, so the chain keeps the vertices it can reach along the
    curve and the rest follow through the surrounding repair. A chain that would run
    around every corner of a face is refused, because that face would flatten.
    """
    closed = guide[0] == guide[-1]
    corridor = context.corridor(guide)
    ends = {guide[0], guide[-1]}
    allowed = {v for v in corridor if v in ends or not (
        context.hidden.item(v) or context.junctions.item(v))}
    tree = KDTree(len(curve))
    for i, point in enumerate(curve):
        tree.insert(point, i)
    tree.balance()
    gap: dict[int, float] = {}
    station: dict[int, float] = {}
    for vertex in allowed:
        _, index, distance = tree.find(context.point(vertex))
        assert index is not None and distance is not None
        gap[vertex] = distance
        station[vertex] = index / (len(curve) - 1)
    # One mesh edge advances about 1/len(guide) along the curve. A larger jump is a
    # shortcut, such as stepping straight from an open path's start to its adjacent end
    # or across the inside of a loop, so the route must progress along the curve. The
    # guide's own widest step sets a floor: a route cannot be finer than its guide.
    guide_stations = [station[v] for v in guide if v in allowed]
    advances = [abs(b - a) for a, b in zip(guide_stations, guide_stations[1:])]
    widest = max((min(step, 1 - step) if closed else step for step in advances), default=0.0)
    jump_limit = max(0.05, 3 / len(guide), 1.5 * widest)

    def unreachable(start: int, goal: int) -> PatchProblem:
        return _unreachable(context, start, goal, corridor)

    if not closed:
        chain = _nearest_route(context, guide[0], guide[-1], allowed, gap, station,
                               jump_limit, False, deadline)
        if chain is None:
            raise unreachable(guide[0], guide[-1])
    else:
        # Join the halves at guide vertices lying on the curve. Forcing the seam through
        # an arbitrary guide vertex, such as a sharp tip the curve bypasses, would make
        # the chain double back around that tip's face.
        usable = [v for v in guide[:-1] if v in allowed]
        if len(usable) == 0:
            raise unreachable(guide[0], guide[-1])
        start = min(usable, key=lambda v: (gap[v], v))

        def offset(vertex: int) -> float:
            return (station[vertex] - station[start]) % 1.0

        middle = min(usable, key=lambda v: (round(abs(offset(v) - 0.5), 1), gap[v], v))
        offsets = {v: offset(v) for v in allowed}
        first_half = {v for v in allowed if offsets[v] <= 0.5 + HALF_OVERLAP} | {start, middle}
        outward = _nearest_route(context, start, middle, first_half, gap, offsets, jump_limit, True,
                                 deadline)
        if outward is None:
            raise unreachable(start, middle)
        second_half = {v for v in allowed
                       if offsets[v] >= 0.5 - HALF_OVERLAP or offsets[v] <= HALF_OVERLAP / 3}
        second_half.difference_update(outward[1:-1])
        second_half.update((middle, start))
        homeward = _nearest_route(context, middle, start, second_half, gap, offsets,
                                  jump_limit, True, deadline)
        if homeward is None:
            raise unreachable(middle, start)
        # Goals are sampled from the curve's own start, so the published loop begins at
        # the chain vertex nearest that point and runs in the curve's direction.
        loop = [*outward, *homeward[1:-1]]
        first = min(range(len(loop)), key=lambda i: (station[loop[i]], loop[i]))
        loop = loop[first:] + loop[:first]
        chain = [*loop, loop[0]]
    # A face flattens only when the chain runs through all its corners consecutively; a
    # face bridging two parts of a loop keeps its shape when its corners move to the curve.
    loop = chain[:-1] if closed else chain
    positions = {vertex: i for i, vertex in enumerate(loop)}
    flattened: set[int] = set()
    for corners in context.faces:
        if not all(corner in positions for corner in corners):
            continue
        ordered = sorted(positions[corner] for corner in corners)
        spans = [b - a for a, b in zip(ordered, ordered[1:])]
        if closed:
            spans.append(ordered[0] + len(loop) - ordered[-1])
            contiguous = sum(1 for span in spans if span == 1) >= len(ordered) - 1
        else:
            contiguous = all(span == 1 for span in spans)
        if contiguous:
            flattened.update(corners)
    if len(flattened) > 0:
        raise PatchProblem.from_indices(
            'The edge chain chosen along this curve runs around every corner of a '
            + 'face, which would flatten that face onto the path. Show Problem Vertices selects '
            + 'its corners; select a path that does not wrap it, or use Topopatch or Relax Patch '
            + 'when the outline needs new edges.', flattened)
    return chain


def _unreachable(context: Context, start: int, goal: int, corridor: frozenset[int]) -> PatchProblem:
    """Name only the blockers actually present around the guide."""
    blockers: list[str] = []
    if any(context.hidden.item(v) for v in corridor):
        blockers.append('hidden geometry')
    if any(context.junctions.item(v) for v in corridor):
        blockers.append('edges shared by more than two faces')
    detail = ('The corridor contains ' + ', '.join(blockers) + '. ' if len(blockers) > 0 else
              'No existing edge chain follows the curve closely enough between them. ')
    return PatchProblem.from_indices(
        'This face-stepped path has no usable route along visible edges between '
        + 'two of its vertices; Show Problem Vertices selects them. ' + detail
        + 'No geometry was changed.', {start, goal})


def _nearest_route(context: Context, start: int, goal: int, allowed: set[int],
                   gap: dict[int, float], station: dict[int, float], jump_limit: float,
                   cyclic: bool, deadline: float | None) -> list[int] | None:
    """Least-cost simple path over visible edges; cost is distance from the curve plus length.

    Steps may not jump more than `jump_limit` along the curve, so the route follows it.
    """
    # Use the same search direction if endpoint rows were renumbered.
    reversed_route = tuple(context.point(start)) > tuple(context.point(goal))
    if reversed_route:
        start, goal = goal, start
    best = {start: 0.0}
    previous: dict[int, int] = {}
    heap: list[tuple[float, tuple[float, ...], int]] = [(0.0, tuple(context.point(start)), start)]
    visits = 0
    while len(heap) > 0:
        visits += 1
        if visits % 256 == 0:
            check_deadline(deadline, 'choosing existing edges for the path')
        cost, _, vertex = heappop(heap)
        if vertex == goal:
            break
        if cost > best[vertex]:
            continue
        for other, length in context.neighbors(vertex):
            if other not in allowed:
                continue
            jump = abs(station[other] - station[vertex])
            if (min(jump, 1 - jump) if cyclic else jump) > jump_limit:
                continue
            total = cost + gap[other] + 0.1 * length
            if total < best.get(other, inf):
                best[other] = total
                previous[other] = vertex
                heappush(heap, (total, tuple(context.point(other)), other))
    if goal not in previous:
        return None
    route = [goal]
    while route[-1] != start:
        route.append(previous[route[-1]])
    if not reversed_route:
        route.reverse()
    return route
