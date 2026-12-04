"""Owned region selection and bounded face traversal over captured topology arrays."""
from collections import deque
from collections.abc import Iterator
from dataclasses import dataclass, field, replace
from functools import cached_property
import numpy as np
from .geometry_core import remaining_seconds, native_call
from .batch_data import Flags, MeshData, integer_list
from .geometry import check_deadline
from .analysis_engine import NativePolygonInput

type Region = tuple[tuple[int, ...], frozenset[int]]
type Band = tuple[tuple[tuple[int, ...], ...], frozenset[int]]


def edges_close_selection(data: MeshData) -> bool:
    source = data.source
    selected = source.flags['.select_vert'] & ~source.flags['.hide_vert']
    edges = source.edges[source.flags['.select_edge'] & ~source.flags['.hide_edge']]
    degree = np.bincount(edges.reshape(-1), minlength=len(source.positions))
    return bool(np.any(selected) and np.all(np.equal(degree[selected], 2)))


@dataclass(frozen=True)
class PolygonOutline:
    corners: tuple[int, ...]
    axes: tuple[int, ...]
    _sides: tuple[tuple[int, ...], ...] | None
    _faces: frozenset[int] | None
    native: NativePolygonInput | None = field(default=None,compare=False,repr=False)

    @cached_property
    def sides(self) -> tuple[tuple[int, ...], ...]:
        if self._sides is not None:
            return self._sides
        assert self.native is not None
        return tuple(tuple(side) for side in self.native.sides())

    @cached_property
    def faces(self) -> frozenset[int]:
        if self._faces is not None:
            return self._faces
        assert self.native is not None
        return frozenset(self.native.faces())


@dataclass
class Selection:
    """Cache source selections only; bind their rows before any topology/flag mutation."""
    data: MeshData
    polygon: PolygonOutline | None = None
    bands_ready: bool = False
    bands: tuple[Band, ...] | None = None
    regions: dict[tuple[bool, bool], tuple[Region, ...]] = field(default_factory=dict)


def selected_edges(data: MeshData) -> set[int]:
    source = data.source
    visible: Flags = np.logical_not(source.flags['.hide_vert'])
    mask: Flags = np.logical_and(source.flags['.select_edge'], ~source.flags['.hide_edge'])
    selected_ends: Flags = np.asarray(np.all(visible[source.edges], axis=1), dtype=np.bool_)
    mask = np.logical_and(mask, selected_ends)
    return set(integer_list(np.flatnonzero(mask).astype(np.int32)))


def edge_components(data: MeshData, edges: set[int], deadline: float | None
                    ) -> Iterator[set[int]]:
    """Build adjacency for the selected edges only, retaining minimum-index seed order."""
    adjacent: dict[int, set[int]] = {}
    for edge in sorted(edges):
        for vertex in (data.source.edges.item(edge, 0), data.source.edges.item(edge, 1)):
            adjacent.setdefault(vertex, set()).add(edge)
    pending = set(edges)
    while len(pending) > 0:
        check_deadline(deadline, 'finding selected patches')
        seed = min(pending)
        reached, stack = {seed}, [seed]
        pending.remove(seed)
        while len(stack) > 0:
            check_deadline(deadline, 'following selected boundaries')
            current = stack.pop()
            for vertex in (data.source.edges.item(current, 0), data.source.edges.item(current, 1)):
                neighbors = adjacent[vertex] & pending
                pending.difference_update(neighbors)
                reached.update(neighbors)
                stack.extend(neighbors)
        yield reached


def face_components(data: MeshData, faces: set[int], deadline: float | None = None, *,
                    stage: str = 'finding selected patches') -> Iterator[set[int]]:
    data.index_neighbors()
    pending = set(faces)
    while len(pending) > 0:
        seed = min(pending)
        reached, stack = {seed}, [seed]
        pending.remove(seed)
        while len(stack) > 0:
            check_deadline(deadline, stage)
            for neighbor in data.adjacent_faces(stack.pop()):
                if neighbor in pending:
                    pending.remove(neighbor)
                    reached.add(neighbor)
                    stack.append(neighbor)
        yield reached


def largest_selection(selection: Selection, domain: int) -> Selection:
    """Restrict the owned planning flags to the winning component and its incidence."""
    data = selection.data
    rows = largest_patch(data, domain)
    if not rows:
        return selection
    source = data.source
    flags = dict(source.flags)
    verts = np.zeros(len(source.positions), dtype=np.bool_)
    edges = np.zeros(len(source.edges), dtype=np.bool_)
    faces = np.zeros(len(source.face_offsets)-1, dtype=np.bool_)
    if domain == 2:
        faces[rows] = True
        corners = np.repeat(faces, np.diff(source.face_offsets))
        edges[source.corner_edges[corners]] = True
        verts[source.corner_vertices[corners]] = True
    else:
        if domain == 1:
            edges[rows] = True
            verts[source.edges[edges].ravel()] = True
        else:
            verts[rows] = True
            edges = np.asarray(np.all(verts[source.edges], axis=1), dtype=np.bool_) & flags['.select_edge']
        if len(faces):
            faces = (np.logical_and.reduceat(edges[source.corner_edges], source.face_offsets[:-1])
                     & flags['.select_poly'])
    flags.update({'.select_vert': verts, '.select_edge': edges, '.select_poly': faces})
    return Selection(MeshData(replace(source, flags=flags)))


def largest_patch(data: MeshData, domain: int) -> list[int]:
    native = data.native_regions()
    if native is not None:
        return native.largest_patch(domain)
    source = data.source
    suffix = ('vert', 'edge', 'poly')[domain]
    selected = source.flags['.select_'+suffix] & ~source.flags['.hide_'+suffix]
    rows = set(integer_list(np.flatnonzero(selected).astype(np.int32)))
    if domain == 2:
        groups = face_components(data, rows)
    elif domain == 1:
        groups = edge_components(data, rows, None)
    else:
        endpoints: Flags = np.asarray(np.all(selected[source.edges],axis=1),dtype=np.bool_)
        edges = np.logical_and(~source.flags['.hide_edge'],endpoints)
        connected = [{source.edges.item(e,i) for e in group for i in (0,1)}
                     for group in edge_components(data,set(integer_list(np.flatnonzero(edges).astype(np.int32))),None)]
        for group in connected:
            rows.difference_update(group)
        groups = iter([*connected,*({v} for v in rows)])
    return sorted(min(groups,key=lambda group: (-len(group),min(group)),default=set[int]()))


def closed_boundary(data: MeshData, faces: set[int], barriers: set[int] | None = None, *,
                    allow_hidden_border: bool = False) -> set[int] | None:
    """Bulk-count only incident corners; reject hidden/nonmanifold or branching boundaries."""
    if len(faces) == 0:
        return None
    data.index_edges()
    corners = np.concatenate([data.face_edges(face) for face in sorted(faces)])
    edges, inside = np.unique(corners, return_counts=True)
    counts = data.edge_faces.offsets[edges + 1] - data.edge_faces.offsets[edges]
    if np.any(counts > 2):
        return None
    if not allow_hidden_border:
        linked = np.concatenate([data.edge_faces.at(edge) for edge in integer_list(edges)])
        if np.any(data.source.flags['.hide_poly'][linked]):
            return None
    boundary = edges[(counts == 1) | (inside < counts)]
    if len(boundary) == 0 or np.any(data.source.flags['.hide_edge'][boundary]):
        return None
    if barriers is None:
        if not np.all(data.source.flags['.select_edge'][boundary]):
            return None
    elif not set(integer_list(boundary)) <= barriers:
        return None
    endpoints = data.source.edges[boundary]
    vertices, degree = np.unique(endpoints, return_counts=True)
    if not np.all(np.equal(degree, 2)):
        return None
    neighbors: dict[int, set[int]] = {}
    for row in range(len(endpoints)):
        a: int = endpoints.item(row, 0)
        b: int = endpoints.item(row, 1)
        neighbors.setdefault(a, set()).add(b)
        neighbors.setdefault(b, set()).add(a)
    reached: set[int] = set()
    pending = [next(iter(neighbors))]
    while len(pending) > 0:
        vertex = pending.pop()
        if vertex not in reached:
            reached.add(vertex)
            pending.extend(neighbors[vertex] - reached)
    return set(integer_list(boundary)) if len(reached) == len(vertices) else None


def enclosed_sides(data: MeshData, edge: int, barriers: set[int], deadline: float | None
                   ) -> Iterator[set[int]]:
    """Race rim sides one face at a time; stop when floods meet or a caller accepts a side.

    Side ordering and face-count competition match the legacy bounded search. This
    avoids whole-model flood masks for a small enclosed patch. Face-edge order comes
    from captured corners, preserving the original traversal order within each face.
    """
    check_deadline(deadline, 'finding the enclosed surface')
    data.index_neighbors()
    source = data.source
    blocked = source.flags['.hide_edge'].copy()
    blocked[list(barriers)] = True
    seeds = sorted(f for f in integer_list(data.edge_faces.at(edge))
                   if not source.flags['.hide_poly'].item(f))
    queues = [deque([seed]) for seed in seeds]
    visited = [{seed} for seed in seeds]
    claimed = {seed: side for side, seed in enumerate(seeds)}
    while any(len(queue) > 0 for queue in queues):
        check_deadline(deadline, 'finding the enclosed surface')
        for side, (queue, faces) in enumerate(zip(queues, visited, strict=True)):
            if len(queue) == 0:
                continue
            for neighbor in data.adjacent_faces(queue.popleft(), blocked):
                if source.flags['.hide_poly'].item(neighbor) or neighbor in faces:
                    continue
                if claimed.setdefault(neighbor, side) != side:
                    return
                faces.add(neighbor)
                queue.append(neighbor)
            if len(queue) == 0:
                yield faces


def smallest_enclosure(data: MeshData, edge: int, barriers: set[int], deadline: float | None
                       ) -> tuple[set[int], set[int]] | None:
    """Bound the competing side once a valid enclosure wins; keep face-index ties exact."""
    with native_call('finding the enclosed interior'):
        context = data.native_regions(deadline)
        if context is not None:
            result = context.smallest(edge,barriers,remaining_seconds(deadline))
            return None if result is None else (set(result[0]),set(result[1]))
    data.index_neighbors()
    source = data.source
    seeds = [f for f in integer_list(data.edge_faces.at(edge))
             if not source.flags['.hide_poly'].item(f)]
    queues = [deque([f]) for f in seeds]
    visited = [{f} for f in seeds]
    blocked = source.flags['.hide_edge'].copy()
    blocked[list(barriers)] = True
    best: tuple[set[int], set[int]] | None = None
    score: tuple[int, int] | None = None
    while any(len(queue) > 0 for queue in queues):
        check_deadline(deadline, 'finding the enclosed interior')
        for queue, faces in zip(queues, visited, strict=True):
            if len(queue) == 0:
                continue
            if score is not None and len(faces) > score[0]:
                queue.clear()
                continue
            for neighbor in data.adjacent_faces(queue.popleft(), blocked):
                if not source.flags['.hide_poly'].item(neighbor) and neighbor not in faces:
                    faces.add(neighbor)
                    queue.append(neighbor)
            if len(queue) == 0:
                boundary = closed_boundary(data, faces, barriers)
                candidate = len(faces), min(faces)
                if boundary is not None and (score is None or candidate < score):
                    best, score = (faces, boundary), candidate
    return best
