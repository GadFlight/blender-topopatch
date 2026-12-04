"""Recognize selected annuli and visible band borders from owned mesh arrays."""
from collections import deque
import numpy as np
from .geometry_core import remaining_seconds, native_call
from .batch_data import MeshData, integer_list
from .batch_boundary import Facts, ends, native_refusal, require_visible, trace_rings
from .batch_regions import Band, edge_components, face_components, selected_edges
from .geometry import check_deadline
from .analysis_engine import using_native


def manifold(data: MeshData, vertices: set[int], deadline: float | None) -> bool:
    """A vertex needs one face fan, with either zero or two boundary edges and no wires."""
    if using_native():
        with native_call('checking band vertex fans'):
            context = data.native_regions(deadline)
            if context is not None:
                return context.manifold(sorted(vertices),remaining_seconds(deadline))
    data.index()
    for vertex in vertices:
        check_deadline(deadline, 'checking band vertex fans')
        edges = integer_list(data.vertex_edges.at(vertex))
        counts = [len(data.edge_faces.at(edge)) for edge in edges]
        if any(count not in (1, 2) for count in counts) or counts.count(1) not in (0, 2):
            return False
        faces = set(integer_list(data.vertex_faces.at(vertex)))
        if len(faces) == 0:
            return False
        neighbors = {face: set[int]() for face in faces}
        for edge in edges:
            linked = integer_list(data.edge_faces.at(edge))
            if len(linked) == 2:
                first, second = linked
                neighbors[first].add(second)
                neighbors[second].add(first)
        pending = [faces.pop()]
        while len(pending) > 0:
            for neighbor in neighbors[pending.pop()]:
                if neighbor in faces:
                    faces.remove(neighbor)
                    pending.append(neighbor)
        if len(faces) > 0:
            return False
    return True


def selected(data: MeshData, deadline: float | None) -> tuple[Band, ...] | None:
    if using_native():
        with native_call('finding selected bands', refusal=native_refusal):
            context = data.native_regions(deadline)
            if context is not None:
                resolved = context.bands(remaining_seconds(deadline))
                return (None if resolved is None else
                        tuple((tuple(tuple(ring) for ring in rings),frozenset(faces))
                              for rings,faces in resolved))
    source = data.source
    selected_faces = set(integer_list(np.flatnonzero(
        source.flags['.select_poly'] & ~source.flags['.hide_poly']).astype(np.int32)))
    if len(selected_faces) == 0:
        selected_faces = between_borders(data, deadline)
    result: list[Band] = []
    for faces in face_components(data, selected_faces, deadline, stage='finding selected bands'):
        facts = Facts.capture(data, faces)
        edges, vertices = facts.edges, facts.vertices
        edge_rows = np.array(sorted(edges), dtype=np.int32)
        counts = data.edge_faces.offsets[edge_rows + 1] - data.edge_faces.offsets[edge_rows]
        if (len(vertices) - len(edges) + len(faces) != 0
                or any(c!=2 and (c!=1 or e not in facts.boundary) for e,c in zip(sorted(edges),integer_list(counts),strict=True))
                or np.any(source.flags['.hide_edge'][edge_rows])
                or np.any(source.flags['.hide_vert'][list(vertices)])):
            return None
        rings, branches = trace_rings(data, facts.boundary)
        if len(branches) > 0 or len(rings) != 2:
            return None
        require_visible(data, vertices)
        if not manifold(data, vertices, deadline):
            return None
        result.append((tuple(tuple(ring) for ring in rings), frozenset(faces)))
    return tuple(result) if len(result) > 0 else None


def reflected_band(data: MeshData, rings: tuple[tuple[int,...],...], empty: bool,
                   deadline: float | None) -> frozenset[int] | None:
    context = data.native_regions(deadline)
    if context is not None:
        with native_call('finding the reflected band',refusal=native_refusal):
            rows = context.reflected_band([list(ring) for ring in rings],empty,
                                          remaining_seconds(deadline))
        return None if rows is None else frozenset(rows)
    data.index()
    barriers: set[int] = set()
    hidden = data.source.flags['.hide_edge']
    for ring in rings:
        require_visible(data,set(ring))
        for a,b in zip(ring,ring[1:]+ring[:1]):
            check_deadline(deadline,'finding the reflected band')
            edges = [e for e in integer_list(data.vertex_edges.at(a))
                     if not hidden.item(e) and b in ends(data,e)]
            if len(edges)!=1 or edges[0] in barriers:
                return None
            barriers.add(edges[0])
    if empty:
        return frozenset() if all(len(data.edge_faces.at(e))<=1 for e in barriers) else None
    faces = between_borders(data,deadline,barriers)
    return frozenset(faces) if faces else None


def between_borders(data: MeshData, deadline: float | None,
                    barriers: set[int] | None = None) -> set[int]:
    """Resolve the band between two explicitly selected rims."""
    if barriers is None:
        barriers = selected_edges(data)
    neighbors: dict[int, set[int]] = {}
    for edge in barriers:
        first, second = ends(data, edge)
        neighbors.setdefault(first, set()).add(edge)
        neighbors.setdefault(second, set()).add(edge)
    if len(neighbors) == 0 or any(len(edges) != 2 for edges in neighbors.values()):
        return set()
    source = data.source
    if sum(1 for _ in edge_components(data, barriers, deadline)) != 2:
        return set()
    require_visible(data, neighbors)
    data.index_neighbors()
    seed = min(barriers)
    seeds = [f for f in integer_list(data.edge_faces.at(seed))
             if not source.flags['.hide_poly'].item(f)]
    queues, visited = [deque([f]) for f in seeds], [{f} for f in seeds]
    blocked = source.flags['.hide_edge'].copy()
    blocked[list(barriers)] = True
    while any(len(queue) > 0 for queue in queues):
        for queue, faces in zip(queues, visited, strict=True):
            if len(queue) == 0:
                continue
            check_deadline(deadline, 'finding the visible band')
            for neighbor in data.adjacent_faces(queue.popleft(), blocked):
                if not source.flags['.hide_poly'].item(neighbor) and neighbor not in faces:
                    faces.add(neighbor)
                    queue.append(neighbor)
            if len(queue) == 0:
                boundary = Facts.capture(data, faces).boundary
                if boundary == barriers:
                    return faces
    return set()

def open_rims(data: MeshData, deadline: float | None) -> tuple[tuple[int,...],...] | None:
    context = data.native_regions(deadline)
    if context is not None:
        with native_call('finding open bridge rims',refusal=native_refusal):
            rings = context.open_band_rims(remaining_seconds(deadline))
        return None if rings is None else tuple(tuple(r) for r in rings)
    data.index()
    edges = selected_edges(data)
    if len(edges)<6 or any(len(data.edge_faces.at(e))>1 for e in edges):
        return None
    loops, branches = trace_rings(data,edges)
    if branches or len(loops)!=2:
        return None
    require_visible(data,{v for r in loops for v in r})
    return tuple(tuple(r) for r in loops)
