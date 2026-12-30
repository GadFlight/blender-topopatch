# SPDX-License-Identifier: CC0-1.0
"""Recognize selected annuli and visible band borders from owned mesh arrays."""
from collections import deque
from dataclasses import dataclass
import numpy as np
from .batch_data import MeshData, integer_list
from .batch_boundary import Facts, ends, require_visible, smaller_patches, trace_rings
from .batch_regions import Band, edge_components, face_components, selected_edges
from .geometry import SeparatePatches, check_deadline


@dataclass(frozen=True, slots=True)
class SelectedBands:
    """The selected bands, if they form valid bands, and why not when they do not."""
    bands: tuple[Band, ...] | None
    detail: str


@dataclass(frozen=True, slots=True)
class BorderedFaces:
    """The faces between the selected loops and how many eligible loops were selected."""
    faces: set[int]
    loops: int


def broken_fans(data: MeshData, vertices: set[int], deadline: float | None) -> set[int]:
    """The vertices without one face fan that has zero or two boundary edges and no wires."""
    return {v for v in vertices if broken_fan(data, {v}, deadline) is not None}


def broken_fan(data: MeshData, vertices: set[int], deadline: float | None) -> int | None:
    data.index()
    for vertex in sorted(vertices):
        check_deadline(deadline, 'checking band vertex fans')
        edges = integer_list(data.vertex_edges.at(vertex))
        counts = [len(data.edge_faces.at(edge)) for edge in edges]
        if any(count not in (1, 2) for count in counts) or counts.count(1) not in (0, 2):
            return vertex
        faces = set(integer_list(data.vertex_faces.at(vertex)))
        if len(faces) == 0:
            return vertex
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
            return vertex
    return None


def selected(data: MeshData, deadline: float | None, *, multiple: bool = False
             ) -> SelectedBands:
    source = data.source
    selected_faces = set(integer_list(np.flatnonzero(
        source.flags['.select_poly'] & ~source.flags['.hide_poly']).astype(np.int32)))
    if len(selected_faces) == 0:
        bordered = between_borders(data, deadline, multiple=multiple)
        selected_faces = bordered.faces
        if not selected_faces and bordered.loops:
            return SelectedBands(None, (f'No connected set of visible faces had exactly the {bordered.loops} '
                                        'selected loops as its border.'))
    result: list[Band] = []
    disks: list[set[int]] = []
    for faces in face_components(data, selected_faces, deadline, stage='finding selected bands'):
        facts = Facts.capture(data, faces)
        edges, vertices = facts.edges, facts.vertices
        edge_rows = np.array(sorted(edges), dtype=np.int32)
        chi=len(vertices)-len(edges)+len(faces)
        if multiple and chi==1:
            disks.append(faces)
            continue
        if chi > 0 or (not multiple and chi != 0):
            return SelectedBands(None, '')
        if (np.any(source.flags['.hide_edge'][edge_rows])
                or np.any(source.flags['.hide_vert'][list(vertices)])):
            return SelectedBands(None, 'The selected band contains hidden edges or vertices.')
        counts = data.edge_faces.offsets[edge_rows + 1] - data.edge_faces.offsets[edge_rows]
        invalid = sum(c != 2 and (c != 1 or e not in facts.boundary)
                      for e,c in zip(integer_list(edge_rows),integer_list(counts),strict=True))
        if invalid:
            affected = 'One edge has' if invalid == 1 else f'{invalid} edges have'
            return SelectedBands(None, (f'{affected} unexpected face connections in the selected band. '
                                        'Interior edges need two faces and border edges need one or two.'))
        traced = trace_rings(data, facts.boundary)
        rings, branches = traced.rings, traced.branches
        if branches:
            return SelectedBands(None, (f'The band border opens or branches at {len(branches)} vertices. '
                                        'Each border needs a closed loop.'))
        if len(rings) != 2-chi:
            return SelectedBands(None, (f'The selected band has {len(rings)} closed borders. Its face '
                                        f'connections would require {2-chi} for a surface without handles.'))
        require_visible(data, vertices)
        vertex = broken_fan(data, vertices, deadline)
        if vertex is not None:
            return SelectedBands(None, (f'The faces and edges meeting at vertex {vertex} do not form one '
                                        'continuous surface around that point.'))
        result.append(Band(tuple(tuple(ring) for ring in rings), frozenset(faces)))
    if disks and result:
        patches=[*disks,*(band.faces for band in result)]
        sizes=sorted(map(len,patches),reverse=True)
        raise SeparatePatches('Select one patch at a time. The selection includes separate single-border '
            +f'and multi-border regions ({", ".join(map(str,sizes))} faces). '
            +'Select Largest Patch keeps the largest connected selection.',
            smaller_patches(data,patches))
    return SelectedBands(tuple(result) if result else None, '')


def reflected_band(data: MeshData, rings: tuple[tuple[int,...],...], empty: bool,
                   deadline: float | None) -> frozenset[int] | None:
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
    faces = between_borders(data,deadline,barriers,multiple=len(rings)>2).faces
    return frozenset(faces) if faces else None


def between_borders(data: MeshData, deadline: float | None,
                    barriers: set[int] | None = None, *, multiple: bool = False
                    ) -> BorderedFaces:
    """Return the band and the number of eligible selected loops."""
    if barriers is None:
        barriers = selected_edges(data)
    neighbors: dict[int, set[int]] = {}
    for edge in barriers:
        first, second = ends(data, edge)
        neighbors.setdefault(first, set()).add(edge)
        neighbors.setdefault(second, set()).add(edge)
    if len(neighbors) == 0 or any(len(edges) != 2 for edges in neighbors.values()):
        return BorderedFaces(set(), 0)
    source = data.source
    count=sum(1 for _ in edge_components(data, barriers, deadline))
    if count<2 or (not multiple and count!=2):
        return BorderedFaces(set(), 0)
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
                    return BorderedFaces(faces, count)
    return BorderedFaces(set(), count)

def open_rims(data: MeshData, deadline: float | None) -> tuple[tuple[int,...],...] | None:
    check_deadline(deadline, 'finding open bridge rims')
    data.index()
    edges = selected_edges(data)
    if len(edges)<6 or any(len(data.edge_faces.at(e))>1 for e in edges):
        return None
    traced = trace_rings(data,edges)
    loops, branches = traced.rings, traced.branches
    if branches or len(loops)!=2:
        return None
    require_visible(data,{v for r in loops for v in r})
    return tuple(tuple(r) for r in loops)
