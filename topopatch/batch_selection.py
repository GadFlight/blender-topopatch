# SPDX-License-Identifier: CC0-1.0
"""Owned selection graphs and ordered path guides computed without Blender mesh handles."""
from dataclasses import dataclass
from itertools import combinations
import numpy as np
from numpy.typing import NDArray
from mathutils import Vector
from .batch_data import Flags, Integers, MeshData, frozen, integer_list
from .geometry import CircleRetry, PatchProblem, SeparatePatches, check_deadline
from .batch_boundary import require_visible, smaller_patches


@dataclass
class Selection:
    vertices: Integers
    edges: Integers
    faces: Integers
    neighbors: dict[int, set[int]]
    complete: bool


def selected(data: MeshData, deadline: float | None) -> Selection:
    """Bulk-filter the mesh, constructing Python adjacency only for selected connections."""
    check_deadline(deadline, 'finding selected paths')
    source = data.source
    visible = source.flags['.select_vert'] & ~source.flags['.hide_vert']
    vertices = np.flatnonzero(visible).astype(np.int32)
    edge_mask: Flags = np.logical_and(source.flags['.select_edge'], ~source.flags['.hide_edge'])
    selected_ends: Flags = np.asarray(np.all(visible[source.edges], axis=1), dtype=np.bool_)
    edge_mask = np.logical_and(edge_mask, selected_ends)
    edges = np.flatnonzero(edge_mask).astype(np.int32)
    faces = np.flatnonzero(source.flags['.select_poly']
                          & ~source.flags['.hide_poly']).astype(np.int32)
    neighbors = {v: set[int]() for v in integer_list(vertices)}
    endpoints = source.edges[edges]
    for i in range(len(endpoints)):
        left: int = endpoints.item(i, 0)
        right: int = endpoints.item(i, 1)
        neighbors[left].add(right)
        neighbors[right].add(left)
    degree = np.array([len(n) for n in neighbors.values()], dtype=np.int32)
    complete = bool((len(edges) == len(vertices) - 1 and np.count_nonzero(np.equal(degree, 1)) == 2
                     and np.all(np.logical_and(np.greater_equal(degree, 1),
                                               np.less_equal(degree, 2))))
                    or np.all(np.equal(degree, 2)))
    if not complete:
        _ = data.face_rows()
        corners = visible[source.corner_vertices]
        counts = np.bincount(data.corner_faces, weights=corners,
                             minlength=len(source.face_offsets) - 1)
        steps: Flags = np.logical_and(np.equal(counts, 2), ~source.flags['.hide_poly'])
        pairs = source.corner_vertices[corners & steps[data.corner_faces]].reshape(-1, 2)
        for i in range(len(pairs)):
            left = pairs.item(i, 0)
            right = pairs.item(i, 1)
            neighbors[left].add(right)
            neighbors[right].add(left)
    check_deadline(deadline, 'finding selected paths')
    return Selection(frozen(vertices), frozen(edges), frozen(faces), neighbors, complete)


def components(neighbors: dict[int, set[int]], deadline: float | None) -> list[set[int]]:
    pending = set(neighbors)
    result: list[set[int]] = []
    while pending:
        seed = min(pending)
        reached, frontier = {seed}, {seed}
        pending.remove(seed)
        while frontier:
            check_deadline(deadline, 'grouping selected connections')
            frontier = {u for v in frontier for u in neighbors[v] if u in pending}
            pending.difference_update(frontier)
            reached.update(frontier)
        result.append(reached)
    return result


def canonical_loop(cycle: list[int]) -> list[int]:
    start = cycle.index(min(cycle))
    cycle = cycle[start:] + cycle[:start]
    if cycle[1] > cycle[-1]:
        cycle = [cycle[0], *cycle[:0:-1]]
    return [*cycle, cycle[0]]


def simple_chain(vertices: set[int], neighbors: dict[int, set[int]],
                 deadline: float | None = None) -> list[int]:
    check_deadline(deadline, 'ordering the selected path')
    ends = [v for v, adjacent in neighbors.items() if len(adjacent) == 1]
    closed = not ends
    if not closed and len(ends) != 2:
        raise CircleRetry('The selection contains separate paths. Select one path or closed loop.')
    chain = [min(vertices if closed else ends)]
    previous: int | None = None
    while True:
        check_deadline(deadline, 'ordering the selected path')
        following = neighbors[chain[-1]] - ({previous} if previous is not None else set())
        if not following:
            break
        previous = chain[-1]
        chain.append(min(following))
        if chain[-1] == chain[0]:
            break
    if len(chain) != len(vertices) + int(closed):
        raise CircleRetry('The selection includes another disconnected loop or path.')
    return chain


def covering_routes(start: int, vertices: set[int], neighbors: dict[int, set[int]],
                    deadline: float | None) -> list[list[int]]:
    """Bounded exhaustive open-route search; ordering matches the existing selection policy."""
    routes: list[list[int]] = []
    pending = [([start], vertices - {start})]
    branches = steps = 0
    while pending:
        steps += 1
        if steps % 64 == 0:
            check_deadline(deadline, 'resolving the selected path')
        path, remaining = pending.pop()
        if not remaining:
            routes.append(path)
            continue
        extended = 0
        for vertex in sorted(neighbors[path[-1]] & remaining):
            rest = remaining - {vertex}
            allowed = rest | {vertex}
            if (all(len(neighbors[v] & allowed) >= 1 for v in rest)
                    and sum(len(neighbors[v] & allowed) == 1 for v in rest) <= 1):
                pending.append(([*path, vertex], rest))
                extended += 1
        branches += max(0, extended - 1)
        if branches > 10000 or steps > 10000 + 2 * len(vertices):
            raise CircleRetry('The selected path has too many possible connections. Select a '
                              + 'clearer path along edges or across single faces.')
    return routes


def closed_guide(vertices: set[int], neighbors: dict[int, set[int]],
                 deadline: float | None) -> list[int]:
    """Require one Hamiltonian cycle, ignoring its reverse but no selected corners."""
    check_deadline(deadline, 'resolving the face-stepped border')
    if len(vertices) >= 3 and all(len(adjacent) == 2 for adjacent in neighbors.values()):
        return simple_chain(vertices, neighbors, deadline)[:-1]
    start = min(vertices, key=lambda v: (len(neighbors[v]), v))
    pending = [([start], vertices - {start})]
    found: list[int] | None = None
    trials = 0
    while pending:
        check_deadline(deadline, 'resolving the face-stepped border')
        trials += 1
        if trials > 10000:
            raise CircleRetry('The face-stepped border has too many possible connections. '
                              + 'Select a clearer closed outline or the faces to replace.')
        path, remaining = pending.pop()
        if not remaining:
            if start in neighbors[path[-1]] and path[1] < path[-1]:
                if found is not None:
                    raise CircleRetry('The selected corners define more than one closed outline. '
                                      + 'Select the intended border edges or the faces to replace.')
                found = path
            continue
        for vertex in sorted(neighbors[path[-1]] & remaining):
            rest = remaining - {vertex}
            allowed = rest | {vertex, start}
            if all(len(neighbors[v] & allowed) >= 2 for v in rest):
                pending.append(([*path, vertex], rest))
    if found is None:
        raise CircleRetry('The selected corners do not define a closed face-stepped outline '
                          + 'through every selected vertex. Complete the border or select its '
                          + 'faces.')
    return found


def face_neighbors(data: MeshData, vertices: Integers) -> dict[int, set[int]]:
    _ = data.face_rows()
    selected = np.zeros(len(data.source.positions), dtype=np.bool_)
    selected[vertices] = True
    neighbors = {v: set[int]() for v in integer_list(vertices)}
    # Include hidden supporting faces here, matching the unique-outline policy.
    touched = np.unique(data.corner_faces[selected[data.source.corner_vertices]])
    for face in integer_list(touched):
        corners = data.corners(face)
        for a, b in combinations(integer_list(corners[selected[corners]]), 2):
            neighbors[a].add(b)
            neighbors[b].add(a)
    return neighbors


def boundary(data: MeshData, selection: Selection, deadline: float | None) -> list[int]:
    """Resolve a filled disk's single boundary without geometric hole inference or repair."""
    data.index()
    source = data.source
    selected_faces = np.zeros(len(source.face_offsets) - 1, dtype=np.bool_)
    selected_faces[selection.faces] = True
    corners = selected_faces[data.corner_faces]
    vertices = np.unique(source.corner_vertices[corners])
    edges = np.unique(source.corner_edges[corners])
    if not np.array_equal(selection.vertices,vertices) or not np.all(np.isin(selection.edges,edges)):
        extra_edges = np.setdiff1d(selection.edges,edges,assume_unique=True)
        extra_vertices = np.setdiff1d(selection.vertices,vertices,assume_unique=True)
        problem = set(integer_list(extra_vertices)) | set(integer_list(source.edges[extra_edges].reshape(-1)))
        if problem:
            raise PatchProblem.from_indices('The selection includes edges or vertices outside the selected faces. '
                + 'Show Problem Vertices highlights them. Select just the faces or just the path to smooth.',problem)
        raise CircleRetry('Some corners of the selected faces are deselected. Select the faces again or select a path to smooth.')
    if np.any(source.flags['.hide_vert'][vertices]) or np.any(source.flags['.hide_edge'][edges]):
        raise CircleRetry('Hidden geometry touches this repair area. Topopatch will not change '
                          + 'faces you cannot see. Reveal them with Alt+H if they should be '
                          + 'repaired too.')
    counts = np.diff(data.edge_faces.offsets)
    junctions = np.unique(source.edges[edges[counts[edges] > 2]])
    if len(junctions):
        raise PatchProblem.from_indices(
            'Non-manifold geometry touches this patch: more than two faces meet '
            + 'along an edge; Show Problem Vertices selects their ends. '
            + 'Inspect the selected junctions for stray attached faces, overlapping sheets or '
            + 'duplicate faces.', set(integer_list(junctions)))
    face_set = set(integer_list(selection.faces))
    face_graph = {f: {other for edge in integer_list(data.face_edges(f))
                     for other in integer_list(data.edge_faces.at(edge)) if other in face_set}
                  for f in face_set}
    patches = components(face_graph, deadline)
    if len(patches) != 1:
        raise SeparatePatches('The selected faces form separate patches. This command needs one '
                          + 'connected area or matching copies under the enabled mesh symmetry '
                          + 'axes.', smaller_patches(data, patches))
    uses = np.bincount(source.corner_edges[corners], minlength=len(source.edges))
    rim = np.flatnonzero(np.equal(uses, 1)).astype(np.int32)
    if not len(rim):
        raise CircleRetry('The selection covers a whole closed surface, so there is no outside '
                          + 'border for a local patch to attach to. Topopatch does not rebuild '
                          + 'whole objects.')
    hidden_edges = np.zeros(len(source.edges), dtype=np.bool_)
    np.logical_or.at(hidden_edges, source.corner_edges,
                     source.flags['.hide_poly'][data.corner_faces])
    if np.any(hidden_edges[rim]):
        problem = set(integer_list(source.edges[rim[hidden_edges[rim]]].reshape(-1)))
        raise PatchProblem.from_indices('The selected border touches hidden faces. '
            + 'Show Problem Vertices highlights the contact. Reveal the neighboring faces with Alt+H.',problem)
    require_visible(data, integer_list(vertices))
    neighbors: dict[int, set[int]] = {}
    endpoints = source.edges[rim]
    for i in range(len(endpoints)):
        left: int = endpoints.item(i, 0)
        right: int = endpoints.item(i, 1)
        neighbors.setdefault(left, set()).add(right)
        neighbors.setdefault(right, set()).add(left)
    branches = {v for v, adjacent in neighbors.items() if len(adjacent) != 2}
    if branches:
        raise PatchProblem.from_indices(
            'The selection meets itself at single vertices (Show Problem '
            + 'Vertices selects them), so there is no single outside border to attach a new '
            + 'patch to. Inspect those vertices for separate surface sheets joined at one point.',
            branches)
    if len(components(neighbors, deadline)) != 1:
        raise CircleRetry('The selected patch has more than one border. Select the specific '
                          + 'loop you want to smooth.')
    if len(vertices) - len(edges) + len(selection.faces) != 1:
        raise PatchProblem.from_indices(
            'The selected faces have internal connections that prevent smoothing them as one '
            + 'patch. Select the border edges directly, or inspect the selected faces for a '
            + 'handle or surfaces joined at a point.', set(integer_list(vertices)))
    return simple_chain(set(neighbors), neighbors, deadline)


def path(data: MeshData, deadline: float | None) -> tuple[int, ...]:
    return path_input(data, deadline).chain


@dataclass(frozen=True, slots=True)
class PathGuide:
    """A selected path: its vertex chain (a closed path repeats its start) and whether it
    is the border of selected faces."""
    chain: tuple[int, ...]
    boundary: bool


def path_input(data: MeshData, deadline: float | None) -> PathGuide:
    """Return the guide and whether it came from the border of selected faces."""
    check_deadline(deadline,'finding selected paths')
    selection = selected(data, deadline)
    vertices = set(integer_list(selection.vertices))
    neighbors = selection.neighbors
    if len(vertices) < 2:
        raise CircleRetry('Select a vertex path or loop, following edges or stepping across faces.')
    if len(selection.faces) and any(len(n) > 2 for n in neighbors.values()):
        return PathGuide(tuple(boundary(data, selection, deadline)), True)
    isolated = {v for v, adjacent in neighbors.items() if not adjacent}
    if isolated:
        raise PatchProblem.from_indices(
            (f'{len(isolated)} selected vertex is isolated' if len(isolated) == 1 else
             f'{len(isolated)} selected vertices are isolated')
            + '. Connect the path or deselect stray vertices. Use Show Problem Vertices '
            + 'and Frame Selected to find them.', isolated)
    paths = components(neighbors,deadline)
    if len(paths)>1:
        largest=max(paths,key=lambda path:(len(path),-min(path)))
        sizes=', '.join(map(str,sorted(map(len,paths),reverse=True)))
        raise PatchProblem.from_indices(f'The selection contains {len(paths)} separate paths or loops '
            + f'({sizes} vertices). Select one path or loop. Show Problem Vertices highlights the other paths.',
            vertices-largest)
    junctions = {v for v, adjacent in neighbors.items() if len(adjacent) > 2}
    chain: list[int] | None = None
    if junctions:
        ends = sorted(v for v, adjacent in neighbors.items() if len(adjacent) == 1)
        if 0 < len(ends) <= 2:
            routes = covering_routes(ends[0], vertices, neighbors, deadline)
            if routes:
                points = {v: Vector(tuple(data.source.positions.item(v, i) for i in range(3)))
                          for v in vertices}
                chain = min(routes, key=lambda route: (
                    sum((points[b] - points[a]).length for a, b in zip(route, route[1:])),
                    tuple(route)))
        if chain is None:
            try:
                chain = canonical_loop(closed_guide(
                    vertices, face_neighbors(data, selection.vertices), deadline))
            except CircleRetry as error:
                raise PatchProblem.from_indices(
                    'The selection branches, and Topopatch could not find one path through it. '
                    + 'Show Problem Vertices highlights the junctions. Select only the path you want to smooth.',
                    junctions) from error
    else:
        chain = simple_chain(vertices, neighbors, deadline)
    routed = False
    if not selection.complete:
        pairs = np.sort(np.array(list(zip(chain, chain[1:])), dtype=np.int64), axis=1)
        selected_vertices = np.zeros(len(data.source.positions), dtype=np.bool_)
        selected_vertices[selection.vertices] = True
        keys = data.source.edges[np.all(selected_vertices[data.source.edges], axis=1)]
        keys = np.sort(keys.astype(np.int64), axis=1)
        # Pack only candidate edges, avoiding Python tuples for the whole mesh.
        edge_keys: NDArray[np.int64] = keys[:, 0] * len(data.source.positions) + keys[:, 1]
        pair_keys = pairs[:, 0] * len(data.source.positions) + pairs[:, 1]
        routed = not np.all(np.isin(pair_keys, edge_keys))
    checked = [chain[0], chain[-1]] if routed else chain
    touched = np.zeros(len(data.source.positions), dtype=np.bool_)
    touched[checked] = True
    hidden_corners = data.source.flags['.hide_poly'][data.face_rows()]
    hidden_contact = data.source.corner_vertices[np.logical_and(touched[data.source.corner_vertices],hidden_corners)]
    if len(hidden_contact):
        raise PatchProblem.from_indices('Moving this path would also move corners of hidden faces. '
            + 'Show Problem Vertices highlights the contact. Reveal the neighboring faces with Alt+H.',
            set(integer_list(hidden_contact)))
    require_visible(data, checked)
    counts = np.bincount(data.source.corner_edges, minlength=len(data.source.edges))
    bad_edges = np.flatnonzero(np.greater(counts, 2)).astype(np.int32)
    incident: Flags = np.asarray(np.any(np.isin(data.source.edges[bad_edges], checked), axis=1),
                                 dtype=np.bool_)
    bad_vertices = np.unique(data.source.edges[bad_edges[incident]])
    if len(bad_vertices):
        raise PatchProblem.from_indices(
            'More than two faces share an edge next to the path. Show Problem Vertices highlights '
            + 'the ends of those edges. Inspect them for stray or overlapping faces before smoothing.',
            set(integer_list(bad_vertices)))
    check_deadline(deadline, 'finding selected paths')
    return PathGuide(tuple(chain), False)
