# SPDX-License-Identifier: CC0-1.0
"""Array-owned patch boundaries, hole containment and bounded junction expansion."""
from dataclasses import dataclass
from collections.abc import Iterable
import numpy as np
from mathutils import Vector
from .geometry_core import native_solve_evidence
from .batch_data import Flags, MeshData, integer_list
from .batch_regions import face_components
from .geometry import CircleRetry, PatchProblem, Reason, SeparatePatches, check_deadline
from .analysis_engine import NativeFailure, failure_details
from . import symmetry


HIDDEN_CONTACT = 'Hidden geometry touches this operation. Reveal it with Alt+H and try again.'


def native_refusal(error: ValueError, details: NativeFailure | None = None) -> CircleRetry:
    """Translate a Rust region diagnostic while retaining source problem-vertex IDs."""
    if details is None:
        details = failure_details(error)
    vertices = details.vertices
    if details.symmetry:
        refused = symmetry.SymmetryError(str(error))
    elif Reason.SEPARATE_PATCHES in Reason(details.reasons):
        refused = SeparatePatches(str(error))
    else:
        refused = (PatchProblem.from_indices(str(error),set(vertices)) if vertices is not None else
                   CircleRetry(str(error)))
    return native_solve_evidence(refused, details)


def ends(data: MeshData, edge: int) -> tuple[int, int]:
    return data.source.edges.item(edge, 0), data.source.edges.item(edge, 1)


def has_hidden(data: MeshData) -> bool:
    flags = data.source.flags
    return any(np.any(flags[name]) for name in ('.hide_vert', '.hide_edge', '.hide_poly'))


def require_visible(data: MeshData, vertices: Iterable[int]) -> None:
    if has_hidden(data):
        data.index()
        if any(data.hidden_geometry.item(v) for v in vertices):
            raise CircleRetry(HIDDEN_CONTACT)


@dataclass
class Facts:
    vertices: set[int]
    edges: set[int]
    boundary: set[int]

    @classmethod
    def capture(cls, data: MeshData, faces: set[int]) -> 'Facts':
        if not faces:
            return cls(set(), set(), set())
        data.index_edges()
        corners = np.concatenate([data.face_edges(f) for f in sorted(faces)])
        edges, counts = np.unique(corners, return_counts=True)
        vertices = np.unique(data.source.edges[edges])
        return cls(set(integer_list(vertices)), set(integer_list(edges)),
                   set(integer_list(edges[np.equal(counts, 1)])))


def ring_edges(data: MeshData, ring: list[int], boundary: set[int]) -> set[int]:
    pairs = {frozenset((a, b)) for a, b in zip(ring, ring[1:] + ring[:1])}
    return {e for e in boundary if frozenset(ends(data, e)) in pairs}


def winds_with(data: MeshData, ring: list[int], faces: set[int], edge: int) -> bool:
    first, second = ring[:2]
    face = min(f for f in integer_list(data.edge_faces.at(edge)) if f in faces)
    corners = integer_list(data.corners(face))
    return corners[(corners.index(first) + 1) % len(corners)] == second


def trace_rings(data: MeshData, boundary: set[int]) -> tuple[list[list[int]], set[int]]:
    """Trace degree-two borders from minimum vertex rows, returning junctions separately."""
    neighbors: dict[int, list[int]] = {}
    for edge in boundary:
        a, b = ends(data, edge)
        neighbors.setdefault(a, []).append(b)
        neighbors.setdefault(b, []).append(a)
    branches = {v for v, adjacent in neighbors.items()
                if len(adjacent) != 2 or adjacent[0] == adjacent[1]}
    if len(branches) > 0:
        return [], branches
    pending_vertices = set(neighbors)
    rings: list[list[int]] = []
    while len(pending_vertices) > 0:
        start = min(pending_vertices)
        ring = [start]
        previous, current = start, min(neighbors[start])
        while current != start:
            ring.append(current)
            previous, current = current, next(v for v in neighbors[current] if v != previous)
        pending_vertices.difference_update(ring)
        rings.append(ring)
    return rings, branches


def region_boundary(data: MeshData, faces: set[int], *, allow_holes: bool = False,
                    deadline: float | None = None, expand: bool = True,
                    allow_hidden_border: bool = False,
                    outer_edges: set[int] | None = None) -> list[int]:
    """Find the outer rim; junction repair may include a small adjacent face band.

    `outer_edges` names a selected rim. When exactly one ring lies on it and every other
    ring is a true hole border, that ring is the outer rim if geometric containment
    agrees or cannot decide.
    """
    if len(faces) == 0:
        raise CircleRetry('There are no source faces from which to derive a patch border.')
    info = Facts.capture(data, faces)
    vertices, edges, boundary = info.vertices, info.edges, info.boundary
    source = data.source
    if (np.any(source.flags['.hide_poly'][list(faces)])
            or np.any(source.flags['.hide_vert'][list(vertices)])
            or np.any(source.flags['.hide_edge'][list(edges)])):
        raise CircleRetry('Hidden geometry touches this repair area. Topopatch will not change '
                          + 'faces you cannot see. Reveal them with Alt+H if they should be '
                          + 'repaired too.')
    junction_edges = {e for e in edges if len(data.edge_faces.at(e)) > 2
                 and (not allow_holes or any(f not in faces
                      for f in integer_list(data.edge_faces.at(e))))}
    if junction_edges:
        touching = {f for e in junction_edges for f in integer_list(data.edge_faces.at(e))}
        repaired = expanded_boundary(data, faces, deadline, touching=touching) if allow_holes and expand else None
        if repaired is not None:
            return repaired
        raise PatchProblem.from_indices(
            'Non-manifold geometry touches this patch: more than two faces meet '
                           + 'along an edge; Show Problem '
            + 'Vertices selects their ends. '
            + ('Topopatch tried including their neighboring faces but could not find a safe '
               + 'outer border. ' if allow_holes and expand else '')
            + 'Inspect the selected junctions for stray attached faces, overlapping sheets or '
              + 'duplicate faces.', {v for e in junction_edges for v in ends(data,e)})
    if next(face_components(data, faces, deadline, stage='checking patch connectivity')) != faces:
        raise SeparatePatches('The selected faces form separate patches. This command needs one '
                          + 'connected area or matching copies under the enabled mesh symmetry '
                          + 'axes.')
    if len(boundary) == 0:
        raise CircleRetry('The selection covers a whole closed surface, so there is no outside '
                          + 'border for a local patch to attach to. Topopatch does not rebuild '
                          + 'whole objects.')
    if not allow_hidden_border:
        hidden_join = {v for e in boundary if any(source.flags['.hide_poly'].item(f)
                       for f in integer_list(data.edge_faces.at(e))) for v in ends(data,e)}
        if hidden_join:
            raise PatchProblem.from_indices('The patch border touches hidden faces. Show Problem '
                + 'Vertices highlights the join. Reveal the neighboring faces with Alt+H to inspect it.',hidden_join)
        require_visible(data, vertices)
    rings, branches = trace_rings(data, boundary)
    if len(branches) > 0:
        if allow_holes and expand:
            data.index()
            touching = {f for v in branches for f in integer_list(data.vertex_faces.at(v))}
            repaired = expanded_boundary(data,faces,deadline,touching=touching)
            if repaired is not None:
                return repaired
        raise PatchProblem.from_indices(
            'The selection meets itself at single vertices (Show Problem '
            + 'Vertices selects them), so there is no single outside border to attach a new '
            + 'patch to. '
            + ('Including nearby faces did not resolve that connection. '
               if allow_holes and expand else '')
            + 'Inspect those vertices for separate surface sheets joined at one point.', branches)
    if len(rings) > 1 and not allow_holes:
        raise CircleRetry(f'This operation needs one closed border. The selected patch has {len(rings)}. '
                          + 'Select a filled patch with one border.')
    # The one ring that borders other faces, when every other ring is a true hole border
    # (one-face edges), is the candidate outer ring; the largest-area ring misjudges
    # strongly bent holes. A selected rim must also lie on the selected edges.
    hinted: list[int] | None = None
    candidate = rings[0]
    inner_vertices: set[int] = set()
    constrained_inner: set[int] = set()
    if len(rings) > 1:
        bordered = [r for r in rings if any(len(data.edge_faces.at(edge)) != 1
                    for edge in ring_edges(data, r, boundary))]
        if len(bordered) == 1 and (outer_edges is None
                                  or ring_edges(data, bordered[0], boundary) <= outer_edges):
            hinted = bordered[0]
        candidate = (hinted if hinted is not None else
                     max(rings, key=lambda r: area(data, r).length_squared))
        inner_vertices = {v for r in rings if r is not candidate for v in r}
        for edge in boundary:
            pair = ends(data,edge)
            if len(data.edge_faces.at(edge))==2 and all(v in inner_vertices for v in pair):
                constrained_inner.update(pair)
    if (len(vertices) - len(edges) + len(faces) != 2 - len(rings)
            or (allow_holes and constrained_inner)):
        # Existing unselected faces are intentional constraints, not missing faces.
        # Replacement bands are handled before this disk-only resolver.
        if allow_holes and constrained_inner:
            raise PatchProblem.from_indices(f'The selected patch has {len(rings)} borders. Some inner '
                + 'borders meet adjoining unselected faces that a fill would need to keep. Show Problem '
                + 'Vertices highlights those joins.',constrained_inner)
        raise PatchProblem.from_indices('The connections inside the selected patch prevent rebuilding it '
            + 'as one patch with open holes. Show Problem Vertices highlights its borders.',
            {v for ring in rings for v in ring})
    if len(rings) == 1:
        ring = rings[0]
    elif hinted is None:
        ring = outer_boundary(data, rings, boundary, deadline, outer=candidate)
    else:
        # Topology alone cannot tell a hole from the mesh's outer border. A selected rim
        # lying inside another border keeps the geometric decision; otherwise a failed
        # containment test means the hole is too bent to project, not misplaced.
        try:
            ring = outer_boundary(data, rings, boundary, deadline, outer=hinted)
        except CircleRetry:
            if any(projected_inside(data, hinted, other, deadline)
                   for other in rings if other is not hinted):
                ring = outer_boundary(data, rings, boundary, deadline)
            else:
                ring = hinted
    edge = next(e for e in boundary if set(ends(data, e)) == set(ring[:2]))
    if not winds_with(data, ring, faces, edge):
        ring = [ring[0], *ring[:0:-1]]
    return ring


def expanded_boundary(data: MeshData, faces: set[int], deadline: float | None, *,
                      touching: set[int]) -> list[int] | None:
    """Include only faces touching a blocking junction and require a single rim."""
    check_deadline(deadline, 'checking faces attached to the border junction')
    added = touching-faces
    if not added or len(added)>8:
        return None
    candidate = faces | added
    try:
        ring = region_boundary(data,candidate,allow_holes=True,deadline=deadline,expand=False)
    except CircleRetry:
        return None
    rings,_ = trace_rings(data,Facts.capture(data,candidate).boundary)
    if len(rings)!=1:
        return None
    faces.update(candidate)
    return ring


def outer_boundary(data: MeshData, rings: list[list[int]], boundary: set[int],
                   deadline: float | None, *,
                   outer: list[int] | None = None) -> list[int]:
    """Accept only real holes geometrically inside one outer rim; never bridge surface cuts.

    The outer rim is the largest-area ring unless `outer` names it.
    """
    if outer is None:
        outer = max(rings, key=lambda ring: area(data, ring).length_squared)
    axes = projection_axes(data, outer)
    if axes is None:
        raise PatchProblem.from_indices(
            'Topopatch could not find a stable viewing direction to check which openings lie '
            + 'inside the outer border. Show Problem Vertices highlights that border.',set(outer))
    outer_vertices = set(outer)
    for ring in rings:
        check_deadline(deadline, 'checking patch holes')
        if ring is outer:
            continue
        hole_vertices = set(ring)
        if any(len(data.edge_faces.at(edge)) != 1 for edge in boundary
               if any(vertex in hole_vertices for vertex in ends(data, edge))):
            raise PatchProblem.from_indices('This opening borders existing unselected faces. Show Problem '
                + 'Vertices highlights its border. To replace those faces too, include them in the selection.',hole_vertices)
        if any(vertex in outer_vertices for vertex in ring):
            raise CircleRetry('A missing-face opening meets the outer border at the same vertex. '
                              + 'There is no unambiguous way to join a replacement at that point.')
        if not np.all(inside_many(data, ring, outer, axes, deadline)):
            raise PatchProblem.from_indices('In the projected view used to check the patch, an opening '
                + 'falls outside the apparent outer border. This can happen on curved surfaces. '
                + 'Show Problem Vertices highlights the opening.',hole_vertices)
    return outer


def area(data: MeshData, ring: list[int]) -> Vector:
    points = [data.point(vertex) for vertex in ring]
    origin = points[0]
    return sum(((a-origin).cross(b-origin) for a, b in zip(points, points[1:]+points[:1])),
               Vector())


def projection_axes(data: MeshData, outer: list[int]) -> tuple[int, int] | None:
    """Dropping the dominant normal axis preserves point-in-polygon containment."""
    normal = area(data, outer)
    if normal.length_squared == 0:
        return None
    dropped = max(range(3), key=lambda axis: abs(normal[axis]))
    first, second = (axis for axis in range(3) if axis != dropped)
    return first, second


def inside_many(data: MeshData, vertices: list[int], outer: list[int], axes: tuple[int, int],
                deadline: float | None = None) -> Flags:
    """Chunk ray crossings over float64 coordinates, matching Python scalar arithmetic."""
    border = data.source.positions[outer].astype(np.float64)
    first, second = border, np.roll(border, -1, axis=0)
    ax, ay = first[:, axes[0]], first[:, axes[1]]
    bx, by = second[:, axes[0]], second[:, axes[1]]
    nonhorizontal = np.not_equal(ay, by)
    ax, ay, bx, by = ax[nonhorizontal], ay[nonhorizontal], bx[nonhorizontal], by[nonhorizontal]
    result = np.empty(len(vertices), dtype=np.bool_)
    block = max(1, 262144 // max(1, len(ax)))
    for start in range(0, len(vertices), block):
        check_deadline(deadline, 'checking hole containment')
        points = data.source.positions[vertices[start:start + block]].astype(np.float64)
        x, y = points[:, axes[0], None], points[:, axes[1], None]
        crossings: Flags = np.not_equal(np.greater(ay, y), np.greater(by, y))
        crosses = np.logical_and(crossings, np.less(x, ax + (bx-ax)*(y-ay)/(by-ay)))
        counts = np.asarray(np.count_nonzero(crosses, axis=1), dtype=np.int32)
        result[start:start + len(points)] = np.remainder(counts, 2)
    return result


def projected_inside(data: MeshData, ring: list[int], outer: list[int],
                     deadline: float | None = None) -> bool:
    """Whether every ring vertex is inside the outer rim viewed along its facing direction."""
    axes = projection_axes(data, outer)
    return axes is not None and bool(np.all(inside_many(data, ring, outer, axes, deadline)))
