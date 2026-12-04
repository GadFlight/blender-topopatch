"""Resolve source patch selections entirely as owned rows before binding legacy planners."""
import numpy as np
from mathutils import Vector
from .geometry_core import remaining_seconds, native_call
from .batch_data import MeshData, integer_list
from .batch_regions import Region, closed_boundary, edge_components, enclosed_sides, face_components
from .batch_regions import selected_edges
from .batch_boundary import Facts, area, ends, region_boundary, ring_edges, winds_with
from .batch_boundary import native_refusal, require_visible
from .geometry import CircleRetry, check_deadline
from .analysis_engine import current_engine, using_native


def enclosed_region(data: MeshData, edge: int, barriers: set[int], deadline: float | None, *,
                    allow_holes: bool, allow_hidden_border: bool,
                    raise_rejection: bool = False) -> tuple[set[int], set[int]] | None:
    rejection: CircleRetry | None = None
    for faces in enclosed_sides(data, edge, barriers, deadline):
        boundary = closed_boundary(data, faces, barriers, allow_hidden_border=allow_hidden_border)
        if boundary is not None:
            return faces, boundary
        if allow_holes:
            try:
                ring = region_boundary(data, faces, allow_holes=True, deadline=deadline,
                    allow_hidden_border=allow_hidden_border, outer_edges=barriers)
            except CircleRetry as error:
                if rejection is None:
                    rejection = error
                continue
            boundary = ring_edges(data, ring, Facts.capture(data, faces).edges)
            if boundary <= barriers:
                return faces, boundary
    if raise_rejection and rejection is not None:
        raise rejection
    return None


def selected(data: MeshData, deadline: float | None, *, allow_holes: bool,
             allow_hidden_border: bool) -> tuple[Region, ...]:
    """Preserve source selection semantics without binding intermediate faces or vertices."""
    check_deadline(deadline, 'finding selected patches')
    engine = current_engine() if using_native() else None
    if engine is not None:
        with native_call('finding selected patches', refusal=native_refusal):
            context = data.native_regions(deadline)
            assert context is not None
            native_regions = context.selected(allow_holes,allow_hidden_border,
                remaining_seconds(deadline))
        return tuple((tuple(ring),frozenset(faces)) for ring,faces in native_regions)
    data.index_edges()
    flags = data.source.flags
    regions: list[tuple[list[int], set[int]]] = []
    for component in edge_components(data, selected_edges(data), deadline):
        seed = min(component)
        linked = {f for e in component for f in integer_list(data.edge_faces.at(e))}
        if len(linked) == 0:
            continue
        faces = {f for f in linked if flags['.select_poly'].item(f)
                 and not flags['.hide_poly'].item(f)}
        if len(faces) > 0:
            extra = component - Facts.capture(data, faces).edges
            if len(extra) > 0:
                enclosure = enclosed_region(data, min(extra), component, deadline,
                    allow_holes=allow_holes, allow_hidden_border=allow_hidden_border)
                if enclosure is not None:
                    faces.update(enclosure[0])
        if len(faces) == 0:
            if not allow_hidden_border:
                require_visible(data, (v for e in component for v in ends(data, e)))
            opened = open_rim_region(data, component, deadline) if allow_holes else None
            if opened is not None:
                regions.append(opened)
                continue
            enclosure = enclosed_region(data, seed, component, deadline, allow_holes=allow_holes,
                allow_hidden_border=allow_hidden_border, raise_rejection=True)
            if enclosure is None or enclosure[1] != component:
                raise CircleRetry('The selected border does not identify one enclosed repair '
                                  + 'area: it is open or branches, or the faces inside it meet '
                                  + 'hidden geometry or an edge shared by more than two faces. '
                                  + 'Select the faces to repair, or complete the border around '
                                  + 'them.')
            faces = enclosure[0]
        for reached in face_components(data, faces, deadline):
            regions.append((region_boundary(data, reached, allow_holes=allow_holes,
                deadline=deadline, allow_hidden_border=allow_hidden_border,
                outer_edges=component), reached))
    if len(regions) == 0:
        raise CircleRetry('Select a filled patch or a closed boundary around existing faces.')
    merged: list[tuple[list[int], set[int]]] = []
    for ring, faces in regions:
        overlapping = [(r, f) for r, f in merged if len(f.intersection(faces)) > 0]
        if len(overlapping) > 0 and not allow_holes:
            raise CircleRetry('The selected borders enclose overlapping or nested patches. '
                              + 'Rebuilding them separately would replace the same faces twice. '
                              + 'Select their faces '
                              + 'as one area if they should be repaired together.')
        while len(overlapping) > 0:
            faces = faces.union(*(f for _, f in overlapping))
            merged = [(r, f) for r, f in merged if len(f.intersection(faces)) == 0]
            ring = region_boundary(data, faces, allow_holes=True, deadline=deadline,
                                   allow_hidden_border=allow_hidden_border)
            overlapping = [(r, f) for r, f in merged if len(f.intersection(faces)) > 0]
        merged.append((ring, faces))
    return tuple((tuple(ring), frozenset(faces)) for ring, faces in merged)


def open_rim_region(data: MeshData, edges: set[int], deadline: float | None, *,
                    require_missing: bool = True) -> tuple[list[int], set[int]] | None:
    """Resolve a rim bordering missing faces, keeping its outside surface excluded."""
    data.index_neighbors()
    if any(len(data.edge_faces.at(edge)) not in (1, 2) or any(
            data.source.flags['.hide_poly'].item(f) for f in integer_list(data.edge_faces.at(edge)))
           for edge in edges):
        return None
    centers: dict[int, Vector] = {}
    def center(face: int) -> Vector:
        if face not in centers:
            corners = integer_list(data.corners(face))
            centers[face] = sum((data.point(v) for v in corners), Vector()) / len(corners)
        return centers[face]
    neighbors: dict[int, list[int]] = {}
    for edge in edges:
        a, b = ends(data, edge)
        neighbors.setdefault(a, []).append(b)
        neighbors.setdefault(b, []).append(a)
    if any(len(adjacent) != 2 for adjacent in neighbors.values()):
        return None
    start = min(neighbors, key=lambda v: v)
    ring = [start]
    previous, current = start, min(neighbors[start], key=lambda v: v)
    while current != start:
        ring.append(current)
        previous, current = current, next(v for v in neighbors[current] if v != previous)
    if len(ring) != len(edges):
        return None
    edge_lookup = {frozenset(ends(data, e)): e for e in edges}
    normal = area(data, ring)
    if all(len(data.edge_faces.at(edge)) == 1 for edge in edges):
        # A whole hole border has faces on one side only, so per-edge agreement is not
        # needed. On a bent hole, faces nearly edge-on to the average plane can test as
        # inside; a majority decides that the existing surface is outside.
        votes = [(data.point(b)-data.point(a)).cross(
            center(data.edge_faces.at(edge_lookup[frozenset((a, b))]).item(0))-data.point(a))
            .dot(normal) for a, b in zip(ring, ring[1:]+ring[:1])]
        if sum(vote < 0 for vote in votes) > sum(vote > 0 for vote in votes):
            outside_faces = {f for edge in edges for f in integer_list(data.edge_faces.at(edge))}
            if winds_with(data, ring, outside_faces, edge_lookup[frozenset(ring[:2])]):
                ring = [ring[0], *ring[:0:-1]]
            return ring, set()
    inside: set[int] = set()
    outside: set[int] = set()
    missing = False
    for a, b in zip(ring, ring[1:]+ring[:1]):
        origin, direction = data.point(a), data.point(b)-data.point(a)
        edge = edge_lookup[frozenset((a, b))]
        inward = [f for f in integer_list(data.edge_faces.at(edge))
                  if direction.cross(center(f)-origin).dot(normal) > 0]
        outward = [f for f in integer_list(data.edge_faces.at(edge))
                   if direction.cross(center(f)-origin).dot(normal) < 0]
        if len(outward) != 1 or len(inward) + len(outward) != len(data.edge_faces.at(edge)):
            return None
        inside.update(inward)
        outside.update(outward)
        missing |= len(inward) == 0
    if require_missing and not missing:
        return None
    reaches_outside = not inside.isdisjoint(outside)
    pending = list(inside)
    while len(pending) > 0:
        check_deadline(deadline, 'finding faces inside the incomplete rim')
        face = pending.pop()
        if (data.source.flags['.hide_poly'].item(face)
                or np.any(data.source.flags['.hide_vert'][data.corners(face)])
                or np.any(data.source.flags['.hide_edge'][data.face_edges(face)])):
            if not require_missing:
                raise CircleRetry('Following the outer rim reaches hidden geometry beyond the '
                    + 'selected faces, possibly across an unselected visible buffer. Topopatch '
                    + 'cannot fill this rim while preserving that interior. Select a single '
                    + 'filled patch to rebuild, or use Relax to preserve a band between two '
                    + 'borders. No geometry was changed.')
            raise CircleRetry('Following the selected rim reaches hidden geometry. Topopatch will '
                              + 'not change faces you cannot see. Reveal them with Alt+H if they '
                                + 'should be '
                              + 'repaired too.')
        if any(len(data.edge_faces.at(e)) > 2 for e in integer_list(data.face_edges(face))):
            raise CircleRetry('More than two faces meet along an edge in the area being followed. '
                              + 'Topopatch cannot safely decide which attached surface belongs to '
                              + 'the selected repair without a complete enclosing border.')
        for edge in integer_list(data.face_edges(face)):
            if edge in edges:
                continue
            for neighbor in integer_list(data.edge_faces.at(edge)):
                if neighbor not in inside:
                    inside.add(neighbor)
                    reaches_outside |= neighbor in outside
                    pending.append(neighbor)
        if reaches_outside:
            raise CircleRetry('The selected rim does not separate the patch from the outside '
                              + 'surface. Select a closed border around the repair.')
    # The outside face winds against the inside, so agreeing with it means reversing.
    if winds_with(data, ring, outside, edge_lookup[frozenset(ring[:2])]):
        ring = [ring[0], *ring[:0:-1]]
    return ring, inside
