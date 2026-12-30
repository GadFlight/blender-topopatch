# SPDX-License-Identifier: CC0-1.0
"""Resolve source patch selections entirely as owned rows before binding legacy planners."""
import numpy as np
from mathutils import Vector
from .batch_data import MeshData, integer_list
from .batch_regions import (Enclosure, Region, RegionFaces, closed_boundary, edge_components,
                            enclosed_sides, face_components, selected_edges)
from .batch_boundary import (Facts, area, ends, region_boundary, ring_edges, winds_with,
                             require_visible, trace_rings)
from .geometry import CircleRetry, PatchProblem, check_deadline


def enclosed_region(data: MeshData, edge: int, barriers: set[int], deadline: float | None, *,
                    allow_holes: bool, allow_hidden_border: bool,
                    raise_rejection: bool = False, expand: bool = True) -> Enclosure | None:
    rejection: CircleRetry | None = None
    for faces in enclosed_sides(data, edge, barriers, deadline):
        boundary = closed_boundary(data, faces, barriers, allow_hidden_border=allow_hidden_border)
        if boundary is not None:
            return Enclosure(faces, boundary)
        if allow_holes:
            try:
                ring = region_boundary(data, faces, allow_holes=True, deadline=deadline,
                    allow_hidden_border=allow_hidden_border, outer_edges=barriers, expand=expand)
            except CircleRetry as error:
                if rejection is None:
                    rejection = error
                continue
            boundary = ring_edges(data, ring, Facts.capture(data, faces).edges)
            if boundary <= barriers:
                return Enclosure(faces, boundary)
    if raise_rejection and rejection is not None:
        raise rejection
    return None


def include_caps(data: MeshData, faces: set[int], deadline: float | None) -> None:
    """A coordinate circle can include enclosed faces without taking in any new vertices."""
    boundary = Facts.capture(data,faces).boundary
    rings = trace_rings(data,boundary).rings
    if len(rings)<2:
        return
    data.index()
    additions: set[int] = set()
    remaining = len(rings)
    for ring in rings:
        vertices = set(ring)
        cap: set[int] = set()
        for v in ring:
            check_deadline(deadline,'checking faces enclosed by the circle')
            for f in integer_list(data.vertex_faces.at(v)):
                if (f not in faces and not data.source.flags['.select_poly'].item(f)
                        and vertices.issuperset(integer_list(data.corners(f)))):
                    cap.add(f)
        if not cap:
            continue
        facts = Facts.capture(data,cap)
        if (facts.vertices==vertices and len(facts.boundary)==len(vertices)
                and facts.boundary<=boundary and len(vertices)+len(cap)==len(facts.edges)+1
                and all(len(data.edge_faces.at(e))==2 for e in facts.edges)
                and next(face_components(data,cap,deadline))==cap):
            additions.update(cap)
            remaining -= 1
    if remaining==1:
        faces.update(additions)


def within(data: MeshData, rim: set[int], deadline: float | None) -> set[int] | None:
    """The smaller set of faces with the edges `rim` on its border and nothing beyond its other
    borders, even when stray faces keep it from being a patch."""
    for faces in enclosed_sides(data,min(rim),rim,deadline):
        border = Facts.capture(data,faces).boundary
        if rim<=border and all(len(data.edge_faces.at(e))==1 for e in border-rim):
            return faces
    return None


def selected(data: MeshData, deadline: float | None, *, allow_holes: bool,
             allow_hidden_border: bool, expand: bool = True, coordinate_circle: bool = False) -> tuple[Region, ...]:
    """Preserve source selection semantics without binding intermediate faces or vertices."""
    check_deadline(deadline, 'finding selected patches')
    data.index_edges()
    flags = data.source.flags
    regions: list[RegionFaces] = []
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
                    allow_holes=allow_holes, allow_hidden_border=allow_hidden_border,expand=expand)
                if enclosure is not None:
                    faces.update(enclosure.faces)
        if len(faces) == 0:
            if not allow_hidden_border:
                require_visible(data, (v for e in component for v in ends(data, e)))
            opened = open_rim_region(data, component, deadline) if allow_holes else None
            if opened is not None:
                regions.append(opened)
                continue
            enclosure = enclosed_region(data, seed, component, deadline, allow_holes=allow_holes,
                allow_hidden_border=allow_hidden_border, raise_rejection=True,expand=expand)
            if enclosure is None or enclosure.boundary != component:
                raise CircleRetry('The selected border does not identify one enclosed repair '
                                  + 'area: it is open or branches, or the faces inside it meet '
                                  + 'hidden geometry or an edge shared by more than two faces. '
                                  + 'Select the faces to repair, or complete the border around '
                                  + 'them.')
            faces = enclosure.faces
        for reached in face_components(data, faces, deadline):
            if coordinate_circle and all(flags['.select_poly'].item(f) for f in reached):
                include_caps(data,reached,deadline)
            regions.append(RegionFaces(region_boundary(data, reached, allow_holes=allow_holes,
                deadline=deadline, allow_hidden_border=allow_hidden_border,
                outer_edges=component,expand=expand), reached))
    if len(regions) == 0:
        raise CircleRetry('Select the faces to use or select the edges of a closed border.')
    merged: list[RegionFaces] = []
    for region in regions:
        ring, faces = region.ring, region.faces
        overlapping = [other for other in merged if len(other.faces.intersection(faces)) > 0]
        if len(overlapping) > 0 and not allow_holes:
            raise CircleRetry('The selected borders enclose overlapping or nested patches. '
                              + 'Rebuilding them separately would replace the same faces twice. '
                              + 'Select their faces '
                              + 'as one area if they should be repaired together.')
        while len(overlapping) > 0:
            faces = faces.union(*(other.faces for other in overlapping))
            merged = [other for other in merged if len(other.faces.intersection(faces)) == 0]
            ring = region_boundary(data, faces, allow_holes=True, deadline=deadline,
                                   allow_hidden_border=allow_hidden_border,expand=expand)
            overlapping = [other for other in merged if len(other.faces.intersection(faces)) > 0]
        merged.append(RegionFaces(ring, faces))
    return tuple(Region(tuple(region.ring), frozenset(region.faces)) for region in merged)


def open_rim_region(data: MeshData, edges: set[int], deadline: float | None
                    ) -> RegionFaces | None:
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
        # The missing side is determined by mesh winding even on a folded rim.
        outside_faces = {f for edge in edges for f in integer_list(data.edge_faces.at(edge))}
        if winds_with(data, ring, outside_faces):
            ring = [ring[0], *ring[:0:-1]]
        return RegionFaces(ring, set())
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
    if not missing:
        return None
    reaches_outside = not inside.isdisjoint(outside)
    pending = list(inside)
    while len(pending) > 0:
        check_deadline(deadline, 'finding faces inside the incomplete rim')
        face = pending.pop()
        if (data.source.flags['.hide_poly'].item(face)
                or np.any(data.source.flags['.hide_vert'][data.corners(face)])
                or np.any(data.source.flags['.hide_edge'][data.face_edges(face)])):
            raise PatchProblem.from_indices('Following the selected border reached hidden geometry. '
                + 'Show Problem Vertices marks the affected face corners. Reveal the faces with Alt+H '
                + 'if you want to include them.',set(integer_list(data.corners(face))))
        face_edges = integer_list(data.face_edges(face))
        junctions = {v for e in face_edges if len(data.edge_faces.at(e))>2 for v in ends(data,e)}
        if junctions:
            raise PatchProblem.from_indices('More than two faces meet at an edge beyond the selected '
                + 'border. Show Problem Vertices marks the edge ends. Select the faces you want to replace.',junctions)
        for edge in face_edges:
            if edge in edges:
                continue
            for neighbor in integer_list(data.edge_faces.at(edge)):
                if neighbor not in inside:
                    inside.add(neighbor)
                    reaches_outside |= neighbor in outside
                    pending.append(neighbor)
        if reaches_outside:
            raise CircleRetry('Following the selected border reached faces on both sides. Select the '
                              + 'faces you want to replace.')
    # The outside face winds against the inside, so agreeing with it means reversing.
    if winds_with(data, ring, outside):
        ring = [ring[0], *ring[:0:-1]]
    return RegionFaces(ring, inside)
