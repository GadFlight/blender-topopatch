# SPDX-License-Identifier: CC0-1.0
"""Owned reflected replacement topology and removal plans, before publication."""
from collections.abc import Callable
from dataclasses import dataclass
from mathutils import Vector
from .attributes import Donor
from .batch_data import MeshData, integer_list
from .batch_region_input import Image
from .patch_application import Region
from . import batch_reflection as reflection
from . import adaptive_input
from . import adaptive_topology as topology
from . import geometry
from . import symmetry


@dataclass(frozen=True)
class Plan:
    layout: topology.Patch
    vertices: tuple[int, ...]
    edges: tuple[int, ...]
    faces: tuple[int, ...]
    donors: frozenset[int]
    # Source rim edge -> the faces it keeps, in `patch_application.Region.counts` form.
    counts: dict[int, int]


@dataclass(frozen=True, slots=True)
class ReflectedRegion:
    """A planned mirrored copy and whether its side of the selection was selected."""
    record: Region
    selected: bool


def creation_order(layout: topology.Patch) -> topology.Patch:
    """Match clone creation order: boundary, then first face-corner occurrence."""
    order = list(dict.fromkeys([*range(layout.boundary), *(v for f in layout.faces for v in f)]))
    rows = {v: i for i, v in enumerate(order)}
    return topology.Patch(layout.boundary, tuple(layout.points[v] for v in order),
                          tuple(tuple(rows[v] for v in face) for face in layout.faces))


def reflected(source: topology.Patch, target: adaptive_input.Graph,
              region: frozenset[int], mask: int, deadline: float | None) -> Plan:
    """The target's first boundary vertices correspond to source order, after reflection.

    All IDs in the returned removals and donor set name the acquired source phase.
    Local topology indices are used only inside the immutable reflected layout.
    The caller must preserve that phase until installation; no BMesh is retained here.
    """
    geometry.check_deadline(deadline, 'planning mirrored patch topology')
    count = source.boundary
    reflected_points = [symmetry.reflected(Vector(point), mask) for point in source.points]
    points = tuple((p.x, p.y, p.z) for p in reflected_points)
    if any((Vector(a)-Vector(b)).length > symmetry.MIRROR_DISTANCE
           for a, b in zip(points[:count], target.points[:count], strict=True)):
        raise symmetry.SymmetryError('The two patch borders occupy different positions when '
            + 'reflected. Enable Ignore Symmetry to fill the selected side independently.')
    points = target.points[:count]+points[count:]
    faces = tuple((face[0], *face[:0:-1]) if mask.bit_count() % 2 else face
                  for face in source.faces)
    selected = {i for i, key in enumerate(target.face_keys) if key in region}
    inside = {v for i in selected for v in target.faces[i]}-set(range(count))
    incidence: dict[frozenset[int], list[tuple[int, int]]] = {}
    for i, face in enumerate(target.faces):
        for a, b in zip(face, face[1:]+face[:1]):
            incidence.setdefault(frozenset((a, b)), []).append((i, a))
    if (any(v in inside for i, face in enumerate(target.faces) if i not in selected for v in face)
            or any((a in inside or b in inside) and frozenset((a, b)) not in incidence
                   for a, b in target.edges)):
        raise symmetry.SymmetryError('The mirrored interior has attachments outside its patch.')
    barriers = {frozenset((i, (i+1) % count)) for i in range(count)}
    indices = {frozenset(edge): i for i, edge in enumerate(target.edges)}
    if not barriers <= indices.keys():
        raise symmetry.SymmetryError('The mirrored boundary is missing an edge.')
    counts: dict[int, int] = {}
    # Whether each source boundary edge's retained winding runs along its stored direction.
    directions: dict[int, bool] = {}
    donors = set(region)
    for edge in barriers:
        i = indices[edge]
        old = [(face, start) for face, start in incidence.get(edge, ()) if face in selected]
        outside = [(face, start) for face, start in incidence.get(edge, ()) if face not in selected]
        counts[target.edge_keys[i]] = len(outside)+1
        if len(old) == 1:
            directions[target.edge_keys[i]] = old[0][1] == target.edges[i][0]
        elif not old and len(outside) == 1:
            directions[target.edge_keys[i]] = outside[0][1] != target.edges[i][0]
        if not region:
            donors.update(target.face_keys[face] for face, _ in outside)
    deleted = {edge for edge, linked in incidence.items()
               if edge not in barriers and any(face in selected for face, _ in linked)}
    if any(face not in selected for edge in deleted for face, _ in incidence[edge]):
        raise symmetry.SymmetryError('The mirrored interior has edges shared with faces outside '
                                     + 'its patch.')
    proposed: dict[frozenset[int], list[int]] = {}
    for face in faces:
        for a, b in zip(face, face[1:]+face[:1]):
            proposed.setdefault(frozenset((a, b)), []).append(a)
    if any(len(proposed.get(edge, ())) != 1 for edge in barriers):
        raise symmetry.SymmetryError('The mirrored replacement did not join its '
                                     + 'boundary correctly.')
    for edge in barriers:
        i = indices[edge]
        key = target.edge_keys[i]
        if key in directions and (proposed[edge][0] == target.edges[i][0]) != directions[key]:
            raise symmetry.SymmetryError('The mirrored replacement conflicts '
                                         + 'with boundary winding.')
    geometry.check_deadline(deadline, 'planning mirrored patch topology')
    return Plan(topology.Patch(count, points, faces),
        tuple(sorted(target.vertex_keys[i] for i in inside)),
        tuple(sorted(target.edge_keys[indices[edge]] for edge in deleted)),
        tuple(sorted(region)), frozenset(donors), dict(sorted(counts.items())))


def regions(data: MeshData, layout: topology.Patch, images: list[Image],
            capture: Callable[[tuple[int, ...]], Donor], deadline: float | None,
            initial: dict[int, Vector] | None = None) -> list[ReflectedRegion]:
    """Plan distinct reflected regions and their donors; free partial output on refusal."""
    initial = initial or {}
    records: list[ReflectedRegion] = []
    try:
        source = creation_order(layout)
        canonical = frozenset(images[0].ring)
        completed = {canonical}
        for image in images[1:]:
            key = frozenset(image.ring)
            if key == canonical:
                points = [Vector(p) for p in source.points]
                partners = reflection.disk_mapping(points,source.faces,source.boundary,image.mask,
                    symmetry.MIRROR_DISTANCE,lambda: geometry.check_deadline(deadline),
                    symmetry.SymmetryMismatch)
                if any((symmetry.reflected(points[i],image.mask)-points[j]).length
                       > symmetry.MIRROR_DISTANCE for i,j in partners.items()):
                    raise symmetry.SymmetryMismatch(
                        'Paired vertices in the finished fill disagree across the mirror plane.')
            elif key not in completed:
                aligned = list(reversed(image.ring)) if image.mask.bit_count() % 2 else image.ring
                coordinates = {v: (p.x, p.y, p.z) for v, p in initial.items()}
                graph = adaptive_input.Graph.from_region(data,tuple(aligned),image.faces,coordinates,deadline)
                copied = reflected(source, graph, image.faces,
                                          image.mask, deadline)
                captured = capture(tuple(sorted(copied.donors)))
                records.append(ReflectedRegion(Region(tuple(aligned), copied.faces, copied.edges,
                    copied.vertices, copied.counts, {}, layout=copied.layout, donor=captured),
                    image.selected))
                if initial:
                    vertices = sorted({v for row in copied.donors
                                       for v in integer_list(data.corners(row))})
                    captured.reposition(vertices, initial)
                completed.add(key)

        return records
    except BaseException:
        for copy in records:
            copy.record.free()
        raise
