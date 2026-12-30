# SPDX-License-Identifier: CC0-1.0
"""Coordinate-only outward relaxation over owned topology and reflection indices."""
from dataclasses import dataclass
from math import dist
from typing import final
import numpy as np
from mathutils import Vector
from .geometry_core import remaining_seconds
from .batch_boundary import native_refusal
from .batch_arrays import AxisMap, map_buffers, Maps, MirrorRows, UNPAIRED, Unpaired
from .batch_data import CoordinatePlan, Flags, Floats, FloatVector, Integers, MeshData, integer_list
from .geometry import CircleRetry, PatchProblem, check_deadline, polygon_failure, native_call
from .symmetry import Member, MissingSourceMirror, Orbit, SymmetryError
from . import batch_face_checks as face_checks
from . import batch_screening
from . import analysis_engine, crossings
from . import batch_relaxation as relaxation


@dataclass
class Patch:
    rim: Integers
    interior: Integers


@dataclass(frozen=True)
class OrbitGroups:
    """The vertex orbits among some vertices, one row each, and per member the sign that
    reflects a position onto the orbit's first member."""
    members: Integers
    signs: np.ndarray[tuple[int, int, int], np.dtype[np.float32]]


@dataclass(frozen=True)
class Normals:
    """Unit normals of a table's faces and of its moving vertices."""
    faces: Floats
    vertices: Floats


@dataclass(frozen=True)
class FaceGeometry:
    """Unit normals and areas of a table's faces (native `region_conform::FaceGeometry`)."""
    normals: Floats
    areas: FloatVector


@final
class Reflections:
    maps: Maps
    cached: dict[int, Orbit]

    def __init__(self, maps: Maps) -> None:
        self.maps = maps
        self.cached = {}

    def orbit(self, vertex: int) -> Orbit:
        cached = self.cached.get(vertex)
        if cached is not None:
            return cached
        members = [Member(vertex, 0)]
        for entry in self.maps:
            for member in tuple(members):
                other = entry.map.get(member.vertex)
                if other is UNPAIRED:
                    raise MissingSourceMirror(member.vertex, entry.axis)
                members.append(Member(other, member.mask | (1 << entry.axis)))
        result = Orbit(tuple(members))
        by_mask = result.by_mask()
        if any(entry.map.get(member.vertex) != by_mask[member.mask ^ (1 << entry.axis)]
               for member in members for entry in self.maps):
            raise SymmetryError('The enabled symmetry axes give conflicting vertex matches.')
        self.cached[vertex] = result
        return result

    def expand(self, vertices: set[int]) -> set[int]:
        return {member.vertex for vertex in vertices for member in self.orbit(vertex)}

    def groups(self, vertices: Integers) -> OrbitGroups:
        visited: set[int] = set()
        indices: list[list[int]] = []
        signs: list[list[tuple[float, float, float]]] = []
        for vertex in integer_list(vertices):
            if int(vertex) in visited:
                continue
            orbit = self.orbit(int(vertex))
            indices.append(list(orbit.vertices()))
            signs.append([(-1. if member.mask & 1 else 1., -1. if member.mask & 2 else 1.,
                           -1. if member.mask & 4 else 1.) for member in orbit])
            visited.update(orbit.vertices())
        width = 1 << len(self.maps)
        return OrbitGroups(np.array(indices, dtype=np.int32).reshape(-1, width),
                           np.array(signs, dtype=np.float32).reshape(-1, width, 3))


type SourceMaps = Maps


def restore_symmetry(data: MeshData, maps: SourceMaps, deadline: float | None) -> SourceMaps:
    """Complete missing border pairs using reciprocal, unique neighborhoods in the capture."""
    if not maps:
        return maps
    native = data.native_regions(deadline)
    if native is not None:
        with native_call('restoring mirror pairs'):
            owner = native.restore_symmetry(data.source_map_owner(maps) or map_buffers(maps),
                                            remaining_seconds(deadline))
        if owner is None:
            return maps
        restored = tuple(AxisMap(view.axis,MirrorRows(np.frombuffer(view.rows,dtype=np.int32)))
                         for view in owner.maps_view())
        data.bind_source_maps(restored,owner)
        return restored

    data.index()
    source = data.source
    selected = source.flags['.select_vert']
    faces = source.flags['.select_poly']
    def neighbors(v: int) -> list[int]:
        return integer_list(data.neighbors(v))
    def inferred(v: int, mapping: MirrorRows) -> int | Unpaired:
        """The one vertex whose paired neighbors mirror those of `v`."""
        anchors: set[int] = set()
        adjacent = neighbors(v)
        for n in adjacent:
            other = mapping.get(n)
            if other is not UNPAIRED:
                if mapping.get(other)!=n:
                    return UNPAIRED
                anchors.add(other)
        if len(anchors)<2:
            return UNPAIRED
        found = UNPAIRED
        for w in neighbors(min(anchors)):
            check_deadline(deadline,'restoring mirror pairs')
            if mapping.get(w) is UNPAIRED and len(data.vertex_edges.at(w))==len(adjacent) and anchors.issubset(neighbors(w)):
                if found is not UNPAIRED:
                    return UNPAIRED
                found = w
        return found

    def border(v: int) -> bool:
        for e in integer_list(data.vertex_edges.at(v)):
            linked = data.edge_faces.at(e)
            if len(linked)<2 or not np.all(faces[linked]):
                return True
        return False

    def point(v: int) -> tuple[float,float,float]:
        return source.positions.item(v,0),source.positions.item(v,1),source.positions.item(v,2)

    repairs: list[tuple[int,int,int]] = []
    for column,entry in enumerate(maps):
        axis, mapping = entry.axis, entry.map
        for v in integer_list(np.flatnonzero(selected & ~mapping.matched()
                                             & ~data.hidden_geometry).astype(np.int32)):
            check_deadline(deadline,'restoring mirror pairs')
            if not border(v):
                continue
            w = inferred(v,mapping)
            if w is UNPAIRED or w==v or data.hidden_geometry.item(w) or inferred(w,mapping)!=v:
                continue
            target = list(point(v))
            target[axis] *= -1
            gap = dist(target,point(w))
            if all(2*gap<dist(point(i),point(n)) for i in (v,w) for n in neighbors(i)):
                repairs.append((column,v,w))
    if not repairs:
        return maps
    rows = [entry.map for entry in maps]
    for column,v,w in repairs:
        rows[column] = rows[column].with_pairs(np.array([v],dtype=np.int32),
                                               np.array([w],dtype=np.int32))
    result = tuple(AxisMap(entry.axis,mapping) for entry,mapping in zip(maps,rows,strict=True))
    correspondence = Reflections(result)
    try:
        for _,v,_ in repairs:
            check_deadline(deadline,'restoring mirror pairs')
            _ = correspondence.orbit(v)
    except SymmetryError:
        return maps
    return result


class PolygonTable:
    """Local corner tables; sweep costs depend on the affected neighborhood."""
    polygons: list[Integers]
    starts: Integers
    corners: Integers
    next: Integers
    previous: Integers
    owners: Integers
    vertices: Integers
    local: Integers
    moving: Integers
    present: Flags
    sizes: Integers

    def __init__(self, polygons: list[Integers], vertices: Integers) -> None:
        self.polygons = polygons
        sizes = np.array([len(p) for p in self.polygons], dtype=np.int32)
        self.starts = np.concatenate(
            (np.zeros(1, dtype=np.int32), np.cumsum(sizes, dtype=np.int32)[:-1]))
        self.corners = np.concatenate(self.polygons)
        starts = self.starts[sizes > 0]
        ends = starts+sizes[sizes > 0]-1
        following = np.arange(len(self.corners), dtype=np.int32)+1
        following[ends] = starts
        preceding = np.arange(len(self.corners), dtype=np.int32)-1
        preceding[starts] = ends
        self.next, self.previous = self.corners[following], self.corners[preceding]
        self.owners = np.repeat(np.arange(len(sizes), dtype=np.int32), sizes)
        self.vertices, local = np.unique(self.corners, return_inverse=True)
        self.local = local.astype(np.int32)
        self.moving = np.searchsorted(self.vertices, vertices).astype(np.int32)
        self.present = np.isin(vertices, self.vertices)
        self.sizes = sizes

    def localize(self, scope: Integers) -> None:
        """Remap once so candidate copies contain only the neighborhood, not the full mesh."""
        self.polygons = [np.searchsorted(scope, p).astype(np.int32) for p in self.polygons]
        self.corners = np.searchsorted(scope, self.corners).astype(np.int32)
        self.next = np.searchsorted(scope, self.next).astype(np.int32)
        self.previous = np.searchsorted(scope, self.previous).astype(np.int32)

    def normals(self, positions: Floats) -> Normals:
        points: Floats = positions[self.corners]
        before: Floats = positions[self.previous] - points
        after: Floats = positions[self.next] - points
        cross: Floats = np.cross(after, before)
        face_normals = self.face_geometry(positions).normals
        cross_length: FloatVector = np.asarray(np.linalg.norm(cross, axis=1), dtype=np.float32)
        dots: FloatVector = np.asarray(np.sum(before * after, axis=1), dtype=np.float32)
        angles: FloatVector = np.arctan2(cross_length, dots)
        normals: Floats = np.zeros((len(self.vertices), 3), dtype=np.float32)
        np.add.at(normals, self.local, face_normals[self.owners] * angles[:, None])
        sizes: FloatVector = np.asarray(np.linalg.norm(normals, axis=1), dtype=np.float32)
        normals /= np.maximum(sizes[:, None], np.finfo(np.float32).tiny)
        moving: Floats = np.zeros((len(self.moving), 3), dtype=np.float32)
        moving[self.present] = normals[self.moving[self.present]]
        return Normals(face_normals, moving)

    def blocked(self, positions: Floats, reference: Floats, deadline: float | None, *,
                final: bool = False) -> set[int]:
        # Unchanged input defects are preserved; every changed face remains checked.
        changed: Flags = np.asarray(np.any(np.not_equal(
            positions[self.corners], reference[self.corners]), axis=1), dtype=np.bool_)
        affected: Flags = np.logical_or.reduceat(changed, self.starts)
        if final:
            return {int(v) for face in self.final_failures(positions, deadline)
                    if affected.item(face) for v in integer_list(self.polygons[face])}
        geometry = self.face_geometry(reference)
        normals, areas = geometry.normals, geometry.areas
        bad: set[int] = set()
        accepted = np.zeros(len(self.polygons), dtype=np.bool_)
        for size in (3, 4):
            small = np.flatnonzero(np.equal(self.sizes, size)).astype(np.int32)
            corners = self.corners[self.starts[small, None]+np.arange(size)]
            accepted[small] = batch_screening.clear(positions[corners], normals[small], areas[small])
        wanted = integer_list(np.flatnonzero(~accepted).astype(np.int32))
        for index in wanted:
            if not affected.item(index):
                continue
            polygon = self.polygons[index]
            check_deadline(deadline, 'checking the reshaped faces')
            points = vector_rows(positions[polygon])
            normal = vector_rows(normals[index:index + 1])[0]
            failed = polygon_failure(points, normal, areas.item(index), deadline) is not None
            if failed:
                bad.update(integer_list(polygon))
        return bad

    def final_failures(self, positions: Floats, deadline: float | None) -> list[int]:
        offsets = np.append(self.starts, np.int32(len(self.corners)))
        return face_checks.failures(positions[self.corners], offsets, deadline)

    def face_geometry(self, positions: Floats) -> FaceGeometry:
        """BM_face_calc_area is half Newell's length; local origins reduce cancellation."""
        points: Floats = positions[self.corners]
        origins = points[self.starts][self.owners]
        cross: Floats = np.add.reduceat(np.cross(points - origins, positions[self.next] - origins),
                                        self.starts)
        lengths: FloatVector = np.asarray(np.linalg.norm(cross, axis=1), dtype=np.float32)
        normals: Floats = (
            cross / np.maximum(lengths[:, None], np.finfo(np.float32).tiny)).astype(np.float32)
        return FaceGeometry(normals, lengths * np.float32(.5))


@final
class Faces(PolygonTable):
    faces: Integers

    def __init__(self, mesh: MeshData, vertices: Integers) -> None:
        self.faces = mesh.affected(vertices)
        super().__init__([mesh.corners(i) for i in integer_list(self.faces)], vertices)


def plan(mesh: MeshData, patch: Patch | None, layers: int, move_boundary: bool,
         maps: Maps, manifold: Flags | None,
         deadline: float | None) -> CoordinatePlan:
    """Plan from owned arrays; only final n-gon verification calls a temporary Mesh adapter."""
    check_deadline(deadline, 'preparing outward relaxation')
    if patch is None:
        with native_call('relaxing the surroundings', refusal=native_refusal):
            regions = mesh.native_regions(deadline)
            assert regions is not None
            moved = regions.relax_outward(
                layers, move_boundary, mesh.source_map_owner(maps) or map_buffers(maps),
                remaining_seconds(deadline))
        return CoordinatePlan(np.frombuffer(moved.rows, dtype=np.int32),
                              np.frombuffer(moved.positions, dtype=np.float32).reshape(-1, 3))
    # The Rust helper plans the whole selection above; a region is Python Code Only input.
    assert not analysis_engine.using_native(), 'A relaxation region needs Python Code Only'
    rim, interior = set(map(int, patch.rim)), set(map(int, patch.interior))
    if move_boundary:
        broken = patch.rim if manifold is None else patch.rim[~manifold[patch.rim]]
        if len(broken):
            raise PatchProblem.from_indices('The boundary touches nonmanifold geometry. '
                + 'Keep Relax Boundary off, or repair those connections first.', set(integer_list(broken)))
    mesh.index()
    symmetry = Reflections(maps)
    source = mesh.source
    movable = relaxation.grow(mesh, rim, interior, layers, move_boundary, deadline).movable
    relaxation.protect(movable, rim, interior, move_boundary, mesh.hidden_geometry, symmetry.orbit)
    vertices = np.array(sorted(movable), dtype=np.int32)
    if len(vertices) == 0:
        return CoordinatePlan(vertices, source.positions[vertices])
    faces = Faces(mesh, vertices)
    orbit_groups = symmetry.groups(vertices)
    groups, signs = orbit_groups.members, orbit_groups.signs
    neighbors = [integer_list(mesh.neighbors(v)) for v in integer_list(vertices)]
    linked = np.array([v for row in neighbors for v in row], dtype=np.int32)
    ring_edges = np.concatenate([mesh.vertex_edges.at(v) for v in rim])
    ends = source.edges[ring_edges]
    vectors: Floats = source.positions[ends[:, 1]] - source.positions[ends[:, 0]]
    lengths: FloatVector = np.asarray(np.linalg.norm(vectors, axis=1), dtype=np.float32)
    tolerance = float(np.mean(lengths)) * 1e-5
    scope = np.unique(np.concatenate((faces.corners, linked, vertices)))
    faces.localize(scope)
    vertices = np.searchsorted(scope, vertices).astype(np.int32)
    groups = np.searchsorted(scope, groups).astype(np.int32)
    neighbors = [integer_list(np.searchsorted(scope, row).astype(np.int32)) for row in neighbors]
    initial = source.positions[scope].copy()

    def project(proposal: Floats, _only: list[int]) -> None:
        points: np.ndarray[tuple[int, int, int], np.dtype[np.float64]] = (
            proposal[groups].astype(np.float64))
        means: np.ndarray[tuple[int, int], np.dtype[np.float64]] = np.asarray(
            np.mean(points * signs, axis=1), dtype=np.float64)
        proposal[groups] = (means[:, None, :] * signs).astype(np.float32)

    def expand(bad: set[int]) -> set[int]:
        blocked = symmetry.expand({scope.item(v) for v in bad}) & movable
        return set(integer_list(np.searchsorted(scope, sorted(blocked)).astype(np.int32)))
    def final_blocks(proposal: Floats, _baseline: Floats) -> set[int]:
        bad = faces.blocked(proposal, initial, deadline, final=True)
        moved = {scope.item(v): Vector((proposal.item(v, 0), proposal.item(v, 1), proposal.item(v, 2)))
                 for v in integer_list(vertices)}
        crossed = crossings.vertices(mesh, crossings.started(mesh, moved, set(), deadline))
        rows = np.searchsorted(scope, np.array(sorted(crossed & movable), dtype=np.int32))
        return bad | set(integer_list(rows.astype(np.int32)))
    positions = relaxation.Sweep(initial,vertices,neighbors,faces,tolerance,True,
                                 deadline,project,expand,final_blocks).run()
    if (np.any(np.not_equal(positions[vertices], initial[vertices]))
            and len(final_blocks(positions, positions)) > 0):
        raise CircleRetry('The relaxed surroundings would fold a face. Try fewer outer layers.')
    changed = vertices[np.linalg.norm(positions[vertices] - initial[vertices], axis=1) > 1e-10]
    return CoordinatePlan(scope[changed], positions[changed])


def vector_rows(values: Floats) -> list[Vector]:
    return [Vector((values.item(i, 0), values.item(i, 1), values.item(i, 2)))
            for i in range(len(values))]
