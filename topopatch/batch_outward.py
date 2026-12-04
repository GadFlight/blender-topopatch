"""Coordinate-only outward relaxation over owned topology and reflection indices."""
from dataclasses import dataclass
from typing import final
import numpy as np
from mathutils import Vector
from .geometry_core import remaining_seconds
from .batch_boundary import native_refusal
from .batch_data import CoordinatePlan, Flags, Floats, FloatVector, Integers, MeshData, integer_list
from .geometry import CircleRetry, check_deadline, polygon_failure, native_call
from .symmetry import MissingSourceMirror, SymmetryError
from . import batch_face_checks as face_checks
from . import batch_screening
from . import analysis_engine
from . import batch_relaxation as relaxation


@dataclass
class Patch:
    rim: Integers
    interior: Integers


@final
class Reflections:
    maps: tuple[tuple[int, Integers], ...]
    cached: dict[int, tuple[tuple[int, int], ...]]

    def __init__(self, maps: tuple[tuple[int, Integers], ...]) -> None:
        self.maps = maps
        self.cached = {}

    def orbit(self, vertex: int) -> tuple[tuple[int, int], ...]:
        cached = self.cached.get(vertex)
        if cached is not None:
            return cached
        members = [(vertex, 0)]
        for axis, mapping in self.maps:
            for member, mask in tuple(members):
                other = mapping.item(member)
                if other < 0:
                    raise MissingSourceMirror(member, axis)
                members.append((other, mask | (1 << axis)))
        by_mask = dict((mask, member) for member, mask in members)
        if any(mapping.item(member) != by_mask[mask ^ (1 << axis)] for member,
               mask in members for axis, mapping in self.maps):
            raise SymmetryError('The enabled symmetry axes give conflicting vertex matches.')
        result = tuple(members)
        self.cached[vertex] = result
        return result

    def expand(self, vertices: set[int]) -> set[int]:
        return {other for vertex in vertices for other, _ in self.orbit(vertex)}

    def groups(self, vertices: Integers) -> tuple[
            Integers, np.ndarray[tuple[int, int, int], np.dtype[np.float32]]]:
        visited: set[int] = set()
        indices: list[list[int]] = []
        signs: list[list[tuple[float, float, float]]] = []
        for vertex in integer_list(vertices):
            if int(vertex) in visited:
                continue
            orbit = self.orbit(int(vertex))
            indices.append([other for other, _ in orbit])
            signs.append([
                (-1. if mask & 1 else 1., -1. if mask & 2 else 1., -1. if mask & 4 else 1.) for _,
                mask in orbit])
            visited.update(other for other, _ in orbit)
        width = 1 << len(self.maps)
        return (np.array(indices, dtype=np.int32).reshape(-1, width),
                np.array(signs, dtype=np.float32).reshape(-1, width, 3))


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

    def normals(self, positions: Floats) -> tuple[Floats, Floats]:
        points: Floats = positions[self.corners]
        before: Floats = positions[self.previous] - points
        after: Floats = positions[self.next] - points
        cross: Floats = np.cross(after, before)
        face_normals, _ = self.face_geometry(positions)
        cross_length: FloatVector = np.asarray(np.linalg.norm(cross, axis=1), dtype=np.float32)
        dots: FloatVector = np.asarray(np.sum(before * after, axis=1), dtype=np.float32)
        angles: FloatVector = np.arctan2(cross_length, dots)
        normals: Floats = np.zeros((len(self.vertices), 3), dtype=np.float32)
        np.add.at(normals, self.local, face_normals[self.owners] * angles[:, None])
        sizes: FloatVector = np.asarray(np.linalg.norm(normals, axis=1), dtype=np.float32)
        normals /= np.maximum(sizes[:, None], np.finfo(np.float32).tiny)
        moving: Floats = np.zeros((len(self.moving), 3), dtype=np.float32)
        moving[self.present] = normals[self.moving[self.present]]
        return face_normals, moving

    def blocked(self, positions: Floats, reference: Floats, deadline: float | None, *,
                final: bool = False) -> set[int]:
        # Unchanged input defects are preserved; every changed face remains checked.
        changed: Flags = np.asarray(np.any(np.not_equal(
            positions[self.corners], reference[self.corners]), axis=1), dtype=np.bool_)
        affected: Flags = np.logical_or.reduceat(changed, self.starts)
        if final:
            return {int(v) for face in self.final_failures(positions, deadline)
                    if affected.item(face) for v in integer_list(self.polygons[face])}
        normals, areas = self.face_geometry(reference)
        bad: set[int] = set()
        wanted = list(range(len(self.polygons)))
        extra = np.flatnonzero(np.greater(self.sizes, 4)).astype(np.int32)
        engine = analysis_engine.current_engine() if analysis_engine.using_native() else None
        if engine is not None and len(wanted) >= 32:
            normal_rows: list[list[float]] = normals.tolist()
            # Convert only this table's corners; `positions` may cover the whole mesh.
            corner_points: Floats = positions[self.corners]
            rows: list[list[float]] = corner_points.tolist()
            polygons = [
                [tuple(rows[c]) for c in range(start, start+size)] for start,
                size in zip(integer_list(self.starts), integer_list(self.sizes), strict=True)]
            wanted = engine.suspect_faces([tuple(row) for row in normal_rows], areas.tolist(),
                                          polygons)
            wanted = sorted(set(wanted) | set(integer_list(extra)))
        elif engine is None:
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

    def face_geometry(self, positions: Floats) -> tuple[Floats, FloatVector]:
        """BM_face_calc_area is half Newell's length; local origins reduce cancellation."""
        points: Floats = positions[self.corners]
        origins = points[self.starts][self.owners]
        cross: Floats = np.add.reduceat(np.cross(points - origins, positions[self.next] - origins),
                                        self.starts)
        lengths: FloatVector = np.asarray(np.linalg.norm(cross, axis=1), dtype=np.float32)
        normals: Floats = (
            cross / np.maximum(lengths[:, None], np.finfo(np.float32).tiny)).astype(np.float32)
        return normals, lengths * np.float32(.5)


@final
class Faces(PolygonTable):
    faces: Integers

    def __init__(self, mesh: MeshData, vertices: Integers) -> None:
        self.faces = mesh.affected(vertices)
        super().__init__([mesh.corners(i) for i in integer_list(self.faces)], vertices)


def plan(mesh: MeshData, patch: Patch | None, layers: int, move_boundary: bool,
         maps: tuple[tuple[int, Integers], ...], manifold: Flags | None,
         deadline: float | None) -> CoordinatePlan:
    """Plan from owned arrays; only final n-gon verification calls a temporary Mesh adapter."""
    check_deadline(deadline, 'preparing outward relaxation')
    if patch is None:
        with native_call('relaxing the surroundings', refusal=native_refusal):
            regions = mesh.native_regions(deadline)
            assert regions is not None
            indices, positions = regions.relax_outward(
                layers, move_boundary, mesh.source_map_owner(maps) or maps,
                remaining_seconds(deadline))
        return CoordinatePlan(np.frombuffer(indices, dtype=np.int32),
                              np.frombuffer(positions, dtype=np.float32).reshape(-1, 3))
    rim, interior = set(map(int, patch.rim)), set(map(int, patch.interior))
    if move_boundary and (manifold is None or not np.all(manifold[patch.rim])):
        raise CircleRetry('The boundary touches nonmanifold geometry. '
                          + 'Keep Relax Boundary off, or repair those connections first.')
    engine = analysis_engine.current_engine() if analysis_engine.using_native() else None
    native = mesh.native_input() if engine is not None else None
    if native is not None and engine is not None:
        with native_call('relaxing the surroundings',
                         refusal=lambda error: SymmetryError(str(error))):
            context = mesh.native_repair(deadline)
            assert context is not None
            moved = native.relax_outward(context,sorted(rim),interior,layers,move_boundary,
                mesh.source_map_owner(maps) or maps,
                remaining_seconds(deadline))
        return CoordinatePlan(np.array([v for v,_ in moved],dtype=np.int32),
            np.array([p for _,p in moved],dtype=np.float32).reshape(-1,3))
    mesh.index()
    symmetry = Reflections(maps)
    source = mesh.source
    _, movable = relaxation.grow(mesh, rim, interior, layers, move_boundary, deadline)
    relaxation.protect(movable, rim, interior, move_boundary, mesh.hidden_geometry, symmetry.orbit)
    vertices = np.array(sorted(movable), dtype=np.int32)
    if len(vertices) == 0:
        return CoordinatePlan(vertices, source.positions[vertices])
    faces = Faces(mesh, vertices)
    groups, signs = symmetry.groups(vertices)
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
        return faces.blocked(proposal, initial, deadline, final=True)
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
