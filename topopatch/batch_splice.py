"""Compose completed region edits into owned topology before whole-operation finishing."""
from dataclasses import dataclass, replace
from types import MappingProxyType
import numpy as np
from .adaptive_topology import Patch
from .batch_arrays import Integers, Floats, Flags, frozen, integer_list
from .batch_data import MeshData
from .analysis_engine import Engine, NativeComposition, NativeEdit, current_engine, using_native


@dataclass(frozen=True)
class Edit:
    ring: tuple[int, ...]
    faces: tuple[int, ...]
    edges: tuple[int, ...]
    vertices: tuple[int, ...]
    layout: Patch
    selected: bool = True


@dataclass(frozen=True)
class Phase:
    data: MeshData
    originals: Integers
    vertex_rows: Integers
    face_rows: Integers
    created_vertices: tuple[tuple[int, ...], ...]
    created_faces: tuple[tuple[int, ...], ...]


def bind_native(data: MeshData, result: NativeComposition, engine: Engine) -> Phase:
    """Bind shared native phase buffers for subsequent computation and final publication."""
    mesh,buffers,flags,maps,vertices,faces,context = result
    source = data.source
    names = [prefix+domain for domain in ('vert','edge','poly') for prefix in ('.hide_','.select_')]
    rebuilt = replace(source,
        positions=np.frombuffer(buffers[0],dtype=np.float32).reshape(-1,3),
        edges=np.frombuffer(buffers[1],dtype=np.int32).reshape(-1,2),
        face_offsets=np.frombuffer(buffers[2],dtype=np.int32),
        corner_vertices=np.frombuffer(buffers[3],dtype=np.int32),
        corner_edges=np.frombuffer(buffers[4],dtype=np.int32),
        flags=MappingProxyType({name:np.frombuffer(values,dtype=np.bool_) for name,
                                values in zip(names,flags,strict=True)}),
        uv=(),uv_names=())
    originals,vertex_rows,face_rows = (
        np.frombuffer(values,dtype=np.int32) for values in maps)
    return Phase(MeshData.from_native(rebuilt,mesh,engine,context), originals, vertex_rows,
                 face_rows, tuple(tuple(row) for row in vertices),
                 tuple(tuple(row) for row in faces))


def remap(keep: np.ndarray[tuple[int, ...], np.dtype[np.bool_]]) -> Integers:
    rows = np.full(len(keep), -1, dtype=np.int32)
    rows[keep] = np.arange(np.count_nonzero(keep), dtype=np.int32)
    return rows


def compose(data: MeshData, edits: tuple[Edit, ...],
            coordinates: dict[int, tuple[float, float, float]] | None = None) -> Phase:
    """Compact preserved domains in bulk and append only replacement geometry.

    Rows in each edit name the same input phase, not the preceding edit's compacted
    arrays. Returned source and creation maps bind final publication without depending
    on BMesh's free-slot reuse. No attributes are interpolated during composition.
    """
    source = data.source
    engine = current_engine() if using_native() else None
    if engine is not None:
        native = data.native_input()
        if native is not None:
            specifications: list[NativeEdit] = [
                (edit.ring, edit.faces, edit.edges, edit.vertices,
                 edit.layout.owner if edit.layout.owner is not None else
                 (edit.layout.boundary,edit.layout.points,edit.layout.faces), edit.selected)
                for edit in edits]
            context = data.native_regions()
            assert context is not None
            result = context.compose_owned(
                specifications,list((coordinates or {}).items()))
            return bind_native(data,result,engine)
    keep_vertices = np.ones(len(source.positions), dtype=np.bool_)
    keep_edges = np.ones(len(source.edges), dtype=np.bool_)
    keep_faces = np.ones(len(source.face_offsets)-1, dtype=np.bool_)
    for edit in edits:
        if not np.all(keep_faces[list(edit.faces)]):
            raise ValueError('Replacement regions overlap')
        keep_vertices[list(edit.vertices)] = False
        keep_edges[list(edit.edges)] = False
        keep_faces[list(edit.faces)] = False
    vertex_rows, face_rows = remap(keep_vertices), remap(keep_faces)
    edge_rows = remap(keep_edges)
    counts = np.diff(source.face_offsets)
    keep_corners = np.repeat(keep_faces, counts)
    endpoints: np.ndarray[tuple[int, int], np.dtype[np.int32]] = vertex_rows[
        source.edges[keep_edges]]
    kept_corners = vertex_rows[source.corner_vertices[keep_corners]]
    kept_corner_edges = edge_rows[source.corner_edges[keep_corners]]
    if np.any(kept_corners < 0) or np.any(kept_corner_edges < 0) or np.any(endpoints < 0):
        raise ValueError('Replacement removes an exterior attachment')
    positions: Floats = source.positions[keep_vertices].copy()
    if coordinates:
        roots = np.array(list(coordinates), dtype=np.int32)
        retained = vertex_rows[roots] >= 0
        positions[vertex_rows[roots[retained]]] = np.array(list(coordinates.values()),
                                                           dtype=np.float32)[retained]
    boundary_rows = vertex_rows[np.array([v for edit in edits for v in edit.ring], dtype=np.int32)]
    boundary_ends: np.ndarray[tuple[int, int], np.dtype[np.bool_]] = np.isin(endpoints,
                                                                             boundary_rows)
    matches: Flags = np.asarray(np.all(boundary_ends, axis=1), dtype=np.bool_)
    relevant = integer_list(np.flatnonzero(matches).astype(np.int32))
    lookup = {
        frozenset((int(endpoints.item(i, 0)), int(endpoints.item(i, 1)))): int(i) for i in relevant}
    points: list[list[float]] = []
    pairs: list[list[int]] = []
    corners: list[int] = []
    corner_edges: list[int] = []
    sizes: list[int] = []
    vertex_count, edge_count = len(positions), len(endpoints)
    face_count = np.count_nonzero(keep_faces)
    new_vertices: list[tuple[int, ...]] = []
    new_faces: list[tuple[int, ...]] = []
    selected: list[bool] = []
    for edit in edits:
        boundary = tuple(integer_list(vertex_rows[np.array(edit.ring, dtype=np.int32)]))
        if min(boundary) < 0 or len(boundary) != edit.layout.boundary:
            raise ValueError('Replacement has an invalid surviving boundary')
        created = tuple(range(vertex_count+len(points),
                              vertex_count+len(points)+len(edit.layout.points)-len(boundary)))
        new_vertices.append(created)
        rows = boundary+created
        for vertex, point in zip(boundary, edit.layout.points[:len(boundary)], strict=True):
            positions[vertex] = point
        points.extend(list(point) for point in edit.layout.points[len(boundary):])
        start = face_count+len(sizes)
        new_faces.append(tuple(range(start, start+len(edit.layout.faces))))
        for polygon in edit.layout.faces:
            face = tuple(rows[v] for v in polygon)
            for a, b in zip(face[-1:]+face[:-1], face):
                key = frozenset((a, b))
                if key not in lookup:
                    lookup[key] = edge_count+len(pairs)
                    pairs.append([a, b])
            corners.extend(face)
            corner_edges.extend(lookup[frozenset((a, b))] for a, b in zip(face, face[1:]+face[:1]))
            sizes.append(len(face))
            selected.append(edit.selected)
    all_sizes = np.concatenate((counts[keep_faces], np.array(sizes, dtype=np.int32)))
    offsets = np.zeros(len(all_sizes)+1, dtype=np.int32)
    offsets[1:] = np.cumsum(all_sizes, dtype=np.int32)
    all_corners = np.concatenate((kept_corners, np.array(corners, dtype=np.int32)))
    all_corner_edges = np.concatenate((kept_corner_edges, np.array(corner_edges, dtype=np.int32)))
    flags = {prefix+domain: np.concatenate(
        (source.flags[prefix+domain][keep], np.zeros(added, dtype=np.bool_)))
             for domain, keep, added in (('vert', keep_vertices, len(points)),
                                         ('edge', keep_edges, len(pairs)),
                                         ('poly', keep_faces, len(sizes)))
             for prefix in ('.hide_', '.select_')}
    flags['.select_poly'][face_count:] = selected
    selected_corners = np.repeat(flags['.select_poly'], all_sizes)
    flags['.select_vert'][all_corners[selected_corners]] = True
    flags['.select_edge'][all_corner_edges[selected_corners]] = True
    rebuilt = replace(source, positions=frozen(
        np.concatenate( ( positions, np.array(points, dtype=np.float32).reshape(-1, 3)))),
        edges=frozen(np.concatenate((endpoints, np.array(pairs, dtype=np.int32).reshape(-1, 2)))),
        face_offsets=frozen(offsets), corner_vertices=frozen(all_corners),
        corner_edges=frozen(all_corner_edges),
        flags=MappingProxyType({name: frozen(values) for name, values in flags.items()}),
        uv=(), uv_names=())
    originals = np.concatenate(
        (np.flatnonzero(keep_vertices).astype(np.int32), np.full(len(points), -1, dtype=np.int32)))
    return Phase(MeshData(rebuilt), frozen(originals), frozen(vertex_rows), frozen(face_rows),
                 tuple(new_vertices), tuple(new_faces))
