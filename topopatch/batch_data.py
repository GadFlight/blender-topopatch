"""Owned mesh arrays and lazy incidence for batch planners; no Blender handles."""
from collections.abc import Buffer,Mapping
from dataclasses import dataclass, field, replace
from functools import cached_property
from types import MappingProxyType
from typing import TYPE_CHECKING, Protocol
import numpy as np
from mathutils import Vector
from mathutils.bvhtree import BVHTree
from .adaptive_topology import Point
from .geometry_core import remaining_seconds
from .analysis_engine import (Engine, NativeDiskInput, NativeMesh, NativeRepair, NativeRegionContext,
                              NativePolygonShape,NativeCircleCoordinates,NativeSourceConstraints,
                              current_engine, using_native)

if TYPE_CHECKING:
    from .mesh_snapshot import Snapshot

from .batch_arrays import (Floats as Floats, FloatVector as FloatVector, Integers as Integers,
                           Flags as Flags, frozen as frozen, integer_list as integer_list,immutable)

@dataclass(frozen=True)
class Surface:
    points: tuple[Point,...]
    triangles: tuple[tuple[int,...],...]
    tree: BVHTree

    @cached_property
    def area(self) -> float:
        points = tuple(map(Vector,self.points))
        return sum(.5*(points[b]-points[a]).cross(points[c]-points[a]).length
                   for a,b,c in self.triangles)

    @cached_property
    def samples(self) -> tuple[Vector,...]:
        points = tuple(map(Vector,self.points))
        corners = tuple(points[i] for i in sorted({i for tri in self.triangles for i in tri}))
        centroids = tuple((points[a]+points[b]+points[c])/3 for a,b,c in self.triangles)
        return corners+centroids


def cycle_keys(cycles: list[tuple[int, ...]]) -> list[tuple[int, ...]]:
    engine = current_engine() if using_native() else None
    if engine is not None:
        return [tuple(key) for key in engine.face_cycle_keys(cycles)]
    keys: list[tuple[int, ...]] = []
    for cycle in cycles:
        start = cycle.index(min(cycle))
        forward = cycle[start:] + cycle[:start]
        keys.append(min(forward, forward[:1] + forward[:0:-1]))
    return keys


def matching_faces(data: 'MeshData', corners: tuple[int, ...]) -> list[int]:
    incident = integer_list(data.vertex_faces.at(min(corners)))
    key, *candidate_keys = cycle_keys([corners, *(
        tuple(integer_list(data.corners(face))) for face in incident)])
    return [face for face, candidate in zip(incident, candidate_keys, strict=True)
            if candidate == key]


@dataclass(frozen=True)
class Incidence:
    offsets: Integers
    rows: Integers

    @classmethod
    def build(cls, owners: Integers, rows: Integers, count: int) -> 'Incidence':
        order = np.argsort(owners, kind='stable')
        offsets = np.empty(count + 1, dtype=np.int32)
        offsets[0] = 0
        offsets[1:] = np.cumsum(np.bincount(owners, minlength=count), dtype=np.int32)
        return cls(frozen(offsets), frozen(rows[order]))

    def at(self, row: int) -> Integers:
        start: int = self.offsets.item(row)
        end: int = self.offsets.item(row + 1)
        return self.rows[start:end]

    def gather(self, owners: Integers) -> Integers:
        """Concatenate `at(owner)` for every owner, in order, without a Python loop."""
        starts: Integers = self.offsets[owners]
        counts: Integers = self.offsets[owners + 1] - starts
        ends: Integers = np.cumsum(counts, dtype=np.int32)
        index = np.repeat(starts - ends + counts, counts) + np.arange(
            ends.item(-1) if len(ends) else 0, dtype=np.int32)
        gathered: Integers = self.rows[index]
        return gathered


class Points(Protocol):
    def point(self, row: int, /) -> Vector: ...


def placed(source: Points, row: int, positions: Mapping[int, Vector]) -> Vector:
    """The proposed position of `row` when `positions` holds one, else the source's.

    A proposed row builds no source Vector, unlike `positions.get(row, source.point(row))`."""
    return positions[row] if row in positions else source.point(row)


@dataclass
class MeshData:
    source: 'Snapshot'
    vertex_edges: Incidence = field(init=False)
    vertex_faces: Incidence = field(init=False)
    edge_faces: Incidence = field(init=False)
    corner_faces: Integers = field(init=False)
    opposite_faces: Integers = field(init=False)
    hidden: Flags = field(init=False)
    hidden_geometry: Flags = field(init=False)  # Vertices touching any hidden mesh domain.
    open_rim: Flags = field(init=False)
    _ready: bool = False
    _faces_ready: bool = False
    _edges_ready: bool = False
    _neighbors_ready: bool = False
    _native: NativeMesh | None = field(default=None, init=False, repr=False)
    row_sources: dict[tuple[object,...],NativeDiskInput] = field(default_factory=dict,init=False,repr=False)
    row_surfaces: dict[tuple[tuple[int,...],tuple[int,...]],Surface] = field(
        default_factory=dict,init=False,repr=False)
    # Python fallback: inset ring counts whose every grid core was refused. The refusal
    # does not depend on the requested face count, so later Density targets at the same
    # surface tolerance skip it.
    inset_refusals: dict[object,tuple[str,int]] = field(default_factory=dict,init=False,repr=False)
    inset_trials: dict[object,dict[tuple[int,int,bool | None],tuple[str,int]]] = field(
        default_factory=dict,init=False,repr=False)
    _native_topology: NativeMesh | None = field(default=None, init=False, repr=False)
    _native_engine: Engine | None = field(default=None, init=False, repr=False)
    _native_repair: NativeRepair | None = field(default=None, init=False, repr=False)
    _native_repair_engine: Engine | None = field(default=None, init=False, repr=False)
    _native_regions: NativeRegionContext | None = field(default=None, init=False, repr=False)
    _native_regions_engine: Engine | None = field(default=None, init=False, repr=False)
    _native_regions_template: NativeRegionContext | None = field(default=None, init=False, repr=False)
    _source_maps: tuple[Engine,tuple[tuple[int,Integers],...],NativeSourceConstraints] | None = field(
        default=None,init=False,repr=False)

    @cached_property
    def face_bounds(self) -> tuple[Floats,Floats]:
        """Immutable bounds of this coordinate phase's original polygons."""
        points = self.source.positions[self.source.corner_vertices]
        starts = self.source.face_offsets[:-1]
        return (frozen(np.minimum.reduceat(points,starts,axis=0)),
                frozen(np.maximum.reduceat(points,starts,axis=0)))

    def bind_source_maps(self, maps: tuple[tuple[int,Integers],...],
                         owner: NativeSourceConstraints) -> None:
        engine=current_engine()
        assert engine is not None
        if all(immutable(rows) for _,rows in maps):
            self._source_maps=engine,maps,owner

    def source_map_owner(self, maps: tuple[tuple[int,Integers],...]) -> NativeSourceConstraints | None:
        cached=self._source_maps
        if any(rows.dtype!=np.int32 or rows.shape!=(len(self.source.positions),)
               or not immutable(rows) for _,rows in maps):
            return None
        if cached is not None and cached[0] is current_engine() and len(maps)==len(cached[1]):
            if all(axis==other_axis and rows is other for (axis,rows),(other_axis,other)
                   in zip(maps,cached[1],strict=True)):
                return cached[2]
        return None

    @classmethod
    def from_native(cls, source: 'Snapshot', mesh: NativeMesh, engine: Engine,
                    regions: NativeRegionContext | None = None) -> 'MeshData':
        """Bind immutable arrays exported by this exact native phase to their existing owner."""
        result = cls(source)
        result._native, result._native_engine = mesh, engine
        if regions is not None:
            result._native_regions,result._native_regions_engine = regions,engine
        return result

    def native_repair(self, deadline: float | None = None) -> NativeRepair | None:
        """Share immutable eligibility/repair indices across consumers of this exact phase."""
        engine = current_engine() if using_native() else None
        if engine is None:
            return None
        if self._native_repair is not None and self._native_repair_engine is engine:
            return self._native_repair
        if self._native_repair_engine is not engine:
            context = self.native_regions(deadline)
            assert context is not None
            self._native_repair = context.repair_context(
                remaining_seconds(deadline))
            self._native_repair_engine = engine
        return self._native_repair

    def native_regions(self, deadline: float | None = None) -> NativeRegionContext | None:
        """Retain immutable selection/visibility and source incidence for region consumers."""
        engine = current_engine() if using_native() else None
        if engine is None:
            return None
        if self._native_regions is None or self._native_regions_engine is not engine:
            mesh = self.native_input()
            assert mesh is not None
            if self._native_regions_template is not None and self._native_engine is engine:
                self._native_regions = self._native_regions_template.repositioned(mesh)
                self._native_regions_template = None
            else:
                flags = self.source.flags
                self._native_regions = mesh.region_context([flags[name].view(np.uint8) for name in
                    ('.hide_vert','.hide_edge','.hide_poly','.select_vert','.select_edge','.select_poly')],
                    remaining_seconds(deadline))
            self._native_regions_engine = engine
        return self._native_regions

    def point(self, row: int) -> Vector:
        """Materialize one source row; callers own any mutable Vector cache."""
        positions = self.source.positions
        return Vector((positions.item(row, 0), positions.item(row, 1), positions.item(row, 2)))

    def native_input(self) -> NativeMesh | None:
        """Upload this immutable phase once; backend switches never bypass Python fallback."""
        engine = current_engine() if using_native() else None
        if engine is None:
            return None
        if self._native is None or self._native_engine is not engine:
            source = self.source
            self._native = (self._native_topology.with_positions(source.positions)
                if self._native_topology is not None and self._native_engine is engine else
                engine.MeshInput(source.positions, source.edges, source.face_offsets,
                                 source.corner_vertices, source.corner_edges))
            self._native_topology = None
            self._native_engine = engine
        return self._native

    def face_rows(self) -> Integers:
        """Corner ownership alone does not require building all three incidence indices."""
        if not self._faces_ready:
            self.corner_faces = frozen(np.repeat(
                np.arange( len(self.source.face_offsets) - 1, dtype=np.int32),
                np.diff(self.source.face_offsets)))
            self._faces_ready = True
        return self.corner_faces

    def index(self) -> None:
        """Build shared graph indices once, independent of Blender's element wrappers."""
        if self._ready:
            return
        mesh = self.source
        self.index_edges()
        native = self.native_input()
        if native is None:
            self.vertex_edges = Incidence.build(
                mesh.edges.reshape(-1), np.repeat(np.arange(len(mesh.edges), dtype=np.int32), 2),
                len(mesh.positions))
            self.vertex_faces = Incidence.build(mesh.corner_vertices, self.corner_faces,
                                                len(mesh.positions))
        else:
            offsets, rows, face_offsets, faces = native.incident_vertex_buffers()
            self.vertex_edges = Incidence(np.frombuffer(offsets, dtype=np.int32),
                                          np.frombuffer(rows, dtype=np.int32))
            self.vertex_faces = Incidence(np.frombuffer(face_offsets, dtype=np.int32),
                                          np.frombuffer(faces, dtype=np.int32))
        hidden = mesh.flags['.hide_vert'].copy()
        np.logical_or.at(hidden, mesh.corner_vertices, mesh.flags['.hide_poly'][self.corner_faces])
        self.hidden = frozen(hidden)
        hidden_geometry = hidden.copy()
        hidden_geometry[mesh.edges[mesh.flags['.hide_edge']].reshape(-1)] = True
        self.hidden_geometry = frozen(hidden_geometry)
        rim = np.zeros(len(mesh.positions), dtype=np.bool_)
        rim[mesh.edges[np.diff(self.edge_faces.offsets) < 2].reshape(-1)] = True
        self.open_rim = frozen(rim)
        self._ready = True

    def index_edges(self) -> None:
        """Face traversal needs edge incidence, not every vertex neighborhood."""
        if not self._edges_ready:
            _ = self.face_rows()
            native = self.native_input()
            if native is None:
                self.edge_faces = Incidence.build(self.source.corner_edges, self.corner_faces,
                                                  len(self.source.edges))
            else:
                offsets, rows = native.incident_face_buffers()
                self.edge_faces = Incidence(np.frombuffer(offsets, dtype=np.int32),
                                            np.frombuffer(rows, dtype=np.int32))
            self._edges_ready = True

    def index_neighbors(self) -> None:
        """Build opposite-corner rows only for consumers that actually flood faces."""
        if not self._neighbors_ready:
            self.index_edges()
            edges = self.source.corner_edges
            offsets = self.edge_faces.offsets
            counts = offsets[edges + 1] - offsets[edges]
            first = self.edge_faces.rows[offsets[edges]]
            last = self.edge_faces.rows[offsets[edges + 1] - 1]
            opposite = np.where(np.equal(counts, 2), first + last - self.corner_faces,
                                np.where(np.greater(counts, 2), -2, -1))
            # -1 means no neighboring face, -2 needs all faces at a nonmanifold edge.
            self.opposite_faces = frozen(np.asarray(opposite, dtype=np.int32))
            self._neighbors_ready = True

    def adjacent_faces(self, face: int, blocked: Flags | None = None) -> list[int]:
        """Read the small ragged row without allocating several per-face NumPy masks."""
        start: int = self.source.face_offsets.item(face)
        end: int = self.source.face_offsets.item(face + 1)
        corners = [i for i in range(start, end) if blocked is None
                   or not blocked.item(self.source.corner_edges.item(i))]
        neighbors: list[int] = [self.opposite_faces.item(i) for i in corners]
        if -2 not in neighbors:
            return [other for other in neighbors if other >= 0]
        return [other for i in corners
                for other in integer_list(self.edge_faces.at(self.source.corner_edges.item(i)))]

    def corners(self, face: int) -> Integers:
        offsets = self.source.face_offsets
        return self.source.corner_vertices[offsets.item(face):offsets.item(face + 1)]

    def face_edges(self, face: int) -> Integers:
        offsets = self.source.face_offsets
        return self.source.corner_edges[offsets.item(face):offsets.item(face + 1)]

    def neighbors(self, vertex: int) -> Integers:
        edges = self.source.edges[self.vertex_edges.at(vertex)]
        first: Integers = edges[:, 0]
        second: Integers = edges[:, 1]
        return np.asarray(np.where(np.equal(first, vertex), second, first), dtype=np.int32)

    def affected(self, vertices: Integers) -> Integers:
        return np.unique(self.vertex_faces.gather(np.asarray(vertices, dtype=np.int32)))

    def positioned(self, positions: Floats) -> 'MeshData':
        """Derive coordinates while sharing ready immutable incidence and native topology."""
        if positions.shape != self.source.positions.shape:
            raise ValueError('A coordinate phase must preserve the vertex array shape')
        result = MeshData(replace(self.source, positions=frozen(positions)))
        if self._faces_ready:
            result.corner_faces, result._faces_ready = self.corner_faces, True
        if self._edges_ready:
            result.edge_faces, result._edges_ready = self.edge_faces, True
        if self._neighbors_ready:
            result.opposite_faces, result._neighbors_ready = self.opposite_faces, True
        if self._ready:
            result.vertex_edges, result.vertex_faces = self.vertex_edges, self.vertex_faces
            result.hidden, result.hidden_geometry = self.hidden, self.hidden_geometry
            result.open_rim, result._ready = self.open_rim, True
        engine = current_engine() if using_native() else None
        if engine is not None and self._native_engine is engine:
            # Upload coordinates only if this phase actually enters Rust computation.
            result._native_topology = (
                self._native if self._native is not None else self._native_topology)
            result._native_engine = engine
            # Eligibility and neighborhood indices depend on topology/visibility, not positions.
            result._native_repair = self._native_repair
            result._native_repair_engine = self._native_repair_engine
            result._native_regions_template = (self._native_regions if self._native_regions is not None
                                               else self._native_regions_template)
        return result

    def updated(self, coordinates: dict[int,tuple[float,float,float]]) -> 'MeshData':
        """Apply sparse coordinates once in the retained owner; share its publication view."""
        if not coordinates:
            return self
        engine = current_engine() if using_native() else None
        native = self.native_input()
        if engine is not None and native is not None:
            mesh,buffer = native.with_updates(list(coordinates.items()))
            positions = np.frombuffer(buffer,dtype=np.float32).reshape(-1,3)
            context = (self._native_regions.repositioned(mesh) if self._native_regions is not None
                       and self._native_regions_engine is engine else None)
            return MeshData.from_native(replace(self.source,positions=positions),mesh,engine,context)
        points = self.source.positions.copy()
        for row,point in coordinates.items():
            points[row] = point
        return self.positioned(points)

    def prepared(self, positions: 'CoordinatePlan', faces: Integers, *, vertex_mode: bool,
                 edge_mode: bool) -> 'MeshData':
        """Derive a coordinate-only stage and flushed face selection, sharing source topology."""
        source = self.source
        context = self.native_regions()
        engine = current_engine() if using_native() else None
        if context is not None and engine is not None:
            prepared,mesh,points,flag_views = context.prepared(
                [(v,(positions.positions.item(i,0),positions.positions.item(i,1),
                     positions.positions.item(i,2))) for i,v in enumerate(integer_list(positions.indices))],
                faces,vertex_mode,edge_mode)
            return self.bind_prepared(prepared,mesh,points,flag_views,engine)
        coordinates = source.positions.copy()
        coordinates[positions.indices] = positions.positions
        chosen = np.zeros(len(source.face_offsets) - 1, dtype=np.bool_)
        chosen[faces] = ~source.flags['.hide_poly'][faces]
        corners = chosen[self.face_rows()]
        vertices = np.zeros(len(source.positions), dtype=np.bool_)
        vertices[source.corner_vertices[corners]] = True
        vertices = np.logical_and(vertices, ~source.flags['.hide_vert'])
        edges = np.zeros(len(source.edges), dtype=np.bool_)
        edges[source.corner_edges[corners]] = True
        edges = np.logical_and(edges, ~source.flags['.hide_edge'])
        if vertex_mode:
            both: Flags = np.asarray(np.all(vertices[source.edges], axis=1), dtype=np.bool_)
            edges = np.logical_and(both, ~source.flags['.hide_edge'])
        if vertex_mode or edge_mode:
            counts = np.bincount(self.corner_faces, weights=edges[source.corner_edges],
                                 minlength=len(chosen))
            chosen = np.logical_and(np.equal(counts, np.diff(source.face_offsets)),
                                    ~source.flags['.hide_poly'])
        flags = dict(source.flags)
        flags.update({'.select_vert': frozen(vertices), '.select_edge': frozen(edges),
                      '.select_poly': frozen(chosen)})
        result = self.positioned(coordinates)
        result.source = replace(result.source, flags=MappingProxyType(flags))
        result._native_regions_template = None
        return result

    def bind_prepared(self, context:NativeRegionContext, mesh:NativeMesh,
                      points:'Buffer', flags_view:list['Buffer'], engine:Engine) -> 'MeshData':
        names=('.hide_vert','.hide_edge','.hide_poly','.select_vert','.select_edge','.select_poly')
        flags=dict(self.source.flags)
        flags.update({name:np.frombuffer(buffer,dtype=np.bool_) for name,buffer in
                      zip(names,flags_view,strict=True)})
        result=MeshData.from_native(replace(self.source,
            positions=np.frombuffer(points,dtype=np.float32).reshape(-1,3),
            flags=MappingProxyType(flags)),mesh,engine,context)
        cached=self._source_maps
        if cached is not None and cached[0] is engine:
            result.bind_source_maps(cached[1],context.source_constraints(cached[2],None))
        return result


@dataclass
class CoordinatePlan:
    indices: Integers
    positions: Floats

    @classmethod
    def from_positions(cls, positions: dict[int, Vector]) -> 'CoordinatePlan':
        return cls(np.array(list(positions), dtype=np.int32),
                   np.array([(p.x, p.y, p.z) for p in positions.values()],
                            dtype=np.float32).reshape(-1, 3))

    def vectors(self) -> dict[int, Vector]:
        return {row: Vector(
            (self.positions.item(i, 0), self.positions.item(i, 1), self.positions.item(i, 2)))
                for i, row in enumerate(integer_list(self.indices))}

    def moved_count(self, original: Floats) -> int:
        changed = np.not_equal(self.positions, original[self.indices])
        moved: Flags = np.asarray(np.any(changed, axis=1), dtype=np.bool_)
        return int(np.count_nonzero(moved))

    def __post_init__(self) -> None:
        if (self.indices.ndim != 1 or self.positions.shape != (len(self.indices), 3)
                or len(np.unique(self.indices)) != len(self.indices)
                or np.any(self.indices < 0) or not np.all(np.isfinite(self.positions))):
            raise ValueError('Invalid coordinate plan')
        self.indices = frozen(self.indices)
        self.positions = frozen(self.positions)


@dataclass(frozen=True)
class Preparation:
    """Coordinates and face selection passed between operations as arrays or a retained owner.

    `original` holds the source selection flags the publication copy starts from, so the
    prepared selection can be written as a difference instead of element by element.
    """
    coordinates: CoordinatePlan | None
    faces: Integers
    original: Mapping[str, Flags] | None = None
    native: NativePolygonShape | NativeCircleCoordinates | None = None

    def plan(self) -> CoordinatePlan:
        if self.coordinates is not None:
            return self.coordinates
        assert self.native is not None
        return CoordinatePlan.from_positions({v:Vector(p) for v,p in self.native.positions()})

    def apply(self, data:MeshData, *, vertex_mode:bool, edge_mode:bool) -> MeshData:
        engine=current_engine() if using_native() else None
        if self.coordinates is None and self.native is not None and engine is not None:
            source=data.native_regions()
            assert source is not None
            context,mesh,points,flags=self.native.prepared(source,self.faces,vertex_mode,edge_mode)
            return data.bind_prepared(context,mesh,points,flags,engine)
        return data.prepared(self.plan(),self.faces,vertex_mode=vertex_mode,edge_mode=edge_mode)

    @classmethod
    def retained(cls, owner: NativePolygonShape | NativeCircleCoordinates,
                 original: Mapping[str, Flags]) -> 'Preparation':
        return cls(None, np.frombuffer(owner.faces_view(), dtype=np.int32), original, owner)

    @classmethod
    def capture(cls, positions: dict[int, Vector], faces: set[int], *,
                original: Mapping[str, Flags] | None = None) -> 'Preparation':
        return cls(CoordinatePlan(
            np.array(list(positions), dtype=np.int32),
            np.array([tuple(p) for p in positions.values()], dtype=np.float32).reshape(-1, 3)),
            frozen(np.array(sorted(faces), dtype=np.int32)), original)
