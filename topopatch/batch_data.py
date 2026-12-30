# SPDX-License-Identifier: CC0-1.0
"""Owned mesh arrays and lazy incidence for batch planners; no Blender handles."""
from collections import Counter
from collections.abc import Collection,Generator,Iterable,Mapping,Sequence
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field, replace
from enum import StrEnum
from functools import cached_property
from math import sqrt
from types import MappingProxyType
from typing import NamedTuple, TYPE_CHECKING, Protocol
import numpy as np
from mathutils import Vector
from mathutils.bvhtree import BVHTree
from .adaptive_topology import Geometry, Point
from .geometry_core import finest, remaining_seconds
from .layout_checks import Known, LayoutChecks, Refusal
from .analysis_engine import (Engine, NativeMesh, NativeRegionContext,
                              NativeSourceConstraints,
                              current_engine, using_native)

if TYPE_CHECKING:
    from .mesh_snapshot import Snapshot

from .batch_arrays import (Maps, Floats as Floats, FloatVector as FloatVector,
                           Integers as Integers, Flags as Flags, frozen as frozen,
                           integer_list as integer_list, immutable)

@dataclass(frozen=True)
class Surface:
    points: tuple[Point,...]
    triangles: tuple[tuple[int,...],...]
    tree: BVHTree
    checks: LayoutChecks = field(default_factory=LayoutChecks,init=False,compare=False,repr=False)

    @cached_property
    def area(self) -> float:
        points = tuple(map(Vector,self.points))
        return sum(.5*(points[b]-points[a]).cross(points[c]-points[a]).length
                   for a,b,c in self.triangles)

    @cached_property
    def unit(self) -> float:
        """The mean length of the border's edges, the unit surface gaps are scored in. The
        border is fixed for every fill, so the unit does not depend on the source's faces."""
        uses = Counter((min(a,b),max(a,b)) for tri in self.triangles for a,b in zip(tri,tri[1:]+tri[:1]))
        lengths = [(Vector(self.points[a])-Vector(self.points[b])).length for (a,b),n in uses.items() if n==1]
        return sum(lengths)/len(lengths) if sum(lengths)>0. else sqrt(self.area)

    def border_count(self) -> float:
        """How many square faces as wide as the border's mean edge cover the surface."""
        return self.area/self.unit**2

    def fill_widths(self, gap: float, count: int) -> float:
        """A gap of `gap` border edge lengths, in mean face widths of a fill of `count` faces."""
        return gap*self.unit*sqrt(count/self.area)

    @cached_property
    def planar_normal(self) -> Point | None:
        if not self.triangles:
            return None
        points = tuple(map(Vector,self.points))
        normals = [(points[b]-points[a]).cross(points[c]-points[a])
                   for a,b,c in self.triangles]
        normal = sum(normals,Vector()).normalized()
        origin=points[self.triangles[0][0]]
        offsets=[points[v]-origin for v in {v for face in self.triangles for v in face}]
        height=max(abs(p.dot(normal)) for p in offsets)
        span=sqrt(max(p.length_squared for p in offsets))
        if height<=1e-6*span and all(n.dot(normal)>0. for n in normals):
            return normal.x,normal.y,normal.z
        return None

    @cached_property
    def samples(self) -> tuple[Vector,...]:
        """Where the gap from the source to a fill is measured: the corners of pieces no longer
        than the row mesh's, so a surface left in few large faces is measured as closely as the
        same surface cut up (native `RowSource::samples`). Half a border edge apart, they reach
        the middle of any cell as wide as a border edge."""
        points = tuple(map(Vector,self.points))
        # Rounding must not decide which halves of border-length edges split again: none do.
        limit = 1.01*finest(self.unit,self.area)
        found: dict[Point,Vector] = {}
        left = [(points[a],points[b],points[c]) for a,b,c in self.triangles]
        while left:
            a,b,c = left.pop()
            p,q,r = max(((a,b,c),(b,c,a),(c,a,b)),key=lambda edge: (edge[1]-edge[0]).length)
            if (q-p).length>limit>0.:
                middle = (p+q)/2
                left.extend(((p,middle,r),(middle,q,r)))
                continue
            for point in (a,b,c):
                _ = found.setdefault((point.x,point.y,point.z),point)
        return tuple(found.values())


@dataclass(frozen=True, slots=True)
class SurfaceKey:
    """The sorted source faces and the vertex order a shared `Surface` was tessellated with."""
    faces: tuple[int, ...]
    vertices: tuple[int, ...]


@dataclass(frozen=True, slots=True)
class InsetKey:
    """The inputs a Python inset grid search's refusals hold for: one rim, its faces and
    symmetry, the ring count, the surface tolerance and whether closer rows are preferred."""
    rim: tuple[int, ...]
    members: frozenset[int]
    masks: tuple[int, ...]
    axes: tuple[int, ...]
    loops: int
    tolerance: float
    closer_rows: bool
    center_pole: bool


@dataclass(frozen=True, slots=True)
class InsetProposal:
    """One grid core an inset search tried: its corner, width and diagonal direction."""
    corner: int
    width: int
    direction: bool | None


@dataclass(frozen=True, slots=True)
class FaceBounds:
    """Each original polygon's lower and upper coordinate corners."""
    lower: Floats
    upper: Floats


@dataclass(frozen=True, slots=True)
class SourceMapsBinding:
    """Mirror maps bound to the Rust helper's source constraints, for the engine that built them."""
    engine: Engine
    maps: Maps
    owner: NativeSourceConstraints


# Blender's visibility and selection attributes, as the Rust helper names its flag columns.
FLAG_NAMES = ('.hide_vert','.hide_edge','.hide_poly','.select_vert','.select_edge','.select_poly')


class Domain(StrEnum):
    """A mesh domain, named as Blender's selection modes name it."""
    VERT = 'VERT'
    EDGE = 'EDGE'
    FACE = 'FACE'

    @property
    def suffix(self) -> str:
        """The suffix of the domain's visibility and selection attributes."""
        return {Domain.VERT:'vert',Domain.EDGE:'edge',Domain.FACE:'poly'}[self]



@dataclass(frozen=True)
class SelectMode:
    """Which domains the user selects in. The Rust helper reads it by attribute."""
    vertices: bool
    edges: bool
    faces: bool

    @staticmethod
    def of(modes: Collection[str]) -> 'SelectMode':
        """A BMesh `select_mode` set."""
        return SelectMode('VERT' in modes,'EDGE' in modes,'FACE' in modes)

    @staticmethod
    def from_tool(select_mode: Iterable[bool]) -> 'SelectMode':
        """The tool settings' `mesh_select_mode`, which Blender orders vertex, edge, face."""
        vertices,edges,faces = select_mode
        return SelectMode(bool(vertices),bool(edges),bool(faces))

    def enabled(self, domain: Domain) -> bool:
        return {Domain.VERT:self.vertices,Domain.EDGE:self.edges,Domain.FACE:self.faces}[domain]

    @property
    def highest(self) -> Domain:
        return Domain.FACE if self.faces else Domain.EDGE if self.edges else Domain.VERT


FACE_SELECT = SelectMode(False,False,True)


def cycle_keys(cycles: list[tuple[int, ...]]) -> list[tuple[int, ...]]:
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


@dataclass(frozen=True)
class FineSurface:
    """A patch's surface in triangles finer than its faces, for a surface that has moved and that
    its few old vertices no longer describe (native `FineSurface`). Other faces are unchanged."""
    offsets: Integers
    corners: Integers
    # The coordinates of the vertices numbered after the mesh's own.
    added: Floats
    # Where each mesh face's rows start in `offsets`, then the row count.
    rows: Integers

    @classmethod
    def build(cls, source: 'Snapshot', triangles: Mapping[int,Sequence[tuple[int,int,int]]],
              added: Sequence[Point]) -> 'FineSurface':
        """`triangles` replace the faces they are listed under. Their corners number the mesh's
        vertices, then `added`."""
        offsets,corners,rows = [0],list[int](),[0]
        for face in range(len(source.face_offsets)-1):
            start,end = source.face_offsets.item(face),source.face_offsets.item(face+1)
            for polygon in triangles.get(face) or (integer_list(source.corner_vertices[start:end]),):
                corners.extend(polygon)
                offsets.append(len(corners))
            rows.append(len(offsets)-1)
        return cls(np.array(offsets,dtype=np.int32),np.array(corners,dtype=np.int32),
                   np.array(added,dtype=np.float32).reshape(-1,3),np.array(rows,dtype=np.int32))


@dataclass(frozen=True)
class SurfaceMesh:
    """The surface some faces describe: a mesh and the face rows that cover it. Mesh vertices
    keep their numbers."""
    data: 'MeshData'
    faces: list[int]

    def polygons(self) -> list[tuple[int,...]]:
        return [tuple(integer_list(self.data.corners(f))) for f in self.faces]


class FlowEdge(NamedTuple):
    """A border edge of a patch in mesh rows, named from the patch: a flow leaves or enters it by
    the edge from its border `vertex` to the outside `neighbor` (native `virtual_graph::FlowEdge`)."""
    vertex: int
    neighbor: int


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
    row_surfaces: dict[SurfaceKey,Surface] = field(default_factory=dict,init=False,repr=False)
    # Python fallback: inset ring counts whose every grid core was refused. The refusal
    # does not depend on the requested face count, so later Density targets at the same
    # surface tolerance skip it.
    inset_refusals: dict[InsetKey,Refusal] = field(default_factory=dict,init=False,repr=False)
    inset_trials: dict[InsetKey,dict[InsetProposal,Refusal]] = field(
        default_factory=dict,init=False,repr=False)
    # Patches of this mesh resampled for material borders, by their geometry. Different counts
    # and plans often resample one alike, and then share what is known about the result.
    resampled: 'Known[Geometry,MeshData]' = field(default_factory=lambda: Known(),init=False,repr=False)
    _native_engine: Engine | None = field(default=None, init=False, repr=False)
    _native_regions: NativeRegionContext | None = field(default=None, init=False, repr=False)
    _native_regions_engine: Engine | None = field(default=None, init=False, repr=False)
    _source_maps: SourceMapsBinding | None = field(default=None,init=False,repr=False)
    fine: FineSurface | None = field(default=None,init=False,repr=False)
    # How many of the last faces stand in for holes of the patch (`hole_cover`).
    covers: int = field(default=0,init=False,repr=False)
    # The coordinates from before Flat, Dome, Circle or Polygon moved the patch. Only
    # crossings the mesh had there were the user's.
    unmoved: Floats | None = field(default=None,init=False,repr=False)
    # The mesh this one was cut out of, where flows that leave it go on.
    surroundings: 'Surroundings | None' = field(default=None,init=False,repr=False)
    # Where flows leaving a patch come back, by the patch's border and the faces replaced with it.
    flow_returns: dict[tuple[frozenset[int],frozenset[int]],dict[FlowEdge,FlowEdge | None]] = field(
        default_factory=dict,init=False,repr=False)

    @cached_property
    def face_bounds(self) -> FaceBounds:
        """Immutable bounds of this coordinate phase's original polygons."""
        points = self.source.positions[self.source.corner_vertices]
        starts = self.source.face_offsets[:-1]
        return FaceBounds(frozen(np.minimum.reduceat(points,starts,axis=0)),
                          frozen(np.maximum.reduceat(points,starts,axis=0)))

    def bind_source_maps(self, maps: Maps,
                         owner: NativeSourceConstraints) -> None:
        engine=current_engine()
        assert engine is not None
        if all(immutable(entry.map.rows) for entry in maps):
            self._source_maps=SourceMapsBinding(engine,maps,owner)

    def source_map_owner(self, maps: Maps) -> NativeSourceConstraints | None:
        cached=self._source_maps
        if any(entry.map.rows.shape!=(len(self.source.positions),)
               or not immutable(entry.map.rows) for entry in maps):
            return None
        if cached is not None and cached.engine is current_engine() and len(maps)==len(cached.maps):
            if all(entry.axis==other.axis and entry.map is other.map for entry,other
                   in zip(maps,cached.maps,strict=True)):
                return cached.owner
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

    def native_regions(self, deadline: float | None = None) -> NativeRegionContext | None:
        """Retain immutable selection/visibility and source incidence for region consumers."""
        engine = current_engine() if using_native() else None
        if engine is None:
            return None
        if self._native_regions is None or self._native_regions_engine is not engine:
            mesh = self.native_input()
            assert mesh is not None
            flags = self.source.flags
            self._native_regions = mesh.region_context(
                {name:flags[name].view(np.uint8) for name in FLAG_NAMES},self.covers,remaining_seconds(deadline))
            self._native_regions_engine = engine
        return self._native_regions

    @cached_property
    def _fine_data(self) -> 'MeshData':
        fine,source = self.fine,self.source
        assert fine is not None
        flags = {'.hide_vert':np.append(source.flags['.hide_vert'],np.zeros(len(fine.added),dtype=np.bool_)),
                 '.hide_poly':np.repeat(source.flags['.hide_poly'],np.diff(fine.rows))}
        return MeshData(replace(source,positions=np.concatenate((source.positions,fine.added)),
            face_offsets=fine.offsets,corner_vertices=fine.corners,flags=flags))

    def surface(self, faces: Iterable[int]) -> SurfaceMesh:
        """The surface `faces` describe. A fill reads its patch's shape here, not from the faces."""
        if self.fine is None:
            return SurfaceMesh(self,sorted(faces))
        rows = self.fine.rows
        return SurfaceMesh(self._fine_data,[row for f in sorted(faces)
                                            for row in range(rows.item(f),rows.item(f+1))])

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
            self._native = engine.MeshInput(source.positions, source.edges, source.face_offsets,
                                            source.corner_vertices, source.corner_edges)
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
        self.vertex_edges = Incidence.build(
            mesh.edges.reshape(-1), np.repeat(np.arange(len(mesh.edges), dtype=np.int32), 2),
            len(mesh.positions))
        self.vertex_faces = Incidence.build(mesh.corner_vertices, self.corner_faces,
                                            len(mesh.positions))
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
            self.edge_faces = Incidence.build(self.source.corner_edges, self.corner_faces,
                                              len(self.source.edges))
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
        """Derive coordinates while sharing ready immutable incidence."""
        if positions.shape != self.source.positions.shape:
            raise ValueError('A coordinate phase must preserve the vertex array shape')
        result = MeshData(replace(self.source, positions=frozen(positions)))
        result.fine = self.fine
        result.unmoved = self.unmoved
        result.covers = self.covers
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
        return result

    def updated(self, coordinates: dict[int,tuple[float,float,float]]) -> 'MeshData':
        """Apply sparse coordinates once in the retained owner; share its publication view."""
        if not coordinates:
            return self
        engine = current_engine() if using_native() else None
        native = self.native_input()
        if engine is not None and native is not None:
            updated = native.with_updates([engine.Position(v,p) for v,p in coordinates.items()])
            mesh = updated.mesh
            positions = np.frombuffer(updated.positions,dtype=np.float32).reshape(-1,3)
            context = (self._native_regions.repositioned(mesh) if self._native_regions is not None
                       and self._native_regions_engine is engine else None)
            return MeshData.from_native(replace(self.source,positions=positions),mesh,engine,context)
        points = self.source.positions.copy()
        for row,point in coordinates.items():
            points[row] = point
        return self.positioned(points)

    def moved(self, positions: dict[int, Vector]) -> 'MeshData':
        """`updated` for a planner's vectors."""
        return self.updated({row: (p.x, p.y, p.z) for row, p in positions.items()})

    def prepared(self, positions: 'CoordinatePlan', faces: Integers, *, vertex_mode: bool,
                 edge_mode: bool) -> 'MeshData':
        """Derive a coordinate-only stage and flushed face selection, sharing source topology."""
        source = self.source
        context = self.native_regions()
        engine = current_engine() if using_native() else None
        if context is not None and engine is not None:
            prepared = context.prepared(
                [engine.Position(v,(positions.positions.item(i,0),positions.positions.item(i,1),
                                    positions.positions.item(i,2)))
                 for i,v in enumerate(integer_list(positions.indices))],
                faces,vertex_mode,edge_mode)
            return self.bind_prepared(prepared,engine)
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
        return result

    def bind_prepared(self, context:NativeRegionContext, engine:Engine, *,
                      rebind: bool = True) -> 'MeshData':
        """Bind a prepared phase the Rust helper returned.

        With `rebind` the source's mirror maps are bound to the phase through a new owner;
        a caller whose Rust call returned the phase's owner binds that instead.
        """
        flags=dict(self.source.flags)
        flags.update({name:np.frombuffer(buffer,dtype=np.bool_) for name,buffer in
                      context.flags.items()})
        result=MeshData.from_native(replace(self.source,
            positions=np.frombuffer(context.positions,dtype=np.float32).reshape(-1,3),
            flags=MappingProxyType(flags)),context.mesh,engine,context)
        cached=self._source_maps
        if rebind and cached is not None and cached.engine is engine:
            result.bind_source_maps(cached.maps,context.source_constraints(cached.owner,None))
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
    """Coordinates and face selection passed between operations as arrays.

    `original` holds the source selection flags the publication copy starts from, so the
    prepared selection can be written as a difference instead of element by element.
    """
    coordinates: CoordinatePlan
    faces: Integers
    original: Mapping[str, Flags] | None = None
    # The surface the patch moved to, where its own vertices are too few to describe it.
    fine: FineSurface | None = None

    def plan(self) -> CoordinatePlan:
        return self.coordinates

    def apply(self, data:MeshData, *, vertex_mode:bool, edge_mode:bool) -> MeshData:
        result = data.prepared(self.plan(),self.faces,vertex_mode=vertex_mode,edge_mode=edge_mode)
        result.fine = self.fine
        result.unmoved = data.source.positions
        return result

    @classmethod
    def capture(cls, positions: dict[int, Vector], faces: set[int], *,
                original: Mapping[str, Flags] | None = None,
                fine: FineSurface | None = None) -> 'Preparation':
        return cls(CoordinatePlan(
            np.array(list(positions), dtype=np.int32),
            np.array([tuple(p) for p in positions.values()], dtype=np.float32).reshape(-1, 3)),
            frozen(np.array(sorted(faces), dtype=np.int32)), original, fine)


@dataclass(frozen=True,slots=True)
class Surroundings:
    """The mesh a smaller one was cut out of, and the row there of each of its vertices."""
    data: MeshData
    rows: tuple[int,...]


@dataclass(frozen=True,slots=True)
class ReplacementScope:
    """Faces replaced together, and the source corner array that identifies their mesh."""
    corner_vertices: Integers
    members: frozenset[int]


_replacement_scope: ContextVar[ReplacementScope | None] = ContextVar(
    'contact_replacement_scope',default=None)


@contextmanager
def replacing_together(data: MeshData, members: Iterable[int]) -> Generator[None]:
    token=_replacement_scope.set(ReplacementScope(data.source.corner_vertices,frozenset(members)))
    try:
        yield
    finally:
        _replacement_scope.reset(token)


def replaced_with(data: MeshData, members: Iterable[int]) -> set[int]:
    """`members` and the faces being replaced together with them."""
    scope=_replacement_scope.get()
    replaced=set(members)
    if scope is not None and scope.corner_vertices is data.source.corner_vertices:
        replaced|=scope.members
    return replaced
