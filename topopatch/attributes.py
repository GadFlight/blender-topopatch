# SPDX-License-Identifier: CC0-1.0
"""Native donor-layer preservation and attribute interpolation for replacement patches."""
import bmesh
import bpy
from dataclasses import dataclass, field, replace
from types import MappingProxyType
from bmesh.types import BMesh, BMFace, BMVert
from mathutils import Vector
from bpy.types import Mesh
import numpy as np
from . import batch_attributes
from . import recovery_mesh
from . import mesh_snapshot
from .batch_arrays import integer_list, frozen, Flags, Integers
from .batch_topology import Subset

def retain_faces(source: BMesh, indices: set[int]) -> None:
    """Trim an owned copy without rebuilding its native custom-data layer layout.

    Face indices must still correspond to the input mesh. Surviving indices are
    deliberately retained for diagnostic mapping back to the original faces. One native
    deletion of the other faces, with their now unused edges and vertices, replaces
    element-by-element removal; wire edges and loose vertices the copy already had go
    with them, so the donor holds only the retained faces.
    """
    source.faces.ensure_lookup_table()
    # A stale index such as -1 would otherwise keep an unrelated donor face.
    if any(not 0 <= index < len(source.faces) for index in indices):
        raise ValueError('A retained face index is outside the donor copy')
    kept = {source.faces[index] for index in indices}
    faces = [f for f in source.faces if f not in kept]
    if faces:
        _ = bmesh.ops.delete(source, geom=faces, context='FACES')
    # Empty native deletion still scans BMesh storage; avoid it after FACES has
    # already removed all unused edges/vertices. Pre-existing loose geometry remains possible.
    edges = [e for e in source.edges if len(e.link_faces) == 0]
    if edges:
        _ = bmesh.ops.delete(source, geom=edges, context='EDGES')
    vertices = [v for v in source.verts if len(v.link_faces) == 0]
    if vertices:
        _ = bmesh.ops.delete(source, geom=vertices, context='VERTS')

@dataclass(init=False)
class Donor:
    """Owned compact custom data; a native mesh exists only during final interpolation.

    Exceptional schemas retain the explicit lossless fallback. Deform/shape data need
    a short-lived native adapter, as do binary strings and legacy skin, because Mesh
    RNA cannot populate their storage losslessly.
    """
    _state: 'recovery_mesh.MeshState | None'
    face_ids: tuple[int, ...]
    _positions: dict[int, Vector] = field(default_factory=dict, init=False)
    _geometry: mesh_snapshot.Snapshot | None = field(default=None, init=False)
    _owns_state: bool = field(default=True, init=False)
    _faces: tuple[int, ...] | None = field(default=None, init=False)
    _pending: 'recovery_mesh.MeshState | None' = None
    _pending_faces: Integers | None = None
    _pending_positions: dict[int,Vector] = field(default_factory=dict,init=False)

    def __init__(self,state:'recovery_mesh.MeshState',face_ids:tuple[int,...]) -> None:
        self._state,self.face_ids=state,face_ids
        self._positions,self._pending_positions={},{}
        self._geometry,self._faces,self._pending,self._pending_faces=None,None,None,None
        self._owns_state=True

    @property
    def state(self)->'recovery_mesh.MeshState':
        if self._state is None:
            assert self._pending is not None and self._pending_faces is not None
            self._state=self._pending.subset(self._pending_faces,self._pending_positions)
            self._pending.free()
            self._pending=None
            self._pending_faces=None
            self._pending_positions.clear()
        return self._state

    @classmethod
    def queued(cls,state:'recovery_mesh.MeshState',faces:Integers,
               positions:dict[int,Vector])->'Donor':
        result=cls(state.clone(),tuple(integer_list(faces)))
        result._pending,result._state=result._state,None
        result._pending_faces=frozen(faces)
        result._pending_positions={v:p.copy() for v,p in positions.items()}
        return result

    @classmethod
    def borrowed(cls, state: recovery_mesh.MeshState, faces: tuple[int, ...],
                 geometry: mesh_snapshot.Snapshot,
                 positions: dict[int, Vector]) -> 'Donor':
        """Borrow exceptional storage while owning the virtual geometry used by planning."""
        result = cls(state, faces)
        result._owns_state = False
        result._geometry = geometry
        result._faces = faces
        result._positions = positions
        return result

    def clone(self) -> 'Donor':
        if self._pending is not None:
            assert self._pending_faces is not None
            return Donor.queued(self._pending,self._pending_faces,self._pending_positions)
        result=Donor(self.state.clone(),self.face_ids)
        result._geometry=self._geometry
        result._faces=self._faces
        result._positions={v:p.copy() for v,p in self._positions.items()}
        return result

    def geometry(self) -> mesh_snapshot.Snapshot:
        if self._geometry is None:
            self._geometry = self.state.geometry()
        if not self._positions:
            return self._geometry
        positions = self._geometry.positions.copy()
        for row, p in self._positions.items():
            positions[row] = p.x, p.y, p.z
        return replace(self._geometry, positions=frozen(positions))

    def reposition(self, vertices: list[int], positions: dict[int, Vector]) -> None:
        """Overlay prepared coordinates in the compact donor's sorted source-vertex order."""
        if self._pending is not None:
            self._pending_positions.update((v,positions[v].copy()) for v in vertices if v in positions)
            return
        adjusted = {i: positions[v] for i, v in enumerate(vertices) if v in positions}
        if adjusted:
            if self.state.fallback is not None:
                # Keep exceptional custom data untouched until final native interpolation.
                # Geometry planning reads the same owned overlay as ordinary donors.
                self._positions.update((i, p.copy()) for i, p in adjusted.items())
                return
            updated = self.state.subset(np.arange(len(self.face_ids), dtype=np.int32), adjusted)
            self.state.free()
            self._state = updated
            self._geometry = None

    def materialize(self) -> Mesh:
        if (self.state.fallback is None and self.state.weights is None and not self.state.shapes
                and not self.state.strings and not self.state.skins):
            return self.state.materialize()
        native = self.state.copy()
        mesh: Mesh | None = None
        try:
            mesh = bpy.data.meshes.new('Topopatch attribute adapter')
            if self._faces is not None:
                native.verts.ensure_lookup_table()
                retain_faces(native, set(self._faces))
            if self._positions:
                native.verts.ensure_lookup_table()
                for row, p in self._positions.items():
                    native.verts[row].co = p
                native.normal_update()
            native.to_mesh(mesh)
            return mesh
        except BaseException:
            if mesh is not None:
                bpy.data.meshes.remove(mesh)
            raise
        finally:
            native.free()

    def free(self) -> None:
        if self._owns_state and self._state is not None:
            self._state.free()
        if self._pending is not None:
            self._pending.free()
            self._pending=None
        self._pending_positions.clear()
        self._geometry = None
        self._positions.clear()


@dataclass
class FacePhase:
    """Whole-face attribute donors with coordinate overlays and borrowed source storage."""
    source: recovery_mesh.MeshState
    geometry: mesh_snapshot.Snapshot
    prepared: recovery_mesh.MeshState | None
    baseline: mesh_snapshot.Snapshot | None
    _overlay: dict[int,Vector] | None = field(default=None,init=False,repr=False)

    @classmethod
    def unchanged(cls, source: recovery_mesh.MeshState,
                  geometry: mesh_snapshot.Snapshot) -> 'FacePhase':
        """Borrow one captured attribute phase; donors own their compact subsets."""
        baseline = source.geometry()
        if any(not mesh_snapshot.equal(a, b) for a, b in (
                (geometry.edges, baseline.edges), (geometry.face_offsets, baseline.face_offsets),
                (geometry.corner_vertices, baseline.corner_vertices),
                (geometry.corner_edges, baseline.corner_edges))):
            raise ValueError('Attribute phases cannot change source topology')
        return cls(source, geometry, source if source.fallback is None else None, baseline)

    def donor(self, faces: tuple[int, ...]) -> Donor:
        rows = np.array(sorted(faces), dtype=np.int32)
        original = self.baseline
        assert original is not None
        source = self.geometry
        if self.prepared is not None:
            if self._overlay is None:
                different: Flags = np.asarray(np.any(np.not_equal(source.positions,
                    original.positions),axis=1),dtype=np.bool_)
                changed = np.flatnonzero(different).astype(np.int32)
                self._overlay = {i: Vector((source.positions.item(i,0),source.positions.item(i,1),
                                           source.positions.item(i,2))) for i in integer_list(changed)}
            return Donor.queued(self.prepared,rows,self._overlay)
        subset = Subset.capture(len(source.positions), len(source.edges), source.face_offsets,
                                source.corner_vertices, source.corner_edges, rows)
        flags = {name: frozen(values[subset.vertices if name.endswith('_vert') else subset.edges
                                    if name.endswith('_edge') else subset.faces])
                 for name, values in source.flags.items()}
        geometry = mesh_snapshot.Snapshot(source.source_uid,
            frozen(source.positions[subset.vertices]),
            frozen(subset.vertex_map[source.edges[subset.edges]]),
            frozen(np.append(subset.starts, np.int32(len(subset.corners)))),
            frozen(subset.vertex_map[source.corner_vertices[subset.corners]]),
            MappingProxyType(flags),
            tuple(frozen(uv[subset.corners]) for uv in source.uv), source.uv_names,
            frozen(subset.edge_map[source.corner_edges[subset.corners]]))
        subset_changed: Flags = np.asarray(np.any(np.not_equal(source.positions[subset.vertices],
            original.positions[subset.vertices]), axis=1), dtype=np.bool_)
        changed = np.flatnonzero(subset_changed).astype(np.int32)
        positions = {i: Vector((source.positions.item(row, 0),
            source.positions.item(row, 1), source.positions.item(row, 2)))
            for i in integer_list(changed) for row in (subset.vertices.item(i),)}
        return Donor.borrowed(self.source, tuple(sorted(faces)), geometry, positions)

    def free(self) -> None:
        self.prepared = None
        self.baseline = None
        self._overlay = None


@dataclass
class Phase:
    """Execution-local binding of a live mesh to the attribute capture taken from it.

    Captured rows are the live element indices, so the mesh must keep its captured
    topology from binding until the last donor is taken: planning never edits the live
    mesh, and publication runs after it. A donor whose faces no longer match the capture
    is refused, and the caller takes a fresh capture instead.
    This adapter must never enter retained operation state.
    """
    state: 'recovery_mesh.MeshState'
    source: BMesh
    geometry: mesh_snapshot.Snapshot

    def matches(self) -> bool:
        return (len(self.source.verts), len(self.source.edges), len(self.source.faces)) == (
            self.state.counts[0], self.state.counts[1], self.state.counts[3])

    @classmethod
    def bind(cls, source: BMesh, state: 'recovery_mesh.MeshState') -> 'Phase | None':
        if state.fallback is not None:
            return None
        phase = cls(state, source, state.geometry())
        if not phase.matches():
            return None
        source.verts.index_update()
        source.faces.index_update()
        return phase

    def donor(self, faces: list[BMFace]) -> Donor | None:
        if not self.matches():
            return None
        for face in faces:
            row = face.index
            a: int = self.geometry.face_offsets.item(row)
            b: int = self.geometry.face_offsets.item(row+1)
            if [v.index for v in face.verts] != integer_list(self.geometry.corner_vertices[a:b]):
                return None
        ordered = sorted(faces, key=lambda f: f.index)
        positions = {v.index: v.co.copy() for f in faces for v in f.verts}
        rows = tuple(f.index for f in ordered)
        result = Donor.queued(self.state, np.array(rows, dtype=np.int32), positions)
        result.face_ids = rows
        return result


def donor(source: BMesh, indices: set[int], phase: Phase | None = None) -> Donor:
    """Capture compact domains without reconstructing a BMesh for numerical planning."""
    if phase is not None:
        source.faces.ensure_lookup_table()
        if any(not 0 <= i < len(source.faces) for i in indices):
            raise ValueError('A retained face index is outside the source mesh')
        result = phase.donor([source.faces[i] for i in sorted(indices)])
        if result is not None:
            return result
    state = recovery_mesh.MeshState.capture(source, faces=indices)
    try:
        if state.fallback is not None:
            retain_faces(state.fallback, indices)
        return Donor(state, tuple(sorted(indices)))
    except BaseException:
        state.free()
        raise


def prepared_attributes(source: Donor, points: tuple[tuple[float, float, float], ...],
                        polygons: tuple[tuple[int, ...], ...], boundary: int,
                        materials: tuple[int,...] | None = None
                        ) -> recovery_mesh.MeshState:
    """Interpolate a patch locally, before publication, retaining exact Blender custom data."""
    temporary = source.materialize()
    local = bmesh.new()
    try:
        local.from_mesh(temporary)
        donors = list(local.faces)
        donor_vertices = list(local.verts)
        for elements in (local.verts, local.edges, local.faces):
            elements.index_update()
        donor_positions = np.array([tuple(v.co) for v in donor_vertices], dtype=np.float32)
        donor_offsets = np.zeros(len(donors)+1, dtype=np.int32)
        donor_offsets[1:] = np.cumsum([len(face.verts) for face in donors], dtype=np.int32)
        donor_corners = np.array([v.index for face in donors for v in face.verts], dtype=np.int32)
        positions = np.asarray(points, dtype=np.float32)
        offsets = np.zeros(len(polygons)+1, dtype=np.int32)
        offsets[1:] = np.cumsum([len(face) for face in polygons], dtype=np.int32)
        corners = np.array([v for face in polygons for v in face], dtype=np.int32)
        vertices = [local.verts.new(point) for point in points]
        if donors:
            provenance = batch_attributes.plan(donor_positions, donor_offsets, donor_corners,
                                               positions, offsets, corners, materials=materials,
                source_slots=None if materials is None else np.asarray([f.material_index for f in donors],dtype=np.int32))
            # Blender interpolates at the destination vertex position. Sample the
            # donor surface using the disposable adapter, then restore layout coordinates.
            vertex_samples = provenance.vertex_samples.tolist()
            corner_samples = provenance.corner_samples.tolist()
            for i in range(boundary, len(vertices)):
                vertices[i].co = vertex_samples[i]
                vertices[i].copy_from_face_interp(donors[provenance.vertices.item(i)])
                vertices[i].co = points[i]
            faces: list[BMFace] = []
            for index, polygon in enumerate(polygons):
                original = donors[provenance.faces.item(index)]
                face = local.faces.new([vertices[v] for v in polygon],original)
                faces.append(face)
                for i,loop in enumerate(face.loops,start=offsets.item(index)):
                    loop.vert.co = corner_samples[i]
                    loop.copy_from_face_interp(donors[provenance.corners.item(i)], False, False)
                    loop.vert.co = points[corners.item(i)]
        else:
            faces = [local.faces.new([vertices[v] for v in polygon]) for polygon in polygons]
        if materials is not None:
            for face,slot in zip(faces,materials,strict=True):
                face.material_index = slot
        for vertex in donor_vertices:
            local.verts.remove(vertex)
        assert list(local.verts) == vertices and list(local.faces) == faces
        local.normal_update()
        state = recovery_mesh.MeshState.capture(local)
        if state.weights is not None:
            rows, groups, weights = state.weights
            # BMesh interpolation may extrapolate beyond valid deform weights. The
            # native mapping setter used by publication clamps those values to [0, 1].
            state.weights = rows, groups, recovery_mesh.Buffer.pack(np.clip(weights.unpack(), 0, 1))
        return state
    finally:
        local.free()
        bpy.data.meshes.remove(temporary)


def install_attributes(planned: BMesh, state: recovery_mesh.MeshState,
                       vertices: list[BMVert], faces: list[BMFace], boundary: int) -> None:
    """Copy prepared custom data across matching BMesh layers without importing donor geometry."""
    source = state.copy()
    try:
        source.verts.ensure_lookup_table()
        source.faces.ensure_lookup_table()
        planned.verts.index_update()
        planned.faces.index_update()
        vertex_rows = [vertex.index for vertex in vertices]
        face_rows = [face.index for face in faces]
        planned.verts.ensure_lookup_table()
        planned.faces.ensure_lookup_table()
        for row in range(boundary, len(vertices)):
            vertices[row].copy_from(source.verts[row])
        # Blender 5.3 clears the destination's Python wrapper during copy_from;
        # topology is unchanged, so reacquire the same element by its index.
        vertices[:] = [planned.verts[row] for row in vertex_rows]
        for row, original in zip(face_rows, source.faces, strict=True):
            planned.faces[row].copy_from(original)
            target = planned.faces[row]
            for loop, donor_loop in zip(target.loops, original.loops, strict=True):
                loop.copy_from(donor_loop)
        faces[:] = [planned.faces[row] for row in face_rows]
    finally:
        source.free()
