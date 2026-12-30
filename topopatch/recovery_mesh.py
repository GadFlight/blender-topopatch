# SPDX-License-Identifier: CC0-1.0
"""Compressed recovery arrays with lossless native fallbacks for exceptional layer schemas."""
from __future__ import annotations
from array import array
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, replace
from enum import Enum
from typing import TYPE_CHECKING, Literal
import zlib
import bmesh
import bpy
import numpy as np
from bmesh.types import BMesh
from numpy.typing import NDArray
from mathutils import Vector
from bpy.types import (Attribute, BoolAttribute, FloatAttribute, FloatColorAttribute,
                       ByteColorAttribute, Float2Attribute, FloatVectorAttribute, IntAttribute,
                       Int2Attribute, ByteIntAttribute, Short2Attribute, QuaternionAttribute,
                       Float4x4Attribute, Float4Attribute, Mesh)
from .mesh_utils import HistoryRecord, add_history, RefusedInput
from .recovery_identity import UnsupportedCacheData, intrinsic_refusal
from .batch_arrays import BlenderInt, FillRows, Integers, OUTSIDE, RowMap, SourceRows, blender_ints
from .batch_topology import Subset
from . import mesh_snapshot
from . import recovery_custom

if TYPE_CHECKING:
    from bpy.types import AttributeDomain, AttributeType

type Numeric = np.float32 | np.int32 | np.bool_
PARALLEL_PACK_BYTES = 1 << 20  # Below this, starting threads costs more than it saves.
PACK_THREADS = 8


@dataclass(frozen=True)
class Buffer:
    """Independent bytes; no borrowed Blender or NumPy memory survives capture.

    Retained results compress (zlib level 1 is about 60% of a whole-mesh capture on a
    400k-vertex mesh); a capture that lives only with one token's input state may not.
    """
    data: bytes
    dtype: str
    compressed: bool = True

    @classmethod
    def pack(cls, values: NDArray[Numeric], *, compress: bool = True) -> 'Buffer':
        raw = values.tobytes()
        return cls(zlib.compress(raw, level=1) if compress else raw, values.dtype.str, compress)

    @classmethod
    def pack_all(cls, arrays: list[NDArray[Numeric]]) -> list['Buffer']:
        """Compress each array as ``pack`` does, in order, on several threads when large.

        zlib releases the GIL, and a retained whole-mesh result is some twenty layers, so
        compressing them one after another was about a fifth of a replacement on a
        400k-vertex mesh. Small results stay on the calling thread.
        """
        if len(arrays) < 2 or sum(values.nbytes for values in arrays) < PARALLEL_PACK_BYTES:
            return [cls.pack(values) for values in arrays]
        with ThreadPoolExecutor(max_workers=min(PACK_THREADS, len(arrays))) as pool:
            return list(pool.map(cls.pack, arrays))

    def raw(self) -> bytes:
        return zlib.decompress(self.data) if self.compressed else self.data

    def unpack(self) -> NDArray[Numeric]:
        return np.frombuffer(self.raw(), dtype=self.dtype)


@dataclass(frozen=True)
class Layer:
    name: str
    kind: AttributeType
    domain: AttributeDomain
    values: Buffer


def read_attribute(attribute: Attribute, indices: Integers | None = None, *,
                   compress: bool = True) -> Buffer | None:
    """Unknown RNA types retain the independent native fallback instead of losing data."""
    if isinstance(attribute, (IntAttribute, Int2Attribute)):
        # Stored as C ints: `BlenderInt` keeps the whole-domain read a block copy.
        width = 2 if isinstance(attribute, Int2Attribute) else 1
        integers = np.empty(len(attribute.data)*width, dtype=BlenderInt)
        attribute.data.foreach_get('value', integers)
        values = integers.view(np.int32)
    elif isinstance(attribute, (FloatAttribute, BoolAttribute, ByteIntAttribute,
                                Short2Attribute)):
        width = 2 if isinstance(attribute, Short2Attribute) else 1
        dtype = (np.float32 if isinstance(attribute, FloatAttribute) else
                 np.bool_ if isinstance(attribute, BoolAttribute) else np.int32)
        values = np.empty(len(attribute.data)*width, dtype=dtype)
        attribute.data.foreach_get('value', values)
    elif isinstance(attribute, (QuaternionAttribute, Float4x4Attribute)):
        width = 4 if isinstance(attribute, QuaternionAttribute) else 16
        values = np.empty(len(attribute.data)*width, dtype=np.float32)
        attribute.data.foreach_get('value', values)
    elif isinstance(attribute, (FloatVectorAttribute, Float2Attribute, Float4Attribute)):
        width = (3 if isinstance(attribute, FloatVectorAttribute) else
                 4 if isinstance(attribute, Float4Attribute) else 2)
        values = np.empty(len(attribute.data)*width, dtype=np.float32)
        attribute.data.foreach_get('vector', values)
    elif isinstance(attribute, (FloatColorAttribute, ByteColorAttribute)):
        width = 4
        values = np.empty(len(attribute.data)*4, dtype=np.float32)
        attribute.data.foreach_get(
            'color_srgb' if isinstance(attribute, ByteColorAttribute) else 'color', values)
    else:
        return None
    if indices is not None:
        values = values.reshape(-1, width)[indices].reshape(-1)
    return Buffer.pack(values, compress=compress)


def corner_rows(mesh: Mesh, name: str, count: int) -> Integers:
    """One intrinsic corner attribute, read as a block instead of through `MeshLoop`."""
    values = np.empty(count, dtype=BlenderInt)
    if count > 0:
        attribute = mesh.attributes.get(name)
        assert isinstance(attribute, IntAttribute) and len(attribute.data) == count
        attribute.data.foreach_get('value', values)
    return values.view(np.int32)


# Mesh attributes whose arrays an input Snapshot already holds, with the RNA type and
# domain the capture would otherwise read them through.
BORROWED_INTRINSICS: dict[str, tuple[type[Attribute], str]] = {
    'position': (FloatVectorAttribute, 'POINT'), '.edge_verts': (Int2Attribute, 'EDGE'),
    '.corner_vert': (IntAttribute, 'CORNER'), '.corner_edge': (IntAttribute, 'CORNER'),
    '.select_vert': (BoolAttribute, 'POINT'), '.hide_vert': (BoolAttribute, 'POINT'),
    '.select_edge': (BoolAttribute, 'EDGE'), '.hide_edge': (BoolAttribute, 'EDGE'),
    '.select_poly': (BoolAttribute, 'FACE'), '.hide_poly': (BoolAttribute, 'FACE')}


def borrowed_values(geometry: mesh_snapshot.Snapshot, attribute: Attribute
                    ) -> NDArray[Numeric] | None:
    """The attribute's rows from the Snapshot as `(count, width)`, in `read_attribute`'s dtype."""
    expected = BORROWED_INTRINSICS.get(attribute.name)
    if expected is None or not isinstance(attribute, expected[0]) or attribute.domain != expected[1]:
        return None
    if attribute.name == 'position':
        return np.ascontiguousarray(geometry.positions, dtype=np.float32).reshape(-1, 3)
    if attribute.name == '.edge_verts':
        return np.ascontiguousarray(geometry.edges, dtype=np.int32).reshape(-1, 2)
    if attribute.name == '.corner_vert':
        return np.ascontiguousarray(geometry.corner_vertices, dtype=np.int32).reshape(-1, 1)
    if attribute.name == '.corner_edge':
        return np.ascontiguousarray(geometry.corner_edges, dtype=np.int32).reshape(-1, 1)
    return np.ascontiguousarray(geometry.flags[attribute.name], dtype=np.bool_).reshape(-1, 1)


def write_attribute(attribute: Attribute, values: Buffer) -> None:
    if isinstance(attribute, (IntAttribute, Int2Attribute)):
        attribute.data.foreach_set('value', blender_ints(values.unpack()))
    elif isinstance(attribute, (FloatAttribute, BoolAttribute, ByteIntAttribute, Short2Attribute,
                                QuaternionAttribute, Float4x4Attribute)):
        attribute.data.foreach_set('value', values.unpack())
    elif isinstance(attribute, (FloatVectorAttribute, Float2Attribute, Float4Attribute)):
        attribute.data.foreach_set('vector', values.unpack())
    elif isinstance(attribute, (FloatColorAttribute, ByteColorAttribute)):
        attribute.data.foreach_set(
            'color_srgb' if isinstance(attribute, ByteColorAttribute) else 'color', values.unpack())
    else:
        raise UnsupportedCacheData(f'Unsupported cached attribute {attribute.data_type}')


@dataclass(frozen=True)
class DomainRows[Rows: RowMap[Enum]]:
    """One relation between rows in each mesh domain."""
    point: Rows
    edge: Rows
    corner: Rows
    face: Rows

    def domain(self, name: AttributeDomain) -> Rows:
        match name:
            case 'POINT': return self.point
            case 'EDGE': return self.edge
            case 'CORNER': return self.corner
            case 'FACE': return self.face
            case _: raise ValueError(f'Unsupported mesh domain {name}')


@dataclass(frozen=True)
class DeformWeights:
    """Vertex group weights as three parallel columns: vertex row, group index and weight."""
    vertices: Buffer
    groups: Buffer
    values: Buffer

    @property
    def stored_bytes(self) -> int:
        return len(self.vertices.data) + len(self.groups.data) + len(self.values.data)


@dataclass(frozen=True)
class ShapeLayer:
    """One shape key's name and its vertex positions."""
    name: str
    positions: Buffer


@dataclass(frozen=True, slots=True)
class UvFlags:
    """One UV map's name and whether it is the active render and clone map."""
    name: str
    render: bool
    clone: bool


type Rims = tuple[tuple[int, ...], ...]


@dataclass(frozen=True, slots=True)
class ElementCounts:
    """How many vertices, edges, corners and faces a captured mesh has."""
    vertices: int
    edges: int
    corners: int
    faces: int

    @classmethod
    def of_snapshot(cls, snapshot: mesh_snapshot.Snapshot) -> ElementCounts:
        return cls(len(snapshot.positions), len(snapshot.edges), len(snapshot.corner_vertices),
                   len(snapshot.face_offsets) - 1)

    def domain(self, name: AttributeDomain) -> int:
        match name:
            case 'POINT': return self.vertices
            case 'EDGE': return self.edges
            case 'CORNER': return self.corners
            case 'FACE': return self.faces
            case _: raise ValueError(f'Unsupported mesh domain {name}')

    def fits(self, live: BMesh) -> bool:
        """Whether `live` has this mesh's vertex, edge and face counts."""
        return (len(live.verts) == self.vertices and len(live.edges) == self.edges
                and len(live.faces) == self.faces)


@dataclass(frozen=True, slots=True)
class Damage:
    """What a fill puts right inside its patch before replacing it (`hole_cover`)."""
    counts: ElementCounts
    """The size of the mesh as it is."""
    strays: tuple[int, ...] = ()
    """The faces that are no part of the patch's surface, which are removed."""
    rims: Rims = ()
    """The holes, in rows of the mesh without the stray faces. Each gets a face, after all others."""


@dataclass(frozen=True)
class StatePart:
    state: MeshState
    rows: DomainRows[FillRows]


@dataclass
class MeshState:
    """Own compressed geometry/custom data, with an independent BMesh fallback for rare schemas.

    Internal Mesh attributes are Blender-version-sensitive (not a stable serialization API).
    This is an in-process cache, never a persisted interchange format. Unknown attribute
    types retain an independent BMesh. Intrinsic-name collisions refuse before capture
    because Blender's own Undo cannot preserve them. String and skin
    layers use separate lossless owned codecs, without an RNA text conversion.
    Blender-owned Mesh IDs cannot be retained: ALO undo can invalidate them.
    """
    counts: ElementCounts
    starts: Buffer
    layers: tuple[Layer, ...]
    weights: DeformWeights | None
    shapes: tuple[ShapeLayer, ...]
    history: tuple[HistoryRecord, ...]
    mode: set[Literal['VERT', 'EDGE', 'FACE']]
    uv_active: int
    uv_flags: tuple[UvFlags, ...]
    active_face: int | None
    fallback: BMesh | None = None
    strings: tuple[recovery_custom.Strings, ...] = ()
    skins: tuple[recovery_custom.Skin, ...] = ()
    # What was put right in this capture, but not yet in the mesh it was taken from.
    damage: Damage | None = None

    @classmethod
    def capture(cls, source: BMesh, *, faces: set[int] | None = None,
                geometry: mesh_snapshot.Snapshot | None = None,
                compress: bool = True, captured_mesh: Mesh | None = None) -> 'MeshState':
        """Capture `source`; `geometry` is its already captured, unchanged input phase.

        A Snapshot of the same mesh supplies coordinates, connectivity and the six flag
        arrays without reading them again (the three integer reads alone are 130 ms on a
        400k-vertex mesh); the caller guarantees the mesh has not changed since that
        capture, and only the element counts are checked. `compress=False` keeps raw
        arrays for a capture that is not retained as a result.
        """
        reason = intrinsic_refusal(source)
        if reason is not None:
            raise RefusedInput(reason)
        if faces is not None and any(not 0 <= i < len(source.faces) for i in faces):
            raise ValueError('A retained face index is outside the source mesh')
        for elements in (source.verts, source.edges, source.faces):
            elements.index_update()
        history = tuple(HistoryRecord.of(e) for e in source.select_history)
        active = source.faces.active.index if source.faces.active is not None else None
        owns_mesh = captured_mesh is None
        mesh = (bpy.data.meshes.new('Topopatch captured mesh') if captured_mesh is None
                else captured_mesh)
        try:
            if owns_mesh:
                source.to_mesh(mesh)
            counts = ElementCounts(len(mesh.vertices), len(mesh.edges), len(mesh.loops),
                                   len(mesh.polygons))
            if geometry is not None and counts != ElementCounts.of_snapshot(geometry):
                raise ValueError('The retained geometry does not match the captured mesh')
            if geometry is not None:
                starts = np.ascontiguousarray(geometry.face_offsets[:-1], dtype=np.int32)
            else:
                starts = np.empty(counts.faces, dtype=np.int32)
                mesh.polygons.foreach_get('loop_start', starts)
            subset: Subset | None = None
            if faces is not None:
                if geometry is not None:
                    corner_vertices = np.asarray(geometry.corner_vertices, dtype=np.int32)
                    corner_edges = np.asarray(geometry.corner_edges, dtype=np.int32)
                else:
                    corner_vertices = corner_rows(mesh, '.corner_vert', counts.corners)
                    corner_edges = corner_rows(mesh, '.corner_edge', counts.corners)
                offsets = np.append(starts, np.int32(counts.corners))
                subset = Subset.capture(counts.vertices, counts.edges, offsets, corner_vertices,
                                        corner_edges, np.array(sorted(faces), dtype=np.int32))
                counts = ElementCounts(len(subset.vertices), len(subset.edges),
                                       len(subset.corners), len(subset.faces))
                starts = subset.starts
                history = ()
                active = None
            layers: list[Layer] = []
            # Blender 5.3 exposes skin as ordinary numeric attributes. Preserve those
            # once, including absent all-false flag schemas, rather than duplicating
            # them through the deprecated BMesh skin wrapper. Older builds need its codec.
            radius = mesh.attributes.get('skin_modifier_radius')
            ordinary_skin = isinstance(radius, Float2Attribute) and radius.domain == 'POINT'
            custom = recovery_custom.capture(source, subset, capture_skin=not ordinary_skin)
            strings, skins = custom.strings, custom.skins
            fallback = False
            string_schema = {(layer.domain, layer.name) for layer in strings}
            for attribute in mesh.attributes:
                if (attribute.data_type == 'STRING'
                        and (attribute.domain, attribute.name) in string_schema):
                    continue
                rows = None if subset is None else subset.domain(attribute.domain)
                borrowed = None if geometry is None else borrowed_values(geometry, attribute)
                if borrowed is not None:
                    values = Buffer.pack((borrowed if rows is None else borrowed[rows]).reshape(-1),
                                         compress=compress)
                else:
                    values = read_attribute(attribute, rows, compress=compress)
                if values is None:
                    fallback = True
                    break
                if subset is not None and attribute.name in (
                        '.edge_verts', '.corner_vert', '.corner_edge'):
                    mapping = (subset.edge_map if attribute.name == '.corner_edge'
                               else subset.vertex_map)
                    indices = np.asarray(values.unpack(), dtype=np.int32)
                    values = Buffer.pack(mapping.images(indices), compress=compress)
                layers.append(Layer(attribute.name, attribute.data_type, attribute.domain, values))
            if fallback:
                return cls(counts, Buffer(b'', '<i4'), (), None, (), history,
                           set(source.select_mode), 0, (), active, source.copy())
            weights = None
            deform = source.verts.layers.deform.active
            if deform is not None:
                vertices, groups, values = array('i'), array('i'), array('f')
                source.verts.ensure_lookup_table()
                donor_vertices = (list(source.verts) if subset is None else
                                  [source.verts[subset.vertices.item(i)]
                                   for i in range(len(subset.vertices))])
                for index, vertex in enumerate(donor_vertices):
                    for group, weight in vertex[deform].items():
                        vertices.append(index)
                        groups.append(group)
                        values.append(weight)
                weights = DeformWeights(Buffer.pack(np.asarray(vertices), compress=compress),
                                        Buffer.pack(np.asarray(groups), compress=compress),
                                        Buffer.pack(np.asarray(values), compress=compress))
            shapes = tuple(ShapeLayer(
                name,
                Buffer.pack(np.array([tuple(v[layer]) for v in source.verts
                    if subset is None or subset.vertex_map.get(v.index) is not OUTSIDE],
                    dtype=np.float32), compress=compress))
                           for name, layer in source.verts.layers.shape.items())
            return cls(counts, Buffer.pack(starts, compress=compress), tuple(layers), weights,
                       shapes, history,
                       set(source.select_mode), mesh.uv_layers.active_index,
                       tuple(UvFlags(uv.name, uv.active_render, uv.active_clone)
                             for uv in mesh.uv_layers),
                       active, strings=strings, skins=skins)
        finally:
            if owns_mesh:
                bpy.data.meshes.remove(mesh)

    @classmethod
    def derived(cls, source: MeshState, snapshot: mesh_snapshot.Snapshot,
                originals: DomainRows[SourceRows], parts: tuple[StatePart, ...]) -> MeshState:
        """Assemble retained output from captured survivors and prepared patch attributes."""
        if source.shapes:
            raise RefusedInput('This mesh has shape keys. Replacing vertices would lose their '
                               + 'stored positions.')
        if source.fallback is not None:
            raise ValueError('Replacement requires owned attributes')
        source_layers = {(layer.domain, layer.name): layer for layer in source.layers}
        part_layers = [{(layer.domain, layer.name): layer for layer in part.state.layers}
                       for part in parts]
        schemas = dict(source_layers)
        for schema_layers in part_layers:
            for key, layer in schema_layers.items():
                _ = schemas.setdefault(key, layer)
        intrinsic = dict(position=snapshot.positions, **{
            '.edge_verts': snapshot.edges, '.corner_vert': snapshot.corner_vertices,
            '.corner_edge': snapshot.corner_edges, **snapshot.flags})
        # Layers are described first and compressed together at the end (`Buffer.pack_all`).
        described: list[tuple[str, AttributeType, AttributeDomain]] = []
        arrays: list[NDArray[Numeric]] = []
        for key, schema in schemas.items():
            if schema.name in intrinsic:
                values = np.asarray(intrinsic[schema.name]).reshape(-1)
            else:
                old = originals.domain(schema.domain)
                width = 0
                prior = source_layers.get(key)
                prior_values = prior.values.unpack() if prior is not None else None
                added = [(part.rows.domain(schema.domain), found.values.unpack())
                         for part, available in zip(parts, part_layers, strict=True)
                         if (found := available.get(key)) is not None]
                if prior is not None and len(old) > 0:
                    count = source.counts.domain(schema.domain)
                    if count:
                        assert prior_values is not None
                        width = len(prior_values)//count
                if width == 0:
                    for rows, added_values in added:
                        if len(rows) > 0:
                            width = len(added_values)//len(rows)
                            break
                width = max(1, width)
                result = np.zeros((len(old), width), dtype=np.dtype(schema.values.dtype))
                kept = old.matches()
                if prior_values is not None and len(kept.rows):
                    result[kept.rows] = prior_values.reshape(-1, width)[kept.partners]
                for rows, added_values in added:
                    placed = rows.matches()
                    result[placed.partners] = added_values.reshape(-1, width)[placed.rows]
                values = result.reshape(-1)
            described.append((schema.name, schema.kind, schema.domain))
            arrays.append(values)
        # Selection may acquire a stored layer for the first time when a new patch is selected.
        for name, flags in snapshot.flags.items():
            domain: AttributeDomain = ('POINT' if name.endswith('_vert') else
                                       'EDGE' if name.endswith('_edge') else 'FACE')
            if (domain, name) not in schemas and np.any(flags):
                described.append((name, 'BOOLEAN', domain))
                arrays.append(flags)
        layers = [Layer(name, kind, domain, values) for (name, kind, domain), values in
                  zip(described, Buffer.pack_all(arrays), strict=True)]
        strings: list[recovery_custom.Strings] = []
        for layer in source.strings:
            old = originals.domain(layer.domain)
            values = [b'']*len(old)
            prior = layer.rows()
            for row, original in old.pairs().items():
                values[row] = prior[original]
            for part in parts:
                for added in part.state.strings:
                    if (added.name, added.domain) == (layer.name, layer.domain):
                        strings_added = added.rows()
                        for row, target in part.rows.domain(layer.domain).pairs().items():
                            values[target] = strings_added[row]
            strings.append(recovery_custom.Strings.pack(layer.name, layer.domain, values))
        skins: list[recovery_custom.Skin] = []
        for skin in source.skins:
            radii = np.zeros((len(originals.point), 2), dtype=np.float32)
            flags = np.zeros((len(originals.point), 2), dtype=np.bool_)
            kept = originals.point.matches()
            radii[kept.rows] = np.frombuffer(zlib.decompress(skin.radii), dtype=np.float32).reshape(
                -1, 2)[kept.partners]
            flags[kept.rows] = np.frombuffer(zlib.decompress(skin.flags), dtype=np.bool_).reshape(
                -1, 2)[kept.partners]
            for part in parts:
                for added in part.state.skins:
                    if added.name == skin.name:
                        placed = part.rows.point.matches()
                        radii[placed.partners] = np.frombuffer(zlib.decompress(added.radii),
                            dtype=np.float32).reshape(-1, 2)[placed.rows]
                        flags[placed.partners] = np.frombuffer(zlib.decompress(added.flags),
                            dtype=np.bool_).reshape(-1, 2)[placed.rows]
            skins.append(recovery_custom.Skin(skin.name, zlib.compress(radii.tobytes(), 1),
                                              zlib.compress(flags.tobytes(), 1)))
        inverse = originals.point.inverse(source.counts.vertices)
        weight_rows: list[Integers] = []
        weight_groups: list[Integers] = []
        weight_values: list[NDArray[np.float32]] = []
        for state, mapping in [(source, inverse), *((part.state, part.rows.point) for part in parts)]:
            if (deform := state.weights) is not None:
                rows, groups, weights = (deform.vertices.unpack(), deform.groups.unpack(),
                                         deform.values.unpack())
                kept = mapping.matches_at(np.asarray(rows, dtype=np.int32))
                weight_rows.append(kept.partners)
                weight_groups.append(np.asarray(groups[kept.rows], dtype=np.int32))
                weight_values.append(np.asarray(weights[kept.rows], dtype=np.float32))
        weights = (None if len(weight_rows) == 0 else DeformWeights(
            Buffer.pack(np.concatenate(weight_rows)), Buffer.pack(np.concatenate(weight_groups)),
            Buffer.pack(np.concatenate(weight_values))))
        return cls(ElementCounts.of_snapshot(snapshot), Buffer.pack(snapshot.face_offsets[:-1]), tuple(layers), weights, (), (),
                   set(source.mode), source.uv_active, source.uv_flags, None,
                   strings=tuple(strings), skins=tuple(skins))

    def materialize(self) -> Mesh:
        """Restore core/numeric Mesh arrays; copy() also applies non-RNA custom layers."""
        assert self.fallback is None
        mesh = bpy.data.meshes.new('Topopatch restored mesh')
        try:
            loops = self.counts.corners
            mesh.vertices.add(self.counts.vertices)
            mesh.edges.add(self.counts.edges)
            mesh.loops.add(loops)
            mesh.polygons.add(self.counts.faces)
            names = {layer.name for layer in self.layers}
            # Allocation can create selection attributes with true defaults. Absence in
            # the captured Mesh means false, not the newly allocated domain's defaults.
            for attribute in list(mesh.attributes):
                if attribute.name not in names:
                    mesh.attributes.remove(attribute)
            starts = self.starts.unpack()
            mesh.polygons.foreach_set('loop_start', starts)
            mesh.polygons.foreach_set('loop_total', np.diff(np.append(starts, loops)))
            for layer in self.layers:
                attribute = mesh.attributes.get(layer.name)
                if attribute is None:
                    attribute = mesh.attributes.new(layer.name, layer.kind, layer.domain)
                write_attribute(attribute, layer.values)
            if self.uv_flags:
                mesh.uv_layers.active_index = self.uv_active
                for flags in self.uv_flags:
                    uv = mesh.uv_layers[flags.name]
                    uv.active_render, uv.active_clone = flags.render, flags.clone
            return mesh
        except BaseException:
            bpy.data.meshes.remove(mesh)
            raise

    def geometry(self) -> mesh_snapshot.Snapshot:
        """Expose owned core arrays without reconstructing Blender storage."""
        if self.fallback is not None:
            return mesh_snapshot.capture_direct(self.fallback, 0)
        layers = {layer.name: layer for layer in self.layers}
        vertices, edges, loops, faces = (self.counts.vertices, self.counts.edges,
                                         self.counts.corners, self.counts.faces)
        def integers(name: str, count: int) -> Integers:
            return (np.asarray(layers[name].values.unpack(), dtype=np.int32) if count else
                    np.empty(0, dtype=np.int32))
        positions = (np.asarray(layers['position'].values.unpack(), dtype=np.float32)
                     if vertices else np.empty(0, dtype=np.float32))
        flags = {name: (np.asarray(layers[name].values.unpack(), dtype=np.bool_) if name in layers
                        else np.zeros(count, dtype=np.bool_))
                 for suffix, count in (('vert', vertices), ('edge', edges), ('poly', faces))
                 for name in ('.select_'+suffix, '.hide_'+suffix)}
        return mesh_snapshot.Snapshot(0, positions.reshape(-1, 3),
            integers('.edge_verts', edges).reshape(-1, 2),
            np.append(np.asarray(self.starts.unpack(), dtype=np.int32), np.int32(loops)),
            integers('.corner_vert', loops), flags, integers('.corner_edge', loops))

    def subset(self, faces: Integers, positions: dict[int, Vector] | None = None) -> 'MeshState':
        """Select compatible original domains, optionally applying a prepared coordinate phase.

        Caller-provided rows must refer to this captured topology, not renumbered BMesh
        slots after replacement. Exceptional native schemas are never retained this way.
        """
        if self.fallback is not None:
            raise ValueError('Native fallback attributes cannot be subset as owned arrays')
        source = self.geometry()
        subset = Subset.capture(self.counts.vertices, self.counts.edges, source.face_offsets,
                                source.corner_vertices, source.corner_edges, faces)
        counts = ElementCounts(len(subset.vertices), len(subset.edges), len(subset.corners),
                               len(subset.faces))
        layers: list[Layer] = []
        for layer in self.layers:
            values = layer.values.unpack()
            size = self.counts.domain(layer.domain)
            if size:
                values = values.reshape(size, -1)[subset.domain(layer.domain)].reshape(-1)
            if layer.name in ('.edge_verts', '.corner_vert', '.corner_edge'):
                mapping = subset.edge_map if layer.name == '.corner_edge' else subset.vertex_map
                values = mapping.images(np.asarray(values, dtype=np.int32))
            elif layer.name == 'position' and positions:
                points = values.reshape(-1, 3).copy()
                for original, point in positions.items():
                    row = subset.vertex_map.get(original)
                    if row is not OUTSIDE:
                        points[row] = point.x, point.y, point.z
                values = points.reshape(-1)
            layers.append(Layer(layer.name, layer.kind, layer.domain, Buffer.pack(values)))
        weights = None
        if (deform := self.weights) is not None:
            groups, values = deform.groups.unpack(), deform.values.unpack()
            kept = subset.vertex_map.matches_at(np.asarray(deform.vertices.unpack(), dtype=np.int32))
            weights = DeformWeights(Buffer.pack(kept.partners), Buffer.pack(groups[kept.rows]),
                                    Buffer.pack(values[kept.rows]))
        shapes = tuple(ShapeLayer(shape.name,
                                  Buffer.pack(shape.positions.unpack().reshape(-1, 3)[subset.vertices]))
                       for shape in self.shapes)
        return MeshState(counts, Buffer.pack(subset.starts), tuple(layers), weights, shapes, (),
                         set(self.mode), self.uv_active, self.uv_flags, None,
                         strings=tuple(layer.gather(subset.domain(layer.domain))
                                       for layer in self.strings),
                         skins=tuple(layer.gather(subset.vertices) for layer in self.skins))

    def copy(self) -> BMesh:
        """Rebuild an independent working BMesh; keep failed imports away from the live mesh."""
        if self.fallback is not None:
            return self.fallback.copy()
        mesh = self.materialize()
        result: BMesh | None = None
        try:
            result = bmesh.new()
            result.from_mesh(mesh)
            for elements in (result.verts, result.edges, result.faces):
                elements.ensure_lookup_table()
                elements.index_update()
            if (stored := self.weights) is not None:
                deform = result.verts.layers.deform.verify()
                vertices, groups, weights = array('i'), array('i'), array('f')
                vertices.frombytes(stored.vertices.raw())
                groups.frombytes(stored.groups.raw())
                weights.frombytes(stored.values.raw())
                for vertex, group, weight in zip(vertices, groups, weights, strict=True):
                    result.verts[int(vertex)][deform][int(group)] = float(weight)
            for shape in self.shapes:
                layer = result.verts.layers.shape.get(shape.name)
                if layer is None:
                    layer = result.verts.layers.shape.new(shape.name)
                values = array('f')
                values.frombytes(shape.positions.raw())
                for i, vertex in enumerate(result.verts):
                    vertex[layer] = Vector(values[3*i:3*i+3])
            recovery_custom.apply(result, self.strings, self.skins)
            result.select_mode = set(self.mode)
            result.faces.active = (
                result.faces[self.active_face] if self.active_face is not None else None)
            add_history(result, self.history)
            return result
        except BaseException:
            if result is not None:
                result.free()
            raise
        finally:
            bpy.data.meshes.remove(mesh)

    def free(self) -> None:
        """Release this owner's payload; clones keep their immutable buffers alive."""
        if self.fallback is not None:
            self.fallback.free()
            self.fallback = None
        self.layers = ()
        self.weights = None
        self.shapes = ()
        self.strings, self.skins = (), ()
        self.starts = Buffer(b'', '<i4')

    def clone(self) -> 'MeshState':
        """Share immutable payload bytes; only exceptional native storage needs a deep copy."""
        return replace(self, mode=set(self.mode),
                       fallback=None if self.fallback is None else self.fallback.copy())

    @property
    def stored_bytes(self) -> int:
        """Stored payload bytes; Python metadata and an optional native fallback are excluded."""
        return (len(self.starts.data) + sum(len(layer.values.data) for layer in self.layers)
                + (0 if self.weights is None else self.weights.stored_bytes)
                + sum(len(shape.positions.data) for shape in self.shapes)
                + sum(len(layer.offsets)+len(layer.payload) for layer in self.strings)
                + sum(len(layer.radii)+len(layer.flags) for layer in self.skins))
