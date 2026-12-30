# SPDX-License-Identifier: CC0-1.0
"""Canonical exposed BMesh custom-data values for successful-state cache identity."""
from array import array
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from hashlib import blake2b
import json
from typing import TYPE_CHECKING, Protocol
import bpy
import bmesh
import numpy as np
from bmesh.types import BMDeformVert, BMLayerCollection, BMLayerItem, BMLoopUV, BMesh
from bpy.types import (BoolAttribute, Float2Attribute, FloatAttribute, FloatVectorAttribute,
                       Int2Attribute, IntAttribute, Mesh, Object, Context, Operator,
                       ByteIntAttribute, Short2Attribute, QuaternionAttribute, Float4x4Attribute,
                       Float4Attribute)
from mathutils import Vector
from .analysis_engine import current_engine, using_native
from .batch_arrays import BlenderInt
from .development import Json
from numpy.typing import NDArray


def boolean_values(mesh: Mesh, name: str, size: int) -> NDArray[np.bool_]:
    """Absent built-in boolean attributes have Blender's false default."""
    values = np.zeros(size, dtype=np.bool_)
    attribute = mesh.attributes.get(name)
    if attribute is not None:
        assert isinstance(attribute, BoolAttribute) and len(attribute.data) == size
        attribute.data.foreach_get('value', values)
    return values


def face_sizes(starts: NDArray[np.intc], corners: int) -> NDArray[np.intc]:
    """Corner count per face from `MeshPolygon.loop_start`, equal to `loop_total`."""
    sizes = np.empty(len(starts), dtype=BlenderInt)
    sizes[:-1] = starts[1:]-starts[:-1]
    if len(starts) > 0:
        sizes[-1] = corners-starts[-1]
    return sizes


# These Mesh attributes also encode intrinsic BMesh fields rather than named layers.
INTRINSIC_NAMES = frozenset(('position', '.edge_verts', '.corner_vert', '.corner_edge',
    'material_index', '.select_vert', '.select_edge', '.select_poly', '.hide_vert',
    '.hide_edge', '.hide_poly', 'uv_seam', 'sharp_edge', 'sharp_face'))


if TYPE_CHECKING:
    from bmesh.types import BMVertSkin


class GeometryArrays(Protocol):
    """The arrays a mesh snapshot already read from the acquisition Mesh."""
    @property
    def positions(self) -> NDArray[np.float32]: ...
    @property
    def edges(self) -> NDArray[np.int32]: ...
    @property
    def face_offsets(self) -> NDArray[np.int32]: ...
    @property
    def corner_vertices(self) -> NDArray[np.int32]: ...
    @property
    def flags(self) -> Mapping[str, NDArray[np.bool_]]: ...


class Layered(Protocol):
    """A BMesh element indexed by a layer handle; the value type follows the handle.

    The native layer types are not subscriptable at runtime, so these annotations stay strings.
    """
    def __getitem__[T](self, key: 'BMLayerItem[T]', /) -> T: ...


class IdentityDigest(Protocol):
    """An incremental 32-byte hash."""
    def update(self, data: bytes, /) -> None: ...
    def digest(self) -> bytes: ...


def digest_of(data: bytes = b'') -> IdentityDigest:
    """The identity hash: cache identity, not security, so the fastest available function.

    A fresh fingerprint hashes tens of megabytes of geometry and UV arrays. The engine's
    BLAKE3 hashes large buffers on several threads. The fallback's BLAKE2b measured six
    times faster than SHA-256 (20 ms against 116 ms for 25 MB). The two give different
    digests, so a cache filled by one engine is not reused by the other.
    """
    engine = current_engine() if using_native() else None
    if engine is not None:
        return engine.Digest(data)
    return blake2b(data, digest_size=32)


class UnsupportedCacheData(TypeError):
    """Mesh data the result cache cannot represent; recovery then runs without the cache."""


def value(data: object) -> Json:
    """Serialize one layer value; the cases are the return types of BPy_BMLayerItem_GetItem."""
    if data is None or isinstance(data, (str, bool, int, float)):
        return data
    if isinstance(data, bytes):
        return data.hex()
    if isinstance(data, Vector):
        return list(data)
    if isinstance(data, BMLoopUV):
        return [list(data.uv), data.pin_uv]
    if isinstance(data, BMDeformVert):
        return [[group, weight] for group, weight in sorted(data.items())]
    raise UnsupportedCacheData(f'Unsupported cache attribute value: {type(data).__name__}')


type Kinds = list[tuple[str, BMLayerCollection[object]]]


def domains(bm: BMesh) -> 'list[tuple[str, Callable[[], Sequence[Layered]], Kinds]]':
    """Every layer collection Blender exposes per domain, with a deferred element list.

    Skin layers are hashed separately by `attributes`, through their typed collection.
    Element lists are built only for a domain that has at least one layer: on a large mesh
    the corner list alone is four wrapper objects per face, paid on every execution.
    """
    vert, edge, face, loop = bm.verts.layers, bm.edges.layers, bm.faces.layers, bm.loops.layers
    return [
        ('VERT', lambda: list(bm.verts), [('bool', vert.bool), ('color', vert.color),
                                          ('deform', vert.deform), ('float', vert.float),
                                          ('float_color', vert.float_color),
                                          ('float_vector', vert.float_vector), ('int', vert.int),
                                          ('shape', vert.shape), ('string', vert.string)]),
        ('EDGE', lambda: list(bm.edges), [('bool', edge.bool), ('color', edge.color),
                                          ('float', edge.float), ('float_color', edge.float_color),
                                          ('float_vector', edge.float_vector), ('int', edge.int),
                                          ('string', edge.string)]),
        ('FACE', lambda: list(bm.faces), [('bool', face.bool), ('color', face.color),
                                          ('float', face.float), ('float_color', face.float_color),
                                          ('float_vector', face.float_vector), ('int', face.int),
                                          ('string', face.string)]),
        ('CORNER', lambda: [corner for f in bm.faces for corner in f.loops], [
            ('bool', loop.bool), ('color', loop.color), ('float', loop.float),
            ('float_color', loop.float_color), ('float_vector', loop.float_vector),
            ('int', loop.int), ('string', loop.string), ('uv', loop.uv)])]


def encoded(kind: str, values: list[object]) -> bytes:
    """Exact bytes for one layer's values, byte-equal to `bulk_layer` for the kinds it reads.

    The caller has already hashed the domain, kind and name, so the bytes carry no type tag.
    Numeric kinds pack as the C storage types (float32, int32, one byte per bool); strings
    keep the JSON form. Deform weights pack as three parallel arrays (vertex, group, weight),
    which measured 19 ms against 204 ms for JSON on 400k vertices with three weighted ones.
    """
    if kind in ('float_vector', 'color', 'float_color', 'shape'):
        vectors = [item for item in values if isinstance(item, Vector)]
        assert len(vectors) == len(values)
        return array('f', (x for item in vectors for x in item)).tobytes()
    if kind == 'float':
        floats = [item for item in values if isinstance(item, float)]
        assert len(floats) == len(values)
        return array('f', floats).tobytes()
    if kind == 'int':
        integers = [item for item in values if isinstance(item, int)]
        assert len(integers) == len(values)
        return array('i', integers).tobytes()
    if kind == 'bool':
        booleans = [item for item in values if isinstance(item, bool)]
        assert len(booleans) == len(values)
        return bytes(booleans)
    if kind == 'uv':
        corners = [item for item in values if isinstance(item, BMLoopUV)]
        assert len(corners) == len(values)
        return (array('f', (x for item in corners for x in item.uv)).tobytes()
                + bytes(item.pin_uv for item in corners))
    if kind == 'deform':
        rows, groups, weights = array('i'), array('i'), array('f')
        for index, item in enumerate(values):
            assert isinstance(item, BMDeformVert)
            if len(item) > 0:
                for group, weight in sorted(item.items()):
                    rows.append(index)
                    groups.append(group)
                    weights.append(weight)
        return rows.tobytes() + groups.tobytes() + weights.tobytes()
    return json.dumps([value(item) for item in values], separators=(',', ':')).encode()


def skin_encoded(values: 'list[BMVertSkin]') -> bytes:
    return json.dumps([[list(item.radius), item.use_root, item.use_loose] for item in values],
                      separators=(',', ':')).encode()


def intrinsic_collision(bm: BMesh) -> bool:
    """Any custom layer with an intrinsic name makes the conversion route ambiguous.

    Inspect schemas only, across every type/domain: Blender can expose a custom
    `position` layer as Mesh coordinates rather than bm.co. Never synchronize that input.
    """
    return intrinsic_refusal(bm) is not None


def intrinsic_refusal(bm: BMesh) -> str | None:
    names = sorted({name for _, _, kinds in domains(bm) for _, layers in kinds
                    for name, _ in layers.items() if name in INTRINSIC_NAMES}
                   | {name for name, _ in bm.verts.layers.skin.items() if name in INTRINSIC_NAMES})
    if len(names) == 0:
        return None
    return ('Custom layer '+', '.join(repr(name) for name in names)
            + ' conflicts with Blender built-in mesh fields. Rename the custom layer in the '
            + 'tool that created it before using Topopatch; Blender cannot preserve this name '
            + 'safely in Undo.')


def editable_schema_poll(operator: type[Operator], context: Context) -> bool:
    """Decline before execution/Undo capture, including other meshes in the edit session."""
    if context.mode != 'EDIT_MESH' or context.active_object is None:
        return False
    for obj in context.objects_in_mode_unique_data:
        if isinstance(obj.data, Mesh):
            reason = intrinsic_refusal(bmesh.from_edit_mesh(obj.data))
            if reason is not None:
                operator.poll_message_set(reason)
                return False
    return True


def sync_edit_mesh(obj: Object, mesh: Mesh, bm: BMesh) -> bool:
    """Load the edit mesh into the mesh's arrays, so that bulk reads see the BMesh.

    `Object.update_from_editmode` runs Blender's own BMesh-to-Mesh conversion in C without
    leaving Edit Mode, freeing the BMesh or pushing an undo step; it only tags the object
    for geometry recalculation. It fails gracefully outside Edit Mode and refuses meshes
    beyond Blender's vertex limit, and the counts are compared in case it did.
    """
    return (not intrinsic_collision(bm) and obj.update_from_editmode()
            and len(mesh.vertices) == len(bm.verts)
            and len(mesh.edges) == len(bm.edges) and len(mesh.polygons) == len(bm.faces))


def coordinates(mesh: Mesh) -> array[float]:
    """Every vertex coordinate as float32, read in bulk from synced mesh arrays."""
    buffer = np.empty(len(mesh.vertices) * 3, dtype=np.float32)
    mesh.vertices.foreach_get('co', buffer)
    result = array('f')
    result.frombytes(buffer.tobytes())
    return result


def attributes(bm: BMesh, mesh: Mesh | None = None) -> bytes:
    """Hash schemas and values without copying or altering the source mesh.

    An owned Mesh enables exact bulk encodings for supported numeric/UV layers.
    Exposed layers keep the BMesh reference when no owned Mesh is supplied. Hidden
    numeric layers require a temporary conversion in that case. Refused intrinsic-name
    collisions must never be converted, even for diagnostic identity comparisons.
    """
    digest = digest_of()
    for domain, build, kinds in domains(bm):
        elements: Sequence[Layered] | None = None
        for kind, collection in kinds:
            layers = collection.items()
            if len(layers) == 0:
                continue
            for name, layer in layers:
                digest.update(json.dumps([domain, kind, name], separators=(',', ':')).encode())
                packed = None if mesh is None else bulk_layer(mesh, domain, kind, name)
                if packed is None:
                    if elements is None:
                        elements = build()
                    packed = encoded(kind, [element[layer] for element in elements])
                digest.update(packed)
    skins = bm.verts.layers.skin.items()
    if len(skins) > 0:
        vertices = list(bm.verts)
        for name, layer in skins:
            digest.update(json.dumps(['VERT', 'skin', name], separators=(',', ':')).encode())
            try:
                packed = skin_encoded([vertex[layer] for vertex in vertices])
            except RuntimeError as error:
                # Modern skin is a compatibility view over numeric attributes. Its
                # wrapper refuses a radius-only schema even though absent boolean
                # attributes mean false. Keep that valid schema distinguishable from
                # explicitly stored false flags; the bool domain was hashed above.
                if (name != 'skin_modifier_radius'
                        or str(error) != 'skin layer has no associated root/loose layer.'):
                    raise
                root = bm.verts.layers.bool.get('skin_modifier_root')
                loose = bm.verts.layers.bool.get('skin_modifier_loose')
                packed = json.dumps([[list(vertex[layer].radius),
                    vertex[root] if root is not None else False,
                    vertex[loose] if loose is not None else False] for vertex in vertices],
                    separators=(',', ':')).encode()
            digest.update(packed)
    owned = None
    try:
        if mesh is None and not intrinsic_collision(bm):
            owned = bpy.data.meshes.new('Topopatch attribute identity')
            bm.to_mesh(owned)
            mesh = owned
        if mesh is not None:
            for attribute in mesh.attributes:
                if not isinstance(attribute, (ByteIntAttribute, Short2Attribute,
                                              QuaternionAttribute, Float4x4Attribute,
                                              Float4Attribute)):
                    continue
                width = (1 if isinstance(attribute, ByteIntAttribute) else
                         2 if isinstance(attribute, Short2Attribute) else
                         4 if isinstance(attribute, (QuaternionAttribute, Float4Attribute))
                         else 16)
                dtype = (np.int32 if isinstance(attribute, (ByteIntAttribute, Short2Attribute))
                         else np.float32)
                values = np.empty(len(attribute.data)*width, dtype=dtype)
                if isinstance(attribute, Float4Attribute):
                    attribute.data.foreach_get('vector', values)
                else:
                    attribute.data.foreach_get('value', values)
                digest.update(json.dumps([attribute.domain, attribute.data_type, attribute.name],
                                         separators=(',', ':')).encode())
                digest.update(values.tobytes())
        return digest.digest()
    finally:
        if owned is not None:
            bpy.data.meshes.remove(owned)


def bulk_layer(mesh: Mesh, domain: str, kind: str, name: str) -> bytes | None:
    """Bulk read of a supported layer, byte-equal to `encoded`; None retains the BMesh reference."""
    # These names also encode intrinsic BMesh fields. A custom BMesh layer can have
    # the same name; Mesh conversion is not proof it refers to that custom layer.
    if name in INTRINSIC_NAMES:
        return None
    attribute = mesh.attributes.get(name)
    mesh_domain = 'POINT' if domain == 'VERT' else domain
    if (attribute is None and kind == 'bool' and domain == 'CORNER'
            and name.startswith('.pn.') and mesh.uv_layers.get(name[4:]) is not None):
        # Mesh conversion omits all-false UV pin storage. The BMesh schema is still
        # hashed by attributes(); only its values use Blender's absent-layer default.
        return bytes(len(mesh.loops))
    if attribute is None or attribute.domain != mesh_domain:
        return None
    if kind == 'float' and isinstance(attribute, FloatAttribute):
        scalars = np.empty(len(attribute.data), dtype=np.float32)
        attribute.data.foreach_get('value', scalars)
        return scalars.tobytes()
    if kind == 'int' and isinstance(attribute, IntAttribute):
        integers = np.empty(len(attribute.data), dtype=BlenderInt)
        attribute.data.foreach_get('value', integers)
        return integers.tobytes()
    if kind == 'bool' and isinstance(attribute, BoolAttribute):
        return boolean_values(mesh, name, len(attribute.data)).tobytes()
    if kind == 'float_vector' and isinstance(attribute, FloatVectorAttribute):
        values = np.empty(len(attribute.data) * 3, dtype=np.float32)
        attribute.data.foreach_get('vector', values)
        return values.tobytes()
    if kind == 'uv' and isinstance(attribute, Float2Attribute):
        size = len(attribute.data)
        values = np.empty(size * 2, dtype=np.float32)
        attribute.data.foreach_get('vector', values)
        # Blender's BKE_uv_map_pin_name_get uses the .pn. companion boolean layer.
        pins = boolean_values(mesh, '.pn.' + name, size)
        return values.tobytes() + pins.tobytes()
    return None


def owned_geometry(mesh: Mesh, snapshot: GeometryArrays | None = None) -> bytes:
    """Legacy geometry digest from raw storage, preserving field order and defaults.

    A snapshot read from this same Mesh supplies the arrays it already holds, with the
    same bytes, so they are not fetched from Blender twice.
    """
    assert not mesh.is_editmode
    digest = digest_of()
    if snapshot is not None:
        digest.update(snapshot.positions.tobytes())
        digest.update(snapshot.edges.tobytes())
        starts: NDArray[np.intc] = snapshot.face_offsets[:-1]
    else:
        floats = np.empty(len(mesh.vertices) * 3, dtype=np.float32)
        position = mesh.attributes.get('position')
        if len(floats) > 0:
            assert isinstance(position, FloatVectorAttribute)
            position.data.foreach_get('vector', floats)
        digest.update(floats.tobytes())
        edges = np.empty(len(mesh.edges) * 2, dtype=BlenderInt)
        endpoints = mesh.attributes.get('.edge_verts')
        if len(edges) > 0:
            assert isinstance(endpoints, Int2Attribute)
            endpoints.data.foreach_get('value', edges)
        digest.update(edges.tobytes())
        starts = np.empty(len(mesh.polygons), dtype=BlenderInt)
        mesh.polygons.foreach_get('loop_start', starts)
    digest.update(starts.tobytes())
    # `loop_total` is computed per face, so reading it is slow. Faces are stored as
    # offsets: each total is the gap to the next start, or to the corner count.
    digest.update(face_sizes(starts, len(mesh.loops)).tobytes())
    ints = np.zeros(len(mesh.polygons), dtype=BlenderInt)
    materials = mesh.attributes.get('material_index')
    if materials is not None:
        assert isinstance(materials, IntAttribute) and len(materials.data) == len(ints)
        materials.data.foreach_get('value', ints)
    digest.update(ints.tobytes())
    if snapshot is not None:
        digest.update(snapshot.corner_vertices.tobytes())
    else:
        corners = np.empty(len(mesh.loops), dtype=BlenderInt)
        corner = mesh.attributes.get('.corner_vert')
        if len(corners) > 0:
            assert isinstance(corner, IntAttribute)
            corner.data.foreach_get('value', corners)
        digest.update(corners.tobytes())
    for name, size in (('.select_vert', len(mesh.vertices)), ('.hide_vert', len(mesh.vertices)),
                       ('.select_edge', len(mesh.edges)), ('.hide_edge', len(mesh.edges)),
                       ('uv_seam', len(mesh.edges)), ('sharp_edge', len(mesh.edges)),
                       ('.select_poly', len(mesh.polygons)), ('.hide_poly', len(mesh.polygons))):
        held = None if snapshot is None else snapshot.flags.get(name)
        digest.update((boolean_values(mesh, name, size) if held is None else held).tobytes())
    digest.update((~boolean_values(mesh, 'sharp_face', len(mesh.polygons))).tobytes())
    return digest.digest()


@dataclass(frozen=True, slots=True)
class Identity:
    """Digests of a mesh's geometry and of its complete custom data."""
    geometry: bytes
    attributes: bytes


def complete(_mesh: Mesh, bm: BMesh, *,
             capture: Callable[[Mesh], GeometryArrays | None] | None = None) -> Identity:
    """Geometry and complete custom-data identity from one coherent temporary BMesh export.

    Unsupported native layers retain their original BMesh encoding. No layer is omitted
    because it has no bulk representation. The caller must hold this input phase unchanged.
    An optional synchronous reader may extract planning arrays from the same owned Mesh;
    it must not retain that Blender handle, which is freed even if the reader fails. A
    snapshot it returns also supplies the geometry digest's arrays.
    """
    owned = bpy.data.meshes.new('Topopatch acquisition')
    try:
        bm.to_mesh(owned)
        snapshot = None if capture is None else capture(owned)
        return Identity(owned_geometry(owned, snapshot), attributes(bm, owned))
    finally:
        bpy.data.meshes.remove(owned)
