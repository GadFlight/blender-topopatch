# SPDX-License-Identifier: CC0-1.0
"""Lossless owned string and skin layers captured/applied only at native boundaries."""
from __future__ import annotations
from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING
import zlib
import numpy as np
from bmesh.types import BMesh, BMVert, BMEdge, BMFace, BMLoop, BMLayerCollection
from .batch_arrays import Integers, integer_list
from .batch_topology import Subset

if TYPE_CHECKING:
    from bpy.types import AttributeDomain
    from bmesh.types import BMVertSkin

type Element = BMVert | BMEdge | BMFace | BMLoop


@dataclass(frozen=True)
class Strings:
    """Compressed ragged bytes; preserve arbitrary bytes without UTF-8/RNA conversion."""
    name: str
    domain: 'AttributeDomain'
    offsets: bytes
    payload: bytes

    @classmethod
    def pack(cls, name: str, domain: 'AttributeDomain', values: list[bytes]) -> 'Strings':
        offsets = np.zeros(len(values)+1, dtype=np.int32)
        offsets[1:] = np.cumsum([len(value) for value in values], dtype=np.int32)
        return cls(name, domain, zlib.compress(offsets.tobytes(), 1),
                   zlib.compress(b''.join(values), 1))

    def rows(self, indices: Integers | None = None) -> list[bytes]:
        offsets = np.frombuffer(zlib.decompress(self.offsets), dtype=np.int32)
        payload = zlib.decompress(self.payload)
        if (len(offsets) == 0 or offsets.item(0) != 0 or offsets.item(-1) != len(payload)
                or np.any(np.less(np.diff(offsets), 0))):
            raise ValueError('String layer offsets do not match their payload')
        if indices is not None and (np.any(indices < 0) or np.any(indices >= len(offsets)-1)):
            raise ValueError('String layer subset is outside its captured domain')
        rows = range(len(offsets)-1) if indices is None else integer_list(indices)
        return [payload[offsets.item(i):offsets.item(i+1)] for i in rows]

    def gather(self, indices: Integers, defaults: int = 0) -> 'Strings':
        return Strings.pack(self.name, self.domain, self.rows(indices)+[b'']*defaults)


@dataclass(frozen=True)
class Skin:
    name: str
    radii: bytes
    flags: bytes

    @classmethod
    def pack(cls, name: str, values: 'Sequence[BMVertSkin]') -> 'Skin':
        radii = np.array([tuple(value.radius) for value in values], dtype=np.float32)
        flags = bytes(flag for value in values for flag in (value.use_root, value.use_loose))
        return cls(name, zlib.compress(radii.tobytes(), 1), zlib.compress(flags, 1))

    def gather(self, indices: Integers) -> 'Skin':
        radii = np.frombuffer(zlib.decompress(self.radii), dtype=np.float32).reshape(-1, 2)
        flags = np.frombuffer(zlib.decompress(self.flags), dtype=np.uint8).reshape(-1, 2)
        return Skin(self.name, zlib.compress(radii[indices].tobytes(), 1),
                    zlib.compress(flags[indices].tobytes(), 1))


@dataclass(frozen=True)
class StringDomain:
    """One mesh domain's string layers and a function listing its elements in row order."""
    domain: AttributeDomain
    layers: BMLayerCollection[bytes]
    elements: Callable[[], Sequence[Element]]


def domains(source: BMesh) -> Iterator[StringDomain]:
    yield StringDomain('POINT', source.verts.layers.string, lambda: list(source.verts))
    yield StringDomain('EDGE', source.edges.layers.string, lambda: list(source.edges))
    yield StringDomain('FACE', source.faces.layers.string, lambda: list(source.faces))
    yield StringDomain('CORNER', source.loops.layers.string,
                       lambda: [v for f in source.faces for v in f.loops])


@dataclass(frozen=True)
class CustomLayers:
    """A mesh's string layers and skin layers, captured as owned payloads."""
    strings: tuple[Strings, ...]
    skins: tuple[Skin, ...]


def capture(source: BMesh, subset: Subset | None = None, *, capture_skin: bool = True
            ) -> CustomLayers:
    """Read exposed custom data without retaining native handles or another source copy."""
    strings: list[Strings] = []
    def elements(domain: AttributeDomain, build: Callable[[], Sequence[Element]]) -> Sequence[Element]:
        if subset is None:
            return build()
        if domain == 'POINT':
            source.verts.ensure_lookup_table()
            return [source.verts[i] for i in integer_list(subset.vertices)]
        if domain == 'EDGE':
            source.edges.ensure_lookup_table()
            return [source.edges[i] for i in integer_list(subset.edges)]
        source.faces.ensure_lookup_table()
        faces = [source.faces[i] for i in integer_list(subset.faces)]
        return [c for f in faces for c in f.loops] if domain == 'CORNER' else faces
    for found in domains(source):
        if len(found.layers.values()) > 0:
            selected = elements(found.domain, found.elements)
            strings.extend(Strings.pack(name, found.domain, [v[layer] for v in selected])
                           for name, layer in found.layers.items())
    skin_layers = source.verts.layers.skin.items() if capture_skin else []
    skins: tuple[Skin, ...] = ()
    if len(skin_layers) > 0:
        source.verts.ensure_lookup_table()
        vertices = (list(source.verts) if subset is None else
                    [source.verts[i] for i in integer_list(subset.vertices)])
        skins = tuple(Skin.pack(name, [v[layer] for v in vertices]) for name, layer in skin_layers)
    return CustomLayers(tuple(strings), skins)


def apply(target: BMesh, strings: tuple[Strings, ...], skins: tuple[Skin, ...]) -> None:
    """Restore non-RNA payloads on an independent working mesh before publication."""
    for found in domains(target):
        for stored in strings:
            if stored.domain == found.domain:
                layer = found.layers.get(stored.name)
                if layer is None:
                    layer = found.layers.new(stored.name)
                # Layer allocation can invalidate element wrappers; acquire them afterward.
                for element, value in zip(found.elements(), stored.rows(), strict=True):
                    element[layer] = value
    for stored in skins:
        layer = target.verts.layers.skin.get(stored.name)
        if layer is None:
            layer = target.verts.layers.skin.new(stored.name)
        radii = np.frombuffer(zlib.decompress(stored.radii), dtype=np.float32).reshape(-1, 2)
        flags = zlib.decompress(stored.flags)
        if len(radii) != len(target.verts) or len(flags) != 2*len(target.verts):
            raise ValueError('Skin layer rows do not match the restored vertex domain')
        for i, vertex in enumerate(target.verts):
            value = vertex[layer]
            value.radius = radii.item(i, 0), radii.item(i, 1)
            value.use_root, value.use_loose = bool(flags[2*i]), bool(flags[2*i+1])
