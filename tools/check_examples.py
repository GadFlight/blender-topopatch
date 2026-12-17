# SPDX-License-Identifier: CC0-1.0
"""Exercise the generated examples using a locally built CPython engine."""
from __future__ import annotations

import argparse
from array import array
from importlib.machinery import ExtensionFileLoader
from importlib.util import module_from_spec, spec_from_loader
from pathlib import Path
import sys
from typing import Protocol, runtime_checkable

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from examples.topologies import Mesh, crowded_band


@runtime_checkable
class ExampleEngine(Protocol):
    def MeshInput(self, positions: memoryview[float], edges: memoryview[int], offsets: array[int],
                  corners: array[int], corner_edges: array[int]) -> object: ...
    def mesh_reflection_maps(self, mesh: object, masks: tuple[int, ...], tolerance: float,
                             seconds: None) -> list[bytes | None]: ...


def upload(engine: ExampleEngine, mesh: Mesh) -> object:
    values = array('f', (c for point in mesh.points for c in point))
    positions = memoryview(values).cast('B').cast('f', shape=(len(mesh.points), 3))
    edges: dict[tuple[int, int], int] = {}
    offsets = array('i', [0])
    corners = array('i')
    corner_edges = array('i')
    for face in mesh.faces:
        for a, b in zip(face, face[1:] + face[:1], strict=True):
            corners.append(a)
            corner_edges.append(edges.setdefault((min(a, b), max(a, b)), len(edges)))
        offsets.append(len(corners))
    indices = array('i', (v for edge in edges for v in edge))
    pairs = memoryview(indices).cast('B').cast('i', shape=(len(edges), 2))
    return engine.MeshInput(positions, pairs, offsets, corners, corner_edges)


def check(engine: ExampleEngine) -> None:
    band = upload(engine, crowded_band())
    maps = engine.mesh_reflection_maps(band, (1, 2), 1e-5, None)
    for mapping, offset in zip(maps, (4, 0), strict=True):
        assert mapping is not None
        expected = [row*8 + (offset-i)%8 for row in range(6) for i in range(8)]
        assert list(array('i', mapping)) == expected


class Arguments(argparse.Namespace):
    engine: Path = Path()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    _ = parser.add_argument('--engine', required=True, type=Path)
    args = parser.parse_args(namespace=Arguments())
    loader = ExtensionFileLoader('_analysis', str(args.engine.resolve(strict=True)))
    spec = spec_from_loader('_analysis', loader)
    assert spec is not None
    engine = module_from_spec(spec)
    loader.exec_module(engine)
    if not isinstance(engine, ExampleEngine):
        raise TypeError('Engine is missing example geometry functions')
    check(engine)
    print('Passed packed mesh upload and both mirrored band maps')
