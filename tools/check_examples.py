"""Exercise the generated examples using a locally built CPython engine."""
from __future__ import annotations

import argparse
from array import array
from importlib.machinery import ExtensionFileLoader
from importlib.util import module_from_spec, spec_from_loader
from math import isclose
from pathlib import Path
import sys
from typing import Protocol, runtime_checkable

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from examples.topologies import Mesh, concave_cap, crossed_quad, crowded_band, rounded_quad


@runtime_checkable
class ExampleEngine(Protocol):
    def intrinsic_faces(self, points: memoryview[float], offsets: array[int], seconds: None) -> list[int]: ...
    def reflection_maps(self, points: tuple[tuple[float, float, float], ...],
                        faces: tuple[tuple[int, ...], ...], masks: list[int],
                        tolerance: float, seconds: None) -> list[list[int]] | None: ...
    def checked_faces(self, points: tuple[tuple[float, float, float], ...], faces: tuple[tuple[int, ...], ...],
                      normal: tuple[float, float, float], seconds: None) -> tuple[bool, list[list[int]] | None]: ...
    def minimum_quads(self, ring: tuple[tuple[float, float, float], ...],
                      normal: tuple[float, float, float], seconds: None) -> list[list[int]] | None: ...
    def tessellate(self, positions: memoryview[float], offsets: array[int],
                   corners: array[int]) -> tuple[bytes, bytes]: ...


def positions(mesh: Mesh) -> memoryview[float]:
    values = array('f', (c for point in mesh.points for c in point))
    return memoryview(values).cast('B').cast('f', shape=(len(mesh.points), 3))


def check(engine: ExampleEngine) -> None:
    quad = crossed_quad()
    crossed = Mesh(tuple(quad.points[i] for i in quad.faces[0]), quad.faces)
    assert engine.intrinsic_faces(positions(crossed), array('i', [0, 4]), None) == [0]
    assert engine.intrinsic_faces(positions(quad), array('i', [0, 4]), None) == []
    band = crowded_band()
    maps = engine.reflection_maps(band.points, band.faces, [1], 1e-5, None)
    assert maps is not None and len(maps) == 1
    assert maps[0] == [row*8 + (4-i)%8 for row in range(6) for i in range(8)]
    normal = (0., 0., 1.)
    local = rounded_quad(0.)
    far = rounded_quad()
    assert engine.checked_faces(local.points, local.faces, normal, None) == (True, [[0, 1, 2, 3]])
    assert engine.checked_faces(far.points, far.faces, normal, None) == (True, None)
    cap = concave_cap()
    assert engine.minimum_quads(cap.points, normal, None) is None
    assert engine.minimum_quads(quad.points, normal, None) is not None
    triangles, owners = engine.tessellate(positions(cap), array('i', [0, 5]),
                                          array('i', cap.faces[0]))
    indices = array('i', triangles)
    assert list(array('i', owners)) == [0, 0, 0] and len(indices) == 9
    area = 0.
    for i in range(0, len(indices), 3):
        a, b, c = (cap.points[j] for j in indices[i:i+3])
        cross = (b[0]-a[0])*(c[1]-a[1]) - (b[1]-a[1])*(c[0]-a[0])
        assert cross > 0
        area += cross / 2
    assert isclose(area, 2.75)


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
    print('Passed crossed quad, mirrored band, mesh precision, fixed-rim parity and concave cap')
