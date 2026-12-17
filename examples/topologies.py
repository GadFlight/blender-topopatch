# SPDX-License-Identifier: CC0-1.0
"""Generate small topology examples as Wavefront OBJ for inspection in a mesh editor."""
import argparse
from dataclasses import dataclass
from math import cos, sin, tau
from pathlib import Path


@dataclass(frozen=True)
class Mesh:
    points: tuple[tuple[float, float, float], ...]
    faces: tuple[tuple[int, ...], ...]

    slots: tuple[int, ...] = ()

    def obj(self) -> str:
        vertices = [f'v {x:.9g} {y:.9g} {z:.9g}' for x, y, z in self.points]
        polygons: list[str] = []
        for i, face in enumerate(self.faces):
            if self.slots and (i == 0 or self.slots[i] != self.slots[i-1]):
                polygons.append(f'g material_{self.slots[i]}')
            polygons.append('f ' + ' '.join(str(v + 1) for v in face))
        return '\n'.join(vertices + polygons) + '\n'


def band(heights: tuple[float, ...]) -> Mesh:
    sides = 8
    points = tuple((cos(tau * i / sides), sin(tau * i / sides), z)
                   for z in heights for i in range(sides))
    faces = tuple((row*sides+i, row*sides+(i+1)%sides,
                   (row+1)*sides+(i+1)%sides, (row+1)*sides+i)
                  for row in range(len(heights)-1) for i in range(sides))
    return Mesh(points, faces)


def crowded_band() -> Mesh:
    """Two fixed octagonal rims with interior rows crowded toward the bottom."""
    return band((0., .04, .2, 1., 2., 4.))


def material_seams() -> Mesh:
    """One ring of quads with two material seams connecting its rims."""
    mesh = band((0., 2.))
    return Mesh(mesh.points, mesh.faces, (0, 0, 0, 0, 1, 1, 1, 1))


def crossed_quad() -> Mesh:
    """A square whose face visits opposite corners consecutively."""
    return Mesh(((0., 0., 0.), (1., 0., 0.), (1., 1., 0.), (0., 1., 0.)),
                ((0, 2, 1, 3),))


def concave_cap() -> Mesh:
    """A flat five-sided cap with a single inward corner."""
    return Mesh(((0., 0., 0.), (2., 0., 0.), (2., 2., 0.), (1., .75, 0.), (0., 2., 0.)),
                ((0, 1, 2, 3, 4),))


def rounded_quad(offset: float = 2.**24) -> Mesh:
    """Y coordinates half a unit apart round together at mesh precision."""
    return Mesh(((0., offset, 0.), (1., offset, 0.), (1., offset+.5, 1.), (0., offset+.5, 1.)),
                ((0, 1, 2, 3),))


def curled_strip(height: float = -.25) -> Mesh:
    """Three quads folded back along X. The last face crosses the first below Z=0."""
    profile = ((0., 0.), (2., 0.), (2., 1.), (.25, height))
    points = tuple((x, y, z) for x, z in profile for y in (-.5, .5))
    faces = tuple((2*i, 2*i+2, 2*i+3, 2*i+1) for i in range(3))
    return Mesh(points, faces)


CASES = {'crowded-band': crowded_band, 'crossed-quad': crossed_quad, 'concave-cap': concave_cap,
         'material-seams': material_seams, 'rounded-quad': rounded_quad, 'curled-strip': curled_strip}


class Arguments(argparse.Namespace):
    case: str = ''
    output: Path = Path()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    _ = parser.add_argument('case', choices=CASES)
    _ = parser.add_argument('output', type=Path)
    args = parser.parse_args(namespace=Arguments())
    _ = args.output.write_text(CASES[args.case]().obj(), encoding='ascii')
