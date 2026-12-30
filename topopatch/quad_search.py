# SPDX-License-Identifier: CC0-1.0
"""Local quad connectivity moves and shared shape/flow preferences.

Edge rotations replace the shared diagonal of a six-sided two-quad region. Every
candidate retains the patch boundary and vertex count. Geometry is fitted by the
experiment harness, so this module has no Blender dependency.
"""
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from math import sqrt
from .adaptive_topology import Patch, Quad

type Edge = tuple[int, int]


def edge_key(a: int, b: int) -> Edge:
    return min(a, b), max(a, b)


@dataclass(frozen=True)
class Rotation:
    faces: tuple[int, int]
    removed: Edge
    inserted: Edge
    quads: tuple[Quad, Quad]


def rotations(patch: Patch, *, check: Callable[[], None] = lambda: None) -> Iterator[Rotation]:
    incident: dict[Edge, list[int]] = {}
    for index, face in enumerate(patch.faces):
        if index % 256 == 0:
            check()
        for a, b in zip(face, face[1:]+face[:1]):
            incident.setdefault(edge_key(a, b), []).append(index)
    for edge, indices in incident.items():
        check()
        if len(indices) != 2:
            continue
        first, second = indices
        boundary: dict[int, int] = {}
        for index in indices:
            face = patch.faces[index]
            for a, b in zip(face, face[1:]+face[:1]):
                if edge_key(a, b) != edge:
                    boundary[a] = b
        if len(boundary) != 6:
            continue
        cycle = [min(boundary)]
        for _ in range(5):
            following = boundary.get(cycle[-1])
            if following is None:
                break
            cycle.append(following)
        if len(set(cycle)) != 6 or boundary.get(cycle[-1]) != cycle[0]:
            continue
        for offset in range(3):
            a, b, c, d, e, f = cycle[offset:]+cycle[:offset]
            diagonal = edge_key(a, d)
            if diagonal in incident:
                continue
            yield Rotation((first, second), edge, diagonal, ((a, b, c, d), (d, e, f, a)))


def apply(patch: Patch, edits: tuple[Rotation, ...]) -> Patch | None:
    touched: set[int] = set()
    faces = list(patch.faces)
    for edit in edits:
        if any(index in touched for index in edit.faces):
            return None
        touched.update(edit.faces)
        for index, face in zip(edit.faces, edit.quads, strict=True):
            faces[index] = face
    return Patch(patch.boundary, patch.points, tuple(faces))


@dataclass(frozen=True)
class Shape:
    mean: float
    worst: float


def shape(patch: Patch) -> Shape:
    """Area-weighted corner condition: one for a square, large for slivers or shear."""
    weighted = area_sum = 0.0
    worst = 1.0
    for cell in cell_shapes(patch):
        weighted += cell.area*cell.condition
        area_sum += cell.area
        worst = max(worst, cell.condition)
    return Shape(weighted/area_sum if area_sum > 0 else worst, worst)


@dataclass(frozen=True, slots=True)
class CellShape:
    """One face's worst corner condition and mean corner area (native `explore::FaceShape`)."""
    condition: float
    area: float


def cell_shapes(patch: Patch) -> Iterator[CellShape]:
    points = patch.points
    for face in patch.faces:
        condition = 1.
        area = 0.0
        size = len(face)
        corners = [points[v] for v in face]
        edges = [(x-a,y-b,z-c) for (a,b,c),(x,y,z) in zip(corners,corners[1:]+corners[:1])]
        lengths = [sum((x*x,y*y,z*z)) for x,y,z in edges]
        for index,(vx,vy,vz) in enumerate(edges):
            ux,uy,uz = edges[index-1]
            uu,vv = lengths[index-1],lengths[index]
            # The incoming edge points toward the corner. Its dot product
            # has the opposite sign, which disappears in the squared term.
            uv = sum((ux*vx, uy*vy, uz*vz))
            cross = sqrt(max(0.0, uu*vv-uv*uv))
            squared = uu+vv
            condition = max(condition, squared/max(squared*1e-15, 2*cross)
                            if squared > 0 else 1e15)
            area += cross/size
        yield CellShape(condition,area)
