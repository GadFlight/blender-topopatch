"""Local quad connectivity moves and shared shape/flow preferences.

Edge rotations replace the shared diagonal of a six-sided two-quad region. Every
candidate retains the patch boundary and vertex count. Geometry is fitted by the
experiment harness, so this module has no Blender dependency.
"""
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from math import log, sqrt
from .adaptive_topology import FlowScore, Patch, Quad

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


def compound_rotations(patch: Patch, mappings: tuple[tuple[int, ...], ...],
                       check: Callable[[], None] = lambda: None) -> list[tuple[Rotation, ...]]:
    """Close each rotation under supplied reflections, retaining disjoint face edits.

    Self-images occur once. Different edits sharing a face cannot be applied atomically
    by this move family; they require a larger polygon retriangulation and are omitted.
    Closure under generators also includes combined axes. Order follows the first
    original rotation in each group, independently of dictionary/hash iteration.
    """
    edits: list[Rotation] = []
    for edit in rotations(patch, check=check):
        check()
        edits.append(edit)
    lookup = {(e.removed, e.inserted): i for i, e in enumerate(edits)}
    seen: set[tuple[int, ...]] = set()
    result: list[tuple[Rotation, ...]] = []
    for index in range(len(edits)):
        check()
        pending = [index]
        orbit = {index}
        complete = True
        for row in pending:
            check()
            edit = edits[row]
            for mapping in mappings:
                key = (edge_key(*(mapping[v] for v in edit.removed)),
                       edge_key(*(mapping[v] for v in edit.inserted)))
                other = lookup.get(key)
                if other is None:
                    complete = False
                    break
                if other not in orbit:
                    orbit.add(other)
                    pending.append(other)
            if not complete:
                break
        key_rows = tuple(sorted(orbit))
        if not complete or key_rows in seen:
            continue
        seen.add(key_rows)
        group = tuple(edits[row] for row in key_rows)
        faces = [face for edit in group for face in edit.faces]
        inserted = [edit.inserted for edit in group]
        if len(set(faces)) != len(faces) or len(set(inserted)) != len(inserted):
            continue
        result.append(group)
    return result


@dataclass(frozen=True)
class Shape:
    mean: float
    worst: float
    min_angle_sine: float


def layout_rank(corners: Shape, flow: FlowScore) -> tuple[float, ...]:
    """Balance area-wide distortion, worst cells and flow continuity without absolute priorities.

    Log condition numbers compare proportional changes. Mean shape carries four times the
    weight of the worst cell, so one corner cannot preserve an entire field of slivers.
    Shape has twice the weight of bounded flow loss: a substantial connectivity gain
    can justify modest distortion, but clean exits must not buy severe shear.
    Each incoming path contributes a bounded turning loss, with termination costing one.
    Truncating a flow cannot lower that path's loss. The mean plus quarter worst path
    loss competes with cell shape; raw winding/bend metrics remain diagnostic tie-breakers.
    Outside loop closure is not scored. These are preferences, not validity.
    """
    cost = (2*log(max(1., corners.mean)) + .5*log(max(1., corners.worst))
            + flow.path_cost)
    return (cost, corners.mean, corners.worst, flow.terminated, flow.mean_winding,
            flow.worst_winding, flow.worst_bend, flow.poles)


def shape(patch: Patch) -> Shape:
    """Area-weighted corner condition: one for a square, large for slivers or shear."""
    points = patch.points
    weighted = area_sum = 0.0
    worst = 1.0
    sine = 1.0
    for face in patch.faces:
        conditions: list[float] = []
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
            conditions.append(max(1., squared/max(squared*1e-15, 2*cross))
                              if squared > 0 else 1e15)
            product = sqrt(uu*vv)
            sine = min(sine, cross/product if product > 0 else 0.)
            area += cross/size
        condition = max(conditions)
        weighted += area*condition
        area_sum += area
        worst = max(worst, condition)
    return Shape(weighted/area_sum if area_sum > 0 else worst, worst, sine)
