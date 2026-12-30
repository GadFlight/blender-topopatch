# SPDX-License-Identifier: CC0-1.0
"""Flat, Dome and a polygon's new sides move a patch's surface before anything is planned on
it, so every fill and relaxation reads one kind of source: a surface in space.

Python Code Only; `goal_surface.rs` is the Rust counterpart. Keep the two in step.
"""
from collections.abc import Callable, Iterable, Mapping, Sequence
from contextlib import suppress
from dataclasses import dataclass
from math import sqrt
import numpy as np
from numpy.typing import NDArray
from mathutils import Vector
from . import batch_patch, row_mesh
from .batch_constraints import Constraints
from .batch_data import FineSurface, MeshData, integer_list
from .geometry_core import PatchProblem, SymmetryError, check_deadline
from .fill_score import cross, dot, sub
from .row_mesh import Triangle
from .surface import DomeGuide, GoalShape, SurfaceGuide, FULL_REACH, FULL_STRENGTH
from .symmetry import MIRROR_DISTANCE, Member, reflected

type Triple = tuple[float, float, float]
type Rim = tuple[int, ...]

STAGE = 'shaping the surface'
# A leveled triangle must keep this share of its area in the plane. Steeper faces would stand on
# edge or lie upside down there.
UPRIGHT = .02


@dataclass(slots=True)
class PatchGround:
    """A patch's faces as a refined surface that keeps their vertices and whole border edges."""
    # The mesh vertices, numbered first in `ground`.
    vertices: list[int]
    # The face each of the ground's polygons belongs to.
    faces: list[int]
    ground: row_mesh.Ground
    local: dict[int, int]

    @classmethod
    def capture(cls, data: MeshData, rims: Iterable[Rim], faces: Iterable[int],
                deadline: float | None) -> 'PatchGround':
        members = sorted(faces)
        # The cover of a hole has a finer surface than its one face.
        surface = data.surface(members)
        polygons = surface.polygons()
        owners = [f for f in members for _ in data.surface((f,)).faces]
        vertices = sorted({v for polygon in polygons for v in polygon})
        local = {v: i for i, v in enumerate(vertices)}
        # Fills measure themselves in border edges, so those stay whole.
        whole = {row_mesh.edge(local[a], local[b]) for rim in rims for a, b in zip(rim, rim[1:]+rim[:1])}
        ground = row_mesh.ground([surface.data.point(v) for v in vertices],
            [tuple(local[v] for v in polygon) for polygon in polygons], (), deadline, whole)
        first = len(data.source.positions)
        return cls([v for v in vertices if v < first], owners, ground, local)

    def triangles(self, first: int) -> dict[int, list[Triangle]]:
        """The triangles each face became, over the mesh's `first` vertices and then the added ones."""
        def row(v: int) -> int:
            return self.vertices[v] if v < len(self.vertices) else first+v-len(self.vertices)
        triangles: dict[int, list[Triangle]] = {}
        for (a, b, c), polygon in zip(self.ground.mesh.triangles, self.ground.polygons, strict=True):
            triangles.setdefault(self.faces[polygon], []).append((row(a), row(b), row(c)))
        return triangles

    def hold_planes(self, points: list[Vector], planes: int) -> None:
        """Put points on the mirror `planes` back on them. The refinement is not symmetric."""
        for point, source in zip(points, self.ground.mesh.points, strict=True):
            for axis in range(3):
                if planes & (1 << axis) and abs(source[axis]) <= MIRROR_DISTANCE:
                    point[axis] = 0.

    def spread(self, fixed: dict[int, Triple], deadline: float | None) -> list[Triple]:
        """Spread border values smoothly over the surface."""
        mesh = self.ground.mesh
        values = row_mesh.solve(len(mesh.points), self.ground.ties(deadline), fixed, deadline)
        mesh.share_joined(values)
        return values

    def folded(self, points: Sequence[Triple], normal: Triple) -> float:
        """The share of the surface's area that `points` turn over or stand on edge, seen along
        `normal`."""
        def areas(rows: Sequence[Triple]) -> list[Triple]:
            return [cross(sub(rows[b], rows[a]), sub(rows[c], rows[a])) for a, b, c in self.ground.mesh.triangles]
        seen = [dot(area, normal) for area in areas(points)]
        own = [sqrt(dot(area, area)) for area in areas(self.ground.mesh.points)]
        side = -1. if sum(seen) < 0 else 1.
        return sum(size for s, size in zip(seen, own, strict=True) if s*side < UPRIGHT*size)/max(sum(own), 1e-300)

    def corner_normals(self, points: Sequence[Triple]) -> list[Triple]:
        """Each triangle's normal, twice its area long, added at its corners."""
        normals: list[Triple] = [(0., 0., 0.)]*len(points)
        for a, b, c in self.ground.mesh.triangles:
            normal = cross(sub(points[b], points[a]), sub(points[c], points[a]))
            for v in (a, b, c):
                normals[v] = along(normals[v], normal, 1.)
        self.ground.mesh.share_joined(normals)
        return normals


@dataclass(frozen=True, slots=True)
class Patch:
    """A patch to shape: its borders and its faces."""
    rims: tuple[Rim, ...]
    faces: frozenset[int]


@dataclass(frozen=True, slots=True)
class Moves:
    """Where a patch's surface went: its inner vertices, and its finer triangles by face over the
    mesh's vertices and then the `added` points."""
    moved: dict[int, Vector]
    triangles: dict[int, list[Triangle]]
    added: list[Triple]

    def fine(self, data: MeshData) -> FineSurface:
        return FineSurface.build(data.source, self.triangles, self.added)


@dataclass(frozen=True, slots=True)
class Shaped:
    """The mesh a Flat or Dome request is planned on, and the vertices the goal moved there."""
    data: MeshData
    moved: dict[int, Vector]


def along(p: Triple, by: Triple, t: float) -> Triple:
    return p[0]+t*by[0], p[1]+t*by[1], p[2]+t*by[2]


def triple(p: Vector) -> Triple:
    return p.x, p.y, p.z


def shape(data: MeshData, patches: Sequence[Patch], goal: GoalShape, initial: Mapping[int, Vector],
          constraints: Constraints, deadline: float | None) -> Shaped:
    """Move `patches` of `data`, each with its border where it is, onto the surface `goal` asks for.

    Flat levels the interior between its borders; Dome raises that by the interior's own height.
    An interior that folds over itself seen along its border's normal spreads out between its
    borders instead.
    """
    source = data.updated({v: triple(p) for v, p in initial.items()}) if initial else data
    def place(patch: PatchGround, index: int) -> list[Vector]:
        rims = patches[index].rims
        return (disk(source, patch, rims[0], goal, deadline) if len(rims) == 1 else
                band(patch, rims, goal, deadline))
    moves = move(source, patches, constraints, deadline, place)
    result = source.updated({v: triple(p) for v, p in moves.moved.items()})
    if result is source:
        # Nothing moved. The input keeps its own surface, so describe this one on a copy.
        result = source.positioned(source.source.positions)
    result.fine = moves.fine(result)
    if result.unmoved is None:
        result.unmoved = data.source.positions
    return Shaped(result, moves.moved)


def carry(data: MeshData, patches: Sequence[Patch], normals: Sequence[Vector],
          targets: Mapping[int, Vector], constraints: Constraints, deadline: float | None) -> Moves:
    """Take each patch's surface along with a border that moved over it to `targets`.

    The border's movement spreads over the surface, and then every point returns to the surface
    along `normals`, one direction for each patch. A surface that folds over itself seen that way
    keeps the spread movement alone.
    """
    def place(patch: PatchGround, index: int) -> list[Vector]:
        border = [v for rim in patches[index].rims for v in rim]
        points = patch.ground.mesh.points
        rows = {v: patch.local[v] for v in border}
        moves = patch.spread({row: sub(triple(targets[v]), points[row]) for v, row in rows.items()}, deadline)
        placed = [Vector(along(p, by, 1.)) for p, by in zip(points, moves, strict=True)]
        surface = data.surface(patches[index].faces)
        guide = SurfaceGuide.from_source(surface.data.source, tuple(surface.faces), placed, FULL_REACH,
                                         normal=normals[index])
        returned = guide.project(dict(enumerate(placed)), FULL_STRENGTH, deadline=deadline)
        seen = [triple(returned[i]) for i in range(len(placed))]
        if patch.folded(seen, triple(normals[index])) == 0:
            placed = [returned[i] for i in range(len(placed))]
        for v, row in rows.items():
            placed[row] = targets[v].copy()
        return placed
    return move(data, patches, constraints, deadline, place)


def move(data: MeshData, patches: Sequence[Patch], constraints: Constraints, deadline: float | None,
         place: Callable[[PatchGround, int], list[Vector]]) -> Moves:
    """Place each patch's surface with `place`, which gets the patch and its index. A patch that
    mirrors an earlier one takes that one's surface, reflected."""
    positions: dict[int, Vector] = {}
    triangles: dict[int, list[Triangle]] = {}
    added: list[Triple] = []
    held: set[int] = set()
    first = len(data.source.positions)
    for index, patch in enumerate(patches):
        check_deadline(deadline, STAGE)
        held.update(v for rim in patch.rims for v in rim)
        image = None
        if constraints.maps:
            # Only borders must mirror each other: an interior that does not match has its own shape.
            with suppress(SymmetryError):
                image = Image.find(data, constraints, patches, index)
        if image is not None:
            # Faces without an area have no surface, and their vertices may have none either.
            positions.update({row: Vector(reflected(positions[v], image.mask))
                              for v, row in image.rows.items() if v in positions})
            rows = dict(image.rows)
            for face, other in image.faces.items():
                if face not in triangles:
                    continue
                finer: list[Triangle] = []
                for a, b, c in triangles[face]:
                    for v in (a, b, c):
                        if v not in rows:
                            rows[v] = first+len(added)
                            added.append(triple(Vector(reflected(Vector(added[v-first]), image.mask))))
                    # A reflection turns the winding around.
                    finer.append((rows[a], rows[c], rows[b]))
                triangles[other] = finer
            continue
        ground = PatchGround.capture(data, patch.rims, patch.faces, deadline)
        points = place(ground, index)
        if constraints.maps:
            ground.hold_planes(points, own_planes(constraints, patch.rims))
        triangles.update(ground.triangles(first+len(added)))
        count = len(ground.vertices)
        added.extend(triple(p) for p in points[count:])
        own = dict(zip(ground.vertices, points[:count], strict=True))
        # Each half of a patch across a mirror plane is shaped by itself.
        positions.update(matched(own, constraints) if constraints.maps else own)
    return Moves({v: p for v, p in positions.items() if v not in held and tuple(p) != tuple(data.point(v))},
                 triangles, added)


@dataclass(frozen=True, slots=True)
class Image:
    """How a patch mirrors an earlier one: its vertex and its face for each of that patch's."""
    earlier: int  # The earlier patch's index.
    mask: int
    rows: dict[int, int]
    faces: dict[int, int]

    @classmethod
    def find(cls, data: MeshData, constraints: Constraints, patches: Sequence[Patch], index: int
             ) -> 'Image | None':
        members = {frozenset(integer_list(data.corners(f))): f for f in patches[index].faces}
        rim = {v for rim in patches[index].rims for v in rim}
        for number, earlier in enumerate(patches[:index]):
            if len(earlier.faces) != len(members):
                continue
            vertices = {v for f in earlier.faces for v in integer_list(data.corners(f))}
            for candidate in constraints.orbit(earlier.rims[0][0]):
                if not candidate.mask or candidate.vertex not in rim:
                    continue
                rows = {v: member.vertex for v in vertices for member in constraints.orbit(v)
                        if member.mask == candidate.mask}
                if len(rows) != len(vertices):
                    continue
                faces = {f: members.get(frozenset(rows[v] for v in integer_list(data.corners(f))))
                         for f in earlier.faces}
                found = {f: other for f, other in faces.items() if other is not None}
                if len(found) == len(faces):
                    return cls(number, candidate.mask, rows, found)
        return None


def own_planes(constraints: Constraints, rims: Iterable[Rim]) -> int:
    """The planes that mirror this patch's own borders onto themselves, as a mask."""
    members = {v for rim in rims for v in rim}
    own = 0b111
    for v in members:
        here = 0
        for member in constraints.orbit(v):
            if member.mask.bit_count() == 1 and member.vertex in members:
                here |= member.mask
        own &= here
    return own


def matched(positions: dict[int, Vector], constraints: Constraints) -> dict[int, Vector]:
    """Each position as the mean of what its mirror images propose for it. A vertex without a
    mirror image keeps its own."""
    result: dict[int, Vector] = {}
    for v in positions:
        if v in result:
            continue
        try:
            orbit = tuple(constraints.orbit(v))
        except SymmetryError:
            orbit = (Member(v, 0),)
        members = [member for member in orbit if member.vertex in positions]
        total = 0., 0., 0.
        for member in members:
            total = along(total, triple(Vector(reflected(positions[member.vertex], member.mask))), 1.)
        mean = Vector(tuple(x/len(members) for x in total))
        for member in members:
            result[member.vertex] = Vector(reflected(mean, member.mask))
    return result


def disk(data: MeshData, patch: PatchGround, rim: Rim, goal: GoalShape,
         deadline: float | None) -> list[Vector]:
    """The patch leveled between one border, raised to a dome when asked."""
    points = patch.ground.mesh.points
    border = [data.point(v) for v in rim]
    def spread() -> list[Triple]:
        return patch.spread({patch.local[v]: triple(p) for v, p in zip(rim, border, strict=True)}, deadline)
    try:
        frame = batch_patch.plane(border, set(rim))
    except PatchProblem:
        # A border with no plane has no height for a dome, but a surface still spans it.
        if goal != 'FLAT':
            raise
        return [Vector(p) for p in spread()]
    center, normal = triple(frame.center), triple(frame.normal)
    def height(p: Triple) -> float:
        return dot(sub(p, center), normal)
    heights = patch.spread({patch.local[v]: (height(triple(p)), 0., 0.)
                            for v, p in zip(rim, border, strict=True)}, deadline)
    leveled = [along(p, normal, h[0]-height(p)) for p, h in zip(points, heights, strict=True)]
    tangled = patch.folded(leveled, normal)
    if tangled > 0:
        spanned = spread()
        if patch.folded(spanned, normal) < tangled:
            leveled = spanned
    if goal == 'DOME':
        surface = data.surface(patch.faces)
        def from_axis(p: Triple) -> float:
            away = cross(sub(p, center), normal)
            return dot(away, away)
        # Of the vertices equally near the axis, the lowest numbered one counts.
        nearest = min((triple(surface.data.point(v)) for v in
                       sorted({v for polygon in surface.polygons() for v in polygon})), key=from_axis)
        guide = DomeGuide.around(frame.center, frame.normal,
            tuple(Vector(along(triple(p), normal, -height(triple(p)))) for p in border), height(nearest))
        flat = {i: Vector(along(p, normal, -height(p))) for i, p in enumerate(leveled)}
        raised = guide.project(flat, FULL_STRENGTH, deadline=deadline)
        leveled = [along(p, normal, dot(sub(triple(raised[i]), triple(flat[i])), normal))
                   for i, p in enumerate(leveled)]
    return [Vector(p) for p in leveled]


def band(patch: PatchGround, rims: Sequence[Rim], goal: GoalShape, deadline: float | None) -> list[Vector]:
    """The patch leveled between several borders, raised between them when asked."""
    points = patch.ground.mesh.points
    rings = [[patch.local[v] for v in rim] for rim in rims]
    borders = [[points[v] for v in ring] for ring in rings]
    profile = BandProfile.of(borders)
    levels: list[Level] = []
    for i, p in enumerate(points):
        if i % 64 == 0:
            check_deadline(deadline, STAGE)
        levels.append(profile.level(p))
    target = [level.point for level in levels]
    if patch.folded(target, profile.normal) == 0:
        shares = [level.share for level in levels]
        normals = [profile.normal]*len(points)
    else:
        spanned = ruled(patch, rings, borders, deadline)
        target, shares = spanned.points, spanned.shares
        normals = [row_mesh.unit(n) for n in patch.corner_normals(target)]
    if goal == 'DOME':
        lift = weight = 0.
        for v, size in enumerate(row_mesh.vertex_areas(points, patch.ground.mesh.triangles)):
            lift += size*shares[v]*dot(sub(points[v], target[v]), normals[v])
            weight += size*shares[v]*shares[v]
        if weight > 0:
            target = [along(p, normals[v], lift/weight*shares[v]) for v, p in enumerate(target)]
    for ring, border in zip(rings, borders, strict=True):
        for v, p in zip(ring, border, strict=True):
            target[v] = p
    return [Vector(p) for p in target]


@dataclass(frozen=True, slots=True)
class Segment:
    """A border edge from `start` along `direction`, with the direction's squared length."""
    start: Triple
    direction: Triple
    squared: float

    @classmethod
    def between(cls, start: Triple, end: Triple) -> 'Segment':
        direction = sub(end, start)
        return cls(start, direction, dot(direction, direction))

    def nearest(self, p: Triple) -> Triple:
        t = min(1., max(0., dot(sub(p, self.start), self.direction)/self.squared)) if self.squared > 0 else 0.
        return along(self.start, self.direction, t)


@dataclass(frozen=True, slots=True)
class Level:
    """A point moved to the height its borders blend to there, and how far between them it is:
    none on a border, one halfway."""
    point: Triple
    share: float


@dataclass(frozen=True, slots=True)
class BandProfile:
    """Several borders seen along the direction they extend least in."""
    normal: Triple
    center: Triple
    borders: list[list[Segment]]

    @classmethod
    def of(cls, borders: list[list[Triple]]) -> 'BandProfile':
        points = np.array([p for border in borders for p in border], dtype=np.float64)
        center = np.asarray(points.mean(axis=0), dtype=np.float64)
        basis: NDArray[np.float64] = np.linalg.svd(points-center, full_matrices=False).Vh
        return cls((basis.item(2, 0), basis.item(2, 1), basis.item(2, 2)),
                   (center.item(0), center.item(1), center.item(2)),
                   [[Segment.between(a, b) for a, b in zip(border, border[1:]+border[:1])] for border in borders])

    def level(self, p: Triple) -> Level:
        distances: list[float] = []
        heights: list[float] = []
        for border in self.borders:
            closest = min((segment.nearest(p) for segment in border), key=lambda q: dot(sub(p, q), sub(p, q)))
            distances.append(row_mesh.distance(p, closest))
            heights.append(dot(sub(closest, self.center), self.normal))
        nearest = max(min(distances), 1e-30)
        weights = [nearest/max(d, 1e-30) for d in distances]
        total = sum(weights)
        height = sum(w*h for w, h in zip(weights, heights, strict=True))/total
        spread = 1-sum((w/total)**2 for w in weights)
        count = len(self.borders)
        return Level(along(p, self.normal, height-dot(sub(p, self.center), self.normal)), spread*count/(count-1))


@dataclass(frozen=True, slots=True)
class Ruled:
    """A surface of straight lines between borders, and how far between them each point is: none
    on a border, one where every border has the same share."""
    points: list[Triple]
    shares: list[float]


def ruled(patch: PatchGround, rings: Sequence[Sequence[int]], borders: Sequence[Sequence[Triple]],
          deadline: float | None) -> Ruled:
    """Join each point's places on the borders by a straight line. Its place on a border is where
    the way to that border leads, along the steepest climb of the border's share."""
    mesh = patch.ground.mesh
    count = len(mesh.points)
    neighbors: list[set[int]] = [set() for _ in range(count)]
    for tri in mesh.triangles:
        for a, b in zip(tri, (tri[1], tri[2], tri[0]), strict=True):
            neighbors[a].add(b)
            neighbors[b].add(a)
    points: list[Triple] = [(0., 0., 0.)]*count
    squares = [0.]*count
    for ring, border in zip(rings, borders, strict=True):
        fixed: dict[int, Triple] = {v: (0., 0., 0.) for other in rings for v in other}
        fixed.update((v, (1., 0., 0.)) for v in ring)
        share = [min(1., max(0., s[0])) for s in patch.spread(fixed, deadline)]
        place: list[Triple | None] = [None]*count
        for v, p in zip(ring, border, strict=True):
            place[v] = p
        for i, v in enumerate(sorted(range(count), key=lambda v: (-share[v], v))):
            if i % 256 == 0:
                check_deadline(deadline, STAGE)
            if place[v] is not None:
                continue
            total, weights = (0., 0., 0.), 0.
            for n in sorted(neighbors[v]):
                beyond = place[n]
                if beyond is not None:
                    away = sub(mesh.points[n], mesh.points[v])
                    weight = max(share[n]-share[v], 1e-9)/max(dot(away, away), 1e-30)
                    total = along(total, beyond, weight)
                    weights += weight
            if weights > 0:
                place[v] = total[0]/weights, total[1]/weights, total[2]/weights
        mesh.share_joined(place)
        for v, p in enumerate(place):
            points[v] = along(points[v], mesh.points[v] if p is None else p, share[v])
            squares[v] += share[v]*share[v]
    borders_count = len(borders)
    return Ruled(points, [max(0., (1-s)*borders_count/(borders_count-1)) for s in squares])
