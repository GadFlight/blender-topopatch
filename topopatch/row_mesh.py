# SPDX-License-Identifier: CC0-1.0
"""The replaced surface as row generators measure it, whatever faces it is cut into.

The surface is refined until its edges are short beside the border's, its bumps are smoothed
over a fixed share of a border edge, and values given on the border are spread with cotangent
weights on the surface's intrinsic Delaunay triangulation. Each depends on the surface and its
border; how the old interior was cut only shifts the result by the refinement's small error.

This is the fallback's counterpart of the Rust helper's `row_mesh.rs`; keep the two in step.
"""
from collections.abc import Callable, Sequence, Set as AbstractSet
from dataclasses import dataclass, field
from heapq import heapify, heappop, heappush
from math import copysign, floor, inf, sqrt
import numpy as np
from mathutils import Vector
from .adaptive_topology import Point
from .fill_score import cross, dot, sub
from .geometry_core import CircleRetry, Coupling, check_deadline, finest, solve_diffusion, triangle_indices
from .symmetry import MIRROR_DISTANCE

type Edge = tuple[int, int]
type Triangle = tuple[int, int, int]
type Triple = tuple[float, float, float]

# An edge beside one that stays whole is split only when longer than this share of it. The
# diagonals such splits leave shrink to sqrt(2/3) of the whole edge, so splitting ends.
GRADING = .85
# How far bumps are smoothed: the diffusion time, in squared mean border edges.
SMOOTHING = .25
# A triangle lower than this share of its longest side counts as having no area.
FLAT = 1e-5
# The share of the greatest depth above which the surface counts as its deepest part.
DEEPEST = .9
NO_EDGES: frozenset[Edge] = frozenset()
STAGE = 'measuring the selected surface'


def single(p: Sequence[float] | Vector) -> Point:
    """Round to the single precision in which mesh coordinates are stored."""
    coords = np.array(p, dtype=np.float32)
    return coords.item(0), coords.item(1), coords.item(2)


def whole(x: float) -> int:
    """Round half away from zero, as Rust's f64::round."""
    return int(copysign(floor(abs(x)+.5), x))


def edge(a: int, b: int) -> Edge:
    return (a, b) if a < b else (b, a)


def unit(n: Triple) -> Triple:
    length = sqrt(dot(n, n))
    return (n[0]/length, n[1]/length, n[2]/length) if length > 0 else n


def distance(a: Point, b: Point) -> float:
    # Not math.dist, whose extra-precision norm can differ from Rust's in the last bit.
    d = sub(a, b)
    return sqrt(dot(d, d))


@dataclass(frozen=True, slots=True)
class Side:
    """A triangle's side, from corner `corner` to the next one."""
    triangle: int
    corner: int


@dataclass(frozen=True, slots=True)
class Midpoint:
    """A vertex refinement added halfway along an edge, and whether that edge was on the border."""
    ends: Edge
    border: bool


@dataclass(slots=True)
class RowMesh:
    """A refined surface. Its first vertices are the source's; each later one is a midpoint."""
    points: list[Point]
    triangles: list[Triangle]
    midpoints: list[Midpoint]
    # The source triangle each triangle is part of.
    parents: list[int]
    # The source's mean border edge length.
    unit: float

    def spread[T](self, fixed: dict[int, T], middle: Callable[[T, T], T]) -> dict[int, T]:
        """Border values with those of the midpoints refinement put between them."""
        first = len(self.points)-len(self.midpoints)
        fixed = fixed.copy()
        for v, made in enumerate(self.midpoints, first):
            if made.border:
                a, b = (fixed.get(end) for end in made.ends)
                if a is not None and b is not None:
                    fixed[v] = middle(a, b)
        return fixed

    def splits(self) -> dict[Edge, int]:
        """The vertex halfway along each edge refinement split."""
        return {made.ends: v for v, made in enumerate(self.midpoints, len(self.points)-len(self.midpoints))}

    def joined(self) -> dict[int, int]:
        """The vertices `welded` joined to another at the same place, each with that vertex."""
        used = {v for tri in self.triangles for v in tri}
        if len(used) == len(self.points):
            return {}
        at: dict[Point, int] = {}
        for v in sorted(used):
            _ = at.setdefault(self.points[v], v)
        return {v: same for v, p in enumerate(self.points) if v not in used and (same := at.get(p)) is not None}

    def share_joined[T](self, values: list[T]) -> None:
        """Give vertices `welded` joined to another at the same place that vertex's value."""
        for v, same in self.joined().items():
            values[v] = values[same]


def links(triangles: Sequence[Triangle]) -> list[list[Side | None]]:
    """The side across each triangle side; none on a border or where three faces meet."""
    owners: dict[Edge, list[Side]] = {}
    for t, tri in enumerate(triangles):
        for i in range(3):
            owners.setdefault(edge(tri[i], tri[(i+1) % 3]), []).append(Side(t, i))
    across: list[list[Side | None]] = [[None, None, None] for _ in triangles]
    for pair in owners.values():
        if len(pair) == 2:
            a, b = pair
            across[a.triangle][a.corner] = b
            across[b.triangle][b.corner] = a
    return across


def oriented(triangles: Sequence[Triangle]) -> list[Triangle]:
    """The triangles wound alike wherever they join, each piece as its first one."""
    across = links(triangles)
    result = list(triangles)
    turned: list[bool | None] = [None]*len(result)
    for start in range(len(result)):
        if turned[start] is not None:
            continue
        turned[start] = False
        pending = [start]
        while pending:
            t = pending.pop()
            for i, other in enumerate(across[t]):
                if other is None or turned[other.triangle] is not None:
                    continue
                same = triangles[t][i] == triangles[other.triangle][other.corner]
                turned[other.triangle] = bool(turned[t]) != same
                pending.append(other.triangle)
    return [(a, c, b) if turn else (a, b, c) for (a, b, c), turn in zip(result, turned, strict=True)]


def open_edges(triangles: Sequence[Triangle]) -> set[Edge]:
    """The edges only one triangle uses."""
    uses: dict[Edge, int] = {}
    for tri in triangles:
        for i in range(3):
            key = edge(tri[i], tri[(i+1) % 3])
            uses[key] = uses.get(key, 0)+1
    return {key for key, count in uses.items() if count == 1}


@dataclass(frozen=True, slots=True)
class Joined:
    """Triangles and the source triangle each came from."""
    triangles: list[Triangle]
    parents: list[int]


def welded(points: Sequence[Point], triangles: Sequence[Triangle], border: set[int]) -> Joined:
    """The triangles with joined vertices at one place made one vertex, border vertices kept."""
    into: dict[int, int] = {}
    def root(v: int) -> int:
        while v in into:
            v = into[v]
        return v
    for tri in triangles:
        for i in range(3):
            a, b = sorted((root(tri[i]), root(tri[(i+1) % 3])), key=lambda v: (v not in border, v))
            if a != b and b not in border and points[a] == points[b]:
                into[b] = a
    if not into:
        return Joined(list(triangles), list(range(len(triangles))))
    merged = [(root(a), root(b), root(c)) for a, b, c in triangles]
    kept = [t for t, tri in enumerate(merged) if len(set(tri)) == 3]
    return Joined([merged[t] for t in kept], kept)


def flat(points: Sequence[Point], tri: Triangle) -> bool:
    """Whether a triangle's corners lie on one line. A triangle without area spreads no values."""
    a, b, c = (points[v] for v in tri)
    n = cross(sub(b, a), sub(c, a))
    return sqrt(dot(n, n)) <= FLAT*max(distance(a, b), distance(b, c), distance(c, a))**2


def opened(points: Sequence[Point], triangles: list[Triangle], parents: list[int],
           unsplit: AbstractSet[Edge]) -> Joined:
    """The triangles with each one without area given to the one across its longest side, by
    cutting the quad they make the other way. The surface stays where it is. Triangles must be
    wound alike; edges in `unsplit` stay."""
    tris, owners = list(triangles), list(parents)
    while thin := [t for t, tri in enumerate(tris) if flat(points, tri)]:
        across = links(tris)
        edges = {edge(tri[i], tri[(i+1) % 3]) for tri in tris for i in range(3)}
        changed: set[int] = set()
        for t in thin:
            tri = tris[t]
            side = max(range(3), key=lambda i: distance(points[tri[i]], points[tri[(i+1) % 3]]))
            a, b, m = tri[side], tri[(side+1) % 3], tri[(side+2) % 3]
            other = across[t][side]
            if other is None or t in changed or other.triangle in changed or edge(a, b) in unsplit:
                continue
            u = other.triangle
            p = tris[u][(other.corner+2) % 3]
            first, second = (a, p, m), (p, b, m)
            if (m == p or edge(m, p) in edges or flat(points, first) or flat(points, second)
                    or tris[u][other.corner] != b):
                continue
            tris[t], tris[u] = first, second
            owners[t] = owners[u]
            edges.add(edge(m, p))
            changed.update((t, u))
        if not changed:
            break
    return Joined(tris, owners)


def graded(points: Sequence[Point], triangles: Sequence[Triangle], unsplit: AbstractSet[Edge]) -> set[Edge]:
    """The edges a refinement pass leaves alone: those kept whole and the ones graded to them."""
    result = set(unsplit)
    if not result:
        return result
    owners: dict[Edge, list[Triangle]] = {}
    for tri in triangles:
        for i in range(3):
            owners.setdefault(edge(tri[i], tri[(i+1) % 3]), []).append(tri)
    def length(key: Edge) -> float:
        d = sub(points[key[0]], points[key[1]])
        return dot(d, d)
    # The longest edges first, so each edge is graded to the longest one beside it.
    pending = [(-length(key), key) for key in result]
    heapify(pending)
    while pending:
        negative, at = heappop(pending)
        for tri in owners.get(at, ()):
            for i in range(3):
                key = edge(tri[i], tri[(i+1) % 3])
                if key not in result and (own := length(key)) <= GRADING*GRADING*-negative:
                    result.add(key)
                    heappush(pending, (-own, key))
    return result


def refine(points: Sequence[Point], triangles: Sequence[Triangle], deadline: float | None,
           unsplit: AbstractSet[Edge] = NO_EDGES, spacing: float = 1.) -> RowMesh:
    """Split edges at their midpoints until none is longer than `spacing` times `finest` and none
    crosses the surface from border to border. Edges in `unsplit` stay whole."""
    placed = list(points)
    border = open_edges(triangles)
    on_border = {v for key in border for v in key}
    joined = welded(points, triangles, on_border)
    joined = opened(placed, oriented(joined.triangles), joined.parents, unsplit)
    tris, parents = joined.triangles, joined.parents
    mean = sum(distance(placed[a], placed[b]) for a, b in sorted(border))/max(1, len(border))
    # Halves of a border-length edge meet `geometry_core.FINEST` exactly. Rounding must not decide which of
    # them split again, so all do.
    size = sum(area(distance(placed[a], placed[b]), distance(placed[b], placed[c]),
                    distance(placed[c], placed[a])) for a, b, c in tris)
    limit = (spacing*finest(mean, size)*.99)**2
    midpoints: list[Midpoint] = []
    def length(a: int, b: int) -> float:
        d = sub(placed[a], placed[b])
        return dot(d, d)
    while True:
        check_deadline(deadline, STAGE)
        middle: dict[Edge, int] = {}
        left_alone = graded(placed, tris, unsplit)
        def split(a: int, b: int) -> int | None:
            key = edge(a, b)
            if key in middle:
                return middle[key]
            bridge = key not in border and a in on_border and b in on_border
            if key in unsplit or not bridge and (key in left_alone or length(a, b) <= limit):
                return None
            p, q = placed[key[0]], placed[key[1]]
            made = middle[key] = len(placed)
            placed.append(single(((p[0]+q[0])/2, (p[1]+q[1])/2, (p[2]+q[2])/2)))
            midpoints.append(Midpoint(key, key in border))
            return made
        finer: list[Triangle] = []
        origins: list[int] = []
        for tri, parent in zip(tris, parents, strict=True):
            a, b, c = tri
            mids = split(a, b), split(b, c), split(c, a)
            count = sum(m is not None for m in mids)
            origins.extend([parent]*(count+1))
            if count == 0:
                finer.append(tri)
                continue
            # Turn the triangle so its first side is split and, of two, its last is not.
            turn = next(i for i in range(3) if mids[i] is not None
                        and (count != 2 or mids[(i+2) % 3] is None))
            a, b, c = tri[turn], tri[(turn+1) % 3], tri[(turn+2) % 3]
            m, n, o = mids[turn], mids[(turn+1) % 3], mids[(turn+2) % 3]
            assert m is not None
            if n is None:
                finer.extend(((a, m, c), (m, b, c)))
            elif o is None:
                finer.append((m, b, n))
                finer.extend(((a, m, n), (a, n, c)) if length(a, n) <= length(m, c)
                             else ((a, m, c), (m, n, c)))
            else:
                finer.extend(((a, m, o), (m, b, n), (o, n, c), (m, n, o)))
        if not middle:
            return RowMesh(placed, tris, midpoints, parents, mean)
        for key, made in middle.items():
            if key in border:
                border.remove(key)
                border.update((edge(key[0], made), edge(made, key[1])))
                on_border.add(made)
        tris, parents = finer, origins


@dataclass(slots=True)
class Cell:
    """An intrinsic triangle: its corners, its side lengths and the sides across them. A corner's
    `lift` is what its value gains when read in this triangle, on a surface values wind around."""
    corners: list[int]
    lengths: list[float]
    across: list[Side | None]
    lifts: list[int]


def area(a: float, b: float, c: float) -> float:
    """Heron's triangle area, in Kahan's stable order."""
    x, y, z = sorted((a, b, c), reverse=True)
    return .25*sqrt(max(0., (x+(y+z))*(z-(x-y))*(z+(x-y))*(x+(y-z))))


def cotangent(cell: Cell, side: int) -> float:
    """The cotangent of the angle opposite a side; infinite in a triangle without area."""
    a, b, c = (cell.lengths[(side+k) % 3] for k in range(3))
    over, size = b*b+c*c-a*a, 4*area(a, b, c)
    if size > 0:
        return over/size
    return inf if over > 0 else -inf if over < 0 else 0.


@dataclass(frozen=True, slots=True)
class Tie:
    """Two vertices an intrinsic edge joins, its weight, and how much `b`'s value gains beside `a`."""
    a: int
    b: int
    weight: float
    gain: int


def flip(cells: list[Cell], t: int, i: int) -> None:
    """Replace the side two triangles share by the other diagonal of the quad they form."""
    side = cells[t].across[i]
    assert side is not None
    u, j = side.triangle, side.corner
    here, there = cells[t], cells[u]
    i1, i2, j1, j2 = (i+1) % 3, (i+2) % 3, (j+1) % 3, (j+2) % 3
    # Unfold both triangles beside the shared side, which runs from the origin along x.
    base = here.lengths[i]
    def beside(near: float, far: float) -> tuple[float, float]:
        x = (base*base+near*near-far*far)/(2*base) if base > 0 else 0.
        return x, sqrt(max(0., near*near-x*x))
    x, y = beside(here.lengths[i2], here.lengths[i1])
    z, w = beside(there.lengths[j1], there.lengths[j2])
    span = sqrt((x-z)**2+(y+w)**2)
    shift = here.lifts[i]-there.lifts[j1]
    a, b, p, q = here.corners[i], here.corners[i1], here.corners[i2], there.corners[j2]
    la, lb, lp, lq = here.lifts[i], here.lifts[i1], here.lifts[i2], there.lifts[j2]+shift
    # The four outer sides move; two of them may be joined to each other.
    moved = {(t, i2): Side(t, 2), (t, i1): Side(u, 1), (u, j1): Side(t, 0), (u, j2): Side(u, 0)}
    def beyond(cell: Cell, k: int) -> Side | None:
        other = cell.across[k]
        return None if other is None else moved.get((other.triangle, other.corner), other)
    pa, bp, aq, qb = beyond(here, i2), beyond(here, i1), beyond(there, j1), beyond(there, j2)
    first = Cell([a, q, p], [there.lengths[j1], span, here.lengths[i2]], [aq, Side(u, 2), pa], [la, lq, lp])
    second = Cell([q, b, p], [there.lengths[j2], here.lengths[i1], span], [qb, bp, Side(t, 1)], [lq, lb, lp])
    cells[t], cells[u] = first, second
    for cell, sides in ((t, (0, 2)), (u, (0, 1))):
        for k in sides:
            other = cells[cell].across[k]
            if other is not None:
                cells[other.triangle].across[other.corner] = Side(cell, k)


def ties(measure: Sequence[Point], triangles: Sequence[Triangle], lifts: dict[Side, int],
         deadline: float | None) -> list[Tie]:
    """The cotangent weights of the surface's intrinsic Delaunay triangulation, none negative."""
    across = links(triangles)
    for tri, sides in zip(triangles, across, strict=True):
        for i, other in enumerate(sides):
            # A one-sided surface cannot be wound alike everywhere. Leave such a join unflipped.
            if other is not None and triangles[other.triangle][other.corner] == tri[i]:
                sides[i] = None
    cells = [Cell(list(tri), [distance(measure[tri[i]], measure[tri[(i+1) % 3]]) for i in range(3)],
                  across[t], [lifts.get(Side(t, i), 0) for i in range(3)])
             for t, tri in enumerate(triangles)]
    pending = [Side(t, i) for t in range(len(cells)) for i in range(3)]
    for step in range(100*len(pending)):
        if not pending:
            break
        if step % 1024 == 0:
            check_deadline(deadline, STAGE)
        at = pending.pop()
        other = cells[at.triangle].across[at.corner]
        if other is None or other.triangle == at.triangle:
            continue
        if cotangent(cells[at.triangle], at.corner)+cotangent(cells[other.triangle], other.corner) < -1e-9:
            flip(cells, at.triangle, at.corner)
            pending.extend((Side(at.triangle, 0), Side(at.triangle, 2),
                            Side(other.triangle, 0), Side(other.triangle, 1)))
    result: list[Tie] = []
    for t, cell in enumerate(cells):
        for i in range(3):
            other = cell.across[i]
            if other is not None and (other.triangle, other.corner) < (t, i):
                continue
            weight = cotangent(cell, i)
            if other is not None:
                weight += cotangent(cells[other.triangle], other.corner)
            k = (i+1) % 3
            if 0 < weight < inf and cell.corners[i] != cell.corners[k]:
                result.append(Tie(cell.corners[i], cell.corners[k], weight/2, cell.lifts[k]-cell.lifts[i]))
    return result


def solve(count: int, joined: Sequence[Tie], fixed: dict[int, Triple], deadline: float | None, *,
          winding: float = 0., source: Sequence[float] | None = None,
          held: Sequence[Triple] | None = None) -> list[Triple]:
    """Spread `fixed` over the surface, each other vertex at the weighted mean of its neighbors.

    The first component gains `winding` across each lift. `source` adds to the first component at
    each vertex; with `held`, it is instead the weight that pulls each vertex to its held value.
    """
    diagonal = [0.]*count
    couplings: list[list[Coupling]] = [[] for _ in range(count)]
    rhs = [[0., 0., 0.] for _ in range(count)]
    for tie in joined:
        for a, b, gain in ((tie.a, tie.b, tie.gain*winding), (tie.b, tie.a, -tie.gain*winding)):
            if a in fixed:
                continue
            diagonal[a] += tie.weight
            rhs[a][0] += tie.weight*gain
            known = fixed.get(b)
            if known is None:
                couplings[a].append(Coupling(b, tie.weight))
            else:
                for k in range(3):
                    rhs[a][k] += tie.weight*known[k]
    values = [fixed.get(v, (0., 0., 0.)) for v in range(count)]
    for v in range(count):
        if v in fixed or diagonal[v] == 0:
            continue
        if source is not None and held is not None:
            diagonal[v] += source[v]
            for k in range(3):
                rhs[v][k] += source[v]*held[v][k]
        elif source is not None:
            rhs[v][0] += source[v]
    moving = [v for v in range(count) if v not in fixed and diagonal[v] > 0]
    if moving:
        rows = {v: i for i, v in enumerate(moving)}
        solved = solve_diffusion([[Coupling(rows[c.column], c.weight) for c in couplings[v]] for v in moving],
                                 [diagonal[v] for v in moving],
                                 [(rhs[v][0], rhs[v][1], rhs[v][2]) for v in moving], 1e-9, deadline, STAGE)
        for v, (x, y, z) in zip(moving, solved, strict=True):
            values[v] = x, y, z
    return values


def vertex_areas(points: Sequence[Point], triangles: Sequence[Triangle]) -> list[float]:
    """A third of the area of the triangles around each vertex."""
    areas = [0.]*len(points)
    for a, b, c in triangles:
        n = cross(sub(points[b], points[a]), sub(points[c], points[a]))
        size = sqrt(dot(n, n))/6
        for v in (a, b, c):
            areas[v] += size
    return areas


def smoothed(mesh: RowMesh, fixed: Sequence[int] | set[int], axes: Sequence[int], near: float,
             deadline: float | None) -> list[Point]:
    """The surface with its small bumps smoothed away. Fixed vertices, sharp edges and mirror
    seams (within `near` of an axis plane) keep their positions.

    The weights leave a flat area where it is, however it is cut, so vertices move only near bends.
    """
    points = mesh.points
    held = [False]*len(points)
    for v in fixed:
        held[v] = True
    normals = [unit(cross(sub(points[b], points[a]), sub(points[c], points[a]))) for a, b, c in mesh.triangles]
    for t, (tri, sides) in enumerate(zip(mesh.triangles, links(mesh.triangles), strict=True)):
        for i, other in enumerate(sides):
            if other is not None and dot(normals[t], normals[other.triangle]) < .8:
                held[tri[i]] = held[tri[(i+1) % 3]] = True
    for v, p in enumerate(points):
        if any(abs(p[axis]) <= near for axis in axes):
            held[v] = True
    time = SMOOTHING*mesh.unit*mesh.unit
    pull = [size/time for size in vertex_areas(points, mesh.triangles)] if time > 0 else [1.]*len(points)
    settled = solve(len(points), ties(points, mesh.triangles, {}, deadline),
                    {v: points[v] for v in range(len(points)) if held[v]}, deadline, source=pull, held=points)
    return [p if hold else single(q) for p, q, hold in zip(points, settled, held, strict=True)]


def centroid_above(triangles: Sequence[tuple[Point, Point, Point]], heights: Sequence[Triple],
                   level: float) -> Triple | None:
    """The center of area of the part of the surface at or above `level`, with heights linear in
    each triangle."""
    total, moment = 0., [0., 0., 0.]
    for tri, height in zip(triangles, heights, strict=True):
        if max(height) <= level:
            continue
        kept: list[Triple] = []
        for i in range(3):
            j = (i+1) % 3
            if height[i] >= level:
                kept.append(tri[i])
            if (height[i] >= level) != (height[j] >= level):
                t = (level-height[i])/(height[j]-height[i])
                p, q = tri[i], tri[j]
                kept.append((p[0]+(q[0]-p[0])*t, p[1]+(q[1]-p[1])*t, p[2]+(q[2]-p[2])*t))
        for b, c in zip(kept[1:], kept[2:]):
            a = kept[0]
            n = cross(sub(b, a), sub(c, a))
            size = sqrt(dot(n, n))
            total += size
            for k in range(3):
                moment[k] += size*(a[k]+b[k]+c[k])/3
    return (moment[0]/total, moment[1]/total, moment[2]/total) if total > 0 else None


@dataclass(slots=True)
class Pole:
    """The surface with a vertex at its deepest point, and heights rising to it from the rim."""
    points: list[Point]
    # The same vertices on the surface before smoothing.
    physical: list[Point]
    triangles: list[Triangle]
    heights: list[float]
    tip: int


@dataclass(frozen=True, slots=True)
class Nearest:
    """A place on a triangle, by its corners' weights, and its squared distance from a point."""
    triangle: int
    weights: Triple
    gap: float


def nearest(p: Triple, tri: tuple[Point, Point, Point], index: int) -> Nearest:
    """The place on a triangle nearest `p` (Ericson, Real-Time Collision Detection 5.1.5)."""
    a, b, c = tri
    ab, ac, ap = sub(b, a), sub(c, a), sub(p, a)
    d1, d2 = dot(ab, ap), dot(ac, ap)
    bp, cp = sub(p, b), sub(p, c)
    d3, d4, d5, d6 = dot(ab, bp), dot(ac, bp), dot(ab, cp), dot(ac, cp)
    va, vb, vc = d3*d6-d5*d4, d5*d2-d1*d6, d1*d4-d3*d2
    if d1 <= 0 and d2 <= 0:
        weights = 1., 0., 0.
    elif d3 >= 0 and d4 <= d3:
        weights = 0., 1., 0.
    elif d6 >= 0 and d5 <= d6:
        weights = 0., 0., 1.
    elif vc <= 0 <= d1 and d3 <= 0:
        t = d1/(d1-d3)
        weights = 1-t, t, 0.
    elif vb <= 0 <= d2 and d6 <= 0:
        t = d2/(d2-d6)
        weights = 1-t, 0., t
    elif va <= 0 and d4 >= d3 and d5 >= d6:
        t = (d4-d3)/((d4-d3)+(d5-d6))
        weights = 0., 1-t, t
    else:
        total = va+vb+vc
        weights = va/total, vb/total, vc/total
    d = sub(p, blend(tri, weights))
    return Nearest(index, weights, dot(d, d))


def blend(tri: tuple[Point, Point, Point], weights: Triple) -> Triple:
    a, b, c = tri
    u, v, w = weights
    return a[0]*u+b[0]*v+c[0]*w, a[1]*u+b[1]*v+c[1]*w, a[2]*u+b[2]*v+c[2]*w


def pole(measure: list[Point], physical: list[Point], triangles: list[Triangle], rim: set[int],
         axes: Sequence[int], deadline: float | None) -> Pole | None:
    """Heights from the rim (0) to the surface's deepest point (1), which becomes a vertex.

    The depth rises evenly from the rim inward along the surface (its Laplacian is constant), so
    a part folded back toward the rim is no less deep. With mirror `axes` the tip lies on all of
    their planes.
    """
    count = len(measure)
    joined = ties(measure, triangles, {}, deadline)
    zero: dict[int, Triple] = {v: (0., 0., 0.) for v in rim}
    depth = [p[0] for p in solve(count, joined, zero, deadline, source=vertex_areas(measure, triangles))]
    used = sorted({v for tri in triangles for v in tri})
    eligible = [v for v in used if v not in rim and depth[v] > 0 and all(measure[v][axis] == 0 for axis in axes)]
    if not eligible:
        return None
    # Equally deep points differ by the refinement's error. One fixed direction picks among them.
    farthest = max(depth[v] for v in eligible)
    top = max((v for v in eligible if depth[v] >= farthest*.99),
              key=lambda v: measure[v][0]+.618*measure[v][1]+.414*measure[v][2])
    level = depth[top]*DEEPEST
    around: dict[int, list[int]] = {}
    for t, tri in enumerate(triangles):
        for v in tri:
            around.setdefault(v, []).append(t)
    deep: set[int] = set()
    pending, seen = [top], {top}
    while pending:
        for t in around[pending.pop()]:
            deep.add(t)
            for v in triangles[t]:
                if v not in seen and depth[v] >= level:
                    seen.add(v)
                    pending.append(v)
    region = sorted(deep)
    def corners(t: int) -> tuple[Point, Point, Point]:
        a, b, c = triangles[t]
        return measure[a], measure[b], measure[c]
    center = centroid_above([corners(t) for t in region],
                            [(depth[triangles[t][0]], depth[triangles[t][1]], depth[triangles[t][2]]) for t in region],
                            level)
    if center is None:
        return None
    best: Nearest | None = None
    for t in region:
        tri = triangles[t]
        # On a mirror plane, only the corners on every plane carry the tip.
        on = [all(measure[v][axis] == 0 for axis in axes) for v in tri]
        if sum(on) == 0:
            continue
        kept = [v if ok else tri[on.index(True)] for v, ok in zip(tri, on)]
        found = nearest(center, (measure[kept[0]], measure[kept[1]], measure[kept[2]]), t)
        weights = [0., 0., 0.]
        for k, weight in enumerate(found.weights):
            weights[k if on[k] else on.index(True)] += weight
        if best is None or found.gap < best.gap:
            best = Nearest(t, (weights[0], weights[1], weights[2]), found.gap)
    if best is None:
        return None
    # A place beside a corner or side is on it: splitting there would only leave slivers.
    near = [w if w > 1e-3 else 0. for w in best.weights]
    total = sum(near)
    weights = near[0]/total, near[1]/total, near[2]/total
    tri = triangles[best.triangle]
    points, original, tris = measure.copy(), physical.copy(), triangles.copy()
    whole = [v for v, w in zip(tri, weights) if w == 1.]
    if whole:
        tip = whole[0]
        if tip in rim:
            return None
    else:
        tip = count
        a, b, c = tri
        for rows in (points, original):
            rows.append(single(blend((rows[a], rows[b], rows[c]), weights)))
        # The tip divides its triangle, or the two that share the side it is on.
        open_side = {v for v, w in zip(tri, weights) if w > 0}
        divided = [best.triangle] if len(open_side) == 3 else [t for t, other in enumerate(triangles)
                                                               if open_side <= set(other)]
        for t in divided:
            x, y, z = triangles[t]
            pieces = [(p, q, tip) for p, q in ((x, y), (y, z), (z, x)) if not {p, q} == open_side]
            tris[t] = pieces[0]
            tris.extend(pieces[1:])
        joined = ties(points, tris, {}, deadline)
    fixed = {**zero, tip: (1., 0., 0.)}
    heights = [p[0] for p in solve(len(points), joined, fixed, deadline)]
    return Pole(points, original, tris, heights, tip)


@dataclass(slots=True)
class Winding:
    """Which corners lie past the seam of a closed band, where a value that winds around it
    gains one turn."""
    lifts: dict[Side, int] = field(default_factory=dict[Side, int])
    # The gain from the first vertex of an edge to the second, where it is not zero.
    gains: dict[Edge, int] = field(default_factory=dict[Edge, int])


def route(mesh: RowMesh, measure: Sequence[Point], start: int, end: int, border: set[int],
          deadline: float | None) -> list[int]:
    """The shortest edge path between two border vertices that touches the border nowhere else."""
    neighbors: dict[int, set[int]] = {}
    for a, b, c in mesh.triangles:
        for u, v in ((a, b), (b, c), (c, a)):
            neighbors.setdefault(u, set()).add(v)
            neighbors.setdefault(v, set()).add(u)
    cost = {start: 0.}
    parent: dict[int, int] = {}
    heap = [(0., start)]
    while heap:
        check_deadline(deadline, STAGE)
        reached, v = heappop(heap)
        if v == end:
            break
        if reached > cost[v]:
            continue
        for w in sorted(neighbors.get(v, ())):
            following = reached+distance(measure[v], measure[w])
            if (w == end or w not in border) and following < cost.get(w, inf):
                cost[w] = following
                parent[w] = v
                heappush(heap, (following, w))
    if end not in parent:
        raise CircleRetry('This layout could not connect its two chosen border vertices through '
                          + 'the band without following either border.')
    path = [end]
    while path[-1] != start:
        path.append(parent[path[-1]])
    return path[::-1]


def seam(mesh: RowMesh, path: Sequence[int], late: set[int]) -> Winding:
    """Lift the corners on one side of an edge path across a closed band: the side where the
    border comes back to the path's first vertex from the vertices `late` in its turn. Values
    solved with these lifts do not depend on the path, only on how it winds around the band."""
    walls = {edge(a, b) for a, b in zip(path, path[1:])}
    members = set(path)
    across = links(mesh.triangles)
    result = Winding()
    first = next((t for t, tri in enumerate(mesh.triangles) for i in range(3)
                  if across[t][i] is None and path[0] in (tri[i], tri[(i+1) % 3])
                  and (tri[i] in late or tri[(i+1) % 3] in late)), None)
    if first is None:
        raise CircleRetry('This layout could not trace consistent rows between the two fixed borders.')
    pending, seen = [first], {first}
    while pending:
        t = pending.pop()
        tri = mesh.triangles[t]
        for i in range(3):
            a, b = tri[i], tri[(i+1) % 3]
            if a in members:
                result.lifts[Side(t, i)] = 1
            if (a in members) != (b in members):
                result.gains[edge(a, b)] = 1 if max(a, b) in members else -1
            other = across[t][i]
            if (other is not None and other.triangle not in seen and (a in members or b in members)
                    and edge(a, b) not in walls):
                seen.add(other.triangle)
                pending.append(other.triangle)
    return result

@dataclass(slots=True)
class Ground:
    """A refined surface with its small bumps smoothed away, and its border's vertices."""
    mesh: RowMesh
    measure: list[Point]
    # The polygon each triangle of `mesh` is part of.
    polygons: list[int]
    border: set[int]
    joined: list[Tie] | None = None

    def ties(self, deadline: float | None) -> list[Tie]:
        """The smoothed surface's weights, found once for every field on it."""
        if self.joined is None:
            self.joined = ties(self.measure, self.mesh.triangles, {}, deadline)
        return self.joined


def ground(points: Sequence[Sequence[float] | Vector], polygons: Sequence[Sequence[int]],
           axes: Sequence[int], deadline: float | None,
           unsplit: AbstractSet[Edge] = NO_EDGES) -> Ground:
    """Prepare faces for rows. Mirror seams on the `axes` planes stay where they are, and the
    edges in `unsplit` stay whole."""
    placed = [single(p) for p in points]
    triangles: list[Triangle] = []
    owners: list[int] = []
    for owner, face in enumerate(polygons):
        if len(face) == 3:
            triangles.append((face[0], face[1], face[2]))
        else:
            triangles.extend((face[i], face[j], face[k])
                             for i, j, k in triangle_indices([Vector(placed[v]) for v in face]))
        owners.extend([owner]*(len(triangles)-len(owners)))
    mesh = refine(placed, triangles, deadline, unsplit)
    border = {v for key in open_edges(mesh.triangles) for v in key}
    return Ground(mesh, smoothed(mesh, border, axes, MIRROR_DISTANCE, deadline),
                  [owners[t] for t in mesh.parents], border)
