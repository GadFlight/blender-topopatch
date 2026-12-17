# SPDX-License-Identifier: CC0-1.0
"""Stations on a 3D surface, located by following level curves across its triangles.

Two fields are solved on the simplified copy of the selected faces: one rises from the
lower rail to the upper rail and the other runs along them. A station is found by
tracing the level curve of the first field from triangle to triangle and walking that 3D
curve to the wanted position along it. No flattened copy of the surface exists and no
point is looked up in a plane.

Where the second field does not increase along a row (the two fields fold over one
another there), stations are spaced by arc length between the rails' own spacing.

This is the fallback's counterpart of the engine's `surface_field.rs`; keep the two in step.
"""
from bisect import bisect_left
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from heapq import heappop, heappush
from math import atan2, copysign, cos, floor, hypot, inf, sin, sqrt, tau
from struct import pack
from typing import final
import numpy as np
from mathutils import Vector
from .adaptive_topology import Point
from .batch_arrays import Integers
from .geometry_core import CircleRetry, check_deadline, solve_diffusion
from .symmetry import MIRROR_DISTANCE
from .geometry_core import triangle_indices

type Edge = tuple[int, int]
type Triple = tuple[float, float, float]
type Weight = Callable[[Edge], float]

TRACE = 'A generated row could not be followed across the selected surface.'
STAGE = 'following rows across the selected surface'


def single(p: Sequence[float] | Vector) -> Point:
    """Round to the single precision in which mesh coordinates are stored."""
    coords = np.array(p, dtype=np.float32)
    return coords.item(0), coords.item(1), coords.item(2)


def distance(a: Point, b: Point) -> float:
    return sqrt((a[0]-b[0])**2+(a[1]-b[1])**2+(a[2]-b[2])**2)


def lerp(a: Point, b: Point, t: float) -> Point:
    return single((a[0]+(b[0]-a[0])*t, a[1]+(b[1]-a[1])*t, a[2]+(b[2]-a[2])*t))


def edge(a: int, b: int) -> Edge:
    return (a, b) if a < b else (b, a)


def sides(face: Sequence[int]) -> list[Edge]:
    return [(a, face[(i+1) % len(face)]) for i, a in enumerate(face)]


def neighbor_rows(count: int, polygons: Sequence[Sequence[int]]) -> list[list[int]]:
    found: list[set[int]] = [set() for _ in range(count)]
    for face in polygons:
        for a, b in sides(face):
            found[a].add(b)
            found[b].add(a)
    return [sorted(row) for row in found]


def newell(face: Sequence[int], points: Sequence[Point]) -> Triple:
    """Newell's area-weighted normal of a polygon."""
    x = y = z = 0.
    for a, b in sides(face):
        p, q = points[a], points[b]
        x += (p[1]-q[1])*(p[2]+q[2])
        y += (p[2]-q[2])*(p[0]+q[0])
        z += (p[0]-q[0])*(p[1]+q[1])
    return x, y, z


def unit(n: Triple) -> Triple:
    length = sqrt(n[0]*n[0]+n[1]*n[1]+n[2]*n[2])
    return (n[0]/length, n[1]/length, n[2]/length) if length > 0 else n


def simplified(points: list[Point], polygons: Sequence[Sequence[int]], fixed: set[int],
               axes: tuple[int, ...], deadline: float | None) -> list[Point] | None:
    """The selected faces with their small bumps smoothed away.

    Fixed borders, sharp edges and mirror seams keep their positions, and every face
    keeps its correspondence with the source. Whole faces are used, so the result does
    not depend on how each one is split into triangles.
    """
    held = [v in fixed for v in range(len(points))]
    normals: dict[Edge, Triple] = {}
    directions = [[0., 0., 0.] for _ in points]
    for face in polygons:
        check_deadline(deadline, STAGE)
        area = newell(face, points)
        n = unit(area)
        for a, b in sides(face):
            other = normals.get(edge(a, b))
            normals[edge(a, b)] = n
            if other is not None and n[0]*other[0]+n[1]*other[1]+n[2]*other[2] < .8:
                held[a] = held[b] = True
            if any(abs(points[a][k]) <= MIRROR_DISTANCE for k in axes):
                held[a] = True
            for k in range(3):
                directions[a][k] += area[k]
    neighbors = neighbor_rows(len(points), polygons)
    # Move each vertex only along its normal. Sliding it within the surface would change
    # the distances the fields and the row spacing are measured with.
    current: list[Triple] = list(points)
    for _ in range(2):
        check_deadline(deadline, STAGE)
        moved = current.copy()
        for v, adjacent in enumerate(neighbors):
            if not held[v] and adjacent:
                n = unit((directions[v][0], directions[v][1], directions[v][2]))
                p = current[v]
                lift = 0.
                for w in adjacent:
                    q = current[w]
                    for k in range(3):
                        lift += n[k]*(q[k]-p[k])
                lift *= .5/len(adjacent)
                moved[v] = p[0]+n[0]*lift, p[1]+n[1]*lift, p[2]+n[2]*lift
        current = moved
    rounded = [single(p) for p in current]
    # Distinct vertices must stay distinct in the stored precision, signed zeros included.
    used = [pack('3f', *rounded[v]) for v, adjacent in enumerate(neighbors) if adjacent]
    return None if len(set(used)) != len(used) else rounded


def solve(count: int, polygons: Sequence[Sequence[int]], measure: list[Point],
          fixed: dict[int, Triple], squared: bool, deadline: float | None) -> list[Triple] | None:
    """Solve every component of `fixed` over the polygon edges.

    Edges are weighted by inverse length on `measure`, or by its square with `squared`.
    """
    neighbors = neighbor_rows(count, polygons)
    moving = [v for v in range(count) if v not in fixed and neighbors[v]]
    rows = {v: i for i, v in enumerate(moving)}
    diagonal: list[float] = []
    adjacent: list[list[tuple[int, float]]] = []
    rhs: list[Triple] = []
    for v in moving:
        check_deadline(deadline, STAGE)
        total, interior, value = 0., list[tuple[int, float]](), [0., 0., 0.]
        for w in neighbors[v]:
            length = distance(measure[v], measure[w])
            if length == 0:
                return None
            weight = 1/(length*length if squared else length)
            total += weight
            known = fixed.get(w)
            if known is None:
                interior.append((rows[w], weight))
            else:
                for k in range(3):
                    value[k] += weight*known[k]
        diagonal.append(total)
        adjacent.append(interior)
        rhs.append((value[0], value[1], value[2]))
    values: list[Triple] = [(0., 0., 0.)]*count
    for v, p in fixed.items():
        values[v] = p
    if moving:
        solved = solve_diffusion(adjacent, diagonal, rhs, 1e-9, deadline, STAGE)
        for v, (x, y, z) in zip(moving, solved, strict=True):
            values[v] = x, y, z
    return values


def nearest_on_diagonals(q: Sequence[Point]) -> tuple[float, float]:
    """Where diagonals 0-2 and 1-3 of a quad pass nearest each other, as fractions."""
    def sub(a: Point, b: Point) -> Triple:
        return a[0]-b[0], a[1]-b[1], a[2]-b[2]
    def dot(a: Triple, b: Triple) -> float:
        return a[0]*b[0]+a[1]*b[1]+a[2]*b[2]
    d1, d2, r = sub(q[2], q[0]), sub(q[3], q[1]), sub(q[0], q[1])
    a, e, b, c, f = dot(d1, d1), dot(d2, d2), dot(d1, d2), dot(d1, r), dot(d2, r)
    denominator = a*e-b*b
    if a <= 0 or e <= 0 or denominator <= 1e-12*a*e:
        return .5, .5
    s = min(1., max(0., (b*f-c*e)/denominator))
    t = min(1., max(0., (b*s+f)/e))
    return min(1., max(0., (b*t-c)/a)), t


def first_diagonal(q: Sequence[Point]) -> bool:
    """Whether the source tessellation splits this quad between corners 0 and 2."""
    def cross(p: Point, r: Point) -> Triple:
        u, v = [p[k]-q[0][k] for k in range(3)], [r[k]-q[0][k] for k in range(3)]
        return u[1]*v[2]-u[2]*v[1], u[2]*v[0]-u[0]*v[2], u[0]*v[1]-u[1]*v[0]
    m, n = cross(q[1], q[2]), cross(q[3], q[2])
    return not m[0]*n[0]+m[1]*n[1]+m[2]*n[2] > 0.


def cut_path(polygons: Sequence[Sequence[int]], measure: list[Point], lower: Sequence[int],
             upper: Sequence[int], deadline: float | None) -> dict[Edge, int]:
    """The shortest edge path between the first vertices of the two rails."""
    neighbors = neighbor_rows(len(measure), polygons)
    first, last = lower[0], upper[0]
    blocked = {*lower, *upper}-{first, last}
    cost = {first: 0.}
    parent: dict[int, int] = {}
    heap = [(0., first)]
    while heap:
        check_deadline(deadline, STAGE)
        reached, v = heappop(heap)
        if v == last:
            break
        if reached > cost[v]:
            continue
        for w in neighbors[v]:
            following = reached+distance(measure[v], measure[w])
            if w not in blocked and following < cost.get(w, inf):
                cost[w] = following
                parent[w] = v
                heappush(heap, (following, w))
    if last not in parent:
        raise CircleRetry('This layout could not connect its two chosen border vertices through '
                          + 'the band without following either border.')
    path = [last]
    while path[-1] != first:
        path.append(parent[path[-1]])
    path.reverse()
    return {edge(a, b): i for i, (a, b) in enumerate(zip(path, path[1:]))}


@final
class Rail:
    """One fixed border of the field: its vertices in order of increasing position along."""

    def __init__(self, vertices: Sequence[int], points: list[Point], measure: list[Point],
                 closed: bool) -> None:
        count = len(vertices)+closed
        order = [vertices[i % len(vertices)] for i in range(count)]
        arc = [0.]
        for a, b in zip(order, order[1:]):
            arc.append(arc[-1]+distance(measure[a], measure[b]))
        total = max(arc[-1], 5e-324)
        self.points = [points[v] for v in order]
        # Normalized arc length on the simplified surface at each vertex.
        self.arc = [a/total for a in arc]
        self.closed = closed

    def locate(self, along: float) -> tuple[int, float]:
        spans = len(self.points)-1
        along = along % 1. if self.closed else min(1., max(0., along))
        row = along*spans
        i = min(floor(row), spans-1)
        return i, row-i

    def arc_at(self, along: float) -> float:
        i, t = self.locate(along)
        return self.arc[i]+(self.arc[i+1]-self.arc[i])*t

    def point_at(self, along: float) -> Point:
        i, t = self.locate(along)
        return lerp(self.points[i], self.points[i+1], t)


@dataclass(slots=True)
class Row:
    """One traced level curve. A closed row repeats its first point at the end."""
    points: list[Point]
    arc: list[float]
    along: list[float]
    increasing: bool

    def at(self, values: list[float], target: float) -> Point:
        last = len(values)-1
        target = min(values[last], max(values[0], target))
        i = min(last, max(1, bisect_left(values, target)))
        span = values[i]-values[i-1]
        return lerp(self.points[i-1], self.points[i], (target-values[i-1])/span if span > 0 else 0.)


@dataclass(slots=True)
class SurfaceField:
    points: list[Point]
    measure: list[Point]
    triangles: list[tuple[int, int, int]]
    level: list[float]
    # Open: the second field, zero on the left side and one on the right.
    along: list[float] | None
    # Closed: a direction field around the band. With `cut`, rows start where they cross
    # that edge path between the rails and are spaced by arc length alone.
    direction: list[tuple[float, float]]
    reversed: bool
    cut: dict[Edge, int] | None
    rails: tuple[Rail, Rail]
    buckets: list[list[int]]
    indices: Integers
    heights: np.ndarray[tuple[int,...],np.dtype[np.float64]]
    # Rows are spaced by arc length because the second field folds along some row.
    spaced: bool = False
    rows: dict[float, Row] = field(default_factory=dict[float, Row])

    @classmethod
    def open(cls, points: Sequence[Sequence[float] | Vector], polygons: Sequence[Sequence[int]],
             lower: Sequence[int], upper: Sequence[int],
             borders: tuple[Sequence[tuple[int, float]], Sequence[tuple[int, float]]],
             axes: tuple[int, ...], squared: bool, deadline: float | None) -> 'SurfaceField':
        """A field between two open rails.

        `lower` and `upper` run from the left side to the right; `borders` give the left
        and right sides with their heights in [0, 1].
        """
        if len(lower) < 2 or len(upper) < 2:
            raise ValueError('A surface field needs two rails')
        fixed: dict[int, Triple] = {}
        for side, rows in enumerate(borders):
            for v, height in rows:
                fixed[v] = float(side), height, 0.
        for height, rail in enumerate((lower, upper)):
            for i, v in enumerate(rail):
                fixed[v] = i/(len(rail)-1), float(height), 0.
        return cls.build(points, polygons, lower, upper, fixed, None, axes, squared, deadline)

    @classmethod
    def closed(cls, points: Sequence[Sequence[float] | Vector], polygons: Sequence[Sequence[int]],
               lower: Sequence[int], upper: Sequence[int], cut: bool,
               deadline: float | None) -> 'SurfaceField':
        """A field around a closed band between two rings whose first vertices correspond.

        With `cut`, rows are spaced by arc length from the shortest edge path between
        those two vertices, without the direction field.
        """
        if len(lower) < 3 or len(upper) < 3:
            raise ValueError('A closed surface field needs two rings')
        fixed: dict[int, Triple] = {}
        for height, ring in enumerate((lower, upper)):
            for i, v in enumerate(ring):
                angle = i/len(ring)*tau
                fixed[v] = cos(angle), sin(angle), float(height)
        return cls.build(points, polygons, lower, upper, fixed, cut, (), False, deadline)

    @classmethod
    def build(cls, source: Sequence[Sequence[float] | Vector], polygons: Sequence[Sequence[int]],
              lower: Sequence[int], upper: Sequence[int], fixed: dict[int, Triple],
              closed: bool | None, axes: tuple[int, ...], squared: bool,
              deadline: float | None) -> 'SurfaceField':
        points = [single(p) for p in source]
        smoothed = simplified(points, polygons, set(fixed), axes, deadline)
        measure = points.copy() if smoothed is None else smoothed
        values = solve(len(points), polygons, measure, fixed, squared, deadline)
        if values is None:
            measure = points.copy()
            values = solve(len(points), polygons, measure, fixed, squared, deadline)
        if values is None:
            raise CircleRetry('Two connected source vertices have identical positions.')
        # Rows followed across a quad diagonal
        # would differ between mirrored faces, whose diagonals need not correspond. A
        # quad's centre is where its diagonals meet, or nearly meet when it is warped.
        # It takes its position from the diagonal of the source tessellation, so the fan
        # lies exactly on the source triangles, and its field values from both.
        triangles: list[tuple[int, int, int]] = []
        for face in polygons:
            if len(face) == 3:
                triangles.append((face[0], face[1], face[2]))
                continue
            corners = [points[v] for v in face]
            s, t = nearest_on_diagonals(corners) if len(face) == 4 else (0., 0.)
            if not (0 < s < 1 and 0 < t < 1):
                # A centre fan can bridge empty space in a concave source face.
                triangles.extend((face[i], face[j], face[k])
                                 for i, j, k in triangle_indices([Vector(p) for p in corners]))
                continue
            weights = [(1-s)/2, (1-t)/2, s/2, t/2]
            position = [1-s, 0., s, 0.] if first_diagonal(corners) else [0., 1-t, 0., t]
            centre = len(points)
            physical, working = (single([sum(rows[v][k]*w for v, w in zip(face, position))
                                         for k in range(3)]) for rows in (points, measure))
            points.append(physical)
            measure.append(working)
            x, y, z = (sum(values[v][k]*w for v, w in zip(face, weights)) for k in range(3))
            values.append((x, y, z))
            triangles.extend((a, b, centre) for a, b in sides(face))
        check_deadline(deadline, STAGE)
        along: list[float] | None = None
        direction: list[tuple[float, float]] = []
        backward, path = False, None
        if closed is None:
            level, along = [p[1] for p in values], [p[0] for p in values]
        else:
            for x, y, _ in values:
                r = hypot(x, y)
                # Only vertices of the selected faces carry a direction.
                direction.append((x/r, y/r) if r > 0 else (0., 0.))
            if not closed and any(hypot(values[v][0], values[v][1]) < 1e-8
                                  for face in polygons for v in face):
                raise CircleRetry('This layout could not trace consistent rows between the two fixed borders.')
            # A row runs with the faces' winding along its lower side.
            places: dict[int, int] = {}
            for i, v in enumerate(lower):
                _ = places.setdefault(v, i)
            for a, b in (pair for face in polygons for pair in sides(face)):
                at = places.get(a)
                if at is not None and lower[(at+1) % len(lower)] == b:
                    break
                if at is not None and lower[at-1] == b:
                    backward = True
                    break
            if closed:
                path = cut_path(polygons, measure, lower, upper, deadline)
            level = [p[2] for p in values]
        size = min(1024, max(16, int(sqrt(len(triangles)))))
        buckets: list[list[int]] = [[] for _ in range(size)]
        def bucket(x: float) -> int:
            return min(size-1, int(max(0., floor(x*size))))
        for i, tri in enumerate(triangles):
            heights = [level[v] for v in tri]
            lo, hi = min(heights), max(heights)
            if lo < hi:
                for cell in buckets[bucket(lo):bucket(hi)+1]:
                    cell.append(i)
        rails = (Rail(lower, points, measure, closed is not None),
                 Rail(upper, points, measure, closed is not None))
        result = cls(points, measure, triangles, level, along, direction, backward, path, rails,
                     buckets, np.asarray(triangles,dtype=np.int32), np.asarray(level,dtype=np.float64))
        # A fold anywhere changes the spacing rule for every row, so neighbouring rows
        # never mix the two rules.
        for k in range(1, 16):
            try:
                result.spaced |= not result.row(k/16, deadline).increasing
            except CircleRetry:
                pass
        return result

    def row(self, height: float, deadline: float | None) -> Row:
        row = self.rows.get(height)
        if row is None:
            row = self.rows[height] = self.trace(height, deadline)
        return row

    def trace(self, height: float, deadline: float | None) -> Row:
        level = self.level
        size = len(self.buckets)
        following: dict[Edge, Edge] = {}
        entered: set[Edge] = set()
        bucket = self.buckets[min(size-1, int(max(0., floor(height*size))))]
        # Classify all edges of this slice at once. Keep vertex IDs for the walk
        # so equally placed points on separate sheets can never create a join.
        tri: Integers = self.indices[bucket]
        above = self.heights[tri] >= height
        following_above = above[:,[1,2,0]]
        rows,up = np.nonzero(following_above & ~above)
        _,down = np.nonzero(above & ~following_above)
        for i in range(len(rows)):
            t,j,k = rows.item(i),up.item(i),down.item(i)
            rising = edge(tri.item(t,j),tri.item(t,(j+1)%3))
            falling = edge(tri.item(t,k),tri.item(t,(k+1)%3))
            if falling in following or rising in entered:
                raise CircleRetry(TRACE)
            following[falling] = rising
            entered.add(rising)
        check_deadline(deadline, STAGE)
        closed = self.along is None
        if closed:
            start = min(following, default=None)
        else:
            starts = [key for key in following if key not in entered]
            if len(starts) > 1:
                raise CircleRetry(TRACE)
            start = starts[0] if starts else None
        if start is None:
            raise CircleRetry(TRACE)
        keys = [start]
        while (key := following.get(keys[-1])) is not None and key != keys[0]:
            keys.append(key)
            if len(keys) > len(following)+1:
                raise CircleRetry(TRACE)
        if len(keys) != len(following)+(not closed):
            raise CircleRetry(TRACE)
        def weight(key: Edge) -> float:
            return (height-level[key[0]])/(level[key[1]]-level[key[0]])
        if self.along is not None:
            values = self.along
            def value(key: Edge) -> float:
                return values[key[0]]+(values[key[1]]-values[key[0]])*weight(key)
            if value(keys[0]) > value(keys[-1]):
                keys.reverse()
            return self.finish(keys, [value(key) for key in keys], weight)
        if self.reversed:
            keys.reverse()
        def turn(key: Edge) -> float:
            t = weight(key)
            p, q = self.direction[key[0]], self.direction[key[1]]
            return atan2(p[1]+(q[1]-p[1])*t, p[0]+(q[0]-p[0])*t)/tau % 1.
        cut = self.cut
        if cut is not None:
            crossings = [i for i, key in enumerate(keys) if key in cut]
            if not crossings:
                raise CircleRetry(TRACE)
            first = min(crossings, key=lambda i: cut[keys[i]])
        else:
            # Start just after the direction passes through zero.
            turns = [turn(key) for key in keys]
            first = min(range(len(keys)), key=turns.__getitem__)
        keys = keys[first:]+keys[:first]
        keys.append(keys[0])
        along: list[float] = []
        for i, key in enumerate(keys):
            angle = turn(key)
            if i+1 == len(keys):
                angle += 1.
            elif along:
                # Unwrap toward the previous point; a fold shows as a decrease.
                gap = along[-1]-angle
                angle += copysign(floor(abs(gap)+.5), gap)
            along.append(angle)
        row = self.finish(keys, along, weight)
        row.increasing &= cut is None
        return row

    def finish(self, keys: list[Edge], along: list[float], weight: Weight) -> Row:
        working = [lerp(self.measure[a], self.measure[b], weight((a, b))) for a, b in keys]
        arc = [0.]
        for p, q in zip(working, working[1:]):
            arc.append(arc[-1]+distance(p, q))
        total = max(arc[-1], 5e-324)
        # The solver leaves the field uncertain well below this step. Where a row passes
        # close to a vertex, two neighbouring crossings can swap within that uncertainty.
        increasing = all(b >= a-1e-6 for a, b in zip(along, along[1:]))
        if increasing:
            for i in range(1, len(along)):
                along[i] = max(along[i], along[i-1])
        return Row([lerp(self.points[a], self.points[b], weight((a, b))) for a, b in keys],
                   [a/total for a in arc], along, increasing)

    def place(self, along: float, height: float, deadline: float | None) -> Point:
        """The source point at `along` in [0, 1] on the row at `height` in [0, 1]."""
        lower, upper = self.rails
        if height <= 0:
            return lower.point_at(along)
        if height >= 1:
            return upper.point_at(along)
        row = self.row(height, deadline)
        closed = self.along is None
        target = along
        if closed:
            # The direction halfway between the two rings' stations, as their chord
            # blend gives it.
            def station(rail: Rail) -> tuple[float, float]:
                spans = len(rail.points)-1
                at = along % 1.*spans
                i = floor(at)
                t = at-i
                a, b = i/spans*tau, (i+1)/spans*tau
                return cos(a)+(cos(b)-cos(a))*t, sin(a)+(sin(b)-sin(a))*t
            p, q = station(lower), station(upper)
            target = atan2(p[1]*(1-height)+2*q[1]*height, p[0]*(1-height)+2*q[0]*height)/tau % 1.
        if row.increasing and not self.spaced:
            return row.at(row.along, target+1 if closed and target < row.along[0] else target)
        a, b = lower.arc_at(along), upper.arc_at(along)
        if closed:
            # Blend the two rings' positions the short way around.
            gap = a-b
            b += copysign(floor(abs(gap)+.5), gap)
        reach = a+(b-a)*height
        if closed:
            # A row found through the direction field starts where that field is zero.
            reach = (reach-(row.along[0] if self.cut is None else 0.)) % 1.
        return row.at(row.arc, reach)
