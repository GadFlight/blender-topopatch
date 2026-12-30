# SPDX-License-Identifier: CC0-1.0
"""Stations on a 3D surface, located by following level curves across its triangles.

Two fields are solved on the refined, smoothed copy of the selected surface (`row_mesh`): one
rises from the lower rail to the upper rail and the other runs along them. A station is found
by tracing the level curve of the first field from triangle to triangle and walking that 3D
curve to the wanted position along it. No flattened copy of the surface exists and no point is
looked up in a plane.

Around a closed band the second field counts turns. It is solved as a value that gains one
turn across a seam, so it depends on how the seam winds around the band but not on its place.

Where the second field does not increase along a row (the two fields fold over one
another there), stations are spaced by arc length between the rails' own spacing.

This is the fallback's counterpart of the Rust helper's `surface_field.rs`; keep the two in step.
"""
from bisect import bisect_left
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from itertools import accumulate
from math import floor, sqrt
from typing import final
import numpy as np
from . import row_mesh
from .adaptive_topology import Point
from .batch_arrays import Integers
from .geometry_core import CircleRetry, check_deadline
from .row_mesh import Edge, Ground, Triple, distance, edge, single

type Weight = Callable[[Edge], float]
type Doubles = np.ndarray[tuple[int, ...], np.dtype[np.float64]]


def halfway(a: Triple, b: Triple) -> Triple:
    return (a[0]+b[0])/2, (a[1]+b[1])/2, 0.


def around(a: Triple, b: Triple) -> Triple:
    """Halfway between two turns, the short way around."""
    return (a[0]+b[0]+row_mesh.whole(a[0]-b[0]))/2 % 1., (a[1]+b[1])/2, 0.


@dataclass(frozen=True, slots=True)
class SideStation:
    """A side vertex of an open field and its height in [0, 1] (native `SideStation`). On a mirror
    plane it has none: rows cross the plane squarely where the surface puts them."""
    vertex: int
    height: float | None


@dataclass(frozen=True, slots=True)
class Station:
    """A position on a rail: its segment and the fraction along it (native `Station`)."""
    segment: int
    fraction: float


TRACE = 'A generated row could not be followed across the selected surface.'
STAGE = 'following rows across the selected surface'


def lerp(a: Point, b: Point, t: float) -> Point:
    return single((a[0]+(b[0]-a[0])*t, a[1]+(b[1]-a[1])*t, a[2]+(b[2]-a[2])*t))


# How far back the second field may step along a row, in columns of the border with the most.
LEVELED = .1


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

    def locate(self, along: float) -> Station:
        spans = len(self.points)-1
        along = along % 1. if self.closed else min(1., max(0., along))
        row = along*spans
        i = min(floor(row), spans-1)
        return Station(i, row-i)

    def arc_at(self, along: float) -> float:
        at = self.locate(along)
        i, t = at.segment, at.fraction
        return self.arc[i]+(self.arc[i+1]-self.arc[i])*t

    def point_at(self, along: float) -> Point:
        at = self.locate(along)
        i, t = at.segment, at.fraction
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

    def turn_start(self) -> float:
        """How far along a closed row its turn starts."""
        i = max((i for i in range(len(self.along)-1) if self.along[i] < 1 <= self.along[i+1]), default=None)
        if i is None:
            raise CircleRetry(TRACE)
        a, b = self.along[i], self.along[i+1]
        return self.arc[i]+(self.arc[i+1]-self.arc[i])*(1-a)/(b-a)


@dataclass(slots=True)
class SurfaceField:
    points: list[Point]
    measure: list[Point]
    triangles: list[tuple[int, int, int]]
    level: list[float]
    # The second field. Open: zero on the left side and one on the right. Closed: turns around
    # the band, from zero where the rails start.
    along: list[float]
    # Of a closed field, how much `along` gains over the edges that cross where a turn ends.
    gains: dict[Edge, int] | None
    rails: tuple[Rail, Rail]
    buckets: list[list[int]]
    indices: Integers
    heights: Doubles
    # The second field folds along some row, so every row is spaced by arc length.
    folded: bool = False
    rows: dict[float, Row] = field(default_factory=dict[float, Row])

    @classmethod
    def open(cls, ground: Ground, lower: Sequence[int], upper: Sequence[int],
             borders: tuple[Sequence[SideStation], Sequence[SideStation]],
             deadline: float | None) -> 'SurfaceField':
        """A field between two open rails.

        `lower` and `upper` run from the left side to the right; `borders` give the left
        and right sides with their heights in [0, 1].
        """
        if len(lower) < 2 or len(upper) < 2:
            raise ValueError('A surface field needs two rails')
        fixed: dict[int, Triple] = {}
        for side, rows in enumerate(borders):
            for station in rows:
                fixed[station.vertex] = float(side), station.height or 0., 0.
        for height, rail in enumerate((lower, upper)):
            for i, v in enumerate(rail):
                fixed[v] = i/(len(rail)-1), float(height), 0.
        def solve(fixed: dict[int, Triple]) -> list[Triple]:
            return row_mesh.solve(len(ground.measure), ground.ties(deadline),
                                  ground.mesh.spread(fixed, halfway), deadline)
        values = solve(fixed)
        if any(station.height is None for rows in borders for station in rows):
            ends = {*lower, *upper}
            heights = solve({v: p for v, p in fixed.items() if v in ends})
            values = [(p[0], q[1], 0.) for p, q in zip(values, heights, strict=True)]
        return cls.build(ground, lower, upper, values, None, deadline)

    @classmethod
    def closed(cls, ground: Ground, lower: Sequence[int], upper: Sequence[int],
               deadline: float | None) -> 'SurfaceField':
        """A field around a closed band between two rings whose first vertices correspond."""
        if len(lower) < 3 or len(upper) < 3:
            raise ValueError('A closed surface field needs two rings')
        fixed: dict[int, Triple] = {}
        for height, ring in enumerate((lower, upper)):
            for i, v in enumerate(ring):
                fixed[v] = i/len(ring), float(height), 0.
        fixed = ground.mesh.spread(fixed, around)
        path = row_mesh.route(ground.mesh, ground.measure, lower[0], upper[0], ground.border, deadline)
        winding = row_mesh.seam(ground.mesh, path, {v for v, p in fixed.items() if p[0] > .5})
        joined = row_mesh.ties(ground.measure, ground.mesh.triangles, winding.lifts, deadline)
        values = row_mesh.solve(len(ground.measure), joined, fixed, deadline, winding=1.)
        return cls.build(ground, lower, upper, values, winding.gains, deadline)

    @classmethod
    def build(cls, ground: Ground, lower: Sequence[int], upper: Sequence[int], values: list[Triple],
              gains: dict[Edge, int] | None, deadline: float | None) -> 'SurfaceField':
        points, measure, triangles = ground.mesh.points, ground.measure, ground.mesh.triangles
        level = [p[1] for p in values]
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
        closed = gains is not None
        result = cls(points, measure, triangles, level, [p[0] for p in values], gains,
                     (Rail(lower, points, measure, closed), Rail(upper, points, measure, closed)),
                     buckets, np.asarray(triangles,dtype=np.int32), np.asarray(level,dtype=np.float64))
        # A fold anywhere changes the spacing rule for every row, so neighbouring rows
        # never mix the two rules.
        for k in range(1, 16):
            try:
                result.folded |= not result.row(k/16, deadline).increasing
            except CircleRetry:
                pass
        return result

    def travel(self, steps: int, deadline: float | None) -> list[float]:
        """The mean surface distance from the lower border to each of `steps + 1` even
        heights, as a fraction of the whole. Between two level curves it grows by the area
        they enclose over their length."""
        def lengths(vectors: Doubles) -> Doubles:
            return np.asarray(np.linalg.norm(vectors, axis=1), dtype=np.float64)
        order = np.argsort(self.heights[self.indices], axis=1, kind='stable')
        ranked = np.take_along_axis(self.indices, order, axis=1)
        measure = np.asarray(self.measure, dtype=np.float64)
        lowest, second, top = (ranked[:,k] for k in range(3))
        low_level, middle_level, high_level = (self.heights[v] for v in (lowest, second, top))
        first, between, last = (measure[v] for v in (lowest, second, top))
        doubled = lengths(np.asarray(np.cross(between-first, last-first), dtype=np.float64))
        travel = [0.]
        size = len(self.buckets)
        for step in range(steps):
            check_deadline(deadline, STAGE)
            height = (step+.5)/steps
            tri = np.asarray(self.buckets[min(size-1, int(height*size))], dtype=np.intp)
            tri = tri[(low_level[tri] < height) & (height < high_level[tri])]
            low, middle, high = low_level[tri], middle_level[tri], high_level[tri]
            a, b, c = first[tri], between[tri], last[tri]
            below = height < middle
            share = np.where(below, height-low, high-height)/np.where(below, middle-low, high-middle)
            crossing = a+(c-a)*((height-low)/(high-low))[:,None]
            outer = np.where(below[:,None], a, c)
            other = outer+(b-outer)*share[:,None]
            length = float(np.sum(lengths(other-crossing)))
            growth = float(np.sum(doubled[tri]/(high-low)*share))
            travel.append(travel[-1]+(growth/length if length > 0 else 0.))
        total = travel[-1]
        return [t/total for t in travel] if total > 0 else travel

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
        gains, along = self.gains, self.along
        closed = gains is not None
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
        def value(key: Edge) -> float:
            a, b = key
            gain = 0 if gains is None else gains.get(key, 0)
            return along[a]+(along[b]+gain-along[a])*weight(key)
        if not closed:
            if value(keys[0]) > value(keys[-1]):
                keys.reverse()
            return self.finish(keys, [value(key) for key in keys], weight)
        def unwound(keys: list[Edge]) -> list[float]:
            """The turns made by each point of the row, from its first point's back to it."""
            turns = [value(keys[0]) % 1.]
            for key in (*keys[1:], keys[0]):
                turn = value(key) % 1.
                turns.append(turn+row_mesh.whole(turns[-1]-turn))
            return turns
        turns = unwound(keys)
        if turns[-1] < turns[0]:
            keys.reverse()
        # Start just after the row passes the start of a turn.
        first = min(range(len(keys)), key=lambda i: value(keys[i]) % 1.)
        keys = keys[first:]+keys[:first]
        turns = unwound(keys)
        return self.finish([*keys, keys[0]], turns, weight)

    def finish(self, keys: list[Edge], along: list[float], weight: Weight) -> Row:
        working = [lerp(self.measure[a], self.measure[b], weight((a, b))) for a, b in keys]
        arc = [0.]
        for p, q in zip(working, working[1:]):
            arc.append(arc[-1]+distance(p, q))
        total = max(arc[-1], 5e-324)
        # The weights come from the intrinsic triangulation and the row crosses the surface's own
        # triangles, so the field can step back a little between two crossings. Only a step that
        # a column would notice is a fold; smaller ones are leveled.
        slack = LEVELED/max(len(rail.points)-1 for rail in self.rails)
        increasing = all(b >= a-slack for a, b in zip(accumulate(along, max), along))
        if increasing:
            for i in range(1, len(along)):
                along[i] = max(along[i], along[i-1])
        return Row([lerp(self.points[a], self.points[b], weight((a, b))) for a, b in keys],
                   [a/total for a in arc], along, increasing)

    def place(self, along: float, height: float, deadline: float | None, *, spaced: bool = False) -> Point:
        """The source point at `along` in [0, 1] on the row at `height` in [0, 1]. `spaced` asks
        for rows spaced by arc length."""
        lower, upper = self.rails
        if height <= 0:
            return lower.point_at(along)
        if height >= 1:
            return upper.point_at(along)
        row = self.row(height, deadline)
        closed = self.gains is not None
        if row.increasing and not self.folded and not spaced:
            target = along % 1. if closed else along
            return row.at(row.along, target+1 if closed and target < row.along[0] else target)
        a, b = lower.arc_at(along), upper.arc_at(along)
        if closed:
            # Blend the two rings' positions the short way around.
            b += row_mesh.whole(a-b)
        reach = a+(b-a)*height
        if closed:
            reach = (reach+row.turn_start()) % 1.
        return row.at(row.arc, reach)
