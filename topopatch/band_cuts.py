# SPDX-License-Identifier: CC0-1.0
"""Cut sets for a band surface with any number of borders, or for the half of it on one side
of its mirror planes (Python Code Only), a port of native `band_cuts.rs`.

Each border but the longest sends cuts to the nearest other border, evenly spaced or from its
wide corners. The cut sets that leave only disks are ranked by the corners they leave and
their length.
"""
from collections.abc import Sequence, Set as AbstractSet
from dataclasses import dataclass, field
from enum import Enum
from heapq import heappop, heappush
from math import acos, degrees, floor, inf
from typing import Protocol
import numpy as np
from mathutils import Vector
from .geometry_core import check_deadline
from .row_mesh import Edge, edge
from .symmetry import MIRROR_DISTANCE

type Triangle = tuple[int,int,int]
type Route = list[int]
# How far from the mirror plane across each axis the surface was cut, or none for no plane.
type Planes = list[float | None]

# The evenly spaced cuts each closed border sends out.
SPOKES = (2,3,4)
# A border corner wider than this, in degrees, sends out a cut in the sets that start there.
WIDE = 240.
# Starting positions tried around a border, as shares of the gap between its cuts.
PHASES = 6
# The borders a cut set may start from.
STARTS = 3
# The nearest places on other borders a cut may end.
ENDS = 4
# The best cut sets that are filled.
KEPT = 32
# A cut set's length counts this much beside its corners.
LENGTH_WEIGHT = .5


@dataclass(frozen=True, slots=True)
class Step:
    """A boundary edge from one point to `point`, and its length (native `Step`)."""
    point: int
    length: float


class CutSurface(Protocol):
    """What the cuts need of the surface they divide (native `Surface`)."""
    @property
    def points(self) -> list[Vector]: ...
    @property
    def triangles(self) -> list[Triangle]: ...
    @property
    def neighbors(self) -> list[list[Step]]: ...
    @property
    def on_border(self) -> list[bool]: ...
    def path(self, start: int, end: int, deadline: float | None) -> Route: ...
    def label(self, routes: list[Route], deadline: float | None) -> list[int] | None: ...


def edges(face: Sequence[int]) -> list[Edge]:
    return [edge(a,face[(i+1)%len(face)]) for i,a in enumerate(face)]


def plain_sum(values: Sequence[float]) -> float:
    """Sum in order without compensation, as native `Iterator::sum` does."""
    total = 0.
    for value in values:
        total += value
    return total


def round_away(value: float) -> float:
    """Round half away from zero (native `f64::round`)."""
    lower = floor(value)
    return lower+1 if value-lower>=.5 else lower


def arc_lengths(points: Sequence[Vector], rows: Sequence[int]) -> list[float]:
    result = [0.]
    distance = 0.
    for a,b in zip(rows,rows[1:]):
        distance += (points[a]-points[b]).length
        result.append(distance)
    return result


def closest_station(stations: Sequence[float], target: float, cyclic: bool) -> int:
    def miss(station: float) -> float:
        gap = abs(target-station)
        return min(gap,1.-gap) if cyclic else gap
    return min(range(len(stations)),key=lambda i: miss(stations[i]))


@dataclass(slots=True)
class Half:
    """A part of the surface on one side of a mirror plane (native `Half`)."""
    points: list[Vector]
    # The fixed border row of each point that has one.
    rows: list[int | None]
    triangles: list[Triangle]
    fixed: set[Edge]

    def clip(self, axis: int) -> 'Clipped | None':
        """The part beyond the mirror plane across `axis`, and how far from the plane it starts.

        That is on the plane, unless fixed edges cross it: then the part starts at their nearest
        end, which leaves room for a row of faces across the plane. None when only some of the
        seams have that room.
        """
        tolerance = float(np.float32(MIRROR_DISTANCE))
        at = [p[axis] for p in self.points]
        ends = {v for e in self.fixed for v in e}
        across = any(min(at[a],at[b])< -tolerance and max(at[a],at[b])>tolerance for a,b in self.fixed)
        if across and any(abs(at[v])<=tolerance for v in ends):
            return None
        plane = min(at[v] for v in ends if at[v]>0.) if across else 0.
        side = [(x-plane>tolerance)-(x-plane< -tolerance) for x in at]
        half = Half([],[],[],set())
        kept: dict[int,int] = {}
        cuts: dict[Edge,int] = {}
        def add(p: Vector, row: int | None) -> int:
            half.points.append(p)
            half.rows.append(row)
            return len(half.points)-1
        for tri in self.triangles:
            if all(side[v]<=0 for v in tri):
                continue
            polygon: list[int] = []
            for a,b in zip(tri,tri[1:]+tri[:1]):
                if side[a]>=0:
                    if a not in kept:
                        p = self.points[a].copy()
                        if side[a]==0:
                            p[axis] = plane
                        kept[a] = add(p,self.rows[a])
                    polygon.append(kept[a])
                key = edge(a,b)
                if side[a]*side[b]<0 and key not in self.fixed:
                    if key not in cuts:
                        p,q = (self.points[v] for v in key)
                        t = float(np.float32(np.float32(p[axis]-plane)/np.float32(p[axis]-q[axis])))
                        cut = p+(q-p)*t
                        cut[axis] = plane
                        cuts[key] = add(cut,None)
                    polygon.append(cuts[key])
            half.triangles.extend((polygon[0],polygon[k-1],polygon[k]) for k in range(2,len(polygon)))
        half.fixed = {edge(kept[a],kept[b]) for a,b in self.fixed if a in kept and b in kept}
        return Clipped(half,plane)


@dataclass(frozen=True, slots=True)
class Clipped:
    """The kept side of a surface, and how far from the mirror plane it starts."""
    half: Half
    plane: float


@dataclass(slots=True)
class Arc:
    """Part of one fixed border: all of it, or a run that ends on mirror planes (native `Arc`)."""
    points: list[int]
    closed: bool
    ring: int
    # Each point's share of the length from the first one.
    at: list[float]
    length: float
    # The seams this run ends on.
    beside: set[int] = field(default_factory=set[int])

    def gap(self, i: int, t: float) -> float:
        """How far point `i` is from share `t`."""
        miss = abs(self.at[i]-t)
        return min(miss,1.-miss) if self.closed else miss


@dataclass(slots=True)
class Borders:
    """The borders of the surface: runs of fixed borders, and the seams along mirror planes
    (native `Borders`)."""
    # Every closed border of the surface, in order.
    loops: list[list[int]]
    # The runs along mirror planes, from one fixed border to the next.
    seams: list[list[int]]
    arcs: list[Arc]

    @classmethod
    def trace(cls, points: Sequence[Vector], triangles: Sequence[Triangle], fixed: AbstractSet[Edge],
              rows: Sequence[int | None], rings: Sequence[int], planes: Planes) -> 'Borders | None':
        """Trace the open edges of `triangles`, or none when they do not form closed borders that
        use every fixed edge. `rings` gives the ring of each fixed row."""
        uses: dict[Edge,int] = {}
        for tri in triangles:
            for e in edges(tri):
                uses[e] = uses.get(e,0)+1
        beside: dict[int,list[int]] = {}
        for a,b in sorted(e for e,n in uses.items() if n==1):
            beside.setdefault(a,[]).append(b)
            beside.setdefault(b,[]).append(a)
        if any(len(ends)!=2 for ends in beside.values()) or any(uses.get(e)!=1 for e in fixed):
            return None
        found = cls([],[],[])
        seen: set[int] = set()
        for first in sorted(beside):
            if first in seen:
                continue
            seen.add(first)
            ring = [first]
            following = beside[first][0]
            while following!=first:
                seen.add(following)
                last = ring[-1]
                ring.append(following)
                ends = beside[following]
                following = ends[1] if ends[0]==last else ends[0]
            if not found.split(points,ring,fixed,rows,rings,planes):
                return None
            found.loops.append(ring)
        return found

    def split(self, points: Sequence[Vector], ring: list[int], fixed: AbstractSet[Edge],
              rows: Sequence[int | None], rings: Sequence[int], planes: Planes) -> bool:
        """Divide one closed border into its fixed runs and its seams, if it is made of those."""
        n = len(ring)
        held = [edge(ring[i],ring[(i+1)%n]) in fixed for i in range(n)]
        def along(i: int) -> int:
            """The mirror planes an edge lies on. A seam turns where two planes meet."""
            ends = ring[i%n],ring[(i+1)%n]
            return sum(1<<axis for axis,plane in enumerate(planes) if plane is not None
                       and all(points[v][axis]==plane or rows[v] is not None for v in ends))
        def source(v: int) -> int | None:
            row = rows[v]
            return None if row is None else rings[row]
        # The run starts are the points where a fixed edge meets a seam edge.
        start = next((i for i in range(n) if held[i]!=held[i-1]),None)
        if start is None:
            owner = source(ring[0])
            # A border along the plane alone has no end to start from.
            if not held[0] or owner is None:
                return False
            at = arc_lengths(points,[*ring,ring[0]])
            length = at.pop()
            self.arcs.append(Arc(ring,True,owner,[d/length for d in at],length))
            return True
        first_arc,first_seam = len(self.arcs),len(self.seams)
        i = start
        while i<start+n:
            run = [ring[i%n]]
            kind,plane = held[i%n],along(i)
            if not kind and not plane:
                return False
            while i<start+n and held[i%n]==kind and (kind or plane&along(i)):
                plane &= along(i)
                i += 1
                run.append(ring[i%n])
            if kind:
                owner = source(run[0])
                if owner is None:
                    return False
                at = arc_lengths(points,run)
                length = at[-1]
                self.arcs.append(Arc(run,False,owner,[d/length for d in at],length))
            else:
                self.seams.append(run)
        for arc in self.arcs[first_arc:]:
            ends = {arc.points[0],arc.points[-1]}
            arc.beside = {s for s in range(first_seam,len(self.seams))
                          if ends&{self.seams[s][0],self.seams[s][-1]}}
        return True


class SpotKind(Enum):
    """Where a border point lies: on a fixed run, on a seam, or at the end of an open run, where
    no cut may end."""
    ARC = 1
    SEAM = 2
    CORNER = 3


@dataclass(frozen=True, slots=True)
class Spot:
    """A border point's run and its number among those of its kind (native `Spot`)."""
    kind: SpotKind
    index: int = 0


@dataclass(frozen=True, slots=True)
class Spread:
    """How one cut set is laid out (native `Spread`)."""
    # The cuts a closed border sends out, or none for one from each wide corner.
    spokes: int | None
    start: int
    phase: float
    # Whether cuts move to the nearby border point with the widest corner.
    corners: bool


@dataclass(frozen=True, slots=True)
class Ranked:
    """A cut set and its score; lower is better (native `Ranked`)."""
    score: float
    ends: list[Edge]


class Corners:
    """The surface's corner angles, for the corners a cut leaves (native `Corners`)."""

    def __init__(self, surface: CutSurface) -> None:
        self.surface: CutSurface = surface
        self.touching: dict[int,list[int]] = {}
        self.totals: dict[int,float] = {}
        for t,tri in enumerate(surface.triangles):
            for v in tri:
                if surface.on_border[v]:
                    self.touching.setdefault(v,[]).append(t)

    def angle(self, t: int, v: int) -> float:
        """The angle of triangle `t` at `v`, in degrees."""
        tri = self.surface.triangles[t]
        k = tri.index(v)
        p = self.surface.points[v]
        a,b = self.surface.points[tri[k-2]]-p,self.surface.points[tri[k-1]]-p
        return degrees(acos(max(-1.,min(1.,a.dot(b)/max(a.length*b.length,1e-30)))))

    def total(self, v: int) -> float:
        if v not in self.totals:
            self.totals[v] = plain_sum([self.angle(t,v) for t in self.touching[v]])
        return self.totals[v]

    def beside(self, v: int, w: int) -> float:
        """The angle at `v` on one side of its edge to `w`."""
        toward,used,total = w,set[int](),0.
        while (t:=next((t for t in self.touching[v] if t not in used
                        and toward in self.surface.triangles[t]),None)) is not None:
            used.add(t)
            total += self.angle(t,v)
            toward = next(x for x in self.surface.triangles[t] if x not in (v,toward))
        return total

    @staticmethod
    def cost(angle: float) -> float:
        """What a corner costs a quad fill: how far it is from square or straight, and more where
        it turns past straight."""
        square = 90.*max(round_away(angle/90.),1.)
        return abs(angle-square)/90.+max((angle-180.)/90.,0.)

    def added(self, v: int, w: int) -> float:
        """What ending a cut from `w` at `v` adds to the corners' cost."""
        total,part = self.total(v),self.beside(v,w)
        return self.cost(part)+self.cost(total-part)-self.cost(total)


class Search:
    """The cuts found so far, shared between the cut sets (native `Search`)."""

    def __init__(self, surface: CutSurface, borders: Borders, deadline: float | None) -> None:
        self.surface: CutSurface = surface
        self.borders: Borders = borders
        self.deadline: float | None = deadline
        self.corners: Corners = Corners(surface)
        self.nearest: dict[int,list[int]] = {}
        self.paths: dict[Edge,Route] = {}
        spots = {v:Spot(SpotKind.SEAM,i) for i,seam in enumerate(borders.seams) for v in seam}
        spots.update((v,Spot(SpotKind.ARC,i)) for i,arc in enumerate(borders.arcs) for v in arc.points)
        spots.update((v,Spot(SpotKind.CORNER)) for seam in borders.seams for v in (seam[0],seam[-1]))
        self.spots: dict[int,Spot] = spots

    def ends(self, start: int, arc: int) -> list[int]:
        """The nearest border points a cut from `start` on `arc` may end at, nearest first."""
        if start in self.nearest:
            return self.nearest[start]
        beside = self.borders.arcs[arc].beside
        def allowed(v: int) -> bool:
            spot = self.spots[v]
            return (spot.kind is SpotKind.ARC and spot.index!=arc
                    or spot.kind is SpotKind.SEAM and spot.index not in beside)
        on_border = self.surface.on_border
        distances = {start:0.}
        frontier = [(0.,start)]
        found: list[int] = []
        while frontier:
            check_deadline(self.deadline,'tracing band cuts')
            distance,v = heappop(frontier)
            if distance>distances[v]:
                continue
            if v!=start and on_border[v]:
                found.append(v)
                if len(found)==ENDS:
                    break
                continue
            for step in self.surface.neighbors[v]:
                w = step.point
                if on_border[w] and not allowed(w):
                    continue
                reached = distance+step.length
                if reached<distances.get(w,inf):
                    distances[w] = reached
                    heappush(frontier,(reached,w))
        self.nearest[start] = found
        return found

    def path(self, ends: Edge) -> Route:
        if ends not in self.paths:
            self.paths[ends] = self.surface.path(*ends,self.deadline)
        return self.paths[ends]

    def station(self, arc: Arc, t: float, reach: float) -> int:
        """The point of `arc` at share `t`, or the widest corner within `reach` of it."""
        nearest = closest_station(arc.at,t,arc.closed)
        near = [i for i in range(len(arc.points)) if (i==nearest or arc.gap(i,t)<=reach)
                and (arc.closed or 0<i<len(arc.points)-1)]
        # Whole degrees, so that rounding does not choose between equal corners.
        return min(near,key=lambda i: (-round_away(self.corners.total(arc.points[i])),arc.gap(i,t),i),
                   default=nearest)

    def cuts(self, spread: Spread, emitters: Sequence[int]) -> list[Edge] | None:
        """The cuts `spread` describes, or none when one of them finds no free way."""
        arcs = self.borders.arcs
        used: set[int] = set()
        cuts: list[Edge] = []
        # The places cuts already end on each border.
        taken: list[list[float]] = [[] for _ in arcs]
        waiting = [a for a in emitters if arcs[a].closed]
        if waiting:
            start = spread.start%len(waiting)
            waiting = waiting[start:]+waiting[:start]
        waiting += [a for a in emitters if not arcs[a].closed]
        while waiting:
            # Borders that cuts already reach come before the others.
            index = next((a for a in waiting if arcs[a].closed and taken[a]),waiting[0])
            waiting.remove(index)
            arc = arcs[index]
            # The rows to start from, and how near another cut may already end.
            if spread.spokes is None:
                stations = [i for i in range(len(arc.points)) if (arc.closed or 0<i<len(arc.points)-1)
                            and self.corners.total(arc.points[i])>WIDE]
                near = 1e-9
            else:
                spokes = spread.spokes
                if arc.closed:
                    offset = taken[index][0] if taken[index] else spread.phase/spokes
                    shares = [(offset+j/spokes)%1. for j in range(spokes)]
                else:
                    # A run between mirror planes already has a cut along each of them.
                    shares = [j/(spokes-1) for j in range(1,spokes-1)]
                near = .5/spokes
                stations = [self.station(arc,t,near if spread.corners else 0.) for t in shares]
            for row in stations:
                v,t = arc.points[row],arc.at[row]
                def gap(other: float, t: float = t, closed: bool = arc.closed) -> float:
                    miss = abs(other-t)
                    return min(miss,1.-miss) if closed else miss
                if any(gap(other)<near for other in taken[index]):
                    continue
                for end in self.ends(v,index):
                    if end in used or v in used:
                        continue
                    path = self.path((v,end))
                    if not path or not used.isdisjoint(path):
                        continue
                    used.update(path)
                    cuts.append((v,end))
                    taken[index].append(t)
                    spot = self.spots[end]
                    if spot.kind is SpotKind.ARC:
                        other = arcs[spot.index]
                        taken[spot.index].append(other.at[other.points.index(end)])
                    break
                else:
                    return None
        return cuts

    def score(self, cuts: Sequence[Edge], unit: float) -> float:
        corners = total = longest = 0.
        for ends in cuts:
            path = self.path(ends)
            extent = arc_lengths(self.surface.points,path)[-1]
            total += extent
            longest = max(longest,extent)
            corners += self.corners.added(path[0],path[1])+self.corners.added(path[-1],path[-2])
        return corners+LENGTH_WEIGHT*(total+.35*longest)/unit


def cut_sets(surface: CutSurface, borders: Borders, deadline: float | None) -> list[list[Route]]:
    """The cut sets to fill, best first. A surface that is one disk also stands without cuts."""
    # The longest border receives cuts and sends none.
    lengths: dict[int,float] = {}
    for arc in borders.arcs:
        lengths[arc.ring] = lengths.get(arc.ring,0.)+arc.length
    outer = min(lengths,key=lambda ring: (-lengths[ring],ring),default=None)
    emitters = [a for a,arc in enumerate(borders.arcs) if arc.ring!=outer]
    closed = sum(borders.arcs[a].closed for a in emitters)
    unit = max(lengths.values(),default=0.)/4.
    search = Search(surface,borders,deadline)
    spreads = [Spread(spokes,start,phase/PHASES,corners)
               for spokes in (None,*SPOKES) for corners in ((True,) if spokes is None else (True,False))
               for start in range(min(max(closed,1),STARTS))
               for phase in range(PHASES if closed and spokes is not None else 1)]
    seen: set[tuple[Edge,...]] = set()
    ranked: list[Ranked] = []
    for spread in spreads:
        ends = search.cuts(spread,emitters)
        if ends is None:
            continue
        key = tuple(sorted(edge(a,b) for a,b in ends))
        if key not in seen:
            seen.add(key)
            ranked.append(Ranked(search.score(ends,unit),ends))
    # The sort is stable, so equal scores keep the order they were laid out in.
    ranked.sort(key=lambda found: found.score)
    sets: list[list[Route]] = []
    for found in ranked:
        routes = [search.paths[ends] for ends in found.ends]
        if surface.label(routes,deadline) is not None:
            sets.append(routes)
            if len(sets)==KEPT:
                break
    return sets
