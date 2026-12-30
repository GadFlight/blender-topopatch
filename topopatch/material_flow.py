# SPDX-License-Identifier: CC0-1.0
"""Coordinate rows through adjoining material regions before fitting their interiors."""
from collections import defaultdict
from dataclasses import dataclass
from itertools import pairwise
from math import dist, isfinite, sqrt
from mathutils import Vector
from .adaptive_topology import Point
from .geometry_core import check_deadline
from .fill_score import dot, sub
from .material_crossings import Layout, arcs
from .material_plan import domain_loops, face_edges
from .row_mesh import Edge, edge
from .seam_crossings import stations, unit

type Crossings = dict[Point,Point]


@dataclass(frozen=True, slots=True)
class PlannedPath:
    """One interface curve's vertices, the stations to resample it with, and whether it
    closes on itself (native `PlannedPath`)."""
    vertices: list[int]
    stations: int
    closed: bool


@dataclass(frozen=True, slots=True)
class Plan:
    """Station counts for every interface curve of a layout (native `material_flow::Plan`)."""
    paths: list[PlannedPath]
    coordinated: bool
    mismatches: int
    """Nested regions whose two borders still get different counts."""
    width: float
    island: bool


@dataclass(frozen=True, slots=True)
class Side:
    """A run of a domain loop along one interface curve, or along the rim, and its edge count."""
    interface: int | None
    segments: int


def sides(ring: list[int], points: tuple[Point,...], owners: dict[Edge,int]) -> list[Side]:
    n = len(ring)
    cuts: list[int] = []
    for i,b in enumerate(ring):
        a,c = ring[i-1],ring[(i+1)%n]
        before,after = owners.get(edge(a,b)),owners.get(edge(b,c))
        if (before!=after or after is None and
                dot(unit(sub(points[b],points[a])),unit(sub(points[c],points[b])))<sqrt(.5)):
            cuts.append(i)
    if not cuts:
        cuts.append(0)
    cuts.append(cuts[0]+n)
    return [Side(owners.get(edge(ring[i],ring[(i+1)%n])),j-i) for i,j in pairwise(cuts)]


def whole(ring: list[int], owners: dict[Edge,int]) -> Side | None:
    """Which curve a domain loop runs along, when it is the same one throughout."""
    ids = {owners.get(edge(a,b)) for a,b in face_edges(ring)}
    return Side(ids.pop(),len(ring)) if len(ids)==1 else None


def mismatches(layout: Layout, rim: int, deadline: float | None) -> int:
    """How many nested material regions have different vertex counts on their two borders
    (native `material_flow::mismatches`). A region between two fixed rims is left out."""
    traced = arcs(layout.points,layout.faces,layout.labels,rim,deadline,single_rim=False)
    if not traced:
        return 0
    owners = {edge(a,b): i for i,path in enumerate(traced.paths.values()) for a,b in pairwise(path)}
    count = 0
    for domain in domain_loops(layout.faces,layout.labels,deadline):
        if len(domain.loops)==2 and len(domain.loops[0])!=len(domain.loops[1]):
            x,y = (whole(loop,owners) for loop in domain.loops)
            count += x is not None and y is not None and not x.interface is y.interface is None
    return count


def unavoidable(choices: list[Plan]) -> int:
    """The fewest mismatches any coordinated plan leaves (native `material_flow::unavoidable`)."""
    return min((plan.mismatches for plan in choices if plan.coordinated),default=0)


def plans(source: Layout, rim: int, width: float, spacing: bool, deadline: float | None) -> list[Plan]:
    points,faces,labels = source.points,source.faces,source.labels
    traced = arcs(points,faces,labels,rim,deadline,single_rim=False)
    if not traced or not traced.paths or not isfinite(width) or width<=0:
        return []
    paths = sorted(traced.paths.items())
    owners: dict[Edge,int] = {}
    ideal: list[float] = []
    for i,(_,path) in enumerate(paths):
        length = 0.
        for a,b in pairwise(path):
            check_deadline(deadline,'planning material borders')
            owners[edge(a,b)] = i
            length += dist(points[a],points[b])
        ideal.append(length/width)
    links: dict[int,list[int]] = defaultdict(list)
    fixed: dict[int,list[int]] = defaultdict(list)

    def couple(a: Side,b: Side) -> None:
        i,j = a.interface,b.interface
        if i is not None and j is not None:
            links[i].append(j)
            links[j].append(i)
        elif i is not None:
            fixed[i].append(b.segments)
        elif j is not None:
            fixed[j].append(a.segments)

    island = False
    nested: list[tuple[Side,Side]] = []
    for domain in domain_loops(faces,labels,deadline):
        loops = domain.loops
        if len(loops)==2:
            x,y = whole(loops[0],owners),whole(loops[1],owners)
            if x and y:
                nested.append((x,y))
                couple(x,y)
        elif len(loops)==1:
            island |= all(v>=rim for v in loops[0])
            parts = sides(loops[0],points,owners)
            if len(parts)==4:
                couple(parts[0],parts[2])
                couple(parts[1],parts[3])
    seen: set[int] = set()
    low,high = [0]*len(paths),[0]*len(paths)
    for start,(key,_) in enumerate(paths):
        if start in seen:
            continue
        group = [start]
        seen.add(start)
        anchors: set[int] = set()
        for i in group:
            check_deadline(deadline,'planning material borders')
            anchors.update(fixed[i])
            for j in links[i]:
                if j not in seen:
                    group.append(j)
                    seen.add(j)
        closed = key.closed
        n = max(int(sum(ideal[i] for i in group)/len(group)+.5),4 if closed else 1)
        if closed:
            n += n%2
        for i in group:
            low[i] = min(anchors,default=n)
            high[i] = max(anchors,default=n)

    def unmatched(counts: list[int]) -> int:
        def size(side: Side) -> int:
            return side.segments if side.interface is None else counts[side.interface]
        return sum(size(x)!=size(y) for x,y in nested if not x.interface is y.interface is None)

    result = [Plan([PlannedPath(p,counts[i],k.closed) for i,(k,p) in enumerate(paths)],True,unmatched(counts),
                   width,island)
              for counts in ([low,high] if low!=high else [low])]
    if spacing and any(k.closed for k,_ in paths):
        for share in (1.,1.2,.85):
            result.append(Plan([PlannedPath(p,int(ideal[i]/share+.5),True) for i,(k,p) in enumerate(paths)
                                if k.closed],False,0,width,island))
    return result


def schedule(crossings: Crossings, path: list[int], points: list[Point]) -> None:
    """The temporary working mesh stores border coordinates in single precision."""
    if path[0]==path[-1]:
        path = [path[-2],*path]
    for i in range(1,len(path)-1):
        v = Vector(points[path[i]])
        key = v.x,v.y,v.z
        crossings[key] = ((0.,0.,0.) if key in crossings else
                          unit(sub(points[path[i+1]],points[path[i-1]])))


def align(crossings: Crossings, layout: Layout, rim: int, deadline: float | None) -> Layout | None:
    """Cancel signed skew across a shared tangent, preserving already continuous oblique rows."""
    points,faces,labels = layout.points,layout.faces,layout.labels
    found = stations(len(points),faces,labels,rim,deadline)
    shifts: dict[int,list[Vector]] = defaultdict(list)
    for station in found.regular:
        check_deadline(deadline,'aligning material crossings')
        v = station.vertex
        t = crossings.get(points[v])
        if t is None:
            continue
        mismatch = station.skew(points,t)*.5
        if abs(mismatch)<1e-6:
            continue
        for u in station.across:
            if u<rim or u in found.shared:
                continue
            sign = -1 if mismatch>0 else 1
            span,w = max(((sign*dot(t,sub(points[w],points[u])),w) for w in found.incident[u] if w!=v),
                         default=(0.,u))
            if span>1e-12:
                step = min(abs(mismatch)*dist(points[u],points[v])/span,.35)
                shifts[u].append((Vector(points[w])-Vector(points[u]))*step)
    if not shifts:
        return None
    adjusted = list(points)
    for u,delta in shifts.items():
        p = Vector(points[u])+sum(delta,Vector())/len(delta)
        adjusted[u] = p.x,p.y,p.z
    return Layout(tuple(adjusted),faces,labels)
