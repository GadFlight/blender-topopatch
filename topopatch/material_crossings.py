# SPDX-License-Identifier: CC0-1.0
"""Fit labeled material interfaces on a replacement with a different crossing count."""
from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass, replace
from itertools import pairwise
from math import dist, inf, isfinite, sqrt
from sys import maxsize
from mathutils import Vector
from .surface_nearest import nearest_point, polygon_tree
from .adaptive_topology import Patch, Point
from .fill_score import dot, sub
from .geometry_core import check_deadline


# Ordered field by field, as native `material_crossings::Layout`: strip layouts are sorted.
@dataclass(frozen=True, order=True, slots=True)
class Layout:
    """A fill with a material slot label per face (native `material_crossings::Layout`)."""
    points: tuple[Point,...]
    faces: tuple[tuple[int,...],...]
    labels: tuple[int,...]


# Field order is the map order (native `ArcKey`).
@dataclass(frozen=True, order=True, slots=True)
class ArcKey:
    """One interface curve: the labels it separates (`low < high`), its end anchors
    (`first <= last`; `maxsize` for a closed curve) and which of several such curves it is."""
    low: int
    high: int
    first: int
    last: int
    instance: int

    @property
    def closed(self) -> bool:
        return self.first==maxsize

    def same_ends(self, other: 'ArcKey') -> bool:
        """Both keys name curves between the same labels and anchors, whatever their instance."""
        return (self.low,self.high,self.first,self.last)==(other.low,other.high,other.first,other.last)


@dataclass(frozen=True, slots=True)
class Arcs:
    """The interface curves by key, and the label of each rim edge in order (native `Arcs`)."""
    paths: dict[ArcKey,list[int]]
    rim_slots: list[int]


def arcs(points: tuple[Point,...], faces: tuple[tuple[int,...],...], slots: tuple[int,...], rim: int,
         deadline: float | None, *, single_rim: bool = True) -> Arcs | None:
    owners: dict[tuple[int,int],list[int]] = defaultdict(list)
    for face,slot in zip(faces,slots,strict=True):
        check_deadline(deadline,'tracing material interfaces')
        for a,b in pairwise(face+face[:1]):
            owners[min(a,b),max(a,b)].append(slot)
    border: list[int] = []
    for a in range(rim if single_rim else 0):
        b = (a+1)%rim
        labels = owners[min(a,b),max(a,b)]
        if len(labels)!=1:
            return None
        border.append(labels[0])
    neighbors: dict[int,list[tuple[int,int,int]]] = defaultdict(list)
    for (a,b),labels in owners.items():
        if len(labels)>2:
            return None
        if len(set(labels))==2:
            x,y = sorted(labels)
            neighbors[a].append((b,x,y))
            neighbors[b].append((a,x,y))
    junctions = sorted((sorted(n[1:] for n in ns),points[v],v) for v,ns in neighbors.items()
                       if v>=rim and (len(ns)!=2 or ns[0][1:]!=ns[1][1:]))
    anchors = {v:v for v in neighbors if v<rim}
    anchors.update((v,rim+i) for i,(_,_,v) in enumerate(junctions))
    paths: dict[ArcKey,list[int]] = {}
    used: set[tuple[int,int]] = set()
    for start in (*sorted(anchors),*sorted(neighbors)):
        for first,x,y in sorted(neighbors[start]):
            edge = min(start,first),max(start,first)
            if edge in used:
                continue
            used.add(edge)
            path = [start]
            v = first
            while v!=start and v not in anchors:
                ns = neighbors[v]
                nxt = ns[1][0] if ns[0][0]==path[-1] else ns[0][0]
                edge = min(v,nxt),max(v,nxt)
                if edge in used:
                    return None
                used.add(edge)
                path.append(v)
                v = nxt
            path.append(v)
            a,b = anchors.get(start,maxsize),anchors.get(v,maxsize)
            key = ArcKey(x,y,min(a,b),max(a,b),0)
            while key in paths:
                if a!=maxsize or b!=maxsize:
                    return None
                key = replace(key,instance=key.instance+1)
            paths[key] = path if a<=b else path[::-1]
    return Arcs(paths,border)


def d2(a: Point,b: Point) -> float:
    d = sub(a,b)
    return dot(d,d)


def mix(a: Point,b: Point,t: float) -> Point:
    return a[0]+t*(b[0]-a[0]),a[1]+t*(b[1]-a[1]),a[2]+t*(b[2]-a[2])


def fit(old: Sequence[Point],target: Sequence[Point],deadline: float | None) -> list[Point] | None:
    """Fit increasing stations along the old polyline (`material_crossings::fit`).

    A chord is admissible only if the whole skipped subarc lies in its tolerance tube.
    Distances avoid math.dist, whose extra precision can break ties differently from Rust."""
    if len(old)<2 or len(target)<2:
        return None
    parts = max(2,-(-len(target)//(len(old)-1)))
    n = (len(old)-1)*parts+1
    if n>513:
        return None
    stations: list[Point] = []
    limits: list[float] = []
    for i,(p,q) in enumerate(pairwise(old)):
        length = sqrt(d2(p,q))
        if length<=1e-12:
            return None
        for j in range(parts):
            stations.append(mix(p,q,j/parts))
            adjacent = sqrt(d2(old[i-1],old[i])) if j==0 and i>0 else length
            limit = .01*(length+adjacent)
            limits.append(limit*limit)
    stations.append(old[-1])
    limits.append(0.)
    links: list[list[int]] = [[] for _ in range(n)]
    for j in range(1,n):
        check_deadline(deadline,'fitting material curves')
        for i in range(j-1,-1,-1):
            d = sub(stations[j],stations[i])
            span = dot(d,d)
            if span<=0.:
                continue
            for k in range(i+1,j):
                # Clamp keeps a NaN, as Rust's f64::clamp does.
                t = min(max(dot(sub(stations[k],stations[i]),d)/span,0.),1.)
                s = stations[i]
                if not d2(stations[k],(s[0]+t*d[0],s[1]+t*d[1],s[2]+t*d[2]))<=limits[k]:
                    break
            else:
                links[j].append(i)
    costs = [inf]*n
    costs[0] = 0.
    parents = [[0]*n for _ in target]
    for k in range(1,len(target)):
        check_deadline(deadline,'placing material crossings')
        following = [inf]*n
        for j in range(k,n-(len(target)-k)+1):
            best = inf
            for i in links[j]:
                if costs[i]<best:
                    best = costs[i]
                    parents[k][j] = i
            following[j] = best+d2(stations[j],target[k])
        costs = following
    if not isfinite(costs[n-1]):
        return None
    result = list(target)
    j = n-1
    for k in range(len(target)-1,0,-1):
        result[k] = stations[j]
        j = parents[k][j]
    result[0] = old[0]
    return result


def candidate(source: Layout, trial: Patch, deadline: float | None) -> Layout | None:
    points,faces,slots = source.points,source.faces,source.labels
    rim = trial.boundary
    if points[:rim]!=trial.points[:rim]:
        return None
    before = arcs(points,faces,slots,rim,deadline)
    if before is None or not before.paths:
        return None
    indexed = polygon_tree(points,faces)
    tree, owners = indexed.tree, indexed.owners
    labels: list[int] = []
    for face in trial.faces:
        check_deadline(deadline,'locating material domains')
        center = sum((Vector(trial.points[v]) for v in face),Vector())/len(face)
        row = nearest_point(tree,center).index
        if row is None:
            return None
        labels.append(slots[owners[row]])
    after = arcs(trial.points,trial.faces,tuple(labels),rim,deadline)
    if after is None or before.rim_slots!=after.rim_slots or before.paths.keys()!=after.paths.keys():
        return None
    fitted = list(trial.points)
    for key,path in before.paths.items():
        matched=key
        if key.closed:
            def curve_center(coords: tuple[Point,...], ids: list[int]) -> Vector:
                weighted=Vector()
                length=0.
                for i,j in pairwise(ids):
                    a,b=Vector(coords[i]),Vector(coords[j])
                    w=(a-b).length
                    weighted+=(a+b)*(.5*w)
                    length+=w
                return weighted/max(length,1e-30)
            at=curve_center(points,path)
            matched=min((k for k in after.paths if k.same_ends(key)),
                        key=lambda k:(at-curve_center(trial.points,after.paths[k])).length_squared)
        other = after.paths.pop(matched)
        if key.first==key.last:
            cycle = other[:-1]
            if key.closed:
                path = path[:-1]
                def bend(i: int) -> tuple[int,Point]:
                    center = Vector(points[path[i]])
                    a = Vector(points[path[i-1]])-center
                    b = Vector(points[path[(i+1)%len(path)]])-center
                    # Equal corners differ only by rounding, which must not pick among them.
                    return round(a.normalized().dot(b.normalized())*1e4),points[path[i]]
                corner = max(range(len(path)),key=bend)
                path = path[corner:]+path[:corner]+[path[corner]]
                start = min(range(len(cycle)),key=lambda i:dist(points[path[0]],trial.points[cycle[i]]))
                cycle = cycle[start:]+cycle[:start]
            other = cycle+cycle[:1]
            def cost(order: list[int]) -> float:
                return sum(dist(points[path[i*(len(path)-1)//(len(order)-1)]],trial.points[order[i]])**2
                           for i in range(1,len(order)-1))
            if cost(other[::-1])<cost(other):
                other = other[::-1]
        placed = fit([points[i] for i in path],[trial.points[i] for i in other],deadline)
        if placed is None:
            return None
        for i,p in zip(other,placed,strict=True):
            fitted[i] = p
    for face in trial.faces:
        def normal(coords: tuple[Point,...] | list[Point]) -> Vector:
            base = Vector(coords[face[0]])
            return sum(((Vector(coords[a])-base).cross(Vector(coords[b])-base)
                        for a,b in pairwise(face[1:])),Vector())
        if normal(trial.points).dot(normal(fitted))<=0:
            return None
    return Layout(tuple(fitted),trial.faces,tuple(labels))
