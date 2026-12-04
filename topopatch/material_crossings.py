"""Fit labeled material interfaces on a replacement with a different crossing count."""
from collections import defaultdict
from itertools import pairwise
from math import dist
from sys import maxsize
from mathutils import Vector
from mathutils.bvhtree import BVHTree
from .adaptive_topology import Patch, Point
from .analysis_engine import current_engine, using_native
from .geometry_core import check_deadline, native_call, remaining_seconds

type Layout = tuple[tuple[Point,...],tuple[tuple[int,...],...],tuple[int,...]]
type Key = tuple[int,int,int,int]


def arcs(points: tuple[Point,...], faces: tuple[tuple[int,...],...], slots: tuple[int,...], rim: int,
         deadline: float | None) -> tuple[dict[Key,list[int]],list[int]] | None:
    owners: dict[tuple[int,int],list[int]] = defaultdict(list)
    for face,slot in zip(faces,slots,strict=True):
        check_deadline(deadline,'tracing material interfaces')
        for a,b in pairwise(face+face[:1]):
            owners[min(a,b),max(a,b)].append(slot)
    border: list[int] = []
    for a in range(rim):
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
    paths: dict[Key,list[int]] = {}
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
            key = x,y,min(a,b),max(a,b)
            if key in paths:
                return None
            paths[key] = path if a<=b else path[::-1]
    return paths,border


def fit(old: list[Point], target: list[Point], deadline: float | None) -> list[Point] | None:
    parts = max(2,(len(target)+len(old)-2)//(len(old)-1))
    n = (len(old)-1)*parts+1
    if n>513:
        return None
    stations: list[Point] = []
    limits: list[float] = []
    lengths = [dist(a,b) for a,b in pairwise(old)]
    if min(lengths)<=1e-12:
        return None
    for i,(a,b) in enumerate(pairwise(old)):
        for j in range(parts):
            t = j/parts
            stations.append((a[0]+t*(b[0]-a[0]),a[1]+t*(b[1]-a[1]),a[2]+t*(b[2]-a[2])))
            limits.append((.01*(lengths[i]+lengths[i-1 if i and not j else i]))**2)
    stations.append(old[-1])
    links: list[list[int]] = [[] for _ in stations]
    for j in range(1,n):
        check_deadline(deadline,'fitting material curves')
        x,y,z = stations[j]
        for i in range(j-1,-1,-1):
            a,b,c = stations[i]
            u,v,w = x-a,y-b,z-c
            den = u*u+v*v+w*w
            if den==0:
                continue
            for k in range(i+1,j):
                dx,dy,dz = stations[k][0]-a,stations[k][1]-b,stations[k][2]-c
                t = min(1.,max(0.,(dx*u+dy*v+dz*w)/den))
                if (dx-t*u)**2+(dy-t*v)**2+(dz-t*w)**2>limits[k]:
                    break
            else:
                links[j].append(i)
    costs = [0.]+[float('inf')]*(n-1)
    parents: list[list[int]] = []
    for k,point in enumerate(target[1:],1):
        check_deadline(deadline,'placing material crossings')
        parent = [0]*n
        following = [float('inf')]*n
        for j in range(k,n-(len(target)-k)+1):
            if links[j]:
                i = min(links[j],key=costs.__getitem__)
                parent[j] = i
                following[j] = costs[i]+dist(stations[j],point)**2
        parents.append(parent)
        costs = following
    if costs[-1]==float('inf'):
        return None
    j = n-1
    result: list[Point] = []
    for parent in reversed(parents):
        result.append(stations[j])
        j = parent[j]
    return [old[0],*reversed(result)]


def candidate(source: Layout, trial: Patch, deadline: float | None) -> Layout | None:
    points,faces,slots = source
    rim = trial.boundary
    engine = current_engine() if using_native() else None
    if engine is not None:
        # The caller treats a refused challenger as absent; an untyped solve error would end the fill.
        with native_call('fitting material crossings',retry=True):
            result = engine.material_crossings(rim,source,(trial.points,trial.faces),remaining_seconds(deadline))
        return None if result is None else (tuple((p[0],p[1],p[2]) for p in result[0]),trial.faces,tuple(result[1]))
    if points[:rim]!=trial.points[:rim]:
        return None
    before = arcs(points,faces,slots,rim,deadline)
    if before is None or not before[0]:
        return None
    tree = BVHTree.FromPolygons(points,faces)
    labels: list[int] = []
    for face in trial.faces:
        check_deadline(deadline,'locating material domains')
        center = sum((Vector(trial.points[v]) for v in face),Vector())/len(face)
        row = tree.find_nearest(center)[2]
        if row is None:
            return None
        labels.append(slots[row])
    after = arcs(trial.points,trial.faces,tuple(labels),rim,deadline)
    if (after is None or before[1]!=after[1] or before[0].keys()!=after[0].keys()
            or all(len(p)==len(after[0][k]) for k,p in before[0].items())):
        return None
    fitted = list(trial.points)
    for key,path in before[0].items():
        other = after[0][key]
        if key[2]==key[3]:
            cycle = other[:-1]
            if key[2]==maxsize:
                path = path[:-1]
                def bend(i: int) -> tuple[float,Point]:
                    center = Vector(points[path[i]])
                    a = Vector(points[path[i-1]])-center
                    b = Vector(points[path[(i+1)%len(path)]])-center
                    return a.normalized().dot(b.normalized()),points[path[i]]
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
    return tuple(fitted),trial.faces,tuple(labels)
