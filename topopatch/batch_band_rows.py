"""Rebuild closed quad strips along the original band surface."""
from bisect import bisect_left
from collections import Counter, defaultdict
from math import ceil, floor
from mathutils import Vector
from .adaptive_topology import Patch
from . import geometry

type Edge = tuple[int, int]


type Strip = tuple[list[int],list[int],list[int]]


def edge(a: int,b: int) -> Edge:
    return (a,b) if a<b else (b,a)


def closed_strips(source: Patch, deadline: float | None) -> list[Strip]:
    """Walk across opposite quad edges and retain simple closed strips."""
    neighbors: dict[Edge,list[tuple[Edge,int]]]=defaultdict(list)
    for i,f in enumerate(source.faces):
        geometry.check_deadline(deadline,'tracing closed band rows')
        if len(f)!=4 or len(set(f))!=4:
            return []
        a,b,c,d=f
        for x,y in ((edge(a,b),edge(c,d)),(edge(b,c),edge(d,a))):
            neighbors[x].append((y,i))
            neighbors[y].append((x,i))
    seen: set[Edge]=set()
    strips: list[Strip]=[]
    for start in sorted(neighbors):
        if start in seen:
            continue
        todo=[start]
        component: list[Edge]=[]
        while todo:
            e=todo.pop()
            if e in seen:
                continue
            seen.add(e)
            component.append(e)
            todo.extend(other for other,_ in neighbors[e])
        if any(len(neighbors[e])!=2 for e in component) or len(component)<3:
            continue
        left: list[int]=[]
        right: list[int]=[]
        faces: list[int]=[]
        e=start
        previous=-1
        while True:
            other,i=next(item for item in neighbors[e] if item[1]!=previous)
            f=source.faces[i]
            j=next(k for k in range(4) if edge(f[k],f[(k+1)%4])==e)
            left.append(f[j])
            right.append(f[(j+1)%4])
            faces.append(i)
            e,previous=other,i
            if e==start:
                break
        if len(set(left+right))==2*len(component) and len(set(faces))==len(component):
            strips.append((left,right,faces))
    return strips


def rebuild(source: Patch, deadline: float | None, target: float | None=None,
            scan: int=0) -> Patch | None:
    """Resample consecutive closed quad strips between fixed source contours."""
    strips=closed_strips(source,deadline)
    if not strips:
        return None
    incidence=Counter(v for f in source.faces for v in f)
    ends: dict[frozenset[Edge],list[int]]=defaultdict(list)
    def contour(row: list[int]) -> frozenset[Edge]:
        return frozenset(edge(v,row[i-1]) for i,v in enumerate(row))
    for i,(left,right,_) in enumerate(strips):
        ends[contour(left)].append(i)
        ends[contour(right)].append(i)
    original=[Vector(p) for p in source.points]
    points=list(source.points)
    remove: set[int]=set()
    replacement: list[tuple[int,...]]=[]
    visited: set[int]=set()
    chains: list[tuple[list[list[int]],bool]]=[]
    for end in sorted(ends,key=sorted):
        ids=ends[end]
        if len(ids)!=1 or ids[0] in visited:
            continue
        i=ids[0]
        left,right,_=strips[i]
        forward=contour(left)==end
        first=left if forward else right
        rows: list[list[int]]=[first]
        members: list[int]=[]
        while i not in visited:
            visited.add(i)
            left,right,strip_faces=strips[i]
            if contour(left)!=end:
                left,right=right,left
            paired=dict(zip(left,right,strict=True))
            rows.append([paired[v] for v in rows[-1]])
            members.extend(strip_faces)
            end=contour(right)
            following=[j for j in ends[end] if j!=i]
            if len(following)!=1:
                break
            i=following[0]
        # Every removed interior vertex must belong exclusively to these four quads.
        if (len(rows)<4 or remove.intersection(members)
                or any(v<source.boundary or incidence[v]!=4 for r in rows[1:-1] for v in r)):
            continue
        remove.update(members)
        chains.append((rows,forward))
    adjustable=len(remove)
    remaining=(target or 0.)-(len(source.faces)-adjustable)
    for rows,forward in chains:
        first=rows[0]
        geometry.check_deadline(deadline,'resampling closed band rows')
        width=len(first)
        spacing=sum((original[v]-original[r[j-1]]).length for r in rows
                    for j,v in enumerate(r))/(width*len(rows))
        tracks=[[original[r[j]] for r in rows] for j in range(width)]
        lengths=[[0.] for _ in tracks]
        for track,ls in zip(tracks,lengths,strict=True):
            for a,b in zip(track,track[1:]):
                ls.append(ls[-1]+(a-b).length)
        height=max(1,round(sum(ls[-1] for ls in lengths)/(width*max(spacing,1e-20))))
        if target is not None:
            desired=remaining*(len(rows)-1)/adjustable
            height=max(1, floor(desired)+1 if scan>0 else ceil(desired)-1 if scan<0 else round(desired))
        if height*width>65536:
            return None
        previous_row=first
        for k in range(1,height+1):
            geometry.check_deadline(deadline,'resampling closed band rows')
            current=rows[-1] if k==height else []
            if k!=height:
                for track,ls in zip(tracks,lengths,strict=True):
                    t=ls[-1]*k/height
                    j=max(1,bisect_left(ls,t))
                    weight=(t-ls[j-1])/max(ls[j]-ls[j-1],1e-30)
                    p=track[j-1]*(1-weight)+track[j]*weight
                    current.append(len(points))
                    points.append((p.x,p.y,p.z))
            for j in range(width):
                n=(j+1)%width
                f=(previous_row[j],current[j],current[n],previous_row[n])
                replacement.append(f if forward else f[::-1])
            previous_row=current
    if not remove:
        return None
    output=[f for i,f in enumerate(source.faces) if i not in remove]+replacement
    used=sorted({v for f in output for v in f})
    mapping={v:i for i,v in enumerate(used)}
    return Patch(source.boundary,tuple(points[v] for v in used),
                 tuple(tuple(mapping[v] for v in f) for f in output))
