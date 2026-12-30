# SPDX-License-Identifier: CC0-1.0
"""Triangle sweep for intersections between faces of a fitted patch."""
from collections.abc import Callable
from dataclasses import dataclass
from itertools import chain
from math import sqrt
import numpy as np
from mathutils import Vector
from .adaptive_topology import Patch, Point
from .batch_arrays import Flags, integer_list
from .fill_score import cross, dot, sub
from .geometry_core import check_deadline, triangle_indices


def shrink(tri: tuple[Point,...]) -> tuple[Point,...]:
    x,y,z = (sum(values)/3 for values in zip(*tri))
    return tuple((a+1e-7*(x-a),b+1e-7*(y-b),c+1e-7*(z-c)) for a,b,c in tri)


@dataclass(frozen=True,slots=True)
class Contact:
    """How far two faces cross: transverse crossing length and coplanar overlap area."""
    length: float
    area: float

    def __add__(self, other: 'Contact') -> 'Contact':
        return Contact(self.length+other.length,self.area+other.area)


def contact(a: tuple[Point,...],b: tuple[Point,...],shared: bool) -> Contact:
    """Measure transverse crossing length and coplanar overlap area after the SAT."""
    if shared:
        a,b=shrink(a),shrink(b)
    origin=a[0]
    a=tuple(sub(p,origin) for p in a)
    b=tuple(sub(p,origin) for p in b)
    def normal(t: tuple[Point,...]) -> Point:
        return cross(sub(t[1],t[0]),sub(t[2],t[0]))
    def interpolate(p: Point,q: Point,d: float,e: float) -> Point:
        t=d/(d-e)
        return p[0]+t*(q[0]-p[0]),p[1]+t*(q[1]-p[1]),p[2]+t*(q[2]-p[2])
    na,nb=normal(a),normal(b)
    axis=cross(na,nb)
    length=sqrt(dot(axis,axis))
    if length>1e-12*sqrt(dot(na,na)*dot(nb,nb)):
        unit=axis[0]/length,axis[1]/length,axis[2]/length
        def span(tri: tuple[Point,...],plane: Point,n: Point) -> tuple[float,float]:
            distances=[dot(sub(p,plane),n) for p in tri]
            values: list[float]=[]
            for i,d in enumerate(distances):
                j=(i+1)%3
                e=distances[j]
                if d==0.:
                    values.append(dot(tri[i],unit))
                elif d*e<0.:
                    values.append(dot(interpolate(tri[i],tri[j],d,e),unit))
            return min(values,default=float('inf')),max(values,default=-float('inf'))
        lo,hi=span(a,b[0],nb)
        other_lo,other_hi=span(b,a[0],na)
        return Contact(max(0.,min(hi,other_hi)-max(lo,other_lo)),0.)
    polygon=list(b)
    for i,p in enumerate(a):
        side=cross(na,sub(a[(i+1)%3],p))
        clipped: list[Point]=[]
        for u,v in zip(polygon,polygon[1:]+polygon[:1]):
            d,e=dot(sub(u,p),side),dot(sub(v,p),side)
            if d>=0.:
                clipped.append(u)
            if d*e<0.:
                clipped.append(interpolate(u,v,d,e))
        polygon=clipped
    normals=(cross(sub(u,polygon[0]),sub(v,polygon[0]))
             for u,v in zip(polygon[1:],polygon[2:]))
    return Contact(0.,sum(sqrt(dot(n,n)) for n in normals)*.5)


def triangles_overlap(left: tuple[Point,...], right: tuple[Point,...], shared: bool) -> bool:
    """Separating-axis test in double precision, including coplanar triangles."""
    if shared:
        # Match the native tolerance for contact on shared edges and vertices.
        left,right = shrink(left),shrink(right)
    origin = left[0]
    left = tuple(sub(p,origin) for p in left)
    right = tuple(sub(p,origin) for p in right)
    ea = [sub(left[(i+1)%3],p) for i,p in enumerate(left)]
    eb = [sub(right[(i+1)%3],p) for i,p in enumerate(right)]
    na,nb = cross(ea[0],ea[1]),cross(eb[0],eb[1])
    for x,y,z in chain((na,nb),(cross(e,na) for e in ea),(cross(e,nb) for e in eb),
                       (cross(e,f) for e in ea for f in eb)):
        lp = [a*x+b*y+c*z for a,b,c in left]
        rp = [a*x+b*y+c*z for a,b,c in right]
        if max(lp)<min(rp) or max(rp)<min(lp):
            return False
    return True


def flat(triangles: 'Floats') -> Flags:
    """Which triangles are no thicker than the rounding of their stored coordinates."""
    edges=np.roll(triangles,-1,axis=1)-triangles
    normals=np.cross(edges[:,0],edges[:,1])
    longest=np.asarray(np.max(np.asarray(np.sum(edges*edges,axis=2),dtype=np.float64),axis=1),dtype=np.float64)
    rounding=4.*float(np.finfo(np.float32).eps)*np.asarray(np.max(np.abs(triangles),axis=(1,2)),
                                                          dtype=np.float64)
    return np.asarray(np.sum(normals*normals,axis=1)<=longest*rounding*rounding,dtype=np.bool_)


def resplit(points: 'Floats', triangles: list[tuple[int,int,int]], owners: list[int]) -> None:
    """Split faces through a corner that lies on a straight run of edges. The usual diagonal can
    leave a flat triangle there. Which way that one folds is rounding, and the triangle beside it
    then meets the next face's corner halfway along an edge, so either would count as crossing."""
    for i in integer_list(np.flatnonzero(flat(points[np.asarray(triangles,dtype=np.intp)])).astype(np.int32)):
        row=triangles[i]
        corners: Floats=points[np.asarray(row,dtype=np.intp)]
        if not flat(corners[None]).item():
            continue  # A triangle beside it already took this one's place.
        def across(k: int, corners: Floats=corners) -> float:
            edge: Floats=np.asarray(corners[(k+2)%3]-corners[(k+1)%3],dtype=np.float64)
            return float(np.linalg.norm(edge))
        k=max(range(3),key=across)
        corner,a,b=row[k],row[(k+1)%3],row[(k+2)%3]
        beside=next((j for j,t in enumerate(triangles) if owners[j]==owners[i]
                     and a in t and b in t and corner not in t),None)
        if beside is not None:
            far=next(v for v in triangles[beside] if v not in (a,b))
            triangles[i],triangles[beside]=(corner,a,far),(corner,far,b)


def triangles_clear(layout: Patch, deadline: float | None,
                    crossing: Callable[[int,int],None] | None = None, *,
                    active_faces: int | None = None, exterior_only: bool = False,
                    measured: Callable[[int,int,Contact],None] | None = None,
                    stop_at_first: bool = False) -> bool:
    """Check pairs containing a face in the active prefix, or all pairs by default."""
    vertices = [Vector(point) for point in layout.points]
    indices: list[tuple[int, int, int]] = []
    owners: list[int] = []
    for owner, face in enumerate(layout.faces):
        check_deadline(deadline, 'checking patch intersections')
        for a,b,c in triangle_indices([vertices[i] for i in face]):
            indices.append((face[a],face[b],face[c]))
            owners.append(owner)
    if not indices:
        return True
    points=np.asarray(layout.points,dtype=np.float64)
    resplit(points,indices,owners)
    indices_array=np.asarray(indices,dtype=np.intp)
    triangles=points[indices_array]
    low=np.asarray(np.min(triangles,axis=1),dtype=np.float64)
    high=np.asarray(np.max(triangles,axis=1),dtype=np.float64)
    extent=np.asarray(np.max(high,axis=0),dtype=np.float64)-np.asarray(np.min(low,axis=0),dtype=np.float64)
    axis=int(np.argmax(extent))
    order=np.argsort(low[:,axis],kind='stable')
    starts=np.asarray(low[order,axis],dtype=np.float64)
    ends=np.searchsorted(starts,np.asarray(high[order,axis],dtype=np.float64),side='right')
    face_ids=np.asarray(owners,dtype=np.intp)
    # Bound temporary pair arrays even for long triangles with overlapping boxes.
    for start in range(0,len(order),64):
        check_deadline(deadline,'checking patch intersections')
        pos=np.arange(start,min(start+64,len(order)))
        for begin in range(start,max(ends.item(i) for i in pos),512):
            check_deadline(deadline,'checking patch intersections')
            other=np.arange(begin,min(begin+512,len(order)))
            a,b=np.nonzero((other[None,:]>pos[:,None]) & (other[None,:]<np.asarray(ends[pos,None],dtype=np.intp)))
            left,right=order[pos[a]],order[other[b]]
            keep=np.asarray(face_ids[left]!=face_ids[right],dtype=np.bool_)
            if active_faces is not None:
                inside_a,inside_b = face_ids[left]<active_faces,face_ids[right]<active_faces
                keep &= (inside_a != inside_b) if exterior_only else (inside_a | inside_b)
            keep &= np.asarray(np.all(low[left]<=high[right],axis=1),dtype=np.bool_)
            keep &= np.asarray(np.all(low[right]<=high[left],axis=1),dtype=np.bool_)
            left,right=left[keep],right[keep]
            if crossing is None and measured is None:
                if len(left) and intersecting_pairs(triangles,indices_array,left,right,deadline):
                    return False
            elif len(left):
                def record(a: int,b: int) -> None:
                    if crossing is not None:
                        crossing(owners[a],owners[b])
                    if measured is not None:
                        u,v=indices[a],indices[b]
                        measured(owners[a],owners[b],contact(
                            tuple(layout.points[i] for i in u),tuple(layout.points[i] for i in v),
                            any(i in v for i in u)))
                if intersecting_pairs(triangles,indices_array,left,right,deadline,record,
                                      stop_at_first=stop_at_first):
                    return False
    return True


type Floats = np.ndarray[tuple[int,...],np.dtype[np.float64]]
type Indices = np.ndarray[tuple[int,...],np.dtype[np.intp]]


def intersecting_pairs(triangles: Floats,indices: Indices,left: Indices,right: Indices,
                       deadline: float | None = None, crossing: Callable[[int,int],None] | None = None,
                       *, stop_at_first: bool = False) -> bool:
    """Discard well-separated pairs together; resolve numerical ties with the scalar predicate."""
    a: Floats=triangles[left]
    b: Floats=triangles[right]
    shared=np.asarray(np.any(np.equal(indices[left,:,None],indices[right,None,:]),axis=(1,2)),dtype=np.bool_)
    for pts in (a,b):
        sub=pts[shared]
        pts[shared]=sub+1e-7*(np.asarray(np.mean(sub,axis=1),dtype=np.float64)[:,None,:]-sub) if len(sub) else sub
    def maximum(values: Floats,axis: int | tuple[int,int]) -> Floats:
        return np.asarray(np.max(values,axis=axis),dtype=np.float64)
    def minimum(values: Floats,axis: int) -> Floats:
        return np.asarray(np.min(values,axis=axis),dtype=np.float64)
    world_scale=np.maximum(maximum(np.abs(a),axis=(1,2)),maximum(np.abs(b),axis=(1,2)))
    origin=a[:,0:1,:].copy()
    a-=origin
    b-=origin
    ea,eb=np.roll(a,-1,axis=1)-a,np.roll(b,-1,axis=1)-b
    na,nb=np.cross(ea[:,0],ea[:,1]),np.cross(eb[:,0],eb[:,1])
    axes=chain((na,nb),(np.cross(ea[:,i],na) for i in range(3)),
               (np.cross(eb[:,i],nb) for i in range(3)),
               (np.cross(ea[:,i],eb[:,j]) for i in range(3) for j in range(3)))
    active=np.arange(len(a))
    scale=np.maximum(maximum(np.abs(a),axis=(1,2)),maximum(np.abs(b),axis=(1,2)))
    # Shared triangles are shrunk in world space. Bound rounding there as well as
    # in the local projections before trusting a separating axis.
    eps=64.*np.finfo(np.float64).eps
    for direction in axes:
        d=direction[active,None,:]
        pa=np.sum(a[active]*d,axis=2,dtype=np.float64)
        pb=np.sum(b[active]*d,axis=2,dtype=np.float64)
        gap=np.maximum(minimum(pa,axis=1)-maximum(pb,axis=1),minimum(pb,axis=1)-maximum(pa,axis=1))
        margin=eps*maximum(np.abs(direction[active]),axis=1)*(scale[active]+shared[active]*world_scale[active])
        active=active[gap<=margin]
        if not len(active):
            return False
    def points(i: int) -> tuple[Point,...]:
        return tuple((triangles.item(i,j,0),triangles.item(i,j,1),triangles.item(i,j,2)) for j in range(3))
    for j,i in enumerate(active):
        if j%64==0:
            check_deadline(deadline,'checking patch intersections')
        if triangles_overlap(points(left.item(i)),points(right.item(i)),shared.item(i)):
            if crossing is None:
                return True
            crossing(left.item(i),right.item(i))
            if stop_at_first:
                return True
    return False
