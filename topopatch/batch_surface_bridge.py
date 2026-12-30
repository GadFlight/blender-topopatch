# SPDX-License-Identifier: CC0-1.0
"""Connect two fixed contours with quads through a jointly fitted intermediate row."""
from math import inf
from collections.abc import Iterator
from mathutils import Vector
from mathutils.bvhtree import BVHTree
from .surface_nearest import nearest_point
from . import batch_face_checks
from .candidate_symmetry import reversed_winding
from .geometry_core import check_deadline
from .symmetry import MIRROR_DISTANCE
import numpy as np
from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class Stations:
    """A position along a stitched strip: the station reached on each row (native `Stations`)."""
    first: int
    second: int


@dataclass(frozen=True, slots=True)
class Strip:
    """The stations a stitched strip passes and its faces (native `Strip`)."""
    stations: list[Stations]
    faces: list[tuple[int,...]]


@dataclass(frozen=True, slots=True)
class Bridged:
    """A bridged band's points and faces."""
    points: list[Vector]
    faces: list[tuple[int,...]]


def path(a: list[int],b: list[int],points: list[Vector],guides: bool,deadline: float | None
         ) -> Strip | None:
    """Minimum accumulated quad distortion along two open polylines; triangles guide stations."""
    n,m=len(a)-1,len(b)-1
    if (n+1)*(m+1)>65536:
        return None
    left=np.asarray([points[v] for v in a],dtype=np.float32)
    right=np.asarray([points[v] for v in b],dtype=np.float32)
    moves: list[tuple[int,int,tuple[tuple[int,int],...]]]=[(1,1,((0,0),(0,1),(1,1),(1,0))),
           (2,0,((0,0),(0,1),(0,2),(1,0))),
           (0,2,((0,0),(1,2),(1,1),(1,0)))]
    if guides:
        moves.extend([(1,0,((0,0),(0,1),(1,0))),(0,1,((0,0),(1,1),(1,0)))])
    costs: list[np.ndarray[tuple[int,...],np.dtype[np.float32]]]=[]
    for di,dj,corners in moves:
        if di>n or dj>m:
            costs.append(np.empty((0,0),dtype=np.float32))
            continue
        shape=(n-di+1,m-dj+1,len(corners),3)
        coords=np.empty(shape,dtype=np.float32)
        for k,(side,offset) in enumerate(corners):
            coords[:,:,k,:]=(right[None,offset:offset+shape[1],:] if side else
                             left[offset:offset+shape[0],None,:])
        delta=np.roll(coords,-1,axis=2)-coords
        lens=np.sqrt(np.sum(delta*delta,axis=3,dtype=np.float32))
        shortest=longest=lens[:,:,0]
        for k in range(1,len(corners)):
            shortest=np.minimum(shortest,lens[:,:,k])
            longest=np.maximum(longest,lens[:,:,k])
        cost=np.minimum(np.float32(100),longest/np.maximum(shortest,np.float32(1e-20)))
        if len(corners)==3:
            # Single precision rounds this sum by order; add the guide cost first, as the engine does.
            cost=cost+np.float32(40)
        bad=batch_face_checks.failures(coords.reshape(-1,3),
            np.arange(0,coords.size//3+1,len(corners),dtype=np.int32),deadline)
        if bad and len(corners)==4:
            ids=np.asarray(list(bad),dtype=np.int32)
            rotated=np.roll(coords.reshape(-1,4,3)[ids],-1,axis=1)
            again=batch_face_checks.failures(rotated.reshape(-1,3),
                np.arange(0,rotated.size//3+1,4,dtype=np.int32),deadline)
            bad=[ids.item(k) for k in again]
        cost.ravel()[list(bad)]+=1e6
        costs.append(cost)
    total=np.full((n+1,m+1),inf)
    prev=np.zeros((n+1,m+1),dtype=np.int8)
    total[0,0]=0.
    for k in range(n+m):
        check_deadline(deadline,'connecting shared surface rows')
        for h,(di,dj,_) in enumerate(moves):
            i=np.arange(max(0,k-m+dj),min(k,n-di)+1)
            j=k-i
            vals=total[i,j]+costs[h][i,j]
            keep=vals<total[i+di,j+dj]
            x,y=i[keep]+di,j[keep]+dj
            total[x,y]=vals[keep]
            prev[x,y]=h
    if total.item(n,m)==inf:
        return None
    stations=[Stations(n,m)]
    faces: list[tuple[int,...]]=[]
    i,j=n,m
    while i or j:
        di,dj,corners=moves[prev.item(i,j)]
        i,j=i-di,j-dj
        stations.append(Stations(i,j))
        faces.append(tuple(b[j+k] if side else a[i+k] for side,k in corners))
    return Strip(stations[::-1],faces)


def bridge(outer: list[Vector],inner: list[Vector],tree: BVHTree,masks: tuple[int,...],
           deadline: float | None) -> Iterator[Bridged]:
    n,m=len(outer),len(inner)
    if n<3 or m<3 or (n+m)%2 or len(masks)>1:
        return
    mirror=None if not masks else masks[0].bit_length()-1
    if masks and masks[0] not in (1,2,4):
        return
    partners: dict[int,int]={}
    def side(row: list[Vector],base: int) -> list[int]:
        if mirror is None:
            return [base+i%len(row) for i in range(len(row)+1)]
        on=[i for i,p in enumerate(row) if abs(p[mirror])<=MIRROR_DISTANCE]
        if len(on)!=2 or len(row)%2:
            return []
        s=on[0]
        direction=1 if row[(s+1)%len(row)][mirror]<0 else -1
        ids=[(s+j*direction)%len(row) for j in range(len(row)//2+1)]
        if ids[-1]!=on[1] or any(row[i][mirror]>=0 for i in ids[1:-1]):
            return []
        for i in ids:
            k=(2*s-i)%len(row)
            q=row[i].copy()
            q[mirror]*=-1
            if (q-row[k]).length>MIRROR_DISTANCE:
                return []
            partners[base+i]=base+k
        return [base+i for i in ids]
    a,b=side(outer,0),side(inner,n)
    if not a or not b:
        return
    initial=outer+inner
    if mirror is None:
        s=min(range(m),key=lambda i:(inner[i]-outer[0]).length_squared)
        b=[n+(s+i)%m for i in range(m+1)]
    elif (initial[a[0]]-initial[b[0]]).length>(initial[a[0]]-initial[b[-1]]).length:
        b.reverse()
    route=path(a,b,initial,True,deadline)
    if route is None:
        return
    for fraction in (.5,.3,.7):
        points=initial.copy()
        middle: list[int]=[]
        for station in route.stations:
            i,j=station.first,station.second
            p=initial[a[i]]*(1-fraction)+initial[b[j]]*fraction
            hit=nearest_point(tree,p).location
            if hit is None:
                return
            if mirror is not None and (i,j) in ((0,0),(len(a)-1,len(b)-1)):
                hit[mirror]=0.
            middle.append(len(points))
            points.append(hit)
        if mirror is None:
            _=points.pop()
            middle[-1]=middle[0]
            if (len(a)-len(middle))%2:
                k=max(range(len(middle)-1),key=lambda j:(points[middle[j]]-points[middle[j+1]]).length)
                middle.insert(k+1,len(points))
                points.append((points[middle[k]]+points[middle[k+2]])*.5)
        for end in (0,-1) if mirror is not None else (0,):
            coords=points.copy()
            faces: list[tuple[int,...]]=[]
            for lower,upper in ((a,middle),(middle,b)):
                if (len(lower)-len(upper))%2:
                    mid=(coords[lower[end]]+coords[upper[end]])*.5
                    upper=upper.copy()
                    upper.insert(0 if end==0 else len(upper),len(coords))
                    coords.append(mid)
                result=path(lower,upper,coords,False,deadline)
                if result is None:
                    break
                faces.extend(result.faces)
            else:
                if a[1]!=(a[0]+1)%n:
                    faces=[f[::-1] for f in faces]
                if mirror is not None:
                    reflected=partners.copy()
                    for i in range(n+m,len(coords)):
                        q=coords[i].copy()
                        if abs(q[mirror])<=MIRROR_DISTANCE:
                            coords[i][mirror]=0.
                            reflected[i]=i
                        else:
                            q[mirror]*=-1
                            reflected[i]=len(coords)
                            coords.append(q)
                    faces.extend([tuple(reflected[v] for v in reversed_winding(f)) for f in faces])
                yield Bridged(coords,faces)
