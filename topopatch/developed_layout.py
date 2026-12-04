"""Develop a boundary for Flat proposals, then transfer their connectivity to the source."""
from collections import defaultdict
from contextvars import ContextVar
from math import atan2, cos, isfinite, pi, sin, sqrt, tan, tau
from typing import final
import numpy as np
from mathutils import Vector
from mathutils.bvhtree import BVHTree
from . import batch_surface_coordinates, batch_surface_rows as rows
from .adaptive_topology import Patch, Point, reflection_maps
from .symmetry import MIRROR_DISTANCE
from .batch_arrays import Integers, integer_list
from .batch_data import MeshData
from .geometry_core import CircleRetry, check_deadline, triangle_indices

type SourceKey = tuple[int,tuple[int,...],frozenset[int]]
attempt_sources: ContextVar[dict[SourceKey,tuple[MeshData,'Developed']] | None] = ContextVar(
    'developed_sources',default=None)


def mean_value(points: list[Vector],tris: list[tuple[int,int,int]],boundary: list[Point],
               deadline: float | None) -> list[Point]:
    n=len(boundary)
    if n==len(points):
        return boundary
    weights:list[dict[int,float]]=[defaultdict(float) for _ in points[n:]]
    for i,tri in enumerate(tris):
        if i%256==0:
            check_deadline(deadline,'computing surface transfer weights')
        for j,v in enumerate(tri):
            if v<n:
                continue
            a,b=tri[(j+1)%3],tri[(j+2)%3]
            u,w=points[a]-points[v],points[b]-points[v]
            half=tan(.5*atan2(u.cross(w).length,u.dot(w)))
            for other,length in ((a,u.length),(b,w.length)):
                if not length or not isfinite(half):
                    raise CircleRetry('Degenerate mean-value neighborhood.')
                weights[v-n][other]+=half/length
    offsets=[0]
    indices:list[int]=[]
    coefficients:list[float]=[]
    for row in weights:
        total=sum(row.values())
        if total<=0:
            raise CircleRetry('Missing surface neighbors.')
        for v,w in row.items():
            indices.append(v)
            coefficients.append(w/total)
        offsets.append(len(indices))
    neighbors=np.array(indices,dtype=np.intp)
    starts=np.array(offsets[:-1],dtype=np.intp)
    values=np.array(coefficients)[None,:]
    # Each planar chart coordinate keeps its neighbor rows contiguous.
    uv=np.zeros((2,len(points)))
    uv[:,:n]=np.asarray(boundary)[:,:2].T
    interior=uv[:,n:]
    weighted=np.empty((2,len(indices)))
    new=np.empty_like(interior)
    delta=np.empty_like(new)
    for i in range(max(256,len(points)*16)):
        if i%8==0:
            check_deadline(deadline,'solving surface transfer coordinates')
        # Triangle indices were already used to build the weights. Wrap permits
        # the same negative indices as indexing without buffering the output.
        _ = np.take(uv,neighbors,axis=1,out=weighted,mode='wrap')
        _ = np.multiply(weighted,values,out=weighted)
        _ = np.add.reduceat(weighted,starts,axis=1,out=new)
        _ = np.subtract(new,interior,out=delta)
        _ = np.abs(delta,out=delta)
        converged=bool(np.all(delta<1e-10))
        interior[:]=new
        if converged:
            return [(uv.item(0,i),uv.item(1,i),0.) for i in range(len(points))]
    raise CircleRetry('Surface transfer coordinates did not converge.')


def mirror_axes(maps: tuple[tuple[int,Integers],...], masks: tuple[int,...]
                ) -> list[tuple[int,Integers]]:
    """The one or two mirror axes a developed chart can keep as reflections, with their maps."""
    axes=sorted({a for m in masks for a in range(3) if m&(1<<a)})
    found=[next(((a,mapping) for a,mapping in maps if a==axis),None) for axis in axes]
    mirrors=[mirror for mirror in found if mirror is not None]
    return mirrors if 1<=len(axes)<=2 and len(mirrors)==len(axes) else []


def symmetric(coords: dict[int,Point],mirrors: list[tuple[int,Integers]]) -> dict[int,Point] | None:
    """Turn a developed chart so each mirror reflects its chart coordinate.

    Two perpendicular mirrors develop into perpendicular chart reflections. After
    aligning the first, make the other chart coordinate antisymmetric under the second
    map. The maps commute, so averaging keeps the first reflection exact.
    """
    if not 1<=len(mirrors)<=2:
        return None
    first,mapping=mirrors[0]
    aligned=aligned_one(coords,first,mapping)
    if aligned is None or len(mirrors)==1:
        return aligned
    second,mapping=mirrors[1]
    if second==first:
        return None
    partner: dict[int,int]={}
    for v in aligned:
        j=int(mapping.item(v))
        if j not in aligned:
            return None
        partner[v]=j
    across=(first+1)%3
    out: dict[int,Point]={}
    for v,p in aligned.items():
        q=aligned[partner[v]]
        point=[0.,0.,0.]
        point[first]=.5*(p[first]+q[first])
        point[second]=.5*(p[across]-q[across])
        out[v]=(point[0],point[1],point[2])
    return out


def aligned_one(coords: dict[int,Point],axis: int,mapping: Integers) -> dict[int,Point] | None:
    """Turn a developed chart so the mesh mirror becomes a reflection of chart coordinate `axis`.

    The chart is intrinsic, so a mirrored region develops into a congruent outline whose
    reflection line is arbitrary. Planning with the mirror masks needs that line on the
    axis plane. Returns None when the region is not closed under the mirror map.
    """
    ids=list(coords)
    index={v:i for i,v in enumerate(ids)}
    mirror: list[int]=[]
    for v in ids:
        j=index.get(int(mapping.item(v)))
        if j is None:
            return None
        mirror.append(j)
    uv=[(coords[v][0],coords[v][1]) for v in ids]
    cx,cy=sum(p[0] for p in uv)/len(uv),sum(p[1] for p in uv)/len(uv)
    gaps=[(uv[j][0]-p[0],uv[j][1]-p[1]) for p,j in zip(uv,mirror,strict=True)]
    xx,xy,yy=sum(g[0]*g[0] for g in gaps),sum(g[0]*g[1] for g in gaps),sum(g[1]*g[1] for g in gaps)
    if not isfinite(xx+yy) or xx+yy<=0.:
        return None
    angle=.5*atan2(2.*xy,xx-yy)
    nx,ny=cos(angle),sin(angle)
    # The first gap fixes the sign, so both engines turn the chart the same way.
    first=next((d for g in gaps if abs(d:=g[0]*nx+g[1]*ny)>1e-9*sqrt(xx+yy)),0.)
    if first<0.:
        nx,ny=-nx,-ny
    local=[((x-cx)*nx+(y-cy)*ny,-(x-cx)*ny+(y-cy)*nx) for x,y in uv]
    out: dict[int,Point]={}
    for i,v in enumerate(ids):
        p,q=local[i],local[mirror[i]]
        point=[0.,0.,0.]
        point[axis]=.5*(p[0]-q[0])
        point[(axis+1)%3]=.5*(p[1]+q[1])
        out[v]=(point[0],point[1],point[2])
    return out


def mirrored(template: Patch,placed: list[Vector],fixed: int,axis: int,
             deadline: float | None) -> list[Vector]:
    """Make a transferred layout as symmetric as its chart.

    The transfer interpolates over triangulations that need not be mirror images, so
    reflected template vertices can land a little apart. Keep the vertex on the negative
    side of the chart's mirror line, reflect it onto its partner, and put vertices that
    map to themselves onto the mirror plane. The first `fixed` (rim) vertices stay.
    """
    found=reflection_maps(template,(1<<axis,),MIRROR_DISTANCE,lambda: check_deadline(
        deadline,'matching the transferred layout across the mirror'))
    if found is None:
        raise CircleRetry('The fitted rim layout does not preserve mesh symmetry.')
    out=list(placed)
    for i,j in enumerate(found[0]):
        if i<fixed:
            continue
        if j==i:
            out[i]=placed[i].copy()
            out[i][axis]=0.
        elif template.points[i][axis]>0.:
            out[i]=placed[j].copy()
            out[i][axis]=-out[i][axis]
    return out


@final
class Developed:
    def __init__(self,data: MeshData,ring: tuple[int,...],members: set[int],deadline: float | None):
        polygons={f:integer_list(data.corners(f)) for f in members}
        self.ids=list(ring)+sorted({v for f in polygons.values() for v in f}-set(ring))
        self.n=len(ring)
        self.source=rows.triangle_source(data,polygons,self.ids)
        self.points=[Vector(p) for p in self.source.points]
        self.tris=[(a,b,c) for a,b,c in self.source.triangles]
        self.lengths=[(self.points[(i+1)%self.n]-self.points[i]).length for i in range(self.n)]
        if min(self.lengths)<=0.:
            raise CircleRetry('Zero-length boundary edge.')
        self.perimeter=sum(self.lengths)
        self.chart: dict[int,Point] | None = None
        self.transfer: tuple[list[Point],list[Vector],list[tuple[int,int,int]],BVHTree] | None = None
        check_deadline(deadline,'preparing surface transfer')

    @classmethod
    def shared(cls,data: MeshData,ring: tuple[int,...],members: frozenset[int],
               deadline: float | None) -> 'Developed':
        sources = attempt_sources.get()
        if sources is None:
            return cls(data,ring,set(members),deadline)
        key = id(data),ring,members
        if key not in sources:
            source = cls(data,ring,set(members),deadline)
            if len(sources)>=8:
                del sources[next(iter(sources))]
            sources[key] = data,source
        return sources[key][1]

    def coordinates(self,deadline: float | None) -> dict[int,Point]:
        check_deadline(deadline,'developing the surface boundary')
        if self.chart is not None:
            return self.chart.copy()
        n=self.n
        turns=[pi]*n
        for tri in self.tris:
            for i,v in enumerate(tri):
                if v<n:
                    u,w=(self.points[tri[(i+j)%3]]-self.points[v] for j in (1,2))
                    turns[v]-=atan2(u.cross(w).length,u.dot(w))
        excess=sum(turns)-tau
        x=y=heading=0.
        walk:list[Point]=[]
        for i,length in enumerate(self.lengths):
            walk.append((x,y,0.))
            x+=cos(heading)*length
            y+=sin(heading)*length
            j=(i+1)%n
            heading+=turns[j]-excess*(length+self.lengths[j])/(2*self.perimeter)
        distance=0.
        for i,length in enumerate(self.lengths):
            a,b,_=walk[i]
            walk[i]=(a-x*distance/self.perimeter,b-y*distance/self.perimeter,0.)
            distance+=length
        uv=batch_surface_coordinates.harmonic(walk+[(0.,0.,0.)]*(len(self.ids)-n),n,
                                              tuple(self.tris),deadline,self.points)
        self.chart = dict(zip(self.ids,uv,strict=True))
        return self.chart.copy()

    def transfer_source(self,deadline: float | None
                        ) -> tuple[list[Point],list[Vector],list[tuple[int,int,int]],BVHTree]:
        check_deadline(deadline,'preparing surface transfer')
        if self.transfer is not None:
            return self.transfer
        distance=0.
        boundary:list[Point]=[]
        for length in self.lengths:
            angle=tau*distance/self.perimeter
            boundary.append((cos(angle),sin(angle),0.))
            distance+=length
        uv=[Vector(p) for p in mean_value(self.points,self.tris,boundary,deadline)]
        usable=[t for t in self.tris if (uv[t[1]]-uv[t[0]]).cross(uv[t[2]]-uv[t[0]]).z]
        if not usable:
            raise CircleRetry('No area in the surface transfer coordinates.')
        tree=BVHTree.FromPolygons([tuple(p) for p in uv],usable,all_triangles=True)
        self.transfer = boundary,uv,usable,tree
        return self.transfer

    def fit(self,template: Patch,deadline: float | None,axes: tuple[int,...]=()) -> Patch:
        boundary,uv,usable,tree = self.transfer_source(deadline)
        flat=[Vector(p) for p in template.points]
        tris=[(f[a],f[b],f[c]) for f in template.faces
              for a,b,c in triangle_indices([flat[v] for v in f])]
        stations=mean_value(flat,tris,boundary,deadline)
        mapped=self.points[:self.n]
        for station in stations[self.n:]:
            check_deadline(deadline,'placing layout vertices on the original surface')
            p,_,index,d=tree.find_nearest(Vector(station))
            if p is None or index is None or d is None or d>1e-5:
                raise CircleRetry('A layout vertex missed the source chart.')
            a,b,c=usable[index]
            ab,ac,ap=uv[b]-uv[a],uv[c]-uv[a],p-uv[a]
            det=ab.cross(ac).z
            mapped.append(self.points[a]+(self.points[b]-self.points[a])*(ap.cross(ac).z/det)
                          +(self.points[c]-self.points[a])*(ab.cross(ap).z/det))
        for axis in axes:
            mapped=mirrored(template,mapped,self.n,axis,deadline)
        checked=rows.verify(self.n,mapped,list(template.faces),[],(),(),False,[],rows.surface_area(self.source),
                            self.source,deadline,required=True)
        assert checked is not None
        return checked[0]
