"""Surface-coordinate rings for the standalone Python fallback."""
from collections.abc import Callable
from heapq import heapify, heappop, heappush
from math import ceil, sqrt
from typing import cast
import numpy as np
from mathutils import Vector
from mathutils.bvhtree import BVHTree
from .adaptive_topology import Patch
from .batch_data import Surface
from .batch_face_checks import check_cells, failures
from .geometry_core import CalculationLimit, check_deadline, solve_diffusion, triangle_indices
from .surface import surface_tolerance

type Floats = np.ndarray[tuple[int,...],np.dtype[np.float64]]
type Indices = np.ndarray[tuple[int,...],np.dtype[np.intp]]


def values(a: Floats) -> list[float]:
    result: list[float]=a.ravel().tolist()
    return result


def vectors(a: Floats) -> list[Vector]:
    rows=a.reshape((-1,3)).tolist()
    return [Vector(p) for p in rows]


def ids(a: Indices) -> list[list[int]]:
    return cast(list[list[int]],a.tolist())


def lengths(a: Floats) -> Floats:
    return np.sqrt(cast(Floats,np.sum(a*a,axis=1)))


def field(points: Floats, triangles: Indices, boundary: int, deadline: float | None
          ) -> tuple[Floats,int]:
    edges: dict[tuple[int,int],float]={}
    p=points[triangles]
    for k in range(3):
        i,j=(k+1)%3,(k+2)%3
        a,b=p[:,i]-p[:,k],p[:,j]-p[:,k]
        den=lengths(np.asarray(np.cross(a,b),dtype=np.float64))
        cot: Floats=np.divide(cast(Floats,np.sum(a*b,axis=1)),den,out=np.zeros_like(den),where=den>0)
        for (u,v),w in zip(ids(triangles[:,[i,j]]),values(cot)):
            key=(min(u,v),max(u,v))
            edges[key]=edges.get(key,0.)+w
    count=len(points)
    neighbors: list[list[tuple[int,float]]]=[[] for _ in range(count)]
    for i,j in edges:
        span=float(np.linalg.norm(cast(Floats,points[i]-points[j])))
        neighbors[i].append((j,span))
        neighbors[j].append((i,span))
    distances=[0.]*boundary+[float('inf')]*(count-boundary)
    queue=[(0.,i) for i in range(boundary)]
    heapify(queue)
    while queue:
        check_deadline(deadline,'measuring distance along the selected surface')
        distance,i=heappop(queue)
        if distance>distances[i]:
            continue
        for j,span in neighbors[i]:
            candidate=distance+span
            if candidate<distances[j]:
                distances[j]=candidate
                heappush(queue,(candidate,j))
    bits=points.astype(np.float32).view(np.uint32)
    tip=max((i for i in range(boundary,count) if np.isfinite(distances[i])),
            key=lambda i:(distances[i],bits.item(i,0),bits.item(i,1),bits.item(i,2)))
    diag=[0.]*count
    adjacent: list[list[tuple[int,float]]]=[[] for _ in range(count)]
    rhs=np.zeros(count)
    for (a,b),w in edges.items():
        w=max(1e-8,w)
        for i,j in ((a,b),(b,a)):
            if i>=boundary and i!=tip:
                diag[i]+=w
                if j==tip:
                    rhs[i]+=w
                elif j>=boundary:
                    adjacent[i].append((j,w))
    diag[:boundary]=[1.]*boundary
    diag[tip]=rhs[tip]=1.
    sol=solve_diffusion(adjacent,diag,[Vector((v,0,0)) for v in values(rhs)],1e-10,
                        deadline,'measuring transverse surface sections')
    return np.asarray(sol)[:,0],tip


def stations(path: Floats, samples: Floats, guide: Floats, deadline: float | None) -> Floats:
    closed=np.vstack((path,path[:1]))
    arc: Floats=np.concatenate(([0.],np.cumsum(lengths(np.diff(closed,axis=0)))))
    arc/=arc.item(-1)
    def at(t: Floats) -> Floats:
        return np.stack([np.interp(t%1.,arc,closed[:,axis]) for axis in range(3)],axis=-1)
    n=len(samples)
    phase=np.arange(n)/n
    offsets=np.concatenate((phase,phase))
    signs=np.repeat(np.array([1.,-1.],dtype=np.float64),n)
    best=0
    least=float('inf')
    batch=max(1,32768//n)
    for start in range(0,len(offsets),batch):
        check_deadline(deadline,'aligning transverse surface rows')
        stop=start+batch
        proposals=at(offsets[start:stop,None]+signs[start:stop,None]*samples)
        errors=cast(Floats,np.sum((proposals-guide)**2,axis=(1,2)))
        local=int(np.argmin(errors))
        if errors.item(local)<least:
            best,least=start+local,errors.item(local)
    offset,sign=offsets.item(best),signs.item(best)
    for j in range(8):
        step=0.5/n/(1<<j)
        nearby=np.array([offset-step,offset,offset+step],dtype=np.float64)
        trial=at(nearby[:,None]+sign*samples)
        offset=nearby.item(int(np.argmin(cast(Floats,np.sum((trial-guide)**2,axis=(1,2))))))
    return at(offset+sign*samples)


def adjacent_vertices(count: int,faces: list[tuple[int,...]]) -> list[set[int]]:
    neighbors=[set[int]() for _ in range(count)]
    for face in faces:
        for i,j in zip(face,face[1:]+face[:1]):
            neighbors[i].add(j)
            neighbors[j].add(i)
    return neighbors


def settle_cells(points: list[Vector],faces: list[tuple[int,...]],boundary: int,
                 deadline: float | None) -> bool:
    neighbors=adjacent_vertices(len(points),faces)
    indices=[i for face in faces for i in face]
    offsets=np.asarray([0,*np.cumsum([len(f) for f in faces])],dtype=np.int32)
    for _ in range(12):
        invalid=failures(np.asarray(points,dtype=np.float32)[indices],offsets,deadline)
        if not invalid:
            return True
        changed={i for f in invalid for i in faces[f] if i>=boundary}
        if not changed:
            return False
        old=points.copy()
        for i in changed:
            mean=sum((old[j] for j in neighbors[i]),Vector())/len(neighbors[i])
            points[i]=old[i]+(mean-old[i])*.45
    return check_cells(np.asarray(points,dtype=np.float32),faces,deadline)


def fit_coverage(points: list[Vector],faces: list[tuple[int,...]],boundary: int,
                 guide: Surface,deadline: float | None) -> bool:
    limit=surface_tolerance.get()*sqrt(guide.area/len(faces))
    neighbors=adjacent_vertices(len(points),faces)
    for _ in range(40):
        check_deadline(deadline,'fitting folded surface rows')
        triangles=[tuple(face[i] for i in t) for face in faces
                   for t in triangle_indices([points[j] for j in face])]
        tree=BVHTree.FromPolygons([(p.x,p.y,p.z) for p in points],triangles,all_triangles=True)
        moves: dict[int,list[Vector]]={}
        worst=0.
        def correct(ids: tuple[int,...],a: Vector,b: Vector,distance: float) -> None:
            nonlocal worst
            worst=max(worst,distance)
            if distance>limit*.96:
                delta=(b-a)*(1.-limit*.92/distance)
                for i in ids:
                    if i>=boundary:
                        moves.setdefault(i,[]).append(delta)
        for k,sample in enumerate(guide.samples):
            if k%128==0:
                check_deadline(deadline,'measuring folded surface coverage')
            hit,_,f,distance=tree.find_nearest(sample)
            if hit is None or f is None or distance is None:
                return False
            correct(triangles[f],hit,sample,distance)
        for k,ids in enumerate([*((i,) for i in range(len(points))),*triangles]):
            if k%128==0:
                check_deadline(deadline,'measuring folded surface coverage')
            p=sum((points[i] for i in ids),Vector())/len(ids)
            hit,_,_,distance=guide.tree.find_nearest(p)
            if hit is None or distance is None:
                return False
            correct(ids,p,hit,distance)
        if worst<=limit:
            return True
        if not moves:
            return False
        shifts={i:sum(row,Vector())/len(row) for i,row in moves.items()}
        for _ in range(3):
            near={j for i in shifts for j in neighbors[i] if j>=boundary and j not in shifts}
            shifts.update({j:sum((shifts[i] for i in neighbors[j] if i in shifts),Vector())
                           *(.7/len(neighbors[j].intersection(shifts))) for j in near})
        for i,delta in shifts.items():
            points[i]+=delta*.2
    return False


def build(source: Surface, boundary: int, target: float, masks: tuple[int,...],
          axes: tuple[int,...], relax: bool, deadline: float | None,
          cap: Callable[[list[int],list[Vector],list[tuple[int,...]],int],list[int]],
          verify: Callable[[int,list[Vector],list[tuple[int,...]],list[int],tuple[int,...],tuple[int,...],bool,list[int],float,Surface,float | None],tuple[Patch,tuple[int,...]] | None],
          inset: tuple[bool,int] | None=None, *, physical: Surface | None=None,
          clear: Callable[[Patch],bool] | None=None) -> tuple[Patch,int] | None:
    coords=np.asarray(source.points,dtype=np.float64)
    tri=np.asarray(source.triangles,dtype=np.intp)
    if boundary<4 or boundary%2 or len(coords)<=boundary or target<=0 or target>65536:
        return None
    rim=coords[:boundary]
    center=cast(Floats,np.mean(rim,axis=0))
    normal=cast(Floats,np.sum(np.cross(rim-center,np.roll(rim,-1,axis=0)-center),axis=0))
    per=float(np.sum(lengths(np.roll(rim,-1,axis=0)-rim)))
    p=coords[tri]
    normals=np.asarray(np.cross(p[:,1]-p[:,0],p[:,2]-p[:,0]),dtype=np.float64)
    projected=cast(Floats,normals@normal)
    epsilon=1e-6*float(np.linalg.norm(normal))*lengths(normals)
    folded=np.any(projected>epsilon) and np.any(projected < -epsilon)
    if physical is None and not folded and np.max(np.abs((coords-center)@normal))<=per/(2*np.pi)*sqrt(sum(v*v for v in values(normal))):
        return None
    n=boundary
    if inset is None and target<n//4*(n//2-n//4)+4*n:
        n=min(n,max(8*ceil(n/24),8*round(per/sqrt(source.area/target)/8)))
    collar=(boundary+n)//2 if n<boundary else 0
    fan=inset is not None and not inset[0]
    core=n if fan else n//4*(n//2-n//4)
    layers=max(1,round((target-core-collar)/n)) if inset is None or inset[1]<0 else inset[1]
    min_width=max(4,2*ceil(boundary/6),n-8) if collar else n
    min_core=min_width if fan else min_width//4*(min_width//2-min_width//4)
    if (inset is None and min_core>target) or min_core>65536:
        return None
    heights,tip=field(coords,tri,boundary,deadline)
    th=heights[tri]
    sorted_heights=np.sort(th,axis=1)
    lo,mid,hi=(sorted_heights[:,k] for k in range(3))
    p=coords[tri]
    areas=lengths(np.asarray(np.cross(p[:,1]-p[:,0],p[:,2]-p[:,0]),dtype=np.float64))*.5
    bins=2048
    cdf=np.zeros(bins+1)
    done=np.bincount(np.clip(np.ceil(hi*bins),0,bins).astype(np.intp),
                     weights=areas,minlength=bins+1).cumsum()
    for l,m,h,area in zip(values(lo),values(mid),values(hi),values(areas)):
        b,e=max(0,ceil(l*bins)),min(bins,ceil(h*bins))
        if b>=e:
            continue
        x=np.arange(b,e)/bins
        z=np.zeros_like(x)
        lower=(x>l)&(x<m)
        upper=(x>l)&~lower
        if m>l:
            z[lower]=(x[lower]-l)**2/((m-l)*(h-l))
        if h>m:
            z[upper]=1.-(h-x[upper])**2/((h-m)*(h-l))
        cdf[b:e]+=area*z
    cdf+=done
    def section(fraction: float) -> Floats | None:
        check_deadline(deadline,'placing transverse surface rows')
        level=float(np.interp(fraction*cdf.item(-1),cdf,np.arange(bins+1)/bins))
        adj: dict[tuple[int,int],list[tuple[int,int]]]={}
        xyz: dict[tuple[int,int],Floats]={}
        for face in ids(tri[(lo<level)&(hi>=level)]):
            cut: list[tuple[int,int]]=[]
            for i,j in zip(face,face[1:]+face[:1]):
                a,b=heights.item(i),heights.item(j)
                if (a<level)!=(b<level):
                    key=(min(i,j),max(i,j))
                    if key not in xyz:
                        xyz[key]=coords[i]+(coords[j]-coords[i])*((level-a)/(b-a))
                    cut.append(key)
            if len(cut)!=2:
                return None
            a,b=cut
            adj.setdefault(a,[]).append(b)
            adj.setdefault(b,[]).append(a)
        if not adj:
            return None
        start=min(adj)
        cur=start
        prev=None
        path: list[Floats]=[]
        while len(path)<len(adj):
            path.append(xyz[cur])
            if len(adj[cur])!=2:
                return None
            a,b=adj[cur]
            prev,cur=cur,b if a==prev else a
            if cur==start:
                break
        return np.asarray(path) if cur==start and len(path)==len(adj) else None
    def fit(n: int,layers: int,phase: int) -> Patch | None:
        collar=(boundary+n)//2 if n<boundary else 0
        core=n if fan else n//4*(n//2-n//4)
        total=layers*n+collar+core
        if total>65536 or (inset is None and core>target):
            return None
        outer=np.roll(rim,-phase,axis=0)
        pts=vectors(outer)
        faces: list[tuple[int,...]]=[]
        frac: Floats=np.concatenate(([0.],np.cumsum(lengths(np.diff(outer,axis=0)))))/per
        if collar:
            ids=[i+2*(i*((boundary-n)//2)//n) for i in range(n+1)]
            frac=frac[ids[:-1]]
            path=section(collar/total)
            if path is None:
                return None
            pts.extend(vectors(stations(path,frac,outer[ids[:-1]],deadline)))
            for i,(a,b) in enumerate(zip(ids,ids[1:])):
                if b-a==3:
                    faces.append((a,a+1,a+2,boundary+i))
                    a+=2
                faces.append((a,b%boundary,boundary+(i+1)%n,boundary+i))
        for j in range(1,layers+1):
            f=(collar+j*n)/total
            taper=min(n//4,layers)
            if fan and j>layers-taper:
                f=1.-n*(layers+1-j)**2/((taper+1)*total)
            path=section(f)
            if path is None:
                return None
            start=len(pts)
            pts.extend(vectors(stations(path,frac,np.asarray(pts[-n:]),deadline)))
            faces.extend((start-n+i,start-n+(i+1)%n,start+(i+1)%n,start+i) for i in range(n))
        last=list(range(len(pts)-n,len(pts)))
        if fan:
            end=len(pts)
            pts.append(Vector(values(coords[tip,:])))
            faces.extend((last[i],last[(i+1)%n],end) for i in range(n))
        else:
            w=n//4
            h=n//2-w
            grid=cap(last,pts,faces,w)
            depth=1
            while 2*depth<min(w,h):
                x,y=w-2*depth,h-2*depth
                sides=[*((i,0) for i in range(x)),*((x,i) for i in range(y)),
                       *((x-i,y) for i in range(x)),*((0,y-i) for i in range(y))]
                ids=[grid[(j+depth)*(w+1)+i+depth] for i,j in sides]
                s=np.arange(len(ids))/len(ids)
                prev=np.asarray([pts[i] for i in [*last,last[0]]])
                guide=np.stack([np.interp(s,np.concatenate((frac,[1.])),prev[:,k]) for k in range(3)],axis=-1)
                path=section(1.-x*y/total)
                if path is None:
                    return None
                for v,position in zip(ids,vectors(stations(path,s,guide,deadline))):
                    pts[v]=position
                last,frac=ids,s
                depth+=1
            for j in range(depth,h-depth+1):
                for i in range(depth,w-depth+1):
                    a,b=(pts[grid[j*(w+1)+k]] for k in (depth-1,w-depth+1))
                    hit=source.tree.find_nearest(a+(b-a)*((i-depth+1)/(w-2*depth+2)))[0]
                    if hit is None:
                        return None
                    pts[grid[j*(w+1)+i]]=hit
            if w%2==0 and h%2==0:
                pts[grid[h//2*(w+1)+w//2]]=Vector(values(coords[tip,:]))
        if phase:
            pts[:boundary]=vectors(rim)
            faces=[tuple((v+phase)%boundary if v<boundary else v for v in f) for f in faces]
        guide=source if physical is None else physical
        if physical is not None:
            for index in range(boundary,len(pts)):
                check_deadline(deadline,'transferring surface rows')
                hit,_,face,_=source.tree.find_nearest(pts[index])
                if hit is None or face is None:
                    return None
                u,v,w=source.triangles[face]
                a,b,c=(Vector(source.points[k]) for k in (u,v,w))
                ab,ac,delta=b-a,c-a,hit-a
                norm=ab.cross(ac)
                if norm.length_squared==0.:
                    return None
                wb=delta.cross(ac).dot(norm)/norm.length_squared
                wc=ab.cross(delta).dot(norm)/norm.length_squared
                a,b,c=(Vector(physical.points[k]) for k in (u,v,w))
                pts[index]=a+wb*(b-a)+wc*(c-a)
        checked=verify(boundary,pts,faces,[],masks,axes,relax,[],guide.area,guide,deadline)
        if checked is None and (physical is not None or folded):
            if settle_cells(pts,faces,boundary,deadline) and fit_coverage(pts,faces,boundary,guide,deadline):
                checked=verify(boundary,pts,faces,[],masks,axes,relax,[],guide.area,guide,deadline)
        return checked[0] if checked is not None and (clear is None or clear(checked[0])) else None
    result=fit(n,layers,0)
    initial_error=abs(layers*n+core+collar-target)
    first=result
    if result is not None and (not collar or initial_error<=n*.5):
        return result,layers
    if collar:
        alternatives: list[tuple[float,int,int,int,int]]=[]
        for width in range(min_width,min(boundary-2,n+8)+1,2):
            fixed=width//4*(width//2-width//4)+(boundary+width)//2
            base=max(1,round((target-fixed)/width))
            for count in range(base,base+ceil(target*.3/width)+1):
                for phase in range(min(boundary,8)):
                    if (width,count,phase)!=(n,layers,0):
                        if first is not None and abs(width*count+fixed-target)>=initial_error:
                            continue
                        alternatives.append((abs(width*count+fixed-target),abs(width-n),
                                             phase,width,count))
        for _,_,phase,width,count in sorted(alternatives):
            try:
                result=fit(width,count,phase)
            except CalculationLimit:
                if first is not None:
                    return first,layers
                raise
            if result is not None:
                return result,count
    if first is not None:
        return first,layers
    if physical is not None and not collar:
        counts=(layers,) if inset is not None and inset[1]>=0 else (layers,layers+1,layers-1,layers+2)
        for count in counts:
            for phase in range(1 if fan else min(n//4,4)):
                if (count>0 or count==layers==0) and (count,phase)!=(layers,0):
                    extra=fit(n,count,phase)
                    if extra is not None:
                        return extra,count
        return None
    if folded and physical is None:
        edges=np.unique(np.sort(np.concatenate((tri[:,[0,1]],tri[:,[1,2]],tri[:,[2,0]])),axis=1),axis=0)
        directed=np.concatenate((edges,edges[:,::-1]))
        i,j=cast(Indices,directed[:,0]),cast(Indices,directed[:,1])
        count=np.bincount(i)
        working=coords.copy()
        for _ in range(2):
            check_deadline(deadline,'smoothing the working surface')
            mean=np.stack([np.bincount(i,weights=cast(Floats,working[j,k]))/count for k in range(3)],axis=1)
            working[boundary:]=(working[boundary:]+mean[boundary:])*.5
        xyz=tuple((working.item(k,0),working.item(k,1),working.item(k,2)) for k in range(len(working)))
        chart=Surface(xyz,source.triangles,BVHTree.FromPolygons(xyz,source.triangles,all_triangles=True))
        return build(chart,boundary,target,masks,axes,relax,deadline,cap,verify,inset,physical=source,clear=clear)
    return None
