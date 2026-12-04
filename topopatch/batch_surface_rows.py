"""Physical surface rows for the Python backend, matching native surface_rows."""
from contextlib import contextmanager
from collections.abc import Callable, Generator
from .analysis_engine import current_engine,using_native
from bisect import bisect_left, bisect_right
from collections import Counter, deque
from heapq import heapify, heappop, heappush
from math import floor, isfinite, log, sqrt, tau
from time import monotonic
import numpy as np
from mathutils import Vector
from mathutils.bvhtree import BVHTree
from mathutils.kdtree import KDTree
from . import geometry_core, batch_surface_bridge, batch_patch, batch_boundary, batch_face_checks, physical_relax
from . import density_band, density_quality, source_repair
from .batch_surface_coordinates import harmonic
from .adaptive_topology import Patch, Point, template
from .batch_arrays import integer_list
from .batch_band_layout import sector_template
from .batch_data import MeshData, Surface
from .candidate_symmetry import invariant
from .geometry_core import CalculationLimit, NO_REASON, CircleRetry, Reason, check_deadline, triangle_indices
from .material_plan import domains
from .patch_intersections import triangles_clear
from .surface import (STANDARD_TOLERANCE as STANDARD_TOLERANCE,
                      covers as covers, surface_area as surface_area,
                      surface_tolerance as surface_tolerance, triangle_source as triangle_source)
from .symmetry import MIRROR_DISTANCE


def face_insets(data: MeshData, ring: tuple[int,...], members: set[int], factor: float,
                masks: tuple[int,...], axes: tuple[int,...], relax: bool,
                deadline: float | None) -> Patch:
    """Refine the largest faces while retaining the existing edges, including the rim."""
    wanted = len(members)*factor
    corners = {f:integer_list(data.corners(f)) for f in sorted(members)}
    if not isfinite(wanted) or wanted>65536 or any(len(face)!=4 for face in corners.values()):
        raise CircleRetry('Face insets need an all-quad source within the construction limit.')
    vertices,points,cells = quad_source(data,ring,corners)
    output = inset_largest_faces(points,cells,round(wanted),deadline)
    source = triangle_source(data,corners,list(vertices))
    verified = verify(len(ring),points,output,[],masks,axes,relax,[],surface_area(source),
                      source,deadline,required=True)
    assert verified is not None
    return verified[0]


def quad_source(data: MeshData,ring: tuple[int,...],corners: dict[int,list[int]]
                ) -> tuple[tuple[int,...],list[Vector],list[tuple[int,...]]]:
    vertices = (*ring,*sorted({v for face in corners.values() for v in face}.difference(ring)))
    indices = {v:i for i,v in enumerate(vertices)}
    return vertices,[data.point(v) for v in vertices],[
        tuple(indices[v] for v in face) for face in corners.values()]


def inset_largest_faces(points: list[Vector],cells: list[tuple[int,...]],wanted: int,
                        deadline: float | None) -> list[tuple[int,...]]:
    def key(face: tuple[int,...],sequence: int) -> tuple[float,int,tuple[int,...]]:
        return -geometry_core.area([points[v] for v in face]),sequence,face
    pending = [key(face,i) for i,face in enumerate(cells)]
    heapify(pending)
    sequence = len(pending)
    while len(pending)+2<wanted and len(pending)+4<=65536:
        check_deadline(deadline,'insetting the largest source faces')
        _,_,face = heappop(pending)
        quad = [points[v] for v in face]
        a,b = (0,2) if triangle_indices(quad)[0][2]==2 else (1,3)
        center = (quad[a]+quad[b])*.5
        inner = tuple(range(len(points),len(points)+4))
        points.extend(mix(center,p,sqrt(.2)) for p in quad)
        heappush(pending,key(inner,sequence))
        sequence += 1
        for i,j in ((0,1),(1,2),(2,3),(3,0)):
            heappush(pending,key((face[i],face[j],inner[j],inner[i]),sequence))
            sequence += 1
    return [face for _,_,face in sorted(pending,key=lambda row:row[1])]


@contextmanager
def tolerance(value: float) -> Generator[None]:
    engine=current_engine() if using_native() else None
    previous=None if engine is None else engine.set_surface_tolerance(value)
    token=surface_tolerance.set(value)
    try:
        yield
    finally:
        surface_tolerance.reset(token)
        if engine is not None and previous is not None:
            _=engine.set_surface_tolerance(previous)


def xyz(p: Vector) -> Point:
    return p.x,p.y,p.z


def perimeter(row: list[Vector]) -> float:
    return sum((p-row[i-1]).length for i,p in enumerate(row))


def mix(a: Vector, b: Vector, t: float) -> Vector:
    return Vector((a.x*(1-t)+b.x*t,a.y*(1-t)+b.y*t,a.z*(1-t)+b.z*t))


def along(row: list[Vector], u: float) -> Vector:
    x = (u%1)*len(row)
    i = floor(x)
    return mix(row[i%len(row)],row[(i+1)%len(row)],x-i)


def cap(row: list[int], points: list[Vector], faces: list[tuple[int,...]], width: int | None=None,
        *, along_rows: bool | None=None, check: Callable[[tuple[int,...]],None] | None=None) -> list[int]:
    n=len(row)
    w=n//4 if width is None else width
    h=n//2-w
    grid: list[int]=[]
    for y in range(h+1):
        for x in range(w+1):
            if y==0 or x==w or y==h or x==0:
                v=row[x if y==0 else w+y if x==w else 2*w+h-x if y==h else n-y]
            else:
                u,t=x/w,y/h
                v=len(points)
                if along_rows is None:
                    p,q=points[row[x]],points[row[2*w+h-x]]
                    r,s=points[row[n-y]],points[row[w+y]]
                    a,b=points[row[0]],points[row[w]]
                    c,d=points[row[n-h]],points[row[w+h]]
                    point=mix(p,q,t)+mix(r,s,u)-mix(mix(a,b,u),mix(c,d,u),t)
                elif along_rows:
                    point=mix(points[row[n-y]],points[row[w+y]],u)
                else:
                    point=mix(points[row[x]],points[row[2*w+h-x]],t)
                points.append(point)
            grid.append(v)
            if x and y:
                face=(grid[-w-3],grid[-w-2],v,grid[-2])
                if check is not None:
                    check(face)
                faces.append(face)
    return grid


def build(data: MeshData, rim: tuple[int,...], members: set[int], center: Vector, normal: Vector,
          slots: list[int], masks: tuple[int,...], axes: tuple[int,...], factor: float | None,
          spacing: int, relax: bool, deadline: float | None) -> tuple[Patch,tuple[int,...]] | None:
    n=len(rim)
    if not members or n<4 or n%2:
        return None
    facts=batch_boundary.Facts.capture(data,members)
    if len(facts.vertices)+len(members)!=len(facts.edges)+1 or len(facts.boundary)!=n:
        return None
    if batch_boundary.ring_edges(data,list(rim),facts.boundary)!=facts.boundary:
        return None
    mixed=len(set(slots))>1
    if mixed and masks:
        return material_sections(data,rim,members,slots,masks,axes,factor,spacing,relax,deadline)
    first=[data.point(v) for v in rim]
    depth=max(abs((data.point(v)-center).dot(normal)) for v in facts.vertices)
    circumference=perimeter(first)
    deep=depth>circumference/tau
    if deep or factor is not None and factor<1 and len(members)>n*n:
        corners={f:integer_list(data.corners(f)) for f in members}
        for by_shape in (False,True):
            result=candidate(data,rim,members,center,normal,slots,masks,axes,factor,spacing,relax,
                             deadline,by_shape,first,corners,sorted(facts.vertices),depth,circumference,deep)
            if result is not None:
                return result
    if mixed:
        return material_sections(data,rim,members,slots,masks,axes,factor,spacing,relax,deadline)
    if factor is not None or spacing==1 and not single_sheet(data,rim,frozenset(members),deadline):
        fitted=intrinsic_rows(data,rim,members,slots,masks,axes,factor,relax,deadline)
        if fitted is not None:
            return fitted
    if depth>circumference/tau*.5:
        radial=radial_sections(data,rim,members,center,normal,slots[0] if slots else 0,masks,axes,
                               factor,spacing,relax,deadline)
        if radial is not None:
            return radial
    if (n//4)*(n//2-n//4)>65536:
        return None
    wanted=len(members)*(factor if factor is not None else 1/spacing**2)
    quads=all(len(data.corners(f))==4 for f in members)
    reduction=wanted<len(members) and quads
    now=monotonic()
    stop=(now+max(0.,deadline-now)/2 if reduction and factor is not None and deadline is not None
          else deadline)
    try:
        layout=inset_density_layout(data,rim,members,masks,axes,relax,wanted,stop,
                                    center_pole=factor is not None)
    except CalculationLimit:
        if stop==deadline:
            raise
        stepped=coarsen_source_quads(data,rim,members,slots,masks,axes,relax,wanted,deadline,
                                    retain_partial=True)
        if stepped is not None:
            return stepped
        # Give the inset its remaining time when changing existing quads cannot help.
        layout=inset_density_layout(data,rim,members,masks,axes,relax,wanted,deadline)
    except CircleRetry:
        if wanted==len(members) or not quads:
            raise
        if wanted>len(members):
            return refine_source_rows(data,rim,members,slots,masks,axes,relax,wanted,deadline)
        stepped=coarsen_source_quads(data,rim,members,slots,masks,axes,relax,wanted,deadline,
                                    retain_partial=factor is not None)
        if stepped is None:
            raise
        return stepped
    return layout,(slots[0] if slots else 0,)*len(layout.faces)


def inset_density_layout(data: MeshData,rim: tuple[int,...],members: set[int],masks: tuple[int,...],
                         axes: tuple[int,...],relax: bool,wanted: float,deadline: float | None,
                         *, center_pole: bool = True) -> Patch:
    def fit(layers: int) -> Patch:
        return inset_counted(data,rim,members,True,layers,masks,axes,relax,deadline,wanted,
                             center_pole=center_pole)[0]
    return fit_inset_density(len(rim),wanted,fit)


def fit_inset_density(n: int,wanted: float,fit: Callable[[int],Patch]) -> Patch:
    largest_core=(n//4)*(n//2-n//4)
    if wanted>largest_core:
        layers=max(1,round((wanted-largest_core/2)/n))
        try:
            return fit(layers)
        except CircleRetry:
            pass
    try:
        layout=fit(0)
    except CircleRetry:
        for layers in range(1,max(2,min(65536//n,round(wanted/n)+2))):
            try:
                layout=fit(layers)
                break
            except CircleRetry:
                continue
        else:
            raise
    else:
        layers=max(0,round((wanted-len(layout.faces))/n))
        if layers:
            try:
                layout=fit(layers)
            except CircleRetry:
                pass
    return layout


def refine_source_rows(data: MeshData,rim: tuple[int,...],members: set[int],slots: list[int],
                       masks: tuple[int,...],axes: tuple[int,...],relax: bool,wanted: float,
                       deadline: float | None) -> tuple[Patch,tuple[int,...]] | None:
    corners={f:integer_list(data.corners(f)) for f in sorted(members)}
    vertices=[*rim,*sorted({v for face in corners.values() for v in face}-set(rim))]
    index={v:i for i,v in enumerate(vertices)}
    original=[data.point(v) for v in vertices]
    polygons=[tuple(index[v] for v in face) for face in corners.values()]
    neighbors=[set[int]() for _ in original]
    for q in polygons:
        for a,b in zip(q,q[1:]+q[:1],strict=True):
            neighbors[a].add(b)
            neighbors[b].add(a)
    depth=[-1]*len(vertices)
    queue=deque(range(len(rim)))
    for v in queue:
        depth[v]=0
    while queue:
        check_deadline(deadline,'measuring rows from the border')
        v=queue.popleft()
        for u in neighbors[v]:
            if depth[u]<0:
                depth[u]=depth[v]+1
                queue.append(u)
    widths: dict[int,float]={}
    counts: Counter[int]=Counter()
    for q in polygons:
        counts.update(range(min(depth[v] for v in q),max(depth[v] for v in q)))
        for a,b in zip(q,q[1:]+q[:1],strict=True):
            if depth[a]!=depth[b]:
                level=min(depth[a],depth[b])
                widths[level]=widths.get(level,0.)+(original[a]-original[b]).length

    def fitted(levels: set[int]) -> tuple[list[Vector],list[tuple[int,...]]]:
        points=original.copy()
        faces: list[tuple[int,...]]=[]
        mid: dict[tuple[int,int],int]={}
        for i,q in enumerate(polygons):
            if i%64==0:
                check_deadline(deadline,'inserting surface rows')
            boundary: list[int]=[]
            cuts: list[int]=[]
            for a,b in zip(q,q[1:]+q[:1],strict=True):
                boundary.append(a)
                if depth[a]==depth[b] or min(depth[a],depth[b]) not in levels:
                    continue
                edge=(min(a,b),max(a,b))
                if edge not in mid:
                    mid[edge]=len(points)
                    points.append((original[a]+original[b])*.5)
                cuts.append(len(boundary))
                boundary.append(mid[edge])
            if not cuts:
                faces.append(q)
                continue
            start=cuts[0]
            cycle=boundary[start:]+boundary[:start]
            if len(q)==3:
                # The contour splits a triangle into its corner triangle and one quad.
                if cuts[1]-start==2:
                    faces.extend((tuple(cycle[:3]),(cycle[0],cycle[2],cycle[3],cycle[4])))
                else:
                    faces.extend((tuple(cycle[:4]),(cycle[3],cycle[4],cycle[0])))
                continue
            if len(cuts)==2 and cuts[1]-start==3:
                faces.extend((tuple(cycle[:4]),(cycle[3],cycle[4],cycle[5],cycle[0])))
                continue
            # A turning row meets two adjacent edges. Join the edge stations and the
            # opposite corner through one point. The average preserves reflection
            # even when warped source quads choose different diagonals.
            center=sum((points[v] for v in cycle[::2]),Vector())/(len(cycle)//2)
            middle=len(points)
            points.append(center)
            for j in range(0,len(cycle),2):
                faces.append((cycle[j],cycle[j+1],cycle[(j+2)%len(cycle)],middle))
        return points,faces

    levels: set[int]=set()
    best: tuple[list[Vector],list[tuple[int,...]]] | None=None
    count=len(polygons)
    for level in sorted(counts,key=lambda k:(-widths[k]/counts[k],k)):
        points,faces=fitted(levels|{level})
        if abs(len(faces)-wanted)>=abs(count-wanted):
            continue
        if check_cells(np.asarray(points,dtype=np.float32),faces,deadline):
            levels.add(level)
            count=len(faces)
            best=points,faces
    if best is None:
        return None
    points,faces=best
    source=triangle_source(data,corners,vertices)
    return verify(len(rim),points,faces,[slots[0] if slots else 0]*count,masks,axes,
                  relax,[],surface_area(source),source,deadline)


def coarsen_source_quads(data: MeshData,rim: tuple[int,...],members: set[int],slots: list[int],
                         masks: tuple[int,...],axes: tuple[int,...],relax: bool,wanted: float,
                         deadline: float | None, *, retain_partial: bool
                         ) -> tuple[Patch,tuple[int,...]] | None:
    """Step the face count down inside the source's own quads, matching the engine.

    Merging the two ends of one quad diagonal removes that quad and leaves every other
    vertex in place; the rim never moves. Each round applies the best-ranked collapses
    whose neighborhoods do not overlap, so their admission tests stay independent.
    """
    n=len(rim)
    corners={f:integer_list(data.corners(f)) for f in sorted(members)}
    if any(len(face)!=4 for face in corners.values()):
        return None
    vertices=[*rim,*sorted({v for face in corners.values() for v in face}-set(rim))]
    index={v:i for i,v in enumerate(vertices)}
    points=[data.point(v) for v in vertices]
    quads: list[tuple[int,...] | None]=[tuple(index[v] for v in face) for face in corners.values()]
    alive=len(quads)
    remove=round(alive-wanted)
    if remove<1:
        return None
    # A quad disk with n rim edges has at least n/2-1 faces.
    target=alive-min(remove,max(0,alive-(max(n//2,2)-1)))
    def incident() -> list[list[int]]:
        rows: list[list[int]]=[[] for _ in points]
        for f,quad in enumerate(quads):
            for v in quad or ():
                rows[v].append(f)
        return rows
    ideal=[len(faces) if v<n else 4 for v,faces in enumerate(incident())]
    source=triangle_source(data,corners,vertices)
    area=surface_area(source)
    history: list[tuple[list[tuple[int,Vector]],list[tuple[int,tuple[int,...]]]]]=[]
    def sound(faces: list[tuple[int,...]]) -> bool:
        return cells_sound(points,faces,deadline)
    # One vertex map per enabled reflection. A merge is applied together with its
    # reflected images, so the result keeps the symmetry its checks require.
    def reflect(p: Vector,mask: int) -> Vector:
        return Vector(tuple(-p[k] if mask>>k&1 else p[k] for k in range(3)))
    images: list[list[int]]=[]
    if masks:
        def cell(p: Vector) -> tuple[int,int,int]:
            return floor(p.x/(4*MIRROR_DISTANCE)),floor(p.y/(4*MIRROR_DISTANCE)),floor(p.z/(4*MIRROR_DISTANCE))
        cells: dict[tuple[int,int,int],list[int]]={}
        for i,p in enumerate(points):
            cells.setdefault(cell(p),[]).append(i)
        for mask in masks:
            row: list[int]=[]
            for p in points:
                check_deadline(deadline,'stepping down source quads')
                q=reflect(p,mask)
                x,y,z=cell(q)
                best: tuple[float,int] | None=None
                for i in range(27):
                    for j in cells.get((x+i%3-1,y+i//3%3-1,z+i//9-1),()):
                        d=(points[j]-q).length
                        if d<=MIRROR_DISTANCE and (best is None or d<best[0]):
                            best=d,j
                # Without a reflected partner for every vertex no merge can be paired.
                if best is None:
                    return None
                row.append(best[1])
            images.append(row)
    while alive>target:
        check_deadline(deadline,'stepping down source quads')
        faces=incident()
        def corners_of(f: int) -> tuple[int,...]:
            quad=quads[f]
            assert quad is not None
            return quad
        def neighbors(v: int) -> set[int]:
            check_deadline(deadline,'stepping down source quads')
            found=set[int]()
            for f in faces[v]:
                quad=corners_of(f)
                i=quad.index(v)
                found.update((quad[(i+1)%4],quad[(i+3)%4]))
            return found
        connected=[neighbors(v) for v in range(len(points))]
        face_sets=list(map(set,faces))
        ranked: list[tuple[int,float,int,int]]=[]
        for f,quad in enumerate(quads):
            check_deadline(deadline,'stepping down source quads')
            if quad is None:
                continue
            for d in range(2):
                a,b,c,e=quad[d],quad[d+1],quad[d+2],quad[(d+3)%4]
                # Both ends on the fixed rim cannot merge; a side vertex keeps a face
                # on the rim and three inside.
                if a<n and c<n or any(len(faces[v])<(2 if v<n else 4) for v in (b,e)):
                    continue
                if len(connected[a]&connected[c])!=2 or len(face_sets[a]&face_sets[c])!=1:
                    continue
                kept=c if c<n else a
                after=(abs(len(faces[a])+len(faces[c])-2-ideal[kept])
                       +abs(len(faces[b])-1-ideal[b])+abs(len(faces[e])-1-ideal[e]))
                before=sum(abs(len(faces[v])-ideal[v]) for v in (a,c,b,e))
                p,q=points[a],points[c]
                dx,dy,dz=p.x-q.x,p.y-q.y,p.z-q.z
                ranked.append((after-before,dx*dx+dy*dy+dz*dz,f,d))
        ranked.sort()
        by_corners={tuple(sorted(quad)):f for f,quad in enumerate(quads) if quad is not None} if images else {}
        legal={(f,d) for _,_,f,d in ranked} if images else set[tuple[int,int]]()
        touched=[False]*len(points)
        start=alive
        for _,_,f,d in ranked:
            if alive==target:
                break
            # Faces around an untouched vertex are unchanged since this round's ranking.
            quad=quads[f]
            if quad is None:
                continue
            a,c=quad[d],quad[d+2]
            kept,gone=(c,a) if c<n else (a,c)
            # Each member: face, diagonal, kept vertex, merged vertex, reflection used.
            orbit: list[tuple[int,int,int,int,int | None]]=[(f,d,kept,gone,None)]
            paired=True
            for m,image in enumerate(images):
                g=by_corners.get(tuple(sorted(image[v] for v in quad)))
                other=None if g is None else quads[g]
                if g is None or other is None or image[a] not in other:
                    paired=False
                    break
                member=g,other.index(image[a])%2
                if any((row[0],row[1])==member for row in orbit):
                    continue
                # A reflection onto the face's other diagonal has no symmetric merge.
                if any(row[0]==g for row in orbit) or member not in legal:
                    paired=False
                    break
                orbit.append((g,member[1],image[kept],image[gone],m))
            if not paired or len(orbit)>alive-target:
                continue
            around: dict[int,int]={}
            clear=True
            for g,e,_,_,_ in orbit:
                face=quads[g]
                if face is None or touched[face[e]] or touched[face[e+2]]:
                    clear=False
                    break
                for h in (*faces[face[e]],*faces[face[e+2]]):
                    for v in corners_of(h):
                        # Overlapping neighborhoods would make one merge change another's test.
                        if touched[v] or around.setdefault(v,g)!=g:
                            clear=False
                if not clear:
                    break
            if not clear:
                continue
            if kept<n:
                place=points[kept]
            else:
                hit=source.tree.find_nearest(mix(points[a],points[c],.5))[0]
                if hit is None:
                    continue
                place=hit
            # A merge across a mirror plane lands on it.
            for m,image in enumerate(images):
                if image[kept]==gone:
                    place=Vector(tuple(0. if masks[m]>>k&1 else place[k] for k in range(3)))
            saved=[(row[2],points[row[2]]) for row in orbit]
            for _,_,keep,_,m in orbit:
                # A reflected rim vertex keeps its own captured position.
                if keep>=n:
                    points[keep]=place if m is None else reflect(place,masks[m])
            moved: list[tuple[int,tuple[int,...]]]=[]
            for g,e,keep,lose,_ in orbit:
                face=corners_of(g)
                moved.extend((h,tuple(keep if v==lose else v for v in corners_of(h)))
                             for h in (*faces[face[e]],*faces[face[e+2]]) if h!=g)
            if not sound([face for _,face in moved]):
                for v,p in saved:
                    points[v]=p
                continue
            if retain_partial:
                history.append((saved,[(h,corners_of(h)) for h,_ in moved]
                                      +[(g,corners_of(g)) for g,_,_,_,_ in orbit]))
            for h,face in moved:
                quads[h]=face
            for g,_,keep,lose,_ in orbit:
                quads[g]=None
                for image in images:
                    if image[keep]==lose:
                        image[keep]=keep
            alive-=len(orbit)
            for v in around:
                touched[v]=True
        if alive==start:
            break
    if alive==len(members):
        return None
    # A Density request can keep a smaller step when the full reduction fails.
    while True:
        check_deadline(deadline,'checking the stepped-down surface')
        ids={v:v for v in range(n)}
        kept_points=points[:n]
        faces_out: list[tuple[int,...]]=[]
        for quad in quads:
            if quad is None:
                continue
            for v in quad:
                if v not in ids:
                    ids[v]=len(kept_points)
                    kept_points.append(points[v])
            faces_out.append(tuple(ids[v] for v in quad))
        fitted=verify(n,kept_points,faces_out,[slots[0] if slots else 0]*len(faces_out),masks,axes,
                      relax,[],area,source,deadline)
        if fitted is not None:
            return fitted
        if len(history)<=1:
            return None
        saved,replaced=history.pop()
        for v,p in saved:
            points[v]=p
        for h,quad in replaced:
            quads[h]=quad



def candidate(data: MeshData, rim: tuple[int,...], members: set[int], center: Vector, normal: Vector,
              slots: list[int], masks: tuple[int,...], axes: tuple[int,...], factor: float | None,
              spacing: int, relax: bool, deadline: float | None, by_shape: bool,first: list[Vector],
              corners: dict[int,list[int]],vertices: list[int],depth: float,circumference: float,
              deep: bool) -> tuple[Patch,tuple[int,...]] | None:
    n=len(rim)
    labels=dict(zip(sorted(members),slots))
    remaining=members.copy()
    original=list(rim)
    original_set=set(original)
    edges: set[int]={e for f in members for e in integer_list(data.face_edges(f))
           if all(v in original_set for v in batch_boundary.ends(data,e))
           and sum(k in members for k in integer_list(data.edge_faces.at(e)))==1}
    sections=[first]
    distances=[0.]
    areas: list[float]=[]
    materials: list[int]=[]
    anchors=[0]
    prior: list[Vector]=[]
    end: set[int] | None=None
    if by_shape:
        heights={v:(data.point(v)-center).dot(normal) for v in vertices}
        # Equal extremes on both sides of the rim plane resolve to the last vertex, as in the engine.
        tip=max(reversed(heights.values()),key=abs)
        end={f for f,vs in corners.items() if all(abs(heights[v]-tip)<=depth*1e-5 for v in vs)}
        if not end or end==members or len({labels.get(f,0) for f in end})!=1:
            return None
    while remaining and remaining!=end:
        check_deadline(deadline,'spacing surface rows')
        cut=(remaining-end if end is not None else
             {f for e in edges for f in integer_list(data.edge_faces.at(e)) if f in remaining})
        if not cut or cut==remaining:
            break
        label=labels.get(min(cut),0)
        if any(labels.get(f,0)!=label for f in cut):
            break
        face_edges: set[int]={e for f in cut for e in integer_list(data.face_edges(f))}
        edges={e for e in face_edges if any(f in remaining and f not in cut
                                             for f in integer_list(data.edge_faces.at(e)))}
        loops,branches=batch_boundary.trace_rings(data,edges)
        if branches or len(loops)!=1:
            break
        ring=loops[0]
        inside=set(ring)
        if (len(ring)<4 or len(ring)%2 or inside.intersection(original)
                or not by_shape and not {v for f in cut for v in corners[f]}<=inside.union(original)
                or areas and len(ring)!=len(original) and all(len(corners[f])==4 for f in remaining)):
            break
        winding=set(zip(ring,ring[1:]+ring[:1]))
        if not any((p,vs[(i+1)%len(vs)]) in winding for f in integer_list(data.edge_faces.at(min(edges)))
                   if f in remaining and f not in cut for vs in [corners[f]] for i,p in enumerate(vs)):
            ring.reverse()
        last=sections[-1]
        current=[data.point(v) for v in ring]
        linked={b for e in face_edges for pair in [batch_boundary.ends(data,e)]
                for a,b in (pair,pair[::-1]) if a==original[0] and b in inside}
        samples=min(32,len(last))
        start=(ring.index(next(iter(linked))) if not by_shape and len(linked)==1 and len(ring)==len(original)
               else min(range(len(ring)),key=lambda i:sum((along(last,j/samples)-
                        along(current,j/samples+i/len(ring))).length_squared for j in range(samples))))
        current=current[start:]+current[:start]
        steps=[along(current,j/len(last))-p for j,p in enumerate(last)]
        travel=sum(s.length for s in steps)/len(last)
        if not travel:
            break
        original=ring[start:]+ring[:start]
        index=len(areas)
        turned=len(prior)==len(steps) and 2*sum(a.dot(b)<.8*a.length*b.length
                                               for a,b in zip(prior,steps))>=len(steps)
        if index and (turned or materials[-1]!=label or len(sections[-2])!=len(last)
                      or len(current)!=len(last)):
            anchors.append(index)
        areas.append(.5*(perimeter(last)+perimeter(current))*travel)
        materials.append(label)
        sections.append(current)
        distances.append(distances[-1]+travel)
        remaining.difference_update(cut)
        prior=steps
    if not areas or not deep and len(areas)<n:
        return None
    single=by_shape or len(remaining)==1
    k=len(original)
    if (not by_shape and single and len(corners[min(remaining)])!=k or
            not single and any(len(corners[f])!=4 for f in remaining)):
        return None
    core=k//4*(k//2-k//4) if single else len(remaining)
    # A density factor leaves the generated cap out of `target`; bound it here.
    if single and core>65536:
        return None
    area=sum(areas)
    target=len(members)*factor if factor is not None else core+area/(spacing*circumference/n)**2
    if not isfinite(target) or target>65536:
        return None
    anchors.append(len(areas))
    spans=list(zip(anchors,anchors[1:]))
    while spans:
        check_deadline(deadline,'spacing surface rows')
        a,b=spans.pop()
        if b<=a+1 or len(sections[a])!=len(sections[b]):
            continue
        worst=.2*sqrt(area/max(1,target))
        split=0
        for j in range(a+1,b):
            t=(distances[j]-distances[a])/(distances[b]-distances[a])
            deviation=max((mix(p,q,t)-r).length for p,q,r in zip(sections[a],sections[b],sections[j]))
            if deviation>worst:
                worst,split=deviation,j
        if split:
            anchors.append(split)
            spans.extend(((a,split),(split,b)))
    anchors.sort()
    points=first.copy()
    faces: list[tuple[int,...]]=[]
    output_slots: list[int]=[]
    fixed: list[int]=[]
    lower=list(range(n))
    for a,b in zip(anchors,anchors[1:]):
        upper=list(range(len(points),len(points)+len(sections[b])))
        points.extend(sections[b])
        fixed.extend(upper)
        # The share is exactly 1 for a single span; keep the engine's operation order so
        # a half-row request rounds the same way in both.
        height=max(1,floor(.5+(target-core)*(sum(areas[a:b])/area)/len(upper)))
        uv,polys,_=sector_template(len(lower),len(upper),height,0,True,deadline)
        ids: list[int]=[]
        for lo,hi,v in uv:
            if v==0 or v==1:
                row,u=(lower,lo) if v==0 else (upper,hi)
                ids.append(row[round(u*len(row))%len(row)])
            else:
                dist=distances[a]*(1-v)+distances[b]*v
                j=max(a,bisect_right(distances,dist,a,b)-1)
                u=lo*(1-v)+hi*v
                ids.append(len(points))
                points.append(mix(along(sections[j],u),along(sections[j+1],u),
                              (dist-distances[j])/(distances[j+1]-distances[j])))
        faces.extend(tuple(ids[i] for i in f) for f in polys)
        output_slots.extend([materials[a]]*len(polys))
        lower=upper
    strips=len(faces)
    if single:
        _=cap(lower,points,faces)
        output_slots.extend([labels.get(min(remaining),0)]*core)
    else:
        remap=dict(zip(original,lower))
        for f in sorted(remaining):
            for v in corners[f]:
                if v not in remap:
                    remap[v]=len(points)
                    points.append(data.point(v))
            faces.append(tuple(remap[v] for v in corners[f]))
            output_slots.append(labels.get(f,0))
    if any((1,0) in zip(f,f[1:]+f[:1]) for f in faces[:strips]):
        faces[:strips]=[f[::-1] for f in faces[:strips]]
    source=triangle_source(data,corners,vertices)
    return verify(n,points,faces,output_slots,masks,axes,relax,fixed,area,source,deadline)


def single_sheet(data: MeshData,ring: tuple[int,...],members: frozenset[int],deadline: float | None) -> bool:
    native=data.native_regions(deadline)
    if native is not None:
        with geometry_core.native_call('checking the surface against its rim plane',retry=True):
            return native.single_sheet(ring,members,geometry_core.remaining_seconds(deadline))
    _,normal=batch_patch.plane([data.point(v) for v in ring],set(ring))
    faces={f:integer_list(data.corners(f)) for f in members}
    source = triangle_source(data,faces,sorted({v for face in faces.values() for v in face}))
    points,triangles = source.points,source.triangles
    sign=0.
    for a,b,c in triangles:
        check_deadline(deadline,'checking the surface against its rim plane')
        face=(Vector(points[b])-Vector(points[a])).cross(Vector(points[c])-Vector(points[a]))
        projected=face.dot(normal)
        if abs(projected)<=1e-6*face.length or sign*projected<0:
            return False
        sign=1. if projected>0 else -1.
    return sign!=0.


def fit_connectivity(data: MeshData,ring: tuple[int,...],members: set[int],template: Patch,
                     deadline: float | None) -> Patch:
    n=len(ring)
    points=[data.point(v) for v in ring]
    center,normal=batch_patch.plane(points,set(ring))
    polygons={f:integer_list(data.corners(f)) for f in members}
    source=triangle_source(data,polygons,sorted({v for f in polygons.values() for v in f}))
    reach=max((Vector(p)-center).length for p in source.points)*2
    for coords in template.points[n:]:
        check_deadline(deadline,'placing layout vertices on the original surface')
        p=Vector(coords)
        hits=[hit for direction in (normal,-normal) if
              (hit:=source.tree.ray_cast(p,direction,reach)[0]) is not None]
        if not hits:
            hit,_,_,dist=source.tree.find_nearest(p)
            if hit is None or dist is None or dist>reach*1e-6:
                raise CircleRetry('A layout vertex falls outside the selected surface.')
            hits.append(hit)
        points.append(min(hits,key=lambda hit:(hit-p).length_squared))
    fitted=verify(n,points,list(template.faces),[],(),(),False,[],surface_area(source),source,deadline,required=True)
    assert fitted is not None
    return fitted[0]


def cells_sound(points: list[Vector],faces: list[tuple[int,...]],deadline: float | None) -> bool:
    """`check_cells` for a few faces of a large layout, without packing every point."""
    local=sorted({v for face in faces for v in face})
    ids={v:i for i,v in enumerate(local)}
    return check_cells(np.asarray([points[v] for v in local],dtype=np.float32),
                       [tuple(ids[v] for v in face) for face in faces],deadline)


def check_cells(coords: np.ndarray[tuple[int,...],np.dtype[np.float32]],faces: list[tuple[int,...]],
                deadline: float | None) -> bool:
    offsets=np.asarray([0,*np.cumsum([len(f) for f in faces])],dtype=np.int32)
    invalid=batch_face_checks.failures(coords[[v for f in faces for v in f]],offsets,deadline)
    for i in invalid:
        faces[i]=faces[i][1:]+faces[i][:1]
    if invalid:
        repaired=[faces[i] for i in invalid]
        ends=np.asarray([0,*np.cumsum([len(f) for f in repaired])],dtype=np.int32)
        if batch_face_checks.failures(coords[[v for f in repaired for v in f]],ends,deadline):
            return False
    return True


def verify(n: int,points: list[Vector],faces: list[tuple[int,...]],output_slots: list[int],
           masks: tuple[int,...],axes: tuple[int,...],relax: bool,fixed: list[int],area: float,
           source: Surface,deadline: float | None, *, required: bool=False) -> tuple[Patch,tuple[int,...]] | None:
    def refuse(reason: str, kind: Reason = NO_REASON) -> None:
        if required:
            raise CircleRetry(reason,reasons=kind)
    coords=np.asarray(points,dtype=np.float32)
    if not check_cells(coords,faces,deadline):
        return refuse('A generated face is concave or has no area on the original surface.')
    layout=Patch(n,tuple(map(xyz,points)),tuple(faces))
    def admits(patch: Patch) -> bool:
        return all(not (min(patch.points[v][axis] for v in f)<-MIRROR_DISTANCE and
                        max(patch.points[v][axis] for v in f)>MIRROR_DISTANCE)
                   for f in patch.faces for axis in axes)
    if not admits(layout):
        return refuse('An inset face crosses a protected mirror plane.',Reason.SEAM_CROSSING)
    if not triangles_clear(layout,deadline):
        return refuse('Two faces in the surface rows intersect.')
    if not (invariant(layout,masks,MIRROR_DISTANCE,deadline) or invariant(layout,masks,0.,deadline)):
        return refuse('The surface rows do not match the enabled reflection.')
    if relax:
        try:
            fitted=physical_relax.smooth(layout,masks,deadline,tuple(fixed),
                                         source_surface=(source.points,source.triangles))
            if admits(fitted) and covers(fitted,area,source,deadline):
                return fitted,tuple(output_slots)
        except CircleRetry:
            pass
    if not covers(layout,area,source,deadline):
        return refuse('The generated faces span too far from the selected surface at this row spacing.',
                      Reason.SURFACE_SPAN)
    return layout,tuple(output_slots)

def radial_sections(data: MeshData,rim: tuple[int,...],members: set[int],center: Vector,normal: Vector,
                    slot: int,masks: tuple[int,...],axes: tuple[int,...],factor: float | None,
                    spacing: int,relax: bool,deadline: float | None) -> tuple[Patch,tuple[int,...]] | None:
    points=[data.point(v) for v in rim]
    n=len(rim)
    circumference=perimeter(points)
    radius=circumference/tau
    if radius<=0:
        return None
    corners={f:integer_list(data.corners(f)) for f in members}
    vertices=sorted({v for vs in corners.values() for v in vs})
    coords=[data.point(v) for v in vertices]
    heights=[(p-center).dot(normal) for p in coords]
    tip=max(reversed(heights),key=abs)
    depth=abs(tip)
    if depth<=radius*.5:
        return None
    axis=normal if tip>0 else -normal
    tips=[p for p,h in zip(coords,heights) if abs(h-tip)<=depth*1e-5]
    lean=sum(tips,Vector())/len(tips)-center-axis*depth
    directions=[(d-axis*d.dot(axis)).normalized() for p in points for d in (p-center,)]
    reach=4*max((p-center).length for p in coords)
    source=triangle_source(data,corners,vertices)
    tree=source.tree
    area=surface_area(source)
    target=len(members)*factor if factor is not None else area/(spacing*circumference/n)**2
    core=n//4*(n//2-n//4)
    if not isfinite(target) or target>65536 or core>65536:
        return None
    layers=max(1,floor(.5+(target-core)/n))
    upper=max(depth-.55*radius,depth*.1)
    side=min(layers,max(1,floor(.5+layers*upper/(upper+radius))))
    last=list(range(n))
    profile: list[Vector]=[]
    mid=center
    faces: list[tuple[int,...]]=[]
    for j in range(1,layers+1):
        check_deadline(deadline,'fitting sections to the original surface')
        start=len(points)
        if j<=side:
            level=upper*j/side
            mid=center+axis*level+lean*(level/depth)
            profile.clear()
            for direction in directions:
                hit=tree.ray_cast(mid+direction*reach,-direction,reach)[0]
                if hit is None:
                    return None
                profile.append(hit)
                points.append(hit)
        else:
            t=(j-side)/(layers-side+(n//4)/2)
            for p in profile:
                hit=tree.ray_cast(mix(p,mid,t)+axis*reach,-axis,2*reach)[0]
                if hit is None:
                    return None
                points.append(hit)
        row=list(range(start,start+n))
        faces.extend((last[i],last[(i+1)%n],row[(i+1)%n],row[i]) for i in range(n))
        last=row
    start=len(points)
    mirror=None
    seam=0
    width=n//4
    if len(masks)==1 and masks[0] in (1,2,4) and width%2==0:
        mirror=masks[0].bit_length()-1
        seam=min(range(n),key=lambda i:abs(points[i][mirror]))
        for i in range(n):
            reflected=points[i].copy()
            reflected[mirror]*=-1
            if (reflected-points[(2*seam-i)%n]).length>MIRROR_DISTANCE:
                return None
        shift=(seam-width//2)%n
        last=last[shift:]+last[:shift]
    grid=cap(last,points,faces)
    for i in range(start,len(points)):
        if (i-start)%128==0:
            check_deadline(deadline,'fitting sections to the original surface')
        hit=tree.ray_cast(points[i]+axis*reach,-axis,2*reach)[0]
        if hit is None:
            return None
        points[i]=hit
    if mirror is not None:
        def pair(a: int,b: int) -> None:
            if a>b:
                return
            q=points[b].copy()
            q[mirror]*=-1
            points[a]=(points[a]+q)*.5
            points[b]=points[a].copy()
            points[b][mirror]*=-1
        for base in range(n,start,n):
            for i in range(n):
                pair(base+i,base+(2*seam-i)%n)
        for i,a in enumerate(grid):
            if a>=start:
                x=i%(width+1)
                pair(a,grid[i+width-2*x])
    return verify(n,points,faces,[slot]*len(faces),masks,axes,relax,[],area,source,deadline)

def material_sections(data: MeshData,rim: tuple[int,...],members: set[int],slots: list[int],
                      masks: tuple[int,...],axes: tuple[int,...],factor: float | None,
                      spacing: int,relax: bool,deadline: float | None
                      ) -> tuple[Patch,tuple[int,...]] | None:
    ids=sorted(members)
    corners={f:integer_list(data.corners(f)) for f in ids}
    groups=domains(list(corners.values()),slots,deadline)
    if len(groups)!=2:
        return None
    groups.sort(key=lambda group:len(group[1]))
    (side,outer),(end,inner)=groups
    if outer or len(inner)<4 or len(inner)%2 or set(inner).intersection(rim):
        return None
    band={ids[i]:corners[ids[i]] for i in side}
    cap_faces={ids[i] for i in end}
    facts=batch_boundary.Facts.capture(data,set(band))
    loops,branches=batch_boundary.trace_rings(data,facts.boundary)
    # Two borders and an annular Euler characteristic: the band has no handle.
    if (branches or {frozenset(r) for r in loops}!={frozenset(rim),frozenset(inner)}
            or len(facts.vertices)+len(band)!=len(facts.edges)):
        return None
    band_source=triangle_source(data,band,sorted(facts.vertices))
    full_source=triangle_source(data,corners,sorted({v for vs in corners.values() for v in vs}))
    full_area=surface_area(full_source)
    if full_area<=0:
        return None
    outside=[data.point(v) for v in rim]
    inside=[data.point(v) for v in inner]
    try:
        center,normal=batch_patch.plane(inside,set(inner))
    except CircleRetry:
        return None
    target=len(members)*factor if factor is not None else full_area/(spacing*perimeter(outside)/len(rim))**2
    caps: dict[int,tuple[Patch,tuple[int,...]] | None]={}
    for points,faces in batch_surface_bridge.bridge(outside,inside,band_source.tree,masks,deadline):
        count=len(faces)
        if count not in caps:
            caps[count]=radial_sections(data,tuple(inner),cap_faces,center,normal,slots[end[0]],
                masks,axes,max(1.,target-count)/len(cap_faces),spacing,relax,deadline)
        fitted=caps[count]
        if fitted is None:
            continue
        cap_layout,cap_slots=fitted
        seam=list(range(len(rim),len(rim)+len(inner)))
        local=seam+list(range(len(points),len(points)+len(cap_layout.points)-len(inner)))
        points.extend(Vector(p) for p in cap_layout.points[len(inner):])
        labels=[slots[side[0]]]*len(faces)+list(cap_slots)
        faces.extend(tuple(local[v] for v in f) for f in cap_layout.faces)
        layout=verify(len(rim),points,faces,labels,masks,axes,False,seam,full_area,full_source,deadline)
        if layout is not None:
            return layout
    return None


def mirrored_border(points: list[Vector],axes: list[int]) -> list[Vector]:
    """Border points made exact mirror images of their partners across each axis.

    Spokes project points from inside a curved surface to their nearest surface point,
    which is ill-conditioned: the last-bit differences between mirrored rim vertices
    would otherwise send mirrored spokes to different facets.
    """
    result=[p.copy() for p in points]
    for axis in axes:
        tree=KDTree(len(result))
        for i,p in enumerate(result):
            tree.insert(p,i)
        tree.balance()
        for i,p in enumerate(result):
            reflected=p.copy()
            reflected[axis]=-reflected[axis]
            _,j,distance=tree.find(reflected)
            if j is None or j<i or distance is None or distance>MIRROR_DISTANCE:
                continue
            partner=result[j].copy()
            partner[axis]=-partner[axis]
            middle=(p+partner)/2
            if j==i:
                middle[axis]=0.
            result[i]=middle
            result[j]=middle.copy()
            result[j][axis]=-middle[axis]
    return result


def seam_corners(points: list[Vector],axes: tuple[int,...],width: int) -> list[int]:
    """Grid corners that centre a side on each rim vertex lying on a protected mirror
    plane. A corner on the plane would put the plane along a grid diagonal, through faces."""
    n=len(points)
    half=n//2
    found: list[int]=[]
    if not half or width%2:
        return found
    for axis in axes:
        for i,p in enumerate(points):
            if abs(p[axis])<=MIRROR_DISTANCE:
                corner=(i+n-width//2)%n%half
                if corner not in found:
                    found.append(corner)
    return found


def grid_corners(points: list[Vector]) -> tuple[int,int,list[float]]:
    n=len(points)
    def turn(i: int) -> float:
        return 1.-(points[i]-points[(i-1)%n]).normalized().dot((points[(i+1)%n]-points[i]).normalized())
    half=n//2
    bends=[turn(i)+turn(i+half) for i in range(half)]
    corner=0
    for i in range(1,half):
        if bends[i]>bends[corner]+1e-5:
            corner=i
    width=n//4
    for i in range(1,half):
        if bends[(corner+i)%half]>bends[(corner+width)%half]+1e-5:
            width=i
    return corner,width,bends


def grid_partitions(border: list[Vector],bends: list[float],deadline: float | None) -> list[tuple[float,int,int]]:
    n=len(border)
    half=n//2
    lengths=[0.]
    for i in range(2*n):
        lengths.append(lengths[-1]+(border[(i+1)%n]-border[i%n]).length)
    def side_cost(c: int,width: int) -> tuple[float,int,int]:
        corners=(c,c+width,c+half,c+half+width,c+n)
        score=sum(log(max(1.,(lengths[b]-lengths[a])/max(1e-12,(border[b%n]-border[a%n]).length)))
                  for a,b in zip(corners,corners[1:]))
        return score-.12*(bends[c]+bends[(c+width)%half]),c,width
    starts=sorted(range(half),key=lambda c:-bends[c])[:32]
    ranked: list[tuple[float,int,int]]=[]
    for c in starts:
        check_deadline(deadline,'ranking rectangular grid corners')
        ranked.extend(side_cost(c,width) for width in range(1,half//2+1))
    return sorted(ranked)


def odd_inset(data: MeshData,rim: tuple[int,...],members: set[int],loops: int,masks: tuple[int,...],
              axes: tuple[int,...],relax: bool,deadline: float | None,
              wanted: float | None = None) -> tuple[Patch,int,bool]:
    """An odd rim with Allow Tris, matching the engine.

    One rim vertex becomes the tip of the single triangle and the grid inset fills the
    even rim that remains. Sharper corners are tried first. On a three-edge rim the rest
    is one edge, so the triangle is the whole fill.
    """
    face_sizes={len(data.corners(f)) for f in members}
    if wanted is not None and wanted>len(members) and face_sizes=={3,4}:
        fitted=refine_source_rows(data,rim,members,[],masks,axes,relax,wanted,deadline)
        if fitted is not None and source_repair.layout_clear(data,rim,members,fitted[0],deadline):
            return fitted[0],0,False
    n=len(rim)
    border=[data.point(v) for v in rim]
    def turn(i: int) -> float:
        return 1.-(border[i]-border[i-1]).normalized().dot((border[(i+1)%n]-border[i]).normalized())
    corners={f:integer_list(data.corners(f)) for f in members}
    source=triangle_source(data,corners,sorted({v for face in corners.values() for v in face}))
    size=surface_area(source)
    first: CircleRetry | None=None
    best: tuple[float,Patch,int] | None=None
    limited=False
    for k in sorted(range(n),key=lambda i:(-turn(i),i)):
        try:
            check_deadline(deadline,'fitting a grid inside an odd rim')
            points=list(border)
            faces: list[tuple[int,...]]=[]
            count=0
            if n>3:
                even=rim[:k]+rim[k+1:]
                if wanted is None:
                    inner,count=inset_counted(data,even,members,True,loops,masks,axes,relax,deadline)
                else:
                    inner=inset_density_layout(data,even,members,masks,axes,relax,max(1.,wanted-1.),deadline)
                points.extend(Vector(p) for p in inner.points[n-1:])
                faces.extend(tuple(v if v<k else v+1 for v in face) for face in inner.faces)
            faces.append(((k-1)%n,k,(k+1)%n))
            result=verify(n,points,faces,[],masks,axes,False,[],size,source,deadline,required=True)
            assert result is not None
            if not source_repair.layout_clear(data,rim,members,result[0],deadline):
                raise CircleRetry('The replacement would cross an unselected face.')
            miss=0. if wanted is None else abs(len(result[0].faces)-wanted)
            if miss<=.5:
                return result[0],count,False
            if best is None or miss<best[0]:
                best=miss,result[0],count
        except CalculationLimit:
            if best is None:
                raise
            limited=True
            break
        except CircleRetry as error:
            first=first or error
    if best is not None:
        return best[1],best[2],limited
    raise first or CircleRetry('No odd-rim grid passed the checks on the original surface.')


def manual_inset(data: MeshData,rim: tuple[int,...],members: set[int],grid: bool,loops: int,
                 masks: tuple[int,...],axes: tuple[int,...],relax: bool,deadline: float | None,
                 allow_tris: bool=False) -> tuple[Patch,int]:
    if grid and allow_tris and len(rim)%2:
        layout,used,_=odd_inset(data,rim,members,loops,masks,axes,relax,deadline)
        return layout,used
    try:
        return inset_counted(data,rim,members,grid,loops,masks,axes,relax,deadline)
    except CircleRetry as refusal:
        first=refusal
        if not grid or loops>0 or len(rim)<4 or len(rim)%2 or not members:
            raise
        facts=batch_boundary.Facts.capture(data,members)
        if (len(facts.vertices)+len(members)!=len(facts.edges)+1 or
                batch_boundary.ring_edges(data,list(rim),facts.boundary)!=facts.boundary):
            raise
    border=[data.point(v) for v in rim]
    _,_,bends=grid_corners(border)
    for _,corner,width in grid_partitions(border,bends,deadline):
        candidate=intrinsic_rows(data,rim,members,[],masks,axes,None,relax,deadline,
                                 peel=False,fixed_corners=(corner,width))
        if candidate is not None:
            return candidate[0],0
    # A mirror-plane refusal names its own remedy; keep it over the general report.
    if Reason.SEAM_CROSSING in first.reasons:
        raise first
    raise CircleRetry('No tested rectangular grid passed the checks on the original surface.')


def intrinsic_rows(data: MeshData,rim: tuple[int,...],members: set[int],slots: list[int],
                   masks: tuple[int,...],axes: tuple[int,...],factor: float | None,
                   relax: bool,deadline: float | None, *, peel: bool=True,
                   fixed_corners: tuple[int,int] | None=None) -> tuple[Patch,tuple[int,...]] | None:
    border=[data.point(v) for v in rim]
    corner,w,bends=grid_corners(border)
    n=len(rim)
    manual_core=w*(n//2-w)
    corners={f:integer_list(data.corners(f)) for f in sorted(members)}
    counts=Counter(v for face in corners.values() for v in face) if factor is not None and all(
            len(f)==4 for f in corners.values()) else Counter[int]()
    ends=[i for i,v in enumerate(rim) if counts.get(v)==1]
    if fixed_corners is not None:
        corner,w=fixed_corners
    elif len(ends)==4 and ends[2]-ends[0]==ends[3]-ends[1]==n//2:
        corner,w=ends[0],ends[1]-ends[0]
    elif factor is not None:
        _,corner,w=grid_partitions(border,bends,deadline)[0]

    h=n//2-w
    target=w*h if factor is None else len(members)*factor
    if target>65536 or w*h>65536:
        return None
    vertices=[*rim,*sorted({v for face in corners.values() for v in face}-set(rim))]
    source=triangle_source(data,corners,vertices)
    area=surface_area(source)
    best: tuple[Patch,tuple[int,...]] | None=None
    score=float('inf')
    def offer(layout: Patch) -> None:
        nonlocal best,score
        count=len(layout.faces)
        # A density request moves the face count toward its target; a layout on the
        # other side of the source count, or level with it, is no step in that direction.
        if factor is not None and target!=len(members) and (count-len(members))*(target-len(members))<=0:
            return
        rating=density_quality.measure(layout,area/target).cost+4*abs(log(count/target))
        if rating<score:
            score=rating
            best=layout,(slots[0] if slots else 0,)*count
    try:
        if factor is not None:
            regular=max(0,round((target-manual_core)/n))
            for k in sorted({0,regular,max(0,regular-1),regular+1},key=lambda i:(abs(manual_core+i*n-target),i)):
                if manual_core+k*n<=65536:
                    try:
                        offer(inset(data,rim,members,True,k,masks,axes,relax,deadline))
                    except CircleRetry:
                        pass
        if peel and factor is not None:
            outer=set(rim)
            collar={f for f,face in corners.items() if not outer.isdisjoint(face)}
            core=members-collar
            if len(core)>=2 and 0<len(collar)<target and all(len(corners[f])==4 for f in collar):
                try:
                    seam=tuple(batch_boundary.region_boundary(data,core,deadline=deadline,expand=False))
                    fixed=[*rim,*sorted({v for f in collar for v in corners[f]}-outer)]
                    local_fixed={v:i for i,v in enumerate(fixed)}
                    facts=batch_boundary.Facts.capture(data,core)
                    if (len(seam)>=4 and len(seam)%2==0 and all(v in local_fixed for v in seam)
                            and len(facts.boundary)==len(seam) and len(facts.vertices)+len(core)==len(facts.edges)+1):
                        inside=intrinsic_rows(data,seam,core,[],masks,axes,(target-len(collar))/len(core),
                                              relax,deadline,peel=False)
                        if inside is not None:
                            inner=inside[0]
                            indices=[*(local_fixed[v] for v in seam),
                                     *range(len(fixed),len(fixed)+len(inner.points)-len(seam))]
                            assembled=[tuple(local_fixed[v] for v in corners[f]) for f in sorted(collar)]
                            def forward(faces: list[tuple[int,...]] | tuple[tuple[int,...],...],a: int,b: int) -> bool:
                                return any((a,b) in zip(f,f[1:]+f[:1]) for f in faces)
                            flip=forward(assembled,indices[0],indices[1])==forward(inner.faces,0,1)
                            assembled.extend(tuple(indices[v] for v in (f[::-1] if flip else f)) for f in inner.faces)
                            positioned=[*(data.point(v) for v in fixed),*(Vector(p) for p in inner.points[len(seam):])]
                            fitted=verify(n,positioned,assembled,[],masks,axes,False,[],area,source,deadline)
                            if fitted is not None:
                                offer(fitted[0])
                except CircleRetry:
                    pass
        local={v:i for i,v in enumerate(vertices)}
        physical=[data.point(v) for v in vertices]
        polygons=tuple(tuple(local[v] for v in face) for face in corners.values())
        boundary: list[Point]=[(0.,0.,0.)]*len(vertices)
        for i,(x,y) in enumerate(density_band.perimeter(w,h)):
            boundary[(corner+i)%n]=(x/w,y/h,0.)
        uv=harmonic(boundary,n,polygons,deadline,physical)
        def determinant(a: Vector,b: Vector,c: Vector) -> float:
            return (b.x-a.x)*(c.y-a.y)-(b.y-a.y)*(c.x-a.x)
        flat=[Vector(p) for p in uv]
        triangles=[t for t in source.triangles if determinant(*(flat[i] for i in t))!=0.]
        if not triangles:
            return best
        tree=BVHTree.FromPolygons(uv,triangles,all_triangles=True)
        specs: list[tuple[float,int,int,int]]=[]
        specs.append((w*h-target,0,0,0))
        if factor is not None:
            for xp in range(min(3,w//2)+1):
                for yp in range(min(3,h//2)+1):
                    cw,ch=w+2*xp,h+2*yp
                    first=cw*ch+n+2*(xp+yp)
                    stride=2*(cw+ch)
                    near=max(0,round((target-first)/stride))+1
                    for k in range(max(1,near-1),near+2):
                        count=first+(k-1)*stride
                        if count<=65536:
                            specs.append((count-target,xp,yp,k))
        specs.sort(key=lambda s:(abs(s[0]),s[1]+s[2],s[3]))
        for _,xp,yp,k in specs[:8]:
            layout=(density_band.template(w,h,xp,yp,k,uniform=True) if k else template(w,h))
            points=border.copy()
            for u,v in layout.uv[n:]:
                check_deadline(deadline,'placing inset rows on the source')
                station=Vector((u,v,0.))
                _,_,tri,distance=tree.find_nearest(station)
                if tri is None or distance is None or distance>1e-5:
                    break
                a,b,c=triangles[tri]
                det=determinant(flat[a],flat[b],flat[c])
                t=determinant(flat[a],station,flat[c])/det
                s=determinant(flat[a],flat[b],station)/det
                points.append(physical[a]+(physical[b]-physical[a])*t+(physical[c]-physical[a])*s)
            else:
                faces=[tuple((v+corner)%n if v<n else v for v in f) for f in layout.faces]
                fitted=verify(n,points,faces,[],masks,axes,relax,[],area,source,deadline)
                if fitted is not None:
                    offer(fitted[0])
    except CircleRetry:
        pass
    except geometry_core.CalculationLimit:
        if best is None:
            raise
    return best


def inset(data: MeshData, rim: tuple[int,...], members: set[int], grid: bool, loops: int,
          masks: tuple[int,...], axes: tuple[int,...], relax: bool, deadline: float | None, target: float | None = None) -> Patch:
    return inset_counted(data,rim,members,grid,loops,masks,axes,relax,deadline,target)[0]


def inset_counted(data: MeshData, rim: tuple[int,...], members: set[int], grid: bool, loops: int,
                  masks: tuple[int,...], axes: tuple[int,...], relax: bool, deadline: float | None,
                  target: float | None = None, *, center_pole: bool = True) -> tuple[Patch,int]:
    """The fitted layout with the ring count it uses, which automatic Loops chooses."""
    # Only a target makes the core search below exhaustive, and so worth remembering. The
    # refusal holds for one surface tolerance: a looser one can admit a refused layout.
    key=((rim,frozenset(members),masks,axes,relax,loops,surface_tolerance.get(),center_pole)
         if grid and target is not None and loops>=0 else None)
    if key in data.inset_refusals:
        reason,kinds=data.inset_refusals[key]
        raise CircleRetry(reason,reasons=Reason(kinds))
    trials=None
    if key is not None:
        if key not in data.inset_trials and len(data.inset_trials)>=8:
            del data.inset_trials[next(iter(data.inset_trials))]
        trials=data.inset_trials.setdefault(key,{})
    corners={f:integer_list(data.corners(f)) for f in members}
    vertices=sorted({v for f in corners.values() for v in f})
    source=triangle_source(data,corners,vertices)
    coords,triangles,tree=source.points,source.triangles,source.tree
    size=surface_area(source)
    if size<=0:
        raise CircleRetry('Inset needs source faces with positive area.')
    points=[data.point(v) for v in rim]
    n=len(rim)
    if grid and (n<4 or n%2):
        raise CircleRetry('Inset Grid needs an even border.')
    mirror_axes=[mask.bit_length()-1 for mask in masks if mask in (1,2,4)]
    def project(p: Vector) -> Vector:
        check_deadline(deadline,'placing inset rings on the source')
        sample=p.copy()
        for axis in mirror_axes:
            sample[axis]=abs(p[axis])
        hit=tree.find_nearest(sample)[0]
        if hit is None:
            raise CircleRetry('Inset could not locate a point on the selected faces.')
        for axis in mirror_axes:
            hit[axis]=0. if abs(p[axis])<1e-6 else abs(hit[axis])*(1 if p[axis]>0 else -1)
        return hit
    center=Vector()
    for tri in triangles:
        a,b,c=(Vector(coords[i]) for i in tri)
        center+=(a+b+c)*((b-a).cross(c-a).length/(6*size))
    # The common pole is fixed by every self-reflection. Source triangles may
    # choose different diagonals across the seam, shifting their weighted center.
    fixed_axes=[axis for axis in range(3) if center_pole and any(mask & (1<<axis) for mask in masks)]
    for axis in fixed_axes:
        center[axis]=0.
    pole=project(center)
    for axis in fixed_axes:
        pole[axis]=0.
    spokes: list[tuple[list[Vector],list[float]]]=[]
    if loops!=0:
        for p in mirrored_border(points,mirror_axes):
            path=[p,pole]
            for _ in range(4):
                split: list[Vector]=[]
                for a,b in zip(path,path[1:]):
                    split.extend((a,project(mix(a,b,.5))))
                path=[*split,pole]
            lengths=[0.]
            for a,b in zip(path,path[1:]):
                lengths.append(lengths[-1]+(a-b).length)
            spokes.append((path,lengths))
    minimum_core=n//2-1 if grid else n
    layers=loops
    if loops<0:
        estimate=round(sum(ls[-1] for _,ls in spokes)/max(perimeter(points),1e-30))
        max_layers=max(0,65536-minimum_core)//n
        layers=min(max_layers,estimate//2 if grid else max(0,estimate-1))
    border=points
    def attempt(layers: int) -> Patch:
        points=border.copy()
        if layers*n+minimum_core>65536:
            raise CircleRetry('Requested inset rings exceed the 65536-cell construction budget.')
        outer=list(range(n))
        faces: list[tuple[int,...]]=[]
        for step in range(1,layers+1):
            inner=list(range(len(points),len(points)+n))
            for path,ls in spokes:
                t=ls[-1]*step/(2*layers if grid else layers+1)
                i=max(1,bisect_left(ls,t))
                points.append(project(mix(path[i-1],path[i],(t-ls[i-1])/max(ls[i]-ls[i-1],1e-30))))
            faces.extend((outer[i],outer[(i+1)%n],inner[(i+1)%n],inner[i]) for i in range(n))
            outer=inner
        if grid:
            if faces and not check_cells(np.asarray(points,dtype=np.float32),faces,deadline):
                raise CircleRetry("An inset face folds or collapses between consecutive rings.")
            start=len(points)
            corner,width,bends=grid_corners(points[:n])
            half=n//2
            def complete(c: int,w: int, along_rows: bool | None=None) -> Patch:
                check_deadline(deadline,'fitting grid corners on the source')
                if w*(half-w)+len(faces)>65536:
                    raise CircleRetry('Inset grid exceeds the 65536-cell construction budget.')
                pts,polygons=points.copy(),faces.copy()
                row=outer[c:]+outer[:c]
                # Later core vertices depend only on the rows, so the first
                # failed face can stop construction as well as projection.
                placed: set[int]=set()
                native=using_native()
                def check(cell: tuple[int,...]) -> None:
                    for v in cell:
                        if v>=start and v not in placed:
                            pts[v]=project(pts[v])
                            placed.add(v)
                    if native:
                        valid=cells_sound(pts,[cell],deadline)
                    else:
                        check_deadline(deadline,'checking intrinsic face geometry')
                        polygon=[pts[v] for v in cell]
                        valid=(batch_face_checks.valid_polygon(polygon)
                               or batch_face_checks.valid_polygon(polygon[1:]+polygon[:1]))
                    if not valid:
                        raise CircleRetry('A generated face is concave or has no area on the original surface.')
                _=cap(row,pts,polygons,w,along_rows=along_rows,check=check)
                result=verify(n,pts,polygons,[],masks,axes,relax,[],size,source,deadline,required=True)
                assert result is not None
                return result[0]
            def fit(c: int,w: int,direction: bool | None=None) -> Patch:
                check_deadline(deadline,'fitting grid corners on the source')
                proposal=c,w,direction
                if trials is not None and proposal in trials:
                    note,kinds=trials[proposal]
                    raise CircleRetry(note,reasons=Reason(kinds))
                try:
                    return complete(c,w,direction)
                except CircleRetry as refusal:
                    if trials is not None and len(trials)<16_384:
                        trials[proposal]=str(refusal),refusal.reasons.value
                    raise
            try:
                return fit(corner,width)
            except CircleRetry as refusal:
                for c in seam_corners(points[:n],axes,width):
                    if c!=corner:
                        try:
                            return fit(c,width)
                        except CircleRetry:
                            pass
                if target is None:
                    raise
                reason,wanted=(str(refusal),refusal.reasons.value),target
                widths=(w for w in range(1,half//2+1) if w*(half-w)+len(faces)<=65536)
                for w in sorted(widths,key=lambda w:abs(w*(half-w)+len(faces)-wanted)):
                    for c in sorted(range(half),key=lambda c:-(bends[c]+bends[(c+w)%half])):
                        for direction in (None,True,False):
                            if direction is None and (c,w)==(corner,width):
                                continue
                            try:
                                return fit(c,w,direction)
                            except CircleRetry:
                                continue
                if key is not None:
                    if len(data.inset_refusals)>=64:
                        del data.inset_refusals[next(iter(data.inset_refusals))]
                    data.inset_refusals[key]=reason
                raise
        else:
            end=len(points)
            points.append(pole)
            faces.extend((outer[i],outer[(i+1)%n],end) for i in range(n))
        result=verify(n,points,faces,[],masks,axes,relax,[],size,source,deadline,required=True)
        assert result is not None
        return result[0]
    try:
        return attempt(layers),layers
    except CircleRetry:
        if loops>=0:
            raise
        # The ring count was the planner's own estimate. A refusal of that layout leaves
        # every smaller count open, down to the grid or fan with no rings.
        for fewer in range(layers-1,-1,-1):
            try:
                return attempt(fewer),fewer
            except CircleRetry:
                continue
        raise
