"""One-row material bands sharing a monotone sequence of crossing counts."""
from collections import defaultdict
from collections.abc import Callable
from dataclasses import dataclass
from itertools import pairwise
from math import ceil, dist, log
from time import monotonic
from bisect import bisect_left
from mathutils import Vector
from mathutils.bvhtree import BVHTree
from . import batch_patch, quad_search
from .adaptive_topology import Patch, Point
from .batch_band_layout import sector_template
from .candidate_symmetry import reflection_maps
from .material_crossings import Layout, arcs, fit
from .analysis_engine import current_engine, using_native
from .geometry_core import CalculationLimit, check_deadline, native_call, remaining_seconds
from .patch_intersections import triangles_clear
from .symmetry import MIRROR_DISTANCE

PIECES_PER_COUNT = 3
FINALISTS = 8

type Edge = tuple[int,int]
type Opposites = dict[Edge,list[tuple[Edge,int]]]


def edge(a: int,b: int) -> Edge:
    return min(a,b),max(a,b)


def crossing_rows(source: Layout, masks: tuple[int,...], axes: tuple[int,...], target: float,
                  deadline: float | None) -> tuple[list[Layout],bool]:
    """Split quad rows through material interfaces, sharing each edge sample."""
    points,faces,slots = source
    if target<=len(faces) or any(len(f)!=4 for f in faces):
        return [],False
    links: Opposites = defaultdict(list)
    for f,slot in zip(faces,slots,strict=True):
        check_deadline(deadline,'finding material rows')
        sides = [edge(a,b) for a,b in pairwise(f+f[:1])]
        for i,e in enumerate(sides):
            links[e].append((sides[(i+2)%4],slot))
    seen: set[Edge] = set()
    rows: list[set[Edge]] = []
    for first in sorted(links):
        check_deadline(deadline,'tracing material rows')
        if first in seen:
            continue
        row = {first}
        seen.add(first)
        pending = [first]
        while pending:
            check_deadline(deadline,'tracing material rows')
            for opposite,_ in links[pending.pop()]:
                if opposite not in seen:
                    seen.add(opposite)
                    row.add(opposite)
                    pending.append(opposite)
        if all(len(links[e])==2 for e in row):
            rows.append(row)
    maps = reflection_maps(Patch(0,points,faces),masks,MIRROR_DISTANCE,deadline)
    if maps is None:
        return [],False
    owners = {e:i for i,row in enumerate(rows) for e in row}
    used: set[int] = set()
    groups: list[tuple[float,set[Edge]]] = []
    for i,row in enumerate(rows):
        if i in used or not any(links[e][0][1]!=links[e][1][1] for e in row):
            continue
        images = {owners.get(edge(mapping[a],mapping[b])) for mapping in maps for a,b in row}
        if None in images:
            continue
        group = {i,*(j for j in images if j is not None)}
        cuts = {e for j in group for e in rows[j]}
        used.update(group)
        groups.append((sum(dist(points[a],points[b]) for a,b in sorted(cuts))/len(cuts),cuts))
    result: list[Layout] = []
    combined: set[Edge] = set()
    for _,cuts in sorted(groups,key=lambda group:-group[0])[:FINALISTS]:
        splits = (cuts,combined|cuts) if combined else (cuts,)
        combined.update(cuts)
        for split in splits:
            try:
                layout = split_rows(source,split,axes,target,deadline)
            except CalculationLimit:
                return result,True
            if layout is not None:
                result.append(layout)
    return result,False


def split_rows(source: Layout, split: set[Edge],
               axes: tuple[int,...], target: float, deadline: float | None) -> Layout | None:
    points,faces,slots = source
    if len(faces)+len(split)>65536:
        return None
    coords = list(points)
    mids: dict[Edge,int] = {}
    for a,b in sorted(split):
        mids[a,b] = len(coords)
        coords.append(mix(points[a],points[b],.5))
    polys: list[tuple[int,...]] = []
    labels: list[int] = []
    for f,slot in zip(faces,slots,strict=True):
        check_deadline(deadline,'splitting shared material rows')
        start = len(polys)
        cuts = [(i,mid) for i,(a,b) in enumerate(pairwise(f+f[:1]))
                if (mid:=mids.get(edge(a,b))) is not None]
        if len(cuts)==4:
            indices = [mid for _,mid in cuts]
            center = len(coords)
            coords.append((sum(points[v][0] for v in f)*.25,
                           sum(points[v][1] for v in f)*.25,
                           sum(points[v][2] for v in f)*.25))
            polys.extend((v,indices[i],center,indices[i-1]) for i,v in enumerate(f))
        elif len(cuts)==2 and cuts[1][0]==cuts[0][0]+2:
            (i,a),(j,b) = cuts
            polys.extend(((a,f[i+1],f[j],b),(b,f[(j+1)%4],f[i],a)))
        elif cuts:
            return None
        else:
            polys.append(f)
            labels.append(slot)
            continue
        if any(min(coords[v][axis] for v in poly)<-MIRROR_DISTANCE
               and max(coords[v][axis] for v in poly)>MIRROR_DISTANCE
               for poly in polys[start:] for axis in axes):
            return None
        labels.extend([slot]*(len(polys)-len(labels)))
    if len(polys)>65536 or abs(len(polys)-target)>=target-len(faces):
        return None
    return tuple(coords),tuple(polys),tuple(labels)


def mix(a: Point,b: Point,t: float) -> Point:
    return a[0]+(b[0]-a[0])*t,a[1]+(b[1]-a[1])*t,a[2]+(b[2]-a[2])*t


def uniform(row: list[Point], count: int) -> list[Point]:
    lengths = [0.]
    for a,b in pairwise(row):
        lengths.append(lengths[-1]+dist(a,b))
    result: list[Point] = []
    for i in range(count+1):
        d = lengths[-1]*i/count
        j = max(0,min(len(row)-2,bisect_left(lengths,d)-1))
        result.append(mix(row[j],row[j+1],(d-lengths[j])/max(1e-30,lengths[j+1]-lengths[j])))
    return result


def resample(row: list[Point],count: int,axis: int | None,stop: float | None) -> list[Point] | None:
    if axis is None:
        return fit(row,uniform(row,count),stop)
    centers = [i for i,p in enumerate(row) if abs(p[axis])<=MIRROR_DISTANCE]
    if len(centers)!=1 or centers[0] in (0,len(row)-1) or count%2:
        return None
    left,right = row[:centers[0]+1],row[centers[0]:]
    half = fit(left,uniform(left,count//2),stop)
    if half is None:
        return None
    sign = tuple(-1 if a==axis else 1 for a in range(3))
    targets = [(x*sign[0],y*sign[1],z*sign[2]) for x,y,z in reversed(half)]
    second = fit(right,targets,stop)
    return None if second is None else half+second[1:]


@dataclass
class Piece:
    patch: Patch
    mean: float
    worst: float


def pieces(top: list[Point],bottom: list[Point],mirror: bool,forward: bool,
           tree: BVHTree,stop: float | None) -> list[Piece]:
    halves = 2 if mirror else 1
    a,b = (len(top)-1)//halves,(len(bottom)-1)//halves
    changes = abs(a-b)//2
    if (a-b)%2 or changes>min(a,b):
        return []
    def at(row: list[Point],t: float) -> Point:
        u = t*(len(row)-1)
        i = min(int(u),len(row)-2)
        return mix(row[i],row[i+1],u-i)
    best: dict[int,list[tuple[float,Piece]]] = {}
    seen: set[tuple[tuple[int,...],...]] = set()
    for extra in range(1+min(12,max(0,ceil(max(a,b)/changes)-3)) if changes else 1):
        for phase in range(5 if changes else 1):
            uv,faces,height = sector_template(a,b,1,phase,False,stop,extra)
            key = tuple(faces)
            if height!=1 or key in seen:
                continue
            seen.add(key)
            points = top+bottom
            polys: list[tuple[int,...]] = []
            for side in range(halves):
                ids: list[int] = []
                for lo,hi,v in uv:
                    u,t = (lo/halves,hi/halves) if side==0 else (1.-lo/2,1.-hi/2)
                    if v==0.:
                        idx = round(u*(len(top)-1))
                    elif v==1.:
                        idx = len(top)+round(t*(len(bottom)-1))
                    else:
                        base = mix(at(top,u),at(bottom,t),v)
                        w = (1-v)*u+v*t
                        def coord(i: int) -> float:
                            return base[i]+(round(v)-v)*((1-w)*(bottom[0][i]-top[0][i])+w*(bottom[-1][i]-top[-1][i]))
                        hit = tree.find_nearest(Vector((coord(0),coord(1),coord(2))))[0]
                        if hit is None:
                            return []
                        idx = len(points)
                        points.append((hit.x,hit.y,hit.z))
                    ids.append(idx)
                polys.extend(tuple(ids[i] for i in (f[::-1] if (side==0)==forward else f)) for f in faces)
            checked = batch_patch.checked(Patch(len(top)+len(bottom),tuple(points),tuple(polys)),None,stop)
            if checked is None:
                continue
            shape = quad_search.shape(checked)
            cost = 2*log(shape.mean)+.5*log(shape.worst)
            offers = best.setdefault(len(polys),[])
            if len(offers)==PIECES_PER_COUNT and offers[-1][0]<=cost:
                continue
            if triangles_clear(checked,stop):
                offers.append((cost,Piece(checked,shape.mean,shape.worst)))
                offers.sort(key=lambda item:item[0])
                del offers[PIECES_PER_COUNT:]
    return [piece for count in sorted(best) for _,piece in best[count]]


def candidates(source: Layout,rim: int,masks: tuple[int,...],target: float,
               deadline: float | None, *,
               join_boundary: Callable[[Patch,tuple[int,...],tuple[tuple[int,...],...],float | None],
                                       Patch | None] | None = None
               ) -> tuple[list[Layout],bool]:
    if target>6*rim:
        return [],False
    engine = current_engine() if using_native() else None
    if engine is not None:
        with native_call('planning continuous strips across material boundaries',retry=True):
            layouts,limited = engine.material_strips(rim,source,masks,target,remaining_seconds(deadline))
        offered: list[Layout] = []
        for pts,faces,slots in layouts:
            patch = Patch.from_geometry(rim,pts,faces)
            if join_boundary is not None:
                maps = reflection_maps(patch,masks,MIRROR_DISTANCE,deadline)
                if maps is None:
                    continue
                result = join_boundary(patch,tuple(slots),maps,deadline)
                if result is None:
                    continue
                patch = result
            offered.append((patch.points,patch.faces,tuple(slots)))
        return offered,limited
    if masks and (len(masks)!=1 or masks[0] not in (1,2,4)):
        return [],False
    axis = masks[0].bit_length()-1 if masks else None
    pts,faces,slots = source
    traced = arcs(pts,faces,slots,rim,deadline)
    if traced is None or len(traced[0])!=2:
        return [],False
    paths,labels = traced
    starts = [i for i in range(rim) if labels[i]!=labels[i-1]]
    if len(starts)!=4:
        return [],False
    runs = [(starts[(i+1)%4]-starts[i])%rim for i in range(4)]
    # Rust's max_by_key keeps the last equal-width rim run.
    j = max(range(4),key=lambda i: (runs[i],i))
    if runs[(j+1)%4]!=1 or runs[(j+3)%4]!=1 or min(runs[j],runs[(j+2)%4])<5:
        return [],False
    def run(i: int) -> list[int]:
        return [(starts[i]+n)%rim for n in range(runs[i]+1)]
    top,bottom = run(j)[::-1],run((j+2)%4)
    cap,center,end = labels[starts[j]],labels[starts[(j+1)%4]],labels[starts[(j+2)%4]]
    if center!=labels[starts[(j+3)%4]] or cap==end:
        return [],False
    def curve(slot: int,row: list[int]) -> list[Point]:
        x,y = row[0],row[-1]
        ids = paths.get((min(slot,center),max(slot,center),min(x,y),max(x,y)),[])
        return [pts[i] for i in (ids if x<y else ids[::-1])]
    first,second = curve(cap,top),curve(end,bottom)
    upper,lower = top[1:-1],bottom[1:-1]
    a,b = len(upper)-1,len(lower)-1
    step = 4 if masks else 2
    if not first or not second or (a-b)%step or (masks and a%2) or not 2.5*b<=target<=5*a:
        return [],False
    trees = {s:BVHTree.FromPolygons(pts,[f for f,l in zip(faces,slots,strict=True) if l==s])
             for s in (cap,center,end)}
    forward = any((0,1) in pairwise(f+f[:1]) for f in faces)
    now = monotonic()
    prepare_until = None if deadline is None else now+.8*max(0.,deadline-now)
    def ends(src: list[Point],outer: list[int],s: int) -> dict[int,tuple[list[Point],list[Piece]]]:
        widths = (a-b)//step
        result: dict[int,tuple[list[Point],list[Piece]]] = {}
        border = [pts[i] for i in outer]
        for j in range(min(10,widths)+1):
            n = b+j*widths//max(1,min(10,widths))*step
            row = resample(src,n,axis,prepare_until)
            if row is not None:
                hi,lo = (border,row) if s==cap else (row,border)
                options = pieces(hi,lo,bool(masks),forward,trees[s],prepare_until)
                if options:
                    result[n] = row,options
        return result
    first_rows,second_rows = ends(first,upper,cap),ends(second,lower,end)
    offers: list[tuple[tuple[float,float],int,int,tuple[Piece,Piece,Piece]]] = []
    limited = False
    try:
        for na,(one,uppers) in first_rows.items():
            for nb,(two,lowers) in second_rows.items():
                if nb>na:
                    continue
                middles = pieces(one,two,bool(masks),forward,trees[center],prepare_until)
                for hi in uppers:
                    for mid in middles:
                        for lo in lowers:
                            strips = (hi,mid,lo)
                            n = sum(len(s.patch.faces) for s in strips)
                            mean = sum(s.mean*len(s.patch.faces) for s in strips)/n
                            key = abs(n-target),2*log(mean)+.5*log(max(s.worst for s in strips))
                            offers.append((key,na,nb,strips))
                check_deadline(prepare_until,'fitting coordinated material strips')
    except CalculationLimit:
        limited = True
    offers.sort(key=lambda offer:offer[0])
    best: list[Layout] = []
    try:
        for _,na,nb,strips in offers:
            check_deadline(deadline,'ranking coordinated material strips')
            one,two = first_rows[na][0],second_rows[nb][0]
            r1 = [top[0],*range(rim,rim+na-1),top[-1]]
            r2 = [bottom[0],*range(rim+na-1,rim+na+nb-2),bottom[-1]]
            points = list(pts[:rim])+one[1:-1]+two[1:-1]
            polys: list[tuple[int,...]] = []
            materials: list[int] = []
            for p,ids,slot in zip(strips,(upper+r1,r1+r2,r2+lower),(cap,center,end),strict=True):
                extras = p.patch.points[len(ids):]
                ids.extend(range(len(points),len(points)+len(extras)))
                points.extend(extras)
                polys.extend(tuple(ids[v] for v in f) for f in p.patch.faces)
                materials.extend([slot]*len(p.patch.faces))
            trial = Patch(rim,tuple(points),tuple(polys))
            if not triangles_clear(trial,deadline):
                continue
            maps = reflection_maps(trial,masks,MIRROR_DISTANCE,deadline)
            if maps is None:
                continue
            labels = tuple(materials)
            if join_boundary is not None:
                repaired = join_boundary(trial,labels,maps,deadline)
                if repaired is None:
                    continue
                trial = repaired
            best.append((trial.points,trial.faces,labels))
            if len(best)==FINALISTS:
                break
    except CalculationLimit:
        if not best:
            raise
        limited = True  # The layouts already validated still compete.
    return best,limited
