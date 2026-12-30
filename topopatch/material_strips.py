# SPDX-License-Identifier: CC0-1.0
"""One-row material bands sharing a monotone sequence of crossing counts."""
from collections.abc import Callable
from dataclasses import dataclass
from itertools import pairwise
from math import ceil, dist, log
from time import monotonic
from bisect import bisect_left
from mathutils import Vector
from mathutils.bvhtree import BVHTree
from .surface_nearest import nearest_point, polygon_tree
from . import batch_patch, quad_search
from .adaptive_topology import Patch, Point
from .batch_band_layout import sector_template
from .candidate_symmetry import reflection_maps
from .material_crossings import ArcKey, Layout, arcs, fit, mix
from .geometry_core import CalculationLimit, check_deadline
from .patch_intersections import triangles_clear
from .row_mesh import Edge, edge
from .symmetry import MIRROR_DISTANCE

PIECES_PER_COUNT = 3
FINALISTS = 8


def interface_count(layout: Layout, deadline: float | None) -> int:
    owners: dict[Edge,int] = {}
    count = 0
    for face,slot in zip(layout.faces,layout.labels,strict=True):
        check_deadline(deadline,'counting material interface samples')
        for a,b in pairwise(face+face[:1]):
            e = edge(a,b)
            count += owners.get(e,slot)!=slot
            owners[e] = slot
    return count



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
    """One strip's fill and its quad shape measures (native `material_strips::Piece`)."""
    patch: Patch
    mean: float
    worst: float


@dataclass(frozen=True, slots=True)
class SideRow:
    """One resampled side row and the strip pieces that fit against it (native `SideRow`)."""
    row: list[Point]
    pieces: list[Piece]


@dataclass(frozen=True, slots=True)
class StripLayouts:
    """Strip layouts that passed every check, and whether the search ran out of time
    (native `StripLayouts`)."""
    layouts: list[Layout]
    limited: bool


@dataclass(frozen=True, slots=True)
class PricedPiece:
    """A strip piece and the cost of its shape."""
    cost: float
    piece: Piece


@dataclass(frozen=True, slots=True)
class StripOffer:
    """Three strips that join: how far they are from the wanted faces, what their shape costs, the
    segment counts of their two shared rows, and the strips from top to bottom."""
    miss: float
    shape: float
    first: int
    second: int
    strips: tuple[Piece,Piece,Piece]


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
    best: dict[int,list[PricedPiece]] = {}
    seen: set[tuple[tuple[int,...],...]] = set()
    for extra in range(1+min(12,max(0,ceil(max(a,b)/changes)-3)) if changes else 1):
        for phase in range(5 if changes else 1):
            sectors = sector_template(a,b,1,phase,False,stop,extra)
            faces = sectors.faces
            key = tuple(faces)
            if sectors.height!=1 or key in seen:
                continue
            seen.add(key)
            points = top+bottom
            polys: list[tuple[int,...]] = []
            for side in range(halves):
                ids: list[int] = []
                for station in sectors.points:
                    lo,hi,v = station.first,station.second,station.across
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
                        hit = nearest_point(tree,Vector((coord(0),coord(1),coord(2)))).location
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
            if len(offers)==PIECES_PER_COUNT and offers[-1].cost<=cost:
                continue
            if triangles_clear(checked,stop):
                offers.append(PricedPiece(cost,Piece(checked,shape.mean,shape.worst)))
                offers.sort(key=lambda offer:offer.cost)
                del offers[PIECES_PER_COUNT:]
    return [offer.piece for count in sorted(best) for offer in best[count]]


def paired_rows(source: Layout, rim: int, seam: list[int], labels: list[int], axis: int | None,
                deadline: float | None) -> Layout | None:
    """Turn a three-row strip around each end of a shared material curve."""
    pts,faces,slots = source.points,source.faces,source.labels
    width = len(seam)-3
    if width<2 or rim!=2*(width+4) or max(seam[0],seam[-1])>=rim or abs(seam[-1]-seam[0])!=rim//2:
        return None
    if axis is not None and (width%2 or pts[seam[0]][axis]*pts[seam[-1]][axis]>=0):
        return None
    points = list(pts[:rim])+[pts[v] for v in seam[1:-1]]
    path = [seam[0],*range(rim,len(points)),seam[-1]]
    cells: list[tuple[int,...]] = []
    materials: list[int] = []
    for row in (path,path[::-1]):
        outer = [(row[0]+i)%rim for i in range(width+5)]
        slot = labels[row[0]]
        tree = polygon_tree(pts,[f for f,l in zip(faces,slots,strict=True) if l==slot]).tree
        rows = [outer[2:-2]]
        for depth in (1,2):
            rows.append(list(range(len(points),len(points)+width+1)))
            for a,b in zip(rows[0],row[1:-1],strict=True):
                check_deadline(deadline,'fitting paired material rows')
                hit = nearest_point(tree,Vector(mix(points[a],points[b],depth/3))).location
                if hit is None:
                    return None
                points.append((hit.x,hit.y,hit.z))
        rows.append(row[1:-1])
        for a,b in pairwise(rows):
            cells.extend((a[i],a[i+1],b[i+1],b[i]) for i in range(width))
        for end,step in ((0,1),(-1,-1)):
            a,b,c,d = (r[end] for r in rows)
            corner = outer[end+step]
            for face in ((outer[end],corner,c,d),(corner,a,b,c)):
                cells.append(face if step==1 else face[::-1])
        count = 3*width+4
        materials.extend([slot]*count)
        neighbors: dict[int,set[int]] = {v:set() for r in rows[1:3] for v in r}
        for f in cells[-count:]:
            for u,v in pairwise(f+f[:1]):
                if u in neighbors:
                    neighbors[u].add(v)
                if v in neighbors:
                    neighbors[v].add(u)
        for _ in range(4):
            updated = points.copy()
            for v,ns in neighbors.items():
                check_deadline(deadline,'smoothing paired material rows')
                p = sum((Vector(points[u]) for u in sorted(ns)),Vector())/len(ns)
                hit = nearest_point(tree,p).location
                if hit is None:
                    return None
                updated[v] = hit.x,hit.y,hit.z
            points = updated
        if axis is not None:
            for r in rows[1:3]:
                for i in range(width//2+1):
                    p = list(points[r[i]])
                    p[axis] = -p[axis] if i<width//2 else 0.
                    points[r[width-i]] = p[0],p[1],p[2]
    if not any((0,1) in pairwise(f+f[:1]) for f in faces):
        cells = [f[::-1] for f in cells]
    return Layout(tuple(points),tuple(cells),tuple(materials))


def candidates(source: Layout,rim: int,masks: tuple[int,...],target: float,
               deadline: float | None, *,
               join_boundary: Callable[[Patch,tuple[int,...],tuple[tuple[int,...],...],float | None],
                                       Patch | None] | None = None
               ) -> StripLayouts:
    none = StripLayouts([],False)
    if target>6*rim:
        return none
    if masks and (len(masks)!=1 or masks[0] not in (1,2,4)):
        return none
    axis = masks[0].bit_length()-1 if masks else None
    pts,faces,slots = source.points,source.faces,source.labels
    traced = arcs(pts,faces,slots,rim,deadline)
    if traced is not None and len(traced.paths)==1:
        layout = paired_rows(source,rim,next(iter(traced.paths.values())),traced.rim_slots,axis,deadline)
        return StripLayouts([] if layout is None else [layout],False)
    if traced is None or len(traced.paths)!=2:
        return none
    paths,labels = traced.paths,traced.rim_slots
    starts = [i for i in range(rim) if labels[i]!=labels[i-1]]
    if len(starts)!=4:
        return none
    runs = [(starts[(i+1)%4]-starts[i])%rim for i in range(4)]
    # Rust's max_by_key keeps the last equal-width rim run.
    j = max(range(4),key=lambda i: (runs[i],i))
    if runs[(j+1)%4]!=1 or runs[(j+3)%4]!=1 or min(runs[j],runs[(j+2)%4])<5:
        return none
    def run(i: int) -> list[int]:
        return [(starts[i]+n)%rim for n in range(runs[i]+1)]
    top,bottom = run(j)[::-1],run((j+2)%4)
    cap,center,end = labels[starts[j]],labels[starts[(j+1)%4]],labels[starts[(j+2)%4]]
    if center!=labels[starts[(j+3)%4]] or cap==end:
        return none
    def curve(slot: int,row: list[int]) -> list[Point]:
        x,y = row[0],row[-1]
        ids = paths.get(ArcKey(min(slot,center),max(slot,center),min(x,y),max(x,y),0),[])
        return [pts[i] for i in (ids if x<y else ids[::-1])]
    first,second = curve(cap,top),curve(end,bottom)
    upper,lower = top[1:-1],bottom[1:-1]
    a,b = len(upper)-1,len(lower)-1
    step = 4 if masks else 2
    if not first or not second or (a-b)%step or (masks and a%2) or not 2.5*b<=target<=5*a:
        return none
    trees = {s:polygon_tree(pts,[f for f,l in zip(faces,slots,strict=True) if l==s]).tree
             for s in (cap,center,end)}
    forward = any((0,1) in pairwise(f+f[:1]) for f in faces)
    now = monotonic()
    prepare_until = None if deadline is None else now+.8*max(0.,deadline-now)
    def ends(src: list[Point],outer: list[int],s: int) -> dict[int,SideRow]:
        widths = (a-b)//step
        result: dict[int,SideRow] = {}
        border = [pts[i] for i in outer]
        for j in range(min(10,widths)+1):
            n = b+j*widths//max(1,min(10,widths))*step
            row = resample(src,n,axis,prepare_until)
            if row is not None:
                hi,lo = (border,row) if s==cap else (row,border)
                options = pieces(hi,lo,bool(masks),forward,trees[s],prepare_until)
                if options:
                    result[n] = SideRow(row,options)
        return result
    first_rows,second_rows = ends(first,upper,cap),ends(second,lower,end)
    offers: list[StripOffer] = []
    limited = False
    try:
        for na,one in first_rows.items():
            for nb,two in second_rows.items():
                if nb>na:
                    continue
                middles = pieces(one.row,two.row,bool(masks),forward,trees[center],prepare_until)
                for hi in one.pieces:
                    for mid in middles:
                        for lo in two.pieces:
                            strips = (hi,mid,lo)
                            n = sum(len(s.patch.faces) for s in strips)
                            mean = sum(s.mean*len(s.patch.faces) for s in strips)/n
                            shape = 2*log(mean)+.5*log(max(s.worst for s in strips))
                            offers.append(StripOffer(abs(n-target),shape,na,nb,strips))
                check_deadline(prepare_until,'fitting coordinated material strips')
    except CalculationLimit:
        limited = True
    offers.sort(key=lambda offer:(offer.miss,offer.shape))
    best: list[Layout] = []
    try:
        for offer in offers:
            na,nb,strips = offer.first,offer.second,offer.strips
            check_deadline(deadline,'ranking coordinated material strips')
            one,two = first_rows[na].row,second_rows[nb].row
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
            best.append(Layout(trial.points,trial.faces,tuple(materials)))
            if len(best)==FINALISTS:
                break
    except CalculationLimit:
        if not best:
            raise
        limited = True  # The layouts already validated still compete.
    return StripLayouts(best,limited)
