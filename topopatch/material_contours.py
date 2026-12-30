# SPDX-License-Identifier: CC0-1.0
"""Density-guided changes to shared closed material contours and their quad rows.

Python Code Only's copy of the Rust helper's `material_contours.rs`. Both must publish the same
layouts: iteration follows the Rust order (BTreeMap/BTreeSet as sorted order), sums are plain
left-to-right sums rather than Python's compensated `sum`, and values the Rust code converts to
f32 are rounded to f32 here.
"""
from bisect import bisect_right
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass
from itertools import chain, pairwise
from math import copysign, inf, isfinite, isinf, isnan, log, log1p, sqrt, trunc
import numpy as np
from mathutils import Vector
from mathutils.bvhtree import BVHTree
from .surface_nearest import nearest_point
from .adaptive_topology import Patch, Point
from .batch_face_checks import valid_polygon
from .disk_partners import generated_maps
from .geometry_core import check_deadline
from .fill_score import cross, dot, sub
from .material_crossings import Layout, arcs, d2, fit, mix
from .material_plan import domain_loops
from .row_mesh import Edge, distance, edge
from .patch_intersections import triangles_clear
from .symmetry import MIRROR_DISTANCE
from .topopatch_geometry import quadrangulate

type Admit = Callable[[Layout,float | None],bool]


@dataclass(frozen=True, slots=True)
class ContourMesh:
    """Rows between two contours: the new positions and the quads indexing them
    (native `ContourMesh`)."""
    points: list[Point]
    quads: list[tuple[int,...]]


# Ordered field by field: open interfaces of equal gain rank by their splits in this order.
@dataclass(frozen=True, order=True, slots=True)
class InterfaceSplit:
    """An interface edge from `a` to `b` and the two quads sharing it, `first` and `second`."""
    a: int
    b: int
    first: int
    second: int


def _sum(values: Iterable[float]) -> float:
    """Rust's `Iterator::sum` for f64: uncompensated, starting from -0.0."""
    total = -0.
    for value in values:
        total += value
    return total


def _fmax(a: float,b: float) -> float:
    """Rust's f64::max, which ignores a NaN operand."""
    return b if isnan(a) else a if isnan(b) or a>=b else b


def _round(x: float) -> float:
    """Rust's f64::round: halves round away from zero (Python's `round` goes to even)."""
    if not isfinite(x):
        return x
    whole = float(trunc(x))
    return whole+copysign(1.,x) if abs(x-whole)>=.5 else whole


def _usize(x: float) -> int:
    """Rust's saturating `as usize` cast."""
    if isnan(x) or x<=0:
        return 0
    return 2**64-1 if isinf(x) else min(int(x),2**64-1)


def _ln(x: float) -> float:
    """Rust's f64::ln, which returns -inf/NaN where math.log raises."""
    return log(x) if x>0 else -inf if x==0 else float('nan')


def _f32(x: float) -> float:
    return float(np.float32(x))


def _f32p(p: Point) -> Point:
    return _f32(p[0]),_f32(p[1]),_f32(p[2])


def _sub32(a: Point,b: Point) -> Point:
    # f32 operands: one f64 operation rounded to f32 is the correctly rounded f32 result.
    return _f32(a[0]-b[0]),_f32(a[1]-b[1]),_f32(a[2]-b[2])


def _cross32(a: Point,b: Point) -> Point:
    return (_f32(_f32(a[1]*b[2])-_f32(a[2]*b[1])),_f32(_f32(a[2]*b[0])-_f32(a[0]*b[2])),
            _f32(_f32(a[0]*b[1])-_f32(a[1]*b[0])))


def _normalized32(a: Point) -> Point:
    """`vector::mathutils_normalized`: sum squares in double, round the length to float, then
    multiply by a float reciprocal (unlike Vector.dot)."""
    squared = _sum(v*v for v in reversed(a))
    inverse = _f32(1./_f32(sqrt(squared))) if squared>1e-35 else 0.
    return _f32(a[0]*inverse),_f32(a[1]*inverse),_f32(a[2]*inverse)


def quad_pair_rim(face: Sequence[int],other: Sequence[int],j: int
                   ) -> tuple[int,int,int,int,int,int] | None:
    """`band_build::quad_pair_rim`: the six-vertex outline of two quads sharing edge `j`."""
    if len(face)!=4 or len(other)!=4:
        return None
    a,b = face[j],face[(j+1)%4]
    h = next((h for h in range(4) if other[h]==b and other[(h+1)%4]==a),None)
    if h is None:
        return None
    ring = b,face[(j+2)%4],face[(j+3)%4],a,other[(h+2)%4],other[(h+3)%4]
    return ring if len(set(ring))==6 else None


@dataclass(frozen=True, slots=True)
class LabelledLink:
    """A quad seen from one of its edges: the edge opposite it and the quad's material slot."""
    opposite: Edge
    label: int


@dataclass(frozen=True, slots=True)
class FaceLink:
    """A quad seen from one of its edges: the edge opposite it and the quad's face index."""
    opposite: Edge
    face: int


@dataclass(frozen=True, slots=True)
class ClosedRow:
    """The edges a closed row of quads crosses, and their mean length."""
    length: float
    edges: list[Edge]


@dataclass(frozen=True, slots=True)
class Advance:
    """How many stations a cell takes along each of two contours."""
    first: int
    second: int


@dataclass(slots=True)
class EdgeUse:
    """How many faces use an edge, and how many more run along it than against it."""
    count: int = 0
    balance: int = 0


@dataclass(frozen=True, slots=True)
class LongInterface:
    """A material edge worth splitting, and its squared length."""
    squared: float
    split: InterfaceSplit


@dataclass(frozen=True, slots=True)
class OpenInterface:
    """A material edge with its mirror images, and what splitting them gains."""
    gain: float
    splits: list[InterfaceSplit]


def split_crossing_rows(layout: Layout, width: float, deadline: float | None) -> Layout | None:
    """Bisect a closed row in a generated patch when that improves the spacing
    along the material curves it crosses. Open rows would split the exterior rim."""
    points,faces,labels = layout.points,layout.faces,layout.labels
    if width<=0. or any(len(f)!=4 for f in faces):
        return None
    links: dict[Edge,list[LabelledLink]] = {}
    for f,label in zip(faces,labels):
        check_deadline(deadline,'finding material rows')
        for i in range(4):
            links.setdefault(edge(f[i],f[(i+1)%4]),[]).append(LabelledLink(edge(f[(i+2)%4],f[(i+3)%4]),label))
    seen: set[Edge] = set()
    split: set[Edge] = set()
    for seed in sorted(links):
        owners = links[seed]
        if len(owners)!=2 or owners[0].label==owners[1].label or seed in seen:
            continue
        pending = [seed]
        row: list[Edge] = []
        closed = True
        gain = 0.
        while pending:
            e = pending.pop()
            check_deadline(deadline,'tracing material rows')
            if e in seen:
                continue
            seen.add(e)
            neighbors = links[e]
            closed &= len(neighbors)==2
            if len(neighbors)==2 and neighbors[0].label!=neighbors[1].label:
                d = distance(points[e[0]],points[e[1]])
                if d>0.:
                    gain += d*(abs(_ln(d/width))-abs(_ln(d/(2.*width))))
            row.append(e)
            pending.extend(link.opposite for link in neighbors)
        if closed and gain>0.:
            split.update(row)
    if not split or len(faces)+len(split)>65536:
        return None
    return split_rows(layout,split,deadline)


def material_goals(layout: Layout,wanted: int) -> dict[int,int]:
    areas: dict[int,float]={}
    for cell,slot in zip(layout.faces,layout.labels,strict=True):
        areas[slot]=areas.get(slot,0.)+face_area(layout.points,cell)
    total=_sum(areas[slot] for slot in sorted(areas))
    return {slot:round(value*wanted/total) for slot,value in areas.items()} if total else {}


def densify_closed_rows(layout: Layout, boundary: int, target: float, masks: tuple[int,...],
                        admit: Admit, deadline: float | None) -> Layout | None:
    """Densify a generated fill by bisecting complete interior quad strips. A
    split preserves the original through paths and introduces no new poles."""
    points,faces = layout.points,layout.faces
    if target<=len(faces) or any(len(f)!=4 for f in faces):
        return None
    maps = generated_maps(boundary,points,faces,masks,MIRROR_DISTANCE,
                          lambda:check_deadline(deadline,'matching mirrored material rows'))
    if maps is None:
        return None
    links: dict[Edge,list[FaceLink]] = {}
    for i,f in enumerate(faces):
        check_deadline(deadline,'finding closed rows')
        for j in range(4):
            links.setdefault(edge(f[j],f[(j+1)%4]),[]).append(FaceLink(edge(f[(j+2)%4],f[(j+3)%4]),i))
    seen: set[Edge] = set()
    rows: list[ClosedRow] = []
    for seed in sorted(links):
        if seed in seen:
            continue
        row: set[Edge] = set()
        pending = [seed]
        closed = True
        while pending:
            e = pending.pop()
            check_deadline(deadline,'tracing closed rows')
            if e in seen:
                continue
            seen.add(e)
            row.add(e)
            closed &= len(links[e])==2
            pending.extend(link.opposite for link in links[e])
            pending.extend(edge(mapping[e[0]],mapping[e[1]]) for mapping in maps)
        if closed:
            ordered = sorted(row)
            mean = _sum(distance(points[a],points[b]) for a,b in ordered)/len(ordered)
            rows.append(ClosedRow(mean,ordered))
    rows.sort(key=lambda row:-row.length)

    def extra(n: int) -> int:
        return 3 if n==4 else 1 if n==2 else 0

    goals=material_goals(layout,_usize(_round(target)))
    def select(check_each: bool) -> Layout | None:
        counts: dict[int,int]={}
        for slot in layout.labels:
            counts[slot]=counts.get(slot,0)+1
        cuts = [0]*len(faces)
        chosen: set[Edge] = set()
        count = len(faces)
        best: Layout | None = None
        for row in (closed.edges for closed in rows):
            check_deadline(deadline,'choosing closed rows')
            delta: dict[int,int] = {}
            for e in row:
                for link in links[e]:
                    delta[link.face] = delta.get(link.face,0)+1
            gain = sum(extra(cuts[i]+n)-extra(cuts[i]) for i,n in sorted(delta.items()))
            if count+gain>65536 or abs(count-target)<=abs((count+gain)-target):
                continue
            added: dict[int,int]={}
            for i,n in delta.items():
                slot=layout.labels[i]
                added[slot]=added.get(slot,0)+extra(cuts[i]+n)-extra(cuts[i])
            before=sum(abs(counts[s]-goals[s]) for s in added)
            after=sum(abs(counts[s]+n-goals[s]) for s,n in added.items())
            if after>=before:
                continue
            chosen.update(row)
            if check_each:
                trial = split_rows(layout,set(chosen),deadline)
                if trial is not None and admit(trial,deadline):
                    best = trial
                else:
                    chosen.difference_update(row)
                    continue
            for slot,n in added.items():
                counts[slot]+=n
            count += gain
            for i,n in delta.items():
                cuts[i] += n
        if check_each or not chosen:
            return best
        trial = split_rows(layout,chosen,deadline)
        return trial if trial is not None and admit(trial,deadline) else None

    candidate = select(False)
    return candidate if candidate is not None else select(True)


def split_rows(layout: Layout, split: set[Edge], deadline: float | None) -> Layout | None:
    points,faces,labels = layout.points,layout.faces,layout.labels
    coords = list(points)
    mids: dict[Edge,int] = {}
    for a,b in sorted(split):
        mids[a,b] = len(coords)
        p,q = points[a],points[b]
        coords.append(((p[0]+q[0])*.5,(p[1]+q[1])*.5,(p[2]+q[2])*.5))
    polys: list[tuple[int,...]] = []
    slots: list[int] = []
    for f,label in zip(faces,labels):
        check_deadline(deadline,'splitting material rows')
        cuts = {i:v for i in range(4) if (v:=mids.get(edge(f[i],f[(i+1)%4]))) is not None}
        if not cuts:
            polys.append(f)
        elif len(cuts)==2 and (i:=min(cuts))+2==(j:=max(cuts)):
            a,b = cuts[i],cuts[j]
            polys.extend(((a,f[i+1],f[j],b),(b,f[(j+1)%4],f[i],a)))
        elif len(cuts)==4:
            c = len(coords)
            coords.append((_sum(points[v][0] for v in f)*.25,_sum(points[v][1] for v in f)*.25,
                           _sum(points[v][2] for v in f)*.25))
            polys.extend((f[i],cuts[i],c,cuts[(i+3)%4]) for i in range(4))
        else:
            return None
        slots.extend([label]*(len(polys)-len(slots)))
    return Layout(tuple(coords),tuple(polys),tuple(slots)) if len(polys)<=65536 else None


def bridge_contours(a: Sequence[Point], b: Sequence[Point], deadline: float | None
                    ) -> list[tuple[int,...]] | None:
    """Tile between independently sampled contours using just their vertices. The
    shortest path through pairs of contour stations selects which side advances."""
    m,n = len(a),len(b)
    if (m+n)%2 or m*n>65536:
        return None
    pts = [_f32p(p) for p in chain(a,b)]
    vectors = [Vector(p) for p in pts]
    starts = sorted(range(n),key=lambda j:distance(a[0],b[j]))
    best: list[tuple[int,...]] | None = None
    best_cost = inf
    steps = Advance(1,1),Advance(2,0),Advance(0,2)
    for offset in starts[:4]:
        def lower(i: int) -> int:
            return i%m

        def upper(j: int) -> int:
            return m+(offset+n-j%n)%n

        def cell(i: int,j: int,s: int) -> tuple[int,int,int,int]:
            if s==0:
                return lower(i),lower(i+1),upper(j+1),upper(j)
            if s==1:
                return lower(i),lower(i+1),lower(i+2),upper(j)
            return lower(i),upper(j+2),upper(j+1),upper(j)

        def at(i: int,j: int) -> int:
            return i*(n+1)+j

        cost = [inf]*((n+1)*(m+1))
        prev = [0]*len(cost)
        cost[0] = 0.
        for i in range(m+1):
            check_deadline(deadline,'bridging contours')
            for j in range(n+1):
                base = cost[at(i,j)]
                if not isfinite(base):
                    continue
                for s,step in enumerate(steps):
                    if i+step.first>m or j+step.second>n:
                        continue
                    q = cell(i,j,s)
                    if not valid_polygon([vectors[k] for k in q]):
                        continue
                    poly = [pts[k] for k in q]
                    penalty = 0.
                    for k in range(4):
                        # Differences of the f32 corners are taken in f32, then measured in f64.
                        u = _sub32(poly[(k+3)%4],poly[k])
                        v = _sub32(poly[(k+1)%4],poly[k])
                        x = cross(u,v)
                        penalty = _fmax(penalty,(dot(u,u)+dot(v,v))/_fmax(2.*sqrt(dot(x,x)),1e-20))
                    score = base+log1p(penalty)
                    to = at(i+step.first,j+step.second)
                    if score<cost[to]:
                        cost[to] = score
                        prev[to] = s
        if cost[at(m,n)]>=best_cost:
            continue
        faces: list[tuple[int,...]] = []
        i,j = m,n
        while i+j>0:
            s = prev[at(i,j)]
            i -= steps[s].first
            j -= steps[s].second
            faces.append(cell(i,j,s))
        # Across the cyclic cut the same spoke can be visited twice. Only the
        # two prescribed contours may be boundary edges of the stitched band.
        uses: dict[Edge,EdgeUse] = {}
        for f in faces:
            for x,y in zip(f,(*f[1:],*f[:1])):
                use = uses.setdefault(edge(x,y),EdgeUse())
                use.count += 1
                use.balance += 1 if x<y else -1

        def on_loop(x: int,y: int) -> bool:
            if x<m and y<m:
                return y==x+1 or (x==0 and y==m-1)
            if x>=m and y>=m:
                return y==x+1 or (x==m and y==m+n-1)
            return False

        if (all(use.count==1 if on_loop(x,y) else use==EdgeUse(2,0) for (x,y),use in uses.items())
                and triangles_clear(Patch(0,tuple(pts),tuple(faces)),deadline)):
            best_cost = cost[at(m,n)]
            best = faces
    return best


def _nearest(surface: BVHTree, point: Point, deadline: float | None) -> Point:
    check_deadline(deadline,'projecting material contour rows')
    hit = nearest_point(surface,Vector(point)).location  # Vector rounds the query to f32.
    if hit is None:
        # The Rust helper cannot build an empty TriangleDistance.
        raise ValueError('Empty nearest surface')
    return hit.x,hit.y,hit.z


def contour_rows(a: Sequence[Point], b: Sequence[Point], count: int, inset: bool, surface: BVHTree,
                 deadline: float | None) -> ContourMesh | None:
    """Interpolate row positions at equal arc-length stations on each contour, then
    project to the band's own surface. Only the attachment rows use mesh indices."""
    if count==0 or count*(len(a)+len(b))>131072:
        return None
    points: list[Point] = [*a,*b]
    if inset and len(a)==len(b):
        # Pick one cyclic correspondence for the entire band. Independent joins
        # between successive rows can change partners and interrupt a spoke.
        n = len(a)
        start = 0
        best = inf
        for offset in range(n):
            check_deadline(deadline,'matching inset contours')
            gaps = [distance(a[i],b[(offset+n-i)%n]) for i in range(n)]
            cost = _sum(g*g for g in gaps)
            if cost<best:
                best,start = cost,offset
        prior = list(range(n))
        faces: list[tuple[int,...]] = []
        for row in range(1,count+1):
            following: list[int] = []
            for i,p in enumerate(a):
                j = (start+n-i)%n
                if row==count:
                    following.append(n+j)
                else:
                    following.append(len(points))
                    points.append(_nearest(surface,mix(p,b[j],row/count),deadline))
            for i in range(n):
                j = (i+1)%n
                faces.append((prior[i],prior[j],following[j],following[i]))
            prior = following
        return ContourMesh(points,faces)
    if count==1:
        bridged = bridge_contours(a,b,deadline)
        return None if bridged is None else ContourMesh(points,bridged)

    def lengths(ring: Sequence[Point]) -> list[float]:
        arc = [0.]
        for p,q in zip(ring,(*ring[1:],*ring[:1])):
            arc.append(arc[-1]+distance(p,q))
        return arc

    def sample(ring: Sequence[Point], arc: list[float], t: float) -> Point:
        # Python's float % matches f64::rem_euclid for a positive divisor (up to the sign of zero).
        d = (t%1.)*arc[len(ring)]
        k = min(max(bisect_right(arc,d)-1,0),len(ring)-1)
        return mix(ring[k],ring[(k+1)%len(ring)],(d-arc[k])/_fmax(arc[k+1]-arc[k],1e-30))

    la,lb = lengths(a),lengths(b)
    phase = 0.
    best = inf
    for offset in lb[:len(b)]:
        check_deadline(deadline,'matching contour phases')
        t = offset/_fmax(lb[len(b)],1e-30)
        gaps = [distance(sample(a,la,k/32.),sample(b,lb,t-k/32.)) for k in range(32)]
        cost = _sum(g*g for g in gaps)
        if cost<best:
            best = cost
            phase = t
    prior = list(range(len(a)))
    faces = []
    for r in range(1,count+1):
        t = r/count
        if r==count:
            following = list(reversed(range(len(a),min(len(points),len(a)+len(b)))))
        else:
            raw = (1.-t)*len(a)+t*len(b)
            parity = len(a)%2
            size = 2*_usize(_round((raw-parity)*.5))+parity
            following = []
            for k in range(size):
                u = k/size
                p,q = sample(a,la,u),sample(b,lb,phase-u)
                following.append(len(points))
                points.append(_nearest(surface,mix(p,q,t),deadline))
        p_points = [points[v] for v in prior]
        following.reverse()
        q_points = [points[v] for v in following]
        bridged = bridge_contours(p_points,q_points,deadline)
        if bridged is None:
            return None
        faces.extend(tuple(prior[v] if v<len(p_points) else following[v-len(p_points)] for v in f)
                     for f in bridged)
        following.reverse()
        prior = following
    return ContourMesh(points,faces)


def face_area(points: Sequence[Point], f: tuple[int,...]) -> float:
    total = (0.,0.,0.)
    for u,v in pairwise(f[1:]):
        n = cross(sub(points[u],points[f[0]]),sub(points[v],points[f[0]]))
        total = total[0]+n[0],total[1]+n[1],total[2]+n[2]
    return sqrt(dot(total,total))*.5


def target_width(source: Layout, target: float) -> float:
    points = source.points

    area = _sum(face_area(points,f) for f in source.faces)
    return _fmax(sqrt(area/_fmax(target,1.)),1e-12)


def coarsen_interfaces(layout: Layout, rim: int, target: float, deadline: float | None) -> Layout | None:
    """Remove redundant samples on a generated seam and repave the incident faces on
    both sides. A chord must satisfy the same curve test as whole-disk transfers."""
    points,faces,labels = layout.points,layout.faces,layout.labels
    traced = arcs(points,faces,labels,rim,deadline)
    if traced is None:
        return None
    incident: list[list[int]] = [[] for _ in points]
    for i,f in enumerate(faces):
        for v in f:
            incident[v].append(i)
    removed: set[int] = set()
    added: list[tuple[tuple[int,...],int]] = []
    for key in sorted(traced.paths):
        path = list(traced.paths[key])
        if len(path)<4:
            continue
        if path[0]==path[-1]:
            if len(path)<6:
                continue
            path.extend(path[1:3])
        for w in (path[s:s+4] for s in range(len(path)-3)):
            check_deadline(deadline,'coarsening material interfaces')
            a,b = w[1],w[2]
            if a<rim or b<rim:
                continue
            local = sorted({*incident[a],*incident[b]})
            if not removed.isdisjoint(local):
                continue
            old = [points[v] for v in w]
            if fit(old,[old[0],old[3]],deadline) is None:
                continue
            sides: dict[int,list[tuple[int,...]]] = {}
            for f in local:
                sides.setdefault(labels[f],[]).append(faces[f])
            if len(sides)!=2:
                continue
            fill: list[tuple[int,list[tuple[int,...]]]] = []
            for slot in sorted(sides):
                rows = sides[slot]
                loops = domain_loops(rows,[slot]*len(rows),deadline)
                if len(loops)!=1 or len(loops[0].loops)!=1:
                    break
                cycle = loops[0].loops[0]
                if a not in cycle or b not in cycle:
                    break
                ring = [v for v in cycle if v!=a and v!=b]
                if len(ring)<4 or len(ring)%2:
                    break
                coords = [_f32p(points[v]) for v in ring]
                origin = coords[0]
                normal = (0.,0.,0.)
                for p,q in pairwise(coords[1:]):
                    n = _cross32(_sub32(p,origin),_sub32(q,origin))
                    normal = _f32(normal[0]+n[0]),_f32(normal[1]+n[1]),_f32(normal[2]+n[2])
                quads = quadrangulate(coords,_normalized32(normal),
                                      lambda stage: check_deadline(deadline,stage))
                if quads is None:
                    break
                fill.append((slot,[tuple(ring[i] for i in q) for q in quads]))
            if len(fill)!=2:
                continue
            count = len(faces)-len(removed)+len(added)
            following = count-len(local)+sum(len(fs) for _,fs in fill)
            if abs(following-target)>=abs(count-target):
                continue
            removed.update(local)
            for slot,fs in fill:
                added.extend((f,slot) for f in fs)
    if not removed:
        return None
    remap = {v:v for v in range(rim)}
    pts = list(points[:rim])
    polygons: list[tuple[int,...]] = []
    slots: list[int] = []
    kept = ((f,labels[i]) for i,f in enumerate(faces) if i not in removed)
    for f,slot in chain(kept,added):
        ids: list[int] = []
        for v in f:
            if v not in remap:
                remap[v] = len(pts)
                pts.append(points[v])
            ids.append(remap[v])
        polygons.append(tuple(ids))
        slots.append(slot)
    return Layout(tuple(pts),tuple(polygons),tuple(slots))


def refine_interfaces(layout: Layout, target: float, width: float, deadline: float | None) -> Layout | None:
    """Split a material edge on both sides of an independently generated layout. Each
    adjacent quad transitions from three edge segments back to one at its far edge."""
    wanted = _usize(_round((target-len(layout.faces))/6.))
    if wanted==0:
        return None
    candidates: list[LongInterface] = []
    for (a,b),(i,j) in interface_owners(layout,deadline).items():
        # Only split if the three segments are closer to the requested spacing.
        squared = d2(layout.points[a],layout.points[b])
        if squared>3.*width*width:
            candidates.append(LongInterface(squared,InterfaceSplit(a,b,i,j)))
    candidates.sort(key=lambda candidate:(-candidate.squared,candidate.split.a))
    return subdivide_interfaces(layout,(candidate.split for candidate in candidates),wanted,deadline)


def interface_owners(layout: Layout, deadline: float | None) -> dict[Edge,tuple[int,int]]:
    """Material interface edges between two quads, in edge order."""
    owners: dict[Edge,list[int]] = {}
    for i,face in enumerate(layout.faces):
        check_deadline(deadline,'finding material interfaces')
        for a,b in zip(face,(*face[1:],*face[:1])):
            owners.setdefault(edge(a,b),[]).append(i)
    return {e:(fs[0],fs[1]) for e,fs in sorted(owners.items()) if len(fs)==2
            and layout.labels[fs[0]]!=layout.labels[fs[1]]
            and len(layout.faces[fs[0]])==len(layout.faces[fs[1]])==4}


def refine_open_interfaces[T](layout: Layout, boundary: int, width: float, masks: tuple[int,...],
                              admit: Callable[[Layout,float | None],T | None], deadline: float | None
                              ) -> T | None:
    """Refine an interface edge when its row cannot reach another part of the
    patch without splitting the exterior rim. Terminate the three new
    segments in the adjacent quads and apply the edit to the full mirror orbit."""
    if width<=0.:
        return None
    owners = interface_owners(layout,deadline)
    points = layout.points
    maps = generated_maps(boundary,points,layout.faces,masks,MIRROR_DISTANCE,
                          lambda:check_deadline(deadline,'matching mirrored material rows'))
    if maps is None:
        return None
    visited: set[Edge] = set()
    candidates: list[OpenInterface] = []
    for a,b in owners:
        check_deadline(deadline,'ranking open material interfaces')
        if (a,b) in visited:
            continue
        orbit = sorted({(a,b),*(edge(mapping[a],mapping[b]) for mapping in maps)})
        visited.update(orbit)
        used_faces: set[int] = set()
        pairs: list[InterfaceSplit] = []
        gain = 0.
        for x,y in orbit:
            owner = owners.get((x,y))
            if owner is None:
                break
            i,j = owner
            if i in used_faces:
                break
            used_faces.add(i)
            if j in used_faces:
                break
            used_faces.add(j)
            d = distance(points[x],points[y])
            if d>0.:
                gain += d*(abs(_ln(d/width))-abs(_ln(d/(3.*width))))
            pairs.append(InterfaceSplit(x,y,i,j))
        if len(pairs)==len(orbit) and gain>0. and len(layout.faces)+6*len(pairs)<=65536:
            candidates.append(OpenInterface(gain,pairs))
    candidates.sort(key=lambda candidate:(-candidate.gain,candidate.splits))
    for pairs in (candidate.splits for candidate in candidates):
        trial = subdivide_interfaces(layout,pairs,len(pairs),deadline)
        if trial is not None:
            accepted = admit(trial,deadline)
            if accepted is not None:
                return accepted
    return None


def subdivide_interfaces(layout: Layout, candidates: Iterable[InterfaceSplit], wanted: int,
                         deadline: float | None) -> Layout | None:
    points,faces,labels = list(layout.points),list(layout.faces),list(layout.labels)
    used = [False]*len(faces)
    added = 0
    for split in candidates:
        a,b,i,j = split.a,split.b,split.first,split.second
        check_deadline(deadline,'subdividing material interfaces')
        if used[i] or used[j]:
            continue
        if len(faces)+6>65536:
            break
        p = len(points)
        points.extend((mix(points[a],points[b],1./3.),mix(points[a],points[b],2./3.)))
        for f in (i,j):
            used[f] = True
            q = faces[f]
            k = next((k for k in range(4) if q[k] in (a,b) and q[(k+1)%4] in (a,b)),None)
            if k is None:
                raise ValueError('A material interface edge is missing from its quad')
            x,y,c,d = q[k],q[(k+1)%4],q[(k+2)%4],q[(k+3)%4]
            left,right = (p,p+1) if x==a else (p+1,p)
            u = len(points)
            points.extend((mix(points[left],mix(points[d],points[c],1./3.),.5),
                           mix(points[right],mix(points[d],points[c],2./3.),.5)))
            faces[f] = (x,left,u,d)
            faces.extend(((left,right,u+1,u),(right,y,c,u+1),(u,u+1,c,d)))
            labels.extend([labels[f]]*3)
        added += 1
        if added==wanted:
            break
    return Layout(tuple(points),tuple(faces),tuple(labels)) if added>0 else None
