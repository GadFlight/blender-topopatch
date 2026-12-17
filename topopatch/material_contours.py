# SPDX-License-Identifier: CC0-1.0
"""Density-guided changes to shared closed material contours and their quad rows.

Python Code Only's copy of the Rust helper's `material_contours.rs`. Both must publish the same
layouts: iteration follows the Rust order (BTreeMap/BTreeSet as sorted order), sums are plain
left-to-right sums rather than Python's compensated `sum`, and values the Rust code converts to
f32 are rounded to f32 here.
"""
from bisect import bisect_right
from collections import Counter
from collections.abc import Callable, Iterable, Sequence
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
from .material_crossings import Layout, arcs, d2, dot, fit, mix, sub
from .material_plan import domain_loops
from .material_strips import interface_count as interface_count
from .patch_intersections import triangles_clear
from .symmetry import MIRROR_DISTANCE
from .topopatch_geometry import quadrangulate

type Edge = tuple[int,int]
type Admit = Callable[[Layout,float | None],bool]
type ContourMesh = tuple[list[Point],list[tuple[int,...]]]


def _edge(a: int,b: int) -> Edge:
    return min(a,b),max(a,b)


def _sum(values: Iterable[float]) -> float:
    """Rust's `Iterator::sum` for f64: uncompensated, starting from -0.0."""
    total = -0.
    for value in values:
        total += value
    return total


def _fmax(a: float,b: float) -> float:
    """Rust's f64::max, which ignores a NaN operand."""
    return b if isnan(a) else a if isnan(b) or a>=b else b


def _fmin(a: float,b: float) -> float:
    return b if isnan(a) else a if isnan(b) or a<=b else b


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


def _cross(a: Point,b: Point) -> Point:
    return a[1]*b[2]-a[2]*b[1],a[2]*b[0]-a[0]*b[2],a[0]*b[1]-a[1]*b[0]


def _cross32(a: Point,b: Point) -> Point:
    return (_f32(_f32(a[1]*b[2])-_f32(a[2]*b[1])),_f32(_f32(a[2]*b[0])-_f32(a[0]*b[2])),
            _f32(_f32(a[0]*b[1])-_f32(a[1]*b[0])))


def _distance(a: Point,b: Point) -> float:
    # Not math.dist, whose extra-precision norm can differ from Rust's in the last bit.
    x,y,z = a[0]-b[0],a[1]-b[1],a[2]-b[2]
    return sqrt(x*x+y*y+z*z)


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


def split_crossing_rows(layout: Layout, width: float, deadline: float | None) -> Layout | None:
    """Bisect a closed row in a generated patch when that improves the spacing
    along the material curves it crosses. Open rows would split the exterior rim."""
    points,faces,labels = layout
    if width<=0. or any(len(f)!=4 for f in faces):
        return None
    links: dict[Edge,list[tuple[Edge,int]]] = {}
    for f,label in zip(faces,labels):
        check_deadline(deadline,'finding material rows')
        for i in range(4):
            links.setdefault(_edge(f[i],f[(i+1)%4]),[]).append((_edge(f[(i+2)%4],f[(i+3)%4]),label))
    seen: set[Edge] = set()
    split: set[Edge] = set()
    for seed in sorted(links):
        owners = links[seed]
        if len(owners)!=2 or owners[0][1]==owners[1][1] or seed in seen:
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
            if len(neighbors)==2 and neighbors[0][1]!=neighbors[1][1]:
                d = _distance(points[e[0]],points[e[1]])
                if d>0.:
                    gain += d*(abs(_ln(d/width))-abs(_ln(d/(2.*width))))
            row.append(e)
            pending.extend(other for other,_ in neighbors)
        if closed and gain>0.:
            split.update(row)
    if not split or len(faces)+len(split)>65536:
        return None
    return split_rows(layout,split,deadline)


def material_goals(layout: Layout,wanted: int) -> dict[int,int]:
    areas: dict[int,float]={}
    for cell,slot in zip(layout[1],layout[2],strict=True):
        areas[slot]=areas.get(slot,0.)+face_area(layout[0],cell)
    total=_sum(areas[slot] for slot in sorted(areas))
    return {slot:round(value*wanted/total) for slot,value in areas.items()} if total else {}


def densify_closed_rows(layout: Layout, boundary: int, target: float, masks: tuple[int,...],
                        admit: Admit, deadline: float | None) -> Layout | None:
    """Densify a generated fill by bisecting complete interior quad strips. A
    split preserves the original through paths and introduces no new poles."""
    points,faces,_ = layout
    if target<=len(faces) or any(len(f)!=4 for f in faces):
        return None
    maps = generated_maps(boundary,points,faces,masks,MIRROR_DISTANCE,
                          lambda:check_deadline(deadline,'matching mirrored material rows'))
    if maps is None:
        return None
    links: dict[Edge,list[tuple[Edge,int]]] = {}
    for i,f in enumerate(faces):
        check_deadline(deadline,'finding closed rows')
        for j in range(4):
            links.setdefault(_edge(f[j],f[(j+1)%4]),[]).append((_edge(f[(j+2)%4],f[(j+3)%4]),i))
    seen: set[Edge] = set()
    rows: list[tuple[float,list[Edge]]] = []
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
            pending.extend(v for v,_ in links[e])
            pending.extend(_edge(mapping[e[0]],mapping[e[1]]) for mapping in maps)
        if closed:
            ordered = sorted(row)
            mean = _sum(_distance(points[a],points[b]) for a,b in ordered)/len(ordered)
            rows.append((mean,ordered))
    rows.sort(key=lambda item:-item[0])

    def extra(n: int) -> int:
        return 3 if n==4 else 1 if n==2 else 0

    goals=material_goals(layout,_usize(_round(target)))
    def select(check_each: bool) -> Layout | None:
        counts: dict[int,int]={}
        for slot in layout[2]:
            counts[slot]=counts.get(slot,0)+1
        cuts = [0]*len(faces)
        chosen: set[Edge] = set()
        count = len(faces)
        best: Layout | None = None
        for _,row in rows:
            check_deadline(deadline,'choosing closed rows')
            delta: dict[int,int] = {}
            for e in row:
                for _,i in links[e]:
                    delta[i] = delta.get(i,0)+1
            gain = sum(extra(cuts[i]+n)-extra(cuts[i]) for i,n in sorted(delta.items()))
            if count+gain>65536 or abs(count-target)<=abs((count+gain)-target):
                continue
            added: dict[int,int]={}
            for i,n in delta.items():
                slot=layout[2][i]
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


def densify_quad_pairs(layout: Layout, target: float,
                       conflicts: Callable[[Layout,float | None],set[int]], deadline: float | None) -> Layout:
    """Add one face per nonoverlapping pair of quads. A station on the old
    common edge and three spokes fill the unchanged six-edge outline.
    Coherent row insertion takes precedence over this density adjustment."""
    wanted = _usize(_fmin(_round(target),65536.))

    def normal(p: Point,q: Point,r: Point) -> Point:
        return _cross(sub(q,p),sub(r,p))

    def area(n: Point) -> float:
        return sqrt(dot(n,n))

    goals=material_goals(layout,wanted)
    while len(layout[1])<wanted:
        points,cells,labels = layout
        owners: dict[Edge,tuple[int,int]] = {}
        choices: list[tuple[float,int,int,tuple[int,int,int,int,int,int],int,Point]] = []
        for i,face in enumerate(cells):
            check_deadline(deadline,'pairing quads to densify')
            for k,(a,b) in enumerate(zip(face,(*face[1:],*face[:1]))):
                key = _edge(a,b)
                previous = owners.get(key)
                owners[key] = i,k
                if previous is None:
                    continue
                j,position = previous
                if labels[i]!=labels[j]:
                    continue
                rim = quad_pair_rim(cells[j],face,position)
                if rim is None:
                    continue
                corners = [points[v] for v in rim]
                p,q,_,s,t,_ = corners
                x,y = normal(p,q,s),normal(s,t,p)
                side_a,side_b = area(x),area(y)
                if side_a*side_b<=0. or dot(x,y)<=.95*side_a*side_b:
                    continue
                station = .5*(p[0]+s[0]),.5*(p[1]+s[1]),.5*(p[2]+s[2])
                best: tuple[float,int] | None = None
                for start in range(2):
                    smallest = inf
                    largest = 0.
                    valid = True
                    for turn in (0,2,4):
                        at = [corners[(start+turn+d)%6] for d in range(3)]
                        quad = [Vector(v) for v in (*at,station)]  # Vectors hold the f32 corners.
                        tri = normal(at[0],at[1],station)
                        surface = area(tri)+area(normal(at[1],at[2],station))
                        if surface<=0. or dot(tri,x)<=0. or not valid_polygon(quad):
                            valid = False
                            break
                        smallest = _fmin(smallest,surface)
                        largest = _fmax(largest,surface)
                    if valid:
                        rating = smallest/largest
                        if best is None or rating>best[0]:
                            best = rating,start
                if best is not None:
                    balance,start = best
                    choices.append(((side_a+side_b)*balance,i,j,rim,start,station))
        choices.sort(key=lambda choice:(-choice[0],choice[1],choice[2]))
        # A collision in one neighborhood leaves disjoint pairs eligible.
        respect_area=True
        while choices:
            counts=Counter(labels)
            groups: list[tuple[int,int,int]]=[]
            coords,polys,slots = list(layout[0]),list(layout[1]),list(layout[2])
            used: set[int] = set()
            for _,i,j,rim,start,station in choices:
                check_deadline(deadline,'densifying quad pairs')
                if len(polys)==wanted:
                    break
                if i in used or j in used or polys[i]!=cells[i] or polys[j]!=cells[j]:
                    continue
                if respect_area and counts[labels[i]]>=goals.get(labels[i],wanted):
                    continue
                counts[labels[i]]+=1
                groups.append((i,j,len(polys)))
                used.update((i,j))
                v = len(coords)
                coords.append(station)
                a,b,c = (tuple(rim[(k+start+d)%6] for d in range(3))+(v,) for k in (0,2,4))
                polys[i] = a
                polys[j] = b
                polys.append(c)
                slots.append(labels[i])
            following = tuple(coords),tuple(polys),tuple(slots)
            if not groups:
                if respect_area:
                    respect_area=False
                    continue
                return layout
            blocked=conflicts(following,deadline)
            if not blocked:
                layout=following
                break
            refused={(i,j) for i,j,k in groups if not blocked.isdisjoint((i,j,k))}
            if not refused:
                return layout
            choices=[entry for entry in choices if (entry[1],entry[2]) not in refused]
        if len(layout[1])==len(cells):
            break
    return layout


def split_rows(layout: Layout, split: set[Edge], deadline: float | None) -> Layout | None:
    points,faces,labels = layout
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
        cuts = [(i,v) for i in range(4) if (v:=mids.get(_edge(f[i],f[(i+1)%4]))) is not None]
        if not cuts:
            polys.append(f)
        elif len(cuts)==2 and cuts[1][0]==cuts[0][0]+2:
            (i,a),(j,b) = cuts
            polys.extend(((a,f[i+1],f[j],b),(b,f[(j+1)%4],f[i],a)))
        elif len(cuts)==4:
            c = len(coords)
            coords.append((_sum(points[v][0] for v in f)*.25,_sum(points[v][1] for v in f)*.25,
                           _sum(points[v][2] for v in f)*.25))
            polys.extend((f[i],cuts[i][1],c,cuts[(i+3)%4][1]) for i in range(4))
        else:
            return None
        slots.extend([label]*(len(polys)-len(slots)))
    return (tuple(coords),tuple(polys),tuple(slots)) if len(polys)<=65536 else None


def bridge_contours(a: Sequence[Point], b: Sequence[Point], deadline: float | None
                    ) -> list[tuple[int,...]] | None:
    """Tile between independently sampled contours using just their vertices. The
    shortest path through pairs of contour stations selects which side advances."""
    m,n = len(a),len(b)
    if (m+n)%2 or m*n>65536:
        return None
    pts = [_f32p(p) for p in chain(a,b)]
    vectors = [Vector(p) for p in pts]
    starts = sorted(range(n),key=lambda j:_distance(a[0],b[j]))
    best: list[tuple[int,...]] | None = None
    best_cost = inf
    steps = ((1,1),(2,0),(0,2))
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
                for s,(di,dj) in enumerate(steps):
                    if i+di>m or j+dj>n:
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
                        x = _cross(u,v)
                        penalty = _fmax(penalty,(dot(u,u)+dot(v,v))/_fmax(2.*sqrt(dot(x,x)),1e-20))
                    score = base+log1p(penalty)
                    to = at(i+di,j+dj)
                    if score<cost[to]:
                        cost[to] = score
                        prev[to] = s
        if cost[at(m,n)]>=best_cost:
            continue
        faces: list[tuple[int,...]] = []
        i,j = m,n
        while i+j>0:
            s = prev[at(i,j)]
            i -= steps[s][0]
            j -= steps[s][1]
            faces.append(cell(i,j,s))
        # Across the cyclic cut the same spoke can be visited twice. Only the
        # two prescribed contours may be boundary edges of the stitched band.
        owners: dict[Edge,list[int]] = {}
        for f in faces:
            for x,y in zip(f,(*f[1:],*f[:1])):
                row = owners.setdefault(_edge(x,y),[0,0])
                row[0] += 1
                row[1] += 1 if x<y else -1

        def on_loop(x: int,y: int) -> bool:
            if x<m and y<m:
                return y==x+1 or (x==0 and y==m-1)
            if x>=m and y>=m:
                return y==x+1 or (x==m and y==m+n-1)
            return False

        if (all(row[0]==1 if on_loop(x,y) else row==[2,0] for (x,y),row in owners.items())
                and triangles_clear(Patch(0,tuple(pts),tuple(faces)),deadline)):
            best_cost = cost[at(m,n)]
            best = faces
    return best


def _nearest(surface: BVHTree, point: Point, deadline: float | None) -> Point:
    check_deadline(deadline,'projecting material contour rows')
    hit = nearest_point(surface,Vector(point))[0]  # Vector rounds the query to f32.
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
            gaps = [_distance(a[i],b[(offset+n-i)%n]) for i in range(n)]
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
        return points,faces
    if count==1:
        bridged = bridge_contours(a,b,deadline)
        return None if bridged is None else (points,bridged)

    def lengths(ring: Sequence[Point]) -> list[float]:
        arc = [0.]
        for p,q in zip(ring,(*ring[1:],*ring[:1])):
            arc.append(arc[-1]+_distance(p,q))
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
        gaps = [_distance(sample(a,la,k/32.),sample(b,lb,t-k/32.)) for k in range(32)]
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
    return points,faces


def face_area(points: Sequence[Point], f: tuple[int,...]) -> float:
    total = (0.,0.,0.)
    for u,v in pairwise(f[1:]):
        n = _cross(sub(points[u],points[f[0]]),sub(points[v],points[f[0]]))
        total = total[0]+n[0],total[1]+n[1],total[2]+n[2]
    return sqrt(dot(total,total))*.5


def target_width(source: Layout, target: float) -> float:
    points = source[0]

    area = _sum(face_area(points,f) for f in source[1])
    return _fmax(sqrt(area/_fmax(target,1.)),1e-12)


def coarsen_interfaces(layout: Layout, rim: int, target: float, deadline: float | None) -> Layout | None:
    """Remove redundant samples on a generated seam and repave the incident faces on
    both sides. A chord must satisfy the same curve test as whole-disk transfers."""
    points,faces,labels = layout
    traced = arcs(points,faces,labels,rim,deadline)
    if traced is None:
        return None
    incident: list[list[int]] = [[] for _ in points]
    for i,f in enumerate(faces):
        for v in f:
            incident[v].append(i)
    removed: set[int] = set()
    added: list[tuple[tuple[int,...],int]] = []
    for key in sorted(traced[0]):
        path = list(traced[0][key])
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
                if len(loops)!=1 or len(loops[0][1])!=1:
                    break
                cycle = loops[0][1][0]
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
    return tuple(pts),tuple(polygons),tuple(slots)


def refine_interfaces(layout: Layout, target: float, width: float, deadline: float | None) -> Layout | None:
    """Split a material edge on both sides of an independently generated layout. Each
    adjacent quad transitions from three edge segments back to one at its far edge."""
    wanted = _usize(_round((target-len(layout[1]))/6.))
    if wanted==0:
        return None
    candidates: list[tuple[float,int,int,int,int]] = []
    for (a,b),(i,j) in interface_owners(layout,deadline).items():
        # Only split if the three segments are closer to the requested spacing.
        squared = d2(layout[0][a],layout[0][b])
        if squared>3.*width*width:
            candidates.append((squared,a,b,i,j))
    candidates.sort(key=lambda candidate:(-candidate[0],candidate[1]))
    return subdivide_interfaces(layout,((a,b,i,j) for _,a,b,i,j in candidates),wanted,deadline)


def interface_owners(layout: Layout, deadline: float | None) -> dict[Edge,tuple[int,int]]:
    """Material interface edges between two quads, in edge order."""
    owners: dict[Edge,list[int]] = {}
    for i,face in enumerate(layout[1]):
        check_deadline(deadline,'finding material interfaces')
        for a,b in zip(face,(*face[1:],*face[:1])):
            owners.setdefault(_edge(a,b),[]).append(i)
    return {e:(fs[0],fs[1]) for e,fs in sorted(owners.items()) if len(fs)==2
            and layout[2][fs[0]]!=layout[2][fs[1]] and len(layout[1][fs[0]])==len(layout[1][fs[1]])==4}


def refine_open_interfaces[T](layout: Layout, boundary: int, width: float, masks: tuple[int,...],
                              admit: Callable[[Layout,float | None],T | None], deadline: float | None
                              ) -> T | None:
    """Refine an interface edge when its row cannot reach another part of the
    patch without splitting the exterior rim. Terminate the three new
    segments in the adjacent quads and apply the edit to the full mirror orbit."""
    if width<=0.:
        return None
    owners = interface_owners(layout,deadline)
    points = layout[0]
    maps = generated_maps(boundary,points,layout[1],masks,MIRROR_DISTANCE,
                          lambda:check_deadline(deadline,'matching mirrored material rows'))
    if maps is None:
        return None
    visited: set[Edge] = set()
    candidates: list[tuple[float,list[tuple[int,int,int,int]]]] = []
    for a,b in owners:
        check_deadline(deadline,'ranking open material interfaces')
        if (a,b) in visited:
            continue
        orbit = sorted({(a,b),*(_edge(mapping[a],mapping[b]) for mapping in maps)})
        visited.update(orbit)
        used_faces: set[int] = set()
        pairs: list[tuple[int,int,int,int]] = []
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
            d = _distance(points[x],points[y])
            if d>0.:
                gain += d*(abs(_ln(d/width))-abs(_ln(d/(3.*width))))
            pairs.append((x,y,i,j))
        if len(pairs)==len(orbit) and gain>0. and len(layout[1])+6*len(pairs)<=65536:
            candidates.append((gain,pairs))
    candidates.sort(key=lambda candidate:(-candidate[0],candidate[1]))
    for _,pairs in candidates:
        trial = subdivide_interfaces(layout,pairs,len(pairs),deadline)
        if trial is not None:
            accepted = admit(trial,deadline)
            if accepted is not None:
                return accepted
    return None


def subdivide_interfaces(layout: Layout, candidates: Iterable[tuple[int,int,int,int]], wanted: int,
                         deadline: float | None) -> Layout | None:
    points,faces,labels = list(layout[0]),list(layout[1]),list(layout[2])
    used = [False]*len(faces)
    added = 0
    for a,b,i,j in candidates:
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
    return (tuple(points),tuple(faces),tuple(labels)) if added>0 else None
