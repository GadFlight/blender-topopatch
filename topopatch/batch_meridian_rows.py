# SPDX-License-Identifier: CC0-1.0
"""Connected 3D sections of the measured surface, for Python Code Only.

Mirrors native/crates/rows/src/meridian_rows.rs: `Profile` and `profile` trace one planar section of
the source from a rim point to a pole. The folded Density section fit
(`batch_surface_rows.fit_sections`) samples its rows along them, and `build` places whole
mirrored rings along them on a disk with one or more mirror planes.
"""
from bisect import bisect_left
from collections.abc import Callable
from dataclasses import dataclass
from math import floor, sqrt
import sys
from mathutils import Vector
from .fill_settings import AUTOMATIC, Loops
from .surface_nearest import nearest_point
from .adaptive_topology import Patch, SlottedLayout
from .batch_data import Surface
from .geometry_core import check_deadline
from . import disk_partners

# A section crossing: an edge as its (lower, higher) vertex pair, or (v, v) at a vertex.
type Key = tuple[int,int]


@dataclass(frozen=True,slots=True)
class RowInset:
    """A manual Inset request (native `transverse_rows::RowInset`): a grid cap or a fan to a
    pole, and the ring count, which the rows choose under `AUTOMATIC`."""
    grid: bool
    loops: Loops


@dataclass(frozen=True,slots=True)
class RowFill:
    """A row fill and its number of rows (native `transverse_rows::RowFill`)."""
    fill: Patch
    rows: int


@dataclass(frozen=True,slots=True)
class AxisPartners:
    """Each vertex's mirror partner across one further mirror axis (0, 1 or 2)."""
    axis: int
    partners: tuple[int,...]


@dataclass(frozen=True,slots=True)
class Bend:
    """A sharp turn along a section path: its fraction of the way along, and one minus the
    cosine of the turn."""
    fraction: float
    turn: float


def mix(a: Vector, b: Vector, t: float) -> Vector:
    return Vector((a.x*(1-t)+b.x*t,a.y*(1-t)+b.y*t,a.z*(1-t)+b.z*t))


class Profile:
    """A section path with its cumulative arc length."""
    path: list[Vector]
    arc: list[float]

    def __init__(self, path: list[Vector]) -> None:
        self.path = path
        self.arc = [0.]
        for a,b in zip(path,path[1:]):
            self.arc.append(self.arc[-1]+(b-a).length)

    def at(self, t: float) -> Vector:
        """The point a fraction `t` of the way along the path."""
        distance = t*self.arc[-1]
        i = min(max(bisect_left(self.arc,distance),1),len(self.path)-1)
        span = self.arc[i]-self.arc[i-1]
        return mix(self.path[i-1],self.path[i],(distance-self.arc[i-1])/span if span>0 else 0.)

    def nearest_between(self, neighbor: Vector, lower: float, upper: float) -> Vector:
        """Slide along the physical seam to minimize the bend of the two mirrored edges.
        Adjacent rows own disjoint intervals, even at a tight turn."""
        total = self.arc[-1]
        lo,hi = lower*total,upper*total
        last = len(self.path)-1
        begin = min(max(bisect_left(self.arc,lo),1),last)
        end = min(max(bisect_left(self.arc,hi),begin),last)
        best = float('inf'),self.at(lower)
        for i in range(begin,end+1):
            a = self.path[i-1]
            d = self.path[i]-a
            span = self.arc[i]-self.arc[i-1]
            t = (neighbor-a).dot(d)/(span*span)
            low = min(max((lo-self.arc[i-1])/span,0.),1.)
            high = min(max((hi-self.arc[i-1])/span,0.),1.)
            p = mix(a,self.path[i],min(max(t,low),high))
            distance = (p-neighbor).length
            if distance<best[0]:
                best = distance,p
        return best[1]

    def bends(self) -> list[Bend]:
        """Sharp turns along the path."""
        result: list[Bend] = []
        for i in range(1,len(self.path)-1):
            a = (self.path[i]-self.path[i-1]).normalized()
            b = (self.path[i+1]-self.path[i]).normalized()
            turn = 1.-a.dot(b)
            t = self.arc[i]/self.arc[-1]
            if turn>.08 and .001<t<.999:
                result.append(Bend(t,turn))
        return result


type Cap = Callable[[list[int],list[Vector],list[tuple[int,...]],int],list[int]]
type Verify = Callable[[int,list[Vector],list[tuple[int,...]],list[int],tuple[int,...],tuple[int,...],
                        list[int],float,Surface,float | None],SlottedLayout | None]


def perimeter(points: list[Vector]) -> float:
    return sum((b-a).length for a,b in zip(points,points[1:]+points[:1]))


def rounded(value: float) -> int:
    """Round half away from zero, as Rust's f64::round."""
    return int(floor(abs(value)+.5))*(1 if value>=0 else -1)


def build(source: Surface, rim: list[Vector], partners: tuple[int,...], axis: int,
          additional: list[AxisPartners], normal: Vector, masks: tuple[int,...], axes: tuple[int,...],
          density: bool, target: float, inset: RowInset | None, cap: Cap,
          verify: Verify, clear: Callable[[Patch],bool] | None, deadline: float | None
          ) -> RowFill | None:
    """Whole rings sampled along mirrored meridian sections from the rim to the pole, as
    the engine's meridian_rows::build. `partners[i]` is rim vertex i's mirror image across
    `axis`; `additional` holds the rim pairings of further mirror axes."""
    n = len(rim)
    fixed = [i for i in range(n) if partners[i]==i]
    if len(fixed)!=2:
        return None
    seam,other = fixed
    if n<6 or (seam+n//2)%n!=other:
        return None
    def on_intersection(p: Vector) -> None:
        p[axis] = 0.
        for mirror in additional:
            p[mirror.axis] = 0.
    center = sum(rim,Vector())*(1./n)
    on_intersection(center)
    up = normal.copy()
    on_intersection(up)
    up = up.normalized()
    if up.dot(up)<.5:
        up = sum(((rim[i]-center).cross(rim[(i+1)%n]-center) for i in range(n)),Vector()).normalized()
        on_intersection(up)
        up = up.normalized()
    points = [Vector(p) for p in source.points]
    used = sorted({v for tri in source.triangles for v in tri})
    radius = max(((points[v]-center).length for v in used),default=0.)
    if radius<=0. or up.dot(up)<.5:
        return None
    eps = radius*1e-6
    reach = 2.*radius
    poles: list[Vector] = []
    for sign in (1.,-1.):
        hit = source.tree.ray_cast(center+up*(sign*reach),up*-sign,2.*reach)[0]
        if hit is not None:
            on_intersection(hit)
            poles.append(hit)
    if not poles:
        return None
    # The farther hit; of equal distances the last, as the engine's max_by keeps it.
    pole = poles[0]
    for candidate in poles[1:]:
        if (candidate-center).length>=(pole-center).length:
            pole = candidate
    profiles: list[tuple[int,Profile]] = []
    for i,p in enumerate(rim):
        if partners[i]!=i and p[axis]<0.:
            continue
        if any(mirror.partners[i]!=i and p[mirror.axis]<0. for mirror in additional):
            continue
        direction = (p-pole).cross(up).normalized()
        if partners[i]==i:
            direction = Vector((0.,0.,0.))
            direction[axis] = 1.
        for mirror in additional:
            if mirror.partners[i]==i:
                direction = Vector((0.,0.,0.))
                direction[mirror.axis] = 1.
        path = profile(source,p,pole,direction,eps,deadline)
        if path is None:
            return None
        for mirror in additional:
            k,pairs = mirror.axis,mirror.partners
            if pairs[i]!=i:
                mirrored = [q.copy() for q in path.path]
                for q in mirrored:
                    q[k] = -q[k]
                profiles.append((pairs[i],Profile(mirrored)))
        profiles.append((i,path))
    if len(profiles)!=n//2+1:
        return None
    fan = inset is not None and not inset.grid
    def reflected(v: Vector) -> Vector:
        q = v.copy()
        q[axis] = -q[axis]
        return q
    # Estimate the circumference away from the fixed rim, where expanding profiles may need
    # twice as many stations to keep the cells near square.
    mean_perimeter = 0.
    for t in (.2,.4,.6,.8):
        contour = [Vector() for _ in range(n)]
        for i,path in profiles:
            v = path.at(t)
            contour[i] = v
            contour[partners[i]] = reflected(v)
        mean_perimeter += perimeter(contour)*.25
    area = source.area
    desired = mean_perimeter/sqrt(area/target)
    doubled = n%4==0 and inset is None and desired>1.5*n and target>n*n//4+4*n
    stations = 2*n if doubled else n
    w = max(2*(stations//8),2)
    h = stations//2-w
    core = stations if fan else w*h
    rows = (inset.loops if inset is not None and inset.loops is not AUTOMATIC else
            max(rounded((target-core+(n/2 if doubled else 0.))/stations),1))
    if rows*stations+core>65536:
        return None
    intervals = rows+1 if fan else rows+max(min(w,h)//2,1)
    # Assign a separate row to each shared sharp turn. Two close turns often bound a thin
    # lip and must survive even when the surrounding rows are coarse.
    bends = [path.bends() for _,path in profiles]
    count = min(min((len(turns) for turns in bends),default=0),intervals-1)
    bends = [sorted(sorted(turns,key=lambda bend:-bend.turn)[:count],key=lambda bend:bend.fraction)
             for turns in bends]
    def at_turn(j: int, k: int) -> float:
        return 0. if k==0 else 1. if k>count else bends[j][k-1].fraction
    # Density controls physical cell area. Integrate a narrow strip on each side of each
    # profile, so long and short sides can advance at different speeds between crease rows.
    samples = 16
    cumulative: list[list[list[float]]] = []
    whole_area = [0.]
    def cells(row: float) -> float:
        strip = stations*min(row,rows)
        if row<=rows:
            return strip
        left = (intervals-row)/(intervals-rows)
        return strip+core*(1.-left*left)
    def triangle_area(a: Vector, b: Vector, c: Vector) -> float:
        return .5*(b-a).cross(c-a).length
    if density:
        previous = list(rim)
        for k in range(count+1):
            check_deadline(deadline,'integrating meridian strips')
            areas = [[0.]*(samples+1) for _ in profiles]
            total = 0.
            for step in range(1,samples+1):
                following = [Vector() for _ in range(n)]
                for j,(i,path) in enumerate(profiles):
                    a,b = at_turn(j,k),at_turn(j,k+1)
                    q = path.at(a+(b-a)*step/samples)
                    following[i] = q
                    following[partners[i]] = reflected(q)
                bands = [triangle_area(previous[i],previous[(i+1)%n],following[(i+1)%n])
                         +triangle_area(previous[i],following[(i+1)%n],following[i]) for i in range(n)]
                for j,(i,_) in enumerate(profiles):
                    areas[j][step] = areas[j][step-1]+(bands[i]+bands[(i+n-1)%n])*.5
                total += sum(bands)
                previous = following
            cumulative.append(areas)
            whole_area.append(whole_area[k]+total)
    stops = [0]
    for i in range(count):
        positions = sorted(turns[i].fraction for turns in bends)
        if not cumulative:
            wanted_row = rounded(intervals*positions[len(positions)//2])
        else:
            wanted = cells(float(intervals))*whole_area[i+1]/whole_area[-1]
            wanted_row = min(range(intervals+1),key=lambda a:abs(cells(float(a))-wanted))
        stops.append(min(max(wanted_row,stops[i]+1),intervals-count+i))
    stops.append(intervals)
    def station(row: float, j: int) -> float:
        segment = min(max(bisect_left(stops,row),1),len(stops)-1)
        lo,hi = float(stops[segment-1]),float(stops[segment])
        t = (row-lo)/(hi-lo)
        if cumulative:
            strip = cumulative[segment-1][j]
            share = (cells(row)-cells(lo))/(cells(hi)-cells(lo))*strip[samples]
            i = min(max(bisect_left(strip,share),1),samples)
            t = ((i-1)+min(max((share-strip[i-1])/max(strip[i]-strip[i-1],sys.float_info.min),0.),1.))/samples
        return at_turn(j,segment-1)+(at_turn(j,segment)-at_turn(j,segment-1))*t
    placed = [p.copy() for p in rim]
    faces: list[tuple[int,...]] = []
    last = list(range(n))
    for row in range(1,rows+1):
        check_deadline(deadline,'placing meridian rows')
        start = len(placed)
        placed.extend(Vector() for _ in range(n))
        for j,(i,path) in enumerate(profiles):
            v = path.at(station(float(row),j))
            if partners[i]==i:
                v[axis] = 0.
            placed[start+i] = v
            placed[start+partners[i]] = reflected(v)
        if doubled:
            current = [0]*stations
            for i in range(n):
                current[2*i] = start+i
                k = (i+1)%n
                if rim[i][axis]+rim[k][axis]<0.:
                    continue
                hit = nearest_point(source.tree,mix(placed[start+i],placed[start+k],.5)).location
                if hit is None:
                    return None
                index = len(placed)
                placed.extend((hit.copy(),reflected(hit)))
                current[2*i+1] = index
                current[2*partners[k]+1] = index+1
        else:
            current = list(range(start,start+n))
        if row not in stops:
            for j,(i,path) in enumerate(profiles):
                if partners[i]!=i:
                    continue
                k = i*(stations//n)
                t = station(float(row),j)
                lo = t*.55+station(float(row-1),j)*.45
                hi = t*.55+station(float(row+1),j)*.45
                p = path.nearest_between(placed[current[(k+1)%stations]],lo,hi)
                p[axis] = 0.
                placed[current[k]] = p
        if len(last)==len(current):
            faces.extend((last[j],last[(j+1)%stations],current[(j+1)%stations],current[j])
                         for j in range(stations))
        else:
            # Two outer edges meet four inner edges. Align the even stations with the seam
            # so each transition has a reflected counterpart.
            for j in range(0,n,2):
                s = (seam+j)%n
                t,u = (s+1)%n,(s+2)%n
                inner = [(2*s+k)%stations for k in range(5)]
                faces.append((last[s],last[t],current[inner[1]],current[inner[0]]))
                faces.append((last[t],last[u],current[inner[4]],current[inner[3]]))
                faces.append((last[t],current[inner[3]],current[inner[2]],current[inner[1]]))
        last = current
    if fan:
        end = len(placed)
        placed.append(pole.copy())
        faces.extend((last[j],last[(j+1)%n],end) for j in range(n))
    else:
        start = len(placed)
        corner_index = (seam*(stations//n)+stations-w//2)%stations
        last = last[corner_index:]+last[:corner_index]
        grid = cap(last,placed,faces,w)
        profile_index = [0]*n
        for j,(i,_) in enumerate(profiles):
            profile_index[i] = j
            profile_index[partners[i]] = j
        # The rectangular cap already has its connectivity. Locate its inner rows along the
        # remaining physical profiles, including any lip inside the cap.
        def on_profile(index: int, row: float) -> Vector:
            j = profile_index[index]
            p = profiles[j][1].at(station(row,j))
            return p if profiles[j][0]==index else reflected(p)
        for y in range(1,h):
            for x in range(1,w//2+1):
                i = grid[y*(w+1)+x]
                j = grid[y*(w+1)+w-x]
                if i<start:
                    continue
                u = 2.*x/w-1.
                v = 2.*y/h-1.
                spread = max(abs(u),abs(v))
                if spread<1e-12:
                    q = pole.copy()
                else:
                    bx,by = (1.+u/spread)*w*.5,(1.+v/spread)*h*.5
                    if by<=1e-9:
                        offset = bx
                    elif bx>=w-1e-9:
                        offset = w+by
                    elif by>=h-1e-9:
                        offset = (2*w+h)-bx
                    else:
                        offset = stations-by
                    position = (corner_index+offset)/(stations//n)
                    k = floor(position)%n
                    row = rows+(1.-spread)*(intervals-rows)
                    guess = mix(on_profile(k,row),on_profile((k+1)%n,row),position-floor(position))
                    hit = nearest_point(source.tree,guess).location
                    if hit is None:
                        return None
                    q = hit.copy()
                if i==j:
                    q[axis] = 0.
                placed[i] = q
                placed[j] = reflected(q)
    for mirror in additional:
        k = mirror.axis
        try:
            mapping = disk_partners.extend_map(mirror.partners,len(placed),faces,
                                               lambda:check_deadline(deadline,'pairing meridian rows'))
        except disk_partners.Incompatible:
            return None
        if mapping is None:
            return None
        for i in range(n,len(mapping)):
            j = mapping[i]
            if i==j:
                placed[i][k] = 0.
            elif i<j:
                first,second = (i,j) if placed[i][k]>=placed[j][k] else (j,i)
                q = placed[first].copy()
                q[k] = -q[k]
                placed[second] = q
    checked = verify(n,placed,faces,[],masks,axes,[],area,source,deadline)
    if checked is None or (clear is not None and not clear(checked.layout)):
        return None
    return RowFill(checked.layout,rows)


def profile(source: Surface, start: Vector, pole: Vector, normal: Vector, eps: float,
            deadline: float | None) -> Profile | None:
    """The section of `source` by the plane through `start` with `normal`, from `start` to
    `pole`, or None when the section does not connect them without branching."""
    links: dict[Key,list[Key]] = {}
    coords: dict[Key,Vector] = {}
    points = [Vector(p) for p in source.points]
    for index,(i,j,k) in enumerate(source.triangles):
        if index%256==0:
            check_deadline(deadline,'tracing a surface section')
        ids = (i,j,k)
        tri = (points[i],points[j],points[k])
        h = [(p-start).dot(normal) for p in tri]
        if all(abs(v)<=eps for v in h):
            continue
        ends: list[Key] = []
        for a in range(3):
            b = (a+1)%3
            if abs(h[a])<=eps:
                ends.append((ids[a],ids[a]))
                coords[ends[-1]] = tri[a]
            elif abs(h[b])>eps and (h[a]<0)!=(h[b]<0):
                lo,hi = (a,b) if h[a]<0 else (b,a)
                ends.append((min(ids[a],ids[b]),max(ids[a],ids[b])))
                coords[ends[-1]] = mix(tri[lo],tri[hi],h[lo]/(h[lo]-h[hi]))
        if len(ends)==2 and ends[0]!=ends[1]:
            for u,v in ((ends[0],ends[1]),(ends[1],ends[0])):
                adjacent = links.setdefault(u,[])
                if v not in adjacent:
                    adjacent.append(v)
    path = [start.copy()]
    # Interpolated rim stations can lie inside an edge. Never splice two
    # coincident sections together or choose between indistinguishable starts.
    nearby = sorted((d,key) for key in links if (d:=(coords[key]-start).length)<=8*eps)
    if not nearby or len(nearby)>1 and nearby[0][0]==nearby[1][0]:
        return None
    current = nearby[0][1]
    previous: Key | None = None
    while current in links:
        following = [k for k in links[current] if k!=previous]
        if not following:
            break
        if len(following)>1 or len(path)>len(links):
            break
        a,b = coords[current],coords[following[0]]
        d = b-a
        length = d.dot(d)
        t = min(max((pole-a).dot(d)/length,0.),1.) if length>0 else 0.
        if (mix(a,b,t)-pole).length<=eps*8.:
            if (a-pole).length>eps:
                path.append(pole.copy())
            else:
                path[-1] = pole.copy()
            return Profile(path) if len(path)>1 else None
        path.append(b)
        previous,current = current,following[0]
    return None
