# SPDX-License-Identifier: CC0-1.0
"""Surface-coordinate rings for the standalone Python fallback, as native transverse_rows."""
from collections.abc import Callable
from contextvars import ContextVar
from dataclasses import dataclass
from math import ceil, floor, pow, sqrt
from time import monotonic
import sys
import numpy as np
from mathutils import Vector
from mathutils.bvhtree import BVHTree
from .fill_settings import AUTOMATIC
from .surface_nearest import nearest_point, nearest_tied
from .adaptive_topology import Patch, Point, reflection_maps, SlottedLayout
from .batch_data import Surface
from . import batch_meridian_rows, disk_partners, row_mesh
from .batch_meridian_rows import RowFill as RowFill, RowInset as RowInset
from .batch_face_checks import failures, valid_polygon
from .geometry_core import CalculationLimit, SolveFailure, check_deadline, triangle_indices
from .material_contours import bridge_contours
from .patch_intersections import triangles_clear
from .surface import covers, project_rows, surface_gap, surface_tolerance
from .symmetry import MIRROR_DISTANCE

type Floats = np.ndarray[tuple[int,...],np.dtype[np.float64]]
type Indices = np.ndarray[tuple[int,...],np.dtype[np.intp]]
type Cap = Callable[[list[int],list[Vector],list[tuple[int,...]],int],list[int]]
type Verify = Callable[[int,list[Vector],list[tuple[int,...]],list[int],tuple[int,...],tuple[int,...],
                        list[int],float,Surface,float | None],SlottedLayout | None]


@dataclass(frozen=True,slots=True)
class ReflectedSurface:
    """A source half reflected onto the other side, and its symmetric rim points."""
    surface: Surface
    border: list[Vector]


@dataclass(frozen=True,slots=True)
class PlacedRows:
    """Generated row points, the rim first, and the faces joining them."""
    points: list[Vector]
    faces: list[tuple[int,...]]


@dataclass(frozen=True,slots=True)
class RowCounts:
    """The ring count of a station count, with the faces its cap and rim collar use."""
    rows: int
    core: int
    collar: int


@dataclass(frozen=True,slots=True)
class RowChoice:
    """One retried row layout: its station count, ring count and rim phase."""
    width: int
    rows: int
    phase: int

# A Surface Fit Target search asks each candidate to cover the surface (native
# Budget.prefer_closer_rows). Transverse validation clears it and refuses afterwards.
prefer_closer_rows=ContextVar('prefer_closer_rows',default=False)


@dataclass(frozen=True, slots=True)
class TurnedRow:
    """A row turned onto a contour, and its squared distance from the row it follows."""
    cost: float
    points: Floats


@dataclass(frozen=True, slots=True)
class Clipped:
    """A corner of a clipped source triangle: its place, and its vertex or the number of its cut."""
    point: Vector
    vertex: int


def rounded(value: float) -> int:
    """Round half away from zero, as Rust's f64::round."""
    return int(floor(abs(value)+.5))*(1 if value>=0 else -1)


def position_keys(coords: Floats) -> list[tuple[int,int,int]]:
    """Order contour starts consistently without merging coincident vertices."""
    bits=np.ascontiguousarray(coords,dtype=np.float32).view(np.uint32).reshape(-1,3)
    return [(row[0],row[1],row[2]) for row in bits.tolist()]


def f32_mix(a: Floats, b: Floats, t: float) -> Floats:
    """The engine's mix: interpolate in f64, store f32."""
    return np.asarray((a*(1.-t)+b*t).astype(np.float32),dtype=np.float64)


def values(a: Floats) -> list[float]:
    result: list[float]=a.ravel().tolist()
    return result


def vectors(a: Floats) -> list[Vector]:
    rows=a.reshape((-1,3)).tolist()
    return [Vector(p) for p in rows]


def ids(a: Indices) -> list[list[int]]:
    return [[a.item(row,col) for col in range(a.shape[1])] for row in range(a.shape[0])]


def lengths(a: Floats) -> Floats:
    return np.sqrt(np.asarray(np.sum(a*a,axis=1),dtype=np.float64))


def stations(path: Floats, samples: Floats, guide: Floats, axes: tuple[int,...],
             deadline: float | None, mirror: bool=False) -> Floats | None:
    """Stations on a closed contour nearest the previous row. On a mirrored disk (`mirror`)
    only the seam-anchored placement is acceptable."""
    closed=np.vstack((path,path[:1]))
    arc: Floats=np.concatenate(([0.],np.cumsum(lengths(np.diff(closed,axis=0)))))
    if arc.item(-1)<=0.:
        return None
    arc/=arc.item(-1)
    def at(t: Floats) -> Floats:
        return np.stack([np.interp(t%1.,arc,closed[:,axis]) for axis in range(3)],axis=-1)
    if len(axes)==1:
        # With one mirror axis, the two seam stations of the previous row land on the
        # contour's two plane crossings, and the stations between them keep their spacing.
        axis=axes[0]
        seam=[i for i in range(len(guide)) if abs(guide.item(i,axis))<=MIRROR_DISTANCE]
        side=path[:,axis]
        after=np.roll(side,-1)
        crossings=[(arc.item(i)+(arc.item(i+1)-arc.item(i))*side.item(i)/(side.item(i)-after.item(i)))
                   for i in range(len(path)) if (side.item(i)<0.)!=(after.item(i)<0.)]
        if len(seam)==2 and len(crossings)==2:
            first,second=seam
            split=samples.item(second)-samples.item(first)
            options: list[TurnedRow]=[]
            for start,end in ((crossings[0],crossings[1]),(crossings[1],crossings[0])):
                for sign in (1.,-1.):
                    first_arc=((end-start)*sign)%1.
                    t=(samples-samples.item(first))%1.
                    offset=np.where(t<=split,t/split*first_arc,
                                    first_arc+(t-split)/(1.-split)*(1.-first_arc))
                    row=at(start+sign*offset).astype(np.float32).astype(np.float64)
                    row[first,axis]=row[second,axis]=0.
                    cost=float(np.sum((row-guide.astype(np.float32))**2))
                    options.append(TurnedRow(cost,row))
            # The first of equal costs, as the engine's strict comparison keeps it.
            return min(options,key=lambda option:option.cost).points
    if mirror:
        return None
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
        errors=np.asarray(np.sum((proposals-guide)**2,axis=(1,2)),dtype=np.float64)
        local=int(np.argmin(errors))
        if errors.item(local)<least:
            best,least=start+local,errors.item(local)
    offset,sign=offsets.item(best),signs.item(best)
    for j in range(8):
        step=0.5/n/(1<<j)
        nearby=np.array([offset-step,offset,offset+step],dtype=np.float64)
        trial=at(nearby[:,None]+sign*samples)
        offset=nearby.item(int(np.argmin(np.asarray(np.sum((trial-guide)**2,axis=(1,2)),dtype=np.float64))))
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
    return not failures(np.asarray(points,dtype=np.float32)[indices],offsets,deadline)


def fit_coverage(points: list[Vector],faces: list[tuple[int,...]],boundary: int,
                 guide: Surface,deadline: float | None,*,preserve_cells: bool=False) -> bool:
    limit=surface_tolerance.get()*sqrt(guide.area/len(faces))
    neighbors=adjacent_vertices(len(points),faces)
    incident: list[list[tuple[int,...]]]=[[] for _ in points]
    if preserve_cells:
        for face in faces:
            for v in face:
                incident[v].append(face)
    best_gap=float('inf')
    best: list[Vector] | None=None
    for iteration in range(40):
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
            found=nearest_tied(tree,sample)
            hit,f,distance=found.nearest.location,found.nearest.index,found.nearest.distance
            if hit is None or f is None or distance is None:
                return False
            # A sample nearest an edge or corner shared by several triangles corrects the one
            # whose corners sum largest in x, then y, then z, so no spatial tree's tie order
            # picks it.
            chosen=max((t.index for t in found.tied),key=lambda t:tuple(
                sum(float(points[v][k]) for v in triangles[t]) for k in range(3)))
            support=triangles[chosen]
            if distance>limit*.96:
                # A hit on a shared edge must not drag an arbitrary opposite corner.
                arms=[points[v]-hit for v in support]
                weights=[arms[i-2].cross(arms[i-1]).length_squared for i in range(3)]
                threshold=max(weights)*1e-8
                support=tuple(v for v,w in zip(support,weights,strict=True) if w>threshold)
            correct(support,hit,sample,distance)
        for k,ids in enumerate([*((i,) for i in range(len(points))),*triangles]):
            if k%128==0:
                check_deadline(deadline,'measuring folded surface coverage')
            p=sum((points[i] for i in ids),Vector())/len(ids)
            nearest=nearest_point(guide.tree,p)
            hit,distance=nearest.location,nearest.distance
            if hit is None or distance is None:
                return False
            correct(ids,p,hit,distance)
        if worst<=limit:
            return True
        if worst<best_gap:
            best_gap=worst
            if iteration:
                best=[p.copy() for p in points]
        if not moves:
            break
        shifts={i:sum(row,Vector())/len(row) for i,row in moves.items()}
        for _ in range(3):
            near={j for i in shifts for j in neighbors[i] if j>=boundary and j not in shifts}
            shifts.update({j:sum((shifts[i] for i in neighbors[j] if i in shifts),Vector())
                           *(.7/len(neighbors[j].intersection(shifts))) for j in near})
        for i in sorted(shifts):
            delta=shifts[i]
            p=points[i]
            points[i]=p+delta*.2
            if preserve_cells:
                for step in (.1,.05,0.):
                    if all(valid_polygon([points[v] for v in f]) for f in incident[i]):
                        break
                    points[i]=p+delta*step
    if best is not None:
        points[:]=best
        return True
    return False


def normalized32(vectors: np.ndarray[tuple[int,int],np.dtype[np.float32]]
                 ) -> np.ndarray[tuple[int,int],np.dtype[np.float32]]:
    """mathutils normalize: double squared length, float reciprocal of its root."""
    wide=vectors.astype(np.float64)
    squared=(wide[:,2]**2+wide[:,1]**2)+wide[:,0]**2
    lengths=np.sqrt(squared).astype(np.float32)
    inverse=np.zeros_like(lengths)
    _=np.divide(np.float32(1.),lengths,out=inverse,where=squared>1e-35)
    return (vectors*inverse.astype(np.float32)[:,None]).astype(np.float32)


@dataclass(frozen=True,slots=True)
class RimGrids:
    """The rectangular grids an even rim can carry, by corner station and width. On a mirrored
    rim a grid must be its own mirror image, with the mirror plane through the middle of two
    opposite sides: any other puts the plane across faces. So the mirror leaves one width to
    each corner station."""
    half: int
    mirror: int | None
    """The sum of two mirrored stations, modulo half the rim."""

    def widths(self,corner: int) -> range:
        """The widths a grid cornered at `corner` can have."""
        if self.mirror is None:
            return range(1,self.half)
        width=(self.mirror-2*corner)%self.half
        return range(max(width,1),width+1)


@dataclass(frozen=True,slots=True)
class RimCorners:
    """Grid corners for an even rim: the first corner, the stations from one corner to the
    next, each half-rim position's summed turn with its opposite vertex, and the grids the
    rim can carry."""
    start: int
    width: int
    bends: list[float]
    grids: RimGrids


@dataclass(frozen=True,slots=True,order=True)
class Alternative:
    """A retried row layout ranked by face-count error, as transverse_rows' Alternative.

    Ordering compares the fields in declaration order.
    """
    count_error: float
    width_change: int
    phase: int
    width: int
    rows: int


@dataclass(frozen=True)
class Correspondence:
    rim: tuple[int,...]
    partners: tuple[int,...]


@dataclass(frozen=True,slots=True)
class AxisCorrespondence:
    """The source disk's exact reflection across one mirror axis (0, 1 or 2)."""
    axis: int
    pairs: Correspondence


def correspondence(source: Surface, boundary: int, polygons: list[tuple[int,...]], mask: int,
                   deadline: float | None) -> Correspondence | None:
    """The source disk's exact reflection under `mask`, when the rim maps to itself with
    exactly two opposite stations on the plane."""
    patch=Patch(boundary,tuple(source.points),tuple(polygons))
    maps=reflection_maps(patch,(mask,),MIRROR_DISTANCE,
                         lambda:check_deadline(deadline,'matching the source reflection'))
    if maps is None:
        return None
    mapping,=maps
    if any(mapping[i]>=boundary for i in range(boundary)):
        return None
    rim=tuple(mapping[:boundary])
    on_plane=[i for i in range(boundary) if rim[i]==i]
    if len(on_plane)!=2 or (on_plane[0]+boundary//2)%boundary!=on_plane[1]:
        return None
    return Correspondence(rim,tuple(mapping))


@dataclass(frozen=True,slots=True)
class ImageOf:
    """The reflection of a source vertex that has no captured partner."""
    vertex: int


def symmetric_surface(source: Surface, rim: list[Vector], pairs: Correspondence, axis: int,
                      deadline: float | None) -> ReflectedSurface | None:
    """The positive half of the source reflected onto the negative side, so both sides of
    the contour solve share identical triangles. Only the true rim bounds the field; the
    returned surface lists the symmetric rim first."""
    def snap(v: int) -> Vector:
        q=Vector(source.points[v])
        if v<len(pairs.partners) and pairs.partners[v]==v:
            q[axis]=0.
        return q
    def mirror(p: Vector) -> Vector:
        q=p.copy()
        if q[axis]!=0.:
            q[axis]=-q[axis]
        return q
    border=[snap(i) for i in range(len(rim))]
    for v,q in enumerate(border):
        if q[axis]>=0.:
            border[pairs.rim[v]]=mirror(q)
    points=list(source.points)
    points[:len(border)]=[(p.x,p.y,p.z) for p in border]
    ids: dict[int | ImageOf,int]={i:i for i in range(len(points))}
    faces: list[tuple[int,int,int]]=[]
    cuts: dict[tuple[int,int],int]={}
    def index(corner: Clipped,reflect: bool) -> int:
        p,v=corner.point,corner.vertex
        key: int | ImageOf = v
        if reflect and p[axis]!=0.:
            p=mirror(p)
            key=pairs.partners[v] if v<len(pairs.partners) else ImageOf(v)
        if key not in ids:
            ids[key]=len(points)
            points.append((p.x,p.y,p.z))
        elif ids[key]>=len(rim):
            points[ids[key]]=(p.x,p.y,p.z)
        return ids[key]
    for count,(i,j,k) in enumerate(source.triangles):
        if count%256==0:
            check_deadline(deadline,'reflecting the source surface')
        vertices=(i,j,k)
        tri=[snap(v) for v in vertices]
        if not any(p[axis]>0. for p in tri):
            continue
        clipped: list[Clipped]=[]
        for m in range(3):
            a,b=tri[m],tri[(m+1)%3]
            if a[axis]>=0.:
                clipped.append(Clipped(a,vertices[m]))
            if (a[axis]<0.<b[axis]) or (a[axis]>0.>b[axis]):
                lo,hi=(a,b) if a[axis]<0. else (b,a)
                t=-lo[axis]/(hi[axis]-lo[axis])
                p=Vector((lo.x*(1-t)+hi.x*t,lo.y*(1-t)+hi.y*t,lo.z*(1-t)+hi.z*t))
                p[axis]=0.
                u,v=vertices[m],vertices[(m+1)%3]
                cut=cuts.setdefault((min(u,v),max(u,v)),max(len(source.points),len(pairs.partners))+len(cuts))
                clipped.append(Clipped(p,cut))
        for m in range(1,len(clipped)-1):
            a,b,c=clipped[0],clipped[m],clipped[m+1]
            faces.extend(((index(a,False),index(b,False),index(c,False)),
                          (index(a,True),index(c,True),index(b,True))))
    if not faces or not any(p[axis]==0. for p in border):
        return None
    return ReflectedSurface(Surface(tuple(points),tuple(faces),
                                    BVHTree.FromPolygons(points,faces,all_triangles=True)),border)


def face_normal(points: list[Vector], face: tuple[int,...]) -> Vector:
    """The engine's physical_relax::normal, in double precision, then normalized as f32."""
    origin=np.asarray(points[face[0]],dtype=np.float64)
    corners=[np.asarray(points[v],dtype=np.float64)-origin for v in face]
    total=np.zeros(3,dtype=np.float64)
    for a,b in zip(corners,corners[1:]+corners[:1]):
        total+=np.asarray(np.cross(a,b),dtype=np.float64)
    return Vector(values(normalized32(np.asarray([total],dtype=np.float32)).astype(np.float64)))


@dataclass(frozen=True, slots=True)
class Separation:
    """Rows with fewer contacts: what the move cost, the moved points and the pairs still touching."""
    cost: float
    points: list[Vector]
    touching: set[tuple[int,int]]


def separate_rows(points: list[Vector], faces: list[tuple[int,...]], boundary: int, width: float,
                  deadline: float | None) -> list[Vector] | None:
    """Separate isolated contacts by moving only nearby generated vertices. Choose the
    smallest valid displacement and keep the selected rim pinned."""
    def contacts(coords: list[Vector]) -> set[tuple[int,int]]:
        pairs: set[tuple[int,int]]=set()
        def record(a: int, b: int) -> None:
            pairs.add((min(a,b),max(a,b)))
        _ = triangles_clear(Patch(boundary,tuple((p.x,p.y,p.z) for p in coords),tuple(faces)),
                            deadline,record)
        return pairs
    coords=[p.copy() for p in points]
    pairs=contacts(coords)
    if not pairs or len(pairs)>8:
        return None
    while pairs:
        a,b=min(pairs)
        best: Separation | None=None
        for moving,fixed in ((a,b),(b,a)):
            wall=faces[fixed]
            origin=sum((coords[v] for v in wall),Vector())/len(wall)
            normal=face_normal(coords,wall)
            for direction in (-1.,1.):
                support=max(direction*(coords[v]-origin).dot(normal) for v in wall)
                trial=[p.copy() for p in coords]
                cost=0.
                possible=True
                for v in faces[moving]:
                    step=max(support+width*.005-direction*(coords[v]-origin).dot(normal),0.)
                    if step==0.:
                        continue
                    if v<boundary or step>width*.35:
                        possible=False
                        break
                    trial[v]=trial[v]+normal*(direction*step)
                    cost+=step*step
                if (not possible or cost==0. or (best is not None and cost>=best.cost)
                        or not all(valid_polygon([trial[v] for v in f]) for f in faces)):
                    continue
                remaining=contacts(trial)
                if len(remaining)<len(pairs):
                    best=Separation(cost,trial,remaining)
        if best is None:
            return None
        coords,pairs=best.points,best.touching
    return coords


def variable_rows(rim: list[Vector], section: Callable[[float],Floats | None], source: Surface,
                  target: float, rows: int, cap: Cap,
                  corners: Callable[[list[Vector]],RimCorners],
                  deadline: float | None) -> PlacedRows | None:
    """Fill a sweep whose width changes along its length. Each measured contour owns its
    own stations and the two neighboring contours are stitched in 3D."""
    width=sqrt(source.area/target)
    points=list(rim)
    faces: list[tuple[int,...]]=[]
    outer=list(range(len(rim)))
    for k in range(1,rows+1):
        check_deadline(deadline,'placing variable transverse rows')
        path=section(k/(rows+1))
        if path is None:
            return None
        closed=np.vstack((path,path[:1]))
        size=min(max(rounded(float(np.sum(lengths(np.diff(closed,axis=0))))/width/2.)*2,
                     max(4,-(-ceil(len(outer)/3)//2)*2)),len(outer)*2)
        fractions=np.arange(size)/size
        previous=np.asarray([points[i] for i in outer],dtype=np.float64)
        ring=np.vstack((previous,previous[:1]))
        arc: Floats=np.concatenate(([0.],np.cumsum(lengths(np.diff(ring,axis=0)))))
        anchors=np.stack([np.interp(fractions*arc.item(-1),arc,ring[:,axis]) for axis in range(3)],axis=-1)
        row=stations(path,fractions,anchors,(),deadline)
        if row is None:
            return None
        placed=vectors(row)
        strip=bridge_contours(disk_partners.coordinates([points[i] for i in outer]),
                              disk_partners.coordinates(placed[::-1]),deadline)
        if strip is None:
            return None
        start=len(points)
        points.extend(placed)
        faces.extend(tuple(outer[i] if i<len(outer) else start+size-1-(i-len(outer)) for i in f)
                     for f in strip)
        if len(faces)>=65536:
            return None
        outer=list(range(start,start+size))
    before_cap=len(points)
    cap_width=corners([points[i] for i in outer]).width
    _ = cap(outer,points,faces,cap_width)
    for i in range(before_cap,len(points)):
        hit=nearest_point(source.tree,points[i]).location
        if hit is None:
            return None
        points[i]=hit
    return PlacedRows(points,faces)


def build(source: Surface, boundary: int, target: float, masks: tuple[int,...],
          axes: tuple[int,...], deadline: float | None, cap: Cap, verify: Verify,
          inset: RowInset | None=None, *, clear: Callable[[Patch],bool] | None=None,
          join: Callable[[Patch,float | None],Patch | None] | None=None,
          corners: Callable[[list[Vector]],RimCorners] | None=None,
          polygons: list[tuple[int,...]] | None=None, normal: Vector | None=None,
          density: bool=True) -> RowFill | None:
    """Rings between harmonic contours from the rim to the distal tip, as native
    transverse_rows::build. `clear` checks the kept exterior, `join` repairs crossings with
    it, and `corners` places a variable sweep's cap. With the source `polygons` and region
    `normal`, a disk symmetric under each single-axis mask is filled with exactly mirrored
    rings first: along meridian sections, else on its reflected half. `density` is whether
    `target` comes from a Density request."""
    coords=np.asarray(source.points,dtype=np.float64)
    if boundary<4 or boundary%2 or target<=0 or target>65536:
        return None
    rim=coords[:boundary]
    center=np.asarray(np.mean(rim,axis=0),dtype=np.float64)
    rim_normal=np.asarray(np.sum(np.cross(rim-center,np.roll(rim,-1,axis=0)-center),axis=0),dtype=np.float64)
    per=float(np.sum(lengths(np.roll(rim,-1,axis=0)-rim)))
    # The engine's callers refuse a shallow single sheet before asking for contours, and ask
    # for the mirrored disk alone on a shallow mirrored one.
    scale=sqrt(sum(v*v for v in values(rim_normal)))
    depth=max(values(np.abs(np.asarray((coords-center)@rim_normal,dtype=np.float64))))
    reflected_only=not is_folded(source,boundary) and depth<=per/(2*np.pi)*scale
    if reflected_only and (not masks or depth<=MIRROR_DISTANCE*scale):
        return None
    def run(physical: Surface, axes_: tuple[int,...], mirror_axis: int | None,
            mirrors: list[AxisCorrespondence]) -> RowFill | None:
        return planned(physical,boundary,target,masks,axes_,inset,cap,verify,clear,join,
                       corners,mirror_axis,mirrors,density,deadline)
    border=vectors(rim)
    mirrors: list[AxisCorrespondence]=[]
    if polygons is not None:
        for mask in masks:
            if mask.bit_count()==1:
                pairs=correspondence(source,boundary,polygons,mask,deadline)
                if pairs is not None:
                    mirrors.append(AxisCorrespondence(mask.bit_length()-1,pairs))
    covered=0
    for mirror in mirrors:
        covered|=1<<mirror.axis
    if mirrors and normal is not None and all(mask&~covered==0 for mask in masks):
        axis,pairs=mirrors[0].axis,mirrors[0].pairs
        made=batch_meridian_rows.build(source,border,pairs.rim,axis,
            [batch_meridian_rows.AxisPartners(other.axis,other.pairs.rim) for other in mirrors[1:]],
            normal,masks,axes,density,target,inset,cap,verify,clear,deadline)
        if made is not None:
            return made
        reflected=symmetric_surface(source,border,pairs,axis,deadline)
        for other in mirrors[1:]:
            if reflected is None:
                break
            reflected=symmetric_surface(reflected.surface,reflected.border,other.pairs,other.axis,
                                        deadline)
        if reflected is not None:
            result=run(reflected.surface,(axis,),axis,mirrors)
            if result is not None:
                layout=result.fill
                points=[*border,*map(Vector,layout.points[boundary:])]
                checked=verify(boundary,points,list(layout.faces),[],masks,axes,[],
                               source.area,source,deadline)
                if checked is not None:
                    return RowFill(checked.layout,result.rows)
    if reflected_only:
        return None
    return run(source,axes,None,[])


def is_folded(physical: Surface, boundary: int) -> bool:
    """Whether the surface faces both ways along the rim normal."""
    coords=np.asarray(physical.points,dtype=np.float64)
    tri=np.asarray(physical.triangles,dtype=np.intp)
    rim=coords[:boundary]
    center=np.asarray(np.mean(rim,axis=0),dtype=np.float64)
    normal=np.asarray(np.sum(np.cross(rim-center,np.roll(rim,-1,axis=0)-center),axis=0),dtype=np.float64)
    p=coords[tri]
    normals=np.asarray(np.cross(p[:,1]-p[:,0],p[:,2]-p[:,0]),dtype=np.float64)
    projected=normals@normal
    epsilon=1e-6*float(np.linalg.norm(normal))*lengths(normals)
    return bool(np.any(projected>epsilon) and np.any(projected < -epsilon))


def planned(physical: Surface, boundary: int, target: float, masks: tuple[int,...],
            axes: tuple[int,...], inset: RowInset | None, cap: Cap,
            verify: Verify, clear: Callable[[Patch],bool] | None,
            join: Callable[[Patch,float | None],Patch | None] | None,
            corners: Callable[[list[Vector]],RimCorners] | None,
            mirror_axis: int | None, mirrors: list[AxisCorrespondence], density: bool,
            deadline: float | None) -> RowFill | None:
    """The engine's plan: on a folded or mirrored surface, place rows on the smoothed working
    surface and transfer them, then try the measured surface directly."""
    folded=is_folded(physical,boundary)
    mesh=row_mesh.refine([row_mesh.single(p) for p in physical.points],
                         [(a,b,c) for a,b,c in physical.triangles],deadline)
    fixed=set(mesh.spread({v:0. for v in range(boundary)},lambda a,b:0.))
    def run(measure: list[Point], transfer: bool) -> RowFill | None:
        try:
            pole=row_mesh.pole(measure,mesh.points,mesh.triangles,fixed,[m.axis for m in mirrors],deadline)
        except SolveFailure:
            return None
        if pole is None:
            return None
        return plan(pole,physical,boundary,target,masks,axes,inset,folded,transfer,
                    cap,verify,clear,join,corners,deadline,mirror_axis=mirror_axis,
                    mirrors=mirrors,density=density)
    if folded or mirror_axis is not None:
        made=run(row_mesh.smoothed(mesh,fixed,axes,MIRROR_DISTANCE,deadline),True)
        if made is not None:
            return made
    return run(mesh.points,False)


def plan(pole: row_mesh.Pole, physical: Surface, boundary: int, target: float, masks: tuple[int,...],
         axes: tuple[int,...], inset: RowInset | None, folded: bool,
         transfer: bool, cap: Cap, verify: Verify, clear: Callable[[Patch],bool] | None,
         join: Callable[[Patch,float | None],Patch | None] | None,
         corners: Callable[[list[Vector]],RimCorners] | None,
         deadline: float | None, *, mirror_axis: int | None=None,
         mirrors: list[AxisCorrespondence] | None=None, density: bool=True
         ) -> RowFill | None:
    """Place rows on the refined surface `pole` rises over, then check them against `physical`;
    `transfer` moves each point to the same barycentric place on the unsmoothed surface. On a
    reflected disk (`mirror_axis`) every row pairs exactly across the plane."""
    mirrors=mirrors or []
    source=Surface(tuple(pole.points),tuple(pole.triangles),
                   BVHTree.FromPolygons(pole.points,pole.triangles,all_triangles=True))
    coords=np.asarray(source.points,dtype=np.float64)
    tri=np.asarray(source.triangles,dtype=np.intp)
    rim=coords[:boundary]
    per=float(np.sum(lengths(np.roll(rim,-1,axis=0)-rim)))
    n=boundary
    # A free station count can give the quad cap a single vertex at the tip. A transition
    # connects at most three outer edges to each inner edge.
    if mirror_axis is None and inset is None and target<n//4*(n//2-n//4)+4*n:
        reduced=rounded(per/sqrt(source.area/target)/8.)*8
        n=max(min(8*ceil(n/24),n),min(reduced,n))
    fan=inset is not None and not inset.grid
    min_width=max(4,2*ceil(boundary/6),n-8) if n<boundary else n
    min_core=min_width if fan else min_width//4*(min_width//2-min_width//4)
    if mirror_axis is not None and not density:
        target=max(target,float(min_core))
    if (inset is None and min_core>target) or min_core>65536:
        return None
    heights,tip=np.asarray(pole.heights,dtype=np.float64),pole.tip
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
    total_area=cdf.item(-1)
    keys=position_keys(coords)
    def level(amount: float) -> float:
        i=min(max(int(np.searchsorted(cdf,amount,side='left')),1),bins)
        return ((i-1)+(amount-cdf.item(i-1))/max(cdf.item(i)-cdf.item(i-1),sys.float_info.min))/bins
    def section(fraction: float) -> Floats | None:
        check_deadline(deadline,'placing transverse surface rows')
        height=level(fraction*total_area)
        # Only mesh identity connects sheets. Coordinates order the walk.
        adj: dict[tuple[int,int],list[tuple[int,int]]]={}
        xyz: dict[tuple[int,int],Floats]={}
        for face in ids(tri[(lo<height)&(hi>=height)]):
            cut: list[tuple[int,int]]=[]
            for i,j in zip(face,face[1:]+face[:1]):
                a,b=heights.item(i),heights.item(j)
                if (a<height)!=(b<height):
                    u,v=i,j
                    key=(u,v) if u<v else (v,u)
                    if key not in xyz:
                        xyz[key]=f32_mix(coords[i,:],coords[j,:],(height-a)/(b-a))
                    cut.append(key)
            if len(cut)!=2:
                return None
            a,b=cut
            adj.setdefault(a,[]).append(b)
            adj.setdefault(b,[]).append(a)
        if not adj:
            return None
        start=min(adj,key=lambda e:(min(keys[e[0]],keys[e[1]]),max(keys[e[0]],keys[e[1]]),e))
        cur=start
        prev=None
        path: list[Floats]=[]
        while True:
            path.append(xyz[cur])
            if len(adj[cur])!=2:
                return None
            a,b=adj[cur]
            prev,cur=cur,b if a==prev else a
            if cur==start:
                break
            if len(path)>=len(adj):
                return None
        return np.asarray(path) if len(path)==len(adj) else None
    def counts(n: int) -> RowCounts:
        collar=(n+boundary)//2 if n<boundary else 0
        core=n if fan else n//4*(n//2-n//4)
        rows=(inset.loops if inset is not None and inset.loops is not AUTOMATIC else
              max(1,rounded((target-(core+collar))/n)))
        return RowCounts(rows,core,collar)
    mirrored=mirror_axis is not None
    def check(points: list[Vector], faces: list[tuple[int,...]],
              pairs: list[tuple[int,int]], extra: list[batch_meridian_rows.AxisPartners]
              ) -> SlottedLayout | None:
        # Each generated row pairs exactly across the reflection plane.
        points=[p.copy() for p in points]
        if mirror_axis is not None:
            for i,j in pairs:
                if i==j:
                    points[i][mirror_axis]=0.
                else:
                    q=points[i].copy()
                    q[mirror_axis]=-q[mirror_axis]
                    points[j]=q
        for entry in extra:
            axis,mapping=entry.axis,entry.partners
            for i in range(boundary,len(mapping)):
                j=mapping[i]
                if i==j:
                    points[i][axis]=0.
                elif i<j:
                    q=points[i].copy()
                    q[axis]=-q[axis]
                    points[j]=q
        # The coverage refusal of a Surface Fit Target search follows the coverage fit.
        token=prefer_closer_rows.set(False)
        try:
            return verify(boundary,points,list(faces),[],masks,axes,[],physical.area,
                          physical,deadline)
        finally:
            prefer_closer_rows.reset(token)
    def place(n: int, rows: int, phase: int, sweep: float) -> Patch | None:
        sized=counts(n)
        core,collar=sized.core,sized.collar
        total=rows*n+core+collar
        if total>65536 or (inset is None and core>target):
            return None
        outer=np.roll(rim,-phase,axis=0)
        pts=vectors(outer)
        faces: list[tuple[int,...]]=[]
        frac: Floats=np.concatenate(([0.],np.cumsum(lengths(np.diff(outer,axis=0)))))/per
        if collar:
            ids_=[i+2*(i*((boundary-n)//2)//n) for i in range(n+1)]
            frac=frac[ids_[:-1]]
            path=section(collar/total)
            row=None if path is None else stations(path,frac,outer[ids_[:-1]],axes,deadline,mirrored)
            if row is None:
                return None
            pts.extend(vectors(row))
            for i,(a,b) in enumerate(zip(ids_,ids_[1:])):
                if b-a==3:
                    faces.append((a,a+1,a+2,boundary+i))
                    a+=2
                faces.append((a,b%boundary,boundary+(i+1)%n,boundary+i))
        for j in range(1,rows+1):
            f=(collar+j*n)/total
            taper=min(n//4,rows)
            if fan and j>rows-taper:
                # At a pole, equal radial spacing encloses quadratically less area.
                f=1.-n*(rows+1-j)**2/((taper+1)*total)
            path=section(pow(f,sweep))
            row=None if path is None else stations(path,frac,np.asarray(pts[-n:]),axes,deadline,mirrored)
            if row is None:
                return None
            start=len(pts)
            pts.extend(vectors(row))
            faces.extend((start-n+i,start-n+(i+1)%n,start+(i+1)%n,start+i) for i in range(n))
        last=list(range(len(pts)-n,len(pts)))
        pairs: list[tuple[int,int]]=[]
        if mirror_axis is not None:
            seam=next((j for j in range(boundary) if pts[j][mirror_axis]==0.),None)
            if seam is None:
                return None
            for base in range(boundary,len(pts),n):
                pairs.extend((base+i,base+(2*seam+n-i)%n) for i in range(n) if i<=(2*seam+n-i)%n)
        if fan:
            end=len(pts)
            pts.append(Vector(values(coords[tip,:])))
            if mirrored:
                pairs.append((end,end))
            faces.extend((last[i],last[(i+1)%n],end) for i in range(n))
        else:
            # With one mirror axis an even cap width puts a cap column on the plane.
            w=max(2,2*(n//8)) if len(axes)==1 and n%4==0 else n//4
            h=n//2-w
            cap_axis=(axes[0] if len(axes)==1 and w%2==0
                      and abs(pts[last[w//2]][axes[0]])<=MIRROR_DISTANCE else None)
            grid=cap(last,pts,faces,w)
            if mirror_axis is not None:
                if cap_axis!=mirror_axis:
                    return None
                pairs.extend((grid[y*(w+1)+x],grid[y*(w+1)+w-x])
                             for y in range(1,h) for x in range(1,w//2+1))
            depth=1
            while 2*depth<min(w,h):
                x,y=w-2*depth,h-2*depth
                sides=[*((i,0) for i in range(x)),*((x,i) for i in range(y)),
                       *((x-i,y) for i in range(x)),*((0,y-i) for i in range(y))]
                ids_=[grid[(j+depth)*(w+1)+i+depth] for i,j in sides]
                s=np.arange(len(ids_))/len(ids_)
                prev=np.asarray([pts[i] for i in [*last,last[0]]])
                guide=np.stack([np.interp(s,np.concatenate((frac,[1.])),prev[:,k]) for k in range(3)],axis=-1)
                if cap_axis is not None:
                    guide[x//2,cap_axis]=guide[x+y+x//2,cap_axis]=0.
                path=section(1.-x*y/total)
                row=None if path is None else stations(path,s,guide,axes,deadline,mirrored)
                if row is None:
                    return None
                for v,position in zip(ids_,vectors(row)):
                    pts[v]=position
                last,frac=ids_,s
                depth+=1
            for j in range(depth,h-depth+1):
                for i in range(depth,w-depth+1):
                    a,b=(pts[grid[j*(w+1)+k]] for k in (depth-1,w-depth+1))
                    hit=nearest_point(source.tree,a+(b-a)*((i-depth+1)/(w-2*depth+2))).location
                    if hit is None:
                        return None
                    pts[grid[j*(w+1)+i]]=hit
            if w%2==0 and h%2==0:
                pts[grid[h//2*(w+1)+w//2]]=Vector(values(coords[tip,:]))
        if phase:
            pts[:boundary]=vectors(rim)
            faces=[tuple((v+phase)%boundary if v<boundary else v for v in f) for f in faces]
        if transfer:
            for index in range(boundary,len(pts)):
                check_deadline(deadline,'transferring surface rows')
                found=nearest_point(source.tree,pts[index])
                hit,face=found.location,found.index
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
                a,b,c=(Vector(pole.physical[k]) for k in (u,v,w))
                pts[index]=a+wb*(b-a)+wc*(c-a)
        if not folded and not mirrored:
            checked=verify(boundary,pts,faces,[],masks,axes,[],physical.area,physical,deadline)
            return None if checked is None else checked.layout
        extra: list[batch_meridian_rows.AxisPartners]=[]
        for other in mirrors[1:]:
            try:
                mapping=disk_partners.extend_map(other.pairs.rim,len(pts),faces,
                    lambda:check_deadline(deadline,'matching the generated reflection'))
            except disk_partners.Incompatible:
                return None
            if mapping is None:
                return None
            extra.append(batch_meridian_rows.AxisPartners(other.axis,mapping))
        def cells_valid() -> bool:
            return all(valid_polygon([pts[v] for v in f]) for f in faces)
        checked=check(pts,faces,pairs,extra)
        if checked is None and not cells_valid() and settle_cells(pts,faces,boundary,deadline):
            checked=check(pts,faces,pairs,extra)
        # The engine separates rows only when validation reports intersecting faces; with
        # every cell valid, contacts are what remains for the separation to clear.
        if checked is None and folded and not masks and phase==0 and cells_valid():
            refined=separate_rows(pts,faces,boundary,sqrt(physical.area/len(faces)),deadline)
            if refined is not None:
                checked=check(refined,faces,pairs,extra)
        if checked is not None and not covers(checked.layout,physical.area,physical,deadline):
            before=[p.copy() for p in pts]
            if fit_coverage(pts,faces,boundary,physical,deadline):
                # An aggressive correction can fold a cell. Keep the largest validated step.
                baseline=surface_gap(checked.layout,physical,deadline)
                for fraction in (1.,.75,.5,.25,.125):
                    improved=check([p+(q-p)*fraction for p,q in zip(before,pts)],faces,pairs,extra)
                    if improved is not None and surface_gap(improved.layout,physical,deadline)<baseline:
                        checked=improved
                        break
        if checked is None or (prefer_closer_rows.get()
                               and not covers(checked.layout,physical.area,physical,deadline)):
            return None
        layout=checked.layout
        if folded and clear is not None and not clear(layout):
            if phase!=0 or project_rows.get() or join is None:
                return None
            now=monotonic()
            probe=None if deadline is None else now+(deadline-now)*.15
            try:
                repaired=join(layout,probe)
                if repaired is None or not covers(repaired,physical.area,physical,probe):
                    return None
            except CalculationLimit:
                return None
            layout=repaired
        return layout
    def fit(n: int, rows: int, phase: int) -> Patch | None:
        # Changing the spacing of the contours keeps the user's ring count. On a folded
        # fan a chord to the tip or the rim can cut through the bend.
        first=place(n,rows,phase,1.)
        if first is not None or not fan or rows==0:
            return first
        for sweep in (2.,.5,4.,.25,8.):
            layout=place(n,rows,phase,sweep)
            if layout is not None:
                return layout
        return None
    def search(choices: list[RowChoice], incumbent: RowFill | None) -> RowFill | None:
        # A deadline ends optional improvement, but completed candidates remain usable.
        for choice in choices:
            try:
                layout=fit(choice.width,choice.rows,choice.phase)
            except CalculationLimit:
                if incumbent is not None:
                    return incumbent
                raise
            if layout is not None:
                return RowFill(layout,choice.rows)
        return incumbent
    sized=counts(n)
    rows,core,collar=sized.rows,sized.core,sized.collar
    initial_phase=0
    if len(axes)==1 and n==boundary and n%4==0:
        width=max(2,2*(n//8))
        seam=next((i for i in range(boundary) if abs(rim.item(i,axes[0]))<=MIRROR_DISTANCE),None)
        if seam is not None:
            initial_phase=(seam+n-width//2)%n
    placed=fit(n,rows,initial_phase)
    first=None if placed is None else RowFill(placed,rows)
    if (first is None and folded and not transfer and inset is None and not masks
            and corners is not None):
        now=monotonic()
        stop=None if deadline is None else now+(deadline-now)*.25
        border=vectors(rim)
        try:
            for count in (rows,rows+rows//2,2*rows):
                made=variable_rows(border,section,source,target,count,cap,corners,stop)
                if made is None:
                    continue
                checked=verify(boundary,made.points,made.faces,[],masks,axes,[],physical.area,
                               physical,stop)
                if (checked is not None and abs(len(checked.layout.faces)-target)<target*.5
                        and (clear is None or clear(checked.layout))):
                    return RowFill(checked.layout,count)
        except CalculationLimit:
            pass
    if (folded or mirrored) and first is None and collar==0:
        # The ring count sets the surface spacing. Changing the cap's corner positions also
        # changes which chords cross a tight fold.
        alternatives: list[RowChoice]=[]
        fixed=inset is not None and inset.loops is not AUTOMATIC
        for count in (rows,rows+1,max(rows-1,0),rows+2):
            if (fixed and count!=rows) or (count==0 and rows!=0):
                continue
            for phase in range(1 if fan else min(n//4,4)):
                choice=RowChoice(n,count,phase)
                if (count,phase)!=(rows,initial_phase) and choice not in alternatives:
                    alternatives.append(choice)
        return search(alternatives,None)
    initial_error=abs(rows*n+core+collar-target)
    if collar==0 or (first is not None and initial_error<=n*.5):
        return first
    # The requested area fixes the initial count. A coarse chord through a bend can need
    # extra rows to pass the physical coverage check.
    ranked: list[Alternative]=[]
    for width in range(min_width,min(n+8,boundary-2)+1,2):
        sized=counts(width)
        for count in range(sized.rows,sized.rows+ceil(target*.3/width)+1):
            error=abs(width*count+sized.core+sized.collar-target)
            for phase in range(min(boundary,8)):
                if (width,count,phase)!=(n,rows,initial_phase):
                    if first is not None and error>=initial_error:
                        continue
                    ranked.append(Alternative(error,abs(width-n),phase,width,count))
    return search([RowChoice(row.width,row.rows,row.phase) for row in sorted(ranked)],first)
