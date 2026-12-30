# SPDX-License-Identifier: CC0-1.0
"""Fold judgement on a finished or trial fill against its source (native `RowSource::turns`)."""
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from math import sqrt
import numpy as np
from mathutils import Vector
from . import batch_face_checks, disk_partners, geometry_core
from .adaptive_topology import Geometry, Patch
from .batch_data import Surface
from .geometry_core import check_deadline
from .layout_checks import Bends
from .patch_intersections import triangles_clear
from .surface_nearest import nearest_normal, nearest_point

type Doubles=np.ndarray[tuple[int,...],np.dtype[np.float64]]

# The cosine below which adjacent fill triangles double back on themselves (157°).
DOUBLED_BACK=-.924
# Fold judgement trusts the nearest source normal only for triangles whose centers lie within this
# fraction of their spacing from the source.
ON_SOURCE=.25


@dataclass(frozen=True,slots=True)
class HalfJoin:
    """A fill triangle awaiting its neighbor across one edge: its unit normal, center and corners."""
    normal: Vector
    center: Vector
    triangle: tuple[int,int,int]


def reversals(layout: Patch,source: Surface,deadline: float | None,*,
              limit: float=DOUBLED_BACK,boundary: int | None=None,
              on_source: float | None=None,corners: bool=False) -> set[int]:
    """Joins touching the first `boundary` vertices (the rim by default) whose normals meet
    below `limit` where the source does not turn with them.

    With `on_source`, a join counts only when both triangle centers lie within that fraction
    of their spacing from the source: farther away, the nearest source normal says nothing
    about the surface under the triangle (native `RowSource::lies_on`).
    Each is reported by its later vertex, or with `corners` by every corner of its two triangles.
    """
    asked=Bends(Geometry(layout.points,layout.faces),layout.boundary if boundary is None else boundary,
                limit,on_source,corners)
    return set(source.checks.bends.result(asked,len(layout.faces),
                                          lambda: reversed_joins(layout,source,asked,deadline)))


def reversed_joins(layout: Patch,source: Surface,asked: Bends,deadline: float | None) -> frozenset[int]:
    bad: set[int]=set()
    n,on_source=asked.boundary,asked.on_source
    edges: dict[tuple[int,int],HalfJoin]={}
    for index,face in enumerate(layout.faces):
        if index%128==0:
            check_deadline(deadline,'checking surface bends')
        if min(face)>=n:
            continue
        polygon=[Vector(layout.points[v]) for v in face]
        for i,j,k in geometry_core.triangle_indices(polygon):
            x,y,z=face[i],face[j],face[k]
            a,b,c=polygon[i],polygon[j],polygon[k]
            normal=(b-a).cross(c-a).normalized()
            center=(a+b+c)/3
            for u,v in ((x,y),(y,z),(z,x)):
                if min(u,v)>=n:
                    continue
                pair=edges.pop((v,u),None)
                if pair is None:
                    edges[u,v]=HalfJoin(normal,center,(x,y,z))
                # The join folds where the source under its two triangles turns less
                # than 60°. A nearest donor can switch sheets across an ordinary
                # crease, so its facing sign only diagnoses a reversal if the fill
                # doubles back.
                elif (join:=normal.dot(pair.normal))<asked.limit:
                    first=nearest_normal(source.tree,center)
                    second=nearest_normal(source.tree,pair.center)
                    if first is None or second is None:
                        continue
                    one,two=first.normal,second.normal
                    if on_source is not None and (
                            max(first.distance,second.distance)>on_source*(center-pair.center).length):
                        continue
                    # On a tight curl the closest donor can be nearly edge-on.
                    # Its sign alone is unreliable near a tangent.
                    a_dot,b_dot=one.dot(normal),two.dot(pair.normal)
                    if (one.dot(two)>.5 or
                            join<DOUBLED_BACK and min(a_dot,b_dot)<-.25 and max(a_dot,b_dot)>.25):
                        if asked.corners:
                            bad.update((x,y,z,*pair.triangle))
                        else:
                            bad.add(max(u,v))
    return frozenset(bad)


Row=tuple[float,float,float,float]


def untangled(center: Vector,normal: Vector,stars: Iterable[Sequence[Vector]],facing: float
              ) -> tuple[float,float,float] | None:
    """Where `center` makes the smallest corner area around it largest (native
    `unfold::untangled`), or None when no corner touching it is inverted or no position
    makes them all positive. A partial untangling can jump the vertex across the star, and the
    snap back onto the source can then land it on another sheet.

    `stars` holds each polygon's other corners, in order after the center. Areas are signed in
    the plane across `normal`, times `facing`. The search stays within the star's extent. This is
    the local untangling step of Freitag and Plassmann, "Local optimization-based untangling
    algorithms for quadrilateral meshes" (2000): a linear program in the offset and the smallest
    area, whose optimum lies on a line where two of its rows hold with equality.
    """
    basis=plane_basis(normal)
    if basis is None:
        return None
    across,along=basis
    o=tuple(map(float,center))
    # Each row (a,b,c,d) requires a*x+b*y+c*t+d >= 0 at the offset (x,y) and smallest area t.
    rows: list[Row]=[]
    extent=0.
    for star in stars:
        ring=[(dot3(offset:=sub3(p,o),across),dot3(offset,along)) for p in star]
        extent=max(extent,*(abs(c) for point in ring for c in point))
        # Twice the area of (x,p,q) is p×q + x×(p−q): the corner at the center, then
        # the corners at its two neighbors.
        pairs=[(ring[0],ring[-1])]+([(ring[0],ring[1]),(ring[-2],ring[-1])] if len(ring)>2 else [])
        rows+=[(facing*(p[1]-q[1]),facing*(q[0]-p[0]),-1.,facing*(p[0]*q[1]-p[1]*q[0]))
               for p,q in pairs]
    if not rows or extent==0.:
        return None
    current=min(row[3] for row in rows)
    if current>0.:
        return None
    area=extent*extent
    rows+=[(-extent,0.,0.,area),(extent,0.,0.,area),(0.,-extent,0.,area),(0.,extent,0.,area)]
    slack=-1e-9*area
    best=highest(rows,slack)
    # Each row may slip by the slack, so a corner that can only be flat reads slightly positive.
    if best is None or best[2]<=-4.*slack:
        return None
    x,y,_=best
    return o[0]+across[0]*x+along[0]*y,o[1]+across[1]*x+along[1]*y,o[2]+across[2]*x+along[2]*y


def plane_basis(normal: Vector) -> tuple[tuple[float,float,float],tuple[float,float,float]] | None:
    """An orthonormal basis of the plane across `normal` (native `vector::plane_basis_f64`)."""
    n=tuple(map(float,normal))
    axis=min(range(3),key=lambda i: abs(n[i]))
    seed=tuple(1. if i==axis else 0. for i in range(3))
    u=cross3(n,seed)
    length=sqrt(dot3(u,u))
    if length==0.:
        return None
    u=(u[0]/length,u[1]/length,u[2]/length)
    v=cross3(n,u)
    length=sqrt(dot3(v,v))
    return u,(v[0]/length,v[1]/length,v[2]/length)


def dots(a: Doubles,b: Doubles) -> Doubles:
    return np.asarray(np.sum(a*b,axis=-1,dtype=np.float64),dtype=np.float64)


def highest(rows: Sequence[Row],slack: float) -> tuple[float,float,float] | None:
    """The point with the largest `t` that meets every row to within `slack`, searched on every
    line where two rows hold with equality (native `unfold::highest`), or None."""
    first,second=np.triu_indices(len(rows),1)
    table: Doubles=np.asarray(rows,dtype=np.float64)
    n: Doubles=table[:,:3]
    d: Doubles=table[:,3]
    along: Doubles=np.asarray(np.cross(n[first],n[second]),dtype=np.float64)
    squared: Doubles=dots(along,along)
    with np.errstate(divide='ignore',invalid='ignore'):
        base: Doubles=(-d[first,None]*np.cross(n[second],along)
                       -d[second,None]*np.cross(along,n[first]))/squared[:,None]
        slope: Doubles=dots(n[:,None],along)
        room: Doubles=dots(n[:,None],base)+d[:,None]-slack
        # Both rows of the line hold on all of it; rounding must not clip it.
        lines=np.arange(len(first))
        slope[first,lines]=slope[second,lines]=0.
        room[first,lines]=room[second,lines]=1.
        bound: Doubles=-room/slope
        low: Doubles=np.asarray(np.max(np.where(slope>0.,bound,-np.inf),axis=0),dtype=np.float64)
        high: Doubles=np.asarray(np.min(np.where(slope<0.,bound,np.inf),axis=0),dtype=np.float64)
        # Where a line is level, every place on it is as good, so stay clear of both ends.
        level=np.abs(along[:,2])*(high-low)<=abs(slack)
        place: Doubles=np.where(level,.5*(low+high),np.where(along[:,2]>0.,high,low))
        found: Doubles=base+place[:,None]*along
        # A row parallel to a line either holds along all of it or rules it out.
        ruled_out: Doubles=np.where(np.logical_and(np.equal(slope,0.),np.less(room,0.)),np.inf,-np.inf)
        low=np.asarray(np.max(np.maximum(ruled_out,low),axis=0),dtype=np.float64)
    ranked: Doubles=np.where((squared>0.)&(low<=high),found[:,2],-np.inf)
    best=int(np.argmax(ranked))
    if ranked.item(best)==-np.inf:
        return None
    return found.item(best,0),found.item(best,1),found.item(best,2)


def sub3(a: Vector,b: Sequence[float]) -> tuple[float,float,float]:
    return float(a[0])-b[0],float(a[1])-b[1],float(a[2])-b[2]


def dot3(a: Sequence[float],b: Sequence[float]) -> float:
    return a[0]*b[0]+a[1]*b[1]+a[2]*b[2]


def cross3(a: Sequence[float],b: Sequence[float]) -> tuple[float,float,float]:
    return a[1]*b[2]-a[2]*b[1],a[2]*b[0]-a[0]*b[2],a[0]*b[1]-a[1]*b[0]


def fold_corners(layout: Patch,source: Surface,deadline: float | None) -> set[int]:
    """Every corner of the two triangles at each join `folds` judges folded
    (native `RowSource::fold_corners`)."""
    return reversals(layout,source,deadline,limit=0.,boundary=len(layout.points),on_source=ON_SOURCE,
                     corners=True)


@dataclass(frozen=True,slots=True)
class GuidedFaces:
    """The faces one source footprint supplies, and the fold guide on that source. Faces without
    a guide are not judged for folds (native `unfold::GuidedFaces`)."""
    guide: Surface | None
    faces: tuple[tuple[int,...],...]


def fill_facing(points: Sequence[Vector],faces: Iterable[tuple[int,...]],
                surface: Surface | None) -> float:
    """1 when the faces wind counterclockwise around their source's normals, otherwise -1
    (native `unfold::fill_facing`)."""
    total=0.
    if surface is not None:
        for face in faces:
            corners=[points[v] for v in face]
            center=sum(corners,Vector())/len(corners)
            found=nearest_normal(surface.tree,center)
            if found is not None:
                total+=sum((a.cross(b) for a,b in zip(corners,corners[1:]+corners[:1])),
                           Vector()).dot(found.normal)
    return 1. if total>=0. else -1.


# Rounds of fold repair, and how many rings around the folded joins it may widen to.
UNFOLD_ROUNDS=24
UNFOLD_RINGS=3


@dataclass(frozen=True,slots=True)
class Repaired:
    """Repaired points whose faces are all valid, and whether a join still folds
    (native `unfold::Repaired`)."""
    points: list[Vector]
    folded: bool


def invalid_faces(faces: Sequence[tuple[int,...]],chosen: Iterable[int],points: Sequence[Vector],
                  deadline: float | None) -> set[int]:
    """Those of the `chosen` faces that fail the shape checks on both of their diagonals."""
    tested=list(chosen)
    offsets=np.asarray([0,*np.cumsum([len(faces[f]) for f in tested])],dtype=np.int32)
    coords=np.asarray([tuple(points[v]) for f in tested for v in faces[f]],dtype=np.float32).reshape(-1,3)
    failed=[tested[i] for i in batch_face_checks.failures(coords,offsets,deadline)]
    return {f for f in failed
            if not batch_face_checks.valid_polygon([points[v] for v in faces[f][1:]+faces[f][:1]])}


def unfold(start: Sequence[Vector],fixed: int,records: Sequence[GuidedFaces],masks: tuple[int,...],
           maps: disk_partners.Maps,deadline: float | None,*,most: int | None = None) -> Repaired | None:
    """Repair invalid faces and sharp folds in a fill without changing its faces (native
    `unfold::unfold`). The band search runs it before scoring a row count and finishing runs it on
    the fill it publishes.

    Each round moves the free corners of the invalid faces, or once none remain of the folded
    joins, back onto the source,
    one after another so each sees its neighbors' new places, then averages mirror partners through
    `maps`. A corner with an inverted corner area around it moves where its smallest corner area is
    largest (`untangled`); one without moves halfway toward the mean of its neighbors. Four rounds
    without fewer such corners widen the moved set by one ring. The first `fixed` points stay.
    Faces that cross another count as folded.
    Returns the valid placement with the fewest folded corners among those it passed through, or
    None when nothing needed repair, when more than `most` corners do, or when none was valid.
    """
    points=list(start)
    faces=[face for record in records for face in record.faces]
    invalid=invalid_faces(faces,range(len(faces)),points,deadline)
    def problems() -> set[int]:
        # A fold reading means nothing on a face that is still invalid, and costs more.
        if invalid:
            return {v for f in invalid for v in faces[f]}
        coords=tuple((p.x,p.y,p.z) for p in points)
        found={v for record in records if record.guide is not None
               for v in fold_corners(Patch(0,coords,record.faces),record.guide,deadline)}
        _=triangles_clear(Patch(0,coords,tuple(faces)),deadline,
                          lambda a,b: found.update(faces[a],faces[b]))
        return found
    bad=problems()
    if not bad or most is not None and len(bad)>most:
        return None
    touching=[list[int]() for _ in points]
    for f,face in enumerate(faces):
        for v in face:
            touching[v].append(f)
    owner: list[int | None]=[None]*len(points)
    neighbors=[set[int]() for _ in points]
    stars=[list[tuple[int,...]]() for _ in points]
    for index,record in enumerate(records):
        for face in record.faces:
            for i,a in enumerate(face):
                b=face[(i+1)%len(face)]
                neighbors[a].add(b)
                neighbors[b].add(a)
                if record.guide is not None and owner[a] is None:
                    owner[a]=index
                stars[a].append(face[i+1:]+face[:i])
    facing=[fill_facing(points,record.faces,record.guide) for record in records]
    # Invalid corners and folded corners are different counts; any valid placement is progress.
    best,stall,ring=(bool(invalid),len(bad)),0,0
    kept=None if invalid else Repaired([p.copy() for p in points],True)
    least=len(bad)  # The folded corners of `kept`.
    for _ in range(UNFOLD_ROUNDS):
        free={v for v in bad if v>=fixed}
        for _ in range(ring):
            free|={w for v in free for w in neighbors[v] if w>=fixed}
        for mapping in maps:
            free|={mapping[v] for v in free}
        before=[p.copy() for p in points]
        for v in sorted(free):
            check_deadline(deadline,'removing sharp folds')
            index=owner[v]
            surface=None if index is None else records[index].guide
            if surface is None or index is None or v<fixed or not neighbors[v]:
                continue
            found=nearest_normal(surface.tree,points[v])
            moved=None if found is None else untangled(
                points[v],found.normal,([points[w] for w in star] for star in stars[v]),facing[index])
            if moved is not None:
                target=Vector(moved)
            else:
                mean=sum((points[w] for w in sorted(neighbors[v])),Vector())/len(neighbors[v])
                target=(points[v]+mean)*.5
            hit=nearest_point(surface.tree,target).location
            if hit is not None:
                points[v]=hit
        disk_partners.fit_partners(points,fixed,masks,maps)
        checked={f for v,(p,q) in enumerate(zip(points,before)) if p!=q for f in touching[v]}
        invalid=(invalid-checked)|invalid_faces(faces,sorted(checked),points,deadline)
        bad=problems()
        if not invalid and (kept is None or len(bad)<least):
            kept,least=Repaired([p.copy() for p in points],bool(bad)),len(bad)
        if not bad:
            break
        reached=(bool(invalid),len(bad))
        if reached<best:
            best,stall=reached,0
        else:
            stall+=1
            if stall==4:
                stall,ring=0,ring+1
                if ring>UNFOLD_RINGS:
                    break
    return kept
