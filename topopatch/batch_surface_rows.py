# SPDX-License-Identifier: CC0-1.0
"""Physical surface rows for the Python backend, matching native surface_rows."""
from contextlib import contextmanager
from contextvars import ContextVar
from . import candidate_audit
from time import monotonic
from collections.abc import Callable, Iterable, Generator
from .surface_nearest import nearest_point
from .analysis_engine import current_engine,using_native
from bisect import bisect_left
from collections import Counter, deque
from functools import cache
from math import exp, floor, isfinite, log, sqrt, tau
import numpy as np
from mathutils import Vector
from . import geometry_core, batch_surface_bridge, batch_patch, batch_boundary, batch_face_checks, physical_relax
from . import density_band, density_quality, fill_refinement, source_repair
from . import adaptive_input, batch_diffusion, disk_partners
from . import batch_area, batch_meridian_rows, batch_transverse_rows, density_policy, fill_score
from .surface_field import SurfaceField
from .adaptive_topology import Outside, Patch, Point, Transition, evaluate, interior_turn, template
from .quad_search import apply, rotations, shape
from .batch_face_checks import check_cells as check_cells
from .batch_arrays import integer_list
from .batch_data import MeshData, Surface
from .candidate_symmetry import reflection_maps
from .geometry_core import CalculationLimit, NO_REASON, CircleRetry, Reason, check_deadline
from .material_plan import domain_loops
from .patch_intersections import triangles_clear
from .surface import (STANDARD_TOLERANCE as STANDARD_TOLERANCE, project_rows,
                      covers as covers, sampled_gap as sampled_gap, surface_area as surface_area,
                      surface_tolerance as surface_tolerance, triangle_source as triangle_source)
from .symmetry import MIRROR_DISTANCE
from .material_contours import quad_pair_rim
from .clipped_grid import advance


whole_grid: ContextVar[bool]=ContextVar("whole_grid",default=False)
grid_interval: ContextVar[tuple[float,float] | None]=ContextVar("grid_interval",default=None)
row_interval: ContextVar[tuple[float,float] | None]=ContextVar("row_interval",default=None)


def density_error(layout: Patch,target_area: float) -> float:
    points = [Vector(p) for p in layout.points]
    sizes = [geometry_core.area([points[v] for v in face]) for face in layout.faces]
    total = sum(sizes)
    return sum(size*abs(log(size/target_area)) for size in sizes if size>0)/total if total else 0.


@contextmanager
def surface_fit(target: float, weight: float | None = None) -> Generator[None]:
    requested=target if weight is not None else candidate_audit.requested_target.get() or surface_tolerance.get()
    # Tighter retry targets keep the weight of the enclosing operation.
    if weight is None:
        weight = fill_score.surface_fit_weight.get()
    engine=current_engine() if using_native() else None
    previous=None if engine is None else engine.set_surface_fit(target,weight)
    request=candidate_audit.requested_target.set(requested)
    token=surface_tolerance.set(target)
    weight_token=fill_score.surface_fit_weight.set(weight)
    try:
        yield
    finally:
        fill_score.surface_fit_weight.reset(weight_token)
        surface_tolerance.reset(token)
        candidate_audit.requested_target.reset(request)
        if engine is not None and previous is not None:
            _=engine.set_surface_fit(*previous)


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


prefer_closer_rows=batch_transverse_rows.prefer_closer_rows


def build(data: MeshData, rim: tuple[int,...], members: set[int], center: Vector, normal: Vector,
          slots: list[int], masks: tuple[int,...], axes: tuple[int,...], factor: float | None,
          spacing: int, relax: bool, deadline: float | None, *, target_area: float | None = None
          ) -> tuple[Patch,tuple[int,...]] | None:
    initial=build_candidate(data,rim,members,center,normal,slots,masks,axes,factor,spacing,relax,deadline)
    if initial is None:
        return None
    vertices=sorted({v for f in members for v in integer_list(data.corners(f))})
    source=triangle_source(data,members,vertices)
    try:
        closest=sampled_gap(initial[0],source,deadline)
    except CalculationLimit:
        return initial
    width=sqrt(source.area/len(initial[0].faces))
    target=low=surface_tolerance.get()
    high=closest/width
    best=initial
    if (high>low*.5 and factor is not None and not relax and not project_rows.get()
            and len(set(slots))<=1
            and not single_sheet(data,rim,frozenset(members),deadline)):
        now=monotonic()
        probe=None if deadline is None else now+(deadline-now)*.25
        try:
            for ratio in (.4,.48,.2):
                with surface_fit(low*ratio):
                    improved=improve_coverage(data,rim,members,best,masks,axes,source,closest,probe)
                if improved is not None:
                    best,closest=improved
                    high=closest/width
                if high<=low*.5:
                    break
        except CalculationLimit:
            pass
    if high<=low:
        if (target_area is not None and factor is not None and not project_rows.get() and len(set(slots))<=1
                and not fill_refinement.first_only.get()):
            def alternate(value: float, stop: float | None) -> tuple[Patch,tuple[int,...]] | None:
                # The whole row construction at the nearby count, without smoothing.
                return build(data,rim,members,center,normal,slots,masks,axes,value,spacing,False,stop)
            return balance_density(data,rim,members,best,source,masks,axes,factor,
                                   target_area,alternate,deadline)
        return best
    stop=None if deadline is None else (deadline+monotonic())*.5
    # For an adequate shallow result the existing construction may already have the requested
    # density and pole. Compare whole-disk mirrored contours when the first fit misses.
    if masks and len(set(slots))<=1:
        try:
            if single_sheet(data,rim,frozenset(members),stop):
                fitted=transverse_rows(data,rim,members,normal,masks,axes,factor,spacing,relax,stop)
                if fitted is not None:
                    gap=sampled_gap(fitted[0],source,stop)
                    if gap<closest:
                        best,closest=(fitted[0],(slots[0] if slots else 0,)*len(fitted[0].faces)),gap
                if closest<=low*width:
                    return best
        except CalculationLimit:
            return best
    token=prefer_closer_rows.set(True)
    try:
        for _ in range(6):
            with surface_fit(target):
                try:
                    candidate=build_candidate(data,rim,members,center,normal,slots,masks,axes,
                                              factor,spacing,relax,stop)
                except CircleRetry:
                    candidate=None
            if candidate is None:
                low=target
            else:
                distance=sampled_gap(candidate[0],source,stop)
                if distance<closest:
                    best,closest=candidate,distance
                high=target
            if high-low<=.01*high or closest<=surface_tolerance.get()*width:
                break
            target=(low+high)*.5
    except CalculationLimit:
        pass
    finally:
        prefer_closer_rows.reset(token)
    return best


def balance_density(data: MeshData, rim: tuple[int,...], members: set[int],
                    initial: tuple[Patch,tuple[int,...]], source: Surface,
                    masks: tuple[int,...], axes: tuple[int,...], factor: float, target_area: float,
                    alternate: Callable[[float,float | None],tuple[Patch,tuple[int,...]] | None],
                    deadline: float | None) -> tuple[Patch,tuple[int,...]]:
    """Compare area redistribution and a nearby count on the same physical surface, in the
    engine's order: balance the completed fill, then a nearby count if its mean size is off."""
    def measure(layout: Patch) -> tuple[float,float]:
        points=np.asarray(layout.points,dtype=np.float64)[np.asarray(layout.faces,dtype=np.int32)]
        _,areas=area_normals(points)
        errors=np.log(areas/target_area)
        return float(np.average(errors,weights=areas)),float(np.average(np.abs(errors),weights=areas))

    def rank(values: tuple[float,float]) -> float:
        return abs(values[0])+values[1]

    def rated(candidate: tuple[Patch,tuple[int,...]],values: tuple[float,float],
              parent: Patch | None=None) -> tuple[Patch,tuple[int,...]]:
        layout,labels=candidate
        loss=rank(values)
        item=candidate_audit.assess("density balance",layout.boundary,layout.points,layout.faces,
            candidate_audit.Parameters(surface_tolerance.get(),fill_score.surface_fit_weight.get(),None),
            (("target_area",target_area),("relative",exp(-values[0])),("deviation",exp(values[1])),
             ("base",loss),("total",loss)),(loss,),(layout.evidence if parent is None else parent.evidence,),labels)
        return layout.assessed(item),labels

    def balanced(candidate: tuple[Patch,tuple[int,...]], share: float
                 ) -> tuple[tuple[Patch,tuple[int,...]],tuple[float,float]] | None:
        layout,labels=candidate
        fitted=balance_area(layout,source,masks,axes,deadline,share)
        if (fitted is not None and covers(fitted,source.area,source,deadline)
                and source_repair.layout_clear(data,rim,members,fitted,deadline)):
            values=measure(fitted)
            return rated((fitted,labels),values,layout),values
        return None

    if any(len(face)!=4 for face in initial[0].faces):
        return initial
    start=measure(initial[0])
    initial=rated(initial,start)
    if start[1]<=log(1.25) or (abs(start[0])<=log(1.1) and start[1]<=log(1.25*1.1)):
        return initial
    try:
        first=balanced(initial,.78)
        best,measured=(None,start) if first is None else first
        relative=exp(-measured[0])
        if .95<=factor<=1.05 and abs(measured[0])>log(1.08):
            nearby=factor/sqrt(max(.9,min(1.1,relative)))
            if abs(nearby-factor)*len(members)>=1.:
                # A timed-out or refused attempt leaves the balanced fill eligible.
                try:
                    candidate=alternate(nearby,None if deadline is None else (deadline+monotonic())*.5)
                    other=None if candidate is None else balanced(candidate,.7)
                except (CircleRetry,CalculationLimit):
                    other=None
                if other is not None and rank(other[1])<rank(measured):
                    best,measured=other
    except (CircleRetry,CalculationLimit):
        return initial
    return best if best is not None and rank(measured)<rank(start) else initial


def area_normals(points: np.ndarray[tuple[int,int,int],np.dtype[np.float64]]
                 ) -> tuple[np.ndarray[tuple[int,int],np.dtype[np.float64]],
                            np.ndarray[tuple[int],np.dtype[np.float64]]]:
    local=points-points[:,:1]
    normals=np.asarray(np.sum(np.cross(local,np.roll(local,-1,axis=1)),axis=1),dtype=np.float64)
    return normals,np.linalg.norm(normals,axis=1)*.5


type Rows = np.ndarray[tuple[int,int],np.dtype[np.float64]]


def coordinates_list(rows: Rows) -> list[list[float]]:
    return rows.tolist()


def balance_area(layout: Patch, source: Surface, masks: tuple[int,...], axes: tuple[int,...],
                 deadline: float | None, share: float=.7, passes: int=200) -> Patch | None:
    if not passes or len(layout.points)<=layout.boundary or any(len(face)!=4 for face in layout.faces):
        return None
    # Single-precision positions throughout, measured in double precision, as the engine's
    # balance_area does: every step lands on the source and keeps exact mirror pairs.
    maps=reflection_maps(layout,masks,MIRROR_DISTANCE,deadline)
    if maps is None:
        return None
    rim=layout.boundary
    # Blender vectors hold single precision, as the engine's points do.
    points=[Vector(p) for p in layout.points]
    fixed=[v<rim for v in range(len(points))]
    for mapping in maps:
        for v in range(len(fixed)):
            fixed[v]|=fixed[mapping[v]]
    rows=[v for v in range(len(points)) if not fixed[v]]
    faces=np.asarray(layout.faces,dtype=np.intp)
    corner_ids=faces.ravel()
    degree=np.maximum(1,np.bincount(corner_ids,minlength=len(points))).astype(np.float64)
    offsets=np.arange(0,4*(len(faces)+1),4,dtype=np.int32)
    def coordinates(placed: list[Vector]) -> Rows:
        return np.array([(p.x,p.y,p.z) for p in placed],dtype=np.float64)
    def normals_of(placed: Rows) -> Rows:
        local=placed[faces]
        local=local-local[:,:1]
        crossed=np.cross(local,np.roll(local,-1,axis=1))
        return np.asarray(((crossed[:,0]+crossed[:,1])+crossed[:,2])+crossed[:,3],dtype=np.float64)
    def lengths(normals: Rows) -> np.ndarray[tuple[int],np.dtype[np.float64]]:
        return np.asarray(np.sqrt(normals[:,0]*normals[:,0]+normals[:,1]*normals[:,1]
                                  +normals[:,2]*normals[:,2]),dtype=np.float64)


    # The four signed corner parallelograms average to the quad area.
    # Balancing them separately penalizes a corner losing its altitude.
    def measure(placed: Rows) -> tuple[Rows,Rows,float]:
        normals=normals_of(placed)
        norms=lengths(normals)
        mean=float(np.cumsum(norms).item(-1))*.5/len(faces)
        corners=placed[faces]
        sides=np.roll(corners,-1,axis=1)-corners
        turns=np.cross(sides,-np.roll(sides,1,axis=1))
        areas=np.asarray(np.sum(turns*normals[:,None,:],axis=2)/(norms[:,None]*mean),dtype=np.float64)
        positive=np.maximum(areas,.01)
        return normals,areas,float(np.sum(areas*np.log(positive)))/(4*len(faces))
    positions=coordinates(points)
    current=measure(positions)
    initial=current[0]
    fitted=points
    started=monotonic()
    stop=None if deadline is None else started+(deadline-started)*share
    velocity=np.zeros((len(points),3),dtype=np.float64)
    for _ in range(passes):
        if fitted is not points and stop is not None and monotonic()>=stop:
            break
        check_deadline(deadline,'balancing surface row areas')
        normals,areas,cost=current
        weights=np.log(np.maximum(areas,.01))*.5/lengths(normals)[:,None]
        corners=positions[faces]
        edges=np.roll(corners,-1,axis=1)-corners
        forward=np.cross(-np.roll(edges,1,axis=1),normals[:,None,:])*weights[:,:,None]
        backward=np.cross(normals[:,None,:],edges)*weights[:,:,None]
        gradients=np.roll(forward,1,axis=1)+np.roll(backward,-1,axis=1)-forward-backward
        moves=np.zeros((len(points),3),dtype=np.float64)
        np.add.at(moves,corner_ids,gradients.reshape(-1,3))
        # Keep momentum only while the projected step is a descent direction.
        direction=moves/degree[:,None]-.92*velocity/.3
        if np.sum(direction*moves)<=0:
            direction=moves/degree[:,None]
        accepted=None
        for step in (.3,.15,.075,.03,.015):
            trial=fitted.copy()
            targets=coordinates_list(positions-step*direction)
            for v in rows:
                target=Vector(targets[v])
                hit=nearest_point(source.tree,target)[0]
                trial[v]=target if hit is None else hit
            if masks:
                disk_partners.fit_partners(trial,rim,masks,maps)
                trial=[points[v] if fixed[v] else p for v,p in enumerate(trial)]
            proposed=coordinates(trial)
            measured=measure(proposed)
            following,_,loss=measured
            aligned=np.asarray(initial[:,0]*following[:,0]+initial[:,1]*following[:,1]
                               +initial[:,2]*following[:,2],dtype=np.float64)
            if (loss<cost and bool(np.all(aligned>0.))
                    and not batch_face_checks.failures(
                        np.asarray(proposed[faces].reshape(-1,3),dtype=np.float32),
                        offsets,deadline)):
                accepted=trial,proposed,measured
                break
        if accepted is None:
            break
        fitted,proposed,current=accepted
        velocity=proposed-positions
        positions=proposed
    if all(p==q for p,q in zip(fitted,points,strict=True)):
        return None
    checked=verify(rim,fitted,list(layout.faces),[],masks,axes,False,[],source.area,source,deadline)
    return None if checked is None else checked[0]


def fit_bridges(n: int,points: list[Vector], faces: list[tuple[int,...]], labels: list[int],
                source: Surface, deadline: float | None) -> bool:
    """Split adjacent quads that cut across a bend between fixed material curves."""
    limit=surface_tolerance.get()*sqrt(source.area/len(faces))
    def distance(p: Vector) -> float:
        value=source.tree.find_nearest(p)[3]
        return float("inf") if value is None else value
    def gap(face: tuple[int,...]) -> float:
        polygon=[points[v] for v in face]
        return max(distance((polygon[i]+polygon[j]+polygon[k])/3)
                   for i,j,k in geometry_core.triangle_indices(polygon))
    before=len(faces)
    bad=reversals(Patch(n,tuple(map(xyz,points)),tuple(faces)),source,deadline)
    for i in range(before):
        check_deadline(deadline,'checking material spans')
        score=gap(faces[i])
        folded=min(faces[i])<n and not bad.isdisjoint(faces[i])
        if (not folded and score<=limit) or len(faces[i])!=4:
            continue
        if folded:
            score=max(limit,score)*1.02
        best=None
        v=len(points)
        for k in range(4):
            for j,face in enumerate(faces):
                if labels[i]!=labels[j] or i==j:
                    continue
                rim=quad_pair_rim(faces[i],face,k)
                if rim is None:
                    continue
                for t in (.5,.35,.65,.2,.8):
                    center=mix(points[rim[0]],points[rim[3]],t)
                    nearest=nearest_point(source.tree,center)[0]
                    if nearest is None:
                        continue
                    for weight in (1.,.5,0.):
                        p=mix(center,nearest,weight)
                        points.append(p)
                        for start in (0,1):
                            cells=[tuple(rim[(start+t+d)%6] for d in range(3))+(v,) for t in (0,2,4)]
                            if all(batch_face_checks.valid_polygon([points[u] for u in cell]) for cell in cells):
                                loss=max(distance(p),*map(gap,cells))
                                if loss<score:
                                    trial=faces.copy()
                                    trial[i],trial[j],extra=cells
                                    trial.append(extra)
                                    patch=Patch(n,tuple(map(xyz,points)),tuple(trial))
                                    remaining=reversals(patch,source,deadline)
                                    if not remaining<=bad or (folded and remaining==bad):
                                        continue
                                    if not triangles_clear(patch,deadline):
                                        continue
                                    score=loss
                                    best=j,p,cells,remaining
                        _=points.pop()
                    if score<=limit:
                        break
        if best is not None:
            j,p,cells,bad=best
            points.append(p)
            faces[i],faces[j],extra=cells
            faces.append(extra)
            labels.append(labels[i])
    return len(faces)>before


def improve_coverage(data: MeshData,rim: tuple[int,...],members: set[int],
                     candidate: tuple[Patch,tuple[int,...]],masks: tuple[int,...],
                     axes: tuple[int,...],source: Surface,gap: float,deadline: float | None
                     ) -> tuple[tuple[Patch,tuple[int,...]],float] | None:
    layout,labels=candidate
    points=list(map(Vector,layout.points))
    fitted=[p.copy() for p in points]
    faces=list(layout.faces)
    if not batch_transverse_rows.fit_coverage(fitted,faces,len(rim),source,deadline,
                                            preserve_cells=True):
        return None
    maps: tuple[tuple[int,...],...] | None = None
    for fraction in (1.,.75,.5,.25):
        positions=[mix(p,q,fraction) for p,q in zip(points,fitted,strict=True)]
        cells=faces.copy()
        invalid=[f for f in faces if not batch_face_checks.valid_polygon([positions[v] for v in f])]
        if invalid and len(invalid)<=4 and len(masks)<=1:
            # A few quads the fit folded may only need their shared edge rotated.
            nearby={i for i,f in enumerate(faces) if any(sum(v in bad for v in f)>=2 for bad in invalid)}
            if maps is None:
                maps=reflection_maps(layout,masks,MIRROR_DISTANCE,deadline) or ()
            def admit(trial: Patch) -> bool:
                return (source_repair.layout_clear(data,rim,members,trial,deadline)
                        and triangles_clear(trial,deadline))
            rotated=source_repair.rotate_material(
                Patch(len(rim),tuple((p.x,p.y,p.z) for p in positions),tuple(cells)),labels,
                maps[0] if maps else None,nearby,deadline,admit)
            if rotated is not None:
                cells=list(rotated.faces)
        checked=verify(len(rim),positions,cells,list(labels),masks,axes,False,[],
                       source.area,source,deadline)
        if checked is not None:
            distance=sampled_gap(checked[0],source,deadline)
            if distance<gap and source_repair.layout_clear(data,rim,members,checked[0],deadline):
                return checked,distance
    return None



def build_candidate(data: MeshData, rim: tuple[int,...], members: set[int], center: Vector, normal: Vector,
          slots: list[int], masks: tuple[int,...], axes: tuple[int,...], factor: float | None,
          spacing: int, relax: bool, deadline: float | None, try_neighbors: bool = True
          ) -> tuple[Patch,tuple[int,...]] | None:
    """Generated rows, stepped toward a Density request, as native build_candidate."""
    # Coarsening rates the generated seed's edge flow before moving its vertices.
    relax_seed=relax and (factor is not None or spacing<=1)
    try:
        result=build_rows(data,rim,members,center,normal,slots,masks,axes,factor,spacing,relax_seed,deadline)
    except CircleRetry:
        if factor is None or factor<=1. or len(set(slots))>1:
            raise
        target = len(members)*factor
        vertices = [*rim,*sorted({v for f in members for v in integer_list(data.corners(f))}-set(rim))]
        source = triangle_source(data,members,vertices)
        for seed_factor in (.98,.9,.8):
            try:
                seed = build_rows(data,rim,members,center,normal,slots,masks,axes,seed_factor,
                                  spacing,False,deadline)
            except CircleRetry:
                continue
            if seed is None:
                continue
            for count in (target,target*1.2):
                fitted = refine_generated_rows(seed[0],source,masks,axes,relax,count,deadline)
                if (fitted is not None and len(fitted.faces)>len(members)
                        and source_repair.layout_clear(data,rim,members,fitted,deadline)):
                    return fitted,(slots[0] if slots else 0,)*len(fitted.faces)
        raise
    reduction=1/spacing**2 if factor is None and spacing>1 else factor
    if result is None:
        return None
    mixed=len(set(slots))>1
    slot=slots[0] if slots else 0
    def enough_faces(target: float) -> float:
        return target/1.25 if project_rows.get() else target-len(rim)*.5
    def overshoots(count: int, factor: float) -> bool:
        return (try_neighbors and not fill_refinement.first_only.get() and factor<1.
                and count>1.5*len(members)*factor)
    seed=result[0]
    if (factor is not None and not mixed
            and (len(seed.faces)<enough_faces(len(members)*factor)
                 or (factor>1. and len(seed.faces)<=len(members))
                 or overshoots(len(seed.faces),factor))):
        vertices=sorted({v for f in members for v in integer_list(data.corners(f))})
        source=triangle_source(data,members,vertices)
        target=len(members)*factor
        layout=seed
        overshoot=overshoots(len(seed.faces),factor)
        # A layout far from the requested count may be the result of the
        # nominal rows folding. Compare nearby targets before refining it.
        if try_neighbors and (overshoot or len(layout.faces)<target*.5):
            try:
                baseline=sampled_gap(layout,source,deadline)
            except CalculationLimit:
                return result
            gap=baseline
            fractions=((.9,.8,1.15,1.25,1.4,1.6,1.75,2.) if overshoot
                       else (.9,.8,.7,.6,.5,1.15,1.4,1.75,2.))
            reduce=factor<1. and not project_rows.get()
            # The engine fits the reduced alternatives together within 55% of the remaining
            # time; this fallback fits them one after the other within the same window.
            now=monotonic()
            probe=None if deadline is None or not reduce else now+(deadline-now)*.55
            for fraction in fractions:
                try:
                    if reduce:
                        nearby=max(1.,rounded(target*fraction))/len(members)
                        trial=build_candidate(data,rim,members,center,normal,slots,masks,axes,
                                              nearby,spacing,relax,probe,False)
                    else:
                        trial=build_rows(data,rim,members,center,normal,slots,masks,axes,
                                         factor*fraction,spacing,relax_seed,deadline)
                except (CircleRetry,CalculationLimit):
                    trial=None
                if (trial is not None
                        and abs(len(trial[0].faces)-target)<abs(len(layout.faces)-target)):
                    try:
                        distance=sampled_gap(trial[0],source,deadline)
                    except CalculationLimit:
                        break
                    limit=surface_tolerance.get()*sqrt(source.area/len(trial[0].faces))
                    if distance<=gap+1e-6*baseline or overshoot and distance<=limit:
                        gap,layout=distance,trial[0]
                if (len(layout.faces)>=enough_faces(target)
                        and (not overshoot or len(layout.faces)<=1.25*target)):
                    break
        for _ in range(4):
            if (len(layout.faces)>=enough_faces(target)
                    and not (factor>1. and len(layout.faces)<=len(members))):
                break
            try:
                refined=refine_generated_rows(layout,source,masks,axes,relax,target,deadline)
            except (CircleRetry,CalculationLimit):
                break
            if refined is None or len(refined.faces)<=len(layout.faces):
                break
            layout=refined
        if len(layout.faces)!=len(seed.faces):
            try:
                if source_repair.layout_clear(data,rim,members,layout,deadline):
                    return layout,(slot,)*len(layout.faces)
            except CalculationLimit:
                pass
    if reduction is not None and reduction<1. and not mixed:
        layout=seed
        target=len(members)*reduction
        if len(layout.faces)>target+.5 and all(len(face)==4 for face in layout.faces):
            vertices=sorted({v for f in members for v in integer_list(data.corners(f))})
            try:
                source=triangle_source(data,members,vertices)
                outside=outside_for_rows(data,rim,members,deadline)
                seed_gap=sampled_gap(layout,source,deadline)
            except CalculationLimit:
                return result
            def rate(fill: Patch,stage: str,parent: Patch | None=None) -> Patch:
                area=density_error(fill,source.area/target)
                gap=seed_gap if parent is None else sampled_gap(fill,source,deadline)
                width=sqrt(source.area/len(fill.faces))
                blocked=gap>surface_tolerance.get()*width and gap>seed_gap
                flow=evaluate(fill,outside)
                score=fill_score.Rank.measured(float(blocked),target,len(fill.faces),flow.cost(),
                    gap/sqrt(source.area/len(members)),surface_tolerance.get()).adjusted(area).score()
                terms=score.terms+flow.terms()
                key=score.key
                if (interval:=row_interval.get()) is not None:
                    lo,hi=interval
                    ratio=len(fill.faces)/len(members)
                    terms+=(("lower",lo),("upper",hi),("ratio",ratio))
                    key=(key[0],max(0.,lo-ratio,ratio-hi),key[1])
                return fill.assessed(candidate_audit.assess(stage,fill.boundary,fill.points,fill.faces,
                    score.parameters,terms+(('raw_gap',gap),('width',width),('area_error',area)),
                    key,(fill.evidence,parent.evidence if parent is not None else None)))
            try:
                best=seed_score=rate(layout,'reduction seed')
            except CalculationLimit:
                return result
            midway=.5*(target+len(layout.faces))
            intermediate=(factor is not None and midway-target>=1. and
                          (row_interval.get() is None or relax and len(layout.faces)<=1.1*target))
            for wanted in (target,midway) if intermediate else (target,):
                try:
                    reduced=coarsen_rows(layout,source,slots,masks,axes,relax,wanted,deadline,True)
                    if reduced is None:
                        continue
                    rated=rate(reduced[0],'row reduction',seed_score)
                    if grid_interval.get() is not None:
                        try:
                            fit=balance_area(rated,source,masks,axes,deadline,.3,40)
                            if fit is not None:
                                other=rate(fit,'balanced reduction',rated)
                                assert other.evidence is not None and rated.evidence is not None
                                if other.evidence.score.key<rated.evidence.score.key:
                                    rated=other
                        except CircleRetry:
                            pass
                    assert rated.evidence is not None and best.evidence is not None
                    if (rated.evidence.score.key<best.evidence.score.key
                            and source_repair.layout_clear(data,rim,members,rated,deadline)):
                        best=rated
                except CalculationLimit:
                    break
            if len(best.faces)!=len(layout.faces) or not relax or relax_seed:
                return best,(slots[0] if slots else 0,)*len(best.faces)
    if relax and not relax_seed:
        try:
            return build_rows(data,rim,members,center,normal,slots,masks,axes,factor,spacing,
                              True,deadline) or result
        except (CalculationLimit,CircleRetry):
            pass
    return result


type Fill = tuple[Patch,tuple[int,...]]


def off_source(source: Surface, point: Vector, limit: float) -> bool:
    """Whether `point` lies at least `limit` from the source surface."""
    distance=source.tree.find_nearest(point)[3]
    return distance is None or distance>=limit


def transverse_rows(data: MeshData, rim: tuple[int,...], members: set[int], normal: Vector,
                    masks: tuple[int,...], axes: tuple[int,...], factor: float | None,
                    spacing: int, relax: bool, deadline: float | None,
                    inset: tuple[bool,int] | None=None) -> tuple[Patch,int] | None:
    """Harmonic contour rows over the disk, as native transverse_rows::build. A Density
    request (`factor`) asks for its face count; otherwise rows follow the rim spacing."""
    interior=sorted({v for f in members for v in integer_list(data.corners(f))}.difference(rim))
    order=[*rim,*interior]
    source=triangle_source(data,members,order)
    local={v:i for i,v in enumerate(order)}
    polygons=[tuple(local[v] for v in integer_list(data.corners(f))) for f in sorted(members)]
    n=len(rim)
    circumference=perimeter([data.point(v) for v in rim])
    target=(len(members)*factor if factor is not None else
            source.area/(spacing*circumference/n)**2)
    # Separation and coverage fitting can still move the first row.
    result=batch_transverse_rows.build(source,n,target,masks,axes,relax,deadline,cap,fit_rows,inset,
        clear=lambda layout:source_repair.layout_clear(data,rim,members,layout,deadline),
        join=exterior_join(data,rim,members,masks),corners=grid_corners,polygons=polygons,
        normal=normal,density=factor is not None)
    return result if result is None or follows_bends(result[0],source,deadline) else None


def patch_sizes(layout: Patch, fine_end: bool) -> tuple[float,float]:
    """Face area at the median and tail of covered area, as density_inset::size_percentiles."""
    offsets=np.asarray([0,*np.cumsum([len(f) for f in layout.faces])],dtype=np.int32)
    corners=np.asarray([v for f in layout.faces for v in f],dtype=np.int32)
    points=np.asarray(layout.points,dtype=np.float32)
    return batch_area.Area(points,offsets,corners).size_percentiles(points,fine_end)


def exterior_front(data: MeshData, rim: tuple[int,...], members: set[int], outside: Outside,
                   axes: tuple[int,...], wanted: int, source: Surface,
                   deadline: float | None) -> Patch | None:
    """Advance quads from the 3D rim, completing each exterior vertex's fan."""
    n=len(rim)
    counts=Counter(v for face in outside.faces for v in face if v>=0)
    fan=[counts[i] for i in range(n)]
    poles=4+2*n-sum(fan)
    if not 0<=poles<=2 or any(not 1<=value<=3 for value in fan):
        return None
    count=wanted+n//2+1
    def advance(front: list[int], left: list[int], cells: list[tuple[int,...]],
                remaining: int) -> list[tuple[int,...]] | None:
        while len(front)>4:
            try:
                index=front.index(left.index(1))
            except ValueError:
                return None
            if left[front[index-1]]==1:
                index-=1
            i=(index-1)%len(front)
            front=front[i:]+front[:i]
            a,b,c,d=front[:4]
            if left[a]<2:
                return None
            new=left[c]!=1
            if new:
                if len(left)>=count:
                    return None
                d=len(left)
                front[1]=d
                left.append(4)
            else:
                if left[d]<2:
                    return None
                del front[1:3]
            for v in (a,b,c,d):
                left[v]-=1
            cells.append((a,b,c,d))
            if new and remaining:
                check_deadline(deadline,'advancing exterior quads')
                left[d]=2
                result=advance(front,left.copy(),cells.copy(),remaining-1)
                if result is not None:
                    return result
                left[d]=3
        if not remaining and len(cells)+1==wanted and all(left[i]==1 for i in front):
            return [*cells,tuple(front)]
        return None

    border=[data.point(v) for v in rim]
    def span(i: int) -> float:
        return (border[i-1]-border[i]).length+(border[i]-border[(i+1)%n]).length
    starts=sorted((i for i,v in enumerate(fan) if v==3),key=span)
    for k in starts[:4]:
        left=[4-v for v in fan[k:]+fan[:k]]
        cells=advance(list(range(n)),left,[],poles)
        if cells is None:
            continue
        cells=[tuple((v+k)%n if v<n else v for v in cell) for cell in cells]
        neighbors=[set[int]() for _ in range(count)]
        for f in cells:
            for a,b in zip(f,f[1:]+f[:1]):
                neighbors[a].add(b)
                neighbors[b].add(a)
        diffusion=batch_diffusion.Context()
        movable=list(range(n,count))
        diffusion.extend([(0.,0.,0.)]*count,[(i,sorted(neighbors[i])) for i in movable])
        tolerance=max((p-border[0]).length for p in border)*1e-7
        moved=diffusion.solve_positions(movable,dict(enumerate(border)),tolerance,deadline)
        points=border.copy()
        for i in movable:
            hit=nearest_point(source.tree,moved[i])[0]
            if hit is None:
                break
            points.append(hit)
        if len(points)!=count:
            continue
        result=verify(n,points,cells,[],(),axes,True,[],source.area,source,deadline)
        if result is not None and source_repair.layout_clear(data,rim,members,result[0],deadline):
            return result[0]
    return None


def build_rows(data: MeshData, rim: tuple[int,...], members: set[int], center: Vector, normal: Vector,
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
    def transition() -> Fill | None:
        transitioned=transition_rows(data,rim,members,first,relax,deadline)
        if transitioned is not None:
            return transitioned,(slots[0] if slots else 0,)*len(transitioned.faces)
        return None
    def exact() -> Fill | None:
        corner,width,bends=grid_corners(first)
        partitions=[(corner,width),*((c,w) for _,c,w in grid_partitions(first,bends,deadline)[:8])]
        for corner,width in dict.fromkeys(partitions):
            for direction in (None,True,False):
                points=first.copy()
                polygons: list[tuple[int,...]]=[]
                _ = cap([(corner+i)%n for i in range(n)],points,polygons,width,along_rows=direction)
                # Unrelaxed, the cap keeps its blended points, and the gap below measures each
                # of them. One point off the source settles the trial before the checks.
                if not relax and any(off_source(source,p,1e-5) for p in points[n:]):
                    continue
                fitted=verify(n,points,polygons,[],masks,axes,relax,[],source.area,source,deadline)
                if fitted is None:
                    continue
                gap=sampled_gap(fitted[0],source,deadline)
                if gap<1e-5 and source_repair.layout_clear(data,rim,members,fitted[0],deadline):
                    return fitted[0],(slots[0] if slots else 0,)*len(polygons)
        return None
    if mixed:
        return material_sections(data,rim,members,slots,masks,axes,factor,spacing,relax,deadline)
    folded=not single_sheet(data,rim,frozenset(members),deadline)
    source=triangle_source(data,members,[*rim,*sorted(facts.vertices.difference(rim))])
    slot=slots[0] if slots else 0
    wanted=len(members)*(factor if factor is not None else 1/spacing**2)
    def sections() -> Fill | None:
        now=monotonic()
        stop=None if deadline is None else now+(deadline-now)*.15
        try:
            return fit_sections(data,rim,members,first,wanted,slot,masks,axes,relax,stop)
        except CalculationLimit:
            return None
    def transverse() -> Fill | None:
        fitted_rows=transverse_rows(data,rim,members,normal,masks,axes,factor,spacing,relax,
                                    deadline)
        if fitted_rows is None:
            return None
        layout=fitted_rows[0]
        target=(len(members)*factor if factor is not None else
                source.area/(spacing*circumference/n)**2)
        # A Density fill no further from the requested count than the source.
        if factor is None or abs(len(layout.faces)-target)<=max(abs(len(members)-target),n*.5):
            return layout,(slot,)*len(layout.faces)
        return None
    def ends() -> Fill | None:
        # Sample a terminal plane from the outer rim independently of its tessellation.
        def height(p: Vector) -> float:
            return (p-center).dot(normal)
        tip=max((height(data.point(v)) for v in sorted(facts.vertices)),key=abs)
        def at_tip(p: Vector) -> bool:
            return abs(height(p)-tip)<=depth*1e-5
        target=len(members)*factor if factor is not None else source.area/(spacing*circumference/n)**2
        if (target>65536 or (n//4)*(n//2-n//4)+n>65536 or not any(
                all(at_tip(data.point(v)) for v in integer_list(data.corners(f))) for f in members)):
            return None
        end: list[Vector]=[]
        for p in first:
            nearest=nearest_point(source.tree,p+normal*(tip-height(p)))[0]
            if nearest is None or not at_tip(nearest):
                return None
            end.append(nearest)
        return sweep(first,end,target,source,source,(slot,slot),masks,axes,relax,deadline)
    def lattice() -> Fill | None:
        return rim_front_rows(data,rim,members,first,normal,masks,axes,slot,relax,deadline)
    def front() -> Fill | None:
        layout=exterior_front(data,rim,members,outside,axes,round(wanted),source,deadline)
        return None if layout is None else (layout,(slot,)*len(layout.faces))
    def grid() -> Fill | None:
        # Adaptive coarseness asks the grid for fewer faces, as Density does.
        grid_factor=1/spacing**2 if factor is None and spacing>1 else factor
        return intrinsic_rows(data,rim,members,slots,masks,axes,grid_factor,relax,deadline)
    def radial() -> Fill | None:
        return radial_sections(data,rim,members,center,normal,slot,masks,axes,factor,spacing,relax,
                               deadline)
    def strip() -> Fill | None:
        layout=rim_strip(data,rim,members,axes,source,deadline,wanted if factor is not None else None)
        return None if layout is None else (layout,(slot,)*len(layout.faces))
    def inset() -> Fill | None:
        layout=inset_density_layout(data,rim,members,masks,axes,relax,wanted,deadline,
                                    center_pole=factor is not None)
        return layout,(slot,)*len(layout.faces)
    # Every generator that applies offers a fill, and the fills compete, ranked as
    # native build_rows ranks them. The engine runs them together; this fallback runs them
    # in preference order and keeps the best so far when time runs out.
    simple=factor is None and spacing==1 and not masks
    generators=[generate for generate,applies in (
        (transition,simple and depth<=circumference*1e-6),(exact,simple and depth>1e-5),
        (sections,folded and not project_rows.get() and factor is not None),
        (transverse,deep or folded),(ends,deep),
        (lattice,factor is not None and depth<=circumference*1e-6),
        (front,not masks and factor is not None and wanted<=192 and n<=96),(grid,True),(radial,True),
        (inset,(n//4)*(n//2-n//4)<=65536),(strip,not masks and folded and n<=STRIP_MAX_RIM)) if applies]
    outside=outside_for_rows(data,rim,members,deadline)
    # A Density fill whose median and tail face areas both move against the request is
    # refused when published, so it ranks after every fill that does not.
    fine_end=factor is not None and factor<1
    before=(batch_area.density_sizes(data,tuple(sorted(members)),{},fine_end)
            if factor is not None and factor!=1 else None)
    best: Fill | None=None
    best_rank: tuple[float,float,float,float] | None=None
    refused: CircleRetry | None=None
    for generate in generators:
        # Within the surface target, and for Density within its band without reversing it.
        if best_rank is not None and best_rank[:2]==(1.,0.) and best_rank[3]==0. and fill_refinement.finished():
            break
        try:
            fill=generate()
            if fill is None:
                continue
            layout=fill[0]
            width=sqrt(source.area/len(layout.faces))
            gap=sampled_gap(layout,source,deadline)
            excess=max(gap/(surface_tolerance.get()*width),1.)
            reversed_sizes=False
            outside_band=0.
            if factor is not None:
                sizes=patch_sizes(layout,fine_end)
                reversed_sizes=before is not None and density_policy.reversed_spacing(factor,before,sizes)
                target=source.area/wanted
                outside_band=max(0.,abs(log(sizes[0]/target))-log(1.3))
            prefix=excess,float(reversed_sizes),outside_band
            first_found=fill_refinement.first_only.get() and prefix==(1.,0.,0.)
            try:
                flow=None if first_found else evaluate(layout,outside)
            except CalculationLimit:
                flow=None
            normalized=gap/sqrt(source.area/len(members))
            parameters=candidate_audit.Parameters(surface_tolerance.get(),fill_score.surface_fit_weight.get(),
                                                  wanted if factor is not None else None)
            terms: candidate_audit.Terms=(('raw_gap',gap),('width',width),('gap',normalized),
                                          ('area_band',1.3),('area_miss',outside_band))
            if flow is None:
                stage='first found' if first_found else 'comparison timeout'
                cost=float('inf')
            else:
                stage='surface rows'
                extra=fill_score.density_cost(outside_band)
                surface=parameters.weight*normalized
                base=flow.cost()
                cost=base+surface+extra
                terms+=flow.terms()+(('base',base),('surface',surface),('extra',extra),('total',cost))
            rank=(excess,float(reversed_sizes),cost,outside_band)
            if flow is not None or candidate_audit.active.get() is not None:
                evidence=candidate_audit.assess(stage,layout.boundary,layout.points,layout.faces,
                    parameters,terms,prefix if first_found else rank,(layout.evidence,),fill[1])
                fill=layout.assessed(evidence),fill[1]
            if first_found:
                return fill
        except CircleRetry as reason:
            # The first refusal with a specific reason is reported if no fill is offered.
            if refused is None or not refused.reasons and reason.reasons:
                refused=reason
            continue
        except CalculationLimit:
            if best is not None:
                break
            raise
        if best_rank is None or rank_steps(rank)<rank_steps(best_rank):
            best,best_rank=fill,rank
    if best is None and factor is None and (n//4)*(n//2-n//4)<=65536:
        try:
            reduced,_=inset_counted(data,rim,members,True,0,masks,axes,relax,deadline,wanted,
                                    center_pole=False,reduce=True)
            if shape(reduced).worst<=125.:
                return reduced,(slot,)*len(reduced.faces)
        except CircleRetry:
            pass
    if best is None and refused is not None:
        raise refused
    return best


def prefer_grid(data: MeshData,rim: tuple[int,...],members: set[int],grid: Patch,rows: Patch,
                deadline: float | None) -> bool:
    outside=outside_for_rows(data,rim,members,deadline)
    vertices=sorted({v for f in members for v in integer_list(data.corners(f))})
    source=triangle_source(data,members,vertices)
    def rank(layout: Patch) -> tuple[float,float]:
        limit=surface_tolerance.get()*sqrt(source.area/len(layout.faces))
        gap=sampled_gap(layout,source,deadline)
        rated=evaluate(layout,outside).assess(layout,'adaptive rows',surface_tolerance.get(),
            None,gap/sqrt(source.area/len(members)),(max(1.,gap/limit),))
        assert rated.evidence is not None
        return rated.evidence.score.key[0],rated.evidence.score.key[1]
    return rank(grid)<rank(rows)


def rank_steps(rank: tuple[float,...]) -> tuple[float,...]:
    """Rank in steps of 1e-6, so float noise in the measures of geometrically equal fills
    cannot decide between them; those keep the generator order (native Offer::beats)."""
    return tuple(float(floor(x*1e6+.5)) if isfinite(x) else x for x in rank)


def transition_rows(data: MeshData,rim: tuple[int,...],members: set[int],border: list[Vector],
                    relax: bool,deadline: float | None) -> Patch | None:
    """Connect opposite sides with different station counts using width transitions."""
    n=len(rim)
    corners=[i for i in range(n) if (border[i]-border[i-1]).normalized().dot(
        (border[(i+1)%n]-border[i]).normalized())<.98]
    if len(corners)!=4:
        return None
    for i in range(4):
        a,b,c,d=corners[i:]+corners[:i]
        width,height,lower,other=(b-a)%n,(c-b)%n,(d-c)%n,(a-d)%n
        reductions=(width-lower)//2
        if height!=other or reductions<=0 or width!=lower+2*reductions or width<3*reductions:
            continue
        interior={v for f in members for v in integer_list(data.corners(f))}.difference(rim)
        source=triangle_source(data,members,[*rim,*sorted(interior)])
        for row in dict.fromkeys((height//2,(height-1)//2,0,height-1)):
            check_deadline(deadline)
            offsets=([(width-3)//2] if reductions==1 else
                     [j*(width-3)//(reductions-1) for j in range(reductions)])
            layout=template(width,height,tuple(Transition(row,-2,offset,3) for offset in offsets))
            positions=[*border,*(mix(mix(border[a],border[b],u),mix(border[d],border[c],u),v)
                                 for u,v in layout.uv[n:])]
            faces=[tuple((v+a)%n if v<n else v for v in face) for face in layout.faces]
            verified=verify(n,positions,faces,[],(),(),relax,[],source.area,source,deadline)
            if verified is not None and source_repair.layout_clear(data,rim,members,verified[0],deadline):
                return verified[0]
    return None


def rim_front_rows(data: MeshData, rim: tuple[int,...], members: set[int],
                         border: list[Vector], normal: Vector,
                         masks: tuple[int,...], axes: tuple[int,...], slot: int,
                         relax: bool, deadline: float | None) -> tuple[Patch,tuple[int,...]] | None:
    n=len(border)
    scale=(border[1]-border[0]).length_squared
    if scale<=0 or len(masks)>1:
        return None
    remaining: list[int]=[]
    for i,p in enumerate(border):
        u,v=p-border[i-1],border[(i+1)%n]-p
        if abs(u.length_squared-scale)>scale*2e-4:
            return None
        if abs(u.dot(v)-scale)<=scale*2e-4:
            remaining.append(2)
        elif abs(u.dot(v))<=scale*2e-4:
            remaining.append(1 if u.cross(v).dot(normal)>0 else 3)
        else:
            return None
    vertices=sorted({v for f in members for v in integer_list(data.corners(f))})
    source=triangle_source(data,members,vertices)
    layout=advance(border,remaining,deadline,lambda p:nearest_point(source.tree,p)[0])
    if layout is None:
        return None
    points,faces=layout.points,layout.cells
    def check() -> None:
        check_deadline(deadline,'pairing quad rows')
    if not disk_partners.fit_disk(n,points,faces,masks,MIRROR_DISTANCE,check):
        return None
    fitted=verify(n,points,faces,[slot]*len(faces),masks,axes,relax,[],source.area,source,deadline)
    return fitted if fitted is not None and source_repair.layout_clear(
        data,rim,members,fitted[0],deadline) else None


def inset_density_layout(data: MeshData,rim: tuple[int,...],members: set[int],masks: tuple[int,...],
                         axes: tuple[int,...],relax: bool,wanted: float,deadline: float | None,
                         *, center_pole: bool = True) -> Patch:
    def fit(layers: int) -> Patch:
        return inset_counted(data,rim,members,True,layers,masks,axes,relax,deadline,wanted,
                             center_pole=center_pole)[0]
    baseline=fit_inset_density(len(rim),wanted,fit)
    now=monotonic()
    stop=None if deadline is None else now+max(0.,deadline-now)*.25
    try:
        minimum=None if masks else minimum_partition(data,rim,members,baseline,axes,stop)
        if minimum is not None:
            return minimum
        if abs(len(baseline.faces)-wanted)>.5:
            alternative=fit_stepped_core(data,rim,members,masks,axes,wanted,stop)
            if alternative is not None:
                return alternative
    except (CircleRetry,CalculationLimit):
        pass
    return baseline


def outside_for_rows(data: MeshData,rim: tuple[int,...],members: set[int],
                     deadline: float | None) -> Outside:
    data.index()
    removed={e for f in members for e in integer_list(data.face_edges(f))
             if all(other in members for other in integer_list(data.edge_faces.at(e)))}
    interior={v for f in members for v in integer_list(data.corners(f))}-set(rim)
    graph=adaptive_input.Graph.from_data(data,rim,deadline).prepared(len(rim),members,removed,interior,{})
    return graph.boundary(tuple(range(len(rim))),deadline).outside


# Bound the quadratic arc table and the cubic search over two-row replacements.
STRIP_MAX_RIM=32


def rim_strip(data: MeshData, rim: tuple[int,...], members: set[int], axes: tuple[int,...],
              source: Surface, deadline: float | None, wanted: float | None=None) -> Patch | None:
    """Advance a strip across a 3D rim, keeping the cheapest continuation for each arc."""
    n=len(rim)
    points=[data.point(v) for v in rim]
    width=sqrt(source.area/(n//2))
    if width<=0:
        return None
    # A step consumes two edges from either end of the arc in total.
    # An odd arc needs only quads. An even arc needs one one-edge step.
    def price(face: tuple[int,...],coords: list[Vector]) -> float:
        polygon=[coords[v] for v in face]
        if not batch_face_checks.valid_polygon(polygon):
            return float('inf')
        cost=0.
        previous: Vector | None=None
        for i,j,k in geometry_core.triangle_indices(polygon):
            a,b,c=polygon[i],polygon[j],polygon[k]
            normal=(b-a).cross(c-a).normalized()
            if previous is not None and normal.dot(previous)<=0:
                return float('inf')
            previous=normal
            _,donor,_,gap=nearest_point(source.tree,(a+b+c)/3)
            if donor is None or gap is None or (alignment:=normal.dot(donor))<=0:
                return float('inf')
            cost+=2*(1-alignment)+gap/width
        shape_cost=0.
        for i,b in enumerate(polygon):
            u,v=b-polygon[i-1],polygon[(i+1)%len(face)]-b
            area=u.cross(v).length
            if not area:
                return float('inf')
            shape_cost=max(shape_cost,(u.length_squared+v.length_squared)/area)
        return cost+shape_cost
    costs={(i,1):0. for i in range(n)}
    steps: dict[tuple[int,int],tuple[tuple[int,...],tuple[int,int]]]={}
    for count in range(2,n):
        check_deadline(deadline,'fitting a strip across the rim')
        if n%2==0 and count%2==0:
            continue
        for i in range(n):
            for a,b in ((0,2),(1,1),(2,0),(0,1),(1,0)):
                if count<=a+b or (a+b==1 and count%2):
                    continue
                tail=(i+a)%n,count-a-b
                if tail not in costs:
                    continue
                face=tuple((i+j)%n for j in (*range(a+1),*range(count-b,count+1)))
                value=costs[tail]+price(face,points)
                if value<costs.get((i,count),float('inf')):
                    costs[i,count]=value
                    steps[i,count]=face,tail
    key=min(((i,n-1) for i in range(n)),key=lambda k:costs.get(k,float('inf')))
    faces: list[tuple[int,...]]=[]
    cuts=[key]
    while key in steps:
        face,key=steps[key]
        faces.append(face)
        cuts.append(key)
    if not faces:
        return None
    def checked(pts: list[Vector],cells: list[tuple[int,...]]) -> Patch | None:
        fitted=verify(n,pts,cells,[],(),axes,False,[],source.area,source,deadline)
        if fitted is None or not source_repair.layout_clear(data,rim,members,fitted[0],deadline):
            return None
        return fitted[0]
    if wanted is not None and wanted>len(faces)+.5:
        size=min(len(faces),round(wanted)-len(faces)+2)
        for length in range(size,2,-1):
            trials: list[tuple[float,int,list[Vector],list[tuple[int,...]]]]=[]
            for start in range(len(faces)-length+1):
                check_deadline(deadline,'dividing a surface strip')
                first,count=cuts[start]
                end,remain=cuts[start+length]
                left=(end-first)%n
                ring=[(first+j)%n for j in (*range(left+1),*range(left+remain,count+1))]
                for offset in (-2,-1,0):
                    pts=points.copy()
                    cells: list[tuple[int,...]]=[]
                    _=cap(ring[offset:]+ring[:offset],pts,cells,2,along_rows=True)
                    for v in range(n,len(pts)):
                        hit=nearest_point(source.tree,pts[v])[0]
                        if hit is not None:
                            pts[v]=hit
                    score=sum(price(f,pts) for f in cells)
                    if isfinite(score):
                        trials.append((score,start,pts,cells))
            for _,start,pts,cells in sorted(trials,key=lambda t:t[0]):
                result=checked(pts,faces[:start]+cells+faces[start+length:])
                if result is not None:
                    return result
    return checked(points,faces)


def follows_bends(layout: Patch,source: Surface,deadline: float | None) -> bool:
    return not reversals(layout,source,deadline)


def redistribute(placed: list[Vector],faces: tuple[tuple[int,...],...],bad: set[int],
                 source: Surface) -> None:
    """Reproject crowded first-row vertices after moving them toward their neighbors."""
    for v in sorted(bad):
        adjacent=[placed[u] for f in faces if v in f for u in f if u!=v]
        mean=sum(adjacent,Vector())/len(adjacent)
        hit=nearest_point(source.tree,mix(placed[v],mean,.5))[0]
        if hit is not None:
            placed[v]=hit


def reversals(layout: Patch,source: Surface,deadline: float | None) -> set[int]:
    """Check adjacent triangles at the rim, allowing creases supported by the source."""
    bad: set[int]=set()
    if source.planar_normal is not None:
        return bad
    n=layout.boundary
    edges: dict[tuple[int,int],tuple[Vector,Vector]]={}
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
                    edges[u,v]=normal,center
                # A nearest donor can switch sheets across an ordinary crease.
                elif normal.dot(pair[0])<-.924:
                    one=nearest_point(source.tree,center)[1]
                    two=nearest_point(source.tree,pair[1])[1]
                    if one is None or two is None:
                        continue
                    # On a tight curl the closest donor can be nearly edge-on.
                    # Its sign alone is unreliable near a tangent.
                    a_dot,b_dot=one.dot(normal),two.dot(pair[0])
                    if (one.dot(two)>.5 or
                            min(a_dot,b_dot)<-.25 and max(a_dot,b_dot)>.25):
                        bad.add(max(u,v))
    return bad


def rim_quad_unfolded(points: list[Vector],face: tuple[int,...],n: int,source: Surface) -> bool:
    """Rim-only quads cannot move during fitting. Check both halves against the local surface."""
    if len(face)!=4 or any(v>=n for v in face) or source.planar_normal is not None:
        return True
    polygon=[points[v] for v in face]
    sign=0.
    for i,j,k in geometry_core.triangle_indices(polygon):
        x,y,z=polygon[i],polygon[j],polygon[k]
        normal=nearest_point(source.tree,(x+y+z)/3)[1]
        if normal is not None:
            facing=(y-x).cross(z-x).dot(normal)
            if sign*facing<0:
                return False
            sign=facing
    return True


def minimum_partition(data: MeshData,rim: tuple[int,...],members: set[int],baseline: Patch,
                      axes: tuple[int,...],deadline: float | None) -> Patch | None:
    """Compare fixed-boundary edge rotations at the minimum quad count."""
    n=len(rim)
    if n!=len(baseline.points) or len(baseline.faces)+1!=n//2 or any(len(f)!=4 for f in baseline.faces):
        return None
    outside=outside_for_rows(data,rim,members,deadline)
    source=triangle_source(data,members,sorted({v for f in members for v in integer_list(data.corners(f))}))
    gap=sampled_gap(baseline,source,deadline)
    started=evaluate(baseline,outside)
    width=sqrt(source.area/len(members))
    baseline=started.assess(baseline,'minimum partition',surface_tolerance.get(),None,gap/width)
    assert baseline.evidence is not None
    cost=baseline.evidence.score.key[-1]
    points=list(map(Vector,baseline.points))
    best=baseline
    for _ in range(4):
        winner=best
        for edit in rotations(best,check=lambda:check_deadline(deadline,'ranking minimum partitions')):
            if not cells_sound(points,list(edit.quads),deadline):
                continue
            trial=apply(best,(edit,))
            if trial is None:
                continue
            flow=evaluate(trial,outside)
            trial=flow.assess(trial,'minimum partition',surface_tolerance.get(),None,
                              sampled_gap(trial,source,deadline)/width,parents=(best.evidence,))
            assert trial.evidence is not None
            value=trial.evidence.score.key[-1]
            if flow.exits<started.exits or value>=cost:
                continue
            fitted=verify(n,points,list(trial.faces),[],(),axes,False,[],source.area,source,deadline)
            if fitted is not None and sampled_gap(fitted[0],source,deadline)<=gap and (
                    source_repair.layout_clear(data,rim,members,fitted[0],deadline)):
                cost,winner=value,fitted[0].assessed(trial.evidence)
        if winner is best:
            break
        best=winner
    return None if best is baseline else best


type Cell = tuple[int,int]
type Face = tuple[int,...]


def stepped_core_template(width: int, height: int, cut: int) -> tuple[list[Cell],list[Face]]:
    cells = [((x,y),(x+1,y),(x+1,y+1),(x,y+1))
             for y in range(height) for x in range(width)
             if not (x in (0,width-1) and min(y,height-1-y)<cut)]
    edges: dict[tuple[Cell,Cell],tuple[Cell,Cell] | None] = {}
    for face in cells:
        for a,b in zip(face,face[1:]+face[:1]):
            edge=min(a,b),max(a,b)
            edges[edge]=None if edge in edges else (a,b)
    follow=dict(edge for edge in edges.values() if edge is not None)
    ring=[min(follow)]
    while follow[ring[-1]]!=ring[0]:
        ring.append(follow[ring[-1]])
    n=len(ring)
    ring.extend(sorted({v for f in cells for v in f}-set(ring)))
    ids={v:n+i for i,v in enumerate(ring)}
    faces: list[Face]=[(i,(i+1)%n,n+(i+1)%n,n+i) for i in range(n)]
    faces.extend(tuple(ids[v] for v in f) for f in cells)
    return ring,faces


def turn_collar(points: list[Vector], faces: list[Face], n: int, mirror: list[int],
                deadline: float | None) -> list[Face]:
    def edges(face: Face) -> list[tuple[int,int]]:
        return [(min(a,b),max(a,b)) for a,b in zip(face,face[1:]+face[:1])]
    def excess(cells: list[Face]) -> int:
        degree=Counter(v for edge in {e for f in cells for e in edges(f)} for v in edge)
        return sum(max(0,count-4) for v,count in degree.items() if v>=n)
    current=excess(faces)
    for i in range(n):
        if current==0:
            break
        check_deadline(deadline,'fitting the stepped core collar')
        j=(i+1)%n
        r,s=mirror[(i+1)%n],mirror[(j+1)%n]
        if len({i,j,r,s})!=4:
            continue
        a,b=faces[i],faces[j]
        shared=next((k for k,e in enumerate(edges(a)) if e in edges(b)),None)
        if shared is None:
            continue
        for first,second in batch_face_checks.quad_edge_rotations(a,b,shared):
            reflected=[tuple(mirror[v] for v in reversed(f)) for f in (first,second)]
            changed=[first,second,*reflected]
            if not cells_sound(points,changed,deadline):
                continue
            candidate=faces.copy()
            for row,face in zip((i,j,r,s),changed,strict=True):
                candidate[row]=face
            imbalance=excess(candidate)
            layout=Patch(n,tuple((p.x,p.y,p.z) for p in points),tuple(candidate))
            if imbalance<current and triangles_clear(layout,deadline):
                faces,current=candidate,imbalance
                break
    return faces


def fit_stepped_core(data: MeshData, rim: tuple[int,...], members: set[int], masks: tuple[int,...],
        axes: tuple[int,...], wanted: float, deadline: float | None) -> Patch | None:
    if len(masks)!=1 or masks[0] not in (1,2,4):
        return None
    n=len(rim)
    if n<12 or n%2 or not 0<wanted<=65536:
        return None
    target=round(wanted)
    size=next(((w,h,c) for w in range(3,n//4+1) for h in (n//2-w,)
               for c,remainder in (divmod(n+w*h-target,4),) if remainder==0 and 0<c<h//2),None)
    if size is None:
        return None
    width,height,cut=size
    base,_=manual_inset(data,rim,members,True,2,masks,axes,False,deadline)
    if len(base.points)<3*n:
        return None
    source=triangle_source(data,members,sorted({v for f in members
                                                    for v in integer_list(data.corners(f))}))
    stations,faces=stepped_core_template(width,height,cut)
    ids={v:i for i,v in enumerate(stations)}
    neighbors=[set[int]() for _ in stations]
    for f in faces[n:]:
        for a,b in zip(f,f[1:]+f[:1]):
            neighbors[a-n].add(b-n)
            neighbors[b-n].add(a-n)
    diffusion=batch_diffusion.Context()
    movable=list(range(n,len(stations)))
    diffusion.extend([(0.,0.,0.)]*len(stations),[(i,sorted(neighbors[i])) for i in movable])
    coords=[Vector(p) for p in base.points]
    axis=masks[0].bit_length()-1
    def reflected(p: Vector) -> Vector:
        q=p.copy()
        q[axis]=-q[axis]
        return q
    maps=reflection_maps(base,masks,MIRROR_DISTANCE,deadline)
    if maps is None:
        return None
    mate,=maps
    outside=outside_for_rows(data,rim,members,deadline)
    def partner(p: Cell, width_axis: bool) -> Cell:
        return (width-p[0],p[1]) if width_axis else (p[0],height-p[1])
    def projected(p: Vector) -> Vector:
        hit=nearest_point(source.tree,p)[0]
        return p if hit is None else hit
    tolerance=max((p-coords[0]).length for p in coords[:n])*1e-7
    best: tuple[tuple[float,float],Patch] | None=None
    for offset in range(n):
        check_deadline(deadline,'fitting stepped grid stations')
        ring_map=[(mate[(i+offset)%n]-offset)%n for i in range(n)]
        side=next((direction for direction in (True,False) if all(
            stations[ring_map[i]]==partner(p,direction) for i,p in enumerate(stations[:n]))),None)
        if side is None:
            continue
        mirror=ring_map+[n+ids[partner(p,side)] for p in stations]
        for fraction in (1.,1.5,1.75):
            order=[(i+offset)%n for i in range(n)]
            fixed={i:projected(mix(coords[n+j],coords[2*n+j],fraction))
                   for i,j in enumerate(order)}
            moved=diffusion.solve_positions(movable,fixed,tolerance,deadline)
            points=[coords[j] for j in order]+list(fixed.values())+[projected(moved[i]) for i in movable]
            for i in range(n,len(points)):
                j=mirror[i]
                if i<=j:
                    points[i]=(points[i]+reflected(points[j]))*.5
                    points[j]=reflected(points[i])
            if not cells_sound(points,faces,deadline):
                continue
            cells=turn_collar(points,faces,n,mirror,deadline)
            cells=[tuple((v+offset)%n if v<n else v for v in f) for f in cells]
            result=verify(n,coords[:n]+points[n:],cells,[],masks,axes,False,[],
                               source.area,source,deadline)
            if result is not None and source_repair.layout_clear(data,rim,members,result[0],deadline):
                gap=sampled_gap(result[0],source,deadline)
                layout=result[0]
                target=surface_tolerance.get()*sqrt(source.area/len(layout.faces))
                layout=evaluate(layout,outside).assess(layout,'stepped core',surface_tolerance.get(),None,
                    gap/sqrt(source.area/len(members)),(max(0.,gap-target),),parents=(base.evidence,))
                assert layout.evidence is not None
                cost=layout.evidence.score.key[-1]
                key=max(0.,gap-target),cost
                if best is None or key<best[0]:
                    best=key,layout
    return None if best is None else best[1]


def fit_inset_density(n: int,wanted: float,fit: Callable[[int],Patch]) -> Patch:
    largest_core=(n//4)*(n//2-n//4)
    if wanted>largest_core:
        layers=max(1,round((wanted-largest_core/2)/n))
        try:
            layout=fit(layers)
        except CircleRetry:
            pass
        else:
            # The fitted cap can occupy more of the requested faces than the
            # estimate. Correct the row count using the cap we actually built.
            count=len(layout.faces)
            corrected=max(0,layers+round((wanted-count)/n))
            if corrected!=layers:
                try:
                    other=fit(corrected)
                except (CircleRetry,CalculationLimit):
                    return layout
                if abs(len(other.faces)-wanted)<abs(count-wanted):
                    return other
            return layout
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


def refine_generated_rows(layout: Patch,source: Surface,masks: tuple[int,...],axes: tuple[int,...],
                          relax: bool,wanted: float,deadline: float | None) -> Patch | None:
    original=[Vector(p) for p in layout.points]
    polygons=layout.faces
    neighbors=[set[int]() for _ in original]
    for q in polygons:
        for a,b in zip(q,q[1:]+q[:1],strict=True):
            neighbors[a].add(b)
            neighbors[b].add(a)
    depth=[-1]*len(original)
    queue=deque(range(layout.boundary))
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
    projected: list[Vector]=[]
    for p in points[len(original):]:
        hit=nearest_point(source.tree,p)[0]
        if hit is None:
            return None
        projected.append(hit)
    baseline: float | None=None
    for fraction in ((1.,) if project_rows.get() else (1.,.5,.25,0.)):
        trial=[*original,*(mix(p,q,fraction) for p,q in
                           zip(points[len(original):],projected,strict=True))]
        checked=verify(layout.boundary,trial,faces.copy(),[],masks,axes,relax,[],
                       source.area,source,deadline)
        if checked is None:
            continue
        if fraction==1.:
            return checked[0]
        if baseline is None:
            baseline=sampled_gap(layout,source,deadline)
        if sampled_gap(checked[0],source,deadline)<=baseline*(1.+1e-6):
            return checked[0]
    return None


def coarsen_material(data: MeshData, faces: list[int], layout: Patch, slots: tuple[int,...],
                     target: float, deadline: float | None, masks: tuple[int,...] = (),
                     axes: tuple[int,...] = ()) -> tuple[Patch,tuple[int,...]] | None:
    """A generated material fill merged toward `target` faces, as native
    coarsen_generated_material: each face keeps its slot and material interfaces stay."""
    if any(len(face)!=4 for face in layout.faces):
        return None
    vertices=sorted({v for f in faces for v in integer_list(data.corners(f))})
    source=triangle_source(data,set(faces),vertices)
    try:
        return coarsen_rows(layout,source,list(slots),masks,axes,False,target,deadline,True)
    except CircleRetry:
        return None


def coarsen_rows(layout: Patch,source: Surface,slots: list[int],masks: tuple[int,...],
                 axes: tuple[int,...],relax: bool,wanted: float,deadline: float | None,
                 retain_partial: bool) -> tuple[Patch,tuple[int,...]] | None:
    n=layout.boundary
    points=[Vector(p) for p in layout.points]
    quads: list[tuple[int,...] | None]=list(layout.faces)
    alive=len(quads)
    remove=round(alive-wanted)
    if remove<1:
        return None
    # A quad disk with n rim edges has at least n/2-1 faces.
    target=alive-min(remove,max(0,alive-(max(n//2,2)-1)))
    # Merge spans are compared in steps of 1e-5 of the mean face area, so projection noise in
    # float32 positions cannot decide between geometrically equal merges; those fall through
    # to face order.
    unit=source.area/len(quads)*1e-5
    # With a slot per face, a vertex between two materials keeps its place.
    per_face=len(slots)==len(quads)
    material_edges=[False]*len(points)
    if per_face:
        primary: dict[int,int]={}
        for quad,slot in zip(quads,slots):
            for v in quad or ():
                material_edges[v]|=primary.setdefault(v,slot)!=slot
    def incident() -> list[list[int]]:
        rows: list[list[int]]=[[] for _ in points]
        for f,quad in enumerate(quads):
            for v in quad or ():
                rows[v].append(f)
        return rows
    ideal=[len(faces) if v<n else 4 for v,faces in enumerate(incident())]
    area=surface_area(source)
    history: list[tuple[list[tuple[int,Vector]],list[tuple[int,tuple[int,...]]]]]=[]
    def sound(faces: list[tuple[int,...]]) -> bool:
        return (cells_sound(points,faces,deadline)
                and all(rim_quad_unfolded(points,f,n,source) for f in faces))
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
        ranked: list[tuple[int,int,int,int]]=[]
        for f,quad in enumerate(quads):
            check_deadline(deadline,'stepping down source quads')
            if quad is None:
                continue
            for d in range(2):
                a,b,c,e=quad[d],quad[d+1],quad[d+2],quad[(d+3)%4]
                # Both ends on the fixed rim cannot merge; a side vertex keeps a face
                # on the rim and three inside.
                if (a<n and c<n or material_edges[a] or material_edges[c]
                        or any(len(faces[v])<(2 if v<n else 4) for v in (b,e))):
                    continue
                if len(connected[a]&connected[c])!=2 or len(face_sets[a]&face_sets[c])!=1:
                    continue
                kept=c if c<n else a
                after=(abs(len(faces[a])+len(faces[c])-2-ideal[kept])
                       +abs(len(faces[b])-1-ideal[b])+abs(len(faces[e])-1-ideal[e]))
                before=sum(abs(len(faces[v])-ideal[v]) for v in (a,c,b,e))
                p,q=points[a],points[c]
                dx,dy,dz=p.x-q.x,p.y-q.y,p.z-q.z
                ranked.append((after-before,floor((dx*dx+dy*dy+dz*dz)/unit+.5),f,d))
        ranked.sort()
        by_corners={tuple(sorted(quad)):f for f,quad in enumerate(quads) if quad is not None} if images else {}
        legal={(f,d) for _,_,f,d in ranked} if images else set[tuple[int,int]]()
        touched=[False]*len(points)
        start=alive
        for damage,_,f,d in ranked:
            # Only a whole grid has final valences across material seams.
            if alive==target or whole_grid.get() and damage>0 and alive<start:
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
            around: set[int] = set()
            edited: set[int] = set()
            removed: dict[int,int] = {}
            clear = True
            for g,_,keep,lose,_ in orbit:
                face = quads[g]
                if face is None or touched[keep] or touched[lose]:
                    clear = False
                    break
                changed = face_sets[keep] | face_sets[lose]
                neighborhood = {v for h in changed for v in corners_of(h)}
                if changed & edited or any(touched[v] for v in neighborhood):
                    clear = False
                    break
                edited.update(changed)
                around.update(neighborhood)
                for v in face:
                    if v in (keep,lose):
                        continue
                    removed[v] = removed.get(v,0)+1
                    if len(faces[v]) < removed[v]+(1 if v<n else 3):
                        clear = False
                        break
                if not clear:
                    break
            if not clear:
                continue
            if kept<n:
                place=points[kept]
            else:
                hit=nearest_point(source.tree,mix(points[a],points[c],.5))[0]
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
    if alive==len(layout.faces):
        return None
    # A Density request can keep a smaller step when the full reduction fails.
    while True:
        check_deadline(deadline,'checking the stepped-down surface')
        ids={v:v for v in range(n)}
        kept_points=points[:n]
        faces_out: list[tuple[int,...]]=[]
        labels: list[int]=[]
        for i,quad in enumerate(quads):
            if quad is None:
                continue
            labels.append(slots[i] if per_face else slots[0] if slots else 0)
            for v in quad:
                if v not in ids:
                    ids[v]=len(kept_points)
                    kept_points.append(points[v])
            faces_out.append(tuple(ids[v] for v in quad))
        fitted=verify(n,kept_points,faces_out,labels,masks,axes,relax,[],area,source,deadline)
        if fitted is not None:
            return fitted
        if len(history)<=1:
            return None
        saved,replaced=history.pop()
        for v,p in saved:
            points[v]=p
        for h,quad in replaced:
            quads[h]=quad



def single_sheet(data: MeshData,ring: tuple[int,...],members: frozenset[int],deadline: float | None) -> bool:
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


def cells_sound(points: list[Vector],faces: list[tuple[int,...]],deadline: float | None) -> bool:
    """`check_cells` for a few faces of a large layout, without packing every point."""
    local=sorted({v for face in faces for v in face})
    ids={v:i for i,v in enumerate(local)}
    return check_cells(np.asarray([points[v] for v in local],dtype=np.float32),
                       [tuple(ids[v] for v in face) for face in faces],deadline)


def preserves_sheet(points: list[Vector],faces: Iterable[tuple[int,...]],
                    source: Surface,deadline: float | None) -> bool:
    """Rows fitted to a planar source must keep consistent projected winding."""
    check_deadline(deadline,'checking surface-row orientation')
    axis=source.planar_normal
    if axis is None:
        return True
    normal=Vector(axis)
    sign=0.
    for face in faces:
        check_deadline(deadline,'checking surface-row orientation')
        polygon=[points[v] for v in face]
        for a,b,c in geometry_core.triangle_indices(polygon):
            projected=(polygon[b]-polygon[a]).cross(polygon[c]-polygon[a]).dot(normal)
            if projected==0. or sign*projected<0.:
                return False
            sign=1. if projected>0. else -1.
    return True


def verify(n: int,points: list[Vector],faces: list[tuple[int,...]],output_slots: list[int],
           masks: tuple[int,...],axes: tuple[int,...],relax: bool,fixed: list[int],area: float,
           source: Surface,deadline: float | None, *, required: bool=False) -> tuple[Patch,tuple[int,...]] | None:
    result=fit_rows(n,points,faces,output_slots,masks,axes,relax,fixed,area,source,deadline,required=required)
    if result is not None and not follows_bends(result[0],source,deadline):
        if required:
            raise CircleRetry(batch_face_checks.FITTED_FACE_FAILURE)
        return None
    return result


def fit_rows(n: int,points: list[Vector],faces: list[tuple[int,...]],output_slots: list[int],
           masks: tuple[int,...],axes: tuple[int,...],relax: bool,fixed: list[int],area: float,
           source: Surface,deadline: float | None, *, required: bool=False) -> tuple[Patch,tuple[int,...]] | None:
    def refuse(reason: str, kind: Reason = NO_REASON) -> None:
        if required:
            raise CircleRetry(reason,reasons=kind)
    def check() -> None:
        check_deadline(deadline,'matching the surface rows reflection')
    if not fixed:
        # The rim and faces fix each interior vertex's mirror partner: average the pairs.
        partners=disk_partners.disk_partners(n,points,faces,masks,MIRROR_DISTANCE,check)
        if isinstance(partners,tuple):
            points=points.copy()
            disk_partners.fit_partners(points,n,masks,partners)
    coords=np.asarray(points,dtype=np.float32)
    if not check_cells(coords,faces,deadline) or not all(rim_quad_unfolded(points,f,n,source) for f in faces):
        return refuse(batch_face_checks.FITTED_FACE_FAILURE)
    if not preserves_sheet(points,faces,source,deadline):
        return refuse('Seen against the flat source surface, triangles in this proposed fill have '
                      + 'zero area or face opposite ways.')
    layout=Patch(n,tuple(map(xyz,points)),tuple(faces))
    def admits(patch: Patch) -> bool:
        return all(not (min(patch.points[v][axis] for v in f)<-MIRROR_DISTANCE and
                        max(patch.points[v][axis] for v in f)>MIRROR_DISTANCE)
                   for f in patch.faces for axis in axes)
    def overlaps_mirror(axis: int) -> bool:
        # The reflected half duplicates any triangle lying on the seam.
        on_plane=np.abs(coords[:,axis])<=MIRROR_DISTANCE
        return not on_plane[:n].all() and any(
            all(on_plane[f[i]] for i in tri) for f in faces
            if sum(1 for v in f if v<n and on_plane[v])>=3
            for tri in geometry_core.triangle_indices([points[v] for v in f]))
    if not admits(layout) or any(map(overlaps_mirror,axes)):
        return refuse('A generated face crosses a protected mirror plane.',Reason.SEAM_CROSSING)
    if not triangles_clear(layout,deadline):
        return refuse('Two faces in the surface rows intersect.')
    placed=disk_partners.coordinates(points)
    if (disk_partners.generated_maps(n,placed,faces,masks,MIRROR_DISTANCE,check) is None
            and disk_partners.generated_maps(n,placed,faces,masks,0.,check) is None):
        return refuse('The surface rows do not match the enabled reflection.')
    if relax:
        try:
            fitted=physical_relax.smooth(layout,masks,deadline,tuple(fixed),
                                         source_surface=(source.points,source.triangles))
            if (admits(fitted) and preserves_sheet(list(map(Vector,fitted.points)),fitted.faces,
                                                 source,deadline)
                    and covers(fitted,area,source,deadline)):
                return fitted,tuple(output_slots)
        except CircleRetry:
            pass
    if prefer_closer_rows.get() and not covers(layout,area,source,deadline):
        return refuse("This row layout does not improve the surface fit.")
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

def sweep(outside: list[Vector], inside: list[Vector], target: float, band_source: Surface,
          full_source: Surface, slots: tuple[int,int], masks: tuple[int,...], axes: tuple[int,...],
          relax: bool, deadline: float | None) -> Fill | None:
    n=len(outside)
    core=(n//4)*(n//2-n//4)
    layers=max(1,round((target-core)/n))
    points=outside.copy()
    faces: list[tuple[int,...]]=[]
    for k in range(1,layers+1):
        check_deadline(deadline,'fitting rows between contours')
        for i,point in enumerate(inside):
            p=point if k==layers else nearest_point(band_source.tree,
                mix(outside[i],point,k/layers))[0]
            if p is None:
                return None
            points.append(p)
        for i in range(n):
            a=(k-1)*n+i
            b=(k-1)*n+(i+1)%n
            faces.append((a,b,b+n,a+n))
    seam=list(range(layers*n,(layers+1)*n))
    side_count=len(faces)
    _=cap(seam,points,faces)
    labels=[slots[0]]*side_count+[slots[1]]*(len(faces)-side_count)
    return verify(n,points,faces,labels,masks,axes,relax,seam,full_source.area,full_source,deadline)


def material_sections(data: MeshData,rim: tuple[int,...],members: set[int],slots: list[int],
                      masks: tuple[int,...],axes: tuple[int,...],factor: float | None,
                      spacing: int,relax: bool,deadline: float | None
                      ) -> tuple[Patch,tuple[int,...]] | None:
    ids=sorted(members)
    corners={f:integer_list(data.corners(f)) for f in ids}
    groups=[(side,loops[0] if len(loops)==1 else [])
            for side,loops in domain_loops(list(corners.values()),slots,deadline)]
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
    n=len(outside)
    core=(n//4)*(n//2-n//4)
    separated=any(abs((p-center).dot(normal))>1e-5*perimeter(outside) for p in outside)
    if n==len(inside) and (separated or factor is not None) and core+n<=65536 and target<=65536:
        # Match only the two required contours. Interior edge directions play no role.
        start=min(range(n),key=lambda i:(outside[0]-inside[i]).length_squared)
        order=min(([(start+step*i)%n for i in range(n)] for step in (1,-1)),key=lambda row:sum(
                       (outside[i]-inside[j]).length_squared for i,j in enumerate(row)))
        fitted=sweep(outside,[inside[j] for j in order],target,band_source,full_source,
                     (slots[side[0]],slots[end[0]]),masks,axes,relax,deadline)
        if fitted is not None:
            return fitted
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


def mirrored_border(points: list[Vector],axes: list[int],deadline: float | None) -> list[Vector]:
    """Border points made exact mirror images of their partners across each axis.

    Spokes project points from inside a curved surface to their nearest surface point,
    which is ill-conditioned: the last-bit differences between mirrored rim vertices
    would otherwise send mirrored spokes to different facets.
    """
    result=[p.copy() for p in points]
    if not axes:
        return result
    maps=disk_partners.rim_maps(disk_partners.coordinates(points),len(points),tuple(1<<k for k in axes),MIRROR_DISTANCE,
        lambda:check_deadline(deadline,'pairing inset borders'),rim_row=True)
    if maps is None:
        return result
    for axis,mapping in zip(axes,maps,strict=True):
        for i,j in enumerate(mapping):
            if j<i:
                continue
            p=result[i]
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
    # Opposite starts can describe equally good spans on a symmetric rim.
    return sorted(ranked,key=lambda row:(round(row[0]*1e6),row[1],row[2]))


def rounded(value: float) -> int:
    """Round half away from zero, as the engine's `f64::round` does."""
    return floor(value+.5) if value>=0 else -floor(.5-value)


def fit_sections(data: MeshData, rim: tuple[int,...], members: set[int], border: list[Vector],
                 wanted: float, slot: int, masks: tuple[int,...], axes: tuple[int,...], relax: bool,
                 deadline: float | None) -> tuple[Patch,tuple[int,...]] | None:
    """Place a fresh strip on connected 3D sections between opposite rim arcs.

    Mirrors native surface_grid::fit_sections: each grid column follows one planar section
    of the source from a point on the lower arc to the matching point on the upper arc.
    """
    n=len(border)
    _,_,bends=grid_corners(border)
    ranked=grid_partitions(border,bends,deadline)
    source=triangle_source(data,members,[*rim,*sorted(
        {v for f in members for v in integer_list(data.corners(f))}.difference(rim))])
    eps=perimeter(border)*1e-6
    for _,first,height in ranked[:6]:
        for start,w,h in ((first+height,n//2-height,height),(first,height,n//2-height)):
            check_deadline(deadline,'fitting sections between rim arcs')
            ring=[border[(start+i)%n] for i in range(n)]
            # The arcs run opposite ways around the ring; the second is sampled from 2w+h.
            direction=((ring[w]-ring[0])+(ring[w+h]-ring[2*w+h])).normalized()
            def sample(u: float, end: int, reverse: bool) -> Vector:
                k=u*w
                i=min(floor(k),w-1)
                def at(j: int) -> Vector:
                    return ring[(end-j)%n] if reverse else ring[(end+j)%n]
                return mix(at(i),at(i+1),k-i)
            rows=max(0,rounded((wanted-w*h)/n))
            count=w*h+rows*n
            if count>65536 or abs(count-wanted)>1.5*n:
                continue
            layout=template(w,h) if rows==0 else density_band.template(w,h,0,0,rows,uniform=True)
            profiles: dict[float,batch_meridian_rows.Profile | None]={}
            points=border.copy()
            for u,v in layout.uv[n:]:
                if u not in profiles:
                    a,b=sample(u,0,False),sample(u,2*w+h,True)
                    across=(b-a).normalized()
                    normal=direction-across*direction.dot(across)
                    profiles[u]=batch_meridian_rows.profile(source,a,b,normal,eps,deadline)
                section=profiles[u]
                if section is None:
                    break
                points.append(section.at(v))
            if len(points)!=len(layout.uv):
                continue
            faces=[tuple((v+start)%n if v<n else v for v in f) for f in layout.faces]
            fitted=verify(n,points,faces,[slot]*len(faces),masks,axes,relax,[],source.area,source,
                          deadline)
            if fitted is not None and source_repair.layout_clear(data,rim,members,fitted[0],deadline):
                return fitted
    return None


def odd_inset(data: MeshData,rim: tuple[int,...],members: set[int],loops: int,masks: tuple[int,...],
              axes: tuple[int,...],relax: bool,deadline: float | None,
              wanted: float | None = None) -> tuple[Patch,int,bool]:
    """An odd rim with Allow Tris, matching the engine.

    One rim vertex becomes the tip of the single triangle and the grid inset fills the
    even rim that remains. Sharper corners are tried first. On a three-edge rim the rest
    is one edge, so the triangle is the whole fill.
    """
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
    ears=sorted(range(n),key=lambda i:(-turn(i),i))
    def candidates() -> Iterable[tuple[int,tuple[int,int] | None]]:
        yield from ((k,None) for k in ears)
        if loops<=0 and not masks and n>3:
            for k in ears:
                core=border[:k]+border[k+1:]
                _,_,bends=grid_corners(core)
                yield from ((k,(c,w)) for _,c,w in grid_partitions(core,bends,deadline)[:8])
    outside=outside_for_rows(data,rim,members,deadline) if wanted is None else None
    placed: float | None=None
    first_exits=0
    trials=iter(candidates())
    while True:
        try:
            k,rectangular=next(trials)
            check_deadline(deadline,'fitting a grid inside an odd rim')
            points=list(border)
            faces: list[tuple[int,...]]=[]
            count=0
            parent=None
            if n>3:
                even=rim[:k]+rim[k+1:]
                if rectangular is not None:
                    core=[data.point(v) for v in even]
                    corner,width=rectangular
                    cells: list[tuple[int,...]]=[]
                    _ = cap([(corner+i)%len(core) for i in range(len(core))],core,cells,width)
                    for i in range(len(even),len(core)):
                        hit=nearest_point(source.tree,core[i])[0]
                        if hit is None:
                            raise CircleRetry('Could not place the rectangular core on the surface.')
                        core[i]=hit
                    inner=Patch(len(even),tuple((p.x,p.y,p.z) for p in core),tuple(cells))
                elif wanted is None:
                    inner,count=inset_counted(data,even,members,True,loops,masks,axes,relax,deadline)
                else:
                    inner=inset_density_layout(data,even,members,masks,axes,relax,max(1.,wanted-1.),deadline)
                parent=inner.evidence
                points.extend(Vector(p) for p in inner.points[n-1:])
                faces.extend(tuple(v if v<k else v+1 for v in face) for face in inner.faces)
            faces.append(((k-1)%n,k,(k+1)%n))
            result=verify(n,points,faces,[],masks,axes,False,[],size,source,deadline,required=True)
            assert result is not None
            if not source_repair.layout_clear(data,rim,members,result[0],deadline):
                raise CircleRetry('The replacement would cross an unselected face.')
            if outside is not None:
                layout=result[0] if parent is None else result[0].assessed(parent)
                flow=evaluate(layout,outside)
                if best is None:
                    best=0.,layout,count  # Keep a verified placement if sampling times out.
                gap=sampled_gap(layout,source,deadline)
                layout=flow.assess(layout,'inset placement',surface_tolerance.get(),wanted,
                                   gap/sqrt(source.area/len(members)),extra=1.5*interior_turn(layout))
                assert layout.evidence is not None
                cost=layout.evidence.score.key[0]
                if placed is None:
                    first_exits=flow.exits
                if flow.exits>=first_exits and (placed is None or cost<placed):
                    placed=cost
                    best=0.,layout,count
                continue
            miss=0. if wanted is None else abs(len(result[0].faces)-wanted)
            item=candidate_audit.assess("odd inset count",n,result[0].points,result[0].faces,
                candidate_audit.Parameters(surface_tolerance.get(),fill_score.surface_fit_weight.get(),wanted),
                (("count_error",miss),),(miss,),(parent,))
            placed_tip=result[0].assessed(item)
            if miss<=.5 or fill_refinement.first_only.get():
                return placed_tip,count,False
            deadline=fill_refinement.deadline(deadline)
            if best is None or miss<best[0]:
                best=miss,placed_tip,count
        except StopIteration:
            break
        except CalculationLimit:
            if best is None:
                raise
            limited=True
            break
        except CircleRetry as error:
            first=first or error
    if best is None and loops<0 and not masks and 3<n<=STRIP_MAX_RIM and not limited:
        strip=rim_strip(data,rim,members,axes,source,deadline)
        if strip is not None:
            return strip,0,False
    if best is not None:
        return best[1],best[2],limited
    raise first or CircleRetry('No odd-rim grid passed the checks on the original surface.')


def exterior_join(data: MeshData, rim: tuple[int,...], members: set[int], masks: tuple[int,...]
                  ) -> Callable[[Patch,float | None],Patch | None]:
    """Repair a generated fill's crossings with the kept exterior, as LayoutBoundary.join."""
    def join(layout: Patch, deadline: float | None) -> Patch | None:
        return source_repair.join_material(data,rim,members,layout,(0,)*len(layout.faces),masks,
                                           None,deadline)
    return join


def manual_inset(data: MeshData,rim: tuple[int,...],members: set[int],grid: bool,loops: int,
                 masks: tuple[int,...],axes: tuple[int,...],relax: bool,deadline: float | None,
                 allow_tris: bool=False, *, sector: bool=False, direct: bool=False) -> tuple[Patch,int]:
    if grid and allow_tris and len(rim)%2:
        layout,used,_=odd_inset(data,rim,members,loops,masks,axes,relax,deadline)
        return layout,used
    if not (direct or sector) and members and len(rim)>=4 and len(rim)%2==0:
        facts=batch_boundary.Facts.capture(data,members)
        if (len(facts.vertices)+len(members)==len(facts.edges)+1 and
                batch_boundary.ring_edges(data,list(rim),facts.boundary)==facts.boundary):
            if perimeter([data.point(v) for v in rim])>0:
                # With a mirror, an ordinary inset that already follows the source is kept;
                # whole-disk contours replace it only with a closer fit.
                incumbent: tuple[Patch,int] | None=None
                surface: Surface | None=None
                if masks:
                    interior=sorted(facts.vertices.difference(rim))
                    surface=triangle_source(data,members,[*rim,*interior])
                    now=monotonic()
                    probe=None if deadline is None else now+(deadline-now)*.2
                    try:
                        incumbent=inset_counted(data,rim,members,grid,loops,masks,axes,relax,
                                                probe,sweep=True)
                        if covers(incumbent[0],surface.area,surface,deadline):
                            return incumbent
                    except (CircleRetry,CalculationLimit):
                        incumbent=None
                # The rim's own normal orients any mirrored meridians.
                try:
                    fitted=transverse_rows(data,rim,members,Vector(),masks,axes,None,1,relax,
                                           deadline,(grid,loops))
                except CalculationLimit:
                    if incumbent is None:
                        raise
                    return incumbent
                except CircleRetry:
                    fitted=None
                if fitted is not None:
                    if incumbent is not None and surface is not None:
                        try:
                            if sampled_gap(fitted[0],surface,deadline)>=sampled_gap(incumbent[0],surface,deadline):
                                return incumbent
                        except (CircleRetry,CalculationLimit):
                            return incumbent
                    return fitted
                if incumbent is not None:
                    return incumbent
    try:
        return inset_counted(data,rim,members,grid,loops,masks,axes,relax,deadline,sweep=True)
    except CircleRetry as refusal:
        first=refusal
        if loops>0 and members:
            fitted=inset_cap_rows(data,rim,members,grid,loops,masks,axes,relax,deadline)
            if fitted is not None:
                return fitted,loops
        if not grid or loops>0 or len(rim)<4 or len(rim)%2 or not members:
            raise
        facts=batch_boundary.Facts.capture(data,members)
        if (len(facts.vertices)+len(members)!=len(facts.edges)+1 or
                batch_boundary.ring_edges(data,list(rim),facts.boundary)!=facts.boundary):
            raise
    border=[data.point(v) for v in rim]
    _,_,bends=grid_corners(border)
    partitions=grid_partitions(border,bends,deadline)
    if sector:
        # Compare the strongest corners with pairs of similarly turning rails.
        half=len(border)//2
        def imbalance(entry: tuple[float,int,int]) -> float:
            _,start,width=entry
            return abs(bends[start]-bends[(start+width)%half])
        partitions=list(dict.fromkeys(pair for group in zip(partitions,sorted(partitions,key=imbalance),strict=True)
                                      for pair in group))
        orders: tuple[list[tuple[float,int,int]],...]=(partitions,)
    else:
        half=len(border)//2
        turns=sorted(partitions,key=lambda row:-min(bends[row[1]],bends[(row[1]+row[2])%half]))
        orders=(turns,partitions)
    tried: set[tuple[int,int]]=set()
    closest=None
    best=float('inf')
    guide=None
    for order in orders:
        for _,corner,width in order:
            if (corner,width) in tried:
                continue
            tried.add((corner,width))
            candidate=None
            try:
                candidate=intrinsic_rows(data,rim,members,[],masks,axes,None,relax,deadline,
                                         fixed_corners=(corner,width))
                if candidate is None:
                    continue
                if sector:
                    return candidate[0],0
                if guide is None:
                    guide=triangle_source(data,members,[*rim,*sorted(facts.vertices.difference(rim))])
                layout=candidate[0]
                gap=sampled_gap(layout,guide,deadline)*sqrt(len(layout.faces)/guide.area)
                layout=layout.assessed(candidate_audit.assess('grid surface gap',layout.boundary,layout.points,
                    layout.faces,candidate_audit.Parameters(surface_tolerance.get(),fill_score.surface_fit_weight.get(),None),
                    (('gap',gap),('corner',corner),('columns',width)),(gap,),(layout.evidence,)))
            except CalculationLimit:
                if closest is not None:
                    return closest,0
                if candidate is not None:
                    return candidate[0],0
                raise
            if gap<=surface_tolerance.get():
                return layout,0
            if gap<best:
                closest=layout
                best=gap
            break
    if closest is not None:
        return closest,0
    # A mirror-plane refusal names its own remedy; keep it over the general report.
    if Reason.SEAM_CROSSING in first.reasons:
        raise first
    raise CircleRetry('No tested rectangular grid passed the checks on the original surface.')


def inset_cap_rows(data: MeshData,rim: tuple[int,...],members: set[int],grid: bool,loops: int,
                   masks: tuple[int,...],axes: tuple[int,...],relax: bool,
                   deadline: float | None) -> Patch | None:
    """Fit rings using the generated cap's local interior directions."""
    try:
        base,_=manual_inset(data,rim,members,grid,0,masks,axes,False,deadline)
    except CircleRetry:
        return None
    return add_cap_rows(data,rim,members,base,loops,masks,axes,relax,deadline)


def retarget_cap(data: MeshData,rim: tuple[int,...],members: set[int],base: Patch,target: float,
                 masks: tuple[int,...],axes: tuple[int,...],relax: bool,deadline: float | None) -> Patch:
    """An Inset Grid cap with rings added or quads merged toward `target` faces, or the cap
    itself (native `retarget_cap`)."""
    n=len(rim)
    count=len(base.faces)
    try:
        pinned=False
        if len(base.points)==n and count>1:
            vertices=sorted({v for f in members for v in integer_list(data.corners(f))})
            source=triangle_source(data,members,vertices)
            pinned=sampled_gap(base,source,deadline)>surface_tolerance.get()*sqrt(source.area/max(1.,target))
        if target>count or pinned:
            layers=max(int(pinned),rounded((target-count)/n))
            fitted=add_cap_rows(data,rim,members,base,layers,masks,axes,relax,deadline) if layers>0 else None
        elif target+.5<count and all(len(face)==4 for face in base.faces):
            vertices=sorted({v for f in members for v in integer_list(data.corners(f))})
            source=triangle_source(data,members,vertices)
            coarsened=coarsen_rows(base,source,[],masks,axes,relax,target,deadline,True)
            fitted=None if coarsened is None else coarsened[0]
        else:
            fitted=None
    except (CircleRetry,CalculationLimit):
        fitted=None
    return base if fitted is None else fitted


def add_cap_rows(data: MeshData,rim: tuple[int,...],members: set[int],base: Patch,loops: int,
                 masks: tuple[int,...],axes: tuple[int,...],relax: bool,
                 deadline: float | None) -> Patch | None:
    """Rings between the rim and a generated cap, along its local interior directions."""
    n=len(rim)
    if len(base.faces)+n*loops>65536:
        return None
    points=list(map(Vector,base.points))
    members_vertices={v for f in members for v in integer_list(data.corners(f))}
    source=triangle_source(data,members,sorted(members_vertices))
    centers: list[list[Vector]]=[[] for _ in points]
    for face in base.faces:
        center=sum((points[v] for v in face),Vector())/len(face)
        for v in face:
            centers[v].append(center)
    directions=[sum(row,Vector())/len(row) for row in centers]
    cells=[(start+i,start+(i+1)%n,start+n+(i+1)%n,start+n+i)
           for start in range(0,n*loops,n) for i in range(n)]
    faces=[*cells,*(tuple(v+n*loops for v in face) for face in base.faces)]
    best: Patch | None=None
    gap=float('inf')
    try:
        for redistribute in (False,True):
            if redistribute:
                # At a reentrant corner the mean can point outside one incident edge.
                # Aim down the inward bisector and redistribute the cap interior on the surface.
                for i,a in enumerate(points[:n]):
                    before=(a-points[(i-1)%n]).normalized()
                    after=(points[(i+1)%n]-a).normalized()
                    normal=nearest_point(source.tree,a)[1]
                    offset=directions[i]-a
                    if normal is not None and min(normal.cross(edge).dot(offset) for edge in (before,after))<=0:
                        directions[i]=a+normal.cross(before+after).normalized()*offset.length
                for i in range(n,len(points)):
                    hit=nearest_point(source.tree,mix(points[i],directions[i],.35))[0]
                    if hit is not None:
                        points[i]=hit
            for width in (.8,.5,.25,.125):
                for projection in (1.,) if project_rows.get() else (1.,.5,0.):
                    trial=points[:n]
                    for layer in range(1,loops+1):
                        for a,b in zip(points[:n],directions[:n],strict=True):
                            check_deadline(deadline,'fitting concentric rows')
                            p=mix(a,b,width*layer/loops)
                            hit=nearest_point(source.tree,p)[0] if projection else None
                            trial.append(mix(p,hit,projection) if hit is not None else p)
                    trial.extend(points[n:])
                    checked=verify(n,trial,faces.copy(),[],masks,axes,relax,[],
                                   source.area,source,deadline)
                    if checked is None or not source_repair.layout_clear(
                        data,rim,members,checked[0],deadline):
                        continue
                    distance=sampled_gap(checked[0],source,deadline)
                    if distance<=surface_tolerance.get()*sqrt(source.area/len(faces)):
                        return checked[0]
                    if distance<gap:
                        gap,best=distance,checked[0]
    except CalculationLimit:
        if best is None:
            raise
    return best


def spread_turns(layout: Patch,source: Surface,masks: tuple[int,...],axes: tuple[int,...],
                 deadline: float | None) -> Patch | None:
    """Distribute sharp turns on the guide using the area-weighted normal gradient."""
    points=[Vector(p) for p in layout.points]
    rim=layout.boundary
    maps=None
    passes=min(24,4096//len(layout.faces))
    for iteration in range(passes+1):
        moves=[Vector() for _ in points]
        sides: dict[tuple[int,int],tuple[tuple[int,...],Vector]]={}
        sharp=False
        for face in layout.faces:
            check_deadline(deadline,'checking surface grid turns')
            for tri in geometry_core.triangle_indices([points[i] for i in face]):
                ids=tuple(face[j] for j in tri)
                a,b,c=(points[j] for j in ids)
                normal=(b-a).cross(c-a).normalized()
                for u,v in zip(ids,(*ids[1:],ids[0]),strict=True):
                    key=min(u,v),max(u,v)
                    previous=sides.get(key)
                    sides[key]=ids,normal
                    if previous is None:
                        continue
                    other,n=previous
                    dot=normal.dot(n)
                    sharp|=dot<=0.
                    if dot>=.25:
                        continue
                    for vertices,p,q in ((ids,normal,n),(other,n,normal)):
                        tangent=(q-dot*p)*(.25-dot)
                        for i,j in enumerate(vertices):
                            edge=points[vertices[(i+1)%3]]-points[vertices[(i+2)%3]]
                            moves[j]+=edge.cross(tangent)
        if not sharp:
            if iteration==0:
                return None
            result=verify(rim,points,list(layout.faces),[],masks,axes,False,[],source.area,source,deadline)
            return None if result is None else result[0]
        if iteration==passes:
            break
        if maps is None:
            maps=reflection_maps(layout,masks,MIRROR_DISTANCE,deadline)
            if maps is None:
                return None
        for j in range(rim,len(points)):
            if moves[j].length_squared:
                hit=nearest_point(source.tree,points[j]+.12*moves[j])[0]
                if hit is None:
                    return None
                points[j]=hit
        if maps:
            disk_partners.fit_partners(points,rim,masks,maps)
            for mapping in maps:
                for j in mapping[:rim]:
                    points[j]=Vector(layout.points[j])
            points[:rim]=[Vector(p) for p in layout.points[:rim]]
    return None


def intrinsic_rows(data: MeshData,rim: tuple[int,...],members: set[int],slots: list[int],
                   masks: tuple[int,...],axes: tuple[int,...],factor: float | None,
                   relax: bool,deadline: float | None, *,
                   fixed_corners: tuple[int,int] | None=None) -> tuple[Patch,tuple[int,...]] | None:
    border=[data.point(v) for v in rim]
    corner,w,bends=grid_corners(border)
    n=len(rim)
    manual_core=w*(n//2-w)
    corners={f:integer_list(data.corners(f)) for f in sorted(members)}
    outside=outside_for_rows(data,rim,members,deadline)
    vertices=[*rim,*sorted({v for face in corners.values() for v in face}-set(rim))]
    source=triangle_source(data,corners,vertices)
    def rank_grid(layout: Patch,stage: str,jump: float=0.,physical: float=0.,
                  parent: Patch | None=None) -> tuple[tuple[float,float,float],Patch]:
        gap=sampled_gap(layout,source,deadline)
        flow=evaluate(layout,outside)
        score=fill_score.Rank.measured(0.,None if factor is None else factor*len(members),
            len(layout.faces),flow.cost(),gap/sqrt(source.area/len(members)),
            surface_tolerance.get()).adjusted(.5*jump+physical).score()
        terms=score.terms+flow.terms()+(('jump',jump),('area_error',physical))
        distance=0.
        if (bounds:=grid_interval.get()) is not None:
            lo,hi=bounds
            ratio=len(layout.faces)/len(members)
            distance=max(0.,lo-ratio,ratio-hi)
            terms+=(('lower',lo),('upper',hi),('ratio',ratio))
        key=(distance,score.key[1],score.key[2])
        evidence=candidate_audit.assess(stage,layout.boundary,layout.points,layout.faces,
            score.parameters,terms,key,(layout.evidence if parent is None else parent.evidence,))
        return key,layout.assessed(evidence)
    if fixed_corners is None and factor is not None:
        best_key=(float("inf"),)*3
        _,c,width=grid_partitions(border,bends,deadline)[0]
        best_grid=None
        for pair in dict.fromkeys(((corner,w),(c,width))):
            grid=None
            try:
                grid=intrinsic_rows(data,rim,members,slots,masks,axes,factor,relax,deadline,
                                    fixed_corners=pair)
                if grid is not None:
                    key,partition=rank_grid(grid[0],"grid partition")
                    if key<best_key:
                        best_key,best_grid=key,(partition,grid[1])
            except CalculationLimit:
                if best_grid is not None:
                    return best_grid
                if grid is not None:
                    # The fixed-corner search already scored and checked this layout.
                    return grid
                raise
        if whole_grid.get() and best_grid is not None:
            layout,labels=best_grid
            try:
                proposal=spread_turns(layout,source,masks,axes,deadline)
                if proposal is not None:
                    key,placed=rank_grid(proposal,'grid turn redistribution',parent=layout)
                    if key<best_key and source_repair.layout_clear(data,rim,members,placed,deadline):
                        return placed,labels
            except (CalculationLimit,CircleRetry):
                pass
        return best_grid
    if fixed_corners is not None:
        corner,w=fixed_corners
    h=n//2-w
    target=w*h if factor is None else len(members)*factor
    if target>65536 or w*h>65536:
        return None
    area=surface_area(source)
    best: tuple[Patch,tuple[int,...]] | None=None
    score=(float('inf'),)*3
    def offer(layout: Patch, parent: Patch | None=None) -> None:
        nonlocal best,score
        count=len(layout.faces)
        # A density request moves the face count toward its target; a layout on the
        # other side of the source count, or level with it, is no step in that direction.
        if factor is not None and target!=len(members) and (count-len(members))*(target-len(members))<=0:
            return
        jump=density_quality.measure(layout,area/target).transition
        physical=density_error(layout,area/target) if factor is not None else 0.
        rating,layout=rank_grid(layout,"surface grid",jump,physical,parent)
        if rating<score and source_repair.layout_clear(data,rim,members,layout,deadline):
            score=rating
            best=layout,(slots[0] if slots else 0,)*count
        # Compare a short projected redistribution before discarding a grid
        # whose initial placement, rather than connectivity, caused the skew.
        if (parent is None and whole_grid.get() and factor is not None and physical>log(1.25) and rating[0]==0.
                and abs(count-target)<.16*target):
            try:
                proposal=balance_area(layout,source,masks,axes,deadline,.2,min(15,4096//count))
                if proposal is not None:
                    offer(proposal,layout)
            except CircleRetry:
                pass
    try:
        if factor is not None:
            regular=max(0,round((target-manual_core)/n))
            for k in sorted({0,regular,max(0,regular-1),regular+1},key=lambda i:(abs(manual_core+i*n-target),i)):
                if manual_core+k*n<=65536:
                    try:
                        offer(inset(data,rim,members,True,k,masks,axes,relax,deadline))
                    except CircleRetry:
                        pass
        local={v:i for i,v in enumerate(vertices)}
        def at(i: int) -> int:
            return (corner+i)%n
        # Rows cross the grid from its lower rim arc to the opposite one, on the 3D surface.
        surface=SurfaceField.open([data.point(v) for v in vertices],
            [tuple(local[v] for v in face) for face in corners.values()],
            [at(i) for i in range(w+1)],[at(2*w+h-i) for i in range(w+1)],
            ([(at(n-j),j/h) for j in range(h+1)],[(at(w+j),j/h) for j in range(h+1)]),(),True,deadline)
        specs: list[tuple[float,int,int,int,bool,bool]]=[]
        specs.append((w*h-target,0,0,0,True,False))
        if factor is not None:
            for xp in range(min(3,w//2)+1):
                for yp in range(min(3,h//2)+1):
                    cw,ch=w+2*xp,h+2*yp
                    first=cw*ch+n+2*(xp+yp)
                    # A transition can follow regular rings. Delaying the
                    # extra rows keeps long paths intact near the rim.
                    if xp+yp and whole_grid.get():
                        late=max(2,round((target-first)/n)+1)
                        count=first+(late-1)*n
                        if count<=65536:
                            specs.append((count-target,xp,yp,late,True,True))
                    stride=2*(cw+ch)
                    near=max(0,round((target-first)/stride))+1
                    for k in range(max(1,near-1),near+2):
                        count=first+(k-1)*stride
                        if count<=65536:
                            specs.append((count-target,xp,yp,k,True,False))
            for xp in range(min(w//2,12)+1):
                for yp in range(min(h//2,12)+1):
                    for k,count in enumerate(density_band.counts(w,h,xp,yp),1):
                        if k>1:
                            specs.append((count-target,xp,yp,k,False,False))
                        if count>=target:
                            break
        specs.sort(key=lambda s:(abs(s[0]),s[1]+s[2],s[3]))
        chosen=specs[:8]
        if factor is not None and w*h<target and not any(k==0 for _,_,_,k,_,_ in chosen):
            chosen.append((w*h-target,0,0,0,True,False))
        for _,xp,yp,k,uniform,inner in chosen:
            layout=(density_band.template(w,h,xp,yp,k,uniform=uniform,inner_transition=inner) if k else template(w,h))
            points=border.copy()
            try:
                for u,v in layout.uv[n:]:
                    check_deadline(deadline,'placing inset rows on the source')
                    points.append(Vector(surface.place(u,v,deadline)))
            except CircleRetry:
                continue
            faces=[tuple((v+corner)%n if v<n else v for v in f) for f in layout.faces]
            fitted=verify(n,points,faces,[],masks,axes,relax,[],area,source,deadline)
            if fitted is not None:
                # The refined layout is offered first, so it wins a tie with its base.
                if not k and w*h<target:
                    refined=refine_generated_rows(fitted[0],source,masks,axes,relax,target,deadline)
                    if refined is not None:
                        offer(refined)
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


def fitted_stations(path: list[Vector], lengths: list[float], count: int,
                    deadline: float | None) -> list[float]:
    """Slide each row toward bends while keeping successive rows in order."""
    def point(t: float) -> Vector:
        i=max(1,bisect_left(lengths,t))
        return mix(path[i-1],path[i],(t-lengths[i-1])/max(lengths[i]-lengths[i-1],1e-30))
    def gap(a: float,b: float) -> float:
        pa,pb=point(a),point(b)
        chord=pb-pa
        squared=chord.length_squared
        if squared==0:
            return max(((v-pa).length_squared for v,t in zip(path,lengths) if a<t<b),default=0.)
        worst=0.
        for j in range(bisect_left(lengths,a),bisect_left(lengths,b)):
            u=max(0.,min(1.,(path[j]-pa).dot(chord)/squared))
            nearest=pa+chord*u
            worst=max(worst,(path[j]-nearest).length_squared)
        return worst
    last=lengths[-1]
    rows=[last*i/(count+1) for i in range(count+2)]
    rows[-1]=last
    for order in (range(1,count+1),range(count,0,-1)):
        for i in order:
            if i%64==1:
                check_deadline(deadline,'fitting concentric row spacing')
            a,t,b=rows[i-1:i+2]
            best=max(gap(a,t),gap(t,b))
            for q in lengths[1:-1]:
                if abs(q-last*i/(count+1))>.75*last/(count+1) or q<=a or q>=b:
                    continue
                error=max(gap(a,q),gap(q,b))
                if error+last*last*1e-12<best:
                    rows[i],best=q,error
    return rows[1:-1]


def cap_ring(border: list[Vector], pole: Vector, source: Surface, area: float,
             deadline: float | None) -> list[Vector] | None:
    def normal(point: Vector) -> Vector:
        check_deadline(deadline,'fitting concentric walls')
        value=nearest_point(source.tree,point)[1]
        assert value is not None
        return value
    cap=normal(pole)
    walls=[normal(mix(p,border[(i+1)%len(border)],.5)) for i,p in enumerate(border)]
    axis=max((walls[0].cross(w) for w in walls),key=lambda v:v.length_squared).normalized()
    slope=axis.dot(cap)
    if abs(slope)<.01 or any(abs(axis.dot(w))>.001 for w in walls):
        return None
    ring: list[Vector]=[]
    epsilon=sqrt(area)*1e-5
    for p in border:
        check_deadline(deadline,'locating the bottom of concentric walls')
        t=(pole-p).dot(cap)/slope
        q=p+axis*t
        distance=source.tree.find_nearest(q)[3]
        if abs(t)<=epsilon or distance is None or distance>epsilon:
            return None
        ring.append(q)
    return ring


def inset_counted(data: MeshData, rim: tuple[int,...], members: set[int], grid: bool, loops: int,
                  masks: tuple[int,...], axes: tuple[int,...], relax: bool, deadline: float | None,
                  target: float | None = None, *, center_pole: bool = True,
                  sweep: bool = False, reduce: bool = False) -> tuple[Patch,int]:
    """The fitted layout with the ring count it uses, which automatic Loops chooses."""
    # Only a target makes the core search below exhaustive, and so worth remembering. The
    # refusal holds for one surface tolerance: a looser one can admit a refused layout.
    key=((rim,frozenset(members),masks,axes,relax,loops,(-1 if prefer_closer_rows.get() else 1)*surface_tolerance.get(),center_pole)
         if grid and target is not None and loops>=0 and not reduce else None)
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
        hit=nearest_point(tree,sample)[0]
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
        for p in mirrored_border(points,mirror_axes,deadline):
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
    bottom=cap_ring(border,pole,source,size,deadline) if layers>0 and target is None else None
    origin=border[0]
    axis=sum(((a-origin).cross(b-origin) for a,b in zip(border,border[1:]+border[:1])),Vector()).normalized()
    curved=target is None and layers>0 and any(abs((Vector(p)-origin).dot(axis))>sqrt(size)*1e-5
                                                for p in coords)
    @cache
    def section_spokes() -> list[tuple[list[Vector],list[float]]]:
        if not axis.length_squared:
            return []
        sections: list[tuple[list[Vector],list[float]]]=[]
        for path,_ in spokes:
            check_deadline(deadline,'sampling concentric surface sections')
            section=[path[0]]
            for k in range(1,32):
                sample=mix(path[0],pole,k/32)
                hits=[hit for direction in (axis,-axis)
                      if (hit:=tree.ray_cast(sample,direction)[0]) is not None]
                if not hits:
                    return []
                section.append(min(hits,key=lambda p:(p-sample).length_squared))
            section.append(pole)
            ls=[0.]
            for a,b in zip(section,section[1:]):
                ls.append(ls[-1]+(a-b).length)
            sections.append((section,ls))
        return sections
    def attempt(layers: int, cap_border: list[Vector] | None,
                paths: list[tuple[list[Vector],list[float]]],fit_spacing: bool=False) -> Patch:
        points=border.copy()
        if layers*n+minimum_core>65536:
            raise CircleRetry('Requested inset rings exceed the 65536-cell construction budget.')
        stations=[fitted_stations(path,ls,layers,deadline) for path,ls in paths] if fit_spacing else []
        outer=list(range(n))
        faces: list[tuple[int,...]]=[]
        for step in range(1,layers+1):
            inner=list(range(len(points),len(points)+n))
            for j,(path,ls) in enumerate(paths):
                if cap_border is not None:
                    points.append(mix(border[j],cap_border[j],step/layers))
                    continue
                t=stations[j][step-1] if fit_spacing else ls[-1]*step/(2*layers if grid else layers+1)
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
            if cap_border is not None and axes and half>2:
                w=min(range(2,half,2),key=lambda w:abs(w-width))
                seam=seam_corners(border,axes,w)
                if seam:
                    width,corner=w,seam[0]
            def complete(c: int,w: int, along_rows: bool | None=None) -> Patch:
                check_deadline(deadline,'fitting grid corners on the source')
                if w*(half-w)+len(faces)>65536:
                    raise CircleRetry('Inset grid exceeds the 65536-cell construction budget.')
                pts,polygons=points.copy(),faces.copy()
                row=outer[c:]+outer[:c]
                # Later core vertices depend only on the rows, so the first
                # failed face can stop construction as well as projection.
                placed: set[int]=set()
                def check(cell: tuple[int,...]) -> None:
                    for v in cell:
                        if v>=start and v not in placed:
                            pts[v]=project(pts[v])
                            placed.add(v)
                    check_deadline(deadline,'checking for folded or collapsed faces')
                    polygon=[pts[v] for v in cell]
                    valid=(batch_face_checks.valid_polygon(polygon)
                           or batch_face_checks.valid_polygon(polygon[1:]+polygon[:1]))
                    if not valid:
                        raise CircleRetry(batch_face_checks.FITTED_FACE_FAILURE)
                _=cap(row,pts,polygons,w,along_rows=along_rows,check=check)
                result=fit_rows(n,pts,polygons,[],masks,axes,relax,[],size,source,deadline,required=True)
                assert result is not None
                bad=reversals(result[0],source,deadline)
                if not bad:
                    return result[0]
                if min(bad)>=n:
                    reprojected=list(map(Vector,result[0].points))
                    redistribute(reprojected,result[0].faces,bad,source)
                    adjusted=verify(n,reprojected,list(result[0].faces),[],masks,axes,False,[],size,source,deadline)
                    if adjusted is not None:
                        return adjusted[0]
                if reduce:
                    reduced=coarsen_rows(result[0],source,[],masks,axes,False,n//2-1,deadline,True)
                    if reduced is not None:
                        return reduced[0]
                raise CircleRetry(batch_face_checks.FITTED_FACE_FAILURE)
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
                preferred=fit(corner,width)
                if target is not None and (condition:=shape(preferred).worst)>125.:
                    for direction in (True,False):
                        try:
                            other=fit(corner,width,direction)
                            score=shape(other).worst
                            if (score<=condition and sampled_gap(other,source,deadline)
                                    <sampled_gap(preferred,source,deadline)):
                                preferred,condition=other,score
                        except CircleRetry:
                            continue
                        except CalculationLimit:
                            break
                return preferred
            except CircleRetry as refusal:
                for c in seam_corners(points[:n],axes,width):
                    if c!=corner:
                        try:
                            return fit(c,width)
                        except CircleRetry:
                            pass
                if target is None and not sweep:
                    raise
                reason=(str(refusal),refusal.reasons.value)
                wanted=target if target is not None else width*(half-width)+len(faces)
                widths=(w for w in range(1,half//2+1) if w*(half-w)+len(faces)<=65536)
                for w in sorted(widths,key=lambda w:abs(w*(half-w)+len(faces)-wanted)):
                    seam=set(seam_corners(points[:n],axes,w)) if target is None else set[int]()
                    for c in sorted(range(half),key=lambda c:(c not in seam,-(bends[c]+bends[(c+w)%half]))):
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
    def fit(count: int) -> Patch:
        if count and bottom is not None:
            try:
                return attempt(count,bottom,spokes)
            except CircleRetry:
                pass
        if count and curved:
            best: Patch | None=None
            closest=(float('inf'),float('inf'))
            outside=outside_for_rows(data,rim,members,deadline)
            fitted=((section_spokes(),True),(spokes,True))
            uniform=(spokes,False)
            def straight(path: list[Vector]) -> bool:
                chord=path[-1]-path[0]
                return all((p-path[0]).cross(chord).length<=.02*chord.length_squared for p in path)
            uniform_first=not grid and all(straight(path) for path,_ in spokes)
            trials=(uniform,*fitted) if uniform_first else (*fitted,uniform)
            for index,(paths,follow) in enumerate(trials):
                if not paths:
                    continue
                try:
                    candidate=attempt(count,None,paths,follow)
                    distance=sampled_gap(candidate,source,deadline)
                    limit=surface_tolerance.get()*sqrt(size/len(candidate.faces))
                    if fill_refinement.first_only.get() and distance<=limit:
                        item=candidate_audit.assess("first inset",candidate.boundary,candidate.points,
                            candidate.faces,candidate_audit.Parameters(surface_tolerance.get(),
                            fill_score.surface_fit_weight.get(),None),(("raw_gap",distance),("limit",limit)),
                            (0.,0.),(candidate.evidence,))
                        return candidate.assessed(item)
                    candidate=evaluate(candidate,outside).assess(candidate,'inset spokes',surface_tolerance.get(),
                        None,distance/sqrt(size/len(members)),(max(1.,distance/limit),),expected=0 if grid else len(rim))
                    assert candidate.evidence is not None
                    rank=max(1.,distance/limit),candidate.evidence.score.key[-1]
                    if rank<closest:
                        closest,best=rank,candidate
                except CircleRetry:
                    if index==len(trials)-1 and best is None:
                        raise
                except CalculationLimit:
                    if best is None:
                        raise
                    break
            if best is not None:
                return best
        return attempt(count,None,spokes)
    try:
        return fit(layers),layers
    except CircleRetry:
        if loops>=0:
            raise
        # The ring count was the planner's own estimate. A refusal of that layout leaves
        # every smaller count open, down to the grid or fan with no rings.
        for fewer in range(layers-1,-1,-1):
            try:
                return fit(fewer),fewer
            except CircleRetry:
                continue
        raise
