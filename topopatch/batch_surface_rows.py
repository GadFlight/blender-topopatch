# SPDX-License-Identifier: CC0-1.0
"""Physical surface rows for the Python backend, matching native surface_rows."""
from contextlib import contextmanager, suppress
from dataclasses import dataclass, replace
from contextvars import ContextVar
from . import candidate_audit
from time import monotonic
from collections.abc import Callable, Iterable, Generator, Sequence
from .surface_nearest import aligned_gap, nearest_normal, nearest_point, polygon_tree
from .analysis_engine import current_engine,using_native
from bisect import bisect_left
from collections import Counter, deque
from functools import cache
from itertools import pairwise
from math import exp, floor, inf, isfinite, log, sqrt, tau
from typing import Self
import numpy as np
from mathutils import Vector
from . import geometry_core, batch_surface_bridge, batch_patch, batch_boundary, batch_face_checks, physical_relax
from . import density_band, fill_rating, fill_refinement, source_repair
from . import batch_diffusion, disk_partners
from . import batch_meridian_rows, batch_transverse_rows, density_policy, fill_score
from .batch_meridian_rows import mix
from .fill_rating import folded as folds
from .fill_settings import AUTOMATIC, Loops
from .row_mesh import Ground, centroid_above, ground
from .surface_field import SideStation, SurfaceField
from .adaptive_topology import (GuideMesh, Outside, Patch, Point, Transition, evaluate, template,
                                Geometry, SlottedLayout)
from .quad_search import apply, rotations, shape
from .batch_face_checks import check_cells
from .batch_arrays import integer_list
from .batch_data import InsetKey, InsetProposal, MeshData, Surface, replaced_with
from .candidate_symmetry import reflection_maps
from .geometry_core import CalculationLimit, NO_REASON, CircleRetry, Reason, check_deadline
from .layout_checks import Fitting, GapLimit, Inset, InsetRequest, Refusal, Scoring
from .material_plan import Domain, domain_loops
from .patch_intersections import triangles_clear
from .surface import (STANDARD_TOLERANCE as STANDARD_TOLERANCE, allow_folds, exact_gap,
                      project_rows, covers as covers, surface_gap as surface_gap,
                      surface_area, surface_tolerance as surface_tolerance,
                      triangle_source as triangle_source)
from .symmetry import MIRROR_DISTANCE, reflected
from .material_contours import quad_pair_rim
from .batch_transverse_rows import PlacedRows, RimCorners, RimGrids, RowFill, RowInset
from .clipped_grid import advance
from .surface_folds import ON_SOURCE, GuidedFaces, fold_corners, reversals, unfold


whole_grid: ContextVar[bool]=ContextVar("whole_grid",default=False)
grid_interval: ContextVar[density_policy.DensityBounds | None]=ContextVar("grid_interval",default=None)
row_interval: ContextVar[density_policy.DensityBounds | None]=ContextVar("row_interval",default=None)


def density_error(layout: Patch,target_area: float) -> float:
    points = [Vector(p) for p in layout.points]
    sizes = [geometry_core.area([points[v] for v in face]) for face in layout.faces]
    total = sum(sizes)
    return sum(size*abs(log(size/target_area)) for size in sizes if size>0)/total if total else 0.


@contextmanager
def surface_fit(target: float, weight: float | None = None,
                folds: bool | None = None, exact: bool | None = None,
                fan: bool | None = None, stretch: bool | None = None) -> Generator[None]:
    """Set the Surface Fit Target, its weight, the fold allowance, exact gap measurement,
    whether the user asked for an Inset's central fan and whether polishing minimizes stretch
    for the enclosed work."""
    requested=target if weight is not None else candidate_audit.requested_target.get() or surface_tolerance.get()
    # Tighter retry targets keep the weight and fold allowance of the enclosing operation.
    if weight is None:
        weight = fill_score.surface_fit_weight.get()
    if folds is None:
        folds = allow_folds.get()
    if exact is None:
        exact = exact_gap.get()
    if fan is None:
        fan = fill_score.fan_requested.get()
    if stretch is None:
        stretch = physical_relax.least_stretch.get()
    engine=current_engine() if using_native() else None
    previous=None if engine is None else engine.set_surface_fit(target,weight,folds,exact,fan,stretch)
    request=candidate_audit.requested_target.set(requested)
    token=surface_tolerance.set(target)
    weight_token=fill_score.surface_fit_weight.set(weight)
    folds_token=allow_folds.set(folds)
    exact_token=exact_gap.set(exact)
    fan_token=fill_score.fan_requested.set(fan)
    stretch_token=physical_relax.least_stretch.set(stretch)
    try:
        yield
    finally:
        physical_relax.least_stretch.reset(stretch_token)
        fill_score.fan_requested.reset(fan_token)
        exact_gap.reset(exact_token)
        allow_folds.reset(folds_token)
        fill_score.surface_fit_weight.reset(weight_token)
        surface_tolerance.reset(token)
        candidate_audit.requested_target.reset(request)
        if engine is not None and previous is not None:
            _=engine.set_surface_fit(previous.target,previous.weight,previous.allow_folds,
                                     previous.exact_gap,previous.fan_requested,previous.least_stretch)


def xyz(p: Vector) -> Point:
    return p.x,p.y,p.z


def perimeter(row: list[Vector]) -> float:
    return sum((p-row[i-1]).length for i,p in enumerate(row))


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

# Depth, relative to the rim's length, within which a patch or layout counts as lying on
# its plane or source (native `row_source::PLANAR`).
PLANAR=1e-6



@dataclass(frozen=True,slots=True)
class OddInset:
    """An odd-rim inset, and whether the search ran out of time (native
    `surface_rows::OddInset`)."""
    inset: Inset
    limited: bool


@dataclass(frozen=True,slots=True)
class CoverageFit:
    """A fill fitted closer to its source, with its surface gap."""
    fill: SlottedLayout
    gap: float


@dataclass(frozen=True,slots=True)
class DensityMiss:
    """How a fill's face areas miss the target area: the area-weighted mean log ratio and the
    area-weighted mean absolute log ratio."""
    bias: float
    spread: float


@dataclass(frozen=True,slots=True)
class Balanced:
    """A density-balanced fill, its score and how its face areas miss the target."""
    fill: SlottedLayout
    rank: fill_score.Rank
    miss: DensityMiss

@dataclass(frozen=True,order=True,slots=True)
class CoverageOrder:
    """How a coverage improvement ranks, compared in field order: folding, then the gap."""
    folded: bool
    gap: float


def build(data: MeshData, rim: tuple[int,...], members: set[int], center: Vector, normal: Vector,
          slots: list[int], masks: tuple[int,...], axes: tuple[int,...], factor: float | None,
          spacing: int, deadline: float | None, *, target_area: float | None = None) -> SlottedLayout | None:
    try:
        initial=build_candidate(data,rim,members,center,normal,slots,masks,axes,factor,spacing,
                                deadline)
    except CircleRetry as error:
        refused=batch_face_checks.summarize(error,batch_face_checks.ROWS_FACE_FAILURE)
        if refused is error:
            raise
        raise refused from error
    if initial is None:
        return None
    vertices=sorted({v for f in members for v in integer_list(data.corners(f))})
    source=triangle_source(data,members,vertices)
    def folding(layout: Patch, stop: float | None) -> bool:
        return not unfolded(layout,source,stop,len(layout.points))
    try:
        closest=surface_gap(initial.layout,source,deadline)
        order=CoverageOrder(folding(initial.layout,deadline),closest)
    except CalculationLimit:
        return initial
    width=sqrt(source.area/len(initial.layout.faces))
    # Finishing refuses a fold its repair cannot clear, so one that does not fold beats one
    # that does, then the smaller gap wins; a folding best keeps the search going.
    target=low=surface_tolerance.get()
    high=order.gap/width
    best=initial
    if (high>low*.5 and factor is not None and not project_rows.get()
            and len(set(slots))<=1
            and not single_sheet(data,rim,frozenset(members),deadline)):
        now=monotonic()
        probe=None if deadline is None else now+(deadline-now)*.25
        try:
            for ratio in (.4,.48,.2):
                with surface_fit(low*ratio):
                    improved=improve_coverage(data,rim,members,best,masks,axes,source,order.gap,probe)
                if (improved is not None and
                        (found:=CoverageOrder(folding(improved.fill.layout,probe),improved.gap))<order):
                    best,order=improved.fill,found
                    high=order.gap/width
                if high<=low*.5:
                    break
        except CalculationLimit:
            pass
    if high<=low and not order.folded:
        if (target_area is not None and factor is not None and not project_rows.get() and len(set(slots))<=1
                and not fill_refinement.first_only.get()):
            def alternate(value: float, stop: float | None) -> SlottedLayout | None:
                # The whole row construction at the nearby count.
                return build(data,rim,members,center,normal,slots,masks,axes,value,spacing,stop)
            return balance_density(data,rim,members,best,source,masks,axes,factor,
                                   target_area,alternate,deadline)
        return best
    stop=None if deadline is None else (deadline+monotonic())*.5
    # For an adequate shallow result the existing construction may already have the requested
    # density and pole. Compare whole-disk mirrored contours when the first fit misses.
    if masks and len(set(slots))<=1:
        try:
            if single_sheet(data,rim,frozenset(members),stop):
                fitted=transverse_rows(data,rim,members,normal,masks,axes,factor,spacing,stop)
                if fitted is not None:
                    found=CoverageOrder(folding(fitted.fill,stop),surface_gap(fitted.fill,source,stop))
                    if found<order:
                        best=SlottedLayout(fitted.fill,(slots[0] if slots else 0,)*len(fitted.fill.faces))
                        order=found
                if order.gap<=low*width and not order.folded:
                    return best
        except CircleRetry:
            pass
        except CalculationLimit:
            return best
    token=prefer_closer_rows.set(True)
    try:
        for _ in range(6):
            with surface_fit(target):
                try:
                    candidate=build_candidate(data,rim,members,center,normal,slots,masks,axes,
                                              factor,spacing,stop)
                except CircleRetry:
                    candidate=None
            if candidate is None:
                low=target
            else:
                found=CoverageOrder(folding(candidate.layout,stop),surface_gap(candidate.layout,source,stop))
                if found<order:
                    best,order=candidate,found
                high=target
            if high-low<=.01*high or order.gap<=surface_tolerance.get()*width and not order.folded:
                break
            target=(low+high)*.5
    except CalculationLimit:
        pass
    finally:
        prefer_closer_rows.reset(token)
    return best


def balance_density(data: MeshData, rim: tuple[int,...], members: set[int],
                    initial: SlottedLayout, source: Surface,
                    masks: tuple[int,...], axes: tuple[int,...], factor: float, target_area: float,
                    alternate: Callable[[float,float | None],SlottedLayout | None],
                    deadline: float | None) -> SlottedLayout:
    """Compare area redistribution and a nearby count on the same physical surface, in the
    engine's order: balance the completed fill, then a nearby count if its mean size is off."""
    def measure(layout: Patch) -> DensityMiss:
        points=np.asarray(layout.points,dtype=np.float64)[np.asarray(layout.faces,dtype=np.int32)]
        areas=face_areas(points)
        errors=np.log(areas/target_area)
        return DensityMiss(float(np.average(errors,weights=areas)),
                           float(np.average(np.abs(errors),weights=areas)))

    def rated(candidate: SlottedLayout,values: DensityMiss,parent: Patch) -> Balanced:
        layout,labels=candidate.layout,candidate.slots
        found=fill_rating.rated(source,layout,outside,request,deadline)
        assessed=found.assessed(layout,"density balance",(parent.evidence,),labels,
            candidate_audit.terms(target_area=target_area,area_ratio=exp(-values.bias),
                                  area_deviation=exp(values.spread)))
        return Balanced(SlottedLayout(assessed,labels),found.rank,values)

    def balanced(candidate: SlottedLayout, share: float) -> Balanced | None:
        layout,labels=candidate.layout,candidate.slots
        fitted=balance_area(layout,source,masks,axes,deadline,share)
        if (fitted is not None and covers(fitted,source.area,source,deadline)
                and source_repair.layout_clear(data,rim,members,fitted,deadline)):
            return rated(SlottedLayout(fitted,labels),measure(fitted),layout)
        return None

    if any(len(face)!=4 for face in initial.layout.faces):
        return initial
    start=measure(initial.layout)
    if start.spread<=log(1.25) or (abs(start.bias)<=log(1.1) and start.spread<=log(1.25*1.1)):
        return initial
    request=fill_score.Request.density(factor*len(members))
    try:
        outside=source_repair.outside(data,rim,members,deadline)
        original=rated(initial,start,initial.layout)
        best=balanced(original.fill,.78)
        measured=start if best is None else best.miss
        relative=exp(-measured.bias)
        if .95<=factor<=1.05 and abs(measured.bias)>log(1.08):
            nearby=factor/sqrt(max(.9,min(1.1,relative)))
            if abs(nearby-factor)*len(members)>=1.:
                # A timed-out or refused attempt leaves the balanced fill eligible.
                try:
                    candidate=alternate(nearby,None if deadline is None else (deadline+monotonic())*.5)
                    other=None if candidate is None else balanced(candidate,.7)
                except (CircleRetry,CalculationLimit):
                    other=None
                if other is not None and (best is None or other.rank<best.rank):
                    best=other
    except (CircleRetry,CalculationLimit):
        return initial
    return best.fill if best is not None and best.rank<original.rank else original.fill


def face_areas(points: np.ndarray[tuple[int,int,int],np.dtype[np.float64]]
               ) -> np.ndarray[tuple[int],np.dtype[np.float64]]:
    """The area of each face of corner `points`, half the length of its Newell normal."""
    local=points-points[:,:1]
    normals=np.asarray(np.sum(np.cross(local,np.roll(local,-1,axis=1)),axis=1),dtype=np.float64)
    return np.asarray(np.linalg.norm(normals,axis=1)*.5,dtype=np.float64)


type Rows = np.ndarray[tuple[int,int],np.dtype[np.float64]]


@dataclass(frozen=True,slots=True)
class CornerAreas:
    """A quad fill's face normals, each corner's signed parallelogram area relative to the
    mean face, and the area-balancing cost of those areas."""
    normals: Rows
    areas: Rows
    cost: float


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
    def measure(placed: Rows) -> CornerAreas:
        normals=normals_of(placed)
        norms=lengths(normals)
        mean=float(np.cumsum(norms).item(-1))*.5/len(faces)
        corners=placed[faces]
        sides=np.roll(corners,-1,axis=1)-corners
        turns=np.cross(sides,-np.roll(sides,1,axis=1))
        areas=np.asarray(np.sum(turns*normals[:,None,:],axis=2)/(norms[:,None]*mean),dtype=np.float64)
        positive=np.maximum(areas,.01)
        return CornerAreas(normals,areas,float(np.sum(areas*np.log(positive)))/(4*len(faces)))
    positions=coordinates(points)
    current=measure(positions)
    initial=current.normals
    fitted=points
    started=monotonic()
    stop=None if deadline is None else started+(deadline-started)*share
    velocity=np.zeros((len(points),3),dtype=np.float64)
    for _ in range(passes):
        if fitted is not points and stop is not None and monotonic()>=stop:
            break
        check_deadline(deadline,'balancing surface row areas')
        normals,areas,cost=current.normals,current.areas,current.cost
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
                hit=nearest_point(source.tree,target).location
                trial[v]=target if hit is None else hit
            if masks:
                disk_partners.fit_partners(trial,rim,masks,maps)
                trial=[points[v] if fixed[v] else p for v,p in enumerate(trial)]
            proposed=coordinates(trial)
            measured=measure(proposed)
            following,loss=measured.normals,measured.cost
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
    checked=verify(rim,fitted,list(layout.faces),[],masks,axes,[],source.area,source,deadline)
    return None if checked is None else checked.layout


def fit_bridges(n: int,points: list[Vector], faces: list[tuple[int,...]], labels: list[int],
                source: Surface, deadline: float | None) -> bool:
    """Split adjacent quads that cut across a bend between fixed material curves."""
    limit=surface_tolerance.get()*sqrt(source.area/len(faces))
    def distance(p: Vector) -> float:
        value=nearest_point(source.tree,p).distance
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
                    nearest=nearest_point(source.tree,center).location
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
                     candidate: SlottedLayout,masks: tuple[int,...],
                     axes: tuple[int,...],source: Surface,gap: float,deadline: float | None
                     ) -> CoverageFit | None:
    layout,labels=candidate.layout,candidate.slots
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
        checked=verify(len(rim),positions,cells,list(labels),masks,axes,[],
                       source.area,source,deadline)
        if checked is not None:
            distance=surface_gap(checked.layout,source,deadline)
            if distance<gap and source_repair.layout_clear(data,rim,members,checked.layout,deadline):
                return CoverageFit(checked,distance)
    return None



@dataclass(frozen=True,slots=True)
class TopUp:
    """Compares fills made toward one requested face count by their score (native `TopUp`)."""
    data: MeshData
    rim: tuple[int,...]
    members: set[int]
    slot: int
    masks: tuple[int,...]
    axes: tuple[int,...]
    source: Surface
    outside: Outside
    request: fill_score.Request
    deadline: float | None

    @classmethod
    def of(cls, data: MeshData, rim: tuple[int,...], members: set[int], slot: int, masks: tuple[int,...],
           axes: tuple[int,...], target: float, deadline: float | None) -> 'TopUp':
        source=triangle_source(data,members,sorted({v for f in members for v in integer_list(data.corners(f))}))
        request=fill_score.Request.density(target)
        if (interval:=row_interval.get()) is not None:
            request=replace(request,range=interval.counts(len(members)))
        return cls(data,rim,members,slot,masks,axes,source,
                   source_repair.outside(data,rim,members,deadline),request,deadline)

    def rate(self, fill: Patch, stage: str) -> Patch:
        return fill_rating.rated(self.source,fill,self.outside,self.request,self.deadline).assessed(fill,stage)

    def better(self, best: Patch, fill: Patch, stage: str) -> Patch | None:
        """`fill` rated, with its folds repaired where they can be, if it beats `best` and stays
        clear of the faces around it."""
        rating=fill_rating.rated(self.source,fill,self.outside,self.request,self.deadline)
        fill=rating.assessed(fill,stage)
        if rating.rank.fit.folded:
            repaired=unfolded_rows(self.data,self.rim,self.members,
                                   SlottedLayout(fill,(self.slot,)*len(fill.faces)),self.masks,self.axes,
                                   self.source,self.deadline)
            if repaired is not None:
                fill=self.rate(repaired.layout,'fold repaired')
        assert fill.evidence is not None and best.evidence is not None
        clear=(fill.evidence.score.key<best.evidence.score.key
               and source_repair.layout_clear(self.data,self.rim,self.members,fill,self.deadline))
        return fill if clear else None


def build_candidate(data: MeshData, rim: tuple[int,...], members: set[int], center: Vector, normal: Vector,
          slots: list[int], masks: tuple[int,...], axes: tuple[int,...], factor: float | None,
          spacing: int, deadline: float | None, try_neighbors: bool = True) -> SlottedLayout | None:
    """Generated rows, stepped toward a Density request, as native build_candidate."""
    try:
        result=build_rows(data,rim,members,center,normal,slots,masks,axes,factor,spacing,deadline,
                          try_neighbors)
    except CircleRetry:
        if factor is None or len(set(slots))>1:
            raise
        target = len(members)*factor
        vertices = [*rim,*sorted({v for f in members for v in integer_list(data.corners(f))}-set(rim))]
        source = triangle_source(data,members,vertices)
        slot = slots[0] if slots else 0
        # Callers comparing nearby counts or closer rows already hold a fill of their own.
        fallback = try_neighbors and not prefer_closer_rows.get()
        kept: SlottedLayout | None = None
        for fraction in (.75,.5,.35):
            try:
                seed = build_rows(data,rim,members,center,normal,slots,masks,axes,factor*fraction,
                                  spacing,deadline)
            except CircleRetry:
                continue
            except CalculationLimit:
                if kept is None:
                    raise
                return kept
            if seed is None:
                continue
            for count in (target,target*1.2):
                try:
                    fitted = refine_generated_rows(seed.layout,source,masks,axes,count,deadline)
                    if (fitted is not None and len(fitted.faces)>len(seed.layout.faces)
                            and source_repair.layout_clear(data,rim,members,fitted,deadline)):
                        return SlottedLayout(fitted,(slot,)*len(fitted.faces))
                except CircleRetry:
                    pass
                except CalculationLimit:
                    if not fallback:
                        raise
                    return kept or seed
            if fallback and kept is None:
                # A finished fill with fewer faces than asked for beats a refusal.
                kept = seed
        if kept is None:
            raise
        return kept
    if result is None:
        return None
    mixed=len(set(slots))>1
    slot=slots[0] if slots else 0
    def enough_faces(target: float) -> float:
        return target/1.25 if project_rows.get() else target-len(rim)*.5
    def overshoots(count: int, factor: float) -> bool:
        return (try_neighbors and not fill_refinement.first_only.get()
                and count>1.5*len(members)*factor)
    seed=result.layout
    if (factor is not None and not mixed
            and (len(seed.faces)<enough_faces(len(members)*factor)
                 or overshoots(len(seed.faces),factor))):
        target=len(members)*factor
        overshoot=overshoots(len(seed.faces),factor)
        try:
            contest=TopUp.of(data,rim,members,slot,masks,axes,target,deadline)
            best=contest.rate(seed,'density seed')
        except CalculationLimit:
            return result
        # A layout far from the requested count may be the result of the
        # nominal rows folding. Compare nearby targets before refining it.
        if try_neighbors and (overshoot or len(best.faces)<target*.5):
            # The Rust helper fits eight overshooting neighbors together. This fallback fits them one
            # after the other, so it tries the nearest three and leaves time for the other fills.
            fractions=((.9,.8,1.15) if overshoot
                       else (.9,.8,.7,.6,.5,1.15,1.4,1.75,2.))
            reduce=not project_rows.get()
            # The engine fits the reduced alternatives together within 55% of the remaining
            # time; this fallback fits them one after the other within the same window.
            now=monotonic()
            probe=None if deadline is None or not reduce else now+(deadline-now)*.55
            # A reduced alternative asks for a whole face count. Fractions that round to the
            # same count make the same request, so each count is fitted once.
            nearby=(dict.fromkeys(max(1.,rounded(target*fraction))/len(members) for fraction in fractions)
                    if reduce else [factor*fraction for fraction in fractions])
            for near in nearby:
                try:
                    trial=(build_candidate(data,rim,members,center,normal,slots,masks,axes,near,spacing,
                                           probe,False) if reduce else
                           build_rows(data,rim,members,center,normal,slots,masks,axes,near,spacing,
                                      deadline))
                except (CircleRetry,CalculationLimit):
                    trial=None
                if trial is not None:
                    try:
                        best=contest.better(best,trial.layout,'density neighbor') or best
                    except CalculationLimit:
                        break
                if (len(best.faces)>=enough_faces(target)
                        and (not overshoot or len(best.faces)<=1.25*target)):
                    break
        # Rows added step by step toward the target. Each step competes with the ones before.
        grown=best
        for _ in range(4):
            if len(grown.faces)>=enough_faces(target):
                break
            try:
                refined=refine_generated_rows(grown,contest.source,masks,axes,target,deadline)
                if refined is None or len(refined.faces)<=len(grown.faces):
                    break
                grown=refined
                best=contest.better(best,grown,'density top-up') or best
            except (CircleRetry,CalculationLimit):
                break
        seed=best
        result=SlottedLayout(best,(slot,)*len(best.faces))
    if (factor is not None or spacing>1) and not mixed:
        layout=seed
        source=triangle_source(data,members,sorted({v for f in members for v in integer_list(data.corners(f))}))
        # The merges to try, coarsest first. Coarseness only makes more candidates, those of the
        # milder settings included: shape and flow decide, not how many faces a fill has.
        goals=([merged_cells(source.area/source.unit**2,len(rim),step) for step in range(spacing,1,-1)]
               if factor is None else [len(members)*factor])
        target=goals[0]
        if len(layout.faces)>target+.5 and all(len(face)==4 for face in layout.faces):
            try:
                outside=source_repair.outside(data,rim,members,deadline)
            except CalculationLimit:
                return result
            asked=(fill_score.Request.coarseness(spacing,source.unit) if factor is None else
                   fill_score.Request.density(target))
            if (interval:=row_interval.get()) is not None:
                asked=replace(asked,range=interval.counts(len(members)))
            def rate(fill: Patch,stage: str,parent: Patch | None=None) -> Patch:
                rating=fill_rating.rated(source,fill,outside,asked,deadline)
                return rating.assessed(fill,stage,() if parent is None else (parent.evidence,))
            try:
                best=seed_score=rate(layout,'reduction seed')
            except CalculationLimit:
                return result
            midway=.5*(target+len(layout.faces))
            intermediate=(factor is not None and midway-target>=1. and row_interval.get() is None)
            for wanted in (target,midway) if intermediate else goals:
                try:
                    reduced=coarsen_rows(layout,source,slots,masks,axes,wanted,deadline)
                    if reduced is None:
                        continue
                    rated=rate(reduced.layout,'row reduction',seed_score)
                    try:
                        fit=balance_area(rated,source,masks,axes,deadline,.3,40)
                        if fit is not None:
                            other=rate(fit,'balanced reduction',rated)
                            assert other.evidence is not None and rated.evidence is not None
                            if other.evidence.score.key<rated.evidence.score.key:
                                rated=other
                    except (CalculationLimit,CircleRetry):
                        pass
                    assert rated.evidence is not None and best.evidence is not None
                    if (rated.evidence.score.key<best.evidence.score.key
                            and source_repair.layout_clear(data,rim,members,rated,deadline)):
                        best=rated
                except CalculationLimit:
                    break
            return SlottedLayout(best,(slots[0] if slots else 0,)*len(best.faces))
    return result


def merged_cells(cells: float, rim: int, step: int) -> float:
    """About how many cells a surface holding `cells` as long as its `rim` edges keeps when they
    merge to `step` times that length. The rim cannot coarsen, so each of its edges keeps a cell
    `step` deep, and only the cells inside merge in both directions."""
    border=rim*step
    return round(cells/step) if cells<=border else round(rim+(cells-border)/step**2)


def off_source(source: Surface, point: Vector, limit: float) -> bool:
    """Whether `point` lies at least `limit` from the source surface."""
    distance=nearest_point(source.tree,point).distance
    return distance is None or distance>=limit


def transverse_rows(data: MeshData, rim: tuple[int,...], members: set[int], normal: Vector,
                    masks: tuple[int,...], axes: tuple[int,...], factor: float | None,
                    spacing: int, deadline: float | None,
                    inset: RowInset | None=None) -> RowFill | None:
    """Harmonic contour rows over the disk, as native transverse_rows::build. A Density
    request (`factor`) asks for its face count; otherwise rows follow the rim spacing."""
    shape=data.surface(members).polygons()
    order=[*rim,*sorted({v for f in shape for v in f}.difference(rim))]
    source=triangle_source(data,members,order)
    local={v:i for i,v in enumerate(order)}
    polygons=[tuple(local[v] for v in f) for f in shape]
    n=len(rim)
    circumference=perimeter([data.point(v) for v in rim])
    target=(len(members)*factor if factor is not None else
            source.area/(spacing*circumference/n)**2)
    # Separation and coverage fitting can still move the first row.
    result=batch_transverse_rows.build(source,n,target,masks,axes,deadline,cap,fit_rows,inset,
        clear=lambda layout:source_repair.layout_clear(data,rim,members,layout,deadline),
        join=exterior_join(data,rim,members,masks),corners=lambda points:grid_corners(points,()),polygons=polygons,
        normal=normal,density=factor is not None)
    return result if result is None or follows_bends(result.fill,source,deadline) else None


def exterior_front(data: MeshData, rim: tuple[int,...], members: set[int], outside: Outside,
                   masks: tuple[int,...], axes: tuple[int,...], wanted: int | None, source: Surface,
                   deadline: float | None) -> Patch | None:
    """Continue the rows of the faces around the rim. Rows that fit together without poles need
    no `wanted` count; one or two poles are placed to reach it (native `surface_front::build`)."""
    n=len(rim)
    counts=Counter(v for face in outside.faces for v in face if isinstance(v,int))
    fan=[counts[i] for i in range(n)]
    poles=4+2*n-sum(fan)
    if not 0<=poles<=2 or poles and wanted is None or any(not 1<=value<=3 for value in fan):
        return None
    if not poles:
        wanted=None
    # A regular grid holds the most cells for its rim when it is square.
    most=(n*n//16 if wanted is None else wanted)+n//2+1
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
                if len(left)>=most:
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
        if not remaining and (wanted is None or len(cells)+1==wanted) and all(left[i]==1 for i in front):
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
        count=len(cells)+n//2+1
        neighbors=[set[int]() for _ in range(count)]
        for f in cells:
            for a,b in zip(f,f[1:]+f[:1]):
                neighbors[a].add(b)
                neighbors[b].add(a)
        diffusion=batch_diffusion.Context()
        movable=list(range(n,count))
        diffusion.extend([(0.,0.,0.)]*count,[batch_diffusion.SourceRow(i,sorted(neighbors[i])) for i in movable])
        tolerance=max((p-border[0]).length for p in border)*1e-7
        moved=diffusion.solve_positions(movable,dict(enumerate(border)),tolerance,deadline)
        points=border.copy()
        for i in movable:
            hit=nearest_point(source.tree,moved[i]).location
            if hit is None:
                break
            points.append(hit)
        if len(points)!=count:
            continue
        result=verify(n,points,cells,[],masks,axes,[],source.area,source,deadline)
        if result is None:
            continue
        # The cells reach the surface as straight cuts between the rims, so placing their
        # vertices along it is part of generating them.
        layout=smoothed(result.layout,masks,source,deadline)
        if source_repair.layout_clear(data,rim,members,layout,deadline):
            return layout
    return None


def center_fan(data: MeshData, rim: tuple[int,...], members: set[int], outside: Outside,
               masks: tuple[int,...], axes: tuple[int,...], source: Surface,
               deadline: float | None) -> Patch | None:
    """Quads around one center, each holding two edges of a short rim. A grid cannot give a rim
    of six or ten edges a center of three or five quads (native `surface_fan::build`)."""
    n=len(rim)
    if n not in (6,10):
        return None
    border=[data.point(v) for v in rim]
    center=nearest_point(source.tree,sum(border,Vector())/n).location
    if center is None:
        return None
    best: Patch | None=None
    placed: fill_score.Rank | None=None
    for first in range(2):
        faces=[(i,(i+1)%n,(i+2)%n,n) for i in range(first,n,2)]
        fitted=verify(n,[*border,center],faces,[],masks,axes,[],source.area,source,deadline)
        if fitted is None:
            continue
        layout=smoothed(fitted.layout,masks,source,deadline)
        if not source_repair.layout_clear(data,rim,members,layout,deadline):
            continue
        rank=fill_rating.rated(source,layout,outside,fill_score.Request(),deadline).rank
        if placed is None or rank<placed:
            best,placed=layout,rank
    return best


@dataclass(frozen=True,slots=True)
class Job:
    """One generator and the count it aims at, as a multiple of the replaced faces."""
    generate: Callable[[],SlottedLayout | None]
    factor: float | None


def build_rows(data: MeshData, rim: tuple[int,...], members: set[int], center: Vector, normal: Vector,
          slots: list[int], masks: tuple[int,...], axes: tuple[int,...], factor: float | None,
          spacing: int, deadline: float | None, try_nearby: bool=False) -> SlottedLayout | None:
    """The best fill any generator offers. With `try_nearby`, a Density request whose best fill has
    badly shaped faces is also tried at other counts, scored against the same request (native
    `build_rows`)."""
    n=len(rim)
    if not members or n<4 or n%2:
        return None
    facts=batch_boundary.Facts.capture(data,members)
    if len(facts.vertices)+len(members)!=len(facts.edges)+1 or len(facts.boundary)!=n:
        return None
    if batch_boundary.ring_edges(data,list(rim),facts.boundary)!=facts.boundary:
        return None
    mixed=len(set(slots))>1
    if mixed:
        return material_sections(data,rim,members,slots,masks,axes,factor,spacing,deadline)
    first=[data.point(v) for v in rim]
    depth=max(abs((data.point(v)-center).dot(normal)) for v in facts.vertices)
    circumference=perimeter(first)
    # One relative answer, so scaling a mesh never changes which generators apply.
    planar=circumference*PLANAR
    deep=depth>circumference/tau
    def transition() -> SlottedLayout | None:
        transitioned=transition_rows(data,rim,members,first,deadline)
        if transitioned is not None:
            return SlottedLayout(transitioned,(slots[0] if slots else 0,)*len(transitioned.faces))
        return None
    def exact() -> SlottedLayout | None:
        first_corners=grid_corners(first,masks)
        partitions=[Corners(first_corners.start,first_corners.width),
                    *(p.corners for p in grid_partitions(first,first_corners,deadline)[:8])]
        for corner,width in ((c.corner,c.width) for c in dict.fromkeys(partitions)):
            for direction in (None,True,False):
                points=first.copy()
                polygons: list[tuple[int,...]]=[]
                _ = cap([(corner+i)%n for i in range(n)],points,polygons,width,along_rows=direction)
                # The gap below measures each of the cap's blended points. One point off the
                # source settles the trial before the checks.
                if any(off_source(source,p,planar) for p in points[n:]):
                    continue
                fitted=verify(n,points,polygons,[],masks,axes,[],source.area,source,deadline)
                if fitted is None:
                    continue
                gap=surface_gap(fitted.layout,source,deadline)
                if gap<planar and source_repair.layout_clear(data,rim,members,fitted.layout,deadline):
                    return SlottedLayout(fitted.layout,(slots[0] if slots else 0,)*len(polygons))
        return None
    folded=not single_sheet(data,rim,frozenset(members),deadline)
    source=triangle_source(data,members,[*rim,*sorted(facts.vertices.difference(rim))])
    slot=slots[0] if slots else 0
    # Only a Density request counts from the faces replaced.
    wanted=requested=None if factor is None else len(members)*factor
    # The generators below read `factor`, `wanted` and `deadline` when they run. The count to
    # generate can differ from the one requested.
    def sections() -> SlottedLayout | None:
        assert wanted is not None
        now=monotonic()
        stop=None if deadline is None else now+(deadline-now)*.15
        try:
            return fit_sections(data,rim,members,first,wanted,slot,masks,axes,stop)
        except CalculationLimit:
            check_deadline(deadline)  # Otherwise only its own share of the time ran out.
            return None
    def transverse() -> SlottedLayout | None:
        fitted_rows=transverse_rows(data,rim,members,normal,masks,axes,factor,spacing,
                                    deadline)
        if fitted_rows is None:
            return None
        layout=fitted_rows.fill
        return SlottedLayout(layout,(slot,)*len(layout.faces))
    def ends() -> SlottedLayout | None:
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
            nearest=nearest_point(source.tree,p+normal*(tip-height(p))).location
            if nearest is None or not at_tip(nearest):
                return None
            end.append(nearest)
        return sweep(first,end,target,source,source,slot,slot,masks,axes,deadline)
    def rim_front() -> SlottedLayout | None:
        return rim_front_rows(data,rim,members,first,normal,masks,axes,slot,deadline)
    def front() -> SlottedLayout | None:
        # Bound the search over placements of up to two interior poles.
        count=round(wanted) if wanted is not None and not masks and wanted<=192 and n<=96 else None
        layout=exterior_front(data,rim,members,outside,masks,axes,count,source,deadline)
        return None if layout is None else SlottedLayout(layout,(slot,)*len(layout.faces))
    def fan() -> SlottedLayout | None:
        layout=center_fan(data,rim,members,outside,masks,axes,source,deadline)
        return None if layout is None else SlottedLayout(layout,(slot,)*len(layout.faces))
    def grid() -> SlottedLayout | None:
        request=(GridCount(wanted) if wanted is not None else
                 GridSquare(spacing) if spacing>1 else None)
        return intrinsic_rows(data,rim,members,slots,masks,axes,request,deadline)
    def rim_grid() -> SlottedLayout | None:
        return intrinsic_rows(data,rim,members,slots,masks,axes,GridSquare(spacing),deadline)
    def radial() -> SlottedLayout | None:
        return radial_sections(data,rim,members,center,normal,slot,masks,axes,factor,spacing,
                               deadline)
    def strip() -> SlottedLayout | None:
        layout=rim_strip(data,rim,members,masks,axes,source,deadline,wanted)
        return None if layout is None else SlottedLayout(layout,(slot,)*len(layout.faces))
    def inset() -> SlottedLayout | None:
        layout=(square_inset(data,rim,members,masks,axes,spacing,deadline) if wanted is None else
                inset_density_layout(data,rim,members,masks,axes,wanted,deadline))
        return SlottedLayout(layout,(slot,)*len(layout.faces))
    # Every generator that applies offers a fill, and the fills compete, ranked as
    # native build_rows ranks them. The engine runs them together; this fallback runs them
    # in preference order and keeps the best so far when time runs out.
    simple=factor is None and spacing==1 and not masks
    generators=[generate for generate,applies in (
        (transition,simple and depth<=planar),(exact,simple and depth>planar),
        (sections,folded and not project_rows.get() and factor is not None),
        (transverse,deep or folded),(ends,deep),
        (rim_front,factor is not None and depth<=planar),
        (front,True),(fan,True),(grid,True),
        # The plain grid keeps the row counts its corners give, which leave a long strip with
        # too few rows for square faces.
        (rim_grid,factor is None and spacing==1),(radial,True),
        (inset,(n//4)*(n//2-n//4)<=65536),(strip,n<=STRIP_LONG_RIM and len(masks)<=1)) if applies]
    outside=source_repair.outside(data,rim,members,deadline)
    best: SlottedLayout | None=None
    best_rank: OfferRank | None=None
    best_near=False
    best_shape=0.
    refused: CircleRetry | None=None
    def nearby() -> Generator[Job]:
        """The count-following generators at the counts worth trying beside the requested one."""
        if (not try_nearby or best is None or requested is None or fill_refinement.first_only.get()):
            return
        miss=fill_score.density_miss(len(best.layout.faces),requested)
        interval=grid_interval.get()
        # The Rust helper runs these together. One after the other they may take a third of the
        # time left, so the finishing steps still get theirs.
        nonlocal deadline
        now=monotonic()
        deadline=None if deadline is None else now+(deadline-now)/3.
        for scale in fill_score.nearby_counts(best_shape,miss):
            ratio=requested*scale/len(members)
            if n*.5<=requested*scale<=65536 and (interval is None or interval.lower<=ratio<=interval.upper):
                yield from (Job(generate,ratio) for generate in generators
                            if generate in (transverse,ends,grid,radial,inset,strip))
    def jobs() -> Generator[Job]:
        yield from (Job(generate,factor) for generate in generators)
        yield from nearby()
    for job in jobs():
        generate,factor=job.generate,job.factor
        wanted=None if factor is None else len(members)*factor
        if best_rank is not None and best_near and best_rank.covers() and fill_refinement.finished():
            break
        try:
            fill=generate()
            if fill is None:
                continue
            # Finishing refuses a fold its repair cannot clear, so the same repair runs here,
            # where the other fills can still replace one it fails on. At every effort a fill
            # that still folds ranks after every one that does not.
            folded,repaired,gap=False,None,inf
            try:
                folded=folds(fill.layout,source,deadline)
                if folded:
                    repaired=unfolded_rows(data,rim,members,fill,masks,axes,source,deadline)
                if repaired is not None:
                    fill,folded=repaired,False
                gap=surface_gap(fill.layout,source,deadline)
            except CalculationLimit:
                pass  # A fill the time ran out on is kept behind every measured one.
            layout=fill.layout
            width=sqrt(source.area/len(layout.faces))
            fit=fill_score.Fit(max(gap/(surface_tolerance.get()*width)-1.,0.),folded)
            near_count=True
            if requested is not None:
                # Close enough to the requested count for a fill to be published unranked.
                near_count=abs(log(len(layout.faces)/requested))<=log(fill_score.NEAR_COUNT)
            # A Looser or Denser press can publish only a fill in the interval it searches, so
            # one outside it must not displace one inside.
            interval,ratio=grid_interval.get(),len(layout.faces)/len(members)
            outside_interval=0. if interval is None else max(interval.lower-ratio,ratio-interval.upper,0.)
            rank: OfferRank=OfferRank(fit,outside_interval,inf)
            shape_cost=0.
            first_found=(fill_refinement.first_only.get() and rank.covers() and near_count
                         and fill_score.open_corners(layout.points,layout.faces))
            # Coarseness asks for longer cells, never for a number of them.
            asked=(fill_score.Request.coarseness(spacing,source.unit) if factor is None else
                   fill_score.Request.density(requested))
            rating=None
            if not first_found and isfinite(gap):
                with suppress(CalculationLimit):
                    rating=fill_rating.rated(source,layout,outside,asked,deadline,labels=fill.slots,
                                             flow=evaluate(layout,outside),
                                             surface=fill_rating.SurfaceCheck(gap,folded))
            # Named as native Generator::audit_name.
            terms=(candidate_audit.Part('fold_repaired',float(repaired is not None)),
                   candidate_audit.Part('generator_'+generate.__name__,1.))
            if rating is None:
                if candidate_audit.active.get() is not None:
                    measured=(candidate_audit.terms(gap=gap/source.unit,raw_gap=gap) if isfinite(gap) else ())
                    evidence=candidate_audit.assess('first found' if first_found else 'comparison timeout',
                        layout.boundary,layout.points,layout.faces,
                        candidate_audit.Parameters(surface_tolerance.get(),fill_score.surface_fit_weight.get(),asked.faces),
                        (*measured,*candidate_audit.terms(width=width),*terms),rank.key(),
                        (layout.evidence,),fill.slots)
                    fill=SlottedLayout(layout.assessed(evidence),fill.slots)
            else:
                rank=replace(rank,cost=rating.rank.cost)
                shape_cost=0. if rating.flow.cells is None else rating.flow.cells.cost
                fill=SlottedLayout(rating.assessed(layout,'surface rows',labels=fill.slots,terms=terms,key=rank.key()),
                                   fill.slots)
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
        if best_rank is None or rank.order()<best_rank.order():
            # A first-found search goes on past a fill it did not take.
            best,best_rank,best_near,best_shape=fill,rank,near_count and not fill_refinement.first_only.get(),shape_cost
    if best is None and factor is None and (n//4)*(n//2-n//4)<=65536:
        try:
            reduced=inset_counted(data,rim,members,True,0,masks,axes,deadline,
                                  center_pole=False,sweep=True,reduce=True).layout
            if shape(reduced).worst<=125.:
                return SlottedLayout(reduced,(slot,)*len(reduced.faces))
        except CircleRetry:
            pass
    if best is None and refused is not None:
        raise refused
    return best


def prefer_grid(data: MeshData,rim: tuple[int,...],members: set[int],grid: Patch,rows: Patch,
                deadline: float | None) -> bool:
    outside=source_repair.outside(data,rim,members,deadline)
    vertices=sorted({v for f in members for v in integer_list(data.corners(f))})
    source=triangle_source(data,members,vertices)
    def rank(layout: Patch) -> fill_score.Rank:
        rating=fill_rating.rated(source,layout,outside,fill_score.Request(),deadline)
        _=rating.assessed(layout,'adaptive rows')
        return rating.rank
    return rank(grid)<rank(rows)


@dataclass(frozen=True,order=True,slots=True)
class OfferOrder:
    """`OfferRank` in steps of 1e-6, compared in field order (native `Offer::beats`)."""
    folded: bool
    excess: float
    outside_interval: float
    cost: float


@dataclass(frozen=True,slots=True)
class OfferRank:
    """How a generated fill ranks (native `OfferRank`)."""
    fit: fill_score.Fit
    """The excess is infinite when the time ran out before the fill was measured."""
    outside_interval: float
    """How far its count is from the interval a Looser or Denser press searches."""
    cost: float
    """The fill's score; infinite when it was not measured."""

    def covers(self) -> bool:
        """Within the target and unfolded."""
        return self.fit.clean

    def order(self) -> OfferOrder:
        """A fill that folds ranks after every one that does not, then the smaller miss of the
        surface target wins. All of it compares in steps of 1e-6, so float noise in the
        measures of geometrically equal fills cannot decide between them; those keep the
        generator order."""
        def step(x: float) -> float:
            return float(floor(x*1e6+.5)) if isfinite(x) else x
        return OfferOrder(self.fit.folded,step(self.fit.excess),
                          step(self.outside_interval),step(self.cost))

    def key(self) -> candidate_audit.Key:
        return candidate_audit.Key.of(*self.fit.parts(),outside_interval=self.outside_interval,total=self.cost)


def transition_rows(data: MeshData,rim: tuple[int,...],members: set[int],border: list[Vector],
                    deadline: float | None) -> Patch | None:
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
            verified=verify(n,positions,faces,[],(),(),[],source.area,source,deadline)
            if verified is not None and source_repair.layout_clear(data,rim,members,verified.layout,deadline):
                return verified.layout
    return None


def rim_front_rows(data: MeshData, rim: tuple[int,...], members: set[int],
                         border: list[Vector], normal: Vector,
                         masks: tuple[int,...], axes: tuple[int,...], slot: int,
                         deadline: float | None) -> SlottedLayout | None:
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
    layout=advance(border,remaining,deadline,lambda p:nearest_point(source.tree,p).location)
    if layout is None:
        return None
    points,faces=layout.points,layout.cells
    def check() -> None:
        check_deadline(deadline,'pairing quad rows')
    if not disk_partners.fit_disk(n,points,faces,masks,MIRROR_DISTANCE,check):
        return None
    fitted=verify(n,points,faces,[slot]*len(faces),masks,axes,[],source.area,source,deadline)
    return fitted if fitted is not None and source_repair.layout_clear(
        data,rim,members,fitted.layout,deadline) else None


def square_inset(data: MeshData,rim: tuple[int,...],members: set[int],masks: tuple[int,...],
                 axes: tuple[int,...],spacing: int,deadline: float | None) -> Patch:
    """An inset grid whose rings hold square cells, or every `spacing`th of those rings (native
    `surface_rows::square_inset`)."""
    square=inset_counted(data,rim,members,True,AUTOMATIC,masks,axes,deadline,sweep=True)
    rings=round(square.loops/max(spacing,1))
    baseline=square.layout
    if rings!=square.loops:
        # Every ring that holds square cells beats no fill.
        with suppress(CircleRetry,CalculationLimit):
            baseline=inset_counted(data,rim,members,True,rings,masks,axes,deadline,sweep=True).layout
    if masks:
        return baseline
    try:
        return minimum_partition(data,rim,members,baseline,axes,deadline) or baseline
    except (CircleRetry,CalculationLimit):
        return baseline


def inset_density_layout(data: MeshData,rim: tuple[int,...],members: set[int],masks: tuple[int,...],
                         axes: tuple[int,...],wanted: float,deadline: float | None,
                         *, center_pole: bool = True) -> Patch:
    def fit(layers: int) -> Patch:
        return inset_counted(data,rim,members,True,layers,masks,axes,deadline,wanted,
                             center_pole=center_pole).layout
    try:
        baseline=fit_inset_density(len(rim),wanted,fit)
    except CircleRetry:
        # The stepped core does not start from the baseline.
        stepped=None
        with suppress(CircleRetry):
            stepped=fit_stepped_core(data,rim,members,masks,axes,wanted,deadline)
        if stepped is None:
            raise
        return stepped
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


# Bound the quadratic arc table and the cubic search over two-row replacements. An elongated
# region keeps the table worthwhile up to STRIP_LONG_RIM: its isoperimetric quotient
# 4πA/P² is at most STRIP_ELONGATION, about that of an 8:1 rectangle (a square's is .785).
STRIP_MAX_RIM=32
STRIP_LONG_RIM=256
STRIP_ELONGATION=.3


# Ordered field by field: a strip's runs are kept sorted.
@dataclass(frozen=True,slots=True,order=True)
class StripRun:
    """A run replacing faces start..start+length of a half strip with `rows` rows of quads;
    `offset` rotates the run's outline, choosing where `cap` starts."""
    start: int
    length: int
    rows: int
    offset: int


@dataclass(frozen=True,slots=True)
class Arc:
    """A rim arc of `count` edges from rim vertex `start`, which a strip spans."""
    start: int
    count: int


@dataclass(frozen=True,slots=True)
class StripStep:
    """The cheapest strip face across an arc, and the shorter arc left beyond it."""
    face: tuple[int,...]
    tail: Arc


@dataclass(frozen=True,slots=True)
class StripChain:
    """A strip's faces from one arc inward, with the arc each face leaves (the first arc
    included)."""
    faces: list[tuple[int,...]]
    cuts: list[Arc]


@dataclass(frozen=True,slots=True)
class Assembled:
    """A strip with its runs doubled: the points, the faces and the price of the runs' faces."""
    points: list[Vector]
    cells: list[tuple[int,...]]
    cost: float


@dataclass(frozen=True,slots=True)
class StripTrial:
    """Runs proposed for a strip, with the assembled fill and its price."""
    runs: list[StripRun]
    assembled: Assembled


@dataclass(frozen=True, slots=True)
class HalfStrip:
    """Half a strip that its mirror image completes: its cost, the rim arc it covers, the faces
    between the halves and the points of both."""
    cost: float
    arc: Arc
    middle: tuple[tuple[int,...],...]
    points: list[Vector]


@dataclass(frozen=True, slots=True)
class ImprovedStrip:
    """A strip with a run of extra rows: how far it is past the allowed gap, its runs and the fill."""
    excess: float
    runs: list[StripRun]
    layout: Patch


def rim_strip(data: MeshData, rim: tuple[int,...], members: set[int], masks: tuple[int,...],
              axes: tuple[int,...], source: Surface, deadline: float | None,
              wanted: float | None=None) -> Patch | None:
    """Advance a strip across a 3D rim, keeping the cheapest continuation for each arc.

    With one reflection the strip is built for one half and reflected: the halves meet at a
    rung between two rim vertices on the plane, or at one quad the reflection maps to itself.
    """
    n=len(rim)
    points=[data.point(v) for v in rim]
    width=sqrt(source.area/(n//2))
    if width<=0 or len(masks)>1:
        return None
    if n>STRIP_MAX_RIM and (n>STRIP_LONG_RIM
                            or 2*tau*source.area>STRIP_ELONGATION*perimeter(points)**2):
        return None
    mirror: tuple[int,...] | None=None
    if masks:
        maps=disk_partners.rim_maps(disk_partners.coordinates(points),n,masks,MIRROR_DISTANCE,
            lambda: check_deadline(deadline,'pairing the strip rim'),rim_row=True)
        if maps is None:
            return None
        mirror=maps[0]
    # A step consumes two edges from either end of the arc in total.
    # An odd arc needs only quads. An even arc needs one one-edge step.
    def price(face: tuple[int,...],coords: list[Vector]) -> float:
        polygon=[coords[v] for v in face]
        # Publication refuses a face across a protected mirror plane.
        if any(min(p[axis] for p in polygon)<-MIRROR_DISTANCE
               and max(p[axis] for p in polygon)>MIRROR_DISTANCE for axis in axes):
            return float('inf')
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
            found=aligned_gap(source.tree,(a+b+c)/3,normal)
            if found is None or (alignment:=found.alignment)<=0:
                return float('inf')
            gap=found.gap
            cost+=2*(1-alignment)+gap/width
        shape_cost=0.
        for i,b in enumerate(polygon):
            u,v=b-polygon[i-1],polygon[(i+1)%len(face)]-b
            area=u.cross(v).length
            if not area:
                return float('inf')
            shape_cost=max(shape_cost,(u.length_squared+v.length_squared)/area)
        return cost+shape_cost
    def reflected(face: tuple[int,...]) -> tuple[int,...]:
        assert mirror is not None
        return tuple(mirror[v] if v<n else v for v in reversed(face))
    def priced(face: tuple[int,...],coords: list[Vector]) -> float:
        # A reflected strip publishes each face of its half together with the face's image.
        value=price(face,coords)
        return value if mirror is None or not isfinite(value) else value+price(reflected(face),coords)
    costs={Arc(i,1):0. for i in range(n)}
    steps: dict[Arc,StripStep]={}
    for count in range(2,n):
        check_deadline(deadline,'fitting a strip across the rim')
        if n%2==0 and count%2==0:
            continue
        for i in range(n):
            for a,b in ((0,2),(1,1),(2,0),(0,1),(1,0)):
                if count<=a+b or (a+b==1 and count%2):
                    continue
                tail=Arc((i+a)%n,count-a-b)
                if tail not in costs:
                    continue
                face=tuple((i+j)%n for j in (*range(a+1),*range(count-b,count+1)))
                value=costs[tail]+priced(face,points)
                arc=Arc(i,count)
                if value<costs.get(arc,float('inf')):
                    costs[arc]=value
                    steps[arc]=StripStep(face,tail)
    def chain(key: Arc) -> StripChain:
        faces: list[tuple[int,...]]=[]
        cuts=[key]
        while key in steps:
            step=steps[key]
            key=step.tail
            faces.append(step.face)
            cuts.append(key)
        return StripChain(faces,cuts)
    middle: tuple[tuple[int,...],...]=()
    if mirror is None:
        chained=chain(min((Arc(i,n-1) for i in range(n)),key=lambda k:costs.get(k,float('inf'))))
        faces,cuts=chained.faces,chained.cuts
        half=faces
    else:
        # The half arc x..y and its reflection cover the rim but for the middle. Between two
        # rim vertices on the plane the halves share a rung, or a vertex on the plane between
        # them joins a quad of each half when the rung would leave each half an odd outline.
        # Otherwise the runs y..m(y) and m(x)..x form one quad the reflection maps to itself.
        offers: list[HalfStrip]=[]
        def consider(total: float,key: Arc,extra: tuple[tuple[int,...],...],
                     coords: list[Vector]) -> None:
            if isfinite(total) and (not offers or total<offers[-1].cost):
                offers.append(HalfStrip(total,key,extra,coords))
        for x in range(n):
            check_deadline(deadline,'joining the halves of a strip')
            for count in range(1,n):
                y=(x+count)%n
                after,before=(mirror[y]-y)%n,(x-mirror[x])%n
                if 2*count+after+before!=n:
                    continue
                value=costs.get(Arc(x,count))
                if after+before==2 and value is not None:
                    quad=tuple((y+j)%n for j in range(after+1))+tuple((x-before+j)%n for j in range(before+1))
                    consider(value+price(quad,points),Arc(x,count),(quad,),points)
                elif after+before==0:
                    if value is not None:
                        consider(value,Arc(x,count),(),points)
                    hit=nearest_point(source.tree,(points[x]+points[y])/2).location
                    if hit is None:
                        continue
                    center=hit.copy()
                    for mask in masks:
                        for axis in range(3):
                            if mask&(1<<axis):
                                center[axis]=0.
                    coords=[*points,center]
                    for face,tail in (((x,(x+1)%n,y,n),Arc((x+1)%n,count-1)),((x,(y-1)%n,y,n),Arc(x,count-1))):
                        if tail in costs:
                            consider(costs[tail]+priced(face,coords),tail,(face,reflected(face)),coords)
        if not offers:
            return None
        best=offers[-1]
        middle,points=best.middle,best.points
        chained=chain(best.arc)
        half,cuts=chained.faces,chained.cuts
        faces=[*half,*map(reflected,half),*middle]
    if not faces:
        return None
    # The mean of the unit Newell normals of the selected faces around each rim vertex. A rim
    # vertex lies on several source triangles, so the normal of a nearest one is ambiguous.
    index={v:i for i,v in enumerate(rim)}
    rim_normals=[Vector() for _ in rim]
    shape=data.surface(members)
    for corners in shape.polygons():
        normal=Vector()
        for i,a in enumerate(corners):
            normal+=shape.data.point(a).cross(shape.data.point(corners[(i+1)%len(corners)]))
        if normal.length:
            for v in corners:
                if v in index:
                    rim_normals[index[v]]+=normal/normal.length
    rim_normals=[n.normalized() if n.length else n for n in rim_normals]
    def assembled(runs: Iterable[StripRun]) -> Assembled:
        """The whole fill with each run doubled, the doubled half reflected with new vertices
        of its own, and the price of the runs' faces."""
        pts=points.copy()
        cells: list[tuple[int,...]]=[]
        replaced: set[int]=set()
        for run in runs:
            start,length,rows,offset=run.start,run.length,run.rows,run.offset
            first,count=cuts[start].start,cuts[start].count
            end,remain=cuts[start+length].start,cuts[start+length].count
            left=(end-first)%n
            ring=[(first+j)%n for j in (*range(left+1),*range(left+remain,count+1))]
            if len(ring)//2-rows<1:
                return Assembled(pts,cells,float('inf'))
            grid=cap(ring[offset:]+ring[:offset],pts,cells,rows,along_rows=True)
            replaced.update(range(start,start+length))
            # Each new vertex lies on a chord between two rim vertices. Across a sharp bend
            # the nearest source point lies on one flank; the source along the chord ends'
            # mean normal follows the bend.
            for y in range(1,len(grid)//(rows+1)-1):
                p,q=pts[grid[y*(rows+1)]],pts[grid[y*(rows+1)+rows]]
                direction=rim_normals[grid[y*(rows+1)]]+rim_normals[grid[y*(rows+1)+rows]]
                reach=(p-q).length
                for x in range(1,rows):
                    v=grid[y*(rows+1)+x]
                    hits=[hit for sign in (1,-1) if direction.length_squared>0. and
                          (hit:=source.tree.ray_cast(pts[v],direction.normalized()*sign,reach)[0]) is not None]
                    hit=min(hits,key=lambda h:(h-pts[v]).length_squared,default=None)
                    # A cast reaching more than twice as far as the nearest point has crossed
                    # to another part of the sheet; a bend's apex is about 1.4 times as far.
                    found=nearest_point(source.tree,pts[v])
                    nearest,gap=found.location,found.distance
                    if hit is not None and gap is not None and (hit-pts[v]).length_squared<=4*gap*gap:
                        pts[v]=hit
                    elif nearest is not None:
                        pts[v]=nearest
                    else:
                        return Assembled(pts,cells,float('inf'))
        # New vertices have no reflection yet: price the run faces alone. Verification checks
        # the images.
        cost=sum(price(f,pts) for f in cells)
        half_faces=[*(f for i,f in enumerate(half) if i not in replaced),*cells]
        if mirror is None:
            return Assembled(pts,half_faces,cost)
        added=range(len(points),len(pts))
        images={v:len(pts)+k for k,v in enumerate(added)}
        def image(face: tuple[int,...]) -> tuple[int,...]:
            assert mirror is not None
            return tuple(mirror[v] if v<n else images.get(v,v) for v in reversed(face))
        reflections: list[Vector]=[]
        for v in added:
            copy=pts[v].copy()
            for mask in masks:
                for axis in range(3):
                    if mask&(1<<axis):
                        copy[axis]=-copy[axis]
            reflections.append(copy)
        return Assembled([*pts,*reflections],[*half_faces,*map(image,half_faces),*middle],cost)
    def checked(pts: list[Vector],cells: list[tuple[int,...]]) -> Patch | None:
        fitted=verify(n,pts,cells,[],masks,axes,[],source.area,source,deadline)
        if fitted is None or not source_repair.layout_clear(data,rim,members,fitted.layout,deadline):
            return None
        return fitted.layout
    def trials(runs: list[StripRun],length: int,starts: Iterable[int],rows: int=2
               ) -> list[StripTrial]:
        """`runs` with one more run of `length` and `rows` at each start, cheapest first. The
        new run absorbs the runs it overlaps; it must contain each of them whole."""
        found: list[StripTrial]=[]
        for start in starts:
            end=start+length
            if start<0 or end>len(half):
                continue
            kept=[r for r in runs if r.start+r.length<=start or end<=r.start]
            if any(not start<=r.start<=r.start+r.length<=end for r in runs if r not in kept):
                continue
            for offset in range(-rows,1):
                check_deadline(deadline,'dividing a surface strip')
                trial=sorted([*kept,StripRun(start,length,rows,offset)])
                built=assembled(trial)
                if isfinite(built.cost):
                    found.append(StripTrial(trial,built))
        return sorted(found,key=lambda t:t.assembled.cost)
    # Runs only add rows along the strip. When the strip itself fails verification, its runs fail
    # too, and each try costs a verification, so the strip is verified first in both modes.
    layout=checked(points,faces)
    if layout is None:
        return None
    if wanted is not None:
        # Density: the longest run within the requested face count that verifies.
        added_faces=1 if mirror is None else 2
        if wanted>len(faces)+.5:
            size=min(len(half),round((wanted-len(faces))/added_faces)+2)
            for length in range(size,2,-1):
                for proposed in trials([],length,range(len(half)-length+1)):
                    result=checked(proposed.assembled.points,proposed.assembled.cells)
                    if result is not None:
                        return result
        return layout
    if not half:
        return layout
    # Adaptive: while the fill misses the Surface Fit Target, double the shortest run around the
    # face farthest from the source that brings the fill closer, extending a run it is part of.
    def excess(patch: Patch) -> float:
        return surface_gap(patch,source,deadline)/(surface_tolerance.get()*sqrt(source.area/len(patch.faces)))
    def centroid(coords: Sequence[Sequence[float]] | Sequence[Vector],face: Sequence[int]) -> Vector:
        return sum((Vector(coords[v]) for v in face),Vector())/len(face)
    sites=[centroid(points,f) for f in half]
    if mirror is not None:
        sites.extend(centroid(points,reflected(f)) for f in half)
    closest=excess(layout)
    runs: list[StripRun]=[]
    while closest>1.:
        # Each face is charged with the source samples nearest it and its own distance from
        # the source.
        spread=[0.]*len(layout.faces)
        indexed=polygon_tree(layout.points,layout.faces)
        tree,rows=indexed.tree,indexed.owners
        for sample in source.samples:
            found=nearest_point(tree,sample)
            index,distance=found.index,found.distance
            if index is not None and distance is not None:
                spread[rows[index]]=max(spread[rows[index]],distance)
        for f,face in enumerate(layout.faces):
            distance=nearest_point(source.tree,centroid(layout.points,face)).distance
            if distance is not None:
                spread[f]=max(spread[f],distance)
        site=centroid(layout.points,layout.faces[max(range(len(spread)),key=spread.__getitem__)])
        k=min(range(len(sites)),key=lambda s:(sites[s]-site).length_squared)%len(half)
        # A new run contains k and absorbs any run it reaches.
        owner=next((r for r in runs if r.start<=k<r.start+r.length),None)
        improved: ImprovedStrip | None=None
        # Grow a run already containing k: first another row in place, then longer.
        if owner is None:
            options=[(length,range(k-length+1,k+1),2) for length in range(3,len(half)+1)]
        else:
            start,length,rows=owner.start,owner.length,owner.rows
            options=[(length,(start,),rows+1),*((longer,range(start+length-longer,start+1),rows)
                                                for longer in range(length+1,len(half)+1))]
        for length,starts,rows in options:
            for proposed in trials(runs,length,starts,rows):
                result=checked(proposed.assembled.points,proposed.assembled.cells)
                if result is not None and (value:=excess(result))<closest and (
                        improved is None or value<improved.excess):
                    improved=ImprovedStrip(value,proposed.runs,result)
            if improved is not None:
                break
        if improved is None:
            break
        closest,runs,layout=improved.excess,improved.runs,improved.layout
    return layout


def follows_bends(layout: Patch,source: Surface,deadline: float | None) -> bool:
    return not reversals(layout,source,deadline)


def unfolded(layout: Patch,source: Surface,deadline: float | None,
             boundary: int | None = None) -> bool:
    """Whether no join among the first `boundary` vertices (the rim by default) turns past a
    right angle where the source turns less than 60°.

    Fits reject only joins that double back; offers rank a fill that folds anywhere last.
    """
    return not reversals(layout,source,deadline,limit=0.,boundary=boundary,on_source=ON_SOURCE)


def unfolded_cells(points: list[Vector],cells: list[tuple[int,...]],fixed: int,masks: tuple[int,...],
                   source: Surface,deadline: float | None) -> list[Vector] | None:
    """The fill's points once its sharp folds are repaired, with the first `fixed` in place
    (native `surface_rows::unfolded_cells`). None when it does not fold or the repair fails."""
    layout=Patch(fixed,tuple(map(xyz,points)),tuple(cells))
    if not fold_corners(layout,source,deadline):
        return None
    maps: disk_partners.Maps | None=()
    if masks:
        maps=reflection_maps(layout,masks,MIRROR_DISTANCE,deadline)
        if maps is None:
            return None
    repaired=unfold(points,fixed,[GuidedFaces(source,layout.faces)],masks,maps,deadline)
    return None if repaired is None or repaired.folded else repaired.points


def unfolded_rows(data: MeshData,rim: tuple[int,...],members: set[int],fill: SlottedLayout,
                  masks: tuple[int,...],axes: tuple[int,...],source: Surface,
                  deadline: float | None) -> SlottedLayout | None:
    """The fill with its sharp folds repaired as finishing repairs them, still valid and clear
    of the surrounding surface (native `surface_rows::unfolded_rows`). None when it does not
    fold or the repair fails."""
    layout=fill.layout
    points=unfolded_cells(list(map(Vector,layout.points)),list(layout.faces),layout.boundary,masks,
                          source,deadline)
    if points is None:
        return None
    # Clearing a fold can move the fill off the source. A fit back onto it is tried first.
    fitted=[p.copy() for p in points]
    refit=batch_transverse_rows.fit_coverage(fitted,list(layout.faces),layout.boundary,source,deadline,
                                             preserve_cells=True) and fitted!=points
    for placed in ((fitted,points) if refit else (points,)):
        repaired=verify(layout.boundary,placed,list(layout.faces),list(fill.slots),masks,axes,[],
                        source.area,source,deadline)
        if (repaired is not None and not folds(repaired.layout,source,deadline)
                and source_repair.layout_clear(data,rim,members,repaired.layout,deadline)):
            return SlottedLayout(replace(repaired.layout,evidence=layout.evidence),repaired.slots)
    return None


def redistribute(placed: list[Vector],faces: tuple[tuple[int,...],...],bad: set[int],
                 source: Surface) -> None:
    """Reproject crowded first-row vertices after moving them toward their neighbors."""
    for v in sorted(bad):
        adjacent=[placed[u] for f in faces if v in f for u in f if u!=v]
        mean=sum(adjacent,Vector())/len(adjacent)
        hit=nearest_point(source.tree,mix(placed[v],mean,.5)).location
        if hit is not None:
            placed[v]=hit


def rim_quad_unfolded(points: list[Vector],face: tuple[int,...],n: int,source: Surface) -> bool:
    """Rim-only quads cannot move during fitting. Check both halves against the local surface."""
    if len(face)!=4 or any(v>=n for v in face) or source.planar_normal is not None:
        return True
    polygon=[points[v] for v in face]
    sign=0.
    for i,j,k in geometry_core.triangle_indices(polygon):
        x,y,z=polygon[i],polygon[j],polygon[k]
        found=nearest_normal(source.tree,(x+y+z)/3)
        if found is not None:
            normal=found.normal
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
    outside=source_repair.outside(data,rim,members,deadline)
    source=triangle_source(data,members,sorted({v for f in members for v in integer_list(data.corners(f))}))
    asked=fill_score.Request()
    started=fill_rating.rated(source,baseline,outside,asked,deadline)
    baseline=started.assessed(baseline,'minimum partition')
    gap,cost=started.gap,started.rank.cost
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
            rating=fill_rating.rated(source,trial,outside,asked,deadline)
            trial=rating.assessed(trial,'minimum partition',(best.evidence,))
            assert trial.evidence is not None
            value=rating.rank.cost
            if rating.flow.exits<started.flow.exits or value>=cost:
                continue
            fitted=verify(n,points,list(trial.faces),[],(),axes,[],source.area,source,deadline)
            if fitted is not None and surface_gap(fitted.layout,source,deadline)<=gap and (
                    source_repair.layout_clear(data,rim,members,fitted.layout,deadline)):
                cost,winner=value,fitted.layout.assessed(trial.evidence)
        if winner is best:
            break
        best=winner
    return None if best is baseline else best


type Cell = tuple[int,int]
type Face = tuple[int,...]


@dataclass(frozen=True,slots=True)
class SteppedTemplate:
    """A stepped grid core: its grid stations, the rim stations first, and the faces of the
    rim collar followed by the core cells, indexed rim first, then stations."""
    stations: list[Cell]
    faces: list[Face]


def stepped_core_template(width: int, height: int, cut: int) -> SteppedTemplate:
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
    return SteppedTemplate(ring,faces)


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
    base=manual_inset(data,rim,members,True,2,masks,axes,deadline).layout
    if len(base.points)<3*n:
        return None
    source=triangle_source(data,members,sorted({v for f in members
                                                    for v in integer_list(data.corners(f))}))
    stepped=stepped_core_template(width,height,cut)
    stations,faces=stepped.stations,stepped.faces
    ids={v:i for i,v in enumerate(stations)}
    neighbors=[set[int]() for _ in stations]
    for f in faces[n:]:
        for a,b in zip(f,f[1:]+f[:1]):
            neighbors[a-n].add(b-n)
            neighbors[b-n].add(a-n)
    diffusion=batch_diffusion.Context()
    movable=list(range(n,len(stations)))
    diffusion.extend([(0.,0.,0.)]*len(stations),
                     [batch_diffusion.SourceRow(i,sorted(neighbors[i])) for i in movable])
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
    outside=source_repair.outside(data,rim,members,deadline)
    def partner(p: Cell, width_axis: bool) -> Cell:
        return (width-p[0],p[1]) if width_axis else (p[0],height-p[1])
    def projected(p: Vector) -> Vector:
        hit=nearest_point(source.tree,p).location
        return p if hit is None else hit
    tolerance=max((p-coords[0]).length for p in coords[:n])*1e-7
    best: fill_rating.RankedPatch | None=None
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
            result=verify(n,coords[:n]+points[n:],cells,[],masks,axes,[],
                               source.area,source,deadline)
            if result is not None and source_repair.layout_clear(data,rim,members,result.layout,deadline):
                rating=fill_rating.rated(source,result.layout,outside,fill_score.Request(),deadline)
                layout=rating.assessed(result.layout,'stepped core',(base.evidence,))
                key=rating.rank
                if best is None or key<best.rank:
                    best=fill_rating.RankedPatch(key,layout)
    return None if best is None else best.patch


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
            with suppress(CircleRetry,CalculationLimit):
                layout=fit(layers)
    return layout


def refine_generated_rows(layout: Patch,source: Surface,masks: tuple[int,...],axes: tuple[int,...],
                          wanted: float,deadline: float | None) -> Patch | None:
    original=[Vector(p) for p in layout.points]
    polygons=layout.faces
    neighbors=[set[int]() for _ in original]
    for q in polygons:
        for a,b in zip(q,q[1:]+q[:1],strict=True):
            neighbors[a].add(b)
            neighbors[b].add(a)
    depth=dict.fromkeys(range(layout.boundary),0)
    queue=deque(depth)
    while queue:
        check_deadline(deadline,'measuring rows from the border')
        v=queue.popleft()
        for u in neighbors[v]:
            if u not in depth:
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

    def fitted(levels: set[int]) -> PlacedRows:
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
        return PlacedRows(points,faces)

    levels: set[int]=set()
    best: PlacedRows | None=None
    count=len(polygons)
    for level in sorted(counts,key=lambda k:(-widths[k]/counts[k],k)):
        split=fitted(levels|{level})
        if abs(len(split.faces)-wanted)>=abs(count-wanted):
            continue
        if check_cells(np.asarray(split.points,dtype=np.float32),split.faces,deadline):
            levels.add(level)
            count=len(split.faces)
            best=split
    if best is None:
        return None
    points,faces=best.points,best.faces
    projected: list[Vector]=[]
    for p in points[len(original):]:
        hit=nearest_point(source.tree,p).location
        if hit is None:
            return None
        projected.append(hit)
    baseline: float | None=None
    for fraction in ((1.,) if project_rows.get() else (1.,.5,.25,0.)):
        trial=[*original,*(mix(p,q,fraction) for p,q in
                           zip(points[len(original):],projected,strict=True))]
        checked=verify(layout.boundary,trial,faces.copy(),[],masks,axes,[],
                       source.area,source,deadline)
        if checked is None:
            continue
        if fraction==1.:
            return checked.layout
        if baseline is None:
            baseline=surface_gap(layout,source,deadline)
        if surface_gap(checked.layout,source,deadline)<=baseline*(1.+1e-6):
            return checked.layout
    return None


def coarsen_material(data: MeshData, faces: list[int], layout: Patch, slots: tuple[int,...],
                     target: float, deadline: float | None, masks: tuple[int,...] = (),
                     axes: tuple[int,...] = ()) -> SlottedLayout | None:
    """A generated material fill merged toward `target` faces, as native
    coarsen_generated_material: each face keeps its slot and material interfaces stay."""
    if any(len(face)!=4 for face in layout.faces):
        return None
    vertices=sorted({v for f in faces for v in integer_list(data.corners(f))})
    source=triangle_source(data,set(faces),vertices)
    try:
        return coarsen_rows(layout,source,list(slots),masks,axes,target,deadline)
    except CircleRetry:
        return None


@dataclass(frozen=True,slots=True,order=True)
class Diagonal:
    """A quad and the corner that starts one of its two diagonals."""
    face: int
    start: int


@dataclass(frozen=True,slots=True,order=True)
class MergeRank:
    """A diagonal merge's valence damage and squared length in mean face areas.

    Ordering compares `damage`, then `span`, then `diagonal`, in field order.
    """
    damage: int
    span: float
    diagonal: Diagonal


# Squared diagonal lengths this close, in mean face areas, rank as equal. Reflected or
# renumbered inputs give positions that differ by a few rounding steps, which must not
# decide between merges a regular grid makes equally good.
EQUAL_SPAN=1e-3


def rank_merges(ranked: list[MergeRank]) -> list[MergeRank]:
    """The merges best first. Spans count from the shortest of each run of equal ones;
    fixed steps would split a tie that happens to fall on the edge of a step."""
    result: list[MergeRank]=[]
    run: list[MergeRank]=[]
    for rank in sorted(ranked):
        if run and (rank.damage!=run[0].damage or rank.span>run[0].span+EQUAL_SPAN):
            result.extend(sorted(run,key=lambda x: x.diagonal))
            run=[]
        run.append(rank)
    result.extend(sorted(run,key=lambda x: x.diagonal))
    return result


@dataclass(frozen=True,slots=True)
class Merge:
    """One member of a symmetric merge orbit: its diagonal, the kept and merged vertices,
    and the reflection that produced it, or None for the ranked merge itself."""
    diagonal: Diagonal
    keep: int
    lose: int
    reflection: int | None


def number_from_rim(faces: Sequence[tuple[int,...]]) -> dict[int,tuple[int,...]]:
    """Each face by its original number, in the order a walk from the rim's first edge meets them.

    Each quad is turned to start at the edge the walk entered by. One layout can arrive with
    its inner vertices and faces numbered in several ways, and ties between equal merges fall
    to this order, so it may depend only on the rim and the connectivity.
    """
    beside={(v,face[(i+1)%len(face)]):f for f,face in enumerate(faces) for i,v in enumerate(face)}
    order: dict[int,tuple[int,...]]={}
    entry=0 if (0,1) in beside else 1
    first=beside.get((entry,1-entry))
    walk=deque(() if first is None else ((first,entry),))
    met=set(() if first is None else (first,))
    while walk:
        f,entry=walk.popleft()
        face=faces[f]
        at=face.index(entry)
        face=order[f]=face[at:]+face[:at]
        for i,a in enumerate(face):
            b=face[(i+1)%len(face)]
            g=beside.get((b,a))
            if g is not None and g not in met:
                met.add(g)
                walk.append((g,b))
    order.update((f,face) for f,face in enumerate(faces) if f not in met)
    return order


@dataclass(frozen=True,slots=True)
class Undone:
    """What one merge of `coarsen_rows` replaced: the kept vertices' places and the quads."""
    points: dict[int,Vector]
    quads: dict[int,tuple[int,...]]


def coarsen_rows(layout: Patch,source: Surface,slots: list[int],masks: tuple[int,...],
                 axes: tuple[int,...],wanted: float,deadline: float | None
                 ) -> SlottedLayout | None:
    n=layout.boundary
    points=[Vector(p) for p in layout.points]
    order=number_from_rim(layout.faces)
    quads: list[tuple[int,...] | None]=list(order.values())
    if len(slots)==len(quads):
        slots=[slots[f] for f in order]
    alive=len(quads)
    remove=round(alive-wanted)
    if remove<1:
        return None
    # A quad disk with n rim edges has at least n/2-1 faces.
    target=alive-min(remove,max(0,alive-(max(n//2,2)-1)))
    unit=source.area/len(quads)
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
    history: list[Undone]=[]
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
                nearest: int | None=None
                gap=MIRROR_DISTANCE
                for i in range(27):
                    for j in cells.get((x+i%3-1,y+i//3%3-1,z+i//9-1),()):
                        d=(points[j]-q).length
                        if d<gap or nearest is None and d<=gap:
                            nearest,gap=j,d
                # Without a reflected partner for every vertex no merge can be paired.
                if nearest is None:
                    return None
                row.append(nearest)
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
        ranked: list[MergeRank]=[]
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
                ranked.append(MergeRank(after-before,(dx*dx+dy*dy+dz*dz)/unit,Diagonal(f,d)))
        ranked=rank_merges(ranked)
        by_corners={tuple(sorted(quad)):f for f,quad in enumerate(quads) if quad is not None} if images else {}
        legal={rank.diagonal for rank in ranked} if images else set[Diagonal]()
        touched=[False]*len(points)
        start=alive
        for rank in ranked:
            # Only a whole grid has final valences across material seams.
            if alive==target or whole_grid.get() and rank.damage>0 and alive<start:
                break
            # Faces around an untouched vertex are unchanged since this round's ranking.
            f,d=rank.diagonal.face,rank.diagonal.start
            quad=quads[f]
            if quad is None:
                continue
            a,c=quad[d],quad[d+2]
            kept,gone=(c,a) if c<n else (a,c)
            orbit: list[Merge]=[Merge(rank.diagonal,kept,gone,None)]
            paired=True
            for m,image in enumerate(images):
                g=by_corners.get(tuple(sorted(image[v] for v in quad)))
                other=None if g is None else quads[g]
                if g is None or other is None or image[a] not in other:
                    paired=False
                    break
                member=Diagonal(g,other.index(image[a])%2)
                if any(merge.diagonal==member for merge in orbit):
                    continue
                # A reflection onto the face's other diagonal has no symmetric merge.
                if any(merge.diagonal.face==g for merge in orbit) or member not in legal:
                    paired=False
                    break
                orbit.append(Merge(member,image[kept],image[gone],m))
            if not paired or len(orbit)>alive-target:
                continue
            around: set[int] = set()
            edited: set[int] = set()
            removed: dict[int,int] = {}
            clear = True
            for merge in orbit:
                g,keep,lose=merge.diagonal.face,merge.keep,merge.lose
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
                hit=nearest_point(source.tree,mix(points[a],points[c],.5)).location
                if hit is None:
                    continue
                place=hit
            # A merge across a mirror plane lands on it.
            for m,image in enumerate(images):
                if image[kept]==gone:
                    place=Vector(tuple(0. if masks[m]>>k&1 else place[k] for k in range(3)))
            saved={merge.keep:points[merge.keep] for merge in orbit}
            for merge in orbit:
                # A reflected rim vertex keeps its own captured position.
                if merge.keep>=n:
                    points[merge.keep]=(place if merge.reflection is None
                                        else reflect(place,masks[merge.reflection]))
            moved: list[tuple[int,tuple[int,...]]]=[]
            for merge in orbit:
                g,e=merge.diagonal.face,merge.diagonal.start
                face=corners_of(g)
                moved.extend((h,tuple(merge.keep if v==merge.lose else v for v in corners_of(h)))
                             for h in (*faces[face[e]],*faces[face[e+2]]) if h!=g)
            if not sound([face for _,face in moved]):
                for v,p in saved.items():
                    points[v]=p
                continue
            history.append(Undone(saved,{h:corners_of(h) for h in
                (*(h for h,_ in moved),*(merge.diagonal.face for merge in orbit))}))
            for h,face in moved:
                quads[h]=face
            for merge in orbit:
                quads[merge.diagonal.face]=None
                for image in images:
                    if image[merge.keep]==merge.lose:
                        image[merge.keep]=merge.keep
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
        fitted=verify(n,kept_points,faces_out,labels,masks,axes,[],area,source,deadline)
        if fitted is not None:
            return fitted
        if len(history)<=1:
            return None
        undone=history.pop()
        for v,p in undone.points.items():
            points[v]=p
        for h,quad in undone.quads.items():
            quads[h]=quad



def single_sheet(data: MeshData,ring: tuple[int,...],members: frozenset[int],deadline: float | None) -> bool:
    normal = batch_patch.plane([data.point(v) for v in ring],set(ring)).normal
    # Judge every triangle a face can show, so the answer does not depend on how one
    # program splits a polygon of five or more corners.
    sign=0.
    surface=data.surface(members)
    for corners in surface.polygons():
        check_deadline(deadline,'checking the surface against its rim plane')
        polygon=[surface.data.point(v) for v in corners]
        shown=geometry_core.shown_triangles(polygon, deadline)
        if shown is None:
            return False
        for a,b,c in shown:
            face=(polygon[b]-polygon[a]).cross(polygon[c]-polygon[a])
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
        shown=geometry_core.shown_triangles(polygon, deadline)
        if shown is None:
            return False
        for a,b,c in shown:
            projected=(polygon[b]-polygon[a]).cross(polygon[c]-polygon[a]).dot(normal)
            if projected==0. or sign*projected<0.:
                return False
            sign=1. if projected>0. else -1.
    return True


def verify(n: int,points: list[Vector],faces: list[tuple[int,...]],output_slots: list[int],
           masks: tuple[int,...],axes: tuple[int,...],fixed: list[int],area: float,
           source: Surface,deadline: float | None, *, required: bool=False) -> SlottedLayout | None:
    result=fit_rows(n,points,faces,output_slots,masks,axes,fixed,area,source,deadline,required=required)
    if result is not None and not follows_bends(result.layout,source,deadline):
        if required:
            raise CircleRetry(batch_face_checks.FITTED_FACE_FAILURE)
        return None
    return result


def fit_rows(n: int,points: list[Vector],faces: list[tuple[int,...]],output_slots: list[int],
           masks: tuple[int,...],axes: tuple[int,...],fixed: list[int],area: float,
           source: Surface,deadline: float | None, *, required: bool=False) -> SlottedLayout | None:
    asked=Fitting(n,Geometry(tuple(map(xyz,points)),tuple(faces)),tuple(output_slots),masks,axes,tuple(fixed),
                  GapLimit(surface_tolerance.get(),area,exact_gap.get()) if prefer_closer_rows.get() else None)
    outcome=source.checks.fits.result(asked,len(faces),
        lambda: fitted_rows(n,points,faces,output_slots,masks,axes,fixed,area,source,deadline))
    if isinstance(outcome,SlottedLayout):
        return outcome
    if required:
        raise outcome.error()
    return None


def fitted_rows(n: int,points: list[Vector],faces: list[tuple[int,...]],output_slots: list[int],
                masks: tuple[int,...],axes: tuple[int,...],fixed: list[int],area: float,
                source: Surface,deadline: float | None) -> SlottedLayout | Refusal:
    def refuse(reason: str, kind: Reason = NO_REASON) -> Refusal:
        return Refusal(reason,kind.value)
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
        return refuse(batch_face_checks.FITTED_FACES_CROSS)
    placed=disk_partners.coordinates(points)
    if (disk_partners.generated_maps(n,placed,faces,masks,MIRROR_DISTANCE,check) is None
            and disk_partners.generated_maps(n,placed,faces,masks,0.,check) is None):
        return refuse('The surface rows do not match the enabled reflection.')
    if prefer_closer_rows.get() and not covers(layout,area,source,deadline):
        return refuse("This row layout does not improve the surface fit.")
    return SlottedLayout(layout,tuple(output_slots))


def smoothed(layout: Patch,masks: tuple[int,...],source: Surface,deadline: float | None) -> Patch:
    """The layout smoothed on its source, or as it was when smoothing would leave the source's
    side or miss the Surface Fit Target (native `row_source::smoothed`)."""
    try:
        fitted=physical_relax.smooth(layout,masks,deadline,
                                     source_surface=GuideMesh(source.points,source.triangles),
                                     searching=True)
    except CircleRetry:
        return layout
    if (preserves_sheet(list(map(Vector,fitted.points)),fitted.faces,source,deadline)
            and covers(fitted,source.area,source,deadline)):
        return fitted
    return layout


# The share of its depth over which a surface counts as its end (native END_DEPTH).
END_DEPTH=.01


def radial_sections(data: MeshData,rim: tuple[int,...],members: set[int],center: Vector,normal: Vector,
                    slot: int,masks: tuple[int,...],axes: tuple[int,...],factor: float | None,
                    spacing: int,deadline: float | None) -> SlottedLayout | None:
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

    directions=[(d-axis*d.dot(axis)).normalized() for p in points for d in (p-center,)]
    reach=4*max((p-center).length for p in coords)
    source=triangle_source(data,corners,vertices)
    tree=source.tree
    area=surface_area(source)
    # The center of the surface's end, wherever its old vertices are.
    sign=1. if tip>0 else -1.
    levels=[max((Vector(p)-center).dot(normal)*sign,0.) for p in source.points]
    triangles=[(a,b,c) for a,b,c in source.triangles]
    end=centroid_above([(source.points[a],source.points[b],source.points[c]) for a,b,c in triangles],
                       [(levels[a],levels[b],levels[c]) for a,b,c in triangles],depth*(1-END_DEPTH))
    if end is None:
        return None
    lean=Vector(end)-center-axis*(Vector(end)-center).dot(axis)
    target=len(members)*factor if factor is not None else area/(spacing*circumference/n)**2
    half=n//2
    mirror=masks[0].bit_length()-1 if len(masks)==1 and masks[0] in (1,2,4) else None
    # A core symmetric about a plane through two opposite rim stations centres a side on
    # each of them, which needs an even side.
    width=n//4 if mirror is None else min(range(2,half,2),key=lambda w:abs(w-n//4),default=n//4)
    if width%2:
        mirror=None
    core=width*(half-width)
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
    seam=0
    if mirror is not None:
        seam=min(range(n),key=lambda i:abs(points[i][mirror]))
        for i in range(n):
            reflected=points[i].copy()
            reflected[mirror]*=-1
            if (reflected-points[(2*seam-i)%n]).length>MIRROR_DISTANCE:
                return None
        shift=(seam-width//2)%n
        last=last[shift:]+last[:shift]
    grid=cap(last,points,faces,width)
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
    return verify(n,points,faces,[slot]*len(faces),masks,axes,[],area,source,deadline)

def sweep(outside: list[Vector], inside: list[Vector], target: float, band_source: Surface,
          full_source: Surface, side_slot: int, cap_slot: int, masks: tuple[int,...],
          axes: tuple[int,...], deadline: float | None) -> SlottedLayout | None:
    """Rows from the `outside` contour to the `inside` one with a cap inside it; the rows
    take `side_slot` and the cap `cap_slot`."""
    n=len(outside)
    core=(n//4)*(n//2-n//4)
    layers=max(1,round((target-core)/n))
    points=outside.copy()
    faces: list[tuple[int,...]]=[]
    for k in range(1,layers+1):
        check_deadline(deadline,'fitting rows between contours')
        for i,point in enumerate(inside):
            p=point if k==layers else nearest_point(band_source.tree,
                mix(outside[i],point,k/layers)).location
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
    labels=[side_slot]*side_count+[cap_slot]*(len(faces)-side_count)
    return verify(n,points,faces,labels,masks,axes,seam,full_source.area,full_source,deadline)


def material_sections(data: MeshData,rim: tuple[int,...],members: set[int],slots: list[int],
                      masks: tuple[int,...],axes: tuple[int,...],factor: float | None,
                      spacing: int,deadline: float | None
                      ) -> SlottedLayout | None:
    """A disk of two materials, a band around a cap, filled with rows from the outer rim to
    the material interface and a cap inside it, as native `bridge::material_sections`. The
    fill is recorded in the candidate audit as the generator of every publication built on it."""
    ids=sorted(members)
    corners={f:integer_list(data.corners(f)) for f in ids}
    groups=domain_loops(list(corners.values()),slots,deadline)
    if len(groups)!=2:
        return None
    def border(group: Domain) -> list[int]:
        return group.loops[0] if len(group.loops)==1 else []
    groups.sort(key=lambda group:len(border(group)))
    side,end=groups[0].members,groups[1].members
    outer,inner=border(groups[0]),border(groups[1])
    if outer or len(inner)<4 or len(inner)%2 or set(inner).intersection(rim):
        return None
    band={ids[i]:corners[ids[i]] for i in side}
    cap_faces={ids[i] for i in end}
    facts=batch_boundary.Facts.capture(data,set(band))
    traced=batch_boundary.trace_rings(data,facts.boundary)
    loops,branches=traced.rings,traced.branches
    # Two borders and an annular Euler characteristic: the band has no handle.
    if (branches or {frozenset(r) for r in loops}!={frozenset(rim),frozenset(inner)}
            or len(facts.vertices)+len(band)!=len(facts.edges)):
        return None
    band_source=triangle_source(data,band,sorted(facts.vertices))
    full_source=triangle_source(data,corners,sorted({v for vs in corners.values() for v in vs}))
    full_area=surface_area(full_source)
    if full_area<=0:
        return None
    def recorded(fill: SlottedLayout) -> SlottedLayout:
        layout=fill.layout
        gap=surface_gap(layout,full_source,deadline)
        normalized=gap/full_source.unit
        evidence=candidate_audit.assess('material sections',layout.boundary,layout.points,layout.faces,
            candidate_audit.Parameters(surface_tolerance.get(),fill_score.surface_fit_weight.get(),
                                       None if factor is None else factor*len(members)),
            candidate_audit.terms(raw_gap=gap,width=sqrt(full_area/len(layout.faces)),gap=normalized),
            candidate_audit.Key.of(gap=normalized),(layout.evidence,),fill.slots)
        return SlottedLayout(layout.assessed(evidence),fill.slots)
    outside=[data.point(v) for v in rim]
    inside=[data.point(v) for v in inner]
    try:
        frame = batch_patch.plane(inside,set(inner))
        center, normal = frame.center, frame.normal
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
                     slots[side[0]],slots[end[0]],masks,axes,deadline)
        if fitted is not None:
            return recorded(fitted)
    caps: dict[int,SlottedLayout | None]={}
    for bridged in batch_surface_bridge.bridge(outside,inside,band_source.tree,masks,deadline):
        points,faces=bridged.points,bridged.faces
        count=len(faces)
        if count not in caps:
            caps[count]=radial_sections(data,tuple(inner),cap_faces,center,normal,slots[end[0]],
                masks,axes,max(1.,target-count)/len(cap_faces),spacing,deadline)
        fitted=caps[count]
        if fitted is None:
            continue
        cap_layout,cap_slots=fitted.layout,fitted.slots
        seam=list(range(len(rim),len(rim)+len(inner)))
        local=seam+list(range(len(points),len(points)+len(cap_layout.points)-len(inner)))
        points.extend(Vector(p) for p in cap_layout.points[len(inner):])
        labels=[slots[side[0]]]*len(faces)+list(cap_slots)
        faces.extend(tuple(local[v] for v in f) for f in cap_layout.faces)
        layout=verify(len(rim),points,faces,labels,masks,axes,seam,full_area,full_source,deadline)
        if layout is not None:
            return recorded(layout)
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


def reversal(points: list[Vector],mask: int) -> int | None:
    """The sum of every station and its mirror image when the reflection maps the rim onto
    itself and reverses its direction, as a mirror plane through the rim does."""
    n=len(points)
    images=[reflected(p,mask) for p in points]
    return next((total for total in range(n)
                 if all((image-points[(total-i)%n]).length<=MIRROR_DISTANCE for i,image in enumerate(images))),None)


def rim_grids(points: list[Vector],masks: tuple[int,...]) -> RimGrids:
    """The grids the rim can carry. Each mask is a protected reflection, with one bit for each
    axis it flips."""
    half=len(points)//2
    sums={total%max(half,1) for mask in masks if (total:=reversal(points,mask)) is not None}
    mirror=next(iter(sums)) if len(sums)==1 else None
    # Four rim vertices, two on the plane, leave no grid. Checks refuse those later.
    if mirror is not None and half<=2 and mirror%2==0:
        mirror=None
    return RimGrids(half,mirror)


def grid_corners(points: list[Vector],masks: tuple[int,...]) -> RimCorners:
    """The grid corners at the rim's sharpest turns, among the grids its mirrors allow."""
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
    grids=rim_grids(points,masks)
    if width not in grids.widths(corner):
        # The sharpest corners make no mirrored grid. Both corners of a side turn alike in
        # one that is, and among equal turns the squarest grid wins.
        sharpest,squarest=float('-inf'),0
        for c in range(half):
            for w in grids.widths(c):
                turned,uneven=bends[c]+bends[(c+w)%half],abs(w-n//4)
                if turned>sharpest+1e-5 or turned>=sharpest-1e-5 and uneven<squarest:
                    sharpest,squarest=turned,uneven
                    corner,width=c,w
    return RimCorners(corner,width,bends,grids)


STRAIGHT_CORNER=.5
"""What a grid corner on a straight run of the rim costs, in log aspect ratio."""


def square_corners(points: list[Vector],masks: tuple[int,...],spokes: 'list[Spoke]') -> RimCorners:
    """The grid corners whose cells are squarest, among the grids the rim's mirrors allow.

    Corners belong at the rim's own corners: a grid pays for each of its four that turns less
    than a right angle, so on a rim without corners the shape of the cells decides alone. The
    spokes measure the distance across the surface, through the pole (native
    `surface_inset::square_corners`)."""
    rim=grid_corners(points,masks)
    n,half=len(points),rim.grids.half
    missing=[2.-min(bend,2.) for bend in rim.bends]
    def reach(i: int) -> float:
        return spokes[i%n].lengths[-1]
    # From each vertex and edge middle to the opposite one, in rim order.
    across=[.5*(reach(k//2)+reach((k+1)//2)+reach(k//2+half)+reach((k+1)//2+half)) for k in range(n)]
    best=inf
    corner,width=rim.start,rim.width
    for c in range(half):
        for w in rim.grids.widths(c):
            if w>=half:
                continue
            h=half-w
            x,y=across[(2*(c+w)+h)%n]/w,across[(2*c+w)%n]/h
            cost=abs(log(max(x,1e-30)/max(y,1e-30)))+STRAIGHT_CORNER*(missing[c]+missing[(c+w)%half])
            if cost<best-1e-5:
                best,corner,width=cost,c,w
    return RimCorners(corner,width,rim.bends,rim.grids)

@dataclass(frozen=True,slots=True,order=True)
class Corners:
    """A rectangular grid's first rim corner and its column count, as surface_grid::Corners.

    Ordering compares `corner`, then `width`, in field order.
    """
    corner: int
    width: int


@dataclass(frozen=True,slots=True)
class Partition:
    """A rectangular grid's corners with their side-length cost, as surface_grid::Partition."""
    cost: float
    corners: Corners


def side_costs(border: list[Vector],bends: Sequence[float]) -> Callable[[int,int],Partition]:
    """Rates the four side arcs of a grid, by its corner and width, by how far they stray from
    straight, less its corners' turns."""
    n=len(border)
    half=n//2
    lengths=[0.]
    for i in range(2*n):
        lengths.append(lengths[-1]+(border[(i+1)%n]-border[i%n]).length)
    def side_cost(c: int,width: int) -> Partition:
        corners=(c,c+width,c+half,c+half+width,c+n)
        score=sum(log(max(1.,(lengths[b]-lengths[a])/max(1e-12,(border[b%n]-border[a%n]).length)))
                  for a,b in zip(corners,corners[1:]))
        return Partition(score-.12*(bends[c]+bends[(c+width)%half]),Corners(c,width))
    return side_cost


def returning(outside: Outside,stations: int) -> list[int | None]:
    """The rim station where the flow that leaves the patch at each station comes back to it."""
    found: list[int | None]=[None]*stations
    leaving=Counter(port.vertex for port in outside.ports)
    for port,back in zip(outside.ports,outside.returns):
        # A corner of the patch sends out two flows, and no grid row enters there.
        if back is not None and leaving[port.vertex]==1:
            found[port.vertex]=outside.ports[back].vertex
    return found


def closed_rows(corners: Corners,returns: list[int | None]) -> int:
    """How many rows of a grid meet themselves again after running around the mesh. The two ends
    of a row have the same sum of stations as the corners its sides end at."""
    n=len(returns)
    half=n//2
    count=0
    for station,back in enumerate(returns):
        along=(station-corners.corner)%half
        total=2*corners.corner+corners.width+(half if along<corners.width else 0)
        count+=back is not None and along not in (0,corners.width) and (station+back-total)%n==0
    return count


def closing_corners(border: list[Vector],rim: RimCorners,returns: list[int | None],
                    offered: Sequence[Corners],deadline: float | None) -> Corners | None:
    """The grid that turns the most rows into closed loops, when that is more than each of
    `offered` does. On a leg whose rows wind like a screw thread, its corners sit apart from the
    patch's (native `surface_grid::closing`)."""
    n=len(border)
    half=n//2
    sums=Counter((station+back)%n for station,back in enumerate(returns) if back is not None)
    most=max((closed_rows(c,returns) for c in offered),default=0)
    side_cost=side_costs(border,rim.bends)
    best: Partition | None=None
    for total in sorted(s for s,rows in sums.items() if rows>1):
        for corner in range(half):
            check_deadline(deadline,'closing rows into loops')
            for opposite in (0,half):
                width=(total-2*corner-opposite)%n
                if width not in rim.grids.widths(corner):
                    continue
                found=side_cost(corner,width)
                rows=closed_rows(found.corners,returns)
                if rows>most or best is not None and rows==most and found.cost<best.cost-1e-6:
                    most,best=rows,found
    return None if best is None else best.corners


def grid_partitions(border: list[Vector],rim: RimCorners,deadline: float | None) -> list[Partition]:
    bends,grids=rim.bends,rim.grids
    half=len(border)//2
    side_cost=side_costs(border,bends)
    # A mirrored rim has one width to score for each start, so it can afford every start.
    starts=sorted(range(half),key=lambda c:-bends[c])[:32 if grids.mirror is None else half]
    ranked: list[Partition]=[]
    for c in starts:
        check_deadline(deadline,'ranking rectangular grid corners')
        ranked.extend(side_cost(c,width) for width in grids.widths(c) if width<=half//2)
    # Opposite starts can describe equally good spans on a symmetric rim.
    return sorted(ranked,key=lambda row:(round(row.cost*1e6),row.corners))


def rounded(value: float) -> int:
    """Round half away from zero, as the engine's `f64::round` does."""
    return floor(value+.5) if value>=0 else -floor(.5-value)


def fit_sections(data: MeshData, rim: tuple[int,...], members: set[int], border: list[Vector],
                 wanted: float, slot: int, masks: tuple[int,...], axes: tuple[int,...],
                 deadline: float | None) -> SlottedLayout | None:
    """Place a fresh strip on connected 3D sections between opposite rim arcs.

    Mirrors native surface_grid::fit_sections: each grid column follows one planar section
    of the source from a point on the lower arc to the matching point on the upper arc.
    """
    n=len(border)
    ranked=grid_partitions(border,grid_corners(border,masks),deadline)
    source=triangle_source(data,members,[*rim,*sorted(
        {v for f in members for v in integer_list(data.corners(f))}.difference(rim))])
    eps=perimeter(border)*1e-6
    for partition in ranked[:6]:
        first,height=partition.corners.corner,partition.corners.width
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
            fitted=verify(n,points,faces,[slot]*len(faces),masks,axes,[],source.area,source,
                          deadline)
            if fitted is not None and source_repair.layout_clear(data,rim,members,fitted.layout,deadline):
                return fitted
    return None


@dataclass(frozen=True,slots=True)
class Ear:
    """An odd rim's triangle tip, with the rectangular corners of the even rim that remains,
    or None to inset it."""
    tip: int
    corners: Corners | None


def odd_inset(data: MeshData,rim: tuple[int,...],members: set[int],loops: Loops,masks: tuple[int,...],
              axes: tuple[int,...],deadline: float | None,
              wanted: float | None = None) -> OddInset:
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
    best: Inset | None=None
    limited=False
    ears=sorted(range(n),key=lambda i:(-turn(i),i))
    def candidates() -> Iterable[Ear]:
        yield from (Ear(k,None) for k in ears)
        if (loops is AUTOMATIC or loops==0) and not masks and n>3:
            for k in ears:
                core=border[:k]+border[k+1:]
                yield from (Ear(k,p.corners) for p in grid_partitions(core,grid_corners(core,masks),deadline)[:8])
    outside=source_repair.outside(data,rim,members,deadline)
    request=fill_score.Request() if wanted is None else fill_score.Request.density(wanted)
    placed: fill_score.Rank | None=None
    trials=iter(candidates())
    while True:
        try:
            ear=next(trials)
            k,rectangular=ear.tip,ear.corners
            check_deadline(deadline,'fitting a grid inside an odd rim')
            points=list(border)
            faces: list[tuple[int,...]]=[]
            count=0
            parent=None
            if n>3:
                even=rim[:k]+rim[k+1:]
                if rectangular is not None:
                    core=[data.point(v) for v in even]
                    corner,width=rectangular.corner,rectangular.width
                    cells: list[tuple[int,...]]=[]
                    _ = cap([(corner+i)%len(core) for i in range(len(core))],core,cells,width)
                    for i in range(len(even),len(core)):
                        hit=nearest_point(source.tree,core[i]).location
                        if hit is None:
                            raise CircleRetry('Could not place the rectangular core on the surface.')
                        core[i]=hit
                    inner=Patch(len(even),tuple((p.x,p.y,p.z) for p in core),tuple(cells))
                elif wanted is None:
                    counted=inset_counted(data,even,members,True,loops,masks,axes,deadline)
                    inner,count=counted.layout,counted.loops
                else:
                    core_count=max(1.,wanted-1.)
                    def ringed(layers: int, even: tuple[int,...]=even, core_count: float=core_count) -> Patch:
                        return inset(data,even,members,True,layers,masks,axes,deadline,core_count)
                    inner=fit_inset_density(len(even),core_count,ringed)
                parent=inner.evidence
                points.extend(Vector(p) for p in inner.points[n-1:])
                faces.extend(tuple(v if v<k else v+1 for v in face) for face in inner.faces)
            faces.append(((k-1)%n,k,(k+1)%n))
            result=verify(n,points,faces,[],masks,axes,[],size,source,deadline,required=True)
            assert result is not None
            if not source_repair.layout_clear(data,rim,members,result.layout,deadline):
                raise CircleRetry('The replacement would cross an unselected face.')
            layout: Patch=result.layout if parent is None else result.layout.assessed(parent)
            if best is None:
                best=Inset(layout,count)  # Keep a verified placement if sampling times out.
            rating=fill_rating.rated(source,layout,outside,request,deadline)
            if placed is None or rating.rank<placed:
                placed=rating.rank
                best=Inset(rating.assessed(layout,'inset placement'),count)
            if fill_refinement.first_only.get():
                break
            deadline=fill_refinement.deadline(deadline)
        except StopIteration:
            break
        except CalculationLimit:
            if best is None:
                raise
            limited=True
            break
        except CircleRetry as error:
            first=first or error
    if best is None and loops is AUTOMATIC and not masks and 3<n<=STRIP_MAX_RIM and not limited:
        strip=rim_strip(data,rim,members,(),axes,source,deadline)
        if strip is not None:
            return OddInset(Inset(strip,0),False)
    if best is not None:
        return OddInset(best,limited)
    raise first or CircleRetry('No odd-rim grid passed the checks on the original surface.')


def exterior_join(data: MeshData, rim: tuple[int,...], members: set[int], masks: tuple[int,...]
                  ) -> Callable[[Patch,float | None],Patch | None]:
    """Repair a generated fill's crossings with the kept exterior, as LayoutBoundary.join."""
    def join(layout: Patch, deadline: float | None) -> Patch | None:
        return source_repair.join_material(data,rim,members,layout,(0,)*len(layout.faces),masks,
                                           None,deadline)
    return join


def manual_inset(data: MeshData,rim: tuple[int,...],members: set[int],grid: bool,loops: Loops,
                 masks: tuple[int,...],axes: tuple[int,...],deadline: float | None,
                 allow_tris: bool=False, *, sector: bool=False, direct: bool=False) -> Inset:
    """An inset, or a fill without rings where the shape of the border allows a better one or
    leaves no room for an inset (native `row_source::inset_layouts`)."""
    def ringed() -> Inset:
        return ringed_inset(data,rim,members,grid,loops,masks,axes,deadline,allow_tris,
                            sector=sector,direct=direct)
    if loops is not AUTOMATIC and loops>0 or sector or not members or len(rim)<4 or len(rim)%2:
        return ringed()
    def surface() -> Surface:
        interior={v for f in members for v in integer_list(data.corners(f))}.difference(rim)
        return triangle_source(data,members,[*rim,*sorted(interior)])
    try:
        inset=ringed()
    except CircleRetry as refused:
        # A mirror-plane refusal names its own remedy.
        if Reason.SEAM_CROSSING in refused.reasons:
            raise
        strip=rim_strip(data,rim,members,masks,axes,surface(),deadline)
        if strip is None:
            raise
        return Inset(strip,0)
    if not grid or loops is AUTOMATIC:
        return inset
    # A plain grid follows the rows around the border where they fit together.
    try:
        source,outside=surface(),source_repair.outside(data,rim,members,deadline)
        rows=exterior_front(data,rim,members,outside,masks,axes,None,source,deadline)
        if rows is None:
            return inset
        old,new=(fill_rating.rated(source,layout,outside,fill_score.Request(),deadline).rank
                 for layout in (inset.layout,rows))
    except (CircleRetry,CalculationLimit):
        return inset
    return Inset(rows,0) if new<old else inset


def ringed_inset(data: MeshData,rim: tuple[int,...],members: set[int],grid: bool,loops: Loops,
                 masks: tuple[int,...],axes: tuple[int,...],deadline: float | None,
                 allow_tris: bool, *, sector: bool, direct: bool) -> Inset:
    if grid and allow_tris and len(rim)%2:
        return odd_inset(data,rim,members,loops,masks,axes,deadline).inset
    if not (direct or sector) and members and len(rim)>=4 and len(rim)%2==0:
        facts=batch_boundary.Facts.capture(data,members)
        if (len(facts.vertices)+len(members)==len(facts.edges)+1 and
                batch_boundary.ring_edges(data,list(rim),facts.boundary)==facts.boundary):
            if perimeter([data.point(v) for v in rim])>0:
                # An ordinary inset that already follows the source is kept; whole-disk contours
                # replace it only with a closer fit.
                incumbent: Inset | None=None
                interior=sorted(facts.vertices.difference(rim))
                surface=triangle_source(data,members,[*rim,*interior])
                now=monotonic()
                probe=None if deadline is None else now+(deadline-now)*.2
                try:
                    incumbent=inset_counted(data,rim,members,grid,loops,masks,axes,
                                            probe,sweep=True)
                    if covers(incumbent.layout,surface.area,surface,deadline):
                        return incumbent
                except (CircleRetry,CalculationLimit):
                    incumbent=None
                # The rim's own normal orients any mirrored meridians.
                try:
                    fitted=transverse_rows(data,rim,members,Vector(),masks,axes,None,1,
                                           deadline,RowInset(grid,loops))
                except CalculationLimit:
                    if incumbent is None:
                        raise
                    return incumbent
                except CircleRetry:
                    fitted=None
                if fitted is not None:
                    if incumbent is not None:
                        try:
                            if (surface_gap(fitted.fill,surface,deadline)
                                    >=surface_gap(incumbent.layout,surface,deadline)):
                                return incumbent
                        except (CircleRetry,CalculationLimit):
                            return incumbent
                    return Inset(fitted.fill,fitted.rows)
                if incumbent is not None:
                    return incumbent
    try:
        return inset_counted(data,rim,members,grid,loops,masks,axes,deadline,sweep=True)
    except CircleRetry as refusal:
        first=refusal
        rings=0 if loops is AUTOMATIC else loops
        if rings>0 and members:
            fitted=inset_cap_rows(data,rim,members,grid,rings,masks,axes,deadline)
            if fitted is not None:
                return Inset(fitted,rings)
        if not grid or rings>0 or len(rim)<4 or len(rim)%2 or not members:
            raise
        facts=batch_boundary.Facts.capture(data,members)
        if (len(facts.vertices)+len(members)!=len(facts.edges)+1 or
                batch_boundary.ring_edges(data,list(rim),facts.boundary)!=facts.boundary):
            raise
    border=[data.point(v) for v in rim]
    rim_corners=grid_corners(border,masks)
    bends=rim_corners.bends
    partitions=grid_partitions(border,rim_corners,deadline)
    if sector:
        # Compare the strongest corners with pairs of similarly turning rails.
        half=len(border)//2
        def imbalance(entry: Partition) -> float:
            start,width=entry.corners.corner,entry.corners.width
            return abs(bends[start]-bends[(start+width)%half])
        partitions=list(dict.fromkeys(pair for group in zip(partitions,sorted(partitions,key=imbalance),strict=True)
                                      for pair in group))
        orders: tuple[list[Partition],...]=(partitions,)
    else:
        half=len(border)//2
        turns=sorted(partitions,key=lambda row:-min(bends[row.corners.corner],
                                                     bends[(row.corners.corner+row.corners.width)%half]))
        orders=(turns,partitions)
    tried: set[Corners]=set()
    best: Patch | None=None
    placed: fill_score.Rank | None=None
    guide=triangle_source(data,members,[*rim,*sorted(facts.vertices.difference(rim))])
    outside=source_repair.outside(data,rim,members,deadline)
    # The first grid that fits from each order competes.
    for order in orders:
        for partition in order:
            fixed=partition.corners
            if fixed in tried:
                continue
            tried.add(fixed)
            candidate=None
            try:
                candidate=intrinsic_rows(data,rim,members,[],masks,axes,None,deadline,
                                         fixed_corners=fixed)
                if candidate is None:
                    continue
                if sector:
                    return Inset(candidate.layout,0)
                rating=fill_rating.rated(guide,candidate.layout,outside,fill_score.Request(),deadline)
            except CalculationLimit:
                if best is not None:
                    return Inset(best,0)
                if candidate is not None:
                    return Inset(candidate.layout,0)
                raise
            if placed is None or rating.rank<placed:
                best,placed=rating.assessed(candidate.layout,'regular grid'),rating.rank
            if fill_refinement.first_only.get() and rating.rank.clean:
                return Inset(best or candidate.layout,0)
            break
    if best is not None:
        return Inset(best,0)
    # A mirror-plane refusal names its own remedy; keep it over the general report.
    if Reason.SEAM_CROSSING in first.reasons:
        raise first
    raise CircleRetry('No tested rectangular grid passed the checks on the original surface.')


def inset_cap_rows(data: MeshData,rim: tuple[int,...],members: set[int],grid: bool,loops: int,
                   masks: tuple[int,...],axes: tuple[int,...],
                   deadline: float | None) -> Patch | None:
    """Fit rings using the generated cap's local interior directions."""
    try:
        base=manual_inset(data,rim,members,grid,0,masks,axes,deadline).layout
    except CircleRetry:
        return None
    return add_cap_rows(data,rim,members,base,loops,masks,axes,deadline)


def retarget_cap(data: MeshData,rim: tuple[int,...],members: set[int],base: Patch,target: float,
                 masks: tuple[int,...],axes: tuple[int,...],deadline: float | None) -> Patch:
    """An Inset Grid cap with rings added or quads merged toward `target` faces, or the cap
    itself (native `retarget_cap`)."""
    n=len(rim)
    count=len(base.faces)
    try:
        pinned=False
        if len(base.points)==n and count>1:
            vertices=sorted({v for f in members for v in integer_list(data.corners(f))})
            source=triangle_source(data,members,vertices)
            pinned=surface_gap(base,source,deadline)>surface_tolerance.get()*sqrt(source.area/max(1.,target))
        if target>count or pinned:
            layers=max(int(pinned),rounded((target-count)/n))
            fitted=add_cap_rows(data,rim,members,base,layers,masks,axes,deadline) if layers>0 else None
        elif target+.5<count and all(len(face)==4 for face in base.faces):
            vertices=sorted({v for f in members for v in integer_list(data.corners(f))})
            source=triangle_source(data,members,vertices)
            coarsened=coarsen_rows(base,source,[],masks,axes,target,deadline)
            fitted=None if coarsened is None else coarsened.layout
        else:
            fitted=None
    except (CircleRetry,CalculationLimit):
        fitted=None
    return base if fitted is None else fitted


def add_cap_rows(data: MeshData,rim: tuple[int,...],members: set[int],base: Patch,loops: int,
                 masks: tuple[int,...],axes: tuple[int,...],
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
                    found=nearest_normal(source.tree,a)
                    offset=directions[i]-a
                    if found is not None and min(
                            found.normal.cross(edge).dot(offset) for edge in (before,after))<=0:
                        directions[i]=a+found.normal.cross(before+after).normalized()*offset.length
                for i in range(n,len(points)):
                    hit=nearest_point(source.tree,mix(points[i],directions[i],.35)).location
                    if hit is not None:
                        points[i]=hit
            for width in (.8,.5,.25,.125):
                for projection in (1.,) if project_rows.get() else (1.,.5,0.):
                    trial=points[:n]
                    for layer in range(1,loops+1):
                        for a,b in zip(points[:n],directions[:n],strict=True):
                            check_deadline(deadline,'fitting concentric rows')
                            p=mix(a,b,width*layer/loops)
                            hit=nearest_point(source.tree,p).location if projection else None
                            trial.append(mix(p,hit,projection) if hit is not None else p)
                    trial.extend(points[n:])
                    checked=verify(n,trial,faces.copy(),[],masks,axes,[],
                                   source.area,source,deadline)
                    if checked is None or not source_repair.layout_clear(
                        data,rim,members,checked.layout,deadline):
                        continue
                    # The first checked fill serves when nothing is measured.
                    best=best or checked.layout
                    distance=surface_gap(checked.layout,source,deadline)
                    if distance<=surface_tolerance.get()*sqrt(source.area/len(faces)):
                        return checked.layout
                    if distance<gap:
                        gap,best=distance,checked.layout
    except CalculationLimit:
        if best is None:
            raise
    return best


@dataclass(frozen=True,slots=True)
class TriangleSide:
    """The triangle last seen along an edge: its corner vertices and unit normal."""
    corners: tuple[int,...]
    normal: Vector


@dataclass(frozen=True,slots=True)
class GridRank:
    """A grid layout assessed for the grid search, with the key that ranks it."""
    key: candidate_audit.Key
    layout: Patch


# Sorted by `count_error` magnitude, then transition size, then ring count (see intrinsic_rows).
@dataclass(frozen=True,slots=True)
class GridSpec:
    """A grid template to try: its face-count error, its transition widths along x and y,
    its ring count, whether its rings are uniform and whether the transition is inner."""
    count_error: float
    x_transition: int
    y_transition: int
    rings: int
    uniform: bool
    inner: bool
    coarser: bool=False
    """The transition merges three rim edges into one instead of splitting them."""


def coarser_specs(w: int, h: int, target: float) -> list[GridSpec]:
    """Up to eight grids of larger cells than the rim's for `target` faces: those whose count the
    score charges nothing for or least, then those with the squarest cells (native `coarser_specs`)."""
    def order(spec: GridSpec) -> tuple[float,float,int]:
        x,y,k=spec.x_transition,spec.y_transition,spec.rings
        return (fill_score.density_miss(density_band.coarser_count(w,h,x,y,k,uniform=spec.uniform),target),
                abs(log((w-2*x)*h/((h-2*y)*w))),k)
    specs: list[GridSpec]=[]
    for x in range(density_band.most_merges(w)+1):
        for y in range(density_band.most_merges(h)+1):
            if not x+y:
                continue
            for uniform in (True,False):
                for k in range(1 if uniform else 2,9):
                    count=density_band.coarser_count(w,h,x,y,k,uniform=uniform)
                    specs.append(GridSpec(count-target,x,y,k,uniform,False,coarser=True))
    return sorted(specs,key=order)[:8]


def spread_turns(layout: Patch,source: Surface,masks: tuple[int,...],axes: tuple[int,...],
                 deadline: float | None) -> Patch | None:
    """Distribute sharp turns on the guide using the area-weighted normal gradient."""
    points=[Vector(p) for p in layout.points]
    rim=layout.boundary
    maps=None
    passes=min(24,4096//len(layout.faces))
    for iteration in range(passes+1):
        moves=[Vector() for _ in points]
        sides: dict[tuple[int,int],TriangleSide]={}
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
                    sides[key]=TriangleSide(ids,normal)
                    if previous is None:
                        continue
                    other,n=previous.corners,previous.normal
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
            result=verify(rim,points,list(layout.faces),[],masks,axes,[],source.area,source,deadline)
            return None if result is None else result.layout
        if iteration==passes:
            break
        if maps is None:
            maps=reflection_maps(layout,masks,MIRROR_DISTANCE,deadline)
            if maps is None:
                return None
        for j in range(rim,len(points)):
            if moves[j].length_squared:
                hit=nearest_point(source.tree,points[j]+.12*moves[j]).location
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


@dataclass(frozen=True,slots=True)
class GridCount:
    """A grid search for a Density request's face count (native
    `surface_grid::GridRequest::Count`)."""
    faces: float


@dataclass(frozen=True,slots=True)
class GridSquare:
    """A grid search for cells `spacing` times as deep as the rim's edges are long. No face
    count is aimed at: it follows from the rim and the shape of the cells (native
    `surface_grid::GridRequest::Square`)."""
    spacing: int


class InsetBuilds(dict[int,'Patch | CircleRetry']):
    """The inset grids one search has built, by ring count (native `InsetBuilds`)."""
    square: int | None = None
    """How many rings of square cells the surface holds, once measured."""
    ground: Ground | None = None
    """The replaced surface prepared for grid fields, which every corner pair shares."""


def intrinsic_rows(data: MeshData,rim: tuple[int,...],members: set[int],slots: list[int],
                   masks: tuple[int,...],axes: tuple[int,...],request: GridCount | GridSquare | None,
                   deadline: float | None, *,
                   fixed_corners: Corners | None=None,
                   insets: InsetBuilds | None=None) -> SlottedLayout | None:
    # An inset grid depends on neither the grid corners nor the requested count, so the
    # corner pairs of one search share each ring count's build (native `InsetBuilds`).
    # An interrupted build is not kept.
    insets=InsetBuilds() if insets is None else insets
    wanted=request.faces if isinstance(request,GridCount) else None
    border=[data.point(v) for v in rim]
    rim_corners=grid_corners(border,masks)
    corner,w=rim_corners.start,rim_corners.width
    n=len(rim)
    manual_core=w*(n//2-w)
    corners={f:integer_list(data.corners(f)) for f in sorted(members)}
    outside=source_repair.outside(data,rim,members,deadline)
    vertices=[*rim,*sorted({v for face in corners.values() for v in face}-set(rim))]
    source=triangle_source(data,corners,vertices)
    asked=(fill_score.Request.coarseness(request.spacing,source.unit) if isinstance(request,GridSquare) else
           fill_score.Request.density(wanted))
    if (bounds:=grid_interval.get()) is not None:
        asked=replace(asked,range=bounds.counts(len(members)))
    def rank_grid(layout: Patch,stage: str,parent: Patch | None=None) -> GridRank:
        rating=fill_rating.rated(source,layout,outside,asked,deadline)
        return GridRank(rating.rank.key(),rating.assessed(layout,stage,() if parent is None else (parent.evidence,)))
    if fixed_corners is None and request is not None:
        best_key: candidate_audit.Key | None=None
        cheapest=grid_partitions(border,rim_corners,deadline)[0].corners
        best_grid=None
        pairs=list(dict.fromkeys((Corners(corner,w),cheapest)))
        looped=closing_corners(border,rim_corners,returning(outside,n),pairs,deadline)
        for pair in pairs if looped is None else (*pairs,looped):
            grid=None
            try:
                grid=intrinsic_rows(data,rim,members,slots,masks,axes,request,deadline,
                                    fixed_corners=pair,insets=insets)
                if grid is not None:
                    ranked=rank_grid(grid.layout,"grid partition")
                    if best_key is None or ranked.key<best_key:
                        best_key,best_grid=ranked.key,SlottedLayout(ranked.layout,grid.slots)
            except CalculationLimit:
                if best_grid is not None:
                    return best_grid
                if grid is not None:
                    # The fixed-corner search already scored and checked this layout.
                    return grid
                raise
        if whole_grid.get() and best_grid is not None:
            layout,labels=best_grid.layout,best_grid.slots
            try:
                proposal=spread_turns(layout,source,masks,axes,deadline)
                if proposal is not None:
                    spread=rank_grid(proposal,'grid turn redistribution',parent=layout)
                    if ((best_key is None or spread.key<best_key)
                            and source_repair.layout_clear(data,rim,members,spread.layout,deadline)):
                        return SlottedLayout(spread.layout,labels)
            except (CalculationLimit,CircleRetry):
                pass
        return best_grid
    if fixed_corners is not None:
        corner,w=fixed_corners.corner,fixed_corners.width
    h=n//2-w
    target=w*h if wanted is None else wanted
    if target>65536 or w*h>65536:
        return None
    area=surface_area(source)
    best: SlottedLayout | None=None
    score: candidate_audit.Key | None=None
    def offer(layout: Patch, parent: Patch | None=None) -> None:
        nonlocal best,score
        count=len(layout.faces)
        physical=0. if wanted is None else density_error(layout,area/wanted)
        ranked=rank_grid(layout,"surface grid",parent)
        rating,layout=ranked.key,ranked.layout
        if score is None or rating<score:
            if not source_repair.layout_clear(data,rim,members,layout,deadline):
                return
            score=rating
            best=SlottedLayout(layout,(slots[0] if slots else 0,)*count)
        # Compare a short projected redistribution before discarding a grid
        # whose initial placement, rather than connectivity, caused the skew.
        # Within the interval when one is set, otherwise within the surface target.
        within=rating.part('outside_interval' if grid_interval.get() is not None else 'excess')==0.
        if (parent is None and whole_grid.get() and wanted is not None and physical>log(1.25) and within
                and abs(count-target)<.16*target):
            try:
                proposal=balance_area(layout,source,masks,axes,deadline,.2,min(15,4096//count))
                if proposal is not None:
                    offer(proposal,layout)
            except CircleRetry:
                pass
    regular=0
    try:
        if request is not None:
            if isinstance(request,GridSquare):
                # As many rings as hold square cells, or every `spacing`th of them.
                if insets.square is None:
                    try:
                        found=inset_counted(data,rim,members,True,AUTOMATIC,masks,axes,deadline)
                        insets[found.loops],insets.square=found.layout,found.loops
                    except CircleRetry:
                        insets.square=0
                regular=round(insets.square/max(request.spacing,1))
            else:
                regular=max(0,round((target-manual_core)/n))
            def distance(k: int) -> float:
                return abs(k-regular) if wanted is None else abs(manual_core+k*n-target)
            for k in sorted({0,regular,max(0,regular-1),regular+1},key=lambda k:(distance(k),k)):
                if manual_core+k*n<=65536:
                    if k not in insets:
                        try:
                            insets[k]=inset(data,rim,members,True,k,masks,axes,deadline)
                        except CircleRetry as refusal:
                            insets[k]=refusal
                    built=insets[k]
                    if isinstance(built,CircleRetry):
                        continue
                    try:
                        offer(built)
                    except CircleRetry:
                        pass
        def at(i: int) -> int:
            return (corner+i)%n
        # Rows cross the grid from its lower rim arc to the opposite one, on the 3D surface.
        if insets.ground is None:
            shape=data.surface(members)
            polygons=shape.polygons()
            order=[*rim,*sorted({v for f in polygons for v in f}-set(rim))]
            local={v:i for i,v in enumerate(order)}
            insets.ground=ground([shape.data.point(v) for v in order],
                [tuple(local[v] for v in f) for f in polygons],(),deadline)
        surface=SurfaceField.open(insets.ground,
            [at(i) for i in range(w+1)],[at(2*w+h-i) for i in range(w+1)],
            ([SideStation(at(n-j),j/h) for j in range(h+1)],[SideStation(at(w+j),j/h) for j in range(h+1)]),
            deadline)
        specs: list[GridSpec]=[]
        specs.append(GridSpec(w*h-target,0,0,0,True,False))
        if isinstance(request,GridSquare):
            # The plain grid with a ring more or fewer than square cells need, and wider cores
            # reached through a transition on the first or the last ring.
            for xp in range(min(3,w//2)+1):
                for yp in range(min(3,h//2)+1):
                    cw,ch=w+2*xp,h+2*yp
                    first=cw*ch+n+2*(xp+yp)
                    for k in range(max(1,regular-1),regular+2):
                        for inner,stride in ((False,2*(cw+ch)),(True,n)):
                            if inner and (not xp+yp or k<2 or not whole_grid.get()):
                                continue
                            count=first+(k-1)*stride
                            if count<=65536:
                                specs.append(GridSpec(count-target,xp,yp,k,True,inner))
        if wanted is not None:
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
                            specs.append(GridSpec(count-target,xp,yp,late,True,True))
                    stride=2*(cw+ch)
                    near=max(0,round((target-first)/stride))+1
                    for k in range(max(1,near-1),near+2):
                        count=first+(k-1)*stride
                        if count<=65536:
                            specs.append(GridSpec(count-target,xp,yp,k,True,False))
            for xp in range(min(w//2,12)+1):
                for yp in range(min(h//2,12)+1):
                    for k,count in enumerate(density_band.counts(w,h,xp,yp),1):
                        if k>1:
                            specs.append(GridSpec(count-target,xp,yp,k,False,False))
                        if count>=target:
                            break
        if wanted is None:
            # The fewest extra turns first, then the ring count nearest square cells.
            specs.sort(key=lambda s:(s.x_transition+s.y_transition,abs(s.rings-regular) if s.rings else 0,
                                     s.rings,s.inner))
        else:
            specs.sort(key=lambda s:(abs(s.count_error),s.x_transition+s.y_transition,s.rings))
        chosen=specs[:8]
        if wanted is not None and w*h<target and not any(spec.rings==0 for spec in chosen):
            chosen.append(GridSpec(w*h-target,0,0,0,True,False))
        if wanted is not None and target*source.unit*source.unit<area:
            chosen.extend(coarser_specs(w,h,target))
        for spec in chosen:
            xp,yp,k,uniform,inner=spec.x_transition,spec.y_transition,spec.rings,spec.uniform,spec.inner
            layout=(density_band.coarser(w,h,xp,yp,k,uniform=uniform) if spec.coarser else
                    density_band.template(w,h,xp,yp,k,uniform=uniform,inner_transition=inner) if k else template(w,h))
            points=border.copy()
            try:
                for u,v in layout.uv[n:]:
                    check_deadline(deadline,'placing inset rows on the source')
                    points.append(Vector(surface.place(u,v,deadline)))
            except CircleRetry:
                continue
            faces=[tuple((v+corner)%n if v<n else v for v in f) for f in layout.faces]
            fitted=verify(n,points,faces,[],masks,axes,[],area,source,deadline)
            if fitted is not None:
                # Offered first: running out of time while refining must not lose it.
                offer(fitted.layout)
                if not k and w*h<target:
                    refined=refine_generated_rows(fitted.layout,source,masks,axes,target,deadline)
                    if refined is not None:
                        offer(refined)
    except CircleRetry:
        pass
    except geometry_core.CalculationLimit:
        if best is None:
            raise
    return best


def inset(data: MeshData, rim: tuple[int,...], members: set[int], grid: bool, loops: int,
          masks: tuple[int,...], axes: tuple[int,...], deadline: float | None, target: float | None = None) -> Patch:
    return inset_counted(data,rim,members,grid,loops,masks,axes,deadline,target).layout


def spoke_point(spoke: 'Spoke',distance: float) -> Vector:
    """The point `distance` along a spoke."""
    path,lengths=spoke.path,spoke.lengths
    i=min(len(path)-1,max(1,bisect_left(lengths,distance)))
    return mix(path[i-1],path[i],(distance-lengths[i-1])/max(lengths[i]-lengths[i-1],1e-30))


@dataclass(frozen=True,slots=True)
class SquareRings:
    """How many rings of square cells fit between the rim and each share of the spokes
    (native `surface_inset::SquareRings`)."""
    end: float
    """The sampled share where the measurement stops."""
    counts: list[float]
    """The rings that fit from the rim to each evenly spaced sample up to `end`."""
    widths: list[float]
    """The width of a ring's cells at each sample, as a share of the spokes."""

    @classmethod
    def measure(cls,spokes: 'list[Spoke]',end: float,deadline: float | None) -> Self:
        """A ring cell is as deep as it is wide when its step equals its width. One step serves
        every spoke, so the cells are square in the geometric mean over the ring."""
        samples=64
        counts: list[float]=[]
        widths: list[float]=[]
        before=0.
        for k in range(samples+1):
            check_deadline(deadline,'fitting concentric row spacing')
            ring=[spoke_point(spoke,end*k/samples*spoke.lengths[-1]) for spoke in spokes]
            logs=0.
            for i,spoke in enumerate(spokes):
                j=(i+1)%len(spokes)
                depth=spoke.lengths[-1]+spokes[j].lengths[-1]
                logs+=log(max(.5*depth/max((ring[i]-ring[j]).length,depth*1e-6,1e-30),1e-30))
            rate=exp(logs/len(spokes))
            counts.append(counts[-1]+.5*(before+rate)*end/samples if counts else 0.)
            before=rate
            widths.append(1/rate)
        return cls(end,counts,widths)

    def share(self,rings: float) -> float:
        """The share that `rings` rings reach."""
        samples=len(self.counts)-1
        k=min(samples,max(1,bisect_left(self.counts,rings)))
        a,b=self.counts[k-1],self.counts[k]
        return self.end*(k-1+max(0.,min(1.,(rings-a)/max(b-a,1e-30))))/samples

    def width(self,share: float) -> 'Width':
        scale=(len(self.widths)-1)/self.end
        k=min(int(share*scale),len(self.widths)-2)
        a,b=self.widths[k],self.widths[k+1]
        return Width(a+(share*scale-k)*(b-a),(b-a)*scale)

    def spread(self,count: int,end: float,deadline: float | None) -> list[float]:
        """The shares of `count` rings too few to be square all the way to the pole. Every ring,
        and the fan inside them as the last one, is as nearly as deep as it is wide as the least
        sum of squared differences allows. That sum is also each cell's stretch weighted by its
        area, so square outer rings cannot leave all the stretch to a large fan. The last ring
        stays outside `end`. Measured to the pole."""
        rings=self.balanced([i/(count+1) for i in range(count+2)],deadline)
        if rings[count]>end:
            rings=[*self.balanced([end*i/count for i in range(count+1)],deadline),1.]
        return rings

    def balanced(self,rings: list[float],deadline: float | None) -> list[float]:
        """Move the shares between the first and last to the least squared difference between
        each ring's depth and its width, by damped Gauss-Newton steps."""
        rounds,halvings=32,20
        free=len(rings)-2
        def cost(rings: list[float]) -> float:
            return sum((b-a-self.width(.5*(a+b)).value)**2 for a,b in pairwise(rings))
        current=cost(rings)
        for _ in range(rounds):
            check_deadline(deadline,'fitting concentric row spacing')
            # The normal equations are tridiagonal: a ring meets only its two neighbors.
            diagonal,beside,moves=[1e-12]*(free+2),[0.]*(free+2),[0.]*(free+2)
            for i in range(1,free+2):
                width=self.width(.5*(rings[i-1]+rings[i]))
                miss=rings[i]-rings[i-1]-width.value
                inner,outer=1-.5*width.slope,-1-.5*width.slope
                diagonal[i]+=inner*inner
                diagonal[i-1]+=outer*outer
                beside[i]=inner*outer
                moves[i]-=inner*miss
                moves[i-1]-=outer*miss
            for i in range(2,free+1):
                factor=beside[i]/diagonal[i-1]
                diagonal[i]-=factor*beside[i]
                moves[i]-=factor*moves[i-1]
            moves[0]=moves[-1]=0.
            for i in range(free,0,-1):
                moves[i]=(moves[i]-(beside[i+1]*moves[i+1] if i<free else 0.))/diagonal[i]
            for halving in range(halvings):
                trial=[r+m*.5**halving for r,m in zip(rings,moves)]
                reached=cost(trial)
                if reached<current and all(a<b for a,b in pairwise(trial)):
                    break
            else:
                break
            settled=current-reached<=current*1e-9
            rings,current=trial,reached
            if settled:
                break
        return rings


@dataclass(frozen=True,slots=True)
class Width:
    """A cell width between two samples and how fast it changes there (native
    `surface_inset::Width`)."""
    value: float
    slope: float


def ring_shares(spokes: 'list[Spoke]', count: int, end: float, fan: float | None, follow: bool,
                deadline: float | None) -> list[float]:
    """The share of every spoke's length at which each ring crosses it, from the rim to the pole.

    The spokes share one value per ring, because a ring whose points moved separately would
    zigzag between its neighbors. Cells are square where `count` rings reach `end`, and evenly
    flatter where more are asked for. Where fewer are asked for than automatic Loops would fit
    before `fan`, the rings and the fan share the depth left over (`SquareRings.spread`); a grid,
    without `fan`, takes it up in its core. With `follow`, each ring then moves toward bends to reduce the largest
    sampled chord error on either side of it over all spokes, by at most a quarter of the
    distance to its neighbor so that its cells stay close to square (native
    `surface_inset::ring_shares`)."""
    steps,travel=8,2
    squares=SquareRings.measure(spokes,end,deadline)
    if fan is not None and fan>0 and count<round(SquareRings.measure(spokes,fan,deadline).counts[-1]):
        rings=SquareRings.measure(spokes,1.,deadline).spread(count,end,deadline)
    else:
        step=min(1.,squares.counts[-1]/max(count,1))
        rings=[*(squares.share(step*i) for i in range(count+1)),1.]
    if not follow:
        return rings
    even=rings.copy()
    def spoke_gap(spoke: 'Spoke', start: float, end: float) -> float:
        path,lengths=spoke.path,spoke.lengths
        a,b=start*lengths[-1],end*lengths[-1]
        pa=spoke_point(spoke,a)
        chord=spoke_point(spoke,b)-pa
        squared=chord.length_squared
        worst=0.
        for j in range(bisect_left(lengths,a),bisect_left(lengths,b)):
            u=max(0.,min(1.,(path[j]-pa).dot(chord)/squared)) if squared else 0.
            worst=max(worst,(path[j]-(pa+chord*u)).length_squared)
        return worst
    def gap(start: float, end: float) -> float:
        return max(spoke_gap(spoke,start,end) for spoke in spokes)
    longest=max(spoke.lengths[-1] for spoke in spokes)
    for order in (range(1,count+1),range(count,0,-1)):
        for i in order:
            check_deadline(deadline,'fitting concentric row spacing')
            a,t,b=rings[i-1:i+2]
            spacing=even[i]-even[i-1]
            best=max(gap(a,t),gap(t,b))
            for offset in range(-travel,travel+1):
                q=even[i]+spacing*offset/steps
                if q<=a or q>=b:
                    continue
                error=max(gap(a,q),gap(q,b))
                if error+longest*longest*1e-12<best:
                    rings[i],best=q,error
    return rings

def cap_ring(border: list[Vector], pole: Vector, source: Surface, area: float,
             deadline: float | None) -> list[Vector] | None:
    def normal(point: Vector) -> Vector:
        check_deadline(deadline,'fitting concentric walls')
        found=nearest_normal(source.tree,point)
        assert found is not None
        return found.normal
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
        distance=nearest_point(source.tree,q).distance
        if abs(t)<=epsilon or distance is None or distance>epsilon:
            return None
        ring.append(q)
    return ring


@dataclass(frozen=True,slots=True)
class Spoke:
    """A surface path from a rim vertex to the pole, with the cumulative length at each point."""
    path: list[Vector]
    lengths: list[float]


def inset_counted(data: MeshData, rim: tuple[int,...], members: set[int], grid: bool, loops: Loops,
                  masks: tuple[int,...], axes: tuple[int,...], deadline: float | None,
                  target: float | None = None, *, center_pole: bool = True,
                  sweep: bool = False, reduce: bool = False) -> Inset:
    """The fitted layout with the ring count it uses, which automatic Loops chooses."""
    def fit() -> Inset:
        return fit_inset(data,rim,members,grid,loops,masks,axes,deadline,target,
                         center_pole=center_pole,sweep=sweep,reduce=reduce)
    if target is not None or reduce:
        return fit()
    vertices=sorted({v for f in members for v in integer_list(data.corners(f))})
    asked=InsetRequest(rim,grid,loops,masks,axes,center_pole,sweep,fill_refinement.first_only.get(),
        prefer_closer_rows.get(),Scoring(surface_tolerance.get(),candidate_audit.requested_target.get(),
            fill_score.surface_fit_weight.get(),candidate_audit.weights.get(),exact_gap.get(),
            fill_score.fan_requested.get()),frozenset(replaced_with(data,members)))
    return triangle_source(data,members,vertices).checks.inset(asked,deadline,fit)


def fit_inset(data: MeshData, rim: tuple[int,...], members: set[int], grid: bool, loops: Loops,
              masks: tuple[int,...], axes: tuple[int,...], deadline: float | None,
              target: float | None, *, center_pole: bool, sweep: bool, reduce: bool) -> Inset:
    # Only a target makes the core search below exhaustive, and so worth remembering. The
    # refusal holds for one surface tolerance: a looser one can admit a refused layout.
    key=(InsetKey(rim,frozenset(members),masks,axes,loops,
                  surface_tolerance.get(),prefer_closer_rows.get(),center_pole)
         if grid and target is not None and loops is not AUTOMATIC and not reduce else None)
    if key is not None and (remembered:=data.inset_refusals.get(key)) is not None:
        raise remembered.error()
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
        hit=nearest_point(tree,sample).location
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
    spokes: list[Spoke]=[]
    if grid or loops!=0:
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
            spokes.append(Spoke(path,lengths))
    minimum_core=n//2-1 if grid else n
    border=points
    bottom=cap_ring(border,pole,source,size,deadline) if loops!=0 and target is None else None
    # Rings around a grid reach half way to the pole. A fan's rings go on until its triangles
    # are no taller than two rim edges.
    reach=.5 if grid else 1-2*perimeter(points)/max(sum(s.lengths[-1] for s in spokes),1e-30)
    if loops is not AUTOMATIC:
        layers=loops
    else:
        fitting=0.
        if bottom is not None:
            # The rings divide the wall above a flat bottom.
            fitting=max(1.,sum((a-b).length for a,b in zip(border,bottom))/max(perimeter(border),1e-30))
        elif reach>0:
            fitting=SquareRings.measure(spokes,reach,deadline).counts[-1]
        # A fan taller than a rim edge and a half gets a ring even where none fits.
        if not grid and sum(s.lengths[-1] for s in spokes)>=1.5*perimeter(border):
            fitting=max(fitting,1.)
        layers=min(max(0,65536-minimum_core)//n,round(fitting))
    origin=border[0]
    axis=sum(((a-origin).cross(b-origin) for a,b in zip(border,border[1:]+border[:1])),Vector()).normalized()
    curved=target is None and layers>0 and any(abs((Vector(p)-origin).dot(axis))>sqrt(size)*1e-5
                                                for p in coords)
    @cache
    def section_spokes() -> list[Spoke]:
        if not axis.length_squared:
            return []
        sections: list[Spoke]=[]
        for path in (spoke.path for spoke in spokes):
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
            sections.append(Spoke(section,ls))
        return sections
    def attempt(layers: int, cap_border: list[Vector] | None,
                paths: list[Spoke],follow: bool=False) -> Patch:
        points=border.copy()
        if layers*n+minimum_core>65536:
            raise CircleRetry('Requested inset rings exceed the 65536-cell construction budget.')
        shares=(ring_shares(paths,layers,reach if grid else max(reach,layers/(layers+1)),None if grid else reach,follow,
                            deadline)
                if layers and cap_border is None else [])
        outer=list(range(n))
        faces: list[tuple[int,...]]=[]
        for step in range(1,layers+1):
            inner=list(range(len(points),len(points)+n))
            for j,spoke in enumerate(paths):
                if cap_border is not None:
                    points.append(mix(border[j],cap_border[j],step/layers))
                    continue
                points.append(project(spoke_point(spoke,shares[step]*spoke.lengths[-1])))
            faces.extend((outer[i],outer[(i+1)%n],inner[(i+1)%n],inner[i]) for i in range(n))
            outer=inner
        if grid:
            if faces and not check_cells(np.asarray(points,dtype=np.float32),faces,deadline):
                raise CircleRetry("An inset face folds or collapses between consecutive rings.")
            start=len(points)
            rim_corners=square_corners(border,masks,spokes)
            corner,width,bends,grids=rim_corners.start,rim_corners.width,rim_corners.bends,rim_corners.grids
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
                result=fit_rows(n,pts,polygons,[],masks,axes,[],size,source,deadline,required=True)
                assert result is not None
                bad=reversals(result.layout,source,deadline)
                if not bad:
                    return result.layout
                if min(bad)>=n:
                    reprojected=list(map(Vector,result.layout.points))
                    redistribute(reprojected,result.layout.faces,bad,source)
                    adjusted=verify(n,reprojected,list(result.layout.faces),[],masks,axes,[],size,source,deadline)
                    if adjusted is not None:
                        return adjusted.layout
                if reduce:
                    reduced=coarsen_rows(result.layout,source,[],masks,axes,n//2-1,deadline)
                    if reduced is not None:
                        return reduced.layout
                raise CircleRetry(batch_face_checks.FITTED_FACE_FAILURE)
            def fit(c: int,w: int,direction: bool | None=None) -> Patch:
                check_deadline(deadline,'fitting grid corners on the source')
                proposal=InsetProposal(c,w,direction)
                if trials is not None and (noted:=trials.get(proposal)) is not None:
                    raise noted.error()
                try:
                    return complete(c,w,direction)
                except CircleRetry as refusal:
                    if trials is not None and len(trials)<16_384:
                        trials[proposal]=Refusal.of(refusal)
                    raise
            try:
                preferred=fit(corner,width)
                if (target is not None or sweep) and (condition:=shape(preferred).worst)>125.:
                    for direction in (True,False):
                        try:
                            other=fit(corner,width,direction)
                            score=shape(other).worst
                            if (score<=condition and surface_gap(other,source,deadline)
                                    <surface_gap(preferred,source,deadline)):
                                preferred,condition=other,score
                        except CircleRetry:
                            continue
                        except CalculationLimit:
                            break
                return preferred
            except CircleRetry as refusal:
                if grids.mirror is not None:
                    # The same grid can also be centred a quarter turn around the rim.
                    for c in range(half):
                        if c!=corner and width in grids.widths(c):
                            try:
                                return fit(c,width)
                            except CircleRetry:
                                pass
                if target is None and not sweep:
                    raise
                reason=Refusal.of(refusal)
                wanted=target if target is not None else width*(half-width)+len(faces)
                widths=(w for w in range(1,half//2+1) if w*(half-w)+len(faces)<=65536)
                for w in sorted(widths,key=lambda w:abs(w*(half-w)+len(faces)-wanted)):
                    for c in sorted((c for c in range(half) if w in grids.widths(c)),
                                    key=lambda c:-(bends[c]+bends[(c+w)%half])):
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
        result=verify(n,points,faces,[],masks,axes,[],size,source,deadline,required=True)
        assert result is not None
        return result.layout
    def recorded(layout: Patch, count: int) -> Patch:
        """An inset with nothing to compare it with is still recorded, so that the audit names the
        generator of every fill."""
        return layout.assessed(candidate_audit.assess('inset rows',layout.boundary,layout.points,layout.faces,
            candidate_audit.Parameters(surface_tolerance.get(),fill_score.surface_fit_weight.get(),None),
            candidate_audit.terms(rings=count),candidate_audit.Key.of(gap_ratio=0.,total=0.),(layout.evidence,)))
    def fit(count: int) -> Patch:
        if count and bottom is not None:
            try:
                return recorded(attempt(count,bottom,spokes),count)
            except CircleRetry:
                pass
        if count and curved:
            best: Patch | None=None
            closest: fill_score.Rank | None=None
            outside=source_repair.outside(data,rim,members,deadline)
            trials=((spokes,False),(section_spokes(),True),(spokes,True))
            for index,(paths,follow) in enumerate(trials):
                if not paths:
                    continue
                try:
                    candidate=attempt(count,None,paths,follow)
                    distance=surface_gap(candidate,source,deadline)
                    limit=surface_tolerance.get()*sqrt(size/len(candidate.faces))
                    if (fill_refinement.first_only.get() and distance<=limit
                            and fill_score.open_corners(candidate.points,candidate.faces)):
                        item=candidate_audit.assess("first inset",candidate.boundary,candidate.points,
                            candidate.faces,candidate_audit.Parameters(surface_tolerance.get(),
                            fill_score.surface_fit_weight.get(),None),candidate_audit.terms(raw_gap=distance,limit=limit),
                            candidate_audit.Key.of(gap_ratio=0.,total=0.),(candidate.evidence,))
                        return candidate.assessed(item)
                    rating=fill_rating.rated(source,candidate,outside,fill_score.Request(),deadline)
                    if closest is None or rating.rank<closest:
                        closest,best=rating.rank,rating.assessed(candidate,'inset spokes')
                except CircleRetry:
                    if index==len(trials)-1 and best is None:
                        raise
                except CalculationLimit:
                    if best is None:
                        raise
                    break
            if best is not None:
                return best
        return recorded(attempt(count,None,spokes),count)
    def refused(rings: int, reason: CircleRetry) -> None:
        # A refused ring count produces no candidate; record why it gave way to a smaller one.
        candidate_audit.refusal('refused inset rings',{str(reason): 1},rings=rings,border=n)
    try:
        return Inset(fit(layers),layers)
    except CircleRetry as reason:
        if loops is not AUTOMATIC:
            raise
        refused(layers,reason)
        # The ring count was the planner's own estimate. A refusal of that layout leaves
        # every smaller count open, down to the grid or fan with no rings.
        for fewer in range(layers-1,-1,-1):
            try:
                return Inset(fit(fewer),fewer)
            except CircleRetry as error:
                refused(fewer,error)
        raise
