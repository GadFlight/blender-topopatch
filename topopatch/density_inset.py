"""Whole-region inset rows around a quad core. The enclosing rim stays fixed."""
from collections.abc import Iterator
from dataclasses import dataclass
from itertools import chain, groupby, islice
from math import ceil, log, sqrt
import numpy as np
from numpy.typing import NDArray
from mathutils import Vector
from .patch_intersections import triangles_clear
from . import fill_refinement, density_policy
from . import adaptive_grid, batch_area, batch_patch, density_minimum, geometry, physical_relax
from .adaptive_topology import Patch, template
from .candidate_symmetry import invariant, reflection_maps
from .batch_rings import fan_center
from .grid_quality import GridHints, Rim, native_queue, ranked_points
from .analysis_engine import NativeExpansion, current_engine, using_native
from .geometry_core import native_call, remaining_seconds
from .surface import MappedProjection, ProjectionStatus, RetainedProjection, density_target_count
from .symmetry import MIRROR_DISTANCE

@dataclass(frozen=True)
class GridCore:
    """A rectangular grid core on the rim, built where it is fitted."""
    start: int
    width: int
    height: int


# A candidate layout: plain geometry from the Python route, retained by the engine otherwise.
type Layout = Patch | NativeExpansion
# A candidate's job index, working and physical layouts, and its median and tail face sizes.
type Measured = tuple[int,Patch,Patch,float,float]


def wrap(core: Patch, rows: int, *, concentric: bool = False) -> Patch:
    if not rows:
        return core
    n = core.boundary
    coords = np.asarray(core.points,dtype=np.float64)
    faces = np.asarray(core.faces,dtype=np.intp)
    # Move the core rim toward incident face centers. Unlike scaling about a single
    # center this follows the local strip through bends and concave boundaries.
    if concentric:
        center = np.asarray(np.mean(coords[:n],axis=0),dtype=np.float64)
        scale = sqrt(len(faces)/(len(faces)+rows*n))
        layers = [center+(coords[:n]-center)*sqrt(1-(1-scale*scale)*i/rows) for i in range(rows+1)]
        coords = center+(coords-center)*scale
    else:
        centers: NDArray[np.float64] = np.asarray(np.mean(coords[faces],axis=1),dtype=np.float64)
        sums = np.zeros_like(coords)
        np.add.at(sums,faces.ravel(),np.repeat(centers,4,axis=0))
        counts = np.bincount(faces.ravel(),minlength=len(coords))
        inward = sums[:n]/counts[:n,None]-coords[:n]
        layers = [coords[:n]+inward*(i/(rows+1)) for i in range(rows+1)]
    points: NDArray[np.float64] = np.concatenate([*layers,coords[n:]])
    ring = np.arange(n,dtype=np.intp)
    band = np.stack((ring,np.roll(ring,-1),np.roll(ring,-1)+n,ring+n),axis=1)
    mesh: NDArray[np.intp] = np.concatenate([*(band+i*n for i in range(rows)),faces+rows*n])
    coordinates = [(points.item(i,0),points.item(i,1),points.item(i,2)) for i in range(len(points))]
    polygons = [tuple(mesh.item(i,j) for j in range(4)) for i in range(len(mesh))]
    return Patch.from_geometry(n,coordinates,polygons)


def sizes(patch: Patch, fine_end: bool = False) -> tuple[float,float]:
    points = np.asarray(patch.points,dtype=np.float32)
    corners = np.asarray(patch.faces,dtype=np.int32).ravel()
    area = batch_area.Area(points,np.arange(0,len(corners)+1,4,dtype=np.int32),corners)
    return area.size_percentiles(points,fine_end)


def search(rim: Rim, hints: GridHints, source: Layout | None, normal: Vector, reference: int,
           factor: float, deadline: float | None, status: ProjectionStatus,
           masks: tuple[int,...]) -> Layout:
    status.scored_relaxation = None
    n = len(rim)
    target = max(n//2-1,reference*factor)
    project = status.candidate_projection
    def physical(p: Patch) -> Patch | None:
        if not invariant(p,masks,MIRROR_DISTANCE,deadline):
            return None
        if project is None:
            return p
        mapped = project(p)
        if not mapped.valid:
            return None
        return mapped.patch if mapped.validated else batch_patch.checked(mapped.patch,normal,deadline)

    fine_end = status.measures_fine_end()
    # The engine wraps, fits, maps and measures a core's candidates together when it can
    # also apply the projection: none, a Rust chart, or a retained Rust goal.
    engine = current_engine() if using_native() else None
    chart = project.chart if isinstance(project,MappedProjection) else None
    goal = project.native if isinstance(project,RetainedProjection) else None
    strength = project.strength if isinstance(project,MappedProjection) else 1.
    if project is not None and chart is None and goal is None:
        engine = None
    baseline = status.inset_reference
    queue = native_queue(rim,deadline,hints,relax=bool(masks)) if engine is not None else None
    if engine is not None and queue is not None:
        original_layout = (source if not isinstance(source,Patch) else source.owner
                           if source.owner is not None else (source.boundary,source.points,source.faces))
        with native_call('fitting whole-region insets',failure=True):
            history = density_policy.visited_intervals.get()
            if history is not None and history.inset is None:
                history.inset = engine.InsetCache()
            found = engine.inset_search(queue,original_layout,(normal.x,normal.y,normal.z),
                masks,MIRROR_DISTANCE,chart,strength,goal,fine_end,reference,factor,
                status.density_scan,status.inset_relax,baseline,
                remaining_seconds(deadline),None if status.original_disabled else status.relax_surface,
                None if history is None else history.inset)
        if found is None:
            raise no_fit(status.density_scan)
        chosen,finished = found
        if finished is not None:
            scored,smoothed = finished
            status.scored_relaxation = masks,Patch.from_owned(n,scored),Patch.from_owned(n,smoothed)
        return chosen
    if source is not None and not isinstance(source,Patch):
        source = Patch.from_owned(n,source)
    if baseline is None and source is not None and (original := physical(source)) is not None:
        baseline = sizes(original,fine_end)
    def cores() -> Iterator[Patch | GridCore]:
        if source is not None:
            yield source
        pairs = list(islice(ranked_points(rim,deadline,hints,relax=bool(masks)),12))
        if factor<1.:
            pairs.extend(pair for pair in ranked_points(rim,deadline,hints,relax=bool(masks),
                         density_target=reference*factor) if pair not in pairs)
        if len(masks)==1 and masks[0] in (1,2,4):
            axis = masks[0].bit_length()-1
            fixed_rim = [i for i,p in enumerate(rim.points) if abs(p[axis])<=MIRROR_DISTANCE]
            def reflected(i: int) -> int:
                return (2*fixed_rim[0]-i)%n
            def mirror_matches(i: int) -> bool:
                p = rim.points[i].copy()
                p[axis] *= -1
                return (p-rim.points[reflected(i)]).length<=MIRROR_DISTANCE
            if len(fixed_rim)==2 and fixed_rim[1]-fixed_rim[0]==n//2 and all(map(mirror_matches,range(n))):
                def symmetric_corners(pair: tuple[int,int]) -> bool:
                    s,w = pair
                    corners = {s,(s+w)%n,(s+n//2)%n,(s+n//2+w)%n}
                    return all(reflected(i) in corners for i in corners)
                pairs = list(filter(symmetric_corners,pairs))
                widths = sorted(range(2,n//2,2),key=lambda w:abs(w*(n//2-w)-factor*reference))
                for w in widths[:8]:
                    pair = (fixed_rim[0]-w//2)%n,w
                    if pair not in pairs:
                        pairs.append(pair)
        for start,w in pairs:
            h = n//2-w
            if w*h <= reference+n:
                yield GridCore(start,w,h)
        if n>=16:
            partitions=adaptive_grid.point_partitions(rim.points,[3]*n,4,deadline)
            for _,start,w,h in islice((p for p in partitions if p[2]>=7),4):
                edits=adaptive_grid.separated_transitions(w,h//2,-2,0)
                layout=template(w,h,edits)
                if len(layout.faces)<=min(65536,reference+n):
                    yield adaptive_grid.position_points(layout,rim.points,start)
        if len(masks)==1 and source is not None:
            maps = reflection_maps(source,masks,MIRROR_DISTANCE,deadline)
            original = physical(source)
            if maps and original is not None:
                mirror = maps[0]
                if masks[0] in (1,2,4) and (factor<1 or factor==1 and status.density_scan<0):
                    yield from density_minimum.strip_ends(source,original,mirror,masks[0].bit_length()-1,
                                                          reference,factor,status.density_scan,deadline)
                fixed = [i for i in range(n) if mirror[i]==i]
                if len(fixed)==2:
                    yield from density_minimum.mirrored_halves(source,original,mirror,fixed,deadline)
        low = density_minimum.minimum(rim.points,normal,deadline)
        if low is not None:
            yield low
        try:
            center = fan_center(rim.points,normal)
        except geometry.CircleRetry:
            return
        points = tuple((p.x,p.y,p.z) for p in (*rim.points,center))
        for phase in (0,1):
            yield Patch(n,points,tuple((i,(i+1)%n,(i+2)%n,n)
                                      for i in range(phase,n,2)))

    scans: list[tuple[float,int,float,int,Patch,Patch]] = []
    best: tuple[tuple[float,int,float,int],Patch,float] | None = None
    measures = baseline is not None and min(baseline)>0

    def fitted(core: Patch | GridCore, rows: list[int], radial: list[int]) -> Iterator[Measured]:
        if isinstance(core,GridCore):
            core = adaptive_grid.position_points(template(core.width,core.height),rim.points,
                                                 core.start)
        core_faces = len(core.faces)
        def eligible(k: int) -> bool:
            station = (core_faces+k*n)/reference
            return density_policy.distance(station,factor,status.density_scan) is not None
        scheduled = [(i,k) for i,k in enumerate(rows) if eligible(k)]
        jobs: list[Patch | adaptive_grid.LayoutSpec] = [wrap(core,k) for _,k in scheduled]
        with adaptive_grid.fit_points_stream(jobs,normal,deadline) as stream:
            raw = ((len(rows)+i,batch_patch.checked(wrap(core,k,concentric=True),normal,deadline))
                   for i,k in enumerate(radial) if eligible(k))
            for index,fit in chain(((scheduled[i][0],fit) for i,fit in stream),raw):
                if fit is None:
                    continue
                mapped = physical(fit)
                if mapped is not None:
                    yield index,fit,mapped,*(sizes(mapped,fine_end) if measures else (0.,0.))

    def ranked_core(core: Patch | GridCore) -> Iterator[tuple[float,int,float,int,Patch,Patch,float]]:
        count = core.width*core.height if isinstance(core,GridCore) else len(core.faces)
        if count>65536:
            return
        rows = min((65536-count)//n,max(0,round((target-count)/n)))
        limit = (65536-count)//n
        base = min(limit,max(0,round((reference-count)/n)))
        wrapped = sorted({0,*(k for center in (base,rows)
                              for k in range(max(0,center-3),min(limit,center+3)+1))})
        if factor>1:
            centers = (base+(rows-base)*quarter//4 for quarter in (1,2,3))
            wrapped = sorted({*wrapped,*(k for center in centers
                                        for k in range(max(0,center-1),min(limit,center+1)+1))})
        radial_rows = set(wrapped)
        if factor>1 and rows>0:
            # Count estimates undershoot when large core faces dominate the covered area.
            radial_rows.update(min(limit,round(rows*stretch)) for stretch in (1.25,1.5,2.))
        radial = sorted(radial_rows)
        for index,fit,mapped,median,_ in fitted(core,wrapped,radial):
            made = len(fit.faces)
            if baseline is not None and median<=0:
                continue
            station = made/reference
            cost = density_policy.distance(station,factor,status.density_scan)
            if cost is not None:
                error = abs(log(median/baseline[0]*station)) if measures and baseline else 0.
                yield cost,made,error,index,fit,mapped,station

    def finish_relaxation(current: tuple[tuple[float,int,float,int],Patch,float] | None
                          ) -> tuple[tuple[float,int,float,int],Patch,float] | None:
        chosen = current
        if scans and baseline is not None:
            chosen = None
            scans.sort(key=lambda row:row[:4])
            for made,group in groupby(scans,key=lambda row:row[1]):
                station = made/reference
                seen: set[Patch] = set()
                for cost,_,_,index,fit,mapped in group:
                    if fit in seen:
                        continue
                    seen.add(fit)
                    try:
                        relaxed = physical_relax.relax(mapped,masks,deadline,source_surface=
                            None if status.original_disabled else status.relax_surface)
                        median,_ = sizes(relaxed,fine_end)
                    except geometry.CircleRetry:
                        continue
                    if median>0 and triangles_clear(relaxed,deadline):
                        rank = cost,made,abs(log(median/baseline[0]*station)),index
                        if chosen is None or rank<chosen[0]:
                            chosen = rank,fit,station
                            if status.relax_surface is not None and not status.original_disabled:
                                status.scored_relaxation = masks,mapped,relaxed
                if chosen is not None:
                    break
        return chosen

    for core in cores():
        geometry.check_deadline(deadline,'fitting whole-region insets')
        for cost,made,error,index,fit,mapped,station in ranked_core(core):
            if status.inset_relax and measures:
                scans.append((cost,made,error,index,fit,mapped))
            rank = cost,made,error,index
            if (best is None or rank<best[0]) and (status.inset_relax and measures or triangles_clear(mapped,deadline)):
                best = rank,fit,station
        if best is not None and fill_refinement.started.get() is not None:
            requested = density_target_count(reference,factor,status.density_scan)
            scan = status.density_scan
            adjacent = int(requested)+1 if scan>0 else ceil(requested)-1
            elapsed = fill_refinement.finished()
            def ready_count(count: int) -> bool:
                if scan:
                    return count==adjacent
                error = abs(count-requested)
                return error<=.005*count or (elapsed and error<abs(reference-requested))
            if ready_count(best[0][1]):
                pending = [row for row in scans if not ready_count(row[1])]
                scans[:] = [row for row in scans if ready_count(row[1])]
                best = finish_relaxation(best)
                if best is not None:
                    return best[1]
                scans[:] = pending
    best = finish_relaxation(best)
    if best is None:
        raise no_fit(status.density_scan)
    return best[1]


def no_fit(scan: int) -> geometry.CircleRetry:
    if scan:
        return geometry.CircleRetry('No further valid inset density found in this scan.')
    return geometry.CircleRetry('No valid whole-region inset fits this rim and surface.')
