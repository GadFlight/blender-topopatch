"""Fixed-rim density transitions ranked against the original patch face count."""
from bisect import bisect_left
from collections.abc import Iterator
from dataclasses import dataclass
from itertools import groupby, islice
from math import isfinite, log
from sys import maxsize
from mathutils import Vector
from . import fill_refinement
from .geometry_core import remaining_seconds
from .adaptive_topology import Patch, Template, Transition, template, regular_key
from . import adaptive_grid
from . import batch_patch
from . import geometry
from .geometry import check_deadline
from .grid_quality import GridHints, Rim, ranked_points,native_queue
from .surface import ProjectionStatus,MappedProjection,RetainedProjection
from .analysis_engine import NativeDensityPlan,NativeDensityQueues,NativeExpansion
from .candidate_symmetry import invariant, reflection_maps
from .symmetry import MIRROR_DISTANCE
from . import density_inset, density_band, density_minimum, density_quality


@dataclass(frozen=True)
class DensityLayout:
    """One boundary partition and transition schedule, by its predicted face-count error."""
    error: float
    cells: int
    width: int
    height: int
    transitions: tuple[Transition, ...]
    start: int
    band: tuple[int,int,int] | None = None

    def template(self) -> Template:
        if self.band is not None:
            return density_band.template(self.width,self.height,*self.band)
        return template(self.width,self.height,self.transitions)

def lattice_fill(rim: list[Vector],normal: Vector,deadline: float | None) -> Patch | None:
    """Tile the inside of an orthogonal unit-step contour in its own plane."""
    if len(rim)<4:
        return None
    u=rim[1]-rim[0]
    step=u.length
    if step==0:
        return None
    v=normal.cross(u).normalized()*step
    scale=step*step
    keys: list[tuple[int,int]]=[]
    for p in rim:
        delta=p-rim[0]
        x,y=round(delta.dot(u)/scale),round(delta.dot(v)/scale)
        if (delta-u*x-v*y).length>step*1e-4:
            return None
        keys.append((x,y))
    index={key:i for i,key in enumerate(keys)}
    if len(index)!=len(keys):
        return None
    crossings: dict[int,list[int]]={}
    for (x,y),(a,b) in zip(keys,keys[1:]+keys[:1]):
        if abs(x-a)+abs(y-b)!=1:
            return None
        if y!=b:
            crossings.setdefault(min(y,b),[]).append(x)
    points=[(p.x,p.y,p.z) for p in rim]
    cells: list[tuple[int,...]]=[]
    forward=sum(x*b-a*y for (x,y),(a,b) in zip(keys,keys[1:]+keys[:1]))>0
    for y,xs in sorted(crossings.items()):
        check_deadline(deadline,'tiling a rectilinear boundary')
        xs.sort()
        if len(xs)%2:
            return None
        for lo,hi in zip(xs[::2],xs[1::2]):
            if len(cells)+hi-lo>65536:
                return None
            for x in range(lo,hi):
                face: list[int]=[]
                for key in ((x,y),(x+1,y),(x+1,y+1),(x,y+1)):
                    if key not in index:
                        index[key]=len(points)
                        p=rim[0]+u*key[0]+v*key[1]
                        points.append((p.x,p.y,p.z))
                    face.append(index[key])
                cells.append(tuple(face if forward else reversed(face)))
    return Patch.from_geometry(len(rim),points,cells) if cells else None


def schedule(width: int, height: int, direction: int, steps: int, padding: int,
             phase: int) -> tuple[Transition, ...] | None:
    """Opposite row transitions restoring the starting width; None when too narrow to place."""
    rows = [(padding+i, direction) for i in range(steps)]
    rows += [(height-padding-steps+i, -direction) for i in range(steps)]
    current = width
    edits: list[Transition] = []
    for number, (row, sign) in enumerate(rows):
        wide = current+max(0, 2*sign)
        if wide < 3:
            return None
        index = number if number < steps else 2*steps-1-number
        fraction = (phase/2 if phase < 3 else index % 2 if phase == 3 else
                    (index+.5)/steps if phase == 4 else (index*.618+.25) % 1.)
        edits.append(Transition(row, 2*sign, round((wide-3)*fraction), 3))
        current += 2*sign
    return tuple(edits)


def schedules(width: int, height: int, deadline: float | None) -> Iterator[tuple[Transition, ...]]:
    """Every transition schedule of one partition, including repeats from different phases."""
    for direction in (-1, 1):
        for steps in range(1, min(12, height//2, (width-1)//2 if direction < 0 else height//2)+1):
            for padding in range(min(3, (height-2*steps)//2)+1):
                for phase in range(6):
                    check_deadline(deadline, 'enumerating density transitions')
                    transitions = schedule(width, height, direction, steps, padding, phase)
                    if transitions is not None:
                        yield transitions
        wide=width+max(0,4*direction)
        if height>=2 and wide>=7:
            for top,bottom in sorted({(0,height-1),(height//3,max(height//3+1,2*height//3))}):
                for inset in sorted({0,(wide-7)//2}):
                    yield (adaptive_grid.separated_transitions(wide,top,2*direction,inset)
                           +adaptive_grid.separated_transitions(wide,bottom,-2*direction,inset))


def transition_cells(width: int,height: int,edits: tuple[Transition,...]) -> int:
    return width*height+sum(t.change*(height-1-t.row)+max(0,t.change)+t.span-2 for t in edits)


def symmetric_schedule(width: int, height: int, transitions: tuple[Transition, ...],
                       permutations: tuple[tuple[int, ...], ...]) -> bool:
    """Compare reflected row edits without constructing every candidate's geometry.

    A diagonal reflection exchanges rows and columns; this row-only transition
    family supports that symmetry only for an ordinary square grid. Final fitted
    coordinates and face connectivity still undergo full reflection validation.
    """
    edits = set(transitions)
    for permutation in permutations:
        if permutation == (0, 1, 2, 3):
            continue
        if permutation not in ((1, 0, 3, 2), (3, 2, 1, 0), (2, 3, 0, 1)):
            if transitions or width != height:
                return False
            continue
        horizontal = permutation in ((1, 0, 3, 2), (2, 3, 0, 1))
        vertical = permutation in ((3, 2, 1, 0), (2, 3, 0, 1))
        current = width
        for row,items in groupby(transitions,key=lambda edit:edit.row):
            band=tuple(items)
            following=current+sum(edit.change for edit in band)
            wide=max(current,following)
            for edit in band:
                reflected = Transition(height-1-row if vertical else row,
                                       -edit.change if vertical else edit.change,
                                       wide-edit.span-edit.start if horizontal else edit.start,
                                       edit.span)
                if reflected not in edits:
                    return False
            current=following
    return True


def layouts_input(rim: Rim, hints: GridHints, target: int, deadline: float | None,
                  invariant_masks: tuple[int, ...] = ()) -> list[DensityLayout]:
    """Enumerate opposite transitions that restore the exact starting boundary count."""
    ring = rim.points
    count = len(ring)
    if count % 2 != 0:
        raise geometry.CircleRetry(
            'This density mode needs an even boundary. Use Adaptive Fill for odd boundaries.')
    result: list[DensityLayout] = []
    seen: set[tuple[int, int, tuple[Transition, ...], int]] = set()
    seen_regular: set[tuple[int, ...]] = set()
    boundary = Patch(count, tuple((v.x, v.y, v.z) for v in ring), ())
    maps = reflection_maps(boundary, invariant_masks, MIRROR_DISTANCE, deadline)
    if maps is None:
        raise geometry.CircleRetry('Density needs a boundary matching the enabled symmetry.')
    def compatible(width: int, height: int, start: int,
                   transitions: tuple[Transition, ...] = ()) -> bool:
        corners = tuple((start+i) % count for i in (0, width, width+height, 2*width+height))
        permutations: list[tuple[int, ...]] = []
        for mapping in maps:
            if any(mapping[i] not in corners for i in corners):
                return False
            permutations.append(tuple(corners.index(mapping[i]) for i in corners))
        return symmetric_schedule(width, height, transitions, tuple(permutations))
    # A staircase rim can flatten a preview cell which the adaptive fit repairs.
    # Choose symmetry-compatible partitions before the shortlist, not after fitting
    # an entire batch of asymmetric layouts with a slightly better face count.
    partitions = ranked_points(rim,deadline,hints,relax=bool(invariant_masks),
        compatible=lambda start,width:compatible(width,count//2-width,start))
    for start, width in islice(partitions, 12):
        height = count//2-width
        for w, h, offset in ((width, height, start), (height, width, (start+width) % count)):
            key_regular = regular_key(w, h, offset)
            if key_regular not in seen_regular:
                seen_regular.add(key_regular)
                result.append(DensityLayout(abs(log(w*h/target)), w*h, w, h, (), offset))
                for x in sorted({0,w//4,w//2}):
                    for y in sorted({0,h//4,h//2}):
                        for layers,faces in enumerate(density_band.counts(w,h,x,y),1):
                            result.append(DensityLayout(abs(log(faces/target)),faces,w,h,(),offset,
                                                        (x,y,layers)))
            for transitions in schedules(w, h, deadline):
                key = w, h, transitions, offset
                if key in seen:
                    continue
                seen.add(key)
                if not compatible(w, h, offset, transitions):
                    continue
                faces = transition_cells(w,h,transitions)
                result.append(DensityLayout(abs(log(faces/target)), faces, w, h, transitions, offset))
    return sorted(result, key=lambda layout: layout.error)


def ordered_layouts(specs: list[DensityLayout]) -> list[DensityLayout]:
    """Bound shape variants per count so changing the target only reorders the portfolio."""
    result: list[DensityLayout] = []
    counts: dict[int,int] = {}
    partitions: dict[tuple[int,int,int,int],int] = {}
    for spec in specs:
        count = spec.cells
        key = count,spec.width,spec.height,spec.start
        if counts.get(count,0) < 96 and partitions.get(key,0) < 16:
            result.append(spec)
            counts[count] = counts.get(count,0)+1
            partitions[key] = partitions.get(key,0)+1
    return result


def search_input(rim: Rim, hints: GridHints, normal: Vector, reference: int, factor: float,
                 deadline: float | None, status: ProjectionStatus,
                 invariant_masks: tuple[int, ...] = (), *, source: Patch | None = None) -> Patch:
    """Return the selected working patch for callers needing Python geometry."""
    selected = search_owned(rim, hints, normal, reference, factor, deadline, status,
                            invariant_masks, source=source)
    if isinstance(selected, Patch):
        return selected
    points, faces = selected.geometry()
    return Patch.from_geometry(len(rim.points), points, faces)


def search_owned(rim: Rim, hints: GridHints, normal: Vector, reference: int, factor: float,
                 deadline: float | None, status: ProjectionStatus,
                 invariant_masks: tuple[int, ...] = (), *, source: Patch | NativeExpansion | None = None
                 ) -> Patch | NativeExpansion:
    """Choose a uniform projected fit near `factor` times `reference` faces.

    Ordinary adjustments can retain a validated partial result. Extended searches
    preserve the exhaustive comparison contract of Alt Density.
    """
    if reference < 1 or not isfinite(factor) or factor <= 0:
        raise ValueError('Density requires a positive reference and finite positive factor.')
    # The native queue accepts a machine-sized count. Requests beyond that range
    # still rank every constructible layout on the expansion side of the target.
    target = max(round(min(reference*factor, maxsize)), 1, len(rim)//2-1)
    if len(rim) % 2:
        raise geometry.CircleRetry(
            'This density mode needs an even boundary. Use Adaptive Fill for odd boundaries.')
    if status.inset_density:
        return density_inset.search(rim,hints,source,normal,reference,factor,deadline,status,
                                    invariant_masks)
    native_plan: NativeDensityPlan | None = None
    specs: list[DensityLayout] = []
    with geometry.native_call('preparing density layouts', failure=True):
        queue = native_queue(rim,deadline,hints,relax=bool(invariant_masks))
        if queue is not None:
            native_plan = queue.density_plan(target,invariant_masks,MIRROR_DISTANCE)
        else:
            specs = layouts_input(rim,hints,target,deadline,invariant_masks)
    projection = status.candidate_projection
    goal = projection.native if isinstance(projection,RetainedProjection) else None
    chart = projection.chart if isinstance(projection,MappedProjection) else None
    if native_plan is not None and (projection is None or goal is not None or
            chart is not None and isinstance(projection,MappedProjection) and projection.owned is not None):
        original = (None if source is None else source if not isinstance(source,Patch) else
                    source.owner if source.owner is not None else
                    (source.boundary,source.points,source.faces))
        with geometry.native_call('fitting density layouts', failure=True):
            result,limited = native_plan.search((normal.x,normal.y,normal.z),invariant_masks,
                MIRROR_DISTANCE,reference,factor,target,original,goal,chart,
                projection.strength if isinstance(projection,MappedProjection) else 1.,
                remaining_seconds(deadline))
        if limited:
            if fill_refinement.started.get() is None:
                raise incomplete(result.face_count)
            status.search_limited = True
        return result
    if source is not None and not isinstance(source,Patch):
        points,faces = source.geometry()
        source = Patch.from_geometry(len(rim), points, faces)
    if native_plan is not None:
        return retained_search(native_plan, len(rim), normal, reference, factor, target,
                               deadline, status, invariant_masks, source)
    ring = rim.points
    best: tuple[tuple[float, int, int], Patch] | None = None
    try:
        portfolio = [spec for spec in ordered_layouts(specs)
                     if not (factor < 1 and spec.cells > reference
                             or factor > 1 and spec.cells < reference)]
        minimum_count = len(rim)//2-1
        minimum_error = abs(log(minimum_count/target))
        jobs: list[DensityLayout | Patch | None] = list(portfolio)
        if (len(rim)<=100 and not (factor > 1 and minimum_count < reference
                                     or factor < 1 and minimum_count > reference)):
            jobs.insert(bisect_left(portfolio,minimum_error,key=lambda s:s.error),None)
        if source is not None:
            jobs.insert(0,source)
        begin = 0
        while begin < len(jobs):
            if best is not None and fill_refinement.finished():
                status.search_limited = True
                return best[1]
            candidates: list[Patch | adaptive_grid.LayoutSpec] = []
            batch_faces = 0
            first_index = begin
            while begin < len(jobs) and len(candidates)<16:
                job = jobs[begin]
                if isinstance(job,Patch):
                    count,error = len(job.faces),0.
                elif job is None:
                    count,error = minimum_count,minimum_error
                else:
                    count,error = job.cells,job.error
                if best is not None and error > best[0][0]+1e-12:
                    begin = len(jobs)
                    break
                if candidates and batch_faces+count>65536:
                    break
                check_deadline(deadline,'preparing density layouts')
                begin += 1
                if job is None:
                    candidate = density_minimum.minimum(ring,normal,deadline)
                    if candidate is None:
                        continue
                    candidates.append(candidate)
                else:
                    candidates.append(job if isinstance(job,Patch) else
                                      adaptive_grid.position_points(job.template(),ring,job.start))
                batch_faces += count
            if not candidates:
                break
            check_deadline(deadline, 'preparing density layouts')
            with adaptive_grid.fit_points_stream(candidates, normal,
                                                 deadline) as stream:
                for index, candidate in stream:
                    if candidate is not None and (
                            factor < 1 and len(candidate.faces) > reference
                            or factor > 1 and len(candidate.faces) < reference):
                        continue
                    if candidate is None or not invariant(candidate, invariant_masks,
                                                          MIRROR_DISTANCE, deadline):
                        continue
                    proposal = (projection(candidate) if projection is not None else None)
                    if proposal is not None and not proposal.valid:
                        continue
                    projected = proposal.patch if proposal is not None else candidate
                    # Fits are already validated; only a projected result needs rechecking,
                    # accepting either quad diagonal as publication and Rust's
                    # checked_faces_owned do.
                    if projected is not candidate and proposal is not None and not proposal.validated:
                        if not invariant(projected, invariant_masks, MIRROR_DISTANCE, deadline):
                            continue
                        checked = batch_patch.checked(projected, normal, deadline)
                        if checked is None:
                            continue
                        projected = checked
                    quality = density_quality.measure(projected)
                    count = len(candidate.faces)
                    rank = (abs(log(count/target))+.20*quality.cost/(4+quality.cost), count, first_index+index)
                    if best is None or rank < best[0]:
                        best = rank, candidate
                    if fill_refinement.finished():
                        status.search_limited = True
                        return best[1]
    except geometry.CalculationLimit as error:
        if best is None:
            raise
        if fill_refinement.started.get() is None:
            raise incomplete(best[0][1]) from error
        status.search_limited = True
    if best is None:
        raise geometry.CircleRetry('No valid fill was found at this Density. Try a different '
                                  + 'Density or use Adaptive Fill.')
    return best[1]

def incomplete(count: int) -> geometry.CalculationLimit:
    return geometry.CalculationLimit(f'checking Density candidates. Best so far: {count} faces. '
                                      + 'Increase Max Search Time to finish comparing layouts.')


def retained_search(plan: NativeDensityQueues, boundary: int, normal: Vector, reference: int,
                    factor: float, target: int, deadline: float | None,
                    status: ProjectionStatus, masks: tuple[int, ...],
                    source: Patch | None) -> Patch | NativeExpansion:
    projection = status.candidate_projection
    best: tuple[tuple[float,int,int],Patch | NativeExpansion] | None = None
    try:
        for near in (True,False):
            original = (
                None if not near or source is None else (source.boundary,source.points,source.faces))
            queue = plan.queue((normal.x,normal.y,normal.z), masks, MIRROR_DISTANCE,
                               remaining_seconds(deadline), near,
                               original,(reference,factor))
            try:
                if best is not None:
                    queue.limit_error(best[0][0] + 1e-12)
                while (ready := queue.take_ready()) is not None:
                    index,candidate = ready
                    count = candidate.face_count
                    if factor<1 and count>reference or factor>1 and count<reference:
                        continue
                    mapped: NativeExpansion | None = candidate
                    exported: Patch | None = None
                    cost: float | None = None
                    if isinstance(projection,RetainedProjection):
                        result = projection.owned(candidate)
                        mapped = None if result is None else result[0]
                    elif isinstance(projection,MappedProjection) and projection.owned is not None:
                        mapped = projection.owned(candidate)
                    elif projection is not None:
                        points,faces = candidate.geometry()
                        exported = Patch.from_geometry(boundary, points, faces)
                        proposal = projection(exported)
                        if not proposal.valid:
                            continue
                        projected = proposal.patch
                        if not proposal.validated:
                            if not invariant(projected,masks,MIRROR_DISTANCE,deadline):
                                continue
                            checked = batch_patch.checked(projected, normal, deadline)
                            if checked is None:
                                continue
                            projected = checked
                        quality = density_quality.measure(projected)
                        cost = quality.cost
                    if mapped is None:
                        continue
                    if exported is None:
                        _,size,shape,tail,transition = queue.quality(mapped,None)
                        cost = 3*size+shape+tail+.5*transition
                    assert cost is not None
                    rank = abs(log(count/target))+.20*cost/(4+cost),count,index
                    if best is None or rank<best[0]:
                        queue.limit_error(rank[0] + 1e-12)
                        best = rank,exported if exported is not None else candidate
                    if fill_refinement.finished():
                        status.search_limited = True
                        return best[1]
            finally:
                queue.close()
    except (TimeoutError,geometry.CalculationLimit) as error:
        if best is None:
            raise geometry.CalculationLimit('fitting density layouts') from error
        if fill_refinement.started.get() is None:
            raise incomplete(best[0][1]) from error
        status.search_limited = True
    if best is None:
        raise geometry.CircleRetry('No valid fill was found at this Density. Try a different '
                                  + 'Density or use Adaptive Fill.')
    return best[1]
