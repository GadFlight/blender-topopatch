# SPDX-License-Identifier: CC0-1.0
"""Fixed-rim density transitions ranked against the original patch face count."""
from bisect import bisect_left
from collections.abc import Iterator
from dataclasses import dataclass
from itertools import groupby, islice
from math import isfinite, log
from sys import maxsize
from mathutils import Vector
from . import fill_refinement
from .adaptive_topology import Outside, evaluate, Patch, Template, Transition, template, regular_key
from . import adaptive_grid
from . import batch_patch
from . import geometry
from .geometry import check_deadline
from .grid_quality import GridHints, Rim, ranked_points
from .surface import FitSurface, ProjectionStatus, weighted
from .candidate_symmetry import invariant, reflection_maps
from .symmetry import MIRROR_DISTANCE
from . import density_inset, density_band, density_minimum, fill_score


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
        raise geometry.CircleRetry(geometry.odd_density_message(count))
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
                 invariant_masks: tuple[int, ...] = ()) -> Patch:
    """Return the selected working patch for callers needing Python geometry."""
    return search_owned(rim, hints, normal, reference, factor, deadline, status,
                        invariant_masks)


def search_owned(rim: Rim, hints: GridHints, normal: Vector, reference: int, factor: float,
                 deadline: float | None, status: ProjectionStatus,
                 invariant_masks: tuple[int, ...] = (), outside: Outside | None = None,
                 scoring: FitSurface | None = None) -> Patch:
    """Choose a uniform projected fit near `factor` times `reference` faces."""
    if outside is None:
        outside = Outside({},(),())
    if reference < 1 or not isfinite(factor) or factor <= 0:
        raise ValueError('Density requires a positive reference and finite positive factor.')
    target = max(round(min(reference*factor, maxsize)), 1, len(rim)//2-1)
    if len(rim) % 2:
        raise geometry.CircleRetry(geometry.odd_density_message(len(rim)))
    if status.inset_density:
        return density_inset.search(rim,hints,normal,reference,factor,deadline,status,
                                    invariant_masks,outside,scoring)
    specs = layouts_input(rim,hints,target,deadline,invariant_masks)
    projection = status.candidate_projection
    ring = rim.points
    best: tuple[tuple[float, float, int, int], Patch] | None = None
    try:
        portfolio = [spec for spec in ordered_layouts(specs)
                     if not (factor < 1 and spec.cells > reference
                             or factor > 1 and spec.cells < reference)]
        minimum_count = len(rim)//2-1
        minimum_error = abs(log(minimum_count/target))
        jobs: list[DensityLayout | None] = list(portfolio)
        if (len(rim)<=100 and not (factor > 1 and minimum_count < reference
                                     or factor < 1 and minimum_count > reference)):
            jobs.insert(bisect_left(portfolio,minimum_error,key=lambda s:s.error),None)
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
                if job is None:
                    count,error = minimum_count,minimum_error
                else:
                    count,error = job.cells,job.error
                if best is not None and error > fill_score.max_error(best[0][0]):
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
                    candidates.append(adaptive_grid.position_points(job.template(),ring,job.start))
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
                    flow = evaluate(projected,outside)
                    count = len(candidate.faces)
                    miss=fill_score.density_miss(count,target)
                    cost,rated=weighted(scoring,projected,flow,deadline,'density grid',target,miss)
                    assert rated.evidence is not None
                    candidate=candidate.assessed(rated.evidence)
                    rank = (miss,cost,count,first_index+index)
                    if best is None or rank < best[0]:
                        best = rank, candidate
                    if fill_refinement.finished():
                        status.search_limited = True
                        return best[1]
    except geometry.CalculationLimit:
        if best is None:
            raise
        status.search_limited = True
    if best is None:
        raise geometry.CircleRetry('No valid fill was found at this Density. Try a different '
                                  + 'Density or use Adaptive Fill.')
    return best[1]
