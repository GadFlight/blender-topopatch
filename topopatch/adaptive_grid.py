"""Bounded owned-data layout search, fitting and native output publication."""
from bisect import bisect_right
from collections import deque
from collections.abc import Generator, Iterable, Iterator
from collections.abc import Callable
from contextlib import contextmanager
from dataclasses import dataclass, field, replace
from functools import cached_property, partial
from itertools import chain, product, islice
from time import monotonic
from math import log
from statistics import median
import numpy as np
from bmesh.types import BMesh, BMFace, BMVert
from mathutils import Vector
from . import fill_refinement
from .geometry_core import remaining_seconds, native_call
from .adaptive_topology import (FlowScore, Outside, Patch, Point, Template, Transition, distance,
                                evaluate, sector_fans, template, regular_key)
from .candidate_symmetry import invariant, reflection_maps
from .clipped_grid import owned as owned_clipped, infer_fans as infer_clipped
from .pole_grid import PoleGrid, infer as infer_pole
from .geometry import (CalculationLimit, CircleRetry, check_deadline, polygon_failure,
                       native_solve_failure, SolveFailure, failed_solve_job)
from .grid_quality import BoundaryFit
from .symmetry import MIRROR_DISTANCE
from .analysis_engine import (CoordinateRows, NativeCoarseQueue, NativeExpansion, NativeFitted,
                              NativeFullPlan, NativeLayoutSpec, NativeLayoutQueue, NativeRanker,
                              NativeFullResolutionQueue,
                              NativeEarPositions, NativeSearchBoundary,
                              NativePreviewPortfolio, NativePreviewGeometry, current_engine,
                              using_native)
from .batch_arrays import Floats, integer_list
from . import batch_screening
from .development import Json, active as recording_active, event
from . import development
from . import coarse_grid
from . import three_sided
from .surface import MappedProjection, RetainedProjection, ProjectionStatus, ProjectedCandidate
from .guided_search import compound_neighborhood, improve
from .quad_search import Shape, shape, layout_rank
from . import batch_adaptive
from . import adaptive_input
from . import batch_trials


type CoarseKey = tuple[int, int, int | None, bool]

type LayoutSpec = tuple[int, int, tuple[Transition, ...], int]


def interpolate(points: list[Vector], fraction: float) -> Vector:
    position = fraction * (len(points)-1)
    index = min(len(points)-2, int(position))
    return points[index] + (points[index+1]-points[index])*(position-index)


def position_points(layout: Template, ring: list[Vector], start: int) -> Patch:
    ordered = ring[start:] + ring[:start]
    width, height, lower = layout.width, layout.height, layout.lower
    top = ordered[:width+1]
    right = ordered[width:width+height+1]
    bottom = [ordered[width+height+lower-i] for i in range(lower+1)]
    left = [ordered[-j % len(ring)] for j in range(height+1)]
    points = [(p.x, p.y, p.z) for p in ring]
    for u, v in layout.uv[layout.boundary:]:
        corners = ((1-u)*(1-v)*top[0] + u*(1-v)*top[-1] + (1-u)*v*bottom[0] + u*v*bottom[-1])
        co = ((1-v)*interpolate(top, u) + v*interpolate(bottom, u)
              + (1-u)*interpolate(left, v) + u*interpolate(right, v) - corners)
        points.append((co.x, co.y, co.z))
    mapping = [(i+start) % len(ring) for i in range(len(ring))]
    mapping.extend(range(len(ring), len(points)))
    return Patch(
        len(ring), tuple(points),
        tuple( (mapping[a], mapping[b], mapping[c], mapping[d]) for a, b, c, d in layout.faces))


def fit(patch: Patch, normal: Vector, deadline: float | None) -> Patch | None:
    """Relax owned candidate geometry and validate smaller fractions of the displacement."""
    try:
        targets = batch_adaptive.relaxed(patch, deadline)
        original = [Vector(p) for p in patch.points]
        moves = [(p, target-p) for p, target in zip(original, targets, strict=True)]
        proposals = ([list(p+delta*fraction) for p, delta in moves]
                     for fraction in (.5**attempt for attempt in range(10)))
        return validate_trials(patch, proposals, normal, deadline)
    except SolveFailure:
        return None


def quality(patch: Patch) -> float:
    edge_lengths: dict[tuple[int,int],float] = {}

    def measured(a: int, b: int) -> float:
        key = (a,b) if a<b else (b,a)
        length = edge_lengths.get(key)
        if length is None:
            length = distance(patch.points[a],patch.points[b])
            edge_lengths[key] = length
        return length

    ratios: list[float] = []
    for face in patch.faces:
        lengths = [measured(a,b) for a,b in zip(face,face[1:]+face[:1])]
        ratios.append(log(max(lengths)/max(1e-15, min(lengths))))
    return 2*max(ratios, default=0) + sum(ratios)/max(1, len(ratios))


@contextmanager
def _native_fit_stream(
        jobs: list[Patch | LayoutSpec], normal: Vector, deadline: float | None,
        boundary: tuple[Point, ...] = ()) -> Generator[Iterator[tuple[int, Patch | None]]]:
    """Consume completed native fits while other jobs keep running; always join on exit."""
    engine = current_engine()
    assert engine is not None
    queue = engine.LayoutQueue(remaining_seconds(deadline),
                               screen=True)
    contexts: dict[tuple[Point, ...], int] = {}
    pending: dict[int, int] = {}
    incoming = iter(enumerate(jobs))
    completed = 0

    def admit() -> None:
        while len(pending) < queue.capacity:
            next_job = next(incoming, None)
            if next_job is None:
                break
            index, job = next_job
            ring = job.points[:job.boundary] if isinstance(job, Patch) else boundary
            if ring not in contexts:
                contexts[ring] = queue.add_context(list(ring), tuple(normal))
            context = contexts[ring]
            identifier = (queue.submit_fit(context, job.points, job.faces)
                          if isinstance(job, Patch) else
                          queue.submit_layout(context, native_specs([job])[0]))
            pending[identifier] = index

    def ready() -> Iterator[tuple[int, Patch | None]]:
        nonlocal completed
        with native_call('completing native adaptive fits', failure=True):
            admit()
            while pending:
                try:
                    identifier, row = queue.take_ready()
                except ValueError as error:
                    index = pending.pop(failed_solve_job(error))
                    completed += 1
                    yield index, None
                    admit()
                    continue
                index = pending.pop(identifier)
                job = jobs[index]
                count = job.boundary if isinstance(job, Patch) else len(boundary)
                result = validate_owned(count, row, normal, deadline)
                completed += 1
                yield index, result
                admit()

    try:
        yield ready()
    finally:
        queue.close()
        event('adaptive_fit_queue', candidates=len(jobs), completed=completed,
              workers=queue.workers_used, active_after_close=queue.active_jobs)


@contextmanager
def fit_points_stream(
        jobs: list[Patch | LayoutSpec], normal: Vector, deadline: float | None,
        ring: list[Vector] | None = None) -> Generator[Iterator[tuple[int, Patch | None]]]:
    """Each job's index and fit as it completes, so expiry keeps those already consumed."""
    def reference() -> Iterator[tuple[int, Patch | None]]:
        for index, job in enumerate(jobs):
            if isinstance(job, Patch):
                candidate = job
            else:
                assert ring is not None
                w, h, transitions, start = job
                candidate = position_points(template(w, h, transitions), ring, start)
            yield index, fit(candidate, normal, deadline)

    if not using_native() or current_engine() is None:
        yield reference()
    else:
        with _native_fit_stream(
            jobs, normal, deadline,
            () if ring is None else tuple((p.x, p.y, p.z) for p in ring)) as ready:
            yield ready


def validate_owned(count: int, fitted: NativeFitted, normal: Vector, deadline: float | None,
                   masks: tuple[int, ...] = ()) -> Patch | None:
    if fitted.trial_count == 0:
        return None
    with native_call('validating fitted candidates in Rust'):
        _, geometry = fitted.validated_geometry(
            tuple(normal), masks, MIRROR_DISTANCE,
            remaining_seconds(deadline))
    if geometry is None:
        return None
    points, faces = geometry
    return Patch.from_geometry(count, points, faces)


def validate_trials(patch: Patch, proposals: Iterable[CoordinateRows], normal: Vector,
                    deadline: float | None) -> Patch | None:
    """Accept the first owned proposal matching polygon and native publication predicates."""
    check_deadline(deadline, 'validating native adaptive candidates')
    engine = current_engine() if using_native() else None
    areas = None
    for coordinates in proposals:
        check_deadline(deadline, 'validating adaptive quad candidates')
        if len(coordinates) != len(patch.points):
            raise ValueError('Trial coordinate count does not match candidate')
        if engine is not None:
            with native_call('validating candidate quads in Rust'):
                valid = engine.trial_checks(coordinates, patch.faces, tuple(normal),
                                            remaining_seconds(deadline))
            if valid is not None:
                if valid:
                    rounded: Floats = np.asarray(coordinates, dtype=np.float32).reshape(-1, 3)
                    converted: list[list[float]] = rounded.tolist()
                    return Patch(patch.boundary, tuple((p[0], p[1], p[2]) for p in converted),
                                 patch.faces)
                continue
        if areas is None:
            areas = batch_adaptive.area_input(patch)
        points = [Vector(p) for p in coordinates]
        rows = np.array(coordinates, dtype=np.float32)
        area_values = areas.face_areas(rows)
        values = area_values.tolist()
        if engine is None and areas.width in (3,4):
            polygons = rows[areas.corners].reshape(-1,areas.width,3)
            normals: Floats = np.broadcast_to(np.asarray(normal,dtype=np.float32),
                                               (len(patch.faces),3))
            clear = batch_screening.clear(polygons,normals,area_values)
            suspects = integer_list(np.flatnonzero(~clear).astype(np.int32))
            check_deadline(deadline,'screening adaptive candidate faces')
        else:
            suspects = (range(len(patch.faces)) if engine is None else
                        engine.suspect_indexed(tuple(normal), values, coordinates, patch.faces))
        if (all(polygon_failure([points[v] for v in patch.faces[i]], normal, values[i],
                                deadline) is None for i in suspects)
                and (batch_adaptive.quad_triangles_valid(rows, areas.corners, normal)
                     if areas.width == 4 else
                     all(batch_adaptive.triangles_valid([points[v] for v in face], normal)
                         for face in patch.faces))):
            return Patch(patch.boundary, tuple((p.x, p.y, p.z) for p in points), patch.faces)
    return None


def native_specs(specs: list[LayoutSpec]) -> list[NativeLayoutSpec]:
    return [(w, h, [(t.row, t.change, t.start, t.span) for t in transitions], start) for w, h,
            transitions, start in specs]


def position_pole_points(layout: PoleGrid, ring: list[Vector]) -> Patch:
    """Fit the three-sector embedding to the fixed boundary before diffusion."""
    count = len(ring)
    fitted = BoundaryFit.fit_points(layout.points[:count], ring)
    points = [(p.x, p.y, p.z) for p in ring]
    for x, y in layout.points[count:]:
        co = fitted.position(x, y)
        points.append((co.x, co.y, co.z))
    return Patch(count, tuple(points), layout.faces)


@dataclass(frozen=True)
class Candidate:
    source: Patch | tuple[NativePreviewGeometry, int, int]
    score: FlowScore
    label: str
    quality: float
    search_limited: bool = False
    corners: Shape | None = None
    missed: int = 0
    coarseness: int = 1
    native: NativeExpansion | None = None
    portfolio: NativePreviewPortfolio | None = None  # Owner of unfitted retained previews.
    completion: ProjectedCandidate | None = field(default=None,compare=False,hash=False)

    @property
    def all_quads(self) -> bool:
        return (self.native.all_quads if self.native is not None else
                all(len(face) == 4 for face in self.patch.faces))

    @cached_property
    def patch(self) -> Patch:
        if isinstance(self.source, Patch):
            return self.source
        batch, index, boundary = self.source
        points, faces = batch.geometry(index)
        return Patch.from_geometry(boundary, points, faces)

    @cached_property
    def rank(self) -> tuple[float, ...]:
        return (float(self.missed), *layout_rank(
            self.corners if self.corners is not None else shape(self.patch), self.score))


type CandidateAssessor = Callable[[Patch | NativeExpansion, str, NativeRanker | None],
                                  Candidate | None]


@dataclass
class _SearchProgress:
    best: Candidate | None = None

    def keep(self, candidate: Candidate | None) -> None:
        if candidate is not None and (self.best is None or candidate.rank < self.best.rank):
            self.best = candidate
        if self.best is not None and fill_refinement.finished(self.best.corners.worst if self.best.corners else 1.):
            raise CalculationLimit('refining an adaptive fill')


@dataclass
class PreviewFrontier:
    previews: dict[int, Candidate] = field(default_factory=dict)
    leaders: list[tuple[tuple[float,...],int,Candidate]] = field(default_factory=list)
    flow_leaders: list[tuple[tuple[float,...],int,Candidate]] = field(default_factory=list)
    ordinary: Candidate | None = None

    def add(self, index: int, candidate: Candidate) -> bool:
        self.previews[index] = candidate
        promising = False
        for leaders,rank in ((self.leaders,candidate.rank),
                             (self.flow_leaders,candidate.score.rank(candidate.quality))):
            position = bisect_right(leaders,(rank,index),key=lambda row: (row[0],row[1]))
            if position < 12:
                leaders.insert(position,(rank,index,candidate))
                del leaders[12:]
                promising = True
            elif not promising:
                promising = any(other == candidate for _,_,other in leaders)
        regular = (candidate.label == 'grid'
                   and (self.ordinary is None or candidate.rank < self.ordinary.rank))
        if regular:
            self.ordinary = candidate
        return promising or regular


def _reference_previews(
        ring: list[Vector], layouts: list[LayoutSpec], labels: list[str], normal: Vector,
        outside: Outside, deadline: float | None, masks: tuple[int, ...],
        progress: _SearchProgress,
        assess: CandidateAssessor, mapping: MappedProjection | None = None
        ) -> tuple[list[Candidate], dict[Candidate, Candidate | None], NativeFullPlan | None]:
    frontier = PreviewFrontier()
    fitted: dict[Candidate, Candidate | None] = {}
    for index, ((w, h, transitions, start), label) in enumerate(zip(layouts, labels, strict=True)):
        check_deadline(deadline, 'constructing adaptive previews')
        raw = position_points(template(w, h, transitions), ring, start)
        candidate = _preview_candidate(raw,label,outside,deadline,mapping)
        if frontier.add(index, candidate):
            result = fit(raw, normal, deadline)
            accepted = (assess(result, label, None) if result is not None
                        and invariant(result, masks, MIRROR_DISTANCE, deadline) else None)
            fitted[candidate] = accepted
            progress.keep(accepted)
    return list(frontier.previews.values()), fitted, None


def _native_previews(
        ring: list[Vector], layouts: list[LayoutSpec], labels: list[str], normal: Vector,
        outside: Outside | None, deadline: float | None, masks: tuple[int, ...],
        progress: _SearchProgress,
        assess: CandidateAssessor, mapping: MappedProjection | None = None,
        valences: tuple[int, ...] | None = None,native_assessment: bool = False,
        retained: NativeSearchBoundary | None = None,
        before_plan: Callable[[NativeFullPlan],None] | None = None
        ) -> tuple[list[Candidate], dict[Candidate, Candidate | None], NativeFullPlan | None]:
    """Advance promising completed previews to fitting before the comparison set is complete."""
    engine = current_engine()
    assert engine is not None
    with native_call('preparing adaptive previews'):
        boundary = retained.count if retained is not None else len(ring)
        if retained is not None:
            queue = retained.queue((normal.x,normal.y,normal.z),
                remaining_seconds(deadline),masks,MIRROR_DISTANCE)
        else:
            assert outside is not None
            # Construction validates the outside data against the same budget.
            arguments = (
                [(p.x, p.y, p.z) for p in ring], tuple(normal),
                (dict(outside.points),outside.faces,
                 [(p.vertex,p.neighbor) for p in outside.ports]),
                remaining_seconds(deadline))
            queue = engine.FullResolutionQueue(*arguments, screen=True, validate_quads=True,
                                               masks=masks, tolerance=MIRROR_DISTANCE)
    pending: dict[int, int | Candidate] = {}
    frontier = PreviewFrontier()
    fitted: dict[Candidate, Candidate | None] = {}
    plan: NativeFullPlan | None = None
    count = len(layouts)
    incoming = iter(range(count))

    def admit() -> None:
        while len(pending) < queue.capacity:
            item = next(incoming, None)
            if item is None:
                break
            index = item
            job = (queue.submit_planned_preview(plan,index) if plan is not None else
                   queue.submit_preview(native_specs([layouts[index]])[0]))
            pending[job] = index

    try:
        with native_call('generating, ranking and fitting adaptive previews',
                         failure='fitting adaptive previews'):
            if mapping is not None:
                assert mapping.chart is not None
                queue.set_mapping(mapping.chart,mapping.strength)
            if valences is not None or retained is not None:
                plan = (retained.plan(queue) if retained is not None else
                        queue.prepare_plan(valences if valences is not None else ()))
                if before_plan is not None:
                    before_plan(plan)
                count = plan.initial_count
                incoming = iter(range(count))
                if native_assessment:
                    portfolio = queue.run_plan(plan)
                    for index,(metrics,corners),regular,attempted,fit in portfolio.rows():
                        label = 'grid' if regular else 'transitions'
                        candidate = Candidate((portfolio,index,boundary),
                                              FlowScore(*metrics[:7],metrics[8]), label, metrics[7],
                                              corners=Shape(*corners), portfolio=portfolio)
                        frontier.previews[index] = candidate
                        if attempted:
                            accepted: Candidate | None = None
                            if fit is not None:
                                raw,(rank,shape) = fit
                                accepted = Candidate((raw,0,boundary), FlowScore(*rank[:7],rank[8]),
                                                     label, rank[7], corners=Shape(*shape), native=raw)
                            fitted[candidate] = accepted
                            progress.keep(accepted)
                    if portfolio.limited:
                        raise CalculationLimit('generating, ranking and fitting adaptive previews')
                    return list(frontier.previews.values()),fitted,plan
            admit()
            while pending:
                try:
                    identifier, preview, result = queue.take_ready()
                except ValueError as error:
                    task = pending.pop(failed_solve_job(error))
                    if isinstance(task, Candidate):
                        fitted[task] = None
                    admit()
                    continue
                task = pending.pop(identifier)
                if isinstance(task, int):
                    assert preview is not None and result is None
                    metrics, corners = preview.score
                    candidate = Candidate((preview, 0, boundary), FlowScore(*metrics[:7], metrics[8]),
                                          preview.label if plan is not None else labels[task],
                                          metrics[7], corners=Shape(*corners))
                    if plan is not None:
                        frontier.previews[task] = candidate
                        promising = preview.promising
                    else:
                        promising = frontier.add(task,candidate)
                    if promising:
                        pending[queue.submit_fit(preview)] = candidate
                else:
                    assert result is not None and preview is None
                    # Both queue constructors above validate quads, so the queue accepts the fit.
                    owned = queue.accepted_fit(result)
                    accepted = assess(owned, task.label, queue) if owned is not None else None
                    fitted[task] = accepted
                    progress.keep(accepted)
                admit()
    finally:
        queue.close()
        event('adaptive_preview_queue', candidates=count, completed=len(frontier.previews),
              fitted=len(fitted), workers=queue.workers_used, active_after_close=queue.active_jobs)
    return [frontier.previews[index] for index in range(count)], fitted, plan


def score_many(patches: list[Patch], outside: Outside,
               deadline: float | None) -> list[tuple[FlowScore, float]]:
    engine = current_engine() if using_native() else None
    if engine is None:
        scored: list[tuple[FlowScore, float]] = []
        for patch in patches:
            check_deadline(deadline, 'ranking adaptive flow connections')
            scored.append((evaluate(patch, outside), quality(patch)))
        return scored
    check_deadline(deadline, 'ranking adaptive flow connections')
    inputs = [(p.points, p.faces) for p in patches]
    points = dict(outside.points)
    ports = [(p.vertex, p.neighbor) for p in outside.ports]
    with native_call('ranking adaptive flow connections'):
        scores = engine.score_candidates(
            inputs, points, outside.faces, ports,
            remaining_seconds(deadline))
    check_deadline(deadline, 'ranking adaptive flow connections')
    return [(FlowScore(*row[:7], row[8]), row[7]) for row in scores]


def guided_scores(patches: list[Patch], outside: Outside,
                  deadline: float | None) -> list[tuple[FlowScore, float, Shape]]:
    """Score projected flow and corner shape together in one owned-data native batch.

    The Python reference checks the deadline per candidate: a full layout family scored
    in Python can take far longer than the search budget. Native workers share the
    remaining budget and check during indexing, tracing and shape evaluation.
    """
    engine = current_engine() if using_native() else None
    if engine is None:
        scored: list[tuple[FlowScore, float, Shape]] = []
        for patch in patches:
            check_deadline(deadline, 'ranking adaptive flow connections')
            scored.append((evaluate(patch, outside), quality(patch), shape(patch)))
        return scored
    check_deadline(deadline, 'ranking adaptive flow connections')
    inputs = [(p.points, p.faces) for p in patches]
    points = dict(outside.points)
    ports = [(p.vertex, p.neighbor) for p in outside.ports]
    with native_call('ranking adaptive flow connections'):
        rows = engine.rank_quad_candidates(
            inputs, points, outside.faces, ports,
            remaining_seconds(deadline))
    check_deadline(deadline, 'ranking adaptive flow connections')
    return [(FlowScore(*metrics[:7], metrics[8]), metrics[7], Shape(*corners)) for metrics,
            corners in rows]


def point_partitions(ring: list[Vector], valences: list[int], reduction: int,
                     deadline: float | None) -> list[tuple[float, int, int, int]]:
    """Order every four-side decomposition without discarding low-priority states."""
    return partition_groups(ring, valences, (reduction,), deadline)[0]


def _reference_partitions(ring: list[Vector], valences: list[int], reduction: int,
                          deadline: float | None) -> list[tuple[float, int, int, int]]:
    """The Python Code Only implementation of `point_partitions`."""
    count = len(ring)
    candidates: list[tuple[float, int, int, int]] = []
    lengths = [(b-a).length for a, b in zip(ring, ring[1:]+ring[:1])]
    spacing = median(lengths)
    corner_costs = [
        abs((ring[i-1]-v).normalized().dot( (ring[(i+1) % count]-v).normalized())) for i,
        v in enumerate(ring)]
    joined_costs = [(valence-4)**2 for valence in valences]
    for width in range(max(1, reduction+1), count//2):
        check_deadline(deadline, 'partitioning the adaptive boundary')
        height = (count - 2*width + reduction)//2
        if height < 1:
            continue
        lower = width-reduction
        for start in range(count):
            corners = [(start+i) % count for i in (0, width, width+height, width+height+lower)]
            corner_cost = sum(corner_costs[i] for i in corners)
            # Corner candidates should consume outside excess valence, not terminate
            # a promising straight incoming edge at a regular side vertex.
            joined = sum(joined_costs[i] for i in corners)/4
            aspect = abs(log(
                max(1e-15, (ring[corners[1]]-ring[corners[0]]).length) / max(1e-15, width*spacing)))
            candidates.append((corner_cost + .25*joined + aspect, start, width, height))
    return sorted(candidates)


def partition_groups(ring: list[Vector], valences: list[int], reductions: tuple[int, ...],
                     deadline: float | None) -> list[list[tuple[float, int, int, int]]]:
    engine = current_engine() if using_native() else None
    if engine is None:
        return [_reference_partitions(ring, valences, reduction, deadline)
                for reduction in reductions]
    with native_call('partitioning the adaptive boundary in Rust'):
        return engine.boundary_partitions(
            [tuple(p) for p in ring], valences, reductions,
            remaining_seconds(deadline))


def separated_transitions(width: int,row: int,change: int,inset: int) -> tuple[Transition,Transition]:
    return Transition(row,change,inset,3),Transition(row,change,width-3-inset,3)


def transition_variants(width: int, height: int, reduction: int) -> list[tuple[Transition, ...]]:
    """Enumerate the bounded transition family in its ranking/tie-break order."""
    variants: list[tuple[Transition, ...]] = []
    if reduction == 0:
        variants.append(())
    elif reduction==2:
        for row in sorted({0, height//2, height-1}):
            for span in range(3, min(5, width)+1):
                for location in sorted({0, (width-span)//2, width-span}):
                    variants.append((Transition(row, -2, location, span),))
    elif reduction==4 and width>=7:
        for row in sorted({0,height//2,height-1}):
            for inset in sorted({0,(width-7)//2}):
                variants.append(separated_transitions(width,row,-2,inset))
    # A reduction followed by expansion can change which incoming loops
    # match the outgoing loops while retaining equal boundary counts.
    if reduction == 0 and width >= 3 and height >= 2:
        row_pairs = sorted({(0, height-1), (height//3, max(height//3+1, 2*height//3))})
        for span in range(3, min(5, width)+1):
            locations = sorted({0, (width-span)//2, width-span})
            for first, second, (top, bottom) in product(locations, locations, row_pairs):
                variants.append(
                    (Transition(top, -2, first, span), Transition(bottom, 2, second, span)))
    return variants


type SearchInput = adaptive_input.Boundary | adaptive_input.RetainedBoundary


def _portfolio_candidates(portfolio: NativePreviewPortfolio, boundary: int,
                          label: str) -> list[Candidate]:
    return [Candidate((portfolio, index, boundary), FlowScore(*metrics[:7], metrics[8]),
                      label, metrics[7], corners=Shape(*corners), portfolio=portfolio)
            for index, (metrics, corners), _, _, _ in portfolio.rows()]


def _clipped_candidate(source: SearchInput, outside: Outside | None, deadline: float | None,
                       mapping: MappedProjection | None = None,
                       plan: NativeFullPlan | None = None) -> Candidate | None:
    """Construct and rank a cropped lattice without creating candidate BMesh elements."""
    if plan is not None:
        with native_call('constructing a retained cropped grid'):
            seconds = remaining_seconds(deadline)
            if isinstance(source,adaptive_input.RetainedBoundary):
                portfolio = source.native.clipped(plan,seconds)
            else:
                fans = source.fans
                portfolio = plan.clipped(fans.counts,fans.eligible,fans.open_rim,
                    [(min(chord),max(chord)) for chord in fans.chords],seconds)
        if portfolio is None:
            return None
        return _portfolio_candidates(portfolio, source.count, 'clipped grid')[0]
    assert outside is not None
    clipped = infer_clipped(source.fans, deadline)
    if clipped is None:
        return None
    layout = owned_clipped([Vector(p) for p in source.points], clipped, deadline)
    patch = Patch(source.count, tuple((p.x, p.y, p.z) for p in layout.points),
                  tuple(layout.faces))
    return _preview_candidate(patch,'clipped grid',outside,deadline,mapping)


def _pole_candidates(source: SearchInput, outside: Outside | None, deadline: float | None,
                     mapping: MappedProjection | None = None,
                     plan: NativeFullPlan | None = None) -> Iterator[Candidate]:
    """Infer pole layouts from complete outside quad fans, excluding existing chords."""
    if plan is not None:
        with native_call('constructing retained pole grids'):
            seconds = remaining_seconds(deadline)
            portfolio = (source.native.poles(plan,seconds)
                         if isinstance(source,adaptive_input.RetainedBoundary) else
                         plan.poles(source.fans.counts,source.fans.eligible,
                            [(min(chord),max(chord)) for chord in source.fans.chords],seconds))
        yield from _portfolio_candidates(portfolio, source.count, 'pole grid')
        return
    assert outside is not None
    if not source.fans.eligible:
        return
    counts = list(source.fans.counts)
    ring = [Vector(p) for p in source.points]
    for layout in infer_pole(counts, lambda: check_deadline(deadline, 'tracing pole grids')):
        patch = position_pole_points(layout, ring)
        if any(frozenset((a, b)) in source.fans.chords for face in patch.faces for a,
               b in zip(face, face[1:]+face[:1])):
            continue
        yield _preview_candidate(patch,'pole grid',outside,deadline,mapping)


def _preview_candidate(raw: Patch, label: str, outside: Outside, deadline: float | None,
                       mapping: MappedProjection | None) -> Candidate:
    if mapping is None:
        return Candidate(raw,evaluate(raw,outside),label,quality(raw))
    projected = (mapping.preview or mapping.project)(raw)
    if projected is None:
        # A preview can miss the source domain and still fit later. Keep it available
        # without comparing working coordinates against physical outside geometry.
        return Candidate(raw,FlowScore(len(outside.ports), 0, float('inf'), float('inf'),
                                       float('inf'), float('inf'), len(raw.points),
                                       float('inf')),label,float('inf'),
            corners=Shape(float('inf'),float('inf'),float('inf')))
    flow,ratio,corners = guided_scores([projected],outside,deadline)[0]
    return Candidate(raw,flow,label,ratio,corners=corners)


def search_input(source: SearchInput, normal: Vector, deadline: float | None, *,
                 invariant_masks: tuple[int, ...] = (),
                 project: Callable[[Patch], ProjectedCandidate] | None = None,
                 initial_only: bool = False, corner_family: bool = False) -> Candidate:
    progress = _SearchProgress()
    try:
        result = _search(source, normal, deadline, invariant_masks=invariant_masks, project=project,
                         progress=progress, initial_only=initial_only)
    except CalculationLimit as error:
        if progress.best is None:
            raise
        event('adaptive_search_stopped', stage=error.stage, retained=True)
        result = replace(progress.best, search_limited=True)
    deadline = fill_refinement.deadline(deadline, result.corners.worst if result.corners else 1.)
    if corner_family and source.count>=12 and (deadline is None or monotonic()<deadline):
        stop = None if deadline is None else monotonic()+min(.5,(deadline-monotonic())*.1)
        try:
            extra = three_sided_input(source,normal,stop,masks=invariant_masks,project=project)
        except CalculationLimit:
            extra = None
        except CircleRetry as error:
            # The extra family is optional: its refusal must not replace a valid result.
            event('three_sided_refused', reason=str(error))
            extra = None
        if extra is not None and extra.rank<result.rank:
            return replace(extra,search_limited=result.search_limited or extra.search_limited)
    return result


def require_even(count: int) -> None:
    if count % 2 != 0:
        raise CircleRetry(f'This boundary has {count} edges. Adaptive Fill needs an even '
                          + 'boundary for an all-quad fill. Choose Tris in Allowances or '
                          + 'select an even boundary.')


def _search(source: SearchInput, normal: Vector, deadline: float | None, *,
            invariant_masks: tuple[int, ...] = (),
            project: Callable[[Patch], ProjectedCandidate] | None = None,
            progress: _SearchProgress, initial_only: bool = False) -> Candidate:
    """Compare a bounded family; failure never falls back to a triangle-containing fill."""
    can_retain = using_native() and (project is None or isinstance(project,RetainedProjection)
        or isinstance(project,MappedProjection) and project.chart is not None
        and project.owned is not None)
    if isinstance(source,adaptive_input.RetainedBoundary) and not can_retain:
        source = source.exported
    count = source.count
    require_even(count)
    if (isinstance(source,adaptive_input.RetainedBoundary)
            and (project is None or isinstance(project,MappedProjection)
                 or isinstance(project,RetainedProjection) and project.native is not None)):
        with native_call('searching the retained even remainder', failure=True):
            selected = source.native.search((normal.x,normal.y,normal.z),invariant_masks,
                MIRROR_DISTANCE,remaining_seconds(deadline),
                initial_only,project.chart if isinstance(project,MappedProjection) else None,
                project.strength if isinstance(project,MappedProjection) else 1.,
                project.native if isinstance(project,RetainedProjection) else None)
        if selected is None:
            raise CircleRetry('The retained full-resolution families found no valid fill.')
        raw,(metrics,corners),label,limited,missed = selected
        return Candidate((raw,0,count),FlowScore(*metrics[:7],metrics[8]),label,metrics[7],
                         search_limited=limited,corners=Shape(*corners),native=raw,missed=missed)
    retained = source.native if isinstance(source,adaptive_input.RetainedBoundary) else None
    ring = [] if retained is not None else [Vector(p) for p in source.points]
    outside = None if retained is not None else source.outside

    def fitted_candidate(patch: Patch | NativeExpansion, label: str,
                         queue: NativeRanker | None = None) -> Candidate | None:
        """Assess a fit that every caller has already validated and checked for symmetry."""
        candidate = _evaluated_candidate(patch, queue, count, invariant_masks, 1, normal,
                                         outside, project, deadline, label=label)
        progress.keep(candidate)
        return candidate
    prefitted: dict[Candidate, Candidate | None] = {}
    def fitted_results(batch: list[Candidate]) -> Generator[Candidate]:
        missing = [candidate for candidate in batch if candidate not in prefitted]
        for candidate in batch:
            if candidate in prefitted and (accepted := prefitted[candidate]) is not None:
                yield accepted
        retained: dict[NativePreviewPortfolio,list[Candidate]] = {}
        ordinary: list[Candidate] = []
        for candidate in missing:
            if candidate.portfolio is not None:
                owner = candidate.portfolio
                retained.setdefault(owner,[]).append(candidate)
            else:
                ordinary.append(candidate)
        for owner,candidates in retained.items():
            labels = {c.source[1]:c.label for c in candidates if not isinstance(c.source,Patch)}
            by_index = {c.source[1]:c for c in candidates if not isinstance(c.source,Patch)}
            queue = owner.fit_queue(list(labels),
                                    remaining_seconds(deadline),
                                    invariant_masks, MIRROR_DISTANCE)
            try:
                with native_call('fitting retained adaptive previews', failure=True):
                    while (ready := queue.take_ready()) is not None:
                        index,raw,(metrics,corners) = ready
                        if project is None or isinstance(project, MappedProjection):
                            accepted = Candidate((raw,0,count), FlowScore(*metrics[:7],metrics[8]),
                                                 labels[index], metrics[7], corners=Shape(*corners), native=raw)
                            progress.keep(accepted)
                        else:
                            accepted = fitted_candidate(raw, labels[index], queue)
                        prefitted[by_index[index]] = accepted
                        if accepted is not None:
                            yield accepted
            finally:
                queue.close()
            for candidate in candidates:
                _ = prefitted.setdefault(candidate,None)
        missing = ordinary
        if not missing:
            return
        with fit_points_stream([c.patch for c in missing], normal, deadline) as stream:
            for index, fitted in stream:
                accepted = None
                if (fitted is not None
                        and invariant(fitted, invariant_masks, MIRROR_DISTANCE, deadline)):
                    accepted = fitted_candidate(fitted, missing[index].label)
                prefitted[missing[index]] = accepted
                if accepted is not None:
                    yield accepted

    structured: list[Candidate] = []
    def prepare_structured(plan: NativeFullPlan | None) -> None:
        def add(batch: list[Candidate], every: bool = False) -> None:
            structured.extend(batch)
            selected = sorted(batch,key=lambda candidate:candidate.rank)
            if not every:
                selected = selected[:1]
            for _ in fitted_results(selected):
                pass  # Fitting retains each accepted candidate in progress.
        clipped = _clipped_candidate(source,outside,deadline,mapping,plan)
        if clipped is not None:
            add([clipped])
        if plan is not None:
            with native_call('constructing retained sector fans'):
                sectors = plan.sectors(remaining_seconds(deadline))
            add(_portfolio_candidates(sectors,count,'sector fan'),True)
        else:
            assert outside is not None
            add([_preview_candidate(patch,'sector fan',outside,deadline,mapping)
                 for patch in sector_fans(source.points)],True)
        add(list(_pole_candidates(source,outside,deadline,mapping,plan)))

    layouts: list[LayoutSpec] = []
    labels: list[str] = []
    deferred_partitions: list[tuple[float, int, int, int, int]] = []
    seen_regular: set[tuple[int, ...]] = set()
    engine = current_engine() if using_native() else None
    mapping = project if isinstance(project,MappedProjection) else None
    native_plan = engine is not None and (mapping is None or mapping.chart is not None)
    if not native_plan:
        assert outside is not None
        reductions=(0,2,4)
        for reduction, ordered_partitions in zip(
            reductions, partition_groups(ring,list(source.fans.valences),reductions,deadline),
            strict=True):
            if reduction==4:
                ordered_partitions=[p for p in ordered_partitions if p[2]>=7]
            deferred_partitions.extend((score, reduction, start, width, height) for score, start,
                                       width, height in ordered_partitions[12:])
            for _, start, width, height in ordered_partitions[:12]:
                check_deadline(deadline, 'searching adaptive quad layouts')
                for transitions in transition_variants(width, height, reduction):
                    check_deadline(deadline, 'ranking adaptive flow connections')
                    if not transitions:
                        key = regular_key(width, height, start)
                        if key in seen_regular:
                            continue
                        seen_regular.add(key)
                    layouts.append((width, height, transitions, start))
                    labels.append('transitions' if transitions else 'grid')
    preview_search = (_reference_previews if engine is None or (
        mapping is not None and mapping.chart is None) else _native_previews)
    if native_plan:
        previews,initial_fitted,plan = _native_previews(
            ring, layouts, labels, normal, outside, deadline, invariant_masks, progress,
            fitted_candidate,mapping,
            valences=None if retained is not None else source.fans.valences,
            native_assessment=project is None or isinstance(project,MappedProjection),
            retained=retained,before_plan=prepare_structured)
    else:
        assert outside is not None
        prepare_structured(None)
        previews,initial_fitted,plan = preview_search(ring, layouts, labels, normal, outside, deadline,
                                                 invariant_masks, progress, fitted_candidate,
                                                 mapping)
    prefitted.update(initial_fitted)
    candidates = structured+list(previews)
    ranked = sorted(candidates, key=lambda c: c.rank)
    best = progress.best
    # Keep a representative of each regular-grid family in the geometric comparison,
    # even when an unrelaxed transition preview optimistically ranks ahead of it.
    finalists = ranked[:12]
    # Unfitted transitions can look distorted yet relax well. Preserve promising
    # loop connections alongside shape-led previews instead of allowing either
    # heuristic to monopolize the first fitting batch.
    for candidate in sorted(candidates, key=lambda c: c.score.rank(c.quality))[:12]:
        if candidate not in finalists:
            finalists.append(candidate)
    for label in ('grid', 'clipped grid', 'pole grid'):
        ordinary = next((c for c in ranked if c.label == label), None)
        if ordinary is not None and ordinary not in finalists:
            finalists.append(ordinary)
    finalists.extend(c for c in ranked if c.label == 'sector fan' and c not in finalists)

    def better(current: Candidate | None, candidate: Candidate) -> Candidate:
        return candidate if current is None or candidate.rank < current.rank else current

    def layout_results(batch: list[LayoutSpec], label: str) -> Generator[Candidate]:
        with fit_points_stream(list(batch), normal, deadline, ring) as stream:
            for _, fitted in stream:
                if (fitted is not None
                        and invariant(fitted, invariant_masks, MIRROR_DISTANCE, deadline)):
                    if (accepted := fitted_candidate(fitted, label)) is not None:
                        yield accepted

    def retained_family(plan: NativeFullPlan, rectangles: bool) -> Candidate | None:
        incumbent: Candidate | None = None
        queue = (plan.grid_queue if rectangles else plan.deferred_queue)(
            remaining_seconds(deadline), invariant_masks,
            MIRROR_DISTANCE)
        try:
            while (option := queue.take_ready(incumbent is None)) is not None:
                accepted = fitted_candidate(option, 'grid' if rectangles else 'deferred partition',
                                            queue)
                if accepted is not None:
                    incumbent = better(incumbent,accepted)
        except (TimeoutError,CalculationLimit) as error:
            if incumbent is None:
                raise CalculationLimit('fitting deferred adaptive layouts') from error
            incumbent = replace(incumbent,search_limited=True)
        except ValueError as error:
            raise native_solve_failure(error,'fitting deferred adaptive layouts') from error
        finally:
            queue.close()
            event('adaptive_partition_frontier', rectangles=rectangles,
                  deferred_partitions=plan.deferred_partitions, examined_layouts=queue.generated,
                  active_after_close=queue.active_jobs)
        return incumbent

    def collect(results: Iterator[Candidate], incumbent: Candidate | None) -> Candidate | None:
        try:
            for candidate in results:
                incumbent = better(incumbent, candidate)
                if fill_refinement.finished(incumbent.corners.worst if incumbent.corners else 1.):
                    return replace(incumbent,search_limited=True)
        except CalculationLimit:
            if incumbent is None:
                raise
            incumbent = replace(incumbent, search_limited=True)
        return incumbent

    best = collect(fitted_results(finalists), best)
    deferred = [c for c in ranked if c not in finalists]
    event('adaptive_frontier', generated=len(ranked), examined=len(finalists),
          deferred=len(deferred), discarded=0)
    if best is None and initial_only:
        raise CircleRetry('The initial full-resolution candidate families found no valid seed.')
    if best is None:
        # Preview rank orders work; it does not prove a candidate cannot fit.
        # Keep the remainder available and examine it in score order before
        # switching to another construction family.
        pending_ranked = iter(deferred)
        while batch := list(islice(pending_ranked, 12)):
            best = collect(fitted_results(batch), best)
            if best is not None:
                break
    # Continue the same ordered frontier until a viable seed is found or cancelled.
    if best is None and plan is not None:
        best = retained_family(plan,False)
    if best is None and plan is None:
        def pending_layouts() -> Iterator[LayoutSpec]:
            for _, reduction, start, width, height in sorted(deferred_partitions):
                for transitions in transition_variants(width, height, reduction):
                    if not transitions:
                        key = regular_key(width, height, start)
                        if key in seen_regular:
                            continue
                        seen_regular.add(key)
                    yield width, height, transitions, start

        pending_partitions = pending_layouts()
        explored = 0
        try:
            while batch := list(islice(pending_partitions, 64 if using_native() else 16)):
                for candidate in layout_results(batch, 'deferred partition'):
                    best = better(best, candidate)
                explored += len(batch)
                if best is not None:
                    break
        except CalculationLimit:
            if best is None:
                raise
            best = replace(best, search_limited=True)
        event('adaptive_partition_frontier', deferred_partitions=len(deferred_partitions),
              examined_layouts=explored)
    if best is None and plan is not None:
        best = retained_family(plan,True)
    if best is None and plan is None:
        # Flow scores on unfitted previews do not establish geometric feasibility.
        # Exhaust the rectangular family before claiming that this search failed;
        # stair-step rims can invalidate every cheaply shortlisted partition.
        def rectangles() -> Iterator[LayoutSpec]:
            seen: set[tuple[int, ...]] = set()
            for width in range(1, count//2):
                for start in range(count):
                    height = count//2-width
                    key = regular_key(width, height, start)
                    if key not in seen:
                        seen.add(key)
                        yield width, height, (), start
        pending = rectangles()
        try:
            while batch := list(islice(pending, 64)):
                for candidate in layout_results(batch, 'grid'):
                    best = better(best, candidate)
                if best is not None:
                    break
        except CalculationLimit:
            if best is None:
                raise
            best = replace(best, search_limited=True)
    if best is None:
        event('adaptive_search_result', boundary=count, accepted=False)
        raise CircleRetry('Adaptive Fill found no valid layout among the all-quad fills it tried.')
    # Deferred candidates are examined only when no finalist fits, so leaving them
    # unexamined is not a budget limit: more search time would not reach them.
    event('adaptive_search_result', boundary=count, accepted=True, label=best.label,
          unexamined=len(deferred))
    return best


@dataclass(frozen=True)
class EarPosition:
    """A compact triangle placement; build its even remainder only when searching it."""
    capture: Callable[[float | None], SearchInput]
    assemble: Callable[[Candidate, float | None], Patch | None]
    native_spec: tuple[int, Point | None] | None = None


def _captured_ear(native: NativeEarPositions, index: int, reconstructed: bool,
                  physical: Point | None, deadline: float | None) -> SearchInput:
    with native_call('capturing an even remainder'):
        retained = native.capture_retained(index, reconstructed, physical,
            remaining_seconds(deadline))
    return adaptive_input.RetainedBoundary(retained)


def _reconstruction_specs(graph: adaptive_input.Graph, ring: tuple[int, ...], normal: Vector,
                          deadline: float | None, native: NativeEarPositions | None
                          ) -> Iterator[tuple[int, Point, int, int]]:
    if native is not None:
        with native_call('reconstructing a boundary triangle'):
            while (record := native.next_reconstruction()) is not None:
                i, p, donor, opposite = record
                yield i, (p[0], p[1], p[2]), donor, opposite
        return
    count = len(ring)
    points = tuple(graph.points[v] for v in ring)
    vectors = [Vector(p) for p in points]
    scale = max((p-vectors[0]).length for p in vectors)
    tolerance = max(scale*scale*1e-10, 1e-20)
    for i, a in enumerate(ring):
        check_deadline(deadline, 'reconstructing a boundary triangle')
        c = ring[(i+1) % count]
        edge = frozenset((a, c))
        faces = [j for j, face in enumerate(graph.faces)
                 if any(frozenset((u, v)) == edge for u, v in zip(face, face[1:]+face[:1]))]
        if len(faces) != 1:
            continue
        donor = faces[0]
        if len(graph.faces[donor]) != 3 or graph.hidden[donor]:
            continue
        opposite = next(v for v in graph.faces[donor] if v not in (a, c))
        x, z = Vector(graph.points[a]), Vector(graph.points[c])
        position = x+z-Vector(graph.points[opposite])
        if (z-x).cross(position-x).dot(normal) <= tolerance:
            continue
        yield i, (position.x, position.y, position.z), donor, opposite


def reconstruction_positions(graph: adaptive_input.Graph, ring: tuple[int, ...], normal: Vector,
                             deadline: float | None, invariant_masks: tuple[int, ...], *,
                             physical: dict[int,Point] | None = None,
                             mapping: MappedProjection | None = None,
                             native: NativeEarPositions | None = None) -> Iterator[EarPosition]:
    """Every outside triangle that can be replaced virtually; search never touches native topology."""
    points = tuple(graph.points[v] for v in ring)
    count = len(ring)
    for i, added, donor, opposite in _reconstruction_specs(graph, ring, normal, deadline, native):
        edge = frozenset((ring[i], ring[(i+1) % count]))
        d = len(graph.points)
        inner_count = count+1

        def capture(limit: float | None, *, i: int = i, added: Point = added, donor: int = donor,
                    edge: frozenset[int] = edge, opposite: int = opposite) -> SearchInput:
            mapped = physical
            added_physical: Point | None = None
            if mapping is not None and mapping.sample is not None:
                sampled = mapping.sample((added,),limit)[0]
                if sampled is None:
                    raise CircleRetry('The reconstructed triangle leaves the source surface.')
                added_physical = (sampled[0][0],sampled[0][1],sampled[0][2])
                if native is None:
                    mapped = (physical or {}) | {d:added_physical}
            if native is not None:
                return _captured_ear(native, i, True, added_physical, limit)
            virtual = graph.replaced(points=graph.points+(added,))
            virtual = virtual.with_face((ring[(i+1) % count], d, ring[i], opposite),
                                        remove_face=donor, remove_edge=edge)
            return virtual.boundary(ring[:i+1]+(d,)+ring[i+1:], limit, physical=mapped)

        def assemble(core: Candidate, limit: float | None, *, i: int = i, added: Point = added,
                     inner: int = inner_count) -> Patch | None:
            mapping = list(range(i+1))+[count]+list(range(i+1, count))
            mapping.extend(range(count+1, len(core.patch.points)))
            polygons = ((i, (i+1) % count, count),)+tuple(
                tuple(mapping[v] for v in face) for face in core.patch.faces)
            patch = Patch(count, points+(added,)+core.patch.points[inner:], polygons)
            fitted = fit(patch, normal, limit)
            if fitted is not None and invariant(fitted, invariant_masks, MIRROR_DISTANCE, limit):
                return fitted
            return None
        yield EarPosition(capture, assemble, (i, added))


def _ear_indices(graph: adaptive_input.Graph, ring: tuple[int, ...], normal: Vector,
                 deadline: float | None, invariant_masks: tuple[int, ...],
                 native: NativeEarPositions | None) -> Iterator[int]:
    if native is not None:
        with native_call('placing the parity triangle'):
            while (index := native.next_ear()) is not None:
                yield index
        return
    points = tuple(graph.points[v] for v in ring)
    vectors = [Vector(p) for p in points]
    count = len(ring)
    scale = max((p-vectors[0]).length for p in vectors)
    tolerance = max(scale*scale*1e-10, 1e-20)
    existing = {frozenset(edge) for edge in graph.edges}
    maps = reflection_maps(Patch(count,points,()),invariant_masks,MIRROR_DISTANCE,deadline)
    if maps is None:
        return
    for i in range(count):
        check_deadline(deadline, 'placing the parity triangle')
        previous, following = (i-1) % count, (i+1) % count
        a, b, c = vectors[previous], vectors[i], vectors[following]
        if (b-a).cross(c-a).dot(normal) <= tolerance:
            continue
        ear = (previous, i, following)
        if any(frozenset(mapping[v] for v in ear) != frozenset(ear) for mapping in maps):
            continue
        if frozenset((ring[previous], ring[following])) in existing:
            continue
        triangle = [a, b, c]
        if any(all((v-u).cross(vertex-u).dot(normal) >= -tolerance for u,
                   v in zip(triangle, triangle[1:]+triangle[:1]))
               for j, vertex in enumerate(vectors) if j not in ear):
            continue
        if polygon_failure(triangle, normal, batch_trials.area(triangle), deadline) is not None:
            continue
        yield i


def ear_positions(graph: adaptive_input.Graph, ring: tuple[int, ...], normal: Vector,
                  deadline: float | None, invariant_masks: tuple[int, ...], *,
                  physical: dict[int,Point] | None = None,
                  native: NativeEarPositions | None = None) -> Iterator[EarPosition]:
    """Every owned invariant ear whose even remainder can be searched without native mutation."""
    points = tuple(graph.points[v] for v in ring)
    count = len(ring)
    for i in _ear_indices(graph, ring, normal, deadline, invariant_masks, native):
        ear = ((i-1) % count, i, (i+1) % count)
        inner_count = count-1

        def capture(limit: float | None, *, i: int = i,
                    ear: tuple[int, int, int] = ear) -> SearchInput:
            if native is not None:
                return _captured_ear(native, i, False, None, limit)
            virtual = graph.with_face(tuple(ring[j] for j in ear))
            return virtual.boundary(ring[:i]+ring[i+1:], limit, physical=physical)

        def assemble(core: Candidate, limit: float | None, *, i: int = i,
                     ear: tuple[int, int, int] = ear, inner: int = inner_count) -> Patch | None:
            mapping = list(range(i))+list(range(i+1, count))
            mapping.extend(range(count, count+len(core.patch.points)-inner))
            polygons = (ear,)+tuple(tuple(mapping[v] for v in face) for face in core.patch.faces)
            patch = Patch(count, points+core.patch.points[inner:], polygons)
            if invariant(patch, invariant_masks, MIRROR_DISTANCE, limit):
                return patch
            return None
        yield EarPosition(capture, assemble, (i, None))


# The least time one triangle placement's probe gets. Its previews alone take a few
# tenths of a second in Rust on a large rim; below this a probe can only time out.
EAR_PROBE_FLOOR = 0.5


def search_mixed_input(graph: adaptive_input.Graph, ring: tuple[int, ...], normal: Vector,
                       deadline: float | None, *, invariant_masks: tuple[int, ...] = (),
                       project: Callable[[Patch],ProjectedCandidate] | None = None) -> Candidate:
    """Compare every valid one-triangle ear and fit the remaining even quad boundary.

    Each placement first gets a bounded probe (its initial candidate families, under an
    equal share of half the remaining budget); a probe that finds a fit is that
    placement's full result, because the full search only continues past the initial
    families when none of them fits. Only when no probe fits does the search spend the
    rest of the budget on full searches in placement order, so one placement can no
    longer consume the whole budget before the second is tried.
    """
    mapping = project if isinstance(project,MappedProjection) else None
    if len(ring)>=5 and (project is None or mapping is not None and mapping.chart is not None
            and mapping.owned is not None or isinstance(project,RetainedProjection)
            and project.native is not None):
        native_mixed = graph.native_ears(ring,(normal.x,normal.y,normal.z),invariant_masks,
                                         MIRROR_DISTANCE,deadline)
        if native_mixed is not None:
            working_rows = ([] if mapping is None else None if mapping.working_keys is None else
                [i for i,key in enumerate(graph.vertex_keys) if key in mapping.keys])
            with native_call('searching retained triangle placements', failure=True):
                selected = native_mixed.search(None if mapping is None else mapping.chart,
                    1. if mapping is None else mapping.strength,working_rows,
                    project.native if isinstance(project,RetainedProjection) else None)
            if selected is None:
                raise CircleRetry('No valid one-triangle placement was found for this boundary.')
            (raw,(metrics,corners),label,limited,missed),position_count,probed,skipped = selected
            event('adaptive_mixed_probes',boundary=len(ring),positions=position_count,probed=probed,
                  skipped=skipped,found=True)
            return Candidate((raw,0,len(ring)),FlowScore(*metrics[:7],metrics[8]),label,metrics[7],
                             search_limited=limited,corners=Shape(*corners),native=raw,
                             missed=missed)
    physical: dict[int,Point] | None = None
    if mapping is not None and mapping.sample is not None:
        working = [i for i,key in enumerate(graph.vertex_keys) if key in mapping.keys]
        sampled = mapping.sample(tuple(graph.points[i] for i in working),deadline)
        if any(p is None for p in sampled):
            raise ValueError('A prepared working row is outside its source surface.')
        physical = {i:(p[0][0],p[0][1],p[0][2]) for i,
                    p in zip(working,sampled,strict=True) if p is not None}
    source = graph.boundary(ring, deadline, physical=physical)
    points, outside = source.points, source.outside
    count = len(ring)
    best: Candidate | None = None
    limited = False
    probed = skipped = 0
    positions: list[EarPosition] = []
    queue: NativeFullResolutionQueue | None = None

    def consider(current: Candidate | None, patch: Patch | NativeExpansion) -> Candidate | None:
        if not isinstance(patch, Patch):
            assert queue is not None
            projected_native = patch
            missed = 0
            if isinstance(project, MappedProjection):
                assert project.owned is not None
                shaped_native = project.owned(patch)
                if shaped_native is None:
                    return current
                projected_native = shaped_native
            elif isinstance(project, RetainedProjection):
                shaped = project.owned(patch)
                if shaped is None:
                    return current
                projected_native, missed = shaped
            with native_call('ranking a retained mixed candidate', failure=True):
                metrics, corners = queue.rank_mixed(projected_native, patch)
            candidate = Candidate((patch, 0, count), FlowScore(*metrics[:7], metrics[8]),
                'one triangle', metrics[7], corners=Shape(*corners), missed=missed, native=patch)
            if current is not None and current.rank <= candidate.rank:
                return current
            event('adaptive_mixed_best', boundary=len(ring), rank=list(candidate.rank))
            return candidate
        proposed = ProjectedCandidate(patch) if project is None else project(patch)
        if not proposed.valid:
            return current
        if not proposed.validated and not invariant(proposed.patch, invariant_masks,
                                                    MIRROR_DISTANCE, deadline):
            return current
        flow,ratio = score_many([proposed.patch],outside,deadline)[0]
        candidate = Candidate(patch,flow,'one triangle',ratio,missed=proposed.missed)
        if current is not None and current.rank <= candidate.rank:
            return current
        event('adaptive_mixed_best', boundary=len(ring), rank=list(candidate.rank))
        return candidate
    if count == 3:
        patch = Patch(count, points, ((0, 1, 2),))
        if invariant(patch, invariant_masks, MIRROR_DISTANCE, deadline):
            candidate = consider(None,patch)
            if candidate is not None:
                return candidate
        raise CircleRetry('No valid one-triangle fill preserves the surface and symmetry.')

    engine = current_engine() if using_native() else None
    if engine is not None and (project is None or isinstance(project, RetainedProjection)
            or isinstance(project, MappedProjection) and project.owned is not None):
        with native_call('preparing mixed candidate assembly'):
            queue = engine.FullResolutionQueue(list(points), tuple(normal),
                (dict(outside.points), outside.faces, [(p.vertex,p.neighbor) for p in outside.ports]),
                remaining_seconds(deadline))

    def assemble(position: EarPosition, core: Candidate) -> Patch | NativeExpansion | None:
        if queue is not None and core.native is not None and position.native_spec is not None:
            index, added = position.native_spec
            with native_call('assembling a retained mixed candidate', failure=True):
                return queue.assemble_ear(core.native, index, added, invariant_masks, MIRROR_DISTANCE)
        return position.assemble(core, deadline)

    def search_position(position: EarPosition, limit: float | None, initial: bool) -> Candidate:
        boundary = position.capture(limit)
        core_project = (mapping.with_boundary(
            boundary.native if isinstance(boundary,adaptive_input.RetainedBoundary) else
            boundary.points,limit) if mapping is not None else None)
        if mapping is not None and core_project is None:
            raise CircleRetry('The even remainder leaves the source surface.')
        return search_input(boundary, normal, limit, invariant_masks=invariant_masks,
                            project=core_project, initial_only=initial)
    try:
        native_positions = graph.native_ears(ring, (normal.x, normal.y, normal.z), invariant_masks,
                                             MIRROR_DISTANCE, deadline, physical=physical)
        probe_end = None if deadline is None else monotonic()+(deadline-monotonic())/2
        # At most one reconstruction and one ear per rim vertex. This conservative
        # count gives probes a share without capturing every remainder up front.
        placements = chain(reconstruction_positions(graph, ring, normal, deadline, invariant_masks,
                                                    physical=physical, mapping=mapping,
                                                    native=native_positions),
                           ear_positions(graph, ring, normal, deadline, invariant_masks,
                                         physical=physical, native=native_positions))
        for index, position in enumerate(placements):
            if best is not None and fill_refinement.finished(best.corners.worst if best.corners else 1.):
                limited = True
                break
            positions.append(position)
            limit = deadline
            if probe_end is not None:
                remaining = probe_end-monotonic()
                if remaining <= 0:
                    skipped += 1
                    continue
                limit = min(deadline if deadline is not None else probe_end,
                            monotonic()+max(EAR_PROBE_FLOOR, remaining/max(1, 2*count-index)))
            probed += 1
            try:
                core = search_position(position,limit,True)
            except CalculationLimit:
                check_deadline(deadline, 'probing triangle placements')
                skipped += 1  # The probe's own share ran out, not the operation's budget.
                continue
            except CircleRetry:
                continue
            limited |= core.search_limited
            patch = assemble(position, core)
            if patch is not None:
                best = consider(best, patch)
        if best is None:
            # Full searches replace unsuccessful probes; their limits determine
            # completion, even if an earlier probe returned a partial unusable core.
            limited = False
            for position in positions:
                if best is not None and fill_refinement.finished(best.corners.worst if best.corners else 1.):
                    limited = True
                    break
                try:
                    core = search_position(position,deadline,False)
                except CalculationLimit:
                    # As in the Rust search: an expired budget ends the placements, keeping
                    # a result already found and otherwise reporting the timeout itself.
                    if best is None:
                        raise
                    limited = True
                    break
                except CircleRetry:
                    continue
                limited |= core.search_limited
                patch = assemble(position, core)
                if patch is not None:
                    best = consider(best, patch)
        elif skipped > 0:
            limited = True
    except CalculationLimit:
        if best is None:
            raise
        limited = True
    finally:
        if queue is not None:
            queue.close()
    event('adaptive_mixed_probes', boundary=len(ring), positions=len(positions), probed=probed,
          skipped=skipped, found=best is not None)
    if best is None:
        raise CircleRetry('No tested one-triangle fill fit this boundary and symmetry.')
    return replace(best, search_limited=limited) if limited else best


@dataclass
class _GuidedCandidates:
    """Current ranked batch and the best validated result across search callbacks."""
    ranked: dict[Patch, tuple[ProjectedCandidate, Candidate]] = field(default_factory=dict)
    best: Candidate | None = None


def surface_spacing_input(source: Candidate, outside: Outside | NativeSearchBoundary,
                          normal: Vector,
                          deadline: float | None, masks: tuple[int, ...],
                          project: Callable[[Patch], ProjectedCandidate],
                          seconds: float) -> Candidate:
    """Polish projected spacing without changing topology, boundary or the operation deadline."""
    started = monotonic()
    stop = min(started+seconds, deadline) if deadline is not None else started+seconds
    if (isinstance(project, RetainedProjection) and project.polish is not None
            and source.native is not None):
        result = project.polish(source.native, outside, max(0.,stop-monotonic()))
        if result is None:
            event('surface_spacing',polish_seconds=monotonic()-started,accepted=0,changed=False)
            return source
        candidate,(metrics,corners),accepted,missed = result
        count = source.source.boundary if isinstance(source.source,Patch) else source.source[2]
        event('surface_spacing',polish_seconds=monotonic()-started,accepted=accepted,changed=True)
        return replace(source, source=(candidate,0,count),
                       score=FlowScore(*metrics[:7],metrics[8]), quality=metrics[7],
                       corners=Shape(*corners), missed=missed, native=candidate, completion=None)
    if not isinstance(outside,Outside):
        outside = adaptive_input.Boundary.from_native(outside.export()).outside
    if isinstance(project,MappedProjection) and project.chart is not None:
        chart = project.chart
        arguments = (
            (dict(outside.points),outside.faces,[(p.vertex,p.neighbor) for p in outside.ports]),
            project.strength, max(0.,stop-monotonic()))
        try:
            if source.native is not None:
                result = chart.polish_expansion(source.native,*arguments)
            else:
                raw = source.patch
                result = chart.polish_geometry(raw.points,raw.faces,*arguments)
        except TimeoutError:
            result = None
        except ValueError as error:
            raise native_solve_failure(error,'refining surface spacing') from error
        if result is None:
            event('surface_spacing',polish_seconds=monotonic()-started,accepted=0,changed=False)
            return source
        candidate,(metrics,corners),accepted = result
        count = source.source.boundary if isinstance(source.source,Patch) else source.source[2]
        event('surface_spacing',polish_seconds=monotonic()-started,accepted=accepted,changed=True)
        return replace(source, source=(candidate,0,count),
                       score=FlowScore(*metrics[:7],metrics[8]), quality=metrics[7],
                       corners=Shape(*corners), missed=0, native=candidate, completion=None)
    best = source
    accepted = 0
    def check() -> None:
        check_deadline(stop, 'refining surface spacing')
    try:
        check()
        projected = project(source.patch)
        if not projected.valid:
            return source
        check()
        flow, ratio, corners = guided_scores([projected.patch], outside, stop)[0]
        scored = replace(source, score=flow, quality=ratio, corners=corners,
                         missed=projected.missed)
        neighbors: list[set[int]] = [set() for _ in source.patch.points]
        for i, face in enumerate(source.patch.faces):
            if i % 256 == 0:
                check()
            for a, b in zip(face, face[1:]+face[:1]):
                neighbors[a].add(b)
                neighbors[b].add(a)
        adjacency = [tuple(sorted(row)) for row in neighbors]
        unit = normal.normalized()
        for _ in range(4):
            check()
            raw = best.patch
            positions = [Vector(p) for p in projected.patch.points]
            shifts: list[Vector] = []
            limits: list[float] = []
            for i, adjacent in enumerate(adjacency):
                if i % 128 == 0:
                    check()
                weights = [(positions[j]-positions[i]).length for j in adjacent]
                total = sum(weights)
                delta = (sum((positions[j]*w for j, w in zip(adjacent, weights, strict=True)),
                             Vector())/total-positions[i]) if total > 0 else Vector()
                shifts.append(
                    delta if isinstance(project,MappedProjection) else delta-unit*delta.dot(unit))
                # This is a local spacing adjustment, not a way to jump surface branches.
                limits.append((.5*min(weights, default=0.))**2)
            if isinstance(project,MappedProjection) and project.pullback is not None:
                shifts = [Vector(p) for p in project.pullback(
                    raw.points, tuple((v.x,v.y,v.z) for v in shifts), stop)]
            prior = best
            for fraction in (.5, .25, .1):
                check()
                points = raw.points[:raw.boundary]+tuple(
                    (p.x, p.y, p.z) for i in range(raw.boundary, len(raw.points))
                    for p in [Vector(raw.points[i])+shifts[i]*fraction])
                candidate = Patch(raw.boundary, points, raw.faces)
                if not invariant(candidate, masks, MIRROR_DISTANCE, stop):
                    continue
                proposal = project(candidate)
                check()
                if (not proposal.valid
                        or proposal.patch.points[:raw.boundary]
                        != projected.patch.points[:raw.boundary]
                        or proposal.missed > projected.missed
                        or proposal.outside > projected.outside
                        or any((Vector(proposal.patch.points[i])-positions[i]).length_squared
                               > limits[i]
                               for i in range(raw.boundary, len(points)))):
                    continue
                flow, ratio, corners = guided_scores([proposal.patch], outside, stop)[0]
                trial = replace(source, source=candidate, score=flow, quality=ratio,
                                corners=corners, missed=proposal.missed, native=None, completion=proposal)
                if trial.rank[1] >= scored.rank[1]-1e-5*max(1., abs(scored.rank[1])):
                    continue
                if not proposal.validated and (not invariant(proposal.patch, masks,
                                                             MIRROR_DISTANCE, stop)
                        or validate_trials(proposal.patch, (proposal.patch.points,), normal, stop)
                        is None):
                    continue
                # Publish only a completed check. A later timeout retains this incumbent.
                check()
                best, scored, projected = trial, trial, proposal
                accepted += 1
            if best is prior:
                break
    except CalculationLimit:
        pass  # Optional polishing never discards the completed search result.
    event('surface_spacing', polish_seconds=monotonic()-started, accepted=accepted,
          changed=best is not source)
    return best



def guided_improve_input(source: Candidate, outside: Outside | NativeSearchBoundary, normal: Vector,
                         deadline: float | None, masks: tuple[int, ...],
                         project: Callable[[Patch], ProjectedCandidate] | None = None) -> Candidate:
    deadline = fill_refinement.deadline(deadline, source.corners.worst if source.corners else 1.)
    if deadline is not None and monotonic() >= deadline:
        return replace(source,search_limited=True)
    mapped=project if isinstance(project,MappedProjection) else None
    retained=project if isinstance(project,RetainedProjection) else None
    if (source.native is not None and not isinstance(outside,Outside) and using_native()
            and (project is None or mapped is not None and mapped.chart is not None
                 or retained is not None and retained.native is not None)):
        try:
            selected,improved,limited,evaluated,accepted,passes,stalled,composed=outside.guided(source.native,
                (normal.x,normal.y,normal.z),masks,None if mapped is None else mapped.chart,
                1. if mapped is None else mapped.strength,None if retained is None else retained.native,
                remaining_seconds(deadline))
        except TimeoutError:
            return replace(source,search_limited=True)
        if selected is None:
            return replace(source,search_limited=source.search_limited or limited)
        candidate,(metrics,corners),missed=selected
        event('guided_result',strategy='retained_batch_improvement',evaluated=evaluated,
              accepted=accepted,passes=passes,limited=limited,stalled=stalled,composed=composed)
        return replace(source,source=(candidate,0,outside.count),native=candidate,
            score=FlowScore(*metrics[:7],metrics[8]),quality=metrics[7],corners=Shape(*corners),
            missed=missed,label='guided search' if improved else source.label,
            search_limited=source.search_limited or limited,completion=None)
    if not isinstance(outside,Outside):
        outside=adaptive_input.RetainedBoundary(outside).outside

    def projected(patch: Patch) -> ProjectedCandidate:
        check_deadline(deadline, 'projecting guided candidates')
        proposal = ProjectedCandidate(patch) if project is None else project(patch)
        check_deadline(deadline, 'projecting guided candidates')
        return proposal

    seed = source
    seed_assessment: tuple[ProjectedCandidate, Candidate] | None = None

    # Retain only the current batch's projections, plus the best validated raw candidate.
    # Validation reuses ranking's projection and never needs to rescore after timeout.
    progress = _GuidedCandidates()
    def rank_ready(patches: list[Patch]) -> Iterator[tuple[int, tuple[float, ...]]]:
        nonlocal seed_assessment
        progress.ranked.clear()
        for index, raw in enumerate(patches):
            if raw == source.patch and seed_assessment is not None:
                proposal, candidate = seed_assessment
            else:
                proposal = projected(raw)
                if not proposal.valid:
                    yield index, (float('inf'),)
                    continue
                flow, ratio, corners = guided_scores([proposal.patch], outside, deadline)[0]
                if raw == source.patch:
                    candidate = replace(source, score=flow, quality=ratio, corners=corners,
                                        missed=proposal.missed, completion=proposal)
                    seed_assessment = proposal, candidate
                else:
                    candidate = Candidate(raw, flow, 'guided search', ratio, corners=corners,
                                          missed=proposal.missed, completion=proposal)
            progress.ranked[raw] = proposal, candidate
            yield index, candidate.rank

    def ranks(patches: list[Patch]) -> list[tuple[float, ...]]:
        return [rank for _, rank in rank_ready(patches)]

    def valid(patch: Patch) -> bool:
        nonlocal seed
        ranked = progress.ranked.get(patch)
        if ranked is None: return False
        proposal,candidate = ranked
        proposed = proposal.patch
        if not proposal.validated and (not invariant(proposed, masks, MIRROR_DISTANCE, deadline)
                or validate_trials(proposed, (proposed.points,), normal, deadline) is None):
            return False
        if patch == source.patch:
            seed = candidate
        if progress.best is None or candidate.rank < progress.best.rank:
            progress.best = candidate
        return True

    if recording_active():
        event('guided_seed', boundary=source.patch.boundary,
              points=[list(p) for p in source.patch.points],
              faces=[list(f) for f in source.patch.faces])
    def check() -> None:
        check_deadline(deadline, 'exploring guided rotations')
    try:
        result = improve(source.patch, partial(compound_neighborhood, masks=masks, steps=3,
                                               check=check, deadline=deadline,
                                               capacity=64), ranks, valid,
            passes=None, deadline=deadline, batch_size=1, rank_stream=rank_ready)
    except CalculationLimit as error:
        # Cancellation during ranking/validation retains the prior validated seed.
        event('guided_stopped', stage=error.stage)
        return replace(seed, search_limited=True)
    event('guided_result', strategy='batch_improvement', evaluated=result.evaluated,
          passes=result.passes, limited=result.limited, stalled=result.stalled,
          accepted=result.accepted, initial_rank=list(result.initial_rank),
          best_rank=list(result.rank))
    limited = source.search_limited or result.limited
    if not result.rank < result.initial_rank:
        # A search cut short may still have found an improvement with more time.
        return replace(seed, search_limited=limited)
    assert progress.best is not None
    return replace(progress.best, search_limited=limited)



@dataclass
class _CoarseTrace:
    spacing: int
    phase: int
    result: str = 'pending'
    examined: int = 0
    rank: tuple[float, ...] = ()

    def payload(self) -> dict[str, Json]:
        return dict(spacing=self.spacing, phase=self.phase, result=self.result,
                    examined=self.examined, rank=list(self.rank))


@dataclass
class _CoarseSource:
    spacing: int
    selected: tuple[int, ...]
    points: list[Point]
    specs: Iterator[LayoutSpec]
    info: _CoarseTrace
    context: int = -1
    examined: int = 0
    spacing_independent: bool = True
    constructed: bool = False


@dataclass(frozen=True)
class _LayoutTask:
    source: _CoarseSource
    spec: LayoutSpec


@dataclass(frozen=True)
class _FitTask:
    source: _CoarseSource
    patch: Patch


@dataclass
class _CoarseWork:
    """Bound admission while consuming ready generation/fitting jobs without FIFO waits."""
    sources: deque[_CoarseSource]
    normal: Vector
    deadline: float | None
    queue: NativeLayoutQueue | None
    full_context: int = -1
    pending: dict[int, _LayoutTask | _FitTask] = field(default_factory=dict)
    completed: int = 0
    next_job: int = 0
    finished_levels: set[int] = field(default_factory=set)
    # Speculative admission ramps up: a level usually ends at its first valid fit, and a
    # full window of 64 discarded three quarters of all coarse fits.
    window: int = 8
    masks: tuple[int, ...] = ()
    full_count: int = 0
    spacing_independent: bool = True
    exhausted_sources: list[_CoarseSource] = field(default_factory=list)

    def widen(self) -> None:
        """A consumed candidate produced nothing valid: admit twice as many next time."""
        capacity = 64 if self.queue is None else self.queue.capacity
        self.window = min(capacity, self.window*2)

    def admit(self) -> None:
        capacity = min(64 if self.queue is None else self.queue.capacity, self.window)
        while self.sources and len(self.pending) < capacity:
            check_deadline(self.deadline, 'admitting coarse candidates')
            active = max((source.spacing for source in chain(
                self.sources, (task.source for task in self.pending.values()))
                if source.spacing not in self.finished_levels), default=0)
            source = next((source for source in self.sources if source.spacing == active), None)
            if source is None:
                break  # Wait for the active level's pending fits before falling back.
            self.sources.remove(source)
            equivalent = next((old for old in self.exhausted_sources
                if not source.constructed and not old.constructed
                and old.selected == source.selected and not old.info.rank
                and (old.spacing == source.spacing or old.spacing_independent)
                and all(task.source is not old for task in self.pending.values())), None)
            if equivalent is not None:
                source.info.result = 'equivalent_failure'
                source.spacing_independent = equivalent.spacing_independent
                self.exhausted_sources.append(source)
                continue
            spec = next(source.specs, None)
            if spec is None:
                source.info.result = 'exhausted'
                self.exhausted_sources.append(source)
                continue
            self.sources.append(source)
            job = (self.next_job if self.queue is None else
                   self.queue.submit_layout(source.context, native_specs([spec])[0]))
            self.next_job += 1
            self.pending[job] = _LayoutTask(source, spec)

    def take(self) -> tuple[_CoarseSource, Patch | None, bool]:
        check_deadline(self.deadline, 'completing ready coarse candidates')
        if self.queue is not None:
            try:
                discarded, ready = self.queue.take_valid_batch()
            except ValueError as error:
                try:
                    task = self.pending.pop(failed_solve_job(error))
                except ValueError as unidentified:
                    raise native_solve_failure(unidentified, 'fitting coarse candidates') from error
                self.completed += 1
                if isinstance(task, _LayoutTask):
                    task.source.examined += 1
                    task.source.info.examined = task.source.examined
                return task.source, None, isinstance(task, _FitTask)
            last_discarded: _LayoutTask | _FitTask | None = None
            for job in discarded:
                last_discarded = self.pending.pop(job)
                self.completed += 1
                if last_discarded.source.spacing in self.finished_levels:
                    continue
                if isinstance(last_discarded, _LayoutTask):
                    last_discarded.source.examined += 1
                    last_discarded.source.info.examined = last_discarded.source.examined
                last_discarded.source.info.result = (
                    'fine_fit_failed' if isinstance(last_discarded,
                                                    _FitTask) else 'coarse_fit_failed')
            if ready is None:
                assert last_discarded is not None
                return last_discarded.source, None, isinstance(last_discarded, _FitTask)
            job, row = ready
            task = self.pending.pop(job)
            if task.source.spacing in self.finished_levels:
                return task.source, None, isinstance(task, _FitTask)
            count = task.patch.boundary if isinstance(task, _FitTask) else len(task.source.points)
            result = validate_owned(count, row, self.normal, self.deadline, self.masks)
        else:
            job = next(iter(self.pending))
            task = self.pending.pop(job)
            if task.source.spacing in self.finished_levels:
                return task.source, None, isinstance(task, _FitTask)
            if isinstance(task, _FitTask):
                result = fit(task.patch, self.normal, self.deadline)
            else:
                w, h, transitions, start = task.spec
                candidate = position_points(template(w, h, transitions),
                                            [Vector(p) for p in task.source.points], start)
                strips = coarse_grid.strip_counts(candidate.faces, task.source.selected,
                                                  self.full_count, self.deadline)
                if strips is not None:
                    parent, counts = strips
                    anchored = set(parent.values()) <= set(counts)
                    self.spacing_independent &= anchored
                    task.source.spacing_independent &= anchored
                result = None if strips is None else fit(candidate, self.normal, self.deadline)
        self.completed += 1
        if isinstance(task, _LayoutTask):
            task.source.examined += 1
            task.source.info.examined = task.source.examined
        return task.source, result, isinstance(task, _FitTask)

    def refine(self, source: _CoarseSource, fine: Patch) -> None:
        job = (self.next_job if self.queue is None else
               self.queue.submit_fit(self.full_context, fine.points, fine.faces))
        self.next_job += 1
        self.pending[job] = _FitTask(source, fine)


@contextmanager
def _coarse_work(sources: deque[_CoarseSource], boundary: tuple[Point, ...], normal: Vector,
                 deadline: float | None, masks: tuple[int, ...] = ()) -> Generator[_CoarseWork]:
    """Join workers on every exit, including partial context setup and acceptance failure."""
    engine = current_engine() if using_native() else None
    seconds = remaining_seconds(deadline)
    queue = (None if engine is None else
             engine.LayoutQueue(seconds, screen=True, validate_quads=True, masks=masks,
                                tolerance=MIRROR_DISTANCE))
    work = _CoarseWork(sources, normal, deadline, queue, masks=masks, full_count=len(boundary))
    try:
        if queue is not None:
            work.full_context = queue.add_context(list(boundary), tuple(normal))
            for source in sources:
                source.context = queue.add_context(source.points, tuple(normal))
        yield work
    finally:
        if queue is not None:
            queue.close()
            event('adaptive_work_queue', capacity=queue.capacity, workers=queue.workers_used,
                  generated=queue.generated, fitted=queue.fitted, completed=work.completed,
                  active_after_close=queue.active_jobs)


def coarse_specs(ring: list[Vector], deadline: float | None, *,
                 regular_only: bool = False) -> Iterator[LayoutSpec]:
    """One fixed candidate order; speed/deadline only affect how far execution reaches."""
    deferred: list[tuple[float, int, int, int, int]] = []
    initial: list[tuple[int, int, int, int]] = []
    for reduction in ((0,) if regular_only else (0,2)):
        # The former synthetic outside band gave every coarse rim vertex three edges.
        # Its outer coordinates and face geometry never contributed to partition rank.
        ordered = point_partitions(ring, [3]*len(ring), reduction, deadline)
        initial.extend((reduction, start, w, h) for _, start, w, h in ordered[:12])
        deferred.extend((score, reduction, start, w, h) for score, start, w, h in ordered[12:])
    # Resolve partition ordering before exposing the lazy transition stream.
    ordered_specs = initial+[(r, start, w, h) for _, r, start, w, h in sorted(deferred)]

    def generate() -> Iterator[LayoutSpec]:
        seen: set[tuple[int, ...]] = set()
        for reduction, start, width, height in ordered_specs:
            for transitions in (
                ((),) if regular_only else transition_variants(width, height, reduction)):
                if not transitions:
                    key = regular_key(width, height, start)
                    if key in seen:
                        continue
                    seen.add(key)
                yield width, height, transitions, start
    return generate()


def constructed_sources(boundary: tuple[Point, ...], spacing: int, masks: tuple[int, ...],
                        deadline: float | None) -> Iterator[tuple[tuple[int, ...], LayoutSpec]]:
    """A bounded alternative portfolio with template-specific integer rim spans."""
    count = len(boundary)
    if len(masks)>1:
        return
    maps = reflection_maps(Patch(count,boundary,(tuple(range(count)),)),masks,
                           MIRROR_DISTANCE,deadline)
    if maps is None:
        return
    fixed = [i for i,v in enumerate(maps[0]) if i==v] if maps else []
    if masks and len(fixed)!=2:
        return
    uniform = coarse_grid.anchors(count,spacing,0)
    coarse = len(uniform)
    ring = [Vector(boundary[i]) for i in uniform]
    seen: set[tuple[tuple[int, ...], LayoutSpec]] = set()
    seams = tuple(range(coarse//2)) if masks else (None,)
    for spec in islice(coarse_specs(ring,deadline),64):
        w,h,transitions,start = spec
        raw = position_points(template(w,h,transitions),ring,start)
        for seam in seams:
            check_deadline(deadline,'constructing coarse boundary samples')
            spans = coarse_grid.balanced_counts(raw.faces,coarse,count,seam,deadline)
            if spans is None:
                continue
            offset = 0 if seam is None else (fixed[0]-sum(spans[:seam]))%count
            position = offset
            starts: list[int] = []
            for span in spans:
                starts.append(position);position = (position+span)%count
            selected = tuple(starts)
            if (selected,spec) not in seen:
                seen.add((selected,spec))
                yield selected,spec
                if len(seen)==256:
                    return


def coarse_input(boundary_input: SearchInput, normal: Vector, deadline: float | None, *,
                 spacing: int, masks: tuple[int, ...],
                 project: Callable[[Patch], ProjectedCandidate] | None,
                 levels: tuple[int, ...] | None = None, collect_levels: bool = False,
                 on_result: Callable[[Candidate], None] | None = None, regular_only: bool = False,
                 spec_limit: int | None = None,
                 _context: NativeCoarseQueue | None = None,
                 _failed: set[CoarseKey] | None = None,
                 constructed: bool = False) -> Candidate | None:
    """Run every coarse level against one immutable boundary capture."""
    if spacing == 1:
        return None
    check_deadline(deadline, 'starting coarse candidate search')
    key: CoarseKey = (len(coarse_grid.anchors(boundary_input.count, spacing, 0)),
                     min(spacing, 4), spec_limit, regular_only)
    reuse = not constructed and _failed is not None and levels == (spacing,) and on_result is None
    if reuse and _failed is not None and key in _failed:
        event('adaptive_coarse_reused_failure', spacing=spacing, coarse=key[0])
        return None
    engine = current_engine() if using_native() else None
    independent = [False] if reuse else None
    if engine is not None:
        result = _native_coarse_input(boundary_input, normal, deadline, spacing=spacing, masks=masks,
                                    project=project, levels=levels, collect_levels=collect_levels,
                                    on_result=on_result, regular_only=regular_only,
                                    spec_limit=spec_limit, context=_context, independent=independent,
                                    constructed=constructed)
        if reuse and result is None and independent is not None and independent[0]:
            assert _failed is not None
            _failed.add(key)
        return result
    started = monotonic()
    boundary, outside = boundary_input.points, boundary_input.outside
    sources: deque[_CoarseSource] = deque()
    rows: list[_CoarseTrace] = []
    for level in (() if constructed else levels if levels is not None else (spacing,)):
        for phase in range(min(level, 4)):
            check_deadline(deadline, 'preparing coarse candidate sources')
            selected = coarse_grid.anchors(len(boundary), level, phase)
            info = _CoarseTrace(level, phase)
            rows.append(info)
            perimeter = Patch(len(selected), tuple(boundary[i] for i in selected),
                              (tuple(range(len(selected))),))
            if not invariant(perimeter, masks, MIRROR_DISTANCE, deadline):
                info.result = 'coarse_boundary_asymmetry'
                continue
            coarse = [Vector(boundary[i]) for i in selected]
            specs = coarse_specs(coarse, deadline, regular_only=regular_only)
            sources.append(_CoarseSource(level, selected, [boundary[i] for i in selected],
                                         specs if spec_limit is None else islice(specs, spec_limit),
                                         info))
    if constructed:
        for selected,spec in constructed_sources(boundary,spacing,masks,deadline):
            info = _CoarseTrace(spacing,len(rows));rows.append(info)
            sources.append(_CoarseSource(spacing,selected,[boundary[i] for i in selected],
                iter((spec,)),info,constructed=True))
    best: Candidate | None = None
    limited = False
    spacing_independent = False
    try:
        with _coarse_work(sources, boundary, normal, deadline, masks) as work:
            work.admit()
            while work.pending:
                source, option, refined = work.take()
                if source.spacing in work.finished_levels:
                    work.admit()
                    continue
                if option is None or not invariant(option, masks, MIRROR_DISTANCE, deadline):
                    source.info.result = 'fine_fit_failed' if refined else 'coarse_fit_failed'
                    work.widen()
                    work.admit()
                    continue
                fine: Patch | None = None
                if not refined:
                    fine = coarse_grid.expand(option, boundary, source.selected, source.spacing,
                                              deadline)
                    if fine is None:
                        source.info.result = 'incompatible_counts'
                        work.widen()
                        work.admit()
                        continue
                    if not invariant(fine, masks, MIRROR_DISTANCE, deadline):
                        source.info.result = 'expanded_symmetry'
                        work.widen()
                        work.admit()
                        continue
                    option = validate_trials(fine, (fine.points,), normal, deadline)
                if option is not None:
                    proposal = ProjectedCandidate(option) if project is None else project(option)
                    # An unprojected option is already validated and symmetric.
                    if proposal.valid and (proposal.validated or proposal.patch is option or (
                            invariant(proposal.patch, masks, MIRROR_DISTANCE, deadline)
                            and validate_trials(proposal.patch, (proposal.patch.points,), normal,
                                                deadline) is not None)):
                        flow, ratio, corners = guided_scores([proposal.patch], outside, deadline)[0]
                        candidate = Candidate(option, flow, 'coarse fill', ratio, corners=corners,
                                              missed=proposal.missed, coarseness=source.spacing,
                                              completion=proposal if project is not None else None)
                        if best is None or candidate.rank < best.rank:
                            best = candidate
                        source.info.result, source.info.rank = 'valid', candidate.rank
                        if on_result is not None:
                            on_result(candidate)
                        if not collect_levels:
                            break
                        work.finished_levels.add(source.spacing)
                        work.sources = deque(s for s in work.sources if s.spacing != source.spacing)
                        if not work.sources and all(
                                task.source.spacing in work.finished_levels
                                for task in work.pending.values()):
                            break
                        work.admit()
                        continue
                if fine is not None:
                    work.refine(source, fine)
                    source.info.result = 'fine_fit_queued'
                else:
                    source.info.result = 'fine_fit_failed'
                    work.widen()
                work.admit()
            spacing_independent = work.spacing_independent
    except (TimeoutError, CalculationLimit):
        limited = True
    if reuse and best is None and not limited and spacing_independent:
        assert _failed is not None
        _failed.add(key)
    serialized_rows: list[Json] = [row.payload() for row in rows]
    event('adaptive_coarse', spacing=spacing, coarse_seconds=monotonic()-started,
          fallback=best is None, limited=limited, rows=serialized_rows,
          rank=[] if best is None else list(best.rank))
    return None if best is None else replace(best, search_limited=limited)


def _evaluated_candidate(option: Patch | NativeExpansion, queue: NativeRanker | None, count: int,
                         masks: tuple[int,...], spacing: int, normal: Vector,
                         outside: Outside | None,
                         project: Callable[[Patch], ProjectedCandidate] | None,
                         deadline: float | None, *, label: str = 'coarse fill') -> Candidate | None:
    if not isinstance(option, Patch):
        if isinstance(project,RetainedProjection):
            projected = project.owned(option)
            if projected is None: return None
            mapped,missed = projected
            assert queue is not None
            metrics,shape = queue.rank(mapped)
            return Candidate((option,0,count), FlowScore(*metrics[:7],metrics[8]), label,
                             metrics[7], corners=Shape(*shape), missed=missed, coarseness=spacing,
                             native=option)
        owned_project = project.owned if isinstance(project, MappedProjection) else None
        if project is None or owned_project is not None:
            mapped = option if owned_project is None else owned_project(option)
            if mapped is None: return None
            assert queue is not None
            metrics, shape = queue.rank(mapped)
            return Candidate((option, 0, count), FlowScore(*metrics[:7], metrics[8]), label,
                             metrics[7], corners=Shape(*shape), coarseness=spacing, native=option)
        points, faces = option.geometry()
        option = Patch.from_geometry(count, points, faces)
    proposal = ProjectedCandidate(option) if project is None else project(option)
    if not proposal.valid or (not proposal.validated and proposal.patch is not option and (
            not invariant(proposal.patch, masks, MIRROR_DISTANCE, deadline)
            or validate_trials(proposal.patch, (proposal.patch.points,), normal,
                               deadline) is None)):
        return None
    assert outside is not None
    flow, ratio, corners = guided_scores([proposal.patch], outside, deadline)[0]
    return Candidate(option, flow, label, ratio, corners=corners, missed=proposal.missed,
                     coarseness=spacing, completion=proposal if project is not None else None)


def _native_coarse_input(
        boundary_input: SearchInput, normal: Vector, deadline: float | None, *, spacing: int,
        masks: tuple[int, ...], project: Callable[[Patch], ProjectedCandidate] | None,
        levels: tuple[int, ...] | None, collect_levels: bool,
        on_result: Callable[[Candidate], None] | None, regular_only: bool, spec_limit: int | None,
        context: NativeCoarseQueue | None = None,
        independent: list[bool] | None = None, constructed: bool = False) -> Candidate | None:
    engine = current_engine()
    assert engine is not None
    if (isinstance(boundary_input,adaptive_input.RetainedBoundary) and project is not None
            and not isinstance(project,RetainedProjection)
            and not (isinstance(project,MappedProjection) and project.owned is not None)):
        boundary_input = boundary_input.exported
    retained = (boundary_input.native if isinstance(boundary_input,adaptive_input.RetainedBoundary)
                else None)
    count = boundary_input.count
    outside = None if retained is not None else boundary_input.outside
    started = monotonic()
    queue: NativeCoarseQueue | None = None
    best: Candidate | None = None
    limited = False
    rows: list[Json] = []
    try:
        levels = () if constructed else levels if levels is not None else (spacing,)
        seconds = remaining_seconds(deadline)
        if context is not None:
            queue = context.for_levels(levels,seconds,regular_only,spec_limit)
        elif retained is not None:
            queue = retained.coarse_queue((normal.x,normal.y,normal.z),levels,masks,
                                          MIRROR_DISTANCE,seconds,regular_only,spec_limit)
        else:
            assert outside is not None
            queue = engine.CoarseQueue(boundary_input.points,tuple(normal),
                (dict(outside.points),outside.faces,[(p.vertex,p.neighbor) for p in outside.ports]),
                levels,masks,MIRROR_DISTANCE,seconds,regular_only,spec_limit)
        if constructed:
            base = queue
            queue = None
            try:
                queue = base.for_constructive(spacing,remaining_seconds(deadline))
            finally:
                base.close()
        scored = isinstance(project, MappedProjection) and project.chart is not None
        if scored:
            assert isinstance(project,MappedProjection) and project.chart is not None
            queue.set_mapping(project.chart,project.strength)
        goal = project.native if isinstance(project,RetainedProjection) else None
        while True:
            if goal is not None:
                goal_completed = queue.take_goal_scored(goal)
                if goal_completed is None: break
                source,level,option,(metrics,corners),missed = goal_completed
                candidate = Candidate((option,0,count),FlowScore(*metrics[:7],metrics[8]),
                    'coarse fill',metrics[7],corners=Shape(*corners),coarseness=level,
                    native=option,missed=missed)
            elif scored:
                completed = queue.take_scored()
                if completed is None: break
                source,level,option,(metrics,corners) = completed
                candidate = Candidate((option,0,count), FlowScore(*metrics[:7],metrics[8]),
                                      'coarse fill', metrics[7], corners=Shape(*corners),
                                      coarseness=level, native=option)
            else:
                ready = queue.take_ready()
                if ready is None: break
                source,level,option,_refined = ready
                candidate = _evaluated_candidate(option, queue, count, masks, level,
                                                 normal, outside, project, deadline)
                if candidate is None:
                    queue.reject(option)
                    continue
            queue.accept(source, candidate.rank, collect_levels)
            if best is None or candidate.rank < best.rank:
                best = candidate
            if on_result is not None:
                on_result(candidate)
            if not collect_levels:
                break
    except (TimeoutError, CalculationLimit):
        limited = True
    except ValueError as error:
        raise native_solve_failure(error, 'fitting coarse candidates') from error
    finally:
        if queue is not None:
            queue.close()
            if independent is not None:
                independent[0] = not limited and queue.spacing_independent
            if development.active():
                for level,phase,result,examined,rank in queue.summary():
                    row: dict[str, Json] = dict(spacing=level, phase=phase, result=result,
                                                examined=examined, rank=list(rank))
                    rows.append(row)
                event('adaptive_work_queue', capacity=queue.capacity, workers=queue.workers_used,
                      generated=queue.generated, fitted=queue.fitted, completed=queue.completed,
                      active_after_close=queue.active_jobs)
    if development.active():
        event('adaptive_coarse', spacing=spacing, coarse_seconds=monotonic()-started,
              fallback=best is None, limited=limited, rows=rows,
              rank=[] if best is None else list(best.rank))
    return None if best is None else replace(best, search_limited=limited)


@contextmanager
def coarse_context(source: SearchInput, normal: Vector, deadline: float | None,
                   masks: tuple[int, ...]) -> Generator[NativeCoarseQueue | None]:
    engine = current_engine() if using_native() else None
    context: NativeCoarseQueue | None = None
    try:
        with native_call('preparing coarse search'):
            if engine is not None and isinstance(source,adaptive_input.RetainedBoundary):
                context = source.native.coarse_queue((normal.x,normal.y,normal.z),(),masks,
                    MIRROR_DISTANCE,
                    remaining_seconds(deadline),False,None)
            elif engine is not None:
                outside = source.outside
                context = engine.CoarseQueue(source.points,tuple(normal),
                    (dict(outside.points),outside.faces,[(p.vertex,p.neighbor) for p in outside.ports]),
                    (),masks,MIRROR_DISTANCE,remaining_seconds(deadline))
        yield context
    finally:
        if context is not None: context.close()


def automatic_input(source: SearchInput, normal: Vector, deadline: float | None, *,
                    masks: tuple[int, ...], project: Callable[[Patch], ProjectedCandidate] | None,
                    start: int) -> Candidate | None:
    with coarse_context(source,normal,deadline,masks) as context:
        return _automatic_levels(source,normal,deadline,masks=masks,project=project,
                                 start=start,context=context)


def manual_input(source: SearchInput, normal: Vector, deadline: float | None, *,
                 masks: tuple[int, ...], project: Callable[[Patch], ProjectedCandidate] | None,
                 start: int) -> Candidate | None:
    """Preserve the ordinary requested level before trying a bounded extra portfolio."""
    with coarse_context(source,normal,deadline,masks) as context:
        for level in range(start, 1, -1):
            result = coarse_input(source,normal,deadline,spacing=level,levels=(level,),
                                  masks=masks,project=project,_context=context)
            if result is not None:
                return result
            check_deadline(deadline,'searching manual coarseness')
            stop = None if deadline is None else monotonic()+min(.5,max(0.,deadline-monotonic())*.1)
            try:
                result = coarse_input(source,normal,stop,spacing=level,levels=(level,),
                    masks=masks,project=project,_context=context,constructed=True)
            except CalculationLimit:
                continue
            if result is not None:
                return result
    return None


def _automatic_levels(source: SearchInput, normal: Vector, deadline: float | None, *,
                      masks: tuple[int, ...],
                      project: Callable[[Patch], ProjectedCandidate] | None, start: int,
                      context: NativeCoarseQueue | None) -> Candidate | None:
    best: Candidate | None = None
    failed: set[CoarseKey] = set()
    for level in range(start, 1, -1):
        try:
            if best is not None:
                deadline = fill_refinement.deadline(deadline, best.corners.worst if best.corners else 1.)
            candidate = coarse_input(
                source, normal, deadline, spacing=level, levels=(level,), masks=masks,
                project=project,
                spec_limit=(4 if level == 2 else 1024) if best is not None else None,
                _context=context, _failed=failed)
        except CalculationLimit:
            if best is None:
                raise
            return replace(best, search_limited=True)
        if candidate is not None and best is None and deadline is not None:
            # The optional comparisons share a deadline that leaves time for
            # the caller to finish and validate the selected layout.
            now = monotonic()
            deadline = now + max(0., deadline-now)*.5
        if candidate is not None and (best is None or candidate.rank < best.rank):
            best = candidate
        if candidate is not None and candidate.search_limited:
            assert best is not None
            return replace(best, search_limited=True)
    if best is not None:
        try:
            candidate = search_input(source, normal, deadline, invariant_masks=masks,
                                     project=project, initial_only=True, corner_family=True)
            # A probe cut short keeps the incumbent but still reports available search.
            best = (candidate if candidate.rank < best.rank else
                    replace(best, search_limited=best.search_limited or candidate.search_limited))
        except CalculationLimit:
            return replace(best, search_limited=True)
        except CircleRetry:
            pass
    return best


def three_sided_input(source: SearchInput, normal: Vector, deadline: float | None, *,
                      masks: tuple[int,...], project: Callable[[Patch],ProjectedCandidate] | None
                      ) -> Candidate | None:
    """Fit a bounded extra family without exporting retained candidates for native mapping."""
    engine = current_engine() if using_native() else None
    mapping = project if isinstance(project,MappedProjection) else None
    if (engine is not None and isinstance(source,adaptive_input.RetainedBoundary)
            and (project is None or isinstance(project,RetainedProjection) and project.native is not None
                 or mapping is not None and mapping.chart is not None and mapping.owned is not None)):
        with native_call('fitting retained three-sided layouts',failure=True):
            selected = source.native.three_sided((normal.x,normal.y,normal.z),masks,
                MIRROR_DISTANCE,remaining_seconds(deadline),
                None if mapping is None else mapping.chart,
                1. if mapping is None else mapping.strength,
                project.native if isinstance(project,RetainedProjection) else None)
        if selected is None:
            return None
        raw,(metrics,corners),label,limited,missed = selected
        return Candidate((raw,0,source.count),FlowScore(*metrics[:7],metrics[8]),label,metrics[7],
            search_limited=limited,corners=Shape(*corners),native=raw,missed=missed)
    best: Candidate | None = None
    try:
        for raw in three_sided.candidates(source.points,(normal.x,normal.y,normal.z),deadline):
            fitted = fit(raw,normal,deadline)
            if fitted is None or not invariant(fitted,masks,MIRROR_DISTANCE,deadline):
                continue
            candidate = _evaluated_candidate(fitted,None,source.count,masks,1,normal,
                source.outside,project,deadline,label='three-sided fill')
            if candidate is not None and (best is None or candidate.rank<best.rank):
                best = candidate
    except CalculationLimit:
        return None if best is None else replace(best,search_limited=True)
    return best


def choose(graph: adaptive_input.Graph, count: int, normal: Vector, deadline: float | None, *,
           invariant_masks: tuple[int, ...] = (), allow_tris: bool = False,
           status: ProjectionStatus) -> Candidate:
    """Complete adaptive selection and polishing without accessing the acquired mesh."""
    source = graph.retained_boundary(tuple(range(count)), deadline)
    # Reserve a small part of this same budget; optional polishing cannot extend it.
    operation_deadline = deadline
    spacing_seconds = 0.
    if status.surface_spacing and status.candidate_projection is not None:
        spacing_seconds = .1 if deadline is None else min(.1, max(0., deadline-monotonic())*.05)
        if deadline is not None:
            deadline -= spacing_seconds
    coarse: Candidate | None = None
    if status.coarse_spacing > 1:
        # Four coarse sides are the smallest useful boundary. Bound interior strip
        # expansion too; an arbitrary RNA integer must not allocate billions of cells.
        start = min(status.coarse_spacing, max(2, (count+3)//4))
        if status.coarse_auto and status.coarse_start is None:
            status.coarse_start = start  # The first region's level is the editable start.
        if count % 2 == 0 and status.coarse_auto:
            coarse = automatic_input(source, normal, deadline, start=start, masks=invariant_masks,
                                     project=status.candidate_projection)
        elif count % 2 == 0:
            coarse = manual_input(source,normal,deadline,start=start,masks=invariant_masks,
                                  project=status.candidate_projection)
        if coarse is None:
            check_deadline(deadline, 'searching coarse adaptive candidates')
    result = coarse if coarse is not None else (
        search_mixed_input(graph, tuple(range(count)), normal, deadline,
                           invariant_masks=invariant_masks,
                           project=status.candidate_projection)
        if allow_tris and count % 2 != 0 else
        search_input(source, normal, deadline, invariant_masks=invariant_masks,
                     project=status.candidate_projection,
                     corner_family=True))
    if ((coarse is None or coarse.coarseness == 1) and status.guided_search
            and result.all_quads):
        result = guided_improve_input(result, source.native if isinstance(source,adaptive_input.RetainedBoundary)
                                      else source.outside, normal, deadline, invariant_masks,
                                      status.candidate_projection)
    # Its guided ranking is quad-only; an Allow Tris result keeps its fitted spacing.
    if (spacing_seconds > 0 and status.candidate_projection is not None
            and result.all_quads):
        result = surface_spacing_input(result,
                                       source.native if isinstance(
                                           source,adaptive_input.RetainedBoundary)
                                       else source.outside,normal,operation_deadline,
                                       invariant_masks, status.candidate_projection,
                                       spacing_seconds)
    used = result.coarseness
    status.coarse_fallback |= used != status.coarse_spacing
    status.coarse_used.append(used)
    status.search_limited |= result.search_limited
    event('adaptive_chosen', search_limited=result.search_limited, rank=list(result.rank))
    return result


def install_geometry(bm: BMesh, ring: list[BMVert],
                     patch: Patch) -> tuple[list[BMVert], list[BMFace]]:
    """Bind layout rows during application, including subsequent owned coordinate phases."""
    vertices = list(ring)
    vertices.extend(bm.verts.new(co) for co in patch.points[len(ring):])
    return vertices, [bm.faces.new([vertices[i] for i in face]) for face in patch.faces]
