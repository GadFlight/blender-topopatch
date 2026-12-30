# SPDX-License-Identifier: CC0-1.0
"""Atomic local retopology of multiple source patches with fixed arbitrary boundaries."""
from collections.abc import Callable
from contextlib import ExitStack
from dataclasses import dataclass, replace
from math import floor
from bmesh.types import BMesh
from .analysis_engine import using_native
from .batch_arrays import integer_list
from .batch_face_checks import FOLDED_FILL
from .fill_measures import total_counts, DensityReference
from .fill_settings import Direction, Scan
from .geometry import CalculationLimit, CircleRetry, Reason
from .symmetry import SourceSymmetryError
from .interiors import Replacement
from .mesh_utils import CandidateRefusal, RefusedInput
from . import candidate_audit, crossings, recovery_mesh
from .publication import evidence_parents
from .batch_rebuild import relax_base as relax_base
from . import batch_rebuild, density_policy, fill_refinement, fill_score, material_plan, result_quality
from .batch_constraints import Constraints
from .batch_regions import Selection
from . import batch_data
from .surface import GoalShape, NoFit, ProjectionStatus, projection_scope, surface_tolerance
from .patch_result import BasePatch
from .batch_region_plan import PatchInterior as PatchInterior, Request

UNCONFIRMED = 'The trial could not confirm the Surface Fit Target.'


@dataclass(frozen=True, slots=True)
class _DensityOffer:
    """One target's planned replacement, its face count and status, the bases it captured,
    and the stack that frees them."""
    plan: Replacement
    count: int
    trial: ProjectionStatus
    bases: list[BasePatch]
    owner: ExitStack


@dataclass(frozen=True, slots=True)
class _Reserved:
    """The nearest directional fill outside its interval, kept until the search ends."""
    scored: density_policy.Offer
    offer: _DensityOffer


@dataclass(frozen=True, slots=True)
class _Doubted:
    """The nearest stop that folds, went unmeasured or misses the Surface Fit Target, kept as a
    last resort, and its target."""
    target: float
    offer: _DensityOffer


@dataclass(frozen=True,order=True,slots=True)
class _DoubtOrder:
    """How doubtful stops rank among themselves, compared in field order."""
    folded: bool
    distance: float


@dataclass(slots=True)
class _Kept:
    """The fills a density walk keeps outside its offers until the search ends."""
    reserve: _Reserved | None = None
    doubted: _Doubted | None = None


def refuse_shape_keys(bm: BMesh) -> None:
    """Replacement would orphan shape keys; operators check before any donor capture."""
    if len(bm.verts.layers.shape.values()) > 0:
        raise CircleRetry('This mesh has shape keys, which store alternate positions for its '
                          + 'existing vertices. Replacing those vertices would lose that '
                          + 'correspondence. Relax Patch keeps the vertices; remove the shape '
                          + 'keys only if you no longer need them.')


def rebuild(bm: BMesh, mode: PatchInterior,
            deadline: float | None = None, *, status: ProjectionStatus,
            goal_shape: GoalShape = 'ORIGINAL',
            allow_tris: bool = False,
            allow_boundary_adaptation: bool = False, surrounding_layers: int = 0,
            relax_boundary: bool = False,
            tangent_surroundings: bool | None = None,
            capture_base: Callable[[BasePatch], None] | None = None,
            selection: Selection | None = None,
            donor_source: recovery_mesh.MeshState | None = None,
            preparation: batch_data.Preparation | None = None,
            constraints: Constraints | None = None,
            cleanse_border: bool = False, preserve_materials: bool = False,
            material_slot_count: int | None = None, allow_material_changes: bool = False,
            allow_hidden_border: bool = False,
            density_source: Selection | None = None) -> batch_rebuild.Planned:
    """Plan every component before publication; each donor contains only its original patch.

    Python Code Only measures a Density request on `density_source`, the input before any repair
    or reshaping. The Rust helper measures it in the request's call (`region_fill.rs`)."""
    if mode != 'RELAX':
        refuse_shape_keys(bm)
    bm.verts.index_update()
    request = Request(
        mode, goal_shape,
        allow_tris=allow_tris,
        surrounding_layers=surrounding_layers, relax_boundary=relax_boundary,
        tangent_surroundings=tangent_surroundings,
        allow_boundary_adaptation=allow_boundary_adaptation, cleanse_border=cleanse_border,
        allow_hidden_border=allow_hidden_border)
    if preserve_materials and mode!='RELAX':
        request = batch_rebuild.with_materials(request,bm,donor_source,material_slot_count)
    if density_source is not None and not using_native() and status.density_factor is not None:
        measured = measure_density(bm,request,status,density_source,preparation,constraints,deadline)
        if measured is not None:
            scale,area,station = measured.scale,measured.area,status.density_factor
            known = density_policy.known_station.get()
            token = density_policy.known_station.set(None if known is None else
                density_policy.count_target(known,scale,measured.count))
            status.density_factor = density_policy.count_target(station,scale,measured.count,
                                                                numeric=status.scan is Scan.EXACT)
            status.density_unit_area,status.density_scale = area/scale,scale
            bases: list[BasePatch] = []
            def keep(base: BasePatch) -> None:
                bases.append(base)
                if capture_base is not None:
                    capture_base(base)
            try:
                planned = rebuild_request(bm,request,deadline,status,keep,selection,donor_source,preparation,
                                          constraints,preserve_materials,allow_material_changes)
            finally:
                density_policy.known_station.reset(token)
            fitted = status.fitted_density()
            target = fitted*scale if fitted is not None and status.scan is not Scan.EXACT else station
            for state in (status,*(base.status for base in bases)):
                state.density_reference = DensityReference(scale,target,area)
            return planned
    return rebuild_request(bm,request,deadline,status,capture_base,selection,donor_source,preparation,
                           constraints,preserve_materials,allow_material_changes)


@dataclass(frozen=True,slots=True)
class MeasuredDensity:
    """How a Density request converts to a count: `scale` turns a ratio of the `count` faces
    replaced into Density, and `area` is the face area at Density 1."""
    scale: float
    area: float
    count: int


def measure_density(bm: BMesh, request: Request, status: ProjectionStatus, source: Selection,
                    preparation: batch_data.Preparation | None, constraints: Constraints | None,
                    deadline: float | None) -> MeasuredDensity | None:
    """Measure the faces around the borders the fill will use (Python Code Only)."""
    prepared = batch_rebuild.prepared_selection(bm,source,preparation,constraints,deadline)
    source = prepared.selected
    try:
        route = batch_rebuild.python_route(bm,source,request,prepared.constraints,preparation,status.snapshot(),deadline)
    except CalculationLimit:
        raise
    except RefusedInput:
        return None  # Let the planner diagnose the input.
    band = route.kind=='BAND'
    faces = {f for part in (route.bands if band else route.images) for f in part.faces}
    rims = ([rim for band in route.bands for rim in band.rims] if band else
            [image.ring for image in route.images])
    if not faces:
        return None
    found = density_policy.reference(source.data,faces,deadline,rims=rims,
                                     flat=request.goal=='FLAT' and not band)
    return (None if found is None else
            MeasuredDensity(found.face_area*len(faces)/found.source_area,found.face_area,len(faces)))


def rebuild_request(bm: BMesh, request: Request, deadline: float | None, status: ProjectionStatus,
                    capture_base: Callable[[BasePatch], None] | None, selection: Selection | None,
                    donor_source: recovery_mesh.MeshState | None,
                    preparation: batch_data.Preparation | None, constraints: Constraints | None,
                    preserve_materials: bool, allow_material_changes: bool) -> batch_rebuild.Planned:
    """Plan `request`, again without its material borders where those may change."""
    def plan(trial: Request) -> batch_rebuild.Planned:
        if not status.inset_density or status.scan is Scan.EXACT or status.density_factor is None:
            return batch_rebuild.rebuild(bm,trial,deadline,status,capture_base,selection,
                                         donor_source,preparation,constraints)
        with batch_rebuild.density_inputs(bm,donor_source):
            return browse(bm,trial,status.scan,deadline,status,capture_base,selection,donor_source,
                          preparation,constraints)

    if not allow_material_changes or request.material_slots is None:
        try:
            return plan(request)
        except CircleRetry as error:
            if preserve_materials and Reason.MATERIAL_DOMAIN in error.reasons:
                error.args = (f'{error} Enable Allow Material Boundary Changes if the fill may alter those boundaries.',)
            raise
    # With the Rust helper, the request's one call decides whether to plan it again without
    # material borders and makes that plan; the second planning below only publishes it.
    saved = status.snapshot()
    changes = batch_rebuild.MaterialChanges()
    changes_token = batch_rebuild.material_changes.set(changes)
    try:
        return plan(request)
    except CircleRetry as strict:
        if using_native() and changes.unconstrained is None:
            raise
        status.restore(saved)
        changes.replay = using_native()
        unconstrained = replace(request,material_slots=None)
        token = density_policy.visited_intervals.set(None)
        try:
            result = plan(unconstrained)
        except CalculationLimit as limited:
            limited.diagnostic = '\n'.join(filter(None,(str(strict),strict.diagnostic,
                                                         limited.diagnostic)))
            limited.candidates = strict.candidates+limited.candidates
            limited.vertices = tuple(sorted(set(strict.vertices)|set(limited.vertices)))
            raise
        except CircleRetry as refused:
            if (str(strict)==str(refused) and strict.diagnostic==refused.diagnostic
                    and strict.candidates==refused.candidates):
                detail = 'Allowing material changes produced the same refusal.'
            else:
                detail = '\n'.join(filter(None,(f'With material changes allowed, {refused}',refused.diagnostic)))
                strict.candidates += refused.candidates
            strict.diagnostic = '\n'.join(filter(None,(strict.diagnostic,detail)))
            strict.reasons |= refused.reasons
            raise strict from refused
        finally:
            density_policy.visited_intervals.reset(token)
        status.material_changes_used = True
        return result
    finally:
        batch_rebuild.material_changes.reset(changes_token)


def refusal_summary(refusals: list[CircleRetry]) -> str:
    # One refusal can already list several layouts' reasons.
    reasons: dict[str,None] = {}
    for error in refusals:
        text = batch_rebuild.refused_layouts(error)
        reasons.update((sentence.strip().rstrip('.')+'.',None)
                       for sentence in text.split('. ') if sentence.strip())
    return 'The rejected layouts reported the following. '+' '.join(reasons) if reasons else ''


def refusal_details(refusals: list[CircleRetry]) -> str:
    reports = dict.fromkeys(error.diagnostic for error in refusals if error.diagnostic)
    return '\n'.join(filter(None,(refusal_summary(refusals),*reports)))


def density_refusals(refusals: list[CircleRetry]) -> tuple[CandidateRefusal,...]:
    return tuple(row for error in refusals for row in (
        error.candidates or (CandidateRefusal('selected','fitting a density target',
            str(error),error.reasons.value,error.vertices,None,error.diagnostic),)))


def exhausted(station: float, direction: Direction, tried: list[float], refusals: list[CircleRetry],
              limited: bool, minimum: float) -> CircleRetry:
    """Report what a finished density walk established.

    The quad-count bound is a proof for a fixed border. Refused targets show only that the
    implemented layouts failed their checks there, and a time-limited trial shows less
    still, so each is stated separately.
    """
    looser = direction is Scan.LOOSER
    if looser and minimum>0 and station<=minimum*(1+1e-6):
        return CircleRetry(f'This fill already has the fewest quads its fixed border allows ({station:.3g}x).')
    parts = [f'The search found no fill with a {'lower' if looser else 'higher'} measured density than the current fill.']
    if tried:
        parts.append(f'Tried {len(tried)} ' + ('target' if len(tried)==1 else 'targets')
                     + f' from {max(tried) if looser else min(tried):.3g}x to '
                     + f'{min(tried) if looser else max(tried):.3g}x.')
    if looser and minimum>0:
        parts.append(f'The fixed border cannot go below {minimum:.3g}x.')
    if limited:
        parts.append('Some trials reached the time limit. Search Longer lets them continue.')
    return CircleRetry(' '.join(parts),refusal_details(refusals))


def browse(bm: BMesh, request: Request, direction: Direction, deadline: float | None,
           status: ProjectionStatus,
           capture_base: Callable[[BasePatch],None] | None, selection: Selection | None,
           donor_source: recovery_mesh.MeshState | None, preparation: batch_data.Preparation | None,
           constraints: Constraints | None) -> batch_rebuild.Planned:
    assert status.density_factor is not None
    station = status.density_factor
    refusals: list[CircleRetry] = []
    engine_candidates: tuple[CandidateRefusal,...] = ()
    tried: list[float] = []
    limited = False
    minimum_density = 0.
    def no_stop() -> CircleRetry:
        # Both walks report trials and the fixed-border bound as face-count ratios.
        # The Rust helper converts the starting station inside the planning call.
        assert status.density_factor is not None
        scale = status.density_scale
        displayed = status.density_factor*scale
        history = density_policy.visited_intervals.get()
        origin = density_policy.WalkOrigin(displayed,direction)
        report = None if history is None or tried else history.reports.get(origin)
        if report is None:
            exhausted_search = exhausted(displayed,direction,[t*scale for t in tried],refusals,
                                         limited,minimum_density*scale)
            report = density_policy.WalkReport(str(exhausted_search),exhausted_search.diagnostic,
                                               search_candidates())
            if history is not None:
                history.reports[origin] = report
        reasons = Reason(0)
        for row in report.candidates:
            reasons |= Reason(row.reasons)
        error = CircleRetry(report.message, report.diagnostic, reasons=reasons)
        error.candidates = report.candidates
        error.vertices = tuple(sorted({vertex for row in report.candidates for vertex in row.vertices}))
        return error

    def search_candidates() -> tuple[CandidateRefusal,...]:
        recorded = {(row.message,row.reasons,row.diagnostic) for row in engine_candidates}
        return engine_candidates+tuple(row for row in density_refusals(refusals)
                                        if (row.message,row.reasons,row.diagnostic) not in recorded)
    # The Rust helper runs the whole step; Python Code Only plans each target below.
    if using_native():
        try:
            return batch_rebuild.rebuild(bm,request,deadline,status,capture_base,selection,donor_source,
                                         preparation,constraints,walk=density_policy.WalkOrigin(station,direction))
        except batch_rebuild.NoStop as walked:
            tried,limited,minimum_density = walked.tried,walked.limited,walked.minimum
            engine_candidates = walked.candidates
            refusals = [CircleRetry(row.message,row.diagnostic or '',reasons=Reason(row.reasons))
                        for row in walked.refusals]
            if walked.expired:
                error = CalculationLimit('searching for another usable density')
                error.diagnostic = refusal_details(refusals)
                error.candidates = search_candidates()
                raise error from None
            raise no_stop() from None
    # The quad bound holds only while every trial keeps the selected border.
    fixed_border = request.fixed_border()
    known = density_policy.known_station.get()
    # A disk step's own counts come from the disk its targets plan (`region_disk.rs` `step`).
    stepped = batch_rebuild.python_step_disk(bm,request,deadline,status,selection,preparation,constraints)
    faces: list[int] = []
    least = status.density_floor
    movable_interfaces,even_ring = False,False
    adjacent: float | None = None
    if stepped is not None:
        route,data = stepped.route,stepped.data
        fixed_border = route.request.fixed_border()
        faces = sorted(route.images[0].faces)
        groups = {image.faces for image in route.images}
        if faces:
            least = max(0,len(route.images[0].ring)//2-1)*len(groups)/sum(map(len,groups))
        even_ring = bool(route.regions) and len(route.regions[0].ring)%2==0
        slots = route.request.material_slots
        movable_interfaces = slots is not None and any(slots.item(f)!=slots.item(faces[0]) for f in faces)
        if slots is not None and movable_interfaces:
            loops = material_plan.domain_loops([integer_list(data.corners(f)) for f in faces],
                                                  [int(slots.item(f)) for f in faces],deadline)
            # Rust rounds half away from zero; the count is never negative.
            following = (floor(station*len(faces)+.5)+(1 if direction is Scan.DENSER else -1))/len(faces)
            if (any(sum(map(len,domain.loops))%2 for domain in loops) and following>least
                    and (known is None or density_policy.distance(known,following,direction) is not None)):
                adjacent = following
    with ExitStack() as pending, ExitStack() as retained, ExitStack() as kept_doubt:
        offers: dict[float,_DensityOffer] = {}
        kept = _Kept()
        def carried() -> density_policy.Offer | None:
            return None if kept.reserve is None else kept.reserve.scored
        closest = float('inf')
        doubted_closest = _DoubtOrder(True,float('inf'))
        scores: dict[float,density_policy.Stop] = {}
        interval: density_policy.DensityBounds | None = None
        def run(target: float, stop: float | None, bounds: density_policy.DensityBounds,
                owned: ExitStack) -> _DensityOffer:
            trial = status.snapshot()
            trial.density_factor,trial.scan = target,Scan.EXACT
            bases: list[BasePatch] = []
            def keep_base(base: BasePatch) -> None:
                bases.append(base)
                _ = owned.callback(base.free)
            # Give the next all-quad count a direct trial. The other targets still offer
            # triangles when the request permits them.
            planned = replace(request,density_walk=density_policy.WalkInterval(
                                  density_policy.WalkOrigin(station,direction),bounds),
                              allow_tris=request.allow_tris and not (target==adjacent and even_ring))
            # The ordinary refinement clock starts at operator entry. Sharing
            # it here made a target's result depend on which target ran first.
            # Each target gets the whole remaining deadline, as in Rust.
            with (fill_refinement.scope(False,first_valid=fill_refinement.first_only.get()),
                  projection_scope(True)):
                made = batch_rebuild.rebuild(bm,planned,stop,trial,
                    keep_base if capture_base is not None else None,selection,donor_source,
                    preparation,constraints)
            _ = owned.callback(made.plan.free)
            return _DensityOffer(made.plan,made.count,trial,bases,owned)

        def doubtful(trial: ProjectionStatus) -> CircleRetry | None:
            """Why a stop that publication may still accept ranks after every other. Accept
            First Found takes a miss like any other stop (`region_recovery.rs` `doubtful`)."""
            if trial.surface_fit is NoFit.UNMEASURED:
                return CircleRetry(UNCONFIRMED)
            if not trial.known_unfolded:
                return CircleRetry(FOLDED_FILL)
            if not fill_refinement.first_only.get() and (excess:=trial.surface_miss) is not None:
                return CircleRetry('A trial exceeded the Surface Fit Target.',
                    f'Surface gap {excess.gap:.4g}, target {excess.target:.4g} mesh units.')
            return None

        def concentrated(trial: ProjectionStatus, data: batch_data.MeshData, created: set[int]) -> bool:
            # Publication refuses such a stop, so the walk passes it by (`region_finish::concentrates`).
            counts = total_counts(trial.density_counts)
            if trial.density_unit_area is None or not counts.original or not counts.made:
                return False
            match = density_policy.physical_fit(data,created,
                                                trial.density_unit_area*counts.original/counts.made)
            return density_policy.concentrated_refinement(match,trial.density_counts,trial.density_sizes)

        def publish(offer: _DensityOffer, cut: bool) -> batch_rebuild.Planned:
            trial = offer.trial
            trial.density_factor,trial.scan = station,direction
            trial.search_limited |= cut
            status.restore(trial)
            if capture_base is not None and offer.bases:
                base = offer.bases[-1]
                base.status.density_factor,base.status.scan = station,direction
                capture_base(base)
                for prior in offer.bases[:-1]:
                    prior.free()
            _ = offer.owner.pop_all()
            return batch_rebuild.Planned(offer.plan,offer.count)

        def assess(target: float,lo: float,hi: float) -> density_policy.Probe:
            nonlocal limited,minimum_density,interval,closest,doubted_closest
            tried.append(target)
            bounds = density_policy.DensityBounds(lo,hi)
            if interval!=bounds:
                pending.close()
                offers.clear()
                scores.clear()
                interval = bounds
            owned = pending.enter_context(ExitStack())
            try:
                offer = run(target,deadline,bounds,owned)
            except SourceSymmetryError:
                raise
            except CalculationLimit:
                limited = True
                raise
            except CircleRetry as error:
                # A refusal is a finished answer for this target.
                refusals.append(error)
                if fixed_border:
                    minimum_density = max(minimum_density,least)
                return density_policy.Probe(None,True,minimum_density)
            plan,trial = offer.plan,offer.trial
            fitted = trial.fitted_density()
            original = sum(counts.original for counts in trial.density_counts)
            if original and fixed_border:
                minimum_density = max(trial.density_minimum/original,least)
            limited |= trial.search_limited
            publication = plan.publication
            if fitted is None or publication is None:
                return density_policy.Probe(None,not trial.search_limited,minimum_density)
            if concentrated(trial,publication.phase.data,
                            {f for rows in publication.phase.created_faces for f in rows}):
                refusals.append(CircleRetry(density_policy.CONCENTRATED_REFINEMENT))
                return density_policy.Probe(None,not trial.search_limited,minimum_density)
            if (doubt:=doubtful(trial)) is not None:
                # Finishing repairs a fold or refuses it, and publishes a miss, so the walk
                # passes these stops by and keeps the nearest as a last resort, preferring
                # one that only misses (`region_recovery.rs` `Doubted`).
                refusals.append(doubt)
                distance = density_policy.distance(fitted,station,direction)
                order = _DoubtOrder(not trial.known_unfolded,float('inf') if distance is None else distance)
                if (distance is not None and order<doubted_closest and
                        (known is None or density_policy.distance(known,fitted,direction) is not None)):
                    kept_doubt.close()
                    owner = kept_doubt.enter_context(owned.pop_all())
                    kept.doubted = _Doubted(target,replace(offer,owner=owner))
                    doubted_closest = order
                return density_policy.Probe(None,not trial.search_limited,minimum_density)
            rows = tuple(f for group,chosen in zip(publication.phase.created_faces,
                         publication.selected,strict=True) if chosen for f in group)
            q = result_quality.measure_plan(publication.phase.data,publication.snapshot.positions,rows)
            rank=fill_score.Rank.measured(fill_score.Request(),q.measures(fill_score.Fit(),trial.source_gap),surface_tolerance.get())
            score = density_policy.Stop(fitted,rank.cost,q.exits,q.considered,q.poles)
            data=publication.phase.data
            placed=crossings.layout(publication.snapshot.positions,
                [tuple(integer_list(data.corners(f))) for f in rows])
            evidence=rank.score()
            publication.evidence=candidate_audit.assess('density stop',0,placed.points,placed.faces,
                evidence.parameters,evidence.terms+candidate_audit.terms(exits=q.exits,considered=q.considered,
                helical=q.helical,poles=q.poles,path=q.path_cost,cells=q.shape_cost),evidence.key,
                evidence_parents(publication.evidence,publication.records))
            if not lo<=fitted<hi:
                refusals.append(CircleRetry('A trial fitted outside the density range being searched.',
                    f'A {target:.4g}× target produced {fitted:.4g}×. The preferred interval was {lo:.4g}× to {hi:.4g}×.'))
                # Keep the nearest completed directional fill until the ordinary search ends.
                distance = density_policy.distance(fitted,station,direction)
                if (distance is not None and distance<closest and
                        (known is None or density_policy.distance(known,fitted,direction) is not None)):
                    retained.close()
                    owner = retained.enter_context(owned.pop_all())
                    kept.reserve = _Reserved(density_policy.Offer(score,target),replace(offer,owner=owner))
                    closest = distance
                return density_policy.Probe(None,False,minimum_density)
            offers[target] = offer
            scores[target] = score
            return density_policy.Probe(score,not trial.search_limited,minimum_density)
        try:
            ended = density_policy.walk(station,direction,known,movable_interfaces,adjacent,
                                        density_policy.sequential(assess),carried)
        except CalculationLimit:
            # At the deadline, the best completed directional offer, else the nearest
            # directional miss (`region_recovery.rs` `deadline_stop`).
            eligible = [density_policy.Offer(score,target) for target,score in scores.items()
                        if density_policy.distance(score.density,station,direction) is not None
                        and (known is None or density_policy.distance(known,score.density,direction) is not None)]
            index = density_policy.choose([row.stop for row in eligible],station,direction)
            if index is not None:
                target = eligible[index].target
                chosen = offers[target]
            elif (reserve:=kept.reserve) is not None:
                target,chosen = reserve.scored.target,reserve.offer
            elif (doubted:=kept.doubted) is not None:
                target,chosen = doubted.target,doubted.offer
                candidate_audit.decision('last resort stop',target=target)
            else:
                error = CalculationLimit('searching for another usable density')
                error.diagnostic = refusal_details(refusals)
                error.candidates = search_candidates()
                raise error from None
            candidate_audit.decision('deadline stop',target=target)
            return publish(chosen,True)
        if ended.bounded:
            raise density_policy.ReachedKnownStation
        # The offer at the walk's target, else the nearest directional miss.
        chosen = None if ended.target is None else offers.get(ended.target)
        reserve,doubted = kept.reserve,kept.doubted
        if chosen is None and reserve is not None:
            chosen = reserve.offer
            candidate_audit.decision('reserve stop',target=reserve.scored.target)
        elif chosen is None and doubted is not None:
            chosen = doubted.offer
            candidate_audit.decision('last resort stop',target=doubted.target)
        elif chosen is None:
            raise no_stop()
        return publish(chosen,limited or ended.timed_out)
