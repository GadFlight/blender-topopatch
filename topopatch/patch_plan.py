# SPDX-License-Identifier: CC0-1.0
"""Atomic local retopology of multiple source patches with fixed arbitrary boundaries."""
from collections.abc import Callable
from contextlib import ExitStack
from dataclasses import replace
from math import floor
from bmesh.types import BMesh
from .analysis_engine import using_native
from .batch_arrays import integer_list
from .geometry import CalculationLimit, CircleRetry, Reason
from .symmetry import SourceSymmetryError
from .interiors import Replacement
from .mesh_utils import CandidateRefusal
from . import candidate_audit, recovery_mesh, source_repair
from .publication import evidence_parents
from .batch_rebuild import relax_base as relax_base
from . import batch_rebuild, density_policy, fill_refinement, fill_score, material_plan, result_quality
from .batch_constraints import Constraints
from .batch_regions import Selection
from . import batch_data
from .surface import GoalShape, ProjectionStatus, SurfaceGuide, projection_scope, surface_tolerance
from .patch_result import BasePatch
from .batch_region_plan import PatchInterior as PatchInterior, Request


type _DensityOffer = tuple[Replacement,int,ProjectionStatus,list[BasePatch],ExitStack]


def refuse_shape_keys(bm: BMesh) -> None:
    """Replacement would orphan shape keys; operators check before any donor capture."""
    if len(bm.verts.layers.shape.values()) > 0:
        raise CircleRetry('This mesh has shape keys, which store alternate positions for its '
                          + 'existing vertices. Replacing those vertices would lose that '
                          + 'correspondence. Relax Patch keeps the vertices; remove the shape '
                          + 'keys only if you no longer need them.')


def rebuild(bm: BMesh, mode: PatchInterior,
            deadline: float | None = None, *, status: ProjectionStatus,
            goal_shape: GoalShape = 'ORIGINAL', flat_for_holes: bool = False,
            allow_tris: bool = False,
            allow_boundary_adaptation: bool = False, surrounding_layers: int = 0,
            relax_boundary: bool = False, relax_interior: bool = False,
            tangent_surroundings: bool | None = None, source_guide: SurfaceGuide | None = None,
            capture_base: Callable[[BasePatch], None] | None = None,
            selection: Selection | None = None,
            donor_source: recovery_mesh.MeshState | None = None,
            preparation: batch_data.Preparation | None = None,
            constraints: Constraints | None = None,
            cleanse_border: bool = False, preserve_materials: bool = False,
            allow_material_changes: bool = False,
            allow_hidden_border: bool = False) -> tuple[Replacement, int]:
    """Plan every component before publication; each donor contains only its original patch."""
    if mode != 'RELAX':
        refuse_shape_keys(bm)
    bm.verts.index_update()
    request = Request(
        mode, goal_shape, flat_fallback=flat_for_holes,
        allow_tris=allow_tris, finish_relax=relax_interior, guide=source_guide,
        surrounding_layers=surrounding_layers, relax_boundary=relax_boundary,
        tangent_surroundings=tangent_surroundings,
        allow_boundary_adaptation=allow_boundary_adaptation, cleanse_border=cleanse_border,
        allow_hidden_border=allow_hidden_border)
    if preserve_materials and mode!='RELAX':
        request = batch_rebuild.with_materials(request,bm,donor_source)
    def plan(trial: Request) -> tuple[Replacement,int]:
        if not status.inset_density or not status.density_scan or status.density_factor is None:
            return batch_rebuild.rebuild(bm,trial,deadline,status,capture_base,selection,
                                         donor_source,preparation,constraints)
        with batch_rebuild.density_inputs(bm,donor_source):
            return browse(bm,trial,deadline,status,capture_base,selection,donor_source,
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


def exhausted(station: float, scan: int, tried: list[float], refusals: list[CircleRetry],
              limited: bool, minimum: float) -> CircleRetry:
    """Report what a finished density walk established.

    The quad-count bound is a proof for a fixed border. Refused targets show only that the
    implemented layouts failed their checks there, and a time-limited trial shows less
    still, so each is stated separately.
    """
    direction = 'lower' if scan<0 else 'higher'
    if scan<0 and minimum>0 and station<=minimum*(1+1e-6):
        return CircleRetry(f'This fill already has the fewest quads its fixed border allows ({station:.3g}x).')
    parts = [f'The search found no fill with a {direction} measured density than the current fill.']
    if tried:
        parts.append(f'Tried {len(tried)} ' + ('target' if len(tried)==1 else 'targets')
                     + f' from {max(tried) if scan<0 else min(tried):.3g}x to '
                     + f'{min(tried) if scan<0 else max(tried):.3g}x.')
    if scan<0 and minimum>0:
        parts.append(f'The fixed border cannot go below {minimum:.3g}x.')
    if limited:
        parts.append('Some trials reached the time limit. Search Longer lets them continue.')
    return CircleRetry(' '.join(parts),refusal_details(refusals))


def browse(bm: BMesh, request: Request, deadline: float | None, status: ProjectionStatus,
           capture_base: Callable[[BasePatch],None] | None, selection: Selection | None,
           donor_source: recovery_mesh.MeshState | None, preparation: batch_data.Preparation | None,
           constraints: Constraints | None) -> tuple[Replacement,int]:
    assert status.density_factor is not None
    station,scan = status.density_factor,status.density_scan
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
        report = None if history is None or tried else history.reports.get((displayed,scan))
        if report is None:
            exhausted_search = exhausted(displayed,scan,[t*scale for t in tried],refusals,
                                         limited,minimum_density*scale)
            report = str(exhausted_search),exhausted_search.diagnostic,search_candidates()
            if history is not None:
                history.reports[displayed,scan] = report
        message, diagnostic, candidates = report
        reasons = Reason(0)
        for row in candidates:
            reasons |= Reason(row.reasons)
        error = CircleRetry(message, diagnostic, reasons=reasons)
        error.candidates = candidates
        error.vertices = tuple(sorted({vertex for row in candidates for vertex in row.vertices}))
        return error

    def search_candidates() -> tuple[CandidateRefusal,...]:
        recorded = {(row.message,row.reasons,row.diagnostic) for row in engine_candidates}
        return engine_candidates+tuple(row for row in density_refusals(refusals)
                                        if (row.message,row.reasons,row.diagnostic) not in recorded)
    # The Rust helper runs the whole step; Python Code Only plans each target below.
    if using_native():
        try:
            return batch_rebuild.rebuild(bm,request,deadline,status,capture_base,selection,donor_source,
                                         preparation,constraints,walk=(station,scan))
        except batch_rebuild.NoStop as walked:
            tried,limited,minimum_density = walked.tried,walked.limited,walked.minimum
            engine_candidates = walked.candidates
            refusals = [CircleRetry(reason,details or '',reasons=Reason(kinds))
                        for reason,kinds,details in walked.refusals]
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
        route,data = stepped
        fixed_border = route.request.fixed_border()
        faces = sorted(route.images[0].faces)
        groups = {image.faces for image in route.images}
        if faces:
            least = max(0,len(route.images[0].ring)//2-1)*len(groups)/sum(map(len,groups))
        even_ring = bool(route.regions) and len(route.regions[0][0])%2==0
        slots = route.request.material_slots
        movable_interfaces = slots is not None and any(slots.item(f)!=slots.item(faces[0]) for f in faces)
        if slots is not None and movable_interfaces:
            loops = material_plan.domain_loops([integer_list(data.corners(f)) for f in faces],
                                                  [int(slots.item(f)) for f in faces],deadline)
            # Rust rounds half away from zero; the count is never negative.
            following = (floor(station*len(faces)+.5)+scan)/len(faces)
            if (any(sum(map(len,rings))%2 for _,rings in loops) and following>least
                    and (known is None or density_policy.distance(known,following,scan) is not None)):
                adjacent = following
    with ExitStack() as pending, ExitStack() as retained:
        offers: dict[float,_DensityOffer] = {}
        reserve: list[tuple[density_policy.Stop,float,_DensityOffer]] = []
        def carried() -> tuple[density_policy.Stop,float] | None:
            return reserve[0][:2] if reserve else None
        closest = float('inf')
        scores: dict[float,density_policy.Stop] = {}
        interval: tuple[float,float] = (0.,0.)
        def run(target: float, stop: float | None, owned: ExitStack
                ) -> tuple[Replacement,int,ProjectionStatus,list[BasePatch]]:
            trial = status.snapshot()
            trial.density_factor,trial.density_scan = target,0
            bases: list[BasePatch] = []
            def keep_base(base: BasePatch) -> None:
                bases.append(base)
                _ = owned.callback(base.free)
            # Give the next all-quad count a direct trial. The other targets still offer
            # triangles when the request permits them.
            planned = replace(request,density_walk=(station,scan,*interval),
                              allow_tris=request.allow_tris and not (target==adjacent and even_ring))
            # The ordinary refinement clock starts at operator entry. Sharing
            # it here made a target's result depend on which target ran first.
            # Each target gets the whole remaining deadline, as in Rust.
            with (fill_refinement.scope(False,first_valid=fill_refinement.first_only.get()),
                  projection_scope(not request.finish_relax)):
                plan,count = batch_rebuild.rebuild(bm,planned,stop,trial,
                    keep_base if capture_base is not None else None,selection,donor_source,
                    preparation,constraints)
            _ = owned.callback(plan.free)
            return plan,count,trial,bases

        def surface_refusal(trial: ProjectionStatus) -> CircleRetry | None:
            if fill_refinement.first_only.get():
                return None
            if trial.surface_unmeasured:
                return CircleRetry('The trial could not confirm the Surface Fit Target.')
            if trial.surface_gap is not None:
                gap, target_gap = trial.surface_gap
                return CircleRetry('A trial exceeded the Surface Fit Target.',
                    f'Sampled gap {gap:.4g}, target {target_gap:.4g} mesh units.')
            return None

        def publish(offer: _DensityOffer, cut: bool) -> tuple[Replacement,int]:
            winner,count,trial,bases,owned = offer
            trial.density_factor,trial.density_scan = station,scan
            trial.search_limited |= cut
            status.restore(trial)
            if capture_base is not None and bases:
                base = bases[-1]
                base.status.density_factor,base.status.density_scan = station,scan
                capture_base(base)
                for prior in bases[:-1]:
                    prior.free()
            _ = owned.pop_all()
            return winner,count

        def assess(target: float,lo: float,hi: float) -> density_policy.Trial:
            nonlocal limited,minimum_density,interval,closest
            tried.append(target)
            if interval!=(lo,hi):
                pending.close()
                offers.clear()
                scores.clear()
                interval = lo,hi
            owned = pending.enter_context(ExitStack())
            try:
                plan,count,trial,bases = run(target,deadline,owned)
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
                return None,True,minimum_density
            fitted = trial.fitted_density()
            original = sum(n for n,_ in trial.density_counts)
            if original and fixed_border:
                minimum_density = max(trial.density_minimum/original,least)
            limited |= trial.search_limited
            publication = plan.publication
            if fitted is None or publication is None:
                return None,not trial.search_limited,minimum_density
            if (surface:=surface_refusal(trial)) is not None:
                refusals.append(surface)
                return None,not trial.search_limited,minimum_density
            rows = tuple(f for group,chosen in zip(publication.phase.created_faces,
                         publication.selected,strict=True) if chosen for f in group)
            q = result_quality.measure_plan(publication.phase.data,publication.snapshot.positions,rows)
            rank=fill_score.Rank.measured(0.,None,len(rows),q.rank()[0],trial.source_gap,surface_tolerance.get())
            score = (fitted,rank.cost,q.exits,q.considered,q.poles)
            data=publication.phase.data
            placed=source_repair.layout(publication.snapshot.positions,
                [tuple(integer_list(data.corners(f))) for f in rows])
            evidence=rank.score()
            publication.evidence=candidate_audit.assess('density stop',0,placed.points,placed.faces,
                evidence.parameters,evidence.terms+(('exits',q.exits),('considered',q.considered),
                ('poles',q.poles),('path',q.path_cost),('cells',q.shape_cost or 0.)),evidence.key,
                evidence_parents(publication.evidence,publication.records))
            if not lo<=fitted<hi:
                refusals.append(CircleRetry('A trial fitted outside the density range being searched.',
                    f'A {target:.4g}× target produced {fitted:.4g}×. The preferred interval was {lo:.4g}× to {hi:.4g}×.'))
                # Keep the nearest completed directional fill until the ordinary search ends.
                distance = density_policy.distance(fitted,station,scan)
                if (distance is not None and distance<closest and
                        (known is None or density_policy.distance(known,fitted,scan) is not None)):
                    retained.close()
                    owner = retained.enter_context(owned.pop_all())
                    reserve[:] = [(score,target,(plan,count,trial,bases,owner))]
                    closest = distance
                return None,False,minimum_density
            offers[target] = plan,count,trial,bases,owned
            scores[target] = score
            return score,not trial.search_limited,minimum_density
        try:
            target,bounded,timed_out = density_policy.walk(station,scan,known,movable_interfaces,adjacent,
                                                           density_policy.sequential(assess),carried)
        except CalculationLimit:
            # At the deadline, the best completed directional offer, else the nearest
            # directional miss (`region_recovery.rs` `deadline_stop`).
            eligible = [(target, score) for target, score in scores.items()
                        if density_policy.distance(score[0],station,scan) is not None
                        and (known is None or density_policy.distance(known,score[0],scan) is not None)]
            index = density_policy.choose([score for _,score in eligible],station,scan)
            if index is None and not reserve:
                error = CalculationLimit('searching for another usable density')
                error.diagnostic = refusal_details(refusals)
                error.candidates = search_candidates()
                raise error from None
            if index is None:
                _,target,chosen=reserve[0]
            else:
                target=eligible[index][0]
                chosen=offers[target]
            candidate_audit.decision('deadline stop',target=target)
            return publish(chosen,True)
        if bounded:
            raise density_policy.ReachedKnownStation
        # The offer at the walk's target, else the nearest directional miss.
        chosen = None if target is None else offers.get(target)
        if chosen is None and not reserve:
            raise no_stop()
        if chosen is None:
            _,target,chosen=reserve[0]
            candidate_audit.decision('reserve stop',target=target)
        return publish(chosen,limited or timed_out)
