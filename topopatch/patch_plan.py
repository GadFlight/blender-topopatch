"""Atomic local retopology of multiple source patches with fixed arbitrary boundaries."""
from collections.abc import Callable
from contextlib import ExitStack
from bmesh.types import BMesh
from .analysis_engine import using_native
from .geometry import CalculationLimit, CircleRetry, Reason
from .symmetry import SourceSymmetryError
from .interiors import Replacement
from . import recovery_mesh
from .batch_rebuild import relax_base as relax_base
from . import batch_rebuild, density_policy, fill_refinement, result_quality
from .batch_constraints import Constraints
from .batch_regions import Selection
from . import batch_data
from .batch_surface_rows import surface_tolerance
from .surface import GoalShape, ProjectionStatus, SurfaceGuide
from .patch_result import BasePatch
from .batch_region_plan import PatchInterior as PatchInterior, Request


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
            cleanse_border: bool = False, preserve_materials: bool = False) -> tuple[Replacement, int]:
    """Plan every component before publication; each donor contains only its original patch."""
    if mode != 'RELAX':
        refuse_shape_keys(bm)
    bm.verts.index_update()
    request = Request(
        mode, goal_shape, flat_fallback=flat_for_holes,
        allow_tris=allow_tris, finish_relax=relax_interior, guide=source_guide,
        surrounding_layers=surrounding_layers, relax_boundary=relax_boundary,
        tangent_surroundings=tangent_surroundings,
        allow_boundary_adaptation=allow_boundary_adaptation, cleanse_border=cleanse_border)
    if preserve_materials and mode!='RELAX':
        request = batch_rebuild.with_materials(request,bm,donor_source)
    if not status.inset_density or not status.density_scan or status.density_factor is None:
        return batch_rebuild.rebuild(bm,request,deadline,status,capture_base,selection,
                                     donor_source,preparation,constraints)
    with batch_rebuild.density_inputs(bm,donor_source):
        return browse(bm,request,deadline,status,capture_base,selection,donor_source,preparation,constraints)


def refusal_summary(refusals: list[CircleRetry]) -> str:
    # One refusal can already list several layouts' reasons.
    reasons: dict[str,None] = {}
    for error in refusals:
        text = batch_rebuild.refused_layouts(error)
        reasons.update((sentence.strip().rstrip('.')+'.',None)
                       for sentence in text.split('. ') if sentence.strip())
    return 'Generated layouts were rejected: '+' '.join(list(reasons)[:3]) if reasons else ''


def exhausted(station: float, scan: int, tried: list[float], refusals: list[CircleRetry],
              limited: bool, minimum: float) -> CircleRetry:
    """Report what a finished density walk established.

    The quad-count bound is a proof for a fixed border. Refused targets show only that the
    implemented layouts failed their checks there, and a time-limited trial shows less
    still, so each is stated separately. The refusals concern generated geometry, not the
    selection, so the report carries no problem vertices.
    """
    direction = 'lower' if scan<0 else 'higher'
    if scan<0 and minimum>0 and station<=minimum*(1+1e-6):
        return CircleRetry(f'This fill already has the fewest quads its fixed border allows ({station:.3g}x).')
    parts = [f'No {direction} fitted density was found.']
    if tried:
        parts.append(f'Tried {len(tried)} ' + ('target' if len(tried)==1 else 'targets')
                     + f' from {max(tried) if scan<0 else min(tried):.3g}x to '
                     + f'{min(tried) if scan<0 else max(tried):.3g}x.')
    if scan<0 and minimum>0:
        parts.append(f'The fixed border cannot go below {minimum:.3g}x.')
    if limited:
        parts.append('Some trials stopped at the time limit, so a longer search can still find one.')
    if any(error.reasons & (Reason.SURFACE_MISS|Reason.SURFACE_SPAN) for error in refusals):
        parts.append(f'Surface Tolerance is {surface_tolerance.get():.3g} fitted face widths. '
                     + 'Increase it to allow a larger gap from the original surface.')
    if detail := refusal_summary(refusals):
        parts.append(detail)
    return CircleRetry(' '.join(parts))


def browse(bm: BMesh, request: Request, deadline: float | None, status: ProjectionStatus,
           capture_base: Callable[[BasePatch],None] | None, selection: Selection | None,
           donor_source: recovery_mesh.MeshState | None, preparation: batch_data.Preparation | None,
           constraints: Constraints | None) -> tuple[Replacement,int]:
    assert status.density_factor is not None
    station,scan = status.density_factor,status.density_scan
    refusals: list[CircleRetry] = []
    tried: list[float] = []
    limited = False
    minimum_density = 0.
    def no_stop() -> CircleRetry:
        history = density_policy.visited_intervals.get()
        report = None if history is None or tried else history.reports.get((station,scan))
        if report is None:
            report = str(exhausted(station,scan,tried,refusals,limited,minimum_density))
            if history is not None:
                history.reports[station,scan] = report
        return CircleRetry(report)
    # The engine runs the whole step when it owns every target's search.
    if using_native():
        try:
            return batch_rebuild.rebuild(bm,request,deadline,status,capture_base,selection,donor_source,
                                         preparation,constraints,walk=(station,scan))
        except batch_rebuild.NotEngineWalk:
            pass
        except batch_rebuild.NoStop as walked:
            tried,limited,minimum_density = walked.tried,walked.limited,walked.minimum
            refusals = [CircleRetry(reason,reasons=Reason(kinds)) for reason,kinds in walked.refusals]
            if walked.expired:
                error = CalculationLimit('browsing fitted densities')
                error.detail = refusal_summary(refusals)
                raise error from None
            raise no_stop() from None
    # The quad bound holds only while every trial keeps the selected border.
    fixed_border = request.fixed_border()
    with ExitStack() as pending:
        offers: dict[float,tuple[Replacement,int,ProjectionStatus,list[BasePatch],ExitStack]] = {}
        interval: tuple[float,float] = (0.,0.)
        def fit(target: float,lo: float,hi: float) -> tuple[density_policy.Stop | None,bool,float]:
            nonlocal limited,minimum_density,interval
            tried.append(target)
            if interval!=(lo,hi):
                pending.close()
                offers.clear()
                interval = lo,hi
            trial = status.snapshot()
            trial.density_factor,trial.density_scan = target,0
            owned = pending.enter_context(ExitStack())
            bases: list[BasePatch] = []
            def keep_base(base: BasePatch) -> None:
                bases.append(base)
                _ = owned.callback(base.free)
            try:
                # The ordinary refinement clock starts at operator entry. Sharing
                # it here made a target's result depend on which target ran first.
                # Each target gets the whole remaining deadline, as in Rust.
                with fill_refinement.scope(False):
                    plan,count = batch_rebuild.rebuild(bm,request,deadline,trial,
                        keep_base if capture_base is not None else None,selection,donor_source,
                        preparation,constraints)
            except SourceSymmetryError:
                raise
            except CalculationLimit:
                limited = True
                raise
            except CircleRetry as error:
                # A refusal is a finished answer for this target.
                refusals.append(error)
                if fixed_border:
                    minimum_density = max(minimum_density,trial.density_floor)
                return None,True,minimum_density
            _ = owned.callback(plan.free)
            fitted = trial.fitted_density()
            original = sum(n for n,_ in trial.density_counts)
            if original and fixed_border:
                minimum_density = max(trial.density_minimum/original,trial.density_floor)
            limited |= trial.search_limited
            publication = plan.publication
            if fitted is None or not lo<=fitted<hi or publication is None:
                return None,not trial.search_limited,minimum_density
            rows = tuple(f for group,chosen in zip(publication.phase.created_faces,
                         publication.selected,strict=True) if chosen for f in group)
            q = result_quality.measure_plan(publication.phase.data,publication.snapshot.positions,rows)
            score = (fitted,q.rank()[0],q.exits,q.considered,q.poles)
            offers[target] = plan,count,trial,bases,owned
            return score,not trial.search_limited,minimum_density
        try:
            target = density_policy.walk(station,scan,fit)
        except CalculationLimit as error:
            error.detail = refusal_summary(refusals)
            raise
        if target is None:
            raise no_stop()
        winner,count,trial,bases,owned = offers[target]
        trial.density_factor,trial.density_scan = station,scan
        trial.search_limited |= limited
        status.restore(trial)
        if capture_base is not None and bases:
            base = bases[-1]
            base.status.density_factor,base.status.density_scan = station,scan
            capture_base(base)
            for prior in bases[:-1]:
                prior.free()
        _ = owned.pop_all()
        return winner,count
