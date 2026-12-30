# SPDX-License-Identifier: CC0-1.0
"""Smooth an open chain or closed loop, rejecting crossings and folded surface results."""
from collections.abc import Callable
from .geometry_core import remaining_seconds
from .recovery_identity import editable_schema_poll
from math import ceil, sqrt
from dataclasses import dataclass
from time import monotonic
from typing import TYPE_CHECKING, ClassVar, final, override
import bmesh
from bpy.props import BoolProperty, IntProperty, StringProperty
from bpy.types import Context
from bpy.ops import OperatorResult
from .mesh_snapshot import equal as same_buffer
from . import batch_input
from . import operation_ui
from . import batch_selection
from .diagnostics import PatchProblem, recorded
from mathutils import Vector
from .geometry import (CalculationLimit, CircleRetry, check_deadline, native_call,
                       polygon_failure)
from .mesh_utils import (INTERNAL_ERROR, RefusedInput, RegistrationOption, SavedSelectionState,
                         deselect_rows, edit_mesh)
from .budget import BudgetOperation
from .path_spline import (SplineFitError, fit_closed_spline, fit_spline, fraction_samples,
                          sample_fractions, sample_spline)
from .batch_data import CoordinatePlan, MeshData
from .analysis_engine import (failure_details, current_engine, NativeRegionContext,
                              NativePathFinished, NativeSmoothedPath)
from .batch_boundary import native_refusal
from .batch_constraints import Constraints
from .batch_repair import Context as RepairContext
from .batch_adapt import Planner, refuse_source_repair
from .batch_border import Correspondence, from_ring
from . import batch_path, crossings
from . import batch_diffusion
from .symmetric_regions import MaskMapping, OrbitOrder, project_correspondence
from .recovery import retain_relaxation


def segment_distance(a: Vector, b: Vector, c: Vector, d: Vector) -> float:
    """Distance between finite 3D segments, including parallel and endpoint cases."""
    u, v, w = b - a, d - c, a - c
    aa, bb, cc, dd, ee = u.dot(u), u.dot(v), v.dot(v), u.dot(w), v.dot(w)
    denominator = aa * cc - bb * bb
    s = (max(0.0, min(1.0, (bb * ee - cc * dd) / denominator))
         if denominator > aa * cc * 1e-12 else 0.0)
    t = (bb * s + ee) / cc
    if t < 0:
        t, s = 0.0, max(0.0, min(1.0, -dd / aa))
    elif t > 1:
        t, s = 1.0, max(0.0, min(1.0, (bb - dd) / aa))
    return (w + u * s - v * t).length


def validate_path(points: list[Vector], deadline: float | None = None, *, closed: bool = False,
                  vertices: list[int] | None = None) -> None:
    """Reject collapsed, doubled-back or self-crossing points.

    With `vertices`, the points are a fitted curve's goals: the defects are then the
    curve's, raised as `PathFitProblem` so a higher Control Points retry can keep the
    source bends, rather than blamed on the selected path.
    """
    length = sum((b - a).length for a, b in zip(points, points[1:]))
    tolerance = max(length * 1e-7, 1e-12)
    for k, (a, b) in enumerate(zip(points, points[1:])):
        if (b - a).length <= tolerance:
            if vertices is not None:
                raise PathFitProblem.from_indices(
                    'The fitted curve places consecutive points at the same '
                    + 'position; Show Problem Vertices selects them. More Control Points lets '
                    + 'the curve follow the original bends more closely.',
                    {vertices[k], vertices[k+1]})
            raise CircleRetry(
                'The path contains collapsed or indistinguishably close ' + 'consecutive points.')
    if not closed and (points[-1] - points[0]).length <= tolerance:
        raise CircleRetry('The two endpoints occupy the same position. Choose distinct endpoints.')
    if closed and (len(points) < 4 or (points[-1] - points[0]).length > tolerance):
        raise CircleRetry('The closed path must return to its starting vertex.')
    corners = [*points, points[1]] if closed else points
    for k, (a, b, c) in enumerate(zip(corners, corners[1:], corners[2:])):
        u, v = b - a, c - b
        if u.dot(v) < 0 and u.cross(v).length <= tolerance * (u.length + v.length):
            if vertices is not None:
                raise PathFitProblem.from_indices(
                    'The fitted curve doubles back on itself at the problem '
                    + 'point; Show Problem Vertices selects it. More Control Points lets the '
                    + 'curve follow the original bends more closely.',
                    {vertices[(k + 1) % len(vertices)]})
            raise CircleRetry('The path doubles back over itself. Choose a non-overlapping path.')
    boxes = [
        (tuple(min(a[k], b[k]) for k in range(3)), tuple(max(a[k], b[k]) for k in range(3))) for a,
        b in zip(points, points[1:])]
    axis = max(range(3), key=lambda k: max(p[k] for p in points) - min(p[k] for p in points))
    other_axes = [k for k in range(3) if k != axis]
    active: list[int] = []
    for i in sorted(range(len(boxes)), key=lambda i: boxes[i][0][axis]):
        check_deadline(deadline, 'checking the path for crossings')
        low, high = boxes[i]
        active = [j for j in active if boxes[j][1][axis] + tolerance >= low[axis]]
        for pair, j in enumerate(active):
            if pair % 256 == 0:
                check_deadline(deadline, 'checking the path for crossings')
            adjacent = abs(i - j) == 1 or (closed and abs(i - j) == len(boxes) - 1)
            if adjacent or any(boxes[j][1][k] + tolerance < low[k]
                                     or high[k] + tolerance < boxes[j][0][k] for k in other_axes):
                continue
            if segment_distance(points[i], points[i+1], points[j], points[j+1]) <= tolerance:
                message = ('The fitted path crosses or touches itself at the problem points; '
                           + 'Show Problem Vertices selects them. '
                           + 'Topopatch could not keep this curve from overlapping. More Control '
                           + 'Points lets the curve follow the original bends more closely.')
                if vertices is not None:
                    raise PathFitProblem.from_indices(message,
                                                      {vertices[k] for k in (i, i+1, j, j+1)})
                raise CircleRetry(message)
        active.append(i)


@dataclass
class PathPlan:
    positions: dict[int, Vector]
    path: tuple[int, ...]
    note: str = ''
    controls: int | None = None
    native: NativePathFinished | None = None
    warning: str = ''
    smoothing_limited: bool = False


@dataclass(frozen=True, slots=True)
class NativeSmoothing:
    """A Smooth Path request's Rust helper result and the plan read from it."""
    smoothed: NativeSmoothedPath
    plan: PathPlan


class PathFitProblem(PatchProblem):
    """The requested curve is invalid, but adding controls may preserve the source bends."""


def self_reflections(chain: list[int], constraints: Constraints, *,
                     complete: bool = True) -> tuple[MaskMapping[int], ...]:
    """Reflections mapping owned chain rows onto themselves, keyed by chain positions."""
    loop = chain[:-1] if chain[0] == chain[-1] else chain
    positions = {v: i for i, v in enumerate(loop)}
    images = {v: constraints.orbit(v).by_mask() for v in loop}
    return tuple(MaskMapping(
        mask,
        {i: positions[images[v][mask]] for i, v in enumerate(loop) if images[v][mask] in positions})
                 for mask in images[loop[0]] if mask != 0
                 and (not complete or all(images[v][mask] in positions for v in loop)))


def start_on_plane(chain: list[int],
                   reflections: tuple[MaskMapping[int], ...]) -> list[int]:
    """Start a closed self-reflected curve on the plane to keep control stations symmetric."""
    on_plane = [
        i for i in range(len(chain)-1) if all(entry.mapping[i] == i for entry in reflections)]
    if not on_plane:
        return chain
    start = min(on_plane, key=lambda i: chain[i])
    loop = chain[start:-1]+chain[:start]
    return [*loop, loop[0]]


def mirrored_goals(data: MeshData, chain: list[int], goals: list[Vector],
                   reflections: tuple[MaskMapping[int], ...], *,
                   partial: bool = False) -> list[Vector]:
    """Make goals mirror-invariant through a representative side, preferring fixed ends."""
    if not reflections:
        return goals
    loop = chain[:-1] if chain[0] == chain[-1] else chain
    endpoints = {0, len(loop)-1} if chain[0] != chain[-1] else set[int]()
    source = data.source.positions
    closed = project_correspondence({i: goals[i] for i in range(len(loop))}, reflections,
        lambda i: OrbitOrder((source.item(loop[i], 0), source.item(loop[i], 1),
                              source.item(loop[i], 2)), loop[i],
                             preference=0 if i in endpoints else 1), partial=partial)
    result = [closed[i] for i in range(len(loop))]
    return [*result, result[0].copy()] if chain[0] == chain[-1] else result


def smooth_path(data: MeshData, controls: int, surrounding_layers: int = 0,
                deadline: float | None = None, *,
                constraints: Constraints | None = None, even_spacing: bool = False,
                guide: tuple[int, ...] | None = None, routing: batch_path.Context | None = None,
                diffusion: batch_diffusion.Context | None = None,
                export_positions: bool = True) -> PathPlan:
    """Try up to three richer curves before asking the user to resolve a failed fit."""
    check_deadline(deadline, 'reading the selected path')
    with native_call('reading the selected path'):
        native = data.native_regions(deadline) if controls >= 0 else None
    if native is not None:
        if constraints is not None and constraints.data is not data:
            raise ValueError('Symmetry constraints do not belong to this path input phase')
        return native_smooth(data, native, batch_selection.PathGuide(guide, False) if guide else None,
                             controls, surrounding_layers, even_spacing, constraints, deadline,
                             export_positions=export_positions).plan
    try:
        return plan_path(data, controls, surrounding_layers, deadline,
                         constraints=constraints, even_spacing=even_spacing, guide=guide,
                         routing=routing, diffusion=diffusion)
    except SplineFitError as original:
        chain = list(guide or batch_selection.path(data, deadline))
        minimum = 3 if chain[0] == chain[-1] else 1
        retries = range(controls - 1, max(minimum, controls - 3) - 1, -1)
        for retry in retries:
            try:
                result = plan_path(data, retry, surrounding_layers, deadline,
                                   constraints=constraints, even_spacing=even_spacing, guide=guide,
                                   routing=routing, diffusion=diffusion)
            except CircleRetry:
                # A retry that fails for another reason does not explain the user's setting.
                continue
            result.controls = retry
            return result
        if len(retries) > 0:
            tried = ', '.join(str(value) for value in retries)
            original.args = (f'{original} Also tried Control Points {tried}.',)
        raise
    except PathFitProblem as original:
        if controls == 0:
            raise  # Straightening must not silently turn into a curved path.
        chain = list(guide or batch_selection.path(data, deadline))
        maximum = max_controls(len(chain), closed=chain[0] == chain[-1])
        retries = range(controls + 1, min(maximum, controls + 3) + 1)
        for retry in retries:
            try:
                result = plan_path(data, retry, surrounding_layers, deadline,
                                   constraints=constraints, even_spacing=even_spacing, guide=guide,
                                   routing=routing, diffusion=diffusion)
            except CircleRetry:
                continue
            result.controls = retry
            return result
        if len(retries) > 0:
            tried = ', '.join(str(value) for value in retries)
            original.args = (f'{original} Also tried Control Points {tried}.',)
        elif controls >= maximum:
            original.args = (f'{original} This path already uses its maximum of {maximum} Control Points.',)
        raise


def _check_pinned_faces(planner: Planner, pinned: list[int], targets: dict[int, Vector],
                        deadline: float | None) -> None:
    problem: set[int] = set()
    for face in planner.records(pinned):
        if any(v in targets for v in face.corners) and polygon_failure(
            [targets[v] for v in face.corners], face.normal, face.area, deadline) is not None:
            problem.update(face.corners)
    if not problem:
        return
    raise PathFitProblem.from_indices('The chosen path moves every vertex of a face onto a line '
        + 'or an overlapping curve. That would destroy the face. Show Problem Vertices selects '
        + 'its corners; use Topopatch on this area when its faces need replacing.', problem)


def native_smooth(data: MeshData, native: NativeRegionContext,
                  guide: batch_selection.PathGuide | None, controls: int | None,
                  surrounding: int, even: bool, constraints: Constraints | None,
                  deadline: float | None, *, export_positions: bool = True,
                  found: Callable[[NativeSmoothedPath], None] = lambda _smoothed: None
                  ) -> NativeSmoothing:
    """A Smooth Path request's one Rust helper call (`region_path.rs`): the selected path
    unless `guide` retains it, the Control Points it starts from (`controls`, or the
    default when None) or is clamped to, and the fitted, repaired path. `found` receives
    the path and Control Points before a failure of the fit is raised."""
    engine=current_engine()
    assert engine is not None
    maps = None if constraints is None else constraints.native_maps()
    smoothed = native.smooth_path(guide, controls, even, maps, surrounding,
                                  remaining_seconds(deadline))
    error = smoothed.failure
    if error is None or smoothed.stage != 'finding selected paths':
        found(smoothed)
    if error is not None and smoothed.stage == 'finding selected paths':
        with native_call(smoothed.stage, refusal=native_refusal):
            raise error
    try:
        if error is not None:
            raise error
    except TimeoutError as timeout:
        raise CalculationLimit(smoothed.stage) from timeout
    except ValueError as error:
        details=failure_details(error)
        if details.path_fit:
            raise PathFitProblem.from_indices(str(error),set(details.vertices or ())) from error
        if details.spline_fit:
            raise SplineFitError(str(error)) from error
        outcome=details.repair
        if outcome is not None:
            refuse_source_repair(data, outcome, 'path')
        if constraints is not None:
            constraints.refused(error)
        if isinstance(error,engine.SolveError):
            raise native_refusal(error) from error
        raise
    finished = smoothed.finished
    assert finished is not None
    notes:list[str]=[]
    if finished.damaged:
        notes.append('Repaired collapsed or overlapping points while fitting the path.')
    if finished.worst>0:
        notes.append(f'Edges next to the path stay stretched up to {finished.worst:.1f} '
                     + 'times their length where the path encloses single vertices; a wider '
                     + 'transition did not reduce that.')
    warning = ''
    smoothing=finished.smoothing_error()
    smoothing_limited = isinstance(smoothing, TimeoutError)
    if isinstance(smoothing, TimeoutError):
        warning = 'Skipped Relax Outward because it reached the search limit.'
    elif smoothing is not None:
        try:
            Constraints(data,() if constraints is None else constraints.maps,deadline).refused(smoothing)
        except CircleRetry as error:
            warning = f'Skipped Relax Outward. {error}'
    if finished.smoothing_folded:
        warning = 'Skipped Relax Outward to keep the faces valid.'
    positions = ({p.vertex: Vector(p.point) for p in finished.positions()} if export_positions
                 else {})
    return NativeSmoothing(smoothed, PathPlan(positions, tuple(finished.chain), ' '.join(notes),
                                              controls=smoothed.used, native=finished, warning=warning,
                                              smoothing_limited=smoothing_limited))


def plan_path(data: MeshData, controls: int, surrounding_layers: int = 0,
              deadline: float | None = None, *,
              constraints: Constraints | None = None, even_spacing: bool = False,
              guide: tuple[int, ...] | None = None, routing: batch_path.Context | None = None,
              diffusion: batch_diffusion.Context | None = None) -> PathPlan:
    """Fit, project and repair an owned path without native geometry handles or mutation.

    Python Code Only; the Rust helper fits the path in `native_smooth`'s one call.
    """
    if diffusion is not None and (diffusion.source_edges is None
            or not same_buffer(diffusion.positions, data.source.positions)
            or not same_buffer(diffusion.source_edges, data.source.edges)):
        raise ValueError('Diffusion context does not belong to this path input phase')
    if routing is not None and routing.data is not data:
        raise ValueError('Routing context does not belong to this path input phase')
    if constraints is not None and constraints.data is not data:
        raise ValueError('Symmetry constraints do not belong to this path input phase')
    chain = list(guide or batch_selection.path(data, deadline))
    closed = chain[0] == chain[-1]
    if constraints is not None and closed:
        chain = start_on_plane(chain, self_reflections(chain, constraints))
    check_deadline(deadline, 'reading the selected path')
    diffusion = diffusion or batch_diffusion.Context(
        positions=data.source.positions, source_edges=data.source.edges, repair=RepairContext(data))
    reflecting = constraints if constraints is not None and constraints.maps else None
    planner = Planner(data, diffusion, orbit=None if reflecting is None else reflecting.orbit,
                      projection=None if reflecting is None else reflecting.capture,
                      source_orbit=None if reflecting is None else reflecting.orbit,
                      source_constraints=reflecting)
    source = [planner.point(v).copy() for v in chain]
    source_damaged = False
    try:
        validate_path(source, deadline, closed=closed)
    except CircleRetry:
        source_damaged = True
    spline = (fit_closed_spline(source, controls, deadline) if closed
              else fit_spline(source, controls, deadline))
    fractions: list[float] | None = None
    routing = routing or batch_path.Context(data)
    if routing.stepped(chain):
        route = routing.route(chain, sample_spline(spline, max(128, len(source)*4), deadline),
                              deadline, keep_stations=not even_spacing)
        chain = list(route.vertices)
        if not even_spacing:
            fractions = [] if route.fractions is None else list(route.fractions)
    goals = (sample_spline(spline, len(chain), deadline) if even_spacing
             else sample_fractions(spline, fractions, deadline) if fractions is not None
             else fraction_samples(spline, source, deadline))
    if constraints is not None:
        goals = mirrored_goals(data, chain, goals,
                               self_reflections(chain, constraints, complete=False), partial=True)
    validate_path(goals, deadline, closed=closed, vertices=chain)
    targets = dict(zip(chain, goals, strict=True))
    if constraints is not None:
        constraints.project(targets, strict=True)
    check_deadline(deadline, 'preparing the surrounding mesh')
    context = RepairContext(data)
    pinned = context.face_indices(list(targets), pinned=True)
    _check_pinned_faces(planner, pinned, targets, deadline)
    scale = sum((b-a).length for a, b in zip(source, source[1:]))
    goal_length = sum((b-a).length for a, b in zip(goals, goals[1:]))
    data.index()
    def local_length(vertex: int) -> float:
        ends = data.source.edges[data.vertex_edges.at(vertex)]
        return sum((planner.point(ends.item(i, 1))-planner.point(ends.item(i, 0))).length
                   for i in range(len(ends)))/len(ends)
    # Relax Outward spreads the change over as many rings as the path moves across. Without it
    # nothing around the path moves until a face there would fail.
    initial_layers = 0 if not surrounding_layers else ceil(max(
        (targets[v]-planner.point(v)).length / max(local_length(v), scale*1e-7) for v in chain))
    result = planner.plan(targets, set(chain), set(pinned), scale, 3*max(1., goal_length/scale),
                          deadline, validation='SOURCE', label='path',
                          initial_layers=initial_layers,
                          tolerate_stretch=True)
    positions = result.positions
    notes: list[str] = []
    if source_damaged:
        notes.append('Repaired collapsed or overlapping points while fitting the path.')
    if result.stretched > 0:
        notes.append(f'Edges next to the path stay stretched up to {result.stretched:.1f} '
                     + 'times their length where the path encloses single vertices; a wider '
                     + 'transition did not reduce that.')
    warning = ''
    smoothing_limited = False
    check_deadline(deadline, 'finishing the path repair')
    if surrounding_layers > 0:
        try:
            prepared = data.moved(positions)
            border = from_ring(
                prepared, tuple(chain), set(),
                surrounding_layers+result.surrounding_layers, False, deadline,
                () if constraints is None else tuple(entry.axis for entry in constraints.maps),
                None if constraints is None else Correspondence(constraints.maps,owner=constraints.source_owner()))
            smoothed = {v: co for v, co in (positions | border.plan(deadline, True)).items()
                        if planner.point(v) != co or v in targets}
            if planner.valid(smoothed,targets,deadline):
                positions = smoothed
            else:
                warning = 'Skipped Relax Outward to keep the faces valid.'
        except CalculationLimit:
            smoothing_limited = True
            warning = 'Skipped Relax Outward because it reached the search limit.'
        except CircleRetry as error:
            warning = f'Skipped Relax Outward. {error}'
    return PathPlan({v: co.copy() for v, co in positions.items()}, tuple(chain),
                    ' '.join(notes), warning=warning,smoothing_limited=smoothing_limited)


def max_controls(chain_length: int, *, closed: bool) -> int:
    """The most Control Points a chain of this many entries supports."""
    return chain_length - (1 if closed else 2)


def default_controls(chain_length: int, *, closed: bool) -> int:
    """Starting Control Points for a fresh invocation on a chain of this many entries.

    A closed chain repeats its start, so it has one fewer distinct vertex. The count
    grows with the square root of the vertex count: long paths keep more of their
    detail, which also moves the surrounding mesh less and so repairs faster. Short
    paths keep the former fixed starts of 6 (closed) and 3 (open).
    """
    vertices = chain_length - 1 if closed else chain_length
    estimate = round(sqrt(vertices))
    maximum = max_controls(chain_length, closed=closed)
    if closed:
        return max(3, min(maximum, max(6, estimate)))
    return max(0, min(maximum, max(3, estimate)))


@final
class SmoothPath(BudgetOperation):
    capture_planning_input: ClassVar[bool] = True
    bl_idname: ClassVar[str] = 'mesh.topopatch_smooth_path'
    bl_label: ClassVar[str] = 'Smooth / Straighten Path'
    bl_description: ClassVar[str | None] = (
        'Smooth a selected path or loop; keep open endpoints fixed and prevent invalid faces')
    bl_options: ClassVar[set[RegistrationOption]] = {'REGISTER', 'UNDO'}
    if TYPE_CHECKING:
        repair_note: str = ''
        controls: int = 3
        even_spacing: bool = False
        surrounding_layers: int = 0
    else:
        repair_note: StringProperty(default='', options={'HIDDEN', 'SKIP_SAVE'})
        controls: IntProperty(name='Control Points', default=3, min=0,
            options={'SKIP_SAVE'},
            description='Open: interior controls, 0 is straight; '
                        + 'closed: at least 3 controls distributed around the loop')
        even_spacing: BoolProperty(name='Even Spacing', default=False, options={'SKIP_SAVE'},
            description='Redistribute the vertices evenly along the smoothed curve; off keeps '
                        + 'each vertex at its original fraction of the path length so the '
                        + 'surrounding mesh is not sheared along the path')
        surrounding_layers: IntProperty(
            options={'SKIP_SAVE'}, name='Surrounding Relaxation', default=0, min=0,
            description='Extra surrounding layers to smooth after repairing affected faces')


    @classmethod
    def poll(cls, context: Context) -> bool:
        return editable_schema_poll(cls, context)

    def draw(self, context: Context) -> None:
        if self.layout is None:
            return
        self.draw_status(self.layout, context)
        operation = self.layout.column(align=True)
        operation.prop(self, 'controls')
        operation.prop(self, 'even_spacing')
        self.draw_budget(self.layout)
        operation_ui.field(self.layout, self, 'surrounding_layers', 'Relax Outward')

    @override
    def recovery_layers(self) -> int:
        return self.surrounding_layers

    @override
    def note_result(self, _note: str, repair_note: str, /) -> None:
        self.repair_note = repair_note

    @override
    def repair_result_note(self) -> str:
        return self.repair_note

    @recorded
    @retain_relaxation
    def execute(self, context: Context) -> OperatorResult:
        self.repair_note = ''
        mesh = edit_mesh(context)
        obj = context.object
        assert obj is not None
        start = monotonic()
        deadline = self.begin_attempt(context, start)
        acquisition: batch_input.Acquisition | None = None
        try:
            acquisition = batch_input.acquire(self, context)
            data = acquisition.state.mesh
            constraints = Constraints(data, acquisition.reflection_input(deadline), deadline)
            working = bmesh.from_edit_mesh(mesh)
            with native_call('reading the selected path'):
                native = data.native_regions(deadline)
            limit = ''
            if native is not None:
                # One Rust helper call finds the path (unless Adjust Last Operation retains
                # it), starts or clamps the Control Points and fits the path.
                guide = acquisition.retained_path_guide()
                def found(smoothed: NativeSmoothedPath) -> None:
                    assert acquisition is not None
                    if guide is None:
                        acquisition.retain_path_guide(
                            batch_selection.PathGuide(tuple(smoothed.chain), smoothed.boundary))
                    self.controls = smoothed.controls
                smoothing = native_smooth(
                    data, native, guide,
                    self.controls if self.properties.is_property_set('controls') else None,
                    self.surrounding_layers, self.even_spacing, constraints, deadline,
                    export_positions=False, found=found)
                smoothed, plan = smoothing.smoothed, smoothing.plan
                chain, boundary_input = tuple(smoothed.chain), smoothed.boundary
                limit = smoothed.limit
                closed = chain[0] == chain[-1]
            else:
                selected_path = acquisition.path_guide(deadline)
                chain, boundary_input = selected_path.chain, selected_path.boundary
                closed = chain[0] == chain[-1]
                if not self.properties.is_property_set('controls'):
                    self.controls = default_controls(len(chain), closed=closed)
                maximum = max_controls(len(chain), closed=closed)
                requested_controls = self.controls
                if requested_controls > maximum:
                    self.controls = maximum
                    limit = (f'This path supports at most {maximum} Control Points '
                             + f'(requested {requested_controls}).')
                elif closed and requested_controls in (1, 2):
                    self.controls = 3
                    limit = (f'This closed loop needs at least 3 Control Points '
                             + f'(requested {requested_controls}).')
                plan = smooth_path(
                    data, self.controls, self.surrounding_layers, deadline,
                    constraints=constraints, even_spacing=self.even_spacing, guide=chain,
                    routing=acquisition.path_routing(),
                    diffusion=acquisition.diffusion_input(), export_positions=False)
            verified_edges: list[int] | None = None
            if plan.native is not None:
                with native_call('checking the completed path', handle=constraints.refused):
                    seconds = None if plan.smoothing_limited else remaining_seconds(deadline)
                    checked = plan.native.checked(seconds)
                    verified_edges = checked.edges
                    plan.positions = {p.vertex: Vector(p.point) for p in checked.positions}
            else:
                if plan.smoothing_limited:
                    constraints = Constraints(data,constraints.maps,None)
                plan.positions = constraints.checked(plan.positions)
                crossings.refuse(data, plan.positions, set(),
                                 None if plan.smoothing_limited else deadline)
                images = [constraints.orbit(index).by_mask() for index in plan.path]
                paths = [tuple(image[mask] for image in images) for mask in images[0]]
                if any(acquisition.path_routing().stepped(list(path)) for path in paths):
                    raise CircleRetry('A mirrored path is missing a corresponding edge.')
            changed = ''
            if plan.controls is not None:
                reason = 'fit a stable curve' if plan.controls < self.controls else 'keep the curve valid'
                changed = (f'Used {plan.controls} Control Points to {reason}'
                           + ('.' if limit else f' (requested {self.controls}).'))
            self.adjustment_note = ' '.join(part for part in (limit, changed) if part)
            self.result_warning = plan.warning
            self.search_limited = plan.smoothing_limited
            self.repair_note = (
                ('Smoothed the selected patch boundary. ' if boundary_input else
                 'Smoothed the closed loop. ' if closed else
                 'Straightened the path between its endpoints. ' if not self.controls else
                 'Smoothed the path with its endpoints fixed. ')
                + plan.note).rstrip(' \t\r\n\v\f')
            if plan.controls is not None:
                self.controls = plan.controls
            working = bmesh.from_edit_mesh(mesh)
            working.verts.ensure_lookup_table()
            acquisition.close()
            self.publication_started = True
            self.result_coordinates = CoordinatePlan.from_positions(plan.positions)
            for index, co in plan.positions.items():
                working.verts[index].co = co
            # The live selection is still the captured input selection.
            deselect_rows(working, data.source.flags)
            working.select_history.clear()
            for index in plan.path:
                working.verts[index].select = True
            if verified_edges is not None:
                working.edges.ensure_lookup_table()
                for row in verified_edges:
                    working.edges[row].select = True
                selected_edges = set(verified_edges)
            else:
                working.edges.index_update()
                selected_edges: set[int] = set()
                for a, b in zip(plan.path, plan.path[1:]):
                    edge = working.edges.get((working.verts[a], working.verts[b]))
                    if edge is not None:
                        edge.select = True
                        selected_edges.add(edge.index)
            self.result_selection = SavedSelectionState(
                tuple(context.tool_settings.mesh_select_mode), frozenset(plan.path),
                frozenset(selected_edges), frozenset())
            working.normal_update()
            bmesh.update_edit_mesh(mesh, loop_triangles=True, destructive=False)
            return {'FINISHED'}
        except CalculationLimit as error:
            if self.publication_started:
                raise
            self.stop_at_limit(start, error)
            return {'FINISHED'}
        except RefusedInput as error:
            if self.publication_started:
                raise
            self.show_failure(context, error, str(error))
            return {'FINISHED'}
        except ValueError as error:
            if self.publication_started:
                raise
            self.show_failure(context, error, INTERNAL_ERROR + str(error))
            return {'FINISHED'}
        finally:
            if acquisition is not None:
                acquisition.close()
