"""Owned disk-region validation, source goals and complete construction/relaxation plans."""
from collections.abc import Callable, Iterable
from dataclasses import dataclass, replace
from contextvars import ContextVar
from contextlib import nullcontext
from types import MappingProxyType
from typing import Literal, NamedTuple, Never
from time import monotonic
import numpy as np
from mathutils import Vector
from mathutils.bvhtree import BVHTree
from mathutils.geometry import normal as polygon_normal
from .batch_data import MeshData, integer_list, frozen, placed
from .batch_topology import Subset
from .batch_face_steps import Plan as FacePlan
from .batch_constraints import Constraints
from .attributes import Donor
from .patch_application import Region
from .adaptive_topology import Patch, Point, Outside
from .candidate_symmetry import invariant, reflection_maps
from .geometry_core import PatchProblem, area as polygon_area, check_deadline, remaining_seconds
from .batch_arrays import Floats, Integers
from .symmetry import MIRROR_DISTANCE
from .symmetry import SymmetryMismatch
from .analysis_engine import (failure_details, NativeExpansion, NativeSearchBoundary, FlowMetrics,
                              NativeDiskInput, NativeGoalProjection, NativeSurfaceCoordinates,
                              NativeRegionContext, using_native, current_engine)
from .symmetric_regions import project_correspondence
from .surface import (MappedProjection, RetainedProjection, GoalShape, ProjectionStatus,
                      SurfaceGuide, DomeGuide, ProjectedCandidate)
from . import mesh_snapshot
from . import batch_outward
from . import batch_construction
from . import adaptive_grid
from . import density_layout
from . import grid_quality
from . import adaptive_input
from . import physical_relax
from . import batch_patch
from . import batch_trials as trials
from . import geometry
from . import fill_refinement
from . import batch_boundary
from . import source_repair
from . import batch_surface_coordinates as surface_coordinates
from . import batch_surface
from . import batch_surface_rows
from . import material_plan
from . import batch_area
from .surface import FULL_STRENGTH, FULL_REACH

type PatchInterior = Literal['RELAX', 'GRID', 'ADAPTIVE', 'CONCENTRIC', 'CONCENTRIC_GRID']
type Donors = Callable[[tuple[int, ...]], Donor]


class RowOptions(NamedTuple):
    """Surface-row request, in the order `prepare_disk` takes it; `labels` is empty for one material."""
    labels: tuple[int,...]
    factor: float | None
    spacing: int
    relax: bool


type DiskKey = tuple[object,tuple[int,...],frozenset[int],tuple[int,...],str,bool,
                     frozenset[int] | None,tuple[int,...],RowOptions | None,bool,bool | None]
trial_disks: ContextVar[dict[DiskKey,NativeDiskInput] | None] = ContextVar('density_trial_disks',default=None)


@dataclass(frozen=True)
class Request:
    """What one replacement or relaxation was asked to do.

    Planning never changes it: a resolved goal or a recovery trial derives a new request
    with `replace`. Per-attempt state (deadline, status, constraints, donors, positions)
    stays in separate arguments.
    """
    mode: PatchInterior
    goal: GoalShape = 'ORIGINAL'
    flat_fallback: bool = False
    allow_tris: bool = False
    finish_relax: bool = False
    guide: SurfaceGuide | None = None
    # Plan an Original Surface fill in working coordinates and place it on the surface,
    # instead of with surface rows: the disk chart of a surface that wraps, otherwise the
    # working plane. Both rank layouts by their physical cells on the source faces.
    planned: bool = False
    source_refinement: Literal['face_insets'] | None = None
    # The remaining fields are read only by `batch_rebuild`: surroundings and recovery.
    surrounding_layers: int = 0
    relax_boundary: bool = False
    tangent_surroundings: bool | None = None
    allow_boundary_adaptation: bool = False
    cleanse_border: bool = False

    material_slots: Integers | None = None
    material_maps: tuple[tuple[int,Integers],...] = ()

    def odd_density(self, status: ProjectionStatus, count: int) -> bool:
        """Whether this Density planner can fit a single triangle on an odd rim."""
        return bool(count%2 and self.allow_tris and status.inset_density
                    and status.density_factor is not None and self.goal=='ORIGINAL'
                    and self.guide is None)

    def fixed_border(self) -> bool:
        """Whether every trial keeps the selected border, so its quad bound holds."""
        return not self.cleanse_border and not self.allow_boundary_adaptation

    def mixed(self, faces: Iterable[int]) -> bool:
        """Whether material preservation applies and `faces` use more than one slot."""
        slots = self.material_slots
        if slots is None:
            return False
        values=(slots.item(f) for f in faces)
        first=next(values,None)
        return any(value!=first for value in values)

    def tangent(self) -> bool:
        """Whether surroundings follow the surface: the explicit choice, else a shaped goal."""
        if self.tangent_surroundings is not None:
            return self.tangent_surroundings
        return self.goal != 'FLAT'


@dataclass(frozen=True)
class Construction:
    layout: Patch | NativeExpansion
    relaxed: Patch | NativeExpansion | None = None
    mapped: bool = False


def exported(layout: Patch | NativeExpansion, boundary: int) -> Patch:
    if isinstance(layout, Patch):
        return layout
    return Patch.from_owned(boundary,layout)


def has_holes(data: MeshData, ring: tuple[int, ...], faces: set[int]) -> bool:
    context=data.native_regions()
    if context is not None:
        return context.goal_facts([(ring,faces)],None,False)[0]
    if not faces:
        return True
    data.index()
    edges: Integers
    edges, counts = np.unique(np.concatenate([data.face_edges(f) for f in sorted(faces)]),
                              return_counts=True)
    outer = {frozenset((a, b)) for a, b in zip(ring, ring[1:]+ring[:1])}
    return any(frozenset((data.source.edges.item(e, 0), data.source.edges.item(e, 1))) not in outer
               for e in integer_list(edges[np.equal(counts, 1)]))


def resolve_goal(data: MeshData, regions: list[tuple[tuple[int, ...], set[int]]],
                 mode: PatchInterior, goal_shape: GoalShape, flat_for_holes: bool,
                 deadline: float | None, status: ProjectionStatus) -> GoalShape:
    """Choose one shared surface goal and report the repair footprint before building."""
    check_deadline(deadline, 'choosing the surface goal')
    inspect_area = goal_shape == 'ORIGINAL' and (mode == 'RELAX' or
        flat_for_holes and mode not in ('CONCENTRIC', 'CONCENTRIC_GRID'))
    native=data.native_regions(deadline)
    missing=False
    zero_area: set[int] = set()  # Corner rows of zero-area source faces.
    if native is not None:
        with geometry.native_call('choosing the surface goal'):
            missing,zero_area,included,repaired=native.goal_facts(regions,
                remaining_seconds(deadline),inspect_area)
        status.empty_hole=any(not faces for _,faces in regions)
        # A count recorded before the faces were reselected for planning stands.
        if included or not status.included_faces:
            status.included_faces,status.repair_faces=included,repaired
    else:
        status.empty_hole = any(len(faces) == 0 for _, faces in regions)
        flags = data.source.flags
        selected_faces = set(integer_list(
            np.flatnonzero( flags['.select_poly'] & ~flags['.hide_poly']).astype(np.int32)))
        if len(selected_faces) > 0:
            repaired_faces = {f for _, faces in regions for f in faces}
            included = len(repaired_faces - selected_faces)
            if included or not status.included_faces:
                status.included_faces,status.repair_faces = included,len(repaired_faces)
    if native is None:
        missing = any(has_holes(data, ring, faces) for ring, faces in regions)
    if missing and mode == 'RELAX':
        raise geometry.CircleRetry('Relax Patch cannot fill missing faces. Use Topopatch '
                                  + 'to rebuild the patch across its holes.')
    # Goal Shape is shared by every component. Decide its fallback before building
    # any component so the result agrees with the setting shown on replay.
    if not missing and inspect_area:
        for _ring, region in (() if native is not None else regions):
            check_deadline(deadline, 'checking the original surface')
            faces = sorted(region)
            _, areas = batch_outward.PolygonTable(
                [data.corners(f) for f in faces],
                np.empty(0, dtype=np.int32)).face_geometry(data.source.positions)
            zero_area.update(v for f, area in zip(faces, areas.tolist(), strict=True)
                             if area == 0 for v in integer_list(data.corners(f)))
        if zero_area and mode == 'RELAX':
            # Relax keeps the faces, so it cannot replace them with a Flat goal.
            raise problem('Some original faces have zero area. These faces cannot guide the '
                + 'replacement surface. Show Problem Vertices selects their vertices. '
                + 'A replacement Interior with Goal Shape Flat can rebuild them while '
                + 'keeping the rim.', zero_area, None)
        if zero_area:
            goal_shape='FLAT'
            status.original_disabled=status.folded_source=True
    if missing and goal_shape == 'ORIGINAL':
        if not flat_for_holes:
            raise geometry.CircleRetry('Original Surface is unavailable inside the holes. '
                                      + 'Choose Flat or Dome to rebuild this patch.')
        goal_shape = 'FLAT'
        status.original_disabled = True
    if goal_shape == 'DOME' and any(len(faces) == 0 for _, faces in regions):
        if not flat_for_holes:
            raise geometry.CircleRetry('This rim surrounds an empty hole, so there is no '
                                      + 'original center height for Dome. Choose Flat to fill it.')
        goal_shape = 'FLAT'
        status.dome_disabled = True
    return goal_shape


def source_refusal(error: ValueError, source_ids: dict[int, int] | None, *,
                   mismatch: bool) -> geometry.CircleRetry:
    """An engine refusal over local rows, with its problem vertices as source IDs."""
    if mismatch and failure_details(error).symmetry_mismatch:
        return SymmetryMismatch(str(error))
    refused = batch_boundary.native_refusal(error)
    if isinstance(refused, PatchProblem) and source_ids is not None:
        refused.vertices = tuple(sorted({source_ids[v] for v in refused.vertices
                                         if source_ids.get(v, -1) >= 0}))
    return refused


def problem(message: str, vertices: set[int],
            source_ids: dict[int, int] | None) -> geometry.PatchProblem:
    return geometry.PatchProblem.from_indices(message, vertices if source_ids is None else
        {source_ids[v] for v in vertices if source_ids.get(v, -1) >= 0})


def check(data: MeshData, ring: tuple[int, ...], faces: set[int], normal: Vector, goal: GoalShape,
          positions: dict[int, Vector], source_ids: dict[int, int] | None,
          selected: set[int] | None) -> None:
    """Keep region intent, outside attachments and wires explicit in the owned input."""
    data.index()
    vertices = {v for f in faces for v in integer_list(data.corners(f))}
    interior = vertices-set(ring)
    chosen = all(data.source.flags['.select_poly'].item(f) if selected is None else f in selected
                 for f in faces)
    def co(v: int) -> Vector:
        return placed(data, v, positions)
    if faces and not chosen and all(
            (co(b)-co(a)).cross(sum((co(v) for v in integer_list(data.corners(f))), Vector())
                /len(data.corners(f))-co(a)).dot(normal) < 0
            for a, b in zip(ring, ring[1:]+ring[:1])
            for e in integer_list(data.vertex_edges.at(a))
            if b in (data.source.edges.item(e, 0), data.source.edges.item(e, 1))
            for f in integer_list(data.edge_faces.at(e)) if f in faces):
        raise geometry.CircleRetry('The detected faces lie outside the selected rim. The '
            + 'surrounding mesh was not replaced; select the intended patch faces.')
    if not faces and goal == 'DOME':
        raise geometry.CircleRetry('This rim surrounds an empty hole, so there is no original '
                                  + 'center height for Dome. Choose Flat to fill it.')
    attached = {
        v for v in interior if any( f not in faces for f in integer_list(data.vertex_faces.at(v)))}
    if attached:
        raise problem('Vertices inside this patch also connect to faces outside it. Removing '
            + 'them would tear the other surface. The connected faces need to be included in '
            + 'the repair or detached at those shared vertices.', attached, source_ids)
    wires = {v for v in interior if any(
        len(data.edge_faces.at(e)) == 0 for e in integer_list(data.vertex_edges.at(v)))}
    if wires:
        raise problem('Loose edges with no faces attach inside this patch. Replacing their '
            + 'attachment vertices would delete those edges too. Show Problem Vertices selects '
            + 'their attachment points so you can decide whether those edges should remain.',
            wires, source_ids)


def capture_relax(data: MeshData, ring: tuple[int, ...], faces: set[int], deadline: float | None,
                  masks: tuple[int, ...] = (), source_ids: dict[int, int] | None = None, *,
                  positions: dict[int, Vector] | None = None, protected: set[int] | None = None,
                  center: Vector | None = None, normal: Vector | None = None,
                  selected: set[int] | None = None, physical: bool = False) -> tuple[batch_patch.Relax, tuple[int, ...]]:
    geometry.check_deadline(deadline, 'relaxing the completed patch')
    data.index()
    vertices = {v for f in faces for v in integer_list(data.corners(f))}
    rows = ring+tuple(sorted(vertices-set(ring)))
    indices = {v: i for i, v in enumerate(rows)}
    proposed = positions or {}
    points = [placed(data, v, proposed) for v in rows]
    ids = tuple(v if source_ids is None else source_ids.get(v, -1) for v in rows)
    if center is None or normal is None:
        chosen = physical and all(data.source.flags['.select_poly'].item(f) if selected is None else f in selected
                     for f in faces)
        if chosen:
            center, normal = Vector(), Vector()
        else:
            center, normal = batch_patch.plane(points[:len(ring)], set(ids[:len(ring)]))
            if not physical:
                normal = batch_patch.facing(points[:len(ring)], normal, deadline, masks,
                                            set(ids[:len(ring)]))
    check(data, ring, faces, normal, 'ORIGINAL', proposed, source_ids, selected)
    source = data.source
    if protected is None:
        hidden = data.hidden_geometry
        protected = {v for v in vertices if hidden.item(v)}
    fixed = tuple(range(len(ring)))+tuple(indices[v] for v in protected-set(ring))
    fixed_set = set(fixed)
    movable = tuple(indices[v] for v in sorted(vertices) if indices[v] not in fixed_set
                    and not data.hidden.item(v) and not data.open_rim.item(v))
    moving = set(movable)
    captured = batch_patch.Relax(len(ring), tuple((p.x, p.y, p.z) for p in points),
        tuple(tuple(indices[v] for v in integer_list(data.corners(f))) for f in sorted(faces)),
        tuple(tuple(indices[n] for n in integer_list(data.neighbors(v)))
              if indices[v] in moving else () for v in rows), fixed, movable,
        tuple(source.flags['.hide_vert'].item(v) for v in rows),
        tuple(source.flags['.hide_poly'].item(f) for f in sorted(faces)), ids,
        (center.x, center.y, center.z), (normal.x, normal.y, normal.z))
    return captured, rows


def plan(data: MeshData, ring: tuple[int, ...], faces: set[int], request: Request,
         deadline: float | None, status: ProjectionStatus, capture: Donors | None = None, *,
         source_ids: dict[int, int] | None = None, masks: tuple[int, ...] = (),
         protected: set[int] | None = None, positions: dict[int, Vector] | None = None,
         selected: set[int] | None = None) -> Region:
    """Check the requested Flat rim or plan the region against its chosen surface."""
    def solve(goal: Request, stop: float | None) -> Region:
        return plan_goal(data, ring, faces, goal, stop, status, capture, source_ids=source_ids,
                         masks=masks, protected=protected, positions=positions, selected=selected)

    if request.goal != 'FLAT' or request.mode == 'RELAX' or request.guide is not None:
        return solve(request, deadline)
    overrides = positions or {}
    rim = [placed(data, v, overrides) for v in ring]
    ids = tuple(v if source_ids is None else source_ids[v] for v in ring)
    engine = current_engine() if using_native() else None
    if engine is not None:
        with geometry.native_call('checking the Flat border', retry=True):
            _, _, simple = engine.flat_frame(tuple((p.x,p.y,p.z) for p in rim), ids,
                                                       remaining_seconds(deadline))
    else:
        _, direction = batch_patch.plane(rim, set(ids))
        simple = geometry.polygon_failure(rim,direction,trials.area(rim),deadline) is None
    if not simple:
        raise geometry.PatchProblem.from_indices(
            'The fixed border crosses or collapses in its working plane. Flat needs a simple outline.',
            set(ids))
    return solve(request, deadline)


def plan_goal(data: MeshData, ring: tuple[int, ...], faces: set[int], request: Request,
              deadline: float | None, status: ProjectionStatus, capture: Donors | None,
              *, source_ids: dict[int,int] | None, masks: tuple[int,...], protected: set[int] | None,
              positions: dict[int,Vector] | None, selected: set[int] | None) -> Region:
    if status.inset_density:
        fine_end = status.measures_fine_end()
        status.inset_reference = batch_area.density_sizes(data, tuple(faces), {}, fine_end)
        status.inset_reference_scope = data.source, frozenset(faces), fine_end
        status.inset_relax = request.finish_relax
        status.relax_surface = None
        # Material domains relax before assembly so shared curve samples remain constrained.
        mixed = request.mixed(faces)
        if (faces and not mixed and request.finish_relax and request.goal=='ORIGINAL'
                and request.guide is None):
            polygons = [integer_list(data.corners(f)) for f in sorted(faces)]
            rows = sorted({v for polygon in polygons for v in polygon})
            ids = {v:i for i,v in enumerate(rows)}
            overrides = positions or {}
            points = tuple((p.x,p.y,p.z) for v in rows for p in (placed(data,v,overrides),))
            status.relax_surface = points,tuple(tuple(ids[v] for v in poly) for poly in polygons)
            request = replace(request,finish_relax=False)

    def attempt(concave_chart: bool | None, planar: list[bool] | None = None) -> Region:
        result = plan_region(data, ring, faces, request, deadline, status, capture,
                               source_ids=source_ids, masks=masks, protected=protected,
                               positions=positions, selected=selected,
                               concave_chart=concave_chart, planar=planar)
        if status.relax_surface is not None and result.layout is not None:
            try:
                scored = status.scored_relaxation
                if scored is not None and scored[0]==masks and scored[1]==result.layout:
                    result.relaxed = scored[2]
                else:
                    result.relaxed = physical_relax.relax(result.layout,masks,deadline,
                        source_surface=None if status.original_disabled else status.relax_surface)
            except BaseException:
                result.free()
                raise
        return result
    try:
        if not request.planned or request.goal!='ORIGINAL' or request.mode=='RELAX':
            return attempt(None)
        # A concave forward-facing border is laid out in its working plane first. The
        # convex chart keeps relaxation fold-free but discards the outline's corners,
        # stretching layouts mapped back through it (user decision, 2026-11-14), so it
        # serves such a border only when the plane refuses.
        planar = [False]
        before = status.snapshot()
        try:
            return attempt(False, planar)
        except geometry.CircleRetry:
            if not planar[0]:
                raise
        status.restore(before)
        return attempt(True)
    finally:
        status.relax_surface = None
        status.scored_relaxation = None


def require_fit(request: Request, faces: bool, mixed: bool, fitted: bool) -> None:
    """Refuse an ordinary Original Surface fill the 3D row planner produced nothing for.

    That planner owns those fills. A request it was never asked about is refused only
    when no other planner owns it: a supplied guide shapes its own fill, and Relax keeps
    the existing faces.
    """
    if (request.mode != 'RELAX' and request.guide is None and request.goal == 'ORIGINAL' and faces
            and not mixed and not fitted):
        raise geometry.CircleRetry('The 3D planner could not fit this Original Surface patch. Please report this as a bug.')


def owned_disk(data: MeshData, context: NativeRegionContext, ring: tuple[int, ...], faces: set[int],
               masks: tuple[int, ...], goal: GoalShape, boundary_quad: bool, selected: set[int] | None,
               seam_axes: tuple[int, ...], row_options: RowOptions | None, mixed: bool,
               charted: bool | None, inset: tuple[bool,int | None,bool,bool] | None,
               positions: dict[int, Vector], deadline: float | None,
               source_ids: dict[int, int] | None) -> NativeDiskInput:
    """The engine's prepared disk for one planning request, shared across Density trials."""
    engine = current_engine()
    assert engine is not None
    stage='preparing the selected faces and rim'
    try:
        cache = trial_disks.get() if not positions and inset is None else None
        key = None if cache is None else (context,ring,frozenset(faces),masks,goal,boundary_quad,
            None if selected is None else frozenset(selected),seam_axes,row_options,mixed,charted)
        owned = None if cache is None or key is None else cache.get(key)
        if owned is not None:
            return owned
        if row_options is not None and not mixed and not positions:
            source_key=(context,ring,frozenset(faces),masks,boundary_quad,
                        None if selected is None else frozenset(selected),seam_axes)
            base=data.row_sources.get(source_key)
            if base is None:
                base=context.prepare_disk(ring,faces,[],masks,goal,boundary_quad,selected,
                    remaining_seconds(deadline),False,seam_axes,defer_rows=True)
                if len(data.row_sources)>=8:
                    del data.row_sources[next(iter(data.row_sources))]
                data.row_sources[source_key]=base
            stage='generating and checking 3D surface rows'
            owned=base.fit_surface_rows(row_options.labels,masks,seam_axes,
                (row_options.factor,row_options.spacing,row_options.relax),remaining_seconds(deadline))
        else:
            if inset is not None:
                stage='preparing and fitting inset rings on the source'
            elif row_options is not None:
                stage='preparing and fitting surface rows'
            owned = context.prepare_disk(ring,faces,[(v,(p.x,p.y,p.z)) for v,p in positions.items()],
                masks,goal,boundary_quad,selected,remaining_seconds(deadline),False,seam_axes,row_options,mixed,inset,
                charted=charted)
        if cache is not None and key is not None:
            cache[key] = owned
        return owned
    except TimeoutError as error:
        raise geometry.CalculationLimit(stage) from error
    except engine.SolveError as error:
        raise source_refusal(error, source_ids, mismatch=False) from error


def plan_region(data: MeshData, ring: tuple[int, ...], faces: set[int], request: Request,
                    deadline: float | None, status: ProjectionStatus,
                    capture: Donors | None = None, *, source_ids: dict[int, int] | None = None,
                    masks: tuple[int, ...] = (), protected: set[int] | None = None,
                    positions: dict[int, Vector] | None = None, selected: set[int] | None = None,
                    concave_chart: bool | None = None, planar: list[bool] | None = None) -> Region:
    """Plan one region.

    `concave_chart` selects planning in working coordinates (`Request.planned`): `False`
    charts only a surface that wraps, `True` also a concave forward-facing border, and
    `planar[0]` then reports such a border that stayed planar.
    """
    geometry.check_deadline(deadline, 'planning the patch')
    mode, goal, guide = request.mode, request.goal, request.guide
    strength, projection_factor = FULL_STRENGTH, FULL_REACH
    flat_fallback, allow_tris, finish_relax = (
        request.flat_fallback, request.allow_tris, request.finish_relax)
    if goal=='ORIGINAL' and len(ring)%2 and not allow_tris and mode in ('ADAPTIVE','GRID','CONCENTRIC_GRID'):
        if mode=='ADAPTIVE':
            adaptive_grid.require_even(len(ring))
        batch_construction.require_grid_parity(len(ring),False)
    positions = positions or {}
    # Only generated faces must stay off the mirror planes; Relax keeps existing topology.
    seam_axes = () if mode == 'RELAX' else status.seam_axes
    if seam_axes:
        rim = [placed(data,v,positions) for v in ring]
        if any(min(a[axis],b[axis]) < -MIRROR_DISTANCE and max(a[axis],b[axis]) > MIRROR_DISTANCE
               for a,b in zip(rim,rim[1:]+rim[:1]) for axis in seam_axes):
            error = geometry.CircleRetry('A fixed rim edge crosses the mirror plane.',
                                         reasons=geometry.Reason.SEAM_CROSSING)
            advise_seam(error)
            raise error
    border_ids = tuple(v if source_ids is None else source_ids[v] for v in ring)
    boundary_quad = (goal == 'ORIGINAL' and mode in ('GRID', 'ADAPTIVE') and guide is None
                     and len(ring) == 4 and bool(faces)
                     and status.density_factor is None)
    mixed = request.mixed(faces)
    # A material parent plans each of its domains, so only they take the working chart.
    charted = None if mixed or goal!='ORIGINAL' else concave_chart
    planned = charted is not None
    inset = ((mode=='CONCENTRIC_GRID',status.loops if status.loops>=0 else None,finish_relax,allow_tris)
             if goal=='ORIGINAL' and faces and not mixed and guide is None
             and mode in ('CONCENTRIC','CONCENTRIC_GRID') else None)
    if (mode=='GRID' and goal=='ORIGINAL' and faces and not mixed and guide is None and not boundary_quad
            and not protected and not planned):
        inset=(True,0,finish_relax,allow_tris)
    row_options: RowOptions | None = None
    fitted: tuple[Patch,tuple[int,...] | None] | None = None
    if request.source_refinement is not None:
        if status.density_factor is None or goal!='ORIGINAL':
            raise geometry.CircleRetry('Source refinement needs an Original Surface Density request.')
        prepared = data.updated({v:(p.x,p.y,p.z) for v,p in positions.items()}) if positions else data
        refine = batch_surface_rows.face_insets
        fitted = refine(
            prepared,ring,faces,status.density_search_target(status.density_factor),
            masks,seam_axes,finish_relax,deadline),None
    inset_loops: int | None = None
    density_wanted: float | None = None
    if request.odd_density(status,len(ring)) and faces and not mixed and not planned:
        assert status.density_factor is not None
        density_wanted=len(faces)*status.density_search_target(status.density_factor)
    if (goal=='ORIGINAL' and mode=='ADAPTIVE' and guide is None and faces and not planned
            and len(ring)%2==0 and capture is not None and not protected
            and request.source_refinement is None):
        slots=request.material_slots
        labels=() if slots is None else tuple(slots.item(f) for f in sorted(faces))
        factor=None if status.density_factor is None else status.density_search_target(status.density_factor)
        row_options=RowOptions(labels,factor,
                     max(1,status.coarse_spacing),
                     finish_relax or status.relax_surface is not None)
    if mode=='RELAX' and guide is None and faces and goal=='ORIGINAL':
        context=data.native_regions(deadline)
        if context is not None and not masks and protected is None and selected is None:
            with geometry.native_call('smoothing the original faces',retry=True):
                finished=context.relax_regions([(ring,faces)],[(v,(p.x,p.y,p.z)) for v,p in positions.items()],
                                               None,goal,None,remaining_seconds(deadline))
            moved_points=dict(finished.positions())
        else:
            captured, rows = capture_relax(data,ring,faces,deadline,masks,source_ids,positions=positions,
                                           protected=protected,selected=selected,physical=True)
            moved_points={rows[i]:(p.x,p.y,p.z) for i,p in captured.smooth(deadline,masks).items()}
        status.projection_started=True
        return Region(ring,tuple(sorted(faces)),(),(),(),moved_points)
    direct: Patch | None = None
    context = data.native_regions(deadline)
    owned = None
    donor_vertices: list[int]
    if context is not None:
        owned = owned_disk(data,context,ring,faces,masks,goal,boundary_quad,selected,seam_axes,
                           row_options,mixed,charted,inset,positions,deadline,source_ids)
        frame = owned.frame()
        center, normal = Vector(frame[0]), Vector(frame[1])
        boundary = ({} if mode!='RELAX' and guide is None else
                    dict(zip(ring,(Vector(p) for p in owned.boundary()),strict=True)))
        record,donor_rows,donor_vertices = owned.source_record()
        _,removed,inside,members,count_rows = record
        vertices,interior,barriers = set(members),set(inside),{e for e,_ in count_rows}
        edges,counts,donors = set(removed)|barriers,tuple(count_rows),tuple(donor_rows)
        accepted = owned.direct()
        if accepted is not None:
            direct = exported(accepted,len(ring))
        if (row_options is not None or inset is not None) and (rows:=owned.prepared_rows()) is not None:
            fitted=exported(rows[0],len(ring)),tuple(rows[1]) if row_options and row_options.labels else None
            inset_loops=owned.fitted_loops()
        if density_wanted is not None:
            with geometry.native_call('fitting Density inside an odd rim',retry=True):
                rows_fit,limited=owned.fit_odd_density(masks,seam_axes,density_wanted,
                    finish_relax or status.relax_surface is not None,remaining_seconds(deadline))
            status.search_limited |= limited
            fitted=exported(rows_fit,len(ring)),None
        require_fit(request,bool(faces),mixed,fitted is not None or direct is not None or planned)
        retained = owned.chart()
        if planar is not None:
            planar[0] = owned.planar_concave()
        coordinates = (None if retained is None else surface_coordinates.prepare(data,ring,faces,
            normal,deadline,masks,strength=strength,retained=retained,seam_axes=seam_axes))
    else:
        data.index()
        boundary = {v: placed(data, v, positions).copy() for v in ring}
        try:
            if (inset or request.source_refinement is not None) and all(
                    data.source.flags['.select_poly'].item(f) if selected is None else f in selected
                    for f in faces):
                center, normal = Vector(), Vector()
            else:
                center, normal = batch_patch.plane(list(boundary.values()), set(border_ids))
        except geometry.PatchProblem as error:
            error.vertices = border_ids
            raise
        if faces and goal == 'ORIGINAL':
            check(data, ring, faces, normal, goal, positions, source_ids, selected)
        if boundary_quad:
            # Every output position is fixed by the rim, so no source chart is needed.
            direct = batch_patch.checked(Patch(4, tuple((p.x, p.y, p.z)
                for p in boundary.values()), ((0, 1, 2, 3),)), normal, deadline)
            if direct is not None and (not preserves_seam(direct, seam_axes)
                    or not invariant(direct, masks, MIRROR_DISTANCE, deadline)):
                direct = None
        if inset is not None:
            grid, loops, smooth, tris = inset
            prepared=data.updated({v:(p.x,p.y,p.z) for v,p in positions.items()}) if positions else data
            inset_layout,inset_loops=batch_surface_rows.manual_inset(prepared,ring,faces,grid,
                -1 if loops is None else loops,masks,seam_axes,smooth,deadline,tris)
            fitted=inset_layout,None
        if density_wanted is not None:
            prepared=data.updated({v:(p.x,p.y,p.z) for v,p in positions.items()}) if positions else data
            odd,_,limited=batch_surface_rows.odd_inset(prepared,ring,faces,-1,masks,seam_axes,
                finish_relax or status.relax_surface is not None,deadline,density_wanted)
            status.search_limited |= limited
            fitted=odd,None
        if row_options is not None and direct is None:
            labels,density,spacing,smooth=row_options
            moved={v:(p.x,p.y,p.z) for v,p in positions.items() if data.point(v)!=p}
            prepared=data.updated(moved) if moved else data
            rows_py=batch_surface_rows.build(prepared,ring,faces,center,normal,list(labels),
                                             masks,seam_axes,density,spacing,smooth,deadline)
            if rows_py is not None:
                fitted=rows_py[0],rows_py[1] if labels else None
        coordinates = (surface_coordinates.prepare(data, ring, faces, normal, deadline, masks,
                                                   positions=positions, strength=strength,
                                                   concave_chart=charted, seam_axes=seam_axes)
                       if charted is not None and faces and direct is None else None)
        if planar is not None:
            # Test the normal the chart decision used, before facing may tilt it.
            planar[0] = bool(coordinates is None and charted is False and faces and direct is None
                             and surface_coordinates.concave_border(
                                 [placed(data, v, positions) for v in ring], normal))
        require_fit(request,bool(faces),mixed,fitted is not None or direct is not None or planned)
        if not mixed and coordinates is None and fitted is None:
            normal = batch_patch.facing(list(boundary.values()), normal, deadline, masks,
                                        set(border_ids))
        check(data, ring, faces, normal, goal, positions, source_ids, selected)
        vertices = {v for f in faces for v in integer_list(data.corners(f))}
        interior = vertices-set(ring)
        edges = {e for f in faces for e in integer_list(data.face_edges(f))}
        barriers = {e for a, b in zip(ring, ring[1:]+ring[:1])
                    for e in integer_list(data.vertex_edges.at(a))
                    if b in (data.source.edges.item(e, 0), data.source.edges.item(e, 1))}
        counts = tuple((e, 1+sum(f not in faces for f in integer_list(data.edge_faces.at(e))))
                       for e in barriers)
        donors = tuple(sorted(faces if faces else
            {f for e in barriers for f in integer_list(data.edge_faces.at(e))}))
        donor_vertices = sorted({v for f in donors for v in integer_list(data.corners(f))})
    if mode != 'RELAX' and capture is None:
        raise ValueError('Replacement planning requires a donor input callback')
    retained_construction = owned is not None and mode != 'RELAX' and guide is None
    source = (capture(donors) if mode != 'RELAX' and capture is not None
              and direct is None and not retained_construction else None)
    result = Region(ring, tuple(sorted(faces)), tuple(sorted(edges-barriers)),
                    tuple(sorted(interior)), counts, {}, donor=source)
    try:
        if source is not None and positions:
            source.reposition(donor_vertices, positions)
        slots = request.material_slots
        if fitted is not None:
            assert capture is not None
            result.layout,result.materials=fitted
            if source is None:
                # Prepared rim positions move the donor as they do on the other routes.
                result.donor=capture(donors)
                if positions:
                    result.donor.reposition(donor_vertices,positions)
            else:
                result.donor=source
            status.projection_started=True
            status.relax_surface=None
            if mode=='GRID' and status.coarse_spacing==0:
                status.coarse_used.append(0)
            elif mode in ('CONCENTRIC','CONCENTRIC_GRID') and inset_loops is not None:
                # Automatic Loops reports the count it settled on.
                status.fitted_loops=inset_loops
            if row_options is not None and row_options.factor is None:
                status.coarse_used.append(row_options.spacing)
            return result
        if mixed and slots is not None:
            assert capture is not None
            plan_material(data,ring,faces,request,deadline,status,capture,result,masks,positions,selected,owned,slots)
            if result.donor is None:
                result.donor = capture(donors)
            return result
        if direct is not None:
            result.layout = direct
            assert capture is not None
            result.donor = capture(donors)
            if positions:
                result.donor.reposition(donor_vertices, positions)
            return result
        if owned is not None and mode!='RELAX' and guide is None:
            engine=current_engine()
            assert engine is not None
            with geometry.native_call('constructing the patch', refusal=lambda error: source_refusal(
                                error, source_ids, mismatch=True)):
                completed = construct_disk(owned,data,result,request,deadline,status,masks,protected,
                    coordinates,border_ids,positions)
            assert capture is not None
            completed.donor = capture(donors)
            if positions:
                completed.donor.reposition(donor_vertices, positions)
            return completed
        if coordinates is not None:
            flat = ({} if coordinates.chart is not None else
                    {v: Vector(p) for v, p in coordinates.positions.items()})
            goal_guide = None
        elif owned is not None and guide is None:
            engine = current_engine()
            assert engine is not None
            with geometry.native_call('preparing the source goal', refusal=lambda error: source_refusal(
                                error, source_ids, mismatch=False)):
                owned_goal = owned.goal(goal,projection_factor,
                    flat_fallback and mode!='RELAX',remaining_seconds(deadline))
            flat = dict(zip(ring,(Vector(p) for p in owned_goal.flat()),strict=True))
            if owned_goal.folded:
                status.original_disabled = status.folded_source = True
            projector,dome = owned_goal.surface(),owned_goal.dome()
            goal_guide = None
            if projector is not None:
                goal_boundary = tuple(flat.values())
                def legacy_goal() -> tuple[BVHTree,batch_surface.Fallback,float]:
                    fallback = data.updated({v:(p.x,p.y,p.z) for v,p in positions.items()}).source
                    return batch_surface.capture(fallback.positions,fallback.face_offsets,
                        fallback.corner_vertices,fallback.flags['.hide_vert'],fallback.flags['.hide_poly'],
                        np.array(donors,dtype=np.int32),list(goal_boundary),projection_factor,normal,True)
                goal_guide = SurfaceGuide.from_owned(projector,normal,legacy_goal)
            elif dome is not None:
                parameters = owned_goal.parameters()
                assert parameters is not None
                goal_guide = DomeGuide.from_owned(dome,parameters)
        elif guide is None:
            if source is None:
                mesh = data.source
                subset = Subset.capture(len(mesh.positions), len(mesh.edges), mesh.face_offsets,
                                        mesh.corner_vertices, mesh.corner_edges,
                                        np.array(donors, dtype=np.int32))
                points = mesh.positions[subset.vertices].copy()
                for i, v in enumerate(integer_list(subset.vertices)):
                    if v in positions:
                        points[i] = positions[v].x, positions[v].y, positions[v].z
                flags = {name: frozen(values[subset.vertices if name.endswith('_vert') else
                    subset.edges if name.endswith('_edge') else subset.faces])
                    for name, values in mesh.flags.items()}
                geometry_input = replace(
                    mesh, positions=frozen(points),
                    edges=frozen(subset.vertex_map[mesh.edges[subset.edges]]),
                    face_offsets=frozen(np.append(subset.starts, np.int32(len(subset.corners)))),
                    corner_vertices=frozen(subset.vertex_map[mesh.corner_vertices[subset.corners]]),
                    corner_edges=frozen(subset.edge_map[mesh.corner_edges[subset.corners]]),
                    flags=MappingProxyType(flags),
                    uv=tuple( frozen(uv[subset.corners]) for uv in mesh.uv))
            else:
                geometry_input = source.geometry()
            flat, goal_guide = capture_goal(
                geometry_input, donors if source is None else source.face_ids,
                {f: set(integer_list(data.corners(f))) for f in faces}, boundary, center, normal,
                goal, projection_factor, flat_fallback and mode != 'RELAX', status, lambda message,
                rows: problem(message, rows, source_ids))
        else:
            flat = {v: p-normal*(p-center).dot(normal) for v, p in boundary.items()}
            goal_guide = guide
        if mode != 'RELAX':
            status.surface_spacing = isinstance(goal_guide, SurfaceGuide)
            if coordinates is not None:
                owned_project = coordinates.project_owned
                preview = coordinates.preview
                status.candidate_projection = MappedProjection(
                    lambda patch: coordinates.project(patch, deadline),
                    None if owned_project is None else
                    lambda candidate: owned_project(candidate, deadline),
                    None if preview is None else lambda patch: preview(patch,deadline),
                    coordinates.chart,strength,coordinates.pullback,coordinates.metric,
                    coordinates.keys)
            elif (goal_guide is None and not protected
                    and all(flat[v] == p for v,p in boundary.items())):
                # The prepared rim is already the fixed result rim. With no guide,
                # projection would only rebuild identical coordinates and revalidate them.
                status.candidate_projection = None
            else:
                status.candidate_projection = candidate_projection(
                    goal_guide, strength, tuple((p.x, p.y, p.z) for p in boundary.values()), masks,
                    deadline,
                    flat_normal=normal)
        if protected is not None and coordinates is None:
            boundary.update((v, placed(data, v, positions).copy()) for v in protected)
            flat.update((v, placed(data, v, positions)
                -normal*(placed(data, v, positions)-center).dot(normal)) for v in protected)
        if mode == 'RELAX':
            if owned is not None and (not isinstance(goal_guide,SurfaceGuide) or
                                      goal_guide.native is not None):
                engine = current_engine()
                assert engine is not None
                with geometry.native_call('relaxing the patch', refusal=lambda error: source_refusal(
                                        error, source_ids, mismatch=True)):
                    completed = owned.relax(goal_guide.native if isinstance(goal_guide,SurfaceGuide)
                        else None,goal_guide.native_for(deadline) if isinstance(goal_guide,DomeGuide)
                        else None,masks,protected,remaining_seconds(deadline))
                result.coordinates = dict(completed.positions())
                status.missed += completed.missed
                status.outside += completed.outside
                status.projection_started = completed.started
                return result
            captured, rows = capture_relax(data, ring, faces, deadline, masks, source_ids,
                                           positions=positions, protected=protected, center=center,
                                           normal=normal, selected=selected)
            if goal=='ORIGINAL':
                projected = captured.smooth(deadline,masks)
                status.projection_started = (isinstance(goal_guide,SurfaceGuide)
                                             and goal_guide.distance>0)
            elif coordinates is not None:
                shaped = coordinates.smooth(captured.faces, captured.fixed, deadline)
                if shaped is None:
                    raise geometry.CircleRetry(
                        'The relaxed surface contains crossed or collapsed faces.')
                projected = {i: Vector(p) for i, p in enumerate(shaped.points)}
            else:
                projected = captured.project(goal_guide, strength, status, deadline, masks)
            result.coordinates = {rows[i]: (p.x, p.y, p.z) for i, p in projected.items()}
            return result
        density = None
        if (status.density_factor is not None and
                (owned.all_quads() if owned is not None else
                 all(len(data.corners(f)) == 4 for f in faces))):
            if owned is not None:
                density = owned.density_source({v:(p.x,p.y,p.z) for v,p in flat.items()},
                                               remaining_seconds(deadline))
            else:
                rows = list(ring)+sorted(interior)
                indices = {v: i for i, v in enumerate(rows)}
                density = Patch(len(ring), tuple(
                    (p.x, p.y, p.z) for v in rows
                    for p in (flat[v] if v in flat else placed(data, v, positions),)),
                    tuple(tuple(indices[v] for v in integer_list(data.corners(f)))
                          for f in sorted(faces)))
        graph_positions = {v:(p.x,p.y,p.z) for v,p in (positions|flat).items()}
        graph = (adaptive_input.Graph.from_disk(owned,graph_positions,deadline) if owned is not None
                 else adaptive_input.Graph.from_data(data,ring,deadline).prepared(
                    len(ring),faces,edges-barriers,interior,graph_positions,
                    None if coordinates is None else coordinates.chart))
        working_boundary = (coordinates.rim(ring)
                            if coordinates is not None else
                            tuple((boundary[v].x, boundary[v].y, boundary[v].z) for v in ring))
        rate = None if coordinates is None else coordinates.rate
        constructed = construct(
            graph, border_ids, len(faces), mode, working_boundary,
            Vector((0., 0., 1.)) if coordinates is not None else normal, goal_guide, strength,
            deadline, status, coordinates.masks if coordinates is not None else masks, allow_tris,
            finish_relax and coordinates is None, density,
            rate=None if rate is None else lambda patch: rate(patch,deadline),
            metric=None if coordinates is None or coordinates.metric is None else
            grid_quality.Metric(coordinates.metric, coordinates.chart, strength,
                                coordinates.keys),
            accept=None if coordinates is None else
            lambda patch: coordinates.valid(patch, deadline),
            owned_accept=coordinates is not None and coordinates.chart is not None,
            low_quad_count=mode=='CONCENTRIC_GRID' and 0 < len(faces) <= len(ring)
                and (owned.all_quads() if owned is not None else
                     all(len(data.corners(f)) == 4 for f in faces)))
        if isinstance(constructed.layout, Patch):
            result.layout = constructed.layout
        result.relaxed = (None if constructed.relaxed is None else
                          exported(constructed.relaxed, len(ring)))
        if coordinates is not None and not constructed.mapped:
            if result.layout is None:
                raise ValueError('An unmapped construction lost its patch')
            def mapped(patch: Patch) -> Patch:
                stop = completion_deadline(mode, deadline)
                shaped = coordinates.project(patch, stop)
                if shaped is None:
                    raise geometry.CircleRetry(
                        'The generated surface contains crossed or collapsed faces.')
                return shaped
            result.layout = mapped(result.layout)
        if coordinates is not None and finish_relax:
            stop = completion_deadline(mode, deadline)
            supported = False
            if not isinstance(constructed.layout, Patch) and constructed.mapped:
                with geometry.native_call('relaxing the completed surface', failure=True):
                    supported, relaxed = relax_owned(constructed.layout, masks, stop)
                if supported:
                    if relaxed is None:
                        raise geometry.CircleRetry('The completed-surface relaxation folded a face.')
                    result.relaxed = exported(relaxed, len(ring))
            if not supported:
                if result.layout is None:
                    result.layout = exported(constructed.layout, len(ring))
                result.relaxed = physical_relax.relax(result.layout, masks, stop)
        if result.layout is None:
            result.layout = exported(constructed.layout, len(ring))
        if coordinates is not None:
            status.projection_started = True
        return result
    except BaseException:
        result.free()
        raise


def plan_material(data: MeshData, ring: tuple[int,...], faces: set[int], request: Request,
                  deadline: float | None, status: ProjectionStatus, capture: Donors,
                  result: Region, masks: tuple[int,...], positions: dict[int,Vector],
                  selected: set[int] | None, owned: NativeDiskInput | None, slots: Integers) -> None:
    guide, mode, finish_relax = request.guide,request.mode,request.finish_relax
    allow_tris=request.allow_tris
    if request.goal!='ORIGINAL' or positions or guide is not None or request.relax_boundary:
        raise geometry.CircleRetry('This material-preserving fill needs an unmoved Original Surface rim.')
    assert capture is not None
    levels: dict[int,tuple[int,...]] = {}
    domain_report = material_plan.DomainReport(levels)
    density = status.density_factor
    scan = status.density_scan
    joint_relax = finish_relax and mode in ('ADAPTIVE','GRID') and density is None
    total_area: float | None = None
    def area(members: set[int], stop: float | None) -> float:
        result = 0.
        for f in sorted(members):
            geometry.check_deadline(stop,'measuring material areas')
            result += polygon_area([data.point(v) for v in integer_list(data.corners(f))])
        return result
    def build_material_part(border: tuple[int,...], members: set[int], stop: float | None,
                            part_masks: tuple[int,...],whole: bool = False,
                            multiring: bool = False) -> Patch:
        part = replace(request,material_slots=None,finish_relax=finish_relax and not joint_relax)
        wanted = None if density is None else len(members)*status.density_search_target(density)
        if multiring and wanted is not None:
            nonlocal total_area
            if total_area is None:
                total_area = area(faces,stop)
            if total_area>0.:
                wanted *= area(members,stop)*len(faces)/(total_area*len(members))
        def connected(current: Patch | None) -> Patch | None:
            if wanted is None or (not multiring and (whole or not status.inset_density
                    or scan or wanted<=len(members))):
                return None
            miss = abs(len(members)-wanted) if current is None else abs(len(current.faces)-wanted)
            if miss<=.5 or any(len(data.corners(f)) not in ((3,4) if allow_tris else (4,))
                               for f in members):
                return None
            now = monotonic()
            cutoff = stop if stop is None or multiring else now+max(0.,stop-now)*.25
            try:
                rows = batch_surface_rows.refine_source_rows(data,border,members,[],part_masks,
                    status.seam_axes,part.finish_relax,wanted,cutoff)
                if rows is not None and abs(len(rows[0].faces)-wanted)<miss and (
                        multiring or source_repair.layout_clear(data,border,members,rows[0],cutoff)):
                    return rows[0]
            except geometry.CalculationLimit:
                if multiring:
                    raise
                # The layout kept without these rows is a time-limited result.
                domain_report.limited = True
            return None
        if multiring:
            rows = connected(None)
            if rows is None:
                raise geometry.CircleRetry('No connected rows fit the material region.')
            return rows
        def fit(planned: bool) -> tuple[Region,ProjectionStatus]:
            state = status.snapshot()
            state.coarse_used.clear()
            # A reduction trial settles the count only after the pieces join.
            reductions = wanted is not None and wanted<len(members)
            with fill_refinement.scope(False) if reductions else nullcontext():
                return plan(data,border,members,replace(part,planned=planned),stop,state,capture,
                            selected=selected,masks=part_masks),state
        # Planning in working coordinates ranks whole layouts by their physical cells and
        # answers well before surface rows, which cover a part that planning refuses.
        try:
            if mode=='ADAPTIVE':
                try:
                    record,substatus = fit(True)
                except geometry.CircleRetry:
                    record,substatus = fit(False)
            else:
                record,substatus = fit(False)
        except geometry.CircleRetry:
            if (rows:=connected(None)) is not None:
                return rows
            raise
        try:
            built = record.relaxed or record.layout
            assert built is not None
            domain_report.limited |= substatus.search_limited
            if (rows:=connected(built)) is not None:
                return rows
            if substatus.coarse_used:
                levels[-1 if whole else min(members)] = tuple(substatus.coarse_used)
            return built
        finally:
            record.free()
    ordered = sorted(faces)
    labels = [slots.item(f) for f in ordered]
    if (owned is not None and mode=='ADAPTIVE'
            and (density is None or status.inset_density)):
        # The engine fits every domain and the whole disk, assembles and ranks them.
        result.layout,result.materials,limited,(fitted_levels,replaced,first_level) = material_plan.native_contest(
            owned,ring,labels,masks,request.material_maps,selected,status,
            finish_relax and not joint_relax,joint_relax,allow_tris,density,scan,deadline)
    else:
        result.layout,result.materials,used,limited = material_plan.joined(data,ring,ordered,labels,
            lambda border,members,part_masks,multiring: build_material_part(
                border,members,deadline,part_masks,multiring=multiring),deadline,
            whole=(lambda stop:build_material_part(ring,faces,stop,masks,True)) if mode in ('ADAPTIVE','GRID') else None,
            allow_tris=allow_tris or mode=="CONCENTRIC",masks=masks,maps=request.material_maps,
            density=density,scan=scan,relax=joint_relax,axes=status.seam_axes,
            require_all=mode in ("CONCENTRIC","CONCENTRIC_GRID"),
            publish_fill=mode=='ADAPTIVE' and density is None)
        fitted_levels = tuple(level for key in used for level in levels.get(key,()))
        replaced = bool(used)
        first_level = next(iter(levels.values()))[0] if levels else None
    status.search_limited |= limited or domain_report.limited
    apply_material_use(status,fitted_levels,replaced,first_level,mode)


def apply_material_use(status: ProjectionStatus, fitted_levels: tuple[int,...], replaced: bool,
                       first_level: int | None, mode: PatchInterior) -> None:
    """Report the coarseness a mixed-material fill used, or that it kept its source."""
    status.coarse_used.extend(fitted_levels)
    if not replaced and status.density_factor is None and mode in ('ADAPTIVE','GRID'):
        status.material_coarse_retained = True
        if first_level is not None and status.coarse_auto and status.coarse_start is None:
            status.coarse_start = first_level
    status.coarse_fallback |= any(level!=status.coarse_spacing for level in status.coarse_used)


def construct_disk(owned: NativeDiskInput, data: MeshData, result: Region, request: Request,
                   deadline: float | None, status: ProjectionStatus,
                   masks: tuple[int,...], protected: set[int] | None,
                   coordinates: surface_coordinates.Coordinates | None,
                   border_ids: tuple[int,...], positions: dict[int,Vector]) -> Region:
    """Keep disk coordinates in their owner until a general consumer or publication needs them."""
    mode, goal, strength, factor = (
        request.mode, request.goal, FULL_STRENGTH, FULL_REACH)
    allow_tris, finish_relax, flat_fallback = (
        request.allow_tris, request.finish_relax, request.flat_fallback)
    normal=Vector(owned.frame()[1])
    goal_owner=None
    guide:SurfaceGuide | None=None
    completion:NativeGoalProjection | None=None
    if coordinates is not None:
        project=coordinates.project_owned
        preview=coordinates.preview
        status.candidate_projection=MappedProjection(lambda patch:coordinates.project(patch,deadline),
            None if project is None else lambda candidate:project(candidate,deadline),
            None if preview is None else lambda patch:preview(patch,deadline),
            coordinates.chart,strength,coordinates.pullback,coordinates.metric,None)
    else:
        goal_owner=owned.goal(goal,factor,flat_fallback,remaining_seconds(deadline))
        if goal_owner.folded:
            status.original_disabled=status.folded_source=True
        native_surface=goal_owner.surface()
        if native_surface is not None:
            def fallback_surface()->tuple[BVHTree,batch_surface.Fallback,float]:
                source=data.updated({v:(p.x,p.y,p.z) for v,p in positions.items()}).source
                return batch_surface.capture(source.positions,source.face_offsets,
                    source.corner_vertices,source.flags['.hide_vert'],source.flags['.hide_poly'],
                    np.array(result.faces,dtype=np.int32),[Vector(p) for p in goal_owner.flat()],factor,normal,True)
            guide=SurfaceGuide.from_owned(native_surface,normal,fallback_surface)
        completion=owned.projection(goal_owner,strength,masks,False)
        def general(patch:Patch)->ProjectedCandidate:
            general_guide:SurfaceGuide | DomeGuide | None=guide
            dome=goal_owner.dome()
            if dome is not None:
                parameters=goal_owner.parameters()
                assert parameters is not None
                general_guide=DomeGuide.from_owned(dome,parameters)
            return candidate_projection(general_guide,strength,
                tuple((p[0],p[1],p[2]) for p in owned.boundary()),masks,deadline,
                flat_normal=normal)(patch)
        def project_owned(candidate:NativeExpansion)->tuple[NativeExpansion,int] | None:
            assert completion is not None
            return completion.project(candidate,remaining_seconds(deadline))
        def polish(candidate:NativeExpansion,outside:Outside | NativeSearchBoundary,seconds:float | None
                   )->tuple[NativeExpansion,tuple[FlowMetrics,tuple[float,float,float]],int,int] | None:
            assert completion is not None
            if not isinstance(outside,Outside):
                return completion.polish(candidate,outside,seconds)
            projection=candidate_projection(guide,strength,tuple((p[0],p[1],p[2]) for p in owned.boundary()),masks,deadline)
            assert isinstance(projection,RetainedProjection) and projection.polish is not None
            return projection.polish(candidate,outside,seconds)
        # The seam rule needs a goal to carry it, so a mirrored fill always projects.
        if (guide is not None or goal_owner.dome() is not None or protected
                or goal_owner.changes_boundary(owned) or status.seam_axes):
            status.candidate_projection=RetainedProjection(general,project_owned,
                polish if guide is not None else None,completion)
        else:
            status.candidate_projection=None
        status.surface_spacing=guide is not None
    fixed=protected or set()
    density=(owned.construction_density(goal_owner,fixed,remaining_seconds(deadline))
             if status.density_factor is not None and owned.all_quads() else None)
    graph=adaptive_input.Graph.constructed(owned,goal_owner,fixed,deadline)
    metric=(None if coordinates is None or coordinates.metric is None else
            grid_quality.Metric(coordinates.metric,coordinates.chart,strength,None))
    rate=None if coordinates is None else coordinates.rate
    completion_guide: SurfaceGuide | DomeGuide | None = guide
    if goal_owner is not None and (dome := goal_owner.dome()) is not None:
        parameters=goal_owner.parameters()
        assert parameters is not None
        completion_guide=DomeGuide.from_owned(dome,parameters)
    constructed=construct(graph,border_ids,len(result.faces),mode,(),
        Vector((0.,0.,1.)) if coordinates is not None else normal,completion_guide,strength,deadline,status,
        coordinates.masks if coordinates is not None else masks,allow_tris,
        finish_relax and coordinates is None,density,metric=metric,
        rate=None if rate is None else lambda patch:rate(patch,deadline),
        accept=None if coordinates is None else lambda patch:coordinates.valid(patch,deadline),
        owned_accept=coordinates is not None and coordinates.chart is not None,
        completion=completion,fallback_boundary=lambda:tuple((p[0],p[1],p[2]) for p in owned.boundary()),
        low_quad_count=mode=='CONCENTRIC_GRID' and 0 < len(result.faces) <= len(border_ids)
            and owned.all_quads())
    result.layout=exported(constructed.layout,len(result.ring))
    result.relaxed=None if constructed.relaxed is None else exported(constructed.relaxed,len(result.ring))
    if coordinates is not None:
        if not constructed.mapped:
            shaped=coordinates.project(result.layout,completion_deadline(mode,deadline))
            if shaped is None:
                raise geometry.CircleRetry('The generated surface contains crossed or collapsed faces.')
            result.layout=shaped
        if finish_relax:
            candidate=(constructed.layout.owner if isinstance(constructed.layout,Patch)
                       else constructed.layout)
            supported=False
            if candidate is not None and constructed.mapped:
                supported,relaxed=relax_owned(candidate,masks,
                    completion_deadline(mode,deadline))
                if supported:
                    if relaxed is None:
                        raise geometry.CircleRetry('The completed-surface relaxation folded a face.')
                    result.relaxed=exported(relaxed,len(result.ring))
            if not supported:
                result.relaxed=physical_relax.relax(result.layout,masks,
                    completion_deadline(mode,deadline))
        status.projection_started=True
    return result


def completion_deadline(mode: PatchInterior, deadline: float | None) -> float | None:
    """Adaptive search owns cancellation; mandatory checks must finish its returned incumbent.

    This applies only after construction succeeds, including requested finishing passes.
    New searches still use the original deadline, including subsequent selected regions.
    """
    return None if mode == 'ADAPTIVE' else deadline


def candidate_projection(
        guide: SurfaceGuide | DomeGuide | None, strength: float,
        boundary: tuple[tuple[float, float, float], ...], masks: tuple[int, ...],
        deadline: float | None = None, *,
        flat_normal: Vector | None = None) -> Callable[[Patch], ProjectedCandidate]:
    """Rank candidates against this operation's fixed guide, strength and boundary.

    Keep one coordinate projection: topology-only moves often reuse all positions.
    Correspondence still depends on each candidate's faces and is never reused here.
    Cached vectors stay private and project_correspondence only reads them.
    """
    last_points: tuple[Point, ...] | None = None
    last_boundary = -1
    projected: dict[int, Vector] = {}
    missed = outside = 0
    def check() -> None:
        check_deadline(deadline, 'projecting adaptive candidates')
    def project(patch: Patch) -> ProjectedCandidate:
        nonlocal last_points, last_boundary, projected, missed, outside
        check()
        if patch.boundary != last_boundary or patch.points != last_points:
            movable = {i: Vector(patch.points[i]) for i in range(patch.boundary, len(patch.points))}
            status = ProjectionStatus()
            shaped = (guide.project(movable, strength, status, check=check, deadline=deadline)
                      if guide is not None else movable)
            check()
            projected, missed, outside = shaped, status.missed, status.outside
            last_points, last_boundary = patch.points, patch.boundary
        maps: list[tuple[int, dict[int, int]]] = []
        if guide is not None and masks:
            correspondence = reflection_maps(patch, masks, MIRROR_DISTANCE, deadline)
            if correspondence is not None:
                maps = [(mask, {i: mapping[i] for i in projected}) for mask,
                        mapping in zip(masks, correspondence, strict=True)]
        check()
        shaped = project_correspondence(projected, tuple(maps), lambda i: patch.points[i])
        proposed = boundary+tuple((shaped[i].x, shaped[i].y, shaped[i].z)
                                   for i in range(patch.boundary, len(patch.points)))
        check()
        target = Patch(patch.boundary, proposed, patch.faces)
        return ProjectedCandidate(target, missed, outside)
    if guide is None and flat_normal is not None and using_native():
        engine = current_engine()
        assert engine is not None
        goal = engine.GoalProjection(boundary,strength,masks,MIRROR_DISTANCE,False,
                                     flat_normal=(flat_normal.x,flat_normal.y,flat_normal.z))
        def owned_flat(candidate: NativeExpansion) -> tuple[NativeExpansion,int] | None:
            with geometry.native_call('checking fixed-border candidates'):
                return goal.project(candidate,remaining_seconds(deadline))
        return RetainedProjection(project,owned_flat,native=goal)
    if isinstance(guide,SurfaceGuide) and guide.native is not None:
        native = guide.native
        engine = current_engine()
        assert engine is not None
        goal = engine.GoalProjection(boundary,strength,masks,MIRROR_DISTANCE,
                                     False,surface=native)
        def owned(candidate: NativeExpansion) -> tuple[NativeExpansion,int] | None:
            check()
            with geometry.native_call('projecting adaptive candidates'):
                return goal.project(candidate,remaining_seconds(deadline))
        def polish(candidate: NativeExpansion, outside: Outside | NativeSearchBoundary,
                   seconds: float | None
                   ) -> tuple[NativeExpansion,tuple[FlowMetrics,tuple[float,float,float]],int,int
                              ] | None:
            try:
                if not isinstance(outside,Outside):
                    return goal.polish(candidate,outside,seconds)
                return native.polish_expansion(candidate,
                    (dict(outside.points),outside.faces,[(p.vertex,p.neighbor) for p in outside.ports]),
                    boundary,strength,masks,MIRROR_DISTANCE,seconds)
            except TimeoutError:
                return None
            except ValueError as error:
                raise geometry.native_solve_failure(error, 'refining source-surface spacing') from error
        return RetainedProjection(project,owned,polish=polish,
                                  native=goal)
    if isinstance(guide, DomeGuide) and using_native():
        dome = guide.native_for(deadline)
        assert dome is not None
        engine = current_engine()
        assert engine is not None
        goal = engine.GoalProjection(boundary,strength,masks,MIRROR_DISTANCE,
                                     False,dome=dome)
        def owned_dome(candidate: NativeExpansion) -> tuple[NativeExpansion,int] | None:
            geometry.check_deadline(deadline, 'projecting dome candidates')
            with geometry.native_call('projecting dome candidates', failure=True):
                return goal.project(candidate,remaining_seconds(deadline))
        return RetainedProjection(project,owned_dome,native=goal)
    return project




SEAM_HINT = ('Faces may not cross an enabled mirror plane. Symmetrize the mesh to add a '
             + 'center seam, or choose Faces Across Mirror Plane in Allowances.')


def preserves_seam(patch: Patch, axes: tuple[int, ...]) -> bool:
    return all(not (min(patch.points[v][axis] for v in face) < -MIRROR_DISTANCE
                    and max(patch.points[v][axis] for v in face) > MIRROR_DISTANCE)
               for face in patch.faces for axis in axes)


def seam_checked(chart: NativeSurfaceCoordinates | None, axes: tuple[int, ...]) -> bool:
    """Whether this Rust chart already refuses faces across exactly these mirror planes."""
    return chart is not None and tuple(chart.seam_axes()) == axes


def seam_projection(project: Callable[[Patch], ProjectedCandidate] | None,
                    axes: tuple[int, ...]) -> Callable[[Patch], ProjectedCandidate]:
    """Reject disallowed physical layouts before they participate in ranking.

    The Rust searches read a projection's `chart` or `native` goal rather than calling
    it, so the rule travels inside those objects: a chart prepared with the seam axes is
    returned unchanged, and a retained goal is replaced by its seam-checking copy. Only
    a projection with neither keeps the Python check alone, which routes its searches
    through the general Python paths.
    """
    if isinstance(project, MappedProjection) and seam_checked(project.chart, axes):
        return project
    def checked(patch: Patch) -> ProjectedCandidate:
        result = ProjectedCandidate(patch) if project is None else project(patch)
        return replace(result, valid=result.valid and preserves_seam(result.patch, axes))
    if isinstance(project, RetainedProjection):
        def owned(candidate: NativeExpansion) -> tuple[NativeExpansion, int] | None:
            result = project.owned(candidate)
            return (result if result is not None
                    and result[0].preserves_seam(axes, MIRROR_DISTANCE) else None)
        polish = project.polish
        def polished(candidate: NativeExpansion, outside: Outside | NativeSearchBoundary,
                     seconds: float | None
                     ) -> tuple[NativeExpansion,tuple[FlowMetrics,tuple[float,float,float]],int,int
                                ] | None:
            assert polish is not None
            result = polish(candidate, outside, seconds)
            return (result if result is not None
                    and result[0].preserves_seam(axes, MIRROR_DISTANCE) else None)
        return RetainedProjection(
            checked, owned, None if polish is None else polished,
            None if project.native is None else project.native.with_seam(axes, MIRROR_DISTANCE))
    if project is None:
        def unchanged(candidate: NativeExpansion) -> tuple[NativeExpansion, int] | None:
            return ((candidate, 0) if candidate.preserves_seam(axes, MIRROR_DISTANCE) else None)
        return RetainedProjection(checked, unchanged)
    if isinstance(project, MappedProjection) and project.owned is not None:
        def mapped(candidate: NativeExpansion) -> tuple[NativeExpansion, int] | None:
            assert project.owned is not None
            result = project.owned(candidate)
            return ((result, 0) if result is not None
                    and result.preserves_seam(axes, MIRROR_DISTANCE) else None)
        return RetainedProjection(checked, mapped)
    return checked


def capture_goal[K](
        data: mesh_snapshot.Snapshot, face_ids: tuple[int, ...], region: dict[int, set[K]],
        boundary: dict[K, Vector], center: Vector,
        normal: Vector, goal_shape: GoalShape, projection_factor: float, allow_flat: bool,
        status: ProjectionStatus,
        problem: Callable[[str, set[K]], PatchProblem]
        ) -> tuple[dict[K, Vector], SurfaceGuide | DomeGuide | None]:
    """Capture the source goal before flattening, or report why that source cannot guide it."""
    # Source triangle facing is not a validity gate for bidirectional projection.
    # Both ray directions can hit either side; validate the resulting patch later.
    if goal_shape == 'ORIGINAL':
        offsets = integer_list(data.face_offsets)
        polygons = [data.corner_vertices[a:b] for a, b in zip(offsets, offsets[1:])]
        _, areas = batch_outward.PolygonTable(polygons, np.empty(0, dtype=np.int32)).face_geometry(
            data.positions)
        bad = {face_ids[i] for i in range(len(areas)) if areas.item(i) == 0}
        if len(bad) > 0:
            if allow_flat:
                goal_shape = 'FLAT'
                status.original_disabled = status.folded_source = True
            else:
                raise problem('Some original faces have zero area. These faces cannot guide the '
                    + 'replacement surface. Show Problem Vertices selects their vertices. '
                    + 'A replacement Interior with Goal Shape Flat can rebuild them while '
                    + 'keeping the rim.',
                    {v for face in bad for v in region.get(face, set())})
    flat = {v: co - normal * (co - center).dot(normal) for v, co in boundary.items()}
    guide: SurfaceGuide | DomeGuide | None = None
    if goal_shape == 'ORIGINAL':
        guide = SurfaceGuide.from_arrays(data.positions, data.face_offsets, data.corner_vertices,
                                         data.flags['.hide_vert'], data.flags['.hide_poly'],
                                         np.arange(len(data.face_offsets)-1, dtype=np.int32),
                                         list(flat.values()), projection_factor, normal, True)
    elif goal_shape == 'DOME':
        positions: Floats = data.positions
        points: list[list[float]] = positions.tolist()
        seed = min((Vector(row) for row in points),
                   key=lambda co: (co-center).cross(normal).length_squared)
        radii = [(co - center).length_squared for co in flat.values()]
        circular = max(radii) - min(radii) < max(radii) * 2e-5
        guide = DomeGuide(center, normal, sum(radii) / len(radii), (seed - center).dot(normal),
                          () if circular else tuple(flat.values()))
    return flat, guide





def relax_owned(candidate: NativeExpansion, masks: tuple[int,...], stop: float | None
                ) -> tuple[bool,NativeExpansion | None]:
    return candidate.relax_completed(masks,MIRROR_DISTANCE,
                                     None if stop is None else max(0.,stop-monotonic()))


def finish_owned(candidate: NativeExpansion, mode: PatchInterior,
                 guide: SurfaceGuide | DomeGuide | None, status: ProjectionStatus,
                 masks: tuple[int, ...], deadline: float | None,
                 finish_relax: bool, boundary: tuple[Point, ...],
                 normal: Vector, metric: grid_quality.Metric | None,
                 goal_strength: float, completion: NativeGoalProjection | None = None
                 ) -> Construction | None:
    projection = status.candidate_projection
    if (not isinstance(projection,RetainedProjection) and using_native()
            and (isinstance(guide,DomeGuide)
                 or isinstance(guide,SurfaceGuide) and guide.native is not None)):
        projection = candidate_projection(guide,goal_strength,boundary,masks,deadline)
    chart = (projection.chart if isinstance(projection, MappedProjection) else
             metric.chart if metric is not None else None)
    strength = (projection.strength if isinstance(projection, MappedProjection) else
                metric.strength if metric is not None else 1.)
    if chart is not None and guide is None and not finish_relax:
        stop = completion_deadline(mode, deadline)
        with geometry.native_call('completing the retained surface', failure=True):
            completed = chart.project_expansion(candidate,
                strength, None if stop is None else max(0., stop-monotonic()))
        if completed is None:
            raise geometry.CircleRetry('The generated surface contains crossed or collapsed faces.')
        return Construction(completed, mapped=True)
    stop = completion_deadline(mode, deadline)
    def seconds() -> float | None:
        return remaining_seconds(stop)

    native_projection = projection.native if isinstance(projection, RetainedProjection) else completion
    flat = projection is None and guide is None and completion is None
    projection_adjustment: tuple[int, int, float] | None = None
    if flat:
        with geometry.native_call('completing the retained fill', failure=True):
            completed = candidate.finish_flat(boundary, (normal.x,normal.y,normal.z), seconds())
        if completed is None:
            raise geometry.CircleRetry('The fixed-border fill contains crossed or collapsed faces.')
    elif native_projection is not None:
        with geometry.native_call('completing the source surface', failure=True):
            projected_surface = native_projection.complete(candidate, seconds())
        if projected_surface is None:
            raise geometry.CircleRetry('The projected source surface contains invalid faces.')
        completed, missed, outside, fraction = projected_surface
        previous_fraction = status.projection_fraction
        projection_adjustment = missed, outside, previous_fraction
        status.missed += missed
        status.outside += outside
        status.projection_fraction = min(previous_fraction, fraction)
        if isinstance(guide, SurfaceGuide) and goal_strength != 0:
            status.projection_started = guide.distance > 0
    else:
        return None
    if not finish_relax:
        return Construction(completed)
    with geometry.native_call('relaxing the retained fill' if flat else 'relaxing the source surface',
                              failure=True):
        supported, relaxed_native = relax_owned(completed, masks, stop)
    if supported:
        if relaxed_native is None:
            raise geometry.CircleRetry('The relaxed fill folded a face.' if flat else
                                       'The relaxed source surface folded a face.')
        return Construction(completed, relaxed_native)
    # General completion will project again if native relaxation is unsupported.
    if projection_adjustment is not None:
        missed, outside, previous_fraction = projection_adjustment
        status.missed -= missed
        status.outside -= outside
        status.projection_fraction = previous_fraction
    return None


def construct(graph: adaptive_input.Graph, source_border: tuple[int, ...], source_faces: int,
              mode: PatchInterior, boundary: tuple[Point, ...], normal: Vector,
              guide: SurfaceGuide | DomeGuide | None, strength: float, deadline: float | None,
              status: ProjectionStatus, masks: tuple[int, ...], allow_tris: bool,
              finish_relax: bool, density_source: Patch | NativeExpansion | None = None, *,
              accept: Callable[[Patch], bool] | None = None,
              metric: grid_quality.Metric | None = None,
              rate: batch_construction.Rate | None = None,
              owned_accept: bool = False, completion: NativeGoalProjection | None = None,
              fallback_boundary: Callable[[],tuple[Point,...]] | None = None,
              low_quad_count: bool = False) -> Construction:
    """Choose and finish a replacement from acquired geometry, including virtual source phases."""
    assert mode != 'RELAX'
    completed_projection: ProjectedCandidate | None = None
    # Seam axes the chartless Rust constructions apply to their own working layouts.
    working_seam: tuple[int, ...] = ()
    if status.seam_axes:
        projection = seam_projection(status.candidate_projection, status.seam_axes)
        status.candidate_projection = projection
        # A seam-checking chart already makes `accept`, `rate` and the Rust constructions
        # refuse crossing layouts; otherwise admit through Python and keep them off the chart.
        if mode != 'ADAPTIVE' and not seam_checked(None if metric is None else metric.chart,
                                                   status.seam_axes):
            previous_accept = accept
            def admit(patch: Patch) -> bool:
                return (previous_accept is None or previous_accept(patch)) and projection(patch).valid
            accept = admit
            owned_accept = False
            if metric is not None:
                metric = replace(metric, chart=None, working_keys=metric.keys)
            elif previous_accept is None and rate is None:
                working_seam = status.seam_axes
                if isinstance(projection,RetainedProjection) and projection.native is not None:
                    accept = batch_construction.GoalAdmission(projection.native,admit,deadline)
    count = len(source_border)
    if mode in ('GRID', 'CONCENTRIC_GRID'):
        batch_construction.require_grid_parity(count, allow_tris)
    try:
        if mode == 'ADAPTIVE':
            if status.density_factor is not None:
                rim = grid_quality.Rim.from_graph(graph, count, metric)
                chosen = density_layout.search_owned(rim, grid_quality.graph_hints(graph, tuple(range(count)), deadline),
                                                     normal, source_faces, status.density_search_target(status.density_factor),
                                                     deadline, status, masks, source=density_source)
                status.density_counts += ((source_faces, len(chosen.faces)
                                          if isinstance(chosen, Patch) else chosen.face_count),)
            else:
                candidate = adaptive_grid.choose(graph, count, normal, deadline,
                                              invariant_masks=masks, allow_tris=allow_tris,
                                              status=status)
                completed_projection = candidate.completion
                chosen = candidate.native if candidate.native is not None else candidate.patch
        elif mode in ('CONCENTRIC','CONCENTRIC_GRID') and status.loops>=0:
            chosen = batch_construction.concentric(graph,tuple(range(count)),normal,
                mode=='CONCENTRIC_GRID',deadline,masks=masks,accept=accept,metric=metric,rate=rate,
                loops=status.loops,reference=source_faces,seam_axes=working_seam)
            if (not invariant(chosen,masks,MIRROR_DISTANCE,deadline)
                    or accept is not None and not accept(chosen)):
                raise geometry.CircleRetry('The requested concentric loops do not fit this surface.')
            status.fitted_loops = status.loops
        elif (mode == 'CONCENTRIC' and using_native()
                and (accept is None or working_seam or owned_accept and metric is not None
                     and metric.chart is not None)):
            engine = current_engine()
            assert engine is not None
            with geometry.native_call('selecting concentric rings'):
                supported,chosen=graph.concentric(tuple(range(count)),(normal.x,normal.y,normal.z),
                    masks,None if metric is None else metric.chart,
                    1. if metric is None else metric.strength,deadline)
                if not supported:
                    chosen=engine.concentric_candidate(tuple(graph.points[v] for v in range(count)),
                        (normal.x,normal.y,normal.z),masks,MIRROR_DISTANCE,
                        remaining_seconds(deadline),None if metric is None else metric.chart,
                        1. if metric is None else metric.strength)
            if (chosen is not None and working_seam and accept is not None
                    and not accept(exported(chosen,count))):
                # The rings cross an enabled mirror plane: choose through the Python route,
                # which admits each projected layout.
                chosen,alternate = batch_construction.repair(
                    graph,tuple(range(count)),normal,mode,deadline,allow_tris=allow_tris,
                    masks=masks,accept=accept,metric=metric,rate=rate)
                status.alternate_layout |= alternate
            elif chosen is None:
                chosen,_ = batch_construction.repair(
                    graph,tuple(range(count)),normal,'GRID',deadline,allow_tris=allow_tris,
                    masks=masks,accept=accept,metric=metric,rate=rate)
                status.alternate_layout = True
        elif mode == 'GRID' and count % 2:
            candidate = adaptive_grid.search_mixed_input(
                graph, tuple(range(count)), normal, deadline, invariant_masks=masks,
                project=status.candidate_projection)
            chosen = candidate.native if candidate.native is not None else candidate.patch
        else:
            supported,retained = False,None
            unscreened = accept is None and rate is None or bool(working_seam)
            if (mode=='GRID' and count%2==0 and using_native() and (metric is None or metric.chart is not None)
                    and (unscreened or owned_accept and metric is not None
                         and metric.chart is not None)):
                supported,retained=graph.simple_grid(tuple(range(count)),(normal.x,normal.y,normal.z),
                    masks,None if metric is None else metric.working_keys,
                    None if metric is None else metric.chart,
                    1. if metric is None else metric.strength,deadline,working_seam)
            if (mode == 'CONCENTRIC_GRID' and (count%2==0 or allow_tris) and using_native()
                    and not (count%2==0 and low_quad_count)
                    and (metric is None or metric.chart is not None)
                    and (unscreened or owned_accept
                         and metric is not None and metric.chart is not None)):
                try:
                    supported,retained = graph.concentric_grid(tuple(range(count)),
                        (normal.x,normal.y,normal.z),masks,
                        None if metric is None else metric.working_keys,
                        grid_quality.graph_hints(graph,tuple(range(count)),deadline).symmetric,
                        None if metric is None else metric.chart,
                        1. if metric is None else metric.strength,deadline,working_seam)
                except geometry.CircleRetry:
                    supported = True
            if (retained is not None and working_seam and accept is not None
                    and not accept(exported(retained,count))):
                # Projection moved a face across the plane the working layout respected.
                # Search again through the Python route, which admits projected layouts.
                supported,retained = False,None
            if retained is not None:
                chosen,alternate = retained,False
            else:
                chosen, alternate = batch_construction.repair(
                    graph, tuple(range(count)), normal, mode, deadline,
                    allow_tris=allow_tris, masks=masks, accept=accept, metric=metric, rate=rate,
                    grid_exhausted=mode == 'GRID' and supported,
                    reference=source_faces if low_quad_count else None,
                    auto_grid_rings_exhausted=mode=='CONCENTRIC_GRID' and supported)
            status.alternate_layout |= alternate
        if isinstance(chosen,Patch) and chosen.owner is not None:
            chosen = chosen.owner
        if not isinstance(chosen, Patch):
            completed = finish_owned(chosen, mode, guide, status, masks, deadline, finish_relax,
                                     boundary, normal, metric, strength,completion)
            if completed is not None:
                return completed
            chosen = exported(chosen, count)
    except geometry.CircleRetry as error:
        if isinstance(error, PatchProblem):
            error.vertices = source_border
        odd_quad_rim = mode in ('GRID', 'ADAPTIVE') and count % 2 and (
            not allow_tris or status.density_factor is not None)
        if status.seam_axes and not status.inset_density and not odd_quad_rim:
            # The seam rule may be what excluded every layout: a border with no vertex
            # on the mirror plane cannot be filled without crossing it.
            advise_seam(error)
        raise
    final_deadline = completion_deadline(mode, deadline)
    if (fallback_boundary is not None
            and status.candidate_projection is not None):
        # General guided candidates still use the construction's working coordinates.
        # Complete with the same mapper that admitted/scored them; replacing only
        # their rim with physical coordinates mixes two different coordinate systems.
        projected = (completed_projection if completed_projection is not None else
                     status.candidate_projection(chosen))
        target = (None if not projected.valid else projected.patch if projected.validated
                  else batch_patch.checked(projected.patch,None,final_deadline))
        if (target is None or not projected.validated
                and not invariant(target,masks,MIRROR_DISTANCE,final_deadline)):
            raise geometry.CircleRetry('The generated surface contains crossed or collapsed faces.')
        status.missed += projected.missed
        status.outside += projected.outside
        relaxed = physical_relax.relax(target,masks,final_deadline) if finish_relax else None
        return Construction(target,relaxed,mapped=True)
    if fallback_boundary is not None:
        boundary=fallback_boundary()
    chosen = batch_patch.finish(chosen, boundary, normal, guide, strength, status, masks,
                                final_deadline)
    relaxed = physical_relax.relax(chosen,masks,final_deadline) if finish_relax else None
    return Construction(chosen, relaxed)


def relax_routed(plan: FacePlan, deadline: float | None,
                 status: ProjectionStatus, goal: GoalShape,
                 constraints: Constraints | None) -> Region:
    data = plan.data
    native=data.native_regions(deadline)
    if native is not None:
        try:
            completed=native.relax_routed([(ring,set(faces)) for ring,faces in plan.regions],
                None if constraints is None else constraints.native_maps(),
                goal,remaining_seconds(deadline))
        except TimeoutError as error:
            raise geometry.CalculationLimit('relaxing the face-stepped patches') from error
        except ValueError as error:
            relaxation_failure(error,constraints,status,deadline,len(plan.regions))
        status.missed+=completed.missed
        status.outside+=completed.outside
        if goal=='ORIGINAL':
            status.projection_started=completed.started
        return Region(tuple(sorted({v for ring,_ in plan.regions for v in ring})),
            tuple(sorted({f for _,faces in plan.regions for f in faces})),(),(),(),dict(completed.positions()))
    data.index()
    positions: dict[int, tuple[float, float, float]] = {}
    all_faces: set[int] = set()
    all_rims: set[int] = set()
    rings = {frozenset(ring) for ring, _ in plan.regions}
    if len(rings) > 1:
        if constraints is None:
            raise geometry.CircleRetry('Select one connected patch, or mirrored copies of it.')
        first = plan.regions[0][0]
        images = [{mask: other for other, mask in constraints.orbit(v)} for v in first]
        shared = set(images[0]).intersection(*(set(image) for image in images[1:]))
        related = {frozenset(image[mask] for image in images) for mask in shared}
        if not rings <= related:
            raise geometry.CircleRetry('Select one connected patch, or mirrored copies of it.')
    for number, (ring, faces) in enumerate(plan.regions, 1):
        try:
            vertices = {v for f in faces for v in integer_list(data.corners(f))}
            masks = () if constraints is None else constraints.boundary_masks(ring)
            data.index()
            protected = ({v for v in vertices if data.hidden_geometry.item(v)}
                         if constraints is None else constraints.protected(vertices))
            if protected:
                raise geometry.CircleRetry(batch_boundary.HIDDEN_CONTACT)
            protected.update(v for v in vertices if data.open_rim.item(v))
            physical = goal=='ORIGINAL'
            captured, rows = capture_relax(data, ring, set(faces), deadline, masks,
                                           protected=protected,physical=physical)
            points = [Vector(p) for p in captured.points]
            center, normal = Vector(captured.center), Vector(captured.normal)
            boundary = [p-normal*(p-center).dot(normal) for p in points[:len(ring)]]
            guide: DomeGuide | None = None
            if goal == 'DOME':
                seed = min(points, key=lambda p: (p-center).cross(normal).length_squared)
                radii = [(p-center).length_squared for p in boundary]
                circular = max(radii)-min(radii) < max(radii)*2e-5
                guide = DomeGuide(center, normal, sum(radii)/len(radii), (seed-center).dot(normal),
                                  () if circular else tuple(boundary))
            if physical:
                result = captured.smooth(deadline,masks)
                status.projection_started = True
            else:
                result = captured.project(guide, FULL_STRENGTH, status, deadline, masks)
            positions.update((rows[i], (p.x, p.y, p.z)) for i, p in result.items())
            all_faces.update(faces)
            all_rims.update(ring)
        except geometry.CircleRetry as error:
            number_patch(error,number,len(plan.regions))
            raise
    return Region(tuple(sorted(all_rims)), tuple(sorted(all_faces)), (), (), (), positions)


def number_patch(error: geometry.CircleRetry, number: int, count: int) -> None:
    """Name the patch a refusal belongs to, where the request has several."""
    if count>1:
        error.args = (f'Patch {number} of {count}: {error}',)


def advise_seam(error: geometry.CircleRetry) -> None:
    """Append the seam remedy to a refusal, once."""
    if geometry.Reason.SEAM_ADVISED not in error.reasons:
        error.args = (f'{error} {SEAM_HINT}',)
        error.reasons |= geometry.Reason.SEAM_ADVISED


def conform_failure(error:ValueError,deadline:float | None) -> Never:
    face=failure_details(error).conform_face
    if face is None:
        raise ValueError('Native conformation failure lost its face diagnostic') from error
    rows,points,normal,area=face
    failure=geometry.polygon_failure([Vector(p) for p in points],Vector(normal),area,deadline)
    if failure is None:
        raise ValueError('Retained rim conformation disagreed with its diagnostic face') from error
    raise geometry.PatchProblem.from_indices(
        'Placing the rim on its exact mirror position would damage a face next to it: '
        +failure.message+' Show Problem Vertices selects that face.',set(rows)) from error


def relaxation_failure(error:ValueError,constraints:Constraints | None,status:ProjectionStatus,
                       deadline:float | None,count:int) -> Never:
    engine=current_engine()
    assert engine is not None
    details=failure_details(error)
    progress=(details.projection_status or (0,0))
    status.missed+=progress[0]
    status.outside+=progress[1]
    status.conformed+=details.conformed
    try:
        if details.conform_face is not None:
            conform_failure(error,deadline)
        if details.symmetry_mismatch:
            raise SymmetryMismatch(str(error)) from error
        if constraints is not None:
            constraints.refused(error)
        if isinstance(error,engine.SolveError):
            raise batch_boundary.native_refusal(error) from error
        raise error
    except geometry.CircleRetry as refused:
        number=details.region_number
        if number is not None:
            number_patch(refused,number,count)
        raise


def conform(data: MeshData, targets: dict[int, Vector], replaced: set[int],
            deadline: float | None) -> dict[int, Vector]:
    moved = {row: target for row,
             target in targets.items() if (target-data.point(row)).length > MIRROR_DISTANCE}
    if not moved:
        return {}
    data.index()
    hidden = {row for row in moved if data.hidden.item(row)}
    if hidden:
        raise geometry.PatchProblem.from_indices(
            'Placing the rim on its exact mirror position would move hidden geometry. Reveal '
            + 'the faces around the rim vertices involved; Show Problem Vertices selects them.',
            hidden)
    affected = data.affected(np.array(sorted(moved), dtype=np.int32))
    for face in integer_list(affected):
        if face in replaced:
            continue
        geometry.check_deadline(deadline, 'placing mirrored rims')
        corners = integer_list(data.corners(face))
        original = [data.point(row) for row in corners]
        failure = geometry.polygon_failure([moved.get(row, p) for row, p in zip(corners, original)],
                                           polygon_normal(original), trials.area(original),
                                           deadline)
        if failure is not None:
            raise geometry.PatchProblem.from_indices(
                'Placing the rim on its exact mirror position would damage a face next to it: '
                + failure.message+' Show Problem Vertices selects that face.', set(corners))
    return moved


def relax_regions(data: MeshData, regions: list[tuple[tuple[int, ...], set[int]]],
                  positions: dict[int, Vector], constraints: Constraints | None,
                  deadline: float | None,
                  status: ProjectionStatus, goal: GoalShape,
                  guide: SurfaceGuide | None = None) -> Region:
    """Complete disjoint fixed-rim Relax components against one immutable source phase."""
    native=data.native_regions(deadline)
    if native is not None and (guide is None or guide.native is not None):
        engine=current_engine()
        assert engine is not None
        try:
            completed=native.relax_regions(regions,
                [(v,(p.x,p.y,p.z)) for v,p in positions.items()],
                None if constraints is None else constraints.native_maps(),
                goal,None if guide is None else guide.native,remaining_seconds(deadline))
        except TimeoutError as error:
            raise geometry.CalculationLimit('relaxing the patch regions') from error
        except ValueError as error:
            if failure_details(error).reasons & geometry.Reason.RELAX_INTERSECTION.value:
                for _,members in regions:
                    source_repair.report_crossings(data,members,'Relax Patch could not untangle the surface.',deadline)
            relaxation_failure(error,constraints,status,deadline,len(regions))
        status.missed+=completed.missed
        status.outside+=completed.outside
        status.projection_started=completed.started
        status.conformed+=completed.conformed
        return Region(tuple(dict.fromkeys(v for ring,_ in regions for v in ring)),
            tuple(sorted({f for _,faces in regions for f in faces})),(),(),(),dict(completed.positions()))
    data.index()
    coordinates: dict[int, tuple[float, float, float]] = {}
    initial = dict(positions)
    for number, (ring, faces) in enumerate(regions, 1):
        try:
            maps = () if constraints is None else constraints.invariants(ring, faces)
            masks = tuple(mask for mask, _ in maps)
            targets = (constraints.ring_positions(ring, initial)
                       if constraints is not None and masks else {})
            moved = conform(data, targets, faces, deadline)
            initial.update(moved)
            coordinates.update((v, (p.x, p.y, p.z)) for v, p in moved.items())
            status.conformed += len(moved)
            if constraints is not None:
                constraints.check_ring(ring, masks, initial)
            vertices = {v for f in faces for v in integer_list(data.corners(f))}
            protected = ({v for v in vertices if data.hidden_geometry.item(v)}
                         if constraints is None else constraints.protected(vertices))
            if protected:
                raise geometry.CircleRetry(batch_boundary.HIDDEN_CONTACT)
            result = plan(data, ring, faces,
                          Request('RELAX', goal, guide=guide),
                          deadline, status, masks=masks, positions=initial, protected=protected)
            coordinates.update(result.coordinates)
            initial.update((v, Vector(p)) for v, p in result.coordinates.items())
        except geometry.CircleRetry as error:
            if geometry.Reason.RELAX_INTERSECTION in error.reasons:
                source_repair.report_crossings(data,faces,'Relax Patch could not untangle the surface.',deadline)
            number_patch(error,number,len(regions))
            raise
    return Region(tuple(dict.fromkeys(v for ring, _ in regions for v in ring)),
                  tuple(sorted({f for _, faces in regions for f in faces})), (), (), (),
                  coordinates)
