# SPDX-License-Identifier: CC0-1.0
"""Owned disk-region validation, source goals and complete construction/relaxation plans."""
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass, replace
from types import MappingProxyType
from typing import Literal, NamedTuple, Never, override
import numpy as np
from mathutils import Vector
from mathutils.geometry import normal as polygon_normal
from .batch_data import MeshData, integer_list, frozen, placed
from .batch_topology import Subset
from .batch_face_steps import Plan as FacePlan
from .batch_constraints import Constraints
from .attributes import Donor
from .patch_application import Region
from .adaptive_topology import Patch, Point
from .candidate_symmetry import invariant, reflection_maps
from .geometry_core import PatchProblem, check_deadline
from .batch_arrays import Floats, Integers
from .symmetry import MIRROR_DISTANCE
from .symmetry import SymmetryMismatch
from .analysis_engine import failure_details, NativeExpansion, RelaxSurface, current_engine
from .candidate_symmetry import preserves_seam as preserves_seam
from .symmetric_regions import project_correspondence
from .surface import FitSurface, GoalShape, ProjectionStatus, SurfaceGuide, DomeGuide, ProjectedCandidate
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
from . import batch_boundary
from . import source_repair
from . import batch_surface_rows
from . import material_contest
from . import band_sectors
from . import batch_area
from .surface import FULL_STRENGTH, FULL_REACH
from . import fill_refinement
from .batch_band_goal import fit_positions
from .batch_band_layout import replacement, sector_rims

type PatchInterior = Literal['RELAX', 'GRID', 'ADAPTIVE', 'CONCENTRIC', 'CONCENTRIC_GRID']
type Donors = Callable[[tuple[int, ...]], Donor]


class RowOptions(NamedTuple):
    """Surface-row request; `labels` is empty for one material."""
    labels: tuple[int,...]
    factor: float | None
    spacing: int
    relax: bool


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
    # The remaining fields are read only by `batch_rebuild`: surroundings and recovery.
    surrounding_layers: int = 0
    relax_boundary: bool = False
    tangent_surroundings: bool | None = None
    allow_boundary_adaptation: bool = False
    cleanse_border: bool = False
    allow_hidden_border: bool = False

    material_scale: float = 1.
    density_walk: tuple[float,int,float,float] | None = None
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
    layout: Patch
    relaxed: Patch | None = None


def exported(layout: Patch | NativeExpansion, boundary: int) -> Patch:
    if isinstance(layout, Patch):
        return layout
    return Patch.from_owned(boundary,layout)


def has_holes(data: MeshData, ring: tuple[int, ...], faces: set[int]) -> bool:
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
    zero_area: set[int] = set()  # Corner rows of zero-area source faces.
    status.empty_hole = any(len(faces) == 0 for _, faces in regions)
    flags = data.source.flags
    selected_faces = set(integer_list(
        np.flatnonzero( flags['.select_poly'] & ~flags['.hide_poly']).astype(np.int32)))
    if len(selected_faces) > 0:
        repaired_faces = {f for _, faces in regions for f in faces}
        included = len(repaired_faces - selected_faces)
        # A count recorded before the faces were reselected for planning stands.
        if included or not status.included_faces:
            status.included_faces,status.repair_faces = included,len(repaired_faces)
    missing = any(has_holes(data, ring, faces) for ring, faces in regions)
    if missing and mode == 'RELAX':
        raise geometry.CircleRetry('Relax Patch cannot fill missing faces. Use Topopatch '
                                  + 'to rebuild the patch across its holes.')
    # Goal Shape is shared by every component. Decide its fallback before building
    # any component so the result agrees with the setting shown on replay.
    if not missing and inspect_area:
        for _ring, region in regions:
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
    _, direction = batch_patch.plane(rim, set(ids))
    if geometry.polygon_failure(rim,direction,trials.area(rim),deadline) is not None:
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

    try:
        result = plan_region(data, ring, faces, request, deadline, status, capture,
                               source_ids=source_ids, masks=masks, protected=protected,
                               positions=positions, selected=selected)
        if status.relax_surface is not None and result.layout is not None:
            try:
                scored = status.scored_relaxation
                if scored is not None and scored[0]==masks and scored[1]==result.layout:
                    result.relaxed = scored[2]
                else:
                    result.relaxed = relax_fill(result.layout,masks,deadline,status,
                        source_surface=None if status.original_disabled else status.relax_surface)
            except BaseException:
                result.free()
                raise
        return result
    finally:
        status.relax_surface = None
        status.scored_relaxation = None


def relax_fill(layout: Patch, masks: tuple[int,...], deadline: float | None,
               status: ProjectionStatus, *,
               source_surface: RelaxSurface | None = None) -> Patch | None:
    """Keep the fitted fill when optional interior relaxation cannot finish."""
    try:
        return physical_relax.smooth(layout,masks,deadline,source_surface=source_surface)
    except geometry.CalculationLimit as error:
        status.search_limited = True
        status.relaxation_refusal = str(error)
    except geometry.CircleRetry as error:
        status.relaxation_refusal = str(error)
    status.relaxation_fraction = 0.
    return None


def require_fit(request: Request, faces: bool, mixed: bool, fitted: bool) -> None:
    """Refuse an ordinary Original Surface fill the 3D row planner produced nothing for.

    That planner owns those fills. A request it was never asked about is refused only
    when no other planner owns it: a supplied guide shapes its own fill, and Relax keeps
    the existing faces.
    """
    if (request.mode != 'RELAX' and request.guide is None and request.goal == 'ORIGINAL' and faces
            and not mixed and not fitted):
        raise geometry.CircleRetry('The search found no usable fill for this patch with Goal Shape '
                                   + 'set to Original Surface.')


def plan_region(data: MeshData, ring: tuple[int, ...], faces: set[int], request: Request,
                    deadline: float | None, status: ProjectionStatus,
                    capture: Donors | None = None, *, source_ids: dict[int, int] | None = None,
                    masks: tuple[int, ...] = (), protected: set[int] | None = None,
                    positions: dict[int, Vector] | None = None, selected: set[int] | None = None
                    ) -> Region:
    """Plan one region."""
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
    inset = ((mode=='CONCENTRIC_GRID',status.loops if status.loops>=0 else None,finish_relax,allow_tris)
             if goal=='ORIGINAL' and faces and not mixed and guide is None
             and mode in ('CONCENTRIC','CONCENTRIC_GRID') else None)
    if (mode=='GRID' and goal=='ORIGINAL' and faces and not mixed and guide is None and not boundary_quad
            and not protected):
        inset=(True,0,finish_relax,allow_tris)
    # With an odd rim, one triangle leaves an even boundary for the surface grid.
    # Use the same physical construction in both backends.
    odd_adaptive = (mode=='ADAPTIVE' and goal=='ORIGINAL' and guide is None and faces
                    and len(ring)%2==1 and allow_tris and not mixed and not protected and status.density_factor is None)
    if odd_adaptive:
        inset=(True,None,finish_relax or status.relax_surface is not None,True)
    row_options: RowOptions | None = None
    fitted: tuple[Patch,tuple[int,...] | None] | None = None
    inset_loops: int | None = None
    density_wanted: float | None = None
    if request.odd_density(status,len(ring)) and faces and not mixed:
        assert status.density_factor is not None
        density_wanted=len(faces)*status.density_search_target(status.density_factor)
    # Mixed-material rows are built on the source under every goal and shaped afterwards
    # (`material_goal`), as the material contest's fills are.
    if ((goal=='ORIGINAL' or mixed) and mode=='ADAPTIVE' and guide is None and faces
            and len(ring)%2==0 and capture is not None and not protected):
        slots=request.material_slots
        labels=() if slots is None else tuple(slots.item(f) for f in sorted(faces))
        factor=None if status.density_factor is None else status.density_search_target(status.density_factor)*request.material_scale
        row_options=RowOptions(labels,factor,
                     1 if status.coarse_auto else max(1,status.coarse_spacing),
                     finish_relax or status.relax_surface is not None)
    if mode=='RELAX' and guide is None and faces and goal=='ORIGINAL':
        captured, rows = capture_relax(data,ring,faces,deadline,masks,source_ids,positions=positions,
                                       protected=protected,selected=selected,physical=True)
        moved_points={rows[i]:(p.x,p.y,p.z) for i,p in captured.smooth(deadline,masks).items()}
        status.projection_started=True
        return Region(ring,tuple(sorted(faces)),(),(),(),moved_points)
    direct: Patch | None = None
    data.index()
    boundary = {v: placed(data, v, positions).copy() for v in ring}
    try:
        if inset and all(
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
        # Every output position is fixed by the rim.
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
        target_area = (status.density_unit_area/status.density_factor
                       if status.inset_density and status.density_factor
                       and status.density_unit_area is not None
                       and (status.density_recovery is None or status.density_recovery[1]==0)
                       else None)
        walk=request.density_walk
        bounds=None if walk is None else (status.density_search_target(walk[2]),status.density_search_target(walk[3]))
        token=batch_surface_rows.row_interval.set(bounds)
        grid_token=batch_surface_rows.grid_interval.set(bounds)
        whole_token=batch_surface_rows.whole_grid.set(True)
        try:
            rows_py=batch_surface_rows.build(prepared,ring,faces,center,normal,list(labels),
                                             masks,seam_axes,density,spacing,smooth,deadline,
                                             target_area=target_area)
        except geometry.CircleRetry:
            if not mixed:
                raise
            rows_py=None
        finally:
            batch_surface_rows.row_interval.reset(token)
            batch_surface_rows.grid_interval.reset(grid_token)
            batch_surface_rows.whole_grid.reset(whole_token)
        if rows_py is not None:
            fitted=rows_py[0],rows_py[1] if labels else None
            if not mixed and density is None and status.coarse_auto and not fill_refinement.first_only.get():
                try:
                    stop=fill_refinement.deadline(deadline)
                    grid_fit,loops_used=batch_surface_rows.manual_inset(
                        prepared,ring,faces,True,-1,masks,seam_axes,smooth,stop,allow_tris)
                    if batch_surface_rows.prefer_grid(prepared,ring,faces,grid_fit,rows_py[0],stop):
                        fitted=grid_fit,None
                        inset_loops=loops_used
                except (geometry.CircleRetry,geometry.CalculationLimit):
                    pass
    require_fit(request,bool(faces),mixed,fitted is not None or direct is not None)
    if not mixed and fitted is None:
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
    source = (capture(donors) if mode != 'RELAX' and capture is not None
              and direct is None else None)
    result = Region(ring, tuple(sorted(faces)), tuple(sorted(edges-barriers)),
                    tuple(sorted(interior)), counts, {}, donor=source)
    try:
        if source is not None and positions:
            source.reposition(donor_vertices, positions)
        slots = request.material_slots
        if fitted is not None:
            assert capture is not None
            result.layout,result.materials=fitted
            if mixed and goal!='ORIGINAL':
                result.layout=material_goal(data,ring,faces,request,result.layout,status,deadline)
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
            plan_material(data,ring,faces,request,deadline,status,capture,result,masks,positions,selected,slots)
            if result.donor is None:
                result.donor = capture(donors)
                if positions:
                    result.donor.reposition(donor_vertices,positions)
            return result
        if direct is not None:
            result.layout = direct
            assert capture is not None
            result.donor = capture(donors)
            if positions:
                result.donor.reposition(donor_vertices, positions)
            return result
        if guide is None:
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
            if (goal_guide is None and not protected
                    and all(flat[v] == p for v,p in boundary.items())):
                # The prepared rim is already the fixed result rim. With no guide,
                # projection would only rebuild identical coordinates and revalidate them.
                status.candidate_projection = None
            else:
                status.candidate_projection = candidate_projection(
                    goal_guide, strength, tuple((p.x, p.y, p.z) for p in boundary.values()), masks,
                    deadline)
        if protected is not None:
            boundary.update((v, placed(data, v, positions).copy()) for v in protected)
            flat.update((v, placed(data, v, positions)
                -normal*(placed(data, v, positions)-center).dot(normal)) for v in protected)
        if mode == 'RELAX':
            captured, rows = capture_relax(data, ring, faces, deadline, masks, source_ids,
                                           positions=positions, protected=protected, center=center,
                                           normal=normal, selected=selected)
            if goal=='ORIGINAL':
                projected = captured.smooth(deadline,masks)
                status.projection_started = (isinstance(goal_guide,SurfaceGuide)
                                             and goal_guide.distance>0)
            else:
                projected = captured.project(goal_guide, strength, status, deadline, masks)
            result.coordinates = {rows[i]: (p.x, p.y, p.z) for i, p in projected.items()}
            return result
        # Keep surface-guided searches on the physical rim, including supplied guides.
        target = boundary if isinstance(goal_guide,SurfaceGuide) else flat
        graph_positions = {v:(p.x,p.y,p.z) for v,p in (positions|target).items()}
        graph = adaptive_input.Graph.from_data(data,ring,deadline).prepared(
            len(ring),faces,edges-barriers,interior,graph_positions)
        constructed = construct(
            graph, border_ids, len(faces), mode,
            tuple((boundary[v].x, boundary[v].y, boundary[v].z) for v in ring), normal, goal_guide,
            strength, deadline, status, masks, allow_tris, finish_relax,
            FitSurface.capture(data,faces) if status.density_factor is not None and goal=='ORIGINAL'
            and not status.folded_source and guide is None and faces else None)
        result.layout = exported(constructed.layout, len(ring))
        result.relaxed = (None if constructed.relaxed is None else
                          exported(constructed.relaxed, len(ring)))
        return result
    except BaseException:
        result.free()
        raise


def plan_material(data: MeshData, ring: tuple[int,...], faces: set[int], request: Request,
                  deadline: float | None, status: ProjectionStatus, capture: Donors,
                  result: Region, masks: tuple[int,...], positions: dict[int,Vector],
                  selected: set[int] | None, slots: Integers) -> None:
    guide, mode, finish_relax = request.guide,request.mode,request.finish_relax
    allow_tris=request.allow_tris
    if guide is not None:
        raise geometry.CircleRetry('This material fill cannot yet follow the supplied projection guide.')
    if positions:
        data=data.updated({v:(p.x,p.y,p.z) for v,p in positions.items()})
    assert capture is not None
    density = status.density_factor
    joint_relax = finish_relax and mode in ('ADAPTIVE','GRID') and density is None
    options = material_contest.Options(
        mode=mode,loops=status.loops if status.loops>=0 else None,goal='ORIGINAL',
        density=None if density is None else (density,status.density_scan),
        trial_factor=1. if density is None else status.density_search_target(density)*request.material_scale,
        allow_tris=allow_tris,axes=status.seam_axes,relax=finish_relax and not joint_relax,
        spacing=status.coarse_spacing,automatic=status.coarse_auto,
        # Only Alt Density (Density without inset rings) compares rectangular layouts.
        inset=density is None or status.inset_density,
        joint_relax=joint_relax,walk=None if request.density_walk is None else
            (status.density_search_target(request.density_walk[0]),request.density_walk[1]),
        interval=None if request.density_walk is None else
            (status.density_search_target(request.density_walk[2]),status.density_search_target(request.density_walk[3])))
    fit = MaterialFit(request,status,capture)
    rim = [data.point(v) for v in ring]
    center,normal = batch_patch.plane(rim,set(ring))
    disk = material_contest.MaterialDisk(data,ring,frozenset(faces),fit,center,normal)
    ordered = sorted(faces)
    labels = [slots.item(f) for f in ordered]
    result.layout,result.materials,limited,fitted_levels = disk.contest(
        labels,masks,request.material_maps,selected,options,deadline,allow_tris)
    if request.goal!='ORIGINAL':
        assert result.layout is not None
        result.layout=material_goal(data,ring,faces,request,result.layout,status,deadline)
    status.search_limited |= limited or fit.limited
    apply_material_use(status,fitted_levels)


class MaterialFit(material_contest.Fit):
    """Fit material domains with this module's single-material planner (native
    `material_fit` and `band_build::prepare`)."""
    def __init__(self, request: Request, status: ProjectionStatus, capture: Donors) -> None:
        self.request: Request = request
        self.status: ProjectionStatus = status
        self.capture: Donors = capture
        # A domain search was cut short.
        self.limited: bool = False

    def state(self, options: material_contest.Options) -> ProjectionStatus:
        local = self.status.snapshot()
        local.density_factor = None if options.density is None else options.density[0]
        local.density_scan = 0
        local.density_recovery = local.density_image_counts = None
        local.density_unit_area = None
        local.loops = -1 if options.loops is None else options.loops
        local.coarse_spacing = options.spacing
        local.coarse_auto = options.automatic
        local.coarse_used.clear()
        return local

    @override
    def domain(self, data: MeshData, border: tuple[int,...], members: set[int],
               masks: tuple[int,...], selected: set[int] | None,
               options: material_contest.Options,
               deadline: float | None) -> tuple[Patch,int | None,bool]:
        if options.mode=='ADAPTIVE':
            # Adaptive domains are surface rows on the source, or the odd-rim inset.
            spacing = 1 if options.automatic else max(1,options.spacing)
            level = spacing if options.density is None else None
            factor = None if options.density is None else options.trial_factor
            if options.allow_tris and len(border)%2:
                target = None if factor is None else factor*len(members)
                layout,_,limited = batch_surface_rows.odd_inset(data,border,members,-1,masks,
                    options.axes,options.relax,deadline,target)
                self.limited |= limited
                return layout,level,limited
            center,normal = batch_patch.plane([data.point(v) for v in border],set(border))
            token=batch_surface_rows.row_interval.set(options.interval)
            try:
                rows = batch_surface_rows.build(data,border,members,center,normal,[],masks,options.axes,
                                                factor,spacing,options.relax,deadline)
            finally:
                batch_surface_rows.row_interval.reset(token)
            if rows is None:
                raise geometry.CircleRetry('No tested layout fits this material region.')
            return rows[0],level,False
        # Simple Fill and the Inset modes fit their rows once, as on a whole disk.
        grid = options.mode!='CONCENTRIC'
        loops = 0 if options.mode=='GRID' else options.loops
        level = 0 if options.mode=='GRID' else None
        n = len(border)
        # The inset rows are fitted first, as the native disk preparation fits them.
        rows,_ = batch_surface_rows.manual_inset(data,border,members,grid,
            -1 if loops is None else loops,masks,options.axes,options.relax,deadline,
            options.allow_tris,direct=options.mode=='CONCENTRIC_GRID' and options.density is not None and loops==0)
        odd_density = (options.density is not None and options.inset and options.allow_tris
                       and n%2==1)
        if n%2 and options.density is not None and not odd_density:
            raise geometry.CircleRetry(geometry.odd_density_message(len(border)))
        if n%2 and options.density is None and grid and not options.allow_tris:
            batch_construction.require_grid_parity(n,False)
        if options.mode=='GRID' and n==4:
            # A single quad needs no surface samples.
            _,normal = batch_patch.plane([data.point(v) for v in border],set(border))
            points = tuple((p.x,p.y,p.z) for p in map(data.point,border))
            quad = batch_patch.checked(Patch(4,points,((0,1,2,3),)),normal,deadline)
            if quad is not None and invariant(quad,masks,MIRROR_DISTANCE,deadline):
                return quad,level,False
        limited = False
        if odd_density:
            rows,_,limited = batch_surface_rows.odd_inset(data,border,members,-1,masks,
                options.axes,options.relax,deadline,options.trial_factor*len(members))
        if (options.mode=='CONCENTRIC_GRID' and loops==0 and options.density is not None):
            rows = batch_surface_rows.retarget_cap(data,border,members,rows,
                options.trial_factor*len(members),masks,options.axes,options.relax,deadline)
        self.limited |= limited
        return rows,level,limited

    @override
    def band(self, data: MeshData, loops: list[list[int]], members: set[int],
             fixed: tuple[int,...], options: material_contest.Options, rows: int | None,
             deadline: float | None) -> Patch:
        local = self.state(options)
        adaptive_band = options.inset and options.density is None and sector_rims(loops)
        # The band counts faces toward the domain's share (native `band_build::prepare`).
        local.inset_density = options.density is not None or adaptive_band
        # The first join needs every material. A mandatory band may need
        # most of the time even when the remaining domains are cheap.
        stop = deadline if local.inset_density else material_contest.fraction(deadline,.25)
        record = replacement(data,tuple(map(tuple,loops)),frozenset(members),self.capture,stop,local,
                             'ORIGINAL',{},fixed,options.allow_tris,requested_rows=rows,
                             density=options.trial_factor,
                             sectors=band_sectors.contender if adaptive_band else None,
                             alternate_rows=False,widen=False)
        try:
            assert record.layout is not None
            return record.layout
        finally:
            record.free()


def material_goal(data: MeshData, ring: tuple[int,...], faces: set[int], request: Request,
                  layout: Patch, status: ProjectionStatus, deadline: float | None) -> Patch:
    """Move a mixed-material fill built on the source toward its Flat or Dome goal."""
    points=[Vector(p) for p in layout.points]
    center,normal=batch_patch.plane(points[:len(ring)],set(ring))
    flat={v:p-normal*(p-center).dot(normal) for v,p in enumerate(points)}
    if request.goal=='DOME':
        vertices=sorted({v for f in faces for v in integer_list(data.corners(f))})
        dome=DomeGuide.around(center,normal,tuple(flat[v] for v in range(len(ring))),
                              (data.point(v) for v in vertices))
        flat=dome.project(flat,1.,deadline=deadline)
    target=points[:len(ring)]+[flat[v] for v in range(len(ring),len(points))]
    baseline=source_repair.exterior_contacts(data,faces,deadline)
    shaped,fraction=fit_positions(layout,points,target,deadline,
        lambda p:source_repair.layout_clear(data,ring,faces,p,deadline,lambda:baseline))
    status.projection_fraction=min(status.projection_fraction,fraction)
    return shaped


def apply_material_use(status: ProjectionStatus, fitted_levels: Sequence[int]) -> None:
    """Report the coarseness a mixed-material fill used."""
    status.coarse_used.extend(fitted_levels)
    status.coarse_fallback |= any(level!=status.coarse_spacing for level in status.coarse_used)


def completion_deadline(mode: PatchInterior, deadline: float | None) -> float | None:
    """Adaptive search owns cancellation; mandatory checks must finish its returned incumbent.

    This applies only after construction succeeds, including requested finishing passes.
    New searches still use the original deadline, including subsequent selected regions.
    """
    return None if mode == 'ADAPTIVE' else deadline


def candidate_projection(
        guide: SurfaceGuide | DomeGuide | None, strength: float,
        boundary: tuple[tuple[float, float, float], ...], masks: tuple[int, ...],
        deadline: float | None = None) -> Callable[[Patch], ProjectedCandidate]:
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
    return project




SEAM_HINT = ('The generated layout needs an edge seam on the enabled mirror plane. '
             + 'Faces Across Mirror Plane in Allowances permits faces to span it.')



def seam_projection(project: Callable[[Patch], ProjectedCandidate] | None,
                    axes: tuple[int, ...]) -> Callable[[Patch], ProjectedCandidate]:
    """Reject disallowed physical layouts before they participate in ranking."""
    def checked(patch: Patch) -> ProjectedCandidate:
        result = ProjectedCandidate(patch) if project is None else project(patch)
        return replace(result, valid=result.valid and preserves_seam(result.patch, axes))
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
        guide = DomeGuide.around(center, normal, tuple(flat.values()),
                                 (Vector(row) for row in points))
    return flat, guide





def construct(graph: adaptive_input.Graph, source_border: tuple[int, ...], source_faces: int,
              mode: PatchInterior, boundary: tuple[Point, ...], normal: Vector,
              guide: SurfaceGuide | DomeGuide | None, strength: float, deadline: float | None,
              status: ProjectionStatus, masks: tuple[int, ...], allow_tris: bool,
              finish_relax: bool, scoring: FitSurface | None = None) -> Construction:
    """Choose and finish a replacement from acquired geometry, including virtual source phases."""
    assert mode != 'RELAX'
    # Admission of a projected layout, for a mirrored non-Adaptive fill.
    accept: Callable[[Patch], bool] | None = None
    if status.seam_axes:
        projection = seam_projection(status.candidate_projection, status.seam_axes)
        status.candidate_projection = projection
        if mode != 'ADAPTIVE':
            def admit(patch: Patch) -> bool:
                return projection(patch).valid
            accept = admit
    count = len(source_border)
    if mode in ('GRID', 'CONCENTRIC_GRID'):
        batch_construction.require_grid_parity(count, allow_tris)
    try:
        if mode == 'ADAPTIVE':
            if status.density_factor is not None:
                rim = grid_quality.Rim.from_graph(graph, count)
                chosen = density_layout.search_owned(rim, grid_quality.graph_hints(graph, tuple(range(count))),
                                                     normal, source_faces, status.density_search_target(status.density_factor),
                                                     deadline, status, masks,graph.boundary(tuple(range(count)),deadline).outside,scoring)
                status.density_counts += ((source_faces, len(chosen.faces)),)
            else:
                candidate = adaptive_grid.choose(graph, count, normal, deadline,
                                              invariant_masks=masks, allow_tris=allow_tris,
                                              status=status)
                chosen = candidate.patch
        elif mode in ('CONCENTRIC','CONCENTRIC_GRID') and status.loops>=0:
            chosen = batch_construction.concentric(graph,tuple(range(count)),normal,
                mode=='CONCENTRIC_GRID',deadline,masks=masks,accept=accept,
                loops=status.loops,reference=source_faces)
            if (not invariant(chosen,masks,MIRROR_DISTANCE,deadline)
                    or accept is not None and not accept(chosen)):
                raise geometry.CircleRetry('The requested concentric loops do not fit this surface.')
            status.fitted_loops = status.loops
        elif mode == 'GRID' and count % 2:
            candidate = adaptive_grid.search_mixed_input(
                graph, tuple(range(count)), normal, deadline, invariant_masks=masks,
                project=status.candidate_projection)
            chosen = candidate.patch
        else:
            chosen, alternate = batch_construction.repair(
                graph, tuple(range(count)), normal, mode, deadline,
                allow_tris=allow_tris, masks=masks, accept=accept)
            status.alternate_layout |= alternate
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
    chosen = batch_patch.finish(chosen, boundary, normal, guide, strength, status, masks,
                                final_deadline)
    relaxed = relax_fill(chosen,masks,final_deadline,status) if finish_relax else None
    return Construction(chosen, relaxed)


def relax_routed(plan: FacePlan, deadline: float | None,
                 status: ProjectionStatus, goal: GoalShape,
                 constraints: Constraints | None) -> Region:
    """Python Code Only's Relax of face-stepped patches; the engine relaxes them in `engine_relax`."""
    data = plan.data
    data.index()
    positions: dict[int, tuple[float, float, float]] = {}
    all_faces: set[int] = set()
    all_rims: set[int] = set()
    rings = {frozenset(ring) for ring, _ in plan.regions}
    if len(rings) > 1:
        if constraints is None:
            raise geometry.SeparatePatches('Select one connected patch, or mirrored copies of it.')
        first = plan.regions[0][0]
        images = [{mask: other for other, mask in constraints.orbit(v)} for v in first]
        shared = set(images[0]).intersection(*(set(image) for image in images[1:]))
        related = {frozenset(image[mask] for image in images) for mask in shared}
        if not rings <= related:
            raise geometry.SeparatePatches('Select one connected patch, or mirrored copies of it.')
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
                guide = DomeGuide.around(center, normal, tuple(boundary), points)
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


def relaxation_failure(error:ValueError,constraints:Constraints | None,status:ProjectionStatus,
                       count:int) -> Never:
    engine=current_engine()
    assert engine is not None
    details=failure_details(error)
    progress=(details.projection_status or (0,0))
    status.missed+=progress[0]
    status.outside+=progress[1]
    status.conformed+=details.conformed
    try:
        if details.symmetry_mismatch:
            raise SymmetryMismatch(str(error)) from error
        if constraints is not None:
            constraints.refused(error)
        if isinstance(error,engine.SolveError):
            raise batch_boundary.native_refusal(error) from error
        if isinstance(error,engine.ReflectionError):
            raise geometry.native_reflection_failure(error) from error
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
            'Placing the rim on its exact mirror position would move hidden geometry. Show Problem '
            + 'Vertices selects the affected rim vertices. Reveal their faces or enable Ignore Symmetry.',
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
                + failure.message+' Show Problem Vertices selects that face. Enable Ignore Symmetry '
                + 'to skip mirrored rim placement.', set(corners))
    return moved


def relax_regions(data: MeshData, regions: list[tuple[tuple[int, ...], set[int]]],
                  positions: dict[int, Vector], constraints: Constraints | None,
                  deadline: float | None,
                  status: ProjectionStatus, goal: GoalShape,
                  guide: SurfaceGuide | None = None) -> Region:
    """Complete disjoint fixed-rim Relax components against one immutable source phase.

    This is Python Code Only's Relax; the engine relaxes them in `engine_relax`.
    """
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
