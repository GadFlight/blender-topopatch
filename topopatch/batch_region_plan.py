# SPDX-License-Identifier: CC0-1.0
"""Owned disk-region validation and complete construction/relaxation plans on the patch's surface."""
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass
from functools import partial
from typing import Literal, Never, final, override
import numpy as np
from mathutils import Vector
from mathutils.geometry import normal as polygon_normal
from .batch_data import MeshData, integer_list, placed
from .batch_regions import Region as SourceRegion
from .batch_face_steps import Plan as FacePlan
from .batch_constraints import Constraints
from .attributes import Donor
from .patch_application import Region
from .adaptive_topology import Patch
from .candidate_symmetry import invariant, preserves_seam
from .geometry_core import check_deadline
from .batch_arrays import Maps, Integers
from .symmetry import MIRROR_DISTANCE, reflected, SymmetryMismatch
from .symmetric_regions import MaskMapping
from .analysis_engine import failure_details, NativeExpansion, current_engine
from .surface import (GoalShape, ProjectionStatus)
from .fill_settings import AUTOMATIC, SIMPLE, Automatic, Level, Loops, Reference, Scan, row_spacing
from . import band_sectors
from . import batch_face_checks
from . import batch_outward
from . import batch_patch
from . import batch_trials as trials
from . import geometry
from . import goal_surface
from . import batch_boundary
from . import source_repair
from . import batch_surface_rows
from . import material_contest
from . import density_policy
from . import fill_refinement
from .batch_band_layout import replacement, rim_maps

type PatchInterior = Literal['RELAX', 'GRID', 'ADAPTIVE', 'CONCENTRIC', 'CONCENTRIC_GRID']
type Donors = Callable[[tuple[int, ...]], Donor]


@dataclass(frozen=True)
class RowOptions:
    """Surface-row request; `labels` is empty for one material."""
    labels: tuple[int,...]
    factor: float | None
    spacing: int


@dataclass(frozen=True, slots=True)
class InsetOptions:
    """Inset rows to fit: quads throughout or a center face, how many rings, and whether one
    triangle may even out an odd rim."""
    grid: bool
    loops: Loops
    tris: bool


@dataclass(frozen=True)
class Request:
    """What one replacement or relaxation was asked to do.

    Planning never changes it: a shaped goal or a recovery trial derives a new request
    with `replace`. Per-attempt state (deadline, status, constraints, donors, positions)
    stays in separate arguments.
    """
    mode: PatchInterior
    goal: GoalShape = 'ORIGINAL'
    allow_tris: bool = False
    # The remaining fields are read only by `batch_rebuild`: surroundings and recovery.
    surrounding_layers: int = 0
    relax_boundary: bool = False
    tangent_surroundings: bool | None = None
    allow_boundary_adaptation: bool = False
    cleanse_border: bool = False
    allow_hidden_border: bool = False

    material_scale: float = 1.
    # Rows shared by several materials are tried before each material is refilled by itself.
    # Cleared once such rows failed finishing.
    shared_rows: bool = True
    # This fill is one coarseness level compared beside others (native: not `inset_grid_fallback`).
    level_compared: bool = False
    density_walk: density_policy.WalkInterval | None = None
    material_slots: Integers | None = None
    material_maps: Maps = ()

    def odd_density(self, status: ProjectionStatus, count: int) -> bool:
        """Whether this Density planner can fit a single triangle on an odd rim."""
        return bool(count%2 and self.allow_tris and status.inset_density
                    and status.density_factor is not None)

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


def exported(layout: Patch | NativeExpansion, boundary: int) -> Patch:
    if isinstance(layout, Patch):
        return layout
    return Patch.from_owned(boundary,layout)


# The refusal of a patch whose holes could not be covered before planning.
OPEN_HOLE = ('A hole in this patch meets its border or another hole in a way Topopatch cannot '
             'follow. Fill that hole first, or select an area without it.')


NO_SURFACE_LAYOUT = "No layout on the patch's surface fits this border."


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


def inspect_source(data: MeshData, regions: Sequence[SourceRegion], mode: PatchInterior,
                   deadline: float | None, status: ProjectionStatus) -> None:
    """Report the faces a request takes in beside the selection, and refuse a surface it cannot
    follow (native `region_route::inspect_source`)."""
    check_deadline(deadline, 'inspecting the patch')
    flags = data.source.flags
    selected_faces = set(integer_list(
        np.flatnonzero( flags['.select_poly'] & ~flags['.hide_poly']).astype(np.int32)))
    if len(selected_faces) > 0:
        repaired_faces = {f for region in regions for f in region.faces}
        included = len(repaired_faces - selected_faces)
        # A count recorded before the faces were reselected for planning stands.
        if included or not status.included_faces:
            status.included_faces,status.repair_faces = included,len(repaired_faces)
    missing = any(has_holes(data, region.ring, set(region.faces)) for region in regions)
    if mode != 'RELAX':
        if missing:
            raise geometry.CircleRetry(OPEN_HOLE)
        return
    if missing:
        raise geometry.CircleRetry('Relax Patch cannot fill missing faces. Use Topopatch '
                                  + 'to rebuild the patch across its holes.')
    zero_area: set[int] = set()  # Corner rows of zero-area source faces.
    for region in regions:
        check_deadline(deadline, 'checking the original surface')
        faces = sorted(region.faces)
        areas = batch_outward.PolygonTable(
            [data.corners(f) for f in faces],
            np.empty(0, dtype=np.int32)).face_geometry(data.source.positions).areas
        zero_area.update(v for f, area in zip(faces, areas.tolist(), strict=True)
                         if area == 0 for v in integer_list(data.corners(f)))
    if zero_area:
        # Relax keeps these faces, so they cannot guide it. A replacement drops them.
        raise geometry.PatchProblem.from_indices('Some original faces have zero area. '
            + 'These faces cannot guide the replacement surface. Show Problem Vertices selects their vertices. '
            + 'A replacement Interior can rebuild them while '
            + 'keeping the rim.', zero_area)


def check(data: MeshData, ring: tuple[int, ...], faces: set[int], normal: Vector,
          positions: dict[int, Vector],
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
    attached = {
        v for v in interior if any( f not in faces for f in integer_list(data.vertex_faces.at(v)))}
    if attached:
        raise geometry.PatchProblem.from_indices('Vertices inside this patch also connect to faces outside it. Removing '
            + 'them would tear the other surface. Show Problem Vertices selects them. Delete the '
            + 'attached faces, or select those faces and use Mesh > Split > Selection to detach '
            + 'them.', attached)
    wires = {v for v in interior if any(
        len(data.edge_faces.at(e)) == 0 for e in integer_list(data.vertex_edges.at(v)))}
    if wires:
        raise geometry.PatchProblem.from_indices('Loose edges with no faces attach inside this patch. Replacing their '
            + 'attachment vertices would delete those edges too. Show Problem Vertices selects '
            + 'their attachment points so you can decide whether those edges should remain.',
            wires)


@dataclass(frozen=True)
class CapturedRelax:
    """A captured Relax region and the source vertex of each of its rows, rim first."""
    relax: batch_patch.Relax
    rows: tuple[int, ...]

    def smooth(self, deadline: float | None, maps: tuple[MaskMapping[int], ...]) -> dict[int, Vector]:
        """Where smoothing moves each source vertex."""
        return {self.rows[i]: p for i, p in self.relax.smooth(deadline, maps).items()}


def capture_relax(data: MeshData, ring: tuple[int, ...], faces: set[int], deadline: float | None,
                  masks: tuple[int, ...] = (), *,
                  positions: dict[int, Vector] | None = None, protected: set[int] | None = None,
                  physical: bool = False) -> CapturedRelax:
    """Capture the resolved region `faces`. Smoothing on its own surface needs no plane."""
    geometry.check_deadline(deadline, 'relaxing the completed patch')
    data.index()
    vertices = {v for f in faces for v in integer_list(data.corners(f))}
    rows = ring+tuple(sorted(vertices-set(ring)))
    indices = {v: i for i, v in enumerate(rows)}
    proposed = positions or {}
    points = [placed(data, v, proposed) for v in rows]
    if physical:
        center, normal = Vector(), Vector()
    else:
        frame = batch_patch.plane(points[:len(ring)], set(ring))
        center = frame.center
        normal = batch_patch.facing(points[:len(ring)], frame.normal, deadline, masks, set(ring))
    check(data, ring, faces, normal, proposed, faces)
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
        tuple(source.flags['.hide_poly'].item(f) for f in sorted(faces)), rows,
        (center.x, center.y, center.z), (normal.x, normal.y, normal.z))
    return CapturedRelax(captured, rows)


def plan(data: MeshData, ring: tuple[int, ...], faces: set[int], request: Request,
         deadline: float | None, status: ProjectionStatus, capture: Donors, *,
         masks: tuple[int, ...] = (), positions: dict[int, Vector] | None = None) -> Region:
    """Plan a replacement of one region on the surface of its faces."""
    geometry.check_deadline(deadline, 'planning the patch')
    mode, allow_tris = request.mode, request.allow_tris
    assert mode != 'RELAX'
    if len(ring)%2 and not allow_tris and mode in ('ADAPTIVE','GRID','CONCENTRIC_GRID'):
        if mode=='ADAPTIVE':
            geometry.require_even(len(ring))
        geometry.require_grid_parity(len(ring),False)
    positions = positions or {}
    seam_axes = status.seam_axes
    if seam_axes:
        rim = [placed(data,v,positions) for v in ring]
        if any(min(a[axis],b[axis]) < -MIRROR_DISTANCE and max(a[axis],b[axis]) > MIRROR_DISTANCE
               for a,b in zip(rim,rim[1:]+rim[:1]) for axis in seam_axes):
            error = geometry.CircleRetry('A fixed rim edge crosses the mirror plane.',
                                         reasons=geometry.Reason.SEAM_CROSSING)
            advise_seam(error)
            raise error
    boundary_quad = (mode in ('GRID', 'ADAPTIVE') and len(ring) == 4 and bool(faces)
                     and status.density_factor is None)
    mixed = request.mixed(faces)
    inset: InsetOptions | None = None
    if faces and not mixed:
        if mode in ('CONCENTRIC','CONCENTRIC_GRID'):
            inset=InsetOptions(mode=='CONCENTRIC_GRID',status.loops,allow_tris)
        elif mode=='GRID' and not boundary_quad:
            inset=InsetOptions(True,0,allow_tris)
        elif len(ring)%2 and allow_tris and status.density_factor is None:
            # With an odd rim, one triangle leaves an even boundary for the surface grid.
            inset=InsetOptions(True,AUTOMATIC,True)
    row_options: RowOptions | None = None
    fitted: Patch | None = None
    materials: tuple[int,...] | None = None  # The fitted faces' slots, when they differ.
    inset_loops: int | None = None
    density_wanted: float | None = None
    if request.odd_density(status,len(ring)) and faces and not mixed:
        assert status.density_factor is not None
        density_wanted=len(faces)*status.density_search_target(status.density_factor)
    if mode=='ADAPTIVE' and faces and len(ring)%2==0 and (request.shared_rows or not mixed):
        slots=request.material_slots
        labels=() if slots is None else tuple(slots.item(f) for f in sorted(faces))
        factor=None if status.density_factor is None else status.density_search_target(status.density_factor)*request.material_scale
        row_options=RowOptions(labels,factor,
                     row_spacing(status.coarseness))

    direct: Patch | None = None
    data.index()
    boundary = {v: placed(data, v, positions).copy() for v in ring}
    try:
        if inset and all(data.source.flags['.select_poly'].item(f) for f in faces):
            center, normal = Vector(), Vector()
        else:
            frame = batch_patch.plane(list(boundary.values()), set(ring))
            center, normal = frame.center, frame.normal
    except geometry.PatchProblem as error:
        error.vertices = ring
        raise
    check(data, ring, faces, normal, positions, None)
    if boundary_quad:
        # Every output position is fixed by the rim.
        direct = batch_patch.checked(Patch(4, tuple((p.x, p.y, p.z)
            for p in boundary.values()), ((0, 1, 2, 3),)), normal, deadline)
        if direct is not None and (not preserves_seam(direct, seam_axes)
                or not invariant(direct, masks, MIRROR_DISTANCE, deadline)):
            direct = None
    prepared=data.updated({v:(p.x,p.y,p.z) for v,p in positions.items()}) if positions else data
    if inset is not None:
        try:
            fitted_inset=batch_surface_rows.manual_inset(prepared,ring,faces,inset.grid,
                inset.loops,masks,seam_axes,deadline,inset.tris)
            inset_layout,inset_loops=fitted_inset.layout,fitted_inset.loops
        except geometry.CircleRetry as error:
            refused=batch_face_checks.summarize(error,batch_face_checks.INSET_FACE_FAILURE)
            if refused is error:
                raise
            raise refused from error
        fitted=inset_layout
    if density_wanted is not None:
        odd=batch_surface_rows.odd_inset(prepared,ring,faces,AUTOMATIC,masks,seam_axes,
            deadline,density_wanted)
        status.search_limited |= odd.limited
        fitted=odd.inset.layout
    if row_options is not None and direct is None:
        labels,density,spacing=row_options.labels,row_options.factor,row_options.spacing
        target_area = (status.density_unit_area/status.density_factor
                       if status.inset_density and status.density_factor
                       and status.density_unit_area is not None
                       and (status.density_recovery is None or status.density_recovery.offset==0)
                       else None)
        walk=request.density_walk
        bounds=None if walk is None else density_policy.DensityBounds(
            status.density_search_target(walk.bounds.lower),status.density_search_target(walk.bounds.upper))
        token=batch_surface_rows.row_interval.set(bounds)
        grid_token=batch_surface_rows.grid_interval.set(bounds)
        whole_token=batch_surface_rows.whole_grid.set(True)
        # Adaptive Fill falls back to the inset grid when its rows refuse (native
        # `recovery_disk::adaptive_rows`); a density request keeps the rows' refusal.
        grid_fallback=not mixed and density is None
        rows_refusal: geometry.CircleRetry | geometry.CalculationLimit | None=None
        try:
            rows_py=batch_surface_rows.build(prepared,ring,faces,center,normal,list(labels),
                                             masks,seam_axes,density,spacing,deadline,
                                             target_area=target_area)
        except geometry.CircleRetry as error:
            if not mixed and not grid_fallback:
                raise
            rows_py,rows_refusal=None,error
        except geometry.CalculationLimit as error:
            if not grid_fallback:
                raise
            rows_py,rows_refusal=None,error
        finally:
            batch_surface_rows.row_interval.reset(token)
            batch_surface_rows.grid_interval.reset(grid_token)
            batch_surface_rows.whole_grid.reset(whole_token)
        if rows_py is None and grid_fallback:
            try:
                grid_inset=batch_surface_rows.manual_inset(
                    prepared,ring,faces,True,AUTOMATIC,masks,seam_axes,deadline,allow_tris)
                inset_loops=grid_inset.loops
                fitted=grid_inset.layout
            except geometry.CircleRetry as error:
                if (isinstance(rows_refusal,geometry.CircleRetry)
                        and str(rows_refusal)==batch_face_checks.ROWS_FACE_FAILURE
                        and batch_face_checks.summarize(error,batch_face_checks.INSET_FACE_FAILURE)
                        is not error):
                    raise geometry.CircleRetry(batch_face_checks.ADAPTIVE_FACE_FAILURE) from error
                if rows_refusal is not None:
                    raise rows_refusal from error
        if rows_py is not None:
            fitted,materials=rows_py.layout,rows_py.slots if labels else None
            if not mixed and density is None and isinstance(status.coarseness,Automatic) and not fill_refinement.first_only.get():
                try:
                    stop=fill_refinement.deadline(deadline)
                    grid_inset=batch_surface_rows.manual_inset(
                        prepared,ring,faces,True,AUTOMATIC,masks,seam_axes,stop,allow_tris)
                    if batch_surface_rows.prefer_grid(prepared,ring,faces,grid_inset.layout,
                                                      rows_py.layout,stop):
                        fitted,materials=grid_inset.layout,None
                        inset_loops=grid_inset.loops
                except (geometry.CircleRetry,geometry.CalculationLimit):
                    pass
    if fitted is None and direct is None and not mixed:
        raise geometry.CircleRetry(NO_SURFACE_LAYOUT)
    vertices = {v for f in faces for v in integer_list(data.corners(f))}
    interior = vertices-set(ring)
    edges = {e for f in faces for e in integer_list(data.face_edges(f))}
    barriers = {e for a, b in zip(ring, ring[1:]+ring[:1])
                for e in integer_list(data.vertex_edges.at(a))
                if b in (data.source.edges.item(e, 0), data.source.edges.item(e, 1))}
    counts = {e: 1+sum(f not in faces for f in integer_list(data.edge_faces.at(e)))
              for e in barriers}
    donor = capture(tuple(sorted(faces)))
    result = Region(ring, tuple(sorted(faces)), tuple(sorted(edges-barriers)),
                    tuple(sorted(interior)), counts, {}, donor=donor)
    try:
        if positions:
            # Prepared rim positions move the donor too.
            donor.reposition(sorted(vertices), positions)
        if fitted is not None:
            result.layout,result.materials=fitted,materials
            result.shared_rows=mixed
            if mode=='GRID' and status.coarseness is SIMPLE:
                status.coarse_used.append(SIMPLE)
            elif mode in ('CONCENTRIC','CONCENTRIC_GRID') and inset_loops is not None:
                # Automatic Loops reports the count it settled on.
                status.fitted_loops=inset_loops
            if row_options is not None and row_options.factor is None:
                status.coarse_used.append(row_options.spacing)
        elif mixed:
            assert request.material_slots is not None
            plan_material(prepared,ring,faces,request,deadline,status,capture,result,masks,request.material_slots)
        else:
            result.layout = direct
        return result
    except BaseException:
        result.free()
        raise


def plan_material(data: MeshData, ring: tuple[int,...], faces: set[int], request: Request,
                  deadline: float | None, status: ProjectionStatus, capture: Donors,
                  result: Region, masks: tuple[int,...], slots: Integers) -> None:
    mode,allow_tris = request.mode,request.allow_tris
    density = status.density_factor
    walk = request.density_walk
    options = material_contest.Options(
        mode=mode,loops=status.loops,
        density=None if density is None else density_policy.DensityRequest(density,status.scan),
        trial_factor=1. if density is None else status.density_search_target(density)*request.material_scale,
        reference=Reference.BORDER if density is None else Reference.SOURCE,
        allow_tris=allow_tris,axes=status.seam_axes,coarseness=status.coarseness,
        # Only Alt Density (Density without inset rings) compares rectangular layouts.
        inset=density is None or status.inset_density,
        level_compared=request.level_compared,walk=None if walk is None else density_policy.WalkOrigin(
            status.density_search_target(walk.origin.station),walk.origin.direction),
        interval=None if walk is None else density_policy.DensityBounds(
            status.density_search_target(walk.bounds.lower),status.density_search_target(walk.bounds.upper)))
    fit = MaterialFit(request,status,capture)
    rim = [data.point(v) for v in ring]
    frame = batch_patch.plane(rim,set(ring))
    center, normal = frame.center, frame.normal
    disk = material_contest.MaterialDisk(data,ring,frozenset(faces),fit,center,normal)
    ordered = sorted(faces)
    labels = [slots.item(f) for f in ordered]
    chosen = disk.contest(labels,masks,request.material_maps,None,options,deadline,allow_tris)
    result.layout,result.materials = chosen.fill.layout,chosen.fill.slots
    status.search_limited |= chosen.limited
    apply_material_use(status,chosen.used)


class MaterialFit(material_contest.Fit):
    """Fit material domains with this module's single-material planner (native
    `material_fit` and `band_build::prepare`)."""
    def __init__(self, request: Request, status: ProjectionStatus, capture: Donors) -> None:
        self.request: Request = request
        self.status: ProjectionStatus = status
        self.capture: Donors = capture

    def state(self, options: material_contest.Options) -> ProjectionStatus:
        local = self.status.snapshot()
        local.search_limited = False
        local.density_factor = None if options.density is None else options.density.factor
        local.scan = Scan.EXACT
        local.density_recovery = local.density_image_counts = None
        local.density_unit_area = None
        local.loops = options.loops
        local.coarseness = options.coarseness
        local.coarse_used.clear()
        return local

    @override
    def domain(self, data: MeshData, border: tuple[int,...], members: set[int],
               masks: tuple[int,...], selected: set[int] | None,
               options: material_contest.Options,
               deadline: float | None) -> material_contest.DiskFit:
        if options.mode=='ADAPTIVE':
            return material_contest.adaptive_domain(data,border,members,masks,options,deadline)
        # Simple Fill and the Inset modes fit their rows once, as on a whole disk.
        grid = options.mode!='CONCENTRIC'
        loops = 0 if options.mode=='GRID' else options.loops
        level = SIMPLE if options.mode=='GRID' else None
        n = len(border)
        # The inset rows are fitted first, as the native disk preparation fits them.
        rows = batch_surface_rows.manual_inset(data,border,members,grid,
            loops,masks,options.axes,deadline,
            options.allow_tris,direct=options.mode=='CONCENTRIC_GRID' and options.density is not None and loops==0).layout
        odd_density = (options.density is not None and options.inset and options.allow_tris
                       and n%2==1)
        if n%2 and options.density is not None and not odd_density:
            raise geometry.CircleRetry(geometry.odd_density_message(len(border)))
        if n%2 and options.density is None and grid and not options.allow_tris:
            geometry.require_grid_parity(n,False)
        if options.mode=='GRID' and n==4:
            # A single quad needs no surface samples.
            normal = batch_patch.plane([data.point(v) for v in border],set(border)).normal
            points = tuple((p.x,p.y,p.z) for p in map(data.point,border))
            quad = batch_patch.checked(Patch(4,points,((0,1,2,3),)),normal,deadline)
            if quad is not None and invariant(quad,masks,MIRROR_DISTANCE,deadline):
                return material_contest.DiskFit(quad,level,False)
        limited = False
        if odd_density:
            odd = batch_surface_rows.odd_inset(data,border,members,AUTOMATIC,masks,
                options.axes,deadline,options.trial_factor*len(members))
            rows,limited = odd.inset.layout,odd.limited
        if (options.mode=='CONCENTRIC_GRID' and loops==0 and options.density is not None):
            rows = batch_surface_rows.retarget_cap(data,border,members,rows,
                options.trial_factor*len(members),masks,options.axes,deadline)
        return material_contest.DiskFit(rows,level,limited)

    @override
    def band(self, data: MeshData, loops: list[list[int]], members: set[int],
             fixed: dict[int,dict[int,int]], maps: material_contest.Maps,
             options: material_contest.Options, rows: int | None,
             deadline: float | None) -> material_contest.DiskFit:
        local = self.state(options)
        # The band counts faces toward the domain's share (native `band_build::prepare`).
        local.inset_density = options.density is not None
        # The first join needs every material. A mandatory band may need
        # most of the time even when the remaining domains are cheap.
        stop = deadline if local.inset_density else fill_refinement.fraction(deadline,.25)
        rings = tuple(map(tuple,loops))
        record = replacement(data,rings,frozenset(members),self.capture,stop,local,
                             {},rim_maps(rings,fixed),options.allow_tris,requested_rows=rows,
                             # Coarseness spaces a band's rows as it does a disk's.
                             density=(options.target if options.density is not None else
                                      options.target.spaced(row_spacing(options.coarseness))),
                             sectors=band_sectors.contender,alternate_rows=False,widen=False,
                             source_maps=maps,meet_target=True)
        try:
            assert record.layout is not None
            level = row_spacing(options.coarseness) if options.mode=='ADAPTIVE' and options.density is None else None
            return material_contest.DiskFit(record.layout,level,local.search_limited)
        finally:
            record.free()


def apply_material_use(status: ProjectionStatus, fitted_levels: Sequence[Level]) -> None:
    """Report the coarseness a mixed-material fill used."""
    status.coarse_used.extend(fitted_levels)
    status.coarse_fallback |= any(level!=status.coarseness for level in status.coarse_used)


SEAM_HINT = ('The generated layout needs an edge seam on the enabled mirror plane. '
             + 'Faces Across Mirror Plane in Allowances permits faces to span it.')


@final
class Smoothed:
    """Where smoothing moved each finished region's vertices (Rust `region_relax::Smoothed`).

    A region that mirrors an earlier one takes that one's result, reflected: smoothing it on
    its own splits its quads differently and leaves the two sides apart.
    """

    def __init__(self, data: MeshData, constraints: Constraints | None,
                 regions: Iterable[SourceRegion]) -> None:
        self.data, self.constraints = data, constraints
        self.patches = [goal_surface.Patch((region.ring,), frozenset(region.faces))
                        for region in regions]
        self.finished: list[dict[int, Vector]] = []

    def next(self, smooth: Callable[[], dict[int, Vector]]) -> dict[int, Vector]:
        """The next region's result: mirrored from an earlier one, otherwise from `smooth`."""
        image = (None if self.constraints is None else goal_surface.Image.find(
            self.data, self.constraints, self.patches, len(self.finished)))
        self.finished.append(smooth() if image is None else {
            image.rows[v]: Vector(reflected(p, image.mask))
            for v, p in self.finished[image.earlier].items()})
        return self.finished[-1]


def relax_routed(plan: FacePlan, deadline: float | None, constraints: Constraints | None) -> Region:
    """Python Code Only's Relax of face-stepped patches; the Rust helper relaxes them through `engine_relax`."""
    data = plan.data
    data.index()
    positions: dict[int, tuple[float, float, float]] = {}
    all_faces: set[int] = set()
    all_rims: set[int] = set()
    rings = {frozenset(region.ring) for region in plan.regions}
    if len(rings) > 1:
        others = batch_boundary.smaller_patches(data, [region.faces for region in plan.regions])
        if constraints is None:
            raise geometry.SeparatePatches('Select one connected patch, or mirrored copies of it.', others)
        first = plan.regions[0].ring
        images = [constraints.orbit(v).by_mask() for v in first]
        shared = set(images[0]).intersection(*(set(image) for image in images[1:]))
        related = {frozenset(image[mask] for image in images) for mask in shared}
        if not rings <= related:
            raise geometry.SeparatePatches('Select one connected patch, or mirrored copies of it.', others)
    smoothed = Smoothed(data, constraints, plan.regions)
    for number, region in enumerate(plan.regions, 1):
        ring, faces = region.ring, region.faces
        try:
            vertices = {v for f in faces for v in integer_list(data.corners(f))}
            masks = () if constraints is None else constraints.boundary_masks(ring)
            data.index()
            protected = ({v for v in vertices if data.hidden_geometry.item(v)}
                         if constraints is None else constraints.protected(vertices))
            if protected:
                raise batch_boundary.hidden_contact(data, protected)
            protected.update(v for v in vertices if data.open_rim.item(v))
            maps = () if constraints is None else constraints.invariants(ring, set(faces))
            if len(maps) != len(masks):
                # The border matches its mirror, but the faces inside do not.
                raise geometry.CircleRetry('The patch has no matching layout across the enabled mirror axes.')
            captured = capture_relax(data, ring, set(faces), deadline, masks,
                                     protected=protected,physical=True)
            result = smoothed.next(partial(captured.smooth, deadline, maps))
            positions.update((v, (p.x, p.y, p.z)) for v, p in result.items())
            all_faces.update(faces)
            all_rims.update(ring)
        except geometry.CircleRetry as error:
            number_patch(error,number,len(plan.regions))
            raise
    return Region(tuple(sorted(all_rims)), tuple(sorted(all_faces)), (), (), {}, positions)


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
    if (progress:=details.projection_status) is not None:
        status.missed+=progress.missed
        status.outside+=progress.outside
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
    # Compare as tuples: Vectors one rounding step apart compare equal.
    moved = {row: target for row, target in targets.items() if tuple(target) != tuple(data.point(row))}
    if not moved:
        return {}
    data.index()
    large = aligned(data, moved)
    hidden = {row for row in large if data.hidden.item(row)}
    if hidden:
        raise geometry.PatchProblem.from_indices(
            'Placing the rim on its exact mirror position would move hidden geometry. Show Problem '
            + 'Vertices selects the affected rim vertices. Reveal their faces or enable Ignore Symmetry.',
            hidden)
    # Rounding differences stay where exact placement would touch hidden geometry or a
    # neighboring face that cannot take it: those pairs already match.
    moved = {row: p for row, p in moved.items() if not data.hidden.item(row)}
    if not moved:
        return {}
    kept: set[int] = set()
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
            if large.isdisjoint(corners):
                kept.update(corners)
                continue
            if geometry.polygon_failure(original, polygon_normal(original), trials.area(original),
                                        deadline) is not None:
                raise geometry.PatchProblem.from_indices(
                    'A face next to the rim is already damaged, so the rim cannot take its exact '
                    + 'mirror position: '+failure.message+' Show Problem Vertices selects that face. '
                    + 'Repair it or enable Ignore Symmetry to skip mirrored rim placement.', set(corners))
            raise geometry.PatchProblem.from_indices(
                'Placing the rim on its exact mirror position would damage a face next to it: '
                + failure.message+' Show Problem Vertices selects that face. Enable Ignore Symmetry '
                + 'to skip mirrored rim placement.', set(corners))
    return {row: p for row, p in moved.items() if row not in kept}


def aligned(data: MeshData, moved: dict[int, Vector]) -> set[int]:
    """The vertices exact placement visibly aligns.

    Each vertex of a mismatched pair moves half their distance, so a smaller move joins a
    pair that already matches.
    """
    return {row for row, p in moved.items() if (p-data.point(row)).length > .5*MIRROR_DISTANCE}


def relax_regions(data: MeshData, regions: Sequence[SourceRegion],
                  positions: dict[int, Vector], constraints: Constraints | None,
                  deadline: float | None,
                  status: ProjectionStatus) -> Region:
    """Complete disjoint fixed-rim Relax components against one immutable source phase.

    This is Python Code Only's Relax; the Rust helper relaxes them through `engine_relax`.
    """
    data.index()
    coordinates: dict[int, tuple[float, float, float]] = {}
    initial = dict(positions)
    smoothed = Smoothed(data, constraints, regions)
    for number, region in enumerate(regions, 1):
        ring, faces = region.ring, set(region.faces)
        try:
            maps = () if constraints is None else constraints.invariants(ring, faces)
            masks = tuple(entry.mask for entry in maps)
            targets = (constraints.ring_positions(ring, initial)
                       if constraints is not None and masks else {})
            moved = conform(data, targets, faces, deadline)
            initial.update(moved)
            coordinates.update((v, (p.x, p.y, p.z)) for v, p in moved.items())
            status.conformed += len(aligned(data, moved))
            if constraints is not None:
                constraints.check_ring(ring, masks, initial)
            vertices = {v for f in faces for v in integer_list(data.corners(f))}
            protected = ({v for v in vertices if data.hidden_geometry.item(v)}
                         if constraints is None else constraints.protected(vertices))
            if protected:
                raise batch_boundary.hidden_contact(data, protected)
            captured = capture_relax(data, ring, faces, deadline, masks, positions=initial,
                                     protected=protected, physical=True)
            relaxed = smoothed.next(partial(captured.smooth, deadline, maps))
            coordinates.update((v, (p.x, p.y, p.z)) for v, p in relaxed.items())
            initial.update(relaxed)
        except geometry.CircleRetry as error:
            if geometry.Reason.RELAX_INTERSECTION in error.reasons:
                source_repair.report_crossings(data,faces,'Relax Patch could not untangle the surface.',deadline)
            number_patch(error,number,len(regions))
            raise
    return Region(tuple(dict.fromkeys(v for region in regions for v in region.ring)),
                  tuple(sorted({f for region in regions for f in region.faces})), (), (), {},
                  coordinates)
