# SPDX-License-Identifier: CC0-1.0
"""Compose an ordinary disk replacement and its surroundings before native publication."""
from . import candidate_audit
from collections import deque
from collections.abc import Callable, Generator, Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field, replace
from time import monotonic
from typing import Literal
import numpy as np
import bpy
from math import isfinite, sqrt
from mathutils import Vector
from bmesh.types import BMesh
from .surface_nearest import nearest_point, polygon_tree
from .geometry_core import remaining_seconds
from .batch_arrays import integer_list
from .batch_data import MeshData, Preparation, CoordinatePlan
from .batch_constraints import Constraints
from .batch_regions import Band, Selection, Region as SourceRegion, edges_close_selection
from .batch_arrays import Integers
from .mesh_utils import CandidateRefusal, RefusedInput
from .attributes import Phase, FacePhase, Donor, donor
from .patch_application import Region
from . import fill_refinement, material_contest, material_plan
from . import batch_clone as clone
from .batch_region_plan import conform
from .interiors import Replacement
from .publication import Publication, evidence_parents
from .patch_result import BasePatch
from .analysis_engine import (Engine, NativeCandidateRefusal,
                              NativeCircled, NativeDensityBrowser, NativeExpansion, NativeFilled, NativeFinish,
                              NativePolygoned, NativePolygonShape, NativeRecoveryRecord,
                              NativeRegionContext, NativeRoute, NativeSolved, NativeSourceMaps,
                              current_engine, using_native, failure_details)
from .surface import GoalShape, ProjectionStatus
from . import fill_score
from .symmetry import MIRROR_DISTANCE, SourceSymmetryError
from .candidate_symmetry import reflection_maps
from . import symmetry
from . import batch_region_plan as plans
from . import mesh_snapshot as snapshots
from . import recovery_mesh as recovery
from . import batch_splice as splice
from . import batch_border as border
from .batch_relaxation import sweep_passes
from . import batch_region_input as input_regions
from . import batch_boundary as boundary
from . import geometry, physical_relax, batch_surface_rows, batch_transverse_rows
from .adaptive_topology import Patch
from . import band_sectors, batch_band_layout as band_layout, batch_bands
from . import batch_face_steps as face_steps
from . import result_quality as quality
from . import batch_area, density_policy, development, exact_patch, source_repair
from . import disk_partners
from .quad_search import shape


type DonorCache = tuple[BMesh,recovery.MeshState | None,dict[tuple[int,...],Donor]]
_trial_donors: ContextVar[DonorCache | None] = ContextVar('density_trial_donors',default=None)


@contextmanager
def density_inputs(bm: BMesh, source: recovery.MeshState | None) -> Generator[None]:
    donors: dict[tuple[int,...],Donor] = {}
    token = _trial_donors.set((bm,source,donors))
    try:
        yield
    finally:
        _trial_donors.reset(token)
        for entry in donors.values():
            entry.free()


def with_materials(request: plans.Request, bm: BMesh, source: recovery.MeshState | None) -> plans.Request:
    if source is not None and source.fallback is None:
        layer = next((layer for layer in source.layers if layer.name=='material_index'
                      and layer.domain=='FACE'),None)
        if layer is None:
            return request
        slots = np.asarray(layer.values.unpack(),dtype=np.int32)
    else:
        mesh = bpy.data.meshes.new('Topopatch material input')
        try:
            bm.to_mesh(mesh)
            slots = snapshots.material_indices(mesh)
        finally:
            bpy.data.meshes.remove(mesh)
    return replace(request,material_slots=slots) if slots.size and slots.min()!=slots.max() else request



def rebuild(bm: BMesh, request: plans.Request, deadline: float | None,
            status: ProjectionStatus, capture_base: Callable[[BasePatch], None] | None,
            selection: Selection | None, donor_source: recovery.MeshState | None,
            preparation: Preparation | None = None, constraints: Constraints | None = None,
            *, walk: tuple[float,int] | None = None) -> tuple[Replacement, int]:
    """Complete owned geometry before publication, including routed face-step regions.

    One resolution decides the route (`native_route` with the Rust helper, `python_route`
    under Python Code Only); the rest fills or relaxes what it resolved. `walk` (a density
    station and direction) asks the Rust helper for one Denser or Looser step, searched
    wholly in its band or disk fill; Python Code Only plans each target as its own request.
    """
    mode = request.mode
    goal_shape, allow_tris = request.goal, request.allow_tris
    surrounding_layers, relax_boundary = request.surrounding_layers, request.relax_boundary
    source_guide = request.guide
    selected,initial,constraints = prepared_selection(bm,selection,preparation,constraints,deadline)
    maps = constraints.maps
    if using_native():
        return engine_rebuild(bm,selected,request,constraints,preparation,status,capture_base,
                              donor_source,initial,walk,deadline)
    assert walk is None, 'Python Code Only plans each Density target through its own request'
    route = python_route(bm,selected,request,constraints,preparation,status,deadline)
    request = route.request
    if route.kind == 'BAND':
        bands = route.bands
        if mode == 'RELAX':
            result,_ = band_layout.relax_band(selected.data,bands,deadline,status,goal_shape,
                constraints,initial,(surrounding_layers,relax_boundary))
            completed, _ = complete(bm, selected, result, mode, status, deadline,
                surrounding_layers, relax_boundary, request.tangent(), [], None, initial,
                preparation, None, constraints=constraints)
            return completed, 1
        reflected,explicitly_selected = route.reflected,route.selected_bands
        mixed=any(request.mixed(faces) for _,faces in bands)
        domain_fill=mixed
        rings, _ = bands[0]
        collar_rows=(status.loops+1 if status.loops>=0 else 2) if (
            mode in ('CONCENTRIC','CONCENTRIC_GRID') and (len(rings)>2 or status.loops>=0)
        ) else None
        if not bands[0][1] and status.density_factor is not None:
            raise geometry.CircleRetry('An empty bridge has no original face count for Density. '
                                       + 'Choose Adaptive Fill and adjust Coarseness.')
        rim = tuple(v for r in rings for v in r)
        siblings = {frozenset(v for r in pair for v in r): region for pair,region in bands}
        band_masks = tuple(mask for mask,m in reflected.items() if set(m.values())==set(rim))
        if mixed:
            images=[input_regions.Image(rim,bands[0][1],0,True)]
            images.extend(input_regions.Image(tuple(mapping[v] for v in rim), siblings[frozenset(mapping.values())],
                          mask, frozenset(mapping.values()) in explicitly_selected) for mask,mapping in reflected.items())
            _ = check_mirrored_materials(selected.data,images,request.material_slots,constraints)
        if status.density_factor is not None:
            status.set_density_images(len(bands[0][1]),[len(region) for _,region in bands])
        attributes = None if donor_source is None else Phase.bind(bm, donor_source)
        def capture(faces: tuple[int, ...]) -> Donor:
            return donor(bm, set(faces), attributes)
        if domain_fill:
            result=material_band_record(selected.data,bands[0],request,status,constraints,initial,band_masks,capture,deadline)
        else:
            try:
                result=band_layout.replacement(selected.data,*bands[0],capture,deadline,status,goal_shape,
                                               initial,band_masks,allow_tris,requested_rows=collar_rows,
                                               sectors=band_sectors.contender)
            except geometry.CircleRetry as error:
                if collar_rows is None or status.loops>=0:
                    if geometry.Reason.SEAM_CROSSING in error.reasons:
                        plans.advise_seam(error)
                    raise
                result=band_layout.replacement(selected.data,*bands[0],capture,deadline,status,goal_shape,
                                               initial,band_masks,allow_tris,sectors=band_sectors.contender)
                collar_rows=1
            if collar_rows is not None and status.fitted_loops is None:
                status.fitted_loops=collar_rows-1
        copies: list[tuple[Region,bool]] = []
        try:
            if request.finish_relax:
                assert result.layout is not None
                guide = None
                if result.faces:
                    assert result.donor is not None
                    mesh = result.donor.geometry()
                    offsets = integer_list(mesh.face_offsets)
                    guide = (tuple((mesh.positions.item(i,0),mesh.positions.item(i,1),mesh.positions.item(i,2))
                                   for i in range(len(mesh.positions))),
                             tuple(tuple(integer_list(mesh.corner_vertices[a:b]))
                                   for a,b in zip(offsets,offsets[1:])))
                fixed=() if result.materials is None else material_contest.material_seam_vertices(result.layout,result.materials)
                try:
                    now=monotonic()
                    relax_stop=None if deadline is None else now+max(0.,deadline-now)*.5
                    proposal=physical_relax.smooth(result.layout,band_masks,relax_stop,fixed,source_surface=guide)
                    band_layout.validate_surface(proposal,relax_stop)
                    placed=selected.data.updated({v:(p.x,p.y,p.z) for v,p in initial.items()}) if initial else selected.data
                    if source_repair.layout_clear(placed,rim,set(result.faces),proposal,relax_stop):
                        result.relaxed=proposal
                except geometry.CalculationLimit:
                    status.search_limited=True
                except geometry.CircleRetry:
                    pass
                if result.relaxed is None:
                    status.relaxation_fraction=0.
            layout = result.relaxed or result.layout
            assert layout is not None
            if goal_shape!='ORIGINAL':
                data=selected.data.updated({v:(p.x,p.y,p.z) for v,p in initial.items()})
                layout=band_layout.shape_replacement(data,bands[0],layout,goal_shape,status,deadline)
                if result.relaxed is not None:
                    result.relaxed=layout
                else:
                    result.layout=layout
            band_layout.validate_surface(layout,None if mode=='ADAPTIVE' else deadline)
            if status.density_factor is None and mode=='ADAPTIVE':
                status.coarse_used.append(used_coarseness(status))
            for mask,mapping,target in mirrored_bands(rim,reflected):
                pair = tuple(tuple(mapping[v] for v in ring) for ring in rings)
                copy = band_layout.replacement(selected.data,pair,siblings[target],capture,
                    deadline,status,goal_shape,initial,(),allow_tris,(mask,layout))
                copy.materials=result.materials if mixed else None
                copies.append((copy,target in explicitly_selected))
        except BaseException:
            for copy,_ in copies:
                copy.free()
            result.free()
            raise
        if status.density_factor is not None:
            # Annular Euler characteristic is zero. The disk bound in finish_geometry
            # needs one more face per annulus, plus one for odd total rim parity.
            status.density_minimum += (len(rings)-1+len(rim)%2)*(1+len(copies))
        return complete(bm, selected, result, mode, status, deadline, surrounding_layers, relax_boundary, request.tangent(),
                        [], attributes, initial, preparation, capture_base,
                        additional=tuple(copies),constraints=constraints,original_surface=goal_shape=='ORIGINAL')
    resolved = route.regions
    if route.kind == 'ROUTED':
        # A face-stepped outline: its regions follow existing edges, not the selection.
        tangent = request.tangent()
        result = plans.relax_routed(face_steps.Plan(selected.data,resolved),deadline,status,goal_shape,
                                    constraints)
        completed, _ = complete(bm, Selection(selected.data), result, mode, status, deadline,
            surrounding_layers, relax_boundary, tangent, [], None, {}, None, None,
            constraints=constraints)
        assert completed.coordinates is not None
        coordinates = {row: Vector(point) for row, point in zip(
            integer_list(completed.coordinates.indices),
            completed.coordinates.positions.tolist(), strict=True)}
        border.validate_coordinates(selected.data, coordinates, deadline)
        return completed, len(resolved)
    if route.kind == 'RELAX':
        goal_shape, tangent = request.goal, request.tangent()
        result = plans.relax_regions(selected.data,
            [(ring, set(faces)) for ring, faces in resolved], initial,
            constraints, deadline, status, goal_shape, source_guide)
        completed, _ = complete(bm, selected, result, mode, status, deadline, surrounding_layers,
            relax_boundary, tangent, [], None, initial, preparation, None,
            constraints=constraints)
        return completed, route.count
    images = list(route.images)
    others = mirrored_primaries(selected.data,images)
    if not others:
        return fill_disk(bm,selected,images,maps,request,deadline,status,capture_base,
                         donor_source,preparation,constraints,initial)
    # Mirror images that agree within rounding give perceptually identical fills, but
    # float decisions near search thresholds can still differ between them. Planning from
    # a fixed image makes the result independent of which one the user selected.
    # Corner-order triangulation and relaxation are not mirror-exact either, so a plan
    # from one image can cross its reflection where another's does not: the others
    # follow in turn. Each image keeps its own selection, so only the user's is selected.
    before = status.snapshot()
    refused: geometry.CircleRetry | None = None
    failed = before
    for image in canonical_order(selected.data,[images[0],*others]):
        status.restore(before)
        if image is images[0]:
            try:
                return fill_disk(bm,selected,images,maps,request,deadline,status,
                                 capture_base,donor_source,preparation,constraints,initial)
            except geometry.CircleRetry as error:
                refused,failed = error,status.snapshot()
                continue
        swapped = ((image.ring,image.faces),)+tuple(
            r for r in resolved if frozenset(r[0])!=frozenset(image.ring))
        try:
            return fill_disk(bm,selected,input_regions.images(selected.data,swapped,maps,
                deadline,replacement=True),maps,request,
                deadline,status,capture_base,donor_source,preparation,constraints,initial)
        except (geometry.CircleRetry,geometry.CalculationLimit):
            continue
    assert refused is not None
    status.restore(failed)
    raise refused


def prepared_selection(bm: BMesh, selection: Selection | None, preparation: Preparation | None,
                       constraints: Constraints | None, deadline: float | None
                       ) -> tuple[Selection,dict[int,Vector],Constraints]:
    """The selection a request plans from, its prepared positions and its constraints."""
    selected = (Selection(MeshData(snapshots.capture_prepared(bm, 0)))
                if selection is None else selection)
    maps = () if constraints is None else constraints.maps
    initial: dict[int, Vector] = {}
    if preparation is not None:
        selected = Selection(preparation.apply(selected.data,
            vertex_mode='VERT' in bm.select_mode, edge_mode='EDGE' in bm.select_mode))
        initial = preparation.plan().vectors()
    return selected,initial,Constraints(selected.data, maps, deadline)


type RouteKind = Literal['BAND','DISK','RELAX','ROUTED']
ROUTE_KINDS: dict[str,RouteKind] = {'BAND':'BAND','DISK':'DISK','RELAX':'RELAX','ROUTED':'ROUTED'}
GOALS: dict[str,GoalShape] = {'ORIGINAL':'ORIGINAL','FLAT':'FLAT','DOME':'DOME'}


@dataclass(frozen=True)
class Route:
    """How a request fills its selection, decided before any fill is planned.

    `kind` is BAND (a strip between rims), DISK, RELAX (regions relaxed in place) or ROUTED
    (a face-stepped outline relaxed in place). `request` carries the decisions: a border taken by Cleanse Border or
    a hidden join permits no further border changes, a Flat fallback drops material curves
    and a decided goal replaces the requested one. The Rust helper resolves it in one call
    (`native_route`); Python Code Only makes the same decisions in `python_route`.
    """
    kind: RouteKind
    request: plans.Request
    bands: tuple[Band,...] = ()
    # Each reflected copy of the first band's rim, as its mask and vertex map.
    reflected: dict[int,dict[int,int]] = field(default_factory=dict[int,dict[int,int]])
    selected_bands: frozenset[frozenset[int]] = frozenset()
    regions: tuple[SourceRegion,...] = ()
    images: tuple[input_regions.Image,...] = ()
    hidden_join: bool = False
    count: int = 1


def native_route(found: NativeRoute, request: plans.Request, status: ProjectionStatus) -> Route:
    """The route the Rust helper resolved in a request's one call, with its status reported.

    It applies the same decisions to `request` as the Rust helper applied before its fill.
    """
    if found.cleansed is not None:
        status.included_faces,status.repair_faces = found.cleansed
    if found.cleansed is not None or found.hidden_join:
        request = replace(request,cleanse_border=False,allow_boundary_adaptation=False)
    status.hidden_border_used |= found.hidden_join
    if found.drop_materials:
        request = replace(request,material_slots=None)
    if found.goal is not None:
        goal,empty,included,repaired,disabled,folded,dome = found.goal
        status.empty_hole = empty
        # A count recorded before the faces were reselected for planning stands.
        if included or not status.included_faces:
            status.included_faces,status.repair_faces = included,repaired
        status.original_disabled |= disabled
        status.folded_source |= folded
        status.dome_disabled |= dome
        if found.refusal is not None:
            with geometry.native_call('choosing the surface goal',refusal=boundary.native_refusal):
                raise found.refusal
        request = replace(request,goal=GOALS[goal])
    return Route(ROUTE_KINDS[found.kind],request,
        bands=tuple((tuple(tuple(ring) for ring in rings),frozenset(faces)) for rings,faces in found.bands),
        reflected={mask:dict(pairs) for mask,pairs in found.reflected},
        selected_bands=frozenset(frozenset(rim) for rim in found.selected_bands),
        regions=tuple((tuple(ring),frozenset(faces)) for ring,faces in found.regions),
        images=tuple(input_regions.unpack_images(found.images)),hidden_join=found.hidden_join,
        count=found.count)


def python_route(bm: BMesh, selected: Selection, request: plans.Request, constraints: Constraints,
                 preparation: Preparation | None, status: ProjectionStatus,
                 deadline: float | None) -> Route:
    """The route of `native_route`, resolved by Python Code Only.

    Python Code Only settles an opening's goal inside its own planner, so this route
    leaves the requested goal of a disk unchanged.
    """
    mode, goal_shape, flat_for_holes = request.mode, request.goal, request.flat_fallback
    maps = constraints.maps
    bands=input_regions.bands(selected,deadline)
    if bands and mode!='RELAX' and any(len(rings)>2 and
            any(len(selected.data.edge_faces.at(e))==1 for e in boundary.Facts.capture(selected.data,set(faces)).boundary)
            for rings,faces in bands):
        bands=None
    if mode != 'RELAX' and bands is None and bm.select_mode == {'EDGE'}:
        open_rims = batch_bands.open_rims(selected.data,deadline)
        if open_rims is not None:
            bands = ((open_rims,frozenset[int]()),)
    if (bands is not None and mode != 'RELAX'
            and (goal_shape != 'ORIGINAL' or mode not in ('GRID','ADAPTIVE','CONCENTRIC','CONCENTRIC_GRID'))):
        # A rim with no face beyond it borders deleted faces. Flat and Dome rebuild such a
        # patch across its holes; only Original Surface treats it as a two-rim strip.
        def missing_inner_faces(faces: frozenset[int]) -> bool:
            if not faces:
                return False
            try:
                _ = boundary.region_boundary(selected.data,set(faces),allow_holes=True,
                                             expand=False,deadline=deadline)
            except geometry.CircleRetry:
                return False
            return True
        if all(missing_inner_faces(faces) for _,faces in bands):
            bands = None
    if bands is not None:
        if mode == 'RELAX':
            return Route('BAND',request,bands=bands)
        if request.guide is not None:
            raise geometry.CircleRetry('This band cannot be fitted to the supplied projection guide.')
        bands,reflected,explicitly_selected = resolve_reflected_bands(selected.data,bands,constraints,deadline)
        return Route('BAND',request,bands=bands,reflected=reflected,selected_bands=explicitly_selected)
    hidden_join = False
    try:
        try:
            resolved = input_regions.regions(selected,deadline,allow_holes=True,expand=False)
        except geometry.CircleRetry as strict:
            expanded = cleansed_regions(selected,request,deadline) if not maps else ()
            if expanded:
                resolved = expanded
                flags=selected.data.source.flags['.select_poly']
                status.included_faces=sum(not flags.item(f) for _,faces in resolved for f in faces)
                status.repair_faces=sum(len(faces) for _,faces in resolved)
                request = replace(request,cleanse_border=False,allow_boundary_adaptation=False)
            else:
                if (not request.allow_hidden_border or maps or mode == 'RELAX' or preparation is not None
                        or request.relax_boundary or request.surrounding_layers):
                    raise
                resolved = hidden_border_regions(selected, deadline, strict)
                request = replace(request,cleanse_border=False,allow_boundary_adaptation=False)
                hidden_join = True
                status.hidden_border_used = True
    except geometry.CircleRetry as error:
        if (preparation is not None or bm.select_mode != {'VERT'}
                or np.any(selected.data.source.flags['.select_poly'])
                or edges_close_selection(selected.data)):
            error.diagnostic = '\n'.join(filter(None,(error.diagnostic, selected.band_detail)))
            raise
        routed = face_steps.plan(selected.data,deadline,maps=maps)
        if mode == 'RELAX':
            return Route('ROUTED',request,regions=routed.regions)
        resolved = routed.regions
    if mode == 'RELAX':
        count = 1
        if len(resolved) > 1:
            images = input_regions.images(selected.data, resolved, maps, deadline)
            count = len({frozenset(image.ring) for image in images})
        goal_shape = plans.resolve_goal(selected.data,
            [(ring, set(faces)) for ring, faces in resolved], mode, goal_shape,
            flat_for_holes, deadline, status)
        return Route('RELAX',replace(request,goal=goal_shape),regions=resolved,count=count)
    images = ([input_regions.Image(*resolved[0],0,True)] if hidden_join else
              input_regions.images(selected.data,resolved,maps,deadline,replacement=True))
    if any(request.mixed(image.faces) for image in images):
        # Explicit Flat on an adjustment still needs the whole rim filled.
        ring,faces = images[0].ring,set(images[0].faces)
        if (plans.has_holes(selected.data,ring,faces) if goal_shape!='ORIGINAL' else
                flat_for_holes and plans.resolve_goal(selected.data,[(ring,faces)],mode,goal_shape,
                    flat_for_holes,deadline,status.snapshot())!='ORIGINAL'):
            request = replace(request,material_slots=None)
    return Route('DISK',request,regions=resolved,images=tuple(images),hidden_join=hidden_join)


def python_step_disk(bm: BMesh, request: plans.Request, deadline: float | None,
                     status: ProjectionStatus, selection: Selection | None,
                     preparation: Preparation | None, constraints: Constraints | None
                     ) -> tuple[Route,MeshData] | None:
    """The disk route of a Python Code Only Density step, or None for another route.

    Each target routes again in `rebuild`. This resolution supplies only the step's own
    counts and border, as `region_disk.rs` `step` passes them to `browse`. A refused
    route is left for the targets to report.
    """
    selected,_,constraints = prepared_selection(bm,selection,preparation,constraints,deadline)
    try:
        route = python_route(bm,selected,request,constraints,preparation,status.snapshot(),deadline)
    except geometry.CircleRetry:
        return None
    return (route,selected.data) if route.kind=='DISK' and route.images else None


def cleansed_regions(selection: Selection, request: plans.Request,
                     deadline: float | None) -> tuple[SourceRegion, ...]:
    if not request.cleanse_border or request.mode=='RELAX':
        return ()
    try:
        return input_regions.regions(selection,deadline,allow_holes=True,expand=True)
    except geometry.CircleRetry:
        return ()


def hidden_border_regions(selection: Selection, deadline: float | None,
                          strict: geometry.CircleRetry) -> tuple[SourceRegion, ...]:
    """A hidden neighbor may touch the join but must retain every corner."""
    try:
        resolved = input_regions.regions(selection,deadline,allow_holes=True,
                                         allow_hidden_border=True,expand=False)
    except geometry.CircleRetry:
        raise strict from None
    if len(resolved)!=1:
        raise strict
    rim,faces = resolved[0]
    data=selection.data
    data.index()
    facts=boundary.Facts.capture(data,set(faces))
    touching={v for v in facts.vertices if data.hidden_geometry.item(v)}
    if not touching or not touching.issubset(rim):
        raise strict
    return resolved


def canonical_order(data: MeshData, candidates: list[input_regions.Image]
                    ) -> list[input_regions.Image]:
    """Mutually mirrored images, the one on the positive side of every mirror axis first.

    The choice depends only on geometry, never on which image is selected.
    """
    axes = [axis for axis in range(3) if any(image.mask & (1 << axis) for image in candidates)]
    positions = data.source.positions
    def side(image: input_regions.Image) -> tuple[bool,...]:
        rim: np.ndarray[tuple[int,int],np.dtype[np.float64]] = np.asarray(
            positions[list(image.ring)],dtype=np.float64)
        return tuple(float(np.sum(rim[:,axis]))/len(rim) > MIRROR_DISTANCE for axis in axes)
    first = max(candidates,key=side)
    return [first,*(image for image in candidates if image is not first)]


def mirrored_primaries(data: MeshData, images: list[input_regions.Image]) -> list[input_regions.Image]:
    """The mirror images of a disk that can be planned from in place of the first.

    A patch that straddles the plane maps onto itself and has none. Only a rim that
    already lies on the selected rim's reflection qualifies: otherwise the selected rim
    is the one copies conform to, and a plan from another image would move it instead.
    """
    first = images[0]
    positions = data.source.positions
    seen = {frozenset(first.ring)}
    found: list[input_regions.Image] = []
    for image in images[1:]:
        key = frozenset(image.ring)
        if key in seen or image.faces & first.faces:
            continue
        seen.add(key)
        rim = list(image.ring)
        if image.mask.bit_count()%2:
            rim.reverse()
        reflected = np.array(positions[list(first.ring)],dtype=np.float64)
        for axis in range(3):
            if image.mask & (1 << axis):
                reflected[:,axis] *= -1.
        if bool(np.all(np.abs(reflected-positions[rim])<=MIRROR_DISTANCE)):
            found.append(image)
    return found


def fill_disk(bm: BMesh, selected: Selection, images: list[input_regions.Image],
              maps: tuple[tuple[int,Integers],...],
              request: plans.Request, deadline: float | None, status: ProjectionStatus,
              capture_base: Callable[[BasePatch],None] | None,
              donor_source: recovery.MeshState | None, preparation: Preparation | None,
              constraints: Constraints, initial: dict[int,Vector]) -> tuple[Replacement,int]:
    """Fill a disk planned from `images[0]` (Python Code Only; the Rust helper: `engine_disk`).

    The route has already settled the request's goal decisions (`python_route`).
    """
    region = images[0].faces
    mixed_materials = any(request.mixed(image.faces) for image in images)
    def ordinary(stop: float | None,save: Callable[[BasePatch],None] | None) -> tuple[Replacement,int]:
        return ordinary_disk(bm,selected,images,maps,stop,status,save,replace(request,cleanse_border=False),donor_source,
                             preparation,constraints,initial,mixed_materials)
    if (request.cleanse_border and region and not mixed_materials and preparation is None
            and (status.density_factor is None or status.inset_density)):
        return competing_borders(bm,selected,images,constraints,request,status,deadline,
                                 donor_source,capture_base,ordinary)
    return ordinary(deadline,capture_base)

def report_origins(engine: Engine, layouts: list[NativeExpansion]) -> None:
    """Report the generator provenance carried by the chosen layouts."""
    if development.active():
        development.event('fill_origins', decided=[origin for origin in engine.fill_origins(layouts)])


def record_layouts(rows: list[NativeRecoveryRecord]) -> list[NativeExpansion]:
    return [layout for row in rows for layout in (row[5],row[6]) if layout is not None]


def engine_records(rows: list[NativeRecoveryRecord]) -> tuple[Region,...]:
    """The engine's fitted regions as publication records."""
    return tuple(Region(tuple(ring),tuple(faces),tuple(edges),tuple(vertices),tuple(counts),{},
        layout=plans.exported(layout,len(ring)),
        relaxed=None if relaxed is None else plans.exported(relaxed,len(ring)))
        for ring,faces,edges,vertices,counts,layout,relaxed,_ in rows)


def resolve_reflected_bands(data: MeshData, bands: tuple[Band,...], constraints: Constraints,
                            deadline: float | None
                            ) -> tuple[tuple[Band,...],dict[int,dict[int,int]],frozenset[frozenset[int]]]:
    rings,faces = bands[0]
    rim = tuple(v for ring in rings for v in ring)
    siblings = {frozenset(v for ring in pair for v in ring): (pair,region) for pair,region in bands}
    explicitly_selected = frozenset(siblings)
    reflected: dict[int,dict[int,int]] = {}
    if constraints.maps:
        for v in rim:
            for other,mask in constraints.orbit(v):
                if mask:
                    reflected.setdefault(mask,{})[v]=other
    expected = {frozenset(rim),*(frozenset(mapping.values()) for mapping in reflected.values())}
    if not explicitly_selected<=expected:
        raise geometry.SeparatePatches('Select one patch at a time. Additional selected bands must match under mesh symmetry.')
    for _,mapping,target in mirrored_bands(rim,reflected):
        if target not in siblings:
            pair = tuple(tuple(mapping[v] for v in ring) for ring in rings)
            counterpart = batch_bands.reflected_band(data,pair,not faces,deadline)
            if counterpart is None:
                raise geometry.CircleRetry('No visible band lies between the reflected rims.')
            siblings[target] = pair,counterpart
    return tuple(siblings.values()),reflected,explicitly_selected


def mirrored_bands(rim: tuple[int,...], reflected: dict[int,dict[int,int]]
                   ) -> Iterator[tuple[int,dict[int,int],frozenset[int]]]:
    """Each distinct reflected copy of a band: its mask, vertex map and rim vertices."""
    seen = {frozenset(rim)}
    for mask,mapping in reflected.items():
        target = frozenset(mapping.values())
        if target not in seen:
            seen.add(target)
            yield mask,mapping,target


def used_coarseness(status: ProjectionStatus) -> int:
    """The level an Adaptive band reports: automatic bands plan at full resolution."""
    return 1 if status.coarse_auto else max(1,status.coarse_spacing)


def fit_material_coverage(data: MeshData, record: Region, masks: tuple[int,...],
                          axes: tuple[int,...], deadline: float | None, *, inset_fixed: bool
                          ) -> tuple[Patch,tuple[int,...]] | None:
    layout = record.relaxed or record.layout
    labels = record.materials
    assert layout is not None and labels is not None
    fixed = set(range(layout.boundary)).union(material_contest.material_seam_vertices(layout,labels))
    corners = {f:integer_list(data.corners(f)) for f in record.faces}
    source = batch_surface_rows.triangle_source(data,corners,
        sorted({v for face in corners.values() for v in face}))
    original = list(map(Vector,layout.points))
    marked: set[int] = set()
    pinned = [i for i,face in enumerate(layout.faces) if len(face)==4 and fixed.issuperset(face)]
    if inset_fixed and pinned:
        tree, _ = polygon_tree(layout.points,layout.faces)
        fixed_tree, fixed_rows = polygon_tree(layout.points,[layout.faces[i] for i in pinned])
        limit = batch_surface_rows.surface_tolerance.get()*sqrt(source.area/len(layout.faces))
        for index,sample in enumerate(source.samples):
            if index%64==0:
                geometry.check_deadline(deadline,'checking material surface coverage')
            gap = tree.find_nearest(sample)[3]
            if gap is not None and gap>limit:
                _,_,face,fixed_gap = nearest_point(fixed_tree,sample)
                if face is not None and fixed_gap is not None and fixed_gap<=gap+.125*limit:
                    marked.add(pinned[fixed_rows[face]])
    if marked and masks:
        maps = reflection_maps(layout,masks,MIRROR_DISTANCE,deadline)
        if maps is None:
            return None
        by_face = {frozenset(face):i for i,face in enumerate(layout.faces)}
        for mapping in maps:
            keys = [frozenset(mapping[v] for v in layout.faces[i]) for i in marked]
            marked.update(by_face[key] for key in keys if key in by_face)
    faces: list[tuple[int,...]] = []
    slots: list[int] = []
    for i,(face,label) in enumerate(zip(layout.faces,labels,strict=True)):
        if i not in marked:
            faces.append(face)
            slots.append(label)
            continue
        center = sum((original[v] for v in face),Vector())*.25
        start = len(original)
        for v in face:
            point = center*.35+original[v]*.65
            hit = nearest_point(source.tree,point)[0]
            original.append(point if hit is None else hit)
        faces.extend((face[j],face[(j+1)%4],start+(j+1)%4,start+j) for j in range(4))
        faces.append(tuple(range(start,start+4)))
        slots.extend((label,)*5)
    split = (inset_fixed and not masks
             and batch_surface_rows.fit_bridges(layout.boundary,original,faces,slots,source,deadline))
    order = sorted(fixed)+[v for v in range(len(original)) if v not in fixed]
    indices = {v:i for i,v in enumerate(order)}
    points = [original[v] for v in order]
    cells = [tuple(indices[v] for v in face) for face in faces]
    if not batch_transverse_rows.fit_coverage(points,cells,len(fixed),source,deadline,
                                              preserve_cells=True):
        if not marked and not split:
            return None
        points = [original[v] for v in order]
    placed = [points[indices[v]] for v in range(len(points))]
    trial=Patch(layout.boundary,tuple(map(batch_surface_rows.xyz,placed)),tuple(faces))
    bad=batch_surface_rows.reversals(trial,source,deadline)
    batch_surface_rows.redistribute(placed,trial.faces,bad-fixed,source)
    if masks:
        partners=disk_partners.disk_partners(layout.boundary,placed,faces,masks,MIRROR_DISTANCE,
            lambda: geometry.check_deadline(deadline,'matching the surface rows reflection'))
        if isinstance(partners,tuple):
            disk_partners.fit_partners(placed,layout.boundary,masks,partners)
            for v in fixed:
                placed[v]=Vector(layout.points[v])
    verified = batch_surface_rows.verify(layout.boundary,placed,faces,slots,
        masks,axes,False,sorted(fixed),source.area,source,deadline)
    if verified is None or any(verified[0].points[v]!=layout.points[v] for v in fixed):
        return None
    return verified


def material_band_record(data: MeshData, band: Band, request: plans.Request, status: ProjectionStatus,
                         constraints: Constraints, initial: dict[int,Vector], masks: tuple[int,...],
                         capture: Callable[[tuple[int,...]],Donor], deadline: float | None) -> Region:
    rings,faces=band
    rim=tuple(v for r in rings for v in r)
    ids=sorted(faces)
    labels=[0 if request.material_slots is None else request.material_slots.item(f) for f in ids]
    placed=data.updated({v:(p.x,p.y,p.z) for v,p in initial.items()}) if initial else data
    loops=status.loops if request.mode in ('CONCENTRIC','CONCENTRIC_GRID') and status.loops>=0 else None
    # The density a band fill searches for (native `region_fill`'s band request).
    density = (status.density_search_target(status.density_factor)
               if status.density_factor is not None
               else 1./max(1,status.coarse_spacing) if not status.coarse_auto else 1.)
    layout,materials,limited=material_contest.fit_band_materials(placed,rings,ids,labels,
        plans.MaterialFit(request,status,capture),request.mode,loops,density,request.allow_tris,
        status.inset_density,masks,status.seam_axes,constraints.maps,deadline)
    status.search_limited |= limited
    band_layout.validate_surface(layout,deadline)
    if not source_repair.layout_clear(placed,rim,set(faces),layout,deadline):
        raise geometry.CircleRetry('The joined material band would cross surrounding faces.')
    facts=boundary.Facts.capture(data,set(faces))
    barriers={e for pair in rings for e in boundary.ring_edges(data,list(pair),facts.boundary)}
    data.index()
    record=Region(rim,tuple(ids),tuple(sorted(facts.edges-barriers)),tuple(sorted(facts.vertices-set(rim))),
        tuple((e,len(data.edge_faces.at(e))) for e in sorted(barriers)),{},layout=layout,donor=capture(tuple(ids)))
    if initial:
        assert record.donor is not None
        try:
            record.donor.reposition(sorted(facts.vertices),initial)
        except BaseException:
            record.free()
            raise
    record.materials=materials if request.material_slots is not None else None
    return record


def fill_request(request: plans.Request, status: ProjectionStatus, preparation: Preparation | None,
                 initial: dict[int,Vector], walk: tuple[float,int] | None,
                 material_changes: bool = False) -> dict[str,object]:
    """The operator's request and the status it starts from, for `RegionContext.fill`."""
    settings = finishing.get()
    return {
        'mode':request.mode,'goal':request.goal,'flat_fallback':request.flat_fallback,
        'cleanse_border':request.cleanse_border,
        'allow_boundary_adaptation':request.allow_boundary_adaptation,
        'allow_hidden_border':request.allow_hidden_border,'material_changes':material_changes,
        'initial':[(v,(p.x,p.y,p.z)) for v,p in initial.items()],
        'prepared':preparation is not None,'layers':request.surrounding_layers,
        'relax_boundary':request.relax_boundary,'tangent_surroundings':request.tangent_surroundings,
        'finish_relax':request.finish_relax,'allow_tris':request.allow_tris,
        'seam_axes':list(status.seam_axes),'loops':None if status.loops<0 else status.loops,
        'coarse_spacing':status.coarse_spacing,'coarse_auto':status.coarse_auto,
        'guided':status.guided_search,
        'density':None if status.density_factor is None else (status.density_factor,status.density_scan),
        'inset':status.inset_density,'density_area':status.density_unit_area,
        'density_floor':status.density_floor,'density_recovery':status.density_recovery,
        'hidden_border_used':status.hidden_border_used,'recording':development.active(),
        'walk':None if walk is None else (*walk,density_policy.known_station.get()),
        'density_reference':False if settings is None else settings.density_reference,
        'finish':None if settings is None else settings.request,
        'repair_intersections':repair.get() is not None}


@dataclass(frozen=True)
class Finishing:
    """What the operator asks of the fill it publishes, for the Rust helper.

    `request` is `region_finish.rs`'s FinishRequest; `density_reference` measures a
    Density request against the faces around the selection. Python Code Only makes the
    same decisions in `patch_operator.PatchOperation.execute` and `plan_patch`.
    """
    request: dict[str,object]
    density_reference: bool = False


finishing: ContextVar[Finishing | None] = ContextVar('finishing',default=None)


@dataclass
class Repair:
    """What Repair Intersections did in the request's Rust call (`region_fill.rs`).

    `moved` holds the repaired source positions, `data` the repaired source the fill was
    planned on, and `unrepaired` the refusal that left the source as it was. `only` marks a
    Relax without surroundings, which publishes the repair alone. Python Code Only repairs
    in `patch_operator.PatchOperation.plan_patch`.
    """
    moved: dict[int,Vector] = field(default_factory=dict[int,Vector])
    unrepaired: RefusedInput | None = None
    data: MeshData | None = None
    only: bool = False


repair: ContextVar[Repair | None] = ContextVar('repair',default=None)


def take_repair(filled: NativeFilled, selected: Selection, constraints: Constraints,
                deadline: float | None) -> tuple[Selection,Constraints]:
    """Record the call's repair and return the repaired source the fill was planned on."""
    record = repair.get()
    if record is None:
        return selected,constraints
    record.unrepaired = None
    if filled.unrepaired is not None:
        try:
            with geometry.native_call('repairing intersecting source faces',
                                      refusal=boundary.native_refusal,reflection=constraints.refused):
                raise filled.unrepaired
        except RefusedInput as error:
            record.unrepaired = error
    record.moved = {v:Vector(p) for v,p in filled.repaired}
    record.only = bool(filled.repaired) and filled.route is None and filled.failure is None
    if not filled.repaired:
        return selected,constraints
    data = selected.data.updated(dict(filled.repaired))
    record.data = data
    return Selection(data),Constraints(data,constraints.maps,deadline)


def retained_finish(publication: Publication, status: ProjectionStatus,
                    request: dict[str,object]) -> dict[str,object]:
    """A retained fill's records and reported measurements, for finishing it again."""
    reference = status.density_reference
    return {'request':request,'evidence':publication.native_evidence,
            'donors':[set(record.faces) for record in publication.records],
            'slots':[None if record.materials is None else list(record.materials)
                     for record in publication.records],
            'selected':list(publication.selected),
            'surface':(status.surface_gap,status.surface_unmeasured),
            'density':None if reference is None else (reference,list(status.density_counts),
                                                      list(status.density_sizes)),
            'original_disabled':status.original_disabled}


def report_finish(finish: NativeFinish, status: ProjectionStatus) -> None:
    """Report the Rust helper's finishing stage in the request's status."""
    if finish.relaxation is not None:
        status.relaxation_fraction = 0.
        status.relaxation_refusal = finish.relaxation
    if finish.relax_limited:
        status.relaxation_fraction = 0.
        status.search_limited = True
    if finish.surface_measured:
        status.surface_gap = finish.surface_gap
        status.surface_unmeasured = False
    if finish.density_reference is not None:
        status.density_reference = finish.density_reference
        status.density_match = finish.density_match


def finish_retained(publication: Publication, source: MeshData, status: ProjectionStatus,
                    request: dict[str,object], deadline: float | None
                    ) -> tuple[Publication,NativeFinish]:
    """Finish a retained fill whose surroundings stay as published, in one Rust call."""
    phase = publication.phase
    with geometry.native_call('finishing the retained fill',refusal=boundary.native_refusal):
        context,origin = phase.data.native_regions(deadline),source.native_regions(deadline)
        assert context is not None and origin is not None
        finish = context.finish_fill(origin,retained_finish(publication,status,request),
                                     remaining_seconds(deadline))
    if not finish.moved:
        return publication.clone(),finish
    prepared = phase.data.updated(dict(finish.moved))
    return publication.positioned(prepared.source.positions,data=prepared),finish


def native_fill(context: NativeRegionContext, request: dict[str,object],
                select_mode: tuple[bool,bool,bool], maps: NativeSourceMaps, slots: Integers | None,
                browser: NativeDensityBrowser | None, seconds: float | None) -> NativeFilled:
    """A request's one Rust helper call (`RegionContext.fill`)."""
    return context.fill(request,select_mode,maps,slots,browser,seconds)


@dataclass
class MaterialChanges:
    """Allow Material Boundary Changes for one request (`patch_plan.rebuild`).

    With the Rust helper, the request's one call also plans a refused request again
    without its material borders. `unconstrained` holds that plan while the refusal is
    reported; with `replay`, the second planning publishes it instead of calling again.
    """
    unconstrained: NativeFilled | None = None
    replay: bool = False


material_changes: ContextVar[MaterialChanges | None] = ContextVar('material_changes',default=None)


@dataclass
class CircleFill:
    """A Circle request whose fill runs in the Circle's one Rust helper call.

    The call (`region_circle.rs`) resolves the circle patch, prepares it with Smooth
    Circle, checks its area and fills the prepared phase. `request` is the Circle request
    (`exact_patch.circle_request`) and `take` raises a failure of the stages before the
    fill and records what they made. Python Code Only composes the same stages in
    `circle_operator.adaptive_circle`.
    """
    request: dict[str,object]
    take: Callable[[NativeCircled],None]


circle_fill: ContextVar[CircleFill | None] = ContextVar('circle_fill',default=None)


@dataclass
class PolygonFill:
    """A Polygon request whose fill runs in the Polygon's one Rust helper call.

    The call (`region_polygon.rs`) routes the outline through the selected corners, shapes
    its sides, repairs the exterior and fills the prepared phase, guided by the shaped
    surface. `request` is the Polygon request (`polygon.polygon_request`) and `take`
    raises a failure of the stages before the fill and records what they made; `shape`
    is the shape the fill was planned on. Python Code Only composes the same stages in
    `polygon.rebuild_polygon`.
    """
    request: dict[str,object]
    take: Callable[[NativePolygoned],None]
    shape: NativePolygonShape | None = None

    def preparation(self) -> Preparation | None:
        """The shaped positions and faces, which a Relax publishes as coordinates."""
        if self.shape is None:
            return None
        return Preparation.capture({v:Vector(p) for v,p in self.shape.positions()},
            set(integer_list(np.frombuffer(self.shape.faces_view(),dtype=np.int32))))


polygon_fill: ContextVar[PolygonFill | None] = ContextVar('polygon_fill',default=None)


def circle_resolution(context: NativeRegionContext, circle: CircleFill, request: dict[str,object],
                      select_mode: tuple[bool,bool,bool], selected: Selection,
                      constraints: Constraints, slots: Integers | None,
                      browser: NativeDensityBrowser | None,
                      deadline: float | None) -> tuple[NativeFilled,Selection,Constraints]:
    """Make a Circle fill's one call and return its fill with the prepared phase it was
    planned on and the mirror maps the call bound to that phase."""
    engine = current_engine()
    assert engine is not None
    circled = exact_patch.native_circle(context,{**circle.request,'fill':request},
                                        constraints.native_maps(),deadline,
                                        select_mode=select_mode,slots=slots,browser=browser)
    circle.take(circled)
    assert (circled.prepared is not None and circled.filled is not None
            and circled.prepared_maps is not None)
    data = selected.data.bind_prepared(*circled.prepared,engine,rebind=False)
    return (circled.filled,Selection(data),
            Constraints.from_owner(data,circled.prepared_maps,deadline))


def polygon_resolution(context: NativeRegionContext, polygon: PolygonFill, request: dict[str,object],
                       select_mode: tuple[bool,bool,bool], selected: Selection,
                       constraints: Constraints, slots: Integers | None,
                       browser: NativeDensityBrowser | None,
                       deadline: float | None) -> tuple[NativeFilled,Selection,Constraints]:
    """Make a Polygon fill's one call and return its fill with the prepared phase it was
    planned on and the mirror maps the call bound to that phase."""
    engine = current_engine()
    assert engine is not None
    polygoned = context.polygon({**polygon.request,'fill':request},select_mode,
                                constraints.native_maps(),slots,browser,remaining_seconds(deadline))
    polygon.take(polygoned)
    polygon.shape = polygoned.shape
    assert (polygoned.prepared is not None and polygoned.filled is not None
            and polygoned.prepared_maps is not None)
    data = selected.data.bind_prepared(*polygoned.prepared,engine,rebind=False)
    return (polygoned.filled,Selection(data),
            Constraints.from_owner(data,polygoned.prepared_maps,deadline))


def native_resolution(bm: BMesh, selected: Selection, request: plans.Request, constraints: Constraints,
                      preparation: Preparation | None, status: ProjectionStatus,
                      initial: dict[int,Vector], walk: tuple[float,int] | None,
                      deadline: float | None) -> tuple[Route | None,NativeFilled,Selection,Constraints]:
    """Make the request's one Rust helper call and report the route it resolved."""
    engine = current_engine()
    assert engine is not None
    modes = bm.select_mode
    changes = material_changes.get()
    with geometry.native_call('finding selected patches',refusal=boundary.native_refusal,
                              reflection=constraints.refused):
        if changes is not None and changes.replay:
            filled, changes.unconstrained = changes.unconstrained, None
            assert filled is not None, 'A material retry publishes the plan the Rust helper made'
        else:
            browser = None if walk is None else density_policy.native_browser(engine)
            context = selected.data.native_regions(deadline)
            assert context is not None
            planned = fill_request(request,status,preparation,initial,walk,changes is not None)
            select_mode = 'VERT' in modes,'EDGE' in modes,'FACE' in modes
            circle,polygon = circle_fill.get(),polygon_fill.get()
            if circle is not None:
                filled,selected,constraints = circle_resolution(
                    context,circle,planned,select_mode,selected,constraints,
                    request.material_slots,browser,deadline)
            elif polygon is not None:
                filled,selected,constraints = polygon_resolution(
                    context,polygon,planned,select_mode,selected,constraints,
                    request.material_slots,browser,deadline)
            else:
                filled = native_fill(context,planned,select_mode,constraints.native_maps(),
                                     request.material_slots,browser,remaining_seconds(deadline))
            if changes is not None:
                changes.unconstrained = filled.unconstrained
        selected,constraints = take_repair(filled,selected,constraints,deadline)
        if filled.route is None:
            if filled.failure is None:
                return None,filled,selected,constraints  # The repair alone (`Repair.only`).
            raise filled.failure
    return native_route(filled.route,request,status),filled,selected,constraints


def engine_rebuild(bm: BMesh, selected: Selection, request: plans.Request, constraints: Constraints,
                   preparation: Preparation | None, status: ProjectionStatus,
                   capture_base: Callable[[BasePatch],None] | None,
                   donor_source: recovery.MeshState | None, initial: dict[int,Vector],
                   walk: tuple[float,int] | None, deadline: float | None) -> tuple[Replacement,int]:
    """Plan a request in one Rust helper call, then report and publish its outcome.

    The call resolves the route and runs the stage it resolves to (`region_fill.rs`):
    the band fill or Density step, the band or region relaxation, or the disk fill.
    """
    requested_goal = request.goal
    route,filled,selected,constraints = native_resolution(bm,selected,request,constraints,preparation,
                                                          status,initial,walk,deadline)
    if route is None:
        return Replacement.coordinate_plan(bm,{v:Vector(p) for v,p in filled.repaired}),1
    request = route.request
    if filled.density is not None:
        status.density_factor,status.density_unit_area,status.density_scale = filled.density
        if walk is not None:
            walk = status.density_factor,walk[1]
    def with_finish(published: tuple[Replacement,int]) -> tuple[Replacement,int]:
        published[0].finish = filled.finish
        return published
    if route.kind == 'BAND':
        bands = route.bands
        if request.mode == 'RELAX':
            result,finished = band_layout.relaxed_band(
                lambda: stage_result(filled,filled.band_relaxation),status,constraints)
            try:
                return publish_relaxed(bm,selected,result.faces,result.coordinates,finished,
                                       initial,preparation,status,deadline),1
            finally:
                result.free()
        if status.density_factor is not None:
            status.set_density_images(len(bands[0][1]),[len(region) for _,region in bands])
        try:
            return with_finish(engine_band(bm,selected,bands,status,capture_base,request,donor_source,
                                        walk,initial,filled))
        except geometry.CircleRetry as error:
            if geometry.Reason.SEAM_CROSSING in error.reasons:
                plans.advise_seam(error)
            raise
    regions = [(ring,set(faces)) for ring,faces in route.regions]
    if route.kind == 'ROUTED':
        # A face-stepped outline: its regions follow existing edges, not the selection.
        # The Rust helper also refuses a relaxation that folds an original polygon.
        return engine_relax(bm,Selection(selected.data),regions,{},constraints,deadline,status,
                            requested_goal,None,filled,routed=True),len(regions)
    if route.kind == 'RELAX':
        polygon = polygon_fill.get()
        if preparation is None and polygon is not None:
            preparation = polygon.preparation()
        return engine_relax(bm,selected,regions,initial,constraints,deadline,status,request.goal,
                            preparation,filled),route.count
    return with_finish(engine_disk(bm,selected,request,status,capture_base,donor_source,walk,filled,
                                deadline))

def stage_result[T](filled: NativeFilled, result: T | None) -> T:
    """Raise a stage failure inside its caller's native error translation."""
    if filled.failure is not None:
        raise filled.failure
    if result is None:
        raise ValueError('The Rust helper returned no result for the resolved fill route')
    return result


def engine_band(bm: BMesh, selected: Selection, bands: tuple[Band,...], status: ProjectionStatus,
                capture_base: Callable[[BasePatch],None] | None, request: plans.Request,
                donor_source: recovery.MeshState | None, walk: tuple[float,int] | None,
                initial: dict[int,Vector], filled: NativeFilled) -> tuple[Replacement,int]:
    """Publish a two-rim strip and its mirrored copies filled by the request's one Rust call.

    The Rust helper plans the strip (with Concentric collar rows, or, when the bands carry
    several of the request's material slots, joining their material domains after checking
    that the reflected bands match), smooths it for Relax Interior, refuses one that
    crosses itself, reflects it onto the mirrored bands and relaxes the surroundings
    (`region_fill.rs`). With `walk` (a density station and direction) it also walks the
    density intervals and returns the fill of the stop it settles on. `filled` holds
    that result or the stage's failure. `initial` holds rim positions prepared as
    explicit coordinates; the fill is planned from them and its attribute donors follow them.
    """
    engine = current_engine()
    assert engine is not None
    rings,_ = bands[0]
    rim = tuple(v for ring in rings for v in ring)
    visible = status
    if walk is None:
        factor = status.density_factor
        with geometry.native_call('filling the band', refusal=boundary.native_refusal):
            composition,moved,rows,sizes,limited,shape_fraction,choices = stage_result(filled,filled.band_fill)
    else:
        with geometry.native_call('searching for another usable density', refusal=boundary.native_refusal):
            chosen,bounded,tried,refusals,limited,minimum,expired,rejected = stage_result(filled,filled.band_browsed)
        if bounded:
            raise density_policy.ReachedKnownStation
        if chosen is None:
            raise NoStop(tried,refusals,limited,minimum,expired,candidate_refusals(rejected))
        factor,(composition,moved,rows,sizes,chosen_limited,shape_fraction,choices) = chosen
        limited |= chosen_limited
        # The stop is reported as a direct request for its target.
        status = status.snapshot()
        status.density_factor,status.density_scan = factor,0
        saved = capture_base
        def keep(base: BasePatch) -> None:
            base.status.density_factor,base.status.density_scan = walk
            assert saved is not None
            saved(base)
        capture_base = None if saved is None else keep
    status.search_limited |= limited
    status.band_shape_fraction = min(status.band_shape_fraction,shape_fraction)
    phase = splice.bind_native(selected.data,composition,engine)
    final = replace(phase,data=phase.data.updated(dict(moved))) if moved else phase
    report_origins(engine,record_layouts(rows))
    records = engine_records(rows)
    fitted_rows,materials = choices
    if fitted_rows is not None:
        status.fitted_loops = fitted_rows-1
    if materials is not None:
        # Every band copy carries the face slots of the joined material domains.
        for record in records:
            record.materials = tuple(materials)
    if request.finish_relax and records[0].relaxed is None:
        status.relaxation_fraction=0.
    finished = DiskGeometry(bm,selected.data,final,phase.data,records,tuple(row[-1] for row in rows),
        None if donor_source is None else donor_source.clone(),request.tangent(),initial or {})
    try:
        if factor is None:
            if request.mode=='ADAPTIVE':
                status.coarse_used.append(used_coarseness(status))
        else:
            assert sizes is not None
            status.density_sizes += (sizes,)
            original = sum(len(record.faces) for record in records)
            status.density_counts = ((original,sum(map(len,phase.created_faces))),)
            # Annular Euler characteristic is zero: one more face per annulus than the disk
            # bound, plus one for odd total rim parity.
            status.density_minimum += (sum(len(record.ring)//2-1 for record in records)
                                       + (len(rings)-1+len(rim)%2)*len(records))
        status.triangles = sum((record.relaxed or record.layout).triangle_count for record in records
                               if record.layout is not None)
    except BaseException:
        finished.free()
        raise
    found = finished.publish(status,capture_base)
    if walk is not None:
        status.density_factor,status.density_scan = walk
        visible.restore(status)
    return found


def engine_relax(bm: BMesh, selected: Selection, regions: list[tuple[tuple[int,...],set[int]]],
                 initial: dict[int,Vector], constraints: Constraints, deadline: float | None,
                 status: ProjectionStatus, goal: GoalShape, preparation: Preparation | None,
                 filled: NativeFilled, *, routed: bool = False) -> Replacement:
    """Publish regions the request's one Rust call relaxed inside their fixed rims, then
    their surroundings.

    `filled` holds that result or the interior's refusal, which, when the
    relaxation could not untangle the surface, names the faces that already intersect. A
    refusal of the surroundings comes back beside the result, so each stage keeps its own
    report.
    """
    try:
        completed,moved,failure,refusal = stage_result(filled,filled.regions_relaxation)
    except TimeoutError as error:
        raise geometry.CalculationLimit('relaxing the face-stepped patches' if routed else
                                        'relaxing the patch regions') from error
    except ValueError as error:
        plans.relaxation_failure(error,constraints,status,len(regions))
    status.missed += completed.missed
    status.outside += completed.outside
    # A face-stepped outline reports projection only on the surface it follows.
    if not routed or goal=='ORIGINAL':
        status.projection_started = completed.started
    status.conformed += completed.conformed
    faces = tuple(sorted({f for _,members in regions for f in members}))
    return publish_relaxed(bm,selected,faces,dict(completed.positions()),(moved,failure,refusal),
                           initial,preparation,status,deadline)


def publish_relaxed(bm: BMesh, selected: Selection, faces: tuple[int,...],
                    relaxed: dict[int,tuple[float,float,float]], surroundings: band_layout.Surroundings,
                    initial: dict[int,Vector], preparation: Preparation | None,
                    status: ProjectionStatus, deadline: float | None) -> Replacement:
    """The coordinate plan of faces relaxed in place, after their surroundings' own report."""
    moved,failure,refusal = surroundings
    if refusal is not None:
        with geometry.native_call('relaxing the surroundings', refusal=boundary.native_refusal):
            raise refusal
    if failure is not None:
        code,rows,distance = failure
        raise symmetry.projection_error(code,set(rows),distance)
    geometry.check_deadline(deadline,'finishing the patches')
    return in_place_plan(bm,selected,faces,preparation,status,initial,
        {v:Vector(p) for v,p in relaxed.items()},{v:Vector(p) for v,p in moved})


def in_place_plan(bm: BMesh, selected: Selection, faces: tuple[int,...], preparation: Preparation | None,
                  status: ProjectionStatus, *moves: dict[int,Vector]) -> Replacement:
    """Faces that keep their topology, at the prepared positions overlaid by each of moves."""
    # Python Code Only planned from the prepared positions, and passes them in `moves`.
    coordinates = (preparation.plan().vectors() if preparation is not None
                   and using_native() else {})
    for layer in moves:
        coordinates.update(layer)
    status.triangles = sum(len(selected.data.corners(f))==3 for f in faces)
    flags = selected.data.source.flags
    return Replacement.coordinate_plan(bm,coordinates,faces=faces,
        selection=None if preparation is None else
        (flags['.select_vert'],flags['.select_edge'],flags['.select_poly']))


def absorbed_faces(selected: Selection, images: list[input_regions.Image]) -> tuple[int,int] | None:
    """Unselected faces the regions take in, with the region size, when only some are."""
    faces={f for image in images if image.selected for f in image.faces}
    chosen=selected.data.source.flags['.select_poly']
    absorbed=sum(not chosen.item(f) for f in faces)
    return (absorbed,len(faces)) if 0<absorbed<len(faces) else None


def whole_regions(selected: Selection, images: list[input_regions.Image]) -> Selection:
    """The selection with whole regions selected, for planning.

    Only regions the user selected into are reselected: a mirrored copy stays unselected,
    as it was. A border given as an edge loop has no selected face, and then the first
    region is the one it encloses.
    """
    chosen=selected.data.source.flags['.select_poly']
    picked=[image for image in images if any(chosen.item(f) for f in image.faces)] or images[:1]
    faces={f for image in picked for f in image.faces}
    if all(chosen.item(f) for f in faces):
        return selected
    return Selection(selected.data.prepared(CoordinatePlan.from_positions({}),
        np.array(sorted(faces),dtype=np.int32),vertex_mode=False,edge_mode=False))


def ordinary_disk(bm: BMesh,selected: Selection,images: list[input_regions.Image],
                  maps: tuple[tuple[int,Integers],...],deadline: float | None,status: ProjectionStatus,
                  capture_base: Callable[[BasePatch],None] | None,request: plans.Request,
                  donor_source: recovery.MeshState | None,preparation: Preparation | None,
                  constraints: Constraints,initial: dict[int,Vector],mixed_materials: bool,
                  *, comparison_scope: set[int] | None = None) -> tuple[Replacement,int]:
    region=images[0].faces
    absorbed=absorbed_faces(selected,images)
    if absorbed is not None:
        # Planning below sees every region face as selected, so record here which were not.
        status.included_faces,status.repair_faces=absorbed
    reselected=whole_regions(selected,images)
    if reselected is not selected:
        selected=reselected
        constraints=Constraints(selected.data,maps,deadline)
    mode,goal_shape=request.mode,request.goal
    surrounding_layers,relax_boundary=request.surrounding_layers,request.relax_boundary
    source_guide=request.guide
    def generate(stop: float | None, save: Callable[[BasePatch], None] | None) -> tuple[Replacement,int]:
        if (request.finish_relax and goal_shape=='ORIGINAL'
                and status.density_factor is None and not status.coarse_auto
                and (mode=='ADAPTIVE' or mode=='GRID' and status.coarse_spacing==0)
                and len(images)==1 and region
                and not (mixed_materials or source_guide or maps or status.seam_axes or preparation)):
            bases: list[BasePatch]=[]
            raw,count=generate_disk(bm,selected,images,maps,stop,status,bases.append,
                replace(request,finish_relax=False),donor_source,preparation,constraints,initial,
                mixed_materials,comparison_scope=comparison_scope)
            try:
                if not bases or status.original_disabled:
                    if bases and save is not None:
                        save(bases.pop())
                    return raw,count
                base,=bases
                trial=base.copy()
                try:
                    relaxed,count=relax_base(trial,surrounding_layers,relax_boundary,stop,constraints=constraints,
                        smoothed_on=selected.data,original_surface=True,refresh_interior=True)
                    if relax_boundary:
                        try:
                            assert raw.publication is not None and relaxed.publication is not None
                            baseline=finished_quality(raw.publication,selected.data,stop)
                            trial_quality=finished_quality(relaxed.publication,selected.data,stop,raw.publication.evidence)
                            if not trial_quality.improves(baseline):
                                raise geometry.CircleRetry('Interior relaxation worsens the finished patch.')
                        except BaseException:
                            relaxed.free()
                            raise
                except (geometry.CircleRetry,geometry.CalculationLimit) as skipped:
                    status.relaxation_fraction=base.status.relaxation_fraction=0.
                    # An expired relaxation is a time limit, not a refusal: report it as one.
                    if isinstance(skipped,geometry.CalculationLimit):
                        status.search_limited=base.status.search_limited=True
                else:
                    raw.free()
                    raw=relaxed
                    bases.append(trial)
                finally:
                    if bases[-1] is not trial:
                        trial.free()
                if save is not None:
                    save(bases.pop())
                return raw,count
            except BaseException:
                raw.free()
                raise
            finally:
                for remaining in bases:
                    remaining.free()
        return generate_disk(bm,selected,images,maps,stop,status,save,request,donor_source,
                             preparation,constraints,initial,mixed_materials,comparison_scope=comparison_scope)
    return generate(deadline,capture_base)


def measure_publication_fit(publication: Publication, source: MeshData) -> None:
    _,_,gap=fit_excess(source,publication.records,publication.phase,None)
    publication.fit=(gap,candidate_audit.Parameters(batch_surface_rows.surface_tolerance.get(),
                                                     fill_score.surface_fit_weight.get(),None))


def finished_quality(publication: Publication, source: MeshData, deadline: float | None,
                     prior: candidate_audit.Candidate | None=None, *, distance: float | None=None
                     ) -> quality.ResultQuality:
    data=publication.phase.data
    faces=tuple(f for rows in publication.phase.created_faces for f in rows)
    measured=quality.measure_plan(data,data.source.positions,faces)
    if distance is None:
        _,_,distance=fit_excess(source,publication.records,publication.phase,deadline)
    parameters=candidate_audit.Parameters(batch_surface_rows.surface_tolerance.get(),
                                          fill_score.surface_fit_weight.get(),None)
    return publication_quality(publication,measured,distance,parameters,'relaxation comparison',prior)


def publication_quality(publication: Publication, measured: quality.ResultQuality, gap: float | None,
                        parameters: candidate_audit.Parameters, stage: str,
                        prior: candidate_audit.Candidate | None=None) -> quality.ResultQuality:
    data=publication.phase.data
    faces=tuple(f for rows in publication.phase.created_faces for f in rows)
    placed=source_repair.layout(data.source.positions,[tuple(integer_list(data.corners(f))) for f in faces])
    base=measured.base_rank()[0]
    surface=parameters.weight*gap if gap is not None else 0.
    total=base+surface
    terms: candidate_audit.Terms=(('base',base),('total',total),('exits',measured.exits),
                                 ('considered',measured.considered),('poles',measured.poles))
    if gap is not None:
        terms+=(('gap',gap),('surface',surface))
    parents=evidence_parents(publication.evidence,publication.records)
    if prior is not None:
        parents.append(prior)
    publication.evidence=candidate_audit.assess(stage,0,placed.points,placed.faces,parameters,
        terms,(total,),parents)
    return replace(measured,surface_cost=surface)


type FillTrial = Callable[[float | None,Callable[[BasePatch],None] | None],tuple[Replacement,int]]


def smooth_publication(publication: Publication, source: MeshData, status: ProjectionStatus,
                       deadline: float | None, original_surface: bool, relax_boundary: bool) -> Publication:
    """Smooth the composed fill with its actual rim and material interfaces fixed."""
    phase=publication.phase
    data=phase.data
    faces=tuple(f for rows in phase.created_faces for f in rows)
    polygons=tuple(tuple(integer_list(data.corners(f))) for f in faces)
    vertices={v for poly in polygons for v in poly}
    added={v for rows in phase.created_vertices for v in rows}
    fixed=vertices-added
    for record,rows in zip(publication.records,phase.created_faces,strict=True):
        if record.materials is not None and len(set(record.materials))>1:
            local=Patch(0,(),tuple(tuple(integer_list(data.corners(f))) for f in rows))
            fixed.update(material_contest.material_seam_vertices(local,record.materials))
    order=sorted(fixed)+sorted(vertices-fixed)
    indices={v:i for i,v in enumerate(order)}
    layout=Patch(len(fixed),tuple((p.x,p.y,p.z) for v in order for p in (data.point(v),)),
                 tuple(tuple(indices[v] for v in poly) for poly in polygons))
    donors=tuple(sorted({f for record in publication.records for f in record.faces}))
    masks=tuple(1<<axis for axis in status.seam_axes)
    active=set(faces)
    pinned: set[int]=set()
    while True:
        held=tuple(sorted(pinned))
        relaxed=(physical_relax.on_source(layout,source,donors,deadline,masks,held)
                 if original_surface and donors else physical_relax.smooth(layout,masks,deadline,held))
        prepared=data.updated(dict(zip(order[len(fixed):],relaxed.points[len(fixed):],strict=True)))
        after=source_repair.exterior_contacts(prepared,active,deadline)
        if not after:
            break
        crossed=source_repair.worsened(source_repair.exterior_contacts(data,active,deadline),after)
        if not crossed:
            break
        prior=len(pinned)
        def movement(i: int) -> float:
            return (Vector(layout.points[i])-Vector(relaxed.points[i])).length
        for f in sorted(crossed):
            moving=[indices[v] for v in integer_list(data.corners(f))
                    if v not in fixed and indices[v] not in pinned]
            if moving:
                pinned.add(max(reversed(moving),key=movement))
        if len(pinned)==prior or len(pinned)+len(fixed)==len(order):
            raise geometry.CircleRetry('The retained fill would worsen a crossing with an unselected face.')
    if pinned:
        if shape(relaxed).worst>shape(layout).worst:
            raise geometry.CircleRetry('Avoiding an exterior crossing would distort the worst cell.')
    if original_surface and donors:
        gap,target,distance=fit_excess(source,publication.records,replace(phase,data=prepared),deadline)
        if gap>target or relax_boundary:
            old_gap,old_target,previous=fit_excess(source,publication.records,phase,deadline)
            if gap-target>max(0.,old_gap-old_target):
                status.relaxation_fraction=0.
                status.relaxation_refusal='The smoothed fill would exceed the Surface Fit Target.'
                return publication.clone()
            if relax_boundary:
                baseline=finished_quality(publication,source,deadline,distance=previous)
                trial=publication.positioned(prepared.source.positions,data=prepared)
                try:
                    measured=finished_quality(trial,source,deadline,distance=distance)
                    if not measured.improves(baseline):
                        status.relaxation_fraction=0.
                        status.relaxation_refusal='Interior relaxation did not improve the finished patch.'
                        return publication.clone()
                    publication.evidence=trial.evidence
                finally:
                    trial.free()
        status.surface_gap = (gap,target) if gap>target else None
        status.surface_unmeasured = False
    return publication.positioned(prepared.source.positions,data=prepared)


def relax_base_interior(base: BasePatch, source: MeshData, deadline: float | None) -> None:
    """Smooth the retained connectivity against its actual donor faces before border relaxation."""
    publication=base.publication
    assert publication is not None
    record,=publication.records
    layout=record.relaxed or record.layout
    assert layout is not None
    relaxed=physical_relax.on_source(layout,source,record.faces,deadline)
    retain_relaxed_interior(base,publication,relaxed)


def retain_relaxed_interior(base: BasePatch, publication: Publication, relaxed: Patch) -> None:
    added,=publication.phase.created_vertices
    data=publication.phase.data.updated(dict(zip(added,relaxed.points[relaxed.boundary:],strict=True)))
    base.publication=publication.positioned(data.source.positions,data=data)
    base.publication.records[0].relaxed=relaxed
    publication.free()
    if base.captured is not None:
        base.captured.free()
        base.captured=None


def boundary_positions(scope: border.Border, phase: splice.Phase, source: MeshData | None,
                       records: tuple[Region,...], tangent: bool,
                       deadline: float | None) -> tuple[dict[int,Vector],candidate_audit.Candidate | None]:
    """Compare admissible projected sweeps starting at the same rim."""
    if source is None:
        return scope.plan(deadline,tangent),None
    original=(source,phase.originals) if tangent else None
    passes=sweep_passes(tangent)
    faces=tuple(f for rows in phase.created_faces for f in rows)
    parents=tuple(p.evidence for record in records if (p:=record.relaxed or record.layout) is not None)
    best: tuple[dict[int,Vector],candidate_audit.Candidate] | None=None
    while passes:
        try:
            positions=scope.plan(deadline,tangent,original=original,passes=passes)
            if not positions:
                break
            moved=phase.data.updated({v:(p.x,p.y,p.z) for v,p in positions.items()})
            gap,target,distance=fit_excess(source,records,replace(phase,data=moved),deadline)
            if gap<=target:
                measured=quality.measure_plan(moved,moved.source.positions,faces)
                score=fill_score.Rank.measured(0.,None,len(faces),measured.rank()[0],distance,
                                               batch_surface_rows.surface_tolerance.get()).score()
                placed=source_repair.layout(moved.source.positions,
                    [tuple(integer_list(moved.corners(f))) for f in faces])
                evidence=candidate_audit.assess('boundary sweep',0,placed.points,placed.faces,score.parameters,
                    score.terms+(('passes',passes),),score.key,parents)
                if best is None or evidence.score.key<best[1].score.key:
                    best=positions,evidence
        except geometry.CalculationLimit:
            if best is None:
                raise
            break
        passes//=2
    return best or ({},None)


def relax_base(base: BasePatch, layers: int, move_boundary: bool, deadline: float | None,
               *,
               constraints: Constraints | None = None,
               smoothed_on: MeshData | None = None,
               original_surface: bool = False,
               refresh_interior: bool = False) -> tuple[Replacement, int]:
    """Recompute only surroundings from the same completed fill.

    `smoothed_on` is the source of an interior that Relax Interior smoothed. When Relax
    Boundary then moves the rim, that interior was fitted to a rim that no longer exists,
    so it is smoothed once more against the moved rim.
    """
    publication = base.publication
    if publication is None:
        raise ValueError('The retained fill has no owned publication plan')
    settings = finishing.get()
    # The Rust helper finishes the fill again from the mesh it was composed from.
    fill_source = None if constraints is None else base.fill_source or constraints.data
    if layers==0 and not move_boundary and not refresh_interior:
        if settings is not None and fill_source is not None:
            published,finish = finish_retained(publication,fill_source,base.status,
                                               settings.request,deadline)
            plan = Replacement.topology_plan(None,published)
            plan.finish = finish
            return plan,base.count
        return Replacement.topology_plan(None,publication.clone()),base.count
    if constraints is not None and (smoothed_on is None or smoothed_on is constraints.data):
        phase = publication.phase
        current = phase.data.native_regions(deadline)
        if current is not None:
            # The fill is relaxed on the source it was composed on, with the operation's
            # mirror maps bound to it, as `rebuild` bound them when it planned the fill.
            assert fill_source is not None
            if fill_source is not constraints.data:
                constraints = Constraints(fill_source,constraints.maps,deadline)
            source = fill_source.native_regions(deadline)
            assert source is not None
            def refusal(error: ValueError) -> Exception:
                projection = failure_details(error).projection_failure
                if projection is not None:
                    code,rows,distance = projection
                    return symmetry.projection_error(code,set(rows),distance)
                return boundary.native_refusal(error)
            with geometry.native_call('relaxing the retained fill',refusal=refusal):
                finished = current.refinish_fill(source,layers,move_boundary,constraints.native_maps(),
                    base.tangent_surroundings,original_surface,refresh_interior,smoothed_on is not None,
                    remaining_seconds(deadline),
                    None if settings is None else retained_finish(publication,base.status,
                                                                  settings.request))
            if finished is not None:
                (moved,refreshed),finish = finished
                prepared = phase.data.updated(dict(moved))
                if refreshed is not None:
                    record, = publication.records
                    layout = record.relaxed or record.layout
                    assert layout is not None
                    retain_relaxed_interior(base,publication,
                        Patch(layout.boundary,tuple(refreshed),layout.faces))
                    assert base.publication is not None
                    publication = base.publication
                plan = Replacement.topology_plan(None,
                    publication.positioned(prepared.source.positions,data=prepared))
                plan.finish = finish
                return plan,base.count
            raise ValueError('The retained fill does not belong to the source it was composed on')
    if refresh_interior:
        assert smoothed_on is not None
        relax_base_interior(base,smoothed_on,deadline)
        assert base.publication is not None
        publication = base.publication
    phase = publication.phase
    data = phase.data
    maps = () if constraints is None else constraints.maps
    scope = border.capture(data,base.faces,layers,move_boundary,deadline,
        tuple(axis for axis,_ in maps),border.Correspondence(maps,phase.originals,
            None if constraints is None else constraints.source_owner()) if maps else None)
    fit_source=fill_source if original_surface and move_boundary else None
    positions,sweep=boundary_positions(scope,phase,fit_source,publication.records,base.tangent_surroundings,deadline)
    prepared = data.updated({row:(point.x,point.y,point.z) for row,point in positions.items()})
    if move_boundary and smoothed_on is not None and not maps and len(publication.records)==1:
        record,=publication.records
        layout=record.relaxed or record.layout
        if layout is not None and record.faces:
            points=prepared.source.positions
            rim=tuple((points.item(row,0),points.item(row,1),points.item(row,2))
                      for v in record.ring for row in (phase.vertex_rows.item(v),))
            try:
                settled=physical_relax.on_source(Patch(layout.boundary,rim+layout.points[layout.boundary:],
                    layout.faces),smoothed_on,record.faces,deadline)
                added,=phase.created_vertices
                proposed=prepared.updated(dict(zip(added,settled.points[layout.boundary:],strict=True)))
                faces=set(base.faces)
                after=source_repair.exterior_contacts(proposed,faces,deadline)
                if not after or not source_repair.worsened(
                        source_repair.exterior_contacts(prepared,faces,deadline),after):
                    if fit_source is not None:
                        gap,target,_=fit_excess(fit_source,publication.records,replace(phase,data=proposed),deadline)
                        if gap>target:
                            proposed=prepared
                    prepared=proposed
            except (geometry.CircleRetry,geometry.CalculationLimit):
                pass  # The interior smoothed against the captured rim remains valid.
    if fit_source is not None:
        # A successful sweep has already passed. If no sweep was accepted,
        # measure the fixed rim instead of reusing another placement's fit.
        base.status.surface_gap=None
        if not positions:
            gap,target,_=fit_excess(fit_source,publication.records,replace(phase,data=prepared),deadline)
            if gap>target:
                base.status.surface_gap=gap,target
        base.status.surface_unmeasured=False
    if (positions or refresh_interior) and constraints is not None:
        after = source_repair.exterior_contacts(prepared,set(base.faces),deadline)
        if after:
            replaced = {f for record in publication.records for f in record.faces}
            before = source_repair.exterior_contacts(constraints.data,replaced,deadline)
            if source_repair.worsened(before,after,phase.face_rows.item):
                raise geometry.CircleRetry('The retained fill would worsen a crossing with an unselected face.')
    publication = publication.positioned(prepared.source.positions,data=prepared)
    if sweep is not None:
        publication.evidence=sweep
    return Replacement.topology_plan(None, publication), base.count


NO_LAYOUT = 'No tested layout passed its checks. '


def refused_layouts(error: BaseException) -> str:
    """A refusal's text without the heading of one that lists several layouts' reasons."""
    kinds = (error.reasons if isinstance(error,geometry.CircleRetry) else
             geometry.Reason(failure_details(error).reasons))
    text = str(error)
    return text.removeprefix(NO_LAYOUT) if geometry.Reason.LISTS_LAYOUTS in kinds else text


def generate_disk(bm: BMesh, selected: Selection,
                  images: list[input_regions.Image], maps: tuple[tuple[int,Integers],...],
                  deadline: float | None, status: ProjectionStatus,
                  capture_base: Callable[[BasePatch],None] | None, request: plans.Request,
                  donor_source: recovery.MeshState | None, preparation: Preparation | None,
                  constraints: Constraints, initial: dict[int,Vector], mixed_materials: bool,
                  *, comparison_scope: set[int] | None = None
                  ) -> tuple[Replacement,int]:
    mode,allow_tris=request.mode,request.allow_tris
    ring,region=images[0].ring,images[0].faces
    masks=tuple(image.mask for image in images if image.mask and set(image.ring)==set(ring))
    # Refusals of the layouts compared below. Surface rows refused here are not rebuilt
    # from the same inputs at the end of this function.
    row_error: geometry.CircleRetry | None=None
    met: list[geometry.CircleRetry]=[]
    try_finer = (mode=='ADAPTIVE' and status.density_factor is None and not status.coarse_auto
                 and status.coarse_spacing>1 and not fill_refinement.first_only.get()
                 and len(ring)>4)
    if status.density_factor is not None and len(ring)%2:
        if request.odd_density(status,len(ring)):
            saved=status.snapshot()
            try:
                return build_disk(bm,selected,request,images,deadline,status,donor_source,
                    preparation,constraints,initial).publish(status,capture_base)
            except geometry.CircleRetry as error:
                row_error=error
                status.restore(saved)
        else:
            row_error=geometry.CircleRetry(geometry.odd_density_message(len(ring)))
        met.append(row_error)
    elif (mode in ('ADAPTIVE','GRID') and request.goal=='ORIGINAL'
            and region
            and request.guide is None and (not mixed_materials or try_finer)
            and all(selected.data.source.flags['.select_poly'].item(f) for f in region)):
        saved=status.snapshot()
        best: DiskGeometry | None=None
        best_quality: quality.ResultQuality | None=None
        best_status: ProjectionStatus=saved
        best_rank: tuple[float,bool,bool,float,float]=(float('inf'),True,True,float('inf'),float('inf'))
        has_progress=False
        def progresses(state: ProjectionStatus) -> bool:
            factor=state.density_factor
            if factor is None or factor==1.:
                return True
            original=sum(a for a,_ in state.density_counts)
            made=sum(b for _,b in state.density_counts)
            target=factor*original
            return abs(made-target)<abs(original-target)
        common = (comparison_range(selected.data,images,deadline)
                  if comparison_scope is None else comparison_scope)
        stop=deadline
        # Auto fits every coarseness level, coarsest first, and its own request last, and
        # keeps the one meeting the Surface Fit Target with the best result quality, ties
        # going to the finer level, as the engine does. An odd rim with Allow Tris fills
        # the same layout at every level.
        compared=(mode=='ADAPTIVE' and status.density_factor is None and status.coarse_auto
                  and len(ring)>4 and not (allow_tris and len(ring)%2))
        levels=range(min(saved.coarse_spacing,len(ring)//4),1,-1) if compared else ()
        pending=deque([(level,False,False) for level in levels]
                      +[(saved.coarse_spacing,False,saved.coarse_auto)])
        untried=len(pending)
        try:
            while pending:
                level,retry,automatic=pending.popleft()
                if (not compared and level!=saved.coarse_spacing and best is not None
                        and fit_error(best_status)==0.):
                    break
                if not retry:
                    untried-=1
                if retry and has_progress:
                    best_status.search_limited=True
                    continue
                now=monotonic()
                capped=not retry and not has_progress and untried>0 and stop is not None
                attempt: float | None = now+max(0.,stop-now)/(untried+2) if capped and stop is not None else stop
                if has_progress and best_quality is not None:
                    # The fallback compares families sequentially. Give each remaining
                    # family its own comparison window inside the request deadline.
                    until=now+fill_refinement.window_seconds(best_quality.worst_cell)
                    attempt=until if deadline is None else min(deadline,until)
                status.restore(saved)
                status.coarse_spacing,status.coarse_auto=level,automatic
                candidate: DiskGeometry | None = None
                try:
                    candidate=build_disk(bm,selected,request,images,attempt,status,donor_source,
                        preparation,constraints,initial)
                    status.coarse_spacing,status.coarse_auto=saved.coarse_spacing,saved.coarse_auto
                    status.coarse_fallback |= level!=saved.coarse_spacing and not compared
                    made_count=0
                    reversed_spacing=False
                    uneven_spacing=False
                    factor=status.density_factor
                    target=None
                    if factor is not None:
                        source_count = sum(a for a,_ in status.density_counts)
                        made_count = sum(b for _,b in status.density_counts)
                        target = factor*source_count
                        if status.inset_density:
                            if (status.density_unit_area is not None and factor > 0. and source_count
                                    and (not status.density_scan or factor>=1.5 or made_count>=1.5*source_count)):
                                created = {f for rows in candidate.phase.created_faces for f in rows}
                                match = density_policy.physical_fit(candidate.phase.data,created,
                                                                    status.density_unit_area/factor,attempt)
                                concentrated=density_policy.concentrated_refinement(match,status.density_counts,status.density_sizes)
                                if concentrated and status.density_scan:
                                    raise geometry.CircleRetry(density_policy.CONCENTRATED_REFINEMENT)
                                uneven_spacing = concentrated or factor>=1.5 and match is not None and match[1]>2.
                            if status.density_sizes:
                                reversed_spacing=density_policy.reversed_spacing(
                                    factor,*status.density_sizes[-1])
                    excess=measure_fit(candidate,status,attempt)
                    if try_finer and excess>0.:
                        ceiling=min(saved.coarse_spacing-1,len(ring)//4)
                        pending.extend((finer,False,False) for finer in range(ceiling,0,-1))
                        untried+=ceiling
                        try_finer=False
                    measured=score_recovery(candidate.phase,common)
                    rating=fill_score.Rank.measured(excess,target,made_count,measured.rank()[0],
                        status.source_gap,batch_surface_rows.surface_tolerance.get())
                    rank=excess,uneven_spacing,reversed_spacing,rating.cost,rating.density
                    candidate.assess('disk recovery',replace(rating.score(),key=rank))
                    # Compared levels run coarsest first. A tie goes to the finer level.
                    if best is None or rank<best_rank or compared and rank==best_rank:
                        if best is not None:
                            best.free()
                        best=candidate
                        candidate=None
                        best_quality=measured
                        best_status=status.snapshot()
                        best_rank=rank
                        has_progress=excess==0. and not uneven_spacing and progresses(status)
                        if has_progress:
                            until=monotonic()+fill_refinement.window_seconds(measured.worst_cell)
                            stop=until if stop is None else min(stop,until)
                except geometry.CalculationLimit:
                    if capped and stop is not None and monotonic()<stop:
                        pending.append((level,True,automatic))
                        continue
                    if best is None:
                        raise
                    best_status.search_limited=True
                    break
                except geometry.CircleRetry as error:
                    met.append(error)
                    row_error=error
                    continue
                finally:
                    if candidate is not None:
                        candidate.free()
            if best is not None:
                status.restore(best_status)
                winner,best=best,None
                return winner.publish(status,capture_base)
        finally:
            if best is not None:
                best.free()
        status.restore(saved)
    def refusal() -> geometry.CircleRetry | None:
        """The compared layouts' refusal, when surface rows were among them."""
        if row_error is None:
            return None
        kinds=geometry.NO_REASON
        for error in met:
            kinds |= error.reasons
        candidates = tuple(CandidateRefusal('selected','fitting the fill',str(error),
            error.reasons.value,error.vertices,None,error.diagnostic) for error in met)
        if request.goal=='ORIGINAL':
            try:
                source_repair.report_crossings(selected.data,region,'',deadline)
            except geometry.CalculationLimit:
                pass  # The layout refusal is already established.
            except RefusedInput as error:
                error.candidates += candidates
                raise
        distinct=list(dict.fromkeys(map(str,met)))
        if len(distinct)==1:
            result = row_error
            result.reasons |= kinds
        else:
            result = geometry.CircleRetry(NO_LAYOUT+' '.join(distinct),
                                         reasons=kinds|geometry.Reason.LISTS_LAYOUTS)
            result.vertices = row_error.vertices
            result.diagnostic = row_error.diagnostic
        result.candidates = candidates
        return result
    if (not mixed_materials and mode in ('ADAPTIVE', 'GRID', 'CONCENTRIC_GRID')
            and request.allow_boundary_adaptation and len(ring) % 2):
        # The selected border comes first, as in the engine search: Tris fills it with one
        # triangle, and only its refusal lets the border take in a neighboring face. The
        # border that did is planned as any border is, and a Density request counts the
        # face it took in.
        refused = refusal()
        if refused is None:
            saved = status.snapshot()
            try:
                return build_disk(bm, selected, request, images, deadline, status,
                                  donor_source, preparation, constraints, initial).publish(status, capture_base)
            except geometry.CircleRetry as error:
                refused = error
                status.restore(saved)
        try:
            rim, expanded = input_regions.adapt_boundary(selected.data, list(ring), set(region),
                                                         deadline, constraints=constraints,
                                                         masks=masks)
        except geometry.CircleRetry:
            if not allow_tris:
                raise
            raise refused from None
        adapted = input_regions.images(selected.data, ((tuple(rim), frozenset(expanded)),), maps, deadline,
                                       replacement=True)
        record_border_change(status,images,adapted)
        # Planning sees the face taken in as selected, so record here that it was not.
        absorbed = absorbed_faces(selected,adapted)
        if absorbed is not None:
            status.included_faces,status.repair_faces = absorbed
        whole = whole_regions(selected,adapted)
        common = (comparison_range(selected.data,images,deadline)
                  if comparison_scope is None else comparison_scope)
        return generate_disk(bm,whole,adapted,maps,deadline,status,capture_base,
                             replace(request,allow_boundary_adaptation=False),donor_source,preparation,
                             Constraints(whole.data,maps,deadline),initial,mixed_materials,
                             comparison_scope=common)
    refused = refusal()
    if refused is not None:
        raise refused
    return build_disk(bm, selected, request, images, deadline, status,
                      donor_source, preparation, constraints, initial).publish(status, capture_base)


def record_border_change(status: ProjectionStatus, before: list[input_regions.Image],
                         after: list[input_regions.Image]) -> None:
    original = {f for image in before for f in image.faces}
    replaced = {f for image in after for f in image.faces}
    added, preserved = len(replaced-original), len(original-replaced)
    status.adapted_faces += added
    status.preserved_faces += preserved
    if status.density_factor is not None:
        count, offset = status.density_recovery or (len(original), 0)
        status.density_recovery = count, offset+preserved-added


def mirrored_materials(data: MeshData, region: frozenset[int], image: input_regions.Image,
                       slots: Integers, constraints: Constraints
                       ) -> tuple[list[tuple[list[int],int]],list[tuple[int,...]]]:
    """Check each region face's slot against its reflected face in `image`.

    Returns the reflected triangles and quads that have no whole image face, with the
    vertices to show for each; the caller checks that surface in their slot covers them.
    Python Code Only: the Rust helper checks in its fill calls (`material_source::check_images`).
    """
    unmapped = 'Input is not symmetric: a material face has no mirror vertex correspondence.'
    no_face = 'Input is not symmetric: the reflected vertices do not form a matching source face.'
    def differing(own: int,other: int) -> str:
        return f'Input is not symmetric: matching source faces use material slots {own} and {other}.'
    by_vertices = {frozenset(integer_list(data.corners(f))):slots.item(f) for f in image.faces}
    missing: list[tuple[list[int],int]] = []
    diagnostics: list[tuple[int,...]] = []
    for f in sorted(region):
        original = data.corners(f)
        corners = original
        for axis,mapping in constraints.maps:
            if image.mask & (1<<axis):
                corners = mapping[corners]
                if corners.min()<0:
                    raise SourceSymmetryError(unmapped,tuple(integer_list(original)))
        mirrored = frozenset(integer_list(corners))
        other = by_vertices.get(mirrored)
        if other!=slots.item(f):
            vertices = tuple(sorted(mirrored.union(integer_list(original))))
            if other is None:
                if len(mirrored)==len(original) and len(original) in (3,4):
                    missing.append((integer_list(corners),slots.item(f)))
                    diagnostics.append(vertices)
                    continue
                raise SourceSymmetryError(no_face,vertices)
            raise SourceSymmetryError(differing(slots.item(f),other),vertices)
    return missing,diagnostics


def check_mirrored_materials(data: MeshData, images: list[input_regions.Image], slots: Integers | None,
                             constraints: Constraints) -> bool:
    """Whether reflected images carry several materials, refusing one that cannot match.

    Uniform regions use their own donors. A region with an interface needs a
    matching source surface in each reflected face's material slot.
    """
    if len(images)<2 or slots is None or not any(
            len({slots.item(f) for f in image.faces})>1 for image in images):
        return False
    region = images[0].faces
    for image in images[1:]:
        missing,diagnostics = mirrored_materials(data,region,image,slots,constraints)
        if missing:
            target = [(integer_list(data.corners(f)),slots.item(f)) for f in image.faces]
            failed = material_plan.unmatched_diagonal(data,target,missing)
            if failed is not None:
                raise SourceSymmetryError('Input is not symmetric: a reflected face has no matching surface in its material slot.',
                                          diagnostics[failed])
    return True


def build_disk(bm: BMesh, selected: Selection, request: plans.Request,
               images: list[input_regions.Image], deadline: float | None,
               status: ProjectionStatus, donor_source: recovery.MeshState | None, preparation: Preparation | None,
               constraints: Constraints, initial: dict[int, Vector]) -> 'DiskGeometry':
    region = images[0].faces
    if (request.mode!='ADAPTIVE' or request.goal!='ORIGINAL' or not request.mixed(region)
            or fill_refinement.first_only.get()):
        return build_trial(bm,selected,request,images,deadline,status,donor_source,preparation,constraints,initial)
    density = status.density_factor
    compare = density is not None and status.inset_density and request.density_walk is None and not status.density_scan
    scales = (1.,1.1,1/1.1,1.25,1/1.25) if compare else (1.,)
    target = None if density is None else len(region)*status.density_search_target(density)
    common = comparison_range(selected.data,images,deadline)
    best: tuple[candidate_audit.Key,DiskGeometry,ProjectionStatus] | None = None
    refused: geometry.CircleRetry | None = None
    stop = deadline
    try:
        pending = deque[tuple[float,float | None]]((scale,None) for scale in scales)
        while pending:
            scale,tighter = pending.popleft()
            variant = replace(request,material_scale=scale)
            trial = status.snapshot()
            candidate = None
            try:
                tolerance = batch_surface_rows.surface_tolerance.get()
                with batch_surface_rows.surface_fit(tolerance if tighter is None else tighter):
                    candidate = build_trial(bm,selected,variant,images,stop,trial,donor_source,
                                            preparation,constraints,initial.copy())
                if tighter is not None:
                    _ = measure_fit(candidate,trial,stop)
                count = len(candidate.phase.created_faces[0])
                measured = score_recovery(candidate.phase,common)
                rank = fill_score.Rank.measured(fit_error(trial),target,count,measured.rank()[0],trial.source_gap,tolerance)
                evidence=rank.score()
                if compare and density is not None and density>0. and status.density_unit_area is not None:
                    area=status.density_unit_area/density
                    created={f for rows in candidate.phase.created_faces for f in rows}
                    spacing=density_policy.physical_fit(candidate.phase.data,created,area,stop)
                    if spacing is not None:
                        rank=rank.with_spacing(*spacing)
                        evidence=rank.score()
                        evidence=replace(evidence,terms=(*evidence.terms,('target_area',area),
                            ('area_ratio',spacing[0]),('area_deviation',spacing[1]),('minimum_ratio',.5)),
                            key=(rank.excess,float(spacing[0]<.5),rank.cost,rank.density))
                in_range=False
                if (walk:=request.density_walk) is not None:
                    lo,hi=trial.density_search_target(walk[2]),trial.density_search_target(walk[3])
                    ratio=count/len(region)
                    in_range=lo<=ratio<hi
                    evidence=replace(evidence,terms=(*evidence.terms,('lower',lo),('upper',hi),('ratio',ratio)),
                                     key=(rank.excess,float(not in_range),rank.cost,rank.density))
                candidate.assess("material recovery",evidence)
                explore = (not in_range and trial.source_gap>16*float(np.finfo(np.float32).eps)
                           and fill_score.surface_fit_weight.get()>0.)
                if (tighter is None and not trial.surface_unmeasured
                        and (trial.surface_gap is not None or explore)):
                    attained = trial.source_gap*sqrt(count/len(region))
                    pending.appendleft((scale,min(tolerance,attained)/sqrt(2)))
                if best is None or evidence.key<best[0]:
                    if best is not None:
                        best[1].free()
                    best = evidence.key,candidate,trial
                    candidate = None
                    if rank.excess==0. and fill_refinement.started.get() is not None:
                        if compare:
                            until = monotonic()+fill_refinement.window_seconds(0.)
                            stop = until if stop is None else min(stop,until)
                        else:
                            stop = fill_refinement.deadline(stop,measured.worst_cell)
            except geometry.CalculationLimit:
                if best is None:
                    raise
                best[2].search_limited = True
                break
            except geometry.CircleRetry as error:
                refused = refused or error
                # A completed rejection remains diagnostic when the next
                # optional scale cannot even start.
                if stop is not None and monotonic()>=stop:
                    break
            finally:
                if candidate is not None:
                    candidate.free()
        if best is None:
            assert refused is not None
            raise refused
        status.restore(best[2])
        winner,best = best[1],None
        return winner
    finally:
        if best is not None:
            best[1].free()


def build_trial(bm: BMesh, selected: Selection, request: plans.Request,
               images: list[input_regions.Image], deadline: float | None,
               status: ProjectionStatus, donor_source: recovery.MeshState | None, preparation: Preparation | None,
               constraints: Constraints, initial: dict[int, Vector]) -> 'DiskGeometry':
    """Build a disk whose source region and reflected images have already been resolved."""
    geometry.check_deadline(deadline, 'matching mirrored regions')
    ring, region = images[0].ring, images[0].faces
    slots = request.material_slots
    if check_mirrored_materials(selected.data,images,slots,constraints):
        request = replace(request,material_maps=constraints.maps)
    set_density_bounds(status,images)
    masks = tuple(image.mask for image in images if image.mask and set(image.ring) == set(ring))
    maps = constraints.maps
    targets = input_regions.rim_targets(selected.data, images)
    moved = conform(selected.data, targets, {f for image in images for f in image.faces}, deadline)
    if moved:
        initial.update(moved)
        selected=Selection(selected.data.updated({v:(p.x,p.y,p.z) for v,p in moved.items()}))
        constraints = Constraints(selected.data, maps, deadline)
        status.conformed += len(moved)
    constraints.check_ring(ring, masks, initial)
    if status.density_factor is not None and (
            not region or plans.has_holes(selected.data, ring, set(region))):
        raise geometry.CircleRetry('This density mode needs source faces in a disk patch without '
                                    + 'holes.')
    goal = plans.resolve_goal(selected.data, [(ring,set(region))], request.mode, request.goal,
                              request.flat_fallback, deadline, status)
    resolved_request = replace(request, goal=goal)
    tangent = resolved_request.tangent()
    attributes = None if donor_source is None else FacePhase.unchanged(donor_source,selected.data.source)
    def capture(faces: tuple[int, ...]) -> Donor:
        cached = _trial_donors.get()
        if cached is None or cached[0] is not bm or cached[1] is not donor_source:
            return attributes.donor(faces) if attributes else donor(bm,set(faces),None)
        if faces not in cached[2]:
            cached[2][faces] = attributes.donor(faces) if attributes else donor(bm,set(faces),None)
        return cached[2][faces].clone()
    try:
        result = plans.plan(selected.data, ring, set(region), resolved_request,
            deadline, status, capture, masks=masks, positions=initial)
    except geometry.CircleRetry as error:
        # Every generated layout crossed the plane: say what permits one that does.
        if geometry.Reason.SEAM_CROSSING in error.reasons:
            plans.advise_seam(error)
        raise
    def finalize(record: Region, state: ProjectionStatus) -> DiskGeometry:
        finished = finish_geometry(bm, selected, record, request.mode, state, deadline,
            request.surrounding_layers,request.relax_boundary,tangent,images,attributes,
            initial,preparation,constraints=constraints,original_surface=goal=='ORIGINAL')
        assert isinstance(finished, DiskGeometry)
        return finished

    preserve_seams = (goal=='ORIGINAL' and result.materials is not None
                      and len(set(result.materials))>1)
    trial = status.snapshot() if preserve_seams else None
    finished = finalize(result,status)
    if trial is None:
        return finished
    candidate: DiskGeometry | None = None
    try:
        _ = measure_fit(finished,status,deadline)
        tolerance=batch_surface_rows.surface_tolerance.get()
        refine=(request.density_walk is not None and request.mode=='ADAPTIVE'
                and not status.surface_unmeasured and status.surface_gap is None
                and status.source_gap>16*float(np.finfo(np.float32).eps)
                and fill_score.surface_fit_weight.get()>0.)
        if (status.surface_gap is not None or refine) and not fill_refinement.first_only.get():
            ratio=len(finished.phase.created_faces[0])/len(region)
            limit=status.source_gap*sqrt(ratio/2) if refine else tolerance
            with batch_surface_rows.surface_fit(limit):
                fitted = fit_material_coverage(selected.data,result,masks,status.seam_axes,deadline,
                    inset_fixed=not refine and status.inset_density and status.density_factor is not None)
            if fitted is not None:
                layout,slots = fitted
                copied = None if result.donor is None else result.donor.clone()
                candidate = finalize(replace(result,layout=layout,relaxed=None,materials=slots,
                                             donor=copied,prepared=None),trial)
                _ = measure_fit(candidate,trial,deadline)
                common=comparison_range(selected.data,images,deadline)
                density=status.density_factor
                target=None if density is None else len(region)*status.density_search_target(density)
                def assess(fill: DiskGeometry, state: ProjectionStatus) -> fill_score.Rank:
                    rank=fill_score.Rank.measured(fit_error(state),target,len(fill.phase.created_faces[0]),
                        score_recovery(fill.phase,common).rank()[0],state.source_gap,tolerance)
                    evidence=rank.score()
                    fill.assess("material coverage",replace(evidence,terms=(*evidence.terms,('coverage_limit',limit))))
                    return rank
                before=assess(finished,status)
                candidate.evidence=finished.evidence
                if assess(candidate,trial)<before:
                    status.restore(trial)
                    finished,candidate = candidate,finished
    except geometry.CalculationLimit:
        status.search_limited=True
    except geometry.CircleRetry:
        pass
    except BaseException:
        finished.free()
        raise
    finally:
        if candidate is not None:
            candidate.free()
    return finished


def rim_faces(data: MeshData, ring: tuple[int,...]) -> tuple[int,...]:
    """The faces on the edges of `ring`."""
    data.index()
    edges = {e for a,b in zip(ring,ring[1:]+ring[:1]) for e in integer_list(data.vertex_edges.at(a))
             if b in (data.source.edges.item(e,0),data.source.edges.item(e,1))}
    return tuple(sorted({f for e in edges for f in integer_list(data.edge_faces.at(e))}))


def measure_fit(candidate: 'DiskGeometry', status: ProjectionStatus, deadline: float | None) -> float:
    try:
        gap,target,status.source_gap=fit_excess(candidate.data,candidate.records,candidate.phase,deadline)
    except geometry.CalculationLimit:
        status.search_limited=True
        status.surface_unmeasured=True
        return float('inf')
    status.surface_unmeasured=False
    status.surface_gap=(gap,target) if gap>target else None
    return gap-target


def fit_excess(data: MeshData, records: tuple[Region,...], phase: splice.Phase, deadline: float | None) -> tuple[float,float,float]:
    """Largest miss in mesh units and worst gap in source face widths, even on a pass.

    Each region's created faces on `phase` are compared with its donor faces on `data`.
    Python Code Only's measurement; the Rust helper measures in the request's call
    (`disk_input::composed_fit_excess`).
    """
    regions=[(record.faces,created) for record,created in zip(records,phase.created_faces,strict=True)
             if record.faces and len(created)]
    measured=(0.,0.)
    source_gap=0.
    for members,created in regions:
        corners={f:integer_list(data.corners(f)) for f in members}
        source=batch_surface_rows.triangle_source(data,corners,
            sorted({v for face in corners.values() for v in face}))
        result=source_repair.layout(phase.data.source.positions,
            [tuple(integer_list(phase.data.corners(f))) for f in created])
        gap=batch_surface_rows.sampled_gap(result,source,deadline)
        target=batch_surface_rows.surface_tolerance.get()*sqrt(source.area/len(created))
        source_gap=max(source_gap,gap/sqrt(source.area/len(members)))
        if gap-target>measured[0]-measured[1]:
            measured=gap,target
    return *measured,source_gap


@dataclass
class DiskGeometry:
    bm: BMesh
    data: MeshData
    phase: splice.Phase
    base_data: MeshData
    records: tuple[Region, ...]
    selected: tuple[bool, ...]
    source: recovery.MeshState | None
    tangent: bool
    # Rim positions prepared as explicit coordinates, which the attribute donors follow.
    placed: dict[int,Vector] = field(default_factory=dict[int,Vector])

    evidence: candidate_audit.Candidate | None = None

    def assess(self,stage: str,score: candidate_audit.Score) -> None:
        layout=source_repair.layout(self.phase.data.source.positions,
            [tuple(integer_list(self.phase.data.corners(f))) for rows in self.phase.created_faces for f in rows])
        parents=evidence_parents(self.evidence,self.records)
        self.evidence=candidate_audit.assess(stage,0,layout.points,layout.faces,score.parameters,
                                             score.terms,score.key,parents)

    def free(self) -> None:
        for record in self.records:
            record.free()
        self.records = ()
        if self.source is not None:
            self.source.free()
            self.source = None

    def publish(self, status: ProjectionStatus,
                capture_base: Callable[[BasePatch], None] | None) -> tuple[Replacement, int]:
        try:
            if self.source is None:
                self.source = recovery.MeshState.capture(self.bm, compress=False)
            publication = Publication.create(self.source, self.data, self.records,
                self.selected, phase=self.phase)
            publication.evidence=self.evidence
            count = len(self.records)
            self.records = ()
            try:
                if any(record.donor is None for record in publication.records):
                    phase = FacePhase.unchanged(publication.source, self.data.source)
                    try:
                        for record in publication.records:
                            if record.donor is None:
                                # An opening has no faces of its own: its fill takes its
                                # attributes from the faces across its rim.
                                record.donor = phase.donor(record.faces or rim_faces(self.data,record.ring))
                                if self.placed:
                                    record.donor.reposition(
                                        sorted(set(record.ring)|set(record.vertices)),self.placed)
                    finally:
                        phase.free()
                if capture_base is not None:
                    base = publication.positioned(self.base_data.source.positions, data=self.base_data)
                    capture_base(BasePatch(None, tuple(row for rows in self.phase.created_faces
                        for row in rows), count, replace(status.snapshot(), candidate_projection=None),
                        self.tangent, publication=base, fill_source=self.data))
                return Replacement.topology_plan(self.bm, publication), count
            except BaseException:
                publication.free()
                raise
        finally:
            self.free()


def comparison_range(data: MeshData, images: list[input_regions.Image],
                     deadline: float | None) -> set[int]:
    """Use the original regions and their border changes for every fitted trial."""
    common: set[int] = set()
    for faces in dict.fromkeys(image.faces for image in images):
        common.update(faces)
        common.update(input_regions.boundary_variants(data,faces,deadline)[0])
    return common


def score_recovery(phase: splice.Phase, common: set[int]) -> quality.ResultQuality:
    """Compare fallback trials over the same source neighborhood and finished geometry."""
    scored = {phase.face_rows.item(f) for f in common if phase.face_rows.item(f)>=0}
    scored.update(f for rows in phase.created_faces for f in rows)
    return quality.measure_plan(phase.data,phase.data.source.positions,tuple(sorted(scored)))


def score_plan(plan: Replacement,data: MeshData,common: set[int]) -> quality.ResultQuality:
    if plan.publication is not None:
        return score_recovery(plan.publication.phase,common)
    coordinates=plan.coordinates
    assert coordinates is not None
    points=data.source.positions.copy()
    points[coordinates.indices]=coordinates.positions
    return quality.measure_plan(data,points,tuple(sorted(common)))


def rank_plan(measured: quality.ResultQuality,previous: quality.ResultQuality | None,
              density: tuple[float,int] | None,previous_density: tuple[float,int] | None
              ) -> tuple[quality.ResultQuality,bool]:
    def miss(request: tuple[float,int] | None) -> float:
        return 0. if request is None else fill_score.density_miss(request[1],request[0])
    current = measured.rank()[0]+fill_score.density_cost(miss(density))
    if previous is None:
        return measured,isfinite(current)
    old = previous.rank()[0]+fill_score.density_cost(miss(previous_density))
    return measured,isfinite(current) and current<old-1e-5*max(1.,abs(old))


def competing_borders(bm: BMesh,selected: Selection,images: list[input_regions.Image],
                      constraints: Constraints,request: plans.Request,status: ProjectionStatus,
                      deadline: float | None,donor: recovery.MeshState | None,
                      save: Callable[[BasePatch],None] | None,ordinary: FillTrial) -> tuple[Replacement,int]:
    """Keep the selected border eligible while comparing permitted repairs."""
    if not fill_refinement.first_only.get() and len(images[0].ring)%2 == 0:
        result = recover(bm,selected,images,constraints.maps,deadline,status,save,request,donor)
        if result is not None:
            return result
    alternate = status.snapshot()
    bases: list[BasePatch] = []
    rejected: list[CandidateRefusal] = []
    try:
        try:
            result = ordinary(deadline, bases.append if save is not None else None)
        except (geometry.CircleRetry, geometry.CalculationLimit) as failure:
            for base in bases:
                base.free()
            bases.clear()
            try:
                repaired = recover(bm,selected,images,constraints.maps,deadline,alternate,
                    bases.append if save is not None else None,request,donor,
                    original=False,rejected=rejected)
            except geometry.CalculationLimit as unfinished:
                unfinished.candidates += failure.candidates+tuple(rejected)
                if isinstance(failure, geometry.CircleRetry):
                    unfinished.detail = refused_layouts(failure)
                    raise
                failure.candidates += tuple(rejected)
                raise failure
            except geometry.CircleRetry as declined:
                failure.candidates += tuple(rejected)+declined.candidates
                raise failure
            if repaired is None:
                failure.candidates += tuple(rejected)
                raise failure
            status.restore(alternate)
            result = repaired
        if save is not None and bases:
            save(bases.pop())
        return result
    finally:
        for base in bases:
            base.free()


def distorted_created_face(phase: splice.Phase) -> bool:
    data = phase.data
    for rows in phase.created_faces:
        for face in rows:
            vertices = integer_list(data.corners(face))
            points = [Vector(tuple(data.source.positions.item(v,axis) for axis in range(3)))
                      for v in vertices]
            for i,center in enumerate(points):
                u,v = points[i-1]-center,points[(i+1)%len(points)]-center
                squared = u.length_squared+v.length_squared
                if squared==0 or squared>10*u.cross(v).length:
                    return True
    return False


class NoStop(Exception):
    """An engine Density walk settled on no stop: what it tried and what it established."""
    def __init__(self, tried: list[float], refusals: list[tuple[str,int,str | None]], limited: bool,
                 minimum: float, expired: bool, candidates: tuple[CandidateRefusal,...] = ()) -> None:
        super().__init__()
        self.tried: list[float] = tried
        # Each refusal's message with its `geometry.Reason` bits.
        self.refusals: list[tuple[str,int,str | None]] = refusals
        self.limited: bool = limited
        self.minimum: float = minimum
        self.expired: bool = expired
        self.candidates: tuple[CandidateRefusal,...] = candidates


def set_density_bounds(status: ProjectionStatus, images: list[input_regions.Image]) -> None:
    """Record the image counts and the quad bound of a Density fill's fixed border."""
    if status.density_factor is None:
        return
    groups = {image.faces for image in images}
    status.set_density_images(len(images[0].faces),[len(group) for group in groups])
    if images[0].faces:
        status.density_floor = max(0,len(images[0].ring)//2-1)*len(groups)/sum(map(len,groups))


def engine_disk(bm: BMesh, selected: Selection, request: plans.Request, status: ProjectionStatus,
                capture_base: Callable[[BasePatch],None] | None,
                donor_source: recovery.MeshState | None, walk: tuple[float,int] | None,
                filled: NativeFilled, deadline: float | None) -> tuple[Replacement,int]:
    """Publish a disk the request's one Rust call filled (`region_disk.rs`).

    The Rust helper tries the disk's mirror images in their canonical order, or with
    `walk` (a density station and direction) takes one Denser or Looser step whose every
    target tries them in that order. For each image it refuses a moved rim that must keep
    material borders, plans on the whole regions, checks reflected materials and searches
    the selected border, then the permitted border changes. `filled` holds its outcome
    or the failure of the call itself.
    """
    engine = current_engine()
    assert engine is not None
    with geometry.native_call('preparing the fill search', refusal=boundary.native_refusal):
        planned,prepared,absorbed,changes,solved,browsed,failure = stage_result(filled,filled.disk_fill)
    images = input_regions.unpack_images(planned)
    region = images[0].faces
    if prepared is not None:
        selected = Selection(selected.data.bind_prepared(*prepared,engine))
    if absorbed is not None:
        status.included_faces,status.repair_faces = absorbed
    if failure is not None:
        stage,error = failure
        if walk is None and stage!='preparing the fill search':
            set_density_bounds(status,images)
        try:
            with geometry.native_call(stage, refusal=boundary.native_refusal):
                raise error
        except geometry.CircleRetry as refused:
            if stage=='searching for a fill' and geometry.Reason.SEAM_CROSSING in refused.reasons:
                plans.advise_seam(refused)
            raise
    if browsed is None:
        assert solved is not None
        set_density_bounds(status,images)
        try:
            found = publish_solved(selected,solved,request,status,capture_base,deadline,bm,
                                   donor_source,changes=changes,region=region)
        except geometry.CircleRetry as error:
            if geometry.Reason.SEAM_CROSSING in error.reasons:
                plans.advise_seam(error)
            raise
        if found is None:
            raise geometry.CircleRetry('Topopatch found no usable fill for the borders it tried.')
        return found
    assert walk is not None
    chosen,bounded,tried,refusals,limited,minimum,expired,rejected = browsed
    if bounded:
        raise density_policy.ReachedKnownStation
    if chosen is None:
        raise NoStop(tried,refusals,limited,minimum,expired,candidate_refusals(rejected))
    target,result = chosen
    trial = status.snapshot()
    trial.density_factor,trial.density_scan = target,0
    set_density_bounds(trial,images)
    def keep(base: BasePatch) -> None:
        base.status.density_factor,base.status.density_scan = walk
        assert capture_base is not None
        capture_base(base)
    found = publish_solved(selected,result,request,trial,None if capture_base is None else keep,
                           deadline,bm,donor_source,changes=changes,region=region)
    assert found is not None
    trial.search_limited |= limited
    trial.density_factor,trial.density_scan = walk
    status.restore(trial)
    return found

def candidate_refusals(rejected: list[NativeCandidateRefusal]) -> tuple[CandidateRefusal, ...]:
    rows: list[CandidateRefusal] = []
    for border,stage,error,measured in rejected:
        details = failure_details(error)
        source_vertex = details.source_reflection_vertex
        vertices = details.vertices or (() if source_vertex is None else (source_vertex,))
        rows.append(CandidateRefusal(border,stage,str(error),details.reasons,
                                     vertices,measured,details.diagnostic or ''))
    return tuple(rows)


def publish_solved(selected: Selection, solved: NativeSolved, request: plans.Request,
                   status: ProjectionStatus, capture_base: Callable[[BasePatch],None] | None,
                   deadline: float | None, bm: BMesh, donor_source: recovery.MeshState | None,
                   *, changes: bool, region: frozenset[int] | None) -> tuple[Replacement,int] | None:
    """Publish the independently constructed winner or report the search refusal."""
    engine = current_engine()
    assert engine is not None
    winner, limited, assessed, refusal, tried, materials, rejected = solved
    candidates = candidate_refusals(rejected) if winner is None or development.active() else ()
    development.event('border_recovery', assessed=assessed, limited=limited)
    if development.active() and candidates:
        development.event('candidate_refusals', candidates=development.refused_candidates(candidates))
    development.event('fill_families', tried=[family for family,_ in tried],
                      face_counts=[faces for _,faces in tried])
    if winner is not None:
        report_origins(engine,record_layouts(winner[3]))
    def require_winner() -> None:
        if refusal is not None:
            if isinstance(refusal,engine.ReflectionError):
                vertex = failure_details(refusal).source_reflection_vertex
                if vertex is not None:
                    message = str(refusal) or 'The input does not match the enabled mirror symmetry.'
                    raise symmetry.SourceSymmetryError(message,(vertex,)) from refusal
                if region and request.mixed(region):
                    raise material_plan.source_symmetry_refusal() from refusal
                message = str(refusal) or 'The fitted patch does not match the enabled mirror symmetry.'
                raise symmetry.SymmetryError(message) from refusal
            # A fill that follows the selected surface reports the intersections it
            # inherits from that surface in place of the search's refusal (`region_disk.rs`).
            if limited and changes:
                # The selected border was refused, but the permitted border changes were
                # not all tried. That is an unfinished search, not a finding about them.
                error = geometry.CalculationLimit('exploring border allowances')
                error.detail = refused_layouts(refusal)
                error.diagnostic = failure_details(refusal).diagnostic or ''
                raise error
            with geometry.native_call('searching for a fill', refusal=boundary.native_refusal):
                raise refusal
        if limited:
            raise geometry.CalculationLimit('searching for a fill')
        geometry.check_deadline(deadline,'searching for a fill')
        if candidates:
            raise geometry.CircleRetry('Topopatch found no usable fill for the borders it tried.')
    if winner is None:
        try:
            require_winner()
        except RefusedInput as error:
            error.candidates = candidates
            raise
        return None
    (prepared,rim), composition, moved, rows, footprint, fit, sizes = winner
    data = selected.data
    if prepared is not None:
        data = data.bind_prepared(*prepared[0],engine)
    phase = splice.bind_native(data,composition,engine)
    final = replace(phase,data=phase.data.updated(dict(moved))) if moved else phase
    records = engine_records(rows)
    added,preserved,included,repaired,disabled,folded = footprint
    (missed,outside,fraction,started,level,fit_limited,alternate,flat,unrelaxed,loops,
     status.surface_gap,status.surface_unmeasured) = fit
    if sizes is not None:
        before,after,original,made,minimum = sizes
        status.density_sizes += ((before,after),)
        status.density_counts = ((original,made),)
        status.density_minimum += minimum
        status.density_recovery = original,preserved-added
    status.adapted_faces += added
    status.preserved_faces += preserved
    status.conformed += rim.count
    # Faces the region absorbed before planning stay reported unless the fit adds its own.
    if included or not status.included_faces:
        status.included_faces, status.repair_faces = included,repaired
    status.original_disabled |= disabled
    status.folded_source |= folded
    status.missed += missed
    status.outside += outside
    status.projection_fraction = min(status.projection_fraction,fraction)
    status.projection_started |= started
    status.search_limited |= limited or fit_limited
    status.alternate_layout |= alternate
    if unrelaxed:
        status.relaxation_fraction = 0.
    status.triangles = sum((relaxed or layout).triangle_count for *_,layout,relaxed,_ in rows)
    if materials is not None:
        # Every image of a mixed-material fill carries the face slots the contest chose.
        slots,fitted_levels = materials
        for record in records:
            record.materials = tuple(slots)
        plans.apply_material_use(status,fitted_levels)
    if level is not None:
        status.coarse_used.append(level)
        status.coarse_fallback |= level != status.coarse_spacing
    if request.mode in ('CONCENTRIC','CONCENTRIC_GRID'):
        # An inset reports the ring count it used; an explicit count is used as given.
        if loops is not None:
            status.fitted_loops = loops
        elif status.loops>=0:
            status.fitted_loops = status.loops
    elif loops is not None and request.mode=='GRID' and status.coarse_spacing==0:
        status.coarse_used.append(0)
    tangent = replace(request,goal='FLAT').tangent() if flat else request.tangent()
    return DiskGeometry(bm,data,final,phase.data,records,tuple(row[-1] for row in rows),
        None if donor_source is None else donor_source.clone(),tangent).publish(status,capture_base)


def fit_error(status: ProjectionStatus) -> float:
    if status.surface_unmeasured:
        return float('inf')
    if status.surface_gap is None:
        return 0.
    gap, target = status.surface_gap
    return gap/target-1.


def recover(bm: BMesh, selected: Selection, images: list[input_regions.Image],
            maps: tuple[tuple[int,Integers],...], deadline: float | None, status: ProjectionStatus,
            capture_base: Callable[[BasePatch],None] | None, request: plans.Request,
            donor_source: recovery.MeshState | None, *, original: bool=True,
            rejected: list[CandidateRefusal] | None = None
            ) -> tuple[Replacement,int] | None:
    """Select the best completed border repair before changing the Blender mesh."""
    if rejected is None:
        rejected = []
    ring,region = images[0].ring,images[0].faces
    before = status.snapshot()
    assessed = 0
    refinement_seconds = 1.
    variants = input_regions.cleanse_queue(selected.data,region,deadline,original=original and len(ring)%2==0,
                                          pairs=True, short_rims=True)
    self_masks = tuple(image.mask for image in images if image.mask and image.faces == region)
    mirrored_variants = (input_regions.boundary_variants(selected.data, region, deadline)
                         if self_masks else [])
    tried_mirrors: set[frozenset[int]] = set()

    def mirror_vertex(row: int, mask: int) -> int | None:
        for axis, mapping in maps:
            if mask & (1 << axis):
                row = mapping.item(row)
                if row < 0:
                    return None
        return row

    def take() -> tuple[list[input_regions.Image],int,int] | None:
        while True:
            candidate = variants.take()
            if candidate is None:
                return None
            if self_masks:
                candidate = input_regions.mirrored_recovery(selected.data, region, candidate,
                    mirrored_variants, self_masks, mirror_vertex)
                if not candidate or frozenset(candidate) in tried_mirrors:
                    continue
                tried_mirrors.add(frozenset(candidate))
            rim = boundary.region_boundary(selected.data, candidate,
                deadline=deadline, expand=False)
            if len(rim)%2:
                continue
            candidate_images = input_regions.images(selected.data,
                ((tuple(rim), frozenset(candidate)),), maps, deadline, replacement=True)
            if any(request.mixed(image.faces) for image in candidate_images):
                continue
            replacement_faces = {f for image in candidate_images for f in image.faces}
            # A parity repair can leave a triangle, but must rebuild selected n-gons.
            if any(len(selected.data.corners(f))>4 for f in original_faces-replacement_faces):
                continue
            added = len(replacement_faces-original_faces)
            preserved = len(original_faces-replacement_faces)
            return candidate_images,added,preserved

    # Compare the same source neighborhood, including faces a contracted trial leaves behind.
    original_faces = {f for image in images for f in image.faces}
    common = comparison_range(selected.data,images,deadline)
    best: tuple[Replacement,int] | None = None
    best_bases: list[BasePatch]=[]
    best_quality: quality.ResultQuality | None = None
    best_density: tuple[float, int] | None = None
    best_status = before
    timed_out = False
    try:
        while True:
            if best is not None:
                if fill_refinement.first_only.get():
                    break
                if assessed > 1 and fit_error(best_status) == 0. and fill_refinement.finished(
                        10. if refinement_seconds == 2. else 1.):
                    best_status.search_limited = True
                    break
            trial: tuple[Replacement,int] | None = None
            bases: list[BasePatch]=[]
            enumerating=True
            kind = 'changed'
            try:
                offer=take()
                enumerating=False
                if offer is None:
                    break
                candidate_images,added,preserved=offer
                kind = 'expanded' if added else 'cleansed' if preserved else 'selected'
                # ordinary_disk expands only the selected images. Marking both sides
                # here also hides the faces absorbed by the repair from its report.
                data=selected.data
                status.restore(before)
                status.adapted_faces += added
                status.preserved_faces += preserved
                if status.inset_density:
                    status.density_recovery = len(original_faces), preserved-added
                trial=ordinary_disk(bm,selected,candidate_images,maps,deadline,status,
                    bases.append if capture_base is not None else None,request,donor_source,None,
                    Constraints(data,maps,deadline),{},False,comparison_scope=common)
                if trial[0].coordinates is not None:
                    flags=whole_regions(selected,candidate_images).data.source.flags
                    trial[0].selection=flags['.select_vert'],flags['.select_edge'],flags['.select_poly']
                density = None
                if status.inset_density and status.density_factor is not None:
                    (source_count, made), = status.density_counts
                    density = status.density_factor*source_count, made
                error = fit_error(status)
                previous_error = fit_error(best_status) if best is not None else float('inf')
                better_fit = error < previous_error
                measured = score_plan(trial[0],data,common)
                base_cost=measured.rank()[0]
                measured = replace(measured, shape_cost=(measured.shape_cost or 0.)
                                           +fill_score.Goal(source_gap=status.source_gap,allowances=added+preserved).penalty(0))
                measured,accepted = rank_plan(measured,None if better_fit else best_quality,density,best_density)
                publication=trial[0].publication
                if publication is not None:
                    stamp=fill_score.Rank.measured(error,None if density is None else density[0],
                        1 if density is None else density[1],base_cost,status.source_gap,
                        batch_surface_rows.surface_tolerance.get()).adjusted(added+preserved).score()
                    phase=publication.phase
                    placed=source_repair.layout(phase.data.source.positions,
                        [tuple(integer_list(phase.data.corners(f))) for rows in phase.created_faces for f in rows])
                    predecessors=evidence_parents(publication.evidence,publication.records)
                    publication.evidence=candidate_audit.assess('border recovery',0,placed.points,placed.faces,
                        stamp.parameters,(*stamp.terms,('accepted',float(error<=previous_error and accepted)),
                        ('added',added),('preserved',preserved)),stamp.key,predecessors)
                assessed += 1
                if error <= previous_error and accepted:
                    refinement_seconds = 2. if trial[0].publication and distorted_created_face(trial[0].publication.phase) else 1.
                    if best is not None:
                        best[0].free()
                    for base in best_bases:
                        base.free()
                    best_bases,bases=bases,[]
                    best = trial
                    best_quality = measured
                    best_density = density
                    trial = None
                    best_status = status.snapshot()
            except (geometry.CalculationLimit,TimeoutError) as error:
                rejected.append(CandidateRefusal(kind,
                    'preparing the fill' if enumerating else 'fitting the fill',str(error),0,(),None,
                    error.diagnostic if isinstance(error,geometry.CalculationLimit) else ''))
                best_status.search_limited = True
                timed_out = True
                if enumerating or deadline is not None and monotonic() >= deadline:
                    break
                continue
            except RefusedInput as error:
                if error.candidates:
                    rejected.extend(replace(candidate,border=kind) for candidate in error.candidates)
                else:
                    reasons = error.reasons.value if isinstance(error,geometry.CircleRetry) else 0
                    rejected.append(CandidateRefusal(kind,
                        'preparing the fill' if enumerating else 'fitting the fill',str(error),
                        reasons,error.vertices,None,error.diagnostic))
                continue
            finally:
                if trial is not None:
                    trial[0].free()
                for base in bases:
                    base.free()
        development.event('border_recovery',assessed=assessed,limited=best_status.search_limited)
        if rejected and development.active():
            development.event('candidate_refusals',
                              candidates=development.refused_candidates(tuple(rejected)))
        if best is not None:
            status.restore(best_status)
            if capture_base is not None and best_bases:
                capture_base(best_bases.pop())
            result,best=best,None
            return result
    finally:
        if best is not None:
            best[0].free()
        for base in best_bases:
            base.free()
    status.restore(before)
    if timed_out:
        raise geometry.CalculationLimit('exploring border allowances')
    geometry.check_deadline(deadline, 'exploring border allowances')
    return None


def complete(bm: BMesh, selected: Selection, result: Region, mode: 'plans.PatchInterior',
             status: ProjectionStatus, deadline: float | None, surrounding_layers: int,
             relax_boundary: bool, tangent: bool,
             images: list[input_regions.Image], attributes: Phase | FacePhase | None,
             initial: dict[int, Vector], preparation: Preparation | None,
             capture_base: Callable[[BasePatch], None] | None, *,
             additional: tuple[tuple[Region, bool], ...] = (),
             constraints: Constraints | None = None, original_surface: bool = False
             ) -> tuple[Replacement, int]:
    finished = finish_geometry(bm, selected, result, mode, status, deadline, surrounding_layers,
        relax_boundary, tangent, images, attributes, initial, preparation, additional=additional,
        constraints=constraints,original_surface=original_surface)
    return finished.publish(status, capture_base) if isinstance(finished, DiskGeometry) else finished


def finish_geometry(bm: BMesh, selected: Selection, result: Region, mode: 'plans.PatchInterior',
             status: ProjectionStatus, deadline: float | None, surrounding_layers: int,
             relax_boundary: bool, tangent: bool,
             images: list[input_regions.Image], attributes: Phase | FacePhase | None,
             initial: dict[int, Vector], preparation: Preparation | None,
             *,
             additional: tuple[tuple[Region, bool], ...] = (),
             constraints: Constraints | None = None,
             original_surface: bool = False
             ) -> DiskGeometry | tuple[Replacement, int]:
    records = [result, *(record for record, _ in additional)]
    # A fill planned from an unselected mirror image selects only the user's copy. When no
    # image carries a selection (a vertex-mode border), the planned image is the user's.
    selected_images = [not images or images[0].selected
                       or not any(image.selected for image in images),
                       *(chosen for _, chosen in additional)]
    captured_attributes: FacePhase | None = None
    captured_source: recovery.MeshState | None = None
    transferred = False
    try:
        layout = result.relaxed if result.relaxed is not None else result.layout
        final_deadline = None if mode == 'ADAPTIVE' else deadline
        if layout is not None and len(images) > 1:
            if attributes is None:
                captured_source = recovery.MeshState.capture(bm)
            state = (attributes.source if isinstance(attributes, FacePhase) else
                     attributes.state if attributes is not None else captured_source)
            assert state is not None
            captured_attributes = FacePhase.unchanged(state, selected.data.source)
            copies = clone.regions(selected.data, layout, images,
                captured_attributes.donor, final_deadline, initial)
            # Uniform mirrored regions use their own donor's slot. Mixed
            # regions have already checked material correspondence.
            if result.materials is not None and len(set(result.materials)) > 1:
                for record,_ in copies:
                    record.materials = result.materials
            records.extend(record for record, _ in copies)
            selected_images.extend(chosen for _, chosen in copies)
        data = selected.data
        replaced = {f for record in records for f in record.faces}
        maps = dict(() if constraints is None else constraints.maps)
        rims = tuple(v for record in records for v in record.ring)
        def assemble() -> tuple[splice.Phase,tuple[int,...],dict[int,Vector],tuple[splice.Edit,...],candidate_audit.Candidate | None]:
            edits = tuple(splice.Edit(record.ring,record.faces,record.edges,record.vertices,
                record.relaxed if record.relaxed is not None else record.layout,selected_image)
                for record,selected_image in zip(records,selected_images,strict=True)
                if record.layout is not None)
            composed = splice.compose(data,edits,result.coordinates)
            completed_faces = (tuple(composed.face_rows.item(f) for f in result.faces)
                               if layout is None else
                               tuple(f for rows in composed.created_faces for f in rows))
            data.index()
            nearby = set(integer_list(data.affected(np.asarray(rims,dtype=np.int32))))
            defects = border.folded(data,sorted(nearby-replaced),data.source.positions)
            retained = frozenset(composed.face_rows.item(f) for f in defects
                                 if composed.face_rows.item(f)>=0)
            captured = border.capture(composed.data,completed_faces,surrounding_layers,
                relax_boundary,final_deadline,tuple(maps),
                border.Correspondence(tuple(maps.items()),composed.originals,
                    None if constraints is None else constraints.source_owner()) if maps else None,
                unchanged_invalid=retained)
            if layout is not None and border.folded(composed.data,list(completed_faces),
                                                    composed.data.source.positions):
                raise geometry.CircleRetry('The mirrored copy of the fill folds.')
            positions,sweep = boundary_positions(captured,composed,data if original_surface and relax_boundary else None,
                                           tuple(records),tangent,final_deadline)
            return composed,completed_faces,positions,edits,sweep
        composed,completed_faces,positions,edits,sweep = assemble()
        geometry.check_deadline(final_deadline, 'finishing the patches')
        if layout is None:
            return in_place_plan(bm,selected,result.faces,preparation,status,initial,
                {i: Vector(point) for i, point in result.coordinates.items()},
                {composed.originals.item(row): point for row, point in positions.items()}), 1
        def positioned(phase: splice.Phase, positions: dict[int,Vector]) -> splice.Phase:
            return replace(phase,data=phase.data.updated(
                {row:(p.x,p.y,p.z) for row,p in positions.items()})) if positions else phase
        final_phase = positioned(composed,positions)
        created = set(completed_faces)
        crossed = source_repair.exterior_contacts(final_phase.data,created,final_deadline)
        if crossed:
            before = source_repair.exterior_contacts(data,replaced,final_deadline)
            map_row = composed.face_rows.item
            pairs = source_repair.worsened_pairs(before,crossed,map_row)
            turned = {inside for inside,_ in pairs}
            if turned:
                def crossing_refusal(pairs: set[tuple[int,int]]) -> geometry.CircleRetry:
                    vertices = {v for _,outside in pairs
                                if (source_face:=map_row(outside))>=0
                                for v in integer_list(data.corners(source_face))}
                    if not vertices:
                        return geometry.CircleRetry('The replacement would cross an unselected face.')
                    return geometry.PatchProblem(
                        'The replacement would cross an unselected face. Show Problem Vertices '
                        + 'selects the retained face corners.',vertices)
                masks = tuple(1<<axis for axis in maps)
                if (not source_repair.mirrored_faces(composed.data,created,turned,masks,final_deadline)
                        or any(len(composed.data.corners(f))!=4 for f in turned)):
                    raise crossing_refusal(pairs)
                for record,rows in zip(records,composed.created_faces,strict=True):
                    chosen = {i for i,f in enumerate(rows) if f in turned}
                    if chosen:
                        record.layout = rotate_quads(record.layout,chosen)
                        record.relaxed = rotate_quads(record.relaxed,chosen)
                composed,completed_faces,positions,edits,sweep = assemble()
                final_phase = positioned(composed,positions)
                crossed = source_repair.exterior_contacts(final_phase.data,created,final_deadline)
                if pairs := source_repair.worsened_pairs(before,crossed,map_row):
                    raise crossing_refusal(pairs)
                if not source_repair.check_changed_faces(final_phase.data,created,turned,final_deadline):
                    raise geometry.CircleRetry('The replacement intersects after fitting its border.')
        if status.density_factor is not None:
            fine_end = status.measures_fine_end()
            scope = status.inset_reference_scope
            if (scope is not None and scope[0] is data.source and scope[1] == frozenset(replaced)
                    and scope[2] == fine_end and status.inset_reference is not None):
                before = status.inset_reference
            else:
                before = batch_area.density_sizes(data, tuple(replaced), {}, fine_end)
            after = batch_area.density_sizes(composed.data, completed_faces, positions, fine_end)
            status.inset_reference_scope = None
            if (not status.inset_density and status.density_factor>1
                    and density_policy.reversed_spacing(status.density_factor,before,after)):
                raise geometry.CircleRetry(
                    f'This fill would coarsen the surface. Median face area would be '
                    + f'{after[0]/before[0]:.0%} of original and the 95th percentile '
                    + f'{after[1]/before[1]:.0%} (area-weighted).')
            status.density_sizes += ((before,after),)
            made = sum(map(len, composed.created_faces))
            original, offset = status.density_recovery or (len(replaced), 0)
            if made+offset <= 0:
                raise geometry.CircleRetry('This repair would leave no positive face count relative '
                                           + 'to the original selection.')
            status.density_counts = ((original, made+offset),)
        state = (attributes.source if isinstance(attributes, FacePhase) else
                     attributes.state if attributes is not None else captured_source)
        status.triangles = sum(edit.layout.triangle_count for edit in edits)
        if status.density_factor is not None:
            offset = 0 if status.density_recovery is None else status.density_recovery[1]
            status.density_minimum += max(0, offset+sum(len(edit.ring)//2-1 for edit in edits))
        finished = DiskGeometry(bm, selected.data, final_phase, composed.data, tuple(records),
            tuple(selected_images), None if state is None else state.clone(), tangent,evidence=sweep)
        transferred = True
        return finished
    finally:
        if not transferred:
            for record in records:
                record.free()
        if captured_attributes is not None:
            captured_attributes.free()
        if captured_source is not None:
            captured_source.free()


def rotate_quads(layout: Patch | None,rows: set[int]) -> Patch | None:
    """Use the other internal diagonal without changing winding or connectivity."""
    if layout is None:
        return None
    return Patch(layout.boundary,layout.points,tuple(face[1:]+face[:1] if i in rows else face
        for i,face in enumerate(layout.faces)))
