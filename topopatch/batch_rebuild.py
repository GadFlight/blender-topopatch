"""Compose an ordinary disk replacement and its surroundings before native publication."""
from collections import Counter, deque
from collections.abc import Callable, Generator, Iterator
from contextlib import contextmanager, nullcontext
from contextvars import ContextVar
from dataclasses import dataclass, field, replace
from time import monotonic
import numpy as np
import bpy
from math import isfinite, log, sqrt
from mathutils import Vector
from bmesh.types import BMesh
from .geometry_core import remaining_seconds
from .batch_arrays import integer_list
from .batch_data import MeshData, Preparation, CoordinatePlan
from .batch_constraints import Constraints
from .batch_regions import Band, Selection, Region as SourceRegion, edges_close_selection
from .batch_arrays import Integers
from .mesh_utils import RefusedInput
from .attributes import Phase, FacePhase, Donor, donor
from .patch_application import Region
from . import fill_refinement, material_plan
from . import batch_clone as clone
from .batch_region_plan import conform
from .interiors import Replacement
from .publication import Publication
from .patch_result import BasePatch
from .analysis_engine import (NativeRecoveryRecord, NativeRimPhase, NativeRecoverySearch, NativeSolved,
                              current_engine, using_native, failure_details)
from .surface import AUTOMATIC_COARSE_START, GoalShape, ProjectionStatus, SurfaceGuide
from .candidate_symmetry import invariant
from .symmetry import MIRROR_DISTANCE, SourceSymmetryError
from . import symmetry
from . import batch_region_plan as plans
from . import mesh_snapshot as snapshots
from . import recovery_mesh as recovery
from . import batch_splice as splice
from . import batch_border as border
from . import batch_region_input as input_regions
from . import batch_boundary as boundary
from . import geometry, physical_relax, batch_face_checks, batch_surface_rows, developed_layout
from .adaptive_topology import Patch
from .patch_intersections import triangles_clear
from . import batch_band_layout as band_layout, batch_bands
from . import batch_face_steps as face_steps
from . import result_quality as quality
from . import batch_area, density_policy, development, source_repair


type DonorCache = tuple[BMesh,recovery.MeshState | None,dict[tuple[int,...],Donor]]
_trial_donors: ContextVar[DonorCache | None] = ContextVar('density_trial_donors',default=None)


@contextmanager
def density_inputs(bm: BMesh, source: recovery.MeshState | None) -> Generator[None]:
    donors: dict[tuple[int,...],Donor] = {}
    token = _trial_donors.set((bm,source,donors))
    disk_token = plans.trial_disks.set({})
    developed_token = developed_layout.attempt_sources.set({})
    try:
        yield
    finally:
        developed_layout.attempt_sources.reset(developed_token)
        plans.trial_disks.reset(disk_token)
        _trial_donors.reset(token)
        for entry in donors.values():
            entry.free()


def retained_rim(data:MeshData,images:list[input_regions.Image],ring:tuple[int,...],masks:tuple[int,...],
                 constraints:Constraints,deadline:float | None
                 )->tuple[MeshData,Constraints,NativeRimPhase] | None:
    owner=constraints.source_owner()
    if owner is None:
        return None
    engine=current_engine()
    assert engine is not None
    try:
        prepared,rim=owner.conform_images(
            [(image.ring,sorted(image.faces),image.mask) for image in images],ring,masks,
            remaining_seconds(deadline))
    except TimeoutError as error:
        raise geometry.CalculationLimit('placing mirrored rims') from error
    except engine.SolveError as error:
        if failure_details(error).conform_face is not None:
            plans.conform_failure(error,deadline)
        raise boundary.native_refusal(error) from error
    if prepared is None:
        return data,constraints,rim
    phase,prepared_owner=prepared
    data=data.bind_prepared(*phase,engine)
    return data,Constraints.from_owner(data,prepared_owner,deadline),rim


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

    `walk` (a density station and direction) asks for one Denser or Looser step searched
    wholly in the engine, and raises `NotEngineWalk` before any planning when the engine
    cannot own it.
    """
    mode = request.mode
    goal_shape, flat_for_holes, allow_tris = request.goal, request.flat_fallback, request.allow_tris
    surrounding_layers, relax_boundary = request.surrounding_layers, request.relax_boundary
    source_guide = request.guide
    selected = (Selection(MeshData(snapshots.capture_prepared(bm, 0)))
                if selection is None else selection)
    maps = () if constraints is None else constraints.maps
    initial: dict[int, Vector] = {}
    if preparation is not None:
        selected = Selection(preparation.apply(selected.data,
            vertex_mode='VERT' in bm.select_mode, edge_mode='EDGE' in bm.select_mode))
        if preparation.coordinates is not None or preparation.native is None or not using_native():
            initial = preparation.plan().vectors()
    constraints = Constraints(selected.data, maps, deadline)
    bands = input_regions.bands(selected, deadline)
    if mode != 'RELAX' and bands is None and bm.select_mode == {'EDGE'}:
        open_rims = batch_bands.open_rims(selected.data,deadline)
        if open_rims is not None:
            bands = ((open_rims,frozenset[int]()),)
    if (bands is not None and mode != 'RELAX'
            and (goal_shape != 'ORIGINAL' or mode not in ('GRID','ADAPTIVE','CONCENTRIC_GRID'))):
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
            # The engine relaxes the band and its surroundings in one call.
            result,finished = band_layout.relax_band(selected.data,bands,deadline,status,goal_shape,
                constraints,initial,
                (surrounding_layers,relax_boundary) if engine_owns_search(request) else None)
            if finished is not None:
                try:
                    return publish_relaxed(bm,selected,result.faces,result.coordinates,finished,
                                           initial,preparation,status,deadline),1
                finally:
                    result.free()
            completed, _ = complete(bm, selected, result, mode, status, deadline,
                surrounding_layers, relax_boundary, True, [], None, initial,
                preparation, None, constraints=constraints)
            return completed, 1
        if mode not in ('GRID','ADAPTIVE','CONCENTRIC_GRID'):
            raise geometry.CircleRetry('A band with two borders needs a strip layout. Choose Adaptive Fill.')
        if goal_shape!='ORIGINAL' or request.guide is not None:
            raise geometry.CircleRetry('Use Original Surface for a band with two borders.')
        if mode=='CONCENTRIC_GRID' and status.loops>=0:
            raise geometry.CircleRetry('Explicit inset Loops are unavailable on a two-rim strip. '
                                       + 'Choose Adaptive Fill to adjust Coarseness.')
        if relax_boundary:
            raise geometry.CircleRetry('A two-rim fill keeps both rims fixed. Disable Relax Boundary.')
        bands,reflected,explicitly_selected = resolve_reflected_bands(selected.data,bands,constraints,deadline)
        slots = request.material_slots
        if slots is not None:
            for _,faces in bands:
                counts = Counter(slots.item(f) for f in faces)
                if len(counts)<2:
                    continue
                ordered = counts.most_common()
                report = ', '.join(f'slot {slot+1} ({count} {"face" if count==1 else "faces"})'
                                   for slot,count in ordered[:4])
                if len(ordered)>4:
                    report += f', plus {len(ordered)-4} more slots'
                reason = ('This two-border band uses '+report+'. Topopatch cannot rebuild it '
                    + 'while preserving internal material boundaries. Allow Material Boundary '
                    + 'Changes permits trying a fill across those boundaries.')
                preferred,count = ordered[0]
                if count>ordered[1][1]:
                    raise geometry.PatchProblem.from_indices(
                        reason+' Show Problem Vertices marks vertices on faces using other slots.',
                        {v for f in faces if slots.item(f)!=preferred
                         for v in integer_list(selected.data.corners(f))})
                raise geometry.CircleRetry(reason)
        rings, _ = bands[0]
        if not bands[0][1] and status.density_factor is not None:
            raise geometry.CircleRetry('An empty bridge has no original face count for Density. '
                                       + 'Choose Adaptive Fill and adjust Coarseness.')
        rim = tuple(v for r in rings for v in r)
        siblings = {frozenset(v for r in pair for v in r): region for pair,region in bands}
        band_masks = tuple(mask for mask,m in reflected.items() if set(m.values())==set(rim))
        if len(band_masks)>1:
            raise geometry.CircleRetry('This band needs a layout preserving multiple mirror planes.')
        attributes = None if donor_source is None else Phase.bind(bm, donor_source)
        def capture(faces: tuple[int, ...]) -> Donor:
            return donor(bm, set(faces), attributes)
        if status.density_factor is not None:
            status.set_density_images(len(bands[0][1]),[len(region) for _,region in bands])
        if using_native() and engine_owns_search(request):
            return engine_band(bm,selected,bands,reflected,band_masks,constraints,deadline,status,
                               capture_base,request,donor_source,walk,initial)
        if walk is not None:
            raise NotEngineWalk
        result = band_layout.replacement(selected.data, *bands[0], capture, deadline,
            status, goal_shape, initial, band_masks,allow_tris)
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
                result.relaxed = physical_relax.relax(result.layout,band_masks,deadline,source_surface=guide)
            layout = result.relaxed or result.layout
            assert layout is not None
            band_layout.validate_surface(layout,deadline)
            if status.density_factor is None and mode=='ADAPTIVE':
                status.coarse_used.append(used_coarseness(status))
            for mask,mapping,target in mirrored_bands(rim,reflected):
                pair = tuple(tuple(mapping[v] for v in ring) for ring in rings)
                copy = band_layout.replacement(selected.data,pair,siblings[target],capture,
                    deadline,status,goal_shape,initial,(),allow_tris,(mask,layout))
                copies.append((copy,target in explicitly_selected))
        except BaseException:
            for copy,_ in copies:
                copy.free()
            result.free()
            raise
        if status.density_factor is not None:
            # Annular Euler characteristic is zero. The disk bound in finish_geometry
            # needs one more face per annulus, plus one for odd total rim parity.
            status.density_minimum += (1+len(rim)%2)*(1+len(copies))
        return complete(bm, selected, result, mode, status, deadline, surrounding_layers, False, request.tangent(),
                        [], attributes, initial, preparation, capture_base,
                        additional=tuple(copies),constraints=constraints)
    try:
        resolved = input_regions.regions(selected, deadline, allow_holes=True)
    except geometry.CircleRetry:
        if walk is not None:
            raise NotEngineWalk from None
        if (preparation is not None or bm.select_mode != {'VERT'}
                or np.any(selected.data.source.flags['.select_poly'])
                or edges_close_selection(selected.data)):
            raise
        routed = face_steps.plan(selected.data,deadline,maps=constraints.maps,constraints=constraints)
        resolved = routed.regions
        if mode == 'RELAX':
            tangent = request.tangent()
            if using_native() and engine_owns_search(request):
                completed = engine_relax(bm,Selection(routed.data),
                    [(ring,set(faces)) for ring,faces in routed.regions],{},constraints,deadline,status,
                    goal_shape,None,surrounding_layers,relax_boundary,tangent,None,routed=True)
            else:
                result = plans.relax_routed(routed,
                                                      deadline, status, goal_shape, constraints)
                completed, _ = complete(bm, Selection(routed.data), result, mode, status, deadline,
                    surrounding_layers, relax_boundary, tangent, [], None, {}, None, None,
                    constraints=constraints)
            assert completed.coordinates is not None
            coordinates = {row: Vector(point) for row, point in zip(
                integer_list(completed.coordinates.indices),
                completed.coordinates.positions.tolist(), strict=True)}
            border.validate_coordinates(selected.data, coordinates, deadline)
            return completed, len(routed.regions)
    if mode == 'RELAX':
        count = 1
        if len(resolved) > 1:
            images = input_regions.images(selected.data, resolved, maps, deadline, constraints=constraints)
            count = len({frozenset(image.ring) for image in images})
        goal_shape = plans.resolve_goal(selected.data,
            [(ring, set(faces)) for ring, faces in resolved], mode, goal_shape,
            flat_for_holes, deadline, status)
        tangent = replace(request, goal=goal_shape).tangent()
        if using_native() and engine_owns_search(request):
            return engine_relax(bm,selected,[(ring,set(faces)) for ring,faces in resolved],initial,
                                constraints,deadline,status,goal_shape,source_guide,surrounding_layers,
                                relax_boundary,tangent,preparation),count
        result = plans.relax_regions(selected.data,
            [(ring, set(faces)) for ring, faces in resolved], initial,
            constraints, deadline, status, goal_shape, source_guide)
        completed, _ = complete(bm, selected, result, mode, status, deadline, surrounding_layers,
            relax_boundary, tangent, [], None, initial, preparation, None,
            constraints=constraints)
        return completed, count
    images = input_regions.images(selected.data, resolved, maps, deadline, constraints=constraints, replacement=True)
    others = mirrored_primaries(selected.data,images) if walk is None else []
    if not others:
        return fill_disk(bm,selected,images,resolved,maps,request,deadline,status,capture_base,
                         donor_source,preparation,constraints,initial,walk)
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
                return fill_disk(bm,selected,images,resolved,maps,request,deadline,status,
                                 capture_base,donor_source,preparation,constraints,initial,walk)
            except geometry.CircleRetry as error:
                refused,failed = error,status.snapshot()
                continue
        swapped = ((image.ring,image.faces),)+tuple(
            r for r in resolved if frozenset(r[0])!=frozenset(image.ring))
        try:
            return fill_disk(bm,selected,input_regions.images(selected.data,swapped,maps,
                deadline,constraints=constraints,replacement=True),swapped,maps,request,
                deadline,status,capture_base,donor_source,preparation,constraints,initial,walk)
        except (geometry.CircleRetry,geometry.CalculationLimit):
            continue
    assert refused is not None
    status.restore(failed)
    raise refused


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
              resolved: tuple[SourceRegion,...], maps: tuple[tuple[int,Integers],...],
              request: plans.Request, deadline: float | None, status: ProjectionStatus,
              capture_base: Callable[[BasePatch],None] | None,
              donor_source: recovery.MeshState | None, preparation: Preparation | None,
              constraints: Constraints, initial: dict[int,Vector],
              walk: tuple[float,int] | None) -> tuple[Replacement,int]:
    """Fill a disk planned from `images[0]`, through the engine or the Python planner."""
    mode, goal_shape, flat_for_holes = request.mode, request.goal, request.flat_fallback
    region = images[0].faces
    mixed_materials = any(request.mixed(image.faces) for image in images)
    if mixed_materials and goal_shape=='ORIGINAL' and flat_for_holes and plans.resolve_goal(
            selected.data,[(images[0].ring,set(region))],mode,goal_shape,flat_for_holes,deadline,
            status.snapshot())!='ORIGINAL':
        # A patch that falls back to Flat has no surface to carry its material curves, so
        # it is filled as one domain; the new faces take their slots from the donors.
        request = replace(request,material_slots=None)
        mixed_materials = False
    def ordinary(stop: float | None,save: Callable[[BasePatch],None] | None) -> tuple[Replacement,int]:
        return ordinary_disk(bm,selected,images,maps,stop,status,save,replace(request,cleanse_border=False),donor_source,
                             preparation,constraints,initial,mixed_materials)
    changes = (request.cleanse_border and region and not mixed_materials and preparation is None
               and (status.density_factor is None or status.inset_density))
    if using_native() and engine_owns_search(request):
        if mixed_materials and initial:
            raise geometry.CircleRetry('This material-preserving fill needs an unmoved '
                                       + 'Original Surface rim.')
        if not region:
            # An opening has no surface of its own: settle its goal before the search.
            if status.density_factor is not None:
                raise geometry.CircleRetry('This density mode needs source faces in a disk patch without '
                                           + 'holes.')
            request = replace(request,goal=plans.resolve_goal(selected.data,[(images[0].ring,set())],
                mode,goal_shape,flat_for_holes,deadline,status))
        # The engine plans every region face as selected, so record which were not.
        absorbed = absorbed_faces(selected,images)
        selected = whole_regions(selected,images)
        if absorbed is not None:
            status.included_faces,status.repair_faces = absorbed
        if walk is None:
            return engine_fill(bm,selected,resolved,images,maps,deadline,status,capture_base,request,
                               donor_source,bool(changes),preparation is not None)
        return engine_browse(bm,selected,resolved,images,maps,deadline,status,capture_base,request,
                             donor_source,bool(changes),walk,preparation is not None)
    if walk is not None:
        raise NotEngineWalk
    if changes:
        return competing_borders(bm,selected,resolved,images,constraints,request,status,deadline,
                                 donor_source,capture_base,ordinary)
    return ordinary(deadline,capture_base)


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
        raise geometry.CircleRetry('Select one patch at a time. Additional selected bands must match under mesh symmetry.')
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


def check_direction(status: ProjectionStatus, factor: float) -> None:
    """Refuse a Denser or Looser step whose fitted count moved the other way."""
    if status.inset_density and status.density_scan and (station := status.fitted_density()):
        if density_policy.distance(station,factor,status.density_scan) is None:
            raise geometry.CircleRetry('The finished inset did not change density in the requested direction.')


def used_coarseness(status: ProjectionStatus) -> int:
    """The level an Adaptive band reports: automatic bands plan at full resolution."""
    return 1 if status.coarse_auto else max(1,status.coarse_spacing)


def engine_band(bm: BMesh, selected: Selection, bands: tuple[Band,...],
                reflected: dict[int,dict[int,int]], masks: tuple[int,...], constraints: Constraints,
                deadline: float | None, status: ProjectionStatus,
                capture_base: Callable[[BasePatch],None] | None, request: plans.Request,
                donor_source: recovery.MeshState | None,
                walk: tuple[float,int] | None = None,
                initial: dict[int,Vector] | None = None) -> tuple[Replacement,int]:
    """Fill a two-rim strip and its mirrored copies through one engine call.

    The engine plans the strip, smooths it for Relax Interior, refuses one that crosses
    itself, reflects it onto the mirrored bands and relaxes the surroundings. With `walk`
    (a density station and direction) it also walks the density intervals and returns the
    fill of the stop it settles on. initial holds rim positions prepared as explicit
    coordinates; the fill is planned from them and its attribute donors follow them.
    """
    placed = [(v,(p.x,p.y,p.z)) for v,p in (initial or {}).items()]
    engine = current_engine()
    assert engine is not None
    rings,faces = bands[0]
    rim = tuple(v for ring in rings for v in ring)
    if len(rim)%2 and not request.allow_tris:
        raise geometry.CircleRetry('The protected band has one odd-count border and one '
            + 'even-count border. An all-quad fill cannot keep both borders unchanged. '
            + 'Enable Tris to bridge these rims with one triangle.')
    siblings = {frozenset(v for ring in pair for v in ring): region for pair,region in bands}
    copies = [(mask,[[mapping[v] for v in ring] for ring in rings],sorted(siblings[target]))
              for mask,mapping,target in mirrored_bands(rim,reflected)]
    band = [list(ring) for ring in rings],sorted(faces)
    context = selected.data.native_regions(deadline)
    assert context is not None
    visible = status
    if walk is None:
        factor = status.density_factor
        density = (status.density_search_target(factor) if factor is not None else
                   1. if status.coarse_auto else 1./max(1,status.coarse_spacing))
        with geometry.native_call('filling the band', refusal=boundary.native_refusal):
            composition,moved,rows,sizes,limited = context.fill_band(band,
                copies,placed,list(masks),density,request.allow_tris,status.inset_density,status.density_scan,
                request.finish_relax,request.surrounding_layers,request.tangent(),constraints.native_maps(),
                None if factor is None else (status.measures_fine_end(),factor),remaining_seconds(deadline))
    else:
        browser = density_policy.native_browser(engine)
        # The quad bound holds only while every trial keeps both rims as selected.
        with geometry.native_call('browsing fitted densities', refusal=boundary.native_refusal):
            chosen,bounded,tried,refusals,limited,minimum,expired = context.browse_band(browser,band,copies,
                placed,list(masks),request.allow_tris,request.finish_relax,request.surrounding_layers,
                request.tangent(),constraints.native_maps(),(*walk,density_policy.known_station.get()),
                (request.fixed_border(),status.density_floor),status.density_image_counts,
                remaining_seconds(deadline))
        if bounded:
            raise density_policy.ReachedKnownStation
        if chosen is None:
            raise NoStop(tried,refusals,limited,minimum,expired)
        factor,(composition,moved,rows,sizes,chosen_limited) = chosen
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
    phase = splice.bind_native(selected.data,composition,engine)
    final = replace(phase,data=phase.data.updated(dict(moved))) if moved else phase
    records = engine_records(rows)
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
            check_direction(status,factor)
            # Annular Euler characteristic is zero: one more face per annulus than the disk
            # bound, plus one for odd total rim parity.
            status.density_minimum += (sum(len(record.ring)//2-1 for record in records)
                                       + (1+len(rim)%2)*len(records))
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
                 status: ProjectionStatus, goal: GoalShape, guide: SurfaceGuide | None,
                 layers: int, relax_boundary: bool, tangent: bool,
                 preparation: Preparation | None, *, routed: bool = False) -> Replacement:
    """Relax regions inside their fixed rims and then their surroundings, in one engine call.

    The interior's refusal is raised by the call. A refusal of the surroundings comes back
    beside the result, so each stage keeps its own report.
    """
    native = selected.data.native_regions(deadline)
    assert native is not None
    try:
        completed,moved,failure,refusal = native.relax_complete(regions,
            [(v,(p.x,p.y,p.z)) for v,p in initial.items()],constraints.native_maps(),
            goal,None if guide is None else guide.native,layers,relax_boundary,tangent,
            remaining_seconds(deadline),routed)
    except TimeoutError as error:
        raise geometry.CalculationLimit('relaxing the face-stepped patches' if routed else
                                        'relaxing the patch regions') from error
    except ValueError as error:
        if failure_details(error).reasons & geometry.Reason.RELAX_INTERSECTION.value:
            for _,members in regions:
                source_repair.report_crossings(selected.data,members,'Relax Patch could not untangle the surface.',deadline)
        plans.relaxation_failure(error,constraints,status,deadline,len(regions))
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
        with geometry.native_call('relaxing the surroundings', refusal=boundary.native_refusal,
                                  reflection=lambda error: symmetry.SymmetryError(str(error))):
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
    coordinates = (preparation.plan().vectors() if preparation is not None
                   and preparation.native is not None and using_native() else {})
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
    ring,region=images[0].ring,images[0].faces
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
                            if not finished_quality(relaxed).improves(finished_quality(raw)):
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
    if (mode=='ADAPTIVE' and goal_shape=='ORIGINAL'
            and compares_in_engine(request,status,maps)
            and not (source_guide or preparation or mixed_materials)
            and region):
        footprints = {image.faces for image in images}
        members = frozenset(f for footprint in footprints for f in footprint)
        if not all(selected.data.source.flags['.select_poly'].item(f) for f in region) or not (
                eligible_source(selected.data,ring,members,deadline,selected=not maps)
                and (not maps or mirrored_source(selected.data,members,maps,status.seam_axes,deadline))):
            return generate(deadline,capture_base)
        trials: list[SourceTrial]=[]
        def rim_trial(spacing: int, *, developed: bool=False) -> SourceTrial:
            def fit(stop: float | None, save: Callable[[BasePatch],None] | None) -> tuple[Replacement,int]:
                return build_disk(bm,selected,request,images,stop,status,donor_source,preparation,
                    constraints,initial,fit_connectivity=True,template_spacing=spacing,developed=developed).publish(status,save)
            return fit
        def surface_trial(stop: float | None, save: Callable[[BasePatch],None] | None) -> tuple[Replacement,int]:
            return build_disk(bm,selected,request,images,stop,status,donor_source,preparation,
                              constraints,initial).publish(status,save)
        def planned_trial(stop: float | None, save: Callable[[BasePatch],None] | None) -> tuple[Replacement,int]:
            candidate=build_disk(bm,selected,request,images,stop,status,donor_source,preparation,
                                 constraints,initial,planned=True)
            try:
                check_planned_coverage(candidate,region,stop)
            except BaseException:
                candidate.free()
                raise
            return candidate.publish(status,save)
        single_sheet=batch_surface_rows.single_sheet(selected.data,ring,region,deadline)
        if not single_sheet:
            trials.append(surface_trial)
        if status.density_factor is not None:
            trials.append(planned_trial)
        levels=(4,8,-1,1,2)
        for level in levels:
            if single_sheet:
                trials.append(rim_trial(level))
            trials.append(rim_trial(level,developed=True))
        if single_sheet:
            trials.append(surface_trial)
        baseline=None
        source_status=status.snapshot()
        if request.finish_relax or surrounding_layers or relax_boundary:
            try:
                chosen_images: dict[frozenset[int],tuple[int,...]] = {}
                for image in images:
                    _=chosen_images.setdefault(image.faces,image.ring)
                source_regions = [(r,set(f)) for f,r in chosen_images.items()]
                source_region=(plans.relax_regions(selected.data,source_regions,initial,constraints,
                    deadline,source_status,goal_shape,None) if request.finish_relax else
                    Region(tuple(v for r in chosen_images.values() for v in r),
                           tuple(sorted(members)),(),(),(),{}))
                baseline,_=complete(bm,selected,source_region,'RELAX',source_status,deadline,surrounding_layers,
                    relax_boundary,request.tangent(),[],None,initial,None,None,constraints=constraints)
                if maps:
                    assert baseline.coordinates is not None
                    proposed=selected.data.updated({v:(p.x,p.y,p.z)
                        for v,p in baseline.coordinates.vectors().items()})
                    if not mirrored_source(proposed,members,maps,status.seam_axes,deadline):
                        raise geometry.CircleRetry('The relaxed source does not keep the enabled symmetry.')
            except (geometry.CircleRetry,geometry.CalculationLimit):
                if baseline is not None:
                    baseline.free()
                    baseline=None
                source_status=status.snapshot()
                source_status.relaxation_fraction=0.
        return compare_source(bm,selected.data,region,trials,deadline,status,capture_base,generate,
                              baseline,source_status,footprints)
    return generate(deadline,capture_base)


def finished_quality(result: Replacement) -> quality.ResultQuality:
    publication = result.publication
    assert publication is not None
    data = publication.phase.data
    faces = tuple(f for rows in publication.phase.created_faces for f in rows)
    return quality.measure_plan(data,data.source.positions,faces)


def eligible_source(data: MeshData, ring: tuple[int,...], faces: frozenset[int],
                    deadline: float | None, *, selected: bool = True) -> bool:
    native=data.native_regions(deadline)
    chosen=sorted(faces)
    if native is not None and selected:
        with geometry.native_call('checking original quad topology',retry=True):
            return native.eligible_source_quads(chosen,remaining_seconds(deadline))
    if selected and not all(data.source.flags['.select_poly'].item(f) for f in chosen):
        return False
    polygons=[integer_list(data.corners(f)) for f in chosen]
    if any(len(face)!=4 for face in polygons):
        return False
    rows=list(dict.fromkeys([*ring,*(v for face in polygons for v in face)]))
    data.index()
    if any(data.hidden_geometry.item(v) for v in rows):
        return False
    corners=[v for face in polygons for v in face]
    if batch_face_checks.failures(data.source.positions[corners],np.arange(0,len(corners)+1,4,dtype=np.int32),deadline):
        return False
    indices={v:i for i,v in enumerate(rows)}
    layout=Patch(len(ring),tuple((p.x,p.y,p.z) for v in rows for p in [data.point(v)]),
                 tuple(tuple(indices[v] for v in face) for face in polygons))
    return triangles_clear(layout,deadline)


def mirrored_source(data: MeshData, faces: frozenset[int], maps: tuple[tuple[int,Integers],...],
                    axes: tuple[int,...], deadline: float | None) -> bool:
    def cycle(rows: tuple[int,...]) -> tuple[int,...]:
        i = rows.index(min(rows))
        return rows[i:]+rows[:i]
    cycles = {cycle(tuple(integer_list(data.corners(f)))) for f in faces}
    limit = MIRROR_DISTANCE
    for vertices in cycles:
        geometry.check_deadline(deadline,'checking whether the original follows symmetry')
        if any(min(data.source.positions.item(v,axis) for v in vertices) < -limit
               and max(data.source.positions.item(v,axis) for v in vertices) > limit for axis in axes):
            return False
        for axis,mapping in maps:
            other = tuple(mapping.item(v) for v in reversed(vertices))
            if min(other)<0 or cycle(other) not in cycles or any(
                    (symmetry.reflected(data.point(a),1<<axis)-data.point(b)).length_squared > limit*limit
                    for a,b in zip(reversed(vertices),other,strict=True)):
                return False
    return True


type SourceTrial = Callable[[float | None,Callable[[BasePatch],None] | None],tuple[Replacement,int]]


def geometry_key(data: MeshData, rows: set[int]) -> frozenset[tuple[tuple[float,float,float],...]]:
    def face_key(row: int) -> tuple[tuple[float,float,float],...]:
        points=tuple((p.x,p.y,p.z) for v in integer_list(data.corners(row)) for p in [data.point(v)])
        i=points.index(min(points))
        return points[i:]+points[:i]
    return frozenset(face_key(f) for f in rows)


def compare_source(bm: BMesh,data: MeshData,region: frozenset[int],trials: list[SourceTrial],
                   deadline: float | None,status: ProjectionStatus,
                   capture_base: Callable[[BasePatch],None] | None, ordinary: SourceTrial,
                   baseline: Replacement | None=None,source_status: ProjectionStatus | None=None,
                   footprints: set[frozenset[int]] | None=None) -> tuple[Replacement,int]:
    if baseline is not None:
        assert baseline.coordinates is not None
        data=data.updated({v:(p[0],p[1],p[2]) for v,p in zip(integer_list(baseline.coordinates.indices),
                          baseline.coordinates.positions.tolist(),strict=True)})
    domain = footprints or {region}
    common = {f for patch_faces in domain for f in input_regions.boundary_variants(data,patch_faces,deadline)[0]}
    common.update(f for patch_faces in domain for f in patch_faces)
    best_quality=quality.measure_plan(data,data.source.positions,tuple(sorted(common)))
    if not isfinite(best_quality.rank()[0]):
        if baseline is not None:
            baseline.free()
        return ordinary(deadline,capture_base)
    original=geometry_key(data,common)
    seen={original}
    reproduced=False
    saved=status.snapshot()
    best_status=source_status or saved
    best: Replacement | None=None
    best_base: BasePatch | None=None
    limited=False
    last_reason=''
    last_kinds=geometry.NO_REASON
    stop=deadline
    count=1
    try:
        with fill_refinement.scope(False):
            for generate in trials:
                now=monotonic()
                if stop is not None and now>=stop:
                    limited=True
                    break
                bases: list[BasePatch]=[]
                candidate: Replacement | None=None
                status.restore(saved)
                try:
                    candidate,number=generate(stop,bases.append if capture_base is not None else None)
                    assert candidate.publication is not None
                    limited |= status.search_limited
                    if status.density_factor is not None and any(a!=b for a,b in status.density_counts):
                        continue
                    phase=candidate.publication.phase
                    scored={phase.face_rows.item(f) for f in common if phase.face_rows.item(f)>=0}
                    scored.update(f for rows in phase.created_faces for f in rows)
                    key=geometry_key(phase.data,scored)
                    if key in seen:
                        reproduced |= key==original
                        continue
                    measured=quality.measure_plan(phase.data,phase.data.source.positions,tuple(sorted(scored)))
                    if not isfinite(measured.rank()[0]):
                        continue
                    seen.add(key)
                    if measured.improves(best_quality):
                        if best is None:
                            end=monotonic()+fill_refinement.window_seconds(measured.worst_cell)
                            stop=end if deadline is None else min(deadline,end)
                        best_quality,best_status,count=measured,status.snapshot(),number
                        if best is not None:
                            best.free()
                        best,candidate=candidate,None
                        if best_base is not None:
                            best_base.free()
                        best_base=bases.pop() if bases else None
                except geometry.CalculationLimit as error:
                    limited=True
                    last_reason,last_kinds=str(error),geometry.NO_REASON
                except geometry.CircleRetry as error:
                    if isinstance(error,geometry.PatchProblem):
                        raise
                    last_reason,last_kinds=str(error),error.reasons
                finally:
                    if candidate is not None:
                        candidate.free()
                    for base in bases:
                        base.free()
        status.restore(best_status)
        status.source_comparisons=len(seen)-1
        status.search_limited=limited
        if best is not None:
            if capture_base is not None and best_base is not None:
                capture_base(best_base)
                best_base=None
            result,best=best,None
            return result,count
        if not status.source_comparisons and not reproduced and status.density_factor!=1.:
            message='Original mesh unchanged. No distinct replacement passed the checks for comparison.'
            if limited:
                message+=' Search was time-limited.'
            raise geometry.CircleRetry(' '.join((message,last_reason)).strip(),reasons=last_kinds)
        status.source_retained=True
        if status.density_factor is not None:
            original,_=status.density_recovery or (sum(map(len,domain)),0)
            status.density_counts=((original,original),)
        retained,baseline=baseline,None
        return (retained if retained is not None else
                Replacement.coordinate_plan(bm,{},faces=tuple(sorted(region)))),1
    finally:
        if best is not None:
            best.free()
        if best_base is not None:
            best_base.free()
        if baseline is not None:
            baseline.free()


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
    if layers==0 and not move_boundary and not refresh_interior:
        return Replacement.topology_plan(None,publication.clone()),base.count
    if constraints is not None and (smoothed_on is None or smoothed_on is constraints.data):
        phase = publication.phase
        current = phase.data.native_regions(deadline)
        if current is not None:
            source = constraints.data.native_regions(deadline)
            assert source is not None
            def refusal(error: ValueError) -> Exception:
                projection = failure_details(error).projection_failure
                if projection is not None:
                    code,rows,distance = projection
                    return symmetry.projection_error(code,set(rows),distance)
                return boundary.native_refusal(error)
            with geometry.native_call('relaxing the retained fill',refusal=refusal,
                                      reflection=lambda error: symmetry.SymmetryError(str(error))):
                finished = current.refinish_fill(source,layers,move_boundary,constraints.native_maps(),
                    base.tangent_surroundings,original_surface,refresh_interior,smoothed_on is not None,
                    remaining_seconds(deadline))
            if finished is not None:
                moved,refreshed = finished
                prepared = phase.data.updated(dict(moved))
                if refreshed is not None:
                    record, = publication.records
                    layout = record.relaxed or record.layout
                    assert layout is not None
                    retain_relaxed_interior(base,publication,
                        Patch(layout.boundary,tuple(refreshed),layout.faces))
                    assert base.publication is not None
                    publication = base.publication
                return Replacement.topology_plan(None,
                    publication.positioned(prepared.source.positions,data=prepared)),base.count
    if refresh_interior:
        assert smoothed_on is not None
        relax_base_interior(base,smoothed_on,deadline)
        assert base.publication is not None
        publication = base.publication
    phase = publication.phase
    data = phase.data
    maps = () if constraints is None else constraints.maps
    original = None
    positions = None
    if original_surface and move_boundary and base.tangent_surroundings and constraints is not None:
        source = constraints.data
        original = source,phase.originals
        positions = border.completed(data,source,
            tuple(v for record in publication.records for v in record.ring),
            {f for record in publication.records for f in record.faces},base.faces,
            layers,move_boundary,constraints.native_maps(),True,True,deadline,original_surface=True)
    if positions is None:
        scope = border.capture(data,base.faces,layers,move_boundary,deadline,
            tuple(axis for axis,_ in maps),border.Correspondence(maps,phase.originals,
                None if constraints is None else constraints.source_owner()) if maps else None)
        positions = scope.plan(deadline,base.tangent_surroundings,original=original)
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
                    prepared=proposed
            except (geometry.CircleRetry,geometry.CalculationLimit):
                pass  # The interior smoothed against the captured rim remains valid.
    if (positions or refresh_interior) and constraints is not None:
        after = source_repair.exterior_contacts(prepared,set(base.faces),deadline)
        if after:
            replaced = {f for record in publication.records for f in record.faces}
            before = source_repair.exterior_contacts(constraints.data,replaced,deadline)
            if source_repair.worsened(before,after,phase.face_rows.item):
                raise geometry.CircleRetry('The retained fill would worsen a crossing with an unselected face.')
    publication = publication.positioned(prepared.source.positions,data=prepared)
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
            row_error=geometry.CircleRetry('This density mode needs an even boundary. '
                                           +'Use Adaptive Fill for odd boundaries.')
        met.append(row_error)
    elif (mode in ('ADAPTIVE','GRID') and request.goal=='ORIGINAL'
            and region
            and not (mixed_materials or request.guide)
            and all(selected.data.source.flags['.select_poly'].item(f) for f in region)):
        saved=status.snapshot()
        single=batch_surface_rows.single_sheet(selected.data,ring,region,deadline)
        prefer_rows=status.density_factor is not None or not single or mode=='ADAPTIVE' and not status.coarse_auto and status.coarse_spacing>1
        # Keep the previously preferred fit in contention while trying Flat connectivity
        # on the physical surface, including when the rim projection overlaps itself.
        methods=['rows','plane'] if prefer_rows and single else ['plane'] if single else ['rows']
        methods.append('developed')
        if (status.inset_density and status.density_unit_area is not None
                and status.density_factor is not None
                and status.density_search_target(status.density_factor)>=1.5
                and all(len(selected.data.corners(f))==4 for f in region)):
            methods.append('face_insets')
        methods.append('planned')
        best: DiskGeometry | None=None
        best_quality: quality.ResultQuality | None=None
        best_status: ProjectionStatus=saved
        best_rank: tuple[bool,float,float,bool]=(True,float('inf'),float('inf'),True)
        has_progress=False
        def progresses(state: ProjectionStatus) -> bool:
            factor=state.density_factor
            if factor is None or factor==1.:
                return True
            original=sum(a for a,_ in state.density_counts)
            made=sum(b for _,b in state.density_counts)
            target=factor*original
            return abs(made-target)<abs(original-target)
        row_count: int | None=None
        common = (comparison_range(selected.data,images,deadline)
                  if comparison_scope is None else comparison_scope)
        stop=deadline
        untried=len(methods)
        pending=deque((method,False) for method in methods)
        try:
            while pending:
                method,retry=pending.popleft()
                if not retry:
                    untried-=1
                if method in ('face_insets','planned') and has_progress:
                    continue
                if retry and has_progress:
                    best_status.search_limited=True
                    continue
                now=monotonic()
                capped=not retry and not has_progress and stop is not None
                attempt=now+max(0.,stop-now)/(untried+2) if capped and stop is not None else stop
                status.restore(saved)
                candidate=None
                try:
                    if method=='planned':
                        with fill_refinement.fresh_scope():
                            candidate=build_disk(bm,selected,request,images,attempt,status,
                                donor_source,preparation,constraints,initial,planned=True)
                        if status.density_factor is not None:
                            check_planned_coverage(candidate,region,attempt)
                    else:
                        trial_request = (replace(request,source_refinement=method)
                            if method=='face_insets' else request)
                        candidate=build_disk(bm,selected,trial_request,images,attempt,status,donor_source,
                            preparation,constraints,initial,fit_connectivity=method in ('plane','developed'),
                            developed=method=='developed')
                    error=0.
                    physical_loss=0.
                    reversed_spacing=False
                    uneven_spacing=False
                    factor=status.density_factor
                    if factor is not None:
                        source_count = sum(a for a,_ in status.density_counts)
                        made_count = sum(b for _,b in status.density_counts)
                        target = factor*source_count
                        error = abs(made_count-target)
                        if status.inset_density:
                            if (status.density_unit_area is not None and factor > 0. and source_count
                                    and (not status.density_scan or factor>=1.5 or made_count>=1.5*source_count)):
                                created = {f for rows in candidate.phase.created_faces for f in rows}
                                match = density_policy.physical_fit(candidate.phase.data,created,
                                                                    status.density_unit_area/factor,stop)
                                if density_policy.concentrated_refinement(
                                        match,status.density_counts,status.density_sizes):
                                    raise geometry.CircleRetry(density_policy.CONCENTRATED_REFINEMENT)
                                uneven_spacing = factor>=1.5 and match is not None and match[1]>2.
                                if factor!=1. and not status.density_scan and match is not None:
                                    physical_loss=log(match[1])+abs(log(made_count/target))
                            if status.density_sizes:
                                reversed_spacing=density_policy.reversed_spacing(
                                    factor,*status.density_sizes[-1])
                    count=sum(map(len,candidate.phase.created_faces))
                    if method=='rows' and status.density_factor is None and not status.coarse_auto and status.coarse_spacing>1:
                        row_count=count
                    if row_count is not None:
                        error=abs(count-row_count)
                    rank=uneven_spacing,physical_loss,error,reversed_spacing
                    measured,better=score_recovery(candidate.phase,common,best_quality)
                    if best is None or rank<best_rank or rank==best_rank and better:
                        if best is not None:
                            best.free()
                        best,candidate=candidate,None
                        best_quality=measured
                        best_status=status.snapshot()
                        best_rank=rank
                        has_progress=not uneven_spacing and progresses(status)
                        if has_progress:
                            until=monotonic()+fill_refinement.window_seconds(measured.worst_cell)
                            stop=until if stop is None else min(stop,until)
                except geometry.CalculationLimit:
                    if capped and stop is not None and monotonic()<stop:
                        pending.append((method,True))
                        continue
                    if best is None:
                        raise
                    best_status.search_limited=True
                    break
                except geometry.CircleRetry as error:
                    met.append(error)
                    if method=='rows':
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
        if geometry.Reason.SURFACE_MISS in kinds:
            source_repair.report_crossings(selected.data,region,'Topopatch could not fit the requested surface.',deadline)
        distinct=list(dict.fromkeys(map(str,met)))
        if len(distinct)==1:
            row_error.reasons |= kinds
            return row_error
        return geometry.CircleRetry(NO_LAYOUT+' '.join(distinct),reasons=kinds|geometry.Reason.LISTS_LAYOUTS)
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
            # Flat connectivity fitted to the surface can still place the triangle where
            # the layouts were not compared above. An empty hole has no faces to fit onto.
            if (region and request.goal=='ORIGINAL' and not (maps or preparation or request.guide)
                    and mode in ('ADAPTIVE','GRID')
                    and batch_surface_rows.single_sheet(selected.data,ring,region,deadline)):
                return build_disk(bm,selected,request,images,deadline,status,donor_source,preparation,
                    constraints,initial,fit_connectivity=True).publish(status,capture_base)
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
                       slots: Integers, constraints: Constraints, deadline: float | None
                       ) -> tuple[list[tuple[list[int],int]],list[tuple[int,...]]]:
    """Check each region face's slot against its reflected face in `image`.

    Returns the reflected triangles and quads that have no whole image face, with the
    vertices to show for each; the caller checks that surface in their slot covers them.
    """
    unmapped = 'Input is not symmetric: a material face has no mirror vertex correspondence.'
    no_face = 'Input is not symmetric: the reflected vertices do not form a matching source face.'
    def differing(own: int,other: int) -> str:
        return f'Input is not symmetric: matching source faces use material slots {own} and {other}.'
    context = data.native_regions(deadline) if using_native() else None
    if context is not None:
        with geometry.native_call('matching mirrored materials'):
            kind,shown,own,other,uncovered,groups = context.material_mirror(
                sorted(region),sorted(image.faces),slots,constraints.native_maps(),image.mask,
                remaining_seconds(deadline))
        if kind:
            raise SourceSymmetryError((unmapped,no_face,differing(own,other))[kind-1],tuple(shown))
        return uncovered,[tuple(group) for group in groups]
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
                             constraints: Constraints, deadline: float | None) -> bool:
    """Whether reflected images carry several materials, refusing one that cannot match.

    Uniform regions use their own donors. A region with an interface needs a
    matching source surface in each reflected face's material slot.
    """
    if len(images)<2 or slots is None or not any(
            len({slots.item(f) for f in image.faces})>1 for image in images):
        return False
    region = images[0].faces
    for image in images[1:]:
        missing,diagnostics = mirrored_materials(data,region,image,slots,constraints,deadline)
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
               constraints: Constraints, initial: dict[int, Vector], *, fit_connectivity: bool = False,
               template_spacing: int | None = None, developed: bool=False,
               planned: bool=False) -> 'DiskGeometry':
    """Build a disk whose source region and reflected images have already been resolved.

    The layout comes from surface rows unless a keyword selects another family: Flat
    connectivity fitted to the surface (`fit_connectivity`, through the developed outline
    with `developed`), or a layout planned in working coordinates (`planned`).
    """
    geometry.check_deadline(deadline, 'matching mirrored regions')
    ring, region = images[0].ring, images[0].faces
    slots = request.material_slots
    if check_mirrored_materials(selected.data,images,slots,constraints,deadline):
        request = replace(request,material_maps=constraints.maps)
    set_density_bounds(status,images)
    masks = tuple(image.mask for image in images if image.mask and set(image.ring) == set(ring))
    maps = constraints.maps
    retained=retained_rim(selected.data,images,ring,masks,constraints,deadline)
    rim_phase=None
    if retained is not None:
        data,constraints,rim_phase=retained
        selected=Selection(data)
        if initial:
            points=selected.data.source.positions
            initial={v:Vector(tuple(points.item(v,a) for a in range(3))) for v in initial}
        maps=constraints.maps
        status.conformed+=rim_phase.count
    else:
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
    attribute_positions:dict[int,Vector] | None=None
    def capture(faces: tuple[int, ...]) -> Donor:
        nonlocal attribute_positions
        cached = _trial_donors.get()
        if cached is None or cached[0] is not bm or cached[1] is not donor_source:
            captured = attributes.donor(faces) if attributes else donor(bm,set(faces),None)
        else:
            if faces not in cached[2]:
                cached[2][faces] = attributes.donor(faces) if attributes else donor(bm,set(faces),None)
            captured = cached[2][faces].clone()
        if rim_phase is not None and rim_phase.count:
            if attribute_positions is None:
                attribute_positions={v:Vector(p) for v,p in rim_phase.positions()}
            vertices=sorted({v for f in faces for v in integer_list(selected.data.corners(f))})
            captured.reposition(vertices,attribute_positions)
        return captured
    try:
        if fit_connectivity and goal=='ORIGINAL':
            plans.check(selected.data,ring,set(region),Vector(),'ORIGINAL',initial,None,None)
            template_status=status
            if template_spacing is not None:
                template_status=ProjectionStatus(coarse_auto=template_spacing<0,
                    coarse_spacing=AUTOMATIC_COARSE_START if template_spacing<0 else template_spacing,
                    guided_search=status.guided_search)
            context=selected.data.native_regions(deadline)
            template_data=selected.data
            native_chart=None
            python_chart=None
            chart_masks=masks
            # A developed chart keeps one or two mirrors as reflections of chart axes.
            chart_axes: tuple[int,...]=()
            if developed:
                mirrors=developed_layout.mirror_axes(maps,masks)
                if context is not None:
                    with geometry.native_call('developing the surface boundary',retry=True):
                        native_chart=context.developed_layout(ring,set(region),remaining_seconds(deadline))
                        listed,aligned=native_chart.coordinates(remaining_seconds(deadline),
                            [(axis,mapping) for axis,mapping in mirrors])
                    coords=dict(listed)
                else:
                    python_chart=developed_layout.Developed.shared(selected.data,ring,region,deadline)
                    coords=python_chart.coordinates(deadline)
                    turned=developed_layout.symmetric(coords,mirrors) if mirrors else None
                    aligned=turned is not None
                    coords=coords if turned is None else turned
                if aligned and mirrors:
                    chart_axes=tuple(axis for axis,_ in mirrors)
                else:
                    chart_masks=()
                template_data=selected.data.updated(coords)
                # The chart supplies connectivity. An edge rotation scored on this
                # artificial plane can make the same cells miss the physical surface.
                template_status=replace(template_status.snapshot(),guided_search=False,seam_axes=(),
                                        coarse_used=[])
            # Placing the selected template on the surface is mandatory finishing.
            stop=plans.completion_deadline(request.mode,deadline)
            def transfer(template: Patch) -> Patch:
                if native_chart is not None:
                    with geometry.native_call('transferring Flat connectivity to the original surface',retry=True):
                        fit=native_chart.fit(template.points,template.faces,remaining_seconds(stop),
                                         list(chart_axes))
                    return plans.exported(fit,len(ring))
                if python_chart is not None:
                    return python_chart.fit(template,stop,chart_axes)
                if context is not None:
                    with geometry.native_call('fitting layout connectivity on the original surface',retry=True):
                        fit=context.fit_connectivity(ring,set(region),template.faces,template.points,remaining_seconds(stop))
                    return plans.exported(fit,len(ring))
                return batch_surface_rows.fit_connectivity(selected.data,ring,set(region),template,stop)
            def fitted(trial: ProjectionStatus) -> Region:
                # Charting can use up the comparison window. A Flat plan that
                # inherited it would discard its provisional template.
                with (fill_refinement.fresh_scope()
                      if developed else nullcontext()):
                    result=plans.plan(template_data,ring,set(region),
                        replace(resolved_request,goal='FLAT',finish_relax=False),
                        deadline,trial,capture,masks=chart_masks,positions=None if developed else initial)
                try:
                    assert result.layout is not None
                    result.layout=transfer(result.layout)
                    return result
                except BaseException:
                    result.free()
                    raise
            factor=template_status.density_factor
            if developed and factor is not None and factor>1. and not template_status.density_scan:
                result=None
                first: geometry.CircleRetry | None=None
                trial_factor=template_status.density_search_target(factor)
                area=template_status.density_unit_area
                if template_status.inset_density and trial_factor>1. and area is not None:
                    physical=density_policy.physical_fit(selected.data,set(region),area/factor,deadline)
                    if physical is not None:
                        trial_factor=sqrt(trial_factor/physical[0])
                        template_status=replace(template_status,density_factor=trial_factor,
                            density_recovery=None,density_image_counts=None)
                try:
                    for target in (None,*density_policy.lower_template_targets(trial_factor)):
                        trial=template_status if target is None else replace(template_status,
                            density_factor=target,density_recovery=None,density_image_counts=None)
                        try:
                            candidate=fitted(trial)
                        except geometry.CircleRetry as error:
                            if first is None:
                                first=error
                            continue
                        assert candidate.layout is not None
                        advances=len(candidate.layout.faces)>len(region)
                        if result is None or advances:
                            if result is not None:
                                result.free()
                            result=candidate
                        else:
                            candidate.free()
                        if advances:
                            break
                except BaseException:
                    if result is not None:
                        result.free()
                    raise
                if result is None:
                    assert first is not None
                    raise first
            else:
                result=fitted(template_status)
            if (template_spacing is not None or developed) and status.density_factor is None:
                status.coarse_used.extend(template_status.coarse_used)
            try:
                assert result.layout is not None
                if ((masks and not invariant(result.layout,masks,MIRROR_DISTANCE,stop))
                        or status.seam_axes
                        and not plans.preserves_seam(result.layout,status.seam_axes)):
                    raise geometry.CircleRetry('The fitted rim layout does not preserve mesh symmetry.')
                result.relaxed=None
                if request.finish_relax:
                    # Relax Interior applies to a transferred layout as it does to surface
                    # rows. A refused smoothing step keeps the checked, unsmoothed fit.
                    try:
                        result.relaxed=physical_relax.on_source(result.layout,selected.data,
                            tuple(sorted(region)),stop,masks)
                    except geometry.CircleRetry:
                        status.relaxation_fraction=0.
                if developed:
                    development.event('developed_layout_fit',faces=len(result.layout.faces),
                                      native=native_chart is not None)
            except BaseException:
                result.free()
                raise
        else:
            result = plans.plan(selected.data, ring, set(region), replace(resolved_request,planned=planned),
                deadline, status, capture, masks=masks, positions=initial)
    except geometry.CircleRetry as error:
        # Every generated layout crossed the plane: say what permits one that does.
        if geometry.Reason.SEAM_CROSSING in error.reasons:
            plans.advise_seam(error)
        raise
    finished = finish_geometry(bm, selected, result, request.mode, status, deadline, request.surrounding_layers,
        request.relax_boundary, tangent, images, attributes, initial, preparation,
        constraints=constraints,original_surface=goal=='ORIGINAL')
    assert isinstance(finished, DiskGeometry)
    return finished


def rim_faces(data: MeshData, ring: tuple[int,...]) -> tuple[int,...]:
    """The faces on the edges of `ring`."""
    data.index()
    edges = {e for a,b in zip(ring,ring[1:]+ring[:1]) for e in integer_list(data.vertex_edges.at(a))
             if b in (data.source.edges.item(e,0),data.source.edges.item(e,1))}
    return tuple(sorted({f for e in edges for f in integer_list(data.edge_faces.at(e))}))


def check_planned_coverage(candidate: 'DiskGeometry', region: frozenset[int],
                           deadline: float | None) -> None:
    """A working-coordinate Density layout must cover the physical source."""
    record=candidate.records[0]
    layout=record.relaxed or record.layout
    assert layout is not None
    corners={f:integer_list(candidate.data.corners(f)) for f in region}
    source=batch_surface_rows.triangle_source(candidate.data,corners,
        sorted({v for face in corners.values() for v in face}))
    if not batch_surface_rows.covers(layout,batch_surface_rows.surface_area(source),source,deadline):
        raise geometry.CircleRetry('The density fallback misses the selected surface at its '
                                   +'fitted spacing.',reasons=geometry.Reason.SURFACE_MISS)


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
                        self.tangent, publication=base))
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


def score_recovery(phase: splice.Phase,
                   common: set[int], previous: quality.ResultQuality | None, *,
                   density: tuple[float, int] | None = None,
                   previous_density: tuple[float, int] | None = None
                   ) -> tuple[quality.ResultQuality,bool]:
    """Compare fallback trials over the same source neighborhood and finished geometry."""
    scored = {phase.face_rows.item(f) for f in common if phase.face_rows.item(f)>=0}
    scored.update(f for rows in phase.created_faces for f in rows)
    measured = quality.measure_plan(phase.data,phase.data.source.positions,tuple(sorted(scored)))
    return rank_plan(measured,previous,density,previous_density)


def score_plan(plan: Replacement,data: MeshData,common: set[int],previous: quality.ResultQuality | None,*,
               density: tuple[float,int] | None=None,previous_density: tuple[float,int] | None=None
               ) -> tuple[quality.ResultQuality,bool]:
    if plan.publication is not None:
        return score_recovery(plan.publication.phase,common,previous,density=density,previous_density=previous_density)
    coordinates=plan.coordinates
    assert coordinates is not None
    points=data.source.positions.copy()
    points[coordinates.indices]=coordinates.positions
    return rank_plan(quality.measure_plan(data,points,tuple(sorted(common))),previous,density,previous_density)


def rank_plan(measured: quality.ResultQuality,previous: quality.ResultQuality | None,
              density: tuple[float,int] | None,previous_density: tuple[float,int] | None
              ) -> tuple[quality.ResultQuality,bool]:
    if density is not None and previous_density is not None:
        target, count = density
        old_target, old_count = previous_density
        rank = abs(count-target), count
        old_rank = abs(old_count-old_target), old_count
        if rank != old_rank:
            return measured, rank < old_rank and isfinite(measured.rank()[0])
    return measured, isfinite(measured.rank()[0]) if previous is None else measured.improves(previous)


def competing_borders(bm: BMesh,selected: Selection,resolved: tuple[SourceRegion,...],
                      images: list[input_regions.Image],constraints: Constraints,request: plans.Request,
                      status: ProjectionStatus,deadline: float | None,donor: recovery.MeshState | None,
                      save: Callable[[BasePatch],None] | None,ordinary: SourceTrial) -> tuple[Replacement,int]:
    """Fill the selected border first and try cleansing after refusal."""
    alternate = status.snapshot()
    bases: list[BasePatch] = []
    try:
        try:
            result = ordinary(deadline, bases.append if save is not None else None)
        except (geometry.CircleRetry, geometry.CalculationLimit) as failure:
            for base in bases:
                base.free()
            bases.clear()
            try:
                repaired = recover(bm,selected,resolved,images,constraints.maps,deadline,alternate,
                    bases.append if save is not None else None,request,donor,original=False)
            except geometry.CalculationLimit as unfinished:
                if isinstance(failure, geometry.CircleRetry):
                    raise geometry.CalculationLimit(unfinished.stage+' after the selected border was refused ('
                        +refused_layouts(failure).rstrip('.')+')') from unfinished
                raise failure
            except geometry.CircleRetry:
                raise failure
            if repaired is None:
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


def engine_owns_search(request: plans.Request) -> bool:
    """Whether the engine plans the request as one call.

    It does for Adaptive Fill, Simple Fill, Inset and Inset Grid on every goal, with
    either Density search and with one material or several, for two-rim bands, and for
    Relax. A guide surface the engine does not hold is still planned here.
    """
    return request.guide is None or request.guide.native is not None

def smooths_winner(request: plans.Request, status: ProjectionStatus, mirrored: bool) -> bool:
    """Whether Relax Interior smooths only the layout that won.

    An unmirrored manual coarseness or Simple Fill on Original Surface compares its
    layouts as fitted, so smoothing cannot change which one wins.
    """
    return (request.finish_relax and request.goal=='ORIGINAL' and status.density_factor is None
            and not status.coarse_auto and not (mirrored or status.seam_axes)
            and (request.mode=='ADAPTIVE' or request.mode=='GRID' and status.coarse_spacing==0))


def compares_source(status: ProjectionStatus) -> bool:
    """Only the explicit Density 1× source comparison uses an incumbent."""
    return status.density_factor==1. and not status.density_scan


class NotEngineWalk(Exception):
    """The engine cannot run this Density walk; each target is planned through `fit`."""


class NoStop(Exception):
    """An engine Density walk settled on no stop: what it tried and what it established."""
    def __init__(self, tried: list[float], refusals: list[tuple[str,int]], limited: bool,
                 minimum: float, expired: bool) -> None:
        super().__init__()
        self.tried: list[float] = tried
        # Each refusal's message with its `geometry.Reason` bits.
        self.refusals: list[tuple[str,int]] = refusals
        self.limited: bool = limited
        self.minimum: float = minimum
        self.expired: bool = expired


def set_density_bounds(status: ProjectionStatus, images: list[input_regions.Image]) -> None:
    """Record the image counts and the quad bound of a Density fill's fixed border."""
    if status.density_factor is None:
        return
    groups = {image.faces for image in images}
    status.set_density_images(len(images[0].faces),[len(group) for group in groups])
    if images[0].faces:
        status.density_floor = max(0,len(images[0].ring)//2-1)*len(groups)/sum(map(len,groups))


def engine_browse(bm: BMesh, selected: Selection, resolved: tuple[SourceRegion,...],
                  images: list[input_regions.Image], maps: tuple[tuple[int,Integers],...],
                  deadline: float | None, status: ProjectionStatus,
                  capture_base: Callable[[BasePatch],None] | None, request: plans.Request,
                  donor_source: recovery.MeshState | None, changes: bool,
                  walk: tuple[float,int], prepared: bool) -> tuple[Replacement,int]:
    """One Denser or Looser step, searched wholly in the engine.

    The engine walks the density intervals, runs a fill search per target, scores each
    and returns the search of the stop it settles on. The browser object carries the
    scored intervals to the next step.
    """
    station,scan = walk
    engine = current_engine()
    assert engine is not None
    region = images[0].faces
    browser = density_policy.native_browser(engine)
    probe = status.snapshot()
    probe.density_factor,probe.density_scan = station,0
    set_density_bounds(probe,images)
    constraints = Constraints(selected.data,maps,deadline)
    _ = check_mirrored_materials(selected.data,images,request.material_slots,constraints,deadline)
    # A 1x target compares with the source as the request's relaxation would leave it.
    whole = status.snapshot()
    whole.density_factor,whole.density_scan = 1.,0
    compares = compares_in_engine(request,whole,maps) and not prepared
    with geometry.native_call('browsing fitted densities', refusal=boundary.native_refusal):
        context = selected.data.native_regions(deadline)
        assert context is not None
        chosen,bounded,tried,refusals,limited,minimum,expired = context.browse_fill(browser,set(region),
            [(r,sorted(f)) for r,f in resolved],constraints.native_maps(),
            request.material_slots,(station,scan,density_policy.known_station.get()),
            (request.fixed_border(),probe.density_floor),remaining_seconds(deadline),
            (request.mode,None if status.loops<0 else status.loops,request.goal,request.flat_fallback,
             request.finish_relax,max(1,status.coarse_spacing),status.coarse_auto,status.guided_search),
            (status.seam_axes,request.surrounding_layers,request.relax_boundary,request.tangent_surroundings,
             changes,False,request.allow_tris),
            compares,request.allow_boundary_adaptation,
            None if request.guide is None else request.guide.native,status.density_unit_area)
    if bounded:
        raise density_policy.ReachedKnownStation
    if chosen is None:
        raise NoStop(tried,refusals,limited,minimum,expired)
    target,solved = chosen
    # A stop is a fill, so the relaxed source a 1x trial measured against is not reported.
    solved = (*solved[:7],None)
    trial = status.snapshot()
    trial.density_factor,trial.density_scan = target,0
    set_density_bounds(trial,images)
    def keep(base: BasePatch) -> None:
        base.status.density_factor,base.status.density_scan = station,scan
        assert capture_base is not None
        capture_base(base)
    found = publish_solved(selected,solved,request,trial,None if capture_base is None else keep,
                           deadline,bm,donor_source,changes=changes,region=region)
    assert found is not None
    trial.search_limited |= limited
    trial.density_factor,trial.density_scan = station,scan
    status.restore(trial)
    return found


def compares_in_engine(request: plans.Request, status: ProjectionStatus,
                       maps: tuple[tuple[int,Integers],...]) -> bool:
    """Whether the engine must beat a valid all-quad source with this request."""
    return (request.mode=='ADAPTIVE' and request.goal=='ORIGINAL' and compares_source(status)
            and (bool(maps) or not status.seam_axes))


def engine_fill(bm: BMesh, selected: Selection, resolved: tuple[SourceRegion,...],
                images: list[input_regions.Image], maps: tuple[tuple[int,Integers],...],
                deadline: float | None, status: ProjectionStatus,
                capture_base: Callable[[BasePatch],None] | None, request: plans.Request,
                donor_source: recovery.MeshState | None, changes: bool,
                prepared: bool) -> tuple[Replacement,int]:
    """Fill a disk through one engine search over its selected border and permitted changes.

    A prepared rim (Circle, Polygon) has no source of its own to keep, so its fill is
    never compared with the selected faces.

    The selected border is tried first. Once it fills, border changes are not searched;
    when it is refused they are searched, if the request permits them.
    """
    ring,region = images[0].ring,images[0].faces
    constraints = Constraints(selected.data,maps,deadline)
    fixed_odd_density = (len(ring)%2 and status.density_factor is not None and not status.inset_density
                         and (request.mixed(region) or not request.allow_boundary_adaptation))
    if not fixed_odd_density:
        _ = check_mirrored_materials(selected.data,images,request.material_slots,constraints,deadline)
    with geometry.native_call('preparing the fill search', refusal=boundary.native_refusal):
        context = selected.data.native_regions(deadline)
        assert context is not None
        search = context.recovery(set(region),[(r,sorted(f)) for r,f in resolved],
            constraints.native_maps(),remaining_seconds(deadline),True,request.material_slots)
    set_density_bounds(status,images)
    compares = compares_in_engine(request,status,maps) and not prepared
    try:
        found = native_winner(selected,search,request,status,capture_base,deadline,bm,donor_source,
                              selected_first=True,changes=changes,mirrored=bool(maps),region=region,
                              compare=compares,prepared=prepared)
    except geometry.CircleRetry as error:
        # Every generated layout crossed the plane: say what permits one that does.
        # On a goal the layouts are planned for directly, the seam rule may be what
        # excluded every one: a border with no vertex on the mirror plane cannot be
        # filled without crossing it. An odd rim refused for its parity is not that, and
        # neither is a region of several materials, which is refused before any layout.
        parity = len(ring)%2 and (not request.allow_tris
            or status.density_factor is not None and not request.odd_density(status,len(ring)))
        mixed = request.mixed(region)
        planned = ((request.goal!='ORIGINAL' or request.guide is not None) and bool(status.seam_axes)
                   and not status.inset_density and not parity and not mixed)
        if geometry.Reason.SEAM_CROSSING in error.reasons or planned:
            plans.advise_seam(error)
        raise
    if found is None:
        raise geometry.CircleRetry('No border produced a valid fill.')
    return found


def native_winner(selected: Selection, search: NativeRecoverySearch, request: plans.Request,
                  status: ProjectionStatus, capture_base: Callable[[BasePatch],None] | None,
                  deadline: float | None, bm: BMesh, donor_source: recovery.MeshState | None,
                  *, selected_first: bool = False, changes: bool = True, mirrored: bool = False,
                  region: frozenset[int] | None = None,
                  compare: bool = False, prepared: bool = False
                  ) -> tuple[Replacement,int] | None:
    """Run the engine's border search and publish its winner."""
    density = None if status.density_factor is None else (status.density_factor,status.density_scan)
    with geometry.native_call('searching for a fill', refusal=boundary.native_refusal):
        solved = search.solve(request.mode,None if status.loops<0 else status.loops,
            request.goal,request.flat_fallback,False,request.finish_relax,
            max(1,status.coarse_spacing),status.coarse_auto,status.guided_search,status.seam_axes,
            request.surrounding_layers,request.relax_boundary,request.tangent_surroundings,density,
            None if request.guide is None else request.guide.native,
            selected_first,changes,
            smooths_winner(request,status,mirrored) and not prepared,
            compare,
            request.allow_tris,
            # Alt Density compares rectangular and banded layouts instead of inset rings.
            status.density_factor is not None and not status.inset_density,
            request.allow_boundary_adaptation,status.density_unit_area)
    return publish_solved(selected,solved,request,status,capture_base,deadline,bm,donor_source,
                          changes=changes,region=region)


def publish_solved(selected: Selection, solved: NativeSolved, request: plans.Request,
                   status: ProjectionStatus, capture_base: Callable[[BasePatch],None] | None,
                   deadline: float | None, bm: BMesh, donor_source: recovery.MeshState | None,
                   *, changes: bool, region: frozenset[int] | None) -> tuple[Replacement,int] | None:
    """Turn one finished engine search into its publication, refusal or retained source.

    With Relax Interior, surroundings or Relax Boundary a source comparison measures against
    the relaxed source the engine computed, and that is what a retained source publishes.
    """
    engine = current_engine()
    assert engine is not None
    winner, limited, assessed, refusal, tried, comparison, materials, bar = solved
    relaxed: dict[int,Vector] = {}
    if bar is not None and winner is None and comparison is not None and comparison[1]:
        moved,missed,outside,started,conformed,refused = bar
        if refused:
            status.relaxation_fraction = 0.
        elif request.finish_relax:
            status.missed += missed
            status.outside += outside
            status.projection_started = started
            status.conformed += conformed
        relaxed = {v:Vector(p) for v,p in moved}
    development.event('border_recovery', assessed=assessed, limited=limited)
    development.event('fill_families', tried=[family for family,_ in tried],
                      face_counts=[faces for _,faces in tried])
    for family,faces in tried:
        if family=='developed' and faces is not None:
            development.event('developed_layout_fit', faces=faces, native=True)
    if comparison is not None:
        status.source_comparisons = comparison[0]
        if winner is None and comparison[1] and region is not None:
            # No replacement measured better than the selected faces, so they stay.
            status.source_retained = True
            status.search_limited = limited
            if status.density_factor is not None:
                original = comparison[2]
                status.density_counts = ((original,original),)
            return Replacement.coordinate_plan(bm,relaxed,faces=tuple(sorted(region))),1
    if winner is None:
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
            if region and (failure_details(refusal).reasons & geometry.Reason.SURFACE_MISS.value
                           or request.goal=='ORIGINAL'):
                # A fill that follows the selected surface inherits its intersections, so
                # those, when present, are the reason to report and repair.
                source_repair.report_crossings(selected.data,region,'Topopatch could not fit the requested surface.',deadline)
            if limited and changes:
                # The selected border was refused, but the permitted border changes were
                # not all tried. That is an unfinished search, not a finding about them.
                raise geometry.CalculationLimit('exploring border allowances after the selected border was refused ('
                    +refused_layouts(refusal).rstrip('.')+')')
            if isinstance(refusal,ValueError) and failure_details(refusal).conform_face is not None:
                # Placing a mirrored rim would damage a kept face: name that face.
                plans.conform_failure(refusal,deadline)
            with geometry.native_call('searching for a fill', refusal=boundary.native_refusal):
                raise refusal
        geometry.check_deadline(deadline,'searching for a fill')
        return None
    (prepared,rim), composition, moved, rows, footprint, fit, sizes = winner
    data = selected.data
    if prepared is not None:
        data = data.bind_prepared(*prepared[0],engine)
    phase = splice.bind_native(data,composition,engine)
    final = replace(phase,data=phase.data.updated(dict(moved))) if moved else phase
    records = engine_records(rows)
    added,preserved,included,repaired,disabled,folded = footprint
    missed,outside,fraction,started,level,fit_limited,alternate,flat,unrelaxed,loops = fit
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
        slots,(fitted_levels,replaced,first_level) = materials
        for record in records:
            record.materials = tuple(slots)
        plans.apply_material_use(status,tuple(fitted_levels),replaced,first_level,request.mode)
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


def recover(bm: BMesh, selected: Selection, resolved: tuple[SourceRegion,...],
            images: list[input_regions.Image], maps: tuple[tuple[int,Integers],...],
            deadline: float | None, status: ProjectionStatus,
            capture_base: Callable[[BasePatch],None] | None, request: plans.Request,
            donor_source: recovery.MeshState | None, *, original: bool=True
            ) -> tuple[Replacement,int] | None:
    """Select the best completed border repair before changing the Blender mesh."""
    ring,region = images[0].ring,images[0].faces
    before = status.snapshot()
    started = monotonic()
    assessed = 0
    refinement_seconds = 1.
    if using_native() and engine_owns_search(request):
        with geometry.native_call('preparing local border cleansing', refusal=boundary.native_refusal):
            context = selected.data.native_regions(deadline)
            assert context is not None
            search = context.recovery(set(region),[(r,sorted(f)) for r,f in resolved],
                Constraints(selected.data,maps,deadline).native_maps(),remaining_seconds(deadline),
                original and len(ring)%2==0,request.material_slots)
        return native_winner(selected,search,request,status,capture_base,deadline,bm,donor_source,
                             mirrored=bool(maps),compare=compares_in_engine(request,status,maps))
    else:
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

        def take(minimal: bool) -> tuple[list[input_regions.Image],int,int] | None:
            while True:
                candidate = variants.take(minimal)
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
    try:
        while True:
            if best is not None:
                elapsed = monotonic()-started
                close = best_density is not None and abs(best_density[0]-best_density[1]) <= .005*best_density[1]
                end = fill_refinement.window_deadline(started+refinement_seconds, refinement_seconds)
                assert end is not None
                if close or monotonic()+elapsed/assessed >= end:
                    best_status.search_limited = True
                    break
            trial: tuple[Replacement,int] | None = None
            bases: list[BasePatch]=[]
            enumerating=True
            try:
                offer=take(best is not None)
                enumerating=False
                if offer is None:
                    break
                candidate_images,added,preserved=offer
                faces={f for image in candidate_images for f in image.faces}
                data=selected.data.prepared(CoordinatePlan.from_positions({}),np.array(sorted(faces),dtype=np.int32),
                                            vertex_mode=False,edge_mode=False)
                status.restore(before)
                status.adapted_faces += added
                status.preserved_faces += preserved
                if status.inset_density:
                    status.density_recovery = len(original_faces), preserved-added
                trial=ordinary_disk(bm,Selection(data),candidate_images,maps,deadline,status,
                    bases.append if capture_base is not None else None,request,donor_source,None,
                    Constraints(data,maps,deadline),{},False,comparison_scope=common)
                if trial[0].coordinates is not None:
                    flags=data.source.flags
                    trial[0].selection=flags['.select_vert'],flags['.select_edge'],flags['.select_poly']
                density = None
                if status.inset_density and status.density_factor is not None:
                    (source_count, made), = status.density_counts
                    density = status.density_factor*source_count, made
                measured,accepted = score_plan(trial[0],data,common, best_quality,
                    density=density, previous_density=best_density)
                assessed += 1
                if accepted:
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
            except (geometry.CalculationLimit,TimeoutError):
                if enumerating or deadline is not None and monotonic() >= deadline:
                    best_status.search_limited = True
                    break
                continue
            except RefusedInput:
                continue
            finally:
                if trial is not None:
                    trial[0].free()
                for base in bases:
                    base.free()
        development.event('border_recovery',assessed=assessed,limited=best_status.search_limited)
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
    geometry.check_deadline(deadline, 'exploring border allowances')
    return None


def complete(bm: BMesh, selected: Selection, result: Region, mode: 'plans.PatchInterior',
             status: ProjectionStatus, deadline: float | None, surrounding_layers: int,
             relax_boundary: bool, tangent: bool,
             images: list[input_regions.Image], attributes: Phase | FacePhase | None,
             initial: dict[int, Vector], preparation: Preparation | None,
             capture_base: Callable[[BasePatch], None] | None, *,
             additional: tuple[tuple[Region, bool], ...] = (),
             constraints: Constraints | None = None
             ) -> tuple[Replacement, int]:
    finished = finish_geometry(bm, selected, result, mode, status, deadline, surrounding_layers,
        relax_boundary, tangent, images, attributes, initial, preparation, additional=additional,
        constraints=constraints)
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
        def assemble() -> tuple[splice.Phase,tuple[int,...],dict[int,Vector],tuple[splice.Edit,...]]:
            edits = tuple(splice.Edit(record.ring,record.faces,record.edges,record.vertices,
                record.relaxed if record.relaxed is not None else record.layout,selected_image)
                for record,selected_image in zip(records,selected_images,strict=True)
                if record.layout is not None)
            composed = splice.compose(data,edits,result.coordinates)
            completed_faces = (tuple(composed.face_rows.item(f) for f in result.faces)
                               if layout is None else
                               tuple(f for rows in composed.created_faces for f in rows))
            positions = border.completed(composed.data,data,rims,replaced,completed_faces,
                surrounding_layers,relax_boundary,
                tuple(maps.items()) if constraints is None else constraints.native_maps(),tangent,
                layout is not None,final_deadline,original_surface=original_surface)
            if positions is None:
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
                original = ((data,composed.originals) if original_surface and relax_boundary and tangent
                            else None)
                positions = captured.plan(final_deadline,tangent,original=original)
            return composed,completed_faces,positions,edits
        composed,completed_faces,positions,edits = assemble()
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
            turned = source_repair.worsened(before,crossed,map_row)
            if turned:
                reason = 'The replacement would cross an unselected face.'
                masks = tuple(1<<axis for axis in maps)
                if (not source_repair.mirrored_faces(composed.data,created,turned,masks,final_deadline)
                        or any(len(composed.data.corners(f))!=4 for f in turned)):
                    raise geometry.CircleRetry(reason)
                for record,rows in zip(records,composed.created_faces,strict=True):
                    chosen = {i for i,f in enumerate(rows) if f in turned}
                    if chosen:
                        record.layout = rotate_quads(record.layout,chosen)
                        record.relaxed = rotate_quads(record.relaxed,chosen)
                composed,completed_faces,positions,edits = assemble()
                final_phase = positioned(composed,positions)
                crossed = source_repair.exterior_contacts(final_phase.data,created,final_deadline)
                if source_repair.worsened(before,crossed,map_row):
                    raise geometry.CircleRetry(reason)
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
            check_direction(status,status.density_factor)
        state = (attributes.source if isinstance(attributes, FacePhase) else
                     attributes.state if attributes is not None else captured_source)
        status.triangles = sum(edit.layout.triangle_count for edit in edits)
        if status.density_factor is not None:
            offset = 0 if status.density_recovery is None else status.density_recovery[1]
            status.density_minimum += max(0, offset+sum(len(edit.ring)//2-1 for edit in edits))
        finished = DiskGeometry(bm, selected.data, final_phase, composed.data, tuple(records),
            tuple(selected_images), None if state is None else state.clone(), tangent)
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
