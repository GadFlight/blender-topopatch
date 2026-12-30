# SPDX-License-Identifier: CC0-1.0
"""Compose an ordinary disk replacement and its surroundings before native publication."""
from . import candidate_audit
from collections import deque
from collections.abc import Callable, Collection, Generator, Iterable, Iterator, Sequence
from contextlib import contextmanager, suppress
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
from .batch_arrays import (CREATED, integer_list, REMOVED, UNPAIRED, Unpaired, Maps, axis_maps,
                           Integers)
from .batch_data import MeshData, Preparation, CoordinatePlan, SelectMode, Surface
from .batch_constraints import Constraints
from .batch_regions import Band, Selection, Region as SourceRegion, edges_close_selection
from .mesh_utils import CandidateRefusal, DensityReached, RefusedInput
from .fill_settings import (AUTOMATIC, SIMPLE, Automatic, Coarseness, FaceTarget, Reference, Scan, alternatives,
                            read_level, row_spacing)
from .fill_measures import (DensityRecovery, DensityReference, FaceCounts, PhysicalFit,
                            RetainedDensity, SizeChange, total_counts)
from .attributes import FacePhase, Donor, donor
from .patch_application import Region
from . import fill_refinement, goal_surface, material_contest, material_plan
from . import batch_clone as clone
from .batch_region_plan import conform
from .interiors import Replacement, SelectionFlags
from .publication import Publication, PublicationFit, Searched, evidence_parents
from .patch_result import BasePatch
from .analysis_engine import (Engine, position_map, NativeCandidateRefusal, NativeDensityStep, NativeStopRefusal,
                              NativeCircled, NativeDensityBrowser, NativeExpansion, NativeFilled, NativeFinish,
                              NativePolygoned, NativePolygonShape, NativeRecoveryRecord,
                              NativeRegionContext, NativeRoute, NativeSolved, NativeSourceMaps,
                              current_engine, using_native, failure_details)
from .surface import ComposedFit, NoFit, ProjectionStatus, allow_folds, gap_faces, region_surface
from . import fill_rating, fill_score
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
from . import geometry, physical_relax, batch_surface_rows, batch_transverse_rows, surface_folds
from .adaptive_topology import Patch, SlottedLayout
from . import band_sectors, batch_band_layout as band_layout, batch_bands
from . import batch_face_steps as face_steps
from . import result_quality as quality
from . import batch_area, batch_face_checks, crossings, density_policy, development, exact_patch, source_repair
from . import disk_partners


@dataclass(frozen=True, slots=True)
class Planned:
    """A planned replacement and the number of patches it fills."""
    plan: Replacement
    count: int


@dataclass(frozen=True, slots=True)
class TrialDonors:
    """The attribute donors Density trials share, valid for one mesh and donor source."""
    bm: BMesh
    source: recovery.MeshState | None
    donors: dict[tuple[int,...],Donor]


_trial_donors: ContextVar[TrialDonors | None] = ContextVar('density_trial_donors',default=None)


@contextmanager
def density_inputs(bm: BMesh, source: recovery.MeshState | None) -> Generator[None]:
    donors: dict[tuple[int,...],Donor] = {}
    token = _trial_donors.set(TrialDonors(bm,source,donors))
    try:
        yield
    finally:
        _trial_donors.reset(token)
        for entry in donors.values():
            entry.free()


def with_materials(request: plans.Request, bm: BMesh, source: recovery.MeshState | None,
                   slot_count: int | None) -> plans.Request:
    """Plan with the material slot each face displays, when they differ.

    Blender clamps a stored index past the object's `slot_count` slots, so those faces share
    one material. `None` takes the stored indices as they are.
    """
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
    if slot_count is not None:
        # The array form of `mesh_utils.effective_material_slot`.
        slots = np.clip(slots,0,max(slot_count-1,0))
    return replace(request,material_slots=slots) if slots.size and slots.min()!=slots.max() else request



def rebuild(bm: BMesh, request: plans.Request, deadline: float | None,
            status: ProjectionStatus, capture_base: Callable[[BasePatch], None] | None,
            selection: Selection | None, donor_source: recovery.MeshState | None,
            preparation: Preparation | None = None, constraints: Constraints | None = None,
            *, walk: density_policy.WalkOrigin | None = None) -> Planned:
    """Complete owned geometry before publication, including routed face-step regions.

    One resolution decides the route (`native_route` with the Rust helper, `python_route`
    under Python Code Only); the rest fills or relaxes what it resolved. `walk` (a density
    station and direction) asks the Rust helper for one Denser or Looser step, searched
    wholly in its band or disk fill; Python Code Only plans each target as its own request.
    """
    mode = request.mode
    allow_tris = request.allow_tris
    surrounding_layers, relax_boundary = request.surrounding_layers, request.relax_boundary
    prepared = prepared_selection(bm,selection,preparation,constraints,deadline)
    selected,initial,constraints = prepared.selected,prepared.initial,prepared.constraints
    maps = constraints.maps
    if using_native():
        return engine_rebuild(bm,selected,request,constraints,preparation,status,capture_base,
                              donor_source,initial,walk,deadline)
    assert walk is None, 'Python Code Only plans each Density target through its own request'
    route = python_route(bm,selected,request,constraints,preparation,status,deadline)
    request = route.request
    if request.goal != 'ORIGINAL':
        # The request then follows the shaped surface as it would any other.
        patches = ([goal_surface.Patch(band.rims,band.faces) for band in route.bands] if route.kind == 'BAND' else
                   [goal_surface.Patch((region.ring,),region.faces) for region in route.footprints()])
        shaped = goal_surface.shape(selected.data,patches,request.goal,initial,constraints,deadline)
        selected,initial = Selection(shaped.data),initial|shaped.moved
        constraints = Constraints(shaped.data,maps,deadline)
        request = replace(request,goal='ORIGINAL',tangent_surroundings=request.tangent())
    if route.kind == 'BAND':
        bands = route.bands
        if mode == 'RELAX':
            result = band_layout.relax_band(selected.data,bands,deadline,status,
                constraints,initial)
            completed = complete(bm, selected, result, mode, status, deadline,
                surrounding_layers, relax_boundary, request.tangent(), [], None, initial,
                preparation, None, constraints=constraints).plan
            return Planned(completed, 1)
        reflected,explicitly_selected = route.reflected,route.selected_bands
        mixed=any(request.mixed(band.faces) for band in bands)
        domain_fill=mixed
        rings = bands[0].rims
        collar_rows=(2 if status.loops is AUTOMATIC else status.loops+1) if (
            mode in ('CONCENTRIC','CONCENTRIC_GRID') and (len(rings)>2 or status.loops is not AUTOMATIC)
        ) else None
        if not bands[0].faces and status.density_factor is not None:
            raise geometry.CircleRetry('An empty bridge has no original face count for Density. '
                                       + 'Choose Adaptive Fill and adjust Coarseness.')
        rim = tuple(v for r in rings for v in r)
        siblings = {frozenset(v for r in band.rims for v in r): band.faces for band in bands}
        mirrors = band_layout.rim_maps(rings,{mask:m for mask,m in reflected.items() if set(m.values())==set(rim)})
        if mixed:
            images=[input_regions.Image(rim,bands[0].faces,0,True)]
            images.extend(input_regions.Image(tuple(mapping[v] for v in rim), siblings[frozenset(mapping.values())],
                          mask, frozenset(mapping.values()) in explicitly_selected) for mask,mapping in reflected.items())
            _ = check_mirrored_materials(selected.data,images,request.material_slots,constraints)
        if status.density_factor is not None:
            status.set_density_images(len(bands[0].faces),[len(band.faces) for band in bands])
        attributes = None if donor_source is None else FacePhase.unchanged(donor_source,selected.data.source)
        def capture(faces: tuple[int, ...]) -> Donor:
            return attributes.donor(faces) if attributes else donor(bm,set(faces))
        interval = None if request.density_walk is None else request.density_walk.bounds
        def report_crossed(refused: geometry.CircleRetry) -> None:
            """Refuse with the band's faces that already intersect in the input, when any do."""
            if isinstance(refused,SourceSymmetryError):
                return
            with suppress(geometry.CalculationLimit):  # The band's own refusal is established.
                for band in bands:
                    source_repair.report_crossings(selected.data,band.faces,'',deadline)
        if domain_fill or collar_rows is None:
            def level(stop: float | None) -> Region:
                if domain_fill:
                    return material_band_record(selected.data,bands[0],request,status,constraints,initial,
                                                mirrors,capture,stop)
                try:
                    return band_layout.replacement(selected.data,bands[0].rims,bands[0].faces,capture,stop,
                                                   status,initial,mirrors,allow_tris,
                                                   sectors=band_sectors.contender,source_maps=maps,
                                                   meet_target=True,interval=interval)
                except geometry.CircleRetry as error:
                    if geometry.Reason.SEAM_CROSSING in error.reasons:
                        plans.advise_seam(error)
                    raise
            compared = mode=='ADAPTIVE' and status.density_factor is None
            try:
                result=best_band_level(level,band_layout.level_spacings(selected.data,rings,bands[0].faces,
                    initial,status.coarseness if compared else 1,domain_fill),status,deadline)
            except geometry.CircleRetry as error:
                report_crossed(error)
                raise
        else:
            try:
                result=band_layout.replacement(selected.data,bands[0].rims,bands[0].faces,capture,deadline,
                                               status,initial,mirrors,allow_tris,requested_rows=collar_rows,
                                               sectors=band_sectors.contender,source_maps=maps,
                                               meet_target=True,interval=interval)
            except geometry.CircleRetry as error:
                if status.loops is not AUTOMATIC:
                    report_crossed(error)
                    if geometry.Reason.SEAM_CROSSING in error.reasons:
                        plans.advise_seam(error)
                    raise
                try:
                    result=band_layout.replacement(selected.data,bands[0].rims,bands[0].faces,capture,deadline,
                                                   status,initial,mirrors,allow_tris,sectors=band_sectors.contender,
                                                   source_maps=maps,meet_target=True,interval=interval)
                except geometry.CircleRetry as refused:
                    report_crossed(refused)
                    if geometry.Reason.SEAM_CROSSING in refused.reasons:
                        plans.advise_seam(refused)
                    raise
                collar_rows=1
            if status.fitted_loops is None:
                status.fitted_loops=collar_rows-1
        # A finished band is published even if finding it took all the time. Only a Density
        # walk, which compares it with other targets, still stops it.
        rest = None if request.density_walk is None else deadline
        copies: list[clone.ReflectedRegion] = []
        try:
            layout = result.layout
            assert layout is not None
            band_layout.validate_surface(layout,rest)
            if status.density_factor is None and mode=='ADAPTIVE':
                status.coarse_used.append(result.spacing)
            for mirrored in mirrored_bands(rim,reflected):
                pair = tuple(tuple(mirrored.mapping[v] for v in ring) for ring in rings)
                copy = band_layout.replacement(selected.data,pair,siblings[mirrored.rim],capture,
                    rest,status,initial,(),allow_tris,
                    band_layout.ReflectedCopy(mirrored.mask,layout))
                copy.materials=result.materials if mixed else None
                copies.append(clone.ReflectedRegion(copy,mirrored.rim in explicitly_selected))
        except BaseException:
            for placed in copies:
                placed.record.free()
            result.free()
            raise
        if status.density_factor is not None:
            # Annular Euler characteristic is zero. The disk bound in finish_geometry
            # needs one more face per annulus, plus one for odd total rim parity.
            status.density_minimum += (len(rings)-1+len(rim)%2)*(1+len(copies))
        return complete(bm, selected, result, mode, status, rest, surrounding_layers, relax_boundary, request.tangent(),
                        [], attributes, initial, preparation, capture_base,
                        additional=tuple(copies),constraints=constraints,
                        band_maps=constraints.maps)
    resolved = route.regions
    if route.kind == 'ROUTED':
        # A face-stepped outline: its regions follow existing edges, not the selection.
        tangent = request.tangent()
        result = plans.relax_routed(face_steps.Plan(selected.data,resolved),deadline,constraints)
        completed = complete(bm, Selection(selected.data), result, mode, status, deadline,
            surrounding_layers, relax_boundary, tangent, [], None, initial, None, None,
            constraints=constraints).plan
        assert completed.coordinates is not None
        coordinates = {row: Vector(point) for row, point in zip(
            integer_list(completed.coordinates.indices),
            completed.coordinates.positions.tolist(), strict=True)}
        border.validate_coordinates(selected.data, coordinates, deadline)
        return Planned(completed, len(resolved))
    if route.kind == 'RELAX':
        tangent = request.tangent()
        result = plans.relax_regions(selected.data, resolved, initial,
            constraints, deadline, status)
        completed = complete(bm, selected, result, mode, status, deadline, surrounding_layers,
            relax_boundary, tangent, [], None, initial, preparation, None,
            constraints=constraints).plan
        return Planned(completed, route.count)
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
        swapped = (SourceRegion(image.ring,image.faces),)+tuple(
            r for r in resolved if frozenset(r.ring)!=frozenset(image.ring))
        try:
            return fill_disk(bm,selected,input_regions.images(selected.data,swapped,maps,
                deadline,replacement=True),maps,request,
                deadline,status,capture_base,donor_source,preparation,constraints,initial)
        except (geometry.CircleRetry,geometry.CalculationLimit):
            continue
    assert refused is not None
    status.restore(failed)
    raise refused


@dataclass(frozen=True, slots=True)
class PreparedSelection:
    """The selection a request plans from, its prepared positions and its constraints."""
    selected: Selection
    initial: dict[int,Vector]
    constraints: Constraints


def prepared_selection(bm: BMesh, selection: Selection | None, preparation: Preparation | None,
                       constraints: Constraints | None, deadline: float | None
                       ) -> PreparedSelection:
    """The selection a request plans from, its prepared positions and its constraints."""
    selected = (Selection(MeshData(snapshots.capture_prepared(bm, 0)))
                if selection is None else selection)
    maps = () if constraints is None else constraints.maps
    initial: dict[int, Vector] = {}
    if preparation is not None:
        selected = Selection(preparation.apply(selected.data,
            vertex_mode='VERT' in bm.select_mode, edge_mode='EDGE' in bm.select_mode))
        initial = preparation.plan().vectors()
    return PreparedSelection(selected,initial,Constraints(selected.data, maps, deadline))


type RouteKind = Literal['BAND','DISK','RELAX','ROUTED']
ROUTE_KINDS: dict[str,RouteKind] = {'BAND':'BAND','DISK':'DISK','RELAX':'RELAX','ROUTED':'ROUTED'}


@dataclass(frozen=True, slots=True)
class CoarseTrial:
    """One coarseness a Python Code Only disk fit tries, and whether it retries one cut short."""
    coarseness: Coarseness
    retry: bool


@dataclass(frozen=True)
class Route:
    """How a request fills its selection, decided before any fill is planned.

    `kind` is BAND (a strip between rims), DISK, RELAX (regions relaxed in place) or ROUTED
    (a face-stepped outline relaxed in place). `request` carries the decisions: a border taken by Cleanse Border or
    a hidden join permits no further border changes. The Rust helper resolves it in one call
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

    def footprints(self) -> list[SourceRegion]:
        """The regions and those mirror images that no region covers. A fill may be planned from any image."""
        found = {frozenset(region.ring): region for region in self.regions}
        for image in self.images:
            _ = found.setdefault(frozenset(image.ring),SourceRegion(image.ring,image.faces))
        return list(found.values())


def native_route(found: NativeRoute, request: plans.Request, status: ProjectionStatus) -> Route:
    """The route the Rust helper resolved in a request's one call, with its status reported.

    It applies the same decisions to `request` as the Rust helper applied before its fill.
    """
    if found.cleansed is not None:
        status.included_faces,status.repair_faces = found.cleansed.included,found.cleansed.repaired
    if found.cleansed is not None or found.hidden_join:
        request = replace(request,cleanse_border=False,allow_boundary_adaptation=False)
    status.hidden_border_used |= found.hidden_join
    if found.source is not None:
        # A count recorded before the faces were reselected for planning stands.
        if found.source.included or not status.included_faces:
            status.included_faces,status.repair_faces = found.source.included,found.source.repaired
        if found.refusal is not None:
            with geometry.native_call('inspecting the patch',refusal=boundary.native_refusal):
                raise found.refusal
    return Route(ROUTE_KINDS[found.kind],request,
        bands=tuple(Band(tuple(tuple(ring) for ring in band.rims),frozenset(band.faces)) for band in found.bands),
        reflected={r.mask:r.images for r in found.reflected},
        selected_bands=frozenset(frozenset(rim) for rim in found.selected_bands),
        regions=tuple(SourceRegion(tuple(region.ring),frozenset(region.faces)) for region in found.regions),
        images=tuple(input_regions.unpack_images(found.images)),hidden_join=found.hidden_join,
        count=found.count)


def python_route(bm: BMesh, selected: Selection, request: plans.Request, constraints: Constraints,
                 preparation: Preparation | None, status: ProjectionStatus,
                 deadline: float | None) -> Route:
    """The route of `native_route`, resolved by Python Code Only."""
    mode = request.mode
    maps = constraints.maps
    bands=input_regions.bands(selected,deadline)
    if bands and mode!='RELAX' and any(len(band.rims)>2 and
            any(len(selected.data.edge_faces.at(e))==1 for e in boundary.Facts.capture(selected.data,set(band.faces)).boundary)
            for band in bands):
        bands=None
    if mode != 'RELAX' and bands is None and bm.select_mode == {'EDGE'}:
        open_rims = batch_bands.open_rims(selected.data,deadline)
        if open_rims is not None:
            bands = (Band(open_rims,frozenset[int]()),)
    if bands is not None:
        if mode == 'RELAX':
            return Route('BAND',request,bands=bands)
        matched = resolve_reflected_bands(selected.data,bands,constraints,deadline)
        return Route('BAND',request,bands=matched.bands,reflected=matched.reflected,
                     selected_bands=matched.selected)
    hidden_join = False
    try:
        try:
            resolved = input_regions.regions(selected,deadline,allow_holes=True,expand=False)
        except geometry.CircleRetry as strict:
            expanded = cleansed_regions(selected,request,maps,deadline)
            if expanded:
                resolved = expanded
                flags=selected.data.source.flags['.select_poly']
                status.included_faces=sum(not flags.item(f) for region in resolved for f in region.faces)
                status.repair_faces=sum(len(region.faces) for region in resolved)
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
        if preparation is not None and len(resolved) == 1:
            # A prepared phase moved the mirrored patches too, so they relax with this one.
            patches: dict[frozenset[int],SourceRegion] = {}
            for image in input_regions.images(selected.data,resolved,maps,deadline,replacement=True):
                _ = patches.setdefault(image.faces,SourceRegion(image.ring,image.faces))
            resolved = tuple(patches.values())
        count = 1
        if len(resolved) > 1:
            images = input_regions.images(selected.data, resolved, maps, deadline)
            count = len({frozenset(image.ring) for image in images})
        plans.inspect_source(selected.data, resolved, mode, deadline, status)
        return Route('RELAX',request,regions=resolved,count=count)
    images = ([input_regions.Image(resolved[0].ring,resolved[0].faces,0,True)] if hidden_join else
              input_regions.images(selected.data,resolved,maps,deadline,replacement=True))
    return Route('DISK',request,regions=resolved,images=tuple(images),hidden_join=hidden_join)


def python_step_disk(bm: BMesh, request: plans.Request, deadline: float | None,
                     status: ProjectionStatus, selection: Selection | None,
                     preparation: Preparation | None, constraints: Constraints | None
                     ) -> 'SteppedDisk | None':
    """The disk route of a Python Code Only Density step, or None for another route.

    Each target routes again in `rebuild`. This resolution supplies only the step's own
    counts and border, as `region_disk.rs` `step` passes them to `browse`. A refused
    route is left for the targets to report.
    """
    prepared = prepared_selection(bm,selection,preparation,constraints,deadline)
    selected = prepared.selected
    try:
        route = python_route(bm,selected,request,prepared.constraints,preparation,status.snapshot(),deadline)
    except geometry.CircleRetry:
        return None
    return SteppedDisk(route,selected.data) if route.kind=='DISK' and route.images else None


@dataclass(frozen=True, slots=True)
class SteppedDisk:
    """The disk route of a Density step and the mesh it was resolved on."""
    route: Route
    data: MeshData


def cleansed_regions(selection: Selection, request: plans.Request, maps: Maps,
                     deadline: float | None) -> tuple[SourceRegion, ...]:
    if not request.cleanse_border or request.mode=='RELAX':
        return ()
    try:
        resolved = input_regions.regions(selection,deadline,allow_holes=True,expand=True)
        if resolved and maps:
            # The repaired border must still have its mirrored copy.
            _ = input_regions.images(selection.data,resolved,maps,deadline,replacement=True)
        return resolved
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
    rim,faces = resolved[0].ring,resolved[0].faces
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
              maps: Maps,
              request: plans.Request, deadline: float | None, status: ProjectionStatus,
              capture_base: Callable[[BasePatch],None] | None,
              donor_source: recovery.MeshState | None, preparation: Preparation | None,
              constraints: Constraints, initial: dict[int,Vector]) -> Planned:
    """Fill a disk planned from `images[0]` (Python Code Only; the Rust helper: `engine_disk`).

    """
    region = images[0].faces
    mixed_materials = any(request.mixed(image.faces) for image in images)
    def ordinary(stop: float | None,save: Callable[[BasePatch],None] | None) -> Planned:
        return ordinary_disk(bm,selected,images,maps,stop,status,save,replace(request,cleanse_border=False),donor_source,
                             preparation,constraints,initial,mixed_materials)
    if (request.cleanse_border and region and preparation is None
            and (status.density_factor is None or status.inset_density)):
        return competing_borders(bm,selected,images,constraints,request,status,deadline,
                                 donor_source,capture_base,ordinary)
    return ordinary(deadline,capture_base)

def report_origins(engine: Engine, layouts: list[NativeExpansion]) -> None:
    """Report the generator provenance carried by the chosen layouts."""
    if development.active():
        development.event('fill_origins', decided=[origin for origin in engine.fill_origins(layouts)])


def record_layouts(rows: list[NativeRecoveryRecord]) -> list[NativeExpansion]:
    return [row.layout for row in rows]


def engine_records(rows: list[NativeRecoveryRecord]) -> tuple[Region,...]:
    """The engine's fitted regions as publication records."""
    return tuple(Region(tuple(row.ring),tuple(row.faces),tuple(row.edges),tuple(row.vertices),
        row.counts,{},layout=plans.exported(row.layout,len(row.ring)))
        for row in rows)


def resolve_reflected_bands(data: MeshData, bands: tuple[Band,...], constraints: Constraints,
                            deadline: float | None) -> 'ReflectedBands':
    rings,faces = bands[0].rims,bands[0].faces
    rim = tuple(v for ring in rings for v in ring)
    siblings = {frozenset(v for ring in band.rims for v in ring): band for band in bands}
    explicitly_selected = frozenset(siblings)
    reflected: dict[int,dict[int,int]] = {}
    if constraints.maps:
        for v in rim:
            for member in constraints.orbit(v):
                if member.mask:
                    reflected.setdefault(member.mask,{})[v]=member.vertex
    expected = {frozenset(rim),*(frozenset(mapping.values()) for mapping in reflected.values())}
    if not explicitly_selected<=expected:
        raise geometry.SeparatePatches('Select one patch at a time. Additional selected bands must match under mesh symmetry.',
                                       set[int]().union(*(explicitly_selected-expected)))
    for mirrored in mirrored_bands(rim,reflected):
        if mirrored.rim not in siblings:
            pair = tuple(tuple(mirrored.mapping[v] for v in ring) for ring in rings)
            counterpart = batch_bands.reflected_band(data,pair,not faces,deadline)
            if counterpart is None:
                raise geometry.CircleRetry('No visible band lies between the reflected rims.')
            siblings[mirrored.rim] = Band(pair,counterpart)
    return ReflectedBands(tuple(siblings.values()),reflected,explicitly_selected)


@dataclass(frozen=True, slots=True)
class ReflectedBands:
    """A band with its mirrored copies: every band, each reflected copy of the first band's
    rim as its mask and vertex map, and the rims of the bands the user selected."""
    bands: tuple[Band,...]
    reflected: dict[int,dict[int,int]]
    selected: frozenset[frozenset[int]]


@dataclass(frozen=True, slots=True)
class MirroredBand:
    """One distinct reflected copy of a band: its mask, vertex map and rim vertices."""
    mask: int
    mapping: dict[int,int]
    rim: frozenset[int]


def mirrored_bands(rim: tuple[int,...], reflected: dict[int,dict[int,int]]
                   ) -> Iterator[MirroredBand]:
    """Each distinct reflected copy of a band: its mask, vertex map and rim vertices."""
    seen = {frozenset(rim)}
    for mask,mapping in reflected.items():
        target = frozenset(mapping.values())
        if target not in seen:
            seen.add(target)
            yield MirroredBand(mask,mapping,target)


def fit_material_coverage(data: MeshData, record: Region, masks: tuple[int,...],
                          axes: tuple[int,...], deadline: float | None, *, inset_fixed: bool
                          ) -> SlottedLayout | None:
    layout = record.layout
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
        tree = polygon_tree(layout.points,layout.faces).tree
        fixed_index = polygon_tree(layout.points,[layout.faces[i] for i in pinned])
        fixed_tree, fixed_rows = fixed_index.tree, fixed_index.owners
        limit = batch_surface_rows.surface_tolerance.get()*sqrt(source.area/len(layout.faces))
        for index,sample in enumerate(source.samples):
            if index%64==0:
                geometry.check_deadline(deadline,'checking material surface coverage')
            gap = tree.find_nearest(sample)[3]
            if gap is not None and gap>limit:
                fixed_hit = nearest_point(fixed_tree,sample)
                face,fixed_gap = fixed_hit.index,fixed_hit.distance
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
            hit = nearest_point(source.tree,point).location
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
    # Finishing refuses a fold its repair cannot clear, and clearing one widens the gap, so
    # the fold goes first and the coverage fit closes the gap it leaves.
    unfolded = batch_surface_rows.unfolded_cells(points,cells,len(fixed),masks,source,deadline)
    start = points if unfolded is None else unfolded
    points = [p.copy() for p in start]
    if not batch_transverse_rows.fit_coverage(points,cells,len(fixed),source,deadline,
                                              preserve_cells=True):
        if not marked and not split and unfolded is None:
            return None
        points = start
    placed = [points[indices[v]] for v in range(len(points))]
    trial=Patch(layout.boundary,tuple(map(batch_surface_rows.xyz,placed)),tuple(faces))
    bad=surface_folds.reversals(trial,source,deadline)
    batch_surface_rows.redistribute(placed,trial.faces,bad-fixed,source)
    if masks:
        partners=disk_partners.disk_partners(layout.boundary,placed,faces,masks,MIRROR_DISTANCE,
            lambda: geometry.check_deadline(deadline,'matching the surface rows reflection'))
        if isinstance(partners,tuple):
            disk_partners.fit_partners(placed,layout.boundary,masks,partners)
            for v in fixed:
                placed[v]=Vector(layout.points[v])
    verified = batch_surface_rows.verify(layout.boundary,placed,faces,slots,
        masks,axes,sorted(fixed),source.area,source,deadline)
    # Fixed vertices were placed through single-precision Vectors, as the native layout stores
    # them; compare at that precision so rounding a seam vertex does not count as moving it.
    if verified is None or any(verified.layout.points[v]!=tuple(Vector(layout.points[v])) for v in fixed):
        return None
    return verified


def best_band_level(fill: Callable[[float | None],Region], spacings: Sequence[int],
                    status: ProjectionStatus, deadline: float | None) -> Region:
    """The best band among coarseness levels (native `band_recovery::band_plan`).

    Levels run in turn, coarsest first. A finer band takes longer to fill, so until one
    meets the Surface Fit Target each level may use most of the time left; after that each
    gets its own refinement window, as in `generate_disk`. Ties go to the finer level."""
    if len(spacings)==1:
        result = fill(deadline)
        result.spacing = spacings[0]
        return result
    saved = status.snapshot()
    best: Region | None = None
    best_status = saved
    failure: geometry.CircleRetry | geometry.CalculationLimit | None = None
    limited = False
    try:
        for spacing in spacings:
            usable = best is not None and best.level is not None and best.level.fit.clean
            if usable and fill_refinement.first_only.get():
                break
            now = monotonic()
            stop = deadline
            if usable and fill_refinement.started.get() is not None:
                stop = now+fill_refinement.window_seconds(0.)
                stop = stop if deadline is None else min(stop,deadline)
            elif spacing!=spacings[-1] and deadline is not None:
                stop = now+max(0.,deadline-now)*2/3
            status.restore(saved)
            status.coarseness = spacing
            try:
                found = fill(stop)
            except geometry.CalculationLimit as error:
                candidate_audit.decision('coarseness level',spacing=spacing,timed_out=1.)
                failure = error
                # A level ended by its refinement window was not needed.
                limited |= not usable or deadline is not None and monotonic()>=deadline
                continue
            except geometry.CircleRetry as error:
                candidate_audit.decision('coarseness level',spacing=spacing,refused=1.)
                failure = error
                continue
            found.spacing = spacing
            cost = found.level
            if cost is None:
                candidate_audit.decision('coarseness level',spacing=spacing,unscored=1.)
            else:
                candidate_audit.decision('coarseness level',spacing=spacing,excess=cost.fit.excess,
                                         folded=float(cost.fit.folded),cost=cost.cost)
            # A layout the deadline left unscored only stands in for none.
            if best is None or best.level is None or (cost is not None and (
                    cost<best.level or cost==best.level and found.spacing<best.spacing)):
                if best is not None:
                    best.free()
                best,best_status = found,status.snapshot()
            else:
                found.free()
    except BaseException:
        if best is not None:
            best.free()
        raise
    if best is None:
        status.restore(saved)
        assert failure is not None
        raise failure
    status.restore(best_status)
    status.coarseness = saved.coarseness
    status.search_limited |= limited
    return best


def material_band_record(data: MeshData, band: Band, request: plans.Request, status: ProjectionStatus,
                         constraints: Constraints, initial: dict[int,Vector], mirrors: band_layout.RimMaps,
                         capture: Callable[[tuple[int,...]],Donor], deadline: float | None) -> Region:
    rings,faces=band.rims,band.faces
    rim=tuple(v for r in rings for v in r)
    ids=sorted(faces)
    labels=[0 if request.material_slots is None else request.material_slots.item(f) for f in ids]
    placed=data.updated({v:(p.x,p.y,p.z) for v,p in initial.items()}) if initial else data
    loops=status.loops if request.mode in ('CONCENTRIC','CONCENTRIC_GRID') else AUTOMATIC
    # The faces a band fill aims for (native `region_fill`'s band request).
    density = (FaceTarget(1.,Reference.BORDER) if status.density_factor is None else
               FaceTarget(status.density_search_target(status.density_factor),Reference.SOURCE))
    spacing = row_spacing(status.coarseness) if status.density_factor is None else 1
    joined=material_contest.fit_band_materials(placed,rings,ids,labels,
        plans.MaterialFit(request,status,capture),request.mode,loops,density,spacing,False,request.allow_tris,
        status.inset_density,request.mode in ('CONCENTRIC','CONCENTRIC_GRID'),
        tuple(mirror.mask for mirror in mirrors),status.seam_axes,mirrors,constraints.maps,deadline)
    layout,materials=joined.fill.layout,joined.fill.slots
    status.search_limited |= joined.limited
    band_layout.validate_surface(layout,deadline)
    if not source_repair.layout_clear(placed,rim,set(faces),layout,deadline):
        raise geometry.CircleRetry('The joined material band would cross surrounding faces.')
    facts=boundary.Facts.capture(data,set(faces))
    barriers={e for pair in rings for e in boundary.ring_edges(data,list(pair),facts.boundary)}
    data.index()
    record=Region(rim,tuple(ids),tuple(sorted(facts.edges-barriers)),tuple(sorted(facts.vertices-set(rim))),
        {e:len(data.edge_faces.at(e)) for e in sorted(barriers)},{},layout=layout,donor=capture(tuple(ids)))
    if initial:
        assert record.donor is not None
        try:
            record.donor.reposition(sorted(facts.vertices),initial)
        except BaseException:
            record.free()
            raise
    record.materials=materials if request.material_slots is not None else None
    record.level=joined.cost
    return record


def fill_request(request: plans.Request, status: ProjectionStatus, preparation: Preparation | None,
                 initial: dict[int,Vector], walk: density_policy.WalkOrigin | None,
                 material_changes: bool = False) -> dict[str,object]:
    """The operator's request and the status it starts from, for `RegionContext.fill`."""
    settings = finishing.get()
    engine = current_engine()
    assert engine is not None, 'The fill request is built only for the Rust helper'
    return {
        'mode':request.mode,'goal':request.goal,
        'cleanse_border':request.cleanse_border,
        'allow_boundary_adaptation':request.allow_boundary_adaptation,
        'allow_hidden_border':request.allow_hidden_border,'material_changes':material_changes,
        'initial':[engine.Position(v,(p.x,p.y,p.z)) for v,p in initial.items()],
        'prepared':preparation is not None,'layers':request.surrounding_layers,
        'relax_boundary':request.relax_boundary,'tangent_surroundings':request.tangent_surroundings,
        'allow_tris':request.allow_tris,
        'seam_axes':list(status.seam_axes),'loops':status.loops,
        'coarseness':status.coarseness,
        'density':(None if status.density_factor is None else
                   density_policy.DensityRequest(status.density_factor,status.scan)),
        'inset':status.inset_density,'density_area':status.density_unit_area,
        'density_floor':status.density_floor,'density_recovery':status.density_recovery,
        'hidden_border_used':status.hidden_border_used,'recording':development.active(),
        'walk':(None if walk is None else
                density_policy.WalkRequest(walk.station,walk.direction,density_policy.known_station.get())),
        'density_reference':settings is not None,
        'finish':None if settings is None else settings.request,
        'repair':None if (repairing := repair.get()) is None else repairing.reach}


@dataclass(frozen=True)
class Finishing:
    """What the operator asks of the fill it publishes, for the Rust helper.

    `request` is `region_finish.rs`'s FinishRequest. A Density request is then measured
    against the faces around the selection. Python Code Only makes the same decisions in
    `patch_operator.PatchOperation.execute` and `patch_plan.rebuild`.
    """
    request: dict[str,object]


finishing: ContextVar[Finishing | None] = ContextVar('finishing',default=None)


@dataclass
class Repair:
    """What the repair of crossing source faces did in the request's Rust call (`region_fill.rs`).

    `reach` is what it may move: `INSIDE` only vertices inside the patch, which every request
    may do, or `AROUND` those outside it too, which Repair Intersections permits. `moved` holds the repaired source positions, `data` the repaired source the fill was
    planned on, and `unrepaired` the refusal that left the source as it was. `only` marks an
    `AROUND` repair for Relax without surroundings, which publishes the repair alone. Python Code Only repairs
    in `patch_operator.PatchOperation.plan_patch`.
    """
    reach: source_repair.Reach
    moved: dict[int,Vector] = field(default_factory=dict[int,Vector])
    unrepaired: RefusedInput | None = None
    data: MeshData | None = None
    only: bool = False


repair: ContextVar[Repair | None] = ContextVar('repair',default=None)


@dataclass(frozen=True, slots=True)
class PlanningSource:
    """The selection a fill was planned on and the constraints bound to it."""
    selected: Selection
    constraints: Constraints


def take_repair(filled: NativeFilled, selected: Selection, constraints: Constraints,
                deadline: float | None) -> PlanningSource:
    """Record the call's repair and return the repaired source the fill was planned on."""
    record = repair.get()
    if record is None:
        return PlanningSource(selected,constraints)
    record.unrepaired = None
    if filled.unrepaired is not None:
        try:
            with geometry.native_call('repairing intersecting source faces',
                                      refusal=boundary.native_refusal,reflection=constraints.refused):
                raise filled.unrepaired
        except RefusedInput as error:
            record.unrepaired = error
    record.moved = {p.vertex:Vector(p.point) for p in filled.repaired}
    record.only = bool(filled.repaired) and filled.route is None and filled.failure is None
    if not filled.repaired:
        return PlanningSource(selected,constraints)
    data = selected.data.updated(position_map(filled.repaired))
    record.data = data
    return PlanningSource(Selection(data),Constraints(data,constraints.maps,deadline))


def retained_finish(publication: Publication, status: ProjectionStatus,
                    request: dict[str,object]) -> dict[str,object]:
    """A retained fill's records and reported measurements, for finishing it again. The
    Rust helper measures its surface fit where it now stands."""
    reference = status.density_reference
    return {'request':request,'evidence':publication.native_evidence,
            'donors':[set(record.faces) for record in publication.records],
            'slots':[None if record.materials is None else list(record.materials)
                     for record in publication.records],
            'selected':list(publication.selected),
            'allowances':status.adapted_faces+status.preserved_faces,
            'density':(None if reference is None else
                       RetainedDensity(reference,status.density_counts,status.density_sizes))}


def report_finish(finish: NativeFinish, status: ProjectionStatus) -> None:
    """Report the Rust helper's finishing stage in the request's status."""
    if finish.relaxation is not None:
        status.relaxation_fraction = 0.
        status.relaxation_refusal = finish.relaxation
    status.unfolded = finish.unfolded
    status.record_surface(finish.surface)
    if finish.density_reference is not None:
        match = finish.density_match
        status.density_reference = DensityReference.from_native(finish.density_reference)
        status.density_match = None if match is None else PhysicalFit.from_native(match)


def finish_retained(publication: Publication, source: MeshData, status: ProjectionStatus,
                    request: dict[str,object], deadline: float | None
                    ) -> 'RetainedFinish':
    """Finish a retained fill whose surroundings stay as published, in one Rust call."""
    phase = publication.phase
    with geometry.native_call('finishing the retained fill',refusal=boundary.native_refusal):
        context,origin = phase.data.native_regions(deadline),source.native_regions(deadline)
        assert context is not None and origin is not None
        finish = context.finish_fill(origin,retained_finish(publication,status,request),
                                     remaining_seconds(deadline))
    if not finish.moved:
        return RetainedFinish(publication.clone(),finish)
    prepared = phase.data.updated(position_map(finish.moved))
    return RetainedFinish(publication.positioned(prepared.source.positions,data=prepared),finish)


@dataclass(frozen=True, slots=True)
class RetainedFinish:
    """A retained fill finished again, and the Rust helper's report of that finishing."""
    publication: Publication
    finish: NativeFinish


def native_fill(context: NativeRegionContext, request: dict[str,object],
                select_mode: SelectMode, maps: NativeSourceMaps, slots: Integers | None,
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
    `circle_operator.filled_circle`.
    """
    request: dict[str,object]
    take: Callable[[NativeCircled],None]


circle_fill: ContextVar[CircleFill | None] = ContextVar('circle_fill',default=None)


@dataclass
class PolygonFill:
    """A Polygon request whose fill runs in the Polygon's one Rust helper call.

    The call (`region_polygon.rs`) routes the outline through the selected corners, shapes
    its sides, repairs the exterior and fills the prepared phase on the surface it took
    along. `request` is the Polygon request (`polygon.polygon_request`) and `take`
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
        return Preparation.capture({p.vertex:Vector(p.point) for p in self.shape.positions()},
            set(integer_list(np.frombuffer(self.shape.faces_view(),dtype=np.int32))))


polygon_fill: ContextVar[PolygonFill | None] = ContextVar('polygon_fill',default=None)


def circle_resolution(context: NativeRegionContext, circle: CircleFill, request: dict[str,object],
                      select_mode: SelectMode, selected: Selection,
                      constraints: Constraints, slots: Integers | None,
                      browser: NativeDensityBrowser | None,
                      deadline: float | None) -> 'ResolvedFill':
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
    data = selected.data.bind_prepared(circled.prepared,engine,rebind=False)
    return ResolvedFill(circled.filled,PlanningSource(Selection(data),
            Constraints.from_owner(data,circled.prepared_maps,deadline)))


def polygon_resolution(context: NativeRegionContext, polygon: PolygonFill, request: dict[str,object],
                       select_mode: SelectMode, selected: Selection,
                       constraints: Constraints, slots: Integers | None,
                       browser: NativeDensityBrowser | None,
                       deadline: float | None) -> 'ResolvedFill':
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
    data = selected.data.bind_prepared(polygoned.prepared,engine,rebind=False)
    return ResolvedFill(polygoned.filled,PlanningSource(Selection(data),
            Constraints.from_owner(data,polygoned.prepared_maps,deadline)))


@dataclass(frozen=True, slots=True)
class ResolvedFill:
    """A Circle or Polygon call's fill and the prepared source it was planned on."""
    filled: NativeFilled
    source: PlanningSource


@dataclass(frozen=True, slots=True)
class Resolution:
    """The request's one Rust helper call: the route it resolved (None when it published
    only a repair), its fill and the source the fill was planned on."""
    route: Route | None
    filled: NativeFilled
    source: PlanningSource


def native_resolution(bm: BMesh, selected: Selection, request: plans.Request, constraints: Constraints,
                      preparation: Preparation | None, status: ProjectionStatus,
                      initial: dict[int,Vector], walk: density_policy.WalkOrigin | None,
                      deadline: float | None) -> Resolution:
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
            select_mode = SelectMode.of(modes)
            circle,polygon = circle_fill.get(),polygon_fill.get()
            resolved: ResolvedFill | None = None
            if circle is not None:
                resolved = circle_resolution(context,circle,planned,select_mode,selected,constraints,
                                             request.material_slots,browser,deadline)
            elif polygon is not None:
                resolved = polygon_resolution(context,polygon,planned,select_mode,selected,constraints,
                                              request.material_slots,browser,deadline)
            if resolved is not None:
                filled = resolved.filled
                selected,constraints = resolved.source.selected,resolved.source.constraints
            else:
                filled = native_fill(context,planned,select_mode,constraints.native_maps(),
                                     request.material_slots,browser,remaining_seconds(deadline))
            if changes is not None:
                changes.unconstrained = filled.unconstrained
        source = take_repair(filled,selected,constraints,deadline)
        if filled.shaped_source is not None:
            data = source.selected.data.bind_prepared(filled.shaped_source,engine)
            source = PlanningSource(Selection(data),Constraints(data,constraints.maps,deadline))
        if filled.route is None:
            if filled.failure is None:
                return Resolution(None,filled,source)  # The repair alone (`Repair.only`).
            raise filled.failure
    return Resolution(native_route(filled.route,request,status),filled,source)


def engine_rebuild(bm: BMesh, selected: Selection, request: plans.Request, constraints: Constraints,
                   preparation: Preparation | None, status: ProjectionStatus,
                   capture_base: Callable[[BasePatch],None] | None,
                   donor_source: recovery.MeshState | None, initial: dict[int,Vector],
                   walk: density_policy.WalkOrigin | None, deadline: float | None
                   ) -> Planned:
    """Plan a request in one Rust helper call, then report and publish its outcome.

    The call resolves the route and runs the stage it resolves to (`region_fill.rs`):
    the band fill or Density step, the band or region relaxation, or the disk fill.
    """
    resolution = native_resolution(bm,selected,request,constraints,preparation,
                                   status,initial,walk,deadline)
    route,filled = resolution.route,resolution.filled
    selected,constraints = resolution.source.selected,resolution.source.constraints
    if route is None:
        return Planned(Replacement.coordinate_plan(
            bm,{p.vertex:Vector(p.point) for p in filled.repaired}),1)
    request = route.request
    # A Flat or Dome goal moved the source it was planned on. Relaxed vertices start there, and
    # attributes come from where the goal put their faces.
    initial = {**initial,**{p.vertex:Vector(p.point) for p in filled.shaped}}
    if filled.density is not None:
        searched = filled.density
        status.density_factor = searched.target
        status.density_unit_area = searched.unit_area
        status.density_scale = searched.scale
        if walk is not None:
            walk = density_policy.WalkOrigin(searched.target,walk.direction)
    def with_finish(published: Planned) -> Planned:
        published.plan.finish = filled.finish
        return published
    if route.kind == 'BAND':
        bands = route.bands
        if request.mode == 'RELAX':
            relaxed = band_layout.relaxed_band(
                lambda: stage_result(filled,filled.band_relaxation),status,constraints)
            result = relaxed.region
            try:
                return Planned(publish_relaxed(bm,selected,result.faces,result.coordinates,
                                               relaxed.surroundings,initial,preparation,status,deadline),1)
            finally:
                result.free()
        if status.density_factor is not None:
            status.set_density_images(len(bands[0].faces),[len(band.faces) for band in bands])
        try:
            return with_finish(engine_band(bm,selected,bands,status,capture_base,request,donor_source,
                                        walk,initial,filled))
        except geometry.CircleRetry as error:
            if geometry.Reason.SEAM_CROSSING in error.reasons:
                plans.advise_seam(error)
            raise
    regions = route.regions
    if route.kind == 'ROUTED':
        # A face-stepped outline: its regions follow existing edges, not the selection.
        # The Rust helper also refuses a relaxation that folds an original polygon.
        return Planned(engine_relax(bm,Selection(selected.data),regions,initial,constraints,deadline,status,
                                    None,filled,routed=True),len(regions))
    if route.kind == 'RELAX':
        polygon = polygon_fill.get()
        if preparation is None and polygon is not None:
            preparation = polygon.preparation()
        return Planned(engine_relax(bm,selected,regions,initial,constraints,deadline,status,
                                    preparation,filled),route.count)
    return with_finish(engine_disk(bm,selected,request,status,capture_base,donor_source,walk,filled,
                                deadline,initial))

def stage_result[T](filled: NativeFilled, result: T | None) -> T:
    """Raise a stage failure inside its caller's native error translation."""
    if filled.failure is not None:
        raise filled.failure
    if result is None:
        raise ValueError('The Rust helper returned no result for the resolved fill route')
    return result


def engine_band(bm: BMesh, selected: Selection, bands: tuple[Band,...], status: ProjectionStatus,
                capture_base: Callable[[BasePatch],None] | None, request: plans.Request,
                donor_source: recovery.MeshState | None, walk: density_policy.WalkOrigin | None,
                initial: dict[int,Vector], filled: NativeFilled) -> Planned:
    """Publish a two-rim strip and its mirrored copies filled by the request's one Rust call.

    The Rust helper plans the strip (with Concentric collar rows, or, when the bands carry
    several of the request's material slots, joining their material domains after checking
    that the reflected bands match), refuses one that
    crosses itself, reflects it onto the mirrored bands and relaxes the surroundings
    (`region_fill.rs`). With `walk` (a density station and direction) it also walks the
    density intervals and returns the fill of the stop it settles on. `filled` holds
    that result or the stage's failure. `initial` holds rim positions prepared as
    explicit coordinates; the fill is planned from them and its attribute donors follow them.
    """
    engine = current_engine()
    assert engine is not None
    rings = bands[0].rims
    rim = tuple(v for ring in rings for v in ring)
    visible = status
    if walk is None:
        factor = status.density_factor
        with geometry.native_call('filling the band', refusal=boundary.native_refusal):
            band = stage_result(filled,filled.band_fill)
        limited = band.limited
    else:
        with geometry.native_call('searching for another usable density', refusal=boundary.native_refusal):
            step = stage_result(filled,filled.band_browsed)
        if step.bounded:
            raise density_policy.ReachedKnownStation
        if step.chosen is None:
            raise NoStop.of(step)
        factor,band = step.chosen.target,step.chosen.fill
        limited = step.limited or band.limited
        # The stop is reported as a direct request for its target.
        status = status.snapshot()
        status.density_factor,status.scan = factor,Scan.EXACT
        saved,origin = capture_base,walk
        def keep(base: BasePatch) -> None:
            base.status.density_factor,base.status.scan = origin.station,origin.direction
            assert saved is not None
            saved(base)
        capture_base = None if saved is None else keep
    status.search_limited |= limited
    status.record_surface(band.surface)
    phase = splice.bind_native(selected.data,band.composition,engine)
    moved,rows,sizes = band.moved,band.records,band.sizes
    final = replace(phase,data=phase.data.updated(position_map(moved))) if moved else phase
    report_origins(engine,record_layouts(rows))
    records = engine_records(rows)
    fitted_rows,materials = band.choices.rows,band.choices.slots
    if fitted_rows is not None:
        status.fitted_loops = fitted_rows-1
    if materials is not None:
        # Every band copy carries the face slots of the joined material domains.
        for record in records:
            record.materials = tuple(materials)
    finished = DiskGeometry(bm,selected.data,final,phase.data,records,tuple(row.selected for row in rows),
        None if donor_source is None else donor_source.clone(),request.tangent(),initial or {})
    try:
        if factor is None:
            if request.mode=='ADAPTIVE':
                status.coarse_used.append(band.choices.spacing)
        else:
            assert sizes is not None
            status.density_sizes += (SizeChange.from_native(sizes),)
            original = sum(len(record.faces) for record in records)
            status.density_counts = (FaceCounts(original,sum(map(len,phase.created_faces))),)
            # Annular Euler characteristic is zero: one more face per annulus than the disk
            # bound, plus one for odd total rim parity.
            status.density_minimum += (sum(len(record.ring)//2-1 for record in records)
                                       + (len(rings)-1+len(rim)%2)*len(records))
        status.triangles = sum(record.layout.triangle_count for record in records
                               if record.layout is not None)
    except BaseException:
        finished.free()
        raise
    found = finished.publish(status,capture_base)
    if walk is not None:
        status.density_factor,status.scan = walk.station,walk.direction
        visible.restore(status)
    return found


def engine_relax(bm: BMesh, selected: Selection, regions: tuple[SourceRegion,...],
                 initial: dict[int,Vector], constraints: Constraints, deadline: float | None,
                 status: ProjectionStatus, preparation: Preparation | None,
                 filled: NativeFilled, *, routed: bool = False) -> Replacement:
    """Publish regions the request's one Rust call relaxed inside their fixed rims, then
    their surroundings.

    `filled` holds that result or the interior's refusal, which, when the
    relaxation could not untangle the surface, names the faces that already intersect. A
    refusal of the surroundings comes back beside the result, so each stage keeps its own
    report.
    """
    try:
        relaxation = stage_result(filled,filled.regions_relaxation)
    except TimeoutError as error:
        raise geometry.CalculationLimit('relaxing the face-stepped patches' if routed else
                                        'relaxing the patch regions') from error
    except ValueError as error:
        plans.relaxation_failure(error,constraints,status,len(regions))
    completed = relaxation.relaxed
    status.conformed += completed.conformed
    faces = tuple(sorted({f for region in regions for f in region.faces}))
    return publish_relaxed(bm,selected,faces,position_map(completed.positions()),
                           band_layout.Surroundings.of(relaxation),initial,preparation,status,
                           deadline)


def publish_relaxed(bm: BMesh, selected: Selection, faces: tuple[int,...],
                    relaxed: dict[int,tuple[float,float,float]], surroundings: band_layout.Surroundings,
                    initial: dict[int,Vector], preparation: Preparation | None,
                    status: ProjectionStatus, deadline: float | None) -> Replacement:
    """The coordinate plan of faces relaxed in place, after their surroundings' own report."""
    if surroundings.refusal is not None:
        with geometry.native_call('relaxing the surroundings', refusal=boundary.native_refusal):
            raise surroundings.refusal
    if surroundings.failure is not None:
        raise symmetry.projection_error(surroundings.failure)
    geometry.check_deadline(deadline,'finishing the patches')
    return in_place_plan(bm,selected,faces,preparation,status,deadline,initial,
        {v:Vector(p) for v,p in relaxed.items()},
        {p.vertex:Vector(p.point) for p in surroundings.moved})


def in_place_plan(bm: BMesh, selected: Selection, faces: tuple[int,...], preparation: Preparation | None,
                  status: ProjectionStatus, deadline: float | None, *moves: dict[int,Vector]) -> Replacement:
    """Faces that keep their topology, at the prepared positions overlaid by each of moves."""
    # Python Code Only planned from the prepared positions, and passes them in `moves`.
    coordinates = (preparation.plan().vectors() if preparation is not None
                   and using_native() else {})
    for layer in moves:
        coordinates.update(layer)
    if not using_native():
        crossings.refuse(selected.data,coordinates,set(),deadline)
    status.triangles = sum(len(selected.data.corners(f))==3 for f in faces)
    flags = selected.data.source.flags
    return Replacement.coordinate_plan(bm,coordinates,faces=faces,
        selection=None if preparation is None else SelectionFlags.of(flags))


@dataclass(frozen=True, slots=True)
class Absorbed:
    """The faces regions took in that the user had not selected, of all the faces they
    select (native `region_disk::Absorbed`)."""
    taken: int
    selected: int


def absorbed_faces(selected: Selection, images: list[input_regions.Image]) -> Absorbed | None:
    """Unselected faces the regions take in, with the region size, when only some are."""
    faces={f for image in images if image.selected for f in image.faces}
    chosen=selected.data.source.flags['.select_poly']
    absorbed=sum(not chosen.item(f) for f in faces)
    return Absorbed(absorbed,len(faces)) if 0<absorbed<len(faces) else None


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
                  maps: Maps,deadline: float | None,status: ProjectionStatus,
                  capture_base: Callable[[BasePatch],None] | None,request: plans.Request,
                  donor_source: recovery.MeshState | None,preparation: Preparation | None,
                  constraints: Constraints,initial: dict[int,Vector],mixed_materials: bool,
                  *, comparison_scope: set[int] | None = None) -> Planned:
    absorbed=absorbed_faces(selected,images)
    if absorbed is not None:
        # Planning below sees every region face as selected, so record here which were not.
        status.included_faces,status.repair_faces=absorbed.taken,absorbed.selected
    reselected=whole_regions(selected,images)
    if reselected is not selected:
        selected=reselected
        constraints=Constraints(selected.data,maps,deadline)
    return generate_disk(bm,selected,images,maps,deadline,status,capture_base,request,donor_source,
                         preparation,constraints,initial,mixed_materials,comparison_scope=comparison_scope)


def measure_retained(publication: Publication, source: MeshData, status: ProjectionStatus) -> None:
    """Measure a retained fill where it now stands. Relaxing the surroundings again can
    have moved the rim since any earlier measurement."""
    status.surface_fit = fit_excess(source,publication.records,publication.phase,None)


def record_publication_costs(publication: Publication, source: MeshData, status: ProjectionStatus) -> bool:
    """Give publication the costs the search charged the fill: its surface gap, its distance
    from the Density target and its border changes (native `region_finish::Finish`). Returns
    whether the fill still folds."""
    if status.surface_fit is NoFit.UNMEASURED:
        # Publication work, which the search deadline does not limit.
        measure_retained(publication,source,status)
    gap = status.source_gap
    counts=total_counts(status.density_counts)
    reference=status.density_reference
    counted=reference is not None and counts.original and counts.made
    publication.fit=PublicationFit(gap,fit_order(status).excess,
        fill_score.Request.density(counts.original*reference.target/reference.scale) if reference is not None and counted
        else fill_score.Request(),
        counts.made if counted else None,status.adapted_faces+status.preserved_faces,candidate_audit.Parameters(
        batch_surface_rows.surface_tolerance.get(),fill_score.surface_fit_weight.get(),None))
    return not status.known_unfolded


def publication_quality(publication: Publication, measured: quality.ResultQuality, gap: float | None,
                        fit: PublicationFit) -> quality.ResultQuality:
    """The quality with the finished fill's score, recorded as its publication review."""
    data=publication.phase.data
    faces=tuple(f for rows in publication.phase.created_faces for f in rows)
    placed=crossings.layout(data.source.positions,[tuple(integer_list(data.corners(f))) for f in faces])
    measures=measured.measures(fill_score.Fit(fit.excess),gap,fit.allowances)
    if fit.made is not None:
        measures=replace(measures,faces=fit.made)
    with batch_surface_rows.surface_fit(fit.parameters.target,fit.parameters.weight):
        rank=fill_score.Rank.measured(fit.request,measures,fit.parameters.target)
    score=rank.score()
    publication.evidence=candidate_audit.assess('publication review',0,placed.points,placed.faces,score.parameters,
        (*score.terms,*candidate_audit.terms(exits=measured.exits,considered=measured.considered,
                                             helical=measured.helical,poles=measured.poles)),
        candidate_audit.Key.of(total=rank.cost),evidence_parents(publication.evidence,publication.records))
    return replace(measured,score=rank.cost,excess=fit.excess)


def fold_refusal(vertices: Collection[int], publication: Publication, unfolded: int) -> RefusedInput:
    """The fold refusal of a finished fill, after recording its publication review: the
    vertices its repair moved (`unfolded`) and those the remaining fold is reported at
    (native `Finish::record`)."""
    data=publication.phase.data
    faces=tuple(f for rows in publication.phase.created_faces for f in rows)
    placed=crossings.layout(data.source.positions,[tuple(integer_list(data.corners(f))) for f in faces])
    parameters=candidate_audit.Parameters(batch_surface_rows.surface_tolerance.get(),
                                          fill_score.surface_fit_weight.get(),None)
    publication.evidence=candidate_audit.assess('publication review',0,placed.points,placed.faces,
        parameters,candidate_audit.terms(unfolded=unfolded,fold_vertices=len(vertices)),
        candidate_audit.Key.of(refused=1.,not_improved=0.),
        evidence_parents(publication.evidence,publication.records))
    return batch_face_checks.folded_refusal(vertices)


type FillTrial = Callable[[float | None,Callable[[BasePatch],None] | None],Planned]


def band_partners(phase: splice.Phase, axes: Iterable[int], rim: Sequence[int], indices: dict[int,int],
                  layout: Patch, deadline: float | None) -> disk_partners.Maps:
    """Every vertex's partner in a composed band, from the captured pairs of its source rims
    extended through its faces. `indices` numbers the vertices from 0, the `rim` first."""
    source_maps = axis_maps(phase.band_maps)
    def image(v: int, axis: int) -> int:
        original = phase.originals.image(v)
        other = source_maps[axis].get(original)
        if other is UNPAIRED:
            raise symmetry.MissingSourceMirror(original,axis)
        return indices[phase.vertex_rows.image(other)]
    mirrors = tuple(band_layout.RimMirror(1<<axis,tuple(image(v,axis) for v in rim)) for axis in axes)
    return band_layout.layout_maps(mirrors,layout,deadline)


def composed_partners(phase: splice.Phase, faces: Sequence[int],
                      deadline: float | None) -> tuple[dict[int,int],...]:
    """The partner of every vertex of a composed band's filled faces under each mirror axis."""
    polygons = [tuple(integer_list(phase.data.corners(f))) for f in faces]
    order = sorted({v for poly in polygons for v in poly},key=lambda v: (phase.originals.get(v) is CREATED,v))
    rim = [v for v in order if phase.originals.get(v) is not CREATED]
    indices = {v:i for i,v in enumerate(order)}
    layout = Patch(len(rim),tuple((p.x,p.y,p.z) for v in order for p in (phase.data.point(v),)),
                   tuple(tuple(indices[v] for v in poly) for poly in polygons))
    found = band_partners(phase,[entry.axis for entry in phase.band_maps],rim,indices,layout,deadline)
    return tuple({v:order[row[i]] for v,i in indices.items()} for row in found)

@dataclass(frozen=True)
class ComposedLayout:
    """A composed fill as one local layout (native `region_finish::Composed`): its rim first,
    then the other vertices that stay fixed (material seams), then the free interior. The
    layout's boundary counts the fixed vertices. `records` holds each record's faces as
    indices into the layout's faces; `partners` the mirror pairs captured for a composed band."""
    order: list[int]
    indices: dict[int,int]
    layout: Patch
    records: tuple[tuple[int,...],...]
    partners: disk_partners.Maps | None


def composed_layout(publication: Publication, status: ProjectionStatus,
                    deadline: float | None) -> ComposedLayout:
    phase=publication.phase
    data=phase.data
    faces=tuple(f for rows in phase.created_faces for f in rows)
    polygons=tuple(tuple(integer_list(data.corners(f))) for f in faces)
    vertices={v for poly in polygons for v in poly}
    added={v for rows in phase.created_vertices for v in rows}
    rim=vertices-added
    fixed=set(rim)
    records: list[tuple[int,...]]=[]
    start=0
    for record,rows in zip(publication.records,phase.created_faces,strict=True):
        records.append(tuple(range(start,start+len(rows))))
        start+=len(rows)
        if record.materials is not None and len(set(record.materials))>1:
            local=Patch(0,(),tuple(tuple(integer_list(data.corners(f))) for f in rows))
            fixed.update(material_contest.material_seam_vertices(local,record.materials))
    order=sorted(rim)+sorted(fixed-rim)+sorted(vertices-fixed)
    indices={v:i for i,v in enumerate(order)}
    layout=Patch(len(fixed),tuple((p.x,p.y,p.z) for v in order for p in (data.point(v),)),
                 tuple(tuple(indices[v] for v in poly) for poly in polygons))
    partners = None
    if phase.band_maps:
        partners = band_partners(phase,status.seam_axes,order[:len(rim)],indices,layout,deadline)
    return ComposedLayout(order,indices,layout,tuple(records),partners)


def unfold_publication(publication: Publication, source: MeshData, status: ProjectionStatus
                       ) -> Publication | None:
    """Remove sharp folds from a finished Original Surface fill without changing its faces
    (native `region_finish::unfold`).

    `surface_folds.unfold` moves the vertices. Returns the repaired publication with its fit
    recorded in `status`, or None when that fails, a crossing with an unselected face gets
    worse or the fill still folds.
    Publication work: no search deadline applies, and the rounds bound it.
    """
    phase=publication.phase
    data=phase.data
    try:
        composed=composed_layout(publication,status,None)
    except symmetry.MissingSourceMirror:
        return None
    layout,fixed=composed.layout,composed.layout.boundary
    masks=tuple(1<<axis for axis in status.seam_axes)
    if not masks:
        maps: disk_partners.Maps=()
    elif composed.partners is not None:
        maps=composed.partners
    else:
        found=reflection_maps(layout,masks,MIRROR_DISTANCE)
        if found is None:
            found=reflection_maps(layout,masks,0.)
        if found is None:
            return None
        maps=found
    repaired=surface_folds.unfold([Vector(p) for p in layout.points],fixed,
        [surface_folds.GuidedFaces(guide,tuple(layout.faces[f] for f in rows))
         for guide,rows in zip(fold_guides(publication,source),composed.records,strict=True)],masks,maps,None)
    if repaired is None or repaired.folded or not all(
            batch_face_checks.valid_polygon([repaired.points[v] for v in face]) for face in layout.faces):
        return None
    points=repaired.points
    changed={composed.order[i]:(p.x,p.y,p.z) for i,p in enumerate(points)
             if i>=fixed and (p.x,p.y,p.z)!=tuple(layout.points[i])}
    prepared=data.updated(changed)
    active=set(f for rows in phase.created_faces for f in rows)
    if source_repair.worsened(source_repair.exterior_contacts(data,active,None),
                              source_repair.exterior_contacts(prepared,active,None)):
        return None
    fit=fit_excess(source,publication.records,replace(phase,data=prepared),None)
    if fit.folded:
        return None
    status.surface_fit=fit
    status.unfolded=len(changed)
    return publication.positioned(prepared.source.positions,data=prepared)


def settle_folds(publication: Publication, source: MeshData, status: ProjectionStatus) -> Publication:
    """Python Code Only's fold stage of a finished fill (native `region_finish::finish`): record
    its costs, repair a remaining fold, and refuse a fill that still folds unless Whatever Works
    accepts it. A repaired fill
    replaces `publication`, which is freed; on a refusal it stays the caller's to free."""
    if not record_publication_costs(publication,source,status):
        return publication
    unfolded=unfold_publication(publication,source,status)
    if unfolded is None:
        if allow_folds.get():
            return publication
        raise fold_refusal(fold_sources(publication,source,status),publication,0)
    publication.free()
    _=record_publication_costs(unfolded,source,status)
    return unfolded


def fold_sources(publication: Publication, source: MeshData, status: ProjectionStatus) -> set[int]:
    """The source vertices that locate the folds of a refused fill: a folded corner that is an
    existing vertex, otherwise the nearest fixed (rim or seam) vertex (native
    `region_finish::fold_sources`). A refused fill is not published, so its created vertices
    cannot be shown."""
    phase=publication.phase
    try:
        composed=composed_layout(publication,status,None)
    except symmetry.MissingSourceMirror:
        return set()
    layout,fixed=composed.layout,composed.layout.boundary
    found: set[int]=set()
    for surface,faces in zip(fold_guides(publication,source),
                             (tuple(layout.faces[f] for f in rows) for rows in composed.records),strict=True):
        if surface is None:
            continue
        for v in surface_folds.fold_corners(Patch(0,layout.points,faces),surface,None):
            nearest=nearest_fixed(layout.points,fixed,v,
                                  lambda i: phase.originals.get(composed.order[i]) is not CREATED)
            if nearest is not None and (old:=phase.originals.get(composed.order[nearest])) is not CREATED:
                found.add(old)
    return found


def nearest_fixed(points: Sequence[Sequence[float]] | Sequence[Vector], fixed: int, v: int,
                  has_source: Callable[[int],bool]) -> int | None:
    """The fixed point (one of the first `fixed`) nearest corner `v` that has a source vertex:
    `v` itself when it is fixed and has one (native `region_finish::nearest_fixed`)."""
    point=Vector(points[v])
    return min((i for i in range(fixed) if has_source(i)),
               key=lambda i: (Vector(points[i])-point).length,default=None)


def fold_guides(publication: Publication, source: MeshData) -> list[Surface | None]:
    """Each record's fold guide on its own source faces (native `region_finish::fold_guides`)."""
    guides: list[Surface | None]=[]
    for record,rows in zip(publication.records,publication.phase.created_faces,strict=True):
        if not record.faces or len(rows)==0:
            guides.append(None)
            continue
        corners={f: integer_list(source.corners(f)) for f in record.faces}
        guides.append(batch_surface_rows.triangle_source(source,corners,
            sorted({v for face in corners.values() for v in face})))
    return guides


def smooth_publication(publication: Publication, source: MeshData, status: ProjectionStatus) -> Publication:
    """Smooth the composed fill with its actual rim and material interfaces fixed (native
    `region_finish::smooth`).

    Where smoothing would worsen a crossing with an unselected face, fold a fill that did not
    fold, or exceed the Surface Fit Target by more than the fill did, the vertices responsible
    keep their places and the rest are smoothed again. Publication work: no search deadline
    applies.
    """
    phase=publication.phase
    data=phase.data
    composed=composed_layout(publication,status,None)
    order,indices,layout,partners=composed.order,composed.indices,composed.layout,composed.partners
    fixed=layout.boundary
    faces=tuple(f for rows in phase.created_faces for f in rows)
    donors=tuple(sorted({f for record in publication.records for f in record.faces}))
    masks=tuple(1<<axis for axis in status.seam_axes)
    active=set(faces)
    fitted=bool(donors)
    pinned: set[int]=set()
    allowed: float | None=None  # How far the original fill misses the target, once needed.
    while True:
        held=tuple(sorted(pinned))
        relaxed=(physical_relax.on_source(layout,source,donors,None,masks,held,partners=partners)
                 if fitted else physical_relax.smooth(layout,masks,None,held,partners=partners))
        prepared=data.updated(dict(zip(order[fixed:],relaxed.points[fixed:],strict=True)))
        after=source_repair.exterior_contacts(prepared,active,None)
        crossed=(source_repair.worsened(source_repair.exterior_contacts(data,active,None),after)
                 if after else set[int]())
        prior=len(pinned)
        def farthest(corners: Iterable[int]) -> set[int]:
            """The free vertex of `corners` that smoothing moved farthest, if one moved."""
            moving={i: (Vector(layout.points[i])-Vector(relaxed.points[i])).length for i in corners
                    if i>=fixed and i not in pinned and relaxed.points[i]!=layout.points[i]}
            return {max(reversed(moving),key=moving.__getitem__)} if moving else set()
        if crossed:
            for f in sorted(crossed):
                pinned|=farthest(indices[v] for v in integer_list(data.corners(f)))
            if len(pinned)==prior or len(pinned)+fixed==len(order):
                raise geometry.CircleRetry('The retained fill would worsen a crossing with an unselected face.')
            continue
        if not fitted:
            break
        smoothed=fit_excess(source,publication.records,replace(phase,data=prepared),None)
        if smoothed.folded or smoothed.gap>smoothed.target:
            if allowed is None:
                allowed=max(0.,fit_excess(source,publication.records,phase,None).excess())
            if smoothed.excess()>allowed:
                misplaced: set[int]=set()
                for guide,rows in zip(fold_guides(publication,source),composed.records,strict=True):
                    if guide is None:
                        continue
                    part=Patch(0,relaxed.points,tuple(layout.faces[f] for f in rows))
                    if smoothed.folded:
                        misplaced|={i for i in surface_folds.fold_corners(part,guide,None)
                                    if i>=fixed and relaxed.points[i]!=layout.points[i]}
                    target=batch_surface_rows.surface_tolerance.get()*sqrt(guide.area/len(rows))
                    for f in gap_faces(part,guide,target+allowed):
                        misplaced|=farthest(part.faces[f])
                pinned|=misplaced
                if len(pinned)==prior or len(pinned)+fixed==len(order):
                    raise geometry.CircleRetry('The smoothed fill would fold where the surface is smooth.'
                        if smoothed.folded else 'The smoothed fill would exceed the Surface Fit Target.')
                continue
        status.surface_fit=smoothed
        break
    return publication.positioned(prepared.source.positions,data=prepared)


def polish(publication: Publication, source: MeshData, status: ProjectionStatus) -> Publication:
    """Relax Interior on a fill Python Code Only publishes: `publication` smoothed, or as it
    was, with the reason in `status`, when no vertex can move. It follows `settle_folds`, so the
    option never decides whether a fill is published."""
    gap=status.source_gap
    try:
        relaxed=smooth_publication(publication,source,status)
    except geometry.CircleRetry as error:
        status.relaxation_fraction=0.
        status.relaxation_refusal=str(error)
        return publication
    relaxed.searched,relaxed.fit=Searched(publication.phase.data,gap),publication.fit
    publication.free()
    return relaxed


@dataclass(frozen=True, slots=True)
class Sweep:
    """The rim positions of a boundary sweep, with its audit record when its fit was checked."""
    positions: dict[int,Vector]
    evidence: candidate_audit.Candidate | None


def boundary_positions(scope: border.Border, phase: splice.Phase, source: MeshData | None,
                       records: tuple[Region,...], tangent: bool,
                       deadline: float | None) -> Sweep:
    """The longest projected sweep that keeps the fill within the Surface Fit Target. Shorter
    sweeps start again at the same rim."""
    if source is None:
        return Sweep(scope.plan(deadline,tangent),None)
    original=border.OriginalSource(source,phase.originals) if tangent else None
    passes=sweep_passes(tangent)
    faces=tuple(f for rows in phase.created_faces for f in rows)
    parents=tuple(p.evidence for record in records if (p:=record.layout) is not None)
    while passes:
        positions=scope.plan(deadline,tangent,original=original,passes=passes)
        if not positions:
            break
        moved=phase.data.updated({v:(p.x,p.y,p.z) for v,p in positions.items()})
        fit=fit_excess(source,records,replace(phase,data=moved),deadline)
        if not fit.folded and fit.gap<=fit.target:
            measured=quality.measure_plan(moved,moved.source.positions,faces)
            score=fill_score.Rank.measured(fill_score.Request(),
                measured.measures(fill_score.Fit(),fit.source_gap),
                batch_surface_rows.surface_tolerance.get()).score()
            placed=crossings.layout(moved.source.positions,
                [tuple(integer_list(moved.corners(f))) for f in faces])
            return Sweep(positions,candidate_audit.assess('boundary sweep',0,placed.points,placed.faces,
                score.parameters,score.terms+candidate_audit.terms(passes=passes),score.key,parents))
        passes//=2
    return Sweep({},None)


def relax_base(base: BasePatch, layers: int, move_boundary: bool, deadline: float | None,
               *,
               constraints: Constraints | None = None) -> Planned:
    """Recompute only surroundings from the same completed fill."""
    publication = base.publication
    if publication is None:
        raise ValueError('The retained fill has no owned publication plan')
    settings = finishing.get()
    # The Rust helper finishes the fill again from the mesh it was composed from.
    fill_source = None if constraints is None else base.fill_source or constraints.data
    if layers==0 and not move_boundary:
        if settings is not None and fill_source is not None:
            retained = finish_retained(publication,fill_source,base.status,
                                       settings.request,deadline)
            plan = Replacement.topology_plan(None,retained.publication)
            plan.finish = retained.finish
            return Planned(plan,base.count)
        if fill_source is not None:
            measure_retained(publication,fill_source,base.status)
        return Planned(Replacement.topology_plan(None,publication.clone()),base.count)
    if constraints is not None:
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
                    return symmetry.projection_error(projection)
                return boundary.native_refusal(error)
            with geometry.native_call('relaxing the retained fill',refusal=refusal):
                finished = current.refinish_fill(source,layers,move_boundary,constraints.native_maps(),
                    base.tangent_surroundings,remaining_seconds(deadline),
                    None if settings is None else retained_finish(publication,base.status,
                                                                  settings.request))
            if finished is not None:
                prepared = phase.data.updated(position_map(finished.moved))
                plan = Replacement.topology_plan(None,
                    publication.positioned(prepared.source.positions,data=prepared))
                plan.finish = finished.finish
                return Planned(plan,base.count)
            raise ValueError('The retained fill does not belong to the source it was composed on')
    phase = publication.phase
    data = phase.data
    maps = () if constraints is None else constraints.maps
    scope = border.capture(data,base.faces,layers,move_boundary,deadline,
        tuple(entry.axis for entry in maps),border.Correspondence(maps,phase.originals,
            None if constraints is None else constraints.source_owner()))
    fit_source=fill_source if move_boundary else None
    chosen=boundary_positions(scope,phase,fit_source,publication.records,base.tangent_surroundings,deadline)
    positions,sweep=chosen.positions,chosen.evidence
    prepared = data.updated({row:(point.x,point.y,point.z) for row,point in positions.items()})
    if positions and constraints is not None:
        after = source_repair.exterior_contacts(prepared,set(base.faces),deadline)
        if after:
            replaced = {f for record in publication.records for f in record.faces}
            before = source_repair.source_contacts(constraints.data,replaced,deadline)
            if source_repair.worsened(before,after,phase.face_rows.image):
                raise geometry.CircleRetry('The retained fill would worsen a crossing with an unselected face.')
    publication = publication.positioned(prepared.source.positions,data=prepared)
    if sweep is not None:
        publication.evidence=sweep
    if fill_source is not None:
        measure_retained(publication,fill_source,base.status)
    return Planned(Replacement.topology_plan(None, publication), base.count)


NO_LAYOUT = 'No tested layout passed its checks. '


def refused_layouts(error: BaseException) -> str:
    """A refusal's text without the heading of one that lists several layouts' reasons."""
    kinds = (error.reasons if isinstance(error,geometry.CircleRetry) else
             geometry.Reason(failure_details(error).reasons))
    text = str(error)
    return text.removeprefix(NO_LAYOUT) if geometry.Reason.LISTS_LAYOUTS in kinds else text


def generate_disk(bm: BMesh, selected: Selection,
                  images: list[input_regions.Image], maps: Maps,
                  deadline: float | None, status: ProjectionStatus,
                  capture_base: Callable[[BasePatch],None] | None, request: plans.Request,
                  donor_source: recovery.MeshState | None, preparation: Preparation | None,
                  constraints: Constraints, initial: dict[int,Vector], mixed_materials: bool,
                  *, comparison_scope: set[int] | None = None
                  ) -> Planned:
    mode,allow_tris=request.mode,request.allow_tris
    ring,region=images[0].ring,images[0].faces
    masks=tuple(image.mask for image in images if image.mask and set(image.ring)==set(ring))
    # Refusals of the layouts compared below. Surface rows refused here are not rebuilt
    # from the same inputs at the end of this function.
    row_error: geometry.CircleRetry | None=None
    met: list[geometry.CircleRetry]=[]
    def single_disk() -> Planned:
        """The one fill of a request with nothing to compare, measured as a compared fill is."""
        fill=build_disk(bm,selected,request,images,deadline,status,donor_source,preparation,
                        constraints,initial)
        _=measure_fit(fill,status,deadline)
        return fill.publish(status,capture_base)
    try_finer = (mode=='ADAPTIVE' and status.density_factor is None
                 and row_spacing(status.coarseness)>1 and not fill_refinement.first_only.get()
                 and len(ring)>4)
    automatic = (mode=='ADAPTIVE' and status.density_factor is None
                 and isinstance(status.coarseness,Automatic))
    if status.density_factor is not None and len(ring)%2:
        if request.odd_density(status,len(ring)):
            saved=status.snapshot()
            try:
                return single_disk()
            except geometry.CircleRetry as error:
                row_error=error
                status.restore(saved)
        else:
            row_error=geometry.CircleRetry(geometry.odd_density_message(len(ring)))
        met.append(row_error)
    elif (mode in ('ADAPTIVE','GRID') and region
            and (not mixed_materials or try_finer or automatic)
            and all(selected.data.source.flags['.select_poly'].item(f) for f in region)):
        saved=status.snapshot()
        best: DiskGeometry | None=None
        best_quality: quality.ResultQuality | None=None
        best_status: ProjectionStatus=saved
        best_rank: candidate_audit.Key | None=None
        has_progress=False
        def progresses(state: ProjectionStatus) -> bool:
            factor=state.density_factor
            if factor is None or factor==1.:
                return True
            counts=total_counts(state.density_counts)
            target=factor*counts.original
            return abs(counts.made-target)<abs(counts.original-target)
        common = (comparison_range(selected.data,images,deadline)
                  if comparison_scope is None else comparison_scope)
        stop=deadline
        # Auto fits its own request and every coarser level, and keeps the one meeting the
        # Surface Fit Target with the best result quality, ties going to the finer level, as
        # the engine does. Levels run in turn here, so its own request goes first: many coarser
        # levels could otherwise use up the time it needs. An odd rim with Allow Tris fills
        # the same layout at every level.
        compared=automatic and len(ring)>4 and not (allow_tris and len(ring)%2)
        requested=saved.coarseness
        levels=(requested,*alternatives(requested,len(ring))[:-1]) if compared else (requested,)
        best_spacing=0
        pending=deque(CoarseTrial(level,False) for level in levels)
        untried=len(pending)
        try:
            while pending:
                trial=pending.popleft()
                coarseness,retry=trial.coarseness,trial.retry
                if (not compared and coarseness!=requested and best is not None
                        and fit_clean(best_status)):
                    break
                if not retry:
                    untried-=1
                if retry and has_progress:
                    best_status.search_limited=True
                    continue
                now=monotonic()
                capped=not retry and not has_progress and untried>0 and stop is not None
                share=2 if compared and coarseness==requested else untried+2
                attempt: float | None = now+max(0.,stop-now)/share if capped and stop is not None else stop
                if has_progress and best_quality is not None:
                    # The fallback compares families sequentially. Give each remaining
                    # family its own comparison window inside the request deadline.
                    until=now+fill_refinement.window_seconds(best_quality.worst_cell)
                    attempt=until if deadline is None else min(deadline,until)
                status.restore(saved)
                status.coarseness=coarseness
                candidate: DiskGeometry | None = None
                try:
                    candidate=build_disk(bm,selected,
                        replace(request,level_compared=coarseness!=requested) if compared else request,
                        images,attempt,status,donor_source,preparation,constraints,initial)
                    status.coarseness=requested
                    status.coarse_fallback |= coarseness!=requested and not compared
                    made_count=0
                    uneven_spacing=False
                    factor=status.density_factor
                    target=None
                    if factor is not None:
                        counts = total_counts(status.density_counts)
                        source_count,made_count = counts.original,counts.made
                        target = factor*source_count
                        if status.inset_density:
                            if (status.density_unit_area is not None and factor > 0. and source_count
                                    and (status.scan is Scan.EXACT or factor>=1.5 or made_count>=1.5*source_count)):
                                created = {f for rows in candidate.phase.created_faces for f in rows}
                                match = density_policy.physical_fit(candidate.phase.data,created,
                                                                    status.density_unit_area/factor)
                                concentrated=density_policy.concentrated_refinement(match,status.density_counts,status.density_sizes)
                                uneven_spacing = (concentrated or factor>=1.5 and match is not None
                                                  and match.error>2.)
                    excess=measure_fit(candidate,status,attempt)
                    if try_finer and excess>0.:
                        ceiling=min(row_spacing(requested)-1,len(ring)//4)
                        pending.extend(CoarseTrial(finer,False) for finer in range(ceiling,0,-1))
                        untried+=ceiling
                        try_finer=False
                    measured=score_recovery(candidate.phase,common)
                    measures=measured.measures(fit_order(status),status.source_gap)
                    rating=fill_score.Rank.measured(fill_score.Request.density(target),
                        measures if target is None else replace(measures,faces=made_count),
                        batch_surface_rows.surface_tolerance.get())
                    rank=rating.material_key(candidate_audit.Part('uneven_spacing',float(uneven_spacing)))
                    candidate.assess('disk recovery',replace(rating.score(),key=rank))
                    spacing=row_spacing(coarseness)
                    if (best is None or best_rank is None or rank<best_rank
                            or compared and rank==best_rank and spacing<best_spacing):
                        best_spacing=spacing
                        replaced,best=best,candidate
                        if replaced is not None:
                            replaced.free()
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
                        pending.append(CoarseTrial(coarseness,True))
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
                winner=best
                best=None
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
    if (mode in ('ADAPTIVE', 'GRID', 'CONCENTRIC_GRID')
            and request.allow_boundary_adaptation and len(ring) % 2):
        # The selected border comes first, as in the engine search: Tris fills it with one
        # triangle, and only its refusal lets the border take in a neighboring face. The
        # border that did is planned as any border is, and a Density request counts the
        # face it took in.
        refused = refusal()
        if refused is None:
            saved = status.snapshot()
            try:
                return single_disk()
            except geometry.CircleRetry as error:
                refused = error
                status.restore(saved)
        try:
            adapted_region = input_regions.adapt_boundary(selected.data, list(ring), set(region),
                                                          deadline, constraints=constraints,
                                                          masks=masks)
            rim, expanded = adapted_region.ring, adapted_region.faces
        except geometry.CircleRetry:
            if not allow_tris:
                raise
            raise refused from None
        adapted = input_regions.images(selected.data, (SourceRegion(tuple(rim), frozenset(expanded)),), maps, deadline,
                                       replacement=True)
        record_border_change(status,images,adapted)
        # Planning sees the face taken in as selected, so record here that it was not.
        absorbed = absorbed_faces(selected,adapted)
        if absorbed is not None:
            status.included_faces,status.repair_faces = absorbed.taken,absorbed.selected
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
    return single_disk()


def record_border_change(status: ProjectionStatus, before: list[input_regions.Image],
                         after: list[input_regions.Image]) -> None:
    original = {f for image in before for f in image.faces}
    replaced = {f for image in after for f in image.faces}
    added, preserved = len(replaced-original), len(original-replaced)
    status.adapted_faces += added
    status.preserved_faces += preserved
    if status.density_factor is not None:
        prior = status.density_recovery or DensityRecovery(len(original), 0)
        status.density_recovery = DensityRecovery(prior.original,
                                                  prior.offset+preserved-added)


def mirrored_materials(data: MeshData, region: frozenset[int], image: input_regions.Image,
                       slots: Integers, constraints: Constraints
                       ) -> 'MirroredMaterials':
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
    missing: list[material_plan.SlottedFace] = []
    diagnostics: list[tuple[int,...]] = []
    for f in sorted(region):
        original = data.corners(f)
        corners = original
        for entry in constraints.maps:
            if image.mask & (1<<entry.axis):
                mirrored_corners = entry.map.complete_images(corners)
                if mirrored_corners is None:
                    raise SourceSymmetryError(unmapped,tuple(integer_list(original)))
                corners = mirrored_corners
        mirrored = frozenset(integer_list(corners))
        other = by_vertices.get(mirrored)
        if other!=slots.item(f):
            vertices = tuple(sorted(mirrored.union(integer_list(original))))
            if other is None:
                if len(mirrored)==len(original) and len(original) in (3,4):
                    missing.append(material_plan.SlottedFace(integer_list(corners),slots.item(f)))
                    diagnostics.append(vertices)
                    continue
                raise SourceSymmetryError(no_face,vertices)
            raise SourceSymmetryError(differing(slots.item(f),other),vertices)
    return MirroredMaterials(missing,diagnostics)


@dataclass(frozen=True, slots=True)
class MirroredMaterials:
    """Reflected faces with no whole image face, and the vertices to show for each."""
    missing: list[material_plan.SlottedFace]
    diagnostics: list[tuple[int,...]]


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
        found = mirrored_materials(data,region,image,slots,constraints)
        if found.missing:
            target = [material_plan.SlottedFace(integer_list(data.corners(f)),slots.item(f)) for f in image.faces]
            failed = material_plan.unmatched_diagonal(data,target,found.missing)
            if failed is not None:
                raise SourceSymmetryError('Input is not symmetric: a reflected face has no matching surface in its material slot.',
                                          found.diagnostics[failed])
    return True


@dataclass(frozen=True, slots=True)
class RecoveryWinner:
    """The best trial fill so far: its order, its geometry and the status it finished with."""
    key: candidate_audit.Key
    geometry: 'DiskGeometry'
    status: ProjectionStatus


@dataclass(frozen=True,slots=True)
class MaterialAttempt:
    """One material fill to try: the scale of its Density target, and the tighter surface fit a
    retry asks for."""
    scale: float
    tighter: float | None = None


def build_disk(bm: BMesh, selected: Selection, request: plans.Request,
               images: list[input_regions.Image], deadline: float | None,
               status: ProjectionStatus, donor_source: recovery.MeshState | None, preparation: Preparation | None,
               constraints: Constraints, initial: dict[int, Vector]) -> 'DiskGeometry':
    region = images[0].faces
    density = status.density_factor
    compare = density is not None and status.inset_density and request.density_walk is None and status.scan is Scan.EXACT
    scales = (1.,1.1,1/1.1,1.25,1/1.25) if compare else (1.,)
    if request.mode!='ADAPTIVE' or not request.mixed(region):
        return build_trial(bm,selected,request,images,deadline,status,donor_source,preparation,constraints,initial)
    if fill_refinement.first_only.get():
        # The nearby counts stand in for a refused one, in this order.
        failure: geometry.CircleRetry | geometry.CalculationLimit | None = None
        for scale in scales:
            trial = status.snapshot()
            try:
                built = build_trial(bm,selected,replace(request,material_scale=scale),images,deadline,trial,
                                    donor_source,preparation,constraints,initial.copy())
            except (geometry.CircleRetry,geometry.CalculationLimit) as error:
                failure = failure or error
                continue
            status.restore(trial)
            return built
        assert failure is not None
        raise failure
    target = None if density is None else len(region)*status.density_search_target(density)
    common = comparison_range(selected.data,images,deadline)
    best: RecoveryWinner | None = None
    refused: geometry.CircleRetry | None = None
    stop = deadline
    try:
        pending = deque(MaterialAttempt(scale) for scale in scales)
        while pending:
            attempt = pending.popleft()
            tighter = attempt.tighter
            variant = replace(request,material_scale=attempt.scale)
            trial = status.snapshot()
            candidate = None
            # Leave finishing the time to repair a folded fill that the retry cannot replace.
            until = (fill_refinement.fraction(stop,fill_refinement.SEARCH_SHARE)
                     if tighter is not None and best is not None and fit_order(best.status).folded else stop)
            try:
                tolerance = batch_surface_rows.surface_tolerance.get()
                with batch_surface_rows.surface_fit(tolerance if tighter is None else tighter):
                    candidate = build_trial(bm,selected,variant,images,until,trial,donor_source,
                                            preparation,constraints,initial.copy())
                if tighter is not None:
                    _ = measure_fit(candidate,trial,stop)
                count = len(candidate.phase.created_faces[0])
                measured = score_recovery(candidate.phase,common)
                rank = fill_score.Rank.measured(fill_score.Request.density(target),
                    replace(measured.measures(fit_order(trial),trial.source_gap),faces=count),tolerance)
                evidence=rank.score()
                if compare and density is not None and density>0. and status.density_unit_area is not None:
                    area=status.density_unit_area/density
                    created={f for rows in candidate.phase.created_faces for f in rows}
                    spacing=density_policy.physical_fit(candidate.phase.data,created,area)
                    if spacing is not None:
                        evidence=replace(evidence,terms=(*evidence.terms,*candidate_audit.terms(target_area=area,
                            area_ratio=spacing.ratio,area_deviation=spacing.error,
                            minimum_ratio=.5)),
                            key=rank.material_key(candidate_audit.Part('below_minimum',float(spacing.ratio<.5))))
                in_range=False
                if (walk:=request.density_walk) is not None:
                    lo = trial.density_search_target(walk.bounds.lower)
                    hi = trial.density_search_target(walk.bounds.upper)
                    ratio=count/len(region)
                    in_range=lo<=ratio<hi
                    evidence=replace(evidence,terms=(*evidence.terms,*candidate_audit.terms(lower=lo,upper=hi,ratio=ratio)),
                                     key=rank.material_key(candidate_audit.Part('outside_interval',float(not in_range))))
                candidate.assess("material recovery",evidence)
                gap = trial.source_gap
                explore = (not in_range and gap is not None
                           and rank.surface_cost()>fill_score.GAP_WORTH_CLOSING*measured.cost())
                if tighter is None and gap is not None and (not fit_clean(trial) or explore):
                    attained = region_surface(selected.data,region).fill_widths(gap,count)
                    pending.appendleft(replace(attempt,tighter=min(tolerance,attained)/sqrt(2)))
                if best is None or evidence.key<best.key:
                    if best is not None:
                        best.geometry.free()
                    best = RecoveryWinner(evidence.key,candidate,trial)
                    candidate = None
                    if rank.clean and fill_refinement.started.get() is not None:
                        if compare:
                            window = monotonic()+fill_refinement.window_seconds(0.)
                            stop = window if stop is None else min(stop,window)
                        else:
                            stop = fill_refinement.deadline(stop,measured.worst_cell)
            except geometry.CalculationLimit:
                if best is None:
                    raise
                best.status.search_limited = True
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
        status.restore(best.status)
        winner,best = best.geometry,None
        return winner
    finally:
        if best is not None:
            best.geometry.free()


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
    curves = (input_regions.interface_targets(selected.data,images[0],masks,maps,slots)
              if masks and slots is not None else {})
    targets.update(curves)
    moved = conform(selected.data, targets, {f for image in images for f in image.faces}, deadline)
    if moved:
        aligned_count = len(plans.aligned(selected.data, moved)-curves.keys())
        initial.update(moved)
        selected=Selection(selected.data.updated({v:(p.x,p.y,p.z) for v,p in moved.items()}))
        constraints = Constraints(selected.data, maps, deadline)
        status.conformed += aligned_count
    constraints.check_ring(ring, masks, initial)
    if status.density_factor is not None and not region:
        raise geometry.CircleRetry('This density mode needs source faces inside the border.')
    plans.inspect_source(selected.data, [SourceRegion(tuple(ring),frozenset(region))], request.mode,
                         deadline, status)
    tangent = request.tangent()
    attributes = None if donor_source is None else FacePhase.unchanged(donor_source,selected.data.source)
    def capture(faces: tuple[int, ...]) -> Donor:
        cached = _trial_donors.get()
        if cached is None or cached.bm is not bm or cached.source is not donor_source:
            return attributes.donor(faces) if attributes else donor(bm,set(faces))
        if faces not in cached.donors:
            cached.donors[faces] = attributes.donor(faces) if attributes else donor(bm,set(faces))
        return cached.donors[faces].clone()
    def planned(request: plans.Request) -> Region:
        try:
            return plans.plan(selected.data, ring, set(region), request,
                deadline, status, capture, masks=masks, positions=initial)
        except geometry.CircleRetry as error:
            # Every generated layout crossed the plane: say what permits one that does.
            if geometry.Reason.SEAM_CROSSING in error.reasons:
                plans.advise_seam(error)
            raise
    unplanned = status.snapshot()
    result = planned(request)
    def finalize(record: Region, state: ProjectionStatus) -> DiskGeometry:
        finished = finish_geometry(bm, selected, record, request.mode, state, deadline,
            request.surrounding_layers,request.relax_boundary,tangent,images,attributes,
            initial,preparation,constraints=constraints)
        assert isinstance(finished, DiskGeometry)
        return finished

    def mixed_state() -> ProjectionStatus | None:
        """The planned status, for a second fit of a fill with several materials."""
        return status.snapshot() if result.materials is not None and len(set(result.materials))>1 else None
    trial = mixed_state()
    try:
        finished = finalize(result,status)
    except geometry.CircleRetry:
        if not result.shared_rows:
            raise
        # Refill each material by itself (native `material_recovery::fit_materials`).
        status.restore(unplanned)
        result = planned(replace(request,shared_rows=False))
        trial = mixed_state()
        finished = finalize(result,status)
    if trial is None:
        return finished
    candidate: DiskGeometry | None = None
    try:
        _ = measure_fit(finished,status,deadline)
        tolerance=batch_surface_rows.surface_tolerance.get()
        refine=(request.density_walk is not None and request.mode=='ADAPTIVE'
                and status.surface_miss is None and (status.source_gap or 0.)>16*float(np.finfo(np.float32).eps)
                and fill_score.surface_fit_weight.get()>0.)
        # Finishing clears a fold by widening the gap, which only this fit can close.
        if (not fit_clean(status) or refine) and not fill_refinement.first_only.get():
            limit=(region_surface(selected.data,region).fill_widths(status.source_gap or 0.,
                       len(finished.phase.created_faces[0]))/sqrt(2) if refine else tolerance)
            with batch_surface_rows.surface_fit(limit):
                fitted = fit_material_coverage(selected.data,result,masks,status.seam_axes,deadline,
                    inset_fixed=not refine and status.inset_density and status.density_factor is not None)
            if fitted is not None:
                layout,slots = fitted.layout,fitted.slots
                copied = None if result.donor is None else result.donor.clone()
                candidate = finalize(replace(result,layout=layout,materials=slots,
                                             donor=copied,prepared=None),trial)
                _ = measure_fit(candidate,trial,deadline)
                common=comparison_range(selected.data,images,deadline)
                density=status.density_factor
                target=None if density is None else len(region)*status.density_search_target(density)
                def assess(fill: DiskGeometry, state: ProjectionStatus) -> fill_score.Rank:
                    measured=score_recovery(fill.phase,common).measures(fit_order(state),state.source_gap)
                    rank=fill_score.Rank.measured(fill_score.Request.density(target),
                        replace(measured,faces=len(fill.phase.created_faces[0])),tolerance)
                    evidence=rank.score()
                    fill.assess("material coverage",replace(evidence,terms=(*evidence.terms,*candidate_audit.terms(coverage_limit=limit))))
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


def measure_fit(candidate: 'DiskGeometry', status: ProjectionStatus, deadline: float | None
                ) -> float:
    try:
        fit=fit_excess(candidate.data,candidate.records,candidate.phase,deadline)
    except geometry.CalculationLimit:
        status.search_limited=True
        status.surface_fit=NoFit.UNMEASURED
        return float('inf')
    status.surface_fit=fit
    return fit.excess()


@dataclass(frozen=True, slots=True)
class ComposedRegion:
    """One record of a composed fill: its donor faces' surface and its created faces as a
    layout."""
    source: Surface
    layout: Patch


def composed_regions(data: MeshData, records: tuple[Region,...], phase: splice.Phase
                     ) -> Iterator[ComposedRegion]:
    for record, created in zip(records, phase.created_faces, strict=True):
        if not record.faces or len(created) == 0:
            continue
        corners = {f: integer_list(data.corners(f)) for f in record.faces}
        source = batch_surface_rows.triangle_source(data, corners,
            sorted({v for face in corners.values() for v in face}))
        result = crossings.layout(phase.data.source.positions,
            [tuple(integer_list(phase.data.corners(f))) for f in created])
        yield ComposedRegion(source, result)


def fit_excess(data: MeshData, records: tuple[Region,...], phase: splice.Phase,
               deadline: float | None) -> ComposedFit:
    """Compare each region's created faces on `phase` with its donor faces on `data`.

    Python Code Only's measurement; the Rust helper measures in the request's call
    (`disk_input::composed_fit_excess`).
    """
    tolerance=batch_surface_rows.surface_tolerance.get()
    measured=(0.,0.)
    source_gap=0.
    folded=False
    for region in composed_regions(data, records, phase):
        source, result = region.source, region.layout
        folded=folded or fill_rating.folded(result,source,deadline)
        gap=batch_surface_rows.surface_gap(result,source,deadline)
        target=tolerance*sqrt(source.area/len(result.faces))
        source_gap=max(source_gap,gap/source.unit)
        if gap-target>measured[0]-measured[1]:
            measured=gap,target
    return ComposedFit(gap=measured[0],target=measured[1],source_gap=source_gap,folded=folded)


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
    # Source positions the fill was planned on, which the attribute donors follow.
    placed: dict[int,Vector] = field(default_factory=dict[int,Vector])

    evidence: candidate_audit.Candidate | None = None

    def assess(self,stage: str,score: candidate_audit.Score) -> None:
        layout=crossings.layout(self.phase.data.source.positions,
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
                capture_base: Callable[[BasePatch], None] | None) -> Planned:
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
                        for row in rows), count, status.snapshot(),
                        self.tangent, publication=base, fill_source=self.data))
                return Planned(Replacement.topology_plan(self.bm, publication), count)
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
        expanded = input_regions.boundary_variants(data,faces,deadline).expanded
        try:
            _ = boundary.region_boundary(data,expanded,allow_holes=True,deadline=deadline,
                                         expand=False,allow_hidden_border=True)
        except geometry.CircleRetry:
            # Faces around the patch that leave no usable border cannot be compared: around a
            # patch that is all of an object but a few faces, they close its surface.
            continue
        common.update(expanded)
    # A trial that keeps a face without area cannot improve it, so it is not charged for its shape.
    return {f for f in common
            if not batch_face_checks.collapsed([data.point(v) for v in integer_list(data.corners(f))])}


def score_recovery(phase: splice.Phase, common: set[int]) -> quality.ResultQuality:
    """Compare fallback trials over the same source neighborhood and finished geometry."""
    scored = {row for f in common if (row:=phase.face_rows.get(f)) is not REMOVED}
    scored.update(f for rows in phase.created_faces for f in rows)
    return quality.measure_plan(phase.data,phase.data.source.positions,tuple(sorted(scored)))


def improves(candidate: fill_score.Rank, incumbent: fill_score.Rank | None) -> bool:
    """Whether `candidate` ranks ahead of `incumbent` by a meaningful amount (native
    `recovery::accept`)."""
    if not isfinite(candidate.cost):
        return False
    if incumbent is None or candidate.fit<incumbent.fit:
        return True
    return candidate.fit==incumbent.fit and candidate.cost<incumbent.cost-1e-5*max(1.,abs(incumbent.cost))


def competing_borders(bm: BMesh,selected: Selection,images: list[input_regions.Image],
                      constraints: Constraints,request: plans.Request,status: ProjectionStatus,
                      deadline: float | None,donor: recovery.MeshState | None,
                      save: Callable[[BasePatch],None] | None,ordinary: FillTrial) -> Planned:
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
    def __init__(self, tried: list[float], refusals: list[NativeStopRefusal], limited: bool,
                 minimum: float, expired: bool, candidates: tuple[CandidateRefusal,...] = ()) -> None:
        super().__init__()
        self.tried: list[float] = tried
        self.refusals: list[NativeStopRefusal] = refusals
        self.limited: bool = limited
        self.minimum: float = minimum
        self.expired: bool = expired
        self.candidates: tuple[CandidateRefusal,...] = candidates

    @classmethod
    def of[F](cls, step: NativeDensityStep[F]) -> 'NoStop':
        return cls(step.tried,step.refusals,step.limited,step.minimum,step.expired,
                   candidate_refusals(step.rejected))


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
                donor_source: recovery.MeshState | None, walk: density_policy.WalkOrigin | None,
                filled: NativeFilled, deadline: float | None, placed: dict[int,Vector]) -> Planned:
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
        disk = stage_result(filled,filled.disk_fill)
    images = input_regions.unpack_images(disk.images)
    region = images[0].faces
    changes,solved,browsed = disk.changes,disk.solved,disk.browsed
    if disk.selection is not None:
        selected = Selection(selected.data.bind_prepared(disk.selection,engine))
    if disk.absorbed is not None:
        status.included_faces,status.repair_faces = disk.absorbed.taken,disk.absorbed.selected
    if disk.failure is not None:
        stage,error = disk.failure.stage,disk.failure.error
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
                                   donor_source,placed,changes=changes,region=region)
        except geometry.CircleRetry as error:
            if geometry.Reason.SEAM_CROSSING in error.reasons:
                plans.advise_seam(error)
            raise
        if found is None:
            raise geometry.CircleRetry('Topopatch found no usable fill for the borders it tried.')
        return found
    assert walk is not None
    if browsed.bounded:
        raise density_policy.ReachedKnownStation
    if browsed.chosen is None:
        raise NoStop.of(browsed)
    target,result = browsed.chosen.target,browsed.chosen.fill
    trial = status.snapshot()
    trial.density_factor,trial.scan = target,Scan.EXACT
    set_density_bounds(trial,images)
    def keep(base: BasePatch) -> None:
        base.status.density_factor,base.status.scan = walk.station,walk.direction
        assert capture_base is not None
        capture_base(base)
    found = publish_solved(selected,result,request,trial,None if capture_base is None else keep,
                           deadline,bm,donor_source,placed,changes=changes,region=region)
    assert found is not None
    trial.search_limited |= browsed.limited
    trial.density_factor,trial.scan = walk.station,walk.direction
    status.restore(trial)
    return found

def candidate_refusals(rejected: list[NativeCandidateRefusal]) -> tuple[CandidateRefusal, ...]:
    rows: list[CandidateRefusal] = []
    for row in rejected:
        details = failure_details(row.error)
        source_vertex = details.source_reflection_vertex
        vertices = details.vertices or (() if source_vertex is None else (source_vertex,))
        measured = (None if row.measured is None else
                    DensityReached(row.measured.reached,row.measured.requested))
        rows.append(CandidateRefusal(row.border,row.stage,str(row.error),details.reasons,
                                     vertices,measured,details.diagnostic or ''))
    return tuple(rows)


def publish_solved(selected: Selection, solved: NativeSolved, request: plans.Request,
                   status: ProjectionStatus, capture_base: Callable[[BasePatch],None] | None,
                   deadline: float | None, bm: BMesh, donor_source: recovery.MeshState | None,
                   placed: dict[int,Vector], *, changes: bool, region: frozenset[int] | None) -> Planned | None:
    """Publish the independently constructed winner or report the search refusal."""
    engine = current_engine()
    assert engine is not None
    winner,limited,refusal = solved.winner,solved.limited,solved.refusal
    candidates = (candidate_refusals(solved.rejected) if winner is None or development.active()
                  else ())
    development.event('border_recovery', assessed=solved.assessed, limited=limited)
    if development.active() and candidates:
        development.event('candidate_refusals', candidates=development.refused_candidates(candidates))
    development.event('fill_families', tried=[tried.family for tried in solved.tried],
                      face_counts=[tried.faces for tried in solved.tried])
    if winner is not None:
        report_origins(engine,record_layouts(winner.records))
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
    data = selected.data
    if winner.prepared is not None:
        data = data.bind_prepared(winner.prepared,engine)
    phase = splice.bind_native(data,winner.composition,engine)
    moved,rows,footprint,fit = winner.moved,winner.records,winner.footprint,winner.status
    final = replace(phase,data=phase.data.updated(position_map(moved))) if moved else phase
    records = engine_records(rows)
    status.record_surface(fit.surface)
    if winner.density is not None:
        density = winner.density
        status.density_sizes += (SizeChange.from_native(density.sizes),)
        status.density_counts = (FaceCounts.from_native(density.counts),)
        status.density_minimum += density.minimum
        status.density_recovery = DensityRecovery(density.counts.original,
                                                  footprint.preserved-footprint.added)
    status.adapted_faces += footprint.added
    status.preserved_faces += footprint.preserved
    status.conformed += winner.conformed
    # Faces the region absorbed before planning stay reported unless the fit adds its own.
    if footprint.included or not status.included_faces:
        status.included_faces, status.repair_faces = footprint.included,footprint.repaired
    status.search_limited |= limited or fit.limited
    status.triangles = sum(row.layout.triangle_count for row in rows)
    if solved.materials is not None:
        # Every image of a mixed-material fill carries the face slots the contest chose.
        for record in records:
            record.materials = tuple(solved.materials.slots)
        plans.apply_material_use(status,[read_level(level) for level in solved.materials.levels])
    level,loops = fit.level,fit.loops
    if level is not None:
        used = read_level(level)
        status.coarse_used.append(used)
        status.coarse_fallback |= used != status.coarseness
    if request.mode in ('CONCENTRIC','CONCENTRIC_GRID'):
        # An inset reports the ring count it used; an explicit count is used as given.
        if loops is not None:
            status.fitted_loops = loops
        elif status.loops is not AUTOMATIC:
            status.fitted_loops = status.loops
    elif loops is not None and request.mode=='GRID' and status.coarseness is SIMPLE:
        status.coarse_used.append(SIMPLE)
    return DiskGeometry(bm,data,final,phase.data,records,tuple(row.selected for row in rows),
        None if donor_source is None else donor_source.clone(),request.tangent(),placed).publish(status,capture_base)


def fit_order(status: ProjectionStatus) -> fill_score.Fit:
    """The fill's place against the Surface Fit Target. An unmeasured fill misses it without
    bound (native `SurfaceFit::rank`)."""
    fit = status.surface_fit
    miss = status.surface_miss
    excess = (float('inf') if fit is NoFit.UNMEASURED else
              0. if miss is None else miss.gap/miss.target-1.)
    return fill_score.Fit(excess,isinstance(fit,ComposedFit) and fit.folded)


def fit_clean(status: ProjectionStatus) -> bool:
    """Within the Surface Fit Target and unfolded (native `FitStatus::clean`)."""
    return fit_order(status).clean


def recover(bm: BMesh, selected: Selection, images: list[input_regions.Image],
            maps: Maps, deadline: float | None, status: ProjectionStatus,
            capture_base: Callable[[BasePatch],None] | None, request: plans.Request,
            donor_source: recovery.MeshState | None, *, original: bool=True,
            rejected: list[CandidateRefusal] | None = None
            ) -> Planned | None:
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
                         if self_masks else None)
    tried_mirrors: set[frozenset[int]] = set()

    def mirror_vertex(row: int, mask: int) -> int | Unpaired:
        for entry in maps:
            if mask & (1 << entry.axis):
                other = entry.map.get(row)
                if other is UNPAIRED:
                    return UNPAIRED
                row = other
        return row

    def take() -> BorderOffer | None:
        while True:
            candidate = variants.take()
            if candidate is None:
                return None
            if mirrored_variants is not None:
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
                (SourceRegion(tuple(rim), frozenset(candidate)),), maps, deadline, replacement=True)
            if any(request.mixed(image.faces) for image in candidate_images):
                continue
            replacement_faces = {f for image in candidate_images for f in image.faces}
            # A parity repair can leave a triangle, but must rebuild selected n-gons.
            if any(len(selected.data.corners(f))>4 for f in original_faces-replacement_faces):
                continue
            added = len(replacement_faces-original_faces)
            preserved = len(original_faces-replacement_faces)
            return BorderOffer(candidate_images,added,preserved)

    # Compare the same source neighborhood, including faces a contracted trial leaves behind.
    original_faces = {f for image in images for f in image.faces}
    common = comparison_range(selected.data,images,deadline)
    best: Planned | None = None
    best_bases: list[BasePatch]=[]
    best_rank: fill_score.Rank | None = None
    best_status = before
    timed_out = False
    try:
        while True:
            if best is not None:
                # First Found keeps looking past a fill that publication would refuse.
                if fill_refinement.first_only.get() and best_status.known_unfolded:
                    break
                if assessed > 1 and fit_clean(best_status) and fill_refinement.finished(
                        10. if refinement_seconds == 2. else 1.):
                    best_status.search_limited = True
                    break
            trial: Planned | None = None
            bases: list[BasePatch]=[]
            enumerating=True
            kind = 'changed'
            try:
                offer=take()
                enumerating=False
                if offer is None:
                    break
                candidate_images,added,preserved=offer.images,offer.added,offer.preserved
                kind = 'expanded' if added else 'cleansed' if preserved else 'selected'
                # The original selection: ordinary_disk selects the expanded region and reports
                # the faces it absorbed.
                data=selected.data
                status.restore(before)
                status.adapted_faces += added
                status.preserved_faces += preserved
                if status.inset_density:
                    status.density_recovery = DensityRecovery(len(original_faces), preserved-added)
                trial=ordinary_disk(bm,selected,candidate_images,maps,deadline,status,
                    bases.append if capture_base is not None else None,request,donor_source,None,
                    Constraints(data,maps,deadline),{},False,comparison_scope=common)
                publication=trial.plan.publication
                assert publication is not None
                # Rank the fill finishing would publish, with its folds cleared.
                if isinstance(status.surface_fit,ComposedFit) and status.surface_fit.folded:
                    cleared=unfold_publication(publication,data,status)
                    if cleared is not None:
                        trial.plan.publication=cleared
                        status.unfolded=0  # Part of making the fill, not a change finishing made.
                        publication.free()
                        publication=cleared
                asked = fill_score.Request()
                measures = score_recovery(publication.phase,common).measures(
                    fit_order(status),status.source_gap,added+preserved)
                if status.inset_density and status.density_factor is not None:
                    (counts,) = status.density_counts
                    asked = fill_score.Request.density(status.density_factor*counts.original)
                    measures = replace(measures,faces=counts.made)
                rank = fill_score.Rank.measured(asked,measures,batch_surface_rows.surface_tolerance.get())
                accepted = improves(rank,best_rank)
                stamp=rank.score()
                phase=publication.phase
                placed=crossings.layout(phase.data.source.positions,
                    [tuple(integer_list(phase.data.corners(f))) for rows in phase.created_faces for f in rows])
                predecessors=evidence_parents(publication.evidence,publication.records)
                publication.evidence=candidate_audit.assess('border recovery',0,placed.points,placed.faces,
                    stamp.parameters,(*stamp.terms,*candidate_audit.terms(accepted=float(accepted),
                    added=added,preserved=preserved)),stamp.key,predecessors)
                assessed += 1
                if accepted:
                    refinement_seconds = 2. if distorted_created_face(phase) else 1.
                    if best is not None:
                        best.plan.free()
                    for base in best_bases:
                        base.free()
                    best_bases,bases=bases,[]
                    best = trial
                    best_rank = rank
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
                    trial.plan.free()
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
            best.plan.free()
        for base in best_bases:
            base.free()
    status.restore(before)
    if timed_out:
        raise geometry.CalculationLimit('exploring border allowances')
    geometry.check_deadline(deadline, 'exploring border allowances')
    return None


@dataclass(frozen=True, slots=True)
class BorderOffer:
    """A repaired border to try: its images and the faces it took in and gave up."""
    images: list[input_regions.Image]
    added: int
    preserved: int


def complete(bm: BMesh, selected: Selection, result: Region, mode: 'plans.PatchInterior',
             status: ProjectionStatus, deadline: float | None, surrounding_layers: int,
             relax_boundary: bool, tangent: bool,
             images: list[input_regions.Image], attributes: FacePhase | None,
             initial: dict[int, Vector], preparation: Preparation | None,
             capture_base: Callable[[BasePatch], None] | None, *,
             additional: tuple[clone.ReflectedRegion, ...] = (),
             constraints: Constraints | None = None, band_maps: Maps = ()
             ) -> Planned:
    finished = finish_geometry(bm, selected, result, mode, status, deadline, surrounding_layers,
        relax_boundary, tangent, images, attributes, initial, preparation, additional=additional,
        constraints=constraints,band_maps=band_maps)
    if isinstance(finished, DiskGeometry):
        _ = measure_fit(finished,status,deadline)
        return finished.publish(status, capture_base)
    return finished


@dataclass(frozen=True, slots=True)
class Assembled:
    """A composed fill: its phase, its created (or relaxed) faces, the rim sweep that
    positions its surroundings, and the edits it applied."""
    phase: splice.Phase
    faces: tuple[int,...]
    sweep: Sweep
    edits: tuple[splice.Edit,...]


def finish_geometry(bm: BMesh, selected: Selection, result: Region, mode: 'plans.PatchInterior',
             status: ProjectionStatus, deadline: float | None, surrounding_layers: int,
             relax_boundary: bool, tangent: bool,
             images: list[input_regions.Image], attributes: FacePhase | None,
             initial: dict[int, Vector], preparation: Preparation | None,
             *,
             additional: tuple[clone.ReflectedRegion, ...] = (),
             constraints: Constraints | None = None,
             band_maps: Maps = ()
             ) -> DiskGeometry | Planned:
    status.surface_fit = NoFit.UNMEASURED
    records = [result, *(copy.record for copy in additional)]
    # A fill planned from an unselected mirror image selects only the user's copy. When no
    # image carries a selection (a vertex-mode border), the planned image is the user's.
    selected_images = [not images or images[0].selected
                       or not any(image.selected for image in images),
                       *(copy.selected for copy in additional)]
    captured_attributes: FacePhase | None = None
    captured_source: recovery.MeshState | None = None
    transferred = False
    try:
        layout = result.layout
        final_deadline = None if mode == 'ADAPTIVE' else deadline
        if layout is not None and len(images) > 1:
            if attributes is None:
                captured_source = recovery.MeshState.capture(bm)
            state = attributes.source if attributes is not None else captured_source
            assert state is not None
            captured_attributes = FacePhase.unchanged(state, selected.data.source)
            copies = clone.regions(selected.data, layout, images,
                captured_attributes.donor, final_deadline, initial)
            # Uniform mirrored regions use their own donor's slot. Mixed
            # regions have already checked material correspondence.
            if result.materials is not None and len(set(result.materials)) > 1:
                for copy in copies:
                    copy.record.materials = result.materials
            records.extend(copy.record for copy in copies)
            selected_images.extend(copy.selected for copy in copies)
        data = selected.data
        replaced = {f for record in records for f in record.faces}
        maps: Maps = () if constraints is None else constraints.maps
        rims = tuple(v for record in records for v in record.ring)
        def assemble() -> Assembled:
            edits = tuple(splice.Edit(record.ring,record.faces,record.edges,record.vertices,
                record.layout,selected_image)
                for record,selected_image in zip(records,selected_images,strict=True)
                if record.layout is not None)
            composed = splice.compose(data,edits,result.coordinates)
            if band_maps:
                composed = replace(composed,band_maps=band_maps)
            completed_faces = (tuple(map(composed.face_rows.image,result.faces))
                               if layout is None else
                               tuple(f for rows in composed.created_faces for f in rows))
            data.index()
            nearby = set(integer_list(data.affected(np.asarray(rims,dtype=np.int32))))
            defects = border.folded(data,sorted(nearby-replaced),data.source.positions)
            retained = frozenset(row for f in defects
                                 if (row:=composed.face_rows.get(f)) is not REMOVED)
            captured = border.capture(composed.data,completed_faces,surrounding_layers,
                relax_boundary,final_deadline,tuple(entry.axis for entry in maps),
                border.Correspondence(maps,composed.originals,
                    None if constraints is None else constraints.source_owner()),
                unchanged_invalid=retained)
            if layout is not None and border.folded(composed.data,list(completed_faces),
                                                    composed.data.source.positions):
                raise geometry.CircleRetry('The mirrored copy of the fill folds.')
            chosen = boundary_positions(captured,composed,data if relax_boundary else None,
                                        tuple(records),tangent,final_deadline)
            return Assembled(composed,completed_faces,chosen,edits)
        assembled = assemble()
        composed,completed_faces,edits = assembled.phase,assembled.faces,assembled.edits
        positions,sweep = assembled.sweep.positions,assembled.sweep.evidence
        geometry.check_deadline(final_deadline, 'finishing the patches')
        if layout is None:
            return Planned(in_place_plan(bm,selected,result.faces,preparation,status,final_deadline,initial,
                {i: Vector(point) for i, point in result.coordinates.items()},
                {composed.originals.image(row): point for row, point in positions.items()}), 1)
        def positioned(phase: splice.Phase, positions: dict[int,Vector]) -> splice.Phase:
            return replace(phase,data=phase.data.updated(
                {row:(p.x,p.y,p.z) for row,p in positions.items()})) if positions else phase
        def refuse_crossed_copies() -> None:
            if source_repair.copies_cross(data,[record.faces for record in records],final_phase.data,
                                          composed.created_faces,final_deadline):
                raise geometry.CircleRetry('The fill would cross its mirrored copy. Try a gentler '
                                           + 'shape or a different selection.')
        final_phase = positioned(composed,positions)
        refuse_crossed_copies()
        created = set(completed_faces)
        crossed = source_repair.exterior_contacts(final_phase.data,created,final_deadline)
        if crossed:
            before = source_repair.source_contacts(data,replaced,final_deadline)
            pairs = source_repair.worsened_pairs(before,crossed,composed.face_rows.image)
            turned = {pair.inside for pair in pairs}
            if turned:
                def crossing_refusal(pairs: set[source_repair.FacePair]) -> geometry.CircleRetry:
                    outside = composed.face_rows.naming({pair.outside for pair in pairs})
                    vertices = {v for face in outside for v in integer_list(data.corners(face))}
                    if not vertices:
                        return geometry.CircleRetry('The replacement would cross an unselected face.')
                    return geometry.PatchProblem(
                        'The replacement would cross an unselected face. Show Problem Vertices '
                        + 'selects the retained face corners.',vertices)
                masks = tuple(1<<entry.axis for entry in maps)
                try:
                    partners = (composed_partners(composed,sorted(created),final_deadline)
                                if composed.band_maps else None)
                except geometry.CircleRetry:
                    raise crossing_refusal(pairs) from None
                if (not source_repair.mirrored_faces(composed.data,created,turned,masks,final_deadline,partners)
                        or any(len(composed.data.corners(f))!=4 for f in turned)):
                    raise crossing_refusal(pairs)
                for record,rows in zip(records,composed.created_faces,strict=True):
                    chosen = {i for i,f in enumerate(rows) if f in turned}
                    if chosen:
                        record.layout = rotate_quads(record.layout,chosen)
                assembled = assemble()
                composed,completed_faces,edits = assembled.phase,assembled.faces,assembled.edits
                positions,sweep = assembled.sweep.positions,assembled.sweep.evidence
                final_phase = positioned(composed,positions)
                refuse_crossed_copies()
                crossed = source_repair.exterior_contacts(final_phase.data,created,final_deadline)
                if pairs := source_repair.worsened_pairs(before,crossed,composed.face_rows.image):
                    raise crossing_refusal(pairs)
                if not source_repair.check_changed_faces(final_phase.data,created,turned,final_deadline):
                    raise geometry.CircleRetry('The replacement intersects after fitting its border.')
        if status.density_factor is not None:
            fine_end = status.measures_fine_end()
            before = batch_area.density_sizes(data, tuple(replaced), {}, fine_end)
            after = batch_area.density_sizes(composed.data, completed_faces, positions, fine_end)
            sizes = SizeChange(before, after)
            status.density_sizes += (sizes,)
            made = sum(map(len, composed.created_faces))
            prior = status.density_recovery or DensityRecovery(len(replaced), 0)
            if made+prior.offset <= 0:
                raise geometry.CircleRetry('This repair would leave no positive face count relative '
                                           + 'to the original selection.')
            status.density_counts = (FaceCounts(prior.original, made+prior.offset),)
        state = attributes.source if attributes is not None else captured_source
        status.triangles = sum(edit.layout.triangle_count for edit in edits)
        if status.density_factor is not None:
            offset = 0 if status.density_recovery is None else status.density_recovery.offset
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
