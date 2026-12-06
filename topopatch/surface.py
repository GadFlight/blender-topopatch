"""Capture a source surface and blend bounded bidirectional projection with a flat goal."""
from dataclasses import dataclass, field, replace
from collections.abc import Callable, Iterable
from typing import Literal
from functools import cache
from contextvars import ContextVar
from itertools import chain
from math import sqrt
from mathutils import Vector
from mathutils.bvhtree import BVHTree
import numpy as np
from . import mesh_snapshot
from . import batch_geometry, batch_surface
from .geometry_core import native_call
from .adaptive_topology import Patch,Point,Outside
from .analysis_engine import (NativeExpansion, NativeSurfaceCoordinates, NativeSurfaceProjector,
                              NativeMesh, NativeDomeProjector, NativeSearchBoundary,
                              NativeGoalProjection,
                              Engine, FlowMetrics, current_engine)
from .analysis_engine import RelaxSurface, using_native
from .batch_arrays import Floats, Integers, Flags, integer_list
from .batch_data import MeshData, Surface
from .geometry_core import check_deadline, remaining_seconds, triangle_indices

type GoalShape = Literal['FLAT', 'ORIGINAL', 'DOME']

# Fitted face widths for fills without the Surface Tolerance control. The engine's
# default in native/src/budget.rs must match.
STANDARD_TOLERANCE = .35
surface_tolerance: ContextVar[float] = ContextVar('surface_tolerance',default=STANDARD_TOLERANCE)


def triangle_source(data: MeshData,faces: Iterable[int],vertices: list[int]) -> Surface:
    """Share a tessellated source within one coordinate phase and vertex order."""
    key = tuple(sorted(faces)),tuple(vertices)
    saved = data.row_surfaces.get(key)
    if saved is not None:
        return saved
    source_faces = [integer_list(data.corners(f)) for f in key[0]]
    offsets = np.asarray([0,*np.cumsum([len(f) for f in source_faces])],dtype=np.int32)
    local = {v:i for i,v in enumerate(vertices)}
    packed = np.asarray([local[v] for f in source_faces for v in f],dtype=np.int32)
    triangles,_ = batch_geometry.triangles(data.source.positions[vertices],offsets,packed)
    tris = tuple(tuple(triangles.item(i,j) for j in range(3)) for i in range(len(triangles)))
    points = tuple((p.x,p.y,p.z) for v in vertices for p in (data.point(v),))
    result = Surface(points,tris,BVHTree.FromPolygons(points,tris,all_triangles=True))
    if len(data.row_surfaces)>=8:
        del data.row_surfaces[next(iter(data.row_surfaces))]
    data.row_surfaces[key] = result
    return result


def surface_area(source: Surface) -> float:
    return source.area


def covers(candidate: Patch,area: float,source: Surface,deadline: float | None) -> bool:
    """Sample both surfaces at tessellation corners and centroids."""
    out_tris = tuple(tri for face in candidate.faces for tri in (
        (face,) if len(face)==3 else tuple(tuple(face[i] for i in part)
            for part in triangle_indices([Vector(candidate.points[v]) for v in face]))))
    result_tree = BVHTree.FromPolygons(candidate.points,out_tris,all_triangles=True)
    tolerance = surface_tolerance.get()*sqrt(area/len(candidate.faces))
    def within(samples: Iterable[Vector], tree: BVHTree) -> bool:
        for k,sample in enumerate(samples):
            if k%64==0:
                check_deadline(deadline,'checking source surface coverage')
            distance = tree.find_nearest(sample)[3]
            if distance is None or distance>tolerance:
                return False
        return True

    if not within(source.samples,result_tree):
        return False
    points = tuple(map(Vector,candidate.points))
    corners = (points[i] for i in sorted({i for tri in out_tris for i in tri}))
    centroids = ((points[a]+points[b]+points[c])/3 for a,b,c in out_tris)
    return within(chain(corners,centroids),source.tree)


SHAPE_ADVICE = 'Try a different layout or a smaller patch around the surface turn.'


AUTOMATIC_COARSE_START = 20  # Highest level automatic coarseness tries, before rim capping.


# The goal, chart and projection interfaces still take a strength. No operator requests
# any other value: the `shape_strength` property was retired on 2026-11-27.
FULL_STRENGTH = 1.
# Likewise the projection reach multiplier: `projection_factor` was retired with it.
FULL_REACH = 1.


def density_target_count(reference: int, factor: float, scan: int) -> float:
    count = reference*factor
    if scan and np.float32(round(count)/reference)==np.float32(factor):
        return round(count)
    return count


@dataclass
class ProjectionStatus:
    seam_axes: tuple[int, ...] = ()
    candidate_projection: Callable[[Patch], 'ProjectedCandidate'] | None = None
    loops: int = -1
    fitted_loops: int | None = None
    density_scan: int = 0
    inset_reference: tuple[float,float] | None = None
    inset_reference_scope: tuple[mesh_snapshot.Snapshot, frozenset[int], bool] | None = field(
        default=None, compare=False, repr=False)
    inset_relax: bool = False
    relax_surface: RelaxSurface | None = None
    scored_relaxation: tuple[tuple[int,...],Patch,Patch] | None = None
    inset_density: bool = False
    density_factor: float | None = None  # Face-count multiplier of each original source region.
    density_reference: tuple[float,float,float] | None = None  # Station scale, evaluated target, reference area.
    density_unit_area: float | None = None  # Target face area at a count ratio of 1.
    density_match: tuple[float,float] | None = None  # Measured ratio to target and typical factor off.
    density_sizes: tuple[tuple[tuple[float,float],tuple[float,float]], ...] = ()
    density_minimum: int = 0  # Euler lower bound summed over published quad disks.
    # Lowest fitted density the fixed rims admit: a quad disk with n rim edges has at
    # least n/2-1 faces. It describes the request, not an attempt, so `restore` leaves
    # it alone and a refused trial still reports it.
    density_floor: float = field(default=0., compare=False)
    density_counts: tuple[tuple[int, int], ...] = ()
    density_image_counts: tuple[int,int] | None = None  # All removed faces, representative count times copies.
    density_recovery: tuple[int, int] | None = None  # Original count and retained minus added faces.
    surface_spacing: bool = False  # Original Surface can refine spacing inside its search budget.
    coarse_spacing: int = 1
    coarse_auto: bool = False
    coarse_start: int | None = None  # Automatic start of the first region reached, if any.
    material_coarse_retained: bool = False
    coarse_fallback: bool = False
    coarse_used: list[int] = field(default_factory=list)
    guided_search: bool = False
    search_limited: bool = False
    projection_started: bool = False
    spatial_relax: bool = False
    relaxation_fraction: float = 1.0
    flattening_fraction: float = 1.0
    projection_fraction: float = 1.0
    adapted_faces: int = 0
    preserved_faces: int = 0
    triangles: int = 0
    outside: int = 0
    missed: int = 0
    original_disabled: bool = False  # A patch with holes explicitly fell back to a Flat goal.
    dome_disabled: bool = False  # An empty hole has no center height, so Dome used Flat.
    empty_hole: bool = False  # At least one selected rim has no source faces inside it.
    folded_source: bool = False
    included_faces: int = 0
    repair_faces: int = 0
    alternate_layout: bool = False
    conformed: int = 0  # Mirrored rim vertices placed on exact reflections of the selected rim.

    def warning(self, *, triangle_fan: bool = False, flat_label: str = 'Flat') -> str:
        parts: list[str] = []
        if self.alternate_layout:
            parts.append('Used an alternative fill because the requested layout could not fit.')
        if self.density_match is not None and not self.density_scan:
            ratio,_=self.density_match
            if ratio<.5 or ratio>2.:
                parts.append(f'The fill reached {ratio:.0%} of the requested density.')
        if self.dome_disabled:
            parts.append(f'Used {flat_label} because the empty hole has no center height for Dome.')
        if self.folded_source:
            parts.append(f'Used {flat_label} because some original faces have zero area.')
        elif self.original_disabled:
            parts.append(f'Used {flat_label} because the empty hole has no surface to project onto.'
                         if self.empty_hole else
                         f'Used {flat_label} because Original Surface cannot project a patch with holes.')
        for fraction, step in ((self.relaxation_fraction, 'relaxation'),
                               (self.projection_fraction, 'projection'),
                               (self.flattening_fraction, 'flattening')):
            if fraction == 0:
                parts.append(f'Skipped {step} to keep faces valid.')
            elif fraction < 1:
                amount = 'under 0.1%' if fraction < .001 else f'{fraction:.1%}'
                parts.append(f'Used {amount} of the requested {step} to keep faces valid.')
        if self.adapted_faces > 0:
            unit = 'face' if self.adapted_faces == 1 else 'faces'
            parts.append(f'Added {self.adapted_faces} neighboring {unit} to repair the boundary.')
        if self.preserved_faces > 0:
            unit = 'face' if self.preserved_faces == 1 else 'faces'
            parts.append(f'Kept {self.preserved_faces} original {unit} outside the replacement.')
        if self.triangles > 0 and not triangle_fan:
            parts.append(f'The result includes {self.triangles} triangle'
                         + ('.' if self.triangles == 1 else 's.'))
        if self.included_faces > 0:
            unit = 'face' if self.included_faces == 1 else 'faces'
            parts.append(f'Included {self.included_faces} additional {unit} in the repair '
                         + f'({self.repair_faces} faces total).')
        if self.missed > 0:
            unit = 'point' if self.missed == 1 else 'points'
            fallback = 'stayed on the relaxed band' if self.spatial_relax else 'stayed flat'
            parts.append(f'{self.missed} {unit} missed the surface and {fallback}.')
        return ' '.join(parts)

    def measures_fine_end(self) -> bool:
        return self.inset_density and self.density_factor is not None and self.density_factor<1

    def set_density_images(self, primary: int, counts: list[int]) -> None:
        total, repeated = sum(counts),primary*len(counts)
        self.density_image_counts = (total,repeated) if repeated and total!=repeated else None

    def density_search_target(self, target: float) -> float:
        if self.density_recovery is None and self.density_image_counts is None:
            return target
        if self.density_recovery is None:
            assert self.density_image_counts is not None
            original,denominator = self.density_image_counts
            offset = 0
        else:
            original,offset = self.density_recovery
            denominator = (original-offset if self.density_image_counts is None else
                           self.density_image_counts[1])
        count = density_target_count(original,target,self.density_scan)
        return max(1e-12, (count-offset)/denominator)

    def fitted_density(self) -> float | None:
        source = sum(original for original,_ in self.density_counts)
        if self.inset_density and source:
            scale = self.density_reference[0] if self.density_reference is not None else 1.
            return scale*sum(made for _,made in self.density_counts)/source
        return None

    def message(self, *, flat_label: str = 'Flat') -> str:
        parts: list[str] = []
        details: list[str] = []
        if self.density_counts and self.density_factor is not None:
            source = sum(a for a, _ in self.density_counts)
            made = sum(b for _, b in self.density_counts)
            if self.density_reference is not None and self.density_match is not None:
                _,target_density,_ = self.density_reference
                ratio,error = self.density_match
                target = '' if self.density_scan else f' (target {target_density:.3g}×)'
                parts.append(f'Measured density {target_density*ratio:.3g}×{target}. '
                             + f'Faces: {source} → {made}.')
                details.append(f'Typical face-area deviation from target is {error-1.:.1%}.')
            elif source:
                target = (f' (requested {self.density_factor:.4g}x)'
                          if not self.density_scan else '')
                parts.append(f'Fitted density {made/source:.3f}x{target}. Faces: {source} → {made}.')
            else:
                parts.append(f'Face-count target {self.density_factor:g}x '
                             + f'({source} → {made} faces).')
            for index, (before, after) in enumerate(self.density_sizes, 1):
                if before[0]>0:
                    region = f' (patch {index})' if len(self.density_sizes) > 1 else ''
                    details.append(f'Area-weighted median face area{region} '
                                   + f'{after[0]/before[0]:.1%} of original.')
            # A request below the bound is told the bound, whether or not the fill reached it.
            if self.density_minimum and source*self.density_factor < self.density_minimum:
                parts.append(f'The fixed rims require at least {self.density_minimum} quads.')
            elif self.density_minimum == made:
                parts.append('Reached the fixed-rim quad minimum.')
        if self.fitted_loops is not None:
            unit = 'loop' if self.fitted_loops == 1 else 'loops'
            parts.append(f'Inset {self.fitted_loops} {unit}.')
        if self.coarse_used:
            used = ', '.join(str(value) for value in sorted(set(self.coarse_used)))
            parts.append(f'Adaptive Fill used coarseness {used}' + (' (chosen automatically).'
                if self.coarse_auto else
                f' (requested {self.coarse_spacing}).' if self.coarse_fallback else '.'))
        if self.material_coarse_retained:
            if self.coarse_auto and self.coarse_start is not None:
                parts.append(f'Auto tried coarseness {self.coarse_start} and kept the source connectivity.')
            else:
                parts.append('Material-preserving fill kept the source connectivity.')
        if self.conformed > 0:
            unit = 'vertex' if self.conformed == 1 else 'vertices'
            parts.append(f'Aligned {self.conformed} mirrored rim {unit} with the selected rim.')
        if self.spatial_relax:
            parts.append('Relaxed the band in 3D with both borders fixed.')
        if self.outside > 0:
            unit = 'point' if self.outside == 1 else 'points'
            parts.append(f'{self.outside} {unit} used original faces outside the source patch.')
        summary = ' '.join(part for part in (self.warning(flat_label=flat_label), *parts) if part)
        return '\n'.join(section for section in (summary, ' '.join(details)) if section)

    def failure_message(self, error: ValueError, *, flat_label: str = 'Flat') -> str:
        reason = str(error)
        # Projection being enabled does not identify it as the failing stage:
        # required exterior repair and final constraint checks run afterward. With the
        # reach at 0 every point misses by choice, so the hint would always appear.
        if self.missed > 0 and self.projection_started:
            unit = 'point' if self.missed == 1 else 'points'
            reason = reason.rstrip()
            reason += ('' if reason.endswith(('.', '!', '?')) else '.') + (
                f' {self.missed} {unit} missed the surface during projection. '
                + f'{flat_label} skips projection.')
        return reason

    def restore(self, saved: 'ProjectionStatus') -> None:
        """Restore a refused attempt's status, preserving the caller's object.

        Every field is copied. The closing comparison fails when a field added later is
        missing here and would have kept a refused attempt's value.
        """
        self.seam_axes = saved.seam_axes
        self.candidate_projection = saved.candidate_projection
        self.fitted_loops = saved.fitted_loops
        self.loops,self.density_scan = saved.loops,saved.density_scan
        self.inset_reference,self.inset_relax = saved.inset_reference,saved.inset_relax
        self.inset_reference_scope = saved.inset_reference_scope
        self.relax_surface = saved.relax_surface
        self.scored_relaxation = saved.scored_relaxation
        self.inset_density = saved.inset_density
        self.density_sizes = saved.density_sizes
        self.density_minimum = saved.density_minimum
        self.density_factor, self.density_counts = saved.density_factor, saved.density_counts
        self.density_reference, self.density_match = saved.density_reference, saved.density_match
        self.density_unit_area = saved.density_unit_area
        self.density_image_counts = saved.density_image_counts
        self.density_recovery = saved.density_recovery
        self.surface_spacing = saved.surface_spacing
        self.coarse_spacing, self.coarse_auto = saved.coarse_spacing, saved.coarse_auto
        self.coarse_start, self.coarse_fallback = saved.coarse_start, saved.coarse_fallback
        self.coarse_used = list(saved.coarse_used)
        self.material_coarse_retained = saved.material_coarse_retained
        self.guided_search, self.search_limited = saved.guided_search, saved.search_limited
        self.projection_started = saved.projection_started
        self.spatial_relax = saved.spatial_relax
        self.relaxation_fraction = saved.relaxation_fraction
        self.flattening_fraction = saved.flattening_fraction
        self.projection_fraction = saved.projection_fraction
        self.adapted_faces, self.preserved_faces = saved.adapted_faces, saved.preserved_faces
        self.triangles, self.outside, self.missed = saved.triangles, saved.outside, saved.missed
        self.original_disabled, self.dome_disabled = saved.original_disabled, saved.dome_disabled
        self.empty_hole = saved.empty_hole
        self.folded_source = saved.folded_source
        self.included_faces, self.repair_faces = saved.included_faces, saved.repair_faces
        self.alternate_layout, self.conformed = saved.alternate_layout, saved.conformed
        assert self == saved, 'ProjectionStatus.restore omits a field'

    def snapshot(self) -> 'ProjectionStatus':
        """An independent copy of this status, for results that outlive the operation."""
        return replace(self, coarse_used=list(self.coarse_used), inset_reference_scope=None)


@dataclass(frozen=True)
class ProjectedCandidate:
    patch: Patch
    missed: int = 0
    outside: int = 0
    valid: bool = True
    validated: bool = False  # Mapping already checked physical geometry and physical symmetry.


@dataclass(frozen=True)
class MappedProjection:
    project: Callable[[Patch], Patch | None]
    owned: Callable[[NativeExpansion], NativeExpansion | None] | None = None
    preview: Callable[[Patch], Patch | None] | None = None
    chart: NativeSurfaceCoordinates | None = None
    strength: float = 1.
    pullback: Callable[[tuple[Point, ...],tuple[Point, ...],float | None],
                       tuple[Point, ...]] | None = None
    sample: Callable[[tuple[Point, ...],float | None],list[tuple[Point,Point] | None]] | None = None
    working_keys: frozenset[int] | None = frozenset()

    @property
    def keys(self) -> frozenset[int]:
        return (self.working_keys if self.working_keys is not None else
                frozenset() if self.chart is None else frozenset(self.chart.keys()))

    def with_boundary(self, ring: tuple[Point, ...] | NativeSearchBoundary,
                      deadline: float | None) -> 'MappedProjection | None':
        """Share the source domain while pinning an even remainder's own physical boundary."""
        if self.chart is None:
            return self  # The supported fallback mapper reads Patch.boundary directly.
        def seconds() -> float | None:
            return remaining_seconds(deadline)
        with native_call('mapping a mixed-fill boundary', failure=True):
            chart = (self.chart.with_boundary(ring,self.strength,seconds())
                     if isinstance(ring,tuple) else
                     ring.with_mapping(self.chart,self.strength,seconds()))
        if chart is None:
            return None
        count = len(ring) if isinstance(ring,tuple) else ring.count
        def mapped(patch: Patch, validate: bool) -> Patch | None:
            with native_call('mapping a mixed-fill candidate', failure=True):
                result = (chart.project if validate else chart.preview)(patch.points, patch.faces,
                                                                        self.strength, seconds())
            if result is None:
                return None
            points,faces = result
            return Patch.from_geometry(count, points, faces)
        def owned(candidate: NativeExpansion) -> NativeExpansion | None:
            with native_call('mapping a mixed-fill candidate', failure=True):
                return chart.project_expansion(candidate,self.strength,seconds())
        def project(patch: Patch) -> Patch | None:
            return mapped(patch,True)
        def preview(patch: Patch) -> Patch | None:
            return mapped(patch,False)
        return replace(self,project=project,owned=owned,preview=preview,chart=chart)

    def __call__(self, patch: Patch) -> ProjectedCandidate:
        mapped = self.project(patch)
        return ProjectedCandidate(patch if mapped is None else mapped, valid=mapped is not None,
                                  validated=True)


@dataclass(frozen=True)
class RetainedProjection:
    project: Callable[[Patch], ProjectedCandidate]
    owned: Callable[[NativeExpansion], tuple[NativeExpansion,int] | None]
    polish: Callable[[NativeExpansion,Outside | NativeSearchBoundary,float | None],
                     tuple[NativeExpansion,tuple[FlowMetrics,tuple[float,float,float]],int,int]
                     | None] | None = None
    native: NativeGoalProjection | None = None

    def __call__(self, patch: Patch) -> ProjectedCandidate:
        return self.project(patch)


@dataclass
class SurfaceGuide:
    _tree: batch_surface.Fallback
    fallback: batch_surface.Fallback
    normal: Vector
    distance: float
    native: NativeSurfaceProjector | None = None

    @classmethod
    def from_owned(cls, native: NativeSurfaceProjector, normal: Vector,
                   acquire: Callable[[],tuple[BVHTree,batch_surface.Fallback,float]]
                   ) -> 'SurfaceGuide':
        legacy = cache(acquire)
        return cls(lambda:legacy()[0],lambda:batch_surface.resolve(legacy()[1]),normal,
                   native.distance,native)

    @property
    def tree(self) -> BVHTree:
        return batch_surface.resolve(self._tree)

    @classmethod
    def from_source(cls, source: mesh_snapshot.Snapshot, faces: tuple[int, ...],
                    boundary: list[Vector], factor: float, *, normal: Vector | None = None,
                    local_only: bool = False, deadline: float | None = None,
                    native_mesh: NativeMesh | None = None) -> 'SurfaceGuide':
        """Build an immutable projector from owned geometry, without reading its source mesh."""
        if normal is None:
            normal = (boundary[1]-boundary[0]).cross(boundary[2]-boundary[1]).normalized()
        return cls.from_arrays(source.positions, source.face_offsets, source.corner_vertices,
                               source.flags['.hide_vert'], source.flags['.hide_poly'],
                               np.array(faces,dtype=np.int32), boundary, factor, normal,
                               local_only, deadline=deadline, native_mesh=native_mesh)

    @classmethod
    def from_arrays(cls, positions: Floats, offsets: Integers, corners: Integers,
                    hidden_vertices: Flags, hidden_faces: Flags, region: Integers,
                    boundary: list[Vector], factor: float, normal: Vector, local_only: bool, *,
                    deadline: float | None = None,
                    native_mesh: NativeMesh | None = None) -> 'SurfaceGuide':
        @cache
        def legacy() -> tuple[BVHTree,batch_surface.Fallback,float]:
            return batch_surface.capture(positions, offsets, corners, hidden_vertices,
                                         hidden_faces, region, boundary, factor, normal, local_only)
        engine = current_engine() if using_native() else None
        if engine is None:
            tree,fallback,distance = legacy()
            return cls(tree,fallback,normal,distance)
        seconds = (
            remaining_seconds(deadline))
        arguments = (hidden_vertices.view(np.uint8), hidden_faces.view(np.uint8),
                     integer_list(np.unique(region)), [(p.x,p.y,p.z) for p in boundary],
                     (normal.x,normal.y,normal.z), factor, local_only, seconds)
        with native_call('preparing the surface projector'):
            native = (native_mesh.surface_projector(*arguments) if native_mesh is not None else
                      engine.SurfaceProjector(positions,offsets,corners,*arguments))
        return cls.from_owned(native,normal,legacy)

    def project[K](self, flat: dict[K, Vector], strength: float,
                   status: ProjectionStatus | None = None, *,
                   check: Callable[[], None] = lambda: None,
                   deadline: float | None = None) -> dict[K, Vector]:
        check()
        if strength == 0:
            return {v: co.copy() for v, co in flat.items()}
        result: dict[K, Vector] = {}
        if status is None:
            status = ProjectionStatus()
        status.projection_started = self.distance > 0
        if self.native is not None and using_native():
            seconds = remaining_seconds(deadline)
            with native_call('projecting onto the source surface'):
                points,missed,outside = self.native.project([(p.x,p.y,p.z) for p in flat.values()],
                                                            strength, seconds)
            check()
            status.missed += missed
            status.outside += outside
            return {v:Vector(p) for v,p in zip(flat,points,strict=True)}
        attempts = 1 if self.fallback is self.tree else 2
        for index, (vertex, position) in enumerate(flat.items()):
            if index % 256 == 0:
                check()
            if self.distance == 0:
                status.missed += 1
                result[vertex] = position.copy()
                continue
            hits: list[Vector] = []
            for attempt in range(attempts):
                source = self.tree if attempt == 0 else batch_surface.resolve(self.fallback)
                for direction in (self.normal, -self.normal):
                    hit, _, _, _ = source.ray_cast(position, direction, self.distance)
                    if hit is not None:
                        hits.append(hit)
                if len(hits) > 0:
                    if attempt > 0:
                        status.outside += 1
                    break
            if len(hits) == 0:
                status.missed += 1
                result[vertex] = position.copy()
                continue
            hit = min(hits, key=lambda p: (p - position).length_squared)
            result[vertex] = position + (hit - position) * strength
        return result


@dataclass
class DomeGuide:
    """A parabolic cap with a level rim and the original seed's signed center height."""
    center: Vector
    normal: Vector
    radius_squared: float
    height: float
    boundary: tuple[Vector, ...] = ()
    _native: NativeDomeProjector | None = field(default=None,init=False,repr=False,compare=False)
    _native_engine: Engine | None = field(default=None,init=False,repr=False,compare=False)
    _native_key: tuple[Point,Point,float,float,tuple[Point, ...]] | None = field(
        default=None,init=False,repr=False,compare=False)

    @classmethod
    def from_owned(cls, native: NativeDomeProjector,
                   parameters: tuple[Point,Point,float,float,list[Point]]) -> 'DomeGuide':
        center,normal,radius,height,boundary = parameters
        result = cls(Vector(center),Vector(normal),radius,height,tuple(Vector(p) for p in boundary))
        result._native,result._native_engine = native,current_engine()
        result._native_key = center,normal,radius,height,tuple(boundary)
        return result

    def native_for(self, deadline: float | None) -> NativeDomeProjector | None:
        engine = current_engine() if using_native() else None
        if engine is None:
            return None
        key = ((self.center.x,self.center.y,self.center.z),
               (self.normal.x,self.normal.y,self.normal.z),self.radius_squared,self.height,
               tuple((p.x,p.y,p.z) for p in self.boundary))
        if self._native is None or self._native_engine is not engine or self._native_key != key:
            with native_call('preparing the dome goal', failure=True):
                self._native = engine.DomeProjector(*key,
                    remaining_seconds(deadline))
            self._native_key,self._native_engine = key,engine
        return self._native

    @classmethod
    def capture[K](cls, boundary: dict[K, Vector], seed: Vector) -> 'DomeGuide':
        points = list(boundary.values())
        center = sum(points, Vector()) / len(points)
        normal = (points[1] - points[0]).cross(points[2] - points[1]).normalized()
        radius_squared = sum((p - center).length_squared for p in points) / len(points)
        return cls(center, normal, radius_squared, (seed - center).dot(normal))

    def project[K](self, flat: dict[K, Vector], strength: float,
                   _status: ProjectionStatus | None = None, *,
                   check: Callable[[], None] = lambda: None,
                   deadline: float | None = None) -> dict[K, Vector]:
        check()
        check_deadline(deadline,'projecting onto the dome')
        native = self.native_for(deadline)
        if native is not None:
            with native_call('projecting onto the dome', failure=True):
                points = native.project([(p.x,p.y,p.z) for p in flat.values()],strength,
                    remaining_seconds(deadline))
            check()
            return {v:Vector(p) for v,p in zip(flat,points,strict=True)}
        result: dict[K, Vector] = {}
        rim_tree: BVHTree | None = None
        if len(self.boundary) > 0:
            # Vertical triangles give exact distance to the border for points in
            # its plane, using Blender's spatial index instead of points x edges.
            points = [co for a, b in zip(self.boundary, self.boundary[1:] + self.boundary[:1])
                      for co in (a, b, b + self.normal * self.radius_squared**.5)]
            rim_tree = BVHTree.FromPolygons([tuple(co) for co in points],
                                            [(i, i+1, i+2) for i in range(0, len(points), 3)],
                                            all_triangles=True)
        for index, (vertex, position) in enumerate(flat.items()):
            if index % 256 == 0:
                check()
            offset = position - self.center
            radial = offset - self.normal * offset.dot(self.normal)
            if rim_tree is not None:
                _, _, _, distance = rim_tree.find_nearest(position)
                assert distance is not None
                radius = radial.length + distance
                fraction = 1 - radial.length_squared / (radius * radius) if radius > 0 else 0
            else:
                fraction = max(0.0, 1 - radial.length_squared / self.radius_squared)
            result[vertex] = position + self.normal * (self.height * strength * fraction)
        return result
