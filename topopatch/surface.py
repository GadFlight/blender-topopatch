# SPDX-License-Identifier: CC0-1.0
"""Capture a source surface and blend bounded bidirectional projection with a flat goal."""
from dataclasses import dataclass, field, replace
from collections.abc import Callable, Generator, Iterable
from contextlib import contextmanager
from typing import Literal
from contextvars import ContextVar
from itertools import chain
from math import sqrt
from mathutils import Vector
from mathutils.bvhtree import BVHTree
import numpy as np
from . import fill_score, mesh_snapshot
from . import batch_geometry, batch_surface
from .adaptive_topology import FlowScore,Patch,Point
from .analysis_engine import RelaxSurface
from .batch_arrays import Floats, Integers, Flags, integer_list
from .batch_data import MeshData, Surface
from .geometry_core import check_deadline, triangle_indices
from .mesh_utils import RefusedInput

type GoalShape = Literal['FLAT', 'ORIGINAL', 'DOME']

# Fitted face widths for fills without the Surface Tolerance control. The engine's
# default in native/src/budget.rs must match.
STANDARD_TOLERANCE = 1.
surface_tolerance: ContextVar[float] = ContextVar('surface_tolerance',default=STANDARD_TOLERANCE)
project_rows: ContextVar[bool] = ContextVar('project_rows',default=False)


@contextmanager
def projection_scope(required: bool) -> Generator[None]:
    token=project_rows.set(required)
    try:
        yield
    finally:
        project_rows.reset(token)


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


@dataclass(frozen=True)
class FitSurface:
    source: Surface
    count: int

    @classmethod
    def capture(cls, data: MeshData, faces: set[int] | frozenset[int]) -> 'FitSurface':
        vertices = sorted({v for f in faces for v in integer_list(data.corners(f))})
        return cls(triangle_source(data,faces,vertices),len(faces))

    def rank(self, patch: Patch, target: float | None, cost: float, deadline: float | None) -> fill_score.Rank:
        gap = sampled_gap(patch,self.source,deadline)
        limit = surface_tolerance.get()*sqrt(self.source.area/len(patch.faces))
        return fill_score.Rank.measured(max(0.,gap/limit-1.),target,len(patch.faces),cost,
                                        gap/sqrt(self.source.area/self.count),surface_tolerance.get())


def weighted(source: FitSurface | None, patch: Patch, flow: FlowScore, deadline: float | None,
             stage: str,target: float,miss: float,extra: float=0.) -> tuple[float,Patch]:
    gap=0. if source is None else sampled_gap(patch,source.source,deadline)/sqrt(source.source.area/source.count)
    result=flow.assess(patch,stage,surface_tolerance.get(),target,gap,(miss,),extra,
                       (('miss',miss),('measured',float(source is not None))))
    assert result.evidence is not None
    return result.evidence.score.key[1],result


def surface_area(source: Surface) -> float:
    return source.area


def covers(candidate: Patch,area: float,source: Surface,deadline: float | None) -> bool:
    return sampled_gap(candidate,source,deadline)<=surface_tolerance.get()*sqrt(area/len(candidate.faces))


def sampled_gap(candidate: Patch,source: Surface,deadline: float | None) -> float:
    """Sample both surfaces at tessellation corners and centroids."""
    out_tris = tuple(tri for face in candidate.faces for tri in (
        (face,) if len(face)==3 else tuple(tuple(face[i] for i in part)
            for part in triangle_indices([Vector(candidate.points[v]) for v in face]))))
    result_tree = BVHTree.FromPolygons(candidate.points,out_tris,all_triangles=True)
    def distances(samples: Iterable[Vector], tree: BVHTree) -> Iterable[float]:
        for k,sample in enumerate(samples):
            if k%64==0:
                check_deadline(deadline,'checking source surface coverage')
            distance = tree.find_nearest(sample)[3]
            yield float("inf") if distance is None else distance

    points = tuple(map(Vector,candidate.points))
    corners = (points[i] for i in sorted({i for tri in out_tris for i in tri}))
    centroids = ((points[a]+points[b]+points[c])/3 for a,b,c in out_tris)
    return max(chain(distances(source.samples,result_tree),distances(chain(corners,centroids),source.tree)),
               default=0.)


AUTOMATIC_COARSE_START = 20  # Highest level automatic coarseness tries, before rim capping.


# The goal and projection interfaces still take a strength. No operator requests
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
    density_scale: float = 1.  # Convert count ratios to displayed Density during a walk.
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
    material_changes_used: bool = False
    coarse_fallback: bool = False
    coarse_used: list[int] = field(default_factory=list)
    guided_search: bool = False
    source_gap: float = 0.
    surface_gap: tuple[float,float] | None = None
    surface_unmeasured: bool = False
    search_limited: bool = False
    projection_started: bool = False
    spatial_relax: bool = False
    band_shape_fraction: float = 1.0
    relaxation_fraction: float = 1.0
    relaxation_refusal: str = ''
    optional_relaxation_notes: tuple[str,...] = ()
    flattening_fraction: float = 1.0
    projection_fraction: float = 1.0
    adapted_faces: int = 0
    preserved_faces: int = 0
    triangles: int = 0
    outside: int = 0
    missed: int = 0
    missed_example: tuple[Point, float] | None = None
    original_disabled: bool = False  # A patch with holes explicitly fell back to a Flat goal.
    dome_disabled: bool = False  # An empty hole has no center height, so Dome used Flat.
    empty_hole: bool = False  # At least one selected rim has no source faces inside it.
    folded_source: bool = False
    included_faces: int = 0
    hidden_border_used: bool = False
    repair_faces: int = 0
    alternate_layout: bool = False
    conformed: int = 0  # Mirrored rim vertices placed on exact reflections of the selected rim.

    def warning(self, *, triangle_fan: bool = False, flat_label: str = 'Flat') -> str:
        parts = list(self.optional_relaxation_notes)
        if self.material_changes_used:
            parts.append('Used Allow Material Boundary Changes after the preserving fill was refused.')
        if self.surface_unmeasured:
            parts.append('The search limit ended before two-way surface fit could be measured.')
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
        for fraction, step in ((self.band_shape_fraction, 'shaping'),
                               (self.relaxation_fraction, 'relaxation'),
                               (self.projection_fraction, 'projection'),
                               (self.flattening_fraction, 'flattening')):
            if fraction == 0 and step=='relaxation' and self.relaxation_refusal:
                parts.append(f'Skipped relaxation. {self.relaxation_refusal.rstrip(".")}.')
            elif fraction == 0 and step=='relaxation' and self.search_limited:
                parts.append('Published the unrelaxed fill. The search ended before a relaxed version passed validation.')
            elif fraction == 0:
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
        if self.hidden_border_used:
            parts.append('Kept the border against hidden faces fixed.')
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
        if self.surface_gap is not None:
            gap,target=self.surface_gap
            parts.append(f'Sampled surface gap {gap:.4g} mesh units (fit target {target:.4g}).')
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
            requested = (f' (requested {self.loops})' if self.loops>=0 and
                         self.loops!=self.fitted_loops else '')
            parts.append(f'Inset {self.fitted_loops} {unit}{requested}.')
        if self.coarse_used:
            used = ', '.join(str(value) for value in sorted(set(self.coarse_used)))
            parts.append(f'Adaptive Fill used coarseness {used}' + (' (chosen automatically).'
                if self.coarse_auto else
                f' (requested {self.coarse_spacing}).' if self.coarse_fallback else '.'))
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

    def record_projection_evidence(self, error: RefusedInput) -> None:
        # Projection can precede an unrelated refusal, so its counts belong in Details.
        if not self.projection_started:
            return
        details = [error.diagnostic]
        if self.missed > 0:
            unit = 'point' if self.missed == 1 else 'points'
            details.append(f'{self.missed} {unit} missed the surface during projection.')
            if self.missed_example is not None:
                (x,y,z), reach = self.missed_example
                details.append(f'One attempted point missed at ({x:.6e}, {y:.6e}, {z:.6e}) '
                               + f"in the object's local coordinates. Projection searched {reach:.6e} "
                               + 'mesh units in each direction.')
        if self.outside > 0:
            unit = 'point' if self.outside == 1 else 'points'
            details.append(f'{self.outside} {unit} projected onto original faces outside the selected patch.')
        error.diagnostic='\n'.join(filter(None,details))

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
        self.density_scale = saved.density_scale
        self.density_image_counts = saved.density_image_counts
        self.density_recovery = saved.density_recovery
        self.surface_spacing = saved.surface_spacing
        self.coarse_spacing, self.coarse_auto = saved.coarse_spacing, saved.coarse_auto
        self.coarse_start, self.coarse_fallback = saved.coarse_start, saved.coarse_fallback
        self.coarse_used = list(saved.coarse_used)
        self.material_changes_used = saved.material_changes_used
        self.source_gap=saved.source_gap
        self.surface_gap=saved.surface_gap
        self.surface_unmeasured=saved.surface_unmeasured
        self.guided_search, self.search_limited = saved.guided_search, saved.search_limited
        self.projection_started = saved.projection_started
        self.band_shape_fraction = saved.band_shape_fraction
        self.spatial_relax = saved.spatial_relax
        self.relaxation_fraction = saved.relaxation_fraction
        self.relaxation_refusal = saved.relaxation_refusal
        self.optional_relaxation_notes = saved.optional_relaxation_notes
        self.flattening_fraction = saved.flattening_fraction
        self.projection_fraction = saved.projection_fraction
        self.adapted_faces, self.preserved_faces = saved.adapted_faces, saved.preserved_faces
        self.triangles, self.outside, self.missed = saved.triangles, saved.outside, saved.missed
        self.missed_example = saved.missed_example
        self.original_disabled, self.dome_disabled = saved.original_disabled, saved.dome_disabled
        self.empty_hole = saved.empty_hole
        self.folded_source = saved.folded_source
        self.included_faces, self.repair_faces = saved.included_faces, saved.repair_faces
        self.hidden_border_used = saved.hidden_border_used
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


@dataclass
class SurfaceGuide:
    _tree: batch_surface.Fallback
    fallback: batch_surface.Fallback
    normal: Vector
    distance: float

    @property
    def tree(self) -> BVHTree:
        return batch_surface.resolve(self._tree)

    @classmethod
    def from_source(cls, source: mesh_snapshot.Snapshot, faces: tuple[int, ...],
                    boundary: list[Vector], factor: float, *, normal: Vector | None = None,
                    local_only: bool = False) -> 'SurfaceGuide':
        """Build an immutable projector from owned geometry, without reading its source mesh."""
        if normal is None:
            normal = (boundary[1]-boundary[0]).cross(boundary[2]-boundary[1]).normalized()
        return cls.from_arrays(source.positions, source.face_offsets, source.corner_vertices,
                               source.flags['.hide_vert'], source.flags['.hide_poly'],
                               np.array(faces,dtype=np.int32), boundary, factor, normal,
                               local_only)

    @classmethod
    def from_arrays(cls, positions: Floats, offsets: Integers, corners: Integers,
                    hidden_vertices: Flags, hidden_faces: Flags, region: Integers,
                    boundary: list[Vector], factor: float, normal: Vector,
                    local_only: bool) -> 'SurfaceGuide':
        tree,fallback,distance = batch_surface.capture(
            positions, offsets, corners, hidden_vertices, hidden_faces, region, boundary, factor,
            normal, local_only)
        return cls(tree,fallback,normal,distance)

    def project[K](self, flat: dict[K, Vector], strength: float,
                   status: ProjectionStatus | None = None, *,
                   check: Callable[[], None] = lambda: None,
                   deadline: float | None = None) -> dict[K, Vector]:
        check()
        check_deadline(deadline,'projecting onto the source surface')
        if strength == 0:
            return {v: co.copy() for v, co in flat.items()}
        result: dict[K, Vector] = {}
        if status is None:
            status = ProjectionStatus()
        status.projection_started = self.distance > 0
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
                if status.missed_example is None:
                    status.missed_example = (position.x, position.y, position.z),self.distance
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

    @classmethod
    def capture[K](cls, boundary: dict[K, Vector], seed: Vector) -> 'DomeGuide':
        points = list(boundary.values())
        center = sum(points, Vector()) / len(points)
        normal = (points[1] - points[0]).cross(points[2] - points[1]).normalized()
        radius_squared = sum((p - center).length_squared for p in points) / len(points)
        return cls(center, normal, radius_squared, (seed - center).dot(normal))

    @classmethod
    def around(cls, center: Vector, normal: Vector, rim: tuple[Vector,...],
               source: Iterable[Vector]) -> 'DomeGuide':
        """The cap over a flat rim, as high as the source point nearest the center's axis."""
        seed = min(source, key=lambda p: (p-center).cross(normal).length_squared)
        radii = [(p-center).length_squared for p in rim]
        circular = max(radii)-min(radii) < max(radii)*2e-5
        return cls(center, normal, sum(radii)/len(radii), (seed-center).dot(normal),
                   () if circular else rim)

    def project[K](self, flat: dict[K, Vector], strength: float,
                   _status: ProjectionStatus | None = None, *,
                   check: Callable[[], None] = lambda: None,
                   deadline: float | None = None) -> dict[K, Vector]:
        check()
        check_deadline(deadline,'projecting onto the dome')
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
