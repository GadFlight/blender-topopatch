# SPDX-License-Identifier: CC0-1.0
"""Capture a source surface and blend bounded bidirectional projection with a flat goal."""
from dataclasses import dataclass, field, replace
from collections.abc import Callable, Collection, Generator, Iterable, Sequence
from contextlib import contextmanager
from typing import Final, Literal
from contextvars import ContextVar
from itertools import chain
from enum import Enum, auto
from math import inf, sqrt
from mathutils import Vector
from mathutils.geometry import closest_point_on_tri
from mathutils.bvhtree import BVHTree
import numpy as np
from . import mesh_snapshot
from . import batch_geometry, batch_surface
from .adaptive_topology import Geometry,Patch,Point
from .analysis_engine import NativeSurfaceFit
from .batch_arrays import Floats, Integers, Flags, integer_list
from .batch_data import MeshData, Surface, SurfaceKey
from .fill_settings import (AUTOMATIC, Automatic, Coarseness, FaceTarget, Level, Loops, Reference, Scan,
                            stored_level)
from .fill_measures import (DensityRecovery, DensityReference, FaceCounts,
                            GapExcess, ImageCounts, PhysicalFit, SizeChange, total_counts)
from .geometry_core import check_deadline, triangle_indices
from .layout_checks import Gap
from .mesh_utils import RefusedInput
from .surface_nearest import nearest_point

type GoalShape = Literal['FLAT', 'ORIGINAL', 'DOME']

# Fitted face widths for fills without the Surface Fit Target control. The default in
# native/crates/base/src/budget.rs must match.
STANDARD_TOLERANCE = 1.
surface_tolerance: ContextVar[float] = ContextVar('surface_tolerance',default=STANDARD_TOLERANCE)
# Whatever Works lets a finished fill fold where its source is smooth (`Budget::allow_folds`).
allow_folds: ContextVar[bool] = ContextVar('allow_folds',default=False)
# "Use improved (slow) shape matching" measures the gap exactly (`Budget::exact_gap`).
exact_gap: ContextVar[bool] = ContextVar('exact_gap',default=False)
project_rows: ContextVar[bool] = ContextVar('project_rows',default=False)


@dataclass(frozen=True, slots=True)
class ComposedFit:
    """A composed fill's fit to its source (native `row_source::ComposedFit`)."""
    gap: float  # The largest miss in mesh units, with the target it missed.
    target: float
    source_gap: float  # The worst gap in border edge lengths, even on a pass.
    # The fill folds where its source is smooth and Whatever Works does not allow it. A
    # fold ranks the fill after every finite miss; only publication refuses a fill that
    # still folds, because a later stage that moves its vertices can unfold it.
    folded: bool

    def excess(self) -> float:
        return float('inf') if self.folded else self.gap-self.target


class NoFit(Enum):
    """Why a fill has no measured surface fit."""
    UNMEASURED = auto()  # No measurement finished: neither the gap nor the folds are known.


# What is known about a fill's fit to its source surface. `ProjectionStatus.surface_fit` is
# the only record of a fill's gap and folds: ranking, the Density walk and finishing all
# read it, so a measurement that did not finish cannot pass for a good one. A stage that
# moves the fill's vertices replaces it (native `disk_input::SurfaceFit`).
type SurfaceFit = ComposedFit | NoFit


@contextmanager
def projection_scope(required: bool) -> Generator[None]:
    token=project_rows.set(required)
    try:
        yield
    finally:
        project_rows.reset(token)


def triangle_source(data: MeshData,faces: Iterable[int],vertices: list[int]) -> Surface:
    """Share a tessellated source within one coordinate phase and vertex order."""
    key = SurfaceKey(tuple(sorted(faces)),tuple(vertices))
    saved = data.row_surfaces.get(key)
    if saved is not None:
        return saved
    surface = data.surface(key.faces)
    source_faces = surface.polygons()
    if data.fine is not None:
        # The given vertices keep their places; those the finer surface adds follow.
        vertices = [*vertices,*sorted({v for f in source_faces for v in f}.difference(vertices))]
    offsets = np.asarray([0,*np.cumsum([len(f) for f in source_faces])],dtype=np.int32)
    local = {v:i for i,v in enumerate(vertices)}
    packed = np.asarray([local[v] for f in source_faces for v in f],dtype=np.int32)
    triangles = batch_geometry.triangles(surface.data.source.positions[vertices],offsets,packed).triangles
    tris = tuple(tuple(triangles.item(i,j) for j in range(3)) for i in range(len(triangles)))
    points = tuple((p.x,p.y,p.z) for v in vertices for p in (surface.data.point(v),))
    result = Surface(points,tris,BVHTree.FromPolygons(points,tris,all_triangles=True))
    if len(data.row_surfaces)>=8:
        del data.row_surfaces[next(iter(data.row_surfaces))]
    data.row_surfaces[key] = result
    return result


def region_surface(data: MeshData, faces: Collection[int]) -> Surface:
    """The shared tessellated source of some faces, its vertices in source order."""
    return triangle_source(data,faces,sorted({v for f in faces for v in integer_list(data.corners(f))}))


@dataclass(frozen=True)
class FitSurface:
    source: Surface

    @classmethod
    def capture(cls, data: MeshData, faces: set[int] | frozenset[int]) -> 'FitSurface':
        return cls(region_surface(data,faces))

    def excess(self, patch: Patch, deadline: float | None) -> float:
        """How far the patch's gap exceeds the Surface Fit Target, relative to the target."""
        limit = surface_tolerance.get()*sqrt(self.source.area/len(patch.faces))
        return max(0.,surface_gap(patch,self.source,deadline)/limit-1.)


def target_count(target: FaceTarget, data: MeshData, faces: Iterable[int]) -> float:
    """The face count `target` asks of a fill replacing `faces` of `data`."""
    members = set(faces)
    if target.reference is Reference.SOURCE:
        return target.factor*len(members)
    return target.factor*region_surface(data,members).border_count()


def surface_area(source: Surface) -> float:
    return source.area


def covers(candidate: Patch,area: float,source: Surface,deadline: float | None) -> bool:
    return surface_gap(candidate,source,deadline)<=surface_tolerance.get()*sqrt(area/len(candidate.faces))


# `farthest` stops refining a triangle once its upper bound lies within GAP_RELATIVE of the
# worst gap found, or within GAP_ABSOLUTE of the triangle's longest edge, or after GAP_DEPTH
# halvings, when the bound itself counts (native `surface_projector`).
GAP_RELATIVE = 1e-2
GAP_ABSOLUTE = 1e-2
GAP_DEPTH = 7

type Triangle = tuple[Vector,Vector,Vector]


@dataclass(frozen=True, slots=True)
class Measured:
    """A measured point: its distance to the surface and the nearest triangle (native
    `surface_projector::Measured`)."""
    distance: float
    triangle: int


class Unmeasured(Enum):
    BEYOND_REACH = auto()


BEYOND_REACH: Final = Unmeasured.BEYOND_REACH
"""A point the surface tree found no triangle for, at an unbounded distance."""

type Corners = tuple[Measured | Unmeasured, Measured | Unmeasured,
                     Measured | Unmeasured, Measured | Unmeasured]


def reach(point: Measured | Unmeasured) -> float:
    return float('inf') if point is BEYOND_REACH else point.distance


def farthest(triangles: Sequence[Triangle],points: Sequence[Vector],faces: Sequence[Sequence[int]],
             tree: BVHTree,deadline: float | None) -> float:
    """The largest distance from any point of `triangles` to the surface `tree` indexes: the
    one-sided Hausdorff distance (native `TriangleDistance::farthest`).

    The distance to one triangle is convex, so over a triangle it peaks at a corner. The
    distance to the whole surface is the least of those and can peak inside, where the
    nearest triangle changes. Each triangle is bounded from below by its measured corners and
    centroid and from above by its farthest corner from any one triangle nearest those points,
    and halved until the bounds agree. Triangles that cannot exceed the worst gap are never
    divided.
    """
    def measure(point: Vector) -> Measured | Unmeasured:
        _,_,index,distance = tree.find_nearest(point)
        return BEYOND_REACH if index is None or distance is None else Measured(distance,index)

    def bound(triangle: Triangle,corners: Corners) -> float:
        upper = float('inf')
        for corner in corners:
            if corner is BEYOND_REACH:
                return float('inf')
            a,b,c = (points[v] for v in faces[corner.triangle])
            upper = min(upper,max((closest_point_on_tri(p,a,b,c)-p).length for p in triangle))
        return upper

    # Each triangle's corners and centroid.
    measured: list[Corners] = []
    for k,(a,b,c) in enumerate(triangles):
        if k%64==0:
            check_deadline(deadline,'checking source surface coverage')
        measured.append((measure(a),measure(b),measure(c),measure((a+b+c)/3)))
    floor = max((reach(m) for row in measured for m in row),default=0.)
    result = floor
    visits = 0
    for root,corners in zip(triangles,measured):
        absolute = GAP_ABSOLUTE*max((root[i]-root[i-1]).length for i in range(3))
        best = floor
        stack = [(root,corners,0)]
        while stack:
            if visits%64==0:
                check_deadline(deadline,'checking source surface coverage')
            visits += 1
            triangle,corners,depth = stack.pop()
            upper = bound(triangle,corners)
            if upper<=best*(1.+GAP_RELATIVE) or upper-best<=absolute:
                continue
            if depth==GAP_DEPTH:
                best = max(best,upper)
                continue
            a,b,c = triangle
            x,y,z,_ = corners
            ab,bc,ca = (a+b)*.5,(b+c)*.5,(c+a)*.5
            p,q,r = measure(ab),measure(bc),measure(ca)
            for piece,(u,v,w) in (((a,ab,ca),(x,p,r)),((ab,b,bc),(p,y,q)),((ca,bc,c),(r,q,z)),
                                  ((ab,bc,ca),(p,q,r))):
                center = measure((piece[0]+piece[1]+piece[2])/3)
                best = max(best,reach(u),reach(v),reach(w),reach(center))
                stack.append((piece,(u,v,w,center),depth+1))
        result = max(result,best)
    return result


def surface_gap(candidate: Patch,source: Surface,deadline: float | None) -> float:
    """The worst gap between a fill and its source, both ways (native `row_source::surface_gap`).

    By default it is measured at the fill's triangle corners and centroids and at
    `source.samples`, which can miss a worse gap inside a face. With `exact_gap` it is the
    Hausdorff distance between the two surfaces, at several times the cost.
    """
    return source.checks.gaps.result(Gap(Geometry(candidate.points,candidate.faces),exact_gap.get()),
                                     len(candidate.faces),lambda: measured_gap(candidate,source,deadline))


def measured_gap(candidate: Patch,source: Surface,deadline: float | None) -> float:
    out_tris = tuple(tri for face in candidate.faces for tri in (
        (face,) if len(face)==3 else tuple(tuple(face[i] for i in part)
            for part in triangle_indices([Vector(candidate.points[v]) for v in face]))))
    if not out_tris or not source.triangles:
        return 0.
    result_tree = BVHTree.FromPolygons(candidate.points,out_tris,all_triangles=True)
    points = tuple(map(Vector,candidate.points))
    if exact_gap.get():
        corners = tuple(map(Vector,source.points))
        fill = [(points[a],points[b],points[c]) for a,b,c in out_tris]
        sheet = [(corners[a],corners[b],corners[c]) for a,b,c in source.triangles]
        return max(farthest(sheet,points,out_tris,result_tree,deadline),
                   farthest(fill,corners,source.triangles,source.tree,deadline))

    def distances(samples: Iterable[Vector], tree: BVHTree) -> Iterable[float]:
        for k,sample in enumerate(samples):
            if k%64==0:
                check_deadline(deadline,'checking source surface coverage')
            distance = tree.find_nearest(sample)[3]
            yield float("inf") if distance is None else distance

    used = (points[i] for i in sorted({i for tri in out_tris for i in tri}))
    centroids = ((points[a]+points[b]+points[c])/3 for a,b,c in out_tris)
    return max(chain(distances(source.samples,result_tree),distances(chain(used,centroids),source.tree)),
               default=0.)


def gap_faces(candidate: Patch,source: Surface,limit: float) -> set[int]:
    """The faces of a fill farther than `limit` from the source, measured both ways at the places
    `surface_gap` measures. A source point too far from the fill counts against the face nearest
    it (native `row_source::gap_faces`)."""
    triangles: list[tuple[int,int,int]] = []
    owners: list[int] = []
    points = tuple(map(Vector,candidate.points))
    for index,face in enumerate(candidate.faces):
        for i,j,k in triangle_indices([points[v] for v in face]):
            triangles.append((face[i],face[j],face[k]))
            owners.append(index)
    if not triangles or not source.triangles:
        return set()
    output = BVHTree.FromPolygons(candidate.points,triangles,all_triangles=True)
    sheet = tuple(map(Vector,source.points))
    def samples(triangle: Triangle) -> tuple[Vector,...]:
        a,b,c = triangle
        return a,b,c,(a+b+c)/3
    def beyond(triangle: Triangle,corners: Sequence[Vector],faces: Sequence[Sequence[int]],tree: BVHTree) -> bool:
        if exact_gap.get():
            return farthest([triangle],corners,faces,tree,None)>limit
        return any((distance:=tree.find_nearest(p)[3]) is None or distance>limit for p in samples(triangle))
    found = {owner for (a,b,c),owner in zip(triangles,owners)
             if beyond((points[a],points[b],points[c]),sheet,source.triangles,source.tree)}
    def charge(places: Iterable[Vector], limit: float) -> None:
        for p in places:
            _,_,index,distance = output.find_nearest(p)
            if index is not None and distance is not None and distance>limit:
                found.add(owners[index])
    if exact_gap.get():
        # The worst point can lie between a triangle's samples, so each one's face counts.
        for a,b,c in source.triangles:
            triangle = sheet[a],sheet[b],sheet[c]
            if farthest([triangle],points,triangles,output,None)>limit:
                charge(samples(triangle),-inf)
    else:
        charge(source.samples,limit)
    return found


# The goal and projection interfaces take a strength and a projection reach multiplier. No
# operator requests any other value.
FULL_STRENGTH = 1.
FULL_REACH = 1.


def density_target_count(reference: int, factor: float, scan: Scan) -> float:
    count = reference*factor
    if scan is not Scan.EXACT and np.float32(round(count)/reference)==np.float32(factor):
        return round(count)
    return count


@dataclass(frozen=True, slots=True)
class MissedPoint:
    """A point that missed the surface, in local coordinates, and how far projection searched."""
    position: Point
    reach: float


@dataclass
class ProjectionStatus:
    seam_axes: tuple[int, ...] = ()
    loops: Loops = AUTOMATIC
    fitted_loops: int | None = None
    scan: Scan = Scan.EXACT
    inset_density: bool = False
    density_factor: float | None = None  # Face-count multiplier of each original source region.
    density_reference: DensityReference | None = None
    density_unit_area: float | None = None  # Target face area at a count ratio of 1.
    density_scale: float = 1.  # Convert count ratios to displayed Density during a walk.
    density_match: PhysicalFit | None = None
    density_sizes: tuple[SizeChange, ...] = ()
    density_minimum: int = 0  # Euler lower bound summed over published quad disks.
    # Lowest fitted density the fixed rims admit: a quad disk with n rim edges has at
    # least n/2-1 faces. It describes the request, not an attempt, so `restore` leaves
    # it alone and a refused trial still reports it.
    density_floor: float = field(default=0., compare=False)
    density_counts: tuple[FaceCounts, ...] = ()
    density_image_counts: ImageCounts | None = None
    density_recovery: DensityRecovery | None = None
    coarseness: Coarseness = 1
    coarse_start: int | None = None  # Automatic start of the first region reached, if any.
    material_changes_used: bool = False
    coarse_fallback: bool = False
    coarse_used: list[Level] = field(default_factory=list)
    surface_fit: SurfaceFit = NoFit.UNMEASURED
    unfolded: int = 0  # Vertices finishing moved to remove a sharp fold (`region_finish::unfold`).
    search_limited: bool = False
    projection_started: bool = False
    spatial_relax: bool = False
    relaxation_fraction: float = 1.0
    relaxation_refusal: str = ''
    optional_relaxation_notes: tuple[str,...] = ()
    area_change: float = 0.  # How far a circle's area is from its patch's, as a share of it.
    flattening_fraction: float = 1.0
    adapted_faces: int = 0
    preserved_faces: int = 0
    triangles: int = 0
    outside: int = 0
    missed: int = 0
    missed_example: MissedPoint | None = None
    included_faces: int = 0
    hidden_border_used: bool = False
    repair_faces: int = 0
    conformed: int = 0  # Mirrored rim vertices placed on exact reflections of the selected rim.

    def warning(self, *, triangle_fan: bool = False) -> str:
        parts = list(self.optional_relaxation_notes)
        if (miss:=self.surface_miss) is not None:
            parts.append(f'The fill misses the Surface Fit Target: its largest gap is {miss.gap:.4g} '
                         + f'mesh units and the target is {miss.target:.4g}.')
        if self.material_changes_used:
            parts.append('Used Allow Material Boundary Changes after the preserving fill was refused.')
        if self.unfolded:
            unit = 'vertex' if self.unfolded == 1 else 'vertices'
            parts.append(f'Moved {self.unfolded} {unit} to remove a sharp fold.')
        if self.density_match is not None and self.scan is Scan.EXACT:
            ratio = self.density_match.ratio
            if ratio<.5 or ratio>2.:
                parts.append(f'The fill reached {ratio:.0%} of the requested density.')
        for fraction, step in ((self.relaxation_fraction, 'relaxation'),
                               (self.flattening_fraction, 'flattening')):
            if fraction == 0 and step=='relaxation' and self.relaxation_refusal:
                parts.append(f'Skipped relaxation. {self.relaxation_refusal.rstrip(".")}.')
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

    def record_surface(self, fit: NativeSurfaceFit) -> None:
        """Report the surface fit the Rust helper measured (`disk_input.rs` `SurfaceFit`)."""
        measured = fit.measured
        self.surface_fit = (ComposedFit(measured.gap,measured.target,measured.source_gap,measured.folded)
                            if measured is not None else NoFit.UNMEASURED)

    @property
    def surface_miss(self) -> GapExcess | None:
        """The worst gap and its target, when a measured gap exceeds the target."""
        fit = self.surface_fit
        return GapExcess(fit.gap,fit.target) if isinstance(fit,ComposedFit) and fit.gap>fit.target else None

    @property
    def source_gap(self) -> float | None:
        """The worst gap in border edge lengths, or None when it is unknown."""
        fit = self.surface_fit
        return fit.source_gap if isinstance(fit,ComposedFit) else None

    @property
    def known_unfolded(self) -> bool:
        """Whether the fill is known not to fold (native `SurfaceFit::unfolded`)."""
        fit = self.surface_fit
        return isinstance(fit,ComposedFit) and not fit.folded

    def measures_fine_end(self) -> bool:
        return self.inset_density and self.density_factor is not None and self.density_factor<1

    def set_density_images(self, primary: int, counts: list[int]) -> None:
        total, repeated = sum(counts),primary*len(counts)
        self.density_image_counts = (ImageCounts(total,repeated) if repeated and total!=repeated
                                     else None)

    def density_search_target(self, target: float) -> float:
        images, recovery = self.density_image_counts, self.density_recovery
        if recovery is None and images is None:
            return target
        if recovery is None:
            assert images is not None
            original,denominator,offset = images.total,images.repeated,0
        else:
            original,offset = recovery.original,recovery.offset
            denominator = original-offset if images is None else images.repeated
        count = density_target_count(original,target,self.scan)
        return max(1e-12, (count-offset)/denominator)

    def fitted_density(self) -> float | None:
        counts = total_counts(self.density_counts)
        if self.inset_density and counts.original:
            scale = self.density_reference.scale if self.density_reference is not None else 1.
            return scale*counts.made/counts.original
        return None

    def message(self) -> str:
        parts: list[str] = []
        details: list[str] = []
        if self.density_counts and self.density_factor is not None:
            counts = total_counts(self.density_counts)
            source, made = counts.original, counts.made
            if self.density_reference is not None and self.density_match is not None:
                target_density = self.density_reference.target
                match = self.density_match
                target = '' if self.scan is not Scan.EXACT else f' (target {target_density:.3g}×)'
                parts.append(f'Measured density {target_density*match.ratio:.3g}×{target}. '
                             + f'Faces: {source} → {made}.')
                details.append(f'Typical face-area deviation from target is {match.error-1.:.1%}.')
            elif source:
                target = (f' (requested {self.density_factor:.4g}x)'
                          if self.scan is Scan.EXACT else '')
                parts.append(f'Fitted density {made/source:.3f}x{target}. Faces: {source} → {made}.')
            else:
                parts.append(f'Face-count target {self.density_factor:g}x '
                             + f'({source} → {made} faces).')
            for index, sizes in enumerate(self.density_sizes, 1):
                if sizes.before.median>0:
                    region = f' (patch {index})' if len(self.density_sizes) > 1 else ''
                    details.append(f'Area-weighted median face area{region} '
                                   + f'{sizes.after.median/sizes.before.median:.1%} of original.')
            # A request below the bound is told the bound, whether or not the fill reached it.
            if self.density_minimum and source*self.density_factor < self.density_minimum:
                parts.append(f'The fixed rims require at least {self.density_minimum} quads.')
            elif self.density_minimum == made:
                parts.append('Reached the fixed-rim quad minimum.')
        if self.fitted_loops is not None:
            unit = 'loop' if self.fitted_loops == 1 else 'loops'
            requested = ('' if self.loops is AUTOMATIC or self.loops==self.fitted_loops else
                         f' (requested {self.loops})')
            parts.append(f'Inset {self.fitted_loops} {unit}{requested}.')
        if self.coarse_used:
            used = ', '.join(str(value) for value in sorted(set(map(stored_level,self.coarse_used))))
            parts.append(f'Adaptive Fill used coarseness {used}' + (' (chosen automatically).'
                if isinstance(self.coarseness,Automatic) else
                f' (requested {stored_level(self.coarseness)}).' if self.coarse_fallback else '.'))
        if self.conformed > 0:
            unit = 'vertex' if self.conformed == 1 else 'vertices'
            parts.append(f'Aligned {self.conformed} mirrored rim {unit} with the selected rim.')
        if self.spatial_relax:
            parts.append('Relaxed the band in 3D with both borders fixed.')
        if self.outside > 0:
            unit = 'point' if self.outside == 1 else 'points'
            parts.append(f'{self.outside} {unit} used original faces outside the source patch.')
        summary = ' '.join(part for part in (self.warning(), *parts) if part)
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
                (x,y,z), reach = self.missed_example.position, self.missed_example.reach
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
        self.fitted_loops = saved.fitted_loops
        self.loops,self.scan = saved.loops,saved.scan
        self.inset_density = saved.inset_density
        self.density_sizes = saved.density_sizes
        self.density_minimum = saved.density_minimum
        self.density_factor, self.density_counts = saved.density_factor, saved.density_counts
        self.density_reference, self.density_match = saved.density_reference, saved.density_match
        self.density_unit_area = saved.density_unit_area
        self.density_scale = saved.density_scale
        self.density_image_counts = saved.density_image_counts
        self.density_recovery = saved.density_recovery
        self.coarseness = saved.coarseness
        self.coarse_start, self.coarse_fallback = saved.coarse_start, saved.coarse_fallback
        self.coarse_used = list(saved.coarse_used)
        self.material_changes_used = saved.material_changes_used
        self.surface_fit=saved.surface_fit
        self.unfolded=saved.unfolded
        self.search_limited = saved.search_limited
        self.projection_started = saved.projection_started
        self.spatial_relax = saved.spatial_relax
        self.relaxation_fraction = saved.relaxation_fraction
        self.relaxation_refusal = saved.relaxation_refusal
        self.optional_relaxation_notes = saved.optional_relaxation_notes
        self.area_change = saved.area_change
        self.flattening_fraction = saved.flattening_fraction
        self.adapted_faces, self.preserved_faces = saved.adapted_faces, saved.preserved_faces
        self.triangles, self.outside, self.missed = saved.triangles, saved.outside, saved.missed
        self.missed_example = saved.missed_example
        self.included_faces, self.repair_faces = saved.included_faces, saved.repair_faces
        self.hidden_border_used = saved.hidden_border_used
        self.conformed = saved.conformed
        assert self == saved, 'ProjectionStatus.restore omits a field'

    def snapshot(self) -> 'ProjectionStatus':
        """An independent copy of this status, for results that outlive the operation."""
        return replace(self, coarse_used=list(self.coarse_used))


@dataclass
class SurfaceGuide:
    _tree: batch_surface.Fallback
    fallback: batch_surface.Fallback
    normal: Vector
    distance: float
    ends: Callable[[], batch_surface.OpenEdges]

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
        captured = batch_surface.capture(
            positions, offsets, corners, hidden_vertices, hidden_faces, region, boundary, factor,
            normal, local_only)
        return cls(captured.local,captured.fallback,normal,captured.distance,captured.ends)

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
                    status.missed_example = MissedPoint((position.x, position.y, position.z),
                                                        self.distance)
                result[vertex] = position.copy()
                continue
            hit = min(hits, key=lambda p: (p - position).length_squared)
            result[vertex] = position + (hit - position) * strength
        return result


    def follow[K](self, moved: dict[K, Vector], status: ProjectionStatus, *,
                  deadline: float | None = None) -> dict[K, Vector]:
        """Return points that started on the surface and moved a little back to it (native
        `SurfaceProjector::follow`).

        Each returns along the projection direction, so a circle stays one as seen that way. That
        ray misses a wall it runs along and lands on whatever lies behind, so where some of the
        surface is over `STEEP` times nearer than the hit, the point takes its nearest place there.
        A point past an open edge stays where it is and counts as missed."""
        result = self.project(moved,1.,status,deadline=deadline)
        tree = batch_surface.resolve(self.fallback)
        rounding = self.distance*ON_SURFACE
        status.missed,status.missed_example = 0,None
        for index,(key,p) in enumerate(moved.items()):
            if index%256==0:
                check_deadline(deadline,'following the source surface')
            along = (result[key]-p).length
            near = nearest_point(tree,p)
            location,gap = near.location,near.distance
            if location is None or gap is None or near.index is None:
                continue
            stayed = along<=rounding<gap
            if not stayed and along<=STEEP*gap+rounding:
                continue
            if gap>self.distance or gap>rounding and self.ends().ends_at(location,near.index,rounding):
                result[key] = p.copy()
                status.missed += 1
                if status.missed_example is None:
                    status.missed_example = MissedPoint((p.x,p.y,p.z),self.distance)
            else:
                result[key] = location
        return result


# How many times nearer than a ray's hit the surface may be before the hit is taken for something
# behind a wall: that of a slope of 75 degrees (native `surface_projector::STEEP`).
STEEP = 4.
# The part of a guide's reach within which a point is on the surface (native `ON_SURFACE`).
ON_SURFACE = 1e-4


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
    def around(cls, center: Vector, normal: Vector, rim: tuple[Vector,...], height: float) -> 'DomeGuide':
        """The cap `height` over the center of a flat rim."""
        radii = [(p-center).length_squared for p in rim]
        circular = max(radii)-min(radii) < max(radii)*2e-5
        return cls(center, normal, sum(radii)/len(radii), height,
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
