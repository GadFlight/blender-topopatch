# SPDX-License-Identifier: CC0-1.0
"""Keep a selected disk's boundary identity, surface centroid and actual face area."""
from dataclasses import dataclass
from typing import override

from math import sqrt, tau
import numpy as np
from mathutils import Vector
from .geometry_core import remaining_seconds, native_call
from .geometry import CircleRetry, check_deadline
from .selection_goal import centered_points
from .surface import GoalShape, ProjectionStatus, SurfaceGuide
from .batch_boundary import native_refusal
from .batch_arrays import Maps, Floats
from .batch_data import FACE_SELECT, MeshData, Integers, SelectMode, integer_list
from . import batch_region_input
from .batch_regions import Selection
from . import batch_region_resolve
from .symmetric_regions import MaskMapping, OrbitOrder, project_correspondence
from . import batch_area
from . import batch_measure
from .analysis_engine import (NativeCircled, NativeCirclePatch, NativeDensityBrowser,
                              NativeRegionContext, NativeSourceMaps)


@dataclass(eq=False)
class ExactPatch:
    ring_indices: list[int]
    face_indices: set[int]
    _targets: dict[int, Vector] | None
    center: Vector
    area: float
    seed: int
    native: NativeCirclePatch | None = None

    @override
    def __eq__(self, other: object) -> bool:
        if not isinstance(other,ExactPatch):
            return NotImplemented
        return ((self.ring_indices,self.face_indices,self.center,self.area,self.seed,self.targets)
                ==(other.ring_indices,other.face_indices,other.center,other.area,other.seed,other.targets))

    @property
    def targets(self) -> dict[int,Vector]:
        if self._targets is None:
            assert self.native is not None
            self._targets = dict(zip(self.ring_indices,map(Vector,self.native.targets())))
        return self._targets


@dataclass
class Resolution:
    """The circle patch a Rust helper call resolved from the selection, for the caller's
    report; Python Code Only resolves it beforehand with `selected_patch`."""
    patch: ExactPatch | None = None


def native_patch(owned: NativeCirclePatch) -> ExactPatch:
    return ExactPatch(owned.ring, set(owned.faces), None, Vector(owned.center), owned.area, owned.seed, owned)


def circle_request(interior: str, goal: GoalShape = 'FLAT', *, constrained: bool = False,
                   replacement: bool = False, relax: bool = False, layers: int = 0,
                   tangent: bool = False) -> dict[str, object]:
    """A TopoCircle request for `RegionContext.circle` (`region_circle.rs`), which resolves the
    patch from the selection as `selected_patch` does."""
    return {'interior': interior, 'goal': goal, 'constrained': constrained,
            'replacement': replacement, 'relax': relax, 'layers': layers, 'tangent': tangent,
            'fill': None}


def native_circle(context: NativeRegionContext, request: dict[str, object],
                  maps: NativeSourceMaps, deadline: float | None, *,
                  select_mode: SelectMode = FACE_SELECT,
                  slots: Integers | None = None,
                  browser: NativeDensityBrowser | None = None) -> NativeCircled:
    """A TopoCircle request's one Rust helper call."""
    return context.circle(request, select_mode, maps, slots, browser, remaining_seconds(deadline))


# How each patch stage of a Circle request reports its failure (`selected_patch`).
PATCH_STAGES = {'finding selected patches': False, 'routing the circle boundary': False,
                'matching mirrored regions': False, 'preparing the selected circle patch': True}


def take_patch(circled: NativeCircled, resolution: Resolution | None = None) -> ExactPatch:
    """Raise a failure of the request's patch stages, else return the patch it resolved."""
    failure = circled.failure
    if failure is not None and circled.stage in PATCH_STAGES:
        retry = PATCH_STAGES[circled.stage]
        with native_call(circled.stage, retry=retry,
                         refusal=None if retry else native_refusal):
            raise failure
    assert circled.patch is not None, 'A TopoCircle request past its patch stages has its patch'
    patch = native_patch(circled.patch)
    if resolution is not None:
        resolution.patch = patch
    return patch


def selected_patch(data: MeshData, reflections: Maps = (), *,
                   deadline: float | None = None, replacement: bool = False) -> ExactPatch:
    """Coordinate circles can measure enclosed faces whose vertices already lie on the selected rim.

    Python Code Only; the Rust helper resolves the patch inside its Circle call."""
    check_deadline(deadline, 'measuring the selected circle patch')
    try:
        owned = batch_region_resolve.selected(data, deadline, allow_holes=False,
                                              allow_hidden_border=False,coordinate_circle=not replacement)
    except CircleRetry:
        if any(data.source.flags['.select_poly'] & ~data.source.flags['.hide_poly']):
            raise
        owned = batch_region_input.circle_regions(data, deadline)
    if not owned:
        raise CircleRetry('Select a filled surface patch or its closed boundary.')
    first = next(iter(owned))
    ring_ids, face_ids = first.ring, first.faces
    if len(owned) > 1:
        batch_region_input.require_images(Selection(data), owned, reflections, deadline, replacement=replacement)
    return prepare(data, list(ring_ids), set(face_ids), deadline=deadline)


def prepare(data: MeshData, ring_ids: list[int], face_ids: set[int], *,
            deadline: float | None = None) -> ExactPatch:
    """Measure and fit an already resolved region, using only retained source rows."""
    check_deadline(deadline, 'preparing the selected circle patch')
    measured = batch_measure.surface(data, tuple(face_ids), deadline)
    area = measured.face_area
    targets = dict(zip(ring_ids, fit_boundary(data.source.positions[ring_ids])))
    old_center = sum(targets.values(), Vector()) / len(targets)
    normal = (targets[ring_ids[1]] - old_center).cross(
        targets[ring_ids[2]] - old_center).normalized()
    offset = measured.center - old_center
    center = old_center + offset - normal * offset.dot(normal)
    for vertex in ring_ids:
        targets[vertex] += center - old_center
    vertices = np.unique(np.concatenate([data.corners(f) for f in sorted(face_ids)]))
    points = {v: Vector(tuple(data.source.positions.item(v, axis) for axis in range(3)))
              for v in integer_list(vertices)}
    seed = centered_points(points, measured.center, sqrt(area))
    check_deadline(deadline, 'measuring the selected circle patch')
    return ExactPatch(list(ring_ids), set(face_ids), targets, center, area, seed)


def proposed_area(data: MeshData, faces: tuple[int, ...], positions: dict[int, Vector]) -> float:
    """Measure a coordinate proposal on retained source polygons without native bindings."""
    return batch_area.Region(data, faces, []).evaluate(positions)

def fit_area(data: MeshData, faces: tuple[int, ...], targets: dict[int, Vector],
             patch: ExactPatch, normal: Vector, *, guide: SurfaceGuide | None = None,
             strength: float = 1.0, status: ProjectionStatus | None = None,
             reflection_maps: tuple[MaskMapping[int], ...] = (),
             deadline: float | None = None) -> dict[int, Vector]:
    """Fit owned source rows and project without native faces, vertices or mutations."""
    check_deadline(deadline, 'matching the selected area in TopoCircle')
    region = batch_area.Region(data, faces, list(targets))
    indices = region.indices
    maps = tuple(MaskMapping(entry.mask, {indices[a]: indices[b] for a, b in entry.mapping.items()})
                 for entry in reflection_maps)
    source = data.source.positions
    order: dict[int, OrbitOrder] = {
             i: OrbitOrder((source.item(v, 0), source.item(v, 1), source.item(v, 2)), v)
             for v, i in indices.items()}
    result = fit_rows(region.area, region.local(targets), patch, normal, order, guide=guide, strength=strength,
                      status=status, maps=maps, deadline=deadline)
    return {region.vertices.item(i): co for i, co in result.items()}


def fit_rows(area: batch_area.Area, proposed: dict[int, Vector], patch: ExactPatch, normal: Vector,
             order: dict[int, OrbitOrder], *, guide: SurfaceGuide | None, strength: float = 1.,
             status: ProjectionStatus | None = None, maps: tuple[MaskMapping[int], ...] = (),
             deadline: float | None = None, follow: bool = False) -> dict[int, Vector]:
    """Scale `proposed` about the patch center until `area` measures the patch's, on `guide`.
    With `follow` the points started on the guide's surface instead of the circle's plane."""
    def project(positions: dict[int, Vector]) -> dict[int, Vector]:
        assert guide is not None
        candidate_status = ProjectionStatus()
        positions = (guide.follow(positions, candidate_status, deadline=deadline) if follow else
                     guide.project(positions, strength, candidate_status,
            check=lambda: check_deadline(deadline, 'matching the selected area in TopoCircle'), deadline=deadline))
        positions = project_correspondence(positions, maps, order.__getitem__)
        # Match the previous trial's geometric ordering without changing source vertices.
        order.update((v, OrbitOrder.of(p, order[v].tie)) for v, p in positions.items())
        if status is not None:
            status.outside, status.missed = candidate_status.outside, candidate_status.missed
            status.projection_started |= candidate_status.projection_started
        return positions
    return batch_area.fit(area,proposed,patch.center,normal,patch.area,deadline,
                          None if guide is None else project)


type Rows = np.ndarray[tuple[int, int], np.dtype[np.float64]]
type Values = np.ndarray[tuple[int], np.dtype[np.float64]]


def fit_boundary(points: Floats) -> list[Vector]:
    """Fit translation, plane, phase and radius together, preserving loop correspondence.

    The polar factor of the two first Fourier coefficients is the least-squares
    orthonormal frame of a regular polygon. Its trace gives the fitted radius.
    Unlike a plane eigensystem, this frame remains well defined for circular input.
    """
    if len(points) < 3 or points.shape[1:] != (3,) or not np.isfinite(points).all():
        raise CircleRetry('The boundary needs at least three finite positions')
    source: Rows = points.astype(np.float64)
    weights: Values = np.full(len(points), 1/len(points), dtype=np.float64)
    center: Values = weights @ source
    angle = np.arange(len(points), dtype=np.float64)*(tau/len(points))
    basis: Rows = np.column_stack((np.cos(angle), np.sin(angle)))
    coefficients: Rows = (source-center).T @ basis
    gram: Rows = coefficients.T @ coefficients
    a, b, c = gram.item(0, 0), gram.item(0, 1), gram.item(1, 1)
    cross: Values = np.cross(coefficients[:, 0], coefficients[:, 1]).astype(np.float64)
    determinant = float(cross @ cross)
    # A near-line boundary has no stable plane; avoid an ill-conditioned polar inverse.
    if determinant <= (a+c)**2*1e-12 or a+c <= 1e-24:
        raise CircleRetry('Topopatch could not fit a stable plane for the circle. '
                          + 'Check that the selected border encloses a patch with area.')
    root = sqrt(determinant)
    trace = sqrt(a+c+2*root)
    inverse: Rows = np.array(((c+root, -b), (-b, a+root)))/(root*trace)
    frame: Rows = coefficients @ inverse
    fitted: Rows = center+trace/len(points)*(basis @ frame.T)
    return [Vector(p) for p in fitted.tolist()]
