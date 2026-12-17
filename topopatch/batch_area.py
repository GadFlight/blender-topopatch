# SPDX-License-Identifier: CC0-1.0
"""Owned polygon area evaluation and exact-area footprint fitting."""
from collections.abc import Callable
from math import fsum, isfinite, sqrt
import numpy as np
from mathutils import Vector
from .batch_data import MeshData, integer_list
from .batch_arrays import Floats, FloatVector, Integers
from . import geometry


NO_FACE_AREA = 'The selected patch has no measurable surface area.'


class Area:
    """Local coordinates and ordered polygons, independent of source Blender elements."""
    positions: Floats
    offsets: Integers
    corners: Integers
    count: int
    width: int  # Zero denotes mixed polygon widths in the packed table.
    owners: Integers
    next: Integers

    def __init__(self, positions: Floats, offsets: Integers, corners: Integers) -> None:
        self.positions = positions.copy()
        self.offsets = offsets.copy()
        self.corners = corners.copy()
        self.count = len(offsets)-1
        sizes = np.diff(offsets)
        first_width: int = sizes.item(0) if len(sizes) > 0 else 0
        self.width = first_width if np.all(np.equal(sizes, first_width)) else 0
        self.owners = np.repeat(np.arange(self.count, dtype=np.int32), sizes)
        following = np.arange(len(corners), dtype=np.int32)+1
        following[offsets[1:]-1] = offsets[:-1]
        self.next = self.corners[following]

    def evaluate(self, proposal: dict[int, Vector]) -> float:
        points = self.positions.copy()
        for vertex, position in proposal.items():
            points[vertex] = position.x, position.y, position.z
        return self.measure(points)

    def face_areas(self, points: Floats) -> FloatVector:
        # TopoCircle promises Blender's displayed area. BM_face_calc_area accumulates
        # float32 Newell terms without a local origin, even far from the origin where
        # a translation-stable formula differs noticeably. Keep its ordered rounding.
        # This mirrors an internal Blender implementation, not a stable API; native
        # parity tests must cover supported Blender versions when this boundary changes.
        first, second = points[self.corners], points[self.next]
        difference, combined = first-second, first+second
        terms: Floats = np.asarray(difference[:, (1, 2, 0)]*combined[:, (2, 0, 1)],
                                   dtype=np.float32)
        if self.width > 0:
            sums: Floats = np.cumsum(terms.reshape(-1, self.width, 3), axis=1,
                                     dtype=np.float32)[:, -1]
        else:
            sums = np.zeros((self.count, 3), dtype=np.float32)
            np.add.at(sums, self.owners, terms)
        lengths: FloatVector = np.asarray(np.sqrt(
            (sums[:, 0]*sums[:, 0]+sums[:, 1]*sums[:, 1])+sums[:, 2]*sums[:, 2]), dtype=np.float32)
        return np.asarray(lengths*np.float32(.5), dtype=np.float32)

    def size_percentiles(self, points: Floats, fine_end: bool = False) -> tuple[float,float]:
        sizes = np.sort(self.face_areas(points))
        covered = np.cumsum(sizes,dtype=np.float64)
        total = float(covered.item(-1))
        indices = np.searchsorted(covered,[.5*total,(.05 if fine_end else .95)*total])
        return float(sizes.item(indices.item(0))),float(sizes.item(indices.item(1)))

    def measure(self, points: Floats) -> float:
        total = fsum(self.face_areas(points).tolist())
        if not isfinite(total) or total <= 0:
            raise geometry.CircleRetry(NO_FACE_AREA)
        return total


class Region:
    """Local polygon table over source IDs; only owned rows enter fitting and verification."""
    vertices: Integers
    indices: dict[int, int]
    area: Area

    def __init__(self, data: MeshData, faces: tuple[int, ...], extra: list[int]) -> None:
        source = data.source
        rows = np.array(sorted(set(faces)), dtype=np.int32)
        if len(rows) == 0:
            raise geometry.CircleRetry(NO_FACE_AREA)
        if np.any(rows < 0) or np.any(rows >= len(source.face_offsets)-1):
            raise ValueError('Area input names a face outside the captured mesh')
        corners = np.concatenate([data.corners(f) for f in integer_list(rows)])
        combined = np.concatenate((np.array(extra, dtype=np.int32), corners))
        unique, first = np.unique(combined, return_index=True)
        self.vertices = unique[np.argsort(first)]
        if np.any(self.vertices < 0) or np.any(self.vertices >= len(source.positions)):
            raise ValueError('Area input names a vertex outside the captured mesh')
        order = np.argsort(self.vertices)
        local = order[np.searchsorted(self.vertices[order], corners)].astype(np.int32)
        sizes = source.face_offsets[rows+1]-source.face_offsets[rows]
        offsets = np.concatenate((np.zeros(1, dtype=np.int32),
                                   np.cumsum(sizes, dtype=np.int32)))
        self.indices = {v: i for i, v in enumerate(integer_list(self.vertices))}
        self.area = Area(source.positions[self.vertices], offsets, local)

    def local(self, proposal: dict[int, Vector]) -> dict[int, Vector]:
        return {self.indices[v]: p for v, p in proposal.items() if v in self.indices}

    def size_percentiles(self, proposal: dict[int, Vector], fine_end: bool = False) -> tuple[float,float]:
        """Face area at the median and 95th percentile of covered surface area."""
        points = self.area.positions.copy()
        for row,p in self.local(proposal).items():
            points[row] = p.x,p.y,p.z
        return self.area.size_percentiles(points,fine_end)

    def evaluate(self, proposal: dict[int, Vector]) -> float:
        return self.area.evaluate(self.local(proposal))


def fit(area: Area, targets: dict[int, Vector], center: Vector, normal: Vector, target: float,
        deadline: float | None,
        project: Callable[[dict[int, Vector]], dict[int, Vector]] | None) -> dict[int, Vector]:
    radial: dict[int, Vector] = {}
    axial: dict[int, Vector] = {}
    for vertex, co in targets.items():
        offset = co-center
        axial[vertex] = normal*offset.dot(normal)
        radial[vertex] = offset-axial[vertex]
    rows = np.array(list(targets), dtype=np.int32)
    radial_rows: Floats = np.array([tuple(radial[v]) for v in targets], dtype=np.float32)
    axial_rows: Floats = np.array([tuple(axial[v]) for v in targets], dtype=np.float32)
    center_row = np.array(tuple(center), dtype=np.float32)
    trial = area.positions.copy()
    positions: dict[int, Vector] = {}
    closest = float('inf')
    def evaluate(scale: float) -> float:
        nonlocal positions,closest
        geometry.check_deadline(deadline, 'matching the selected area in TopoCircle')
        proposed = center_row+radial_rows*np.float32(scale)+axial_rows
        if project is not None:
            positions = project({v: Vector((proposed.item(i, 0), proposed.item(i, 1),
                                            proposed.item(i, 2)))
                                 for i, v in enumerate(targets)})
            for v, p in positions.items():
                trial[v] = p.x, p.y, p.z
        else:
            trial[rows] = proposed
        total = area.measure(trial)
        if abs(total-target)<abs(closest-target):
            closest=total
        geometry.check_deadline(deadline, 'matching the selected area in TopoCircle')
        return total
    def miss(reason: str) -> geometry.CircleRetry:
        return geometry.CircleRetry(reason,
            f'Requested area {target:.6e}. Closest tested area {closest:.6e}. '
            + 'Areas are in squared mesh units. The accepted relative error is at most 0.0001%.')
    def accepted(total: float) -> bool:
        return abs(total/target-1) <= 1e-6
    def result() -> dict[int, Vector]:
        return (positions if project is not None else {v: Vector(
            (trial.item(v, 0), trial.item(v, 1), trial.item(v, 2))) for v in targets})
    # Bracket the scale by doubling or halving from 1; scale 0 is never evaluated, as a
    # flat ring at its center has no measurable area.
    low, high = 1., 1.
    low_total = high_total = evaluate(1.)
    if accepted(low_total):
        return result()
    for _ in range(40):
        if high_total >= target:
            break
        low, low_total = high, high_total
        high *= 2
        high_total = evaluate(high)
        if accepted(high_total):
            return result()
    for _ in range(40):
        if low_total < target:
            break
        high, high_total = low, low_total
        low /= 2
        low_total = evaluate(low)
        if accepted(low_total):
            return result()
    if high_total < target or low_total > target:
        raise miss('The circle sizes tested never reached the requested area.')
    # Radial area grows about quadratically with the scale, so the root of sqrt(area) is
    # nearly linear: the Illinois secant converges in a few evaluations where bisection
    # took about twenty, each a full projection with Original Surface. The bracket is
    # kept, and a secant step outside it falls back to bisection, so a jump between
    # surface layers still ends in the same refusal after the same number of evaluations.
    root = sqrt(target)
    low_gap, high_gap = sqrt(low_total)-root, sqrt(high_total)-root
    side = 0
    for _ in range(40):
        middle = (high-high_gap*(high-low)/(high_gap-low_gap) if high_gap != low_gap
                  else (low+high)/2)
        if not low < middle < high:
            middle = (low+high)/2
        total = evaluate(middle)
        if accepted(total):
            return result()
        gap = sqrt(total)-root
        if total < target:
            low, low_gap = middle, gap
            if side < 0:
                high_gap /= 2
            side = -1
        else:
            high, high_gap = middle, gap
            if side > 0:
                low_gap /= 2
            side = 1
    if project is not None:
        raise miss(
            'None of the tested circle sizes reached the requested area after fitting to the '
            + 'original surface. Choose Flat or Dome if either shape works for this patch.')
    raise miss(
        'None of the tested circle sizes matched the requested area closely enough.')


def density_sizes(data: MeshData, faces: tuple[int, ...], proposal: dict[int, Vector],
                  fine_end: bool) -> tuple[float, float]:
    if not faces:
        raise geometry.CircleRetry(NO_FACE_AREA)
    return Region(data, faces, []).size_percentiles(proposal, fine_end)
