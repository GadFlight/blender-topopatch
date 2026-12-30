# SPDX-License-Identifier: CC0-1.0
"""Integer-indexed refusals and numerical predicates shared by acquisition and batch planners."""
from collections.abc import Callable, Collection, Generator, Iterable, Iterator
from itertools import chain
from contextlib import contextmanager
from dataclasses import dataclass
from enum import Flag
from math import inf, isfinite, sqrt
from time import monotonic
from typing import Never
import numpy as np
from numpy.typing import NDArray
from mathutils import Vector
from .mesh_utils import RefusedInput
from .analysis_engine import NativeFailure, current_engine, failure_details
from .batch_geometry import triangles as indexed_triangles

type Rows = np.ndarray[tuple[int, int], np.dtype[np.float64]]
type Point2D = tuple[float, float]

class Reason(Flag):
    """What a refusal found, for code that acts on the kind of refusal.

    A refusal that reports several others carries all of theirs. The values are the
    engine's `reason` bits (native/crates/base/src/errors.rs).
    """
    RELAX_INTERSECTION = 1  # The starting faces of the patch intersect.
    INVALID_START = 2  # An existing face the relaxation starts from is concave, twisted or collapsed.
    SEAM_CROSSING = 8  # A generated face crosses a protected mirror plane.
    LISTS_LAYOUTS = 16  # The message is a heading followed by each layout's own reason.
    SEAM_ADVISED = 32  # The message already names the seam remedy (set in Python only).
    SEPARATE_PATCHES = 64  # Selecting one connected patch can resolve this refusal.
    MATERIAL_DOMAIN = 128  # A fill failed while preserving a named material region.


NO_REASON = Reason(0)


def odd_density_message(count: int) -> str:
    return (f'This density mode needs an even boundary. The border has {count} edges. '
            + 'Use Adaptive Density with Allow Tris, or select an even boundary.')


def require_even(count: int) -> None:
    if count % 2 != 0:
        raise CircleRetry(f'This boundary has {count} edges. Adaptive Fill needs an even '
                          + 'boundary for an all-quad fill. Choose Tris in Allowances or '
                          + 'select an even boundary.')


def require_grid_parity(count: int, allow_tris: bool) -> None:
    if count % 2 and not allow_tris:
        raise CircleRetry(f'The border has {count} edges. An all-quad fill needs an even count. '
                          + 'Enable Allow Tris or select an even border.')


class CircleRetry(RefusedInput):
    """Settings may resolve this planning failure; no coordinates have been published."""
    diagnostic: str
    reasons: Reason

    def __init__(self, message: str, diagnostic: str = '', reasons: Reason = NO_REASON) -> None:
        super().__init__(message)
        self.diagnostic = diagnostic
        self.reasons = reasons



class CalculationLimit(RefusedInput):
    """Cooperative planning budget expired; callers may offer a longer retry.

    Deliberately not a `CircleRetry`: a handler that tries another candidate after a
    refusal must not absorb an expired budget and report the alternative's outcome.
    Code that does treat a timeout as one failed trial names this class explicitly.
    """
    stage: str
    detail: str = ''

    def __init__(self, stage: str) -> None:
        super().__init__('The calculation limit was reached while ' + stage)
        self.stage = stage



class SolveFailure(CircleRetry):
    """A numerical solve failed; search may discard this candidate without losing others."""


class SymmetryError(CircleRetry):
    """The complete reflected plan cannot safely satisfy the enabled symmetry settings."""


class SeparatePatches(CircleRetry):
    """The selection contains independent patches that cannot run as one operation."""

    def __init__(self, message: str, vertices: Collection[int] = ()) -> None:
        """`vertices` belong to the patches that are not the largest."""
        super().__init__(message, reasons=Reason.SEPARATE_PATCHES)
        self.vertices: tuple[int, ...] = tuple(sorted(vertices))


class SourceSymmetryError(SymmetryError):
    """Source correspondence cannot change by requesting another density."""

    vertices: tuple[int, ...]

    def __init__(self, message: str, vertices: tuple[int, ...] = ()) -> None:
        super().__init__(message)
        self.vertices = vertices


def native_reflection_failure(error: ValueError) -> SymmetryError:
    """Preserve source vertex evidence when translating an engine reflection error."""
    message = str(error) or 'The plan could not satisfy the enabled mirror symmetry.'
    vertex = failure_details(error).source_reflection_vertex
    return SymmetryError(message) if vertex is None else SourceSymmetryError(message, (vertex,))


def native_solve_evidence(refused: CircleRetry, details: NativeFailure) -> CircleRetry:
    """Retain source rows and reason flags when a caller adds context to a solve refusal."""
    refused.reasons |= Reason(details.reasons)
    if details.vertices is not None and not refused.vertices:
        refused.vertices = tuple(sorted(set(details.vertices)))
    if details.diagnostic:
        refused.diagnostic = '\n'.join(filter(None,(refused.diagnostic,details.diagnostic)))
    if details.constraint_rows is not None and not refused.diagnostic:
        refused.diagnostic = f'Face vertex rows: {details.constraint_rows!r}'
    return refused



class PatchProblem(CircleRetry):
    """A refusal that names the vertices to inspect; Show Problem Vertices selects them.

    Defined here so planning code can raise it; `geometry` and `diagnostics` re-export it.
    """
    vertices: tuple[int, ...]

    def __init__(self, message: str, vertices: set[int]) -> None:
        super().__init__(message)
        self.vertices = tuple(sorted(vertices))

    @classmethod
    def from_indices(cls, message: str, vertices: set[int]) -> 'PatchProblem':
        return cls(message, vertices)



@dataclass(frozen=True, slots=True)
class FaceFailure:
    message: str
    diagnostic: str




def settled(votes: Iterable[bool]) -> bool:
    """The direction most votes agree on. The first vote breaks a tie; no votes keep it as is."""
    ballots = list(votes)
    agreeing = 2*sum(ballots)-len(ballots)
    return agreeing>0 or agreeing==0 and (not ballots or ballots[0])


def check_deadline(deadline: float | None, stage: str = 'planning the shape') -> None:
    if deadline is not None and monotonic() >= deadline:
        raise CalculationLimit(stage)


@contextmanager
def native_call(stage: str, *, retry: bool = False,
                refusal: Callable[[ValueError], Exception] | None = None,
                reflection: Callable[[ValueError], Exception] | None = None,
                handle: Callable[[ValueError], Never] | None = None) -> Generator[None]:
    """Translate the errors of the engine calls made inside the block.

    An engine timeout becomes `CalculationLimit(stage)`. With `handle`, every other
    `ValueError` is passed to it, and it raises. Reflection errors become symmetry
    refusals, with `reflection` available for caller-specific wording. An engine solve error
    becomes `CircleRetry` with `retry`, or whatever `refusal` builds from it. Errors that
    match none of these propagate unchanged.
    """
    try:
        yield
    except TimeoutError as error:
        expired = CalculationLimit(stage)
        expired.diagnostic = failure_details(error).diagnostic or ''
        raise expired from error
    except ValueError as error:
        if handle is not None:
            handle(error)
        engine = current_engine()
        if engine is not None and isinstance(error, engine.ReflectionError):
            raise (reflection or native_reflection_failure)(error) from error
        if engine is not None and isinstance(error, engine.SolveError):
            if refusal is not None:
                raise refusal(error) from error
            if retry:
                raise native_solve_evidence(CircleRetry(str(error)), failure_details(error)) from error
        raise


def remaining_seconds(deadline: float | None) -> float | None:
    """The budget an engine call receives: None when unlimited, never negative or infinite."""
    return None if deadline is None or deadline == inf else max(0., deadline - monotonic())


@dataclass(frozen=True, slots=True)
class Coupling:
    """An off-diagonal entry of a diffusion row: the coupled row and its weight."""
    column: int
    weight: float


def solve_diffusion(adjacent: list[list[Coupling]], diagonal: list[float],
                    rhs: list[Vector] | list[tuple[float, float, float]], tolerance: float,
                    deadline: float | None, stage: str) -> list[list[float]]:
    """Solve by conjugate gradients with fixed neighbor accumulation order (Python Code Only)."""
    count = len(diagonal)
    rows = np.array([i for i, neighbors in enumerate(adjacent) for _ in neighbors], dtype=np.intp)
    columns = np.array([c.column for neighbors in adjacent for c in neighbors], dtype=np.intp)
    if columns.size and (columns.min() < -count or columns.max() >= count):
        raise IndexError('Diffusion neighbor index out of bounds')
    weights = np.array([c.weight for neighbors in adjacent for c in neighbors])[:, None]
    diag = np.array(diagonal)[:, None]
    weighted = np.empty((len(columns),3), dtype=np.float64)
    result = np.empty((count,3), dtype=np.float64)
    def multiply(values: NDArray[np.float64]) -> NDArray[np.float64]:
        _ = np.take(values,columns,axis=0,out=weighted,mode='wrap')
        _ = np.multiply(weighted,weights,out=weighted)
        _ = np.multiply(diag,values,out=result)
        for axis in range(3):
            result[:, axis] -= np.bincount(rows, weights=weighted[:, axis], minlength=count)
        return result
    residual: Rows = np.array([tuple(v) for v in rhs], dtype=np.float64)
    displacement = np.zeros_like(residual)
    preconditioned = residual / diag
    direction = preconditioned.copy()
    energy = float(np.sum(residual * preconditioned))
    # Match the energy's weight units while bounding the preconditioned correction norm.
    threshold = max(energy * 1e-12, tolerance * tolerance * 1e-6 * min(diagonal, default=1.))
    # Use the system dimension rather than refusing valid long paths at a fixed ceiling.
    for _ in range(count + 1):
        check_deadline(deadline, stage)
        if not isfinite(energy):
            raise SolveFailure(f'Nonfinite values while {stage}')
        if energy <= threshold:
            break
        product = multiply(direction)
        denominator = float(np.sum(direction * product))
        if denominator <= 0:
            raise SolveFailure(f'Solve did not converge while {stage}')
        alpha = energy / denominator
        displacement += alpha * direction
        residual -= alpha * product
        preconditioned = residual / diag
        updated = float(np.sum(residual * preconditioned))
        direction = preconditioned + (updated / energy) * direction
        energy = updated
    else:
        check_deadline(deadline, stage)
        if not isfinite(energy):
            raise SolveFailure(f'Nonfinite values while {stage}')
        if energy > threshold:
            raise SolveFailure(f'Iteration limit reached while {stage}')
    return displacement.tolist()



def cross_2d(a: Point2D, b: Point2D, c: Point2D) -> float:
    return (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])



def on_segment(a: Point2D, b: Point2D, point: Point2D) -> bool:
    return (cross_2d(a, b, point) == 0 and min(a[0], b[0]) <= point[0] <= max(a[0], b[0])
            and min(a[1], b[1]) <= point[1] <= max(a[1], b[1]))



def segments_cross(a: Point2D, b: Point2D, c: Point2D, d: Point2D) -> bool:
    """Include touching/overlapping nonadjacent edges, which also make a polygon non-simple."""
    if cross_2d(a, b, c) * cross_2d(a, b, d) < 0 and cross_2d(c, d, a) * cross_2d(c, d, b) < 0:
        return True
    return (
        on_segment(a, b, c) or on_segment(a, b, d) or on_segment(c, d, a) or on_segment(c, d, b))



def polygon_failure(points: list[Vector], normal: Vector, original_area: float,
                    deadline: float | None = None) -> FaceFailure | None:
    """Coordinate-only polygon predicate; diagnostic contains detail without a face label."""
    if original_area == 0 or normal.length_squared == 0:
        return FaceFailure('The affected patch contains a face with no area.', '')
    if any(not isfinite(value) for point in points for value in point):
        return FaceFailure('The calculation produced invalid coordinates.', '')
    # A dominant-axis projection is equivalent only for planar faces. A bent quad can
    # look crossed in that view while both triangles remain valid along its normal.
    # Use the same normal plane as the area checks and repair gradients.
    seed_axis = min(range(3), key=lambda axis: abs(normal[axis]))
    axis = Vector(tuple(1.0 if i == seed_axis else 0.0 for i in range(3)))
    u = normal.cross(axis).normalized()
    v = normal.cross(u)
    origin = points[0]
    projected = [((p - origin).dot(u), (p - origin).dot(v)) for p in points]
    count = len(points)
    # Sweep edge bounds instead of comparing every pair in a large n-gon.
    active: list[int] = []
    for step, i in enumerate(sorted(
        range(count),
        key=lambda index: min( projected[index][0], projected[(index + 1) % count][0]))):
        if step % 256 == 0:
            check_deadline(deadline, 'checking the reshaped faces')
        a = projected[i]
        b = projected[(i + 1) % count]
        if a == b:
            return FaceFailure('The current layout would collapse an edge.', '')
        active = [j for j in active if max(projected[j][0], projected[(j + 1) % count][0])
                  >= min(a[0], b[0])]
        for pair, j in enumerate(active):
            if pair % 256 == 0:
                check_deadline(deadline, 'checking the reshaped faces')
            if abs(i - j) in (1, count - 1):
                continue
            c, d = projected[j], projected[(j + 1) % count]
            if max(c[1], d[1]) < min(a[1], b[1]) or max(a[1], b[1]) < min(c[1], d[1]):
                continue
            if segments_cross(a, b, c, d):
                return FaceFailure('Two edges of the same face cross or touch when viewed head-on.', '')
        active.append(i)
    area = sum(normal.dot((a - origin).cross(b - origin)) for a,
               b in zip(points, points[1:] + points[:1])) / 2
    if area <= 0:
        return FaceFailure('The current layout would collapse a face.' if area == 0
                                   else 'The current layout would turn a face inside out.', '')
    if area < original_area * 0.02:
        return FaceFailure(f'The proposed face would have {100 * area / original_area:.3g}% of its '
                           + 'original area when viewed head-on. The minimum is 2%.', '')
    return None



def area(points: list[Vector]) -> float:
    """Newell area, matching BM_face_calc_area without a face handle."""
    cross = Vector()
    for a, b in zip(points, points[1:]+points[:1]):
        cross += Vector(((a.y-b.y)*(a.z+b.z), (a.z-b.z)*(a.x+b.x),
                         (a.x-b.x)*(a.y+b.y)))
    return cross.length*.5



def triangles(points: list[Vector]) -> list[tuple[Vector, Vector, Vector]]:
    """`triangle_indices` as the corner vectors themselves."""
    return [(points[a], points[b], points[c]) for a, b, c in triangle_indices(points)]


def triangles_forward(points: list[Vector], normal: Vector) -> bool:
    """Every triangle the polygon can show faces the supplied normal with positive area."""
    shown = shown_triangles(points)
    return shown is not None and all(
        (points[b]-points[a]).cross(points[c]-points[a]).dot(normal) > 0 for a, b, c in shown)


FLOAT32_EPSILON = float(np.finfo(np.float32).eps)
# A face no wider than this fraction of its longest edge has collapsed: its corners
# differ only by float32 rounding, so its consistent orientation means nothing.
COLLAPSED_WIDTH = 16*FLOAT32_EPSILON


def shown_triangles(points: list[Vector], deadline: float | None = None
                    ) -> Iterator[tuple[int, int, int]] | None:
    """Every triangle this polygon can show, whichever program splits it.

    A triangle or quad has one split: the quad's follows publication. A larger polygon
    is split differently by different programs, so judge all of their choices: every
    triangle whose sides are edges or diagonals inside the polygon, seen flat along its
    own Newell normal, and every triangle of the published split (`triangle_indices`).
    On a warped polygon that split projects along another axis and can use a diagonal
    that lies outside the Newell outline, so it is judged too. Corners in a straight line
    give no triangle. None means no split exists, because the outline crosses itself or
    has no area when seen flat.

    Orientation, folding and validity checks use this; measuring a surface needs one
    split that covers the polygon once, which `triangle_indices` provides. The Rust
    helper's `face_checks::shown_triangles` is the same function.
    """
    n = len(points)
    if n < 3:
        return None
    if n < 5:
        return iter(triangle_indices(points))
    if any(not isfinite(value) for point in points for value in point):
        return None
    ox, oy, oz = points[0]
    local = [(p.x-ox, p.y-oy, p.z-oz) for p in points]
    nx = ny = nz = 0.
    for (ax, ay, az), (bx, by, bz) in zip(local, local[1:]+local[:1]):
        nx += ay*bz-az*by
        ny += az*bx-ax*bz
        nz += ax*by-ay*bx
    length = sqrt(nx*nx+ny*ny+nz*nz)
    if not isfinite(length) or length == 0.:
        return None
    w = (nx/length, ny/length, nz/length)
    # Any axis not parallel to the normal gives a basis whose outline winds positively.
    sx, sy, sz = (1., 0., 0.) if abs(w[0]) < .9 else (0., 1., 0.)
    cx, cy, cz = sy*w[2]-sz*w[1], sz*w[0]-sx*w[2], sx*w[1]-sy*w[0]
    size = sqrt(cx*cx+cy*cy+cz*cz)
    u = (cx/size, cy/size, cz/size)
    v = (w[1]*u[2]-w[2]*u[1], w[2]*u[0]-w[0]*u[2], w[0]*u[1]-w[1]*u[0])
    flat = [(x*u[0]+y*u[1]+z*u[2], x*v[0]+y*v[1]+z*v[2]) for x, y, z in local]

    def orient(a: Point2D, b: Point2D, c: Point2D) -> float:
        return (b[0]-a[0])*(c[1]-a[1])-(b[1]-a[1])*(c[0]-a[0])

    def between(a: Point2D, b: Point2D, p: Point2D) -> bool:
        return (min(a[0], b[0]) <= p[0] <= max(a[0], b[0])
                and min(a[1], b[1]) <= p[1] <= max(a[1], b[1]))

    # Closed segments: touching counts, because it also leaves no room for a split.
    def meet(a: Point2D, b: Point2D, c: Point2D, d: Point2D) -> bool:
        d1, d2, d3, d4 = orient(c, d, a), orient(c, d, b), orient(a, b, c), orient(a, b, d)
        return ((d1*d2 < 0. and d3*d4 < 0.) or (d1 == 0. and between(c, d, a))
                or (d2 == 0. and between(c, d, b)) or (d3 == 0. and between(a, b, c))
                or (d4 == 0. and between(a, b, d)))

    for i in range(n):
        check_deadline(deadline, "checking polygon splits")
        for j in range(i+2, n):
            if (i, j) != (0, n-1) and meet(flat[i], flat[(i+1) % n], flat[j], flat[(j+1) % n]):
                return None

    # A diagonal is inside when it leaves both ends into the polygon and touches no
    # edge away from them.
    def opens(a: int, b: int) -> bool:
        previous, here, following, there = flat[a-1], flat[a], flat[(a+1) % n], flat[b]
        if orient(previous, here, following) >= 0.:
            return orient(here, there, previous) > 0. and orient(there, here, following) > 0.
        return not (orient(here, there, following) >= 0. and orient(there, here, previous) >= 0.)

    usable = [bytearray(n) for _ in range(n)]
    for i in range(n):
        usable[i][(i+1) % n] = usable[(i+1) % n][i] = True
    for i in range(n):
        check_deadline(deadline, "checking polygon splits")
        for j in range(i+2, n):
            if (i, j) == (0, n-1):
                continue
            if j%32 == 0:
                check_deadline(deadline, "checking polygon splits")
            inside = opens(i, j) and opens(j, i) and all(
                e in (i, j) or (e+1) % n in (i, j)
                or not meet(flat[i], flat[j], flat[e], flat[(e+1) % n]) for e in range(n))
            usable[i][j] = usable[j][i] = inside
    longest = max((bx-ax)**2+(by-ay)**2+(bz-az)**2
                  for (ax, ay, az), (bx, by, bz) in zip(local, local[1:]+local[:1]))
    limit = (longest*COLLAPSED_WIDTH)**2
    def spans(i: int, j: int, k: int) -> bool:
        (ax, ay, az), (bx, by, bz), (qx, qy, qz) = local[i], local[j], local[k]
        ux, uy, uz, vx, vy, vz = bx-ax, by-ay, bz-az, qx-ax, qy-ay, qz-az
        c1, c2, c3 = uy*vz-uz*vy, uz*vx-ux*vz, ux*vy-uy*vx
        return c1*c1+c2*c2+c3*c3 > limit

    def splits() -> Iterator[tuple[int, int, int]]:
        # Stream the cubic set of possible splits. Consumers can stop at the first fold.
        for i in range(n):
            for j in range(i+1, n):
                if not usable[i][j]:
                    continue
                check_deadline(deadline, 'checking polygon splits')
                for k in range(j+1, n):
                    if usable[j][k] and usable[i][k] and spans(i, j, k):
                        yield i, j, k

    def extra() -> Iterator[tuple[int, int, int]]:
        for triangle in triangle_indices(points):
            first = triangle.index(min(triangle))
            i, j, k = triangle[first:]+triangle[:first]
            if not (j < k and usable[i][j] and usable[j][k] and usable[i][k]) and spans(i, j, k):
                yield i, j, k

    shown = splits()
    first = next(shown, None)
    return None if first is None else chain((first,), shown, extra())


def triangle_indices(points: list[Vector]) -> list[tuple[int, int, int]]:
    """Return `triangles(points)` as positions within `points`."""
    if len(points) == 3:
        return [(0, 1, 2)]
    if len(points) == 4:
        a, b, c, d = points
        return [(0, 1, 3), (1, 2, 3)] if (b-a).cross(c-a).dot((d-a).cross(c-a)) > 0 else [
            (0, 1, 2), (0, 2, 3)]
    rows = indexed_triangles(
        np.array([tuple(p) for p in points], dtype=np.float32),
        np.array((0, len(points)), dtype=np.int32), np.arange(len(points), dtype=np.int32)).triangles
    return [(rows.item(i, 0), rows.item(i, 1), rows.item(i, 2)) for i in range(len(rows))]


# The longest edge of the refined surface, in mean border edges.
FINEST = .5
# How many squares as wide as the longest edge may cover the surface. A small border around a
# large surface would otherwise ask for millions of triangles.
MOST = 2_500


def finest(unit: float, size: float) -> float:
    """The longest edge a surface of area `size` with border edges of mean length `unit` is
    measured with, however it was cut up."""
    return max(FINEST*unit, sqrt(size/MOST))
