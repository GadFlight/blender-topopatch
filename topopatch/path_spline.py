# SPDX-License-Identifier: CC0-1.0
"""Open endpoint-constrained and periodic closed spline fits with arc-length sampling."""
from bisect import bisect_right
from dataclasses import dataclass
from math import isfinite, sqrt
from mathutils import Vector
from .geometry import CircleRetry, check_deadline


class SplineFitError(CircleRetry):
    """The numerical fit failed; a simpler curve may still satisfy the path constraints."""


def resample(points: list[Vector], count: int, deadline: float | None = None) -> list[Vector]:
    """Sample a polyline uniformly by traveled distance, ignoring zero-length segments."""
    lengths = [0.0]
    for a, b in zip(points, points[1:]):
        lengths.append(lengths[-1] + (b - a).length)
    total = lengths[-1]
    if not isfinite(total) or total <= 0:
        raise CircleRetry('The path points all occupy the same position, or their coordinates '
                          + 'are invalid. There is no curve to fit between them.')
    result = [points[0].copy()]
    for i in range(1, count - 1):
        if i % 256 == 1:
            check_deadline(deadline, 'sampling the path')
        distance = total * i / (count - 1)
        j = min(bisect_right(lengths, distance) - 1, len(points) - 2)
        t = (distance - lengths[j]) / (lengths[j + 1] - lengths[j])
        result.append(points[j] + (points[j + 1] - points[j]) * t)
    return [*result, points[-1].copy()]


@dataclass(frozen=True, slots=True)
class PoleWeight:
    """A nonzero basis function at one parameter: the pole it scales and its weight."""
    pole: int
    weight: float


@dataclass
class PathSpline:
    poles: list[Vector]
    knots: list[float]
    degree: int

    def basis(self, t: float) -> list[PoleWeight]:
        """Evaluate only the at-most-four nonzero clamped B-spline basis functions."""
        span = min(len(self.poles) - 1, bisect_right(self.knots, t) - 1)
        values = [1.0, *([0.0] * self.degree)]
        left, right = [0.0] * (self.degree + 1), [0.0] * (self.degree + 1)
        for j in range(1, self.degree + 1):
            left[j], right[j] = t - self.knots[span + 1 - j], self.knots[span + j] - t
            saved = 0.0
            for r in range(j):
                value = values[r] / (right[r + 1] + left[j - r])
                values[r] = saved + right[r + 1] * value
                saved = left[j - r] * value
            values[j] = saved
        return [PoleWeight(span - self.degree + i, value) for i, value in enumerate(values)]

    def evaluate(self, t: float) -> Vector:
        return sum((self.poles[b.pole] * b.weight for b in self.basis(t)), Vector())


def fit_spline(points: list[Vector], controls: int, deadline: float | None = None) -> PathSpline:
    """Least-squares fit to uniformly spaced source samples, with both endpoint poles fixed."""
    if controls < 0 or controls > len(points) - 2:
        raise CircleRetry(f'This path has {len(points) - 2} interior vertices. '
                          + f'Use between 0 and {len(points) - 2} control points.')
    degree = min(3, controls + 1)
    size = controls + 2
    knots = ([0.0] * (degree + 1)
             + [i / (size - degree) for i in range(1, size - degree)]
             + [1.0] * (degree + 1))
    spline = PathSpline([points[0].copy() for _ in range(size)], knots, degree)
    spline.poles[-1] = points[-1].copy()
    if controls == 0:
        return spline
    origin = points[0]
    scale = sum((b - a).length for a, b in zip(points, points[1:]))
    if not isfinite(scale) or scale <= 0:
        raise CircleRetry('The path points all occupy the same position, or their coordinates '
                          + 'are invalid. There is no curve to fit between them.')
    samples = resample([(p - origin) / scale for p in points], max(64, size * 8), deadline)
    end = (points[-1] - origin) / scale
    # Cubic basis functions overlap only their three neighbors. Keep the normal matrix
    # and Cholesky factor banded so a large control count does not require a dense solve.
    matrix = [[0.0] * (degree + 1) for _ in range(controls)]
    rhs = [Vector() for _ in range(controls)]
    for step, sample in enumerate(samples):
        if step % 256 == 0:
            check_deadline(deadline, 'fitting the path')
        basis = spline.basis(step / (len(samples) - 1))
        residual = sample - end * sum(b.weight for b in basis if b.pole == size - 1)
        free = [(b.pole - 1, b.weight) for b in basis if 0 < b.pole < size - 1]
        for i, weight in free:
            rhs[i] += residual * weight
            for j, other in free:
                if j <= i:
                    matrix[i][i - j] += weight * other
    lower = [[0.0] * (degree + 1) for _ in range(controls)]
    for i in range(controls):
        if i % 256 == 0:
            check_deadline(deadline, 'solving the fitted path')
        for j in range(max(0, i - degree), i + 1):
            value = matrix[i][i - j] - sum(
                lower[i][i - k] * lower[j][j - k]
                for k in range(max(0, i - degree, j - degree), j))
            if i == j:
                if value <= 0:
                    raise SplineFitError('The curve calculation became unstable with this many '
                                         + 'Control Points. A lower count uses a simpler curve '
                                         + 'and may avoid the instability.')
                lower[i][0] = sqrt(value)
            else:
                lower[i][i - j] = value / lower[j][0]
    solution: list[Vector] = []
    for i in range(controls):
        if i % 256 == 0:
            check_deadline(deadline, 'solving the fitted path')
        value = rhs[i] - sum((solution[j] * lower[i][i - j]
                             for j in range(max(0, i - degree), i)), Vector())
        solution.append(value / lower[i][0])
    for i in reversed(range(controls)):
        if i % 256 == 0:
            check_deadline(deadline, 'solving the fitted path')
        following = sum((solution[j] * lower[j][j - i]
                         for j in range(i + 1, min(controls, i + degree + 1))), Vector())
        solution[i] = (solution[i] - following) / lower[i][0]
    spline.poles[1:-1] = [origin + value * scale for value in solution]
    return spline


@dataclass
class ClosedSpline:
    """Uniform periodic cubic basis; wrapped poles give the seam matching derivatives."""
    poles: list[Vector]

    def basis(self, t: float) -> list[PoleWeight]:
        position = (t % 1.0) * len(self.poles)
        segment = int(position)
        u = position - segment
        weights = ((1-u)**3 / 6, (3*u**3 - 6*u*u + 4) / 6,
                   (-3*u**3 + 3*u*u + 3*u + 1) / 6, u**3 / 6)
        # With three poles, the first and fourth support entries wrap to the same pole.
        basis: dict[int, float] = {}
        for offset, weight in enumerate(weights, -1):
            index = (segment + offset) % len(self.poles)
            basis[index] = basis.get(index, 0.0) + weight
        return [PoleWeight(index, weight) for index, weight in basis.items()]

    def evaluate(self, t: float) -> Vector:
        return sum((self.poles[b.pole] * b.weight for b in self.basis(t)), Vector())


def solve_periodic(matrix: list[dict[int, float]], rhs: list[float],
                   deadline: float | None) -> list[float]:
    """Conjugate gradients retain the cyclic sparse matrix instead of a dense factorization."""
    result = [0.0] * len(rhs)
    residual = list(rhs)
    direction = list(rhs)
    squared = sum(value * value for value in residual)
    tolerance = squared * 1e-24
    if squared == 0:
        return result
    for _ in range(max(32, 4 * len(rhs))):
        check_deadline(deadline, 'solving the closed path')
        product = [sum(weight * direction[j] for j, weight in row.items()) for row in matrix]
        denominator = sum(a * b for a, b in zip(direction, product, strict=True))
        if denominator <= 0:
            break
        step = squared / denominator
        result = [value + step * delta for value, delta in zip(result, direction, strict=True)]
        residual = [value - step * delta for value, delta in zip(residual, product, strict=True)]
        updated = sum(value * value for value in residual)
        if updated <= tolerance:
            return result
        direction = [value + updated / squared * delta
                     for value, delta in zip(residual, direction, strict=True)]
        squared = updated
    raise SplineFitError('The closed-curve calculation could not settle on a stable result. '
                      + 'Fewer Control Points requests a simpler curve; no points were moved.')


def fit_closed_spline(points: list[Vector], controls: int,
                      deadline: float | None = None) -> ClosedSpline:
    """Fit a complete loop, including its repeated closing point, without pinning a seam."""
    if not 3 <= controls <= len(points) - 1:
        raise CircleRetry(f'A closed loop needs between 3 and {len(points) - 1} control points. '
                          + 'Zero-control straightening is only available for open paths.')
    spline = ClosedSpline([Vector() for _ in range(controls)])
    origin = points[0]
    scale = sum((b - a).length for a, b in zip(points, points[1:]))
    if not isfinite(scale) or scale <= 0:
        raise CircleRetry('The loop points all occupy the same position, or their coordinates '
                          + 'are invalid. There is no curve to fit between them.')
    samples = resample([(point - origin) / scale for point in points],
                       max(64, controls * 8) + 1, deadline)[:-1]
    matrix: list[dict[int, float]] = [{} for _ in range(controls)]
    rhs = [[0.0] * controls for _ in range(3)]
    for step, sample in enumerate(samples):
        if step % 256 == 0:
            check_deadline(deadline, 'fitting the closed path')
        basis = spline.basis(step / len(samples))
        for b in basis:
            i, weight = b.pole, b.weight
            for axis in range(3):
                rhs[axis][i] += sample[axis] * weight
            for c in basis:
                matrix[i][c.pole] = matrix[i].get(c.pole, 0.0) + weight * c.weight
    solved = [solve_periodic(matrix, values, deadline) for values in rhs]
    spline.poles = [origin + Vector(tuple(axis[i] for axis in solved)) * scale
                    for i in range(controls)]
    return spline


def fraction_samples(spline: PathSpline | ClosedSpline, points: list[Vector],
                     deadline: float | None = None) -> list[Vector]:
    """One curve point per source vertex at that vertex's original fraction of the length.

    Keeping fractions moves each vertex sideways onto the curve instead of sliding it
    along the path, so an unevenly spaced path does not shear its surrounding mesh.
    Coincident source vertices are separated by a small minimum fraction so the result
    remains a usable path.
    """
    lengths = [(b - a).length for a, b in zip(points, points[1:])]
    total = sum(lengths)
    if not isfinite(total) or total <= 0:
        raise CircleRetry('The path points all occupy the same position, or their coordinates '
                          + 'are invalid. There is no curve to fit between them.')
    minimum = 0.02 / len(lengths)
    fractions = [0.0]
    for length in lengths:
        fractions.append(fractions[-1] + max(length / total, minimum))
    fractions = [f / fractions[-1] for f in fractions]
    return sample_fractions(spline, fractions, deadline)


def sample_fractions(spline: PathSpline | ClosedSpline, fractions: list[float],
                     deadline: float | None = None) -> list[Vector]:
    """Evaluate arc-length fractions; closed routes may start away from the spline seam."""
    closed = isinstance(spline, ClosedSpline)
    if not closed and len(spline.poles) == 2:
        # Straightening: interpolate the endpoints directly, as `sample_spline` does, so
        # the points stay collinear to rounding instead of carrying basis-weight rounding.
        start, end = spline.poles[0], spline.poles[-1]
        return [start.copy(), *(start + (end - start) * f for f in fractions[1:-1]),
                end.copy()]
    # An arc-length table whose resolution follows the curve's spans, not the vertex count;
    # each vertex then evaluates the curve once at its interpolated parameter, so it lies on
    # the curve rather than on a chord of a dense polyline.
    count = max(128, 32 * (len(spline.poles) + 1))
    parameters = [i / (count - 1) for i in range(count)]
    table: list[Vector] = []
    for i, t in enumerate(parameters):
        if i % 256 == 0:
            check_deadline(deadline, 'measuring the fitted path')
        table.append(spline.evaluate(t))
    arcs = [0.0]
    for a, b in zip(table, table[1:]):
        arcs.append(arcs[-1] + (b - a).length)
    result: list[Vector] = []
    for i, fraction in enumerate(fractions):
        if i % 256 == 0:
            check_deadline(deadline, 'placing the path vertices')
        distance = (fraction % 1.0 if closed else fraction) * arcs[-1]
        j = min(max(bisect_right(arcs, distance) - 1, 0), count - 2)
        span = arcs[j + 1] - arcs[j]
        share = (distance - arcs[j]) / span if span > 0 else 0.0
        result.append(spline.evaluate(parameters[j] + (parameters[j + 1] - parameters[j]) * share))
    if closed:
        result[-1] = result[0].copy()
    else:
        result[0], result[-1] = spline.poles[0].copy(), spline.poles[-1].copy()
    return result


def sample_spline(spline: PathSpline | ClosedSpline, size: int,
                  deadline: float | None = None) -> list[Vector]:
    """Resample a fitted guide without repeating the least-squares solve after edge routing."""
    closed = isinstance(spline, ClosedSpline)
    controls = len(spline.poles) - (0 if closed else 2)
    if controls == 0:
        start, end = spline.poles[0], spline.poles[-1]
        result = [start + (end - start) * (i / (size - 1)) for i in range(size)]
    else:
        sample_count = max(128, 16 * size, 32 * (controls + 1))
        samples: list[Vector] = []
        for i in range(sample_count):
            if i % 256 == 0:
                check_deadline(deadline, 'sampling the fitted path')
            samples.append(spline.evaluate(i / (sample_count - 1)))
        result = resample(samples, size, deadline)
    if closed:
        result[-1] = result[0].copy()
    else:
        result[0], result[-1] = spline.poles[0].copy(), spline.poles[-1].copy()
    return result
