# SPDX-License-Identifier: CC0-1.0
"""Package-local circle, surface and path deformation planning."""
from math import isfinite, sqrt, tau

import numpy as np

from mathutils import Vector

from .geometry_core import (
    CalculationLimit as CalculationLimit,
    CircleRetry as CircleRetry,
    Reason as Reason,
    SeparatePatches as SeparatePatches,
    NO_REASON as NO_REASON,
    FaceFailure as FaceFailure,
    PatchProblem as PatchProblem,
    SolveFailure as SolveFailure,
    check_deadline as check_deadline,
    cross_2d as cross_2d,
    diffusion_reference as diffusion_reference,
    native_call as native_call,
    native_reflection_failure as native_reflection_failure,
    native_solve_failure as native_solve_failure,
    odd_density_message as odd_density_message,
    on_segment as on_segment,
    polygon_failure as polygon_failure,
    segments_cross as segments_cross,
    solve_diffusion as solve_diffusion)

# Shape-typed rows keep NumPy's tolist() typed; untyped row indexing would need a cast.
type Rows = np.ndarray[tuple[int, int], np.dtype[np.float64]]
type FloatVector = np.ndarray[tuple[int], np.dtype[np.float64]]

def fit_polygon(points: list[Vector], angles: float, equal_sides: float,
                deadline: float | None = None) -> list[Vector]:
    """Fit ordered convex 2D corners, trading source displacement against regularity.

    Coordinates are normalized before least squares. Zero controls preserve the
    input exactly; full controls impose equal turns/lengths to numerical tolerance.
    Translation and scale follow the closest fit, not an area-preservation promise.
    """
    if len(points) < 3 or not (0 <= angles <= 1 and 0 <= equal_sides <= 1):
        raise CircleRetry('A polygon needs at least three corners and regularity between 0 and 1.')
    if angles == 0 and equal_sides == 0:
        return [p.copy() for p in points]
    source: Rows = np.array([(p.x, p.y) for p in points], dtype=np.float64)
    center: FloatVector = np.asarray(source.mean(axis=0), dtype=np.float64)
    distances: FloatVector = np.asarray(np.linalg.norm(source-center, axis=1), dtype=np.float64)
    scale = max(float(x) for x in distances)
    if not isfinite(scale) or scale <= 1e-12:
        raise CircleRetry('The selected corners do not span a usable polygon.')
    source = (source-center)/scale
    count = len(points)
    wa = sqrt(angles/max(1-angles, 1e-8))
    we = sqrt(equal_sides/max(1-equal_sides, 1e-8))
    current = source.copy()
    def equations(q: Rows) -> tuple[FloatVector, Rows, FloatVector]:
        edges = np.roll(q, -1, axis=0)-q
        lengths: FloatVector = np.asarray(np.linalg.norm(edges, axis=1), dtype=np.float64)
        if min(lengths.tolist()) < 1e-10:
            raise CircleRetry('Regularizing these corners would collapse a polygon side.')
        phases = np.arctan2(edges[:, 1], edges[:, 0])
        turns = phases-np.roll(phases, 1)-tau/count
        turns = np.arctan2(np.sin(turns), np.cos(turns))
        residual: FloatVector = np.concatenate(
            ((q-source).ravel(), wa*turns, we*(lengths-lengths.mean())))
        return residual, edges, lengths
    def derivatives(edges: Rows, lengths: FloatVector) -> Rows:
        length_j: Rows = np.zeros((count, 2*count))
        phase_j: Rows = np.zeros((count, 2*count))
        length_values = lengths.tolist()
        for i in range(count):
            j = (i+1) % count
            unit: FloatVector = np.asarray(edges[i]/lengths[i], dtype=np.float64)
            ux, uy = unit.tolist()
            gradient = np.array((-uy, ux), dtype=np.float64)/length_values[i]
            length_j[i, 2*i:2*i+2], length_j[i, 2*j:2*j+2] = -unit, unit
            phase_j[i, 2*i:2*i+2], phase_j[i, 2*j:2*j+2] = -gradient, gradient
        jacobian: Rows = np.concatenate((np.eye(2*count), wa*(phase_j-np.roll(phase_j, 1, axis=0)),
                                         we*(length_j-length_j.mean(axis=0))), axis=0)
        return jacobian
    for _ in range(60):
        check_deadline(deadline, 'fitting polygon corners')
        residual, edges, lengths = equations(current)
        jacobian = derivatives(edges, lengths)
        delta: Rows = np.asarray(np.linalg.lstsq(jacobian, -residual, rcond=1e-12)[0],
                                 dtype=np.float64).reshape((count, 2))
        if max(abs(x) for row in delta.tolist() for x in row) < 1e-9:
            break
        energy = float(residual @ residual)
        step = 1.
        for _ in range(16):
            check_deadline(deadline, 'fitting polygon corners')
            trial = current+step*delta
            try:
                error, _, _ = equations(trial)
            except CircleRetry:
                step *= .5
                continue
            if float(error @ error) < energy:
                current = trial
                break
            step *= .5
        else:
            break
    residual, _, _ = equations(current)
    if ((angles == 1 and max(abs(x) for x in residual.tolist()[2*count:3*count])/wa > 1e-4)
            or (equal_sides == 1 and max(abs(x) for x in residual.tolist()[3*count:])/we > 1e-4)):
        raise CircleRetry('The selected corners did not converge to the requested regularity. '
                          + 'Try less regularity or a less distorted corner arrangement.')
    fitted: Rows = current*scale+center
    return [Vector((float(p[0]), float(p[1]), 0.)) for p in fitted.tolist()]
