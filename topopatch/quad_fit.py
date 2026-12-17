# SPDX-License-Identifier: CC0-1.0
"""Experimental fixed-boundary shape descent for evaluating quad search proposals."""
from collections.abc import Callable
from math import sqrt
import numpy as np
from numpy.typing import NDArray
from .adaptive_topology import Patch, reflection_maps

type Rows = np.ndarray[tuple[int, int], np.dtype[np.float64]]


def cross(u: NDArray[np.float64], v: NDArray[np.float64]) -> NDArray[np.float64]:
    return np.stack((u[..., 1]*v[..., 2]-u[..., 2]*v[..., 1],
                     u[..., 2]*v[..., 0]-u[..., 0]*v[..., 2],
                     u[..., 0]*v[..., 1]-u[..., 1]*v[..., 0]), axis=-1)


def dot(u: NDArray[np.float64], v: NDArray[np.float64]) -> NDArray[np.float64]:
    return u[..., 0]*v[..., 0]+u[..., 1]*v[..., 1]+u[..., 2]*v[..., 2]


def relax(patch: Patch, check: Callable[[], None], *, steps: int = 100,
          masks: tuple[int, ...] = ()) -> Patch:
    maps = reflection_maps(patch, masks, 2e-5, check)
    if maps is None:
        raise ValueError('Shape descent requires a symmetric starting topology')
    reflections: list[tuple[NDArray[np.intp], NDArray[np.float64]]] = []
    for mask, mapping in zip(masks, maps, strict=True):
        signs = tuple(-1.0 if mask & (1 << axis) else 1.0 for axis in range(3))
        reflections.append((np.array(mapping, dtype=np.intp), np.array(signs, dtype=np.float64)))
    coordinates: Rows = np.array(patch.points, dtype=np.float64)
    faces = np.array(patch.faces, dtype=np.intp)
    initial: NDArray[np.float64] = coordinates[faces]
    normals = cross(initial[:, 1]-initial[:, 0], initial[:, 3]-initial[:, 0])
    normal = np.array([float(np.sum(normals[:, axis])) for axis in range(3)], dtype=np.float64)
    normal_length = sqrt(float(np.sum(normal*normal)))
    if normal_length > 0:
        normal /= normal_length
    scale = max(sqrt(sum((a-b)**2 for a, b in zip(point, patch.points[0])))
                for point in patch.points)
    regularization = 0.0

    def conditions(points: NDArray[np.float64], rows: NDArray[np.intp]) -> NDArray[np.float64]:
        corners: NDArray[np.float64] = points[rows]
        u: NDArray[np.float64] = np.roll(corners, -1, axis=1)-corners
        v: NDArray[np.float64] = np.roll(corners, 1, axis=1)-corners
        area = dot(cross(u, v), normal)
        if regularization == 0 and float(np.min(area)) <= scale*scale*1e-12:
            return np.full(area.shape,float('inf'),dtype=np.float64)
        if regularization > 0:
            root = np.sqrt(area*area+4*regularization*regularization)
            negative = area < 0
            positive_area = .5*(area+root)
            positive_area[negative] = (2*regularization*regularization
                                      / (root[negative]-area[negative]))
            area = positive_area
        return (dot(u, u)+dot(v, v))/(2*area)

    def cost(points: NDArray[np.float64]) -> float:
        values = conditions(points,faces)
        return float(np.mean(values)+.1*np.max(values))

    current = cost(coordinates)
    if not np.isfinite(current):
        if steps == 0:
            return patch
        fixed = faces < patch.boundary
        fixed_corners = fixed & np.roll(fixed, 1, axis=1) & np.roll(fixed, -1, axis=1)
        area = dot(cross(np.roll(initial, -1, axis=1)-initial,
                         np.roll(initial, 1, axis=1)-initial), normal)
        if np.any(fixed_corners & (area <= scale*scale*1e-12)):
            return patch  # This corner cannot become positive without moving the boundary.
        # A smooth positive denominator supplies a descent direction at inverted corners.
        # It is only a fitting objective; ordinary final validity checks remain mandatory.
        regularization = max(scale*scale*1e-5, 1e-24)
        current = cost(coordinates)
    for _ in range(steps):
        check()
        corners: NDArray[np.float64] = coordinates[faces]
        u = np.roll(corners,-1,axis=1)-corners
        v = np.roll(corners,1,axis=1)-corners
        area = dot(cross(u,v),normal)
        root = np.sqrt(area*area+4*regularization*regularization)
        denominator = area.copy()
        if regularization > 0:
            denominator = .5*(area+root)
            negative = area < 0
            denominator[negative] = 2*regularization*regularization/(root[negative]-area[negative])
        values = (dot(u,u)+dot(v,v))/(2*denominator)
        factor = values/(area if regularization == 0 else root)
        du = u/denominator[...,None]-factor[...,None]*cross(v,normal)
        dv = v/denominator[...,None]-factor[...,None]*cross(normal,u)
        maximum_value = float(np.max(values))
        tied = np.abs(values-maximum_value) <= abs(maximum_value)*1e-12
        weights = 1/values.size + .1*tied/int(np.count_nonzero(tied))
        gradient: Rows = np.zeros_like(coordinates)
        np.add.at(gradient,faces,-weights[...,None]*(du+dv))
        np.add.at(gradient,np.roll(faces,-1,axis=1),weights[...,None]*du)
        np.add.at(gradient,np.roll(faces,1,axis=1),weights[...,None]*dv)
        gradient[:patch.boundary] = 0.
        check()
        gradient -= dot(gradient, normal)[:, None]*normal
        maximum = sqrt(float(np.max(dot(gradient, gradient))))
        if maximum*scale < 1e-8 or not np.isfinite(maximum):
            break
        gradient *= scale*.05/maximum
        for backtrack in range(20):
            check()
            proposed: Rows = coordinates-gradient*(.5**backtrack)
            for mapping, signs in reflections:
                proposed = (proposed+proposed[mapping]*signs)*.5
            proposed[:patch.boundary] = coordinates[:patch.boundary]
            value = cost(proposed)
            if value < current-1e-9:
                coordinates, current = proposed, value
                break
        else:
            break
    if regularization > 0:
        regularization = 0.
        if not np.isfinite(cost(coordinates)):
            return patch  # Incomplete untangling does not replace the original proposal.
    return Patch(patch.boundary, tuple((float(x), float(y), float(z))
                 for x, y, z in coordinates.tolist()), patch.faces)
