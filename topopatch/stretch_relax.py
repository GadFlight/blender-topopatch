# SPDX-License-Identifier: CC0-1.0
"""Relaxation that minimizes the fill's total stretch (native `stretch_relax`, which explains
the measure). The total grows without bound as a corner closes, so a step that lowers it cannot
turn a face over or shrink an edge to nothing. All vertices are solved for together."""
from collections.abc import Callable
from dataclasses import dataclass
from math import cos, pi, sin, tan
import numpy as np
from .batch_arrays import Integers, integer_list
from .geometry_core import check_deadline
from .relax_start import Doubles, Moved, Scalars, Start

ROUNDS = 40
SETTLED = 1e-5
"""A round that lowers the total by less than this share of it is the last."""
RESIDUAL = 1e-4
"""The solve for a step ends at this share of its first squared residual, or after `SOLVES`."""
SOLVES = 200
ATTEMPTS = 14
"""How often a step is shortened. Vertices that still block it after `STUBBORN` sit it out."""
STUBBORN = 10


@dataclass(frozen=True,slots=True)
class Corners:
    """The corners of faces that have a vertex to move."""
    at: Integers
    next: Integers
    previous: Integers
    face: Integers
    weight: Scalars
    """Scales each corner so that a regular face's corners add up to its area."""
    twice_cosine: Scalars


@dataclass(frozen=True,slots=True)
class Shape:
    """Each corner's arms, the area they span and the squared length that area is judged by."""
    u: Doubles
    v: Doubles
    open: Scalars
    size: Scalars


def dot(a: Doubles, b: Doubles) -> Scalars:
    return np.asarray(np.sum(a*b,axis=1),dtype=np.float64)


def cross(a: Doubles, b: Doubles) -> Doubles:
    return np.asarray(np.cross(a,b),dtype=np.float64)


def scaled(a: Doubles, factor: Scalars) -> Doubles:
    return np.asarray(a*factor[:,None],dtype=np.float64)


def unit(a: Doubles) -> Doubles:
    return scaled(a,1/np.maximum(np.sqrt(dot(a,a)),1e-300))


def total(values: Scalars) -> float:
    return float(np.sum(values))


def find_corners(start: Start) -> Corners:
    rows: list[tuple[int,int,int,int]] = []
    shapes: list[tuple[float,float]] = []
    for index,face in enumerate(start.layout.faces):
        sides = len(face)
        angle = pi*(1-2/sides)
        areas = 4*sin(angle)*tan(pi/sides)
        for i,at in enumerate(face):
            corner = at,face[(i+1)%sides],face[i-1]
            if not start.blocked.issuperset(corner):
                rows.append((*corner,index))
                shapes.append((1/(4*sin(angle)**2*areas),2*cos(angle)))
    table: Integers = np.array(rows,dtype=np.int32).reshape(-1,4)
    weights: Doubles = np.array(shapes,dtype=np.float64).reshape(-1,2)
    return Corners(table[:,0],table[:,1],table[:,2],table[:,3],weights[:,0],weights[:,1])


def measure(points: Doubles, corners: Corners, normals: Doubles) -> Shape:
    u: Doubles = points[corners.next]-points[corners.at]
    v: Doubles = points[corners.previous]-points[corners.at]
    return Shape(u,v,dot(cross(u,v),normals[corners.face]),
                 np.asarray(dot(u,u)+dot(v,v)-corners.twice_cosine*dot(u,v),dtype=np.float64))


def charged(opening: Scalars, slack: Scalars) -> Scalars:
    """The area each corner is charged for. One that starts closed has slack, which keeps its
    charge finite and pushes it open; every other corner is charged for its own area."""
    return np.where(slack>0,(opening+np.sqrt(opening*opening+slack*slack))/2,opening)


def find_step(corners: Corners, shape: Shape, slack: Scalars, normals: Doubles, count: int,
              tangent: Callable[[Doubles],Doubles], deadline: float | None) -> Doubles:
    """The step to the lowest point of the total's second-order model around the points,
    without the curvature that could make it concave, by conjugate gradients."""
    def gather(du: Doubles, dv: Doubles) -> Doubles:
        """Each corner's pull on its arms' ends, taken from its own vertex."""
        columns = [np.bincount(corners.next,du[:,k],count)+np.bincount(corners.previous,dv[:,k],count)
                   -np.bincount(corners.at,du[:,k]+dv[:,k],count) for k in range(3)]
        return np.asarray(np.stack(columns,axis=1),dtype=np.float64)
    u,v = shape.u,shape.v
    n: Doubles = normals[corners.face]
    area = charged(shape.open,slack)
    root = np.sqrt(shape.open*shape.open+slack*slack)
    follows: Scalars = np.where(slack>0,(1+shape.open/np.maximum(root,1e-300))/2,1.)
    ratio: Scalars = shape.size/area
    along: Scalars = 2*corners.weight*ratio
    across: Scalars = 2*corners.weight/area
    grown_u,grown_v = 2*u-scaled(v,corners.twice_cosine),2*v-scaled(u,corners.twice_cosine)
    opened_u,opened_v = scaled(cross(v,n),follows),scaled(cross(n,u),follows)
    square: Scalars = corners.weight*ratio*ratio
    gradient = gather(scaled(grown_u,along)-scaled(opened_u,square),
                      scaled(grown_v,along)-scaled(opened_v,square))
    bend_u: Doubles = grown_u-scaled(opened_u,ratio)
    bend_v: Doubles = grown_v-scaled(opened_v,ratio)
    both: Doubles = bend_u+bend_v
    diagonal = (np.bincount(corners.next,2*along+across*dot(bend_u,bend_u)/2,count)
                +np.bincount(corners.previous,2*along+across*dot(bend_v,bend_v)/2,count)
                +np.bincount(corners.at,along*(4-2*corners.twice_cosine)+across*dot(both,both)/2,count))
    scale: Scalars = 1/np.maximum(diagonal,1e-300)
    step: Doubles = np.zeros((count,3),dtype=np.float64)
    left = tangent(-gradient)
    toward = scaled(left,scale)
    size = first = total(dot(left,toward))
    for _ in range(SOLVES):
        if size<=RESIDUAL*first:
            break
        check_deadline(deadline,'redistributing the source surface')
        du: Doubles = toward[corners.next]-toward[corners.at]
        dv: Doubles = toward[corners.previous]-toward[corners.at]
        shared: Scalars = across*(dot(bend_u,du)+dot(bend_v,dv))
        bent = tangent(gather(
            scaled(2*du-scaled(dv,corners.twice_cosine),along)+scaled(bend_u,shared),
            scaled(2*dv-scaled(du,corners.twice_cosine),along)+scaled(bend_v,shared)))
        curve = total(dot(toward,bent))
        if curve<=0:
            break
        length = size/curve
        step = step+length*toward
        left = left-length*bent
        following = total(dot(left,left)*scale)
        toward = scaled(left,scale)+following/size*toward
        size = following
    return step


def settle(start: Start, deadline: float | None) -> Moved:
    points = start.source.copy()
    earlier = [start.source]
    corners = find_corners(start)
    count = len(points)
    fixed = np.zeros(count,dtype=np.bool_)
    fixed[list(start.blocked)] = True
    moving = set(integer_list(np.flatnonzero(~fixed).astype(np.int32)))
    if not len(corners.at):
        return Moved(points,earlier)
    for index in range(ROUNDS):
        check_deadline(deadline,'redistributing the source surface')
        normals = start.normals(points)
        outward: Doubles = np.zeros_like(points)
        for group in start.groups:
            np.add.at(outward,group.indices,normals[group.members,None,:])
        outward,normals = unit(outward),unit(normals)
        def tangent(moves: Doubles, outward: Doubles = outward) -> Doubles:
            """Keep moves on the surface and fixed vertices in place."""
            flat: Doubles = moves-scaled(outward,dot(moves,outward))
            flat[fixed] = 0.
            return flat
        shape = measure(points,corners,normals)
        typical = total(np.abs(shape.open))/len(shape.open)
        slack: Scalars = np.where(shape.open>0,0.,1e-3*typical-shape.open)
        before = total(corners.weight*shape.size*shape.size/charged(shape.open,slack))
        step = find_step(corners,shape,slack,normals,count,tangent,deadline)
        limits = start.turns(points)
        shares: Scalars = np.ones(count,dtype=np.float64)
        lowered: Doubles | None = None
        after = before
        for attempt in range(ATTEMPTS):
            check_deadline(deadline,'redistributing the source surface')
            proposed = points.copy()
            for v in moving:
                share = shares.item(v)
                if share:
                    hit = start.nearest(points.item(v,0)+share*step.item(v,0),
                                        points.item(v,1)+share*step.item(v,1),
                                        points.item(v,2)+share*step.item(v,2))
                    proposed[v] = hit.x,hit.y,hit.z
            start.pair(proposed,moving)
            # Vertices move together, often past several faces, so slowing only those around a
            # closed corner would leave the others to run into them.
            shape = measure(proposed,corners,normals)
            closed = np.asarray((shape.open<=0)&(slack==0),dtype=np.bool_)
            held = {v for row in (corners.at,corners.next,corners.previous) for v in integer_list(row[closed])}
            if held and attempt<STUBBORN:
                shares *= .5
                continue
            # The total does not see folds or invalid faces: slow only what makes them.
            held.update(v for f in start.unusable(proposed,limits,deadline) for v in start.layout.faces[f])
            if held:
                start.partners(held)
                shares[list(held)] *= .5 if attempt<STUBBORN else 0.
                continue
            after = total(corners.weight*shape.size*shape.size/charged(shape.open,slack))
            if after<before:
                lowered = proposed
                break
            shares *= .5
        if lowered is None or not start.still_matched(lowered,deadline):
            break
        if index in (1,4):
            earlier.append(points)
        points = lowered
        if before-after<SETTLED*before:
            break
    return Moved(points,earlier)
