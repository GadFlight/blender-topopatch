# SPDX-License-Identifier: CC0-1.0
"""Fit annular Flat and Dome heights against both rims in the Python fallback."""
from collections.abc import Callable, Iterable
import numpy as np
from mathutils import Vector
from .adaptive_topology import Patch
from . import batch_patch, geometry
from .geometry_core import area
from .patch_intersections import triangles_clear


def shape(layout: Patch, rings: tuple[tuple[int,...],...], source: Iterable[list[Vector]],
          goal: str, deadline: float | None, clear: Callable[[Patch],bool]) -> tuple[Patch,float]:
    points=[Vector(p) for p in layout.points]
    fixed=set(v for r in rings for v in r)
    center=sum((points[i] for i in sorted(fixed)),Vector())/len(fixed)
    offsets=np.array([tuple(points[i]-center) for i in sorted(fixed)],dtype=np.float64)
    basis=np.linalg.svd(offsets,full_matrices=False)[2]
    normal=Vector((basis.item(2,0),basis.item(2,1),basis.item(2,2)))
    segments=[[(points[i],points[j]-points[i]) for i,j in zip(r,r[1:]+r[:1])] for r in rings]
    def profile(p: Vector) -> tuple[float,float]:
        geometry.check_deadline(deadline,'fitting the band height')
        distances: list[float]=[]
        heights: list[float]=[]
        for ring in segments:
            closest=min((a+d*min(1.,max(0.,(p-a).dot(d)/d.length_squared)) if d.length_squared else a
                         for a,d in ring),key=lambda q:(q-p).length_squared)
            distances.append((p-closest).length)
            heights.append((closest-center).dot(normal))
        if len(rings)>2:
            nearest=max(min(distances),1e-30)
            weights=[nearest/max(d,1e-30) for d in distances]
            total=sum(weights)
            base=sum(w*h for w,h in zip(weights,heights))/total
            spread=1.-sum((w/total)*(w/total) for w in weights)
            return base,spread*len(rings)/(len(rings)-1)
        t=distances[0]/max(sum(distances),1e-30)
        return heights[0]*(1-t)+heights[1]*t,4*t*(1-t)
    height=weight=0.
    if goal=='DOME':
        for face in source:
            p=sum(face,Vector())/len(face)
            base,w=profile(p)
            face_area=area(face)
            height+=face_area*w*((p-center).dot(normal)-base)
            weight+=face_area*w*w
        if weight:
            height/=weight
    target=points.copy()
    for i,p in enumerate(points):
        if i not in fixed:
            base,w=profile(p)
            target[i]=p+normal*(base+height*w-(p-center).dot(normal))
    return fit_positions(layout,points,target,deadline,clear)


def fit_positions(layout: Patch, points: list[Vector], target: list[Vector],
                  deadline: float | None, clear: Callable[[Patch],bool]) -> tuple[Patch,float]:
    for attempt in range(17):
        fraction=.5**attempt if attempt<16 else 0.
        trial=[p+(q-p)*fraction for p,q in zip(points,target)]
        patch=Patch(layout.boundary,tuple((p.x,p.y,p.z) for p in trial),layout.faces)
        checked=batch_patch.checked(patch,None,deadline)
        if checked is not None and triangles_clear(checked,deadline) and clear(checked):
            return checked,fraction
    raise geometry.CircleRetry('Every tested placement folded a face or crossed the surrounding mesh.')
