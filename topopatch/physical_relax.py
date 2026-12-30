# SPDX-License-Identifier: CC0-1.0
"""Fixed-rim smoothing constrained to an immutable physical surface: averaging neighbors, or
minimizing stretch (`stretch_relax`) when the user chose that.

`smooth` is the Python fallback and the parity reference for
`native/crates/search/src/physical_relax.rs`.
"""
from dataclasses import dataclass
from contextvars import ContextVar
from math import radians, sqrt, tau
import numpy as np
from .adaptive_topology import GuideMesh, Patch, Point
from .batch_arrays import Integers, integer_list
from .batch_data import MeshData
from . import batch_face_checks, stretch_relax
from .candidate_symmetry import reflection_maps
from .patch_intersections import triangles_clear
from .geometry_core import check_deadline, CircleRetry, Reason, PatchProblem
from .relax_start import (Cells, CornerGroup, Doubles, Moved, Scalars, Start,
                          surface as surface)
from .symmetry import MIRROR_DISTANCE

least_stretch: ContextVar[bool] = ContextVar('least_stretch',default=False)
"""Relax by minimizing stretch (`stretch_relax`) instead of averaging (`Budget::least_stretch`)."""

OPEN = 25.
"""Corners sharper or flatter than this many degrees are opened after averaging."""
WORST = 5.
"""Corners past this many degrees may not get worse."""
STEP = .5
"""How far an averaging step goes toward the average of the neighbors."""
CARRY = .8
"""The share of a vertex's previous move that its next averaging step carries on, unless it
overshot. Averaging alone needs rounds in proportion to the square of the rings between two
fixed curves."""


@dataclass(frozen=True,slots=True)
class Corners:
    """Per face corner: the squared cosine (past 180 degrees, two minus the cosine), and the
    value it may not worsen past. Per face: the squared ratio of its longest edge to its
    shortest, and the largest such ratio of a right triangle with one of its sharp corners."""
    pinch: Scalars
    bound: Scalars
    ratio: Scalars
    sharp: Scalars


def average(start: Start, deadline: float | None) -> Moved:
    """Move vertices toward the average of their neighbors.

    Neighbor averaging redistributes edge lengths. A second pass opens pinched
    corners. Each pass shortens moves locally where a face would turn over or lose its shape,
    a join or quad would fold, a corner would get worse than `WORST`, or a face would get
    thinner than the fill's thinnest was.
    """
    layout,source,groups = start.layout,start.source,start.groups
    corners,offsets,corner_faces = start.corners,start.offsets,start.corner_faces
    blocked = start.blocked
    neighbors = [set[int]() for _ in range(len(source))]
    for face in layout.faces:
        for a,b in zip(face,face[1:]+face[:1]):
            neighbors[a].add(b);neighbors[b].add(a)
    rows = [sorted(row) for row in neighbors]
    original_normals = start.normals(source)
    # A vertex where many faces meet cannot give them all open corners. The rim's vertices turn
    # less than a full circle inside the patch, so nothing is known about their even share.
    even: Scalars = np.array([tau if v<layout.boundary else tau/max(len(row),1) for v,row in enumerate(rows)],
                             dtype=np.float64)
    def measure(points: Doubles) -> Corners:
        pinch = np.zeros(len(corners),dtype=np.float64)
        bound = np.zeros(len(corners),dtype=np.float64)
        ratio = np.zeros(len(layout.faces),dtype=np.float64)
        sharp = np.zeros(len(layout.faces),dtype=np.float64)
        for group in groups:
            members,indices = group.members,group.indices
            xyz: Cells = points[indices]
            edges = xyz-np.roll(xyz,1,axis=1)
            lengths: Doubles = np.asarray(np.sum(np.square(edges),axis=2),dtype=np.float64)
            dots: Doubles = np.asarray(np.sum(edges*np.roll(edges,-1,axis=1),axis=2),dtype=np.float64)
            cos2 = np.square(dots)/np.maximum(lengths*np.roll(lengths,-1,axis=1),1e-300)
            acute = dots<0
            if indices.shape[1]==4:
                # Past 180 degrees, the squared cosine alone starts improving again.
                normal = np.cross(xyz[:,2]-xyz[:,0],xyz[:,3]-xyz[:,1])
                turns = np.cross(edges,np.roll(edges,-1,axis=1))
                reflex = np.asarray(np.sum(turns*normal[:,None,:],axis=2),dtype=np.float64)<0.
                cos2 = np.where(reflex,2.-np.sqrt(cos2)*np.sign(dots),cos2)
                acute &= ~reflex
            worst = np.where(dots<0,np.minimum(radians(WORST),.1*even[indices]),radians(WORST))
            slots = offsets[members][:,None]+np.arange(indices.shape[1],dtype=np.int32)
            pinch[slots] = cos2
            bound[slots] = np.square(np.cos(worst))
            ordered: Doubles = np.sort(lengths,axis=1)
            ratio[members] = ordered[:,-1]/np.maximum(ordered[:,0],1e-300)
            sharp[members] = np.max(np.where(acute,cos2/np.maximum(1-cos2,1e-12),0.),axis=1)
        return Corners(pinch,bound,ratio,sharp)
    raw = measure(source)
    # A sharp corner counts as thin, so a fill of even edges and sharp corners can open them.
    thinnest = max(float(np.max(raw.ratio)),float(np.max(raw.sharp)))
    points = source.copy()
    previous = points
    earlier: list[Doubles] = [source]
    pinned = np.zeros(len(points),dtype=np.bool_)
    pinned[list(blocked)] = True
    movable = {v for v in range(layout.boundary,len(points)) if v not in blocked and rows[v]}
    for correction,passes in ((False,30),(True,48)):
        for _pass in range(passes):
            # A join may turn past a right angle only as far as it already does.
            limits = start.turns(points)
            current = measure(points)
            if correction:
                delta = np.zeros_like(points)
                # `physical_relax.rs` accumulates each corner's three terms in face order with
                # these expressions. Matching both keeps the engines' sums bit-identical.
                targets = np.empty((len(corners),3),dtype=np.int32)
                terms = np.zeros((len(corners),3,3),dtype=np.float64)
                for group in groups:
                    members,indices = group.members,group.indices
                    xyz: Cells = points[indices]
                    prev = np.roll(indices,1,axis=1)
                    following = np.roll(indices,-1,axis=1)
                    u = points[prev]-xyz
                    v = points[following]-xyz
                    aa: Doubles = np.asarray(np.sum(u*u,axis=2),dtype=np.float64)
                    bb: Doubles = np.asarray(np.sum(v*v,axis=2),dtype=np.float64)
                    ab: Doubles = np.asarray(np.sum(u*v,axis=2),dtype=np.float64)
                    aim = np.where(ab>0,np.minimum(radians(OPEN),.5*even[indices]),radians(OPEN))
                    pinched = (ab*ab>np.square(np.cos(aim))*aa*bb) & (np.minimum(aa,bb)>0)
                    with np.errstate(divide='ignore',invalid='ignore'):
                        la = np.sqrt(aa)[:,:,None];lb = np.sqrt(bb)[:,:,None]
                        cosine = np.clip(ab[:,:,None]/(la*lb),-1.,1.)
                        # Only a movable endpoint can change a corner with two pins.
                        scale = np.where(pinned[indices] & pinned[prev],3.*bb,
                                         np.where(pinned[indices] & pinned[following],3.*aa,np.minimum(aa,bb)))
                        weight = (.3*np.sign(cosine)*(aim[:,:,None]-np.arccos(np.abs(cosine)))
                                  *scale[:,:,None]/np.sqrt(np.maximum(1-cosine*cosine,1e-12)))
                        ga = np.where(pinched[:,:,None],weight*(v/lb-cosine*u/la)/la,0.)
                        gb = np.where(pinched[:,:,None],weight*(u/la-cosine*v/lb)/lb,0.)
                    slots = offsets[members][:,None]+np.arange(indices.shape[1],dtype=np.int32)
                    targets[slots] = np.stack((prev,following,indices),axis=2)
                    terms[slots] = np.stack((-ga,-gb,ga+gb),axis=2)
                np.add.at(delta,targets.reshape(-1),terms.reshape(-1,3))
                displacements = {v:tuple(delta.item(v,k) for k in range(3)) for v in movable}
            else:
                displacements = {v:averaging_step(points,previous,v,rows[v]) for v in movable}
            vertex_normals = np.zeros_like(points)
            current_normals = start.normals(points)
            for group in groups:
                members,indices = group.members,group.indices
                np.add.at(vertex_normals,indices,current_normals[members,None,:])
            for v,d in displacements.items():
                n = tuple(vertex_normals.item(v,k) for k in range(3))
                # Written out: the builtin `sum` compensates rounding, which the engine does not.
                nn = n[0]*n[0]+n[1]*n[1]+n[2]*n[2]
                if nn:
                    factor = (d[0]*n[0]+d[1]*n[1]+d[2]*n[2])/nn
                    displacements[v] = d[0]-factor*n[0],d[1]-factor*n[1],d[2]-factor*n[2]
            proposed = points.copy()
            moving = {v for v in movable if any(displacements[v])}
            start.partners(moving)
            min_step = .001 if correction else .03125
            fractions: Scalars = np.full(len(points),1. if correction else STEP,dtype=np.float64)
            while moving:
                check_deadline(deadline,'redistributing the source surface')
                for v in moving:
                    if fractions.item(v)<min_step:
                        proposed[v] = points[v]
                    else:
                        x,y,z = displacements[v]
                        share = fractions.item(v)
                        hit = start.nearest(points.item(v,0)+share*x,points.item(v,1)+share*y,
                                            points.item(v,2)+share*z)
                        proposed[v] = hit.x,hit.y,hit.z
                start.pair(proposed,{v for v in moving if fractions.item(v)>=min_step})
                ns = start.normals(proposed)
                bad = start.unusable(proposed,limits,deadline)
                orientation: Scalars = np.asarray(np.sum(ns*original_normals,axis=1),dtype=np.float64)
                bad.update(integer_list(np.flatnonzero(orientation<=0).astype(np.int32)))
                measured = measure(proposed)
                worse = measured.pinch>np.maximum(measured.bound,current.pinch)*(1+1e-7)
                bad.update(integer_list(corner_faces[worse]))
                uneven = measured.ratio>np.maximum(thinnest,current.ratio)*(1+1e-7)
                bad.update(integer_list(np.flatnonzero(uneven).astype(np.int32)))
                moving = {v for f in bad for v in layout.faces[f]
                          if any(proposed.item(v,k)!=points.item(v,k) for k in range(3))}
                start.partners(moving)
                fractions[list(moving)] *= .5
            if np.array_equal(proposed,points):
                break
            if not start.still_matched(proposed,deadline):
                break
            if _pass==1 or (correction and _pass in (0,3)):
                earlier.append(points)
            previous,points = points,proposed
    return Moved(points,earlier)


def smooth(layout: Patch, masks: tuple[int,...], deadline: float | None,
           fixed: tuple[int,...] = (), *, source_ids: tuple[int, ...] | None = None,
           source_surface: GuideMesh | None = None,
           partners: tuple[tuple[int,...],...] | None = None,
           searching: bool = False) -> Patch:
    """Relax interior vertices on the supplied or completed surface, as the user chose in the
    preferences. A search passes `searching`, so the choice cannot change what it finds.

    The rim, `fixed` vertices and the mirror partners of both stay in place.
    """
    check_deadline(deadline,'smoothing the completed surface')
    if not layout.faces:
        raise CircleRetry('The patch has no surface triangles to guide relaxation.')
    tolerance = MIRROR_DISTANCE
    maps = partners if partners is not None else reflection_maps(layout,masks,tolerance,deadline)
    if maps is None:
        # Nearby distinct rim vertices can have exact, unique reflected partners.
        tolerance = 0.
        maps = reflection_maps(layout,masks,tolerance,deadline)
    if maps is None:
        raise CircleRetry('The patch has no matching layout across the enabled mirror axes.')
    # Mesh coordinates are single precision, and the engine smooths from those values.
    source: Doubles = np.array(layout.points,dtype=np.float32).astype(np.float64)
    corners: Integers = np.array([v for face in layout.faces for v in face],dtype=np.int32)
    offsets: Integers = np.concatenate((np.zeros(1,dtype=np.int32),
        np.cumsum([len(face) for face in layout.faces],dtype=np.int32)))
    # Faces grouped by corner count, so each group's corners form one rectangular index array.
    sizes = np.diff(offsets)
    groups: list[CornerGroup] = []
    for size in sorted(set(integer_list(sizes))):
        members: Integers = np.flatnonzero(np.equal(sizes,size)).astype(np.int32)
        groups.append(CornerGroup(members,corners[offsets[members][:,None]+np.arange(size,dtype=np.int32)]))
    # Each edge two faces share, as the flattened corner that starts it in either face.
    starts: dict[tuple[int,int],int] = {}
    pairs: list[tuple[int,int]] = []
    for index,face in enumerate(layout.faces):
        for i,(a,b) in enumerate(zip(face,face[1:]+face[:1])):
            corner = offsets.item(index)+i
            other = starts.pop((b,a),None)
            if other is None:
                starts[a,b] = corner
            else:
                pairs.append((other,corner))
    shared: Integers = np.array(pairs,dtype=np.int32).reshape(-1,2)
    corner_faces: Integers = np.repeat(np.arange(len(layout.faces),dtype=np.int32),sizes)
    invalid = batch_face_checks.failures(source[corners].astype(np.float32),offsets,deadline)
    if invalid:
        reason = 'A starting face could not be split into stable, consistently oriented triangles.'
        if source_ids is not None:
            # An existing face: Repair Intersections can reshape it where the operator offers it.
            problem = PatchProblem(reason, {source_ids[v] for v in layout.faces[invalid[0]]})
            problem.reasons = Reason.INVALID_START
            raise problem
        raise CircleRetry(reason)
    # Blender's array-based BVH is the Python fallback primitive, not a scratch BMesh.
    guide = GuideMesh(layout.points,layout.faces) if source_surface is None else source_surface
    tree = surface(np.asarray(guide.points,dtype=np.float32),
                   [np.array(face,dtype=np.int32) for face in guide.faces],deadline)
    if tree is None:
        raise CircleRetry('The completed surface cannot guide smoothing.')
    blocked = set(range(layout.boundary))|set(fixed)
    for mapping in maps:
        blocked.update(mapping[i] for i in tuple(blocked))
    start = Start(layout,masks,maps,tolerance,partners is None,source,tuple(groups),corners,offsets,
                  corner_faces,shared,frozenset(blocked),tree)
    squared_normals = np.asarray(np.sum(start.normals(source)**2, axis=1), dtype=np.float64)
    if not np.all(squared_normals > 0):
        raise CircleRetry('A face in the patch has no usable normal before relaxation.')
    moved = (stretch_relax.settle if least_stretch.get() and not searching else average)(start,deadline)
    placements = [moved.points,*reversed(moved.earlier)]
    crossing: list[int] = []
    for placement in placements:
        # An unmoved vertex keeps its exact input rather than the single-precision copy.
        fitted = Patch(layout.boundary,tuple(
            layout.points[i] if all(p.item(k)==source.item(i,k) for k in range(3)) else (p.item(0),p.item(1),p.item(2))
            for i,p in enumerate(placement)),layout.faces)
        if triangles_clear(fitted,deadline,
                           (lambda a,b: crossing.extend((a,b))) if placement is source else None,
                           stop_at_first=True):
            return fitted
    reason = 'The starting faces of the patch intersect.'
    error = CircleRetry(reason,reasons=Reason.RELAX_INTERSECTION)
    if source_ids is not None:
        error.vertices = tuple(sorted({source_ids[v] for f in crossing for v in layout.faces[f]}))
    raise error


def on_source(layout: Patch, source: MeshData, faces: tuple[int,...], deadline: float | None,
              masks: tuple[int,...] = (), fixed: tuple[int,...] = (), *,
              partners: tuple[tuple[int,...],...] | None = None) -> Patch:
    polygons=[integer_list(source.corners(f)) for f in faces]
    rows=sorted({v for poly in polygons for v in poly})
    indices={v:i for i,v in enumerate(rows)}
    surface=GuideMesh(tuple((p.x,p.y,p.z) for v in rows for p in (source.point(v),)),
                      tuple(tuple(indices[v] for v in poly) for poly in polygons))
    return smooth(layout,masks,deadline,fixed,source_surface=surface,partners=partners)


def averaging_step(points: Doubles, previous: Doubles, v: int, neighbors: list[int]) -> Point:
    """The way to the neighbors' average, with part of the last move unless that overshot.

    Fading the carry out by direction keeps rounding from deciding whether there is any."""
    x,y,z = neighbor_average(points,neighbors)
    px,py,pz = x-points.item(v,0),y-points.item(v,1),z-points.item(v,2)
    lx,ly,lz = (points.item(v,k)-previous.item(v,k) for k in range(3))
    lengths = sqrt((px*px+py*py+pz*pz)*(lx*lx+ly*ly+lz*lz))
    carry = CARRY/STEP*min(1.,max(0.,(px*lx+py*ly+pz*lz)/max(lengths,1e-300)))
    return px+carry*lx,py+carry*ly,pz+carry*lz


def neighbor_average(points: Doubles, neighbors: list[int]) -> Point:
    def coordinate(k: int) -> float:
        # Plain left-to-right addition, as the engine sums; the builtin `sum` compensates rounding.
        total = 0.
        for j in neighbors:
            total += points.item(j,k)
        return total/len(neighbors)
    return coordinate(0),coordinate(1),coordinate(2)
