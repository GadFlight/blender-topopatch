# SPDX-License-Identifier: CC0-1.0
"""Fixed-rim neighbor smoothing constrained to an immutable physical surface.

`relax` is the production entry; `smooth` is the Python fallback and the parity reference
for `native/src/physical_relax.rs`.
"""
from math import cos, radians
import numpy as np
from mathutils import Vector
from mathutils.bvhtree import BVHTree
from .surface_nearest import nearest_tied, polygon_tree
from .adaptive_topology import Patch, Point, same_reflection_maps
from .batch_arrays import Integers, Floats, integer_list
from .batch_data import MeshData
from . import batch_face_checks
from .candidate_symmetry import reflection_maps
from .patch_intersections import triangles_clear
from .analysis_engine import RelaxSurface
from .geometry_core import check_deadline, CircleRetry, Reason, PatchProblem
from .symmetry import MIRROR_DISTANCE
from .fill_score import cells

type Scalars = np.ndarray[tuple[int,...],np.dtype[np.float64]]
type Doubles = np.ndarray[tuple[int,int],np.dtype[np.float64]]


def same_maps(points: Doubles, masks: tuple[int,...], maps: tuple[tuple[int,...],...],
              tolerance: float, deadline: float | None = None) -> bool:
    """Check that the moved points preserve the exact-first mirror correspondence."""
    def check() -> None:
        check_deadline(deadline, 'matching adaptive symmetry')

    return same_reflection_maps(points, masks, maps, tolerance, check)


def surface(points: Floats, polygons: list[Integers], deadline: float | None) -> BVHTree | None:
    """Index the valid polygons for nearest-point queries; None when no polygon is valid."""
    corners = np.concatenate(polygons)
    offsets = np.concatenate((np.zeros(1,dtype=np.int32),
        np.cumsum([len(face) for face in polygons],dtype=np.int32)))
    invalid = set(batch_face_checks.failures(points[corners],offsets,deadline))
    faces = [tuple(face.item(j) for j in range(len(face)))
        for i,face in enumerate(polygons) if i not in invalid]
    check_deadline(deadline,'preparing the fixed relaxation surface')
    if not faces:
        return None
    return polygon_tree([(points.item(i,0),points.item(i,1),points.item(i,2))
        for i in range(len(points))], faces)[0]


def smooth(layout: Patch, masks: tuple[int,...], deadline: float | None,
           fixed: tuple[int,...] = (), *, source_ids: tuple[int, ...] | None = None,
           source_surface: RelaxSurface | None = None, corners_only: bool = False) -> Patch:
    """Average interior vertices toward their neighbors on the supplied or completed surface.

    The rim, `fixed` vertices and the mirror partners of both stay in place.
    Neighbor averaging redistributes edge lengths. A second pass opens pinched
    corners. Each pass shortens moves locally to preserve valid oriented faces.
    """
    check_deadline(deadline,'smoothing the completed surface')
    if not layout.faces:
        raise CircleRetry('The patch has no surface triangles to guide relaxation.')
    tolerance = MIRROR_DISTANCE
    maps = reflection_maps(layout,masks,tolerance,deadline)
    if maps is None:
        # Nearby distinct rim vertices can have exact, unique reflected partners.
        tolerance = 0.
        maps = reflection_maps(layout,masks,tolerance,deadline)
    if maps is None:
        raise CircleRetry('The patch has no matching layout across the enabled mirror axes.')
    # Mesh coordinates are single precision, and the engine smooths from those values.
    source: Doubles = np.array(layout.points,dtype=np.float32).astype(np.float64)
    neighbors = [set[int]() for _ in range(len(source))]
    for face in layout.faces:
        check_deadline(deadline,'indexing the completed surface')
        for a,b in zip(face,face[1:]+face[:1]):
            neighbors[a].add(b);neighbors[b].add(a)
    rows = [sorted(row) for row in neighbors]
    corners: Integers = np.array([v for face in layout.faces for v in face],dtype=np.int32)
    offsets: Integers = np.concatenate((np.zeros(1,dtype=np.int32),
        np.cumsum([len(face) for face in layout.faces],dtype=np.int32)))
    # Faces grouped by corner count, so each group's corners form one rectangular index array.
    sizes = np.diff(offsets)
    groups: list[tuple[Integers,Integers]] = []
    for size in sorted(set(integer_list(sizes))):
        members: Integers = np.flatnonzero(np.equal(sizes,size)).astype(np.int32)
        groups.append((members,corners[offsets[members][:,None]+np.arange(size,dtype=np.int32)]))
    def normals(points: Doubles) -> Doubles:
        """Each face's area-weighted normal: the sum of its corner fan's cross products."""
        result: Doubles = np.zeros((len(layout.faces),3),dtype=np.float64)
        for members,rows in groups:
            relative: np.ndarray[tuple[int,int,int],np.dtype[np.float64]] = (
                points[rows]-points[rows[:,:1]])
            size = rows.shape[1]
            # Accumulate corner by corner in face order; `physical_relax.rs` sums the same way.
            for i in range(size):
                a,b = relative[:,i],relative[:,(i+1)%size]
                for k in range(3):
                    u,v = (k+1)%3,(k+2)%3
                    result[members,k] += a[:,u]*b[:,v]-a[:,v]*b[:,u]
        return result
    original_normals = normals(source)
    invalid = batch_face_checks.failures(source[corners].astype(np.float32),offsets,deadline)
    if invalid:
        reason = 'A starting face could not be split into stable, consistently oriented triangles.'
        if source_ids is not None:
            raise PatchProblem(reason, {source_ids[v] for v in layout.faces[invalid[0]]
                                        if source_ids[v] >= 0})
        raise CircleRetry(reason)
    squared_normals = np.asarray(np.sum(original_normals*original_normals, axis=1), dtype=np.float64)
    if not np.all(squared_normals > 0):
        raise CircleRetry('A face in the patch has no usable normal before relaxation.')
    # Blender's array-based BVH is the Python fallback primitive, not a scratch BMesh.
    guide_points,guide_faces = (layout.points,layout.faces) if source_surface is None else source_surface
    tree = surface(np.asarray(guide_points,dtype=np.float32),
                   [np.array(face,dtype=np.int32) for face in guide_faces],deadline)
    if tree is None:
        raise CircleRetry('The completed surface cannot guide smoothing.')
    blocked = set(range(layout.boundary))|set(fixed)
    for mapping in maps:
        blocked.update(mapping[i] for i in tuple(blocked))
    def quality(points: Doubles) -> tuple[Scalars,Scalars]:
        result = np.zeros(len(layout.faces))
        corners_squared = np.zeros(len(layout.faces))
        for members,indices in groups:
            xyz: np.ndarray[tuple[int,int,int],np.dtype[np.float64]] = points[indices]
            edges = xyz-np.roll(xyz,1,axis=1)
            lengths: Doubles = np.asarray(np.sum(np.square(edges),axis=2),dtype=np.float64)
            longest: Scalars = np.asarray(np.max(lengths,axis=1),dtype=np.float64)
            shortest: Scalars = np.asarray(np.min(lengths,axis=1),dtype=np.float64)
            result[members] = longest/np.maximum(shortest,1e-300)
            dots: Doubles = np.asarray(np.sum(edges*np.roll(edges,-1,axis=1),axis=2),dtype=np.float64)
            cos2 = np.square(dots)/np.maximum(lengths*np.roll(lengths,-1,axis=1),1e-300)
            if indices.shape[1]==4:
                # Past 180 degrees, the squared cosine alone starts improving again.
                normal = np.cross(xyz[:,2]-xyz[:,0],xyz[:,3]-xyz[:,1])
                turns = np.cross(edges,np.roll(edges,-1,axis=1))
                reflex = np.asarray(np.sum(turns*normal[:,None,:],axis=2),dtype=np.float64)<0.
                cos2 = np.where(reflex,2.-np.sqrt(cos2)*np.sign(dots),cos2)
            corners_squared[members] = np.max(cos2,axis=1)
        return result,corners_squared
    original_aspect,original_corners = quality(source)
    max_corner = np.maximum(original_corners,cos(radians(25.))**2)*(1+1e-7)
    def percentile(values: Scalars, fraction: float) -> float:
        return float(np.sort(values).item(int((len(values)-1)*fraction+.5)))
    max_aspect = np.maximum(original_aspect,percentile(original_aspect,.90))*(1+1e-6)
    min_area = np.minimum(squared_normals,percentile(squared_normals,.15))*(1-1e-6)
    points = source.copy()
    earlier: list[Doubles] = [source]
    pinned = np.zeros(len(points),dtype=np.bool_)
    pinned[list(blocked)] = True
    movable = {v for v in range(layout.boundary,len(points)) if v not in blocked and rows[v]}
    for correction,passes in ((False,30),(True,48)):
        if corners_only and not correction:
            continue
        for _pass in range(passes):
            angle_limits = max_corner
            if correction:
                angle_limits = np.maximum(quality(points)[1],cos(radians(5.))**2)*(1+1e-7)
                delta = np.zeros_like(points)
                # `physical_relax.rs` accumulates each corner's three terms in face order with
                # these expressions. Matching both keeps the engines' sums bit-identical.
                targets = np.empty((len(corners),3),dtype=np.int32)
                terms = np.zeros((len(corners),3,3),dtype=np.float64)
                for members,indices in groups:
                    xyz: np.ndarray[tuple[int,int,int],np.dtype[np.float64]] = points[indices]
                    prev = np.roll(indices,1,axis=1)
                    following = np.roll(indices,-1,axis=1)
                    u = points[prev]-xyz
                    v = points[following]-xyz
                    aa: Doubles = np.asarray(np.sum(u*u,axis=2),dtype=np.float64)
                    bb: Doubles = np.asarray(np.sum(v*v,axis=2),dtype=np.float64)
                    ab: Doubles = np.asarray(np.sum(u*v,axis=2),dtype=np.float64)
                    pinched = (ab*ab>cos(radians(25.))**2*aa*bb) & (np.minimum(aa,bb)>0)
                    with np.errstate(divide='ignore',invalid='ignore'):
                        la = np.sqrt(aa)[:,:,None];lb = np.sqrt(bb)[:,:,None]
                        cosine = np.clip(ab[:,:,None]/(la*lb),-1.,1.)
                        # Only a movable endpoint can change a corner with two pins.
                        scale = np.where(pinned[indices] & pinned[prev],3.*bb,
                                         np.where(pinned[indices] & pinned[following],3.*aa,np.minimum(aa,bb)))
                        weight = (.3*np.sign(cosine)*(radians(25.)-np.arccos(np.abs(cosine)))
                                  *scale[:,:,None]/np.sqrt(np.maximum(1-cosine*cosine,1e-12)))
                        ga = np.where(pinched[:,:,None],weight*(v/lb-cosine*u/la)/la,0.)
                        gb = np.where(pinched[:,:,None],weight*(u/la-cosine*v/lb)/lb,0.)
                    slots = offsets[members][:,None]+np.arange(indices.shape[1],dtype=np.int32)
                    targets[slots] = np.stack((prev,following,indices),axis=2)
                    terms[slots] = np.stack((-ga,-gb,ga+gb),axis=2)
                np.add.at(delta,targets.reshape(-1),terms.reshape(-1,3))
                displacements = {v:tuple(delta.item(v,k) for k in range(3)) for v in movable}
            else:
                displacements = {v:tuple(a-points.item(v,k) for k,a in enumerate(neighbor_average(points,rows[v])))
                           for v in movable}
            vertex_normals = np.zeros_like(points)
            current_normals = normals(points)
            for members,indices in groups:
                np.add.at(vertex_normals,indices,current_normals[members,None,:])
            for v,d in displacements.items():
                n = tuple(vertex_normals.item(v,k) for k in range(3))
                # Written out: the builtin `sum` compensates rounding, which the engine does not.
                nn = n[0]*n[0]+n[1]*n[1]+n[2]*n[2]
                if nn:
                    factor = (d[0]*n[0]+d[1]*n[1]+d[2]*n[2])/nn
                    displacements[v] = tuple(d[k]-factor*n[k] for k in range(3))
            proposed = points.copy()
            moving = {v for v in movable if any(displacements[v])}
            for mapping in maps:
                moving.update(mapping[v] for v in tuple(moving))
            min_step = .001 if correction else .03125
            fractions = np.full(len(points),1. if correction else .5)
            while moving:
                check_deadline(deadline,'redistributing the source surface')
                for v in moving:
                    if fractions.item(v)<min_step:
                        proposed[v] = points[v]
                    else:
                        proposed_point = Vector(tuple(points.item(v,k)+fractions.item(v)*
                            displacements[v][k] for k in range(3)))
                        hit = nearest_tied(tree,proposed_point,smoothing=True)[0][0]
                        if hit is None:
                            raise CircleRetry('The original surface cannot guide smoothing.')
                        proposed[v] = hit.x,hit.y,hit.z
                for mask,mapping in zip(masks,maps,strict=True):
                    for v in moving:
                        j = mapping[v]
                        if j>=v and fractions.item(v)>=min_step:
                            for k in range(3):
                                sign = -1. if mask&(1<<k) else 1.
                                value = np.float32((proposed.item(v,k)+sign*proposed.item(j,k))*.5)
                                proposed[v,k],proposed[j,k] = value,value*sign
                ns = normals(proposed)
                bad = set(batch_face_checks.failures(proposed[corners].astype(np.float32),offsets,deadline))
                orientation: Scalars = np.asarray(np.sum(ns*original_normals,axis=1),dtype=np.float64)
                bad.update(integer_list(np.flatnonzero(orientation<=0).astype(np.int32)))
                areas: Scalars = np.asarray(np.sum(ns*ns,axis=1),dtype=np.float64)
                aspect,corners_squared = quality(proposed)
                bad.update(integer_list(np.flatnonzero(((areas<min_area) & (not correction)) | (aspect>max_aspect)
                    | (corners_squared>(angle_limits if correction else max_corner))).astype(np.int32)))
                moving = {v for f in bad for v in layout.faces[f]
                          if any(proposed.item(v,k)!=points.item(v,k) for k in range(3))}
                for mapping in maps:
                    moving.update(mapping[v] for v in tuple(moving))
                fractions[list(moving)] *= .5
            if np.array_equal(proposed,points):
                break
            if masks:
                if not same_maps(proposed,masks,maps,tolerance,deadline):
                    break
            if _pass==1 or (correction and _pass in (0,3)):
                earlier.append(points)
            points = proposed
    placements = [points,*reversed(earlier)]
    if np.any(original_corners>1.) and len(placements)>2:
        # On a concave patch a later correction can spread skew to neighboring cells.
        def condition(placement: Doubles) -> float:
            check_deadline(deadline,'comparing relaxed placements')
            return cells(tuple((p.item(0),p.item(1),p.item(2)) for p in placement),layout.faces)
        best = condition(points)
        for index in range(1,len(placements)-1):
            score = condition(placements[index])
            if score<best:
                placements[0],placements[index]=placements[index],placements[0]
                best=score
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
        error.vertices = tuple(sorted({source_ids[v] for f in crossing for v in layout.faces[f]
                                       if source_ids[v] >= 0}))
    raise error

def on_source(layout: Patch, source: MeshData, faces: tuple[int,...], deadline: float | None,
              masks: tuple[int,...] = (), fixed: tuple[int,...] = ()) -> Patch:
    polygons=[integer_list(source.corners(f)) for f in faces]
    rows=sorted({v for poly in polygons for v in poly})
    indices={v:i for i,v in enumerate(rows)}
    surface=(tuple((p.x,p.y,p.z) for v in rows for p in (source.point(v),)),
             tuple(tuple(indices[v] for v in poly) for poly in polygons))
    return smooth(layout,masks,deadline,fixed,source_surface=surface)


def neighbor_average(points: Doubles, neighbors: list[int]) -> Point:
    def coordinate(k: int) -> float:
        # Plain left-to-right addition, as the engine sums; the builtin `sum` compensates rounding.
        total = 0.
        for j in neighbors:
            total += points.item(j,k)
        return total/len(neighbors)
    return coordinate(0),coordinate(1),coordinate(2)
