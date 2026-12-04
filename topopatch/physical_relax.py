"""Fixed-rim neighbor smoothing constrained to an immutable physical surface.

`relax` is the production entry; `smooth` is the Python fallback and the parity reference
for `native/src/physical_relax.rs`.
"""
from math import cos, radians
import numpy as np
from mathutils import Vector
from mathutils.bvhtree import BVHTree
from .adaptive_topology import Patch, Point, reflected_partners
from .batch_arrays import Integers, Floats, integer_list
from .batch_data import MeshData
from . import batch_face_checks
from .candidate_symmetry import reflection_maps
from .patch_intersections import triangles_clear
from .analysis_engine import RelaxSurface, current_engine, using_native
from .geometry_core import (check_deadline, native_call, remaining_seconds, CircleRetry, Reason,
                            PatchProblem)
from .symmetry import MIRROR_DISTANCE

type Scalars = np.ndarray[tuple[int,...],np.dtype[np.float64]]
type Doubles = np.ndarray[tuple[int,int],np.dtype[np.float64]]


def same_maps(points: Doubles, masks: tuple[int,...], maps: tuple[tuple[int,...],...],
              tolerance: float) -> bool:
    """Whether moved coordinates keep every verified mirror partner and no other match.

    Relaxation keeps the face rows, so the maps change only if a pair separates or a
    second point comes within tolerance. Mirrors `reflection::same_spatial_maps`.
    """
    return all(reflected_partners(points, mask, tolerance) == list(mapping)
               for mask, mapping in zip(masks, maps, strict=True))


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
    return BVHTree.FromPolygons([(points.item(i,0),points.item(i,1),points.item(i,2))
        for i in range(len(points))],faces,all_triangles=False)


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
        reason = 'A face in the patch is already invalid before relaxation.'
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
                        weight = (.3*np.sign(cosine)*(radians(25.)-np.arccos(np.abs(cosine)))
                                  *np.minimum(aa,bb)[:,:,None]/np.sqrt(np.maximum(1-cosine*cosine,1e-12)))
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
                        hit = tree.find_nearest(proposed_point)[0]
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
                check_deadline(deadline,'matching adaptive symmetry')
                if not same_maps(proposed,masks,maps,tolerance):
                    break
            if _pass==1 or (correction and _pass==0):
                earlier.append(points)
            points = proposed
    for placement in (points,*reversed(earlier)):
        # An unmoved vertex keeps its exact input rather than the single-precision copy.
        fitted = Patch(layout.boundary,tuple(
            layout.points[i] if all(p.item(k)==source.item(i,k) for k in range(3)) else (p.item(0),p.item(1),p.item(2))
            for i,p in enumerate(placement)),layout.faces)
        if triangles_clear(fitted,deadline):
            return fitted
    raise CircleRetry('The relaxed patch intersects itself.',reasons=Reason.RELAX_INTERSECTION)

def on_source(layout: Patch, source: MeshData, faces: tuple[int,...], deadline: float | None,
              masks: tuple[int,...] = ()) -> Patch:
    polygons=[integer_list(source.corners(f)) for f in faces]
    rows=sorted({v for poly in polygons for v in poly})
    indices={v:i for i,v in enumerate(rows)}
    surface=(tuple((p.x,p.y,p.z) for v in rows for p in (source.point(v),)),
             tuple(tuple(indices[v] for v in poly) for poly in polygons))
    return relax(layout,masks,deadline,source_surface=surface)


def relax(layout: Patch, masks: tuple[int,...], deadline: float | None,
          fixed: tuple[int,...] = (), *, source_ids: tuple[int, ...] | None = None,
           source_surface: RelaxSurface | None = None) -> Patch:
    """`smooth` through the Rust engine when it is loaded, with the same refusals."""
    engine = current_engine() if using_native() else None
    if engine is None:
        return smooth(layout,masks,deadline,fixed,source_ids=source_ids,source_surface=source_surface)
    with native_call('smoothing the completed surface',failure=True):
        points,reason,face,kinds = engine.smooth_patch(layout.boundary,layout.points,layout.faces,
            masks,MIRROR_DISTANCE,fixed,remaining_seconds(deadline),source_surface)
    if points is None:
        if face is not None and source_ids is not None:
            raise PatchProblem(reason,{source_ids[v] for v in layout.faces[face]
                                       if source_ids[v] >= 0})
        raise CircleRetry(reason,reasons=Reason(kinds))
    # The engine stores float32; the rim and `fixed` vertices keep their exact input values.
    kept = set(range(layout.boundary))|set(fixed)
    return Patch(layout.boundary,tuple(layout.points[i] if i in kept else (p[0],p[1],p[2])
                                       for i,p in enumerate(points)),layout.faces)


def neighbor_average(points: Doubles, neighbors: list[int]) -> Point:
    def coordinate(k: int) -> float:
        # Plain left-to-right addition, as the engine sums; the builtin `sum` compensates rounding.
        total = 0.
        for j in neighbors:
            total += points.item(j,k)
        return total/len(neighbors)
    return coordinate(0),coordinate(1),coordinate(2)
