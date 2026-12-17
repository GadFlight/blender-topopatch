# SPDX-License-Identifier: CC0-1.0
"""One intrinsic polygon policy for local relaxation limits and final publication."""
from math import fsum
from mathutils import Vector
import numpy as np
from .batch_arrays import Floats, Integers
from .geometry_core import check_deadline, triangle_indices


FLOAT32_EPSILON = float(np.finfo(np.float32).eps)
# A face no wider than this fraction of its longest edge has collapsed: its corners
# differ only by float32 rounding, so its consistent orientation means nothing.
COLLAPSED_WIDTH = 16*FLOAT32_EPSILON
FITTED_FACE_FAILURE = ('A face in this proposed fill could not be split into stable, consistently '
                       'oriented triangles after fitting to the surface.')


def quad_edge_rotations(face: tuple[int,...], other: tuple[int,...], j: int
                       ) -> tuple[tuple[tuple[int,...],tuple[int,...]],...]:
    """The two other ways to divide a six-edge boundary into two quads."""
    if len(face)!=4 or len(other)!=4:
        return ()
    a,b=face[j],face[(j+1)%4]
    h=other.index(b)
    if other[(h+1)%4]!=a:
        return ()
    ring=(b,face[(j+2)%4],face[(j+3)%4],a,other[(h+2)%4],other[(h+3)%4])
    if len(set(ring))!=6:
        return ()
    return tuple((t[:4],t[3:]+t[:1]) for t in (ring[1:]+ring[:1],ring[2:]+ring[:2]))


def failures(points: Floats, offsets: Integers, deadline: float | None) -> list[int]:
    result: list[int] = []
    pending = list(range(len(offsets)-1))
    rows = np.flatnonzero(np.equal(np.diff(offsets),4))
    if len(rows)>=32:
        # Both diagonals pass on convex quads with a clear margin. Keep the scalar
        # policy for other polygons and borderline corners, including extremely short
        # Boolean edges.
        check_deadline(deadline, 'checking for folded or collapsed faces')
        corners = np.add(offsets[rows][:,None],np.arange(4))
        quads = np.asarray(points[corners],dtype=np.float64)
        local = quads-quads[:,:1]
        normals = np.asarray(np.sum(np.cross(local,np.roll(local,-1,axis=1)),axis=1),dtype=np.float64)
        edges = np.roll(local,-1,axis=1)-local
        turns = np.cross(edges,np.roll(edges,-1,axis=1))
        products = np.sum(np.multiply(turns,normals[:,None,:]),axis=2,dtype=np.float64)
        squared = np.sum(np.square(normals),axis=1,dtype=np.float64)
        margins = np.multiply(squared,16*FLOAT32_EPSILON)
        longest = np.asarray(np.max(np.sum(np.square(edges),axis=2,dtype=np.float64),axis=1),
                             dtype=np.float64)
        passed = np.asarray(np.all(np.greater(products,margins[:,None]),axis=1)
                            & np.greater(squared,np.square(longest*COLLAPSED_WIDTH)),
                            dtype=np.bool_)
        checked = np.zeros(len(offsets)-1,dtype=np.bool_)
        checked[rows[passed]] = True
        indices = np.flatnonzero(np.logical_not(checked))
        pending = [indices.item(i) for i in range(len(indices))]
    for face in pending:
        check_deadline(deadline, 'checking for folded or collapsed faces')
        polygon = points[offsets.item(face):offsets.item(face+1)]
        source = [Vector((polygon.item(i, 0), polygon.item(i, 1), polygon.item(i, 2)))
                  for i in range(len(polygon))]
        if not valid_polygon(source):
            result.append(face)
    return result


def valid_polygon(source: list[Vector]) -> bool:
    """Check one polygon whose vertices are already Blender vectors."""
    origin=source[0]
    x,y,z=origin.x,origin.y,origin.z
    local=[(p.x-x,p.y-y,p.z-z) for p in source]
    crosses=[(ay*bz-az*by,az*bx-ax*bz,ax*by-ay*bx)
             for (ax,ay,az),(bx,by,bz) in zip(local,local[1:]+local[:1])]
    nx,ny,nz=(fsum(component) for component in zip(*crosses))
    normal=(nx,ny,nz)
    squared=fsum(x*x for x in normal)
    margin=squared*8*FLOAT32_EPSILON
    longest=max(fsum((a-b)**2 for a,b in zip(p,q)) for p,q in zip(local,local[1:]+local[:1]))
    valid=squared>(longest*COLLAPSED_WIDTH)**2
    for a,b,c in triangle_indices(source):
        ax,ay,az=local[a]
        bx,by,bz=local[b]
        cx,cy,cz=local[c]
        ux,uy,uz=bx-ax,by-ay,bz-az
        vx,vy,vz=cx-ax,cy-ay,cz-az
        product=fsum(((uy*vz-uz*vy)*nx,(uz*vx-ux*vz)*ny,(ux*vy-uy*vx)*nz))
        if 0 < product <= margin:
            lengths = [(source[j]-source[i]).length_squared for i,j in ((a,b),(b,c),(c,a))]
            valid &= (min(lengths)<max(lengths)*2**-46 and all(
                fsum(n*s for n,s in zip(normal,(source[j]-source[i]).cross(source[k]-source[i])))
                > .5*product for i,j,k in ((a,b,c),(b,c,a),(c,a,b))))
        else:
            valid &= product>margin
    return valid


def check_cells(coords: np.ndarray[tuple[int,...],np.dtype[np.float32]],faces: list[tuple[int,...]],
                deadline: float | None) -> bool:
    offsets=np.asarray([0,*np.cumsum([len(f) for f in faces])],dtype=np.int32)
    invalid=failures(coords[[v for f in faces for v in f]],offsets,deadline)
    for i in invalid:
        faces[i]=faces[i][1:]+faces[i][:1]
    if invalid:
        repaired=[faces[i] for i in invalid]
        ends=np.asarray([0,*np.cumsum([len(f) for f in repaired])],dtype=np.int32)
        if failures(coords[[v for f in repaired for v in f]],ends,deadline):
            return False
    return True
