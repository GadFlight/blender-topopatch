# SPDX-License-Identifier: CC0-1.0
"""What the two ways of relaxing a fill share (native `physical_relax::Start`): which vertices
stay in place, where faces fold, and the surface the rest move on."""
from dataclasses import dataclass
import numpy as np
from mathutils import Vector
from mathutils.bvhtree import BVHTree
from .surface_nearest import nearest_tied, polygon_tree
from .adaptive_topology import Patch, same_reflection_maps
from .batch_arrays import Integers, Floats, integer_list
from . import batch_face_checks
from .geometry_core import check_deadline, CircleRetry, triangle_indices

type Scalars = np.ndarray[tuple[int,...],np.dtype[np.float64]]
type Doubles = np.ndarray[tuple[int,int],np.dtype[np.float64]]
type Cells = np.ndarray[tuple[int,int,int],np.dtype[np.float64]]


def same_maps(points: Doubles, masks: tuple[int,...], maps: tuple[tuple[int,...],...],
              tolerance: float, deadline: float | None = None) -> bool:
    """Check that the moved points preserve the exact-first mirror correspondence."""
    def check() -> None:
        check_deadline(deadline, 'matching adaptive symmetry')

    return same_reflection_maps(points, masks, maps, tolerance, check)


def surface(points: Floats, polygons: list[Integers], deadline: float | None) -> BVHTree | None:
    """Index every polygon for nearest-point queries; None when there are none.

    Fits are measured against folded source faces too. Skipping one would leave a hole that
    pulls the fill away from that surface.
    """
    check_deadline(deadline,'preparing the fixed relaxation surface')
    if not polygons:
        return None
    faces = [integer_list(face) for face in polygons]
    return polygon_tree([(points.item(i,0),points.item(i,1),points.item(i,2))
        for i in range(len(points))], faces).tree


@dataclass(frozen=True,slots=True)
class CornerGroup:
    """The faces with one number of corners, and their corners as a rectangular array."""
    members: Integers
    indices: Integers


@dataclass(frozen=True,slots=True)
class Turns:
    """How far each join and each quad's diagonal turns: the least cosine, or zero, it may
    reach."""
    joins: Scalars
    bends: Scalars


@dataclass(frozen=True,slots=True)
class Moved:
    """The relaxed positions, with a few earlier ones, oldest first."""
    points: Doubles
    earlier: list[Doubles]


@dataclass(frozen=True,slots=True)
class Start:
    layout: Patch
    masks: tuple[int,...]
    maps: tuple[tuple[int,...],...]
    tolerance: float
    spatial: bool
    """Whether the mirror maps came from positions, which moves must then keep matched."""
    source: Doubles
    groups: tuple[CornerGroup,...]
    corners: Integers
    offsets: Integers
    corner_faces: Integers
    shared: Integers
    """Each edge two faces share, as the flattened corner that starts it in either face."""
    blocked: frozenset[int]
    tree: BVHTree

    def normals(self, points: Doubles) -> Doubles:
        """Each face's area-weighted normal: the sum of its corner fan's cross products."""
        result: Doubles = np.zeros((len(self.layout.faces),3),dtype=np.float64)
        for group in self.groups:
            members,rows = group.members,group.indices
            relative: Cells = (
                points[rows]-points[rows[:,:1]])
            size = rows.shape[1]
            # Accumulate corner by corner in face order; `physical_relax.rs` sums the same way.
            for i in range(size):
                a,b = relative[:,i],relative[:,(i+1)%size]
                for k in range(3):
                    u,v = (k+1)%3,(k+2)%3
                    result[members,k] += a[:,u]*b[:,v]-a[:,v]*b[:,u]
        return result

    def joins(self, points: Doubles) -> Scalars:
        """The cosine between the two published triangles at each shared edge."""
        sides: Doubles = np.zeros((len(self.corners),3),dtype=np.float64)
        def turn(xyz: Cells, a: int, b: int, c: int) -> Doubles:
            """The area-weighted normal of one corner triple of each face."""
            return np.asarray(np.cross(xyz[:,b]-xyz[:,a],xyz[:,c]-xyz[:,a]),dtype=np.float64)
        for group in self.groups:
            members,rows = group.members,group.indices
            slots = self.offsets[members][:,None]+np.arange(rows.shape[1],dtype=np.int32)
            xyz: Cells = points[rows]
            if rows.shape[1]==3:
                sides[slots] = turn(xyz,0,1,2)[:,None]
            elif rows.shape[1]==4:
                # The diagonal publication splits each quad along, in single precision.
                arms: np.ndarray[tuple[int,int,int],np.dtype[np.float32]] = (xyz-xyz[:,:1]).astype(np.float32)
                turned = np.asarray(np.sum(np.cross(arms[:,1],arms[:,2])*np.cross(arms[:,2],arms[:,3]),
                                           axis=1),dtype=np.float64)<0.
                for flip,(first,on_first),(second,on_second) in (
                        (False,((0,1,2),(0,1)),((0,2,3),(2,3))),(True,((0,1,3),(3,0)),((1,2,3),(1,2)))):
                    chosen = np.equal(turned,flip)
                    for triangle,edges in ((first,on_first),(second,on_second)):
                        normal = turn(xyz[chosen],*triangle)
                        for edge in edges:
                            sides[slots[chosen,edge]] = normal
            else:
                size = rows.shape[1]
                for face in range(len(rows)):
                    cell: Cells = xyz[face:face+1]
                    polygon = [Vector((cell.item(0,i,0),cell.item(0,i,1),cell.item(0,i,2))) for i in range(size)]
                    for a,b,c in triangle_indices(polygon):
                        for i,j in ((a,b),(b,c),(c,a)):
                            if j==(i+1)%size:
                                sides[slots.item(face,i)] = turn(cell,a,b,c)[0]
        one: Doubles = sides[self.shared[:,0]]
        two: Doubles = sides[self.shared[:,1]]
        def dots(a: Doubles, b: Doubles) -> Scalars:
            return np.asarray(np.sum(a*b,axis=1),dtype=np.float64)
        lengths: Scalars = np.asarray(np.sqrt(dots(one,one)*dots(two,two)),dtype=np.float64)
        return np.asarray(dots(one,two)/np.maximum(lengths,1e-300),dtype=np.float64)

    def bends(self, points: Doubles) -> Scalars:
        """The cosine between the two triangles each quad is published as."""
        result = np.ones(len(self.layout.faces),dtype=np.float64)
        for group in self.groups:
            members,indices = group.members,group.indices
            if indices.shape[1]==4:
                xyz: Cells = points[indices]
                # The diagonal is chosen in single precision, as in `joins`.
                arms: np.ndarray[tuple[int,int,int],np.dtype[np.float32]] = (xyz-xyz[:,:1]).astype(np.float32)
                turned = np.asarray(np.sum(np.cross(arms[:,1],arms[:,2])*np.cross(arms[:,2],arms[:,3]),
                                           axis=1),dtype=np.float64)<0.
                start = np.where(turned[:,None,None],np.roll(xyz,-1,axis=1),xyz)
                one: Doubles = np.asarray(np.cross(start[:,1]-start[:,0],start[:,2]-start[:,0]),dtype=np.float64)
                two: Doubles = np.asarray(np.cross(start[:,2]-start[:,0],start[:,3]-start[:,0]),dtype=np.float64)
                squares: Scalars = np.asarray(np.sum(one*one,axis=1)*np.sum(two*two,axis=1),dtype=np.float64)
                dots: Scalars = np.asarray(np.sum(one*two,axis=1),dtype=np.float64)
                result[members] = dots/np.maximum(np.sqrt(squares),1e-300)
        return result

    def turns(self, points: Doubles) -> Turns:
        return Turns(np.minimum(self.joins(points),0.)-1e-9,np.minimum(self.bends(points),0.)-1e-9)

    def unusable(self, points: Doubles, limits: Turns, deadline: float | None) -> set[int]:
        """Faces that are invalid, or that turn past a right angle and past `limits` at a join
        or across their own diagonal."""
        bad = set(batch_face_checks.failures(points[self.corners].astype(np.float32),self.offsets,deadline))
        bad.update(integer_list(np.flatnonzero(self.bends(points)<limits.bends).astype(np.int32)))
        bad.update(integer_list(self.corner_faces[self.shared[self.joins(points)<limits.joins]].reshape(-1)))
        return bad

    def nearest(self, x: float, y: float, z: float) -> Vector:
        hit = nearest_tied(self.tree,Vector((x,y,z)),smoothing=True).nearest.location
        if hit is None:
            raise CircleRetry('The original surface cannot guide smoothing.')
        return hit

    def pair(self, points: Doubles, moved: set[int]) -> None:
        """Average each moved vertex with its mirror partner's reflection."""
        for mask,mapping in zip(self.masks,self.maps,strict=True):
            for v in moved:
                j = mapping[v]
                if j>=v:
                    for k in range(3):
                        sign = -1. if mask&(1<<k) else 1.
                        value = np.float32((points.item(v,k)+sign*points.item(j,k))*.5)
                        points[v,k],points[j,k] = value,value*sign

    def partners(self, vertices: set[int]) -> None:
        """Add every vertex's mirror partners."""
        for mapping in self.maps:
            vertices.update([mapping[v] for v in vertices])

    def still_matched(self, points: Doubles, deadline: float | None) -> bool:
        return not self.masks or not self.spatial or same_maps(points,self.masks,self.maps,self.tolerance,deadline)
