# SPDX-License-Identifier: CC0-1.0
"""Undo damage inside a patch, so that it is planned as if intact.

A hole inside the patch is covered by the fill, and faces that are no part
of its surface go away with it (`stray_faces`). The input is captured from a copy of the mesh
without the stray faces and with one face in each hole. Publication does the same to the live
mesh just before the fill replaces the patch, so rows, attributes and materials agree throughout.
A refused fill never touches the live mesh.
"""
from bisect import bisect_left
from collections import Counter
from dataclasses import dataclass, replace
from math import copysign, sqrt
import bmesh
from bmesh.types import BMEdge, BMVert, BMesh
import bpy
import numpy as np
from . import mesh_snapshot, recovery_mesh
from .adaptive_topology import Point
from .batch_arrays import Integers, frozen, integer_list
from .batch_data import FineSurface
from .mesh_utils import HistoryRecord
from .recovery_mesh import Damage, Rims
from .fill_score import cross, dot, sub



def index(bm: BMesh) -> None:
    for elements in (bm.verts,bm.edges,bm.faces):
        elements.index_update()


@dataclass(frozen=True, slots=True)
class Covered:
    """The captured mesh without stray faces and with its holes covered, and its attributes.
    `points` holds the input's row of each vertex."""
    snapshot: mesh_snapshot.Snapshot
    attributes: recovery_mesh.MeshState
    points: Integers


def along(p: Point, by: Point, t: float) -> Point:
    return p[0]+t*by[0],p[1]+t*by[1],p[2]+t*by[2]


def newell(points: list[Point]) -> Point:
    total = 0.,0.,0.
    for p,q in zip(points,points[1:]+points[:1]):
        total = along(total,cross(p,q),1.)
    return total


def lids(source: mesh_snapshot.Snapshot, covers: int) -> FineSurface | None:
    """The surface of the last `covers` faces, continuing the slope of the faces around them, for
    Python Code Only (`hole_lids.rs`). A face of three or four corners needs none, and a rim that
    is one point or not seen whole from its middle keeps its flat face."""
    count_faces = len(source.face_offsets)-1
    first = count_faces-covers
    def corners(f: int) -> list[int]:
        return integer_list(source.corner_vertices[source.face_offsets.item(f):source.face_offsets.item(f+1)])
    def point(v: int) -> Point:
        return source.positions.item(v,0),source.positions.item(v,1),source.positions.item(v,2)
    around: dict[int,Point] = {v:(0.,0.,0.) for f in range(first,count_faces) for v in corners(f)}
    touching = np.isin(source.corner_vertices,np.array(sorted(around),dtype=np.int32))
    beside = np.unique(np.searchsorted(source.face_offsets,np.flatnonzero(touching),side='right')-1)
    for f in integer_list(beside.astype(np.int32)):
        if f<first:
            row = corners(f)
            origin = point(row[0])
            normal = newell([sub(point(v),origin) for v in row])
            for v in row:
                if v in around:
                    around[v] = along(around[v],normal,1.)
    triangles: dict[int,list[tuple[int,int,int]]] = {}
    added: list[Point] = []
    for f in range(first,count_faces):
        rim = corners(f)
        count = len(rim)
        if count<=4:
            continue
        shape = [point(v) for v in rim]
        lengths = [sqrt(dot(d,d)) for p,q in zip(shape,shape[1:]+shape[:1]) for d in (sub(q,p),)]
        total = sum(lengths)
        if total<=0.:
            continue
        middle: Point = (0.,0.,0.)
        for p,q,length in zip(shape,shape[1:]+shape[:1],lengths,strict=True):
            middle = along(middle,along(p,q,1.),length/(2.*total))
        spokes = [sub(p,middle) for p in shape]
        normal = newell(spokes)
        size = sqrt(dot(normal,normal))
        if size<=1e-12*total*total:
            continue
        normal = normal[0]/size,normal[1]/size,normal[2]/size
        heights = [dot(s,normal) for s in spokes]
        flat = [along(s,normal,-h) for s,h in zip(spokes,heights,strict=True)]
        if any(dot(cross(a,b),normal)<=1e-6*size/total for a,b in zip(flat,flat[1:]+flat[:1])):
            continue
        # Along each spoke the height is a parabola from the middle that leaves the rim at the
        # slope of the faces there. The rim's vertices agree on the middle by their edges' share.
        top = 0.
        for i,v in enumerate(rim):
            rise,run = -dot(around[v],flat[i]),dot(around[v],normal)
            reach = sqrt(dot(flat[i],flat[i]))
            # Without faces to continue, the lid stays flat.
            slope = (0. if around[v]==(0.,0.,0.) else
                     copysign(reach,rise) if abs(rise)>=run*reach else rise/run)
            top += (heights[i]-slope/2.)*(lengths[i]+lengths[i-1])/(2.*total)
        rows = max((count+3)//6,2)
        start = len(source.positions)+len(added)
        added.append(along(middle,normal,top))
        for row in range(1,rows):
            t = row/rows
            added.extend(along(along(middle,flat[i],t),normal,top+(heights[i]-top)*t*t)
                         for i in range(count))
        def vertex(row: int, i: int, start: int=start, rows: int=rows, rim: list[int]=rim) -> int:
            return rim[i%len(rim)] if row==rows else start+1+(row-1)*len(rim)+i%len(rim)
        lid = triangles[f] = [(start,vertex(1,i),vertex(1,i+1)) for i in range(count)]
        for row in range(1,rows):
            for i in range(count):
                a,b,c,d = vertex(row,i),vertex(row,i+1),vertex(row+1,i+1),vertex(row+1,i)
                lid.extend(((a,d,c),(a,c,b)))
    return FineSurface.build(source,triangles,added) if triangles else None


def add_faces(bm: BMesh, rims: Rims) -> None:
    """Add a face inside each rim, after every existing face. It takes the attributes of the
    faces around it, and the material most of them use."""
    if not rims:
        return
    index(bm)
    bm.verts.ensure_lookup_table()
    count = len(bm.faces)
    for offset,rim in enumerate(rims):
        vertices = [bm.verts[v] for v in rim]
        around = [edge.link_faces[0] for a,b in zip(vertices,vertices[1:]+vertices[:1])
                  if (edge := bm.edges.get((a,b))) is not None and edge.link_faces]
        beside = [next((loop for loop in v.link_loops if loop.face in around),None) for v in vertices]
        slots = Counter(face.material_index for face in around)
        slot = min(slots,key=lambda s: (-slots[s],s),default=0)
        # A rim of bare edges has no face to take attributes from.
        face = bm.faces.new(vertices,next((f for f in around if f.material_index==slot),None))
        for loop,donor in zip(face.loops,beside,strict=True):
            if donor is not None:
                loop.copy_from(donor)
        # Assigning either flag also changes the rim's edges and vertices.
        if face.hide:
            face.hide = False
        if around and all(f.select for f in around):
            face.select = True
        face.index = count+offset
    # Blender can reuse the place of a deleted face, in the middle of the others.
    bm.faces.sort(key=lambda f: f.index)
    bm.faces.index_update()


@dataclass(frozen=True, slots=True)
class KeptElements:
    """The former row of each element left after a deletion."""
    points: list[int]
    edges: list[int]
    faces: list[int]

    def record(self, record: HistoryRecord) -> HistoryRecord | None:
        """The same element after the deletion, or None if it is gone."""
        rows = (self.points if record.kind is BMVert else self.edges if record.kind is BMEdge
                else self.faces)
        place = bisect_left(rows,record.row)
        return (HistoryRecord(record.kind,place)
                if place<len(rows) and rows[place]==record.row else None)


def remove_faces(bm: BMesh, strays: tuple[int, ...]) -> KeptElements:
    """Delete `strays` with the edges and vertices only they use."""
    index(bm)
    if strays:
        bm.faces.ensure_lookup_table()
        _ = bmesh.ops.delete(bm,geom=[bm.faces[f] for f in strays],context='FACES')
    # The elements keep their rows until the indices are updated.
    kept = KeptElements([v.index for v in bm.verts],[e.index for e in bm.edges],
                        [f.index for f in bm.faces])
    index(bm)
    return kept


def repair(live: BMesh, damage: Damage) -> KeptElements:
    """Remove the stray faces and fill the holes, before a fill replaces the patch."""
    kept = remove_faces(live,damage.strays)
    add_faces(live,damage.rims)
    return kept


def capture(live: BMesh, damage: Damage, source_uid: int) -> Covered | None:
    """`live` as if its stray faces were gone and its holes filled, or None for attributes that
    cannot be captured."""
    index(live)
    copy = live.copy()
    mesh = bpy.data.meshes.new('Topopatch covered input')
    try:
        copy.select_mode = set(live.select_mode)
        kept = repair(copy,damage)
        copy.to_mesh(mesh)
        snapshot = mesh_snapshot.read_owned(mesh,source_uid)
        state = recovery_mesh.MeshState.capture(copy,geometry=snapshot,compress=False,
                                                captured_mesh=mesh)
    finally:
        copy.free()
        bpy.data.meshes.remove(mesh)
    if state.fallback is not None:
        state.free()
        return None
    # A copied mesh has neither an active face nor a selection history.
    face = live.faces.active
    active = None if face is None else kept.record(HistoryRecord.of(face))
    history = tuple(record for element in live.select_history
                    if (record := kept.record(HistoryRecord.of(element))) is not None)
    return Covered(snapshot,replace(state,damage=damage,history=history,
        active_face=None if active is None else active.row),
        frozen(np.array(kept.points,dtype=np.int32)))
