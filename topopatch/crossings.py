# SPDX-License-Identifier: CC0-1.0
"""Faces that start to cross when vertices move, for Python Code Only (`crossings.rs`)."""
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
import numpy as np
from mathutils import Vector
from .adaptive_topology import Patch
from .batch_arrays import Flags, Floats, FloatVector, integer_list
from .batch_data import MeshData
from .geometry_core import PatchProblem
from .patch_intersections import triangles_clear

CROSSING = ('The new shape would make faces cross each other or another part of the mesh. Show Problem '
            + 'Vertices selects their corners. Try a gentler shape or a different selection.')


@dataclass(frozen=True, slots=True, order=True)
class Crossing:
    """Two faces that cross, by face number."""
    face: int
    other: int


def layout(points: np.ndarray[tuple[int,...],np.dtype[np.float32]],faces: list[tuple[int,...]]) -> Patch:
    vertices=sorted({v for face in faces for v in face})
    indices={v:i for i,v in enumerate(vertices)}
    return Patch(0,tuple((points.item(v,0),points.item(v,1),points.item(v,2)) for v in vertices),
                 tuple(tuple(indices[v] for v in face) for face in faces))


def neighbor_rows(data: MeshData,points: Floats,faces: list[tuple[int,...]],
                  affected: set[int]) -> list[int]:
    """Nearby source faces. Every face using moved coordinates belongs to `affected`."""
    if not faces:
        return []
    touched=points[sorted({v for face in faces for v in face})]
    lo: FloatVector=np.asarray(np.min(touched,axis=0),dtype=np.float32)
    hi: FloatVector=np.asarray(np.max(touched,axis=0),dtype=np.float32)
    minimum,maximum=data.face_bounds.lower,data.face_bounds.upper
    near: Flags=np.ones(len(minimum),dtype=np.bool_)
    for axis in range(3):
        _=np.logical_and(near,np.greater_equal(maximum[:,axis],lo.item(axis)),out=near)
        _=np.logical_and(near,np.less_equal(minimum[:,axis],hi.item(axis)),out=near)
    return [f for f in integer_list(np.flatnonzero(near).astype(np.int32)) if f not in affected]


def corners(data: MeshData, face: int) -> tuple[int, ...]:
    return tuple(integer_list(data.corners(face)))


def crossing_pairs(data: MeshData, points: Floats, active: set[int], ignored: set[int],
                   deadline: float | None) -> set[Crossing]:
    """The pairs that cross at `points` with a face of `active` in them. Faces in `ignored`
    take no part."""
    rows = sorted(active)
    faces = [corners(data,f) for f in rows]
    rows += neighbor_rows(data,points,faces,active | ignored)
    faces += [corners(data,f) for f in rows[len(faces):]]
    found = set[Crossing]()
    def record(a: int, b: int) -> None:
        found.add(Crossing(min(rows[a],rows[b]),max(rows[a],rows[b])))
    _ = triangles_clear(layout(points,faces),deadline,record,active_faces=len(active))
    return found


def started(data: MeshData, moved: Mapping[int, Vector], ignored: set[int],
            deadline: float | None, unmoved: Floats | None = None) -> set[Crossing]:
    """The faces that cross once `moved` is applied and did not in `unmoved`, the coordinates
    before any move, which are `data`'s own when absent. A crossing the mesh already had may
    slide to the faces beside it. Faces in `ignored` take no part."""
    before = data.source.positions if unmoved is None else unmoved
    after = data.source.positions.copy()
    for vertex,point in moved.items():
        after[vertex] = point.x,point.y,point.z
    shifted: Flags = np.asarray(np.any(np.not_equal(before,after),axis=1),dtype=np.bool_)
    rows = np.flatnonzero(shifted).astype(np.int32)
    if not len(rows):
        return set()
    data.index()
    changed = set(integer_list(data.affected(rows)))-ignored
    found = crossing_pairs(data,after,changed,ignored,deadline)
    if not found:
        return found
    beside = {f: set(integer_list(data.affected(data.corners(f))))
              for pair in found for f in (pair.face,pair.other)}
    source = data if unmoved is None else data.positioned(unmoved)
    inherited = crossing_pairs(source,before,set[int]().union(*beside.values()),ignored,deadline)
    def slid(pair: Crossing) -> bool:
        a,b = beside[pair.face],beside[pair.other]
        return any((old.face in a and old.other in b) or (old.other in a and old.face in b)
                   for old in inherited)
    return {pair for pair in found if not slid(pair)}


def vertices(data: MeshData, crossings: Iterable[Crossing]) -> set[int]:
    """The corners of the faces in `crossings`."""
    return {v for pair in crossings for f in (pair.face,pair.other) for v in corners(data,f)}


def refuse(data: MeshData, moved: Mapping[int, Vector], replaced: set[int],
           deadline: float | None) -> None:
    """Refuse a move that makes faces cross, counting what a shape already moved in `data`.
    `replaced` holds the faces a fill takes the place of."""
    if found := started(data,moved,replaced,deadline,data.unmoved):
        raise PatchProblem(CROSSING,vertices(data,found))
