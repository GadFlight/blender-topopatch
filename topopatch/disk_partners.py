# SPDX-License-Identifier: CC0-1.0
"""Reflection partners of a generated disk, derived from its fixed rim and face incidence.

Python Code Only's copy of the Rust helper's `reflection.rs` `extend_map`, `disk_partners`,
`fit_partners`, `generated_maps` and `fit_disk`. A generated interior vertex's mirror image
follows from the rim's pairing and the faces alone, so a fill whose placement is only nearly
symmetric is made exactly symmetric before it is checked, as the Rust helper does.
"""
from collections.abc import Callable, Sequence
from mathutils import Vector
from .adaptive_topology import Patch, Point, reflection_maps

type Maps = tuple[tuple[int,...],...]


class Incompatible(Exception):
    """The rim pairing contradicts the faces: this topology cannot be mirror symmetric."""


def extend_map(rim: Sequence[int], count: int, faces: Sequence[Sequence[int]],
               check: Callable[[],None], *, band_mask: int | None = None) -> tuple[int,...] | None:
    """Extend the rim pairing `rim[i]` through the face cycles to every vertex.

    One axis reverses the rim's direction and two keep it. Returns None where the walk
    cannot decide (no consistent rim direction, an uncovered component) and raises
    `Incompatible` on a contradiction.
    """
    check()
    boundary=len(rim)
    if boundary<3 or boundary>count or any(v>=boundary for v in rim):
        return None
    edges: dict[tuple[int,int],tuple[int,int]]={}
    for index,face in enumerate(faces):
        check()
        if len(face)<3 or any(v>=count for v in face):
            return None
        for corner in range(len(face)):
            edge=face[corner],face[(corner+1)%len(face)]
            if edge in edges:
                return None
            edges[edge]=index,corner
    image: dict[int,int]={}
    source: dict[int,int]={}
    for vertex,other in enumerate(rim):
        if other in source:
            return None
        image[vertex]=other
        source[other]=vertex
    def turns(forward: bool) -> bool:
        return all(((rim[v]+1)%boundary==rim[(v+1)%boundary]) if forward
                   else ((rim[(v+1)%boundary]+1)%boundary==rim[v]) for v in range(boundary))
    reversed_=turns(False) if band_mask is None else band_mask.bit_count()%2 == 1
    if band_mask is None and not reversed_ and not turns(True):
        return None
    face_image: dict[int,int]={}
    face_source: dict[int,int]={}
    pending: list[tuple[int,int]]=[]
    if band_mask is not None:
        pending = [(a,b) for a,b in edges if (b,a) not in edges]
        if len(pending)!=boundary or any(max(a,b)>=boundary for a,b in pending):
            return None
    else:
        for vertex in range(boundary):
            following=(vertex+1)%boundary
            match (vertex,following) in edges,(following,vertex) in edges:
                case True,False:
                    pending.append((vertex,following))
                case False,True:
                    pending.append((following,vertex))
                case _:
                    return None
    while pending:
        check()
        edge=pending.pop()
        face,corner=edges[edge]
        target=(image[edge[1]],image[edge[0]]) if reversed_ else (image[edge[0]],image[edge[1]])
        found=edges.get(target)
        if found is None:
            raise Incompatible
        other,start=found
        if face_image.get(face)==other:
            continue
        if face in face_image or other in face_source:
            raise Incompatible
        face_image[face]=other
        face_source[other]=face
        size=len(faces[face])
        if len(faces[other])!=size:
            raise Incompatible
        for step in range(2,size):
            to=size+1-step if reversed_ else step
            vertex=faces[face][(corner+step)%size]
            mapped=faces[other][(start+to)%size]
            if vertex not in image and mapped not in source:
                image[vertex]=mapped
                source[mapped]=vertex
            elif image.get(vertex)!=mapped:
                raise Incompatible
        for side in range(1,size):
            twin=faces[face][(corner+side+1)%size],faces[face][(corner+side)%size]
            if twin in edges:
                pending.append(twin)
    if len(image)!=count or len(face_image)!=len(faces):
        return None
    return tuple(image[v] for v in range(count))


def coordinates(points: Sequence[Vector]) -> tuple[Point,...]:
    return tuple((p.x,p.y,p.z) for p in points)


def rim_maps(points: Sequence[Point], boundary: int, masks: tuple[int,...], tolerance: float,
             check: Callable[[],None], *, rim_row: bool) -> Maps | None:
    """The rim's spatial reflection pairing, optionally requiring the rim as one row."""
    rim=Patch(boundary,tuple(points[:boundary]),
              (tuple(range(boundary)),) if rim_row else ())
    return reflection_maps(rim,masks,tolerance,check)


def disk_partners(boundary: int, points: Sequence[Vector], faces: Sequence[Sequence[int]],
                  masks: tuple[int,...], tolerance: float, check: Callable[[],None]
                  ) -> Maps | bool:
    """Every vertex's partner per mask, False for an incompatible topology, True when
    inconclusive. Generated interior coordinates take no part in the matching."""
    if not masks or boundary<3 or boundary>len(points):
        return True
    rims=rim_maps(coordinates(points[:boundary]),boundary,masks,tolerance,check,rim_row=True)
    if rims is None:
        return True
    partners: list[tuple[int,...]]=[]
    for rim in rims:
        try:
            extended=extend_map(rim,len(points),faces,check)
        except Incompatible:
            return False
        if extended is None:
            return True
        partners.append(extended)
    return tuple(partners)


def fit_partners(points: list[Vector], boundary: int, masks: tuple[int,...], maps: Maps) -> None:
    """Average each interior pair's two placements in one frame, rounded as the engine's
    single-precision coordinates are. Replaces the moved entries with new vectors."""
    for mask,mapping in zip(masks,maps):
        for i in range(boundary,len(mapping)):
            j=mapping[i]
            if i>j:
                continue
            first,second=points[i].copy(),points[j].copy()
            for axis in range(3):
                sign=-1. if mask&(1<<axis) else 1.
                value=.5*first[axis]+.5*sign*second[axis]
                first[axis]=value
                second[axis]=sign*value
            # A vertex on the plane is its own partner: the engine's second write wins.
            points[i]=second if i==j else first
            points[j]=second


def generated_maps(boundary: int, points: Sequence[Point], faces: Sequence[Sequence[int]],
                   masks: tuple[int,...], tolerance: float, check: Callable[[],None]
                   ) -> Maps | None:
    """Spatial maps, or the rim pairing extended through the faces when the spatial index
    cannot tell neighbouring interior vertices apart, checked against the coordinates."""
    spatial=reflection_maps(Patch(boundary,tuple(points),tuple(map(tuple,faces))),masks,tolerance,check)
    if spatial is not None or boundary<3 or boundary>len(points):
        return spatial
    rims=rim_maps(points,boundary,masks,tolerance,check,rim_row=False)
    if rims is None:
        return None
    result: list[tuple[int,...]]=[]
    for mask,rim in zip(masks,rims):
        check()
        try:
            extended=extend_map(rim,len(points),faces,check)
        except Incompatible:
            return None
        if extended is None:
            return None
        signs=[-1. if mask&(1<<k) else 1. for k in range(3)]
        for i,j in enumerate(extended):
            x,y,z=(signs[k]*points[i][k]-points[j][k] for k in range(3))
            # Left-to-right addition, as in Rust; `sum` compensates its rounding.
            if not x*x+y*y+z*z<=tolerance*tolerance:
                return None
        result.append(extended)
    check()
    return tuple(result)


def fit_disk(boundary: int, points: list[Vector], faces: Sequence[Sequence[int]],
             masks: tuple[int,...], tolerance: float, check: Callable[[],None]) -> bool:
    """Apply an established disk reflection before the caller's geometric checks."""
    if not masks:
        return True
    partners=disk_partners(boundary,points,faces,masks,tolerance,check)
    if isinstance(partners,tuple):
        fit_partners(points,boundary,masks,partners)
        return True
    if not partners:
        return False
    return generated_maps(boundary,coordinates(points),faces,masks,tolerance,check) is not None
