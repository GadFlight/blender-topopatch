# SPDX-License-Identifier: CC0-1.0
"""Material refusals and source checks shared by the material fills (Python Code Only)."""
from dataclasses import dataclass
from collections import defaultdict
from collections.abc import Sequence
from itertools import pairwise
import numpy as np
from . import geometry
from .analysis_engine import failure_details
from .symmetry import MIRROR_DISTANCE, SourceSymmetryError
from .batch_data import MeshData

def unmatched_vertex(vertex: int) -> SourceSymmetryError:
    """Source vertex `vertex` of a material region has no mirror image."""
    return SourceSymmetryError(f'Vertex {vertex} has no matching vertex in the mirrored material region. '
        + 'Show Problem Vertices marks it. Enable Ignore Symmetry to rebuild only the selected patch.',(vertex,))


def source_symmetry_refusal(error: ValueError | None = None) -> SourceSymmetryError:
    vertex = None if error is None else failure_details(error).source_reflection_vertex
    if vertex is not None:
        return unmatched_vertex(vertex)
    return SourceSymmetryError(
        'Topopatch could not match the starting faces across the enabled mirror planes. '
        + 'Enable Ignore Symmetry to rebuild only the selected patch.')


def unmatched_diagonal(data: MeshData, faces: list[tuple[list[int],int]],
                       missing: list[tuple[list[int],int]]) -> int | None:
    """The first `missing` face no surface of `faces` in its slot covers (Python Code Only).

    A convex planar quad represents the same surface with either diagonal.
    """
    p = data.source.positions
    vertices = {v for face,_ in faces+missing for v in face}
    points = {v:(p.item(v,0),p.item(v,1),p.item(v,2)) for v in vertices}
    def flat(cell: list[int]) -> bool:
        quad = [np.asarray(points[v],dtype=np.float64) for v in cell]
        edges = [q-p for p,q in pairwise(quad+quad[:1])]
        normals = [np.cross(e,f) for e,f in pairwise(edges+edges[:1])]
        n,delta = normals[0],quad[3]-quad[0]
        return bool(abs(np.sum(n*delta).item())<=MIRROR_DISTANCE*np.linalg.norm(n)
                    and all(np.sum(n*k).item()>0 for k in normals))
    def triangles(face: list[int]) -> list[list[int]]:
        if len(face)==3:
            return [face]
        if len(face)==4 and flat(face):
            return [face[:3],[face[0],face[2],face[3]]]
        return []
    thirds: dict[tuple[int,int,int],set[int]] = defaultdict(set)
    for face,slot in faces:
        for tri in triangles(face):
            for i in range(3):
                a,b,c = tri[i:]+tri[:i]
                thirds[min(a,b),max(a,b),slot].add(c)
    def covered(tri: list[int],slot: int) -> bool:
        for i in range(3):
            a,b,c = tri[i:]+tri[:i]
            ab = thirds[min(a,b),max(a,b),slot]
            if c in ab or any(flat([a,b,c,d]) for d in ab & thirds[min(b,c),max(b,c),slot] if d not in tri):
                return True
        return False
    for index,(face,slot) in enumerate(missing):
        parts = triangles(face)
        if not parts or not all(covered(tri,slot) for tri in parts):
            return index
    return None


def face_edges(face: Sequence[int]) -> list[tuple[int,int]]:
    return list(zip(face,[*face[1:],*face[:1]],strict=True))


def domain_loops(faces: Sequence[Sequence[int]], labels: Sequence[int],
                 deadline: float | None) -> list[tuple[list[int],list[list[int]]]]:
    """Connected same-label face groups, each with its border loops.

    A group whose border is not a set of simple loops gets no loops.
    """
    geometry.check_deadline(deadline,'finding material regions')
    if len(faces)!=len(labels):
        raise ValueError('Invalid material domain input')
    owners: dict[tuple[int,int],list[int]] = defaultdict(list)
    for i,face in enumerate(faces):
        geometry.check_deadline(deadline,'finding material regions')
        if len(face)<3:
            raise ValueError('Invalid material domain input')
        for a,b in face_edges(face):
            owners[min(a,b),max(a,b)].append(i)
    seen = [False]*len(faces)
    out: list[tuple[list[int],list[list[int]]]] = []
    for first in range(len(faces)):
        if seen[first]:
            continue
        seen[first] = True
        todo = [first]
        members: list[int] = []
        following: dict[int,int] = {}
        simple = True
        while todo:
            geometry.check_deadline(deadline,'finding material regions')
            i = todo.pop()
            members.append(i)
            for a,b in face_edges(faces[i]):
                side = owners[min(a,b),max(a,b)]
                if len(side)==2:
                    j = side[1] if side[0]==i else side[0]
                    if labels[i]==labels[j]:
                        if not seen[j]:
                            seen[j] = True
                            todo.append(j)
                        continue
                simple &= a not in following
                following[a] = b
        loops: list[list[int]] = []
        while following:
            start = min(following)
            ring: list[int] = []
            v = start
            while v in following:
                geometry.check_deadline(deadline,'finding material regions')
                ring.append(v)
                v = following.pop(v)
            simple &= v==start and len(ring)>=3
            loops.append(ring)
        if not simple:
            loops.clear()
        out.append((sorted(members),loops))
    return out


@dataclass
class DomainRefusal:
    slot: int
    faces: int
    border: tuple[int,...]

    def error(self, reason: str, cause: geometry.CircleRetry | None = None) -> geometry.CircleRetry:
        unit = 'face' if self.faces == 1 else 'faces'
        message = f'Material slot {self.slot} could not be rebuilt in a region of {self.faces} {unit}. {reason}'
        if self.border:
            message += " Show Problem Vertices marks the region's border."
        error = geometry.PatchProblem.from_indices(message,set(self.border))
        error.reasons |= geometry.Reason.MATERIAL_DOMAIN
        if cause is not None:
            error.reasons |= cause.reasons
            error.diagnostic = cause.diagnostic
            error.candidates = cause.candidates
        return error


def missing_rim_refusal(domain: DomainRefusal) -> geometry.CircleRetry:
    return domain.error('The fill could not trace a single closed border for this region.')


def odd_material_border(domain: DomainRefusal) -> geometry.CircleRetry:
    return domain.error(f'This region has {len(domain.border)} border edges. '
        + 'A separate all-quad fill with fixed borders needs an even count. '
        + 'Enable Allow Tris to try layouts with triangles.')
