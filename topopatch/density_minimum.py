"""Quadrangulate a fixed even rim with no interior vertices, when convex cells fit."""
from collections import Counter
from collections.abc import Iterator, Sequence
from mathutils import Vector
from mathutils.geometry import normal as polygon_normal
from .topopatch_geometry import quadrangulate
from . import density_policy
from .adaptive_topology import Patch
from .analysis_engine import current_engine, using_native
from .geometry_core import check_deadline, native_call, remaining_seconds


def minimum(ring: Sequence[Vector], normal: Vector, deadline: float | None) -> Patch | None:
    # Three odd-length subintervals and the closing rim chord form one quad.
    # Their independent costs sum, so the best subdivision of each interval suffices.
    n = len(ring)
    if n > 100 or n < 4 or n%2:
        return None
    engine = current_engine() if using_native() else None
    if engine is not None:
        with native_call('quadrangulating the fixed rim',failure=True):
            quads = engine.minimum_quads(tuple((p.x,p.y,p.z) for p in ring),
                                         (normal.x,normal.y,normal.z),remaining_seconds(deadline))
        return None if quads is None else Patch(
            n,tuple((p.x,p.y,p.z) for p in ring),tuple((a,b,c,d) for a,b,c,d in quads))
    points = tuple((p.x,p.y,p.z) for p in ring)
    faces = quadrangulate(points,(normal.x,normal.y,normal.z),
                          lambda stage: check_deadline(deadline,stage))
    return None if faces is None else Patch(n,points,faces)


def mirrored_halves(source: Patch, physical: Patch, mirror: tuple[int,...], fixed: list[int],
                    deadline: float | None) -> Iterator[Patch]:
    """Quadrangulate one side of the seam, then reuse its connectivity on its mirror."""
    n = source.boundary
    first,last = fixed
    half = list(range(first,last+1))
    work = list(source.points[:n])
    physical_points = [Vector(physical.points[i]) for i in half]
    if len(half)%2:
        half.append(n)
        midpoint = (Vector(work[first])+Vector(work[last]))*.5
        work.append((midpoint.x,midpoint.y,midpoint.z))
        physical_points.append((physical_points[0]+physical_points[-1])*.5)
    for outline in (physical_points,[Vector(work[i]) for i in half]):
        half_fill = minimum(outline,polygon_normal(outline),deadline)
        if half_fill is not None:
            faces = [tuple(half[i] for i in f) for f in half_fill.faces]
            other = [tuple(mirror[i] if i<n else i for i in reversed(f)) for f in faces]
            yield Patch(n,tuple(work),tuple(faces+other))

def strip_ends(source: Patch, physical: Patch, mirror: tuple[int,...], axis: int,
               reference: int, factor: float, scan: int, deadline: float | None) -> Iterator[Patch]:
    """Rebuild mirrored ends of a rim-adjacent quad strip, retaining its middle rows."""
    faces = source.faces
    if not all(any(v < source.boundary for v in face) for face in faces):
        return
    coords = physical.points
    order = sorted((i for i,f in enumerate(faces) if all(coords[v][axis] <= 0 for v in f)),
                   key=lambda i:sum(coords[v][axis] for v in faces[i]))
    outline: set[tuple[int,int]] = set()
    choices: dict[int,tuple[float,int]] = {}
    for k,i in enumerate(order,1):
        check_deadline(deadline,'finding reducible strip ends')
        for a,b in zip(faces[i],faces[i][1:]+faces[i][:1]):
            if (b,a) in outline:
                outline.remove((b,a))
            else:
                outline.add((a,b))
        count = len(faces)-2*(k-len(outline)//2+1)
        if 4 <= len(outline) <= 100 and 0 < count < len(faces):
            # The distance takes a logarithm, so only a positive count may reach it.
            gap = density_policy.distance(count/reference,factor,scan)
            if gap is not None:
                _ = choices.setdefault(count,(gap,k))
    for _,k in sorted(choices.values())[:3]:
        check_deadline(deadline,'quadrangulating strip ends')
        chosen = {faces[i] for i in order[:k]}
        edges = {(a,b) for f in chosen for a,b in zip(f,f[1:]+f[:1])}
        border = [(a,b) for a,b in edges if (b,a) not in edges]
        following = dict(border)
        if len(following)!=len(border):
            continue
        ring: list[int] = []
        v = min(following)
        while v in following:
            ring.append(v)
            v = following.pop(v)
        if following or v!=ring[0]:
            continue
        outline_points = [Vector(coords[j]) for j in ring]
        rebuilt = minimum(outline_points,polygon_normal(outline_points),deadline)
        if rebuilt is None:
            continue
        replaced = {frozenset(f) for f in chosen} | {frozenset(mirror[j] for j in f) for f in chosen}
        kept = [f for f in faces if frozenset(f) not in replaced]
        if len(kept)!=len(faces)-2*k:
            continue
        end = [tuple(ring[j] for j in f) for f in rebuilt.faces]
        result = kept+end+[tuple(mirror[j] for j in reversed(f)) for f in end]
        counts = Counter(tuple(sorted((a,b))) for f in result for a,b in zip(f,f[1:]+f[:1]))
        rim = {tuple(sorted((j,(j+1)%source.boundary))) for j in range(source.boundary)}
        if {e for e,c in counts.items() if c==1}!=rim or max(counts.values())>2:
            continue
        used = sorted({j for f in result for j in f})
        ids = {j:i for i,j in enumerate(used)}
        yield Patch(source.boundary,tuple(source.points[j] for j in used),
                    tuple(tuple(ids[j] for j in f) for f in result))
