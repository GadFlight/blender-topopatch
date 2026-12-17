# SPDX-License-Identifier: CC0-1.0
"""Surface paving recovery for the Python band planner.

Sites are spread over the selected triangles by distance along the surface. Each
triangle corner belongs to its nearest site, and three sites form a triangle of the
paving wherever their regions meet. The surface is never projected to a plane.

This is the fallback's counterpart of the engine's `band_pave.rs`.
"""
from collections import Counter
from collections.abc import Callable, Iterator, Sequence
from heapq import heapify, heappop, heappush
from math import ceil, inf, sqrt
from typing import final
from .batch_arrays import Integers
from mathutils import Vector
from mathutils.bvhtree import BVHTree
from mathutils.kdtree import KDTree
from .surface_nearest import nearest_point
from .adaptive_topology import Patch, Point
from .candidate_symmetry import reversed_winding
from .geometry_core import check_deadline
import numpy as np
from .geometry_core import triangle_indices

# Marks triangle corners nearer the fixed borders than a requested collar row.
BLOCKED = -2
UNOWNED = -1


@final
class Surface:
    """The selected triangles, subdivided until surface distances resolve the sites."""

    def __init__(self, source: Patch, target: float, deadline: float | None) -> None:
        ids: dict[int, int] = {}
        points: list[Vector] = []
        triangles: list[tuple[int, int, int]] = []
        for face in source.faces:
            check_deadline(deadline, 'sampling the selected band')
            coords = [Vector(source.points[v]) for v in face]
            for tri in triangle_indices(coords):
                for v in (face[p] for p in tri):
                    if v not in ids:
                        ids[v] = len(points)
                        points.append(Vector(source.points[v]))
                a, b, c = (ids[face[p]] for p in tri)
                triangles.append((a, b, c))
        self.area = sum((points[b]-points[a]).cross(points[c]-points[a]).length*.5
                        for a, b, c in triangles)
        # Three corners across the closest pair of sites any trial of this target asks for.
        finest = sqrt(self.area*6/(2*max(target, 1.)))*.8/3
        # The corner that halves each subdivided edge, at every level.
        self.splits: dict[tuple[int, int], int] = {}
        def edges(tri: tuple[int, int, int]) -> tuple[tuple[int, int], ...]:
            return (tri[0], tri[1]), (tri[1], tri[2]), (tri[2], tri[0])
        while (max(((points[a]-points[b]).length for tri in triangles for a, b in edges(tri)),
                   default=0.) > finest and len(triangles)*4 <= 400_000):
            mids: dict[tuple[int, int], int] = {}
            finer: list[tuple[int, int, int]] = []
            for tri in triangles:
                check_deadline(deadline, 'sampling the selected band')
                m: list[int] = []
                for a, b in edges(tri):
                    key = min(a, b), max(a, b)
                    if key not in mids:
                        mids[key] = len(points)
                        points.append((points[a]+points[b])*.5)
                    m.append(mids[key])
                finer.extend(((tri[0], m[0], m[2]), (m[0], tri[1], m[1]), (m[2], m[1], tri[2]),
                              (m[0], m[1], m[2])))
            triangles = finer
            self.splits.update(mids)
        self.points = points
        self.triangles = np.asarray(triangles, dtype=np.int32)
        self.links: list[list[tuple[int, float]]] = [[] for _ in points]
        self.cell = 0.
        seen: set[tuple[int, int]] = set()
        for tri in triangles:
            for a, b in edges(tri):
                key = min(a, b), max(a, b)
                if key not in seen:
                    seen.add(key)
                    length = (points[a]-points[b]).length
                    self.cell = max(self.cell, length)
                    self.links[a].append((b, length))
                    self.links[b].append((a, length))
        self.corners = KDTree(len(points))
        for i, p in enumerate(points):
            self.corners.insert(p, i)
        self.corners.balance()

    def between(self, a: int, b: int) -> list[int]:
        """The corners strictly between two ends of a source edge, in no particular order."""
        middle = self.splits.get((min(a, b), max(a, b)))
        return [] if middle is None else [middle, *self.between(a, middle), *self.between(middle, b)]

    def corner(self, p: Vector) -> tuple[int, float]:
        """The triangle corner nearest to a point on the surface."""
        _, index, distance = self.corners.find(p)
        assert index is not None and distance is not None
        return index, distance


def grow(surface: Surface, distance: list[float], owner: list[int],
         seeds: Sequence[tuple[int, float, int]], deadline: float | None) -> None:
    """Give every corner its nearest site, growing outward along the triangle edges."""
    heap: list[tuple[float, int]] = []
    for v, d, site in seeds:
        if d < distance[v]:
            distance[v] = d
            owner[v] = site
            heappush(heap, (d, v))
    if len(heap)>1:
        # Bulk growth from the borders. Sparse updates after inserting a single
        # site stay local and are cheaper on the heap.
        edges = surface.triangles
        starts = np.concatenate((edges.reshape(-1),edges[:,[1,2,0]].reshape(-1)))
        ends = np.concatenate((edges[:,[1,2,0]].reshape(-1),edges.reshape(-1)))
        xyz = np.asarray(surface.points,dtype=np.float32)
        delta = (xyz[starts]-xyz[ends]).astype(np.float64)
        lengths = np.asarray(np.linalg.norm(delta,axis=1),dtype=np.float64)
        order = starts.argsort(kind='stable')
        starts,ends,lengths = starts[order],ends[order],lengths[order]
        offsets = np.searchsorted(starts,np.arange(len(distance)+1))
        dist = np.asarray(distance,dtype=np.float64)
        sites = np.asarray(owner,dtype=np.int32)
        active = np.flatnonzero(np.isfinite(dist))
        while len(active):
            check_deadline(deadline,'paving between the two rims')
            counts = np.asarray(offsets[active+1]-offsets[active],dtype=np.intp)
            cumulative = np.cumsum(counts)
            index = np.repeat(offsets[active]-cumulative+counts,counts)+np.arange(cumulative.item(-1))
            src,dst = starts[index],ends[index]
            reach = dist[src]+lengths[index]
            improving = reach<dist[dst]
            src,dst,reach = src[improving],dst[improving],reach[improving]
            # Equal paths use the predecessor the priority queue pops first.
            ranked = np.asarray(np.lexsort((src,dist[src],reach,dst)),dtype=np.intp)
            targets = dst[ranked]
            winners = ranked[np.flatnonzero(np.diff(targets,prepend=-1))]
            active = dst[winners]
            dist[active] = reach[winners]
        # A shortest path with more edges can arrive in a later wave. Resolve
        # ties after convergence, using the same (distance, vertex) pop order
        # as the sparse heap. A seed wins an exact tie with an incoming path.
        eligible = np.asarray((dist[starts]+lengths == dist[ends]) & (dist[starts]<dist[ends])
                              & (dist[ends]<np.asarray(distance)[ends]),dtype=np.bool_)
        src,dst = starts[eligible],ends[eligible]
        ranked = np.asarray(np.lexsort((src,dist[src],dst)),dtype=np.intp)
        winners = ranked[np.flatnonzero(np.diff(dst[ranked],prepend=-1))]
        parent = np.arange(len(distance))
        parent[dst[winners]] = src[winners]
        while not np.array_equal(parent,parent[parent]):
            parent = parent[parent]
        sites = sites[parent]
        distance[:] = dist.tolist()
        owner[:] = sites.tolist()
        return
    steps = 0
    while heap:
        steps += 1
        if steps % 4096 == 0:
            check_deadline(deadline, 'paving between the two rims')
        d, v = heappop(heap)
        if d > distance[v]:
            continue
        site = owner[v]
        for w, length in surface.links[v]:
            reach = d+length
            if reach < distance[w]:
                distance[w] = reach
                owner[w] = site
                heappush(heap, (reach, w))


def pave(boundary: list[Vector], sizes: Sequence[int], target: float, phase: int, surface: Surface,
         collar: Sequence[Vector], tree: BVHTree, winding: tuple[tuple[int, int], ...],
         deadline: float | None, refused: Callable[[str], None]) -> Patch | None:
    """Pave the surface inside `boundary`, whose rings have the given `sizes`.

    `collar` holds the fixed borders when `boundary` is a row inset from them.
    """
    full = any(n < 6 or n % 2 for n in sizes) or len(sizes) > 2 and phase % 32 >= 16
    if target > 32000:
        refused("This layout exceeded the band generator's limit of 32,000 target faces.")
        return None
    if phase >= 32:
        return None
    points = boundary.copy()
    rings: list[tuple[int, int]] = []
    for count in sizes:
        rings.append((sum(n for _, n in rings), count))
    coarse = [[base+((i if full else 2*i)+(phase >> r) % 2) % count
               for i in range(count if full else count//2)] for r, (base, count) in enumerate(rings)]
    midpoints: dict[tuple[int, int], int] = {}
    if not full:
        for ring, (base, count) in zip(coarse, rings, strict=True):
            for a, b in zip(ring, ring[1:]+ring[:1]):
                midpoints[min(a, b), max(a, b)] = base+(a-base+1) % count
    distance = [inf]*len(surface.points)
    owner = [UNOWNED]*len(surface.points)
    # Site numbers index `ids`, which holds each site's row of `points`.
    ids = [v for ring in coarse for v in ring]
    seeds: list[tuple[int, float, int]] = []
    taken: set[int] = set()
    for site, i in enumerate(ids):
        v, d = surface.corner(boundary[i])
        if v in taken:
            refused('Two border points in this layout matched the same point on the source surface.')
            return None
        taken.add(v)
        seeds.append((v, d, site))
    # Every corner along a border edge belongs to the site at its nearer end. A site
    # added on or beside the border would otherwise claim part of an edge, and the
    # paving could not use that edge whole. A fixed border follows source edges; a row
    # inset from one crosses faces, so the corners nearest to it stand in.
    sites = {station: site for site, station in enumerate(ids)}
    for r, (base, count) in enumerate(rings):
        def owning(i: int, base: int = base, count: int = count, r: int = r) -> int:
            kept = full or (i+count-(phase >> r) % 2) % 2 == 0
            return sites[base+(i if kept else (i+count-1) % count)]
        for i in range(count):
            check_deadline(deadline, 'paving between the two rims')
            j = (i+1) % count
            ends = boundary[base+i], boundary[base+j]
            along: list[tuple[int, float]] = []
            if collar:
                steps = max(1, ceil((ends[0]-ends[1]).length/max(surface.cell, 5e-324)))*2
                along.extend(surface.corner(ends[0]+(ends[1]-ends[0])*(step/steps)) for step in range(steps+1))
            else:
                a, b = surface.corner(ends[0])[0], surface.corner(ends[1])[0]
                along.extend((v, 0.) for v in (a, b, *surface.between(a, b)))
            for v, d in along:
                p = surface.points[v]
                seeds.append((v, d, owning(i) if (p-ends[0]).length <= (p-ends[1]).length else owning(j)))
    for p in collar:
        v, d = surface.corner(p)
        if v not in taken:
            seeds.append((v, d, BLOCKED))
    grow(surface, distance, owner, seeds, deadline)
    spacing = sqrt(surface.area*(2 if full else 6)/max(target, 1.))*(1., .9, 1.1, .8)[phase//4 % 4]
    if spacing <= 0:
        refused('This layout had no usable face spacing on the source surface.')
        return None
    # Two triangles per interior site and one per border site, as on any paved disk.
    wanted = round(surface.area/(spacing*spacing)-len(ids)/2)
    far = [(-d, v) for v, d in enumerate(distance) if d < inf]
    heapify(far)
    added = 0
    while added < wanted and far:
        check_deadline(deadline, 'paving between the two rims')
        d, v = heappop(far)
        if owner[v] == BLOCKED:
            continue
        if distance[v] != -d:
            heappush(far, (-distance[v], v))
            continue
        if distance[v] < .35*spacing:
            break
        site = len(ids)
        ids.append(len(points))
        points.append(surface.points[v].copy())
        grow(surface, distance, owner, ((v, 0., site),), deadline)
        added += 1
    # A cell exists exactly where three different site regions meet.
    labels: Integers = np.asarray(owner,dtype=np.int32)[surface.triangles]
    a,b,c = labels[:,0],labels[:,1],labels[:,2]
    junctions: Integers = labels[(a!=b)&(a!=c)&(b!=c)&(a>=0)&(b>=0)&(c>=0)]
    cells: set[tuple[int,int,int]] = set()
    for row in range(len(junctions)):
        tri = tuple(junctions.item(row,k) for k in range(3))
        i = tri.index(min(tri))
        cells.add((ids[tri[i]],ids[tri[(i+1)%3]],ids[tri[(i+2)%3]]))
    active = sorted(cells)
    check_deadline(deadline, 'paving between the two rims')
    faces: list[tuple[int, ...]] = []
    if full:
        if active:
            root = phase*7 % len(active)
            active = active[root:]+active[:root]
        splits = split_edges([list(tri) for tri in active], deadline)
        for tri in active:
            check_deadline(deadline, 'lifting quad faces onto the band')
            cycle: list[int] = []
            mids: list[int] = []
            for a, b in zip(tri, tri[1:]+tri[:1]):
                cycle.append(a)
                key = min(a, b), max(a, b)
                if key in splits:
                    if key not in midpoints:
                        midpoints[key] = len(points)
                        points.append((points[a]+points[b])*.5)
                    cycle.append(midpoints[key])
                    mids.append(midpoints[key])
            if len(cycle) in (3, 4):
                faces.append(tuple(cycle))
            elif len(cycle) == 5:
                k = cycle.index(next(v for v in cycle if v not in mids and
                    cycle[cycle.index(v)-1] in mids and cycle[(cycle.index(v)+1) % 5] in mids))
                cycle = cycle[k:]+cycle[:k]
                faces.extend(((cycle[-1], cycle[0], cycle[1]), tuple(cycle[1:])))
            else:
                centre = len(points)
                points.append(sum((points[v] for v in tri), Vector())/3)
                faces.extend((v, mids[k], centre, mids[k-1]) for k, v in enumerate(tri))
    else:
        def surfaced(p: Vector) -> Vector | None:
            return nearest_point(tree,p)[0]
        for tri in active:
            check_deadline(deadline, 'lifting quad faces onto the band')
            centre = len(points)
            hit = surfaced(sum((points[v] for v in tri), Vector())/3)
            if hit is None:
                refused('This layout could not place a new vertex on the source surface.')
                return None
            points.append(hit)
            mids = []
            for a, b in zip(tri, tri[1:]+tri[:1]):
                key = min(a, b), max(a, b)
                if key not in midpoints:
                    hit = surfaced((points[a]+points[b])*.5)
                    if hit is None:
                        refused('This layout could not place a new vertex on the source surface.')
                        return None
                    midpoints[key] = len(points)
                    points.append(hit)
                mids.append(midpoints[key])
            faces.extend((v, mids[k], centre, mids[k-1]) for k, v in enumerate(tri))
    # The paving joins the mesh only if every prescribed border edge is used once and
    # every other edge twice.
    edges = Counter((min(a, b), max(a, b)) for f in faces for a, b in zip(f, f[1:]+f[:1]))
    if any(edges.pop((min(a, b), max(a, b)), 0) != 1 for a, b in winding):
        refused('This layout failed to join every edge of the fixed borders exactly once.')
        return None
    if any(n != 2 for n in edges.values()):
        refused('This layout left an open edge inside the band or placed more than two faces on one edge.')
        return None
    if not winding:
        return None
    a, b = winding[0]
    if any((b, a) in zip(f, f[1:]+f[:1]) for f in faces):
        faces = [f[::-1] for f in faces]
    return Patch(len(boundary), tuple((p.x, p.y, p.z) for p in points), tuple(faces))


def candidates(borders: tuple[tuple[Point,...],...], target: float,
               winding: tuple[tuple[int,int],...], tree: BVHTree, deadline: float | None,
               source: Patch, refused: Callable[[str], None], collar: Sequence[Vector]=(),
               scales: tuple[float,...]=(1.,)) -> Iterator[Patch]:
    """Pavings of the band's source faces inside `borders`, one per accepted phase."""
    if target>32000:
        refused("This layout exceeded the band generator's limit of 32,000 target faces.")
        return
    rim = [Vector(p) for border in borders for p in border]
    surface = Surface(source,target,deadline)
    for scale in scales:
        for phase in range(32 if len(borders)>2 or collar else 8):
            check_deadline(deadline,'paving between the two rims')
            layout = pave(rim,[len(border) for border in borders],target*scale,phase,surface,collar,
                          tree,winding,deadline,refused)
            if layout is not None:
                yield layout

def split_edges(triangles: list[list[int]], deadline: float | None) -> set[tuple[int,int]]:
    # Splitting the edge to a parent changes the parity of both triangles.
    # Processing leaves first gives every cell an even boundary, except the
    # root when the entire domain has odd parity.
    owners: dict[tuple[int,int],int]={}
    neighbors: list[list[tuple[int,tuple[int,int]]]]=[[] for _ in triangles]
    for i,tri in enumerate(triangles):
        for a,b in zip(tri,tri[1:]+tri[:1]):
            key=min(a,b),max(a,b)
            other=owners.setdefault(key,i)
            if other!=i:
                neighbors[i].append((other,key))
                neighbors[other].append((i,key))
    selected:set[tuple[int,int]]=set()
    seen:set[int]=set()
    for root in range(len(triangles)):
        if root in seen:
            continue
        seen.add(root)
        queue=[root]
        parents:list[tuple[int,int,tuple[int,int]]]=[]
        for i in queue:
            check_deadline(deadline,'joining triangulated cells')
            for j,key in neighbors[i]:
                if j not in seen:
                    seen.add(j)
                    queue.append(j)
                    parents.append((j,i,key))
        odd=set(queue)
        for j,i,key in reversed(parents):
            if j in odd:
                selected.add(key)
                odd.symmetric_difference_update((i,))
    return selected


def mirrored(layout: Patch, axis: int, tolerance: float, deadline: float | None) -> Patch | None:
    """Clip generated cells to one side and reflect them, keeping every original join."""
    src=[Vector(p) for p in layout.points]
    swap: dict[int,int]={}
    for i,p in enumerate(src[:layout.boundary]):
        q=p.copy()
        q[axis]=-q[axis]
        hits=[j for j in range(layout.boundary) if (src[j]-q).length<=tolerance]
        if len(hits)!=1:
            return None
        swap[i]=hits[0]
    points=src[:layout.boundary]
    originals={i:i for i in range(layout.boundary)}
    cuts: dict[tuple[int,int],int]={}
    def point(p: Vector) -> int:
        points.append(p)
        return len(points)-1
    def original(i: int) -> int:
        if i not in originals:
            originals[i]=point(src[i])
        return originals[i]
    faces: list[tuple[int,...]]=[]
    for f in layout.faces:
        check_deadline(deadline,'forming cells along the mirror plane')
        if not any(src[i][axis]>tolerance for i in f):
            continue
        poly: list[int]=[]
        for a,b in zip(f,f[1:]+f[:1]):
            x,y=src[a][axis],src[b][axis]
            if x>=-tolerance:
                poly.append(original(a))
            if (x>tolerance and y< -tolerance) or (x< -tolerance and y>tolerance):
                key=min(a,b),max(a,b)
                if key not in cuts:
                    q=src[a]+(src[b]-src[a])*(x/(x-y))
                    q[axis]=0.
                    cuts[key]=point(q)
                poly.append(cuts[key])
        if len(poly)%2:
            k=next((k for k,i in enumerate(poly) if abs(points[i][axis])<=tolerance and
                    abs(points[poly[(k+1)%len(poly)]][axis])<=tolerance),None)
            if k is None:
                return None
            poly=poly[k:]+poly[:k]
            mid=point((points[poly[0]]+points[poly[1]])*.5)
            poly=poly[1:]+[poly[0],mid]
        if len(poly)==6:
            faces.extend(((poly[5],poly[0],poly[1],poly[2]),tuple(poly[2:])))
        elif len(poly)==4:
            faces.append(tuple(poly))
        else:
            return None
    reflected: list[tuple[int,...]]=[]
    for f in faces:
        for i in f:
            if i not in swap:
                q=points[i].copy()
                q[axis]=-q[axis]
                swap[i]=i if abs(q[axis])<=tolerance else point(q)
        reflected.append(tuple(swap[i] for i in reversed_winding(f)))
    return Patch(layout.boundary,tuple((p.x,p.y,p.z) for p in points),tuple(faces+reflected))

def inset_candidates(borders: tuple[tuple[Point,...],...], target: float, count: int,
                     winding: tuple[tuple[int,int],...], tree: BVHTree, deadline: float | None,
                     source: Patch, refused: Callable[[str], None]) -> Iterator[Patch]:
    original=[Vector(p) for r in borders for p in r]
    loops: list[list[int]]=[]
    start=0
    for r in borders:
        loops.append(list(range(start,start+len(r))))
        start+=len(r)
    shifts=[Vector() for _ in original]
    widths=[float('inf')]*len(original)
    for a,b in winding:
        edge=original[b]-original[a]
        normal=nearest_point(tree,(original[a]+original[b])*.5)[1]
        if normal is None:
            refused('This layout could not match a border edge to the source surface.')
            return
        inward=normal.cross(edge).normalized()
        for i in (a,b):
            shifts[i]+=inward
            widths[i]=min(widths[i],edge.length)
    shifts=[v.normalized()*w for v,w in zip(shifts,widths)]
    for fraction in (.25,.125,.0625):
        points=original.copy()
        rows: list[tuple[int,...]]=[]
        prev=0
        for row in range(count):
            curr=len(points)
            for p,v in zip(original,shifts):
                hit=nearest_point(tree,p+v*(fraction*(row+1)/count))[0]
                if hit is None:
                    refused('This layout could not place an inset row on the source surface.')
                    return
                points.append(hit)
            rows.extend((prev+a,prev+b,curr+b,curr+a) for a,b in winding)
            prev=curr
        inner=tuple(tuple((points[prev+i].x,points[prev+i].y,points[prev+i].z) for i in r) for r in loops)
        for core in candidates(inner,target,winding,tree,deadline,source,refused,original,(1.,.5,2.)):
            combined=tuple((p.x,p.y,p.z) for p in points[:prev])+core.points
            faces=tuple(rows)+tuple(tuple(prev+i for i in f) for f in core.faces)
            yield Patch(len(original),combined,faces)
