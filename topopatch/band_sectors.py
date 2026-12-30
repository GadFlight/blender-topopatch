# SPDX-License-Identifier: CC0-1.0
"""Divide a band surface into disks using temporary curves on the source
(Python Code Only), a port of native `band_sectors.rs`.

Candidate cut sets join stations on the borders through a subdivided copy of the source, or
of its half on one side of the mirror planes (`band_cuts`). Each set divides the band into disks on
a temporary guide mesh, the disks are filled as material domains with Inset Grid or with surface
rows aimed at the Density count, and the joined layouts are ranked by the shared score
(`fill_score`).

Native fits the cut sets concurrently; here they run in input order, each set's inset grids
before its rows. A set's remaining checks are skipped once its density cost exceeds the best cost
reached, which cannot change the winner, so only a timeout can make the two settings differ.
"""
from collections import deque
from contextlib import suppress
from collections.abc import Callable, Sequence, Set as AbstractSet
from dataclasses import dataclass, replace
from heapq import heapify, heappop, heappush, heapreplace
from math import inf, isfinite, isnan, sqrt
from time import monotonic
from types import MappingProxyType
from typing import override
import numpy as np
from mathutils import Vector
from mathutils.bvhtree import BVHTree
from .surface_nearest import nearest_point
from . import candidate_audit, fill_rating, fill_refinement, fill_score, material_contest, mesh_snapshot, physical_relax, row_mesh
from .adaptive_topology import GuideMesh, Outside, Patch
from .batch_arrays import frozen, integer_list
from .band_cuts import (Borders, Half, Planes, Route, Step, Triangle, arc_lengths, closest_station,
                        cut_sets, edges, plain_sum, round_away)
from .row_mesh import Edge, edge
from .batch_band_layout import Contender, Fitted, SectorBand, layout_maps, preserves_seam
from .geometry_core import (require_grid_parity, CalculationLimit, CircleRetry, area,
                            check_deadline, remaining_seconds, triangle_indices)
from .batch_data import MeshData, Surface
from .batch_face_checks import quad_edge_rotations, valid_polygon
from .batch_surface_rows import manual_inset, retarget_cap
from .candidate_symmetry import reversed_winding
from .density_policy import distance as density_distance
from .fill_settings import AUTOMATIC, SIMPLE, FaceTarget, Reference, Scan
from .patch_intersections import triangles_clear
from .surface import surface_gap, surface_tolerance, triangle_source

type Routes = list[Route]
# The cut counts that compete: each cut set splits the band into that many disks.
CUT_COUNTS = (3,2)


@dataclass(frozen=True, slots=True)
class FaceLink:
    """An edge a triangle shares and the triangle across it (native `FaceLink`)."""
    edge: Edge
    triangle: int


@dataclass(frozen=True, slots=True)
class Cell:
    """A guide cell's polygon and the sector it belongs to (native `Cell`)."""
    face: list[int]
    slot: int


@dataclass(frozen=True, slots=True)
class Guide:
    """The temporary surface divided along the cuts, with each face's sector (native `Guide`)."""
    mesh: MeshData
    slots: list[int]
    # The guide's closed borders: the fixed ones, or on half a surface those of the half.
    loops: list[list[int]]
    # The fixed border row of each guide point that has one.
    rows: list[int | None]


@dataclass(frozen=True, slots=True)
class Path:
    """A shortest path between two rim stations and its length (native `Path`)."""
    route: list[int]
    length: float


# Sorted by length, then by the joins, to rank cut sets.
@dataclass(frozen=True, slots=True, order=True)
class Join:
    """A set of straight station joins and their summed length (native `Join`)."""
    length: float
    ends: tuple[Edge,...]


def guide_mesh(points: Sequence[Vector], polygons: Sequence[Sequence[int]]) -> MeshData:
    """A temporary mesh of `polygons`, every face selected (native `splice::from_patch`).

    Edges are numbered in the order faces first reach them, as native numbers them.
    """
    lookup: dict[Edge,int] = {}
    rows: list[tuple[int,int]] = []
    for face in polygons:
        for i,b in enumerate(face):
            a = face[i-1]
            key = edge(a,b)
            if key not in lookup:
                lookup[key] = len(rows)
                rows.append((a,b))
    offsets = np.zeros(len(polygons)+1,dtype=np.int32)
    offsets[1:] = np.cumsum([len(f) for f in polygons],dtype=np.int32)
    corners = np.array([v for face in polygons for v in face],dtype=np.int32)
    corner_edges = np.array([lookup[edge(v,face[(i+1)%len(face)])] for face in polygons
                             for i,v in enumerate(face)],dtype=np.int32)
    flags = {prefix+name: frozen(np.zeros(size,dtype=np.bool_))
             for prefix in ('.hide_','.select_')
             for name,size in (('vert',len(points)),('edge',len(rows)),('poly',len(polygons)))}
    flags['.select_poly'] = frozen(np.ones(len(polygons),dtype=np.bool_))
    return MeshData(mesh_snapshot.Snapshot(
        0,frozen(np.array([(p.x,p.y,p.z) for p in points],dtype=np.float32).reshape(-1,3)),
        frozen(np.array(rows,dtype=np.int32).reshape(-1,2)),frozen(offsets),frozen(corners),
        MappingProxyType(flags),frozen(corner_edges)))


def even_borders(points: list[Vector], cells: list[Cell], loops: list[list[int]], fixed: AbstractSet[Edge]) -> bool:
    """Give every piece an even border by splitting edges between pieces, or edges along a mirror
    plane, which belong to one piece. `loops` keep the points their borders gain."""
    pieces = max((cell.slot+1 for cell in cells),default=0)
    def longer(e: Edge) -> tuple[float,Edge]:
        return (points[e[0]]-points[e[1]]).length,e
    while True:
        owners: dict[Edge,list[int]] = {}
        for i,cell in enumerate(cells):
            for e in edges(cell.face):
                owners.setdefault(e,[]).append(i)
        parity = [False]*pieces
        # The longest edge between each two pieces, and between a piece and a plane.
        shared: dict[Edge,Edge] = {}
        plane: dict[int,Edge] = {}
        for e,rows in owners.items():
            if len(rows)>2:
                return False
            slots = [cells[i].slot for i in rows]
            if len(rows)==1:
                parity[slots[0]] ^= True
                if e not in fixed:
                    plane[slots[0]] = max(plane.get(slots[0],e),e,key=longer)
            elif slots[0]!=slots[1]:
                for slot in slots:
                    parity[slot] ^= True
                pair = edge(*slots)
                shared[pair] = max(shared.get(pair,e),e,key=longer)
        first = next((p for p,odd in enumerate(parity) if odd),None)
        if first is None:
            return True
        split: list[Edge] = []
        joint = [e for (p,q),e in shared.items() if parity[p] and parity[q]]
        if joint:
            split.append(max(joint,key=longer))
        else:
            # Splitting an edge on every step of the way to another odd piece or to a plane
            # changes only the two ends.
            origin = {first:first}
            pending = deque((first,))
            last: int | None = None
            while pending:
                p = pending.popleft()
                if p in plane:
                    last = p
                    split.append(plane[p])
                    break
                if p!=first and parity[p]:
                    last = p
                    break
                for pair in sorted(shared):
                    if p in pair:
                        q = pair[0]+pair[1]-p
                        if q not in origin:
                            origin[q] = p
                            pending.append(q)
            if last is None:
                return False
            while last!=first:
                split.append(shared[edge(last,origin[last])])
                last = origin[last]
        for a,b in split:
            v = len(points)
            points.append((points[a]+points[b])*.5)
            for row in (*(cells[i].face for i in owners[a,b]),*loops):
                around = edges(row)
                if (a,b) in around:
                    row.insert(around.index((a,b))+1,v)


@dataclass(slots=True)
class SectorSurface:
    """The band's surface in even triangles, whatever faces it was cut into. Its first points are
    the rims' (native `band_sectors::Surface`)."""
    points: list[Vector]
    rims: list[list[int]]
    # The fixed border row of each point that has one.
    rows: list[int | None]
    fixed: set[Edge]
    on_border: list[bool]
    # The surface's borders when it has more than two or lies on one side of mirror planes.
    borders: Borders | None
    # Whether the surface was cut at mirror planes.
    half: bool
    # How far from each mirror plane the surface was cut: not at all, or by half a row of faces
    # where fixed edges cross the plane.
    planes: Planes
    # The original faces, without repeated corners where vertices were joined.
    original: list[list[int]]
    triangles: list[Triangle]
    # The original face each triangle is part of.
    parents: list[int]
    # The point halfway along each edge that was split.
    splits: dict[Edge,int]
    face_neighbors: list[list[FaceLink]]
    neighbors: list[list[Step]]
    normal_axis: int

    @classmethod
    def of(cls, source: Patch, sizes: Sequence[int], axes: Sequence[int],
           deadline: float | None) -> 'SectorSurface | str':
        """The surface of `source`, whose boundary holds one border of each of `sizes` in turn, or
        its part on the positive side of the mirror planes across `axes`, or why that part has no
        usable borders."""
        points = [Vector(p) for p in source.points]
        original = [list(face) for face in source.faces]
        rows: list[int | None] = [v if v<source.boundary else None for v in range(len(points))]
        rims: list[list[int]] = []
        owner: list[int] = []
        for i,size in enumerate(sizes):
            rims.append(list(range(len(owner),len(owner)+size)))
            owner += [i]*size
        fixed = {e for rim in rims for e in edges(rim)}
        coarse: list[Triangle] = []
        owners: list[int] = []
        for f,face in enumerate(original):
            check_deadline(deadline,'dividing the band surface')
            coarse.extend((face[i],face[j],face[k]) for i,j,k in triangle_indices([points[v] for v in face]))
            owners.extend([f]*(len(coarse)-len(owners)))
        planes: Planes = [None]*3
        for axis in axes:
            clipped = Half(points,rows,coarse,fixed).clip(axis)
            if clipped is None:
                return 'Only some borders have an edge across the mirror plane.'
            half,planes[axis] = clipped.half,clipped.plane
            points,rows,coarse,fixed = half.points,half.rows,half.triangles,half.fixed
        if axes:
            # The old faces end where the planes cut them.
            original = [list(tri) for tri in coarse]
            owners = list(range(len(coarse)))
        # Cuts follow the triangles' edges, so the triangles must not depend on the old faces.
        # They need less detail than rows do.
        fine = row_mesh.refine([row_mesh.single(p) for p in points],coarse,deadline,fixed,2.)
        joined = fine.joined()
        original = [list(dict.fromkeys(joined.get(v,v) for v in face)) for face in original]
        points = [Vector(p) for p in fine.points]
        triangles = fine.triangles
        rows += [None]*(len(points)-len(rows))
        borders = None
        if len(sizes)!=2 or axes:
            borders = Borders.trace(points,triangles,fixed,rows,owner,planes)
            if borders is None:
                return 'The region does not lie between closed borders.'
        on_border = [row is not None for row in rows]
        for loop in () if borders is None else borders.loops:
            for v in loop:
                on_border[v] = True
        across: dict[Edge,int] = {}
        face_neighbors: list[list[FaceLink]] = [[] for _ in triangles]
        neighbors: list[list[Step]] = [[] for _ in points]
        for f,triangle in enumerate(triangles):
            check_deadline(deadline,'dividing the band surface')
            for e in edges(triangle):
                g = across.get(e)
                across[e] = f
                if g is not None:
                    face_neighbors[f].append(FaceLink(e,g))
                    face_neighbors[g].append(FaceLink(e,f))
                else:
                    a,b = e
                    d = (points[a]-points[b]).length
                    neighbors[a].append(Step(b,d))
                    neighbors[b].append(Step(a,d))
        def span(k: int) -> float:
            # The axis extents subtract in float32, as native does.
            values = [float(p[k]) for p in points]
            return float(np.float32(max(values))-np.float32(min(values)))
        spans = [span(k) for k in range(3)]
        return cls(points,rims,rows,fixed,on_border,borders,bool(axes),planes,original,triangles,
                   [owners[t] for t in fine.parents],fine.splits(),face_neighbors,neighbors,
                   min(range(3),key=lambda k: spans[k]))

    def cut_sets(self, deadline: float | None) -> list[Routes]:
        """The cut sets to fill, each a set of paths."""
        return (self.routes(CUT_COUNTS,deadline) if self.borders is None else
                cut_sets(self,self.borders,deadline))

    def path(self, start: int, end: int, deadline: float | None) -> list[int]:
        """The cheapest route between two borders, kept near the plane through both ends."""
        axis = Vector((0.,0.,0.))
        axis[self.normal_axis] = 1.
        span = self.points[end]-self.points[start]
        normal = span.cross(axis)
        denom = max(normal.length*span.length*.15,1e-16)
        origin = self.points[start]
        proximity = [abs((p-origin).dot(normal))/denom for p in self.points]
        previous: dict[int,int] = {}
        distances = [inf]*len(self.points)
        frontier: list[tuple[float,int]] = [(0.,start)]
        distances[start] = 0.
        visited = 0
        while frontier:
            distance,v = heappop(frontier)
            visited += 1
            if visited%256==0:
                check_deadline(deadline,'tracing band cuts')
            if v==end:
                route = [end]
                while route[-1]!=start:
                    route.append(previous[route[-1]])
                route.reverse()
                return route
            if distance>distances[v]:
                continue
            for step in self.neighbors[v]:
                w = step.point
                # A cut touches the rims only at its ends.
                if w!=end and self.on_border[w]:
                    continue
                cost = distance+step.length*(1.+4.*(proximity[v]+proximity[w]))
                if cost<distances[w]:
                    distances[w] = cost
                    previous[w] = v
                    heappush(frontier,(cost,w))
        return []

    def along(self, a: int, b: int) -> list[int]:
        """The points refinement put on an edge, in order from `a` to `b`."""
        made = self.splits.get(edge(a,b))
        return [] if made is None else [*self.along(a,made),made,*self.along(made,b)]

    def label(self, routes: Routes, deadline: float | None) -> list[int] | None:
        """Each triangle's piece when `routes` leave only disks."""
        joins = {edge(a,b) for path in routes for a,b in zip(path,path[1:])}
        slots: dict[int,int] = {}
        slot = 0
        for first in range(len(self.triangles)):
            if first in slots:
                continue
            slots[first] = slot
            corners,sides,faces = set[int](),set[Edge](),0
            pending = deque((first,))
            while pending:
                check_deadline(deadline,'dividing the band surface')
                f = pending.popleft()
                corners.update(self.triangles[f])
                sides.update(edges(self.triangles[f]))
                faces += 1
                for link in self.face_neighbors[f]:
                    g = link.triangle
                    if g not in slots and link.edge not in joins:
                        slots[g] = slot
                        pending.append(g)
            # A disk has one more vertex and face than it has edges.
            if len(corners)+faces!=len(sides)+1:
                return None
            slot += 1
        # A cut with one piece on both sides divides nothing.
        if any(link.edge in joins and slots[f]==slots[link.triangle]
               for f,links in enumerate(self.face_neighbors) for link in links):
            return None
        return [slots[f] for f in range(len(self.triangles))]

    def spaced_runs(self, routes: Routes) -> Routes:
        """The runs whose points the guide spaces evenly: the cuts, and the borders along mirror
        planes between the places where cuts end."""
        ends = {v for route in routes for v in (route[0],route[-1])}
        runs = list(routes)
        for seam in () if self.borders is None else self.borders.seams:
            run = [seam[0]]
            for v in seam[1:]:
                run.append(v)
                if v in ends or v==seam[-1]:
                    runs.append(run)
                    run = [v]
        return runs

    def guide(self, routes: Routes, width: float, deadline: float | None) -> Guide | None:
        """A guide mesh of the source divided along `routes`, with each face's piece."""
        slots = self.label(routes,deadline)
        if slots is None:
            return None
        labels: list[int | None] = [None]*len(self.original)
        divides = [False]*len(self.original)
        for parent,slot in zip(self.parents,slots,strict=True):
            old = labels[parent]
            divides[parent] |= self.half or old is not None and old!=slot
            labels[parent] = slot
        cells: list[Cell] = [
            Cell(list(face),slot) for face,parent,slot in zip(self.triangles,self.parents,slots,strict=True)
            if divides[parent]]
        used = {v for cell in cells for v in cell.face}
        for i,face in enumerate(self.original):
            label = labels[i]
            # A face without area has no triangles.
            if divides[i] or label is None:
                continue
            row: list[int] = []
            for k,a in enumerate(face):
                row.append(a)
                row.extend(v for v in self.along(a,face[(k+1)%len(face)]) if v in used)
            cells.append(Cell(row,label))
        points = list(self.points)
        merge: dict[int,int] = {}
        # Points added along a route edge, in order from its first to its second vertex.
        added: dict[Edge,list[int]] = {}
        # Two borders of very different counts need rows between them; a gap between nearby
        # borders may hold only one.
        least = 3 if self.borders is None else 1
        for route in self.spaced_runs(routes):
            arc = arc_lengths(self.points,route)
            extent = arc[-1]
            ratio = extent/width
            if isnan(ratio):
                wanted = least
            elif not isfinite(ratio) or ratio>65536:
                return None
            else:
                wanted = max(int(round_away(ratio)),least)
            if wanted>65536:
                return None
            if wanted>len(route)-1:
                # The route has fewer vertices than the spacing needs: keep them all and
                # split its longest edges, so the cut's sampling follows the density.
                parts = [1]*(len(route)-1)
                # Longest first; earlier edges win ties.
                longest = [(-(arc[i+1]-arc[i]),i) for i in range(len(parts))]
                heapify(longest)
                for _ in range(len(parts),wanted):
                    check_deadline(deadline,'sampling band cuts')
                    _,i = longest[0]
                    parts[i] += 1
                    _ = heapreplace(longest,(-((arc[i+1]-arc[i])/parts[i]),i))
                for (u,w),count in zip(zip(route,route[1:]),parts,strict=True):
                    check_deadline(deadline,'sampling band cuts')
                    a,b = points[u],points[w]
                    inner: list[int] = []
                    for k in range(1,count):
                        t = k/count
                        points.append(Vector((a.x*(1.-t)+b.x*t,a.y*(1.-t)+b.y*t,a.z*(1.-t)+b.z*t)))
                        inner.append(len(points)-1)
                    if inner:
                        added[u,w] = inner
                continue
            keep = sorted({0,*(closest_station(arc,extent*i/wanted,False) for i in range(1,wanted)),
                           len(route)-1})
            stations = [arc[k] for k in keep]
            for i,v in enumerate(route):
                merge[v] = route[keep[closest_station(stations,arc[i],False)]]
        def merged(row: Sequence[int]) -> list[int]:
            return list(dict.fromkeys(merge.get(v,v) for v in row))
        def extended(mapped: list[int]) -> list[int]:
            if not added:
                return mapped
            split: list[int] = []
            for i,v in enumerate(mapped):
                split.append(v)
                w = mapped[(i+1)%len(mapped)]
                if (v,w) in added:
                    split.extend(added[v,w])
                elif (w,v) in added:
                    split.extend(reversed(added[w,v]))
            return split
        # Points added to a cell that merged into an edge would use that edge twice.
        retained = [Cell(extended(face),cell.slot) for cell in cells if len(face:=merged(cell.face))>=3]
        loops = [extended(merged(loop)) for loop in
                 (self.borders.loops if self.half and self.borders is not None else self.rims)]
        if not even_borders(points,retained,loops,self.fixed):
            return None
        return Guide(guide_mesh(points,[cell.face for cell in retained]),[cell.slot for cell in retained],
                     loops,[*self.rows,*([None]*(len(points)-len(self.rows)))])

    def routes(self, counts: Sequence[int], deadline: float | None) -> list[Routes]:
        """The sampled cut sets for each count in `counts`, in that order."""
        joins = [self.joins(cuts) for cuts in counts]
        pairs = sorted({end for found in joins for join in found for end in join.ends})
        paths: dict[Edge,Path] = {}
        for a,b in pairs:
            path = self.path(a,b,deadline)
            paths[a,b] = Path(path,plain_sum([(self.points[u]-self.points[w]).length
                                              for u,w in zip(path,path[1:])]))
        return [routes for found in joins for routes in self.sampled(found,paths)]

    def joins(self, cuts: int) -> list[Join]:
        """The 900 shortest straight station joins for `cuts` cuts, with their lengths."""
        stations: list[list[float]] = []
        for rim in self.rims:
            arc = arc_lengths(self.points,[*rim,rim[0]])
            total = arc.pop()
            stations.append([d/total for d in arc])
        def choose(side: int, offset: float, sense: float, warp: float) -> list[int]:
            return [self.rims[side][closest_station(
                stations[side],(offset+sense*(i/cuts+(warp if i==2 else 0.)))%1.,True)]
                for i in range(cuts)]
        outer_side = int(len(self.rims[1])>len(self.rims[0]))
        inner_side = 1-outer_side
        warps = (0.,) if cuts==2 else (0.,-.08,.08,-.13,.13)
        found: set[tuple[Edge,...]] = set()
        inner_count = min(len(self.rims[inner_side]),32)
        for phase in range(12):
            outer = choose(outer_side,phase/36.,1.,min(1./36.-phase/180.,0.))
            for step in range(inner_count):
                offset = step/inner_count
                for sense in (-1.,1.):
                    for warp in warps:
                        found.add(tuple(zip(outer,choose(inner_side,offset,sense,warp))))
        ranked = sorted(Join(plain_sum([(self.points[a]-self.points[b]).length for a,b in ends]),ends)
                        for ends in found)
        return ranked[:900]

    @staticmethod
    def sampled(joins: list[Join], paths: dict[Edge,Path]) -> list[Routes]:
        """About 42 cut sets sampled evenly from `joins` ranked by their paths' lengths."""
        routes: list[tuple[float,tuple[tuple[int,...],...],tuple[Edge,...]]] = []
        for join in joins:
            records = [paths[end] for end in join.ends]
            vertices = [v for record in records for v in record.route]
            if any(not record.route for record in records) or len(set(vertices))!=len(vertices):
                continue
            lengths = [record.length for record in records]
            score = plain_sum(lengths)+.35*max(0.,*lengths)
            routes.append((score,tuple(tuple(record.route) for record in records),join.ends))
        routes.sort(key=lambda item: item[:2])
        step = max(len(routes)//42,1)
        return [[list(paths[end].route) for end in ends] for _,_,ends in routes[::step]]


@dataclass(frozen=True, slots=True)
class MovedVertex:
    """A vertex and where it moves."""
    vertex: int
    position: Vector


def condition(points: Sequence[Vector], face: Sequence[int]) -> float:
    worst = 1.
    for i,v in enumerate(face):
        p = points[v]
        a = points[face[i-1]]-p
        b = points[face[(i+1)%len(face)]]-p
        worst = max(worst,(a.dot(a)+b.dot(b))/max(2.*a.cross(b).length,1e-30))
    return worst


@dataclass(frozen=True, slots=True)
class TurnedPair:
    """Two quads after turning their shared edge: the neighbor, the new face and the new neighbor."""
    neighbor: int
    face: tuple[int,...]
    other: tuple[int,...]


def improve_corners(rim: int, points: list[Vector], faces: list[tuple[int,...]], source: BVHTree,
                    deadline: float | None) -> None:
    """Rotate shared edges, then move interior vertices, to open the worst corners."""
    def valid(face: Sequence[int]) -> bool:
        return valid_polygon([points[v] for v in face])
    defects = {i:defect for i,f in enumerate(faces) if (defect:=condition(points,f))>100.}
    for i in sorted(defects,key=lambda i: -defects[i]):
        check_deadline(deadline,'opening narrow band corners')
        face = faces[i]
        grade = condition(points,face)
        best: TurnedPair | None = None
        for k,e in enumerate(edges(face)):
            other = next(((j,f) for j,f in enumerate(faces) if j!=i and e in edges(f)),None)
            if other is None:
                continue
            j,neighbor = other
            for u,v in quad_edge_rotations(face,neighbor,k):
                # The rotated edge must be new, or it would join more than two faces.
                joined = edge(u[0],u[3])
                if any(joined in edges(f) for f in faces):
                    continue
                cost = max(condition(points,u),condition(points,v))
                if cost<grade and valid(u) and valid(v):
                    grade = cost
                    best = TurnedPair(j,u,v)
        if best is not None:
            faces[i],faces[best.neighbor] = best.face,best.other
    for _ in range(6):
        check_deadline(deadline,'opening narrow band corners')
        index,grade = None,100.
        for i,f in enumerate(faces):
            q = condition(points,f)
            if q>grade or index is not None and q==grade:
                index,grade = i,q
        if index is None:
            break
        moved: MovedVertex | None = None
        for v in [v for v in faces[index] if v>=rim]:
            touched = [f for f in faces if v in f]
            adjacent = sorted({b if a==v else a for f in touched for a,b in edges(f) if v in (a,b)})
            original = points[v]
            center = sum((points[w] for w in adjacent),Vector())*(1./len(adjacent))
            targets = [center,*((points[w]+center)*.5 for w in adjacent)]
            for target in targets:
                for move_by in (.7,.35,.15):
                    position = original+(target-original)*move_by
                    hit = nearest_point(source,position).location
                    points[v] = position if hit is None else hit
                    cost = max(1.,*(condition(points,f) for f in touched))
                    if cost<grade and all(valid(f) for f in touched):
                        grade = cost
                        moved = MovedVertex(v,points[v])
            points[v] = original
        if moved is None:
            break
        points[moved.vertex] = moved.position


class GuideFit(material_contest.Fit):
    """Fit the guide mesh's disks as native `material_fit` does for Adaptive rows or an Inset
    mode, with no attribute capture or relaxation."""

    @override
    def domain(self, data: MeshData, border: tuple[int,...], members: set[int],
               masks: tuple[int,...], selected: set[int] | None,
               options: material_contest.Options,
               deadline: float | None) -> material_contest.DiskFit:
        if options.mode=='ADAPTIVE':
            return material_contest.adaptive_domain(data,border,members,masks,options,deadline)
        if options.mode not in ('GRID','CONCENTRIC','CONCENTRIC_GRID'):
            raise ValueError(f'Sector guides fit only Inset domains, not {options.mode}')
        grid = options.mode!='CONCENTRIC'
        loops = 0 if options.mode=='GRID' else options.loops
        if grid:
            require_grid_parity(len(border),options.allow_tris)
        layout = manual_inset(data,border,members,grid,loops,masks,
                              options.axes,deadline,options.allow_tris,sector=True).layout
        if options.mode=='CONCENTRIC_GRID' and loops==0 and options.density is not None:
            layout = retarget_cap(data,border,members,layout,options.trial_factor*len(members),
                                  masks,options.axes,deadline)
        return material_contest.DiskFit(layout,(SIMPLE if options.mode=='GRID' else None),False)

    @override
    def band(self, data: MeshData, loops: list[list[int]], members: set[int],
             fixed: dict[int,dict[int,int]], maps: material_contest.Maps,
             options: material_contest.Options, rows: int | None,
             deadline: float | None) -> material_contest.DiskFit:
        # The cuts leave only disks.
        raise CircleRetry('A band sector is not bounded by a single loop.')


@dataclass(frozen=True, slots=True)
class Fill:
    """A band fill in the making: its fixed borders come first in `points`."""
    points: list[Vector]
    faces: list[tuple[int,...]]


def whole(points: Sequence[Vector], faces: Sequence[tuple[int,...]], boundary: int, guide: Sequence[int | None],
          band: SectorBand, axes: Sequence[int], planes: Planes) -> Fill:
    """A layout whose boundary rows are the band's fixed borders, from one whose first `boundary`
    points are the borders of `guide`, reflected across `axes` (native `whole`). Points on a seam
    become interior. Seams off their plane get a row of faces between the two sides."""
    rim = band.source.boundary
    made = [Vector(p) for p in band.source.points[:rim]]
    # The points on the seam across each axis.
    seams: list[set[int]] = [set(),set(),set()]
    place: list[int] = []
    for i,p in enumerate(points):
        row = guide[i] if i<boundary else None
        if row is None:
            row = len(made)
            made.append(p.copy())
            if i<boundary:
                for seam,plane,x in zip(seams,planes,p):
                    if plane==x:
                        seam.add(row)
        place.append(row)
    cells = [tuple(place[v] for v in face) for face in faces]
    border = {edge(a,b) for a,b in band.winding}
    for axis in axes:
        across = planes[axis]!=0.
        joins: list[Edge] = []
        if across:
            # The end of a crossing edge on this side starts a seam.
            seams[axis].update(v for e in band.winding for v,w in (e,e[::-1])
                               if made[v][axis]>0. and made[w][axis]<0.)
            joins = seam_edges(cells,border,seams[axis])
            spread_seam(made,joins,axis,rim)
        partners = next(mirror.partners for mirror in band.mirrors if mirror.mask==1<<axis)
        image = dict(enumerate(partners))
        for face in list(cells):
            for v in face:
                if v not in image:
                    if v in seams[axis] and not across:
                        image[v] = v
                        continue
                    p = made[v].copy()
                    p[axis] = -p[axis]
                    image[v] = len(made)
                    made.append(p)
                    for seam in seams:
                        if v in seam:
                            seam.add(image[v])
            cells.append(tuple(image[v] for v in reversed_winding(face)))
        cells.extend((b,a,image[a],image[b]) for a,b in joins)
    return Fill(made,cells)


def seam_edges(faces: Sequence[tuple[int,...]], border: AbstractSet[Edge], seam: AbstractSet[int]) -> list[Edge]:
    """The edges only one face uses between points on the seam, as that face runs along them."""
    directed = [(a,b) for face in faces for a,b in zip(face,face[1:]+face[:1])]
    used = set(directed)
    return [(a,b) for a,b in directed if a in seam and b in seam and (b,a) not in used
            and edge(a,b) not in border]


def spread_seam(points: list[Vector], joins: Sequence[Edge], axis: int, rim: int) -> None:
    """Move the seams' points off the plane, as far as the border points at their ends are."""
    following = dict(joins)
    ends = {b for _,b in joins}
    for start in sorted(a for a,_ in joins if a not in ends or a<rim):
        run = [start]
        while (v:=following.get(run[-1])) is not None:
            run.append(v)
            if v<rim:
                break
        arc = arc_lengths(points,run)
        first,last = run[0],run[-1]
        # A seam that turns onto another plane has a border point at one end only.
        start_at = points[first if first<rim else last][axis]
        end_at = points[last if last<rim else first][axis]
        for v,at in zip(run,arc,strict=True):
            if v>=rim:
                points[v][axis] = start_at+(end_at-start_at)*(at/arc[-1])


def collared(fill: Fill, boundary: int, winding: Sequence[Edge], count: int) -> Fill:
    """`fill` with `count` rows added along its borders, inside its first cells."""
    border = {edge(a,b) for a,b in winding}
    inward: list[set[int]] = [set() for _ in range(boundary)]
    across = [0]*boundary
    for face in fill.faces:
        for i,v in enumerate(face):
            if v<boundary:
                across[v] = face[(i+2)%len(face)]
                inward[v].update(w for w in (face[(i+1)%len(face)],face[i-1]) if edge(v,w) not in border)
    points = list(fill.points)
    first = len(points)
    for row in range(1,count+1):
        depth = row/(count+1)
        for v in range(boundary):
            # A border point inside one face alone has only that face's far corner ahead.
            target = (sum((points[w] for w in sorted(inward[v])),Vector())/len(inward[v]) if inward[v] else
                      points[across[v]])
            points.append(points[v]+(target-points[v])*depth)
    def at(row: int, v: int) -> int:
        return v if row==0 else first+(row-1)*boundary+v
    faces = [tuple(at(count,v) if v<boundary else v for v in face) for face in fill.faces]
    faces.extend((at(row,a),at(row,b),at(row+1,b),at(row+1,a)) for row in range(count) for a,b in winding)
    return Fill(points,faces)


@dataclass(frozen=True, slots=True)
class RankedFit:
    """A sector fill and its rank."""
    rank: fill_score.Rank
    fitted: Fitted


def contender(data: MeshData, band: SectorBand, density: FaceTarget, wanted: float, request: fill_score.Request,
              scan: Scan, axes: tuple[int,...], scoring: Surface | None, clear: Callable[[Patch],bool],
              outside: Outside, deadline: float | None) -> Contender:
    """The best fill of `band` made by cutting it into disks and filling each, and whether its
    search was cut short.

    `clear` checks a layout against the retained exterior and the protected planes across `axes`,
    and `outside` carries the flows the layout must meet. `density` asks for `wanted` faces;
    layouts are scored for `request`, against `scoring` where the band follows a source surface.
    """
    rings,faces,mirrors,collars = band.rings,band.faces,band.mirrors,band.collars
    # The sector surface numbers each rim separately, so the rims cannot share a vertex.
    def none(reason: str) -> Contender:
        # With no cut set to fill, the audit records why.
        candidate_audit.refusal('refused band sectors',{reason: 1},cuts=0)
        return Contender(None,False)
    rim = sum(map(len,rings))
    if len({v for ring in rings for v in ring})!=rim:
        return none('Two borders share a vertex.')
    # One side of each mirror plane is filled and then reflected.
    halves = [axis for axis in range(3) if any(mirror.mask==1<<axis for mirror in mirrors)]
    surface = SectorSurface.of(band.seated,[len(ring) for ring in rings],halves,deadline)
    if isinstance(surface,str):
        return none(surface)
    routes = surface.cut_sets(deadline)
    if not routes:
        return none('No cuts between the borders leave only disks.')
    total_area = plain_sum([float(np.float32(area([data.point(v) for v in integer_list(data.corners(f))])))
                            for f in faces])
    # Toward a count, the rows beside the borders take their faces from the sectors' share.
    counted = density.reference is Reference.SOURCE
    inner = max(wanted-collars*rim,rim/2.) if counted else wanted
    width = sqrt(total_area/inner)
    # Between two borders of very different counts, faces widen toward the longer one.
    spacing = width*1.25 if surface.borders is None else width
    source_fit = triangle_source(data,faces,sorted({v for f in faces for v in integer_list(data.corners(f))}))
    masks = tuple(mirror.mask for mirror in mirrors)
    ground = GuideMesh(band.source.points,band.source.faces)
    goal,limited = request.faces,False
    # The least cost any unfolded set has reached. A set whose cost must exceed it cannot
    # be chosen, so its remaining checks are skipped.
    reached = inf
    best: RankedFit | None = None
    # A set that passed every check but ran out of time before it was scored.
    unscored: Fitted | None = None
    # Each cut set's guide surface, or none where the cuts do not divide the band.
    guides: dict[int,Guide | None] = {}
    # Each cut set's sectors are filled with inset grids or with surface rows aimed at the
    # Density count. Along a short concave stretch of rim an inset grid fans its rows into
    # slivers that fold; rows follow the stretch.
    # The cut sets are what compete here. A sector first takes its first good fill, so that more
    # sets finish in the time there is. Those that do not join then compare all of their sector
    # fills. An exhaustive search does so from the start.
    joined: set[tuple[int,bool]] = set()  # The sets that already joined, with their row choice.
    searches = (True,False) if fill_refinement.started.get() is not None and not fill_refinement.first_only.get() else (
        fill_refinement.first_only.get(),)
    for quick,(place,cuts),rows in ((quick,route,rows) for quick in searches
                                    for route in enumerate(routes) for rows in (False,True)):
        if (place,rows) in joined:
            continue
        tested: dict[str,float] = {}
        def refused(reason: str) -> None:
            # A refused cut set produces no candidate, so the audit records why.
            candidate_audit.refusal('refused band sectors',{reason: 1},cuts=len(cuts),rows=float(rows),**tested)
        try:
            check_deadline(deadline,'fitting band sectors')
            if place not in guides:
                guides[place] = surface.guide(cuts,spacing,deadline)
            guide = guides[place]
            if guide is None:
                refused('The cuts do not divide the band into one piece each.')
                continue
            mesh,slots = guide.mesh,guide.slots
            # The guide has its own faces, so a count is shared among those.
            asked = FaceTarget(inner/(1<<len(halves))/len(slots),Reference.SOURCE) if counted else density
            try:
                with fill_refinement.first(quick):
                    filled = material_contest.fit_band_materials(
                        mesh,guide.loops,range(len(slots)),slots,GuideFit(),
                        # Toward a count, an inset grid starts from its cap and gains or loses rows.
                        'ADAPTIVE' if rows else 'CONCENTRIC_GRID',0 if counted and not rows else AUTOMATIC,
                        asked,1,counted,False,False,False,
                        (),(),(),(),deadline)
            except CircleRetry as error:
                refused(str(error))
                continue
            layout = filled.fill.layout
            limited |= filled.limited
            points = [Vector(p) for p in layout.points]
            cells = [tuple(f) for f in layout.faces]
            improve_corners(layout.boundary,points,cells,source_fit.tree,deadline)
            fill = whole(points,cells,layout.boundary,[guide.rows[v] for loop in guide.loops for v in loop],
                         band,halves,surface.planes)
            if collars:
                fill = collared(fill,rim,band.winding,collars)
            patch = Patch(rim,tuple((p.x,p.y,p.z) for p in fill.points),tuple(fill.faces))
            if collars or any(plane for plane in surface.planes):
                partners = layout_maps(mirrors,patch,deadline)
                # The checks below judge a fill that cannot be smoothed.
                with suppress(CircleRetry):
                    patch = physical_relax.smooth(patch,masks,deadline,source_surface=ground,
                                                  partners=partners,searching=True)
            count = len(patch.faces)
            distance = density_distance(count*density.factor/wanted,density.factor,scan)
            if distance is None:
                refused('Its face count moves against the requested direction.')
                continue
            # The other parts of the score are never negative.
            miss = 0. if goal is None else fill_score.density_miss(count,goal)
            if fill_score.density_cost(miss)>reached:
                refused('A better set was already found.')
                continue
            points = [Vector(p) for p in patch.points]
            c = max(1.,*(condition(points,f) for f in patch.faces))
            # A joined band that fails a check is described by its count, narrowest corner and gap.
            tested.update(faces=float(count),corner=c)
            if c>125.:
                refused('A face corner is too narrow.')
                continue
            reason = ('A face crosses the mirror plane.' if not preserves_seam(patch,axes,mirrors) else
                      'The band intersects itself between its fixed rims.'
                      if not triangles_clear(patch,deadline) else
                      'The band intersects a face outside the selection.' if not clear(patch) else '')
            if not reason:
                gap = surface_gap(patch,source_fit,deadline)/sqrt(total_area/count)
                tested.update(gap=gap)
                if gap>surface_tolerance.get():
                    reason = 'The band does not cover its source surface.'
            if reason:
                refused(reason)
                continue
            unscored = unscored or Fitted(patch,True,None)
            rating = fill_rating.rated(scoring,patch,outside,request,deadline)
            if scoring is None:
                # A band scored against its source was already checked for folds on it.
                rating = replace(rating,rank=replace(rating.rank,fit=fill_score.Fit(
                    rating.rank.fit.excess,fill_rating.folded(patch,source_fit,deadline))))
            rank = rating.rank
            patch = rating.assessed(patch,'band sector fit',
                terms=candidate_audit.terms(cuts=len(cuts),rows=float(rows)))
        except CalculationLimit:
            limited = True
            break
        except CircleRetry as error:
            # One cut set's failure leaves the others in play.
            refused(str(error))
            continue
        joined.add((place,rows))
        if rank.clean:
            reached = min(reached,rank.cost)
        if best is None and (left:=remaining_seconds(deadline)) is not None:
            deadline = monotonic()+left*fill_refinement.SEARCH_SHARE
        if best is None or rank<best.rank:
            best = RankedFit(rank,Fitted(patch,rank.fit.folded,rating))
        # A fill far from the requested count does not cut short the search for a nearer one.
        if best.rank.clean and best.rank.near_count and (fill_refinement.finished() or fill_refinement.first_only.get()):
            limited = not fill_refinement.first_only.get()
            break
    return Contender(unscored if best is None else best.fitted,limited)
