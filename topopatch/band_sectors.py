# SPDX-License-Identifier: CC0-1.0
"""Divide an uneven annular surface into disks using temporary curves on the source
(Python Code Only), a port of native `band_sectors.rs`.

Candidate cut sets join stations on the two rims through a subdivided copy of the
source. Each set divides the band into disks on a temporary guide mesh, the disks are
filled as material domains with Inset Grid, and the joined layouts are ranked by density
distance, corner condition and the flow they carry from the retained exterior.

Native fits the cut sets concurrently; here they run in input order. A set is skipped
once its grade bound exceeds the best grade reached, which cannot change the winner, so
only a timeout can make the two settings differ.
"""
from collections import deque
from collections.abc import Callable, Sequence
from heapq import heapify, heappop, heappush, heapreplace
from math import floor, inf, isfinite, isnan, log10, sqrt
from types import MappingProxyType
from typing import override
import numpy as np
from mathutils import Vector
from mathutils.bvhtree import BVHTree
from .surface_nearest import nearest_point
from . import fill_refinement, material_contest, mesh_snapshot
from .adaptive_topology import Outside, Patch, evaluate
from .batch_arrays import frozen, integer_list
from .batch_construction import require_grid_parity
from .batch_data import MeshData
from .batch_face_checks import quad_edge_rotations, valid_polygon
from .batch_surface_rows import manual_inset, retarget_cap
from .candidate_symmetry import preserves_seam
from .density_policy import distance as density_distance
from .geometry_core import CalculationLimit, CircleRetry, area, check_deadline, triangle_indices
from .patch_intersections import triangles_clear
from .surface import covers, triangle_source

type Edge = tuple[int,int]
type Routes = list[list[int]]
# The cut counts that compete: each cut set splits the band into that many disks.
CUT_COUNTS = (3,2)


def edge(a: int, b: int) -> Edge:
    return (a,b) if a<b else (b,a)


def edges(face: Sequence[int]) -> list[Edge]:
    return [edge(a,face[(i+1)%len(face)]) for i,a in enumerate(face)]


def plain_sum(values: Sequence[float]) -> float:
    """Sum in order without compensation, as native `Iterator::sum` does."""
    total = 0.
    for value in values:
        total += value
    return total


def round_away(value: float) -> float:
    """Round half away from zero (native `f64::round`)."""
    lower = floor(value)
    return lower+1 if value-lower>=.5 else lower


def arc_lengths(points: Sequence[Vector], rows: Sequence[int]) -> list[float]:
    result = [0.]
    distance = 0.
    for a,b in zip(rows,rows[1:]):
        distance += (points[a]-points[b]).length
        result.append(distance)
    return result


def closest_station(stations: Sequence[float], target: float, cyclic: bool) -> int:
    def miss(station: float) -> float:
        gap = abs(target-station)
        return min(gap,1.-gap) if cyclic else gap
    return min(range(len(stations)),key=lambda i: miss(stations[i]))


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
        MappingProxyType(flags),(),(),frozen(corner_edges)))


def even_borders(points: list[Vector], cells: list[tuple[list[int],int]]) -> bool:
    """Give every piece an even border by splitting one shared edge between two odd pieces."""
    owners: dict[Edge,list[int]] = {}
    for i,(face,_) in enumerate(cells):
        for e in edges(face):
            owners.setdefault(e,[]).append(i)
    pieces = max((slot+1 for _,slot in cells),default=0)
    parity = [False]*pieces
    for pair in owners.values():
        if len(pair)==1:
            parity[cells[pair[0]][1]] ^= True
        elif len(pair)==2:
            i,j = pair
            if cells[i][1]!=cells[j][1]:
                parity[cells[i][1]] ^= True
                parity[cells[j][1]] ^= True
        else:
            return False
    if not any(parity):
        return True
    joints = [(e,rows) for e,rows in owners.items() if len(rows)==2
              and cells[rows[0]][1]!=cells[rows[1]][1]
              and parity[cells[rows[0]][1]] and parity[cells[rows[1]][1]]]
    if not joints:
        return False
    (a,b),rows = max(joints,key=lambda item: ((points[item[0][0]]-points[item[0][1]]).length,item[0]))
    v = len(points)
    points.append((points[a]+points[b])*.5)
    for i in rows:
        row = cells[i][0]
        j = edges(row).index((a,b))
        row.insert(j+1,v)
    return True


class SectorSurface:
    """The band's source faces split into triangles with midpoints on every inner edge."""

    def __init__(self, data: MeshData, rings: Sequence[Sequence[int]], faces: Sequence[int],
                 deadline: float | None) -> None:
        rim = [v for ring in rings for v in ring]
        rim_set = set(rim)
        interior = sorted({v for f in faces for v in integer_list(data.corners(f))}-rim_set)
        vertices = rim+interior
        lookup = {v:i for i,v in enumerate(vertices)}
        points = [data.point(v).copy() for v in vertices]
        self.original_count: int = len(points)
        self.original: list[list[int]] = [[lookup[v] for v in integer_list(data.corners(f))]
                                          for f in faces]
        self.rims: tuple[list[int],list[int]] = (list(range(len(rings[0]))),
                                                 list(range(len(rings[0]),len(rim_set))))
        border = {e for r in self.rims for e in edges(r)}
        triangles: list[tuple[int,int,int]] = []
        parents: list[int] = []
        midpoints: dict[Edge,int] = {}
        def middle(a: int, b: int) -> int | None:
            key = edge(a,b)
            if key in border:
                return None
            if key not in midpoints:
                midpoints[key] = len(points)
                points.append((points[key[0]]+points[key[1]])*.5)
            return midpoints[key]
        for f,face in enumerate(self.original):
            check_deadline(deadline,'dividing the band surface')
            for tri in triangle_indices([points[v] for v in face]):
                t = [face[i] for i in tri]
                mids = [middle(t[i],t[(i+1)%3]) for i in range(3)]
                before = len(triangles)
                if None in mids:
                    first = mids.index(None)
                    t = t[first:]+t[:first]
                    mids = mids[first:]+mids[:first]
                    a,b,c = t
                    n,o = mids[1],mids[2]
                    if n is not None and o is not None:
                        triangles.extend(((a,b,n),(a,n,o),(o,n,c)))
                    elif n is not None:
                        triangles.extend(((a,b,n),(a,n,c)))
                    elif o is not None:
                        triangles.extend(((a,b,o),(o,b,c)))
                    else:
                        triangles.append((a,b,c))
                else:
                    a,b,c = t
                    m,n,o = mids
                    assert m is not None and n is not None and o is not None
                    triangles.extend(((a,m,o),(m,b,n),(o,n,c),(m,n,o)))
                parents.extend([f]*(len(triangles)-before))
        owners: dict[Edge,int] = {}
        face_neighbors: list[list[tuple[Edge,int]]] = [[] for _ in triangles]
        neighbors: list[list[tuple[int,float]]] = [[] for _ in points]
        for f,triangle in enumerate(triangles):
            check_deadline(deadline,'dividing the band surface')
            for e in edges(triangle):
                g = owners.get(e)
                owners[e] = f
                if g is not None:
                    face_neighbors[f].append((e,g))
                    face_neighbors[g].append((e,f))
                else:
                    a,b = e
                    d = (points[a]-points[b]).length
                    neighbors[a].append((b,d))
                    neighbors[b].append((a,d))
        def span(k: int) -> float:
            # The axis extents subtract in float32, as native does.
            values = [float(p[k]) for p in points]
            return float(np.float32(max(values))-np.float32(min(values)))
        spans = [span(k) for k in range(3)]
        self.normal_axis: int = min(range(3),key=lambda k: spans[k])
        self.points: list[Vector] = points
        self.triangles: list[tuple[int,int,int]] = triangles
        self.parents: list[int] = parents
        self.midpoints: dict[Edge,int] = midpoints
        self.face_neighbors: list[list[tuple[Edge,int]]] = face_neighbors
        self.neighbors: list[list[tuple[int,float]]] = neighbors

    def path(self, start: int, end: int, deadline: float | None) -> list[int]:
        """The cheapest route through midpoints, kept near the plane through both ends."""
        axis = Vector((0.,0.,0.))
        axis[self.normal_axis] = 1.
        span = self.points[end]-self.points[start]
        normal = span.cross(axis)
        denom = max(normal.length*span.length*.15,1e-16)
        origin = self.points[start]
        proximity = [abs((p-origin).dot(normal))/denom for p in self.points]
        previous = [-1]*len(self.points)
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
            for w,step in self.neighbors[v]:
                # The original interior rows serve only as samples of the surface.
                if w!=end and w<self.original_count:
                    continue
                cost = distance+step*(1.+4.*(proximity[v]+proximity[w]))
                if cost<distances[w]:
                    distances[w] = cost
                    previous[w] = v
                    heappush(frontier,(cost,w))
        return []

    def label(self, routes: Routes, deadline: float | None) -> list[int] | None:
        joins = {edge(a,b) for path in routes for a,b in zip(path,path[1:])}
        slots = [-1]*len(self.triangles)
        slot = 0
        for first in range(len(slots)):
            if slots[first]!=-1:
                continue
            if slot==len(routes):
                return None
            slots[first] = slot
            pending = deque((first,))
            while pending:
                check_deadline(deadline,'dividing the band surface')
                f = pending.popleft()
                for e,g in self.face_neighbors[f]:
                    if slots[g]==-1 and e not in joins:
                        slots[g] = slot
                        pending.append(g)
            slot += 1
        return slots if slot==len(routes) else None

    def guide(self, routes: Routes, width: float, deadline: float | None
              ) -> tuple[MeshData,list[int]] | None:
        """A guide mesh of the source divided along `routes`, with each face's piece."""
        slots = self.label(routes,deadline)
        if slots is None:
            return None
        labels: list[int | None] = [None]*len(self.original)
        divides = [False]*len(self.original)
        for parent,slot in zip(self.parents,slots,strict=True):
            old = labels[parent]
            divides[parent] |= old is not None and old!=slot
            labels[parent] = slot
        cells: list[tuple[list[int],int]] = [
            (list(face),slot) for face,parent,slot in zip(self.triangles,self.parents,slots,strict=True)
            if divides[parent]]
        used = {v for face,_ in cells for v in face}
        for i,face in enumerate(self.original):
            if divides[i]:
                continue
            row: list[int] = []
            for k,a in enumerate(face):
                row.append(a)
                mid = self.midpoints.get(edge(a,face[(k+1)%len(face)]))
                if mid is not None and mid in used:
                    row.append(mid)
            label = labels[i]
            assert label is not None
            cells.append((row,label))
        points = list(self.points)
        merge: dict[int,int] = {}
        # Points added along a route edge, in order from its first to its second vertex.
        added: dict[Edge,list[int]] = {}
        for route in routes:
            arc = arc_lengths(self.points,route)
            extent = arc[-1]
            ratio = extent/width
            if isnan(ratio):
                wanted = 3
            elif not isfinite(ratio) or ratio>65536:
                return None
            else:
                wanted = max(int(round_away(ratio)),3)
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
        retained: list[tuple[list[int],int]] = []
        for row,slot in cells:
            mapped = list(dict.fromkeys(merge.get(v,v) for v in row))
            if added:
                split: list[int] = []
                for i,v in enumerate(mapped):
                    split.append(v)
                    w = mapped[(i+1)%len(mapped)]
                    if (v,w) in added:
                        split.extend(added[v,w])
                    elif (w,v) in added:
                        split.extend(reversed(added[w,v]))
                mapped = split
            if len(mapped)>=3:
                retained.append((mapped,slot))
        if not even_borders(points,retained):
            return None
        return guide_mesh(points,[row for row,_ in retained]),[slot for _,slot in retained]

    def routes(self, counts: Sequence[int], deadline: float | None) -> list[Routes]:
        """The sampled cut sets for each count in `counts`, in that order."""
        joins = [self.joins(cuts) for cuts in counts]
        pairs = sorted({end for found in joins for _,ends in found for end in ends})
        paths: dict[Edge,tuple[list[int],float]] = {}
        for a,b in pairs:
            path = self.path(a,b,deadline)
            paths[a,b] = path,plain_sum([(self.points[u]-self.points[w]).length
                                         for u,w in zip(path,path[1:])])
        return [routes for found in joins for routes in self.sampled(found,paths)]

    def joins(self, cuts: int) -> list[tuple[float,tuple[Edge,...]]]:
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
        ranked = sorted((plain_sum([(self.points[a]-self.points[b]).length for a,b in ends]),ends)
                        for ends in found)
        return ranked[:900]

    @staticmethod
    def sampled(joins: list[tuple[float,tuple[Edge,...]]],
                paths: dict[Edge,tuple[list[int],float]]) -> list[Routes]:
        """About 42 cut sets sampled evenly from `joins` ranked by their paths' lengths."""
        routes: list[tuple[float,tuple[tuple[int,...],...],tuple[Edge,...]]] = []
        for _,ends in joins:
            records = [paths[end] for end in ends]
            vertices = [v for path,_ in records for v in path]
            if any(not path for path,_ in records) or len(set(vertices))!=len(vertices):
                continue
            lengths = [length for _,length in records]
            score = plain_sum(lengths)+.35*max(0.,*lengths)
            routes.append((score,tuple(tuple(path) for path,_ in records),ends))
        routes.sort(key=lambda item: item[:2])
        step = max(len(routes)//42,1)
        return [[list(paths[end][0]) for end in ends] for _,_,ends in routes[::step]]


def condition(points: Sequence[Vector], face: Sequence[int]) -> float:
    worst = 1.
    for i,v in enumerate(face):
        p = points[v]
        a = points[face[i-1]]-p
        b = points[face[(i+1)%len(face)]]-p
        worst = max(worst,(a.dot(a)+b.dot(b))/max(2.*a.cross(b).length,1e-30))
    return worst


def improve_corners(rim: int, points: list[Vector], faces: list[tuple[int,...]], source: BVHTree,
                    deadline: float | None) -> None:
    """Rotate shared edges, then move interior vertices, to open the worst corners."""
    def valid(face: Sequence[int]) -> bool:
        return valid_polygon([points[v] for v in face])
    order = [(defect,i) for i,f in enumerate(faces) if (defect:=condition(points,f))>100.]
    order.sort(key=lambda row: -row[0])
    for _,i in order:
        check_deadline(deadline,'opening narrow band corners')
        face = faces[i]
        grade = condition(points,face)
        best: tuple[int,tuple[int,...],tuple[int,...]] | None = None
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
                    best = j,u,v
        if best is not None:
            j,u,v = best
            faces[i] = u
            faces[j] = v
    for _ in range(6):
        check_deadline(deadline,'opening narrow band corners')
        worst: tuple[float,int] | None = None
        for i,f in enumerate(faces):
            q = condition(points,f)
            if q>100. and (worst is None or q>=worst[0]):
                worst = q,i
        if worst is None:
            break
        grade,index = worst
        moved: tuple[int,Vector] | None = None
        for v in [v for v in faces[index] if v>=rim]:
            touched = [f for f in faces if v in f]
            adjacent = sorted({b if a==v else a for f in touched for a,b in edges(f) if v in (a,b)})
            original = points[v]
            center = sum((points[w] for w in adjacent),Vector())*(1./len(adjacent))
            targets = [center,*((points[w]+center)*.5 for w in adjacent)]
            for target in targets:
                for move_by in (.7,.35,.15):
                    position = original+(target-original)*move_by
                    hit = nearest_point(source,position)[0]
                    points[v] = position if hit is None else hit
                    cost = max(1.,*(condition(points,f) for f in touched))
                    if cost<grade and all(valid(f) for f in touched):
                        grade = cost
                        moved = v,points[v]
            points[v] = original
        if moved is None:
            break
        points[moved[0]] = moved[1]


class GuideFit(material_contest.Fit):
    """Fit the guide mesh's disks as native `material_fit` does for an Inset mode: the
    inset rows alone, with no attribute capture or relaxation."""

    @override
    def domain(self, data: MeshData, border: tuple[int,...], members: set[int],
               masks: tuple[int,...], selected: set[int] | None,
               options: material_contest.Options,
               deadline: float | None) -> tuple[Patch,int | None,bool]:
        if options.mode not in ('GRID','CONCENTRIC','CONCENTRIC_GRID'):
            raise ValueError(f'Sector guides fit only Inset domains, not {options.mode}')
        grid = options.mode!='CONCENTRIC'
        loops = 0 if options.mode=='GRID' else options.loops
        if grid:
            require_grid_parity(len(border),options.allow_tris)
        layout,_ = manual_inset(data,border,members,grid,-1 if loops is None else loops,masks,
                                options.axes,options.relax,deadline,options.allow_tris,sector=True)
        if options.mode=='CONCENTRIC_GRID' and loops==0 and options.density is not None:
            layout = retarget_cap(data,border,members,layout,options.trial_factor*len(members),
                                  masks,options.axes,options.relax,deadline)
        return layout,(0 if options.mode=='GRID' else None),False

    @override
    def band(self, data: MeshData, loops: list[list[int]], members: set[int],
             fixed: tuple[int,...], options: material_contest.Options, rows: int | None,
             deadline: float | None) -> Patch:
        # Every cut joins both rims, so each piece of the guide is a disk.
        raise CircleRetry('A band sector is not bounded by a single loop.')


def contender(data: MeshData, rings: Sequence[Sequence[int]], faces: Sequence[int], density: float,
              scan: int, axes: tuple[int,...], clear: Callable[[Patch],bool], outside: Outside,
              deadline: float | None) -> tuple[Patch | None,bool]:
    """The best sector layout of the band and whether its search was cut short.

    `faces` are the band's source faces in increasing order; `clear` checks a layout
    against the retained exterior, and `outside` carries the flows the layout must meet.
    """
    # The sector surface numbers each rim separately, so the rims cannot share a vertex.
    if len({v for ring in rings for v in ring})!=sum(map(len,rings)):
        return None,False
    surface = SectorSurface(data,rings,faces,deadline)
    routes = surface.routes(CUT_COUNTS,deadline)
    total_area = plain_sum([float(np.float32(area([data.point(v) for v in integer_list(data.corners(f))])))
                            for f in faces])
    width = sqrt(total_area/(len(faces)*density))
    source_fit = triangle_source(data,faces,sorted({v for f in faces for v in integer_list(data.corners(f))}))
    limited = False
    # The least grade any set has reached. A set whose grade must exceed it cannot be
    # chosen, so its remaining checks are skipped.
    reached = inf
    best: tuple[float,Patch] | None = None
    for cuts in routes:
        try:
            check_deadline(deadline,'fitting band sectors')
            guide = surface.guide(cuts,width*1.25,deadline)
            if guide is None:
                continue
            mesh,slots = guide
            try:
                layout,_,stopped = material_contest.fit_band_materials(
                    mesh,surface.rims,range(len(slots)),slots,GuideFit(),'CONCENTRIC_GRID',None,
                    density,False,False,(),(),(),deadline)
            except CircleRetry:
                continue
            limited |= stopped
            distance = density_distance(len(layout.faces)/len(faces),density,scan)
            # The grade's other terms are a condition of at least 1 and a nonnegative path.
            if distance is None or .25*distance>reached:
                continue
            points = [Vector(p) for p in layout.points]
            cells = [tuple(f) for f in layout.faces]
            improve_corners(layout.boundary,points,cells,source_fit.tree,deadline)
            c = max(1.,*(condition(points,f) for f in cells))
            if c>125. or .25*distance+log10(c)*.1>reached:
                continue
            patch = Patch(layout.boundary,tuple((p.x,p.y,p.z) for p in points),tuple(cells))
            if (not preserves_seam(patch,axes) or not triangles_clear(patch,deadline)
                    or not clear(patch) or not covers(patch,total_area,source_fit,deadline)):
                continue
            flow = evaluate(patch,outside)
            grade = .25*distance+log10(c)*.1+flow.path_cost+2.*flow.poles/len(patch.points)
        except CalculationLimit:
            limited = True
            break
        reached = min(reached,grade)
        if best is None or grade<best[0]:
            best = grade,patch
        if fill_refinement.finished() or fill_refinement.first_only.get():
            limited = not fill_refinement.first_only.get()
            break
    return (None if best is None else best[1]),limited
