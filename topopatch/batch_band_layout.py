# SPDX-License-Identifier: CC0-1.0
"""Owned protected-band candidates; native geometry is created only after a trial succeeds."""
from .surface_nearest import nearest_point, polygon_tree
from .patch_intersections import triangles_clear
from .geometry_core import triangles_forward
from collections import Counter
from collections.abc import Callable, Iterable, Iterator, Sequence
from dataclasses import dataclass, field, replace
from functools import cache
from itertools import chain
from time import monotonic
import numpy as np
from math import exp, log
from mathutils import Vector
from mathutils.bvhtree import BVHTree
from mathutils.geometry import normal as polygon_normal
from .geometry_core import area
from .adaptive_topology import Outside, Patch, Point, Transition, evaluate, template
from .batch_data import MeshData, integer_list, placed
from .batch_arrays import Floats, FloatVector
from .batch_regions import Band as SourceBand
from .batch_constraints import Constraints
from .attributes import Donor
from .patch_application import Region
from . import batch_region_input as region_input
from . import batch_boundary as boundary
from . import density_policy, fill_refinement, geometry
from . import batch_band_surface as band_surface
from .surface_field import SurfaceField
from . import batch_trials as trials
from . import batch_diffusion as diffusion
from . import symmetric_regions as symmetry
from . import batch_face_checks, candidate_symmetry, batch_patch, source_repair
from . import batch_band_goal, batch_band_pave, physical_relax
from .symmetry import MIRROR_DISTANCE
from .surface import FitSurface, ProjectionStatus, GoalShape, weighted
from .result_quality import band_exterior
from .development import event
from .analysis_engine import Moved, failure_details, NativeBandStep, NativeBandRelaxation, current_engine
from .fill_score import density_miss


@dataclass
class BandRejections:
    counts: Counter[str] = field(default_factory=Counter[str])
    reasons: geometry.Reason = geometry.Reason(0)

    def add(self,error: geometry.CircleRetry) -> None:
        self.record(str(error))
        self.reasons |= error.reasons

    def record(self, reason: str) -> None:
        self.counts[reason] += 1

    def details(self) -> str:
        lines=[f'{reason.rstrip(".")} ({count} {"trial" if count==1 else "trials"}).'
               for reason,count in sorted(self.counts.items())]
        return '\n'.join(['Rejected band layouts',*lines]) if lines else ''


def band_attempts(rings: Sequence[Sequence[int]],rows: set[int]) -> str:
    sizes=', '.join(str(len(ring)) for ring in rings)
    message=f'{len(rings)} fixed borders ({sizes} edges).'
    if len(rows)==1:
        message+=f' Tried {min(rows)} rows.'
    elif rows:
        message+=f' Tried {len(rows)} row counts from {min(rows)} to {max(rows)}.'
    return message


def point(points: list[Vector], ring: list[int], fraction: float) -> Vector:
    position = (fraction % 1)*len(ring)
    index = int(position)
    weight = position-index
    return points[ring[index]]*(1-weight)+points[ring[(index+1) % len(ring)]]*weight


@dataclass(frozen=True)
class ReflectedSides:
    axis: int
    lower: list[int]
    upper: list[int]


def reflected_sides(boundary: list[Vector], first: list[int], second: list[int],
                    mask: int) -> ReflectedSides:
    if mask not in (1, 2, 4):
        raise geometry.CircleRetry('The band needs a single reflection plane for its seam.')
    axis = mask.bit_length()-1
    def arc(ring: list[int]) -> list[int]:
        fixed = [i for i, v in enumerate(ring) if abs(boundary[v][axis]) <= MIRROR_DISTANCE]
        if len(fixed) != 2:
            raise geometry.CircleRetry('A mirrored band needs two existing vertices on '
                + 'the symmetry plane on each border. Existing border edges are not split.')
        a, b = fixed
        for indices in (ring[a:b+1], ring[b:]+ring[:a+1]):
            if len(indices) > 2 and all(boundary[v][axis] >= -MIRROR_DISTANCE for v in indices):
                return indices
        raise geometry.CircleRetry('The band border crosses the symmetry plane '
                                   + 'more than twice.')
    lower, upper = arc(first), arc(second)
    if ((boundary[lower[0]]-boundary[upper[-1]]).length_squared
            +(boundary[lower[-1]]-boundary[upper[0]]).length_squared
            < (boundary[lower[0]]-boundary[upper[0]]).length_squared
            +(boundary[lower[-1]]-boundary[upper[-1]]).length_squared):
        upper.reverse()
    return ReflectedSides(axis, lower, upper)


def sector_template(a: int,b: int,rows: int,phase: int,closed: bool,deadline: float | None, span_extra: int | None = None
                    ) -> tuple[list[tuple[float,float,float]],list[tuple[int,...]],int]:
    changes = abs(a-b)//2
    sectors = min(max(1,changes),min(a,b) if span_extra is not None else max(1,min(a,b)//3))
    height = max(rows,(changes+sectors-1)//sectors,1)
    uv: list[tuple[float,float,float]] = []
    faces: list[tuple[int,...]] = []
    seams: dict[tuple[int,int],int] = {}
    def station(sector: int) -> tuple[int,int]:
        base = sector*min(a,b)//sectors
        wide = base+2*(sector*changes//sectors)
        return (wide,base) if a>b else (base,wide)
    for sector in range(sectors):
        geometry.check_deadline(deadline,'building annular sectors')
        i,k = station(sector)
        j,l = station(sector+1)
        width,end = j-i,l-k
        step = 2 if end>width else -2
        def wider(n: int) -> int:
            return max(width+step*n,width+step*(n+1))
        edits: list[Transition] = []
        changes_here=abs(width-end)//2
        for n in range(changes_here):
            wide=wider(n)
            span=min(wide,3+(span_extra or 0))
            row=((2*n+1)*height)//(2*changes_here)
            start=(wide-span)//2 if phase==0 else (phase+sector)%(wide-span+1)
            edits.append(Transition(row,step,start,span))
        layout = template(width,height,tuple(edits))
        ids: list[int] = []
        for u,v in layout.uv:
            lo,hi = (i+u*width)/a,(k+u*end)/b
            side = sector+int(u==1)
            join = (side%sectors if closed else side,round(v*height))
            if u in (0.,1.) and join in seams:
                idx = seams[join]
            else:
                idx = len(uv)
                uv.append((lo,hi,v))
                if u in (0.,1.):
                    seams[join] = idx
            ids.append(idx)
        faces.extend(tuple(ids[v] for v in f) for f in layout.faces)
    return uv,faces,height


@dataclass(frozen=True)
class Band:
    first: tuple[Point, ...]
    second: tuple[Point, ...]
    source: Patch
    rows: int
    forward: bool
    winding: tuple[tuple[int, int], ...]
    masks: tuple[int, ...] = ()
    tangents: tuple[Vector,...] = ()
    fields: dict[tuple[tuple[int, ...], tuple[int, ...],bool], SurfaceField] = field(
        default_factory=dict, compare=False, repr=False)

    borders: tuple[tuple[Point,...],...]=()
    collar_count: int=0
    pave_target: float | None=None

    def surface_field(self, lower: list[int], upper: list[int], axis: int | None,
                      deadline: float | None, cut: bool=False) -> SurfaceField:
        key = tuple(lower), tuple(upper),cut
        if key not in self.fields:
            self.fields[key] = band_surface.prepare(self.source, lower, upper, axis, deadline,cut=cut)
        return self.fields[key]

    def plan(self, deadline: float | None, accept: Callable[[Patch],bool],
             failures: BandRejections, *, allow_paving: bool = True) -> Patch | None:
        trials = self.strips(deadline,accept,failures,allow_paving=allow_paving)
        return next((patch for patch in trials if patch is not None),None)

    def strips(self, deadline: float | None, accept: Callable[[Patch],bool],
               failures: BandRejections, *, allow_paving: bool) -> Iterator[Patch | None]:
        """Yield control after the closest correspondence, before searching other strips."""
        points = [Vector(p) for p in self.first+self.second]
        first = list(range(len(self.first)))
        second = list(range(len(self.first), len(points)))
        candidates: list[tuple[float, list[int]]] = []
        upper_forward = next((b == len(first)+(a-len(first)+1)%len(second)
                              for a,b in self.winding if a>=len(first)), None)
        # Faces traverse the two borders in opposite directions.
        for reverse in (() if self.borders else (False,True)):
            if upper_forward is not None and reverse != (upper_forward == self.forward):
                continue
            direction = second[::-1] if reverse else second
            for offset in range(len(direction)):
                geometry.check_deadline(deadline, 'matching protected band borders')
                candidate = direction[offset:]+direction[:offset]
                count = max(len(first), len(candidate))
                distance = (sum((points[a]-points[b]).length_squared
                                for a, b in zip(first, candidate, strict=True))
                            if len(first) == len(candidate) else
                            sum((point(points, first, i/count)-point(points, candidate, i/count))
                                .length_squared for i in range(count)))
                candidates.append((distance, candidate))
        candidates.sort(key=lambda item: item[0])
        tree = polygon_tree(self.source.points, self.source.faces)[0] if self.source.faces else None
        seen: set[tuple[tuple[int,...],tuple[int,...]]] = set()
        ranked=candidates[:8 if len(first)!=len(second) else 1]
        phases=range(4 if len(first)!=len(second) else 2 if tree else 1)
        # Compare rim correspondences before spending more time shifting poles on one strip.
        attempts=((p,row,opened) for p in phases for _,row in ranked
                  for opened in ((False,True) if p and tree and not self.masks else (False,)))
        # Reserve time for a surface paving when correspondence searches are expensive.
        def pavings(tree: BVHTree) -> Iterator[Patch]:
            borders=self.borders or (self.first,self.second)
            target=self.pave_target or self.rows*len(points)/2
            proposals=(batch_band_pave.inset_candidates(borders,target,self.collar_count,self.winding,tree,
                                                        deadline,self.source,failures.record)
                       if self.collar_count else
                       batch_band_pave.candidates(borders,target,self.winding,tree,deadline,
                                                  self.source,failures.record))
            for layout in proposals:
                try:
                    for axis in range(3):
                        if 1<<axis in self.masks:
                            layout=batch_band_pave.mirrored(layout,axis,MIRROR_DISTANCE,deadline)
                            if layout is None:
                                break
                    if layout is None:
                        failures.record('This layout could not match the enabled mirror symmetry.')
                        continue
                    proposal=self.project(layout,None,deadline)
                    if not accept(proposal):
                        raise geometry.CircleRetry('The band would worsen a crossing with an unselected face.')
                    yield proposal
                    return
                except geometry.CircleRetry as error:
                    failures.add(error)

        paved = False
        stop = None
        if allow_paving and tree is not None and deadline is not None and len(first)!=len(second):
            now = monotonic()
            stop = now + .2*(deadline-now)
        if tree is not None and not allow_paving and deadline is not None and not self.masks:
            # Test the closest physical correspondence on both the direct bridge
            # and the traced surface before rotating the join around the rim.
            attempts = iter(sorted(attempts,key=lambda case: not (case[0]<=1 and case[1]==ranked[0][1])))
        for trial,(phase,second,opened) in enumerate(attempts):
            if trial==1:
                yield None
            if trial and not paved and tree is not None and stop is not None and monotonic() >= stop:
                paved = True
                proposal = next(pavings(tree), None)
                if proposal is not None:
                    yield proposal
                    return
            geometry.check_deadline(deadline, 'matching protected band borders')
            sides = None
            if self.masks:
                try:
                    sides = reflected_sides(points, first, second, self.masks[0])
                except geometry.CircleRetry as error:
                    failures.add(error)
                    continue
                key = (phase,*sides.lower), tuple(sides.upper)
                if key in seen:
                    continue
                seen.add(key)
            blends=(False,True) if sides and (len(sides.lower)-len(sides.upper))%2 else (False,)
            for smooth in blends:
                try:
                    if sides is not None:
                        layout, mapping = self.construct_reflected(points,first,sides,phase,smooth,deadline)
                        proposal = self.project(layout,tree,deadline,mapping)
                    else:
                        layout = self.construct(points,first,second,phase,deadline,
                            self.surface_field(first,second,None,deadline,opened) if tree and phase>0 else None)
                        proposal = self.project(layout,tree,deadline)
                    if not accept(proposal):
                        raise geometry.CircleRetry('The band would worsen a crossing with an unselected face.')
                    yield proposal
                    return
                except geometry.CircleRetry as error:
                    failures.add(error)
        if tree is not None and allow_paving and not paved:
            yield from pavings(tree)

    def construct_reflected(self, boundary: list[Vector], first: list[int], sides: ReflectedSides,
                            phase: int, smooth: bool, deadline: float | None) -> tuple[Patch,tuple[int,...]]:
        """Construct an open half-strip and reflect it, sharing both plane seams.

        Both source rims must already contain the two seam endpoints. No source edge
        is split. Count transitions occur in the half-strip, so paired poles and face
        connectivity are guaranteed before surface projection.
        """
        axis, lower, upper = sides.axis, sides.lower, sides.upper
        width, end = len(lower)-1, len(upper)-1
        rim_end = end
        end += abs(width-end)%2
        uv,faces,height = sector_template(width,end,self.rows,phase,False,deadline)
        surface = self.surface_field(lower, upper, axis, deadline) if self.source.faces else None
        points = [p.copy() for p in boundary]
        indices: list[int] = []
        folded_corner = None
        seam: set[int] = set()
        for lo,hi,v in uv:
            u = (1-v)*lo+v*hi
            geometry.check_deadline(deadline, 'constructing mirrored band rows')
            turn = end!=rim_end and u==1 and v==1
            if end!=rim_end:
                along = u*end
                u,v = (1-v)*u+v*min(1.,along/rim_end),v*(1-max(0.,along-rim_end)/(height+1))
            if v == 0:
                index = lower[round(u*width)]
            elif v == 1:
                index = upper[round(u*rim_end)]
            else:
                def arc(rows: list[int]) -> Vector:
                    t = u*(len(rows)-1)
                    i = int(t)
                    return boundary[rows[i]]*(1-(t-i))+boundary[rows[min(i+1,len(rows)-1)]]*(t-i)
                position = (band_surface.sample(surface,u,v,deadline) if surface is not None else
                            arc(lower)*(1-v)+arc(upper)*v)
                if u in (0., 1.):
                    position[axis] = 0.
                index = len(points)
                points.append(position)
            if turn:
                folded_corner = index
            indices.append(index)
            if u in (0., 1.):
                seam.add(index)
        forward = self.forward if lower[1] == (lower[0]+1) % len(first) else not self.forward
        half = [tuple(indices[i] for i in face) for face in faces]
        if not forward:
            half = [tuple(reversed(face)) for face in half]
        mirrored: dict[int,int] = {}
        for start,count,anchor in ((0,len(first),lower[0]),
                                   (len(first),len(boundary)-len(first),upper[0])):
            for i in range(count):
                v=start+i
                partner=start+(2*(anchor-start)-i)%count
                expected=boundary[v].copy()
                expected[axis]=-expected[axis]
                if (expected-boundary[partner]).length>MIRROR_DISTANCE:
                    raise geometry.CircleRetry('The two sides of a fixed border have different vertex spacing across the mirror plane.')
                mirrored[v]=partner
        for i in range(len(boundary), len(points)):
            if i in seam:
                mirrored[i] = i
            else:
                mirrored[i] = len(points)
                mirrored[len(points)] = i
                p = points[i].copy()
                p[axis] = -p[axis]
                points.append(p)
        if folded_corner is not None:
            i = next(i for i,f in enumerate(half) if folded_corner in f)
            q = half[i]
            start = q.index(folded_corner)
            q = q[start:]+q[:start]
            if q[1]==upper[-1]:
                k = 1
            elif q[3]==upper[-1]:
                k = 2
            else:
                raise geometry.CircleRetry('The parity transition does not reach the rim endpoint.')
            neighbor = next(((j,t) for j,f in enumerate(half) for t in range(4)
                             if f[t]==q[k+1] and f[(t+1)%4]==q[k]),None)
            if neighbor is None:
                raise geometry.CircleRetry('The parity transition needs an adjacent quad.')
            j,t = neighbor
            f = half[j]
            hexagon = q[:k+1]+(f[(t+2)%4],f[(t+3)%4])+q[k+1:]
            half[i],half[j] = hexagon[:4],(hexagon[0],*hexagon[3:])
        if folded_corner is not None and smooth:
            neighbors: list[set[int]] = [set() for _ in points]
            for f in half:
                for a,b in zip(f,f[1:]+f[:1]):
                    neighbors[a].add(b)
                    neighbors[b].add(a)
            tree = polygon_tree(self.source.points,self.source.faces)[0] if self.source.faces else None
            for _ in range(30):
                geometry.check_deadline(deadline,'spacing the mirrored strip')
                old = points.copy()
                for v in range(len(boundary),len(points)):
                    if not (adjacent := neighbors[v]):
                        continue
                    pt = (old[v]+sum((old[j] for j in adjacent),Vector())/len(adjacent))*.5
                    if v in seam:
                        pt[axis] = 0.
                    if tree is not None and (near := nearest_point(tree,pt)[0]) is not None:
                        pt = near
                    if v in seam:
                        pt[axis] = 0.
                    points[v] = pt
                    reflected = pt.copy()
                    reflected[axis] = -reflected[axis]
                    points[mirrored[v]] = reflected
        faces = half+[tuple(mirrored[i] for i in candidate_symmetry.reversed_winding(face)) for face in half]
        return Patch(len(boundary), tuple((p.x, p.y, p.z) for p in points), tuple(faces)), tuple(mirrored[i] for i in range(len(points)))

    def construct(self, boundary: list[Vector], first: list[int], second: list[int],
                  phase: int, deadline: float | None, surface: SurfaceField | None = None) -> Patch:
        a,b = len(first),len(second)
        odd = abs(a-b)%2
        uv,raw,_ = sector_template(a,b+odd,self.rows,phase,True,deadline)
        points = boundary.copy()
        ids: list[int] = []
        for lo,hi,v in uv:
            hi = min(1.,hi*(b+odd)/b)
            if v==0:
                idx = first[round(lo*a)%a]
            elif v==1:
                idx = second[round(hi*b)%b]
            else:
                idx = len(points)
                left,right = point(boundary,first,lo),point(boundary,second,hi)
                pt = left*(1-v)+right*v
                if self.tangents:
                    tangents = list(self.tangents)
                    d = right-left
                    da,db = point(tangents,first,lo),point(tangents,second,hi)
                    da = da.normalized()*d.length if da.length_squared>1e-12 else d
                    db = -db.normalized()*d.length if db.length_squared>1e-12 else d
                    pt += v*(1-v)*((1-v)*(da-d)-v*(db-d))
                points.append(band_surface.sample(surface,(1-v)*lo+v*hi,v,deadline) if surface is not None else pt)
            ids.append(idx)
        faces = [tuple(dict.fromkeys(ids[i] for i in (f if self.forward else f[::-1]))) for f in raw]
        return Patch(len(boundary),tuple((p.x,p.y,p.z) for p in points),tuple(faces))

    def project(self, layout: Patch, tree: BVHTree | None, deadline: float | None,
                constructed: tuple[int,...] | None = None) -> Patch:
        points = [Vector(p) for p in layout.points]
        reflected = candidate_symmetry.reflection_maps(layout, self.masks if constructed is None else self.masks[1:], MIRROR_DISTANCE,
                                                       deadline)
        if reflected is None:
            raise geometry.CircleRetry('The band layout does not preserve '
                                       + 'mirrored face connectivity.')
        if constructed is not None:
            reflected = (constructed,*reflected)
        if tree is not None:
            for face in layout.faces:
                if len(face)!=4:
                    continue
                lengths=[(points[a]-points[b]).length for a,b in zip(face,face[1:]+face[:1])]
                shortest=min(lengths)
                if not 0.<shortest<max(lengths)*float(np.finfo(np.float32).eps):
                    continue
                i=lengths.index(shortest)
                a,b=face[i],face[(i+1)%4]
                movable=[v for v in face if v>=layout.boundary]
                if max(a,b)>=layout.boundary or not movable:
                    continue
                # Align one opposite corner across a tiny fixed edge before projection.
                # Its two endpoints must stay distinguishable at float32 precision.
                tangent=(points[b]-points[a])/shortest
                mid=(points[a]+points[b])*.5
                v=min(movable,key=lambda v:abs((points[v]-mid).dot(tangent)))
                points[v]-=tangent*(points[v]-mid).dot(tangent)
        for i in range(layout.boundary, len(points)):
            geometry.check_deadline(deadline, 'projecting the protected band')
            if tree is None:
                continue
            hit, _, _, _ = nearest_point(tree,points[i])
            if hit is None:
                raise geometry.CircleRetry('The new band could not be projected onto its source '
                                           + 'surface.')
            points[i] = hit
        proposed = symmetry.project_correspondence(
            {i: points[i] for i in range(layout.boundary, len(points))},
            tuple((mask, dict(enumerate(mapping))) for mask, mapping in zip(
                self.masks, reflected, strict=True)), lambda i: (*layout.points[i], i))
        points = [proposed.get(i, p) for i, p in enumerate(points)]
        edges: dict[frozenset[int], list[int]] = {}
        for face in layout.faces:
            if len(face) not in (3,4):
                raise geometry.CircleRetry('The band bridge did not preserve quad faces and '
                                            + 'both boundary joins.')
            for a, b in zip(face, face[1:]+face[:1]):
                edges.setdefault(frozenset((a, b)), []).append(a)
        if (any(edges.get(frozenset((a, b))) != [a] for a, b in self.winding)
                or any(len(starts) == 2 and starts[0] == starts[1] for starts in edges.values())):
            raise geometry.CircleRetry('The proposed band could not join every edge with a consistent '
                                       + 'face orientation.')
        if self.borders:
            if sum(len(starts)==1 for starts in edges.values())!=layout.boundary or any(len(v)>2 for v in edges.values()):
                raise geometry.CircleRetry('The proposed band leaves an unintended opening or puts more '
                                           + 'than two faces on a join edge.')
        candidate=Patch(layout.boundary,tuple((p.x,p.y,p.z) for p in points),layout.faces)
        finished=batch_patch.checked(candidate,None,deadline)
        if finished is None and tree is not None and not self.masks:
            finished=repair_folded_quads(candidate,deadline)
        if finished is None:
            raise geometry.CircleRetry('A face in the proposed band failed the shape checks after fitting '
                                       + 'to the surface.')
        validate_surface(finished,deadline)
        return finished


@dataclass(frozen=True)
class Relax:
    layout: Patch
    neighbors: tuple[tuple[int, ...], ...]
    fixed: tuple[int, ...]
    movable: tuple[int, ...]
    scale: float
    maps: tuple[tuple[int, dict[int, int]], ...] = ()

    def plan(self, deadline: float | None, status: ProjectionStatus) -> Patch:
        try:
            result = physical_relax.smooth(self.layout,tuple(mask for mask,_ in self.maps),
                deadline,self.fixed)
        except geometry.CircleRetry as error:
            # The equilibrium solve can still find a valid step on a poor starting surface.
            event('band_smoothing_unavailable', reason=str(error))
        else:
            status.projection_started = True
            return result
        points = [Vector(p) for p in self.layout.points]
        fixed = {i: points[i] for i in self.fixed}
        tolerance = max(self.scale*1e-6, 1e-12)
        context = diffusion.Context()
        context.extend(list(self.layout.points),
                       [(i, list(self.neighbors[i])) for i in self.movable])
        targets = fixed.copy()
        if self.movable:
            targets.update(context.solve_positions(list(self.movable), fixed, tolerance, deadline))
        reach = (max((p-points[i]).length for i, p in targets.items())
                 +self.scale*.05)
        tree, _ = polygon_tree(self.layout.points, self.layout.faces)
        normals = [polygon_normal([points[i] for i in face]) for face in self.layout.faces]
        areas = [trials.area([points[i] for i in face]) for face in self.layout.faces]
        status.spatial_relax = True
        status.projection_started = reach > 0
        for backtrack in range(16):
            fraction = .5**backtrack
            missed = 0
            proposed = {i: points[i]+(targets[i]-points[i])*fraction for i in self.movable}
            for i, point in proposed.items():
                geometry.check_deadline(deadline, 'projecting the relaxed band')
                hit, _, _, distance = nearest_point(tree,point)
                if hit is None or distance is None or reach == 0 or distance > reach:
                    missed += 1
                else:
                    proposed[i] = point+(hit-point)
            proposed = symmetry.project_correspondence(proposed, self.maps,
                                                         lambda i: (*self.layout.points[i], i))
            polygons = [[proposed.get(i, points[i]) for i in face] for face in self.layout.faces]
            failure = next((failure for polygon, normal, area in zip(polygons, normals, areas)
                if (failure := geometry.polygon_failure(polygon, normal, area, deadline))
                is not None), None)
            if failure is not None:
                event('band_step_rejected', fraction=fraction, reason=failure.message)
                continue
            if any(not triangles_forward(polygon, polygon_normal(polygon)) for polygon in polygons):
                event('band_step_rejected', fraction=fraction, reason='The relaxed band folds.')
                continue
            status.missed += missed
            status.relaxation_fraction = min(status.relaxation_fraction, fraction)
            points = [proposed.get(i, p) for i, p in enumerate(points)]
            return Patch(self.layout.boundary, tuple((p.x, p.y, p.z) for p in points),
                         self.layout.faces)
        raise geometry.CircleRetry('Relax Patch found no valid step in 16 smaller trials with both '
            + 'band borders fixed, down to a trial that barely moves. '
            + 'A band face is already invalid'
            + (' or the symmetry projection moves it' if self.maps else '')
            + '.')


def report_steps(steps: Sequence[NativeBandStep]) -> None:
    for fraction,failed in steps:
        event('band_step_rejected',fraction=fraction,reason=failed or 'The relaxed band folds.')


type Surroundings = tuple[Moved,tuple[int,list[int],float] | None,BaseException | None]


def relaxed_band(relaxed: Callable[[], NativeBandRelaxation], status: ProjectionStatus,
                 constraints: Constraints) -> tuple[Region,Surroundings]:
    """Report a band the Rust helper relaxed between its fixed rims, with its surroundings.

    `relaxed` returns the result of the request's one Rust helper call
    (`batch_rebuild.engine_rebuild`) or raises its failure. The second result holds what
    moved in the surroundings, a projection failure and any other refusal of that stage.
    """
    engine = current_engine()
    assert engine is not None
    try:
        completed,moved,failure,refusal = relaxed()
    except TimeoutError as error:
        raise geometry.CalculationLimit('relaxing the selected band') from error
    except engine.ReflectionError as error:
        vertex = failure_details(error).source_reflection_vertex
        if vertex is not None:
            _ = constraints.orbit(vertex)
            raise ValueError('Retained band correspondence disagreed with its source') from error
        raise geometry.CircleRetry(str(error)) from error
    except engine.SolveError as error:
        details = failure_details(error)
        steps = details.band_steps
        if steps is not None:
            report_steps(steps)
            status.spatial_relax = True
            status.projection_started = details.projection_started
        raise boundary.native_refusal(error) from error
    report_steps(completed.steps)
    status.spatial_relax = True
    status.projection_started = completed.started
    status.band_shape_fraction=min(status.band_shape_fraction,completed.shape_fraction)
    status.missed += completed.missed
    status.relaxation_fraction = min(status.relaxation_fraction,completed.fraction)
    return (Region(tuple(completed.rim),tuple(completed.faces),(),(),(),dict(completed.positions())),
            (moved,failure,refusal))


def relax_band(data: MeshData, bands: tuple[SourceBand, ...],
               deadline: float | None,
               status: ProjectionStatus, goal: GoalShape,
               constraints: Constraints | None, initial: dict[int, Vector],
               _surroundings: tuple[int,bool]) -> tuple[Region,Surroundings | None]:
    """Relax a selected annulus between its fixed rims (Python Code Only).

    The Rust helper also relaxes the surroundings (`relaxed_band`); Python Code Only
    relaxes only the annulus and returns `None` for them.
    """
    if constraints is not None and constraints.maps:
        _ = region_input.images(data, tuple((rings[0], faces) for rings, faces in bands),
                                constraints.maps, deadline)
        bands = bands[:1]
    elif len(bands) != 1:
        raise geometry.SeparatePatches('Select one patch at a time. Additional selected patches '
                                  + 'must be matching copies under mesh symmetry.')
    data.index()
    source = data.source
    result: dict[int, tuple[float, float, float]] = {}
    all_faces: set[int] = set()
    all_rims: set[int] = set()
    for rings, faces in bands:
        geometry.check_deadline(deadline, 'relaxing the selected band')
        vertices = {v for f in faces for v in integer_list(data.corners(f))}
        fixed = {v for ring in rings for v in ring}
        boundary.require_visible(data, vertices)
        if constraints is not None and constraints.protected(vertices):
            raise geometry.CircleRetry(boundary.HIDDEN_CONTACT)
        ordered = sorted(vertices)
        indices = {v: i for i, v in enumerate(ordered)}
        movable = tuple(indices[v] for v in ordered if v not in fixed
                        and not data.hidden.item(v) and not data.open_rim.item(v))
        moving = set(movable)
        maps = (() if constraints is None else
                constraints.invariants(tuple(sorted(fixed)), set(faces)))
        points = [initial[v] if v in initial else data.point(v) for v in ordered]
        coordinates: Floats = np.array([(p.x, p.y, p.z) for p in points], dtype=np.float32)
        edges = sorted({e for f in faces for e in integer_list(data.face_edges(f))})
        ends = np.array([[indices[source.edges.item(e, axis)] for axis in range(2)]
                         for e in edges], dtype=np.int32)
        delta: Floats = coordinates[ends[:, 0]]-coordinates[ends[:, 1]]
        squared: FloatVector = np.asarray(np.sum(delta*delta, axis=1), dtype=np.float32)
        lengths: FloatVector = np.sqrt(squared)
        mean: np.float64 = np.mean(lengths, dtype=np.float64)
        spacing = float(mean)
        layout = Patch(0, tuple((p.x, p.y, p.z) for p in points),
            tuple(tuple(indices[v] for v in integer_list(data.corners(f))) for f in sorted(faces)))
        captured = Relax(layout,
            tuple(tuple(indices[n] for n in integer_list(data.neighbors(v)))
                  if indices[v] in moving else () for v in ordered),
            tuple(indices[v] for v in sorted(fixed)), movable, spacing,
            tuple((mask, {indices[v]: indices[other] for v, other in mapping.items()})
                  for mask, mapping in maps))
        completed = captured.plan(deadline, status)
        if goal!='ORIGINAL':
            local=tuple(tuple(indices[v] for v in ring) for ring in rings)
            members=set(faces)
            shape_source=data.updated({v:(p.x,p.y,p.z) for v,p in initial.items()})
            baseline=source_repair.exterior_contacts(shape_source,members,deadline)
            def clear(candidate: Patch) -> bool:
                moved=shape_source.updated({ordered[i]:candidate.points[i] for i in movable})
                return not source_repair.worsened(baseline,source_repair.exterior_contacts(moved,members,deadline))
            completed,fraction=batch_band_goal.shape(completed,local,([points[v] for v in f] for f in layout.faces),
                                                     goal,deadline,clear)
            status.band_shape_fraction=min(status.band_shape_fraction,fraction)
        result.update((ordered[i], completed.points[i]) for i in movable)
        all_faces.update(faces)
        all_rims.update(v for ring in rings for v in ring)
    return Region(tuple(sorted(all_rims)), tuple(sorted(all_faces)), (), (), (), result),None


def repair_folded_quads(layout: Patch,deadline: float | None) -> Patch | None:
    cells=list(layout.faces)
    coords=np.asarray(layout.points,dtype=np.float32)
    offsets=np.asarray([0,*np.cumsum([len(f) for f in cells])],dtype=np.int32)
    invalid=batch_face_checks.failures(coords[[v for f in cells for v in f]],offsets,deadline)
    owners: dict[frozenset[int],set[int]]={}
    for i,face in enumerate(cells):
        for a,b in zip(face,face[1:]+face[:1]):
            owners.setdefault(frozenset((a,b)),set()).add(i)
    for i in invalid:
        geometry.check_deadline(deadline,'repairing folded band faces')
        face=cells[i]
        single=batch_patch.checked(Patch(layout.boundary,layout.points,(face,)),None,deadline)
        if single is not None:
            cells[i]=single.faces[0]
            continue
        if len(face)!=4:
            return None
        for j,a in enumerate(face):
            b=face[(j+1)%4]
            k=next((k for k in owners[frozenset((a,b))] if k!=i),None)
            if k is None:
                continue
            for pair in batch_face_checks.quad_edge_rotations(face,cells[k],j):
                if frozenset((pair[0][0],pair[0][3])) in owners:
                    continue
                valid=batch_patch.checked(Patch(layout.boundary,layout.points,pair),None,deadline)
                if valid is None:
                    continue
                for f in (i,k):
                    for x,y in zip(cells[f],cells[f][1:]+cells[f][:1]):
                        key=frozenset((x,y))
                        owners[key].remove(f)
                        if not owners[key]:
                            del owners[key]
                for f,cycle in zip((i,k),valid.faces,strict=True):
                    cells[f]=cycle
                    for x,y in zip(cycle,cycle[1:]+cycle[:1]):
                        owners.setdefault(frozenset((x,y)),set()).add(f)
                break
            else:
                continue
            break
        else:
            return None
    return Patch(layout.boundary,layout.points,tuple(cells))


def validate_surface(layout: Patch, deadline: float | None) -> None:
    if not triangles_clear(layout, deadline):
        raise geometry.CircleRetry('The band intersects itself between its fixed rims.')


def shape_replacement(data: MeshData, band: SourceBand, layout: Patch, goal: GoalShape, status: ProjectionStatus,
                      deadline: float | None) -> Patch:
    rings,faces=band
    start=0
    local: list[tuple[int,...]]=[]
    for ring in rings:
        local.append(tuple(range(start,start+len(ring))))
        start+=len(ring)
    source=([data.point(v) for v in integer_list(data.corners(f))] for f in sorted(faces))
    rim=tuple(v for r in rings for v in r)
    members=set(faces)
    @cache
    def baseline() -> source_repair.Contacts:
        return source_repair.exterior_contacts(data,members,deadline)
    shaped,fraction=batch_band_goal.shape(layout,tuple(local),
                                 source,goal,deadline,lambda p:source_repair.layout_clear(data,rim,members,p,deadline,baseline))
    status.band_shape_fraction=min(status.band_shape_fraction,fraction)
    return shaped


def require_quad_perimeter(rings: tuple[tuple[int,...],...], allow_tris: bool) -> None:
    edges=sum(map(len,rings))
    if edges%2 and not allow_tris:
        counts = ', '.join(str(len(ring)) for ring in rings)
        raise geometry.PatchProblem(
            f'The fixed borders have {counts} edges ({edges} total). An all-quad fill requires '
            + 'an even total. Enable Allow Tris to permit a triangle. Show Problem Vertices '
            + 'selects the fixed borders.',{vertex for ring in rings for vertex in ring})


def sector_rims(rings: Sequence[Sequence[int]]) -> bool:
    """Two rims uneven enough for sector layouts to compete with the strip."""
    return len(rings)==2 and max(map(len,rings))>3*min(map(len,rings))


type Outcome = tuple[Patch | geometry.CircleRetry | geometry.CalculationLimit | None,bool]
# `band_sectors.contender`, supplied by callers that let sector layouts compete:
# (source, rings, faces, density, scan, seam axes, exterior check, flow, deadline).
type SectorSearch = Callable[[MeshData,Sequence[Sequence[int]],Sequence[int],float,int,tuple[int,...],
                              Callable[[Patch],bool],Outside,float | None],tuple[Patch | None,bool]]


def race(strips: Iterator[Patch | None], sectors: Callable[[],tuple[Patch | None,bool]],
         status: ProjectionStatus) -> list[Outcome]:
    """The strip and sector layouts for one row count, each marked whether it is the
    sector layout (native `band_build::prepare`).

    Try sectors before exhausting the alternative strip placements. Both
    completed fits are scored by the caller, the strip first so it wins a tie. A
    sector failure beside a fitted strip only removes a contender.
    """
    first_only = fill_refinement.first_only.get()
    fitted: Patch | geometry.CircleRetry | geometry.CalculationLimit | None
    try:
        fitted = next(strips,None)
    except (geometry.CalculationLimit,geometry.CircleRetry) as error:
        fitted = error
    other: Patch | geometry.CircleRetry | geometry.CalculationLimit | None
    try:
        other,stopped = sectors()
    except (geometry.CalculationLimit,geometry.CircleRetry) as error:
        other,stopped = error,False
    if fitted is None and not (isinstance(other,Patch) and (first_only or fill_refinement.finished())):
        try:
            fitted = next(strips,None)
        except (geometry.CalculationLimit,geometry.CircleRetry) as error:
            fitted = error
    status.search_limited |= stopped and not first_only
    if (isinstance(fitted,geometry.CalculationLimit)
            or isinstance(other,geometry.CalculationLimit)):
        status.search_limited |= not first_only
    if isinstance(fitted,Patch) and isinstance(other,Patch):
        return [(fitted,False),(other,True)]
    if isinstance(fitted,Patch):
        return [(fitted,False)]
    if isinstance(other,Patch):
        return [(other,True)]
    if isinstance(other,geometry.CircleRetry):
        return [(fitted if isinstance(fitted,BaseException) else other,False)]
    return [(fitted,False)]


def replacement(data: MeshData, rings: tuple[tuple[int, ...], ...], faces: frozenset[int],
                capture: Callable[[tuple[int, ...]], Donor], deadline: float | None,
                status: ProjectionStatus, _goal: GoalShape,
                positions: dict[int, Vector], masks: tuple[int, ...] = (),
                allow_tris: bool = False, copy: tuple[int,Patch] | None = None, *, requested_rows: int | None = None,
                density: float | None = None, sectors: SectorSearch | None = None,
                alternate_rows: bool = True, widen: bool = True) -> Region:
    """Plan protected-island replacement and its complete removal/attribute footprint.

    `density` overrides the face-count factor the status requests (a material domain's
    share of the patch's density). As in native `band_build::prepare`, `sectors`
    (native `allow_sectors`) lets the sector layouts compete with the strip on uneven
    rims at the first row count, `alternate_rows`
    lets a requested row count fall back to the nearest count that fits, and `widen`
    extends a strip search past the nominal rows when none of those fit."""
    if density is None:
        density = (status.density_search_target(status.density_factor)
                   if status.density_factor is not None
                   else 1./max(1,status.coarse_spacing) if not status.coarse_auto else 1.)
    require_quad_perimeter(rings,allow_tris)
    geometry.check_deadline(deadline, 'preparing the protected band')
    data.index()
    rim = tuple(v for ring in rings for v in ring)
    rows = {v: i for i, v in enumerate(rim)}
    facts = boundary.Facts.capture(data,set(faces)) if faces else boundary.Facts(set(),set(),set())
    available = facts.boundary if faces else set(range(len(data.source.edges)))
    barriers = {e for ring in rings for e in boundary.ring_edges(data, list(ring), available)}
    adjacent = set(faces) if faces else {f for e in barriers for f in integer_list(data.edge_faces.at(e))}
    directed = [(v, polygon[(i+1) % len(polygon)], edges[i])
        for f in sorted(adjacent)
        for polygon, edges in [(integer_list(data.corners(f)), integer_list(data.face_edges(f)))]
        for i, v in enumerate(polygon)]
    tangents: list[Vector] = []
    if not faces and adjacent:
        tangents = [Vector() for _ in rim]
        for f in adjacent:
            cycle = integer_list(data.corners(f))
            center = sum((placed(data,v,positions) for v in cycle),Vector())/len(cycle)
            for a,b,e in zip(cycle,cycle[1:]+cycle[:1],integer_list(data.face_edges(f)),strict=True):
                if e in barriers:
                    left,right = placed(data,a,positions),placed(data,b,positions)
                    along = (left-right).normalized()
                    d = (left+right)*.5-center
                    direction = (d-along*d.dot(along)).normalized()
                    tangents[rows[a]] += direction
                    tangents[rows[b]] += direction
    if not faces:
        directed = [(b,a,e) for a,b,e in directed]
    forward = next((b==rings[0][(rings[0].index(a)+1)%len(rings[0])]
                    for a,b,e in directed if e in barriers and a in rings[0]),True)
    winding = tuple((rows[a], rows[b]) for a, b, e in directed if e in barriers)
    donor = capture(tuple(sorted(adjacent)))
    result = Region(rim, tuple(sorted(faces)), tuple(sorted(facts.edges-barriers)),
        tuple(sorted(facts.vertices-set(rim))),
        tuple((e, len(data.edge_faces.at(e)) + int(not faces)) for e in sorted(barriers)), {}, donor=donor)
    try:
        if positions:
            donor.reposition(sorted(facts.vertices), positions)
        # Keep both fixed borders as the source prefix so field construction can
        # follow vertex identity even where several vertices occupy the same area.
        source_rows = rim + tuple(sorted(facts.vertices-set(rim)))
        local = {v:i for i,v in enumerate(source_rows)}
        original = Patch(len(rim), tuple((p.x,p.y,p.z) for v in source_rows
            for p in (placed(data,v,positions),)), tuple(tuple(local[v] for v in
            integer_list(data.corners(f))) for f in sorted(faces)))
        def points(ring: tuple[int, ...]) -> tuple[Point, ...]:
            return tuple((p.x, p.y, p.z) for v in ring
                         for p in (placed(data, v, positions),))
        borders=tuple(points(r) for r in rings)
        first,second=borders[0],tuple(v for border in borders[1:] for v in border)
        if faces:
            rows = 2*len(faces)/len(rim)
        else:
            original = Patch(0,(),())
            lower,upper = [Vector(p) for p in first],[Vector(p) for p in second]
            perimeter = sum((a-b).length for a,b in zip(lower,lower[1:]+lower[:1]))
            rows = sum(min((a-b).length for b in upper) for a in lower)/max(perimeter,1e-20)
        captured = Band(first,second,original,max(1,min(65536//len(rim),round(rows*density))),
                        forward,winding,masks,tuple(tangents),borders=borders if len(borders)>2 else (),
                        collar_count=(requested_rows-1) if requested_rows and len(borders)>2 else 0,
                        pave_target=len(faces)*density if len(borders)>2 and requested_rows else None)
        if copy is None:
            best = (float('inf'),float('inf'))
            target = len(faces)*density if faces else captured.rows*len(rim)/2
            failures = BandRejections()
            tried_rows: set[int] = set()
            longest = 0.
            source = data.updated({v:(p.x,p.y,p.z) for v,p in positions.items()}) if positions else data
            members = set(faces)
            @cache
            def baseline() -> source_repair.Contacts:
                return source_repair.exterior_contacts(source,members,deadline)
            def accept(layout: Patch, stop: float | None) -> bool:
                if status.seam_axes and not candidate_symmetry.preserves_seam(layout,status.seam_axes):
                    raise geometry.CircleRetry('A generated band face crosses a protected mirror plane.',
                                               reasons=geometry.Reason.SEAM_CROSSING)
                return source_repair.layout_clear(source,rim,members,layout,stop,baseline)
            scan = status.density_scan
            extra = (range(captured.rows-2,0,-1) if scan<0 else
                     range(captured.rows+2,131072//len(rim)+1) if scan>0 else range(0))
            h0=captured.rows
            levels=list(dict.fromkeys((h0,h0-1,h0+1)))
            physical=status.inset_density and not scan
            if captured.borders or physical:
                levels=list(dict.fromkeys((h0,(3*h0+1)//2,max(1,h0//2),2*h0,h0+1,h0-1,1)))
            target_area=sum(area([Vector(original.points[v]) for v in f]) for f in original.faces)/target if physical else 0.
            flow_context = band_exterior(source,tuple(map(tuple,rings)),members,deadline) if members else Outside({},(),())
            alternate = alternate_rows and requested_rows is not None and len(borders)==2
            strips = (status.inset_density and len(rings)==2 and requested_rows is None
                      and bool(members) and not baseline())
            nominal_trials = 0
            wider_trials: int | None = None
            if strips:
                maximum = 131072//len(rim)
                nominal = [h for h in levels if 1<=h<=maximum] if not scan else []
                nominal_trials = len(nominal)
                lower = range(h0,0,-1) if scan<=0 else range(0)
                levels = list(dict.fromkeys(chain(nominal,lower)))
                if scan>0 or not scan and widen:
                    if not scan:
                        wider_trials = len(levels)
                    seen = set(levels)
                    levels.extend(h for h in range(h0,maximum+1) if h not in seen)
                extra = range(0)
            neighbor_fitted = False
            sector_search = (None if not strips or masks or not sector_rims(rings) else sectors)
            scoring = FitSurface.capture(source,members) if members else None
            def band_score(proposal: Patch) -> tuple[tuple[float,float],Patch]:
                count = len(proposal.faces)
                miss = density_miss(count,target) if status.inset_density else 0.
                spread = 0.
                if target_area and status.inset_density and not scan:
                    total = signed = spread = 0.
                    for f in proposal.faces:
                        a = area([Vector(proposal.points[v]) for v in f])
                        if a>0.:
                            delta = log(target_area/a)
                            total += a
                            signed += a*delta
                            spread += a*abs(delta)
                    if total>0.:
                        miss = density_miss(exp(signed/total),1.)
                        spread /= total
                cost,rated=weighted(scoring,proposal,evaluate(proposal,flow_context),deadline,
                                    'band',target,miss,.25*spread)
                return (miss,cost),rated
            trials: Iterable[int]
            if requested_rows is None:
                trials = chain(levels,extra)
            elif alternate:
                maximum = 131072//len(rim)
                trials = chain((requested_rows,),
                    (value for distance in range(1,maximum+1)
                     for value in (requested_rows-distance,requested_rows+distance)
                     if 1<=value<=maximum))
            else:
                trials = (requested_rows,)
            interrupted = None
            for trial,h in enumerate(trials):
                if trial>=(len(levels) if wider_trials is None else wider_trials) and result.layout is not None:
                    break
                if strips and result.layout is not None and (fill_refinement.first_only.get()
                        or neighbor_fitted and fill_refinement.finished()):
                    status.search_limited |= not fill_refinement.first_only.get()
                    break
                now = monotonic()
                if result.layout is not None and deadline is not None and deadline-now<2*longest:
                    status.search_limited = True
                    break
                if h<=0 or h*len(rim)>131072:
                    continue
                tried_rows.add(h)
                attempt = (deadline-longest/2 if deadline is not None and result.layout is not None
                           else deadline)
                # On a Density walk give nearby row counts a chance before exhausting
                # every correspondence on one count. Fields are shared across counts.
                if strips and attempt is not None and trial+1 < len(levels):
                    attempt = now + (attempt-now)/min(3,len(levels)-trial)
                band = replace(captured,rows=h)
                allow_paving = not strips and (requested_rows is None or bool(captured.borders))
                def admit(layout: Patch) -> bool:
                    return accept(layout,attempt)
                outcomes: list[Outcome]
                if sector_search is not None and trial==0:
                    # Strips need a count target on a non-empty source, which builds the flow.
                    outside,search = flow_context,sector_search
                    placements = band.strips(attempt,admit,failures,allow_paving=allow_paving)
                    # The sector search serves every row count. It is never
                    # retried in the later strip attempts.
                    outcomes = race(placements,lambda: search(
                        source,rings,sorted(faces),density,scan,status.seam_axes,
                        lambda layout: accept(layout,deadline),outside,deadline),status)
                else:
                    try:
                        outcomes = [(band.plan(attempt,admit,failures,allow_paving=allow_paving),False)]
                    except (geometry.CalculationLimit,geometry.CircleRetry) as error:
                        outcomes = [(error,False)]
                stop = False
                for proposal,from_sectors in outcomes:
                    if isinstance(proposal,geometry.CalculationLimit):
                        if (strips and attempt is not None and deadline is not None
                                and attempt<deadline and monotonic()<deadline and trial+1<len(levels)):
                            interrupted = proposal
                            status.search_limited = True
                            continue
                        if result.layout is None:
                            proposal.diagnostic='\n'.join(filter(None,(proposal.diagnostic,
                                band_attempts(rings,tried_rows),failures.details())))
                            raise proposal
                        status.search_limited = True
                        stop = True
                        break
                    if isinstance(proposal,geometry.CircleRetry) and alternate:
                        failures.add(proposal)
                        continue
                    if isinstance(proposal,BaseException):
                        raise proposal
                    if proposal is None:
                        continue
                    count = len(proposal.faces)
                    if scan and density_policy.distance(count/len(faces),density,scan) is None:
                        failures.record('The fitted density was outside the requested direction.')
                        continue
                    neighbor_fitted |= from_sectors or trial>=nominal_trials
                    if alternate:
                        status.fitted_loops = h-1
                        result.layout = proposal
                        stop = True
                        break
                    score,proposal = band_score(proposal)
                    if score<best:
                        best,result.layout = score,proposal
                if stop:
                    break
                longest=max(longest,monotonic()-now)
            if result.layout is None:
                if interrupted is not None:
                    interrupted.diagnostic = band_attempts(rings,tried_rows)
                    raise interrupted
                raise geometry.CircleRetry(f'Topopatch found no fill that joins all {band_attempts(rings,tried_rows)}',
                                           failures.details(),reasons=failures.reasons)
        else:
            mask,layout = copy
            flipped = [tuple(-x if mask & (1<<i) else x for i,x in enumerate(p)) for p in layout.points]
            if any((Vector(p)-Vector(q)).length>MIRROR_DISTANCE for p,q in zip(flipped,first+second)):
                raise geometry.CircleRetry('Reflected band rims do not coincide.')
            fit = Patch.from_geometry(len(rim),[*first,*second,*flipped[len(rim):]],
                [candidate_symmetry.reversed_winding(f) if mask.bit_count()%2 else f for f in layout.faces])
            result.layout = captured.project(fit,None,deadline)
        return result
    except BaseException:
        result.free()
        raise
