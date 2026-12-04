"""Owned protected-band candidates; native geometry is created only after a trial succeeds."""
from .patch_intersections import triangles_clear
from .geometry_core import triangles_forward
from collections.abc import Sequence, Callable
from dataclasses import dataclass, field, replace
from functools import cache
from itertools import chain
from math import log
from time import monotonic
import numpy as np
from mathutils import Vector
from mathutils.bvhtree import BVHTree
from mathutils.geometry import normal as polygon_normal
from .geometry_core import remaining_seconds
from .adaptive_topology import Patch, Point, Transition, template
from .batch_data import MeshData, integer_list, placed
from .batch_arrays import Floats, FloatVector
from .batch_regions import Band as SourceBand
from .batch_constraints import Constraints
from .attributes import Donor
from .patch_application import Region
from . import batch_region_input as region_input
from . import batch_boundary as boundary
from . import batch_band_rows, density_policy, geometry
from . import batch_band_surface as band_surface
from . import batch_trials as trials
from . import batch_diffusion as diffusion
from . import symmetric_regions as symmetry
from . import batch_face_checks, candidate_symmetry, batch_patch, source_repair
from . import physical_relax
from .symmetry import MIRROR_DISTANCE
from .surface import ProjectionStatus, GoalShape
from .development import event
from .development import active as recording
from .analysis_engine import Moved, failure_details, NativeBandStep, current_engine, using_native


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
        for n in range(abs(width-end)//2):
            wide = wider(n)
            span = min(wide,3+(span_extra or 0))
            edits.append(Transition((n+phase+sector)%height,step,(phase+sector)%(wide-span+1),span))
        # The phase can wrap a later step onto an earlier row, where the wide side is
        # narrower than that step assumed. Keep each run inside the row it lands on.
        for position,e in enumerate(sorted(range(len(edits)),key=lambda e:edits[e].row)):
            edit,wide = edits[e],wider(position)
            span = min(edit.span,wide)
            edits[e] = Transition(edit.row,edit.change,min(edit.start,wide-span),span)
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
    charts: dict[tuple[tuple[int, ...], tuple[int, ...]], band_surface.Chart] = field(
        default_factory=dict, compare=False, repr=False)

    def chart(self, lower: list[int], upper: list[int], axis: int | None,
              deadline: float | None) -> band_surface.Chart:
        key = tuple(lower), tuple(upper)
        if key not in self.charts:
            self.charts[key] = band_surface.prepare(self.source, lower, upper,
                                                    axis, deadline)
        return self.charts[key]

    def plan(self, deadline: float | None, accept: Callable[[Patch],bool],
             failures: set[str]) -> Patch | None:
        points = [Vector(p) for p in self.first+self.second]
        first = list(range(len(self.first)))
        second = list(range(len(self.first), len(points)))
        candidates: list[tuple[float, list[int]]] = []
        upper_forward = next((b == len(first)+(a-len(first)+1)%len(second)
                              for a,b in self.winding if a>=len(first)), None)
        # Faces traverse the two borders in opposite directions.
        for reverse in (False, True):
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
        tree = BVHTree.FromPolygons(self.source.points, self.source.faces) if self.source.faces else None
        seen: set[tuple[tuple[int,...],tuple[int,...]]] = set()
        for _, second in candidates[:8 if len(first) != len(second) else 1]:
            geometry.check_deadline(deadline, 'matching protected band borders')
            sides = None
            if self.masks:
                try:
                    sides = reflected_sides(points, first, second, self.masks[0])
                except geometry.CircleRetry as error:
                    failures.add(str(error))
                    continue
                key = tuple(sides.lower), tuple(sides.upper)
                if key in seen:
                    continue
                seen.add(key)
            for phase in range(4 if len(first) != len(second) else 2 if tree else 1):
                try:
                    if sides is not None:
                        layout, mapping = self.construct_reflected(points,first,sides,phase,deadline)
                        proposal = self.project(layout,tree,deadline,mapping)
                    else:
                        layout = self.construct(points,first,second,phase,deadline,
                            self.chart(first,second,None,deadline) if tree and phase>0 else None)
                        proposal = self.project(layout,tree,deadline)
                    if not accept(proposal):
                        raise geometry.CircleRetry('The band would worsen a crossing with an unselected face.')
                    return proposal
                except geometry.CircleRetry as error:
                    failures.add(str(error))
        return None

    def construct_reflected(self, boundary: list[Vector], first: list[int], sides: ReflectedSides,
                            phase: int, deadline: float | None) -> tuple[Patch,tuple[int,...]]:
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
        chart = self.chart(lower, upper, axis, deadline) if self.source.faces else None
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
                position = band_surface.sample(chart,u,v) if chart else arc(lower)*(1-v)+arc(upper)*v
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
        if folded_corner is not None:
            neighbors: list[set[int]] = [set() for _ in points]
            for f in half:
                for a,b in zip(f,f[1:]+f[:1]):
                    neighbors[a].add(b)
                    neighbors[b].add(a)
            tree = BVHTree.FromPolygons(self.source.points,self.source.faces) if self.source.faces else None
            for _ in range(30):
                geometry.check_deadline(deadline,'spacing the mirrored strip')
                old = points.copy()
                for v in range(len(boundary),len(points)):
                    if not (adjacent := neighbors[v]):
                        continue
                    pt = (old[v]+sum((old[j] for j in adjacent),Vector())/len(adjacent))*.5
                    if v in seam:
                        pt[axis] = 0.
                    if tree is not None and (near := tree.find_nearest(pt)[0]) is not None:
                        pt = near
                    if v in seam:
                        pt[axis] = 0.
                    points[v] = pt
                    reflected = pt.copy()
                    reflected[axis] = -reflected[axis]
                    points[mirrored[v]] = reflected
        faces = half+[tuple(mirrored[i] for i in reversed(face)) for face in half]
        return Patch(len(boundary), tuple((p.x, p.y, p.z) for p in points), tuple(faces)), tuple(mirrored[i] for i in range(len(points)))

    def construct(self, boundary: list[Vector], first: list[int], second: list[int],
                  phase: int, deadline: float | None, chart: band_surface.Chart | None = None) -> Patch:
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
                points.append(band_surface.sample(chart,(1-v)*lo+v*hi,v) if chart else pt)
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
            hit, _, _, _ = tree.find_nearest(points[i])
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
        if any(edges.get(frozenset((a, b))) != [a] for a, b in self.winding):
            raise geometry.CircleRetry('The band bridge could not preserve consistent face '
                                        + 'winding at both fixed borders.')
        if any(len(starts) == 2 and starts[0] == starts[1] for starts in edges.values()):
            raise geometry.CircleRetry('The band bridge could not preserve consistent face '
                                        + 'winding at both fixed borders.')
        candidate=Patch(layout.boundary,tuple((p.x,p.y,p.z) for p in points),layout.faces)
        finished=batch_patch.checked(candidate,None,deadline)
        if finished is None and tree is not None and not self.masks:
            finished=repair_folded_quads(candidate,deadline)
        if finished is None:
            raise geometry.CircleRetry('The replacement still contains a folded face between the two borders.')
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
            result = physical_relax.relax(self.layout,tuple(mask for mask,_ in self.maps),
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
        tree = BVHTree.FromPolygons(self.layout.points, self.layout.faces)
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
                hit, _, _, distance = tree.find_nearest(point)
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


def report_steps(steps: Sequence[NativeBandStep], deadline: float | None) -> None:
    for fraction,failed in steps:
        reason = 'The relaxed band folds.'
        if failed is not None:
            points,normal,area = failed
            failure = geometry.polygon_failure([Vector(p) for p in points],Vector(normal),area,deadline)
            if failure is None:
                raise ValueError('Native band validation disagreed with its diagnostic predicate')
            reason = failure.message
        event('band_step_rejected',fraction=fraction,reason=reason)


type Surroundings = tuple[Moved,tuple[int,list[int],float] | None,BaseException | None]


def relax_band(data: MeshData, bands: tuple[SourceBand, ...],
               deadline: float | None,
               status: ProjectionStatus, goal: GoalShape,
               constraints: Constraints | None, initial: dict[int, Vector],
               surroundings: tuple[int,bool] | None = None) -> tuple[Region,Surroundings | None]:
    """Relax a selected annulus between its fixed rims.

    With `surroundings` (layers and Relax Boundary) the engine relaxes them in the same
    call and the second result holds what moved there, a projection failure and any other
    refusal of that stage. Without the engine the second result is `None`.
    """
    if goal != 'ORIGINAL':
        raise geometry.CircleRetry('This selection is a band with two borders. Relax Patch can '
            + 'keep both borders fixed using Original Surface. Flat and Dome currently require '
            + 'a patch with one outer border.')
    engine = current_engine() if using_native() else None
    if engine is not None:
        context = data.native_regions(deadline)
        assert context is not None
        finished: Surroundings | None = None
        rows = [(rings,sorted(faces)) for rings,faces in bands]
        maps = () if constraints is None else constraints.native_maps()
        placed = [(v,(p.x,p.y,p.z)) for v,p in initial.items()]
        try:
            if surroundings is None:
                completed = context.relax_band(rows,maps,placed,
                                               recording(),remaining_seconds(deadline))
            else:
                layers,move_boundary = surroundings
                completed,moved,failure,refusal = context.relax_band_complete(rows,maps,placed,
                    recording(),layers,move_boundary,True,
                    remaining_seconds(deadline))
                finished = moved,failure,refusal
        except TimeoutError as error:
            raise geometry.CalculationLimit('relaxing the selected band') from error
        except engine.ReflectionError as error:
            vertex = failure_details(error).source_reflection_vertex
            if vertex is not None and constraints is not None:
                _ = constraints.orbit(vertex)
                raise ValueError('Retained band correspondence disagreed with its source') from error
            raise geometry.CircleRetry(str(error)) from error
        except engine.SolveError as error:
            details = failure_details(error)
            steps = details.band_steps
            if steps is not None:
                report_steps(steps,None)
                status.spatial_relax = True
                status.projection_started = details.projection_started
            raise boundary.native_refusal(error) from error
        report_steps(completed.steps,None)
        status.spatial_relax = True
        status.projection_started = completed.started
        status.missed += completed.missed
        status.relaxation_fraction = min(status.relaxation_fraction,completed.fraction)
        return Region(tuple(completed.rim),tuple(completed.faces),(),(),(),dict(completed.positions())),finished
    if constraints is not None and constraints.maps:
        _ = region_input.images(data, tuple((rings[0], faces) for rings, faces in bands),
                                constraints.maps, deadline)
        bands = bands[:1]
    elif len(bands) != 1:
        raise geometry.CircleRetry('Select one patch at a time. Additional selected patches '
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
    engine = current_engine() if using_native() else None
    if engine is not None:
        with geometry.native_call('checking band intersections'):
            valid = engine.band_valid((layout.boundary,layout.points,layout.faces),
                                      remaining_seconds(deadline))
    else:
        valid = triangles_clear(layout, deadline)
    if not valid:
        raise geometry.CircleRetry('The band intersects itself between its fixed rims.')


def replacement(data: MeshData, rings: tuple[tuple[int, ...], ...], faces: frozenset[int],
                capture: Callable[[tuple[int, ...]], Donor], deadline: float | None,
                status: ProjectionStatus, goal: GoalShape,
                positions: dict[int, Vector], masks: tuple[int, ...] = (),
                allow_tris: bool = False, copy: tuple[int,Patch] | None = None) -> Region:
    """Plan protected-island replacement and its complete removal/attribute footprint."""
    density = (status.density_search_target(status.density_factor)
               if status.density_factor is not None
               else 1./max(1,status.coarse_spacing) if not status.coarse_auto else 1.)
    if goal != 'ORIGINAL':
        raise geometry.CircleRetry('Protected band replacement currently supports Original '
                                  + 'Surface only; both borders and the inner patch remain fixed.')
    if (len(rings[0])+len(rings[1])) % 2 and not allow_tris:
        raise geometry.CircleRetry('The protected band has one odd-count border and one '
            + 'even-count border. An all-quad fill cannot keep both borders unchanged. '
            + 'Enable Tris to bridge these rims with one triangle.')
    geometry.check_deadline(deadline, 'preparing the protected band')
    engine=current_engine() if using_native() else None
    if engine is not None:
        context=data.native_regions(deadline)
        assert context is not None
        reflected = None if copy is None else (copy[0],(copy[1].boundary,copy[1].points,copy[1].faces))
        with geometry.native_call('constructing the band',
                                  refusal=boundary.native_refusal):
            planned=context.build_band(rings,sorted(faces),[(v,(p.x,p.y,p.z)) for v,p in positions.items()],
                masks,density,allow_tris,status.inset_density,status.density_scan,reflected,
                remaining_seconds(deadline))
        status.search_limited |= planned.limited
        rim,removed,edges,vertices,counts=planned.source_record()
        if not removed:
            data.index()
        donor=capture(tuple(removed) if removed else tuple(sorted(
            {f for e,_ in counts for f in integer_list(data.edge_faces.at(e))})))
        result=Region(tuple(rim),tuple(removed),tuple(edges),tuple(vertices),tuple(counts),{},donor=donor)
        try:
            if positions:
                donor.reposition(sorted(set(rim)|set(vertices)),positions)
            result.layout=Patch.from_owned(len(rim),planned.layout())
            return result
        except BaseException:
            result.free()
            raise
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
        # Keep both fixed borders as the source prefix so chart construction can
        # follow vertex identity even where several vertices occupy the same area.
        source_rows = rim + tuple(sorted(facts.vertices-set(rim)))
        local = {v:i for i,v in enumerate(source_rows)}
        original = Patch(len(rim), tuple((p.x,p.y,p.z) for v in source_rows
            for p in (placed(data,v,positions),)), tuple(tuple(local[v] for v in
            integer_list(data.corners(f))) for f in sorted(faces)))
        def points(ring: tuple[int, ...]) -> tuple[Point, ...]:
            return tuple((p.x, p.y, p.z) for v in ring
                         for p in (placed(data, v, positions),))
        first,second = points(rings[0]),points(rings[1])
        if faces:
            rows = 2*len(faces)/len(rim)
        else:
            original = Patch(0,(),())
            lower,upper = [Vector(p) for p in first],[Vector(p) for p in second]
            perimeter = sum((a-b).length for a,b in zip(lower,lower[1:]+lower[:1]))
            rows = sum(min((a-b).length for b in upper) for a in lower)/max(perimeter,1e-20)
        captured = Band(first,second,original,max(1,min(65536//len(rim),round(rows*density))),
                        forward,winding,masks,tuple(tangents))
        if copy is None:
            best = float('inf')
            tree = BVHTree.FromPolygons(original.points,original.faces) if original.faces else None
            target = len(faces)*density if faces else captured.rows*len(rim)/2
            failures: set[str] = set()
            longest = 0.
            source = data.updated({v:(p.x,p.y,p.z) for v,p in positions.items()}) if positions else data
            members = set(faces)
            @cache
            def baseline() -> source_repair.Contacts:
                return source_repair.exterior_contacts(source,members,deadline)
            def accept(layout: Patch, stop: float | None) -> bool:
                return source_repair.layout_clear(source,rim,members,layout,stop,baseline)
            scan = status.density_scan
            extra = (range(captured.rows-2,0,-1) if scan<0 else
                     range(captured.rows+2,131072//len(rim)+1) if scan>0 else range(0))
            for trial,h in enumerate(chain((captured.rows,captured.rows-1,captured.rows+1),extra)):
                if trial>=3 and result.layout is not None:
                    break
                now = monotonic()
                if result.layout is not None and deadline is not None and deadline-now<2*longest:
                    status.search_limited = True
                    break
                if h<=0 or h*len(rim)>131072:
                    continue
                attempt = (deadline-longest/2 if deadline is not None and result.layout is not None
                           else deadline)
                try:
                    proposal = replace(captured,rows=h).plan(
                        attempt,lambda layout:accept(layout,attempt),failures)
                except geometry.CalculationLimit:
                    if result.layout is None:
                        raise
                    status.search_limited = True
                    break
                if proposal is None:
                    if trial==0 and faces and not masks:
                        requested = target if density!=1. or scan or status.inset_density else None
                        rows_layout=batch_band_rows.rebuild(original,deadline,requested,scan)
                        if rows_layout is not None and density_policy.distance(
                                len(rows_layout.faces)/len(faces),density,scan) is not None:
                            try:
                                projected=captured.project(rows_layout,tree,deadline)
                                if accept(projected,deadline):
                                    result.layout=projected
                                    break
                                failures.add('The band would worsen a crossing with an unselected face.')
                            except geometry.CircleRetry as refused:
                                failures.add(str(refused))
                    longest=max(longest,monotonic()-now)
                    continue
                count = len(proposal.faces)
                if scan and density_policy.distance(count/len(faces),density,scan) is None:
                    continue
                score = abs(log(count/target))
                if not scan and not status.inset_density:
                    coords = [Vector(p) for p in proposal.points]
                    penalty = 0.
                    for f in proposal.faces:
                        lengths = [(coords[a]-coords[b]).length for a,b in zip(f,f[1:]+f[:1])]
                        minimum = max(min(lengths),1e-15)
                        penalty += 2*log(max(lengths)/minimum)
                        if tree is not None:
                            center = sum((coords[i] for i in f),Vector())/len(f)
                            near = tree.find_nearest(center)[0]
                            if near is not None:
                                penalty += 4*(center-near).length/minimum
                    score += .08*penalty/count
                if score<best:
                    best,result.layout = score,proposal
                longest=max(longest,monotonic()-now)
            if result.layout is None:
                detail = ' '.join(sorted(failures))
                raise geometry.CircleRetry(
                    ('No tested strip between the fixed borders passed its checks. '+detail).rstrip())
        else:
            mask,layout = copy
            flipped = [tuple(-x if mask & (1<<i) else x for i,x in enumerate(p)) for p in layout.points]
            if any((Vector(p)-Vector(q)).length>MIRROR_DISTANCE for p,q in zip(flipped,first+second)):
                raise geometry.CircleRetry('Reflected band rims do not coincide.')
            fit = Patch.from_geometry(len(rim),[*first,*second,*flipped[len(rim):]],
                [f[::-1] if mask.bit_count()%2 else f for f in layout.faces])
            result.layout = captured.project(fit,None,deadline)
        return result
    except BaseException:
        result.free()
        raise
