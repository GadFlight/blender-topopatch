# SPDX-License-Identifier: CC0-1.0
"""Owned protected-band candidates; native geometry is created only after a trial succeeds."""
from .band_cuts import plain_sum
from .surface_folds import GuidedFaces, fold_corners, unfold
from .surface_nearest import nearest_point, polygon_tree
from .patch_intersections import triangles_clear
from .geometry_core import triangles_forward, settled, SourceSymmetryError
from collections import Counter
from collections.abc import Callable, Generator, Iterable, Sequence
from dataclasses import dataclass, field, replace
from functools import cache
from itertools import chain
from time import monotonic
import numpy as np
from mathutils import Vector
from mathutils.bvhtree import BVHTree
from mathutils.geometry import normal as polygon_normal
from . import disk_partners
from .adaptive_topology import Outside, Patch, Point, Transition, template
from .batch_data import MeshData, Surface, integer_list, placed
from .batch_arrays import Maps, axis_maps, Floats, FloatVector
from .batch_regions import Band as SourceBand, Region as SourceRegion
from .batch_constraints import Constraints
from .attributes import Donor
from .patch_application import Region
from . import batch_region_input as region_input
from . import batch_boundary as boundary
from . import density_policy, fill_refinement, geometry
from . import batch_band_surface as band_surface
from . import batch_trials as trials
from . import batch_diffusion as diffusion
from . import symmetric_regions as symmetry
from . import batch_face_checks, batch_patch, candidate_audit, candidate_symmetry, source_repair
from . import physical_relax
from .symmetry import MIRROR_DISTANCE
from .surface import FitSurface, ProjectionStatus, target_count, triangle_source
from .development import event
from .analysis_engine import (Moved, position_map, failure_details, NativeBandRelaxed, NativeBandStep, NativeRelaxation,
                              ProjectionFailure, current_engine)
from .fill_settings import Coarseness, FaceTarget, Reference, Scan, alternatives, row_spacing
from . import fill_rating, fill_score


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
                    mask: int, partners: tuple[int,...]) -> ReflectedSides:
    if mask not in (1, 2, 4):
        raise geometry.CircleRetry('The band needs a single reflection plane for its seam.')
    axis = mask.bit_length()-1
    def arc(ring: list[int]) -> list[int]:
        fixed = [i for i, v in enumerate(ring) if partners[v] == v]
        if len(fixed) != 2:
            raise geometry.CircleRetry('A mirrored band needs two existing vertices on '
                + 'the symmetry plane on each border. Existing border edges are not split.')
        a, b = fixed
        if 2*(b-a) != len(ring):
            raise geometry.CircleRetry('A mirrored band needs equal edge counts on both sides of each fixed border.')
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


@dataclass(frozen=True, slots=True)
class SectorPoint:
    """A template point: its fractions along the first and second rims and across the band
    (native `SectorPoint`)."""
    first: float
    second: float
    across: float


@dataclass(frozen=True, slots=True)
class SectorLayout:
    """A band template between two rims: its points, quads and the row count it used
    (native `SectorLayout`)."""
    points: list[SectorPoint]
    faces: list[tuple[int,...]]
    height: int


def sector_template(a: int,b: int,rows: int,phase: int,closed: bool,deadline: float | None, span_extra: int | None = None
                    ) -> SectorLayout:
    changes = abs(a-b)//2
    sectors = min(max(1,changes),min(a,b) if span_extra is not None else max(1,min(a,b)//3))
    height = max(rows,(changes+sectors-1)//sectors,1)
    uv: list[SectorPoint] = []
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
                uv.append(SectorPoint(lo,hi,v))
                if u in (0.,1.):
                    seams[join] = idx
            ids.append(idx)
        faces.extend(tuple(ids[v] for v in f) for f in layout.faces)
    return SectorLayout(uv,faces,height)


@dataclass(frozen=True, slots=True)
class PlaneRows:
    """A mirror mask and the rows that lie on its planes."""
    mask: int
    rows: frozenset[int]


@dataclass(frozen=True, slots=True)
class RimMirror:
    """A mirror mask and the rim row each rim row reflects onto."""
    mask: int
    partners: tuple[int, ...]

    def plane(self) -> PlaneRows:
        return PlaneRows(self.mask, frozenset(i for i, j in enumerate(self.partners) if i == j))


type RimMaps = tuple[RimMirror, ...]


def rim_maps(rings: tuple[tuple[int,...],...], reflected: dict[int,dict[int,int]]) -> RimMaps:
    """Restrict captured source pairings to the fixed borders before layout trials."""
    if not reflected:
        return ()
    rim = tuple(v for ring in rings for v in ring)
    rows = {v:i for i,v in enumerate(rim)}
    edges = {(min(a,b),max(a,b)) for ring in rings for a,b in zip(ring,ring[1:]+ring[:1])}
    result: list[RimMirror] = []
    for mask,mapping in reflected.items():
        for a,b in sorted(edges):
            x,y = mapping[a],mapping[b]
            if (min(x,y),max(x,y)) not in edges:
                raise SourceSymmetryError(
                    f'Fixed border edge {a}–{b} has no matching mirror edge between vertices {x} and {y}.',
                    (a,b,x,y))
        result.append(RimMirror(mask,tuple(rows[mapping[v]] for v in rim)))
    return tuple(result)


def seated(points: Sequence[Point], planes: Iterable[PlaneRows]) -> tuple[Point,...]:
    """Points with the captured on-plane rows placed exactly on their mirror planes.

    The captured pairs decide which side of a plane a vertex is on, even where its
    coordinate is slightly off. These positions are never published.
    """
    placed = list(points)
    for plane in planes:
        mask = plane.mask
        for i in sorted(plane.rows):
            x,y,z = placed[i]
            placed[i] = 0. if mask&1 else x,0. if mask&2 else y,0. if mask&4 else z
    return tuple(placed)


def preserves_seam(layout: Patch, axes: tuple[int,...], mirrors: RimMaps) -> bool:
    """Whether a band's faces stay on one side of each plane, by the captured rim pairs."""
    return candidate_symmetry.preserves_seam(
        Patch(layout.boundary,seated(layout.points,(m.plane() for m in mirrors)),layout.faces),axes)


def layout_maps(mirrors: RimMaps, layout: Patch, deadline: float | None) -> disk_partners.Maps:
    def check() -> None:
        geometry.check_deadline(deadline,'following mirrored band faces')
    result: list[tuple[int,...]] = []
    for mirror in mirrors:
        try:
            partners = disk_partners.extend_map(mirror.partners,len(layout.points),layout.faces,check,
                                                band_mask=mirror.mask)
        except disk_partners.Incompatible:
            partners = None
        if partners is None:
            raise geometry.CircleRetry('The band layout does not preserve mirrored face connectivity.')
        result.append(partners)
    return tuple(result)


@dataclass(frozen=True, slots=True)
class Fitted:
    """A built band and how it compares with others of its band: by its score, which reads
    folds too, or without one by whether it folds (native `band_build::Fitted`). It has no
    rating when nothing compared it or time ran out first."""
    layout: Patch
    folded: bool
    rating: fill_rating.Rated | None

    @property
    def rank(self) -> fill_score.Rank | None:
        return None if self.rating is None else self.rating.rank

    @property
    def clean(self) -> bool:
        return not self.folded and (self.rank is None or self.rank.fit.clean)

    def beats(self, other: 'Fitted') -> bool:
        if self.rank is None or other.rank is None:
            return self.folded<other.folded
        return (self.rank,self.folded)<(other.rank,other.folded)


# The most bad corners a placement may have and still be repaired (native `REPAIRABLE_CORNERS`).
REPAIRABLE_CORNERS = 128


@dataclass(frozen=True, slots=True)
class Unfolded:
    """A band after fold repair, and whether it still folds (native `band_build::Unfolded`)."""
    layout: Patch
    folded: bool


# How far around a pole a strip's count change is eased, and in how many rounds.
SETTLED_RINGS = 1
SETTLE_ROUNDS = 8


def settle_transitions(points: list[Vector], faces: Sequence[tuple[int,...]], fixed: int,
                       masks: tuple[int,...], partners: disk_partners.Maps, tree: BVHTree,
                       deadline: float | None) -> None:
    """Ease the vertices around each pole of a strip over the surface (native
    `band_build::settle_transitions`). A count change is built on straight rows, where the columns
    that merge leave faces with nearly straight and nearly closed corners. Each group of eased
    vertices that touch keeps its places only where they shape its faces better."""
    neighbors = [set[int]() for _ in points]
    touching = [list[int]() for _ in points]
    for f,face in enumerate(faces):
        for a,b in zip(face,face[1:]+face[:1]):
            neighbors[a].add(b)
            neighbors[b].add(a)
            touching[a].append(f)
    free = {v for v in range(fixed,len(points)) if neighbors[v] and len(neighbors[v])!=4}
    for _ in range(SETTLED_RINGS):
        free |= {w for v in free for w in neighbors[v] if w>=fixed}
    def shape(cells: Iterable[int]) -> float:
        return plain_sum([fill_score.cell(tuple((points[v].x,points[v].y,points[v].z) for v in faces[f]),
                                          tuple(range(len(faces[f])))).worst for f in cells])
    while free:
        geometry.check_deadline(deadline,'easing the band transitions')
        group = [min(free)]
        free.remove(group[0])
        for v in group:
            for w in sorted(neighbors[v]&free):
                free.remove(w)
                group.append(w)
        cells = sorted({f for v in group for f in touching[v]})
        start,before = [points[v].copy() for v in group],shape(cells)
        for _ in range(SETTLE_ROUNDS):
            for v in group:
                mean = sum((points[w] for w in sorted(neighbors[v])),Vector())/len(neighbors[v])
                if (hit := nearest_point(tree,mean).location) is not None:
                    points[v] = hit
        if shape(cells)>=before:
            for v,p in zip(group,start,strict=True):
                points[v] = p
    disk_partners.fit_partners(points,fixed,masks,partners)


@dataclass(frozen=True, slots=True)
class BorderMatch:
    """An order of the second border, and its squared distance from the first."""
    distance: float
    order: list[int]


@dataclass(frozen=True, slots=True)
class BandAttempt:
    """One way to join two borders: where the poles sit, the order of the second border, and whether
    the rows are spaced by arc length."""
    phase: int
    second: list[int]
    opened: bool


@dataclass(frozen=True)
class Band:
    first: tuple[Point, ...]
    second: tuple[Point, ...]
    source: Patch
    rows: int
    forward: bool
    winding: tuple[tuple[int, int], ...]
    mirrors: RimMaps = ()
    tangents: tuple[Vector,...] = ()
    # The prepared surface under the fields, by mirror axis, and the fields by their two borders.
    domains: dict[int | None, band_surface.Domain] = field(default_factory=dict, compare=False, repr=False)
    fields: dict[tuple[tuple[int, ...], tuple[int, ...]], band_surface.BandField] = field(
        default_factory=dict, compare=False, repr=False)

    # How many borders the band has. Rows join two; sector fills join more.
    border_count: int=2
    # `source` with its mirror seam exactly on the plane, for the half-band field.
    seated_source: Patch | None=None
    # The cached source finishing checks folds on.
    fold_guide: Surface | None=None

    def surface_field(self, lower: list[int], upper: list[int], axis: int | None,
                      deadline: float | None) -> band_surface.BandField:
        key = tuple(lower), tuple(upper)
        if key not in self.fields:
            if axis not in self.domains:
                self.domains[axis] = band_surface.Domain.of(self.seated_source or self.source, axis, deadline)
            self.fields[key] = self.domains[axis].field(lower, upper, deadline)
        return self.fields[key]

    def plan(self, deadline: float | None, accept: Callable[[Patch],bool],
             failures: BandRejections, *,
             rate: Callable[[Patch],fill_rating.Rated] | None = None) -> Fitted | None:
        trials = self.strips(deadline,accept,failures,rate=rate)
        return next((fitted for fitted in trials if fitted is not None),None)

    def strips(self, deadline: float | None, accept: Callable[[Patch],bool],
               failures: BandRejections, *,
               rate: Callable[[Patch],fill_rating.Rated] | None = None
               ) -> Generator[Fitted | None,bool | None]:
        """Yield control after the closest correspondence, before searching other strips. Sending
        True then ends the search with what it found.

        Rows run either straight between the rims or along the surface. Of each kind the first
        placement that meets the Surface Fit Target without folding stands, and the better score
        of the two is used; without any, the best one found. Without `rate` the first placement
        that does not fold is used."""
        points = [Vector(p) for p in self.first+self.second]
        sided = [Vector(p) for p in seated(self.first+self.second,(m.plane() for m in self.mirrors))]
        first = list(range(len(self.first)))
        second = list(range(len(self.first), len(points)))
        candidates: list[BorderMatch] = []
        upper_forward = next((b == len(first)+(a-len(first)+1)%len(second)
                              for a,b in self.winding if a>=len(first)), None)
        # Faces traverse the two borders in opposite directions.
        for reverse in (False,True):
            if upper_forward is not None and reverse != (upper_forward == self.forward):
                continue
            direction = second[::-1] if reverse else second
            for offset in range(len(direction)):
                geometry.check_deadline(deadline, 'matching protected band borders')
                candidate = direction[offset:]+direction[:offset]
                count = max(len(first), len(candidate))
                distance = (plain_sum([(points[a]-points[b]).length_squared
                                       for a, b in zip(first, candidate, strict=True)])
                            if len(first) == len(candidate) else
                            plain_sum([(point(points, first, i/count)-point(points, candidate, i/count))
                                       .length_squared for i in range(count)]))
                candidates.append(BorderMatch(distance, candidate))
        candidates.sort(key=lambda match: match.distance)
        tree = polygon_tree(self.source.points, self.source.faces).tree if self.source.faces else None
        seen: set[tuple[bool,tuple[int,...],tuple[int,...]]] = set()
        ranked=[match.order for match in candidates[:8 if len(first)!=len(second) else 1]]
        phases=range(4 if len(first)!=len(second) else 2 if tree else 1)
        # Compare rim correspondences before spending more time shifting poles on one strip.
        attempts=(BandAttempt(p,row,opened) for p in phases for row in ranked
                  for opened in ((False,True) if p and tree else (False,)))
        closest: Fitted | None = None
        settled: set[bool] = set()
        refused = {False: Counter[str](), True: Counter[str]()}
        for trial,attempt in enumerate(attempts):
            phase,second,opened = attempt.phase,attempt.second,attempt.opened
            if trial==1 and (yield None):
                break
            if (phase>0) in settled:
                continue
            # Straight rows between the rims miss a swelling surface at every offset.
            if phase==0 and closest is not None and not self.mirrors:
                continue
            if closest is not None and deadline is not None and monotonic()>=deadline:
                break
            geometry.check_deadline(deadline, 'matching protected band borders')
            sides = None
            if self.mirrors:
                try:
                    sides = reflected_sides(sided, first, second, self.mirrors[0].mask,
                                            self.mirrors[0].partners)
                except geometry.CircleRetry as error:
                    failures.add(error)
                    continue
                key = opened,(phase,*sides.lower),tuple(sides.upper)
                if key in seen:
                    continue
                seen.add(key)
            if opened:
                solved = self.fields.get((tuple(sides.lower),tuple(sides.upper)) if sides else
                                         (tuple(first),tuple(second)))
                # The attempt before this one had no field, or already spaced its rows so.
                if solved is None or solved.field.folded:
                    continue
            blends=(False,True) if sides and (len(sides.lower)-len(sides.upper))%2 else (False,)
            for smooth in blends:
                try:
                    if sides is not None:
                        layout = self.construct_reflected(points,first,sides,phase,smooth,opened,deadline)
                        proposal = self.project(layout,tree,deadline)
                    else:
                        layout = self.construct(points,first,second,phase,opened,deadline,
                            self.surface_field(first,second,None,deadline) if tree and phase>0 else None)
                        proposal = self.project(layout,tree,deadline)
                    if not accept(proposal):
                        raise geometry.CircleRetry('The band would worsen a crossing with an unselected face.')
                    # A placed band stands in for none when time runs out before it is compared.
                    fitted = Fitted(proposal,True,None)
                    try:
                        unfolded = self.unfold(proposal,accept,deadline)
                        fitted = Fitted(unfolded.layout,unfolded.folded,None)
                        if rate is not None:
                            rating = rate(unfolded.layout)
                            # Every rated placement is recorded, so that a losing one can be examined.
                            fitted = Fitted(rating.assessed(unfolded.layout,'band placement'),
                                            unfolded.folded,rating)
                    except geometry.CalculationLimit:
                        if closest is not None:
                            raise
                    if fitted.clean and rate is None:
                        yield fitted
                        return
                    if closest is None or fitted.beats(closest):
                        closest = fitted
                    if fitted.clean:
                        settled.add(phase>0)
                        break
                except geometry.CircleRetry as error:
                    failures.add(error)
                    refused[phase>0][str(error)] += 1
                except geometry.CalculationLimit:
                    if closest is None:
                        raise
                    break
        for traced,reasons in refused.items():
            if reasons:
                candidate_audit.refusal('refused band placements',reasons,rows=self.rows,kind=float(traced))
        if closest is not None:
            yield closest

    def construct_reflected(self, boundary: list[Vector], first: list[int], sides: ReflectedSides,
                            phase: int, smooth: bool, opened: bool, deadline: float | None) -> Patch:
        """Construct an open half-strip and reflect it, sharing both plane seams.

        Both source rims must already contain the two seam endpoints. No source edge
        is split. Count transitions occur in the half-strip, so paired poles and face
        connectivity are guaranteed before surface projection.
        """
        axis, lower, upper = sides.axis, sides.lower, sides.upper
        width, end = len(lower)-1, len(upper)-1
        rim_end = end
        end += abs(width-end)%2
        sectors = sector_template(width,end,self.rows,phase,False,deadline)
        faces, height = sectors.faces, sectors.height
        surface = self.surface_field(lower, upper, axis, deadline) if self.source.faces else None
        points = [p.copy() for p in boundary]
        indices: list[int] = []
        folded_corner = None
        seam: set[int] = set()
        for station in sectors.points:
            v = station.across
            u = (1-v)*station.first+v*station.second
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
                position = (band_surface.sample(surface,u,v,opened,deadline) if surface is not None else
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
        mirrored = dict(enumerate(self.mirrors[0].partners))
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
            tree = polygon_tree(self.source.points,self.source.faces).tree if self.source.faces else None
            for _ in range(30):
                geometry.check_deadline(deadline,'spacing the mirrored strip')
                old = points.copy()
                for v in range(len(boundary),len(points)):
                    if not (adjacent := neighbors[v]):
                        continue
                    pt = (old[v]+sum((old[j] for j in adjacent),Vector())/len(adjacent))*.5
                    if v in seam:
                        pt[axis] = 0.
                    if tree is not None and (near := nearest_point(tree,pt).location) is not None:
                        pt = near
                    if v in seam:
                        pt[axis] = 0.
                    points[v] = pt
                    reflected = pt.copy()
                    reflected[axis] = -reflected[axis]
                    points[mirrored[v]] = reflected
        faces = half+[tuple(mirrored[i] for i in candidate_symmetry.reversed_winding(face)) for face in half]
        return Patch(len(boundary), tuple((p.x, p.y, p.z) for p in points), tuple(faces))

    def construct(self, boundary: list[Vector], first: list[int], second: list[int],
                  phase: int, opened: bool, deadline: float | None,
                  surface: band_surface.BandField | None = None) -> Patch:
        a,b = len(first),len(second)
        odd = abs(a-b)%2
        sectors = sector_template(a,b+odd,self.rows,phase,True,deadline)
        raw = sectors.faces
        points = boundary.copy()
        ids: list[int] = []
        for station in sectors.points:
            lo,v = station.first,station.across
            hi = min(1.,station.second*(b+odd)/b)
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
                points.append(band_surface.sample(surface,(1-v)*lo+v*hi,v,opened,deadline) if surface is not None else pt)
            ids.append(idx)
        faces = [tuple(dict.fromkeys(ids[i] for i in (f if self.forward else f[::-1]))) for f in raw]
        return Patch(len(boundary),tuple((p.x,p.y,p.z) for p in points),tuple(faces))

    def project(self, layout: Patch, tree: BVHTree | None, deadline: float | None, *,
                repairs: bool = True) -> Patch:
        """Put a band on its source surface, unless `tree` is none, and check it. With `repairs`
        a band that fails the shape checks may be repaired first."""
        points = [Vector(p) for p in layout.points]
        reflected = layout_maps(self.mirrors,layout,deadline)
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
            hit = nearest_point(tree,points[i]).location
            if hit is None:
                raise geometry.CircleRetry('The new band could not be projected onto its source '
                                           + 'surface.')
            points[i] = hit
        proposed = symmetry.project_correspondence(
            {i: points[i] for i in range(layout.boundary, len(points))},
            tuple(symmetry.MaskMapping(mirror.mask, dict(enumerate(mapping))) for mirror, mapping in zip(
                self.mirrors, reflected, strict=True)),
            lambda i: symmetry.OrbitOrder(layout.points[i], i))
        points = [proposed.get(i, p) for i, p in enumerate(points)]
        if tree is not None:
            settle_transitions(points,layout.faces,layout.boundary,
                               tuple(mirror.mask for mirror in self.mirrors),reflected,tree,deadline)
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
        if self.border_count>2:
            if sum(len(starts)==1 for starts in edges.values())!=layout.boundary or any(len(v)>2 for v in edges.values()):
                raise geometry.CircleRetry('The proposed band leaves an unintended opening or puts more '
                                           + 'than two faces on a join edge.')
        candidate=Patch(layout.boundary,tuple((p.x,p.y,p.z) for p in points),layout.faces)
        finished=batch_patch.checked(candidate,None,deadline)
        # Rows crowded or sheared beside a sharply turning rim fail the shape checks or fold into
        # one another.
        if (repairs and self.fold_guide is not None
                and (finished is None or not triangles_clear(finished,deadline))):
            repaired=unfold(points,layout.boundary,[GuidedFaces(self.fold_guide,layout.faces)],
                            tuple(mirror.mask for mirror in self.mirrors),reflected,deadline,
                            most=REPAIRABLE_CORNERS)
            if repaired is not None:
                candidate=Patch(layout.boundary,tuple((p.x,p.y,p.z) for p in repaired.points),layout.faces)
                finished=batch_patch.checked(candidate,None,deadline)
        if finished is None and tree is not None and not self.mirrors:
            finished=repair_folded_quads(candidate,deadline)
        if finished is None:
            raise geometry.CircleRetry('A face in the proposed band failed the shape checks after fitting '
                                       + 'to the surface.')
        validate_surface(finished,deadline)
        return replace(finished,evidence=layout.evidence)

    def unfold(self, layout: Patch, accept: Callable[[Patch],bool], deadline: float | None) -> Unfolded:
        """Remove the folds finishing would refuse, or keep `layout` when that fails or its
        repair breaks another band check (native `Band::unfold`)."""
        if self.fold_guide is None or not fold_corners(layout,self.fold_guide,deadline):
            return Unfolded(layout,False)
        fixed=unfold([Vector(p) for p in layout.points],layout.boundary,
                      [GuidedFaces(self.fold_guide,layout.faces)],tuple(mirror.mask for mirror in self.mirrors),
                      layout_maps(self.mirrors,layout,deadline),deadline,most=REPAIRABLE_CORNERS)
        if fixed is not None and not fixed.folded:
            repaired=Patch(layout.boundary,tuple((p.x,p.y,p.z) for p in fixed.points),layout.faces,evidence=layout.evidence)
            try:
                validate_surface(repaired,deadline)
                if accept(repaired):
                    return Unfolded(repaired,False)
            except geometry.CircleRetry:
                pass
        return Unfolded(layout,True)


@dataclass(frozen=True)
class Relax:
    layout: Patch
    neighbors: tuple[tuple[int, ...], ...]
    fixed: tuple[int, ...]
    movable: tuple[int, ...]
    scale: float
    maps: tuple[symmetry.MaskMapping[int], ...] = ()

    def plan(self, deadline: float | None, status: ProjectionStatus) -> Patch:
        try:
            result = physical_relax.smooth(self.layout,tuple(entry.mask for entry in self.maps),
                deadline,self.fixed,partners=tuple(tuple(entry.mapping[v] for v in range(len(self.layout.points)))
                                                   for entry in self.maps))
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
                       [diffusion.SourceRow(i, list(self.neighbors[i])) for i in self.movable])
        targets = fixed.copy()
        if self.movable:
            targets.update(context.solve_positions(list(self.movable), fixed, tolerance, deadline))
        reach = (max((p-points[i]).length for i, p in targets.items())
                 +self.scale*.05)
        tree = polygon_tree(self.layout.points, self.layout.faces).tree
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
                found = nearest_point(tree,point)
                hit, distance = found.location, found.distance
                if hit is None or distance is None or reach == 0 or distance > reach:
                    missed += 1
                else:
                    proposed[i] = point+(hit-point)
            proposed = symmetry.project_correspondence(proposed, self.maps,
                lambda i: symmetry.OrbitOrder(self.layout.points[i], i))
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
    for step in steps:
        event('band_step_rejected',fraction=step.fraction,reason=step.refusal or 'The relaxed band folds.')


@dataclass(frozen=True, slots=True)
class Surroundings:
    """What relaxing a fill's surroundings did: the vertices it moved, a projection failure
    of the surroundings and any other refusal of them."""
    moved: Moved
    failure: ProjectionFailure | None
    refusal: BaseException | None

    @classmethod
    def of[R](cls, relaxation: NativeRelaxation[R]) -> 'Surroundings':
        failure = relaxation.failure
        return cls(relaxation.moved,None if failure is None else ProjectionFailure.from_native(failure),
                   relaxation.refusal)


@dataclass(frozen=True, slots=True)
class RelaxedBand:
    """A band the Rust helper relaxed between its fixed rims, and its surroundings."""
    region: Region
    surroundings: Surroundings


def relaxed_band(relaxed: Callable[[], NativeRelaxation[NativeBandRelaxed]],
                 status: ProjectionStatus, constraints: Constraints) -> RelaxedBand:
    """Report a band the Rust helper relaxed between its fixed rims, with its surroundings.

    `relaxed` returns the result of the request's one Rust helper call
    (`batch_rebuild.engine_rebuild`) or raises its failure. The second result holds what
    moved in the surroundings, a projection failure and any other refusal of that stage.
    """
    engine = current_engine()
    assert engine is not None
    try:
        relaxation = relaxed()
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
    completed = relaxation.relaxed
    report_steps(completed.steps)
    status.spatial_relax = True
    status.projection_started = completed.started
    status.missed += completed.missed
    status.relaxation_fraction = min(status.relaxation_fraction,completed.fraction)
    return RelaxedBand(Region(tuple(completed.rim),tuple(completed.faces),(),(),{},
                              position_map(completed.positions())),Surroundings.of(relaxation))


def relax_band(data: MeshData, bands: tuple[SourceBand, ...],
               deadline: float | None,
               status: ProjectionStatus,
               constraints: Constraints | None, initial: dict[int, Vector]) -> Region:
    """Relax a selected annulus between its fixed rims (Python Code Only).

    The Rust helper also relaxes the surroundings (`relaxed_band`); Python Code Only
    relaxes only the annulus.
    """
    if constraints is not None and constraints.maps:
        _ = region_input.images(data, tuple(SourceRegion(band.rims[0], band.faces) for band in bands),
                                constraints.maps, deadline)
        bands = bands[:1]
    elif len(bands) != 1:
        raise geometry.SeparatePatches('Select one patch at a time. Additional selected patches '
                                  + 'must be matching copies under mesh symmetry.',
                                  boundary.smaller_patches(data, [band.faces for band in bands]))
    data.index()
    source = data.source
    result: dict[int, tuple[float, float, float]] = {}
    all_faces: set[int] = set()
    all_rims: set[int] = set()
    for band in bands:
        rings, faces = band.rims, band.faces
        geometry.check_deadline(deadline, 'relaxing the selected band')
        vertices = {v for f in faces for v in integer_list(data.corners(f))}
        fixed = {v for ring in rings for v in ring}
        boundary.require_visible(data, vertices)
        protected = set[int]() if constraints is None else constraints.protected(vertices)
        if protected:
            raise boundary.hidden_contact(data, protected)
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
            tuple(symmetry.MaskMapping(entry.mask, {indices[v]: indices[other]
                                                    for v, other in entry.mapping.items()})
                  for entry in maps))
        completed = captured.plan(deadline, status)
        result.update((ordered[i], completed.points[i]) for i in movable)
        all_faces.update(faces)
        all_rims.update(v for ring in rings for v in ring)
    return Region(tuple(sorted(all_rims)), tuple(sorted(all_faces)), (), (), {}, result)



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


@dataclass(frozen=True, slots=True)
class Contender:
    """The sector search's best fill, if any, and whether the deadline limited it
    (native `band_sectors::Contender`)."""
    fit: Fitted | None
    stopped: bool


@dataclass(frozen=True, slots=True)
class Outcome:
    """One row count's fit or failure, and whether the sector search produced it
    (native `band_build::Outcome`)."""
    result: Fitted | geometry.CircleRetry | geometry.CalculationLimit | None
    from_sectors: bool


@dataclass(frozen=True, slots=True)
class Raced:
    """The fits for one row count, and whether the sector search ran to its end and found
    nothing."""
    outcomes: list[Outcome]
    exhausted: bool


@dataclass(frozen=True, slots=True)
class ReflectedCopy:
    """A fitted layout to reflect across the planes in `mask` onto a mirrored band."""
    mask: int
    layout: Patch


@dataclass(frozen=True, slots=True)
class SectorBand:
    """The band a sector search fills (native `band_sectors::SectorBand`)."""
    rings: tuple[tuple[int,...],...]
    faces: tuple[int,...]
    # The band's surface, its fixed borders first.
    source: Patch
    # The surface the cuts follow: `source` with its mirror seam exactly on the plane.
    seated: Patch
    # The border edges as the new faces run along them.
    winding: tuple[tuple[int,int],...]
    mirrors: RimMaps
    # Rows kept beside every border.
    collars: int


# `band_sectors.contender`, supplied by callers whose bands sector layouts may fill:
# (source, band, face target and its count, scoring request, scan, seam axes, surface to score
# against, exterior check, flow, deadline).
type SectorSearch = Callable[[MeshData,SectorBand,FaceTarget,float,fill_score.Request,
                              Scan,tuple[int,...],Surface | None,Callable[[Patch],bool],Outside,float | None],Contender]


def full_rows(first: Sequence[Point], second: Sequence[Point], faces: float) -> float:
    """The rows between two rims at full resolution: those of a band of `faces` faces, or on an
    empty bridge (no faces) the mean gap over the first rim's edge length (native `full_rows`)."""
    if faces:
        return 2*faces/(len(first)+len(second))
    lower,upper = [Vector(p) for p in first],[Vector(p) for p in second]
    perimeter = plain_sum([(a-b).length for a,b in zip(lower,lower[1:]+lower[:1])])
    return plain_sum([min((a-b).length for b in upper) for a in lower])/max(perimeter,1e-20)


def nominal_rows(full: float, density: float, rim: int) -> int:
    """The row count a band of `rim` border edges starts from at `density` times `full` rows."""
    return max(1,min(65536//rim,round(full*density)))


def level_spacings(data: MeshData, rings: tuple[tuple[int,...],...], faces: frozenset[int],
                   positions: dict[int,Vector], coarseness: Coarseness, materials: bool) -> list[int]:
    """The row spacings Automatic compares on a band, coarsest first. Levels that round to
    the same row count plan the same band unless its materials are filled apart, so only
    the finest of them is kept (native `band_plan`)."""
    rim = sum(map(len,rings))
    spacings = [row_spacing(level) for level in alternatives(coarseness,rim)]
    if materials or len(spacings)==1:
        return spacings
    points = [[(p.x,p.y,p.z) for v in ring for p in (placed(data,v,positions),)] for ring in rings]
    full = full_rows(points[0],[p for ring in points[1:] for p in ring],
                     target_count(FaceTarget(1.,Reference.BORDER),data,faces) if faces else 0.)
    finest = {nominal_rows(full,1./spacing,rim):spacing for spacing in spacings}
    return sorted(finest.values(),reverse=True)


def race(strips: Generator[Fitted | None,bool | None], sectors: Callable[[float | None],Contender],
         deadline: float | None, status: ProjectionStatus) -> Raced:
    """The strip and sector layouts for one row count (native `band_build::prepare`).

    Try sectors before exhausting the alternative strip placements. Both
    completed fits are scored by the caller, the strip first so it wins a tie. A
    sector failure beside a fitted strip only removes a contender.
    """
    first_only = fill_refinement.first_only.get()
    fitted: Fitted | geometry.CircleRetry | geometry.CalculationLimit | None
    try:
        fitted = next(strips,None)
    except (geometry.CalculationLimit,geometry.CircleRetry) as error:
        fitted = error
    other: Fitted | geometry.CircleRetry | geometry.CalculationLimit | None
    try:
        # A search beside a fitted strip leaves time to score and finish what was found.
        found = sectors(fill_refinement.fraction(deadline,fill_refinement.SEARCH_SHARE) if isinstance(fitted,Fitted) else deadline)
        other,stopped = found.fit,found.stopped
    except (geometry.CalculationLimit,geometry.CircleRetry) as error:
        other,stopped = error,False
    if fitted is None:
        try:
            # With a sector fill and the refinement over, only the strip already placed competes.
            fitted = strips.send(isinstance(other,Fitted) and (first_only or fill_refinement.finished()))
        except StopIteration:
            pass
        except (geometry.CalculationLimit,geometry.CircleRetry) as error:
            fitted = error
    status.search_limited |= stopped and not first_only
    if (isinstance(fitted,geometry.CalculationLimit)
            or isinstance(other,geometry.CalculationLimit)):
        status.search_limited |= not first_only
    exhausted = other is None and not stopped
    if isinstance(fitted,Fitted) and isinstance(other,Fitted):
        return Raced([Outcome(fitted,False),Outcome(other,True)],exhausted)
    if isinstance(fitted,Fitted):
        return Raced([Outcome(fitted,False)],exhausted)
    if isinstance(other,Fitted):
        return Raced([Outcome(other,True)],exhausted)
    if isinstance(other,geometry.CircleRetry):
        return Raced([Outcome(fitted if isinstance(fitted,BaseException) else other,False)],exhausted)
    return Raced([Outcome(fitted,False)],exhausted)


def replacement(data: MeshData, rings: tuple[tuple[int, ...], ...], faces: frozenset[int],
                capture: Callable[[tuple[int, ...]], Donor], deadline: float | None,
                status: ProjectionStatus,
                positions: dict[int, Vector], mirrors: RimMaps = (),
                allow_tris: bool = False, copy: ReflectedCopy | None = None, *, requested_rows: int | None = None,
                density: FaceTarget | None = None, sectors: SectorSearch | None = None,
                alternate_rows: bool = True, widen: bool = True,
                source_maps: Maps = (), meet_target: bool = False,
                interval: density_policy.DensityBounds | None = None) -> Region:
    """Plan protected-island replacement and its complete removal/attribute footprint.

    `density` overrides the face target the status requests (a material domain's
    share of the patch's density). As in native `band_build::prepare`, the `sectors` layouts
    compete with the strip on uneven rims at the first row count, are the only fills of a band
    with more than two borders and the last resort of one with two. `alternate_rows`
    lets a requested row count fall back to the nearest count that fits, and `widen`
    extends a strip search past the nominal rows when none of those fit. `source_maps`
    are the captured mirror maps behind `mirrors`. With `meet_target` the rows are chosen to meet
    the Surface Fit Target, with more of them where the band swells. `interval` bounds the count
    of a Denser or Looser step."""
    if density is None:
        density = (FaceTarget(status.density_search_target(status.density_factor),Reference.SOURCE)
                   if status.density_factor is not None
                   else FaceTarget(1.,Reference.BORDER).spaced(row_spacing(status.coarseness)))
    require_quad_perimeter(rings,allow_tris)
    geometry.check_deadline(deadline, 'preparing the protected band')
    data.index()
    rim = tuple(v for ring in rings for v in ring)
    row_limit = 131072//len(rim)
    if requested_rows is not None and not 1<=requested_rows<=row_limit:
        raise geometry.CircleRetry(
            f'The band has {len(rim)} border edges. This fill supports at most 131,072 border edges.'
            if row_limit==0 else
            f'This band has {len(rim)} border edges and was asked to use {requested_rows} rows. It '
            + f'supports 1 to {row_limit} rows.')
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
    # The new faces take one direction along each border, even where a source normal is flipped.
    matching: list[bool] = []
    sides: list[tuple[int,int]] = []
    for ring in rings:
        following = dict(zip(ring,ring[1:]+ring[:1]))
        votes = [(following[a]==b,(a,b)) for a,b,e in directed if e in barriers and a in following]
        matching.append(settled(vote for vote,_ in votes))
        sides.extend((rows[a],rows[b]) if vote==matching[-1] else (rows[b],rows[a]) for vote,(a,b) in votes)
    forward,winding = matching[0],tuple(sides)
    donor = capture(tuple(sorted(adjacent)))
    result = Region(rim, tuple(sorted(faces)), tuple(sorted(facts.edges-barriers)),
        tuple(sorted(facts.vertices-set(rim))),
        {e: len(data.edge_faces.at(e)) + int(not faces) for e in sorted(barriers)}, {}, donor=donor)
    try:
        if positions:
            donor.reposition(sorted(facts.vertices), positions)
        # Keep both fixed borders as the source prefix so field construction can
        # follow vertex identity even where several vertices occupy the same area.
        current = data.updated({v:(p.x,p.y,p.z) for v,p in positions.items()}) if positions else data
        shape = current.surface(faces)
        polygons = shape.polygons()
        source_rows = rim + tuple(sorted({v for f in polygons for v in f}-set(rim)))
        local = {v:i for i,v in enumerate(source_rows)}
        original = Patch(len(rim), tuple((p.x,p.y,p.z) for v in source_rows for p in (shape.data.point(v),)),
                         tuple(tuple(local[v] for v in f) for f in polygons))
        # One pairing row per plane for the whole source, not only its rims.
        pairs = axis_maps(source_maps)
        planes = tuple(
            PlaneRows(mirror.mask,frozenset(i for i,v in enumerate(source_rows) if pairs[axis].get(v)==v))
            for mirror in mirrors
            if mirror.mask in (1,2,4) and (axis := mirror.mask.bit_length()-1) in pairs)
        seated_source = (Patch(original.boundary,seated(original.points,planes),original.faces)
                         if planes and faces else None)
        def points(ring: tuple[int, ...]) -> tuple[Point, ...]:
            return tuple((p.x, p.y, p.z) for v in ring
                         for p in (placed(data, v, positions),))
        borders=tuple(points(r) for r in rings)
        first,second=borders[0],tuple(v for border in borders[1:] for v in border)
        if not faces:
            original = Patch(0,(),())
        fold_guide = (triangle_source(current,set(faces),
                                      sorted({v for f in faces for v in integer_list(data.corners(f))}))
                      if faces else None)
        # No edge can run along a mirror plane that passes between two fixed vertices.
        plane_edge = bool(faces) and any(
            min(x,y)< -MIRROR_DISTANCE and max(x,y)>MIRROR_DISTANCE
            for placed_rim in (seated(original.points[:len(rim)],(m.plane() for m in mirrors)),)
            for axis in range(3) if any(m.mask==1<<axis for m in mirrors)
            for a,b in winding for x,y in ((placed_rim[a][axis],placed_rim[b][axis]),))
        if plane_edge and status.seam_axes:
            raise geometry.CircleRetry('A fixed rim edge crosses the mirror plane.',reasons=geometry.Reason.SEAM_CROSSING)
        wanted = target_count(density,current,faces) if faces else 0.
        captured = Band(first,second,original,
                        nominal_rows(full_rows(first,second,wanted/density.factor),density.factor,len(rim)),
                        forward,winding,mirrors,tuple(tangents),border_count=len(borders),
                        seated_source=seated_source,fold_guide=fold_guide)
        if copy is None:
            best: fill_score.Rank | None = None
            target = wanted if faces else captured.rows*len(rim)/2
            failures = BandRejections()
            tried_rows: set[int] = set()
            longest = 0.
            source = current
            members = set(faces)
            @cache
            def baseline() -> source_repair.Contacts:
                return source_repair.source_contacts(source,members,deadline)
            def accept(layout: Patch, stop: float | None) -> bool:
                if status.seam_axes and not preserves_seam(layout,status.seam_axes,mirrors):
                    raise geometry.CircleRetry('A generated band face crosses a protected mirror plane.',
                                               reasons=geometry.Reason.SEAM_CROSSING)
                return source_repair.layout_clear(source,rim,members,layout,stop,baseline)
            scan = status.scan
            extra = (range(captured.rows-2,0,-1) if scan is Scan.LOOSER else
                     range(captured.rows+2,131072//len(rim)+1) if scan is Scan.DENSER else range(0))
            h0=captured.rows
            levels=list(dict.fromkeys((h0,h0-1,h0+1)))
            # Only a Density request, which counts from the replaced faces, scores the count.
            counted=status.inset_density and density.reference is Reference.SOURCE
            physical=counted and scan is Scan.EXACT
            if physical:
                levels=list(dict.fromkeys((h0,(3*h0+1)//2,max(1,h0//2),2*h0,h0+1,h0-1,1)))
            flow_context = source_repair.outside(source,rim,members,deadline,rings) if members else Outside((),())
            alternate = alternate_rows and requested_rows is not None and len(borders)==2
            strips = (status.inset_density and len(rings)==2 and requested_rows is None
                      and bool(members) and not baseline())
            nominal_trials = 0
            wider_trials: int | None = None
            maximum = 131072//len(rim)
            # A band that swells between its borders can need more rows than they suggest to
            # meet the Surface Fit Target.
            finer = ([h for h in ((3*h0+1)//2,2*h0,3*h0,4*h0) if h<=maximum]
                     if meet_target and scan is Scan.EXACT and requested_rows is None and faces else [])
            finer_trials = range(0)
            def add_finer(rows: list[int]) -> range:
                """Append the finer counts missing from `rows`, returning their trial range."""
                added = list(dict.fromkeys(h for h in finer if h not in rows))
                rows.extend(added)
                return range(len(rows)-len(added),len(rows))
            if strips:
                nominal = [h for h in levels if 1<=h<=maximum] if scan is Scan.EXACT else []
                finer_trials = add_finer(nominal)
                nominal_trials = len(nominal)
                lower = range(h0,0,-1) if scan is not Scan.DENSER else range(0)
                levels = list(dict.fromkeys(chain(nominal,lower)))
                if scan is Scan.DENSER or scan is Scan.EXACT and widen:
                    if scan is Scan.EXACT:
                        wider_trials = len(levels)
                    seen = set(levels)
                    levels.extend(h for h in range(h0,maximum+1) if h not in seen)
                extra = range(0)
            else:
                finer_trials = add_finer(levels)
            neighbor_fitted = False
            sector_search = (None if not strips or mirrors or not sector_rims(rings) else sectors)
            scoring = FitSurface.capture(source,members) if members else None
            # A band shaped another way is not compared with its source.
            compared = scoring.source if meet_target and scoring is not None else None
            asked = replace(fill_score.Request.coarseness(density.spacing,0. if compared is None else compared.unit),
                            faces=target if counted else None,
                            range=None if interval is None else interval.counts(len(faces)))
            def band_score(proposal: Patch) -> fill_rating.Rated:
                rating=fill_rating.rated(compared,proposal,flow_context,asked,deadline)
                if fold_guide is not None and compared is None:
                    # The guide finishing checks folds with decides here too. A scored band was
                    # already measured against it.
                    folded=fill_rating.folded(proposal,fold_guide,deadline)
                    rating=replace(rating,rank=replace(rating.rank,
                        fit=fill_score.Fit(rating.rank.fit.excess,folded)))
                return rating
            def finish_sectors(made: Fitted) -> Fitted:
                """Check a sector fill and clear its folds, as strips are when they are placed. It
                stands as it was when time runs out (native `Band::finish_sectors`)."""
                try:
                    layout = captured.project(made.layout,None,deadline)
                    if layout.points!=made.layout.points or layout.faces!=made.layout.faces:
                        made = Fitted(layout,True,None)
                    if made.rank is not None and not made.rank.fit.folded:
                        return made
                    unfolded = captured.unfold(made.layout,lambda layout: accept(layout,deadline),deadline)
                    if not unfolded.folded:
                        made = Fitted(unfolded.layout,False,band_score(unfolded.layout))
                except geometry.CalculationLimit:
                    status.search_limited = True
                return made
            # Accept First Found takes the first valid placement, as it does for disks.
            placement = band_score if compared is not None and not fill_refinement.first_only.get() else None
            # Sector fills cut the band into disks. They serve any number of borders, so they are the
            # only fills of a band with more than two and the last resort of one with two.
            sector_band = SectorBand(rings,tuple(sorted(faces)),original,seated_source or original,winding,mirrors,
                                     (requested_rows or 1)-1 if len(rings)>2 else 0)
            def cut(search: SectorSearch, until: float | None) -> Contender:
                return search(source,sector_band,density,target,asked,scan,status.seam_axes,compared,
                              lambda layout: accept(layout,until),flow_context,until)
            trials: Iterable[int]
            if len(rings)>2:
                trials = ()
            elif requested_rows is None:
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
            # The sector search beside the strip ran to its end and found nothing.
            sectors_exhausted = False
            for trial,h in enumerate(trials):
                if trial>=(len(levels) if wider_trials is None else wider_trials) and result.layout is not None:
                    break
                # A folding best keeps the planned levels going to the deadline: finishing would refuse it.
                publishable = best is not None and not best.fit.folded
                fits = best is not None and best.clean
                if strips and publishable and (fill_refinement.first_only.get()
                        or (fits or trial>=finer_trials.stop)
                        and neighbor_fitted and fill_refinement.finished()):
                    status.search_limited |= not fill_refinement.first_only.get()
                    break
                now = monotonic()
                if publishable and deadline is not None and deadline-now<2*longest:
                    status.search_limited = True
                    break
                if trial in finer_trials and (result.layout is None or fits):
                    continue
                if h<=0 or h*len(rim)>131072 or h in tried_rows:
                    continue
                tried_rows.add(h)
                attempt: float | None = (deadline-longest/2 if deadline is not None and result.layout is not None
                           else deadline)
                # On a Density walk give nearby row counts a chance before exhausting
                # every correspondence on one count. Fields are shared across counts.
                if strips and attempt is not None and trial+1 < len(levels):
                    attempt = now + (attempt-now)/min(3,len(levels)-trial)
                rejected = failures.counts.copy()
                band = replace(captured,rows=h)
                def admit(layout: Patch) -> bool:
                    return accept(layout,attempt)
                outcomes: list[Outcome]
                if sector_search is not None:
                    # Strips need a count target on a non-empty source, which builds the flow.
                    search,sector_search = sector_search,None
                    placements = band.strips(attempt,admit,failures,rate=placement)
                    # The sector search serves every row count, so later strip attempts do not
                    # repeat it.
                    raced = race(placements,lambda until: cut(search,until),deadline,status)
                    outcomes,sectors_exhausted = raced.outcomes,raced.exhausted
                else:
                    try:
                        outcomes = [Outcome(band.plan(attempt,admit,failures,rate=placement),False)]
                    except (geometry.CalculationLimit,geometry.CircleRetry) as error:
                        outcomes = [Outcome(error,False)]
                stop = False
                for outcome in outcomes:
                    proposal = outcome.result
                    if proposal is None or isinstance(proposal,geometry.CalculationLimit):
                        candidate_audit.refusal('refused band rows',failures.counts-rejected,
                                                rows=h,timed_out=proposal is not None)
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
                    count = len(proposal.layout.faces)
                    # An empty bridge replaces no faces, so it has no density to measure.
                    if faces and density_policy.distance(count*density.factor/target,density.factor,scan) is None:
                        failures.record('The fitted density was outside the requested direction.')
                        continue
                    neighbor_fitted |= outcome.from_sectors or trial>=nominal_trials
                    if alternate:
                        status.fitted_loops = h-1
                        result.layout = proposal.layout
                        stop = True
                        break
                    if outcome.from_sectors:
                        # Sector fills come from another generator; strips are repaired as placed.
                        try:
                            proposal = finish_sectors(proposal)
                        except geometry.CircleRetry as error:
                            failures.add(error)
                            continue
                    try:
                        rating = proposal.rating or band_score(proposal.layout)
                    except geometry.CalculationLimit:
                        # A layout cut short by the deadline still stands in for none.
                        status.search_limited = True
                        if result.layout is None:
                            result.layout = proposal.layout
                        stop = True
                        break
                    if best is None or rating.rank<best:
                        best,result.layout = rating.rank,rating.assessed(proposal.layout,'band')
                if stop:
                    break
                longest=max(longest,monotonic()-now)
            if result.layout is None and faces and sectors is not None and (len(rings)>2 or requested_rows is None):
                try:
                    found = Contender(None,False) if sectors_exhausted else cut(sectors,deadline)
                    status.search_limited |= found.stopped and not fill_refinement.first_only.get()
                    if found.fit is None:
                        if found.stopped:
                            raise geometry.CalculationLimit('fitting band sectors')
                        raise geometry.CircleRetry(
                            'A border edge crosses the mirror plane. A region with several borders needs a '
                            + 'vertex there. Split that edge or turn off the mirror.' if plane_edge else
                            'No way of cutting the region into simple pieces gave a fill that joins its borders.')
                    joined = finish_sectors(found.fit)
                    result.layout = joined.layout
                    rating = joined.rating or band_score(joined.layout)
                    best,result.layout = rating.rank,rating.assessed(joined.layout,'band sectors')
                except geometry.CircleRetry as error:
                    failures.add(error)
                except geometry.CalculationLimit as error:
                    if result.layout is None:
                        interrupted = interrupted or error
                    else:
                        status.search_limited = True
            if best is not None:
                result.level = best.level()
            if result.layout is None:
                if interrupted is not None:
                    interrupted.diagnostic = '\n'.join(filter(None,(interrupted.diagnostic,
                        band_attempts(rings,tried_rows),failures.details())))
                    raise interrupted
                raise geometry.CircleRetry(f'Topopatch found no fill that joins all {band_attempts(rings,tried_rows)}',
                                           failures.details(),reasons=failures.reasons)
        else:
            mask,layout = copy.mask,copy.layout
            flipped = [tuple(-x if mask & (1<<i) else x for i,x in enumerate(p)) for p in layout.points]
            fit = Patch.from_geometry(len(rim),[*first,*second,*flipped[len(rim):]],
                [candidate_symmetry.reversed_winding(f) if mask.bit_count()%2 else f for f in layout.faces])
            result.layout = captured.project(fit,None,deadline,repairs=False)
        return result
    except BaseException:
        result.free()
        raise
