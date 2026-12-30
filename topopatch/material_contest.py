# SPDX-License-Identifier: CC0-1.0
"""The material contest (Python Code Only), a port of native `material_disk.rs`.

A disk whose faces carry several materials is filled by refilling each material domain
inside its own border, so the material curves keep their samples; the assembled set of
generated domains competes with whole-disk fills whose curves are re-traced across them,
with parity-repaired and resampled domains, a flat cap and, for Density, strip layouts.
One joint ranking (`admitted_layout`, native `material_layout.rs`) picks the winner
against the fan outside the rim.

Native runs the producers together on coordinator threads and offers their results in
job order. Here they run one after another, each with the whole deadline, and are
offered in the same order, except that an odd material domain's fixed grid runs first:
later producers may not get their turn before the deadline. Only a timeout or that order
deciding between equally ranked layouts can make the two settings differ.
"""
from . import candidate_audit
from collections import defaultdict, deque
from collections.abc import Callable, Sequence
from typing import Final, Protocol
from dataclasses import dataclass, replace
from itertools import pairwise
from math import dist, inf, isfinite, log, pi, sqrt, tan
from time import monotonic
from types import MappingProxyType
import numpy as np
from mathutils import Vector
from . import (batch_boundary, batch_face_checks, batch_patch, batch_surface_rows, density_policy, fill_rating, fill_refinement, fill_score,
               geometry, material_crossings, material_flow, material_strips, mesh_snapshot,
               source_repair, surface)
from .adaptive_topology import Geometry, Outside, Patch, Point, SlottedLayout
from .batch_arrays import AxisMap, Maps as Maps, MirrorRows, UNPAIRED, Unpaired, frozen
from .batch_band_layout import RimMaps, layout_maps
from .batch_data import MeshData, integer_list, replacing_together
from .batch_surface_rows import cap, coarsen_material, grid_corners, rounded, unfolded, unfolded_cells
from .candidate_symmetry import preserves_seam, reflection_maps
from .disk_partners import coordinates, generated_maps
from .fill_settings import AUTOMATIC, Automatic, Coarseness, FaceTarget, Level, Loops, Reference, Scan, row_spacing
from .geometry_core import area, check_deadline, triangle_indices
from .fill_score import dot, sub
from .material_crossings import Layout
from .material_plan import (DomainRefusal, domain_loops, face_edges, missing_rim_refusal, odd_material_border,
                            unmatched_vertex)
from .patch_intersections import triangles_clear
from .row_mesh import edge
from .symmetry import MIRROR_DISTANCE
from . import material_contours
from .surface import project_rows
from .adaptive_input import Graph

@dataclass(frozen=True, slots=True)
class JoinedInput:
    """An offered whole-disk layout, the audit records it was built from and the coarseness
    levels of its fitted parts (native `JoinedInput`)."""
    layout: Layout
    parents: tuple[candidate_audit.Candidate,...] = ()
    levels: tuple[Level,...] = ()


@dataclass(frozen=True, slots=True)
class Joined:
    """Layouts one producer offers and whether its search was time-limited (native `Joined`)."""
    inputs: list[JoinedInput]
    limited: bool


@dataclass(frozen=True, slots=True)
class Piece:
    """One material domain's layout: the source vertex of each of its leading border points,
    its points (the border first) and its faces (native `material_layout::Piece`)."""
    boundary: tuple[int,...]
    points: tuple[Point,...]
    faces: tuple[tuple[int,...],...]


@dataclass(frozen=True, slots=True)
class DomainPieces:
    """A material domain's source faces, the proposal that may replace them, and its slot
    (native `DomainPieces`)."""
    original: Piece
    proposal: Piece
    slot: int


@dataclass(frozen=True, slots=True)
class CopyKey:
    """A domain's material slot and border vertices, which identify a reflected copy
    (native `CopyKey`)."""
    slot: int
    border: frozenset[int]


@dataclass(frozen=True, slots=True)
class Reflection:
    """The piece a reflected piece copies and the mask that reflects it (native `Reflection`)."""
    parent: int
    mask: int


@dataclass(frozen=True, slots=True)
class BorderImage:
    """A domain border's image under a mirror mask (native `BorderImage`)."""
    mask: int
    border: list[int]


@dataclass(frozen=True, slots=True)
class Refittable:
    """A domain a Density walk can fit again to another share: its piece, members, border and
    the masks that fix the border (native `Refittable`)."""
    piece: int
    members: list[int]
    border: tuple[int,...]
    fixed: tuple[int,...]


@dataclass(slots=True)
class Share:
    """A domain family's fitted face count and the share of the target it wanted (native `Share`)."""
    made: float = 0.
    wanted: float = 0.


@dataclass(frozen=True, slots=True)
class DiskFit:
    """A fitted domain or disk, the coarseness it used and whether its search was time-limited
    (native `DiskFit`)."""
    layout: Patch
    level: Level | None
    limited: bool


@dataclass(frozen=True, slots=True)
class Chosen:
    """The chosen material fill, whether its search was limited and the coarseness levels of
    its fitted parts (native `material_disk::Chosen`)."""
    fill: SlottedLayout
    limited: bool
    used: tuple[Level,...]


@dataclass(frozen=True, slots=True)
class MaterialBandFill:
    """The fill of a material band, whether its search was time-limited, and its cost beside
    the fills of other coarseness levels (native `MaterialBandFill`)."""
    fill: SlottedLayout
    limited: bool
    # Its cost beside the fills of other coarseness levels.
    cost: fill_score.LevelCost


@dataclass(frozen=True, slots=True)
class Admitted:
    """The joined material layout that ranked best: its index among the offered layouts, its
    fill, whether its ranking or seam refinement was time-limited, its order and its cost
    beside the fills of other coarseness levels (native `material_layout::Admitted`)."""
    index: int
    patch: Patch
    limited: bool
    order: 'JoinOrder'
    cost: fill_score.LevelCost


@dataclass(frozen=True, slots=True)
class RankedJoin:
    """The admitted layout with its slots, how it ranks, whether its ranking was limited,
    and the index of the offered layout it came from (native `RankedJoin`)."""
    fill: SlottedLayout
    order: 'JoinOrder'
    limited: bool
    source: int


@dataclass(frozen=True, slots=True)
class Assessed:
    """A ranked layout, carrying its audit record, and its rank (native `Assessed`)."""
    patch: Patch
    rank: fill_score.Rank


# Compared in field order: the rating, then the pole count (native `DensityRank`).
@dataclass(frozen=True, order=True, slots=True)
class DensityRank:
    """How a densified material fill ranks."""
    rating: fill_score.Rank
    poles: int


@dataclass(frozen=True, slots=True)
class DensityRating:
    """A densification rank and the audit record it was logged under (native `DensityRating`)."""
    rank: DensityRank
    link: candidate_audit.Candidate

@dataclass(frozen=True, slots=True)
class StationAction:
    """Inserting a station on every edge of one shared reflection orbit: the shortest edge,
    the domains whose parity it flips and the orbit's edges (native `material_resample` `Action`)."""
    length: float
    flips: set[int]
    orbit: list[tuple[int,int]]


@dataclass(frozen=True, slots=True)
class ParityPivot:
    """One reduced parity row and the actions that combine into it (native `Pivot`)."""
    row: set[int]
    actions: set[int]


@dataclass(frozen=True, order=True, slots=True)
class JoinOrder:
    """How a joined material layout ranks, compared in field order (native `JoinOrder`)."""
    folded: bool
    excess: float
    outside_interval: bool
    total: float
    """The cost rounded to published precision."""

    def key(self) -> candidate_audit.Key:
        return candidate_audit.Key.of(folded=float(self.folded),excess=self.excess,
                                      outside_interval=float(self.outside_interval),total=self.total)


@dataclass(frozen=True)
class Options:
    """How one disk is fitted (native `material::Options`)."""
    mode: str
    loops: Loops
    density: density_policy.DensityRequest | None
    # The face-count factor the fit aims at (`ProjectionStatus.density_search_target`).
    trial_factor: float
    # What `trial_factor` multiplies: the source's faces for a Density request alone.
    reference: Reference
    allow_tris: bool
    axes: tuple[int,...]
    coarseness: Coarseness
    # A Density request matches the source's face sizes with inset rings.
    inset: bool
    # One coarseness level compared beside others, which leaves other levels to that comparison.
    level_compared: bool = False
    walk: density_policy.WalkOrigin | None = None
    interval: density_policy.DensityBounds | None = None

    @property
    def target(self) -> FaceTarget:
        """The face count this fill aims for."""
        return FaceTarget(self.trial_factor,self.reference)

    def resampled(self, before: int, after: int) -> 'Options':
        """The same request on a source resampled from `before` faces to `after`. Factors of the
        source's face count, the walk's among them, keep the counts they stand for."""
        if self.reference is Reference.BORDER:
            return self
        def scaled(factor: float) -> float:
            return factor*before/after
        walk,interval = self.walk,self.interval
        return replace(self,trial_factor=scaled(self.trial_factor),
            walk=None if walk is None else replace(walk,station=scaled(walk.station)),
            interval=None if interval is None else density_policy.DensityBounds(
                scaled(interval.lower),scaled(interval.upper)))


class Fit(Protocol):
    """The planners one disk's domains use, supplied by `batch_region_plan`."""
    def domain(self, data: MeshData, border: tuple[int,...], members: set[int],
               masks: tuple[int,...], selected: set[int] | None, options: Options,
               deadline: float | None) -> DiskFit:
        """One domain's fill, the coarseness it used and whether it was cut short."""
        ...

    def band(self, data: MeshData, loops: list[list[int]], members: set[int],
             fixed: dict[int,dict[int,int]], maps: Maps, options: Options, rows: int | None,
             deadline: float | None) -> DiskFit:
        """A domain bounded by several loops, its loops first in order. `fixed` pairs its
        border vertices under each mask, by the captured `maps`."""
        ...


def adaptive_domain(data: MeshData, border: tuple[int,...], members: set[int], masks: tuple[int,...],
                    options: Options, deadline: float | None) -> DiskFit:
    """One disk domain filled as Adaptive does (native `material_fit`)."""
    # Adaptive domains are surface rows on the source, or the odd-rim inset.
    spacing = row_spacing(options.coarseness)
    level = spacing if options.density is None else None
    factor = None if options.density is None else options.trial_factor
    if options.allow_tris and len(border)%2:
        target = None if factor is None else factor*len(members)
        odd = batch_surface_rows.odd_inset(data,border,members,AUTOMATIC,masks,
            options.axes,deadline,target)
        return DiskFit(odd.inset.layout,level,odd.limited)
    frame = batch_patch.plane([data.point(v) for v in border],set(border))
    center, normal = frame.center, frame.normal
    token=batch_surface_rows.row_interval.set(options.interval)
    unfitted: geometry.CircleRetry | geometry.CalculationLimit = geometry.CircleRetry(
        'No tested layout fits this material region.')
    try:
        rows = batch_surface_rows.build(data,border,members,center,normal,[],masks,options.axes,
                                        factor,spacing,deadline)
    except (geometry.CircleRetry,geometry.CalculationLimit) as error:
        rows,unfitted=None,error
    finally:
        batch_surface_rows.row_interval.reset(token)
    if rows is not None:
        return DiskFit(rows.layout,level,False)
    # An inset grid stands in for refused rows, as on a whole disk. Toward a face
    # count it starts from its cap (native `material_disk.rs`).
    try:
        grid = batch_surface_rows.manual_inset(data,border,members,True,
            AUTOMATIC if factor is None else 0,masks,
            options.axes,deadline,options.allow_tris).layout
        if factor is not None:
            grid = batch_surface_rows.retarget_cap(data,border,members,grid,
                factor*len(members),masks,options.axes,deadline)
    except geometry.CircleRetry as error:
        if (str(unfitted)==batch_face_checks.ROWS_FACE_FAILURE
                and batch_face_checks.summarize(error,batch_face_checks.INSET_FACE_FAILURE)
                is not error):
            raise geometry.CircleRetry(batch_face_checks.ADAPTIVE_FACE_FAILURE) from error
        raise unfitted from error
    return DiskFit(grid,None,isinstance(unfitted,geometry.CalculationLimit))


@dataclass
class Prepared:
    """The refilled domains of one disk, assembled into whole layouts."""
    # The unchanged source, which is never offered, then each assembled fill.
    layouts: list[Layout]
    # The pieces each layout replaced.
    choices: list[list[int]]
    # The coarseness each piece's fill used.
    levels: list[Level | None]
    # The first odd material border.
    odd: DomainRefusal | None
    # A domain fill was built, even one identical to its source faces.
    built: bool
    missing_rim: DomainRefusal | None
    region_failure: geometry.CircleRetry | None
    limited: bool
    # Each piece's audit record.
    evidence: tuple[candidate_audit.Candidate | None,...]

    def generated(self) -> list[JoinedInput]:
        return [JoinedInput(layout,tuple(link for i in choice if (link:=self.evidence[i]) is not None),
                            tuple(level for i in choice if (level:=self.levels[i]) is not None))
                for layout,choice in zip(self.layouts,self.choices,strict=True) if choice]


class ReflectionMismatch(geometry.CircleRetry):
    """No ranked layout matched the mirror (native `ReflectionError`)."""


def material_seam_vertices(layout: Patch, slots: tuple[int,...]) -> tuple[int,...]:
    owners: dict[tuple[int,int],int]={}
    fixed: set[int]=set()
    for f,slot in zip(layout.faces,slots,strict=True):
        for a,b in zip(f,f[1:]+f[:1],strict=True):
            key=min(a,b),max(a,b)
            if owners.setdefault(key,slot)!=slot:
                fixed.update((a,b))
    return tuple(sorted(fixed))


SEAM_SLIDE: Final = .25  # How far along a segment of a material border a vertex may slide.


def slide_on_seams(layout: Patch, slots: tuple[int,...], moved: list[Vector]) -> tuple[Point,...]:
    """`moved` with each vertex on a material border put back onto that border: to the nearest
    place on its two segments, no farther than `SEAM_SLIDE` along either. Border ends and
    junctions return to their own places (native `slide_on_seams`)."""
    owners: dict[tuple[int,int],set[int]] = defaultdict(set)
    for face,slot in zip(layout.faces,slots,strict=True):
        for a,b in face_edges(face):
            owners[min(a,b),max(a,b)].add(slot)
    seam: dict[int,list[int]] = defaultdict(list)
    for (a,b),found in sorted(owners.items()):
        if len(found)>1:
            seam[a].append(b)
            seam[b].append(a)
    points: list[Point] = [(p.x,p.y,p.z) for p in moved]
    for v,neighbors in seam.items():
        own = Vector(layout.points[v])
        points[v] = layout.points[v]
        if len(neighbors)!=2:
            continue
        nearest = (own-moved[v]).length
        for u in neighbors:
            along = Vector(layout.points[u])-own
            if along.length_squared==0.:
                continue
            place = own+along*min(SEAM_SLIDE,max(0.,(moved[v]-own).dot(along)/along.length_squared))
            if (place-moved[v]).length<nearest:
                nearest,points[v] = (place-moved[v]).length,(place.x,place.y,place.z)
    return tuple(points)


def material_reflect(points: tuple[Point,...], faces: tuple[tuple[int,...],...],
                     mask: int) -> Geometry:
    sx,sy,sz = (-1. if mask & (1<<axis) else 1. for axis in range(3))
    reflected = tuple((sx*x,sy*y,sz*z) for x,y,z in points)
    if mask.bit_count()%2:
        faces = tuple((face[0],*reversed(face[1:])) for face in faces)
    return Geometry(reflected,faces)


def material_assemble(ring: Sequence[int], positions: dict[int,Point],
                      pieces: list[DomainPieces],
                      choices: list[list[int]]) -> list[Layout]:
    """One whole-disk layout per choice: a domain uses its proposal when the choice names
    it and its source faces otherwise. Border vertices are shared by source index."""
    layouts: list[Layout] = []
    for choice in choices:
        ids = {v:i for i,v in enumerate(ring)}
        points = [positions[v] for v in ring]
        polygons: list[tuple[int,...]] = []
        slots: list[int] = []
        for i,domain in enumerate(pieces):
            piece = domain.proposal if i in choice else domain.original
            boundary,faces = piece.boundary,piece.faces
            local: list[int] = []
            for j,p in enumerate(piece.points):
                if j<len(boundary):
                    key = boundary[j]
                    if key not in ids:
                        ids[key] = len(points)
                        points.append(positions[key])
                    local.append(ids[key])
                else:
                    local.append(len(points))
                    points.append(p)
            polygons.extend(tuple(local[v] for v in face) for face in faces)
            slots.extend([domain.slot]*len(faces))
        layouts.append(Layout(tuple(points),tuple(polygons),tuple(slots)))
    return layouts


def offer(layouts: list[JoinedInput], fitted: list[int], offered: JoinedInput) -> int:
    """Add a generated layout, or its audit records to the equal one already offered. An
    unfitted equal, such as the source, takes over its levels too (native `offer`)."""
    index = next((i for i,known in enumerate(layouts) if known.layout==offered.layout),len(layouts))
    if index==len(layouts):
        layouts.append(offered)
    elif index in fitted:
        layouts[index] = replace(layouts[index],parents=layouts[index].parents+offered.parents)
    else:
        layouts[index] = replace(offered,parents=offered.parents+layouts[index].parents)
    if index not in fitted:
        fitted.append(index)
    return index


def target_width(source: Layout, target: float) -> float:
    """The edge length of `target` square faces covering the source's area."""
    points,faces = source.points,source.faces
    total = 0.
    for face in faces:
        s = [0.,0.,0.]
        o = points[face[0]]
        for a,b in pairwise(face[1:]):
            p,q = points[a],points[b]
            u = (p[0]-o[0],p[1]-o[1],p[2]-o[2])
            w = (q[0]-o[0],q[1]-o[1],q[2]-o[2])
            s[0] += u[1]*w[2]-u[2]*w[1]
            s[1] += u[2]*w[0]-u[0]*w[2]
            s[2] += u[0]*w[1]-u[1]*w[0]
        total += sqrt(s[0]*s[0]+s[1]*s[1]+s[2]*s[2])*.5
    return max(sqrt(total/max(target,1.)),1e-12)


def seated_point(point: Point, vertex: int | None, fixed: dict[int,dict[int,int]],
                 axes: tuple[int,...]) -> Point:
    """`point` with the planes its source vertex is paired with itself across set to 0."""
    held = {axis for axis in axes if vertex is not None and fixed.get(1<<axis,{}).get(vertex)==vertex}
    x,y,z = point
    return 0. if 0 in held else x,0. if 1 in held else y,0. if 2 in held else z


def contour_band(data: MeshData, loops: Sequence[Sequence[int]], faces: Sequence[int], count: int,
                 inset: bool, deadline: float | None) -> material_contours.ContourMesh | None:
    """`count` rows between a two-loop domain's rims, if the rims can take them."""
    first,second = ([source_repair.source_point(data,v) for v in loop] for loop in loops)
    return material_contours.contour_rows(first,second,count,inset,surface.region_surface(data,faces).tree,deadline)


def prepare_materials(data: MeshData, ring: tuple[int,...], faces: frozenset[int], fit: Fit,
                      slots: Sequence[int], masks: tuple[int,...], maps: Maps,
                      selected: set[int] | None, options: Options, deadline: float | None,
                      regular_islands: bool, band_rows: int | None,
                      source_only: bool) -> Prepared:
    """Refill every material domain inside its border and assemble the whole fill.

    Every domain needs a fresh candidate before the combined fill can publish; another
    domain's old faces are temporary geometry here, and the assembled result is checked
    against the actual retained mesh.
    """
    ids = sorted(faces)
    rows = [integer_list(data.corners(f)) for f in ids]
    def point(v: int) -> Point:
        return source_repair.source_point(data,v)
    # A domain with an inadmissible source face must be rebuilt before a separately
    # valid proposal can change the density of another domain.
    complete = True
    copies: dict[CopyKey,Piece] = {}
    reflected: dict[CopyKey,candidate_audit.Candidate | None] = {}
    # The reflections of disks without a fill.
    unfilled: set[CopyKey] = set()
    evidence: list[candidate_audit.Candidate | None] = []
    pieces: list[DomainPieces] = []
    odd: DomainRefusal | None = None
    missing_rim: DomainRefusal | None = None
    region_failure: geometry.CircleRetry | None = None
    levels: list[Level | None] = []
    built = False
    limited = False
    # The Inset modes offer only the fill of every domain.
    require_all = options.mode in ('CONCENTRIC','CONCENTRIC_GRID')
    areas = ([area([data.point(v) for v in row]) for row in rows]
             if not source_only and options.density is not None else [])
    total_area = sum(areas)
    domains = domain_loops(rows,slots,deadline)
    def area_of(members: Sequence[int]) -> float:
        return sum(areas[i] for i in members)
    def wanted_options(members: Sequence[int], wanted: float) -> Options:
        """A domain aiming for `wanted` faces."""
        factor = max(wanted,1.)/len(members)
        return replace(options,density=density_policy.DensityRequest(factor,Scan.EXACT),trial_factor=factor,
                       reference=Reference.SOURCE)
    def share(members: Sequence[int]) -> float:
        """The domain's share of the target, by area."""
        return len(ids)*options.trial_factor*area_of(members)/total_area
    def domain_options(members: list[int]) -> Options | None:
        return None if total_area<=0 else wanted_options(members,share(members))
    copy_of: dict[CopyKey,Reflection] = {}
    refittable: list[Refittable] = []
    piece_members: list[list[int]] = []
    reflections: list[Reflection | None] = []
    with replacing_together(data,faces):
        for found in domains:
            members,loops = found.members,found.loops
            local = domain_options(members)
            domain = options if local is None else local
            border = list(loops[0]) if len(loops)==1 else []
            band = len(loops)>=2
            check_deadline(deadline,'refilling material regions')
            vertices: list[int] = []
            indices: dict[int,int] = {}
            old_faces: list[tuple[int,...]] = []
            for i in members:
                face: list[int] = []
                for v in rows[i]:
                    if v not in indices:
                        indices[v] = len(vertices)
                        vertices.append(v)
                    face.append(indices[v])
                old_faces.append(tuple(face))
            old = Piece(tuple(vertices),tuple(map(point,vertices)),tuple(old_faces))
            slot = slots[members[0]]
            link=None
            reflection: Reflection | None = None
            proposal = old
            level: Level | None = None
            members_faces = [ids[i] for i in members]
            if len(border)<3 and not band and missing_rim is None:
                if loops:
                    boundary = tuple(v for loop in loops for v in loop)
                else:
                    edges_found = batch_boundary.Facts.capture(data,set(members_faces)).boundary
                    boundary = tuple(sorted({v for e in edges_found for v in batch_boundary.ends(data,e)}))
                missing_rim = DomainRefusal(slot,len(members_faces),boundary)
            if odd is None and sum(len(loop) for loop in loops)%2==1:
                odd = DomainRefusal(slot,len(members_faces),tuple(v for loop in loops for v in loop))
            if source_only:
                evidence.append(None)
                pieces.append(DomainPieces(old,old,slot))
                piece_members.append(members)
                reflections.append(None)
                levels.append(None)
                complete = False
                continue
            border_missing = len(border)<3 and not band
            key = CopyKey(slot,frozenset(border))
            if band:
                border = [v for loop in loops for v in loop]
                boundary_set = set(border)
                def mapped(v: int, mask: int) -> int | Unpaired:
                    w = v
                    for entry in maps:
                        if mask & (1<<entry.axis):
                            image = entry.map.at(w)
                            if image is UNPAIRED:
                                return UNPAIRED
                            w = image
                    return w
                fixed: dict[int,dict[int,int]] = {}
                for mask in masks:
                    pairs = {v:w for v in border if (w:=mapped(v,mask)) is not UNPAIRED and w in boundary_set}
                    if len(pairs)==len(boundary_set):
                        fixed[mask]=pairs
                requested = band_rows
                if requested is None and require_all:
                    full = surface.target_count(replace(domain.target,factor=1.),data,members_faces)
                    requested = (max(1,rounded(2*full/len(border)))
                                 if domain.loops is AUTOMATIC else domain.loops+1)
                compact = None
                excess = 0.
                if requested is not None and len(loops)==2:
                    compact = contour_band(data,loops,members_faces,requested,
                                           domain.mode=='CONCENTRIC',deadline)
                    if compact is not None and domain.axes and not preserves_seam(
                            Patch(len(border),tuple(seated_point(
                                p,border[i] if i<len(border) else None,fixed,domain.axes)
                                for i,p in enumerate(compact.points)),tuple(compact.quads)),domain.axes):
                        compact = None
                    if compact is not None:
                        # A row count estimated from the face count may be too low to follow the
                        # surface. The band builder adds rows until it does, so such a contour
                        # band is only its fallback.
                        if band_rows is None and domain.loops is AUTOMATIC and not fill_refinement.first_only.get():
                            excess = surface.FitSurface(surface.region_surface(data,members_faces)).excess(
                                Patch(len(border),tuple(compact.points),tuple(compact.quads)),deadline)
                        # The join records its domains' generators as its parents.
                        link = candidate_audit.assess('material contours',len(border),compact.points,
                            compact.quads,candidate_audit.Parameters(surface.surface_tolerance.get(),
                            fill_score.surface_fit_weight.get(),None),candidate_audit.terms(rows=requested,excess=excess),
                            candidate_audit.Key.of(rows=requested),(),[slot]*len(compact.quads))
                fallback = (None if compact is None or excess<=0. else
                            Piece(tuple(border),tuple(compact.points),tuple(compact.quads)))
                if compact is not None and fallback is None:
                    proposal = Piece(tuple(border),tuple(compact.points),tuple(compact.quads))
                    built = True
                else:
                    if len(loops)>2:
                        ring_count = None if domain.loops is AUTOMATIC else domain.loops+1
                    else:
                        ring_count = domain.loops+1 if domain.loops is not AUTOMATIC and require_all else None
                    try:
                        plan = fit.band(data,loops,set(members_faces),fixed,maps,domain,ring_count,deadline)
                    except geometry.CalculationLimit as error:
                        limited = True
                        if fallback is None:
                            DomainRefusal(slot,len(members_faces),tuple(border)).record(error)
                            complete = False
                        else:
                            proposal = fallback
                            built = True
                    except geometry.CircleRetry as error:
                        if fallback is not None:
                            proposal = fallback
                            built = True
                        else:
                            refused = DomainRefusal(slot,len(members_faces),tuple(border))
                            refused.record(error)
                            if region_failure is None:
                                region_failure = refused.error(str(error),error)
                            complete = False
                    else:
                        link=plan.layout.evidence
                        proposal = Piece(tuple(border),plan.layout.points,plan.layout.faces)
                        built = True
                        level = plan.level
                        limited |= plan.limited
            elif key in copies:
                # A reflected copy shares its parent's fit, whose coarseness is counted once.
                link=reflected[key]
                reflection = copy_of[key]
                proposal = copies[key]
            elif key in unfilled:
                complete = False
            elif len(border)>=3:
                images: list[BorderImage] = []
                fixed_masks: list[int] = []
                for mask in masks:
                    image = list(border)
                    for entry in maps:
                        if mask & (1<<entry.axis):
                            for k,v in enumerate(image):
                                w = entry.map.at(v)
                                if w is UNPAIRED:
                                    raise unmatched_vertex(vertex=v)
                                image[k] = w
                    if frozenset(image)==key.border:
                        fixed_masks.append(mask)
                    else:
                        images.append(BorderImage(mask,image))
                fit_options = domain
                gridded = regular_islands and not require_all and all(v not in ring for v in border)
                if gridded:
                    fit_options = replace(domain,mode='GRID',density=None)
                try:
                    fitted_domain = fit.domain(data,tuple(border),set(members_faces),
                                               tuple(fixed_masks),selected,fit_options,deadline)
                except (geometry.CalculationLimit,geometry.CircleRetry) as error:
                    refused = DomainRefusal(slot,len(members_faces),tuple(border))
                    refused.record(error)
                    if isinstance(error,geometry.CalculationLimit):
                        limited = True
                    elif region_failure is None:
                        region_failure = refused.error(str(error),error)
                    unfilled.update(CopyKey(slot,frozenset(image.border)) for image in images)
                    complete = False
                else:
                    layout = fitted_domain.layout
                    limited |= fitted_domain.limited
                    level = fitted_domain.level
                    for image in images:
                        mirrored = material_reflect(layout.points,layout.faces,image.mask)
                        copy = CopyKey(slot,frozenset(image.border))
                        reflected[copy]=layout.evidence
                        copies[copy] = Piece(tuple(image.border),mirrored.points,mirrored.faces)
                        copy_of[copy] = Reflection(len(pieces),image.mask)
                    if not gridded and local is not None:
                        refittable.append(Refittable(len(pieces),members,tuple(border),tuple(fixed_masks)))
                    link=layout.evidence
                    proposal = Piece(tuple(border),layout.points,layout.faces)
                    built = True
            if border_missing:
                complete = False
            evidence.append(link)
            pieces.append(DomainPieces(old,proposal,slot))
            piece_members.append(members)
            reflections.append(reflection)
            levels.append(level)
    base = len(pieces)
    def family(piece: int) -> int:
        reflection = reflections[piece]
        return piece if reflection is None else reflection.parent
    # A Density walk bounds the joined fill. Each domain aims at its share of the target
    # by area, but all of a domain's usable fills can lie far from its share (624
    # faces against a share of about 500, for example),
    # and the join then misses the interval while the other domains meet theirs. Hold the
    # domain that missed its share by the largest ratio and fit the others again to share
    # what remains. The joins that mix these fills with the first ones are ranked with the
    # rest (native `prepare_materials`).
    alternative: list[int | None] = [None]*base
    extra: list[DomainPieces] = []
    if (complete and total_area>0 and refittable and options.walk is not None
            and options.interval is not None):
        lo,hi = options.interval.lower,options.interval.upper
        def made(piece: int) -> int:
            return len(pieces[piece].proposal.faces)
        # The walk also tries targets outside its interval; refitting toward one of those
        # cannot bring the join inside.
        if lo<=options.trial_factor<hi and not lo<=sum(made(p) for p in range(base))/len(ids)<hi:
            missed: dict[int,Share] = {}
            for piece in range(base):
                entry = missed.setdefault(family(piece),Share())
                entry.made += made(piece)
                entry.wanted += share(piece_members[piece])
            # The last of equal misses, as Rust's `max_by` keeps it.
            held_family,worst = None,-inf
            for key in sorted(missed):
                family_share = missed[key]
                miss = (abs(log(family_share.made/max(family_share.wanted,1.))) if family_share.made
                        else inf)
                if miss>=worst:
                    held_family,worst = key,miss
            refit = [entry for entry in refittable if entry.piece!=held_family]
            moved_families = {entry.piece for entry in refit}
            held = sum(made(p) for p in range(base) if family(p) not in moved_families)
            moved_area = sum(area_of(piece_members[p]) for p in range(base)
                             if family(p) in moved_families)
            remaining = len(ids)*options.trial_factor-held
            for entry in refit if remaining>0 else ():
                piece,members,border = entry.piece,entry.members,entry.border
                check_deadline(deadline,'refilling material regions')
                wanted = remaining*area_of(members)/moved_area
                if abs(wanted-share(members))<.5:
                    continue
                try:
                    refitted = fit.domain(data,border,{ids[i] for i in members},entry.fixed,
                                          selected,wanted_options(members,wanted),deadline)
                except geometry.CalculationLimit:
                    limited = True
                    continue
                except geometry.CircleRetry:
                    continue
                layout = refitted.layout
                limited |= refitted.limited
                # A domain often refits to its first fill; its mixes would only repeat joins
                # already made.
                first = pieces[piece].proposal
                if layout.points==first.points and layout.faces==first.faces:
                    continue
                fitted = {piece:Piece(border,layout.points,layout.faces)}
                for copy in range(base):
                    if (reflection:=reflections[copy]) is not None and reflection.parent==piece:
                        mirrored = material_reflect(layout.points,layout.faces,reflection.mask)
                        fitted[copy] = Piece(pieces[copy].proposal.boundary,mirrored.points,mirrored.faces)
                for p,proposal in fitted.items():
                    alternative[p] = base+len(extra)
                    extra.append(DomainPieces(pieces[p].original,proposal,pieces[p].slot))
                    evidence.append(layout.evidence)
                    levels.append(refitted.level)
    # The families fitted again; each mix of first and second fits is one join, or only
    # the join of every second fit when there are more than three families.
    moved = [p for p in range(base) if reflections[p] is None and alternative[p] is not None]
    mixes = (() if not moved else range(1,1<<len(moved)) if len(moved)<=3
             else ((1<<len(moved))-1,))
    choices: list[list[int]] = [[]]
    if complete:
        choices.append(list(range(base)))
    positions = {v:point(v) for v in ring}
    for domain_pieces in pieces:
        positions.update((v,point(v)) for v in domain_pieces.original.boundary)
        positions.update((v,point(v)) for v in domain_pieces.proposal.boundary)
    layouts = material_assemble(ring,positions,pieces,choices)
    for mix in mixes:
        choice: list[int] = []
        for p in range(base):
            alternate = alternative[p]
            owner = family(p)
            bit = moved.index(owner) if owner in moved else None
            choice.append(alternate if alternate is not None and bit is not None and mix>>bit&1 else p)
        chosen = [pieces[k] if k<base else extra[k-base] for k in choice]
        layouts.extend(material_assemble(ring,positions,chosen,[list(range(base))]))
        choices.append(choice)
    return Prepared(layouts,choices,levels,odd,built,missing_rim,region_failure,limited,
                    tuple(evidence))


@dataclass(frozen=True, slots=True)
class Span:
    """A stretch of a path between two of its stations, by their places on it."""
    first: int
    last: int


@dataclass(frozen=True, slots=True)
class OfferedLayout:
    """A layout to join: how far its count is from the target, its place among those offered, itself."""
    count_error: float
    index: int
    layout: Layout


@dataclass(frozen=True, slots=True)
class JoinedLayout:
    """The best joined layout so far: its rank, its place among those offered, its fill and labels."""
    rank: fill_score.Rank
    index: int
    patch: Patch
    labels: tuple[int,...]


@dataclass(frozen=True, order=True, slots=True)
class SeamArc:
    """A seam vertex between two others, most uneven first: the negated imbalance, its place, and
    its neighbors in order of their places."""
    imbalance: float
    place: Point
    vertex: int
    ends: list[int]


@dataclass(frozen=True, slots=True)
class Placement:
    """A seam placement: its rank, every point, and the fill they make."""
    rank: fill_score.Rank
    points: list[Point]
    patch: Patch


def admitted_layout(data: MeshData, ring: tuple[int,...], members: frozenset[int],
                    layouts: list[Layout], deadline: float | None, masks: tuple[int,...],
                    target: float | None,
                    fitted: list[int], *,
                    parents: tuple[tuple[candidate_audit.Candidate,...],...] = (),
                    interval: density_policy.DensityBounds | None = None,
                    rings: Sequence[Sequence[int]] | None = None, retained: Outside | None = None,
                    mirrors: RimMaps | None = None, spacing: int = 1) -> Admitted:
    """The joined layout that ranks best against the exterior fan (native `admitted_layout`).

    Layouts nearest the Density target are joined first. Within its interval the
    score compares flow, surface fit and how rows cross the seams.
    Without a target, a domain layout then slides its seam vertices along the seam
    toward even spacing.
    """
    boundary = len(ring)
    outside_fan = (retained if retained is not None else
                   source_repair.outside(data,ring,members,deadline,rings))
    scoring = surface.FitSurface.capture(data,members)
    request = (fill_score.Request.coarseness(spacing,scoring.source.unit) if target is None else
               fill_score.Request.density(target))
    bounds = () if interval is None else candidate_audit.terms(lower=interval.lower,upper=interval.upper)
    def cost(patch: Patch, labels: tuple[int,...],stage: str, inputs: tuple[candidate_audit.Candidate | None,...]
             ) -> Assessed:
        check_deadline(deadline,'ranking material fills')
        rating=fill_rating.rated(scoring.source,patch,outside_fan,request,deadline,labels=labels,
            # Joining orders folds itself, after trying to repair them (`JoinOrder`).
            surface=fill_rating.SurfaceCheck(surface.surface_gap(patch,scoring.source,deadline),False))
        return Assessed(rating.assessed(patch,stage,inputs,labels,bounds),rating.rank)
    def folds(layout: Patch) -> bool:
        return not unfolded(layout,scoring.source,deadline,len(layout.points))
    def unfold(layout: Patch, labels: tuple[int,...]) -> Patch | None:
        """The join with its sharp folds cleared, so that it competes without them. The repair
        knows no materials, so the vertices on material borders go back onto their curves
        afterwards. None when the repair fails."""
        try:
            repaired=unfolded_cells(list(map(Vector,layout.points)),list(layout.faces),boundary,masks,
                                    scoring.source,deadline)
        except (geometry.CalculationLimit,geometry.CircleRetry):
            return None
        if repaired is None:
            return None
        trial=replace(layout,points=slide_on_seams(layout,labels,repaired))
        return trial if valid_patch(trial,check_contacts=True) and not folds(trial) else None
    def key(rank: fill_score.Rank, layout: Patch, folded: bool) -> JoinOrder:
        ratio = len(layout.faces)/len(members)
        # Finishing refuses a fold its repair cannot clear, so one that folds where the source
        # is smooth ranks after every one that does not. A fold inside the interval would
        # otherwise end the retry that looks for an unfolded fill there.
        # Resolve placement ties at mesh precision before deciding whether the seam can slide.
        return JoinOrder(folded,rank.fit.excess,interval is not None and not interval.lower<=ratio<interval.upper,
                         float(np.float32(rank.cost)))
    def level(rank: fill_score.Rank, order: JoinOrder) -> fill_score.LevelCost:
        return replace(rank.level(),fit=fill_score.Fit(order.excess,order.folded))
    validation_start = monotonic()
    def valid_patch(patch: Patch, *, check_contacts: bool) -> bool:
        corners = np.asarray([patch.points[v] for f in patch.faces for v in f],dtype=np.float32)
        offsets = np.cumsum([0,*(len(f) for f in patch.faces)],dtype=np.int32)
        return (not batch_face_checks.failures(corners,offsets,deadline)
                and (not check_contacts or triangles_clear(patch,deadline)
                     and source_repair.layout_clear(data,ring,set(members),patch,deadline)))
    partners: dict[int,tuple[tuple[int,...],...]] = {}
    ranked: list[OfferedLayout] = []
    def count_error(count: int) -> float:
        return 0. if target is None else abs(log(count/target))
    for i,layout in enumerate(layouts):
        if (len(layout.faces)!=len(layout.labels) or boundary>len(layout.points) or not layout.faces
                or any(v>=len(layout.points) for f in layout.faces for v in f)):
            raise ValueError('Invalid material layout')
        matching: tuple[tuple[int,...],...] | None
        if mirrors is not None:
            # The captured rim pairing of a band decides, not its coordinates.
            try:
                matching = layout_maps(mirrors,Patch(boundary,layout.points,layout.faces),deadline)
            except geometry.CircleRetry:
                matching = None
        else:
            matching = generated_maps(boundary,coordinates([Vector(p) for p in layout.points]),layout.faces,masks,
                                      MIRROR_DISTANCE,lambda:check_deadline(deadline,'pairing material faces'))
        if matching is not None:
            partners[i] = matching
            ranked.append(OfferedLayout(count_error(len(layout.faces)),i,layout))
    if not ranked and masks:
        raise ReflectionMismatch('No ranked material layout matches the mirror.')
    ranked.sort(key=lambda offer:offer.count_error)
    best: JoinedLayout | None = None
    best_order: JoinOrder | None = None
    longest_trial = 0.
    ranking_limited = False
    crossed_join = False
    for position,offer in enumerate(ranked):
        i,layout = offer.index,offer.layout
        started = monotonic()
        # Leave time for another validation and the final mirror check.
        if best is not None and deadline is not None and deadline-started<3*longest_trial:
            ranking_limited = True
            break
        try:
            # A failed join can take many rechecks of the entire mesh. Leave
            # other layouts and density refinement a share of the budget.
            stop = fill_refinement.fraction(deadline,.5/(len(ranked)-position)) if target is not None else deadline
            joined = source_repair.join_material(data,ring,set(members),
                Patch(boundary,layout.points,layout.faces),layout.labels,masks,partners[i],stop)
            if joined is None:
                crossed_join = True
            elif valid_patch(joined,check_contacts=False):
                assessed = cost(joined,layout.labels,"material join",parents[i] if parents else ())
                joined,rank = assessed.patch,assessed.rank
                folded=folds(joined)
                if folded and (repaired:=unfold(joined,layout.labels)) is not None:
                    assessed=cost(repaired,layout.labels,"fold repaired",(joined.evidence,))
                    joined,rank,folded = assessed.patch,assessed.rank,False
                order=key(rank,joined,folded)
                score=rank.score()
                joined=joined.assessed(candidate_audit.assess("material comparison",boundary,joined.points,
                    joined.faces,score.parameters,score.terms,order.key(),
                    (joined.evidence,),layout.labels))
                if best_order is None or order<best_order:
                    best,best_order = JoinedLayout(rank,i,joined,layout.labels),order
                    if fill_refinement.first_only.get() and target is None:
                        break
        except geometry.CalculationLimit:
            if best is None:
                if position+1<len(ranked):
                    ranking_limited = True
                    continue
                raise
            ranking_limited = True
            break
        except geometry.CircleRetry:
            pass  # One alternative that cannot be scored leaves the others competing.
        longest_trial = max(longest_trial,monotonic()-started)
    if best is None or best_order is None:
        # A fill that follows intersecting source faces inherits the intersections.
        source_repair.report_crossings(data,members,'',deadline)
        raise geometry.CircleRetry(
            'No joined material fill passed the geometry checks. An attempted fill crossed itself '
            + 'or intersected faces outside the patch.' if crossed_join else
            'The tested fills could not be joined along the material boundaries.')
    best_cost,index,base,materials = best.rank,best.index,best.patch,best.labels
    if ranking_limited:
        return Admitted(index,base,True,best_order,level(best_cost,best_order))
    if index in fitted or target is not None:
        return Admitted(index,base,False,best_order,level(best_cost,best_order))
    if deadline is not None:
        now = monotonic()
        deadline -= min(2*(now-validation_start),max(0.,deadline-now)*.5)
    points,polygons = base.points,base.faces
    try:
        maps_found = partners[index]
        owners: dict[tuple[int,int],list[int]] = defaultdict(list)
        incident: dict[int,list[int]] = defaultdict(list)
        for i,poly in enumerate(polygons):
            check_deadline(deadline,'finding material seams')
            for a,b in face_edges(poly):
                owners[min(a,b),max(a,b)].append(materials[i])
                incident[a].append(i)
        seam: dict[int,list[int]] = defaultdict(list)
        for (a,b),labels in sorted(owners.items()):
            check_deadline(deadline,'finding material seams')
            if len(labels)==2 and labels[0]!=labels[1]:
                seam[a].append(b)
                seam[b].append(a)
    except geometry.CalculationLimit:
        return Admitted(index,base,True,best_order,level(best_cost,best_order))
    def span(a: int,b: int) -> float:
        return (Vector(points[a])-Vector(points[b])).length
    def turn(coords: Sequence[Point],face: tuple[int,...],k: int) -> Vector:
        c = Vector(coords[face[k]])
        return (Vector(coords[face[(k+1)%len(face)]])-c).cross(Vector(coords[face[k-1]])-c)
    def corners_kept(face: tuple[int,...],trial: list[Point]) -> bool:
        """Every corner of the face still turns the way it did before the move."""
        return all(turn(points,face,k).dot(turn(trial,face,k))>0 for k in range(len(face)))
    best_value = best_cost
    result = base
    try:
        arcs: list[SeamArc] = []
        for v,neighbors in sorted(seam.items()):
            check_deadline(deadline,'comparing material seam spacing')
            if (v<boundary or len(neighbors)!=2 or len(incident[v])!=4
                    or any((points[m[v]],m[v])<(points[v],v) for m in maps_found)):
                continue
            ends = sorted(neighbors,key=lambda k:(points[k],k))
            left,right = (span(v,k) for k in ends)
            arcs.append(SeamArc(-abs(left-right)/max(left+right,1e-15),points[v],v,ends))
        arcs.sort()
        # Seam moves in both orders of imbalance, keeping two partial placements,
        # with at most 48 trials per order.
        for backward in (False,True) if arcs else ():
            beam = [Placement(best_cost,list(points),base)]
            attempts = 0
            for step in range(len(arcs)):
                check_deadline(deadline,'comparing material seam spacing')
                arc = arcs[-1-step if backward else step]
                v,ends = arc.vertex,arc.ends
                choices = list(beam)
                for current,parent in ((placement.points,placement.patch) for placement in beam):
                    for toward in ends:
                        if attempts>=48:
                            break
                        pairs = [(v,toward),*((m[v],m[toward]) for m in maps_found)]
                        orbit = dict(pairs)
                        if any(orbit[i]!=j for i,j in pairs):
                            continue
                        share = .25
                        for i in sorted(orbit):
                            j,ns = orbit[i],seam.get(i)
                            if (ns is None or i<boundary or len(ns)!=2 or j not in ns or len(incident[i])!=4
                                    or any(n in orbit or current[n]!=points[n] for n in ns)):
                                break
                            other = ns[1] if ns[0]==j else ns[0]
                            back,ahead = span(i,other),span(i,j)
                            if min(back,ahead)<=1e-15:
                                break
                            # Match the old corner to the new chord at its proportional arc
                            # length. Linear interpolation bounds both subsegments.
                            forward = (Vector(points[j])-Vector(points[i]))/ahead
                            prior = (Vector(points[i])-Vector(points[other]))/back
                            kink = (forward-prior).length
                            if kink>0:
                                share = min(share,.01*(back+ahead)/(ahead*kink))
                        else:
                            trial = list(current)
                            for i,j in orbit.items():
                                a,b = points[i],points[j]
                                trial[i] = (a[0]+share*(b[0]-a[0]),a[1]+share*(b[1]-a[1]),
                                            a[2]+share*(b[2]-a[2]))
                            attempts += 1
                            if not all(corners_kept(polygons[f],trial) for i in orbit for f in incident[i]):
                                continue
                            moved=cost(Patch(boundary,tuple(trial),polygons),materials,
                                       "seam movement",(parent.evidence,))
                            trial_patch,value = moved.patch,moved.rank
                            if sum(choice.rank<=value for choice in choices)>=2:
                                continue
                            if not valid_patch(trial_patch,check_contacts=True):
                                continue
                            if value<best_value:
                                best_value,result = value,trial_patch
                            choices.append(Placement(value,trial,trial_patch))
                choices.sort(key=lambda choice:choice.rank)
                beam = choices[:2]
                if attempts>=48:
                    break

    except geometry.CalculationLimit:
        ranking_limited = True
    order = replace(best_order,total=float(np.float32(best_value.cost)))
    return Admitted(index,result,ranking_limited,order,level(best_value,order))



# Every inset built kept different vertex counts on a nested region's borders.
UNEVEN_INSET = ('No inset fit with the same number of vertices on every material border. '
                + 'Try Adaptive Fill, which can change the count between borders.')


def uneven_inset(layout: Layout, rim: int, most: int, deadline: float | None) -> bool:
    """Whether an inset has more than `most` nested regions with unequal border counts. Such a
    layout is never ranked, so the audit records why it was dropped."""
    found = material_flow.mismatches(layout,rim,deadline)
    if found>most:
        candidate_audit.refusal('uneven inset',{},faces=len(layout.faces),mismatches=found,unavoidable=most)
    return found>most


@dataclass(frozen=True, slots=True)
class BandWinner:
    """The best band layout so far, as admitted and as a fill with its materials."""
    admitted: Admitted
    fill: SlottedLayout


def fit_band_materials(data: MeshData, rings: Sequence[Sequence[int]], faces: Sequence[int],
                       slots: Sequence[int], fit: Fit, mode: str, loops: Loops, density: FaceTarget,
                       spacing: int, count_rows: bool, allow_tris: bool, adaptive_density: bool, inset: bool,
                       masks: tuple[int,...], axes: tuple[int,...], mirrors: RimMaps, maps: Maps,
                       deadline: float | None) -> MaterialBandFill:
    """Join a mixed-material band's refilled domains (native `fit_band_materials`).

    `count_rows` fills each Adaptive domain with surface rows aimed at its share of the
    `density` count rather than at the Surface Fit Target. Otherwise `spacing` is the coarseness
    every domain is filled at. `inset` is set when the user chose an inset, which must keep one
    vertex count across nested material borders; the sector fitter uses inset grids for other
    interiors, which need not.

    The nominal rows compete with the one- and two-row bands, prepared in turn. A loop count
    uses only the nominal rows, and so does a band where no domain can follow the other
    counts. The best-ranked joined layout wins.
    """
    if (not rings or any(len(r)<3 for r in rings) or len(faces)!=len(slots) or not faces
            or any(a>=b for a,b in pairwise(faces)) or not isfinite(density.factor) or density.factor<=0):
        raise ValueError('Invalid material band input')
    rim = tuple(v for r in rings for v in r)
    selected = frozenset(faces)
    wanted = surface.target_count(density,data,selected)
    count_rows = count_rows and density.reference is Reference.SOURCE
    if count_rows:
        # Domains aimed at a count each take their share of the whole one.
        density = FaceTarget(wanted/len(selected),Reference.SOURCE)
    options = Options(mode=mode,loops=loops,
                      density=density_policy.DensityRequest(density.factor,Scan.EXACT) if count_rows else None,
                      trial_factor=density.factor,reference=density.reference,
                      allow_tris=allow_tris,axes=axes,coarseness=spacing,
                      inset=adaptive_density)
    target = wanted/spacing
    # Only Density asks for a face count. Otherwise it only sizes the seams.
    requested = target if count_rows else None
    rows = [integer_list(data.corners(f)) for f in faces]
    counts: list[int | None] = [None]
    if loops is AUTOMATIC:
        bands = [found for found in domain_loops(rows,slots,deadline) if len(found.loops)==2]
        # A mirror can still refuse the rows found here.
        counts += [count for count in (1,2) if any(
            contour_band(data,band.loops,[faces[i] for i in band.members],count,mode=='CONCENTRIC',deadline)
            is not None for band in bands)]
    winner: BandWinner | None = None
    region_failure: geometry.CircleRetry | None = None
    admission_failure: geometry.CircleRetry | None = None
    missing_rim: DomainRefusal | None = None
    limited = False
    for count in counts:
        try:
            parts = prepare_materials(data,rim,selected,fit,slots,masks,maps,None,options,deadline,
                                      False,count,False)
        except geometry.CalculationLimit:
            limited = True
            continue
        region_failure = region_failure or parts.region_failure
        missing_rim = missing_rim or parts.missing_rim
        limited |= parts.limited
        candidates: list[Layout] = []
        inputs: list[tuple[candidate_audit.Candidate,...]]=[]
        for offered in parts.generated():
            if offered.layout not in candidates:
                candidates.append(offered.layout)
                inputs.append(offered.parents)
        original = parts.layouts[0]
        most: int | None = None
        try:
            planned = (material_flow.plans(original,len(rim),target_width(original,target),False,deadline)
                       if inset or count is None else [])
            # An inset carries every ring's vertices across the material borders it crosses.
            if inset and planned:
                most = material_flow.unavoidable(planned)
        except geometry.CalculationLimit:
            limited = True
            planned = []
            if inset:
                candidates,inputs = [],[]  # Their borders could not be compared.
        if count is None:
            for plan in planned:
                try:
                    joined = resampled_domains(data,fit,len(rim),original,options,masks,plan,deadline)
                except geometry.CalculationLimit:
                    limited = True
                    continue
                limited |= joined.limited
                for offered in joined.inputs:
                    if offered.layout not in candidates:
                        candidates.append(offered.layout)
                        inputs.append(offered.parents)
        if most is not None:
            try:
                kept = [i for i,layout in enumerate(candidates) if not uneven_inset(layout,len(rim),most,deadline)]
            except geometry.CalculationLimit:
                limited = True
                kept = []  # Their borders could not be compared.
            uneven = len(kept)<len(candidates)
            candidates,inputs = [candidates[i] for i in kept],[inputs[i] for i in kept]
            if uneven and not candidates and count is None and not limited:
                admission_failure = admission_failure or geometry.CircleRetry(UNEVEN_INSET)
        if candidates:
            try:
                admitted = admitted_layout(data,rim,selected,candidates,deadline,masks,
                    requested,list(range(len(candidates))),rings=rings,parents=tuple(inputs),mirrors=mirrors,spacing=spacing)
            except geometry.CalculationLimit:
                limited = True
            except geometry.CircleRetry as error:
                admission_failure = admission_failure or error
            else:
                limited |= admitted.limited
                if winner is None or admitted.order<winner.admitted.order:
                    winner = BandWinner(admitted,SlottedLayout(admitted.patch,candidates[admitted.index].labels))
        # Finishing refuses a fold its repair cannot clear, so a folded band keeps the others going.
        if winner is not None and not winner.admitted.order.folded and fill_refinement.finished():
            break
    if winner is not None:
        return MaterialBandFill(winner.fill,limited,winner.admitted.cost)
    if admission_failure is not None and not limited:
        raise admission_failure
    if missing_rim is not None:
        raise missing_rim.error('Topopatch could not trace closed borders for this region.')
    if limited:
        expired = geometry.CalculationLimit('filling the material band')
        if region_failure is not None:
            expired.detail = '\n'.join(filter(None,(str(region_failure),region_failure.diagnostic)))
        raise expired
    if region_failure is not None:
        raise region_failure
    raise geometry.CircleRetry('None of the tested layouts joined the material regions into a '
                               + 'fill that kept their shared borders.')


@dataclass
class MaterialDisk:
    """One mixed-material disk and the planners its domains use (native `DiskInput`)."""
    data: MeshData
    ring: tuple[int,...]
    faces: frozenset[int]
    fit: Fit
    center: Vector
    normal: Vector

    def prepare(self, slots: Sequence[int], masks: tuple[int,...], maps: Maps,
                selected: set[int] | None, options: Options, deadline: float | None, *,
                source_only: bool = False) -> Prepared:
        return prepare_materials(self.data,self.ring,self.faces,self.fit,slots,masks,maps,
                                 selected,options,deadline,False,None,source_only)

    def whole(self, masks: tuple[int,...], selected: set[int] | None, options: Options,
              deadline: float | None) -> DiskFit:
        """The whole disk fitted as one domain (native `material_fit` on the ring)."""
        return self.fit.domain(self.data,self.ring,set(self.faces),masks,selected,options,deadline)

    def contest_at(self, slots: Sequence[int], masks: tuple[int,...], maps: Maps,
                   selected: set[int] | None, options: Options, deadline: float | None,
                   allow_tris: bool) -> Chosen:
        rim = len(self.ring)
        mode = options.mode
        # The Inset modes offer only the fill of every domain.
        require_all = mode in ('CONCENTRIC','CONCENTRIC_GRID')
        # Inset ends in a triangle fan by definition.
        allow_tris = allow_tris or mode=='CONCENTRIC'
        density = options.density
        publish_fill = mode=='ADAPTIVE' and density is None
        target = None if density is None else density.factor*len(self.faces)
        members = set(self.faces)
        source = (self.prepare(slots,masks,maps,selected,options,deadline,source_only=True)
                  if density is not None else None)
        independent_parity = source is not None and source.odd is not None
        prepared = (source if source is not None and independent_parity else
                    self.prepare(slots,masks,maps,selected,options,deadline))
        limited = prepared.limited
        odd_border = prepared.odd
        built = prepared.built
        original = prepared.layouts[0]
        # The unchanged source, then each assembled fill.
        layouts = [JoinedInput(original),*prepared.generated()]
        def permitted(layout: Layout) -> bool:
            return (all(len(f)==4 or allow_tris and len(f)==3 for f in layout.faces)
                    and preserves_seam(Patch(rim,layout.points,layout.faces),options.axes))
        fitted: list[int] = []
        jobs: list[Callable[[],Joined]] = []
        # When the jobs must stop, which comes sooner once there is a fill to finish.
        until = deadline
        # Crossing rows, admitted strips and the whole-disk challenger are independent
        # candidates offered in this order.
        alternate=options
        if (target is not None and options.interval is None and mode=='ADAPTIVE' and not independent_parity
                and any(len(g.layout.faces)>target*fill_score.DENSITY_BAND for g in layouts[1:])):
            ratio=target/len(self.faces)
            alternate=replace(options,interval=density_policy.DensityBounds(
                ratio/fill_score.DENSITY_BAND,ratio*fill_score.DENSITY_BAND))
        if independent_parity and allow_tris or alternate is not options:
            def refill() -> Joined:
                parts = self.prepare(slots,masks,maps,selected,alternate,until)
                return Joined(parts.generated(),parts.limited)
            jobs.append(refill)
        for fixed_grid in (False,True) if prepared.odd is not None else ():
            if fixed_grid and density is None:
                continue
            def even(fixed_grid: bool = fixed_grid) -> Joined:
                return even_material_domains(self,original,masks,options,fixed_grid,until)
            if fixed_grid and independent_parity:
                jobs.insert(0,even)
            else:
                jobs.append(even)
        width = target_width(original,surface.target_count(options.target,self.data,self.faces))
        # Spaced by length, a curve's count need not match an inset's rings.
        planned = material_flow.plans(original,rim,width,not require_all,deadline)
        for plan in planned:
            def resampled(plan: material_flow.Plan = plan) -> Joined:
                return resampled_domains(self.data,self.fit,rim,original,options,masks,plan,until)
            jobs.append(resampled)
        if publish_fill and rim>=4 and rim%2==0:
            border = [Vector(p) for p in original.points[:rim]]
            rim_corners = grid_corners(border,masks)
            corner,width,bends = rim_corners.start,rim_corners.width,rim_corners.bends
            reach = max((p-self.center).length for p in border)
            if (width*(rim//2-width)<=65536 and bends[corner]>1.9
                    and bends[(corner+width)%(rim//2)]>1.9
                    and all(abs((Vector(p)-self.center).dot(self.normal))<=reach*4e-6
                            for p in original.points)):
                def flat_cap(corner: int = corner, width: int = width
                             ) -> Joined:
                    points = list(border)
                    cells: list[tuple[int,...]] = []
                    _ = cap([(corner+i)%rim for i in range(rim)],points,cells,width,
                            check=lambda _:check_deadline(until,'fitting a flat material cap'))
                    trial = Patch(rim,tuple((p.x,p.y,p.z) for p in points),tuple(cells))
                    fitted_cap = material_crossings.candidate(original,trial,until)
                    return Joined([] if fitted_cap is None else [JoinedInput(fitted_cap)],False)
                jobs.append(flat_cap)
        if target is not None and target<=6*rim:
            def strips() -> Joined:
                found = material_strips.candidates(original,rim,masks,target,until,
                    join_boundary=lambda layout,labels,mirrors,until: source_repair.join_material(
                        self.data,self.ring,members,layout,labels,masks,mirrors,until))
                return Joined([JoinedInput(g) for g in sorted(found.layouts)],found.limited)
            jobs.append(strips)
        if not require_all:
            def challenger() -> Joined:
                whole = self.whole(masks,selected,options,until)
                patch = whole.layout
                layout = material_crossings.candidate(original,patch,until)
                links=() if patch.evidence is None else (patch.evidence,)
                levels = () if whole.level is None else (whole.level,)
                return Joined([] if layout is None else [JoinedInput(layout,links,levels)],whole.limited)
            # The Rust helper fits it beside the others. This fallback runs one job at a time, so a
            # Density request compares the whole-disk fill before its window can close.
            jobs.insert(0 if density is not None else len(jobs),challenger)
        retained = source_repair.outside(self.data,self.ring,self.faces,deadline)
        # An inset carries every ring's vertices across the material borders it crosses.
        most = material_flow.unavoidable(planned) if require_all and planned else None
        def rank() -> RankedJoin:
            if len(layouts)==1 and not fitted and not built:
                if not allow_tris and odd_border is not None:
                    raise odd_material_border(odd_border)
                if prepared.missing_rim is not None:
                    raise missing_rim_refusal(prepared.missing_rim)
                if limited:
                    raise geometry.CalculationLimit('filling the material regions')
                if prepared.region_failure is not None:
                    raise prepared.region_failure
                raise geometry.CircleRetry(
                    'No 3D layout fit the material regions while preserving their boundaries.')
            valid: list[Layout] = []
            sources: list[int] = []
            fitting: list[int] = []
            # An odd-domain seed still has to grow or shed rows before the walk.
            direction = (None if independent_parity else options.walk if options.walk is not None
                         else None if density is None or density.scan is Scan.EXACT
                         else density_policy.WalkOrigin(density.factor,density.scan))
            uneven = False
            for i,offered in enumerate(layouts):
                layout = offered.layout
                if i==0 and 0 not in fitted:
                    continue
                if most is not None and uneven_inset(layout,rim,most,deadline):
                    uneven = True
                    continue
                if permitted(layout) and (direction is None or density_policy.distance(
                        len(layout.faces)/len(self.faces),direction.station,direction.direction) is not None):
                    if i in fitted:
                        fitting.append(len(valid))
                    valid.append(layout)
                    sources.append(i)
            if not valid:
                if not allow_tris and odd_border is not None:
                    raise odd_material_border(odd_border)
                if limited:
                    raise geometry.CalculationLimit('filling the material regions')
                if prepared.region_failure is not None:
                    raise prepared.region_failure
                if uneven:
                    raise geometry.CircleRetry(UNEVEN_INSET)
                if (density is None or density.scan is Scan.EXACT) and prepared.missing_rim is not None:
                    raise missing_rim_refusal(prepared.missing_rim)
                raise geometry.CircleRetry(
                    'No tested material-preserving fill had the permitted face types and a face count '
                    + 'in the requested density direction.' if density is not None and density.scan is not Scan.EXACT else
                    'No fill preserved the material curves with the permitted face types.')
            try:
                admitted = admitted_layout(self.data,self.ring,self.faces,valid,deadline,masks,
                    target,fitting,interval=options.interval,retained=retained,
                    parents=tuple(layouts[j].parents for j in sources))
            except ReflectionMismatch:
                raise geometry.CircleRetry(
                    'No fill found so far both preserves the material boundaries and matches the mirror. '
                    + 'Enable Ignore Symmetry to fill the selected side independently.') from None
            except geometry.CalculationLimit:
                raise
            except geometry.CircleRetry:
                if limited:
                    raise geometry.CalculationLimit('filling the material regions') from None
                raise
            winner = sources[admitted.index]
            return RankedJoin(SlottedLayout(admitted.patch,layouts[winner].layout.labels),admitted.order,
                              admitted.limited,winner)
        if require_all and built and fill_refinement.first_only.get() and len(layouts)>1:
            try:
                first = rank()
            except geometry.CircleRetry:
                pass
            else:
                return Chosen(first.fill,limited or first.limited,layouts[first.source].levels)
        # Stop optional comparisons only after the joined layout has passed
        # the same checks as a winner of the full contest.
        remaining = deque(jobs)
        refusal: geometry.CircleRetry | None = None
        ready = len(layouts)>1 and alternate is options
        pending = set(range(1,len(layouts)))
        # Finishing refuses a fold its repair cannot clear, so a folded join keeps the
        # remaining jobs going until `unfolded_end`.
        kept: RankedJoin | None = None
        unfolded_end: float | None = None
        # The first join that passed, for when time runs out before the full comparison.
        first_join: RankedJoin | None = None
        while True:
            while remaining:
                if unfolded_end is not None and monotonic()>=unfolded_end:
                    break
                if ready and (fill_refinement.first_only.get() or density is not None
                              and len(remaining)<len(jobs) and fill_refinement.finished()):
                    break
                if ready and first_join is None and until is deadline and deadline is not None:
                    try:
                        first_join = rank()
                    except (geometry.CircleRetry,geometry.CalculationLimit):
                        pass
                    until = fill_refinement.fraction(deadline,fill_refinement.SEARCH_SHARE)
                job = remaining.popleft()
                try:
                    produced = job()
                except geometry.CalculationLimit:
                    limited = True
                    continue
                except geometry.CircleRetry:
                    continue
                limited |= produced.limited
                for candidate in produced.inputs:
                    pending.add(offer(layouts,fitted,candidate))
                    ready = True
            # No new candidate reached validation. Keep the specific failure
            # of the last completed comparison instead of repeating it.
            # A search cut short ranks again, which reports the time limit instead.
            if refusal is not None and kept is None and not pending and not limited:
                raise refusal
            if density is not None:
                goal = options.trial_factor*len(self.faces)
                stop = fill_refinement.fraction(deadline,.25)
                width = target_width(original,goal)
                alternatives: list[JoinedInput] = []
                try:
                    for i in sorted(pending):
                        layout = layouts[i].layout
                        if independent_parity and goal>=len(layout.faces):
                            continue
                        result = (material_contours.coarsen_interfaces(layout,rim,goal,stop)
                                  if goal<len(layout.faces) else
                                  material_contours.refine_interfaces(layout,goal,width,stop))
                        if result is not None:
                            alternatives.append(replace(layouts[i],layout=result))
                except geometry.CalculationLimit:
                    limited = True
                for alternative in alternatives:
                    _ = offer(layouts,fitted,alternative)
            try:
                ranked = kept if kept is not None and not pending else rank()
                if ranked.order.folded and remaining and (unfolded_end is None or monotonic()<unfolded_end):
                    if kept is None:
                        unfolded_end = fill_refinement.fraction(deadline,fill_refinement.SEARCH_SHARE)
                    kept = ranked
                    ready = False
                    pending.clear()
                    continue
                break
            except geometry.CalculationLimit:
                joins = [join for join in (kept,first_join) if join is not None]
                if not joins:
                    raise
                found = min(joins,key=lambda join:join.order)
                ranked,limited = found,True
                break
            except geometry.CircleRetry as failure:
                if not remaining:
                    raise
                refusal = failure
                ready = False
                pending.clear()
        fill,stopped,chosen = ranked.fill,ranked.limited,ranked.source
        def rows() -> Layout:
            return Layout(fill.layout.points,fill.layout.faces,fill.slots)
        def verify(layout: Layout, stop: float | None) -> SlottedLayout | None:
            checked = batch_patch.checked(Patch(rim,layout.points,layout.faces),None,stop)
            if (checked is not None and reflection_maps(checked,masks,MIRROR_DISTANCE,stop) is not None
                    and triangles_clear(checked,stop)
                    and source_repair.layout_clear(self.data,self.ring,members,checked,stop)):
                return SlottedLayout(checked,layout.labels)
            return None
        if density is not None and density.scan is Scan.EXACT:
            stop = fill_refinement.fraction(deadline,.5)
            try:
                width = target_width(original,options.trial_factor*len(self.faces))
                candidate = material_contours.split_crossing_rows(rows(),width,stop)
                if candidate is not None and (result:=verify(candidate,stop)) is not None:
                    fill = self.cheaper(fill,result,options,'material rows split',stop)
            except geometry.CalculationLimit:
                limited = True
        if odd_border is not None and target is not None and target+.5<len(fill.layout.faces):
            stop = fill_refinement.fraction(deadline,.65)
            try:
                reduced = coarsen_material(self.data,sorted(self.faces),fill.layout,fill.slots,target,stop,
                                           masks,options.axes)
                if reduced is not None and source_repair.layout_clear(
                        self.data,self.ring,members,reduced.layout,stop):
                    fill = self.cheaper(fill,reduced,options,'material rows removed',stop)
            except (geometry.CircleRetry,geometry.CalculationLimit):
                pass
        if odd_border is not None and target is not None and target>len(fill.layout.faces):
            stop = fill_refinement.fraction(deadline,.65)
            def admit(layout: Layout, stop: float | None) -> bool:
                return self.admits(layout,masks,options.axes,stop,mirrored=False)
            try:
                added = material_contours.densify_closed_rows(rows(),rim,target,masks,admit,stop)
                if added is not None:
                    changed = SlottedLayout(Patch(rim,added.points,added.faces),added.labels)
                    fill = self.cheaper(fill,changed,options,'material rows added',stop)
            except geometry.CalculationLimit:
                pass
        return Chosen(fill,limited or stopped,layouts[chosen].levels)

    def admits(self, layout: Layout, masks: tuple[int,...], axes: tuple[int,...],
               deadline: float | None, *, mirrored: bool) -> bool:
        """Whether the layout's faces pass the checks a densified fill needs."""
        patch = batch_patch.checked(Patch(len(self.ring),layout.points,layout.faces),None,deadline)
        if (patch is None or not preserves_seam(patch,axes) or not triangles_clear(patch,deadline)
                or not source_repair.layout_clear(self.data,self.ring,set(self.faces),patch,deadline)):
            return False
        return not mirrored or reflection_maps(patch,masks,MIRROR_DISTANCE,deadline) is not None

    def cheaper(self, current: SlottedLayout, changed: SlottedLayout, options: Options,
                stage: str, deadline: float | None) -> SlottedLayout:
        """`changed`, or the `current` fill it was made from when the request rates that no worse
        (native `Compared::cheaper`)."""
        source = surface.FitSurface.capture(self.data,self.faces).source
        outside = source_repair.outside(self.data,self.ring,self.faces,deadline)
        count,density,interval = len(self.faces),options.density,options.interval
        request = replace(fill_score.Request.density(None if density is None else density.factor*count),
                          range=None if interval is None else interval.counts(count))
        old = fill_rating.rated(source,current.layout,outside,request,deadline,labels=current.slots)
        new = fill_rating.rated(source,changed.layout,outside,request,deadline,labels=changed.slots)
        layout = new.assessed(changed.layout,stage,(current.layout.evidence,),changed.slots)
        return SlottedLayout(layout,changed.slots) if new.rank<old.rank else current

    def refine_open_material_rows(self, chosen: Chosen, slots: Sequence[int], masks: tuple[int,...],
                                  factor: float, stop: float | None) -> SlottedLayout | None:
        g = chosen.fill.layout
        base = Layout(g.points,g.faces,chosen.fill.slots)
        source_edges: dict[tuple[int,int],int] = {}
        source_interfaces = 0
        total = 0.
        for f,label in zip(sorted(self.faces),slots,strict=True):
            check_deadline(stop,'refining material rows')
            row = integer_list(self.data.corners(f))
            total += area([self.data.point(v) for v in row])
            for a,b in face_edges(row):
                previous = source_edges.get((min(a,b),max(a,b)))
                source_edges[min(a,b),max(a,b)] = label
                if previous is not None:
                    source_interfaces += int(previous!=label)
        if material_strips.interface_count(base,stop)>source_interfaces:
            return None
        width = sqrt(total/(factor*len(self.faces)))
        def admit(layout: Layout, deadline: float | None) -> SlottedLayout | None:
            patch = batch_patch.checked(Patch(len(self.ring),layout.points,layout.faces),None,deadline)
            if (patch is None or not triangles_clear(patch,deadline)
                    or not source_repair.layout_clear(self.data,self.ring,set(self.faces),patch,deadline)):
                return None
            return SlottedLayout(patch,layout.labels)
        return material_contours.refine_open_interfaces(base,len(self.ring),width,masks,admit,stop)

    def densify_material_rows(self, slots: Sequence[int], masks: tuple[int,...], maps: Maps,
                              selected: set[int] | None, options: Options, deadline: float | None,
                              allow_tris: bool, target: float, current: Chosen) -> Chosen | None:
        """Plan a coarser seed and split its closed rows up to a dense Density request."""
        rim = len(self.ring)
        try:
            fan = source_repair.outside(self.data,self.ring,self.faces,deadline)
        except geometry.CalculationLimit:
            return None
        scoring = surface.FitSurface.capture(self.data,self.faces)
        def rating(patch: Patch, labels: tuple[int,...], parent: Patch) -> DensityRating:
            check_deadline(deadline,'ranking densified material rows')
            rated = fill_rating.rated(scoring.source,patch,fan,fill_score.Request.density(target),deadline,labels=labels)
            item = rated.assessed(patch,"material densification",(parent.evidence,),labels,
                                  key=rated.rank.key().with_part('poles',rated.flow.poles)).evidence
            assert item is not None
            return DensityRating(DensityRank(rated.rank,rated.flow.poles),item)
        try:
            initial = rating(current.fill.layout,current.fill.slots,current.fill.layout).rank
        except geometry.CalculationLimit:
            return None
        # Already coherent dense fills do not need another planning pass.
        if initial.rating.clean and initial.rating.density==0. and initial.poles<=8:
            return None
        best: Chosen | None = None
        lowest = initial
        factors = dict.fromkeys(rounded(target*share/len(self.faces)*10)/10
                                for share in (.74,.68,.82,5/6))
        for factor in factors:
            try:
                # A walk accepts only counts on its own side of the origin, which a coarser seed
                # need not be on.
                plan = replace(options,density=density_policy.DensityRequest(factor,Scan.EXACT),trial_factor=factor,
                               reference=Reference.SOURCE,walk=None,interval=None)
                seeded = self.contest_at(slots,masks,maps,selected,plan,deadline,allow_tris)
                seed = seeded.fill.layout
                def admit(layout: Layout, stop: float | None) -> bool:
                    return self.admits(layout,masks,options.axes,stop,mirrored=True)
                densified = material_contours.densify_closed_rows(
                    Layout(seed.points,seed.faces,seeded.fill.slots),rim,target,masks,admit,deadline)
                if densified is None:
                    continue
                fill = batch_patch.checked(Patch(rim,densified.points,densified.faces),None,deadline)
                if fill is None:
                    continue
                rated = rating(fill,densified.labels,seed)
                score = rated.rank
                fill=fill.assessed(rated.link)
            except (geometry.CircleRetry,geometry.CalculationLimit):
                continue
            if score<lowest:
                lowest,best = score,Chosen(SlottedLayout(fill,densified.labels),seeded.limited,seeded.used)
        return best

    def contest(self, slots: Sequence[int], masks: tuple[int,...], maps: Maps,
                selected: set[int] | None, options: Options, deadline: float | None,
                allow_tris: bool) -> Chosen:
        """Choose the fill of a disk with several materials."""
        try:
            result: Chosen | geometry.CircleRetry | geometry.CalculationLimit = self.contest_at(
                slots,masks,maps,selected,options,deadline,allow_tris)
        except (geometry.CircleRetry,geometry.CalculationLimit) as error:
            result = error
        density = options.density
        if (not isinstance(result,BaseException) and density is not None and density.scan is Scan.EXACT
                and density.factor>=2 and not project_rows.get()):
            candidate = self.densify_material_rows(slots,masks,maps,selected,options,deadline,
                                                   allow_tris,density.factor*len(self.faces),result)
            if candidate is not None:
                return candidate
        if density is not None and density.scan is Scan.EXACT and (isinstance(result,BaseException)
                or len(result.fill.layout.faces)<options.trial_factor*len(self.faces)):
            if isinstance(result,BaseException):
                raise result
            chosen = result
            try:
                refined = self.refine_open_material_rows(chosen,slots,masks,options.trial_factor,
                                                         fill_refinement.fraction(deadline,.5))
                if refined is not None:
                    chosen = replace(chosen,fill=self.cheaper(
                        chosen.fill,refined,options,'material rows refined',
                        fill_refinement.fraction(deadline,.5)))
            except geometry.CalculationLimit:
                chosen = replace(chosen,limited=True)
            return chosen
        if (options.mode!='ADAPTIVE' or density is not None
                or options.level_compared or isinstance(options.coarseness,Automatic)
                or not isinstance(result,geometry.CircleRetry)):
            if isinstance(result,BaseException):
                raise result
            return result
        # A domain fit can pass on its own and fail once joined. Denser rows can follow
        # a fold that the individual coarse fills cut across.
        requested = row_spacing(options.coarseness)
        tried = {requested}
        for spacing in (requested+1,-(-requested//2),3,2,1):
            if spacing in tried:
                continue
            tried.add(spacing)
            try:
                return self.contest_at(slots,masks,maps,selected,replace(options,coarseness=spacing),
                                       deadline,allow_tris)
            except (geometry.CircleRetry,geometry.CalculationLimit):
                continue
        raise result


# Parity-repaired and resampled domains (native `material_resample.rs`).


def working_mesh(points: list[Point], rows: list[tuple[int,...]]) -> MeshData:
    """A temporary mesh of the given faces, every face selected."""
    edges = tuple(sorted({(min(a,b),max(a,b)) for face in rows for a,b in pairwise((*face,face[0]))}))
    graph = Graph(tuple(points),tuple(rows),(False,)*len(rows),tuple(range(len(rows))),
                  edges,tuple(range(len(edges))),(),tuple(range(len(points))))
    return snapshot(graph)


def resampled_mesh(data: MeshData, points: list[Point], rows: list[tuple[int,...]]) -> MeshData:
    """`working_mesh` for a patch of `data` resampled, kept with what is learned about it."""
    return data.resampled.result(Geometry(tuple(points),tuple(rows)),len(rows),lambda: working_mesh(points,rows))


def nested(disk: MaterialDisk, data: MeshData, rim: int, faces: int) -> MaterialDisk:
    return MaterialDisk(data,tuple(range(rim)),frozenset(range(faces)),disk.fit,disk.center,disk.normal)


def axis_maps(masks: tuple[int,...], partners: Sequence[Sequence[int]]) -> Maps:
    """The single-axis maps among a planning surface's reflections (native `resample::axis_maps`)."""
    return tuple(AxisMap(mask.bit_length()-1,MirrorRows.of(list(mapping)))
                 for mask,mapping in zip(masks,partners,strict=True) if mask.bit_count()==1)


@dataclass(frozen=True,slots=True)
class Reflected:
    """A protected reflection of the source: the axes it flips, one bit each, and every
    source vertex's partner (native `resample::Reflected`)."""
    mask: int
    partners: Sequence[int]

    def image(self, p: Point) -> Point:
        x,y,z = (-p[k] if self.mask&(1<<k) else p[k] for k in range(3))
        return x,y,z


@dataclass(frozen=True,slots=True)
class Stretch:
    """A part of a contour, by its source vertices, and the stations that replace them
    (native `resample::Stretch`)."""
    path: list[int]
    stations: list[int]


class Contours:
    """Contours being resampled (native `resample::Contours`). Each mirrored contour is cut
    where the mirror fixes it, and only one stretch of every mirrored set is spaced. The others
    are its exact images."""
    def __init__(self, source: Sequence[Point], mirrors: list[Reflected], width: float) -> None:
        self.source: Sequence[Point] = source
        self.mirrors: list[Reflected] = mirrors
        # Straighter bends than this times the target width are not kept.
        self.width: float = width
        self.points: list[Point] = list(source)
        # The station each replaced source vertex became.
        self.merge: dict[int,int] = {}
        # Stations added inside a source edge, from its lower vertex to its higher one.
        self.insert: dict[tuple[int,int],list[int]] = {}
        self.drawn: dict[frozenset[int],Stretch] = {}

    def stretches(self, path: list[int], closed: bool) -> list[list[int]]:
        """Cut a contour at the vertices of the mirrors that reverse it."""
        if closed:
            path = path[:-1]
        members = set(path)
        fixed: set[int] = set()
        for mirror in self.mirrors:
            held = {v for v in path if mirror.partners[v]==v}
            if len(held)<len(path) and all(mirror.partners[v] in members for v in path):
                fixed |= held
        if closed:
            start = min((i for i,v in enumerate(path) if not fixed or v in fixed),
                        key=lambda i:self.source[path[i]])
            path = [*path[start:],*path[:start+1]]
        last = len(path)-1
        cuts = [0,*(i for i in range(1,last) if path[i] in fixed),last]
        return [path[i:j+1] for i,j in pairwise(cuts)]

    def resample(self, path: list[int], count: int, closed: bool, flexible: bool,
                 deadline: float | None) -> list[int] | None:
        """Resample a contour with `count` stations, or with more where its shape needs them and
        `flexible` allows it. Returns its stations in order, its first one again at the end when
        it is closed."""
        stretches = self.stretches(path,closed)
        parts = len(stretches)
        if not flexible and count%parts:
            return None
        result: list[int] = []
        for part in stretches:
            key = frozenset(part)
            stations = self.copy(key)
            if stations is None:
                stations = self.space(part,count,parts,closed,flexible,deadline)
            if stations is None:
                return None
            self.drawn[key] = Stretch(part,stations)
            if stations[0]!=part[0]:
                stations = stations[::-1]
            result.extend(stations[1:] if result else stations)
        return result

    def copy(self, wanted: frozenset[int]) -> list[int] | None:
        """Reflect a stretch that is already spaced onto the one with these source vertices."""
        found = next(((mirror,drawn) for mirror in self.mirrors
                      if (drawn := self.drawn.get(frozenset(mirror.partners[v] for v in wanted))) is not None),None)
        if found is None:
            return None
        mirror,drawn = found
        partners,path = mirror.partners,drawn.path
        images: dict[int,int] = {}
        for v in drawn.stations:
            if v<len(partners):
                w = partners[v]
            elif v in images:
                continue
            else:
                w = len(self.points)
                self.points.append((0.,0.,0.))
            # Spacing leaves only the first and last stations on their source positions.
            if v not in (drawn.stations[0],drawn.stations[-1]):
                self.points[w] = mirror.image(self.points[v])
            images[v] = w
        for a,b in pairwise(path):
            x,y = partners[a],partners[b]
            self.merge[x] = images[self.merge[a]]
            between = self.insert.get((min(a,b),max(a,b)))
            if between is not None:
                between = [images[v] for v in between]
                if (a>b)!=(x>y):
                    between.reverse()
                self.insert[min(x,y),max(x,y)] = between
        return [images[v] for v in drawn.stations]

    def space(self, path: list[int], count: int, parts: int, closed: bool, flexible: bool,
              deadline: float | None) -> list[int] | None:
        """Space one of a contour's `parts` equal stretches, keeping its shape-defining turns and
        distributing the other stations by length."""
        points,placed = self.source,self.points
        n = len(path)-1
        arc = [0.]
        for u,v in pairwise(path):
            arc.append(arc[-1]+dist(points[u],points[v]))
        if arc[n]<=1e-12:
            return None
        # Bends a regular polygon with this many sides also cuts off do not shape a loop.
        rounding = arc[n]*parts/max(count,1)*tan(pi/2/max(count,3))*.5 if closed else 0.
        limit = max(self.width*.08,rounding*1.01)
        spans: list[Span] = []
        pending = [Span(0,n)]
        while pending:
            check_deadline(deadline,'simplifying a material seam')
            span = pending.pop()
            lo,hi = span.first,span.last
            p = points[path[lo]]
            d = sub(points[path[hi]],p)
            den = max(dot(d,d),1e-30)
            bend,widest = None,0.
            for i in range(lo+1,hi):
                c = points[path[i]]
                t = min(max(dot(sub(c,p),d)/den,0.),1.)
                gap = dist(c,(p[0]+t*d[0],p[1]+t*d[1],p[2]+t*d[2]))
                if gap>=widest:
                    bend,widest = i,gap
            if bend is not None and widest>limit:
                pending.append(Span(bend,hi))
                pending.append(Span(lo,bend))
            else:
                spans.append(span)
        if flexible:
            desired = max(-(-count//parts),len(spans),-(-4//parts))
            # The whole contour needs an even count.
            desired += desired*parts%2
        else:
            desired = count//parts
        if desired*parts>65536 or desired<len(spans):
            return None
        pieces = [1]*len(spans)
        for _ in range(len(spans),desired):
            check_deadline(deadline,'simplifying a material seam')
            i = max(range(len(spans)),key=lambda k:((arc[spans[k].last]-arc[spans[k].first])/pieces[k],k))
            pieces[i] += 1
        stations = [path[0]]
        for span,segments in zip(spans,pieces,strict=True):
            lo,hi = span.first,span.last
            length = arc[hi]-arc[lo]
            if length<=1e-15:
                return None
            def station(i: int, lo: int = lo, length: float = length, segments: int = segments) -> int:
                return min(rounded((arc[i]-arc[lo])/length*segments),segments)
            reps: list[int | None] = [None]*(segments+1)
            errors = [float('inf')]*(segments+1)
            for i in range(lo,hi+1):
                j = station(i)
                err = abs(arc[i]-arc[lo]-length*j/segments)
                if err<errors[j]:
                    reps[j],errors[j] = path[i],err
            reps[0],reps[segments] = path[lo],path[hi]
            vertices: list[int] = []
            for j,rep in enumerate(reps):
                at = arc[lo]+length*j/segments
                i = min(max(sum(1 for x in arc if x<=at)-1,lo),hi-1)
                t = min(max((at-arc[i])/max(arc[i+1]-arc[i],1e-30),0.),1.)
                if rep is None:
                    placed.append((0.,0.,0.))
                    v = len(placed)-1
                else:
                    v = rep
                p,q = points[path[i]],points[path[i+1]]
                if j!=0 and j!=segments:
                    placed[v] = (p[0]*(1-t)+q[0]*t,p[1]*(1-t)+q[1]*t,p[2]*(1-t)+q[2]*t)
                vertices.append(v)
            stations.extend(vertices[1:])
            for i in range(lo,hi):
                u,v = path[i],path[i+1]
                j,k = station(i),station(i+1)
                self.merge[u] = vertices[j]
                if k>j+1:
                    between = vertices[j+1:k]
                    if u>v:
                        between.reverse()
                    self.insert[min(u,v),max(u,v)] = between
        return stations

def even_material_domains(disk: MaterialDisk, source: Layout, masks: tuple[int,...],
                          options: Options, fixed_grid: bool,
                          deadline: float | None) -> Joined:
    """Make odd material domains even by inserting stations on shared curves.

    Each action inserts the full reflection orbit of one edge.
    """
    rim = len(disk.ring)
    points,faces,slots = source.points,source.faces,source.labels
    domains = domain_loops(faces,slots,deadline)
    domain_of = [0]*len(faces)
    odd: set[int] = set()
    for i,found in enumerate(domains):
        for face in found.members:
            domain_of[face] = i
        if sum(len(loop) for loop in found.loops)%2:
            odd.add(i)
    partners = generated_maps(rim,coordinates([Vector(p) for p in points]),faces,masks,MIRROR_DISTANCE,
                              lambda: check_deadline(deadline,'matching mirrored material stations'))
    if partners is None:
        return Joined([],False)
    owners: dict[tuple[int,int],list[int]] = defaultdict(list)
    for face,domain in zip(faces,domain_of,strict=True):
        check_deadline(deadline,'finding shared material edges')
        for a,b in face_edges(face):
            owners[edge(a,b)].append(domain)
    actions: list[StationAction] = []
    for (a,b),owned in sorted(owners.items()):
        if len(owned)!=2 or owned[0]==owned[1]:
            continue
        orbit = sorted({(a,b),*(edge(m[a],m[b]) for m in partners)})
        if orbit[0]!=(a,b):
            continue
        flips: set[int] = set()
        for e in orbit:
            for domain in owners[e]:
                flips ^= {domain}
        if flips:
            actions.append(StationAction(min(dist(points[u],points[v]) for u,v in orbit),flips,orbit))
    actions.sort(key=lambda action:(-action.length,action.orbit))
    # Eliminate parity constraints over GF(2). A station can affect more than two
    # domains when its reflected edges lie in different regions.
    basis: dict[int,ParityPivot] = {}
    for i,action in enumerate(actions):
        flips = set(action.flips)
        chosen = {i}
        while flips:
            check_deadline(deadline,'balancing material boundary stations')
            pivot = min(flips)
            if pivot in basis:
                flips ^= basis[pivot].row
                chosen ^= basis[pivot].actions
            else:
                basis[pivot] = ParityPivot(flips,chosen)
                break
    chosen_actions: set[int] = set()
    while odd:
        pivot = min(odd)
        if pivot not in basis:
            return Joined([],False)
        odd ^= basis[pivot].row
        chosen_actions ^= basis[pivot].actions
    if not chosen_actions:
        return Joined([],False)
    placed = list(points)
    inserted: dict[tuple[int,int],int] = {}
    for i in sorted(chosen_actions):
        for a,b in actions[i].orbit:
            inserted[a,b] = len(placed)
            p,q = points[a],points[b]
            placed.append((.5*(p[0]+q[0]),.5*(p[1]+q[1]),.5*(p[2]+q[2])))
    rows: list[tuple[int,...]] = []
    labels: list[int] = []
    for face,label in zip(faces,slots,strict=True):
        check_deadline(deadline,'resampling material boundary stations')
        if not any(edge(a,b) in inserted for a,b in face_edges(face)):
            rows.append(face)
            labels.append(label)
            continue
        # Inserted seam stations lie on the same source triangles. Retessellating a warped
        # source quad as an n-gon could change the shape we are trying to preserve.
        polygon = [Vector(tuple(float(np.float32(x)) for x in placed[v])) for v in face]
        for triangle in triangle_indices(polygon):
            cell = [face[i] for i in triangle]
            expanded: list[int] = []
            for a,b in face_edges(cell):
                expanded.append(a)
                extra = inserted.get(edge(a,b))
                if extra is not None:
                    expanded.append(extra)
            rows.append(tuple(expanded))
            labels.append(label)
    added = sorted(inserted.items(),key=lambda item:item[1])
    axes = axis_maps(masks,[(*mapping,*(inserted[edge(mapping[a],mapping[b])] for (a,b),_ in added))
                            for mapping in partners])
    working = nested(disk,resampled_mesh(disk.data,placed,rows),rim,len(labels))
    adjusted = replace(options.resampled(len(slots),len(labels)),allow_tris=False)
    if fixed_grid:
        adjusted = replace(adjusted,mode='CONCENTRIC_GRID',loops=0)
    parts = working.prepare(labels,masks,axes,None,adjusted,deadline)
    return Joined(parts.generated(),parts.limited)


def resampled_domains(data: MeshData, fit: Fit, rim: int, source: Layout, options: Options, masks: tuple[int,...],
                      plan: material_flow.Plan, deadline: float | None) -> Joined:
    """Generate adjacent fills with shared stations on the same temporary 3D surface, which `data`
    keeps for later plans that resample it alike."""
    points,faces,slots = source.points,source.faces,source.labels
    def check() -> None:
        check_deadline(deadline,'matching mirrored material stations')
    partners = generated_maps(rim,coordinates([Vector(p) for p in points]),faces,masks,MIRROR_DISTANCE,check)
    if partners is None:
        return Joined([],False)
    contours = Contours(points,[Reflected(*pair) for pair in zip(masks,partners,strict=True)],plan.width)
    crossings: material_flow.Crossings = {}
    expected: set[tuple[int,int]] = set()
    for planned in plan.paths:
        sampled = contours.resample(planned.vertices,planned.stations,planned.closed,not plan.coordinated,deadline)
        if sampled is None:
            return Joined([],False)
        if plan.coordinated:
            expected.update(edge(a,b) for a,b in pairwise(sampled))
            material_flow.schedule(crossings,sampled,contours.points)
    placed,merge,insert = contours.points,contours.merge,contours.insert
    rows: list[tuple[int,...]] = []
    labels: list[int] = []
    for face,slot in zip(faces,slots,strict=True):
        check_deadline(deadline,'resampling a material seam')
        row: list[int] = []
        for a,b in zip(face,(*face[1:],face[0]),strict=True):
            row.append(merge.get(a,a))
            extra = insert.get((min(a,b),max(a,b)))
            if extra is not None:
                row.extend(extra if a<b else reversed(extra))
        deduped = [v for i,v in enumerate(row) if i==0 or v!=row[i-1]]
        if len(deduped)>1 and deduped[0]==deduped[-1]:
            _ = deduped.pop()
        if len(deduped)<3:
            continue
        if len(set(deduped))!=len(deduped):
            return Joined([],False)
        rows.append(tuple(deduped))
        labels.append(slot)
    if not labels:
        return Joined([],False)
    if plan.coordinated:
        traced = material_crossings.arcs(tuple(placed),tuple(rows),tuple(labels),rim,deadline,single_rim=False)
        if traced is None or expected!={edge(a,b) for path in traced.paths.values()
                                      for a,b in pairwise(path)}:
            return Joined([],False)
    # A contour that crosses the mirror between two vertices has no mirrored stations.
    partners = generated_maps(rim,coordinates([Vector(p) for p in placed]),rows,masks,MIRROR_DISTANCE,check)
    if partners is None:
        return Joined([],False)
    working = resampled_mesh(data,placed,rows)
    adjusted = options.resampled(len(faces),len(labels))
    layouts: list[JoinedInput] = []
    limited = False
    inset = options.mode in ('CONCENTRIC','CONCENTRIC_GRID')
    grid = plan.island and not inset
    for regular,compact in ((True,1),(True,2),(True,3),(True,None),(False,None)):
        if ((plan.coordinated or inset) and compact is not None
                or regular and not grid and compact is None):
            continue
        try:
            parts = prepare_materials(working,tuple(range(rim)),frozenset(range(len(labels))),fit,
                labels,masks,axis_maps(masks,partners),None,adjusted,deadline,regular and grid,compact,False)
        except geometry.CalculationLimit:
            if layouts:
                limited = True
                break
            raise
        except geometry.CircleRetry:
            continue
        limited |= parts.limited
        layouts.extend(parts.generated())
        if layouts and fill_refinement.finished():
            break
    # An empty result says nothing fits, which a search cut short has not shown.
    if limited and not layouts:
        raise geometry.CalculationLimit('filling the material regions')
    if plan.coordinated:
        for offered in tuple(layouts):
            try:
                variant = material_flow.align(crossings,offered.layout,rim,deadline)
            except geometry.CalculationLimit:
                limited = True
                break
            if variant is not None:
                layouts.append(replace(offered,layout=variant))
    return Joined(layouts,limited)


def snapshot(graph: Graph) -> MeshData:
    offsets = np.zeros(len(graph.faces)+1, dtype=np.int32)
    offsets[1:] = np.cumsum([len(f) for f in graph.faces], dtype=np.int32)
    edges = {frozenset(edge): i for i, edge in enumerate(graph.edges)}
    corners = np.array([v for face in graph.faces for v in face], dtype=np.int32)
    corner_edges = np.array(
        [edges[frozenset((a, b))] for face in graph.faces for a, b in zip(face, face[1:]+face[:1])],
        dtype=np.int32)
    flags = {prefix+name: frozen(np.zeros(size, dtype=np.bool_))
             for prefix in ('.hide_', '.select_')
             for name, size in (('vert', len(graph.points)), ('edge', len(graph.edges)),
                                ('poly', len(graph.faces)))}
    flags['.hide_poly'] = frozen(np.array(graph.hidden, dtype=np.bool_))
    return MeshData(mesh_snapshot.Snapshot(
        0, frozen(np.array(graph.points, dtype=np.float32).reshape(-1, 3)),
        frozen(np.array(graph.edges, dtype=np.int32).reshape(-1, 2)), frozen(offsets),
        frozen(corners), MappingProxyType(flags), frozen(corner_edges)))
