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
from typing import Protocol
from dataclasses import dataclass, replace
from itertools import pairwise
from math import dist, isfinite, log, sqrt
from sys import maxsize
from time import monotonic
import numpy as np
from mathutils import Vector
from . import (batch_boundary, batch_face_checks, batch_patch, density_policy, fill_refinement, fill_score, surface,
               geometry, material_crossings, material_strips, physical_relax,
               source_repair)
from .adaptive_topology import Outside, Patch, Point, Port, evaluate
from .batch_arrays import Integers
from .batch_data import MeshData, integer_list
from .batch_surface_rows import cap, coarsen_material, grid_corners, rounded
from .candidate_symmetry import invariant, preserves_seam, reflection_maps
from .disk_partners import coordinates, generated_maps
from .geometry_core import area, check_deadline, triangle_indices
from .material_plan import (DomainRefusal, domain_loops, face_edges, missing_rim_refusal, odd_material_border,
                            source_symmetry_refusal, unmatched_vertex)
from .patch_intersections import triangles_clear
from .symmetry import MIRROR_DISTANCE
from . import material_contours
from .surface import triangle_source
from .adaptive_input import Graph
from .batch_construction import snapshot
from .surface import project_rows

type Layout = tuple[tuple[Point,...],tuple[tuple[int,...],...],tuple[int,...]]
type JoinedInput = tuple[Layout,tuple[candidate_audit.Candidate,...]]
type Produced = tuple[list[JoinedInput],bool,tuple[int | None] | None]
# Border vertex ids, points (the border first) and faces of one domain alternative.
type Piece = tuple[tuple[int,...],tuple[Point,...],tuple[tuple[int,...],...]]
type Maps = tuple[tuple[int,Integers],...]
# The layout, its material slots, whether the search was limited, and the coarseness
# levels of its fitted parts.
type Chosen = tuple[Patch,tuple[int,...],bool,tuple[int,...]]

# Marks a layout that came from the whole disk or a strip, not from material domains.
WHOLE = -1


@dataclass(frozen=True)
class Options:
    """How one disk is fitted (native `material::Options`)."""
    mode: str
    loops: int | None
    goal: str
    # The Density request's factor and scan direction.
    density: tuple[float,int] | None
    # The face-count factor the fit aims at (`ProjectionStatus.density_search_target`).
    trial_factor: float
    allow_tris: bool
    axes: tuple[int,...]
    relax: bool
    spacing: int
    automatic: bool
    # A Density request matches the source's face sizes with inset rings.
    inset: bool
    # Relax Interior smooths the joined fill against the source faces, not each domain.
    joint_relax: bool
    walk: tuple[float,int] | None = None
    interval: tuple[float,float] | None = None


class Fit(Protocol):
    """The planners one disk's domains use, supplied by `batch_region_plan`."""
    def domain(self, data: MeshData, border: tuple[int,...], members: set[int],
               masks: tuple[int,...], selected: set[int] | None, options: Options,
               deadline: float | None) -> tuple[Patch,int | None,bool]:
        """One domain's fill, the coarseness it used and whether it was cut short."""
        ...

    def band(self, data: MeshData, loops: list[list[int]], members: set[int],
             fixed: tuple[int,...], options: Options, rows: int | None,
             deadline: float | None) -> Patch:
        """A domain bounded by several loops, its loops first in order."""
        ...


@dataclass
class Prepared:
    """The refilled domains of one disk, assembled into whole layouts."""
    # The unchanged source, which is never offered, then each assembled fill.
    layouts: list[Layout]
    # The pieces each layout replaced.
    choices: list[list[int]]
    # The coarseness each piece's fill used.
    levels: list[int | None]
    # The first odd material border.
    odd: DomainRefusal | None
    # A domain fill was built, even one identical to its source faces.
    built: bool
    missing_rim: DomainRefusal | None
    region_failure: geometry.CircleRetry | None
    limited: bool
    evidence: tuple[candidate_audit.Candidate | None,...] = ()

    def generated(self) -> list[JoinedInput]:
        return [(layout,self.parents(choice))
                for layout,choice in zip(self.layouts,self.choices,strict=True) if choice]

    def parents(self, indices: list[int]) -> tuple[candidate_audit.Candidate,...]:
        return tuple(p for i in indices if 0<=i<len(self.evidence) and (p:=self.evidence[i]) is not None)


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


def source_point(data: MeshData, v: int) -> Point:
    p = data.source.positions
    return p.item(v,0),p.item(v,1),p.item(v,2)


def material_reflect(points: tuple[Point,...], faces: tuple[tuple[int,...],...],
                     mask: int) -> tuple[tuple[Point,...],tuple[tuple[int,...],...]]:
    sx,sy,sz = (-1. if mask & (1<<axis) else 1. for axis in range(3))
    reflected = tuple((sx*x,sy*y,sz*z) for x,y,z in points)
    if mask.bit_count()%2:
        faces = tuple((face[0],*reversed(face[1:])) for face in faces)
    return reflected,faces


def material_assemble(ring: Sequence[int], positions: dict[int,Point],
                      pieces: list[tuple[Piece,Piece,int]],
                      choices: list[list[int]]) -> list[Layout]:
    """One whole-disk layout per choice: a domain uses its proposal when the choice names
    it and its source faces otherwise. Border vertices are shared by source index."""
    layouts: list[Layout] = []
    for choice in choices:
        ids = {v:i for i,v in enumerate(ring)}
        points = [positions[v] for v in ring]
        polygons: list[tuple[int,...]] = []
        slots: list[int] = []
        for i,(original,proposal,slot) in enumerate(pieces):
            boundary,patch,faces = proposal if i in choice else original
            local: list[int] = []
            for j,p in enumerate(patch):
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
            slots.extend([slot]*len(faces))
        layouts.append((tuple(points),tuple(polygons),tuple(slots)))
    return layouts


def offer(layouts: list[Layout], fitted: list[int], layout: Layout) -> int:
    try:
        index = layouts.index(layout)
    except ValueError:
        layouts.append(layout)
        index = len(layouts)-1
    if index not in fitted:
        fitted.append(index)
    return index


def target_width(source: Layout, target: float) -> float:
    """The edge length of `target` square faces covering the source's area."""
    points,faces,_ = source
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


def fraction(deadline: float | None, share: float) -> float | None:
    """A deadline after `share` of the time left."""
    if deadline is None:
        return None
    now = monotonic()
    return now+max(0.,deadline-now)*share


def outside(data: MeshData, ring: tuple[int,...], faces: set[int] | frozenset[int],
            rings: Sequence[Sequence[int]] | None = None) -> Outside:
    """The fan of retained faces around the rim (native `material_source::outside_rings`).

    A band's rim concatenates its `rings`; each ring closes on itself. Only negative
    indices belong to exterior vertices."""
    data.index()
    ids = {v:i for i,v in enumerate(ring)}
    exterior = sorted({f for v in ring for f in integer_list(data.vertex_faces.at(v))}-set(faces))
    beyond: dict[int,Point] = {}
    outside_faces: list[tuple[int,...]] = []
    ports: set[tuple[int,int]] = set()
    border_edges = {frozenset(pair) for r in ((ring,) if rings is None else rings)
                    for pair in pairwise((*r,r[0]))}
    for f in exterior:
        poly = integer_list(data.corners(f))
        for v in poly:
            if v not in ids:
                ids[v] = -v-1
                beyond[-v-1] = source_point(data,v)
        outside_faces.append(tuple(ids[v] for v in poly))
        for a,b in pairwise(poly+poly[:1]):
            if frozenset((a,b)) not in border_edges:
                if ids[a]>=0:
                    ports.add((ids[a],ids[b]))
                if ids[b]>=0:
                    ports.add((ids[b],ids[a]))
    return Outside(beyond,tuple(outside_faces),tuple(Port(a,b) for a,b in sorted(ports)))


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
        return source_point(data,v)
    # A domain with an inadmissible source face must be rebuilt before a separately
    # valid proposal can change the density of another domain.
    complete = True
    copies: dict[tuple[int,frozenset[int]],Piece] = {}
    reflected: dict[tuple[int,frozenset[int]],candidate_audit.Candidate | None] = {}
    evidence: list[candidate_audit.Candidate | None] = []
    pieces: list[tuple[Piece,Piece,int]] = []
    odd: DomainRefusal | None = None
    missing_rim: DomainRefusal | None = None
    region_failure: geometry.CircleRetry | None = None
    levels: list[int | None] = []
    built = False
    limited = False
    # The Inset modes offer only the fill of every domain.
    require_all = options.mode in ('CONCENTRIC','CONCENTRIC_GRID')
    areas = ([area([data.point(v) for v in row]) for row in rows]
             if not source_only and options.density is not None else [])
    total_area = sum(areas)
    domains = domain_loops(rows,slots,deadline)
    def domain_options(members: list[int]) -> Options | None:
        if total_area<=0:
            return None
        wanted = len(ids)*options.trial_factor*sum(areas[i] for i in members)/total_area
        factor = max(wanted,1.)/len(members)
        return replace(options,density=(factor,0),trial_factor=factor)
    with source_repair.replacing_together(data,faces):
        for members,loops in domains:
            local = domain_options(members)
            domain = options if local is None else local
            border = list(loops[0]) if len(loops)==1 else []
            band = len(loops)>=2 and domain.goal=='ORIGINAL'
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
            old: Piece = tuple(vertices),tuple(map(point,vertices)),tuple(old_faces)
            slot = slots[members[0]]
            link=None
            proposal = old
            level: int | None = None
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
                pieces.append((old,old,slot))
                levels.append(None)
                complete = False
                continue
            border_missing = len(border)<3 and not band
            key = slot,frozenset(border)
            if band:
                border = [v for loop in loops for v in loop]
                boundary_set = set(border)
                def mapped(v: int, mask: int) -> int | None:
                    w = v
                    for axis,mapping in maps:
                        if mask & (1<<axis):
                            image = mapping.item(w) if w<len(mapping) else -1
                            if image<0:
                                return None
                            w = image
                    return w
                fixed = tuple(mask for mask in masks
                              if all((w:=mapped(v,mask)) is not None and w in boundary_set
                                     for v in boundary_set))
                requested = band_rows
                if requested is None and require_all:
                    requested = (max(1,rounded(2*len(members_faces)/len(border)))
                                 if domain.loops is None else domain.loops+1)
                compact = None
                if requested is not None and len(loops)==2:
                    member_set = set(members_faces)
                    surface = triangle_source(data,member_set,sorted(
                        {v for f in member_set for v in integer_list(data.corners(f))}))
                    compact = material_contours.contour_rows(
                        [point(v) for v in loops[0]],[point(v) for v in loops[1]],requested,
                        domain.mode=='CONCENTRIC',surface.tree,deadline)
                    if compact is not None and domain.axes and not preserves_seam(
                            Patch(len(border),tuple(compact[0]),tuple(compact[1])),domain.axes):
                        compact = None
                if compact is not None:
                    proposal = tuple(border),tuple(compact[0]),tuple(compact[1])
                    built = True
                else:
                    if len(loops)>2:
                        ring_count = None if domain.loops is None else domain.loops+1
                    else:
                        ring_count = domain.loops+1 if domain.loops is not None and require_all else None
                    try:
                        plan = fit.band(data,loops,set(members_faces),fixed,domain,ring_count,deadline)
                    except geometry.CalculationLimit:
                        limited = True
                        complete = False
                    except geometry.CircleRetry as error:
                        if region_failure is None:
                            region_failure = DomainRefusal(slot,len(members_faces),tuple(border)).error(
                                str(error),error)
                        complete = False
                    else:
                        link=plan.evidence
                        proposal = tuple(border),plan.points,plan.faces
                        built = True
            elif key in copies:
                # A reflected copy shares its parent's fit, whose coarseness is counted once.
                link=reflected[key]
                proposal = copies[key]
            elif len(border)>=3:
                images: list[tuple[int,list[int]]] = []
                fixed_masks: list[int] = []
                for mask in masks:
                    image = list(border)
                    for axis,mapping in maps:
                        if mask & (1<<axis):
                            for k,v in enumerate(image):
                                w = mapping.item(v) if v<len(mapping) else -1
                                if w<0:
                                    raise unmatched_vertex(vertex=v)
                                image[k] = w
                    if frozenset(image)==key[1]:
                        fixed_masks.append(mask)
                    else:
                        images.append((mask,image))
                fit_options = domain
                if regular_islands and not require_all and all(v not in ring for v in border):
                    fit_options = replace(domain,mode='GRID',density=None,joint_relax=False)
                try:
                    layout,used,cut = fit.domain(data,tuple(border),set(members_faces),
                                                 tuple(fixed_masks),selected,fit_options,deadline)
                except geometry.CalculationLimit:
                    raise
                except geometry.CircleRetry as error:
                    if region_failure is None:
                        region_failure = DomainRefusal(slot,len(members_faces),tuple(border)).error(
                            str(error),error)
                    complete = False
                else:
                    limited |= cut
                    level = used
                    for mask,image in images:
                        points,polygons = material_reflect(layout.points,layout.faces,mask)
                        reflected[slot,frozenset(image)]=layout.evidence
                        copies[slot,frozenset(image)] = tuple(image),points,polygons
                    link=layout.evidence
                    proposal = tuple(border),layout.points,layout.faces
                    built = True
            if border_missing:
                complete = False
            evidence.append(link)
            pieces.append((old,proposal,slot))
            levels.append(level)
    choices: list[list[int]] = [[]]
    if complete:
        choices.append(list(range(len(pieces))))
    positions = {v:point(v) for v in ring}
    for original,changed,_ in pieces:
        positions.update((v,point(v)) for v in original[0])
        positions.update((v,point(v)) for v in changed[0])
    return Prepared(material_assemble(ring,positions,pieces,choices),choices,levels,odd,built,
                    missing_rim,region_failure,limited,tuple(evidence))


def admitted_layout(data: MeshData, ring: tuple[int,...], members: frozenset[int],
                    layouts: list[Layout], deadline: float | None, masks: tuple[int,...],
                    target: float | None, guide: tuple[tuple[Point,...],tuple[tuple[int,...],...]] | None,
                    fitted: list[int], seam_width: float | None, *,
                    parents: tuple[tuple[candidate_audit.Candidate,...],...] = (),
                    interval: tuple[float,float] | None = None,
                    rings: Sequence[Sequence[int]] | None = None, retained: Outside | None = None
                    ) -> tuple[int,Patch,bool,fill_score.Rank]:
    """The joined layout that ranks best against the exterior fan (native `admitted_layout`).

    Layouts nearest the Density target are joined first. Within its interval the
    score compares flow, surface fit and the spacing of closed seams.
    Without a target, a domain layout then slides its seam vertices along the seam
    toward even spacing; with a guide, Relax Interior smooths each material's vertices.
    """
    boundary = len(ring)
    outside_fan = retained if retained is not None else outside(data,ring,members,rings)
    scoring = surface.FitSurface.capture(data,members)
    def cost(patch: Patch, labels: tuple[int,...],stage: str, inputs: tuple[candidate_audit.Candidate | None,...]
             ) -> tuple[Patch,fill_score.Rank]:
        check_deadline(deadline,'ranking material fills')
        flow=evaluate(patch,outside_fan)
        rank=scoring.rank(patch,target,flow.cost(),deadline)
        return rated(patch,labels,stage,inputs,rank,flow.terms()),rank
    def rated(patch: Patch,labels: tuple[int,...],stage: str,inputs: tuple[candidate_audit.Candidate | None,...],
              rank: fill_score.Rank, flow: candidate_audit.Terms=()) -> Patch:
        score=rank.score()
        terms=score.terms if interval is None else (*score.terms,('lower',interval[0]),('upper',interval[1]))
        return patch.assessed(candidate_audit.assess(stage,boundary,patch.points,patch.faces,score.parameters,
                                                      terms+flow,score.key,inputs,labels))
    def improve(result: Patch, materials: tuple[int,...], best_value: fill_score.Rank
                ) -> tuple[Patch,fill_score.Rank]:
        polygons = result.faces
        seam = material_seam_vertices(result,materials)
        if guide is not None:
            groups: dict[int,set[int]] = defaultdict(set)
            for poly,slot in zip(polygons,materials,strict=True):
                check_deadline(deadline,'preparing material surface relaxation')
                groups[slot].update(i for i in poly if i>=boundary and i not in seam)
            relax_base = result
            for corners_only in (True,False):
                try:
                    relaxed = physical_relax.smooth(relax_base,masks,deadline,seam,
                                                    source_surface=guide,corners_only=corners_only)
                except geometry.CircleRetry:
                    continue
                for slot in sorted(groups):
                    pts = tuple(relaxed.points[i] if i in groups[slot] else p
                                for i,p in enumerate(result.points))
                    trial_patch = Patch(boundary,pts,polygons)
                    trial_patch,value = cost(trial_patch,materials,"material smoothing",(result.evidence,))
                    if value<best_value and valid_patch(trial_patch,check_contacts=True):
                        best_value,result = value,trial_patch
        return result,best_value
    def key(rank: fill_score.Rank, layout: Patch) -> tuple[float,bool,float]:
        ratio = len(layout.faces)/len(members)
        excess=0. if fill_refinement.first_only.get() else rank.excess
        return excess,interval is not None and not interval[0]<=ratio<interval[1],rank.cost
    validation_start = monotonic()
    def valid_patch(patch: Patch, *, check_contacts: bool) -> bool:
        corners = np.asarray([patch.points[v] for f in patch.faces for v in f],dtype=np.float32)
        offsets = np.cumsum([0,*(len(f) for f in patch.faces)],dtype=np.int32)
        return (not batch_face_checks.failures(corners,offsets,deadline)
                and (not check_contacts or triangles_clear(patch,deadline)
                     and source_repair.layout_clear(data,ring,set(members),patch,deadline)))
    partners: dict[int,tuple[tuple[int,...],...]] = {}
    ordered: list[tuple[int,Layout]] = []
    for i,layout in enumerate(layouts):
        if (len(layout[1])!=len(layout[2]) or boundary>len(layout[0]) or not layout[1]
                or any(v>=len(layout[0]) for f in layout[1] for v in f)):
            raise ValueError('Invalid material layout')
        matching = generated_maps(boundary,coordinates([Vector(p) for p in layout[0]]),layout[1],masks,
                                  MIRROR_DISTANCE,lambda:check_deadline(deadline,'pairing material faces'))
        if matching is not None:
            partners[i] = matching
            ordered.append((i,layout))
    if not ordered and masks:
        raise ReflectionMismatch('No ranked material layout matches the mirror.')
    def count_error(count: int) -> float:
        return 0. if target is None else abs(log(count/target))
    ranked: list[tuple[float,float,int,Layout]] = []
    for i,layout in ordered:
        error = count_error(len(layout[1]))
        seam_cost = 0.
        if seam_width is not None and target is not None:
            traced = material_crossings.arcs(layout[0],layout[1],layout[2],boundary,deadline)
            if traced is not None:
                closed = [path for key,path in traced[0].items() if key[2]==maxsize]
                if closed:
                    def stray(path: list[int]) -> float:
                        perimeter = sum(Vector(layout[0][a]).__sub__(Vector(layout[0][b])).length
                                        for a,b in pairwise(path))
                        return abs(log((len(path)-1)*seam_width/max(perimeter,1e-12)))
                    seam_error = sum(map(stray,closed))/len(closed)
                    incidence = [0]*len(layout[0])
                    for face in layout[1]:
                        for v in face:
                            incidence[v] += 1
                    turns = sum(abs(n-4) for n in incidence[boundary:])
                    seam_cost = seam_error+turns/len(layout[1])
        ranked.append((error,seam_cost,i,layout))
    ranked.sort(key=lambda row:row[0])
    best: tuple[fill_score.Rank,int,Patch,tuple[int,...]] | None = None
    longest_trial = 0.
    ranking_limited = False
    crossed_join = False
    for position,(_,seam_cost,i,layout) in enumerate(ranked):
        started = monotonic()
        # Leave time for another validation and the final mirror check.
        if best is not None and deadline is not None and deadline-started<3*longest_trial:
            ranking_limited = True
            break
        try:
            # A failed join can take many rechecks of the entire mesh. Leave
            # other layouts and density refinement a share of the budget.
            stop = fraction(deadline,.5/(len(ranked)-position)) if target is not None else deadline
            joined = source_repair.join_material(data,ring,set(members),
                Patch(boundary,layout[0],layout[1]),layout[2],masks,partners[i],stop)
            if joined is None:
                crossed_join = True
            elif valid_patch(joined,check_contacts=False):
                joined,rank = cost(joined,layout[2],"material join",parents[i] if parents else ())
                if guide is not None:
                    try:
                        joined,rank = improve(joined,layout[2],rank)
                    except geometry.CalculationLimit:
                        ranking_limited = True
                if seam_cost:
                    rank=rank.adjusted(seam_cost)
                    joined=rated(joined,layout[2],"seam spacing",(joined.evidence,),rank)
                order=key(rank,joined)
                score=rank.score()
                joined=joined.assessed(candidate_audit.assess("material comparison",boundary,joined.points,
                    joined.faces,score.parameters,score.terms,(order[0],float(order[1]),order[2]),
                    (joined.evidence,),layout[2]))
                if best is None or order<key(best[0],best[2]):
                    best = rank,i,joined,layout[2]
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
    if best is None:
        # A fill that follows intersecting source faces inherits the intersections.
        source_repair.report_crossings(data,members,'',deadline)
        raise geometry.CircleRetry(
            'No joined material fill passed the geometry checks. An attempted fill crossed itself '
            + 'or intersected faces outside the patch.' if crossed_join else
            'The tested fills could not be joined along the material boundaries.')
    best_cost,index,base,materials = best
    if ranking_limited:
        return index,base,True,best_cost
    if index in fitted or target is not None:
        return index,base,False,best_cost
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
        return index,base,True,best_cost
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
        arcs: list[tuple[float,Point,int,list[int]]] = []
        for v,neighbors in sorted(seam.items()):
            check_deadline(deadline,'comparing material seam spacing')
            if (v<boundary or len(neighbors)!=2 or len(incident[v])!=4
                    or any((points[m[v]],m[v])<(points[v],v) for m in maps_found)):
                continue
            ends = sorted(neighbors,key=lambda k:(points[k],k))
            left,right = (span(v,k) for k in ends)
            arcs.append((-abs(left-right)/max(left+right,1e-15),points[v],v,ends))
        arcs.sort()
        # Seam moves in both orders of imbalance, keeping two partial placements,
        # with at most 48 trials per order.
        for backward in (False,True) if arcs else ():
            beam: list[tuple[fill_score.Rank,list[Point],Patch]] = [(best_cost,list(points),base)]
            attempts = 0
            for step in range(len(arcs)):
                check_deadline(deadline,'comparing material seam spacing')
                _,_,v,ends = arcs[-1-step if backward else step]
                choices = list(beam)
                for _,current,parent in beam:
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
                            trial_patch,value=cost(Patch(boundary,tuple(trial),polygons),materials,
                                                   "seam movement",(parent.evidence,))
                            if sum(rank<=value for rank,_,_ in choices)>=2:
                                continue
                            if not valid_patch(trial_patch,check_contacts=True):
                                continue
                            if value<best_value:
                                best_value,result = value,trial_patch
                            choices.append((value,trial,trial_patch))
                choices.sort(key=lambda choice:choice[0])
                beam = choices[:2]
                if attempts>=48:
                    break

    except geometry.CalculationLimit:
        return index,result,True,best_value
    return index,result,False,best_value



def fit_band_materials(data: MeshData, rings: Sequence[Sequence[int]], faces: Sequence[int],
                       slots: Sequence[int], fit: Fit, mode: str, loops: int | None, density: float,
                       allow_tris: bool, adaptive_density: bool, masks: tuple[int,...],
                       axes: tuple[int,...], maps: Maps, deadline: float | None
                       ) -> tuple[Patch,tuple[int,...],bool]:
    """Join a mixed-material band's refilled domains (native `fit_band_materials`).

    The nominal rows and the one- and two-row bands are prepared in turn. A loop count
    uses only the nominal rows; Adaptive Density keeps them when they yield a candidate.
    The row count shapes only domains bounded by exactly two loops: without one, the
    other counts would rebuild the nominal layout. The best-ranked joined layout wins.
    """
    if (len(rings)<2 or any(len(r)<3 for r in rings) or len(faces)!=len(slots) or not faces
            or any(a>=b for a,b in pairwise(faces)) or not isfinite(density) or density<=0):
        raise ValueError('Invalid material band input')
    rim = tuple(v for r in rings for v in r)
    selected = frozenset(faces)
    options = Options(mode=mode,loops=loops,goal='ORIGINAL',density=None,trial_factor=density,
                      allow_tris=allow_tris,axes=axes,relax=False,spacing=1,automatic=False,
                      inset=adaptive_density,joint_relax=False)
    target = density*len(selected)
    rows = [integer_list(data.corners(f)) for f in faces]
    banded = any(len(found)==2 for _,found in domain_loops(rows,slots,deadline))
    counts: tuple[int | None,...] = (None,) if loops is not None or not banded else (None,1,2)
    winner: tuple[fill_score.Rank,Patch,tuple[int,...]] | None = None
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
        for layout,choice in zip(parts.layouts,parts.choices,strict=True):
            if choice and layout not in candidates:
                candidates.append(layout)
                inputs.append(parts.parents(choice))
        if candidates:
            try:
                index,patch,stopped,rank = admitted_layout(data,rim,selected,candidates,deadline,masks,
                    target,None,list(range(len(candidates))),None,rings=rings,parents=tuple(inputs))
            except geometry.CalculationLimit:
                limited = True
            except geometry.CircleRetry as error:
                admission_failure = admission_failure or error
            else:
                limited |= stopped
                if winner is None or rank<winner[0]:
                    winner = rank,patch,candidates[index][2]
        if winner is not None and (adaptive_density or fill_refinement.finished()):
            break
    if winner is not None:
        return winner[1],winner[2],limited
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
                regular_islands: bool = False, band_rows: int | None = None,
                source_only: bool = False) -> Prepared:
        return prepare_materials(self.data,self.ring,self.faces,self.fit,slots,masks,maps,
                                 selected,options,deadline,regular_islands,band_rows,source_only)

    def whole(self, masks: tuple[int,...], selected: set[int] | None, options: Options,
              deadline: float | None) -> tuple[Patch,int | None,bool]:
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
        target = None if density is None else density[0]*len(self.faces)
        members = set(self.faces)
        source = (self.prepare(slots,masks,maps,selected,options,deadline,source_only=True)
                  if density is not None else None)
        independent_parity = source is not None and source.odd is not None
        prepared = (source if source is not None and independent_parity else
                    self.prepare(slots,masks,maps,selected,options,deadline))
        limited = prepared.limited
        odd_border = prepared.odd
        built = prepared.built
        levels = prepared.levels
        original = prepared.layouts[0]
        layouts: list[Layout] = []
        # The pieces each layout replaced, or `WHOLE`.
        provenance: list[list[int]] = []
        for layout,choice in zip(prepared.layouts,prepared.choices,strict=True):
            if choice or not layouts:
                layouts.append(layout)
                provenance.append(choice)
        def permitted(layout: Layout) -> bool:
            return (all(len(f)==4 or allow_tris and len(f)==3 for f in layout[1])
                    and preserves_seam(Patch(rim,layout[0],layout[1]),options.axes))
        fitted: list[int] = []
        parents=[prepared.parents(choice) for choice in provenance]
        jobs: list[Callable[[],Produced]] = []
        # Crossing rows, admitted strips and the whole-disk challenger are independent
        # candidates offered in this order.
        alternate=options
        if (target is not None and options.interval is None and mode=='ADAPTIVE' and not independent_parity
                and any(len(g[1])>target*fill_score.DENSITY_BAND for g in layouts[1:])):
            ratio=target/len(self.faces)
            alternate=replace(options,interval=(ratio/fill_score.DENSITY_BAND,ratio*fill_score.DENSITY_BAND))
        if independent_parity and allow_tris or alternate is not options:
            def refill() -> Produced:
                parts = self.prepare(slots,masks,maps,selected,alternate,deadline)
                return parts.generated(),parts.limited,None
            jobs.append(refill)
        for fixed_grid in (False,True) if prepared.odd is not None else ():
            if fixed_grid and density is None:
                continue
            def even(fixed_grid: bool = fixed_grid) -> Produced:
                return even_material_domains(self,original,masks,options,fixed_grid,deadline),False,None
            if fixed_grid and independent_parity:
                jobs.insert(0,even)
            else:
                jobs.append(even)
        for share in (1.,1.2,.85) if options.goal=='ORIGINAL' and mode!='CONCENTRIC' else ():
            def resampled(share: float = share) -> Produced:
                return resampled_domains(self,original,options,share,deadline),False,None
            jobs.append(resampled)
        if publish_fill and rim>=4 and rim%2==0:
            border = [Vector(p) for p in original[0][:rim]]
            corner,width,bends = grid_corners(border)
            reach = max((p-self.center).length for p in border)
            if (width*(rim//2-width)<=65536 and bends[corner]>1.9
                    and bends[(corner+width)%(rim//2)]>1.9
                    and all(abs((Vector(p)-self.center).dot(self.normal))<=reach*4e-6
                            for p in original[0])):
                def flat_cap(corner: int = corner, width: int = width
                             ) -> Produced:
                    points = list(border)
                    cells: list[tuple[int,...]] = []
                    _ = cap([(corner+i)%rim for i in range(rim)],points,cells,width,
                            check=lambda _:check_deadline(deadline,'fitting a flat material cap'))
                    trial = Patch(rim,tuple((p.x,p.y,p.z) for p in points),tuple(cells))
                    fitted_cap = material_crossings.candidate(original,trial,deadline)
                    return ([] if fitted_cap is None else [(fitted_cap,())]),False,None
                jobs.append(flat_cap)
        if target is not None and target<=6*rim:
            def strips() -> Produced:
                found,stopped = material_strips.candidates(original,rim,masks,target,deadline,
                    join_boundary=lambda layout,labels,mirrors,until: source_repair.join_material(
                        self.data,self.ring,members,layout,labels,masks,mirrors,until))
                return [(g,()) for g in sorted(found)],stopped,None
            jobs.append(strips)
        reference = (replace(options,trial_factor=1.,density=(1.,0))
                     if prepared.missing_rim is not None and density is not None
                     and options.trial_factor!=1. else None)
        for challenger_options in (options,*(() if reference is None else (reference,))):
            if require_all:
                break
            def challenger(challenger_options: Options = challenger_options
                           ) -> Produced:
                patch,level,cut = self.whole(masks,selected,challenger_options,deadline)
                layout = material_crossings.candidate(original,patch,deadline)
                links=() if patch.evidence is None else (patch.evidence,)
                return ([] if layout is None else [(layout,links)]),cut,(level,)
            jobs.append(challenger)
        original = layouts[0]
        # Relax Interior smooths the joined fill against the faces it replaces.
        guide = (original[0],original[1]) if options.joint_relax else None
        retained = outside(self.data,self.ring,self.faces)
        def rank() -> tuple[Patch,tuple[int,...],bool,int]:
            if len(layouts)==1 and not fitted and layouts[0]==original and not built:
                if not allow_tris and odd_border is not None:
                    raise odd_material_border(odd_border)
                if prepared.missing_rim is not None:
                    raise missing_rim_refusal(prepared.missing_rim)
                if prepared.limited:
                    raise geometry.CalculationLimit('filling the material regions')
                if prepared.region_failure is not None:
                    raise prepared.region_failure
                raise geometry.CircleRetry(
                    'No 3D layout fit the material regions while preserving their boundaries.')
            valid: list[Layout] = []
            sources: list[int] = []
            fitting: list[int] = []
            # An odd-domain seed still has to grow or shed rows before the walk.
            direction = None if independent_parity else options.walk or density
            for i,layout in enumerate(layouts):
                if i==0 and 0 not in fitted:
                    continue
                if permitted(layout) and (direction is None or direction[1]==0
                                          or density_policy.distance(len(layout[1])/len(self.faces),
                                                                     direction[0],direction[1]) is not None):
                    if i in fitted:
                        fitting.append(len(valid))
                    valid.append(layout)
                    sources.append(i)
            if not valid:
                if not allow_tris and odd_border is not None:
                    raise odd_material_border(odd_border)
                if prepared.limited:
                    raise geometry.CalculationLimit('filling the material regions')
                if prepared.region_failure is not None:
                    raise prepared.region_failure
                if (density is None or density[1]==0) and prepared.missing_rim is not None:
                    raise missing_rim_refusal(prepared.missing_rim)
                raise geometry.CircleRetry(
                    'No tested material-preserving fill had the permitted face types and a face count '
                    + 'in the requested density direction.' if density is not None and density[1]!=0 else
                    'No fill preserved the material curves with the permitted face types.')
            try:
                i,patch,stopped,_ = admitted_layout(self.data,self.ring,self.faces,valid,deadline,masks,
                    target,guide,fitting,None if density is None else target_width(
                        original,options.trial_factor*len(self.faces)),interval=options.interval,retained=retained,
                    parents=tuple(parents[j] for j in sources))
            except ReflectionMismatch:
                if not invariant(Patch(rim,original[0],original[1]),masks,MIRROR_DISTANCE,deadline):
                    raise source_symmetry_refusal() from None
                raise geometry.CircleRetry(
                    'No fill found so far both preserves the material boundaries and matches the mirror. '
                    + 'Enable Ignore Symmetry to fill the selected side independently.') from None
            except geometry.CalculationLimit:
                raise
            except geometry.CircleRetry:
                if prepared.limited:
                    raise geometry.CalculationLimit('filling the material regions') from None
                raise
            winner = sources[i]
            return patch,layouts[winner][2],stopped,winner
        if require_all and built and fill_refinement.first_only.get() and any(provenance):
            try:
                patch,labels,stopped,chosen = rank()
            except geometry.CircleRetry:
                pass
            else:
                used = tuple(level for part in provenance[chosen] if (level:=levels[part]) is not None)
                return patch,labels,limited or stopped,used
        # Stop optional comparisons only after the joined layout has passed
        # the same checks as a winner of the full contest.
        whole_level: int | None = None
        remaining = deque(jobs)
        refusal: geometry.CircleRetry | None = None
        ready = any(provenance) and alternate is options
        pending = {i for i,choice in enumerate(provenance) if choice}
        while True:
            while remaining:
                if ready and (fill_refinement.first_only.get() or density is not None and fill_refinement.finished()):
                    break
                job = remaining.popleft()
                try:
                    candidates,cut,level = job()
                except geometry.CalculationLimit:
                    limited = True
                    continue
                except geometry.CircleRetry:
                    continue
                limited |= cut
                if level is not None:
                    whole_level = level[0]
                for candidate,links in candidates:
                    index=offer(layouts,fitted,candidate)
                    if index==len(parents):
                        parents.append(links)
                    else:
                        parents[index]+=links
                    pending.add(index)
                    ready = True
            # No new candidate reached validation. Keep the specific failure
            # of the last completed comparison instead of repeating it.
            if refusal is not None and not pending:
                raise refusal
            if density is not None:
                goal = options.trial_factor*len(self.faces)
                stop = fraction(deadline,.25)
                width = target_width(original,goal)
                alternatives: list[JoinedInput] = []
                try:
                    for i in sorted(pending):
                        layout = layouts[i]
                        if independent_parity and goal>=len(layout[1]):
                            continue
                        result = (material_contours.coarsen_interfaces(layout,rim,goal,stop)
                                  if goal<len(layout[1]) else
                                  material_contours.refine_interfaces(layout,goal,width,stop))
                        if result is not None:
                            alternatives.append((result,parents[i]))
                except geometry.CalculationLimit:
                    limited = True
                for layout,links in alternatives:
                    if offer(layouts,fitted,layout)==len(parents):
                        parents.append(links)
            try:
                g,labels,stopped,chosen = rank()
                break
            except geometry.CircleRetry as failure:
                if not remaining:
                    raise
                refusal = failure
                ready = False
                pending.clear()
        # A whole-disk or strip layout replaces the domain combination it equals.
        provenance.extend([[WHOLE]]*(len(layouts)-len(provenance)))
        for i in fitted:
            provenance[i] = [WHOLE]
        choice = provenance[chosen] if chosen<len(provenance) else []
        def verify(layout: Layout, stop: float | None) -> tuple[Patch,tuple[int,...]] | None:
            checked = batch_patch.checked(Patch(rim,layout[0],layout[1]),None,stop)
            if (checked is not None and reflection_maps(checked,masks,MIRROR_DISTANCE,stop) is not None
                    and triangles_clear(checked,stop)
                    and source_repair.layout_clear(self.data,self.ring,members,checked,stop)):
                return checked,layout[2]
            return None
        if density is not None and density[1]==0 and choice:
            stop = fraction(deadline,.5)
            try:
                width = target_width(original,options.trial_factor*len(self.faces))
                candidate = material_contours.split_crossing_rows((g.points,g.faces,labels),width,stop)
                if candidate is not None and (result:=verify(candidate,stop)) is not None:
                    g,labels = (result[0].assessed(g.evidence) if g.evidence else result[0]),result[1]
            except geometry.CalculationLimit:
                limited = True
        used_levels: tuple[int,...] = ((() if whole_level is None else (whole_level,)) if choice==[WHOLE] else
                       tuple(level for piece in choice
                             if 0<=piece<len(levels) and (level:=levels[piece]) is not None))
        if odd_border is not None and target is not None and target+.5<len(g.faces):
            stop = fraction(deadline,.65)
            try:
                reduced = coarsen_material(self.data,sorted(self.faces),g,labels,target,stop,
                                           masks,options.axes)
                if reduced is not None and source_repair.layout_clear(
                        self.data,self.ring,members,reduced[0],stop):
                    g,labels = (reduced[0].assessed(g.evidence) if g.evidence else reduced[0]),reduced[1]
            except (geometry.CircleRetry,geometry.CalculationLimit):
                pass
        if odd_border is not None and target is not None and target>len(g.faces):
            densified = self.densify_parity_seed(g,labels,masks,options,target,deadline)
            if densified is not None:
                g,labels = (densified[0].assessed(g.evidence) if g.evidence else densified[0]),densified[1]
        return g,labels,limited or stopped,used_levels

    def admit(self, layout: Layout, masks: tuple[int,...], axes: tuple[int,...],
              deadline: float | None, *, mirrored: bool) -> Patch | None:
        """The layout's faces when they pass the checks a densified fill needs."""
        patch = batch_patch.checked(Patch(len(self.ring),layout[0],layout[1]),None,deadline)
        if (patch is None or not preserves_seam(patch,axes) or not triangles_clear(patch,deadline)
                or not source_repair.layout_clear(self.data,self.ring,set(self.faces),patch,deadline)):
            return None
        if mirrored and reflection_maps(patch,masks,MIRROR_DISTANCE,deadline) is None:
            return None
        return patch

    def densify_parity_seed(self, g: Patch, labels: tuple[int,...],
                            masks: tuple[int,...], options: Options, target: float,
                            deadline: float | None) -> tuple[Patch,tuple[int,...]] | None:
        """Raise a parity-repaired fill toward `target` without moving the material curves."""
        refinement = fraction(deadline,.65)
        def conflicts(layout: Layout, stop: float | None) -> set[int]:
            points = np.asarray(layout[0],dtype=np.float32)
            corners = np.asarray([points[v] for f in layout[1] for v in f],dtype=np.float32)
            offsets = np.cumsum([0,*(len(f) for f in layout[1])],dtype=np.int32)
            patch = Patch(len(self.ring),layout[0],layout[1])
            if not preserves_seam(patch,options.axes):
                return set(range(len(layout[1])))
            blocked=set(batch_face_checks.failures(corners,offsets,stop))
            if not blocked:
                def record(a: int,b: int) -> None:
                    blocked.update((a,b))
                _=triangles_clear(patch,stop,record)
                blocked.update(source_repair.layout_crossings(self.data,self.ring,set(self.faces),patch,stop))
            return blocked
        def admit(layout: Layout, stop: float | None) -> bool:
            return not conflicts(layout,stop)
        current: Layout = (g.points,g.faces,labels)
        before = len(current[1])
        try:
            candidate = material_contours.densify_closed_rows(current,len(self.ring),target,masks,
                                                              admit,refinement)
            if candidate is not None:
                current = candidate
        except geometry.CalculationLimit:
            pass
        if not masks and len(current[1])<rounded(target):
            try:
                current = material_contours.densify_quad_pairs(current,target,conflicts,refinement)
            except geometry.CalculationLimit:
                pass
        if before<len(current[1]):
            return Patch(len(self.ring),current[0],current[1]),current[2]
        return None

    def refine_open_material_rows(self, chosen: Chosen, slots: Sequence[int], masks: tuple[int,...],
                                  factor: float, stop: float | None
                                  ) -> tuple[Patch,tuple[int,...]] | None:
        g = chosen[0]
        base: Layout = (g.points,g.faces,chosen[1])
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
        if material_contours.interface_count(base,stop)>source_interfaces:
            return None
        width = sqrt(total/(factor*len(self.faces)))
        def admit(layout: Layout, deadline: float | None) -> tuple[Patch,tuple[int,...]] | None:
            patch = batch_patch.checked(Patch(len(self.ring),layout[0],layout[1]),None,deadline)
            if (patch is None or not triangles_clear(patch,deadline)
                    or not source_repair.layout_clear(self.data,self.ring,set(self.faces),patch,deadline)):
                return None
            return patch,layout[2]
        return material_contours.refine_open_interfaces(base,len(self.ring),width,masks,admit,stop)

    def densify_material_rows(self, slots: Sequence[int], masks: tuple[int,...], maps: Maps,
                              selected: set[int] | None, options: Options, deadline: float | None,
                              allow_tris: bool, target: float, current: Chosen) -> Chosen | None:
        """Plan a coarser seed and split its closed rows up to a dense Density request."""
        rim = len(self.ring)
        fan = outside(self.data,self.ring,self.faces)
        donors = tuple(sorted(self.faces))
        scoring = surface.FitSurface.capture(self.data,self.faces)
        def rating(patch: Patch, labels: tuple[int,...], parent: Patch
                   ) -> tuple[tuple[fill_score.Rank,int],candidate_audit.Candidate]:
            check_deadline(deadline,'ranking densified material rows')
            # Preview the placement that Relax Interior will apply after joining.
            fixed = material_seam_vertices(patch,labels)
            try:
                measured = physical_relax.on_source(patch,self.data,donors,deadline,masks,fixed)
            except geometry.CircleRetry:
                measured = patch
            flow = evaluate(measured,fan)
            rank=scoring.rank(measured,target,flow.cost(),deadline)
            score=rank.score()
            item=candidate_audit.assess("material densification",rim,measured.points,measured.faces,
                score.parameters,score.terms+flow.terms(),(*score.key,flow.poles),(parent.evidence,),labels)
            return (rank,flow.poles),item
        try:
            initial,_ = rating(current[0],current[1],current[0])
        except geometry.CalculationLimit:
            return None
        # Already coherent dense fills do not need another planning pass.
        if initial[0].excess==initial[0].density==0. and initial[1]<=8:
            return None
        best: tuple[tuple[fill_score.Rank,int],Chosen] | None = None
        factors = dict.fromkeys(rounded(target*share/len(self.faces)*10)/10
                                for share in (.74,.68,.82,5/6))
        for factor in factors:
            try:
                plan = replace(options,density=(factor,0),trial_factor=factor)
                seed,labels,limited,provenance = self.contest_at(slots,masks,maps,selected,plan,
                                                                 deadline,allow_tris)
                def admit(layout: Layout, stop: float | None) -> bool:
                    return self.admit(layout,masks,options.axes,stop,mirrored=True) is not None
                densified = material_contours.densify_closed_rows(
                    (seed.points,seed.faces,labels),rim,target,masks,admit,deadline)
                if densified is None:
                    continue
                fill = batch_patch.checked(Patch(rim,densified[0],densified[1]),None,deadline)
                if fill is None:
                    continue
                score,link = rating(fill,densified[2],seed)
                fill=fill.assessed(link)
            except (geometry.CircleRetry,geometry.CalculationLimit):
                continue
            if score<initial and (best is None or score<best[0]):
                best = score,(fill,densified[2],limited,provenance)
        return None if best is None else best[1]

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
        if (not isinstance(result,BaseException) and density is not None and density[1]==0
                and density[0]>=2 and not project_rows.get()):
            candidate = self.densify_material_rows(slots,masks,maps,selected,options,deadline,
                                                   allow_tris,density[0]*len(self.faces),result)
            if candidate is not None:
                return candidate
        if density is not None and density[1]==0 and options.trial_factor>1:
            if isinstance(result,BaseException):
                raise result
            chosen = result
            try:
                refined = self.refine_open_material_rows(chosen,slots,masks,options.trial_factor,
                                                         fraction(deadline,.5))
                if refined is not None:
                    chosen = (refined[0],refined[1],chosen[2],chosen[3])
            except geometry.CalculationLimit:
                chosen = (chosen[0],chosen[1],True,chosen[3])
            return chosen
        if (options.mode!='ADAPTIVE' or density is not None or options.automatic
                or not isinstance(result,geometry.CircleRetry)):
            if isinstance(result,BaseException):
                raise result
            return result
        # A domain fit can pass on its own and fail once joined. Denser rows can follow
        # a fold that the individual coarse fills cut across.
        requested = options.spacing
        tried = {requested}
        for spacing in (requested+1,-(-requested//2),3,2,1):
            if spacing in tried:
                continue
            tried.add(spacing)
            try:
                return self.contest_at(slots,masks,maps,selected,replace(options,spacing=spacing),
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


def nested(disk: MaterialDisk, data: MeshData, rim: int, faces: int) -> MaterialDisk:
    return MaterialDisk(data,tuple(range(rim)),frozenset(range(faces)),disk.fit,disk.center,disk.normal)


def even_material_domains(disk: MaterialDisk, source: Layout, masks: tuple[int,...],
                          options: Options, fixed_grid: bool,
                          deadline: float | None) -> list[JoinedInput]:
    """Make odd material domains even by inserting stations on shared curves.

    Each action inserts the full reflection orbit of one edge.
    """
    rim = len(disk.ring)
    points,faces,slots = source
    domains = domain_loops(faces,slots,deadline)
    domain_of = [0]*len(faces)
    odd: set[int] = set()
    for i,(members,loops) in enumerate(domains):
        for face in members:
            domain_of[face] = i
        if sum(len(loop) for loop in loops)%2:
            odd.add(i)
    partners = generated_maps(rim,coordinates([Vector(p) for p in points]),faces,masks,MIRROR_DISTANCE,
                              lambda: check_deadline(deadline,'matching mirrored material stations'))
    if partners is None:
        return []
    def edge(a: int, b: int) -> tuple[int,int]:
        return min(a,b),max(a,b)
    owners: dict[tuple[int,int],list[int]] = defaultdict(list)
    for face,domain in zip(faces,domain_of,strict=True):
        check_deadline(deadline,'finding shared material edges')
        for a,b in face_edges(face):
            owners[edge(a,b)].append(domain)
    actions: list[tuple[float,set[int],list[tuple[int,int]]]] = []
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
            actions.append((min(dist(points[u],points[v]) for u,v in orbit),flips,orbit))
    actions.sort(key=lambda action:(-action[0],action[2]))
    # Eliminate parity constraints over GF(2). A station can affect more than two
    # domains when its reflected edges lie in different regions.
    basis: dict[int,tuple[set[int],set[int]]] = {}
    for i,(_,action_flips,_) in enumerate(actions):
        flips = set(action_flips)
        chosen = {i}
        while flips:
            check_deadline(deadline,'balancing material boundary stations')
            pivot = min(flips)
            if pivot in basis:
                row,previous = basis[pivot]
                flips ^= row
                chosen ^= previous
            else:
                basis[pivot] = flips,chosen
                break
    chosen_actions: set[int] = set()
    while odd:
        pivot = min(odd)
        if pivot not in basis:
            return []
        row,indices = basis[pivot]
        odd ^= row
        chosen_actions ^= indices
    if not chosen_actions:
        return []
    placed = list(points)
    inserted: dict[tuple[int,int],int] = {}
    for i in sorted(chosen_actions):
        for a,b in actions[i][2]:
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
    axes: list[tuple[int,np.ndarray[tuple[int],np.dtype[np.int32]]]] = []
    added = sorted(inserted.items(),key=lambda item:item[1])
    for mask,mapping in zip(masks,partners,strict=True):
        if mask.bit_count()!=1:
            continue
        images = [inserted[edge(mapping[a],mapping[b])] for (a,b),_ in added]
        axes.append((mask.bit_length()-1,np.asarray([*mapping,*images],dtype=np.int32)))
    working = nested(disk,working_mesh(placed,rows),rim,len(labels))
    factor = options.trial_factor*len(slots)/len(labels)
    adjusted = replace(options,trial_factor=factor,allow_tris=False)
    if fixed_grid:
        adjusted = replace(adjusted,mode='CONCENTRIC_GRID',loops=0)
    parts = working.prepare(labels,masks,tuple(axes),None,adjusted,deadline)
    return parts.generated()


def resampled_domains(disk: MaterialDisk, source: Layout, options: Options, share: float,
                      deadline: float | None) -> list[JoinedInput]:
    """Refit both domains against a common simplified closed seam.

    The temporary mesh supplies a surface to the usual band and disk generators; only
    their independently built faces can enter the contest on the original mesh.
    """
    rim = len(disk.ring)
    points,faces,slots = source
    traced = material_crossings.arcs(points,faces,slots,rim,deadline)
    if traced is None:
        return []
    width = target_width(source,options.trial_factor*len(faces))
    merge: dict[int,int] = {}
    placed: list[Point] = list(points)
    insert: dict[tuple[int,int],list[int]] = {}
    closed = False
    for (_,_,a,b,_),found in sorted(traced[0].items()):
        path = list(found)
        if a!=maxsize or b!=maxsize or len(path)<4:
            continue
        closed = True
        _ = path.pop()
        # Choose a geometric origin so sorting vertex IDs or subdividing a straight
        # segment cannot rotate the whole layout.
        start = min(range(len(path)),key=lambda i:points[path[i]])
        path = path[start:]+path[:start]
        path.append(path[0])
        n = len(path)-1
        arc = [0.]
        for u,v in pairwise(path):
            arc.append(arc[-1]+dist(points[u],points[v]))
        if arc[n]<=1e-12:
            return []
        # Preserve shape-defining turns, then distribute samples by physical length.
        spans: list[tuple[int,int]] = []
        pending = [(0,n)]
        while pending:
            check_deadline(deadline,'simplifying a material seam')
            lo,hi = pending.pop()
            p,q = Vector(points[path[lo]]),Vector(points[path[hi]])
            d = q-p
            den = max(d.dot(d),1e-30)
            worst: tuple[float,int] | None = None
            for i in range(lo+1,hi):
                c = Vector(points[path[i]])
                t = min(max((c-p).dot(d)/den,0.),1.)
                gap = (c-(p+d*t)).length
                if worst is None or gap>=worst[0]:
                    worst = gap,i
            if worst is not None and worst[0]>width*.08:
                pending.append((worst[1],hi))
                pending.append((lo,worst[1]))
            else:
                spans.append((lo,hi))
        desired = max(rounded(arc[n]/(width*share)),len(spans),4)
        desired += desired%2
        if desired>65536:
            return []
        pieces = [1]*len(spans)
        for _ in range(len(spans),desired):
            check_deadline(deadline,'simplifying a material seam')
            i = max(range(len(spans)),key=lambda k:((arc[spans[k][1]]-arc[spans[k][0]])/pieces[k],k))
            pieces[i] += 1
        for (lo,hi),segments in zip(spans,pieces,strict=True):
            length = arc[hi]-arc[lo]
            if length<=1e-15:
                return []
            def station(i: int, lo: int = lo, length: float = length, segments: int = segments) -> int:
                return min(rounded((arc[i]-arc[lo])/length*segments),segments)
            reps: list[tuple[float,int] | None] = [None]*(segments+1)
            for i in range(lo,hi+1):
                j = station(i)
                err = abs(arc[i]-arc[lo]-length*j/segments)
                current = reps[j]
                if current is None or err<current[0]:
                    reps[j] = err,path[i]
            vertices: list[int] = []
            for j,rep in enumerate(reps):
                at = arc[lo]+length*j/segments
                i = min(max(sum(1 for x in arc if x<=at)-1,lo),hi-1)
                t = min(max((at-arc[i])/max(arc[i+1]-arc[i],1e-30),0.),1.)
                if rep is None:
                    placed.append((0.,0.,0.))
                    v = len(placed)-1
                else:
                    v = rep[1]
                p,q = points[path[i]],points[path[i+1]]
                placed[v] = (p[0]*(1-t)+q[0]*t,p[1]*(1-t)+q[1]*t,p[2]*(1-t)+q[2]*t)
                vertices.append(v)
            for i in range(lo,hi):
                u,v = path[i],path[i+1]
                j,k = station(i),station(i+1)
                merge[u] = vertices[j]
                if k>j+1:
                    between = vertices[j+1:k]
                    if u>v:
                        between.reverse()
                    insert[min(u,v),max(u,v)] = between
    if not closed:
        return []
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
            return []
        rows.append(tuple(deduped))
        labels.append(slot)
    working = nested(disk,working_mesh(placed,rows),rim,len(labels))
    adjusted = replace(options,trial_factor=options.trial_factor*len(faces)/len(labels))
    layouts: list[JoinedInput] = []
    for regular,compact in ((True,1),(True,2),(True,3),(True,None),(False,None)):
        try:
            parts = working.prepare(labels,(),(),None,adjusted,deadline,regular_islands=regular,
                band_rows=None if options.mode in ('CONCENTRIC','CONCENTRIC_GRID') else compact)
        except geometry.CalculationLimit:
            if layouts:
                break
            raise
        except geometry.CircleRetry:
            continue
        layouts.extend(parts.generated())
        if layouts and fill_refinement.finished():
            break
    return layouts
