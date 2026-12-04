"""Build material domains independently, sharing source seam identities in every candidate."""
from dataclasses import dataclass
from collections import defaultdict
from collections.abc import Callable, Sequence
from itertools import pairwise
from math import sqrt
from time import monotonic
import numpy as np
from .patch_intersections import triangles_clear
from . import source_repair
from . import batch_boundary, batch_face_checks, density_inset, density_policy, geometry, material_crossings, material_strips, physical_relax, quad_search
from .adaptive_topology import Outside, Patch, Point, Port, evaluate
from .analysis_engine import NativeDiskInput, current_engine, using_native
from .surface import ProjectionStatus
from .candidate_symmetry import invariant, reflection_maps
from .symmetry import MIRROR_DISTANCE, SourceSymmetryError
from .batch_arrays import Integers
from .batch_data import MeshData, integer_list
from .geometry_core import remaining_seconds

type Layout = tuple[tuple[Point,...],tuple[tuple[int,...],...],tuple[int,...]]
type Part = tuple[tuple[int,...], Patch]
type Joined = tuple[Patch,tuple[int,...],tuple[int,...],bool]
type Rebuild = Callable[[tuple[int,...],set[int],tuple[int,...],bool],Patch]


def source_symmetry_refusal() -> SourceSymmetryError:
    return SourceSymmetryError(
        f'Input is not symmetric within the mirror tolerance ({MIRROR_DISTANCE:g}).')


def unmatched_diagonal(data: MeshData, faces: list[tuple[list[int],int]],
                       missing: list[tuple[list[int],int]]) -> int | None:
    p = data.source.positions
    vertices = {v for face,_ in faces+missing for v in face}
    points = {v:(p.item(v,0),p.item(v,1),p.item(v,2)) for v in vertices}
    engine = current_engine() if using_native() else None
    if engine is not None:
        return engine.material_diagonals(faces,missing,points)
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


def domains(faces: list[list[int]], labels: list[int],
            deadline: float | None) -> list[tuple[list[int],list[int]]]:
    engine = current_engine() if using_native() else None
    if engine is not None:
        return engine.material_domains(faces,labels,remaining_seconds(deadline))
    geometry.check_deadline(deadline,'finding material regions')
    if len(faces)!=len(labels):
        raise ValueError('Invalid material domain input')
    owners: dict[tuple[int,int],list[int]] = defaultdict(list)
    for i,face in enumerate(faces):
        geometry.check_deadline(deadline,'finding material regions')
        if len(face)<3:
            raise ValueError('Invalid material domain input')
        for a,b in pairwise(face+face[:1]):
            owners[min(a,b),max(a,b)].append(i)
    seen = bytearray(len(faces))
    groups: list[tuple[list[int],list[int]]] = []
    for first in range(len(faces)):
        if seen[first]:
            continue
        todo = [first]
        seen[first] = 1
        members: list[int] = []
        border: list[tuple[int,int]] = []
        while todo:
            geometry.check_deadline(deadline,'finding material regions')
            i = todo.pop()
            members.append(i)
            face = faces[i]
            for a,b in pairwise(face+face[:1]):
                side = owners[min(a,b),max(a,b)]
                if len(side)==2 and labels[side[0]]==labels[side[1]]:
                    other = side[1] if i==side[0] else side[0]
                    if not seen[other]:
                        seen[other] = 1
                        todo.append(other)
                else:
                    border.append((a,b))
        following = dict(border)
        ring: list[int] = []
        if following and len(following)==len(border):
            v = min(following)
            while v in following:
                geometry.check_deadline(deadline,'finding material regions')
                ring.append(v)
                v = following.pop(v)
            if following or v!=ring[0]:
                ring.clear()
        groups.append((sorted(members),ring))
    return groups


@dataclass
class Prepared:
    source: Layout
    choices: dict[Layout,tuple[int,...]]
    fitted: set[Layout]
    odd_border: tuple[int,int] | None
    limited: bool
    # A domain fill was built, even one identical to its source faces.
    built: bool


@dataclass
class DomainReport:
    levels: dict[int,tuple[int,...]]
    limited: bool = False


# The coarseness levels of the chosen fill's fitted parts, whether any part was replaced,
# and the first level any part or the whole disk settled on.
type MaterialUse = tuple[tuple[int,...],bool,int | None]


def native_contest(owned: NativeDiskInput,ring: tuple[int,...],labels: list[int],
                   masks: tuple[int,...],maps: tuple[tuple[int,Integers],...],selected: set[int] | None,
                   status: ProjectionStatus,relax: bool,joint_relax: bool,allow_tris: bool,
                   factor: float | None,scan: int,deadline: float | None
                   ) -> tuple[Patch,tuple[int,...],bool,MaterialUse]:
    """Choose a mixed-material fill in one engine call: Adaptive, or Density at `factor`.

    The engine fits each material domain and the whole disk, then ranks the combinations.
    """
    stage = 'planning material regions' if factor is None else 'planning material density'
    with geometry.native_call(stage,retry=True,
            reflection=lambda _:source_symmetry_refusal()):
        built,materials,limited,(levels,replaced,first) = owned.material_contest(
            labels,masks,maps,selected,status.seam_axes,relax,joint_relax,max(1,status.coarse_spacing),
            status.coarse_auto,status.guided_search,
            None if factor is None else (factor,status.density_search_target(factor),scan),
            remaining_seconds(deadline),allow_tris)
    layout,slots,used = Patch.from_owned(len(ring),built),tuple(materials),(tuple(levels),replaced,first)
    return layout,slots,limited,used


def joined(data: MeshData, ring: tuple[int,...], faces: list[int], labels: list[int],
           rebuild: Rebuild, deadline: float | None,
           *, whole: Callable[[float | None],Patch] | None, allow_tris: bool, masks: tuple[int,...], maps: tuple[tuple[int,Integers],...], density: float | None, scan: int, relax: bool,
           axes: tuple[int,...], require_all: bool = False, publish_fill: bool = False) -> Joined:
    prepared = prepare(data,ring,faces,labels,rebuild,deadline,allow_tris,masks,maps,density,scan,
                       axes,require_all,publish_fill)
    source_layout = prepared.source
    provenance = prepared.choices.copy()
    fitted_layouts = prepared.fitted.copy()
    crossing_limited = prepared.limited
    if whole is not None:
        now = monotonic()
        stop = None if deadline is None else now+max(0.,deadline-now)*.5
        try:
            fitted = material_crossings.candidate(source_layout,whole(stop),stop)
            if fitted is not None:
                fitted_layouts.add(fitted)
        except geometry.CalculationLimit:
            crossing_limited = True
        except geometry.CircleRetry:
            pass
    return rank(data,ring,faces,deadline,allow_tris,masks,density,scan,relax,
                prepared,provenance,fitted_layouts,crossing_limited,publish_fill)


def repairs(alternatives: list[set[int]], failed_parts: list[int]) -> list[set[int]]:
    """Every failed family, then with each of six sound families alone and in pairs."""
    engine = current_engine() if using_native() else None
    if engine is not None:
        return [set(choice) for choice in engine.material_repairs(
            [sorted(group) for group in alternatives],failed_parts)]
    must: set[int] = set()
    optional: list[set[int]] = []
    for group in alternatives:
        if group.isdisjoint(failed_parts):
            optional.append(group)
        else:
            must.update(group)
    choices = [must]
    for i,group in enumerate(optional[:6]):
        single = must|group
        choices.append(single)
        choices.extend(single|other for other in optional[:i])
    return choices


def prepare(data: MeshData, ring: tuple[int,...], faces: list[int], labels: list[int],
            rebuild: Rebuild, deadline: float | None,
            allow_tris: bool, masks: tuple[int,...], maps: tuple[tuple[int,Integers],...],
            density: float | None, scan: int, axes: tuple[int,...], require_all: bool = False,
            publish_fill: bool = False) -> Prepared:
    rows = [integer_list(data.corners(f)) for f in faces]
    def point(v: int) -> Point:
        p = data.source.positions
        return p.item(v,0),p.item(v,1),p.item(v,2)
    pieces: list[tuple[Part,Part,int]] = []
    engine = current_engine() if using_native() else None
    copies: dict[tuple[int,frozenset[int]],tuple[int,Part]] = {}
    source_faces: list[int] = []
    families: dict[int,set[int]] = defaultdict(set)
    odd_border: tuple[int,int] | None = None
    built_any = False
    failed_rows: set[int] = set()
    failed_parts: list[int] = []
    permitted = (3,4) if allow_tris else (4,)
    failed_rows.update(i for i,face in enumerate(rows) if len(face) not in permitted)
    offsets = np.cumsum([0,*(len(f) for f in rows)],dtype=np.int32)
    corners = data.source.positions[[v for f in rows for v in f]]
    failed_rows.update(batch_face_checks.failures(corners,offsets,deadline))
    for members,border in domains(rows,labels,deadline):
        if not failed_rows.isdisjoint(members):
            failed_parts.append(len(pieces))
        vertices = tuple(dict.fromkeys(v for i in members for v in rows[i]))
        ids = {v:i for i,v in enumerate(vertices)}
        old = Patch(len(vertices),tuple(map(point,vertices)),
                    tuple(tuple(ids[v] for v in rows[i]) for i in members))
        original = vertices,old
        proposal = original
        family = len(pieces)
        slot = labels[members[0]]
        member_faces = {faces[i] for i in members}
        multiring = False
        if not border and density is not None and density>1. and not scan and all(
                len(rows[i]) in permitted for i in members):
            facts = batch_boundary.Facts.capture(data,member_faces)
            rings,branches = batch_boundary.trace_rings(data,facts.boundary)
            if (not branches and len(rings)>1
                    and len(facts.vertices)+len(member_faces)+len(rings)-2==len(facts.edges)
                    and all(sum(f in member_faces for f in integer_list(data.edge_faces.at(e)))<=2
                            for e in facts.edges)):
                border = [v for rim in rings for v in rim]
                multiring = True
        if not multiring and odd_border is None and len(border)%2:
            odd_border = slot,len(border)
        key = slot,frozenset(border)
        if border and key in copies:
            family,proposal = copies[key]
        elif len(border)>=3:
            images: dict[int,tuple[int,...]] = {}
            for mask in masks:
                reflected_border = tuple(border)
                for axis,mapping in maps:
                    if mask & (1<<axis):
                        reflected_border = tuple(mapping.item(v) for v in reflected_border)
                images[mask] = reflected_border
            fixed = tuple(mask for mask,image in images.items() if frozenset(image)==key[1])
            try:
                built = rebuild(tuple(border),member_faces,fixed,multiring)
            except geometry.CircleRetry:
                if require_all:
                    raise
                pass  # Other material domains may still admit a useful replacement.
            else:
                proposal = tuple(border),built
                built_any = True
                for mask,mirrored in images.items():
                    if mask in fixed:
                        continue
                    if engine is not None:
                        points,polys = engine.material_reflect(built.points,built.faces,mask)
                        image = Patch.from_geometry(len(border),points,polys)
                    else:
                        pts = [tuple(-x if mask & (1<<a) else x for a,x in enumerate(p)) for p in built.points]
                        winding = [tuple(reversed(f)) if mask.bit_count()%2 else f for f in built.faces]
                        image = Patch.from_geometry(len(border),pts,winding)
                    copies[slot,frozenset(mirrored)] = family,(tuple(mirrored),image)
        elif require_all:
            raise geometry.CircleRetry(f"Material slot {slot} has no single closed rim for Inset.")
        source_faces.append(faces[members[0]])
        families[family].add(len(pieces))
        pieces.append((original,proposal,slot))
    def assemble(use: set[int]) -> Layout:
        ids = {v:i for i,v in enumerate(ring)}
        points = list(map(point,ring))
        polygons: list[tuple[int,...]] = []
        slots: list[int] = []
        for i,(original,proposal,slot) in enumerate(pieces):
            boundary,patch = proposal if i in use else original
            local: list[int] = []
            for j,p in enumerate(patch.points):
                if j<len(boundary):
                    key = boundary[j]
                    if key not in ids:
                        ids[key] = len(points)
                        points.append(point(key))
                    local.append(ids[key])
                else:
                    local.append(len(points))
                    points.append(p)
            polygons.extend(tuple(local[v] for v in f) for f in patch.faces)
            slots.extend([slot]*len(patch.faces))
        return tuple(points),tuple(polygons),tuple(slots)
    all_parts = set(range(len(pieces)))
    if require_all:
        return Prepared(assemble(set()),{assemble(all_parts):tuple(source_faces)},set(),odd_border,False,built_any)
    alternatives = list(families.values())
    choices: list[set[int]]
    if engine is not None:
        choices = [set(choice) for choice in engine.material_choices(
            [sorted(group) for group in alternatives],failed_parts,len(pieces),bool(scan),density is not None)]
    else:
        choices = [set(),all_parts,*(alternatives if scan else alternatives[:6])]
        if failed_parts:
            choices = [set(),*repairs(alternatives,failed_parts),all_parts]
        if density is not None and 2<len(alternatives)<=6:
            choices.extend(all_parts-family for family in alternatives)
    # Compare the useful refinements together without optional fits whose count
    # moves away from the request. Required repairs still travel with their family.
    if density is not None and density!=1. and not scan:
        required=set(failed_parts)
        changes=[len(proposal[1].faces)-len(original[1].faces) for original,proposal,_ in pieces]
        directional=set[int]().union(*(family for family in alternatives
            if not family.isdisjoint(required) or sum(changes[i] for i in family)*(density-1.)>0.))
        if directional not in choices:
            choices.append(directional)
    if engine is not None:
        border_keys = set(ring).union(*(part[0] for original,proposal,_ in pieces for part in (original,proposal)))
        assembled = engine.material_assemble(list(ring),{v:point(v) for v in border_keys},
            [((o[0],o[1].points,o[1].faces),(p[0],p[1].points,p[1].faces),slot) for o,p,slot in pieces],
            [sorted(choice) for choice in choices])
        layouts: list[Layout] = [(tuple((p[0],p[1],p[2]) for p in pts),tuple(tuple(f) for f in polys),tuple(slots))
                                 for pts,polys,slots in assembled]
    else:
        layouts = [assemble(choice) for choice in choices]
    provenance: dict[Layout,tuple[int,...]] = {}
    for choice,layout in zip(choices,layouts,strict=True):
        used = tuple(source_faces[i] for i in families if i in choice
                     and (not publish_fill or pieces[i][0] is not pieces[i][1]))
        if (publish_fill and used and not provenance.get(layout)) or layout not in provenance:
            provenance[layout] = used
    source_layout = next(iter(provenance))  # The empty choice retains all source faces.
    fitted_layouts: set[Layout] = set()
    crossing_limited = False
    if density is not None:
        now = monotonic()
        stop = None if deadline is None else now+max(0.,deadline-now)*.25
        try:
            members = set(faces)
            rows,crossing_limited = material_strips.crossing_rows(
                source_layout,masks,axes,density*len(faces),stop)
            fitted_layouts.update(rows)
            strips,stopped = material_strips.candidates(
                source_layout,len(ring),masks,density*len(faces),stop,
                join_boundary=lambda layout,slots,mirrors,until: source_repair.join_material(
                    data,ring,members,layout,slots,masks,mirrors,until))
            fitted_layouts.update(strips)
            crossing_limited |= stopped
        except geometry.CalculationLimit:
            crossing_limited = True
        except geometry.CircleRetry:
            pass  # Strip layouts are extra candidates; the domain fills still compete.
    return Prepared(source_layout,provenance,fitted_layouts,odd_border,crossing_limited,built_any)


def rank(data: MeshData, ring: tuple[int,...], faces: list[int], deadline: float | None,
         allow_tris: bool, masks: tuple[int,...], density: float | None, scan: int, relax: bool,
         prepared: Prepared, provenance: dict[Layout,tuple[int,...]], fitted_layouts: set[Layout],
         crossing_limited: bool, publish_fill: bool = False) -> Joined:
    source_layout,odd_border = prepared.source,prepared.odd_border
    permitted = (3,4) if allow_tris else (4,)
    def point(v: int) -> Point:
        p = data.source.positions
        return p.item(v,0),p.item(v,1),p.item(v,2)
    for alternative in sorted(fitted_layouts):
        provenance[alternative] = (-1,)
    guide = (source_layout[0],source_layout[1]) if relax else None
    if (list(provenance) == [source_layout] and not fitted_layouts and not provenance[source_layout]
            and not prepared.built):
        # An odd material border without Allow Tris is a proof, not a planner defect.
        if not allow_tris and odd_border is not None:
            slot,count = odd_border
            raise geometry.CircleRetry(f'Material slot {slot} has a region with {count} boundary edges. '
                + 'An all-quad fill needs an even boundary count. Enable Allow Tris to permit triangles.')
        raise geometry.CircleRetry('The 3D planner could not fit the material regions. Please report this as a bug.')
    layouts = [layout for layout in provenance if (not publish_fill or provenance[layout])
               and all(len(f) in permitted for f in layout[1])]
    if not layouts:
        if not allow_tris and odd_border is not None:
            slot,count = odd_border
            raise geometry.CircleRetry(f'Material slot {slot} has a region with {count} boundary edges. '
                + 'An all-quad fill needs an even boundary count. Enable Allow Tris to permit triangles.')
        raise geometry.CircleRetry('No fill preserved the material curves with the permitted face types.')
    engine = current_engine() if using_native() else None
    def symmetry_refusal(_: ValueError) -> geometry.CircleRetry:
        if source_layout in layouts or not invariant(Patch(len(ring),source_layout[0],source_layout[1]),
                                                     masks,MIRROR_DISTANCE,deadline):
            return source_symmetry_refusal()
        return geometry.CircleRetry('No material-preserving fill matched the enabled mirror symmetry.')
    if masks and (engine is None or scan):
        source_tested = layouts[0] is source_layout
        layouts = [layout for layout in layouts if invariant(
            Patch(len(ring),layout[0],layout[1]),masks,MIRROR_DISTANCE,deadline)]
        if not layouts:
            if source_tested or not invariant(Patch(len(ring),source_layout[0],source_layout[1]),
                                              masks,MIRROR_DISTANCE,deadline):
                raise source_symmetry_refusal()
            raise geometry.CircleRetry('No material-preserving fill matched the enabled mirror symmetry.')
    if density is not None:
        if scan:
            layouts = [layout for layout in layouts if density_policy.distance(
                len(layout[1])/len(faces),density,scan) is not None]
            if not layouts:
                raise density_inset.no_fit(scan)
    target_count = None if density is None else density*len(faces)
    context = data.native_regions(deadline) if engine is not None else None
    if engine is not None and context is not None:
        with geometry.native_call('fitting shared material boundaries',retry=True,reflection=symmetry_refusal):
            around,fan,exits = context.material_outside(list(ring),faces,remaining_seconds(deadline))
            chosen,coords,limited = engine.material_layout(len(ring),layouts,(around,tuple(tuple(f) for f in fan),exits),
                remaining_seconds(deadline),masks,MIRROR_DISTANCE,target_count,guide,
                tuple(i for i,layout in enumerate(layouts) if layout in fitted_layouts))
        _,polys,materials = layouts[chosen]
        return Patch.from_geometry(len(ring),coords,polys),materials,provenance[layouts[chosen]],limited or crossing_limited
    # Rank with the true exterior fan; only negative indices belong to exterior vertices.
    data.index()
    ids = {v:i for i,v in enumerate(ring)}
    old_faces = set(faces)
    exterior = sorted({f for v in ring for f in integer_list(data.vertex_faces.at(v))}-old_faces)
    beyond: dict[int,Point] = {}
    outside_faces: list[tuple[int,...]] = []
    ports: set[tuple[int,int]] = set()
    border_edges = {frozenset(pair) for pair in pairwise(ring+ring[:1])}
    for f in exterior:
        poly = integer_list(data.corners(f))
        for v in poly:
            if v not in ids:
                ids[v] = -v-1
                beyond[-v-1] = point(v)
        outside_faces.append(tuple(ids[v] for v in poly))
        for a,b in pairwise(poly+poly[:1]):
            if frozenset((a,b)) not in border_edges:
                if ids[a]>=0:
                    ports.add((ids[a],ids[b]))
                if ids[b]>=0:
                    ports.add((ids[b],ids[a]))
    if engine is not None:
        with geometry.native_call('fitting shared material boundaries',retry=True,reflection=symmetry_refusal):
            chosen,coords,limited = engine.material_layout(len(ring),layouts,(beyond,tuple(outside_faces),
                                                    sorted(ports)),remaining_seconds(deadline),masks,MIRROR_DISTANCE,target_count,guide,
                                                    tuple(i for i,layout in enumerate(layouts) if layout in fitted_layouts))
        _,polys,materials = layouts[chosen]
        return Patch.from_geometry(len(ring),coords,polys),materials,provenance[layouts[chosen]],limited or crossing_limited
    outside = Outside(beyond,tuple(outside_faces),tuple(Port(a,b) for a,b in sorted(ports)))
    def cost(layout: Layout) -> tuple[float,...]:
        geometry.check_deadline(deadline,'ranking material fills')
        patch = Patch(len(ring),layout[0],layout[1])
        return quad_search.layout_rank(quad_search.shape(patch),evaluate(patch,outside))
    validation_start = monotonic()
    def valid_patch(patch: Patch) -> bool:
        corners = np.asarray([patch.points[v] for f in patch.faces for v in f],dtype=np.float32)
        offsets = np.cumsum([0,*(len(f) for f in patch.faces)],dtype=np.int32)
        return (not batch_face_checks.failures(corners,offsets,deadline)
                and triangles_clear(patch,deadline)
                and source_repair.layout_clear(data,ring,old_faces,patch,deadline))
    selected: Layout | None = None
    best_rank: tuple[float,tuple[float,...]] | None = None
    longest_trial = 0.
    ranking_limited = False
    # The engine receives only the fitted layouts that survived the screens above.
    fitted_offered = any(layout in fitted_layouts for layout in layouts)
    def count_error(layout: Layout) -> float:
        if target_count is None:
            return 0.
        error = abs(target_count-len(layout[1]))
        return 0. if fitted_offered and error<=.01*target_count else error
    # Nearest counts first, as the engine ranks: a deadline then cuts off the same layouts.
    for layout in sorted(layouts,key=count_error):
        error = count_error(layout)
        if best_rank is not None and error>best_rank[0]:
            break
        started = monotonic()
        if selected is not None and deadline is not None and deadline-started<3*longest_trial:
            ranking_limited = True
            break
        try:
            patch = Patch(len(ring),layout[0],layout[1])
            joined = source_repair.join_material(data,ring,old_faces,patch,layout[2],masks,None,deadline)
            if joined is None:
                continue
            candidate = joined.points,joined.faces,layout[2]
            rank = (error,cost(candidate))
            if (best_rank is None or rank<best_rank) and valid_patch(joined):
                provenance[candidate] = provenance[layout]
                if layout in fitted_layouts:
                    fitted_layouts.add(candidate)
                selected,best_rank = candidate,rank
        except geometry.CalculationLimit:
            if selected is None:
                raise
            ranking_limited = True
            break
        except geometry.CircleRetry:
            continue  # One alternative that cannot be scored leaves the others competing.
        longest_trial = max(longest_trial,monotonic()-started)
    if selected is None:
        # A fill that follows intersecting source faces inherits the intersections.
        source_repair.report_crossings(data,frozenset(old_faces),
            'Topopatch could not fit the requested surface.',deadline)
        raise geometry.CircleRetry('No joined material fill passed the intersection checks.')
    points,polygons,materials = selected
    base = Patch(len(ring),points,polygons)
    if ranking_limited:
        return base,materials,provenance[selected],True
    seam_moves = selected not in fitted_layouts
    if not seam_moves and guide is None:
        return base,materials,provenance[selected],crossing_limited
    if deadline is not None:
        now = monotonic()
        deadline -= min(2*(now-validation_start),max(0.,deadline-now)*.5)
    try:
        maps_found = reflection_maps(base,masks,MIRROR_DISTANCE,deadline)
        # The reference backend scores regular seam moves on the complete patch.
        owners: dict[tuple[int,int],list[int]] = defaultdict(list)
        incident: dict[int,list[int]] = defaultdict(list)
        for i,poly in enumerate(polygons):
            geometry.check_deadline(deadline,'finding material seams')
            for a,b in pairwise(poly+poly[:1]):
                owners[min(a,b),max(a,b)].append(materials[i])
                incident[a].append(i)
        seam: dict[int,list[int]] = defaultdict(list)
        for (a,b),slots in owners.items():
            geometry.check_deadline(deadline,'finding material seams')
            if len(slots)==2 and slots[0]!=slots[1]:
                seam[a].append(b)
                seam[b].append(a)
    except geometry.CalculationLimit:
        return base,materials,provenance[selected],True
    assert maps_found is not None
    def offset(a: Point,b: Point) -> Point:
        return a[0]-b[0],a[1]-b[1],a[2]-b[2]
    def length(a: Point) -> float:
        return sqrt(a[0]*a[0]+a[1]*a[1]+a[2]*a[2])
    def span(a: int,b: int) -> float:
        return length(offset(points[a],points[b]))
    def turn(coords: Sequence[Point],face: tuple[int,...],k: int) -> Point:
        c = coords[face[k]]
        a,b = offset(coords[face[(k+1)%len(face)]],c),offset(coords[face[k-1]],c)
        return a[1]*b[2]-a[2]*b[1],a[2]*b[0]-a[0]*b[2],a[0]*b[1]-a[1]*b[0]
    def corners_kept(face: tuple[int,...],trial: list[Point]) -> bool:
        """Every corner of the face still turns the way it did before the move."""
        for k in range(len(face)):
            old,new = turn(points,face,k),turn(trial,face,k)
            if old[0]*new[0]+old[1]*new[1]+old[2]*new[2]<=0:
                return False
        return True
    assert best_rank is not None
    best = best_rank[1]
    result = base
    try:
        arcs: list[tuple[float,Point,int,list[int]]] = []
        for v,neighbors in seam.items() if seam_moves else ():
            geometry.check_deadline(deadline,'comparing material seam spacing')
            if (v<len(ring) or len(neighbors)!=2 or len(incident[v])!=4
                    or any((points[m[v]],m[v])<(points[v],v) for m in maps_found)):
                continue
            ends = sorted(neighbors,key=lambda k:(points[k],k))
            left,right = (span(v,k) for k in ends)
            arcs.append((-abs(left-right)/max(left+right,1e-15),points[v],v,ends))
        arcs.sort()
        # `material_layout.rs` runs this same search: seam moves in both orders of
        # imbalance, keeping two partial placements, with at most 48 trials per order.
        base_cost = best
        for backward in (False,True) if arcs else ():
            beam: list[tuple[tuple[float,...],list[Point]]] = [(base_cost,list(points))]
            attempts = 0
            for step in range(len(arcs)):
                geometry.check_deadline(deadline,'comparing material seam spacing')
                _,_,v,ends = arcs[-1-step if backward else step]
                choices = list(beam)
                for _,current in beam:
                    for target in ends:
                        if attempts>=48:
                            break
                        pairs = [(v,target),*((m[v],m[target]) for m in maps_found)]
                        orbit = dict(pairs)
                        if any(orbit[i]!=j for i,j in pairs):
                            continue
                        fraction = .25
                        for i in sorted(orbit):
                            j,ns = orbit[i],seam.get(i)
                            if (ns is None or i<len(ring) or len(ns)!=2 or j not in ns or len(incident[i])!=4
                                    or any(n in orbit or current[n]!=points[n] for n in ns)):
                                break
                            other = ns[1] if ns[0]==j else ns[0]
                            back,ahead = span(i,other),span(i,j)
                            if min(back,ahead)<=1e-15:
                                break
                            # Match the old corner to the new chord at its proportional arc
                            # length. Linear interpolation bounds both subsegments.
                            forward,prior = offset(points[j],points[i]),offset(points[i],points[other])
                            kink = length((forward[0]/ahead-prior[0]/back,forward[1]/ahead-prior[1]/back,
                                           forward[2]/ahead-prior[2]/back))
                            if kink>0:
                                fraction = min(fraction,.01*(back+ahead)/(ahead*kink))
                        else:
                            trial = list(current)
                            for i,j in orbit.items():
                                a,b = points[i],points[j]
                                trial[i] = (a[0]+fraction*(b[0]-a[0]),a[1]+fraction*(b[1]-a[1]),
                                            a[2]+fraction*(b[2]-a[2]))
                            attempts += 1
                            if not all(corners_kept(polygons[f],trial) for i in orbit for f in incident[i]):
                                continue
                            value = cost((tuple(trial),polygons,materials))
                            if sum(rank<=value for rank,_ in choices)>=2:
                                continue
                            trial_patch = Patch(len(ring),tuple(trial),polygons)
                            if not valid_patch(trial_patch):
                                continue
                            if value<best:
                                best,result = value,trial_patch
                            choices.append((value,trial))
                choices.sort(key=lambda choice:choice[0])
                beam = choices[:2]
                if attempts>=48:
                    break
        if guide is not None:
            base = result
            groups: dict[int,set[int]] = defaultdict(set)
            for poly,slot in zip(polygons,materials,strict=True):
                geometry.check_deadline(deadline,'preparing material surface relaxation')
                groups[slot].update(i for i in poly if i>=len(ring) and i not in seam)
            for corners_only in (True,False):
                try:
                    relaxed = physical_relax.smooth(base,masks,deadline,tuple(seam),
                                                    source_surface=guide,corners_only=corners_only)
                except geometry.CircleRetry:
                    continue
                for slot in sorted(groups):
                    pts = tuple(relaxed.points[i] if i in groups[slot] else p
                                for i,p in enumerate(result.points))
                    trial_patch = Patch(len(ring),pts,polygons)
                    value = cost((pts,polygons,materials))
                    if value<best and valid_patch(trial_patch):
                        best,result = value,trial_patch
    except geometry.CalculationLimit:
        return result,materials,provenance[selected],True
    return result,materials,provenance[selected],crossing_limited
