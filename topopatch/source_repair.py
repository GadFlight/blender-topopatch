# SPDX-License-Identifier: CC0-1.0
"""Smooth a crossed source patch and validate the adjoining mesh before publication."""
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass
from heapq import heappop, heappush
from itertools import pairwise
from math import sqrt
from typing import Literal
import numpy as np
from mathutils import Vector
from mathutils.geometry import normal as polygon_normal
from .adaptive_topology import Beyond, FlowVertex, Outside, Patch, Point, Port
from .batch_arrays import Floats,FloatVector,Integers,integer_list
from .batch_data import FlowEdge, MeshData, replaced_with
from .flow_returns import returned
from . import batch_boundary, batch_face_checks, batch_patch
from .crossings import layout, neighbor_rows
from .candidate_symmetry import invariant, reflection_maps, reversed_winding
from .geometry_core import CircleRetry, PatchProblem, check_deadline
from .patch_intersections import Contact, triangles_clear
from .surface import covers, surface_area, triangle_source
from .symmetry import MIRROR_DISTANCE


def source_point(data: MeshData, v: int) -> Point:
    p = data.source.positions
    return p.item(v,0),p.item(v,1),p.item(v,2)


def outside(data: MeshData, ring: tuple[int,...], faces: set[int] | frozenset[int],
            deadline: float | None, rings: Sequence[Sequence[int]] | None = None) -> Outside:
    """The fan of retained faces around the rim (native `material_source::outside_rings`).

    Faces replaced together with these (`replacing_together`) are not retained either: their
    old edges say nothing about the fill to make. A band's rim concatenates its `rings`; each
    ring closes on itself."""
    data.index()
    ids = {v:i for i,v in enumerate(ring)}
    exterior = sorted({f for v in ring for f in integer_list(data.vertex_faces.at(v))}
                      -replaced_with(data,faces))
    local: dict[int,FlowVertex] = dict(ids)
    outside_faces: list[tuple[FlowVertex,...]] = []
    ports: set[tuple[int,int]] = set()
    border_edges = {frozenset(pair) for r in ((ring,) if rings is None else rings)
                    for pair in pairwise((*r,r[0]))}
    for f in exterior:
        check_deadline(deadline,'capturing the surroundings')
        poly = integer_list(data.corners(f))
        for v in poly:
            if v not in local:
                local[v] = Beyond(source_point(data,v))
        outside_faces.append(tuple(local[v] for v in poly))
        for a,b in pairwise(poly+poly[:1]):
            if frozenset((a,b)) not in border_edges:
                if a in ids:
                    ports.add((a,b))
                if b in ids:
                    ports.add((b,a))
    # By rim vertex, then vertices beyond the fill by source row, then rim vertices.
    ordered = sorted(ports,key=lambda port: (ids[port[0]],port[1] in ids,ids.get(port[1],port[1])))
    # The order around the border that tells a screw thread needs a single border.
    edges = [FlowEdge(a,b) for a,b in ordered] if rings is None or len(rings)==1 else []
    found = returned(data,frozenset(ring),faces,edges)
    numbers = {edge:i for i,edge in enumerate(edges)}
    return Outside(tuple(outside_faces),tuple(Port(ids[a],local[b]) for a,b in ordered),
                   tuple(numbers.get(found[edge]) if edge in found else None for edge in edges))


@dataclass(frozen=True,slots=True)
class FaceIndices:
    """Faces as one flat corner array and the offset where each face starts."""
    corners: Integers
    offsets: Integers


def face_indices(faces: list[tuple[int,...]]) -> FaceIndices:
    corners=np.asarray([v for face in faces for v in face],dtype=np.int32)
    offsets=np.asarray([0,*np.cumsum([len(face) for face in faces])],dtype=np.int32)
    return FaceIndices(corners,offsets)


def report_crossings(data: MeshData,members: set[int] | frozenset[int],action: str,
                     deadline: float | None) -> None:
    """Refuse with the selected faces that already intersect in the input, when any do. A crossing
    that shaping the patch made is not one of these.

    Python Code Only; the Rust helper returns the same evidence with its refusal
    (`contacts::crossing_evidence`).
    """
    data=unshaped(data)
    faces=[integer_list(data.corners(f)) for f in sorted(members)]
    vertices=sorted({v for face in faces for v in face})
    indices={v:i for i,v in enumerate(vertices)}
    layout=Patch(0,tuple((p.x,p.y,p.z) for p in map(data.point,vertices)),
                 tuple(tuple(indices[v] for v in face) for face in faces))
    found=set[int]()
    def record(a: int,b: int) -> None:
        found.update(faces[a],faces[b])
    _=triangles_clear(layout,deadline,record)
    if found:
        message=('Faces in the selected patch already intersect. Show Problem Vertices highlights '
                 + 'their corners. Enable Repair Intersections to let Topopatch adjust the starting surface.')
    else:
        contacts=exterior_contacts(data,set(members),deadline)
        if not contacts:
            return
        found={v for pair in contacts for face in (pair.inside,pair.outside) for v in integer_list(data.corners(face))}
        message=(f'Selected faces already intersect unselected faces ({len(contacts)} face pairs). '
                 + 'Show Problem Vertices highlights the corners involved. Enable Repair Intersections '
                 + 'to let Topopatch adjust the starting surface.')
    raise PatchProblem(' '.join(filter(None,(action,message))),found)


def adjacent(data: MeshData,vertex: int) -> Iterable[int]:
    for edge in integer_list(data.vertex_edges.at(vertex)):
        a,b = batch_boundary.ends(data,edge)
        yield b if vertex==a else a


# The most faces beyond the members that following a crossing examines
# (native `region_untangle::FOLLOWED_FACES`).
FOLLOWED_FACES=1024


# The vertices a repair may move: only those inside the patch, which every repair may, or those
# around it too, which Repair Intersections permits (native `region_untangle::Reach`).
type Reach = Literal['INSIDE','AROUND']


def inside_vertices(data: MeshData,members: Iterable[int]) -> set[int]:
    """The vertices with a member on both sides of every edge, so moving them leaves the border
    and the faces around the patch as they are."""
    faces=set(members)
    def enclosed(edge: int) -> bool:
        linked=integer_list(data.edge_faces.at(edge))
        return len(linked)==2 and faces.issuperset(linked)
    return {v for v in {v for f in faces for v in integer_list(data.corners(f))}
            if all(enclosed(e) for e in integer_list(data.vertex_edges.at(v)))}


def crossed_vertices(data: MeshData,members: list[int],deadline: float | None,
                     reach: Reach = 'AROUND') -> set[int]:
    """The corners of invalid `members` and of every face pair in a crossing that reaches them.

    A crossing line is followed past the members to its end, because a repair that moves only
    part of it leaves the rest crossing beside it. When it does not end within `FOLLOWED_FACES`,
    only the pairs that reach the members are returned (native `region_untangle::crossed_vertices`).
    With `INSIDE` only pairs of members count."""
    original=data.source.positions
    hidden=data.source.flags['.hide_poly']
    polygons=[tuple(integer_list(data.corners(f))) for f in members]
    indexed=face_indices(polygons)
    crossed={v for face in batch_face_checks.failures(original[indexed.corners],indexed.offsets,deadline)
             for v in polygons[face]}
    active=members
    examined=set(members)
    reaching: set[int] | None=None
    while active:
        faces=[tuple(integer_list(data.corners(f))) for f in active]
        candidates=neighbors(data,original,faces,set(active)) if reach=='AROUND' else faces
        found=set[int]()
        def record(a: int,b: int,candidates: list[tuple[int,...]]=candidates,found: set[int]=found) -> None:
            found.update(candidates[a],candidates[b])
        _=triangles_clear(layout(original,candidates),deadline,record,active_faces=len(faces))
        if reach=='INSIDE':
            return crossed|found
        active=sorted({f for v in found for f in integer_list(data.vertex_faces.at(v))
                       if f not in examined and not hidden.item(f)})
        examined.update(active)
        crossed|=found
        if reaching is None:
            reaching=crossed.copy()
        if len(examined)>len(members)+FOLLOWED_FACES:
            return reaching
    return crossed


def repair(data: MeshData,deadline: float | None,*,members: set[int] | None = None,
           reach: Reach = 'AROUND') -> dict[int,Vector]:
    """Move crossed and invalid faces apart: the moved vertices, checked against the mesh."""
    rows=(integer_list(np.flatnonzero(data.source.flags['.select_poly']).astype(np.int32))
          if members is None else sorted(members))
    if not rows:
        return {}
    data.index()
    original=data.source.positions
    crossed=crossed_vertices(data,rows,deadline,reach)
    if not crossed:
        return {}
    movable=inside_vertices(data,rows) if reach=='INSIDE' else None
    bands: list[list[set[int]]]=[]
    anchors: dict[int,FloatVector]={}
    unseen=crossed.copy()
    while unseen:
        start=min(unseen)
        unseen.remove(start)
        group={start}
        pending=[start]
        while pending:
            for u in adjacent(data,pending.pop()):
                if u in unseen:
                    unseen.remove(u)
                    group.add(u)
                    pending.append(u)
        median: FloatVector=np.asarray(np.median(original[sorted(group)],axis=0),dtype=np.float32)
        anchors.update(dict.fromkeys(group,median))
        rings=[group]
        for _ in range(5):
            check_deadline(deadline,'finding the repair neighborhood')
            expanded=rings[-1]|{u for v in rings[-1] for u in adjacent(data,v)
                                if movable is None or u in movable}
            if expanded==rings[-1]:
                break
            rings.append(expanded)
        bands.append(rings)
    # A Jacobi trial stays inside the bounds of the original incident faces and
    # its anchor medians. Overlapping bounds can interact and must search together.
    bounds: list[tuple[FloatVector,FloatVector]] = []
    for rings in bands:
        incident = {f for v in rings[-1] for f in integer_list(data.vertex_faces.at(v))}
        points = original[sorted(rings[-1] | {v for f in incident
                                              for v in integer_list(data.corners(f))})]
        bounds.append((np.asarray(np.min(points,axis=0),dtype=np.float32),
                       np.asarray(np.max(points,axis=0),dtype=np.float32)))
    pending = set(range(len(bands)))
    repairs: dict[int,Vector] = {}
    groups = 0
    while pending:
        seed = min(pending)
        pending.remove(seed)
        component = [seed]
        for i in component:
            check_deadline(deadline,'grouping intersecting repair neighborhoods')
            lo,hi = bounds[i]
            linked = [j for j in sorted(pending)
                      if np.all(lo<=bounds[j][1]) and np.all(bounds[j][0]<=hi)]
            pending.difference_update(linked)
            component.extend(linked)
        local = [bands[i] for i in sorted(component)]
        points = fit_bands(data,local,anchors,movable,deadline)
        if points is None:
            seeds = {v for rings in local for v in rings[0]}
            raise PatchProblem(
                'Topopatch could not move the affected faces into a usable shape. '
                + 'Show Problem Vertices marks their corners.',
                seeds)
        repairs.update(points)
        groups += 1
    if groups > 1 and not clear_repair(data,repairs,deadline):
        fitted = fit_bands(data,bands,anchors,movable,deadline)
        if fitted is not None:
            return fitted
        raise PatchProblem('The combined repair still intersects or collapses a face.',crossed)
    return repairs


# The most ring-width combinations one repair tries (native `REPAIR_COMBINATIONS`). Successful
# repairs in the test suite need at most 17, and an unbounded search can spend the whole
# deadline before fill search begins.
REPAIR_COMBINATIONS=256


def fit_bands(data: MeshData,bands: list[list[set[int]]],anchors: dict[int,FloatVector],
              movable: set[int] | None,deadline: float | None) -> dict[int,Vector] | None:
    def footprint(widths: tuple[int,...]) -> set[int]:
        return set[int]().union(*(rings[w] for rings,w in zip(bands,widths,strict=True)))
    zero=(0,)*len(bands)
    queue: list[tuple[int,tuple[int,...]]]=[(len(footprint(zero)),zero)]
    seen: set[tuple[int,...]]={zero}
    exhausted: set[int] = set()
    hidden_contact = None
    tried=0
    while queue and tried<REPAIR_COMBINATIONS:
        tried+=1
        check_deadline(deadline,'repairing intersecting source faces')
        _,widths=heappop(queue)
        moving=footprint(widths)
        if movable is not None:
            moving&=movable
        try:
            batch_boundary.require_visible(data,moving)
        except CircleRetry as error:
            # Widening this combination cannot remove the hidden contact.
            hidden_contact = error
            continue
        moving={v for v in moving
                if all(1<=len(data.edge_faces.at(e))<=2 for e in integer_list(data.vertex_edges.at(v)))}
        if moving:
            fitted=fit_neighborhood(data,moving,anchors,deadline)
            if fitted is not None:
                return fitted
        for i,w in enumerate(widths):
            rings = bands[i]
            if w+1==len(rings) and i not in exhausted:
                last = rings[w]
                frontier = last - rings[w-1] if w else last
                outer = last.copy()
                for vertex in frontier:
                    check_deadline(deadline,'finding the repair neighborhood')
                    outer.update(u for u in adjacent(data,vertex) if movable is None or u in movable)
                if outer==last:
                    exhausted.add(i)
                else:
                    rings.append(outer)
            if w+1<len(bands[i]):
                expanded=widths[:i]+(w+1,)+widths[i+1:]
                if expanded not in seen:
                    seen.add(expanded)
                    heappush(queue,(len(footprint(expanded)),expanded))
    if hidden_contact is not None:
        raise hidden_contact
    return None


def fit_neighborhood(data: MeshData,moving: set[int],anchors: dict[int,FloatVector],
                     deadline: float | None) -> dict[int,Vector] | None:
    original=data.source.positions
    affected={f for v in moving for f in integer_list(data.vertex_faces.at(v))}
    faces=[tuple(integer_list(data.corners(f))) for f in sorted(affected)]
    indexed=face_indices(faces)
    corners,offsets=indexed.corners,indexed.offsets
    ids=np.asarray(sorted(moving),dtype=np.int32)
    edges=np.asarray([(i,u) for i,v in enumerate(sorted(moving)) for e in integer_list(data.vertex_edges.at(v))
                      for u in batch_boundary.ends(data,e) if u!=v],dtype=np.int32)
    if not len(edges):
        return None
    a: Integers=edges[:,0]
    b: Integers=edges[:,1]
    counts=np.bincount(a,minlength=len(ids))[:,None]
    winner=None
    least=float('inf')
    for weight in (.25,0.):
        points=original.copy()
        for v in moving.intersection(anchors):
            points[v]+=weight*(anchors[v]-original[v])
        for step in range(1,65):
            check_deadline(deadline,'repairing intersecting source faces')
            sums=np.zeros((len(ids),3),dtype=np.float32)
            np.add.at(sums,a,points[b])
            points[ids]=(points[ids]+sums/counts)*.5
            if step%4 or batch_face_checks.failures(points[corners],offsets,deadline) or not triangles_clear(layout(points,faces),deadline):
                continue
            if clear_nearby(data,points,faces,affected,deadline):
                peak=max(sum((points.item(v,k)-original.item(v,k))**2 for k in range(3)) for v in moving)
                if peak<least:
                    least=peak
                    winner={v:Vector((points.item(v,0),points.item(v,1),points.item(v,2))) for v in moving
                            if any(points.item(v,k)!=original.item(v,k) for k in range(3))}
                break
    return winner


def neighbors(data: MeshData,points: Floats,faces: list[tuple[int,...]],affected: set[int]) -> list[tuple[int,...]]:
    return faces+[tuple(integer_list(data.corners(f)))
                  for f in neighbor_rows(data,points,faces,affected)]


@dataclass(frozen=True,order=True,slots=True)
class FacePair:
    """A generated (active) face and the retained face outside it that it touches
    (native `region_untangle::FacePair`)."""
    inside: int
    outside: int


type Contacts = dict[FacePair,Contact]

NO_CONTACT=Contact(0.,0.)


def worsened(before: Contacts, after: Contacts, map_row: Callable[[int],int] | None = None) -> set[int]:
    """Generated rows that increase crossing length or overlap area on a retained face."""
    return {pair.inside for pair in worsened_pairs(before,after,map_row)}


def worsened_pairs(before: Contacts, after: Contacts,
                   map_row: Callable[[int],int] | None = None) -> set[FacePair]:
    """Crossing pairs on retained faces whose contact increased."""
    def totals(contacts: Contacts, remap: Callable[[int],int] | None) -> dict[int,Contact]:
        result: dict[int,Contact]={}
        for pair,measure in sorted(contacts.items(),key=lambda item:item[0]):
            row=pair.outside if remap is None else remap(pair.outside)
            result[row]=result.get(row,NO_CONTACT)+measure
        return result
    old=totals(before,map_row)
    worse={row for row,measure in totals(after,None).items()
           if row not in old or exceeds(measure,old[row])}
    return {pair for pair in after if pair.outside in worse}


def source_contacts(data: MeshData,replaced: set[int],deadline: float | None) -> Contacts:
    """Where the faces to replace already touched the faces around them, before any shape was made."""
    return exterior_contacts(unshaped(data),replaced,deadline)


def copies_cross(source: MeshData,before: Sequence[Iterable[int]],result: MeshData,
                 after: Sequence[Iterable[int]],deadline: float | None) -> bool:
    """Whether replacing `before` with `after`, one group of faces per copy of a mirrored fill, makes
    the copies cross one another, or cross more than the faces they replace did in the input."""
    now = copy_contact(result,after,deadline)
    return now!=NO_CONTACT and exceeds(now,copy_contact(unshaped(source),before,deadline))


def copy_contact(data: MeshData,copies: Sequence[Iterable[int]],deadline: float | None) -> Contact:
    """How much faces of different copies cross."""
    total = NO_CONTACT
    rows = [(copy,f) for copy,faces in enumerate(copies) for f in faces]
    if len(copies)<2:
        return total
    def record(a: int,b: int,measure: Contact) -> None:
        nonlocal total
        if rows[a][0]!=rows[b][0]:
            total += measure
    _ = triangles_clear(layout(data.source.positions,[tuple(integer_list(data.corners(f))) for _,f in rows]),
                        deadline,measured=record)
    return total


def exceeds(new: Contact,old: Contact) -> bool:
    """Whether `new` crosses or overlaps by more than rounding beyond `old`."""
    return new.length>old.length*(1.+1e-5) or new.area>old.area*(1.+1e-5)


def unshaped(data: MeshData) -> MeshData:
    """The input as it was before any shape was made."""
    return data if data.unmoved is None else data.positioned(data.unmoved)


def exterior_contacts(data: MeshData,active: set[int],deadline: float | None) -> Contacts:
    """Pairs of generated and retained faces, with transverse length and coplanar area."""
    rows = sorted(active)
    faces = [tuple(integer_list(data.corners(f))) for f in rows]
    return {FacePair(rows[pair.inside],pair.outside):measure for pair,measure in
            crossed_outside(data,data.source.positions,faces,active,deadline).items()}


def crossed_outside(data: MeshData,points: Floats,faces: list[tuple[int,...]],replaced: set[int],
                    deadline: float | None) -> Contacts:
    outside = neighbor_rows(data,points,faces,replaced_with(data,replaced))
    candidates = faces+[tuple(integer_list(data.corners(f))) for f in outside]
    crossed: Contacts = {}
    def record(a: int,b: int,measure: Contact) -> None:
        pair=FacePair(min(a,b),outside[max(a,b)-len(faces)])
        crossed[pair]=crossed.get(pair,NO_CONTACT)+measure
    _ = triangles_clear(layout(points,candidates),deadline,active_faces=len(faces),
                        exterior_only=True,measured=record)
    return crossed


def layout_clear(data: MeshData,ring: tuple[int,...],members: set[int],fitted: Patch,
                 deadline: float | None, baseline: Callable[[],Contacts] | None = None) -> bool:
    """Check the fixed-rim layout against the faces that will be kept."""
    return not layout_crossings(data,ring,members,fitted,deadline,baseline)


def layout_crossings(data: MeshData,ring: tuple[int,...],members: set[int],fitted: Patch,
                     deadline: float | None, baseline: Callable[[],Contacts] | None = None) -> set[int]:
    original = data.source.positions
    new = np.asarray(fitted.points[len(ring):],dtype=np.float32).reshape(-1,3)
    points: Floats = np.concatenate((original,new))
    rows = (*ring,*range(len(original),len(points)))
    faces = [tuple(rows[v] for v in f) for f in fitted.faces]
    crossed = crossed_outside(data,points,faces,members,deadline)
    if not crossed:
        return set()
    before = baseline() if baseline is not None else source_contacts(data,members,deadline)
    return worsened(before,crossed)


def join_material(data: MeshData,ring: tuple[int,...],members: set[int],fitted: Patch,
                  slots: tuple[int,...],masks: tuple[int,...],maps: tuple[tuple[int,...],...] | None,
                  deadline: float | None) -> Patch | None:
    """Repair crossed material cells together with their reflected partners."""
    contacts = material_contacts(data,ring,members,fitted,deadline)
    crossed = contacts.outside | {f for pair in contacts.inside for f in pair}
    if not crossed:
        return fitted
    if maps is None:
        maps = reflection_maps(fitted,masks,MIRROR_DISTANCE,deadline)
    if maps is None or len(maps)>1:
        return None
    mirror = maps[0] if maps else None
    relaxed = relax_crossing(data,ring,members,fitted,slots,masks,mirror,crossed,deadline)
    if relaxed is not None:
        return relaxed
    return rotate_joined_quads(data,ring,members,fitted,slots,mirror,crossed,deadline,
                              contacts=contacts)


@dataclass(frozen=True,slots=True)
class MaterialContacts:
    """Fill faces that worsen a crossing with retained faces, and crossing fill face pairs."""
    outside: set[int]
    inside: set[tuple[int,int]]


def material_contacts(data: MeshData,ring: tuple[int,...],members: set[int],layout: Patch,
                      deadline: float | None) -> MaterialContacts:
    outside = layout_crossings(data,ring,members,layout,deadline)
    inside: set[tuple[int,int]] = set()
    def record(a: int,b: int) -> None:
        inside.add((min(a,b),max(a,b)))
    _ = triangles_clear(layout,deadline,record)
    return MaterialContacts(outside,inside)


def rotate_joined_quads(data: MeshData,ring: tuple[int,...],members: set[int],fitted: Patch,
                        slots: tuple[int,...],mirror: tuple[int,...] | None,
                        crossed: set[int],deadline: float | None, *,
                        contacts: MaterialContacts | None=None) -> Patch | None:
    found = material_contacts(data,ring,members,fitted,deadline) if contacts is None else contacts
    outside,inside = found.outside,found.inside
    trial = fitted
    while outside or inside:
        def admit(layout: Patch) -> bool:
            nonlocal outside,inside
            # If no old internal contact disappears and there are no exterior
            # contacts, a rotation cannot improve this join. Check the affected
            # pairs before rebuilding intersection data for the entire patch.
            if not outside and inside:
                def persists(pair: tuple[int,int]) -> bool:
                    i,j=pair
                    cells=layout.faces[i],layout.faces[j]
                    if cells==(trial.faces[i],trial.faces[j]):
                        return True
                    return not triangles_clear(Patch(layout.boundary,layout.points,cells),deadline)
                if all(map(persists,inside)):
                    return False
            remaining = material_contacts(data,ring,members,layout,deadline)
            a,b = remaining.outside,remaining.inside
            if len(a)+len(b)>=len(outside)+len(inside) or not a<=outside or not b<=inside:
                return False
            outside,inside=a,b
            return True
        rotated = rotate_material(trial,slots,mirror,crossed,deadline,admit)
        if rotated is None:
            return None
        trial = rotated
        crossed = outside | {f for pair in inside for f in pair}
    return trial


def rotate_material(fitted: Patch,slots: tuple[int,...],mirror: tuple[int,...] | None,
                    crossed: set[int],deadline: float | None,admit: Callable[[Patch],bool]) -> Patch | None:
    """Try a shared-edge rotation within the eligible faces and their reflected partners."""
    owners: dict[frozenset[int], list[int]] = {}
    keys = {frozenset(face):i for i,face in enumerate(fitted.faces)} if mirror is not None else {}
    for i,face in enumerate(fitted.faces):
        check_deadline(deadline,'locating crossed material quads')
        for a,b in pairwise(face+face[:1]):
            owners.setdefault(frozenset((a,b)),[]).append(i)
    for i in sorted(crossed):
        face = fitted.faces[i]
        for j,(u,v) in enumerate(pairwise(face+face[:1])):
            check_deadline(deadline,'rejoining crossed material quads')
            linked = owners[frozenset((u,v))]
            if len(linked)!=2:
                continue
            other = linked[linked[0]==i]
            if (other<=i and other in crossed) or slots[i]!=slots[other]:
                continue
            for pair in batch_face_checks.quad_edge_rotations(face,fitted.faces[other],j):
                a,b = pair[0][0],pair[0][3]
                if frozenset((a,b)) in owners:
                    continue
                checked = batch_patch.checked(Patch(fitted.boundary,fitted.points,pair),None,deadline)
                if checked is None:
                    continue
                rows = list(fitted.faces)
                rows[i],rows[other] = checked.faces
                if mirror is not None:
                    p,q = (keys[frozenset(mirror[v] for v in fitted.faces[row])] for row in (i,other))
                    if (p in (i,other) or q in (i,other) or slots[p]!=slots[i] or slots[q]!=slots[i]
                            or frozenset((mirror[a],mirror[b])) in owners):
                        continue
                    reflected = tuple(tuple(mirror[v] for v in reversed_winding(f))
                                      for f in checked.faces)
                    test = batch_patch.checked(Patch(fitted.boundary,fitted.points,reflected),None,deadline)
                    if test is None or test.faces!=reflected:
                        continue
                    rows[p],rows[q] = reflected
                result = Patch(fitted.boundary,fitted.points,tuple(rows))
                if admit(result):
                    return result
    return None


def relax_crossing(data: MeshData,ring: tuple[int,...],members: set[int],fitted: Patch,
                            slots: tuple[int,...],masks: tuple[int,...],
                            mirror: tuple[int,...] | None,crossed: set[int],
                            deadline: float | None) -> Patch | None:
    seed = {v for f in crossed for v in fitted.faces[f] if v>=len(ring)}
    if mirror is not None:
        seed.update(mirror[v] for v in tuple(seed) if mirror[v]>=len(ring))
    materials: dict[int,set[int]] = {v:set() for v in seed}
    for face,slot in zip(fitted.faces,slots,strict=True):
        check_deadline(deadline,'locating generated vertices near a crossing')
        for v in face:
            if v in materials:
                materials[v].add(slot)
    def free(v: int) -> bool:
        return v in materials and len(materials[v])==1
    moving = {v for v in seed if free(v) and (mirror is None or free(mirror[v]))}
    if any(moving.isdisjoint(fitted.faces[f]) for f in crossed):
        return None
    points = [Vector(p) for p in fitted.points]
    touched = [face for face in fitted.faces if any(v in moving for v in face)]
    normals = [polygon_normal([points[v] for v in f]) for f in touched]
    direction = {v:Vector() for v in sorted(moving)}
    for f,n in zip(touched,normals,strict=True):
        for v in f:
            if v in direction:
                direction[v] += n
    for n in direction.values():
        n.normalize()
    corners = {f:integer_list(data.corners(f)) for f in members}
    guide = triangle_source(data,corners,sorted({v for f in corners.values() for v in f}))
    area = surface_area(guide)
    width = sqrt(area/len(fitted.faces))
    staged = points.copy()
    offsets = np.asarray([0,*np.cumsum([len(f) for f in touched])],dtype=np.int32)
    for fraction in (.0125,.025,.05,.1,.2,.4):
        for distance in (fraction*width,-fraction*width):
            check_deadline(deadline,'adjusting generated vertices near a crossing')
            for v,n in direction.items():
                staged[v] = points[v]+distance*n
            cells = [[staged[v] for v in face] for face in touched]
            if any(polygon_normal(cell).dot(n)<=0. for cell,n in zip(cells,normals,strict=True)):
                continue
            packed = np.asarray([tuple(p) for cell in cells for p in cell],dtype=np.float32)
            if batch_face_checks.failures(packed,offsets,deadline):
                continue
            trial = Patch(fitted.boundary,tuple((p.x,p.y,p.z) for p in staged),fitted.faces)
            if (layout_clear(data,ring,members,trial,deadline) and triangles_clear(trial,deadline)
                    and invariant(trial,masks,MIRROR_DISTANCE,deadline)
                    and covers(trial,area,guide,deadline)):
                return trial
    return None


def mirrored_faces(data: MeshData,active: set[int],targets: set[int],masks: tuple[int,...],
                   deadline: float | None, partners: tuple[dict[int,int],...] | None = None) -> bool:
    """Add corresponding generated faces before changing any triangulation diagonal.

    `partners` gives each vertex's partner under each mask where captured pairs decide it.
    Otherwise the exactly mirrored positions do.
    """
    if not masks:
        return True
    rows = sorted(active)
    polygons = [tuple(integer_list(data.corners(f))) for f in rows]
    def check() -> None:
        check_deadline(deadline,'matching the mirrored replacement diagonals')
    if partners is None:
        patches = layout(data.source.positions,polygons)
        polygons = list(patches.faces)
        maps = reflection_maps(patches,masks,MIRROR_DISTANCE,deadline)
        if maps is None:
            return False
        partners = tuple(dict(enumerate(row)) for row in maps)
    lookup = {frozenset(f):i for i,f in enumerate(polygons)}
    pending = [i for i,f in enumerate(rows) if f in targets]
    for i in pending:
        check()
        for match in partners:
            other = lookup[frozenset(match[v] for v in polygons[i])]
            if rows[other] not in targets:
                targets.add(rows[other])
                pending.append(other)
    return True


def check_changed_faces(data: MeshData,active: set[int],changed: set[int],
                        deadline: float | None) -> bool:
    """Check new diagonals against the rest of the generated patch."""
    rows = sorted(changed)+sorted(active-changed)
    faces = [tuple(integer_list(data.corners(f))) for f in rows]
    return triangles_clear(layout(data.source.positions,faces),deadline,active_faces=len(changed))


def clear_nearby(data: MeshData,points: Floats,faces: list[tuple[int,...]],affected: set[int],
                 deadline: float | None) -> bool:
    if not faces:
        return True
    candidates=neighbors(data,points,faces,affected)
    return triangles_clear(layout(points,candidates),deadline,active_faces=len(faces))


def clear_repair(data: MeshData,moved: dict[int,Vector],deadline: float | None) -> bool:
    if not moved:
        return True
    affected=set(integer_list(data.affected(np.asarray(sorted(moved),dtype=np.int32))))
    faces=[tuple(integer_list(data.corners(f))) for f in sorted(affected)]
    points=data.source.positions.copy()
    for v,p in moved.items():
        points[v]=p.x,p.y,p.z
    indexed=face_indices(faces)
    corners,offsets=indexed.corners,indexed.offsets
    valid=not batch_face_checks.failures(points[corners],offsets,deadline) and clear_nearby(data,points,faces,affected,deadline)
    return valid


def validate_reflection(data: MeshData,moved: dict[int,Vector],deadline: float | None) -> None:
    if not clear_repair(data,moved,deadline):
        raise PatchProblem('The mirrored repair still intersects or collapses a face.',set(moved))
