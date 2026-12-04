"""Smooth a crossed source patch and validate the adjoining mesh before publication."""
from collections.abc import Callable, Iterable
from heapq import heappop, heappush
from itertools import pairwise
from math import sqrt
import numpy as np
from mathutils import Vector
from mathutils.geometry import normal as polygon_normal
from .adaptive_topology import Patch
from .batch_arrays import Flags,Floats,FloatVector,Integers,integer_list
from .batch_data import MeshData
from . import batch_boundary, batch_face_checks, batch_patch
from .candidate_symmetry import invariant, reflection_maps
from .geometry_core import PatchProblem, check_deadline, native_call, remaining_seconds
from .patch_intersections import triangles_clear
from .surface import covers, surface_area, triangle_source
from .symmetry import MIRROR_DISTANCE


def layout(points: np.ndarray[tuple[int,...],np.dtype[np.float32]],faces: list[tuple[int,...]]) -> Patch:
    vertices=sorted({v for face in faces for v in face})
    indices={v:i for i,v in enumerate(vertices)}
    return Patch(0,tuple((points.item(v,0),points.item(v,1),points.item(v,2)) for v in vertices),
                 tuple(tuple(indices[v] for v in face) for face in faces))


def face_indices(faces: list[tuple[int,...]]) -> tuple[Integers,Integers]:
    corners=np.asarray([v for face in faces for v in face],dtype=np.int32)
    offsets=np.asarray([0,*np.cumsum([len(face) for face in faces])],dtype=np.int32)
    return corners,offsets


def report_crossings(data: MeshData,members: set[int] | frozenset[int],action: str,
                     deadline: float | None) -> None:
    """Refuse with the selected faces that already intersect, when any do."""
    native=data.native_regions(deadline)
    if native is not None:
        with native_call('locating intersections on the starting surface',retry=True):
            found=set(native.crossing_vertices(sorted(members),remaining_seconds(deadline)))
    else:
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
        raise PatchProblem(
            f'{action} The starting surface already has intersecting faces. Show Problem Vertices '
            + 'selects their corners. Enable Repair Intersections under Allowances, or use Smooth Vertices on the highlighted area.',found)


def repair(data: MeshData,deadline: float | None,*,members: set[int] | None = None) -> dict[int,Vector]:
    rows=(integer_list(np.flatnonzero(data.source.flags['.select_poly']).astype(np.int32))
          if members is None else sorted(members))
    if not rows:
        return {}
    native=data.native_regions(deadline)
    if native is not None:
        with native_call('repairing intersecting source faces',refusal=batch_boundary.native_refusal):
            return {v:Vector(p) for v,p in native.repair_intersections(rows,remaining_seconds(deadline))}
    data.index()
    polygons=[tuple(integer_list(data.corners(f))) for f in rows]
    original=data.source.positions
    crossed: set[int]=set()
    candidates=neighbors(data,original,polygons,set(rows))
    def record(a: int,b: int) -> None:
        crossed.update(candidates[a],candidates[b])
    _=triangles_clear(layout(original,candidates),deadline,record,active_faces=len(polygons))
    if not crossed:
        return {}
    def adjacent(v: int) -> Iterable[int]:
        for e in integer_list(data.vertex_edges.at(v)):
            a,b=batch_boundary.ends(data,e)
            yield b if v==a else a
    bands: list[list[set[int]]]=[]
    anchors: dict[int,FloatVector]={}
    unseen=crossed.copy()
    while unseen:
        start=min(unseen)
        unseen.remove(start)
        group={start}
        pending=[start]
        while pending:
            for u in adjacent(pending.pop()):
                if u in unseen:
                    unseen.remove(u)
                    group.add(u)
                    pending.append(u)
        median: FloatVector=np.asarray(np.median(original[sorted(group)],axis=0),dtype=np.float32)
        anchors.update(dict.fromkeys(group,median))
        rings=[group]
        for _ in range(5):
            check_deadline(deadline,'finding the repair neighborhood')
            expanded=rings[-1]|{u for v in rings[-1] for u in adjacent(v)}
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
        points = fit_bands(data,local,anchors,deadline)
        if points is None:
            seeds = {v for rings in local for v in rings[0]}
            raise PatchProblem(
                'Could not separate the crossing faces within five surrounding edge rings.',seeds)
        repairs.update(points)
        groups += 1
    if groups > 1 and not clear_repair(data,repairs,deadline):
        raise PatchProblem('The combined repair still intersects or collapses a face.',crossed)
    return repairs


def fit_bands(data: MeshData,bands: list[list[set[int]]],anchors: dict[int,FloatVector],
              deadline: float | None) -> dict[int,Vector] | None:
    def footprint(widths: tuple[int,...]) -> set[int]:
        return set[int]().union(*(rings[w] for rings,w in zip(bands,widths,strict=True)))
    zero=(0,)*len(bands)
    queue: list[tuple[int,tuple[int,...]]]=[(len(footprint(zero)),zero)]
    seen: set[tuple[int,...]]={zero}
    while queue:
        check_deadline(deadline,'repairing intersecting source faces')
        _,widths=heappop(queue)
        moving=footprint(widths)
        batch_boundary.require_visible(data,moving)
        moving={v for v in moving
                if all(1<=len(data.edge_faces.at(e))<=2 for e in integer_list(data.vertex_edges.at(v)))}
        if moving:
            fitted=fit_neighborhood(data,moving,anchors,deadline)
            if fitted is not None:
                return fitted
        for i,w in enumerate(widths):
            if w+1<len(bands[i]):
                expanded=widths[:i]+(w+1,)+widths[i+1:]
                if expanded not in seen:
                    seen.add(expanded)
                    heappush(queue,(len(footprint(expanded)),expanded))
    return None


def fit_neighborhood(data: MeshData,moving: set[int],anchors: dict[int,FloatVector],
                     deadline: float | None) -> dict[int,Vector] | None:
    original=data.source.positions
    affected={f for v in moving for f in integer_list(data.vertex_faces.at(v))}
    faces=[tuple(integer_list(data.corners(f))) for f in sorted(affected)]
    corners,offsets=face_indices(faces)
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


def neighbor_rows(data: MeshData,points: Floats,faces: list[tuple[int,...]],
                  affected: set[int]) -> list[int]:
    """Nearby source faces. Every face using moved coordinates belongs to `affected`."""
    if not faces:
        return []
    touched=points[sorted({v for face in faces for v in face})]
    lo: FloatVector=np.asarray(np.min(touched,axis=0),dtype=np.float32)
    hi: FloatVector=np.asarray(np.max(touched,axis=0),dtype=np.float32)
    minimum,maximum=data.face_bounds
    near: Flags=np.ones(len(minimum),dtype=np.bool_)
    for axis in range(3):
        _=np.logical_and(near,np.greater_equal(maximum[:,axis],lo.item(axis)),out=near)
        _=np.logical_and(near,np.less_equal(minimum[:,axis],hi.item(axis)),out=near)
    return [f for f in integer_list(np.flatnonzero(near).astype(np.int32)) if f not in affected]


type Contacts = dict[tuple[int,int],tuple[float,float]]


def worsened(before: Contacts, after: Contacts, map_row: Callable[[int],int] | None = None) -> set[int]:
    """Generated rows that increase crossing length or overlap area on a retained face."""
    def totals(contacts: Contacts, remap: Callable[[int],int] | None) -> dict[int,tuple[float,float]]:
        result: dict[int,tuple[float,float]]={}
        for (_,outside),(length,area) in sorted(contacts.items()):
            row=outside if remap is None else remap(outside)
            old_length,old_area=result.get(row,(0.,0.))
            result[row]=old_length+length,old_area+area
        return result
    old=totals(before,map_row)
    worse={row for row,(length,area) in totals(after,None).items()
           if row not in old or length>old[row][0]*(1.+1e-5) or area>old[row][1]*(1.+1e-5)}
    return {inside for inside,outside in after if outside in worse}


def exterior_contacts(data: MeshData,active: set[int],deadline: float | None) -> Contacts:
    """Pairs of generated and retained faces, with transverse length and coplanar area."""
    native = data.native_regions(deadline)
    if native is not None:
        with native_call('checking crossings with unselected faces',refusal=batch_boundary.native_refusal):
            return {pair:(m[0],m[1]) for pair,m in
                    native.exterior_contacts(active,remaining_seconds(deadline)).items()}
    rows = sorted(active)
    faces = [tuple(integer_list(data.corners(f))) for f in rows]
    return {(rows[a],b):measure for (a,b),measure in
            crossed_outside(data,data.source.positions,faces,active,deadline).items()}


def crossed_outside(data: MeshData,points: Floats,faces: list[tuple[int,...]],replaced: set[int],
                    deadline: float | None) -> Contacts:
    outside = neighbor_rows(data,points,faces,replaced)
    candidates = faces+[tuple(integer_list(data.corners(f))) for f in outside]
    crossed: Contacts = {}
    def record(a: int,b: int,measure: tuple[float,float]) -> None:
        pair=min(a,b),outside[max(a,b)-len(faces)]
        length,area=crossed.get(pair,(0.,0.))
        crossed[pair]=length+measure[0],area+measure[1]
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
    before = baseline() if baseline is not None else exterior_contacts(data,members,deadline)
    return worsened(before,crossed)


def join_material(data: MeshData,ring: tuple[int,...],members: set[int],fitted: Patch,
                  slots: tuple[int,...],masks: tuple[int,...],maps: tuple[tuple[int,...],...] | None,
                  deadline: float | None) -> Patch | None:
    """Rotate a crossed same-material pair and its mirror, preserving its six outer edges."""
    crossed = layout_crossings(data,ring,members,fitted,deadline)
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
            if other<=i or other not in crossed or slots[i]!=slots[other]:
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
                    reflected = tuple((mirror[f[0]],*(mirror[v] for v in reversed(f[1:])))
                                      for f in checked.faces)
                    test = batch_patch.checked(Patch(fitted.boundary,fitted.points,reflected),None,deadline)
                    if test is None or test.faces!=reflected:
                        continue
                    rows[p],rows[q] = reflected
                result = Patch(fitted.boundary,fitted.points,tuple(rows))
                if layout_clear(data,ring,members,result,deadline) and triangles_clear(result,deadline):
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
                   deadline: float | None) -> bool:
    """Add corresponding generated faces before changing any triangulation diagonal."""
    if not masks:
        return True
    rows = sorted(active)
    patches = layout(data.source.positions,[tuple(integer_list(data.corners(f))) for f in rows])
    def check() -> None:
        check_deadline(deadline,'matching the mirrored replacement diagonals')
    maps = reflection_maps(patches,masks,MIRROR_DISTANCE,deadline)
    if maps is None:
        return False
    lookup = {frozenset(f):i for i,f in enumerate(patches.faces)}
    pending = [i for i,f in enumerate(rows) if f in targets]
    for i in pending:
        check()
        for match in maps:
            other = lookup[frozenset(match[v] for v in patches.faces[i])]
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
    native=data.native_regions(deadline)
    if native is not None:
        with native_call('checking mirrored source repair',refusal=batch_boundary.native_refusal):
            valid=native.valid_repair([(v,(p.x,p.y,p.z)) for v,p in moved.items()],remaining_seconds(deadline))
    else:
        affected=set(integer_list(data.affected(np.asarray(sorted(moved),dtype=np.int32))))
        faces=[tuple(integer_list(data.corners(f))) for f in sorted(affected)]
        points=data.source.positions.copy()
        for v,p in moved.items():
            points[v]=p.x,p.y,p.z
        corners,offsets=face_indices(faces)
        valid=not batch_face_checks.failures(points[corners],offsets,deadline) and clear_nearby(data,points,faces,affected,deadline)
    return valid


def validate_reflection(data: MeshData,moved: dict[int,Vector],deadline: float | None) -> None:
    if not clear_repair(data,moved,deadline):
        raise PatchProblem('The mirrored repair still intersects or collapses a face.',set(moved))
