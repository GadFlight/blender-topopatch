# SPDX-License-Identifier: CC0-1.0
"""Retained source regions and outward ownership, without native geometry handles."""
from dataclasses import dataclass
from collections import deque
from collections.abc import Callable
from itertools import combinations
from math import sqrt
import numpy as np
from numpy.typing import NDArray
from mathutils import Vector
from .symmetry import MIRROR_DISTANCE, reflected
from .batch_arrays import Integers, frozen, integer_list
from .batch_regions import Selection, Region, Band, smallest_enclosure, enclosed_sides, closed_boundary
from .batch_outward import Patch
from .batch_data import Incidence, MeshData, matching_faces, cycle_keys
from .geometry import CalculationLimit, check_deadline, PatchProblem, CircleRetry, SeparatePatches
from .symmetry import SymmetryError
from . import batch_selection as selection_input
from . import batch_path as path_routing
from . import batch_boundary as boundary
from . import batch_trials as trials
from . import batch_bands
from . import batch_region_resolve as resolve
from .analysis_engine import NativeRegionImage
from .batch_constraints import Constraints


def boundary_variants(data: MeshData, faces: frozenset[int],
                      deadline: float | None) -> list[set[int]]:
    """Whole-face expansion and trimming by one edge-adjacent row; no quad is cut."""
    check_deadline(deadline, 'preparing boundary recovery')
    data.index_edges()
    expanded, trimmed = set(faces), set(faces)
    for face in sorted(faces):
        check_deadline(deadline, 'preparing boundary recovery')
        for edge in integer_list(data.face_edges(face)):
            neighbors = integer_list(data.edge_faces.at(edge))
            if len(neighbors) == 1 or any(other not in faces for other in neighbors):
                trimmed.discard(face)
            expanded.update(
                other for other in neighbors if not data.source.flags['.hide_poly'].item(other))
    return [expanded, trimmed]


def cleanse_variants(data: MeshData, faces: frozenset[int], deadline: float | None) -> list[set[int]]:
    return [recovery_faces(faces,edit) for edit in cleanse_edits(data,faces,deadline)]


def cleanse_edits(data: MeshData, faces: frozenset[int],
                     deadline: float | None, *, runs_only: bool = False) -> list[tuple[bool,list[int]]]:
    """Try local edits and short connected runs along the original one-step band."""
    expanded, trimmed = boundary_variants(data, faces, deadline)
    edges: dict[tuple[int, ...], int] = {}
    for face in sorted(faces):
        check_deadline(deadline, 'preparing local border cleansing')
        for edge in integer_list(data.face_edges(face)):
            if sum(f in faces for f in integer_list(data.edge_faces.at(edge))) == 1:
                edges[tuple(sorted(boundary.ends(data, edge)))] = edge
    rings, _ = boundary.trace_rings(data, set(edges.values()))
    result: list[tuple[bool,list[int]]] = []
    for adding, changes in ((True, expanded-set(faces)), (False, set(faces)-trimmed)):
        if not runs_only and (adding or len(faces) > 1):
            result.extend((adding,[face]) for face in sorted(changes))
        seen: set[frozenset[int]] = set()
        for ring in rings:
            slots: list[int | None] = []
            for a, b in zip(ring, ring[1:]+ring[:1], strict=True):
                check_deadline(deadline, 'preparing local border cleansing')
                neighbors = changes.intersection(integer_list(
                    data.edge_faces.at(edges[tuple(sorted((a, b)))])))
                slot = next(iter(neighbors)) if len(neighbors) == 1 else None
                if not slots or slots[-1] != slot:
                    slots.append(slot)
            if len(slots) > 1 and slots[0] == slots[-1]:
                _ = slots.pop()
            for length in range(2, min(4, len(slots))+1):
                for start in range(len(slots)):
                    check_deadline(deadline, 'preparing local border cleansing')
                    run = [slots[(start+i) % len(slots)] for i in range(length)]
                    delta = frozenset(face for face in run if face is not None)
                    if (len(delta) == length and (adding or length < len(faces))
                            and delta not in seen):
                        seen.add(delta)
                        result.append((adding, sorted(delta)))
    return result


def mirrored_recovery(data: MeshData, faces: frozenset[int], candidate: set[int],
                      variants: list[set[int]], masks: tuple[int, ...],
                      mirror_vertex: Callable[[int, int], int | None]) -> set[int] | None:
    """Add only required reflected copies of a local edit in the same one-step band."""
    adding = bool(candidate - faces)
    delta = candidate ^ faces
    eligible = variants[0] if adding else faces - variants[1]
    combined = set(delta)
    for face in delta:
        corners = integer_list(data.corners(face))
        for mask in masks:
            mapped = tuple(mirror_vertex(v, mask) for v in corners)
            if any(v is None for v in mapped):
                return None
            matches = matching_faces(data, tuple(v for v in mapped if v is not None))
            if len(matches) != 1 or matches[0] not in eligible or (adding and matches[0] in faces):
                return None
            combined.add(matches[0])
    return set(faces) ^ combined


def recovery_faces(faces: frozenset[int], delta: tuple[bool,list[int]]) -> set[int]:
    adding,rows = delta
    candidate = set(faces)
    if adding:
        candidate.update(rows)
    else:
        candidate.difference_update(rows)
    return candidate


@dataclass
class RecoveryCandidates:
    pending: deque[tuple[bool,list[int]]]
    faces: frozenset[int]
    singles: Callable[[], list[tuple[bool,list[int]]]] | None = None
    runs: Callable[[], list[tuple[bool,list[int]]]] | None = None
    # The whole neighbouring ring or the whole outer row; a wrapped border can need one.
    rows: Callable[[], list[tuple[bool,list[int]]]] | None = None
    paired: Callable[[], list[tuple[bool,list[int]]]] | None = None

    def take(self) -> set[int] | None:
        if self.pending:
            return recovery_faces(self.faces,self.pending.popleft())
        if self.singles is not None:
            singles,self.singles=self.singles,None
            self.pending.extend(singles())
            return self.take()
        if self.runs is not None:
            runs,self.runs=self.runs,None
            self.pending.extend(runs())
            return self.take()
        if self.paired is not None:
            paired, self.paired = self.paired, None
            self.pending.extend(paired())
            return self.take()
        # Whole rows are the largest edit, tried after every short edit and pair.
        if self.rows is not None:
            rows,self.rows=self.rows,None
            self.pending.extend(rows())
            return self.take()
        return None


def paired_recoveries(data: MeshData, faces: frozenset[int], variants: list[tuple[bool,list[int]]],
                      deadline: float | None) -> list[tuple[bool,list[int]]]:
    edits: dict[tuple[bool, int], list[tuple[set[int], set[int]]]] = {
        (adding, length): [] for adding in (True, False) for length in (1, 2)}
    for adding,rows in variants:
        check_deadline(deadline, 'combining local border repairs')
        delta = set(rows)
        if len(delta) in (1, 2):
            group = edits[adding, len(delta)]
            if len(group) < 16:
                group.append((delta, {v for f in delta for v in integer_list(data.corners(f))}))
    result: list[tuple[bool,list[int]]] = []
    for adding in (True, False):
        seen: set[frozenset[int]] = set()
        for (left, left_vertices), (right, right_vertices) in combinations(
                edits[adding, 1]+edits[adding, 2], 2):
            check_deadline(deadline, 'combining local border repairs')
            if not left_vertices.isdisjoint(right_vertices):
                continue
            delta = frozenset(left | right)
            if delta in seen or (not adding and len(delta) >= len(faces)):
                continue
            seen.add(delta)
            result.append((adding,sorted(delta)))
            if len(seen) == 16:
                break
    return result


def cleanse_queue(data: MeshData, faces: frozenset[int], deadline: float | None, *,
                  original: bool, pairs: bool = False, short_rims: bool = False) -> RecoveryCandidates:
    """Singles precede partial rows; stop materializing partial rows once a fill exists."""
    check_deadline(deadline, "preparing local border cleansing")
    variants: list[tuple[bool,list[int]]] = []
    def rim_change(edit: tuple[bool,list[int]]) -> tuple[int,int]:
        check_deadline(deadline, 'ordering local border repairs')
        adding,delta=edit
        change = 0
        for edge in {e for f in delta for e in integer_list(data.face_edges(f))}:
            owners = integer_list(data.edge_faces.at(edge))
            before=sum(f in faces for f in owners)
            changed=sum(f in delta for f in owners)
            after=before+changed if adding else before-changed
            change += (after==1)-(before==1)
        return change,len(delta)

    def order(group: list[tuple[bool,list[int]]]) -> list[tuple[bool,list[int]]]:
        if short_rims and len(group)>1:
            data.index_edges()
            group.sort(key=rim_change)
        if pairs:
            variants.extend(edit for edit in group if len(edit[1])<=2)
        return group
    def singles() -> list[tuple[bool,list[int]]]:
        expanded,trimmed=boundary_variants(data,faces,deadline)
        return order([(True,[f]) for f in sorted(expanded-faces)] +
                     [(False,[f]) for f in sorted(faces-trimmed) if len(faces)>1])
    def rows() -> list[tuple[bool,list[int]]]:
        # Rows of up to four faces are already among the runs.
        expanded,trimmed=boundary_variants(data,faces,deadline)
        added,removed=sorted(expanded-faces),sorted(faces-trimmed)
        return ([(True,added)] if len(added)>4 else [])+(
            [(False,removed)] if 4<len(removed)<len(faces) else [])
    return RecoveryCandidates(deque([(True,[])] if original else []), faces, singles,
        lambda: order(cleanse_edits(data,faces,deadline,runs_only=True)), rows,
        (lambda: paired_recoveries(data,faces,variants,deadline)) if pairs else None)


def bands(selection: Selection, deadline: float | None) -> tuple[Band, ...] | None:
    check_deadline(deadline, 'finding selected bands')
    if not selection.bands_ready:
        selection.bands, selection.band_detail = batch_bands.selected(
            selection.data, deadline, multiple=True)
        selection.bands_ready = True
    return selection.bands


def regions(selection: Selection, deadline: float | None, *, allow_holes: bool = False,
            allow_hidden_border: bool = False, expand: bool = True) -> tuple[Region, ...]:
    check_deadline(deadline, 'finding selected patches')
    key = allow_holes, allow_hidden_border, expand
    if key not in selection.regions:
        selection.regions[key] = resolve.selected(selection.data, deadline,
                                                  allow_holes=allow_holes,
                                                  allow_hidden_border=allow_hidden_border,expand=expand)
    return selection.regions[key]


def missing_mirror_detail(data: MeshData, row: int, axis: int, deadline: float | None) -> str:
    positions = data.source.positions
    target = tuple(positions.item(row,a)*(-1 if a == axis else 1) for a in range(3))
    nearest, distance, close = 0, float('inf'), 0
    try:
        for start in range(0, len(positions), 4096):
            check_deadline(deadline, 'measuring the nearest vertex to the mirror position')
            delta = np.asarray(positions[start:start+4096],dtype=np.float64) - target
            squared: NDArray[np.float64] = np.asarray(np.sum(np.square(delta),axis=1),dtype=np.float64)
            candidate = int(np.argmin(squared))
            if squared.item(candidate) < distance:
                nearest, distance = start+candidate, squared.item(candidate)
            close += int(np.count_nonzero(squared <= MIRROR_DISTANCE**2))
    except CalculationLimit:
        return ''  # An optional measurement must never replace a known refusal.
    hidden = ' (hidden)' if data.source.flags['.hide_vert'].item(nearest) else ''
    return (f'For unmatched vertex {row}, the nearest vertex to its reflected position is '
            f'{nearest}{hidden}, {sqrt(distance):.6e} mesh units away. There are {close} candidates '
            f'within the geometric comparison distance of {MIRROR_DISTANCE:.6e} mesh units.')


def separate_patches(regions: tuple[Region, ...]) -> SeparatePatches:
    counts = sorted((len(faces) for _,faces in regions),reverse=True)
    sizes = ', '.join(map(str,counts))
    return SeparatePatches(f'Select one patch at a time. The selection contains {len(counts)} '
                           + f'separate patches ({sizes} faces). Select Largest Patch keeps the '
                           + 'largest connected selection.')


def require_images(selection: Selection, chosen: tuple[Region, ...],
                   maps: tuple[tuple[int, Integers], ...], deadline: float | None, *,
                   replacement: bool = False) -> None:
    """All selected components must be complete reflected copies of the first region."""
    if not maps:
        if len(chosen) > 1:
            raise separate_patches(chosen)
        return
    _ = images(selection.data, chosen, maps, deadline, replacement=replacement)


def outward(selection: Selection, maps: tuple[tuple[int, Integers], ...],
            deadline: float | None) -> Patch:
    selected_bands = bands(selection, deadline)
    chosen = (tuple((rings[0], faces) for rings, faces in selected_bands)
              if selected_bands is not None else regions(selection, deadline, allow_holes=True))
    require_images(selection, chosen, maps, deadline)
    rim = (sorted({v for rings, _ in selected_bands for ring in rings for v in ring})
           if selected_bands is not None else sorted({v for ring, _ in chosen for v in ring}))
    source = selection.data.source
    face_rows = np.array(sorted({f for _, faces in chosen for f in faces}), dtype=np.int32)
    vertices = np.unique(Incidence(source.face_offsets, source.corner_vertices).gather(face_rows))
    boundary = np.array(rim, dtype=np.int32)
    interior = np.setdiff1d(vertices, boundary, assume_unique=True).astype(np.int32)
    return Patch(frozen(boundary), frozen(interior))


@dataclass(frozen=True)
class Image:
    ring: tuple[int, ...]
    faces: frozenset[int]
    mask: int
    selected: bool


def unpack_images(rows: list[NativeRegionImage]) -> list[Image]:
    return [Image(tuple(ring), frozenset(faces), mask, selected)
            for ring, faces, mask, selected in rows]


def images(data: MeshData, regions: tuple[Region, ...], maps: tuple[tuple[int, Integers], ...],
           deadline: float | None, *, replacement: bool = False) -> list[Image]:
    """Resolve replacement footprints by border, or surviving faces by vertex correspondence.

    Python Code Only; the Rust helper matches images inside its fill and Circle calls."""
    data.index()
    source = data.source
    ring, faces = regions[0]
    rows = set(ring) if replacement else set(ring) | {v for f in faces for v in integer_list(data.corners(f))}
    members: Integers = np.array(sorted(rows), dtype=np.int32)
    masks = {0: members}
    for axis, mapping in maps:
        for mask, previous in tuple(masks.items()):
            check_deadline(deadline, 'matching mirrored regions')
            other = mapping[previous]
            if np.any(other < 0):
                missing = set(integer_list(previous[other < 0]))
                subject = 'One vertex has' if len(missing) == 1 else f'{len(missing)} vertices have'
                location = 'patch border' if replacement else 'patch'
                refused = PatchProblem.from_indices(
                    f'{subject} no {"XYZ"[axis]}-axis mirror match on the {location}. '
                    + 'Show Problem Vertices marks the affected selection. Enable Ignore Symmetry to use only the '
                    + 'selected patch.',missing)
                refused.diagnostic = missing_mirror_detail(data, min(missing), axis, deadline)
                raise refused
            masks[mask | (1 << axis)] = other
    for mask, image in sorted(masks.items()):
        for axis, mapping in maps:
            check_deadline(deadline, 'matching mirrored regions')
            expected = masks[mask ^ (1 << axis)]
            conflicts = np.flatnonzero(np.not_equal(mapping[image],expected)).astype(np.int32)
            if len(conflicts):
                row = conflicts.item(0)
                vertex = image.item(row)
                error = SymmetryError(f'The enabled mirror axes disagree on the {"XYZ"[axis]}-axis '
                                      + f'match for vertex {vertex}. Show Problem Vertices marks it.')
                error.vertices = (vertex,)
                raise error
    mapping_rows = {
        mask: dict(zip(integer_list(members), integer_list(image), strict=True)) for mask,
        image in masks.items()}
    footprints = {cycle_keys([r])[0]: f for r, f in regions} if replacement else {}
    result: list[Image] = []
    occupied: set[int] = set()
    resolved: dict[frozenset[int], frozenset[int]] = {}
    for mask, mapping in sorted(mapping_rows.items()):
        rim = tuple(mapping[v] for v in ring)
        if mask.bit_count() % 2:
            rim = rim[::-1]
        copied: set[int] = set()
        footprint = footprints.get(cycle_keys([rim])[0]) if replacement else None
        if footprint is not None:
            copied.update(footprint)
        for face in (() if replacement else faces):
            vertices = tuple(mapping[v] for v in integer_list(data.corners(face)))
            matches = matching_faces(data, vertices)
            if len(matches) != 1:
                error = SymmetryError('The reflected corners do not identify a single matching face. '
                                      + 'Show Problem Vertices marks those corners.')
                error.vertices = tuple(sorted(set(vertices)))
                raise error
            copied.add(matches[0])
        barriers: set[int] = set()
        for a, b in zip(rim, rim[1:]+rim[:1]):
            matches = [e for e in integer_list(data.vertex_edges.at(a)) if b in boundary.ends(data,e)]
            visible = next((e for e in matches if not source.flags['.hide_edge'].item(e)), None)
            if visible is None:
                message = ('An edge on the mirrored border is hidden. Reveal it with Alt+H.' if matches
                           else 'Two consecutive vertices on the mirrored border have no edge between them.')
                error = SymmetryError(message+' Show Problem Vertices marks the two vertices.')
                error.vertices = tuple(sorted((a,b)))
                raise error
            barriers.add(visible)
        if replacement and footprint is None:
            hidden: set[int] = {v for v in rim if any(source.flags['.hide_poly'].item(f)
                      for f in integer_list(data.vertex_faces.at(v)))} if boundary.has_hidden(data) else set()
            if hidden:
                raise PatchProblem.from_indices('The mirrored border touches hidden geometry. '
                                                + 'Reveal it with Alt+H and try again.', hidden)
            if not faces and any(len(data.edge_faces.at(e)) > 1 for e in barriers):
                raise SymmetryError('The reflected opening has a filled border.')
        if replacement and footprint is None and faces:
            seed = next(e for e in barriers if set(boundary.ends(data,e)) == set(rim[:2]))
            original = next(e for e in integer_list(data.vertex_edges.at(ring[0]))
                            if ring[1] in boundary.ends(data,e))
            if not faces.intersection(integer_list(data.edge_faces.at(original))):
                raise SymmetryError('The mirrored border does not identify a matching patch side.')
            winding = boundary.winds_with(data, list(ring), set(faces), original)
            for side in enclosed_sides(data, seed, barriers, deadline):
                if (boundary.winds_with(data, list(rim), side, seed) == winding and
                        closed_boundary(data, side, barriers, allow_hidden_border=False) == barriers):
                    copied = side
                    break
            else:
                raise SymmetryError('The mirrored border does not identify a matching patch side.')
        if (any(source.flags['.hide_vert'].item(v) for v in mapping.values())
                or any(source.flags['.hide_poly'].item(f) for f in copied)
                or any(source.flags['.hide_edge'].item(e)
                       for f in copied for e in integer_list(data.face_edges(f)))):
            raise SymmetryError('A mirrored patch contains hidden geometry. Reveal it with Alt+H and try again.')
        boundary.require_visible(data, mapping.values())
        if replacement and boundary.has_hidden(data):
            interior = {v for f in copied for v in integer_list(data.corners(f))}
            if any(source.flags['.hide_vert'].item(v) for v in interior):
                raise SymmetryError('A mirrored patch contains hidden geometry. Reveal it with Alt+H and try again.')
            boundary.require_visible(data, interior)
        key = frozenset(rim)
        if key in resolved:
            if resolved[key] != frozenset(copied):
                raise SymmetryError('Mirrored boundaries enclose incompatible regions.')
        else:
            if not copied.isdisjoint(occupied):
                other_rim,other_faces = next((rim,faces) for rim,faces in resolved.items()
                                             if not copied.isdisjoint(faces))
                shared=len(copied & other_faces)
                error=SymmetryError('The selected patch overlaps its mirror but their boundaries differ. '
                    + f'They share {shared} faces, with {len(other_faces)-shared} and '
                    + f'{len(copied)-shared} faces outside the overlap. Show Problem Vertices selects '
                    + 'the differing border vertices. Select a patch that mirrors onto itself or enable Ignore Symmetry.')
                error.vertices=tuple(sorted(key ^ other_rim))
                raise error
            occupied.update(copied)
            resolved[key] = frozenset(copied)
        selected = any(source.flags['.select_poly'].item(f) for f in copied) or all(
            source.flags['.select_vert'].item(v) for v in rim)
        result.append(Image(rim, frozenset(copied), mask, selected))
    if any(resolved.get(frozenset(rim)) != region for rim, region in regions):
        raise separate_patches(regions)
    return result



def rim_targets(data: MeshData, images: list[Image]) -> dict[int, Vector]:
    ring = images[0].ring
    canonical = set(ring)
    original = {v: data.point(v) for v in ring}
    twins = {image.mask: dict(zip(ring,
                                  image.ring[::-1] if image.mask.bit_count() % 2 else image.ring,
                                  strict=True)) for image in images if image.mask}
    targets: dict[int, Vector] = {}
    for v in ring:
        proposals = [original[v]]+[reflected(original[mapping[v]], mask) for mask,
                                   mapping in twins.items() if mapping[v] in canonical]
        targets[v] = sum(proposals, Vector())/len(proposals)
    for mask, mapping in twins.items():
        targets.update((other, reflected(targets[v], mask)) for v,
                       other in mapping.items() if other not in canonical)
    return targets



def circle_regions(data: MeshData, deadline: float | None) -> tuple[Region, ...]:
    """Follow selected outlines through existing edges, without introducing face diagonals.

    Python Code Only; the Rust helper routes a Circle's outline in its request's call
    (`region_circle.rs`).
    """
    check_deadline(deadline,'routing the circle boundary')
    selection = selection_input.selected(data, deadline)
    routing = path_routing.Context(data)
    data.index()
    source = data.source
    result: list[Region] = []
    for component in selection_input.components(selection.neighbors, deadline):
        check_deadline(deadline, 'routing the circle boundary')
        if len(component) < 3:
            raise CircleRetry(
                'Select a filled patch or a closed boundary with at least ' + 'three points.')
        rows = np.array(sorted(component), dtype=np.int32)
        guide = selection_input.canonical_loop(selection_input.closed_guide(
            component, selection_input.face_neighbors(data, rows), deadline))
        curve = [routing.point(v) for v in guide]
        route = list(routing.route(guide, curve, deadline).vertices)
        if len(route) < 4 or route[0] != route[-1]:
            raise CircleRetry('The circle needs one closed existing-edge boundary.')
        ring = route[:-1]
        pairs = {frozenset((a, b)) for a, b in zip(route, route[1:])}
        incident = {e for v in ring for e in integer_list(data.vertex_edges.at(v))}
        barriers = {e for e in incident if frozenset(
            (source.edges.item(e, 0), source.edges.item(e, 1))) in pairs}
        if len(barriers) != len(ring):
            raise CircleRetry('The circle boundary has no unique route along existing edges.')
        enclosed = smallest_enclosure(data, min(barriers), barriers, deadline)
        if enclosed is None or enclosed[1] != barriers:
            raise CircleRetry(
                'The routed circle boundary does not enclose one visible ' + 'filled patch.')
        result.append((tuple(ring), frozenset(enclosed[0])))
    if len(result) == 0:
        raise CircleRetry('Select a filled surface patch or its closed boundary.')
    return tuple(result)


def adapt_boundary(data: MeshData, ring: list[int], region: set[int], deadline: float | None, *,
                   images: dict[int, dict[int, int] | None] | None = None,
                   masks: tuple[int, ...] = (), cleanse: bool = False,
                   constraints: Constraints | None = None) -> tuple[list[int], set[int]]:
    """Choose the smallest adjacent triangle orbit using the captured source topology."""
    if len(region) == 0:
        # A face-derived rim would discard the explicit opening. Leave it intact for
        # the caller's Allow Tris fill rather than replacing only a neighboring face.
        raise CircleRetry('Boundary adaptation needs source faces to preserve the patch. '
                          + 'Choose Tris in Allowances to fill this opening with its existing rim.')
    if constraints is not None and images is None and masks:
        images = constraints.nearby_images(ring)
    if cleanse:
        original = frozenset(region)
        variants = boundary_variants(data, original, deadline) if masks else []
        def mirrored_vertex(v: int, mask: int) -> int | None:
            mapping = None if images is None else images.get(v)
            return None if mapping is None else mapping.get(mask)
        for candidate in cleanse_variants(data, original, deadline):
            if masks and images is not None:
                reflected_candidate = mirrored_recovery(data, original, candidate, variants,
                                                        masks, mirrored_vertex)
                if not reflected_candidate:
                    continue
                candidate = reflected_candidate
            try:
                proposed = boundary.region_boundary(data, candidate, deadline=deadline, expand=False)
            except CircleRetry:
                continue
            if images is not None and masks:
                mappings = [images.get(v) for v in proposed]
                if any(mapping is None for mapping in mappings):
                    continue
                if any({mapping[mask] for mapping in mappings if mapping is not None}
                       != set(proposed) for mask in masks):
                    continue
            if len(proposed) % 2 == 0:
                return proposed, candidate
    data.index()
    facts = boundary.Facts.capture(data, region)
    barriers = boundary.ring_edges(data, ring, facts.boundary)
    neighbors = {f for edge in barriers for f in integer_list(data.edge_faces.at(edge))
                 if f not in region and len(data.corners(f)) == 3
                 and not data.source.flags['.hide_poly'].item(f)}
    affected = data.affected(np.array(ring, dtype=np.int32))
    lookup = {frozenset(integer_list(data.corners(f))): f for f in integer_list(affected)}
    candidates: list[tuple[float, int, list[int], set[int]]] = []
    for face in sorted(neighbors):
        check_deadline(deadline, 'adapting the patch boundary')
        addition = {face}
        if images is not None and masks:
            maps = [images.get(v) for v in integer_list(data.corners(face))]
            if any(mapping is None for mapping in maps):
                continue
            copies = [lookup.get(frozenset(
                mapping[mask] for mapping in maps if mapping is not None)) for mask in masks]
            if any(copy is None or data.source.flags['.hide_poly'].item(copy) for copy in copies):
                continue
            addition.update(copy for copy in copies if copy is not None)
        if len(addition) % 2 == 0:
            continue
        candidate = region | addition
        try:
            proposed = boundary.region_boundary(data, candidate, allow_holes=True,
                                                deadline=deadline, expand=False)
        except CircleRetry:
            continue
        if len(proposed) % 2 or candidate != region | addition:
            continue
        area = sum(trials.area([Vector(
            tuple( data.source.positions.item(v, axis) for axis in range(3)))
                               for v in integer_list(data.corners(f))]) for f in addition)
        candidates.append((area, face, proposed, candidate))
    if not candidates:
        raise CircleRetry('Boundary adaptation found no adjacent triangle that makes an even rim '
                          + 'while preserving the patch and symmetry. Choose Tris in Allowances or '
                          + 'select a larger repair area.')
    _, _, proposed, candidate = min(candidates, key=lambda item: (item[0], item[1]))
    return proposed, candidate
