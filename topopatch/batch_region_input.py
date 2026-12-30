# SPDX-License-Identifier: CC0-1.0
"""Retained source regions and outward ownership, without native geometry handles."""
from dataclasses import dataclass
from collections import deque
from collections.abc import Callable, Collection, Set
from itertools import combinations
from math import sqrt
import numpy as np
from numpy.typing import NDArray
from mathutils import Vector
from .symmetry import MIRROR_DISTANCE, reflected, SymmetryError
from .batch_arrays import Maps, UNPAIRED, Unpaired, map_buffers, Integers, frozen, integer_list
from .batch_regions import (Selection, Region, Band, RegionFaces, RegionQuery, smallest_enclosure,
                            enclosed_sides, border_edges, face_components, largest_patch, restricted)
from .batch_outward import Patch
from .batch_data import Domain, Incidence, MeshData, matching_faces, cycle_keys
from .geometry_core import native_call, remaining_seconds, settled
from .geometry import CalculationLimit, check_deadline, PatchProblem, CircleRetry, SeparatePatches
from . import batch_selection as selection_input
from . import batch_path as path_routing
from . import batch_boundary as boundary
from . import batch_trials as trials
from . import batch_bands
from . import batch_region_resolve as resolve
from .analysis_engine import NativeRegionImage
from .batch_constraints import Constraints


@dataclass(frozen=True)
class BoundaryVariants:
    """A region grown by, and trimmed of, its one-step border band of whole faces."""
    expanded: set[int]
    """The region and every visible face sharing an edge with it."""
    trimmed: set[int]
    """The region without its faces on the border or beside unselected faces."""


def boundary_variants(data: MeshData, faces: frozenset[int],
                      deadline: float | None) -> BoundaryVariants:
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
    return BoundaryVariants(expanded, trimmed)


@dataclass(frozen=True)
class Variant:
    """One local border edit: faces added to or removed from the selection (native
    `border_recovery::Variant`)."""
    adding: bool
    faces: list[int]


@dataclass(frozen=True, order=True)
class RimChange:
    """How a border edit ranks when shorter rims go first, compared in field order: the
    change in rim edges, then the number of faces edited."""
    change: int
    size: int


def cleanse_edits(data: MeshData, faces: frozenset[int],
                     deadline: float | None, *, runs_only: bool = False) -> list[Variant]:
    """Try local edits and short connected runs along the original one-step band."""
    variants = boundary_variants(data, faces, deadline)
    expanded, trimmed = variants.expanded, variants.trimmed
    edges: dict[tuple[int, ...], int] = {}
    for face in sorted(faces):
        check_deadline(deadline, 'preparing local border cleansing')
        for edge in integer_list(data.face_edges(face)):
            if sum(f in faces for f in integer_list(data.edge_faces.at(edge))) == 1:
                edges[tuple(sorted(boundary.ends(data, edge)))] = edge
    rings = boundary.trace_rings(data, set(edges.values())).rings
    result: list[Variant] = []
    for adding, changes in ((True, expanded-set(faces)), (False, set(faces)-trimmed)):
        if not runs_only and (adding or len(faces) > 1):
            result.extend(Variant(adding,[face]) for face in sorted(changes))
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
                        result.append(Variant(adding, sorted(delta)))
    return result


def mirrored_recovery(data: MeshData, faces: frozenset[int], candidate: set[int],
                      variants: BoundaryVariants, masks: tuple[int, ...],
                      mirror_vertex: Callable[[int, int], int | Unpaired]) -> set[int] | None:
    """Add only required reflected copies of a local edit in the same one-step band."""
    adding = bool(candidate - faces)
    delta = candidate ^ faces
    eligible = variants.expanded if adding else faces - variants.trimmed
    combined = set(delta)
    for face in delta:
        corners = integer_list(data.corners(face))
        for mask in masks:
            mapped = tuple(mirror_vertex(v, mask) for v in corners)
            if any(v is UNPAIRED for v in mapped):
                return None
            matches = matching_faces(data, tuple(v for v in mapped if v is not UNPAIRED))
            if len(matches) != 1 or matches[0] not in eligible or (adding and matches[0] in faces):
                return None
            combined.add(matches[0])
    return set(faces) ^ combined


def recovery_faces(faces: frozenset[int], delta: Variant) -> set[int]:
    candidate = set(faces)
    if delta.adding:
        candidate.update(delta.faces)
    else:
        candidate.difference_update(delta.faces)
    return candidate


@dataclass
class RecoveryCandidates:
    pending: deque[Variant]
    faces: frozenset[int]
    singles: Callable[[], list[Variant]] | None = None
    runs: Callable[[], list[Variant]] | None = None
    # The whole neighbouring ring or the whole outer row; a wrapped border can need one.
    rows: Callable[[], list[Variant]] | None = None
    paired: Callable[[], list[Variant]] | None = None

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


@dataclass(frozen=True, slots=True)
class LocalEdit:
    """One or two faces to add or remove, and their vertices."""
    faces: set[int]
    vertices: set[int]


@dataclass(frozen=True, slots=True)
class Addition:
    """A region with a triangle and its mirror images added: their area, the triangle and the region."""
    area: float
    face: int
    region: 'RegionFaces'


def paired_recoveries(data: MeshData, faces: frozenset[int], variants: list[Variant],
                      deadline: float | None) -> list[Variant]:
    edits: dict[tuple[bool, int], list[LocalEdit]] = {
        (adding, length): [] for adding in (True, False) for length in (1, 2)}
    for variant in variants:
        check_deadline(deadline, 'combining local border repairs')
        delta = set(variant.faces)
        if len(delta) in (1, 2):
            group = edits[variant.adding, len(delta)]
            if len(group) < 16:
                group.append(LocalEdit(delta, {v for f in delta for v in integer_list(data.corners(f))}))
    result: list[Variant] = []
    for adding in (True, False):
        seen: set[frozenset[int]] = set()
        for left, right in combinations(
                edits[adding, 1]+edits[adding, 2], 2):
            check_deadline(deadline, 'combining local border repairs')
            if not left.vertices.isdisjoint(right.vertices):
                continue
            delta = frozenset(left.faces | right.faces)
            if delta in seen or (not adding and len(delta) >= len(faces)):
                continue
            seen.add(delta)
            result.append(Variant(adding,sorted(delta)))
            if len(seen) == 16:
                break
    return result


def cleanse_queue(data: MeshData, faces: frozenset[int], deadline: float | None, *,
                  original: bool, pairs: bool = False, short_rims: bool = False) -> RecoveryCandidates:
    """Singles precede partial rows; stop materializing partial rows once a fill exists."""
    check_deadline(deadline, "preparing local border cleansing")
    variants: list[Variant] = []
    def rim_change(edit: Variant) -> RimChange:
        check_deadline(deadline, 'ordering local border repairs')
        adding,delta=edit.adding,edit.faces
        change = 0
        for edge in {e for f in delta for e in integer_list(data.face_edges(f))}:
            owners = integer_list(data.edge_faces.at(edge))
            before=sum(f in faces for f in owners)
            changed=sum(f in delta for f in owners)
            after=before+changed if adding else before-changed
            change += (after==1)-(before==1)
        return RimChange(change,len(delta))

    def order(group: list[Variant]) -> list[Variant]:
        if short_rims and len(group)>1:
            data.index_edges()
            group.sort(key=rim_change)
        if pairs:
            variants.extend(edit for edit in group if len(edit.faces)<=2)
        return group
    def singles() -> list[Variant]:
        variants=boundary_variants(data,faces,deadline)
        expanded,trimmed=variants.expanded,variants.trimmed
        return order([Variant(True,[f]) for f in sorted(expanded-faces)] +
                     [Variant(False,[f]) for f in sorted(faces-trimmed) if len(faces)>1])
    def rows() -> list[Variant]:
        # Rows of up to four faces are already among the runs.
        variants=boundary_variants(data,faces,deadline)
        added,removed=sorted(variants.expanded-faces),sorted(faces-variants.trimmed)
        return ([Variant(True,added)] if len(added)>4 else [])+(
            [Variant(False,removed)] if 4<len(removed)<len(faces) else [])
    return RecoveryCandidates(deque([Variant(True,[])] if original else []), faces, singles,
        lambda: order(cleanse_edits(data,faces,deadline,runs_only=True)), rows,
        (lambda: paired_recoveries(data,faces,variants,deadline)) if pairs else None)


def bands(selection: Selection, deadline: float | None) -> tuple[Band, ...] | None:
    check_deadline(deadline, 'finding selected bands')
    if not selection.bands_ready:
        found = batch_bands.selected(selection.data, deadline, multiple=True)
        selection.bands, selection.band_detail = found.bands, found.detail
        selection.bands_ready = True
    return selection.bands


def regions(selection: Selection, deadline: float | None, *, allow_holes: bool = False,
            allow_hidden_border: bool = False, expand: bool = True) -> tuple[Region, ...]:
    check_deadline(deadline, 'finding selected patches')
    key = RegionQuery(allow_holes, allow_hidden_border, expand)
    if key not in selection.regions:
        selection.regions[key] = resolve.selected(selection.data, deadline,
                                                  allow_holes=allow_holes,
                                                  allow_hidden_border=allow_hidden_border,expand=expand)
    return selection.regions[key]


def largest_region(selection: Selection) -> list[int]:
    """The faces of the largest patch a fill resolves from the selection, or none when it
    resolves to one patch or is refused for another reason. A border can enclose patches
    that share its connected edges."""
    data = selection.data
    native = data.native_regions()
    if native is not None:
        return native.largest_region()
    try:
        found = bands(selection, None)
        patches: list[Set[int]] = ([band.faces for band in found] if found is not None else
                                   [region.faces for region in regions(selection, None, allow_holes=True)])
    except SeparatePatches:
        # Bands beside single-border patches: the selected faces already separate them.
        flags = data.source.flags
        patches = list(face_components(data, set(integer_list(np.flatnonzero(
            flags['.select_poly'] & ~flags['.hide_poly']).astype(np.int32)))))
    except CircleRetry:
        return []
    return (sorted(min(patches, key=lambda faces: (-len(faces), min(faces, default=-1))))
            if len(patches) > 1 else [])


def largest_selection(selection: Selection, domain: Domain) -> Selection:
    """Keep the largest connected selection, and of it the largest patch a fill resolves."""
    rows = largest_patch(selection.data, domain)
    if not rows:
        return selection
    chosen = restricted(selection, rows, domain)
    faces = [] if domain is Domain.FACE else largest_region(chosen)
    return restricted(chosen, faces, Domain.FACE) if faces else chosen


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


def separate_patches(data: MeshData, regions: tuple[Region, ...],
                     images: Collection[frozenset[int]] = ()) -> SeparatePatches:
    """The refusal of independent `regions`. It names the vertices of those that are neither
    the largest nor, when `images` are the first region's and that is the largest, one of
    its mirror images."""
    patches = [region.faces for region in regions]
    first = patches[0]
    if len(first) == max(map(len, patches)):
        others = {v for faces in patches[1:] if faces not in images
                  for f in faces for v in integer_list(data.corners(f))}
    else:
        others = boundary.smaller_patches(data, patches)
    counts = sorted((len(region.faces) for region in regions),reverse=True)
    sizes = ', '.join(map(str,counts))
    return SeparatePatches(f'Select one patch at a time. The selection contains {len(counts)} '
                           + f'separate patches ({sizes} faces). Select Largest Patch keeps the '
                           + 'largest connected selection.', others)


def require_images(selection: Selection, chosen: tuple[Region, ...],
                   maps: Maps, deadline: float | None, *,
                   replacement: bool = False) -> None:
    """All selected components must be complete reflected copies of the first region."""
    if not maps:
        if len(chosen) > 1:
            raise separate_patches(selection.data, chosen)
        return
    _ = images(selection.data, chosen, maps, deadline, replacement=replacement)


def outward(selection: Selection, maps: Maps,
            deadline: float | None) -> Patch:
    selected_bands = bands(selection, deadline)
    chosen = (tuple(Region(band.rims[0], band.faces) for band in selected_bands)
              if selected_bands is not None else regions(selection, deadline, allow_holes=True))
    require_images(selection, chosen, maps, deadline)
    rim = (sorted({v for band in selected_bands for ring in band.rims for v in ring})
           if selected_bands is not None else sorted({v for region in chosen for v in region.ring}))
    source = selection.data.source
    face_rows = np.array(sorted({f for region in chosen for f in region.faces}), dtype=np.int32)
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
    return [Image(tuple(row.ring), frozenset(row.faces), row.mask, row.selected) for row in rows]


def missing_side(data: MeshData, faces: Set[int], outside: tuple[int, ...], rim: list[int]
                 ) -> tuple[int, ...]:
    """`rim` in the direction of a face that fills it, against the `faces` beside it. Without a
    face there, `outside` runs along the rim in that direction."""
    after = dict(zip(outside,outside[1:]+outside[:1]))
    votes: list[bool] = []
    for a,b in zip(rim,rim[1:]+rim[:1]):
        runs = boundary.beside(data,faces,a,b)
        votes.append(after.get(a)==b if runs is None else not runs)
    return tuple(rim if settled(votes) else [rim[0],*rim[:0:-1]])


def band_holes(selection: Selection, deadline: float | None) -> tuple[tuple[int, ...], ...]:
    """The rims of the holes in the wall of a selected band, which has two other borders.
    With nothing beyond any border, the holes are those less than half as long as the longest."""
    data = selection.data
    try:
        found = bands(selection,deadline) or ()
    except CircleRetry:
        return ()
    result: list[tuple[int, ...]] = []
    for band in found:
        edges = boundary.Facts.capture(data,set(band.faces)).boundary
        holes = [rim for rim in band.rims if all(len(data.edge_faces.at(e))==1
                 for e in boundary.ring_edges(data,list(rim),edges))]
        if len(holes)==len(band.rims):
            longest = max(boundary.length(data,rim) for rim in holes)
            holes = [rim for rim in holes if 2.*boundary.length(data,rim)<longest]
        if len(band.rims)-len(holes)>=2:
            result.extend(missing_side(data,band.faces,(),list(rim)) for rim in holes)
    return tuple(result)


def hole_rims(selection: Selection, maps: Maps, deadline: float | None, *,
              cleanse: bool = False) -> tuple[tuple[int, ...], ...]:
    """The rims of the holes inside the selected patch and its mirror images, each wound as the
    missing face beside its neighbors. A selection that is refused as a patch has none.

    A ring of faces around unselected ones is a band, not a patch with a hole. `cleanse` also
    accepts the border Cleanse Border would take."""
    data = selection.data
    native = data.native_regions(deadline)
    if native is not None:
        with native_call('finding holes in the patch'):
            return tuple(tuple(rim) for rim in
                         native.hole_rims(map_buffers(maps),cleanse,False,remaining_seconds(deadline)))
    found: tuple[Region, ...] = ()
    for expand in ((False,True) if cleanse else (False,)):
        try:
            found = regions(selection,deadline,allow_holes=True,expand=expand)
        except CircleRetry:
            continue
        if found:
            break
    return rims_inside(data,found,maps,deadline) if found else band_holes(selection,deadline)


def rims_inside(data: MeshData, found: tuple[Region, ...], maps: Maps, deadline: float | None
                ) -> tuple[tuple[int, ...], ...]:
    """The rims of the holes inside `found`, one region and its mirror images."""
    try:
        patches = images(data,found,maps,deadline,replacement=True)
    except CircleRetry:
        return ()
    rims: list[tuple[int, ...]] = []
    seen: set[frozenset[int]] = set()
    for image in patches:
        ring = image.ring
        if frozenset(ring) in seen:
            continue  # The patch mirrors onto itself: these are the same holes.
        seen.add(frozenset(ring))
        if not image.faces:
            # The whole patch is a hole.
            around = set(integer_list(data.affected(np.array(ring,dtype=np.int32))))
            rims.append(missing_side(data,around,ring,list(ring)))
            continue
        facts = boundary.Facts.capture(data,set(image.faces))
        open_edges = {e for e in facts.boundary if len(data.edge_faces.at(e))==1}
        for a,b in zip(ring,ring[1:]+ring[:1]):
            for e in integer_list(data.vertex_edges.at(a)):
                if b in boundary.ends(data,e):
                    # Where the rim has no face of the patch, the hole reaches it.
                    if e in facts.edges:
                        open_edges.discard(e)
                    else:
                        open_edges.add(e)
        found_rims = boundary.loops(data,image.faces,open_edges,ring)
        if found_rims is None:
            return ()
        rims.extend(missing_side(data,image.faces,ring,rim) for rim in found_rims)
    return tuple(rims)


def images(data: MeshData, regions: tuple[Region, ...], maps: Maps,
           deadline: float | None, *, replacement: bool = False) -> list[Image]:
    """Resolve replacement footprints by border, or surviving faces by vertex correspondence.

    Python Code Only; the Rust helper matches images inside its fill and Circle calls."""
    data.index()
    source = data.source
    ring, faces = regions[0].ring, regions[0].faces
    rows = set(ring) if replacement else set(ring) | {v for f in faces for v in integer_list(data.corners(f))}
    members: Integers = np.array(sorted(rows), dtype=np.int32)
    masks = {0: members}
    for entry in maps:
        axis, mapping = entry.axis, entry.map
        for mask, previous in tuple(masks.items()):
            check_deadline(deadline, 'matching mirrored regions')
            matched = mapping.matched_at(previous)
            if not np.all(matched):
                missing = set(integer_list(previous[~matched]))
                subject = 'One vertex has' if len(missing) == 1 else f'{len(missing)} vertices have'
                location = 'patch border' if replacement else 'patch'
                refused = PatchProblem.from_indices(
                    f'{subject} no {"XYZ"[axis]}-axis mirror match on the {location}. '
                    + 'Show Problem Vertices marks the affected selection. Enable Ignore Symmetry to use only the '
                    + 'selected patch.',missing)
                refused.diagnostic = missing_mirror_detail(data, min(missing), axis, deadline)
                raise refused
            masks[mask | (1 << axis)] = mapping.images(previous)
    for mask, image in sorted(masks.items()):
        for entry in maps:
            axis = entry.axis
            check_deadline(deadline, 'matching mirrored regions')
            expected = masks[mask ^ (1 << axis)]
            conflicts = np.flatnonzero(entry.map.differs_at(image,expected)).astype(np.int32)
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
    footprints = {cycle_keys([r.ring])[0]: r.faces for r in regions} if replacement else {}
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
            winding = boundary.winds_with(data, list(ring), set(faces))
            for side in enclosed_sides(data, seed, barriers, deadline):
                # Either side can have holes that the other lacks.
                open_edges = {e for f in side for e in integer_list(data.face_edges(f))
                              if len(data.edge_faces.at(e)) == 1}
                border = border_edges(data, side, barriers | open_edges, allow_hidden_border=False)
                if (boundary.winds_with(data, list(rim), side) == winding and
                        border is not None and border >= barriers):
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
    if any(resolved.get(frozenset(region.ring)) != region.faces for region in regions):
        raise separate_patches(data, regions, set(resolved.values()))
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



def interface_targets(data: MeshData, image: Image, masks: tuple[int,...],
                      maps: Maps, slots: Integers) -> dict[int,Vector]:
    """Exact mirrored positions for the vertices inside a self-mirrored region where its
    materials meet (Python Code Only).

    The new fill keeps those curves, so they need the rim's treatment. The captured pairs
    in `maps` decide each vertex's partners.
    """
    rim,found = set(image.ring),dict[int,set[int]]()
    for f in image.faces:
        for v in integer_list(data.corners(f)):
            found.setdefault(v,set()).add(slots.item(f))
    targets: dict[int,Vector] = {}
    for v,materials in sorted(found.items()):
        if len(materials)<2 or v in rim:
            continue
        proposals = [data.point(v)]
        for mask in masks:
            other: int | Unpaired = v
            for entry in maps:
                if mask&(1<<entry.axis) and other is not UNPAIRED:
                    other = entry.map.get(other)
            if other is UNPAIRED:
                break
            proposals.append(reflected(data.point(other),mask))
        else:
            targets[v] = sum(proposals,Vector())/len(proposals)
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
        if enclosed is None or enclosed.boundary != barriers:
            raise CircleRetry(
                'The routed circle boundary does not enclose one visible ' + 'filled patch.')
        result.append(Region(tuple(ring), frozenset(enclosed.faces)))
    if len(result) == 0:
        raise CircleRetry('Select a filled surface patch or its closed boundary.')
    return tuple(result)


def adapt_boundary(data: MeshData, ring: list[int], region: set[int], deadline: float | None, *,
                   masks: tuple[int, ...] = (), constraints: Constraints | None = None) -> RegionFaces:
    """Choose the smallest adjacent triangle orbit using the captured source topology."""
    if len(region) == 0:
        # A face-derived rim would discard the explicit opening. Leave it intact for
        # the caller's Allow Tris fill rather than replacing only a neighboring face.
        raise CircleRetry('Boundary adaptation needs source faces to preserve the patch. '
                          + 'Choose Tris in Allowances to fill this opening with its existing rim.')
    images = constraints.nearby_images(ring) if constraints is not None and masks else None
    data.index()
    facts = boundary.Facts.capture(data, region)
    barriers = boundary.ring_edges(data, ring, facts.boundary)
    neighbors = {f for edge in barriers for f in integer_list(data.edge_faces.at(edge))
                 if f not in region and len(data.corners(f)) == 3
                 and not data.source.flags['.hide_poly'].item(f)}
    affected = data.affected(np.array(ring, dtype=np.int32))
    lookup = {frozenset(integer_list(data.corners(f))): f for f in integer_list(affected)}
    candidates: list[Addition] = []
    for face in sorted(neighbors):
        check_deadline(deadline, 'adapting the patch boundary')
        addition = {face}
        if images is not None:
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
        candidates.append(Addition(area, face, RegionFaces(proposed, candidate)))
    if not candidates:
        raise CircleRetry('Boundary adaptation found no adjacent triangle that makes an even rim '
                          + 'while preserving the patch and symmetry. Choose Tris in Allowances or '
                          + 'select a larger repair area.')
    return min(candidates, key=lambda addition: (addition.area, addition.face)).region
