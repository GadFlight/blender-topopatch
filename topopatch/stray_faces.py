# SPDX-License-Identifier: CC0-1.0
"""Faces inside a patch that are no part of its surface: fins, overlapping sheets and copies, and
pieces split off their neighbors. The fill is planned as if they were gone (`hole_cover`).

The Rust helper finds them in `stray_faces.rs`; the rest of this module is for Python Code Only.
"""
import numpy as np
from numpy.typing import NDArray
from . import batch_boundary as boundary
from . import batch_region_input as region_input
from . import polygon
from .batch_arrays import Maps, MirrorRows, Unpaired, integer_list, map_buffers
from .batch_data import MeshData
from .batch_region_resolve import within
from .batch_regions import (Selection, edge_components, face_components,
                            selected_edges)
from .geometry_core import CircleRetry, check_deadline, native_call, remaining_seconds

ATTACHED = 8
"""The most unselected faces attached inside a patch that count as damage to it."""


def find(selection: Selection, maps: Maps, deadline: float | None, *, corners: bool = False
         ) -> tuple[int, ...]:
    """The stray faces of the selected patch, or of the outline of the selected polygon
    `corners`, and of its mirror images."""
    data = selection.data
    native = data.native_regions(deadline)
    if native is not None:
        with native_call('finding stray faces in the patch'):
            return tuple(native.stray_faces(map_buffers(maps),corners,remaining_seconds(deadline)))
    data.index()
    if corners:
        outline = polygon.selected_outline(selection,maps,deadline)
        return () if outline is None else strays(data,set(outline.faces),maps,deadline)
    return strays(data,selected_faces(selection,deadline),maps,deadline)


def selected_faces(selection: Selection, deadline: float | None) -> set[int]:
    """The faces the selection asks to replace, even when they are refused as a patch."""
    data = selection.data
    flags = data.source.flags
    chosen = set(integer_list(np.flatnonzero(flags['.select_poly'] & ~flags['.hide_poly']
                                             ).astype(np.int32)))
    if chosen:
        return chosen
    try:
        bands = region_input.bands(selection,deadline)
        if bands is not None:
            return {f for band in bands for f in band.faces}
    except CircleRetry:
        pass
    try:
        return {f for region in region_input.regions(selection,deadline,allow_holes=True,expand=False)
                for f in region.faces}
    except CircleRetry:
        pass
    rims = list(edge_components(data,selected_edges(data),deadline))
    if len(rims)!=1:
        return set()
    return within(data,rims[0],deadline) or set()


def strays(data: MeshData, patch: set[int], maps: Maps, deadline: float | None) -> tuple[int, ...]:
    """The stray faces of `patch` and of its mirror images."""
    if not patch:
        return ()
    found: set[int] = set()
    while (sheet := extra_sheet(data,patch,found,deadline)) is not None:
        patch = patch-sheet
        found |= sheet
    pieces = split_off(data,patch,deadline)
    patch = patch-pieces
    found |= pieces
    own = sorted(found)
    masks: list[tuple[MirrorRows, ...]] = [()]
    for entry in maps:
        masks += [(*mask,entry.map) for mask in masks]
    for mask in masks:
        region = {g for f in patch if (g := image(data,f,mask,set())) is not None}
        found.update(g for f in own if (g := image(data,f,mask,region)) is not None)
        attached(data,region,found,deadline)
    return tuple(sorted(found))


def image(data: MeshData, face: int, mask: tuple[MirrorRows, ...], taken: set[int]) -> int | None:
    """The visible face at the reflection of `face` across the axes of `mask`, if it is not
    `taken`."""
    if not mask:
        return None if face in taken else face
    corners: list[int] = []
    for vertex in integer_list(data.corners(face)):
        for rows in mask:
            partner = rows.at(vertex)
            if isinstance(partner,Unpaired):
                return None
            vertex = partner
        corners.append(vertex)
    corners.sort()
    hidden = data.source.flags['.hide_poly']
    return next((f for f in integer_list(data.vertex_faces.at(corners[0]))
                 if sorted(integer_list(data.corners(f)))==corners
                 and not hidden.item(f) and f not in taken),None)


def extra_sheet(data: MeshData, patch: set[int], found: set[int], deadline: float | None
                ) -> set[int] | None:
    """Of the sheets of `patch` that meet at edges with more than two of its faces, one that
    leaves a surface there and does not go on outside the patch. A sheet with a free edge goes
    before one without, then the smaller goes first; the largest is the surface."""
    beside: dict[int,list[int]] = {}
    for f in sorted(patch):
        check_deadline(deadline,'finding stray faces in the patch')
        for e in integer_list(data.face_edges(f)):
            beside.setdefault(e,[]).append(f)
    if all(len(faces)<=2 for faces in beside.values()):
        return None
    def extra(sheet: set[int]) -> bool:
        joined = False
        for e in {e for f in sheet for e in integer_list(data.face_edges(f))}:
            if any(f not in patch and f not in found for f in integer_list(data.edge_faces.at(e))):
                return False
            if len(beside[e])>2:
                joined = True
                if sum(f not in sheet for f in beside[e])<2:
                    return False
        return joined
    sheets: list[set[int]] = []
    pending = set(patch)
    for seed in sorted(patch):
        if seed not in pending:
            continue
        check_deadline(deadline,'finding stray faces in the patch')
        pending.discard(seed)
        sheet,stack = {seed},[seed]
        while stack:
            for e in integer_list(data.face_edges(stack.pop())):
                if len(beside[e])==2:
                    for other in beside[e]:
                        if other in pending:
                            pending.discard(other)
                            sheet.add(other)
                            stack.append(other)
        sheets.append(sheet)
    extras = [sheet for sheet in sorted(sheets,key=lambda s: (len(s),min(s)))[:-1] if extra(sheet)]
    return next((sheet for sheet in extras if any(
        len(data.edge_faces.at(e))==1 for f in sheet for e in integer_list(data.face_edges(f)))),
        extras[0] if extras else None)


def min_square(offsets: NDArray[np.float64]) -> float:
    """The smallest squared length among `offsets`."""
    squares: NDArray[np.float64] = np.asarray(np.sum(np.square(offsets),axis=1),dtype=np.float64)
    return squares.item(int(np.argmin(squares)))


def split_off(data: MeshData, patch: set[int], deadline: float | None) -> set[int]:
    """The components of `patch` that share no edge with other faces, and whose borders lie on
    the vertices of a larger component."""
    pieces: set[int] = set()
    larger: set[int] = set()
    points = data.source.positions
    for faces in sorted(face_components(data,patch,deadline),key=lambda c: (-len(c),min(c))):
        facts = boundary.Facts.capture(data,faces)
        if larger and facts.boundary and all(len(data.edge_faces.at(e))==1 for e in facts.boundary):
            ends = data.source.edges[sorted(facts.boundary)]
            shortest = min_square(points[ends[:,0]].astype(np.float64)-points[ends[:,1]])
            around = points[sorted(larger)].astype(np.float64)
            if all(min_square(np.subtract(around,points[v:v+1],dtype=np.float64))<=1e-6*shortest
                   for v in integer_list(np.unique(ends))):
                pieces |= faces
                continue
        larger |= facts.vertices
    return pieces


def attached(data: MeshData, region: set[int], found: set[int], deadline: float | None) -> None:
    """Add to `found` the few visible faces that hang on the inside of `region` and on nothing
    else."""
    facts = boundary.Facts.capture(data,region)
    border = {v for e in facts.boundary for v in boundary.ends(data,e)}
    hidden_faces,hidden_points = (data.source.flags[name] for name in ('.hide_poly','.hide_vert'))
    seen: set[int] = set()
    for inner in sorted(facts.vertices-border):
        check_deadline(deadline,'finding stray faces in the patch')
        for seed in integer_list(data.vertex_faces.at(inner)):
            if seed in region or seed in found or seed in seen:
                continue
            seen.add(seed)
            faces: set[int] = {seed}
            stack,loose = [seed],True
            while stack and loose:
                f = stack.pop()
                loose = not hidden_faces.item(f)
                for v in integer_list(data.corners(f)):
                    if hidden_points.item(v) or v in border:
                        loose = False
                    if v in facts.vertices:
                        continue
                    added = set(integer_list(data.vertex_faces.at(v)))-faces-found
                    faces |= added
                    seen |= added
                    stack.extend(added)
                loose = loose and len(faces)<=ATTACHED
            if loose:
                found |= faces
