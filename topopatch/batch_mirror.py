# SPDX-License-Identifier: CC0-1.0
"""Mirror selection orbits and preferred sides using owned topology and integer maps."""
from dataclasses import dataclass
import numpy as np
from .batch_data import Flags, FloatVector, Integers, MeshData, cycle_keys, integer_list
from .symmetry import SymmetryError
from .batch_boundary import native_refusal
from .geometry_core import native_call
type Selection = tuple[set[int], set[int], set[int]]


@dataclass
class Plan:
    complete: Selection
    positive: Selection
    negative: Selection
    symmetric: bool


def plan(data: MeshData, maps: dict[int, Integers], mode: tuple[bool, ...]) -> Plan:
    """Reflect selected elements, including centered elements, without geometric side guesses."""
    native = data.native_regions()
    if native is not None:
        with native_call('planning selection mirrors', refusal=native_refusal):
            native_complete, native_positive, native_negative, symmetric = native.mirror_selection(
                tuple(maps.items()), mode)
        def selected_domains(rows: tuple[list[int], list[int], list[int]]) -> Selection:
            return set(rows[0]), set(rows[1]), set(rows[2])
        return Plan(selected_domains(native_complete), selected_domains(native_positive),
                    selected_domains(native_negative), symmetric)
    source = data.source
    selected = tuple(set(integer_list(np.flatnonzero(source.flags['.select_' + name]
        & ~source.flags['.hide_' + name]).astype(np.int32))) if enabled else set()
        for name, enabled in zip(('vert', 'edge', 'poly'), mode, strict=True))
    rows: list[dict[int, tuple[int, ...]]] = [
        {},
        {e: (source.edges.item(e, 0), source.edges.item(e, 1)) for e in selected[1]},
        {f: tuple(integer_list(data.corners(f))) for f in selected[2]}]
    needed_rows = selected[0] | {v for domain in rows for row in domain.values() for v in row}
    needed = np.array(sorted(needed_rows), dtype=np.int32)
    images = [needed]
    missing = ('A selected vertex has no reciprocal visible mirror match. '
               + 'Reveal any hidden counterpart with Alt+H.')
    for mapping in maps.values():
        additions: list[Integers] = []
        for image in images:
            reflected = mapping[image]
            if (np.any(reflected < 0) or np.any(source.flags['.hide_vert'][reflected])
                    or not np.array_equal(mapping[reflected], image)):
                raise SymmetryError(missing)
            additions.append(reflected)
        images.extend(additions)
    # Axis order must not change an orbit. Refuse inconsistent topology maps atomically.
    for image in images:
        for mapping in maps.values():
            reflected = mapping[image]
            if np.any(reflected < 0) or not np.array_equal(mapping[reflected], image):
                raise SymmetryError(missing)
        for a in maps.values():
            for b in maps.values():
                if not np.array_equal(a[b[image]], b[a[image]]):
                    raise SymmetryError('The enabled symmetry axes disagree on selection matches.')
    visible = np.zeros(len(source.positions), dtype=np.bool_)
    visible[np.concatenate(images)] = True
    edge_visible: Flags = (np.all(visible[source.edges], axis=1) if mode[1]
                           else np.empty(0, dtype=np.bool_))
    edge_ids = np.flatnonzero(edge_visible)
    face_visible: Flags = (np.logical_and.reduceat(visible[source.corner_vertices],
        source.face_offsets[:-1]) if mode[2] and len(source.corner_vertices)
        else np.empty(0, dtype=np.bool_))
    face_ids = np.flatnonzero(face_visible)
    candidates = [
        {},
        {e: (source.edges.item(e, 0), source.edges.item(e, 1))
         for e in integer_list(edge_ids.astype(np.int32))}
        if mode[1] else {},
        {f: tuple(integer_list(data.corners(f))) for f in integer_list(face_ids.astype(np.int32))}
        if mode[2] else {}]
    transforms = [dict(zip(integer_list(needed), integer_list(image), strict=True))
                  for image in images] if mode[1] or mode[2] else []
    complete: Selection = (set(), set(), set())
    positive: Selection = (set(), set(), set())
    negative: Selection = (set(), set(), set())
    if selected[0]:
        selected_rows = np.searchsorted(needed, np.array(sorted(selected[0]), dtype=np.int32))
        vertex_images = np.stack(images)[:, selected_rows]
        all_ids: Integers = np.unique(vertex_images)
        order = all_ids.copy()
        for axis in reversed(maps):
            coordinate: FloatVector = source.positions[:, axis][order]
            order = order[np.argsort(coordinate, kind='stable')]
        ranks = np.empty(len(source.positions), dtype=np.int32)
        ranks[order] = np.arange(len(all_ids), dtype=np.int32)
        image_ranks = ranks[vertex_images]
        columns = np.arange(len(selected_rows))
        complete[0].update(integer_list(all_ids))
        positive[0].update(integer_list(vertex_images[np.argmax(image_ranks, axis=0), columns]))
        negative[0].update(integer_list(vertex_images[np.argmin(image_ranks, axis=0), columns]))
    for kind, (domain, name) in enumerate(zip(candidates, ('vert', 'edge', 'poly'), strict=True)):
        lookup: dict[tuple[int, ...], int] = {}
        ambiguous: set[tuple[int, ...]] = set()
        for index, key in zip(domain, cycle_keys(list(domain.values())), strict=True):
            if key in lookup:
                ambiguous.add(key)
            lookup[key] = index
        for index, vertices in rows[kind].items():
            if index in complete[kind]:
                continue
            orbit: set[int] = set()
            for key in cycle_keys([tuple(transform[v] for v in vertices)
                                   for transform in transforms]):
                other = lookup.get(key)
                if other is None or key in ambiguous or source.flags['.hide_' + name][other]:
                    raise SymmetryError('A selected element has no unique visible mirrored '
                                        + 'counterpart. Reveal any hidden counterpart with Alt+H.')
                orbit.add(other)
            def side(item: int) -> tuple[float, ...]:
                vertices = domain[item]
                return (*(sum(source.positions.item(v, axis) for v in vertices)/len(vertices)
                          for axis in maps), float(item))
            complete[kind].update(orbit)
            positive[kind].add(max(orbit, key=side))
            negative[kind].add(min(orbit, key=side))
    return Plan(complete, positive, negative, all(a == b for a, b in zip(complete, selected)))
