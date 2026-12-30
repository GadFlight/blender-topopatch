# SPDX-License-Identifier: CC0-1.0
"""Mirror selection orbits and preferred sides using owned topology and integer maps."""
from dataclasses import dataclass, field
import numpy as np
from .analysis_engine import NativeSelection
from .batch_arrays import AxisRows, MirrorRows
from .batch_data import (Domain, Flags, FloatVector, Integers, MeshData, SelectMode, cycle_keys,
                         integer_list)
from .symmetry import SymmetryError
from .batch_boundary import native_refusal
from .geometry_core import native_call


@dataclass
class Selection:
    """The rows selected in each domain."""
    vertices: set[int] = field(default_factory=set[int])
    edges: set[int] = field(default_factory=set[int])
    faces: set[int] = field(default_factory=set[int])

    def of(self, domain: Domain) -> set[int]:
        return {Domain.VERT:self.vertices,Domain.EDGE:self.edges,Domain.FACE:self.faces}[domain]

    def any(self) -> bool:
        return bool(self.vertices or self.edges or self.faces)

    @staticmethod
    def native(rows: NativeSelection) -> 'Selection':
        return Selection(set(rows.vertices),set(rows.edges),set(rows.faces))


@dataclass
class Plan:
    """Every image of the selected elements, the image of each on the positive and on the
    negative side of the mirror planes, and whether the selection already held every image."""
    complete: Selection
    positive: Selection
    negative: Selection
    symmetric: bool


def plan(data: MeshData, maps: dict[int, MirrorRows], mode: SelectMode) -> Plan:
    """Reflect selected elements, including centered elements, without geometric side guesses."""
    native = data.native_regions()
    if native is not None:
        with native_call('planning selection mirrors', refusal=native_refusal):
            planned = native.mirror_selection(
                tuple(AxisRows(axis, mapping.rows) for axis, mapping in maps.items()), mode)
        return Plan(Selection.native(planned.complete), Selection.native(planned.positive),
                    Selection.native(planned.negative), planned.symmetric)
    source = data.source
    def visible(domain: Domain) -> set[int]:
        if not mode.enabled(domain):
            return set()
        return set(integer_list(np.flatnonzero(source.flags['.select_'+domain.suffix]
            & ~source.flags['.hide_'+domain.suffix]).astype(np.int32)))
    selected = Selection(visible(Domain.VERT),visible(Domain.EDGE),visible(Domain.FACE))
    rows: dict[Domain, dict[int, tuple[int, ...]]] = {
        Domain.EDGE: {e: (source.edges.item(e, 0), source.edges.item(e, 1))
                      for e in selected.edges},
        Domain.FACE: {f: tuple(integer_list(data.corners(f))) for f in selected.faces}}
    needed_rows = selected.vertices | {v for domain in rows.values()
                                       for row in domain.values() for v in row}
    needed = np.array(sorted(needed_rows), dtype=np.int32)
    images = [needed]
    missing = ('A selected vertex has no reciprocal visible mirror match. '
               + 'Reveal any hidden counterpart with Alt+H.')
    def reflected(mapping: MirrorRows, image: Integers) -> Integers:
        """The partners of `image`, which must be its reciprocal reflection."""
        found = mapping.complete_images(image)
        if found is None:
            raise SymmetryError(missing)
        back = mapping.complete_images(found)
        if back is None or not np.array_equal(back, image):
            raise SymmetryError(missing)
        return found
    for mapping in maps.values():
        additions: list[Integers] = []
        for image in images:
            found = reflected(mapping, image)
            if np.any(source.flags['.hide_vert'][found]):
                raise SymmetryError(missing)
            additions.append(found)
        images.extend(additions)
    # Axis order must not change an orbit. Refuse inconsistent topology maps atomically.
    for image in images:
        for mapping in maps.values():
            _ = reflected(mapping, image)
        for a in maps.values():
            for b in maps.values():
                if not np.array_equal(a.images(b.images(image)), b.images(a.images(image))):
                    raise SymmetryError('The enabled symmetry axes disagree on selection matches.')
    visible_vertices = np.zeros(len(source.positions), dtype=np.bool_)
    visible_vertices[np.concatenate(images)] = True
    edge_visible: Flags = (np.all(visible_vertices[source.edges], axis=1) if mode.edges
                           else np.empty(0, dtype=np.bool_))
    edge_ids = np.flatnonzero(edge_visible)
    face_visible: Flags = (np.logical_and.reduceat(visible_vertices[source.corner_vertices],
        source.face_offsets[:-1]) if mode.faces and len(source.corner_vertices)
        else np.empty(0, dtype=np.bool_))
    face_ids = np.flatnonzero(face_visible)
    candidates: dict[Domain, dict[int, tuple[int, ...]]] = {
        Domain.EDGE: {e: (source.edges.item(e, 0), source.edges.item(e, 1))
                      for e in integer_list(edge_ids.astype(np.int32))} if mode.edges else {},
        Domain.FACE: {f: tuple(integer_list(data.corners(f)))
                      for f in integer_list(face_ids.astype(np.int32))} if mode.faces else {}}
    transforms = [dict(zip(integer_list(needed), integer_list(image), strict=True))
                  for image in images] if mode.edges or mode.faces else []
    complete, positive, negative = Selection(), Selection(), Selection()
    if selected.vertices:
        selected_rows = np.searchsorted(needed, np.array(sorted(selected.vertices),
                                                         dtype=np.int32))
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
        complete.vertices.update(integer_list(all_ids))
        positive.vertices.update(integer_list(vertex_images[np.argmax(image_ranks, axis=0),
                                                            columns]))
        negative.vertices.update(integer_list(vertex_images[np.argmin(image_ranks, axis=0),
                                                            columns]))
    for kind, domain in candidates.items():
        lookup: dict[tuple[int, ...], int] = {}
        ambiguous: set[tuple[int, ...]] = set()
        for index, key in zip(domain, cycle_keys(list(domain.values())), strict=True):
            if key in lookup:
                ambiguous.add(key)
            lookup[key] = index
        for index, vertices in rows[kind].items():
            if index in complete.of(kind):
                continue
            orbit: set[int] = set()
            for key in cycle_keys([tuple(transform[v] for v in vertices)
                                   for transform in transforms]):
                other = lookup.get(key)
                if (other is None or key in ambiguous
                        or source.flags['.hide_' + kind.suffix][other]):
                    raise SymmetryError('A selected element has no unique visible mirrored '
                                        + 'counterpart. Reveal any hidden counterpart with Alt+H.')
                orbit.add(other)
            def side(item: int) -> tuple[float, ...]:
                vertices = domain[item]
                return (*(sum(source.positions.item(v, axis) for v in vertices)/len(vertices)
                          for axis in maps), float(item))
            complete.of(kind).update(orbit)
            positive.of(kind).add(max(orbit, key=side))
            negative.of(kind).add(min(orbit, key=side))
    return Plan(complete, positive, negative, complete == selected)
