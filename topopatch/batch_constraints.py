# SPDX-License-Identifier: CC0-1.0
"""Owned symmetry constraints for fixed targets and iterative source-geometry repair."""
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field, replace
from math import fsum
from typing import Never
import numpy as np
from mathutils import Vector
from mathutils.kdtree import KDTree
from .geometry_core import remaining_seconds
from .batch_arrays import Integers, integer_list, frozen
from .batch_splice import Phase
from .batch_data import CoordinatePlan, MeshData, placed
from .analysis_engine import (failure_details, Engine, NativeSourceConstraints, NativeSourceMaps,
                              current_engine, using_native,
                              PROJECTION_HIDDEN_MOVED)
from .batch_reflection import Projector
from . import batch_outward as outward
from . import geometry
from . import symmetry
from .batch_boundary import native_refusal
from .batch_arrays import immutable


@dataclass
class Constraints:
    data: MeshData
    maps: tuple[tuple[int, Integers], ...]
    deadline: float | None
    correspondence: outward.Reflections = field(init=False)
    _owner: NativeSourceConstraints | None = field(default=None,init=False,repr=False)
    _owner_engine: Engine | None = field(default=None,init=False,repr=False)
    _owner_data: MeshData | None = field(default=None,init=False,repr=False)
    _owner_maps: tuple[tuple[int,Integers],...] | None = field(default=None,init=False,repr=False)

    def __post_init__(self) -> None:
        self.correspondence = outward.Reflections(self.maps)

    @classmethod
    def from_owner(cls,data:MeshData,owner:NativeSourceConstraints,deadline:float | None)->'Constraints':
        maps=tuple((axis,np.frombuffer(buffer,dtype=np.int32))
                   for axis,buffer in owner.maps_view())
        result=cls(data,maps,deadline)
        result._owner,result._owner_engine,result._owner_data,result._owner_maps=(
            owner,current_engine(),data,maps)
        data.bind_source_maps(maps,owner)
        return result

    def seconds(self) -> float | None:
        return remaining_seconds(self.deadline)

    def source_owner(self) -> NativeSourceConstraints | None:
        engine=current_engine() if using_native() else None
        if engine is None:
            return None
        if (self._owner is None or self._owner_engine is not engine or
                self._owner_data is not self.data or self._owner_maps is not self.maps
                or any(rows.dtype!=np.int32 or rows.shape!=(len(self.data.source.positions),)
                       or not immutable(rows) for _,rows in self.maps)):
            with geometry.native_call('preparing source symmetry'):
                source=self.data.native_regions(self.deadline)
                assert source is not None
                self._owner=(self.data.source_map_owner(self.maps)
                             or source.source_constraints(self.maps,self.seconds()))
            self._owner_engine,self._owner_data,self._owner_maps=engine,self.data,self.maps
            self.data.bind_source_maps(self.maps,self._owner)
        return self._owner

    def refused(self,error:ValueError) -> Never:
        engine=current_engine()
        assert engine is not None
        details = failure_details(error)
        root = details.source_reflection_vertex
        if root is not None:
            _=self.correspondence.orbit(root)
            raise ValueError('Native correspondence disagreed with its source diagnostic') from error
        failure=details.projection_failure
        if failure is not None:
            code,vertices,distance=failure
            raise symmetry.projection_error(code,set(vertices),distance) from error
        rows=details.constraint_rows
        if rows is not None:
            raise symmetry.SymmetryError(str(error),f'Face vertex rows: {rows!r}') from error
        if isinstance(error,engine.SolveError):
            raise native_refusal(error) from error
        if isinstance(error,engine.ReflectionError):
            raise geometry.native_reflection_failure(error) from error
        raise error

    def native_maps(self) -> NativeSourceMaps:
        # The planning call validates raw maps itself. Reuse an existing owner
        # without starting a separate Rust preparation call to create one.
        owner=self.data.source_map_owner(self.maps)
        return self.maps if owner is None else owner

    def orbit(self, vertex: int) -> tuple[tuple[int, int], ...]:
        geometry.check_deadline(self.deadline, 'planning symmetry')
        return self.correspondence.orbit(vertex)

    def counterpart(self, vertex: int, axis: int) -> int:
        """Return the requested axis from the validated complete reflection orbit."""
        return dict((mask, other) for other, mask in self.orbit(vertex))[1 << axis]

    def checked_plan(self, plan: CoordinatePlan) -> CoordinatePlan:
        if not self.maps:
            return plan
        return CoordinatePlan.from_positions(self.checked(plan.vectors()))

    def point(self, vertex: int) -> Vector:
        return self.data.point(vertex)

    def projector(self, roots: list[int]) -> Projector:
        """Capture complete source-row orbits."""
        pending = dict.fromkeys(v for root in roots for v, _ in self.orbit(root))
        self.data.index()
        return Projector(
            { v: tuple((other, mask) for other, mask in self.orbit(v)) for v in pending},
            {v: self.point(v) for v in pending}, {v for v in pending if self.data.hidden.item(v)},
            {v for v in pending if self.data.open_rim.item(v)}, {v: v for v in pending},
            symmetry.projection_error,
            lambda: geometry.check_deadline(self.deadline, 'planning symmetry'),
            symmetry.MIRROR_DISTANCE)

    def capture(self, rows: list[int], roots: list[int]) -> Projector:
        projector = self.projector(roots)
        rows.extend(sorted(projector.source.keys()-set(rows)))
        return projector.remap({v: i for i, v in enumerate(rows)})

    def project(self, positions: dict[int, Vector], *, strict: bool = False) -> None:
        owner=self.source_owner()
        if owner is not None:
            with geometry.native_call('projecting source symmetry', handle=self.refused):
                result=owner.project([(v,(p.x,p.y,p.z)) for v,p in positions.items()],
                                     strict,False,self.seconds())
                positions.update((v,Vector(p)) for v,p in result)
            return
        if not self.maps:
            self.data.index()
            rows = np.array(list(positions),dtype=np.int32)
            hidden = rows[self.data.hidden[rows]]
            offending = {
                v for v in integer_list(hidden) if (positions[v]-self.point(v)).length>1e-7}
            if offending:
                raise symmetry.projection_error(PROJECTION_HIDDEN_MOVED,offending,0.)
            return
        projector = self.projector(list(positions))
        _ = projector.project(positions, list(positions), strict=strict)

    def invariants(self, ring: Sequence[int],
                   faces: set[int]) -> tuple[tuple[int, dict[int, int]], ...]:
        vertices = set(ring) | {v for face in faces for v in integer_list(self.data.corners(face))}
        images = {v: dict((mask, other) for other, mask in self.orbit(v)) for v in vertices}
        keys = {frozenset(integer_list(self.data.corners(f))) for f in faces}
        return tuple((mask, {v: images[v][mask] for v in vertices})
            for mask in images[ring[0]] if mask
            and {images[v][mask] for v in ring} == set(ring)
            and all(frozenset(images[v][mask] for v in key) in keys for key in keys))


    def protected(self, vertices: Iterable[int]) -> set[int]:
        """Pin complete orbits when any member touches hidden geometry."""
        self.data.index()
        return {v for v in vertices if any(self.data.hidden_geometry.item(other) for other,
                                           _ in self.orbit(v))}

    def boundary_masks(self, ring: Sequence[int]) -> tuple[int, ...]:
        members = set(ring)
        images = {v: {mask: other for other, mask in self.orbit(v)} for v in ring}
        return tuple(
            mask for mask in images[ring[0]] if mask and {images[v][mask] for v in ring} == members)

    def ring_positions(self, ring: Sequence[int], initial: dict[int, Vector]) -> dict[int, Vector]:
        """Average only complete self-reflections; separate images keep their own shape."""
        members = set(ring)
        images = {v: {mask: other for other, mask in self.orbit(v)} for v in ring}
        masks = [mask for mask in images[ring[0]] if all(images[v][mask] in members for v in ring)]
        return {v: Vector(tuple(fsum(symmetry.reflected(
            placed(self, images[v][mask], initial),
            mask)[axis] for mask in masks)/len(masks)
            for axis in range(3))) for v in ring}


    def check_ring(self, ring: Sequence[int], masks: tuple[int, ...],
                   positions: dict[int, Vector]) -> None:
        if not masks:
            return
        tree = KDTree(len(ring))
        for i, v in enumerate(ring):
            tree.insert(placed(self, v, positions), i)
        tree.balance()
        offending: set[int] = set()
        example: tuple[int, int, Vector] | None = None
        for mask in masks:
            for v in ring:
                target = symmetry.reflected(placed(self, v, positions), mask)
                if not tree.find_range(target, symmetry.MIRROR_DISTANCE):
                    offending.add(v)
                    if example is None:
                        example = v, mask, target
        if offending:
            subject = 'One vertex has' if len(offending)==1 else f'{len(offending)} vertices have'
            error = geometry.PatchProblem.from_indices(
                f'{subject} no matching reflected position on the fixed borders. '
                + 'Show Problem Vertices marks where the borders differ. Align the borders or '
                + 'enable Ignore Symmetry.', offending)
            assert example is not None
            vertex, mask, target = example
            _, nearest, distance = tree.find(target)
            if nearest is not None and distance is not None:
                axes = ' and '.join(label for axis,label in enumerate('XYZ') if mask & (1 << axis))
                error.diagnostic = (f'After reflection across {axes}, vertex {vertex} is '
                    + f'{distance:.6e} mesh units from the nearest border vertex {ring[nearest]}. '
                    + f'The allowed gap is {symmetry.MIRROR_DISTANCE:.6e} mesh units.')
            raise error


    def checked(self, positions: dict[int, Vector]) -> dict[int, Vector]:
        """Close a changed proposal and validate its complete reflected face neighborhood."""
        if not self.maps:
            return positions
        owner=self.source_owner()
        if owner is not None:
            with geometry.native_call('checking source deformation', handle=self.refused):
                return {v:Vector(p) for v,p in owner.project(
                    [(v,(p.x,p.y,p.z)) for v,p in positions.items()],True,True,self.seconds())}
        targets = {v: p.copy() for v, p in positions.items() if (p-self.point(v)).length > 1e-10}
        self.project(targets, strict=True)
        if not targets:
            return targets
        self.data.index()
        vertices = np.array(sorted(targets), dtype=np.int32)
        faces = self.data.affected(vertices)
        if not len(faces):
            return targets
        table = outward.PolygonTable([self.data.corners(f) for f in integer_list(faces)], vertices)
        reference = self.data.source.positions
        proposed = reference.copy()
        for v, p in targets.items():
            proposed[v] = p.x, p.y, p.z
        bad = table.final_failures(proposed, self.deadline)
        if bad:
            rows = integer_list(table.polygons[bad[0]])
            raise symmetry.SymmetryError(
                'The complete symmetric deformation would cross or ' + 'collapse an existing face.',
                f'Face vertex rows: {rows!r}')
        return targets


    def nearby_images(self, ring: Sequence[int]) -> dict[int, dict[int, int] | None]:
        """Acquire optional correspondence for adjacent boundary-adaptation candidates."""
        self.data.index()
        faces = self.data.affected(np.array(ring, dtype=np.int32))
        if len(faces) == 0:
            return {}
        vertices = np.unique(np.concatenate([self.data.corners(f) for f in integer_list(faces)]))
        result: dict[int, dict[int, int] | None] = {}
        for v in integer_list(vertices):
            try:
                result[v] = {mask: other for other, mask in self.orbit(v)}
            except symmetry.SymmetryError:
                result[v] = None
        return result


@dataclass
class PhaseConstraints:
    """Project surviving source vertices in a composed phase; created rows stay independent.

    Phase row IDs are used throughout. Only capture translates them to a solver's local
    rows; diagnostic IDs continue to name the original source.
    """
    source: Constraints
    phase: Phase
    excluded: set[int]
    boundary: set[int]
    deadline: float | None
    current: Constraints | None = field(default=None, init=False)

    def constraints(self) -> Constraints:
        if self.current is None or self.current.data is not self.phase.data:
            originals = self.phase.originals
            retained = originals >= 0
            rows = np.flatnonzero(retained).astype(np.int32)
            maps: list[tuple[int, Integers]] = []
            for axis, source in self.source.maps:
                values = np.full(len(originals), -1, dtype=np.int32)
                matches = source[originals[retained]]
                matched = matches >= 0
                values[rows[matched]] = self.phase.vertex_rows[matches[matched]]
                maps.append((axis, frozen(values)))
            self.current = Constraints(self.phase.data, tuple(maps), self.deadline)
        return self.current

    def active(self, row: int) -> bool:
        old = self.phase.originals.item(row)
        return old >= 0 and old not in self.excluded

    def orbit(self, row: int) -> tuple[tuple[int, int], ...]:
        if not self.active(row):
            return ((row, 0),)
        old = self.phase.originals.item(row)
        result = tuple((self.phase.vertex_rows.item(other), mask) for other,
                       mask in self.source.orbit(old))
        if any(other < 0 for other, _ in result):
            raise symmetry.SymmetryError('The circle overlaps a mirrored interior being replaced.')
        return result

    def global_projection(self, roots: list[int]) -> Projector:
        active = [row for row in roots if self.active(row)]
        for row in active:
            _ = self.orbit(row)
        projector = self.constraints().projector(active)
        return replace(projector,
                       source_ids={v: self.phase.originals.item(v) for v in projector.source},
                       active=set(projector.source), boundary=self.boundary)

    def capture(self, rows: list[int], roots: list[int]) -> Projector:
        projector = self.global_projection(roots)
        rows.extend(sorted(projector.source.keys()-set(rows)))
        return projector.remap({v: i for i, v in enumerate(rows)})
