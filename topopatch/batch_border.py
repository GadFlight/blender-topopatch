"""Owned completed-patch surroundings, including cached fills and source correspondence."""
from collections.abc import Callable
from dataclasses import dataclass, replace
from functools import cached_property
import numpy as np
from mathutils import Vector
from mathutils.kdtree import KDTree
from .geometry_core import remaining_seconds
from .analysis_engine import (failure_details, NativeLocalRelaxation,NativeSourceMaps,NativeSourceConstraints,
                              current_engine,using_native)
from .batch_arrays import Flags, Floats, FloatVector, Integers, integer_list
from .batch_data import MeshData
from .batch_boundary import native_refusal
from . import batch_bands as bands
from . import batch_outward as outward
from . import batch_reflection as reflections
from . import batch_surroundings as surroundings
from . import batch_relaxation as relaxation
from . import geometry, physical_relax
from . import symmetry
from . import batch_constraints as constraints_input

type Counterpart = Callable[[int, int], int | None]


@dataclass(frozen=True)
class Correspondence:
    maps: tuple[tuple[int,Integers],...]
    originals: Integers | None = None
    owner: NativeSourceConstraints | None = None

    @cached_property
    def copies(self) -> dict[int,int]:
        return ({} if self.originals is None else
                {old:row for row,old in enumerate(integer_list(self.originals)) if old>=0})

    def __call__(self, vertex: int, axis: int) -> int | None:
        mapping = dict(self.maps)[axis]
        if self.originals is None:
            other = mapping.item(vertex)
            if other<0:
                raise symmetry.SymmetryError('The surroundings contain a vertex without a mirror.')
            return other
        old = self.originals.item(vertex)
        if old<0:
            return None
        other = mapping.item(old)
        return self.copies.get(other) if other>=0 else None


@dataclass(frozen=True)
class Scope:
    faces: tuple[int,...] | None
    layers: int
    move_boundary: bool
    axes: tuple[int,...]
    counterpart: Correspondence | None
    preserved: frozenset[int] | None
    ring: tuple[int,...] = ()
    interior: frozenset[int] = frozenset()
    nearby: frozenset[int] | None = None

    def capture(self, data: MeshData, deadline: float | None) -> 'Border':
        if self.faces is not None:
            return capture(data,self.faces,self.layers,self.move_boundary,deadline,self.axes,
                           self.counterpart,unchanged_invalid=self.preserved)
        return from_ring(data,self.ring,set(self.interior),self.layers,self.move_boundary,deadline,
            self.axes,self.counterpart,nearby=None if self.nearby is None else set(self.nearby),
            preserved=None if self.preserved is None else set(self.preserved))


def completed(data: MeshData, source: MeshData, rims: tuple[int,...], replaced: set[int],
              faces: tuple[int,...], layers: int, move_boundary: bool,
              maps: NativeSourceMaps, tangent: bool, replacement: bool,
              deadline: float | None, *, original_surface: bool = False) -> dict[int,Vector] | None:
    engine = current_engine() if using_native() else None
    if engine is None:
        return None
    current,original = data.native_regions(deadline),source.native_regions(deadline)
    assert current is not None and original is not None
    with geometry.native_call('relaxing the surroundings', refusal=native_refusal,
                              reflection=lambda error: symmetry.SymmetryError(str(error))):
        moved,failure = current.finish_surroundings(original,rims,replaced,faces,layers,
            move_boundary,maps,tangent,replacement,remaining_seconds(deadline),original_surface)
    if failure is not None:
        code,rows,distance = failure
        raise symmetry.projection_error(code,set(rows),distance)
    return {v:Vector(p) for v,p in moved}


def symmetry_refusal(error: ValueError) -> geometry.CircleRetry:
    """A border refusal: a symmetry error when the engine marked it so, else a retry."""
    if failure_details(error).symmetry:
        return symmetry.SymmetryError(str(error))
    return geometry.CircleRetry(str(error))


def folded(data: MeshData, faces: list[int], positions: Floats) -> set[int]:
    if not faces:
        return set()
    table = outward.PolygonTable([data.corners(f) for f in faces], np.empty(0, dtype=np.int32))
    return {faces[row] for row in table.final_failures(positions, None)}


def validate_coordinates(data: MeshData, positions: dict[int, Vector],
                         deadline: float | None = None) -> None:
    """Validate the original polygons beneath an uninstalled coordinate deformation."""
    context=data.native_regions(deadline)
    if context is not None:
        with geometry.native_call('checking the reshaped faces'):
            bad,damaged=context.validate_coordinates([(v,(p.x,p.y,p.z)) for v,p in positions.items()],
                remaining_seconds(deadline))
        if bad:
            raise geometry.PatchProblem.from_indices('This deformation would fold or collapse an '
                + 'existing face while keeping the original topology. '
                + 'No cuts or movement were applied. '
                + 'Try a gentler shape or a replacement operation.',bad)
        if damaged:
            raise geometry.CircleRetry('The original faces cannot safely represent this deformation '
                + 'without changing topology. No cuts or movement were applied. '
                + 'Try a gentler shape or a replacement operation.')
        return
    source = data.source.positions
    changed = np.array([v for v, p in positions.items() if (data.point(v)-p).length > 1e-10],
        dtype=np.int32)
    if not len(changed):
        return
    data.index()
    faces = integer_list(data.affected(changed))
    if not faces:
        return
    proposed = source.copy()
    for v, p in positions.items():
        proposed[v] = p.x, p.y, p.z
    table = outward.PolygonTable([data.corners(f) for f in faces], changed)
    bad = table.blocked(proposed, source, deadline)
    if bad:
        raise geometry.PatchProblem.from_indices('This deformation would fold or collapse an '
            + 'existing face while keeping the original topology. '
            + 'No cuts or movement were applied. '
            + 'Try a gentler shape or a replacement operation.', bad)
    if folded(data, faces, proposed):
        raise geometry.CircleRetry('The original faces cannot safely represent this deformation '
            + 'without changing topology. No cuts or movement were applied. '
            + 'Try a gentler shape or a replacement operation.')


@dataclass
class Border:
    data: MeshData
    ring: tuple[int, ...]
    movable: Integers
    nearby: tuple[int, ...]
    preserved: frozenset[int]
    reflection: reflections.Projector | None
    neighbors: dict[int, list[int]] | None = None
    native: NativeLocalRelaxation | None = None
    native_moving: tuple[int,...] = ()
    acquisition: Scope | None = None
    phase_input: tuple[constraints_input.PhaseConstraints,set[int]] | None = None

    def plan(self, deadline: float | None, tangent: bool,
             rejected: surroundings.Rejected | surroundings.Reference | None = None, *,
             original: tuple[MeshData,Integers] | None = None
             ) -> dict[int, Vector]:
        if self.native is not None and not using_native():
            if self.acquisition is None:
                raise ValueError('Prepared surroundings lost their fallback acquisition')
            fallback = self.acquisition.capture(self.data,deadline)
            if tuple(integer_list(self.movable))!=self.native_moving:
                fallback.movable = self.movable
            if self.reflection is not None:
                fallback.reflection = self.reflection
            if self.phase_input is not None:
                reflected,protected = self.phase_input
                fallback.phase(reflected,protected,deadline)
            return fallback.plan(deadline,tangent,rejected,original=original)
        if not len(self.movable):
            return {}
        data = self.data
        if (original is None and self.native is not None and self.reflection is None and self.neighbors is None
                and tuple(integer_list(self.movable))==self.native_moving
                and (rejected is None or isinstance(rejected,surroundings.Reference))):
            return surroundings.prepared_plan(self.native,self.ring,self.nearby,self.preserved,
                deadline,tangent,rejected,None if self.phase_input is None else
                self.phase_input[0].phase.originals)
        if original is None and (rejected is None or isinstance(rejected,surroundings.Reference)):
            result = surroundings.source_plan(data,self.movable,self.ring,self.nearby,
                self.preserved,self.neighbors,deadline,tangent,self.reflection,rejected)
            if result is not None:
                return result
        source = data.source.positions
        surface = None
        if original is not None:
            original_mesh,original_rows = original
            retained = original_rows[self.movable]
            original_mesh.index()
            incident = original_mesh.affected(np.asarray(retained[retained>=0],dtype=np.int32))
            if not len(incident):
                return {}
            original_faces = [original_mesh.corners(f) for f in integer_list(incident)]
            used = np.unique(np.concatenate(original_faces))
            cells = [np.searchsorted(used,face).astype(np.int32) for face in original_faces]
            surface = physical_relax.surface(original_mesh.source.positions[used],cells,deadline)
            if surface is None:
                return {}
        moving = integer_list(self.movable)
        affected = integer_list(data.affected(self.movable))
        neighbors = ([integer_list(data.neighbors(v)) for v in moving] if self.neighbors is None
                     else [self.neighbors[v] for v in moving])
        polygons = [data.corners(face) for face in affected]
        members = (() if self.reflection is None else tuple(self.reflection.source))
        scope = np.unique(np.concatenate((
            *polygons, self.movable,
            np.array([v for row in neighbors for v in row], dtype=np.int32),
            np.array(members, dtype=np.int32))))
        rows = {v: i for i, v in enumerate(integer_list(scope))}
        local = source[scope].copy()
        moving_rows = np.array([rows[v] for v in moving], dtype=np.int32)
        corners = [np.searchsorted(scope, face).astype(np.int32) for face in polygons]
        projector = self.reflection
        if projector is not None:
            projector = replace(projector,
                orbits={rows[v]: tuple((rows[other], mask) for other, mask in orbit) for v,
                        orbit in projector.orbits.items()},
                source={rows[v]: point for v, point in projector.source.items()},
                hidden={rows[v] for v in projector.hidden},
                open_rim={rows[v] for v in projector.open_rim},
                source_ids={rows[v]: key for v, key in projector.source_ids.items()},
                active=None if projector.active is None else {rows[v] for v in projector.active},
                boundary=None if projector.boundary is None else
                         {rows[v] for v in projector.boundary if v in rows},
                native_rows=None if projector.native_rows is None else
                            {rows[v]: row for v, row in projector.native_rows.items()})
        endpoints = data.source.edges[data.vertex_edges.gather(np.array(self.ring, dtype=np.int32))]
        delta: Floats = source[endpoints[:, 0]]-source[endpoints[:, 1]]
        lengths: FloatVector = np.asarray(np.linalg.norm(delta, axis=1), dtype=np.float32)
        scale = float(np.mean(lengths))
        def rejected_rows(proposal: dict[int, Vector]) -> set[int]:
            assert rejected is not None
            reject = rejected.reject if isinstance(rejected,surroundings.Reference) else rejected
            return {rows[v] for v in reject({scope.item(i): p for i, p in proposal.items()})
                    if v in rows}
        local_neighbors = [[rows[v] for v in row] for row in neighbors]
        result = surroundings.plan(local,moving_rows,local_neighbors,corners,
            scale*1e-5,tangent,deadline,projector,None if rejected is None else rejected_rows,surface)
        positions = {int(scope.item(v)): co for v, co in result.items()}
        proposed = source.copy()
        for vertex, co in positions.items():
            proposed[vertex] = co.x, co.y, co.z
        unchanged = {face for face in self.preserved
                     if np.array_equal(source[data.corners(face)], proposed[data.corners(face)])}
        if folded(data, sorted(set(self.nearby)-unchanged), proposed):
            raise geometry.CircleRetry('The attempted surface made part of a face turn backward '
                + 'relative to the rest of that face, or gave it zero area. '
                + 'Fewer surrounding layers may avoid it.')
        return positions

    def phase(self, reflected: constraints_input.PhaseConstraints, protected: set[int],
              deadline: float | None) -> None:
        """Retain surviving-source symmetry while new Circle rows stay independent."""
        engine = current_engine() if using_native() else None
        if engine is not None and self.native is not None:
            with geometry.native_call('planning symmetry', refusal=symmetry_refusal):
                repair = self.data.native_repair(deadline)
                context=self.data.native_regions(deadline)
                assert repair is not None and context is not None
                source=reflected.source.source_owner()
                maps:NativeSourceMaps=(source if source is not None and context.maps_source(source,True)
                                       else reflected.source.maps)
                owner,moving = self.native.phase_border(context,repair,maps,
                    reflected.phase.originals,reflected.phase.vertex_rows,
                    reflected.excluded,protected,sorted(reflected.boundary),
                    remaining_seconds(deadline))
            self.native,self.native_moving = owner,tuple(moving)
            self.movable = np.array(moving,dtype=np.int32)
            self.phase_input = reflected,set(protected)
            return
        self.data.index()
        hidden = self.data.hidden_geometry
        self.movable = np.array([v for v in integer_list(self.movable)
            if not any(other in protected or hidden.item(other) for other,_ in reflected.orbit(v))],
            dtype=np.int32)
        self.reflection = reflected.global_projection(integer_list(self.movable))


def prepare_native(data: MeshData, scope: Scope, deadline: float | None) -> Border | None:
    engine = current_engine() if using_native() else None
    if engine is None:
        return None
    with geometry.native_call('planning the surroundings', refusal=symmetry_refusal):
        context = data.native_regions(deadline)
        repair = data.native_repair(deadline)
        assert context is not None and repair is not None
        acquired = (tuple((axis,np.empty(0,dtype=np.int32)) for axis in scope.axes)
                if scope.counterpart is None else scope.counterpart.maps)
        originals = None if scope.counterpart is None else scope.counterpart.originals
        if tuple(axis for axis,_ in acquired)!=scope.axes:
            raise ValueError('Boundary axes differ from their correspondence maps')
        source=None if scope.counterpart is None else scope.counterpart.owner
        maps:NativeSourceMaps=(source if source is not None and context.maps_source(source,originals is not None)
                               else acquired)
        seconds = remaining_seconds(deadline)
        if scope.faces is None:
            owner,rim,moving,nearby,preserved = context.border_ring(repair,set(scope.ring),
                set(scope.interior),scope.layers,scope.move_boundary,maps,originals,
                None if scope.nearby is None else set(scope.nearby),set(scope.preserved or ()),seconds)
            rim = list(scope.ring)
        else:
            owner,rim,moving,nearby,preserved = context.border(repair,scope.faces,scope.layers,
                scope.move_boundary,maps,originals,scope.preserved,seconds)
        return Border(data,tuple(rim),np.array(moving,dtype=np.int32),tuple(nearby),
            frozenset(preserved),None,native=owner,native_moving=tuple(moving),acquisition=scope)


def capture(data: MeshData, faces: tuple[int, ...], layers: int, move_boundary: bool,
            deadline: float | None, axes: tuple[int, ...] = (),
            counterpart: Counterpart | None = None, *,
            unchanged_invalid: frozenset[int] | None = None) -> Border:
    """Resolve the complete scope and acquire mirrors before any numerical sweep.

    A retained counterpart callback is used only in this acquisition call. New vertices
    match reciprocally in the completed positions; surviving vertices prefer their
    original topology correspondence. The returned record retains neither callback nor
    source BMesh handles. Restored Mesh edges enter BMesh disks in array order.
    """
    if layers == 0 and not move_boundary:
        return Border(data, (), np.empty(0, dtype=np.int32), (), frozenset(), None)
    if counterpart is None or isinstance(counterpart,Correspondence):
        native = prepare_native(data,Scope(faces,layers,move_boundary,axes,counterpart,
                                           unchanged_invalid),deadline)
        if native is not None:
            return native
    data.index()
    source = data.source
    selected = np.zeros(len(source.face_offsets)-1, dtype=np.bool_)
    selected[list(faces)] = True
    included = selected[data.corner_faces]
    uses = np.bincount(source.corner_edges[included], minlength=len(source.edges))
    ring = tuple(integer_list(np.unique(source.edges[np.equal(uses, 1)].reshape(-1))))
    interior = set(integer_list(np.unique(source.corner_vertices[included])))-set(ring)
    nearby = set(integer_list(data.affected(np.array(ring, dtype=np.int32)))) | set(faces)
    preserved = (folded(data, sorted(nearby-set(faces)), source.positions)
                 if unchanged_invalid is None else set(unchanged_invalid)-set(faces))
    interior.update(v for face in preserved for v in integer_list(data.corners(face)))
    return from_ring(data, ring, interior, layers, move_boundary, deadline, axes, counterpart,
                     nearby=nearby, preserved=preserved)


def mirror_candidates(positions: Floats, scope: Integers, axes: tuple[int, ...]) -> KDTree:
    """A tree over every vertex that can mirror a scope vertex or one of its images.

    Queries ask for the reflection of a scope vertex or of an image already found within
    the tolerance, so every answer lies within the scope's bounding box reflected by some
    combination of the axes, widened by a tolerance per chained reflection. The whole-mesh
    tree cost 131 ms per mirrored relaxation on a 400k-vertex mesh; the candidate boxes
    hold a few thousand vertices.
    """
    rows = np.empty(0, dtype=np.int32)
    if len(scope) > 0:
        points: Floats = positions[scope]
        low: FloatVector = np.asarray(np.min(points, axis=0), dtype=np.float32)
        high: FloatVector = np.asarray(np.max(points, axis=0), dtype=np.float32)
        margin = np.float32(symmetry.MIRROR_DISTANCE*(len(axes)+2))
        inside: Flags = np.zeros(len(positions), dtype=np.bool_)
        for mask in range(1 << 3):
            if any(mask & (1 << axis) and axis not in axes for axis in range(3)):
                continue
            lower, upper = low.copy(), high.copy()
            for axis in axes:
                if mask & (1 << axis):
                    lower[axis], upper[axis] = -high[axis], -low[axis]
            boxed: Flags = np.asarray(np.all(
                np.logical_and( positions >= lower-margin, positions <= upper+margin),
                axis=1), dtype=np.bool_)
            inside = np.logical_or(inside, boxed)
        rows = np.flatnonzero(inside).astype(np.int32)
    tree = KDTree(len(rows))
    for row in integer_list(rows):
        tree.insert(
            Vector( (positions.item(row, 0), positions.item(row, 1), positions.item(row, 2))), row)
    tree.balance()
    return tree


def from_ring(data: MeshData, ring: tuple[int, ...], interior: set[int], layers: int,
              move_boundary: bool, deadline: float | None, axes: tuple[int, ...] = (),
              counterpart: Counterpart | None = None, *, nearby: set[int] | None = None,
              preserved: set[int] | None = None) -> Border:
    """Plan surroundings of an owned path or boundary, keeping explicit protected rows fixed."""
    if counterpart is None or isinstance(counterpart,Correspondence):
        native = prepare_native(data,Scope(None,layers,move_boundary,axes,counterpart,
            None if preserved is None else frozenset(preserved),ring,frozenset(interior),
            None if nearby is None else frozenset(nearby)),deadline)
        if native is not None:
            return native
    data.index()
    source = data.source
    nearby = (set(integer_list(data.affected(np.array(ring, dtype=np.int32))))
              if nearby is None else nearby)
    preserved = set() if preserved is None else preserved
    reached, movable = relaxation.grow(data, set(ring), interior, layers, move_boundary, deadline)
    if move_boundary and not bands.manifold(data, set(ring), deadline):
        raise geometry.CircleRetry('The boundary touches nonmanifold geometry. '
                                    + 'Keep Relax Boundary off, or repair those connections first.')
    tree: KDTree | None = None
    resolved: dict[tuple[int, int], int | None] = {}
    def positional(vertex: int, axis: int) -> int | None:
        nonlocal tree
        if tree is None:
            tree = mirror_candidates(source.positions, np.array(sorted(reached), dtype=np.int32),
                                     axes)
        found = tree.find_range(symmetry.reflected(data.point(vertex), 1 << axis),
                                symmetry.MIRROR_DISTANCE)
        return found[0][1] if len(found) == 1 else None
    def other(vertex: int, axis: int) -> int:
        key = vertex, axis
        if key not in resolved:
            geometry.check_deadline(deadline, 'planning symmetry')
            match = None if counterpart is None else counterpart(vertex, axis)
            if match is None:
                match = positional(vertex, axis)
                if match is not None and positional(match, axis) != vertex:
                    match = None
            resolved[key] = match
        match = resolved[key]
        if match is None:
            raise symmetry.SymmetryError('The surroundings contain a vertex without a mirror.')
        return match
    orbits: dict[int, tuple[tuple[int, int], ...]] = {}
    def orbit(vertex: int) -> tuple[tuple[int, int], ...]:
        if vertex not in orbits:
            members = [(vertex, 0)]
            for axis in axes:
                members.extend((other(v, axis), mask | (1 << axis)) for v, mask in tuple(members))
            by_mask = {mask: v for v, mask in members}
            if any(other(v, axis) != by_mask[mask ^ (1 << axis)] for v,
                   mask in members for axis in axes):
                raise symmetry.SymmetryError('The enabled symmetry axes give conflicting matches.')
            orbits[vertex] = tuple(members)
        return orbits[vertex]
    relaxation.protect(movable, set(ring), interior, move_boundary, data.hidden_geometry, orbit,
                       pin_hidden=True)
    projector = None
    if axes and movable:
        pending = {v for root in movable for v, _ in orbit(root)}
        projector = reflections.Projector({v: orbit(v) for v in pending},
            {v: data.point(v) for v in pending},
            {v for v in pending if data.hidden.item(v)},
            {v for v in pending if data.open_rim.item(v)}, {v: v for v in pending},
            symmetry.projection_error,
            lambda: geometry.check_deadline(deadline, 'planning symmetry'),
            symmetry.MIRROR_DISTANCE)
    return Border(data, ring, np.array(sorted(movable), dtype=np.int32), tuple(sorted(nearby)),
                  frozenset(preserved), projector)
