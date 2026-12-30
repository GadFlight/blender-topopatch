# SPDX-License-Identifier: CC0-1.0
"""Whole-graph exact reflection from captured arrays, retaining only integer maps."""
from collections.abc import Callable
from math import isfinite
from typing import TYPE_CHECKING
import numpy as np
from numpy.typing import NDArray
from mathutils import Vector
from mathutils.kdtree import KDTree
from . import adaptive_topology
from .geometry_core import remaining_seconds, native_call
from .analysis_engine import current_engine, using_native
from .batch_arrays import AxisMap, Maps, MirrorRows, UNPAIRED, Unpaired
from .batch_data import Floats, Integers, MeshData, frozen, integer_list
from .geometry import check_deadline
from .mesh_utils import RefusedInput

if TYPE_CHECKING:
    from .mesh_snapshot import Snapshot


def spatial_exact(reference: adaptive_topology.Patch, axes: tuple[int, ...], tolerance: float,
                  check: Callable[[], None], *, topology: Callable[[Integers], bool]
                  ) -> dict[int, Integers | None]:
    """Float32 source coordinates admit KDTree broad search and exact double filtering.

    The radius margin covers float32 KDTree distance/radius rounding; it never decides
    acceptance or uniqueness. Extreme scales retain the general double bucket search.
    `topology` accepts or rejects each complete spatial map.
    """
    if not isfinite(tolerance) or tolerance < 0:
        raise ValueError('Reflection tolerance must be finite and nonnegative')
    coordinates: NDArray[np.float64] = np.asarray(reference.points, dtype=np.float64)
    maximum: NDArray[np.float64] = np.asarray(np.max(np.abs(coordinates), initial=0.),
                                            dtype=np.float64)
    scale = maximum.item()
    if not np.all(np.isfinite(coordinates)):
        raise ValueError('Reflection coordinates must be finite')
    if scale > 1e15 or tolerance > 1e15 or (scale > 0 and scale < 1e-15):
        result = {axis: (None if (maps := adaptive_topology.reflection_maps(
            reference, (1 << axis,), tolerance, check)) is None else
            np.array(maps[0], dtype=np.int32)) for axis in axes}
        return {axis: rows if rows is None or topology(rows) else None
                for axis, rows in result.items()}
    tree = KDTree(len(reference.points))
    for row, point in enumerate(reference.points):
        if row % 256 == 0:
            check()
        tree.insert(point, row)
    tree.balance()
    result: dict[int, Integers | None] = {}
    radius = max(tolerance*1.00001, 1e-15)
    squared = tolerance*tolerance
    for axis in axes:
        mapping: list[int] = []
        for row, point in enumerate(reference.points):
            if row % 256 == 0:
                check()
            target = list(point)
            target[axis] = -target[axis]
            found: int | None = None
            ambiguous = False
            for candidate, (_, other, _) in enumerate(tree.find_range(target, radius)):
                if candidate % 256 == 0:
                    check()
                p = reference.points[other]
                if ((target[0]-p[0])**2 + (target[1]-p[1])**2
                        + (target[2]-p[2])**2 <= squared):
                    if found is not None:
                        ambiguous = True
                        break
                    found = other
            if found is None or ambiguous:
                break
            mapping.append(found)
        rows = np.array(mapping, dtype=np.int32)
        result[axis] = rows if len(mapping) == len(reference.points) and topology(rows) else None
    check()
    return result


def topology_check(source: 'Snapshot', check: Callable[[], None]) -> Callable[[Integers], bool]:
    """Compare exact canonical face/edge rows in bulk, without Python polygon sets."""
    sizes = np.diff(source.face_offsets)
    groups: list[tuple[Integers, np.ndarray[tuple[int], np.dtype[np.void]]]] = []
    rows: list[Integers] = [source.edges]
    for size in integer_list(np.unique(sizes)):
        check()
        starts = source.face_offsets[:-1][np.equal(sizes, size)]
        rows.append(source.corner_vertices[starts[:, None]+np.arange(size)])
    for vertices in rows:
        check()
        if len(vertices) == 0:
            continue
        width = vertices.size//len(vertices)
        row_type = np.dtype(f'V{width*4}')
        keys = np.sort(vertices, axis=1).view(row_type).reshape(-1)
        groups.append((vertices, np.sort(keys)))
    def matches(mapping: Integers) -> bool:
        for vertices, keys in groups:
            check()
            for start in range(0, len(vertices), 4096):
                check()
                mapped = np.sort(mapping[vertices[start:start+4096]], axis=1).view(
                    keys.dtype).reshape(-1)
                indices = np.searchsorted(keys, mapped)
                if np.any(indices >= len(keys)) or not np.array_equal(keys[indices], mapped):
                    return False
        return True
    return matches


def refuse_unplaced(positions: Floats, problem: str) -> None:
    """Refuse a mesh with vertices whose positions are not finite, naming them."""
    broken = np.flatnonzero(~np.isfinite(positions).all(axis=1))
    if len(broken):
        refusal = RefusedInput(f'{len(broken)} vertices of this mesh have positions that are not numbers{problem}')
        refusal.vertices = tuple(broken.item(i) for i in range(len(broken)))
        raise refusal


def geometric_maps(data: MeshData, axes: tuple[int, ...], tolerance: float,
                   deadline: float | None) -> Maps:
    """Reciprocal spatial matching with loose reach and connected ambiguity resolution.

    KDTree supplies spatial queries only; positions, edge lengths and neighborhoods
    come from retained BTR. Hidden vertices participate in matching, as in the legacy
    geometric contract; the consumer decides whether a proposed orbit may move them.
    """
    check_deadline(deadline, 'matching mirrored topology')
    if any(axis not in (0, 1, 2) for axis in axes) or not isfinite(tolerance) or tolerance < 0:
        raise ValueError('Invalid geometric matching options')
    if len(axes) == 0:
        return ()
    # Both engines reject non-finite rows; KDTree queries would silently skip them.
    refuse_unplaced(data.source.positions,', so Mirror cannot pair them. '
                    + 'Move or delete the marked vertices, or turn Mirror off.')
    native = data.native_regions(deadline)
    if native is not None:
        with native_call('matching mirrored topology'):
            owner = native.geometric_constraints(axes, tolerance,
                remaining_seconds(deadline))
        check_deadline(deadline, 'matching mirrored topology')
        maps=tuple(AxisMap(view.axis,MirrorRows(np.frombuffer(view.rows,dtype=np.int32)))
                   for view in owner.maps_view())
        data.bind_source_maps(maps,owner)
        return maps
    source = data.source
    points: list[Vector] = []
    tree = KDTree(len(source.positions))
    for row in range(len(source.positions)):
        if row % 1024 == 0:
            check_deadline(deadline, 'matching mirrored topology')
        point = Vector((source.positions.item(row, 0), source.positions.item(row, 1),
                        source.positions.item(row, 2)))
        points.append(point)
        tree.insert(point, row)
    tree.balance()
    data.index()
    edges = source.edges
    delta: NDArray[np.float64] = (source.positions[edges[:, 0]].astype(np.float64)
                                 - source.positions[edges[:, 1]])
    squared: NDArray[np.float64] = delta[:, 0]**2 + delta[:, 1]**2 + delta[:, 2]**2
    lengths: NDArray[np.float64] = np.sqrt(squared)
    reach: NDArray[np.float64] = np.full(len(points), np.inf, dtype=np.float64)
    np.minimum.at(reach, edges.reshape(-1), np.repeat(lengths * .25, 2))
    reach[~np.isfinite(reach)] = 0
    neighbors: dict[int, set[int]] = {}

    def adjacent(vertex: int) -> set[int]:
        if vertex not in neighbors:
            rows = edges[data.vertex_edges.at(vertex)].reshape(-1)
            neighbors[vertex] = set(integer_list(rows)) - {vertex}
        return neighbors[vertex]

    result: list[AxisMap] = []
    for axis in axes:
        memo: dict[int, int | None] = {}

        def candidates(vertex: int) -> list[int]:
            check_deadline(deadline, 'matching mirrored topology')
            target = points[vertex].copy()
            target[axis] = -target[axis]
            within = tree.find_range(target, tolerance)
            found = [row for _, row, _ in within]
            if len(found) > 1:
                reflected = tuple(target)
                exact = [row for point, row, _ in within if tuple(point) == reflected]
                if len(exact) == 1:
                    return exact
            if len(found) > 0 or reach[vertex] <= tolerance:
                return found
            return [row for _, row, _ in tree.find_range(target, reach.item(vertex))]

        for start in range(len(points)):
            check_deadline(deadline, 'matching mirrored topology')
            if start in memo:
                continue
            found = candidates(start)
            if len(found) <= 1:
                memo[start] = found[0] if len(found) == 1 else None
                continue
            ambiguous = {start: found}
            order = [start]
            for vertex in order:
                for neighbor in adjacent(vertex):
                    if neighbor in ambiguous or neighbor in memo:
                        continue
                    found = candidates(neighbor)
                    if len(found) <= 1:
                        memo[neighbor] = found[0] if len(found) == 1 else None
                    else:
                        ambiguous[neighbor] = found
                        order.append(neighbor)
            queue = list(order)
            while len(queue) > 0:
                check_deadline(deadline, 'matching mirrored topology')
                vertex = queue.pop()
                if vertex in memo:
                    continue
                mirrored = {m for n in adjacent(vertex) if (m := memo.get(n)) is not None}
                if len(mirrored) == 0:
                    continue
                fitting = [c for c in ambiguous[vertex] if mirrored <= adjacent(c)]
                if len(fitting) == 1:
                    memo[vertex] = fitting[0]
                    queue.extend(n for n in adjacent(vertex) if n in ambiguous and n not in memo)
            for vertex in order:
                if vertex not in memo:
                    memo[vertex] = None
        pairs = [(vertex, other) for vertex, other in memo.items()
                 if other is not None and memo.get(other) == vertex]
        result.append(AxisMap(axis, MirrorRows.partial(len(points),
            np.array([v for v, _ in pairs], dtype=np.int32),
            np.array([w for _, w in pairs], dtype=np.int32))))
    check_deadline(deadline, 'matching mirrored topology')
    return tuple(result)


def complete_topology(data: MeshData, axis: int, topology: MirrorRows, tolerance: float,
                      deadline: float | None) -> MirrorRows:
    """Fill undecoded reciprocal pairs only when every incident edge and face corresponds."""
    hidden=data.source.flags['.hide_vert'].astype(bool)
    unmatched=~topology.matched()
    if not np.any(unmatched&~hidden):
        return topology
    geometric=geometric_maps(data,(axis,),tolerance,deadline)[0].map
    ids=np.arange(len(topology),dtype=np.int32)
    other=geometric.partner_or_self()
    agreed=geometric.reciprocal()&(unmatched|topology.agrees(geometric))
    proven=agreed&agreed[other]
    proof=MirrorRows.partial(len(topology),ids[proven],other[proven])
    missing=unmatched&unmatched[other]&proven&~hidden&~hidden[other]
    candidates=integer_list(ids[missing & (ids<=other)])
    native=data.native_input() if using_native() else None
    accepted: list[int]
    if native is not None:
        with native_call('checking local topology mirror pairs'):
            accepted=native.local_mirror_pairs(proof.rows,candidates,remaining_seconds(deadline))
    else:
        data.index()
        def star(v: int, reflect: bool) -> list[tuple[int,...]] | None:
            """The sorted neighbor and face rings of `v`, reflected by the proof; None when
            the proof leaves a neighbor unpaired."""
            def mapped(i: int) -> int | Unpaired:
                return proof.get(i) if reflect else i
            rows: list[tuple[int | Unpaired,...]]=[(mapped(i),) for i in integer_list(data.neighbors(v))]
            for f in integer_list(data.vertex_faces.at(v)):
                ring=integer_list(data.corners(f))
                if reflect:
                    ring.reverse()
                k=ring.index(v)
                rows.append(tuple(mapped(i) for i in ring[k:]+ring[:k]))
            complete=[tuple(i for i in row if i is not UNPAIRED) for row in rows]
            if any(len(row)!=len(full) for row,full in zip(complete,rows,strict=True)):
                return None
            return sorted(complete)
        accepted=[]
        for v in candidates:
            check_deadline(deadline,'checking local topology mirror pairs')
            partner=proof.get(v)
            if partner is not UNPAIRED and star(v,True)==star(partner,False):
                accepted.append(v)
    rows=np.array(accepted,dtype=np.int32)
    return topology.with_pairs(rows,proof.images(rows))


def exact_maps(data: MeshData, axes: tuple[int, ...], tolerance: float,
               deadline: float | None) -> dict[int, MirrorRows | None]:
    """None means this axis needs Blender's topology correspondence, never a partial proof."""
    check_deadline(deadline, 'matching mirrored topology')
    engine = current_engine() if using_native() else None
    source = data.source
    native = data.native_input() if engine is not None else None
    reference: adaptive_topology.Patch | None = None
    if native is None:
        # Spatial search reads captured coordinates; topology is compared in bulk below.
        points: Floats = source.positions
        coordinates = tuple((x, y, z) for x, y, z in points.tolist())
        reference = adaptive_topology.Patch(len(points), coordinates, ())
    result: dict[int, MirrorRows | None] = {}
    def check() -> None:
        check_deadline(deadline, 'matching mirrored topology')
    python_maps = (spatial_exact(reference, axes, tolerance, check,
                                topology=topology_check(source, check))
                   if reference is not None else {})
    packed_maps: list[bytes | None] | None = None
    if engine is not None and native is not None:
        with native_call('matching mirrored topology'):
            packed_maps = engine.mesh_reflection_maps(native,tuple(1 << axis for axis in axes),
                tolerance,remaining_seconds(deadline))
    for index,axis in enumerate(axes):
        check()
        if packed_maps is not None:
            packed = packed_maps[index]
            mapping = None if packed is None else np.frombuffer(packed,dtype=np.int32)
        else:
            assert reference is not None
            mapping = python_maps[axis]
        check()
        if mapping is None:
            result[axis] = None
            continue
        # An exact map pairs every row. Whole-map filtering is cheaper than asking Python
        # about each pair.
        hidden = source.flags['.hide_vert']
        kept = ~np.logical_or(hidden, hidden[mapping])
        if np.all(kept):
            result[axis] = MirrorRows(frozen(mapping) if mapping.flags.writeable else mapping)
        else:
            rows = np.flatnonzero(kept).astype(np.int32)
            result[axis] = MirrorRows.partial(len(mapping), rows, mapping[rows])
    return result
