"""Native-compatible edge-mode contraction for inner Circle rings on owned topology."""
from dataclasses import dataclass
from collections.abc import Callable
from math import atan2, cos, sin, tau
from mathutils import Vector
import numpy as np
from .geometry_core import remaining_seconds
from .batch_data import MeshData, Flags, integer_list
from .batch_diffusion import Context as Diffusion
from . import geometry
from .analysis_engine import current_engine, using_native


def targets(data: MeshData, faces: list[int], ring: list[int], positions: dict[int, Vector],
            deadline: float | None, diffusion: Diffusion) -> int:
    """Space concentric rings and solve the remaining interior using retained source rows."""
    geometry.check_deadline(deadline, 'distributing inner rings')
    mesh = data.native_input()
    engine = current_engine() if using_native() else None
    if engine is not None and mesh is not None:
        flags = data.source.flags
        with geometry.native_call('distributing inner rings', failure=True):
            moved,count = mesh.inner_targets(
                faces, ring, [(v,(p.x,p.y,p.z)) for v,p in positions.items()],
                flags['.hide_vert'].view(np.uint8), flags['.hide_edge'].view(np.uint8),
                flags['.hide_poly'].view(np.uint8),
                remaining_seconds(deadline))
        positions.update((v,Vector(p)) for v,p in moved)
        return count
    contraction = Contraction.capture(data, faces)
    rows = integer_list(
        np.unique( data.source.corner_vertices[ contraction.faces[data.corner_faces]]))
    diffusion.owned_rows(data, rows, deadline)
    neighbors = diffusion.neighbors(rows)
    source = data.source.positions
    original = {i: Vector(tuple(source.item(i, axis) for axis in range(3))) for i in rows}
    layers = contraction.layers(ring,
                                lambda: geometry.check_deadline(deadline, 'finding inner rings'))
    try:
        radius = space(original, neighbors, ring, positions, layers,
                       lambda: geometry.check_deadline(deadline, 'spacing inner rings'))
    except Disconnected as error:
        raise geometry.CircleRetry(str(error)) from error
    positions.update(diffusion.distribute(data, rows, positions, radius*1e-7, deadline))
    return len(layers)


class Disconnected(ValueError):
    """The captured interior has no edge route from the fixed boundary."""


@dataclass
class Contraction:
    data: MeshData
    edges: Flags
    faces: Flags

    @classmethod
    def capture(cls, data: MeshData, faces: list[int]) -> 'Contraction':
        data.index_edges()
        selected = np.zeros(len(data.source.face_offsets)-1, dtype=np.bool_)
        selected[faces] = True
        edges = np.zeros(len(data.source.edges), dtype=np.bool_)
        edges[data.source.corner_edges[selected[data.corner_faces]]] = True
        return cls(data, edges, selected)

    def shrink(self) -> None:
        """Mirror region_extend(use_contract, face_step) plus EDGE selection flush.

        This is Blender's bmo_utils.cc / bmesh_marking.cc selection contract, not a
        geometric inset. Hidden supporting faces and unselected wires still matter.
        Native parity tests guard this version-sensitive boundary.
        """
        source = self.data.source
        selected = np.zeros(len(source.positions), dtype=np.bool_)
        selected[source.edges[self.edges].reshape(-1)] = True
        exposed = np.zeros(len(source.positions), dtype=np.bool_)
        exposed[source.corner_vertices[~self.faces[self.data.corner_faces]]] = True
        wires = np.equal(np.diff(self.data.edge_faces.offsets), 0) & ~self.edges
        exposed[source.edges[wires].reshape(-1)] = True
        marked = selected & exposed
        self.edges &= ~np.any(marked[source.edges], axis=1)
        uses = np.bincount(self.data.corner_faces, weights=self.edges[source.corner_edges],
                           minlength=len(self.faces))
        self.faces = np.equal(uses, np.diff(source.face_offsets)) & ~source.flags['.hide_poly']

    def ring(self) -> list[int] | None:
        """The single closed, manifold, visible boundary of the contracted faces, if one exists."""
        source = self.data.source
        uses = np.bincount(source.corner_edges, weights=self.faces[self.data.corner_faces],
                           minlength=len(source.edges))
        boundary = set(integer_list(np.flatnonzero(
            self.edges & ~source.flags['.hide_edge'] & (uses < 2)).astype(np.int32)))
        incident: dict[int, set[int]] = {}
        for edge in boundary:
            for vertex in (int(source.edges.item(edge, 0)), int(source.edges.item(edge, 1))):
                incident.setdefault(vertex, set()).add(edge)
        tips = [v for v, linked in incident.items() if len(linked) == 1]
        while tips:
            linked = incident[tips.pop()]
            if len(linked) != 1:
                continue
            edge = next(iter(linked))
            if uses.item(edge) > 0:
                continue
            boundary.remove(edge)
            for vertex in (int(source.edges.item(edge, 0)), int(source.edges.item(edge, 1))):
                incident[vertex].remove(edge)
                if len(incident[vertex]) == 1:
                    tips.append(vertex)
        neighbors: dict[int, list[int]] = {}
        for edge in sorted(boundary):
            faces = self.data.edge_faces.at(edge)
            if len(faces) not in (1, 2):
                return None
            if np.any(source.flags['.hide_poly'][faces]):
                return None
            a, b = (int(source.edges.item(edge, 0)), int(source.edges.item(edge, 1)))
            neighbors.setdefault(a, []).append(b)
            neighbors.setdefault(b, []).append(a)
        if len(neighbors) < 3 or any(len(n) != 2 for n in neighbors.values()):
            return None
        start = min(neighbors)
        ring, visited = [start], {start}
        previous, current = start, min(neighbors[start])
        while current != start:
            if current in visited:
                return None
            ring.append(current)
            visited.add(current)
            previous, current = current, next(v for v in neighbors[current] if v != previous)
        if len(ring) != len(neighbors):
            return None
        return ring

    def layers(self, boundary: list[int], check: Callable[[], None]) -> list[list[int]]:
        assigned = set(boundary)
        layers: list[list[int]] = []
        while True:
            check()
            self.shrink()
            inner = self.ring()
            if inner is None or assigned.intersection(inner):
                break
            layers.append(inner)
            assigned.update(inner)
        return layers


def space(positions: dict[int, Vector], neighbors: dict[int, list[int]], ring: list[int],
          targets: dict[int, Vector], layers: list[list[int]], check: Callable[[], None]) -> float:
    center = sum(targets.values(), Vector())/len(targets)
    radius = (targets[ring[0]]-center).length
    frontier = set(ring)
    remaining = positions.keys()-frontier
    depth = 0
    while remaining:
        check()
        frontier = {
            other for vertex in frontier for other in neighbors[vertex] if other in remaining}
        if not frontier:
            raise Disconnected('Some interior points are disconnected from the selected boundary.')
        remaining.difference_update(frontier)
        depth += 1
    steps = depth if len(frontier) == 1 else depth+1
    axis = (targets[ring[0]]-center).normalized()
    normal = (targets[ring[1]]-center).cross(axis).normalized()
    tangent = axis.cross(normal).normalized()
    for level, row in enumerate(layers):
        check()
        inner_radius = radius*(1-(level+1)/steps)
        directions: list[float] = []
        for vertex in row:
            linked = [targets[v]-center for v in neighbors[vertex] if v in targets]
            direction = sum(linked, Vector()) if linked else positions[vertex]-center
            directions.append(atan2(direction.dot(tangent), direction.dot(axis)))
        alignments: list[tuple[float, float, int]] = []
        for winding in (-1, 1):
            offsets = [angle-winding*rank*tau/len(row) for rank, angle in enumerate(directions)]
            phase = atan2(sum(sin(a) for a in offsets), sum(cos(a) for a in offsets))
            alignments.append((sum(cos(a-phase) for a in offsets), phase, winding))
        _, phase, winding = max(alignments, key=lambda candidate: candidate[0])
        for index, vertex in enumerate(row):
            angle = phase+winding*index*tau/len(row)
            targets[vertex] = center+inner_radius*(cos(angle)*axis+sin(angle)*tangent)
    return radius
